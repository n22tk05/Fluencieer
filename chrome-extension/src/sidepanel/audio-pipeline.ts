/**
 * Side Panel Audio Pipeline & 2-Tier Local VAD Gate (FR-3).
 *
 * - Opens getUserMedia with AEC/NS/AGC and NEVER forces sampleRate (Bluetooth HFP safe)
 * - Hosts AudioContext + AudioWorklet ("pcm-worklet.js") directly in Side Panel
 * - Maintains 240ms circular pre-roll buffer (12 x 20ms PCM16 frames)
 * - Hard-locks VAD Gate when Google Meet Mic is muted (toggles track.enabled, 0 PCM frames sent)
 * - 2-Tier Vocal Pause Detection:
 *   - Tier 1 (220ms silence): speculative branch trigger
 *   - Tier 2 (320ms silence): reveal branches
 *   - Turn-End (1650ms silence): finalize turn + notify content script VAD_SPEECH_END
 */

export interface AudioPipelineCallbacks {
  onPcmFrame: (pcm: ArrayBuffer) => void;
  onSpeechStart: () => void;
  onSpeechResume: () => void;
  onSpeculativePause: () => void;
  onRevealPause: () => void;
  onTurnEnd: () => void;
  onMicError: (errorName: string) => void;
}

const FRAME_MS = 20;
const PREROLL_FRAMES = 15; // 300ms circular pre-roll so the very first phoneme is never clipped
const MEET_VAD_HOLD_MS = 450; // Hold Meet's VAD active for 450ms after each self-tile/self-caption pulse
const MIN_SPEECH_RMS = 0.011; // Cleanly above laptop fan/mic hiss (0.002-0.009), catches real speech
const MAX_SPEECH_RMS = 0.032;
const MIN_SILENCE_RMS = 0.007;
const MAX_SILENCE_RMS = 0.020;
const MIN_CONTINUOUS_SPEECH_MS = 120; // 6 frames (120ms) RMS backup (Meet VAD still triggers in 0ms)
const MAX_ONSET_DIP_FRAMES = 2;
const MIN_RESUME_SPEECH_MS = 180; // Prevent brief noise blips from re-arming pause.trigger loops
const MAX_RESUME_DIP_FRAMES = 2;

const TIER1_PAUSE_MS = 900; // Speculative GPU trigger ~150ms before 1.05s reveal
const DEFAULT_TIER2_REVEAL_MS = 1050; // Reveal branches after ~1s vocal pause
const TURN_END_MS = 3500; // End-of-turn silence after pause reveal

export class AudioPipeline {
  private readonly callbacks: AudioPipelineCallbacks;
  private audioCtx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;

  private meetMuted = true;
  private running = false;
  private tier2RevealMs = DEFAULT_TIER2_REVEAL_MS;
  private deviceChangeHandler: (() => void) | null = null;

  // Circular pre-roll buffer (300ms)
  private readonly preRoll: ArrayBuffer[] = [];

  // Hybrid VAD state: Google Meet VAD primary + fast adaptive local RMS backup
  private lastMeetSpeechTs = 0;
  private noiseFloor = 0.0018;
  private inSpeech = false;
  private continuousSpeechMs = 0;
  private onsetDipFrames = 0;
  private resumeSpeechMs = 0;
  private resumeDipFrames = 0;
  private silenceMs = 0;
  private tier1Fired = false;
  private tier2Fired = false;
  private turnEndFired = false;

  constructor(callbacks: AudioPipelineCallbacks, tier2RevealMs = DEFAULT_TIER2_REVEAL_MS) {
    this.callbacks = callbacks;
    this.setTier2RevealMs(tier2RevealMs);
  }

  setTier2RevealMs(ms: number): void {
    this.tier2RevealMs = Math.max(250, Math.min(3000, Math.round(ms)));
  }

  get isRunning(): boolean {
    return this.running;
  }

  get isMeetMuted(): boolean {
    return this.meetMuted;
  }

  get isActivelySpeaking(): boolean {
    return this.inSpeech && !this.tier1Fired && !this.tier2Fired;
  }

  async start(initialMuted: boolean): Promise<boolean> {
    if (this.running) {
      this.setMeetMuted(initialMuted);
      return true;
    }

    try {
      // Never force sampleRate (protects Bluetooth HFP headsets on Windows/macOS).
      // Disable aggressive noiseSuppression so soft English final consonants (/t/, /d/, /s/, /k/) aren't clipped.
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: true,
        },
        video: false,
      });

      const ctx = new AudioContext();
      if (ctx.state === "suspended") {
        await ctx.resume().catch(() => {});
      }
      await ctx.audioWorklet.addModule(chrome.runtime.getURL("pcm-worklet.js"));

      const source = ctx.createMediaStreamSource(stream);
      const worklet = new AudioWorkletNode(ctx, "pcm-worklet", {
        numberOfInputs: 1,
        numberOfOutputs: 0,
        channelCount: 1,
      });

      worklet.port.onmessage = (event: MessageEvent<{ type: string; buffer: ArrayBuffer; rms: number }>) => {
        if (event.data?.type === "pcm") {
          this.handleWorkletFrame(event.data.buffer, event.data.rms);
        }
      };

      source.connect(worklet);

      this.stream = stream;
      this.audioCtx = ctx;
      this.sourceNode = source;
      this.workletNode = worklet;
      this.running = true;

      // FR-1: handle microphone revocation / Bluetooth headset disconnect cleanly
      for (const track of stream.getAudioTracks()) {
        track.addEventListener("ended", () => {
          if (!this.running) return;
          void this.stop().then(() => this.callbacks.onMicError("TrackEnded"));
        });
      }
      if (!this.deviceChangeHandler && navigator.mediaDevices?.addEventListener) {
        this.deviceChangeHandler = () => {
          if (!this.running) return;
          const liveTrack = this.stream?.getAudioTracks().some((t) => t.readyState === "live");
          if (!liveTrack) {
            void this.stop().then(() => this.callbacks.onMicError("DeviceChanged"));
          }
        };
        navigator.mediaDevices.addEventListener("devicechange", this.deviceChangeHandler);
      }

      this.setMeetMuted(initialMuted);
      return true;
    } catch (err) {
      const name = err instanceof Error ? err.name : "MicError";
      this.callbacks.onMicError(name);
      return false;
    }
  }

  setMeetMuted(muted: boolean): void {
    const wasInSpeech = this.inSpeech;
    this.meetMuted = muted;
    if (this.stream) {
      // Toggle track.enabled (never track.stop()) to avoid Bluetooth HFP profile renegotiation
      for (const track of this.stream.getAudioTracks()) {
        track.enabled = !muted;
      }
    }
    if (muted) {
      this.resetVadState();
      this.preRoll.length = 0;
      // Ensure VAD_SPEECH_END fires if muted mid-speech so content-meet never stays stuck suppressing opponent CC
      if (wasInSpeech) {
        this.callbacks.onTurnEnd();
      }
    } else if (this.audioCtx && this.audioCtx.state === "suspended") {
      this.audioCtx.resume().catch(() => {});
    }
  }

  async stop(): Promise<void> {
    this.running = false;
    this.resetVadState();
    this.preRoll.length = 0;
    if (this.deviceChangeHandler && navigator.mediaDevices?.removeEventListener) {
      navigator.mediaDevices.removeEventListener("devicechange", this.deviceChangeHandler);
      this.deviceChangeHandler = null;
    }

    if (this.workletNode) {
      this.workletNode.port.onmessage = null;
      this.workletNode.disconnect();
      this.workletNode = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.audioCtx) {
      await this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
  }

  private resetVadState(): void {
    this.lastMeetSpeechTs = 0;
    this.inSpeech = false;
    this.continuousSpeechMs = 0;
    this.onsetDipFrames = 0;
    this.resumeSpeechMs = 0;
    this.resumeDipFrames = 0;
    this.silenceMs = 0;
    this.tier1Fired = false;
    this.tier2Fired = false;
    this.turnEndFired = false;
  }

  private get speechThreshold(): number {
    return Math.max(MIN_SPEECH_RMS, Math.min(MAX_SPEECH_RMS, this.noiseFloor * 3.0));
  }

  private get silenceThreshold(): number {
    return Math.max(MIN_SILENCE_RMS, Math.min(MAX_SILENCE_RMS, this.noiseFloor * 2.0));
  }

  private enterActiveSpeech(): void {
    this.inSpeech = true;
    this.continuousSpeechMs = 0;
    this.onsetDipFrames = 0;
    this.resumeSpeechMs = 0;
    this.resumeDipFrames = 0;
    this.silenceMs = 0;
    this.tier1Fired = false;
    this.tier2Fired = false;
    this.turnEndFired = false;
    this.callbacks.onSpeechStart();

    // Flush 300ms pre-roll buffer immediately so the opening syllable is never clipped
    for (const prev of this.preRoll) {
      this.callbacks.onPcmFrame(prev);
    }
    this.preRoll.length = 0;
  }

  /**
   * Primary VAD trigger: Google Meet's own VAD (self-tile audio wave & self-caption updates).
   */
  notifyMeetSpeechActivity(speaking: boolean): void {
    if (this.meetMuted || !this.running || !speaking) {
      return;
    }

    this.lastMeetSpeechTs = Date.now();
    this.silenceMs = 0;

    if (!this.inSpeech) {
      this.enterActiveSpeech();
      return;
    }

    if (this.tier1Fired || this.tier2Fired) {
      this.resumeSpeechMs = 0;
      this.resumeDipFrames = 0;
      this.tier1Fired = false;
      this.tier2Fired = false;
      this.callbacks.onSpeechResume();
    }
  }

  private handleWorkletFrame(buffer: ArrayBuffer, rms: number): void {
    // Hard-lock VAD Gate when Meet Mic is muted: 0 PCM frames leave the extension
    if (this.meetMuted || !this.running) {
      return;
    }

    const speechThresh = this.speechThreshold;
    const silenceThresh = this.silenceThreshold;

    if (!this.inSpeech) {
      // Continuously buffer 300ms circular pre-roll while awaiting Meet VAD or fast RMS backup
      this.preRoll.push(buffer);
      if (this.preRoll.length > PREROLL_FRAMES + 3) {
        this.preRoll.shift();
      }

      if (rms >= speechThresh) {
        this.continuousSpeechMs += FRAME_MS;
        this.onsetDipFrames = 0;
        if (this.continuousSpeechMs >= MIN_CONTINUOUS_SPEECH_MS) {
          this.enterActiveSpeech();
        }
      } else {
        if (this.continuousSpeechMs === 0 && rms < MAX_SPEECH_RMS) {
          this.noiseFloor = Math.max(0.001, Math.min(0.015, this.noiseFloor * 0.94 + rms * 0.06));
        }
        if (this.continuousSpeechMs > 0) {
          this.onsetDipFrames += 1;
          if (this.onsetDipFrames > MAX_ONSET_DIP_FRAMES) {
            this.continuousSpeechMs = 0;
            this.onsetDipFrames = 0;
          }
        }
      }
      return;
    }

    // Currently in active speech turn: stream PCM frame
    this.callbacks.onPcmFrame(buffer);

    // Keep silence timer reset while Google Meet VAD is actively pulsing
    const meetSpeakingNow = Date.now() - this.lastMeetSpeechTs <= MEET_VAD_HOLD_MS;
    if (meetSpeakingNow) {
      this.silenceMs = 0;
      return;
    }

    const wasPaused = this.tier1Fired || this.tier2Fired;
    if (wasPaused) {
      if (rms >= speechThresh) {
        this.resumeSpeechMs += FRAME_MS;
        this.resumeDipFrames = 0;
        if (this.resumeSpeechMs >= MIN_RESUME_SPEECH_MS) {
          this.resumeSpeechMs = 0;
          this.resumeDipFrames = 0;
          this.silenceMs = 0;
          this.tier1Fired = false;
          this.tier2Fired = false;
          this.callbacks.onSpeechResume();
        }
        return;
      }
      if (this.resumeSpeechMs > 0) {
        this.resumeDipFrames += 1;
        if (this.resumeDipFrames > MAX_RESUME_DIP_FRAMES) {
          this.resumeSpeechMs = 0;
          this.resumeDipFrames = 0;
        } else {
          return;
        }
      }
    } else if (rms >= silenceThresh) {
      this.silenceMs = 0;
      return;
    }

    this.silenceMs += FRAME_MS;
    if (!this.tier1Fired && this.silenceMs >= TIER1_PAUSE_MS) {
      this.tier1Fired = true;
      this.callbacks.onSpeculativePause();
    }
    if (!this.tier2Fired && this.silenceMs >= this.tier2RevealMs) {
      this.tier2Fired = true;
      this.callbacks.onRevealPause();
    }
    if (!this.turnEndFired && this.silenceMs >= TURN_END_MS) {
      this.turnEndFired = true;
      this.inSpeech = false;
      this.silenceMs = 0;
      this.callbacks.onTurnEnd();
    }
  }
}
