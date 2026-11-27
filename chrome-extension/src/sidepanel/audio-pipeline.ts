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
const PREROLL_FRAMES = 12; // 240ms circular pre-roll
const SPEECH_RMS_THRESHOLD = 0.016;
const SILENCE_RMS_THRESHOLD = 0.012;
const MIN_CONTINUOUS_SPEECH_MS = 260; // FR-3: 250-300ms continuous speech guard (blocks clicks/coughs)
const MIN_RESUME_SPEECH_MS = 220; // Require >= 220ms real speech after pause before re-arming pause trigger

const TIER1_PAUSE_MS = 1350; // Speculative GPU trigger ~150ms before 1.5s reveal
const DEFAULT_TIER2_REVEAL_MS = 1500; // Reveal branches after 1.5s vocal pause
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

  // Circular pre-roll buffer (240ms)
  private readonly preRoll: ArrayBuffer[] = [];

  // Local VAD state
  private inSpeech = false;
  private continuousSpeechMs = 0;
  private onsetDipFrames = 0;
  private resumeSpeechMs = 0;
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

  async start(initialMuted: boolean): Promise<boolean> {
    if (this.running) {
      this.setMeetMuted(initialMuted);
      return true;
    }

    try {
      // Never force sampleRate (protects Bluetooth HFP headsets on Windows/macOS)
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });

      const ctx = new AudioContext();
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
    this.inSpeech = false;
    this.continuousSpeechMs = 0;
    this.onsetDipFrames = 0;
    this.resumeSpeechMs = 0;
    this.silenceMs = 0;
    this.tier1Fired = false;
    this.tier2Fired = false;
    this.turnEndFired = false;
  }

  private handleWorkletFrame(buffer: ArrayBuffer, rms: number): void {
    // Hard-lock VAD Gate when Meet Mic is muted: 0 PCM frames leave the extension
    if (this.meetMuted || !this.running) {
      return;
    }

    if (!this.inSpeech) {
      // Always buffer pre-roll frames while awaiting continuous speech confirmation (>= 260ms)
      this.preRoll.push(buffer);
      if (this.preRoll.length > PREROLL_FRAMES + 4) {
        this.preRoll.shift();
      }

      if (rms >= SPEECH_RMS_THRESHOLD) {
        this.continuousSpeechMs += FRAME_MS;
        this.onsetDipFrames = 0;
        if (this.continuousSpeechMs >= MIN_CONTINUOUS_SPEECH_MS) {
          this.inSpeech = true;
          this.continuousSpeechMs = 0;
          this.onsetDipFrames = 0;
          this.silenceMs = 0;
          this.tier1Fired = false;
          this.tier2Fired = false;
          this.turnEndFired = false;
          this.callbacks.onSpeechStart();

          // Flush pre-roll + onset frames cleanly before live speech continues
          for (const prev of this.preRoll) {
            this.callbacks.onPcmFrame(prev);
          }
          this.preRoll.length = 0;
        }
      } else if (this.continuousSpeechMs > 0) {
        // Tolerate 1 brief 20ms dip during consonant stops; reset on longer silence (clicks/coughs)
        this.onsetDipFrames += 1;
        if (this.onsetDipFrames > 1) {
          this.continuousSpeechMs = 0;
          this.onsetDipFrames = 0;
        }
      }
      return;
    }

    // Currently in active speech turn: stream PCM frame
    this.callbacks.onPcmFrame(buffer);

    const wasPaused = this.tier1Fired || this.tier2Fired;
    if (wasPaused) {
      // Once paused & branches are being generated/shown, ignore brief breathing/noise blips (< 220ms)
      // so we NEVER wipe & re-trigger pause.trigger while the user is reading the branches!
      if (rms >= SPEECH_RMS_THRESHOLD) {
        this.resumeSpeechMs += FRAME_MS;
        if (this.resumeSpeechMs >= MIN_RESUME_SPEECH_MS) {
          this.resumeSpeechMs = 0;
          this.silenceMs = 0;
          this.tier1Fired = false;
          this.tier2Fired = false;
          this.callbacks.onSpeechResume();
        }
        return;
      }
      this.resumeSpeechMs = 0;
    } else if (rms >= SILENCE_RMS_THRESHOLD) {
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
