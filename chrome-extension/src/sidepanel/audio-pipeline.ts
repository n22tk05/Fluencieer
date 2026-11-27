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
const SILENCE_RMS_THRESHOLD = 0.010;

const TIER1_PAUSE_MS = 220;
const TIER2_REVEAL_MS = 320;
const TURN_END_MS = 1650;

export class AudioPipeline {
  private readonly callbacks: AudioPipelineCallbacks;
  private audioCtx: AudioContext | null = null;
  private stream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;

  private meetMuted = true;
  private running = false;

  // Circular pre-roll buffer (240ms)
  private readonly preRoll: ArrayBuffer[] = [];

  // Local VAD state
  private inSpeech = false;
  private silenceMs = 0;
  private tier1Fired = false;
  private tier2Fired = false;
  private turnEndFired = false;

  constructor(callbacks: AudioPipelineCallbacks) {
    this.callbacks = callbacks;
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
      if (rms >= SPEECH_RMS_THRESHOLD) {
        this.inSpeech = true;
        this.silenceMs = 0;
        this.tier1Fired = false;
        this.tier2Fired = false;
        this.turnEndFired = false;
        this.callbacks.onSpeechStart();

        // Flush circular pre-roll frames before live speech frame
        for (const prev of this.preRoll) {
          this.callbacks.onPcmFrame(prev);
        }
        this.preRoll.length = 0;
        this.callbacks.onPcmFrame(buffer);
      } else {
        this.preRoll.push(buffer);
        if (this.preRoll.length > PREROLL_FRAMES) {
          this.preRoll.shift();
        }
      }
      return;
    }

    // Currently in active speech turn: stream PCM frame
    this.callbacks.onPcmFrame(buffer);

    if (rms >= SILENCE_RMS_THRESHOLD) {
      // Speaker resumed talking after a pause -> trigger barge-in / soft-dim callback
      const wasPaused = this.tier1Fired || this.tier2Fired;
      this.silenceMs = 0;
      this.tier1Fired = false;
      this.tier2Fired = false;
      if (wasPaused) {
        this.callbacks.onSpeechResume();
      }
      return;
    }

    this.silenceMs += FRAME_MS;
    if (!this.tier1Fired && this.silenceMs >= TIER1_PAUSE_MS) {
      this.tier1Fired = true;
      this.callbacks.onSpeculativePause();
    }
    if (!this.tier2Fired && this.silenceMs >= TIER2_REVEAL_MS) {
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
