/**
 * AudioWorkletProcessor (pcm-worklet.ts):
 * - Anti-aliasing low-pass filter (< 7.5 kHz) before downsampling from native `sampleRate`
 *   (44.1 / 48 kHz, never forced — Bluetooth HFP safe) to 16 kHz Int16 PCM
 * - Emits exact 20 ms frames (320 samples = 640 bytes) with RMS energy via zero-copy Transferable
 */

declare const sampleRate: number;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  process(
    inputs: Float32Array[][],
    outputs: Float32Array[][],
    parameters: Record<string, Float32Array>
  ): boolean;
}
declare function registerProcessor(
  name: string,
  processorCtor: new () => AudioWorkletProcessor
): void;

const TARGET_SAMPLE_RATE = 16000;
const FRAME_SAMPLES = 320; // 20ms @ 16 kHz (640 bytes Int16)
const CUTOFF_HZ = 7200; // < 7.5 kHz Nyquist anti-aliasing

class Pcm16WorkletProcessor extends AudioWorkletProcessor {
  private readonly ratio: number;
  private readonly lpfAlpha: number;
  private lpfPrev = 0;
  private phase = 0;
  private prevFiltered = 0;

  private readonly outFrame = new Int16Array(FRAME_SAMPLES);
  private outIndex = 0;
  private sumSquares = 0;

  constructor() {
    super();
    const nativeRate = typeof sampleRate === "number" && sampleRate > 0 ? sampleRate : 48000;
    this.ratio = nativeRate / TARGET_SAMPLE_RATE;
    const rc = 1.0 / (2.0 * Math.PI * CUTOFF_HZ);
    const dt = 1.0 / nativeRate;
    this.lpfAlpha = dt / (rc + dt);
  }

  override process(inputs: Float32Array[][]): boolean {
    const channel = inputs[0]?.[0];
    if (!channel || channel.length === 0) {
      return true;
    }

    for (let i = 0; i < channel.length; i++) {
      const sample = channel[i] ?? 0;
      // Anti-aliasing low-pass filter at 7.2 kHz (bypassed when nativeRate <= 16 kHz)
      const filtered =
        this.ratio > 1.001
          ? this.lpfPrev + this.lpfAlpha * (sample - this.lpfPrev)
          : sample;
      this.lpfPrev = filtered;

      if (Math.abs(this.ratio - 1.0) < 0.001) {
        this.pushOutputSample(filtered);
      } else {
        // Unified fractional resampler supporting both downsampling (44.1/48 kHz -> 16 kHz)
        // and upsampling (8 kHz Bluetooth HFP SCO -> 16 kHz).
        // `phase` is measured in input-sample units within [0, 1) when emitting.
        this.phase += 1.0;
        while (this.phase >= this.ratio) {
          this.phase -= this.ratio;
          const frac = this.phase < 0 ? 0 : this.phase > 1 ? 1 : this.phase;
          const interpolated = filtered * (1.0 - frac) + this.prevFiltered * frac;
          this.pushOutputSample(interpolated);
        }
      }
      this.prevFiltered = filtered;
    }

    return true;
  }

  private pushOutputSample(val: number): void {
    const clamped = val > 1.0 ? 1.0 : val < -1.0 ? -1.0 : val;
    this.sumSquares += clamped * clamped;
    this.outFrame[this.outIndex++] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);

    if (this.outIndex >= FRAME_SAMPLES) {
      const rms = Math.sqrt(this.sumSquares / FRAME_SAMPLES);
      const copy = new Int16Array(this.outFrame);
      this.outIndex = 0;
      this.sumSquares = 0;
      this.port.postMessage(
        { type: "pcm", buffer: copy.buffer, rms },
        [copy.buffer]
      );
    }
  }
}

registerProcessor("pcm-worklet", Pcm16WorkletProcessor);
