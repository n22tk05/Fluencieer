"""Real-time Opponent Voice Streaming Test Harness (Gemini Live / Local Whisper).

Feeds WAV recordings from `sandbox-test/audio_samples/long/` through the exact same
16 kHz PCM16 downsample + `GeminiOpponentStt` (or `LocalOpponentStt`) pipeline used in
production so you can inspect live streaming continuity, pause chunking (`1500ms`), and
final committed transcripts.

Usage:
    local-server\\.venv\\Scripts\\python.exe local-server/scripts/test_opponent_voice_samples.py --file L01_5s.wav
    local-server\\.venv\\Scripts\\python.exe local-server/scripts/test_opponent_voice_samples.py --mode gemini
    local-server\\.venv\\Scripts\\python.exe local-server/scripts/test_opponent_voice_samples.py --mode whisper --file L02_10s.wav
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
import time
import wave

# Ensure `local-server/` is on sys.path when invoked from repo root
_LOCAL_SERVER_DIR = Path(__file__).resolve().parent.parent
if str(_LOCAL_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_LOCAL_SERVER_DIR))

from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.stt.opponent_stt import (
    GeminiOpponentStt,
    LocalOpponentStt,
    OpponentTranscriptEvent,
)
from app.stt.wasapi_loopback import downsample_to_pcm16_16k

DEFAULT_SAMPLES_DIR = _LOCAL_SERVER_DIR.parent / "sandbox-test" / "audio_samples" / "long"
FRAME_MS = 20
TARGET_RATE = 16000
FRAME_BYTES_16K = TARGET_RATE * 2 * FRAME_MS // 1000  # 640 bytes (20ms @ 16kHz Int16 mono)


def load_wav_as_pcm16_16k(wav_path: Path) -> tuple[bytes, float]:
    """Read any PCM16 WAV file (mono/stereo, any sample rate) and convert to 16 kHz Int16 mono."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        src_rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sampwidth != 2:
        raise ValueError(f"{wav_path.name}: expected 16-bit PCM WAV, got {sampwidth * 8}-bit")

    pcm16_16k = downsample_to_pcm16_16k(raw, src_rate=src_rate, channels=channels)
    duration_sec = (len(pcm16_16k) / 2.0) / TARGET_RATE
    return pcm16_16k, duration_sec


async def run_sample(
    wav_path: Path,
    *,
    mode: str,
    speed: float,
) -> dict[str, object]:
    pcm_data, duration_sec = load_wav_as_pcm16_16k(wav_path)
    diagnostics = DiagnosticsBuffer()
    stream_updates: list[str] = []
    final_turns: list[str] = []
    t_start = time.perf_counter()

    async def _on_transcript(ev: OpponentTranscriptEvent) -> None:
        elapsed = time.perf_counter() - t_start
        if ev.is_final:
            final_turns.append(ev.text)
            print(f"  [{elapsed:6.2f}s] [FINAL #{len(final_turns)}] {ev.text}", flush=True)
        else:
            stream_updates.append(ev.text)
            print(f"  [{elapsed:6.2f}s] [STREAM] {ev.text}", flush=True)

    if mode == "whisper":
        engine: LocalOpponentStt | GeminiOpponentStt = LocalOpponentStt(
            diagnostics, on_transcript=_on_transcript
        )
        await engine.load_model()
    else:
        engine = GeminiOpponentStt(diagnostics, on_transcript=_on_transcript)
        engine.ensure_loaded_background()
        # Wait briefly for Gemini Live WSS handshake before streaming frame 0
        for _ in range(50):
            if engine.is_ready:
                break
            await asyncio.sleep(0.1)

    print(
        f"\n============================================================================"
        f"\n  FILE: {wav_path.name} | duration={duration_sec:.2f}s | mode={mode} | speed={speed}x"
        f"\n----------------------------------------------------------------------------",
        flush=True,
    )

    t_start = time.perf_counter()
    sleep_per_frame = (FRAME_MS / 1000.0) / max(0.25, speed)
    try:
        for offset in range(0, len(pcm_data), FRAME_BYTES_16K):
            chunk = pcm_data[offset : offset + FRAME_BYTES_16K]
            if len(chunk) < FRAME_BYTES_16K:
                chunk = chunk + b"\x00" * (FRAME_BYTES_16K - len(chunk))
            await engine.push_pcm(chunk)
            await asyncio.sleep(sleep_per_frame)

        # Feed 2.2s of trailing silence so the 1500ms pause finalizer commits cleanly
        silence_frame = b"\x00" * FRAME_BYTES_16K
        for _ in range(int(2200 / FRAME_MS)):
            await engine.push_pcm(silence_frame)
            await asyncio.sleep(sleep_per_frame)

        # Give any in-flight decode/flush 1.0s to settle
        await asyncio.sleep(1.0)
    finally:
        await engine.stop()

    combined = " ".join(final_turns).strip()
    print(
        f"----------------------------------------------------------------------------"
        f"\n  SUMMARY {wav_path.name}: stream_events={len(stream_updates)} | final_rows={len(final_turns)}"
        f"\n  COMBINED: {combined or '(empty)'}",
        flush=True,
    )
    return {
        "file": wav_path.name,
        "duration_s": round(duration_sec, 2),
        "stream_events": len(stream_updates),
        "final_rows": len(final_turns),
        "combined": combined,
    }


async def main() -> int:
    # Auto-load local-server/.env (GEMINI_API_KEY, etc.)
    ServerConfig.from_env()

    parser = argparse.ArgumentParser(description="Test Opponent STT streaming on local WAV samples.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_SAMPLES_DIR,
        help="Directory containing .wav audio samples",
    )
    parser.add_argument(
        "--file",
        type=str,
        default="",
        help="Optional single WAV filename (e.g. L01_5s.wav). Omit to run all WAV files in --dir.",
    )
    parser.add_argument(
        "--mode",
        choices=("gemini", "whisper"),
        default="gemini",
        help="Opponent STT engine to test (default: gemini)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (1.0 = real-time, recommended for Gemini Live)",
    )
    args = parser.parse_args()

    samples_dir: Path = args.dir
    if not samples_dir.is_dir():
        print(f"ERROR: Samples directory not found: {samples_dir}", file=sys.stderr)
        return 1

    if args.file:
        target = samples_dir / args.file
        if not target.is_file():
            print(f"ERROR: Sample file not found: {target}", file=sys.stderr)
            return 1
        wav_files = [target]
    else:
        wav_files = sorted(samples_dir.glob("*.wav"))
        if not wav_files:
            print(f"ERROR: No .wav files found in {samples_dir}", file=sys.stderr)
            return 1

    results = []
    for wf in wav_files:
        res = await run_sample(wf, mode=args.mode, speed=args.speed)
        results.append(res)

    print("\n============================================================================")
    print("  ALL SAMPLES COMPLETE")
    print("============================================================================")
    for r in results:
        print(
            f"  {r['file']:<12} | {r['duration_s']:>5.1f}s | "
            f"streams={r['stream_events']:<3} | rows={r['final_rows']:<2} | {r['combined']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
