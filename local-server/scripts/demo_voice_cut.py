"""Interactive Local E2E Demo: Stream a cut WAV clip from `sandbox-test/audio_samples/long/`
through the real FluencieerLocalServer (Context + Gemini Live STT + RTX 3050 Qwen2.5 1.5B).

Usage examples (from repo root `C:\\Users\\ADMIN\\Desktop\\TK`):
  # Random WAV + random cut point + real Context + Gemini Live STT + RTX 3050 branches:
  local-server\\.venv\\Scripts\\python.exe local-server\\scripts\\demo_voice_cut.py

  # Specific WAV + exact cut at 6.5s + play audio on Windows speakers:
  local-server\\.venv\\Scripts\\python.exe local-server\\scripts\\demo_voice_cut.py --file L03_20s.wav --cut 6.5 --play

  # Custom meeting notes & opponent question:
  local-server\\.venv\\Scripts\\python.exe local-server\\scripts\\demo_voice_cut.py --file L02_10s.wav --cut 4.0 ^
    --notes-text "Q3 budget review with Finance. Target savings 15% by October 15." ^
    --opponent "Can you walk us through the current status and next steps?"
"""

from __future__ import annotations

import argparse
import array
import asyncio
import json
import random
import socket
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

# Ensure `local-server/` is importable when run from repo root
_LOCAL_SERVER_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _LOCAL_SERVER_DIR.parent
if str(_LOCAL_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_LOCAL_SERVER_DIR))

import websockets

from app.core.config import ServerConfig, load_local_dotenv
from app.main import FluencieerLocalServer

DEFAULT_AUDIO_DIR = _REPO_ROOT / "sandbox-test" / "audio_samples" / "long"
TARGET_SR = 16000
FRAME_MS = 20
FRAME_SAMPLES = TARGET_SR * FRAME_MS // 1000  # 320 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # 640 bytes Int16 mono

DEFAULT_MEETING_NOTES = (
    "Project sync meeting notes:\n"
    "- Discuss current progress, blockers, timeline, and customer feedback.\n"
    "- Key action items: confirm schedule, align deliverables, share clear next steps with stakeholders.\n"
    "- Focus on practical solutions, budget trade-offs, and clear follow-up dates."
)
DEFAULT_OPPONENT_TURN = (
    "Thanks for joining. Could you walk us through your thoughts on this and what you recommend next?"
)


def load_and_cut_wav_pcm16(
    wav_path: Path,
    *,
    cut_sec: float | None = None,
    seed: int | None = None,
) -> tuple[bytes, float, float, dict[str, Any]]:
    """Load WAV (16kHz mono or 48kHz stereo), cut at `cut_sec` (or random timestamp),
    and return `(pcm16_16khz_mono_bytes, cut_sec, total_duration_sec, meta)`."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Unsupported sample width {sampwidth} in {wav_path.name} (expected 16-bit PCM)")
        total_sec = n_frames / float(framerate)

        rng = random.Random(seed)
        if cut_sec is None:
            low = min(2.0, max(0.8, total_sec * 0.25))
            high = min(total_sec - 0.8, max(low + 0.5, min(total_sec * 0.75, 14.0)))
            cut_sec = round(rng.uniform(low, high), 2)
        else:
            cut_sec = max(0.5, min(float(cut_sec), total_sec))

        cut_frames = min(n_frames, max(1, int(cut_sec * framerate)))
        raw_bytes = wf.readframes(cut_frames)

    samples = array.array("h")
    samples.frombytes(raw_bytes)
    if sys.byteorder != "little":
        samples.byteswap()

    # Downmix stereo/multi-channel to mono
    if n_channels > 1:
        mono = array.array("h")
        for i in range(0, len(samples) - (n_channels - 1), n_channels):
            acc = 0
            for ch in range(n_channels):
                acc += samples[i + ch]
            mono.append(int(acc // n_channels))
    else:
        mono = samples

    # Resample to 16 kHz if needed (linear interpolation — zero external deps)
    if framerate != TARGET_SR:
        ratio = framerate / float(TARGET_SR)
        out_len = max(1, int(len(mono) / ratio))
        resampled = array.array("h", [0] * out_len)
        max_idx = len(mono) - 1
        for i in range(out_len):
            pos = i * ratio
            idx = int(pos)
            frac = pos - idx
            s0 = mono[idx] if idx <= max_idx else 0
            s1 = mono[idx + 1] if (idx + 1) <= max_idx else s0
            val = int(s0 + (s1 - s0) * frac)
            resampled[i] = max(-32768, min(32767, val))
        out_samples = resampled
    else:
        out_samples = mono

    if sys.byteorder != "little":
        out_samples.byteswap()

    meta = {
        "file": wav_path.name,
        "orig_channels": n_channels,
        "orig_rate_hz": framerate,
        "total_sec": round(total_sec, 2),
        "cut_sec": round(cut_sec, 2),
        "pcm16_bytes": len(out_samples) * 2,
    }
    return out_samples.tobytes(), round(cut_sec, 2), round(total_sec, 2), meta


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _play_pcm16_async_windows(pcm_bytes: bytes) -> Path | None:
    """Optionally play the cut 16kHz PCM16 clip on Windows speakers via stdlib `winsound`."""
    try:
        import winsound

        tmp = Path(tempfile.gettempdir()) / "fluencieer_demo_cut.wav"
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(TARGET_SR)
            wf.writeframes(pcm_bytes)
        winsound.PlaySound(str(tmp), winsound.SND_FILENAME | winsound.SND_ASYNC)
        return tmp
    except Exception:
        return None


async def run_demo(args: argparse.Namespace) -> int:
    load_local_dotenv()
    audio_dir = Path(args.audio_dir).resolve()
    wav_files = sorted(audio_dir.glob("*.wav"))
    if not wav_files:
        print(f"[ERROR] No .wav files found in: {audio_dir}")
        return 1

    if args.file:
        wav_path = audio_dir / args.file
        if not wav_path.exists():
            print(f"[ERROR] File not found: {wav_path}")
            print("Available files:", ", ".join(p.name for p in wav_files))
            return 1
    else:
        rng = random.Random(args.seed)
        wav_path = rng.choice(wav_files)

    notes_text = DEFAULT_MEETING_NOTES
    if args.notes:
        notes_text = Path(args.notes).read_text(encoding="utf-8").strip()
    elif args.notes_text:
        notes_text = args.notes_text.strip()

    opponent_text = args.opponent.strip() if args.opponent else DEFAULT_OPPONENT_TURN

    pcm_bytes, cut_sec, total_sec, meta = load_and_cut_wav_pcm16(
        wav_path, cut_sec=args.cut, seed=args.seed
    )

    print("=" * 72)
    print("  FLUENCIEER LIVE E2E VOICE-CUT DEMO (Context + Gemini STT + Local LLM)")
    print("=" * 72)
    print(f"  Audio file : {meta['file']} ({meta['orig_rate_hz']} Hz, {meta['orig_channels']}ch, total {total_sec:.2f}s)")
    print(f"  Cut window : 0.00s -> {cut_sec:.2f}s ({len(pcm_bytes):,} bytes @ 16 kHz PCM16)")
    print(f"  Opponent   : {opponent_text}")
    print("-" * 72)

    cfg = ServerConfig(
        ws_port=0,
        llama_port=_find_free_port(),
    )
    server = FluencieerLocalServer(cfg)
    code = await server.start(enable_sidecar=not args.no_llm)
    ws_url = f"ws://127.0.0.1:{server.ws_server.bound_port}"
    origin = cfg.allowed_origins[0]

    latest_transcript = ""
    stt_degraded_code: str | None = None
    branch_result: dict[str, Any] | None = None
    branch_done = asyncio.Event()
    stt_updated = asyncio.Event()
    tmp_wav: Path | None = None

    try:
        async with websockets.connect(ws_url, origin=origin) as ws:
            # 1. Authenticate with 6-char pairing code
            await ws.send(json.dumps({"type": "auth.pair", "code": code}))
            auth_msg = json.loads(await ws.recv())
            if auth_msg.get("type") != "auth.ok":
                print(f"[ERROR] Auth failed: {auth_msg}")
                return 1

            # 2. Send Meeting Context (Notes -> TF-IDF vocab + Summary) & Opponent Turn
            await ws.send(
                json.dumps(
                    {
                        "type": "context.set",
                        "seq": 1,
                        "payload": {"notes": notes_text},
                    }
                )
            )
            ctx_ack = json.loads(await ws.recv())
            ack_p = ctx_ack.get("payload", {})
            print(
                f"  Context OK : summary_tokens={ack_p.get('summary_tokens')} | "
                f"vocab_count={ack_p.get('vocab_count')} | "
                f"top_vocab={ack_p.get('vocab', [])[:8]}"
            )

            await ws.send(
                json.dumps(
                    {
                        "type": "turn.opponent",
                        "seq": 2,
                        "payload": {"text": opponent_text},
                    }
                )
            )

            # Pre-warm Gemini Live STT socket before streaming audio
            await ws.send(json.dumps({"type": "stt.prewarm", "seq": 3, "payload": {}}))
            await asyncio.sleep(0.8)

            # Background receiver for stt.delta / stt.degraded / branch.partial / branch.result
            async def _recv_loop() -> None:
                nonlocal latest_transcript, stt_degraded_code, branch_result
                async for raw in ws:
                    if isinstance(raw, bytes):
                        continue
                    msg = json.loads(raw)
                    mtype = msg.get("type")
                    payload = msg.get("payload") or {}
                    if mtype == "stt.delta":
                        latest_transcript = str(payload.get("text") or "").strip()
                        tag = "FINAL" if payload.get("is_final") else "INTERIM"
                        print(f"  [STT {tag:7s}] {latest_transcript}")
                        stt_updated.set()
                    elif mtype == "stt.degraded":
                        if payload.get("degraded"):
                            stt_degraded_code = str(payload.get("code") or "DEGRADED")
                            print(f"  [STT WARN   ] Degraded mode: {stt_degraded_code}")
                    elif mtype == "branch.partial":
                        print(f"  [PARTIAL #{payload.get('branch_id')}] {payload.get('en')}")
                    elif mtype == "branch.result":
                        branch_result = payload
                        branch_done.set()

            recv_task = asyncio.create_task(_recv_loop())

            try:
                # 3. Stream cut audio in 20ms PCM16 frames (just like Chrome AudioWorklet)
                print(f"\n>>> Streaming {cut_sec:.2f}s of audio from {meta['file']} (speed={args.speed}x)...")
                if args.play:
                    tmp_wav = _play_pcm16_async_windows(pcm_bytes)

                frame_sleep = (FRAME_MS / 1000.0) / max(0.25, float(args.speed))
                t_stream0 = time.perf_counter()
                for offset in range(0, len(pcm_bytes), FRAME_BYTES):
                    chunk = pcm_bytes[offset : offset + FRAME_BYTES]
                    if len(chunk) < FRAME_BYTES:
                        chunk = chunk + (b"\x00" * (FRAME_BYTES - len(chunk)))
                    await ws.send(chunk)
                    await asyncio.sleep(frame_sleep)

                # Send 300ms silence pad + wait briefly for trailing Gemini STT transcript
                for _ in range(15):
                    await ws.send(b"\x00" * FRAME_BYTES)
                    await asyncio.sleep(0.015)

                print(f">>> Cut reached at {cut_sec:.2f}s (streamed in {time.perf_counter() - t_stream0:.2f}s). Waiting for final STT...")
                await asyncio.sleep(args.stt_settle)

                spoken_prefix = latest_transcript
                if not spoken_prefix and args.fallback_prefix:
                    spoken_prefix = args.fallback_prefix.strip()
                    print(f"  [FALLBACK   ] Using --fallback-prefix: {spoken_prefix!r}")

                # 4. Fire `pause.trigger` at the exact cut point with live transcript + context
                print("\n" + "-" * 72)
                print(f"  SPOKEN PREFIX AT CUT ({cut_sec:.2f}s): {spoken_prefix!r}")
                print("-" * 72)

                if not args.no_llm:
                    t_trig = time.perf_counter()
                    await ws.send(
                        json.dumps(
                            {
                                "type": "pause.trigger",
                                "seq": 10,
                                "payload": {
                                    "request_id": "demo-cut-1",
                                    "spoken_prefix": spoken_prefix,
                                },
                            }
                        )
                    )
                    await asyncio.wait_for(branch_done.wait(), timeout=15.0)
                    wall_ms = (time.perf_counter() - t_trig) * 1000.0

                    print("\n=== BRANCH OUTPUT (WITH CONTEXT) ===")
                    if branch_result:
                        print(
                            f"  Mode    : {branch_result.get('mode')}\n"
                            f"  Latency : topk={branch_result.get('topk_ms')}ms | "
                            f"decode={branch_result.get('decode_ms')}ms | "
                            f"total={branch_result.get('total_ms')}ms (ws_wall={wall_ms:.1f}ms)"
                        )
                        branches = branch_result.get("branches") or []
                        if not branches:
                            print("  (0 branches returned)")
                        for b in branches:
                            print(f"  [{b['id']}] {b['en']}")
                            if b.get("gloss"):
                                print(f"      gloss: {b['gloss']}")
                    print("=" * 72)

                # 5. Clean FR-15 teardown
                await ws.send(json.dumps({"type": "session.end", "seq": 99, "payload": {}}))
                await asyncio.sleep(0.15)
            finally:
                recv_task.cancel()
                try:
                    await recv_task
                except (asyncio.CancelledError, Exception):
                    pass
    finally:
        await server.stop()
        if tmp_wav is not None:
            try:
                tmp_wav.unlink(missing_ok=True)
            except OSError:
                pass

    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fluencieer live voice-cut E2E demo")
    p.add_argument("--audio-dir", default=str(DEFAULT_AUDIO_DIR), help="Directory containing long .wav files")
    p.add_argument("--file", default=None, help="Specific WAV filename (default: random)")
    p.add_argument("--cut", type=float, default=None, help="Cut timestamp in seconds (default: random)")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible random file/cut")
    p.add_argument("--notes", default=None, help="Path to .txt/.md meeting notes file")
    p.add_argument("--notes-text", default=None, help="Inline meeting notes context")
    p.add_argument("--opponent", default=None, help="Opponent's latest English turn")
    p.add_argument("--speed", type=float, default=1.0, help="Audio stream speed multiplier (default: 1.0 real-time)")
    p.add_argument("--stt-settle", type=float, default=1.2, help="Seconds to wait after cut for trailing STT")
    p.add_argument("--fallback-prefix", default="", help="Fallback prefix if Gemini STT is unavailable")
    p.add_argument("--play", action="store_true", help="Play the cut audio clip on Windows speakers during demo")
    p.add_argument("--no-llm", action="store_true", help="Skip starting llama-server (STT-only test)")
    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_demo(args)))


if __name__ == "__main__":
    main()
