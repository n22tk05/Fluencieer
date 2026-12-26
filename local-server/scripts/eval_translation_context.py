"""Context-Aware Translation Evaluation Benchmark (`gemini-3.5-flash-lite` + `README.md`).

Evaluates `GeminiFlashTranslator` across two complementary suites:
1. **Context A/B Suite (default):** Runs 8 ambiguous / domain-specific English meeting
   utterances twice — once with **NO context** and once with **`README.md` product context +
   Meeting Vocabulary** — printing side-by-side Vietnamese translations, latency (P50/P95),
   and CJK leak checks so you can directly judge how much context improves domain accuracy.
2. **Audio-to-Translation Suite (`--audio`):** Feeds WAV recordings from
   `sandbox-test/audio_samples/long/` through `GeminiOpponentStt` -> `GeminiFlashTranslator`
   to measure real end-to-end opponent speech -> Vietnamese translation quality & latency.

Usage:
    # Run Context A/B comparison using README.md:
    local-server\\.venv\\Scripts\\python.exe local-server/scripts/eval_translation_context.py

    # Also run audio-to-translation on a specific WAV sample (or `--audio all`):
    local-server\\.venv\\Scripts\\python.exe local-server/scripts/eval_translation_context.py --audio L01_5s.wav

    # Override translation model if needed:
    local-server\\.venv\\Scripts\\python.exe local-server/scripts/eval_translation_context.py --model gemini-3.5-flash-lite
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import statistics
import sys
import time
import wave

_LOCAL_SERVER_DIR = Path(__file__).resolve().parent.parent
if str(_LOCAL_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_LOCAL_SERVER_DIR))

from app.llm.clean_cut import contains_cjk
from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.stt.opponent_stt import GeminiOpponentStt, OpponentTranscriptEvent
from app.llm.translator_gemini import GeminiFlashTranslator
from app.knowledge.vocab_extractor import extract_context_from_notes
from app.stt.wasapi_loopback import downsample_to_pcm16_16k

REPO_ROOT = _LOCAL_SERVER_DIR.parent
DEFAULT_README_PATH = REPO_ROOT / "README.md"
DEFAULT_AUDIO_DIR = REPO_ROOT / "sandbox-test" / "audio_samples" / "long"

# Sentences that are ambiguous or easily mistranslated literally WITHOUT Fluencieer README context,
# but become crystal clear WITH product context (sidecar, 3 slots, voice-lock, loopback, branch rail...).
CONTEXT_AB_CASES: list[tuple[str, str]] = [
    (
        "Sidecar + Slot Wipe",
        "How does the sidecar handle cold starts and slot wipes when a meeting tab closes?",
    ),
    (
        "Warm 3-Slot Latency on 3050",
        "Does the warm three-slot path stay under the 180 millisecond budget on a 3050?",
    ),
    (
        "Voice-Lock + Off-Script",
        "What happens if the speaker goes off-script right after a voice-lock chains the next branches?",
    ),
    (
        "Zero-Leak Loopback Boundary",
        "Can we pair with the 6-char code and still guarantee zero bytes of meeting notes leave loopback?",
    ),
    (
        "Branch Rail + Opponent Collapse",
        "When the branch rail pops up during a pause, does it collapse the opponent card to one line?",
    ),
    (
        "Fact-Locked vs Divergent",
        "Why did it switch to fact-locked mode instead of showing three divergent branches?",
    ),
    (
        "Twin Branch Overlap Guard",
        "How do you stop twin branches when two top starters overlap over sixty-five percent?",
    ),
    (
        "Make-Before-Break Socket Rotation",
        "During a one-hour call, does make-before-break rotation drop any syllables when the socket swaps?",
    ),
]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


async def run_context_ab_suite(readme_path: Path, model: str | None) -> None:
    raw_readme = readme_path.read_text(encoding="utf-8")
    extracted = extract_context_from_notes(raw_readme)

    diag = DiagnosticsBuffer()
    tr_no_ctx = GeminiFlashTranslator(diag, model=model)
    tr_with_ctx = GeminiFlashTranslator(diag, model=model)
    tr_with_ctx.update_context(extracted.summary, extracted.vocab)

    print("============================================================================")
    print(f"  PART A — CONTEXT A/B TRANSLATION BENCHMARK ({tr_with_ctx._model})")
    print("============================================================================")
    print(f"  Context file : {readme_path} ({len(raw_readme):,} chars)")
    print(f"  Summary sent : {extracted.summary[:160]}...")
    print(f"  Vocab terms  : {len(extracted.vocab)} terms (top: {extracted.vocab[:8]})")
    print("----------------------------------------------------------------------------")

    lat_no_ctx: list[float] = []
    lat_with_ctx: list[float] = []
    cjk_leaks = 0

    try:
        for idx, (label, en_text) in enumerate(CONTEXT_AB_CASES, start=1):
            r0 = await tr_no_ctx.translate_once(en_text)
            r1 = await tr_with_ctx.translate_once(en_text)

            vi0 = r0.text_vi if r0 else "(FAILED / EMPTY)"
            vi1 = r1.text_vi if r1 else "(FAILED / EMPTY)"
            ms0 = r0.latency_ms if r0 else 0.0
            ms1 = r1.latency_ms if r1 else 0.0
            if r0:
                lat_no_ctx.append(ms0)
            if r1:
                lat_with_ctx.append(ms1)
            if contains_cjk(vi0) or contains_cjk(vi1):
                cjk_leaks += 1

            print(f"\n  [{idx}/{len(CONTEXT_AB_CASES)}] {label}")
            print(f"    EN           : {en_text}")
            print(f"    NO CONTEXT   : {vi0}  ({ms0:.1f}ms)")
            print(f"    WITH README  : {vi1}  ({ms1:.1f}ms)")
    finally:
        await tr_no_ctx.close()
        await tr_with_ctx.close()

    print("\n----------------------------------------------------------------------------")
    if lat_with_ctx:
        print(
            f"  SUMMARY (WITH README): count={len(lat_with_ctx)}/{len(CONTEXT_AB_CASES)} | "
            f"P50={statistics.median(lat_with_ctx):.1f}ms | P95={_percentile(lat_with_ctx, 95):.1f}ms | "
            f"CJK_leaks={cjk_leaks}"
        )
    else:
        print("  SUMMARY: 0 successful translations (check GEMINI_API_KEY and model name).")
    print("============================================================================")


def _load_wav_16k(wav_path: Path) -> tuple[bytes, float]:
    with wave.open(str(wav_path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"{wav_path.name}: expected 16-bit PCM WAV")
    pcm = downsample_to_pcm16_16k(raw, src_rate=rate, channels=ch)
    return pcm, (len(pcm) / 2.0) / 16000.0


async def run_audio_translation_suite(
    audio_arg: str,
    readme_path: Path,
    model: str | None,
) -> None:
    if not DEFAULT_AUDIO_DIR.is_dir():
        print(f"ERROR: Audio directory not found: {DEFAULT_AUDIO_DIR}", file=sys.stderr)
        return

    if audio_arg.lower() == "all":
        wav_files = sorted(DEFAULT_AUDIO_DIR.glob("*.wav"))
    else:
        target = DEFAULT_AUDIO_DIR / audio_arg
        if not target.is_file():
            print(f"ERROR: WAV file not found: {target}", file=sys.stderr)
            return
        wav_files = [target]

    raw_readme = readme_path.read_text(encoding="utf-8")
    extracted = extract_context_from_notes(raw_readme)

    print("\n============================================================================")
    print("  PART B — AUDIO -> GEMINI LIVE STT -> GEMINI FLASH TRANSLATION")
    print("============================================================================")

    for wf in wav_files:
        pcm_data, dur_s = _load_wav_16k(wf)
        diag = DiagnosticsBuffer()
        tr = GeminiFlashTranslator(diag, model=model)
        tr.update_context(extracted.summary, extracted.vocab)

        finals: list[str] = []

        async def _on_opp(ev: OpponentTranscriptEvent) -> None:
            if ev.is_final and ev.text.strip():
                finals.append(ev.text.strip())
                res = await tr.translate_once(ev.text.strip())
                vi = res.text_vi if res else "(FAILED)"
                ms = res.latency_ms if res else 0.0
                print(f"    [EN FINAL] {ev.text.strip()}", flush=True)
                print(f"    [VI TRANS] {vi} ({ms:.1f}ms)", flush=True)

        opp = GeminiOpponentStt(diag, on_transcript=_on_opp)
        opp.update_vocabulary(extracted.vocab)
        opp.ensure_loaded_background()
        for _ in range(50):
            if opp.is_ready:
                break
            await asyncio.sleep(0.1)

        print(f"\n  FILE: {wf.name} ({dur_s:.1f}s)", flush=True)
        frame_bytes = 640  # 20ms @ 16kHz Int16 mono
        try:
            for off in range(0, len(pcm_data), frame_bytes):
                chunk = pcm_data[off : off + frame_bytes]
                if len(chunk) < frame_bytes:
                    chunk = chunk + b"\x00" * (frame_bytes - len(chunk))
                await opp.push_pcm(chunk)
                await asyncio.sleep(0.02)

            # 2.4s silence so the 2000ms PAUSE_FINAL_MS commits cleanly
            silence = b"\x00" * frame_bytes
            for _ in range(120):
                await opp.push_pcm(silence)
                await asyncio.sleep(0.02)
            await asyncio.sleep(1.5)
        finally:
            await opp.stop()
            await tr.close()


async def main() -> int:
    ServerConfig.from_env()

    parser = argparse.ArgumentParser(description="Evaluate context-aware Gemini Flash translation.")
    parser.add_argument("--readme", type=Path, default=DEFAULT_README_PATH, help="Context file path (default: README.md)")
    parser.add_argument("--model", type=str, default=None, help="Override translator model (default: gemini-3.5-flash-lite)")
    parser.add_argument(
        "--audio",
        type=str,
        default="",
        help="Optional WAV filename from sandbox-test/audio_samples/long (e.g. L01_5s.wav or 'all')",
    )
    parser.add_argument("--skip-ab", action="store_true", help="Skip Part A text A/B suite and run only --audio")
    args = parser.parse_args()

    if not args.skip_ab:
        await run_context_ab_suite(args.readme, args.model)
    if args.audio:
        await run_audio_translation_suite(args.audio, args.readme, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
