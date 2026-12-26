"""Interactive 10-Turn Meeting Test grounded in `README.md` (Local LLM Summary + Micro-RAG + RTX 3050).

Runs 10 realistic Q&A turns about Fluencieer using `C:\\Users\\ADMIN\\Desktop\\TK\\README.md` as
meeting context. After each turn's `pause.trigger`, displays the 1-3 generated branches and
lets YOU interactively pick `1`, `2`, or `3` (which triggers `branch.lock` + chained follow-up
branches!) before committing `turn.end` into the Sliding Window.

Usage (from repo root `C:\\Users\\ADMIN\\Desktop\\TK`):
  local-server\\.venv\\Scripts\\python.exe local-server\\scripts\\demo_10_turns_readme.py

Optional non-interactive auto-pick mode:
  local-server\\.venv\\Scripts\\python.exe local-server\\scripts\\demo_10_turns_readme.py --auto-pick 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_LOCAL_SERVER_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _LOCAL_SERVER_DIR.parent
if str(_LOCAL_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_LOCAL_SERVER_DIR))

import websockets

from app.core.config import ServerConfig, load_local_dotenv
from app.main import FluencieerLocalServer

DEFAULT_README_PATH = _REPO_ROOT / "README.md"

TEN_TURNS: list[dict[str, str]] = [
    {
        "topic": "1. Tổng quan & Kiến trúc Hybrid",
        "opponent": "Can you briefly introduce Fluencieer and how its Hybrid Local-Cloud architecture works?",
        "prefix": "Sure, Fluencieer is a real-time teleprompter that combines",
    },
    {
        "topic": "2. Cam kết Zero-Leak Boundary",
        "opponent": "Our security team is worried about meeting notes leaking to the cloud. How do you guarantee privacy?",
        "prefix": "To protect privacy, zero bytes of your meeting notes or captions leave",
    },
    {
        "topic": "3. Hiệu năng trên RTX 3050",
        "opponent": "How fast is the local model on a mid-range laptop like an RTX 3050 with 4GB VRAM?",
        "prefix": "On an RTX 3050 4GB GPU, our warm three-slot latency is",
    },
    {
        "topic": "4. Cơ chế sinh nhánh & Chống bịa",
        "opponent": "How does the 3-slot Branch Engine prevent hallucinating facts or returning empty results?",
        "prefix": "We use Parallel Fact-Locking above 68 percent confidence and",
    },
    {
        "topic": "5. Gemini Live Dual-Socket STT",
        "opponent": "What happens if a Google Meet call lasts longer than Gemini Live's 10-minute WebSocket limit?",
        "prefix": "We handle that with Dual-Socket Make-Before-Break rotation at",
    },
    {
        "topic": "6. Voice-Lock & Dung sai giọng Việt",
        "opponent": "What if I mispronounce a word while reading a suggested branch aloud?",
        "prefix": "Our Voice-Lock matcher tolerates Vietnamese accents and immediately",
    },
    {
        "topic": "7. Chrome MV3 Side Panel & Hybrid VAD",
        "opponent": "How does the Chrome extension detect when I am speaking without slowing down Google Meet?",
        "prefix": "Instead of observing the whole document body, we use scoped observers and",
    },
    {
        "topic": "8. Bảo mật kết nối cục bộ & Xóa phiên",
        "opponent": "How is the local WebSocket authenticated, and what happens when I close the Meet tab?",
        "prefix": "The WebSocket only listens on localhost with a six-character pairing code and",
    },
    {
        "topic": "9. Kiểm thử & Demo cắt voice",
        "opponent": "How can we test the full pipeline end-to-end on our own machine before a real meeting?",
        "prefix": "You can run our live voice-cut demo script which streams",
    },
    {
        "topic": "10. Lộ trình Phase 5 & Phase 6",
        "opponent": "What are the next major milestones planned for Phase 5 and Phase 6?",
        "prefix": "In Phase 5 we will add local CPU translation with EnViT5 and",
    },
]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _print_branches(result: dict[str, Any], *, header: str) -> list[dict[str, Any]]:
    branches = list(result.get("branches") or [])
    print(f"\n  {header}")
    print(
        f"  Mode={result.get('mode')} | topk={result.get('topk_ms')}ms | "
        f"decode={result.get('decode_ms')}ms | total={result.get('total_ms')}ms | "
        f"overlap={result.get('max_overlap')}"
    )
    if not branches:
        print("  (Không có nhánh nào được trả về)")
    for b in branches:
        print(f"    [{b['id']}] {b['en']}")
        if b.get("gloss"):
            print(f"        gloss: {b['gloss']}")
    return branches


async def _wait_for_branch_result(
    ws: Any, expected_request_id: str, *, timeout: float = 15.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        remaining = max(0.1, deadline - time.monotonic())
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        if isinstance(raw, bytes):
            continue
        msg = json.loads(raw)
        if msg.get("type") == "branch.result":
            payload = msg.get("payload") or {}
            if payload.get("request_id") == expected_request_id:
                return payload
        elif msg.get("type") == "branch.error":
            payload = msg.get("payload") or {}
            if payload.get("request_id") == expected_request_id:
                return {"mode": "ERROR", "branches": [], "total_ms": 0.0, "max_overlap": 0.0}


async def _wait_for_type(ws: Any, expected_type: str, *, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while True:
        remaining = max(0.1, deadline - time.monotonic())
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        if isinstance(raw, bytes):
            continue
        msg = json.loads(raw)
        if msg.get("type") == expected_type:
            return msg


async def run_10_turn_test(args: argparse.Namespace) -> int:
    load_local_dotenv()
    readme_path = Path(args.context).resolve()
    if not readme_path.exists():
        print(f"[ERROR] Context file not found: {readme_path}")
        return 1

    notes_text = readme_path.read_text(encoding="utf-8")

    print("=" * 76)
    print("  FLUENCIEER — 10-TURN INTERACTIVE CONTEXT TEST (README.md + RTX 3050)")
    print("=" * 76)
    print(f"  Context file : {readme_path} ({len(notes_text):,} chars)")
    print("  Controls     : Nhập 1 / 2 / 3 để chọn nhánh (tự động chain tiếp), hoặc Enter để qua lượt.")
    print("-" * 76)

    cfg = ServerConfig(ws_port=0, llama_port=_find_free_port())
    server = FluencieerLocalServer(cfg)
    code = await server.start(enable_sidecar=True)
    ws_url = f"ws://127.0.0.1:{server.ws_server.bound_port}"
    origin = cfg.allowed_origins[0]

    seq = 0

    def next_seq() -> int:
        nonlocal seq
        seq += 1
        return seq

    turn_latencies: list[float] = []
    turn_overlaps: list[float] = []
    locked_summary: list[tuple[int, str]] = []

    try:
        async with websockets.connect(ws_url, origin=origin) as ws:
            await ws.send(json.dumps({"type": "auth.pair", "code": code}))
            auth_ok = await _wait_for_type(ws, "auth.ok")
            if auth_ok.get("type") != "auth.ok":
                print(f"[ERROR] Auth failed: {auth_ok}")
                return 1

            # 1. Load README.md -> triggers Local LLM Summary + BM25 Micro-RAG + TF-IDF vocab
            t_ctx0 = time.perf_counter()
            await ws.send(
                json.dumps(
                    {
                        "type": "context.set",
                        "seq": next_seq(),
                        "payload": {"notes": notes_text},
                    }
                )
            )
            ctx_ack = await _wait_for_type(ws, "context.ack", timeout=20.0)
            ack_p = ctx_ack.get("payload") or {}
            ctx_ms = (time.perf_counter() - t_ctx0) * 1000.0
            print(
                f"  Context Ready ({ctx_ms:.0f}ms): summary_tokens={ack_p.get('summary_tokens')} | "
                f"chunks_indexed={ack_p.get('chunks_indexed')} | vocab_count={ack_p.get('vocab_count')}"
            )
            print(f"  Top Vocab   : {ack_p.get('vocab', [])[:10]}")

            # 2. Run all 10 turns
            for idx, turn in enumerate(TEN_TURNS, start=1):
                print("\n" + "=" * 76)
                print(f"  LƯỢT {idx}/10 — {turn['topic']}")
                print(f"  Đối phương : {turn['opponent']}")
                print(f"  Bạn mở đầu : {turn['prefix']} ...")
                print("-" * 76)

                await ws.send(
                    json.dumps(
                        {
                            "type": "turn.opponent",
                            "seq": next_seq(),
                            "payload": {"text": turn["opponent"]},
                        }
                    )
                )
                # Brief pause so background prefill can warm the new opponent turn
                await asyncio.sleep(0.18)

                current_script = turn["prefix"]
                req_id = f"turn-{idx}-0"
                await ws.send(
                    json.dumps(
                        {
                            "type": "pause.trigger",
                            "seq": next_seq(),
                            "payload": {
                                "request_id": req_id,
                                "spoken_prefix": current_script,
                            },
                        }
                    )
                )
                result = await _wait_for_branch_result(ws, req_id)
                turn_latencies.append(float(result.get("total_ms") or 0.0))
                turn_overlaps.append(float(result.get("max_overlap") or 0.0))
                branches = _print_branches(result, header="GỢI Ý NHÁNH:")

                # Interactive branch selection (supports chaining 1 -> 2 -> ... or Enter to finish turn)
                chain_step = 0
                while branches:
                    if args.auto_pick is not None:
                        if chain_step == 0:
                            choice_str = str(min(args.auto_pick, len(branches)))
                            print(f"\n  [AUTO-PICK] Chọn nhánh: {choice_str}")
                        else:
                            choice_str = ""
                    else:
                        valid_keys = "/".join(str(b["id"]) for b in branches)
                        prompt_txt = (
                            f"\n  >> Chọn nhánh [{valid_keys}] để khóa & sinh tiếp, "
                            f"hoặc nhấn [Enter] để chốt lượt {idx}: "
                        )
                        choice_str = (await asyncio.to_thread(input, prompt_txt)).strip()

                    if not choice_str:
                        break
                    if not choice_str.isdigit():
                        print("  (Vui lòng nhập số nhánh 1/2/3 hoặc nhấn Enter để qua lượt)")
                        continue

                    chosen_id = int(choice_str)
                    chosen = next((b for b in branches if b["id"] == chosen_id), None)
                    if chosen is None:
                        print(f"  (Nhánh {chosen_id} không tồn tại — hãy chọn từ danh sách trên)")
                        continue

                    chain_step += 1
                    await ws.send(
                        json.dumps(
                            {
                                "type": "branch.lock",
                                "seq": next_seq(),
                                "payload": {
                                    "branch_id": chosen["id"],
                                    "text": chosen["en"],
                                    "spoken_prefix": current_script,
                                },
                            }
                        )
                    )
                    locked_msg = await _wait_for_type(ws, "branch.locked")
                    locked_p = locked_msg.get("payload") or {}
                    current_script = f"{current_script} {chosen['en']}".strip()
                    print(f"  [LOCKED #{chosen['id']}] Script hiện tại: {current_script}")

                    next_req = locked_p.get("next_request_id")
                    if next_req:
                        chained_res = await _wait_for_branch_result(ws, str(next_req))
                        turn_latencies.append(float(chained_res.get("total_ms") or 0.0))
                        turn_overlaps.append(float(chained_res.get("max_overlap") or 0.0))
                        branches = _print_branches(
                            chained_res, header=f"NHÁNH NỐI TIẾP (CHAIN #{chain_step}):"
                        )
                    else:
                        break

                # Commit final turn into Sliding Window
                await ws.send(
                    json.dumps(
                        {
                            "type": "turn.end",
                            "seq": next_seq(),
                            "payload": {"final_text": current_script},
                        }
                    )
                )
                turn_ack = await _wait_for_type(ws, "turn.ack")
                tack_p = turn_ack.get("payload") or {}
                locked_summary.append((idx, current_script))
                print(
                    f"  [TURN {idx} COMMITTED] window_tokens={tack_p.get('window_tokens')} | "
                    f"evicted={tack_p.get('evicted_turns')}"
                )

            # 3. Clean FR-15 teardown & final report
            await ws.send(json.dumps({"type": "session.end", "seq": next_seq(), "payload": {}}))
            wiped = await _wait_for_type(ws, "session.wiped")
            wipe_ms = (wiped.get("payload") or {}).get("wipe_ms", 0.0)

            print("\n" + "=" * 76)
            print("  TỔNG KẾT 10 LƯỢT TEST VỚI README.md")
            print("=" * 76)
            if turn_latencies:
                p50 = statistics.median(turn_latencies)
                p95 = sorted(turn_latencies)[max(0, int(len(turn_latencies) * 0.95) - 1)]
                avg_ov = sum(turn_overlaps) / len(turn_overlaps)
                print(
                    f"  Tổng lượt sinh nhánh : {len(turn_latencies)} | "
                    f"P50={p50:.1f}ms | P95={p95:.1f}ms | Avg Overlap={avg_ov:.2f} | "
                    f"Wipe={wipe_ms}ms"
                )
            print("-" * 76)
            for t_idx, text in locked_summary:
                print(f"  Lượt {t_idx:2d}: {text}")
            print("=" * 76)
    finally:
        await server.stop()

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 10-turn context test using README.md")
    parser.add_argument("--context", default=str(DEFAULT_README_PATH), help="Path to context .md/.txt file")
    parser.add_argument(
        "--auto-pick",
        type=int,
        default=None,
        choices=[1, 2, 3],
        help="Optional non-interactive mode: automatically pick branch 1/2/3 on every turn",
    )
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_10_turn_test(args)))


if __name__ == "__main__":
    main()
