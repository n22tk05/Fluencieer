"""Unit & WS integration tests for BranchEngine (Direction A: Standalone Intent-Guided Cues)."""

from __future__ import annotations

import asyncio
import json
from datetime import date

import httpx
import websockets

from _runner import run_file

from app.llm.branch_engine import BranchEngine
from app.core.config import ServerConfig
from app.memory.context_manager import ContextManager
from app.core.diagnostics import DiagnosticsBuffer
from app.llm.gloss_trie import GlossTrie
from app.main import FluencieerLocalServer


def _sse_body(tokens: list[str], *, stopped_limit: bool = False) -> bytes:
    lines = [f"data: {json.dumps({'content': tok, 'stop': False})}\n\n" for tok in tokens]
    lines.append(
        f"data: {json.dumps({'content': '', 'stop': True, 'stopped_limit': stopped_limit})}\n\n"
    )
    return "".join(lines).encode("utf-8")


async def test_intent_branching_uses_distinct_rag_slots_and_zero_topk_probe() -> None:
    """3 parallel GPU slots share identical KV-cache head, use distinct RAG chunks,
    emit complete sentences ending in '.', and run ZERO serial `n_probs` probes."""
    ctx = ContextManager(today_provider=lambda: date(2026, 12, 20))
    notes = (
        "GitHub Repo Overview (n22tk05/Fluencieer)\n\n"
        "### Project Overview (README)\n"
        "Fluencieer runs Qwen2.5-3B locally on RTX 3050 so zero meeting documents leave 127.0.0.1.\n\n"
        "### Commits 2026-12-20 (today)\n"
        "- feat(stt): add Deepgram Nova-3 streaming STT backend for accented English.\n\n"
        "### #4 [open] perf(phase-6): run 60-minute soak test | updated 2026-12-19 (yesterday)\n"
        "- Verify 60-minute continuous run with GPU VRAM under 2.4 GB and Google Meet 720p."
    )
    ctx.ingest_document(notes)
    slot_prompts = ctx.build_intent_branch_prompts(
        "Now let me tell you about Fluencieer", num_slots=3
    )
    assert len(slot_prompts) == 3
    assert all(sp.from_rag for sp in slot_prompts)
    # Assistant turn starts clean (no mid-sentence STT splicing)
    assert all(sp.prompt.endswith("<|im_start|>assistant\n") for sp in slot_prompts)
    # All 3 slots share identical Pinned Prefix + Dialogue KV head
    heads = [sp.prompt.split("\n\nRelevant Document Context:")[0] for sp in slot_prompts]
    assert len(set(heads)) == 1
    assert len({sp.intent_label for sp in slot_prompts}) >= 2

    seen_n_probs = 0
    replies = [
        ["Fluencieer", " runs", " Qwen2.5", " locally", " with", " zero", " data", " leak."],
        ["We", " just", " added", " Deepgram", " Nova-3", " for", " clearer", " English", " STT."],
        ["Next", " we", " will", " run", " the", " 60-minute", " soak", " test", " on", " Meet."],
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_n_probs
        body = json.loads(request.content.decode("utf-8"))
        if body.get("n_probs", 0) > 0:
            seen_n_probs += 1
        return httpx.Response(200, content=_sse_body(replies[body["id_slot"]]))

    diag = DiagnosticsBuffer()
    trie = GlossTrie({"soak test": "kiểm thử bền bỉ"})
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(handler)
    ) as client:
        engine = BranchEngine(lambda: client, trie, diag, num_slots=3)
        res = await engine.generate_branches(
            request_id="req-intent",
            prompt="",
            spoken_prefix="Now let me tell you about Fluencieer",
            slot_prompts=slot_prompts,
        )

    assert seen_n_probs == 0
    assert res.mode.startswith("INTENT-RAG(")
    assert len(res.branches) == 3
    assert all(b.en.endswith(".") for b in res.branches)
    assert all(b.intent_label and b.source_snippet for b in res.branches)
    assert "soak test:" in res.branches[2].gloss


async def test_intent_branching_blocks_cjk_and_dedups_similar_slots() -> None:
    """CJK leaks are dropped cleanly without emitting partials, and near-duplicate slots collapse."""
    ctx = ContextManager()
    slot_prompts = ctx.build_intent_branch_prompts("We fixed the bug", num_slots=3)
    partials: list[str] = []

    async def on_partial(_req_id: str, _bid: int, text: str) -> None:
        partials.append(text)

    replies = [
        ["部署", " now."],  # CJK leak -> dropped
        ["We", " fixed", " the", " checkout", " button", " on", " Safari."],
        ["We", " fixed", " checkout", " button", " on", " Safari."],  # Near-duplicate -> deduped
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, content=_sse_body(replies[body["id_slot"]]))

    diag = DiagnosticsBuffer()
    trie = GlossTrie({"checkout": "trang thanh toán", "safari": "trình duyệt Safari"})
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(handler)
    ) as client:
        engine = BranchEngine(lambda: client, trie, diag, num_slots=3)
        res = await engine.generate_branches(
            request_id="req-guard",
            prompt="",
            spoken_prefix="We fixed the bug",
            slot_prompts=slot_prompts,
            on_partial=on_partial,
        )

    assert all("部署" not in p for p in partials)
    assert len(res.branches) == 1
    assert res.branches[0].en == "We fixed the checkout button on Safari."


async def test_ws_context_vocab_and_session_end_wipe() -> None:
    cfg = ServerConfig(
        ws_port=0,
        extension_id="fluencieertestid0000000000000000",
    )
    app = FluencieerLocalServer(cfg)
    code = await app.start(enable_sidecar=False)
    url = f"ws://127.0.0.1:{app.ws_server.bound_port}"
    origin = cfg.allowed_origins[0]

    try:
        async with websockets.connect(url, origin=origin) as ws:
            await ws.send(json.dumps({"type": "auth.pair", "code": code}))
            auth_ok = json.loads(await ws.recv())
            assert auth_ok["type"] == "auth.ok"

            await ws.send(
                json.dumps(
                    {
                        "type": "context.set",
                        "seq": 1,
                        "payload": {
                            "notes": "Ticket UI-104: fixed Safari checkout button sticky overlay.",
                        },
                    }
                )
            )
            ctx_ack = json.loads(await ws.recv())
            assert ctx_ack["type"] == "context.ack"
            assert ctx_ack["payload"]["vocab_count"] >= 3
            assert isinstance(ctx_ack["payload"]["vocab"], list)
            assert len(ctx_ack["payload"]["vocab"]) == ctx_ack["payload"]["vocab_count"]

            await ws.send(json.dumps({"type": "session.end", "seq": 2, "payload": {}}))
            wiped = json.loads(await ws.recv())
            assert wiped["type"] == "session.wiped"
            assert wiped["payload"]["wipe_ms"] < 1000.0
            assert app.context.vocab_terms == []
            assert app.branch_engine._last_prefilled_hash is None
    finally:
        await app.stop()


async def test_ws_pause_trigger_is_preempted_concurrently_by_branch_lock() -> None:
    cfg = ServerConfig(
        ws_port=0,
        extension_id="fluencieertestid0000000000000000",
    )
    app = FluencieerLocalServer(cfg)
    gate = asyncio.Event()

    async def _slow_generate(**kwargs):
        await gate.wait()
        raise AssertionError("Should have been cancelled by branch.lock")

    app.branch_engine.generate_branches = _slow_generate  # type: ignore[method-assign]
    code = await app.start(enable_sidecar=False)
    url = f"ws://127.0.0.1:{app.ws_server.bound_port}"
    origin = cfg.allowed_origins[0]

    try:
        async with websockets.connect(url, origin=origin) as ws:
            await ws.send(json.dumps({"type": "auth.pair", "code": code}))
            assert json.loads(await ws.recv())["type"] == "auth.ok"

            await ws.send(
                json.dumps(
                    {
                        "type": "pause.trigger",
                        "seq": 10,
                        "payload": {"request_id": "r-slow", "spoken_prefix": "I fixed the"},
                    }
                )
            )
            await asyncio.sleep(0.02)
            await ws.send(
                json.dumps(
                    {
                        "type": "branch.lock",
                        "seq": 11,
                        "payload": {"branch_id": 1, "text": "We fixed the checkout button."},
                    }
                )
            )
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
            assert reply["type"] == "branch.locked"
            assert reply["seq"] == 11
            assert reply["payload"]["next_request_id"] is None
            assert reply["payload"]["turn_complete"] is False
    finally:
        gate.set()
        await app.stop()


if __name__ == "__main__":
    run_file(globals())
