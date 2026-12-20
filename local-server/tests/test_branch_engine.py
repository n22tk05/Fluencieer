"""Unit & WS integration tests for BranchEngine (parallel Fact-Locking, Confidence Floor, Cancel)."""

from __future__ import annotations

import asyncio
import json

import httpx
import websockets

from _runner import run_file

from app.branch_engine import BranchEngine
from app.config import ServerConfig
from app.diagnostics import DiagnosticsBuffer
from app.gloss_trie import GlossTrie
from app.main import FluencieerLocalServer


def _sse_body(tokens: list[str], *, stopped_limit: bool = False) -> bytes:
    lines = []
    for tok in tokens:
        lines.append(f"data: {json.dumps({'content': tok, 'stop': False})}\n\n")
    lines.append(
        f"data: {json.dumps({'content': '', 'stop': True, 'stopped_limit': stopped_limit})}\n\n"
    )
    return "".join(lines).encode("utf-8")


async def test_branch_engine_parallel_fact_locking_and_3slot_prefill() -> None:
    prefilled_slots: list[int] = []
    stream_slots: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("n_predict") == 0:
            prefilled_slots.append(body["id_slot"])
            return httpx.Response(200, json={"content": ""})
        if body.get("n_probs", 0) > 0:
            # High top1 prob (>= 0.88) triggers parallel Fact-Locking
            return httpx.Response(
                200,
                json={
                    "content": " ibuprofen",
                    "completion_probabilities": [
                        {
                            "top_logprobs": [
                                {"token": " ibuprofen", "prob": 0.91},
                                {"token": " aspirin", "prob": 0.04},
                            ]
                        }
                    ],
                },
            )
        slot_id = body["id_slot"]
        stream_slots.append(slot_id)
        if slot_id == 0:
            return httpx.Response(200, content=_sse_body([" for", " my", " lower", " stomach", " pain."]))
        return httpx.Response(200, content=_sse_body([" over", " the", " past", " three", " days."]))

    diag = DiagnosticsBuffer()
    trie = GlossTrie({"ibuprofen": "thuốc giảm đau ibuprofen", "stomach": "bụng / dạ dày"})

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(handler)
    ) as client:
        engine = BranchEngine(lambda: client, trie, diag, num_slots=3, prefill_debounce_s=0.0)
        await engine.prefill_all_slots("prompt-prefix")
        assert sorted(prefilled_slots) == [0, 1, 2]

        partials: list[tuple[str, int, str]] = []

        async def on_partial(req_id: str, branch_id: int, text: str) -> None:
            partials.append((req_id, branch_id, text))

        res = await engine.generate_branches(
            request_id="req-fact",
            prompt="prompt-prefix",
            spoken_prefix="I've been taking",
            on_partial=on_partial,
        )

    assert res.mode.startswith("FACT-LOCKED")
    assert sorted(stream_slots) == [0, 1]
    assert len(res.branches) == 2
    assert res.branches[0].en == "ibuprofen for my lower stomach pain"
    assert "ibuprofen:" in res.branches[0].gloss
    assert len(partials) >= 2


async def test_branch_engine_divergent_confidence_floor_drops_junk() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("n_probs", 0) > 0:
            return httpx.Response(
                200,
                json={
                    "content": " unresponsive",
                    "completion_probabilities": [
                        {
                            "top_logprobs": [
                                {"token": " unresponsive", "prob": 0.45},
                                {"token": " sticky", "prob": 0.30},
                                {"token": " Mr", "prob": 0.02},  # below 0.05 floor -> dropped
                            ]
                        }
                    ],
                },
            )
        if body["prompt"].endswith(" unresponsive"):
            return httpx.Response(200, content=_sse_body([" checkout", " button", " on", " Safari."]))
        return httpx.Response(200, content=_sse_body([" overlay", " blocking", " touch", " events."]))

    diag = DiagnosticsBuffer()
    trie = GlossTrie({"checkout button": "nút thanh toán", "safari": "trình duyệt Safari"})

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(handler)
    ) as client:
        engine = BranchEngine(lambda: client, trie, diag, num_slots=3)
        res = await engine.generate_branches(
            request_id="req-div",
            prompt="prompt",
            spoken_prefix="for UI-104 I fixed the",
        )

    assert res.mode == "DIVERGENT"
    assert len(res.branches) == 2
    assert all("Mr" not in b.en for b in res.branches)


async def test_ws_phase2_context_vocab_and_session_end_wipe() -> None:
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


async def test_context_prompt_and_branch_engine_have_no_double_space_and_block_cjk_partials() -> None:
    from app.context_manager import ContextManager

    ctx = ContextManager()
    ctx.set_summary("Ticket UI-104 fixed Safari checkout button.")
    ctx.add_opponent_turn("Can you update us on UI-104?")
    prompt = ctx.build_completion_prompt("Sure, I fixed the ")
    assert not prompt.endswith(" ")

    seen_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["prompt"])
        if body.get("n_probs", 0) > 0:
            return httpx.Response(
                200,
                json={
                    "content": " checkout",
                    "completion_probabilities": [
                        {
                            "top_logprobs": [
                                {"token": " checkout", "prob": 0.90},
                            ]
                        }
                    ],
                },
            )
        if body["id_slot"] == 0:
            # Slot 0 leaks CJK mid-stream -> must abort and NOT emit CJK partial
            return httpx.Response(200, content=_sse_body([" button", " 部署", " now"]))
        return httpx.Response(200, content=_sse_body([" button", " on", " Safari."]))

    partials: list[str] = []

    async def on_partial(_req_id: str, _bid: int, text: str) -> None:
        partials.append(text)

    diag = DiagnosticsBuffer()
    trie = GlossTrie({"checkout": "trang thanh toán", "safari": "trình duyệt Safari"})
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(handler)
    ) as client:
        engine = BranchEngine(lambda: client, trie, diag, num_slots=2)
        res = await engine.generate_branches(
            request_id="req-cjk",
            prompt=prompt,
            spoken_prefix="Sure, I fixed the",
            on_partial=on_partial,
        )

    assert all("  " not in p.split("<|im_start|>assistant\n")[-1] for p in seen_prompts)
    assert all("部署" not in p for p in partials)
    # Slot 1 survives even when slot 0 aborted on CJK leak (H-4 fix)
    assert len(res.branches) == 1
    assert res.branches[0].en == "checkout button on Safari"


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
            # Send branch.lock while pause.trigger is still blocked on gate
            await ws.send(
                json.dumps(
                    {
                        "type": "branch.lock",
                        "seq": 11,
                        "payload": {"branch_id": 1, "text": "checkout button"},
                    }
                )
            )
            reply = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
            assert reply["type"] == "branch.locked"
            assert reply["seq"] == 11
    finally:
        gate.set()
        await app.stop()


async def test_low_prob_relative_floor_and_grounded_fallback() -> None:
    """When top1_prob < 0.15 (open-ended turn), keep 2-3 relative branches at conservative temps;
    if all starter branches get filtered out, run 1 grounded low-temp free-decode fallback."""
    temps_seen: list[float] = []

    def handler_lowp(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("n_probs", 0) > 0:
            return httpx.Response(
                200,
                json={
                    "content": " for",
                    "completion_probabilities": [
                        {
                            "top_logprobs": [
                                {"token": " for", "prob": 0.06},
                                {"token": " about", "prob": 0.04},
                                {"token": " regarding", "prob": 0.025},
                                {"token": " xyz", "prob": 0.004},  # below 0.008 sanity floor -> dropped
                            ]
                        }
                    ],
                },
            )
        temps_seen.append(float(body["temperature"]))
        if body["prompt"].endswith(" for"):
            return httpx.Response(200, content=_sse_body([" your", " help", " today."]))
        if body["prompt"].endswith(" about"):
            return httpx.Response(200, content=_sse_body([" the", " release", " plan."]))
        return httpx.Response(200, content=_sse_body([" the", " Safari", " fix."]))

    diag = DiagnosticsBuffer()
    trie = GlossTrie({"safari": "trình duyệt Safari"})
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(handler_lowp)
    ) as client:
        engine = BranchEngine(lambda: client, trie, diag, num_slots=3)
        res = await engine.generate_branches(
            request_id="req-lowp",
            prompt="prompt",
            spoken_prefix="thank you",
        )

    assert res.mode == "DIVERGENT-LOWP(p1=6%)"
    assert len(res.branches) == 3
    assert all(t <= 0.28 for t in temps_seen)

    # Case 2: All starter branches fail filter -> grounded low-temp free-decode fallback rescues UI
    call_count = 0

    def handler_fallback(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        body = json.loads(request.content.decode("utf-8"))
        if body.get("n_probs", 0) > 0:
            return httpx.Response(
                200,
                json={
                    "content": " the",
                    "completion_probabilities": [
                        {"top_logprobs": [{"token": " the", "prob": 0.05}]}
                    ],
                },
            )
        call_count += 1
        if call_count == 1:
            # First starter branch returns CJK -> filtered out
            return httpx.Response(200, content=_sse_body([" 测试"]))
        # Grounded free-decode fallback (no forced starter, temp=0.15)
        assert body["temperature"] == 0.15
        return httpx.Response(200, content=_sse_body([" for", " your", " quick", " help."]))

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(handler_fallback)
    ) as client:
        engine = BranchEngine(lambda: client, trie, diag, num_slots=3)
        res2 = await engine.generate_branches(
            request_id="req-fb",
            prompt="prompt",
            spoken_prefix="thank you",
        )

    assert res2.mode.endswith("+FALLBACK")
    assert len(res2.branches) == 1
    assert res2.branches[0].en == "for your quick help"
    assert res2.branches[0].speak_reason == "grounded_fallback"


async def test_content_guided_intent_branching_uses_distinct_rag_slots_and_no_topk_probe() -> None:
    """Content-Guided Intent Branching runs 3 parallel slots steered by 3 distinct RAG chunks
    (carrying `intent_label` & `source_snippet`) with ZERO serial `n_probs` top-k probe."""
    from datetime import date
    from app.context_manager import ContextManager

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
    ctx.set_meeting_notes(notes)
    slot_prompts = ctx.build_intent_branch_prompts("Now let me tell you about Fluencieer", num_slots=3)
    assert len(slot_prompts) == 3
    assert all(sp.from_rag for sp in slot_prompts)
    # All 3 slots share identical Pinned Prefix + Dialogue KV head
    heads = [sp.prompt.split("\n\nRelevant Document Context:")[0] for sp in slot_prompts]
    assert len(set(heads)) == 1
    assert len({sp.intent_label for sp in slot_prompts}) >= 2

    seen_n_probs = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_n_probs
        body = json.loads(request.content.decode("utf-8"))
        if body.get("n_probs", 0) > 0:
            seen_n_probs += 1
        sid = body["id_slot"]
        replies = [
            [" it", " runs", " Qwen2.5", " locally", " with", " zero", " data", " leak."],
            [" we", " just", " added", " Deepgram", " Nova-3", " for", " clearer", " English", " STT."],
            [" next", " we", " will", " run", " the", " 60-minute", " soak", " test", " on", " Meet."],
        ]
        return httpx.Response(200, content=_sse_body(replies[sid]))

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
    assert all(b.intent_label for b in res.branches)
    assert all(b.source_snippet for b in res.branches)


if __name__ == "__main__":
    run_file(globals())
