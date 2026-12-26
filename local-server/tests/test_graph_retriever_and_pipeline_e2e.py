"""End-to-end & integration tests for Phases 2–4: GraphRetriever, unified shared_head KV-cache,
1-2 sentence BranchEngine continuity, and FluencieerLocalServer (`main.py`) pipeline wiring."""

from __future__ import annotations

import asyncio
import json
import math
import struct
import time
from collections.abc import Sequence
from datetime import date
from typing import Any

import httpx
import numpy as np
from _runner import run_file

from app.llm.branch_engine import BranchEngine, DEFAULT_N_PREDICT, SLOT_TEMPERATURES
from app.core.config import ServerConfig
from app.memory.context_manager import ContextManager, MAX_SUBGRAPH_TOKENS, estimate_tokens
from app.core.diagnostics import DiagnosticsBuffer
from app.stt.gemini_stt import SttTranscriptEvent
from app.llm.gloss_trie import GlossTrie
from app.knowledge.graph_retriever import GraphRetriever
from app.knowledge.knowledge_graph import (
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    build_knowledge_graph_fallback,
)
from app.main import FluencieerLocalServer
from app.stt.opponent_stt import OpponentTranscriptEvent
from app.knowledge.semantic_embedder import _l2_normalize
from app.stt.turn_classifier import DEFAULT_SAMPLE_RATE, TurnState
from app.core.ws_server import ClientEnvelope


class _MockGraphEmbedder:
    """Deterministic 6-dim embedder: 0=stt/latency, 1=keyterm, 2=vram/soak, 3=pgbouncer, 4=safari, 5=catering."""

    @property
    def available(self) -> bool:
        return True

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        low = text.lower()
        v = np.array(
            [
                1.0 if any(k in low for k in ("deepgram", "nova", "stt", "180ms")) else 0.0,
                1.0 if any(k in low for k in ("keyterm", "proper noun", "boosting", "accuracy")) else 0.0,
                1.0 if any(k in low for k in ("vram", "soak", "rtx", "3050", "qwen", "60-minute")) else 0.0,
                1.0 if any(k in low for k in ("pgbouncer", "pool", "connection", "inc-4092")) else 0.0,
                1.0 if any(k in low for k in ("safari", "checkout", "ui-104", "overlay")) else 0.0,
                1.0 if any(k in low for k in ("catering", "lunch", "payroll", "parking")) else 0.0,
            ],
            dtype=np.float32,
        )
        if float(np.linalg.norm(v)) < 1e-6:
            v = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.0], dtype=np.float32)
        return _l2_normalize(v)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray | None:
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray | None:
        return self._vec(query)


def _build_sample_graph() -> KnowledgeGraph:
    nodes = [
        GraphNode.create(
            node_id="stt",
            node_type="feature",
            title="Deepgram Nova-3 STT",
            summary="Streams user speech over Deepgram Nova-3 with keyterm boosting.",
            facts=[
                "Deepgram Nova-3 reduced user STT latency to 180ms.",
                "Keyterm boosting improves proper noun transcription accuracy.",
            ],
            terms=["Deepgram Nova-3", "STT", "keyterm"],
            source_ref="Feature: STT",
        ),
        GraphNode.create(
            node_id="soak",
            node_type="issue",
            title="Phase 6 Soak Test",
            summary="Verifies 60-minute stability and RTX 3050 VRAM budget.",
            facts=[
                "Qwen2.5-3B Q4_K_M stays within RTX 3050 VRAM budget during Deepgram streaming.",
                "Make-Before-Break WSS rotation prevents dropped captions every 8:45.",
            ],
            terms=["RTX 3050", "Qwen2.5-3B", "VRAM", "WSS"],
            source_ref="#4 Phase 6",
        ),
        GraphNode.create(
            node_id="pgbouncer",
            node_type="issue",
            title="PgBouncer Pool Tuning",
            summary="Resolves INC-4092 connection spikes in staging.",
            facts=["PgBouncer pool size was increased to 60 for Deepgram telemetry writes."],
            terms=["PgBouncer", "INC-4092"],
            source_ref="INC-4092",
        ),
        GraphNode.create(
            node_id="catering",
            node_type="concept",
            title="Office Lunch Catering",
            summary="Friday lunch parking and catering schedule.",
            facts=["Office catering arrives at noon in the south parking lot."],
            terms=["Catering"],
            source_ref="Admin",
        ),
    ]
    edges = [
        GraphEdge(src="stt", dst="soak", rel="has_feature", weight=0.95),
        GraphEdge(src="stt", dst="pgbouncer", rel="modified_by", weight=0.50),
        GraphEdge(src="stt", dst="catering", rel="related_to", weight=0.90),  # irrelevant neighbor!
    ]
    return KnowledgeGraph(
        nodes=nodes,
        edges=edges,
        hotwords=["Fluencieer", "Deepgram Nova-3", "Qwen2.5-3B", "PgBouncer", "RTX 3050", "WASAPI"],
        builder="gemini",
    )


def _pcm16_tones(tones: list[tuple[float, float]], *, duration_ms: int = 120) -> bytes:
    n = int(DEFAULT_SAMPLE_RATE * duration_ms / 1000)
    samples = []
    for i in range(n):
        v = sum(amp * math.sin(2.0 * math.pi * f * i / DEFAULT_SAMPLE_RATE) for f, amp in tones)
        samples.append(int(max(-32767, min(32767, v * 32767.0))))
    return struct.pack(f"<{n}h", *samples)


def _sse_body(tokens: list[str], *, stopped_limit: bool = False) -> bytes:
    lines = [f"data: {json.dumps({'content': tok, 'stop': False})}\n\n" for tok in tokens]
    lines.append(
        f"data: {json.dumps({'content': '', 'stop': True, 'stopped_limit': stopped_limit})}\n\n"
    )
    return "".join(lines).encode("utf-8")


def test_graph_retriever_1hop_relevance_floor_sticky_inertia_and_seed_promotion() -> None:
    graph = _build_sample_graph()
    retriever = GraphRetriever(embedder=_MockGraphEmbedder())
    assert retriever.ingest(graph) == 4
    assert retriever.has_graph is True

    # 1. Seed selection + hard RELEVANCE_FLOOR excludes unrelated `catering` despite mention_count==0
    sub = retriever.retrieve_subgraph("How is Deepgram Nova-3 STT keyterm accuracy performing?", max_neighbors=2)
    assert sub is not None
    assert sub.seed_node_id == "stt"
    assert "soak" in sub.neighbor_ids
    assert "catering" not in sub.neighbor_ids
    assert estimate_tokens(sub.formatted) <= MAX_SUBGRAPH_TOKENS

    # 2. Sticky-topic inertia on < 2 content words keeps previous seed
    sticky = retriever.retrieve_subgraph("actually, so", prev_seed_id="stt", max_neighbors=2)
    assert sticky is not None
    assert sticky.seed_node_id == "stt"

    # 3. Exhaust all facts on `stt` -> seed promotion promotes highest-scoring unsaid neighbor (`soak`)
    stt_node = graph.node_by_id("stt")
    assert stt_node is not None
    for f in stt_node.facts:
        f.covered = True
    stt_node.mention_count = 1
    promoted = retriever.retrieve_subgraph("Tell me more about Deepgram Nova-3 STT", max_neighbors=2)
    assert promoted is not None
    assert promoted.seed_node_id == "soak"
    assert "reduced user STT latency" not in promoted.formatted


def test_graph_retriever_mark_covered_interim_vs_turn_end_and_fr15_embedding_wipe() -> None:
    graph = _build_sample_graph()
    retriever = GraphRetriever(embedder=_MockGraphEmbedder())
    retriever.ingest(graph)

    stt_node = graph.node_by_id("stt")
    assert stt_node is not None
    assert retriever._node_embeddings is not None
    assert retriever._fact_embeddings is not None
    node_emb_ref = retriever._node_embeddings
    fact_emb_ref = retriever._fact_embeddings
    assert float(np.linalg.norm(node_emb_ref)) > 0.0
    assert float(np.linalg.norm(fact_emb_ref)) > 0.0

    # Short < 4 word interim NEVER marks facts covered or bumps mention_count
    assert retriever.mark_covered("Deepgram Nova-3", is_turn_end=False) == []
    assert stt_node.facts[0].covered is False
    assert stt_node.mention_count == 0

    # Full interim marks matching fact covered (< 2ms), does NOT bump mention_count yet
    t0 = time.perf_counter()
    newly = retriever.mark_covered(
        "Deepgram Nova-3 reduced user STT latency to 180ms on staging",
        is_turn_end=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 20.0
    assert len(newly) >= 1
    assert stt_node.facts[0].covered is True
    assert stt_node.mention_count == 0

    # TURN_END bumps mention_count once and filters covered fact out of subsequent retrieval
    retriever.mark_covered(
        "Deepgram Nova-3 reduced user STT latency to 180ms on staging",
        is_turn_end=True,
    )
    assert stt_node.mention_count == 1
    sub_after = retriever.retrieve_subgraph("What else about Deepgram Nova-3 STT?")
    assert sub_after is not None
    assert "reduced user STT latency to 180ms" not in sub_after.formatted
    assert "Keyterm boosting improves proper noun" in sub_after.formatted

    # FR-15 wipe zero-fills numpy embedding arrays in place and wipes graph
    wipe_ms = retriever.wipe()
    assert 0.0 <= wipe_ms < 25.0
    assert retriever.has_graph is False
    assert retriever.node_count == 0
    assert float(np.max(np.abs(node_emb_ref))) == 0.0
    assert float(np.max(np.abs(fact_emb_ref))) == 0.0
    assert graph.nodes == []


def test_context_manager_shared_head_kv_invariance_with_graph_and_fallback() -> None:
    ctx = ContextManager(today_provider=lambda: date(2026, 12, 20))
    ctx._graph_retriever = GraphRetriever(embedder=_MockGraphEmbedder())
    graph = _build_sample_graph()
    assert ctx.set_knowledge_graph(graph) == 4
    assert ctx.has_knowledge_graph is True
    assert 1 <= len(ctx.vocab_terms) <= 15

    # Unified shared_head strips fillers and stays 100% byte-for-byte identical across all 3 slots!
    raw_spoken = "Um, so about, uh, Deepgram Nova-3 latency"
    shared_head, subgraph = ctx.build_shared_head(raw_spoken)
    assert subgraph is not None
    assert "Active Knowledge Context:" in shared_head
    assert "um," not in shared_head.lower()
    assert "uh," not in shared_head.lower()
    assert "Me (speaking now): so about, Deepgram Nova-3 latency" in shared_head

    slot_prompts = ctx.build_intent_branch_prompts(raw_spoken, num_slots=3)
    assert [sp.intent_label for sp in slot_prompts] == ["Tiếp ý", "Mở rộng", "Bước tiếp"]
    assert all(sp.from_rag for sp in slot_prompts)
    # Every slot prompt MUST start with the exact same `shared_head` (real KV-cache invariance!)
    slot_heads = [sp.prompt.split("\nDirection:")[0] for sp in slot_prompts]
    assert len(set(slot_heads)) == 1
    assert slot_heads[0] == shared_head
    assert estimate_tokens(slot_prompts[0].prompt) <= 1900

    # clear_dialogue() resets coverage/mention_count while preserving the graph
    ctx.mark_spoken_covered("Deepgram Nova-3 reduced user STT latency to 180ms.", is_turn_end=True)
    assert graph.node_by_id("stt").mention_count == 1  # type: ignore[union-attr]
    ctx.clear_dialogue()
    assert ctx.has_knowledge_graph is True
    assert graph.node_by_id("stt").mention_count == 0  # type: ignore[union-attr]
    assert all(not f.covered for f in graph.node_by_id("stt").facts)  # type: ignore[union-attr]

    # wipe() destroys graph + embeddings and falls back cleanly to LocalDocumentRetriever if re-ingested
    ctx.wipe()
    assert ctx.has_knowledge_graph is False
    ctx.ingest_document("### #4 [open] perf(phase-6): 60-minute soak test\nVerify RTX 3050 VRAM stays low.")
    fb_head, fb_sub = ctx.build_shared_head("Let us discuss the 60-minute soak test")
    assert fb_sub is None
    assert "Relevant Document Context:" in fb_head
    fb_slots = ctx.build_intent_branch_prompts("Let us discuss the 60-minute soak test", num_slots=3)
    assert all(sp.prompt.split("\nDirection:")[0] == fb_head for sp in fb_slots)


async def test_branch_engine_spoken_thought_temps_and_novelty_anti_repeat() -> None:
    ctx = ContextManager(today_provider=lambda: date(2026, 12, 20))
    ctx._graph_retriever = GraphRetriever(embedder=_MockGraphEmbedder())
    ctx.set_knowledge_graph(_build_sample_graph())
    spoken_prefix = "We tuned PgBouncer pool"
    last_user_turn = "Deepgram Nova-3 cut user latency to 180ms."
    slot_prompts = ctx.build_intent_branch_prompts(spoken_prefix, num_slots=3)

    seen_payloads: list[dict[str, Any]] = []
    # Slot 0: Rich 2-sentence continuation echoing subject -> KEPT (novelty ratio high)
    # Slot 1: Near-verbatim echo of `last_user_turn` -> REJECTED (> 0.65 overlap of branch content words)
    # Slot 2: Hits n_predict limit mid-sentence #2 -> cleanly falls back to complete sentence #1
    slot_responses = [
        (
            [
                "We", " tuned", " PgBouncer", " pool", " size", " to", " 60", " on", " staging.",
                " That", " eliminated", " connection", " spikes", " during", " load", " testing.",
            ],
            False,
        ),
        (
            ["Deepgram", " Nova-3", " cut", " user", " latency", " to", " 180ms."],
            False,
        ),
        (
            [
                "Next", " we", " will", " run", " the", " 60-minute", " soak", " test.",
                " We", " also", " plan", " to", " verify", " because",
            ],
            True,
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        tokens, hit_limit = slot_responses[body["id_slot"]]
        return httpx.Response(200, content=_sse_body(tokens, stopped_limit=hit_limit))

    diag = DiagnosticsBuffer()
    trie = GlossTrie({"soak test": "kiểm thử bền bỉ"})
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(handler)
    ) as client:
        engine = BranchEngine(lambda: client, trie, diag, num_slots=3)
        res = await engine.generate_branches(
            request_id="req-step4",
            prompt="",
            spoken_prefix=spoken_prefix,
            last_user_turn=last_user_turn,
            slot_prompts=slot_prompts,
        )

    assert len(seen_payloads) == 3
    by_slot = {p["id_slot"]: p for p in seen_payloads}
    assert all(p["n_predict"] == DEFAULT_N_PREDICT == 40 for p in seen_payloads)
    assert (
        by_slot[0]["temperature"],
        by_slot[1]["temperature"],
        by_slot[2]["temperature"],
    ) == SLOT_TEMPERATURES

    # Slot 0 (2-sentence thought) & Slot 2 (clean fallback to sentence #1) kept; Slot 1 (echo) dropped
    assert len(res.branches) == 2
    assert res.branches[0].en == (
        "We tuned PgBouncer pool size to 60 on staging. "
        "That eliminated connection spikes during load testing."
    )
    assert res.branches[1].en == "Next we will run the 60-minute soak test."


async def test_main_pipeline_step1_graph_skip_summary_and_aligned_prefill() -> None:
    cfg = ServerConfig(ws_port=0, extension_id="fluencieertestid0000000000000000")
    server = FluencieerLocalServer(cfg)
    try:
        # Build a Gemini graph with a `project` node summary so `summarize_notes_local` must be skipped
        gemini_graph = KnowledgeGraph(
            nodes=[
                GraphNode.create(
                    node_id="proj",
                    node_type="project",
                    title="Fluencieer",
                    summary="Fluencieer runs Qwen2.5-3B locally on RTX 3050 for live Google Meet coaching.",
                    facts=["Uses Deepgram Nova-3 with keyterm boosting for accented English."],
                    terms=["Fluencieer", "Qwen2.5-3B", "RTX 3050", "Deepgram Nova-3"],
                    source_ref="README",
                )
            ],
            edges=[],
            hotwords=[f"TechTerm{i:02d}" for i in range(30)] + ["Fluencieer", "Deepgram Nova-3"],
            builder="gemini",
        )

        async def _fake_graph_build(_raw: str, *, use_gemini: bool = True) -> KnowledgeGraph:
            return gemini_graph

        summarize_calls = {"n": 0}

        async def _fail_if_called(_notes: str, **_kw: Any) -> str | None:
            summarize_calls["n"] += 1
            return "should not run"

        prefilled_prompts: list[str] = []

        def _capture_prefill(prompt: str) -> None:
            prefilled_prompts.append(prompt)

        server.graph_builder.build = _fake_graph_build  # type: ignore[method-assign]
        server.branch_engine.summarize_notes_local = _fail_if_called  # type: ignore[method-assign]
        server.branch_engine.schedule_background_prefill = _capture_prefill  # type: ignore[method-assign]
        server.sidecar._proc = type("_FakeProc", (), {"pid": 99999, "poll": lambda self: None})()  # type: ignore[assignment]

        ack = await server._ingest_meeting_context(
            notes="### Project Overview (README)\n" + ("Fluencieer local RTX 3050 meeting helper. " * 10)
        )
        assert ack["graph_nodes"] == 1
        assert summarize_calls["n"] == 0
        assert len(server._stt_keyterms) <= 25
        assert len(server.context.vocab_terms) <= 15
        assert len(prefilled_prompts) == 1
        assert prefilled_prompts[0] == server.context.build_shared_head("")[0]
    finally:
        server.sidecar._proc = None
        await server.stop()


async def test_main_pipeline_step2a_hum_no_duck_filler_strip_backchannel_and_pause_gate() -> None:
    cfg = ServerConfig(ws_port=0, extension_id="fluencieertestid0000000000000000")
    server = FluencieerLocalServer(cfg)
    sent_ws: list[dict[str, Any]] = []
    loopback_pushed: list[bytes] = []
    stt_pcm_pushed: list[bytes] = []
    branch_gen_calls = {"n": 0}

    async def _fake_send_json(msg: dict[str, Any]) -> bool:
        sent_ws.append(msg)
        return True

    async def _fake_opp_push(pcm: bytes) -> None:
        loopback_pushed.append(pcm)

    async def _fake_stt_send(pcm: bytes) -> None:
        stt_pcm_pushed.append(pcm)

    async def _fake_stt_start(_vocab: list[str] | None = None) -> bool:
        return True

    async def _fake_gen(**_kw: Any) -> Any:
        branch_gen_calls["n"] += 1
        raise AssertionError("Premature mid-word pause.trigger must be gated")

    server.ws_server.send_json = _fake_send_json  # type: ignore[method-assign]
    server.opponent_stt.push_pcm = _fake_opp_push  # type: ignore[method-assign]
    server.stt.send_pcm_chunk = _fake_stt_send  # type: ignore[method-assign]
    server.stt.start = _fake_stt_start  # type: ignore[method-assign]
    server.branch_engine.generate_branches = _fake_gen  # type: ignore[method-assign]
    server.recorder.record_opponent = lambda *_a, **_kw: None  # type: ignore[method-assign]
    server.recorder.record_user_turn = lambda *_a, **_kw: None  # type: ignore[method-assign]

    try:
        # 1. Fan/mains hum (20Hz + 50Hz) MUST NOT update `_user_mic_last_ts` or duck WASAPI loopback
        hum = _pcm16_tones([(20.0, 0.05), (50.0, 0.05)], duration_ms=120)
        await server._handle_ws_binary(hum, None)  # type: ignore[arg-type]
        assert server._user_mic_last_ts == 0.0
        await server._on_loopback_pcm(b"\x01\x02" * 40)
        assert len(loopback_pushed) == 1

        # 2. Active voice burst (300Hz + 750Hz) updates `_user_mic_last_ts` and ducks loopback
        voice = _pcm16_tones([(300.0, 0.08), (750.0, 0.04)], duration_ms=120)
        await server._handle_ws_binary(voice, None)  # type: ignore[arg-type]
        assert server._user_mic_last_ts > 0.0
        await server._on_loopback_pcm(b"\x03\x04" * 40)
        assert len(loopback_pushed) == 1  # ducked!

        # 3. Filler-bearing STT transcript -> fillers stripped in `stt.delta` & `context`
        await server._on_stt_transcript(
            SttTranscriptEvent(
                text="So, um, we fixed, uh, Deepgram latency",
                is_final=False,
                is_first_interim=True,
                ts_ms=1000,
            )
        )
        stt_frames = [m for m in sent_ws if m.get("type") == "stt.delta"]
        assert len(stt_frames) == 1
        assert "um" not in stt_frames[0]["payload"]["text"].lower()
        assert "uh" not in stt_frames[0]["payload"]["text"].lower()

        # 4. Premature `pause.trigger` while user is actively mid-word -> gated (0 branch_gen calls)
        await server._ws_pause_trigger(
            ClientEnvelope(
                type="pause.trigger",
                seq=7,
                payload={"request_id": "req-midword", "spoken_prefix": "So we fixed Deepgram"},
            )
        )
        await asyncio.sleep(0.02)
        assert branch_gen_calls["n"] == 0

        # 5. Partner short backchannel ("mm-hmm", 200ms) does NOT commit turn or pollute opponent turns
        await server._on_opponent_transcript(
            OpponentTranscriptEvent(text="mm-hmm", is_final=True, latency_ms=12.0, speech_ms=200.0)
        )
        assert server.context.latest_opponent_turn() == ""

        # 6. Substantive partner takeover commits user turn and adds opponent turn
        await server._on_opponent_transcript(
            OpponentTranscriptEvent(
                text="Wait, did PgBouncer hold up under 200 users?",
                is_final=True,
                latency_ms=15.0,
                speech_ms=1100.0,
            )
        )
        assert "PgBouncer" in server.context.latest_opponent_turn()
        assert any(t.role == "user" and "Deepgram latency" in t.text for t in server.context._turns)
    finally:
        await server.stop()


async def test_main_pipeline_step2b_digest_and_fr15_teardown_cancels_inflight() -> None:
    cfg = ServerConfig(ws_port=0, extension_id="fluencieertestid0000000000000000")
    server = FluencieerLocalServer(cfg)
    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_compress(prev: str, turns: list[tuple[str, str]], *, compressed_until_idx: int) -> Any:
        started.set()
        await release.wait()
        return type(
            "_Res",
            (),
            {"text": "- Late secret digest", "compressed_until_idx": compressed_until_idx, "source": "gemini", "latency_ms": 1.0},
        )()

    server.digest_builder.compress = _slow_compress  # type: ignore[method-assign]
    server.context.set_knowledge_graph(
        build_knowledge_graph_fallback("### Project Overview (README)\nFluencieer uses Deepgram Nova-3 locally.")
    )

    try:
        for i in range(6):
            server.context.add_opponent_turn(f"Partner question {i} about latency and VRAM.")
            server.context.commit_user_turn(f"Me answer {i} about Deepgram Nova-3 and PgBouncer.")
        assert server.context.get_digest_batch() is not None

        old_epoch = server.context.session_epoch
        server._maybe_schedule_digest()
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert server._digest_task is not None and not server._digest_task.done()

        # FR-15 teardown cancels in-flight digest task, bumps epoch, wipes graph & context
        wipe_ms = await server._teardown_session()
        assert wipe_ms < 1000.0
        assert server._digest_task is None
        assert server.context.session_epoch > old_epoch
        assert server.context.has_knowledge_graph is False
        assert server.context.active_digest == ""
        assert server.context.has_pending_digest is False
        assert server.turn_classifier.state == TurnState.TURN_END

        # Late digest arriving with old epoch is rejected by ContextManager
        assert (
            server.context.stage_pending_digest(
                "- Late secret digest",
                compressed_until_idx=4,
                expected_epoch=old_epoch,
            )
            is False
        )
    finally:
        release.set()
        await server.stop()


if __name__ == "__main__":
    run_file(globals())
