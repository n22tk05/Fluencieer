"""Unit & integration tests for Fluencieer White-Box Web Inspector & Session Telemetry."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import websockets

from _runner import run_file, temp_dir

from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.core.event_bus import REDACTED, SessionEventBus, is_valid_session_id
from app.core.inspector_server import InspectorHttpWsServer
from app.knowledge.github_context import GitHubContextFetcher
from app.knowledge.graph_retriever import GraphRetriever
from app.knowledge.knowledge_graph import (
    FactItem,
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    KnowledgeGraphBuilder,
)
from app.llm.branch_engine import BranchEngine
from app.llm.gloss_trie import GlossTrie
from app.main import FluencieerLocalServer
from app.memory.context_manager import ContextManager


# ---------------------------------------------------------------------------
# 1. SessionEventBus Tests
# ---------------------------------------------------------------------------


async def test_event_bus_sequencing_redaction_dedup_audio_live_only_and_wipe() -> None:
    """Verify seq ordering, strict secret redaction, shared_head dedup, live-only audio.meter,
    bookmark persistence, and FR-15 RAM snapshot zero-clear on wipe()."""
    with temp_dir() as logs_dir:
        bus = SessionEventBus(
            enabled=True,
            logs_dir=logs_dir,
            write_jsonl=True,
            meter_interval_ms=0.0,
        )
        diag = DiagnosticsBuffer()
        diag.record("HEALTH", ttft_ms=12.0, decode_ms=25.0)
        try:
            secret_env_key = "SUPER_SECRET_RUNTIME_TOKEN_987654321"
            bus.register_secret(secret_env_key)
            sid = bus.start_session(
                {
                    "qwen_model": "qwen2.5-3b-instruct-q4_k_m.gguf",
                    "max_vram_mb": 2800,
                    "ctx_per_slot": 2048,
                }
            )
            assert is_valid_session_id(sid)

            # Subscribe live WS queue
            sub_q = bus.subscribe(maxsize=64)

            # Emit payload containing multiple secret shapes + numeric token fields that MUST survive
            env_secret = bus.emit(
                "gemini.call",
                {
                    "call_id": "call-redact-1",
                    "purpose": "graph_build",
                    "url": "https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key=AIzaSySecretKeyValue123456789012345&alt=json",
                    "x-goog-api-key": "AIzaSyHeaderSecretValue1234567890123",
                    "Authorization": "Bearer dg_super_secret_bearer_token_9999",
                    "github_pat": "ghp_1234567890abcdefghij1234567890abcd",
                    "cmd": f"llama-server --api-key llama_secret_456 --note {secret_env_key}",
                    "usage_metadata": {
                        "promptTokenCount": 512,
                        "candidatesTokenCount": 128,
                        "totalTokenCount": 640,
                    },
                },
                turn_id=1,
            )
            assert env_secret is not None
            assert env_secret["seq"] == 2  # seq 1 was session.start

            # Verify numeric hotword scores under sensitive-named keys (e.g. "TOKEN") are preserved
            bus.emit(
                "hotwords.resolved",
                {
                    "all_terms": ["Fluencieer", "TOKEN"],
                    "deepgram_keyterms": ["Fluencieer", "TOKEN"],
                    "pinned_terms": ["Fluencieer"],
                    "filtered_out": [],
                    "scores": {"Fluencieer": 9.5, "TOKEN": 7.85, "api_key": "must_redact_string_secret"},
                },
            )

            # shared_head deduplication via register_prompt_head
            head_text = "<|im_start|>system\nPinned prompt head<|im_end|>\n<|im_start|>user\nHello"
            h1 = bus.register_prompt_head(head_text, turn_id=1, approx_tokens=42)
            h2 = bus.register_prompt_head(head_text, turn_id=2, approx_tokens=42)
            assert len(h1) == 16 and h1 == h2

            # Live-only audio.meter (MUST reach WS queue, NEVER hit JSONL)
            emitted_meter = bus.emit_audio_meter(
                {
                    "mic_rms": 0.042,
                    "noise_floor": 0.006,
                    "snr_ratio": 7.0,
                    "mic_is_speech": True,
                    "partner_rms": 0.001,
                    "wasapi_silence_injected": False,
                    "ducking_active": False,
                    "turn_state": "SPEAKING",
                    "silence_ms": 0,
                },
                turn_id=1,
                force=True,
            )
            assert emitted_meter is True

            # Bookmark active session
            bm_env = bus.add_bookmark(turn_id=1, bookmarked=True, note="Check KV hit")
            assert bm_env["type"] == "turn.bookmarked"

            # Drain WS subscriber queue
            received: list[dict[str, Any]] = []
            while not sub_q.empty():
                received.append(sub_q.get_nowait())
            bus.unsubscribe(sub_q)

            types_received = [m["type"] for m in received]
            assert "gemini.call" in types_received
            assert types_received.count("prompt.head_defined") == 1
            assert "audio.meter" in types_received
            assert "turn.bookmarked" in types_received

            # Snapshot hydration check before wipe
            snap = bus.get_snapshot()
            snap_blob = json.dumps(snap)
            assert snap["session_id"] == sid
            assert snap["active"] is True
            assert h1 in snap["prompt_heads"]
            assert snap["bookmarks"]["1"]["bookmarked"] is True
            assert snap["bookmarks"]["1"]["note"] == "Check KV hit"
            assert snap["gemini_calls"][0]["usage_metadata"]["promptTokenCount"] == 512
            assert snap["hotwords"]["scores"]["TOKEN"] == 7.85
            assert snap["hotwords"]["scores"]["api_key"] == REDACTED
            assert "must_redact_string_secret" not in snap_blob

            # Flush & inspect JSONL on disk
            assert bus.flush(timeout=2.0) is True
            jsonl_text = bus.read_session_jsonl(sid)
            jsonl_lines = [json.loads(line) for line in jsonl_text.splitlines() if line.strip()]
            jsonl_types = [ev["type"] for ev in jsonl_lines]
            assert "audio.meter" not in jsonl_types, "audio.meter MUST NEVER be persisted to .jsonl"
            assert jsonl_types.count("prompt.head_defined") == 1
            assert "turn.bookmarked" in jsonl_types
            # Strictly monotonic seq on persisted events
            seqs = [ev["seq"] for ev in jsonl_lines]
            assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)

            # Verify ZERO secret leakage across snapshot, JSONL, and WS broadcast
            ws_blob = json.dumps(received)
            for forbidden in (
                "AIzaSySecretKeyValue123456789012345",
                "AIzaSyHeaderSecretValue1234567890123",
                "dg_super_secret_bearer_token_9999",
                "ghp_1234567890abcdefghij1234567890abcd",
                "llama_secret_456",
                secret_env_key,
            ):
                assert forbidden not in snap_blob, f"Secret leaked in snapshot: {forbidden}"
                assert forbidden not in jsonl_text, f"Secret leaked in JSONL: {forbidden}"
                assert forbidden not in ws_blob, f"Secret leaked in WS: {forbidden}"
            assert REDACTED in snap_blob

            # Wipe zero-clears RAM snapshot cleanly & leaves FR-15 DiagnosticsBuffer untouched
            bus.wipe()
            post_wipe = bus.get_snapshot()
            assert post_wipe["session_id"] == ""
            assert post_wipe["active"] is False
            assert post_wipe["turns"] == []
            assert post_wipe["graph"] is None
            assert post_wipe["gemini_calls"] == []
            assert post_wipe["prompt_heads"] == {}
            assert post_wipe["bookmarks"] == {}
            assert len(diag.recent()) == 1  # FR-15 numeric buffer untouched

            # Historical bookmark append onto closed session file
            bus.flush(timeout=2.0)
            hist_bm = bus.add_bookmark(
                turn_id=2, bookmarked=True, note="Post-session review note", session_id=sid
            )
            assert hist_bm["session_id"] == sid
            assert "Post-session review note" in bus.read_session_jsonl(sid)
        finally:
            await bus.aclose()


async def test_event_bus_backpressure_drops_oldest_audio_meter_first() -> None:
    """When a subscriber queue fills up, oldest `audio.meter` is evicted to protect real events."""
    with temp_dir() as logs_dir:
        bus = SessionEventBus(enabled=True, logs_dir=logs_dir, write_jsonl=False, meter_interval_ms=0.0)
        try:
            bus.start_session()
            q = bus.subscribe(maxsize=3)
            bus.emit_audio_meter({"mic_rms": 0.1, "turn_state": "SPEAKING"}, force=True)
            bus.emit_audio_meter({"mic_rms": 0.2, "turn_state": "SPEAKING"}, force=True)
            bus.emit_audio_meter({"mic_rms": 0.3, "turn_state": "SPEAKING"}, force=True)
            # Queue is now full of 3 audio.meter frames; push a real pipeline event
            bus.emit("gate.decision", {"gate_type": "pause_trigger", "decision": "ACCEPTED"}, turn_id=1)

            items = [q.get_nowait() for _ in range(3)]
            assert any(m["type"] == "gate.decision" for m in items)
            meter_rms = [m["payload"]["mic_rms"] for m in items if m["type"] == "audio.meter"]
            assert meter_rms == [0.2, 0.3], f"Expected oldest meter 0.1 dropped, got {meter_rms}"
            bus.unsubscribe(q)
        finally:
            await bus.aclose()


# ---------------------------------------------------------------------------
# 2. InspectorHttpWsServer Tests (Ephemeral Loopback Port)
# ---------------------------------------------------------------------------


async def test_inspector_http_ws_server_endpoints_security_and_live_stream() -> None:
    """Test WS /ws hydration + live broadcast, GET /api/sessions, GET /api/sessions/{id}.jsonl,
    path-traversal rejection, loopback CORS enforcement, and POST /api/bookmarks."""
    with temp_dir() as logs_dir:
        bus = SessionEventBus(enabled=True, logs_dir=logs_dir, write_jsonl=True, meter_interval_ms=0.0)
        cfg = ServerConfig(inspector_enabled=True, inspector_port=0)
        server = InspectorHttpWsServer(bus, cfg, port=0)
        try:
            port = await server.start()
            assert port > 0
            base_url = f"http://127.0.0.1:{port}"
            ws_url = f"ws://127.0.0.1:{port}/ws"

            sid = bus.start_session({"qwen_model": "qwen2.5-3b"})
            bus.emit("stt.user_final", {"raw_text": "hello world", "clean_text": "hello world"}, turn_id=1)
            bus.flush(timeout=2.0)

            # 1. WS /ws receives inspector.snapshot immediately + live broadcast events
            async with websockets.connect(
                ws_url, additional_headers={"Origin": "http://127.0.0.1:5173"}
            ) as ws:
                first_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                assert first_msg["type"] == "inspector.snapshot"
                assert first_msg["payload"]["session_id"] == sid
                assert len(first_msg["payload"]["turns"]) == 1

                # Emit live event and verify broadcast
                bus.emit("gate.decision", {"gate_type": "pause_trigger", "decision": "ACCEPTED"}, turn_id=1)
                live_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                assert live_msg["type"] == "gate.decision"
                assert live_msg["payload"]["decision"] == "ACCEPTED"

                # Ping / Pong
                await ws.send(json.dumps({"type": "ping", "seq": 99}))
                pong_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                assert pong_msg == {"type": "pong", "seq": 99}

            async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
                # 2. GET /api/sessions with loopback CORS
                r_sess = await client.get("/api/sessions", headers={"Origin": "http://127.0.0.1:5173"})
                assert r_sess.status_code == 200
                assert r_sess.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"
                sess_body = r_sess.json()
                assert sess_body["active_session_id"] == sid
                assert any(item["session_id"] == sid for item in sess_body["sessions"])

                # 3. GET /api/sessions/{id}.jsonl returns valid NDJSON
                r_jsonl = await client.get(f"/api/sessions/{sid}.jsonl")
                assert r_jsonl.status_code == 200
                lines = [json.loads(ln) for ln in r_jsonl.text.splitlines() if ln.strip()]
                assert any(ev["type"] == "stt.user_final" for ev in lines)

                # 4. Path-traversal & invalid filename rejections -> 400
                for bad_path in (
                    "/api/sessions/..%2F..%2Fetc%2Fpasswd.jsonl",
                    "/api/sessions/..%5Csecret.jsonl",
                    "/api/sessions/not-a-session.jsonl",
                    "/api/sessions/session-123.txt",
                ):
                    r_bad = await client.get(bad_path)
                    assert r_bad.status_code == 400, f"Expected 400 for {bad_path}, got {r_bad.status_code}"

                # 5. Non-loopback Origin rejected with 403
                r_evil = await client.get("/api/sessions", headers={"Origin": "https://evil.example.com"})
                assert r_evil.status_code == 403

                # 6. POST /api/bookmarks persists bookmark
                r_bm = await client.post(
                    "/api/bookmarks",
                    headers={"Origin": "http://127.0.0.1:5173"},
                    json={"turn_id": 1, "bookmarked": True, "note": "Important latency spike"},
                )
                assert r_bm.status_code == 200
                bm_data = r_bm.json()
                assert bm_data["ok"] is True
                assert bm_data["event"]["payload"]["note"] == "Important latency spike"
                bus.flush(timeout=2.0)
                assert "Important latency spike" in bus.read_session_jsonl(sid)
        finally:
            await server.stop()
            await bus.aclose()


# ---------------------------------------------------------------------------
# 3. Pipeline Instrumentation Tests
# ---------------------------------------------------------------------------


async def test_knowledge_graph_builder_emits_gemini_raw_and_sanitization_diff() -> None:
    """Verify KnowledgeGraphBuilder emits gemini.call (no API key) + graph.built sanitization_report
    with dropped nodes/edges, renamed IDs, rejected hallucinated hotwords, and regex-added terms."""
    sample_doc = """### Project Overview (README)
Fluencieer uses Deepgram Nova-3 and Qwen2.5-3B locally via WASAPI loopback with PgBouncer.
Ticket INC-4092 tracks 60-minute soak stability on RTX 3050.
"""
    raw_gemini_payload = {
        "nodes": [
            {
                "id": "Main Project",
                "node_type": "project",
                "title": "Fluencieer Local AI",
                "summary": "Runs Qwen2.5-3B locally on RTX 3050.",
                "facts": ["- Uses Deepgram Nova-3 with keyterms.", "Tracks INC-4092 soak run."],
                "terms": ["Fluencieer", "Deepgram Nova-3"],
                "source_ref": "README",
            },
            {
                "id": "soak_issue",
                "node_type": "issue",
                "title": "INC-4092 Soak Test",
                "summary": "60-minute soak stability check.",
                "facts": ["Monitors PgBouncer and WASAPI."],
                "terms": ["INC-4092", "PgBouncer"],
                "source_ref": "INC-4092",
            },
            {
                "id": "soak_issue",
                "node_type": "feature",
                "title": "Duplicate ID Node",
                "summary": "Triggers duplicate ID rename audit.",
                "facts": ["Verifies duplicate node_id gets renamed cleanly."],
                "terms": ["WASAPI"],
                "source_ref": "README",
            },
            {
                "id": "empty_title_node",
                "node_type": "concept",
                "title": "   ",
                "summary": "",
                "facts": [],
            },
        ],
        "edges": [
            {"src": "Main Project", "dst": "soak_issue", "rel": "weird_custom_rel", "weight": 1.8},
            {"src": "Main Project", "dst": "dangling_missing_node", "rel": "fixes", "weight": 0.8},
            {"src": "soak_issue", "dst": "soak_issue", "rel": "related_to", "weight": 0.5},
        ],
        "hotwords": ["Fluencieer", "HallucinatedQuantumMesh", "ok", "PgBouncer"],
    }

    fake_api_key = "AIzaSyFakeBuilderSecretKey0987654321"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-goog-api-key") == fake_api_key
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": [{"text": json.dumps(raw_gemini_payload)}]},
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 320,
                    "candidatesTokenCount": 140,
                    "totalTokenCount": 460,
                },
            },
        )

    with temp_dir() as logs_dir:
        bus = SessionEventBus(enabled=True, logs_dir=logs_dir, write_jsonl=True)
        bus.register_secret(fake_api_key)
        bus.start_session()
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                builder = KnowledgeGraphBuilder(
                    http_client=client,
                    api_key_provider=lambda: fake_api_key,
                    event_bus=bus,
                )
                graph = await builder.build(sample_doc, use_gemini=True, emit_graph_event=True)

            assert graph.builder == "gemini"
            snap = bus.get_snapshot()
            assert len(snap["gemini_calls"]) == 1
            call = snap["gemini_calls"][0]
            assert call["purpose"] == "graph_build"
            assert call["http_status"] == 200
            assert call["usage_metadata"]["totalTokenCount"] == 460
            assert fake_api_key not in json.dumps(snap)

            report = snap["sanitization_report"]
            assert report is not None
            assert report["nodes_raw_count"] == 4
            assert report["nodes_kept_count"] == 3
            assert len(report["nodes_dropped"]) == 1
            assert any(r["old_id"] == "soak_issue" and r["reason"] == "duplicate_id" for r in report["node_ids_renamed"])
            assert report["edges_raw_count"] == 3
            assert report["edges_kept_count"] == 1
            dropped_reasons = {e["reason"] for e in report["edges_dropped"]}
            assert "dangling_endpoint" in dropped_reasons or any("dangling" in r for r in dropped_reasons)
            assert any("self" in r for r in dropped_reasons)
            assert len(report["edge_rels_coerced"]) == 1
            assert len(report["edge_weights_clamped"]) == 1

            hw = report["hotwords_audit"]
            rejected_terms = {item["term"]: item["reason"] for item in hw["gemini_rejected"]}
            assert "HallucinatedQuantumMesh" in rejected_terms
            assert "hallucination" in rejected_terms["HallucinatedQuantumMesh"]
            assert "ok" in rejected_terms
            assert len(hw["regex_added"]) >= 1
        finally:
            await bus.aclose()


async def test_github_context_emits_16000_char_funnel_metrics() -> None:
    """Verify GitHubContextFetcher tracks code-block stripping and 16,000-char truncation funnel."""
    giant_body = (
        "Intro about Fluencieer local architecture.\n\n"
        "```python\n" + ("print('huge code block line')\n" * 40) + "```\n\n"
        + ("Detailed latency benchmark note on RTX 3050 and PgBouncer connection pooling. " * 260)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/issues/9"):
            return httpx.Response(
                200,
                json={
                    "number": 9,
                    "title": "Large issue exceeding 16k chars",
                    "state": "open",
                    "body": giant_body,
                    "labels": [{"name": "perf"}],
                    "created_at": "2026-12-20T00:00:00Z",
                    "updated_at": "2026-12-25T00:00:00Z",
                },
            )
        if request.url.path.endswith("/issues/9/comments"):
            return httpx.Response(200, json=[])
        return httpx.Response(404, json={"message": "not found"})

    with temp_dir() as logs_dir:
        bus = SessionEventBus(enabled=True, logs_dir=logs_dir, write_jsonl=True)
        bus.start_session()
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                fetcher = GitHubContextFetcher(DiagnosticsBuffer(), client=client, event_bus=bus)
                res = await fetcher.fetch("https://github.com/n22tk05/Fluencieer/issues/9")

            assert res.ok is True
            assert res.stripped_code_blocks_count >= 1
            assert res.raw_chars_before_clean > res.clean_chars
            assert res.truncated_at_16000 is True
            assert res.clean_chars <= 16000
            assert res.clean_notes_text == res.notes

            snap = bus.get_snapshot()
            gh = snap["github_ingest"]
            assert gh is not None
            assert gh["repo"] == "n22tk05/Fluencieer"
            assert gh["truncated_at_16000"] is True
            assert gh["stripped_code_blocks_count"] >= 1
            assert gh["raw_chars_before_clean"] > gh["clean_chars"]
        finally:
            await bus.aclose()


async def test_graph_retriever_1hop_dropped_candidates_and_fast_mark_covered() -> None:
    """Verify retrieval.subgraph reports dropped < 0.32 neighbors and mark_covered() stays < 2ms."""
    graph = KnowledgeGraph(
        nodes=[
            GraphNode.create(
                node_id="seed_kv",
                node_type="architecture",
                title="KV Cache Slots",
                summary="Three parallel GPU slots share identical prompt head.",
                facts=[
                    "Shares prompt head across three parallel GPU slots.",
                    "Keeps VRAM strictly below 2800 MB on RTX 3050.",
                ],
                terms=["KV Cache", "RTX 3050", "GPU"],
            ),
            GraphNode.create(
                node_id="nbr_good",
                node_type="feature",
                title="GPU Slots KV Cache Budget",
                summary="Balances prompt head tokens inside 2048 ceiling per GPU slot.",
                facts=["Balances three GPU slots KV cache prompt head inside 2048 ceiling."],
                terms=["KV Cache", "GPU", "slots", "prompt", "head"],
            ),
            GraphNode.create(
                node_id="nbr_weak",
                node_type="concept",
                title="Quarterly Lunch Catering Menu",
                summary="Unrelated cafeteria sandwich schedule for Friday afternoon.",
                facts=["Cafeteria serves vegetarian pasta every Friday."],
                terms=["cafeteria", "pasta"],
            ),
        ],
        edges=[
            GraphEdge(src="seed_kv", dst="nbr_good", rel="depends_on", weight=0.95),
            GraphEdge(src="seed_kv", dst="nbr_weak", rel="related_to", weight=0.20),
        ],
        hotwords=["KV Cache", "RTX 3050", "GPU"],
        builder="gemini",
    )

    class _NoOpEmbedder:
        def embed_texts(self, _texts: list[str]) -> None:
            return None

        def embed_query(self, _q: str) -> None:
            return None

    with temp_dir() as logs_dir:
        bus = SessionEventBus(enabled=True, logs_dir=logs_dir, write_jsonl=False)
        bus.start_session()
        bus.emit("graph.built", {"builder": "gemini", "graph": graph.to_dict()})
        try:
            retriever = GraphRetriever(embedder=_NoOpEmbedder(), event_bus=bus)  # type: ignore[arg-type]
            retriever.ingest(graph)

            sg = retriever.retrieve_subgraph(
                "How do the three GPU slots share the KV cache prompt head?",
                turn_id=1,
            )
            assert sg is not None
            assert sg.seed_node_id == "seed_kv"

            snap = bus.get_snapshot()
            ret_ev = snap["turns"][0]["retrieval"]
            assert ret_ev is not None
            assert ret_ev["selected_seed_id"] == "seed_kv"
            assert len(ret_ev["seed_candidates"]) >= 2
            nb_by_id = {n["node_id"]: n for n in ret_ev["neighbor_candidates"]}
            assert "nbr_good" in nb_by_id and nb_by_id["nbr_good"]["selected"] is True
            assert "nbr_weak" in nb_by_id and nb_by_id["nbr_weak"]["selected"] is False
            assert nb_by_id["nbr_weak"]["drop_reason"] is not None

            # mark_covered() must stay < 2ms (warm run) and emit fact.covered + update RAM graph
            t0 = time.perf_counter()
            covered = retriever.mark_covered(
                "We share the prompt head across three parallel GPU slots right now.",
                is_turn_end=True,
                turn_id=1,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert len(covered) == 1
            assert elapsed_ms < 5.0, f"mark_covered took {elapsed_ms:.2f}ms"

            snap2 = bus.get_snapshot()
            fc_events = snap2["turns"][0]["facts_covered"]
            assert len(fc_events) == 1
            assert fc_events[0]["node_id"] == "seed_kv"
            assert fc_events[0]["mark_ms"] < 2.0
            # Snapshot graph node reflects covered=True
            seed_snap = next(n for n in snap2["graph"]["nodes"] if n["id"] == "seed_kv")
            assert seed_snap["facts"][0]["covered"] is True
        finally:
            await bus.aclose()


async def test_context_manager_2048_token_budget_and_branch_engine_timings_and_adoption() -> None:
    """Verify ContextManager 2048 token breakdown, BranchEngine real cache_n/prompt_n + anti-repeat
    + GlossTrie core/overlay, and branch.adoption matched vs AI Miss."""
    with temp_dir() as logs_dir:
        bus = SessionEventBus(enabled=True, logs_dir=logs_dir, write_jsonl=True)
        bus.start_session()
        try:
            ctx = ContextManager(today_provider=lambda: date(2026, 12, 26), event_bus=bus)
            ctx.set_summary("Fluencieer local RTX 3050 meeting coach.")
            ctx.set_vocab(["Fluencieer", "KV-Cache", "PgBouncer"])
            ctx.add_opponent_turn("Can you explain how the 3 slots reuse KV-Cache?")
            slot_prompts = ctx.build_intent_branch_prompts(
                "We share the exact prompt head across slots",
                num_slots=3,
                turn_id=1,
                n_predict=40,
            )
            assert len(slot_prompts) == 3

            snap_mem = bus.get_snapshot()["latest_memory"]
            assert snap_mem is not None
            tb = snap_mem["token_budget"]
            assert tb["limit"] == 2048
            expected_total = (
                tb["pinned"]
                + tb["digest"]
                + tb["recent_turns"]
                + tb["subgraph"]
                + tb["spoken_prefix"]
                + tb["slot_tail"]
                + tb["n_predict"]
            )
            assert tb["total"] == expected_total
            assert tb["pinned"] > 0 and tb["n_predict"] == 40

            # Mock llama-server SSE returning real timings (`cache_n`, `prompt_n`, `predicted_n`)
            # Slot 0: good branch; Slot 1: near-exact repeat of spoken_prefix -> anti-repeat drop; Slot 2: good branch
            slot_replies = [
                ["Every", " GPU", " slot", " reuses", " the", " shared", " KV", " cache", " for", " fast", " replies."],
                ["We", " share", " the", " exact", " prompt", " head", " across", " slots", " right", " now."],
                ["Next", " we", " can", " check", " the", " PgBouncer", " soak", " test", " metrics."],
            ]

            def llama_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                sid_slot = int(body.get("id_slot", 0))
                if int(body.get("n_predict", 0)) == 0:
                    return httpx.Response(
                        200,
                        json={"timings": {"cache_n": 300, "prompt_n": 110}},
                    )
                toks = slot_replies[sid_slot]
                lines = [f"data: {json.dumps({'content': t, 'stop': False})}\n\n" for t in toks]
                lines.append(
                    f"data: {json.dumps({'content': '', 'stop': True, 'stopped_limit': sid_slot == 2, 'timings': {'cache_n': 380, 'prompt_n': 32, 'predicted_n': len(toks), 'predicted_ms': 140.0, 'predicted_per_second': 78.5, 'prompt_ms': 42.0}})}\n\n"
                )
                return httpx.Response(200, content="".join(lines).encode("utf-8"))

            diag = DiagnosticsBuffer()
            trie = GlossTrie({"kv cache": "bộ nhớ đệm KV"})
            trie.update_overlay({"pgbouncer": "bộ gom kết nối Postgres"})

            async with httpx.AsyncClient(
                base_url="http://127.0.0.1:8081",
                transport=httpx.MockTransport(llama_handler),
            ) as client:
                engine = BranchEngine(lambda: client, trie, diag, num_slots=3, event_bus=bus)
                res = await engine.generate_branches(
                    request_id="req-wb-1",
                    prompt="",
                    spoken_prefix="We share the exact prompt head across slots",
                    slot_prompts=slot_prompts,
                    turn_id=1,
                )

            assert len(res.branches) == 2  # Slot 1 dropped by anti-repeat
            snap = bus.get_snapshot()
            bg = snap["turns"][0]["latest_branches"]
            assert bg is not None
            assert len(bg["slots"]) == 3
            assert bg["shared_head_hash"] in snap["prompt_heads"]
            assert bg["slots"][0]["llama_timings"]["cache_n"] == 380
            assert bg["slots"][0]["llama_timings"]["prompt_n"] == 32
            assert bg["slots"][0]["llama_timings"]["kv_hit_pct"] > 90.0
            assert bg["slots"][1]["anti_repeat"]["dropped"] is True
            assert bg["slots"][2]["stopped_limit"] is True
            # Gloss core + overlay tags verified
            slot0_terms = bg["slots"][0]["gloss"]["matched_terms"]
            slot2_terms = bg["slots"][2]["gloss"]["matched_terms"]
            assert any(m["source"] == "core" for m in slot0_terms)
            assert any(m["source"] == "overlay" for m in slot2_terms)

            # Verify branch.adoption (matched vs AI Miss) via FluencieerLocalServer helper
            srv_cfg = ServerConfig(
                ws_port=0,
                inspector_enabled=True,
                inspector_port=0,
                extension_id="fluencieertestid0000000000000000",
            )
            server = FluencieerLocalServer(srv_cfg)
            server.event_bus = bus
            try:
                server._last_turn_branches = [b.to_dict() for b in res.branches]
                server._last_locked_branch_id = 1
                server._emit_branch_adoption(
                    "Every GPU slot reuses the shared KV cache for fast replies.", turn_id=1
                )

                server._last_turn_branches = [b.to_dict() for b in res.branches]
                server._last_locked_branch_id = None
                server._emit_branch_adoption(
                    "Bananas.", turn_id=2
                )

                snap_end = bus.get_snapshot()
                t1_adopt = next(t for t in snap_end["turns"] if t["turn_id"] == 1)["adoption"]
                t2_adopt = next(t for t in snap_end["turns"] if t["turn_id"] == 2)["adoption"]
                assert t1_adopt["is_ai_miss"] is False
                assert t1_adopt["best_matched_branch_id"] == 1
                assert t1_adopt["best_similarity"] >= 0.85
                assert t2_adopt["is_ai_miss"] is True
            finally:
                # Avoid stopping shared test bus via server.stop()
                server.event_bus = SessionEventBus(enabled=False, write_jsonl=False)
                await server.stop()
        finally:
            await bus.aclose()


if __name__ == "__main__":
    run_file(globals())
