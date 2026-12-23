"""Plain Python tests for Step 1 KnowledgeGraphBuilder & grounded hotword extraction."""

from __future__ import annotations

import asyncio
import json

import httpx
from _runner import run_file

from app.knowledge_graph import (
    KnowledgeGraphBuilder,
    build_knowledge_graph_fallback,
    extract_verified_hotwords,
    parse_gemini_graph_json,
)

SAMPLE_DOC = """GitHub Repo Overview (n22tk05/Fluencieer)

### Project Overview (README)
Fluencieer is a real-time AI speaking helper for Google Meet.
It uses Deepgram Nova-3 for user STT and Qwen2.5-3B locally via WASAPI loopback.
Standalone cue cards avoid early branching errors and keep zero-retention RAM wipe.

### #4 [open] perf(phase-6): run 60-minute soak test | updated 2026-12-01
Verify 60-minute continuous run with Make-Before-Break WSS rotation every 8:45.
Confirm GPU VRAM <= 1.8 GB and Google Meet 720p >= 24 fps.

### Commits 2026-12-20
- feat(stt): add Deepgram Nova-3 keyterm boosting for Fluencieer (#4)
- fix(branching): switch to standalone cue cards and Qwen2.5-3B
"""


def test_verified_hotwords_grounds_gemini_and_drops_hallucinations() -> None:
    hotwords = extract_verified_hotwords(
        SAMPLE_DOC,
        gemini_terms=["Fluencieer", "WASAPI", "HallucinatedProductXYZ", "project", "Google Meet"],
        max_terms=20,
    )
    lows = {w.lower() for w in hotwords}
    assert "fluencieer" in lows
    assert "google meet" in lows
    assert "wasapi" in lows
    assert "hallucinatedproductxyz" not in lows
    assert "project" not in lows
    print("\n[HOTWORDS]", hotwords)


def test_local_fallback_builds_connected_graph_and_wipes_cleanly() -> None:
    graph = build_knowledge_graph_fallback(SAMPLE_DOC)
    assert graph.builder == "local_fallback"
    assert len(graph.nodes) >= 3
    assert len(graph.edges) >= 2
    proj = next(n for n in graph.nodes if n.node_type == "project")
    nbrs = graph.neighbors(proj.id)
    assert len(nbrs) >= 2
    assert all(f.covered is False for f in proj.facts)

    elapsed_ms = graph.wipe()
    assert elapsed_ms >= 0.0
    assert graph.nodes == []
    assert graph.edges == []
    assert graph.hotwords == []
    print("\n[FALLBACK GRAPH]", len(nbrs), "neighbors wiped in", elapsed_ms, "ms")


def test_parse_gemini_graph_json_filters_bad_edges_and_preserves_fact_state() -> None:
    payload = {
        "nodes": [
            {
                "id": "proj",
                "type": "project",
                "title": "Fluencieer",
                "summary": "Real-time AI speaking helper for Google Meet.",
                "facts": ["Uses Deepgram Nova-3 for STT.", "Uses Qwen2.5-3B locally."],
                "source_ref": "README",
                "date": "2026-12-20",
            },
            {
                "id": "soak",
                "type": "issue",
                "title": "Phase 6 soak test",
                "summary": "Verify 60-minute continuous run.",
                "facts": ["Confirm GPU VRAM <= 1.8 GB."],
                "source_ref": "#4 Phase 6",
                "date": "2026-12-01",
            },
        ],
        "edges": [
            {"src": "proj", "dst": "soak", "rel": "part_of", "weight": 0.8},
            {"src": "proj", "dst": "missing_node", "rel": "fixes", "weight": 0.9},
        ],
        "hotwords": ["Fluencieer", "FakeTermNotInDoc"],
    }
    graph = parse_gemini_graph_json(json.dumps(payload), SAMPLE_DOC)
    assert graph is not None
    assert graph.builder == "gemini"
    assert len(graph.nodes) == 2
    assert len(graph.edges) == 1
    assert graph.edges[0].dst == "soak"
    assert "FakeTermNotInDoc" not in graph.hotwords
    assert "Fluencieer" in graph.hotwords
    assert graph.nodes[0].mention_count == 0
    assert len(graph.nodes[0].unsaid_facts()) == 2


def test_builder_uses_gemini_primary_and_falls_back_on_error() -> None:
    calls = {"n": 0}

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        fake_json = json.dumps(
            {
                "nodes": [
                    {
                        "id": "proj",
                        "type": "project",
                        "title": "Fluencieer",
                        "summary": "Real-time AI helper for Google Meet.",
                        "facts": ["Uses Deepgram Nova-3 for STT."],
                        "source_ref": "README",
                    }
                ],
                "edges": [],
                "hotwords": ["Fluencieer", "Deepgram"],
            }
        )
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": fake_json}]}}]})

    def _err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler)) as c_ok:
            b_ok = KnowledgeGraphBuilder(http_client=c_ok, api_key_provider=lambda: "test-key")
            g_ok = await b_ok.build(SAMPLE_DOC)
            assert g_ok.builder == "gemini"
            assert calls["n"] == 1

        async with httpx.AsyncClient(transport=httpx.MockTransport(_err_handler)) as c_err:
            b_err = KnowledgeGraphBuilder(http_client=c_err, api_key_provider=lambda: "test-key")
            g_err = await b_err.build(SAMPLE_DOC)
            assert g_err.builder == "local_fallback"
            assert len(g_err.nodes) >= 3

        b_no_key = KnowledgeGraphBuilder(api_key_provider=lambda: None)
        g_no_key = await b_no_key.build(SAMPLE_DOC)
        await b_no_key.aclose()
        assert g_no_key.builder == "local_fallback"

    asyncio.run(_run())


if __name__ == "__main__":
    run_file(__name__)
