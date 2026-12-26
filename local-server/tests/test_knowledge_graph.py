"""Plain Python tests for Step 1 KnowledgeGraphBuilder, unbounded terms & grounded hotwords."""

from __future__ import annotations

import asyncio
import json

import httpx
from _runner import run_file

from app.knowledge.knowledge_graph import (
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
Credentials live in Windows Credential Manager (BYOK) and PgBouncer pools backend telemetry.

### Feature: Hybrid Semantic Retrieval
FastEmbed ONNX runs on CPU with 0 MB VRAM alongside BM25 scoring.
Ticket UI-104 and INC-4092 track checkout Safari overlay and PgBouncer pool tuning.

### #4 [open] perf(phase-6): run 60-minute soak test | updated 2026-12-01
Verify 60-minute continuous run with Make-Before-Break WSS rotation every 8:45.
Confirm GPU VRAM <= 1.8 GB and Google Meet 720p >= 24 fps.

### #7 [open] fix(stt): reduce Deepgram latency spike on #4 | updated 2026-12-19
Fixes reconnect jitter observed during #4 soak runs with WASAPI loopback.

### Commits 2026-12-20
- feat(stt): add Deepgram Nova-3 keyterm boosting for Fluencieer (#4) (@n22tk05)
- fix(branching): switch to standalone cue cards and Qwen2.5-3B (@n22tk05)
"""


def test_verified_hotwords_unbounded_grounds_gemini_and_filters_noisy_acronyms() -> None:
    hotwords = extract_verified_hotwords(
        SAMPLE_DOC,
        gemini_terms=[
            "Fluencieer",
            "wasapi",
            "HallucinatedProductXYZ",
            "KubernetesMesh",
            "OpenAI WhisperX",
            "project",
            "HTTP",
            "URL",
            "TODO",
            "MB",
            "GB",
            "UI",
            "INC",
            "Google Meet",
            "PgBouncer",
        ],
    )
    lows = {w.lower() for w in hotwords}
    assert "fluencieer" in lows
    assert "google meet" in lows
    assert "wasapi" in lows
    assert "pgbouncer" in lows
    assert "ui-104" in lows
    assert "inc-4092" in lows
    assert "deepgram nova-3" in lows
    assert "qwen2.5-3b" in lows
    assert "vram" in lows
    # Richer casing preferred when duplicates exist (`WASAPI` over `wasapi`)
    assert "WASAPI" in hotwords
    # Hallucinations, generic stopwords, noisy 2-char units, and hyphenated ticket prefixes excluded
    for forbidden in (
        "hallucinatedproductxyz",
        "kubernetesmesh",
        "openai whisperx",
        "project",
        "http",
        "url",
        "todo",
        "mb",
        "gb",
        "ui",
        "inc",
        "ai",
    ):
        assert forbidden not in lows, f"Unexpected noisy/hallucinated hotword: {forbidden}"

    # Knowledge layer is unbounded by default (>50 verified terms preserved on large docs)
    large_doc = "\n".join(
        f"ServiceAlpha{i:02d} integrates with ModuleBeta{i:02d} on Ticket TX-{1000 + i}."
        for i in range(35)
    )
    all_extracted = extract_verified_hotwords(large_doc)
    assert len(all_extracted) > 60
    assert len(extract_verified_hotwords(large_doc, max_terms=20)) == 20
    assert extract_verified_hotwords("", gemini_terms=["Fluencieer"]) == []
    assert extract_verified_hotwords(SAMPLE_DOC, max_terms=0) == []
    print("\n[HOTWORDS]", hotwords)


def test_local_fallback_builds_connected_graph_selectors_and_wipes_buffers() -> None:
    graph = build_knowledge_graph_fallback(SAMPLE_DOC)
    assert graph.builder == "local_fallback"
    assert len(graph.nodes) >= 5
    assert len(graph.edges) >= 4
    assert len(graph.all_terms) >= 8

    # Transport selectors enforce consumer caps without truncating knowledge-layer all_terms
    stt_terms = graph.select_stt_keyterms(max_terms=10)
    core_terms = graph.select_core_terms(max_terms=6)
    assert 1 <= len(stt_terms) <= 10
    assert 1 <= len(core_terms) <= 6
    assert all(t.lower() not in {"mb", "gb", "ui", "inc"} for t in stt_terms)

    proj = next(n for n in graph.nodes if n.node_type == "project")
    issue4 = next(n for n in graph.nodes if n.source_ref.startswith("#4"))
    issue7 = next(n for n in graph.nodes if n.source_ref.startswith("#7"))
    commits = next(n for n in graph.nodes if n.node_type == "commit")
    assert len(proj.terms) >= 2

    # Hub + cross-reference (#7 -> #4) + commit cleaning checks
    nbrs = graph.neighbors(proj.id)
    assert len(nbrs) >= 3
    assert any(
        (e.src == issue7.id and e.dst == issue4.id and e.rel in {"fixes", "related_to"})
        for e in graph.edges
    )
    commit_blob = " ".join(f.text for f in commits.facts)
    assert "@n22tk05" not in commit_blob
    assert "feat(stt):" not in commit_blob

    # Fact-level coverage tracking (unsaid_facts excludes covered items only)
    assert len(proj.facts) >= 2
    assert all(f.covered is False for f in proj.facts)
    initial_unsaid = len(proj.unsaid_facts())
    proj.facts[0].covered = True
    assert len(proj.unsaid_facts()) == initial_unsaid - 1
    assert proj.facts[0].text not in proj.unsaid_facts()

    # Keep direct references to mutable bytearray buffers & node.terms to prove FR-15 zero-fill
    tracked_bufs = []
    tracked_term_lists = []
    for node in graph.nodes:
        tracked_bufs.append(node._title_buf)
        tracked_bufs.append(node._summary_buf)
        tracked_term_lists.append(node.terms)
        for fact in node.facts:
            tracked_bufs.append(fact._text_buf)
    assert any(len(b) > 0 for b in tracked_bufs)

    elapsed_ms = graph.wipe()
    assert 0.0 <= elapsed_ms < 25.0
    assert graph.nodes == []
    assert graph.edges == []
    assert graph.hotwords == []
    assert graph.all_terms == []
    assert graph.builder == ""
    assert all(len(b) == 0 for b in tracked_bufs)
    assert all(len(tl) == 0 for tl in tracked_term_lists)
    print("\n[FALLBACK GRAPH]", len(nbrs), "neighbors wiped in", elapsed_ms, "ms")


def test_fallback_preserves_nested_issue_headings_without_detaching() -> None:
    github_issues_doc = (
        "GitHub Issues (n22tk05/Fluencieer) — 2 mục\n\n"
        "### #6 [open] epic(m2): Fluencieer MVP Completion | updated 2026-12-20\n"
        "## Overview\n"
        "Tracking issue for completing Milestone 2 deliverables for Fluencieer.\n"
        "## Sub-issues\n"
        "- [ ] #4 — 60-minute soak test on RTX 3050.\n\n"
        "### #4 [open] perf(phase-6): run 60-minute soak test | updated 2026-12-19\n"
        "## Details\n"
        "Verify Make-Before-Break WSS rotation every 8:45 and VRAM <= 1.8 GB.\n"
    )
    graph = build_knowledge_graph_fallback(github_issues_doc)
    titles_low = [n.title.lower() for n in graph.nodes]
    assert len(graph.nodes) == 2
    assert "overview" not in titles_low
    assert "sub-issues" not in titles_low
    assert "details" not in titles_low
    issue6 = next(n for n in graph.nodes if n.source_ref.startswith("#6"))
    assert any("Milestone 2 deliverables" in f.text for f in issue6.facts)
    issue4 = next(n for n in graph.nodes if n.source_ref.startswith("#4"))
    assert any("WSS rotation" in f.text for f in issue4.facts)


def test_parse_gemini_graph_json_sanitizes_fences_edges_types_and_duplicates() -> None:
    payload = {
        "nodes": [
            {
                "id": "proj",
                "type": "project",
                "title": "Fluencieer",
                "summary": "Real-time AI speaking helper for Google Meet.",
                "facts": [
                    "Uses Deepgram Nova-3 for STT.",
                    "Uses Deepgram Nova-3 for STT.",  # duplicate fact -> deduped
                    "Uses Qwen2.5-3B locally.",
                ],
                "source_ref": "README",
                "date": "2026-12-20",
            },
            {
                "id": "proj",  # colliding id -> disambiguated
                "type": "unknown_kind",  # normalized -> concept
                "title": "Phase 6 soak test",
                "summary": "Verify 60-minute continuous run.",
                "facts": ["Confirm GPU VRAM <= 1.8 GB."],
                "source_ref": "#4 Phase 6",
                "date": "2026-12-01",
            },
        ],
        "edges": [
            {"src": "proj", "dst": "proj_2", "rel": "part_of", "weight": 2.5},  # clamped -> 1.0
            {"src": "proj", "dst": "proj_2", "rel": "part_of", "weight": 0.4},  # duplicate -> dropped
            {"src": "proj", "dst": "proj", "rel": "related_to", "weight": 0.8},  # self-loop -> dropped
            {"src": "proj", "dst": "missing_node", "rel": "fixes", "weight": 0.9},  # dangling -> dropped
            {"src": "proj_2", "dst": "proj", "rel": "invented_rel", "weight": "bad"},  # normalized
        ],
        "hotwords": ["Fluencieer", "FakeTermNotInDoc", "WASAPI"],
    }
    fenced = f"```json\n{json.dumps(payload)}\n```"
    graph = parse_gemini_graph_json(fenced, SAMPLE_DOC)
    assert graph is not None
    assert graph.builder == "gemini"
    assert len(graph.nodes) == 2
    assert graph.nodes[0].id == "proj"
    assert graph.nodes[1].id == "proj_2"
    assert graph.nodes[1].node_type == "concept"
    assert len(graph.nodes[0].unsaid_facts()) == 2
    assert len(graph.edges) == 2
    assert graph.edges[0].weight == 1.0
    assert graph.edges[1].rel == "related_to"
    assert graph.edges[1].weight == 0.7
    assert "FakeTermNotInDoc" not in graph.hotwords
    assert "Fluencieer" in graph.hotwords
    assert "WASAPI" in graph.hotwords
    assert graph.nodes[0].mention_count == 0

    # Malformed / non-dict / empty nodes payloads return None cleanly
    assert parse_gemini_graph_json("{not valid json", SAMPLE_DOC) is None
    assert parse_gemini_graph_json("[]", SAMPLE_DOC) is None
    assert parse_gemini_graph_json(json.dumps({"nodes": []}), SAMPLE_DOC) is None


def test_builder_uses_gemini_x_goog_api_key_header_and_falls_back_cleanly() -> None:
    calls = {"ok": 0, "bad_json": 0, "timeout": 0, "disabled": 0}
    captured_requests: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        calls["ok"] += 1
        captured_requests.append(
            (str(request.url), dict(request.headers), json.loads(request.content.decode("utf-8")))
        )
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
                "hotwords": ["Fluencieer", "Deepgram", "InventedBuzzword999"],
            }
        )
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": fake_json}]}}]})

    def _err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    def _bad_json_handler(_request: httpx.Request) -> httpx.Response:
        calls["bad_json"] += 1
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "not json at all"}]}}]},
        )

    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        calls["timeout"] += 1
        raise httpx.ReadTimeout("simulated gemini timeout")

    def _should_not_call(_request: httpx.Request) -> httpx.Response:
        calls["disabled"] += 1
        raise AssertionError("Gemini HTTP endpoint must not be called")

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_ok_handler)) as c_ok:
            b_ok = KnowledgeGraphBuilder(http_client=c_ok, api_key_provider=lambda: "test-key")
            g_ok = await b_ok.build(SAMPLE_DOC)
            assert g_ok.builder == "gemini"
            assert calls["ok"] == 1
            assert "InventedBuzzword999" not in g_ok.hotwords
            req_url, req_headers, req_body = captured_requests[0]
            # FR-15 security: API key must be sent in header, NEVER in URL query string
            assert "key=" not in req_url
            assert req_headers.get("x-goog-api-key") == "test-key"
            assert req_body["generationConfig"]["responseMimeType"] == "application/json"  # type: ignore[index]

        async with httpx.AsyncClient(transport=httpx.MockTransport(_err_handler)) as c_err:
            b_err = KnowledgeGraphBuilder(http_client=c_err, api_key_provider=lambda: "test-key")
            g_err = await b_err.build(SAMPLE_DOC)
            assert g_err.builder == "local_fallback"
            assert len(g_err.nodes) >= 5

        async with httpx.AsyncClient(transport=httpx.MockTransport(_bad_json_handler)) as c_bad:
            b_bad = KnowledgeGraphBuilder(http_client=c_bad, api_key_provider=lambda: "test-key")
            g_bad = await b_bad.build(SAMPLE_DOC)
            assert calls["bad_json"] == 1
            assert g_bad.builder == "local_fallback"
            assert len(g_bad.nodes) >= 5

        async with httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler)) as c_to:
            b_to = KnowledgeGraphBuilder(http_client=c_to, api_key_provider=lambda: "test-key")
            g_to = await b_to.build(SAMPLE_DOC)
            assert calls["timeout"] == 1
            assert g_to.builder == "local_fallback"

        async with httpx.AsyncClient(transport=httpx.MockTransport(_should_not_call)) as c_no:
            b_no = KnowledgeGraphBuilder(http_client=c_no, api_key_provider=lambda: "test-key")
            g_off = await b_no.build(SAMPLE_DOC, use_gemini=False)
            assert g_off.builder == "local_fallback"
            g_empty = await b_no.build("   ")
            assert g_empty.nodes == []
            assert calls["disabled"] == 0

        b_no_key = KnowledgeGraphBuilder(api_key_provider=lambda: None)
        g_no_key = await b_no_key.build(SAMPLE_DOC)
        await b_no_key.aclose()
        assert g_no_key.builder == "local_fallback"

    asyncio.run(_run())


if __name__ == "__main__":
    run_file(globals())
