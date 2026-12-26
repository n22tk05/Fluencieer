"""Unit tests for Hybrid Semantic+BM25 retrieval, Epic deprioritization, and Tier-1 small-doc pinning."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np

from _runner import run_file

from app.memory.context_manager import ContextManager
from app.knowledge.doc_retriever import LocalDocumentRetriever
from app.knowledge.semantic_embedder import _l2_normalize


class _MockConceptEmbedder:
    """Deterministic 4-dim semantic concept embedder (0: soak/perf, 1: repetition, 2: github, 3: epic)."""

    @property
    def available(self) -> bool:
        return True

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        low = text.lower()
        v = np.array(
            [
                1.0 if any(k in low for k in ("soak", "60-minute", "hour", "stability", "vram", "fps", "rotation")) else 0.0,
                1.0 if any(k in low for k in ("repeat", "repetition", "reverberation", "penalty", "loop")) else 0.0,
                1.0 if any(k in low for k in ("github", "fetcher", "comments", "rest api", "paste")) else 0.0,
                1.0 if any(k in low for k in ("epic", "milestone", "deliverables", "tracking")) else 0.0,
            ],
            dtype=np.float32,
        )
        if float(np.linalg.norm(v)) < 1e-6:
            v = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
        return _l2_normalize(v)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray | None:
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray | None:
        return self._vec(query)


def test_hybrid_semantic_matches_paraphrased_query_with_zero_keyword_overlap() -> None:
    retriever = LocalDocumentRetriever(embedder=_MockConceptEmbedder())
    notes = (
        "### #6 [open] epic(m2): Fluencieer MVP Completion (Phase 5 & Phase 6)\n"
        "## Overview\n"
        "Tracking issue for completing the remaining Milestone 2 deliverables (Phase 5 & Phase 6).\n"
        "## Sub-issues\n"
        "- [ ] #4 — perf(phase-6): run 60-minute soak test\n\n"
        "### #4 [open] perf(phase-6): run 60-minute Dual-Socket WSS & Google Meet soak test\n"
        "- Verify 60-minute continuous run with Make-Before-Break WSS rotation every 8:45.\n"
        "- Confirm GPU VRAM and 24 fps.\n\n"
        "### #3 [open] fix(branching): prevent repetition when no meeting notes are provided\n"
        "- Enable light repeat_penalty and presence_penalty.\n"
    )
    retriever.ingest(notes)

    # Zero lexical overlap ("one hour stability check") -> semantically matches #4 soak test!
    res = retriever.retrieve("one hour stability check", max_chunks=1, max_tokens=200)
    assert "Make-Before-Break WSS rotation" in res

    # STT mishearing ("reverberation loop") -> semantically matches #3 repetition fix!
    hints = retriever.retrieve_hints("We had a reverberation loop bug yesterday")
    assert len(hints) >= 1
    assert "#3" in hints[0].label

    # Concrete Phase 6 query beats meta-Epic #6 even though #6 mentions "Phase 6" more times
    res_p6 = retriever.retrieve("assign somebody onto Phase 6", max_chunks=1, max_tokens=200)
    assert "60-minute continuous run" in res_p6

    # FR-15 wipe clears both chunks and embedding matrix
    retriever.wipe()
    assert retriever.chunk_count == 0
    assert retriever._embeddings is None


def test_unified_pinned_summary_and_semantic_tail_preserves_kv_cache() -> None:
    cm = ContextManager()
    small_issues = (
        "### #6 [open] epic(m2): Fluencieer MVP Completion (Phase 5 & Phase 6)\n"
        "Tracking issue for completing Milestone 2 deliverables.\n\n"
        "### #4 [open] perf(phase-6): run 60-minute Dual-Socket WSS & Google Meet soak test\n"
        "- Verify 60-minute continuous run with Make-Before-Break WSS rotation every 8:45.\n\n"
        "### #1 [open] feat(phase-5): add GitHub Issue/PR context fetcher\n"
        "- Allow pasting a GitHub Issue/PR URL in the Side Panel prep screen.\n"
    )
    cm.set_summary("Fluencieer MVP Phase 5 & Phase 6 sprint items.")
    cm.ingest_document(small_issues)

    p1 = cm.build_completion_prompt("Now I will assign somebody onto Phase 6")
    p2 = cm.build_completion_prompt("Now I will assign somebody onto Phase 6 and it is about")

    # Pinned Prefix stays compact (system + Today + summary) while Semantic Tail focuses Qwen on Phase 6!
    assert "Meeting Notes:" in p1
    assert "Relevant Document Context:" in p1
    assert p1.index("Conversation so far:") < p1.index("Relevant Document Context:")
    assert "60-minute continuous run" in p1
    # Adding filler words ("and it is about") keeps cache_key identical -> 100% KV reuse!
    assert p1.split("<|im_start|>assistant\n")[0] == p2.split("<|im_start|>assistant\n")[0]


def test_temporal_awareness_boosts_matching_time_window_and_pins_day_anchor() -> None:
    fixed_today = date(2026, 12, 14)  # Monday
    retriever = LocalDocumentRetriever(
        embedder=_MockConceptEmbedder(),
        today_provider=lambda: fixed_today,
    )
    notes = (
        "### #10 [open] fix(auth): OAuth token refresh timeout | updated 2026-12-13 (yesterday) | Labels: bug\n"
        "- Patched token refresh retry loop and verified login stability.\n\n"
        "### #8 [closed] fix(audio): WASAPI loopback buffer underrun | closed 2026-12-05 (9 days ago, last week) | Labels: bug\n"
        "- Increased ring buffer size to prevent audio dropouts.\n\n"
        "### #4 [open] perf(phase-6): run 60-minute soak test | updated 2026-12-14 (today) | Labels: enhancement\n"
        "- Verify 60-minute continuous run with Make-Before-Break WSS rotation.\n"
    )
    retriever.ingest(notes)

    # Asking about "yesterday" prioritizes #10 (2026-12-13)
    res_yesterday = retriever.retrieve("what bug did we fix yesterday?", max_chunks=1, max_tokens=200)
    print(f"\n[TEMPORAL RETRIEVE: 'yesterday']\n  -> {res_yesterday}")
    assert "token refresh retry loop" in res_yesterday
    assert "yesterday" in res_yesterday

    # Asking about "last week" prioritizes #8 (2026-12-05) even though it is closed
    res_last_week = retriever.retrieve("what bug did we fix last week?", max_chunks=1, max_tokens=200)
    print(f"[TEMPORAL RETRIEVE: 'last week']\n  -> {res_last_week}")
    assert "ring buffer size" in res_last_week
    assert "last week" in res_last_week

    # Opponent context hints surface compact relative time suffix (`· yesterday`, `· last week`)
    hints_y = retriever.retrieve_hints("Did we fix that bug yesterday?", max_hints=1)
    print(f"[HINT: 'yesterday'] {hints_y}")
    assert len(hints_y) == 1
    assert "#10" in hints_y[0].label
    assert "· yesterday" in hints_y[0].label

    hints_lw = retriever.retrieve_hints("Remember the audio bug from last week?", max_hints=1)
    print(f"[HINT: 'last week'] {hints_lw}")
    assert len(hints_lw) == 1
    assert "#8" in hints_lw[0].label
    assert "· last week" in hints_lw[0].label

    # Plain markdown doc with natural dates (`Dec 5`, `2026-12-13`) also parses chunk_date
    md_retriever = LocalDocumentRetriever(
        embedder=_MockConceptEmbedder(),
        today_provider=lambda: fixed_today,
    )
    md_retriever.ingest(
        "## Sprint Review (Dec 5)\nCompleted audio loopback refactor.\n\n"
        "## Hotfix Log 2026-12-13\nResolved OAuth refresh race condition.\n"
    )
    md_res = md_retriever.retrieve("what happened last week?", max_chunks=1, max_tokens=200)
    assert "audio loopback refactor" in md_res

    # ContextManager pins day-granularity date anchor (no HH:MM:SS) for 100% KV-cache reuse
    cm = ContextManager(today_provider=lambda: fixed_today)
    prefix1 = cm.build_pinned_prefix()
    prefix2 = cm.build_pinned_prefix()
    assert "Today: Monday, 2026-12-14" in prefix1
    assert prefix1 == prefix2


def test_repo_overview_ingests_both_commits_and_issues_without_dropping_commits() -> None:
    fixed_today = date(2026, 12, 14)
    cm = ContextManager(today_provider=lambda: fixed_today)
    overview = (
        "GitHub Repo Overview (n22tk05/Fluencieer)\n\n"
        "GitHub Recent Commits (n22tk05/Fluencieer) — 2 mục\n\n"
        "### Commits 2026-12-14 (today)\n"
        "- feat(context): add temporal awareness, github dedup, and 950-token kv pinning (@n22tk05)\n"
        "- test(local-server): convert test suite to plain python scripts (@n22tk05)\n\n"
        "GitHub Issues (n22tk05/Fluencieer) — 1 mục\n\n"
        "### #4 [open] perf(phase-6): run 60-minute soak test | updated 2026-12-01 (13 days ago, last week)\n"
        "- Verify 60-minute continuous run.\n"
    )
    chunks = cm.ingest_document(overview)
    print(f"\n================ REPO OVERVIEW CHUNKS ({chunks}) ================")
    for idx, ch in enumerate(cm._retriever._chunks, start=1):
        print(f"  [{idx}] date={ch.chunk_date} | label={ch.date_label} | heading={ch.heading}")
        print(f"      formatted: {ch.formatted}")
    assert chunks >= 2
    prompt = cm.build_completion_prompt("The last commits I pushed is about")
    print("\n================ UNIFIED PROMPT (PINNED SUMMARY + SEMANTIC TAIL) ================")
    print(prompt)
    print("=================================================================================")
    assert "Today: Monday, 2026-12-14" in prompt
    assert "Relevant Document Context:" in prompt
    assert "temporal awareness" in prompt
    assert "plain python scripts" in prompt
    # Asking about today's commits retrieves the commits chunk directly
    ret = cm._retriever.retrieve("The last commits I pushed is about", max_chunks=1, max_tokens=200)
    print(f"\n[RETRIEVE: 'The last commits I pushed is about']\n  -> {ret}")
    assert "temporal awareness" in ret

    # Opponent context hint for a commit surfaces `(2026-12-14, today: feat(context): ...)`
    commit_hints = cm.retrieve_context_hints("Can you explain the temporal awareness commit from today?", max_hints=1)
    print(f"[COMMIT HINT] ({commit_hints[0]['label']})\n  └─ snippet: {commit_hints[0]['snippet']}\n")
    assert len(commit_hints) == 1
    assert commit_hints[0]["label"].startswith("2026-12-14, today: feat(context):")

    # Multi-sentence topic continuity: short transition clause ("To say") keeps previous topic context!
    p_cont = cm.build_completion_prompt("The last commits I pushed were great. To say")
    assert "temporal awareness" in p_cont


if __name__ == "__main__":
    run_file(globals())
