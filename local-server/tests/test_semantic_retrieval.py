"""Unit tests for Hybrid Semantic+BM25 retrieval, Epic deprioritization, and Tier-1 small-doc pinning."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from app.context_manager import ContextManager
from app.doc_retriever import LocalDocumentRetriever
from app.semantic_embedder import _l2_normalize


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


def test_small_document_pins_entire_clean_context_for_zero_miss_and_kv_stability() -> None:
    cm = ContextManager()
    small_issues = (
        "### #6 [open] epic(m2): Fluencieer MVP Completion (Phase 5 & Phase 6)\n"
        "Tracking issue for completing Milestone 2 deliverables.\n\n"
        "### #4 [open] perf(phase-6): run 60-minute Dual-Socket WSS & Google Meet soak test\n"
        "- Verify 60-minute continuous run with Make-Before-Break WSS rotation every 8:45.\n\n"
        "### #1 [open] feat(phase-5): add GitHub Issue/PR context fetcher\n"
        "- Allow pasting a GitHub Issue/PR URL in the Side Panel prep screen.\n"
    )
    cm.ingest_document(small_issues)

    p1 = cm.build_completion_prompt("Now I will assign somebody onto Phase 6")
    p2 = cm.build_completion_prompt("Now I will assign somebody onto Phase 6 and it is about")

    # Entire cleaned document is pinned inside Pinned Prefix (no dynamic Relevant Document Context swap!)
    assert "Meeting Context:" in p1
    assert "Relevant Document Context:" not in p1
    assert "60-minute continuous run" in p1
    assert "Side Panel prep screen" in p1
    # System + user prompt prefix before assistant spoken_clean stays 100% byte-identical -> 100% KV reuse!
    assert p1.split("<|im_start|>assistant\n")[0] == p2.split("<|im_start|>assistant\n")[0]
