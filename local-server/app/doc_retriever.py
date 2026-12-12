"""Lightweight (< 2ms) Local BM25 Section Micro-RAG Retriever with FR-15 Zero-Fill Wipe.

Stores uploaded `.txt`/`.md` meeting documents strictly in local RAM as section-aware chunks
(`Heading + body explanation`, <= 120 tokens each) so `Qwen2.5 1.5B` receives the exact
factual paragraph relevant to the live conversation turn instead of parroting bare headings.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

_HEADING_RE = re.compile(r"^(?:#{1,6}\s+.+|(?:\d+\.)+\s+[A-Z].+|[A-Z][A-Za-z0-9 /\-]{2,60}:)$")
_ISSUE_HEADING_RE = re.compile(r"^#{1,6}\s+#\d+\b")
_TERM_RE = re.compile(r"[a-z0-9][a-z0-9\-_/.']{1,30}")
_COMPOUND_NUM_RE = re.compile(
    r"\b(phase|issue|bug|pr|ticket|sprint|step|tier|part|milestone|m)[\s\-_#]+(\d{1,4})\b",
    re.IGNORECASE,
)
_REF_ID_RE = re.compile(r"(?:#|bug\s*#?|issue\s*#?|pr\s*#?|ticket\s*#?)(\d{1,6})\b", re.IGNORECASE)
_LABEL_TAIL_RE = re.compile(r"\s*\|\s*Labels:.*$", re.IGNORECASE)
_LLM_HEADING_NOISE_RE = re.compile(
    r"^(?:#\d+\s*)?(?:\[(?:open|closed|merged)\]\s*)?(?:(?:feat|fix|perf|docs|chore|refactor|test|epic)(?:\([^)]*\))?:\s*)?",
    re.IGNORECASE,
)


def _clean_heading_for_llm(heading: str) -> str:
    """Strip GitHub issue numbers, states, conventional-commit prefixes, and label tails for natural LLM prose."""
    cleaned = _LABEL_TAIL_RE.sub("", heading).strip()
    cleaned = _LLM_HEADING_NOISE_RE.sub("", cleaned).strip(" :-")
    return cleaned
_STOP_TERMS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
        "could", "should", "about", "there", "their", "which", "when", "where", "what",
        "were", "been", "being", "into", "onto", "also", "just", "very", "more", "some",
        "than", "then", "them", "they", "your", "ours", "only", "both", "each", "other",
        "here", "does", "done", "make", "need", "want", "please", "thanks", "hello",
        "okay", "yeah", "yes", "well", "like", "know", "think", "talk", "let", "lets",
        "our", "are", "was", "not", "can", "you", "all", "but", "how", "why", "who",
        "issue", "issues", "ticket", "tickets", "task", "tasks", "item", "items",
    }
)


def _extract_terms(text: str) -> list[str]:
    lowered = text.lower()
    terms = [
        t.strip(".-_/'")
        for t in _TERM_RE.findall(lowered)
        if len(t.strip(".-_/'")) >= 2 and t.strip(".-_/'") not in _STOP_TERMS
    ]
    # Canonicalize numbered compound references (`phase 6` / `phase-6` / `issue #3` -> `phase-6`, `issue-3`)
    # and weight them 2x so Phase 6 never collides with Phase 5.
    for prefix, num in _COMPOUND_NUM_RE.findall(lowered):
        canonical = f"{prefix}-{num}"
        terms.append(canonical)
        terms.append(canonical)
    return terms


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return max(int(len(text.split()) * 1.35), int(len(text) / 3.8), 1)


def _best_matching_line(body: str, q_terms: set[str], q_refs: set[str]) -> str:
    """Pick the single line/sentence inside a chunk body that best matches the query."""
    candidates: list[str] = []
    for raw_ln in body.splitlines():
        ln = re.sub(r"\s+", " ", raw_ln).strip()
        if not ln:
            continue
        # Further split long multi-sentence paragraphs cleanly
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9#])", ln) if p.strip()]
        candidates.extend(parts or [ln])
    if not candidates:
        return ""
    if len(candidates) == 1:
        return candidates[0]

    best_line = candidates[0]
    best_hits = -1
    for cand in candidates:
        c_terms = set(_extract_terms(cand))
        hits = len(c_terms & q_terms)
        if q_refs and (set(_REF_ID_RE.findall(cand)) & q_refs):
            hits += 3
        if hits > best_hits:
            best_hits = hits
            best_line = cand
    return best_line


@dataclass(frozen=True, slots=True)
class ContextHint:
    """Compact context tag surfaced beside opponent captions (e.g. `(Bug #1: Lỗi timeout)`)."""

    label: str
    snippet: str
    score: float


@dataclass(slots=True)
class DocumentChunk:
    heading_buf: bytearray
    body_buf: bytearray
    token_count: int
    term_freq: Counter[str] = field(default_factory=Counter)
    doc_len: int = 0
    is_closed: bool = False

    @property
    def heading(self) -> str:
        return self.heading_buf.decode("utf-8", errors="replace")

    @property
    def body(self) -> str:
        return self.body_buf.decode("utf-8", errors="replace")

    @property
    def formatted(self) -> str:
        """Format chunk for LLM prompt as clean spoken-friendly facts (never raw commit/issue title syntax)."""
        b = re.sub(r"\s+", " ", self.body).strip()
        h = _clean_heading_for_llm(self.heading)
        if b and len(b.split()) >= 8:
            # Put topic label cleanly without raw `[#1 [open] feat(...):]` so 1.5B LLM won't parrot titles
            return f"Topic ({h}): {b}" if h else b
        if h and b:
            return f"{h}: {b}"
        return b or h

    def zero_fill(self) -> None:
        if self.heading_buf:
            self.heading_buf[:] = b"\x00" * len(self.heading_buf)
            self.heading_buf.clear()
        if self.body_buf:
            self.body_buf[:] = b"\x00" * len(self.body_buf)
            self.body_buf.clear()
        self.term_freq.clear()
        self.token_count = 0
        self.doc_len = 0


class LocalDocumentRetriever:
    """In-memory BM25 retriever over section-aware meeting document chunks (< 2ms query)."""

    def __init__(self, *, max_chunk_tokens: int = 115) -> None:
        self._max_chunk_tokens = max_chunk_tokens
        self._chunks: list[DocumentChunk] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 1.0

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def ingest(self, raw_text: str) -> int:
        """Split `raw_text` into section-aware factual chunks and build local BM25 index."""
        self.wipe()
        if not raw_text or not raw_text.strip():
            return 0

        sections: list[tuple[str, list[str]]] = []
        cur_heading = ""
        cur_lines: list[str] = []

        raw_lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw_text.splitlines()]
        non_empty = [ln for ln in raw_lines if ln]
        # In a GitHub Issues list (`### #6 [open] ...`), nested `## Overview` / `## Sub-issues`
        # inside an issue body must stay attached to that issue rather than splitting it apart!
        is_issue_list = any(_ISSUE_HEADING_RE.match(ln) for ln in non_empty)

        for line in non_empty:
            is_heading = (
                bool(_ISSUE_HEADING_RE.match(line))
                if is_issue_list
                else bool(_HEADING_RE.match(line))
            )
            if is_heading:
                if cur_lines:
                    sections.append((cur_heading, cur_lines))
                    cur_lines = []
                cur_heading = re.sub(r"^#{1,6}\s*", "", line).strip(" :")
            else:
                if is_issue_list and not cur_heading:
                    # Skip top-level banner line like "GitHub Issues (owner/repo) — 6 mục"
                    continue
                cleaned = re.sub(r"^#{1,6}\s*", "", line)
                cleaned = re.sub(r"^[\-\*\u2022]+\s*", "", cleaned).strip()
                if cleaned:
                    cur_lines.append(cleaned)

        if cur_lines:
            sections.append((cur_heading, cur_lines))
        elif cur_heading and not sections:
            sections.append((cur_heading, [cur_heading]))

        # Pack lines per section into <= max_chunk_tokens chunks (keeping heading attached)
        for heading, lines in sections:
            buf_lines: list[str] = []
            for ln in lines:
                candidate = "\n".join(buf_lines + [ln])
                if buf_lines and _est_tokens(f"{heading} {candidate}") > self._max_chunk_tokens:
                    self._add_chunk(heading, "\n".join(buf_lines))
                    buf_lines = [ln]
                else:
                    buf_lines.append(ln)
            if buf_lines:
                self._add_chunk(heading, "\n".join(buf_lines))

        if self._chunks:
            self._avg_len = max(
                1.0, sum(c.doc_len for c in self._chunks) / float(len(self._chunks))
            )
        return len(self._chunks)

    def _add_chunk(self, heading: str, body: str) -> None:
        h_clean = heading.strip()
        b_clean = body.strip()
        if not b_clean:
            return
        h_terms = _extract_terms(h_clean)
        b_terms = _extract_terms(b_clean)
        tf: Counter[str] = Counter(b_terms)
        # Weight heading terms 2x so mentioning a section topic retrieves its explanation immediately
        for ht in h_terms:
            tf[ht] += 2
        if not tf:
            return
        chunk = DocumentChunk(
            heading_buf=bytearray(h_clean.encode("utf-8")),
            body_buf=bytearray(b_clean.encode("utf-8")),
            token_count=_est_tokens(f"[{h_clean}] {b_clean}" if h_clean else b_clean),
            term_freq=tf,
            doc_len=sum(tf.values()),
            is_closed="[closed]" in h_clean.lower(),
        )
        self._chunks.append(chunk)
        for term in tf:
            self._df[term] += 1

    def retrieve(
        self,
        query: str,
        *,
        max_chunks: int = 2,
        max_tokens: int = 210,
    ) -> str:
        """Retrieve top 1-2 factual document chunks matching `query` in < 2ms (BM25)."""
        if not self._chunks or not query or not query.strip():
            return ""

        q_terms = _extract_terms(query)
        q_refs = set(_REF_ID_RE.findall(query))
        if not q_terms and not q_refs:
            # Generic opener (e.g. "talk about the issue we have") -> surface newest OPEN items first
            open_first = [c for c in self._chunks if not c.is_closed] or self._chunks
            chosen_fb: list[str] = []
            used_fb = 0
            for chunk in open_first:
                formatted = chunk.formatted
                toks = _est_tokens(formatted)
                if chosen_fb and used_fb + toks > max_tokens:
                    continue
                chosen_fb.append(formatted)
                used_fb += toks
                if len(chosen_fb) >= max_chunks:
                    break
            return "\n".join(chosen_fb)

        n_docs = len(self._chunks)
        k1 = 1.2
        b = 0.5
        scored: list[tuple[float, int, DocumentChunk]] = []

        for idx, chunk in enumerate(self._chunks):
            score = 0.0
            for term in set(q_terms):
                tf = chunk.term_freq.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (chunk.doc_len / self._avg_len))
                score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6))
            explicit_ref = bool(q_refs and chunk.heading and (q_refs & set(_REF_ID_RE.findall(chunk.heading))))
            if explicit_ref:
                score += 3.0
            if score > 0.0:
                # Slightly deprioritize already-closed issues unless explicitly referenced by #number
                if chunk.is_closed and not explicit_ref:
                    score *= 0.78
                scored.append((score, idx, chunk))

        if not scored:
            # Fallback to newest OPEN items instead of empty context on generic openers
            open_first = [c for c in self._chunks if not c.is_closed] or self._chunks
            chosen_fb = []
            used_fb = 0
            for chunk in open_first:
                formatted = chunk.formatted
                toks = _est_tokens(formatted)
                if chosen_fb and used_fb + toks > max_tokens:
                    continue
                chosen_fb.append(formatted)
                used_fb += toks
                if len(chosen_fb) >= max_chunks:
                    break
            return "\n".join(chosen_fb)

        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen: list[str] = []
        used_tokens = 0
        for _score, _idx, chunk in scored[: max_chunks * 2]:
            formatted = chunk.formatted
            toks = _est_tokens(formatted)
            if chosen and used_tokens + toks > max_tokens:
                continue
            chosen.append(formatted)
            used_tokens += toks
            if len(chosen) >= max_chunks:
                break

        return "\n".join(chosen)

    def retrieve_hints(
        self,
        query: str,
        *,
        max_hints: int = 2,
        min_score: float = 0.65,
    ) -> list[ContextHint]:
        """Return 1-2 compact context tags matching an opponent's utterance (< 2ms BM25)."""
        if not self._chunks or not query or not query.strip():
            return []

        q_terms = set(_extract_terms(query))
        q_refs = set(_REF_ID_RE.findall(query))
        if not q_terms and not q_refs:
            return []

        n_docs = len(self._chunks)
        k1 = 1.2
        b = 0.5
        effective_min = min_score if n_docs > 2 else min(min_score, 0.45)
        scored: list[tuple[float, int, DocumentChunk]] = []

        for idx, chunk in enumerate(self._chunks):
            score = 0.0
            matched_terms = 0
            for term in q_terms:
                tf = chunk.term_freq.get(term, 0)
                if tf == 0:
                    continue
                matched_terms += 1
                df = self._df.get(term, 0)
                idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (chunk.doc_len / self._avg_len))
                score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6))

            # Strong boost when opponent mentions an explicit issue/bug number present in chunk heading
            ref_matched = False
            if q_refs and chunk.heading:
                h_refs = set(_REF_ID_RE.findall(chunk.heading))
                if q_refs & h_refs:
                    score += 3.0
                    matched_terms += 1
                    ref_matched = True

            # Precision gate: require >=2 matched terms, an explicit #ref match, or a strong single high-IDF term
            passes_gate = (
                ref_matched
                or (matched_terms >= 2 and score >= effective_min)
                or (matched_terms == 1 and score >= 1.1)
            )
            if passes_gate:
                scored.append((score, idx, chunk))

        if not scored:
            return []

        scored.sort(key=lambda item: (-item[0], item[1]))
        hints: list[ContextHint] = []
        seen_labels: set[str] = set()
        for score, _idx, chunk in scored:
            best_line = _best_matching_line(chunk.body, q_terms, q_refs)
            raw_label = _LABEL_TAIL_RE.sub("", chunk.heading).strip()
            if not raw_label:
                raw_label = best_line or chunk.body.strip()
            if len(raw_label) > 72:
                raw_label = raw_label[:69].rstrip() + "..."
            norm_key = raw_label.lower()
            if not norm_key or norm_key in seen_labels:
                continue
            seen_labels.add(norm_key)
            snippet = best_line or chunk.body.strip()
            if len(snippet) > 160:
                snippet = snippet[:157].rstrip() + "..."
            hints.append(ContextHint(label=raw_label, snippet=snippet, score=round(score, 3)))
            if len(hints) >= max_hints:
                break
        return hints

    def wipe(self) -> None:
        """FR-15 zero-retention wipe: overwrite all chunk bytearrays with 0x00."""
        for chunk in self._chunks:
            chunk.zero_fill()
        self._chunks.clear()
        self._df.clear()
        self._avg_len = 1.0
