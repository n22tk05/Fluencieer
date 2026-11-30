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
_TERM_RE = re.compile(r"[a-z0-9][a-z0-9\-_/.']{1,30}")
_STOP_TERMS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
        "could", "should", "about", "there", "their", "which", "when", "where", "what",
        "were", "been", "being", "into", "onto", "also", "just", "very", "more", "some",
        "than", "then", "them", "they", "your", "ours", "only", "both", "each", "other",
        "here", "does", "done", "make", "need", "want", "please", "thanks", "hello",
        "okay", "yeah", "yes", "well", "like", "know", "think", "talk", "let", "lets",
        "our", "are", "was", "not", "can", "you", "all", "but", "how", "why", "who",
    }
)


def _extract_terms(text: str) -> list[str]:
    return [
        t.strip(".-_/'")
        for t in _TERM_RE.findall(text.lower())
        if len(t.strip(".-_/'")) >= 2 and t.strip(".-_/'") not in _STOP_TERMS
    ]


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return max(int(len(text.split()) * 1.35), int(len(text) / 3.8), 1)


@dataclass(slots=True)
class DocumentChunk:
    heading_buf: bytearray
    body_buf: bytearray
    token_count: int
    term_freq: Counter[str] = field(default_factory=Counter)
    doc_len: int = 0

    @property
    def heading(self) -> str:
        return self.heading_buf.decode("utf-8", errors="replace")

    @property
    def body(self) -> str:
        return self.body_buf.decode("utf-8", errors="replace")

    @property
    def formatted(self) -> str:
        h = self.heading.strip()
        b = self.body.strip()
        if h and b:
            return f"[{h}] {b}"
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

        for raw_line in raw_text.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line:
                continue
            if _HEADING_RE.match(line):
                if cur_lines:
                    sections.append((cur_heading, cur_lines))
                    cur_lines = []
                cur_heading = re.sub(r"^#{1,6}\s*", "", line).strip(" :")
            else:
                cleaned = re.sub(r"^[\-\*\u2022]+\s*", "", line).strip()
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
                candidate = " ".join(buf_lines + [ln])
                if buf_lines and _est_tokens(f"{heading} {candidate}") > self._max_chunk_tokens:
                    self._add_chunk(heading, " ".join(buf_lines))
                    buf_lines = [ln]
                else:
                    buf_lines.append(ln)
            if buf_lines:
                self._add_chunk(heading, " ".join(buf_lines))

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
        if not q_terms:
            return ""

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
            if score > 0.0:
                scored.append((score, idx, chunk))

        if not scored:
            return ""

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

    def wipe(self) -> None:
        """FR-15 zero-retention wipe: overwrite all chunk bytearrays with 0x00."""
        for chunk in self._chunks:
            chunk.zero_fill()
        self._chunks.clear()
        self._df.clear()
        self._avg_len = 1.0
