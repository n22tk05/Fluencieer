"""Lightweight (< 2ms) Local BM25 Section Micro-RAG Retriever with FR-15 Zero-Fill Wipe.

Stores uploaded `.txt`/`.md` meeting documents strictly in local RAM as section-aware chunks
(`Heading + body explanation`, <= 120 tokens each) so `Qwen2.5 1.5B` receives the exact
factual paragraph relevant to the live conversation turn instead of parroting bare headings.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from app.semantic_embedder import EmbedderProtocol, LocalSemanticEmbedder

_HEADING_RE = re.compile(r"^(?:#{1,6}\s+.+|(?:\d+\.)+\s+[A-Z].+|[A-Z][A-Za-z0-9 /\-]{2,60}:)$")
_ISSUE_HEADING_RE = re.compile(
    r"^#{1,6}\s+(?:#\d+\b|Commits\b|Project Overview\b)", re.IGNORECASE
)
_BANNER_LINE_RE = re.compile(
    r"^GitHub (?:Repo Overview|Issues|Pull Requests|Recent Commits)\b",
    re.IGNORECASE,
)
_TERM_RE = re.compile(r"[a-z0-9][a-z0-9\-_/.']{1,30}")
_COMPOUND_NUM_RE = re.compile(
    r"\b(phase|issue|bug|pr|ticket|sprint|step|tier|part|milestone|m)[\s\-_#]+(\d{1,4})\b",
    re.IGNORECASE,
)
_REF_ID_RE = re.compile(r"(?:#|bug\s*#?|issue\s*#?|pr\s*#?|ticket\s*#?)(\d{1,6})\b", re.IGNORECASE)
_LABEL_TAIL_RE = re.compile(r"\s*\|\s*Labels:.*$", re.IGNORECASE)
_TIMELINE_TAG_RE = re.compile(
    r"\s*\|\s*(?:closed|updated|created)\s+\d{4}-\d{2}-\d{2}(?:\s*\([^)]*\))?",
    re.IGNORECASE,
)
_LLM_HEADING_NOISE_RE = re.compile(
    r"^(?:#\d+\s*)?(?:\[(?:open|closed|merged)\]\s*)?(?:(?:feat|fix|perf|docs|chore|refactor|test|epic)(?:\([^)]*\))?:\s*)?",
    re.IGNORECASE,
)
_GITHUB_DATE_RE = re.compile(
    r"\b(?P<action>closed|updated|created)\s+(?P<iso>\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DMY_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MON_PATTERN = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_MD_TEXT_DATE_RE = re.compile(
    rf"\b(?P<mon>{_MON_PATTERN})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(?P<year>\d{{4}}))?\b",
    re.IGNORECASE,
)
_DAY_MON_TEXT_DATE_RE = re.compile(
    rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mon>{_MON_PATTERN})\.?(?:,?\s+(?P<year>\d{{4}}))?\b",
    re.IGNORECASE,
)
_DAYS_AGO_RE = re.compile(r"\b(\d{1,2})\s*(?:days?|ngày)\s*(?:ago|trước)\b", re.IGNORECASE)
_WEEKS_AGO_RE = re.compile(r"\b(\d{1,2})\s*(?:weeks?|tuần)\s*(?:ago|trước)\b", re.IGNORECASE)
_LAST_ITEM_RE = re.compile(r"\b(?:the\s+)?last\s+(?!week\b|month\b|year\b|quarter\b)[a-z]+\b", re.IGNORECASE)


_EPIC_RE = re.compile(
    r"\bepic\b|\btracking issue\b|sub-issues|\[\s*[x ]\s*\]\s*#\d+",
    re.IGNORECASE,
)


def _is_epic_chunk(heading: str, body: str) -> bool:
    """Return True if a chunk is a meta-tracking Epic/checklist rather than concrete technical work."""
    h_low = heading.lower()
    if "epic(" in h_low or h_low.startswith("epic:") or " epic " in f" {h_low} ":
        return True
    return len(_EPIC_RE.findall(body)) >= 2


_COMMIT_PREFIX_RE = re.compile(
    r"\b(?:feat|fix|perf|docs|chore|refactor|test|ci|build)\(([^)]*)\):\s*",
    re.IGNORECASE,
)


def _clean_commits_body_for_llm(body: str) -> str:
    """Turn raw conventional-commit bullets (`test(local-server): ...`) into spoken-friendly prose."""
    cleaned_lines: list[str] = []
    for raw_ln in body.splitlines():
        ln = re.sub(r"\s+", " ", raw_ln).strip()
        if not ln:
            continue
        # Replace `test(local-server): msg` -> `local server: msg` (no raw hyphenated commit tags)
        ln = _COMMIT_PREFIX_RE.sub(
            lambda m: f"{m.group(1).replace('-', ' ').strip()}: " if m.group(1).strip() else "",
            ln,
        )
        # Strip trailing `(@author)` so LLM doesn't read handles aloud
        ln = re.sub(r"\s*\(@[A-Za-z0-9_-]+\)\s*$", "", ln).strip()
        if ln:
            cleaned_lines.append(ln)
    return "; ".join(cleaned_lines)


_PHASE_SCOPE_RE = re.compile(r"\(((?:phase|m)[\s\-]?\d+)\)", re.IGNORECASE)


def _clean_heading_for_llm(heading: str) -> str:
    """Strip GitHub issue numbers, states, conventional-commit prefixes, timeline & label tails.

    Preserves milestone/phase scope (e.g. `perf(phase-6): ...` -> `Phase 6 — ...`) so small LLMs
    never confuse Phase 6 tasks with Phase 5.
    """
    cleaned = _LABEL_TAIL_RE.sub("", heading)
    cleaned = _TIMELINE_TAG_RE.sub("", cleaned).strip()
    scope_match = _PHASE_SCOPE_RE.search(cleaned)
    cleaned = _LLM_HEADING_NOISE_RE.sub("", cleaned).strip(" :-")
    if scope_match:
        scope_label = scope_match.group(1).replace("-", " ").title()
        if scope_label.lower() not in cleaned.lower():
            cleaned = f"{scope_label} — {cleaned}" if cleaned else scope_label
    return cleaned


def _safe_date(year: int, month: int, day: int) -> date | None:
    if year < 2000 or year > 2100:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _parse_dates_in_text(text: str, today: date) -> list[date]:
    """Extract calendar dates (`YYYY-MM-DD`, `DD/MM/YYYY`, `Dec 5`, `5 Dec 2026`) from prose."""
    found: list[date] = []
    for y_s, m_s, d_s in _ISO_DATE_RE.findall(text):
        d = _safe_date(int(y_s), int(m_s), int(d_s))
        if d is not None:
            found.append(d)
    for d_s, m_s, y_s in _DMY_DATE_RE.findall(text):
        d = _safe_date(int(y_s), int(m_s), int(d_s))
        if d is not None:
            found.append(d)
    for rx in (_MD_TEXT_DATE_RE, _DAY_MON_TEXT_DATE_RE):
        for match in rx.finditer(text):
            mon = _MONTH_MAP.get(match.group("mon").lower())
            if mon is None:
                continue
            day_i = int(match.group("day"))
            year_raw = match.group("year")
            if year_raw:
                d = _safe_date(int(year_raw), mon, day_i)
            else:
                d = _safe_date(today.year, mon, day_i)
                if d is not None and (d - today).days > 30:
                    d = _safe_date(today.year - 1, mon, day_i)
            if d is not None:
                found.append(d)
    return found


def _extract_chunk_date(heading: str, body: str, today: date) -> tuple[date | None, str]:
    """Extract the primary calendar date and optional action (`closed`/`updated`/`created`) of a chunk."""
    gh = _GITHUB_DATE_RE.search(heading)
    if gh:
        try:
            return date.fromisoformat(gh.group("iso")), gh.group("action").lower()
        except ValueError:
            pass
    h_dates = _parse_dates_in_text(heading, today)
    if h_dates:
        return max(h_dates), ""
    b_dates = _parse_dates_in_text(body, today)
    if b_dates:
        return max(b_dates), ""
    return None, ""


def _format_compact_relative(target: date, today: date) -> str:
    """Short relative time badge for UI hints (e.g. `today`, `yesterday`, `last week`)."""
    delta = (today - target).days
    if delta == 0:
        return "today"
    if delta == 1:
        return "yesterday"
    if 2 <= delta <= 6:
        return f"{delta}d ago"
    if 7 <= delta <= 13:
        return "last week"
    if 14 <= delta <= 27:
        return f"{delta // 7}w ago"
    if 28 <= delta <= 59:
        return "last month"
    if delta >= 60:
        return target.strftime("%b %Y")
    return target.isoformat()


def _format_llm_date_label(target: date, action: str, today: date) -> str:
    """Human-readable date stamp embedded in `DocumentChunk.formatted` for Qwen2.5 1.5B."""
    delta = (today - target).days
    if delta == 0:
        rel = "today"
    elif delta == 1:
        rel = "yesterday"
    elif 2 <= delta <= 6:
        rel = f"{delta} days ago, this week"
    elif 7 <= delta <= 13:
        rel = f"{delta} days ago, last week"
    elif 14 <= delta <= 27:
        rel = f"{delta // 7} weeks ago"
    elif 28 <= delta <= 59:
        rel = "last month"
    elif delta >= 60:
        rel = f"{max(2, delta // 30)} months ago"
    else:
        rel = f"in {-delta}d"
    prefix = f"{action} " if action else ""
    return f"{prefix}{target.isoformat()}, {rel}"


def _extract_temporal_intent(query: str, today: date) -> tuple[date | None, date | None, bool]:
    """Parse temporal references from a live spoken query -> `(window_start, window_end, wants_latest)`."""
    q = query.lower()
    if any(p in q for p in ("yesterday", "hôm qua")):
        d = today - timedelta(days=1)
        return d, d, False
    if any(p in q for p in ("today", "hôm nay")):
        return today, today, True
    if any(p in q for p in ("last week", "tuần trước")):
        return today - timedelta(days=14), today - timedelta(days=5), False
    if any(p in q for p in ("this week", "tuần này")):
        return today - timedelta(days=6), today, False
    if any(p in q for p in ("last month", "tháng trước")):
        return today - timedelta(days=45), today - timedelta(days=18), False

    m_days = _DAYS_AGO_RE.search(q)
    if m_days:
        n = int(m_days.group(1))
        return today - timedelta(days=n + 1), today - timedelta(days=max(0, n - 1)), False

    m_weeks = _WEEKS_AGO_RE.search(q)
    if m_weeks:
        n = int(m_weeks.group(1))
        return today - timedelta(days=n * 7 + 3), today - timedelta(days=max(0, n * 7 - 3)), False

    explicit = _parse_dates_in_text(query, today)
    if explicit:
        d = explicit[-1]
        return d, d, False

    wants_latest = (
        any(
            w in q
            for w in (
                "latest", "newest", "recent", "recently", "most recent",
                "just pushed", "just updated", "mới nhất", "gần đây", "gần nhất", "vừa rồi",
            )
        )
        or bool(_LAST_ITEM_RE.search(q))
    )
    return None, None, wants_latest


def _temporal_score_adjustment(
    chunk_date: date | None,
    intent: tuple[date | None, date | None, bool],
    today: date,
) -> tuple[float, bool]:
    """Return `(multiplier, exact_window_match)` for a chunk under the detected temporal intent."""
    w_start, w_end, wants_latest = intent
    if w_start is not None and w_end is not None:
        if chunk_date is None:
            return 0.78, False
        if w_start <= chunk_date <= w_end:
            return 1.50, True
        if (w_start - timedelta(days=2)) <= chunk_date <= (w_end + timedelta(days=2)):
            return 1.15, False
        return 0.65, False
    if wants_latest:
        if chunk_date is None:
            return 0.85, False
        age = max(0, (today - chunk_date).days)
        if age == 0:
            return 1.75, False
        if age == 1:
            return 1.45, False
        if age <= 3:
            return 1.12, False
        if age <= 7:
            return 0.85, False
        return 0.65, False
    return 1.0, False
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


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Single ranked document chunk for Content-Guided Intent Branching (1 chunk -> 1 GPU slot)."""

    label: str
    formatted: str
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
    is_epic: bool = False
    chunk_date: date | None = None
    date_label: str = ""

    @property
    def heading(self) -> str:
        return self.heading_buf.decode("utf-8", errors="replace")

    @property
    def body(self) -> str:
        return self.body_buf.decode("utf-8", errors="replace")

    @property
    def formatted(self) -> str:
        """Format chunk for LLM prompt as clean spoken-friendly facts (never raw commit/issue title syntax)."""
        body_no_meta = "\n".join(
            ln for ln in self.body.splitlines() if not ln.strip().lower().startswith("metadata:")
        )
        b = re.sub(r"\s+", " ", body_no_meta).strip()
        h = _clean_heading_for_llm(self.heading)
        if h.lower().startswith("commits"):
            topic = f"Recent Commits ({self.date_label})" if self.date_label else "Recent Commits"
            spoken_commits = _clean_commits_body_for_llm(self.body)
            return f"{topic}: {spoken_commits}" if spoken_commits else topic
        topic = f"{h} ({self.date_label})" if (h and self.date_label) else (h or self.date_label)
        if b and len(b.split()) >= 8:
            # Put topic label cleanly without raw `[#1 [open] feat(...):]` so 1.5B LLM won't parrot titles
            return f"Topic ({topic}): {b}" if topic else b
        if topic and b:
            return f"{topic}: {b}"
        return b or topic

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
        self.chunk_date = None
        self.date_label = ""


class LocalDocumentRetriever:
    """In-memory Hybrid Semantic (CPU ONNX) + BM25 retriever over meeting document chunks."""

    def __init__(
        self,
        *,
        max_chunk_tokens: int = 155,
        embedder: EmbedderProtocol | None = None,
        today_provider: Callable[[], date] | None = None,
    ) -> None:
        self._max_chunk_tokens = max_chunk_tokens
        self._chunks: list[DocumentChunk] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 1.0
        self._embedder: EmbedderProtocol = embedder or LocalSemanticEmbedder()
        self._embeddings: np.ndarray | None = None
        self._today_provider: Callable[[], date] = today_provider or date.today

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def total_tokens(self) -> int:
        return sum(c.token_count for c in self._chunks)

    def format_all_clean(self, *, max_tokens: int = 1250) -> str | None:
        """If the full cleaned document fits within `max_tokens`, return ALL of it for Pinned Prefix."""
        if not self._chunks:
            return None
        # Order: concrete open tasks first, then epics, then closed items
        ordered = sorted(
            self._chunks,
            key=lambda c: (1 if c.is_closed else 0, 1 if c.is_epic else 0),
        )
        lines = [c.formatted for c in ordered if c.formatted]
        joined = "\n".join(lines)
        if _est_tokens(joined) <= max_tokens:
            return joined
        return None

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
                if is_issue_list and (not cur_heading or _BANNER_LINE_RE.match(line)):
                    # Skip top-level banner lines like "GitHub Repo Overview / Issues / Recent Commits (...)"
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
            # Build local CPU ONNX semantic embeddings once during pre-meeting prep (~30ms)
            embed_inputs = [c.formatted for c in self._chunks]
            mat = self._embedder.embed_texts(embed_inputs)
            if mat is not None and mat.shape[0] == len(self._chunks):
                self._embeddings = mat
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
        today = self._today_provider()
        chunk_date, date_action = _extract_chunk_date(h_clean, b_clean, today)
        date_label = (
            _format_llm_date_label(chunk_date, date_action, today)
            if chunk_date is not None
            else ""
        )
        chunk = DocumentChunk(
            heading_buf=bytearray(h_clean.encode("utf-8")),
            body_buf=bytearray(b_clean.encode("utf-8")),
            token_count=_est_tokens(f"[{h_clean}] {b_clean}" if h_clean else b_clean),
            term_freq=tf,
            doc_len=sum(tf.values()),
            is_closed="[closed]" in h_clean.lower(),
            is_epic=_is_epic_chunk(h_clean, b_clean),
            chunk_date=chunk_date,
            date_label=date_label,
        )
        self._chunks.append(chunk)
        for term in tf:
            self._df[term] += 1

    def _fallback_newest_open(self, max_chunks: int, max_tokens: int) -> str:
        """Return newest OPEN chunks (by descending chunk_date if dated) for generic openers."""
        open_first = [c for c in self._chunks if not c.is_closed] or list(self._chunks)
        # Prefer newest dated chunks first (domain-agnostic), keeping original order as tie-breaker
        open_first = sorted(
            open_first,
            key=lambda c: (0 if c.chunk_date is not None else 1, -(c.chunk_date.toordinal()) if c.chunk_date else 0),
        )
        chosen: list[str] = []
        used = 0
        for chunk in open_first:
            formatted = chunk.formatted
            toks = _est_tokens(formatted)
            if chosen and used + toks > max_tokens:
                continue
            chosen.append(formatted)
            used += toks
            if len(chosen) >= max_chunks:
                break
        return "\n".join(chosen)

    def _semantic_scores(self, query: str) -> list[float] | None:
        """Compute L2-normalized cosine similarity against all indexed chunks (< 15ms CPU)."""
        if self._embeddings is None or len(self._chunks) == 0:
            return None
        q_vec = self._embedder.embed_query(query)
        if q_vec is None or q_vec.shape[0] != self._embeddings.shape[1]:
            return None
        sims = self._embeddings @ q_vec
        return [float(x) for x in sims]

    def _bm25_scores(self, q_terms: set[str]) -> tuple[list[float], list[int]]:
        n_docs = len(self._chunks)
        k1 = 1.2
        b = 0.5
        scores: list[float] = []
        matched_counts: list[int] = []
        for chunk in self._chunks:
            score = 0.0
            hits = 0
            for term in q_terms:
                tf = chunk.term_freq.get(term, 0)
                if tf == 0:
                    continue
                hits += 1
                df = self._df.get(term, 0)
                idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (chunk.doc_len / self._avg_len))
                score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6))
            scores.append(score)
            matched_counts.append(hits)
        return scores, matched_counts

    def retrieve(
        self,
        query: str,
        *,
        max_chunks: int = 3,
        max_tokens: int = 260,
    ) -> str:
        """Retrieve top 1-3 factual document chunks via Hybrid Semantic (ONNX) + BM25."""
        if not self._chunks or not query or not query.strip():
            return ""

        q_terms = set(_extract_terms(query))
        q_refs = set(_REF_ID_RE.findall(query))
        sem_scores = self._semantic_scores(query)
        if not q_terms and not q_refs and sem_scores is None:
            return self._fallback_newest_open(max_chunks, max_tokens)

        bm25_raw, _ = self._bm25_scores(q_terms)
        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        q_low = query.lower()
        wants_epic = any(w in q_low for w in ("epic", "milestone", "overview", "roadmap"))
        today = self._today_provider()
        has_dated_chunks = any(c.chunk_date is not None for c in self._chunks)
        temporal_intent = _extract_temporal_intent(query, today) if has_dated_chunks else (None, None, False)

        scored: list[tuple[float, int, DocumentChunk]] = []
        for idx, chunk in enumerate(self._chunks):
            explicit_ref = bool(
                q_refs and chunk.heading and (q_refs & set(_REF_ID_RE.findall(chunk.heading)))
            )
            t_mult, exact_time = _temporal_score_adjustment(chunk.chunk_date, temporal_intent, today)
            bm_val = bm25_raw[idx]
            if sem_scores is not None:
                sem_val = max(0.0, sem_scores[idx])
                norm_bm = (bm_val / max_bm25) if max_bm25 > 1e-6 else 0.0
                # Hybrid score: 70% semantic understanding + 30% exact lexical/BM25 match
                score = (0.70 * sem_val) + (0.30 * norm_bm)
                if explicit_ref:
                    score += 0.65
                if exact_time:
                    score += 0.35
                # Ignore weak semantic background noise when there is zero lexical/temporal overlap
                if sem_val < 0.42 and bm_val == 0.0 and not explicit_ref and not exact_time:
                    score = 0.0
            else:
                score = bm_val + (3.0 if explicit_ref else 0.0) + (0.9 if exact_time else 0.0)

            if score > 0.0:
                score *= t_mult
                # Prefer concrete technical issues over meta-Epic wrappers unless user asks for Epic
                if chunk.is_epic and not wants_epic and not explicit_ref:
                    score *= 0.48
                if chunk.is_closed and not explicit_ref and not exact_time:
                    score *= 0.78
                scored.append((score, idx, chunk))

        if not scored:
            return self._fallback_newest_open(max_chunks, max_tokens)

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

    def _compact_chunk_label(self, chunk: DocumentChunk, today: date) -> str:
        """Build a crisp <= 26-char topic/source label for branch UI pills and session logs."""
        raw = _TIMELINE_TAG_RE.sub("", _LABEL_TAIL_RE.sub("", chunk.heading)).strip()
        low = raw.lower()
        if "project overview" in low or "readme" in low:
            return "README"
        if low.startswith("commits"):
            if chunk.chunk_date is not None:
                return f"Commits · {_format_compact_relative(chunk.chunk_date, today)}"
            return "Commits"
        m_num = re.match(r"^(#\d+)\s*(?:\[(?:open|closed|merged)\]\s*)?(.*)$", raw, re.IGNORECASE)
        if m_num:
            num = m_num.group(1)
            rest = _LLM_HEADING_NOISE_RE.sub("", m_num.group(2)).strip()
            base = f"{num} {rest}".strip() if rest else num
        else:
            base = _LLM_HEADING_NOISE_RE.sub("", raw).strip() or "Tài liệu"
        if len(base) > 26:
            base = base[:23].rstrip() + "..."
        return base

    def retrieve_chunks(
        self,
        query: str,
        *,
        max_chunks: int = 3,
        max_tokens_per_chunk: int = 120,
        min_rel_score: float = 0.65,
    ) -> list[RetrievedChunk]:
        """Minimal 2-signal retriever (Semantic ONNX + BM25, plus explicit date/ref match only)."""
        if not self._chunks:
            return []
        today = self._today_provider()
        q_clean = (query or "").strip()
        if not q_clean:
            return self._fallback_newest_open_chunks(max_chunks, today)

        q_terms = set(_extract_terms(q_clean))
        q_refs = set(_REF_ID_RE.findall(q_clean))
        sem_scores = self._semantic_scores(q_clean)
        if not q_terms and not q_refs and sem_scores is None:
            return self._fallback_newest_open_chunks(max_chunks, today)

        bm25_raw, _ = self._bm25_scores(q_terms)
        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        has_dated_chunks = any(c.chunk_date is not None for c in self._chunks)
        temporal_intent = _extract_temporal_intent(q_clean, today) if has_dated_chunks else (None, None, False)

        scored: list[tuple[float, float, int, DocumentChunk]] = []
        for idx, chunk in enumerate(self._chunks):
            explicit_ref = bool(
                q_refs and chunk.heading and (q_refs & set(_REF_ID_RE.findall(chunk.heading)))
            )
            t_mult, exact_time = _temporal_score_adjustment(chunk.chunk_date, temporal_intent, today)
            bm_val = bm25_raw[idx]
            sem_val = max(0.0, sem_scores[idx]) if sem_scores is not None else 1.0
            if sem_scores is not None:
                norm_bm = (bm_val / max_bm25) if max_bm25 > 1e-6 else 0.0
                score = (0.70 * sem_val) + (0.30 * norm_bm)
                if explicit_ref:
                    score += 0.65
                if exact_time:
                    score += 0.35
                if sem_val < 0.42 and bm_val == 0.0 and not explicit_ref and not exact_time:
                    score = 0.0
            else:
                score = bm_val + (3.0 if explicit_ref else 0.0) + (0.9 if exact_time else 0.0)

            if score > 0.0:
                score *= t_mult
                scored.append((score, sem_val, idx, chunk))

        if not scored:
            return self._fallback_newest_open_chunks(max_chunks, today)

        scored.sort(key=lambda item: (-item[0], item[2]))
        top_score = scored[0][0]
        floor_score = top_score * min_rel_score

        out: list[RetrievedChunk] = []
        seen_headings: set[str] = set()
        for score, sem_val, _idx, chunk in scored:
            if out and (score < floor_score or (sem_scores is not None and sem_val < 0.48)):
                break
            h_key = chunk.heading.strip().lower()
            if h_key and h_key in seen_headings:
                continue
            if h_key:
                seen_headings.add(h_key)
            formatted = chunk.formatted
            if _est_tokens(formatted) > max_tokens_per_chunk:
                max_chars = int(max_tokens_per_chunk * 3.8)
                formatted = formatted[:max_chars].rsplit(" ", 1)[0].strip()
            body_lines = [
                ln.strip()
                for ln in chunk.body.splitlines()
                if ln.strip() and not ln.strip().lower().startswith("metadata:")
            ]
            snippet = body_lines[0] if body_lines else ""
            if len(snippet) > 140:
                snippet = snippet[:137].rstrip() + "..."
            out.append(
                RetrievedChunk(
                    label=self._compact_chunk_label(chunk, today),
                    formatted=formatted,
                    snippet=snippet,
                    score=round(score, 3),
                )
            )
            if len(out) >= max_chunks:
                break
        return out

    def _fallback_newest_open_chunks(self, max_chunks: int, today: date) -> list[RetrievedChunk]:
        open_first = [c for c in self._chunks if not c.is_closed] or list(self._chunks)
        open_first = sorted(
            open_first,
            key=lambda c: (0 if c.chunk_date is not None else 1, -(c.chunk_date.toordinal()) if c.chunk_date else 0),
        )
        out: list[RetrievedChunk] = []
        seen_headings: set[str] = set()
        for chunk in open_first:
            h_key = chunk.heading.strip().lower()
            if h_key and h_key in seen_headings:
                continue
            if h_key:
                seen_headings.add(h_key)
            snippet = chunk.body.strip().splitlines()[0].strip() if chunk.body.strip() else ""
            if len(snippet) > 140:
                snippet = snippet[:137].rstrip() + "..."
            out.append(
                RetrievedChunk(
                    label=self._compact_chunk_label(chunk, today),
                    formatted=chunk.formatted,
                    snippet=snippet,
                    score=0.5,
                )
            )
            if len(out) >= max_chunks:
                break
        return out

    def retrieve_hints(
        self,
        query: str,
        *,
        max_hints: int = 2,
        min_score: float = 0.65,
    ) -> list[ContextHint]:
        """Return 1-2 compact context tags matching an opponent's utterance (Hybrid Semantic + BM25)."""
        if not self._chunks or not query or not query.strip():
            return []

        q_terms = set(_extract_terms(query))
        q_refs = set(_REF_ID_RE.findall(query))
        sem_scores = self._semantic_scores(query)
        if not q_terms and not q_refs and sem_scores is None:
            return []

        n_docs = len(self._chunks)
        bm25_raw, matched_counts = self._bm25_scores(q_terms)
        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        effective_min = min_score if n_docs > 2 else min(min_score, 0.45)
        today = self._today_provider()
        has_dated_chunks = any(c.chunk_date is not None for c in self._chunks)
        temporal_intent = _extract_temporal_intent(query, today) if has_dated_chunks else (None, None, False)
        scored: list[tuple[float, int, DocumentChunk]] = []

        for idx, chunk in enumerate(self._chunks):
            bm_val = bm25_raw[idx]
            matched_terms = matched_counts[idx]
            ref_matched = bool(
                q_refs and chunk.heading and (q_refs & set(_REF_ID_RE.findall(chunk.heading)))
            )
            t_mult, exact_time = _temporal_score_adjustment(chunk.chunk_date, temporal_intent, today)
            if ref_matched:
                matched_terms += 1

            if sem_scores is not None:
                sem_val = max(0.0, sem_scores[idx])
                norm_bm = (bm_val / max_bm25) if max_bm25 > 1e-6 else 0.0
                score = (
                    (0.70 * sem_val)
                    + (0.30 * norm_bm)
                    + (0.65 if ref_matched else 0.0)
                    + (0.30 if exact_time else 0.0)
                )
                passes_gate = (
                    ref_matched
                    or (exact_time and (matched_terms >= 1 or sem_val >= 0.35))
                    or sem_val >= 0.56
                    or (sem_val >= 0.45 and matched_terms >= 1)
                    or (matched_terms >= 2 and bm_val >= effective_min)
                )
            else:
                score = bm_val + (3.0 if ref_matched else 0.0) + (0.85 if exact_time else 0.0)
                passes_gate = (
                    ref_matched
                    or (exact_time and matched_terms >= 1)
                    or (matched_terms >= 2 and score >= effective_min)
                    or (matched_terms == 1 and score >= 1.1)
                )

            if passes_gate:
                score *= t_mult
                if chunk.is_epic and not ref_matched:
                    score *= 0.55
                scored.append((score, idx, chunk))

        if not scored:
            return []

        scored.sort(key=lambda item: (-item[0], item[1]))
        hints: list[ContextHint] = []
        seen_labels: set[str] = set()
        for score, _idx, chunk in scored:
            best_line = _best_matching_line(chunk.body, q_terms, q_refs)
            raw_label = _TIMELINE_TAG_RE.sub("", _LABEL_TAIL_RE.sub("", chunk.heading)).strip()
            is_commits_chunk = raw_label.lower().startswith("commits")
            if is_commits_chunk and best_line:
                # Surface exact matching commit line with `(YYYY-MM-DD, today): feat(context)...`
                if chunk.chunk_date is not None:
                    rel = _format_compact_relative(chunk.chunk_date, today)
                    prefix = f"{chunk.chunk_date.isoformat()}, {rel}: "
                else:
                    prefix = "Commit: "
                max_body = 76 - len(prefix)
                commit_brief = best_line
                if len(commit_brief) > max_body:
                    commit_brief = commit_brief[: max(12, max_body - 3)].rstrip() + "..."
                final_label = f"{prefix}{commit_brief}"
            else:
                if not raw_label:
                    raw_label = best_line or chunk.body.strip()
                rel_suffix = (
                    f" · {_format_compact_relative(chunk.chunk_date, today)}"
                    if chunk.chunk_date is not None
                    else ""
                )
                max_base = 72 - len(rel_suffix)
                if len(raw_label) > max_base:
                    raw_label = raw_label[: max(12, max_base - 3)].rstrip() + "..."
                final_label = f"{raw_label}{rel_suffix}"
            norm_key = final_label.lower()
            if not norm_key or norm_key in seen_labels:
                continue
            seen_labels.add(norm_key)
            snippet = best_line or chunk.body.strip()
            if len(snippet) > 160:
                snippet = snippet[:157].rstrip() + "..."
            hints.append(ContextHint(label=final_label, snippet=snippet, score=round(score, 3)))
            if len(hints) >= max_hints:
                break
        return hints

    def wipe(self) -> None:
        """FR-15 zero-retention wipe: overwrite all chunk bytearrays & embedding vectors with 0x00."""
        for chunk in self._chunks:
            chunk.zero_fill()
        self._chunks.clear()
        self._df.clear()
        self._avg_len = 1.0
        if self._embeddings is not None:
            self._embeddings.fill(0.0)
            self._embeddings = None
