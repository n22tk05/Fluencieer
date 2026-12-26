"""Step 1 Pre-meeting GraphRAG Builder & Grounded Hotword Extractor (`FR-15` zero-retention).

Builds an in-memory `KnowledgeGraph` once before a meeting:
- Primary engine: Gemini REST API (`response_mime_type="application/json"`) using BYOK `GEMINI_API_KEY`.
- Fallback engine: deterministic Markdown/GitHub structural parser (`local_fallback`) when
  no key is configured, network fails, or Gemini returns invalid JSON.
- Grounded hotwords: extracts proper nouns, product/repo names, acronyms, and domain terms
  and verifies every Gemini-suggested term actually appears in the source document before
  returning it (ready to feed into Deepgram Nova-3 `keyterm` boosting and `Key Terms`).
- Zero-retention (`FR-15`): stores text payloads in mutable `bytearray` buffers and wipes them
  with `0x00` on `KnowledgeGraph.wipe()`.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import httpx

from app.stt.gemini_stt import resolve_gemini_api_key
from app.core.runtime_log import log_event
from app.llm.translator_gemini import DEFAULT_TRANSLATOR_MODEL, GEMINI_REST_BASE

VALID_NODE_TYPES = frozenset({"project", "feature", "issue", "commit", "metric", "concept"})
VALID_EDGE_RELS = frozenset(
    {"has_feature", "fixes", "implements", "modified_by", "related_to", "blocks", "part_of"}
)
DEFAULT_MAX_HOTWORDS = 50
DEFAULT_GRAPH_TIMEOUT_S = 18.0
MAX_DOC_CHARS_FOR_GEMINI = 14000

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_ISSUE_HEADING_RE = re.compile(
    r"^#{1,6}\s+(?:#\d+\b|Commits\b|Project Overview\b|Feature\s*:|Metric\s*:|Pull Requests?\b)",
    re.IGNORECASE,
)
_ISSUE_LIST_TRIGGER_RE = re.compile(
    r"^(?:#{1,6}\s+#\d+\b|GitHub (?:Repo Overview|Issues|Pull Requests|Recent Commits)\b)",
    re.IGNORECASE,
)
_BANNER_LINE_RE = re.compile(
    r"^GitHub (?:Repo Overview|Issues|Pull Requests|Recent Commits)\b",
    re.IGNORECASE,
)
_NESTED_BOILERPLATE_HEADINGS = frozenset(
    {
        "overview",
        "sub-issues",
        "sub issues",
        "summary",
        "details",
        "background",
        "notes",
        "checklist",
        "references",
        "tasks",
        "context",
        "description",
        "acceptance criteria",
        "implementation",
        "implementation notes",
    }
)
_GITHUB_REPO_RE = re.compile(r"\(([A-Za-z0-9_.-]+/([A-Za-z0-9_.-]+))\)")
_PHASE_RE = re.compile(r"\b(phase[\s\-_]?\d+|m\d+|milestone[\s\-_]?\d+)\b", re.IGNORECASE)
_ISSUE_REF_RE = re.compile(r"#(\d{1,6})\b")
_TICKET_RE = re.compile(r"(?<![A-Za-z0-9\-])([A-Z]{2,6}-\d{1,5})(?![A-Za-z0-9\-])")
_VERSIONED_PRODUCT_RE = re.compile(
    r"(?<![A-Za-z0-9\-])([A-Z][A-Za-z0-9.]*(?:\s+[A-Z][A-Za-z0-9.]*){0,2}-[0-9][A-Za-z0-9.]*)(?![A-Za-z0-9\-])"
)
_ACRONYM_RE = re.compile(r"(?<![A-Za-z0-9\-])([A-Z][A-Z0-9]{1,7})(?![A-Za-z0-9\-])")
_CAMEL_RE = re.compile(r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]+[0-9]+\.[0-9]+[A-Za-z0-9\-]*)\b")
_PROPER_PHRASE_RE = re.compile(
    r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z0-9]{2,}(?:-[A-Za-z0-9.]+)?){1,2})\b"
)
_CAP_WORD_RE = re.compile(r"(?<![A-Za-z0-9\-])([A-Z][a-z]{2,24})(?![A-Za-z0-9\-])")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_COMMIT_PREFIX_RE = re.compile(
    r"^(?:[-*]\s*)?(?:feat|fix|perf|docs|chore|refactor|test|ci|build)\(([^)]*)\):\s*",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NORM_TOKEN_RE = re.compile(r"[a-z0-9]+")

_HOTWORD_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
        "could", "should", "about", "there", "their", "which", "when", "where", "what",
        "were", "been", "being", "into", "onto", "also", "just", "very", "more", "some",
        "than", "then", "them", "they", "your", "ours", "only", "both", "each", "other",
        "here", "does", "done", "make", "need", "want", "okay", "yeah", "well", "like",
        "now", "are", "was", "not", "can", "you", "all", "but", "how", "why", "who",
        "project", "feature", "features", "helper", "helpers", "recent", "update", "updates",
        "updated", "closed", "open", "created", "overview", "tracking", "issue", "issues",
        "commit", "commits", "summary", "notes", "meeting", "labels", "enhancement", "bug",
        "documentation", "phase", "using", "based", "after", "before", "without", "through",
        "current", "first", "second", "third", "today", "yesterday", "week", "days", "ago",
        "add", "added", "adds", "fix", "fixed", "run", "runs", "keep", "keeps", "main",
        "local", "real", "time", "new", "old", "high", "low", "fast", "clean", "simple",
        "http", "https", "www", "com", "org", "net", "true", "false", "none", "null",
        "readme", "todo", "note", "notes", "section", "title", "body", "repo", "github",
        "sub", "key", "points", "point", "list", "step", "steps", "part", "mode", "type",
        "allow", "verify", "confirm", "enable", "disable", "store", "sync", "pass", "fail",
        "metadata", "status", "details", "context", "history", "system", "model", "models",
    }
)

_ACRONYM_STOPWORDS = frozenset(
    {
        "HTTP", "HTTPS", "URL", "URLS", "TODO", "NOTE", "OPEN", "PR", "PRS", "MD", "TXT",
        "MB", "GB", "KB", "TB", "PB", "MS", "NS", "US", "HZ", "KHZ", "MHZ", "GHZ",
        "PX", "FPS", "ID", "IDS", "OK", "UI", "UX", "IO", "AM", "PM", "VS", "EG", "IE",
        "IF", "OR", "IN", "ON", "AT", "TO", "BY", "OF", "AS", "IS", "IT", "NO", "SO",
        "UP", "DO", "GO", "BE", "WE", "HE", "ME", "MY", "AI",
    }
)

_LEADING_PHRASE_STOPWORDS = frozenset(
    {
        "the", "this", "that", "for", "with", "when", "new", "in", "on", "at", "by",
        "from", "to", "of", "and", "or", "it", "uses", "use", "using", "via", "ticket",
        "issue", "feature", "project", "verify", "confirm", "fixes", "fix", "add", "adds",
        "run", "runs", "keep", "keeps",
    }
)


def _norm_key(text: str) -> str:
    return " ".join(_NORM_TOKEN_RE.findall(text.lower()))


def _zero_buf(buf: bytearray) -> None:
    if buf:
        buf[:] = b"\x00" * len(buf)
        buf.clear()


def _clean_fact_text(raw: str) -> str:
    text = re.sub(r"\s+", " ", raw).strip(" -*•\t")
    text = _COMMIT_PREFIX_RE.sub(
        lambda m: f"{m.group(1).replace('-', ' ').strip()}: " if m.group(1).strip() else "",
        text,
    )
    text = re.sub(r"\s*\(@[A-Za-z0-9_-]+\)\s*$", "", text).strip()
    text = re.sub(r"[`*_]+", "", text).strip()
    return text[:220]


def _content_tokens(text: str) -> set[str]:
    return {
        t
        for t in _NORM_TOKEN_RE.findall(text.lower())
        if len(t) >= 3 and t not in _HOTWORD_STOPWORDS
    }


def _is_valid_hotword_candidate(term: str) -> bool:
    cleaned = re.sub(r"\s+", " ", term).strip(" ,.;:()[]{}\"'`#")
    if not cleaned or len(cleaned) < 2 or len(cleaned) > 42:
        return False
    words = cleaned.split()
    if len(words) > 3:
        return False
    low = cleaned.lower()
    if low in _HOTWORD_STOPWORDS:
        return False
    if len(words) == 1 and cleaned.isupper() and cleaned in _ACRONYM_STOPWORDS:
        return False
    # Reject all-lowercase single short/generic words
    if len(words) == 1 and cleaned.islower() and len(cleaned) < 4:
        return False
    if all(w.lower() in _HOTWORD_STOPWORDS for w in words):
        return False
    return bool(re.search(r"[A-Za-z]", cleaned))


def _trim_leading_stopwords(phrase: str) -> str:
    words = phrase.split()
    while len(words) > 1 and words[0].lower() in _LEADING_PHRASE_STOPWORDS:
        words.pop(0)
    return " ".join(words)


def _is_grounded_in_source(term: str, source_lower: str, source_norm: str) -> bool:
    """Return True only if `term` actually appears in the source document (anti-hallucination).

    Single alphanumeric words must match standalone boundaries (not hyphenated fragments like
    `UI` from `UI-104` or `INC` from `INC-4092`). Multi-word or compound terms may also match
    normalized token boundaries (e.g. `phase 6` <-> `phase-6`).
    """
    t_low = term.lower().strip()
    if not t_low:
        return False
    if re.search(rf"(?<![a-z0-9\-]){re.escape(t_low)}(?![a-z0-9\-])", source_lower):
        return True
    if re.search(r"[\s\-_/]", t_low):
        t_norm = _norm_key(term)
        if t_norm and len(t_norm) >= 2:
            return f" {t_norm} " in f" {source_norm} "
    return False


def extract_verified_hotwords(
    raw_text: str,
    *,
    gemini_terms: list[str] | None = None,
    max_terms: int | None = None,
) -> list[str]:
    """Extract and verify high-value STT/domain terms grounded in `raw_text`.

    When `max_terms` is `None` (default), returns 100% of verified grounded terms so the
    `KnowledgeGraph` layer never drops domain vocabulary. Consumers apply output-specific
    caps via `KnowledgeGraph.select_stt_keyterms()` or `KnowledgeGraph.select_core_terms()`.

    Priority order:
    1. Repo/product names (from GitHub headers like `(owner/repo)` or title headings)
    2. Versioned/hyphenated product names (`Deepgram Nova-3`, `Qwen2.5-3B`), CamelCase
       (`FastEmbed`, `PgBouncer`, `GitHub`) & ticket/phase IDs (`UI-104`, `INC-4092`)
    3. Proper noun phrases (`Google Meet`, `Windows Credential Manager`)
    4. Technical acronyms (`WASAPI`, `STT`, `RAG`, `ONNX`, `VRAM`, `WSS`, `BYOK`)
    5. Gemini-suggested terms **only if grounded in `raw_text`**
    6. Repeated capitalized technical terms (freq >= 2)
    """
    if not raw_text or not raw_text.strip():
        return []
    if max_terms is not None and max_terms <= 0:
        return []

    source_lower = raw_text.lower()
    source_norm = _norm_key(raw_text)
    scores: Counter[str] = Counter()
    display_form: dict[str, str] = {}

    def _add(raw_term: str, weight: int) -> None:
        cleaned = re.sub(r"\s+", " ", raw_term).strip(" ,.;:()[]{}\"'`#")
        if not _is_valid_hotword_candidate(cleaned):
            return
        if not _is_grounded_in_source(cleaned, source_lower, source_norm):
            return
        key = _norm_key(cleaned)
        if not key:
            return
        scores[key] += weight
        prev = display_form.get(key)
        # Prefer richer casing (e.g. `Fluencieer` over `fluencieer`, `WASAPI` over `Wasapi`)
        if prev is None or (sum(1 for c in cleaned if c.isupper()) > sum(1 for c in prev if c.isupper())):
            display_form[key] = cleaned

    # 1. Repo / product names
    for m in _GITHUB_REPO_RE.finditer(raw_text):
        _add(m.group(2), 10)

    # 2. Versioned/hyphenated product names, CamelCase & ticket/phase IDs
    for m in _VERSIONED_PRODUCT_RE.finditer(raw_text):
        cand = _trim_leading_stopwords(m.group(1).strip())
        if cand:
            _add(cand, 7)
    for m in _CAMEL_RE.finditer(raw_text):
        _add(m.group(1), 6)
    for m in _TICKET_RE.finditer(raw_text):
        _add(m.group(1), 5)
    for m in _PHASE_RE.finditer(raw_text):
        _add(m.group(1), 4)

    # 3. Proper noun phrases (2-3 capitalized words, preserving trailing -version)
    for m in _PROPER_PHRASE_RE.finditer(raw_text):
        phrase = _trim_leading_stopwords(m.group(1).strip())
        if phrase:
            _add(phrase, 5)

    # 4. Technical acronyms (standalone only — excludes hyphenated ticket prefixes)
    for m in _ACRONYM_RE.finditer(raw_text):
        acr = m.group(1)
        if acr not in _ACRONYM_STOPWORDS:
            _add(acr, 5)

    # 5. Grounded Gemini suggestions
    if gemini_terms:
        for gt in gemini_terms:
            if isinstance(gt, str):
                _add(gt, 4)

    # 6. Repeated capitalized domain terms (freq >= 2)
    cap_counts = Counter(m.group(1) for m in _CAP_WORD_RE.finditer(raw_text))
    for word, cnt in cap_counts.items():
        if cnt >= 2:
            _add(word, 2 + min(cnt, 4))

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], len(display_form[kv[0]])))
    if max_terms is not None:
        ranked = ranked[:max_terms]
    return [display_form[k] for k, _ in ranked]


@dataclass(slots=True)
class FactItem:
    """Single atomic, spoken-friendly fact inside a `GraphNode` with coverage tracking."""

    _text_buf: bytearray
    covered: bool = False

    @classmethod
    def create(cls, text: str, *, covered: bool = False) -> FactItem:
        return cls(_text_buf=bytearray(_clean_fact_text(text).encode("utf-8")), covered=covered)

    @property
    def text(self) -> str:
        return self._text_buf.decode("utf-8", errors="replace")

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "covered": self.covered}

    def zero_fill(self) -> None:
        _zero_buf(self._text_buf)
        self.covered = False


@dataclass(slots=True)
class GraphNode:
    """Entity/section node inside the in-memory `KnowledgeGraph`."""

    id: str
    node_type: str  # project | feature | issue | commit | metric | concept
    _title_buf: bytearray
    _summary_buf: bytearray
    facts: list[FactItem] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    source_ref: str = ""
    date: str = ""
    mention_count: int = 0

    @classmethod
    def create(
        cls,
        *,
        node_id: str,
        node_type: str,
        title: str,
        summary: str = "",
        facts: list[str] | None = None,
        terms: list[str] | None = None,
        source_ref: str = "",
        date_iso: str = "",
        mention_count: int = 0,
    ) -> GraphNode:
        ntype = node_type.strip().lower()
        if ntype not in VALID_NODE_TYPES:
            ntype = "concept"
        clean_facts: list[FactItem] = []
        seen_f: set[str] = set()
        for raw_f in facts or []:
            cf = _clean_fact_text(raw_f)
            fk = _norm_key(cf)
            if not cf or not fk or fk in seen_f:
                continue
            seen_f.add(fk)
            clean_facts.append(FactItem.create(cf))
        clean_terms: list[str] = []
        seen_t: set[str] = set()
        for raw_t in terms or []:
            ct = re.sub(r"\s+", " ", str(raw_t)).strip(" ,.;:()[]{}\"'`#")
            tk = _norm_key(ct)
            if not ct or not tk or tk in seen_t:
                continue
            seen_t.add(tk)
            clean_terms.append(ct)
        return cls(
            id=node_id.strip()[:64] or "node",
            node_type=ntype,
            _title_buf=bytearray(re.sub(r"\s+", " ", title).strip()[:160].encode("utf-8")),
            _summary_buf=bytearray(re.sub(r"\s+", " ", summary).strip()[:320].encode("utf-8")),
            facts=clean_facts[:8],
            terms=clean_terms,
            source_ref=source_ref.strip()[:64],
            date=date_iso.strip()[:10],
            mention_count=max(0, int(mention_count)),
        )

    @property
    def title(self) -> str:
        return self._title_buf.decode("utf-8", errors="replace")

    @property
    def summary(self) -> str:
        return self._summary_buf.decode("utf-8", errors="replace")

    def unsaid_facts(self) -> list[str]:
        return [f.text for f in self.facts if not f.covered]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "node_type": self.node_type,
            "title": self.title,
            "summary": self.summary,
            "facts": [f.to_dict() for f in self.facts],
            "terms": list(self.terms),
            "source_ref": self.source_ref,
            "date": self.date,
            "mention_count": self.mention_count,
        }

    def zero_fill(self) -> None:
        _zero_buf(self._title_buf)
        _zero_buf(self._summary_buf)
        for fact in self.facts:
            fact.zero_fill()
        self.facts.clear()
        self.terms.clear()
        self.source_ref = ""
        self.date = ""
        self.mention_count = 0


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """Directed relationship edge linking two `GraphNode` IDs."""

    src: str
    dst: str
    rel: str  # has_feature | fixes | implements | modified_by | related_to | blocks | part_of
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {"src": self.src, "dst": self.dst, "rel": self.rel, "weight": round(self.weight, 3)}


@dataclass(slots=True)
class KnowledgeGraph:
    """In-memory GraphRAG structure with FR-15 zero-fill teardown."""

    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    hotwords: list[str] = field(default_factory=list)
    builder: str = "local_fallback"

    def node_by_id(self, node_id: str) -> GraphNode | None:
        for n in self.nodes:
            if n.id == node_id:
                return n
        return None

    def neighbors(self, node_id: str) -> list[tuple[GraphEdge, GraphNode]]:
        """Return all 1-hop neighbors (both outgoing and incoming) connected to `node_id`."""
        node_map = {n.id: n for n in self.nodes}
        out: list[tuple[GraphEdge, GraphNode]] = []
        seen_ids: set[str] = set()
        for edge in self.edges:
            target_id = ""
            if edge.src == node_id:
                target_id = edge.dst
            elif edge.dst == node_id:
                target_id = edge.src
            if not target_id or target_id == node_id or target_id in seen_ids:
                continue
            target = node_map.get(target_id)
            if target is not None:
                seen_ids.add(target_id)
                out.append((edge, target))
        return out

    @property
    def all_terms(self) -> list[str]:
        """Unbounded view of all verified terms stored in this knowledge graph."""
        return list(self.hotwords)

    def _collect_term_pool(self) -> tuple[list[str], dict[str, int], set[str]]:
        """Collect deduplicated verified terms, per-node frequency, and project-node term keys."""
        pool: list[str] = []
        seen: set[str] = set()
        for raw in self.hotwords:
            k = _norm_key(raw)
            if k and k not in seen:
                seen.add(k)
                pool.append(raw)
        for node in self.nodes:
            for raw in node.terms:
                k = _norm_key(raw)
                if k and k not in seen:
                    seen.add(k)
                    pool.append(raw)

        node_freq: Counter[str] = Counter()
        project_keys: set[str] = set()
        for node in self.nodes:
            blob_low = f"{node.title} {node.summary} " + " ".join(f.text for f in node.facts)
            blob_low = blob_low.lower()
            blob_norm = _norm_key(blob_low)
            node_term_keys = {_norm_key(t) for t in node.terms}
            for term in pool:
                tk = _norm_key(term)
                if tk in node_term_keys or _is_grounded_in_source(term, blob_low, blob_norm):
                    node_freq[tk] += 1
                    if node.node_type == "project":
                        project_keys.add(tk)
        return pool, dict(node_freq), project_keys

    def select_stt_keyterms(self, max_terms: int = 25) -> list[str]:
        """Select top `max_terms` hardest-to-transcribe terms for Deepgram Nova-3 keyterm boosting.

        Filters out noisy 2-char tokens to avoid STT over-bias while prioritizing product names,
        CamelCase identifiers, hyphenated/versioned names, multi-word proper nouns, and 3+ char
        technical acronyms.
        """
        if max_terms <= 0:
            return []
        pool, node_freq, project_keys = self._collect_term_pool()
        scored: list[tuple[float, int, str]] = []
        for idx, term in enumerate(pool):
            cleaned = re.sub(r"\s+", " ", term).strip()
            if len(cleaned) < 3 or not _is_valid_hotword_candidate(cleaned):
                continue
            tk = _norm_key(cleaned)
            score = max(0.0, 3.0 - 0.05 * idx)
            if tk in project_keys:
                score += 6.0
            if _VERSIONED_PRODUCT_RE.fullmatch(cleaned) or _TICKET_RE.fullmatch(cleaned):
                score += 8.5
            elif _CAMEL_RE.fullmatch(cleaned):
                score += 8.0
            elif " " in cleaned:
                score += 7.0
            elif cleaned.isupper() and len(cleaned) >= 3:
                score += 6.5
            elif cleaned[0].isupper() and cleaned[1:].islower():
                score += 4.5
            else:
                score += 3.0
            freq = node_freq.get(tk, 0)
            if freq >= 2:
                score += min(4.0, 1.5 * freq)
            scored.append((score, idx, cleaned))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [t for _, _, t in scored[:max_terms]]

    def select_core_terms(self, max_terms: int = 15) -> list[str]:
        """Select compact project-wide core terms for the immutable Pinned Prefix.

        Keeps the Pinned Prefix lean (~150 KV-cache tokens saved) while issue/topic-specific
        identifiers ride along dynamically inside the active 1-hop Subgraph.
        """
        if max_terms <= 0:
            return []
        pool, node_freq, project_keys = self._collect_term_pool()
        scored: list[tuple[float, int, str]] = []
        for idx, term in enumerate(pool):
            cleaned = re.sub(r"\s+", " ", term).strip()
            if len(cleaned) < 3 or not _is_valid_hotword_candidate(cleaned):
                continue
            tk = _norm_key(cleaned)
            freq = node_freq.get(tk, 0)
            score = max(0.0, 3.0 - 0.05 * idx)
            if tk in project_keys:
                score += 12.0
            if freq >= 2:
                score += 4.0 * min(freq, 4)
            if _VERSIONED_PRODUCT_RE.fullmatch(cleaned) and not _TICKET_RE.fullmatch(cleaned):
                score += 5.0
            elif _CAMEL_RE.fullmatch(cleaned) or " " in cleaned:
                score += 4.5
            elif cleaned.isupper() and len(cleaned) >= 3:
                score += 3.5
            # De-prioritize single-node ticket/phase IDs for the global Pinned Prefix
            if (_TICKET_RE.fullmatch(cleaned) or _PHASE_RE.fullmatch(cleaned)) and freq <= 1:
                score -= 6.0
            scored.append((score, idx, cleaned))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [t for _, _, t in scored[:max_terms]]

    def resolve_hotwords_audit(
        self,
        *,
        stt_max: int = 25,
        pinned_max: int = 15,
        noisy_short_terms: frozenset[str] = frozenset(
            {"mb", "gb", "kb", "ms", "hz", "ui", "id", "ok", "pr"}
        ),
    ) -> dict[str, Any]:
        """Return 3-tier hotword resolution breakdown with scores and filtered-out reasons."""
        pool, node_freq, project_keys = self._collect_term_pool()
        scores: dict[str, float] = {}
        filtered_out: list[dict[str, str]] = []
        eligible: list[tuple[float, int, str]] = []
        for idx, term in enumerate(pool):
            cleaned = re.sub(r"\s+", " ", term).strip()
            if len(cleaned) < 3:
                filtered_out.append({"term": cleaned or term, "reason": "too_short_lt_3"})
                continue
            if cleaned.lower() in noisy_short_terms:
                filtered_out.append({"term": cleaned, "reason": "noisy_short_keyterm"})
                continue
            if not _is_valid_hotword_candidate(cleaned):
                filtered_out.append({"term": cleaned, "reason": "invalid_candidate"})
                continue
            tk = _norm_key(cleaned)
            score = max(0.0, 3.0 - 0.05 * idx)
            if tk in project_keys:
                score += 6.0
            if _VERSIONED_PRODUCT_RE.fullmatch(cleaned) or _TICKET_RE.fullmatch(cleaned):
                score += 8.5
            elif _CAMEL_RE.fullmatch(cleaned):
                score += 8.0
            elif " " in cleaned:
                score += 7.0
            elif cleaned.isupper() and len(cleaned) >= 3:
                score += 6.5
            elif cleaned[0].isupper() and cleaned[1:].islower():
                score += 4.5
            else:
                score += 3.0
            freq = node_freq.get(tk, 0)
            if freq >= 2:
                score += min(4.0, 1.5 * freq)
            scores[cleaned] = round(score, 2)
            eligible.append((score, idx, cleaned))

        eligible.sort(key=lambda item: (-item[0], item[1]))
        deepgram_keyterms = [t for _, _, t in eligible[: max(0, stt_max)]]
        for _, _, overflow_term in eligible[max(0, stt_max) :]:
            filtered_out.append({"term": overflow_term, "reason": f"over_deepgram_cap_{stt_max}"})

        return {
            "all_terms": list(self.hotwords),
            "deepgram_keyterms": deepgram_keyterms,
            "pinned_terms": self.select_core_terms(pinned_max),
            "filtered_out": filtered_out,
            "scores": scores,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "builder": self.builder,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "hotwords": list(self.hotwords),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    def wipe(self) -> float:
        """Zero-fill all mutable buffers and clear graph structures (`FR-15`)."""
        t0 = time.perf_counter()
        for node in self.nodes:
            node.zero_fill()
        self.nodes.clear()
        self.edges.clear()
        self.hotwords.clear()
        self.builder = ""
        return round((time.perf_counter() - t0) * 1000.0, 3)


def _infer_node_type_and_ref(heading: str) -> tuple[str, str]:
    h_low = heading.lower()
    if "project overview" in h_low or "readme" in h_low:
        return "project", "README"
    if h_low.startswith("commits"):
        m_date = _ISO_DATE_RE.search(heading)
        return "commit", f"Commits · {m_date.group(1)}" if m_date else "Commits"
    m_issue = _ISSUE_REF_RE.search(heading)
    if m_issue:
        num = m_issue.group(1)
        m_phase = _PHASE_RE.search(heading)
        ref = f"#{num} {m_phase.group(1).title()}" if m_phase else f"#{num}"
        return "issue", ref
    if "feature" in h_low:
        return "feature", heading[:36]
    if "metric" in h_low or "perf" in h_low or "latency" in h_low:
        return "metric", heading[:36]
    return "concept", heading[:36]


def build_knowledge_graph_fallback(
    raw_text: str,
    *,
    max_hotwords: int | None = None,
    today: date | None = None,
) -> KnowledgeGraph:
    """Deterministic zero-network Markdown/GitHub parser producing a valid `KnowledgeGraph`."""
    _ = today  # Reserved for future relative date normalization
    if not raw_text or not raw_text.strip():
        return KnowledgeGraph(builder="local_fallback")

    non_empty = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    # In a GitHub Issues list (`### #6 [open] ...`), nested `## Overview` / `## Sub-issues`
    # inside an issue body must stay attached to that issue rather than splitting into
    # detached `concept` nodes.
    is_issue_list = any(_ISSUE_LIST_TRIGGER_RE.match(ln) for ln in non_empty)

    sections: list[tuple[str, list[str]]] = []
    cur_heading = "" if is_issue_list else "Overview"
    cur_lines: list[str] = []

    for ln in non_empty:
        m_h = _HEADING_RE.match(ln)
        if is_issue_list:
            is_section_heading = bool(_ISSUE_HEADING_RE.match(ln))
        else:
            is_section_heading = m_h is not None

        if is_section_heading and m_h is not None:
            if cur_lines:
                sections.append((cur_heading or "Overview", cur_lines))
                cur_lines = []
            cur_heading = m_h.group(2).strip()
            continue

        if is_issue_list and (not cur_heading or _BANNER_LINE_RE.match(ln)):
            # Skip top-level banner lines like "GitHub Repo Overview / Issues (...)"
            continue
        if ln.lower().startswith("metadata:"):
            continue
        if m_h is not None:
            # Nested heading inside an issue body: keep meaningful text attached, drop generic labels
            sub_h = m_h.group(2).strip(" :")
            if sub_h.lower() not in _NESTED_BOILERPLATE_HEADINGS and len(sub_h) >= 12:
                cur_lines.append(sub_h)
            continue
        cur_lines.append(ln)
    if cur_lines:
        sections.append((cur_heading or "Overview", cur_lines))

    nodes: list[GraphNode] = []
    node_tokens: dict[str, set[str]] = {}
    issue_num_to_id: dict[str, str] = {}
    project_node_id = ""

    for idx, (heading, lines) in enumerate(sections, start=1):
        ntype, src_ref = _infer_node_type_and_ref(heading)
        m_date = _ISO_DATE_RE.search(heading) or _ISO_DATE_RE.search(" ".join(lines[:2]))
        date_iso = m_date.group(1) if m_date else ""
        facts: list[str] = []
        for ln in lines:
            for piece in _SENT_SPLIT_RE.split(ln):
                cf = _clean_fact_text(piece)
                if len(cf) >= 12:
                    facts.append(cf)
                if len(facts) >= 6:
                    break
            if len(facts) >= 6:
                break
        summary = facts[0] if facts else _clean_fact_text(heading)
        node_id = f"{ntype}_{idx}"
        section_blob = f"{heading}\n" + "\n".join(lines)
        node_terms = extract_verified_hotwords(section_blob, max_terms=None)
        node = GraphNode.create(
            node_id=node_id,
            node_type=ntype,
            title=re.sub(r"\s*\|.*$", "", heading).strip(),
            summary=summary,
            facts=facts,
            terms=node_terms,
            source_ref=src_ref,
            date_iso=date_iso,
        )
        nodes.append(node)
        node_tokens[node_id] = _content_tokens(f"{heading} {' '.join(lines)}")
        if ntype == "project" and not project_node_id:
            project_node_id = node_id
        m_issue = _ISSUE_REF_RE.search(heading)
        if m_issue:
            issue_num_to_id[m_issue.group(1)] = node_id

    if not project_node_id and nodes:
        project_node_id = nodes[0].id

    edges: list[GraphEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def _add_edge(src: str, dst: str, rel: str, weight: float) -> None:
        if not src or not dst or src == dst:
            return
        key = (src, dst, rel)
        if key in seen_edges:
            return
        seen_edges.add(key)
        edges.append(GraphEdge(src=src, dst=dst, rel=rel, weight=weight))

    for i, node in enumerate(nodes):
        # Connect top-level features/issues/commits back to project hub
        if project_node_id and node.id != project_node_id:
            if node.node_type == "feature":
                _add_edge(project_node_id, node.id, "has_feature", 0.9)
            elif node.node_type == "issue":
                _add_edge(project_node_id, node.id, "part_of", 0.7)
            elif node.node_type == "commit":
                _add_edge(project_node_id, node.id, "modified_by", 0.45)

        # Explicit `#N` cross-references inside facts/title
        blob = f"{node.title} " + " ".join(f.text for f in node.facts)
        for m_ref in _ISSUE_REF_RE.finditer(blob):
            target = issue_num_to_id.get(m_ref.group(1))
            if target and target != node.id:
                rel = "fixes" if "fix" in node.title.lower() else "related_to"
                _add_edge(node.id, target, rel, 0.85)

        # Shared content-keyword edges (only when overlap is meaningful)
        toks_a = node_tokens.get(node.id, set())
        for j in range(i + 1, len(nodes)):
            other = nodes[j]
            toks_b = node_tokens.get(other.id, set())
            overlap = toks_a & toks_b
            if len(overlap) >= 2:
                rel = "modified_by" if "commit" in {node.node_type, other.node_type} else "related_to"
                weight = min(0.95, 0.35 + 0.12 * len(overlap))
                _add_edge(node.id, other.id, rel, weight)

    hotwords = extract_verified_hotwords(raw_text, max_terms=max_hotwords)
    return KnowledgeGraph(nodes=nodes, edges=edges, hotwords=hotwords, builder="local_fallback")


def _classify_hotword_rejection(term: str, source_lower: str, source_norm: str) -> str | None:
    """Return rejection reason if `term` cannot be accepted as a grounded hotword, else None."""
    cleaned = re.sub(r"\s+", " ", term).strip(" ,.;:()[]{}\"'`#")
    if not cleaned or len(cleaned) < 2 or len(cleaned) > 42:
        return "noisy_short"
    words = cleaned.split()
    if len(words) > 3:
        return "noisy_short"
    low = cleaned.lower()
    if low in _HOTWORD_STOPWORDS or all(w.lower() in _HOTWORD_STOPWORDS for w in words):
        return "stopword"
    if len(words) == 1 and cleaned.isupper() and cleaned in _ACRONYM_STOPWORDS:
        return "stopword"
    if len(words) == 1 and cleaned.islower() and len(cleaned) < 4:
        return "noisy_short"
    if not re.search(r"[A-Za-z]", cleaned):
        return "noisy_short"
    if not _is_grounded_in_source(cleaned, source_lower, source_norm):
        return "ungrounded_hallucination"
    return None


def parse_gemini_graph_json_with_report(
    raw_json: str,
    source_text: str,
    *,
    max_hotwords: int | None = None,
) -> tuple[KnowledgeGraph | None, dict[str, Any]]:
    """Validate Gemini's JSON payload and return `(KnowledgeGraph | None, sanitization_report)`."""
    report: dict[str, Any] = {
        "gemini_raw_parsed": None,
        "nodes_raw_count": 0,
        "nodes_kept_count": 0,
        "nodes_dropped": [],
        "node_ids_renamed": [],
        "facts_truncated": [],
        "facts_cleaned_diffs": [],
        "edges_raw_count": 0,
        "edges_kept_count": 0,
        "edges_dropped": [],
        "edge_rels_coerced": [],
        "edge_weights_clamped": [],
        "hotwords_audit": {
            "gemini_suggested": [],
            "gemini_accepted": [],
            "gemini_rejected": [],
            "regex_added": [],
        },
        "fallback_reason": None,
    }

    cleaned = raw_json.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        payload = json.loads(cleaned)
    except Exception:
        report["fallback_reason"] = "invalid_json"
        return None, report
    if not isinstance(payload, dict):
        report["fallback_reason"] = "non_object_json"
        return None, report

    report["gemini_raw_parsed"] = payload
    raw_nodes = payload.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        report["fallback_reason"] = "empty_nodes"
        return None, report

    report["nodes_raw_count"] = len(raw_nodes)
    gemini_hw = payload.get("hotwords")
    hw_candidates = [str(x) for x in gemini_hw if isinstance(x, str)] if isinstance(gemini_hw, list) else []
    source_lower = source_text.lower()
    source_norm = _norm_key(source_text)

    nodes: list[GraphNode] = []
    valid_ids: set[str] = set()
    extra_node_terms: list[str] = []

    for idx, item in enumerate(raw_nodes, start=1):
        if idx > 24:
            title_preview = str(item.get("title") or "").strip() if isinstance(item, dict) else ""
            id_preview = str(item.get("id") or f"n{idx}").strip() if isinstance(item, dict) else f"n{idx}"
            report["nodes_dropped"].append(
                {"index": idx - 1, "id": id_preview, "title": title_preview, "reason": "over_cap_24"}
            )
            continue
        if not isinstance(item, dict):
            report["nodes_dropped"].append(
                {"index": idx - 1, "id": "", "title": "", "reason": "not_dict"}
            )
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            report["nodes_dropped"].append(
                {
                    "index": idx - 1,
                    "id": str(item.get("id") or ""),
                    "title": "",
                    "reason": "empty_title",
                }
            )
            continue
        raw_id = str(item.get("id") or "").strip()
        node_id = (raw_id or f"n{idx}")[:64]
        if not raw_id:
            report["node_ids_renamed"].append(
                {"old_id": "", "new_id": node_id, "reason": "missing_id"}
            )
        elif node_id in valid_ids:
            renamed_id = f"{node_id}_{idx}"
            report["node_ids_renamed"].append(
                {"old_id": node_id, "new_id": renamed_id, "reason": "duplicate_id"}
            )
            node_id = renamed_id

        raw_facts = item.get("facts")
        facts_list = (
            [str(f) for f in raw_facts if isinstance(f, (str, int, float))]
            if isinstance(raw_facts, list)
            else []
        )
        # Audit fact cleaning & 8-fact truncation before GraphNode.create
        unique_cleaned_facts: list[str] = []
        seen_fact_keys: set[str] = set()
        for rf in facts_list:
            cf = _clean_fact_text(rf)
            fk = _norm_key(cf)
            if not cf or not fk:
                report["facts_cleaned_diffs"].append(
                    {
                        "node_id": node_id,
                        "before": rf,
                        "after": "",
                        "raw": rf,
                        "cleaned": "",
                        "reason": "empty_after_clean",
                    }
                )
                continue
            if fk in seen_fact_keys:
                report["facts_cleaned_diffs"].append(
                    {
                        "node_id": node_id,
                        "before": rf,
                        "after": cf,
                        "raw": rf,
                        "cleaned": cf,
                        "reason": "duplicate_fact",
                    }
                )
                continue
            seen_fact_keys.add(fk)
            if cf != rf.strip():
                report["facts_cleaned_diffs"].append(
                    {
                        "node_id": node_id,
                        "before": rf,
                        "after": cf,
                        "raw": rf,
                        "cleaned": cf,
                        "reason": "normalized",
                    }
                )
            unique_cleaned_facts.append(cf)
        if len(unique_cleaned_facts) > 8:
            report["facts_truncated"].append(
                {
                    "node_id": node_id,
                    "before": len(unique_cleaned_facts),
                    "after": 8,
                    "raw_count": len(unique_cleaned_facts),
                    "kept_count": 8,
                }
            )

        summary_str = str(item.get("summary") or "")
        raw_node_terms = item.get("terms")
        node_term_hints = (
            [str(t) for t in raw_node_terms if isinstance(t, str)]
            if isinstance(raw_node_terms, list)
            else []
        )
        extra_node_terms.extend(node_term_hints)
        node_blob = f"{title}\n{summary_str}\n" + "\n".join(facts_list)
        raw_extracted = extract_verified_hotwords(
            node_blob,
            gemini_terms=node_term_hints + hw_candidates,
            max_terms=None,
        )
        grounded_node_terms = [
            t for t in raw_extracted if _is_grounded_in_source(t, source_lower, source_norm)
        ]
        node = GraphNode.create(
            node_id=node_id,
            node_type=str(item.get("type") or item.get("node_type") or "concept"),
            title=title,
            summary=summary_str,
            facts=facts_list,
            terms=grounded_node_terms,
            source_ref=str(item.get("source_ref") or ""),
            date_iso=str(item.get("date") or ""),
        )
        valid_ids.add(node.id)
        nodes.append(node)

    report["nodes_kept_count"] = len(nodes)
    if not nodes:
        report["fallback_reason"] = "zero_usable_nodes"
        return None, report

    edges: list[GraphEdge] = []
    seen_e: set[tuple[str, str, str]] = set()
    raw_edges = payload.get("edges")
    if isinstance(raw_edges, list):
        report["edges_raw_count"] = len(raw_edges)
        for e_idx, item in enumerate(raw_edges):
            if e_idx >= 64:
                report["edges_dropped"].append(
                    {
                        "src": str(item.get("src") or "") if isinstance(item, dict) else "",
                        "dst": str(item.get("dst") or "") if isinstance(item, dict) else "",
                        "rel": str(item.get("rel") or "") if isinstance(item, dict) else "",
                        "reason": "over_cap_64",
                    }
                )
                continue
            if not isinstance(item, dict):
                report["edges_dropped"].append(
                    {"src": "", "dst": "", "rel": "", "reason": "not_dict"}
                )
                continue
            src = str(item.get("src") or "").strip()
            dst = str(item.get("dst") or "").strip()
            raw_rel = str(item.get("rel") or "related_to").strip().lower()
            if src == dst:
                report["edges_dropped"].append(
                    {"src": src, "dst": dst, "rel": raw_rel, "reason": "self_loop"}
                )
                continue
            if src not in valid_ids or dst not in valid_ids:
                report["edges_dropped"].append(
                    {"src": src, "dst": dst, "rel": raw_rel, "reason": "dangling_src_or_dst"}
                )
                continue
            rel = raw_rel
            if rel not in VALID_EDGE_RELS:
                rel = "related_to"
                report["edge_rels_coerced"].append(
                    {
                        "src": src,
                        "dst": dst,
                        "raw_rel": raw_rel,
                        "new_rel": rel,
                        "coerced_rel": rel,
                    }
                )
            raw_w = item.get("weight", 0.7)
            try:
                parsed_w = float(raw_w)
                weight = max(0.1, min(1.0, parsed_w))
                if abs(weight - parsed_w) > 1e-9:
                    report["edge_weights_clamped"].append(
                        {"src": src, "dst": dst, "raw_weight": raw_w, "clamped_weight": weight}
                    )
            except (TypeError, ValueError):
                weight = 0.7
                report["edge_weights_clamped"].append(
                    {"src": src, "dst": dst, "raw_weight": raw_w, "clamped_weight": weight}
                )
            key = (src, dst, rel)
            if key in seen_e:
                report["edges_dropped"].append(
                    {"src": src, "dst": dst, "rel": rel, "reason": "duplicate"}
                )
                continue
            seen_e.add(key)
            edges.append(GraphEdge(src=src, dst=dst, rel=rel, weight=weight))

    report["edges_kept_count"] = len(edges)

    # Audit Gemini hotwords vs grounded regex extraction
    gemini_suggested: list[str] = []
    seen_sugg: set[str] = set()
    for term in hw_candidates + extra_node_terms:
        cleaned_t = re.sub(r"\s+", " ", term).strip()
        low_t = cleaned_t.lower()
        if cleaned_t and low_t not in seen_sugg:
            seen_sugg.add(low_t)
            gemini_suggested.append(cleaned_t)

    gemini_accepted: list[str] = []
    gemini_accepted_keys: set[str] = set()
    gemini_rejected: list[dict[str, str]] = []
    for term in gemini_suggested:
        rej_reason = _classify_hotword_rejection(term, source_lower, source_norm)
        if rej_reason is not None:
            gemini_rejected.append({"term": term, "reason": rej_reason})
        else:
            gemini_accepted.append(term)
            tk = _norm_key(term)
            if tk:
                gemini_accepted_keys.add(tk)

    all_gemini_terms = (hw_candidates + extra_node_terms) or None
    hotwords = extract_verified_hotwords(
        source_text,
        gemini_terms=all_gemini_terms,
        max_terms=max_hotwords,
    )
    regex_added = [hw for hw in hotwords if _norm_key(hw) not in gemini_accepted_keys]
    report["hotwords_audit"] = {
        "gemini_suggested": gemini_suggested,
        "gemini_accepted": gemini_accepted,
        "gemini_rejected": gemini_rejected,
        "regex_added": regex_added,
    }
    return KnowledgeGraph(nodes=nodes, edges=edges, hotwords=hotwords, builder="gemini"), report


def parse_gemini_graph_json(
    raw_json: str,
    source_text: str,
    *,
    max_hotwords: int | None = None,
) -> KnowledgeGraph | None:
    """Validate and construct a `KnowledgeGraph` from Gemini's JSON payload.

    Returns `None` if JSON is malformed or contains zero usable nodes.
    """
    graph, _report = parse_gemini_graph_json_with_report(
        raw_json, source_text, max_hotwords=max_hotwords
    )
    return graph


_GRAPH_PROMPT_TEMPLATE = """You are building a concise Knowledge Graph for a live English technical meeting teleprompter.
Extract nodes, directed relationship edges, and STT hotwords strictly from the document below.
Return ONLY valid JSON matching this exact schema:
{{
  "nodes": [
    {{
      "id": "short_snake_id",
      "type": "project|feature|issue|commit|metric|concept",
      "title": "Short title",
      "summary": "1 natural spoken English sentence (<= 20 words)",
      "facts": ["Atomic spoken English fact 1", "Atomic spoken English fact 2"],
      "source_ref": "README | #4 Phase 6 | Commits · 2d ago | section name",
      "date": "YYYY-MM-DD or empty string"
    }}
  ],
  "edges": [
    {{"src": "node_id", "dst": "node_id", "rel": "has_feature|fixes|implements|modified_by|related_to|blocks|part_of", "weight": 0.8}}
  ],
  "hotwords": ["ExactProperNounOrAcronymFromDocument"]
}}
Rules:
- Keep 4 to 14 high-value nodes; merge trivial commits cleanly.
- Every fact must be natural spoken English (no raw commit tags like feat(x):, no markdown, no underscores).
- Every hotword MUST appear verbatim in the document (product names, repo names, acronyms, tech terms only — no generic verbs/nouns).
- Never invent facts, dates, or names.

DOCUMENT:
{document}
"""


class KnowledgeGraphBuilder:
    """Async Step 1 builder: Gemini API (BYOK) primary with deterministic local fallback."""

    def __init__(
        self,
        *,
        model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        api_key_provider: Callable[[], str | None] = resolve_gemini_api_key,
        timeout_s: float = DEFAULT_GRAPH_TIMEOUT_S,
        max_hotwords: int | None = None,
        event_bus: Any | None = None,
        emit_graph_event: bool = True,
    ) -> None:
        self._model = model or os.environ.get("FLUENCIEER_GRAPH_MODEL", DEFAULT_TRANSLATOR_MODEL)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=4.0),
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=1),
        )
        self._api_key_provider = api_key_provider
        self._max_hotwords = max_hotwords
        self._event_bus = event_bus
        self._emit_graph_event = emit_graph_event
        self.last_sanitization_report: dict[str, Any] | None = None
        self.last_gemini_call: dict[str, Any] | None = None
        self.last_build_ms: float = 0.0
        self.last_fallback_reason: str | None = None

    async def build(
        self,
        raw_text: str,
        *,
        use_gemini: bool = True,
        emit_graph_event: bool | None = None,
    ) -> KnowledgeGraph:
        """Build a `KnowledgeGraph` from pre-meeting notes / GitHub context."""
        should_emit = self._emit_graph_event if emit_graph_event is None else emit_graph_event
        t0 = time.perf_counter()
        self.last_sanitization_report = None
        self.last_gemini_call = None
        self.last_fallback_reason = None

        if not raw_text or not raw_text.strip():
            self.last_build_ms = 0.0
            self.last_fallback_reason = "empty_document"
            return KnowledgeGraph(builder="local_fallback")

        api_key = self._api_key_provider() if use_gemini else None
        fallback_reason: str | None = None
        report: dict[str, Any] | None = None

        if api_key:
            doc_slice = raw_text[:MAX_DOC_CHARS_FOR_GEMINI]
            prompt_text = _GRAPH_PROMPT_TEMPLATE.format(document=doc_slice)
            call_id = f"graph-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
            call_url = f"{GEMINI_REST_BASE}/{self._model}:generateContent"
            t_call = time.perf_counter()
            custom_call = (
                "_call_gemini" in self.__dict__
                or type(self)._call_gemini is not KnowledgeGraphBuilder._call_gemini
            )
            try:
                if custom_call:
                    raw_json = await self._call_gemini(doc_slice, api_key)
                    call_meta: dict[str, Any] = {
                        "call_id": call_id,
                        "purpose": "graph_build",
                        "model": self._model,
                        "url": call_url,
                        "latency_ms": round((time.perf_counter() - t_call) * 1000.0, 2),
                        "http_status": 200,
                        "finish_reason": "STOP",
                        "usage_metadata": {},
                        "rate_limited_backoff_s": 0.0,
                        "error": None,
                        "request_prompt": prompt_text,
                        "raw_response_text": raw_json,
                    }
                else:
                    raw_json, call_meta = await self._call_gemini_detailed(
                        doc_slice, api_key, call_id=call_id, prompt_text=prompt_text
                    )
                self.last_gemini_call = call_meta
                if self._event_bus is not None:
                    self._event_bus.emit("gemini.call", call_meta)

                graph, report = parse_gemini_graph_json_with_report(
                    raw_json, raw_text, max_hotwords=self._max_hotwords
                )
                if graph is not None:
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    self.last_build_ms = elapsed_ms
                    self.last_sanitization_report = report
                    self.last_fallback_reason = None
                    log_event(
                        "GRAPH/BUILD",
                        "built via gemini",
                        nodes=len(graph.nodes),
                        edges=len(graph.edges),
                        hotwords=len(graph.hotwords),
                        elapsed_ms=elapsed_ms,
                    )
                    if self._event_bus is not None and should_emit:
                        self._event_bus.emit(
                            "graph.built",
                            {
                                "builder": graph.builder,
                                "fallback_reason": None,
                                "build_ms": elapsed_ms,
                                "embed_ms": 0.0,
                                "embed_backend": "bm25_only",
                                "graph": graph.to_dict(),
                                "sanitization_report": report,
                            },
                        )
                    return graph
                fallback_reason = str((report or {}).get("fallback_reason") or "invalid_json")
                log_event("GRAPH/BUILD", "gemini returned invalid graph JSON -> fallback")
            except Exception as exc:
                err_name = type(exc).__name__
                http_status = (
                    exc.response.status_code
                    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None
                    else None
                )
                fallback_reason = (
                    f"http_error:{http_status}" if http_status is not None else f"exception:{err_name}"
                )
                if self.last_gemini_call is None:
                    call_meta = {
                        "call_id": call_id,
                        "purpose": "graph_build",
                        "model": self._model,
                        "url": call_url,
                        "latency_ms": round((time.perf_counter() - t_call) * 1000.0, 2),
                        "http_status": http_status,
                        "finish_reason": None,
                        "usage_metadata": {},
                        "rate_limited_backoff_s": 0.0,
                        "error": f"{err_name}: {str(exc)[:180]}",
                        "request_prompt": prompt_text,
                        "raw_response_text": "",
                    }
                    self.last_gemini_call = call_meta
                    if self._event_bus is not None:
                        self._event_bus.emit("gemini.call", call_meta)
                log_event("GRAPH/BUILD", "gemini graph build failed -> fallback", err=err_name)
        else:
            fallback_reason = "use_gemini_disabled" if not use_gemini else "no_api_key"

        graph = build_knowledge_graph_fallback(raw_text, max_hotwords=self._max_hotwords)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if report is None:
            report = {
                "gemini_raw_parsed": None,
                "nodes_raw_count": len(graph.nodes),
                "nodes_kept_count": len(graph.nodes),
                "nodes_dropped": [],
                "node_ids_renamed": [],
                "facts_truncated": [],
                "facts_cleaned_diffs": [],
                "edges_raw_count": len(graph.edges),
                "edges_kept_count": len(graph.edges),
                "edges_dropped": [],
                "edge_rels_coerced": [],
                "edge_weights_clamped": [],
                "hotwords_audit": {
                    "gemini_suggested": [],
                    "gemini_accepted": [],
                    "gemini_rejected": [],
                    "regex_added": list(graph.hotwords),
                },
                "fallback_reason": fallback_reason,
            }
        else:
            report["fallback_reason"] = fallback_reason
        self.last_sanitization_report = report
        self.last_build_ms = elapsed_ms
        self.last_fallback_reason = fallback_reason
        log_event(
            "GRAPH/BUILD",
            "built via local_fallback",
            nodes=len(graph.nodes),
            edges=len(graph.edges),
            hotwords=len(graph.hotwords),
            elapsed_ms=elapsed_ms,
        )
        if self._event_bus is not None and should_emit:
            self._event_bus.emit(
                "graph.built",
                {
                    "builder": graph.builder,
                    "fallback_reason": fallback_reason,
                    "build_ms": elapsed_ms,
                    "embed_ms": 0.0,
                    "embed_backend": "bm25_only",
                    "graph": graph.to_dict(),
                    "sanitization_report": report,
                },
            )
        return graph

    async def _call_gemini_detailed(
        self,
        document: str,
        api_key: str,
        *,
        call_id: str,
        prompt_text: str,
    ) -> tuple[str, dict[str, Any]]:
        url = f"{GEMINI_REST_BASE}/{self._model}:generateContent"
        body = {
            "contents": [{"parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        t0 = time.perf_counter()
        resp = await self._client.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=body,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 200:
            call_meta = {
                "call_id": call_id,
                "purpose": "graph_build",
                "model": self._model,
                "url": url,
                "latency_ms": latency_ms,
                "http_status": resp.status_code,
                "finish_reason": None,
                "usage_metadata": {},
                "rate_limited_backoff_s": 0.0,
                "error": f"HTTP {resp.status_code}",
                "request_prompt": prompt_text,
                "raw_response_text": resp.text[:2000] if getattr(resp, "text", None) else "",
            }
            self.last_gemini_call = call_meta
            if self._event_bus is not None:
                self._event_bus.emit("gemini.call", call_meta)
            resp.raise_for_status()

        data = resp.json()
        candidates = data.get("candidates") or []
        usage_metadata = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        finish_reason = (
            candidates[0].get("finishReason")
            if candidates and isinstance(candidates[0], dict)
            else None
        )
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        raw_text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict)).strip()
        call_meta = {
            "call_id": call_id,
            "purpose": "graph_build",
            "model": self._model,
            "url": url,
            "latency_ms": latency_ms,
            "http_status": resp.status_code,
            "finish_reason": finish_reason,
            "usage_metadata": usage_metadata,
            "rate_limited_backoff_s": 0.0,
            "error": None,
            "request_prompt": prompt_text,
            "raw_response_text": raw_text,
        }
        return raw_text, call_meta

    async def _call_gemini(self, document: str, api_key: str) -> str:
        prompt_text = _GRAPH_PROMPT_TEMPLATE.format(document=document)
        raw_text, _meta = await self._call_gemini_detailed(
            document,
            api_key,
            call_id=f"graph-{int(time.time() * 1000)}",
            prompt_text=prompt_text,
        )
        return raw_text

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
