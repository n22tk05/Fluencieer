"""Step 1 Pre-meeting & Phase-2 Live Knowledge Graph Builder + Grounded Hotword Extractor (`FR-15`).

Builds an in-memory cross-industry `KnowledgeGraph`:
- 6 universal node archetypes: `subject | problem | mechanism | evidence | boundary | action`
  (with seamless back-compat mapping from legacy IT types `project|feature|issue|commit|metric|concept`).
- 7 conversational/negotiation edges:
  `solves | uses | proves | justified_by | trade_off | alternative_to | next_step`
  (with seamless back-compat mapping from legacy IT edges).
- Phase-2 Live Graph metadata: `origin` (`doc | partner_live | user_commitment`), `change`
  (`None | override | gap | final`), `ordered` flag on `action` steps, and `doc <-> live`
  comparison buffers (`_doc_value_buf`, `_live_value_buf`) zero-filled on `FR-15` teardown.
- Primary engine: Gemini REST API (`response_mime_type="application/json"`) using BYOK `GEMINI_API_KEY`.
- Fallback engine: deterministic cross-industry Markdown/GitHub structural parser (`local_fallback`).
- Grounded hotwords: extracts proper nouns, product/repo names, acronyms, and domain terms
  and verifies every Gemini-suggested term actually appears in the source document.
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

from app.core.runtime_log import log_event
from app.llm.translator_gemini import DEFAULT_TRANSLATOR_MODEL, GEMINI_REST_BASE
from app.stt.gemini_stt import resolve_gemini_api_key

VALID_NODE_TYPES = frozenset({"subject", "problem", "mechanism", "evidence", "boundary", "action"})
LEGACY_NODE_TYPE_MAP: dict[str, str] = {
    "project": "subject",
    "feature": "mechanism",
    "issue": "problem",
    "commit": "action",
    "metric": "evidence",
    "concept": "mechanism",
}

VALID_EDGE_RELS = frozenset(
    {"solves", "uses", "proves", "justified_by", "trade_off", "alternative_to", "next_step"}
)
LEGACY_EDGE_REL_MAP: dict[str, str] = {
    "has_feature": "uses",
    "implements": "uses",
    "part_of": "uses",
    "fixes": "solves",
    "blocks": "trade_off",
    "modified_by": "next_step",
    "related_to": "alternative_to",
}

VALID_ORIGINS = frozenset({"doc", "partner_live", "user_commitment"})
VALID_CHANGE_TAGS = frozenset({"override", "gap", "final"})
VALID_FACT_TYPES: tuple[str, ...] = (
    "definition",
    "capability",
    "metric",
    "constraint",
    "step",
    "trade_off",
)
VALID_FACT_LINK_RELS: tuple[str, ...] = (
    "elaborates",
    "contrasts_with",
    "proves",
    "leads_to",
)
_VALID_FACT_TYPE_SET = frozenset(VALID_FACT_TYPES)
_VALID_FACT_LINK_REL_SET = frozenset(VALID_FACT_LINK_RELS)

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
_SLIDE_LABEL_PREFIX_RE = re.compile(
    r"^(?:new\s+feature|update|key\s+point|summary|note|overview|highlight|benefit|detail|feature|metric)\s*:\s*",
    re.IGNORECASE,
)
_STANDALONE_DATE_FACT_RE = re.compile(
    r"^(?:commits?\s*[·:\-]?\s*|updated\s*(?:on\s*)?|date\s*:\s*)?\d{4}-\d{2}-\d{2}(?:\s*[·:\-]?\s*\d+\s*commits?)?\.?$",
    re.IGNORECASE,
)
_ORDERED_STEP_RE = re.compile(r"^(?:step\s*\d+|bước\s*\d+|\d+[.)])\s*[:\-]?\s*", re.IGNORECASE)
_MARKDOWN_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s+")
_NUMBERED_SECTION_TITLE_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*|[IVX]+)[.)]\s+(.+)$",
    re.IGNORECASE,
)
_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[ăâđêôơưĂÂĐÊÔƠƯ"
    r"áàảãạấầẩẫậắằẳẵặ"
    r"éèẻẽẹếềểễệ"
    r"íìỉĩị"
    r"óòỏõọốồổỗộớờởỡợ"
    r"úùủũụứừửữự"
    r"ýỳỷỹỵ"
    r"ÁÀẢÃẠẤẦẨẪẬẮẰẲẴẶ"
    r"ÉÈẺẼẸẾỀỂỄỆ"
    r"ÍÌỈĨỊ"
    r"ÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢ"
    r"ÚÙỦŨỤỨỪỬỮỰ"
    r"ÝỲỶỸỴ]"
)
_ISSUE_BANNER_RE = re.compile(r"^GitHub (?:Issues|Pull Requests)\b", re.IGNORECASE)
_ISSUE_ITEM_HEADING_RE = re.compile(r"^#{1,6}\s+#\d+\b", re.IGNORECASE)
_EXPLICIT_HEADING_TYPE_RE = re.compile(
    r"\(\s*(subject|problem|mechanism|evidence|boundary|action)\s*\)",
    re.IGNORECASE,
)
_ARCH_N_TIER_RE = re.compile(r"\b\d+[\s\-]+tier\b", re.IGNORECASE)
_MD_UNDERSCORE_EMPHASIS_RE = re.compile(r"(?<!\w)(_{1,2})(?!\s)(.+?)(?<!\s)\1(?!\w)")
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


def normalize_node_type(raw: str) -> str:
    """Normalize a node type into one of the 6 universal archetypes (mapping legacy IT types)."""
    cleaned = (raw or "").strip().lower()
    if cleaned in VALID_NODE_TYPES:
        return cleaned
    if cleaned in LEGACY_NODE_TYPE_MAP:
        return LEGACY_NODE_TYPE_MAP[cleaned]
    return "subject"


def normalize_edge_rel(raw: str) -> tuple[str, bool]:
    """Normalize an edge relation into one of the 7 negotiation edges.

    Returns `(canonical_rel, was_coerced)` where legacy IT rels map cleanly (`was_coerced=False`)
    and unknown arbitrary strings coerce to `"uses"` (`was_coerced=True`).
    """
    cleaned = (raw or "").strip().lower()
    if cleaned in VALID_EDGE_RELS:
        return cleaned, False
    if cleaned in LEGACY_EDGE_REL_MAP:
        return LEGACY_EDGE_REL_MAP[cleaned], False
    return "uses", True


def normalize_origin(raw: str | None) -> str:
    cleaned = (raw or "doc").strip().lower()
    return cleaned if cleaned in VALID_ORIGINS else "doc"


def normalize_change_tag(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    if cleaned in VALID_CHANGE_TAGS:
        return cleaned
    return None


def normalize_fact_type(raw: str | None, *, default: str = "capability") -> str:
    """Normalize a `FactItem` subtype into `VALID_FACT_TYPES`."""
    cleaned = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in _VALID_FACT_TYPE_SET:
        return cleaned
    aliases = {
        "tradeoff": "trade_off",
        "comparison": "trade_off",
        "limit": "constraint",
        "boundary": "constraint",
        "pricing": "constraint",
        "number": "metric",
        "stat": "metric",
        "roi": "metric",
        "evidence": "metric",
        "action": "step",
        "procedure": "step",
        "overview": "definition",
        "summary": "definition",
        "feature": "capability",
        "mechanism": "capability",
    }
    if cleaned in aliases:
        return aliases[cleaned]
    return default if default in _VALID_FACT_TYPE_SET else "capability"


def normalize_fact_link_rel(raw: str | None) -> str:
    """Normalize a `FactLink` relation into `VALID_FACT_LINK_RELS`."""
    cleaned = (raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in _VALID_FACT_LINK_REL_SET:
        return cleaned
    aliases = {
        "contrast": "contrasts_with",
        "contrasts": "contrasts_with",
        "compare": "contrasts_with",
        "compares_with": "contrasts_with",
        "trade_off": "contrasts_with",
        "prove": "proves",
        "evidences": "proves",
        "supports": "proves",
        "next": "leads_to",
        "next_step": "leads_to",
        "causes": "leads_to",
        "results_in": "leads_to",
        "detail": "elaborates",
        "details": "elaborates",
        "expands": "elaborates",
    }
    return aliases.get(cleaned, "elaborates")


def contains_vietnamese_text(text: str) -> bool:
    """Return True if `text` contains Vietnamese diacritic characters (>= 2 matches)."""
    if not text:
        return False
    return len(_VIETNAMESE_DIACRITIC_RE.findall(text)) >= 2


def _infer_fact_type(
    text: str,
    *,
    node_type: str = "subject",
    ordered: bool = False,
    index: int = 0,
) -> str:
    """Deterministically infer `FactItem.fact_type` for plain-string facts or local fallback."""
    low = (text or "").lower().strip()
    if ordered or node_type == "action" or _ORDERED_STEP_RE.match(text or ""):
        return "step"
    if any(
        tok in low
        for tok in (
            "trade-off", "tradeoff", "instead of", "whereas", "however",
            "compared to", "versus", " vs ", "compared with", "but requires",
            "đánh đổi", "so với", "ngược lại",
        )
    ):
        return "trade_off"
    if node_type == "boundary" or any(
        tok in low
        for tok in (
            "limit", "max ", "minimum", "cap ", "sla", "budget", "discount",
            "pricing", "price", "vnd", "usd", "$", "per month", "policy",
            "requires ", "only supports", "must ", "giới hạn", "chiết khấu", "ngân sách",
        )
    ):
        return "constraint"
    if node_type == "evidence" or re.search(
        r"\b\d+(?:\.\d+)?\s*(?:%|ms|s\b|sec|mb|gb|x\b|hours?|days?|weeks?|months?|users?|clients?)",
        low,
    ):
        return "metric"
    if node_type == "subject" and index == 0:
        return "definition"
    if re.search(r"\b(?:is a|is an|are a|refers to|defined as|serves as)\b", low):
        return "definition"
    return "capability"


def _is_standalone_section_title(raw: str) -> bool:
    """Return True if `raw` is a markdown heading or bare numbered section title (not a spoken fact)."""
    stripped = (raw or "").strip()
    if not stripped:
        return True
    if _MARKDOWN_HEADING_PREFIX_RE.match(stripped):
        return True
    m_num = _NUMBERED_SECTION_TITLE_RE.match(stripped)
    if m_num:
        body = m_num.group(1).strip()
        words = body.split()
        if len(words) <= 8 and not body.endswith((".", "!", "?")) and ":" not in body:
            return True
    return False


def _norm_key(text: str) -> str:
    return " ".join(_NORM_TOKEN_RE.findall(text.lower()))


def _zero_buf(buf: bytearray) -> None:
    if buf:
        buf[:] = b"\x00" * len(buf)
        buf.clear()


def _is_standalone_date_fact(text: str) -> bool:
    return bool(_STANDALONE_DATE_FACT_RE.fullmatch(text.strip()))


def _clean_fact_text(raw: str) -> str:
    if _is_standalone_section_title(raw):
        return ""
    text = re.sub(r"\s+", " ", raw).strip(" -*•\t")
    if _MARKDOWN_HEADING_PREFIX_RE.match(text):
        return ""
    text = _COMMIT_PREFIX_RE.sub(
        lambda m: f"{m.group(1).replace('-', ' ').strip()}: " if m.group(1).strip() else "",
        text,
    )
    text = _SLIDE_LABEL_PREFIX_RE.sub("", text).strip()
    text = re.sub(r"\s*\(@[A-Za-z0-9_-]+\)\s*$", "", text).strip()
    text = re.sub(r"[`*]+", "", text)
    text = _MD_UNDERSCORE_EMPHASIS_RE.sub(r"\2", text).strip()
    if _is_standalone_date_fact(text) or _is_standalone_section_title(text):
        return ""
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


@dataclass(frozen=True, slots=True)
class FactLink:
    """Directed intra-node or cross-node sub-graph edge between two `FactItem`s."""

    target_id: str
    rel: str  # elaborates | contrasts_with | proves | leads_to

    def to_dict(self) -> dict[str, str]:
        return {"target_id": self.target_id, "rel": self.rel}


def _coerce_fact_links(
    raw_links: list[FactLink | dict[str, Any]] | None,
    *,
    self_id: str = "",
) -> list[FactLink]:
    if not raw_links:
        return []
    out: list[FactLink] = []
    seen: set[tuple[str, str]] = set()
    for item in raw_links:
        if isinstance(item, FactLink):
            tid = item.target_id.strip()[:80]
            rel = normalize_fact_link_rel(item.rel)
        elif isinstance(item, dict):
            tid = str(item.get("target_id") or item.get("target") or "").strip()[:80]
            rel = normalize_fact_link_rel(str(item.get("rel") or "elaborates"))
        else:
            continue
        if not tid or (self_id and tid == self_id):
            continue
        key = (tid, rel)
        if key in seen:
            continue
        seen.add(key)
        out.append(FactLink(target_id=tid, rel=rel))
    return out


@dataclass(slots=True)
class FactItem:
    """Single atomic, spoken-friendly fact node inside a `GraphNode` sub-graph (`FR-15`)."""

    _text_buf: bytearray
    covered: bool = False
    ordered: bool = False
    origin: str = "doc"  # doc | partner_live | user_commitment
    change: str | None = None  # None | override | gap | final
    _doc_value_buf: bytearray = field(default_factory=bytearray)
    _live_value_buf: bytearray = field(default_factory=bytearray)
    superseded: bool = False
    id: str = ""
    fact_type: str = "capability"  # definition | capability | metric | constraint | step | trade_off
    links: list[FactLink] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        text: str,
        *,
        covered: bool = False,
        ordered: bool = False,
        origin: str = "doc",
        change: str | None = None,
        doc_value: str = "",
        live_value: str = "",
        superseded: bool = False,
        fact_id: str = "",
        fact_type: str = "capability",
        links: list[FactLink | dict[str, Any]] | None = None,
    ) -> FactItem:
        clean_text = _clean_fact_text(text) or re.sub(r"\s+", " ", str(text or "")).strip()[:220]
        clean_id = str(fact_id or "").strip()[:80]
        return cls(
            _text_buf=bytearray(clean_text.encode("utf-8")),
            covered=bool(covered),
            ordered=bool(ordered),
            origin=normalize_origin(origin),
            change=normalize_change_tag(change),
            _doc_value_buf=bytearray(re.sub(r"\s+", " ", str(doc_value or "")).strip()[:140].encode("utf-8")),
            _live_value_buf=bytearray(re.sub(r"\s+", " ", str(live_value or "")).strip()[:140].encode("utf-8")),
            superseded=bool(superseded),
            id=clean_id,
            fact_type=normalize_fact_type(fact_type),
            links=_coerce_fact_links(links, self_id=clean_id),
        )

    @property
    def text(self) -> str:
        return self._text_buf.decode("utf-8", errors="replace")

    @property
    def doc_value(self) -> str:
        return self._doc_value_buf.decode("utf-8", errors="replace")

    @property
    def live_value(self) -> str:
        return self._live_value_buf.decode("utf-8", errors="replace")

    def set_change(
        self,
        change: str | None,
        *,
        doc_value: str | None = None,
        live_value: str | None = None,
        text: str | None = None,
    ) -> None:
        self.change = normalize_change_tag(change)
        if doc_value is not None:
            _zero_buf(self._doc_value_buf)
            self._doc_value_buf.extend(re.sub(r"\s+", " ", doc_value).strip()[:140].encode("utf-8"))
        if live_value is not None:
            _zero_buf(self._live_value_buf)
            self._live_value_buf.extend(re.sub(r"\s+", " ", live_value).strip()[:140].encode("utf-8"))
        if text is not None and text.strip():
            clean_text = _clean_fact_text(text) or text.strip()[:220]
            _zero_buf(self._text_buf)
            self._text_buf.extend(clean_text.encode("utf-8"))

    def format_natural(self) -> str:
        """Render fact in compact natural spoken form (explicit Standard/Client pair for active gaps)."""
        dv = self.doc_value.strip()
        lv = self.live_value.strip()
        if self.change == "gap" and dv and lv:
            return f"Standard: {dv} / Client: {lv}"
        if self.change == "final" and lv:
            return self.text or f"Agreed: {lv}"
        return self.text

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "fact_type": self.fact_type,
            "links": [lk.to_dict() for lk in self.links],
            "text": self.text,
            "covered": self.covered,
            "ordered": self.ordered,
            "origin": self.origin,
            "change": self.change,
            "doc_value": self.doc_value,
            "live_value": self.live_value,
            "superseded": self.superseded,
        }

    def zero_fill(self) -> None:
        _zero_buf(self._text_buf)
        _zero_buf(self._doc_value_buf)
        _zero_buf(self._live_value_buf)
        self.covered = False
        self.ordered = False
        self.origin = "doc"
        self.change = None
        self.superseded = False
        self.id = ""
        self.fact_type = "capability"
        self.links.clear()


@dataclass(slots=True)
class GraphNode:
    """Entity/section node inside the in-memory `KnowledgeGraph`."""

    id: str
    node_type: str  # subject | problem | mechanism | evidence | boundary | action
    _title_buf: bytearray
    _summary_buf: bytearray
    facts: list[FactItem] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    source_ref: str = ""
    date: str = ""
    mention_count: int = 0
    ordered: bool = False
    origin: str = "doc"  # doc | partner_live | user_commitment
    change: str | None = None  # None | override | gap | final
    _doc_value_buf: bytearray = field(default_factory=bytearray)
    _live_value_buf: bytearray = field(default_factory=bytearray)

    @classmethod
    def create(
        cls,
        *,
        node_id: str,
        node_type: str,
        title: str,
        summary: str = "",
        facts: list[str | dict[str, Any] | FactItem] | None = None,
        terms: list[str] | None = None,
        source_ref: str = "",
        date_iso: str = "",
        mention_count: int = 0,
        ordered: bool = False,
        origin: str = "doc",
        change: str | None = None,
        doc_value: str = "",
        live_value: str = "",
    ) -> GraphNode:
        clean_node_id = node_id.strip()[:64] or "node"
        ntype = normalize_node_type(node_type)
        norm_origin = normalize_origin(origin)
        norm_change = normalize_change_tag(change)
        node_ordered = bool(ordered)

        clean_facts: list[FactItem] = []
        seen_f: set[str] = set()
        used_fact_ids: set[str] = set()

        def _alloc_fact_id(raw_fid: str, pos: int) -> str:
            base = str(raw_fid or "").strip()[:80] or f"{clean_node_id}_f{pos}"
            cand = base
            suffix = 2
            while cand in used_fact_ids:
                cand = f"{base}_{suffix}"
                suffix += 1
            used_fact_ids.add(cand)
            return cand

        for raw_f in facts or []:
            pos = len(clean_facts) + 1
            if isinstance(raw_f, FactItem):
                cf = _clean_fact_text(raw_f.text)
                fk = _norm_key(cf)
                if not cf or not fk or fk in seen_f:
                    continue
                seen_f.add(fk)
                raw_f.id = _alloc_fact_id(raw_f.id, pos)
                raw_f.links = _coerce_fact_links(raw_f.links, self_id=raw_f.id)
                clean_facts.append(raw_f)
            elif isinstance(raw_f, dict):
                raw_txt = str(raw_f.get("text") or "")
                cf = _clean_fact_text(raw_txt)
                fk = _norm_key(cf)
                if not cf or not fk or fk in seen_f:
                    continue
                seen_f.add(fk)
                f_ord = bool(raw_f.get("ordered", node_ordered and ntype == "action"))
                fid = _alloc_fact_id(str(raw_f.get("id") or ""), pos)
                raw_ft = raw_f.get("fact_type") or raw_f.get("type")
                ftype = (
                    normalize_fact_type(str(raw_ft))
                    if raw_ft
                    else _infer_fact_type(cf, node_type=ntype, ordered=f_ord, index=pos - 1)
                )
                raw_links = raw_f.get("links")
                links_arg = raw_links if isinstance(raw_links, list) else None
                clean_facts.append(
                    FactItem.create(
                        cf,
                        covered=bool(raw_f.get("covered", False)),
                        ordered=f_ord,
                        origin=str(raw_f.get("origin") or norm_origin),
                        change=raw_f.get("change"),
                        doc_value=str(raw_f.get("doc_value") or ""),
                        live_value=str(raw_f.get("live_value") or ""),
                        superseded=bool(raw_f.get("superseded", False)),
                        fact_id=fid,
                        fact_type=ftype,
                        links=links_arg,
                    )
                )
            else:
                cf = _clean_fact_text(str(raw_f))
                fk = _norm_key(cf)
                if not cf or not fk or fk in seen_f:
                    continue
                seen_f.add(fk)
                f_ord = node_ordered and ntype == "action"
                fid = _alloc_fact_id("", pos)
                ftype = _infer_fact_type(cf, node_type=ntype, ordered=f_ord, index=pos - 1)
                clean_facts.append(
                    FactItem.create(
                        cf,
                        ordered=f_ord,
                        origin=norm_origin,
                        fact_id=fid,
                        fact_type=ftype,
                    )
                )

        clean_terms: list[str] = []
        seen_t: set[str] = set()
        for raw_t in terms or []:
            ct = re.sub(r"\s+", " ", str(raw_t)).strip(" ,.;:()[]{}\"'`#")
            tk = _norm_key(ct)
            if not ct or not tk or tk in seen_t:
                continue
            seen_t.add(tk)
            clean_terms.append(ct)

        clean_summary = _SLIDE_LABEL_PREFIX_RE.sub("", re.sub(r"\s+", " ", summary).strip()).strip()
        return cls(
            id=clean_node_id,
            node_type=ntype,
            _title_buf=bytearray(re.sub(r"\s+", " ", title).strip()[:160].encode("utf-8")),
            _summary_buf=bytearray(clean_summary[:320].encode("utf-8")),
            facts=clean_facts[:8],
            terms=clean_terms,
            source_ref=source_ref.strip()[:64],
            date=date_iso.strip()[:10],
            mention_count=max(0, int(mention_count)),
            ordered=node_ordered,
            origin=norm_origin,
            change=norm_change,
            _doc_value_buf=bytearray(re.sub(r"\s+", " ", str(doc_value or "")).strip()[:140].encode("utf-8")),
            _live_value_buf=bytearray(re.sub(r"\s+", " ", str(live_value or "")).strip()[:140].encode("utf-8")),
        )

    @property
    def title(self) -> str:
        return self._title_buf.decode("utf-8", errors="replace")

    @property
    def summary(self) -> str:
        return self._summary_buf.decode("utf-8", errors="replace")

    @property
    def doc_value(self) -> str:
        return self._doc_value_buf.decode("utf-8", errors="replace")

    @property
    def live_value(self) -> str:
        return self._live_value_buf.decode("utf-8", errors="replace")

    def set_change(
        self,
        change: str | None,
        *,
        doc_value: str | None = None,
        live_value: str | None = None,
    ) -> None:
        self.change = normalize_change_tag(change)
        if doc_value is not None:
            _zero_buf(self._doc_value_buf)
            self._doc_value_buf.extend(re.sub(r"\s+", " ", doc_value).strip()[:140].encode("utf-8"))
        if live_value is not None:
            _zero_buf(self._live_value_buf)
            self._live_value_buf.extend(re.sub(r"\s+", " ", live_value).strip()[:140].encode("utf-8"))

    def unsaid_fact_items(self) -> list[FactItem]:
        return [f for f in self.facts if not f.covered and not f.superseded]

    def unsaid_facts(self) -> list[str]:
        return [f.format_natural() for f in self.facts if not f.covered and not f.superseded]

    def has_active_gap(self) -> bool:
        if self.change == "gap":
            return True
        return any(f.change == "gap" and not f.superseded for f in self.facts)

    def has_settled_final(self) -> bool:
        if self.change == "final":
            return True
        return any(f.change == "final" for f in self.facts)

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
            "ordered": self.ordered,
            "origin": self.origin,
            "change": self.change,
            "doc_value": self.doc_value,
            "live_value": self.live_value,
        }

    def zero_fill(self) -> None:
        _zero_buf(self._title_buf)
        _zero_buf(self._summary_buf)
        _zero_buf(self._doc_value_buf)
        _zero_buf(self._live_value_buf)
        for fact in self.facts:
            fact.zero_fill()
        self.facts.clear()
        self.terms.clear()
        self.source_ref = ""
        self.date = ""
        self.mention_count = 0
        self.ordered = False
        self.origin = "doc"
        self.change = None


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """Directed relationship edge linking two `GraphNode` IDs."""

    src: str
    dst: str
    rel: str  # solves | uses | proves | justified_by | trade_off | alternative_to | next_step
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {"src": self.src, "dst": self.dst, "rel": self.rel, "weight": round(self.weight, 3)}


@dataclass(slots=True)
class KnowledgeGraph:
    """In-memory GraphRAG structure with Phase-2 live change support & FR-15 zero-fill teardown."""

    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[GraphEdge] = field(default_factory=list)
    hotwords: list[str] = field(default_factory=list)
    builder: str = "local_fallback"

    def node_by_id(self, node_id: str) -> GraphNode | None:
        for n in self.nodes:
            if n.id == node_id:
                return n
        return None

    def fact_by_id(self, fact_id: str) -> tuple[GraphNode, FactItem] | None:
        """Resolve a `FactItem.id` anywhere in the graph into `(GraphNode, FactItem)`."""
        if not fact_id:
            return None
        for node in self.nodes:
            for fact in node.facts:
                if fact.id == fact_id:
                    return node, fact
        return None

    def find_node_by_title(self, title_hint: str) -> GraphNode | None:
        key = _norm_key(title_hint)
        if not key:
            return None
        for n in self.nodes:
            if _norm_key(n.title) == key:
                return n
        hint_toks = _content_tokens(title_hint)
        if not hint_toks:
            return None
        best_node: GraphNode | None = None
        best_score = 0.0
        for n in self.nodes:
            ntoks = _content_tokens(n.title)
            if not ntoks:
                continue
            overlap = len(hint_toks & ntoks) / max(1, min(len(hint_toks), len(ntoks)))
            if overlap > best_score and overlap >= 0.50:
                best_score = overlap
                best_node = n
        return best_node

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

    def active_gaps(self) -> list[dict[str, str]]:
        """Return all unresolved `change:gap` doc<->live comparison pairs across the graph."""
        gaps: list[dict[str, str]] = []
        for node in self.nodes:
            node_added = False
            for f in node.facts:
                if f.change == "gap" and not f.superseded:
                    gaps.append(
                        {
                            "node_id": node.id,
                            "title": node.title,
                            "doc_value": f.doc_value or node.doc_value,
                            "live_value": f.live_value or node.live_value,
                            "text": f.format_natural(),
                        }
                    )
                    node_added = True
            if not node_added and node.change == "gap":
                gaps.append(
                    {
                        "node_id": node.id,
                        "title": node.title,
                        "doc_value": node.doc_value,
                        "live_value": node.live_value,
                        "text": (
                            f"Standard: {node.doc_value} / Client: {node.live_value}"
                            if (node.doc_value and node.live_value)
                            else node.summary
                        ),
                    }
                )
        return gaps

    def settled_finals(self) -> list[dict[str, str]]:
        """Return settled `change:final` ledger entries for Tier-1 Digest & Stage 4 Close/Recap."""
        finals: list[dict[str, str]] = []
        for node in self.nodes:
            node_added = False
            for f in node.facts:
                if f.change == "final":
                    finals.append(
                        {
                            "node_id": node.id,
                            "title": node.title,
                            "text": f.format_natural(),
                            "doc_value": f.doc_value or node.doc_value,
                            "live_value": f.live_value or node.live_value,
                            "origin": f.origin,
                        }
                    )
                    node_added = True
            if not node_added and node.change == "final":
                finals.append(
                    {
                        "node_id": node.id,
                        "title": node.title,
                        "text": node.live_value or node.summary,
                        "doc_value": node.doc_value,
                        "live_value": node.live_value,
                        "origin": node.origin,
                    }
                )
        return finals

    def has_active_gap(self) -> bool:
        return any(n.has_active_gap() for n in self.nodes)

    def has_settled_final(self) -> bool:
        return any(n.has_settled_final() for n in self.nodes)

    def compact_summary_for_delta(self, max_chars: int = 1600) -> str:
        """Compact node directory passed to background `RunningDigestBuilder` for Phase-2 delta extraction."""
        lines: list[str] = []
        total = 0
        for node in self.nodes:
            change_tag = f" [change:{node.change}]" if node.change else ""
            fact_preview = "; ".join(f.format_natural() for f in node.facts[:3] if not f.superseded)
            line = f"- {node.id} ({node.node_type}{change_tag}) {node.title}: {fact_preview or node.summary}"
            if total + len(line) + 1 > max_chars:
                break
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)

    @property
    def all_terms(self) -> list[str]:
        """Unbounded view of all verified terms stored in this knowledge graph."""
        return list(self.hotwords)

    def _collect_term_pool(self) -> tuple[list[str], dict[str, int], set[str]]:
        """Collect deduplicated verified terms, per-node frequency, and root-subject node term keys."""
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
        subject_keys: set[str] = set()
        for node in self.nodes:
            blob_low = f"{node.title} {node.summary} " + " ".join(f.text for f in node.facts)
            blob_low = blob_low.lower()
            blob_norm = _norm_key(blob_low)
            node_term_keys = {_norm_key(t) for t in node.terms}
            for term in pool:
                tk = _norm_key(term)
                if tk in node_term_keys or _is_grounded_in_source(term, blob_low, blob_norm):
                    node_freq[tk] += 1
                    if node.node_type in {"subject", "project"}:
                        subject_keys.add(tk)
        return pool, dict(node_freq), subject_keys

    def select_stt_keyterms(self, max_terms: int = 25) -> list[str]:
        """Select top `max_terms` hardest-to-transcribe terms for Deepgram Nova-3 keyterm boosting."""
        if max_terms <= 0:
            return []
        pool, node_freq, subject_keys = self._collect_term_pool()
        scored: list[tuple[float, int, str]] = []
        for idx, term in enumerate(pool):
            cleaned = re.sub(r"\s+", " ", term).strip()
            if len(cleaned) < 3 or not _is_valid_hotword_candidate(cleaned):
                continue
            tk = _norm_key(cleaned)
            score = max(0.0, 3.0 - 0.05 * idx)
            if tk in subject_keys:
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
        """Select compact core terms for the immutable Pinned Prefix."""
        if max_terms <= 0:
            return []
        pool, node_freq, subject_keys = self._collect_term_pool()
        scored: list[tuple[float, int, str]] = []
        for idx, term in enumerate(pool):
            cleaned = re.sub(r"\s+", " ", term).strip()
            if len(cleaned) < 3 or not _is_valid_hotword_candidate(cleaned):
                continue
            tk = _norm_key(cleaned)
            freq = node_freq.get(tk, 0)
            score = max(0.0, 3.0 - 0.05 * idx)
            if tk in subject_keys:
                score += 12.0
            if freq >= 2:
                score += 4.0 * min(freq, 4)
            if _VERSIONED_PRODUCT_RE.fullmatch(cleaned) and not _TICKET_RE.fullmatch(cleaned):
                score += 5.0
            elif _CAMEL_RE.fullmatch(cleaned) or " " in cleaned:
                score += 4.5
            elif cleaned.isupper() and len(cleaned) >= 3:
                score += 3.5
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
        pool, node_freq, subject_keys = self._collect_term_pool()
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
            if tk in subject_keys:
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


def _infer_node_type_and_ref(heading: str, lines: list[str] | None = None) -> tuple[str, str, bool]:
    """Infer `(universal_node_type, source_ref, ordered)` from a cross-industry heading."""
    h_low = heading.lower()
    body_preview = " ".join((lines or [])[:3]).lower()

    # Respect explicit parenthetical node-type labels (e.g. `(Mechanism)`, `(Evidence)`) FIRST.
    m_explicit = _EXPLICIT_HEADING_TYPE_RE.search(heading)
    if m_explicit:
        explicit_type = m_explicit.group(1).lower()
        is_ordered = explicit_type == "action" and (
            any(_ORDERED_STEP_RE.match(ln.strip()) for ln in (lines or []))
            or any(kw in h_low for kw in ("onboarding", "rollout", "step", "triển khai", "bước"))
        )
        return explicit_type, heading[:36], is_ordered

    if "project overview" in h_low or "readme" in h_low or "tổng quan" in h_low or "giới thiệu" in h_low:
        return "subject", "Overview" if "readme" not in h_low else "README", False

    # Exclude architectural N-tier phrases (e.g. "5-Tier KV-Cache", "3-Tier Architecture")
    # from matching the commercial pricing `tier` boundary keyword.
    h_boundary_check = _ARCH_N_TIER_RE.sub("", h_low)
    if any(
        kw in h_boundary_check
        for kw in (
            "pricing", "price", "plan", "tier", "discount", "sla", "policy", "limit",
            "budget", "terms", "boundary", "giá", "bảng giá", "chiết khấu", "điều khoản",
            "chính sách", "giới hạn", "ngân sách",
        )
    ):
        return "boundary", heading[:36], False

    if any(
        kw in h_low
        for kw in (
            "roi", "metric", "perf", "latency", "benchmark", "case study", "result",
            "proof", "evidence", "before", "kết quả", "hiệu quả", "chứng minh",
        )
    ):
        return "evidence", heading[:36], False

    if any(
        kw in h_low
        for kw in (
            "onboarding", "rollout", "next step", "action", "roadmap", "implementation plan",
            "timeline", "triển khai", "các bước", "bước tiếp", "kế hoạch", "quy trình triển khai",
        )
    ):
        is_ordered = any(_ORDERED_STEP_RE.match(ln.strip()) for ln in (lines or [])) or any(
            kw in h_low for kw in ("onboarding", "rollout", "step", "triển khai", "bước")
        )
        return "action", heading[:36], is_ordered

    m_issue = _ISSUE_REF_RE.search(heading)
    if m_issue:
        num = m_issue.group(1)
        m_phase = _PHASE_RE.search(heading)
        ref = f"#{num} {m_phase.group(1).title()}" if m_phase else f"#{num}"
        return "problem", ref, False

    if any(
        kw in h_low
        for kw in (
            "problem", "pain", "issue", "bug", "incident", "bottleneck", "challenge", "risk",
            "vấn đề", "khó khăn", "nỗi đau", "rủi ro",
        )
    ):
        return "problem", heading[:36], False

    if h_low.startswith("commits"):
        return "mechanism", "Recent Changes", False

    if any(
        kw in h_low
        for kw in (
            "feature", "mechanism", "workflow", "how it works", "architecture", "integration",
            "solution", "kv-cache", "cache", "pipeline",
            "cơ chế", "tính năng", "tích hợp", "cách hoạt động", "giải pháp",
        )
    ):
        return "mechanism", heading[:36], False

    if "price" in body_preview or "vnd" in body_preview or "usd" in body_preview or "discount" in body_preview:
        return "boundary", heading[:36], False

    return "subject", heading[:36], False


def _infer_fallback_edge_rel(node_a: GraphNode, node_b: GraphNode) -> str:
    """Pick the most natural negotiation/conversational edge between two universal node types."""
    a, b = node_a.node_type, node_b.node_type
    if a == "mechanism" and b == "problem":
        return "solves"
    if a == "evidence" and b in {"mechanism", "subject", "boundary"}:
        return "proves"
    if a == "boundary" and b in {"evidence", "mechanism"}:
        return "justified_by"
    if a == "boundary" and b == "boundary":
        return "trade_off"
    if b == "action":
        return "next_step"
    if a == "subject" and b in {"mechanism", "boundary", "evidence"}:
        return "uses"
    return "alternative_to"


def _attach_deterministic_fact_links(node: GraphNode) -> None:
    """Attach deterministic intra-node sub-graph links (`leads_to`, `proves`, `contrasts_with`, `elaborates`)."""
    facts = node.facts
    if len(facts) < 2:
        return
    if node.ordered or node.node_type == "action" or all(f.fact_type == "step" for f in facts):
        for idx in range(len(facts) - 1):
            src = facts[idx]
            dst = facts[idx + 1]
            if dst.id and not any(lk.target_id == dst.id for lk in src.links):
                src.links.append(FactLink(target_id=dst.id, rel="leads_to"))
        return

    anchor = facts[0]
    for other in facts[1:]:
        if not other.id or other.id == anchor.id:
            continue
        if other.fact_type == "metric":
            rel = "proves"
        elif other.fact_type == "trade_off":
            rel = "contrasts_with"
        elif other.fact_type == "step":
            rel = "leads_to"
        else:
            rel = "elaborates"
        if not any(lk.target_id == other.id for lk in anchor.links):
            anchor.links.append(FactLink(target_id=other.id, rel=rel))


def build_knowledge_graph_fallback(
    raw_text: str,
    *,
    max_hotwords: int | None = None,
    today: date | None = None,
) -> KnowledgeGraph:
    """Deterministic zero-network cross-industry parser producing a valid `KnowledgeGraph` + Fact Sub-Graph."""
    _ = today
    if not raw_text or not raw_text.strip():
        return KnowledgeGraph(builder="local_fallback")

    non_empty = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]

    sections: list[tuple[str, list[str]]] = []
    cur_heading = "Overview"
    cur_lines: list[str] = []
    # Scope `in_issue_section` STRICTLY to GitHub Issues / Pull Requests blocks so README
    # headings (including Vietnamese numbered headings) are never swallowed as FactItems.
    in_issue_section = False

    def _flush_section() -> None:
        nonlocal cur_lines
        if cur_lines:
            sections.append((cur_heading or "Overview", cur_lines))
            cur_lines = []

    for ln in non_empty:
        if _BANNER_LINE_RE.match(ln):
            _flush_section()
            in_issue_section = bool(_ISSUE_BANNER_RE.match(ln))
            cur_heading = "" if in_issue_section else "Overview"
            continue

        m_h = _HEADING_RE.match(ln)
        if m_h is not None:
            heading_text = m_h.group(2).strip()
            if _ISSUE_ITEM_HEADING_RE.match(ln):
                _flush_section()
                in_issue_section = True
                cur_heading = heading_text
                continue
            if _ISSUE_HEADING_RE.match(ln):
                _flush_section()
                in_issue_section = False
                cur_heading = heading_text
                continue
            if not in_issue_section:
                _flush_section()
                cur_heading = heading_text
                continue
            # Inside a GitHub Issue body: NEVER append nested markdown headings as standalone facts.
            continue

        if in_issue_section and not cur_heading:
            continue
        if ln.lower().startswith("metadata:"):
            continue
        if _is_standalone_section_title(ln):
            if not in_issue_section:
                _flush_section()
                cur_heading = re.sub(r"^\s*#{1,6}\s+", "", ln).strip()
            continue
        cur_lines.append(ln)
    _flush_section()

    nodes: list[GraphNode] = []
    node_tokens: dict[str, set[str]] = {}
    issue_num_to_id: dict[str, str] = {}
    subject_node_id = ""

    for idx, (heading, lines) in enumerate(sections, start=1):
        ntype, src_ref, is_ordered = _infer_node_type_and_ref(heading, lines)
        m_date = _ISO_DATE_RE.search(heading) or _ISO_DATE_RE.search(" ".join(lines[:2]))
        date_iso = m_date.group(1) if m_date else ""
        facts: list[str] = []
        for ln in lines:
            if _is_standalone_section_title(ln):
                continue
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
            ordered=is_ordered,
            origin="doc",
        )
        _attach_deterministic_fact_links(node)
        nodes.append(node)
        node_tokens[node_id] = _content_tokens(f"{heading} {' '.join(lines)}")
        if ntype == "subject" and not subject_node_id:
            subject_node_id = node_id
        m_issue = _ISSUE_REF_RE.search(heading)
        if m_issue:
            issue_num_to_id[m_issue.group(1)] = node_id

    if not subject_node_id and nodes:
        subject_node_id = nodes[0].id

    edges: list[GraphEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def _add_edge(src: str, dst: str, rel: str, weight: float) -> None:
        if not src or not dst or src == dst:
            return
        canon_rel, _ = normalize_edge_rel(rel)
        key = (src, dst, canon_rel)
        if key in seen_edges:
            return
        seen_edges.add(key)
        edges.append(GraphEdge(src=src, dst=dst, rel=canon_rel, weight=weight))

    for i, node in enumerate(nodes):
        # Connect key nodes back to primary subject hub using negotiation edges
        if subject_node_id and node.id != subject_node_id:
            if node.node_type == "mechanism":
                _add_edge(subject_node_id, node.id, "uses", 0.90)
            elif node.node_type == "problem":
                _add_edge(subject_node_id, node.id, "solves", 0.85)
            elif node.node_type == "evidence":
                _add_edge(node.id, subject_node_id, "proves", 0.85)
            elif node.node_type == "boundary":
                _add_edge(subject_node_id, node.id, "justified_by", 0.80)
            elif node.node_type == "action":
                _add_edge(subject_node_id, node.id, "next_step", 0.80)

        # Explicit `#N` cross-references inside facts/title
        blob = f"{node.title} " + " ".join(f.text for f in node.facts)
        for m_ref in _ISSUE_REF_RE.finditer(blob):
            target = issue_num_to_id.get(m_ref.group(1))
            if target and target != node.id:
                rel = "solves" if ("fix" in node.title.lower() or node.node_type == "mechanism") else "uses"
                _add_edge(node.id, target, rel, 0.85)

        # Shared content-keyword edges (only when overlap is meaningful)
        toks_a = node_tokens.get(node.id, set())
        for j in range(i + 1, len(nodes)):
            other = nodes[j]
            toks_b = node_tokens.get(other.id, set())
            overlap = toks_a & toks_b
            if len(overlap) >= 2:
                rel = _infer_fallback_edge_rel(node, other)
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
        "fallback_warning": None,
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

        raw_type = str(item.get("type") or item.get("node_type") or "subject")
        norm_type = normalize_node_type(raw_type)
        node_ordered = bool(item.get("ordered", False))

        raw_facts = item.get("facts")
        facts_payload: list[str | dict[str, Any]] = []
        raw_fact_texts_for_hw: list[str] = []
        if isinstance(raw_facts, list):
            for f_entry in raw_facts:
                if isinstance(f_entry, dict):
                    txt = str(f_entry.get("text") or "")
                    facts_payload.append(f_entry)
                    raw_fact_texts_for_hw.append(txt)
                elif isinstance(f_entry, (str, int, float)):
                    txt = str(f_entry)
                    facts_payload.append(txt)
                    raw_fact_texts_for_hw.append(txt)

        # Audit fact cleaning & 8-fact truncation before GraphNode.create
        unique_cleaned_facts: list[str | dict[str, Any]] = []
        seen_fact_keys: set[str] = set()
        for f_entry in facts_payload:
            rf = str(f_entry.get("text") or "") if isinstance(f_entry, dict) else str(f_entry)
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
            if isinstance(f_entry, dict):
                unique_cleaned_facts.append({**f_entry, "text": cf})
            else:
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
        node_blob = f"{title}\n{summary_str}\n" + "\n".join(raw_fact_texts_for_hw)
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
            node_type=norm_type,
            title=title,
            summary=summary_str,
            facts=unique_cleaned_facts,
            terms=grounded_node_terms,
            source_ref=str(item.get("source_ref") or ""),
            date_iso=str(item.get("date") or ""),
            ordered=node_ordered,
            origin=str(item.get("origin") or "doc"),
            change=item.get("change"),
            doc_value=str(item.get("doc_value") or ""),
            live_value=str(item.get("live_value") or ""),
        )
        valid_ids.add(node.id)
        nodes.append(node)

    report["nodes_kept_count"] = len(nodes)
    if not nodes:
        report["fallback_reason"] = "zero_usable_nodes"
        return None, report

    # Validate FactItem Sub-Graph links across all kept nodes (prune dangling/self target_ids)
    all_fact_ids = {f.id for n in nodes for f in n.facts if f.id}
    for n in nodes:
        for f in n.facts:
            if f.links:
                f.links = [
                    lk for lk in f.links if lk.target_id in all_fact_ids and lk.target_id != f.id
                ]
        # If Gemini returned plain-string facts with zero explicit links, seed deterministic intra-node links
        if len(n.facts) >= 2 and not any(f.links for f in n.facts):
            _attach_deterministic_fact_links(n)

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
            raw_rel = str(item.get("rel") or "uses").strip().lower()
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
            rel, was_coerced = normalize_edge_rel(raw_rel)
            if was_coerced:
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


_GRAPH_PROMPT_TEMPLATE = """You are extracting a structured, objective Knowledge Graph + Fact Sub-Graph from a pre-meeting document (Stage 1: Document Knowledge Base). Works across any industry (IT, B2B sales, finance, HR, operations, consulting — source may be English or Vietnamese, but ALL titles, summaries, and facts MUST be in clear, concise English).
Extract nodes, structured fact sub-graphs, directed relationship/negotiation edges, and verbatim STT hotwords strictly from the document below.
Return ONLY valid JSON matching this exact schema:
{{
  "nodes": [
    {{
      "id": "short_snake_id",
      "type": "subject|problem|mechanism|evidence|boundary|action",
      "title": "Short clean topic title (no slide labels)",
      "summary": "1 clear objective definition sentence (<= 16 words) stating what this topic is",
      "ordered": false,
      "facts": [
        {{
          "id": "short_snake_id_f1",
          "type": "definition|capability|metric|constraint|step|trade_off",
          "text": "Core objective fact 1 (<= 16 words)",
          "links": [
            {{"target_id": "short_snake_id_f2", "rel": "elaborates|contrasts_with|proves|leads_to"}}
          ]
        }},
        {{
          "id": "short_snake_id_f2",
          "type": "metric",
          "text": "Supporting objective fact 2 (<= 16 words)",
          "links": []
        }}
      ],
      "source_ref": "Short section or reference name",
      "date": "YYYY-MM-DD or empty string"
    }}
  ],
  "edges": [
    {{"src": "node_id", "dst": "node_id", "rel": "solves|uses|proves|justified_by|trade_off|alternative_to|next_step", "weight": 0.85}}
  ],
  "hotwords": ["ExactProperNounOrAcronymFromDocument"]
}}
Node archetypes:
- `subject`: clear definition of what the product/service/initiative is and who it serves.
- `problem`: customer pain points, bottlenecks, incidents, or risks.
- `mechanism`: how it works, core workflow, capabilities, or integrations.
- `evidence`: ROI, Before->After numbers, case proof, benchmarks, concrete impact.
- `boundary`: pricing tiers, discounts, limits, SLAs, policies, and approved fallback options.
- `action`: onboarding, rollout steps, or concrete next steps (set `"ordered": true` when steps must follow a sequence).

Strict Stage-1 knowledge & Fact Sub-Graph rules:
- Assign each fact a unique `id` (`<node_id>_f1`, `<node_id>_f2`, ...) and a `type` (`definition|capability|metric|constraint|step|trade_off`).
- Add outgoing `links` (`elaborates`, `contrasts_with`, `proves`, `leads_to`) from a fact to the natural next follow-up fact(s) (same node or cross-node), e.g., `definition --elaborates--> capability`, `capability --proves--> metric`, `step1 --leads_to--> step2`, `capability --contrasts_with--> trade_off`.
- Keep 4 to 14 high-value nodes; rank `facts` CORE-FIRST (most essential point at index 0).
- Write `summary` and every `fact` as clear, objective factual definitions about the topic (e.g., "Fluencieer is a real-time teleprompter for Google Meet.", "Runs in a Chrome MV3 Side Panel.", "Keeps meeting notes private on 127.0.0.1.").
- NEVER roleplay the software/document in first person ("I run...", "I generate...", "I store...") and NEVER write meta-copy like "for the user" or "allows the user to".
- NEVER prefix facts or titles with slide labels ("New feature:", "Update:", "Key point:", "Summary:", "Note:", "Overview:") or output markdown headings as facts.
- NEVER emit raw commit tags (`feat(x):`, `fix(x):`), markdown, underscores, or standalone commit-date facts.
- Preserve exact pricing numbers, percentages, limits, and approved negotiation fallback terms in `boundary` and `evidence` nodes.
- Every hotword MUST appear verbatim in the source document (product names, brand names, acronyms, technical/domain terms only — no generic words).
- Never invent facts, numbers, dates, or names.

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
        fallback_warning = "vietnamese_fallback" if contains_vietnamese_text(raw_text) else None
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
                "fallback_warning": fallback_warning,
            }
        else:
            report["fallback_reason"] = fallback_reason
            report["fallback_warning"] = fallback_warning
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
