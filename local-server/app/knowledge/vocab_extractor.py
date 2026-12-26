"""Local heuristic + TF-IDF domain vocabulary & summary extractor (< 200ms, 0 cloud calls).

Extracts 50-80 high-signal domain terms (acronyms, CamelCase identifiers, ticket IDs,
version numbers, technical bigrams, and frequent domain nouns) plus a concise extractive
summary (<= 200 tokens) from `.txt`/`.md` meeting notes.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from app.memory.context_manager import truncate_to_tokens

_COMMON_STOP = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
        "could", "should", "about", "there", "their", "which", "when", "where", "what",
        "were", "been", "being", "into", "onto", "over", "under", "after", "before",
        "also", "just", "very", "more", "most", "some", "such", "than", "then", "them",
        "they", "your", "ours", "only", "both", "each", "other", "here", "does", "done",
        "make", "made", "need", "needs", "want", "wants", "note", "notes", "meeting",
        "agenda", "today", "tomorrow", "yesterday", "please", "thanks", "hello", "good",
    }
)

_TICKET_OR_CODE_RE = re.compile(r"\b[A-Z]{2,6}-\d{1,6}\b|\b[A-Z]{2,6}\d{1,4}\b")
_CAMEL_OR_ACRONYM_RE = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,8})\b")
_TECH_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_\-\.]{2,28}\b")


@dataclass(frozen=True, slots=True)
class ExtractedContext:
    summary: str
    vocab: list[str]
    elapsed_ms: float


def extract_context_from_notes(
    raw_text: str,
    *,
    max_vocab: int = 70,
    max_summary_tokens: int = 200,
) -> ExtractedContext:
    """Extract concise summary (<= 200 tokens) and 50-80 domain terms locally."""
    import time

    t0 = time.perf_counter()
    cleaned = re.sub(r"[#*`>]+", " ", raw_text)
    cleaned = re.sub(r"\|\s*Labels:[^\n]*", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\[(?:open|closed|merged)\]", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\b(?:feat|fix|perf|docs|chore|refactor|test|epic)(?:\([^)]*\))?:",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"(?<!\w)_+|_+(?!\w)", " ", cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines() if ln.strip()]
    joined = " ".join(lines)

    if not joined:
        return ExtractedContext(summary="", vocab=[], elapsed_ms=0.0)

    # 1. High-priority exact tokens: ticket IDs (UI-104, INC-4092), acronyms (VPC, SLA, SSO), CamelCase (PgBouncer)
    priority_scores: dict[str, float] = {}
    canonical_case: dict[str, str] = {}

    for match in _TICKET_OR_CODE_RE.findall(joined):
        key = match.lower()
        canonical_case[key] = match
        priority_scores[key] = priority_scores.get(key, 0.0) + 6.0

    for match in _CAMEL_OR_ACRONYM_RE.findall(joined):
        key = match.lower()
        if key in _COMMON_STOP or len(match) < 2:
            continue
        canonical_case.setdefault(key, match)
        priority_scores[key] = priority_scores.get(key, 0.0) + 4.0

    # 2. Local TF-IDF across sentences/lines for domain unigrams
    num_docs = max(len(lines), 1)
    tf: Counter[str] = Counter()
    df: Counter[str] = Counter()

    for ln in lines:
        seen_in_line: set[str] = set()
        for tok in _TECH_TOKEN_RE.findall(ln):
            stripped = tok.strip(".-_")
            if len(stripped) < 3:
                continue
            low = stripped.lower()
            if low in _COMMON_STOP or low.isdigit():
                continue
            tf[low] += 1
            canonical_case.setdefault(low, stripped)
            if low not in seen_in_line:
                df[low] += 1
                seen_in_line.add(low)

    for key, count in tf.items():
        idf = math.log((num_docs + 1.0) / (df[key] + 1.0)) + 1.0
        bonus = 1.5 if ("-" in key or "_" in key or "." in key) else 1.0
        priority_scores[key] = priority_scores.get(key, 0.0) + (count * idf * bonus)

    ranked_keys = sorted(priority_scores.keys(), key=lambda k: (-priority_scores[k], k))
    vocab = [canonical_case[k] for k in ranked_keys[:max_vocab]]

    # 3. Extractive summary: pick highest-information lines within <= max_summary_tokens
    top_set = set(ranked_keys[:25])
    scored_lines: list[tuple[float, int, str]] = []
    for idx, ln in enumerate(lines):
        toks = {t.strip(".-_").lower() for t in _TECH_TOKEN_RE.findall(ln)}
        overlap = len(toks & top_set)
        # Prefer early header/key-fact lines with dense domain term overlap
        score = overlap + (1.5 if idx < 3 else 0.0)
        scored_lines.append((score, idx, ln))

    selected = sorted(scored_lines, key=lambda x: (-x[0], x[1]))
    chosen_indices: list[int] = []
    running_summary = ""
    for _score, idx, ln in selected:
        candidate = f"{running_summary} {ln}".strip()
        if len(candidate.split()) > int(max_summary_tokens / 1.25) and chosen_indices:
            continue
        chosen_indices.append(idx)
        running_summary = candidate
        if len(running_summary.split()) >= int(max_summary_tokens / 1.4):
            break

    ordered_summary = " ".join(lines[i] for i in sorted(chosen_indices))
    summary = truncate_to_tokens(ordered_summary, max_summary_tokens)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return ExtractedContext(summary=summary, vocab=vocab, elapsed_ms=elapsed_ms)
