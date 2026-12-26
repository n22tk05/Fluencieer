"""5-layer Branch Quality Guard & Anti-Dangling Clean-Cut (< 1ms per branch, FR-7).

Ported and hardened from the RTX 3050 verified `test_10_branch_quality_suite.py`
(20/20 Context Recall, 20/20 Anti-Trap, 38/38 speakable branches) plus Phase 2
cosmetic guards (unmatched open parenthesis strip, expanded `DANGLING_ENDINGS`,
and CJK/non-Latin leak filter).
"""

from __future__ import annotations

import re

WEAK_STARTERS: frozenset[str] = frozenset(
    {"the", "a", "an", "also", "just", "really", "very", "so", "and", "but", "or"}
)

DANGLING_ENDINGS: frozenset[str] = frozenset(
    {
        "and", "or", "but", "so", "for", "in", "on", "of", "to", "the", "a", "an",
        "our", "my", "your", "their", "this", "that", "these", "those", "which", "who",
        "with", "by", "at", "as", "from", "into", "about", "some", "all", "both",
        "is", "are", "was", "were", "be", "been", "being", "will", "can", "could", "would", "should",
        "have", "has", "had", "do", "does", "did",
        "ensure", "ensuring", "allow", "allowing", "adjusting", "causing", "prepare",
        "send", "consider", "considering", "provide", "providing",
        "include", "including", "require", "requiring", "verify", "confirm",
        "new", "other", "more",
        "specifically", "especially", "primarily", "directly", "automatically",
        "seamlessly", "mainly", "currently", "actually", "basically",
        "what", "how", "why", "where", "when", "whether", "because", "while",
        "since", "until", "before", "after", "through",
    }
)

CLAUSE_BREAK_WORDS: frozenset[str] = frozenset(
    {
        "and", "but", "so", "which", "while", "because", "although",
        "ensuring", "allowing", "causing", "by",
    }
)

CLAUSE_BREAK_VERBS: frozenset[str] = frozenset(
    {
        "ensure", "allow", "prepare", "update", "document", "confirm",
        "verify", "make", "keep", "consider", "provide",
    }
)

NEGATION_STARTERS: frozenset[str] = frozenset(
    {"no", "zero", "nobody", "neither", "none", "not", "without"}
)

STOP_WORDS: frozenset[str] = WEAK_STARTERS | DANGLING_ENDINGS | {"we", "i", "it"}

_CJK_RE = re.compile(r"[\u3000-\u303f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")
_UNMATCHED_OPEN_PAREN_TAIL_RE = re.compile(r"\s*\([^)]*$")
_SPEAKER_PREFIX_RE = re.compile(r"^(?:Me|Partner|User|Assistant)\s*:\s*", re.IGNORECASE)
_TRUNCATED_ISO_DATE_RE = re.compile(r"^20\d{2}-\d{1,2}$")


_VALID_TWO_LETTER_ACRONYMS: frozenset[str] = frozenset(
    {
        "AI", "UI", "UX", "PR", "QA", "OS", "IO", "IP", "DB", "CI", "CD",
        "JS", "TS", "PY", "GO", "GB", "MB", "KB", "MS", "VI", "EN", "US",
        "UK", "EU", "OK", "ID", "HR", "PM", "VP", "IT", "ML", "DL", "RL",
        "WS", "KV", "CC", "Q1", "Q2", "Q3", "Q4", "M1", "M2",
    }
)


def _is_truncated_acronym_tail(token: str) -> bool:
    """Detect mid-word BPE cutoff tails like `W` (from `WSS`) or `VR` (from `VRAM`)."""
    clean = token.strip(".,!?")
    if not clean:
        return False
    if len(clean) == 1 and clean.isalpha() and clean.lower() not in {"a", "i"}:
        return True
    if len(clean) == 2 and clean.isupper() and clean not in _VALID_TWO_LETTER_ACRONYMS:
        return True
    return False


def contains_cjk(text: str) -> bool:
    """Return True if text contains any CJK/Kana/Hangul characters (0% leak guard)."""
    return bool(_CJK_RE.search(text))


def strip_unmatched_parens(text: str) -> str:
    """Remove trailing unmatched open parenthesis fragments like `(pg-eu-02`."""
    if "(" in text and text.count("(") > text.count(")"):
        text = _UNMATCHED_OPEN_PAREN_TAIL_RE.sub("", text).strip()
    if ")" in text and text.count(")") > text.count("("):
        text = text.replace(")", "").strip()
    return text


def clean_cut_branch(raw_text: str, hit_length_limit: bool, *, max_words: int = 8) -> str:
    """Anti-Dangling Clean-Cut (< 1ms):

    1. Reject CJK leaks and collapse whitespace.
    2. Strip unmatched open parenthesis tails like `(pg-eu-02`.
    3. Split at first hard sentence punctuation (`. ; ? !`) or comma after >= 3 words.
    4. If generation hit `n_predict` limit without natural stop, drop final partial token.
    5. Cut before secondary clause-break connectors (`and/but/ensuring/by...`) once >= 4 words exist.
    6. Cap at 8 words and strip trailing dangling endings.
    """
    text = re.sub(r"\s+", " ", raw_text).strip()
    # Reject any branch containing dialogue speaker labels (`Me:`, `Partner:`, etc.) anywhere
    if re.search(r"\b(?:me|partner|user|opponent|assistant|speaker)\s*:", text, re.IGNORECASE):
        return ""
    # Reject meta-prompt / chatbot-assistant leakage
    if re.search(
        r"\b(?:continue\s+the\s+(?:conversation|meeting)|continue\s+it\s+naturally|"
        r"sentence\s+you(?:'ve|\s+have)?\s+provided|current\s+sentence\s+naturally|"
        r"how\s+(?:can|may)\s+i\s+(?:assist|help)\s+you)\b",
        text,
        re.IGNORECASE,
    ):
        return ""
    # Strip raw Markdown backticks / bold markers and normalize em/en-dashes for spoken teleprompter
    text = text.replace("`", "").replace("**", "")
    text = re.sub(r"\s*[—–]\s*", ", ", text).lstrip(",;:- ").strip()
    if not text or contains_cjk(text):
        return ""

    text = strip_unmatched_parens(text)
    if not text:
        return ""

    # Split on hard sentence punctuation, but NEVER split inside decimals/IPs/versions (e.g. 1.1 GB, 1.5B, 127.0.0.1)
    m_hard = re.search(r"\.(?!\d)|[;?!]", text)
    if m_hard:
        before = text[: m_hard.start()].strip()
        if len(before.split()) >= 2:
            text = before

    if "," in text:
        first_clause = text.split(",", 1)[0].strip()
        if len(first_clause.split()) >= 3 and not re.search(r",\s*not\s+\d", text, re.IGNORECASE):
            text = first_clause

    text = text.rstrip(",;:-")
    words = text.split()
    if not words:
        return ""

    if hit_length_limit and len(words) > 3:
        words.pop()

    for idx in range(3, min(len(words), 9)):
        w_low = words[idx].strip(".,!?").lower()
        nxt_low = words[idx + 1].strip(".,!?").lower() if idx + 1 < len(words) else ""
        if w_low == "and" and nxt_low in CLAUSE_BREAK_VERBS:
            words = words[:idx]
            break
        if idx >= 4 and w_low == "to" and nxt_low in CLAUSE_BREAK_VERBS:
            words = words[:idx]
            break
        if idx >= 4 and w_low in CLAUSE_BREAK_WORDS:
            words = words[:idx]
            break

    if len(words) > max_words:
        words = words[:max_words]

    while len(words) > 2 and (
        words[-1].strip(".,!?").lower() in DANGLING_ENDINGS
        or words[-1].strip(".,!?").lower().endswith(("'s", "\u2019s"))
        or _is_truncated_acronym_tail(words[-1])
    ):
        words.pop()
    if len(words) == 2 and (
        words[-1].strip(".,!?").lower() in DANGLING_ENDINGS
        or words[-1].strip(".,!?").lower().endswith(("'s", "\u2019s"))
        or _is_truncated_acronym_tail(words[-1])
    ):
        words.pop()

    result = " ".join(words).rstrip(",;:-").strip()
    return strip_unmatched_parens(result)


def clean_complete_sentence(
    raw_text: str,
    hit_length_limit: bool,
    *,
    max_words: int = 18,
    max_sentences: int = 1,
) -> str:
    """Clean standalone complete spoken cue sentence(s) (clean punctuation, no leaks)."""
    text = raw_text.strip()
    if not text:
        return ""
    text = text.split("\n", 1)[0].strip()
    text = _SPEAKER_PREFIX_RE.sub("", text).strip()
    if re.search(r"\b(?:me|partner|user|opponent|assistant|speaker)\s*:", text, re.IGNORECASE):
        return ""
    if re.search(
        r"\b(?:continue\s+the\s+(?:conversation|meeting)|continue\s+it\s+naturally|"
        r"sentence\s+you(?:'ve|\s+have)?\s+provided|current\s+sentence\s+naturally|"
        r"how\s+(?:can|may)\s+i\s+(?:assist|help)\s+you)\b",
        text,
        re.IGNORECASE,
    ):
        return ""
    text = text.replace("`", "").replace("**", "")
    text = re.sub(r"\s*[—–]\s*", ", ", text).strip().strip('"').strip("'").lstrip(",;:- ").strip()
    if not text or contains_cjk(text):
        return ""
    text = strip_unmatched_parens(text)
    if not text:
        return ""

    # Keep up to `max_sentences` complete sentences (protecting decimals like 1.5B, 127.0.0.1,
    # while allowing sentences ending in numbers like "RTX 3050." or "Phase 6.")
    sent_limit = max(1, int(max_sentences))
    valid_ends: list[int] = []
    prev_end = 0
    for m_end in re.finditer(r"\.(?!\d)|[?!]", text):
        candidate = text[: m_end.end()].strip()
        seg = text[prev_end : m_end.end()].strip()
        if len(candidate.split()) >= 3 and len(seg.split()) >= 2:
            valid_ends.append(m_end.end())
            prev_end = m_end.end()
            if len(valid_ends) >= sent_limit:
                break
    if len(valid_ends) >= sent_limit:
        chosen_end = valid_ends[sent_limit - 1]
        if sent_limit > 1 and len(text[:chosen_end].strip().split()) > max_words:
            fitting = [end for end in valid_ends if len(text[:end].strip().split()) <= max_words]
            if fitting:
                chosen_end = fitting[-1]
        text = text[:chosen_end].strip()
    elif valid_ends:
        trailing = text[valid_ends[-1] :].strip()
        trailing_words = trailing.split()
        trailing_dangling = bool(trailing_words) and (
            trailing_words[-1].strip(".,!?").lower() in DANGLING_ENDINGS
            or trailing_words[-1].strip(".,!?").lower().endswith(("'s", "\u2019s"))
            or _is_truncated_acronym_tail(trailing_words[-1])
        )
        if (
            hit_length_limit
            or len(text.split()) > max_words
            or (trailing and not text.endswith((".", "!", "?")) and (len(trailing_words) < 3 or trailing_dangling))
        ):
            if not text.endswith((".", "!", "?")) or len(text.split()) > max_words:
                text = text[: valid_ends[-1]].strip()

    has_punct = text.endswith((".", "!", "?"))
    punct = text[-1] if has_punct else ""
    body = text[:-1].strip() if has_punct else text

    words = body.split()
    if not words:
        return ""
    if hit_length_limit and not has_punct and len(words) > 4:
        words.pop()
    if len(words) > max_words:
        words = words[:max_words]
        has_punct = False
        punct = ""

    while len(words) > 3 and (
        words[-1].strip(".,!?").lower() in DANGLING_ENDINGS
        or words[-1].strip(".,!?").lower().endswith(("'s", "\u2019s"))
        or _is_truncated_acronym_tail(words[-1])
    ):
        words.pop()
        has_punct = False
        punct = ""

    cleaned = strip_unmatched_parens(" ".join(words).rstrip(",;:-").strip())
    if len(cleaned.split()) < 3:
        return ""
    if cleaned.endswith((".", "!", "?")):
        return cleaned
    return f"{cleaned}{punct or '.'}"


def has_word_repeat_bug(phrase: str) -> bool:
    """Detect awkward content-word repeats like 'plan the rollback plan'."""
    words = [w.strip(".,!?;:\"'").lower() for w in phrase.split()]
    content = [w for w in words if len(w) >= 4 and w not in STOP_WORDS]
    return len(content) != len(set(content))


def content_word_set(phrase: str) -> set[str]:
    words = [w.strip(".,!?;:\"'").lower() for w in phrase.split()]
    return {w for w in words if len(w) >= 3 and w not in STOP_WORDS}


def pairwise_max_overlap(branches: list[str]) -> float:
    sets = [content_word_set(b) for b in branches]
    max_ov = 0.0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if not sets[i] or not sets[j]:
                continue
            inter = len(sets[i] & sets[j])
            denom = min(len(sets[i]), len(sets[j]))
            max_ov = max(max_ov, inter / denom)
    return round(max_ov, 2)


def is_speakable(phrase: str, *, allow_single_fact: bool = False) -> tuple[bool, str]:
    words = phrase.split()
    if len(words) < 1:
        return False, "empty"
    if contains_cjk(phrase):
        return False, "cjk_leak"
    if len(words) < 2 and not allow_single_fact:
        return False, "too_short"
    last = words[-1].strip(".,!?").lower()
    if last in DANGLING_ENDINGS:
        return False, f"dangling_end:{last}"
    if "-" in last and len(last.split("-")[-1]) <= 2 and not last.split("-")[-1].isdigit():
        return False, f"truncated_hyphen:{last}"
    if _TRUNCATED_ISO_DATE_RE.fullmatch(last):
        return False, f"truncated_date:{last}"
    if has_word_repeat_bug(phrase):
        return False, "word_repeat"
    return True, "ok"


def needs_explicit_negation(spoken: str) -> bool:
    """Detect endings like 'zero data loss and' where affirmative starters risk meaning inversion."""
    low = spoken.lower().strip()
    return bool(re.search(r"\b(zero|no)\s+[a-z0-9\-]+(?:\s+[a-z0-9\-]+)?\s+and$", low))


def is_grammar_clash(spoken: str, starter_norm: str, prob: float) -> bool:
    """Block awkward low-prob preposition clashes like 'root cause was | on'."""
    last_w = spoken.strip().split()[-1].strip(".,!?;:").lower() if spoken.strip() else ""
    if last_w in {"was", "is", "are", "were"} and starter_norm in {"on", "in", "at", "by", "with"} and prob < 0.25:
        return True
    return False


def _norm_no_articles(phrase: str) -> str:
    toks = [w.strip(".,!?;:").lower() for w in phrase.replace("-", " ").split()]
    return " ".join(w for w in toks if w and w not in {"the", "a", "an"})


def _is_near_duplicate(norm_a: str, norm_b: str, *, threshold: float = 0.85) -> bool:
    """Detect twin branches differing only by 1 function word (e.g. `into` vs `to`)."""
    wa = norm_a.split()
    wb = norm_b.split()
    if len(wa) < 3 or len(wb) < 3:
        return False
    sa, sb = set(wa), set(wb)
    union_len = len(sa | sb)
    if union_len == 0:
        return False
    # Jaccard overlap >= 0.85, or high content-word containment with <= 2 words length diff
    # (e.g. "Fluencieer is designed for use with Google Meet" vs "Fluencieer is designed for Google Meet")
    if (len(sa & sb) / union_len) >= threshold:
        return True
    ca = {w for w in wa if len(w) >= 3 and w not in STOP_WORDS}
    cb = {w for w in wb if len(w) >= 3 and w not in STOP_WORDS}
    if len(ca) >= 3 and len(cb) >= 3 and abs(len(wa) - len(wb)) <= 2:
        containment = len(ca & cb) / min(len(ca), len(cb))
        if containment >= 0.85:
            return True
    return False


def dedup_article_stripped(branches: list[str]) -> list[str]:
    """Remove exact, article-stripped duplicate, strict-prefix, or >=85% near-duplicate branches."""
    deduped: list[str] = []
    deduped_norms: list[str] = []
    for branch in branches:
        nb = _norm_no_articles(branch)
        if not nb:
            continue
        merged = False
        for idx_d, nd in enumerate(deduped_norms):
            if nb == nd:
                if len(branch.split()) < len(deduped[idx_d].split()):
                    deduped[idx_d] = branch
                merged = True
                break
            if nb.startswith(nd + " ") or nd.startswith(nb + " "):
                if len(nb) > len(nd):
                    deduped[idx_d] = branch
                    deduped_norms[idx_d] = nb
                merged = True
                break
            if _is_near_duplicate(nb, nd):
                # Keep the earlier (higher-confidence / lower-temp) branch
                merged = True
                break
        if not merged:
            deduped.append(branch)
            deduped_norms.append(nb)
    return deduped
