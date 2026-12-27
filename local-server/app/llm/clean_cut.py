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
_SLIDE_LABEL_PREFIX_RE = re.compile(
    r"^(?:new\s+feature|feature|update|key\s+point|summary|note|overview|"
    r"highlight|takeaway|point|tip|action\s+item|next\s+step|status|recap|detail)"
    r"\s*:\s*",
    re.IGNORECASE,
)
_CHATBOT_ACK_PREFIX_RE = re.compile(
    r"^(?:sure\s+thing|sure|certainly|of\s+course|absolutely|no\s+problem|got\s+it|great\s+question)"
    r"\s*[!,.\-:]+\s*",
    re.IGNORECASE,
)
_TRUNCATED_ISO_DATE_RE = re.compile(r"^20\d{2}-\d{1,2}$")


def strip_chatbot_ack_prefix(text: str) -> str:
    """Remove chatbot-reply openers ('Sure,', 'Sure thing!', 'Of course,') so output reads as Me speaking."""
    cleaned = text.strip()
    for _ in range(2):
        m = _CHATBOT_ACK_PREFIX_RE.match(cleaned)
        if not m:
            break
        rest = cleaned[m.end() :].strip()
        if len(rest.split()) >= 3:
            cleaned = rest[0].upper() + rest[1:] if rest else rest
        else:
            break
    return cleaned

# Presentation / transition opener patterns for immediate user-opener echo guard
_USER_OPENER_LEAD_RE = re.compile(
    r"^(?:(?:okay|ok|alright|so|well|now|next|first|today)[\s,]+)*"
    r"(?:i(?:\s+will|'ll|\s+am\s+going\s+to|'m\s+going\s+to|\s+want\s+to|\s+would\s+like\s+to|'d\s+like\s+to)"
    r"|we(?:\s+will|'ll|\s+are\s+going\s+to|'re\s+going\s+to|\s+want\s+to)"
    r"|let\s+me|let(?:'s|\s+us))\s+"
    r"(?:introduce|show|walk|talk\s+about|explain|present|cover|share|tell|go\s+over|dive\s+into|discuss|focus\s+on)\b",
    re.IGNORECASE,
)
_CANDIDATE_OPENER_LEAD_RE = re.compile(
    r"^(?:(?:sure|okay|ok|alright|got\s+it|right)[\s,]+)*"
    r"(?:(?:now|next|first|so|today)\s+)*"
    r"(?:i(?:\s+will|'ll|\u2019ll|\s+am\s+going\s+to|\s+want\s+to|'d\s+like\s+to|\u2019d\s+like\s+to)"
    r"|we(?:\s+will|'ll|\u2019ll|\s+are\s+going\s+to)"
    r"|let\s+me|let(?:'s|\u2019s|\s+us))\s+"
    r"(?:show(?:\s+you)?|introduce(?:\s+to\s+you)?|tell\s+you(?:\s+about)?|"
    r"walk(?:\s+you)?\s+through|talk\s+about|dive\s+into|explain|present|share|cover|"
    r"go\s+over|discuss|focus\s+on)\s+(?:how\s+|about\s+)?",
    re.IGNORECASE,
)
_BAD_STRIPPED_STARTERS: frozenset[str] = frozenset(
    {"how", "what", "why", "whether", "about", "to", "of", "in", "for", "on", "with", "at", "by", "from", "into"}
)
_CONTRACTIONS_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bi['\u2019]ll\b", re.IGNORECASE), "i will"),
    (re.compile(r"\bwe['\u2019]ll\b", re.IGNORECASE), "we will"),
    (re.compile(r"\blet['\u2019]s\b", re.IGNORECASE), "let us"),
    (re.compile(r"\bi['\u2019]m\b", re.IGNORECASE), "i am"),
    (re.compile(r"\bwe['\u2019]re\b", re.IGNORECASE), "we are"),
    (re.compile(r"\bit['\u2019]s\b", re.IGNORECASE), "it is"),
    (re.compile(r"\bi['\u2019]d\b", re.IGNORECASE), "i would"),
)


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


def _capitalize_sentence_start(text: str) -> str:
    """Capitalize first letter after stripping a prefix without breaking camelCase like `iOS`."""
    if not text:
        return text
    if text[0].islower() and (len(text) == 1 or not text[1].isupper()):
        return text[0].upper() + text[1:]
    return text


def strip_slide_label_prefix(text: str) -> str:
    """Strip presentation/slide label prefixes (`New feature:`, `Update:`, `Key point:`, etc.)."""
    cleaned = text.strip()
    while cleaned:
        updated = _SLIDE_LABEL_PREFIX_RE.sub("", cleaned).strip()
        if updated == cleaned:
            break
        cleaned = updated
    if cleaned and cleaned != text.strip():
        cleaned = _capitalize_sentence_start(cleaned)
    return cleaned


def _expand_contractions_norm(text: str) -> list[str]:
    low = text.lower()
    for pat, repl in _CONTRACTIONS_MAP:
        low = pat.sub(repl, low)
    return re.findall(r"[a-z0-9]+", low)


def strip_echoed_opener(text: str, spoken_prefix: str) -> str:
    """Strip redundant opener echoing the user's immediate spoken clause.

    Examples:
    - User: `"Okay. Now I will introduce to you a"`
      Candidate: `"Now I'll show you Fluencieer's hybrid local Side Panel..."`
      -> `"Fluencieer's hybrid local Side Panel..."`
    - User: `"So now we will talk about"`
      Candidate: `"So now we will talk about how Fluencieer keeps docs local."`
      -> `"Fluencieer keeps docs local."`

    Preserves meaning strictly: never strips if the remainder would be `< 3` words or
    begin with a dangling bare preposition/interrogative.
    """
    if not text or not spoken_prefix:
        return text
    cand = text.strip()
    # Extract the user's latest active clause (after the last sentence-ending punctuation)
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", spoken_prefix.strip()) if p.strip()]
    active_user = parts[-1] if parts else spoken_prefix.strip()
    if not active_user:
        return cand

    # 1. Semantic presentation/transition opener echo (e.g. "Now I will introduce" -> "Now I'll show you")
    if _USER_OPENER_LEAD_RE.search(active_user):
        m_cand = _CANDIDATE_OPENER_LEAD_RE.match(cand)
        if m_cand:
            rem = cand[m_cand.end() :].lstrip(",;:- ").strip()
            rem_words = rem.split()
            if (
                len(rem_words) >= 4
                and rem_words[0].strip(".,!?\"'").lower() not in _BAD_STRIPPED_STARTERS
            ):
                return _capitalize_sentence_start(rem)

    # 2. Literal full-opener echo: candidate literally repeats the user's entire active opener
    # clause (>= 3 normalized words, ending in a transition/preposition or starting with a
    # discourse cue), e.g. "So now we will talk about" -> "So now we will talk about how ..."
    # Never strips partial subject+verb overlaps like "We fixed the bug" vs "We fixed the checkout...".
    user_toks = _expand_contractions_norm(active_user)
    cand_toks = _expand_contractions_norm(cand)
    if len(user_toks) >= 3 and len(cand_toks) >= 6:
        skip_fillers = {"okay", "ok", "so", "well", "alright", "sure"}
        u_start = 0
        while u_start < len(user_toks) - 3 and user_toks[u_start] in skip_fillers:
            u_start += 1
        u_cmp = user_toks[u_start:]
        c_start = 0
        while c_start < len(cand_toks) - 4 and cand_toks[c_start] in skip_fillers:
            c_start += 1
        c_cmp = cand_toks[c_start:]
        match_len = 0
        for ut, ct in zip(u_cmp, c_cmp):
            if ut == ct:
                match_len += 1
            else:
                break
        discourse_openers = {"now", "next", "first", "today", "let"}
        trailing_connectors = {"about", "on", "of", "with", "into", "for", "how", "that", "to"}
        is_full_opener_repeat = (
            len(u_cmp) >= 3
            and match_len == len(u_cmp)
            and (u_cmp[0] in discourse_openers or u_cmp[-1] in trailing_connectors)
        )
        if is_full_opener_repeat:
            target_norm_count = c_start + match_len
            consumed = 0
            cut_pos = 0
            for m_tok in re.finditer(r"\S+", cand):
                consumed += len(_expand_contractions_norm(m_tok.group(0)))
                cut_pos = m_tok.end()
                if consumed >= target_norm_count:
                    break
            rem = cand[cut_pos:].lstrip(",;:- ").strip()
            rem = re.sub(r"^(?:how|about|that)\s+", "", rem, flags=re.IGNORECASE).strip()
            rem_words = rem.split()
            if (
                len(rem_words) >= 4
                and rem_words[0].strip(".,!?\"'").lower() not in _BAD_STRIPPED_STARTERS
            ):
                return _capitalize_sentence_start(rem)

    return cand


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
    text = strip_slide_label_prefix(text)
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
    spoken_prefix: str = "",
) -> str:
    """Clean standalone complete spoken cue sentence(s) (clean punctuation, no leaks).

    Strips speaker labels, slide/label prefixes (`New feature:`, `Update:`, `Key point:`,
    `Summary:`, `Note:`, `Overview:`), and immediate echoed user openers when `spoken_prefix`
    is provided. Treats `max_words` strictly as a final safety ceiling after complete
    sentence/clause boundaries so intended meaning is never distorted.
    """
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
    text = strip_slide_label_prefix(text)
    text = strip_chatbot_ack_prefix(text)
    if spoken_prefix:
        text = strip_echoed_opener(text, spoken_prefix)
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
        # Final safety ceiling only: prefer cutting at a natural clause boundary near max_words
        # before falling back to a hard word cap so meaning is preserved whenever possible.
        capped = words[:max_words]
        clause_cut: int | None = None
        min_clause_idx = max(4, max_words - 7)
        for idx in range(len(capped) - 1, min_clause_idx - 1, -1):
            if capped[idx].endswith((",", ";")):
                clause_cut = idx + 1
                break
        words = capped[:clause_cut] if clause_cut is not None else capped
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
