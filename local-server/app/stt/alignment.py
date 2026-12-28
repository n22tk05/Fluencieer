"""Async Voice-Lock, Transcript-to-Script Alignment & Off-Script Detector (FR-10, FR-12).

Features:
- `turn_epoch` guard preventing stale STT echoes from earlier turns
- `Transcript-to-Script Alignment` (`committed_stt_prefix`, `locked_branch_tokens`, `consumed_index`):
  silently consumes late STT echo (+1.5s) after manual `1/2/3` key lock with ZERO duplicate text
  and ZERO false off-script triggers
- Phonetic/Levenshtein Voice-Lock matcher (< 10ms, Vietnamese-accent tolerant):
  - `>= 4` chars: similarity `>= 0.78`
  - `<= 3` chars: exact match OR 2-word prefix match
  - Margin rule: top-1 score must beat top-2 by `>= 0.15` (prevents false-locks)
- Off-Script detector: triggers only on a complete word (`>= 3` chars) diverging from all
  offered branches (and not matching remaining locked branch tokens)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

_TOKEN_CLEAN_RE = re.compile(r"[^a-z0-9'\-]")

# Lightweight phonetic normalization tolerant of common Vietnamese-English accent shifts
_PHONETIC_SUBS: tuple[tuple[str, str], ...] = (
    ("ph", "p"),
    ("th", "t"),
    ("tr", "c"),
    ("ck", "k"),
    ("qu", "kw"),
    ("gh", "g"),
    ("sh", "s"),
    ("ch", "c"),
    ("f", "p"),
    ("v", "w"),
    ("z", "s"),
    ("j", "s"),
    ("p", "b"),
)

_VOICE_LOCK_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will",
        "would", "could", "should", "about", "there", "their", "into", "onto",
        "some", "also", "just", "very", "more", "then", "than", "them", "they",
        "your", "been", "were", "what", "when", "where", "which",
    }
)

VOICE_LOCK_THRESHOLD = 0.78
VOICE_LOCK_MARGIN = 0.15


def normalize_tokens(text: str) -> list[str]:
    normalized_quotes = text.replace("\u2019", "'").replace("\u2018", "'")
    tokens: list[str] = []
    for raw in normalized_quotes.lower().split():
        cleaned = _TOKEN_CLEAN_RE.sub("", raw).strip("-'")
        if cleaned:
            tokens.append(cleaned)
    return tokens


def _split_raw_at_token_count(cleaned: str, token_count: int) -> tuple[str, str]:
    """Split raw whitespace text at exact normalized-token count so standalone punctuation
    (e.g. '-', '—') never shifts word indices."""
    raw_words = cleaned.split()
    if token_count <= 0:
        return "", cleaned.strip()
    seen = 0
    split_idx = len(raw_words)
    for idx, raw in enumerate(raw_words):
        norm = _TOKEN_CLEAN_RE.sub("", raw.lower()).strip("-'")
        if norm:
            seen += 1
            if seen == token_count:
                split_idx = idx + 1
                break
    head = " ".join(raw_words[:split_idx]).strip()
    tail = " ".join(raw_words[split_idx:]).strip()
    return head, tail


def _phonetic_key(word: str) -> str:
    out = word.lower()
    for src, dst in _PHONETIC_SUBS:
        out = out.replace(src, dst)
    return out


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _strip_soft_ending(word: str) -> str:
    """Soft-strip common final consonants often dropped in Vietnamese-accent English."""
    if len(word) < 5:
        return word
    for suffix in ("ed", "es", "s", "t", "d", "k"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def token_similarity(spoken: str, target: str) -> float:
    """Compute Vietnamese-accent-tolerant normalized similarity in [0.0, 1.0]."""
    if not spoken or not target:
        return 0.0
    if spoken == target:
        return 1.0
    raw_dist = _levenshtein(spoken, target)
    raw_sim = 1.0 - (raw_dist / max(len(spoken), len(target)))

    pk_a = _phonetic_key(spoken)
    pk_b = _phonetic_key(target)
    if pk_a == pk_b:
        return max(raw_sim, 0.88)
    pk_dist = _levenshtein(pk_a, pk_b)
    pk_sim = 1.0 - (pk_dist / max(len(pk_a), len(pk_b)))

    # Soft final-consonant check (e.g. "fixed" vs "fix", "button" vs "but", "checkout" vs "checkou")
    sa = _strip_soft_ending(pk_a)
    sb = _strip_soft_ending(pk_b)
    soft_sim = 0.0
    if sa == sb and len(sa) >= 3:
        soft_sim = 0.84
    elif sa and sb:
        sd = _levenshtein(sa, sb)
        soft_sim = (1.0 - (sd / max(len(sa), len(sb)))) * 0.86

    return max(raw_sim, pk_sim * 0.94, soft_sim)


@dataclass(frozen=True, slots=True)
class AlignmentUpdate:
    turn_epoch: int
    display_script: str
    committed_prefix: str | None = None
    voice_locked_branch_id: int | None = None
    voice_locked_text: str | None = None
    consumed_words: int = 0
    off_script: bool = False
    off_script_word: str | None = None
    on_script_recovered: bool = False
    echo_consumed: bool = False
    lock_released: bool = False


class TranscriptAligner:
    """Tracks user STT transcript, manual/voice branch locks, and off-script divergence."""

    def __init__(self) -> None:
        self._turn_epoch: int = 0
        self._committed_stt_prefix: str = ""
        self._base_script_at_offer: str = ""
        self._prefix_tokens_at_offer: int = 0
        self._prefix_tokens_at_offer_list: list[str] = []
        self._offer_ts: float = 0.0
        self._was_off_script: bool = False
        self._active_branches: list[tuple[int, str, list[str]]] = []

        self._locked_branch_id: int | None = None
        self._locked_branch_text: str = ""
        self._locked_branch_tokens: list[str] = []
        self._consumed_index: int = 0
        self._prefix_tokens_at_lock: int = 0
        self._prefix_tokens_at_lock_list: list[str] = []

    @property
    def turn_epoch(self) -> int:
        return self._turn_epoch

    @property
    def locked_branch_id(self) -> int | None:
        return self._locked_branch_id

    @property
    def consumed_index(self) -> int:
        return self._consumed_index

    def reset_turn(self) -> int:
        """Advance `turn_epoch` and clear per-turn alignment state."""
        self._turn_epoch += 1
        self._committed_stt_prefix = ""
        self._base_script_at_offer = ""
        self._prefix_tokens_at_offer = 0
        self._prefix_tokens_at_offer_list = []
        self._was_off_script = False
        self._active_branches.clear()
        self._clear_lock()
        return self._turn_epoch

    def on_stt_turn_reset(self) -> int:
        """Called when `TurnClassifier` commits a turn & resets the STT snapshot.

        Preserves currently offered branches (resetting their prefix offset to 0) so
        the user can still voice-lock immediately after pausing >1.5s to read options.
        """
        if not self._active_branches and self._locked_branch_id is None:
            return self.reset_turn()
        self._turn_epoch += 1
        self._committed_stt_prefix = ""
        self._base_script_at_offer = ""
        self._prefix_tokens_at_offer = 0
        self._prefix_tokens_at_offer_list = []
        self._was_off_script = False
        if self._locked_branch_id is not None:
            locked_len = len(self._locked_branch_tokens)
            # If the user already read to the end of the locked branch, release the lock
            # so the next utterance immediately voice-locks onto the chained branches.
            if locked_len > 0 and self._consumed_index >= max(1, locked_len - 1):
                self._clear_lock()
            else:
                self._prefix_tokens_at_lock = 0
                self._prefix_tokens_at_lock_list = []
        return self._turn_epoch

    @staticmethod
    def _resolve_prefix_offset(
        stt_tokens: list[str],
        saved_prefix_tokens: list[str],
        saved_count: int,
    ) -> int:
        """Return how many leading tokens in `stt_tokens` belong to the pre-offer/pre-lock prefix.

        If STT reset to a fresh utterance (so `stt_tokens` no longer begins with `saved_prefix_tokens`),
        returns `0` immediately instead of blindly skipping the user's new words!
        """
        if saved_count <= 0:
            return 0
        if not saved_prefix_tokens:
            return saved_count if len(stt_tokens) >= saved_count else 0
        if not stt_tokens:
            return 0
        # Compare the leading window of `stt_tokens` against `saved_prefix_tokens`
        window = stt_tokens[: min(len(stt_tokens), len(saved_prefix_tokens) + 1)]
        matched = 0
        for ptok in saved_prefix_tokens:
            if any(token_similarity(wtok, ptok) >= 0.72 for wtok in window):
                matched += 1
        overlap = matched / max(1, len(saved_prefix_tokens))
        if overlap >= 0.45 and len(stt_tokens) >= max(1, saved_count - 1):
            return min(saved_count, len(stt_tokens))
        return 0

    def set_offered_branches(
        self,
        branches: list[tuple[int, str]],
        spoken_prefix: str,
        *,
        preserve_lock: bool = False,
    ) -> None:
        """Register the 1-3 branches currently displayed to the user.

        When `preserve_lock=True` (chained follow-up branches right after a manual/voice lock),
        keep the active reading lock intact so late STT of the branch currently being read
        cannot overwrite the locked script!
        """
        self._active_branches = [
            (bid, text, normalize_tokens(text)) for bid, text in branches if text.strip()
        ]
        self._base_script_at_offer = spoken_prefix.strip() or self._committed_stt_prefix.strip()
        prefix_tokens = normalize_tokens(self._base_script_at_offer)
        self._prefix_tokens_at_offer = max(
            len(prefix_tokens),
            len(normalize_tokens(self._committed_stt_prefix)),
        )
        self._prefix_tokens_at_offer_list = (
            prefix_tokens if prefix_tokens else normalize_tokens(self._committed_stt_prefix)
        )
        self._offer_ts = time.monotonic()
        self._was_off_script = False
        if not preserve_lock:
            self._clear_lock()

    def lock_branch_manual(self, branch_id: int, branch_text: str, spoken_prefix: str) -> int:
        """Register a manual `1/2/3` lock and immediately advance `turn_epoch` (FR-11)."""
        self._turn_epoch += 1
        self._locked_branch_id = branch_id
        self._locked_branch_text = branch_text.strip()
        self._locked_branch_tokens = normalize_tokens(branch_text)
        self._consumed_index = 0
        prefix_tokens = normalize_tokens(spoken_prefix)
        self._prefix_tokens_at_lock = len(prefix_tokens)
        self._prefix_tokens_at_lock_list = prefix_tokens
        self._active_branches.clear()
        if spoken_prefix.strip():
            self._committed_stt_prefix = spoken_prefix.strip()
        return self._turn_epoch

    def process_stt_snapshot(self, full_stt_text: str, *, is_final: bool) -> AlignmentUpdate:
        """Align incoming Gemini Live STT snapshot against active/locked branches."""
        has_trailing_space = full_stt_text.endswith(" ")
        cleaned = re.sub(r"\s+", " ", full_stt_text).strip()
        stt_tokens = normalize_tokens(cleaned)

        # Case 1: A branch is already locked (via 1/2/3 key or voice) -> keep locked text intact!
        # Forgiving alignment: slight mispronunciations while reading the locked branch NEVER break
        # the lock or fire false off_script. Once the user speaks past the end of the locked branch,
        # keep prefix + locked + extra words seamlessly as a continuous script.
        if self._locked_branch_id is not None and self._locked_branch_tokens:
            lock_offset = self._resolve_prefix_offset(
                stt_tokens, self._prefix_tokens_at_lock_list, self._prefix_tokens_at_lock
            )
            new_tokens = stt_tokens[lock_offset:]
            if not new_tokens:
                return AlignmentUpdate(
                    turn_epoch=self._turn_epoch,
                    display_script=self._format_locked_display(),
                    consumed_words=self._consumed_index,
                    echo_consumed=True,
                )

            locked_len = len(self._locked_branch_tokens)

            # If STT reset to a fresh utterance after the user already read most/all of the locked branch,
            # check immediately if the new words voice-lock onto one of the chained follow-up branches!
            if (
                lock_offset == 0
                and self._active_branches
                and self._consumed_index >= max(1, locked_len - 2)
            ):
                chained_decision = self._score_voice_lock(new_tokens)
                if chained_decision is not None:
                    bid, btext = chained_decision
                    base_continuous = self._format_locked_display()
                    self._committed_stt_prefix = base_continuous
                    self._locked_branch_id = bid
                    self._locked_branch_text = btext
                    self._locked_branch_tokens = normalize_tokens(btext)
                    self._consumed_index = min(len(new_tokens), len(self._locked_branch_tokens))
                    self._prefix_tokens_at_lock = 0
                    self._prefix_tokens_at_lock_list = []
                    self._was_off_script = False
                    self._active_branches.clear()
                    return AlignmentUpdate(
                        turn_epoch=self._turn_epoch,
                        display_script=self._format_locked_display(),
                        committed_prefix=base_continuous,
                        voice_locked_branch_id=bid,
                        voice_locked_text=btext,
                        consumed_words=self._consumed_index,
                    )

            # Forgiving sequential progress scan: tolerates 1-2 inserted/misheard STT tokens
            # so the reading highlight keeps gliding forward with the user's voice.
            matched_count = 0
            target_idx = 0
            last_matched_new_idx = -1
            for new_idx, tok in enumerate(new_tokens):
                if target_idx >= locked_len:
                    break
                # Look ahead up to 2 target tokens in case STT dropped a short word
                found_at: int | None = None
                for probe in range(target_idx, min(locked_len, target_idx + 3)):
                    target = self._locked_branch_tokens[probe]
                    sim = token_similarity(tok, target)
                    threshold = VOICE_LOCK_THRESHOLD if len(target) >= 4 else 0.90
                    if sim >= threshold:
                        found_at = probe
                        break
                if found_at is not None:
                    target_idx = found_at + 1
                    matched_count = target_idx
                    last_matched_new_idx = new_idx

            self._consumed_index = max(self._consumed_index, matched_count)

            # User finished reading through the locked branch AND kept speaking extra words ->
            # trigger immediately once the last word is matched + >= 1 extra token, or +2 cushion
            # when last token didn't cleanly match (protects against STT splitting "checkout" -> "check out").
            consumed_in_new = (
                (last_matched_new_idx + 1)
                if (last_matched_new_idx >= 0 and matched_count >= max(1, locked_len - 1))
                else locked_len
            )
            finished_with_extra = (
                matched_count >= locked_len and len(new_tokens) > consumed_in_new
            ) or len(new_tokens) >= locked_len + 2
            if finished_with_extra:
                next_lock_offset = lock_offset + consumed_in_new
                _, extra_raw = _split_raw_at_token_count(cleaned, next_lock_offset)
                base_continuous = self._format_locked_display()
                continuous = f"{base_continuous} {extra_raw}".strip() if extra_raw else base_continuous
                self._clear_lock()
                # Preserve the corrected locked phrase so later raw STT deltas never revert it
                self._base_script_at_offer = base_continuous
                self._prefix_tokens_at_offer = next_lock_offset
                self._prefix_tokens_at_offer_list = stt_tokens[:next_lock_offset]
                self._committed_stt_prefix = continuous

                # Immediately voice-lock chained follow-up branches if extra spoken words already match
                if self._active_branches and extra_raw:
                    extra_tokens = normalize_tokens(extra_raw)
                    chained_decision = self._score_voice_lock(extra_tokens)
                    if chained_decision is not None:
                        bid, btext = chained_decision
                        self._committed_stt_prefix = base_continuous
                        self._locked_branch_id = bid
                        self._locked_branch_text = btext
                        self._locked_branch_tokens = normalize_tokens(btext)
                        self._consumed_index = min(len(extra_tokens), len(self._locked_branch_tokens))
                        self._prefix_tokens_at_lock = next_lock_offset
                        self._prefix_tokens_at_lock_list = stt_tokens[:next_lock_offset]
                        self._was_off_script = False
                        self._active_branches.clear()
                        return AlignmentUpdate(
                            turn_epoch=self._turn_epoch,
                            display_script=self._format_locked_display(),
                            committed_prefix=base_continuous,
                            voice_locked_branch_id=bid,
                            voice_locked_text=btext,
                            consumed_words=self._consumed_index,
                        )

                return AlignmentUpdate(
                    turn_epoch=self._turn_epoch,
                    display_script=continuous,
                    consumed_words=locked_len,
                    echo_consumed=False,
                    lock_released=True,
                )

            # Still reading inside the locked branch (even if a word was slightly mispronounced) ->
            # keep locked branch intact with zero false off-script!
            return AlignmentUpdate(
                turn_epoch=self._turn_epoch,
                display_script=self._format_locked_display(),
                consumed_words=self._consumed_index,
                echo_consumed=True,
            )

        # Case 2: Branches are currently offered -> attempt async Voice-Lock or detect Off-Script
        offer_offset = self._resolve_prefix_offset(
            stt_tokens, self._prefix_tokens_at_offer_list, self._prefix_tokens_at_offer
        )
        effective_script = self._compose_offer_script(cleaned, offer_offset)
        self._committed_stt_prefix = effective_script
        if self._active_branches and len(stt_tokens) > offer_offset:
            # If branches were offered while spoken_prefix was still empty (0 tokens) because Gemini Live
            # STT takes ~400-800ms to arrive, treat the first arriving pre-pause STT within 1.2s as
            # completing the pre-pause prefix rather than a false off-script trigger!
            if self._prefix_tokens_at_offer == 0 and (time.monotonic() - self._offer_ts) < 1.2:
                self._base_script_at_offer = cleaned
                self._prefix_tokens_at_offer = len(stt_tokens)
                self._prefix_tokens_at_offer_list = list(stt_tokens)
                return AlignmentUpdate(
                    turn_epoch=self._turn_epoch,
                    display_script=cleaned,
                )

            delta_tokens = stt_tokens[offer_offset:]
            decision = self._score_voice_lock(delta_tokens)
            if decision is not None:
                bid, btext = decision
                # Replace the spoken suffix (e.g. misheard "for you have") with the canonical locked branch
                # ("for your help") while preserving the clean prefix before the offer ("thank you")!
                prefix_only = (
                    self._base_script_at_offer
                    if self._base_script_at_offer
                    else _split_raw_at_token_count(cleaned, offer_offset)[0]
                )
                self._committed_stt_prefix = prefix_only
                self._locked_branch_id = bid
                self._locked_branch_text = btext
                self._locked_branch_tokens = normalize_tokens(btext)
                self._consumed_index = min(len(delta_tokens), len(self._locked_branch_tokens))
                self._prefix_tokens_at_lock = offer_offset
                self._prefix_tokens_at_lock_list = stt_tokens[:offer_offset]
                self._was_off_script = False
                self._active_branches.clear()
                return AlignmentUpdate(
                    turn_epoch=self._turn_epoch,
                    display_script=self._format_locked_display(),
                    committed_prefix=prefix_only,
                    voice_locked_branch_id=bid,
                    voice_locked_text=btext,
                    consumed_words=self._consumed_index,
                )

            # Check if ANY spoken delta word matches ANY word in the first 5 words of any offered branch
            best_any = self._best_branch_word_overlap(delta_tokens)
            if best_any >= 0.65:
                # Reversible un-dim (FR-12): STT self-corrected back onto a branch!
                recovered = self._was_off_script
                self._was_off_script = False
                return AlignmentUpdate(
                    turn_epoch=self._turn_epoch,
                    display_script=effective_script,
                    on_script_recovered=recovered,
                )

            # 2-Word Off-Script Guard: require >= 2 consecutive non-matching words (>= 3 chars)
            # so a single mispronounced word NEVER dims the branches you are trying to read!
            mismatched = [
                (idx, tok)
                for idx, tok in enumerate(delta_tokens)
                if len(tok) >= 3 and self._best_branch_word_overlap([tok]) < 0.60
            ]
            if len(mismatched) >= 2:
                last_idx, last_tok = mismatched[-1]
                word_index = offer_offset + last_idx
                if self._is_complete_off_script_word(
                    stt_tokens,
                    word_index,
                    last_tok,
                    has_trailing_space=has_trailing_space,
                    is_final=is_final,
                ):
                    self._was_off_script = True
                    return AlignmentUpdate(
                        turn_epoch=self._turn_epoch,
                        display_script=effective_script,
                        off_script=True,
                        off_script_word=last_tok,
                    )

        return AlignmentUpdate(
            turn_epoch=self._turn_epoch,
            display_script=effective_script,
        )

    def _compose_offer_script(self, cleaned: str, offer_offset: int | None = None) -> str:
        """Preserve any previously corrected locked prefix while appending new trailing STT words."""
        offset = self._prefix_tokens_at_offer if offer_offset is None else offer_offset
        if not self._base_script_at_offer or offset <= 0:
            return cleaned
        _, tail_raw = _split_raw_at_token_count(cleaned, offset)
        return f"{self._base_script_at_offer} {tail_raw}".strip() if tail_raw else self._base_script_at_offer

    def _best_branch_word_overlap(self, spoken_tokens: list[str]) -> float:
        best = 0.0
        for tok in spoken_tokens:
            for _bid, _btext, b_toks in self._active_branches:
                for target in b_toks[:5]:
                    sim = token_similarity(tok, target)
                    if sim > best:
                        best = sim
        return best

    @staticmethod
    def _continuation_depth_and_divergence(
        delta_tokens: list[str], b_toks: list[str]
    ) -> tuple[int, bool]:
        """Measure sequential matched token depth from the earliest matching anchor,
        and whether the user spoke a subsequent content word that diverges from this branch.

        Resolves shared-opener deadlocks (e.g. Branch 1 "Now let's focus on..." vs
        Branch 2 "Now let's dive into...") as soon as the 3rd word ("focus") is spoken!
        """
        best_depth = 0
        best_diverged = False
        max_i0 = min(4, len(delta_tokens))
        max_j0 = min(3, len(b_toks))
        for i0 in range(max_i0):
            for j0 in range(max_j0):
                if token_similarity(delta_tokens[i0], b_toks[j0]) < 0.72:
                    continue
                di = i0
                dj = j0
                depth = 0
                diverged = False
                while di < len(delta_tokens) and dj < len(b_toks):
                    sim = token_similarity(delta_tokens[di], b_toks[dj])
                    if sim >= 0.72:
                        depth += 1
                        di += 1
                        dj += 1
                        continue
                    # Allow 1 skipped short function word on either side
                    if (
                        dj + 1 < len(b_toks)
                        and len(b_toks[dj]) <= 3
                        and token_similarity(delta_tokens[di], b_toks[dj + 1]) >= 0.75
                    ):
                        depth += 1
                        di += 1
                        dj += 2
                        continue
                    if (
                        di + 1 < len(delta_tokens)
                        and len(delta_tokens[di]) <= 3
                        and token_similarity(delta_tokens[di + 1], b_toks[dj]) >= 0.75
                    ):
                        depth += 1
                        di += 2
                        dj += 1
                        continue
                    # Check if the non-matching spoken token is a real content word (>= 3 chars)
                    if len(delta_tokens[di]) >= 3 and sim < 0.55:
                        next_target_sim = (
                            token_similarity(delta_tokens[di], b_toks[dj + 1])
                            if dj + 1 < len(b_toks)
                            else 0.0
                        )
                        if next_target_sim < 0.65:
                            diverged = True
                    break
                if depth > best_depth or (depth == best_depth and not diverged and best_diverged):
                    best_depth = depth
                    best_diverged = diverged
        return best_depth, best_diverged

    def _score_voice_lock(self, delta_tokens: list[str]) -> tuple[int, str] | None:
        if not delta_tokens or not self._active_branches:
            return None

        raw_candidates: list[tuple[float, int, bool, int, str]] = []
        for bid, btext, b_toks in self._active_branches:
            if not b_toks:
                continue
            first_spoken = delta_tokens[0]
            first_target = b_toks[0]

            # 1. Head-starter score (word #0 + optional word #1)
            if len(first_target) <= 3:
                sim1 = token_similarity(first_spoken, first_target)
                if sim1 >= 0.75 and len(delta_tokens) >= 2 and len(b_toks) >= 2:
                    sim2 = token_similarity(delta_tokens[1], b_toks[1])
                    head_score = (sim1 + sim2) / 2.0
                elif first_spoken == first_target and (len(b_toks) == 1 or len(self._active_branches) == 1):
                    head_score = 0.90
                else:
                    head_score = 0.0
            else:
                sim1 = token_similarity(first_spoken, first_target)
                if len(delta_tokens) >= 2 and len(b_toks) >= 2:
                    sim2 = token_similarity(delta_tokens[1], b_toks[1])
                    head_score = 0.6 * sim1 + 0.4 * sim2
                else:
                    head_score = sim1

            # 2. Ordered 2-word head-pair tolerance: allow i in 0..2 when STT prepends 1-2 transition words
            # (e.g. "So now let's..." vs "Now let's..."). Never lock on a single topic keyword buried mid-sentence!
            pair_score = 0.0
            if len(delta_tokens) >= 2 and len(b_toks) >= 2:
                max_i = min(3, len(delta_tokens) - 1)
                max_j = min(2, len(b_toks) - 1)
                for i in range(max_i):
                    for j in range(max_j):
                        s1 = token_similarity(delta_tokens[i], b_toks[j])
                        s2 = token_similarity(delta_tokens[i + 1], b_toks[j + 1])
                        # Require both words to contribute (prevents 0.0 + 1.0 stopword hijack)
                        if s1 >= 0.45 and s2 >= 0.70:
                            score = (s1 + s2) / 2.0
                            if score > pair_score:
                                pair_score = score

            # 3. 3-consecutive-word substring match anywhere in the branch
            triple_score = 0.0
            if len(delta_tokens) >= 3 and len(b_toks) >= 3:
                for i in range(len(delta_tokens) - 2):
                    for j in range(len(b_toks) - 2):
                        s1 = token_similarity(delta_tokens[i], b_toks[j])
                        s2 = token_similarity(delta_tokens[i + 1], b_toks[j + 1])
                        s3 = token_similarity(delta_tokens[i + 2], b_toks[j + 2])
                        if s1 >= 0.72 and s2 >= 0.72 and s3 >= 0.72:
                            score = (s1 + s2 + s3) / 3.0
                            if score > triple_score:
                                triple_score = score

            depth, diverged = self._continuation_depth_and_divergence(delta_tokens, b_toks)
            base_score = max(head_score, pair_score, triple_score)
            raw_candidates.append((base_score, depth, diverged, bid, btext))

        if not raw_candidates:
            return None

        max_depth = max(c[1] for c in raw_candidates)
        scored: list[tuple[float, int, str]] = []
        for base_score, depth, diverged, bid, btext in raw_candidates:
            adj_score = base_score
            if max_depth >= 3 and depth < max_depth and diverged:
                # User continued past a shared 1-2 word opener onto another branch -> damp diverged sibling
                adj_score *= 0.70
            elif depth >= 3 and adj_score > 0.0:
                adj_score = min(1.0, adj_score + min(0.06, 0.02 * (depth - 2)))
            scored.append((adj_score, bid, btext))

        scored.sort(key=lambda item: item[0], reverse=True)
        top1_score, top1_bid, top1_text = scored[0]
        top2_score = scored[1][0] if len(scored) >= 2 else 0.0

        if top1_score >= VOICE_LOCK_THRESHOLD and (top1_score - top2_score) >= VOICE_LOCK_MARGIN:
            return top1_bid, top1_text
        return None

    @staticmethod
    def _is_complete_off_script_word(
        tokens: list[str],
        word_index: int,
        word: str,
        *,
        has_trailing_space: bool,
        is_final: bool,
    ) -> bool:
        if len(word) < 3:
            return False
        if is_final:
            return True
        return len(tokens) > word_index + 1 or has_trailing_space

    def _format_locked_display(self) -> str:
        prefix = self._committed_stt_prefix.strip()
        locked = self._locked_branch_text.strip()
        if not prefix:
            return locked
        if not locked:
            return prefix
        if prefix.lower().endswith(locked.lower()):
            return prefix
        # Trim 1..4 overlapping boundary words (e.g. "...MAC address" + "address to target...")
        p_raw = prefix.split()
        l_raw = locked.split()
        p_norm = [_TOKEN_CLEAN_RE.sub("", w.lower()).strip("-'") for w in p_raw]
        l_norm = [_TOKEN_CLEAN_RE.sub("", w.lower()).strip("-'") for w in l_raw]
        max_k = min(4, len(p_norm), len(l_norm))
        for k in range(max_k, 0, -1):
            if p_norm[-k:] == l_norm[:k] and all(p_norm[-k:]):
                tail = " ".join(l_raw[k:]).strip()
                return f"{prefix} {tail}".strip() if tail else prefix
        return f"{prefix} {locked}"

    def _clear_lock(self) -> None:
        self._locked_branch_id = None
        self._locked_branch_text = ""
        self._locked_branch_tokens = []
        self._consumed_index = 0
        self._prefix_tokens_at_lock = 0
        self._prefix_tokens_at_lock_list = []
