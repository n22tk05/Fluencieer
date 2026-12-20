"""Pinned Prefix + Sliding Window prompt manager with zero-fill teardown (FR-6, FR-9, FR-15).

Layout optimized for llama.cpp KV-cache reuse:
1. Pinned Prefix (<= 512 tokens total):
   - System instructions (<= 100 tokens)
   - Meeting summary / background notes (<= 200 tokens)
   - Domain vocabulary (50-80 terms, <= 200 tokens) placed LAST in Pinned Prefix so live
     `vocab.update` edits preserve the KV cache of system + summary.
2. Sliding Window (1500-2048 tokens):
   - Turn history (`Opponent:` / `Me:`)
   - Block-evicts oldest ~512 tokens ONLY during turn-end cool-down (`evict_if_needed()`),
     never mid-utterance, to prevent KV thrashing.
3. Zero-retention teardown (`wipe()`):
   - Overwrites mutable `bytearray` buffers with `0x00` and clears all lists/strings in < 1ms.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from app.doc_retriever import LocalDocumentRetriever, RetrievedChunk

DEFAULT_SYSTEM_PROMPT = (
    "You are an English speaking coach in a live technical meeting. "
    "Output ONE short, complete, natural spoken English sentence (8-15 words) that Me can say next. "
    "Use simple everyday English grounded in Relevant Document Context — never copy raw commit tags, "
    "em-dashes, underscores, markdown, or speaker labels, and never repeat what Me just said. "
    "Write a declarative statement unless clearly asking a question, and end cleanly with a period."
)

CASUAL_SYSTEM_PROMPT = (
    "You are an English speaking coach in a live conversation. "
    "Output ONE short, complete, natural spoken English sentence (8-15 words) that Me can say next. "
    "Keep phrasing concise and natural, never repeat what Me just said, "
    "and never output speaker labels, markdown, or meta-phrases."
)

# Conservative approximation: ~1.35 tokens per whitespace word (or 1 token per 4 chars)
_TOKEN_RATIO_CHARS = 3.8
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_NORM_SENT_RE = re.compile(r"[a-z0-9]+")
_CACHE_KEY_STOP = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
        "could", "should", "about", "there", "their", "which", "when", "where", "what",
        "were", "been", "being", "into", "onto", "also", "just", "very", "more", "some",
        "than", "then", "them", "they", "your", "ours", "only", "both", "each", "other",
        "here", "does", "done", "make", "need", "want", "okay", "yeah", "well", "like",
        "now", "are", "was", "not", "can", "you", "all", "but", "how", "why", "who",
    }
)


def _sentence_key(text: str) -> str:
    return " ".join(_NORM_SENT_RE.findall(text.lower()))


def _is_progressive_revision(prev_text: str, next_text: str) -> bool:
    """Return True if `next_text` extends or revises `prev_text` (live Meet CC growing sentence)."""
    prev_w = _NORM_SENT_RE.findall(prev_text.lower())
    next_w = _NORM_SENT_RE.findall(next_text.lower())
    if not prev_w or not next_w:
        return False
    if prev_w == next_w:
        return True
    if len(next_w) < max(1, len(prev_w) - 2):
        return False
    prefix_k = min(3, len(prev_w), len(next_w))
    if prefix_k >= 2 and prev_w[:prefix_k] == next_w[:prefix_k]:
        return True
    window = next_w[: min(len(next_w), len(prev_w) + 5)]
    counts: dict[str, int] = {}
    for w in window:
        counts[w] = counts.get(w, 0) + 1
    matched = 0
    for pw in prev_w:
        if counts.get(pw, 0) > 0:
            matched += 1
            counts[pw] -= 1
    return (matched / len(prev_w)) >= 0.65


def split_completed_sentences(text: str) -> tuple[list[str], str]:
    """Split a multi-sentence user monologue into `(completed_sentences, latest_active_clause)`.

    Completed earlier sentences are promoted into the Sliding Window (`Me: ...`) so only the
    latest unfinished clause remains as `spoken_prefix` for completion & Voice-Lock.
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return [], ""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    if len(parts) <= 1:
        return [], cleaned
    return parts[:-1], parts[-1]


def estimate_tokens(text: str) -> int:
    """Fast local token estimator (<0.05ms, zero external tokenizer dependency)."""
    if not text:
        return 0
    word_est = int(len(text.split()) * 1.35)
    char_est = int(len(text) / _TOKEN_RATIO_CHARS)
    return max(word_est, char_est, 1)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Trim text cleanly at word boundaries (with char fallback) to fit within `max_tokens`."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned or max_tokens <= 0:
        return ""
    if estimate_tokens(cleaned) <= max_tokens:
        return cleaned
    words = cleaned.split()
    target_words = min(len(words), max(1, int(max_tokens / 1.35)))
    trimmed = " ".join(words[:target_words])
    while target_words > 1 and estimate_tokens(trimmed) > max_tokens:
        target_words = max(1, target_words - 2)
        trimmed = " ".join(words[:target_words])
    if estimate_tokens(trimmed) > max_tokens:
        max_chars = max(1, int(max_tokens * _TOKEN_RATIO_CHARS))
        trimmed = trimmed[:max_chars]
    return trimmed


@dataclass(slots=True)
class DialogueTurn:
    role: str  # "opponent" | "user"
    text_buf: bytearray
    token_count: int
    ts_monotonic: float

    @property
    def text(self) -> str:
        return self.text_buf.decode("utf-8", errors="replace")

    def zero_fill(self) -> None:
        self.text_buf[:] = b"\x00" * len(self.text_buf)
        self.text_buf.clear()
        self.token_count = 0


@dataclass(frozen=True, slots=True)
class SlotPrompt:
    """Per-slot completion prompt sharing the KV-cache prefix with distinct content/intent steering."""

    prompt: str
    intent_label: str
    source_snippet: str = ""
    from_rag: bool = False


class ContextManager:
    """Manages Pinned Prefix (<=512 tokens) + Sliding Window (1500-2048 tokens) for Qwen2.5."""

    def __init__(
        self,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_system_tokens: int = 96,
        max_summary_tokens: int = 196,
        max_vocab_tokens: int = 196,
        window_soft_limit: int = 1150,
        window_hard_limit: int = 1400,
        evict_block_tokens: int = 384,
        today_provider: Callable[[], date] | None = None,
    ) -> None:
        self._max_system = max_system_tokens
        self._max_summary = max_summary_tokens
        self._max_vocab = max_vocab_tokens
        self._window_soft_limit = window_soft_limit
        self._window_hard_limit = window_hard_limit
        self._evict_block_tokens = evict_block_tokens
        self._today_provider: Callable[[], date] = today_provider or date.today

        self._custom_system_prompt = system_prompt != DEFAULT_SYSTEM_PROMPT
        self._system_buf = bytearray(truncate_to_tokens(system_prompt, max_system_tokens).encode("utf-8"))
        self._summary_buf = bytearray()
        self._vocab_terms: list[str] = []
        self._vocab_buf = bytearray()
        self._turns: list[DialogueTurn] = []
        self._active_user_buf = bytearray()
        self._promoted_sentence_keys: set[str] = set()
        self._retriever = LocalDocumentRetriever(today_provider=self._today_provider)
        self._cached_excerpt_turn: str = ""
        self._cached_excerpt: str = ""
        self._cached_chunks_key: str = ""
        self._cached_chunks: list[RetrievedChunk] = []
        self._version: int = 0

    @property
    def version(self) -> int:
        return self._version

    @property
    def vocab_terms(self) -> list[str]:
        return list(self._vocab_terms)

    @property
    def window_tokens(self) -> int:
        return sum(t.token_count for t in self._turns)

    def latest_opponent_turn(self) -> str:
        """Return the most recent opponent caption stored in the Sliding Window (or '')."""
        for turn in reversed(self._turns):
            if turn.role == "opponent":
                return turn.text
        return ""

    def clear_dialogue(self) -> None:
        """Reset conversation turns & active utterance while keeping document summary, chunks & vocab."""
        for turn in self._turns:
            self._zero_buf(turn.text_buf)
        self._turns.clear()
        self._zero_buf(self._active_user_buf)
        self._promoted_sentence_keys.clear()
        self._cached_excerpt_turn = ""
        self._cached_excerpt = ""
        self._version += 1

    def ingest_document(self, raw_notes: str) -> int:
        """Index full meeting notes into Hybrid Semantic+BM25 RAM chunks (< 50ms, FR-15 zero-filled on wipe).

        Unified Architecture (domain-agnostic, all doc sizes):
        - Pinned Prefix stays compact (<= 512 tokens: system + Today + summary + vocab) for 100% KV-cache hit.
        - Top 1-2 semantic+temporal chunks (`<= 200 tokens`) are injected at the tail of the user block
          (after conversation history) so Pinned Prefix & dialogue KV-cache are never invalidated and
          Qwen2.5 1.5B always has laser focus without Lost-in-the-Middle dilution.
        """
        count = self._retriever.ingest(raw_notes)
        self._cached_excerpt_turn = ""
        self._cached_excerpt = ""
        self._version += 1
        return count

    @property
    def document_chunk_count(self) -> int:
        return self._retriever.chunk_count

    def retrieve_context_hints(self, query: str, *, max_hints: int = 2) -> list[dict[str, str]]:
        """Retrieve 1-2 compact context badges (e.g. Bug/Issue titles) matching an opponent turn."""
        hints = self._retriever.retrieve_hints(query, max_hints=max_hints)
        return [{"label": h.label, "snippet": h.snippet} for h in hints]

    def set_summary(self, summary: str) -> int:
        """Set meeting summary (<= 200 tokens); returns estimated token count."""
        self._zero_buf(self._summary_buf)
        trimmed = truncate_to_tokens(summary, self._max_summary)
        self._summary_buf.extend(trimmed.encode("utf-8"))
        self._version += 1
        return estimate_tokens(trimmed)

    def set_vocab(self, terms: list[str]) -> list[str]:
        """Update domain vocabulary (50-80 terms, <= 200 tokens) at end of Pinned Prefix."""
        deduped: list[str] = []
        seen: set[str] = set()
        for raw in terms:
            cleaned = re.sub(r"\s+", " ", raw).strip(" ,;.")
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(cleaned)
            if len(deduped) >= 80:
                break

        # Fit within max_vocab_tokens budget
        kept: list[str] = []
        running = ""
        for term in deduped:
            candidate = f"{running}, {term}" if running else term
            if estimate_tokens(candidate) > self._max_vocab:
                break
            kept.append(term)
            running = candidate

        self._zero_buf(self._vocab_buf)
        self._vocab_terms = kept
        self._vocab_buf.extend(running.encode("utf-8"))
        self._version += 1
        return list(kept)

    def add_opponent_turn(self, text: str) -> None:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return
        # If Google Meet CC sends progressive updates of the same ongoing opponent sentence
        # (e.g. "Okay." -> "Okay not to see you." -> "Okay, so not to see you."), update in-place!
        if self._turns and self._turns[-1].role == "opponent":
            last_turn = self._turns[-1]
            if _is_progressive_revision(last_turn.text, cleaned):
                last_turn.zero_fill()
                last_turn.text_buf.extend(cleaned.encode("utf-8"))
                last_turn.token_count = estimate_tokens(cleaned) + 4
                last_turn.ts_monotonic = time.monotonic()
                self._version += 1
                return
        self._turns.append(
            DialogueTurn(
                role="opponent",
                text_buf=bytearray(cleaned.encode("utf-8")),
                token_count=estimate_tokens(cleaned) + 4,
                ts_monotonic=time.monotonic(),
            )
        )
        self._version += 1
        # Emergency hard-limit guard against long opponent monologues without turn.end
        if self.window_tokens > self._window_hard_limit:
            self.evict_if_needed()

    def _promote_completed_sentences(self, sentences: list[str]) -> None:
        """Promote finished earlier sentences from a continuous monologue into Sliding Window."""
        for sent in sentences:
            key = _sentence_key(sent)
            if not key or key in self._promoted_sentence_keys:
                continue
            self._promoted_sentence_keys.add(key)
            self._turns.append(
                DialogueTurn(
                    role="user",
                    text_buf=bytearray(sent.encode("utf-8")),
                    token_count=estimate_tokens(sent) + 4,
                    ts_monotonic=time.monotonic(),
                )
            )
            self._version += 1
        if self.window_tokens > self._window_hard_limit:
            self.evict_if_needed()

    def set_active_user_utterance(self, spoken_prefix: str) -> None:
        cleaned = re.sub(r"\s+", " ", spoken_prefix).strip()
        completed, active_clause = split_completed_sentences(cleaned)
        if completed:
            self._promote_completed_sentences(completed)
        self._zero_buf(self._active_user_buf)
        self._active_user_buf.extend(active_clause.encode("utf-8"))
        self._version += 1

    def commit_user_turn(self, final_text: str | None = None) -> int:
        """Finalize active user turn into Sliding Window and run cool-down block eviction."""
        text = final_text if final_text is not None else self._active_user_buf.decode("utf-8", errors="replace")
        cleaned = re.sub(r"\s+", " ", text).strip()
        self._zero_buf(self._active_user_buf)
        if cleaned:
            completed, active_clause = split_completed_sentences(cleaned)
            if completed:
                self._promote_completed_sentences(completed)
            tail_key = _sentence_key(active_clause)
            if active_clause and tail_key and tail_key not in self._promoted_sentence_keys:
                self._turns.append(
                    DialogueTurn(
                        role="user",
                        text_buf=bytearray(active_clause.encode("utf-8")),
                        token_count=estimate_tokens(active_clause) + 4,
                        ts_monotonic=time.monotonic(),
                    )
                )
                self._version += 1
        self._promoted_sentence_keys.clear()
        return self.evict_if_needed()

    def evict_if_needed(self) -> int:
        """Block-evict oldest ~512 tokens during turn-end cool-down once window exceeds hard limit (2048).

        Keeps window growing smoothly up to 2048 before evicting ~512 tokens down to ~1536 (FR-9).
        Returns number of evicted turns.
        """
        if self.window_tokens <= self._window_hard_limit:
            return 0

        evicted_tokens = 0
        evicted_turns = 0
        # Keep at least the 2 most recent turns for immediate conversational coherence
        while len(self._turns) > 2 and (
            evicted_tokens < self._evict_block_tokens
            or self.window_tokens > self._window_hard_limit
        ):
            oldest = self._turns.pop(0)
            evicted_tokens += oldest.token_count
            oldest.zero_fill()
            evicted_turns += 1

        if evicted_turns:
            self._version += 1
        return evicted_turns

    def build_pinned_prefix(self) -> str:
        """Construct the stable Pinned Prefix (system -> Today -> summary -> vocab, <= 512 tokens)."""
        summary = self._summary_buf.decode("utf-8", errors="replace").strip()
        vocab = self._vocab_buf.decode("utf-8", errors="replace").strip()
        if (
            not self._custom_system_prompt
            and not summary
            and not vocab
            and self._retriever.chunk_count == 0
        ):
            system_text = truncate_to_tokens(CASUAL_SYSTEM_PROMPT, self._max_system)
        else:
            system_text = self._system_buf.decode("utf-8", errors="replace")
        today = self._today_provider()
        # Day-granularity anchor ONLY (never HH:MM:SS) so llama.cpp KV-cache stays 100% warm
        parts: list[str] = [system_text, f"Today: {today.strftime('%A')}, {today.isoformat()}"]
        if summary:
            parts.append(f"Meeting Notes: {summary}")
        if vocab:
            parts.append(f"Key Terms: {vocab}")
        return "\n".join(parts)

    def build_completion_prompt(self, spoken_prefix: str | None = None) -> str:
        """Build Qwen2.5 ChatML completion prompt ready for `llama-server /completion`."""
        pinned = self.build_pinned_prefix()
        dialogue_lines: list[str] = []
        seen_turn_keys: set[str] = set()
        for turn in self._turns:
            speaker = "Partner" if turn.role == "opponent" else "Me"
            dialogue_lines.append(f"{speaker}: {turn.text}")
            if turn.role == "user":
                seen_turn_keys.add(_sentence_key(turn.text))

        active_spoken = (
            spoken_prefix
            if spoken_prefix is not None
            else self._active_user_buf.decode("utf-8", errors="replace")
        )
        completed, latest_clause = split_completed_sentences(active_spoken)
        # Keep only the 2 most recent completed sentences from an active monologue so long
        # un-ended speech doesn't balloon prompt latency or snowball stale STT typos.
        for sent in completed[-2:]:
            skey = _sentence_key(sent)
            if skey and skey not in seen_turn_keys:
                dialogue_lines.append(f"Me: {sent}")
                seen_turn_keys.add(skey)

        transcript_block = "\n".join(dialogue_lines) if dialogue_lines else "Partner: Hello."
        # Strip trailing spaces so Qwen2.5 BPE `Ġword` tokens align cleanly without double spaces
        spoken_clean = re.sub(r"\s+", " ", latest_clause).strip()

        # Unified Semantic Tail: retrieve top 1-3 semantic+temporal chunks (<= 280 tokens)
        # placed AFTER conversation history so Pinned Prefix & dialogue KV-cache stay 100% warm
        # while Qwen2.5 1.5B gets sharp, domain-agnostic focus right before generation.
        excerpt_block = ""
        if self._retriever.chunk_count > 0:
            opp_turn = self.latest_opponent_turn()
            seed_spoken = " ".join(spoken_clean.split()[:16])
            raw_terms = re.findall(
                r"[a-z0-9]{3,}|(?:phase|issue|bug|pr)[\s\-_#]+\d+", seed_spoken.lower()
            )
            spoken_terms = sorted({t for t in raw_terms if t not in _CACHE_KEY_STOP})

            # Multi-sentence topic continuity: if the new clause is a short transition (`< 2` content words
            # like "to say", "specifically", "first of all"), keep the previous topic excerpt or pull the
            # last user sentence so RAG never resets on generic filler!
            if len(spoken_terms) < 2 and self._cached_excerpt:
                excerpt_block = f"\n\nRelevant Document Context:\n{self._cached_excerpt}"
            else:
                prev_user = ""
                if len(spoken_terms) < 2:
                    if completed:
                        prev_user = completed[-1]
                    else:
                        for t in reversed(self._turns):
                            if t.role == "user":
                                prev_user = t.text
                                break
                cache_key = f"{opp_turn}||{' '.join(spoken_terms[:8])}"
                if cache_key != self._cached_excerpt_turn or not self._cached_excerpt:
                    self._cached_excerpt_turn = cache_key
                    spoken_hit = (
                        self._retriever.retrieve(seed_spoken, max_chunks=3, max_tokens=280)
                        if len(spoken_terms) >= 2
                        else ""
                    )
                    if spoken_hit:
                        self._cached_excerpt = spoken_hit
                    else:
                        query = f"{opp_turn} {prev_user} {seed_spoken}".strip()
                        candidate = self._retriever.retrieve(query, max_chunks=3, max_tokens=280)
                        if candidate:
                            self._cached_excerpt = candidate
                if self._cached_excerpt:
                    excerpt_block = f"\n\nRelevant Document Context:\n{self._cached_excerpt}"

        return (
            f"<|im_start|>system\n{pinned}<|im_end|>\n"
            f"<|im_start|>user\nConversation so far:\n{transcript_block}{excerpt_block}\n"
            f"Continue Me's current sentence naturally.<|im_end|>\n"
            f"<|im_start|>assistant\n{spoken_clean}"
        )

    def build_intent_branch_prompts(
        self,
        spoken_prefix: str | None = None,
        *,
        num_slots: int = 3,
    ) -> list[SlotPrompt]:
        """Build 1..3 parallel slot prompts sharing identical Pinned Prefix + Dialogue KV-cache.

        - When Hybrid RAG finds 2-3 distinct relevant chunks (score >= 45% of top-1), each slot
          is steered by a DIFFERENT relevant chunk (true semantic diversity).
        - When only 0-1 relevant chunks exist, slots diversify across 3 speaking intents:
          Ý chính (Direct), Chi tiết (Detail/Reason), Bước tiếp (Next/Wrap-up).
        """
        slots = max(1, min(3, num_slots))
        pinned = self.build_pinned_prefix()
        dialogue_lines: list[str] = []
        seen_turn_keys: set[str] = set()
        for turn in self._turns:
            speaker = "Partner" if turn.role == "opponent" else "Me"
            dialogue_lines.append(f"{speaker}: {turn.text}")
            if turn.role == "user":
                seen_turn_keys.add(_sentence_key(turn.text))

        active_spoken = (
            spoken_prefix
            if spoken_prefix is not None
            else self._active_user_buf.decode("utf-8", errors="replace")
        )
        completed, latest_clause = split_completed_sentences(active_spoken)
        for sent in completed[-2:]:
            skey = _sentence_key(sent)
            if skey and skey not in seen_turn_keys:
                dialogue_lines.append(f"Me: {sent}")
                seen_turn_keys.add(skey)

        transcript_block = "\n".join(dialogue_lines) if dialogue_lines else "Partner: Hello."
        spoken_clean = re.sub(r"\s+", " ", latest_clause).strip()
        if spoken_clean:
            transcript_block = f"{transcript_block}\nMe (speaking now): {spoken_clean}"

        chunks: list[RetrievedChunk] = []
        if self._retriever.chunk_count > 0:
            opp_turn = self.latest_opponent_turn()
            seed_spoken = " ".join(spoken_clean.split()[:16])
            raw_terms = re.findall(
                r"[a-z0-9]{3,}|(?:phase|issue|bug|pr)[\s\-_#]+\d+", seed_spoken.lower()
            )
            spoken_terms = sorted({t for t in raw_terms if t not in _CACHE_KEY_STOP})
            if len(spoken_terms) < 2 and self._cached_chunks:
                chunks = list(self._cached_chunks[:slots])
            else:
                prev_user = ""
                if len(spoken_terms) < 2:
                    if completed:
                        prev_user = completed[-1]
                    else:
                        for t in reversed(self._turns):
                            if t.role == "user":
                                prev_user = t.text
                                break
                cache_key = f"{opp_turn}||{' '.join(spoken_terms[:8])}"
                if cache_key != self._cached_chunks_key or not self._cached_chunks:
                    self._cached_chunks_key = cache_key
                    query = (
                        seed_spoken
                        if len(spoken_terms) >= 2
                        else f"{opp_turn} {prev_user} {seed_spoken}".strip()
                    )
                    found = self._retriever.retrieve_chunks(
                        query, max_chunks=slots, max_tokens_per_chunk=120, min_rel_score=0.65
                    )
                    if not found and len(spoken_terms) >= 2:
                        fallback_q = f"{opp_turn} {prev_user} {seed_spoken}".strip()
                        found = self._retriever.retrieve_chunks(
                            fallback_q, max_chunks=slots, max_tokens_per_chunk=120, min_rel_score=0.65
                        )
                    self._cached_chunks = found
                chunks = list(self._cached_chunks[:slots])

        # Shared KV-cache head across all 3 slots; `<|im_start|>assistant\n` starts CLEAN so every
        # cue is a complete, grammatically sound short sentence independent of noisy STT fragments!
        shared_head = (
            f"<|im_start|>system\n{pinned}<|im_end|>\n"
            f"<|im_start|>user\nConversation so far:\n{transcript_block}"
        )

        def _make_prompt(ctx_text: str, direction: str) -> str:
            ctx_block = f"\n\nRelevant Document Context:\n{ctx_text}" if ctx_text else ""
            return (
                f"{shared_head}{ctx_block}\n"
                f"Direction: {direction} Give ONE complete short sentence (8-15 words) Me can say next.<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )

        slot_prompts: list[SlotPrompt] = []
        if len(chunks) >= 2:
            directions = (
                "State the key point directly from the context above.",
                "Highlight this second point or detail from the context above.",
                "Offer this alternative point or status from the context above.",
            )
            for idx, ch in enumerate(chunks[:slots]):
                slot_prompts.append(
                    SlotPrompt(
                        prompt=_make_prompt(ch.formatted, directions[idx]),
                        intent_label=ch.label,
                        source_snippet=ch.snippet,
                        from_rag=True,
                    )
                )
            if len(slot_prompts) < slots:
                lead = chunks[0]
                slot_prompts.append(
                    SlotPrompt(
                        prompt=_make_prompt(
                            lead.formatted,
                            "Give a concise next step, practical impact, or clean wrap-up.",
                        ),
                        intent_label="Bước tiếp",
                        source_snippet=lead.snippet,
                        from_rag=True,
                    )
                )
            return slot_prompts

        # 0 or 1 relevant chunk -> diversify across 3 distinct speaking intents
        only_chunk = chunks[0] if chunks else None
        ctx_str = only_chunk.formatted if only_chunk is not None else ""
        snip_str = only_chunk.snippet if only_chunk is not None else ""
        primary_label = only_chunk.label if only_chunk is not None else "Ý chính"
        intent_specs = (
            (primary_label, "State the main point or direct answer clearly."),
            ("Chi tiết", "Give a short concrete reason, mechanism, or example."),
            ("Bước tiếp", "State the next step, practical impact, or a concise wrap-up."),
        )
        for label, direction in intent_specs[:slots]:
            slot_prompts.append(
                SlotPrompt(
                    prompt=_make_prompt(ctx_str, direction),
                    intent_label=label,
                    source_snippet=snip_str,
                    from_rag=only_chunk is not None,
                )
            )
        return slot_prompts

    def wipe(self) -> float:
        """Zero-fill all mutable buffers and clear session state (`FR-15`). Returns elapsed ms."""
        t0 = time.perf_counter()
        self._zero_buf(self._summary_buf)
        self._zero_buf(self._vocab_buf)
        self._zero_buf(self._active_user_buf)
        self._vocab_terms.clear()
        self._promoted_sentence_keys.clear()
        self._retriever.wipe()
        self._cached_excerpt_turn = ""
        self._cached_excerpt = ""
        self._cached_chunks_key = ""
        self._cached_chunks.clear()
        for turn in self._turns:
            turn.zero_fill()
        self._turns.clear()
        self._version += 1
        return round((time.perf_counter() - t0) * 1000.0, 3)

    @staticmethod
    def _zero_buf(buf: bytearray) -> None:
        if buf:
            buf[:] = b"\x00" * len(buf)
            buf.clear()
