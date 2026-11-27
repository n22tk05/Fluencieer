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
from dataclasses import dataclass

DEFAULT_SYSTEM_PROMPT = (
    "You are a live English teleprompter completing the speaker's exact next words in a meeting. "
    "Continue naturally from the speaker's unfinished sentence using only verified meeting facts. "
    "Never invent names, dates, numbers, or symptoms. Keep replies concise and speakable."
)

# Conservative approximation: ~1.35 tokens per whitespace word (or 1 token per 4 chars)
_TOKEN_RATIO_CHARS = 3.8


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


class ContextManager:
    """Manages Pinned Prefix (<=512 tokens) + Sliding Window (1500-2048 tokens) for Qwen2.5."""

    def __init__(
        self,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_system_tokens: int = 96,
        max_summary_tokens: int = 196,
        max_vocab_tokens: int = 196,
        window_soft_limit: int = 1500,
        window_hard_limit: int = 2048,
        evict_block_tokens: int = 512,
    ) -> None:
        self._max_system = max_system_tokens
        self._max_summary = max_summary_tokens
        self._max_vocab = max_vocab_tokens
        self._window_soft_limit = window_soft_limit
        self._window_hard_limit = window_hard_limit
        self._evict_block_tokens = evict_block_tokens

        self._system_buf = bytearray(truncate_to_tokens(system_prompt, max_system_tokens).encode("utf-8"))
        self._summary_buf = bytearray()
        self._vocab_terms: list[str] = []
        self._vocab_buf = bytearray()
        self._turns: list[DialogueTurn] = []
        self._active_user_buf = bytearray()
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

    def set_active_user_utterance(self, spoken_prefix: str) -> None:
        cleaned = re.sub(r"\s+", " ", spoken_prefix).strip()
        self._zero_buf(self._active_user_buf)
        self._active_user_buf.extend(cleaned.encode("utf-8"))
        self._version += 1

    def commit_user_turn(self, final_text: str | None = None) -> int:
        """Finalize active user turn into Sliding Window and run cool-down block eviction."""
        text = final_text if final_text is not None else self._active_user_buf.decode("utf-8", errors="replace")
        cleaned = re.sub(r"\s+", " ", text).strip()
        self._zero_buf(self._active_user_buf)
        if cleaned:
            self._turns.append(
                DialogueTurn(
                    role="user",
                    text_buf=bytearray(cleaned.encode("utf-8")),
                    token_count=estimate_tokens(cleaned) + 4,
                    ts_monotonic=time.monotonic(),
                )
            )
            self._version += 1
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
        """Construct the stable Pinned Prefix (system -> summary -> vocab)."""
        parts: list[str] = [self._system_buf.decode("utf-8", errors="replace")]
        summary = self._summary_buf.decode("utf-8", errors="replace").strip()
        if summary:
            parts.append(f"Meeting Notes: {summary}")
        vocab = self._vocab_buf.decode("utf-8", errors="replace").strip()
        if vocab:
            parts.append(f"Key Terms: {vocab}")
        return "\n".join(parts)

    def build_completion_prompt(self, spoken_prefix: str | None = None) -> str:
        """Build Qwen2.5 ChatML completion prompt ready for `llama-server /completion`."""
        pinned = self.build_pinned_prefix()
        dialogue_lines: list[str] = []
        for turn in self._turns:
            speaker = "Partner" if turn.role == "opponent" else "Me"
            dialogue_lines.append(f"{speaker}: {turn.text}")

        transcript_block = "\n".join(dialogue_lines) if dialogue_lines else "Partner: Hello."
        active_spoken = (
            spoken_prefix
            if spoken_prefix is not None
            else self._active_user_buf.decode("utf-8", errors="replace")
        )
        # Strip trailing spaces so Qwen2.5 BPE `Ġword` tokens align cleanly without double spaces
        spoken_clean = re.sub(r"\s+", " ", active_spoken).strip()

        return (
            f"<|im_start|>system\n{pinned}<|im_end|>\n"
            f"<|im_start|>user\nConversation so far:\n{transcript_block}\n"
            f"Continue Me's current sentence naturally.<|im_end|>\n"
            f"<|im_start|>assistant\n{spoken_clean}"
        )

    def wipe(self) -> float:
        """Zero-fill all mutable buffers and clear session state (`FR-15`). Returns elapsed ms."""
        t0 = time.perf_counter()
        self._zero_buf(self._summary_buf)
        self._zero_buf(self._vocab_buf)
        self._zero_buf(self._active_user_buf)
        self._vocab_terms.clear()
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
