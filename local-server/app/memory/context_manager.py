"""Pinned Prefix + Sliding Window prompt manager with GraphRAG & zero-fill teardown (FR-6, FR-9, FR-15).

Layout optimized for llama.cpp KV-cache reuse (`qwen2.5-3b-instruct-q4_k_m`, `-c 6144 -np 3` -> 2048 tok/slot):
1. Pinned Prefix (<= 512 tokens total — immutable during session):
   - System instructions (<= 128 tokens)
   - Day-granularity Today anchor
   - Meeting summary / background notes (<= 196 tokens)
   - Core Key Terms (<= 15 from KnowledgeGraph or <= 80 manual terms, <= 160 tokens) placed LAST
2. Two-Tier Dialogue Memory:
   - Earlier Conversation Digest (<= 240 tokens, swapped atomically at TURN_END or idle Partner boundary)
   - Recent Verbatim Turns (`window_soft=750`, `window_hard=900`, `evict_block=256`, 8 recent turns)
3. Unified `shared_head` (95%+ KV-cache hit across all 3 GPU slots):
   - Pinned Prefix + Running Digest + Recent Verbatim Turns + SINGLE Active 1-hop Subgraph (<= 220 tokens)
     + filler-stripped `Me (speaking now)`
   - Per-slot role suffix (~25-30 tokens) is the ONLY difference across Slot 0 (`Tiếp ý`),
     Slot 1 (`Mở rộng`), and Slot 2 (`Bước tiếp`).
4. Zero-retention teardown (`wipe()`):
   - Overwrites mutable `bytearray` buffers with `0x00`, zero-fills embedding matrices, wipes
     `KnowledgeGraph` / `GraphRetriever` / `LocalDocumentRetriever`, and bumps `_session_epoch`.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from app.knowledge.doc_retriever import LocalDocumentRetriever, RetrievedChunk
from app.knowledge.graph_retriever import GraphRetriever, RetrievedSubgraph
from app.knowledge.knowledge_graph import KnowledgeGraph
from app.stt.stage_router import STAGE_META, VALID_STAGES
from app.stt.turn_classifier import strip_fillers

# Step 2B two-tier memory constants: keep 8 recent verbatim turns in KV-cache,
# compress batches of 4 older turns into Running Digest in the background.
RECENT_VERBATIM_TURNS = 8
DIGEST_BATCH_TURNS = 4
MAX_DIGEST_TOKENS = 240
MAX_SETTLED_LEDGER_TOKENS = 80
MAX_SUBGRAPH_TOKENS = 150

DEFAULT_SYSTEM_PROMPT = (
    "You are Me talking live to a colleague in a meeting. "
    "Output 1 short, natural spoken English sentence (8-16 words) that flows smoothly from what you just said, "
    "using ONLY the facts in Next point. Use natural pronouns (it/this/they) instead of repeating the product name; "
    "never invent tools or numbers, never write slide bullets, and never reply as a chatbot."
)

CASUAL_SYSTEM_PROMPT = (
    "You are Me talking live to a colleague in a meeting. "
    "Output 1 short, natural spoken English sentence (8-16 words) that flows smoothly from what you just said. "
    "Keep it conversational and direct; never use chatbot replies, markdown, or repeat what you just said."
)

_TERMINAL_SENTENCE_RE = re.compile(r"[.!?][\"')\]]*$")
_MID_SENTENCE_TAIL_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "to", "for", "of", "with", "in", "on", "at", "by", "from", "into",
        "about", "through", "over", "under", "between", "and", "but", "or",
        "nor", "so", "yet", "that", "which", "who", "whom", "whose",
        "because", "while", "when", "where", "if", "as", "than", "like",
        "using", "via", "such", "very", "really", "just", "also", "can",
        "will", "would", "should", "could", "may", "might", "must",
        "have", "has", "had", "do", "does", "did", "our", "my", "your",
        "its", "their", "this", "these", "those",
    }
)

# Stage-specific 3-slot role specs aligned with Pillar 1 & STAGE_META (shared_head stays byte-identical).
_STAGE_SLOT_DIRECTIVES: dict[str, tuple[tuple[str, str], tuple[str, str], tuple[str, str]]] = {
    "present": (
        (
            STAGE_META["present"]["slot_labels"][0],
            "Deliver the core point directly with a concrete reason",
        ),
        (
            STAGE_META["present"]["slot_labels"][1],
            "Deepen how it works with one concrete mechanism or workflow detail",
        ),
        (
            STAGE_META["present"]["slot_labels"][2],
            "Add a related angle or practical benefit for Partner",
        ),
    ),
    "qa": (
        (
            STAGE_META["qa"]["slot_labels"][0],
            "Answer Partner's question directly and clearly",
        ),
        (
            STAGE_META["qa"]["slot_labels"][1],
            "Back it up with concrete evidence, metric, or reason",
        ),
        (
            STAGE_META["qa"]["slot_labels"][2],
            "Add a brief clarifying check to confirm Partner's exact need",
        ),
    ),
    "negotiate": (
        (
            STAGE_META["negotiate"]["slot_labels"][0],
            "Stabilize calmly and anchor on core value or ROI (no fabricated numbers)",
        ),
        (
            STAGE_META["negotiate"]["slot_labels"][1],
            "Offer a conditional trade-off strictly within documented boundaries",
        ),
        (
            STAGE_META["negotiate"]["slot_labels"][2],
            "Propose a safe controlled compromise or alternative grounded in documented terms",
        ),
    ),
    "close": (
        (
            STAGE_META["close"]["slot_labels"][0],
            "Recap the settled agreements accurately",
        ),
        (
            STAGE_META["close"]["slot_labels"][1],
            "Confirm the concrete next action step",
        ),
        (
            STAGE_META["close"]["slot_labels"][2],
            "Confirm the target timeline, owner, or follow-up date",
        ),
    ),
}

_LEGACY_ROLE_LABELS: tuple[str, str, str] = ("Tiếp ý", "Mở rộng", "Bước tiếp")

# Conservative approximation: ~1.35 tokens per whitespace word (or 1 token per 3.8 chars)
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
    latest unfinished clause remains as `spoken_prefix`.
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


def _truncate_multiline_to_tokens(text: str, max_tokens: int) -> str:
    """Trim bullet-list text line-by-line within `max_tokens`, preserving `\\n` boundaries."""
    if not text or max_tokens <= 0:
        return ""
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    kept: list[str] = []
    for line in lines:
        candidate = "\n".join([*kept, line]) if kept else line
        if estimate_tokens(candidate) <= max_tokens:
            kept.append(line)
            continue
        if not kept:
            trimmed_first = truncate_to_tokens(line, max_tokens)
            if trimmed_first:
                kept.append(trimmed_first)
        else:
            remaining = max_tokens - estimate_tokens("\n".join(kept)) - 2
            if remaining >= 8:
                partial = truncate_to_tokens(line, remaining)
                if partial:
                    kept.append(partial)
        break
    return "\n".join(kept)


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
    """Per-slot prompt sharing the unified `shared_head` KV-cache with distinct role steering."""

    prompt: str
    intent_label: str
    source_snippet: str = ""
    from_rag: bool = False
    slot_tail: str = ""
    shared_head: str = ""


class ContextManager:
    """Manages Pinned Prefix (<=512 tok), 2-tier Dialogue Memory, and GraphRAG `shared_head` for Qwen2.5-3B."""

    def __init__(
        self,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_system_tokens: int = 128,
        max_summary_tokens: int = 196,
        max_vocab_tokens: int = 160,
        window_soft_limit: int = 750,
        window_hard_limit: int = 900,
        evict_block_tokens: int = 256,
        today_provider: Callable[[], date] | None = None,
        event_bus: Any | None = None,
    ) -> None:
        self._max_system = max_system_tokens
        self._max_summary = max_summary_tokens
        self._max_vocab = max_vocab_tokens
        self._window_soft_limit = window_soft_limit
        self._window_hard_limit = window_hard_limit
        self._evict_block_tokens = evict_block_tokens
        self._today_provider: Callable[[], date] = today_provider or date.today
        self._event_bus = event_bus

        self._custom_system_prompt = system_prompt != DEFAULT_SYSTEM_PROMPT
        self._system_buf = bytearray(truncate_to_tokens(system_prompt, max_system_tokens).encode("utf-8"))
        self._summary_buf = bytearray()
        self._vocab_terms: list[str] = []
        self._vocab_buf = bytearray()
        self._turns: list[DialogueTurn] = []
        self._full_transcript: list[DialogueTurn] = []
        self._active_digest_buf = bytearray()
        self._pending_digest_buf = bytearray()
        self._pending_digest_until_idx: int = 0
        self._pending_digest_source: str = "local_fallback"
        self._pending_digest_latency_ms: float = 0.0
        self._pending_digest_backoff_s: float = 0.0
        self._compressed_turn_count: int = 0
        self._active_user_buf = bytearray()
        self._promoted_sentence_keys: set[str] = set()
        self._retriever = LocalDocumentRetriever(today_provider=self._today_provider)
        self._graph_retriever = GraphRetriever(
            embedder=self._retriever._embedder, event_bus=event_bus
        )
        self._last_seed_node_id: str = ""
        self._last_subgraph_formatted: str = ""
        self._last_subgraph: RetrievedSubgraph | None = None
        self._frozen_subgraph: RetrievedSubgraph | None = None
        self._frozen_subgraph_valid: bool = False
        self._frozen_query_has_topic: bool = False
        self._active_settled_ledger_buf = bytearray()
        self._last_silence_gate: dict[str, Any] | None = None
        self._cached_excerpt_turn: str = ""
        self._cached_excerpt: str = ""
        self._cached_chunks_key: str = ""
        self._cached_chunks: list[RetrievedChunk] = []
        self._version: int = 0
        self._session_epoch: int = 0

    @property
    def version(self) -> int:
        return self._version

    @property
    def session_epoch(self) -> int:
        return self._session_epoch

    @property
    def vocab_terms(self) -> list[str]:
        return list(self._vocab_terms)

    @property
    def window_tokens(self) -> int:
        return sum(t.token_count for t in self._turns)

    @property
    def full_transcript_count(self) -> int:
        return len(self._full_transcript)

    @property
    def active_user_utterance(self) -> str:
        return self._active_user_buf.decode("utf-8", errors="replace").strip()

    @property
    def active_digest(self) -> str:
        return self._active_digest_buf.decode("utf-8", errors="replace").strip()

    @property
    def has_pending_digest(self) -> bool:
        return bool(self._pending_digest_buf) and self._pending_digest_until_idx > self._compressed_turn_count

    @property
    def has_knowledge_graph(self) -> bool:
        return self._graph_retriever.has_graph

    @property
    def graph_node_count(self) -> int:
        return self._graph_retriever.node_count

    @property
    def graph_embed_ms(self) -> float:
        return self._graph_retriever.last_embed_ms

    @property
    def graph_embed_backend(self) -> str:
        return self._graph_retriever.last_embed_backend

    @property
    def last_retrieval_ms(self) -> float:
        trace = self._graph_retriever.last_retrieval_trace
        return float(trace.get("retrieval_ms", 0.0)) if isinstance(trace, dict) else 0.0

    @property
    def last_subgraph(self) -> RetrievedSubgraph | None:
        return self._last_subgraph

    @property
    def last_silence_gate(self) -> dict[str, Any] | None:
        return dict(self._last_silence_gate) if self._last_silence_gate is not None else None

    @property
    def active_settled_ledger(self) -> str:
        return self._active_settled_ledger_buf.decode("utf-8", errors="replace").strip()

    def unfreeze_subgraph(self) -> None:
        """Unfreeze Tier 3 Active Subgraph at a TURN_END or idle Partner boundary."""
        self._frozen_subgraph = None
        self._frozen_subgraph_valid = False
        self._frozen_query_has_topic = False

    def _refresh_settled_ledger_locked(self) -> None:
        """Refresh Tier 1 `change:final` settled ledger (call ONLY at TURN_END or idle Partner boundary)."""
        self._zero_buf(self._active_settled_ledger_buf)
        if self._graph_retriever.has_graph:
            ledger = self._graph_retriever.get_settled_ledger(max_tokens=MAX_SETTLED_LEDGER_TOKENS)
            if ledger:
                self._active_settled_ledger_buf.extend(ledger.encode("utf-8"))

    def has_active_gap(self) -> bool:
        return self._graph_retriever.has_active_gap()

    def has_settled_final(self) -> bool:
        return self._graph_retriever.has_settled_final()

    def get_graph_summary_for_delta(self, *, max_chars: int = 1600) -> str:
        return self._graph_retriever.get_graph_summary_for_delta(max_chars=max_chars)

    def queue_pending_graph_delta(
        self,
        delta: dict[str, Any] | None,
        *,
        expected_epoch: int | None = None,
    ) -> bool:
        """Queue a Phase-2 live graph delta for atomic TURN_END merge (with FR-15 epoch fencing)."""
        if expected_epoch is not None and expected_epoch != self._session_epoch:
            return False
        return self._graph_retriever.queue_pending_delta(
            delta, expected_epoch=expected_epoch if expected_epoch is not None else self._session_epoch
        )

    def apply_pending_graph_delta(
        self,
        *,
        turn_id: int | None = None,
        applied_at_turn_end: bool = True,
    ) -> dict[str, Any]:
        """Atomically merge queued Phase-2 graph deltas at TURN_END / idle Partner boundary."""
        if not self._graph_retriever.has_pending_delta:
            return {"applied": False, "operations_applied": 0}
        summary = self._graph_retriever.apply_pending_delta(
            turn_id=turn_id,
            current_epoch=self._session_epoch,
            applied_at_turn_end=applied_at_turn_end,
        )
        if summary.get("applied"):
            self._refresh_settled_ledger_locked()
            self.unfreeze_subgraph()
            self._version += 1
        return summary

    def set_knowledge_graph(self, graph: KnowledgeGraph) -> int:
        """Ingest a pre-meeting `KnowledgeGraph` into `GraphRetriever` and update core Key Terms."""
        count = self._graph_retriever.ingest(graph)
        self._last_seed_node_id = ""
        self._last_subgraph = None
        self._last_silence_gate = None
        self.unfreeze_subgraph()
        self._refresh_settled_ledger_locked()
        if count > 0:
            core_terms = graph.select_core_terms(15)
            if core_terms:
                self.set_vocab(core_terms)
        self._version += 1
        return count

    def mark_spoken_covered(
        self,
        text: str,
        *,
        is_turn_end: bool = False,
        turn_id: int | None = None,
    ) -> list[str]:
        """Mark spoken facts as covered in `GraphRetriever` (`< 2ms`); bumps `mention_count` at `TURN_END`."""
        if not self._graph_retriever.has_graph:
            return []
        return self._graph_retriever.mark_covered(text, is_turn_end=is_turn_end, turn_id=turn_id)

    def get_digest_batch(self) -> tuple[str, list[tuple[str, str]], int] | None:
        """Return `(active_digest, oldest_batch_turns, end_full_idx)` when a background compression is due."""
        if self.has_pending_digest:
            return None
        excess = len(self._turns) - RECENT_VERBATIM_TURNS
        if excess < DIGEST_BATCH_TURNS:
            return None
        batch_count = DIGEST_BATCH_TURNS
        batch = [(t.role, t.text) for t in self._turns[:batch_count]]
        end_full_idx = self._compressed_turn_count + batch_count
        return self.active_digest, batch, end_full_idx

    def stage_pending_digest(
        self,
        text: str,
        compressed_until_idx: int,
        *,
        expected_epoch: int | None = None,
        source: str = "local_fallback",
        latency_ms: float = 0.0,
        rate_limited_backoff_s: float = 0.0,
        turn_id: int | None = None,
    ) -> bool:
        """Stage a background-compressed digest safely without disturbing active KV-cache.

        Rejects stale post-wipe/post-reset tasks when `expected_epoch != self._session_epoch` (`FR-15`)
        and preserves `\\n` bullet formatting within `MAX_DIGEST_TOKENS`.
        """
        if expected_epoch is not None and expected_epoch != self._session_epoch:
            return False
        if compressed_until_idx <= self._compressed_turn_count:
            return False
        trimmed = _truncate_multiline_to_tokens(text, MAX_DIGEST_TOKENS)
        if not trimmed:
            return False
        prev_digest = self.active_digest
        self._zero_buf(self._pending_digest_buf)
        self._pending_digest_buf.extend(trimmed.encode("utf-8"))
        self._pending_digest_until_idx = compressed_until_idx
        self._pending_digest_source = source
        self._pending_digest_latency_ms = float(latency_ms)
        self._pending_digest_backoff_s = float(rate_limited_backoff_s)
        if self._event_bus is not None:
            self._event_bus.emit(
                "digest.updated",
                {
                    "session_epoch": self._session_epoch,
                    "source": source,
                    "latency_ms": round(float(latency_ms), 2),
                    "rate_limited_backoff_s": round(float(rate_limited_backoff_s), 2),
                    "compressed_until_idx": compressed_until_idx,
                    "previous_digest": prev_digest,
                    "new_digest": trimmed,
                    "applied_immediately": False,
                    "queued_until_turn_end": True,
                },
                turn_id=turn_id,
            )
        return True

    def apply_pending_digest_if_ready(self, *, turn_id: int | None = None) -> bool:
        """Atomically swap `pending_digest` into `active_digest` and trim compressed turns.

        Call ONLY at a `TURN_END` or idle `Partner` turn boundary to protect llama.cpp KV-cache.
        """
        if not self.has_pending_digest:
            return False
        drop_count = self._pending_digest_until_idx - self._compressed_turn_count
        drop_count = min(drop_count, max(0, len(self._turns) - RECENT_VERBATIM_TURNS))
        if drop_count <= 0:
            self._zero_buf(self._pending_digest_buf)
            self._pending_digest_until_idx = 0
            return False

        prev_digest = self.active_digest
        new_digest = self._pending_digest_buf.decode("utf-8", errors="replace").strip()
        target_idx = self._pending_digest_until_idx
        source = self._pending_digest_source
        latency_ms = self._pending_digest_latency_ms
        backoff_s = self._pending_digest_backoff_s

        self._zero_buf(self._active_digest_buf)
        self._active_digest_buf.extend(self._pending_digest_buf)
        self._zero_buf(self._pending_digest_buf)

        for _ in range(drop_count):
            oldest = self._turns.pop(0)
            oldest.zero_fill()
        self._compressed_turn_count += drop_count
        self._pending_digest_until_idx = 0
        self._refresh_settled_ledger_locked()
        self._version += 1

        if self._event_bus is not None:
            self._event_bus.emit(
                "digest.updated",
                {
                    "session_epoch": self._session_epoch,
                    "source": source,
                    "latency_ms": round(float(latency_ms), 2),
                    "rate_limited_backoff_s": round(float(backoff_s), 2),
                    "compressed_until_idx": target_idx,
                    "previous_digest": prev_digest,
                    "new_digest": new_digest,
                    "applied_immediately": True,
                    "queued_until_turn_end": False,
                },
                turn_id=turn_id,
            )
            self.emit_memory_snapshot(turn_id=turn_id)
        return True

    def get_memory_snapshot(
        self,
        *,
        spoken_prefix: str | None = None,
        subgraph_text: str | None = None,
        slot_tail_tokens: int = 32,
        n_predict: int = 40,
        limit: int = 2048,
        turn_id: int | None = None,
    ) -> dict[str, Any]:
        """Compute exact token breakdown vs the 2048/slot KV-cache ceiling."""
        pinned_tok = estimate_tokens(self.build_pinned_prefix())
        digest_tok = estimate_tokens(self.active_digest) + estimate_tokens(
            self.active_settled_ledger
        )
        recent_tok = self.window_tokens
        sub_txt = self._last_subgraph_formatted if subgraph_text is None else subgraph_text
        subgraph_tok = estimate_tokens(sub_txt) if sub_txt else 0
        raw_spoken = (
            spoken_prefix
            if spoken_prefix is not None
            else self._active_user_buf.decode("utf-8", errors="replace")
        )
        spoken_clean = re.sub(r"\s+", " ", strip_fillers(raw_spoken)).strip()
        spoken_tok = estimate_tokens(spoken_clean) if spoken_clean else 0
        total = (
            pinned_tok
            + digest_tok
            + recent_tok
            + subgraph_tok
            + spoken_tok
            + int(slot_tail_tokens)
            + int(n_predict)
        )
        return {
            "turn_id": turn_id,
            "session_epoch": self._session_epoch,
            "full_transcript_count": len(self._full_transcript),
            "recent_turns_count": len(self._turns),
            "compressed_turn_count": self._compressed_turn_count,
            "token_budget": {
                "pinned": pinned_tok,
                "digest": digest_tok,
                "recent_turns": recent_tok,
                "subgraph": subgraph_tok,
                "spoken_prefix": spoken_tok,
                "slot_tail": int(slot_tail_tokens),
                "n_predict": int(n_predict),
                "total": total,
                "limit": int(limit),
            },
        }

    def emit_memory_snapshot(
        self,
        *,
        turn_id: int | None = None,
        spoken_prefix: str | None = None,
        subgraph_text: str | None = None,
        slot_tail_tokens: int = 32,
        n_predict: int = 40,
        limit: int = 2048,
    ) -> dict[str, Any]:
        snap = self.get_memory_snapshot(
            spoken_prefix=spoken_prefix,
            subgraph_text=subgraph_text,
            slot_tail_tokens=slot_tail_tokens,
            n_predict=n_predict,
            limit=limit,
            turn_id=turn_id,
        )
        if self._event_bus is not None:
            self._event_bus.emit("memory.snapshot", snap, turn_id=turn_id)
        return snap

    def latest_opponent_turn(self) -> str:
        """Return the most recent opponent caption stored in the Sliding Window (or '')."""
        for turn in reversed(self._turns):
            if turn.role == "opponent":
                return turn.text
        return ""

    def latest_user_turn(self) -> str:
        """Return the most recent committed user (`Me:`) turn in the Sliding Window (or '')."""
        for turn in reversed(self._turns):
            if turn.role == "user":
                return turn.text
        return ""

    def clear_dialogue(self) -> None:
        """Reset conversation turns, transcript, digest & coverage while keeping notes, graph & vocab."""
        self._session_epoch += 1
        for turn in self._turns:
            self._zero_buf(turn.text_buf)
        self._turns.clear()
        for turn in self._full_transcript:
            self._zero_buf(turn.text_buf)
        self._full_transcript.clear()
        self._zero_buf(self._active_digest_buf)
        self._zero_buf(self._pending_digest_buf)
        self._pending_digest_until_idx = 0
        self._compressed_turn_count = 0
        self._zero_buf(self._active_user_buf)
        self._zero_buf(self._active_settled_ledger_buf)
        self._promoted_sentence_keys.clear()
        self._last_seed_node_id = ""
        self._last_subgraph = None
        self._last_subgraph_formatted = ""
        self._last_silence_gate = None
        self.unfreeze_subgraph()
        self._cached_excerpt_turn = ""
        self._cached_excerpt = ""
        self._cached_chunks_key = ""
        self._cached_chunks.clear()
        if self._graph_retriever.graph is not None:
            for node in self._graph_retriever.graph.nodes:
                node.mention_count = 0
                for fact in node.facts:
                    fact.covered = False
        self._version += 1

    def ingest_document(self, raw_notes: str) -> int:
        """Index full meeting notes into Hybrid Semantic+BM25 RAM chunks (< 50ms, FR-15 zero-filled on wipe)."""
        count = self._retriever.ingest(raw_notes)
        self._cached_excerpt_turn = ""
        self._cached_excerpt = ""
        self._cached_chunks_key = ""
        self._cached_chunks.clear()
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
        """Set meeting summary (<= 196 tokens); returns estimated token count."""
        self._zero_buf(self._summary_buf)
        trimmed = truncate_to_tokens(summary, self._max_summary)
        self._summary_buf.extend(trimmed.encode("utf-8"))
        self._version += 1
        return estimate_tokens(trimmed)

    def set_vocab(self, terms: list[str]) -> list[str]:
        """Update domain vocabulary (<= 80 terms, <= 160 tokens) at end of Pinned Prefix."""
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

    def add_opponent_turn(self, text: str, turn_id: int | None = None) -> None:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return
        # Progressive updates of the same ongoing opponent sentence update in-place
        if self._turns and self._turns[-1].role == "opponent":
            last_turn = self._turns[-1]
            if _is_progressive_revision(last_turn.text, cleaned):
                last_turn.zero_fill()
                last_turn.text_buf.extend(cleaned.encode("utf-8"))
                last_turn.token_count = estimate_tokens(cleaned) + 4
                last_turn.ts_monotonic = time.monotonic()
                if self._full_transcript and self._full_transcript[-1].role == "opponent":
                    ft = self._full_transcript[-1]
                    ft.zero_fill()
                    ft.text_buf.extend(cleaned.encode("utf-8"))
                    ft.token_count = estimate_tokens(cleaned) + 4
                    ft.ts_monotonic = time.monotonic()
                self._version += 1
                return
        now = time.monotonic()
        tok = estimate_tokens(cleaned) + 4
        self._turns.append(
            DialogueTurn(
                role="opponent",
                text_buf=bytearray(cleaned.encode("utf-8")),
                token_count=tok,
                ts_monotonic=now,
            )
        )
        self._full_transcript.append(
            DialogueTurn(
                role="opponent",
                text_buf=bytearray(cleaned.encode("utf-8")),
                token_count=tok,
                ts_monotonic=now,
            )
        )
        self._version += 1
        # Safe KV-cache swap boundary when user is idle (listening to Partner)
        if not self._active_user_buf:
            self.apply_pending_digest_if_ready(turn_id=turn_id)
            self.apply_pending_graph_delta(turn_id=turn_id, applied_at_turn_end=False)
            self.unfreeze_subgraph()
        # Emergency hard-limit guard against long opponent monologues without turn.end
        if self.window_tokens > self._window_hard_limit:
            self.evict_if_needed(turn_id=turn_id)

    def _append_user_turn(self, text: str) -> None:
        cleaned = strip_fillers(text) or re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return
        # Guard against repeated turn commits when live STT keeps carrying an earlier turn's prefix
        new_key = _sentence_key(cleaned)
        recent_user_turns = [t for t in self._turns[-4:] if t.role == "user"]
        for prev in reversed(recent_user_turns):
            prev_text = prev.text.strip()
            prev_key = _sentence_key(prev_text)
            if new_key and prev_key and new_key == prev_key:
                return
            if prev_text and cleaned.lower().startswith(prev_text.lower()):
                suffix = cleaned[len(prev_text) :].strip(" ,;-")
                if not suffix:
                    return
                cleaned = suffix
                new_key = _sentence_key(cleaned)
                break
        now = time.monotonic()
        tok = estimate_tokens(cleaned) + 4
        self._turns.append(
            DialogueTurn(
                role="user",
                text_buf=bytearray(cleaned.encode("utf-8")),
                token_count=tok,
                ts_monotonic=now,
            )
        )
        self._full_transcript.append(
            DialogueTurn(
                role="user",
                text_buf=bytearray(cleaned.encode("utf-8")),
                token_count=tok,
                ts_monotonic=now,
            )
        )
        self._version += 1

    def _promote_completed_sentences(
        self, sentences: list[str], *, turn_id: int | None = None
    ) -> None:
        """Promote finished earlier sentences from a continuous monologue into Sliding Window."""
        for sent in sentences:
            key = _sentence_key(sent)
            if not key or key in self._promoted_sentence_keys:
                continue
            self._promoted_sentence_keys.add(key)
            self._append_user_turn(sent)
        if self.window_tokens > self._window_hard_limit:
            self.evict_if_needed(turn_id=turn_id)

    def set_active_user_utterance(self, spoken_prefix: str) -> None:
        cleaned = re.sub(r"\s+", " ", strip_fillers(spoken_prefix)).strip()
        completed, active_clause = split_completed_sentences(cleaned)
        if completed:
            self._promote_completed_sentences(completed)
        self._zero_buf(self._active_user_buf)
        self._active_user_buf.extend(active_clause.encode("utf-8"))
        self._version += 1

    def commit_user_turn(
        self,
        final_text: str | None = None,
        *,
        turn_id: int | None = None,
    ) -> int:
        """Finalize active user turn, apply any pending Running Digest swap at TURN_END, and evict."""
        text = final_text if final_text is not None else self._active_user_buf.decode("utf-8", errors="replace")
        cleaned = re.sub(r"\s+", " ", strip_fillers(text)).strip()
        self._zero_buf(self._active_user_buf)
        if cleaned:
            completed, active_clause = split_completed_sentences(cleaned)
            if completed:
                self._promote_completed_sentences(completed, turn_id=turn_id)
            tail_key = _sentence_key(active_clause)
            if active_clause and tail_key and tail_key not in self._promoted_sentence_keys:
                self._append_user_turn(active_clause)
        self._promoted_sentence_keys.clear()
        self.apply_pending_digest_if_ready(turn_id=turn_id)
        self.apply_pending_graph_delta(turn_id=turn_id, applied_at_turn_end=True)
        self.unfreeze_subgraph()
        evicted = self.evict_if_needed(turn_id=turn_id)
        if self._event_bus is not None:
            self.emit_memory_snapshot(turn_id=turn_id)
        return evicted

    def evict_if_needed(self, *, turn_id: int | None = None) -> int:
        """Block-evict oldest ~256 tokens once window exceeds `window_hard_limit` (900 tok default).

        Advances `_compressed_turn_count` by the evicted count so `get_digest_batch()` and
        `apply_pending_digest_if_ready()` never drift out of sync with `_turns`.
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
            self._compressed_turn_count += evicted_turns
            if self._pending_digest_until_idx <= self._compressed_turn_count:
                self._zero_buf(self._pending_digest_buf)
                self._pending_digest_until_idx = 0
            self._version += 1
            if self._event_bus is not None:
                self._event_bus.emit(
                    "memory.evicted",
                    {
                        "evicted_count": evicted_turns,
                        "evicted_tokens": evicted_tokens,
                        "new_recent_tokens": self.window_tokens,
                    },
                    turn_id=turn_id,
                )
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
            and not self._graph_retriever.has_graph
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

    def _prepare_dialogue_and_spoken(
        self, spoken_prefix: str | None
    ) -> tuple[str, list[str], str]:
        """Build recent dialogue block and clean filler-stripped `spoken_prefix`."""
        dialogue_lines: list[str] = []
        seen_turn_keys: set[str] = set()
        for turn in self._turns:
            speaker = "Partner" if turn.role == "opponent" else "Me"
            dialogue_lines.append(f"{speaker}: {turn.text}")
            if turn.role == "user":
                seen_turn_keys.add(_sentence_key(turn.text))

        raw_spoken = (
            spoken_prefix
            if spoken_prefix is not None
            else self._active_user_buf.decode("utf-8", errors="replace")
        )
        clean_active = strip_fillers(raw_spoken)
        completed, latest_clause = split_completed_sentences(clean_active)
        for sent in completed[-2:]:
            skey = _sentence_key(sent)
            if skey and skey not in seen_turn_keys:
                dialogue_lines.append(f"Me: {sent}")
                seen_turn_keys.add(skey)

        # Never inject a fake `"Partner: Hello."` placeholder (avoids 51% LCP drop on Turn 1).
        transcript_block = "\n".join(dialogue_lines)
        spoken_clean = re.sub(r"\s+", " ", latest_clause).strip()
        return transcript_block, completed, spoken_clean

    def _retrieve_fallback_chunks(
        self,
        spoken_clean: str,
        completed: list[str],
        *,
        max_chunks: int = 2,
    ) -> list[RetrievedChunk]:
        """Fallback chunk retrieval when no KnowledgeGraph is loaded or graph has 0 nodes."""
        if self._retriever.chunk_count == 0:
            return []
        opp_turn = self.latest_opponent_turn()
        seed_spoken = " ".join(spoken_clean.split()[:16])
        raw_terms = re.findall(
            r"[a-z0-9]{3,}|(?:phase|issue|bug|pr)[\s\-_#]+\d+", seed_spoken.lower()
        )
        spoken_terms = sorted({t for t in raw_terms if t not in _CACHE_KEY_STOP})
        if len(spoken_terms) < 2 and self._cached_chunks:
            return list(self._cached_chunks[:max_chunks])

        prev_user = ""
        if len(spoken_terms) < 2:
            if completed:
                prev_user = completed[-1]
            else:
                prev_user = self.latest_user_turn()

        cache_key = f"{opp_turn}||{' '.join(spoken_terms[:8])}"
        if cache_key != self._cached_chunks_key or not self._cached_chunks:
            self._cached_chunks_key = cache_key
            query = (
                seed_spoken
                if len(spoken_terms) >= 2
                else f"{opp_turn} {prev_user} {seed_spoken}".strip()
            )
            found = self._retriever.retrieve_chunks(
                query, max_chunks=max_chunks, max_tokens_per_chunk=105, min_rel_score=0.55
            )
            if not found and len(spoken_terms) >= 2:
                fallback_q = f"{opp_turn} {prev_user} {seed_spoken}".strip()
                found = self._retriever.retrieve_chunks(
                    fallback_q, max_chunks=max_chunks, max_tokens_per_chunk=105, min_rel_score=0.55
                )
            self._cached_chunks = found
        return list(self._cached_chunks[:max_chunks])

    @staticmethod
    def _detect_utterance_mode(spoken_clean: str) -> str:
        """Return `'mid_sentence'` if Me paused mid-clause, else `'next_thought'`.

        Live STT engines (e.g., Gemini Live) frequently omit trailing periods on
        already-complete sentences. Treat clauses with >= 9 words that do not end
        on a connector/article/preposition/auxiliary as `'next_thought'` so Qwen
        generates a fresh next sentence instead of emitting a lone `'.'`.
        """
        text = (spoken_clean or "").strip()
        if not text:
            return "next_thought"
        if _TERMINAL_SENTENCE_RE.search(text):
            return "next_thought"
        if text.endswith((",", ";", ":", "-", "—")):
            return "mid_sentence"
        words = [w.strip(".,!?;:\"'()-").lower() for w in text.split() if w.strip(".,!?;:\"'()-")]
        if len(words) >= 9 and words[-1] not in _MID_SENTENCE_TAIL_WORDS:
            return "next_thought"
        return "mid_sentence"

    @staticmethod
    def _compact_anchor(anchor: str, *, max_words: int = 16, max_chars: int = 110) -> str:
        cleaned = re.sub(r"\s+", " ", (anchor or "")).strip(" -*•\t\"'")
        if not cleaned:
            return ""
        words = cleaned.split()
        if len(words) > max_words:
            cleaned = " ".join(words[:max_words]).rstrip(",;:-")
        if len(cleaned) > max_chars:
            cleaned = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-")
        return cleaned

    def _build_shared_head_internal(
        self,
        spoken_prefix: str | None = None,
        *,
        turn_id: int | None = None,
        emit_retrieval: bool = True,
        freeze_tier3: bool = True,
        stage: str | None = None,
    ) -> tuple[str, RetrievedSubgraph | None, list[RetrievedChunk], str]:
        """Assemble volatility-ordered 5-tier `shared_head` (byte-identical across all 3 slots):

        - Tier 0 (Immutable): Pinned Prefix (System + Today + Notes + Core Terms)
        - Tier 1 (Slow swap at TURN_END): Running Digest + Settled Agreements (`change:final` ledger)
        - Tier 2 (Append-only): Recent Verbatim Turns (no fake `Partner: Hello.` placeholder)
        - Tier 3 (Turn-Frozen <= 150 tok): Active Subgraph (plain natural text, frozen mid-turn)
        - Tier 4 (Ephemeral tail): `Me (speaking now)` (+ per-slot `Direction` appended by caller)
        """
        pinned = self.build_pinned_prefix()
        transcript_block, completed, spoken_clean = self._prepare_dialogue_and_spoken(spoken_prefix)

        # Tier 1: Running Digest + change:final Settled Agreements (swapped ONLY at TURN_END)
        tier1_parts: list[str] = []
        digest_text = self.active_digest
        if digest_text:
            tier1_parts.append(f"Earlier Conversation Digest:\n{digest_text}")
        settled_ledger = self.active_settled_ledger
        if settled_ledger:
            tier1_parts.append(f"Settled Agreements:\n{settled_ledger}")
        tier1_block = ("\n\n".join(tier1_parts) + "\n\n") if tier1_parts else ""

        subgraph: RetrievedSubgraph | None = None
        fallback_chunks: list[RetrievedChunk] = []
        context_block = ""
        graph_query = ""

        if self._graph_retriever.has_graph:
            opp_turn = self.latest_opponent_turn()
            prev_user = completed[-1] if completed else self.latest_user_turn()
            spoken_terms: list[str] = []
            if spoken_clean:
                raw_terms = re.findall(r"[a-z0-9]{3,}", spoken_clean.lower())
                spoken_terms = [t for t in raw_terms if t not in _CACHE_KEY_STOP]
                if len(spoken_terms) >= 2 or self._last_seed_node_id:
                    graph_query = spoken_clean
                else:
                    graph_query = f"{opp_turn} {prev_user} {spoken_clean}".strip()
            else:
                # Proactive reply to partner's utterance: query ONLY `opp_turn` when present
                # so prior-turn `prev_user` never contaminates out-of-doc Pure Silence checks.
                graph_query = opp_turn if opp_turn else prev_user

            can_reuse_frozen = (
                freeze_tier3
                and self._frozen_subgraph_valid
                and self._frozen_subgraph is not None
                and bool(spoken_clean)
                and self._frozen_query_has_topic
                and not emit_retrieval
            )
            if can_reuse_frozen:
                subgraph = self._frozen_subgraph
            else:
                fresh = self._graph_retriever.retrieve_subgraph(
                    graph_query,
                    prev_seed_id=self._last_seed_node_id,
                    max_neighbors=2,
                    max_tokens=MAX_SUBGRAPH_TOKENS,
                    turn_id=turn_id,
                    emit_event=emit_retrieval,
                    stage=stage,
                )
                if (
                    freeze_tier3
                    and self._frozen_subgraph_valid
                    and self._frozen_subgraph is not None
                    and fresh is not None
                    and not fresh.out_of_doc
                    and fresh.seed_node_id == self._frozen_subgraph.seed_node_id
                    and bool(spoken_clean)
                ):
                    # Preserve exact frozen Tier 3 bytes for KV-cache hit while updating metadata/anchors
                    subgraph = RetrievedSubgraph(
                        seed_node_id=fresh.seed_node_id,
                        seed_title=fresh.seed_title,
                        neighbor_ids=fresh.neighbor_ids,
                        formatted=self._frozen_subgraph.formatted,
                        seed_unsaid_fact=fresh.seed_unsaid_fact,
                        neighbor_hints=fresh.neighbor_hints,
                        active_terms=fresh.active_terms,
                        source_labels=fresh.source_labels,
                        seed_node_type=fresh.seed_node_type,
                        slot_anchors=fresh.slot_anchors,
                        max_cosine=fresh.max_cosine,
                        max_relevance=fresh.max_relevance,
                        top_bm25=fresh.top_bm25,
                        embed_backend=fresh.embed_backend,
                        used_topic_inertia=fresh.used_topic_inertia,
                        out_of_doc=fresh.out_of_doc,
                        confidence=fresh.confidence,
                        has_active_gap=fresh.has_active_gap,
                        has_settled_final=fresh.has_settled_final,
                        active_gap_pairs=fresh.active_gap_pairs,
                    )
                else:
                    subgraph = fresh
                    if (
                        freeze_tier3
                        and fresh is not None
                        and not fresh.out_of_doc
                        and bool(spoken_clean)
                    ):
                        self._frozen_subgraph = fresh
                        self._frozen_subgraph_valid = True
                        self._frozen_query_has_topic = len(spoken_terms) >= 2

            self._last_subgraph = subgraph
            if subgraph is not None and not subgraph.out_of_doc:
                self._last_seed_node_id = subgraph.seed_node_id
                self._last_subgraph_formatted = subgraph.formatted or ""
                if subgraph.formatted:
                    context_block = f"\n\nActive Knowledge Context:\n{subgraph.formatted}"
            else:
                self._last_subgraph_formatted = ""
        elif self._retriever.chunk_count > 0:
            self._last_subgraph = None
            fallback_chunks = self._retrieve_fallback_chunks(spoken_clean, completed, max_chunks=2)
            if fallback_chunks:
                combined = _truncate_multiline_to_tokens(
                    "\n".join(ch.formatted for ch in fallback_chunks if ch.formatted),
                    MAX_SUBGRAPH_TOKENS,
                )
                self._last_subgraph_formatted = combined
                if combined:
                    context_block = f"\n\nRelevant Document Context:\n{combined}"
            else:
                self._last_subgraph_formatted = ""
        else:
            self._last_subgraph = None
            self._last_subgraph_formatted = ""

        # Tier 2: append-only conversation history (empty header stays constant until Turn 1 appends).
        # Note: `Me (speaking now)` is seeded right after `<|im_start|>assistant\n` in `slot_tail`
        # so the Instruct model continues in Me's own voice (never replying to Me as Partner/assistant)
        # AND `shared_head` stays 100% immutable across mid-turn STT deltas for maximum KV-cache hit.
        convo_block = f"Conversation so far:\n{transcript_block}" if transcript_block else "Conversation so far:"
        shared_head = (
            f"<|im_start|>system\n{pinned}<|im_end|>\n"
            f"<|im_start|>user\n{tier1_block}{convo_block}"
            f"{context_block}"
        )
        return shared_head, subgraph, fallback_chunks, graph_query

    def build_shared_head(
        self,
        spoken_prefix: str | None = None,
        *,
        turn_id: int | None = None,
        emit_retrieval: bool = True,
        stage: str | None = None,
    ) -> tuple[str, RetrievedSubgraph | None]:
        """Build the unified 5-tier `shared_head` prompt prefix + active 1-hop `RetrievedSubgraph`.

        Contains Tier 0 Pinned Prefix + Tier 1 Running Digest & Settled Ledger + Tier 2 Recent
        Verbatim Turns + Tier 3 Turn-Frozen Active 1-hop Subgraph (`<= 150 tok`) + Tier 4
        `Me (speaking now)`. Used directly by background prefill and `build_intent_branch_prompts()`.
        """
        shared_head, subgraph, _, _ = self._build_shared_head_internal(
            spoken_prefix, turn_id=turn_id, emit_retrieval=emit_retrieval, stage=stage
        )
        return shared_head, subgraph

    def build_intent_branch_prompts(
        self,
        spoken_prefix: str | None = None,
        *,
        num_slots: int = 3,
        turn_id: int | None = None,
        n_predict: int = 40,
        stage: str | None = None,
        utterance_mode: str | None = None,
        emit_silence_event: bool = True,
        emit_retrieval: bool = True,
    ) -> list[SlotPrompt]:
        """Build 0..3 parallel slot prompts sharing the exact `shared_head` KV-cache prefix.

        - **Pure Silence Gate**: When a KnowledgeGraph is loaded and retrieval reports
          `out_of_doc=True`, emits `silence.gate` and returns `[]` (0 branches) so
          `BranchEngine` abstains cleanly without fabricating answers.
        - **Stage-Adaptive Roles**: When `stage` (`present|qa|negotiate|close`) is provided,
          tailors all 3 slot labels & directions to the active meeting stage while keeping
          `shared_head` 100% byte-identical across slots. Passing `stage=None` preserves
          legacy role labels (`Tiếp ý`, `Mở rộng`, `Bước tiếp`) for backward compatibility.
        - **Per-Slot Anchors & Utterance Mode**: Injects each slot's grounded anchor from
          `subgraph.slot_anchors` and `mid_sentence` vs `next_thought` continuation rule
          inside the compact `Direction:` tail.
        """
        slots = max(1, min(3, num_slots))
        shared_head, subgraph, fallback_chunks, graph_query = self._build_shared_head_internal(
            spoken_prefix, turn_id=turn_id, emit_retrieval=emit_retrieval, stage=stage
        )

        # Pure Silence Gate: abstain (0 slot prompts) when graph is loaded and query is out-of-doc
        if self._graph_retriever.has_graph and subgraph is not None and subgraph.out_of_doc:
            silence_payload: dict[str, Any] = {
                "turn_id": turn_id,
                "abstained": True,
                "reason": "out_of_doc",
                "embed_backend": subgraph.embed_backend,
                "top_cosine": round(float(subgraph.max_cosine), 4),
                "top_bm25": round(float(subgraph.top_bm25), 4),
                "topic_inertia_active": bool(subgraph.used_topic_inertia),
                "query": graph_query,
            }
            self._last_silence_gate = silence_payload
            if self._event_bus is not None and emit_silence_event:
                self._event_bus.emit("silence.gate", silence_payload, turn_id=turn_id)
            return []

        if self._graph_retriever.has_graph and subgraph is not None:
            self._last_silence_gate = {
                "turn_id": turn_id,
                "abstained": False,
                "reason": "in_doc",
                "embed_backend": subgraph.embed_backend,
                "top_cosine": round(float(subgraph.max_cosine), 4),
                "top_bm25": round(float(subgraph.top_bm25), 4),
                "topic_inertia_active": bool(subgraph.used_topic_inertia),
                "query": graph_query,
            }
        else:
            self._last_silence_gate = None

        raw_spoken = (
            spoken_prefix
            if spoken_prefix is not None
            else self._active_user_buf.decode("utf-8", errors="replace")
        )
        spoken_clean = re.sub(r"\s+", " ", strip_fillers(raw_spoken)).strip()
        completed_sents, latest_clause = split_completed_sentences(spoken_clean)
        latest_clause = re.sub(r"\s+", " ", latest_clause).strip()
        just_said = (
            latest_clause
            or (completed_sents[-1] if completed_sents else "")
            or self.latest_user_turn()
        )
        just_said_compact = self._compact_anchor(just_said, max_words=18, max_chars=120)
        mode = utterance_mode or self._detect_utterance_mode(latest_clause)
        mode_lead = (
            "Finish Me's exact sentence naturally without repeating the opener."
            if mode == "mid_sentence"
            else "Say the next spoken sentence aloud as Me, flowing naturally from what you just said."
        )
        # CRITICAL for Qwen2.5 BPE & EOS behavior:
        # 1. ONLY seed `latest_clause` after `<|im_start|>assistant\n` when `mode == "mid_sentence"`.
        #    When `mode == "next_thought"` (`latest_clause` already ends with `.` / `!` / `?`),
        #    seeding a finished sentence makes Qwen2.5-3B think the 1-sentence instruction is
        #    already satisfied and immediately emit `<|im_end|>` (predicted_n=1, empty output!).
        # 2. NEVER append a trailing ASCII space here — English word tokens carry their own
        #    leading space (" It", " We"); a trailing space biases sampling toward bare digits.
        assistant_seed = latest_clause if (mode == "mid_sentence" and latest_clause) else ""

        def _make_tail(direction: str) -> str:
            return f"\n{direction}<|im_end|>\n<|im_start|>assistant\n{assistant_seed}"

        def _make_prompt(direction: str) -> str:
            return f"{shared_head}{_make_tail(direction)}"

        has_context = subgraph is not None or bool(fallback_chunks)

        # Resolve per-slot grounded anchors (Layer 3)
        anchors: list[str] = ["", "", ""]
        if subgraph is not None:
            raw_anchors = [a for a in (subgraph.slot_anchors or []) if a and a.strip()]
            seed_snip = subgraph.seed_unsaid_fact or subgraph.seed_title
            nbr_snip_1 = subgraph.neighbor_hints[0] if subgraph.neighbor_hints else seed_snip
            nbr_snip_2 = (
                subgraph.neighbor_hints[1]
                if len(subgraph.neighbor_hints) > 1
                else nbr_snip_1
            )
            fallback_anchors = [seed_snip, nbr_snip_1, nbr_snip_2]
            for i in range(3):
                anchors[i] = raw_anchors[i] if i < len(raw_anchors) else fallback_anchors[i]
        elif fallback_chunks:
            snip_0 = fallback_chunks[0].snippet
            snip_1 = fallback_chunks[1].snippet if len(fallback_chunks) > 1 else snip_0
            anchors = [snip_0, snip_1, snip_0]

        resolved_stage = stage if (stage in VALID_STAGES) else "present"
        stage_directives = _STAGE_SLOT_DIRECTIVES[resolved_stage]
        use_legacy_labels = stage is None

        role_specs: list[tuple[str, str, str]] = []
        for idx in range(slots):
            stage_label, stage_goal = stage_directives[min(idx, len(stage_directives) - 1)]
            label = _LEGACY_ROLE_LABELS[idx] if use_legacy_labels else stage_label
            anchor_full = anchors[idx]
            anchor_compact = self._compact_anchor(anchor_full)
            if anchor_compact:
                if mode == "mid_sentence":
                    direction = (
                        f"Next point: \"{anchor_compact}\"\n"
                        f"Direction: Finish Me's current sentence naturally (6-12 words) using only Next point."
                    )
                else:
                    just_said_line = f"Just said: \"{just_said_compact}\"\n" if just_said_compact else ""
                    direction = (
                        f"{just_said_line}"
                        f"Next point: \"{anchor_compact}\"\n"
                        f"Direction: Continue speaking naturally in 1 short spoken sentence (8-16 words) covering Next point."
                    )
            else:
                just_said_line = f"Just said: \"{just_said_compact}\"\n" if (mode != "mid_sentence" and just_said_compact) else ""
                direction = f"{just_said_line}Direction: {mode_lead} {stage_goal} (1 short spoken sentence, 8-16 words)."
            role_specs.append((label, direction, anchor_full))

        built = [
            SlotPrompt(
                prompt=_make_prompt(direction),
                intent_label=label,
                source_snippet=snippet,
                from_rag=has_context,
                slot_tail=_make_tail(direction),
                shared_head=shared_head,
            )
            for label, direction, snippet in role_specs[:slots]
        ]
        if self._event_bus is not None:
            max_tail_tok = max((estimate_tokens(sp.slot_tail) for sp in built), default=32)
            self.emit_memory_snapshot(
                turn_id=turn_id,
                spoken_prefix=spoken_prefix,
                subgraph_text=self._last_subgraph_formatted,
                slot_tail_tokens=max_tail_tok,
                n_predict=n_predict,
            )
        return built

    def build_completion_prompt(self, spoken_prefix: str | None = None) -> str:
        """Deprecated legacy ChatML completion prompt retained for backward compatibility with tests."""
        pinned = self.build_pinned_prefix()
        transcript_block, completed, spoken_clean = self._prepare_dialogue_and_spoken(spoken_prefix)
        digest_text = self.active_digest
        digest_block = f"Earlier Conversation Digest:\n{digest_text}\n\n" if digest_text else ""

        excerpt_block = ""
        if self._retriever.chunk_count > 0:
            opp_turn = self.latest_opponent_turn()
            seed_spoken = " ".join(spoken_clean.split()[:16])
            raw_terms = re.findall(
                r"[a-z0-9]{3,}|(?:phase|issue|bug|pr)[\s\-_#]+\d+", seed_spoken.lower()
            )
            spoken_terms = sorted({t for t in raw_terms if t not in _CACHE_KEY_STOP})

            if len(spoken_terms) < 2 and self._cached_excerpt:
                excerpt_block = f"\n\nRelevant Document Context:\n{self._cached_excerpt}"
            else:
                prev_user = ""
                if len(spoken_terms) < 2:
                    prev_user = completed[-1] if completed else self.latest_user_turn()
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
            f"<|im_start|>user\n{digest_block}Conversation so far:\n{transcript_block}{excerpt_block}\n"
            f"Continue Me's current sentence naturally.<|im_end|>\n"
            f"<|im_start|>assistant\n{spoken_clean}"
        )

    def wipe(self) -> float:
        """Zero-fill all mutable buffers, wipe GraphRAG/RAG state & bump `_session_epoch` (`FR-15`)."""
        t0 = time.perf_counter()
        self._session_epoch += 1
        self._zero_buf(self._summary_buf)
        self._zero_buf(self._vocab_buf)
        self._zero_buf(self._active_user_buf)
        self._zero_buf(self._active_digest_buf)
        self._zero_buf(self._pending_digest_buf)
        self._zero_buf(self._active_settled_ledger_buf)
        self._pending_digest_until_idx = 0
        self._compressed_turn_count = 0
        self._vocab_terms.clear()
        self._promoted_sentence_keys.clear()
        self._graph_retriever.wipe()
        self._retriever.wipe()
        self._last_seed_node_id = ""
        self._last_subgraph = None
        self._last_subgraph_formatted = ""
        self._last_silence_gate = None
        self.unfreeze_subgraph()
        self._cached_excerpt_turn = ""
        self._cached_excerpt = ""
        self._cached_chunks_key = ""
        self._cached_chunks.clear()
        for turn in self._turns:
            turn.zero_fill()
        self._turns.clear()
        for turn in self._full_transcript:
            turn.zero_fill()
        self._full_transcript.clear()
        self._version += 1
        return round((time.perf_counter() - t0) * 1000.0, 3)

    @staticmethod
    def _zero_buf(buf: bytearray) -> None:
        if buf:
            buf[:] = b"\x00" * len(buf)
            buf.clear()
