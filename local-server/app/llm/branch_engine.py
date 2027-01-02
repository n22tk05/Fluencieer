"""Low-latency async 3-slot Intent-Guided Branch Engine (FR-6, FR-7).

Architecture:
1. Coalesced 3-slot parallel background prefill (`n_predict=0, cache_prompt=True`) over
   the unified `shared_head` so all 3 KV slots stay warm before pause-trigger fires.
2. Persistent `httpx.AsyncClient` keep-alive pool (`max_keepalive_connections=6`).
3. Parallel 3-branch continuity generation (`_run_intent_generation`) targeting 1 complete
   human spoken thought (1-2 short natural sentences, `n_predict=40`) with distinct slot
   temperatures `(0.20, 0.28, 0.30)`, zero serial `n_probs` probing, and Pure Silence Gate
   support (`slot_prompts=[]` -> `abstained=True`, zero GPU work).
4. Streaming SSE with early partial relay, 1-token EOS grace check (prevents premature TCP
   abort from throwing away llama-server `timings.cache_n` and dirtying slot KV), CJK guard,
   spoken-prefix anti-repetition guard (novelty ratio > 0.65 rejection), inter-branch
   deduplication, and instant `aclose()` on cancel.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from app.llm.clean_cut import (
    CLAUSE_BREAK_WORDS,
    STOP_WORDS,
    _is_near_duplicate,
    _norm_no_articles,
    clean_complete_sentence,
    contains_cjk,
    content_word_set,
    is_speakable,
    pairwise_max_overlap,
    strip_unmatched_parens,
)
from app.memory.context_manager import SlotPrompt
from app.core.diagnostics import DiagnosticsBuffer
from app.llm.gloss_trie import GlossTrie
from app.core.runtime_log import log_event

DEFAULT_N_PREDICT = 32
MAX_SPOKEN_WORDS = 18
MAX_SPOKEN_SENTENCES = 1
SLOT_TEMPERATURES: tuple[float, ...] = (0.20, 0.24, 0.28)
SPOKEN_OVERLAP_REJECT_THRESHOLD = 0.65
RECENT_OFFERED_OVERLAP_REJECT_THRESHOLD = 0.75
STOP_SEQUENCES = ["\n", "<|im_end|>"]

_NORM_CONTENT_RE = re.compile(r"[a-z0-9]+")
_COMPLETED_SENTENCE_BREAK_RE = re.compile(r"(?:\.(?!\d)|[?!])(?:\s+|$)")


def _normalized_content_words(text: str) -> set[str]:
    """Extract hyphen-split lowercase content words (len >= 3, excluding stop words)."""
    return {
        w
        for w in _NORM_CONTENT_RE.findall((text or "").lower())
        if len(w) >= 3 and w not in STOP_WORDS
    }


def _spoken_overlap_ratio(candidate: str, reference: str) -> float:
    """Compute fraction of candidate content words overlapping `reference` (`0.0..1.0`)."""
    if not candidate or not reference:
        return 0.0
    branch_cw = _normalized_content_words(candidate)
    ref_cw = _normalized_content_words(reference)
    if len(branch_cw) < 2 or not ref_cw:
        return 0.0
    return len(branch_cw & ref_cw) / len(branch_cw)


def _exceeds_spoken_repetition(candidate: str, reference: str) -> bool:
    """Return True if >65% of candidate's content words merely echo `reference`.

    Uses `len(branch_cw & ref_cw) / len(branch_cw)` (branch novelty ratio) rather than
    `min(len(ref), len(branch))` so rich 18-word continuations echoing a 3-word prefix
    are preserved while parrot-echo branches are rejected.
    """
    return _spoken_overlap_ratio(candidate, reference) > SPOKEN_OVERLAP_REJECT_THRESHOLD


@dataclass(frozen=True, slots=True)
class BranchOption:
    id: int
    en: str
    gloss: str
    speakable: bool
    speak_reason: str
    is_ending: bool = False
    intent_label: str = ""
    source_snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "en": self.en,
            "gloss": self.gloss,
            "speakable": self.speakable,
            "speak_reason": self.speak_reason,
            "is_ending": self.is_ending,
            "intent_label": self.intent_label,
            "source_snippet": self.source_snippet,
        }


@dataclass(frozen=True, slots=True)
class BranchGenerationResult:
    request_id: str
    mode: str
    branches: list[BranchOption]
    topk_ms: float
    decode_ms: float
    total_ms: float
    max_overlap: float
    cancelled: bool = False
    turn_complete: bool = False
    abstained: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "mode": self.mode,
            "branches": [b.to_dict() for b in self.branches],
            "topk_ms": self.topk_ms,
            "decode_ms": self.decode_ms,
            "total_ms": self.total_ms,
            "max_overlap": self.max_overlap,
            "cancelled": self.cancelled,
            "turn_complete": self.turn_complete,
            "abstained": self.abstained,
        }


PartialBranchCallback = Callable[[str, int, str], Awaitable[None]]


class BranchEngine:
    """Async 3-slot parallel branching engine with quality/novelty guards and instant cancel."""

    def __init__(
        self,
        client_provider: Callable[[], httpx.AsyncClient],
        gloss_trie: GlossTrie,
        diagnostics: DiagnosticsBuffer,
        *,
        num_slots: int = 3,
        n_predict: int = DEFAULT_N_PREDICT,
        prefill_debounce_s: float = 0.70,
        event_bus: Any | None = None,
    ) -> None:
        self._get_client = client_provider
        self._gloss = gloss_trie
        self._diagnostics = diagnostics
        self._event_bus = event_bus
        self._num_slots = max(1, num_slots)
        self._n_predict = max(6, n_predict)
        self._prefill_debounce_s = prefill_debounce_s

        self._active_gen_task: asyncio.Task[Any] | None = None
        self._active_request_id: str | None = None
        self._prefill_task: asyncio.Task[None] | None = None
        self._prefill_http_active: bool = False
        self._queued_prefill: tuple[str, int | None] | None = None
        # Store only SHA-256 digest (never plaintext transcript) for FR-15 zero-retention
        self._last_prefilled_hash: bytes | None = None
        self._last_prefilled_head_hash_hex: str = ""
        self._last_prefill_ms: float = 0.0
        self._current_turn_id: int | None = None

    def set_turn_id(self, turn_id: int | None) -> None:
        self._current_turn_id = turn_id

    def reset_state(self) -> None:
        """Clear cached prefill digest on session teardown (`FR-15`)."""
        self._last_prefilled_hash = None
        self._last_prefilled_head_hash_hex = ""
        self._last_prefill_ms = 0.0
        self._current_turn_id = None
        self._queued_prefill = None
        self._prefill_http_active = False

    def schedule_background_prefill(self, prompt: str, *, turn_id: int | None = None) -> None:
        """Debounced 3-slot parallel `n_predict=0` background prefill to keep KV warm."""
        if not prompt:
            return
        # Never contend with an active hot-path generation on slots 0..2
        if self._active_gen_task is not None and not self._active_gen_task.done():
            return
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        if digest == self._last_prefilled_hash:
            return
        effective_tid = turn_id if turn_id is not None else self._current_turn_id
        # If HTTP prefill is already executing on GPU, queue the latest prompt instead of
        # aborting the in-flight TCP sockets mid-prefill (which dirties llama-server slots).
        if self._prefill_http_active and self._prefill_task is not None and not self._prefill_task.done():
            self._queued_prefill = (prompt, effective_tid)
            return
        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
        self._queued_prefill = None
        self._prefill_task = asyncio.create_task(
            self._debounced_prefill(prompt, turn_id=effective_tid), name="branch-bg-prefill"
        )

    async def _debounced_prefill(self, prompt: str, *, turn_id: int | None = None) -> None:
        cur_prompt = prompt
        cur_tid = turn_id
        try:
            while cur_prompt:
                if self._prefill_debounce_s > 0:
                    await asyncio.sleep(self._prefill_debounce_s)
                if self._active_gen_task is not None and not self._active_gen_task.done():
                    return
                self._prefill_http_active = True
                try:
                    await self.prefill_all_slots(cur_prompt, turn_id=cur_tid)
                finally:
                    self._prefill_http_active = False
                queued = self._queued_prefill
                self._queued_prefill = None
                if queued is None:
                    break
                next_prompt, next_tid = queued
                next_digest = hashlib.sha256(next_prompt.encode("utf-8")).digest()
                if next_digest == self._last_prefilled_hash:
                    break
                cur_prompt, cur_tid = next_prompt, next_tid
        except asyncio.CancelledError:
            self._prefill_http_active = False
            self._queued_prefill = None
            return
        except Exception:
            self._prefill_http_active = False
            self._queued_prefill = None
            self._diagnostics.record("BG_PREFILL_FAILED", error_code="PREFILL_ERROR")

    async def prefill_all_slots(self, prompt: str, *, turn_id: int | None = None) -> float:
        """Warm KV cache across all slots `0..num_slots-1` in parallel (`n_predict=0`)."""
        t0 = time.perf_counter()
        client = self._get_client()

        async def _warm_slot(slot_id: int) -> tuple[int, int, int]:
            resp = await client.post(
                "/completion",
                json={
                    "prompt": prompt,
                    "n_predict": 0,
                    "cache_prompt": True,
                    "id_slot": slot_id,
                    "stream": False,
                },
                timeout=10.0,
            )
            resp.raise_for_status()
            try:
                body = resp.json()
                if isinstance(body, dict):
                    timings = body.get("timings") if isinstance(body.get("timings"), dict) else {}
                    cache_n = int(timings.get("cache_n", body.get("tokens_cached", 0)) or 0)
                    prompt_n = int(timings.get("prompt_n", body.get("tokens_evaluated", 0)) or 0)
                    return slot_id, cache_n, prompt_n
            except Exception:
                pass
            return slot_id, 0, 0

        slot_stats = await asyncio.gather(*(_warm_slot(sid) for sid in range(self._num_slots)))
        digest = hashlib.sha256(prompt.encode("utf-8"))
        self._last_prefilled_hash = digest.digest()
        head_hash_hex = digest.hexdigest()[:16]
        self._last_prefilled_head_hash_hex = head_hash_hex
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._last_prefill_ms = elapsed_ms
        self._diagnostics.record("BG_PREFILL_OK", ttft_ms=elapsed_ms)
        min_cache_n = min((c for _, c, _ in slot_stats), default=0)
        max_prompt_n = max((p for _, _, p in slot_stats), default=0)
        log_event(
            "INFER/PREFILL",
            "warmed KV cache",
            slots=self._num_slots,
            min_cache_n=min_cache_n,
            max_prompt_n=max_prompt_n,
            prefill_ms=elapsed_ms,
        )

        if self._event_bus is not None:
            registered_hash = self._event_bus.register_prompt_head(prompt, turn_id=turn_id)
            cache_n = max((c for _, c, _ in slot_stats), default=0)
            prompt_n = max_prompt_n
            self._event_bus.emit(
                "prefill.done",
                {
                    "turn_id": turn_id,
                    "shared_head_hash": registered_hash,
                    "prefill_ms": elapsed_ms,
                    "cache_n": cache_n,
                    "min_cache_n": min_cache_n,
                    "prompt_n": prompt_n,
                    "per_slot": [
                        {"slot_id": sid, "cache_n": c, "prompt_n": p}
                        for sid, c, p in slot_stats
                    ],
                },
                turn_id=turn_id,
            )
        return elapsed_ms

    async def cancel_active(self) -> float:
        """Cancel any in-flight generation and background prefill immediately."""
        t0 = time.perf_counter()
        cancelled_any = False
        self._queued_prefill = None

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            try:
                await self._prefill_task
            except (asyncio.CancelledError, Exception):
                pass
            self._prefill_task = None
            self._prefill_http_active = False

        if self._active_gen_task is not None and not self._active_gen_task.done():
            cancelled_any = True
            self._active_gen_task.cancel()
            try:
                await self._active_gen_task
            except (asyncio.CancelledError, Exception):
                pass
            self._active_gen_task = None
            self._active_request_id = None

        abort_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if cancelled_any:
            self._diagnostics.record("BRANCH_GEN_ABORTED", abort_ms=abort_ms)
        return abort_ms

    async def summarize_notes_local(
        self,
        raw_notes: str,
        *,
        max_tokens: int = 180,
    ) -> str | None:
        """One-time PREP summarization via local Qwen2.5-3B (0 bytes leave 127.0.0.1).

        Produces a factual summary explaining mechanisms/decisions/numbers instead of bare
        section titles. Returns None on error/timeout so caller falls back to TF-IDF extractor.
        """
        cleaned = re.sub(r"\s+", " ", raw_notes).strip()
        if len(cleaned.split()) < 25:
            return None

        doc_excerpt = " ".join(cleaned.split()[:900])
        prompt = (
            "<|im_start|>system\n"
            "Summarize the meeting document into concise factual bullet points for a live speaker. "
            "Include concrete definitions, mechanisms, numbers, decisions, and steps. "
            "Never list bare headings without explaining them. Keep under 150 words.<|im_end|>\n"
            f"<|im_start|>user\nDocument:\n{doc_excerpt}\n\nConcise factual summary:<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        t0 = time.perf_counter()
        try:
            client = self._get_client()
            resp = await client.post(
                "/completion",
                json={
                    "prompt": prompt,
                    "n_predict": max_tokens,
                    "temperature": 0.15,
                    "stream": False,
                    "cache_prompt": False,
                    "id_slot": 0,
                    "stop": ["<|im_end|>"],
                },
                timeout=8.0,
            )
            resp.raise_for_status()
            raw_out = str(resp.json().get("content") or "").strip()
            if not raw_out or contains_cjk(raw_out):
                return None
            summary = re.sub(r"\s+", " ", raw_out).strip()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log_event(
                "INFER/SUMMARY",
                "local LLM prep summary generated",
                chars=len(summary),
                elapsed_ms=elapsed_ms,
            )
            return summary
        except Exception as exc:
            log_event("INFER/SUMMARY", "local LLM summary skipped (fallback to TF-IDF)", err=type(exc).__name__)
            return None

    async def generate_branches(
        self,
        *,
        request_id: str,
        prompt: str,
        spoken_prefix: str = "",
        last_user_turn: str = "",
        recently_offered_branches: list[str] | None = None,
        chained: bool = False,
        slot_prompts: list[SlotPrompt] | None = None,
        on_partial: PartialBranchCallback | None = None,
        turn_id: int | None = None,
        kind: str = "pause",
        waterfall_prefix: dict[str, float] | None = None,
    ) -> BranchGenerationResult:
        """Run parallel 3-branch continuity generation over shared KV-cache slots.

        Pure Silence Gate: when `slot_prompts` is explicitly an empty list (`[]`), abstain
        cleanly with `abstained=True` and zero LLM/GPU requests.
        """
        _ = chained  # Retained for backward-compatible signature; standalone cue cards do not chain
        await self.cancel_active()

        # Pure Silence Gate: explicit empty list means abstention (do NOT fabricate fallback branches)
        if slot_prompts is not None and len(slot_prompts) == 0:
            log_event(
                "INFER/BRANCH",
                "pure silence gate abstained (0 slot prompts)",
                req=request_id,
                kind=kind,
            )
            if self._event_bus is not None:
                wp = waterfall_prefix or {}
                silence_wait_ms = round(float(wp.get("silence_wait_ms", 0.0)), 2)
                retrieval_ms = round(float(wp.get("retrieval_ms", 0.0)), 2)
                prefill_ms = round(float(wp.get("prefill_ms", self._last_prefill_ms)), 2)
                self._event_bus.emit(
                    "branches.generated",
                    {
                        "turn_id": turn_id,
                        "request_id": request_id,
                        "kind": kind,
                        "mode": "SILENCE",
                        "abstained": True,
                        "spoken_prefix": spoken_prefix,
                        "shared_head_hash": "",
                        "kv_head_matched_prefill": False,
                        "total_ms": 0.0,
                        "max_overlap": 0.0,
                        "slots": [],
                        "branches": [],
                        "waterfall": {
                            "silence_wait_ms": silence_wait_ms,
                            "retrieval_ms": retrieval_ms,
                            "prefill_ms": prefill_ms,
                            "decode_ms": 0.0,
                            "gloss_ms": 0.0,
                            "total_e2e_ms": round(silence_wait_ms + retrieval_ms, 2),
                        },
                    },
                    turn_id=turn_id,
                )
            return BranchGenerationResult(
                request_id=request_id,
                mode="SILENCE",
                branches=[],
                topk_ms=0.0,
                decode_ms=0.0,
                total_ms=0.0,
                max_overlap=0.0,
                cancelled=False,
                turn_complete=False,
                abstained=True,
            )

        effective_slots = (
            slot_prompts
            if slot_prompts is not None
            else [SlotPrompt(prompt=prompt, intent_label="Tiếp ý", from_rag=False, shared_head=prompt)]
        )
        task = asyncio.create_task(
            self._run_intent_generation(
                request_id=request_id,
                slot_prompts=effective_slots,
                spoken_prefix=spoken_prefix,
                last_user_turn=last_user_turn,
                recently_offered_branches=recently_offered_branches,
                on_partial=on_partial,
                shared_head_fallback=prompt,
                turn_id=turn_id,
                kind=kind,
                waterfall_prefix=waterfall_prefix,
            ),
            name=f"branch-gen-{request_id}",
        )
        self._active_gen_task = task
        self._active_request_id = request_id
        try:
            return await task
        except asyncio.CancelledError:
            return BranchGenerationResult(
                request_id=request_id,
                mode="CANCELLED",
                branches=[],
                topk_ms=0.0,
                decode_ms=0.0,
                total_ms=0.0,
                max_overlap=0.0,
                cancelled=True,
            )
        finally:
            if self._active_gen_task is task:
                self._active_gen_task = None
                self._active_request_id = None

    async def _run_intent_generation(
        self,
        *,
        request_id: str,
        slot_prompts: list[SlotPrompt],
        spoken_prefix: str,
        last_user_turn: str = "",
        recently_offered_branches: list[str] | None = None,
        on_partial: PartialBranchCallback | None,
        shared_head_fallback: str = "",
        turn_id: int | None = None,
        kind: str = "pause",
        waterfall_prefix: dict[str, float] | None = None,
    ) -> BranchGenerationResult:
        """3-Branch Continuity over a single shared 1-hop Subgraph.

        Zero serial 1-token top-k probe; shares 95%+ KV-cache across slots with distinct slot
        temperatures `(0.20, 0.28, 0.30)` and anti-repetition filtering against `spoken_prefix`
        and `last_user_turn`.
        """
        t0 = time.perf_counter()
        active_slots = slot_prompts[: self._num_slots]
        shared_head_text = (
            active_slots[0].shared_head
            if active_slots and active_slots[0].shared_head
            else shared_head_fallback
        )
        shared_head_hash = ""
        if self._event_bus is not None and shared_head_text:
            shared_head_hash = self._event_bus.register_prompt_head(
                shared_head_text, turn_id=turn_id
            )
        elif shared_head_text:
            shared_head_hash = hashlib.sha256(shared_head_text.encode("utf-8")).hexdigest()[:16]
        kv_head_matched_prefill = bool(
            shared_head_hash and shared_head_hash == self._last_prefilled_head_hash_hex
        )

        coros = [
            self._stream_completion(
                prompt=sp.prompt,
                slot_id=idx,
                temperature=SLOT_TEMPERATURES[min(idx, len(SLOT_TEMPERATURES) - 1)],
                prefix_text="",
                request_id=request_id,
                branch_idx=idx,
                on_partial=on_partial,
                stop_on_clause_words=False,
            )
            for idx, sp in enumerate(active_slots)
        ]
        raw_results = await asyncio.gather(*coros)
        decode_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        kept_options: list[BranchOption] = []
        kept_norms: list[str] = []
        kept_word_sets: list[set[str]] = []
        rag_labels: list[str] = []
        slot_telemetry: list[dict[str, Any]] = []
        total_gloss_ms = 0.0

        for idx, res in enumerate(raw_results):
            sp = active_slots[idx]
            temp = SLOT_TEMPERATURES[min(idx, len(SLOT_TEMPERATURES) - 1)]
            raw_text = str(res.get("raw_text") or "")
            hit_limit = bool(res.get("hit_limit"))
            sentence = clean_complete_sentence(
                raw_text,
                hit_limit,
                max_words=MAX_SPOKEN_WORDS,
                max_sentences=MAX_SPOKEN_SENTENCES,
                spoken_prefix=spoken_prefix,
            )
            raw_first_line = raw_text.strip().split("\n", 1)[0].strip()
            raw_sent_ends = list(_COMPLETED_SENTENCE_BREAK_RE.finditer(raw_first_line))
            clean_sent_count = len(_COMPLETED_SENTENCE_BREAK_RE.findall(sentence)) if sentence else 0
            has_trailing_after_s1 = (
                bool(raw_sent_ends) and bool(raw_first_line[raw_sent_ends[0].end() :].strip())
            )
            clean_cut_fell_back_to_s1 = bool(
                sentence and clean_sent_count == 1 and has_trailing_after_s1
            )

            slot_tail_text = sp.slot_tail
            if not slot_tail_text and shared_head_text and sp.prompt.startswith(shared_head_text):
                slot_tail_text = sp.prompt[len(shared_head_text) :]

            ov_spoken = _spoken_overlap_ratio(sentence, spoken_prefix) if sentence else 0.0
            ov_last_user = _spoken_overlap_ratio(sentence, last_user_turn) if sentence else 0.0
            ov_recent_offered = 0.0
            if sentence and recently_offered_branches:
                norm_cand = _norm_no_articles(sentence)
                for prev_branch in recently_offered_branches:
                    if not prev_branch:
                        continue
                    ov = _spoken_overlap_ratio(sentence, prev_branch)
                    if ov > ov_recent_offered:
                        ov_recent_offered = ov
                    prev_norm = _norm_no_articles(prev_branch)
                    if norm_cand and prev_norm and (
                        norm_cand == prev_norm or _is_near_duplicate(norm_cand, prev_norm)
                    ):
                        ov_recent_offered = 1.0
                        break
            if ov_spoken >= ov_last_user and spoken_prefix:
                ref_source = "spoken_prefix"
                overlap_ratio = ov_spoken
            elif last_user_turn:
                ref_source = "last_user_turn"
                overlap_ratio = ov_last_user
            else:
                ref_source = "none"
                overlap_ratio = 0.0
            anti_repeat_threshold = SPOKEN_OVERLAP_REJECT_THRESHOLD
            anti_repeat_dropped = overlap_ratio > SPOKEN_OVERLAP_REJECT_THRESHOLD
            if not anti_repeat_dropped and ov_recent_offered > RECENT_OFFERED_OVERLAP_REJECT_THRESHOLD:
                ref_source = "recently_offered"
                overlap_ratio = ov_recent_offered
                anti_repeat_threshold = RECENT_OFFERED_OVERLAP_REJECT_THRESHOLD
                anti_repeat_dropped = True

            drop_reason: str | None = None
            assigned_branch_id: int | None = None
            gloss_detail: dict[str, Any] = {"text_vi": "", "matched_terms": [], "gloss_ms": 0.0}

            if not sentence or contains_cjk(sentence):
                drop_reason = "cjk_or_empty"
            else:
                ok_sp, sp_reason = is_speakable(sentence, allow_single_fact=False)
                if not ok_sp:
                    drop_reason = f"unspeakable:{sp_reason}"
                elif anti_repeat_dropped:
                    drop_reason = "anti_repeat"
                else:
                    norm_p = _norm_no_articles(sentence)
                    if not norm_p:
                        drop_reason = "empty_norm"
                    else:
                        is_dup = False
                        for existing_norm in kept_norms:
                            if (
                                norm_p == existing_norm
                                or norm_p.startswith(existing_norm + " ")
                                or existing_norm.startswith(norm_p + " ")
                                or _is_near_duplicate(norm_p, existing_norm)
                            ):
                                is_dup = True
                                break
                        cset = content_word_set(sentence)
                        if not is_dup and cset:
                            for prev_set in kept_word_sets:
                                if prev_set and (len(cset & prev_set) / min(len(cset), len(prev_set))) > 0.72:
                                    is_dup = True
                                    break
                        if is_dup:
                            drop_reason = "duplicate"
                        else:
                            kept_norms.append(norm_p)
                            kept_word_sets.append(cset)
                            if sp.from_rag and sp.intent_label:
                                rag_labels.append(sp.intent_label)
                            if hasattr(self._gloss, "lookup_detailed"):
                                gloss_detail = self._gloss.lookup_detailed(sentence)
                            else:
                                gloss_detail = {
                                    "text_vi": self._gloss.lookup(sentence),
                                    "matched_terms": [],
                                    "gloss_ms": 0.0,
                                }
                            total_gloss_ms += float(gloss_detail.get("gloss_ms", 0.0))
                            assigned_branch_id = len(kept_options) + 1
                            kept_options.append(
                                BranchOption(
                                    id=assigned_branch_id,
                                    en=sentence,
                                    gloss=str(gloss_detail.get("text_vi", "")),
                                    speakable=True,
                                    speak_reason=sp_reason,
                                    is_ending=False,
                                    intent_label=sp.intent_label,
                                    source_snippet=sp.source_snippet,
                                )
                            )

            slot_telemetry.append(
                {
                    "slot_id": idx,
                    "branch_id": assigned_branch_id,
                    "intent_label": sp.intent_label,
                    "temperature": temp,
                    "slot_tail_text": slot_tail_text,
                    "raw_llm_output": raw_text,
                    "clean_text": sentence,
                    "clean_cut_fell_back_to_s1": clean_cut_fell_back_to_s1,
                    "stopped_limit": hit_limit,
                    "dropped": drop_reason is not None,
                    "drop_reason": drop_reason,
                    "anti_repeat": {
                        "overlap_ratio": round(overlap_ratio, 4),
                        "threshold": anti_repeat_threshold,
                        "dropped": anti_repeat_dropped,
                        "reference_source": ref_source,
                    },
                    "llama_timings": res.get("llama_timings") or {},
                    "gloss": gloss_detail,
                }
            )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        max_ov = pairwise_max_overlap([o.en for o in kept_options])
        mode_tag = f"INTENT-RAG({len(rag_labels)})" if rag_labels else "INTENT-3"
        self._diagnostics.record("BRANCH_GEN_OK", ttft_ms=0.0, decode_ms=decode_ms)
        log_event(
            "INFER/BRANCH",
            "intent branches generated",
            req=request_id,
            mode=mode_tag,
            count=len(kept_options),
            sources=", ".join(o.intent_label for o in kept_options) or "(none)",
            total_ms=total_ms,
            max_overlap=max_ov,
        )

        if self._event_bus is not None:
            wp = waterfall_prefix or {}
            silence_wait_ms = round(float(wp.get("silence_wait_ms", 0.0)), 2)
            retrieval_ms = round(float(wp.get("retrieval_ms", 0.0)), 2)
            prefill_ms = round(float(wp.get("prefill_ms", self._last_prefill_ms)), 2)
            self._event_bus.emit(
                "branches.generated",
                {
                    "turn_id": turn_id,
                    "request_id": request_id,
                    "kind": kind,
                    "mode": mode_tag,
                    "abstained": False,
                    "spoken_prefix": spoken_prefix,
                    "shared_head_hash": shared_head_hash,
                    "kv_head_matched_prefill": kv_head_matched_prefill,
                    "total_ms": total_ms,
                    "max_overlap": max_ov,
                    "slots": slot_telemetry,
                    "branches": [o.to_dict() for o in kept_options],
                    "waterfall": {
                        "silence_wait_ms": silence_wait_ms,
                        "retrieval_ms": retrieval_ms,
                        "prefill_ms": prefill_ms,
                        "decode_ms": decode_ms,
                        "gloss_ms": round(total_gloss_ms, 2),
                        "total_e2e_ms": round(silence_wait_ms + retrieval_ms + total_ms, 2),
                    },
                },
                turn_id=turn_id,
            )

        return BranchGenerationResult(
            request_id=request_id,
            mode=mode_tag,
            branches=kept_options,
            topk_ms=0.0,
            decode_ms=decode_ms,
            total_ms=total_ms,
            max_overlap=max_ov,
        )

    async def _stream_completion(
        self,
        *,
        prompt: str,
        slot_id: int,
        temperature: float,
        prefix_text: str,
        request_id: str,
        branch_idx: int,
        on_partial: PartialBranchCallback | None,
        stop_on_clause_words: bool = True,
    ) -> dict[str, Any]:
        client = self._get_client()
        payload = {
            "prompt": prompt,
            "n_predict": self._n_predict,
            "temperature": temperature,
            "presence_penalty": 0.25 if temperature > 0.2 else 0.12,
            "repeat_penalty": 1.12,
            "repeat_last_n": 64,
            "stream": True,
            "cache_prompt": True,
            "id_slot": slot_id,
            "stop": STOP_SEQUENCES,
        }

        tokens: list[str] = []
        hit_limit = False
        early_stopped = False
        stopped_eos = False
        ended_sentence = False
        pending_sentence_stop = False
        last_partial_words = 0
        t_req = time.perf_counter()
        t_first_tok: float | None = None
        t_abort_start: float | None = None
        raw_timings: dict[str, Any] = {}
        tokens_cached_fallback = 0
        tokens_evaluated_fallback = 0
        tokens_predicted_fallback = 0

        async with client.stream("POST", "/completion", json=payload, timeout=15.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                chunk = json.loads(data_str)
                if isinstance(chunk.get("timings"), dict):
                    raw_timings = chunk["timings"]
                if "tokens_cached" in chunk:
                    tokens_cached_fallback = int(chunk.get("tokens_cached") or 0)
                if "tokens_evaluated" in chunk:
                    tokens_evaluated_fallback = int(chunk.get("tokens_evaluated") or 0)
                if "tokens_predicted" in chunk:
                    tokens_predicted_fallback = int(chunk.get("tokens_predicted") or 0)

                piece = chunk.get("content", "")
                if piece:
                    if t_first_tok is None:
                        t_first_tok = time.perf_counter()
                    if contains_cjk(piece):
                        tokens.clear()
                        early_stopped = True
                        t_abort_start = time.perf_counter()
                        break
                    # 1-token EOS grace check: if the previous token completed our target sentence(s),
                    # let natural `<|im_end|>` / `stop: true` arrive (~20ms) so llama-server returns
                    # exact `timings.cache_n` and commits the slot KV cleanly. Abort immediately only
                    # if the model starts emitting a new unwanted sentence beyond our target.
                    if pending_sentence_stop and piece.strip():
                        early_stopped = True
                        t_abort_start = time.perf_counter()
                        break
                    tokens.append(piece)
                    acc = strip_unmatched_parens((prefix_text + "".join(tokens)).strip())
                    words = acc.split()
                    if on_partial is not None and len(words) >= 2 and len(words) > last_partial_words:
                        last_partial_words = len(words)
                        await on_partial(request_id, branch_idx + 1, acc)

                    # Allow 1-2 short natural sentences before arming the 1-token EOS grace check
                    # (avoiding premature stop on decimals like "around 1.").
                    if re.search(r"(?<!\d)\.\s*$|[?!]\s*$", acc):
                        completed_sents = len(_COMPLETED_SENTENCE_BREAK_RE.findall(acc))
                        if completed_sents >= MAX_SPOKEN_SENTENCES or len(words) >= 12:
                            ended_sentence = True
                            pending_sentence_stop = True
                    elif len(words) >= 12 and re.search(r";\s*$", acc):
                        pending_sentence_stop = True

                    if stop_on_clause_words and len(words) >= 5:
                        last_w = words[-1].strip(".,!?").lower()
                        if last_w in CLAUSE_BREAK_WORDS:
                            early_stopped = True
                            t_abort_start = time.perf_counter()
                            break

                if chunk.get("stop"):
                    hit_limit = bool(
                        chunk.get("stopped_limit", False)
                        or chunk.get("stop_type") == "limit"
                        or len(tokens) >= self._n_predict
                    )
                    stopped_eos = bool(
                        chunk.get("stopped_eos", False)
                        or chunk.get("stopped_word", False)
                        or chunk.get("stop_type") in {"eos", "word"}
                    )
                    break

        t_end = time.perf_counter()
        if not early_stopped and not stopped_eos and len(tokens) >= max(1, self._n_predict - 1):
            hit_limit = True

        has_server_timings = bool(raw_timings) or tokens_cached_fallback > 0
        cache_n = int(raw_timings.get("cache_n", tokens_cached_fallback) or 0)
        prompt_n = int(raw_timings.get("prompt_n", tokens_evaluated_fallback) or 0)
        total_prompt_tok = cache_n + prompt_n
        kv_hit_pct = round((cache_n / total_prompt_tok) * 100.0, 1) if total_prompt_tok > 0 else 0.0
        predicted_n = int(raw_timings.get("predicted_n", tokens_predicted_fallback or len(tokens)) or len(tokens))
        measured_ttft_ms = ((t_first_tok - t_req) * 1000.0) if t_first_tok is not None else ((t_end - t_req) * 1000.0)
        measured_decode_ms = ((t_end - t_first_tok) * 1000.0) if t_first_tok is not None else 0.0
        ttft_ms = round(float(raw_timings.get("prompt_ms", measured_ttft_ms) or measured_ttft_ms), 2)
        decode_ms = round(float(raw_timings.get("predicted_ms", measured_decode_ms) or measured_decode_ms), 2)
        tok_per_s = raw_timings.get("predicted_per_second")
        if tok_per_s is None:
            tok_per_s = (predicted_n / (decode_ms / 1000.0)) if decode_ms > 0.0 else 0.0
        abort_ms = round((t_end - t_abort_start) * 1000.0, 2) if t_abort_start is not None else 0.0

        return {
            "raw_text": "".join(tokens),
            "hit_limit": hit_limit and not early_stopped,
            "stopped_eos": stopped_eos,
            "ended_sentence": ended_sentence,
            "n_tokens": len(tokens),
            "llama_timings": {
                "cache_n": cache_n,
                "prompt_n": prompt_n,
                "kv_hit_pct": kv_hit_pct,
                "predicted_n": predicted_n,
                "ttft_ms": ttft_ms,
                "decode_ms": decode_ms,
                "tok_per_s": round(float(tok_per_s), 1),
                "abort_ms": abort_ms,
                "early_aborted": early_stopped,
                "timings_incomplete": early_stopped and not has_server_timings,
            },
        }
