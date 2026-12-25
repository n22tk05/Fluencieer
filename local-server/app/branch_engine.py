"""Low-latency async 3-slot Intent-Guided Branch Engine (FR-6, FR-7).

Architecture:
1. Coalesced 3-slot parallel background prefill (`n_predict=0, cache_prompt=True`) over
   the unified `shared_head` so all 3 KV slots stay warm before pause-trigger fires.
2. Persistent `httpx.AsyncClient` keep-alive pool (`max_keepalive_connections=6`).
3. Parallel 3-branch continuity generation (`_run_intent_generation`) targeting 1 complete
   human spoken thought (1-2 short natural sentences, ~12-22 words, `n_predict=40`) with
   distinct slot temperatures `(0.20, 0.38, 0.50)` and zero serial `n_probs` probing.
4. Streaming SSE with early partial relay, CJK guard, spoken-prefix anti-repetition guard
   (novelty ratio > 0.65 rejection), inter-branch deduplication, and instant `aclose()` on cancel.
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

from app.clean_cut import (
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
from app.context_manager import SlotPrompt
from app.diagnostics import DiagnosticsBuffer
from app.gloss_trie import GlossTrie
from app.runtime_log import log_event

DEFAULT_N_PREDICT = 40
MAX_SPOKEN_WORDS = 26
MAX_SPOKEN_SENTENCES = 2
SLOT_TEMPERATURES: tuple[float, ...] = (0.20, 0.38, 0.50)
SPOKEN_OVERLAP_REJECT_THRESHOLD = 0.65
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


def _exceeds_spoken_repetition(candidate: str, reference: str) -> bool:
    """Return True if >65% of candidate's content words merely echo `reference`.

    Uses `len(branch_cw & ref_cw) / len(branch_cw)` (branch novelty ratio) rather than
    `min(len(ref), len(branch))` so rich 18-word continuations echoing a 3-word prefix
    are preserved while parrot-echo branches are rejected.
    """
    if not candidate or not reference:
        return False
    branch_cw = _normalized_content_words(candidate)
    ref_cw = _normalized_content_words(reference)
    if len(branch_cw) < 2 or not ref_cw:
        return False
    overlap_ratio = len(branch_cw & ref_cw) / len(branch_cw)
    return overlap_ratio > SPOKEN_OVERLAP_REJECT_THRESHOLD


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
    ) -> None:
        self._get_client = client_provider
        self._gloss = gloss_trie
        self._diagnostics = diagnostics
        self._num_slots = max(1, num_slots)
        self._n_predict = max(6, n_predict)
        self._prefill_debounce_s = prefill_debounce_s

        self._active_gen_task: asyncio.Task[Any] | None = None
        self._active_request_id: str | None = None
        self._prefill_task: asyncio.Task[None] | None = None
        # Store only SHA-256 digest (never plaintext transcript) for FR-15 zero-retention
        self._last_prefilled_hash: bytes | None = None

    def reset_state(self) -> None:
        """Clear cached prefill digest on session teardown (`FR-15`)."""
        self._last_prefilled_hash = None

    def schedule_background_prefill(self, prompt: str) -> None:
        """Debounced 3-slot parallel `n_predict=0` background prefill to keep KV warm."""
        if not prompt:
            return
        # Never contend with an active hot-path generation on slots 0..2
        if self._active_gen_task is not None and not self._active_gen_task.done():
            return
        digest = hashlib.sha256(prompt.encode("utf-8")).digest()
        if digest == self._last_prefilled_hash:
            return
        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
        self._prefill_task = asyncio.create_task(
            self._debounced_prefill(prompt), name="branch-bg-prefill"
        )

    async def _debounced_prefill(self, prompt: str) -> None:
        try:
            if self._prefill_debounce_s > 0:
                await asyncio.sleep(self._prefill_debounce_s)
            await self.prefill_all_slots(prompt)
        except asyncio.CancelledError:
            return
        except Exception:
            self._diagnostics.record("BG_PREFILL_FAILED", error_code="PREFILL_ERROR")

    async def prefill_all_slots(self, prompt: str) -> float:
        """Warm KV cache across all slots `0..num_slots-1` in parallel (`n_predict=0`)."""
        t0 = time.perf_counter()
        client = self._get_client()

        async def _warm_slot(slot_id: int) -> None:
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

        await asyncio.gather(*(_warm_slot(sid) for sid in range(self._num_slots)))
        self._last_prefilled_hash = hashlib.sha256(prompt.encode("utf-8")).digest()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._diagnostics.record("BG_PREFILL_OK", ttft_ms=elapsed_ms)
        log_event("INFER/PREFILL", "warmed KV cache", slots=self._num_slots, prefill_ms=elapsed_ms)
        return elapsed_ms

    async def cancel_active(self) -> float:
        """Cancel any in-flight generation and background prefill immediately."""
        t0 = time.perf_counter()
        cancelled_any = False

        if self._prefill_task is not None and not self._prefill_task.done():
            self._prefill_task.cancel()
            try:
                await self._prefill_task
            except (asyncio.CancelledError, Exception):
                pass
            self._prefill_task = None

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
        chained: bool = False,
        slot_prompts: list[SlotPrompt] | None = None,
        on_partial: PartialBranchCallback | None = None,
    ) -> BranchGenerationResult:
        """Run parallel 3-branch continuity generation over shared KV-cache slots."""
        _ = chained  # Retained for backward-compatible signature; standalone cue cards do not chain
        await self.cancel_active()

        effective_slots = slot_prompts or [
            SlotPrompt(prompt=prompt, intent_label="Tiếp ý", from_rag=False)
        ]
        task = asyncio.create_task(
            self._run_intent_generation(
                request_id=request_id,
                slot_prompts=effective_slots,
                spoken_prefix=spoken_prefix,
                last_user_turn=last_user_turn,
                on_partial=on_partial,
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
        on_partial: PartialBranchCallback | None,
    ) -> BranchGenerationResult:
        """3-Branch Continuity over a single shared 1-hop Subgraph (`Tiếp ý` / `Mở rộng` / `Bước tiếp`).

        Zero serial 1-token top-k probe; shares 95%+ KV-cache across slots with distinct slot
        temperatures `(0.20, 0.38, 0.50)` and anti-repetition filtering against `spoken_prefix`
        and `last_user_turn`.
        """
        t0 = time.perf_counter()
        active_slots = slot_prompts[: self._num_slots]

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

        for idx, res in enumerate(raw_results):
            sp = active_slots[idx]
            raw_text = str(res.get("raw_text") or "")
            sentence = clean_complete_sentence(
                raw_text,
                bool(res.get("hit_limit")),
                max_words=MAX_SPOKEN_WORDS,
                max_sentences=MAX_SPOKEN_SENTENCES,
            )
            if not sentence or contains_cjk(sentence):
                continue
            ok_sp, sp_reason = is_speakable(sentence, allow_single_fact=False)
            if not ok_sp:
                continue

            # Anti-repetition guard: reject branches merely echoing spoken_prefix or latest Me turn
            if _exceeds_spoken_repetition(sentence, spoken_prefix) or _exceeds_spoken_repetition(
                sentence, last_user_turn
            ):
                continue

            norm_p = _norm_no_articles(sentence)
            if not norm_p:
                continue
            # Deduplicate exact, prefix, near-duplicate, or high semantic overlap across slots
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
                continue

            kept_norms.append(norm_p)
            kept_word_sets.append(cset)
            if sp.from_rag and sp.intent_label:
                rag_labels.append(sp.intent_label)
            kept_options.append(
                BranchOption(
                    id=len(kept_options) + 1,
                    en=sentence,
                    gloss=self._gloss.lookup(sentence),
                    speakable=True,
                    speak_reason=sp_reason,
                    is_ending=False,
                    intent_label=sp.intent_label,
                    source_snippet=sp.source_snippet,
                )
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
        last_partial_words = 0

        async with client.stream("POST", "/completion", json=payload, timeout=15.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                chunk = json.loads(data_str)
                piece = chunk.get("content", "")
                if piece:
                    if contains_cjk(piece):
                        tokens.clear()
                        early_stopped = True
                        break
                    tokens.append(piece)
                    acc = strip_unmatched_parens((prefix_text + "".join(tokens)).strip())
                    words = acc.split()
                    if on_partial is not None and len(words) >= 2 and len(words) > last_partial_words:
                        last_partial_words = len(words)
                        await on_partial(request_id, branch_idx + 1, acc)

                    # Allow 1-2 short natural sentences (~12-22 words) before early-stopping:
                    # stop on sentence #2 completion, or once sentence #1 reaches >= 12 words,
                    # while avoiding early stop on trailing decimal dots like "around 1.".
                    if re.search(r"(?<!\d)\.\s*$|[?!]\s*$", acc):
                        completed_sents = len(_COMPLETED_SENTENCE_BREAK_RE.findall(acc))
                        if completed_sents >= MAX_SPOKEN_SENTENCES or len(words) >= 12:
                            early_stopped = True
                            ended_sentence = True
                            break
                    elif len(words) >= 12 and re.search(r";\s*$", acc):
                        early_stopped = True
                        break

                    if stop_on_clause_words and len(words) >= 5:
                        last_w = words[-1].strip(".,!?").lower()
                        if last_w in CLAUSE_BREAK_WORDS:
                            early_stopped = True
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

        if not early_stopped and not stopped_eos and len(tokens) >= max(1, self._n_predict - 1):
            hit_limit = True

        return {
            "raw_text": "".join(tokens),
            "hit_limit": hit_limit and not early_stopped,
            "stopped_eos": stopped_eos,
            "ended_sentence": ended_sentence,
            "n_tokens": len(tokens),
        }
