"""Low-latency async 3-slot Branch Engine (FR-6, FR-7, SM-1 <= 180ms P50 / <= 250ms P95).

Key Phase 2 latency optimizations over `test_10`:
1. Coalesced 3-slot parallel background prefill (`n_predict=0, cache_prompt=True`) with
   150ms debounce so all 3 KV slots stay warm before pause-trigger fires.
2. Persistent `httpx.AsyncClient` keep-alive pool (`max_keepalive_connections=6`).
3. Parallel Fact-Locking (`top1_prob >= 0.68`): launches slot 0 (`temp=0.15`) and slot 1
   (`temp=0.40`) concurrently on `prompt + top1_tok` (eliminates serial +155ms chain).
4. Confidence Floor (`p >= 0.05` and `p >= 0.15 * top1_prob`) returning 1-3 branches.
5. Streaming SSE with `n_predict=11`, early partial relay (< 150ms first 2-3 words), and
   instant `aclose()` on clause boundary or `request_id` cancellation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from app.clean_cut import (
    CLAUSE_BREAK_WORDS,
    NEGATION_STARTERS,
    WEAK_STARTERS,
    _is_near_duplicate,
    _norm_no_articles,
    clean_complete_sentence,
    clean_cut_branch,
    contains_cjk,
    content_word_set,
    dedup_article_stripped,
    has_word_repeat_bug,
    is_grammar_clash,
    is_speakable,
    needs_explicit_negation,
    pairwise_max_overlap,
    strip_unmatched_parens,
)
from app.context_manager import SlotPrompt
from app.diagnostics import DiagnosticsBuffer
from app.gloss_trie import GlossTrie
from app.runtime_log import log_event

FACT_LOCK_THRESHOLD = 0.88
CONFIDENCE_FLOOR_ABS = 0.05
CONFIDENCE_FLOOR_REL = 0.15
LOW_PROB_TRIGGER = 0.15
LOW_PROB_FLOOR_ABS = 0.008
LOW_PROB_FLOOR_REL = 0.25
STARTER_N_PROBS = 32
DEFAULT_N_PREDICT = 28
STOP_SEQUENCES = ["\n", "<|im_end|>"]
EOS_STOP_THRESHOLD = 0.45
CHAINED_EOS_STOP_THRESHOLD = 0.25
# Allow English words, numbers, percentages, currencies, and alphanumeric ticket IDs (UI-104, OAuth2, Q3, $500, 20%)
_VALID_STARTER_RE = re.compile(r"^[A-Za-z0-9$€£¥%][A-Za-z0-9\-_/.%$]*$")
_EOS_TOKEN_SET = frozenset({".", "!", "?", "...", "<|im_end|>", "<|endoftext|>", "</s>"})
_TERMINAL_PUNCT_RE = re.compile(r"([.!?])(?:\s|$)")


def _is_eos_token(raw_tok: str) -> bool:
    if "\n" in raw_tok:
        return True
    stripped = raw_tok.strip()
    if not stripped:
        return False
    return stripped in _EOS_TOKEN_SET or stripped.startswith((".", "!", "?"))


def _detect_terminal_ending(
    raw_text: str,
    *,
    stopped_eos: bool,
    ended_sentence: bool,
    allow_ending: bool,
) -> tuple[bool, str]:
    """Return (True, punct) ONLY when the turn is already substantive (`allow_ending=True`)
    and the completion genuinely ended a sentence/turn (never on clause-break early stops!).
    """
    if not allow_ending or not (stopped_eos or ended_sentence):
        return False, ""
    stripped = raw_text.rstrip()
    if not stripped:
        return False, ""
    last_ch = stripped[-1]
    return True, (last_ch if last_ch in ".!?" else ".")


def _format_display_branch(phrase: str, is_ending: bool, punct: str) -> str:
    """Attach terminal punctuation when a branch ends the sentence without duplicating it."""
    if is_ending and punct and not phrase.endswith((".", "!", "?")):
        return f"{phrase}{punct}"
    return phrase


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
    """Async 3-slot parallel branching engine with 5-layer quality guard and instant cancel."""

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
        """One-time PREP summarization via local Qwen2.5 1.5B (0 bytes leave 127.0.0.1).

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
        chained: bool = False,
        slot_prompts: list[SlotPrompt] | None = None,
        on_partial: PartialBranchCallback | None = None,
    ) -> BranchGenerationResult:
        """Run parallel branch generation (Content-Guided Intent Branching when `slot_prompts` is set)."""
        # Cancel any prior in-flight generation or background prefill immediately
        await self.cancel_active()

        if slot_prompts:
            task = asyncio.create_task(
                self._run_intent_generation(
                    request_id=request_id,
                    slot_prompts=slot_prompts,
                    spoken_prefix=spoken_prefix,
                    chained=chained,
                    on_partial=on_partial,
                ),
                name=f"branch-gen-{request_id}",
            )
        else:
            task = asyncio.create_task(
                self._run_generation(
                    request_id=request_id,
                    prompt=prompt,
                    spoken_prefix=spoken_prefix,
                    chained=chained,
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
        chained: bool = False,
        on_partial: PartialBranchCallback | None,
    ) -> BranchGenerationResult:
        """Content-Guided Intent Branching: 1..3 parallel GPU slots, each steered by a distinct
        relevant RAG chunk (if available) or speaking intent (Ý chính / Chi tiết / Bước tiếp).
        Zero serial 1-token top-k probe; shares 100% Pinned Prefix + Dialogue KV-cache across slots.
        """
        t0 = time.perf_counter()
        active_slots = slot_prompts[: self._num_slots]
        temps = (0.20, 0.35, 0.45)
        spoken_words = len(re.findall(r"[A-Za-z0-9']+", spoken_prefix))
        allow_ending = chained or spoken_words >= 8

        coros = [
            self._stream_completion(
                prompt=sp.prompt,
                slot_id=idx,
                temperature=temps[min(idx, len(temps) - 1)],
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
            sentence = clean_complete_sentence(raw_text, bool(res.get("hit_limit")), max_words=18)
            if not sentence or contains_cjk(sentence):
                continue
            ok_sp, sp_reason = is_speakable(sentence, allow_single_fact=False)
            if not ok_sp:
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

    async def _run_generation(
        self,
        *,
        request_id: str,
        prompt: str,
        spoken_prefix: str,
        chained: bool = False,
        on_partial: PartialBranchCallback | None,
    ) -> BranchGenerationResult:
        t0 = time.perf_counter()
        starters_with_probs, topk_ms, eos_prob = await self._get_top_starters(
            prompt=prompt,
            spoken=spoken_prefix,
            slot_id=0,
            max_candidates=5,
        )
        top1_tok, top1_prob = starters_with_probs[0]

        # Natural Sentence-End Stop Gate: when the model strongly wants to end the sentence
        # (especially during chained hops), stop forcing low-prob run-on filler!
        spoken_words = len(re.findall(r"[A-Za-z0-9']+", spoken_prefix))
        should_stop = spoken_words >= 8 and (
            eos_prob >= EOS_STOP_THRESHOLD
            or (chained and eos_prob >= CHAINED_EOS_STOP_THRESHOLD)
            or (chained and top1_prob < 0.12 and eos_prob >= 0.15)
        )
        if should_stop:
            mode_tag = f"TURN-COMPLETE(eos={int(eos_prob * 100)}%)"
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log_event(
                "INFER/BRANCH",
                "turn complete (natural stop)",
                req=request_id,
                mode=mode_tag,
                eos_prob=round(eos_prob, 2),
                total_ms=total_ms,
            )
            return BranchGenerationResult(
                request_id=request_id,
                mode=mode_tag,
                branches=[],
                topk_ms=topk_ms,
                decode_ms=0.0,
                total_ms=total_ms,
                max_overlap=0.0,
                turn_complete=True,
            )

        t_decode0 = time.perf_counter()
        cleaned_branches: list[str] = []
        ending_map: dict[str, tuple[bool, str]] = {}
        allow_ending = chained or spoken_words >= 15
        mode_tag = "DIVERGENT"

        if top1_prob >= FACT_LOCK_THRESHOLD:
            # PARALLEL FACT-LOCKING: launch slot 0 (temp=0.15) and slot 1 (temp=0.40) concurrently
            mode_tag = f"FACT-LOCKED(p1={int(top1_prob * 100)}%)"
            coros = [
                self._stream_completion(
                    prompt=prompt + top1_tok,
                    slot_id=0,
                    temperature=0.15,
                    prefix_text=top1_tok,
                    request_id=request_id,
                    branch_idx=0,
                    on_partial=on_partial,
                )
            ]
            if self._num_slots >= 2:
                coros.append(
                    self._stream_completion(
                        prompt=prompt + top1_tok,
                        slot_id=1,
                        temperature=0.40,
                        prefix_text=top1_tok,
                        request_id=request_id,
                        branch_idx=1,
                        on_partial=on_partial,
                    )
                )
            raw_results = await asyncio.gather(*coros)
            for idx, res in enumerate(raw_results):
                raw_full = top1_tok + res["raw_text"]
                phrase = clean_cut_branch(raw_full, res["hit_limit"])
                if not phrase:
                    continue
                ending_map[phrase.lower()] = _detect_terminal_ending(
                    raw_full,
                    stopped_eos=bool(res.get("stopped_eos")),
                    ended_sentence=bool(res.get("ended_sentence")),
                    allow_ending=allow_ending,
                )
                if not cleaned_branches:
                    cleaned_branches.append(phrase)
                elif (
                    phrase.lower() != cleaned_branches[0].lower()
                    and not has_word_repeat_bug(phrase)
                ):
                    cleaned_branches.append(phrase)
        else:
            # DIVERGENT MODE with adaptive Confidence Floor (1..3 parallel slots)
            # When top1_prob < 0.15 (open-ended high-entropy turn), switch to relative floor
            # + conservative temperatures (0.15/0.22/0.28) to stay grounded without returning 0 branches.
            low_prob_mode = top1_prob < LOW_PROB_TRIGGER
            if low_prob_mode:
                mode_tag = f"DIVERGENT-LOWP(p1={int(top1_prob * 100)}%)"
                abs_floor = LOW_PROB_FLOOR_ABS
                rel_floor = LOW_PROB_FLOOR_REL
                temps = (0.15, 0.22, 0.28)
            else:
                abs_floor = CONFIDENCE_FLOOR_ABS
                rel_floor = CONFIDENCE_FLOOR_REL
                temps = (0.20, 0.30, 0.35)

            qualified: list[tuple[str, float]] = [starters_with_probs[0]]
            for tok, prob in starters_with_probs[1:]:
                if prob >= abs_floor and prob >= (top1_prob * rel_floor):
                    qualified.append((tok, prob))

            active = qualified[: min(3, self._num_slots)]
            raw_results = await asyncio.gather(
                *(
                    self._stream_completion(
                        prompt=prompt + active[idx][0],
                        slot_id=idx,
                        temperature=temps[idx],
                        prefix_text=active[idx][0],
                        request_id=request_id,
                        branch_idx=idx,
                        on_partial=on_partial,
                    )
                    for idx in range(len(active))
                )
            )
            for idx, res in enumerate(raw_results):
                raw_full = active[idx][0] + res["raw_text"]
                phrase = clean_cut_branch(raw_full, res["hit_limit"])
                if phrase:
                    ending_map[phrase.lower()] = _detect_terminal_ending(
                    raw_full,
                    stopped_eos=bool(res.get("stopped_eos")),
                    ended_sentence=bool(res.get("ended_sentence")),
                    allow_ending=allow_ending,
                )
                    cleaned_branches.append(phrase)

            # Pairwise overlap (>65%) or repeat-bug replacement using qualified #4/#5;
            # if no distinct replacement exists, DROP the duplicate branch instead of keeping overlap=1.00 twins!
            extra_idx = len(active)
            for i in range(1, len(cleaned_branches)):
                cand = cleaned_branches[i]
                if not cand:
                    continue
                need_replace = has_word_repeat_bug(cand)
                if not need_replace:
                    si = content_word_set(cand)
                    for j in range(i):
                        if not cleaned_branches[j]:
                            continue
                        sj = content_word_set(cleaned_branches[j])
                        if si and sj and (len(si & sj) / min(len(si), len(sj))) > 0.65:
                            need_replace = True
                            break
                if not need_replace:
                    continue

                replaced = False
                while extra_idx < len(qualified):
                    alt_tok = qualified[extra_idx][0]
                    extra_idx += 1
                    alt_res = await self._stream_completion(
                        prompt=prompt + alt_tok,
                        slot_id=min(i, self._num_slots - 1),
                        temperature=0.35,
                        prefix_text=alt_tok,
                        request_id=request_id,
                        branch_idx=i,
                        on_partial=on_partial,
                    )
                    alt_raw = alt_tok + alt_res["raw_text"]
                    alt_phrase = clean_cut_branch(alt_raw, alt_res["hit_limit"])
                    if not alt_phrase or has_word_repeat_bug(alt_phrase):
                        continue
                    ending_map[alt_phrase.lower()] = _detect_terminal_ending(
                        alt_raw,
                        stopped_eos=bool(alt_res.get("stopped_eos")),
                        ended_sentence=bool(alt_res.get("ended_sentence")),
                        allow_ending=allow_ending,
                    )
                    sa = content_word_set(alt_phrase)
                    dup_alt = any(
                        cleaned_branches[j]
                        and sa
                        and (sj := content_word_set(cleaned_branches[j]))
                        and (len(sa & sj) / min(len(sa), len(sj))) > 0.65
                        for j in range(i)
                    )
                    if not dup_alt:
                        cleaned_branches[i] = alt_phrase
                        replaced = True
                        break
                if not replaced:
                    cleaned_branches[i] = ""

            cleaned_branches = [b for b in cleaned_branches if b]

        cleaned_branches = dedup_article_stripped(cleaned_branches)
        decode_ms = round((time.perf_counter() - t_decode0) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        allow_single = mode_tag.startswith("FACT-LOCKED")
        options: list[BranchOption] = []
        for phrase in cleaned_branches:
            ok_sp, sp_reason = is_speakable(phrase, allow_single_fact=allow_single)
            if not ok_sp:
                continue
            is_end, punct = ending_map.get(phrase.lower(), (False, ""))
            display_en = _format_display_branch(phrase, is_end, punct)
            options.append(
                BranchOption(
                    id=len(options) + 1,
                    en=display_en,
                    gloss=self._gloss.lookup(phrase),
                    speakable=ok_sp,
                    speak_reason=sp_reason,
                    is_ending=is_end,
                )
            )

        # Grounded Free-Decode Fallback: if every starter branch was filtered out, run 1 conservative
        # low-temp (0.15) unconstrained continuation anchored strictly to current prompt & context.
        if not options:
            fb_res = await self._stream_completion(
                prompt=prompt,
                slot_id=0,
                temperature=0.15,
                prefix_text="",
                request_id=request_id,
                branch_idx=0,
                on_partial=on_partial,
            )
            fb_phrase = clean_cut_branch(fb_res["raw_text"], fb_res["hit_limit"])
            ok_fb, _ = is_speakable(fb_phrase, allow_single_fact=False) if fb_phrase else (False, "empty")
            if fb_phrase and ok_fb and not contains_cjk(fb_phrase):
                fb_end, fb_punct = _detect_terminal_ending(
                    fb_res["raw_text"],
                    stopped_eos=bool(fb_res.get("stopped_eos")),
                    ended_sentence=bool(fb_res.get("ended_sentence")),
                    allow_ending=allow_ending,
                )
                fb_display = _format_display_branch(fb_phrase, fb_end, fb_punct)
                mode_tag = f"{mode_tag}+FALLBACK"
                options.append(
                    BranchOption(
                        id=1,
                        en=fb_display,
                        gloss=self._gloss.lookup(fb_phrase),
                        speakable=True,
                        speak_reason="grounded_fallback",
                        is_ending=fb_end,
                    )
                )

        self._diagnostics.record(
            "BRANCH_GEN_OK",
            ttft_ms=topk_ms,
            decode_ms=decode_ms,
        )
        max_ov = pairwise_max_overlap([o.en for o in options])
        log_event(
            "INFER/BRANCH",
            "completed",
            req=request_id,
            mode=mode_tag,
            branches=len(options),
            topk_ms=topk_ms,
            decode_ms=decode_ms,
            total_ms=total_ms,
            overlap=max_ov,
        )
        for opt in options:
            log_event(
                "INFER/BRANCH",
                f"  [{opt.id}] {opt.en}{' [END]' if opt.is_ending else ''}",
                gloss=opt.gloss or "-",
            )
        return BranchGenerationResult(
            request_id=request_id,
            mode=mode_tag,
            branches=options,
            topk_ms=topk_ms,
            decode_ms=decode_ms,
            total_ms=total_ms,
            max_overlap=max_ov,
        )

    async def _get_top_starters(
        self,
        *,
        prompt: str,
        spoken: str,
        slot_id: int,
        max_candidates: int,
        _allow_comma_step: bool = True,
    ) -> tuple[list[tuple[str, float]], float, float]:
        client = self._get_client()
        t0 = time.perf_counter()
        resp = await client.post(
            "/completion",
            json={
                "prompt": prompt,
                "n_predict": 1,
                "n_probs": STARTER_N_PROBS,
                "temperature": 0.2,
                "stream": False,
                "cache_prompt": True,
                "id_slot": slot_id,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        topk_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probs: list[dict[str, Any]] = []
        comp_probs = data.get("completion_probabilities") or data.get("probs") or []
        if comp_probs and isinstance(comp_probs, list) and isinstance(comp_probs[0], dict):
            probs = (
                comp_probs[0].get("top_logprobs")
                or comp_probs[0].get("top_probs")
                or comp_probs[0].get("probs")
                or []
            )

        # Discourse-marker comma step: after words like "First", "Second", "However", "Finally",
        # Qwen2.5-3B often puts 80-97% probability on "," (which is rejected as non-word).
        # Stepping past "," once (~15ms, KV-cached) unlocks all 3 real word starters cleanly!
        if _allow_comma_step and probs and spoken.strip() and spoken.strip()[-1].isalnum():
            first_item = probs[0]
            first_tok = str(
                first_item.get("token")
                or first_item.get("tok_str")
                or first_item.get("content")
                or ""
            )
            if "prob" in first_item and first_item["prob"] is not None:
                first_p = float(first_item["prob"])
            elif "logprob" in first_item and first_item["logprob"] is not None:
                first_p = math.exp(float(first_item["logprob"]))
            else:
                first_p = 0.0
            if first_tok.strip() == "," and first_p >= 0.35:
                sub_starters, sub_ms, sub_eos = await self._get_top_starters(
                    prompt=prompt + ",",
                    spoken=spoken + ",",
                    slot_id=slot_id,
                    max_candidates=max_candidates,
                    _allow_comma_step=False,
                )
                comma_starters = [(f",{st}", prob) for st, prob in sub_starters]
                return comma_starters, round(topk_ms + sub_ms, 2), sub_eos

        need_neg = needs_explicit_negation(spoken)
        starters: list[tuple[str, float]] = []
        seen: set[str] = set()
        weak_count = 0
        eos_prob = 0.0

        for item in probs:
            tok = str(item.get("token") or item.get("tok_str") or item.get("content") or "")
            if "prob" in item and item["prob"] is not None:
                p = float(item["prob"])
            elif "logprob" in item and item["logprob"] is not None:
                p = math.exp(float(item["logprob"]))
            else:
                p = 0.10

            if _is_eos_token(tok):
                eos_prob += p
                continue

            if len(starters) >= max_candidates:
                continue

            # Reject mid-word BPE suffix tokens (no leading space) when `spoken` ends on a word
            # (e.g. `"I just refactor"` + `"ied"` -> broken `"I just refactor ied"`).
            if spoken.strip() and spoken.strip()[-1].isalnum() and not tok[:1].isspace():
                continue

            cleaned = tok.strip()
            has_digit = any(ch.isdigit() for ch in cleaned)
            min_len = 1 if has_digit else 2
            if (
                len(cleaned) < min_len
                or contains_cjk(cleaned)
                or not _VALID_STARTER_RE.fullmatch(cleaned)
            ):
                continue
            norm = cleaned.lower()
            if norm in seen:
                continue

            if is_grammar_clash(spoken, norm, p):
                continue
            if need_neg and norm not in NEGATION_STARTERS and len(starters) >= 1:
                continue
            if norm in WEAK_STARTERS:
                if weak_count >= 1:
                    continue
                weak_count += 1

            seen.add(norm)
            needs_space = bool(prompt) and not prompt[-1].isspace()
            formatted_tok = f" {cleaned}" if needs_space else cleaned
            starters.append((formatted_tok, round(p, 4)))

        if not starters:
            c0 = str(data.get("content") or "").strip()
            needs_space = bool(prompt) and not prompt[-1].isspace()
            prefix_sp = " " if needs_space else ""
            if len(c0) >= 2 and not contains_cjk(c0):
                starters.append((f"{prefix_sp}{c0}", 0.50))
            else:
                starters.append((f"{prefix_sp}confirm", 0.10))

        return starters, topk_ms, min(1.0, round(eos_prob, 4))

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

                    # Never early-stop on decimal dots (e.g. "around 1." before "1 GB VRAM")
                    if len(words) >= 3 and re.search(r"(?<!\d)\.\s*$|[;?!]\s*$", acc):
                        early_stopped = True
                        if re.search(r"(?<!\d)\.\s*$|[?!]\s*$", acc):
                            ended_sentence = True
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
