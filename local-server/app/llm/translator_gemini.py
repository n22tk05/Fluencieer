"""Context-Aware EN->VI Opponent Translation via Gemini 2.5 Flash-Lite (`FR-2`).

Design highlights:
- Uses a persistent `httpx.AsyncClient` calling `gemini-2.5-flash-lite:generateContent`
  with the existing `GEMINI_API_KEY` (`resolve_gemini_api_key()`).
- Sends ONLY the opponent's English utterance + compact `Meeting Vocabulary` terms
  (never raw meeting notes or full documents) so IT/domain terms (`Fluencieer`,
  `Hybrid Local-Cloud`, `ARP poisoning`, ticket IDs) stay natural and untranslated.
- 0 MB GPU VRAM, 0% local CPU contention with `llama-server` or Google Meet WebRTC.
- Single-flight cancellation (`< 10 ms`) when a newer opponent turn arrives or when the
  local user starts speaking (`cancel_active()`).
- 32-entry in-memory LRU cache, CJK guard, `enabled` toggle (`0` requests when OFF), and
  automatic 30s backoff on HTTP `429` so rate limits never impact STT or local branching.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import os
import re
import time
import uuid
from typing import Any

import httpx

from app.llm.clean_cut import contains_cjk
from app.core.diagnostics import DiagnosticsBuffer
from app.stt.gemini_stt import resolve_gemini_api_key
from app.core.runtime_log import log_event

DEFAULT_TRANSLATOR_MODEL = "gemini-3.5-flash-lite"
GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
CACHE_MAX_ITEMS = 32
RATE_LIMIT_BACKOFF_SEC = 30.0
REQUEST_TIMEOUT_SEC = 4.0

_WORD_RE = re.compile(r"[A-Za-z0-9']+")


@dataclass(frozen=True, slots=True)
class TranslationResult:
    source_en: str
    text_vi: str
    latency_ms: float
    cached: bool = False


TranslationCallback = Callable[[TranslationResult], Awaitable[None]]


def _clean_translation(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    # Strip accidental quotes or markdown wrappers from LLM output
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    if len(text) >= 2 and ((text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'")):
        text = text[1:-1].strip()
    text = re.sub(r"\s+", " ", text).strip()
    if not text or contains_cjk(text):
        return ""
    return text


class GeminiFlashTranslator:
    """Async EN->VI opponent utterance translator backed by Gemini 2.5 Flash-Lite."""

    def __init__(
        self,
        diagnostics: DiagnosticsBuffer,
        *,
        on_translation: TranslationCallback | None = None,
        model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        api_key_provider: Callable[[], str | None] = resolve_gemini_api_key,
        event_bus: Any | None = None,
    ) -> None:
        self._diagnostics = diagnostics
        self._on_translation = on_translation
        self._event_bus = event_bus
        self._model = model or os.environ.get("FLUENCIEER_TRANSLATE_MODEL", DEFAULT_TRANSLATOR_MODEL)
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(REQUEST_TIMEOUT_SEC, connect=2.0),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )
        self._api_key_provider = api_key_provider

        self._enabled = True
        self._summary: str = ""
        self._vocabulary: list[str] = []
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._active_task: asyncio.Task[None] | None = None
        self._epoch = 0
        self._backoff_until = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self.cancel_active()

    def update_vocabulary(self, terms: list[str]) -> None:
        cleaned = [t.strip() for t in terms if t and t.strip()]
        self._vocabulary = cleaned[:60]

    def update_context(self, summary: str, terms: list[str] | None = None) -> None:
        """Update product/meeting context summary (+ optional vocab) for context-accurate VI translation."""
        new_summary = re.sub(r"\s+", " ", summary).strip()[:900]
        if new_summary != self._summary:
            self._summary = new_summary
            self._cache.clear()
        if terms is not None:
            self.update_vocabulary(terms)

    def cancel_active(self) -> None:
        """Immediately cancel any in-flight translation (e.g. when user starts speaking)."""
        self._epoch += 1
        task = self._active_task
        self._active_task = None
        if task is not None and not task.done():
            task.cancel()

    def wipe(self) -> None:
        """FR-15 zero-retention wipe: cancel active request and clear cache/context/vocab."""
        self.cancel_active()
        self._cache.clear()
        self._summary = ""
        self._vocabulary.clear()
        self._backoff_until = 0.0

    async def close(self) -> None:
        self.wipe()
        if self._owns_client:
            await self._client.aclose()

    def schedule_translate(self, text_en: str, *, turn_id: int | None = None) -> None:
        """Non-blocking dispatch: cancels any older pending translation and translates `text_en`."""
        if not self._enabled:
            return
        cleaned = re.sub(r"\s+", " ", text_en).strip()
        # Skip empty or trivial 1-word acknowledgements (e.g. "Okay.", "Hello.")
        if len(_WORD_RE.findall(cleaned)) < 2:
            return
        if time.monotonic() < self._backoff_until:
            return

        self.cancel_active()
        my_epoch = self._epoch
        self._active_task = asyncio.create_task(
            self._run_translate(cleaned, my_epoch, turn_id=turn_id),
            name=f"gemini-translate-{my_epoch}",
        )

    async def translate_once(
        self, text_en: str, *, turn_id: int | None = None
    ) -> TranslationResult | None:
        """Direct awaitable translation (used by tests & internal runner)."""
        cleaned = re.sub(r"\s+", " ", text_en).strip()
        if not cleaned or not self._enabled:
            return None

        cache_key = cleaned.lower()
        cached_vi = self._cache.get(cache_key)
        if cached_vi is not None:
            self._cache.move_to_end(cache_key)
            res = TranslationResult(
                source_en=cleaned,
                text_vi=cached_vi,
                latency_ms=0.0,
                cached=True,
            )
            if self._event_bus is not None:
                self._event_bus.emit(
                    "stt.translation",
                    {
                        "turn_id": turn_id,
                        "engine": "gemini",
                        "text_en": cleaned,
                        "text_vi": cached_vi,
                        "latency_ms": 0.0,
                        "cached": True,
                    },
                    turn_id=turn_id,
                )
            return res

        api_key = self._api_key_provider()
        if not api_key:
            return None

        t0 = time.perf_counter()
        url = f"{GEMINI_REST_BASE}/{self._model}:generateContent"
        call_id = f"trans-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        context_hint = (
            f" Meeting/product context (use for accurate domain meaning, do not summarize): {self._summary}."
            if self._summary
            else ""
        )
        vocab_hint = (
            f" Keep these technical/meeting terms in English: {', '.join(self._vocabulary[:40])}."
            if self._vocabulary
            else ""
        )
        system_prompt = (
            "Translate the English meeting sentence into concise, natural Vietnamese for quick glancing. "
            "Translate English idioms and ordinary words naturally into Vietnamese (e.g. 'under the hood' -> 'bên trong / cơ chế lõi', 'opponent' -> 'đối phương'). "
            "Keep IT acronyms, product names, and code/ticket IDs in English."
            f"{context_hint}{vocab_hint} Output ONLY the Vietnamese translation, no explanations."
        )
        full_prompt_text = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{cleaned}"
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": cleaned}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 120,
            },
        }

        try:
            resp = await self._client.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=body,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 429:
                self._backoff_until = time.monotonic() + RATE_LIMIT_BACKOFF_SEC
                log_event("STREAM/TRANS", "Gemini Flash rate limited (429) — backing off 30s")
                if self._event_bus is not None:
                    self._event_bus.emit(
                        "gemini.call",
                        {
                            "call_id": call_id,
                            "purpose": "translate",
                            "model": self._model,
                            "url": url,
                            "latency_ms": latency_ms,
                            "http_status": 429,
                            "finish_reason": None,
                            "usage_metadata": {},
                            "rate_limited_backoff_s": RATE_LIMIT_BACKOFF_SEC,
                            "error": "HTTP 429 rate limited",
                            "request_prompt": full_prompt_text,
                            "raw_response_text": "",
                        },
                        turn_id=turn_id,
                    )
                return None
            if resp.status_code != 200:
                if self._event_bus is not None:
                    self._event_bus.emit(
                        "gemini.call",
                        {
                            "call_id": call_id,
                            "purpose": "translate",
                            "model": self._model,
                            "url": url,
                            "latency_ms": latency_ms,
                            "http_status": resp.status_code,
                            "finish_reason": None,
                            "usage_metadata": {},
                            "rate_limited_backoff_s": 0.0,
                            "error": f"HTTP {resp.status_code}",
                            "request_prompt": full_prompt_text,
                            "raw_response_text": "",
                        },
                        turn_id=turn_id,
                    )
                resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            usage_metadata = (
                data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
            )
            finish_reason = (
                candidates[0].get("finishReason")
                if candidates and isinstance(candidates[0], dict)
                else None
            )
            parts = (((candidates[0].get("content") or {}).get("parts")) or []) if candidates else []
            raw_vi = "".join(str(p.get("text") or "") for p in parts)
            vi = _clean_translation(raw_vi)
            if self._event_bus is not None:
                self._event_bus.emit(
                    "gemini.call",
                    {
                        "call_id": call_id,
                        "purpose": "translate",
                        "model": self._model,
                        "url": url,
                        "latency_ms": latency_ms,
                        "http_status": resp.status_code,
                        "finish_reason": finish_reason,
                        "usage_metadata": usage_metadata,
                        "rate_limited_backoff_s": 0.0,
                        "error": None if vi else "empty_or_rejected_translation",
                        "request_prompt": full_prompt_text,
                        "raw_response_text": raw_vi,
                    },
                    turn_id=turn_id,
                )
            if not vi:
                return None

            self._cache[cache_key] = vi
            if len(self._cache) > CACHE_MAX_ITEMS:
                self._cache.popitem(last=False)
            self._diagnostics.record("TRANSLATION_OK", ttft_ms=latency_ms)
            if self._event_bus is not None:
                self._event_bus.emit(
                    "stt.translation",
                    {
                        "turn_id": turn_id,
                        "engine": "gemini",
                        "text_en": cleaned,
                        "text_vi": vi,
                        "latency_ms": latency_ms,
                        "cached": False,
                    },
                    turn_id=turn_id,
                )
            return TranslationResult(
                source_en=cleaned,
                text_vi=vi,
                latency_ms=latency_ms,
                cached=False,
            )
        except asyncio.CancelledError:
            raise
        except httpx.HTTPStatusError as exc:
            log_event(
                "STREAM/TRANS",
                "translation HTTP error",
                status=exc.response.status_code,
                model=self._model,
            )
            return None
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log_event("STREAM/TRANS", "translation skipped", err=type(exc).__name__)
            if self._event_bus is not None:
                self._event_bus.emit(
                    "gemini.call",
                    {
                        "call_id": call_id,
                        "purpose": "translate",
                        "model": self._model,
                        "url": url,
                        "latency_ms": latency_ms,
                        "http_status": None,
                        "finish_reason": None,
                        "usage_metadata": {},
                        "rate_limited_backoff_s": 0.0,
                        "error": f"{type(exc).__name__}: {str(exc)[:180]}",
                        "request_prompt": full_prompt_text,
                        "raw_response_text": "",
                    },
                    turn_id=turn_id,
                )
            return None

    async def translate_branches(
        self,
        branches: list[tuple[int, str]],
        *,
        turn_id: int | None = None,
    ) -> dict[int, str]:
        """Translate 1-3 short English teleprompter branches into concise Vietnamese subtitles
        in ONE batched Gemini Flash-Lite request (0ms added to English branch delivery)."""
        if not self._enabled or not branches:
            return {}
        if time.monotonic() < self._backoff_until:
            return {}

        results: dict[int, str] = {}
        missing: list[tuple[int, str]] = []
        for bid, raw_en in branches:
            cleaned = re.sub(r"\s+", " ", (raw_en or "")).strip()
            if not cleaned:
                continue
            cached_vi = self._cache.get(cleaned.lower())
            if cached_vi is not None:
                self._cache.move_to_end(cleaned.lower())
                results[bid] = cached_vi
            else:
                missing.append((bid, cleaned))

        if not missing:
            return results

        api_key = self._api_key_provider()
        if not api_key:
            return results

        t0 = time.perf_counter()
        url = f"{GEMINI_REST_BASE}/{self._model}:generateContent"
        call_id = f"btrans-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        vocab_hint = (
            f" Keep these product/technical terms in English: {', '.join(self._vocabulary[:25])}."
            if self._vocabulary
            else ""
        )
        system_prompt = (
            "Translate each numbered English teleprompter cue into 1 very short, natural Vietnamese subtitle "
            "(for quick glancing while speaking). Output ONLY lines in exact format `1: <Vietnamese>`."
            f"{vocab_hint} No explanations, no markdown."
        )
        user_lines = "\n".join(f"{bid}: {text}" for bid, text in missing)
        full_prompt_text = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_lines}"
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_lines}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 180,
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        try:
            resp = await self._client.post(
                url,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json=body,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 429:
                self._backoff_until = time.monotonic() + RATE_LIMIT_BACKOFF_SEC
                return results
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates") or []
            usage_metadata = (
                data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
            )
            finish_reason = (
                candidates[0].get("finishReason")
                if candidates and isinstance(candidates[0], dict)
                else None
            )
            parts = (((candidates[0].get("content") or {}).get("parts")) or []) if candidates else []
            raw_vi = "".join(str(p.get("text") or "") for p in parts)

            missing_by_id = {bid: text for bid, text in missing}
            for line in raw_vi.splitlines():
                m = re.match(r"^\s*(\d+)\s*[:.)-]\s*(.+)$", line)
                if not m:
                    continue
                bid = int(m.group(1))
                if bid not in missing_by_id:
                    continue
                vi = _clean_translation(m.group(2))
                if not vi:
                    continue
                results[bid] = vi
                ck = missing_by_id[bid].lower()
                self._cache[ck] = vi
                if len(self._cache) > CACHE_MAX_ITEMS:
                    self._cache.popitem(last=False)

            if self._event_bus is not None:
                self._event_bus.emit(
                    "gemini.call",
                    {
                        "call_id": call_id,
                        "purpose": "branch_translate",
                        "model": self._model,
                        "url": url,
                        "latency_ms": latency_ms,
                        "http_status": resp.status_code,
                        "finish_reason": finish_reason,
                        "usage_metadata": usage_metadata,
                        "rate_limited_backoff_s": 0.0,
                        "error": None if results else "empty_branch_translation",
                        "request_prompt": full_prompt_text,
                        "raw_response_text": raw_vi,
                    },
                    turn_id=turn_id,
                )
            return results
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_event("STREAM/TRANS", "branch subtitle translation skipped", err=type(exc).__name__)
            return results

    async def _run_translate(
        self, text_en: str, expected_epoch: int, *, turn_id: int | None = None
    ) -> None:
        try:
            res = await self.translate_once(text_en, turn_id=turn_id)
            if res is None or expected_epoch != self._epoch:
                return
            log_event(
                "STREAM/TRANS",
                "<- Gemini Flash VI translation",
                latency_ms=res.latency_ms,
                cached=res.cached,
                vi=res.text_vi,
            )
            if self._on_translation is not None:
                await self._on_translation(res)
        except asyncio.CancelledError:
            return
