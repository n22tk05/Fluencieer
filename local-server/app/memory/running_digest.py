"""Background Running Digest compressor for Fluencieer Step 2B (2-tier memory).

Design highlights:
- Compresses batches of older verbatim turns (`Partner:` / `Me:`) into a compact
  running digest (`<= 240` tokens) using Gemini REST (`gemini-3.5-flash-lite`),
  keeping **0 MB GPU VRAM** and **0% CPU contention** with `Qwen2.5-3B`.
- Runs strictly off the hot path via single-flight guard; callers stage the result
  into `ContextManager.stage_pending_digest()` and swap atomically only at `TURN_END`
  so llama.cpp KV-cache stays hot across multiple turns.
- Tracks both speakers, concrete facts/decisions, open questions, and repeated topics
  (e.g. `[STT delay x2]`).
- Deterministic `build_fallback_digest()` when `GEMINI_API_KEY` is missing, rate-limited
  (30s backoff on HTTP `429`), timed out (`5.0s`), or fails.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from app.stt.gemini_stt import resolve_gemini_api_key
from app.core.runtime_log import log_event

DEFAULT_DIGEST_MODEL = "gemini-3.5-flash-lite"
GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
REQUEST_TIMEOUT_SEC = 5.0
RATE_LIMIT_BACKOFF_SEC = 30.0
MAX_OUTPUT_TOKENS = 260
MAX_DIGEST_CHARS = 1100

_DIGEST_SYSTEM_PROMPT = (
    "You maintain a compact running digest of an ongoing technical meeting for a live speaking helper. "
    "Merge the previous digest with the new turns from BOTH speakers (`Partner` and `Me`). "
    "Rules:\n"
    "- Output 3 to 6 concise bullet points in plain English (under 180 words total).\n"
    "- Preserve concrete names, metrics, decisions, blockers, and unanswered questions from BOTH speakers.\n"
    "- If a topic or issue was mentioned multiple times, tag its repeat count like `[topic x2]` or `[topic x3]`.\n"
    "- Never invent facts, never add greetings or commentary, and drop small talk / filler."
)

_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
        "will", "would", "could", "should", "about", "there", "their", "which",
        "when", "where", "what", "were", "been", "being", "into", "onto", "also",
        "just", "very", "more", "some", "than", "then", "them", "they", "your",
        "ours", "only", "both", "each", "other", "here", "does", "done", "make",
        "need", "want", "okay", "yeah", "well", "like", "now", "are", "was", "not",
        "can", "you", "all", "but", "how", "why", "who", "our", "out", "its", "did",
    }
)
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}")


@dataclass(frozen=True, slots=True)
class DigestResult:
    """Result of compressing a batch of oldest dialogue turns."""

    text: str
    compressed_until_idx: int
    source: str  # "gemini" | "local_fallback"
    latency_ms: float


def _format_turns(turns: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    for role, text in turns:
        speaker = "Partner" if role == "opponent" else "Me"
        clean = re.sub(r"\s+", " ", text).strip()
        if clean:
            lines.append(f"{speaker}: {clean}")
    return "\n".join(lines)


def build_fallback_digest(
    previous_digest: str,
    turns: list[tuple[str, str]],
) -> str:
    """Deterministic zero-LLM fallback compressor when Gemini is unavailable."""
    bullets: list[str] = []
    prev = (previous_digest or "").strip()
    if prev:
        for line in prev.splitlines():
            stripped = line.strip()
            if stripped and not stripped.lstrip("- ").lower().startswith("repeated:"):
                bullets.append(stripped if stripped.startswith("-") else f"- {stripped}")

    word_counts: Counter[str] = Counter()
    for role, text in turns:
        speaker = "Partner" if role == "opponent" else "Me"
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            continue
        snippet = clean[:140].rstrip()
        if len(clean) > 140:
            snippet += "..."
        bullets.append(f"- {speaker}: {snippet}")
        for w in _WORD_RE.findall(clean.lower()):
            if w not in _STOP_WORDS:
                word_counts[w] += 1

    # Keep the newest bullets within character budget while preserving earliest anchor.
    if len(bullets) > 7:
        bullets = bullets[:1] + bullets[-6:]

    repeated = [f"{w} x{c}" for w, c in word_counts.most_common(3) if c >= 2]
    if repeated:
        bullets.append(f"- Repeated: {', '.join(repeated)}")

    merged = "\n".join(bullets)
    if len(merged) > MAX_DIGEST_CHARS:
        merged = merged[-MAX_DIGEST_CHARS:].lstrip()
        nl = merged.find("\n")
        if nl > 0:
            merged = merged[nl + 1 :].lstrip()
    return merged.strip()


class RunningDigestBuilder:
    """Single-flight background Gemini REST compressor for `ContextManager`."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient | None = None,
        api_key_provider: Callable[[], str | None] | None = None,
        model: str | None = None,
        timeout_sec: float = REQUEST_TIMEOUT_SEC,
        event_bus: Any | None = None,
    ) -> None:
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(timeout=timeout_sec)
        self._get_api_key = api_key_provider or resolve_gemini_api_key
        self._event_bus = event_bus
        self._model = (
            model
            or os.environ.get("FLUENCIEER_DIGEST_MODEL", "").strip()
            or os.environ.get("FLUENCIEER_TRANSLATE_MODEL", "").strip()
            or os.environ.get("FLUENCIEER_TRANSLATOR_MODEL", "").strip()
            or DEFAULT_DIGEST_MODEL
        )
        self._timeout_sec = timeout_sec
        self._rate_limited_until: float = 0.0
        self._in_flight_lock = asyncio.Lock()
        self.last_rate_limited_backoff_s: float = 0.0
        self._current_turn_id: int | None = None

    def set_turn_id(self, turn_id: int | None) -> None:
        self._current_turn_id = turn_id

    @property
    def is_running(self) -> bool:
        return self._in_flight_lock.locked()

    async def compress(
        self,
        previous_digest: str,
        turns: list[tuple[str, str]],
        *,
        compressed_until_idx: int,
        turn_id: int | None = None,
    ) -> DigestResult | None:
        """Compress `turns` into an updated digest. Returns `None` if another run is in flight."""
        if not turns:
            return None
        if self._in_flight_lock.locked():
            return None
        effective_tid = turn_id if turn_id is not None else self._current_turn_id

        async with self._in_flight_lock:
            t0 = time.perf_counter()
            now = time.monotonic()
            api_key = self._get_api_key()
            backoff_rem = max(0.0, self._rate_limited_until - now)
            self.last_rate_limited_backoff_s = round(backoff_rem, 2)
            can_call_gemini = bool(api_key) and now >= self._rate_limited_until

            if can_call_gemini and api_key:
                text = await self._call_gemini(
                    previous_digest, turns, api_key, turn_id=effective_tid
                )
                if text:
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    log_event(
                        "DIGEST",
                        f"compressed {len(turns)} turns via {self._model} | until={compressed_until_idx} | {latency_ms}ms",
                    )
                    return DigestResult(
                        text=text,
                        compressed_until_idx=compressed_until_idx,
                        source="gemini",
                        latency_ms=latency_ms,
                    )

            fallback_text = build_fallback_digest(previous_digest, turns)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return DigestResult(
                text=fallback_text,
                compressed_until_idx=compressed_until_idx,
                source="local_fallback",
                latency_ms=latency_ms,
            )

    async def _call_gemini(
        self,
        previous_digest: str,
        turns: list[tuple[str, str]],
        api_key: str,
        *,
        turn_id: int | None = None,
    ) -> str:
        formatted_turns = _format_turns(turns)
        if not formatted_turns:
            return ""

        prev_block = previous_digest.strip() or "(none yet)"
        user_payload = (
            f"Previous Running Digest:\n{prev_block}\n\n"
            f"New Turns to Fold In:\n{formatted_turns}\n\n"
            "Return the updated Running Digest bullets only."
        )
        full_prompt_text = f"[SYSTEM]\n{_DIGEST_SYSTEM_PROMPT}\n\n[USER]\n{user_payload}"
        url = f"{GEMINI_REST_BASE}/{self._model}:generateContent"
        call_id = f"digest-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        body: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": _DIGEST_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": MAX_OUTPUT_TOKENS,
            },
        }
        t0 = time.perf_counter()
        try:
            resp = await self._client.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json=body,
                timeout=self._timeout_sec,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code == 429:
                self._rate_limited_until = time.monotonic() + RATE_LIMIT_BACKOFF_SEC
                self.last_rate_limited_backoff_s = RATE_LIMIT_BACKOFF_SEC
                log_event("DIGEST", f"Gemini 429 -> backoff {RATE_LIMIT_BACKOFF_SEC:.0f}s (using fallback)")
                if self._event_bus is not None:
                    self._event_bus.emit(
                        "gemini.call",
                        {
                            "call_id": call_id,
                            "purpose": "running_digest",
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
                return ""
            if resp.status_code != 200:
                if self._event_bus is not None:
                    self._event_bus.emit(
                        "gemini.call",
                        {
                            "call_id": call_id,
                            "purpose": "running_digest",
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
            parts = candidates[0].get("content", {}).get("parts") or [] if candidates else []
            raw_text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
            if self._event_bus is not None:
                self._event_bus.emit(
                    "gemini.call",
                    {
                        "call_id": call_id,
                        "purpose": "running_digest",
                        "model": self._model,
                        "url": url,
                        "latency_ms": latency_ms,
                        "http_status": resp.status_code,
                        "finish_reason": finish_reason,
                        "usage_metadata": usage_metadata,
                        "rate_limited_backoff_s": 0.0,
                        "error": None if raw_text else "empty_response",
                        "request_prompt": full_prompt_text,
                        "raw_response_text": raw_text,
                    },
                    turn_id=turn_id,
                )
            if not raw_text:
                return ""
            if len(raw_text) > MAX_DIGEST_CHARS:
                raw_text = raw_text[:MAX_DIGEST_CHARS].rstrip()
            return raw_text
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            log_event("DIGEST", f"Gemini failed -> local_fallback | {type(exc).__name__}")
            if self._event_bus is not None:
                self._event_bus.emit(
                    "gemini.call",
                    {
                        "call_id": call_id,
                        "purpose": "running_digest",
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
            return ""

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()
