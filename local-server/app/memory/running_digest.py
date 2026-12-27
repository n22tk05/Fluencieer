"""Background Running Digest & Live Graph Delta compressor for Fluencieer (2-tier memory + Phase 2).

Design highlights:
- Compresses batches of older verbatim turns (`Partner:` / `Me:`) into a compact
  running digest (`<= 240` tokens) using Gemini REST (`gemini-3.5-flash-lite`),
  keeping **0 MB GPU VRAM** and **0% CPU contention** with `Qwen2.5-3B`.
- Optionally piggybacks Phase-2 **Live Graph Delta** extraction (`override` / `gap` / `final`
  + `partner_live` / `user_commitment`) inside the SAME background Gemini call when
  `extract_graph_delta=True` or `graph_summary` is provided, degrading cleanly to digest-only
  on HTTP 429, timeout, or invalid JSON.
- Runs strictly off the hot path via single-flight guard; callers stage the digest into
  `ContextManager.stage_pending_digest()` and the graph delta into
  `GraphRetriever.queue_pending_delta()`, merging atomically ONLY at `TURN_END`.
- Tracks both speakers across any industry (IT, B2B Sales, Finance, HR, Consulting, Ops),
  preserving concrete facts, decisions, open tensions, and repeated topics (`[topic x2]`).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.runtime_log import log_event
from app.stt.gemini_stt import resolve_gemini_api_key

DEFAULT_DIGEST_MODEL = "gemini-3.5-flash-lite"
GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
REQUEST_TIMEOUT_SEC = 5.0
RATE_LIMIT_BACKOFF_SEC = 30.0
MAX_OUTPUT_TOKENS = 260
MAX_OUTPUT_TOKENS_WITH_DELTA = 560
MAX_DIGEST_CHARS = 1100
MAX_DELTA_OPERATIONS = 8

_VALID_DELTA_OPS = frozenset({"add_fact", "override_fact", "add_gap", "resolve_gap", "add_node"})
_VALID_DELTA_NODE_TYPES = frozenset({"subject", "problem", "mechanism", "evidence", "boundary", "action"})
_VALID_DELTA_ORIGINS = frozenset({"partner_live", "user_commitment", "doc"})
_VALID_DELTA_CHANGES = frozenset({"override", "gap", "final"})

_DIGEST_SYSTEM_PROMPT = (
    "You maintain a compact running digest of an ongoing live meeting for a speaking assistant. "
    "Merge the previous digest with the new turns from BOTH speakers (`Partner` and `Me`). "
    "Rules:\n"
    "- Output 3 to 6 concise bullet points in plain English (under 180 words total).\n"
    "- Preserve concrete names, numbers, pricing/terms, decisions, objections, and unanswered questions from BOTH speakers.\n"
    "- If a topic or issue was mentioned multiple times, tag its repeat count like `[topic x2]` or `[topic x3]`.\n"
    "- Never invent facts, never add greetings or commentary, and drop small talk / filler."
)

_DIGEST_AND_DELTA_SYSTEM_PROMPT = (
    "You maintain a compact running meeting digest AND extract incremental Live Knowledge Graph deltas "
    "from an ongoing meeting across any domain (IT, sales, finance, HR, operations, consulting).\n"
    "Return ONLY valid JSON matching this exact schema:\n"
    "{\n"
    '  "digest": "- concise bullet 1\\n- concise bullet 2",\n'
    '  "graph_delta": {\n'
    '    "operations": [\n'
    "      {\n"
    '        "op": "add_fact|override_fact|add_gap|resolve_gap|add_node",\n'
    '        "node_id": "existing node id or empty string",\n'
    '        "node_title": "short topic title",\n'
    '        "node_type": "subject|problem|mechanism|evidence|boundary|action",\n'
    '        "origin": "partner_live|user_commitment",\n'
    '        "change": "override|gap|final",\n'
    '        "text": "natural spoken English fact (<= 22 words)",\n'
    '        "doc_value": "prepared doc value if contradicting/gap else empty string",\n'
    '        "live_value": "partner or agreed live value else empty string",\n'
    '        "target_fact_hint": "short snippet of existing doc fact if overriding/resolving",\n'
    '        "bilateral_confirmed": false\n'
    "      }\n"
    "    ]\n"
    "  }\n"
    "}\n"
    "Rules:\n"
    "- `digest`: 3 to 6 concise English bullets (< 180 words), merging previous digest + new turns from BOTH speakers, tagging repeats like `[topic x2]`.\n"
    "- `graph_delta.operations`: emit ONLY genuine new live facts, contradictions, constraints, or settled agreements (empty list `[]` if none).\n"
    "- Use `override_fact` (`change: override`) when a live fact clearly supersedes an outdated doc fact.\n"
    "- Use `add_gap` (`change: gap`) when Partner reveals a tension/mismatch against doc facts (e.g. different budget, system, timeline) where BOTH sides remain true; populate both `doc_value` and `live_value`.\n"
    "- Use `resolve_gap` (`change: final`) ONLY when BOTH Partner AND Me explicitly agreed/confirmed the resolution in the turns; set `bilateral_confirmed: true` ONLY with explicit bilateral confirmation.\n"
    "- Never invent numbers, terms, or commitments not explicitly spoken."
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
    """Result of compressing a batch of oldest dialogue turns (plus optional live graph delta)."""

    text: str
    compressed_until_idx: int
    source: str  # "gemini" | "local_fallback"
    latency_ms: float
    graph_delta: dict[str, Any] | None = None


def _format_turns(turns: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    for role, text in turns:
        speaker = "Partner" if role == "opponent" else "Me"
        clean = re.sub(r"\s+", " ", text).strip()
        if clean:
            lines.append(f"{speaker}: {clean}")
    return "\n".join(lines)


def sanitize_graph_delta(raw_delta: Any) -> dict[str, Any] | None:
    """Validate and sanitize a raw `graph_delta` JSON object into a safe operations envelope."""
    if not isinstance(raw_delta, dict):
        return None
    raw_ops = raw_delta.get("operations")
    if not isinstance(raw_ops, list):
        return None

    clean_ops: list[dict[str, Any]] = []
    for item in raw_ops:
        if len(clean_ops) >= MAX_DELTA_OPERATIONS:
            break
        if not isinstance(item, dict):
            continue
        op = str(item.get("op") or "").strip().lower()
        if op not in _VALID_DELTA_OPS:
            continue

        node_id = str(item.get("node_id") or "").strip()[:64]
        node_title = re.sub(r"\s+", " ", str(item.get("node_title") or "")).strip()[:120]
        raw_ntype = str(item.get("node_type") or "subject").strip().lower()
        node_type = raw_ntype if raw_ntype in _VALID_DELTA_NODE_TYPES else "subject"

        raw_origin = str(item.get("origin") or "partner_live").strip().lower()
        origin = raw_origin if raw_origin in _VALID_DELTA_ORIGINS else "partner_live"

        raw_change = str(item.get("change") or "").strip().lower()
        change: str | None = raw_change if raw_change in _VALID_DELTA_CHANGES else None
        if op == "override_fact":
            change = "override"
        elif op == "add_gap":
            change = "gap"
        elif op == "resolve_gap":
            change = "final"

        text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()[:220]
        doc_value = re.sub(r"\s+", " ", str(item.get("doc_value") or "")).strip()[:140]
        live_value = re.sub(r"\s+", " ", str(item.get("live_value") or "")).strip()[:140]
        target_fact_hint = re.sub(r"\s+", " ", str(item.get("target_fact_hint") or "")).strip()[:140]
        bilateral_confirmed = bool(item.get("bilateral_confirmed", False))

        if not text and not (doc_value and live_value):
            continue
        if not node_id and not node_title:
            continue

        clean_op: dict[str, Any] = {
            "op": op,
            "node_id": node_id,
            "node_title": node_title,
            "node_type": node_type,
            "origin": origin,
            "change": change,
            "text": text,
            "doc_value": doc_value,
            "live_value": live_value,
            "target_fact_hint": target_fact_hint,
            "bilateral_confirmed": bilateral_confirmed,
        }
        edge_to = str(item.get("edge_to") or "").strip()[:64]
        edge_rel = str(item.get("edge_rel") or "").strip().lower()[:32]
        if edge_to:
            clean_op["edge_to"] = edge_to
        if edge_rel:
            clean_op["edge_rel"] = edge_rel
        clean_ops.append(clean_op)

    if not clean_ops:
        return None
    return {"operations": clean_ops, "source": "gemini"}


def _parse_digest_and_delta(raw_text: str) -> tuple[str, dict[str, Any] | None]:
    """Parse combined JSON `{digest, graph_delta}` safely; degrade to plain digest on invalid JSON."""
    cleaned = raw_text.strip()
    if not cleaned:
        return "", None
    unfenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(unfenced)
    except Exception:
        # Invalid JSON -> degrade gracefully to digest-only text if it looks like plain bullets/prose
        if unfenced.startswith("{"):
            return "", None
        return unfenced[:MAX_DIGEST_CHARS].rstrip(), None

    if not isinstance(parsed, dict):
        return "", None

    raw_digest = parsed.get("digest")
    digest_str = ""
    if isinstance(raw_digest, str):
        digest_str = raw_digest.strip()
    elif isinstance(raw_digest, list):
        bullets = [str(x).strip() for x in raw_digest if isinstance(x, str) and str(x).strip()]
        digest_str = "\n".join(b if b.startswith("-") else f"- {b}" for b in bullets)

    if len(digest_str) > MAX_DIGEST_CHARS:
        digest_str = digest_str[:MAX_DIGEST_CHARS].rstrip()

    delta = sanitize_graph_delta(parsed.get("graph_delta"))
    return digest_str, delta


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
    """Single-flight background Gemini REST compressor (+ optional Phase-2 Live Graph delta)."""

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
        graph_summary: str = "",
        extract_graph_delta: bool = False,
    ) -> DigestResult | None:
        """Compress `turns` into an updated digest (and optional live `graph_delta`).

        Returns `None` if another run is already in flight or `turns` is empty.
        """
        if not turns:
            return None
        if self._in_flight_lock.locked():
            return None
        effective_tid = turn_id if turn_id is not None else self._current_turn_id
        want_delta = bool(extract_graph_delta or (graph_summary and graph_summary.strip()))

        async with self._in_flight_lock:
            t0 = time.perf_counter()
            now = time.monotonic()
            api_key = self._get_api_key()
            backoff_rem = max(0.0, self._rate_limited_until - now)
            self.last_rate_limited_backoff_s = round(backoff_rem, 2)
            can_call_gemini = bool(api_key) and now >= self._rate_limited_until

            if can_call_gemini and api_key:
                if want_delta:
                    text, delta = await self._call_gemini_with_delta(
                        previous_digest,
                        turns,
                        api_key,
                        graph_summary=graph_summary,
                        turn_id=effective_tid,
                    )
                else:
                    text = await self._call_gemini(
                        previous_digest, turns, api_key, turn_id=effective_tid
                    )
                    delta = None

                if text:
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    ops_count = len((delta or {}).get("operations", []))
                    log_event(
                        "DIGEST",
                        f"compressed {len(turns)} turns via {self._model} | until={compressed_until_idx} | delta_ops={ops_count} | {latency_ms}ms",
                    )
                    return DigestResult(
                        text=text,
                        compressed_until_idx=compressed_until_idx,
                        source="gemini",
                        latency_ms=latency_ms,
                        graph_delta=delta,
                    )

            fallback_text = build_fallback_digest(previous_digest, turns)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return DigestResult(
                text=fallback_text,
                compressed_until_idx=compressed_until_idx,
                source="local_fallback",
                latency_ms=latency_ms,
                graph_delta=None,
            )

    async def _post_gemini_raw(
        self,
        *,
        system_prompt: str,
        user_payload: str,
        api_key: str,
        max_output_tokens: int,
        json_mode: bool,
        turn_id: int | None,
    ) -> str:
        full_prompt_text = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_payload}"
        url = f"{GEMINI_REST_BASE}/{self._model}:generateContent"
        call_id = f"digest-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
        gen_cfg: dict[str, Any] = {
            "temperature": 0.1,
            "maxOutputTokens": max_output_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        body: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
            "generationConfig": gen_cfg,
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
        raw_text = await self._post_gemini_raw(
            system_prompt=_DIGEST_SYSTEM_PROMPT,
            user_payload=user_payload,
            api_key=api_key,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            json_mode=False,
            turn_id=turn_id,
        )
        if not raw_text:
            return ""
        if len(raw_text) > MAX_DIGEST_CHARS:
            raw_text = raw_text[:MAX_DIGEST_CHARS].rstrip()
        return raw_text

    async def _call_gemini_with_delta(
        self,
        previous_digest: str,
        turns: list[tuple[str, str]],
        api_key: str,
        *,
        graph_summary: str = "",
        turn_id: int | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        formatted_turns = _format_turns(turns)
        if not formatted_turns:
            return "", None

        prev_block = previous_digest.strip() or "(none yet)"
        graph_block = (graph_summary or "").strip()[:1800] or "(no graph nodes yet)"
        user_payload = (
            f"Current Knowledge Graph Nodes (id | type | title | key facts):\n{graph_block}\n\n"
            f"Previous Running Digest:\n{prev_block}\n\n"
            f"New Turns to Fold In:\n{formatted_turns}\n\n"
            "Return valid JSON with `digest` and `graph_delta`."
        )
        raw_text = await self._post_gemini_raw(
            system_prompt=_DIGEST_AND_DELTA_SYSTEM_PROMPT,
            user_payload=user_payload,
            api_key=api_key,
            max_output_tokens=MAX_OUTPUT_TOKENS_WITH_DELTA,
            json_mode=True,
            turn_id=turn_id,
        )
        if not raw_text:
            return "", None
        return _parse_digest_and_delta(raw_text)

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()
