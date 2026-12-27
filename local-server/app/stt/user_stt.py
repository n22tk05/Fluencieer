"""Configurable User STT Engine Factory (`FLUENCIEER_USER_STT=deepgram|whisper|gemini`).

Provides a unified async interface matching `GeminiLiveSttProxy`:
- `deepgram`: Deepgram Nova-3 Streaming WSS (`wss://api.deepgram.com/v1/listen`) with
  `smart_format=true`, `punctuate=true`, `interim_results=true`, and Nova-3 `keyterm`
  boosting (low latency ~150-250ms, strong non-native English accuracy & punctuation).
- `whisper`: Local CPU INT8 `faster-whisper` (`small.en` default, 0 MB VRAM, 100% offline).
- `gemini`: Existing `GeminiLiveSttProxy` (`gemini-3.5-transcribe-live` Dual-Socket WSS).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlencode

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from app.core.diagnostics import DiagnosticsBuffer
from app.stt.gemini_stt import (
    BATCH_BYTES,
    MAX_PENDING_PCM_BYTES,
    SAMPLE_RATE,
    GeminiLiveSttProxy,
    SttDegradedCallback,
    SttTranscriptCallback,
    SttTranscriptEvent,
    _strip_non_ascii_words,
)
from app.stt.opponent_stt import LocalOpponentStt, OpponentTranscriptEvent
from app.core.runtime_log import log_event

DEEPGRAM_WS_BASE = "wss://api.deepgram.com/v1/listen"
DEFAULT_DEEPGRAM_MODEL = "nova-3"
DEFAULT_USER_WHISPER_MODEL = "small.en"
KEYRING_SERVICE = "fluencieer"
DEEPGRAM_KEYRING_ACCOUNT = "deepgram_api_key"
KEEPALIVE_INTERVAL_S = 5.0
MAX_DEEPGRAM_KEYTERMS = 25
_NOISY_SHORT_KEYTERMS: frozenset[str] = frozenset(
    {"mb", "gb", "kb", "ms", "hz", "ui", "id", "ok", "pr"}
)

DeepgramWsConnector = Callable[[str, str], Awaitable[Any]]


def resolve_deepgram_api_key() -> str | None:
    """Resolve Deepgram API key: OS Keychain (`keyring`) -> `DEEPGRAM_API_KEY` env / `.env`."""
    try:
        import keyring

        stored = keyring.get_password(KEYRING_SERVICE, DEEPGRAM_KEYRING_ACCOUNT)
        if stored and stored.strip():
            return stored.strip()
    except Exception:
        pass

    env_key = os.environ.get("DEEPGRAM_API_KEY", "").strip()
    return env_key if env_key else None


def _filter_deepgram_keyterms(vocabulary: list[str] | None) -> list[str]:
    if not vocabulary:
        return []
    filtered: list[str] = []
    seen: set[str] = set()
    for raw in vocabulary:
        term = re.sub(r"\s+", " ", raw).strip()
        if not term or len(term) < 2 or len(term) > 48:
            continue
        key = term.lower()
        if key in _NOISY_SHORT_KEYTERMS or key in seen:
            continue
        seen.add(key)
        filtered.append(term)
        if len(filtered) >= MAX_DEEPGRAM_KEYTERMS:
            break
    return filtered


def build_deepgram_ws_url(
    *,
    model: str = DEFAULT_DEEPGRAM_MODEL,
    vocabulary: list[str] | None = None,
) -> str:
    """Build Deepgram Nova-3 live streaming WSS URL with smart punctuation & keyterms."""
    params: list[tuple[str, str]] = [
        ("model", model),
        ("language", "en"),
        ("encoding", "linear16"),
        ("sample_rate", str(SAMPLE_RATE)),
        ("channels", "1"),
        ("punctuate", "true"),
        ("smart_format", "true"),
        ("interim_results", "true"),
        ("filler_words", "true"),
        ("endpointing", "300"),
    ]
    for term in _filter_deepgram_keyterms(vocabulary):
        params.append(("keyterm", term))
    return f"{DEEPGRAM_WS_BASE}?{urlencode(params)}"


async def _default_deepgram_connector(uri: str, api_key: str) -> Any:
    return await websockets.connect(
        uri,
        additional_headers={"Authorization": f"Token {api_key}"},
        open_timeout=15.0,
        ping_interval=20.0,
        ping_timeout=20.0,
    )


class DeepgramLiveSttProxy:
    """Real-time Deepgram Nova-3 WebSocket STT proxy implementing the Fluencieer user STT contract."""

    RECONNECT_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 15.0, 30.0)

    def __init__(
        self,
        diagnostics: DiagnosticsBuffer,
        *,
        on_transcript: SttTranscriptCallback | None = None,
        on_degraded_change: SttDegradedCallback | None = None,
        api_key_provider: Callable[[], str | None] | None = None,
        ws_connector: DeepgramWsConnector | None = None,
        model: str | None = None,
        event_bus: Any | None = None,
    ) -> None:
        self._diagnostics = diagnostics
        self._on_transcript = on_transcript
        self._on_degraded_change = on_degraded_change
        self._get_api_key = api_key_provider or resolve_deepgram_api_key
        self._connect_ws = ws_connector or _default_deepgram_connector
        self._event_bus = event_bus
        self._model = (
            model
            or os.environ.get("FLUENCIEER_DEEPGRAM_MODEL", "").strip()
            or DEFAULT_DEEPGRAM_MODEL
        )

        self._running = False
        self._degraded = False
        self._degraded_reason: str | None = None
        self._reconnect_count: int = 0
        self._drop_started_mono: float | None = None
        self._last_mttr_ms: float = 0.0
        self._vocabulary: list[str] = []
        self._ws: Any | None = None
        self._recv_task: asyncio.Task[None] | None = None
        self._keepalive_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None
        self._vocab_reconnect_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

        self._pcm_buffer = bytearray()
        self._last_tx_ts: float = 0.0
        self._tx_bytes_window: int = 0
        self._tx_chunks_window: int = 0
        self._tx_log_ts: float = 0.0

        self._committed_segments: list[str] = []
        self._last_emitted_text: str = ""
        self._has_emitted_in_turn = False
        self._suppress_until_audio = False

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._running

    @property
    def is_degraded(self) -> bool:
        return self._degraded

    def get_engine_status(self) -> dict[str, Any]:
        """Return sanitized Deepgram Nova-3 connection & parameter status (zero API keys)."""
        return {
            "role": "user",
            "engine": "deepgram",
            "deepgram_params": {
                "model": self._model,
                "language": "en",
                "encoding": "linear16",
                "sample_rate": SAMPLE_RATE,
                "channels": 1,
                "punctuate": True,
                "smart_format": True,
                "interim_results": True,
                "filler_words": True,
                "endpointing": 300,
                "keyterms": list(self._vocabulary),
            },
            "connected": self.is_connected,
            "reconnect_count": self._reconnect_count,
            "mttr_ms": self._last_mttr_ms,
            "degraded_reason": self._degraded_reason,
        }

    def _emit_engine_status(self) -> None:
        if self._event_bus is not None:
            self._event_bus.emit("stt.engine_status", self.get_engine_status())

    async def start(self, vocabulary: list[str] | None = None) -> bool:
        if vocabulary is not None:
            self._vocabulary = _filter_deepgram_keyterms(vocabulary)
        self._running = True
        self._pcm_buffer.clear()
        self.reset_turn_snapshot(suppress_until_audio=False)

        api_key = self._get_api_key()
        if not api_key:
            await self._set_degraded(True, "DEEPGRAM_API_KEY_MISSING")
            return False

        t0 = time.perf_counter()
        try:
            ws, recv_task = await self._open_socket(api_key)
        except InvalidStatus as exc:
            status = exc.response.status_code
            code = "DEEPGRAM_AUTH_ERROR" if status in {401, 403} else f"DEEPGRAM_HTTP_{status}"
            await self._set_degraded(True, code)
            if status not in {401, 403}:
                self._schedule_reconnect()
            return False
        except Exception as exc:
            log_event(
                "STREAM/STT",
                "Deepgram WSS connect failed",
                error=type(exc).__name__,
                detail=str(exc)[:180],
            )
            await self._set_degraded(True, "DEEPGRAM_CONNECT_FAILED")
            self._schedule_reconnect()
            return False

        async with self._lock:
            if not self._running:
                await self._close_socket(ws, recv_task)
                return False
            self._ws = ws
            self._recv_task = recv_task
            self._last_tx_ts = time.monotonic()

        self._arm_keepalive()
        connect_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log_event(
            "STREAM/STT",
            "Deepgram Live WSS connected",
            model=self._model,
            keyterms=len(self._vocabulary),
            connect_ms=connect_ms,
        )
        await self._set_degraded(False, "STT_CONNECTED")
        self._emit_engine_status()

        if len(self._pcm_buffer) >= BATCH_BYTES:
            early = bytes(self._pcm_buffer)
            self._pcm_buffer.clear()
            await self._send_raw_audio(early)
        return True

    async def stop(self) -> None:
        self._running = False
        self._degraded = False
        for task in (self._keepalive_task, self._reconnect_task, self._vocab_reconnect_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self._keepalive_task = None
        self._reconnect_task = None
        self._vocab_reconnect_task = None

        async with self._lock:
            ws = self._ws
            recv_task = self._recv_task
            self._ws = None
            self._recv_task = None

        await self._close_socket(ws, recv_task)
        self.reset_turn_snapshot(suppress_until_audio=False)
        self._pcm_buffer.clear()
        self._emit_engine_status()

    def reset_turn_snapshot(self, *, suppress_until_audio: bool = False) -> None:
        self._committed_segments.clear()
        self._last_emitted_text = ""
        self._has_emitted_in_turn = False
        self._suppress_until_audio = suppress_until_audio

    def update_vocabulary(self, vocabulary: list[str]) -> None:
        cleaned = _filter_deepgram_keyterms(vocabulary)
        if cleaned == self._vocabulary:
            return
        self._vocabulary = cleaned
        if not self._running or self._ws is None:
            return
        # Debounce keyterm refresh reconnect so prep edits don't churn sockets
        if self._vocab_reconnect_task is not None and not self._vocab_reconnect_task.done():
            self._vocab_reconnect_task.cancel()
        self._vocab_reconnect_task = asyncio.create_task(
            self._debounced_vocab_reconnect(), name="deepgram-vocab-refresh"
        )

    async def _debounced_vocab_reconnect(self) -> None:
        try:
            await asyncio.sleep(6.0)
            if not self._running:
                return
            api_key = self._get_api_key()
            if not api_key:
                return
            new_ws, new_recv = await self._open_socket(api_key)
            async with self._lock:
                if not self._running:
                    await self._close_socket(new_ws, new_recv)
                    return
                old_ws, old_recv = self._ws, self._recv_task
                self._ws = new_ws
                self._recv_task = new_recv
                self._last_tx_ts = time.monotonic()
            await self._close_socket(old_ws, old_recv)
            log_event(
                "STREAM/STT",
                "Deepgram WSS refreshed with updated keyterms",
                keyterms=len(self._vocabulary),
            )
            self._emit_engine_status()
        except asyncio.CancelledError:
            return
        except Exception:
            return

    async def send_pcm_chunk(self, pcm_bytes: bytes) -> None:
        if not self._running or not pcm_bytes:
            return
        self._suppress_until_audio = False
        self._pcm_buffer.extend(pcm_bytes)
        if self._ws is None:
            if len(self._pcm_buffer) > MAX_PENDING_PCM_BYTES:
                del self._pcm_buffer[: len(self._pcm_buffer) - MAX_PENDING_PCM_BYTES]
            return
        if len(self._pcm_buffer) < BATCH_BYTES:
            return
        payload = bytes(self._pcm_buffer)
        self._pcm_buffer.clear()
        await self._send_raw_audio(payload)

    async def flush_turn_end(self) -> None:
        if not self._running:
            return
        if self._pcm_buffer and self._ws is not None:
            leftover = bytes(self._pcm_buffer)
            self._pcm_buffer.clear()
            await self._send_raw_audio(leftover)
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(json.dumps({"type": "Finalize"}))
            self._last_tx_ts = time.monotonic()
        except Exception:
            await self._handle_socket_drop(ws, "DEEPGRAM_FINALIZE_FAILED")

    async def _send_raw_audio(self, pcm_bytes: bytes) -> None:
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(pcm_bytes)
            now = time.monotonic()
            self._last_tx_ts = now
            self._tx_bytes_window += len(pcm_bytes)
            self._tx_chunks_window += 1
            if self._tx_log_ts == 0.0:
                self._tx_log_ts = now
            elapsed = now - self._tx_log_ts
            if elapsed >= 1.0:
                log_event(
                    "STREAM/STT",
                    "-> Deepgram PCM streamed",
                    chunks=self._tx_chunks_window,
                    kb_per_s=(self._tx_bytes_window / 1024.0) / elapsed,
                )
                self._tx_chunks_window = 0
                self._tx_bytes_window = 0
                self._tx_log_ts = now
        except Exception:
            await self._handle_socket_drop(ws, "DEEPGRAM_SEND_FAILED")

    async def _open_socket(self, api_key: str) -> tuple[Any, asyncio.Task[None]]:
        uri = build_deepgram_ws_url(model=self._model, vocabulary=self._vocabulary)
        ws = await self._connect_ws(uri, api_key)
        recv_task = asyncio.create_task(self._receive_loop(ws), name="deepgram-stt-recv")
        return ws, recv_task

    async def _close_socket(self, ws: Any | None, recv_task: asyncio.Task[None] | None) -> None:
        if ws is not None:
            try:
                await ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass
            try:
                await ws.close()
            except Exception:
                pass
        if recv_task is not None and not recv_task.done():
            recv_task.cancel()
            try:
                await recv_task
            except (asyncio.CancelledError, Exception):
                pass

    def _arm_keepalive(self) -> None:
        if self._keepalive_task is not None and not self._keepalive_task.done():
            self._keepalive_task.cancel()
        self._keepalive_task = asyncio.create_task(
            self._keepalive_loop(), name="deepgram-stt-keepalive"
        )

    async def _keepalive_loop(self) -> None:
        try:
            while self._running:
                await asyncio.sleep(KEEPALIVE_INTERVAL_S)
                ws = self._ws
                if ws is None:
                    continue
                if (time.monotonic() - self._last_tx_ts) >= KEEPALIVE_INTERVAL_S - 0.5:
                    try:
                        await ws.send(json.dumps({"type": "KeepAlive"}))
                        self._last_tx_ts = time.monotonic()
                    except Exception:
                        await self._handle_socket_drop(ws, "DEEPGRAM_KEEPALIVE_FAILED")
        except asyncio.CancelledError:
            return

    async def _receive_loop(self, ws: Any) -> None:
        try:
            async for raw in ws:
                if not isinstance(raw, str):
                    continue
                try:
                    msg = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                if msg.get("type") != "Results":
                    continue
                channel = msg.get("channel")
                if not isinstance(channel, dict):
                    continue
                alts = channel.get("alternatives")
                if not isinstance(alts, list) or not alts or not isinstance(alts[0], dict):
                    continue
                transcript = _strip_non_ascii_words(str(alts[0].get("transcript") or ""))
                if not transcript:
                    continue
                if self._suppress_until_audio:
                    continue

                is_final = bool(msg.get("is_final", False))
                if is_final:
                    self._committed_segments.append(transcript)
                    full_text = " ".join(self._committed_segments).strip()
                else:
                    full_text = " ".join([*self._committed_segments, transcript]).strip()

                if not full_text:
                    continue
                if full_text == self._last_emitted_text and not is_final:
                    continue

                is_first = not self._has_emitted_in_turn
                self._has_emitted_in_turn = True
                self._last_emitted_text = full_text
                if self._on_transcript is not None:
                    await self._on_transcript(
                        SttTranscriptEvent(
                            text=full_text,
                            is_final=is_final,
                            is_first_interim=is_first,
                            ts_ms=int(time.time() * 1000),
                        )
                    )
        except asyncio.CancelledError:
            return
        except ConnectionClosed as exc:
            await self._handle_socket_drop(ws, f"DEEPGRAM_CLOSED_{exc.code}")
        except Exception as exc:
            await self._handle_socket_drop(ws, f"DEEPGRAM_RECV_{type(exc).__name__}")

    async def _handle_socket_drop(self, ws: Any, reason_code: str) -> None:
        if not self._running:
            return
        async with self._lock:
            if self._ws is not ws:
                return
            self._ws = None
            self._recv_task = None
        if self._drop_started_mono is None:
            self._drop_started_mono = time.monotonic()
        await self._set_degraded(True, reason_code)
        self._schedule_reconnect()

    def _schedule_reconnect(self) -> None:
        if not self._running:
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        self._reconnect_task = asyncio.create_task(
            self._reconnect_loop(), name="deepgram-stt-reconnect"
        )

    async def _reconnect_loop(self) -> None:
        try:
            attempt = 0
            while self._running:
                delay = (
                    self.RECONNECT_DELAYS_S[attempt]
                    if attempt < len(self.RECONNECT_DELAYS_S)
                    else 30.0
                )
                attempt += 1
                await asyncio.sleep(delay)
                if not self._running:
                    return
                api_key = self._get_api_key()
                if not api_key:
                    continue
                try:
                    ws, recv_task = await self._open_socket(api_key)
                except Exception:
                    self._diagnostics.record(
                        "STT_RECONNECT_FAILED",
                        error_code="DEEPGRAM_RECONNECT_FAILED",
                        attempt=attempt,
                    )
                    continue
                async with self._lock:
                    if not self._running:
                        await self._close_socket(ws, recv_task)
                        return
                    self._ws = ws
                    self._recv_task = recv_task
                    self._last_tx_ts = time.monotonic()
                self._reconnect_count += 1
                if self._drop_started_mono is not None:
                    self._last_mttr_ms = round(
                        (time.monotonic() - self._drop_started_mono) * 1000.0, 2
                    )
                    self._drop_started_mono = None
                await self._set_degraded(False, "STT_RECOVERED")
                self._arm_keepalive()
                return
        except asyncio.CancelledError:
            return

    async def _set_degraded(self, degraded: bool, reason_code: str) -> None:
        changed = degraded != self._degraded
        self._degraded = degraded
        self._degraded_reason = reason_code if degraded else None
        if degraded:
            self._diagnostics.record("STT_DEGRADED_MODE", error_code=reason_code)
            log_event("STREAM/STT", "entered Degraded Mode", code=reason_code)
        elif changed:
            self._diagnostics.record("STT_RECOVERED")
            log_event("STREAM/STT", "recovered from Degraded Mode", code=reason_code)
        self._emit_engine_status()
        if changed and self._on_degraded_change is not None:
            await self._on_degraded_change(degraded, reason_code)


class WhisperUserSttProxy:
    """Local CPU INT8 `faster-whisper` user STT implementing the same async interface."""

    def __init__(
        self,
        diagnostics: DiagnosticsBuffer,
        *,
        on_transcript: SttTranscriptCallback | None = None,
        on_degraded_change: SttDegradedCallback | None = None,
        model_size: str | None = None,
        event_bus: Any | None = None,
    ) -> None:
        self._diagnostics = diagnostics
        self._on_transcript = on_transcript
        self._on_degraded_change = on_degraded_change
        self._event_bus = event_bus
        self._running = False
        self._has_emitted_in_turn = False
        self._committed_segments: list[str] = []
        self._suppress_until_audio = False

        resolved_model = (
            model_size
            or os.environ.get("FLUENCIEER_USER_WHISPER_MODEL", "").strip()
            or DEFAULT_USER_WHISPER_MODEL
        )
        self._model_size = resolved_model
        self._engine = LocalOpponentStt(
            diagnostics,
            on_transcript=self._on_whisper_event,
            model_size=resolved_model,
        )

    @property
    def is_connected(self) -> bool:
        return self._running

    @property
    def is_degraded(self) -> bool:
        return False

    def get_engine_status(self) -> dict[str, Any]:
        return {
            "role": "user",
            "engine": "whisper",
            "model": self._model_size,
            "deepgram_params": None,
            "connected": self.is_connected,
            "reconnect_count": 0,
            "mttr_ms": 0.0,
            "degraded_reason": None,
        }

    async def start(self, vocabulary: list[str] | None = None) -> bool:
        self._running = True
        self.reset_turn_snapshot(suppress_until_audio=False)
        if vocabulary:
            self._engine.update_vocabulary(vocabulary)
        self._engine.ensure_loaded_background()
        log_event("STREAM/STT", "Local Whisper user STT ready (CPU INT8)")
        if self._event_bus is not None:
            self._event_bus.emit("stt.engine_status", self.get_engine_status())
        if self._on_degraded_change is not None:
            await self._on_degraded_change(False, "STT_CONNECTED")
        return True

    async def stop(self) -> None:
        self._running = False
        self._engine.wipe()
        self.reset_turn_snapshot(suppress_until_audio=False)
        if self._event_bus is not None:
            self._event_bus.emit("stt.engine_status", self.get_engine_status())

    def reset_turn_snapshot(self, *, suppress_until_audio: bool = False) -> None:
        self._committed_segments.clear()
        self._has_emitted_in_turn = False
        self._suppress_until_audio = suppress_until_audio
        self._engine.suppress_current_utterance()

    def update_vocabulary(self, vocabulary: list[str]) -> None:
        self._engine.update_vocabulary(vocabulary)

    async def send_pcm_chunk(self, pcm_bytes: bytes) -> None:
        if not self._running or not pcm_bytes:
            return
        self._suppress_until_audio = False
        await self._engine.push_pcm(pcm_bytes)

    async def flush_turn_end(self) -> None:
        return

    async def _on_whisper_event(self, ev: OpponentTranscriptEvent) -> None:
        if not self._running or self._suppress_until_audio:
            return
        cleaned = _strip_non_ascii_words(ev.text)
        if not cleaned:
            return
        if ev.is_final:
            self._committed_segments.append(cleaned)
            full_text = " ".join(self._committed_segments).strip()
        else:
            full_text = " ".join([*self._committed_segments, cleaned]).strip()
        if not full_text:
            return
        is_first = not self._has_emitted_in_turn
        self._has_emitted_in_turn = True
        if self._on_transcript is not None:
            await self._on_transcript(
                SttTranscriptEvent(
                    text=full_text,
                    is_final=ev.is_final,
                    is_first_interim=is_first,
                    ts_ms=int(time.time() * 1000),
                )
            )


UserSttProxy = GeminiLiveSttProxy | DeepgramLiveSttProxy | WhisperUserSttProxy


def create_user_stt(
    diagnostics: DiagnosticsBuffer,
    *,
    on_transcript: SttTranscriptCallback | None = None,
    on_degraded_change: SttDegradedCallback | None = None,
    event_bus: Any | None = None,
) -> UserSttProxy:
    """Instantiate user STT backend from `FLUENCIEER_USER_STT=deepgram|whisper|gemini`."""
    mode = os.environ.get("FLUENCIEER_USER_STT", "gemini").strip().lower()
    if mode == "deepgram":
        log_event("STREAM/STT", "user STT engine selected", engine="deepgram")
        return DeepgramLiveSttProxy(
            diagnostics,
            on_transcript=on_transcript,
            on_degraded_change=on_degraded_change,
            event_bus=event_bus,
        )
    if mode == "whisper":
        log_event("STREAM/STT", "user STT engine selected", engine="whisper")
        return WhisperUserSttProxy(
            diagnostics,
            on_transcript=on_transcript,
            on_degraded_change=on_degraded_change,
            event_bus=event_bus,
        )
    log_event("STREAM/STT", "user STT engine selected", engine="gemini")
    return GeminiLiveSttProxy(
        diagnostics,
        on_transcript=on_transcript,
        on_degraded_change=on_degraded_change,
        event_bus=event_bus,
    )
