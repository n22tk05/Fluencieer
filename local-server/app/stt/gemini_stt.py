"""Gemini Live Dual-Socket Make-Before-Break STT Proxy (FR-1, FR-3, FR-5, SM-3).

Architecture:
- Connects ONLY to `gemini-3.5-transcribe-live` (`BidiGenerateContent` WSS) — strictly
  transmitting user speech PCM16 (zero documents, captions, or LLM context leave 127.0.0.1).
- API key resolution priority (Validation Session 1):
  1. OS Keychain / Windows Credential Manager (`keyring.get_password("fluencieer", "gemini_api_key")`)
  2. `GEMINI_API_KEY` environment variable (auto-loaded from gitignored `local-server/.env`)
- Dual-Socket Make-Before-Break rotation at 8:45 (525s): opens standby WSS with latest
  `setup` + `custom_vocabulary <= 1000`, waits for `setupComplete`, atomically swaps
  routing, then flushes (`audioStreamEnd`) and closes the old socket (0 lost syllables,
  0 UI banners).
- Mid-meeting `custom_vocabulary` updates debounced 6s, rate-limited to max 1 swap / 30s.
- Latest-snapshot deduplication on `interimInputTranscription` / `inputTranscription`
  (explicitly ignoring `modelTurn`).
- Automatic exponential-backoff reconnect & `Degraded Mode` signaling on 429 / network drop.
"""

from __future__ import annotations

import asyncio
import base64
from difflib import SequenceMatcher
import json
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from app.core.diagnostics import DiagnosticsBuffer
from app.core.runtime_log import log_event

GEMINI_LIVE_WS_URI = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
DEFAULT_GEMINI_STT_MODEL = "gemini-3.5-transcribe-live"
SAMPLE_RATE = 16000
BATCH_BYTES = 3200  # 100ms @ 16 kHz Int16 mono (5 x 20ms frames — low-latency live streaming)
MAX_PENDING_PCM_BYTES = 64000  # 2s bounded cap while socket connects in background
SILENCE_PAD_BYTES = 9600  # 300ms zero-byte silence pad on turn-end flush (200-400ms spec)

KEYRING_SERVICE = "fluencieer"
KEYRING_ACCOUNT = "gemini_api_key"


@dataclass(frozen=True, slots=True)
class SttTranscriptEvent:
    text: str
    is_final: bool
    is_first_interim: bool
    ts_ms: int


SttTranscriptCallback = Callable[[SttTranscriptEvent], Awaitable[None]]
SttDegradedCallback = Callable[[bool, str], Awaitable[None]]
WsConnector = Callable[[str, str], Awaitable[Any]]


def resolve_gemini_api_key() -> str | None:
    """Resolve Gemini Live API key: OS Keychain (`keyring`) -> `GEMINI_API_KEY` env / `.env`."""
    try:
        import keyring

        stored = keyring.get_password(KEYRING_SERVICE, KEYRING_ACCOUNT)
        if stored and stored.strip():
            return stored.strip()
    except Exception:
        pass

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    return env_key if env_key else None


def build_gemini_live_setup(
    *,
    model: str = DEFAULT_GEMINI_STT_MODEL,
    vocabulary: list[str] | None = None,
) -> dict[str, Any]:
    """Build verified `BidiGenerateContent` setup frame (`languageCodes: ['en']`, `VERBATIM`)."""
    input_cfg: dict[str, Any] = {
        "mode": "VERBATIM",
        "languageCodes": ["en"],
    }
    if vocabulary:
        cleaned = [t.strip() for t in vocabulary if t and t.strip()]
        if cleaned:
            input_cfg["custom_vocabulary"] = cleaned[:1000]
    return {
        "setup": {
            "model": f"models/{model}",
            "generationConfig": {"responseModalities": ["TEXT"]},
            "inputAudioTranscription": input_cfg,
        }
    }


_NORM_WORD_RE = re.compile(r"[a-z0-9']+")
_NON_ASCII_WORD_RE = re.compile(r"\S*[^\x00-\x7f]\S*")


def _norm_words(text: str) -> list[str]:
    return _NORM_WORD_RE.findall(text.lower())


def _strip_non_ascii_words(text: str) -> str:
    """Drop accidental non-English/Vietnamese diacritic words (e.g. 'ảo') from English STT."""
    cleaned = _NON_ASCII_WORD_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _merge_latest_snapshot(committed: str, incoming: str) -> str:
    """Merge incoming Gemini Live snapshot with committed text without duplicating revisions/overlaps."""
    inc = re.sub(r"\s+", " ", incoming).strip()
    if not inc:
        return committed
    if not committed:
        return inc

    comm_low = committed.lower()
    inc_low = inc.lower()
    if inc_low == comm_low:
        return committed
    if inc_low.startswith(comm_low):
        return inc
    if comm_low.endswith(inc_low):
        return committed

    comm_norm = _norm_words(committed)
    inc_norm = _norm_words(inc)
    if not comm_norm:
        return inc
    if not inc_norm:
        return committed

    # 1. Revised cumulative snapshot: Gemini tweaked punctuation or 1-2 earlier words in the same turn
    if len(inc_norm) >= len(comm_norm):
        prefix_ratio = SequenceMatcher(None, comm_norm, inc_norm[: len(comm_norm)]).ratio()
        if prefix_ratio >= 0.80:
            return inc

    # 2. Stale/shorter snapshot already contained inside committed turn
    if len(inc_norm) < len(comm_norm):
        if SequenceMatcher(None, comm_norm[: len(inc_norm)], inc_norm).ratio() >= 0.85:
            return committed
        if SequenceMatcher(None, comm_norm[-len(inc_norm) :], inc_norm).ratio() >= 0.85:
            return committed

    # 3. Word-level suffix/prefix overlap (punctuation-insensitive, handles rolling snapshots)
    comm_words = committed.split()
    inc_words = inc.split()
    max_ov = min(len(comm_norm), len(inc_norm), 10)
    for k in range(max_ov, 0, -1):
        if comm_norm[-k:] == inc_norm[:k]:
            # Advance inc_words past the k matched normalized tokens
            skipped = 0
            inc_idx = 0
            while inc_idx < len(inc_words) and skipped < k:
                skipped += len(_norm_words(inc_words[inc_idx]))
                inc_idx += 1
            return " ".join(comm_words + inc_words[inc_idx:])

    return f"{committed} {inc}"


async def _default_ws_connector(uri: str, api_key: str) -> Any:
    """Connect to Gemini Live WSS via `x-goog-api-key` header (query fallback ONLY on 401/403)."""
    try:
        return await websockets.connect(
            uri,
            additional_headers={"x-goog-api-key": api_key},
            open_timeout=15.0,
            ping_interval=20.0,
            ping_timeout=10.0,
        )
    except InvalidStatus as exc:
        if exc.response.status_code in {401, 403}:
            return await websockets.connect(
                f"{uri}?key={api_key}",
                open_timeout=15.0,
                ping_interval=20.0,
                ping_timeout=10.0,
            )
        raise


class GeminiLiveSttProxy:
    """Manages primary/standby Gemini Live WSS sockets with Make-Before-Break rotation."""

    RECONNECT_DELAYS_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)

    def __init__(
        self,
        diagnostics: DiagnosticsBuffer,
        *,
        on_transcript: SttTranscriptCallback | None = None,
        on_degraded_change: SttDegradedCallback | None = None,
        model: str | None = None,
        api_key_provider: Callable[[], str | None] = resolve_gemini_api_key,
        ws_connector: WsConnector = _default_ws_connector,
        rotation_interval_s: float = 525.0,  # 8m45s Make-Before-Break (< 10m server cap)
        vocab_debounce_s: float = 6.0,
        vocab_min_swap_interval_s: float = 30.0,
        event_bus: Any | None = None,
    ) -> None:
        self._diagnostics = diagnostics
        self._on_transcript = on_transcript
        self._on_degraded_change = on_degraded_change
        self._event_bus = event_bus
        self._model = model or os.environ.get("FLUENCIEER_GEMINI_STT_MODEL", DEFAULT_GEMINI_STT_MODEL)
        self._get_api_key = api_key_provider
        self._connect_ws = ws_connector
        self._rotation_interval_s = max(0.05, rotation_interval_s)
        self._vocab_debounce_s = max(0.0, vocab_debounce_s)
        self._vocab_min_swap_interval_s = max(0.0, vocab_min_swap_interval_s)

        self._primary_ws: Any | None = None
        self._primary_recv_task: asyncio.Task[None] | None = None
        self._rotation_task: asyncio.Task[None] | None = None
        self._drain_tasks: set[asyncio.Task[None]] = set()
        self._ignore_until_pcm: bool = False
        self._ended_turn_norm_words: list[str] = []
        self._tx_chunks_window: int = 0
        self._tx_bytes_window: int = 0
        self._tx_log_ts: float = time.monotonic()
        self._vocab_swap_task: asyncio.Task[None] | None = None
        self._reconnect_task: asyncio.Task[None] | None = None

        self._swap_lock = asyncio.Lock()
        self._rotation_lock = asyncio.Lock()
        self._running = False
        self._degraded = False
        self._vocabulary: list[str] = []
        self._last_swap_ts = 0.0
        self._rotations_count = 0

        self._pcm_buffer = bytearray()
        self._committed_turn = ""
        self._latest_interim = ""
        self._first_interim_emitted = False

    @property
    def is_connected(self) -> bool:
        return self._primary_ws is not None and not self._degraded

    @property
    def is_degraded(self) -> bool:
        return self._degraded

    @property
    def rotations_count(self) -> int:
        return self._rotations_count

    def get_engine_status(self) -> dict[str, Any]:
        return {
            "role": "user",
            "engine": "gemini",
            "model": self._model,
            "connected": self.is_connected,
            "reconnect_count": self._rotations_count,
            "mttr_ms": 0.0,
            "degraded_reason": "degraded" if self._degraded else "",
            "keyterms_count": len(self._vocabulary),
            "keyterms": list(self._vocabulary[:25]),
        }

    async def start(self, vocabulary: list[str] | None = None) -> bool:
        """Open primary Gemini Live WSS socket and arm the 8:45 rotation timer."""
        self._running = True
        if vocabulary is not None:
            self._vocabulary = list(vocabulary[:1000])

        api_key = self._get_api_key()
        if not api_key:
            await self._set_degraded(True, "STT_API_KEY_MISSING")
            return False

        t0 = time.perf_counter()
        try:
            ws, recv_task = await self._open_configured_socket(api_key)
        except InvalidStatus as exc:
            code = "STT_RATE_LIMITED_429" if exc.response.status_code == 429 else "STT_CONNECT_FAILED"
            await self._set_degraded(True, code)
            self._schedule_reconnect()
            return False
        except Exception:
            await self._set_degraded(True, "STT_CONNECT_FAILED")
            self._schedule_reconnect()
            return False

        async with self._swap_lock:
            if not self._running:
                await self._graceful_close_socket(ws, recv_task, drain_s=0.0)
                return False
            self._primary_ws = ws
            self._primary_recv_task = recv_task
            self._last_swap_ts = time.monotonic()

        connect_ms = (time.perf_counter() - t0) * 1000.0
        log_event(
            "STREAM/STT",
            "Gemini Live WSS connected",
            model=self._model,
            vocab=len(self._vocabulary),
            connect_ms=connect_ms,
        )
        await self._set_degraded(False, "STT_CONNECTED")
        self._arm_rotation_timer()
        # Flush any bounded early PCM frames buffered while socket was connecting
        if len(self._pcm_buffer) >= BATCH_BYTES:
            early_bytes = bytes(self._pcm_buffer)
            self._pcm_buffer.clear()
            await self._send_audio_bytes(early_bytes)
        return True

    async def stop(self) -> None:
        """Send `audioStreamEnd`, close sockets, and cancel background timers cleanly (< 1s SLA)."""
        self._running = False
        self._degraded = False
        tasks_to_cancel: list[asyncio.Task[None]] = [
            t
            for t in (self._rotation_task, self._vocab_swap_task, self._reconnect_task, *self._drain_tasks)
            if t is not None and not t.done()
        ]
        for task in tasks_to_cancel:
            task.cancel()
        for task in tasks_to_cancel:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._rotation_task = None
        self._vocab_swap_task = None
        self._reconnect_task = None
        self._drain_tasks.clear()

        async with self._swap_lock:
            ws = self._primary_ws
            recv_task = self._primary_recv_task
            self._primary_ws = None
            self._primary_recv_task = None

        await self._graceful_close_socket(ws, recv_task)
        self.reset_turn_snapshot(clear_history=True)
        self._pcm_buffer.clear()

    def reset_turn_snapshot(
        self,
        *,
        suppress_until_audio: bool = False,
        clear_history: bool = False,
    ) -> None:
        """Reset turn-level deduplication state on turn end / teardown."""
        if clear_history:
            self._ended_turn_norm_words.clear()
        else:
            prev_text = self._committed_turn or self._latest_interim
            if prev_text:
                self._ended_turn_norm_words.extend(_norm_words(prev_text))
                # Bound memory to last 300 words of current socket
                if len(self._ended_turn_norm_words) > 300:
                    self._ended_turn_norm_words = self._ended_turn_norm_words[-300:]
        self._committed_turn = ""
        self._latest_interim = ""
        self._first_interim_emitted = False
        self._ignore_until_pcm = suppress_until_audio

    async def send_pcm_chunk(self, pcm_bytes: bytes) -> None:
        """Buffer 20ms PCM16 frames into 100ms batches and stream to the active primary socket."""
        if not self._running or not pcm_bytes:
            return
        self._ignore_until_pcm = False
        self._pcm_buffer.extend(pcm_bytes)
        if len(self._pcm_buffer) > MAX_PENDING_PCM_BYTES:
            # Drop oldest audio beyond 2s cap when socket is still connecting/degraded
            del self._pcm_buffer[: len(self._pcm_buffer) - MAX_PENDING_PCM_BYTES]
        if len(self._pcm_buffer) < BATCH_BYTES or self._primary_ws is None:
            return

        payload_bytes = bytes(self._pcm_buffer)
        self._pcm_buffer.clear()
        await self._send_audio_bytes(payload_bytes)

    async def flush_turn_end(self) -> None:
        """Flush remaining PCM bytes + 300ms silence pad and signal `audioStreamEnd` so Gemini
        closes the current transcription turn and starts fresh on the next user utterance."""
        if not self._running:
            return
        remaining = bytes(self._pcm_buffer)
        self._pcm_buffer.clear()
        padded = remaining + (b"\x00" * SILENCE_PAD_BYTES)
        await self._send_audio_bytes(padded)
        async with self._swap_lock:
            ws = self._primary_ws
        if ws is not None:
            try:
                await asyncio.wait_for(
                    ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}})),
                    timeout=0.45,
                )
            except Exception:
                pass

    def update_vocabulary(self, vocabulary: list[str]) -> None:
        """Schedule debounced (6s) Make-Before-Break swap with updated `custom_vocabulary` (FR-5)."""
        cleaned = [t.strip() for t in vocabulary if t and t.strip()][:1000]
        if cleaned == self._vocabulary:
            return
        self._vocabulary = cleaned
        if not self._running or self._primary_ws is None:
            return

        if self._vocab_swap_task is not None and not self._vocab_swap_task.done():
            self._vocab_swap_task.cancel()
        self._vocab_swap_task = asyncio.create_task(
            self._debounced_vocab_swap(), name="gemini-stt-vocab-swap"
        )

    async def rotate_now(self, *, reason: str = "SCHEDULED_ROTATION") -> bool:
        """Perform serialized Make-Before-Break Dual-Socket swap: open standby -> SetupComplete -> swap -> drain old."""
        async with self._rotation_lock:
            if not self._running:
                return False
            api_key = self._get_api_key()
            if not api_key:
                await self._set_degraded(True, "STT_API_KEY_MISSING")
                return False

            t0 = time.perf_counter()
            try:
                standby_ws, standby_recv = await self._open_configured_socket(api_key)
            except Exception:
                self._diagnostics.record("STT_ROTATION_FAILED", error_code="STANDBY_OPEN_FAILED")
                log_event("STREAM/STT", "standby rotation failed", reason=reason)
                if reason == "SCHEDULED_ROTATION" and self._running and self._primary_ws is not None:
                    self._arm_rotation_timer(delay_s=min(15.0, self._rotation_interval_s))
                return False

            async with self._swap_lock:
                if not self._running:
                    await self._graceful_close_socket(standby_ws, standby_recv, drain_s=0.0)
                    return False
                old_ws = self._primary_ws
                old_recv = self._primary_recv_task
                self._primary_ws = standby_ws
                self._primary_recv_task = standby_recv
                self._ended_turn_norm_words.clear()
                self._last_swap_ts = time.monotonic()
                self._rotations_count += 1

            swap_ms = (time.perf_counter() - t0) * 1000.0
            self._diagnostics.record(
                "STT_SOCKET_ROTATED",
                ws_rotations=self._rotations_count,
            )
            log_event(
                "STREAM/STT",
                "Make-Before-Break socket rotated",
                reason=reason,
                rotation=self._rotations_count,
                swap_ms=swap_ms,
            )
            # Drain old socket briefly in background after audioStreamEnd so trailing syllables arrive
            drain_task = asyncio.create_task(
                self._graceful_close_socket(old_ws, old_recv, drain_s=0.35),
                name="gemini-stt-drain-old",
            )
            self._drain_tasks.add(drain_task)
            drain_task.add_done_callback(self._drain_tasks.discard)
            if reason == "SCHEDULED_ROTATION":
                self._arm_rotation_timer()
            return True

    async def _send_audio_bytes(self, audio_bytes: bytes) -> None:
        async with self._swap_lock:
            ws = self._primary_ws
        if ws is None:
            return
        frame = {
            "realtimeInput": {
                "mediaChunks": [
                    {
                        "mimeType": f"audio/pcm;rate={SAMPLE_RATE}",
                        "data": base64.b64encode(audio_bytes).decode("ascii"),
                    }
                ]
            }
        }
        try:
            await ws.send(json.dumps(frame, separators=(",", ":")))
            self._tx_chunks_window += 1
            self._tx_bytes_window += len(audio_bytes)
            now = time.monotonic()
            elapsed = now - self._tx_log_ts
            if elapsed >= 1.0:
                log_event(
                    "STREAM/STT",
                    "-> Gemini PCM streamed",
                    chunks=self._tx_chunks_window,
                    kb_per_s=(self._tx_bytes_window / 1024.0) / elapsed,
                )
                self._tx_chunks_window = 0
                self._tx_bytes_window = 0
                self._tx_log_ts = now
        except Exception:
            await self._handle_socket_drop(ws, "STT_SEND_FAILED")

    async def _open_configured_socket(self, api_key: str) -> tuple[Any, asyncio.Task[None]]:
        ws = await self._connect_ws(GEMINI_LIVE_WS_URI, api_key)
        setup_future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        recv_task = asyncio.create_task(
            self._receive_loop(ws, setup_future), name="gemini-stt-recv"
        )
        try:
            setup_msg = build_gemini_live_setup(model=self._model, vocabulary=self._vocabulary)
            await ws.send(json.dumps(setup_msg, separators=(",", ":")))
            await asyncio.wait_for(setup_future, timeout=10.0)
        except BaseException:
            recv_task.cancel()
            try:
                await recv_task
            except (asyncio.CancelledError, Exception):
                pass
            try:
                await ws.close()
            except Exception:
                pass
            raise
        return ws, recv_task

    async def _receive_loop(self, ws: Any, setup_future: asyncio.Future[None]) -> None:
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue

                if "setupComplete" in msg:
                    if not setup_future.done():
                        setup_future.set_result(None)
                    continue

                sc = msg.get("serverContent")
                if not isinstance(sc, dict):
                    continue

                # Explicitly ignore `modelTurn` (FR-3: transcription only)
                iit = sc.get("interimInputTranscription")
                if isinstance(iit, dict) and iit.get("text"):
                    await self._handle_transcript_fragment(str(iit["text"]), is_final=False)

                it = sc.get("inputTranscription")
                if isinstance(it, dict) and it.get("text"):
                    await self._handle_transcript_fragment(str(it["text"]), is_final=True)

            if not setup_future.done():
                setup_future.set_exception(EOFError("Gemini Live WS closed before setupComplete"))
        except ConnectionClosed as exc:
            if not setup_future.done():
                setup_future.set_exception(exc)
            code = getattr(exc.rcvd, "code", None) if exc.rcvd else None
            reason = str(getattr(exc.rcvd, "reason", "") or "") if exc.rcvd else ""
            log_event(
                "STREAM/STT",
                "Gemini Live WSS closed",
                close_code=code,
                reason=reason or "none",
            )
            low_reason = reason.lower()
            if code == 1008 and any(k in low_reason for k in ("429", "quota", "rate", "resource_exhausted")):
                err_code = "STT_RATE_LIMITED_429"
            elif code == 1008 and any(k in low_reason for k in ("api key", "invalid", "permission", "unauth")):
                err_code = "STT_AUTH_INVALID"
            else:
                err_code = "STT_WS_CLOSED"
            await self._handle_socket_drop(ws, err_code)
        except asyncio.CancelledError:
            if not setup_future.done():
                setup_future.cancel()
            raise
        except Exception as exc:
            if not setup_future.done():
                setup_future.set_exception(exc)
            await self._handle_socket_drop(ws, "STT_RECV_ERROR")

    def _strip_previous_turn_echo(self, text: str) -> str:
        """Strip carried-over previous-turn prefix OR trailing sentence echo on the same socket."""
        if not self._ended_turn_norm_words:
            return text
        inc_norm = _norm_words(text)
        prev_len = len(self._ended_turn_norm_words)
        if not inc_norm:
            return ""
        if len(inc_norm) <= prev_len:
            # Whole snapshot may be a leading OR trailing echo of the ended turn
            if len(inc_norm) >= 3:
                head_ratio = SequenceMatcher(
                    None, self._ended_turn_norm_words[: len(inc_norm)], inc_norm
                ).ratio()
                tail_ratio = SequenceMatcher(
                    None, self._ended_turn_norm_words[-len(inc_norm) :], inc_norm
                ).ratio()
                if max(head_ratio, tail_ratio) >= 0.72:
                    return ""
            return text

        ratio = SequenceMatcher(None, self._ended_turn_norm_words, inc_norm[:prev_len]).ratio()
        if ratio < 0.72:
            # Also check if a trailing suffix (>= 4 words) of ended turn was prepended
            for tail_k in range(min(prev_len, 16), 3, -1):
                if (
                    SequenceMatcher(
                        None, self._ended_turn_norm_words[-tail_k:], inc_norm[:tail_k]
                    ).ratio()
                    >= 0.78
                ):
                    raw_words = text.split()
                    skipped = 0
                    idx = 0
                    while idx < len(raw_words) and skipped < tail_k:
                        skipped += len(_norm_words(raw_words[idx]))
                        idx += 1
                    return " ".join(raw_words[idx:]).strip()
            return text

        # Advance raw whitespace tokens past `prev_len` normalized words
        raw_words = text.split()
        skipped = 0
        idx = 0
        while idx < len(raw_words) and skipped < prev_len:
            skipped += len(_norm_words(raw_words[idx]))
            idx += 1
        return " ".join(raw_words[idx:]).strip()

    async def _handle_transcript_fragment(self, raw_text: str, *, is_final: bool) -> None:
        if self._ignore_until_pcm:
            return
        cleaned = _strip_non_ascii_words(re.sub(r"\s+", " ", raw_text).strip())
        if not cleaned:
            return
        cleaned = self._strip_previous_turn_echo(cleaned)
        if not cleaned:
            return

        if is_final:
            merged = _merge_latest_snapshot(self._committed_turn, cleaned)
            if merged == self._committed_turn and not self._latest_interim:
                return
            self._committed_turn = merged
            self._latest_interim = ""
            full_text = merged
        else:
            candidate = _merge_latest_snapshot(self._committed_turn, cleaned)
            if candidate == self._latest_interim:
                return
            self._latest_interim = candidate
            full_text = candidate

        is_first = not self._first_interim_emitted
        self._first_interim_emitted = True
        log_event(
            "STREAM/STT",
            "<- Gemini Live transcript",
            kind="FINAL" if is_final else "INTERIM",
            raw=cleaned,
            merged=full_text,
        )
        if self._on_transcript is not None:
            await self._on_transcript(
                SttTranscriptEvent(
                    text=full_text,
                    is_final=is_final,
                    is_first_interim=is_first,
                    ts_ms=int(time.time() * 1000),
                )
            )

    async def _handle_socket_drop(self, dropped_ws: Any, reason_code: str) -> None:
        # Ignore close events from an already-swapped-out old socket
        async with self._swap_lock:
            if dropped_ws is not self._primary_ws:
                return
            self._primary_ws = None
            self._primary_recv_task = None

        if not self._running:
            return
        await self._set_degraded(True, reason_code)
        self._schedule_reconnect()

    async def _graceful_close_socket(
        self,
        ws: Any | None,
        recv_task: asyncio.Task[None] | None,
        *,
        drain_s: float = 0.0,
    ) -> None:
        if ws is not None:
            try:
                await asyncio.wait_for(
                    ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}})),
                    timeout=0.45,
                )
            except Exception:
                pass
            if drain_s > 0:
                await asyncio.sleep(drain_s)
            try:
                await asyncio.wait_for(ws.close(), timeout=0.45)
            except Exception:
                pass
        if recv_task is not None and not recv_task.done():
            recv_task.cancel()
            try:
                await recv_task
            except (asyncio.CancelledError, Exception):
                pass

    def _arm_rotation_timer(self, *, delay_s: float | None = None) -> None:
        current = asyncio.current_task()
        if (
            self._rotation_task is not None
            and not self._rotation_task.done()
            and self._rotation_task is not current
        ):
            self._rotation_task.cancel()
        if not self._running:
            return
        wait_s = self._rotation_interval_s if delay_s is None else max(0.05, delay_s)
        self._rotation_task = asyncio.create_task(
            self._rotation_timer_loop(wait_s), name="gemini-stt-rotation"
        )

    async def _rotation_timer_loop(self, delay_s: float) -> None:
        try:
            await asyncio.sleep(delay_s)
            if self._running and self._primary_ws is not None:
                await self.rotate_now(reason="SCHEDULED_ROTATION")
        except asyncio.CancelledError:
            return

    async def _debounced_vocab_swap(self) -> None:
        try:
            if self._vocab_debounce_s > 0:
                await asyncio.sleep(self._vocab_debounce_s)
            elapsed = time.monotonic() - self._last_swap_ts
            if elapsed < self._vocab_min_swap_interval_s:
                await asyncio.sleep(self._vocab_min_swap_interval_s - elapsed)
            if self._running and self._primary_ws is not None:
                await self.rotate_now(reason="VOCAB_UPDATE")
        except asyncio.CancelledError:
            return

    def _schedule_reconnect(self) -> None:
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        if not self._running:
            return
        self._reconnect_task = asyncio.create_task(
            self._reconnect_loop(), name="gemini-stt-reconnect"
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
                    ws, recv_task = await self._open_configured_socket(api_key)
                except Exception:
                    self._diagnostics.record(
                        "STT_RECONNECT_FAILED",
                        error_code="RECONNECT_RETRY_FAILED",
                        attempt=attempt,
                    )
                    continue

                async with self._swap_lock:
                    if not self._running:
                        await self._graceful_close_socket(ws, recv_task, drain_s=0.0)
                        return
                    self._primary_ws = ws
                    self._primary_recv_task = recv_task
                    self._last_swap_ts = time.monotonic()
                await self._set_degraded(False, "STT_RECOVERED")
                self._arm_rotation_timer()
                return
        except asyncio.CancelledError:
            return

    async def _set_degraded(self, degraded: bool, reason_code: str) -> None:
        changed = degraded != self._degraded
        self._degraded = degraded
        if degraded:
            self._diagnostics.record("STT_DEGRADED_MODE", error_code=reason_code)
            log_event("STREAM/STT", "entered Degraded Mode", code=reason_code)
        elif changed:
            self._diagnostics.record("STT_RECOVERED")
            log_event("STREAM/STT", "recovered from Degraded Mode", code=reason_code)
        if changed and self._on_degraded_change is not None:
            await self._on_degraded_change(degraded, reason_code)
