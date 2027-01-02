"""White-Box Session Event Bus with in-memory snapshot, async JSONL writer, and WS fan-out.

Architecture invariants:
- Independent of numeric-only `DiagnosticsBuffer` (FR-15 untouched).
- Default-on (`enabled=True`), zero-blocking hot path (`emit` / `emit_audio_meter` never block
  callers; on subscriber backpressure, oldest `audio.meter` frames are dropped first).
- Strict secret redaction before touching snapshot RAM, JSONL disk, or live WebSockets.
- Three synchronized outputs from one event stream:
  1. In-memory Session Snapshot (`get_snapshot()`) for instant mid-session React hydration,
     cleanly zero-cleared on `wipe()` / `end_session()`.
  2. Dedicated background JSONL writer (`local-server/session_logs/session-YYYYMMDD-HHMMSS.jsonl`),
     never persisting `audio.meter`, deduplicating `shared_head` via short SHA-256 hash.
  3. Multi-client live WebSocket subscriber fan-out (including ~4-5 Hz throttled `audio.meter`).
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import hashlib
import json
import math
import queue
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.core.runtime_log import log_event

DEFAULT_LOGS_DIR = Path(__file__).resolve().parents[2] / "session_logs"
REDACTED = "[REDACTED]"

_SAFE_SESSION_ID_RE = re.compile(r"^session-[A-Za-z0-9_-]{1,64}$")

# Exact normalized key names (lowercased, '-' -> '_') whose values must always be redacted.
# Deliberately excludes numeric token-count keys (`token_budget`, `promptTokenCount`, `subgraph_tokens`, etc.).
_SENSITIVE_KEY_EXACT: frozenset[str] = frozenset(
    {
        "x_goog_api_key",
        "authorization",
        "proxy_authorization",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "refresh_token",
        "auth_token",
        "session_token",
        "bearer_token",
        "id_token",
        "github_token",
        "github_pat",
        "deepgram_api_key",
        "deepgram_key",
        "gemini_api_key",
        "gemini_key",
        "llama_api_key",
        "pat",
        "secret",
        "client_secret",
        "api_secret",
        "password",
        "passwd",
        "private_key",
        "cookie",
        "set_cookie",
    }
)

_SENSITIVE_KEY_SUFFIXES: tuple[str, ...] = (
    "_api_key",
    "_apikey",
    "_secret",
    "_password",
    "_passwd",
    "_pat",
    "_private_key",
    "_auth_token",
    "_access_token",
    "_refresh_token",
    "_session_token",
    "_bearer_token",
    "_github_token",
)

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "token",
        "access_token",
        "auth",
        "auth_token",
        "secret",
        "x-goog-api-key",
    }
)

# String-level secret redaction patterns (order matters: more specific first).
_QUERY_SECRET_RE = re.compile(
    r"([?&](?:key|api_key|apikey|token|access_token|auth|auth_token|secret|x-goog-api-key)=)([^&\s'\"#]+)",
    re.IGNORECASE,
)
_HEADER_SECRET_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])((?:x-goog-api-key|authorization|proxy-authorization|api_key|apikey|access_token|refresh_token|auth_token|session_token|bearer_token|github_token|client_secret|api_secret)\s*[:=]\s*|token\s*=\s*)(?:(?:Bearer|Token|Basic)\s+)?([^\s,;\"'\r\n]+)",
    re.IGNORECASE,
)
_AUTH_SCHEME_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])"
    r"((?i:Bearer)\s+|(?i:Token)\s+(?=[A-Za-z0-9._\-~+/]*(?:[0-9_+/=]|[A-Z]{2}|[a-z][A-Z])))"
    r"([A-Za-z0-9._\-~+/]{10,}=*)"
)
_CLI_API_KEY_RE = re.compile(
    r"(--api-key(?:\s+|=))([^\s\"']+)",
    re.IGNORECASE,
)
_GOOGLE_API_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b")
_GITHUB_PAT_RE = re.compile(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")

_MAX_GEMINI_CALLS = 500
_MAX_DIGEST_HISTORY = 200
_MAX_EVICTIONS = 500
_MAX_INTERIMS_PER_TURN = 40
_MAX_RAW_EVENTS_PER_TURN = 200
_WRITER_QUEUE_MAX = 4096
_IDLE_LIVE_ONLY_TYPES: frozenset[str] = frozenset(
    {
        "sys.health",
        "audio.device_status",
        "stt.engine_status",
    }
)


def is_valid_session_id(session_id: str) -> bool:
    """Validate that a session_id is safe for filename resolution (no path traversal)."""
    return isinstance(session_id, str) and bool(_SAFE_SESSION_ID_RE.fullmatch(session_id))


def sanitize_url(url: str) -> str:
    """Remove sensitive query parameters (e.g. `?key=...`, `?token=...`) from a URL."""
    if not url:
        return ""
    try:
        parts = urlsplit(url)
        if not parts.query:
            return redact_string(url)
        kept = [
            (k, REDACTED if k.lower() in _SENSITIVE_QUERY_KEYS else redact_string(v))
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
        ]
        cleaned = urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urlencode(kept), parts.fragment)
        )
        return redact_string(cleaned)
    except Exception:
        return redact_string(url)


def _is_sensitive_key(key: str) -> bool:
    norm = key.strip().lower().replace("-", "_")
    if norm in _SENSITIVE_KEY_EXACT:
        return True
    return norm.endswith(_SENSITIVE_KEY_SUFFIXES)


def redact_string(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Strip/redact API keys, Authorization headers, query keys, and provider tokens."""
    if not text:
        return text
    out = _QUERY_SECRET_RE.sub(rf"\1{REDACTED}", text)
    out = _HEADER_SECRET_RE.sub(rf"\1{REDACTED}", out)
    out = _AUTH_SCHEME_RE.sub(rf"\1{REDACTED}", out)
    out = _CLI_API_KEY_RE.sub(rf"\1{REDACTED}", out)
    out = _GOOGLE_API_KEY_RE.sub(REDACTED, out)
    out = _GITHUB_PAT_RE.sub(REDACTED, out)
    for secret in extra_secrets:
        if secret and secret in out:
            out = out.replace(secret, REDACTED)
    return out


def redact_secrets(value: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively sanitize and JSON-normalize any payload before snapshot/JSONL/WS output."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return redact_string(value, extra_secrets)
    if isinstance(value, Path):
        return redact_string(str(value), extra_secrets)
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            k = str(raw_k)
            if _is_sensitive_key(k):
                # Preserve numeric metrics/scores (e.g., hotword scores["TOKEN"] = 7.85)
                # while still redacting all string/bytes/object secret values.
                if not isinstance(raw_v, bool) and isinstance(raw_v, (int, float)):
                    result[k] = raw_v if math.isfinite(raw_v) else None
                else:
                    result[k] = REDACTED if raw_v not in (None, "") else ""
            elif k.lower() in {"url", "endpoint", "ws_url", "request_url"} and isinstance(raw_v, str):
                result[k] = sanitize_url(redact_string(raw_v, extra_secrets))
            else:
                result[k] = redact_secrets(raw_v, extra_secrets)
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_secrets(item, extra_secrets) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return redact_secrets(dataclasses.asdict(value), extra_secrets)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return redact_secrets(value.model_dump(), extra_secrets)
        except Exception:
            pass
    return redact_string(str(value), extra_secrets)


def _new_turn_record(turn_id: int, ts_ms: int, stage: str = "present") -> dict[str, Any]:
    return {
        "turn_id": turn_id,
        "started_ts_ms": ts_ms,
        "updated_ts_ms": ts_ms,
        "stage": stage,
        "partner_final": None,
        "translation": None,
        "user_interims": [],
        "user_final": None,
        "transitions": [],
        "gate_decisions": [],
        "retrieval": None,
        "retrievals": [],
        "facts_covered": [],
        "memory_snapshot": None,
        "prefills": [],
        "branches_runs": [],
        "latest_branches": None,
        "branch_locked": None,
        "adoption": None,
        "silence_gate": None,
        "change_transitions": [],
        "graph_deltas": [],
        "bookmarked": False,
        "bookmark_note": "",
        "raw_events": [],
    }


def _push_to_subscriber_queue(
    q: asyncio.Queue[dict[str, Any]], envelope: dict[str, Any]
) -> None:
    """Non-blocking push onto a subscriber queue, dropping oldest `audio.meter` first on full."""
    try:
        q.put_nowait(envelope)
        return
    except asyncio.QueueFull:
        pass

    # Backpressure: evict oldest `audio.meter` frame first to preserve real pipeline events.
    try:
        internal_deque = getattr(q, "_queue", None)
        dropped = False
        if internal_deque is not None:
            for idx, item in enumerate(internal_deque):
                if isinstance(item, dict) and item.get("type") == "audio.meter":
                    del internal_deque[idx]
                    dropped = True
                    break
        if not dropped:
            q.get_nowait()
        q.put_nowait(envelope)
    except Exception:
        pass


class _JsonlWriterWorker:
    """Dedicated background thread performing non-blocking append-only JSONL disk I/O."""

    _CMD_WRITE = "write"
    _CMD_OPEN = "open"
    _CMD_CLOSE = "close"
    _CMD_FLUSH = "flush"
    _CMD_STOP = "stop"

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=_WRITER_QUEUE_MAX)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stopped = False

    def _ensure_started(self) -> None:
        with self._lock:
            if self._stopped:
                return
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(
                    target=self._run,
                    name="fluencieer-event-jsonl",
                    daemon=True,
                )
                self._thread.start()

    def open_file(self, path: Path) -> None:
        self._ensure_started()
        self._enqueue((self._CMD_OPEN, path))

    def write_line(self, path: Path, line: str) -> None:
        self._ensure_started()
        self._enqueue((self._CMD_WRITE, (path, line)))

    def close_file(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return
        self._enqueue((self._CMD_CLOSE, None))

    def flush(self, timeout: float = 2.0) -> bool:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                return True
        done = threading.Event()
        try:
            self._q.put((self._CMD_FLUSH, done), timeout=timeout)
        except queue.Full:
            return False
        return done.wait(timeout=timeout)

    def stop(self, timeout: float = 2.0) -> None:
        with self._lock:
            self._stopped = True
            thread = self._thread
        if thread is None or not thread.is_alive():
            return
        try:
            self._q.put((self._CMD_STOP, None), timeout=timeout)
        except queue.Full:
            pass
        thread.join(timeout=timeout)

    def _enqueue(self, item: tuple[str, Any]) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            # Never block the hot path; drop oldest write if disk is severely stalled.
            try:
                self._q.get_nowait()
                self._q.put_nowait(item)
            except Exception:
                pass

    def _run(self) -> None:
        current_path: Path | None = None
        fh = None
        try:
            while True:
                cmd, arg = self._q.get()
                if cmd == self._CMD_OPEN:
                    target: Path = arg
                    if fh is not None and current_path != target:
                        try:
                            fh.flush()
                            fh.close()
                        except Exception:
                            pass
                        fh = None
                    current_path = target
                    try:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if fh is None:
                            fh = target.open("a", encoding="utf-8")
                    except Exception as exc:
                        fh = None
                        log_event("INSPECTOR/JSONL", "failed to open jsonl", err=type(exc).__name__)
                elif cmd == self._CMD_WRITE:
                    target_path, line = arg
                    try:
                        if fh is None or current_path != target_path:
                            if fh is not None:
                                try:
                                    fh.flush()
                                    fh.close()
                                except Exception:
                                    pass
                            target_path.parent.mkdir(parents=True, exist_ok=True)
                            fh = target_path.open("a", encoding="utf-8")
                            current_path = target_path
                        fh.write(line + "\n")
                        fh.flush()
                    except Exception as exc:
                        log_event("INSPECTOR/JSONL", "failed to write jsonl line", err=type(exc).__name__)
                elif cmd == self._CMD_CLOSE:
                    if fh is not None:
                        try:
                            fh.flush()
                            fh.close()
                        except Exception:
                            pass
                        fh = None
                    current_path = None
                elif cmd == self._CMD_FLUSH:
                    if fh is not None:
                        try:
                            fh.flush()
                        except Exception:
                            pass
                    if isinstance(arg, threading.Event):
                        arg.set()
                elif cmd == self._CMD_STOP:
                    if fh is not None:
                        try:
                            fh.flush()
                            fh.close()
                        except Exception:
                            pass
                        fh = None
                    break
        finally:
            if fh is not None:
                try:
                    fh.flush()
                    fh.close()
                except Exception:
                    pass


class SessionEventBus:
    """Central White-Box telemetry bus with RAM snapshot, JSONL persistence, and WS fan-out."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        logs_dir: Path | None = None,
        write_jsonl: bool = True,
        meter_interval_ms: float = 200.0,
    ) -> None:
        self._enabled = bool(enabled)
        self._logs_dir = (logs_dir or DEFAULT_LOGS_DIR).resolve()
        self._write_jsonl = bool(write_jsonl)
        self._meter_interval_s = max(0.0, meter_interval_ms / 1000.0)

        self._lock = threading.RLock()
        self._writer = _JsonlWriterWorker()
        self._extra_secrets: list[str] = []

        # Live WS subscribers: list of (loop, queue)
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []

        # Active session tracking
        self._session_id: str = ""
        self._session_file: Path | None = None
        self._active: bool = False
        self._seq: int = 0
        self._last_meter_mono: float = 0.0
        self._last_meter_turn_state: str = ""

        # Accumulated in-memory snapshot state (zero-cleared on wipe/end_session)
        self._session_meta: dict[str, Any] | None = None
        self._github_ingest: dict[str, Any] | None = None
        self._prep_ingested: dict[str, Any] | None = None
        self._gemini_calls: list[dict[str, Any]] = []
        self._graph: dict[str, Any] | None = None
        self._sanitization_report: dict[str, Any] | None = None
        self._hotwords: dict[str, Any] | None = None
        self._hotword_hits: dict[str, dict[str, Any]] = {}
        self._stt_status: dict[str, Any] = {"user": None, "partner": None}
        self._audio_device: dict[str, Any] | None = None
        self._latest_audio_meter: dict[str, Any] | None = None
        self._turns: dict[int, dict[str, Any]] = {}
        self._turn_order: list[int] = []
        self._digest_history: list[dict[str, Any]] = []
        self._memory_evictions: list[dict[str, Any]] = []
        self._latest_memory: dict[str, Any] | None = None
        self._prompt_heads: dict[str, dict[str, Any]] = {}
        self._bookmarks: dict[str, dict[str, Any]] = {}
        self._latest_health: dict[str, Any] | None = None
        self._window_stats: dict[str, Any] | None = None
        self._turn_state: str = "IDLE"
        self._current_stage: str = "present"
        self._stage_history: list[dict[str, Any]] = []
        self._graph_deltas: list[dict[str, Any]] = []
        self._change_transitions: list[dict[str, Any]] = []
        self._silence_gates: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def logs_dir(self) -> Path:
        return self._logs_dir

    @property
    def session_id(self) -> str:
        with self._lock:
            return self._session_id

    @property
    def session_file(self) -> Path | None:
        with self._lock:
            return self._session_file

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def register_secret(self, secret: str | None) -> None:
        """Register a runtime secret string (>= 8 chars) to guarantee redaction if ever seen."""
        if not secret or len(secret.strip()) < 8:
            return
        cleaned = secret.strip()
        with self._lock:
            if cleaned not in self._extra_secrets:
                self._extra_secrets.append(cleaned)

    def _secrets_tuple(self) -> tuple[str, ...]:
        return tuple(self._extra_secrets)

    def _generate_session_id(self) -> str:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = f"session-{stamp}"
        candidate = base
        suffix = 1
        while (self._logs_dir / f"{candidate}.jsonl").exists() or candidate == self._session_id:
            candidate = f"{base}-{suffix}"
            suffix += 1
        return candidate

    def start_session(
        self,
        meta: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
    ) -> str:
        """Start a new telemetry session, initialize its JSONL log, and emit `session.start`."""
        if not self._enabled:
            return ""

        with self._lock:
            if self._active and self._session_id:
                self._end_session_locked(reason="new_session_started", clear_ram=True)
            else:
                self._clear_ram_locked()

            if session_id is not None:
                if not is_valid_session_id(session_id):
                    raise ValueError(f"Invalid session_id: {session_id!r}")
                sid = session_id
            else:
                sid = self._generate_session_id()

            self._session_id = sid
            self._active = True
            self._seq = 0
            self._session_file = (
                self._logs_dir / f"{sid}.jsonl" if self._write_jsonl else None
            )
            if self._session_file is not None:
                self._writer.open_file(self._session_file)

            started_at = datetime.now().isoformat(timespec="seconds")
            payload = dict(meta) if meta else {}
            payload.setdefault("session_id", sid)
            payload.setdefault("started_at", started_at)

            envelope = self._emit_locked("session.start", payload, turn_id=None, persist=True)

        if envelope is not None:
            log_event("INSPECTOR", "session started", session_id=sid)
        return sid

    def ensure_session(self, meta: dict[str, Any] | None = None) -> str:
        """Ensure an active session exists without resetting an already-active session."""
        if not self._enabled:
            return ""
        with self._lock:
            if self._active and self._session_id:
                if meta:
                    clean_meta = redact_secrets(dict(meta), self._secrets_tuple())
                    if self._session_meta is None:
                        self._session_meta = clean_meta
                    else:
                        self._session_meta.update(clean_meta)
                return self._session_id
        return self.start_session(meta)

    def end_session(
        self,
        reason: str = "session_ended",
        *,
        clear_ram: bool = True,
    ) -> None:
        """Emit `session.end`, close the active JSONL file, and optionally zero-clear RAM."""
        if not self._enabled:
            return
        with self._lock:
            self._end_session_locked(reason=reason, clear_ram=clear_ram)

    def _end_session_locked(self, *, reason: str, clear_ram: bool) -> None:
        if self._active and self._session_id:
            ended_at = datetime.now().isoformat(timespec="seconds")
            self._emit_locked(
                "session.end",
                {
                    "session_id": self._session_id,
                    "ended_at": ended_at,
                    "reason": reason,
                },
                turn_id=None,
                persist=True,
            )
        self._active = False
        if self._write_jsonl:
            self._writer.close_file()
        if clear_ram:
            self._clear_ram_locked()

    def wipe(self) -> None:
        """FR-15 compliant non-blocking wipe: closes active JSONL and zero-clears RAM snapshot."""
        with self._lock:
            if self._enabled and self._active and self._session_id:
                self._end_session_locked(reason="fr15_wipe", clear_ram=True)
            else:
                if self._write_jsonl:
                    self._writer.close_file()
                self._clear_ram_locked()

    def _clear_ram_locked(self) -> None:
        """Zero-clear every accumulated in-memory reference so no session context lingers in RAM."""
        self._session_id = ""
        self._session_file = None
        self._active = False
        self._seq = 0
        self._last_meter_mono = 0.0
        self._last_meter_turn_state = ""

        self._session_meta = None
        self._github_ingest = None
        self._prep_ingested = None
        self._gemini_calls.clear()
        self._graph = None
        self._sanitization_report = None
        self._hotwords = None
        self._hotword_hits.clear()
        self._stt_status = {"user": None, "partner": None}
        self._audio_device = None
        self._latest_audio_meter = None
        self._turns.clear()
        self._turn_order.clear()
        self._digest_history.clear()
        self._memory_evictions.clear()
        self._latest_memory = None
        self._prompt_heads.clear()
        self._bookmarks.clear()
        self._latest_health = None
        self._window_stats = None
        self._turn_state = "IDLE"
        self._current_stage = "present"
        self._stage_history.clear()
        self._graph_deltas.clear()
        self._change_transitions.clear()
        self._silence_gates.clear()

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
        *,
        turn_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Non-blocking emit for any white-box event (snapshot + JSONL + live WS)."""
        if not self._enabled:
            return None
        if event_type == "audio.meter":
            self.emit_audio_meter(payload or {}, turn_id=turn_id)
            return None

        with self._lock:
            if not self._active and event_type in _IDLE_LIVE_ONLY_TYPES:
                # Broadcast ambient health/device telemetry to live WS without creating an empty .jsonl file.
                clean_payload = redact_secrets(payload or {}, self._secrets_tuple())
                if not isinstance(clean_payload, dict):
                    clean_payload = {"value": clean_payload}
                envelope: dict[str, Any] = {
                    "seq": 0,
                    "ts_ms": int(time.time() * 1000),
                    "session_id": "",
                    "turn_id": turn_id,
                    "type": event_type,
                    "payload": clean_payload,
                }
                self._apply_to_snapshot_locked(envelope)
                self._broadcast_locked(envelope)
                return envelope
            if not self._session_id and event_type != "session.end":
                self._ensure_lazy_session_locked()
            return self._emit_locked(event_type, payload or {}, turn_id=turn_id, persist=True)

    def emit_audio_meter(
        self,
        payload: dict[str, Any],
        *,
        turn_id: int | None = None,
        force: bool = False,
    ) -> bool:
        """Non-blocking live-only `audio.meter` broadcast (~4-5 Hz throttle, NEVER written to JSONL)."""
        if not self._enabled:
            return False

        now_mono = time.monotonic()
        incoming_state = str(payload.get("turn_state", "")) if isinstance(payload, dict) else ""

        with self._lock:
            state_changed = bool(incoming_state) and incoming_state != self._last_meter_turn_state
            if (
                not force
                and not state_changed
                and self._meter_interval_s > 0.0
                and (now_mono - self._last_meter_mono) < self._meter_interval_s
            ):
                return False

            self._last_meter_mono = now_mono
            if incoming_state:
                self._last_meter_turn_state = incoming_state

            clean_payload = redact_secrets(dict(payload), self._secrets_tuple())
            envelope: dict[str, Any] = {
                "seq": 0,
                "ts_ms": int(time.time() * 1000),
                "session_id": self._session_id,
                "turn_id": turn_id,
                "type": "audio.meter",
                "payload": clean_payload,
            }
            self._latest_audio_meter = clean_payload
            if incoming_state:
                self._turn_state = incoming_state
            self._broadcast_locked(envelope)
            return True

    def register_prompt_head(
        self,
        shared_head_text: str,
        *,
        turn_id: int | None = None,
        approx_tokens: int | None = None,
    ) -> str:
        """Deduplicate `shared_head` by short SHA-256 hash; emits `prompt.head_defined` once per unique hash."""
        clean_text = redact_string(shared_head_text or "", self._secrets_tuple())
        head_hash = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()[:16]
        if not self._enabled:
            return head_hash

        with self._lock:
            if not self._session_id:
                self._ensure_lazy_session_locked()
            if head_hash not in self._prompt_heads:
                est_tokens = (
                    int(approx_tokens)
                    if approx_tokens is not None
                    else (max(1, len(clean_text) // 4) if clean_text else 0)
                )
                self._emit_locked(
                    "prompt.head_defined",
                    {
                        "shared_head_hash": head_hash,
                        "shared_head_text": clean_text,
                        "approx_tokens": est_tokens,
                    },
                    turn_id=turn_id,
                    persist=True,
                )
        return head_hash

    def add_bookmark(
        self,
        turn_id: int,
        bookmarked: bool = True,
        note: str = "",
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist a `turn.bookmarked` event to the active session or a historical `.jsonl` file."""
        if isinstance(turn_id, bool) or not isinstance(turn_id, int):
            raise ValueError("turn_id must be an integer")
        clean_note = redact_string(str(note or ""), self._secrets_tuple())

        with self._lock:
            is_active_target = (
                (session_id is None or session_id == self._session_id)
                and bool(self._session_id)
                and self._active
            )
            if is_active_target:
                env = self._emit_locked(
                    "turn.bookmarked",
                    {
                        "turn_id": turn_id,
                        "bookmarked": bool(bookmarked),
                        "note": clean_note,
                    },
                    turn_id=turn_id,
                    persist=True,
                )
                assert env is not None
                return env

        # Target is either a historical `.jsonl` session file or no active session exists.
        if not session_id:
            if not self._enabled:
                return {
                    "seq": 0,
                    "ts_ms": int(time.time() * 1000),
                    "session_id": "",
                    "turn_id": turn_id,
                    "type": "turn.bookmarked",
                    "payload": {
                        "turn_id": turn_id,
                        "bookmarked": bool(bookmarked),
                        "note": clean_note,
                    },
                }
            # Lazily start a session if active session wasn't started yet and no session_id given.
            with self._lock:
                if not self._session_id:
                    self._ensure_lazy_session_locked()
                env = self._emit_locked(
                    "turn.bookmarked",
                    {
                        "turn_id": turn_id,
                        "bookmarked": bool(bookmarked),
                        "note": clean_note,
                    },
                    turn_id=turn_id,
                    persist=True,
                )
                assert env is not None
                return env

        # Historical `.jsonl` file append
        target_path = self._resolve_session_path(session_id)
        if not target_path.is_file():
            raise FileNotFoundError(f"Session log not found: {session_id}")

        next_seq = 1
        try:
            with target_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        obj = json.loads(stripped)
                        seq_val = obj.get("seq")
                        if isinstance(seq_val, int) and seq_val >= next_seq:
                            next_seq = seq_val + 1
                    except Exception:
                        next_seq += 1
        except Exception:
            pass

        envelope: dict[str, Any] = {
            "seq": next_seq,
            "ts_ms": int(time.time() * 1000),
            "session_id": session_id,
            "turn_id": turn_id,
            "type": "turn.bookmarked",
            "payload": {
                "turn_id": turn_id,
                "bookmarked": bool(bookmarked),
                "note": clean_note,
            },
        }
        line_json = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
        with target_path.open("a", encoding="utf-8") as fh:
            fh.write(line_json + "\n")
        return envelope

    def _ensure_lazy_session_locked(self) -> None:
        sid = self._generate_session_id()
        self._session_id = sid
        self._active = True
        self._seq = 0
        self._session_file = (
            self._logs_dir / f"{sid}.jsonl" if self._write_jsonl else None
        )
        if self._session_file is not None:
            self._writer.open_file(self._session_file)

    def _emit_locked(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        turn_id: int | None,
        persist: bool,
    ) -> dict[str, Any] | None:
        self._seq += 1
        ts_ms = int(time.time() * 1000)
        clean_payload = redact_secrets(payload, self._secrets_tuple())
        if not isinstance(clean_payload, dict):
            clean_payload = {"value": clean_payload}

        envelope: dict[str, Any] = {
            "seq": self._seq,
            "ts_ms": ts_ms,
            "session_id": self._session_id,
            "turn_id": turn_id,
            "type": event_type,
            "payload": clean_payload,
        }

        self._apply_to_snapshot_locked(envelope)

        if persist and self._write_jsonl and self._session_file is not None:
            line = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
            self._writer.write_line(self._session_file, line)

        self._broadcast_locked(envelope)
        return envelope

    def _get_or_create_turn_locked(self, turn_id: int, ts_ms: int) -> dict[str, Any]:
        rec = self._turns.get(turn_id)
        if rec is None:
            rec = _new_turn_record(turn_id, ts_ms, stage=self._current_stage)
            # Apply pre-existing bookmark if any
            bm = self._bookmarks.get(str(turn_id))
            if bm is not None:
                rec["bookmarked"] = bool(bm.get("bookmarked", False))
                rec["bookmark_note"] = str(bm.get("note", ""))
            self._turns[turn_id] = rec
            self._turn_order.append(turn_id)
        else:
            rec["updated_ts_ms"] = ts_ms
        return rec

    def _apply_to_snapshot_locked(self, envelope: dict[str, Any]) -> None:
        etype = envelope["type"]
        payload = envelope["payload"]
        ts_ms = envelope["ts_ms"]
        seq = envelope["seq"]
        turn_id = envelope["turn_id"]

        turn_rec: dict[str, Any] | None = None
        if turn_id is not None and isinstance(turn_id, int) and not isinstance(turn_id, bool):
            turn_rec = self._get_or_create_turn_locked(turn_id, ts_ms)
            if len(turn_rec["raw_events"]) < _MAX_RAW_EVENTS_PER_TURN:
                turn_rec["raw_events"].append(envelope)

        if etype == "session.start":
            self._session_meta = dict(payload)
            self._active = True
        elif etype == "session.end":
            self._active = False
            if self._session_meta is not None:
                self._session_meta["ended_at"] = payload.get("ended_at")
                self._session_meta["end_reason"] = payload.get("reason")
        elif etype == "prep.github_fetch":
            self._github_ingest = {**payload, "seq": seq, "ts_ms": ts_ms}
        elif etype == "prep.ingested":
            self._prep_ingested = {**payload, "seq": seq, "ts_ms": ts_ms}
        elif etype == "gemini.call":
            self._gemini_calls.append({**payload, "seq": seq, "ts_ms": ts_ms, "turn_id": turn_id})
            if len(self._gemini_calls) > _MAX_GEMINI_CALLS:
                del self._gemini_calls[0]
        elif etype == "graph.built":
            nested = payload.get("graph") if isinstance(payload.get("graph"), dict) else {}
            nodes = nested.get("nodes", payload.get("nodes", []))
            edges = nested.get("edges", payload.get("edges", []))
            self._graph = {
                "builder": payload.get("builder"),
                "fallback_reason": payload.get("fallback_reason"),
                "build_ms": payload.get("build_ms"),
                "embed_ms": payload.get("embed_ms"),
                "embed_backend": payload.get("embed_backend"),
                "nodes": copy.deepcopy(nodes) if isinstance(nodes, list) else [],
                "edges": copy.deepcopy(edges) if isinstance(edges, list) else [],
            }
            if isinstance(payload.get("sanitization_report"), dict):
                self._sanitization_report = copy.deepcopy(payload["sanitization_report"])
        elif etype == "hotwords.resolved":
            self._hotwords = dict(payload)
        elif etype == "hotwords.hit":
            term = str(payload.get("term", "")).strip()
            if term:
                prev = self._hotword_hits.get(term)
                hit_count = payload.get("hit_count")
                if not isinstance(hit_count, int):
                    hit_count = (prev["hit_count"] + 1) if prev else 1
                self._hotword_hits[term] = {
                    "term": term,
                    "bucket": payload.get("bucket", prev["bucket"] if prev else "all_terms"),
                    "hit_count": hit_count,
                    "last_turn_id": payload.get("turn_id", turn_id),
                }
        elif etype == "stt.engine_status":
            if "user" in payload or "partner" in payload:
                if "user" in payload and isinstance(payload["user"], dict):
                    self._stt_status["user"] = dict(payload["user"])
                if "partner" in payload and isinstance(payload["partner"], dict):
                    self._stt_status["partner"] = dict(payload["partner"])
            elif payload.get("role") in {"user", "partner"}:
                role = str(payload["role"])
                self._stt_status[role] = dict(payload)
            else:
                self._stt_status.update(payload)
        elif etype == "stt.user_interim":
            if turn_rec is not None:
                interims = turn_rec["user_interims"]
                interims.append({**payload, "seq": seq, "ts_ms": ts_ms})
                if len(interims) > _MAX_INTERIMS_PER_TURN:
                    del interims[0]
        elif etype == "stt.user_final":
            if turn_rec is not None:
                turn_rec["user_final"] = {**payload, "seq": seq, "ts_ms": ts_ms}
        elif etype == "stt.partner_final":
            if turn_rec is not None:
                turn_rec["partner_final"] = {**payload, "seq": seq, "ts_ms": ts_ms}
        elif etype == "stt.translation":
            if turn_rec is not None:
                turn_rec["translation"] = {**payload, "seq": seq, "ts_ms": ts_ms}
        elif etype == "stt.window_stats":
            self._window_stats = {**payload, "ts_ms": ts_ms}
        elif etype == "audio.device_status":
            self._audio_device = dict(payload)
        elif etype == "turn.transition":
            to_state = payload.get("to_state")
            if isinstance(to_state, str) and to_state:
                self._turn_state = to_state
            if turn_rec is not None:
                turn_rec["transitions"].append({**payload, "seq": seq, "ts_ms": ts_ms})
        elif etype == "gate.decision":
            if turn_rec is not None:
                turn_rec["gate_decisions"].append({**payload, "seq": seq, "ts_ms": ts_ms})
        elif etype == "retrieval.subgraph":
            if turn_rec is not None:
                entry = {**payload, "seq": seq, "ts_ms": ts_ms}
                turn_rec["retrieval"] = entry
                turn_rec["retrievals"].append(entry)
        elif etype == "fact.covered":
            if turn_rec is not None:
                turn_rec["facts_covered"].append({**payload, "seq": seq, "ts_ms": ts_ms})
            # Reflect live fact coverage inside cached graph snapshot
            if self._graph is not None:
                target_node_id = payload.get("node_id")
                fact_idx = payload.get("fact_index")
                new_mentions = payload.get("new_mention_count")
                for node in self._graph.get("nodes", []):
                    if isinstance(node, dict) and node.get("id") == target_node_id:
                        if isinstance(new_mentions, int):
                            node["mention_count"] = new_mentions
                        facts = node.get("facts")
                        if (
                            isinstance(facts, list)
                            and isinstance(fact_idx, int)
                            and 0 <= fact_idx < len(facts)
                        ):
                            fitem = facts[fact_idx]
                            if isinstance(fitem, dict):
                                fitem["covered"] = True
                                fitem["covered_turn_id"] = turn_id
                            elif isinstance(fitem, str):
                                facts[fact_idx] = {
                                    "text": fitem,
                                    "covered": True,
                                    "covered_turn_id": turn_id,
                                }
                        break
        elif etype == "memory.snapshot":
            self._latest_memory = {**payload, "seq": seq, "ts_ms": ts_ms, "turn_id": turn_id}
            if turn_rec is not None:
                turn_rec["memory_snapshot"] = {**payload, "seq": seq, "ts_ms": ts_ms}
        elif etype == "memory.evicted":
            self._memory_evictions.append(
                {**payload, "seq": seq, "ts_ms": ts_ms, "turn_id": turn_id}
            )
            if len(self._memory_evictions) > _MAX_EVICTIONS:
                del self._memory_evictions[0]
        elif etype == "digest.updated":
            self._digest_history.append(
                {**payload, "seq": seq, "ts_ms": ts_ms, "turn_id": turn_id}
            )
            if len(self._digest_history) > _MAX_DIGEST_HISTORY:
                del self._digest_history[0]
        elif etype == "prompt.head_defined":
            h = str(payload.get("shared_head_hash", "")).strip()
            if h:
                self._prompt_heads[h] = {
                    "shared_head_hash": h,
                    "shared_head_text": str(payload.get("shared_head_text", "")),
                    "approx_tokens": int(payload.get("approx_tokens", 0) or 0),
                }
        elif etype == "prefill.done":
            if turn_rec is not None:
                turn_rec["prefills"].append({**payload, "seq": seq, "ts_ms": ts_ms})
        elif etype == "branches.generated":
            if turn_rec is not None:
                entry = {**payload, "seq": seq, "ts_ms": ts_ms}
                turn_rec["branches_runs"].append(entry)
                turn_rec["latest_branches"] = entry
        elif etype == "branch.locked":
            if turn_rec is not None:
                turn_rec["branch_locked"] = {**payload, "seq": seq, "ts_ms": ts_ms}
        elif etype == "branch.adoption":
            if turn_rec is not None:
                turn_rec["adoption"] = {**payload, "seq": seq, "ts_ms": ts_ms}
        elif etype == "sys.health":
            self._latest_health = {**payload, "ts_ms": ts_ms}
        elif etype == "turn.bookmarked":
            bm_tid = payload.get("turn_id", turn_id)
            if isinstance(bm_tid, int) and not isinstance(bm_tid, bool):
                is_bm = bool(payload.get("bookmarked", True))
                note_str = str(payload.get("note", ""))
                self._bookmarks[str(bm_tid)] = {
                    "turn_id": bm_tid,
                    "bookmarked": is_bm,
                    "note": note_str,
                    "ts_ms": ts_ms,
                }
                existing_turn = self._turns.get(bm_tid)
                if existing_turn is not None:
                    existing_turn["bookmarked"] = is_bm
                    existing_turn["bookmark_note"] = note_str
        elif etype == "stage.changed":
            new_stage = str(payload.get("stage", "")).strip()
            if new_stage:
                self._current_stage = new_stage
            entry = {**payload, "seq": seq, "ts_ms": ts_ms, "turn_id": turn_id}
            self._stage_history.append(entry)
            if len(self._stage_history) > _MAX_DIGEST_HISTORY:
                del self._stage_history[0]
            if turn_rec is not None and new_stage:
                turn_rec["stage"] = new_stage
        elif etype == "graph.delta_applied":
            entry = {
                **{k: v for k, v in payload.items() if k != "graph"},
                "seq": seq,
                "ts_ms": ts_ms,
                "turn_id": turn_id,
            }
            self._graph_deltas.append(entry)
            if len(self._graph_deltas) > _MAX_DIGEST_HISTORY:
                del self._graph_deltas[0]
            if turn_rec is not None:
                turn_rec["graph_deltas"].append(entry)
            # Keep RAM graph snapshot synchronized for mid-session WebSocket hydration
            updated_graph = payload.get("graph")
            if isinstance(updated_graph, dict):
                nodes = updated_graph.get("nodes")
                edges = updated_graph.get("edges")
                if self._graph is None:
                    self._graph = {
                        "builder": updated_graph.get("builder", "live_delta"),
                        "fallback_reason": None,
                        "build_ms": 0.0,
                        "embed_ms": 0.0,
                        "embed_backend": "bm25_only",
                        "nodes": copy.deepcopy(nodes) if isinstance(nodes, list) else [],
                        "edges": copy.deepcopy(edges) if isinstance(edges, list) else [],
                    }
                else:
                    if isinstance(nodes, list):
                        self._graph["nodes"] = copy.deepcopy(nodes)
                    if isinstance(edges, list):
                        self._graph["edges"] = copy.deepcopy(edges)
        elif etype == "change.transition":
            entry = {**payload, "seq": seq, "ts_ms": ts_ms, "turn_id": turn_id}
            self._change_transitions.append(entry)
            if len(self._change_transitions) > _MAX_DIGEST_HISTORY:
                del self._change_transitions[0]
            if turn_rec is not None:
                turn_rec["change_transitions"].append(entry)
            if self._graph is not None:
                target_nid = payload.get("node_id")
                to_change = payload.get("to_change")
                if target_nid and isinstance(to_change, str):
                    for node in self._graph.get("nodes", []):
                        if isinstance(node, dict) and node.get("id") == target_nid:
                            node["change"] = to_change
                            if payload.get("doc_value"):
                                node["doc_value"] = payload["doc_value"]
                            if payload.get("live_value"):
                                node["live_value"] = payload["live_value"]
                            break
        elif etype == "silence.gate":
            entry = {**payload, "seq": seq, "ts_ms": ts_ms, "turn_id": turn_id}
            self._silence_gates.append(entry)
            if len(self._silence_gates) > _MAX_DIGEST_HISTORY:
                del self._silence_gates[0]
            if turn_rec is not None:
                turn_rec["silence_gate"] = entry

    def get_snapshot(self) -> dict[str, Any]:
        """Return a deep JSON-serializable snapshot of accumulated session state for WS hydration."""
        with self._lock:
            ordered_turns = [copy.deepcopy(self._turns[tid]) for tid in self._turn_order if tid in self._turns]
            return {
                "session_id": self._session_id,
                "active": self._active,
                "seq": self._seq,
                "turn_state": self._turn_state,
                "session_meta": copy.deepcopy(self._session_meta),
                "github_ingest": copy.deepcopy(self._github_ingest),
                "prep_ingested": copy.deepcopy(self._prep_ingested),
                "gemini_calls": copy.deepcopy(self._gemini_calls),
                "graph": copy.deepcopy(self._graph),
                "sanitization_report": copy.deepcopy(self._sanitization_report),
                "hotwords": copy.deepcopy(self._hotwords),
                "hotword_hits": copy.deepcopy(self._hotword_hits),
                "stt_status": copy.deepcopy(self._stt_status),
                "audio_device": copy.deepcopy(self._audio_device),
                "latest_audio_meter": copy.deepcopy(self._latest_audio_meter),
                "turns": ordered_turns,
                "digest_history": copy.deepcopy(self._digest_history),
                "memory_evictions": copy.deepcopy(self._memory_evictions),
                "latest_memory": copy.deepcopy(self._latest_memory),
                "prompt_heads": copy.deepcopy(self._prompt_heads),
                "bookmarks": copy.deepcopy(self._bookmarks),
                "latest_health": copy.deepcopy(self._latest_health),
                "window_stats": copy.deepcopy(self._window_stats),
                "current_stage": self._current_stage,
                "stage_history": copy.deepcopy(self._stage_history),
                "graph_deltas": copy.deepcopy(self._graph_deltas),
                "change_transitions": copy.deepcopy(self._change_transitions),
                "silence_gates": copy.deepcopy(self._silence_gates),
            }

    def subscribe(self, maxsize: int = 256) -> asyncio.Queue[dict[str, Any]]:
        """Subscribe a live WebSocket client to receive broadcast events on the current event loop."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove a live WebSocket subscriber queue."""
        with self._lock:
            self._subscribers = [(lp, sq) for lp, sq in self._subscribers if sq is not q]

    def _broadcast_locked(self, envelope: dict[str, Any]) -> None:
        if not self._subscribers:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        alive: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []
        for loop, q in self._subscribers:
            if loop.is_closed():
                continue
            alive.append((loop, q))
            if loop is running_loop:
                _push_to_subscriber_queue(q, envelope)
            else:
                try:
                    loop.call_soon_threadsafe(_push_to_subscriber_queue, q, envelope)
                except RuntimeError:
                    pass
        self._subscribers = alive

    def _resolve_session_path(self, session_id: str) -> Path:
        if not is_valid_session_id(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")
        base_dir = self._logs_dir.resolve()
        candidate = (base_dir / f"{session_id}.jsonl").resolve()
        try:
            candidate.relative_to(base_dir)
        except ValueError as exc:
            raise ValueError(f"Path traversal rejected: {session_id!r}") from exc
        return candidate

    def list_sessions(self) -> list[dict[str, Any]]:
        """List available `session-*.jsonl` recordings in `logs_dir`, newest first."""
        if not self._logs_dir.is_dir():
            return []

        active_sid = self.session_id
        if active_sid:
            self.flush(timeout=0.5)

        entries: list[dict[str, Any]] = []
        for path in self._logs_dir.glob("session-*.jsonl"):
            if not path.is_file():
                continue
            sid = path.stem
            if not is_valid_session_id(sid):
                continue
            try:
                st = path.stat()
            except OSError:
                continue

            event_count = 0
            turn_ids: set[int] = set()
            bookmarks_state: dict[int, bool] = {}
            started_at: str | None = None
            try:
                with path.open("r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        event_count += 1
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        tid = obj.get("turn_id")
                        if isinstance(tid, int) and not isinstance(tid, bool):
                            turn_ids.add(tid)
                        etype = obj.get("type")
                        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
                        if etype == "session.start" and started_at is None:
                            started_at = payload.get("started_at")
                        elif etype == "turn.bookmarked":
                            bm_tid = payload.get("turn_id", tid)
                            if isinstance(bm_tid, int) and not isinstance(bm_tid, bool):
                                bookmarks_state[bm_tid] = bool(payload.get("bookmarked", True))
            except OSError:
                continue

            entries.append(
                {
                    "session_id": sid,
                    "filename": path.name,
                    "size_bytes": st.st_size,
                    "modified_ts": int(st.st_mtime * 1000),
                    "started_at": started_at,
                    "event_count": event_count,
                    "turn_count": len(turn_ids),
                    "bookmark_count": sum(1 for v in bookmarks_state.values() if v),
                    "active": sid == active_sid and self._active,
                }
            )

        entries.sort(key=lambda item: (item["modified_ts"], item["session_id"]), reverse=True)
        return entries

    def read_session_jsonl(self, session_id: str) -> str:
        """Read full UTF-8 JSONL content for a validated `session_id`."""
        path = self._resolve_session_path(session_id)
        if session_id == self.session_id:
            self.flush(timeout=1.0)
        if not path.is_file():
            raise FileNotFoundError(f"Session log not found: {session_id}")
        return path.read_text(encoding="utf-8")

    def flush(self, timeout: float = 2.0) -> bool:
        """Synchronously wait until all queued JSONL lines are flushed to disk."""
        if not self._write_jsonl:
            return True
        return self._writer.flush(timeout=timeout)

    async def aflush(self, timeout: float = 2.0) -> bool:
        """Async wrapper around `flush()` so callers don't block the event loop."""
        return await asyncio.to_thread(self.flush, timeout)

    def close(self) -> None:
        """Flush and stop the background JSONL writer thread cleanly."""
        self.flush(timeout=2.0)
        self._writer.stop(timeout=2.0)

    async def aclose(self) -> None:
        """Async shutdown: ends active session if open, flushes JSONL, stops writer."""
        with self._lock:
            if self._enabled and self._active and self._session_id:
                self._end_session_locked(reason="server_shutdown", clear_ram=True)
            else:
                self._clear_ram_locked()
        await asyncio.to_thread(self.close)
