"""Structured real-time console logger for Fluencieer Local Server.

Prints timestamped (`HH:MM:SS.mmm`) operational status, streaming pipelines
(WS / PCM16 / Gemini Live STT), and GPU inference timings (`prefill_ms`,
`topk_ms`, `first_partial_ms`, `decode_ms`, `total_ms`, `abort_ms`, `wipe_ms`)
directly to stdout without affecting the numeric-only `DiagnosticsBuffer` (§5.5).
"""

from __future__ import annotations

import datetime
import os
from typing import Any

_ERROR_TOKENS = ("error", "failed", "fail", "crash", "unhealthy", "exhausted", "429", "missing")


def _is_verbose_enabled() -> bool:
    return os.environ.get("FLUENCIEER_VERBOSE_LOG", "0").strip().lower() in {"1", "true", "yes", "on"}


def _is_important_log(message: str, fields: dict[str, Any]) -> bool:
    if any(k in fields and fields[k] is not None for k in ("err", "error", "error_code")):
        return True
    low = message.lower()
    return any(tok in low for tok in _ERROR_TOKENS)


def log_event(category: str, message: str, **fields: Any) -> None:
    """Emit a timestamped log line to stdout (errors/warnings only unless `FLUENCIEER_VERBOSE_LOG=1`)."""
    if not _is_verbose_enabled() and not _is_important_log(message, fields):
        return
    now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    if fields:
        parts: list[str] = []
        for k, v in fields.items():
            if v is None:
                continue
            if isinstance(v, float):
                parts.append(f"{k}={v:.2f}")
            else:
                parts.append(f"{k}={v}")
        suffix = f" | {' '.join(parts)}" if parts else ""
    else:
        suffix = ""
    print(f"[{now}] [{category}] {message}{suffix}", flush=True)
