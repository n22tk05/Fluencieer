"""Structured real-time console logger for Fluencieer Local Server.

Prints timestamped (`HH:MM:SS.mmm`) operational status, streaming pipelines
(WS / PCM16 / Gemini Live STT), and GPU inference timings (`prefill_ms`,
`topk_ms`, `first_partial_ms`, `decode_ms`, `total_ms`, `abort_ms`, `wipe_ms`)
directly to stdout without affecting the numeric-only `DiagnosticsBuffer` (§5.5).
"""

from __future__ import annotations

import datetime
from typing import Any


def log_event(category: str, message: str, **fields: Any) -> None:
    """Emit a single timestamped structured log line to stdout."""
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
