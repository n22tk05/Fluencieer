"""Privacy-safe numeric-only diagnostics ring buffer (§5.5, FR-15).

Strictly forbids storing any user speech, transcripts, prompts, contexts,
tokens, API keys, or free-form strings. Only allowlisted enum event/error
codes and numeric metrics are accepted.
"""

from __future__ import annotations

import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

_CODE_RE = re.compile(r"^[A-Z0-9_]{1,48}$")

ALLOWED_NUMERIC_FIELDS: frozenset[str] = frozenset(
    {
        "ttft_ms",
        "decode_ms",
        "abort_ms",
        "vram_mb",
        "rss_mb",
        "private_mb",
        "ws_rotations",
        "mttr_ms",
        "slot_id",
        "wipe_ms",
        "download_mb",
        "http_status",
        "attempt",
    }
)


def _validate_code(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not _CODE_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must be an uppercase enum token matching ^[A-Z0-9_]{{1,48}}$"
        )
    return value


@dataclass(frozen=True, slots=True)
class DiagnosticRecord:
    """Single immutable privacy-safe diagnostic sample."""

    ts_ms: int
    event_code: str
    error_code: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ts_ms": self.ts_ms,
            "event_code": self.event_code,
        }
        if self.error_code is not None:
            payload["error_code"] = self.error_code
        payload.update(self.metrics)
        return payload


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    low = int(idx)
    high = min(low + 1, len(ordered) - 1)
    frac = idx - low
    return round(ordered[low] * (1.0 - frac) + ordered[high] * frac, 2)


class DiagnosticsBuffer:
    """Fixed-capacity numeric-only ring buffer for runtime telemetry."""

    def __init__(self, maxlen: int = 512) -> None:
        if maxlen < 1:
            raise ValueError("maxlen must be >= 1")
        self._records: deque[DiagnosticRecord] = deque(maxlen=maxlen)
        self._counters: dict[str, int] = {}

    def record(
        self,
        event_code: str,
        *,
        error_code: str | None = None,
        **numeric_metrics: float | int | None,
    ) -> DiagnosticRecord:
        """Append a numeric-only diagnostic record; rejects any disallowed key or string value."""
        valid_event = _validate_code(event_code, "event_code")
        valid_error = _validate_code(error_code, "error_code") if error_code is not None else None

        clean_metrics: dict[str, float] = {}
        for key, val in numeric_metrics.items():
            if val is None:
                continue
            if key not in ALLOWED_NUMERIC_FIELDS:
                raise ValueError(f"Disallowed diagnostic metric field: {key!r}")
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(
                    f"Diagnostic metric {key!r} must be numeric (int/float), got {type(val).__name__}"
                )
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"Diagnostic metric {key!r} must be finite (no NaN/Inf)")
            clean_metrics[key] = round(fval, 3)

        rec = DiagnosticRecord(
            ts_ms=int(time.time() * 1000),
            event_code=valid_event,
            error_code=valid_error,
            metrics=clean_metrics,
        )
        self._records.append(rec)
        self._counters[valid_event] = self._counters.get(valid_event, 0) + 1
        if valid_error is not None:
            err_key = f"ERR:{valid_error}"
            self._counters[err_key] = self._counters.get(err_key, 0) + 1
        return rec

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return up to `limit` most recent diagnostic records as plain dicts."""
        if limit <= 0:
            return []
        items = list(self._records)[-limit:]
        return [r.to_dict() for r in items]

    def summary(self) -> dict[str, Any]:
        """Compute numeric latency percentiles and latest resource telemetry."""
        def _extract(metric_name: str) -> list[float]:
            return [r.metrics[metric_name] for r in self._records if metric_name in r.metrics]

        ttft = _extract("ttft_ms")
        decode = _extract("decode_ms")
        abort = _extract("abort_ms")
        mttr = _extract("mttr_ms")
        wipe = _extract("wipe_ms")
        rss = _extract("rss_mb")
        private = _extract("private_mb")
        vram = _extract("vram_mb")

        return {
            "total_records": len(self._records),
            "counters": dict(self._counters),
            "ttft_ms": {"p50": _percentile(ttft, 50), "p95": _percentile(ttft, 95)},
            "decode_ms": {"p50": _percentile(decode, 50), "p95": _percentile(decode, 95)},
            "abort_ms": {"p50": _percentile(abort, 50), "p95": _percentile(abort, 95)},
            "mttr_ms": {"p50": _percentile(mttr, 50), "p95": _percentile(mttr, 95)},
            "wipe_ms": {"p50": _percentile(wipe, 50), "p95": _percentile(wipe, 95)},
            "latest_rss_mb": rss[-1] if rss else None,
            "latest_private_mb": private[-1] if private else None,
            "latest_vram_mb": vram[-1] if vram else None,
        }

    def clear(self) -> None:
        self._records.clear()
        self._counters.clear()
