"""Chronological Session Transcript & Branch Recorder (`.txt` export).

Records all live conversation artifacts into a clean, readable `.txt` file inside
`local-server/session_logs/session-YYYYMMDD-HHMMSS.txt`:
- Opponent finalized utterances (`[ĐỐI PHƯƠNG]`) + Vietnamese translations (`[DỊCH VI]`)
- Displayed branch suggestions (`[GỢI Ý]`: mode, latency, `[1..3]`, `[END]` tag)
- Branch locks (`[CHỌN NHÁNH]`: manual `1/2/3` or `voice.lock`)
- User finalized spoken turns (`[BẠN NÓI]`)

Supports instant `.txt` export via WebSocket (`session.export`) as well as automatic
append-flushing to `local-server/session_logs/` whenever a session has activity.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

from app.core.runtime_log import log_event

DEFAULT_LOGS_DIR = Path(__file__).resolve().parents[2] / "session_logs"


class SessionRecorder:
    """Append-only chronological `.txt` recorder for a single Fluencieer session."""

    def __init__(self, logs_dir: Path | None = None, *, auto_save: bool = True) -> None:
        self._logs_dir = logs_dir or DEFAULT_LOGS_DIR
        self._auto_save = auto_save
        self._lines: list[str] = []
        self._file_path: Path | None = None
        self._started_at: str = ""

    @property
    def file_path(self) -> Path | None:
        return self._file_path

    @property
    def line_count(self) -> int:
        return len(self._lines)

    def _now_hms(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _ensure_started(self) -> None:
        if self._lines:
            return
        now = datetime.now()
        self._started_at = now.strftime("%Y-%m-%d %H:%M:%S")
        header = [
            "========================================================================",
            f"  FLUENCIEER SESSION TRANSCRIPT — {self._started_at}",
            "========================================================================",
            "",
        ]
        self._lines.extend(header)
        if self._auto_save:
            try:
                self._logs_dir.mkdir(parents=True, exist_ok=True)
                stamp = now.strftime("%Y%m%d-%H%M%S")
                self._file_path = self._logs_dir / f"session-{stamp}.txt"
                self._file_path.write_text("\n".join(self._lines) + "\n", encoding="utf-8")
                log_event("SESSION/TXT", "recording session transcript", path=str(self._file_path))
            except Exception as exc:
                self._file_path = None
                log_event("SESSION/TXT", "failed to open session log file", err=type(exc).__name__)

    def _append_lines(self, new_lines: list[str]) -> None:
        self._ensure_started()
        self._lines.extend(new_lines)
        if self._auto_save and self._file_path is not None:
            try:
                with self._file_path.open("a", encoding="utf-8") as fh:
                    fh.write("\n".join(new_lines) + "\n")
            except Exception:
                pass

    def record_opponent(self, text_en: str) -> None:
        cleaned = text_en.strip()
        if not cleaned:
            return
        self._append_lines([f"[{self._now_hms()}] [ĐỐI PHƯƠNG] {cleaned}"])

    def record_translation(self, text_vi: str, latency_ms: float = 0.0) -> None:
        cleaned = text_vi.strip()
        if not cleaned:
            return
        ms_tag = f" ({latency_ms:.0f}ms)" if latency_ms > 0 else ""
        self._append_lines([f"[{self._now_hms()}] [DỊCH VI]{ms_tag}    {cleaned}"])

    def record_branches(
        self,
        *,
        mode: str,
        total_ms: float,
        branches: Iterable[tuple[int, str, bool] | tuple[int, str, bool, str]],
        proactive: bool = False,
        chained: bool = False,
        spoken_prefix: str = "",
    ) -> None:
        items = list(branches)
        if not items:
            return
        kind = "proactive" if proactive else ("chained" if chained else "pause")
        prefix_note = f' | prefix="{spoken_prefix.strip()}"' if spoken_prefix.strip() else ""
        block = [
            f"[{self._now_hms()}] [GỢI Ý] ({kind}, {mode}, {total_ms:.0f}ms){prefix_note}"
        ]
        for item in items:
            bid, en_text, is_ending = item[0], item[1], item[2]
            intent_label = item[3] if len(item) >= 4 else ""
            tag_prefix = f"[{intent_label}] " if intent_label else ""
            end_tag = " [KẾT CÂU]" if is_ending else ""
            block.append(f"    [{bid}] {tag_prefix}{en_text}{end_tag}")
        self._append_lines(block)

    def record_lock(self, *, branch_id: int, text: str, source: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._append_lines(
            [f"[{self._now_hms()}] [CHỌN NHÁNH #{branch_id} - {source}] {cleaned}"]
        )

    def record_user_turn(self, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self._append_lines([f"[{self._now_hms()}] [BẠN NÓI]    {cleaned}", ""])

    def export_text(self) -> str:
        if not self._lines:
            return (
                "========================================================================\n"
                f"  FLUENCIEER SESSION TRANSCRIPT — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                "========================================================================\n"
                "(Chưa có nội dung hội thoại trong phiên này)\n"
            )
        return "\n".join(self._lines) + "\n"

    def reset(self) -> None:
        """Start a fresh recording buffer/file on session reset or teardown."""
        self._lines.clear()
        self._file_path = None
        self._started_at = ""
