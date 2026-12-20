"""Fluencieer Local Server async runtime coordinator and CLI entrypoint."""

from __future__ import annotations

import asyncio
import os
import re
import sys
import time
from typing import Any

from websockets.asyncio.server import ServerConnection

from app.alignment import TranscriptAligner
from app.auth import AuthManager
from app.branch_engine import BranchEngine
from app.cli import cli_main
from app.config import ServerConfig
from app.context_manager import ContextManager
from app.diagnostics import DiagnosticsBuffer
from app.gemini_stt import SttTranscriptEvent, resolve_gemini_api_key
from app.github_context import GitHubContextFetcher, merge_github_notes
from app.gloss_trie import GlossTrie
from app.opponent_stt import (
    GeminiOpponentStt,
    LocalOpponentStt,
    OPPONENT_PCM_CHANNEL_BYTE,
    OpponentTranscriptEvent,
)
from app.runtime_log import log_event
from app.session_recorder import SessionRecorder
from app.sidecar import LlamaSidecarManager
from app.translator_gemini import GeminiFlashTranslator, TranslationResult
from app.user_stt import UserSttProxy, create_user_stt
from app.vocab_extractor import extract_context_from_notes
from app.wasapi_loopback import WasapiLoopbackCapture
from app.ws_server import ClientEnvelope, LocalWebSocketServer


_PROACTIVE_QUESTION_RE = re.compile(
    r"\?|\b(?:what|how|why|when|where|who|which|can you|could you|would you|do you|did you|are you|is it|tell me|explain|describe|introduce|walk me through|want to ask|curious|wonder)\b",
    re.IGNORECASE,
)


_ENDING_PUNCT_RE = re.compile(r"[.!?][\"'\)\]]*$")


def _is_ending_branch_text(text: str) -> bool:
    """Return True if a branch text ends with terminal sentence punctuation (., !, ?)."""
    return bool(_ENDING_PUNCT_RE.search(text.strip()))


def _should_proactively_suggest(opponent_text: str) -> bool:
    """Return True when opponent utterance is a question/prompt worth immediate starter branches."""
    words = re.findall(r"[A-Za-z0-9']+", opponent_text)
    if len(words) < 5:
        return False
    return bool(_PROACTIVE_QUESTION_RE.search(opponent_text)) or len(words) >= 10


class FluencieerLocalServer:
    """Coordinates Sidecar, Loopback WS Server, ContextManager, GlossTrie, and BranchEngine."""

    def __init__(self, config: ServerConfig | None = None) -> None:
        self.config = config or ServerConfig.from_env()
        self.diagnostics = DiagnosticsBuffer()
        self.auth = AuthManager(
            self.config.allowed_origins,
            pairing_ttl_seconds=self.config.pairing_ttl_seconds,
            max_attempts=self.config.pairing_max_attempts,
        )
        self.sidecar = LlamaSidecarManager(
            self.config,
            self.diagnostics,
            on_state_change=self._on_sidecar_state_change,
        )
        self.context = ContextManager()
        self.gloss_trie = (
            GlossTrie.from_json_file(self.config.gloss_dict_path)
            if self.config.gloss_dict_path.is_file()
            else GlossTrie()
        )
        self.branch_engine = BranchEngine(
            client_provider=lambda: self.sidecar.client,
            gloss_trie=self.gloss_trie,
            diagnostics=self.diagnostics,
            num_slots=self.config.llama_parallel_slots,
        )
        self.aligner = TranscriptAligner()
        self.stt: UserSttProxy = create_user_stt(
            self.diagnostics,
            on_transcript=self._on_stt_transcript,
            on_degraded_change=self._on_stt_degraded,
        )
        opp_mode = os.environ.get("FLUENCIEER_OPPONENT_STT", "gemini").strip().lower()
        if opp_mode == "whisper" or not resolve_gemini_api_key():
            self.opponent_stt: LocalOpponentStt | GeminiOpponentStt = LocalOpponentStt(
                self.diagnostics,
                on_transcript=self._on_opponent_transcript,
            )
        else:
            self.opponent_stt = GeminiOpponentStt(
                self.diagnostics,
                on_transcript=self._on_opponent_transcript,
            )
        self._user_mic_last_ts: float = 0.0
        self._user_stt_last_ts: float = 0.0
        self._loopback_duck_sec: float = 1.25  # Suppress loopback while user speaks + 1.25s Meet echo tail
        self.loopback = WasapiLoopbackCapture(on_pcm=self._on_loopback_pcm)
        self.translator = GeminiFlashTranslator(
            self.diagnostics,
            on_translation=self._on_opponent_translation,
        )
        self.github_fetcher = GitHubContextFetcher(self.diagnostics)
        self.recorder = SessionRecorder()
        self._stt_started_for_session = False
        self._in_live_session = False
        self._kv_dirty = False
        self._stt_start_task: asyncio.Task[bool] | None = None
        self.ws_server = LocalWebSocketServer(
            self.config,
            self.auth,
            self.diagnostics,
            on_json_message=self._handle_ws_json,
            on_binary_message=self._handle_ws_binary,
            on_disconnect=self._on_client_disconnect,
        )
        self._stop_event = asyncio.Event()
        self._pause_task: asyncio.Task[None] | None = None
        self._pause_gen_seq: int = 0
        self._turn_completed_by_lock: bool = False
        self._ending_lock_display_script: str = ""
        self._offered_ending_ids: set[int] = set()
        self._audio_frames_window = 0
        self._audio_bytes_window = 0
        self._audio_log_ts = time.monotonic()

    async def _cancel_pause_task(self) -> float:
        """Cancel any background WS pause-trigger task + active branch engine work."""
        self._pause_gen_seq += 1
        task = self._pause_task
        self._pause_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        return await self.branch_engine.cancel_active()

    async def _cancel_stt_start_task(self) -> None:
        task = self._stt_start_task
        self._stt_start_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    def _launch_stt_start_background(self) -> None:
        """Start Gemini Live STT in background so WS recv loop never blocks on network/TLS."""
        if self._stt_start_task is not None and not self._stt_start_task.done():
            return
        self._stt_started_for_session = True
        self._stt_start_task = asyncio.create_task(
            self.stt.start(self.context.vocab_terms), name="gemini-stt-start"
        )

    async def _teardown_session(self) -> float:
        """FR-15 zero-retention teardown (< 1s): cancel inference, stop STT, zero-fill RAM, wipe KV slots."""
        t0 = time.perf_counter()
        await self._cancel_pause_task()
        await self._cancel_stt_start_task()
        await self.stt.stop()
        await self.loopback.stop()
        self.translator.wipe()
        self.recorder.reset()
        if isinstance(self.opponent_stt, GeminiOpponentStt):
            await self.opponent_stt.stop()
        else:
            self.opponent_stt.wipe()
        self._user_mic_last_ts = 0.0
        self._user_stt_last_ts = 0.0
        self._stt_started_for_session = False
        self._in_live_session = False
        self._turn_completed_by_lock = False
        self._ending_lock_display_script = ""
        self._offered_ending_ids.clear()
        self.aligner.reset_turn()
        self.branch_engine.reset_state()
        self.context.wipe()
        self.gloss_trie.clear_overlay()
        if self._kv_dirty:
            self._kv_dirty = False
            await self.sidecar.wipe_all_slots()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    async def _on_stt_transcript(self, ev: SttTranscriptEvent) -> None:
        if ev.text.strip():
            self._user_stt_last_ts = time.monotonic()
        upd = self.aligner.process_stt_snapshot(ev.text, is_final=ev.is_final)
        self.context.set_active_user_utterance(upd.display_script)
        self._schedule_prefill_if_sidecar_ready(upd.display_script)

        # On Voice-Lock, send voice.lock + chain next branches ONLY if locked branch is not a [KẾT CÂU] ending
        if upd.voice_locked_branch_id is not None and upd.voice_locked_text is not None:
            await self._cancel_pause_task()
            is_ending_lock = (
                upd.voice_locked_branch_id in self._offered_ending_ids
                or _is_ending_branch_text(upd.voice_locked_text)
            )
            self._turn_completed_by_lock = is_ending_lock
            self._ending_lock_display_script = upd.display_script.strip() if is_ending_lock else ""
            self._offered_ending_ids.clear()
            next_req_id = None if is_ending_lock else self._launch_chained_branch_gen(upd.display_script)
            self.recorder.record_lock(
                branch_id=upd.voice_locked_branch_id,
                text=upd.voice_locked_text,
                source="voice-lock",
            )
            log_event(
                "STREAM/STT",
                "voice.lock matched -> turn complete" if is_ending_lock else "voice.lock matched -> chaining next branches",
                epoch=upd.turn_epoch,
                branch_id=upd.voice_locked_branch_id,
                next_req=next_req_id,
            )
            await self.ws_server.send_json(
                {
                    "type": "voice.lock",
                    "payload": {
                        "turn_epoch": upd.turn_epoch,
                        "branch_id": upd.voice_locked_branch_id,
                        "text": upd.voice_locked_text,
                        "prefix": upd.committed_prefix if upd.committed_prefix is not None else "",
                        "display_script": upd.display_script,
                        "next_request_id": next_req_id,
                        "turn_complete": is_ending_lock,
                    },
                }
            )
            return

        # If the user previously locked a [KẾT CÂU] ending branch, stay quiet while they finish
        # reading it (echo_consumed=True) or pause, but immediately reopen the turn as soon as they
        # continue speaking new words past that sentence — even if STT puts '.' at the end!
        turn_reopened = False
        clean_display = upd.display_script.strip()
        if (
            self._turn_completed_by_lock
            and not upd.echo_consumed
            and clean_display
            and clean_display != self._ending_lock_display_script
        ):
            self._turn_completed_by_lock = False
            self._ending_lock_display_script = ""
            turn_reopened = True
            log_event(
                "STREAM/STT",
                "turn reopened (user continued speaking past ending branch)",
                epoch=upd.turn_epoch,
                chars=len(clean_display),
            )

        if ev.is_first_interim:
            last_opp = self.context.latest_opponent_turn()
            log_event(
                "STREAM/CC",
                "user turn started (latest opponent context)",
                epoch=upd.turn_epoch,
                last_opponent=last_opp or "(none)",
            )
        log_event(
            "STREAM/STT",
            "stt.delta",
            epoch=upd.turn_epoch,
            final=ev.is_final,
            first_interim=ev.is_first_interim,
            echo_consumed=upd.echo_consumed,
            turn_reopened=turn_reopened,
            chars=len(upd.display_script),
        )
        await self.ws_server.send_json(
            {
                "type": "stt.delta",
                "payload": {
                    "turn_epoch": upd.turn_epoch,
                    "text": upd.display_script,
                    "live_text": ev.text,
                    "is_final": ev.is_final,
                    "is_first_interim": ev.is_first_interim,
                    "echo_consumed": upd.echo_consumed,
                    "turn_reopened": turn_reopened,
                },
            }
        )

        if upd.on_script_recovered:
            log_event("STREAM/STT", "on.script recovered (reversible un-dim)", epoch=upd.turn_epoch)
            await self.ws_server.send_json(
                {
                    "type": "on.script",
                    "payload": {
                        "turn_epoch": upd.turn_epoch,
                        "text": upd.display_script,
                    },
                }
            )
        elif upd.off_script:
            await self._cancel_pause_task()
            self._turn_completed_by_lock = False
            self._ending_lock_display_script = ""
            log_event(
                "STREAM/STT",
                "off.script detected",
                epoch=upd.turn_epoch,
                word=upd.off_script_word or "",
            )
            await self.ws_server.send_json(
                {
                    "type": "off.script",
                    "payload": {
                        "turn_epoch": upd.turn_epoch,
                        "word": upd.off_script_word or "",
                        "text": upd.display_script,
                    },
                }
            )

    async def _on_stt_degraded(self, degraded: bool, reason_code: str) -> None:
        await self.ws_server.send_json(
            {
                "type": "stt.degraded",
                "payload": {
                    "degraded": degraded,
                    "code": reason_code,
                },
            }
        )

    async def _on_opponent_translation(self, res: TranslationResult) -> None:
        self.recorder.record_translation(res.text_vi, res.latency_ms)
        await self.ws_server.send_json(
            {
                "type": "opponent.translation",
                "payload": {
                    "text_vi": res.text_vi,
                    "latency_ms": res.latency_ms,
                },
            }
        )

    async def _on_opponent_transcript(self, ev: OpponentTranscriptEvent) -> None:
        """Handle opponent transcript from WASAPI Loopback (Gemini Live streaming or local Whisper)."""
        context_hints: list[dict[str, str]] = []
        if ev.is_final:
            context_hints = self.context.retrieve_context_hints(ev.text, max_hints=2)
            self._turn_completed_by_lock = False
            self._ending_lock_display_script = ""
            self._offered_ending_ids.clear()
            self.context.add_opponent_turn(ev.text)
            self.recorder.record_opponent(ev.text)
            if context_hints:
                log_event(
                    "STREAM/CC",
                    "context hints matched opponent turn",
                    hints=[h["label"] for h in context_hints],
                )
            self.translator.schedule_translate(ev.text)
            # Check real user STT activity (not ambient mic hiss) so proactive starters reliably fire!
            user_idle = (time.monotonic() - self._user_stt_last_ts) >= 1.5
            if user_idle and _should_proactively_suggest(ev.text) and self.sidecar.pid is not None:
                self._launch_proactive_starters(ev.text)
            else:
                self._schedule_prefill_if_sidecar_ready("")
        await self.ws_server.send_json(
            {
                "type": "opponent.caption",
                "payload": {
                    "speaker": "Đối phương",
                    "text": ev.text,
                    "is_final": ev.is_final,
                    "latency_ms": ev.latency_ms,
                    "context_hints": context_hints,
                },
            }
        )

    async def _on_loopback_pcm(self, pcm_bytes: bytes) -> None:
        """Gate WASAPI loopback while local user is speaking (+1.25s WebRTC echo tail)."""
        if (time.monotonic() - self._user_mic_last_ts) < self._loopback_duck_sec:
            return
        await self.opponent_stt.push_pcm(pcm_bytes)

    async def _handle_ws_binary(self, pcm_bytes: bytes, _ws: ServerConnection) -> None:
        # Channel 0x02: Google Meet tab audio -> local CPU Whisper opponent STT (0 bytes leave 127.0.0.1)
        if (
            len(pcm_bytes) > 1
            and pcm_bytes[0] == OPPONENT_PCM_CHANNEL_BYTE
            and (len(pcm_bytes) - 1) % 2 == 0
        ):
            await self._on_loopback_pcm(pcm_bytes[1:])
            return

        # User mic PCM arrived -> duck loopback & cancel any in-flight opponent translation
        now_mono = time.monotonic()
        if (now_mono - self._user_mic_last_ts) >= self._loopback_duck_sec:
            self.opponent_stt.suppress_current_utterance()
            self.translator.cancel_active()
        self._user_mic_last_ts = now_mono

        if not self._stt_started_for_session:
            self._launch_stt_start_background()
        await self.stt.send_pcm_chunk(pcm_bytes)

        # Throttled 1s streaming telemetry log so live PCM16 ingress is visible without flooding stdout
        self._audio_frames_window += 1
        self._audio_bytes_window += len(pcm_bytes)
        now = time.monotonic()
        elapsed = now - self._audio_log_ts
        if elapsed >= 1.0:
            kb_s = (self._audio_bytes_window / 1024.0) / elapsed
            log_event(
                "STREAM/AUDIO",
                "PCM16 ingress",
                frames=self._audio_frames_window,
                kb_per_s=kb_s,
                stt_connected=self.stt.is_connected,
                stt_degraded=self.stt.is_degraded,
            )
            self._audio_frames_window = 0
            self._audio_bytes_window = 0
            self._audio_log_ts = now

    async def _on_sidecar_state_change(self, state: str) -> None:
        """Reset prefill hash on sidecar recovery and notify Extension for Degraded Mode (§5.5)."""
        if state == "recovered":
            self.branch_engine.reset_state()
        await self.ws_server.send_json(
            {
                "type": "sidecar.status",
                "payload": {"state": state},
            }
        )

    async def _on_client_disconnect(self) -> None:
        """FR-15 teardown hook triggered immediately on WS disconnect."""
        await self._teardown_session()

    def _schedule_prefill_if_sidecar_ready(self, spoken_prefix: str | None = None) -> None:
        if self.sidecar.pid is None:
            return
        self._kv_dirty = True
        prompt = self.context.build_completion_prompt(spoken_prefix)
        self.branch_engine.schedule_background_prefill(prompt)

    async def _ingest_meeting_context(
        self,
        *,
        notes: str = "",
        summary: str = "",
        vocab: Any = None,
        overlay: Any = None,
        has_summary_field: bool = False,
    ) -> dict[str, Any]:
        """Shared ingestion pipeline for `context.set` and `github.fetch`."""
        chunks_indexed = self.context.ingest_document(notes) if notes else 0

        if notes and (not summary or vocab is None):
            extracted = extract_context_from_notes(notes)
            if not summary:
                # Layer 1: Try 1-shot local Qwen2.5 1.5B factual summary when sidecar is warm;
                # falls back cleanly to TF-IDF extractive summary if sidecar is offline or notes are short.
                llm_summary = (
                    await self.branch_engine.summarize_notes_local(notes)
                    if self.sidecar.pid is not None
                    else None
                )
                summary = llm_summary or extracted.summary
            if vocab is None:
                vocab = extracted.vocab

        if has_summary_field or notes:
            summary_tokens = self.context.set_summary(summary)
        else:
            summary_tokens = 0
        raw_vocab = [str(v).strip() for v in vocab if str(v).strip()] if isinstance(vocab, list) else None
        kept_vocab = self.context.set_vocab(raw_vocab) if raw_vocab is not None else self.context.vocab_terms
        if isinstance(overlay, dict):
            self.gloss_trie.update_overlay({str(k): str(v) for k, v in overlay.items()})

        # FR-4/FR-5 two-tier vocab: Pinned Prefix keeps <= 80 terms, Gemini Live gets up to 1,000
        self.stt.update_vocabulary(raw_vocab[:1000] if raw_vocab is not None else kept_vocab)
        self.opponent_stt.update_vocabulary(kept_vocab)
        self.translator.update_context(summary, kept_vocab)
        self._schedule_prefill_if_sidecar_ready("")
        return {
            "summary_tokens": summary_tokens,
            "vocab_count": len(kept_vocab),
            "vocab": kept_vocab,
            "chunks_indexed": chunks_indexed,
            "context_version": self.context.version,
        }

    async def _handle_ws_json(self, envelope: ClientEnvelope, _ws: ServerConnection) -> None:
        handlers = {
            "context.set": self._ws_context_set,
            "github.fetch": self._ws_github_fetch,
            "vocab.update": self._ws_vocab_update,
            "turn.opponent": self._ws_turn_opponent,
            "turn.user_delta": self._ws_turn_user_delta,
            "turn.end": self._ws_turn_end,
            "stt.prewarm": self._ws_stt_prewarm,
            "loopback.start": self._ws_loopback_start,
            "loopback.stop": self._ws_loopback_stop,
            "translation.toggle": self._ws_translation_toggle,
            "stt.retry": self._ws_stt_retry,
            "pause.trigger": self._ws_pause_trigger,
            "branch.lock": self._ws_branch_lock,
            "session.export": self._ws_session_export,
            "session.reset": self._ws_session_reset,
            "session.end": self._ws_session_end,
        }
        handler = handlers.get(envelope.type)
        if handler is not None:
            await handler(envelope)

    async def _ws_context_set(self, envelope: ClientEnvelope) -> None:
        payload = envelope.payload
        ack_payload = await self._ingest_meeting_context(
            notes=str(payload.get("notes") or ""),
            summary=str(payload.get("summary") or ""),
            vocab=payload.get("vocab"),
            overlay=payload.get("gloss_overlay"),
            has_summary_field="summary" in payload,
        )
        await self.ws_server.send_json(
            {"type": "context.ack", "seq": envelope.seq, "payload": ack_payload}
        )

    async def _ws_github_fetch(self, envelope: ClientEnvelope) -> None:
        payload = envelope.payload
        url = str(payload.get("url") or "").strip()
        existing_notes = str(payload.get("existing_notes") or "").strip()
        # FR-4 Egress Allowlist: GitHub REST fetch is strictly Pre-Meeting / Setup only
        if self._in_live_session:
            await self.ws_server.send_json(
                {
                    "type": "github.fetched",
                    "seq": envelope.seq,
                    "payload": {
                        "ok": False,
                        "error_code": "GITHUB_BLOCKED_IN_LIVE",
                        "message_vi": (
                            "Chỉ cho phép tải GitHub Issue/PR trước cuộc họp (chế độ Chuẩn bị). "
                            "Bạn có thể dán nội dung thủ công vào ô ghi chú."
                        ),
                        "fallback_paste": True,
                        "latency_ms": 0.0,
                    },
                }
            )
            return

        res = await self.github_fetcher.fetch(url)
        if not res.ok:
            await self.ws_server.send_json(
                {
                    "type": "github.fetched",
                    "seq": envelope.seq,
                    "payload": {
                        "ok": False,
                        "error_code": res.error_code,
                        "message_vi": res.message_vi,
                        "fallback_paste": res.fallback_paste,
                        "latency_ms": res.latency_ms,
                    },
                }
            )
            return

        combined_notes = merge_github_notes(existing_notes, res.notes, res.repo)
        ingested = await self._ingest_meeting_context(notes=combined_notes)
        await self.ws_server.send_json(
            {
                "type": "github.fetched",
                "seq": envelope.seq,
                "payload": {
                    "ok": True,
                    "repo": res.repo,
                    "kind": res.kind,
                    "number": res.number,
                    "title": res.title,
                    "comment_count": res.comment_count,
                    "issue_count": res.issue_count,
                    "notes": combined_notes,
                    **ingested,
                    "latency_ms": res.latency_ms,
                },
            }
        )

    async def _ws_vocab_update(self, envelope: ClientEnvelope) -> None:
        payload = envelope.payload
        vocab = payload.get("vocab")
        overlay = payload.get("gloss_overlay")
        raw_vocab = [str(v).strip() for v in vocab if str(v).strip()] if isinstance(vocab, list) else None
        kept_vocab = self.context.set_vocab(raw_vocab) if raw_vocab is not None else self.context.vocab_terms
        if isinstance(overlay, dict):
            self.gloss_trie.update_overlay({str(k): str(v) for k, v in overlay.items()})
        self.stt.update_vocabulary(raw_vocab[:1000] if raw_vocab is not None else kept_vocab)
        self.opponent_stt.update_vocabulary(kept_vocab)
        self.translator.update_vocabulary(kept_vocab)
        self._schedule_prefill_if_sidecar_ready()
        await self.ws_server.send_json(
            {
                "type": "vocab.ack",
                "seq": envelope.seq,
                "payload": {
                    "vocab_count": len(kept_vocab),
                    "vocab": kept_vocab,
                    "context_version": self.context.version,
                },
            }
        )

    async def _ws_turn_opponent(self, envelope: ClientEnvelope) -> None:
        await self._cancel_pause_task()
        await self.stt.flush_turn_end()
        self._turn_completed_by_lock = False
        self._ending_lock_display_script = ""
        self._offered_ending_ids.clear()
        self.aligner.reset_turn()
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self.context.set_active_user_utterance("")
        text = str(envelope.payload.get("text") or "").strip()
        self.context.add_opponent_turn(text)
        log_event(
            "STREAM/CC",
            "opponent caption committed",
            window_tokens=self.context.window_tokens,
            text=text,
        )
        self._schedule_prefill_if_sidecar_ready("")

    async def _ws_turn_user_delta(self, envelope: ClientEnvelope) -> None:
        # Barge-in: cancel any in-flight pause-trigger generation immediately
        await self._cancel_pause_task()
        spoken = str(envelope.payload.get("spoken_prefix") or "")
        self.context.set_active_user_utterance(spoken)
        self._schedule_prefill_if_sidecar_ready(spoken)

    async def _ws_turn_end(self, envelope: ClientEnvelope) -> None:
        await self._cancel_pause_task()
        await self.stt.flush_turn_end()
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self._turn_completed_by_lock = False
        self._ending_lock_display_script = ""
        self._offered_ending_ids.clear()
        self.aligner.reset_turn()
        final_text = envelope.payload.get("final_text")
        if final_text and str(final_text).strip():
            self.recorder.record_user_turn(str(final_text))
        evicted = self.context.commit_user_turn(
            str(final_text) if final_text is not None else None
        )
        self._schedule_prefill_if_sidecar_ready("")
        await self.ws_server.send_json(
            {
                "type": "turn.ack",
                "seq": envelope.seq,
                "payload": {
                    "evicted_turns": evicted,
                    "window_tokens": self.context.window_tokens,
                },
            }
        )

    async def _ws_stt_prewarm(self, envelope: ClientEnvelope) -> None:
        self._in_live_session = True
        if not self._stt_started_for_session:
            self._launch_stt_start_background()
        self.opponent_stt.ensure_loaded_background()
        start_loopback = envelope.payload.get("start_loopback", True) is not False
        if start_loopback and not self.loopback.is_running:
            await self.loopback.start()

    async def _ws_loopback_start(self, _envelope: ClientEnvelope) -> None:
        self.opponent_stt.ensure_loaded_background()
        if not self.loopback.is_running:
            await self.loopback.start()

    async def _ws_loopback_stop(self, _envelope: ClientEnvelope) -> None:
        self._in_live_session = False
        await self.loopback.stop()
        self.opponent_stt.suppress_current_utterance()

    async def _ws_translation_toggle(self, envelope: ClientEnvelope) -> None:
        enabled = envelope.payload.get("enabled", True) is not False
        self.translator.set_enabled(enabled)

    async def _ws_stt_retry(self, _envelope: ClientEnvelope) -> None:
        await self._cancel_stt_start_task()
        await self.stt.stop()
        self._launch_stt_start_background()

    async def _ws_pause_trigger(self, envelope: ClientEnvelope) -> None:
        # Non-blocking dispatch so branch.lock / barge-in / session.end can preempt immediately
        await self._cancel_pause_task()
        payload = envelope.payload
        request_id = str(payload.get("request_id") or f"req-{envelope.seq or 0}")
        if self._turn_completed_by_lock:
            log_event(
                "INFER/BRANCH",
                "pause.trigger skipped (ending branch already locked)",
                req=request_id,
            )
            await self.ws_server.send_json(
                {
                    "type": "branch.result",
                    "seq": envelope.seq,
                    "payload": {
                        "request_id": request_id,
                        "mode": "TURN-COMPLETE",
                        "branches": [],
                        "topk_ms": 0.0,
                        "decode_ms": 0.0,
                        "total_ms": 0.0,
                        "max_overlap": 0.0,
                        "cancelled": False,
                        "turn_complete": True,
                        "chained": False,
                        "proactive": False,
                    },
                }
            )
            return
        spoken = str(payload.get("spoken_prefix") or "")
        last_opp = self.context.latest_opponent_turn()
        log_event(
            "INFER/BRANCH",
            "pause.trigger received",
            req=request_id,
            prefix_chars=len(spoken),
            last_opponent=last_opp or "(none)",
        )
        self.context.set_active_user_utterance(spoken)
        self._kv_dirty = True
        prompt = self.context.build_completion_prompt(spoken)
        gen_seq = self._pause_gen_seq
        self._pause_task = asyncio.create_task(
            self._run_pause_task(
                gen_seq=gen_seq,
                seq=envelope.seq,
                request_id=request_id,
                prompt=prompt,
                spoken=spoken,
            ),
            name=f"ws-pause-{request_id}",
        )

    async def _ws_branch_lock(self, envelope: ClientEnvelope) -> None:
        payload = envelope.payload
        abort_ms = await self._cancel_pause_task()
        locked_text = str(payload.get("text") or "").strip()
        spoken = str(payload.get("spoken_prefix") or "").strip()
        branch_id_raw = payload.get("branch_id")
        if isinstance(branch_id_raw, int) and locked_text:
            self.aligner.lock_branch_manual(branch_id_raw, locked_text, spoken)
            self.recorder.record_lock(
                branch_id=branch_id_raw,
                text=locked_text,
                source="key/click",
            )
        combined = f"{spoken} {locked_text}".strip() if spoken else locked_text
        is_ending_lock = (
            bool(payload.get("is_ending"))
            or (isinstance(branch_id_raw, int) and branch_id_raw in self._offered_ending_ids)
            or _is_ending_branch_text(locked_text)
        )
        self._turn_completed_by_lock = is_ending_lock
        self._ending_lock_display_script = combined if is_ending_lock else ""
        self._offered_ending_ids.clear()
        next_req_id: str | None = None
        if combined:
            self.context.set_active_user_utterance(combined)
            if not is_ending_lock:
                next_req_id = self._launch_chained_branch_gen(combined)
        log_event(
            "INFER/BRANCH",
            "branch.lock -> turn complete" if is_ending_lock else "branch.lock -> chaining next branches",
            branch_id=branch_id_raw,
            epoch=self.aligner.turn_epoch,
            abort_ms=abort_ms,
            next_req=next_req_id,
        )
        await self.ws_server.send_json(
            {
                "type": "branch.locked",
                "seq": envelope.seq,
                "payload": {
                    "branch_id": branch_id_raw,
                    "turn_epoch": self.aligner.turn_epoch,
                    "abort_ms": abort_ms,
                    "next_request_id": next_req_id,
                    "turn_complete": is_ending_lock,
                },
            }
        )

    async def _ws_session_export(self, envelope: ClientEnvelope) -> None:
        content = self.recorder.export_text()
        fname = (
            self.recorder.file_path.name
            if self.recorder.file_path is not None
            else f"fluencieer-session-{int(time.time())}.txt"
        )
        await self.ws_server.send_json(
            {
                "type": "session.exported",
                "seq": envelope.seq,
                "payload": {
                    "filename": fname,
                    "content": content,
                    "saved_path": str(self.recorder.file_path or ""),
                },
            }
        )

    async def _ws_session_reset(self, _envelope: ClientEnvelope) -> None:
        self._in_live_session = False
        await self._cancel_pause_task()
        await self.stt.flush_turn_end()
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self.opponent_stt.suppress_current_utterance()
        self.translator.cancel_active()
        self.recorder.reset()
        self._turn_completed_by_lock = False
        self._ending_lock_display_script = ""
        self._offered_ending_ids.clear()
        self.aligner.reset_turn()
        self.context.clear_dialogue()
        self._schedule_prefill_if_sidecar_ready("")
        log_event("SESSION", "dialogue reset (notes & vocab preserved)")

    async def _ws_session_end(self, envelope: ClientEnvelope) -> None:
        wipe_ms = await self._teardown_session()
        await self.ws_server.send_json(
            {"type": "session.wiped", "seq": envelope.seq, "payload": {"wipe_ms": wipe_ms}}
        )

    async def start(self, *, enable_sidecar: bool = True) -> str:
        """Start sidecar (optional) and loopback WS server; return fresh 6-char pairing code."""
        if enable_sidecar:
            await self.sidecar.start(start_watchdog=True)
        try:
            await self.ws_server.start()
        except Exception:
            if enable_sidecar:
                await self.sidecar.stop()
            raise
        return self.auth.generate_pairing_code()

    def _launch_proactive_starters(self, opponent_text: str) -> str | None:
        """Proactively generate 1-3 opening answer branches right after opponent asks a question."""
        if self.sidecar.pid is None:
            return None
        self._kv_dirty = True
        self._pause_gen_seq += 1
        gen_seq = self._pause_gen_seq
        request_id = f"proactive-{int(time.time() * 1000)}-{gen_seq}"
        prompt = self.context.build_completion_prompt("")
        log_event(
            "INFER/BRANCH",
            "proactive starter triggered after opponent question",
            req=request_id,
            opponent=opponent_text[:90],
        )
        self._pause_task = asyncio.create_task(
            self._run_pause_task(
                gen_seq=gen_seq,
                seq=None,
                request_id=request_id,
                prompt=prompt,
                spoken="",
                chained=False,
                proactive=True,
            ),
            name=f"ws-proactive-{request_id}",
        )
        return request_id

    def _launch_chained_branch_gen(self, combined_script: str) -> str | None:
        """Immediately launch follow-up branch generation after a branch is locked (key or voice)."""
        if self.sidecar.pid is None or not combined_script.strip():
            return None
        self._kv_dirty = True
        self._pause_gen_seq += 1
        gen_seq = self._pause_gen_seq
        request_id = f"chain-{int(time.time() * 1000)}-{gen_seq}"
        prompt = self.context.build_completion_prompt(combined_script)
        self._pause_task = asyncio.create_task(
            self._run_pause_task(
                gen_seq=gen_seq,
                seq=None,
                request_id=request_id,
                prompt=prompt,
                spoken=combined_script,
                chained=True,
            ),
            name=f"ws-chain-{request_id}",
        )
        return request_id

    async def _run_pause_task(
        self,
        *,
        gen_seq: int,
        seq: int | None,
        request_id: str,
        prompt: str,
        spoken: str,
        chained: bool = False,
        proactive: bool = False,
    ) -> None:
        t_start = time.perf_counter()
        first_partial_logged = False

        async def _relay_partial(req_id: str, branch_id: int, text: str) -> None:
            nonlocal first_partial_logged
            if gen_seq != self._pause_gen_seq:
                return
            if not first_partial_logged:
                first_partial_logged = True
                log_event(
                    "INFER/BRANCH",
                    "first SSE partial",
                    req=req_id,
                    branch_id=branch_id,
                    first_partial_ms=(time.perf_counter() - t_start) * 1000.0,
                )
            await self.ws_server.send_json(
                {
                    "type": "branch.partial",
                    "payload": {
                        "request_id": req_id,
                        "branch_id": branch_id,
                        "en": text,
                    },
                }
            )

        try:
            result = await self.branch_engine.generate_branches(
                request_id=request_id,
                prompt=prompt,
                spoken_prefix=spoken,
                chained=chained,
                on_partial=_relay_partial,
            )
            if not result.cancelled and gen_seq == self._pause_gen_seq:
                self._offered_ending_ids = {b.id for b in result.branches if b.is_ending}
                self.aligner.set_offered_branches(
                    [(b.id, b.en) for b in result.branches],
                    spoken,
                    preserve_lock=chained,
                )
                if result.branches:
                    self.recorder.record_branches(
                        mode=result.mode,
                        total_ms=result.total_ms,
                        branches=[(b.id, b.en, b.is_ending) for b in result.branches],
                        proactive=proactive,
                        chained=chained,
                        spoken_prefix=spoken,
                    )
                payload_dict = result.to_dict()
                payload_dict["chained"] = chained
                payload_dict["proactive"] = proactive
                await self.ws_server.send_json(
                    {
                        "type": "branch.result",
                        "seq": seq,
                        "payload": payload_dict,
                    }
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            self.diagnostics.record("BRANCH_GEN_FAILED", error_code="ENGINE_RUNTIME_ERROR")
            if gen_seq == self._pause_gen_seq:
                await self.ws_server.send_json(
                    {
                        "type": "branch.error",
                        "seq": seq,
                        "payload": {
                            "request_id": request_id,
                            "code": "ENGINE_RUNTIME_ERROR",
                        },
                    }
                )

    async def stop(self) -> None:
        await self._cancel_pause_task()
        await self._cancel_stt_start_task()
        await self.stt.stop()
        await self.loopback.stop()
        await self.translator.close()
        await self.opponent_stt.stop()
        self.branch_engine.reset_state()
        self.context.wipe()
        await self.ws_server.stop()
        await self.sidecar.stop()

    async def run_forever(self, *, enable_sidecar: bool = True) -> None:
        await self.start(enable_sidecar=enable_sidecar)
        print(
            f"[Fluencieer] Local Server ready on ws://{self.config.ws_host}:{self.ws_server.bound_port} "
            f"(auto-connect enabled)",
            flush=True,
        )
        await self._stop_event.wait()
        await self.stop()

    def request_stop(self) -> None:
        self._stop_event.set()


if __name__ == "__main__":
    sys.exit(cli_main())
