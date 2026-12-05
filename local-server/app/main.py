"""Fluencieer Local Server async runtime coordinator and CLI entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sys
import time
from typing import Any, Sequence

from websockets.asyncio.server import ServerConnection

from app.alignment import TranscriptAligner
from app.auth import AuthManager
from app.branch_engine import BranchEngine
from app.config import ServerConfig
from app.context_manager import ContextManager
from app.diagnostics import DiagnosticsBuffer
from app.downloader import AssetDownloader
from app.gemini_stt import GeminiLiveSttProxy, SttTranscriptEvent, resolve_gemini_api_key
from app.github_context import GitHubContextFetcher
from app.gloss_trie import GlossTrie
from app.opponent_stt import (
    GeminiOpponentStt,
    LocalOpponentStt,
    OPPONENT_PCM_CHANNEL_BYTE,
    OpponentTranscriptEvent,
)
from app.runtime_log import log_event
from app.secrets_store import SecretsStore, SecretsStoreError
from app.session_recorder import SessionRecorder
from app.sidecar import LlamaSidecarManager
from app.translator_gemini import GeminiFlashTranslator, TranslationResult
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
        self.stt = GeminiLiveSttProxy(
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
        self.secrets = SecretsStore()
        self.recorder = SessionRecorder()
        self._stt_started_for_session = False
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
        self._turn_completed_by_lock = False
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
        if ev.is_final:
            self._turn_completed_by_lock = False
            self._offered_ending_ids.clear()
            self.context.add_opponent_turn(ev.text)
            self.recorder.record_opponent(ev.text)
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

    async def _handle_ws_json(self, envelope: ClientEnvelope, _ws: ServerConnection) -> None:
        payload: dict[str, Any] = envelope.payload
        msg_type = envelope.type

        if msg_type == "context.set":
            notes = str(payload.get("notes") or "")
            summary = str(payload.get("summary") or "")
            vocab = payload.get("vocab")
            overlay = payload.get("gloss_overlay")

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

            if "summary" in payload or notes:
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
            await self.ws_server.send_json(
                {
                    "type": "context.ack",
                    "seq": envelope.seq,
                    "payload": {
                        "summary_tokens": summary_tokens,
                        "vocab_count": len(kept_vocab),
                        "vocab": kept_vocab,
                        "chunks_indexed": chunks_indexed,
                        "context_version": self.context.version,
                    },
                }
            )
            return

        if msg_type == "github.fetch":
            url = str(payload.get("url") or "").strip()
            existing_notes = str(payload.get("existing_notes") or "").strip()
            # FR-4 Egress Allowlist: GitHub REST fetch is strictly Pre-Meeting only
            if self._stt_started_for_session or self.loopback.is_running:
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

            combined_notes = (
                f"{existing_notes}\n\n{res.notes}".strip() if existing_notes else res.notes
            )
            chunks_indexed = self.context.ingest_document(combined_notes)
            extracted = extract_context_from_notes(combined_notes)
            llm_summary = (
                await self.branch_engine.summarize_notes_local(combined_notes)
                if self.sidecar.pid is not None
                else None
            )
            summary = llm_summary or extracted.summary
            summary_tokens = self.context.set_summary(summary)
            kept_vocab = self.context.set_vocab(extracted.vocab)
            self.stt.update_vocabulary(extracted.vocab[:1000])
            self.opponent_stt.update_vocabulary(kept_vocab)
            self.translator.update_context(summary, kept_vocab)
            self._schedule_prefill_if_sidecar_ready("")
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
                        "summary_tokens": summary_tokens,
                        "vocab_count": len(kept_vocab),
                        "vocab": kept_vocab,
                        "chunks_indexed": chunks_indexed,
                        "context_version": self.context.version,
                        "latency_ms": res.latency_ms,
                    },
                }
            )
            return

        if msg_type == "vocab.update":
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
            return

        if msg_type == "turn.opponent":
            await self._cancel_pause_task()
            await self.stt.flush_turn_end()
            self._turn_completed_by_lock = False
            self._offered_ending_ids.clear()
            self.aligner.reset_turn()
            self.stt.reset_turn_snapshot(suppress_until_audio=True)
            self.context.set_active_user_utterance("")
            text = str(payload.get("text") or "").strip()
            self.context.add_opponent_turn(text)
            log_event(
                "STREAM/CC",
                "opponent caption committed",
                window_tokens=self.context.window_tokens,
                text=text,
            )
            self._schedule_prefill_if_sidecar_ready("")
            return

        if msg_type == "turn.user_delta":
            # Barge-in: cancel any in-flight pause-trigger generation immediately
            await self._cancel_pause_task()
            spoken = str(payload.get("spoken_prefix") or "")
            self.context.set_active_user_utterance(spoken)
            self._schedule_prefill_if_sidecar_ready(spoken)
            return

        if msg_type == "turn.end":
            await self._cancel_pause_task()
            await self.stt.flush_turn_end()
            self.stt.reset_turn_snapshot(suppress_until_audio=True)
            self._turn_completed_by_lock = False
            self._offered_ending_ids.clear()
            self.aligner.reset_turn()
            final_text = payload.get("final_text")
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
            return

        if msg_type == "stt.prewarm":
            if not self._stt_started_for_session:
                self._launch_stt_start_background()
            self.opponent_stt.ensure_loaded_background()
            start_loopback = payload.get("start_loopback", True) is not False
            if start_loopback and not self.loopback.is_running:
                await self.loopback.start()
            return

        if msg_type == "loopback.start":
            self.opponent_stt.ensure_loaded_background()
            if not self.loopback.is_running:
                await self.loopback.start()
            return

        if msg_type == "loopback.stop":
            await self.loopback.stop()
            self.opponent_stt.suppress_current_utterance()
            return

        if msg_type == "translation.toggle":
            enabled = payload.get("enabled", True) is not False
            self.translator.set_enabled(enabled)
            return

        if msg_type == "stt.retry":
            await self._cancel_stt_start_task()
            await self.stt.stop()
            self._launch_stt_start_background()
            return

        if msg_type == "pause.trigger":
            # Non-blocking dispatch so branch.lock / barge-in / session.end can preempt immediately
            await self._cancel_pause_task()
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
            return

        if msg_type == "branch.lock":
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
            return

        if msg_type == "secrets.status":
            await self.ws_server.send_json(
                {
                    "type": "secrets.status",
                    "seq": envelope.seq,
                    "payload": self.secrets.get_status(),
                }
            )
            return

        if msg_type == "secrets.set":
            name = str(payload.get("name") or "").strip()
            value = str(payload.get("value") or "")
            try:
                self.secrets.set_secret(name, value)
            except SecretsStoreError as exc:
                await self.ws_server.send_json(
                    {
                        "type": "secrets.updated",
                        "seq": envelope.seq,
                        "payload": {
                            "ok": False,
                            "name": name,
                            "message_vi": str(exc),
                            "status": self.secrets.get_status(),
                        },
                    }
                )
                return

            log_event("AUTH/SECRETS", "secret saved to OS keychain", key=name)
            if name == "gemini_api_key" and self._stt_started_for_session:
                await self._cancel_stt_start_task()
                await self.stt.stop()
                self._launch_stt_start_background()
            await self.ws_server.send_json(
                {
                    "type": "secrets.updated",
                    "seq": envelope.seq,
                    "payload": {
                        "ok": True,
                        "name": name,
                        "message_vi": "Đã lưu an toàn vào Windows Credential Manager.",
                        "status": self.secrets.get_status(),
                    },
                }
            )
            return

        if msg_type == "secrets.delete":
            name = str(payload.get("name") or "").strip()
            try:
                self.secrets.delete_secret(name)
            except SecretsStoreError as exc:
                await self.ws_server.send_json(
                    {
                        "type": "secrets.updated",
                        "seq": envelope.seq,
                        "payload": {
                            "ok": False,
                            "name": name,
                            "message_vi": str(exc),
                            "status": self.secrets.get_status(),
                        },
                    }
                )
                return

            log_event("AUTH/SECRETS", "secret removed from OS keychain", key=name)
            await self.ws_server.send_json(
                {
                    "type": "secrets.updated",
                    "seq": envelope.seq,
                    "payload": {
                        "ok": True,
                        "name": name,
                        "message_vi": "Đã xóa khỏi Windows Credential Manager.",
                        "status": self.secrets.get_status(),
                    },
                }
            )
            return

        if msg_type == "session.export":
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
            return

        if msg_type == "session.reset":
            await self._cancel_pause_task()
            await self.stt.flush_turn_end()
            self.stt.reset_turn_snapshot(suppress_until_audio=True)
            self.opponent_stt.suppress_current_utterance()
            self.translator.cancel_active()
            self.recorder.reset()
            self._turn_completed_by_lock = False
            self._offered_ending_ids.clear()
            self.aligner.reset_turn()
            self.context.clear_dialogue()
            self._schedule_prefill_if_sidecar_ready("")
            log_event("SESSION", "dialogue reset (notes & vocab preserved)")
            return

        if msg_type == "session.end":
            wipe_ms = await self._teardown_session()
            await self.ws_server.send_json(
                {
                    "type": "session.wiped",
                    "seq": envelope.seq,
                    "payload": {"wipe_ms": wipe_ms},
                }
            )
            return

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


async def _run_warm_branch_benchmark(config: ServerConfig) -> int:
    """Warm 3-slot RTX 3050 benchmark verifying Phase 2 latency & quality guard."""
    import socket

    # Pick an ephemeral free loopback port so benchmark never collides with a running server on 8081
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        config.llama_port = int(sock.getsockname()[1])

    app = FluencieerLocalServer(config)
    await app.sidecar.start(start_watchdog=False)
    try:
        app.context.set_summary(
            "Sprint standup. Ticket UI-104: fixed unresponsive checkout button on Safari by removing sticky overlay."
        )
        app.context.set_vocab(["UI-104", "Safari", "checkout button", "sticky overlay", "CSS"])
        app.context.add_opponent_turn("Awesome. Can you give us a quick update on ticket UI-104?")

        spoken = "Sure, for UI-104 I fixed the "
        prompt = app.context.build_completion_prompt(spoken)
        prefill_ms = await app.branch_engine.prefill_all_slots(prompt)

        totals: list[float] = []
        last_result = None
        for idx in range(5):
            res = await app.branch_engine.generate_branches(
                request_id=f"bench-{idx}",
                prompt=prompt,
                spoken_prefix=spoken,
            )
            totals.append(res.total_ms)
            last_result = res

        totals_sorted = sorted(totals)
        p50 = totals_sorted[len(totals_sorted) // 2]
        p95 = totals_sorted[-1]
        print(
            json.dumps(
                {
                    "bg_prefill_ms": prefill_ms,
                    "runs_ms": totals,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "last_mode": last_result.mode if last_result else None,
                    "branches": [b.to_dict() for b in last_result.branches] if last_result else [],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        await app.stop()


async def _ensure_runtime_assets_cli(config: ServerConfig) -> None:
    """Auto-download & verify missing runtime/model assets on first run with CLI progress."""
    diag = DiagnosticsBuffer()
    dl = AssetDownloader(config, diag)
    missing = dl.missing_assets()
    if not missing:
        return

    total_mb = sum(spec.size_bytes for spec in missing) / (1024 * 1024)
    print(
        f"[Fluencieer] First-run setup: downloading {len(missing)} asset(s) (~{total_mb:.0f} MB) "
        f"into {config.bin_dir.parent} (resumable + SHA-256 verified)...",
        flush=True,
    )
    last_print_ts = 0.0

    async def _on_progress(ev: Any) -> None:
        nonlocal last_print_ts
        now = time.monotonic()
        if ev.status == "downloading":
            if (now - last_print_ts) < 0.35:
                return
            last_print_ts = now
            pct = (ev.downloaded_bytes / max(1, ev.total_bytes)) * 100.0
            dl_mb = ev.downloaded_bytes / (1024 * 1024)
            tot_mb = ev.total_bytes / (1024 * 1024)
            print(
                f"\r[Fluencieer] Downloading {ev.asset_id}: {pct:5.1f}% ({dl_mb:.1f} / {tot_mb:.1f} MB)",
                end="",
                flush=True,
            )
        elif ev.status == "verifying":
            print(f"\n[Fluencieer] Verifying SHA-256 for {ev.asset_id}...", flush=True)
        elif ev.status == "extracting":
            print(f"[Fluencieer] Extracting {ev.asset_id}...", flush=True)
        elif ev.status == "completed":
            print(f"[Fluencieer] Ready: {ev.asset_id}", flush=True)

    await dl.ensure_all(on_progress=_on_progress, verify_existing=False)
    print("[Fluencieer] All runtime & model assets are ready.", flush=True)


async def _async_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fluencieer Local Server")
    parser.add_argument("--no-sidecar", action="store_true", help="Start WS server without llama-server")
    parser.add_argument("--check-assets", action="store_true", help="Report asset resolution & exit")
    parser.add_argument(
        "--download-assets",
        action="store_true",
        help="Download and verify missing runtime/model assets & exit",
    )
    parser.add_argument("--print-config", action="store_true", help="Print resolved config & exit")
    parser.add_argument(
        "--probe-code",
        metavar="CODE",
        help="Connect to running local WS server with 6-char pairing code, test ping + diagnostics, and exit",
    )
    parser.add_argument(
        "--benchmark-branch",
        action="store_true",
        help="Run a warm 3-slot Phase 2 branch latency benchmark against local llama-server and exit",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = ServerConfig.from_env()
    if args.probe_code:
        import websockets

        url = f"ws://{config.ws_host}:{config.ws_port}"
        origin = config.allowed_origins[0]
        async with websockets.connect(url, origin=origin) as ws:
            await ws.send(json.dumps({"type": "auth.pair", "code": args.probe_code}))
            print("AUTH:", await ws.recv())
            await ws.send(json.dumps({"type": "ping", "seq": 1}))
            print("PING:", await ws.recv())
            await ws.send(json.dumps({"type": "diagnostics.summary", "seq": 2}))
            print("DIAG:", await ws.recv())
        return 0

    if args.benchmark_branch:
        return await _run_warm_branch_benchmark(config)

    if args.print_config:
        print(
            json.dumps(
                {
                    "ws_url": f"ws://{config.ws_host}:{config.ws_port}",
                    "llama_url": config.llama_base_url,
                    "bin_dir": str(config.bin_dir),
                    "model_dir": str(config.model_dir),
                    "llama_server_exists": config.llama_server_path.is_file(),
                    "qwen_model_exists": config.qwen_model_path.is_file(),
                    "envit5_dir_exists": config.envit5_model_dir.is_dir(),
                    "gloss_dict_exists": config.gloss_dict_path.is_file(),
                    "allowed_origins": list(config.allowed_origins),
                },
                indent=2,
            )
        )
        return 0

    if args.check_assets:
        diag = DiagnosticsBuffer()
        dl = AssetDownloader(config, diag)
        missing = [spec.id for spec in dl.missing_assets()]
        print(json.dumps({"missing_assets": missing, "ready": len(missing) == 0}, indent=2))
        return 0 if not missing else 2

    if args.download_assets:
        await _ensure_runtime_assets_cli(config)
        return 0

    if not args.no_sidecar:
        await _ensure_runtime_assets_cli(config)

    app = FluencieerLocalServer(config)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, app.request_stop)
        except NotImplementedError:
            signal.signal(sig, lambda *_a: loop.call_soon_threadsafe(app.request_stop))

    await app.run_forever(enable_sidecar=not args.no_sidecar)
    return 0


def cli_main(argv: Sequence[str] | None = None) -> int:
    try:
        return asyncio.run(_async_main(argv))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(cli_main())
