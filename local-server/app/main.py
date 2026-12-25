"""Fluencieer Local Server async runtime coordinator and CLI entrypoint."""

from __future__ import annotations

import asyncio
import os
import re
import sys
import time
from typing import Any

from websockets.asyncio.server import ServerConnection

from app.auth import AuthManager
from app.branch_engine import BranchEngine
from app.cli import cli_main
from app.config import ServerConfig
from app.context_manager import ContextManager
from app.diagnostics import DiagnosticsBuffer
from app.gemini_stt import SttTranscriptEvent, resolve_gemini_api_key
from app.github_context import GitHubContextFetcher, merge_github_notes
from app.gloss_trie import GlossTrie
from app.knowledge_graph import KnowledgeGraphBuilder
from app.opponent_stt import (
    GeminiOpponentStt,
    LocalOpponentStt,
    OPPONENT_PCM_CHANNEL_BYTE,
    OpponentTranscriptEvent,
)
from app.running_digest import RunningDigestBuilder
from app.runtime_log import log_event
from app.session_recorder import SessionRecorder
from app.sidecar import LlamaSidecarManager
from app.translator_gemini import GeminiFlashTranslator, TranslationResult
from app.turn_classifier import (
    TurnClassifier,
    TurnDecision,
    TurnState,
    is_partner_backchannel,
    strip_fillers,
)
from app.user_stt import UserSttProxy, create_user_stt
from app.vocab_extractor import extract_context_from_notes
from app.wasapi_loopback import WasapiLoopbackCapture
from app.ws_server import ClientEnvelope, LocalWebSocketServer


_PROACTIVE_QUESTION_RE = re.compile(
    r"\?|\b(?:what|how|why|when|where|who|which|can you|could you|would you|do you|did you|are you|is it|tell me|explain|describe|introduce|walk me through|want to ask|curious|wonder)\b",
    re.IGNORECASE,
)

_ACTIVE_SPEECH_GATE_SEC = 0.35
_TURN_TICKER_INTERVAL_SEC = 0.10


def _should_proactively_suggest(opponent_text: str) -> bool:
    """Return True when opponent utterance is a question/prompt worth immediate starter branches."""
    words = re.findall(r"[A-Za-z0-9']+", opponent_text)
    if len(words) < 5:
        return False
    return bool(_PROACTIVE_QUESTION_RE.search(opponent_text)) or len(words) >= 10


class FluencieerLocalServer:
    """Coordinates Sidecar, Loopback WS Server, GraphRAG ContextManager, TurnClassifier,
    RunningDigestBuilder, GlossTrie, and BranchEngine."""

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
        self.graph_builder = KnowledgeGraphBuilder()
        self.digest_builder = RunningDigestBuilder()
        self.turn_classifier = TurnClassifier()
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
        self._digest_task: asyncio.Task[None] | None = None
        self._turn_ticker_task: asyncio.Task[None] | None = None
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
        self._session_epoch: int = 0
        self._turn_epoch: int = 0
        self._stt_keyterms: list[str] = []
        self._last_classifier_committed_text: str = ""
        self._audio_frames_window = 0
        self._audio_bytes_window = 0
        self._audio_log_ts = time.monotonic()

    @staticmethod
    def _now_ms() -> float:
        return time.monotonic() * 1000.0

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

    async def _cancel_digest_task(self) -> None:
        task = self._digest_task
        self._digest_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def _cancel_turn_ticker_task(self) -> None:
        task = self._turn_ticker_task
        self._turn_ticker_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    def _ensure_turn_ticker(self) -> None:
        """Keep a lightweight 100ms ticker while user turn is active so silence timers never stall."""
        if self._turn_ticker_task is not None and not self._turn_ticker_task.done():
            return
        self._turn_ticker_task = asyncio.create_task(
            self._turn_ticker_loop(), name="turn-classifier-ticker"
        )

    async def _turn_ticker_loop(self) -> None:
        try:
            while self.turn_classifier.state != TurnState.TURN_END:
                await asyncio.sleep(_TURN_TICKER_INTERVAL_SEC)
                decision = self.turn_classifier.update(now_ms=self._now_ms())
                if decision.should_commit_turn:
                    self._handle_classifier_turn_commit(decision)
                    break
        except asyncio.CancelledError:
            return
        finally:
            if self._turn_ticker_task is asyncio.current_task():
                self._turn_ticker_task = None

    def _handle_classifier_turn_commit(self, decision: TurnDecision) -> None:
        """Commit user turn cleanly when `TurnClassifier` detects `TURN_END`."""
        committed_text = decision.signals.clean_text or self.context.active_user_utterance
        if committed_text:
            self.context.mark_spoken_covered(committed_text, is_turn_end=True)
            self.recorder.record_user_turn(committed_text)
            self.context.commit_user_turn(committed_text)
            self._last_classifier_committed_text = committed_text.strip().lower()
        else:
            self.context.apply_pending_digest_if_ready()
        self._turn_epoch += 1
        self._maybe_schedule_digest()
        self._schedule_prefill_if_sidecar_ready("")
        log_event(
            "TURN/CLASSIFIER",
            "turn committed by classifier",
            reason=decision.reason,
            silence_ms=round(decision.silence_ms, 1),
            window_tokens=self.context.window_tokens,
        )

    def _maybe_schedule_digest(self) -> None:
        """Schedule single-flight background `RunningDigestBuilder` compression with `_session_epoch` guard."""
        if self._digest_task is not None and not self._digest_task.done():
            return
        if self.digest_builder.is_running:
            return
        epoch = self.context.session_epoch
        batch_info = self.context.get_digest_batch()
        if batch_info is None:
            return
        prev_digest, batch_turns, end_idx = batch_info
        self._digest_task = asyncio.create_task(
            self._run_digest_task(prev_digest, batch_turns, end_idx, epoch),
            name=f"running-digest-{epoch}-{end_idx}",
        )

    async def _run_digest_task(
        self,
        prev_digest: str,
        batch_turns: list[tuple[str, str]],
        end_idx: int,
        epoch: int,
    ) -> None:
        try:
            res = await self.digest_builder.compress(
                prev_digest,
                batch_turns,
                compressed_until_idx=end_idx,
            )
            if res is None:
                return
            if epoch != self.context.session_epoch:
                log_event("DIGEST", "discarded stale post-wipe digest", epoch=epoch)
                return
            staged = self.context.stage_pending_digest(
                res.text,
                res.compressed_until_idx,
                expected_epoch=epoch,
            )
            if staged:
                log_event(
                    "DIGEST",
                    "staged pending digest",
                    source=res.source,
                    until=res.compressed_until_idx,
                    latency_ms=res.latency_ms,
                )
        except asyncio.CancelledError:
            return
        except Exception as exc:
            log_event("DIGEST", "background digest task failed", err=type(exc).__name__)
        finally:
            if self._digest_task is asyncio.current_task():
                self._digest_task = None

    def _launch_stt_start_background(self) -> None:
        """Start User STT in background so WS recv loop never blocks on network/TLS."""
        if self._stt_start_task is not None and not self._stt_start_task.done():
            return
        self._stt_started_for_session = True
        self._stt_start_task = asyncio.create_task(
            self.stt.start(self._stt_keyterms or self.context.vocab_terms),
            name="user-stt-start",
        )

    async def _teardown_session(self) -> float:
        """FR-15 zero-retention teardown (< 1s): cancel tasks, stop STT, zero-fill RAM, wipe KV slots."""
        t0 = time.perf_counter()
        self._session_epoch += 1
        self._turn_epoch += 1
        await self._cancel_pause_task()
        await self._cancel_digest_task()
        await self._cancel_turn_ticker_task()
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
        self._stt_keyterms.clear()
        self._last_classifier_committed_text = ""
        self.turn_classifier.reset()
        self.branch_engine.reset_state()
        self.context.wipe()
        self.gloss_trie.clear_overlay()
        if self._kv_dirty:
            self._kv_dirty = False
            await self.sidecar.wipe_all_slots()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    async def _on_stt_transcript(self, ev: SttTranscriptEvent) -> None:
        raw_text = ev.text.strip()
        # Feed raw Deepgram transcript (with fillers intact) to TurnClassifier first
        decision = self.turn_classifier.update(now_ms=self._now_ms(), transcript=raw_text)
        if raw_text and self.turn_classifier.state != TurnState.TURN_END:
            self._ensure_turn_ticker()

        # Strip fillers before ContextManager, GraphRAG, LLM prompts, and UI stt.delta
        clean_text = strip_fillers(raw_text)
        if clean_text:
            self._user_stt_last_ts = time.monotonic()
            self._last_classifier_committed_text = ""
        self.context.set_active_user_utterance(clean_text)
        if clean_text:
            self.context.mark_spoken_covered(clean_text, is_turn_end=False)
        self._schedule_prefill_if_sidecar_ready(clean_text)

        epoch = self._turn_epoch
        if ev.is_first_interim:
            last_opp = self.context.latest_opponent_turn()
            log_event(
                "STREAM/CC",
                "user turn started (latest opponent context)",
                epoch=epoch,
                last_opponent=last_opp or "(none)",
            )
        log_event(
            "STREAM/STT",
            "stt.delta",
            epoch=epoch,
            final=ev.is_final,
            first_interim=ev.is_first_interim,
            chars=len(clean_text),
            turn_state=decision.state.value,
        )
        await self.ws_server.send_json(
            {
                "type": "stt.delta",
                "payload": {
                    "turn_epoch": epoch,
                    "text": clean_text,
                    "live_text": clean_text,
                    "is_final": ev.is_final,
                    "is_first_interim": ev.is_first_interim,
                    "echo_consumed": False,
                    "turn_reopened": False,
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
            speech_ms = float(getattr(ev, "speech_ms", 0.0) or 0.0)
            is_backchannel = is_partner_backchannel(ev.text, speech_ms)
            decision = self.turn_classifier.update(
                now_ms=self._now_ms(),
                partner_text=ev.text,
                partner_speaking_ms=speech_ms,
            )
            if is_backchannel:
                # Short acknowledgement ("yeah", "mm-hmm", "okay"): keep active cue cards & user turn intact
                log_event(
                    "STREAM/CC",
                    "partner backchannel ignored (cue cards preserved)",
                    text=ev.text[:40],
                    speech_ms=round(speech_ms, 1),
                )
            else:
                if decision.should_commit_turn:
                    self._handle_classifier_turn_commit(decision)
                context_hints = self.context.retrieve_context_hints(ev.text, max_hints=2)
                self.context.add_opponent_turn(ev.text)
                self.recorder.record_opponent(ev.text)
                self._maybe_schedule_digest()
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
        """Gate WASAPI loopback while local user is actively speaking (+1.25s WebRTC echo tail)."""
        if (time.monotonic() - self._user_mic_last_ts) < self._loopback_duck_sec:
            return
        await self.opponent_stt.push_pcm(pcm_bytes)

    async def _handle_ws_binary(self, pcm_bytes: bytes, _ws: ServerConnection) -> None:
        # Channel 0x02: Google Meet tab audio -> opponent STT
        if (
            len(pcm_bytes) > 1
            and pcm_bytes[0] == OPPONENT_PCM_CHANNEL_BYTE
            and (len(pcm_bytes) - 1) % 2 == 0
        ):
            await self._on_loopback_pcm(pcm_bytes[1:])
            return

        # Feed user mic PCM into TurnClassifier (2nd-order 100Hz HPF + dynamic noise floor):
        # ONLY update `_user_mic_last_ts` / duck WASAPI loopback when real speech is detected!
        now_mono = time.monotonic()
        decision = self.turn_classifier.update(now_ms=now_mono * 1000.0, pcm_bytes=pcm_bytes)
        if decision.state == TurnState.SPEAKING and decision.reason == "mic_speech_active":
            if (now_mono - self._user_mic_last_ts) >= self._loopback_duck_sec:
                self.opponent_stt.suppress_current_utterance()
                self.translator.cancel_active()
            self._user_mic_last_ts = now_mono
            self._ensure_turn_ticker()
        elif decision.should_commit_turn:
            self._handle_classifier_turn_commit(decision)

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
        shared_head, _ = self.context.build_shared_head(spoken_prefix)
        self.branch_engine.schedule_background_prefill(shared_head)

    async def _ingest_meeting_context(
        self,
        *,
        notes: str = "",
        summary: str = "",
        vocab: Any = None,
        overlay: Any = None,
        has_summary_field: bool = False,
    ) -> dict[str, Any]:
        """Shared ingestion pipeline for `context.set` and `github.fetch` (Step 1 GraphRAG)."""
        chunks_indexed = self.context.ingest_document(notes) if notes else 0
        graph = await self.graph_builder.build(notes) if notes else None
        graph_nodes = self.context.set_knowledge_graph(graph) if graph is not None else 0

        gemini_project_summary = ""
        if graph is not None and graph.builder == "gemini":
            for node in graph.nodes:
                if node.node_type == "project" and node.summary.strip():
                    gemini_project_summary = node.summary.strip()
                    break

        extracted = extract_context_from_notes(notes) if (notes and (not summary or vocab is None)) else None
        if notes and not summary:
            if gemini_project_summary:
                # Gemini GraphRAG already produced a clean project summary — skip redundant local LLM run
                summary = gemini_project_summary
            else:
                llm_summary = (
                    await self.branch_engine.summarize_notes_local(notes)
                    if self.sidecar.pid is not None
                    else None
                )
                summary = llm_summary or (extracted.summary if extracted is not None else "")

        if has_summary_field or notes:
            summary_tokens = self.context.set_summary(summary)
        else:
            summary_tokens = 0

        raw_vocab = [str(v).strip() for v in vocab if str(v).strip()] if isinstance(vocab, list) else None
        if raw_vocab is not None:
            kept_vocab = self.context.set_vocab(raw_vocab)
            stt_vocab = raw_vocab[:1000]
        elif graph is not None and graph_nodes > 0:
            core_terms = graph.select_core_terms(15)
            # For tiny 1-line notes with few proper nouns, top up from TF-IDF vocab extractor
            if len(core_terms) < 3 and extracted is not None and extracted.vocab:
                merged_core = list(core_terms)
                seen_low = {t.lower() for t in merged_core}
                for term in extracted.vocab:
                    if term.lower() not in seen_low:
                        merged_core.append(term)
                        seen_low.add(term.lower())
                    if len(merged_core) >= 15:
                        break
                kept_vocab = self.context.set_vocab(merged_core)
            else:
                kept_vocab = self.context.vocab_terms
            stt_keyterms = graph.select_stt_keyterms(25)
            stt_vocab = stt_keyterms if stt_keyterms else kept_vocab
        else:
            fallback_vocab = extracted.vocab if extracted is not None else None
            kept_vocab = (
                self.context.set_vocab(fallback_vocab)
                if fallback_vocab is not None
                else self.context.vocab_terms
            )
            stt_vocab = kept_vocab

        if isinstance(overlay, dict):
            self.gloss_trie.update_overlay({str(k): str(v) for k, v in overlay.items()})

        self._stt_keyterms = list(stt_vocab)
        self.stt.update_vocabulary(stt_vocab)
        self.opponent_stt.update_vocabulary(kept_vocab)
        self.translator.update_context(summary, kept_vocab)
        self._schedule_prefill_if_sidecar_ready("")
        return {
            "summary_tokens": summary_tokens,
            "vocab_count": len(kept_vocab),
            "vocab": kept_vocab,
            "chunks_indexed": chunks_indexed,
            "graph_nodes": graph_nodes,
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
        stt_vocab = raw_vocab[:1000] if raw_vocab is not None else kept_vocab
        self._stt_keyterms = list(stt_vocab)
        self.stt.update_vocabulary(stt_vocab)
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
        self.turn_classifier.reset()
        self._turn_epoch += 1
        self._last_classifier_committed_text = ""
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self.context.set_active_user_utterance("")
        text = str(envelope.payload.get("text") or "").strip()
        self.context.add_opponent_turn(text)
        self._maybe_schedule_digest()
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
        raw_spoken = str(envelope.payload.get("spoken_prefix") or "")
        clean_spoken = strip_fillers(raw_spoken)
        self.context.set_active_user_utterance(clean_spoken)
        self._schedule_prefill_if_sidecar_ready(clean_spoken)

    async def _ws_turn_end(self, envelope: ClientEnvelope) -> None:
        await self._cancel_pause_task()
        await self._cancel_turn_ticker_task()
        await self.stt.flush_turn_end()
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self.turn_classifier.reset()
        self._turn_epoch += 1

        final_text = envelope.payload.get("final_text")
        committed_text = (
            strip_fillers(str(final_text))
            if final_text is not None
            else self.context.active_user_utterance
        )
        already_committed = (
            bool(committed_text)
            and not self.context.active_user_utterance
            and committed_text.strip().lower() == self._last_classifier_committed_text
        )
        self._last_classifier_committed_text = ""
        if already_committed:
            evicted = self.context.evict_if_needed()
        else:
            if committed_text:
                self.context.mark_spoken_covered(committed_text, is_turn_end=True)
                self.recorder.record_user_turn(committed_text)
            evicted = self.context.commit_user_turn(
                str(final_text) if final_text is not None else None
            )
        self._maybe_schedule_digest()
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
        payload = envelope.payload
        request_id = str(payload.get("request_id") or f"req-{envelope.seq or 0}")
        raw_spoken = str(payload.get("spoken_prefix") or "")
        clean_spoken = strip_fillers(raw_spoken)

        # Hybrid Server Gate: ignore premature pause.trigger if user is actively speaking mid-word
        actively_speaking_now = (
            self.turn_classifier.state == TurnState.SPEAKING
            and self._user_mic_last_ts > 0.0
            and (time.monotonic() - self._user_mic_last_ts) < _ACTIVE_SPEECH_GATE_SEC
        )
        if actively_speaking_now:
            log_event(
                "INFER/BRANCH",
                "pause.trigger deferred (user actively speaking mid-word)",
                req=request_id,
                prefix_chars=len(clean_spoken),
            )
            return

        # Non-blocking dispatch so branch.lock / barge-in / session.end can preempt immediately
        await self._cancel_pause_task()
        last_opp = self.context.latest_opponent_turn()
        log_event(
            "INFER/BRANCH",
            "pause.trigger received",
            req=request_id,
            prefix_chars=len(clean_spoken),
            last_opponent=last_opp or "(none)",
        )
        self.context.set_active_user_utterance(clean_spoken)
        self._kv_dirty = True
        shared_head, _ = self.context.build_shared_head(clean_spoken)
        gen_seq = self._pause_gen_seq
        self._pause_task = asyncio.create_task(
            self._run_pause_task(
                gen_seq=gen_seq,
                seq=envelope.seq,
                request_id=request_id,
                prompt=shared_head,
                spoken=clean_spoken,
            ),
            name=f"ws-pause-{request_id}",
        )

    async def _ws_branch_lock(self, envelope: ClientEnvelope) -> None:
        """Record manual `1/2/3` cue highlight without stitching into STT or auto-chaining."""
        payload = envelope.payload
        abort_ms = await self._cancel_pause_task()
        locked_text = str(payload.get("text") or "").strip()
        branch_id_raw = payload.get("branch_id")
        if isinstance(branch_id_raw, int) and locked_text:
            self.recorder.record_lock(
                branch_id=branch_id_raw,
                text=locked_text,
                source="key/click",
            )
        log_event(
            "INFER/BRANCH",
            "cue highlighted (manual 1/2/3)",
            branch_id=branch_id_raw,
            epoch=self._turn_epoch,
            abort_ms=abort_ms,
        )
        await self.ws_server.send_json(
            {
                "type": "branch.locked",
                "seq": envelope.seq,
                "payload": {
                    "branch_id": branch_id_raw,
                    "turn_epoch": self._turn_epoch,
                    "abort_ms": abort_ms,
                    "next_request_id": None,
                    "turn_complete": False,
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
        self._session_epoch += 1
        self._turn_epoch += 1
        await self._cancel_pause_task()
        await self._cancel_digest_task()
        await self._cancel_turn_ticker_task()
        await self.stt.flush_turn_end()
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self.opponent_stt.suppress_current_utterance()
        self.translator.cancel_active()
        self.recorder.reset()
        self._last_classifier_committed_text = ""
        self.turn_classifier.reset()
        self.context.clear_dialogue()
        self._schedule_prefill_if_sidecar_ready("")
        log_event("SESSION", "dialogue reset (notes, graph & vocab preserved)")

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
        shared_head, _ = self.context.build_shared_head("")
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
                prompt=shared_head,
                spoken="",
                proactive=True,
            ),
            name=f"ws-proactive-{request_id}",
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
            slot_prompts = self.context.build_intent_branch_prompts(
                spoken, num_slots=self.config.llama_parallel_slots
            )
            result = await self.branch_engine.generate_branches(
                request_id=request_id,
                prompt=prompt,
                spoken_prefix=spoken,
                last_user_turn=self.context.latest_user_turn(),
                slot_prompts=slot_prompts,
                on_partial=_relay_partial,
            )
            if not result.cancelled and gen_seq == self._pause_gen_seq:
                if result.branches:
                    self.recorder.record_branches(
                        mode=result.mode,
                        total_ms=result.total_ms,
                        branches=[
                            (b.id, b.en, b.is_ending, b.intent_label)
                            for b in result.branches
                        ],
                        proactive=proactive,
                        chained=False,
                        spoken_prefix=spoken,
                    )
                payload_dict = result.to_dict()
                payload_dict["chained"] = False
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
        self._session_epoch += 1
        await self._cancel_pause_task()
        await self._cancel_digest_task()
        await self._cancel_turn_ticker_task()
        await self._cancel_stt_start_task()
        await self.stt.stop()
        await self.loopback.stop()
        await self.translator.close()
        await self.opponent_stt.stop()
        await self.graph_builder.aclose()
        await self.digest_builder.aclose()
        self.turn_classifier.reset()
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
