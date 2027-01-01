"""Fluencieer Local Server async runtime coordinator and CLI entrypoint."""

from __future__ import annotations

from difflib import SequenceMatcher
import asyncio
import os
import re
import sys
import time
from typing import Any

from websockets.asyncio.server import ServerConnection

from app.core.auth import AuthManager
from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.core.event_bus import SessionEventBus
from app.core.inspector_server import InspectorHttpWsServer
from app.core.runtime_log import log_event
from app.core.session_recorder import SessionRecorder
from app.core.ws_server import ClientEnvelope, LocalWebSocketServer
from app.cli import cli_main
from app.knowledge.github_context import (
    GitHubContextFetcher,
    merge_github_notes,
    resolve_github_token,
)
from app.knowledge.knowledge_graph import (
    MAX_DOC_CHARS_FOR_GEMINI,
    KnowledgeGraphBuilder,
)
from app.knowledge.vocab_extractor import extract_context_from_notes
from app.llm.branch_engine import BranchEngine, _normalized_content_words
from app.llm.gloss_trie import GlossTrie
from app.llm.sidecar import LlamaSidecarManager
from app.llm.translator_gemini import GeminiFlashTranslator, TranslationResult
from app.memory.context_manager import ContextManager
from app.memory.running_digest import RunningDigestBuilder
from app.stt.alignment import TranscriptAligner
from app.stt.gemini_stt import (
    GeminiLiveSttProxy,
    SttTranscriptEvent,
    resolve_gemini_api_key,
)
from app.stt.opponent_stt import (
    GeminiOpponentStt,
    LocalOpponentStt,
    OPPONENT_PCM_CHANNEL_BYTE,
    OpponentTranscriptEvent,
)
from app.stt.stage_router import StageDecision, StageRouter
from app.stt.turn_classifier import (
    TurnClassifier,
    TurnDecision,
    TurnState,
    extract_fillers,
    is_partner_backchannel,
    strip_fillers,
)
from app.stt.user_stt import (
    DeepgramLiveSttProxy,
    UserSttProxy,
    WhisperUserSttProxy,
    create_user_stt,
    resolve_deepgram_api_key,
)
from app.stt.wasapi_loopback import WasapiLoopbackCapture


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
        self.event_bus = SessionEventBus(enabled=self.config.inspector_enabled)
        self.event_bus.register_secret(resolve_gemini_api_key())
        self.event_bus.register_secret(resolve_deepgram_api_key())
        self.event_bus.register_secret(resolve_github_token())
        self.inspector_server: InspectorHttpWsServer | None = (
            InspectorHttpWsServer(self.event_bus, self.config)
            if self.config.inspector_enabled
            else None
        )
        self.auth = AuthManager(
            self.config.allowed_origins,
            pairing_ttl_seconds=self.config.pairing_ttl_seconds,
            max_attempts=self.config.pairing_max_attempts,
        )
        self.sidecar = LlamaSidecarManager(
            self.config,
            self.diagnostics,
            on_state_change=self._on_sidecar_state_change,
            event_bus=self.event_bus,
        )
        self.context = ContextManager(event_bus=self.event_bus)
        self.graph_builder = KnowledgeGraphBuilder(
            event_bus=self.event_bus, emit_graph_event=False
        )
        self.digest_builder = RunningDigestBuilder(event_bus=self.event_bus)
        self.turn_classifier = TurnClassifier(event_bus=self.event_bus)
        self.stage_router = StageRouter()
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
            event_bus=self.event_bus,
        )
        self.stt: UserSttProxy = create_user_stt(
            self.diagnostics,
            on_transcript=self._on_stt_transcript,
            on_degraded_change=self._on_stt_degraded,
            event_bus=self.event_bus,
        )
        opp_mode = os.environ.get("FLUENCIEER_OPPONENT_STT", "gemini").strip().lower()
        if opp_mode == "whisper" or not resolve_gemini_api_key():
            self.opponent_stt: LocalOpponentStt | GeminiOpponentStt = LocalOpponentStt(
                self.diagnostics,
                on_transcript=self._on_opponent_transcript,
                event_bus=self.event_bus,
            )
        else:
            self.opponent_stt = GeminiOpponentStt(
                self.diagnostics,
                on_transcript=self._on_opponent_transcript,
                event_bus=self.event_bus,
            )
        self._user_mic_last_ts: float = 0.0
        self._user_stt_last_ts: float = 0.0
        self._loopback_duck_sec: float = 1.25  # Suppress loopback while user speaks + 1.25s Meet echo tail
        self.loopback = WasapiLoopbackCapture(
            on_pcm=self._on_loopback_pcm, event_bus=self.event_bus
        )
        self.translator = GeminiFlashTranslator(
            self.diagnostics,
            on_translation=self._on_opponent_translation,
            event_bus=self.event_bus,
        )
        self.github_fetcher = GitHubContextFetcher(
            self.diagnostics, event_bus=self.event_bus
        )
        self.recorder = SessionRecorder()
        self.aligner = TranscriptAligner()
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
        self.sidecar.set_extension_ws_connected_provider(
            lambda: self.ws_server.has_active_client
        )
        self._stop_event = asyncio.Event()
        self._pause_task: asyncio.Task[None] | None = None
        self._pause_task_is_chained: bool = False
        self._branch_translate_task: asyncio.Task[None] | None = None
        self._deferred_pause_req: tuple[str, int | None] | None = None
        self._pause_gen_seq: int = 0
        self._session_epoch: int = 0
        self._turn_epoch: int = 0
        self._current_turn_id: int = 1
        self._stt_keyterms: list[str] = []
        self._hotword_all_terms: list[str] = []
        self._hotword_deepgram_set: set[str] = set()
        self._hotword_pinned_set: set[str] = set()
        self._hotword_hit_counts: dict[str, int] = {}
        self._hotword_hit_turns: int = 0
        self._total_final_turns: int = 0
        self._last_classifier_committed_text: str = ""
        self._ducking_active: bool = False
        self._user_turn_start_mono: float | None = None
        self._user_turn_last_interim_mono: float | None = None
        self._user_turn_revisions: int = 0
        self._user_turn_speech_ms: float = 0.0
        self._stats_started_mono: float = time.monotonic()
        self._stats_total_words: int = 0
        self._stats_total_fillers: int = 0
        self._stats_total_speech_ms: float = 0.0
        self._stats_total_silence_ms: float = 0.0
        self._stats_pause_count: int = 0
        self._stats_revisions_total: int = 0
        self._stats_user_turns: int = 0
        self._last_turn_branches: list[dict[str, Any]] = []
        self._turn_offered_branch_texts: list[str] = []
        self._last_locked_branch_id: int | None = None
        self._audio_frames_window = 0
        self._audio_bytes_window = 0
        self._audio_log_ts = time.monotonic()

    @property
    def inspector_url(self) -> str:
        if self.inspector_server is not None:
            return self.inspector_server.base_url
        return self.config.inspector_base_url

    def _user_stt_engine_name(self) -> str:
        if isinstance(self.stt, DeepgramLiveSttProxy):
            return "deepgram"
        if isinstance(self.stt, WhisperUserSttProxy):
            return "whisper"
        return "gemini"

    def _session_meta(self) -> dict[str, Any]:
        return {
            "qwen_model": self.config.qwen_model_path.name,
            "max_vram_mb": self.config.max_vram_mb,
            "ctx_per_slot": self.config.llama_ctx_size // max(1, self.config.llama_parallel_slots),
            "stt_user_engine": self._user_stt_engine_name(),
            "stt_partner_engine": self.opponent_stt.engine_name,
        }

    def _ensure_inspector_session(self) -> None:
        if self.event_bus.enabled:
            self.event_bus.ensure_session(self._session_meta())

    def _update_stage(
        self,
        *,
        partner_text: str = "",
        user_text: str = "",
        node_type: str | None = None,
        turn_id: int | None = None,
    ) -> StageDecision:
        """Advance the <1ms CPU 4-stage router and emit `stage.changed` when the stage transitions."""
        tid = turn_id if turn_id is not None else self._current_turn_id
        resolved_node_type = node_type
        if resolved_node_type is None and self.context.last_subgraph is not None:
            resolved_node_type = self.context.last_subgraph.seed_node_type
        decision = self.stage_router.update(
            node_type=resolved_node_type,
            has_active_gap=self.context.has_active_gap(),
            has_settled_final=self.context.has_settled_final(),
            partner_text=partner_text,
            user_text=user_text,
            now_ms=self._now_ms(),
        )
        if decision.changed:
            log_event(
                "STAGE/ROUTER",
                "meeting stage changed",
                prev=decision.prev_stage,
                stage=decision.stage,
                reason=decision.reason,
                dwell=decision.dwell_count,
            )
            if self.event_bus.enabled:
                self.event_bus.emit(
                    "stage.changed",
                    {
                        "turn_id": tid,
                        "stage": decision.stage,
                        "prev_stage": decision.prev_stage,
                        "reason": decision.reason,
                        "dwell_count": decision.dwell_count,
                        "signals": decision.signals,
                    },
                    turn_id=tid,
                )
        return decision

    def _reset_inspector_turn_tracking(self) -> None:
        self._user_turn_start_mono = None
        self._user_turn_last_interim_mono = None
        self._user_turn_revisions = 0
        self._user_turn_speech_ms = 0.0
        self._last_turn_branches.clear()
        self._turn_offered_branch_texts.clear()
        self._last_locked_branch_id = None

    def _reset_inspector_session_stats(self) -> None:
        self._current_turn_id = 1
        self._hotword_all_terms.clear()
        self._hotword_deepgram_set.clear()
        self._hotword_pinned_set.clear()
        self._hotword_hit_counts.clear()
        self._hotword_hit_turns = 0
        self._total_final_turns = 0
        self._ducking_active = False
        self._stats_started_mono = time.monotonic()
        self._stats_total_words = 0
        self._stats_total_fillers = 0
        self._stats_total_speech_ms = 0.0
        self._stats_total_silence_ms = 0.0
        self._stats_pause_count = 0
        self._stats_revisions_total = 0
        self._stats_user_turns = 0
        self._reset_inspector_turn_tracking()

    def _record_hotword_hits(self, text: str, turn_id: int) -> None:
        if not text or not self._hotword_all_terms:
            return
        self._total_final_turns += 1
        low_text = text.lower()
        turn_hit_any = False
        for term in self._hotword_all_terms:
            t_low = term.lower().strip()
            if not t_low:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(t_low)}(?![a-z0-9])", low_text):
                turn_hit_any = True
                new_count = self._hotword_hit_counts.get(term, 0) + 1
                self._hotword_hit_counts[term] = new_count
                if t_low in self._hotword_deepgram_set:
                    bucket = "deepgram_keyterms"
                elif t_low in self._hotword_pinned_set:
                    bucket = "pinned_terms"
                else:
                    bucket = "all_terms"
                self.event_bus.emit(
                    "hotwords.hit",
                    {
                        "term": term,
                        "bucket": bucket,
                        "hit_count": new_count,
                        "turn_id": turn_id,
                    },
                    turn_id=turn_id,
                )
        if turn_hit_any:
            self._hotword_hit_turns += 1

    def _emit_stt_window_stats(self, turn_id: int) -> None:
        if not self.event_bus.enabled:
            return
        elapsed_min = max((time.monotonic() - self._stats_started_mono) / 60.0, 1.0 / 60.0)
        speech_min = self._stats_total_speech_ms / 60000.0
        wpm = (
            round(self._stats_total_words / speech_min, 1)
            if speech_min >= 0.02
            else round(self._stats_total_words / elapsed_min, 1)
        )
        total_raw_words = self._stats_total_words + self._stats_total_fillers
        filler_rate_pct = (
            round((self._stats_total_fillers / total_raw_words) * 100.0, 1)
            if total_raw_words > 0
            else 0.0
        )
        pauses_per_min = round(self._stats_pause_count / elapsed_min, 2)
        turns_n = max(1, self._stats_user_turns)
        avg_speech_ms = round(self._stats_total_speech_ms / turns_n, 1)
        avg_silence_ms = round(
            self._stats_total_silence_ms / max(1, self._stats_pause_count), 1
        )
        revisions_per_turn = round(self._stats_revisions_total / turns_n, 2)
        hotword_hit_rate = (
            round(self._hotword_hit_turns / self._total_final_turns, 3)
            if self._total_final_turns > 0
            else 0.0
        )
        self.event_bus.emit(
            "stt.window_stats",
            {
                "wpm": wpm,
                "filler_rate_pct": filler_rate_pct,
                "pauses_per_min": pauses_per_min,
                "avg_speech_ms": avg_speech_ms,
                "avg_silence_ms": avg_silence_ms,
                "interim_revisions_per_turn": revisions_per_turn,
                "hotword_hit_rate": hotword_hit_rate,
            },
            turn_id=turn_id,
        )

    @staticmethod
    def _branch_similarity(actual_spoken: str, branch_text: str) -> float:
        if not actual_spoken or not branch_text:
            return 0.0
        a_norm = re.sub(r"\s+", " ", actual_spoken.lower()).strip()
        b_norm = re.sub(r"\s+", " ", branch_text.lower()).strip()
        seq_ratio = SequenceMatcher(None, a_norm, b_norm).ratio()
        a_cw = _normalized_content_words(a_norm)
        b_cw = _normalized_content_words(b_norm)
        cw_ratio = (len(a_cw & b_cw) / max(1, min(len(a_cw), len(b_cw)))) if (a_cw and b_cw) else 0.0
        return round(max(seq_ratio, 0.5 * seq_ratio + 0.5 * cw_ratio), 3)

    def _emit_branch_adoption(self, actual_spoken_text: str, turn_id: int) -> None:
        if not self.event_bus.enabled or not self._last_turn_branches or not actual_spoken_text.strip():
            return
        scores: list[float] = []
        best_id: int | None = None
        best_sim = -1.0
        for item in self._last_turn_branches:
            b_text = str(item.get("en") or "")
            sim = self._branch_similarity(actual_spoken_text, b_text)
            scores.append(sim)
            if sim > best_sim:
                best_sim = sim
                bid = item.get("id")
                best_id = int(bid) if isinstance(bid, int) else None
        if best_sim < 0.0:
            best_sim = 0.0
        is_ai_miss = (self._last_locked_branch_id is None) and (best_sim < 0.35)
        self.event_bus.emit(
            "branch.adoption",
            {
                "turn_id": turn_id,
                "actual_spoken_text": actual_spoken_text,
                "locked_branch_id": self._last_locked_branch_id,
                "scores_by_branch": scores,
                "best_matched_branch_id": best_id,
                "best_similarity": round(best_sim, 3),
                "is_ai_miss": is_ai_miss,
            },
            turn_id=turn_id,
        )
        self._last_turn_branches.clear()
        self._turn_offered_branch_texts.clear()
        self._last_locked_branch_id = None

    def _emit_audio_meter_sample(self, decision: TurnDecision, now_mono: float) -> None:
        if not self.event_bus.enabled:
            return
        ducking_now = (
            self._user_mic_last_ts > 0.0
            and (now_mono - self._user_mic_last_ts) < self._loopback_duck_sec
        )
        if ducking_now != self._ducking_active:
            self._ducking_active = ducking_now
            self.event_bus.emit(
                "gate.decision",
                {
                    "turn_id": self._current_turn_id,
                    "gate_type": "ducking",
                    "decision": "DUCKING_ON" if ducking_now else "DUCKING_OFF",
                    "detail": f"duck_window_s={self._loopback_duck_sec}",
                },
                turn_id=self._current_turn_id,
            )
        nf = max(decision.noise_floor_rms, 1e-6)
        state_label = self.turn_classifier._state_label(
            decision.state, is_idle=(decision.reason == "idle")
        )
        self.event_bus.emit_audio_meter(
            {
                "mic_rms": round(decision.rms, 5),
                "noise_floor": round(decision.noise_floor_rms, 5),
                "snr_ratio": round(decision.rms / nf, 3),
                "mic_is_speech": (
                    decision.state == TurnState.SPEAKING
                    and decision.reason == "mic_speech_active"
                ),
                "partner_rms": round(self.opponent_stt.last_rms, 5),
                "wasapi_silence_injected": self.loopback.last_silence_injected,
                "ducking_active": ducking_now,
                "turn_state": state_label,
                "silence_ms": round(decision.silence_ms, 1),
            },
            turn_id=self._current_turn_id,
        )

    @staticmethod
    def _now_ms() -> float:
        return time.monotonic() * 1000.0

    async def _cancel_pause_task(self) -> float:
        """Cancel any background WS pause-trigger task + active branch engine work."""
        self._pause_gen_seq += 1
        self._pause_task_is_chained = False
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

    async def _cancel_branch_translate_task(self) -> None:
        task = self._branch_translate_task
        self._branch_translate_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    def _schedule_branch_translations(
        self,
        *,
        request_id: str,
        branches: list[tuple[int, str]],
        chained: bool,
        turn_id: int | None,
    ) -> None:
        """Fire a single non-blocking Gemini Flash-Lite batch call to subtitle 1-3 branches in VI."""
        if not branches or not self.translator.enabled:
            return
        if self._branch_translate_task is not None and not self._branch_translate_task.done():
            self._branch_translate_task.cancel()
        gen_seq = self._pause_gen_seq

        async def _runner() -> None:
            try:
                translations = await self.translator.translate_branches(
                    branches, turn_id=turn_id
                )
                if not translations:
                    return
                if gen_seq != self._pause_gen_seq and not chained:
                    return
                await self.ws_server.send_json(
                    {
                        "type": "branch.translations",
                        "payload": {
                            "request_id": request_id,
                            "chained": chained,
                            "translations": {str(bid): vi for bid, vi in translations.items()},
                        },
                    }
                )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                log_event("STREAM/TRANS", "branch.translations failed", err=type(exc).__name__)

        self._branch_translate_task = asyncio.create_task(
            _runner(), name=f"branch-trans-{request_id}"
        )

    async def _turn_ticker_loop(self) -> None:
        try:
            while self.turn_classifier.state != TurnState.TURN_END:
                await asyncio.sleep(_TURN_TICKER_INTERVAL_SEC)
                now_mono = time.monotonic()
                decision = self.turn_classifier.update(
                    now_ms=now_mono * 1000.0, turn_id=self._current_turn_id
                )
                self._emit_audio_meter_sample(decision, now_mono)
                if decision.should_trigger_suggestions:
                    self._stats_pause_count += 1
                    self._stats_total_silence_ms += decision.silence_ms
                    if self._deferred_pause_req is not None:
                        req_id, req_seq = self._deferred_pause_req
                        self._deferred_pause_req = None
                        spoken_now = strip_fillers(
                            decision.signals.clean_text or self.context.active_user_utterance
                        )
                        tid = self._current_turn_id
                        await self._cancel_pause_task()
                        self._kv_dirty = True
                        shared_head, _ = self.context.build_shared_head(
                            spoken_now, turn_id=tid, emit_retrieval=False
                        )
                        gen_seq = self._pause_gen_seq
                        self._pause_task = asyncio.create_task(
                            self._run_pause_task(
                                gen_seq=gen_seq,
                                seq=req_seq,
                                request_id=req_id,
                                prompt=shared_head,
                                spoken=spoken_now,
                                turn_id=tid,
                                silence_wait_ms=decision.silence_ms,
                            ),
                            name=f"ws-pause-deferred-{req_id}",
                        )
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
        tid = self._current_turn_id
        committed_text = decision.signals.clean_text or self.context.active_user_utterance
        if committed_text:
            self.context.mark_spoken_covered(committed_text, is_turn_end=True, turn_id=tid)
            self.recorder.record_user_turn(committed_text)
            self.context.commit_user_turn(committed_text, turn_id=tid)
            self._emit_branch_adoption(committed_text, tid)
            self._last_classifier_committed_text = committed_text.strip().lower()
        else:
            self.context.apply_pending_digest_if_ready(turn_id=tid)
            self.context.apply_pending_graph_delta(turn_id=tid, applied_at_turn_end=True)
            self.context.unfreeze_subgraph()
        self._update_stage(
            partner_text=self.context.latest_opponent_turn(),
            user_text=committed_text,
            turn_id=tid,
        )
        # CRITICAL: flush Gemini Live turn + reset STT buffer so Turn N+1 never concatenates Turn N,
        # while preserving any offered/chained branches on the aligner (offset reset to 0) so voice.lock
        # still fires immediately from word #1 even after pausing >1.5s to read the options!
        asyncio.create_task(self.stt.flush_turn_end(), name=f"stt-flush-turn-{tid}")
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self._turn_epoch = self.aligner.on_stt_turn_reset()
        self._deferred_pause_req = None
        self._current_turn_id += 1
        self._reset_inspector_turn_tracking()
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
        tid = self._current_turn_id
        try:
            self.digest_builder.set_turn_id(tid)
            is_native_compress = (
                getattr(self.digest_builder.compress, "__func__", None)
                is RunningDigestBuilder.compress
            )
            if is_native_compress and self.context.has_knowledge_graph:
                graph_summary = self.context.get_graph_summary_for_delta(max_chars=1600)
                res = await self.digest_builder.compress(
                    prev_digest,
                    batch_turns,
                    compressed_until_idx=end_idx,
                    graph_summary=graph_summary,
                    extract_graph_delta=True,
                )
            else:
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
                source=res.source,
                latency_ms=res.latency_ms,
                rate_limited_backoff_s=self.digest_builder.last_rate_limited_backoff_s,
                turn_id=tid,
            )
            graph_delta = getattr(res, "graph_delta", None)
            if graph_delta:
                queued_delta = self.context.queue_pending_graph_delta(
                    graph_delta, expected_epoch=epoch
                )
                if queued_delta:
                    log_event(
                        "GRAPH/DELTA",
                        "queued Phase-2 live graph delta for TURN_END",
                        epoch=epoch,
                        ops=len(graph_delta.get("operations") or [])
                        if isinstance(graph_delta, dict)
                        else 0,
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
        await self._cancel_branch_translate_task()
        self._deferred_pause_req = None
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
        self.stage_router.reset()
        self._turn_epoch = self.aligner.reset_turn()
        self.branch_engine.reset_state()
        self.context.wipe()
        self.gloss_trie.clear_overlay()
        self.event_bus.wipe()
        self._reset_inspector_session_stats()
        if self._kv_dirty:
            self._kv_dirty = False
            await self.sidecar.wipe_all_slots()
        return round((time.perf_counter() - t0) * 1000.0, 2)

    async def _on_stt_transcript(self, ev: SttTranscriptEvent) -> None:
        self._ensure_inspector_session()
        now_mono = time.monotonic()
        tid = self._current_turn_id
        raw_text = ev.text.strip()
        stripped_fillers = extract_fillers(raw_text)
        # Feed raw STT transcript (with fillers intact) to TurnClassifier first
        decision = self.turn_classifier.update(
            now_ms=now_mono * 1000.0,
            transcript=raw_text,
            is_final=ev.is_final,
            turn_id=tid,
        )
        if raw_text and self.turn_classifier.state != TurnState.TURN_END:
            self._ensure_turn_ticker()

        # Strip fillers before ContextManager, GraphRAG, LLM prompts, and UI stt.delta
        clean_text = strip_fillers(raw_text)
        if clean_text:
            self._user_stt_last_ts = now_mono
            self._last_classifier_committed_text = ""
        if self._user_turn_start_mono is None and raw_text:
            self._user_turn_start_mono = now_mono

        if not ev.is_final:
            self._user_turn_revisions += 1
            self._user_turn_last_interim_mono = now_mono
            elapsed_turn_ms = (
                (now_mono - self._user_turn_start_mono) * 1000.0
                if self._user_turn_start_mono is not None
                else 0.0
            )
            self.event_bus.emit(
                "stt.user_interim",
                {
                    "turn_id": tid,
                    "raw_text": raw_text,
                    "clean_text": clean_text,
                    "stripped_fillers": stripped_fillers,
                    "revision_index": self._user_turn_revisions,
                    "elapsed_turn_ms": round(elapsed_turn_ms, 1),
                },
                turn_id=tid,
            )
        else:
            fin_latency_ms = (
                (now_mono - self._user_turn_last_interim_mono) * 1000.0
                if self._user_turn_last_interim_mono is not None
                else 0.0
            )
            speech_ms = (
                self._user_turn_speech_ms
                if self._user_turn_speech_ms > 0.0
                else (
                    (now_mono - self._user_turn_start_mono) * 1000.0
                    if self._user_turn_start_mono is not None
                    else 0.0
                )
            )
            word_count = len(clean_text.split()) if clean_text else 0
            self.event_bus.emit(
                "stt.user_final",
                {
                    "turn_id": tid,
                    "raw_text": raw_text,
                    "clean_text": clean_text,
                    "stripped_fillers": stripped_fillers,
                    "speech_ms": round(speech_ms, 1),
                    "finalization_latency_ms": round(fin_latency_ms, 1),
                    "revision_count": self._user_turn_revisions,
                    "word_count": word_count,
                },
                turn_id=tid,
            )
            self._stats_total_words += word_count
            self._stats_total_fillers += len(stripped_fillers)
            self._stats_total_speech_ms += speech_ms
            self._stats_revisions_total += self._user_turn_revisions
            self._stats_user_turns += 1
            self._record_hotword_hits(clean_text or raw_text, tid)
            self._emit_stt_window_stats(tid)

        self.context.set_active_user_utterance(clean_text)
        if clean_text:
            self.context.mark_spoken_covered(clean_text, is_turn_end=False, turn_id=tid)
        self._schedule_prefill_if_sidecar_ready(clean_text)

        align_upd = self.aligner.process_stt_snapshot(clean_text, is_final=ev.is_final)
        self._turn_epoch = align_upd.turn_epoch
        epoch = align_upd.turn_epoch
        display_text = align_upd.display_script or clean_text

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
                    "text": display_text,
                    "live_text": clean_text,
                    "is_final": ev.is_final,
                    "is_first_interim": ev.is_first_interim,
                    "echo_consumed": align_upd.echo_consumed,
                    "consumed_words": align_upd.consumed_words,
                    "lock_released": align_upd.lock_released,
                    "turn_reopened": False,
                },
            }
        )

        if align_upd.voice_locked_branch_id is not None and align_upd.voice_locked_text:
            self._last_locked_branch_id = align_upd.voice_locked_branch_id
            self.recorder.record_lock(
                branch_id=align_upd.voice_locked_branch_id,
                text=align_upd.voice_locked_text,
                source="voice.lock",
            )
            self.event_bus.emit(
                "branch.locked",
                {
                    "turn_id": tid,
                    "branch_id": align_upd.voice_locked_branch_id,
                    "source": "voice.lock",
                    "text": align_upd.voice_locked_text,
                },
                turn_id=tid,
            )
            self.context.mark_spoken_covered(
                align_upd.voice_locked_text, is_turn_end=False, turn_id=tid
            )
            self.context.unfreeze_subgraph()
            next_req_id = self._launch_chained_branch_gen(
                combined_prefix=display_text,
                turn_id=tid,
            )
            log_event(
                "INFER/BRANCH",
                "voice.lock matched spoken branch",
                branch_id=align_upd.voice_locked_branch_id,
                epoch=epoch,
                next_req=next_req_id,
            )
            await self.ws_server.send_json(
                {
                    "type": "voice.lock",
                    "payload": {
                        "turn_epoch": epoch,
                        "branch_id": align_upd.voice_locked_branch_id,
                        "text": align_upd.voice_locked_text,
                        "prefix": align_upd.committed_prefix,
                        "display_script": display_text,
                        "consumed_words": align_upd.consumed_words,
                        "next_request_id": next_req_id,
                        "turn_complete": False,
                    },
                }
            )
        elif align_upd.off_script:
            await self.ws_server.send_json(
                {
                    "type": "off.script",
                    "payload": {
                        "turn_epoch": epoch,
                        "text": display_text,
                    },
                }
            )
        elif align_upd.on_script_recovered:
            await self.ws_server.send_json(
                {
                    "type": "on.script",
                    "payload": {
                        "turn_epoch": epoch,
                        "text": display_text,
                    },
                }
            )

    async def _on_stt_degraded(self, degraded: bool, reason_code: str) -> None:
        if not hasattr(self.stt, "get_engine_status"):
            self.event_bus.emit(
                "stt.engine_status",
                {
                    "role": "user",
                    "engine": self._user_stt_engine_name(),
                    "deepgram_params": None,
                    "connected": self.stt.is_connected,
                    "reconnect_count": 0,
                    "mttr_ms": 0.0,
                    "degraded_reason": reason_code if degraded else None,
                },
            )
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
            self._ensure_inspector_session()
            tid = self._current_turn_id
            speech_ms = float(getattr(ev, "speech_ms", 0.0) or 0.0)
            is_backchannel = is_partner_backchannel(ev.text, speech_ms)
            self.event_bus.emit(
                "stt.partner_final",
                {
                    "turn_id": tid,
                    "speaker": "Partner",
                    "text_en": ev.text,
                    "speech_ms": round(speech_ms, 1),
                    "is_backchannel": is_backchannel,
                },
                turn_id=tid,
            )
            decision = self.turn_classifier.update(
                now_ms=self._now_ms(),
                partner_text=ev.text,
                partner_speaking_ms=speech_ms,
                turn_id=tid,
            )
            if is_backchannel:
                # Short acknowledgement ("yeah", "mm-hmm", "okay"): keep active cue cards & user turn intact
                self.event_bus.emit(
                    "gate.decision",
                    {
                        "turn_id": tid,
                        "gate_type": "partner_input",
                        "decision": "BACKCHANNEL_IGNORED",
                        "detail": f"speech_ms={round(speech_ms, 1)}",
                    },
                    turn_id=tid,
                )
                log_event(
                    "STREAM/CC",
                    "partner backchannel ignored (cue cards preserved)",
                    text=ev.text[:40],
                    speech_ms=round(speech_ms, 1),
                )
            else:
                if decision.should_commit_turn:
                    self.event_bus.emit(
                        "gate.decision",
                        {
                            "turn_id": tid,
                            "gate_type": "partner_input",
                            "decision": "TAKEOVER",
                            "detail": f"speech_ms={round(speech_ms, 1)}",
                        },
                        turn_id=tid,
                    )
                    self._handle_classifier_turn_commit(decision)
                    tid = self._current_turn_id
                self._record_hotword_hits(ev.text, tid)
                context_hints = self.context.retrieve_context_hints(ev.text, max_hints=2)
                self.context.add_opponent_turn(ev.text)
                self._update_stage(partner_text=ev.text, turn_id=tid)
                self.recorder.record_opponent(ev.text)
                self._maybe_schedule_digest()
                if context_hints:
                    log_event(
                        "STREAM/CC",
                        "context hints matched opponent turn",
                        hints=[h["label"] for h in context_hints],
                    )
                self.translator.schedule_translate(ev.text, turn_id=tid)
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
        decision = self.turn_classifier.update(
            now_ms=now_mono * 1000.0,
            pcm_bytes=pcm_bytes,
            turn_id=self._current_turn_id,
        )
        if decision.state == TurnState.SPEAKING and decision.reason == "mic_speech_active":
            self._user_turn_speech_ms += (len(pcm_bytes) / 2.0) * 1000.0 / 16000.0
            if (now_mono - self._user_mic_last_ts) >= self._loopback_duck_sec:
                self.opponent_stt.suppress_current_utterance()
                self.translator.cancel_active()
            self._user_mic_last_ts = now_mono
            self._ensure_turn_ticker()
        elif decision.should_commit_turn:
            self._handle_classifier_turn_commit(decision)
        self._emit_audio_meter_sample(decision, now_mono)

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
        shared_head, _ = self.context.build_shared_head(
            spoken_prefix, turn_id=self._current_turn_id, emit_retrieval=False
        )
        self.branch_engine.set_turn_id(self._current_turn_id)
        self.branch_engine.schedule_background_prefill(shared_head)

    async def _ingest_meeting_context(
        self,
        *,
        notes: str = "",
        summary: str = "",
        vocab: Any = None,
        overlay: Any = None,
        has_summary_field: bool = False,
        source: str = "manual_notes",
    ) -> dict[str, Any]:
        """Shared ingestion pipeline for `context.set` and `github.fetch` (Step 1 GraphRAG)."""
        self._ensure_inspector_session()
        if notes:
            self.event_bus.emit(
                "prep.ingested",
                {
                    "source": source,
                    "total_chars": len(notes),
                    "sent_to_gemini_chars": min(len(notes), MAX_DOC_CHARS_FOR_GEMINI),
                    "truncated_for_gemini": len(notes) > MAX_DOC_CHARS_FOR_GEMINI,
                },
            )
        chunks_indexed = self.context.ingest_document(notes) if notes else 0
        graph = await self.graph_builder.build(notes) if notes else None
        graph_nodes = self.context.set_knowledge_graph(graph) if graph is not None else 0
        if graph is not None and self.event_bus.enabled:
            self.event_bus.emit(
                "graph.built",
                {
                    "builder": graph.builder,
                    "fallback_reason": self.graph_builder.last_fallback_reason,
                    "build_ms": self.graph_builder.last_build_ms,
                    "embed_ms": self.context.graph_embed_ms,
                    "embed_backend": self.context.graph_embed_backend,
                    "graph": graph.to_dict(),
                    "sanitization_report": self.graph_builder.last_sanitization_report,
                },
            )

        gemini_project_summary = ""
        if graph is not None and graph.builder == "gemini":
            for node in graph.nodes:
                if node.node_type in {"subject", "project"} and node.summary.strip():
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
            if isinstance(self.stt, GeminiLiveSttProxy):
                # Gemini Live supports up to 1,000 custom_vocabulary terms — prioritize top keyterms first
                merged_gemini_vocab = list(stt_keyterms)
                seen_g = {t.lower() for t in merged_gemini_vocab}
                for term in graph.all_terms:
                    if term.lower() not in seen_g:
                        merged_gemini_vocab.append(term)
                        seen_g.add(term.lower())
                    if len(merged_gemini_vocab) >= 1000:
                        break
                stt_vocab = merged_gemini_vocab if merged_gemini_vocab else kept_vocab
            else:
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

        if graph is not None and graph_nodes > 0:
            hw_payload = graph.resolve_hotwords_audit(stt_max=25, pinned_max=15)
            if raw_vocab is not None:
                hw_payload["deepgram_keyterms"] = list(stt_vocab[:25])
                hw_payload["pinned_terms"] = list(kept_vocab[:15])
        else:
            hw_payload = {
                "all_terms": list(kept_vocab),
                "deepgram_keyterms": list(stt_vocab[:25]),
                "pinned_terms": list(kept_vocab[:15]),
                "filtered_out": [],
                "scores": {},
            }
        self._hotword_all_terms = list(hw_payload.get("all_terms") or [])
        self._hotword_deepgram_set = {t.lower() for t in hw_payload.get("deepgram_keyterms") or []}
        self._hotword_pinned_set = {t.lower() for t in hw_payload.get("pinned_terms") or []}
        if self.event_bus.enabled:
            self.event_bus.emit("hotwords.resolved", hw_payload)
            self.context.emit_memory_snapshot(turn_id=self._current_turn_id)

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
        ingested = await self._ingest_meeting_context(notes=combined_notes, source="github")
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
        self._hotword_all_terms = list(kept_vocab)
        self._hotword_deepgram_set = {t.lower() for t in stt_vocab[:25]}
        self._hotword_pinned_set = {t.lower() for t in kept_vocab[:15]}
        if self.event_bus.enabled:
            self._ensure_inspector_session()
            self.event_bus.emit(
                "hotwords.resolved",
                {
                    "all_terms": list(kept_vocab),
                    "deepgram_keyterms": list(stt_vocab[:25]),
                    "pinned_terms": list(kept_vocab[:15]),
                    "filtered_out": [],
                    "scores": {},
                },
            )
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
        self._turn_epoch = self.aligner.reset_turn()
        self._last_classifier_committed_text = ""
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self.context.set_active_user_utterance("")
        text = str(envelope.payload.get("text") or "").strip()
        if text:
            self._ensure_inspector_session()
            tid = self._current_turn_id
            self.event_bus.emit(
                "stt.partner_final",
                {
                    "turn_id": tid,
                    "speaker": "Partner",
                    "text_en": text,
                    "speech_ms": 0.0,
                    "is_backchannel": is_partner_backchannel(text),
                },
                turn_id=tid,
            )
            self._record_hotword_hits(text, tid)
        self.context.add_opponent_turn(text)
        if text:
            self._update_stage(partner_text=text, turn_id=self._current_turn_id)
        self._maybe_schedule_digest()
        log_event(
            "STREAM/CC",
            "opponent caption committed",
            window_tokens=self.context.window_tokens,
            text=text,
        )
        self._schedule_prefill_if_sidecar_ready("")

    async def _ws_turn_user_delta(self, envelope: ClientEnvelope) -> None:
        # Barge-in: cancel in-flight pause-trigger generation, EXCEPT when we are actively
        # pre-generating chained follow-up branches while the user reads their locked branch!
        keep_chained = (
            self._pause_task_is_chained
            and self._pause_task is not None
            and not self._pause_task.done()
            and self.aligner.locked_branch_id is not None
        )
        if not keep_chained:
            await self._cancel_pause_task()
        raw_spoken = str(envelope.payload.get("spoken_prefix") or "")
        clean_spoken = strip_fillers(raw_spoken)
        if raw_spoken.strip():
            self._ensure_inspector_session()
            tid = self._current_turn_id
            self._user_turn_revisions += 1
            self.event_bus.emit(
                "stt.user_interim",
                {
                    "turn_id": tid,
                    "raw_text": raw_spoken.strip(),
                    "clean_text": clean_spoken,
                    "stripped_fillers": extract_fillers(raw_spoken),
                    "revision_index": self._user_turn_revisions,
                    "elapsed_turn_ms": 0.0,
                },
                turn_id=tid,
            )
        self.context.set_active_user_utterance(clean_spoken)
        self._schedule_prefill_if_sidecar_ready(clean_spoken)

    async def _ws_turn_end(self, envelope: ClientEnvelope) -> None:
        await self._cancel_pause_task()
        await self._cancel_turn_ticker_task()
        await self.stt.flush_turn_end()
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self.turn_classifier.reset()
        self._turn_epoch = self.aligner.reset_turn()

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
        tid = self._current_turn_id
        if already_committed:
            evicted = self.context.evict_if_needed(turn_id=tid)
        else:
            if committed_text:
                self.context.mark_spoken_covered(committed_text, is_turn_end=True, turn_id=tid)
                self.recorder.record_user_turn(committed_text)
                self._emit_branch_adoption(committed_text, tid)
            evicted = self.context.commit_user_turn(
                str(final_text) if final_text is not None else None,
                turn_id=tid,
            )
            self._update_stage(
                partner_text=self.context.latest_opponent_turn(),
                user_text=committed_text,
                turn_id=tid,
            )
            self._current_turn_id += 1
            self._reset_inspector_turn_tracking()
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
        self._ensure_inspector_session()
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
        self._ensure_inspector_session()
        tid = self._current_turn_id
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
            self._deferred_pause_req = (request_id, envelope.seq)
            self.event_bus.emit(
                "gate.decision",
                {
                    "turn_id": tid,
                    "gate_type": "pause_trigger",
                    "decision": "DEFERRED_STILL_SPEAKING",
                    "detail": f"request_id={request_id}, prefix_chars={len(clean_spoken)}",
                },
                turn_id=tid,
            )
            log_event(
                "INFER/BRANCH",
                "pause.trigger deferred (user actively speaking mid-word)",
                req=request_id,
                prefix_chars=len(clean_spoken),
            )
            return

        self._deferred_pause_req = None

        self.event_bus.emit(
            "gate.decision",
            {
                "turn_id": tid,
                "gate_type": "pause_trigger",
                "decision": "ACCEPTED",
                "detail": f"request_id={request_id}, prefix_chars={len(clean_spoken)}",
            },
            turn_id=tid,
        )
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
        shared_head, _ = self.context.build_shared_head(
            clean_spoken, turn_id=tid, emit_retrieval=False
        )
        gen_seq = self._pause_gen_seq
        self._pause_task = asyncio.create_task(
            self._run_pause_task(
                gen_seq=gen_seq,
                seq=envelope.seq,
                request_id=request_id,
                prompt=shared_head,
                spoken=clean_spoken,
                turn_id=tid,
                silence_wait_ms=self.turn_classifier.last_silence_ms,
            ),
            name=f"ws-pause-{request_id}",
        )

    async def _ws_branch_lock(self, envelope: ClientEnvelope) -> None:
        """Record manual `1/2/3` cue highlight without stitching into STT or auto-chaining."""
        payload = envelope.payload
        abort_ms = await self._cancel_pause_task()
        locked_text = str(payload.get("text") or "").strip()
        branch_id_raw = payload.get("branch_id")
        next_req_id: str | None = None
        if isinstance(branch_id_raw, int) and locked_text:
            base_prefix = self.context.active_user_utterance.strip()
            self._turn_epoch = self.aligner.lock_branch_manual(
                branch_id_raw,
                locked_text,
                base_prefix,
            )
            self._last_locked_branch_id = branch_id_raw
            self.context.mark_spoken_covered(
                locked_text, is_turn_end=False, turn_id=self._current_turn_id
            )
            self.context.unfreeze_subgraph()
            combined = f"{base_prefix} {locked_text}".strip() if base_prefix else locked_text
            next_req_id = self._launch_chained_branch_gen(
                combined_prefix=combined,
                turn_id=self._current_turn_id,
            )
            self.recorder.record_lock(
                branch_id=branch_id_raw,
                text=locked_text,
                source="key/click",
            )
            self.event_bus.emit(
                "branch.locked",
                {
                    "turn_id": self._current_turn_id,
                    "branch_id": branch_id_raw,
                    "source": "key/click",
                    "text": locked_text,
                },
                turn_id=self._current_turn_id,
            )
        log_event(
            "INFER/BRANCH",
            "cue highlighted (manual 1/2/3)",
            branch_id=branch_id_raw,
            epoch=self._turn_epoch,
            abort_ms=abort_ms,
            next_req=next_req_id,
        )
        await self.ws_server.send_json(
            {
                "type": "branch.locked",
                "seq": envelope.seq,
                "payload": {
                    "branch_id": branch_id_raw,
                    "turn_epoch": self._turn_epoch,
                    "abort_ms": abort_ms,
                    "next_request_id": next_req_id,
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
        await self._cancel_branch_translate_task()
        self._deferred_pause_req = None
        await self._cancel_digest_task()
        await self._cancel_turn_ticker_task()
        await self.stt.flush_turn_end()
        self.stt.reset_turn_snapshot(suppress_until_audio=True)
        self.opponent_stt.suppress_current_utterance()
        self.translator.cancel_active()
        self.recorder.reset()
        self._last_classifier_committed_text = ""
        self.turn_classifier.reset()
        self.stage_router.reset()
        self._turn_epoch = self.aligner.reset_turn()
        self.context.clear_dialogue()
        self._current_turn_id = 1
        self._reset_inspector_turn_tracking()
        self._schedule_prefill_if_sidecar_ready("")
        log_event("SESSION", "dialogue reset (notes, graph & vocab preserved)")

    async def _ws_session_end(self, envelope: ClientEnvelope) -> None:
        wipe_ms = await self._teardown_session()
        await self.ws_server.send_json(
            {"type": "session.wiped", "seq": envelope.seq, "payload": {"wipe_ms": wipe_ms}}
        )

    async def start(self, *, enable_sidecar: bool = True) -> str:
        """Start sidecar (optional), Inspector HTTP/WS server, and loopback WS server; return pairing code."""
        if enable_sidecar:
            await self.sidecar.start(start_watchdog=True)
        try:
            await self.ws_server.start()
        except Exception:
            if enable_sidecar:
                await self.sidecar.stop()
            raise
        if self.inspector_server is not None:
            try:
                await self.inspector_server.start()
            except OSError as exc:
                log_event(
                    "INSPECTOR/HTTP",
                    "failed to bind inspector port (continuing without inspector)",
                    port=self.config.inspector_port,
                    err=str(exc)[:140],
                )
        if self.event_bus.enabled:
            if hasattr(self.stt, "get_engine_status"):
                self.event_bus.emit("stt.engine_status", self.stt.get_engine_status())
            self.event_bus.emit("stt.engine_status", self.opponent_stt.get_engine_status())
        return self.auth.generate_pairing_code()

    def _launch_proactive_starters(self, opponent_text: str) -> str | None:
        """Proactively generate 1-3 opening answer branches right after opponent asks a question."""
        if self.sidecar.pid is None:
            return None
        tid = self._current_turn_id
        self._kv_dirty = True
        self._pause_gen_seq += 1
        gen_seq = self._pause_gen_seq
        request_id = f"proactive-{int(time.time() * 1000)}-{gen_seq}"
        shared_head, _ = self.context.build_shared_head("", turn_id=tid, emit_retrieval=False)
        log_event(
            "INFER/BRANCH",
            "proactive starter triggered after opponent question",
            req=request_id,
            opponent=opponent_text[:90],
        )
        self._pause_task_is_chained = False
        self._pause_task = asyncio.create_task(
            self._run_pause_task(
                gen_seq=gen_seq,
                seq=None,
                request_id=request_id,
                prompt=shared_head,
                spoken="",
                proactive=True,
                turn_id=tid,
                silence_wait_ms=0.0,
            ),
            name=f"ws-proactive-{request_id}",
        )
        return request_id

    def _launch_chained_branch_gen(
        self,
        *,
        combined_prefix: str,
        turn_id: int | None = None,
    ) -> str | None:
        """Silently pre-generate follow-up branches right after a manual or voice branch lock."""
        if self.sidecar.pid is None or not combined_prefix.strip():
            return None
        tid = turn_id if turn_id is not None else self._current_turn_id
        self._kv_dirty = True
        self._pause_gen_seq += 1
        gen_seq = self._pause_gen_seq
        request_id = f"chain-{int(time.time() * 1000)}-{gen_seq}"
        shared_head, _ = self.context.build_shared_head(
            combined_prefix,
            turn_id=tid,
            emit_retrieval=False,
            stage=self.stage_router.stage,
        )
        log_event(
            "INFER/BRANCH",
            "chained follow-up branches scheduled after lock",
            req=request_id,
            prefix_chars=len(combined_prefix),
        )
        self._pause_task_is_chained = True
        self._pause_task = asyncio.create_task(
            self._run_pause_task(
                gen_seq=gen_seq,
                seq=None,
                request_id=request_id,
                prompt=shared_head,
                spoken=combined_prefix,
                proactive=False,
                chained=True,
                turn_id=tid,
                silence_wait_ms=0.0,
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
        proactive: bool = False,
        chained: bool = False,
        turn_id: int | None = None,
        silence_wait_ms: float = 0.0,
    ) -> None:
        t_start = time.perf_counter()
        first_partial_logged = False
        tid = turn_id if turn_id is not None else self._current_turn_id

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
                spoken,
                num_slots=self.config.llama_parallel_slots,
                turn_id=tid,
                stage=self.stage_router.stage,
            )
            stage_dec = self._update_stage(
                partner_text=self.context.latest_opponent_turn(),
                user_text=spoken,
                node_type=(
                    self.context.last_subgraph.seed_node_type
                    if self.context.last_subgraph is not None
                    else None
                ),
                turn_id=tid,
            )
            if slot_prompts and stage_dec.changed:
                # Rebuild compact slot tails with the newly entered stage (shared_head stays frozen)
                slot_prompts = self.context.build_intent_branch_prompts(
                    spoken,
                    num_slots=self.config.llama_parallel_slots,
                    turn_id=tid,
                    stage=self.stage_router.stage,
                    emit_silence_event=False,
                    emit_retrieval=False,
                )
            result = await self.branch_engine.generate_branches(
                request_id=request_id,
                prompt=prompt,
                spoken_prefix=spoken,
                last_user_turn=self.context.latest_user_turn(),
                recently_offered_branches=list(self._turn_offered_branch_texts) if chained else None,
                slot_prompts=slot_prompts,
                on_partial=_relay_partial,
                turn_id=tid,
                kind="proactive" if proactive else ("chained" if chained else "pause"),
                waterfall_prefix={
                    "silence_wait_ms": silence_wait_ms,
                    "retrieval_ms": self.context.last_retrieval_ms,
                },
            )
            if not result.cancelled and gen_seq == self._pause_gen_seq:
                if result.branches:
                    self._last_turn_branches = [b.to_dict() for b in result.branches]
                    for b in result.branches:
                        if b.en:
                            self._turn_offered_branch_texts.append(b.en)
                    if len(self._turn_offered_branch_texts) > 12:
                        self._turn_offered_branch_texts = self._turn_offered_branch_texts[-12:]
                    self.aligner.set_offered_branches(
                        [(b.id, b.en) for b in result.branches],
                        spoken,
                        preserve_lock=chained,
                    )
                    self.recorder.record_branches(
                        mode=result.mode,
                        total_ms=result.total_ms,
                        branches=[
                            (b.id, b.en, b.is_ending, b.intent_label)
                            for b in result.branches
                        ],
                        proactive=proactive,
                        chained=chained,
                        spoken_prefix=spoken,
                    )
                elif getattr(result, "abstained", False):
                    self._last_turn_branches.clear()
                    log_event(
                        "INFER/BRANCH",
                        "abstained via Pure Silence Gate (0 branches)",
                        req=request_id,
                        stage=self.stage_router.stage,
                    )
                payload_dict = result.to_dict()
                payload_dict["chained"] = chained
                payload_dict["proactive"] = proactive
                payload_dict["stage"] = self.stage_router.stage
                await self.ws_server.send_json(
                    {
                        "type": "branch.result",
                        "seq": seq,
                        "payload": payload_dict,
                    }
                )
                if result.branches:
                    self._schedule_branch_translations(
                        request_id=request_id,
                        branches=[(b.id, b.en) for b in result.branches],
                        chained=chained,
                        turn_id=tid,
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
        await self._cancel_branch_translate_task()
        self._deferred_pause_req = None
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
        self.stage_router.reset()
        self._turn_epoch = self.aligner.reset_turn()
        self.branch_engine.reset_state()
        self.context.wipe()
        await self.ws_server.stop()
        await self.sidecar.stop()
        if self.inspector_server is not None:
            await self.inspector_server.stop()
        await self.event_bus.aclose()

    async def run_forever(self, *, enable_sidecar: bool = True) -> None:
        await self.start(enable_sidecar=enable_sidecar)
        inspector_note = (
            f" | Inspector: {self.inspector_url}"
            if self.inspector_server is not None and self.inspector_server.bound_port is not None
            else ""
        )
        print(
            f"[Fluencieer] Local Server ready on ws://{self.config.ws_host}:{self.ws_server.bound_port} "
            f"(auto-connect enabled){inspector_note}",
            flush=True,
        )
        await self._stop_event.wait()
        await self.stop()

    def request_stop(self) -> None:
        self._stop_event.set()


if __name__ == "__main__":
    sys.exit(cli_main())
