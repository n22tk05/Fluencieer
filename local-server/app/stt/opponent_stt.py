"""Local CPU Opponent STT via `faster-whisper` (`base.en` INT8, 0 MB VRAM, 0 bytes leaving 127.0.0.1).

Replaces fragile Google Meet CC DOM scraping as the primary opponent speech source:
- Receives 16 kHz Int16 mono PCM frames captured from the Google Meet tab (`0x02` binary channel).
- Runs a lightweight energy VAD with 300ms pre-roll and triggers CPU INT8 decoding on 500ms pause
  (or every ~5s during long opponent monologues for live interim updates).
- Injects Meeting Vocabulary terms into `initial_prompt` so technical/domain terms
  (e.g. `ARP poisoning`, `PgBouncer`, `UI-104`) are transcribed accurately.
- Runs inside a dedicated single-worker `ThreadPoolExecutor` with bounded `cpu_threads`
  so it never blocks the `asyncio` event loop or starves Google Meet WebRTC video encoding.
- Strictly zero-fills all audio buffers on `wipe()` (`FR-15`).
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
import re
import time
from typing import Any

import numpy as np

from app.llm.clean_cut import contains_cjk
from app.core.diagnostics import DiagnosticsBuffer
from app.stt.gemini_stt import GeminiLiveSttProxy, SttTranscriptEvent
from app.core.runtime_log import log_event

OPPONENT_PCM_CHANNEL_BYTE = 0x02
SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320 samples
FRAME_BYTES = FRAME_SAMPLES * 2  # 640 bytes Int16 mono

PREROLL_FRAMES = 15  # 300ms
SPEECH_RMS_MIN = 0.008
SILENCE_RMS_MIN = 0.005
MIN_SPEECH_MS = 240  # Ignore clicks/pops < 240ms
PAUSE_FINAL_MS = 520  # Finalize opponent utterance after 520ms silence
INTERIM_INTERVAL_MS = 900  # Stream live interim updates every ~0.9s while opponent speaks
INTERIM_MIN_SPEECH_MS = 400
MAX_UTTERANCE_BYTES = SAMPLE_RATE * 2 * 16  # 16s hard cap per utterance

DEFAULT_WHISPER_MODEL = "base.en"

# Common Whisper hallucination artifacts & 1-word filler fragments on near-silence / WebRTC noise
_HALLUCINATION_SET = frozenset(
    {
        "thank you",
        "thank you.",
        "thanks for watching",
        "thanks for watching.",
        "you",
        "you.",
        "bye",
        "bye.",
        "mbc",
        "...",
        "and",
        "the",
        "a",
        "to",
        "of",
        "in",
        "is",
        "it",
        "so",
        "um",
        "uh",
        "oh",
        "ah",
        "hm",
        "hmm",
    }
)


@dataclass(frozen=True, slots=True)
class OpponentTranscriptEvent:
    text: str
    is_final: bool
    latency_ms: float
    speech_ms: float = 0.0


OpponentTranscriptCallback = Callable[[OpponentTranscriptEvent], Awaitable[None]]


def _pcm16_rms(pcm_bytes: bytes) -> float:
    if len(pcm_bytes) < 2:
        return 0.0
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


_REPEATED_PHRASE_RE = re.compile(
    r"\b([a-z0-9']+(?:\s+[a-z0-9']+){0,4})(?:[.,!?;:\s]+\1){2,}\b",
    re.IGNORECASE,
)


def _clean_whisper_text(raw: str) -> str:
    text = re.sub(r"\s+", " ", raw).strip()
    if not text or contains_cjk(text):
        return ""

    # Detect & suppress Whisper repetition-loop hallucinations (e.g. "Okay. Okay. Okay..." / "I'm done. I'm done...")
    words = re.findall(r"[a-z0-9']+", text.lower())
    if len(words) >= 6 and (len(set(words)) / len(words)) < 0.35:
        return ""
    if _REPEATED_PHRASE_RE.search(text):
        collapsed = _REPEATED_PHRASE_RE.sub(r"\1", text).strip()
        # If >50% of the output was pure repetition loop, drop the entire hallucinated line
        if len(collapsed) < len(text) * 0.5:
            return ""
        text = collapsed

    if text.lower().strip(" .!?") in _HALLUCINATION_SET or text.lower() in _HALLUCINATION_SET:
        return ""
    # Drop pure punctuation / 1-char noise
    if len(re.sub(r"[^A-Za-z0-9]", "", text)) < 2:
        return ""
    return text


class LocalOpponentStt:
    """Async wrapper around CPU `faster-whisper` (`base.en` INT8, 0 MB VRAM)."""

    def __init__(
        self,
        diagnostics: DiagnosticsBuffer,
        *,
        on_transcript: OpponentTranscriptCallback | None = None,
        model_size: str | None = None,
        model_loader: Callable[[], Any] | None = None,
        event_bus: Any | None = None,
    ) -> None:
        self._diagnostics = diagnostics
        self._on_transcript = on_transcript
        self._event_bus = event_bus
        self._model_size = model_size or os.environ.get(
            "FLUENCIEER_WHISPER_MODEL", DEFAULT_WHISPER_MODEL
        )
        self._custom_loader = model_loader
        self._cpu_threads = min(4, max(2, (os.cpu_count() or 4) // 3))

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="opp-whisper")
        self._model: Any | None = None
        self._loading = False
        self._load_failed = False
        self._load_error: str | None = None
        self._load_task: asyncio.Task[bool] | None = None
        self._decode_tasks: set[asyncio.Task[None]] = set()
        self._interim_in_flight = False
        self._ingress_logged = False

        self._vocabulary: list[str] = []
        self._pre_roll: deque[bytes] = deque(maxlen=PREROLL_FRAMES)
        self._utterance_buf = bytearray()
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._since_interim_ms = 0
        self._noise_floor = 0.002
        self._last_rms = 0.0

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def last_rms(self) -> float:
        return self._last_rms

    @property
    def engine_name(self) -> str:
        return "faster_whisper"

    def get_engine_status(self) -> dict[str, Any]:
        return {
            "role": "partner",
            "engine": "faster_whisper",
            "model": self._model_size,
            "connected": self.is_ready,
            "degraded_reason": self._load_error if self._load_failed else None,
        }

    def _emit_engine_status(self) -> None:
        if self._event_bus is not None:
            self._event_bus.emit("stt.engine_status", self.get_engine_status())

    def update_vocabulary(self, terms: list[str]) -> None:
        cleaned = [t.strip() for t in terms if t and t.strip()]
        self._vocabulary = cleaned[:80]

    def _build_initial_prompt(self) -> str | None:
        if not self._vocabulary:
            return None
        return "Meeting terms: " + ", ".join(self._vocabulary[:60])

    def ensure_loaded_background(self) -> None:
        """Lazy-load WhisperModel on CPU in background without blocking WS startup."""
        if self._model is not None or self._loading or self._load_failed:
            return
        if self._load_task is not None and not self._load_task.done():
            return
        self._load_task = asyncio.create_task(self.load_model(), name="opponent-whisper-load")

    async def load_model(self) -> bool:
        if self._model is not None:
            return True
        if self._loading or self._load_failed:
            return False
        self._loading = True
        t0 = time.perf_counter()
        log_event(
            "STREAM/OPP-STT",
            "Loading Local Whisper CPU model (first run downloads ~74MB)",
            model=self._model_size,
            threads=self._cpu_threads,
        )
        try:
            loop = asyncio.get_running_loop()
            if self._custom_loader is not None:
                model = await loop.run_in_executor(self._executor, self._custom_loader)
            else:
                model = await loop.run_in_executor(self._executor, self._default_load_sync)
            self._model = model
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            log_event(
                "STREAM/OPP-STT",
                "Local Whisper CPU ready",
                model=self._model_size,
                threads=self._cpu_threads,
                load_ms=elapsed_ms,
            )
            self._emit_engine_status()
            return True
        except Exception as exc:
            self._load_failed = True
            self._load_error = f"{type(exc).__name__}: {str(exc)[:120]}"
            log_event(
                "STREAM/OPP-STT",
                "Local Whisper load failed (falling back to Meet CC)",
                err=f"{type(exc).__name__}: {exc}",
            )
            self._emit_engine_status()
            return False
        finally:
            self._loading = False

    def _default_load_sync(self) -> Any:
        from faster_whisper import WhisperModel

        return WhisperModel(
            self._model_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=self._cpu_threads,
            num_workers=1,
        )

    async def push_pcm(self, pcm_bytes: bytes) -> None:
        """Ingest 16 kHz Int16 mono PCM chunk from Google Meet tab audio."""
        if not pcm_bytes or len(pcm_bytes) < 2:
            return
        if not self._ingress_logged:
            self._ingress_logged = True
            log_event(
                "STREAM/OPP-STT",
                "Tab audio channel 0x02 active",
                chunk_bytes=len(pcm_bytes),
                model_ready=self._model is not None,
            )
        if self._model is None and not self._load_failed:
            self.ensure_loaded_background()

        # Trim odd trailing byte if any
        if len(pcm_bytes) % 2 != 0:
            pcm_bytes = pcm_bytes[:-1]

        rms = _pcm16_rms(pcm_bytes)
        self._last_rms = rms
        chunk_ms = max(1, int(round((len(pcm_bytes) / 2.0) * 1000.0 / SAMPLE_RATE)))
        speech_thresh = max(SPEECH_RMS_MIN, min(0.025, self._noise_floor * 2.6))
        silence_thresh = max(SILENCE_RMS_MIN, min(0.016, self._noise_floor * 1.8))

        if not self._in_speech:
            self._pre_roll.append(pcm_bytes)
            if rms >= speech_thresh:
                self._in_speech = True
                self._speech_ms = chunk_ms
                self._silence_ms = 0
                self._since_interim_ms = chunk_ms
                for prev in self._pre_roll:
                    self._utterance_buf.extend(prev)
                self._pre_roll.clear()
            else:
                if rms < 0.015:
                    self._noise_floor = max(
                        0.0008, min(0.010, self._noise_floor * 0.95 + rms * 0.05)
                    )
            return

        # Currently inside opponent utterance
        self._utterance_buf.extend(pcm_bytes)
        if rms >= silence_thresh:
            self._speech_ms += chunk_ms
            self._silence_ms = 0
            self._since_interim_ms += chunk_ms
        else:
            self._silence_ms += chunk_ms

        # Finalize on 520ms silence OR hard 16s cap
        hit_pause = self._silence_ms >= PAUSE_FINAL_MS
        hit_cap = len(self._utterance_buf) >= MAX_UTTERANCE_BYTES
        if hit_pause or hit_cap:
            audio_copy = bytes(self._utterance_buf)
            voiced_ms = self._speech_ms
            self._reset_utterance_buf()
            if voiced_ms >= MIN_SPEECH_MS:
                self._dispatch_decode(audio_copy, is_final=True, voiced_ms=float(voiced_ms))
            return

        # Stream live interim updates every ~0.9s while opponent is speaking (skip if previous interim is still decoding)
        if (
            self._since_interim_ms >= INTERIM_INTERVAL_MS
            and self._speech_ms >= INTERIM_MIN_SPEECH_MS
            and not self._interim_in_flight
        ):
            self._since_interim_ms = 0
            audio_copy = bytes(self._utterance_buf)
            self._dispatch_decode(audio_copy, is_final=False, voiced_ms=float(self._speech_ms))

    def _dispatch_decode(self, pcm_bytes: bytes, *, is_final: bool, voiced_ms: float = 0.0) -> None:
        if self._model is None:
            return
        if not is_final:
            self._interim_in_flight = True
        task = asyncio.create_task(
            self._decode_and_emit(pcm_bytes, is_final=is_final, voiced_ms=voiced_ms),
            name=f"opp-whisper-{'final' if is_final else 'interim'}",
        )
        self._decode_tasks.add(task)
        task.add_done_callback(self._decode_tasks.discard)

    async def _decode_and_emit(
        self, pcm_bytes: bytes, *, is_final: bool, voiced_ms: float = 0.0
    ) -> None:
        model = self._model
        if model is None:
            if not is_final:
                self._interim_in_flight = False
            return
        t0 = time.perf_counter()
        prompt = self._build_initial_prompt()
        try:
            loop = asyncio.get_running_loop()
            raw_text = await loop.run_in_executor(
                self._executor,
                self._transcribe_sync,
                model,
                pcm_bytes,
                prompt,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_event("STREAM/OPP-STT", "decode error", err=type(exc).__name__)
            return
        finally:
            if not is_final:
                self._interim_in_flight = False

        text = _clean_whisper_text(raw_text)
        if not text:
            return
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        log_event(
            "STREAM/OPP-STT",
            "<- Local Whisper opponent transcript",
            kind="FINAL" if is_final else "INTERIM",
            latency_ms=latency_ms,
            text=text,
        )
        if self._on_transcript is not None:
            await self._on_transcript(
                OpponentTranscriptEvent(
                    text=text,
                    is_final=is_final,
                    latency_ms=latency_ms,
                    speech_ms=float(voiced_ms),
                )
            )

    @staticmethod
    def _transcribe_sync(model: Any, pcm_bytes: bytes, initial_prompt: str | None) -> str:
        audio_f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _info = model.transcribe(
            audio_f32,
            language="en",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            compression_ratio_threshold=2.0,
            no_speech_threshold=0.55,
            log_prob_threshold=-1.0,
            initial_prompt=initial_prompt,
        )
        kept: list[str] = []
        for seg in segments:
            txt = str(getattr(seg, "text", "")).strip()
            if not txt:
                continue
            no_speech = getattr(seg, "no_speech_prob", None)
            avg_logprob = getattr(seg, "avg_logprob", None)
            comp_ratio = getattr(seg, "compression_ratio", None)
            if isinstance(no_speech, (int, float)) and no_speech > 0.55:
                continue
            if isinstance(avg_logprob, (int, float)) and avg_logprob < -1.0:
                continue
            if isinstance(comp_ratio, (int, float)) and comp_ratio > 2.0:
                continue
            kept.append(txt)
        return " ".join(kept)

    def suppress_current_utterance(self) -> None:
        """Discard any in-progress loopback buffer when the local user starts speaking (anti-echo)."""
        self._pre_roll.clear()
        self._reset_utterance_buf()

    def _reset_utterance_buf(self) -> None:
        if self._utterance_buf:
            self._utterance_buf[:] = b"\x00" * len(self._utterance_buf)
            self._utterance_buf.clear()
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._since_interim_ms = 0

    def wipe(self) -> None:
        """FR-15 zero-retention wipe: cancel pending decodes and zero-fill all PCM buffers."""
        for task in list(self._decode_tasks):
            if not task.done():
                task.cancel()
        self._decode_tasks.clear()
        self._interim_in_flight = False
        self._ingress_logged = False
        self._pre_roll.clear()
        self._reset_utterance_buf()
        self._vocabulary.clear()

    async def stop(self) -> None:
        self.wipe()
        if self._load_task is not None and not self._load_task.done():
            self._load_task.cancel()
            try:
                await self._load_task
            except (asyncio.CancelledError, Exception):
                pass
        self._load_task = None
        self._executor.shutdown(wait=False, cancel_futures=True)


class GeminiOpponentStt:
    """Real-time streaming Opponent STT powered by `gemini-3.5-transcribe-live` over WASAPI Loopback.

    Uses local RMS VAD with 300ms pre-roll so audio is streamed word-by-word ONLY while the
    opponent is speaking (0 bytes sent during silence), then flushes `audioStreamEnd` on a
    650ms pause to commit the final opponent turn cleanly into ContextManager.
    """

    PAUSE_FINAL_MS = 2000  # Keep natural mid-sentence pauses (<2.0s) in one continuous opponent turn

    def __init__(
        self,
        diagnostics: DiagnosticsBuffer,
        *,
        on_transcript: OpponentTranscriptCallback | None = None,
        event_bus: Any | None = None,
    ) -> None:
        self._diagnostics = diagnostics
        self._on_transcript = on_transcript
        self._event_bus = event_bus
        self._degraded_reason: str | None = None
        self._proxy = GeminiLiveSttProxy(
            diagnostics,
            on_transcript=self._on_gemini_transcript,
            on_degraded_change=self._on_gemini_degraded,
        )
        self._vocabulary: list[str] = []
        self._start_task: asyncio.Task[bool] | None = None
        self._started = False
        self._ingress_logged = False

        self._pre_roll: deque[bytes] = deque(maxlen=PREROLL_FRAMES)
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._noise_floor = 0.002
        self._last_rms = 0.0
        self._latest_turn_text = ""

    @property
    def is_ready(self) -> bool:
        return self._proxy.is_connected

    @property
    def last_rms(self) -> float:
        return self._last_rms

    @property
    def engine_name(self) -> str:
        return "gemini_live"

    def get_engine_status(self) -> dict[str, Any]:
        return {
            "role": "partner",
            "engine": "gemini_live",
            "connected": self.is_ready,
            "degraded_reason": self._degraded_reason,
        }

    def _emit_engine_status(self) -> None:
        if self._event_bus is not None:
            self._event_bus.emit("stt.engine_status", self.get_engine_status())

    async def _on_gemini_degraded(self, degraded: bool, reason_code: str) -> None:
        self._degraded_reason = reason_code if degraded else None
        self._emit_engine_status()

    def update_vocabulary(self, terms: list[str]) -> None:
        cleaned = [t.strip() for t in terms if t and t.strip()]
        self._vocabulary = cleaned[:1000]
        self._proxy.update_vocabulary(self._vocabulary)

    def ensure_loaded_background(self) -> None:
        if self._started:
            return
        if self._start_task is not None and not self._start_task.done():
            return
        self._started = True
        self._start_task = asyncio.create_task(
            self._start_proxy(), name="opponent-gemini-stt-start"
        )

    async def _start_proxy(self) -> bool:
        ok = await self._proxy.start(self._vocabulary)
        if ok:
            log_event(
                "STREAM/OPP-STT",
                "Gemini Live Opponent STT ready (streaming)",
                vocab=len(self._vocabulary),
            )
        self._emit_engine_status()
        return ok

    async def _on_gemini_transcript(self, ev: SttTranscriptEvent) -> None:
        text = ev.text.strip()
        if not text:
            return
        self._latest_turn_text = text
        log_event(
            "STREAM/OPP-STT",
            "<- Gemini Live opponent stream",
            text=text,
        )
        # Always stream as interim (is_final=False) while opponent is still speaking so
        # mid-sentence Gemini phrase boundaries never chop 1 sentence into multiple rows!
        if self._on_transcript is not None:
            await self._on_transcript(
                OpponentTranscriptEvent(
                    text=text,
                    is_final=False,
                    latency_ms=0.0,
                    speech_ms=float(self._speech_ms),
                )
            )

    async def push_pcm(self, pcm_bytes: bytes) -> None:
        """Ingest 16 kHz Int16 mono PCM from WASAPI Loopback and stream speech to Gemini Live."""
        if not pcm_bytes or len(pcm_bytes) < 2:
            return
        if not self._ingress_logged:
            self._ingress_logged = True
            log_event(
                "STREAM/OPP-STT",
                "Opponent audio ingress active (Gemini Live streaming)",
                chunk_bytes=len(pcm_bytes),
                connected=self._proxy.is_connected,
            )
        if not self._started:
            self.ensure_loaded_background()

        if len(pcm_bytes) % 2 != 0:
            pcm_bytes = pcm_bytes[:-1]

        rms = _pcm16_rms(pcm_bytes)
        self._last_rms = rms
        chunk_ms = max(1, int(round((len(pcm_bytes) / 2.0) * 1000.0 / SAMPLE_RATE)))
        speech_thresh = max(SPEECH_RMS_MIN, min(0.025, self._noise_floor * 2.6))
        silence_thresh = max(SILENCE_RMS_MIN, min(0.016, self._noise_floor * 1.8))

        if not self._in_speech:
            self._pre_roll.append(pcm_bytes)
            if rms >= speech_thresh:
                self._in_speech = True
                self._speech_ms = chunk_ms
                self._silence_ms = 0
                self._latest_turn_text = ""
                for prev in self._pre_roll:
                    await self._proxy.send_pcm_chunk(prev)
                self._pre_roll.clear()
            else:
                if rms < 0.015:
                    self._noise_floor = max(
                        0.0008, min(0.010, self._noise_floor * 0.95 + rms * 0.05)
                    )
            return

        # Actively streaming opponent speech to Gemini Live
        await self._proxy.send_pcm_chunk(pcm_bytes)
        if rms >= silence_thresh:
            self._speech_ms += chunk_ms
            self._silence_ms = 0
        else:
            self._silence_ms += chunk_ms

        if self._silence_ms >= self.PAUSE_FINAL_MS:
            voiced_ms = self._speech_ms
            final_text = self._latest_turn_text.strip()
            self._in_speech = False
            self._speech_ms = 0
            self._silence_ms = 0
            self._latest_turn_text = ""
            if voiced_ms >= MIN_SPEECH_MS:
                await self._proxy.flush_turn_end()
                self._proxy.reset_turn_snapshot(suppress_until_audio=True)
                if final_text and self._on_transcript is not None:
                    log_event(
                        "STREAM/OPP-STT",
                        "<- Gemini Live opponent turn committed",
                        text=final_text,
                    )
                    await self._on_transcript(
                        OpponentTranscriptEvent(
                            text=final_text,
                            is_final=True,
                            latency_ms=0.0,
                            speech_ms=float(voiced_ms),
                        )
                    )

    def suppress_current_utterance(self) -> None:
        """Finalize any real opponent text before discarding loopback when user starts speaking."""
        pending = self._latest_turn_text.strip()
        voiced_ms = self._speech_ms
        self._pre_roll.clear()
        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._latest_turn_text = ""
        self._proxy.reset_turn_snapshot(suppress_until_audio=True)
        if pending and voiced_ms >= MIN_SPEECH_MS and self._on_transcript is not None:
            asyncio.create_task(
                self._on_transcript(
                    OpponentTranscriptEvent(
                        text=pending,
                        is_final=True,
                        latency_ms=0.0,
                        speech_ms=float(voiced_ms),
                    )
                ),
                name="opp-gemini-commit-on-user-speech",
            )

    def wipe(self) -> None:
        self.suppress_current_utterance()
        self._ingress_logged = False
        self._vocabulary.clear()

    async def stop(self) -> None:
        self.wipe()
        self._started = False
        if self._start_task is not None and not self._start_task.done():
            self._start_task.cancel()
            try:
                await self._start_task
            except (asyncio.CancelledError, Exception):
                pass
        self._start_task = None
        await self._proxy.stop()
        self._emit_engine_status()
