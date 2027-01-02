"""Compact 3-state Turn Classifier (v1) for Fluencieer Mechanism 3.

Pure-stdlib, CPU-only, 0 MB VRAM classifier that separates:
- **SPEAKING**: User is actively talking (never trigger suggestions).
- **THINKING_PAUSE**: User paused mid-thought (~900ms silence with incomplete clause,
  filler tail, or connector tail). Fires suggestion trigger **once** and holds steady
  until new words arrive (no flicker / premature triggers).
- **TURN_END**: User finished their turn (~1500ms silence on complete clause,
  3500ms lingering pause cap, or substantive partner takeover).

Robustness choices:
- Two-stage (2nd-order) ~100Hz high-pass filter (at 16kHz) + dynamic noise-floor RMS tracking
  so laptop fans / desk rumble do not masquerade as speech.
- Deepgram `filler_words=true` signals are detected here via `has_filler_tail()`
  and stripped via `strip_fillers()` before reaching RAG / LLM prompts.
- Short partner backchannels ("yeah", "mm-hmm", "right", "okay") are ignored so
  cue cards do not get cancelled mid-thought.
- Heavy prosodic features (F0 pitch, periodicity, spectral flux, expected_pause_ms)
  are intentionally deferred until real session logs justify adding them.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from enum import Enum
from typing import Any

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_HPF_CUTOFF_HZ = 100.0

# Timing defaults (milliseconds) — tuned to avoid annoying premature pop-ups.
THINKING_PAUSE_MS = 900.0
COMPLETE_TURN_END_MS = 1500.0
MAX_THINKING_PAUSE_MS = 3500.0
PARTNER_TAKEOVER_MIN_WORDS = 2
PARTNER_TAKEOVER_MIN_MS = 300.0

# Dynamic noise-floor RMS gating (normalized 0.0..1.0 PCM16 amplitude).
MIN_NOISE_FLOOR_RMS = 0.004
SPEECH_SNR_RATIO = 2.8
SPEECH_MIN_RMS = 0.015
NOISE_FLOOR_ALPHA_DOWN = 0.15
NOISE_FLOOR_ALPHA_UP = 0.02

_FILLER_TOKENS: frozenset[str] = frozenset(
    {"um", "uh", "er", "ah", "hmm", "hm", "mm", "uhm", "erm", "umm", "uhh", "eh"}
)
_FILLER_TOKEN_RE = re.compile(
    r"(?:um+|uh+|er+|ah+|hm+|mm+|uhm+|erm+|eh+)",
    re.IGNORECASE,
)
_FILLER_PHRASES_RE = re.compile(
    r"\b(?:um+|uh+|er+|ah+|hm+|mm+|uhm+|erm+|eh+)\b[,.\s]*",
    re.IGNORECASE,
)
_TRAILING_PUNCT_FILLER_RE = re.compile(
    r"\s*[,;][,;\s]*(?:\b(?:um+|uh+|er+|ah+|hm+|mm+|uhm+|erm+|eh+)\b[,;.\s]*)+$",
    re.IGNORECASE,
)
_CONNECTOR_TAILS: frozenset[str] = frozenset(
    {
        "and",
        "but",
        "or",
        "so",
        "because",
        "since",
        "though",
        "although",
        "while",
        "when",
        "where",
        "which",
        "that",
        "who",
        "with",
        "for",
        "to",
        "of",
        "in",
        "on",
        "at",
        "from",
        "about",
        "into",
        "then",
        "also",
        "like",
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "will",
        "would",
        "can",
        "could",
        "should",
        "if",
    }
)
_BACKCHANNEL_PHRASES: frozenset[str] = frozenset(
    {
        "yeah",
        "yes",
        "yep",
        "yup",
        "right",
        "ok",
        "okay",
        "oke",
        "okey",
        "sure",
        "uh huh",
        "uh-huh",
        "mm hmm",
        "mm-hmm",
        "mhm",
        "hmm",
        "got it",
        "got your point",
        "i get your point",
        "i got your point",
        "i see",
        "makes sense",
        "exactly",
        "true",
        "cool",
        "nice",
        "great",
        "alright",
        "understood",
        "fair enough",
        "all good",
        "vâng",
        "dạ",
        "ừ",
        "ờ",
        "ok anh",
        "ok em",
        "ok chị",
        "rồi",
        "hiểu rồi",
    }
)
_BACKCHANNEL_MAX_WORDS: int = max(len(p.split()) for p in _BACKCHANNEL_PHRASES)
_TERMINAL_PUNCT_RE = re.compile(r"[.!?]+[\"')\]]*$")
_WORD_RE = re.compile(r"[a-zA-Z0-9']+")


class TurnState(str, Enum):
    """High-level speaking state of the local user (`Me`)."""

    SPEAKING = "speaking"
    THINKING_PAUSE = "thinking_pause"
    TURN_END = "turn_end"


@dataclass(frozen=True)
class LinguisticSignals:
    """Lightweight tail features extracted from the latest Deepgram transcript."""

    raw_text: str
    clean_text: str
    word_count: int
    has_filler_tail: bool
    has_connector_tail: bool
    has_repetition_tail: bool
    clause_complete: bool


@dataclass(frozen=True)
class TurnDecision:
    """Classifier output for a single update tick."""

    state: TurnState
    silence_ms: float
    rms: float
    noise_floor_rms: float
    should_trigger_suggestions: bool
    should_commit_turn: bool
    reason: str
    signals: LinguisticSignals


def extract_fillers(text: str) -> list[str]:
    """Return all hesitation filler tokens (`um`, `uh`, `er`, ...) found in `text`."""
    if not text:
        return []
    return [w.lower() for w in _WORD_RE.findall(text) if w.lower() in _FILLER_TOKENS]


def strip_fillers(text: str) -> str:
    """Remove hesitation fillers (`um`, `uh`, `er`, ...) before RAG / LLM prompts."""
    if not text:
        return ""
    cleaned = _TRAILING_PUNCT_FILLER_RE.sub("", text)
    cleaned = _FILLER_PHRASES_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _has_filler_tail_with_repetition(raw_words: list[str]) -> tuple[bool, bool]:
    """Detect trailing filler and hesitation word repetition in the tail.

    Returns `(has_filler_tail, has_repetition_tail)`:
    - `has_filler_tail` is True when:
      1. The final word itself is a filler (`"is um"`), OR
      2. A filler appears within the last 3 words AND the next 1-2 words repeat
         either each other (`"um, the the"`) or the word immediately before the
         filler (`"fix, um, fix"`).
    - `has_repetition_tail` is True when the final two words repeat (`"the the"`),
      or a filler-bridged repetition occurred above.
    """
    if not raw_words:
        return False, False

    has_immediate_repeat = len(raw_words) >= 2 and raw_words[-2] == raw_words[-1]

    if raw_words[-1] in _FILLER_TOKENS:
        return True, has_immediate_repeat

    # Inspect up to 2 words after any filler near the end of the utterance.
    tail_len = len(raw_words)
    start_idx = max(0, tail_len - 3)
    for idx in range(tail_len - 2, start_idx - 1, -1):
        if raw_words[idx] not in _FILLER_TOKENS:
            continue
        after = raw_words[idx + 1 : idx + 3]
        repeat_after = len(after) >= 2 and after[0] == after[1]
        repeat_before = idx >= 1 and raw_words[idx - 1] in after
        if repeat_after or repeat_before:
            return True, True

    return False, has_immediate_repeat


def analyze_linguistic_tail(text: str) -> LinguisticSignals:
    """Inspect the trailing words/punctuation of the user's current utterance."""
    raw = (text or "").strip()
    if not raw:
        return LinguisticSignals(
            raw_text="",
            clean_text="",
            word_count=0,
            has_filler_tail=False,
            has_connector_tail=False,
            has_repetition_tail=False,
            clause_complete=False,
        )

    raw_words = [w.lower() for w in _WORD_RE.findall(raw)]
    has_filler_tail, has_repetition_tail = _has_filler_tail_with_repetition(raw_words)

    clean = strip_fillers(raw)
    clean_words = [w.lower() for w in _WORD_RE.findall(clean)]
    has_connector_tail = bool(clean_words) and clean_words[-1] in _CONNECTOR_TAILS

    # Trailing comma, ellipsis, or dash always signals an unfinished thought.
    trailing_continuation = bool(re.search(r"(?:,|\.{2,}|…|-|—)\s*$", clean))
    has_terminal = bool(_TERMINAL_PUNCT_RE.search(clean)) and not trailing_continuation
    clause_complete = (
        has_terminal
        and not has_filler_tail
        and not has_connector_tail
        and not has_repetition_tail
        and len(clean_words) >= 3
    )

    return LinguisticSignals(
        raw_text=raw,
        clean_text=clean,
        word_count=len(clean_words),
        has_filler_tail=has_filler_tail,
        has_connector_tail=has_connector_tail,
        has_repetition_tail=has_repetition_tail,
        clause_complete=clause_complete,
    )


def _normalize_backchannel_tokens(text: str) -> list[str]:
    """Normalize text for backchannel matching while preserving Unicode letters and hyphens."""
    normalized = re.sub(r"[^\w\s'-]+|_", " ", (text or "").lower())
    tokens: list[str] = []
    for raw_tok in normalized.split():
        tok = raw_tok.strip("'-")
        if tok:
            tokens.append(tok)
    return tokens


def _is_compound_backchannel(tokens: list[str]) -> bool:
    """Return True if every token span in `tokens` is a known backchannel or filler."""
    n = len(tokens)
    if n == 0:
        return True
    dp = [False] * (n + 1)
    dp[0] = True
    furthest = 0
    for i in range(n):
        if i > furthest:
            break
        if not dp[i]:
            continue
        max_span = min(_BACKCHANNEL_MAX_WORDS, n - i)
        for span in range(1, max_span + 1):
            chunk = " ".join(tokens[i : i + span])
            if chunk in _BACKCHANNEL_PHRASES or (
                span == 1 and (chunk in _FILLER_TOKENS or bool(_FILLER_TOKEN_RE.fullmatch(chunk)))
            ):
                dp[i + span] = True
                if i + span > furthest:
                    furthest = i + span
    return dp[n]


def is_partner_backchannel(text: str, duration_ms: float = 0.0) -> bool:
    """Return True for short partner acknowledgements that should not cancel cue cards."""
    raw = text or ""
    # Match single or compound backchannels BEFORE strip_fillers() so hyphenated
    # acknowledgements like "uh-huh" / "mm-hmm" are never corrupted into "-huh" / "-".
    raw_tokens = _normalize_backchannel_tokens(raw)
    if not raw_tokens:
        return True
    if " ".join(raw_tokens) in _BACKCHANNEL_PHRASES or _is_compound_backchannel(raw_tokens):
        return True

    # Fallback for non-backchannel utterances: strip fillers before checking word count/duration.
    cleaned_tokens = _normalize_backchannel_tokens(strip_fillers(raw))
    if not cleaned_tokens:
        return True
    if " ".join(cleaned_tokens) in _BACKCHANNEL_PHRASES or _is_compound_backchannel(cleaned_tokens):
        return True
    if len(cleaned_tokens) < PARTNER_TAKEOVER_MIN_WORDS and duration_ms < PARTNER_TAKEOVER_MIN_MS:
        return True
    return False


class HighPassRmsMeter:
    """Two-stage (2nd-order) ~100Hz high-pass filter + adaptive noise-floor RMS meter for PCM16.

    Rejects both low-frequency fan/desk rumble (20Hz) and strong mains hum (50Hz)
    while preserving spoken voice energy (~300Hz+).
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        cutoff_hz: float = DEFAULT_HPF_CUTOFF_HZ,
        initial_noise_floor: float = MIN_NOISE_FLOOR_RMS,
    ) -> None:
        rc = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1.0))
        dt = 1.0 / float(max(sample_rate, 1))
        self._alpha = rc / (rc + dt)
        self._prev_x1 = 0.0
        self._prev_y1 = 0.0
        self._prev_x2 = 0.0
        self._prev_y2 = 0.0
        self._noise_floor = max(initial_noise_floor, MIN_NOISE_FLOOR_RMS)

    @property
    def noise_floor_rms(self) -> float:
        return self._noise_floor

    def process_pcm16(self, pcm_bytes: bytes) -> tuple[float, bool]:
        """Filter a PCM16 little-endian chunk and return `(rms, is_speech)`."""
        sample_count = len(pcm_bytes) // 2
        if sample_count <= 0:
            return 0.0, False

        samples = struct.unpack_from(f"<{sample_count}h", pcm_bytes, 0)
        alpha = self._alpha
        prev_x1 = self._prev_x1
        prev_y1 = self._prev_y1
        prev_x2 = self._prev_x2
        prev_y2 = self._prev_y2
        sum_sq = 0.0
        inv_scale = 1.0 / 32768.0

        for s in samples:
            x = s * inv_scale
            y1 = alpha * (prev_y1 + x - prev_x1)
            prev_x1 = x
            prev_y1 = y1
            y2 = alpha * (prev_y2 + y1 - prev_x2)
            prev_x2 = y1
            prev_y2 = y2
            sum_sq += y2 * y2

        self._prev_x1 = prev_x1
        self._prev_y1 = prev_y1
        self._prev_x2 = prev_x2
        self._prev_y2 = prev_y2
        rms = math.sqrt(sum_sq / sample_count)

        threshold = max(SPEECH_MIN_RMS, self._noise_floor * SPEECH_SNR_RATIO)
        is_speech = rms >= threshold

        # Adapt noise floor slowly upward, quickly downward when room gets quieter.
        if not is_speech:
            rate = NOISE_FLOOR_ALPHA_DOWN if rms < self._noise_floor else NOISE_FLOOR_ALPHA_UP
            self._noise_floor = max(
                MIN_NOISE_FLOOR_RMS,
                (1.0 - rate) * self._noise_floor + rate * rms,
            )

        return rms, is_speech

    def reset(self) -> None:
        self._prev_x1 = 0.0
        self._prev_y1 = 0.0
        self._prev_x2 = 0.0
        self._prev_y2 = 0.0
        self._noise_floor = MIN_NOISE_FLOOR_RMS


class TurnClassifier:
    """Compact 3-state turn classifier with hysteresis and separated trigger/commit timers."""

    def __init__(
        self,
        *,
        thinking_pause_ms: float = THINKING_PAUSE_MS,
        complete_turn_end_ms: float = COMPLETE_TURN_END_MS,
        max_thinking_pause_ms: float = MAX_THINKING_PAUSE_MS,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        cutoff_hz: float = DEFAULT_HPF_CUTOFF_HZ,
        event_bus: Any | None = None,
    ) -> None:
        self.thinking_pause_ms = float(thinking_pause_ms)
        self.complete_turn_end_ms = float(complete_turn_end_ms)
        self.max_thinking_pause_ms = float(max_thinking_pause_ms)
        self._cutoff_hz = float(cutoff_hz)
        self._event_bus = event_bus
        self._meter = HighPassRmsMeter(sample_rate=sample_rate, cutoff_hz=cutoff_hz)

        self._state: TurnState = TurnState.TURN_END
        self._last_speech_ms: float | None = None
        self._last_rms: float = 0.0
        self._last_is_speech: bool = False
        self._last_silence_ms: float = 0.0
        self._current_text: str = ""
        self._triggered_for_text: str = ""
        self._committed_for_turn: bool = True

    @property
    def state(self) -> TurnState:
        return self._state

    @property
    def cutoff_hz(self) -> float:
        return self._cutoff_hz

    @property
    def noise_floor_rms(self) -> float:
        return self._meter.noise_floor_rms

    @property
    def last_rms(self) -> float:
        return self._last_rms

    @property
    def last_is_speech(self) -> bool:
        return self._last_is_speech

    @property
    def last_silence_ms(self) -> float:
        return self._last_silence_ms

    def reset(self) -> None:
        self._meter.reset()
        self._state = TurnState.TURN_END
        self._last_speech_ms = None
        self._last_rms = 0.0
        self._last_is_speech = False
        self._last_silence_ms = 0.0
        self._current_text = ""
        self._triggered_for_text = ""
        self._committed_for_turn = True

    @staticmethod
    def _state_label(state: TurnState, *, is_idle: bool = False) -> str:
        if state == TurnState.TURN_END and is_idle:
            return "IDLE"
        return state.name

    def _emit_transition_if_needed(
        self,
        *,
        prev_state: TurnState,
        prev_was_idle: bool,
        decision: TurnDecision,
        turn_id: int | None,
    ) -> TurnDecision:
        self._last_silence_ms = decision.silence_ms
        if self._event_bus is None:
            return decision
        state_changed = prev_state != decision.state
        if not state_changed and not decision.should_trigger_suggestions and not decision.should_commit_turn:
            return decision
        now_idle = decision.state == TurnState.TURN_END and decision.reason == "idle"
        from_label = self._state_label(prev_state, is_idle=prev_was_idle)
        to_label = self._state_label(decision.state, is_idle=now_idle)
        if from_label == to_label and not decision.should_trigger_suggestions and not decision.should_commit_turn:
            return decision
        nf = max(decision.noise_floor_rms, 1e-6)
        self._event_bus.emit(
            "turn.transition",
            {
                "turn_id": turn_id,
                "from_state": from_label,
                "to_state": to_label,
                "trigger_reason": decision.reason,
                "silence_ms": round(decision.silence_ms, 1),
                "rms": round(decision.rms, 5),
                "noise_floor": round(decision.noise_floor_rms, 5),
                "snr_ratio": round(decision.rms / nf, 3),
                "hpf_hz": self._cutoff_hz,
                "has_filler_tail": decision.signals.has_filler_tail,
                "has_connector_tail": decision.signals.has_connector_tail,
                "has_repetition_tail": decision.signals.has_repetition_tail,
                "clause_complete": decision.signals.clause_complete,
                "raw_text": decision.signals.raw_text,
                "clean_text": decision.signals.clean_text,
            },
            turn_id=turn_id,
        )
        return decision

    def update(
        self,
        *,
        now_ms: float,
        pcm_bytes: bytes = b"",
        transcript: str | None = None,
        is_final: bool = False,
        partner_text: str = "",
        partner_speaking_ms: float = 0.0,
        turn_id: int | None = None,
    ) -> TurnDecision:
        """Advance classifier state with optional mic audio, user transcript, and partner text."""
        prev_state = self._state
        prev_was_idle = self._committed_for_turn or self._last_speech_ms is None
        prev_text = self._current_text
        transcript_has_new_text = (
            transcript is not None
            and bool(transcript.strip())
            and transcript != prev_text
        )
        if transcript is not None:
            self._current_text = transcript

        is_speech = False
        rms = self._last_rms
        if pcm_bytes:
            rms, is_speech = self._meter.process_pcm16(pcm_bytes)
            self._last_rms = rms
            self._last_is_speech = is_speech

        signals = analyze_linguistic_tail(self._current_text)

        if is_speech:
            self._last_speech_ms = now_ms
            self._state = TurnState.SPEAKING
            self._committed_for_turn = False
            return self._emit_transition_if_needed(
                prev_state=prev_state,
                prev_was_idle=prev_was_idle,
                decision=TurnDecision(
                    state=TurnState.SPEAKING,
                    silence_ms=0.0,
                    rms=rms,
                    noise_floor_rms=self._meter.noise_floor_rms,
                    should_trigger_suggestions=False,
                    should_commit_turn=False,
                    reason="mic_speech_active",
                    signals=signals,
                ),
                turn_id=turn_id,
            )

        # Avoid idle trap and allow same-turn resume when new transcript text arrives
        # without an active PCM speech tick (e.g. client VAD paused PCM or quiet mic).
        # Do NOT bounce back to SPEAKING if STT is merely finalizing the current utterance
        # while the user is already silent in THINKING_PAUSE.
        is_late_finalization = is_final and prev_state == TurnState.THINKING_PAUSE
        if not is_late_finalization and (
            transcript_has_new_text
            or (self._committed_for_turn and transcript is not None and bool(transcript.strip()))
        ):
            self._last_speech_ms = now_ms
            self._state = TurnState.SPEAKING
            self._committed_for_turn = False
            return self._emit_transition_if_needed(
                prev_state=prev_state,
                prev_was_idle=prev_was_idle,
                decision=TurnDecision(
                    state=TurnState.SPEAKING,
                    silence_ms=0.0,
                    rms=rms,
                    noise_floor_rms=self._meter.noise_floor_rms,
                    should_trigger_suggestions=False,
                    should_commit_turn=False,
                    reason="transcript_speech_active",
                    signals=signals,
                ),
                turn_id=turn_id,
            )

        # No active user speech in this tick — compute silence duration.
        if self._last_speech_ms is None:
            silence_ms = 0.0
        else:
            silence_ms = max(0.0, now_ms - self._last_speech_ms)

        # Partner substantive takeover (Gap confirmation), ignoring short backchannels.
        if (
            partner_text
            and self._state != TurnState.TURN_END
            and not is_partner_backchannel(partner_text, partner_speaking_ms)
            and (signals.word_count > 0 or self._last_speech_ms is not None)
        ):
            return self._emit_transition_if_needed(
                prev_state=prev_state,
                prev_was_idle=prev_was_idle,
                decision=self._commit_turn(
                    silence_ms=silence_ms,
                    rms=rms,
                    reason="partner_takeover_gap",
                    signals=signals,
                ),
                turn_id=turn_id,
            )

        # Already committed & quiet: stay idle until new speech starts.
        if self._committed_for_turn or self._last_speech_ms is None:
            self._state = TurnState.TURN_END
            return self._emit_transition_if_needed(
                prev_state=prev_state,
                prev_was_idle=prev_was_idle,
                decision=TurnDecision(
                    state=TurnState.TURN_END,
                    silence_ms=silence_ms,
                    rms=rms,
                    noise_floor_rms=self._meter.noise_floor_rms,
                    should_trigger_suggestions=False,
                    should_commit_turn=False,
                    reason="idle",
                    signals=signals,
                ),
                turn_id=turn_id,
            )

        # Max lingering pause cap -> auto-promote to TURN_END.
        if silence_ms >= self.max_thinking_pause_ms:
            return self._emit_transition_if_needed(
                prev_state=prev_state,
                prev_was_idle=prev_was_idle,
                decision=self._commit_turn(
                    silence_ms=silence_ms,
                    rms=rms,
                    reason="max_pause_timeout",
                    signals=signals,
                ),
                turn_id=turn_id,
            )

        # Complete clause held past the longer TURN_END threshold -> commit turn.
        if signals.clause_complete and silence_ms >= self.complete_turn_end_ms:
            return self._emit_transition_if_needed(
                prev_state=prev_state,
                prev_was_idle=prev_was_idle,
                decision=self._commit_turn(
                    silence_ms=silence_ms,
                    rms=rms,
                    reason="clause_complete_silence",
                    signals=signals,
                ),
                turn_id=turn_id,
            )

        # Confirmed mid-thought pause (~900ms default) -> trigger cue cards ONCE and hold steady.
        if silence_ms >= self.thinking_pause_ms and signals.clean_text:
            self._state = TurnState.THINKING_PAUSE
            is_new_text = signals.clean_text != self._triggered_for_text
            should_trigger = is_new_text and (
                not signals.clause_complete
                or signals.has_filler_tail
                or signals.has_connector_tail
                or signals.has_repetition_tail
            )
            if should_trigger:
                self._triggered_for_text = signals.clean_text
            return self._emit_transition_if_needed(
                prev_state=prev_state,
                prev_was_idle=prev_was_idle,
                decision=TurnDecision(
                    state=TurnState.THINKING_PAUSE,
                    silence_ms=silence_ms,
                    rms=rms,
                    noise_floor_rms=self._meter.noise_floor_rms,
                    should_trigger_suggestions=should_trigger,
                    should_commit_turn=False,
                    reason="thinking_pause_trigger" if should_trigger else "thinking_pause_hold",
                    signals=signals,
                ),
                turn_id=turn_id,
            )

        # Brief breathing gap (< thinking_pause_ms): stay in SPEAKING to prevent flicker.
        self._state = TurnState.SPEAKING
        return self._emit_transition_if_needed(
            prev_state=prev_state,
            prev_was_idle=prev_was_idle,
            decision=TurnDecision(
                state=TurnState.SPEAKING,
                silence_ms=silence_ms,
                rms=rms,
                noise_floor_rms=self._meter.noise_floor_rms,
                should_trigger_suggestions=False,
                should_commit_turn=False,
                reason="brief_gap_hold",
                signals=signals,
            ),
            turn_id=turn_id,
        )

    def _commit_turn(
        self,
        *,
        silence_ms: float,
        rms: float,
        reason: str,
        signals: LinguisticSignals,
    ) -> TurnDecision:
        self._state = TurnState.TURN_END
        self._committed_for_turn = True
        self._current_text = ""
        self._triggered_for_text = ""
        return TurnDecision(
            state=TurnState.TURN_END,
            silence_ms=silence_ms,
            rms=rms,
            noise_floor_rms=self._meter.noise_floor_rms,
            should_trigger_suggestions=False,
            should_commit_turn=True,
            reason=reason,
            signals=signals,
        )
