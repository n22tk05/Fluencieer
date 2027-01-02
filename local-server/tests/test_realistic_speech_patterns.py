"""Realistic human speech-pattern simulation & audit suite for Fluencieer.

Plain-Python test file runnable directly via:
    local-server\\.venv\\Scripts\\python.exe local-server\\tests\\test_realistic_speech_patterns.py

Set `FLUENCIEER_SPEECH_LOG_DIR` to persist real `SessionEventBus` JSONL logs to a
specific directory; otherwise logs are written into an isolated temporary folder.

Covers:
1. Continuous fluent speech (sustained syllabic PCM16 bursts + <300ms micro-gaps +
   fast incremental STT deltas + monotonic TranscriptAligner Voice-Lock & consumption).
2. Hesitant / fragmented speech:
   - 02a: 500ms breath gap hold + >=900ms mid-thought pause across incomplete clause,
     filler ("um"/"uh"), connector ("because"/"and"/"so"), and repetition tails ->
     fires ONCE then holds without re-trigger.
   - 02b: Complete clause (>=900ms hold, >=1500ms clause_complete_silence TURN_END) +
     lingering >=3500ms max_pause_timeout TURN_END.
   - 02c: Late stt.user_final arriving during THINKING_PAUSE (must NOT bounce to SPEAKING
     and must NOT re-trigger on punctuation-only comma finalization before filler).
3. 100 Hz 2nd-order HPF rejecting 50 Hz fan/mains hum vs accepting real speech +
   high-amplitude hum & step-transient sensitivity audit.
4. Partner interaction:
   - 04a: Partner backchannels ("yeah", "uh-huh", "okay", "mm-hmm") at realistic durations
     during user pause -> ignored, must NOT commit turn.
   - 04b: Partner substantive takeover (`partner_takeover_gap`) + StageRouter alignment +
     cross-module backchannel parity audit.
5. Vietnamese-accented Phonetic Voice-Lock (dropped final consonants, ph/f/p, th/t)
   vs 2-Word Off-Script Guard + recovery + phonetic collision & empty-prefix window probe.
6. Pure Silence Gate & 2B Present-stage boundary demotion:
   - 06a: Pure Silence Gate on natural English out-of-doc question (exposes 2-letter
     stopword BM25 leak if unmitigated).
   - 06b: Pure Silence Gate (embedded & BM25-only) + 2B Present-stage boundary demotion
     vs negotiate, explicit boundary query, active change:gap, and stage=None probe.
7. Cross-chain `recently_offered_branches` anti-repeat (`>0.75` overlap rejected) +
   exact 0.75 vs 0.80 boundary + `clean_complete_sentence` + EventBus telemetry audit.
8. End-to-end multi-turn realistic meeting trace combining all modules on a single
   `SessionEventBus` JSONL stream.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import random
import struct
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Iterator

import httpx
import numpy as np

from _runner import run_file

from app.core.diagnostics import DiagnosticsBuffer
from app.core.event_bus import SessionEventBus
from app.knowledge.graph_retriever import (
    GraphRetriever,
    SILENCE_BM25_ONLY_THRESHOLD,
    SILENCE_BM25_RAW_THRESHOLD,
    SILENCE_COSINE_THRESHOLD,
)
from app.knowledge.knowledge_graph import (
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
)
from app.knowledge.semantic_embedder import _l2_normalize
from app.llm.branch_engine import (
    BranchEngine,
    RECENT_OFFERED_OVERLAP_REJECT_THRESHOLD,
    SPOKEN_OVERLAP_REJECT_THRESHOLD,
    _spoken_overlap_ratio,
)
from app.llm.clean_cut import clean_complete_sentence
from app.llm.gloss_trie import GlossTrie
from app.memory.context_manager import ContextManager, SlotPrompt
from app.stt.alignment import (
    VOICE_LOCK_THRESHOLD,
    TranscriptAligner,
    token_similarity,
)
from app.stt.stage_router import StageRouter
from app.stt.turn_classifier import (
    DEFAULT_SAMPLE_RATE,
    HighPassRmsMeter,
    TurnClassifier,
    TurnState,
    analyze_linguistic_tail,
    extract_fillers,
    is_partner_backchannel,
    strip_fillers,
)


# ---------------------------------------------------------------------------
# Synthetic 16 kHz PCM16 waveform helpers
# ---------------------------------------------------------------------------

def _speech_burst_pcm16(
    duration_ms: int = 100,
    *,
    f0_hz: float = 145.0,
    syllable_hz: float = 4.5,
    amp: float = 0.11,
    hum_50_amp: float = 0.035,
    hum_20_amp: float = 0.025,
    noise_amp: float = 0.004,
    phase_offset_s: float = 0.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 101,
) -> bytes:
    """Synthesize realistic syllabic human voice over 50Hz fan hum + quiet noise floor."""
    rng = random.Random(seed)
    n = int(sample_rate * duration_ms / 1000)
    samples: list[int] = []
    voice_partials = (
        (f0_hz, 0.25),
        (f0_hz * 2.0, 0.40),
        (f0_hz * 3.0, 0.28),
        (680.0, 0.30),
        (1240.0, 0.16),
    )
    for i in range(n):
        t = phase_offset_s + (i / float(sample_rate))
        env = 0.55 + 0.45 * math.sin(2.0 * math.pi * syllable_hz * t)
        voice = sum(w * math.sin(2.0 * math.pi * freq * t) for freq, w in voice_partials)
        val = (
            amp * env * voice
            + hum_50_amp * math.sin(2.0 * math.pi * 50.0 * t)
            + hum_20_amp * math.sin(2.0 * math.pi * 20.0 * t)
            + (rng.uniform(-noise_amp, noise_amp) if noise_amp > 0.0 else 0.0)
        )
        samples.append(int(max(-32767, min(32767, val * 32767.0))))
    return struct.pack(f"<{n}h", *samples)


def _room_hum_pcm16(
    duration_ms: int = 100,
    *,
    hum_50_amp: float = 0.04,
    hum_20_amp: float = 0.03,
    noise_amp: float = 0.004,
    phase_offset_s: float = 0.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 202,
) -> bytes:
    """Synthesize quiet room silence with 50Hz fan/mains hum + 20Hz desk rumble + floor noise."""
    rng = random.Random(seed)
    n = int(sample_rate * duration_ms / 1000)
    samples: list[int] = []
    for i in range(n):
        t = phase_offset_s + (i / float(sample_rate))
        val = (
            hum_50_amp * math.sin(2.0 * math.pi * 50.0 * t)
            + hum_20_amp * math.sin(2.0 * math.pi * 20.0 * t)
            + (rng.uniform(-noise_amp, noise_amp) if noise_amp > 0.0 else 0.0)
        )
        samples.append(int(max(-32767, min(32767, val * 32767.0))))
    return struct.pack(f"<{n}h", *samples)


def _pure_sine_pcm16(
    freq_hz: float,
    amplitude: float,
    *,
    duration_ms: int = 200,
    phase_rad: float = 0.0,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    samples = [
        int(
            max(
                -32767,
                min(
                    32767,
                    amplitude
                    * 32767.0
                    * math.sin(2.0 * math.pi * freq_hz * i / sample_rate + phase_rad),
                ),
            )
        )
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


# ---------------------------------------------------------------------------
# EventBus & SSE Helpers
# ---------------------------------------------------------------------------

_DEFAULT_TEMP_DIR: tempfile.TemporaryDirectory[str] | None = None


def _get_default_temp_dir() -> Path:
    global _DEFAULT_TEMP_DIR
    if _DEFAULT_TEMP_DIR is None:
        _DEFAULT_TEMP_DIR = tempfile.TemporaryDirectory(prefix="fluencieer_speech_test_")
        atexit.register(_DEFAULT_TEMP_DIR.cleanup)
    return Path(_DEFAULT_TEMP_DIR.name)


@contextmanager
def _session_bus(session_id: str) -> Iterator[tuple[SessionEventBus, Path]]:
    """Create a real `SessionEventBus` writing deterministic JSONL to env log dir or temp dir."""
    env_dir = os.environ.get("FLUENCIEER_SPEECH_LOG_DIR", "").strip()
    if env_dir:
        logs_dir = Path(env_dir).resolve()
        logs_dir.mkdir(parents=True, exist_ok=True)
    else:
        logs_dir = _get_default_temp_dir()
    target = logs_dir / f"{session_id}.jsonl"
    if target.exists():
        target.unlink()
    bus = SessionEventBus(enabled=True, logs_dir=logs_dir, write_jsonl=True)
    bus.start_session(
        {"suite": "test_realistic_speech_patterns", "scenario": session_id},
        session_id=session_id,
    )
    try:
        yield bus, target
    finally:
        bus.end_session(reason="test_complete", clear_ram=False)
        bus.flush(timeout=2.0)
        bus.close()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        events.append(json.loads(line))
    return events


def _sse_body(
    tokens: list[str],
    *,
    stopped_limit: bool = False,
    cache_n: int = 320,
    prompt_n: int = 18,
) -> bytes:
    lines = [f"data: {json.dumps({'content': tok, 'stop': False})}\n\n" for tok in tokens]
    stop_chunk = {
        "content": "",
        "stop": True,
        "stopped_limit": stopped_limit,
        "stopped_eos": not stopped_limit,
        "timings": {
            "cache_n": cache_n,
            "prompt_n": prompt_n,
            "predicted_n": len(tokens),
            "prompt_ms": 14.5,
            "predicted_ms": 48.0,
            "predicted_per_second": 62.5,
        },
    }
    lines.append(f"data: {json.dumps(stop_chunk)}\n\n")
    return "".join(lines).encode("utf-8")


class _DomainEmbedder:
    """Deterministic 6-dim embedder for GraphRAG silence-gate & boundary-demotion tests."""

    @property
    def available(self) -> bool:
        return True

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        low = text.lower()
        v = np.array(
            [
                1.0 if any(k in low for k in ("fluencieer", "sidepanel", "local", "qwen", "architecture", "privacy", "teleprompter", "meeting")) else 0.0,
                1.0 if any(k in low for k in ("deepgram", "nova", "stt", "speech", "recognition", "latency", "180ms", "keyterm", "voice", "caption")) else 0.0,
                1.0 if any(k in low for k in ("price", "pricing", "budget", "discount", "enterprise", "tier", "sla", "limit", "cost", "800k", "1.2m", "license")) else 0.0,
                1.0 if any(k in low for k in ("benchmark", "metric", "vram", "rtx", "3050", "soak", "accuracy", "2.4", "60-minute")) else 0.0,
                1.0 if any(k in low for k in ("onboard", "timeline", "rollout", "deploy", "schedule", "pilot", "kickoff", "step")) else 0.0,
                1.0 if any(k in low for k in ("parking", "cafeteria", "lunch", "weather", "football", "recipe", "pasta", "vacation")) else 0.0,
            ],
            dtype=np.float32,
        )
        if float(np.linalg.norm(v)) < 1e-6:
            return np.zeros(6, dtype=np.float32)
        return _l2_normalize(v)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray | None:
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray | None:
        return self._vec(query)


class _NullEmbedder:
    """Simulates offline BM25-only fallback (fastembed unavailable)."""

    @property
    def available(self) -> bool:
        return False

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray | None:
        return None

    def embed_query(self, query: str) -> np.ndarray | None:
        return None


def _build_fluencieer_graph() -> KnowledgeGraph:
    nodes = [
        GraphNode.create(
            node_id="n_subject",
            node_type="subject",
            title="Fluencieer Local Architecture",
            summary="Fluencieer is a local real-time speaking teleprompter running Qwen2.5-3B on 127.0.0.1 with zero cloud document leak.",
            facts=[
                "Fluencieer runs Qwen2.5-3B locally on 127.0.0.1 so meeting documents never leave the laptop.",
                "The Chrome Side Panel streams audio over loopback WebSocket for live three-branch cues.",
            ],
            terms=["Fluencieer", "Qwen2.5-3B", "Side Panel"],
            source_ref="Overview",
        ),
        GraphNode.create(
            node_id="n_mech_stt",
            node_type="mechanism",
            title="Deepgram Nova-3 Streaming STT",
            summary="Fluencieer streams user microphone audio over Deepgram Nova-3 with keyterm boosting and 180ms latency.",
            facts=[
                "Deepgram Nova-3 reduced user STT latency to 180ms with keyterm boosting.",
                "The two-stage 100Hz high-pass filter rejects laptop fan hum before voice gating.",
            ],
            terms=["Deepgram Nova-3", "STT", "keyterm"],
            source_ref="Architecture: STT",
        ),
        GraphNode.create(
            node_id="n_evidence",
            node_type="evidence",
            title="RTX 3050 Soak Benchmark",
            summary="Verified 60-minute continuous Google Meet soak test staying under 2.4 GB VRAM.",
            facts=[
                "Qwen2.5-3B Q4_K_M stays under 2.4 GB VRAM during 60-minute Google Meet calls on RTX 3050.",
                "Make-Before-Break WSS rotation prevents dropped captions every 8 minutes 45 seconds.",
            ],
            terms=["RTX 3050", "VRAM", "WSS"],
            source_ref="Benchmark",
        ),
        GraphNode.create(
            node_id="n_boundary_price",
            node_type="boundary",
            title="Fluencieer Enterprise Pricing and SLA Limits",
            summary="Fluencieer Enterprise tier is 1.2M VND per seat monthly with a maximum 15 percent annual discount.",
            facts=[
                "Fluencieer Enterprise pricing is 1.2M VND per seat per month with 99.5 percent SLA.",
                "Maximum authorized discount is 15 percent for annual contracts of 20 seats or more.",
            ],
            terms=["Enterprise", "SLA", "1.2M VND"],
            source_ref="Pricing Policy",
        ),
        GraphNode.create(
            node_id="n_action",
            node_type="action",
            title="Pilot Onboarding Rollout",
            summary="Two-week pilot rollout schedule with team installation and calibration.",
            facts=[
                "Step 1: Install the local server and verify RTX 3050 VRAM budget.",
                "Step 2: Run a 30-minute shadow call with team hotwords loaded.",
            ],
            terms=["Pilot", "Onboarding"],
            ordered=True,
            source_ref="Rollout Plan",
        ),
    ]
    edges = [
        GraphEdge(src="n_subject", dst="n_mech_stt", rel="uses", weight=0.90),
        GraphEdge(src="n_subject", dst="n_evidence", rel="proves", weight=0.88),
        GraphEdge(src="n_subject", dst="n_boundary_price", rel="justified_by", weight=0.98),
        GraphEdge(src="n_mech_stt", dst="n_evidence", rel="proves", weight=0.92),
        GraphEdge(src="n_boundary_price", dst="n_action", rel="next_step", weight=0.80),
    ]
    return KnowledgeGraph(
        nodes=nodes,
        edges=edges,
        hotwords=["Fluencieer", "Deepgram Nova-3", "Qwen2.5-3B", "RTX 3050", "Side Panel", "WSS"],
        builder="gemini",
    )


# ---------------------------------------------------------------------------
# TEST 1: Continuous fluent speech (Nói liền mạch)
# ---------------------------------------------------------------------------

def test_01_continuous_fluent_speech_stream() -> None:
    """Sustained speech bursts + <300ms micro-gaps + incremental STT deltas:
    - Must remain SPEAKING throughout
    - 0 false THINKING_PAUSE triggers
    - Monotonic TranscriptAligner Voice-Lock + word consumption + clean lock release.
    """
    with _session_bus("session-01-continuous-fluent") as (bus, log_path):
        clf = TurnClassifier(event_bus=bus)
        aligner = TranscriptAligner()

        opener = "Today we want to share"
        branches = [
            (1, "our quarterly sales pipeline and enterprise discount policy."),
            (2, "how Fluencieer runs Qwen2.5 locally with zero cloud leak."),
            (3, "the upcoming two-week pilot onboarding rollout schedule."),
        ]
        aligner.set_offered_branches(branches, opener)

        stt_timeline: dict[int, str] = {
            0: "Today we want to share",
            200: "Today we want to share how",
            400: "Today we want to share how Fluencieer",
            700: "Today we want to share how Fluencieer runs",
            1000: "Today we want to share how Fluencieer runs Qwen2.5",
            1300: "Today we want to share how Fluencieer runs Qwen2.5 locally",
            1700: "Today we want to share how Fluencieer runs Qwen2.5 locally with",
            2100: "Today we want to share how Fluencieer runs Qwen2.5 locally with zero",
            2500: "Today we want to share how Fluencieer runs Qwen2.5 locally with zero cloud",
            2900: "Today we want to share how Fluencieer runs Qwen2.5 locally with zero cloud leak",
            3400: "Today we want to share how Fluencieer runs Qwen2.5 locally with zero cloud leak and",
            3800: "Today we want to share how Fluencieer runs Qwen2.5 locally with zero cloud leak and fast latency",
        }
        micro_gap_ticks_ms = {500, 600, 1500, 2300, 2400, 3200, 3300}

        false_thinking_triggers = 0
        consumed_history: list[int] = []
        voice_lock_events: list[tuple[int, int, str]] = []
        off_script_events = 0
        lock_released_events = 0

        for step_idx in range(41):
            now_ms = step_idx * 100
            phase_s = now_ms / 1000.0
            if now_ms in micro_gap_ticks_ms:
                pcm = _room_hum_pcm16(100, phase_offset_s=phase_s, seed=100 + step_idx)
            else:
                pcm = _speech_burst_pcm16(100, phase_offset_s=phase_s, seed=200 + step_idx)

            transcript = stt_timeline.get(now_ms)
            dec = clf.update(
                now_ms=float(now_ms),
                pcm_bytes=pcm,
                transcript=transcript,
                is_final=False,
                turn_id=1,
            )
            assert dec.state == TurnState.SPEAKING, (
                f"Expected SPEAKING during continuous fluent speech at {now_ms}ms, "
                f"got {dec.state} ({dec.reason}, silence_ms={dec.silence_ms}, rms={dec.rms:.5f})"
            )
            if dec.should_trigger_suggestions or dec.state == TurnState.THINKING_PAUSE:
                false_thinking_triggers += 1

            if transcript is not None:
                bus.emit(
                    "stt.user_interim",
                    {
                        "turn_id": 1,
                        "raw_text": transcript,
                        "clean_text": strip_fillers(transcript),
                        "stripped_fillers": extract_fillers(transcript),
                        "elapsed_turn_ms": float(now_ms),
                    },
                    turn_id=1,
                )
                upd = aligner.process_stt_snapshot(transcript, is_final=False)
                if upd.voice_locked_branch_id is not None:
                    voice_lock_events.append((now_ms, upd.voice_locked_branch_id, upd.voice_locked_text or ""))
                    bus.emit(
                        "branch.locked",
                        {
                            "turn_id": 1,
                            "branch_id": upd.voice_locked_branch_id,
                            "source": "voice.lock",
                            "text": upd.voice_locked_text,
                            "consumed_words": upd.consumed_words,
                        },
                        turn_id=1,
                    )
                if upd.off_script:
                    off_script_events += 1
                if upd.lock_released:
                    lock_released_events += 1
                if aligner.locked_branch_id is not None or upd.lock_released:
                    consumed_history.append(upd.consumed_words)

        assert false_thinking_triggers == 0
        assert len(voice_lock_events) == 1 and voice_lock_events[0][1] == 2
        assert off_script_events == 0
        assert lock_released_events == 1
        assert len(consumed_history) >= 5
        assert all(consumed_history[i] <= consumed_history[i + 1] for i in range(len(consumed_history) - 1))
        assert consumed_history[-1] > consumed_history[0]

        print(
            f"  [METRICS] continuous_fluent: ticks=41, false_triggers={false_thinking_triggers}, "
            f"voice_lock={voice_lock_events[0][:2]}, consumed={consumed_history}, lock_released={lock_released_events}"
        )

    events = _read_jsonl(log_path)
    event_types = [e["type"] for e in events]
    assert "session.start" in event_types and "branch.locked" in event_types and "session.end" in event_types


# ---------------------------------------------------------------------------
# TEST 2A: Hesitant breath gap (500ms) + >=900ms mid-thought hesitation tails
# ---------------------------------------------------------------------------

def test_02a_hesitant_breath_gap_and_mid_thought_tails() -> None:
    """Brief breathing gap (500ms < 900ms) stays SPEAKING; mid-thought pause (>=900ms)
    across incomplete clause, filler ("um"/"uh"), connector ("because"/"and"/"so"),
    and repetition tails fires thinking_pause_trigger ONCE then holds steadily.
    """
    with _session_bus("session-02a-hesitant-tails") as (bus, log_path):
        clf_a = TurnClassifier(event_bus=bus)
        d0 = clf_a.update(
            now_ms=0.0,
            pcm_bytes=_speech_burst_pcm16(100, seed=1),
            transcript="So we started optimizing the audio",
            turn_id=1,
        )
        assert d0.state == TurnState.SPEAKING
        for t_ms in (100.0, 200.0, 300.0, 400.0, 500.0):
            dg = clf_a.update(
                now_ms=t_ms,
                pcm_bytes=_room_hum_pcm16(100, phase_offset_s=t_ms / 1000.0, seed=int(t_ms)),
                turn_id=1,
            )
            assert dg.state == TurnState.SPEAKING and dg.reason == "brief_gap_hold"
            assert dg.should_trigger_suggestions is False and dg.should_commit_turn is False

        d_res = clf_a.update(
            now_ms=600.0,
            pcm_bytes=_speech_burst_pcm16(100, phase_offset_s=0.6, seed=9),
            transcript="So we started optimizing the audio pipeline",
            turn_id=1,
        )
        assert d_res.state == TurnState.SPEAKING and d_res.silence_ms == 0.0

        hesitation_cases: list[tuple[str, str, str]] = [
            ("incomplete_clause", "We started migrating the database schema", "incomplete"),
            ("filler_um", "I think the main bottleneck is um", "filler"),
            ("filler_uh", "Next we should probably enable uh", "filler"),
            ("connector_because", "We postponed the release because", "connector"),
            ("connector_and", "We updated the WebSocket handler and", "connector"),
            ("connector_so", "The VRAM usage stayed low so", "connector"),
            ("repetition_immediate", "We need to stabilize the the", "repetition"),
            ("repetition_bridged", "We have to fix, um, fix", "repetition"),
        ]
        for idx, (label, text, kind) in enumerate(hesitation_cases, start=2):
            clf_b = TurnClassifier(event_bus=bus)
            sig = analyze_linguistic_tail(text)
            if kind == "filler":
                assert sig.has_filler_tail is True, f"{label}: expected has_filler_tail=True"
                assert "um" not in sig.clean_text.lower().split() and "uh" not in sig.clean_text.lower().split()
            elif kind == "connector":
                assert sig.has_connector_tail is True, f"{label}: expected has_connector_tail=True"
            elif kind == "repetition":
                assert sig.has_repetition_tail is True, f"{label}: expected has_repetition_tail=True"
            assert sig.clause_complete is False

            clf_b.update(now_ms=0.0, pcm_bytes=_speech_burst_pcm16(100, seed=300 + idx), transcript=text, turn_id=idx)
            d800 = clf_b.update(now_ms=800.0, pcm_bytes=_room_hum_pcm16(100, seed=400 + idx), turn_id=idx)
            assert d800.state == TurnState.SPEAKING and d800.should_trigger_suggestions is False

            d900 = clf_b.update(now_ms=900.0, pcm_bytes=_room_hum_pcm16(100, seed=500 + idx), turn_id=idx)
            assert d900.state == TurnState.THINKING_PAUSE
            assert d900.reason == "thinking_pause_trigger"
            assert d900.should_trigger_suggestions is True

            for hold_ms in (1100.0, 1500.0, 2200.0):
                dh = clf_b.update(now_ms=hold_ms, pcm_bytes=_room_hum_pcm16(100, seed=int(hold_ms)), turn_id=idx)
                assert dh.state == TurnState.THINKING_PAUSE
                assert dh.reason == "thinking_pause_hold"
                assert dh.should_trigger_suggestions is False
                assert dh.should_commit_turn is False

    events = _read_jsonl(log_path)
    triggers = [e for e in events if e["type"] == "turn.transition" and e["payload"]["trigger_reason"] == "thinking_pause_trigger"]
    assert len(triggers) == len(hesitation_cases)
    print(f"  [METRICS] hesitant_tails: cases={len(hesitation_cases)}, triggers={len(triggers)}, jsonl_events={len(events)}")


# ---------------------------------------------------------------------------
# TEST 2B: Complete clause (>=900ms hold, >=1500ms TURN_END) & >=3500ms max_pause_timeout
# ---------------------------------------------------------------------------

def test_02b_complete_clause_and_max_pause_timeout() -> None:
    """Complete clause holds silently at 900ms and commits at 1500ms (`clause_complete_silence`);
    incomplete lingering silence auto-commits at 3500ms (`max_pause_timeout`).
    """
    with _session_bus("session-02b-complete-and-timeout") as (bus, log_path):
        # Complete clause
        clf_c = TurnClassifier(event_bus=bus)
        complete_text = "We reduced the user STT latency to 180ms yesterday."
        assert analyze_linguistic_tail(complete_text).clause_complete is True
        clf_c.update(now_ms=0.0, pcm_bytes=_speech_burst_pcm16(100, seed=601), transcript=complete_text, turn_id=1)

        d_c900 = clf_c.update(now_ms=900.0, pcm_bytes=_room_hum_pcm16(100, seed=602), turn_id=1)
        assert d_c900.state == TurnState.THINKING_PAUSE and d_c900.reason == "thinking_pause_hold"
        assert d_c900.should_trigger_suggestions is False and d_c900.should_commit_turn is False

        d_c1400 = clf_c.update(now_ms=1400.0, pcm_bytes=_room_hum_pcm16(100, seed=603), turn_id=1)
        assert d_c1400.state == TurnState.THINKING_PAUSE and d_c1400.should_commit_turn is False

        d_c1500 = clf_c.update(now_ms=1500.0, pcm_bytes=_room_hum_pcm16(100, seed=604), turn_id=1)
        assert d_c1500.state == TurnState.TURN_END
        assert d_c1500.reason == "clause_complete_silence"
        assert d_c1500.should_commit_turn is True

        d_c1900 = clf_c.update(now_ms=1900.0, pcm_bytes=_room_hum_pcm16(100, seed=605), turn_id=1)
        assert d_c1900.state == TurnState.TURN_END and d_c1900.reason == "idle" and d_c1900.should_commit_turn is False

        # Lingering silence >= 3500ms -> max_pause_timeout
        clf_e = TurnClassifier(event_bus=bus)
        clf_e.update(now_ms=0.0, pcm_bytes=_speech_burst_pcm16(100, seed=801), transcript="So the next step is to", turn_id=2)
        d_e900 = clf_e.update(now_ms=900.0, pcm_bytes=_room_hum_pcm16(100, seed=802), turn_id=2)
        assert d_e900.state == TurnState.THINKING_PAUSE and d_e900.should_trigger_suggestions is True

        d_e3400 = clf_e.update(now_ms=3400.0, pcm_bytes=_room_hum_pcm16(100, seed=803), turn_id=2)
        assert d_e3400.state == TurnState.THINKING_PAUSE and d_e3400.should_commit_turn is False

        d_e3500 = clf_e.update(now_ms=3500.0, pcm_bytes=_room_hum_pcm16(100, seed=804), turn_id=2)
        assert d_e3500.state == TurnState.TURN_END
        assert d_e3500.reason == "max_pause_timeout"
        assert d_e3500.should_commit_turn is True

    events = _read_jsonl(log_path)
    reasons = [e["payload"].get("trigger_reason") for e in events if e["type"] == "turn.transition"]
    assert "clause_complete_silence" in reasons and "max_pause_timeout" in reasons
    print(f"  [METRICS] complete_and_timeout: reasons={reasons}")


# ---------------------------------------------------------------------------
# TEST 2C: Late stt.user_final during THINKING_PAUSE (is_late_finalization)
# ---------------------------------------------------------------------------

def test_02c_late_user_final_during_thinking_pause() -> None:
    """Late `stt.user_final` arriving during `THINKING_PAUSE`:
    1. Must NOT bounce back to `SPEAKING`.
    2. Must NOT re-trigger `thinking_pause_trigger` when Deepgram finalization adds
       a comma before a trailing filler (`"Because the connection pool is, um"` vs
       interim `"Because the connection pool is um"`).
    """
    with _session_bus("session-02c-late-final") as (bus, log_path):
        clf = TurnClassifier(event_bus=bus)
        clf.update(
            now_ms=0.0,
            pcm_bytes=_speech_burst_pcm16(100, seed=701),
            transcript="Because the connection pool is um",
            is_final=False,
            turn_id=1,
        )
        d950 = clf.update(now_ms=950.0, pcm_bytes=_room_hum_pcm16(100, seed=702), turn_id=1)
        assert d950.state == TurnState.THINKING_PAUSE and d950.should_trigger_suggestions is True

        # Exact identical text late final -> must stay THINKING_PAUSE & hold
        d_exact = clf.update(
            now_ms=1050.0,
            pcm_bytes=b"",
            transcript="Because the connection pool is um",
            is_final=True,
            turn_id=1,
        )
        assert d_exact.state == TurnState.THINKING_PAUSE
        assert d_exact.should_trigger_suggestions is False

        # Realistic Deepgram finalization: inserts comma before filler (", um")
        d_comma = clf.update(
            now_ms=1150.0,
            pcm_bytes=b"",
            transcript="Because the connection pool is, um",
            is_final=True,
            turn_id=1,
        )
        bus.emit(
            "audit.probe",
            {
                "probe": "late_final_comma_before_filler",
                "interim_clean_text": d950.signals.clean_text,
                "final_clean_text": d_comma.signals.clean_text,
                "state": d_comma.state.value,
                "reason": d_comma.reason,
                "should_trigger_suggestions": d_comma.should_trigger_suggestions,
            },
            turn_id=1,
        )
        print(
            f"  [AUDIT-PROBE] late_final_comma: interim_clean={d950.signals.clean_text!r} -> "
            f"final_clean={d_comma.signals.clean_text!r}, state={d_comma.state.value}, "
            f"reason={d_comma.reason}, should_trigger={d_comma.should_trigger_suggestions}"
        )
        assert d_comma.state == TurnState.THINKING_PAUSE
        assert d_comma.should_trigger_suggestions is False, (
            f"Late Deepgram finalization with comma before filler falsely re-triggered suggestions! "
            f"interim_clean={d950.signals.clean_text!r}, final_clean={d_comma.signals.clean_text!r}"
        )


# ---------------------------------------------------------------------------
# TEST 3: 100 Hz HPF rejecting 50 Hz fan/hum vs real speech + threshold audit
# ---------------------------------------------------------------------------

def test_03_hpf_100hz_fan_hum_vs_real_speech() -> None:
    """Verify 2nd-order 100 Hz HPF rejects realistic 50 Hz fan/mains hum & 20 Hz rumble
    while accepting real speech, and audit exact HPF attenuation + high-amplitude leak edge.
    """
    with _session_bus("session-03-hpf-hum") as (bus, log_path):
        meter = HighPassRmsMeter(sample_rate=DEFAULT_SAMPLE_RATE, cutoff_hz=100.0)

        hum_rms_list: list[float] = []
        for idx in range(10):
            chunk = _room_hum_pcm16(
                100, hum_50_amp=0.06, hum_20_amp=0.05, noise_amp=0.003, phase_offset_s=idx * 0.1, seed=900 + idx
            )
            rms, is_sp = meter.process_pcm16(chunk)
            hum_rms_list.append(rms)
            assert is_sp is False, f"50Hz fan hum falsely triggered speech at chunk {idx}: rms={rms:.5f}"

        voice_chunk = _speech_burst_pcm16(
            100, amp=0.10, hum_50_amp=0.06, hum_20_amp=0.05, noise_amp=0.003, seed=950
        )
        voice_rms, voice_sp = meter.process_pcm16(voice_chunk)
        assert voice_sp is True and voice_rms > max(hum_rms_list) * 2.0

        clf = TurnClassifier(event_bus=bus)
        for idx in range(15):
            chunk = _pure_sine_pcm16(50.0, 0.08, duration_ms=100, phase_rad=2.0 * math.pi * 50.0 * (idx * 0.1))
            dec = clf.update(now_ms=float(idx * 100), pcm_bytes=chunk, turn_id=1)
            assert dec.state == TurnState.TURN_END and dec.reason == "idle"
        dec_v = clf.update(now_ms=1500.0, pcm_bytes=voice_chunk, transcript="Testing voice detection", turn_id=1)
        assert dec_v.state == TurnState.SPEAKING and dec_v.reason == "mic_speech_active"

        sweep_results: list[dict[str, Any]] = []
        for amp in (0.04, 0.06, 0.08, 0.10, 0.11, 0.12, 0.15, 0.20):
            probe_meter = HighPassRmsMeter()
            c1_rms, c1_sp = probe_meter.process_pcm16(_pure_sine_pcm16(50.0, amp, duration_ms=100))
            last_rms, last_sp = c1_rms, c1_sp
            for k in range(1, 5):
                last_rms, last_sp = probe_meter.process_pcm16(
                    _pure_sine_pcm16(50.0, amp, duration_ms=100, phase_rad=2.0 * math.pi * 50.0 * (k * 0.1))
                )
            sweep_results.append(
                {
                    "amp_50hz": amp,
                    "chunk1_rms": round(c1_rms, 5),
                    "chunk1_is_speech": c1_sp,
                    "steady_rms": round(last_rms, 5),
                    "steady_is_speech": last_sp,
                    "noise_floor_after": round(probe_meter.noise_floor_rms, 5),
                }
            )

        m_p0 = HighPassRmsMeter()
        r_p0, sp_p0 = m_p0.process_pcm16(_pure_sine_pcm16(50.0, 0.08, duration_ms=100, phase_rad=0.0))
        m_p90 = HighPassRmsMeter()
        r_p90, sp_p90 = m_p90.process_pcm16(_pure_sine_pcm16(50.0, 0.08, duration_ms=100, phase_rad=math.pi / 2.0))

        bus.emit(
            "audit.probe",
            {
                "probe": "hpf_50hz_amplitude_sweep",
                "normal_hum_max_rms": round(max(hum_rms_list), 5),
                "voice_over_hum_rms": round(voice_rms, 5),
                "sweep": sweep_results,
                "phase_transient": {
                    "phase0_rms": round(r_p0, 5),
                    "phase0_is_speech": sp_p0,
                    "phase90_rms": round(r_p90, 5),
                    "phase90_is_speech": sp_p90,
                },
            },
            turn_id=1,
        )
        leaking_amps = [r["amp_50hz"] for r in sweep_results if r["steady_is_speech"]]
        print(
            f"  [METRICS] hpf_100hz: hum_max_rms={max(hum_rms_list):.5f}, voice_rms={voice_rms:.5f} | "
            f"[AUDIT-PROBE] 50Hz leak amps={leaking_amps}, phase90_speech={sp_p90} (rms={r_p90:.5f})"
        )

    assert len(_read_jsonl(log_path)) >= 3


# ---------------------------------------------------------------------------
# TEST 4A: Partner backchannel ("yeah", "uh-huh", "okay", "mm-hmm") at realistic durations
# ---------------------------------------------------------------------------

def test_04a_partner_backchannel_ignored_realistic_duration() -> None:
    """Partner backchannels ("yeah", "uh-huh", "okay", "mm-hmm") during user pause
    with realistic spoken duration (350-420ms) MUST be ignored and NEVER commit turn.
    """
    with _session_bus("session-04a-backchannel-realistic") as (bus, log_path):
        clf = TurnClassifier(event_bus=bus)
        clf.update(
            now_ms=0.0,
            pcm_bytes=_speech_burst_pcm16(100, seed=41),
            transcript="So for the local server we use",
            turn_id=1,
        )
        d_pause = clf.update(now_ms=950.0, pcm_bytes=_room_hum_pcm16(100, seed=42), turn_id=1)
        assert d_pause.state == TurnState.THINKING_PAUSE

        results: list[dict[str, Any]] = []
        for bc_text, dur_ms in (("yeah", 350.0), ("uh-huh", 350.0), ("okay", 420.0), ("mm-hmm", 380.0)):
            detected = is_partner_backchannel(bc_text, dur_ms)
            stripped = strip_fillers(bc_text)
            results.append(
                {
                    "text": bc_text,
                    "duration_ms": dur_ms,
                    "after_strip_fillers": stripped,
                    "is_partner_backchannel": detected,
                }
            )
        bus.emit("audit.probe", {"probe": "backchannel_strip_fillers_corruption", "cases": results}, turn_id=1)

        # Feed each backchannel into live TurnClassifier
        d_uh = clf.update(
            now_ms=1200.0,
            pcm_bytes=_room_hum_pcm16(100, seed=43),
            partner_text="uh-huh",
            partner_speaking_ms=350.0,
            turn_id=1,
        )
        print(
            f"  [AUDIT-PROBE] backchannels_350ms={[(r['text'], r['after_strip_fillers'], r['is_partner_backchannel']) for r in results]}, "
            f"live_uh_huh_decision=({d_uh.state.value}, {d_uh.reason}, commit={d_uh.should_commit_turn})"
        )
        assert all(r["is_partner_backchannel"] is True for r in results), (
            f"Listed backchannel phrases failed is_partner_backchannel at realistic >=300ms duration: {results}"
        )
        assert d_uh.state == TurnState.THINKING_PAUSE and d_uh.should_commit_turn is False


# ---------------------------------------------------------------------------
# TEST 4B: Partner takeover (`partner_takeover_gap`) + StageRouter + parity audit
# ---------------------------------------------------------------------------

def test_04b_partner_takeover_and_stage_router_parity() -> None:
    """Verify short backchannels ("yeah", "okay") are ignored, substantive partner takeover
    commits turn (`partner_takeover_gap`), StageRouter routes present->qa->negotiate,
    and audit cross-module backchannel parity between `turn_classifier` and `stage_router`.
    """
    with _session_bus("session-04b-takeover-and-stage") as (bus, log_path):
        clf = TurnClassifier(event_bus=bus)
        router = StageRouter(initial_stage="present", dwell_turns=2)

        clf.update(
            now_ms=0.0,
            pcm_bytes=_speech_burst_pcm16(100, seed=41),
            transcript="So for the local server we use",
            turn_id=1,
        )
        d_pause = clf.update(now_ms=950.0, pcm_bytes=_room_hum_pcm16(100, seed=42), turn_id=1)
        assert d_pause.state == TurnState.THINKING_PAUSE and d_pause.should_trigger_suggestions is True

        for offset_ms, bc_text, dur_ms in (
            (1100.0, "yeah", 350.0),
            (1300.0, "okay", 420.0),
            (1450.0, "uh-huh", 220.0),  # < 300ms fallback mask
        ):
            assert is_partner_backchannel(bc_text, dur_ms) is True
            bus.emit(
                "stt.partner_final",
                {"turn_id": 1, "speaker": "Partner", "text_en": bc_text, "speech_ms": dur_ms, "is_backchannel": True},
                turn_id=1,
            )
            d_bc = clf.update(
                now_ms=offset_ms,
                pcm_bytes=_room_hum_pcm16(100, seed=int(offset_ms)),
                partner_text=bc_text,
                partner_speaking_ms=dur_ms,
                turn_id=1,
            )
            assert d_bc.state == TurnState.THINKING_PAUSE and d_bc.should_commit_turn is False
            st_bc = router.update(partner_text=bc_text, now_ms=offset_ms)
            assert st_bc.changed is False and st_bc.reason == "backchannel_ignored"

        takeover_text = "Wait, can you explain how much the Enterprise plan costs?"
        assert is_partner_backchannel(takeover_text, 1200.0) is False
        bus.emit(
            "stt.partner_final",
            {"turn_id": 1, "speaker": "Partner", "text_en": takeover_text, "speech_ms": 1200.0, "is_backchannel": False},
            turn_id=1,
        )
        d_takeover = clf.update(
            now_ms=1700.0,
            pcm_bytes=_room_hum_pcm16(100, seed=49),
            partner_text=takeover_text,
            partner_speaking_ms=1200.0,
            turn_id=1,
        )
        assert d_takeover.state == TurnState.TURN_END
        assert d_takeover.reason == "partner_takeover_gap"
        assert d_takeover.should_commit_turn is True

        st_qa = router.update(partner_text=takeover_text, now_ms=1700.0)
        assert st_qa.stage == "qa" and st_qa.changed is True and st_qa.reason == "neutral_price_inquiry"
        bus.emit("stage.changed", st_qa.to_dict(), turn_id=1)

        st_neg = router.update(
            partner_text="That is too expensive, our budget is only 800k per seat.",
            node_type="boundary",
            now_ms=3000.0,
        )
        assert st_neg.stage == "negotiate" and st_neg.changed is True
        bus.emit("stage.changed", st_neg.to_dict(), turn_id=2)

        parity_samples = [
            ("understood", 450.0),
            ("fair enough", 450.0),
            ("all good", 400.0),
            ("vâng", 400.0),
            ("ok anh", 450.0),
        ]
        mismatches: list[dict[str, Any]] = []
        for phrase, dur in parity_samples:
            tc_bc = is_partner_backchannel(phrase, dur)
            probe_router = StageRouter(initial_stage="present")
            sr_dec = probe_router.update(partner_text=phrase)
            sr_bc = sr_dec.reason == "backchannel_ignored"
            if tc_bc != sr_bc:
                mismatches.append(
                    {
                        "phrase": phrase,
                        "duration_ms": dur,
                        "turn_classifier_is_backchannel": tc_bc,
                        "stage_router_is_backchannel": sr_bc,
                    }
                )
        bus.emit("audit.probe", {"probe": "backchannel_cross_module_parity", "mismatches": mismatches}, turn_id=2)
        print(
            f"  [METRICS] takeover_and_stage: takeover={d_takeover.reason}, stage=present->qa->negotiate | "
            f"[AUDIT-PROBE] backchannel_parity_mismatches={len(mismatches)}: {[m['phrase'] for m in mismatches]}"
        )

    events = _read_jsonl(log_path)
    assert any(e["type"] == "turn.transition" and e["payload"]["trigger_reason"] == "partner_takeover_gap" for e in events)


# ---------------------------------------------------------------------------
# TEST 5: Vietnamese-accented Phonetic Voice-Lock vs 2-Word Off-Script Guard
# ---------------------------------------------------------------------------

def test_05_vietnamese_accent_voice_lock_and_off_script_guard() -> None:
    """Test:
    - Vietnamese-accented Phonetic Voice-Lock (dropped final consonants, ph/f/p, th/t).
    - 2-Word Off-Script Guard: 1 divergent word does NOT fire off_script; >=2 divergent
      complete words reject lock cleanly & emit `off_script=True`; recovery restores `on_script_recovered`.
    - Audit probes: 4-char dropped-final threshold, phonetic p/b/f/ph collision, and
      empty-prefix 1.2s suppression window.
    """
    with _session_bus("session-05-voice-lock-offscript") as (bus, log_path):
        sim_fixed = token_similarity("fix", "fixed")
        sim_checkout = token_similarity("checkou", "checkout")
        sim_focus = token_similarity("pocus", "focus")
        sim_phocus = token_similarity("phocus", "focus")
        sim_pipeline = token_similarity("fipeline", "pipeline")
        sim_through = token_similarity("trough", "through")
        sim_think = token_similarity("tink", "think")

        for name, val in (
            ("fix/fixed", sim_fixed),
            ("checkou/checkout", sim_checkout),
            ("pocus/focus", sim_focus),
            ("phocus/focus", sim_phocus),
            ("fipeline/pipeline", sim_pipeline),
            ("trough/through", sim_through),
            ("tink/think", sim_think),
        ):
            assert val >= VOICE_LOCK_THRESHOLD, f"{name}: {val:.3f} < {VOICE_LOCK_THRESHOLD}"

        accent_cases = [
            (
                "dropped_final_consonants",
                "Last week we",
                [
                    (1, "fixed the checkout button on Safari mobile."),
                    (2, "deployed the enterprise billing dashboard."),
                    (3, "scheduled the onboarding workshop with HR."),
                ],
                "Last week we fix the checkou button",
                1,
            ),
            (
                "ph_f_p_shift",
                "Now let us",
                [
                    (1, "focus on pipeline latency benchmarks first."),
                    (2, "review database backup retention policies."),
                    (3, "confirm stakeholder calendar availability."),
                ],
                "Now let us pocus on fipeline",
                1,
            ),
            (
                "th_t_shift",
                "We should walk",
                [
                    (1, "through the architecture diagram step by step."),
                    (2, "over customer pricing tiers and SLA terms."),
                    (3, "around the quarterly marketing campaign plan."),
                ],
                "We should walk trough the architecture",
                1,
            ),
        ]

        for turn_idx, (case_name, prefix, branches, accented_stt, expected_bid) in enumerate(accent_cases, start=1):
            aligner = TranscriptAligner()
            aligner.set_offered_branches(branches, prefix)
            upd = aligner.process_stt_snapshot(accented_stt, is_final=False)
            bus.emit(
                "branch.locked",
                {
                    "turn_id": turn_idx,
                    "case": case_name,
                    "spoken": accented_stt,
                    "voice_locked_branch_id": upd.voice_locked_branch_id,
                    "voice_locked_text": upd.voice_locked_text,
                    "off_script": upd.off_script,
                    "consumed_words": upd.consumed_words,
                },
                turn_id=turn_idx,
            )
            assert upd.voice_locked_branch_id == expected_bid, f"{case_name}: got {upd}"
            assert upd.off_script is False

        # 2-Word Off-Script Guard test (truly unrelated words vs offered branches)
        guard_aligner = TranscriptAligner()
        guard_prefix = "Next we can"
        guard_branches = [
            (1, "optimize Deepgram Nova-3 latency using keyterms."),
            (2, "verify RTX 3050 memory under 2.4 gigabytes."),
            (3, "schedule the pilot onboarding call tomorrow."),
        ]
        guard_aligner.set_offered_branches(guard_branches, guard_prefix)

        # 1st unrelated word -> MUST NOT fire off_script
        u_one_wrong = guard_aligner.process_stt_snapshot("Next we can completely ", is_final=False)
        assert u_one_wrong.voice_locked_branch_id is None
        assert u_one_wrong.off_script is False

        # 2nd unrelated complete word -> MUST reject lock cleanly & fire off_script=True
        u_two_wrong = guard_aligner.process_stt_snapshot("Next we can completely abandon ", is_final=False)
        assert u_two_wrong.voice_locked_branch_id is None
        assert u_two_wrong.off_script is True
        assert u_two_wrong.off_script_word == "abandon"
        bus.emit(
            "gate.decision",
            {
                "turn_id": 10,
                "gate_type": "off_script_guard",
                "decision": "OFF_SCRIPT_CONFIRMED",
                "detail": f"word={u_two_wrong.off_script_word}",
            },
            turn_id=10,
        )

        # Reversible recovery (FR-12): STT self-corrects back onto branch word
        u_recover = guard_aligner.process_stt_snapshot("Next we can schedule ", is_final=False)
        assert u_recover.off_script is False
        assert u_recover.on_script_recovered is True or u_recover.voice_locked_branch_id == 3

        # AUDIT PROBES
        short_drop_sims = {
            "fas/fast": round(token_similarity("fas", "fast"), 4),
            "tes/test": round(token_similarity("tes", "test"), 4),
            "cos/cost": round(token_similarity("cos", "cost"), 4),
        }
        collision_sims = {
            "fast/past": round(token_similarity("fast", "past"), 4),
            "patch/batch": round(token_similarity("patch", "batch"), 4),
            "fail/bail": round(token_similarity("fail", "bail"), 4),
            "pivot/pilot": round(token_similarity("pivot", "pilot"), 4),
        }
        proactive_aligner = TranscriptAligner()
        proactive_aligner.set_offered_branches(
            [
                (1, "Fluencieer runs Qwen2.5 locally on your laptop."),
                (2, "Deepgram Nova-3 achieves 180ms streaming latency."),
            ],
            spoken_prefix="",
        )
        u_proactive_immediate = proactive_aligner.process_stt_snapshot(
            "Fluencieer runs Qwen2.5", is_final=False
        )
        bus.emit(
            "audit.probe",
            {
                "probe": "alignment_edge_cases",
                "short_4char_dropped_final_sims": short_drop_sims,
                "phonetic_collision_sims": collision_sims,
                "proactive_empty_prefix_immediate_lock": {
                    "voice_locked_branch_id": u_proactive_immediate.voice_locked_branch_id,
                    "display_script": u_proactive_immediate.display_script,
                },
            },
            turn_id=11,
        )
        print(
            f"  [METRICS] voice_lock: sims=(fix={sim_fixed:.2f}, pocus={sim_focus:.2f}, trough={sim_through:.2f}), "
            f"off_script_2word={u_two_wrong.off_script}, recovered={u_recover.on_script_recovered or u_recover.voice_locked_branch_id == 3} | "
            f"[AUDIT-PROBE] 4char_drops={short_drop_sims}, collisions={collision_sims}, "
            f"proactive_empty_prefix_lock={u_proactive_immediate.voice_locked_branch_id}"
        )

    assert len(_read_jsonl(log_path)) >= 5


# ---------------------------------------------------------------------------
# TEST 6A: Pure Silence Gate on natural English out-of-doc question
# ---------------------------------------------------------------------------

async def test_06a_pure_silence_gate_natural_question() -> None:
    """Natural English out-of-doc question (`Where is the cafeteria parking lot for Friday lunch pasta?`)
    with 0.0 cosine similarity MUST trigger Pure Silence Gate (`out_of_doc=True`, 0 slots, 0 LLM calls).
    """
    with _session_bus("session-06a-silence-natural-question") as (bus, log_path):
        graph = _build_fluencieer_graph()
        ctx = ContextManager(today_provider=lambda: date(2027, 1, 2), event_bus=bus)
        ctx._graph_retriever = GraphRetriever(embedder=_DomainEmbedder(), event_bus=bus)
        assert ctx.set_knowledge_graph(graph) == 5

        http_calls = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls
            http_calls += 1
            return httpx.Response(200, content=_sse_body(["Should", " never", " run."]))

        ood_query = "Where is the cafeteria parking lot for Friday lunch pasta?"
        slot_prompts_ood = ctx.build_intent_branch_prompts(
            ood_query, num_slots=3, turn_id=1, stage="present"
        )
        sub = ctx.last_subgraph
        bus.emit(
            "audit.probe",
            {
                "probe": "pure_silence_gate_2letter_stopword_leak",
                "query": ood_query,
                "out_of_doc": sub.out_of_doc if sub else None,
                "max_cosine": sub.max_cosine if sub else None,
                "top_bm25": sub.top_bm25 if sub else None,
                "slot_prompts_count": len(slot_prompts_ood),
                "selected_seed_id": sub.seed_node_id if sub else None,
            },
            turn_id=1,
        )
        print(
            f"  [AUDIT-PROBE] natural_ood_question: max_cosine={sub.max_cosine if sub else None}, "
            f"top_bm25={sub.top_bm25 if sub else None}, out_of_doc={sub.out_of_doc if sub else None}, "
            f"slot_prompts={len(slot_prompts_ood)}"
        )
        assert slot_prompts_ood == [], (
            f"Pure Silence Gate failed to abstain on out-of-doc natural question! "
            f"max_cosine={sub.max_cosine if sub else None}, top_bm25={sub.top_bm25 if sub else None}, "
            f"got {len(slot_prompts_ood)} slot prompts (seed={sub.seed_node_id if sub else None})"
        )

        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(_handler)
        ) as client:
            engine = BranchEngine(lambda: client, GlossTrie(), DiagnosticsBuffer(), num_slots=3, event_bus=bus)
            res = await engine.generate_branches(
                request_id="req-silence-nat",
                prompt="",
                spoken_prefix=ood_query,
                slot_prompts=slot_prompts_ood,
                turn_id=1,
            )
            assert res.abstained is True and res.branches == [] and http_calls == 0


# ---------------------------------------------------------------------------
# TEST 6B: Pure Silence Gate (content-only + BM25-only) & 2B Present-stage boundary demotion
# ---------------------------------------------------------------------------

async def test_06b_silence_gate_and_2b_present_boundary_demotion() -> None:
    """Verify:
    - Pure Silence Gate abstains cleanly (`out_of_doc=True`, `abstained=True`, 0 branches, 0 HTTP calls)
      on an out-of-doc query (both embedded & BM25-only offline fallback).
    - 2B Present-stage boundary demotion: in `stage="present"` without explicit boundary intent,
      `boundary` node is demoted (`0.65x` seed / `0.55x` neighbor) vs `negotiate`, explicit pricing query,
      and active `change:gap`.
    """
    with _session_bus("session-06b-silence-and-boundary") as (bus, log_path):
        graph = _build_fluencieer_graph()
        ctx = ContextManager(today_provider=lambda: date(2027, 1, 2), event_bus=bus)
        ctx._graph_retriever = GraphRetriever(embedder=_DomainEmbedder(), event_bus=bus)
        assert ctx.set_knowledge_graph(graph) == 5

        http_calls = 0

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal http_calls
            http_calls += 1
            return httpx.Response(200, content=_sse_body(["Should", " never", " run."]))

        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(_handler)
        ) as client:
            engine = BranchEngine(lambda: client, GlossTrie(), DiagnosticsBuffer(), num_slots=3, event_bus=bus)

            ood_query = "Cafeteria parking directions Friday lunch pasta recipe?"
            slot_prompts_ood = ctx.build_intent_branch_prompts(
                ood_query, num_slots=3, turn_id=1, stage="present"
            )
            assert slot_prompts_ood == [], f"Expected [] for out-of-doc query, got {len(slot_prompts_ood)}"
            assert ctx.last_subgraph is not None and ctx.last_subgraph.out_of_doc is True
            assert ctx.last_silence_gate is not None and ctx.last_silence_gate["abstained"] is True

            res_silence = await engine.generate_branches(
                request_id="req-silence-1",
                prompt="",
                spoken_prefix=ood_query,
                slot_prompts=slot_prompts_ood,
                turn_id=1,
            )
            assert res_silence.abstained is True
            assert res_silence.mode == "SILENCE"
            assert res_silence.branches == []
            assert http_calls == 0

        # BM25-only offline fallback
        bm25_ret = GraphRetriever(embedder=_NullEmbedder(), event_bus=bus)
        bm25_ret.ingest(_build_fluencieer_graph())
        bm25_ood = bm25_ret.retrieve_subgraph(ood_query, turn_id=2, stage="present")
        assert bm25_ood is not None and bm25_ood.out_of_doc is True and bm25_ood.embed_backend == "bm25_only"

        # 2B Present-stage boundary demotion
        demote_graph = _build_fluencieer_graph()
        ret = GraphRetriever(embedder=_DomainEmbedder(), event_bus=bus)
        ret.ingest(demote_graph)

        pitch_query = "Tell me about Fluencieer capabilities for our meeting"
        sub_present = ret.retrieve_subgraph(pitch_query, max_neighbors=2, turn_id=3, stage="present")
        assert sub_present is not None and not sub_present.out_of_doc
        assert sub_present.seed_node_id == "n_subject"
        assert "n_boundary_price" not in sub_present.neighbor_ids, (
            f"2B Present-stage boundary demotion failed: {sub_present.neighbor_ids}"
        )
        assert all("1.2M VND" not in a for a in sub_present.slot_anchors)

        # Same query in `negotiate` stage -> boundary NOT demoted
        sub_negotiate = ret.retrieve_subgraph(pitch_query, max_neighbors=2, turn_id=4, stage="negotiate")
        assert sub_negotiate is not None
        assert "n_boundary_price" in sub_negotiate.neighbor_ids

        # Explicit pricing query in `present` stage (without "What is" prefix) -> NOT demoted
        sub_explicit_price = ret.retrieve_subgraph(
            "Explain Fluencieer Enterprise pricing and SLA limit",
            max_neighbors=2,
            turn_id=5,
            stage="present",
        )
        assert sub_explicit_price is not None and sub_explicit_price.seed_node_id == "n_boundary_price"

        # Active `change:gap` on boundary -> NEVER demoted even in `present` stage
        boundary_node = demote_graph.node_by_id("n_boundary_price")
        assert boundary_node is not None
        boundary_node.set_change("gap", doc_value="1.2M VND/seat", live_value="800k VND/seat")
        sub_gap_present = ret.retrieve_subgraph(pitch_query, max_neighbors=2, turn_id=6, stage="present")
        assert sub_gap_present is not None
        assert (
            sub_gap_present.seed_node_id == "n_boundary_price"
            or "n_boundary_price" in sub_gap_present.neighbor_ids
        )

        ret_clean = GraphRetriever(embedder=_DomainEmbedder(), event_bus=bus)
        ret_clean.ingest(_build_fluencieer_graph())
        sub_none_stage = ret_clean.retrieve_subgraph(pitch_query, max_neighbors=2, turn_id=7, stage=None)
        bus.emit(
            "audit.probe",
            {
                "probe": "present_boundary_demotion_comparison",
                "present_neighbors": sub_present.neighbor_ids,
                "negotiate_neighbors": sub_negotiate.neighbor_ids,
                "stage_none_neighbors": sub_none_stage.neighbor_ids if sub_none_stage else [],
                "explicit_price_seed": sub_explicit_price.seed_node_id,
                "active_gap_seed": sub_gap_present.seed_node_id,
                "active_gap_neighbors": sub_gap_present.neighbor_ids,
                "silence_thresholds": {
                    "cosine": SILENCE_COSINE_THRESHOLD,
                    "bm25_raw": SILENCE_BM25_RAW_THRESHOLD,
                    "bm25_only": SILENCE_BM25_ONLY_THRESHOLD,
                },
            },
            turn_id=7,
        )
        print(
            f"  [METRICS] silence_and_boundary: ood_abstained={res_silence.abstained}, http_calls={http_calls}, "
            f"present_nbrs={sub_present.neighbor_ids}, negotiate_nbrs={sub_negotiate.neighbor_ids}, "
            f"stage_none_nbrs={sub_none_stage.neighbor_ids if sub_none_stage else []}, "
            f"gap_seed={sub_gap_present.seed_node_id}"
        )

    events = _read_jsonl(log_path)
    assert any(e["type"] == "silence.gate" and e["payload"]["abstained"] is True for e in events)
    assert any(e["type"] == "branches.generated" and e["payload"]["mode"] == "SILENCE" for e in events)


async def test_06c_explicit_boundary_what_is_query_priority() -> None:
    """Explicit pricing/SLA question starting with 'What is ...' in `present` stage
    MUST infer `boundary` intent (not generic `subject`) and select `n_boundary_price`.
    """
    with _session_bus("session-06c-boundary-what-is-priority") as (bus, log_path):
        ret = GraphRetriever(embedder=_DomainEmbedder(), event_bus=bus)
        ret.ingest(_build_fluencieer_graph())
        query = "What is the Fluencieer Enterprise pricing and SLA limit?"
        inferred = ret._infer_query_node_type(query)
        sub = ret.retrieve_subgraph(query, max_neighbors=2, turn_id=1, stage="present")
        bus.emit(
            "audit.probe",
            {
                "probe": "query_type_pattern_order_hijack",
                "query": query,
                "inferred_type": inferred,
                "selected_seed_id": sub.seed_node_id if sub else None,
                "seed_node_type": sub.seed_node_type if sub else None,
            },
            turn_id=1,
        )
        print(
            f"  [AUDIT-PROBE] boundary_what_is: inferred_type={inferred!r}, "
            f"selected_seed={sub.seed_node_id if sub else None!r} (expected='n_boundary_price')"
        )
        assert inferred == "boundary", f"Expected inferred_type='boundary' for {query!r}, got {inferred!r}"
        assert sub is not None and sub.seed_node_id == "n_boundary_price", (
            f"Expected n_boundary_price seed for explicit pricing question, got {sub.seed_node_id if sub else None}"
        )


# ---------------------------------------------------------------------------
# TEST 7: Cross-chain recently_offered_branches anti-repeat (>0.75 rejected)
# ---------------------------------------------------------------------------

async def test_07_cross_chain_recently_offered_anti_repeat() -> None:
    """Verify cross-chain `recently_offered_branches` anti-repeat (`>0.75` overlap rejected),
    exact boundary (0.75 kept vs 0.80 rejected), spoken-prefix anti-repeat (`>0.65`),
    and audit the EventBus `anti_repeat.threshold` telemetry field!
    """
    with _session_bus("session-07-anti-repeat-chain") as (bus, log_path):
        diag = DiagnosticsBuffer()
        trie = GlossTrie({"latency": "độ trễ", "soak test": "kiểm thử bền bỉ"})

        chain1_replies = [
            ["Deepgram", " Nova-3", " reduced", " user", " STT", " latency", " to", " 180ms."],
            ["Qwen2.5", " runs", " locally", " under", " 2.4", " GB", " VRAM", " on", " RTX", " 3050."],
            ["Make-Before-Break", " WSS", " rotation", " prevents", " dropped", " captions", " every", " nine", " minutes."],
        ]
        chain2_replies = [
            ["Qwen2.5", " runs", " locally", " under", " 2.4", " GB", " VRAM", " on", " RTX", " 3050", " smoothly."],
            ["The", " Make-Before-Break", " WSS", " rotation", " prevents", " dropped", " captions", " every", " nine", " minutes."],
            ["Next", " we", " schedule", " a", " two-week", " pilot", " onboarding", " workshop", " with", " your", " team."],
        ]
        chain3_replies = [
            ["Pilot", " onboarding", " workshop", " finishes."],
            ["Pilot", " onboarding", " workshop", " covers", " tomorrow."],
            ["We", " tested", " Deepgram", " latency", " yesterday."],
        ]

        call_round = {"n": 1}

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            sid = body["id_slot"]
            if call_round["n"] == 1:
                toks = chain1_replies[sid]
            elif call_round["n"] == 2:
                toks = chain2_replies[sid]
            else:
                toks = chain3_replies[sid]
            return httpx.Response(200, content=_sse_body(toks))

        slot_prompts = [
            SlotPrompt(
                prompt=f"SHARED_HEAD\nSlot {i}",
                intent_label=f"Slot{i}",
                from_rag=True,
                shared_head="SHARED_HEAD",
                slot_tail=f"\nSlot {i}",
            )
            for i in range(3)
        ]

        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(_handler)
        ) as client:
            engine = BranchEngine(lambda: client, trie, diag, num_slots=3, event_bus=bus)

            res1 = await engine.generate_branches(
                request_id="req-chain-1",
                prompt="SHARED_HEAD",
                spoken_prefix="Let me explain our architecture",
                slot_prompts=slot_prompts,
                turn_id=1,
                kind="pause",
            )
            assert len(res1.branches) == 3
            offered_c1 = [b.en for b in res1.branches]

            call_round["n"] = 2
            res2 = await engine.generate_branches(
                request_id="req-chain-2",
                prompt="SHARED_HEAD",
                spoken_prefix="Let me explain our architecture. Deepgram Nova-3 reduced user STT latency to 180ms.",
                recently_offered_branches=offered_c1,
                slot_prompts=slot_prompts,
                turn_id=1,
                kind="chained",
            )
            assert len(res2.branches) == 1
            assert "pilot onboarding workshop" in res2.branches[0].en.lower()

            ref_b = "Pilot onboarding workshop covers hotwords calibration."
            ov_75 = _spoken_overlap_ratio("Pilot onboarding workshop finishes.", ref_b)
            ov_80 = _spoken_overlap_ratio("Pilot onboarding workshop covers tomorrow.", ref_b)
            assert abs(ov_75 - 0.75) < 1e-6 and abs(ov_80 - 0.80) < 1e-6

            call_round["n"] = 3
            res3 = await engine.generate_branches(
                request_id="req-chain-3",
                prompt="SHARED_HEAD",
                spoken_prefix="We tested Deepgram latency yesterday",
                recently_offered_branches=[ref_b],
                slot_prompts=slot_prompts,
                turn_id=2,
                kind="chained",
            )
            assert len(res3.branches) == 1
            assert res3.branches[0].en == "Pilot onboarding workshop finishes."

        cc_dec = clean_complete_sentence("Qwen2.5-3B stays under 2.4 GB VRAM on RTX 3050.", False)
        assert cc_dec == "Qwen2.5-3B stays under 2.4 GB VRAM on RTX 3050."
        cc_echo = clean_complete_sentence(
            "Now I'll show you Fluencieer's local teleprompter pipeline.",
            False,
            spoken_prefix="Okay. Now I will introduce",
        )
        assert not cc_echo.lower().startswith("now i'll show you")

    events = _read_jsonl(log_path)
    branch_evts = [e for e in events if e["type"] == "branches.generated"]
    assert len(branch_evts) == 3

    chain2_slots = branch_evts[1]["payload"]["slots"]
    assert chain2_slots[0]["drop_reason"] == "anti_repeat"
    assert chain2_slots[0]["anti_repeat"]["reference_source"] == "recently_offered"
    assert chain2_slots[0]["anti_repeat"]["overlap_ratio"] > RECENT_OFFERED_OVERLAP_REJECT_THRESHOLD
    assert chain2_slots[1]["drop_reason"] == "anti_repeat"
    assert chain2_slots[1]["anti_repeat"]["reference_source"] == "recently_offered"
    assert chain2_slots[2]["dropped"] is False

    logged_thresh_for_recent = chain2_slots[0]["anti_repeat"]["threshold"]
    print(
        f"  [METRICS] cross_chain_anti_repeat: chain1={len(res1.branches)}, chain2_kept={len(res2.branches)}, "
        f"chain3_boundary(0.75 kept, 0.80 dropped)={len(res3.branches)} | "
        f"[AUDIT-PROBE] logged_threshold_for_recently_offered={logged_thresh_for_recent} "
        f"(expected={RECENT_OFFERED_OVERLAP_REJECT_THRESHOLD}, spoken_const={SPOKEN_OVERLAP_REJECT_THRESHOLD})"
    )


# ---------------------------------------------------------------------------
# TEST 8: Full end-to-end realistic multi-turn meeting trace (single JSONL)
# ---------------------------------------------------------------------------

async def test_08_end_to_end_realistic_meeting_trace() -> None:
    """Integrated multi-turn meeting trace combining PCM16 waveforms, incremental STT,
    TurnClassifier, TranscriptAligner, StageRouter, ContextManager/GraphRetriever,
    and BranchEngine on one `SessionEventBus` JSONL recording.
    """
    with _session_bus("session-08-e2e-meeting") as (bus, log_path):
        clf = TurnClassifier(event_bus=bus)
        aligner = TranscriptAligner()
        router = StageRouter(initial_stage="present", dwell_turns=2)
        ctx = ContextManager(today_provider=lambda: date(2027, 1, 2), event_bus=bus)
        ctx._graph_retriever = GraphRetriever(embedder=_DomainEmbedder(), event_bus=bus)
        graph = _build_fluencieer_graph()
        ctx.set_knowledge_graph(graph)
        bus.emit("graph.built", {"builder": graph.builder, "graph": graph.to_dict()})

        diag = DiagnosticsBuffer()
        trie = GlossTrie({"latency": "độ trễ", "keyterm": "từ khóa"})

        mock_reply_queue: list[list[list[str]]] = [
            [
                ["Deepgram", " Nova-3", " reduced", " user", " STT", " latency", " to", " 180ms."],
                ["The", " 100Hz", " high-pass", " filter", " rejects", " laptop", " fan", " hum."],
                ["Qwen2.5", " runs", " under", " 2.4", " GB", " VRAM", " on", " RTX", " 3050."],
            ],
            [
                ["The", " 100Hz", " high-pass", " filter", " rejects", " laptop", " fan", " hum."],
                ["Make-Before-Break", " WSS", " rotation", " prevents", " dropped", " captions", " on", " Meet."],
                ["Next", " we", " can", " review", " the", " two-week", " pilot", " rollout."],
            ],
        ]
        batch_idx = {"i": 0}

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            sid = body["id_slot"]
            batch = mock_reply_queue[min(batch_idx["i"], len(mock_reply_queue) - 1)]
            return httpx.Response(200, content=_sse_body(batch[sid]))

        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(_handler)
        ) as client:
            engine = BranchEngine(lambda: client, trie, diag, num_slots=3, event_bus=bus)

            # ---- TURN 1 (present): Continuous fluent opening -> complete clause -> 1500ms TURN_END ----
            turn1_deltas = {
                0.0: "Fluencieer runs Qwen2.5",
                300.0: "Fluencieer runs Qwen2.5 locally on 127.0.0.1",
                700.0: "Fluencieer runs Qwen2.5 locally on 127.0.0.1 so meeting documents never leave the laptop.",
            }
            for tick in range(0, 1000, 100):
                pcm = _room_hum_pcm16(100, seed=tick) if tick in {400, 500} else _speech_burst_pcm16(100, seed=tick)
                txt = turn1_deltas.get(float(tick))
                d = clf.update(now_ms=float(tick), pcm_bytes=pcm, transcript=txt, turn_id=1)
                assert d.state == TurnState.SPEAKING
            d_t1_900 = clf.update(now_ms=1800.0, pcm_bytes=_room_hum_pcm16(100, seed=18), turn_id=1)
            assert d_t1_900.state == TurnState.THINKING_PAUSE and d_t1_900.should_trigger_suggestions is False
            d_t1_1500 = clf.update(now_ms=2400.0, pcm_bytes=_room_hum_pcm16(100, seed=24), turn_id=1)
            assert d_t1_1500.state == TurnState.TURN_END and d_t1_1500.reason == "clause_complete_silence"
            ctx.mark_spoken_covered(d_t1_1500.signals.clean_text, is_turn_end=True, turn_id=1)
            ctx.commit_user_turn(d_t1_1500.signals.clean_text, turn_id=1)

            # ---- TURN 2 (present): Hesitant pause -> 900ms trigger -> backchannel -> late final -> VN voice-lock -> chained anti-repeat ----
            t2_text = "For speech recognition we use, um, because"
            clf.update(now_ms=3000.0, pcm_bytes=_speech_burst_pcm16(100, seed=30), transcript=t2_text, turn_id=2)
            assert clf.update(now_ms=3500.0, pcm_bytes=_room_hum_pcm16(100, seed=35), turn_id=2).state == TurnState.SPEAKING
            d_t2_trig = clf.update(now_ms=3900.0, pcm_bytes=_room_hum_pcm16(100, seed=39), turn_id=2)
            assert d_t2_trig.state == TurnState.THINKING_PAUSE and d_t2_trig.should_trigger_suggestions is True

            clean_t2 = strip_fillers(t2_text)
            sp_t2 = ctx.build_intent_branch_prompts(clean_t2, num_slots=3, turn_id=2, stage=router.stage)
            assert len(sp_t2) == 3
            assert ctx.last_subgraph is not None and "n_boundary_price" not in ctx.last_subgraph.neighbor_ids
            batch_idx["i"] = 0
            res_t2 = await engine.generate_branches(
                request_id="e2e-t2-pause",
                prompt=sp_t2[0].shared_head,
                spoken_prefix=clean_t2,
                slot_prompts=sp_t2,
                turn_id=2,
                waterfall_prefix={"silence_wait_ms": d_t2_trig.silence_ms, "retrieval_ms": ctx.last_retrieval_ms},
            )
            assert len(res_t2.branches) == 3
            offered_t2 = [b.en for b in res_t2.branches]
            aligner.set_offered_branches([(b.id, b.en) for b in res_t2.branches], clean_t2)

            # Partner backchannel ("okay") during pause -> ignored
            d_t2_bc = clf.update(now_ms=4100.0, pcm_bytes=_room_hum_pcm16(100, seed=41), partner_text="okay", partner_speaking_ms=350.0, turn_id=2)
            assert d_t2_bc.state == TurnState.THINKING_PAUSE and d_t2_bc.should_commit_turn is False

            # Late stt.user_final (identical text) during pause -> stays THINKING_PAUSE
            d_t2_late = clf.update(now_ms=4250.0, transcript=t2_text, is_final=True, turn_id=2)
            assert d_t2_late.state == TurnState.THINKING_PAUSE

            # User starts reading Branch #1 with Vietnamese accent ("Deebgram Nova-3 reduce") -> Voice-Lock!
            accented_read = f"{clean_t2} Deebgram Nova-3 reduce user STT latency"
            upd_vl = aligner.process_stt_snapshot(accented_read, is_final=False)
            assert upd_vl.voice_locked_branch_id == 1, f"Expected voice-lock #1, got {upd_vl}"
            bus.emit("branch.locked", {"turn_id": 2, "branch_id": 1, "source": "voice.lock", "text": upd_vl.voice_locked_text}, turn_id=2)

            # Chained follow-up with recently_offered_branches -> Slot 0 repeat rejected!
            batch_idx["i"] = 1
            sp_t2_chain = ctx.build_intent_branch_prompts(upd_vl.display_script, num_slots=3, turn_id=2, stage=router.stage)
            res_t2_chain = await engine.generate_branches(
                request_id="e2e-t2-chain",
                prompt=sp_t2_chain[0].shared_head,
                spoken_prefix=upd_vl.display_script,
                recently_offered_branches=offered_t2,
                slot_prompts=sp_t2_chain,
                turn_id=2,
                kind="chained",
            )
            assert len(res_t2_chain.branches) == 2
            assert all("100Hz high-pass filter" not in b.en for b in res_t2_chain.branches)

            # ---- TURN 3: Partner substantive takeover -> QA -> Negotiate -> Out-of-doc Pure Silence ----
            partner_q = "How much does the Enterprise tier cost per seat?"
            d_takeover = clf.update(now_ms=4900.0, pcm_bytes=_room_hum_pcm16(100, seed=49), partner_text=partner_q, partner_speaking_ms=1100.0, turn_id=2)
            assert d_takeover.state == TurnState.TURN_END and d_takeover.reason == "partner_takeover_gap"
            st_qa = router.update(partner_text=partner_q, now_ms=4900.0)
            assert st_qa.stage == "qa"
            bus.emit("stage.changed", st_qa.to_dict(), turn_id=3)

            partner_push = "That is too expensive, our budget is only 800k per seat."
            st_neg = router.update(partner_text=partner_push, node_type="boundary", now_ms=6000.0)
            assert st_neg.stage == "negotiate"
            bus.emit("stage.changed", st_neg.to_dict(), turn_id=3)

            ctx.unfreeze_subgraph()
            ctx._last_seed_node_id = ""
            ood_sp = ctx.build_intent_branch_prompts(
                "Cafeteria parking directions Friday lunch pasta?",
                num_slots=3,
                turn_id=4,
                stage=router.stage,
            )
            assert ood_sp == []
            res_ood = await engine.generate_branches(
                request_id="e2e-t4-ood",
                prompt="",
                spoken_prefix="Cafeteria parking directions Friday lunch pasta?",
                slot_prompts=ood_sp,
                turn_id=4,
            )
            assert res_ood.abstained is True and res_ood.branches == []

    events = _read_jsonl(log_path)
    seqs = [e["seq"] for e in events]
    assert seqs == list(range(1, len(events) + 1))
    types = {e["type"] for e in events}
    for required_type in (
        "session.start",
        "graph.built",
        "turn.transition",
        "retrieval.subgraph",
        "branches.generated",
        "branch.locked",
        "stage.changed",
        "silence.gate",
        "session.end",
    ):
        assert required_type in types, f"Missing {required_type!r} in E2E JSONL"
    print(f"  [METRICS] e2e_meeting: total_jsonl_events={len(events)}, unique_types={len(types)}, file={log_path.name}")


if __name__ == "__main__":
    run_file(globals())
