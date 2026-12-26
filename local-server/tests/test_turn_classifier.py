"""Plain Python tests for Mechanism 3 compact 3-state TurnClassifier (Step 2A)."""

from __future__ import annotations

import math
import random
import struct

from _runner import run_file

from app.stt.turn_classifier import (
    DEFAULT_SAMPLE_RATE,
    HighPassRmsMeter,
    TurnClassifier,
    TurnState,
    analyze_linguistic_tail,
    is_partner_backchannel,
    strip_fillers,
)


def _sine_pcm16(
    freq_hz: float,
    amplitude: float,
    *,
    duration_ms: int = 100,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    samples = [
        int(max(-32767, min(32767, amplitude * 32767.0 * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))))
        for i in range(n)
    ]
    return struct.pack(f"<{n}h", *samples)


def _mix_pcm16(
    tones: list[tuple[float, float]],
    *,
    noise_amp: float = 0.0,
    duration_ms: int = 100,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    seed: int = 42,
) -> bytes:
    """Synthesize realistic mic PCM16 mixing hum/voice tones + deterministic broadband noise."""
    rng = random.Random(seed)
    n = int(sample_rate * duration_ms / 1000)
    samples: list[int] = []
    for i in range(n):
        val = 0.0
        for freq_hz, amp in tones:
            val += amp * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)
        if noise_amp > 0.0:
            val += rng.uniform(-noise_amp, noise_amp)
        samples.append(int(max(-32767, min(32767, val * 32767.0))))
    return struct.pack(f"<{n}h", *samples)


def test_strip_fillers_and_non_native_linguistic_tails() -> None:
    sig = analyze_linguistic_tail("So last week we worked on, um, the")
    assert sig.has_filler_tail is False
    assert sig.has_connector_tail is True
    assert sig.has_repetition_tail is False
    assert sig.clause_complete is False
    assert "um" not in sig.clean_text.lower()

    sig_filler = analyze_linguistic_tail("I think the main issue is um")
    assert sig_filler.has_filler_tail is True
    assert sig_filler.clause_complete is False
    assert strip_fillers("Um, I think, uh, we, erm, shipped it.") == "I think, we, shipped it."

    # Non-native English stutters: filler-bridged repeat ("fix, um, fix") & double word ("um, the the")
    sig_bridge = analyze_linguistic_tail("We need to fix, um, fix")
    assert sig_bridge.has_filler_tail is True
    assert sig_bridge.has_repetition_tail is True
    assert sig_bridge.clause_complete is False

    sig_double_after_filler = analyze_linguistic_tail("Actually, uh, the the")
    assert sig_double_after_filler.has_filler_tail is True
    assert sig_double_after_filler.has_repetition_tail is True
    assert sig_double_after_filler.has_connector_tail is True
    assert sig_double_after_filler.clause_complete is False

    sig_stutter = analyze_linguistic_tail("The proxy sends to to")
    assert sig_stutter.has_filler_tail is False
    assert sig_stutter.has_repetition_tail is True
    assert sig_stutter.clause_complete is False

    # Trailing continuation punctuation & short <3 word fragments are NOT complete clauses
    for incomplete in (
        "We tested RTX 3050,",
        "We tested RTX 3050...",
        "We tested RTX 3050 —",
        "Good point.",
        "",
    ):
        assert analyze_linguistic_tail(incomplete).clause_complete is False

    sig_done = analyze_linguistic_tail("We fixed the audio buffer last Friday.")
    assert sig_done.clause_complete is True
    assert sig_done.has_filler_tail is False
    assert sig_done.has_connector_tail is False
    assert sig_done.has_repetition_tail is False


def test_high_pass_filter_rejects_hum_and_adapts_noise_floor() -> None:
    meter = HighPassRmsMeter()
    # Empty / 1-byte truncated PCM must not crash
    assert meter.process_pcm16(b"") == (0.0, False)
    assert meter.process_pcm16(b"\x01") == (0.0, False)

    # Strong 20Hz rumble (desk/fan hum) and 50Hz mains hum vs 300Hz+ multi-harmonic voice.
    low_hum_20 = _sine_pcm16(20.0, 0.08, duration_ms=200)
    low_hum_50 = _sine_pcm16(50.0, 0.08, duration_ms=200)
    combined_hum = _mix_pcm16([(20.0, 0.06), (50.0, 0.05)], noise_amp=0.004, duration_ms=200)
    voice_over_hum = _mix_pcm16(
        [(20.0, 0.05), (50.0, 0.04), (300.0, 0.06), (750.0, 0.04), (1200.0, 0.02)],
        noise_amp=0.004,
        duration_ms=200,
    )

    low_20_rms, low_20_speech = meter.process_pcm16(low_hum_20)
    low_50_rms, low_50_speech = meter.process_pcm16(low_hum_50)
    comb_rms, comb_speech = meter.process_pcm16(combined_hum)
    voice_rms, voice_speech = meter.process_pcm16(voice_over_hum)

    assert low_20_rms < voice_rms * 0.5
    assert low_20_speech is False
    assert low_50_rms < voice_rms * 0.65
    assert low_50_speech is False
    assert comb_speech is False
    assert comb_rms < voice_rms * 0.6
    assert voice_speech is True

    # Adaptive noise floor: steady office broadband hum raises floor slowly, quiet room lowers it faster
    adapt_meter = HighPassRmsMeter()
    initial_floor = adapt_meter.noise_floor_rms
    steady_room = _mix_pcm16([(50.0, 0.03)], noise_amp=0.018, duration_ms=100, seed=7)
    for _ in range(30):
        _rms, is_sp = adapt_meter.process_pcm16(steady_room)
        assert is_sp is False
    elevated_floor = adapt_meter.noise_floor_rms
    assert elevated_floor > initial_floor * 1.4

    # Real voice burst still crosses elevated SNR gate cleanly
    _vrms, v_is_sp = adapt_meter.process_pcm16(voice_over_hum)
    assert v_is_sp is True

    # Room becomes quiet again -> floor decays downward quickly
    quiet_chunk = bytes(3200)
    for _ in range(15):
        adapt_meter.process_pcm16(quiet_chunk)
    assert adapt_meter.noise_floor_rms < elevated_floor * 0.6


def test_thinking_pause_waits_900ms_and_holds_without_flicker() -> None:
    clf = TurnClassifier()
    voice = _mix_pcm16([(50.0, 0.03), (300.0, 0.07), (750.0, 0.04)], duration_ms=100)
    hum_only = _mix_pcm16([(20.0, 0.05), (50.0, 0.05)], noise_amp=0.002, duration_ms=100)

    # User actively speaks over background hum.
    d0 = clf.update(now_ms=0.0, pcm_bytes=voice, transcript="So the main problem is um")
    assert d0.state == TurnState.SPEAKING
    assert d0.should_trigger_suggestions is False

    # Brief breath gap (500ms) with continuous 20Hz+50Hz hum must NOT trigger early suggestions.
    d1 = clf.update(now_ms=500.0, pcm_bytes=hum_only)
    assert d1.state == TurnState.SPEAKING
    assert d1.reason == "brief_gap_hold"
    assert d1.should_trigger_suggestions is False

    # At 900ms silence -> triggers ONCE.
    d2 = clf.update(now_ms=900.0, pcm_bytes=hum_only)
    assert d2.state == TurnState.THINKING_PAUSE
    assert d2.reason == "thinking_pause_trigger"
    assert d2.should_trigger_suggestions is True

    # Holding at 1400ms with same text -> stays THINKING_PAUSE, does NOT re-trigger.
    d3 = clf.update(now_ms=1400.0, pcm_bytes=hum_only)
    assert d3.state == TurnState.THINKING_PAUSE
    assert d3.reason == "thinking_pause_hold"
    assert d3.should_trigger_suggestions is False

    # Lingering past max cap (3500ms) -> auto-promotes to TURN_END.
    d4 = clf.update(now_ms=3500.0, pcm_bytes=hum_only)
    assert d4.state == TurnState.TURN_END
    assert d4.reason == "max_pause_timeout"
    assert d4.should_commit_turn is True

    # Subsequent silence after commit stays idle (never double-commits).
    d5 = clf.update(now_ms=4200.0, pcm_bytes=hum_only)
    assert d5.state == TurnState.TURN_END
    assert d5.reason == "idle"
    assert d5.should_commit_turn is False


def test_complete_clause_commits_at_1500ms_and_handles_backchannel_vs_takeover() -> None:
    assert is_partner_backchannel("yeah", 200.0) is True
    assert is_partner_backchannel("mm-hmm", 250.0) is True
    assert is_partner_backchannel("um, yeah", 180.0) is True
    assert is_partner_backchannel("makes sense", 450.0) is True
    assert is_partner_backchannel("I get your point ", 500.0) is True
    assert is_partner_backchannel("Wait", 150.0) is True  # 1 word, < 300ms
    assert is_partner_backchannel("Wait", 450.0) is False  # 1 word held >= 300ms -> takeover
    assert is_partner_backchannel("Could you explain the latency?", 1100.0) is False
    assert is_partner_backchannel("I get your point, but what about latency?", 1100.0) is False

    clf = TurnClassifier()
    voice = _mix_pcm16([(320.0, 0.08), (800.0, 0.04)], duration_ms=100)
    hum_only = _mix_pcm16([(20.0, 0.04), (50.0, 0.04)], duration_ms=100)

    # Turn 1: User starts with stutter, pauses 900ms -> triggers ONCE, ignores backchannels, resumes, completes.
    clf.update(now_ms=0.0, pcm_bytes=voice, transcript="So we reduced, uh, reduced")
    d_trig = clf.update(now_ms=950.0, pcm_bytes=hum_only)
    assert d_trig.state == TurnState.THINKING_PAUSE
    assert d_trig.should_trigger_suggestions is True

    # Partner backchannels mid-pause must NOT cancel cue cards or commit turn.
    d_bc1 = clf.update(
        now_ms=1100.0,
        pcm_bytes=hum_only,
        partner_text="mm-hmm",
        partner_speaking_ms=220.0,
    )
    assert d_bc1.state == TurnState.THINKING_PAUSE
    assert d_bc1.should_commit_turn is False

    d_bc2 = clf.update(
        now_ms=1250.0,
        pcm_bytes=hum_only,
        partner_text="I get your point",
        partner_speaking_ms=350.0,
    )
    assert d_bc2.should_commit_turn is False

    # User resumes speaking and finishes a complete clause.
    d_resume = clf.update(
        now_ms=1500.0,
        pcm_bytes=voice,
        transcript="So we reduced the Deepgram latency to 180ms yesterday.",
    )
    assert d_resume.state == TurnState.SPEAKING

    # At 900ms silence on a COMPLETE clause -> hold silently (no unwanted pop-up).
    d_complete_900 = clf.update(now_ms=2450.0, pcm_bytes=hum_only)
    assert d_complete_900.state == TurnState.THINKING_PAUSE
    assert d_complete_900.should_trigger_suggestions is False
    assert d_complete_900.should_commit_turn is False

    # At 1500ms silence -> TURN_END commit.
    d_end = clf.update(now_ms=3050.0, pcm_bytes=hum_only)
    assert d_end.state == TurnState.TURN_END
    assert d_end.reason == "clause_complete_silence"
    assert d_end.should_commit_turn is True

    # Turn 2: Partner substantive interruption commits user turn immediately.
    clf.update(now_ms=4000.0, pcm_bytes=voice, transcript="Also regarding the PgBouncer pool")
    d_takeover = clf.update(
        now_ms=4500.0,
        pcm_bytes=hum_only,
        partner_text="Wait, did PgBouncer hit max connections in staging?",
        partner_speaking_ms=900.0,
    )
    assert d_takeover.state == TurnState.TURN_END
    assert d_takeover.reason == "partner_takeover_gap"
    assert d_takeover.should_commit_turn is True


def test_transcript_without_pcm_breaks_idle_trap_and_retriggers_on_new_words() -> None:
    """When client VAD pauses PCM streaming, transcript updates still drive SPEAKING -> THINKING_PAUSE."""
    clf = TurnClassifier()
    # Initial transcript arrives with zero PCM bytes (client VAD paused audio stream)
    d0 = clf.update(now_ms=1000.0, transcript="So the main bottleneck is um")
    assert d0.state == TurnState.SPEAKING
    assert d0.reason == "transcript_speech_active"
    assert d0.should_trigger_suggestions is False

    # 950ms later with no PCM -> triggers THINKING_PAUSE once
    d1 = clf.update(now_ms=1950.0)
    assert d1.state == TurnState.THINKING_PAUSE
    assert d1.should_trigger_suggestions is True

    # Holding with same text -> no duplicate trigger
    d2 = clf.update(now_ms=2300.0)
    assert d2.state == TurnState.THINKING_PAUSE
    assert d2.should_trigger_suggestions is False

    # Same turn resumes with NEW incomplete words (still no PCM) -> re-enters SPEAKING & re-triggers once
    d3 = clf.update(now_ms=2500.0, transcript="So the main bottleneck is Deepgram latency because")
    assert d3.state == TurnState.SPEAKING
    assert d3.should_trigger_suggestions is False

    d4 = clf.update(now_ms=3450.0)
    assert d4.state == TurnState.THINKING_PAUSE
    assert d4.should_trigger_suggestions is True


if __name__ == "__main__":
    run_file(globals())
