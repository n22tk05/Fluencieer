"""Plain Python tests for Mechanism 3 compact 3-state TurnClassifier."""

from __future__ import annotations

import math
import struct

from _runner import run_file

from app.turn_classifier import (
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


def test_strip_fillers_and_linguistic_tail() -> None:
    sig = analyze_linguistic_tail("So last week we worked on, um, the")
    assert sig.has_filler_tail is False
    assert sig.has_connector_tail is True
    assert sig.clause_complete is False
    assert "um" not in sig.clean_text.lower()

    sig_filler = analyze_linguistic_tail("I think the main issue is um")
    assert sig_filler.has_filler_tail is True
    assert sig_filler.clause_complete is False
    assert strip_fillers("I think, uh, we shipped it.") == "I think, we shipped it."

    sig_done = analyze_linguistic_tail("We fixed the audio buffer last Friday.")
    assert sig_done.clause_complete is True
    assert sig_done.has_filler_tail is False
    assert sig_done.has_connector_tail is False


def test_high_pass_filter_rejects_low_frequency_fan_rumble() -> None:
    meter = HighPassRmsMeter()
    # Strong 20Hz rumble (desk/fan hum) and 50Hz mains hum vs 300Hz voice.
    low_hum_20 = _sine_pcm16(20.0, 0.08, duration_ms=200)
    low_hum_50 = _sine_pcm16(50.0, 0.08, duration_ms=200)
    voice = _sine_pcm16(300.0, 0.08, duration_ms=200)

    low_20_rms, low_20_speech = meter.process_pcm16(low_hum_20)
    low_50_rms, low_50_speech = meter.process_pcm16(low_hum_50)
    voice_rms, voice_speech = meter.process_pcm16(voice)

    assert low_20_rms < voice_rms * 0.5
    assert low_20_speech is False
    assert low_50_rms < voice_rms * 0.65
    assert low_50_speech is False
    assert voice_speech is True


def test_thinking_pause_waits_900ms_and_holds_without_flicker() -> None:
    clf = TurnClassifier()
    voice = _sine_pcm16(300.0, 0.08, duration_ms=100)
    silence = bytes(len(voice))

    # User actively speaks.
    d0 = clf.update(now_ms=0.0, pcm_bytes=voice, transcript="So the main problem is um")
    assert d0.state == TurnState.SPEAKING
    assert d0.should_trigger_suggestions is False

    # Brief breath gap (500ms) must NOT trigger early suggestions.
    d1 = clf.update(now_ms=500.0, pcm_bytes=silence)
    assert d1.state == TurnState.SPEAKING
    assert d1.should_trigger_suggestions is False

    # At 900ms silence -> triggers ONCE.
    d2 = clf.update(now_ms=900.0, pcm_bytes=silence)
    assert d2.state == TurnState.THINKING_PAUSE
    assert d2.should_trigger_suggestions is True

    # Holding at 1400ms with same text -> stays THINKING_PAUSE, does NOT re-trigger.
    d3 = clf.update(now_ms=1400.0, pcm_bytes=silence)
    assert d3.state == TurnState.THINKING_PAUSE
    assert d3.should_trigger_suggestions is False

    # Lingering past max cap (3500ms) -> auto-promotes to TURN_END.
    d4 = clf.update(now_ms=3500.0, pcm_bytes=silence)
    assert d4.state == TurnState.TURN_END
    assert d4.should_commit_turn is True


def test_complete_clause_commits_at_1500ms_and_ignores_partner_backchannel() -> None:
    assert is_partner_backchannel("yeah", 200.0) is True
    assert is_partner_backchannel("mm-hmm", 250.0) is True
    assert is_partner_backchannel("Could you explain the latency?", 1100.0) is False
    assert is_partner_backchannel("I get your point ", 500.0) is True
    assert is_partner_backchannel("I get your point, but what about latency?", 1100.0) is False

    clf = TurnClassifier()
    voice = _sine_pcm16(300.0, 0.08, duration_ms=100)
    silence = bytes(len(voice))

    clf.update(now_ms=0.0, pcm_bytes=voice, transcript="We shipped the Deepgram update yesterday.")

    # Partner backchannel at 400ms must NOT commit the user's turn.
    d_bc = clf.update(
        now_ms=400.0,
        pcm_bytes=silence,
        partner_text="I get your point",
        partner_speaking_ms=300.0,
    )
    assert d_bc.should_commit_turn is False

    # Complete clause held until 1500ms -> TURN_END.
    d_end = clf.update(now_ms=1500.0, pcm_bytes=silence)
    assert d_end.state == TurnState.TURN_END
    assert d_end.should_commit_turn is True


if __name__ == "__main__":
    run_file(globals())
