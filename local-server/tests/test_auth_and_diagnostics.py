"""Unit tests for AuthManager (FR-13) and DiagnosticsBuffer (§5.5)."""

from __future__ import annotations

from _runner import assert_raises, run_file

from app.auth import CROCKFORD_ALPHABET, AuthManager
from app.diagnostics import DiagnosticsBuffer


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_origin_validation_is_strict() -> None:
    auth = AuthManager(("chrome-extension://abcdefghijklmnopabcdefghijklmnop",))
    assert auth.validate_origin("chrome-extension://abcdefghijklmnopabcdefghijklmnop") is True
    assert auth.validate_origin("chrome-extension://otherid") is False
    assert auth.validate_origin("http://127.0.0.1:8765") is False
    assert auth.validate_origin("https://meet.google.com") is False
    assert auth.validate_origin("null") is False
    assert auth.validate_origin(None) is False


def test_pairing_code_single_use_and_token_validation() -> None:
    clock = FakeClock()
    auth = AuthManager(("chrome-extension://testext",), time_fn=clock)

    code = auth.generate_pairing_code()
    assert len(code) == 6
    assert all(ch in CROCKFORD_ALPHABET for ch in code)

    # Accepts hyphenated lowercase user input
    token, status = auth.exchange_pairing_code(f"{code[:3]}-{code[3:]}".lower())
    assert status == "AUTH_PAIR_OK"
    assert token is not None and len(token) == 64
    assert auth.validate_session_token(token) is True
    assert auth.validate_session_token("0" * 64) is False

    # Single-use: second exchange must fail
    token2, status2 = auth.exchange_pairing_code(code)
    assert token2 is None
    assert status2 == "AUTH_NO_ACTIVE_CODE"


def test_pairing_code_expiry_and_five_attempt_lockout() -> None:
    clock = FakeClock()
    auth = AuthManager(
        ("chrome-extension://testext",),
        pairing_ttl_seconds=300.0,
        max_attempts=5,
        time_fn=clock,
    )
    code = auth.generate_pairing_code()
    clock.advance(301.0)
    token, status = auth.exchange_pairing_code(code)
    assert token is None and status == "AUTH_CODE_EXPIRED"

    # Fresh code: 5 failed attempts lock it out permanently
    code2 = auth.generate_pairing_code()
    for i in range(4):
        tok, st = auth.exchange_pairing_code("ZZZZZZ")
        assert tok is None and st == "AUTH_CODE_INVALID", f"attempt {i+1}"
    tok, st = auth.exchange_pairing_code("ZZZZZZ")
    assert tok is None and st == "AUTH_CODE_LOCKED"

    # Even the correct code is rejected once locked
    tok_after, st_after = auth.exchange_pairing_code(code2)
    assert tok_after is None and st_after == "AUTH_CODE_LOCKED"


def test_diagnostics_rejects_text_and_disallowed_fields() -> None:
    diag = DiagnosticsBuffer(maxlen=4)
    diag.record("BRANCH_GEN", ttft_ms=110.0, decode_ms=42.5, vram_mb=1090.0)
    diag.record("BRANCH_GEN", ttft_ms=140.0, decode_ms=55.0, rss_mb=1850.0)

    with assert_raises(ValueError):
        diag.record("BRANCH_GEN", transcript="secret user speech")  # type: ignore[arg-type]

    with assert_raises(TypeError):
        diag.record("BRANCH_GEN", ttft_ms="not-a-number")  # type: ignore[arg-type]

    with assert_raises(ValueError):
        diag.record("free form text with spaces")

    summary = diag.summary()
    assert summary["total_records"] == 2
    assert summary["ttft_ms"]["p50"] == 125.0
    assert summary["latest_vram_mb"] == 1090.0
    assert summary["latest_rss_mb"] == 1850.0


if __name__ == "__main__":
    run_file(globals())
