"""Loopback WebSocket authentication and Origin enforcement (FR-13).

Implements:
- CSPRNG 6-character Crockford Base32 pairing code (5-min TTL, single-use, 5-attempt lockout)
- Constant-time comparison (`hmac.compare_digest`)
- 256-bit session token issuance and validation
- Strict `chrome-extension://<FIXED_ID>` HTTP Origin allowlist check
"""

from __future__ import annotations

import hmac
import re
import secrets
import time
from dataclasses import dataclass

# Crockford Base32 (excludes I, L, O, U to avoid visual ambiguity when typing)
CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
PAIRING_CODE_LENGTH = 6
SESSION_TOKEN_BYTES = 32  # 256-bit
_HEX_TOKEN_RE = re.compile(r"^[0-9a-f]{64}$")


def normalize_pairing_code(raw: str) -> str:
    """Strip whitespace/hyphens and uppercase a user-entered pairing code."""
    return raw.strip().replace("-", "").replace(" ", "").upper()


@dataclass(slots=True)
class PairingState:
    code: str
    issued_at: float
    expires_at: float
    failed_attempts: int = 0
    consumed: bool = False
    locked: bool = False


class AuthManager:
    """Manages Origin allowlist, single-use 6-char pairing codes, and 256-bit session tokens."""

    def __init__(
        self,
        allowed_origins: tuple[str, ...],
        *,
        pairing_ttl_seconds: float = 300.0,
        max_attempts: int = 5,
        time_fn=time.monotonic,
    ) -> None:
        if not allowed_origins:
            raise ValueError("allowed_origins must contain at least one chrome-extension:// origin")
        for origin in allowed_origins:
            if not origin.startswith("chrome-extension://") or len(origin) <= len(
                "chrome-extension://"
            ):
                raise ValueError(f"Invalid allowed origin (must be chrome-extension://<id>): {origin!r}")

        self._allowed_origins: frozenset[str] = frozenset(allowed_origins)
        self._pairing_ttl = float(pairing_ttl_seconds)
        self._max_attempts = int(max_attempts)
        self._time = time_fn

        self._pairing: PairingState | None = None
        self._active_session_token: str | None = None

    @property
    def allowed_origins(self) -> frozenset[str]:
        return self._allowed_origins

    def validate_origin(self, origin: str | None) -> bool:
        """Strictly validate HTTP upgrade Origin header against fixed chrome-extension allowlist."""
        if not origin or not isinstance(origin, str):
            return False
        cleaned = origin.strip()
        return any(hmac.compare_digest(cleaned, allowed) for allowed in self._allowed_origins)

    def generate_pairing_code(self) -> str:
        """Generate a fresh single-use 6-char Crockford Base32 pairing code."""
        code = "".join(secrets.choice(CROCKFORD_ALPHABET) for _ in range(PAIRING_CODE_LENGTH))
        now = self._time()
        self._pairing = PairingState(
            code=code,
            issued_at=now,
            expires_at=now + self._pairing_ttl,
        )
        return code

    def current_pairing_code(self) -> str | None:
        """Return active unexpired, unconsumed, unlocked pairing code (for tray copy menu)."""
        state = self._pairing
        if state is None or state.consumed or state.locked:
            return None
        if self._time() >= state.expires_at:
            return None
        return state.code

    def issue_auto_session_token(self) -> str:
        """Issue a fresh 256-bit session token directly for a validated chrome-extension Origin."""
        token = secrets.token_hex(32)
        self._active_session_token = token
        return token

    def exchange_pairing_code(self, candidate: str) -> tuple[str | None, str]:
        """Exchange a 6-char pairing code for a 256-bit session token.

        Returns `(session_token, status_code)`:
        - `(token, "AUTH_PAIR_OK")` on success (consumes pairing code immediately)
        - `(None, "AUTH_NO_ACTIVE_CODE" | "AUTH_CODE_EXPIRED" | "AUTH_CODE_LOCKED" | "AUTH_CODE_INVALID")`
        """
        state = self._pairing
        if state is None or state.consumed:
            return None, "AUTH_NO_ACTIVE_CODE"
        if state.locked:
            return None, "AUTH_CODE_LOCKED"
        if self._time() >= state.expires_at:
            return None, "AUTH_CODE_EXPIRED"

        normalized = normalize_pairing_code(candidate) if isinstance(candidate, str) else ""
        if len(normalized) == PAIRING_CODE_LENGTH and hmac.compare_digest(normalized, state.code):
            state.consumed = True
            token = secrets.token_hex(SESSION_TOKEN_BYTES)
            self._active_session_token = token
            return token, "AUTH_PAIR_OK"

        state.failed_attempts += 1
        if state.failed_attempts >= self._max_attempts:
            state.locked = True
            return None, "AUTH_CODE_LOCKED"
        return None, "AUTH_CODE_INVALID"

    def validate_session_token(self, token: str | None) -> bool:
        """Verify a 256-bit hex session token using constant-time comparison."""
        if not token or not isinstance(token, str) or self._active_session_token is None:
            return False
        if len(token) != SESSION_TOKEN_BYTES * 2:
            return False
        return hmac.compare_digest(token, self._active_session_token)

    def set_persisted_session_token(self, token: str | None) -> None:
        """Restore a persisted 256-bit hex session token (e.g. from OS Keychain in Phase 6)."""
        if token is None:
            self._active_session_token = None
            return
        if not isinstance(token, str) or not _HEX_TOKEN_RE.fullmatch(token):
            raise ValueError("Session token must be a 64-char lowercase hex (256-bit) string")
        self._active_session_token = token

    def revoke_session_token(self) -> None:
        """Invalidate the active session token immediately."""
        self._active_session_token = None
