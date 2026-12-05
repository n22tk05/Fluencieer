"""OS Keychain / Windows Credential Manager secret store (FR-13, Phase 6).

Security contract:
- Stores ONLY allowlisted credentials (`gemini_api_key`, `github_pat`) in the OS native
  credential vault (`WinVaultKeyring` DPAPI on Windows, Keychain on macOS) via `keyring`.
- NEVER writes plaintext secrets to disk or returns raw secret values over WebSocket.
- Reports only boolean presence and resolution source (`keychain` | `env` | `none`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal, Protocol

KEYRING_SERVICE = "fluencieer"
ALLOWED_SECRET_KEYS = frozenset({"gemini_api_key", "github_pat"})
MAX_SECRET_LEN = 512

SecretSource = Literal["keychain", "env", "none"]

_ENV_MAP: dict[str, tuple[str, ...]] = {
    "gemini_api_key": ("GEMINI_API_KEY",),
    "github_pat": ("GITHUB_TOKEN", "GH_TOKEN"),
}


class SecretsStoreError(RuntimeError):
    """Raised when a secret name/value is invalid or OS Keychain write fails."""


class KeyringBackend(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None: ...
    def set_password(self, service_name: str, username: str, password: str) -> None: ...
    def delete_password(self, service_name: str, username: str) -> None: ...


@dataclass(frozen=True, slots=True)
class SecretEntryStatus:
    configured: bool
    source: SecretSource

    def to_dict(self) -> dict[str, Any]:
        return {"configured": self.configured, "source": self.source}


def _default_keyring_backend() -> KeyringBackend | None:
    try:
        import keyring

        return keyring  # type: ignore[return-value]
    except Exception:
        return None


class SecretsStore:
    """Thin OS Keychain wrapper for BYOK credentials with zero-plaintext-echo guarantees."""

    def __init__(
        self,
        *,
        service_name: str = KEYRING_SERVICE,
        backend: KeyringBackend | None = None,
    ) -> None:
        self._service = service_name
        self._backend = backend

    def _get_backend(self) -> KeyringBackend | None:
        if self._backend is not None:
            return self._backend
        return _default_keyring_backend()

    @staticmethod
    def _validate_name(name: str) -> str:
        cleaned = name.strip()
        if cleaned not in ALLOWED_SECRET_KEYS:
            raise SecretsStoreError(f"Unsupported secret key: {name!r}")
        return cleaned

    def has_keychain_secret(self, name: str) -> bool:
        key = self._validate_name(name)
        backend = self._get_backend()
        if backend is None:
            return False
        try:
            val = backend.get_password(self._service, key)
            return bool(val and val.strip())
        except Exception:
            return False

    def has_env_secret(self, name: str) -> bool:
        key = self._validate_name(name)
        for env_var in _ENV_MAP[key]:
            if os.environ.get(env_var, "").strip():
                return True
        return False

    def get_entry_status(self, name: str) -> SecretEntryStatus:
        key = self._validate_name(name)
        if self.has_keychain_secret(key):
            return SecretEntryStatus(configured=True, source="keychain")
        if self.has_env_secret(key):
            return SecretEntryStatus(configured=True, source="env")
        return SecretEntryStatus(configured=False, source="none")

    def get_status(self) -> dict[str, dict[str, Any]]:
        """Return safe status map (zero secret values or prefixes)."""
        return {
            key: self.get_entry_status(key).to_dict()
            for key in sorted(ALLOWED_SECRET_KEYS)
        }

    def set_secret(self, name: str, value: str) -> SecretEntryStatus:
        key = self._validate_name(name)
        cleaned = value.strip()
        if not cleaned or len(cleaned) > MAX_SECRET_LEN or any(c in cleaned for c in ("\r", "\n")):
            raise SecretsStoreError("API key không hợp lệ (trống, quá dài hoặc chứa ký tự xuống dòng).")
        backend = self._get_backend()
        if backend is None:
            raise SecretsStoreError("Không thể truy cập Windows Credential Manager (thiếu thư viện keyring).")
        try:
            backend.set_password(self._service, key, cleaned)
        except Exception as exc:
            raise SecretsStoreError("Lưu key vào Windows Credential Manager thất bại.") from exc
        return self.get_entry_status(key)

    def delete_secret(self, name: str) -> SecretEntryStatus:
        key = self._validate_name(name)
        backend = self._get_backend()
        if backend is not None:
            try:
                backend.delete_password(self._service, key)
            except Exception:
                # Key may already be absent in keychain; treat as idempotent delete
                pass
        return self.get_entry_status(key)
