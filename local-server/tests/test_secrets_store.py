"""Unit tests for OS Keychain SecretsStore (FR-13, Phase 6)."""

from __future__ import annotations

import pytest

from app.secrets_store import SecretsStore, SecretsStoreError


class _MemoryKeyring:
    def __init__(self) -> None:
        self._data: dict[tuple[str, str], str] = {}

    def get_password(self, service_name: str, username: str) -> str | None:
        return self._data.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self._data[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self._data.pop((service_name, username), None)


def test_secrets_store_set_status_delete_and_zero_plaintext_echo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)

    backend = _MemoryKeyring()
    store = SecretsStore(backend=backend)

    initial = store.get_status()
    assert initial == {
        "gemini_api_key": {"configured": False, "source": "none"},
        "github_pat": {"configured": False, "source": "none"},
    }

    secret_val = "AIzaSy_Test_Secret_Never_Echoed_999"
    entry = store.set_secret("gemini_api_key", f"  {secret_val}  ")
    assert entry.configured is True
    assert entry.source == "keychain"

    # Status payload must NEVER contain raw secret or prefix
    status_after = store.get_status()
    assert secret_val not in str(status_after)
    assert "AIzaSy" not in str(status_after)
    assert status_after["gemini_api_key"] == {"configured": True, "source": "keychain"}

    # Deleting from keychain falls back cleanly to env if present, or none
    monkeypatch.setenv("GEMINI_API_KEY", "env_fallback_key")
    after_del = store.delete_secret("gemini_api_key")
    assert after_del.configured is True
    assert after_del.source == "env"


def test_secrets_store_rejects_disallowed_names_and_invalid_values() -> None:
    store = SecretsStore(backend=_MemoryKeyring())

    with pytest.raises(SecretsStoreError):
        store.set_secret("arbitrary_key", "abc")

    with pytest.raises(SecretsStoreError):
        store.set_secret("gemini_api_key", "   ")

    with pytest.raises(SecretsStoreError):
        store.set_secret("github_pat", "line1\nline2")

    with pytest.raises(SecretsStoreError):
        store.set_secret("github_pat", "x" * 600)
