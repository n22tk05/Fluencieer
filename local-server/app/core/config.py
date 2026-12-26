"""Configuration and deterministic asset path resolution for Fluencieer Local Server.

Asset resolution order (per Validation Session 1):
1. Explicit environment override (`FLUENCIEER_BIN_DIR`, `FLUENCIEER_MODEL_DIR`)
2. Local dev fallback (`<repo>/sandbox-test/{bin/llama-cuda, models}`) when present
3. Packaged user data directory (`%LOCALAPPDATA%\\Fluencieer\\` on Windows,
   `~/.local/share/fluencieer/` on POSIX)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_WS_HOST = "127.0.0.1"
DEFAULT_WS_PORT = 8765
DEFAULT_INSPECTOR_PORT = 8766
DEFAULT_LLAMA_HOST = "127.0.0.1"
DEFAULT_LLAMA_PORT = 8081

# Placeholder fixed extension ID for dev; override via FLUENCIEER_EXTENSION_ID in prod/CI.
DEFAULT_EXTENSION_ID = "fluencieerdevextensionid00000000"

QWEN_MODEL_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"
ENVIT5_DIR_NAME = "envit5-ct2-int8"
LLAMA_SERVER_EXE = "llama-server.exe" if sys.platform == "win32" else "llama-server"


def get_app_data_dir() -> Path:
    """Return the per-user application data directory for packaged runtime assets."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "Fluencieer"
        return Path.home() / "AppData" / "Local" / "Fluencieer"
    return Path.home() / ".local" / "share" / "fluencieer"


def get_repo_sandbox_dir() -> Path | None:
    """Locate `<repo>/sandbox-test` in dev checkouts or dev-built frozen executables."""
    if getattr(sys, "frozen", False):
        exe_path = Path(sys.executable).resolve()
        for parent in exe_path.parents[:5]:
            candidate = parent / "sandbox-test"
            if candidate.is_dir():
                return candidate
        return None
    # app/core/config.py -> local-server/app/core/config.py -> repo_root/sandbox-test
    candidate = Path(__file__).resolve().parents[3] / "sandbox-test"
    return candidate if candidate.is_dir() else None


def resolve_bin_dir() -> Path:
    """Resolve directory containing `llama-server.exe` and its runtime DLLs."""
    env_dir = os.environ.get("FLUENCIEER_BIN_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    sandbox = get_repo_sandbox_dir()
    if sandbox is not None:
        dev_bin = sandbox / "bin" / "llama-cuda"
        if (dev_bin / LLAMA_SERVER_EXE).is_file():
            return dev_bin

    return get_app_data_dir() / "bin" / "llama-cuda"


def resolve_model_dir() -> Path:
    """Resolve directory containing `qwen2.5-3b-instruct-q4_k_m.gguf` and `envit5-ct2-int8/`."""
    env_dir = os.environ.get("FLUENCIEER_MODEL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    sandbox = get_repo_sandbox_dir()
    if sandbox is not None:
        dev_models = sandbox / "models"
        if (dev_models / QWEN_MODEL_FILENAME).is_file():
            return dev_models

    return get_app_data_dir() / "models"


def get_manifest_path() -> Path:
    """Return path to pinned `assets/model_manifest.json`."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")) / "assets" / "model_manifest.json"
    return Path(__file__).resolve().parents[2] / "assets" / "model_manifest.json"


def get_gloss_dict_path() -> Path:
    """Return path to `assets/en_vi_gloss_core.json`."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")) / "assets" / "en_vi_gloss_core.json"
    return Path(__file__).resolve().parents[2] / "assets" / "en_vi_gloss_core.json"


def load_local_dotenv() -> Path | None:
    """Load key=value pairs from `local-server/.env` without overriding existing shell env vars."""
    if getattr(sys, "frozen", False):
        candidates = [Path(sys.executable).resolve().parent / ".env", get_app_data_dir() / ".env"]
    else:
        server_dir = Path(__file__).resolve().parents[2]
        candidates = [server_dir / ".env", server_dir.parent / ".env"]

    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            if key and key not in os.environ:
                os.environ[key] = val
        return env_path
    return None


def _parse_optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    return int(raw.strip())


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class ServerConfig:
    """Runtime configuration for Fluencieer Local Server."""

    ws_host: str = DEFAULT_WS_HOST
    ws_port: int = DEFAULT_WS_PORT
    inspector_enabled: bool = True
    inspector_host: str = DEFAULT_WS_HOST
    inspector_port: int = DEFAULT_INSPECTOR_PORT
    llama_host: str = DEFAULT_LLAMA_HOST
    llama_port: int = DEFAULT_LLAMA_PORT

    extension_id: str = DEFAULT_EXTENSION_ID
    allowed_origins: tuple[str, ...] = field(default_factory=tuple)

    bin_dir: Path = field(default_factory=resolve_bin_dir)
    model_dir: Path = field(default_factory=resolve_model_dir)
    manifest_path: Path = field(default_factory=get_manifest_path)
    gloss_dict_path: Path = field(default_factory=get_gloss_dict_path)

    # llama.cpp GPU runtime tuning (RTX 3050 4GB verified defaults; 6144 unified KV = 2048/slot)
    llama_n_gpu_layers: int = 99
    llama_ctx_size: int = 6144
    llama_parallel_slots: int = 3
    llama_ubatch_size: int = 64
    llama_batch_size: int = 512
    llama_cache_reuse: int = 256
    llama_cache_ram_mib: int | None = None  # Optional `--cache-ram 0` for RAM benchmark

    # Resource guardrails (RTX 3050 4GB + qwen2.5-3b-instruct-q4_k_m.gguf: Host RAM <= 2.4 GB, VRAM <= 2.8 GB)
    max_host_ram_mb: float = 2400.0
    max_vram_mb: float = 2800.0

    # Auth & watchdog timing
    pairing_ttl_seconds: float = 300.0
    pairing_max_attempts: int = 5
    ws_auth_timeout_seconds: float = 1.0
    watchdog_interval_seconds: float = 2.0
    watchdog_max_restarts_per_minute: int = 3
    sidecar_startup_timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.ws_host != "127.0.0.1":
            raise ValueError("ws_host must strictly be 127.0.0.1 (FR-13 loopback-only)")
        if self.inspector_host != "127.0.0.1":
            raise ValueError("inspector_host must strictly be 127.0.0.1 (loopback-only)")
        if self.llama_host != "127.0.0.1":
            raise ValueError("llama_host must strictly be 127.0.0.1 (FR-13 loopback-only)")
        if not self.allowed_origins:
            self.allowed_origins = (f"chrome-extension://{self.extension_id}",)

    @property
    def llama_server_path(self) -> Path:
        return self.bin_dir / LLAMA_SERVER_EXE

    @property
    def qwen_model_path(self) -> Path:
        return self.model_dir / QWEN_MODEL_FILENAME

    @property
    def envit5_model_dir(self) -> Path:
        return self.model_dir / ENVIT5_DIR_NAME

    @property
    def llama_base_url(self) -> str:
        return f"http://{self.llama_host}:{self.llama_port}"

    @property
    def inspector_base_url(self) -> str:
        return f"http://{self.inspector_host}:{self.inspector_port}"

    @classmethod
    def from_env(cls) -> "ServerConfig":
        """Construct configuration from local-server/.env + environment variables."""
        load_local_dotenv()
        ext_id = os.environ.get("FLUENCIEER_EXTENSION_ID", DEFAULT_EXTENSION_ID).strip()
        extra_origins_raw = os.environ.get("FLUENCIEER_ALLOWED_ORIGINS", "").strip()
        origins: list[str] = [f"chrome-extension://{ext_id}"]
        if extra_origins_raw:
            for item in extra_origins_raw.split(","):
                cleaned = item.strip()
                if cleaned and cleaned.startswith("chrome-extension://"):
                    origins.append(cleaned)
        # Deduplicate while preserving order
        unique_origins = tuple(dict.fromkeys(origins))

        return cls(
            ws_host="127.0.0.1",
            ws_port=int(os.environ.get("FLUENCIEER_WS_PORT", str(DEFAULT_WS_PORT))),
            inspector_enabled=_parse_bool(
                os.environ.get("FLUENCIEER_INSPECTOR_ENABLED"), default=True
            ),
            inspector_host="127.0.0.1",
            inspector_port=int(
                os.environ.get("FLUENCIEER_INSPECTOR_PORT", str(DEFAULT_INSPECTOR_PORT))
            ),
            llama_host="127.0.0.1",
            llama_port=int(os.environ.get("FLUENCIEER_LLAMA_PORT", str(DEFAULT_LLAMA_PORT))),
            extension_id=ext_id,
            allowed_origins=unique_origins,
            bin_dir=resolve_bin_dir(),
            model_dir=resolve_model_dir(),
            manifest_path=get_manifest_path(),
            llama_cache_ram_mib=_parse_optional_int(os.environ.get("FLUENCIEER_LLAMA_CACHE_RAM")),
            max_host_ram_mb=float(os.environ.get("FLUENCIEER_MAX_HOST_RAM_MB", "2400")),
            max_vram_mb=float(os.environ.get("FLUENCIEER_MAX_VRAM_MB", "2800")),
        )
