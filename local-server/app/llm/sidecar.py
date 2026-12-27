"""llama-server.exe CUDA/Vulkan sidecar lifecycle, Win32 Job Object & /health watchdog.

Implements:
- Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) for 0 zombie processes on crash/kill
- `CREATE_NO_WINDOW` subprocess launch with ephemeral 256-bit `--api-key`
- Persistent `httpx.AsyncClient` keep-alive pool
- Unified GPU KV cache with `--no-cache-idle-slots` so all 3 parallel slots stay
  GPU-resident across background prefills and generations (prevents `llama-server b12754`
  from evicting idle unified-KV slots to RAM on every new task)
- Startup self-test probing `GET /health`, `POST /slots/0?action=erase` (auto-engaging
  1-token dummy overwrite fallback across slots 0..2 if unsupported on llama.cpp b12754),
  and Host RAM / GPU VRAM telemetry
- Async 2s `/health` watchdog with exponential backoff (0.5s, 1.0s, 2.0s; max 3 retries / 60s)
"""

from __future__ import annotations

import asyncio
import ctypes
import secrets
import shutil
import subprocess
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
import psutil

from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.core.runtime_log import log_event

CREATE_NO_WINDOW = 0x08000000
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9


if sys.platform == "win32":
    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    _KERNEL32.CreateJobObjectW.restype = ctypes.c_void_p
    _KERNEL32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    _KERNEL32.SetInformationJobObject.restype = ctypes.c_int
    _KERNEL32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _KERNEL32.AssignProcessToJobObject.restype = ctypes.c_int
    _KERNEL32.CloseHandle.argtypes = [ctypes.c_void_p]
    _KERNEL32.CloseHandle.restype = ctypes.c_int

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


class Win32JobObject:
    """Windows Job Object configured with `KILL_ON_JOB_CLOSE` so children die with parent."""

    def __init__(self) -> None:
        self._handle: int | None = None
        if sys.platform != "win32":
            return

        handle = _KERNEL32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(f"CreateJobObjectW failed: winerror={ctypes.get_last_error()}")

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _KERNEL32.SetInformationJobObject(
            ctypes.c_void_p(handle),
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = ctypes.get_last_error()
            _KERNEL32.CloseHandle(ctypes.c_void_p(handle))
            raise OSError(f"SetInformationJobObject failed: winerror={err}")

        self._handle = int(handle)

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign_process(self, proc: subprocess.Popen[Any]) -> None:
        """Bind a running `subprocess.Popen` child process to this Job Object."""
        if sys.platform != "win32" or self._handle is None:
            return
        proc_handle = getattr(proc, "_handle", None)
        if proc_handle is None:
            raise RuntimeError("Child process handle unavailable for Win32 Job Object assignment")
        ok = _KERNEL32.AssignProcessToJobObject(
            ctypes.c_void_p(self._handle),
            ctypes.c_void_p(int(proc_handle)),
        )
        if not ok:
            raise OSError(f"AssignProcessToJobObject failed: winerror={ctypes.get_last_error()}")

    def close(self) -> None:
        """Close the Job Object handle (terminating all assigned child processes on Windows)."""
        if sys.platform != "win32" or self._handle is None:
            return
        handle = self._handle
        self._handle = None
        _KERNEL32.CloseHandle(ctypes.c_void_p(handle))


@dataclass(slots=True)
class StartupSelfTestResult:
    healthy: bool
    slot_erase_supported: bool
    rss_mb: float
    private_mb: float
    vram_mb: float | None
    startup_ms: float


def probe_nvidia_vram_mb() -> float | None:
    """Query used NVIDIA GPU VRAM (MiB) via `nvidia-smi` if available; returns None otherwise."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 2.0,
            "check": True,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = CREATE_NO_WINDOW
        out = subprocess.run(
            [nvidia_smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            **kwargs,
        ).stdout.strip()
        first_line = out.splitlines()[0].strip()
        return float(first_line)
    except Exception:
        return None


def measure_process_tree_ram_mb(sidecar_pid: int | None = None) -> tuple[float, float]:
    """Return `(rss_mb, private_mb)` summed across current Python process + sidecar process."""
    rss_bytes = 0
    private_bytes = 0
    pids = [psutil.Process().pid]
    if sidecar_pid is not None:
        pids.append(sidecar_pid)

    for pid in pids:
        try:
            mem = psutil.Process(pid).memory_info()
            rss_bytes += getattr(mem, "rss", 0)
            private_bytes += getattr(mem, "private", getattr(mem, "rss", 0))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    mb = 1024.0 * 1024.0
    return round(rss_bytes / mb, 2), round(private_bytes / mb, 2)


class LlamaSidecarManager:
    """Manages `llama-server.exe` child process, Win32 Job Object, and async `/health` watchdog."""

    BACKOFF_DELAYS_SECONDS: tuple[float, ...] = (0.5, 1.0, 2.0)

    def __init__(
        self,
        config: ServerConfig,
        diagnostics: DiagnosticsBuffer,
        *,
        on_state_change: Callable[[str], Awaitable[None]] | None = None,
        event_bus: Any | None = None,
        extension_ws_connected_provider: Callable[[], bool] | None = None,
    ) -> None:
        self._config = config
        self._diagnostics = diagnostics
        self._on_state_change = on_state_change
        self._event_bus = event_bus
        self._ext_ws_connected_provider = extension_ws_connected_provider
        self._api_key: str = secrets.token_hex(32)
        if self._event_bus is not None and hasattr(self._event_bus, "register_secret"):
            self._event_bus.register_secret(self._api_key)
        self._job: Win32JobObject | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._client: httpx.AsyncClient | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._stopping: bool = False
        self._slot_erase_supported: bool = True
        self._restart_timestamps: deque[float] = deque()
        self._total_restarts: int = 0
        self._llama_status: str = "stopped"

    def set_extension_ws_connected_provider(self, provider: Callable[[], bool] | None) -> None:
        self._ext_ws_connected_provider = provider

    async def emit_health_snapshot(self, *, llama_status: str | None = None) -> dict[str, Any]:
        """Collect RAM/VRAM & sidecar status and emit `sys.health` to the event bus."""
        if llama_status is not None:
            self._llama_status = llama_status
        rss_mb, private_mb = measure_process_tree_ram_mb(self.pid)
        vram_mb = await asyncio.to_thread(probe_nvidia_vram_mb)
        ext_connected = (
            bool(self._ext_ws_connected_provider())
            if self._ext_ws_connected_provider is not None
            else False
        )
        payload: dict[str, Any] = {
            "vram_mb": vram_mb,
            "max_vram_mb": self._config.max_vram_mb,
            "rss_mb": rss_mb,
            "private_mb": private_mb,
            "llama_status": self._llama_status,
            "gpu_backend": "cuda" if vram_mb is not None else "cpu_or_vulkan",
            "watchdog_restarts": self._total_restarts,
            "erase_slots_mode": "erase" if self._slot_erase_supported else "dummy_overwrite",
            "extension_ws_connected": ext_connected,
        }
        if self._event_bus is not None:
            self._event_bus.emit("sys.health", payload)
        return payload

    @property
    def api_key(self) -> str:
        return self._api_key

    @property
    def base_url(self) -> str:
        return self._config.llama_base_url

    @property
    def slot_erase_supported(self) -> bool:
        return self._slot_erase_supported

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None and self._proc.poll() is None else None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError("LlamaSidecarManager is not started")
        return self._client

    def build_command(self) -> list[str]:
        """Construct the exact `llama-server.exe` command line with ephemeral `--api-key`."""
        cmd = [
            str(self._config.llama_server_path),
            "-m",
            str(self._config.qwen_model_path),
            "-ngl",
            str(self._config.llama_n_gpu_layers),
            "-c",
            str(self._config.llama_ctx_size),
            "-np",
            str(self._config.llama_parallel_slots),
            "--kv-unified",
            "--no-cache-idle-slots",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-ub",
            str(self._config.llama_ubatch_size),
            "-b",
            str(self._config.llama_batch_size),
            "--cache-reuse",
            str(self._config.llama_cache_reuse),
            "--slots",
            "--host",
            self._config.llama_host,
            "--port",
            str(self._config.llama_port),
            "--api-key",
            self._api_key,
        ]
        if self._config.llama_cache_ram_mib is not None:
            cmd.extend(["--cache-ram", str(self._config.llama_cache_ram_mib)])
        return cmd

    async def start(self, *, start_watchdog: bool = True) -> StartupSelfTestResult:
        """Spawn `llama-server.exe`, run startup self-test, and optionally start watchdog."""
        self._stopping = False
        if not self._config.llama_server_path.is_file():
            raise FileNotFoundError(
                f"llama-server binary not found at {self._config.llama_server_path}"
            )
        if not self._config.qwen_model_path.is_file():
            raise FileNotFoundError(
                f"Qwen2.5 GGUF model not found at {self._config.qwen_model_path}"
            )

        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._config.llama_base_url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=httpx.Timeout(connect=2.0, read=15.0, write=5.0, pool=5.0),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=6),
            )

        t0 = time.perf_counter()
        try:
            await self._spawn_process_async()
            await self._wait_for_health(timeout=self._config.sidecar_startup_timeout_seconds)
        except Exception:
            await asyncio.to_thread(self._terminate_process_sync)
            if self._client is not None:
                await self._client.aclose()
                self._client = None
            raise
        startup_ms = (time.perf_counter() - t0) * 1000.0

        self._slot_erase_supported = await self._probe_slot_erase()
        rss_mb, private_mb = measure_process_tree_ram_mb(self.pid)
        vram_mb = await asyncio.to_thread(probe_nvidia_vram_mb)

        self._diagnostics.record(
            "SIDECAR_STARTED",
            mttr_ms=startup_ms,
            rss_mb=rss_mb,
            private_mb=private_mb,
            vram_mb=vram_mb,
        )
        log_event(
            "SIDECAR",
            "llama-server ready",
            port=self._config.llama_port,
            startup_ms=startup_ms,
            vram_mb=vram_mb,
            private_mb=private_mb,
            rss_mb=rss_mb,
            slot_erase=self._slot_erase_supported,
        )
        if private_mb > self._config.max_host_ram_mb:
            self._diagnostics.record(
                "SIDECAR_RAM_BUDGET_WARN",
                error_code="HOST_RAM_EXCEEDED",
                private_mb=private_mb,
                rss_mb=rss_mb,
            )
        if vram_mb is not None and vram_mb > self._config.max_vram_mb:
            self._diagnostics.record(
                "SIDECAR_VRAM_BUDGET_WARN",
                error_code="GPU_VRAM_EXCEEDED",
                vram_mb=vram_mb,
            )

        if start_watchdog and (self._watchdog_task is None or self._watchdog_task.done()):
            self._watchdog_task = asyncio.create_task(
                self._watchdog_loop(), name="llama-sidecar-watchdog"
            )

        self._llama_status = "ready"
        if self._event_bus is not None:
            ext_connected = (
                bool(self._ext_ws_connected_provider())
                if self._ext_ws_connected_provider is not None
                else False
            )
            self._event_bus.emit(
                "sys.health",
                {
                    "vram_mb": vram_mb,
                    "max_vram_mb": self._config.max_vram_mb,
                    "rss_mb": rss_mb,
                    "private_mb": private_mb,
                    "llama_status": self._llama_status,
                    "gpu_backend": "cuda" if vram_mb is not None else "cpu_or_vulkan",
                    "watchdog_restarts": self._total_restarts,
                    "erase_slots_mode": "erase" if self._slot_erase_supported else "dummy_overwrite",
                    "extension_ws_connected": ext_connected,
                },
            )

        return StartupSelfTestResult(
            healthy=True,
            slot_erase_supported=self._slot_erase_supported,
            rss_mb=rss_mb,
            private_mb=private_mb,
            vram_mb=vram_mb,
            startup_ms=round(startup_ms, 2),
        )

    async def _spawn_process_async(self) -> None:
        await asyncio.to_thread(self._terminate_process_sync)
        self._spawn_process()

    def _spawn_process(self) -> None:
        if self._job is None:
            self._job = Win32JobObject()

        cmd = self.build_command()
        popen_kwargs: dict[str, Any] = {
            "cwd": str(self._config.bin_dir),
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = CREATE_NO_WINDOW

        proc = subprocess.Popen(cmd, **popen_kwargs)
        try:
            self._job.assign_process(proc)
        except Exception:
            proc.kill()
            proc.wait(timeout=3.0)
            raise
        self._proc = proc

    async def check_health(self) -> bool:
        """Return True iff `llama-server` process is alive and `/health` responds HTTP 200."""
        if self._proc is None or self._proc.poll() is not None:
            return False
        if self._client is None:
            return False
        try:
            resp = await self._client.get("/health", timeout=1.5)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def _verify_api_key_matches(self) -> bool:
        """Verify `/slots` accepts our ephemeral `--api-key` (detects stale server on same port)."""
        if self._client is None:
            return False
        try:
            resp = await self._client.get("/slots", timeout=1.5)
            return resp.status_code != 401
        except httpx.HTTPError:
            return False

    async def _wait_for_health(self, *, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc is None or self._proc.poll() is not None:
                code = self._proc.returncode if self._proc else -1
                self._diagnostics.record(
                    "SIDECAR_START_FAILED",
                    error_code="PROCESS_EXITED_EARLY",
                    http_status=code,
                )
                raise RuntimeError(f"llama-server exited prematurely with code {code}")
            if await self.check_health():
                if await self._verify_api_key_matches():
                    return
                self._diagnostics.record(
                    "SIDECAR_START_FAILED",
                    error_code="PORT_CONFLICT_401",
                    http_status=401,
                )
                raise RuntimeError(
                    f"Port {self._config.llama_port} is already occupied by another llama-server "
                    f"(401 Unauthorized on /slots). Stop the existing server or set FLUENCIEER_LLAMA_PORT."
                )
            await asyncio.sleep(0.15)
        self._diagnostics.record("SIDECAR_START_FAILED", error_code="HEALTH_TIMEOUT")
        raise TimeoutError(f"llama-server /health did not become ready within {timeout:.1f}s")

    async def _probe_slot_erase(self) -> bool:
        """Probe `POST /slots/0?action=erase` on startup; fall back to dummy overwrite if non-200."""
        if self._client is None:
            return False
        try:
            resp = await self._client.post("/slots/0", params={"action": "erase"}, timeout=2.0)
            if resp.status_code == 200:
                self._diagnostics.record("SLOT_ERASE_SUPPORTED", slot_id=0, http_status=200)
                return True
            self._diagnostics.record(
                "SLOT_ERASE_FALLBACK_ENABLED",
                error_code="SLOT_ERASE_UNSUPPORTED",
                slot_id=0,
                http_status=resp.status_code,
            )
            return False
        except httpx.HTTPError:
            self._diagnostics.record(
                "SLOT_ERASE_FALLBACK_ENABLED",
                error_code="SLOT_ERASE_PROBE_ERROR",
                slot_id=0,
            )
            return False

    async def wipe_all_slots(self) -> float:
        """Zero-retention KV cache wipe across all parallel slots (`FR-15`, target < 1s).

        Uses `POST /slots/{id}?action=erase` when supported, otherwise executes parallel
        1-token dummy overwrite (`cache_prompt=False`) across slots `0..np-1`.
        Returns elapsed wipe duration in milliseconds.
        """
        t0 = time.perf_counter()
        if self._client is None or self._proc is None or self._proc.poll() is not None:
            return 0.0

        num_slots = self._config.llama_parallel_slots
        wipe_ok = False
        if self._slot_erase_supported:
            results = await asyncio.gather(
                *(
                    self._client.post(f"/slots/{slot_id}", params={"action": "erase"}, timeout=2.0)
                    for slot_id in range(num_slots)
                ),
                return_exceptions=True,
            )
            wipe_ok = all(
                isinstance(r, httpx.Response) and r.status_code == 200 for r in results
            )
            if not wipe_ok:
                self._slot_erase_supported = False
                wipe_ok = await self._dummy_overwrite_slots(num_slots)
        else:
            wipe_ok = await self._dummy_overwrite_slots(num_slots)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if wipe_ok:
            self._diagnostics.record("KV_SLOTS_WIPED", wipe_ms=elapsed_ms)
        else:
            self._diagnostics.record(
                "KV_WIPE_FAILED",
                error_code="SLOT_OVERWRITE_FAILED",
                wipe_ms=elapsed_ms,
            )
        log_event(
            "SIDECAR",
            "KV slots wiped",
            slots=num_slots,
            mode="erase" if self._slot_erase_supported else "dummy_overwrite",
            ok=wipe_ok,
            wipe_ms=elapsed_ms,
        )
        return round(elapsed_ms, 2)

    async def _dummy_overwrite_slots(self, num_slots: int) -> bool:
        if self._client is None:
            return False
        results = await asyncio.gather(
            *(
                self._client.post(
                    "/completion",
                    json={
                        "prompt": " ",
                        "n_predict": 1,
                        "cache_prompt": False,
                        "id_slot": slot_id,
                    },
                    timeout=3.0,
                )
                for slot_id in range(num_slots)
            ),
            return_exceptions=True,
        )
        return all(isinstance(r, httpx.Response) and r.status_code == 200 for r in results)

    async def _watchdog_loop(self) -> None:
        """Poll `/health` every 2s and restart with exponential backoff on failure."""
        exhausted_logged = False
        health_tick = 0
        while not self._stopping:
            await asyncio.sleep(self._config.watchdog_interval_seconds)
            if self._stopping:
                break
            if await self.check_health():
                exhausted_logged = False
                self._llama_status = "ready"
                health_tick += 1
                if self._event_bus is not None and (health_tick % 2 == 0):
                    await self.emit_health_snapshot(llama_status="ready")
                continue

            now = time.monotonic()
            while self._restart_timestamps and now - self._restart_timestamps[0] > 60.0:
                self._restart_timestamps.popleft()

            if len(self._restart_timestamps) >= self._config.watchdog_max_restarts_per_minute:
                if not exhausted_logged:
                    self._diagnostics.record(
                        "SIDECAR_WATCHDOG_EXHAUSTED",
                        error_code="MAX_RESTARTS_PER_MINUTE",
                        attempt=len(self._restart_timestamps),
                    )
                    exhausted_logged = True
                    self._llama_status = "exhausted"
                    if self._event_bus is not None:
                        await self.emit_health_snapshot(llama_status="exhausted")
                    if self._on_state_change is not None:
                        await self._on_state_change("exhausted")
                wait_s = max(0.5, 60.0 - (now - self._restart_timestamps[0]))
                await asyncio.sleep(min(wait_s, 10.0))
                continue

            self._diagnostics.record("SIDECAR_UNHEALTHY", error_code="HEALTH_CHECK_FAILED")
            log_event("SIDECAR", "watchdog detected unhealthy llama-server; restarting")
            self._llama_status = "unhealthy"
            if self._event_bus is not None:
                await self.emit_health_snapshot(llama_status="unhealthy")
            if self._on_state_change is not None:
                await self._on_state_change("unhealthy")
            recovered = await self._attempt_recovery()
            if recovered:
                exhausted_logged = False
                self._llama_status = "ready"
                log_event("SIDECAR", "watchdog recovered llama-server")
                if self._event_bus is not None:
                    await self.emit_health_snapshot(llama_status="ready")
                if self._on_state_change is not None:
                    await self._on_state_change("recovered")

    async def _attempt_recovery(self) -> bool:
        now = time.monotonic()
        while self._restart_timestamps and now - self._restart_timestamps[0] > 60.0:
            self._restart_timestamps.popleft()

        if len(self._restart_timestamps) >= self._config.watchdog_max_restarts_per_minute:
            return False

        recovery_start = time.perf_counter()
        for idx, delay in enumerate(self.BACKOFF_DELAYS_SECONDS, start=1):
            if self._stopping:
                return False
            if len(self._restart_timestamps) >= self._config.watchdog_max_restarts_per_minute:
                break
            await asyncio.sleep(delay)
            self._restart_timestamps.append(time.monotonic())
            self._total_restarts += 1
            try:
                await self._spawn_process_async()
                await self._wait_for_health(
                    timeout=min(15.0, self._config.sidecar_startup_timeout_seconds)
                )
                mttr_ms = (time.perf_counter() - recovery_start) * 1000.0
                self._slot_erase_supported = await self._probe_slot_erase()
                self._diagnostics.record(
                    "SIDECAR_RECOVERED",
                    mttr_ms=mttr_ms,
                    attempt=idx,
                )
                return True
            except Exception:
                await asyncio.to_thread(self._terminate_process_sync)
                self._diagnostics.record(
                    "SIDECAR_RESTART_RETRY_FAILED",
                    error_code="RECOVERY_ATTEMPT_FAILED",
                    attempt=idx,
                )
        return False

    def _terminate_process_sync(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass

    async def stop(self) -> None:
        """Stop watchdog, wipe KV slots if alive, terminate sidecar, and close Job Object."""
        self._stopping = True
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None

        try:
            await self.wipe_all_slots()
        except Exception:
            pass

        await asyncio.to_thread(self._terminate_process_sync)
        if self._job is not None:
            self._job.close()
            self._job = None

        if self._client is not None:
            await self._client.aclose()
            self._client = None

        self._llama_status = "stopped"
        if self._event_bus is not None:
            await self.emit_health_snapshot(llama_status="stopped")
        self._diagnostics.record("SIDECAR_STOPPED")
