"""Unit tests for LlamaSidecarManager command builder, slot-erase fallback & Win32 Job Object."""

from __future__ import annotations

import subprocess
import sys
import time

import httpx

from _runner import SkipTest, run_file, temp_dir

from app.config import ServerConfig
from app.diagnostics import DiagnosticsBuffer
from app.sidecar import LlamaSidecarManager, Win32JobObject


def test_build_command_includes_security_and_kv_flags() -> None:
    with temp_dir() as tmp_path:
        cfg = ServerConfig(
            bin_dir=tmp_path / "bin",
            model_dir=tmp_path / "models",
            llama_port=8099,
            llama_cache_ram_mib=0,
        )
        diag = DiagnosticsBuffer()
        mgr = LlamaSidecarManager(cfg, diag)
        cmd = mgr.build_command()

        assert "--host" in cmd and cmd[cmd.index("--host") + 1] == "127.0.0.1"
        assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8099"
        assert "--api-key" in cmd and len(cmd[cmd.index("--api-key") + 1]) == 64
        assert "-np" in cmd and cmd[cmd.index("-np") + 1] == "3"
        assert "--kv-unified" in cmd
        assert "-ctk" in cmd and cmd[cmd.index("-ctk") + 1] == "q8_0"
        assert "-ctv" in cmd and cmd[cmd.index("-ctv") + 1] == "q8_0"
        assert "--cache-ram" in cmd and cmd[cmd.index("--cache-ram") + 1] == "0"


async def test_slot_erase_fallback_engages_dummy_overwrite() -> None:
    with temp_dir() as tmp_path:
        cfg = ServerConfig(bin_dir=tmp_path / "bin", model_dir=tmp_path / "models")
        diag = DiagnosticsBuffer()
        mgr = LlamaSidecarManager(cfg, diag)

        called_paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            called_paths.append(f"{request.method} {request.url.path}")
            if request.url.path.startswith("/slots/"):
                return httpx.Response(501, json={"error": "not implemented"})
            if request.url.path == "/completion":
                return httpx.Response(200, json={"content": ""})
            return httpx.Response(404)

        class _DummyProc:
            def poll(self) -> None:
                return None

        mgr._proc = _DummyProc()  # type: ignore[assignment]
        mgr._client = httpx.AsyncClient(
            base_url=cfg.llama_base_url,
            transport=httpx.MockTransport(handler),
        )

        try:
            supported = await mgr._probe_slot_erase()
            assert supported is False
            mgr._slot_erase_supported = supported

            wipe_ms = await mgr.wipe_all_slots()
            assert wipe_ms >= 0.0
            assert called_paths.count("POST /completion") == 3
        finally:
            await mgr._client.aclose()


def test_win32_job_object_kills_child_on_close() -> None:
    if sys.platform != "win32":
        raise SkipTest("Win32 Job Object test is Windows-only")
    job = Win32JobObject()
    assert job.active is True
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        job.assign_process(proc)
        assert proc.poll() is None
        job.close()
        deadline = time.monotonic() + 3.0
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert proc.poll() is not None, "Child process survived Job Object close"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)
        job.close()


if __name__ == "__main__":
    run_file(globals())
