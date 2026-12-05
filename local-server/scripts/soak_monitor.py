"""60-minute Phase 6 soak telemetry monitor for Fluencieer Local Server (SM-1..SM-4).

Samples every 10s (configurable):
- Local Server + llama-server.exe combined Windows Host Private Working Set / RSS (<= 2,400 MB)
- NVIDIA GPU VRAM via `nvidia-smi` (<= 1,800 MB)
- Local `llama-server /health` availability (zero crashes / hangs)

Outputs a concise pass/fail JSON summary at the end (zero transcript or audio data).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

import httpx
import psutil


@dataclass(slots=True)
class SoakSample:
    elapsed_s: float
    host_ram_mb: float
    gpu_vram_mb: float | None
    llama_healthy: bool
    process_count: int


def _sample_fluencieer_ram_mb() -> tuple[float, int]:
    total_bytes = 0
    count = 0
    for proc in psutil.process_iter(["name", "cmdline", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline = " ".join(proc.info.get("cmdline") or []).lower()
            is_llama = "llama-server" in name
            is_fluencieer = (
                "fluencieer" in name
                or ("python" in name and ("app.main" in cmdline or "app.tray" in cmdline))
            )
            if not (is_llama or is_fluencieer):
                continue
            mem = proc.info.get("memory_info")
            if mem is not None:
                # Use Windows Private Working Set (uss/private) when available, else rss
                total_bytes += getattr(mem, "private", mem.rss)
                count += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return round(total_bytes / (1024 * 1024), 2), count


def _sample_gpu_vram_mb() -> float | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
    except Exception:
        return None
    total = 0.0
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        if "llama-server" in parts[0].lower():
            try:
                total += float(parts[1])
            except ValueError:
                pass
    return round(total, 2)


def _check_llama_health(url: str) -> bool:
    try:
        resp = httpx.get(url, timeout=2.0)
        return resp.status_code == 200
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fluencieer 60-minute resource soak monitor")
    parser.add_argument("--duration-min", type=float, default=60.0, help="Soak duration in minutes (default: 60)")
    parser.add_argument("--interval-sec", type=float, default=10.0, help="Sampling interval in seconds (default: 10)")
    parser.add_argument("--llama-health-url", default="http://127.0.0.1:8081/health")
    parser.add_argument("--max-ram-mb", type=float, default=2400.0)
    parser.add_argument("--max-vram-mb", type=float, default=1800.0)
    args = parser.parse_args(argv)

    deadline = time.monotonic() + (args.duration_min * 60.0)
    t0 = time.monotonic()
    samples: list[SoakSample] = []

    print(
        f"[SOAK] Monitoring Fluencieer for {args.duration_min:.1f} min "
        f"(interval={args.interval_sec:.0f}s, limits: RAM<={args.max_ram_mb:.0f}MB, VRAM<={args.max_vram_mb:.0f}MB)",
        flush=True,
    )
    try:
        while True:
            elapsed = round(time.monotonic() - t0, 1)
            ram_mb, proc_count = _sample_fluencieer_ram_mb()
            vram_mb = _sample_gpu_vram_mb()
            healthy = _check_llama_health(args.llama_health_url)
            s = SoakSample(
                elapsed_s=elapsed,
                host_ram_mb=ram_mb,
                gpu_vram_mb=vram_mb,
                llama_healthy=healthy,
                process_count=proc_count,
            )
            samples.append(s)
            vram_str = f"{vram_mb:.1f}MB" if vram_mb is not None else "n/a"
            print(
                f"[SOAK t={elapsed:6.1f}s] procs={proc_count} ram={ram_mb:7.1f}MB "
                f"vram={vram_str} llama_health={'OK' if healthy else 'DOWN'}",
                flush=True,
            )
            if time.monotonic() >= deadline:
                break
            time.sleep(min(args.interval_sec, max(0.1, deadline - time.monotonic())))
    except KeyboardInterrupt:
        print("\n[SOAK] Interrupted by user — summarizing collected samples...", flush=True)

    if not samples:
        return 1

    max_ram = max(s.host_ram_mb for s in samples)
    vram_vals = [s.gpu_vram_mb for s in samples if s.gpu_vram_mb is not None]
    max_vram = max(vram_vals) if vram_vals else None
    unhealthy_ticks = sum(1 for s in samples if not s.llama_healthy)
    passed = (
        max_ram <= args.max_ram_mb
        and (max_vram is None or max_vram <= args.max_vram_mb)
        and unhealthy_ticks == 0
    )

    summary: dict[str, Any] = {
        "passed": passed,
        "samples": len(samples),
        "elapsed_min": round(samples[-1].elapsed_s / 60.0, 2),
        "max_host_ram_mb": max_ram,
        "limit_host_ram_mb": args.max_ram_mb,
        "max_gpu_vram_mb": max_vram,
        "limit_gpu_vram_mb": args.max_vram_mb,
        "llama_unhealthy_ticks": unhealthy_ticks,
    }
    print("\n[SOAK SUMMARY]")
    print(json.dumps(summary, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
