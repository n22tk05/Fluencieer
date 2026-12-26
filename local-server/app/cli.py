"""CLI entrypoint, first-run asset bootstrap, and GPU benchmark for Fluencieer Local Server."""

from __future__ import annotations

import argparse
import asyncio
import json
import signal
import socket
import time
from collections.abc import Sequence
from typing import Any

from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.llm.downloader import AssetDownloader


async def run_warm_branch_benchmark(config: ServerConfig) -> int:
    """Warm 3-slot RTX 3050 benchmark verifying Phase 2 latency & quality guard."""
    from app.main import FluencieerLocalServer

    # Pick an ephemeral free loopback port so benchmark never collides with a running server on 8081
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        config.llama_port = int(sock.getsockname()[1])

    app = FluencieerLocalServer(config)
    await app.sidecar.start(start_watchdog=False)
    try:
        app.context.set_summary(
            "Sprint standup. Ticket UI-104: fixed unresponsive checkout button on Safari by removing sticky overlay."
        )
        app.context.set_vocab(["UI-104", "Safari", "checkout button", "sticky overlay", "CSS"])
        app.context.add_opponent_turn("Awesome. Can you give us a quick update on ticket UI-104?")

        spoken = "Sure, for UI-104 I fixed the "
        prompt = app.context.build_completion_prompt(spoken)
        slot_prompts = app.context.build_intent_branch_prompts(spoken, num_slots=3)
        prefill_ms = await app.branch_engine.prefill_all_slots(prompt)

        totals: list[float] = []
        last_result = None
        for idx in range(5):
            res = await app.branch_engine.generate_branches(
                request_id=f"bench-{idx}",
                prompt=prompt,
                spoken_prefix=spoken,
                slot_prompts=slot_prompts,
            )
            totals.append(res.total_ms)
            last_result = res

        totals_sorted = sorted(totals)
        p50 = totals_sorted[len(totals_sorted) // 2]
        p95 = totals_sorted[-1]
        print(
            json.dumps(
                {
                    "bg_prefill_ms": prefill_ms,
                    "runs_ms": totals,
                    "p50_ms": p50,
                    "p95_ms": p95,
                    "last_mode": last_result.mode if last_result else None,
                    "branches": [b.to_dict() for b in last_result.branches] if last_result else [],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        await app.stop()


async def ensure_runtime_assets_cli(config: ServerConfig) -> None:
    """Auto-download & verify missing runtime/model assets on first run with CLI progress."""
    diag = DiagnosticsBuffer()
    dl = AssetDownloader(config, diag)
    missing = dl.missing_assets()
    if not missing:
        return

    total_mb = sum(spec.size_bytes for spec in missing) / (1024 * 1024)
    print(
        f"[Fluencieer] First-run setup: downloading {len(missing)} asset(s) (~{total_mb:.0f} MB) "
        f"into {config.bin_dir.parent} (resumable + SHA-256 verified)...",
        flush=True,
    )
    last_print_ts = 0.0

    async def _on_progress(ev: Any) -> None:
        nonlocal last_print_ts
        now = time.monotonic()
        if ev.status == "downloading":
            if (now - last_print_ts) < 0.35:
                return
            last_print_ts = now
            pct = (ev.downloaded_bytes / max(1, ev.total_bytes)) * 100.0
            dl_mb = ev.downloaded_bytes / (1024 * 1024)
            tot_mb = ev.total_bytes / (1024 * 1024)
            print(
                f"\r[Fluencieer] Downloading {ev.asset_id}: {pct:5.1f}% ({dl_mb:.1f} / {tot_mb:.1f} MB)",
                end="",
                flush=True,
            )
        elif ev.status == "verifying":
            print(f"\n[Fluencieer] Verifying SHA-256 for {ev.asset_id}...", flush=True)
        elif ev.status == "extracting":
            print(f"[Fluencieer] Extracting {ev.asset_id}...", flush=True)
        elif ev.status == "completed":
            print(f"[Fluencieer] Ready: {ev.asset_id}", flush=True)

    await dl.ensure_all(on_progress=_on_progress, verify_existing=False)
    print("[Fluencieer] All runtime & model assets are ready.", flush=True)


async def _async_main(argv: Sequence[str] | None = None) -> int:
    from app.main import FluencieerLocalServer

    parser = argparse.ArgumentParser(description="Fluencieer Local Server")
    parser.add_argument("--no-sidecar", action="store_true", help="Start WS server without llama-server")
    parser.add_argument("--check-assets", action="store_true", help="Report asset resolution & exit")
    parser.add_argument(
        "--download-assets",
        action="store_true",
        help="Download and verify missing runtime/model assets & exit",
    )
    parser.add_argument("--print-config", action="store_true", help="Print resolved config & exit")
    parser.add_argument(
        "--probe-code",
        metavar="CODE",
        help="Connect to running local WS server with 6-char pairing code, test ping + diagnostics, and exit",
    )
    parser.add_argument(
        "--benchmark-branch",
        action="store_true",
        help="Run a warm 3-slot Phase 2 branch latency benchmark against local llama-server and exit",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = ServerConfig.from_env()
    if args.probe_code:
        import websockets

        url = f"ws://{config.ws_host}:{config.ws_port}"
        origin = config.allowed_origins[0]
        async with websockets.connect(url, origin=origin) as ws:
            await ws.send(json.dumps({"type": "auth.pair", "code": args.probe_code}))
            print("AUTH:", await ws.recv())
            await ws.send(json.dumps({"type": "ping", "seq": 1}))
            print("PING:", await ws.recv())
            await ws.send(json.dumps({"type": "diagnostics.summary", "seq": 2}))
            print("DIAG:", await ws.recv())
        return 0

    if args.benchmark_branch:
        return await run_warm_branch_benchmark(config)

    if args.print_config:
        print(
            json.dumps(
                {
                    "ws_url": f"ws://{config.ws_host}:{config.ws_port}",
                    "llama_url": config.llama_base_url,
                    "bin_dir": str(config.bin_dir),
                    "model_dir": str(config.model_dir),
                    "llama_server_exists": config.llama_server_path.is_file(),
                    "qwen_model_exists": config.qwen_model_path.is_file(),
                    "gloss_dict_exists": config.gloss_dict_path.is_file(),
                    "allowed_origins": list(config.allowed_origins),
                },
                indent=2,
            )
        )
        return 0

    if args.check_assets:
        diag = DiagnosticsBuffer()
        dl = AssetDownloader(config, diag)
        missing = [spec.id for spec in dl.missing_assets()]
        print(json.dumps({"missing_assets": missing, "ready": len(missing) == 0}, indent=2))
        return 0 if not missing else 2

    if args.download_assets:
        await ensure_runtime_assets_cli(config)
        return 0

    if not args.no_sidecar:
        await ensure_runtime_assets_cli(config)

    app = FluencieerLocalServer(config)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, app.request_stop)
        except NotImplementedError:
            signal.signal(sig, lambda *_a: loop.call_soon_threadsafe(app.request_stop))

    await app.run_forever(enable_sidecar=not args.no_sidecar)
    return 0


def cli_main(argv: Sequence[str] | None = None) -> int:
    try:
        return asyncio.run(_async_main(argv))
    except KeyboardInterrupt:
        return 0
