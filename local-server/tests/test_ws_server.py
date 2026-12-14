"""Integration tests for LocalWebSocketServer (FR-13 & FR-15)."""

from __future__ import annotations

import asyncio
import json
import time

import websockets
from websockets.exceptions import ConnectionClosed, InvalidStatus

from _runner import assert_raises, run_file

from app.auth import AuthManager
from app.config import ServerConfig
from app.diagnostics import DiagnosticsBuffer
from app.ws_server import LocalWebSocketServer, WS_CLOSE_AUTH_FAILED, WS_CLOSE_CLIENT_BUSY

ALLOWED_ORIGIN = "chrome-extension://fluencieertestid0000000000000000"


async def test_ws_rejects_bad_origin_and_auth_timeout() -> None:
    cfg = ServerConfig(
        ws_port=0,
        extension_id="fluencieertestid0000000000000000",
        ws_auth_timeout_seconds=0.25,
    )
    auth = AuthManager(cfg.allowed_origins)
    diag = DiagnosticsBuffer()
    server = LocalWebSocketServer(cfg, auth, diag)
    port = await server.start()
    url = f"ws://127.0.0.1:{port}"

    try:
        # 1. Unauthorized Origin -> HTTP 403 during upgrade
        with assert_raises(InvalidStatus) as exc_info:
            async with websockets.connect(url, origin="https://evil.example"):
                pass
        assert exc_info.value is not None and exc_info.value.response.status_code == 403

        # 2. Valid Origin but silent client -> closed with 4401 within timeout
        async with websockets.connect(url, origin=ALLOWED_ORIGIN) as ws:
            with assert_raises(ConnectionClosed) as close_exc:
                await asyncio.wait_for(ws.recv(), timeout=1.5)
            assert close_exc.value is not None and close_exc.value.rcvd is not None
            assert close_exc.value.rcvd.code == WS_CLOSE_AUTH_FAILED
    finally:
        await server.stop()


async def test_ws_pair_max_clients_one_and_fast_disconnect_hook() -> None:
    cfg = ServerConfig(
        ws_port=0,
        extension_id="fluencieertestid0000000000000000",
        ws_auth_timeout_seconds=1.0,
    )
    auth = AuthManager(cfg.allowed_origins)
    code = auth.generate_pairing_code()
    diag = DiagnosticsBuffer()

    disconnected_at: list[float] = []

    async def on_disconnect() -> None:
        disconnected_at.append(time.perf_counter())

    server = LocalWebSocketServer(cfg, auth, diag, on_disconnect=on_disconnect)
    port = await server.start()
    url = f"ws://127.0.0.1:{port}"

    try:
        async with websockets.connect(url, origin=ALLOWED_ORIGIN) as ws1:
            await ws1.send(json.dumps({"type": "auth.pair", "code": code}))
            reply = json.loads(await ws1.recv())
            assert reply["type"] == "auth.ok"
            token = reply["token"]
            assert len(token) == 64

            # 2nd concurrent client must be rejected with 4409
            async with websockets.connect(url, origin=ALLOWED_ORIGIN) as ws2:
                with assert_raises(ConnectionClosed) as close_exc:
                    await asyncio.wait_for(ws2.recv(), timeout=1.0)
                assert close_exc.value is not None and close_exc.value.rcvd is not None
                assert close_exc.value.rcvd.code == WS_CLOSE_CLIENT_BUSY

            # Ping/pong works over authenticated channel
            await ws1.send(json.dumps({"type": "ping", "seq": 7}))
            pong = json.loads(await ws1.recv())
            assert pong == {"type": "pong", "seq": 7}

            close_start = time.perf_counter()

        # Wait briefly for server disconnect hook
        for _ in range(50):
            if disconnected_at:
                break
            await asyncio.sleep(0.005)
        assert len(disconnected_at) == 1
        assert (disconnected_at[0] - close_start) < 0.25

        # Reconnect using issued 256-bit session token
        async with websockets.connect(url, origin=ALLOWED_ORIGIN) as ws3:
            await ws3.send(json.dumps({"type": "auth.token", "token": token}))
            reply3 = json.loads(await ws3.recv())
            assert reply3["type"] == "auth.ok"
    finally:
        await server.stop()


if __name__ == "__main__":
    run_file(globals())
