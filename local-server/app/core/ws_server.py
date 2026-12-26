"""Loopback-only WebSocket server with Origin check, 1s first-frame auth & max_clients=1 (FR-13, FR-15).

Protocol contract:
- Binds strictly to `127.0.0.1`
- HTTP Upgrade `Origin` must match `chrome-extension://<FIXED_ID>` (403 otherwise)
- `max_clients = 1` (rejects concurrent 2nd connection with WS close code `4409`)
- Client MUST send first auth frame within `1.0s` (`4401` on timeout / invalid auth):
  - `{"type": "auth.pair", "code": "ABCDEF"}` -> `{"type": "auth.ok", "token": "<64-hex>", "protocol_version": 1}`
  - `{"type": "auth.token", "token": "<64-hex>"}` -> `{"type": "auth.ok", "protocol_version": 1}`
- Post-auth typed JSON envelopes + raw binary PCM16 audio frames
- Disconnect hook fires immediately (`< 5ms`) to trigger `FR-15` session & KV wipe
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from app.core.auth import AuthManager
from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.core.runtime_log import log_event

WS_CLOSE_AUTH_FAILED = 4401
WS_CLOSE_CLIENT_BUSY = 4409
PROTOCOL_VERSION = 1


class AuthPairMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["auth.pair"]
    code: str = Field(min_length=4, max_length=16)


class AuthTokenMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["auth.token"]
    token: str = Field(min_length=64, max_length=64)


class ClientEnvelope(BaseModel):
    """Typed post-auth JSON control frame from Chrome Extension Side Panel."""

    model_config = ConfigDict(extra="allow")
    type: str = Field(min_length=1, max_length=64)
    seq: int | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


JsonMessageHandler = Callable[[ClientEnvelope, ServerConnection], Awaitable[None]]
BinaryMessageHandler = Callable[[bytes, ServerConnection], Awaitable[None]]
DisconnectHandler = Callable[[], Awaitable[None]]


class LocalWebSocketServer:
    """Single-client authenticated loopback WebSocket server."""

    def __init__(
        self,
        config: ServerConfig,
        auth: AuthManager,
        diagnostics: DiagnosticsBuffer,
        *,
        on_json_message: JsonMessageHandler | None = None,
        on_binary_message: BinaryMessageHandler | None = None,
        on_disconnect: DisconnectHandler | None = None,
    ) -> None:
        self._config = config
        self._auth = auth
        self._diagnostics = diagnostics
        self._on_json_message = on_json_message
        self._on_binary_message = on_binary_message
        self._on_disconnect = on_disconnect

        self._server: Server | None = None
        self._connecting_client: ServerConnection | None = None
        self._authenticated_client: ServerConnection | None = None
        self._client_lock = asyncio.Lock()
        self._bound_port: int | None = None

    @property
    def bound_port(self) -> int | None:
        return self._bound_port

    @property
    def has_active_client(self) -> bool:
        return self._authenticated_client is not None

    def _process_request(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        """Validate single `Origin` header during HTTP upgrade before WS handshake completes."""
        origins = request.headers.get_all("Origin")
        if len(origins) != 1 or not self._auth.validate_origin(origins[0]):
            self._diagnostics.record(
                "WS_ORIGIN_REJECTED",
                error_code="ORIGIN_FORBIDDEN",
                http_status=int(HTTPStatus.FORBIDDEN),
            )
            log_event("WS", "rejected unauthorized origin", status=403, origin=origins[0] if origins else "missing")
            return connection.respond(HTTPStatus.FORBIDDEN, "Forbidden origin\n")
        return None

    async def start(self) -> int:
        """Start listening on `127.0.0.1:<ws_port>` and return the actual bound port."""
        self._server = await serve(
            self._handle_connection,
            host=self._config.ws_host,
            port=self._config.ws_port,
            process_request=self._process_request,
            max_size=2 * 1024 * 1024,  # 2 MiB safety cap per frame
            ping_interval=20.0,
            ping_timeout=10.0,
        )
        sockets = self._server.sockets
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])
        else:
            self._bound_port = self._config.ws_port
        self._diagnostics.record("WS_SERVER_STARTED")
        return self._bound_port

    async def stop(self) -> None:
        """Close active/connecting client and shut down WebSocket server."""
        for client in (self._authenticated_client, self._connecting_client):
            if client is not None:
                try:
                    await client.close(code=1001, reason="Server shutting down")
                except Exception:
                    pass
        self._authenticated_client = None
        self._connecting_client = None

        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self._diagnostics.record("WS_SERVER_STOPPED")

    async def send_json(self, message: dict[str, Any]) -> bool:
        """Send a JSON frame strictly to the authenticated client."""
        client = self._authenticated_client
        if client is None:
            return False
        try:
            await client.send(json.dumps(message, separators=(",", ":")))
            return True
        except ConnectionClosed:
            return False

    async def _handle_connection(self, ws: ServerConnection) -> None:
        # Enforce max_clients=1 atomically across connecting + authenticated + teardown states
        async with self._client_lock:
            if self._connecting_client is not None or self._authenticated_client is not None:
                self._diagnostics.record(
                    "WS_SECOND_CLIENT_REJECTED",
                    error_code="MAX_CLIENTS_EXCEEDED",
                    http_status=WS_CLOSE_CLIENT_BUSY,
                )
                await ws.close(code=WS_CLOSE_CLIENT_BUSY, reason="Another client is already active")
                return
            self._connecting_client = ws

        authenticated = False
        try:
            authenticated = await self._authenticate_first_frame(ws)
            if not authenticated:
                return

            async with self._client_lock:
                self._authenticated_client = ws

            async for raw_message in ws:
                if isinstance(raw_message, bytes):
                    if self._on_binary_message is not None:
                        await self._on_binary_message(raw_message, ws)
                    continue

                await self._dispatch_json_frame(raw_message, ws)
        except ConnectionClosed:
            pass
        finally:
            t0 = time.perf_counter()
            # Stop server pushes immediately, but keep _connecting_client occupied until FR-15
            # teardown completes so a fast reconnect cannot race with KV cache wipe.
            async with self._client_lock:
                if self._authenticated_client is ws:
                    self._authenticated_client = None
            if authenticated and self._on_disconnect is not None:
                try:
                    await self._on_disconnect()
                except Exception:
                    self._diagnostics.record(
                        "WS_DISCONNECT_HOOK_ERROR",
                        error_code="TEARDOWN_FAILED",
                    )
            async with self._client_lock:
                if self._connecting_client is ws:
                    self._connecting_client = None
            disconnect_ms = (time.perf_counter() - t0) * 1000.0
            self._diagnostics.record("WS_CLIENT_DISCONNECTED", wipe_ms=disconnect_ms)
            log_event("WS", "client disconnected", authenticated=authenticated, teardown_ms=disconnect_ms)

    async def _authenticate_first_frame(self, ws: ServerConnection) -> bool:
        try:
            first_frame = await asyncio.wait_for(
                ws.recv(), timeout=self._config.ws_auth_timeout_seconds
            )
        except asyncio.TimeoutError:
            self._diagnostics.record(
                "WS_AUTH_FAILED",
                error_code="AUTH_TIMEOUT",
                http_status=WS_CLOSE_AUTH_FAILED,
            )
            await ws.close(code=WS_CLOSE_AUTH_FAILED, reason="Authentication timeout")
            return False
        except ConnectionClosed:
            return False

        if not isinstance(first_frame, str):
            self._diagnostics.record(
                "WS_AUTH_FAILED",
                error_code="AUTH_BINARY_REJECTED",
                http_status=WS_CLOSE_AUTH_FAILED,
            )
            await ws.close(code=WS_CLOSE_AUTH_FAILED, reason="Expected JSON auth frame")
            return False

        try:
            raw_obj = json.loads(first_frame)
        except json.JSONDecodeError:
            self._diagnostics.record(
                "WS_AUTH_FAILED",
                error_code="AUTH_INVALID_JSON",
                http_status=WS_CLOSE_AUTH_FAILED,
            )
            await ws.close(code=WS_CLOSE_AUTH_FAILED, reason="Malformed auth JSON")
            return False

        msg_type = raw_obj.get("type") if isinstance(raw_obj, dict) else None
        if msg_type == "auth.auto":
            token = self._auth.issue_auto_session_token()
            await ws.send(
                json.dumps(
                    {
                        "type": "auth.ok",
                        "token": token,
                        "protocol_version": PROTOCOL_VERSION,
                    },
                    separators=(",", ":"),
                )
            )
            self._diagnostics.record("WS_AUTH_AUTO_OK")
            log_event("WS", "client auto-authenticated via validated extension origin")
            return True

        if msg_type == "auth.pair":
            try:
                pair_msg = AuthPairMessage.model_validate(raw_obj)
            except ValidationError:
                await self._reject_auth(ws, "AUTH_SCHEMA_INVALID")
                return False
            token, status = self._auth.exchange_pairing_code(pair_msg.code)
            if token is None:
                await self._reject_auth(ws, status)
                return False
            await ws.send(
                json.dumps(
                    {
                        "type": "auth.ok",
                        "token": token,
                        "protocol_version": PROTOCOL_VERSION,
                    },
                    separators=(",", ":"),
                )
            )
            self._diagnostics.record("WS_AUTH_PAIR_OK")
            log_event("WS", "client authenticated via 6-char pairing code")
            return True

        if msg_type == "auth.token":
            try:
                token_msg = AuthTokenMessage.model_validate(raw_obj)
            except ValidationError:
                await self._reject_auth(ws, "AUTH_SCHEMA_INVALID")
                return False
            if not self._auth.validate_session_token(token_msg.token):
                await self._reject_auth(ws, "AUTH_TOKEN_INVALID")
                return False
            await ws.send(
                json.dumps(
                    {"type": "auth.ok", "protocol_version": PROTOCOL_VERSION},
                    separators=(",", ":"),
                )
            )
            self._diagnostics.record("WS_AUTH_TOKEN_OK")
            log_event("WS", "client re-authenticated via 256-bit session token")
            return True

        await self._reject_auth(ws, "AUTH_UNKNOWN_TYPE")
        return False

    async def _reject_auth(self, ws: ServerConnection, error_code: str) -> None:
        self._diagnostics.record(
            "WS_AUTH_FAILED",
            error_code=error_code,
            http_status=WS_CLOSE_AUTH_FAILED,
        )
        await ws.close(code=WS_CLOSE_AUTH_FAILED, reason=error_code)

    async def _dispatch_json_frame(self, raw_message: str, ws: ServerConnection) -> None:
        try:
            data = json.loads(raw_message)
            envelope = ClientEnvelope.model_validate(data)
        except (json.JSONDecodeError, ValidationError):
            self._diagnostics.record("WS_FRAME_INVALID", error_code="INVALID_ENVELOPE")
            await ws.send(
                json.dumps(
                    {"type": "error", "code": "INVALID_ENVELOPE"},
                    separators=(",", ":"),
                )
            )
            return

        if envelope.type == "ping":
            await ws.send(
                json.dumps(
                    {"type": "pong", "seq": envelope.seq},
                    separators=(",", ":"),
                )
            )
            return

        if envelope.type == "diagnostics.summary":
            await ws.send(
                json.dumps(
                    {
                        "type": "diagnostics.summary",
                        "seq": envelope.seq,
                        "payload": self._diagnostics.summary(),
                    },
                    separators=(",", ":"),
                )
            )
            return

        if self._on_json_message is not None:
            await self._on_json_message(envelope, ws)
