"""Loopback-only HTTP + Multi-Client WebSocket server for White-Box Web Inspector (:8766).

Built strictly on `websockets>=14` + Python stdlib (zero new dependencies):
- `WS /ws`: Read-only multi-client broadcast; sends `{"type": "inspector.snapshot", "payload": ...}`
  immediately upon connect, then streams live events from `SessionEventBus`.
- `GET /api/sessions`: Lists recorded `session-*.jsonl` files in `local-server/session_logs/`.
- `GET /api/sessions/{session_id}.jsonl`: Streams a recorded `.jsonl` session (path-traversal safe).
- `GET /api/snapshot`: Returns the current in-memory session snapshot as JSON.
- `POST /api/bookmarks`: Persists `{session_id?, turn_id, bookmarked, note}` via `SessionEventBus`.
- `GET /` & static assets: Serves `inspector-web/dist/` when built, else a clean dark-mode fallback
  HTML page linking to the Vite dev server (`http://127.0.0.1:5173`).
- Loopback-only CORS (`http://localhost:5173`, `http://127.0.0.1:5173`, `http://127.0.0.1:8766`)
  and `OPTIONS` preflight support.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import re
from collections.abc import Generator
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import (
    ConnectionClosed,
    HeaderLineTooLong,
    InvalidMessage,
    RequestLineTooLong,
    TooManyHeaders,
)
from websockets.http11 import Request, Response, parse_headers, parse_line
from websockets.protocol import CONNECTING, Protocol
from websockets.server import ServerProtocol

from app.core.config import DEFAULT_INSPECTOR_PORT, DEFAULT_WS_HOST, ServerConfig
from app.core.event_bus import SessionEventBus, is_valid_session_id
from app.core.runtime_log import log_event

MAX_HTTP_BODY_BYTES = 128 * 1024  # 128 KiB cap for POST /api/bookmarks
DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[3] / "inspector-web" / "dist"

_LOOPBACK_ORIGIN_RE = re.compile(r"^http://(?:127\.0\.0\.1|localhost)(?::\d{1,5})?$")

_MIME_OVERRIDES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".jsonl": "application/x-ndjson; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".map": "application/json; charset=utf-8",
}


class _InspectorServerConnection(ServerConnection):
    """`ServerConnection` subclass allowing small HTTP/1.1 POST bodies alongside WS upgrades.

    `websockets.http11.Request.parse` rejects requests with non-zero `Content-Length` because
    WebSocket handshakes have no body. Overriding the initial HTTP parse phase lets this server
    handle `POST /api/bookmarks` natively on the same `:8766` listener with zero extra deps.
    """

    def __init__(self, protocol: ServerProtocol, server: Server, **kwargs: Any) -> None:
        self._http_body: bytes = b""
        super().__init__(protocol, server, **kwargs)
        # Replace the initial HTTP request parser before any bytes arrive on the transport.
        protocol.parser = self._parse_http_with_body()
        next(protocol.parser)

    @property
    def http_body(self) -> bytes:
        return self._http_body

    def _parse_http_with_body(self) -> Generator[None, None, None]:
        proto = self.protocol
        if proto.state is CONNECTING:
            try:
                request = yield from self._parse_request_and_body(proto)
            except RequestLineTooLong as exc:
                proto.handshake_exc = exc
                response = proto.reject(
                    HTTPStatus.REQUEST_URI_TOO_LONG,
                    f"Request URI too long: {exc}\n",
                )
                proto.send_response(response)
                yield
                return
            except (HeaderLineTooLong, TooManyHeaders) as exc:
                proto.handshake_exc = exc
                response = proto.reject(
                    HTTPStatus.REQUEST_HEADER_FIELDS_TOO_LARGE,
                    f"Headers too large: {exc}\n",
                )
                proto.send_response(response)
                yield
                return
            except _PayloadTooLargeError as exc:
                proto.handshake_exc = exc
                response = proto.reject(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    "Request body too large\n",
                )
                proto.send_response(response)
                yield
                return
            except Exception as exc:
                proto.handshake_exc = InvalidMessage("did not receive a valid HTTP request")
                proto.handshake_exc.__cause__ = exc
                proto.send_eof()
                proto.parser = proto.discard()
                next(proto.parser)
                yield
                return

            proto.events.append(request)

        # Delegate all subsequent WebSocket frame parsing to websockets' standard Protocol.parse
        yield from Protocol.parse(proto)

    def _parse_request_and_body(self, proto: ServerProtocol) -> Generator[None, None, Request]:
        request_line = yield from parse_line(proto.reader.read_line, RequestLineTooLong)
        try:
            raw_method, raw_path, raw_protocol = request_line.split(b" ", 2)
        except ValueError as exc:
            raise ValueError("invalid HTTP request line") from exc
        if raw_protocol not in (b"HTTP/1.1", b"HTTP/1.0"):
            raise ValueError("unsupported HTTP protocol version")

        method = raw_method.decode("ascii")
        path = raw_path.decode("ascii")
        protocol_ver = raw_protocol.decode("ascii")
        headers = yield from parse_headers(proto.reader.read_line)

        if "Transfer-Encoding" in headers:
            raise NotImplementedError("transfer codings aren't supported")

        content_lengths = headers.get_all("Content-Length")
        if content_lengths:
            unique_lengths = {cl.strip() for cl in content_lengths}
            if len(unique_lengths) != 1:
                raise ValueError("conflicting Content-Length headers")
            cl_int = int(next(iter(unique_lengths)))
            if cl_int < 0:
                raise ValueError("negative Content-Length")
            if cl_int > MAX_HTTP_BODY_BYTES:
                raise _PayloadTooLargeError("body exceeds limit")
            if cl_int > 0:
                raw_body = yield from proto.reader.read_exact(cl_int)
                self._http_body = bytes(raw_body)

        return Request(path, headers, method, protocol_ver)


class _PayloadTooLargeError(Exception):
    pass


def _render_fallback_html(port: int) -> str:
    return f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Fluencieer White-Box Inspector</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      margin: 0; padding: 32px;
      background: #0d1117; color: #e6edf3;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.55;
    }}
    .card {{
      max-width: 720px; margin: 40px auto; padding: 24px 28px;
      background: #151b23; border: 1px solid #2a3441; border-radius: 10px;
    }}
    h1 {{ margin: 0 0 8px; font-size: 20px; font-weight: 600; }}
    p {{ margin: 8px 0; color: #9aa4b2; font-size: 14px; }}
    code {{
      background: #1c232d; color: #e6edf3; padding: 2px 6px;
      border: 1px solid #2a3441; border-radius: 4px; font-size: 13px;
    }}
    a.btn {{
      display: inline-block; margin-top: 14px; padding: 8px 16px;
      background: #3b82f6; color: #ffffff; text-decoration: none;
      border-radius: 6px; font-size: 14px; font-weight: 500;
    }}
    a.btn:hover {{ background: #2563eb; }}
    .meta {{ margin-top: 20px; padding-top: 16px; border-top: 1px solid #2a3441; font-size: 13px; }}
    .meta div {{ margin: 4px 0; color: #9aa4b2; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Fluencieer White-Box Inspector Server đang chạy</h1>
    <p>Backend Inspector đang lắng nghe trên <code>127.0.0.1:{port}</code>, nhưng chưa tìm thấy bản build tĩnh tại <code>inspector-web/dist/</code>.</p>
    <p>Trong chế độ phát triển, mở giao diện React qua Vite dev server:</p>
    <a class="btn" href="http://127.0.0.1:5173">Mở Inspector UI (http://127.0.0.1:5173)</a>
    <div class="meta">
      <div>WebSocket Live: <code>ws://127.0.0.1:{port}/ws</code></div>
      <div>Danh sách phiên Replay: <a href="/api/sessions" style="color:#3b82f6">/api/sessions</a></div>
      <div>Snapshot hiện tại: <a href="/api/snapshot" style="color:#3b82f6">/api/snapshot</a></div>
    </div>
  </div>
</body>
</html>
"""


class InspectorHttpWsServer:
    """Loopback HTTP + Multi-Client WebSocket server serving the White-Box Web Inspector."""

    def __init__(
        self,
        event_bus: SessionEventBus,
        config: ServerConfig | None = None,
        *,
        host: str | None = None,
        port: int | None = None,
        static_dir: Path | None = None,
    ) -> None:
        self._bus = event_bus
        self._host = host or (config.inspector_host if config is not None else DEFAULT_WS_HOST)
        if self._host != "127.0.0.1":
            raise ValueError("InspectorHttpWsServer must bind strictly to 127.0.0.1")
        self._port = (
            port
            if port is not None
            else (config.inspector_port if config is not None else DEFAULT_INSPECTOR_PORT)
        )
        self._static_dir = (static_dir or DEFAULT_STATIC_DIR).resolve()

        self._server: Server | None = None
        self._bound_port: int | None = None
        self._clients: set[ServerConnection] = set()

    @property
    def bound_port(self) -> int | None:
        return self._bound_port

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def base_url(self) -> str:
        p = self._bound_port if self._bound_port is not None else self._port
        return f"http://{self._host}:{p}"

    async def start(self) -> int:
        """Start listening on `127.0.0.1:<port>` and return the actual bound port."""
        self._server = await serve(
            self._handle_ws,
            host=self._host,
            port=self._port,
            process_request=self._process_request,
            create_connection=_InspectorServerConnection,
            max_size=4 * 1024 * 1024,
            ping_interval=20.0,
            ping_timeout=10.0,
            server_header=None,
        )
        sockets = self._server.sockets
        if sockets:
            self._bound_port = int(sockets[0].getsockname()[1])
        else:
            self._bound_port = self._port
        log_event("INSPECTOR/HTTP", "inspector server listening", url=self.base_url)
        return self._bound_port

    async def stop(self) -> None:
        """Close all connected Inspector WebSocket clients and stop the listener."""
        for ws in list(self._clients):
            try:
                await ws.close(code=1001, reason="Inspector server shutting down")
            except Exception:
                pass
        self._clients.clear()

        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        log_event("INSPECTOR/HTTP", "inspector server stopped")

    def _allowed_origin(self, request: Request) -> str | None:
        origins = request.headers.get_all("Origin")
        if not origins:
            return None
        origin = origins[0].strip()
        if _LOOPBACK_ORIGIN_RE.fullmatch(origin):
            return origin
        return None

    def _build_response(
        self,
        status: HTTPStatus,
        body: bytes,
        *,
        content_type: str,
        cors_origin: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> Response:
        headers = Headers()
        headers["Content-Type"] = content_type
        headers["Content-Length"] = str(len(body))
        headers["Connection"] = "close"
        headers["Cache-Control"] = "no-store"
        if cors_origin is not None:
            headers["Access-Control-Allow-Origin"] = cors_origin
            headers["Vary"] = "Origin"
            headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            headers["Access-Control-Allow-Headers"] = "Content-Type"
        if extra_headers:
            for k, v in extra_headers.items():
                headers[k] = v
        return Response(int(status), status.phrase, headers, body)

    def _json_response(
        self,
        status: HTTPStatus,
        data: Any,
        *,
        cors_origin: str | None = None,
    ) -> Response:
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return self._build_response(
            status,
            raw,
            content_type="application/json; charset=utf-8",
            cors_origin=cors_origin,
        )

    def _process_request(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        raw_path = request.path or "/"
        parsed = urlsplit(raw_path)
        path = parsed.path or "/"
        method = (request.method or "GET").upper()
        cors_origin = self._allowed_origin(request)
        has_origin_header = bool(request.headers.get_all("Origin"))

        # Reject cross-origin requests from non-loopback origins on API / WS routes
        if has_origin_header and cors_origin is None and (path == "/ws" or path.startswith("/api/")):
            return self._json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_origin"},
                cors_origin=None,
            )

        # CORS Preflight
        if method == "OPTIONS":
            return self._build_response(
                HTTPStatus.NO_CONTENT,
                b"",
                content_type="text/plain; charset=utf-8",
                cors_origin=cors_origin,
                extra_headers={"Access-Control-Max-Age": "600"},
            )

        # WebSocket Upgrade on /ws
        upgrade = request.headers.get("Upgrade", "").strip().lower()
        if path == "/ws":
            if upgrade == "websocket":
                return None  # Proceed with WebSocket handshake
            return self._json_response(
                HTTPStatus.UPGRADE_REQUIRED,
                {"error": "websocket_upgrade_required"},
                cors_origin=cors_origin,
            )

        # REST API Routes
        if path == "/api/sessions" and method == "GET":
            sessions = self._bus.list_sessions()
            return self._json_response(
                HTTPStatus.OK,
                {
                    "sessions": sessions,
                    "active_session_id": self._bus.session_id,
                },
                cors_origin=cors_origin,
            )

        if path == "/api/snapshot" and method == "GET":
            return self._json_response(
                HTTPStatus.OK,
                self._bus.get_snapshot(),
                cors_origin=cors_origin,
            )

        if path.startswith("/api/sessions/") and method == "GET":
            return self._handle_get_session_jsonl(path, cors_origin=cors_origin)

        if path == "/api/bookmarks" and method == "POST":
            body = connection.http_body if isinstance(connection, _InspectorServerConnection) else b""
            return self._handle_post_bookmark(body, cors_origin=cors_origin)

        if path.startswith("/api/"):
            return self._json_response(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found"},
                cors_origin=cors_origin,
            )

        # Static assets or fallback HTML
        if method in {"GET", "HEAD"}:
            return self._handle_static(path, head_only=(method == "HEAD"), cors_origin=cors_origin)

        return self._json_response(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"error": "method_not_allowed"},
            cors_origin=cors_origin,
        )

    def _handle_get_session_jsonl(
        self, path: str, *, cors_origin: str | None
    ) -> Response:
        tail = unquote(path[len("/api/sessions/") :])
        if not tail.endswith(".jsonl") or "/" in tail or "\\" in tail or ".." in tail:
            return self._json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_session_filename"},
                cors_origin=cors_origin,
            )
        session_id = tail[: -len(".jsonl")]
        if not is_valid_session_id(session_id):
            return self._json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_session_id"},
                cors_origin=cors_origin,
            )
        try:
            content = self._bus.read_session_jsonl(session_id)
        except ValueError:
            return self._json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_session_id"},
                cors_origin=cors_origin,
            )
        except FileNotFoundError:
            return self._json_response(
                HTTPStatus.NOT_FOUND,
                {"error": "session_not_found"},
                cors_origin=cors_origin,
            )
        return self._build_response(
            HTTPStatus.OK,
            content.encode("utf-8"),
            content_type="application/x-ndjson; charset=utf-8",
            cors_origin=cors_origin,
        )

    def _handle_post_bookmark(
        self, body: bytes, *, cors_origin: str | None
    ) -> Response:
        try:
            raw = json.loads(body.decode("utf-8"))
        except Exception:
            return self._json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_json"},
                cors_origin=cors_origin,
            )

        if not isinstance(raw, dict):
            return self._json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "expected_json_object"},
                cors_origin=cors_origin,
            )

        turn_id = raw.get("turn_id")
        if isinstance(turn_id, bool) or not isinstance(turn_id, int):
            return self._json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": "invalid_turn_id"},
                cors_origin=cors_origin,
            )

        bookmarked = bool(raw.get("bookmarked", True))
        note = str(raw.get("note", "") or "")
        session_id_raw = raw.get("session_id")
        session_id = str(session_id_raw).strip() if isinstance(session_id_raw, str) and session_id_raw.strip() else None

        try:
            event = self._bus.add_bookmark(
                turn_id=turn_id,
                bookmarked=bookmarked,
                note=note,
                session_id=session_id,
            )
        except ValueError as exc:
            return self._json_response(
                HTTPStatus.BAD_REQUEST,
                {"error": str(exc)},
                cors_origin=cors_origin,
            )
        except FileNotFoundError:
            return self._json_response(
                HTTPStatus.NOT_FOUND,
                {"error": "session_not_found"},
                cors_origin=cors_origin,
            )

        return self._json_response(
            HTTPStatus.OK,
            {"ok": True, "event": event},
            cors_origin=cors_origin,
        )

    def _handle_static(
        self, path: str, *, head_only: bool, cors_origin: str | None
    ) -> Response:
        dist_index = self._static_dir / "index.html"
        if not dist_index.is_file():
            if path in {"/", "/index.html"}:
                port = self._bound_port if self._bound_port is not None else self._port
                html = _render_fallback_html(port).encode("utf-8")
                return self._build_response(
                    HTTPStatus.OK,
                    b"" if head_only else html,
                    content_type="text/html; charset=utf-8",
                    cors_origin=cors_origin,
                )
            return self._json_response(
                HTTPStatus.NOT_FOUND,
                {"error": "not_found"},
                cors_origin=cors_origin,
            )

        rel = unquote(path).lstrip("/")
        if not rel:
            rel = "index.html"

        # Prevent path traversal outside static_dir
        try:
            candidate = (self._static_dir / rel).resolve()
            candidate.relative_to(self._static_dir)
        except ValueError:
            return self._json_response(
                HTTPStatus.FORBIDDEN,
                {"error": "forbidden_path"},
                cors_origin=cors_origin,
            )

        if not candidate.is_file():
            # SPA client-side route fallback when no file extension
            if "." not in Path(rel).name:
                candidate = dist_index
            else:
                return self._json_response(
                    HTTPStatus.NOT_FOUND,
                    {"error": "asset_not_found"},
                    cors_origin=cors_origin,
                )

        ext = candidate.suffix.lower()
        content_type = _MIME_OVERRIDES.get(ext)
        if content_type is None:
            guessed, _ = mimetypes.guess_type(candidate.name)
            content_type = guessed or "application/octet-stream"

        raw_bytes = b"" if head_only else candidate.read_bytes()
        return self._build_response(
            HTTPStatus.OK,
            raw_bytes,
            content_type=content_type,
            cors_origin=cors_origin,
        )

    async def _handle_ws(self, ws: ServerConnection) -> None:
        self._clients.add(ws)
        q = self._bus.subscribe(maxsize=256)
        try:
            snapshot = self._bus.get_snapshot()
            snap_seq = int(snapshot.get("seq", 0) or 0)
            snap_session_id = str(snapshot.get("session_id", ""))

            await ws.send(
                json.dumps(
                    {"type": "inspector.snapshot", "payload": snapshot},
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )

            async def _sender() -> None:
                while True:
                    event = await q.get()
                    # Deduplicate events already included in the initial snapshot
                    if (
                        event.get("type") != "audio.meter"
                        and event.get("session_id") == snap_session_id
                        and isinstance(event.get("seq"), int)
                        and event["seq"] <= snap_seq
                    ):
                        continue
                    await ws.send(
                        json.dumps(event, ensure_ascii=False, separators=(",", ":"))
                    )

            async def _receiver() -> None:
                async for raw in ws:
                    if isinstance(raw, str):
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(msg, dict) and msg.get("type") == "ping":
                            await ws.send(
                                json.dumps(
                                    {"type": "pong", "seq": msg.get("seq")},
                                    separators=(",", ":"),
                                )
                            )

            sender_task = asyncio.create_task(_sender())
            receiver_task = asyncio.create_task(_receiver())
            done, pending = await asyncio.wait(
                {sender_task, receiver_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, ConnectionClosed, Exception):
                    pass
            for task in done:
                try:
                    task.result()
                except (ConnectionClosed, asyncio.CancelledError):
                    pass
        except ConnectionClosed:
            pass
        finally:
            self._bus.unsubscribe(q)
            self._clients.discard(ws)
