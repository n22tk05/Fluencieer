"""Unit & WS integration tests for pluggable User STT backends (Deepgram Nova-3, Whisper, Gemini)
and Direction A single-source-of-truth live transcript contract."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import websockets
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from _runner import patch_env, run_file

from app.core.config import ServerConfig
from app.core.diagnostics import DiagnosticsBuffer
from app.stt.gemini_stt import (
    BATCH_BYTES,
    SILENCE_PAD_BYTES,
    GeminiLiveSttProxy,
    SttTranscriptEvent,
    _merge_latest_snapshot,
    build_gemini_live_setup,
)
from app.main import FluencieerLocalServer
from app.stt.user_stt import (
    DeepgramLiveSttProxy,
    WhisperUserSttProxy,
    build_deepgram_ws_url,
    create_user_stt,
)


class FakeGeminiWs:
    """In-memory mock WebSocket mimicking Gemini Live BidiGenerateContent protocol."""

    def __init__(self, *, close_before_setup: bool = False) -> None:
        self.sent: list[dict[str, Any]] = []
        self._incoming: asyncio.Queue[str | None] = asyncio.Queue()
        self.closed = False
        self.close_before_setup = close_before_setup

    async def send(self, raw: str) -> None:
        msg = json.loads(raw)
        self.sent.append(msg)
        if "setup" in msg:
            if self.close_before_setup:
                await self._incoming.put(None)
            else:
                await self._incoming.put(json.dumps({"setupComplete": {}}))

    async def close(self) -> None:
        self.closed = True
        await self._incoming.put(None)

    async def push_server_json(self, payload: dict[str, Any]) -> None:
        await self._incoming.put(json.dumps(payload))

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._incoming.get()
        if item is None:
            raise StopAsyncIteration
        return item


class FakeDeepgramWs:
    """In-memory mock WebSocket mimicking Deepgram Nova-3 streaming Results protocol."""

    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.closed = False
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, payload: Any) -> None:
        self.sent.append(payload)

    async def close(self) -> None:
        self.closed = True
        await self._queue.put(None)

    def push_result(self, transcript: str, *, is_final: bool) -> None:
        self._queue.put_nowait(
            json.dumps(
                {
                    "type": "Results",
                    "is_final": is_final,
                    "channel": {"alternatives": [{"transcript": transcript}]},
                }
            )
        )

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


async def test_deepgram_user_stt_url_streaming_and_factory() -> None:
    url = build_deepgram_ws_url(
        model="nova-3",
        vocabulary=["Fluencieer", "Google Meet", "Fluencieer", "MB", "GB", "UI", "ms", "PR", "PgBouncer"],
    )
    assert "model=nova-3" in url
    assert "punctuate=true" in url
    assert "smart_format=true" in url
    assert "keyterm=Fluencieer" in url
    assert "keyterm=Google+Meet" in url
    assert "keyterm=PgBouncer" in url
    assert url.count("keyterm=Fluencieer") == 1
    for noisy in ("MB", "GB", "UI", "ms", "PR"):
        assert f"keyterm={noisy}" not in url

    fake_ws = FakeDeepgramWs()
    events: list[SttTranscriptEvent] = []

    async def on_tr(ev: SttTranscriptEvent) -> None:
        events.append(ev)

    async def connector(_uri: str, _key: str) -> FakeDeepgramWs:
        return fake_ws

    diag = DiagnosticsBuffer()
    proxy = DeepgramLiveSttProxy(
        diag,
        on_transcript=on_tr,
        api_key_provider=lambda: "dg-fake-key",
        ws_connector=connector,
    )
    try:
        assert await proxy.start(["Fluencieer"]) is True
        fake_ws.push_result("First, Fluencieer", is_final=False)
        fake_ws.push_result("First, Fluencieer works locally.", is_final=True)
        fake_ws.push_result("Second, it supports Google Meet.", is_final=True)
        await asyncio.sleep(0.05)

        assert len(events) == 3
        assert events[0].is_first_interim is True
        assert events[0].text == "First, Fluencieer"
        assert events[1].is_final is True
        assert events[1].text == "First, Fluencieer works locally."
        assert events[2].text == "First, Fluencieer works locally. Second, it supports Google Meet."

        await proxy.flush_turn_end()
        assert any(isinstance(m, str) and '"Finalize"' in m for m in fake_ws.sent)
    finally:
        await proxy.stop()

    with patch_env("FLUENCIEER_USER_STT", "deepgram"):
        assert isinstance(create_user_stt(diag), DeepgramLiveSttProxy)
    with patch_env("FLUENCIEER_USER_STT", "whisper"):
        assert isinstance(create_user_stt(diag), WhisperUserSttProxy)
    with patch_env("FLUENCIEER_USER_STT", "gemini"):
        assert isinstance(create_user_stt(diag), GeminiLiveSttProxy)


async def test_gemini_dual_socket_rotation_and_vocab_swap() -> None:
    created: list[FakeGeminiWs] = []
    degraded_events: list[tuple[bool, str]] = []
    transcripts: list[SttTranscriptEvent] = []

    async def connector(_uri: str, _api_key: str) -> FakeGeminiWs:
        ws = FakeGeminiWs()
        created.append(ws)
        return ws

    async def on_transcript(ev: SttTranscriptEvent) -> None:
        transcripts.append(ev)

    async def on_degraded(degraded: bool, code: str) -> None:
        degraded_events.append((degraded, code))

    diag = DiagnosticsBuffer()
    proxy = GeminiLiveSttProxy(
        diag,
        on_transcript=on_transcript,
        on_degraded_change=on_degraded,
        api_key_provider=lambda: "fake-key",
        ws_connector=connector,
        rotation_interval_s=0.06,
        vocab_debounce_s=0.03,
        vocab_min_swap_interval_s=0.05,
    )
    try:
        assert await proxy.start(vocabulary=["PgBouncer", "UI-104"]) is True
        frame = b"\x01\x02" * (BATCH_BYTES // 2)
        await proxy.send_pcm_chunk(frame)
        for _ in range(30):
            if proxy.rotations_count >= 1 and len(created) >= 2:
                break
            await asyncio.sleep(0.02)
        await proxy.send_pcm_chunk(frame)

        assert len(created) >= 2
        assert proxy.rotations_count >= 1
        await asyncio.sleep(0.42)
        assert created[0].closed is True
        assert any(
            m.get("realtimeInput", {}).get("audioStreamEnd") is True for m in created[0].sent
        )
        assert any("mediaChunks" in m.get("realtimeInput", {}) for m in created[1].sent)
        assert all(not deg for deg, _ in degraded_events)

        await created[-1].push_server_json(
            {
                "serverContent": {
                    "modelTurn": {"parts": [{"text": "ignored assistant reply"}]},
                    "inputTranscription": {"text": "we deployed PgBouncer"},
                }
            }
        )
        await asyncio.sleep(0.02)
        assert len(transcripts) == 1
        assert transcripts[0].text == "we deployed PgBouncer"
        assert transcripts[0].is_final is True
    finally:
        await proxy.stop()


async def test_gemini_flush_pad_and_error_degraded_modes() -> None:
    created: list[FakeGeminiWs] = []
    degraded_events: list[tuple[bool, str]] = []

    async def on_degraded(degraded: bool, code: str) -> None:
        degraded_events.append((degraded, code))

    async def ok_connector(_uri: str, _key: str) -> FakeGeminiWs:
        ws = FakeGeminiWs(close_before_setup=len(created) >= 1)
        created.append(ws)
        return ws

    diag = DiagnosticsBuffer()
    proxy = GeminiLiveSttProxy(
        diag,
        api_key_provider=lambda: "fake-key",
        ws_connector=ok_connector,
        rotation_interval_s=60.0,
    )
    try:
        assert await proxy.start() is True
        # Standby closing before setupComplete keeps primary alive
        assert await proxy.rotate_now(reason="VOCAB_UPDATE") is False
        assert created[0].closed is False

        small_pcm = b"\x05\x00" * 100
        await proxy.send_pcm_chunk(small_pcm)
        await proxy.flush_turn_end()
        media_msgs = [m for m in created[0].sent if "mediaChunks" in m.get("realtimeInput", {})]
        assert len(media_msgs) == 1
        raw_decoded = base64.b64decode(media_msgs[0]["realtimeInput"]["mediaChunks"][0]["data"])
        assert len(raw_decoded) == len(small_pcm) + SILENCE_PAD_BYTES
        assert raw_decoded.endswith(b"\x00" * SILENCE_PAD_BYTES)
    finally:
        await proxy.stop()

    async def rate_limited_connector(_uri: str, _key: str) -> Any:
        raise InvalidStatus(Response(429, "Too Many Requests", headers=[]))

    p429 = GeminiLiveSttProxy(
        diag,
        on_degraded_change=on_degraded,
        api_key_provider=lambda: "fake-key",
        ws_connector=rate_limited_connector,
    )
    try:
        assert await p429.start() is False
        assert p429.is_degraded is True
        assert degraded_events[-1] == (True, "STT_RATE_LIMITED_429")
    finally:
        await p429.stop()


def test_gemini_snapshot_merge_and_setup_schema() -> None:
    assert (
        _merge_latest_snapshot("we fixed the", "fixed the checkout button")
        == "we fixed the checkout button"
    )
    assert (
        _merge_latest_snapshot(
            "Let me share a quick update, on our sprint progress",
            "Let me share a quick update on our sprint progress. We finished profiling",
        )
        == "Let me share a quick update on our sprint progress. We finished profiling"
    )
    setup = build_gemini_live_setup(vocabulary=["UI-104", "PgBouncer"])
    assert setup["setup"]["inputAudioTranscription"]["languageCodes"] == ["en"]
    assert setup["setup"]["inputAudioTranscription"]["mode"] == "VERBATIM"


async def test_ws_e2e_binary_pcm_streams_stt_delta_and_retries() -> None:
    """Under Direction A (Standalone Cue Cards), live STT emits `stt.delta` directly
    as the Single Source of Truth (no auto `voice.lock` or script stitching)."""
    created: list[FakeGeminiWs] = []

    async def connector(_uri: str, _key: str) -> FakeGeminiWs:
        ws = FakeGeminiWs()
        created.append(ws)
        return ws

    cfg = ServerConfig(ws_port=0, extension_id="fluencieertestid0000000000000000")
    app = FluencieerLocalServer(cfg)
    app.stt = GeminiLiveSttProxy(
        app.diagnostics,
        on_transcript=app._on_stt_transcript,
        on_degraded_change=app._on_stt_degraded,
        api_key_provider=lambda: "fake-key",
        ws_connector=connector,
        rotation_interval_s=60.0,
    )

    code = await app.start(enable_sidecar=False)
    url = f"ws://127.0.0.1:{app.ws_server.bound_port}"
    origin = cfg.allowed_origins[0]

    try:
        async with websockets.connect(url, origin=origin) as ws:
            await ws.send(json.dumps({"type": "auth.pair", "code": code}))
            assert json.loads(await ws.recv())["type"] == "auth.ok"

            await ws.send(b"\x01\x02" * (BATCH_BYTES // 2))
            for _ in range(40):
                if created:
                    break
                await asyncio.sleep(0.01)
            assert len(created) == 1

            await created[0].push_server_json(
                {
                    "serverContent": {
                        "interimInputTranscription": {
                            "text": "Now I will show you an example from our recent commits."
                        }
                    }
                }
            )
            frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
            assert frame["type"] == "stt.delta"
            assert frame["payload"]["text"] == "Now I will show you an example from our recent commits."
            assert frame["payload"]["echo_consumed"] is False

            await ws.send(json.dumps({"type": "stt.retry", "seq": 5, "payload": {}}))
            for _ in range(40):
                if len(created) >= 2:
                    break
                await asyncio.sleep(0.01)
            assert len(created) >= 2
    finally:
        await app.stop()


if __name__ == "__main__":
    run_file(globals())
