"""Unit & WS integration tests for Local CPU Opponent STT (`faster-whisper`, 0x02 binary channel)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import websockets

from _runner import run_file

from app.config import ServerConfig
from app.diagnostics import DiagnosticsBuffer
from app.main import FluencieerLocalServer
from app.opponent_stt import (
    FRAME_SAMPLES,
    OPPONENT_PCM_CHANNEL_BYTE,
    LocalOpponentStt,
    OpponentTranscriptEvent,
    _clean_whisper_text,
)


class FakeWhisperModel:
    def __init__(self, reply: str = "Can you explain ARP poisoning mechanics?") -> None:
        self.reply = reply
        self.prompts_seen: list[str | None] = []

    def transcribe(self, audio_f32, **kwargs):
        assert isinstance(audio_f32, np.ndarray)
        assert audio_f32.dtype == np.float32
        self.prompts_seen.append(kwargs.get("initial_prompt"))
        return [SimpleNamespace(text=self.reply)], SimpleNamespace(language="en")


def _speech_frame(amplitude: int = 4000) -> bytes:
    t = np.arange(FRAME_SAMPLES, dtype=np.float32)
    wave = (amplitude * np.sin(2.0 * np.pi * 440.0 * t / 16000.0)).astype(np.int16)
    return wave.tobytes()


def _silence_frame() -> bytes:
    return b"\x00\x00" * FRAME_SAMPLES


async def test_local_opponent_stt_vad_decodes_with_vocab_prompt_and_wipes_cleanly() -> None:
    events: list[OpponentTranscriptEvent] = []
    fake_model = FakeWhisperModel("Can you explain ARP poisoning mechanics?")

    async def on_tx(ev: OpponentTranscriptEvent) -> None:
        events.append(ev)

    stt = LocalOpponentStt(
        DiagnosticsBuffer(),
        on_transcript=on_tx,
        model_loader=lambda: fake_model,
    )
    try:
        assert await stt.load_model() is True
        stt.update_vocabulary(["ARP poisoning", "PgBouncer", "UI-104"])

        # Push 400ms of speech + 600ms of silence -> triggers final CPU Whisper decode
        for _ in range(20):
            await stt.push_pcm(_speech_frame())
        for _ in range(30):
            await stt.push_pcm(_silence_frame())

        for _ in range(40):
            if events:
                break
            await asyncio.sleep(0.01)

        assert len(events) == 1
        assert events[0].is_final is True
        assert events[0].text == "Can you explain ARP poisoning mechanics?"
        assert fake_model.prompts_seen and "ARP poisoning" in (fake_model.prompts_seen[0] or "")

        # Hallucination & CJK filter checks
        assert _clean_whisper_text("Thank you.") == ""
        assert _clean_whisper_text("你好 world") == ""
        assert _clean_whisper_text("Can you check PgBouncer?") == "Can you check PgBouncer?"

        stt.wipe()
        assert len(stt._utterance_buf) == 0
        assert stt._vocabulary == []
    finally:
        await stt.stop()


async def test_ws_channel_0x02_routes_to_opponent_stt_and_updates_context() -> None:
    cfg = ServerConfig(ws_port=0, extension_id="fluencieertestid0000000000000000")
    app = FluencieerLocalServer(cfg)
    fake_model = FakeWhisperModel("How does Cisco Defense stop ARP spoofing?")
    app.opponent_stt = LocalOpponentStt(
        app.diagnostics,
        on_transcript=app._on_opponent_transcript,
        model_loader=lambda: fake_model,
    )
    await app.opponent_stt.load_model()

    code = await app.start(enable_sidecar=False)
    url = f"ws://127.0.0.1:{app.ws_server.bound_port}"
    origin = cfg.allowed_origins[0]

    try:
        async with websockets.connect(url, origin=origin) as ws:
            await ws.send(json.dumps({"type": "auth.pair", "code": code}))
            assert json.loads(await ws.recv())["type"] == "auth.ok"

            # Stream 0x02-prefixed opponent tab PCM frames (speech + silence pause)
            speech_pkt = bytes([OPPONENT_PCM_CHANNEL_BYTE]) + _speech_frame()
            silence_pkt = bytes([OPPONENT_PCM_CHANNEL_BYTE]) + _silence_frame()
            for _ in range(18):
                await ws.send(speech_pkt)
            for _ in range(30):
                await ws.send(silence_pkt)

            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
            assert msg["type"] == "opponent.caption"
            assert msg["payload"]["is_final"] is True
            assert msg["payload"]["text"] == "How does Cisco Defense stop ARP spoofing?"
            # Verify it was automatically committed to Sliding Window context
            assert app.context.latest_opponent_turn() == "How does Cisco Defense stop ARP spoofing?"
    finally:
        await app.stop()


def test_wasapi_downsample_48k_stereo_to_16k_mono() -> None:
    """Verify 48 kHz stereo Int16 loopback audio resamples cleanly to 16 kHz mono Int16."""
    import numpy as np
    from app.wasapi_loopback import downsample_to_pcm16_16k

    # 100ms of 48 kHz stereo (4800 frames x 2 ch = 9600 Int16 samples)
    t = np.arange(4800, dtype=np.float32) / 48000.0
    mono_wave = (np.sin(2.0 * np.pi * 440.0 * t) * 16000.0).astype(np.int16)
    stereo = np.stack([mono_wave, mono_wave], axis=1).reshape(-1)
    out = downsample_to_pcm16_16k(stereo.tobytes(), src_rate=48000, channels=2)
    # 100ms @ 16 kHz mono = 1600 samples = 3200 bytes
    assert len(out) == 3200
    out_samples = np.frombuffer(out, dtype=np.int16)
    assert int(np.max(np.abs(out_samples))) > 14000


def test_clean_whisper_text_drops_repetition_loops() -> None:
    """Verify Whisper greedy repetition-loop hallucinations are dropped cleanly."""
    from app.opponent_stt import _clean_whisper_text

    assert _clean_whisper_text("Okay. " * 20) == ""
    assert _clean_whisper_text("I'm done. " * 15) == ""
    assert (
        _clean_whisper_text(
            "I'm all I know. Thank you. I'm all I know. Thank you. I'm all I know. Thank you."
        )
        == ""
    )
    assert (
        _clean_whisper_text("Now we will watch the video and check the latency.")
        == "Now we will watch the video and check the latency."
    )


if __name__ == "__main__":
    run_file(globals())
