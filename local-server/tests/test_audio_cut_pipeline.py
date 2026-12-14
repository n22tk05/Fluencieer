"""Tests for audio-cut WAV loading (16kHz mono & 48kHz stereo -> 16kHz PCM16) and E2E context+cut pipeline."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import websockets

from _runner import SkipTest, run_file

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from demo_voice_cut import DEFAULT_AUDIO_DIR, FRAME_BYTES, load_and_cut_wav_pcm16

from app.branch_engine import BranchEngine
from app.config import ServerConfig
from app.gemini_stt import GeminiLiveSttProxy
from app.main import FluencieerLocalServer


def _sse_body(tokens: list[str]) -> bytes:
    lines = [f"data: {json.dumps({'content': t, 'stop': False})}\n\n" for t in tokens]
    lines.append(f"data: {json.dumps({'content': '', 'stop': True, 'stopped_limit': False})}\n\n")
    return "".join(lines).encode("utf-8")


def test_load_and_cut_wav_handles_16khz_mono_and_48khz_stereo_random_cut() -> None:
    if not DEFAULT_AUDIO_DIR.exists():
        raise SkipTest("Local sandbox-test/audio_samples/long not present")
    wav_16k = DEFAULT_AUDIO_DIR / "L01_5s.wav"
    wav_48k = DEFAULT_AUDIO_DIR / "L05_20s.wav"

    if wav_16k.exists():
        pcm1, cut1, total1, meta1 = load_and_cut_wav_pcm16(wav_16k, seed=42)
        assert 0.8 <= cut1 < total1
        assert meta1["orig_rate_hz"] == 16000
        expected_bytes = int(cut1 * 16000) * 2
        assert abs(len(pcm1) - expected_bytes) <= 640

    if wav_48k.exists():
        pcm2, cut2, total2, meta2 = load_and_cut_wav_pcm16(wav_48k, cut_sec=3.5)
        assert cut2 == 3.5
        assert total2 > 10.0
        assert meta2["orig_channels"] == 2
        assert meta2["orig_rate_hz"] == 48000
        # Resampled to 16 kHz mono Int16 -> ~3.5s * 16000 * 2 = 112,000 bytes
        assert abs(len(pcm2) - (3.5 * 16000 * 2)) <= 640


async def test_audio_cut_streams_with_context_and_generates_context_grounded_branches() -> None:
    if not DEFAULT_AUDIO_DIR.exists():
        raise SkipTest("Local sandbox-test/audio_samples/long not present")
    wav_files = sorted(DEFAULT_AUDIO_DIR.glob("*.wav"))
    assert wav_files
    pcm, cut_sec, _total, _meta = load_and_cut_wav_pcm16(wav_files[0], cut_sec=2.0)
    assert len(pcm) >= FRAME_BYTES * 50

    seen_prompts: list[str] = []

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body.get("prompt", ""))
        if body.get("n_predict") == 0:
            return httpx.Response(200, json={"content": ""})
        if body.get("n_probs", 0) > 0:
            return httpx.Response(
                200,
                json={
                    "content": " budget",
                    "completion_probabilities": [
                        {
                            "top_logprobs": [
                                {"token": " budget", "prob": 0.48},
                                {"token": " schedule", "prob": 0.31},
                            ]
                        }
                    ],
                },
            )
        if body["prompt"].endswith(" budget"):
            return httpx.Response(200, content=_sse_body([" targets", " for", " Q3."]))
        return httpx.Response(200, content=_sse_body([" before", " October", " 15."]))

    cfg = ServerConfig(ws_port=0, extension_id="fluencieertestid0000000000000000")
    app = FluencieerLocalServer(cfg)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8081", transport=httpx.MockTransport(llm_handler)
    ) as client:
        app.branch_engine = BranchEngine(lambda: client, app.gloss_trie, app.diagnostics, num_slots=3)
        # Keep STT offline/mocked for deterministic unit test
        app.stt = GeminiLiveSttProxy(app.diagnostics, api_key_provider=lambda: None)

        code = await app.start(enable_sidecar=False)
        url = f"ws://127.0.0.1:{app.ws_server.bound_port}"
        origin = cfg.allowed_origins[0]
        try:
            async with websockets.connect(url, origin=origin) as ws:
                await ws.send(json.dumps({"type": "auth.pair", "code": code}))
                assert json.loads(await ws.recv())["type"] == "auth.ok"

                # 1. Load meeting context & opponent turn
                await ws.send(
                    json.dumps(
                        {
                            "type": "context.set",
                            "seq": 1,
                            "payload": {
                                "notes": "Q3 budget review: target 15% savings before October 15 with Finance."
                            },
                        }
                    )
                )
                ctx_ack = json.loads(await ws.recv())
                assert ctx_ack["type"] == "context.ack"
                assert ctx_ack["payload"]["summary_tokens"] > 0

                await ws.send(
                    json.dumps(
                        {
                            "type": "turn.opponent",
                            "seq": 2,
                            "payload": {"text": "What are our main priorities before October 15?"},
                        }
                    )
                )

                # 2. Stream a slice of real cut PCM frames over WS binary channel
                for offset in range(0, min(len(pcm), FRAME_BYTES * 10), FRAME_BYTES):
                    await ws.send(pcm[offset : offset + FRAME_BYTES])

                # 3. Trigger branch generation at the cut point
                await ws.send(
                    json.dumps(
                        {
                            "type": "pause.trigger",
                            "seq": 3,
                            "payload": {
                                "request_id": "cut-e2e-1",
                                "spoken_prefix": "We should focus on the",
                            },
                        }
                    )
                )

                result = None
                for _ in range(15):
                    frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if frame.get("type") == "branch.result":
                        result = frame["payload"]
                        break

                assert result is not None
                assert len(result["branches"]) == 2
                # Verify full context (notes + opponent turn + spoken prefix) was injected into LLM prompt
                assert any(
                    "October 15" in p
                    and "What are our main priorities" in p
                    and "We should focus on the" in p
                    for p in seen_prompts
                )
        finally:
            await app.stop()


if __name__ == "__main__":
    run_file(globals())
