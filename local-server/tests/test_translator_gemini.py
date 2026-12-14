"""Unit tests for Context-Aware Gemini Flash Opponent Translation (`translator_gemini.py`)."""

from __future__ import annotations

import asyncio
import json

import httpx

from _runner import run_file

from app.diagnostics import DiagnosticsBuffer
from app.translator_gemini import GeminiFlashTranslator, TranslationResult


async def test_gemini_translator_preserves_vocab_and_caches() -> None:
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Bạn có thể giới thiệu nhanh kiến trúc Hybrid Local-Cloud của Fluencieer không?"}
                            ]
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    diag = DiagnosticsBuffer()
    tr = GeminiFlashTranslator(
        diag,
        http_client=client,
        api_key_provider=lambda: "test-key",
    )
    try:
        tr.update_context(
            "Fluencieer is a Hybrid Local-Cloud real-time branching teleprompter for Google Meet.",
            ["Fluencieer", "Hybrid Local-Cloud"],
        )
        res1 = await tr.translate_once("Can you briefly introduce Fluencieer's Hybrid Local-Cloud architecture?")
        assert res1 is not None
        assert res1.cached is False
        assert "Fluencieer" in res1.text_vi
        assert len(calls) == 1
        sys_text = calls[0]["systemInstruction"]["parts"][0]["text"]
        assert "Fluencieer" in sys_text and "Hybrid Local-Cloud" in sys_text
        assert "branching teleprompter" in sys_text

        # Second identical call hits LRU cache -> 0 extra HTTP requests
        res2 = await tr.translate_once("Can you briefly introduce Fluencieer's Hybrid Local-Cloud architecture?")
        assert res2 is not None and res2.cached is True
        assert len(calls) == 1
    finally:
        await tr.close()
        await client.aclose()


async def test_gemini_translator_toggle_off_and_429_backoff() -> None:
    call_count = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    diag = DiagnosticsBuffer()
    emitted: list[TranslationResult] = []

    async def _on_tr(res: TranslationResult) -> None:
        emitted.append(res)

    tr = GeminiFlashTranslator(
        diag,
        on_translation=_on_tr,
        http_client=client,
        api_key_provider=lambda: "test-key",
    )
    try:
        # Toggle OFF -> 0 HTTP calls
        tr.set_enabled(False)
        res_off = await tr.translate_once("How fast is the local model?")
        assert res_off is None
        assert call_count == 0

        # Toggle ON -> 429 triggers 30s backoff cleanly without raising
        tr.set_enabled(True)
        res_429 = await tr.translate_once("How fast is the local model?")
        assert res_429 is None
        assert call_count == 1

        # Subsequent scheduled call during backoff window makes 0 HTTP calls
        tr.schedule_translate("What is the VRAM footprint on RTX 3050?")
        await asyncio.sleep(0.02)
        assert call_count == 1
        assert emitted == []
    finally:
        await tr.close()
        await client.aclose()


if __name__ == "__main__":
    run_file(globals())
