"""Unit tests for Phase 4: Dual-Socket Gemini Live STT rotation, Voice-Lock & Off-Script (FR-3, FR-10, FR-12)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from _runner import run_file

from app.alignment import TranscriptAligner, token_similarity
from app.diagnostics import DiagnosticsBuffer
from app.gemini_stt import (
    BATCH_BYTES,
    GeminiLiveSttProxy,
    SttTranscriptEvent,
    _merge_latest_snapshot,
    build_gemini_live_setup,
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


async def test_dual_socket_make_before_break_rotation_zero_lost_frames() -> None:
    created_sockets: list[FakeGeminiWs] = []
    degraded_events: list[tuple[bool, str]] = []
    transcripts: list[SttTranscriptEvent] = []

    async def connector(_uri: str, _api_key: str) -> FakeGeminiWs:
        ws = FakeGeminiWs()
        created_sockets.append(ws)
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
        rotation_interval_s=0.06,  # Simulates 8:45 rotation rapidly
    )

    try:
        ok = await proxy.start(vocabulary=["PgBouncer", "UI-104"])
        assert ok is True
        assert len(created_sockets) == 1

        # Stream audio continuously across the Make-Before-Break rotation boundary
        frame = b"\x01\x02" * (BATCH_BYTES // 2)
        await proxy.send_pcm_chunk(frame)
        await asyncio.sleep(0.09)  # Rotation triggers cleanly in background
        await proxy.send_pcm_chunk(frame)

        assert len(created_sockets) >= 2
        assert proxy.rotations_count >= 1
        # Wait briefly for background 350ms drain to close old socket
        await asyncio.sleep(0.42)
        assert created_sockets[0].closed is True
        # Old socket received audioStreamEnd before closing
        assert any(
            m.get("realtimeInput", {}).get("audioStreamEnd") is True
            for m in created_sockets[0].sent
        )
        # New socket received audio chunk after atomic swap
        assert any(
            "mediaChunks" in m.get("realtimeInput", {})
            for m in created_sockets[1].sent
        )
        # Zero degraded banners emitted during seamless rotation
        assert all(not deg for deg, _ in degraded_events)

        # Verify modelTurn is ignored while inputTranscription is emitted
        await created_sockets[-1].push_server_json(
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


async def test_degraded_mode_triggered_when_api_key_missing_or_network_fails() -> None:
    degraded_events: list[tuple[bool, str]] = []

    async def on_degraded(degraded: bool, code: str) -> None:
        degraded_events.append((degraded, code))

    async def failing_connector(_uri: str, _key: str) -> Any:
        raise OSError("Network unreachable")

    diag = DiagnosticsBuffer()
    proxy = GeminiLiveSttProxy(
        diag,
        on_degraded_change=on_degraded,
        api_key_provider=lambda: "fake-key",
        ws_connector=failing_connector,
    )
    ok = await proxy.start()
    try:
        assert ok is False
        assert proxy.is_degraded is True
        assert degraded_events[-1] == (True, "STT_CONNECT_FAILED")
    finally:
        await proxy.stop()


def test_manual_lock_consumes_late_stt_echo_without_duplicate_or_off_script() -> None:
    aligner = TranscriptAligner()
    aligner.set_offered_branches(
        [
            (1, "unresponsive checkout button on Safari"),
            (2, "sticky overlay blocking touch events"),
        ],
        spoken_prefix="For UI-104 I fixed the",
    )
    # User presses key `1` immediately
    aligner.lock_branch_manual(1, "unresponsive checkout button on Safari", "For UI-104 I fixed the")

    # +1.5s later, Gemini Live STT echoes the words the user just read aloud
    upd1 = aligner.process_stt_snapshot(
        "For UI-104 I fixed the unresponsive checkout", is_final=False
    )
    assert upd1.echo_consumed is True
    assert upd1.off_script is False
    assert upd1.display_script == "For UI-104 I fixed the unresponsive checkout button on Safari"
    assert aligner.consumed_index == 2

    upd2 = aligner.process_stt_snapshot(
        "For UI-104 I fixed the unresponsive checkout button on Safari", is_final=True
    )
    assert upd2.echo_consumed is True
    assert upd2.off_script is False
    assert upd2.display_script == "For UI-104 I fixed the unresponsive checkout button on Safari"


def test_async_voice_lock_accent_tolerant_and_margin_rule() -> None:
    aligner = TranscriptAligner()
    aligner.set_offered_branches(
        [
            (1, "postgresql connection pool exhaustion"),
            (2, "circuit breaker timeout configuration"),
        ],
        spoken_prefix="The root cause was",
    )

    # Slight accent shift ("sirkuit" / "circuit") still locks branch 2 cleanly with >= 15% margin
    assert token_similarity("postgre", "postgresql") < 0.78
    upd = aligner.process_stt_snapshot("The root cause was circuit breaker", is_final=False)
    assert upd.voice_locked_branch_id == 2
    assert upd.voice_locked_text == "circuit breaker timeout configuration"
    assert upd.off_script is False

    # Margin rule: two branches starting with the same word must NOT false-lock on 1 ambiguous word
    aligner2 = TranscriptAligner()
    aligner2.set_offered_branches(
        [
            (1, "adjusting the CSS rules"),
            (2, "adjusting the checkout layout"),
        ],
        spoken_prefix="I fixed it by",
    )
    ambiguous = aligner2.process_stt_snapshot("I fixed it by adjusting", is_final=False)
    assert ambiguous.voice_locked_branch_id is None
    assert ambiguous.off_script is False


def test_off_script_detection_and_snapshot_merge_helpers() -> None:
    aligner = TranscriptAligner()
    aligner.set_offered_branches(
        [
            (1, "unresponsive checkout button"),
            (2, "sticky overlay issue"),
        ],
        spoken_prefix="I fixed the",
    )
    # 1 mispronounced word alone must NOT trigger off_script (2-word guard)
    one_word = aligner.process_stt_snapshot("I fixed the database ", is_final=False)
    assert one_word.off_script is False

    # 2 consecutive mismatched words trigger off_script cleanly
    upd = aligner.process_stt_snapshot("I fixed the database migration ", is_final=False)
    assert upd.off_script is True
    assert upd.off_script_word == "migration"
    assert upd.voice_locked_branch_id is None

    # Reversible un-dim (FR-12): if next STT snapshot self-corrects onto a branch word, recover cleanly
    rec = aligner.process_stt_snapshot("I fixed the checkou", is_final=False)
    assert rec.off_script is False
    assert rec.on_script_recovered is True

    # Anchor-Word Voice-Lock: mispronounce word #0 ("and response") but hit "checkout" -> locks branch 1!
    aligner2 = TranscriptAligner()
    aligner2.set_offered_branches(
        [
            (1, "unresponsive checkout button"),
            (2, "sticky overlay issue"),
        ],
        spoken_prefix="I fixed the",
    )
    anchored = aligner2.process_stt_snapshot("I fixed the and response checkout", is_final=False)
    assert anchored.voice_locked_branch_id == 1
    assert anchored.voice_locked_text == "unresponsive checkout button"

    # Latest-snapshot deduplication (including revised punctuation/word fixes) & setup schema
    assert _merge_latest_snapshot("we fixed the", "fixed the checkout button") == "we fixed the checkout button"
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


async def test_rotation_rejects_standby_closing_before_setup_complete() -> None:
    sockets: list[FakeGeminiWs] = []

    async def connector(_uri: str, _key: str) -> FakeGeminiWs:
        # First socket healthy, standby closes immediately before setupComplete
        ws = FakeGeminiWs(close_before_setup=len(sockets) >= 1)
        sockets.append(ws)
        return ws

    diag = DiagnosticsBuffer()
    proxy = GeminiLiveSttProxy(
        diag,
        api_key_provider=lambda: "fake-key",
        ws_connector=connector,
        rotation_interval_s=60.0,
    )
    try:
        assert await proxy.start() is True
        primary_before = sockets[0]
        # Standby fails before setupComplete -> primary MUST stay alive and untouched
        assert await proxy.rotate_now(reason="VOCAB_UPDATE") is False
        assert primary_before.closed is False
        assert proxy.is_connected is True
    finally:
        await proxy.stop()


async def test_vocab_update_debounced_and_rate_limited_swap() -> None:
    created: list[FakeGeminiWs] = []

    async def connector(_uri: str, _key: str) -> FakeGeminiWs:
        ws = FakeGeminiWs()
        created.append(ws)
        return ws

    diag = DiagnosticsBuffer()
    proxy = GeminiLiveSttProxy(
        diag,
        api_key_provider=lambda: "fake-key",
        ws_connector=connector,
        rotation_interval_s=60.0,
        vocab_debounce_s=0.03,
        vocab_min_swap_interval_s=0.05,
    )
    try:
        assert await proxy.start(vocabulary=["UI-104"]) is True
        assert len(created) == 1

        # Rapid successive vocab edits coalesce into a single Make-Before-Break swap
        proxy.update_vocabulary(["UI-104", "PgBouncer"])
        proxy.update_vocabulary(["UI-104", "PgBouncer", "CircuitBreaker"])
        await asyncio.sleep(0.12)

        assert len(created) == 2
        standby_setup = created[1].sent[0]["setup"]["inputAudioTranscription"]
        assert standby_setup["custom_vocabulary"] == ["UI-104", "PgBouncer", "CircuitBreaker"]
    finally:
        await proxy.stop()


async def test_flush_turn_end_appends_300ms_silence_pad() -> None:
    import base64

    from app.gemini_stt import SILENCE_PAD_BYTES

    created: list[FakeGeminiWs] = []

    async def connector(_uri: str, _key: str) -> FakeGeminiWs:
        ws = FakeGeminiWs()
        created.append(ws)
        return ws

    diag = DiagnosticsBuffer()
    proxy = GeminiLiveSttProxy(
        diag,
        api_key_provider=lambda: "fake-key",
        ws_connector=connector,
        rotation_interval_s=60.0,
    )
    try:
        assert await proxy.start() is True
        small_pcm = b"\x05\x00" * 100  # 200 bytes (< BATCH_BYTES, stays buffered)
        await proxy.send_pcm_chunk(small_pcm)
        await proxy.flush_turn_end()

        media_msgs = [m for m in created[0].sent if "mediaChunks" in m.get("realtimeInput", {})]
        assert len(media_msgs) == 1
        raw_decoded = base64.b64decode(media_msgs[0]["realtimeInput"]["mediaChunks"][0]["data"])
        assert len(raw_decoded) == len(small_pcm) + SILENCE_PAD_BYTES
        assert raw_decoded.endswith(b"\x00" * SILENCE_PAD_BYTES)
    finally:
        await proxy.stop()


async def test_http_429_rate_limit_triggers_specific_degraded_code() -> None:
    from websockets.exceptions import InvalidStatus
    from websockets.http11 import Response

    degraded_events: list[tuple[bool, str]] = []

    async def on_degraded(degraded: bool, code: str) -> None:
        degraded_events.append((degraded, code))

    async def rate_limited_connector(_uri: str, _key: str) -> Any:
        raise InvalidStatus(Response(429, "Too Many Requests", headers=[]))

    diag = DiagnosticsBuffer()
    proxy = GeminiLiveSttProxy(
        diag,
        on_degraded_change=on_degraded,
        api_key_provider=lambda: "fake-key",
        ws_connector=rate_limited_connector,
    )
    try:
        assert await proxy.start() is False
        assert proxy.is_degraded is True
        assert degraded_events[-1] == (True, "STT_RATE_LIMITED_429")
    finally:
        await proxy.stop()


def test_short_starter_voice_lock_requires_two_words_or_exact_single() -> None:
    aligner = TranscriptAligner()
    aligner.set_offered_branches(
        [
            (1, "fix the checkout overlay"),
            (2, "fix the database index"),
        ],
        spoken_prefix="We will",
    )
    # 1 ambiguous short word ("fix", <= 3 chars) must NOT false-lock
    u1 = aligner.process_stt_snapshot("We will fix", is_final=False)
    assert u1.voice_locked_branch_id is None

    # Distinguishing 2-word/3-word phrase after short starter locks cleanly
    aligner2 = TranscriptAligner()
    aligner2.set_offered_branches(
        [
            (1, "run migration tonight"),
            (2, "set alert threshold"),
        ],
        spoken_prefix="We can",
    )
    u2 = aligner2.process_stt_snapshot("We can run migration", is_final=False)
    assert u2.voice_locked_branch_id == 1

    # Single-word short branch ("yes") locks on exact match when distinct
    aligner3 = TranscriptAligner()
    aligner3.set_offered_branches([(1, "yes"), (2, "maybe later")], spoken_prefix="So")
    u3 = aligner3.process_stt_snapshot("So yes", is_final=False)
    assert u3.voice_locked_branch_id == 1


def test_locked_branch_forgiving_mispronunciation_and_continuous_continuation() -> None:
    # (a) Slight mispronunciation while reading a locked branch keeps the lock intact (zero false off-script)
    aligner = TranscriptAligner()
    aligner.lock_branch_manual(1, "unresponsive checkout button", "I fixed the")
    mispronounced = aligner.process_stt_snapshot("I fixed the database ", is_final=False)
    assert mispronounced.off_script is False
    assert mispronounced.echo_consumed is True
    assert aligner.locked_branch_id == 1
    assert mispronounced.display_script == "I fixed the unresponsive checkout button"

    # (b) Completing locked branch + speaking extra words preserves full continuous script (no reset/duplicate)
    aligner2 = TranscriptAligner()
    aligner2.lock_branch_manual(1, "checkout button", "I fixed the")
    cont = aligner2.process_stt_snapshot(
        "I fixed the check out and deployed hotfix", is_final=True
    )
    assert cont.off_script is False
    assert cont.echo_consumed is False
    assert aligner2.locked_branch_id is None
    assert cont.display_script == "I fixed the checkout button and deployed hotfix"


def test_turn_epoch_advances_and_voice_lock_is_under_10ms() -> None:
    import time

    aligner = TranscriptAligner()
    assert aligner.turn_epoch == 0
    assert aligner.reset_turn() == 1
    assert aligner.reset_turn() == 2

    t0 = time.perf_counter()
    for _ in range(100):
        aligner.set_offered_branches(
            [
                (1, "postgresql connection pool exhaustion"),
                (2, "circuit breaker timeout configuration"),
                (3, "idempotency key validation error"),
            ],
            spoken_prefix="The root cause was",
        )
        res = aligner.process_stt_snapshot("The root cause was idempotency key", is_final=False)
        assert res.voice_locked_branch_id == 3
    per_call_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0
    assert per_call_ms < 10.0


async def test_ws_e2e_binary_pcm_voice_lock_and_stt_retry() -> None:
    import websockets

    from app.config import ServerConfig
    from app.main import FluencieerLocalServer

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

            # Send binary PCM16 frame -> launches STT in background (non-blocking)
            await ws.send(b"\x01\x02" * (BATCH_BYTES // 2))
            for _ in range(40):
                if created:
                    break
                await asyncio.sleep(0.01)
            assert len(created) == 1

            # Offer branches, then simulate Gemini STT matching branch 2 -> must emit voice.lock ONLY (no duplicate stt.delta)
            app.aligner.set_offered_branches(
                [(1, "postgresql pool exhaustion"), (2, "circuit breaker timeout")],
                spoken_prefix="Root cause was",
            )
            await created[0].push_server_json(
                {"serverContent": {"interimInputTranscription": {"text": "Root cause was circuit breaker"}}}
            )
            frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=1.0))
            assert frame["type"] == "voice.lock"
            assert frame["payload"]["branch_id"] == 2
            assert frame["payload"]["text"] == "circuit breaker timeout"
            assert frame["payload"]["prefix"] == "Root cause was"
            assert frame["payload"]["display_script"] == "Root cause was circuit breaker timeout"

            # Verify stt.retry opens a fresh socket cleanly
            await ws.send(json.dumps({"type": "stt.retry", "seq": 5, "payload": {}}))
            for _ in range(40):
                if len(created) >= 2:
                    break
                await asyncio.sleep(0.01)
            assert len(created) >= 2
    finally:
        await app.stop()


def test_voice_lock_immediately_replaces_misheard_suffix_and_preserves_across_chain() -> None:
    """User says 'thank you', sees branch 'for your help', says 'for you have' -> script immediately
    replaces 'for you have' with 'for your help' and preserves the correction across chained turns."""
    aligner = TranscriptAligner()
    aligner.set_offered_branches(
        [
            (1, "for your help"),
            (2, "so much today"),
        ],
        spoken_prefix="thank you",
    )

    # First partial word 'for' does not lock yet
    partial = aligner.process_stt_snapshot("thank you for", is_final=False)
    assert partial.voice_locked_branch_id is None
    assert partial.display_script == "thank you for"

    # Mispronounced 'for you have' satisfies voice-lock -> immediately replaces suffix with 'for your help'
    locked = aligner.process_stt_snapshot("thank you for you have", is_final=False)
    assert locked.voice_locked_branch_id == 1
    assert locked.voice_locked_text == "for your help"
    assert locked.committed_prefix == "thank you"
    assert locked.display_script == "thank you for your help"

    # Chained follow-up branches offered right after lock
    aligner.set_offered_branches(
        [
            (1, "with the release"),
            (2, "on this ticket"),
        ],
        spoken_prefix="thank you for your help",
        preserve_lock=True,
    )

    # User keeps speaking past 'for you have' into chained branch 'with the release' ->
    # previously corrected 'for your help' MUST stay intact and never revert to 'for you have'!
    chained = aligner.process_stt_snapshot(
        "thank you for you have with the release", is_final=False
    )
    assert chained.voice_locked_branch_id == 1
    assert chained.voice_locked_text == "with the release"
    assert chained.committed_prefix == "thank you for your help"
    assert chained.display_script == "thank you for your help with the release"


def test_voice_lock_does_not_false_lock_different_question_sharing_topic_keyword() -> None:
    """Asking a different question that mentions a meeting topic ('ARP poisoning') must NOT
    false-lock onto a branch starting with 'one is about the ARP Poisoning...'."""
    aligner = TranscriptAligner()
    aligner.set_offered_branches(
        [
            (1, "one is about the ARP Poisoning and the MITM Architecture"),
            (2, "step is to review the firewall rules"),
        ],
        spoken_prefix="Okay, the first",
    )
    upd = aligner.process_stt_snapshot(
        "Okay, the first Do you about the ARP poisoning?", is_final=False
    )
    assert upd.voice_locked_branch_id is None
    assert "one is about" not in upd.display_script


async def test_ending_voice_lock_reopens_turn_when_user_continues_speaking() -> None:
    """Locking a [KẾT CÂU] branch suppresses chaining during silence, but speaking new words
    past the locked sentence must immediately reopen `_turn_completed_by_lock` on the server
    and emit `turn_reopened=True` in `stt.delta` (even if STT puts '.' on the new sentence)."""
    from app.main import FluencieerLocalApp

    sent: list[dict[str, object]] = []

    class FakeWs:
        async def send_json(self, msg: dict[str, object]) -> None:
            sent.append(msg)

    app = FluencieerLocalApp.__new__(FluencieerLocalApp)
    app.aligner = TranscriptAligner()
    app.ws_server = FakeWs()
    app._turn_completed_by_lock = False
    app._ending_lock_display_script = ""
    app._offered_ending_ids = {1}
    app._user_stt_last_ts = 0.0
    app._pause_task = None

    class DummyContext:
        def set_active_user_utterance(self, _text: str) -> None:
            pass

        def latest_opponent_turn(self) -> str:
            return ""

    class DummyRecorder:
        def record_lock(self, **_kwargs: object) -> None:
            pass

    app.context = DummyContext()
    app.recorder = DummyRecorder()
    app._schedule_prefill_if_sidecar_ready = lambda _text: None

    async def _noop_cancel() -> float:
        return 0.0

    app._cancel_pause_task = _noop_cancel

    prefix = "you can use it on your own computer without"
    app.aligner.set_offered_branches(
        [(1, "any special software or internet connection.")],
        spoken_prefix=prefix,
    )

    # 1. Voice-lock ending branch -> server marks _turn_completed_by_lock=True
    await app._on_stt_transcript(
        SttTranscriptEvent(
            text=f"{prefix} any special software",
            is_final=False,
            is_first_interim=False,
        )
    )
    assert app._turn_completed_by_lock is True
    assert sent[-1]["type"] == "voice.lock"
    assert sent[-1]["payload"]["turn_complete"] is True

    # 2. Finishing the locked ending branch (echo_consumed=True) -> stays turn_complete=True
    await app._on_stt_transcript(
        SttTranscriptEvent(
            text=f"{prefix} any special software or internet connection.",
            is_final=True,
            is_first_interim=False,
        )
    )
    assert app._turn_completed_by_lock is True
    assert sent[-1]["type"] == "stt.delta"
    assert sent[-1]["payload"]["echo_consumed"] is True
    assert sent[-1]["payload"]["turn_reopened"] is False

    # 3. User continues speaking a new sentence (even with '.' at the end!) -> immediately reopens!
    await app._on_stt_transcript(
        SttTranscriptEvent(
            text=(
                f"{prefix} any special software or internet connection. "
                "Sure, because it runs locally on your computer."
            ),
            is_final=False,
            is_first_interim=False,
        )
    )
    assert app._turn_completed_by_lock is False
    assert sent[-1]["type"] == "stt.delta"
    assert sent[-1]["payload"]["echo_consumed"] is False
    assert sent[-1]["payload"]["turn_reopened"] is True


async def test_deepgram_user_stt_url_streaming_and_factory() -> None:
    """Verify Deepgram Nova-3 URL keyterms, cumulative interim/final stitching, and factory routing."""
    from _runner import patch_env
    from app.user_stt import (
        DeepgramLiveSttProxy,
        WhisperUserSttProxy,
        build_deepgram_ws_url,
        create_user_stt,
    )

    url = build_deepgram_ws_url(model="nova-3", vocabulary=["Fluencieer", "Google Meet", "Fluencieer"])
    assert "model=nova-3" in url
    assert "punctuate=true" in url
    assert "smart_format=true" in url
    assert "keyterm=Fluencieer" in url
    assert "keyterm=Google+Meet" in url
    assert url.count("keyterm=Fluencieer") == 1

    class FakeDeepgramWs:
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

    with patch_env(FLUENCIEER_USER_STT="deepgram"):
        assert isinstance(create_user_stt(diag), DeepgramLiveSttProxy)
    with patch_env(FLUENCIEER_USER_STT="whisper"):
        assert isinstance(create_user_stt(diag), WhisperUserSttProxy)
    with patch_env(FLUENCIEER_USER_STT="gemini"):
        assert isinstance(create_user_stt(diag), GeminiLiveSttProxy)


if __name__ == "__main__":
    run_file(globals())
