"""Real-environment tests for Step 2B RunningDigestBuilder & ContextManager two-tier memory.

Covers:
- Background Gemini REST compression (`RunningDigestBuilder`), HTTP 429 30s backoff + recovery,
  network/timeout/500/empty-candidates/no-key fallback, and single-flight concurrency lock.
- 12+ turn bilingual/technical meeting history triggering batch compression (`RECENT_VERBATIM_TURNS=8`,
  `DIGEST_BATCH_TURNS=4`).
- Atomic `TURN_END` and idle opponent-turn swap protecting llama.cpp KV-cache prefix stability.
- Multiline `\\n` digest preservation, `build_fallback_digest()` `Repeated:` stripping,
  `evict_if_needed()` vs `_compressed_turn_count` index alignment, and FR-15 `_session_epoch` guard.
- Un-truncated `DEFAULT_SYSTEM_PROMPT` inside `Pinned Prefix` (`<= 512 tok`).
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date

import httpx
from _runner import run_file

from app.memory.context_manager import (
    DIGEST_BATCH_TURNS,
    MAX_DIGEST_TOKENS,
    RECENT_VERBATIM_TURNS,
    ContextManager,
    estimate_tokens,
)
from app.memory.running_digest import (
    MAX_DIGEST_CHARS,
    RunningDigestBuilder,
    build_fallback_digest,
)

# Realistic 14-turn technical/bilingual standup with repeated topics (`latency`, `pgbouncer`, `vram`)
MEETING_TURNS: list[tuple[str, str]] = [
    ("opponent", "Morning! Can you give us an update on the Google Meet audio latency issue?"),
    ("user", "Sure, um, we switched user STT to Deepgram Nova-3 and cut P50 latency to 180ms."),
    ("opponent", "Nice. What about the PgBouncer connection spike we saw during INC-4092?"),
    ("user", "We tuned PgBouncer pool size to 60 — bên staging chạy ổn định với circuit breaker rồi."),
    ("opponent", "Did GPU VRAM stay below 1.8 GB on the RTX 3050 laptop during the soak test?"),
    ("user", "Yes, Qwen2.5-3B Q4_K_M stayed around 2.1 GB VRAM with zero CPU contention."),
    ("opponent", "How about the Make-Before-Break WSS rotation every 8:45? Any dropped captions?"),
    ("user", "Zero dropped captions across 60 minutes, and rotation latency was under 250ms."),
    ("opponent", "Wait, did the Safari checkout overlay ticket UI-104 make it into this release?"),
    ("user", "Yes, UI-104 is merged and QA verified Safari checkout latency on iOS 18."),
    ("opponent", "Can we also verify PgBouncer latency under 200 concurrent users before Friday?"),
    ("user", "I will run the PgBouncer load benchmark tomorrow morning and post the VRAM report."),
    ("opponent", "Great, and please confirm zero-retention RAM wipe runs under 50ms on session end."),
    ("user", "Confirmed, FR-15 zero-fill wipe completes in under 1ms for all transcript buffers."),
]


async def test_running_digest_gemini_happy_path_and_output_cap() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, object]]] = []
    oversized_reply = "\n".join(
        f"- Bullet {i}: Deepgram Nova-3 latency and PgBouncer INC-4092 verified on RTX 3050."
        for i in range(40)
    )
    replies = [
        "- Partner asked about audio latency and PgBouncer INC-4092 [latency x2].\n"
        "- Me reported Deepgram Nova-3 cut P50 latency to 180ms and PgBouncer pool tuned to 60.",
        oversized_reply,
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body))
        text = replies[len(captured) - 1]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": text}]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        builder = RunningDigestBuilder(
            http_client=client,
            api_key_provider=lambda: "digest-test-key",
            model="gemini-3.5-flash-lite",
        )
        assert await builder.compress("", [], compressed_until_idx=0) is None
        assert len(captured) == 0

        res1 = await builder.compress("", MEETING_TURNS[:4], compressed_until_idx=4)
        assert res1 is not None
        assert res1.source == "gemini"
        assert res1.compressed_until_idx == 4
        assert res1.latency_ms >= 0.0
        assert "[latency x2]" in res1.text

        url, headers, body = captured[0]
        assert "gemini-3.5-flash-lite:generateContent" in url
        assert headers.get("x-goog-api-key") == "digest-test-key"
        user_text = body["contents"][0]["parts"][0]["text"]  # type: ignore[index]
        assert "Partner: Morning!" in user_text
        assert "Me: Sure, um, we switched user STT" in user_text
        assert "(none yet)" in user_text

        res2 = await builder.compress(res1.text, MEETING_TURNS[4:8], compressed_until_idx=8)
        assert res2 is not None
        assert res2.source == "gemini"
        assert len(res2.text) <= MAX_DIGEST_CHARS
        assert len(captured) == 2


async def test_running_digest_429_backoff_skips_network_then_recovers() -> None:
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": "RESOURCE_EXHAUSTED"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "- Recovered Gemini digest after backoff."}]}}
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        builder = RunningDigestBuilder(
            http_client=client,
            api_key_provider=lambda: "digest-key",
        )
        r1 = await builder.compress("", MEETING_TURNS[:4], compressed_until_idx=4)
        assert r1 is not None
        assert r1.source == "local_fallback"
        assert "Partner:" in r1.text and "Me:" in r1.text
        assert calls["n"] == 1
        assert builder._rate_limited_until > time.monotonic() + 20.0

        r2 = await builder.compress(r1.text, MEETING_TURNS[4:8], compressed_until_idx=8)
        assert r2 is not None
        assert r2.source == "local_fallback"
        assert calls["n"] == 1

        builder._rate_limited_until = time.monotonic() - 1.0
        r3 = await builder.compress(r2.text, MEETING_TURNS[8:12], compressed_until_idx=12)
        assert r3 is not None
        assert r3.source == "gemini"
        assert "Recovered Gemini digest" in r3.text
        assert calls["n"] == 2


async def test_running_digest_timeout_500_empty_and_missing_key_fallback() -> None:
    def _timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    def _err500(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "internal"})

    def _empty(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": []})

    for transport_fn in (_timeout, _err500, _empty):
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport_fn)) as client:
            b = RunningDigestBuilder(http_client=client, api_key_provider=lambda: "k")
            res = await b.compress("", MEETING_TURNS[:4], compressed_until_idx=4)
            assert res is not None
            assert res.source == "local_fallback"
            assert "Partner:" in res.text
            assert "Me:" in res.text
            assert res.compressed_until_idx == 4

    b_no_key = RunningDigestBuilder(api_key_provider=lambda: None)
    try:
        res_no_key = await b_no_key.compress("", MEETING_TURNS[:4], compressed_until_idx=4)
        assert res_no_key is not None
        assert res_no_key.source == "local_fallback"
    finally:
        await b_no_key.aclose()


async def test_running_digest_single_flight_lock_drops_concurrent_call() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    http_calls = {"n": 0}

    class _SlowAsyncTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            http_calls["n"] += 1
            started.set()
            await release.wait()
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "- Single-flight digest ok."}]}}]},
            )

    async with httpx.AsyncClient(transport=_SlowAsyncTransport()) as client:
        builder = RunningDigestBuilder(http_client=client, api_key_provider=lambda: "k")
        task1 = asyncio.create_task(builder.compress("", MEETING_TURNS[:4], compressed_until_idx=4))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert builder.is_running is True

        concurrent_res = await builder.compress("", MEETING_TURNS[4:8], compressed_until_idx=8)
        assert concurrent_res is None
        assert http_calls["n"] == 1

        release.set()
        res1 = await asyncio.wait_for(task1, timeout=1.0)
        assert res1 is not None
        assert res1.source == "gemini"
        assert builder.is_running is False

        res2 = await builder.compress(res1.text, MEETING_TURNS[4:8], compressed_until_idx=8)
        assert res2 is not None
        assert http_calls["n"] == 2


def test_fallback_digest_strips_prior_repeated_lines_and_caps_budget() -> None:
    long_turns = [
        ("opponent", "Can we check latency and PgBouncer latency on staging?"),
        ("user", "Yes, PgBouncer latency dropped after we tuned VRAM and latency budgets."),
        ("opponent", "What about VRAM usage during the 60-minute soak test?"),
        ("user", "VRAM stayed under 2.1 GB on RTX 3050."),
        ("opponent", "Did Safari checkout UI-104 pass QA?"),
        ("user", "UI-104 passed QA with zero regressions."),
        ("opponent", "Any regressions in Deepgram Nova-3?"),
        (
            "user",
            "Deepgram Nova-3 held steady with keyterm boosting across all speakers: "
            + ("detailed-soak-note " * 12),
        ),
    ]
    prev_with_repeated = "- Earlier anchor: kickoff agreed on M2 scope.\n- Repeated: old_topic x2"
    digest = build_fallback_digest(prev_with_repeated, long_turns)
    assert "Earlier anchor: kickoff agreed on M2 scope." in digest
    assert "old_topic x2" not in digest
    assert "Partner:" in digest
    assert "Me:" in digest
    assert "..." in digest
    assert digest.count("Repeated:") == 1
    assert "latency x" in digest
    assert len(digest) <= MAX_DIGEST_CHARS


async def test_two_tier_memory_12plus_turns_atomic_swap_multiline_and_kv_stability() -> None:
    ctx = ContextManager(today_provider=lambda: date(2026, 12, 20))
    ctx.set_summary("Weekly Fluencieer sync covering Deepgram STT, PgBouncer, and RTX 3050 VRAM.")
    ctx.set_vocab(["Fluencieer", "Deepgram", "PgBouncer", "INC-4092", "UI-104", "WASAPI"])

    # Verify DEFAULT_SYSTEM_PROMPT is NOT truncated inside Pinned Prefix
    pinned = ctx.build_pinned_prefix()
    assert "repeat what Me just said." in pinned
    assert estimate_tokens(pinned) <= 512

    for role, text in MEETING_TURNS[:11]:
        if role == "opponent":
            ctx.add_opponent_turn(text)
        else:
            ctx.commit_user_turn(text)
    assert ctx.full_transcript_count == 11
    assert ctx.get_digest_batch() is None
    assert ctx.active_digest == ""

    role12, text12 = MEETING_TURNS[11]
    assert role12 == "user"
    ctx.commit_user_turn(text12)
    assert ctx.full_transcript_count == 12
    assert len(ctx._turns) == RECENT_VERBATIM_TURNS + DIGEST_BATCH_TURNS

    batch_info = ctx.get_digest_batch()
    assert batch_info is not None
    prev_digest, batch_turns, end_idx = batch_info
    assert prev_digest == ""
    assert len(batch_turns) == DIGEST_BATCH_TURNS
    assert end_idx == 4
    assert "um," not in batch_turns[1][1].lower()

    active_prefix = "So, um, regarding the PgBouncer load test tomorrow"
    ctx.set_active_user_utterance(active_prefix)
    prompt_before_stage = ctx.build_completion_prompt(active_prefix)
    slots_before_stage = ctx.build_intent_branch_prompts(active_prefix, num_slots=3)

    def _gemini_handler(_req: httpx.Request) -> httpx.Response:
        digest_text = (
            "- Partner asked about Google Meet audio latency and PgBouncer INC-4092 [latency x2].\n"
            "- Me confirmed Deepgram Nova-3 cut P50 latency to 180ms and PgBouncer pool tuned to 60."
        )
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": digest_text}]}}]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_gemini_handler)) as client:
        builder = RunningDigestBuilder(http_client=client, api_key_provider=lambda: "k")
        digest_res = await builder.compress(prev_digest, batch_turns, compressed_until_idx=end_idx)
        assert digest_res is not None
        assert (
            ctx.stage_pending_digest(
                digest_res.text,
                digest_res.compressed_until_idx,
                expected_epoch=ctx.session_epoch,
            )
            is True
        )

    # CRITICAL KV-CACHE INVARIANT: staging pending digest MUST NOT mutate active prompt mid-utterance!
    assert ctx.has_pending_digest is True
    assert ctx.active_digest == ""
    assert ctx.get_digest_batch() is None
    assert ctx.build_completion_prompt(active_prefix) == prompt_before_stage
    slots_after_stage = ctx.build_intent_branch_prompts(active_prefix, num_slots=3)
    assert [s.prompt for s in slots_after_stage] == [s.prompt for s in slots_before_stage]

    oldest_bufs = [t.text_buf for t in ctx._turns[:4]]
    assert all(len(b) > 0 for b in oldest_bufs)

    # Atomic swap at TURN_END preserves `\n` bullets and trims oldest 4 turns
    ctx.commit_user_turn("So regarding the PgBouncer load test tomorrow, I will share metrics by noon.")
    assert ctx.has_pending_digest is False
    assert "\n" in ctx.active_digest
    assert "Deepgram Nova-3 cut P50 latency to 180ms" in ctx.active_digest
    assert estimate_tokens(ctx.active_digest) <= MAX_DIGEST_TOKENS
    assert all(len(b) == 0 for b in oldest_bufs)
    assert len(ctx._turns) == 9
    assert ctx.full_transcript_count == 13

    post_swap_prompt = ctx.build_completion_prompt("Let us review VRAM")
    assert "Earlier Conversation Digest:" in post_swap_prompt
    assert post_swap_prompt.index("Earlier Conversation Digest:") < post_swap_prompt.index(
        "Conversation so far:"
    )

    # Stale digest (compressed_until_idx <= _compressed_turn_count) rejected
    assert ctx.stage_pending_digest("stale digest should be ignored", compressed_until_idx=4) is False
    assert ctx.has_pending_digest is False

    # Add 3 more turns -> total active turns reaches 12 -> second batch (end_idx=8) triggers
    for role, text in MEETING_TURNS[12:14]:
        if role == "opponent":
            ctx.add_opponent_turn(text)
        else:
            ctx.commit_user_turn(text)
    ctx.add_opponent_turn("Anything else before we wrap up?")
    batch2 = ctx.get_digest_batch()
    assert batch2 is not None
    prev2, turns2, end_idx2 = batch2
    assert prev2 == ctx.active_digest
    assert len(turns2) == DIGEST_BATCH_TURNS
    assert end_idx2 == 8

    # Idle opponent-turn boundary swap (when _active_user_buf is empty)
    assert ctx.stage_pending_digest("- Second digest bullet\n- VRAM and wipe confirmed.", end_idx2) is True
    ctx.add_opponent_turn("Sounds good, let us close the call.")
    assert ctx.has_pending_digest is False
    assert "Second digest bullet" in ctx.active_digest


def test_eviction_advances_compressed_turn_count_and_session_epoch_blocks_late_digest() -> None:
    # 1. Eviction vs digest index alignment under tight window_hard_limit
    ctx = ContextManager(
        window_soft_limit=90,
        window_hard_limit=120,
        evict_block_tokens=50,
        today_provider=lambda: date(2026, 12, 20),
    )
    for i in range(10):
        ctx.add_opponent_turn(
            f"Agenda item {i} covers service{i} shard{i} gateway{i} metric{i} threshold{i} worker{i} pool{i} timeout{i}."
        )
    assert ctx._compressed_turn_count > 0
    # Any stale digest targeting an already-evicted index must be rejected cleanly
    assert ctx.stage_pending_digest("- Stale evicted batch", ctx._compressed_turn_count) is False

    # 2. FR-15 `_session_epoch` guard blocks post-wipe late digest injection
    ctx2 = ContextManager(today_provider=lambda: date(2026, 12, 20))
    for role, text in MEETING_TURNS[:12]:
        if role == "opponent":
            ctx2.add_opponent_turn(text)
        else:
            ctx2.commit_user_turn(text)
    captured_epoch = ctx2.session_epoch
    ctx2.wipe()
    assert ctx2.session_epoch > captured_epoch
    assert (
        ctx2.stage_pending_digest(
            "- Secret post-wipe digest leak",
            compressed_until_idx=4,
            expected_epoch=captured_epoch,
        )
        is False
    )
    assert ctx2.has_pending_digest is False
    assert ctx2.active_digest == ""


def test_two_tier_memory_clear_dialogue_and_fr15_zero_retention_wipe() -> None:
    ctx = ContextManager(today_provider=lambda: date(2026, 12, 20))
    ctx.set_summary("Confidential Q4 acquisition architecture review.")
    ctx.set_vocab(["ProjectOrion", "PgBouncer", "INC-4092"])

    for role, text in MEETING_TURNS[:12]:
        if role == "opponent":
            ctx.add_opponent_turn(text)
        else:
            ctx.commit_user_turn(text)

    ctx.stage_pending_digest("- Digest: ProjectOrion PgBouncer latency 180ms.", compressed_until_idx=4)
    assert ctx.apply_pending_digest_if_ready() is True
    ctx.stage_pending_digest("- Pending second digest secret.", compressed_until_idx=8)
    assert ctx.active_digest != ""
    assert ctx.has_pending_digest is True

    epoch_before_clear = ctx.session_epoch
    ctx.clear_dialogue()
    assert ctx.session_epoch > epoch_before_clear
    assert ctx.window_tokens == 0
    assert ctx.full_transcript_count == 0
    assert ctx.active_digest == ""
    assert ctx.has_pending_digest is False
    assert ctx.vocab_terms == ["ProjectOrion", "PgBouncer", "INC-4092"]
    assert "Confidential Q4 acquisition" in ctx.build_pinned_prefix()

    for role, text in MEETING_TURNS[:12]:
        if role == "opponent":
            ctx.add_opponent_turn(text)
        else:
            ctx.commit_user_turn(text)
    ctx.stage_pending_digest("- Secret digest bullet about ProjectOrion.", compressed_until_idx=4)
    assert ctx.apply_pending_digest_if_ready() is True
    ctx.stage_pending_digest("- Secret pending bullet about INC-4092.", compressed_until_idx=8)

    tracked_bufs = [
        ctx._summary_buf,
        ctx._vocab_buf,
        ctx._active_user_buf,
        ctx._active_digest_buf,
        ctx._pending_digest_buf,
        *[t.text_buf for t in ctx._turns],
        *[t.text_buf for t in ctx._full_transcript],
    ]
    assert any(len(b) > 0 for b in tracked_bufs)

    wipe_ms = ctx.wipe()
    assert 0.0 <= wipe_ms < 25.0
    assert all(len(b) == 0 for b in tracked_bufs)
    assert ctx.window_tokens == 0
    assert ctx.full_transcript_count == 0
    assert ctx.active_digest == ""
    assert ctx.has_pending_digest is False
    assert ctx.vocab_terms == []
    assert ctx.document_chunk_count == 0

    clean_prompt = ctx.build_completion_prompt("")
    for leaked in ("ProjectOrion", "PgBouncer", "INC-4092", "Confidential", "Deepgram"):
        assert leaked not in clean_prompt


if __name__ == "__main__":
    run_file(globals())
