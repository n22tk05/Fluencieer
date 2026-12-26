"""Unit tests for ContextManager (FR-6, FR-9, FR-15) and local vocab_extractor."""

from __future__ import annotations

import time

from _runner import run_file

from app.memory.context_manager import ContextManager, estimate_tokens, truncate_to_tokens
from app.knowledge.vocab_extractor import extract_context_from_notes


def test_truncate_to_tokens_handles_long_unspaced_token_without_hanging() -> None:
    huge_url = "https://example.com/" + ("a" * 2000) + " tail"
    t0 = time.perf_counter()
    out = truncate_to_tokens(huge_url, 50)
    assert (time.perf_counter() - t0) < 0.05
    assert estimate_tokens(out) <= 50


def test_pinned_prefix_layout_places_vocab_last_and_respects_budget() -> None:
    ctx = ContextManager()
    long_summary = " ".join(f"fact{i}" for i in range(400))
    summary_tokens = ctx.set_summary(long_summary)
    assert summary_tokens <= 200

    vocab_before = ctx.set_vocab([f"Term{i}" for i in range(100)])
    assert 1 <= len(vocab_before) <= 80

    prefix_v1 = ctx.build_pinned_prefix()
    assert prefix_v1.index("Meeting Notes:") < prefix_v1.index("Key Terms:")
    assert estimate_tokens(prefix_v1) <= 512

    # Updating vocab preserves system + summary prefix byte-for-byte (KV reuse invariant)
    prefix_head_before = prefix_v1.split("Key Terms:")[0]
    ctx.set_vocab(["PgBouncer", "INC-4092", "CircuitBreaker"])
    prefix_v2 = ctx.build_pinned_prefix()
    assert prefix_v2.split("Key Terms:")[0] == prefix_head_before


def test_sliding_window_block_eviction_and_zero_fill_wipe() -> None:
    ctx = ContextManager(window_soft_limit=120, window_hard_limit=160, evict_block_tokens=60)
    for i in range(6):
        ctx.add_opponent_turn(f"Turn {i}: " + " ".join(["PostgreSQL"] * 10))
    # Below hard limit (160) -> no premature eviction (D-04)
    assert ctx.window_tokens <= 160
    assert ctx.evict_if_needed() == 0

    for i in range(6, 12):
        ctx.add_opponent_turn(f"Turn {i}: " + " ".join(["PostgreSQL"] * 12))
    evicted = ctx.commit_user_turn("Thanks, I will check PgBouncer right away.")
    assert ctx.window_tokens <= 160
    assert evicted >= 0

    wipe_ms = ctx.wipe()
    assert wipe_ms < 50.0
    assert ctx.window_tokens == 0
    assert ctx.vocab_terms == []
    assert "PostgreSQL" not in ctx.build_completion_prompt("")


def test_vocab_extractor_runs_fast_and_extracts_tickets_and_acronyms() -> None:
    notes = """
    # Incident INC-4092 Postmortem
    Root cause: unindexed query on PostgreSQL exhausted PgBouncer connection pool.
    Action items:
    - Ticket UI-104: fix Safari checkout button sticky overlay.
    - Enable CircuitBreaker and idempotency keys before April 2 deployment.
    - Prepare ISO 27001 pen-test report and Dedicated VPC architecture.
    """
    t0 = time.perf_counter()
    res = extract_context_from_notes(notes)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 200.0
    vocab_lower = {v.lower() for v in res.vocab}
    assert "inc-4092" in vocab_lower
    assert "ui-104" in vocab_lower
    assert "pgbouncer" in vocab_lower
    assert "vpc" in vocab_lower
    assert estimate_tokens(res.summary) <= 200


def test_completed_sentences_auto_promote_to_sliding_window_without_duplication() -> None:
    ctx = ContextManager()
    ctx.add_opponent_turn("Can you walk us through our sprint progress?")

    full_monologue = (
        "Let me share a quick update on our sprint progress. "
        "We finished profiling the local inference pipeline and"
    )
    ctx.set_active_user_utterance(full_monologue)
    prompt = ctx.build_completion_prompt(full_monologue)

    # Completed sentence #1 promoted into Sliding Window as `Me: ...` (exact once)
    assert prompt.count("Let me share a quick update on our sprint progress.") == 1
    assert "Me: Let me share a quick update on our sprint progress." in prompt
    # Only the latest unfinished clause stays after `<|im_start|>assistant\n`
    assistant_tail = prompt.split("<|im_start|>assistant\n")[-1]
    assert assistant_tail == "We finished profiling the local inference pipeline and"

    # Committing the full turn at turn.end must NOT duplicate sentence #1
    ctx.commit_user_turn(full_monologue + " cut latency to 110ms.")
    user_turns = [t.text for t in ctx._turns if t.role == "user"]
    assert user_turns.count("Let me share a quick update on our sprint progress.") == 1


def test_micro_rag_retrieves_relevant_document_section_fast_and_wipes_cleanly() -> None:
    doc = """
    # ARP Poisoning
    An attacker sends forged ARP replies on the LAN to associate their MAC address with the gateway IP,
    silently intercepting traffic between victims and the router.

    # Cisco Defense
    Enable DHCP Snooping and Dynamic ARP Inspection (DAI) on access switch ports so untrusted ports
    drop spoofed ARP packets that do not match the DHCP binding table.

    # Live Attack Demonstration
    Run arpspoof between client 10.0.0.5 and gateway 10.0.0.1 while verifying packet capture in Wireshark.
    """
    ctx = ContextManager()
    chunks = ctx.ingest_document(doc)
    assert chunks >= 3

    # Query about Cisco Defense -> retrieves DAI & DHCP Snooping section in < 2ms
    ctx.add_opponent_turn("How does Cisco Defense stop this attack?")
    t0 = time.perf_counter()
    prompt_def = ctx.build_completion_prompt("On our switches we enable")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 5.0
    assert "Relevant Document Context:" in prompt_def
    assert "Dynamic ARP Inspection" in prompt_def
    assert "DHCP Snooping" in prompt_def

    # Switch topic to ARP Poisoning -> dynamically pulls ARP mechanism instead of bare headings
    ctx.add_opponent_turn("Can you explain ARP Poisoning first?")
    prompt_arp = ctx.build_completion_prompt("In ARP Poisoning an attacker")
    assert "forged ARP replies" in prompt_arp

    # FR-15 zero-fill wipe clears all document chunks completely
    ctx.wipe()
    assert ctx.document_chunk_count == 0
    assert "Dynamic ARP Inspection" not in ctx.build_completion_prompt("On our switches")


def test_retrieve_context_hints_matches_bug_and_issue_headings() -> None:
    cm = ContextManager()
    notes = (
        "### Bug #1: OAuth2 login timeout on Safari\n"
        "Fixed last week by removing the sticky overlay and increasing refresh retry.\n\n"
        "### Feature #2: Export session transcript to TXT\n"
        "Users can download the full conversation transcript after a Google Meet call.\n"
    )
    cm.ingest_document(notes)

    hints = cm.retrieve_context_hints("Can you explain the Safari login bug from last week?")
    assert len(hints) >= 1
    assert "Bug #1: OAuth2 login timeout on Safari" in hints[0]["label"]
    assert "sticky overlay" in hints[0]["snippet"]

    # Explicit reference number boost (#2)
    hints_ref = cm.retrieve_context_hints("What is the status of issue #2?")
    assert len(hints_ref) >= 1
    assert "Feature #2" in hints_ref[0]["label"]

    # Unrelated casual chitchat should return no noisy hint
    assert cm.retrieve_context_hints("How is the weather today?") == []


def test_retrieve_context_hints_picks_best_line_in_project_doc_and_plain_txt() -> None:
    cm = ContextManager()
    project_doc = (
        "## 3. Hardware Metrics on RTX 3050\n"
        "- Startup time is 1.59 seconds.\n"
        "- Warm 3-slot branch latency P50 is 114 ms.\n"
        "- GPU VRAM footprint is strictly 1077 MB under Q4_K_M.\n"
    )
    cm.ingest_document(project_doc)
    hints = cm.retrieve_context_hints("How much GPU VRAM does the Q4_K_M model use?")
    assert len(hints) == 1
    assert hints[0]["label"] == "3. Hardware Metrics on RTX 3050"
    assert "1077 MB" in hints[0]["snippet"]

    # Plain .txt with NO headings -> label falls back to exact best-matching line
    cm2 = ContextManager()
    plain_txt = (
        "Kickoff meeting scheduled for Monday morning.\n"
        "Database migration to PostgreSQL 16 completes on Friday at 18:00.\n"
        "Frontend team will review accessibility contrast next sprint.\n"
    )
    cm2.ingest_document(plain_txt)
    hints2 = cm2.retrieve_context_hints("When does the PostgreSQL database migration finish?")
    assert len(hints2) == 1
    assert "PostgreSQL 16" in hints2[0]["label"]


def test_phase_6_spoken_prefix_retrieves_phase_6_not_stale_phase_5() -> None:
    cm = ContextManager()
    notes = (
        "### #1 [open] feat(phase-5): add GitHub Issue/PR context fetcher for pre-meeting prep\n"
        "Fetch title, body, labels, and comments before the meeting.\n\n"
        "### #4 [open] perf(phase-6): run 60-minute Dual-Socket WSS & Google Meet soak test\n"
        "Verify 60-minute continuous run with Make-Before-Break WSS rotation every 8:45.\n"
    )
    cm.ingest_document(notes)
    cm.add_opponent_turn("Can you tell me about phase 5 GitHub fetcher?")

    # First prompt warms cache on Phase 5
    prompt_p5 = cm.build_completion_prompt("Sure, for phase 5 we")
    assert "GitHub Issue/PR context fetcher" in prompt_p5

    # User switches topic to Phase 6 without a new opponent turn -> MUST retrieve Phase 6, not stale Phase 5!
    prompt_p6 = cm.build_completion_prompt("I have pushed phase 6 on git and it")
    assert "60-minute Dual-Socket WSS" in prompt_p6


def test_rag_strips_commit_title_noise_and_prioritizes_body_facts() -> None:
    cm = ContextManager()
    notes = (
        "### #1 [open] feat(phase-5): add GitHub Issue/PR context fetcher for pre-meeting prep | Labels: enhancement\n"
        "- Allow pasting a GitHub Issue/PR URL in the Side Panel prep screen.\n"
        "- Fetch title, body, labels, and up to 5 recent comments once before the meeting via GitHub REST API.\n"
    )
    cm.ingest_document(notes)

    prompt = cm.build_completion_prompt(
        "Okay. So we have a talk about the issue we had with the GitHub context fetcher"
    )
    assert "feat(phase-5):" not in prompt
    assert "[open]" not in prompt
    assert "| Labels:" not in prompt
    assert "Allow pasting a GitHub Issue/PR URL" in prompt
    assert "GitHub REST API" in prompt

    # UI badge for opponent card still preserves the raw #1 ticket identifier
    hints = cm.retrieve_context_hints("Can you explain the GitHub context fetcher issue #1?")
    assert len(hints) == 1
    assert "#1" in hints[0]["label"]


def test_generic_issue_opener_surfaces_newest_open_epic_not_oldest_issue_1() -> None:
    cm = ContextManager()
    notes = (
        "GitHub Issues (n22tk05/Fluencieer) — 6 mục\n\n"
        "### #6 [open] epic(m2): Fluencieer MVP Completion (Phase 5 & Phase 6) | Labels: enhancement\n"
        "## Overview\n"
        "Tracking issue for completing the remaining Milestone 2 deliverables for Fluencieer.\n"
        "## Sub-issues\n"
        "- [ ] #4 — soak test\n\n"
        "### #5 [closed] docs(plan): sync plan.md | Labels: documentation\n"
        "- Mark Phase 4 as Completed.\n\n"
        "### #4 [open] perf(phase-6): run 60-minute Dual-Socket WSS & Google Meet soak test | Labels: enhancement\n"
        "- Verify 60-minute continuous run with Make-Before-Break WSS rotation every 8:45.\n\n"
        "### #1 [open] feat(phase-5): add GitHub Issue/PR context fetcher for pre-meeting prep | Labels: enhancement\n"
        "- Allow pasting a GitHub Issue/PR URL in the Side Panel prep screen.\n"
    )
    cm.ingest_document(notes)

    # Generic opener ("talk about the issue we have") must surface newest OPEN issues (#6, #4), NOT be hijacked by #1!
    prompt_generic = cm.build_completion_prompt("Okay, so now we will talk about the issue we have")
    assert "Milestone 2 deliverables" in prompt_generic
    assert "60-minute continuous run" in prompt_generic

    # Asking specifically about #1 or GitHub fetcher still retrieves #1 cleanly
    prompt_oldest = cm.build_completion_prompt("Let me explain issue #1 about pasting a GitHub URL")
    assert "Side Panel prep screen" in prompt_oldest


if __name__ == "__main__":
    run_file(globals())
