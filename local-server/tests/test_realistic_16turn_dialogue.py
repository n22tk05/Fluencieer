"""Realistic 16-turn two-party technical demo, Q&A & negotiation dialogue test (offline, deterministic).

Exercises the full Fluencieer local-server pipeline end-to-end on `docs/topic-fluencieer-demo.md`
with ZERO cloud API calls:
- Pre-meeting ingestion: `build_knowledge_graph_fallback` -> `GraphRetriever` -> `ContextManager`
- Live components: `TurnClassifier`, `StageRouter`, `TranscriptAligner`, `build_fallback_digest`,
  `SessionEventBus` (real `.jsonl`), `SessionRecorder` (real `.txt`).
- All 16 turns covering:
  - Turns 1–3: Opening presentation (`present`), 900ms pause -> 3 slot prompts -> `voice.lock` chaining,
    boundary demotion in `present`, mid-turn frozen `shared_head`, fact coverage.
  - Turn 4: Partner backchannel (`"Yeah, okay, uh-huh"`) mid-pause -> must be ignored without hijacking
    turn or changing stage.
  - Turns 5–7: Technical Q&A (`present -> qa`) — GraphRAG latency, 5-Tier KV-Cache, 3-slot Qwen2.5-3B VRAM;
    dwell hysteresis, seed retrieval accuracy, and Fact Sub-Graph link progression.
  - Turns 8–11: Trade-off negotiation (`qa -> negotiate`) — Windows-only WASAPI & cloud STT challenge,
    Phase-2 Live Graph Delta (`add_gap` / `override_fact`) queued mid-turn (frozen `shared_head` intact)
    and applied atomically ONLY at `TURN_END`, plus unilateral `resolve_gap` rejection guard.
  - Turn 12: Completely out-of-doc tangent (Tokyo weather + ramen) -> Pure Silence Gate
    (`out_of_doc=True`, `abstained=True`, 0 slot prompts).
  - Turns 13–14: Extended conversation pushing Tier-2 `Conversation so far` over token budget ->
    Eviction (`memory.evicted`) + `build_fallback_digest()` staged mid-turn & applied at `TURN_END`,
    token budget <= 2048/slot, Tier-0 pinned prefix byte-identical.
  - Turns 15–16: Bilateral agreement & wrap-up (`negotiate -> close`, `resolve_gap` with
    `bilateral_confirmed=True` -> `change: final` in Settled Ledger) + FR-15 Zero-Retention `wipe()`.

Run directly:
    local-server\\.venv\\Scripts\\python.exe local-server\\tests\\test_realistic_16turn_dialogue.py
"""

import json
import os
import shutil
import time
from datetime import date
from pathlib import Path
from typing import Any

# Force offline mode so fastembed / HuggingFace Hub never attempts network downloads.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from _runner import run_file, temp_dir

from app.core.event_bus import SessionEventBus
from app.core.session_recorder import SessionRecorder
from app.knowledge.graph_retriever import CHANGE_GAP_WEIGHT
from app.knowledge.knowledge_graph import (
    KnowledgeGraph,
    build_knowledge_graph_fallback,
)
from app.memory.context_manager import ContextManager, SlotPrompt, estimate_tokens
from app.memory.running_digest import build_fallback_digest
from app.stt.alignment import TranscriptAligner
from app.stt.stage_router import STAGE_META, StageDecision, StageRouter
from app.stt.turn_classifier import (
    TurnClassifier,
    TurnDecision,
    TurnState,
    extract_fillers,
    is_partner_backchannel,
    strip_fillers,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TOPIC_DOC_PATH = REPO_ROOT / "docs" / "topic-fluencieer-demo.md"
ARTIFACTS_DIR = (
    REPO_ROOT
    / "plans"
    / "reports"
    / "orchestrate-20270102-215141"
    / "dialogue-tester"
    / "artifacts"
)
SESSION_ID = "session-realistic-16turn"
JSONL_ARTIFACT_PATH = ARTIFACTS_DIR / f"{SESSION_ID}.jsonl"
TXT_ARTIFACT_PATH = ARTIFACTS_DIR / f"{SESSION_ID}.txt"

FIXED_TODAY = date(2027, 1, 2)


class TurnTrace:
    def __init__(
        self,
        *,
        turn_id: int,
        phase: str,
        stage_before: str,
        stage_after: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.turn_id = turn_id
        self.phase = phase
        self.stage_before = stage_before
        self.stage_after = stage_after
        self.extra: dict[str, Any] = dict(extra) if extra is not None else {}


class SessionRunResult:
    def __init__(
        self,
        *,
        doc_chars: int,
        graph_node_count: int,
        graph_edge_count: int,
        graph_node_types: list[str],
        embed_backend: str,
        embed_ms: float,
        tier0_pinned_initial: str,
        tier0_all_identical: bool,
        tier0_mismatch_turns: list[int],
        max_total_tokens: int,
        token_budget_by_turn: dict[int, dict[str, Any]],
        turns: dict[int, TurnTrace],
        wipe_ms: float,
        wipe_checks: dict[str, Any],
        jsonl_path: Path,
        txt_path: Path,
        jsonl_events: list[dict[str, Any]],
        txt_content: str,
    ) -> None:
        self.doc_chars = doc_chars
        self.graph_node_count = graph_node_count
        self.graph_edge_count = graph_edge_count
        self.graph_node_types = graph_node_types
        self.embed_backend = embed_backend
        self.embed_ms = embed_ms
        self.tier0_pinned_initial = tier0_pinned_initial
        self.tier0_all_identical = tier0_all_identical
        self.tier0_mismatch_turns = tier0_mismatch_turns
        self.max_total_tokens = max_total_tokens
        self.token_budget_by_turn = token_budget_by_turn
        self.turns = turns
        self.wipe_ms = wipe_ms
        self.wipe_checks = wipe_checks
        self.jsonl_path = jsonl_path
        self.txt_path = txt_path
        self.jsonl_events = jsonl_events
        self.txt_content = txt_content


_CACHED_RESULT: SessionRunResult | None = None


def _emit_stage_if_changed(
    event_bus: SessionEventBus,
    dec: StageDecision,
    turn_id: int,
) -> None:
    if dec.changed:
        event_bus.emit(
            "stage.changed",
            {
                "turn_id": turn_id,
                "stage": dec.stage,
                "prev_stage": dec.prev_stage,
                "reason": dec.reason,
                "dwell_count": dec.dwell_count,
                "signals": dec.signals,
            },
            turn_id=turn_id,
        )


def _update_stage(
    stage_router: StageRouter,
    context: ContextManager,
    event_bus: SessionEventBus,
    *,
    partner_text: str = "",
    user_text: str = "",
    node_type: str | None = None,
    now_ms: float,
    turn_id: int,
) -> StageDecision:
    resolved_node_type = node_type
    if resolved_node_type is None and context.last_subgraph is not None:
        resolved_node_type = context.last_subgraph.seed_node_type
    dec = stage_router.update(
        node_type=resolved_node_type,
        has_active_gap=context.has_active_gap(),
        has_settled_final=context.has_settled_final(),
        partner_text=partner_text,
        user_text=user_text,
        now_ms=now_ms,
    )
    _emit_stage_if_changed(event_bus, dec, turn_id)
    return dec


def _emit_branches_generated(
    event_bus: SessionEventBus,
    recorder: SessionRecorder,
    *,
    turn_id: int,
    stage: str,
    kind: str,
    spoken_prefix: str,
    slot_prompts: list[SlotPrompt],
    branch_texts: list[str],
    abstained: bool = False,
) -> list[tuple[int, str]]:
    shared_head = slot_prompts[0].shared_head if slot_prompts else ""
    head_hash = (
        event_bus.register_prompt_head(
            shared_head,
            turn_id=turn_id,
            approx_tokens=estimate_tokens(shared_head),
        )
        if shared_head
        else ""
    )
    offered: list[tuple[int, str]] = []
    rec_items: list[tuple[int, str, bool, str]] = []
    branches_payload: list[dict[str, Any]] = []
    for idx, (sp, text) in enumerate(zip(slot_prompts, branch_texts), start=1):
        offered.append((idx, text))
        is_ending = text.rstrip().endswith((".", "!", "?"))
        rec_items.append((idx, text, is_ending, sp.intent_label))
        branches_payload.append(
            {
                "id": idx,
                "en": text,
                "intent_label": sp.intent_label,
                "source_snippet": sp.source_snippet,
                "is_ending": is_ending,
                "slot_tail_tokens": estimate_tokens(sp.slot_tail),
            }
        )
    event_bus.emit(
        "branches.generated",
        {
            "turn_id": turn_id,
            "kind": kind,
            "stage": stage,
            "abstained": abstained,
            "shared_head_hash": head_hash,
            "spoken_prefix": spoken_prefix,
            "branches": branches_payload,
            "total_ms": 0.0 if abstained else 12.0,
        },
        turn_id=turn_id,
    )
    if rec_items:
        recorder.record_branches(
            mode="3-slot-offline",
            total_ms=12.0,
            branches=rec_items,
            proactive=(kind == "proactive"),
            chained=(kind == "chained"),
            spoken_prefix=spoken_prefix,
        )
    return offered


def _record_partner_turn(
    *,
    turn_id: int,
    text: str,
    speech_ms: float,
    now_ms: float,
    turn_classifier: TurnClassifier,
    context: ContextManager,
    stage_router: StageRouter,
    event_bus: SessionEventBus,
    recorder: SessionRecorder,
    translation_vi: str = "",
) -> tuple[bool, TurnDecision, StageDecision]:
    backchannel = is_partner_backchannel(text, speech_ms)
    event_bus.emit(
        "stt.partner_final",
        {
            "turn_id": turn_id,
            "speaker": "Partner",
            "text_en": text,
            "speech_ms": round(speech_ms, 1),
            "is_backchannel": backchannel,
        },
        turn_id=turn_id,
    )
    tc_dec = turn_classifier.update(
        now_ms=now_ms,
        partner_text=text,
        partner_speaking_ms=speech_ms,
        turn_id=turn_id,
    )
    if backchannel:
        event_bus.emit(
            "gate.decision",
            {
                "turn_id": turn_id,
                "gate_type": "partner_input",
                "decision": "BACKCHANNEL_IGNORED",
                "detail": f"speech_ms={round(speech_ms, 1)}",
            },
            turn_id=turn_id,
        )
        stage_dec = _update_stage(
            stage_router,
            context,
            event_bus,
            partner_text=text,
            now_ms=now_ms,
            turn_id=turn_id,
        )
        return backchannel, tc_dec, stage_dec

    if tc_dec.should_commit_turn:
        event_bus.emit(
            "gate.decision",
            {
                "turn_id": turn_id,
                "gate_type": "partner_input",
                "decision": "TAKEOVER",
                "detail": f"speech_ms={round(speech_ms, 1)}",
            },
            turn_id=turn_id,
        )
    context.add_opponent_turn(text, turn_id=turn_id)
    recorder.record_opponent(text)
    if translation_vi:
        event_bus.emit(
            "stt.translation",
            {"turn_id": turn_id, "text_vi": translation_vi, "latency_ms": 18.0},
            turn_id=turn_id,
        )
        recorder.record_translation(translation_vi, latency_ms=18.0)
    stage_dec = _update_stage(
        stage_router,
        context,
        event_bus,
        partner_text=text,
        now_ms=now_ms,
        turn_id=turn_id,
    )
    return backchannel, tc_dec, stage_dec


def _commit_user_turn_via_classifier(
    *,
    turn_id: int,
    final_raw_text: str,
    now_ms: float,
    turn_classifier: TurnClassifier,
    context: ContextManager,
    stage_router: StageRouter,
    aligner: TranscriptAligner,
    event_bus: SessionEventBus,
    recorder: SessionRecorder,
) -> tuple[float, TurnDecision, list[str], int, StageDecision]:
    """Advance TurnClassifier to clause-complete TURN_END and run exact production commit sequence."""
    clean_text = strip_fillers(final_raw_text)
    event_bus.emit(
        "stt.user_final",
        {
            "turn_id": turn_id,
            "raw_text": final_raw_text,
            "clean_text": clean_text,
            "stripped_fillers": extract_fillers(final_raw_text),
            "word_count": len(clean_text.split()),
        },
        turn_id=turn_id,
    )
    turn_classifier.update(
        now_ms=now_ms,
        transcript=final_raw_text,
        is_final=True,
        turn_id=turn_id,
    )
    now_ms += 1600.0
    tc_end = turn_classifier.update(now_ms=now_ms, turn_id=turn_id)
    covered = context.mark_spoken_covered(clean_text, is_turn_end=True, turn_id=turn_id)
    recorder.record_user_turn(clean_text)
    evicted = context.commit_user_turn(clean_text, turn_id=turn_id)
    stage_dec = _update_stage(
        stage_router,
        context,
        event_bus,
        partner_text=context.latest_opponent_turn(),
        user_text=clean_text,
        now_ms=now_ms,
        turn_id=turn_id,
    )
    aligner.on_stt_turn_reset()
    return now_ms, tc_end, covered, evicted, stage_dec


def run_realistic_16turn_session() -> SessionRunResult:
    """Execute the full 16-turn offline deterministic session once and cache the trace."""
    global _CACHED_RESULT
    if _CACHED_RESULT is not None:
        return _CACHED_RESULT

    assert TOPIC_DOC_PATH.is_file(), f"Missing topic doc: {TOPIC_DOC_PATH}"
    raw_doc = TOPIC_DOC_PATH.read_text(encoding="utf-8")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if JSONL_ARTIFACT_PATH.exists():
        JSONL_ARTIFACT_PATH.unlink()
    if TXT_ARTIFACT_PATH.exists():
        TXT_ARTIFACT_PATH.unlink()

    event_bus = SessionEventBus(
        enabled=True,
        logs_dir=ARTIFACTS_DIR,
        write_jsonl=True,
    )
    event_bus.start_session(
        meta={
            "qwen_model": "qwen2.5-3b-instruct-q4_k_m.gguf",
            "max_vram_mb": 2800,
            "ctx_per_slot": 2048,
            "stt_user_engine": "offline_sim",
            "stt_partner_engine": "offline_sim",
            "topic_doc": "docs/topic-fluencieer-demo.md",
        },
        session_id=SESSION_ID,
    )

    context = ContextManager(today_provider=lambda: FIXED_TODAY, event_bus=event_bus)
    turn_classifier = TurnClassifier(event_bus=event_bus)
    stage_router = StageRouter(initial_stage="present", dwell_turns=2)
    aligner = TranscriptAligner()

    with temp_dir() as rec_tmp:
        recorder = SessionRecorder(logs_dir=rec_tmp, auto_save=True)

        # ---- Pre-Meeting Ingestion (Zero Cloud API) ----
        event_bus.emit(
            "prep.ingested",
            {
                "source": "topic_doc",
                "total_chars": len(raw_doc),
                "sent_to_gemini_chars": 0,
                "truncated_for_gemini": False,
            },
        )
        context.ingest_document(raw_doc)
        t_build = time.perf_counter()
        graph: KnowledgeGraph = build_knowledge_graph_fallback(raw_doc, today=FIXED_TODAY)
        build_ms = round((time.perf_counter() - t_build) * 1000.0, 2)
        node_count = context.set_knowledge_graph(graph)
        initial_graph_edge_count = len(graph.edges)
        initial_graph_node_types = [n.node_type for n in graph.nodes]
        initial_graph_nodes_meta = [(n.id, n.node_type, n.title) for n in graph.nodes]
        subject_summary = next(
            (n.summary for n in graph.nodes if n.node_type == "subject" and n.summary),
            "",
        )
        context.set_summary(subject_summary)
        hw_audit = graph.resolve_hotwords_audit(stt_max=25, pinned_max=15)

        event_bus.emit(
            "graph.built",
            {
                "builder": graph.builder,
                "fallback_reason": "offline_deterministic_test",
                "build_ms": build_ms,
                "embed_ms": context.graph_embed_ms,
                "embed_backend": context.graph_embed_backend,
                "graph": graph.to_dict(),
                "sanitization_report": {
                    "nodes_raw_count": len(graph.nodes),
                    "nodes_kept_count": len(graph.nodes),
                    "edges_raw_count": len(graph.edges),
                    "edges_kept_count": len(graph.edges),
                    "fallback_reason": "offline_deterministic_test",
                },
            },
        )
        event_bus.emit("hotwords.resolved", hw_audit)
        context.emit_memory_snapshot(turn_id=0)

        print(
            f"[SETUP] nodes={node_count} edges={len(graph.edges)} "
            f"embed_backend={context.graph_embed_backend} embed_ms={context.graph_embed_ms} "
            f"node_types={[(n.id, n.node_type) for n in graph.nodes]}"
        )

        tier0_pinned_initial = context.build_pinned_prefix()
        tier0_mismatch_turns: list[int] = []
        token_budget_by_turn: dict[int, dict[str, Any]] = {}
        turns: dict[int, TurnTrace] = {}
        now_ms = 1000.0

        def _check_tier0_and_budget(tid: int) -> None:
            if context.build_pinned_prefix() != tier0_pinned_initial:
                tier0_mismatch_turns.append(tid)
            snap = context.get_memory_snapshot(turn_id=tid)
            token_budget_by_turn[tid] = dict(snap["token_budget"])

        # =====================================================================
        # TURN 1: Opening presentation (`present`), hesitant pause -> 3 slots ->
        #         frozen `shared_head` mid-turn -> `voice.lock` chaining
        # =====================================================================
        tid = 1
        stage_before = stage_router.stage
        t1_pause_raw = (
            "Today I want to introduce Fluencieer, um, a hybrid local-cloud real-time "
            "English speaking assistant built for"
        )
        t1_clean = strip_fillers(t1_pause_raw)
        tc_speak = turn_classifier.update(now_ms=now_ms, transcript=t1_pause_raw, turn_id=tid)
        now_ms += 400.0
        tc_brief_gap = turn_classifier.update(now_ms=now_ms, turn_id=tid)
        now_ms += 550.0  # total 950ms silence >= 900ms
        tc_pause = turn_classifier.update(now_ms=now_ms, turn_id=tid)

        context.set_active_user_utterance(t1_clean)
        t1_prompts = context.build_intent_branch_prompts(
            t1_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t1_sub = context.last_subgraph
        t1_trace = dict(context._graph_retriever.last_retrieval_trace or {})
        t1_head_initial = t1_prompts[0].shared_head if t1_prompts else ""

        # Verify mid-turn shared_head stays frozen when minor STT delta arrives before lock
        t1_head_mid, _ = context.build_shared_head(
            f"{t1_clean} non-native", turn_id=tid, emit_retrieval=False, stage=stage_router.stage
        )
        t1_head_frozen_ok = t1_head_mid == t1_head_initial

        t1_branches_1 = [
            "non-native speakers in live Google Meet technical calls and project demos.",
            "local Python server execution on 127.0.0.1 keeping meeting documents private.",
            "projecting one to three short natural spoken English branches when you pause.",
        ]
        offered_1 = _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t1_clean,
            slot_prompts=t1_prompts,
            branch_texts=t1_branches_1,
        )
        aligner.set_offered_branches(offered_1, t1_clean)

        # User reads Branch 1 aloud (Vietnamese-accented STT slightly drops hyphen) -> voice.lock #1
        t1_spoken_lock1 = f"{t1_clean} non native speakers in live Google Meet technical calls and project demos"
        upd_lock1 = aligner.process_stt_snapshot(t1_spoken_lock1, is_final=False)
        if upd_lock1.voice_locked_branch_id is not None and upd_lock1.voice_locked_text:
            recorder.record_lock(
                branch_id=upd_lock1.voice_locked_branch_id,
                text=upd_lock1.voice_locked_text,
                source="voice.lock",
            )
            event_bus.emit(
                "branch.locked",
                {
                    "turn_id": tid,
                    "branch_id": upd_lock1.voice_locked_branch_id,
                    "source": "voice.lock",
                    "text": upd_lock1.voice_locked_text,
                },
                turn_id=tid,
            )
            t1_cov_mid = context.mark_spoken_covered(
                f"{t1_clean} {upd_lock1.voice_locked_text}", is_turn_end=False, turn_id=tid
            )
        else:
            t1_cov_mid = []

        # Chained look-ahead branches after voice.lock #1
        context.unfreeze_subgraph()
        t1_chain_prefix = upd_lock1.display_script
        t1_chain_prompts = context.build_intent_branch_prompts(
            t1_chain_prefix, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t1_branches_chain = [
            "It runs as a Chrome MV3 Side Panel paired with a local Python server on 127.0.0.1.",
            "Unlike chatbots, it projects one to three short spoken English branches right when you pause.",
            "All meeting documents and conversation memory stay completely on the user's machine.",
        ]
        offered_chain = _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="chained",
            spoken_prefix=t1_chain_prefix,
            slot_prompts=t1_chain_prompts,
            branch_texts=t1_branches_chain,
        )
        aligner.set_offered_branches(offered_chain, t1_chain_prefix, preserve_lock=True)

        # User finishes Branch 1 and continues directly into Chained Branch 1 -> voice.lock #2!
        t1_spoken_lock2 = (
            f"{t1_spoken_lock1} It runs as a Chrome MV3 Side Panel paired with a local Python server on 127.0.0.1."
        )
        upd_lock2 = aligner.process_stt_snapshot(t1_spoken_lock2, is_final=False)
        if upd_lock2.voice_locked_branch_id is not None and upd_lock2.voice_locked_text:
            recorder.record_lock(
                branch_id=upd_lock2.voice_locked_branch_id,
                text=upd_lock2.voice_locked_text,
                source="voice.lock",
            )
            event_bus.emit(
                "branch.locked",
                {
                    "turn_id": tid,
                    "branch_id": upd_lock2.voice_locked_branch_id,
                    "source": "voice.lock",
                    "text": upd_lock2.voice_locked_text,
                },
                turn_id=tid,
            )

        now_ms += 2000.0
        t1_final = (
            "Today I want to introduce Fluencieer, a hybrid local-cloud real-time English speaking "
            "assistant built for non-native speakers in live Google Meet technical calls and project demos. "
            "It runs as a Chrome MV3 Side Panel paired with a local Python server on 127.0.0.1."
        )
        subject_mentions_before_end = graph.nodes[0].mention_count
        now_ms, tc_end1, t1_cov_end, _, st_dec1 = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t1_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        subject_mentions_after_end = graph.nodes[0].mention_count
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="present_opening",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "tc_speak": tc_speak.state.value,
                "tc_brief_gap": (tc_brief_gap.state.value, tc_brief_gap.reason),
                "tc_pause": (tc_pause.state.value, tc_pause.should_trigger_suggestions, tc_pause.reason),
                "tc_end": (tc_end1.state.value, tc_end1.should_commit_turn, tc_end1.reason),
                "slot_count": len(t1_prompts),
                "slot_labels": [sp.intent_label for sp in t1_prompts],
                "all_slots_same_head": len({sp.shared_head for sp in t1_prompts}) == 1,
                "shared_head_frozen_mid_turn": t1_head_frozen_ok,
                "seed_id": t1_sub.seed_node_id if t1_sub else "",
                "seed_type": t1_sub.seed_node_type if t1_sub else "",
                "neighbor_ids": list(t1_sub.neighbor_ids) if t1_sub else [],
                "voice_lock_1": upd_lock1.voice_locked_branch_id,
                "voice_lock_2_chained": upd_lock2.voice_locked_branch_id,
                "covered_mid": t1_cov_mid,
                "covered_end": t1_cov_end,
                "subject_mentions_before_end": subject_mentions_before_end,
                "subject_mentions_after_end": subject_mentions_after_end,
                "retrieval_trace": t1_trace,
            },
        )
        print(
            f"[T{tid}] stage={stage_router.stage} seed={turns[tid].extra['seed_id']}({turns[tid].extra['seed_type']}) "
            f"lock1={upd_lock1.voice_locked_branch_id} chain_lock2={upd_lock2.voice_locked_branch_id} "
            f"frozen={t1_head_frozen_ok} cov_mid={len(t1_cov_mid)} cov_end={len(t1_cov_end)}"
        )

        # =====================================================================
        # TURN 2: Opening presentation — Core Problems Solved (`present`)
        # =====================================================================
        tid = 2
        now_ms += 1000.0
        stage_before = stage_router.stage
        t2_pause_raw = (
            "The core problem is that non-native engineers know their technical subject deeply, "
            "uh, but freeze mid-sentence during live English meetings and"
        )
        t2_clean = strip_fillers(t2_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t2_pause_raw, turn_id=tid)
        now_ms += 950.0
        tc_pause2 = turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t2_clean)
        t2_prompts = context.build_intent_branch_prompts(
            t2_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t2_sub = context.last_subgraph
        t2_head_before = t2_prompts[0].shared_head if t2_prompts else ""
        t2_head_mid, _ = context.build_shared_head(
            f"{t2_clean} standard cloud", turn_id=tid, emit_retrieval=False, stage=stage_router.stage
        )
        t2_branches = [
            "standard cloud AI meeting copilots introduce two to four seconds of round-trip latency.",
            "uploading confidential product docs to third-party cloud LLM servers creates enterprise privacy risks.",
            "conventional teleprompters scroll blindly or jump layouts as speech-to-text updates.",
        ]
        offered_2 = _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t2_clean,
            slot_prompts=t2_prompts,
            branch_texts=t2_branches,
        )
        aligner.set_offered_branches(offered_2, t2_clean)
        t2_spoken_lock = f"{t2_clean} standard cloud AI meeting copilots introduce two to four seconds of round-trip latency"
        upd2 = aligner.process_stt_snapshot(t2_spoken_lock, is_final=False)
        if upd2.voice_locked_branch_id is not None and upd2.voice_locked_text:
            recorder.record_lock(branch_id=upd2.voice_locked_branch_id, text=upd2.voice_locked_text, source="voice.lock")
            event_bus.emit(
                "branch.locked",
                {
                    "turn_id": tid,
                    "branch_id": upd2.voice_locked_branch_id,
                    "source": "voice.lock",
                    "text": upd2.voice_locked_text,
                },
                turn_id=tid,
            )
            context.mark_spoken_covered(upd2.voice_locked_text, is_turn_end=False, turn_id=tid)

        now_ms += 2000.0
        t2_final = (
            "Non-native engineers often know their technical subject deeply but freeze mid-sentence "
            "during live English meetings, and standard cloud AI meeting copilots introduce 2 to 4 "
            "seconds of round-trip latency."
        )
        now_ms, tc_end2, t2_cov_end, _, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t2_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="present_problems",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "tc_pause": (tc_pause2.state.value, tc_pause2.should_trigger_suggestions),
                "seed_id": t2_sub.seed_node_id if t2_sub else "",
                "seed_type": t2_sub.seed_node_type if t2_sub else "",
                "neighbor_ids": list(t2_sub.neighbor_ids) if t2_sub else [],
                "shared_head_frozen_mid_turn": t2_head_mid == t2_head_before,
                "voice_lock": upd2.voice_locked_branch_id,
                "covered_end": t2_cov_end,
            },
        )
        print(
            f"[T{tid}] stage={stage_router.stage} seed={turns[tid].extra['seed_id']}({turns[tid].extra['seed_type']}) "
            f"lock={upd2.voice_locked_branch_id} frozen={t2_head_mid == t2_head_before}"
        )

        # =====================================================================
        # TURN 3: Opening presentation — Dual-Channel Audio, Echo Ducking, Turn Control
        # =====================================================================
        tid = 3
        now_ms += 1000.0
        stage_before = stage_router.stage
        t3_pause_raw = (
            "For audio capture, the Chrome Extension streams microphone audio via an AudioWorklet "
            "at 16 kHz PCM16 over local WebSocket, while"
        )
        t3_clean = strip_fillers(t3_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t3_pause_raw, turn_id=tid)
        now_ms += 950.0
        tc_pause3 = turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t3_clean)
        t3_prompts = context.build_intent_branch_prompts(
            t3_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t3_sub = context.last_subgraph
        t3_trace = dict(context._graph_retriever.last_retrieval_trace or {})
        t3_branches = [
            "Windows WASAPI Loopback captures the partner's voice from Google Meet with Echo Ducking.",
            "Echo Ducking automatically mutes the WASAPI loopback channel for 1.25 seconds during user speech.",
            "a 2nd-order 100 Hz high-pass filter and TurnClassifier detect genuine pauses at 900 milliseconds.",
        ]
        offered_3 = _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t3_clean,
            slot_prompts=t3_prompts,
            branch_texts=t3_branches,
        )
        aligner.set_offered_branches(offered_3, t3_clean)
        upd3 = aligner.process_stt_snapshot(
            f"{t3_clean} Windows WASAPI Loopback captures the partner's voice from Google Meet",
            is_final=False,
        )
        if upd3.voice_locked_branch_id is not None and upd3.voice_locked_text:
            recorder.record_lock(branch_id=upd3.voice_locked_branch_id, text=upd3.voice_locked_text, source="voice.lock")
            event_bus.emit(
                "branch.locked",
                {
                    "turn_id": tid,
                    "branch_id": upd3.voice_locked_branch_id,
                    "source": "voice.lock",
                    "text": upd3.voice_locked_text,
                },
                turn_id=tid,
            )

        now_ms += 2000.0
        t3_final = (
            "The Chrome Extension captures user microphone audio via an AudioWorklet at 16 kHz PCM16 "
            "over local WebSocket, while Windows WASAPI Loopback captures the partner's voice from "
            "Google Meet and Echo Ducking mutes loopback for 1.25 seconds."
        )
        now_ms, tc_end3, t3_cov_end, _, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t3_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        # Check boundary demotion: in Turn 3, query mentions WASAPI (which also appears in boundary_8!),
        # so boundary_8 MUST stay demoted in `present` behind mechanism_3!
        boundary_in_neighbors_t3 = any(
            (graph.node_by_id(nid) and graph.node_by_id(nid).node_type == "boundary")
            for nid in (t3_sub.neighbor_ids if t3_sub else [])
        )
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="present_audio_mechanism",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "tc_pause": (tc_pause3.state.value, tc_pause3.should_trigger_suggestions),
                "seed_id": t3_sub.seed_node_id if t3_sub else "",
                "seed_type": t3_sub.seed_node_type if t3_sub else "",
                "neighbor_ids": list(t3_sub.neighbor_ids) if t3_sub else [],
                "boundary_in_neighbors": boundary_in_neighbors_t3,
                "voice_lock": upd3.voice_locked_branch_id,
                "covered_end": t3_cov_end,
                "retrieval_trace": t3_trace,
            },
        )
        print(
            f"[T{tid}] stage={stage_router.stage} seed={turns[tid].extra['seed_id']}({turns[tid].extra['seed_type']}) "
            f"nbrs={turns[tid].extra['neighbor_ids']} lock={upd3.voice_locked_branch_id}"
        )

        # =====================================================================
        # TURN 4: Partner backchannel ("Yeah, okay, uh-huh") mid-pause
        #         MUST be ignored (no turn hijack, no stage change)!
        # =====================================================================
        tid = 4
        now_ms += 1000.0
        stage_before = stage_router.stage
        t4_pause_raw = (
            "Next I want to explain our two-stage Knowledge Graph and, um, how it builds"
        )
        t4_clean = strip_fillers(t4_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t4_pause_raw, turn_id=tid)
        now_ms += 950.0
        tc_pause4 = turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t4_clean)
        t4_prompts = context.build_intent_branch_prompts(
            t4_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t4_branches = [
            "six universal node types and directed Fact Sub-Graph links before the meeting.",
            "a 2-signal score combining ONNX cosine similarity and BM25 keyword matching.",
            "a CPU-only 4-Stage Auto-Router that adapts branch intents automatically.",
        ]
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t4_clean,
            slot_prompts=t4_prompts,
            branch_texts=t4_branches,
        )

        # Partner emits compound backchannel mid-pause!
        now_ms += 200.0
        t4_backchannel_text = "Yeah, okay, uh-huh"
        t4_turns_before = len(context._turns)
        t4_is_bc, t4_tc_after_bc, t4_stage_after_bc = _record_partner_turn(
            turn_id=tid,
            text=t4_backchannel_text,
            speech_ms=260.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
        )
        t4_turns_after = len(context._turns)

        # Also check single-token backchannel ("Yeah") for diagnostic contrast (without polluting state)
        single_bc_check = is_partner_backchannel("Yeah", 180.0)
        uh_huh_bc_check = is_partner_backchannel("uh-huh", 200.0)

        # Finish Turn 4 cleanly so Turns 5..16 proceed on clean turn state
        now_ms += 1200.0
        t4_final = (
            "Before the meeting, Fluencieer extracts a structured Knowledge Graph from the topic "
            "document using 6 universal node types and directed Fact Sub-Graph links."
        )
        now_ms, tc_end4, t4_cov_end, _, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t4_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="partner_backchannel_mid_pause",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "backchannel_text": t4_backchannel_text,
                "tc_pause_before_bc": (tc_pause4.state.value, tc_pause4.should_trigger_suggestions),
                "is_partner_backchannel_result": t4_is_bc,
                "tc_after_bc_state": t4_tc_after_bc.state.value,
                "tc_after_bc_should_commit": t4_tc_after_bc.should_commit_turn,
                "tc_after_bc_reason": t4_tc_after_bc.reason,
                "stage_after_bc": t4_stage_after_bc.stage,
                "stage_after_bc_changed": t4_stage_after_bc.changed,
                "stage_after_bc_reason": t4_stage_after_bc.reason,
                "stage_after_bc_is_backchannel": t4_stage_after_bc.signals.get("is_backchannel"),
                "turns_added_to_context_by_bc": t4_turns_after - t4_turns_before,
                "diagnostic_single_yeah_is_bc": single_bc_check,
                "diagnostic_uh_huh_is_bc": uh_huh_bc_check,
                "covered_end": t4_cov_end,
            },
        )
        print(
            f"[T{tid}] BACKCHANNEL='{t4_backchannel_text}' is_bc={t4_is_bc} "
            f"tc_state={t4_tc_after_bc.state.value} tc_reason={t4_tc_after_bc.reason} "
            f"stage_reason={t4_stage_after_bc.reason} single_yeah={single_bc_check} uh_huh={uh_huh_bc_check}"
        )

        # =====================================================================
        # TURN 5: Technical Q&A (`present -> qa`) — GraphRAG latency & scoring
        #         First test short question dwell (`dwell_count=1` hold), then 2nd tick -> `qa`!
        # =====================================================================
        tid = 5
        now_ms += 1000.0
        stage_before = stage_router.stage
        t5_partner = "How fast is GraphRAG?"  # 4 words -> tests dwell=2 hysteresis from present -> qa!
        _, _, t5_stage_on_partner = _record_partner_turn(
            turn_id=tid,
            text=t5_partner,
            speech_ms=1100.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="GraphRAG chạy nhanh cỡ nào?",
        )

        now_ms += 800.0
        t5_pause_raw = "During live speech, 1-hop GraphRAG retrieves the active seed node and"
        t5_clean = strip_fillers(t5_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t5_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t5_clean)
        t5_prompts_pre = context.build_intent_branch_prompts(
            t5_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t5_sub = context.last_subgraph
        t5_trace = dict(context._graph_retriever.last_retrieval_trace or {})
        # Mirror main.py:_run_pause_task -> _update_stage with retrieved node_type & partner_text
        t5_stage_on_pause = _update_stage(
            stage_router,
            context,
            event_bus,
            partner_text=context.latest_opponent_turn(),
            user_text=t5_clean,
            node_type=t5_sub.seed_node_type if t5_sub else None,
            now_ms=now_ms,
            turn_id=tid,
        )
        if t5_stage_on_pause.changed:
            t5_prompts = context.build_intent_branch_prompts(
                t5_clean,
                num_slots=3,
                turn_id=tid,
                stage=stage_router.stage,
                emit_silence_event=False,
                emit_retrieval=False,
            )
        else:
            t5_prompts = t5_prompts_pre
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t5_clean,
            slot_prompts=t5_prompts,
            branch_texts=[
                "its top 1-hop neighbors in 5 to 8 milliseconds on CPU.",
                "it uses a 2-signal score of 0.70 ONNX cosine similarity plus 0.30 BM25.",
                "would you like me to walk through how the 4-Stage Auto-Router uses those nodes?",
            ],
        )

        now_ms += 1800.0
        t5_final = (
            "During live speech, 1-hop GraphRAG retrieves the active seed node and its top 1-hop "
            "neighbors in 5 to 8 milliseconds on CPU using 0.70 ONNX cosine similarity plus 0.30 BM25."
        )
        now_ms, _, t5_cov_end, _, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t5_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="qa_graphrag_latency",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "stage_on_partner": t5_stage_on_partner.to_dict(),
                "stage_on_pause": t5_stage_on_pause.to_dict(),
                "seed_id": t5_sub.seed_node_id if t5_sub else "",
                "seed_type": t5_sub.seed_node_type if t5_sub else "",
                "slot_labels": [sp.intent_label for sp in t5_prompts],
                "linked_anchor_ids": list(t5_trace.get("linked_anchor_ids") or []),
                "last_covered_fact_id_before": t5_trace.get("last_covered_fact_id"),
                "last_covered_fact_id_after": context._graph_retriever.last_covered_fact_id,
                "covered_end": t5_cov_end,
                "retrieval_trace": t5_trace,
            },
        )
        print(
            f"[T{tid}] stage: {stage_before} -> partner:{t5_stage_on_partner.stage}({t5_stage_on_partner.reason}, dwell={t5_stage_on_partner.dwell_count}) "
            f"-> pause:{t5_stage_on_pause.stage}({t5_stage_on_pause.reason}, dwell={t5_stage_on_pause.dwell_count}) "
            f"seed={turns[tid].extra['seed_id']} linked={turns[tid].extra['linked_anchor_ids']}"
        )

        # =====================================================================
        # TURN 6: Technical Q&A (`qa`) — 5-Tier KV-Cache + Fact Sub-Graph link progression
        # =====================================================================
        tid = 6
        now_ms += 1000.0
        stage_before = stage_router.stage
        t6_partner = (
            "How does the 5-Tier KV-Cache share memory across the 3 parallel slots "
            "without recomputing the whole prompt?"
        )
        _, _, t6_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t6_partner,
            speech_ms=2600.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="5-Tier KV-Cache chia sẻ bộ nhớ giữa 3 slot song song như thế nào để không tính lại prompt?",
        )

        # First cover fact 0 of mechanism_5 mid-turn to verify Fact Sub-Graph link traversal!
        now_ms += 700.0
        t6_step1 = (
            "Branch generation runs locally on a CUDA llama-server sidecar serving "
            "Qwen2.5-3B-Instruct with 3 parallel slots and a unified 6144-token KV-cache."
        )
        t6_cov_f1 = context.mark_spoken_covered(t6_step1, is_turn_end=False, turn_id=tid)
        t6_last_cov_id_after_f1 = context._graph_retriever.last_covered_fact_id
        context.unfreeze_subgraph()

        t6_pause_raw = (
            "Prompt memory is organized into 5 strict KV-Cache tiers so that"
        )
        t6_clean = strip_fillers(t6_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t6_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t6_clean)
        t6_prompts = context.build_intent_branch_prompts(
            t6_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t6_sub = context.last_subgraph
        t6_trace = dict(context._graph_retriever.last_retrieval_trace or {})
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t6_clean,
            slot_prompts=t6_prompts,
            branch_texts=[
                "Tiers 0 through 3 form a 100% shared byte-identical head across all three slots.",
                "only Tier 4 varies per branch, enabling 80% to 96% KV-cache reuse.",
                "do you want to see how FR-15 zero-fills those buffers on teardown too?",
            ],
        )

        now_ms += 1800.0
        t6_final = (
            "Branch generation runs locally on a CUDA llama-server sidecar serving Qwen2.5-3B-Instruct "
            "with 3 parallel slots and a unified 6144-token KV-cache. Tiers 0 to 3 form a 100% shared "
            "byte-identical head and only Tier 4 varies per branch for 80% to 96% KV-cache reuse."
        )
        now_ms, _, t6_cov_end, _, t6_stage_end = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t6_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="qa_kv_cache_and_fact_links",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "stage_on_partner": t6_stage_partner.to_dict(),
                "stage_on_end": t6_stage_end.to_dict(),
                "seed_id": t6_sub.seed_node_id if t6_sub else "",
                "seed_type": t6_sub.seed_node_type if t6_sub else "",
                "covered_f1": t6_cov_f1,
                "last_covered_fact_id_after_f1": t6_last_cov_id_after_f1,
                "linked_anchor_ids": list(t6_trace.get("linked_anchor_ids") or []),
                "slot_anchors": list(t6_sub.slot_anchors) if t6_sub else [],
                "slot_labels": [sp.intent_label for sp in t6_prompts],
                "covered_end": t6_cov_end,
                "retrieval_trace": t6_trace,
            },
        )
        print(
            f"[T{tid}] stage={stage_router.stage} seed={turns[tid].extra['seed_id']} "
            f"cov_f1_id={t6_last_cov_id_after_f1} linked_anchors={turns[tid].extra['linked_anchor_ids']}"
        )

        # =====================================================================
        # TURN 7: Technical Q&A (`qa`) — 3-Slot Qwen2.5-3B VRAM & TTFT benchmarks
        # =====================================================================
        tid = 7
        now_ms += 1000.0
        stage_before = stage_router.stage
        t7_partner = (
            "What VRAM ceiling and time-to-first-token benchmarks did you measure "
            "for Qwen2.5-3B on a 4 GB consumer GPU?"
        )
        _, _, t7_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t7_partner,
            speech_ms=2500.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Bạn đo trần VRAM và TTFT của Qwen2.5-3B trên GPU 4 GB đạt bao nhiêu?",
        )

        now_ms += 800.0
        t7_pause_raw = "On a consumer 4 GB VRAM GPU, Qwen2.5-3B stays within"
        t7_clean = strip_fillers(t7_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t7_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t7_clean)
        t7_prompts = context.build_intent_branch_prompts(
            t7_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t7_sub = context.last_subgraph
        t7_trace = dict(context._graph_retriever.last_retrieval_trace or {})
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t7_clean,
            slot_prompts=t7_prompts,
            branch_texts=[
                "a 2,800 MB VRAM ceiling while delivering 42 to 150 millisecond TTFT.",
                "all three branches appear in roughly 450 milliseconds after the 900 millisecond pause.",
                "what GPU hardware does your engineering team normally run for local testing?",
            ],
        )

        now_ms += 1800.0
        t7_final = (
            "On a consumer 4 GB VRAM GPU, Qwen2.5-3B stays within a 2,800 MB VRAM ceiling "
            "while delivering 42 to 150 millisecond time-to-first-token and 80% to 96% KV-cache hit rates."
        )
        now_ms, _, t7_cov_end, _, t7_stage_end = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t7_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="qa_vram_benchmarks",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "stage_on_partner": t7_stage_partner.to_dict(),
                "stage_on_end": t7_stage_end.to_dict(),
                "seed_id": t7_sub.seed_node_id if t7_sub else "",
                "seed_type": t7_sub.seed_node_type if t7_sub else "",
                "slot_labels": [sp.intent_label for sp in t7_prompts],
                "covered_end": t7_cov_end,
                "retrieval_trace": t7_trace,
            },
        )
        print(
            f"[T{tid}] stage={stage_router.stage} seed={turns[tid].extra['seed_id']}({turns[tid].extra['seed_type']}) "
            f"cov={len(t7_cov_end)}"
        )

        # =====================================================================
        # TURN 8: Trade-off Negotiation (`qa -> negotiate`) + Phase-2 Live Graph Delta
        #         Queued mid-turn (MUST NOT break frozen `shared_head`) ->
        #         Applied atomically ONLY at `TURN_END`!
        # =====================================================================
        tid = 8
        now_ms += 1000.0
        stage_before = stage_router.stage
        t8_partner = (
            "That looks fast, but my team uses MacBooks and cannot send audio to cloud STT, "
            "so Windows-only WASAPI doesn't work for us."
        )
        _, _, t8_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t8_partner,
            speech_ms=3100.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Nghe nhanh đấy, nhưng team mình dùng MacBook và không thể gửi audio lên cloud STT, nên WASAPI chỉ trên Windows không dùng được.",
        )

        now_ms += 800.0
        t8_pause_raw = (
            "I understand the macOS and privacy constraint; for offline STT we can switch to"
        )
        t8_clean = strip_fillers(t8_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t8_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t8_clean)
        t8_prompts = context.build_intent_branch_prompts(
            t8_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t8_sub = context.last_subgraph
        t8_head_before_delta = t8_prompts[0].shared_head if t8_prompts else ""

        # Locate the Boundaries, Trade-Offs, and Limitations node specifically by title
        boundary_node = next(
            n for n in graph.nodes if "boundaries" in n.title.lower()
        )

        # Queue Phase-2 Live Graph Delta MID-TURN (`add_gap` + `override_fact`)
        phase2_delta = {
            "source": "offline_negotiation_delta",
            "operations": [
                {
                    "op": "add_gap",
                    "node_id": boundary_node.id,
                    "node_title": boundary_node.title,
                    "node_type": "boundary",
                    "origin": "partner_live",
                    "change": "gap",
                    "doc_value": "Windows WASAPI Loopback only (macOS out of scope)",
                    "live_value": "Client team uses MacBooks",
                    "text": "Standard: Windows WASAPI Loopback only / Client: Client team uses MacBooks",
                    "target_fact_hint": "Windows WASAPI Loopback",
                },
                {
                    "op": "override_fact",
                    "node_id": boundary_node.id,
                    "node_title": boundary_node.title,
                    "node_type": "boundary",
                    "origin": "partner_live",
                    "change": "override",
                    "doc_value": "User STT defaults to Gemini Live cloud streaming",
                    "live_value": "Client strictly requires 100% offline local faster-whisper STT",
                    "text": "Client strictly requires 100% offline local faster-whisper STT with zero cloud audio",
                    "target_fact_hint": "User STT defaults to Gemini Live cloud streaming",
                },
            ],
        }
        queued_ok = context.queue_pending_graph_delta(
            phase2_delta, expected_epoch=context.session_epoch
        )
        has_gap_mid_turn = context.has_active_gap()
        pending_count_mid_turn = context._graph_retriever.pending_delta_count
        t8_head_after_queue, _ = context.build_shared_head(
            f"{t8_clean} faster-whisper",
            turn_id=tid,
            emit_retrieval=False,
            stage=stage_router.stage,
        )
        shared_head_intact_mid_turn = t8_head_after_queue == t8_head_before_delta

        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t8_clean,
            slot_prompts=t8_prompts,
            branch_texts=[
                "local faster-whisper so zero audio leaves the machine while keeping local LLM speed.",
                "a Windows pilot workstation first if your team can evaluate offline accuracy before macOS.",
                "keeping all meeting notes and branch generation strictly on 127.0.0.1.",
            ],
        )

        # Now commit Turn 8 -> TURN_END atomically merges pending_graph_delta!
        now_ms += 1800.0
        t8_final = (
            "I hear both constraints: for 100% offline audio we can switch user STT to local "
            "faster-whisper, and macOS loopback capture is currently out of scope compared to Windows WASAPI."
        )
        now_ms, tc_end8, t8_cov_end, _, t8_stage_end = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t8_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        has_gap_after_turn_end = context.has_active_gap()
        pending_count_after_turn_end = context._graph_retriever.pending_delta_count
        superseded_facts_after = [f.text for f in boundary_node.facts if f.superseded]
        gap_facts_after = [f.format_natural() for f in boundary_node.facts if f.change == "gap"]
        override_facts_after = [f.text for f in boundary_node.facts if f.change == "override"]

        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="negotiate_delta_queued_and_turn_end_applied",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "stage_on_partner": t8_stage_partner.to_dict(),
                "stage_on_end": t8_stage_end.to_dict(),
                "seed_id": t8_sub.seed_node_id if t8_sub else "",
                "seed_type": t8_sub.seed_node_type if t8_sub else "",
                "slot_labels": [sp.intent_label for sp in t8_prompts],
                "delta_queued": queued_ok,
                "pending_count_mid_turn": pending_count_mid_turn,
                "has_gap_mid_turn": has_gap_mid_turn,
                "shared_head_intact_mid_turn": shared_head_intact_mid_turn,
                "has_gap_after_turn_end": has_gap_after_turn_end,
                "pending_count_after_turn_end": pending_count_after_turn_end,
                "gap_facts_after": gap_facts_after,
                "override_facts_after": override_facts_after,
                "superseded_facts_after": superseded_facts_after,
            },
        )
        print(
            f"[T{tid}] stage={stage_before}->{stage_router.stage} queued={queued_ok} "
            f"mid_gap={has_gap_mid_turn} mid_head_intact={shared_head_intact_mid_turn} "
            f"post_gap={has_gap_after_turn_end} superseded={len(superseded_facts_after)}"
        )

        # =====================================================================
        # TURN 9: Negotiation (`negotiate`) — active `change:gap` surfaces in anchors & holds stage
        # =====================================================================
        tid = 9
        now_ms += 1000.0
        stage_before = stage_router.stage
        t9_partner = (
            "If we run local faster-whisper offline, what trade-off do we accept on latency and accuracy?"
        )
        _, _, t9_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t9_partner,
            speech_ms=2200.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Nếu chạy local faster-whisper offline thì đánh đổi gì về độ trễ và độ chính xác?",
        )

        now_ms += 700.0
        t9_pause_raw = "Switching to local faster-whisper keeps audio 100% offline at the cost of"
        t9_clean = strip_fillers(t9_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t9_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t9_clean)
        t9_prompts = context.build_intent_branch_prompts(
            t9_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t9_sub = context.last_subgraph
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t9_clean,
            slot_prompts=t9_prompts,
            branch_texts=[
                "slightly higher STT latency and lower proper-noun recall than Gemini Live.",
                "running a Windows QA pilot first while tracking macOS loopback separately.",
                "still keeping 4 GB VRAM safety and sub-second local Qwen2.5-3B branches.",
            ],
        )

        now_ms += 1700.0
        t9_final = (
            "Switching to local faster-whisper keeps audio 100% offline at the cost of slightly "
            "higher latency and lower proper-noun recall, while keeping Qwen2.5-3B fast on 4 GB VRAM."
        )
        now_ms, _, _, _, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t9_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="negotiate_gap_boost_and_hold",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "stage_on_partner": t9_stage_partner.to_dict(),
                "seed_id": t9_sub.seed_node_id if t9_sub else "",
                "seed_type": t9_sub.seed_node_type if t9_sub else "",
                "has_active_gap": t9_sub.has_active_gap if t9_sub else False,
                "slot_anchors": list(t9_sub.slot_anchors) if t9_sub else [],
                "gap_weight_const": CHANGE_GAP_WEIGHT,
            },
        )
        print(
            f"[T{tid}] stage={stage_router.stage}({t9_stage_partner.reason}) "
            f"seed={turns[tid].extra['seed_id']} anchor0={turns[tid].extra['slot_anchors'][:1]}"
        )

        # =====================================================================
        # TURN 10: Unilateral `resolve_gap` (`bilateral_confirmed=False`, `partner_live`)
        #          MUST be rejected by confirmation gate -> gap remains active!
        # =====================================================================
        tid = 10
        now_ms += 1000.0
        stage_before = stage_router.stage
        t10_partner = (
            "What if we run a pilot on our Windows QA laptops with local faster-whisper first "
            "while macOS loopback is on your roadmap?"
        )
        _, _, t10_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t10_partner,
            speech_ms=2600.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Thế nếu bên mình chạy pilot trên laptop QA Windows với faster-whisper trước trong lúc chờ macOS thì sao?",
        )

        now_ms += 700.0
        t10_pause_raw = "A Windows QA pilot with local faster-whisper is realistic, though we should check"
        t10_clean = strip_fillers(t10_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t10_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t10_clean)
        t10_prompts = context.build_intent_branch_prompts(
            t10_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        # Queue an UNCONFIRMED partner_live resolve_gap -> MUST be skipped at TURN_END!
        context.queue_pending_graph_delta(
            {
                "source": "offline_unconfirmed_test",
                "operations": [
                    {
                        "op": "resolve_gap",
                        "node_id": boundary_node.id,
                        "node_title": boundary_node.title,
                        "node_type": "boundary",
                        "origin": "partner_live",
                        "change": "final",
                        "doc_value": "Windows WASAPI Loopback only",
                        "live_value": "Windows QA pilot (unconfirmed)",
                        "text": "Unconfirmed partner proposal",
                        "bilateral_confirmed": False,
                    }
                ],
            },
            expected_epoch=context.session_epoch,
        )
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t10_clean,
            slot_prompts=t10_prompts,
            branch_texts=[
                "whether those QA laptops have a 4 GB CUDA GPU for Qwen2.5-3B.",
                "structured topic briefs so retrieval stays clean during live calls.",
                "the exact success criteria before locking in the pilot timeline.",
            ],
        )

        now_ms += 1700.0
        t10_final = (
            "A Windows QA pilot with local faster-whisper is realistic, though we should check "
            "that those laptops have a 4 GB CUDA GPU and clean structured topic briefs."
        )
        now_ms, _, _, _, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t10_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="negotiate_unconfirmed_resolve_rejected",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "has_active_gap_still_true": context.has_active_gap(),
                "has_settled_final_still_false": not context.has_settled_final(),
                "stage_on_partner": t10_stage_partner.to_dict(),
            },
        )
        print(
            f"[T{tid}] stage={stage_router.stage} unconfirmed_resolve_blocked="
            f"{context.has_active_gap() and not context.has_settled_final()}"
        )

        # =====================================================================
        # TURN 11: Negotiation (`negotiate`) — Topic doc quality & commit log trade-off
        # =====================================================================
        tid = 11
        now_ms += 1000.0
        stage_before = stage_router.stage
        t11_partner = (
            "One more concern about boundaries: our engineers paste raw commit logs and closed "
            "backlog issues — won't that pull low-level noise mid-pitch?"
        )
        _, _, t11_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t11_partner,
            speech_ms=2800.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Một lo ngại nữa: kỹ sư bên mình hay dán raw commit log và backlog đã đóng — có bị kéo chi tiết vụn vào giữa bài nói không?",
        )

        now_ms += 700.0
        t11_pause_raw = "Yes, when a topic document mixes high-level overview with raw commit logs,"
        t11_clean = strip_fillers(t11_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t11_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t11_clean)
        t11_prompts = context.build_intent_branch_prompts(
            t11_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t11_sub = context.last_subgraph
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t11_clean,
            slot_prompts=t11_prompts,
            branch_texts=[
                "retrieval can pull low-level details mid-pitch so structured topic briefs are recommended.",
                "local 3B quantization relies strictly on the loaded topic document for clean narrative flow.",
                "we can provide a one-page topic brief template for your QA team during onboarding.",
            ],
        )

        now_ms += 1700.0
        t11_final = (
            "Yes, when a topic document mixes high-level overview with raw commit logs or closed "
            "backlog issues, retrieval can pull low-level details mid-pitch, so structured topic "
            "briefs are recommended for clean narrative flow."
        )
        now_ms, _, _, _, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t11_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="negotiate_topic_brief_boundary",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "seed_id": t11_sub.seed_node_id if t11_sub else "",
                "seed_type": t11_sub.seed_node_type if t11_sub else "",
                "stage_on_partner": t11_stage_partner.to_dict(),
            },
        )
        print(f"[T{tid}] stage={stage_router.stage} seed={turns[tid].extra['seed_id']}")

        # =====================================================================
        # TURN 12: Completely Out-of-Doc Tangent -> Pure Silence Gate
        #          (`out_of_doc=True`, `abstained=True`, 0 slot prompts)
        # =====================================================================
        tid = 12
        now_ms += 1000.0
        stage_before = stage_router.stage
        t12_tangent = "What is the weather forecast in Tokyo tomorrow and which ramen shop should I visit?"
        _, _, t12_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t12_tangent,
            speech_ms=2300.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Dự báo thời tiết Tokyo ngày mai thế nào và mình nên ăn quán ramen nào?",
        )

        # Diagnostic probe A: Proactive starter with empty spoken_prefix ("") right after off-topic Partner turn
        t12_proactive_prompts = context.build_intent_branch_prompts(
            "", num_slots=3, turn_id=tid, stage=stage_router.stage, emit_silence_event=False
        )
        t12_proactive_sub = context.last_subgraph
        t12_proactive_gate = context.last_silence_gate
        t12_proactive_trace = dict(context._graph_retriever.last_retrieval_trace or {})
        context.unfreeze_subgraph()

        # Primary Turn 12 check B: Direct pause query on the completely out-of-doc tangent
        now_ms += 600.0
        t12_spoken = "What is the weather forecast in Tokyo tomorrow and which ramen shop should I visit"
        turn_classifier.update(now_ms=now_ms, transcript=t12_spoken, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t12_spoken)
        t12_prompts = context.build_intent_branch_prompts(
            t12_spoken, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t12_sub = context.last_subgraph
        t12_gate = context.last_silence_gate
        t12_trace = dict(context._graph_retriever.last_retrieval_trace or {})

        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t12_spoken,
            slot_prompts=t12_prompts,
            branch_texts=[],
            abstained=(len(t12_prompts) == 0),
        )

        now_ms += 1700.0
        t12_final = "Haha, I have no idea about Tokyo weather or ramen shops, let's get back to Fluencieer."
        now_ms, _, _, _, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t12_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="pure_silence_gate_out_of_doc",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "tangent": t12_tangent,
                "slot_prompt_count": len(t12_prompts),
                "out_of_doc": t12_sub.out_of_doc if t12_sub else None,
                "max_cosine": t12_sub.max_cosine if t12_sub else None,
                "top_bm25": t12_sub.top_bm25 if t12_sub else None,
                "embed_backend": t12_sub.embed_backend if t12_sub else None,
                "silence_gate": t12_gate,
                "retrieval_trace": t12_trace,
                "proactive_empty_prefix_prompt_count": len(t12_proactive_prompts),
                "proactive_empty_prefix_out_of_doc": (
                    t12_proactive_sub.out_of_doc if t12_proactive_sub else None
                ),
                "proactive_empty_prefix_query": t12_proactive_trace.get("query"),
                "proactive_empty_prefix_top_bm25": (
                    t12_proactive_sub.top_bm25 if t12_proactive_sub else None
                ),
                "proactive_empty_prefix_max_cosine": (
                    t12_proactive_sub.max_cosine if t12_proactive_sub else None
                ),
                "proactive_empty_prefix_gate": t12_proactive_gate,
            },
        )
        print(
            f"[T{tid}] SILENCE_GATE prompts={len(t12_prompts)} out_of_doc={turns[tid].extra['out_of_doc']} "
            f"abstained={(t12_gate or {}).get('abstained')} cos={turns[tid].extra['max_cosine']} "
            f"bm25={turns[tid].extra['top_bm25']} backend={turns[tid].extra['embed_backend']} | "
            f"proactive_empty_prompts={len(t12_proactive_prompts)} proactive_out_of_doc={turns[tid].extra['proactive_empty_prefix_out_of_doc']}"
        )

        # =====================================================================
        # TURN 13: Extended conversation -> `build_fallback_digest()` staged mid-turn
        #          and applied atomically at `TURN_END`
        # =====================================================================
        tid = 13
        now_ms += 1000.0
        stage_before = stage_router.stage
        t13_partner = (
            "Before we finalize the Windows QA pilot, can you walk me through the Side Panel "
            "Zero-Jump layout, the Vietnamese subtitle latency, and everything visible inside "
            "the White-Box Web Inspector on port 8766? We want our QA engineers to inspect every "
            "latency waterfall, DSP turn transition, KV-cache hit rate, and GraphRAG subgraph "
            "retrieval trace during our evaluation runs."
        )
        _, _, _ = _record_partner_turn(
            turn_id=tid,
            text=t13_partner,
            speech_ms=4200.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Trước khi chốt pilot QA Windows, bạn mô tả chi tiết bố cục Zero-Jump, độ trễ phụ đề tiếng Việt và mọi thứ trong White-Box Web Inspector cổng 8766 được không?",
        )

        now_ms += 800.0
        t13_pause_raw = (
            "The Chrome Side Panel uses a fixed 2-line script box so interim STT updates never "
            "push or shake the cue cards below, and"
        )
        t13_clean = strip_fillers(t13_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t13_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t13_clean)
        t13_prompts = context.build_intent_branch_prompts(
            t13_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t13_head_before_digest = t13_prompts[0].shared_head if t13_prompts else ""

        # Stage `build_fallback_digest()` MID-TURN while user is active
        t13_batch = context.get_digest_batch()
        t13_staged = False
        t13_digest_text_staged = ""
        if t13_batch is not None:
            prev_dig, batch_turns, end_idx = t13_batch
            t13_digest_text_staged = build_fallback_digest(prev_dig, batch_turns)
            t13_staged = context.stage_pending_digest(
                t13_digest_text_staged,
                end_idx,
                expected_epoch=context.session_epoch,
                source="local_fallback",
                latency_ms=0.4,
                turn_id=tid,
            )
        t13_active_digest_mid_turn = context.active_digest
        t13_pending_mid_turn = context.has_pending_digest
        t13_head_after_stage, _ = context.build_shared_head(
            f"{t13_clean} phonetic",
            turn_id=tid,
            emit_retrieval=False,
            stage=stage_router.stage,
        )
        t13_head_intact_mid_turn = t13_head_after_stage == t13_head_before_digest

        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t13_clean,
            slot_prompts=t13_prompts,
            branch_texts=[
                "Phonetic Voice-Lock freezes the chosen branch and fades consumed words monotonically.",
                "a single batched Gemini Flash-Lite call attaches Vietnamese subtitles roughly 300ms later.",
                "the React White-Box Web Inspector on 127.0.0.1:8766 exposes waterfalls and GraphRAG graphs.",
            ],
        )

        now_ms += 2000.0
        t13_final = (
            "The Chrome Side Panel uses a fixed 2-line script box so interim STT updates never "
            "push or shake cue cards below, Phonetic Voice-Lock freezes the spoken branch and fades "
            "consumed words monotonically, a batched Gemini Flash-Lite call attaches Vietnamese "
            "subtitles about 300 milliseconds later with zero added latency to English display, and "
            "the React White-Box Web Inspector on 127.0.0.1:8766 exposes live latency waterfalls, "
            "spoken prefixes, Voice-Lock chains, DSP turn transitions, KV-cache hit rates, and "
            "interactive GraphRAG visualizations."
        )
        now_ms, _, _, t13_evicted, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t13_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        t13_active_digest_after_end = context.active_digest
        t13_pending_after_end = context.has_pending_digest
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="extended_digest_stage_and_apply",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "batch_available": t13_batch is not None,
                "batch_end_idx": t13_batch[2] if t13_batch is not None else None,
                "digest_staged": t13_staged,
                "pending_mid_turn": t13_pending_mid_turn,
                "active_digest_mid_turn": t13_active_digest_mid_turn,
                "shared_head_intact_mid_turn": t13_head_intact_mid_turn,
                "pending_after_end": t13_pending_after_end,
                "active_digest_after_end": t13_active_digest_after_end,
                "evicted_turns": t13_evicted,
                "window_tokens": context.window_tokens,
                "recent_turns_count": len(context._turns),
                "compressed_turn_count": context._compressed_turn_count,
            },
        )
        print(
            f"[T{tid}] DIGEST staged={t13_staged} mid_active={bool(t13_active_digest_mid_turn)} "
            f"post_active={bool(t13_active_digest_after_end)} head_intact={t13_head_intact_mid_turn} "
            f"evicted={t13_evicted} win_tok={context.window_tokens}"
        )

        # =====================================================================
        # TURN 14: Extended detailed exchange pushing Tier-2 `Conversation so far`
        #          OVER `window_hard_limit=900` -> triggers `memory.evicted` +
        #          keeps total prompt token budget <= 2048/slot!
        # =====================================================================
        tid = 14
        now_ms += 1000.0
        stage_before = stage_router.stage
        t14_partner = (
            "That White-Box observability covers everything our QA leads asked for. Let us also "
            "double-check the exact live demo steps and next roadmap items before we sign off: "
            "first loading a clean structured topic document in the Side Panel and verifying the "
            "extracted Knowledge Graph and grounded hotwords in the Inspector, second starting an "
            "English introduction in Google Meet and demonstrating Zero-Jump Voice-Lock plus "
            "four consecutive chained look-ahead transitions in twenty-four seconds, third inviting "
            "a challenging technical question and trade-off pushback to show WASAPI loopback capture, "
            "Vietnamese translation, and automatic StageRouter switching across Present, Q&A, and "
            "Negotiate, and finally checking how visited-fact decay and narrative-level weighting "
            "will keep chained Voice-Lock turns advancing the story without repeating spoken chunks."
        )
        t14_win_before_partner = context.window_tokens
        _, _, _ = _record_partner_turn(
            turn_id=tid,
            text=t14_partner,
            speech_ms=5200.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Khả năng quan sát White-Box đó đáp ứng đủ yêu cầu của team QA. Mình kiểm tra lại 3 bước demo và roadmap tiếp theo trước khi chốt nhé.",
        )

        now_ms += 800.0
        t14_pause_raw = (
            "Yes, the live demo follows those exact three steps and our next milestone adds"
        )
        t14_clean = strip_fillers(t14_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t14_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t14_clean)
        t14_prompts = context.build_intent_branch_prompts(
            t14_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t14_head_has_digest = (
            "Earlier Conversation Digest:" in t14_prompts[0].shared_head if t14_prompts else False
        )
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t14_clean,
            slot_prompts=t14_prompts,
            branch_texts=[
                "visited-fact decay and narrative-level weighting so chained turns never repeat spoken chunks.",
                "four consecutive Voice-Lock transitions averaging roughly 1.0 second per transition.",
                "a structured onboarding brief template so your Windows QA engineers start cleanly.",
            ],
        )

        # Long detailed user response pushing Tier-2 `window_tokens` cleanly over 900 to force eviction!
        now_ms += 2000.0
        t14_final = (
            "Yes, Step 1 loads a clean structured topic document in the Side Panel so your QA team "
            "verifies the extracted Knowledge Graph nodes, directed Fact Sub-Graph links, and grounded "
            "hotwords directly inside the White-Box Inspector on 127.0.0.1:8766. Step 2 starts an "
            "English introduction in Google Meet, triggers three intent-labeled branches after a "
            "900-millisecond pause, and demonstrates Zero-Jump Phonetic Voice-Lock chaining across "
            "four consecutive locks in twenty-four seconds with roughly 1.0 second per transition. "
            "Step 3 invites a technical question or trade-off pushback to show WASAPI loopback "
            "capture, Echo Ducking, batched Vietnamese subtitles, and automatic StageRouter transitions "
            "from Present to Q&A and Negotiate. Finally, our next engineering step adds visited-fact "
            "decay and narrative-level weighting in GraphRAG so chained Voice-Lock turns consistently "
            "advance the story without repeating already-spoken chunks, while keeping local faster-whisper "
            "and 4 GB VRAM safety intact across long meetings."
        )
        t14_evictions_before = len(event_bus.get_snapshot()["memory_evictions"])
        now_ms, _, _, t14_evicted, _ = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t14_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        # If batch is ready after Turn 14, also run a 2nd fallback digest stage for Turn 15 TURN_END
        t14_batch2 = context.get_digest_batch()
        t14_staged2 = False
        if t14_batch2 is not None:
            prev_dig2, batch_turns2, end_idx2 = t14_batch2
            dig2 = build_fallback_digest(prev_dig2, batch_turns2)
            t14_staged2 = context.stage_pending_digest(
                dig2,
                end_idx2,
                expected_epoch=context.session_epoch,
                source="local_fallback",
                latency_ms=0.5,
                turn_id=tid,
            )
        t14_evictions_after = len(event_bus.get_snapshot()["memory_evictions"])
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="extended_eviction_and_budget",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "window_tokens_before_partner": t14_win_before_partner,
                "window_tokens_after_turn_end": context.window_tokens,
                "evicted_turns_at_commit": t14_evicted,
                "total_eviction_events_delta": t14_evictions_after - t14_evictions_before,
                "total_eviction_events": t14_evictions_after,
                "shared_head_contains_digest": t14_head_has_digest,
                "second_digest_staged": t14_staged2,
                "token_budget": token_budget_by_turn[tid],
            },
        )
        print(
            f"[T{tid}] EVICTION evicted_commit={t14_evicted} evict_events={t14_evictions_after} "
            f"win_tok={context.window_tokens} total_tok={token_budget_by_turn[tid]['total']}/2048 "
            f"has_digest_in_head={t14_head_has_digest}"
        )

        # =====================================================================
        # TURN 15: Bilateral Agreement -> `resolve_gap(bilateral_confirmed=True)` ->
        #          `change: final` in Settled Ledger -> `negotiate -> close`
        # =====================================================================
        tid = 15
        now_ms += 1000.0
        stage_before = stage_router.stage
        t15_partner = (
            "Sounds good, we agree to start a two-week Windows QA pilot with local faster-whisper "
            "next Monday; let's move forward and confirm the next steps and kickoff owner."
        )
        _, _, t15_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t15_partner,
            speech_ms=3000.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Ổn đấy, bên mình đồng ý chạy pilot 2 tuần trên Windows QA với local faster-whisper từ thứ Hai tới; chốt bước tiếp theo và người phụ trách kickoff nhé.",
        )

        now_ms += 700.0
        t15_pause_raw = (
            "Agreed, we are aligned on the two-week Windows QA pilot with local faster-whisper and"
        )
        t15_clean = strip_fillers(t15_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t15_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t15_clean)
        t15_prompts = context.build_intent_branch_prompts(
            t15_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )

        # Queue bilaterally confirmed `resolve_gap` mid-turn -> applied atomically at TURN_END!
        t15_resolve_delta = {
            "source": "offline_bilateral_agreement",
            "operations": [
                {
                    "op": "resolve_gap",
                    "node_id": boundary_node.id,
                    "node_title": boundary_node.title,
                    "node_type": "boundary",
                    "origin": "user_commitment",
                    "change": "final",
                    "doc_value": "Windows WASAPI Loopback only (macOS out of scope)",
                    "live_value": "Two-week Windows QA pilot with local faster-whisper starting Monday",
                    "text": "Agreed two-week Windows QA pilot with local faster-whisper starting Monday",
                    "bilateral_confirmed": True,
                }
            ],
        }
        t15_resolve_queued = context.queue_pending_graph_delta(
            t15_resolve_delta, expected_epoch=context.session_epoch
        )
        t15_settled_mid_turn = context.has_settled_final()
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t15_clean,
            slot_prompts=t15_prompts,
            branch_texts=[
                "I will send the structured topic brief template and kickoff calendar invite today.",
                "our engineering team will own setup verification on the Windows QA laptops.",
                "we will review latency waterfalls and offline recall metrics at the end of week two.",
            ],
        )

        now_ms += 1800.0
        t15_final = (
            "Agreed, we will start the two-week Windows QA pilot with local faster-whisper next "
            "Monday, and I will send the onboarding recap and kickoff calendar invite today."
        )
        now_ms, _, _, _, t15_stage_end = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t15_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        t15_settled_ledger = context.active_settled_ledger
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="close_bilateral_resolve_gap",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "stage_on_partner": t15_stage_partner.to_dict(),
                "stage_on_end": t15_stage_end.to_dict(),
                "resolve_queued": t15_resolve_queued,
                "settled_mid_turn": t15_settled_mid_turn,
                "has_active_gap_after": context.has_active_gap(),
                "has_settled_final_after": context.has_settled_final(),
                "settled_ledger": t15_settled_ledger,
                "settled_finals": context._graph_retriever.get_settled_finals(),
            },
        )
        print(
            f"[T{tid}] stage={stage_before}->{stage_router.stage}({t15_stage_end.reason}) "
            f"active_gap={context.has_active_gap()} settled_final={context.has_settled_final()} "
            f"ledger={t15_settled_ledger!r}"
        )

        # =====================================================================
        # TURN 16: Final Close Recap (`close` stage, Settled Ledger in Tier-1) +
        #          FR-15 Zero-Retention `wipe()` verification!
        # =====================================================================
        tid = 16
        now_ms += 1000.0
        stage_before = stage_router.stage
        t16_partner = (
            "Great, let's wrap up — can you confirm the final recap and kickoff schedule for Monday?"
        )
        _, _, t16_stage_partner = _record_partner_turn(
            turn_id=tid,
            text=t16_partner,
            speech_ms=2100.0,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            event_bus=event_bus,
            recorder=recorder,
            translation_vi="Tuyệt, chốt lại nhé — bạn xác nhận bản tóm tắt cuối và lịch kickoff thứ Hai được không?",
        )

        now_ms += 700.0
        t16_pause_raw = "To recap our agreement and next steps for Monday's kickoff,"
        t16_clean = strip_fillers(t16_pause_raw)
        turn_classifier.update(now_ms=now_ms, transcript=t16_pause_raw, turn_id=tid)
        now_ms += 950.0
        turn_classifier.update(now_ms=now_ms, turn_id=tid)
        context.set_active_user_utterance(t16_clean)
        t16_prompts = context.build_intent_branch_prompts(
            t16_clean, num_slots=3, turn_id=tid, stage=stage_router.stage
        )
        t16_head = t16_prompts[0].shared_head if t16_prompts else ""
        t16_head_has_settled_ledger = "Settled Agreements:" in t16_head
        _emit_branches_generated(
            event_bus,
            recorder,
            turn_id=tid,
            stage=stage_router.stage,
            kind="pause",
            spoken_prefix=t16_clean,
            slot_prompts=t16_prompts,
            branch_texts=[
                "we agreed on the two-week Windows QA pilot using local faster-whisper.",
                "Step 1 is loading a clean structured topic brief and verifying hotwords in the Inspector.",
                "I will own the kickoff invite for Monday at 10 AM and share the template today.",
            ],
        )

        now_ms += 1700.0
        t16_final = (
            "To recap, we agreed on the two-week Windows QA pilot using local faster-whisper, "
            "starting Monday at 10 AM with a clean structured topic brief and Inspector check."
        )
        now_ms, _, _, _, t16_stage_end = _commit_user_turn_via_classifier(
            turn_id=tid,
            final_raw_text=t16_final,
            now_ms=now_ms,
            turn_classifier=turn_classifier,
            context=context,
            stage_router=stage_router,
            aligner=aligner,
            event_bus=event_bus,
            recorder=recorder,
        )
        _check_tier0_and_budget(tid)
        turns[tid] = TurnTrace(
            turn_id=tid,
            phase="close_recap_and_fr15_wipe",
            stage_before=stage_before,
            stage_after=stage_router.stage,
            extra={
                "stage_on_partner": t16_stage_partner.to_dict(),
                "stage_on_end": t16_stage_end.to_dict(),
                "slot_labels": [sp.intent_label for sp in t16_prompts],
                "shared_head_has_settled_ledger": t16_head_has_settled_ledger,
                "settled_ledger_snippet": context.active_settled_ledger,
                "action_node_ordered": next(
                    (n.ordered for n in graph.nodes if n.node_type == "action"), False
                ),
            },
        )
        print(
            f"[T{tid}] stage={stage_router.stage} labels={turns[tid].extra['slot_labels']} "
            f"settled_in_head={t16_head_has_settled_ledger}"
        )

        # Persist SessionRecorder `.txt` artifact BEFORE FR-15 wipe resets recorder!
        assert recorder.file_path is not None and recorder.file_path.is_file()
        txt_content = recorder.export_text()
        shutil.copyfile(recorder.file_path, TXT_ARTIFACT_PATH)
        assert TXT_ARTIFACT_PATH.read_text(encoding="utf-8") == txt_content

        # ---- FR-15 Zero-Retention Wipe Verification ----
        epoch_before_wipe = context.session_epoch
        tracked_buffers: list[tuple[str, bytearray]] = [
            ("summary_buf", context._summary_buf),
            ("vocab_buf", context._vocab_buf),
            ("active_digest_buf", context._active_digest_buf),
            ("active_settled_ledger_buf", context._active_settled_ledger_buf),
        ]
        if context._turns:
            tracked_buffers.append(("recent_turn_0_buf", context._turns[0].text_buf))
        if graph.nodes:
            tracked_buffers.append(("graph_node_0_title_buf", graph.nodes[0]._title_buf))
            if graph.nodes[0].facts:
                tracked_buffers.append(("graph_node_0_fact_0_buf", graph.nodes[0].facts[0]._text_buf))

        pre_wipe_nonempty = {name: len(buf) > 0 for name, buf in tracked_buffers}
        wipe_ms = context.wipe()
        turn_classifier.reset()
        stage_router.reset()
        aligner.reset_turn()
        recorder.reset()
        event_bus.wipe()
        event_bus.flush(timeout=2.0)
        event_bus.close()

        post_wipe_lengths = {name: len(buf) for name, buf in tracked_buffers}
        stale_digest_rejected = not context.stage_pending_digest(
            "- stale post-wipe digest",
            999,
            expected_epoch=epoch_before_wipe,
        )
        stale_delta_rejected = not context.queue_pending_graph_delta(
            {
                "operations": [
                    {
                        "op": "add_fact",
                        "node_id": "subject_1",
                        "text": "stale post-wipe fact",
                    }
                ]
            },
            expected_epoch=epoch_before_wipe,
        )
        bus_snap_after_wipe = event_bus.get_snapshot()

        wipe_checks = {
            "epoch_before": epoch_before_wipe,
            "epoch_after": context.session_epoch,
            "pre_wipe_nonempty": pre_wipe_nonempty,
            "post_wipe_lengths": post_wipe_lengths,
            "window_tokens": context.window_tokens,
            "full_transcript_count": context.full_transcript_count,
            "active_digest": context.active_digest,
            "active_settled_ledger": context.active_settled_ledger,
            "has_knowledge_graph": context.has_knowledge_graph,
            "graph_node_count": context.graph_node_count,
            "document_chunk_count": context.document_chunk_count,
            "vocab_terms_count": len(context.vocab_terms),
            "node_embeddings_is_none": context._graph_retriever._node_embeddings is None,
            "fact_embeddings_is_none": context._graph_retriever._fact_embeddings is None,
            "stale_digest_rejected": stale_digest_rejected,
            "stale_delta_rejected": stale_delta_rejected,
            "stage_after_reset": stage_router.stage,
            "turn_state_after_reset": turn_classifier.state.value,
            "recorder_line_count_after_reset": recorder.line_count,
            "bus_active_after_wipe": bus_snap_after_wipe["active"],
            "bus_turns_after_wipe": len(bus_snap_after_wipe["turns"]),
            "bus_graph_after_wipe": bus_snap_after_wipe["graph"],
            "bus_session_id_after_wipe": bus_snap_after_wipe["session_id"],
        }

    # Parse persisted JSONL artifact
    assert JSONL_ARTIFACT_PATH.is_file(), f"Missing JSONL artifact: {JSONL_ARTIFACT_PATH}"
    jsonl_events = [
        json.loads(line)
        for line in JSONL_ARTIFACT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    max_total_tokens = max(
        (b["total"] for b in token_budget_by_turn.values()), default=0
    )
    print(
        f"[DONE] 16 turns complete | jsonl_events={len(jsonl_events)} "
        f"txt_lines={len(txt_content.splitlines())} max_total_tok={max_total_tokens}/2048 "
        f"wipe_ms={wipe_ms}ms tier0_mismatches={tier0_mismatch_turns}"
    )

    _CACHED_RESULT = SessionRunResult(
        doc_chars=len(raw_doc),
        graph_node_count=node_count,
        graph_edge_count=initial_graph_edge_count,
        graph_node_types=initial_graph_node_types,
        embed_backend=context.graph_embed_backend,
        embed_ms=context.graph_embed_ms,
        tier0_pinned_initial=tier0_pinned_initial,
        tier0_all_identical=(len(tier0_mismatch_turns) == 0),
        tier0_mismatch_turns=tier0_mismatch_turns,
        max_total_tokens=max_total_tokens,
        token_budget_by_turn=token_budget_by_turn,
        turns=turns,
        wipe_ms=wipe_ms,
        wipe_checks=wipe_checks,
        jsonl_path=JSONL_ARTIFACT_PATH,
        txt_path=TXT_ARTIFACT_PATH,
        jsonl_events=jsonl_events,
        txt_content=txt_content,
    )
    return _CACHED_RESULT


# =============================================================================
# Strict Contract Verification Tests (one per dialogue phase — zero weakening!)
# =============================================================================


def test_01_turns_1_to_3_opening_present_voicelock_and_boundary_demotion() -> None:
    res = run_realistic_16turn_session()
    assert res.graph_node_count >= 9
    for expected_type in ("subject", "problem", "mechanism", "evidence", "boundary", "action"):
        assert expected_type in res.graph_node_types, f"Missing archetype: {expected_type}"

    t1 = res.turns[1]
    assert t1.stage_before == "present" and t1.stage_after == "present"
    assert t1.extra["tc_brief_gap"] == ("speaking", "brief_gap_hold")
    assert t1.extra["tc_pause"] == ("thinking_pause", True, "thinking_pause_trigger")
    assert t1.extra["slot_count"] == 3
    assert tuple(t1.extra["slot_labels"]) == STAGE_META["present"]["slot_labels"]
    assert t1.extra["all_slots_same_head"] is True
    assert t1.extra["shared_head_frozen_mid_turn"] is True
    assert t1.extra["seed_type"] == "subject"
    assert t1.extra["voice_lock_1"] == 1
    assert t1.extra["voice_lock_2_chained"] == 1
    assert len(t1.extra["covered_mid"]) >= 1 or len(t1.extra["covered_end"]) >= 1
    assert t1.extra["subject_mentions_before_end"] == 0
    assert t1.extra["subject_mentions_after_end"] >= 1

    t2 = res.turns[2]
    assert t2.stage_after == "present"
    assert t2.extra["seed_type"] == "problem"
    assert t2.extra["shared_head_frozen_mid_turn"] is True
    assert t2.extra["voice_lock"] == 1

    t3 = res.turns[3]
    assert t3.stage_after == "present"
    assert t3.extra["seed_type"] == "mechanism", f"Boundary should be demoted in present; got {t3.extra['seed_type']}"
    assert t3.extra["boundary_in_neighbors"] is False, (
        f"Boundary leaked into present neighbors: {t3.extra['neighbor_ids']}"
    )
    assert t3.extra["voice_lock"] == 1


def test_02_turn_4_partner_backchannel_ignored_mid_pause() -> None:
    res = run_realistic_16turn_session()
    t4 = res.turns[4]
    assert t4.extra["tc_pause_before_bc"] == ("thinking_pause", True)
    assert t4.extra["is_partner_backchannel_result"] is True, (
        f"Compound partner backchannel {t4.extra['backchannel_text']!r} was NOT recognized by "
        f"is_partner_backchannel()! tc_after_bc=({t4.extra['tc_after_bc_state']}, "
        f"reason={t4.extra['tc_after_bc_reason']}, commit={t4.extra['tc_after_bc_should_commit']}), "
        f"stage_reason={t4.extra['stage_after_bc_reason']}, "
        f"single_yeah={t4.extra['diagnostic_single_yeah_is_bc']}, uh_huh={t4.extra['diagnostic_uh_huh_is_bc']}"
    )
    assert t4.extra["tc_after_bc_should_commit"] is False, (
        f"Backchannel hijacked THINKING_PAUSE into TURN_END (reason={t4.extra['tc_after_bc_reason']})"
    )
    assert t4.extra["tc_after_bc_state"] == "thinking_pause"
    assert t4.extra["stage_after_bc"] == "present"
    assert t4.extra["stage_after_bc_changed"] is False
    assert t4.extra["stage_after_bc_reason"] == "backchannel_ignored"
    assert t4.extra["turns_added_to_context_by_bc"] == 0


def test_03_turns_5_to_7_technical_qa_dwell_retrieval_and_fact_links() -> None:
    res = run_realistic_16turn_session()

    t5 = res.turns[5]
    # Short 4-word partner question ("How fast is GraphRAG?") must hold on dwell=1 then flip to qa on dwell=2
    assert t5.extra["stage_on_partner"]["stage"] == "present"
    assert t5.extra["stage_on_partner"]["reason"] == "hysteresis_hold:qa"
    assert t5.extra["stage_on_partner"]["dwell_count"] == 1
    assert t5.extra["stage_on_pause"]["stage"] == "qa"
    assert t5.extra["stage_on_pause"]["changed"] is True
    assert t5.extra["stage_on_pause"]["dwell_count"] == 2
    assert tuple(t5.extra["slot_labels"]) == STAGE_META["qa"]["slot_labels"]
    assert t5.extra["seed_id"] in {"mechanism_4", "evidence_7"}

    t6 = res.turns[6]
    assert t6.stage_after == "qa"
    assert t6.extra["seed_type"] == "mechanism", (
        f"5-Tier KV-Cache (Mechanism) section was misclassified as {t6.extra['seed_type']!r} "
        f"(seed_id={t6.extra['seed_id']!r}) instead of 'mechanism' due to 'tier' keyword collision!"
    )
    assert t6.extra["seed_id"] == "mechanism_5", f"Expected 5-Tier KV-Cache node mechanism_5, got {t6.extra['seed_id']}"
    assert len(t6.extra["covered_f1"]) >= 1
    assert len(t6.extra["linked_anchor_ids"]) >= 1, (
        f"Expected Fact Sub-Graph outgoing links from {t6.extra['last_covered_fact_id_after_f1']} "
        f"to surface in linked_anchor_ids, got {t6.extra['linked_anchor_ids']}"
    )

    t7 = res.turns[7]
    assert t7.stage_after == "qa"
    assert t7.extra["seed_type"] == "evidence", f"Expected evidence node for VRAM benchmarks, got {t7.extra['seed_id']}({t7.extra['seed_type']})"
    assert len(t7.extra["covered_end"]) >= 1


def test_04_turns_8_to_11_negotiate_and_atomic_turn_end_graph_delta() -> None:
    res = run_realistic_16turn_session()

    t8 = res.turns[8]
    assert t8.stage_before == "qa"
    assert t8.extra["stage_on_partner"]["stage"] == "negotiate"
    assert t8.extra["stage_on_partner"]["changed"] is True
    assert tuple(t8.extra["slot_labels"]) == STAGE_META["negotiate"]["slot_labels"]
    assert t8.extra["delta_queued"] is True
    assert t8.extra["pending_count_mid_turn"] == 1
    assert t8.extra["has_gap_mid_turn"] is False, "Live Graph Delta must NOT mutate graph mid-turn!"
    assert t8.extra["shared_head_intact_mid_turn"] is True, "Queued delta broke mid-turn KV-cache shared_head!"
    assert t8.extra["has_gap_after_turn_end"] is True, "Live Graph Delta was not applied at TURN_END!"
    assert t8.extra["pending_count_after_turn_end"] == 0
    assert len(t8.extra["gap_facts_after"]) >= 1
    assert len(t8.extra["override_facts_after"]) >= 1
    assert len(t8.extra["superseded_facts_after"]) >= 1

    t9 = res.turns[9]
    assert t9.stage_after == "negotiate"
    assert t9.extra["stage_on_partner"]["reason"] == "active_gap"
    assert t9.extra["seed_type"] == "boundary"
    assert t9.extra["has_active_gap"] is True
    assert any("MacBooks" in a or "WASAPI" in a for a in t9.extra["slot_anchors"])

    t10 = res.turns[10]
    assert t10.stage_after == "negotiate"
    assert t10.extra["has_active_gap_still_true"] is True, "Unconfirmed partner_live resolve_gap bypassed confirmation gate!"
    assert t10.extra["has_settled_final_still_false"] is True

    t11 = res.turns[11]
    assert t11.stage_after == "negotiate"
    assert t11.extra["seed_type"] == "boundary"


def test_05_turn_12_pure_silence_gate_out_of_doc() -> None:
    res = run_realistic_16turn_session()
    t12 = res.turns[12]
    assert t12.extra["out_of_doc"] is True, (
        f"Pure Silence Gate FAILED on off-topic Tokyo weather/ramen tangent! "
        f"backend={t12.extra['embed_backend']} max_cosine={t12.extra['max_cosine']} "
        f"top_bm25={t12.extra['top_bm25']} gate={t12.extra['silence_gate']}"
    )
    assert t12.extra["slot_prompt_count"] == 0, (
        f"Expected 0 slot prompts on out-of-doc tangent, got {t12.extra['slot_prompt_count']}"
    )
    assert t12.extra["silence_gate"] is not None
    assert t12.extra["silence_gate"]["abstained"] is True


def test_06_turns_13_to_14_eviction_fallback_digest_and_tier0_invariance() -> None:
    res = run_realistic_16turn_session()

    t13 = res.turns[13]
    assert t13.extra["batch_available"] is True
    assert t13.extra["digest_staged"] is True
    assert t13.extra["pending_mid_turn"] is True
    assert t13.extra["active_digest_mid_turn"] == "", "Digest mutated mid-turn before TURN_END!"
    assert t13.extra["shared_head_intact_mid_turn"] is True
    assert t13.extra["pending_after_end"] is False
    assert bool(t13.extra["active_digest_after_end"]), "Staged fallback digest was not applied at TURN_END!"

    t14 = res.turns[14]
    assert t14.extra["shared_head_contains_digest"] is True
    assert t14.extra["total_eviction_events"] >= 1, (
        f"Expected Tier-2 eviction to trigger over hard limit (900 tok), got 0 eviction events; "
        f"win_tok={t14.extra['window_tokens_after_turn_end']}"
    )
    assert t14.extra["window_tokens_after_turn_end"] <= 900
    assert res.max_total_tokens <= 2048, (
        f"Prompt token budget exceeded 2048/slot ceiling: max_total_tokens={res.max_total_tokens}"
    )
    assert res.tier0_all_identical is True, (
        f"Tier-0 pinned prefix mutated on turns: {res.tier0_mismatch_turns}"
    )


def test_07_turns_15_to_16_close_bilateral_final_ledger_and_fr15_wipe() -> None:
    res = run_realistic_16turn_session()

    t15 = res.turns[15]
    assert t15.extra["resolve_queued"] is True
    assert t15.extra["settled_mid_turn"] is False
    assert t15.extra["has_active_gap_after"] is False
    assert t15.extra["has_settled_final_after"] is True
    assert "Windows QA pilot" in t15.extra["settled_ledger"]
    assert t15.stage_after == "close", f"Expected negotiate -> close on bilateral agreement, got {t15.stage_after}"

    t16 = res.turns[16]
    assert t16.stage_after == "close"
    assert tuple(t16.extra["slot_labels"]) == STAGE_META["close"]["slot_labels"]
    assert t16.extra["shared_head_has_settled_ledger"] is True
    assert t16.extra["action_node_ordered"] is True

    # FR-15 Zero-Retention Wipe assertions
    wc = res.wipe_checks
    assert wc["epoch_after"] == wc["epoch_before"] + 1
    assert all(wc["pre_wipe_nonempty"].values()), f"Expected non-empty buffers pre-wipe: {wc['pre_wipe_nonempty']}"
    assert all(v == 0 for v in wc["post_wipe_lengths"].values()), f"Non-zero buffers after wipe: {wc['post_wipe_lengths']}"
    assert wc["window_tokens"] == 0
    assert wc["full_transcript_count"] == 0
    assert wc["active_digest"] == ""
    assert wc["active_settled_ledger"] == ""
    assert wc["has_knowledge_graph"] is False
    assert wc["graph_node_count"] == 0
    assert wc["document_chunk_count"] == 0
    assert wc["vocab_terms_count"] == 0
    assert wc["node_embeddings_is_none"] is True
    assert wc["fact_embeddings_is_none"] is True
    assert wc["stale_digest_rejected"] is True
    assert wc["stale_delta_rejected"] is True
    assert wc["stage_after_reset"] == "present"
    assert wc["turn_state_after_reset"] == "turn_end"
    assert wc["recorder_line_count_after_reset"] == 0
    assert wc["bus_active_after_wipe"] is False
    assert wc["bus_turns_after_wipe"] == 0
    assert wc["bus_graph_after_wipe"] is None
    assert wc["bus_session_id_after_wipe"] == ""


def test_08_generated_jsonl_and_txt_artifacts_integrity() -> None:
    res = run_realistic_16turn_session()
    assert res.jsonl_path.is_file()
    assert res.txt_path.is_file()
    assert len(res.jsonl_events) >= 80

    event_types = {ev["type"] for ev in res.jsonl_events}
    for required_type in (
        "session.start",
        "prep.ingested",
        "graph.built",
        "hotwords.resolved",
        "turn.transition",
        "retrieval.subgraph",
        "prompt.head_defined",
        "branches.generated",
        "branch.locked",
        "fact.covered",
        "stage.changed",
        "graph.delta_applied",
        "change.transition",
        "digest.updated",
        "memory.evicted",
        "memory.snapshot",
        "session.end",
    ):
        assert required_type in event_types, f"Missing expected EventBus event type in JSONL: {required_type}"

    # Verify strict monotonic seq numbers in JSONL
    seqs = [ev["seq"] for ev in res.jsonl_events]
    assert seqs == list(range(1, len(seqs) + 1))

    # Verify SessionRecorder .txt contains opponent, translation, branches, locks, and user turns
    for marker in ("[ĐỐI PHƯƠNG]", "[DỊCH VI]", "[GỢI Ý]", "[CHỌN NHÁNH", "[BẠN NÓI]"):
        assert marker in res.txt_content, f"Missing marker {marker!r} in SessionRecorder .txt"


if __name__ == "__main__":
    run_file(globals())
