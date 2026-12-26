"""Unit tests for GlossTrie (< 5ms, no IPA) and 5-layer clean_cut guards (FR-7)."""

from __future__ import annotations

import time
from pathlib import Path

from _runner import run_file

from app.llm.clean_cut import (
    clean_complete_sentence,
    clean_cut_branch,
    contains_cjk,
    dedup_article_stripped,
    is_grammar_clash,
    is_speakable,
    needs_explicit_negation,
)
from app.llm.gloss_trie import GlossTrie


def test_gloss_trie_collocations_stemmer_overlay_and_speed() -> None:
    core_path = Path(__file__).resolve().parents[1] / "assets" / "en_vi_gloss_core.json"
    trie = GlossTrie.from_json_file(core_path)
    trie.update_overlay({"canary rollout": "triển khai thử nghiệm từng phần"})

    t0 = time.perf_counter()
    for _ in range(100):
        g1 = trie.lookup("adding circuit breakers and idempotency keys")
        g2 = trie.lookup("starting a canary rollout on dedicated VPC")
    per_call_ms = ((time.perf_counter() - t0) * 1000.0) / 200.0

    assert per_call_ms < 5.0
    assert "circuit breaker:" in g1
    assert "idempotency key:" in g1
    assert "canary rollout:" in g2
    assert "dedicated vpc:" in g2
    # Strictly no IPA slashes
    assert "/" not in g2.replace("bật/tắt", "")


def test_clean_cut_strips_unmatched_parens_dangling_verbs_and_cjk() -> None:
    # Unmatched open parenthesis cosmetic fix
    assert clean_cut_branch("failover to replica (pg-eu-02", hit_length_limit=False) == "failover to replica"
    # Expanded DANGLING_ENDINGS ('consider', 'allow')
    assert clean_cut_branch("we should review the rollback plan and consider", hit_length_limit=False) == "we should review the rollback plan"
    assert clean_cut_branch("adjusting the CSS to allow", hit_length_limit=False) == "adjusting the CSS"
    # CJK leak and meta-prompt leakage rejected completely
    assert contains_cjk("the 部署 plan") is True
    assert clean_cut_branch("the 部署 plan", hit_length_limit=False) == ""
    assert (
        clean_cut_branch("sentence you've provided and continue it naturally", hit_length_limit=False)
        == ""
    )

    ok, reason = is_speakable("unresponsive checkout button")
    assert ok is True and reason == "ok"
    ok_dt, reason_dt = is_speakable("The commits were made on 2026-1")
    assert ok_dt is False and reason_dt == "truncated_date:2026-1"


def test_article_stripped_dedup_and_grammar_negation_guards() -> None:
    deduped = dedup_article_stripped(
        ["the Dedicated VPC", "Dedicated VPC", "adding idempotency", "adding idempotency keys"]
    )
    assert deduped == ["Dedicated VPC", "adding idempotency keys"]

    # Near-duplicate twin branches (`into` vs `to`) collapse to 1 crisp branch
    twins = dedup_article_stripped(
        [
            "suite into plain Python scripts with temporal coverage",
            "suite to plain Python scripts with temporal coverage",
        ]
    )
    assert twins == ["suite into plain Python scripts with temporal coverage"]

    assert is_grammar_clash("The root cause was", "on", 0.12) is True
    assert is_grammar_clash("The root cause was", "unindexed", 0.40) is False
    assert needs_explicit_negation("We confirmed zero data loss and") is True
    assert needs_explicit_negation("We updated the rollout plan and") is False


def test_clean_complete_sentence_keeps_first_sentence_and_strips_noise() -> None:
    assert (
        clean_complete_sentence(
            "Me: Fluencieer runs locally on RTX 3050. Second sentence ignored.",
            hit_length_limit=False,
        )
        == "Fluencieer runs locally on RTX 3050."
    )
    assert (
        clean_complete_sentence("We improved retrieval because", hit_length_limit=True)
        == "We improved retrieval."
    )
    assert (
        clean_complete_sentence("We improved the search speed because", hit_length_limit=True)
        == "We improved the search speed."
    )
    assert clean_complete_sentence("the 部署 plan today.", hit_length_limit=False) == ""
    assert (
        clean_complete_sentence(
            "sentence you've provided and continue it naturally",
            hit_length_limit=False,
        )
        == ""
    )


def test_clean_complete_sentence_two_sentence_thought_and_cutoff_fallback() -> None:
    two_sent = "We run Qwen2.5 locally on RTX 3050. It keeps P50 latency under 180ms with zero cloud leaks."
    # Default max_sentences=1 splits cleanly after RTX 3050.
    assert (
        clean_complete_sentence(two_sent, hit_length_limit=False)
        == "We run Qwen2.5 locally on RTX 3050."
    )
    # Step 4 mode (max_words=26, max_sentences=2) preserves both short natural sentences
    assert (
        clean_complete_sentence(two_sent, hit_length_limit=False, max_words=26, max_sentences=2)
        == two_sent
    )
    # Cutoff mid-sentence #2 when hitting n_predict limit falls back cleanly to complete sentence #1
    cutoff = "We tuned PgBouncer pool size to 60. This prevents connection spikes during"
    assert (
        clean_complete_sentence(cutoff, hit_length_limit=True, max_words=26, max_sentences=2)
        == "We tuned PgBouncer pool size to 60."
    )


if __name__ == "__main__":
    run_file(globals())
