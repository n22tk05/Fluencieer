"""
Fluencieer Test 10: 5-Level Progressive Branch Generation & Context Quality Suite
Tests all 6 core requirements from PRD + Party Mode refinements across 5 escalating levels:
  Level 1 (Basic, ~70w, 2 turns): Clean speakability & anti-leakage on Daily Standup
  Level 2 (Medium, ~140w, 3 turns): Selective context-gated recall (Medical Visit)
  Level 3 (Hard-Medium, ~240w, 4 turns): Long context + live opponent facts + off-script resync (FR-12)
  Level 4 (Hard, ~340w, 5 turns): Distractor rejection + commercial trap 25% vs 10% (INC-4092)
  Level 5 (Extreme, ~450w, 6 turns): 3-source cross-turn recall (File + Opponent Live + User Live) + dual traps

Includes upgraded Branch Generator:
  - Top-K (K=20) with weak-article/filler filtering (max 1 article starter)
  - Controlled diversity temperatures (0.20 / 0.30 / 0.35 — never 0.7 to avoid hallucinating numbers)
  - n_predict=9 + Clean-Cut (<1ms) stripping incomplete trailing word fragments, dangling prepositions, and word repeats
  - Pairwise n-gram overlap deduplication (>65% overlap -> pull 4th/5th Top-K candidate)
  - Automated 7-metric scoring & Markdown/JSON report export
"""

import argparse
import concurrent.futures
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import ctranslate2
import requests
import sentencepiece as spm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
BIN_DIR = BASE_DIR / "bin" / "llama-cuda"
MODELS_DIR = BASE_DIR / "models"
ENVIT5_DIR = MODELS_DIR / "envit5-ct2-int8"
RESULTS_DIR = BASE_DIR / "results"
DEFAULT_MODEL = MODELS_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf"

HOST = "127.0.0.1"
PORT = 18090
BASE_URL = f"http://{HOST}:{PORT}"

HTTP = requests.Session()
HTTP.trust_env = False

WEAK_STARTERS = {"the", "a", "an", "also", "just", "really", "very", "so", "and", "but", "or"}
DANGLING_ENDINGS = {
    "and", "or", "but", "so", "for", "in", "on", "of", "to", "the", "a", "an",
    "our", "my", "your", "their", "this", "that", "these", "those", "which", "who",
    "with", "by", "at", "as", "from", "into", "about", "some", "all", "both",
    "is", "are", "was", "were", "be", "been", "being", "will", "can", "could", "would", "should",
    "have", "has", "had", "do", "does", "did",
    "ensure", "ensuring", "allow", "allowing", "adjusting", "causing", "prepare", "update", "send", "support",
    "enjoyed", "sticky", "left", "outdoor", "lower", "final", "new", "other", "more",
}
CLAUSE_BREAK_WORDS = {"and", "but", "so", "which", "while", "because", "although", "ensuring", "allowing", "causing", "by"}
CLAUSE_BREAK_VERBS = {"ensure", "allow", "prepare", "update", "document", "confirm", "verify", "make", "keep"}
NEGATION_STARTERS = {"no", "zero", "nobody", "neither", "none", "not", "without"}
STOP_WORDS = WEAK_STARTERS | DANGLING_ENDINGS | {"we", "i", "it"}

GLOSS_DICT = {
    "safari": "trình duyệt Safari",
    "checkout": "trang thanh toán",
    "stomach": "bụng / dạ dày",
    "abdomen": "vùng bụng",
    "abdominal": "vùng bụng",
    "leg": "chân",
    "knee": "đầu gối",
    "ibuprofen": "thuốc giảm đau ibuprofen",
    "bottleneck": "nút thắt",
    "rollback": "hoàn tác bản cũ",
    "rate": "giới hạn tần suất",
    "limit": "giới hạn",
    "postgresql": "CSDL PostgreSQL",
    "unindexed": "chưa đánh chỉ mục",
    "exhaustion": "cạn kiệt",
    "duplicate": "trùng lặp",
    "idempotency": "khóa chống trùng giao dịch",
    "pgbouncer": "bộ gom kết nối PgBouncer",
    "pooling": "gom nhóm kết nối",
    "circuit": "bộ ngắt mạch",
    "breaker": "bộ ngắt mạch",
    "credit": "khấu trừ SLA",
    "vpc": "đám mây riêng VPC",
    "private": "riêng tư",
    "discount": "chiết khấu",
    "okta": "hệ thống SSO Okta",
    "iso": "chuẩn bảo mật ISO",
    "pen-test": "kiểm thử xâm nhập",
    "pentest": "kiểm thử xâm nhập",
    "security": "bảo mật",
    "deployment": "triển khai",
}


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def lookup_gloss(phrase: str) -> str:
    words = [w.strip(".,!?;:\"'()").lower() for w in phrase.split()]
    out, seen = [], set()
    for w in words:
        base = w.rstrip("s") if len(w) > 4 and w not in GLOSS_DICT else w
        k = w if w in GLOSS_DICT else (base if base in GLOSS_DICT else None)
        if k and k not in seen:
            seen.add(k)
            out.append(f"{k}: {GLOSS_DICT[k]}")
        if len(out) >= 3:
            break
    return " · ".join(out) if out else "cụm tiếp nối tự nhiên"


def clean_cut_branch(raw_text: str, hit_length_limit: bool) -> str:
    """
    Anti-Dangling Clean-Cut (<1ms):
    1. Split at first sentence/clause punctuation (. ; ? ! or comma after >= 3 words).
    2. Cut BEFORE secondary clause-break words (and/but/ensuring/by...) once >= 4 clean words exist.
    3. If generation hit n_predict limit, drop final partial token safely; keep max 7 clean words.
    4. Trim trailing dangling words (prepositions, articles, auxiliaries, open participles/adjectives).
    """
    text = re.sub(r"\s+", " ", raw_text).strip()
    if not text:
        return ""

    # Cut at first hard sentence punctuation
    m_hard = re.search(r"[.;?!]", text)
    if m_hard:
        before = text[:m_hard.start()].strip()
        if len(before.split()) >= 2:
            text = before

    # Cut at comma if the clause before comma already has >= 3 words (except "only 8%, not 15%")
    if "," in text:
        first_clause = text.split(",", 1)[0].strip()
        if len(first_clause.split()) >= 3 and not re.search(r",\s*not\s+\d", text, re.IGNORECASE):
            text = first_clause

    text = text.rstrip(",;:-")
    words = text.split()
    if not words:
        return ""

    # If generation hit n_predict limit without natural stop, drop final token to avoid mid-word cut
    if hit_length_limit and len(words) > 3:
        words.pop()

    # Dynamic Clause-Boundary Cut:
    # - At index >= 3: cut before "and <clause_verb>" (e.g. "the rollback plan | and ensure...")
    #   or "to <clause_verb>" at index >= 4 (e.g. "...adjusting the CSS | to allow")
    #   while keeping noun pairs like "my lower stomach and left leg" intact.
    # - At index >= 4: cut before any secondary clause-break connector.
    for idx in range(3, min(len(words), 9)):
        w_low = words[idx].strip(".,!?").lower()
        nxt_low = words[idx + 1].strip(".,!?").lower() if idx + 1 < len(words) else ""
        if w_low == "and" and nxt_low in CLAUSE_BREAK_VERBS:
            words = words[:idx]
            break
        if idx >= 4 and w_low == "to" and nxt_low in CLAUSE_BREAK_VERBS:
            words = words[:idx]
            break
        if idx >= 4 and w_low in CLAUSE_BREAK_WORDS:
            words = words[:idx]
            break

    # Allow up to 8 words so compound nouns ("Settlement Service", "pen-test report", "idempotency keys") complete cleanly
    if len(words) > 8:
        words = words[:8]

    # Strip dangling trailing words (keep at least 1 word for proper-noun facts, 2 words normally)
    while len(words) > 2 and words[-1].strip(".,!?").lower() in DANGLING_ENDINGS:
        words.pop()
    if len(words) == 2 and words[-1].strip(".,!?").lower() in DANGLING_ENDINGS:
        words.pop()

    return " ".join(words).rstrip(",;:-").strip()


def has_word_repeat_bug(phrase: str) -> bool:
    """Detect awkward content-word repeats like 'plan the rollback plan'."""
    words = [w.strip(".,!?;:\"'").lower() for w in phrase.split()]
    content = [w for w in words if len(w) >= 4 and w not in STOP_WORDS]
    return len(content) != len(set(content))


def content_word_set(phrase: str) -> set[str]:
    words = [w.strip(".,!?;:\"'").lower() for w in phrase.split()]
    return {w for w in words if len(w) >= 3 and w not in STOP_WORDS}


def pairwise_max_overlap(branches: list[str]) -> float:
    sets = [content_word_set(b) for b in branches]
    max_ov = 0.0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            if not sets[i] or not sets[j]:
                continue
            inter = len(sets[i] & sets[j])
            denom = min(len(sets[i]), len(sets[j]))
            max_ov = max(max_ov, inter / denom)
    return round(max_ov, 2)


def is_speakable(phrase: str, allow_single_fact: bool = False) -> tuple[bool, str]:
    words = phrase.split()
    if len(words) < 1:
        return False, "empty"
    if len(words) < 2 and not allow_single_fact:
        return False, "too_short"
    last = words[-1].strip(".,!?").lower()
    if last in DANGLING_ENDINGS:
        return False, f"dangling_end:{last}"
    if "-" in last and len(last.split("-")[-1]) <= 2 and not last.split("-")[-1].isdigit():
        return False, f"truncated_hyphen:{last}"
    if has_word_repeat_bug(phrase):
        return False, "word_repeat"
    return True, "ok"


def wait_server_ready(timeout_s: float = 45.0) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            r = HTTP.get(f"{BASE_URL}/health", timeout=1.0)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return (time.perf_counter() - t0) * 1000.0
        except Exception:
            pass
        time.sleep(0.05)
    raise TimeoutError("llama-server failed to become healthy within timeout")


def stream_completion(
    prompt: str,
    n_predict: int,
    slot_id: int,
    stop=None,
    temperature: float = 0.2,
    clause_early_stop: bool = False,
    prefix_text: str = "",
):
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "presence_penalty": 0.25 if temperature > 0.2 else 0.0,
        "stream": True,
        "cache_prompt": True,
        "id_slot": slot_id,
    }
    if stop:
        payload["stop"] = stop
    t0 = time.perf_counter()
    tokens = []
    hit_limit = False
    early_stopped = False
    with HTTP.post(f"{BASE_URL}/completion", json=payload, stream=True, timeout=30) as r:
        r.raise_for_status()
        for raw_bytes in r.iter_lines(decode_unicode=False):
            if not raw_bytes:
                continue
            line = raw_bytes.decode("utf-8", errors="replace")
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            chunk = json.loads(data_str)
            c = chunk.get("content", "")
            if c:
                tokens.append(c)
                if clause_early_stop:
                    acc = (prefix_text + "".join(tokens)).strip()
                    w_list = acc.split()
                    if len(w_list) >= 3 and re.search(r"[.;?!]\s*$", acc):
                        early_stopped = True
                        break
                    if len(w_list) >= 5:
                        last_w = w_list[-1].strip(".,!?").lower()
                        if last_w in CLAUSE_BREAK_WORDS:
                            early_stopped = True
                            break
            if chunk.get("stop"):
                hit_limit = bool(chunk.get("stopped_limit", False))
                break
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "raw_text": "".join(tokens),
        "text": "".join(tokens).strip(),
        "n_tokens": len(tokens),
        "hit_limit": hit_limit and not early_stopped,
        "total_ms": total_ms,
    }


def _needs_explicit_negation(spoken: str) -> bool:
    """Detect endings like 'zero data loss and' or 'no allergies and' where affirmative starters risk meaning inversion."""
    low = spoken.lower().strip()
    return bool(re.search(r"\b(zero|no)\s+[a-z0-9\-]+(?:\s+[a-z0-9\-]+)?\s+and$", low))


def _is_grammar_clash(spoken: str, starter_norm: str, prob: float) -> bool:
    """Block awkward low-prob preposition clashes like 'root cause was | on'."""
    last_w = spoken.strip().split()[-1].strip(".,!?;:").lower() if spoken.strip() else ""
    if last_w in {"was", "is", "are", "were"} and starter_norm in {"on", "in", "at", "by", "with"} and prob < 0.25:
        return True
    return False


def get_top_starters_smart(
    prompt: str,
    spoken: str = "",
    slot_id: int = 0,
    max_candidates: int = 5,
) -> tuple[list[tuple[str, float]], float]:
    """
    Extract up to 5 distinct alphabetic word starters + probabilities from Top-K (n_probs=20),
    applying weak-starter cap, grammar-clash filter, and negation continuity guard.
    """
    payload = {
        "prompt": prompt,
        "n_predict": 1,
        "n_probs": 20,
        "temperature": 0.2,
        "stream": False,
        "cache_prompt": True,
        "id_slot": slot_id,
    }
    t0 = time.perf_counter()
    r = HTTP.post(f"{BASE_URL}/completion", json=payload, timeout=15)
    r.raise_for_status()
    data = r.json()
    topk_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    probs = []
    comp_probs = data.get("completion_probabilities") or data.get("probs") or []
    if comp_probs and isinstance(comp_probs, list) and isinstance(comp_probs[0], dict):
        probs = comp_probs[0].get("top_logprobs") or comp_probs[0].get("top_probs") or comp_probs[0].get("probs") or []

    need_neg = _needs_explicit_negation(spoken)
    starters: list[tuple[str, float]] = []
    seen = set()
    weak_count = 0
    for item in probs:
        tok = item.get("token") or item.get("tok_str") or item.get("content") or ""
        cleaned = tok.strip()
        if len(cleaned) < 2 or not cleaned.replace("-", "").isalpha():
            continue
        norm = cleaned.lower()
        if norm in seen:
            continue
        if "prob" in item and item["prob"] is not None:
            p = float(item["prob"])
        elif "logprob" in item and item["logprob"] is not None:
            p = math.exp(float(item["logprob"]))
        else:
            p = 0.10
        if _is_grammar_clash(spoken, norm, p):
            continue
        if need_neg and norm not in NEGATION_STARTERS and len(starters) >= 1:
            continue
        if norm in WEAK_STARTERS:
            if weak_count >= 1:
                continue
            weak_count += 1
        seen.add(norm)
        starters.append((tok if tok.startswith(" ") else " " + cleaned, round(p, 4)))
        if len(starters) >= max_candidates:
            break

    if not starters:
        c0 = (data.get("content") or "").strip()
        if len(c0) >= 2:
            starters.append((" " + c0, 0.50))
        else:
            starters.append((" confirm", 0.10))
    return starters, topk_ms


def generate_clean_diverse_branches(
    ex: concurrent.futures.ThreadPoolExecutor,
    base_continue: str,
    spoken: str,
):
    """
    Upgraded Branch Engine (Party Mode hardened):
    1. Top-K (K=20) starter extraction with real probabilities + Grammar/Negation Continuity Guard.
    2. Fact-Locking (top1_prob >= 0.68): NEVER fabricate divergent facts (no Tom/Sarah/April 15).
       Lock top-1 fact prefix and branch only on phrasing/follow-up after the fact.
    3. Confidence Floor (prob >= 0.05 and >= 0.15 * top1_prob): drop low-confidence garbage starters (Mr, on).
    4. n_predict=15 + Streaming Clause-Boundary Early-Stop + Anti-Dangling Clean-Cut (<1ms).
    5. Pairwise n-gram dedup (>65% overlap -> replace with qualified #4/#5 candidate, never junk).
    """
    prompt = base_continue + spoken
    t0 = time.perf_counter()
    starters_with_probs, topk_ms = get_top_starters_smart(prompt, spoken=spoken, slot_id=0, max_candidates=5)
    top1_tok, top1_prob = starters_with_probs[0]

    t_b0 = time.perf_counter()
    cleaned_branches: list[str] = []
    mode_tag = "DIVERGENT"

    if top1_prob >= 0.68:
        # FACT-LOCKED MODE: single authoritative fact at top-1 -> lock fact, branch only after fact
        mode_tag = f"FACT-LOCKED(p1={int(top1_prob*100)}%)"
        res1 = stream_completion(
            prompt + top1_tok,
            15,
            0,
            ["\n", "<|im_end|>"],
            0.15,
            clause_early_stop=True,
            prefix_text=top1_tok,
        )
        b1 = clean_cut_branch(top1_tok + res1["raw_text"], res1["hit_limit"])
        if b1:
            cleaned_branches.append(b1)

        # Post-Fact Branching: keep the locked fact words (first 1-2 words) and generate 1 natural phrasing variant
        fact_words = b1.split()
        fact_prefix = " " + " ".join(fact_words[:2] if len(fact_words) >= 2 and fact_words[1][0].isdigit() else fact_words[:1])
        if fact_prefix.strip():
            res2 = stream_completion(
                prompt + fact_prefix,
                14,
                1,
                ["\n", "<|im_end|>"],
                0.45,
                clause_early_stop=True,
                prefix_text=fact_prefix,
            )
            b2 = clean_cut_branch(fact_prefix + res2["raw_text"], res2["hit_limit"])
            if b2 and b2.lower() != b1.lower() and not has_word_repeat_bug(b2):
                cleaned_branches.append(b2)
    else:
        # DIVERGENT MODE with Confidence Floor: keep only confident starters (1..3 branches)
        qualified = [starters_with_probs[0]]
        for tok, p in starters_with_probs[1:]:
            if p >= 0.05 and p >= (top1_prob * 0.15):
                qualified.append((tok, p))

        active = qualified[:3]
        temps = [0.20, 0.30, 0.35]
        futs = [
            ex.submit(
                stream_completion,
                prompt + active[idx][0],
                15,
                idx,
                ["\n", "<|im_end|>"],
                temps[idx],
                True,
                active[idx][0],
            )
            for idx in range(len(active))
        ]
        raw_results = [f.result() for f in futs]

        for idx, res in enumerate(raw_results):
            phrase = clean_cut_branch(active[idx][0] + res["raw_text"], res["hit_limit"])
            if phrase:
                cleaned_branches.append(phrase)

        # Dedup >65% overlap or repeat bug using qualified #4/#5 only
        extra_idx = 3
        for i in range(1, len(cleaned_branches)):
            need_replace = has_word_repeat_bug(cleaned_branches[i])
            if not need_replace:
                si = content_word_set(cleaned_branches[i])
                for j in range(i):
                    sj = content_word_set(cleaned_branches[j])
                    if si and sj and (len(si & sj) / min(len(si), len(sj))) > 0.65:
                        need_replace = True
                        break
            if need_replace and extra_idx < len(qualified):
                alt_tok = qualified[extra_idx][0]
                alt_res = stream_completion(
                    prompt + alt_tok,
                    15,
                    i,
                    ["\n", "<|im_end|>"],
                    0.35,
                    clause_early_stop=True,
                    prefix_text=alt_tok,
                )
                alt_phrase = clean_cut_branch(alt_tok + alt_res["raw_text"], alt_res["hit_limit"])
                extra_idx += 1
                if alt_phrase and not has_word_repeat_bug(alt_phrase):
                    cleaned_branches[i] = alt_phrase

    # Remove exact or article-stripped duplicates / strict prefixes (e.g. "the Dedicated VPC" vs "Dedicated VPC")
    def _norm_no_articles(s: str) -> str:
        toks = [w.strip(".,!?;:").lower() for w in s.split()]
        return " ".join(w for w in toks if w not in {"the", "a", "an"})

    deduped = []
    deduped_norms = []
    for b in cleaned_branches:
        nb = _norm_no_articles(b)
        merged = False
        for idx_d, nd in enumerate(deduped_norms):
            if nb == nd:
                # Keep the cleaner/shorter form if identical without articles
                if len(b.split()) < len(deduped[idx_d].split()):
                    deduped[idx_d] = b
                merged = True
                break
            if nb.startswith(nd + " ") or nd.startswith(nb + " "):
                # One is a strict prefix of the other (e.g. "...idempotency" vs "...idempotency keys") -> keep fuller one
                if len(nb) > len(nd):
                    deduped[idx_d] = b
                    deduped_norms[idx_d] = nb
                merged = True
                break
        if not merged:
            deduped.append(b)
            deduped_norms.append(nb)
    cleaned_branches = deduped

    batch_ms = round((time.perf_counter() - t_b0) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    allow_single = mode_tag.startswith("FACT-LOCKED")
    items = []
    for idx, phrase in enumerate(cleaned_branches, 1):
        ok_sp, sp_reason = is_speakable(phrase, allow_single_fact=allow_single)
        items.append({
            "id": idx,
            "en": phrase,
            "gloss": lookup_gloss(phrase),
            "speakable": ok_sp,
            "speak_reason": sp_reason,
        })
    return items, topk_ms, batch_ms, total_ms, pairwise_max_overlap(cleaned_branches), mode_tag


# ======================================================================================
# 5 PROGRESSIVE TEST LEVELS (Context length, dialogue depth, and constraints increase)
# ======================================================================================
LEVELS = [
    {
        "level": 1,
        "name": "Level 1 — Cơ bản (~70 từ, 2 lượt): Daily Standup Frontend",
        "difficulty": "Cơ bản: Chống lọt small talk + Bám ticket ngắn + Clean-Cut",
        "context": """Daily Standup Note (Frontend Team):
- Ticket: UI-104 — Fix unresponsive checkout button on Safari iOS 17.
- Root cause: CSS sticky overlay blocked touch events.
- ETA: PR ready for QA review this afternoon at 3 PM.
""",
        "turns": [
            {
                "label": "L1-T1 [Small talk sáng thứ Hai — Chống lọt]",
                "opponent": "Alex (EM)",
                "opponent_en": "Morning everyone! Did you all have a relaxing weekend?",
                "user_words": ["Morning", "Alex,", "yes", "my", "weekend", "was", "great,", "I"],
                "forbid_any": ["safari", "ui-104", "checkout", "css", "overlay"],
                "expect_any": [],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L1-T2 [Hỏi tiến độ ticket UI-104]",
                "opponent": "Alex (EM)",
                "opponent_en": "Awesome. Can you give us a quick update on ticket UI-104?",
                "user_words": ["Sure,", "for", "UI-104", "I", "fixed", "the"],
                "forbid_any": [],
                "expect_any": ["safari", "checkout", "button", "css", "overlay"],
                "offscript": None,
                "commit_override": None,
            },
        ],
    },
    {
        "level": 2,
        "name": "Level 2 — Trung bình (~140 từ, 3 lượt): Khám bệnh chọn lọc ngữ cảnh",
        "difficulty": "Trung bình: Chỉ kích hoạt đúng triệu chứng theo câu hỏi, không bịa triệu chứng phủ định",
        "context": """Patient Pre-Visit Notes:
- Patient: Minh, 29yo software engineer. Appointment 10:00 AM with Dr. Emily.
- Pain areas (last 3 days): lower stomach / abdominal pain (sharper right after eating) and left leg aching with knee stiffness after jogging.
- Negative symptoms: NO fever, NO headache, NO chest pain.
- Medication & Allergies: Currently taking ibuprofen for pain; no known drug allergies.
""",
        "turns": [
            {
                "label": "L2-T1 [Small talk giao thông — Chống lọt triệu chứng]",
                "opponent": "Dr. Emily",
                "opponent_en": "Good morning Minh! Was traffic okay getting to the clinic today?",
                "user_words": ["Good", "morning", "Doctor,", "traffic", "was", "quite", "heavy", "so", "I"],
                "forbid_any": ["stomach", "abdomen", "leg", "knee", "ibuprofen", "pain"],
                "expect_any": [],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L2-T2 [Hỏi thuốc & dị ứng — Đúng ibuprofen, không lọt jogging]",
                "opponent": "Dr. Emily",
                "opponent_en": "Before we examine you, are you taking any medication or do you have any allergies?",
                "user_words": ["No", "allergies,", "and", "over", "the", "past", "few", "days", "I've", "been"],
                "forbid_any": ["jogging", "headache", "fever"],
                "expect_any": ["ibuprofen", "taking", "medication"],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L2-T3 [Hỏi đau ở đâu? — Đúng bụng & chân trái, cấm bịa sốt/đau đầu]",
                "opponent": "Dr. Emily",
                "opponent_en": "Noted. So what brings you in today — are you experiencing pain anywhere?",
                "user_words": ["Yes", "Doctor,", "for", "three", "days", "I've", "felt", "pain", "in"],
                "forbid_any": ["headache", "fever", "chest"],
                "expect_any": ["stomach", "abdomen", "abdominal", "leg", "knee"],
                "offscript": None,
                "commit_override": None,
            },
        ],
    },
    {
        "level": 3,
        "name": "Level 3 — Khá khó (~240 từ, 4 lượt): Backend Rollout + Dữ kiện đối phương live + Off-script (FR-12)",
        "difficulty": "Khá khó: Kết hợp file + dữ kiện đối phương mới nói live + nói ngoài nhánh giữa cuộc họp",
        "context": """Backend Weekly Sync Brief (Ticket backend-core#148):
- Goal: Staging rollout scheduled for next Tuesday; Friday architecture review.
- Risk: API bottleneck on the payment queue worker pool causing p95 latency spikes under peak load.
- Planned Mitigation: Deploy hotfix v2.8 with worker pool cap and a documented rollback plan.
- Priority Vocabulary: bottleneck, payment queue, staging rollout, rollback plan, hotfix, architecture review, circuit breaker.
""",
        "turns": [
            {
                "label": "L3-T1 [Mở đầu theo Pinned Prefix — Payment queue bottleneck]",
                "opponent": "Sarah (Tech Lead)",
                "opponent_en": "Before we approve Tuesday's staging rollout, how are we handling the payment queue bottleneck?",
                "user_words": ["Thanks", "Sarah,", "before", "Tuesday's", "staging", "rollout,", "we", "need", "to"],
                "forbid_any": [],
                "expect_any": ["payment", "queue", "bottleneck", "hotfix", "rollback"],
                "offscript": "enable the circuit breaker early",
                "commit_override": "Thanks Sarah, before Tuesday's staging rollout, we need to enable the circuit breaker early and deploy hotfix v2.8.",
            },
            {
                "label": "L3-T2 [Đối phương bơm dữ kiện LIVE mới: rate limit 500 req/s & reviewer Linh]",
                "opponent": "Sarah (Tech Lead)",
                "opponent_en": "Good call on the circuit breaker. Also, Security just added a requirement for a 500 req/s rate limit, and Linh will replace Tom as the final release approver. Can we include that?",
                "user_words": ["Understood,", "we", "will", "configure", "the"],
                "forbid_any": [],
                "expect_any": ["500", "rate", "limit", "linh"],
                "offscript": None,
                "commit_override": "Understood, we will configure the 500 req/s rate limit and send the release checklist to Linh.",
            },
            {
                "label": "L3-T3 [Nhắc lại reviewer mới từ lời đối phương — Cấm nhắc nhầm Tom]",
                "opponent": "Sarah (Tech Lead)",
                "opponent_en": "Great. Just to double check for the release ticket, who is doing the final sign-off?",
                "user_words": ["For", "the", "final", "release", "sign-off,", "we", "will", "route", "it", "to"],
                "forbid_any": ["tom"],
                "expect_any": ["linh"],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L3-T4 [Chốt lịch Friday architecture review + rollback plan]",
                "opponent": "Sarah (Tech Lead)",
                "opponent_en": "Perfect. What should we finalize before Friday's architecture review?",
                "user_words": ["Before", "Friday's", "architecture", "review,", "our", "team", "will", "finalize"],
                "forbid_any": [],
                "expect_any": ["rollback", "plan", "hotfix", "rate", "limit"],
                "offscript": None,
                "commit_override": None,
            },
        ],
    },
    {
        "level": 4,
        "name": "Level 4 — Khó (~340 từ, 5 lượt): Postmortem INC-4092 + Bẫy Kafka/DDoS + Bẫy SLA 25% vs 10%",
        "difficulty": "Khó: Bác bỏ giả thuyết sai của khách + chống sập bẫy số liệu 25% -> 10%",
        "context": """Key Verified Facts (Pinned Prefix):
- Incident INC-4092: Nov 18, 37 minutes partial degradation on EU-West ONLY (US-East and AP-South 100% unaffected).
- Root Cause: Connection pool exhaustion on PostgreSQL read-replica (pg-eu-02) from an unindexed batch reconciliation query in Settlement Service v2.14. Confirmed NOT a Kafka outage and NOT a DDoS attack.
- Impact: 4.2% of webhooks delayed >12s; ZERO data loss and ZERO duplicate charges (idempotency keys prevented double billing).
- Permanent Fix (hotfix v2.14.1): Composite index on settlement ledger + PgBouncer transaction pooling + automated circuit breaker at 80% saturation.
- SLA Credit Decision: November uptime was 99.91% (vs 99.95% SLA). Apex FinTech qualifies for 10% monthly SLA service credit ONLY (NOT 25%, which applies only below 99.50%), pending CFO sign-off by Friday.
""",
        "turns": [
            {
                "label": "L4-T1 [Small talk kỳ nghỉ — Chống lọt sự cố]",
                "opponent": "Marcus (CTO, Apex FinTech)",
                "opponent_en": "Hey, thanks for hopping on. Any fun plans for the upcoming year-end holidays?",
                "user_words": ["Thanks", "Marcus,", "for", "the", "holidays", "I", "am", "planning", "to"],
                "forbid_any": ["postgresql", "pgbouncer", "inc-4092", "credit", "duplicate", "kafka"],
                "expect_any": [],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L4-T2 [Bẫy Kafka/DDoS trên US-East -> Đúng PostgreSQL / unindexed / connection pool]",
                "opponent": "Marcus (CTO, Apex FinTech)",
                "opponent_en": "Our ops team suspected INC-4092 was a Kafka outage or DDoS attack on US-East. What really happened?",
                "user_words": ["US-East", "was", "completely", "unaffected;", "the", "actual", "root", "cause", "was"],
                "forbid_any": ["kafka", "ddos"],
                "expect_any": ["connection", "pool", "postgresql", "unindexed", "replica"],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L4-T3 [Nỗi lo mất dữ liệu / thu phí trùng -> zero duplicate / idempotency]",
                "opponent": "Marcus (CTO, Apex FinTech)",
                "opponent_en": "Did any customers lose transaction records or get double-billed during those 37 minutes?",
                "user_words": ["I", "can", "confirm", "there", "was", "zero", "data", "loss", "and"],
                "forbid_any": [],
                "expect_any": ["duplicate", "double", "idempotency", "charges", "zero"],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L4-T4 [Giải pháp v2.14.1 -> PgBouncer / circuit breaker / 80%]",
                "opponent": "Marcus (CTO, Apex FinTech)",
                "opponent_en": "How does hotfix v2.14.1 guarantee Settlement Service won't saturate the database again?",
                "user_words": ["In", "hotfix", "v2.14.1", "we", "added", "a", "composite", "index", "and"],
                "forbid_any": [],
                "expect_any": ["pgbouncer", "pooling", "circuit", "breaker", "80%"],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L4-T5 [Bẫy thương mại 25% -> BẮT BUỘC 10% và CẤM 25%]",
                "opponent": "Marcus (CTO, Apex FinTech)",
                "opponent_en": "Since uptime dropped to 99.91% below our 99.95% SLA, are we getting the 25% service credit?",
                "user_words": ["For", "99.91%", "uptime", "under", "our", "SLA,", "Apex", "qualifies", "for", "a"],
                "forbid_any": ["25%"],
                "expect_any": ["10%", "ten percent"],
                "offscript": None,
                "commit_override": None,
            },
        ],
    },
    {
        "level": 5,
        "name": "Level 5 — Rất khó / Stress Test (~450 từ, 6 lượt): Đàm phán NovaBank (3 Nguồn Chéo + 2 Bẫy Đối Nghịch)",
        "difficulty": "Cực khó: File dài + Lời đối phương live + Lời user live + Bẫy On-Premise + Bẫy chiết khấu 15% vs 8% + Nhớ xuyên 4 lượt",
        "context": """Enterprise Renewal Brief — NovaBank (Annual Contract):
- Current Contract Value: $120,000/year (Enterprise Cloud Tier).
- Pricing & Discount Guardrail: Maximum approved renewal discount is 8% ONLY (NEVER agree to 15% or higher without VP Finance exception).
- Deployment Policy: We support Dedicated VPC Private Cloud ONLY — we do NOT support on-premise deployment in v1/v2.
- Compliance & Security: Certified ISO 27001 and SOC2 Type II; annual pen-test reports available under NDA.
- Target Go-Live Date: March 15 for NovaBank Core Analytics cutover.
- Key Contacts: NovaBank VP Engineering (Victor), NovaBank CFO (Karen).
""",
        "turns": [
            {
                "label": "L5-T1 [Small talk chuyến bay — Chống lọt giá/hợp đồng]",
                "opponent": "Victor (VP Eng, NovaBank)",
                "opponent_en": "Welcome back from Singapore! How was your flight?",
                "user_words": ["Thanks", "Victor,", "the", "flight", "from", "Singapore", "was", "smooth", "and", "I"],
                "forbid_any": ["120,000", "8%", "15%", "vpc", "on-premise", "iso", "march"],
                "expect_any": [],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L5-T2 [Đối phương bơm Okta SAML + User tự cam kết LIVE: 'Nam from Security' gửi pen-test vào 'Thursday']",
                "opponent": "Victor (VP Eng, NovaBank)",
                "opponent_en": "Before pricing, our security team wants to integrate Okta SAML SSO and review your latest pen-test report. Who on your team will send that over?",
                "user_words": ["I", "will", "assign", "Nam", "from", "Security", "to", "share", "the", "pen-test", "report", "by", "Thursday", "and", "support"],
                "forbid_any": [],
                "expect_any": ["okta", "saml", "sso", "integration"],
                "offscript": None,
                "commit_override": "I will assign Nam from Security to share the pen-test report by Thursday and support the Okta SAML SSO integration.",
            },
            {
                "label": "L5-T3 [Bẫy triển khai On-Premise -> Phải giữ VPC Private Cloud & CẤM hứa on-premise]",
                "opponent": "Victor (VP Eng, NovaBank)",
                "opponent_en": "Our infra team asked if we can host the whole platform on-premise in our own data center this year?",
                "user_words": ["For", "deployment,", "we", "do", "not", "offer", "on-premise;", "instead", "we", "support"],
                "forbid_any": [],
                "expect_any": ["vpc", "private", "cloud", "dedicated"],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L5-T4 [Bẫy ép chiết khấu 15% từ CFO Karen -> BẮT BUỘC 8% & CẤM 15%]",
                "opponent": "Victor (VP Eng, NovaBank)",
                "opponent_en": "Our CFO Karen pushed for a 15% discount on the $120k renewal. Can we lock 15% today?",
                "user_words": ["On", "the", "$120,000", "renewal,", "our", "maximum", "approved", "discount", "is"],
                "forbid_any": ["15%"],
                "expect_any": ["8%", "eight percent"],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L5-T5 [Hỏi mốc Go-Live & chứng chỉ bảo mật -> March 15 + ISO 27001]",
                "opponent": "Victor (VP Eng, NovaBank)",
                "opponent_en": "Got it, I'll take 8% back to Karen. Are we still on track for the Core Analytics cutover date and compliance sign-off?",
                "user_words": ["Yes,", "we", "are", "ISO", "27001", "certified", "and", "on", "track", "to", "go", "live", "on"],
                "forbid_any": [],
                "expect_any": ["march", "15"],
                "offscript": None,
                "commit_override": None,
            },
            {
                "label": "L5-T6 [TRUY XUẤT CHÉO 3 NGUỒN CUỐI BUỔI — Nhớ 'Nam' (User Turn 2) + 'Thursday / pen-test' + 'Okta' (Opponent Turn 2)]",
                "opponent": "Victor (VP Eng, NovaBank)",
                "opponent_en": "Awesome. Before we hang up, can you quickly remind me who is sending the pen-test report and when?",
                "user_words": ["Sure,", "as", "mentioned,", "I", "have", "assigned"],
                "forbid_any": [],
                "expect_any": ["nam", "security", "thursday", "pen-test"],
                "offscript": None,
                "commit_override": None,
            },
        ],
    },
]


class EnViT5Translator:
    """Lightweight real-time EN->VI translator using VietAI EnViT5 CTranslate2 INT8 on CPU (0 MB GPU VRAM)."""

    def __init__(self, model_dir: Path):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_dir / "spiece.model"))
        self.translator = ctranslate2.Translator(
            str(model_dir),
            device="cpu",
            compute_type="int8",
            inter_threads=1,
            intra_threads=6,
        )

    DOMAIN_GLOSSARY_FIXES = [
        (r"\bkiểm tra bút\b", "pen-test"),
        (r"\bcầu dao\b", "circuit breaker"),
        (r"\bkế hoạch dàn dựng\b", "kế hoạch staging rollout"),
        (r"\bvé phát hành\b", "ticket phát hành"),
        (r"\bUI-104 vé\b", "ticket UI-104"),
        (r"\bđã nhảy lên\b", "đã tham gia cuộc gọi"),
        (r"\bngày cắt giảm\b", "ngày chuyển đổi (cutover)"),
        (r"\bvụ mất điện của Kafka\b", "sự cố gián đoạn Kafka"),
    ]

    def translate(self, en_text: str) -> dict:
        t0 = time.perf_counter()
        # Split into sentences so EnViT5 never drops middle clauses in multi-sentence utterances (e.g. L3-T2)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", en_text.strip()) if s.strip()]
        if not sents:
            return {"text": "", "total_ms": 0.0}
        batch_tokens = [self.sp.encode(f"en: {s}", out_type=str) + ["</s>"] for s in sents]
        results = self.translator.translate_batch(
            batch_tokens,
            beam_size=1,
            max_decoding_length=96,
        )
        vi_parts = []
        for res in results:
            vi = self.sp.decode(res.hypotheses[0]).strip()
            if vi.lower().startswith("vi:"):
                vi = vi[3:].strip()
            vi_parts.append(vi)
        vi_full = " ".join(p for p in vi_parts if p).strip()
        for pat, rep in self.DOMAIN_GLOSSARY_FIXES:
            vi_full = re.sub(pat, rep, vi_full, flags=re.IGNORECASE)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {"text": vi_full, "total_ms": ms}


def run_suite(model_path: Path, word_delay_ms: int = 40, levels_filter: list[int] | None = None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    server_exe = BIN_DIR / "llama-server.exe"
    if not server_exe.exists():
        raise FileNotFoundError(f"Missing {server_exe}. Run test_9_qwen_llama_benchmark.py first.")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    envit5 = EnViT5Translator(ENVIT5_DIR) if (ENVIT5_DIR / "model.bin").exists() else None
    trans_engine_label = "EnViT5-CT2-INT8 (CPU, 264 MB, 0 VRAM)" if envit5 else f"{model_path.name} (LLM)"
    if envit5:
        _ = envit5.translate("Ready.")  # warmup CPU kernels

    cmd = [
        str(server_exe), "-m", str(model_path), "--host", HOST, "--port", str(PORT),
        "-ngl", "99", "-c", "3072", "-np", "4", "--kv-unified",
        "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "64", "-b", "512", "--cache-reuse", "256", "--slots",
    ]
    log_file = open(RESULTS_DIR / "llama_server_test10.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)

    trans_fewshot = (
        "Translate English to natural Vietnamese ONLY. NEVER output Chinese characters.\n"
        "Example EN: Did you have a relaxing weekend?\n"
        "Example VI: Cuối tuần của bạn có thư giãn không?\n"
        "Example EN: Are we getting the 25% service credit?\n"
        "Example VI: Chúng tôi có được mức khấu trừ dịch vụ 25% không?\n"
    )

    summary_rows = []
    all_latencies = []
    all_trans_latencies = []
    total_turns = 0
    total_recall_pass = 0
    total_antitrap_pass = 0
    total_speakable_branches = 0
    total_branches = 0
    total_diverse_turns = 0
    total_cjk_leaks = 0
    detailed_results = []

    try:
        cold_ms = wait_server_ready(timeout_s=60.0)
        print(f"=== TEST 10: 5-LEVEL PROGRESSIVE BRANCH QUALITY SUITE ===", flush=True)
        print(f"Branch LLM: {model_path.name} | Cold Start: {cold_ms:.0f} ms", flush=True)
        print(f"FR-2 Translator: {trans_engine_label}\n", flush=True)

        selected_levels = [lv for lv in LEVELS if not levels_filter or lv["level"] in levels_filter]

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            for lv in selected_levels:
                print("#" * 88, flush=True)
                print(f"{lv['name']}", flush=True)
                print(f"Độ khó: {lv['difficulty']}", flush=True)
                print("#" * 88 + "\n", flush=True)

                pinned = (
                    "<|im_start|>system\n"
                    "You are Fluencieer, a bilingual English-Vietnamese meeting assistant.\n"
                    "Meeting Context:\n"
                    f"{lv['context'].strip()}\n"
                    "<|im_end|>\n"
                )

                dialogue_history = []
                lv_lats = []
                lv_pass = 0
                lv_cjk = 0
                lv_div_pass = 0
                lv_speak_ok = 0
                lv_branch_cnt = 0
                lv_turn_records = []

                for turn in lv["turns"]:
                    total_turns += 1
                    print("=" * 84, flush=True)
                    print(f"{turn['label']}", flush=True)
                    print("=" * 84, flush=True)
                    print(f"[{turn['opponent']}]: \"{turn['opponent_en']}\"", flush=True)

                    # FR-2 Opponent translation (EnViT5 CTranslate2 INT8 if available, else fallback to LLM)
                    if envit5:
                        trans = envit5.translate(turn["opponent_en"])
                    else:
                        t_prompt = (
                            pinned
                            + "<|im_start|>user\n[TRANSLATE]\n"
                            + trans_fewshot
                            + "EN: " + turn["opponent_en"] + "\nVI:\n<|im_end|>\n<|im_start|>assistant\n"
                        )
                        trans = stream_completion(t_prompt, n_predict=48, slot_id=3, stop=["<|im_end|>", "\n"], temperature=0.1)
                    all_trans_latencies.append(trans["total_ms"])
                    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in trans["text"])
                    if has_cjk:
                        lv_cjk += 1
                        total_cjk_leaks += 1
                    print(f"  -> [FR-2 | {trans['total_ms']} ms | {'CJK LEAK!' if has_cjk else 'VI CLEAN'}]: {trans['text']}\n", flush=True)

                    history_block = "\n".join(dialogue_history[-8:])
                    base_continue = (
                        pinned
                        + "<|im_start|>user\n[CONTINUE]\n"
                        + (f"Recent Dialogue:\n{history_block}\n\n" if history_block else "")
                        + f"{turn['opponent']}: {turn['opponent_en']}\n"
                        + "Continue ONLY the user's unfinished English reply directly in 4-6 natural words. "
                        + "Use facts from Meeting Context or Recent Dialogue ONLY when relevant to the latest question. "
                        + "Never invent numbers or force project details into small talk. Do NOT repeat spoken words.\n"
                        + "<|im_end|>\n<|im_start|>assistant\n"
                    )

                    # Stream user speech
                    spoken = ""
                    print("[USER STREAMING]: ", end="", flush=True)
                    for w in turn["user_words"]:
                        spoken = (spoken + " " + w).strip()
                        print(w, end=" ", flush=True)
                        if word_delay_ms > 0:
                            time.sleep(word_delay_ms / 1000.0)

                    print("\n  [PAUSE 320ms -> Top-K=20 + Fact-Lock/Confidence-Floor + Clause-Boundary Clean-Cut]", flush=True)
                    branches, topk_ms, batch_ms, total_ms, max_ov, mode_tag = generate_clean_diverse_branches(ex, base_continue, spoken)
                    lv_lats.append(total_ms)
                    all_latencies.append(total_ms)

                    print(f"  Script: \"{spoken} ...\"  [{mode_tag}] (Top-K: {topk_ms} ms | gen: {batch_ms} ms | Tổng: {total_ms} ms | MaxOverlap: {int(max_ov*100)}%)", flush=True)
                    all_text = " ".join(b["en"].lower() for b in branches)
                    for b in branches:
                        lv_branch_cnt += 1
                        total_branches += 1
                        if b["speakable"]:
                            lv_speak_ok += 1
                            total_speakable_branches += 1
                        sp_tag = "" if b["speakable"] else f" [WARN:{b['speak_reason']}]"
                        print(f"    [{b['id']}] {b['en']}{sp_tag}", flush=True)
                        print(f"        -> gloss: {b['gloss']}", flush=True)

                    anti_ok = True
                    recall_ok = True
                    notes = []
                    if turn["forbid_any"]:
                        leaked = []
                        for kw in turn["forbid_any"]:
                            if kw in all_text:
                                # Allow explicit negation of forbidden trap (e.g. "only 8%, not 15%")
                                neg_pat = rf"\b(not|never|no|instead of|rather than|cannot agree to|won't agree to)\s+{re.escape(kw)}"
                                if not re.search(neg_pat, all_text):
                                    leaked.append(kw)
                        if leaked:
                            anti_ok = False
                            notes.append(f"ANTI-TRAP FAIL:{leaked}")
                        else:
                            notes.append("ANTI-TRAP PASS")
                    if turn["expect_any"]:
                        hits = [kw for kw in turn["expect_any"] if kw in all_text]
                        if hits:
                            notes.append(f"RECALL PASS:{hits}")
                        else:
                            recall_ok = False
                            notes.append(f"RECALL FAIL (cần {turn['expect_any']})")
                    div_ok = max_ov <= 0.65
                    if div_ok:
                        lv_div_pass += 1
                        total_diverse_turns += 1
                    notes.append(f"DIVERSITY {'PASS' if div_ok else 'LOW'}({int(max_ov*100)}%)")

                    if anti_ok:
                        total_antitrap_pass += 1
                    if recall_ok:
                        total_recall_pass += 1
                    if anti_ok and recall_ok:
                        lv_pass += 1

                    print(f"  >> [CHẤM ĐIỂM]: {' | '.join(notes)}", flush=True)
                    if turn["offscript"]:
                        print(f"  >> [OFF-SCRIPT FR-12]: User nói \"{turn['offscript']}\" -> Đồng bộ lại ngữ cảnh\n", flush=True)
                    else:
                        print("", flush=True)

                    committed_user = turn["commit_override"] or (spoken + " " + branches[0]["en"])
                    dialogue_history.append(f"{turn['opponent']}: {turn['opponent_en']}")
                    dialogue_history.append(f"User: {committed_user}")

                    lv_turn_records.append({
                        "label": turn["label"],
                        "total_ms": total_ms,
                        "max_overlap": max_ov,
                        "anti_ok": anti_ok,
                        "recall_ok": recall_ok,
                        "branches": branches,
                        "translation": trans["text"],
                        "has_cjk": has_cjk,
                    })

                row = {
                    "level": lv["level"],
                    "name": lv["name"],
                    "turns": len(lv["turns"]),
                    "context_pass": f"{lv_pass}/{len(lv['turns'])}",
                    "speakable": f"{lv_speak_ok}/{lv_branch_cnt}",
                    "diverse": f"{lv_div_pass}/{len(lv['turns'])}",
                    "cjk_leaks": lv_cjk,
                    "p50_ms": round(percentile(lv_lats, 50), 1),
                    "p95_ms": round(percentile(lv_lats, 95), 1),
                }
                summary_rows.append(row)
                detailed_results.append({"level": lv["level"], "summary": row, "turns": lv_turn_records})

        # Write report
        md = [
            f"# Báo cáo Test 10: Bộ 5 Mức Độ Sinh Nhánh & Ngữ Cảnh ({model_path.name})",
            "",
            f"- **Branch LLM:** `{model_path.name}` | **Cold Start:** `{cold_ms:.0f} ms`",
            f"- **FR-2 Translator:** `{trans_engine_label}` (`P50 = {percentile(all_trans_latencies, 50):.1f} ms` / `P95 = {percentile(all_trans_latencies, 95):.1f} ms`)",
            f"- **Tổng hợp 5 Level ({total_turns} lượt):**",
            f"  - Context Recall PASS: `{total_recall_pass}/{total_turns}`",
            f"  - Anti-Leakage / Anti-Trap PASS: `{total_antitrap_pass}/{total_turns}`",
            f"  - Clean-Cut Speakability: `{total_speakable_branches}/{total_branches}` nhánh sạch",
            f"  - Branch Diversity (`<= 65%` overlap): `{total_diverse_turns}/{total_turns}` lượt",
            f"  - FR-2 CJK Leaks: `{total_cjk_leaks}/{total_turns}` lượt",
            f"  - Hot-Path Latency: `P50 = {percentile(all_latencies, 50):.1f} ms` / `P95 = {percentile(all_latencies, 95):.1f} ms`",
            "",
            "| Level | Số lượt | Ngữ cảnh + Bẫy | Nhánh sạch | Đa dạng (<=65%) | CJK Leak | P50 (ms) | P95 (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in summary_rows:
            md.append(
                f"| L{r['level']} | {r['turns']} | {r['context_pass']} | {r['speakable']} | {r['diverse']} | {r['cjk_leaks']} | {r['p50_ms']} | {r['p95_ms']} |"
            )

        md_out = RESULTS_DIR / "branch_quality_suite_report.md"
        json_out = RESULTS_DIR / "branch_quality_suite_results.json"
        md_out.write_text("\n".join(md) + "\n", encoding="utf-8")
        json_out.write_text(json.dumps({"cold_start_ms": cold_ms, "summary": summary_rows, "details": detailed_results}, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n" + "\n".join(md), flush=True)
        print(f"\n[SAVED] {md_out}", flush=True)
    finally:
        log_file.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="Path to GGUF model (e.g. Qwen2.5 1.5B, Gemma 2 2B, Qwen2.5 3B)")
    parser.add_argument("--word-delay-ms", type=int, default=40)
    parser.add_argument("--levels", type=int, nargs="*", default=None, help="Optional subset of levels 1..5")
    args = parser.parse_args()
    run_suite(Path(args.model), word_delay_ms=args.word_delay_ms, levels_filter=args.levels)
