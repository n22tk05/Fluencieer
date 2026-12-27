"""Lightweight (< 1ms CPU, 0 MB VRAM) 4-Stage Universal Meeting Auto-Router for Fluencieer v2.

Routes any cross-industry live conversation (IT, B2B Sales, Finance, HR, Consulting,
Operations) across 4 universal conversational dynamics with ZERO manual buttons:
1. `present`   — Trình bày / Giải thích (Present / Explain)
2. `qa`        — Hỏi đáp / Làm rõ (Q&A / Clarify)
3. `negotiate` — Ổn định / Đàm phán / Thỏa hiệp (Stabilize / Negotiate / Compromise)
4. `close`     — Chốt việc / Bước tiếp (Align / Close)

Design invariants:
- Pure-stdlib regex + sustained dwell window with hysteresis: short backchannels
  ("yeah", "okay", "mm-hmm", "vâng") NEVER trigger stage flips or disturb dwell counts.
- Explicitly separates **neutral price/boundary inquiry** ("How much does Pro cost?")
  -> `qa` from **price/scope pushback or objection** ("Too expensive", "Our budget is only 800k",
  or active `change:gap` from Live Knowledge Graph) -> `negotiate`.
- Supports both v2 universal node archetypes (`subject|problem|mechanism|evidence|boundary|action`)
  and legacy IT node types (`project|feature|issue|commit|metric|concept`) transparently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from app.stt.turn_classifier import is_partner_backchannel

StageName = Literal["present", "qa", "negotiate", "close"]

VALID_STAGES: tuple[StageName, ...] = ("present", "qa", "negotiate", "close")

STAGE_META: dict[str, dict[str, Any]] = {
    "present": {
        "label_vi": "Trình bày / Giải thích",
        "label_en": "Present / Explain",
        "slot_labels": ("Ý chính", "Đi sâu cơ chế", "Góc nhìn liên quan"),
    },
    "qa": {
        "label_vi": "Hỏi đáp / Làm rõ",
        "label_en": "Q&A / Clarify",
        "slot_labels": ("Trả lời trực tiếp", "Bằng chứng / Lý do", "Xác nhận nhu cầu"),
    },
    "negotiate": {
        "label_vi": "Đàm phán / Thỏa hiệp",
        "label_en": "Stabilize / Negotiate",
        "slot_labels": ("Giữ giá trị cốt lõi", "Đề xuất có điều kiện", "Thỏa hiệp an toàn"),
    },
    "close": {
        "label_vi": "Chốt việc / Bước tiếp",
        "label_en": "Align / Close",
        "slot_labels": ("Tóm tắt thống nhất", "Chốt bước tiếp", "Xác nhận lịch / Người phụ trách"),
    },
}

_LEGACY_NODE_TYPE_MAP: dict[str, str] = {
    "project": "subject",
    "feature": "mechanism",
    "issue": "problem",
    "commit": "action",
    "metric": "evidence",
    "concept": "mechanism",
}

_EXTRA_BACKCHANNELS: frozenset[str] = frozenset(
    {
        "vâng",
        "dạ",
        "ừ",
        "ờ",
        "ok anh",
        "ok em",
        "ok chị",
        "oke",
        "okey",
        "rồi",
        "hiểu rồi",
        "cool",
        "great",
        "nice",
        "fair enough",
        "makes sense",
        "i see",
        "all good",
        "understood",
    }
)

# Neutral inquiry about price / tiers / scope -> MUST stay in `qa`, NOT `negotiate`
_NEUTRAL_PRICE_INQUIRY_RE = re.compile(
    r"(?:\b(?:how\s+much|what(?:'s|\s+is|\s+are)\s+(?:the\s+)?(?:price|pricing|cost|fee|rate|tier|tiers|plan|plans|package|sla|limit|limits)"
    r"|does\s+(?:it|that|the\s+plan)\s+include|what\s+is\s+included|pricing\s+(?:model|breakdown|structure|tiers?)"
    r"|cost\s+per\s+(?:seat|user|month|year)|do\s+you\s+have\s+(?:a\s+)?(?:free|starter|enterprise|annual)\s+plan)\b"
    r"|giá\s+bao\s+nhiêu|bảng\s+giá|gói\s+nào|chi\s+phí\s+(?:như\s+thế\s+nào|ra\s+sao|là\s+bao\s+nhiêu))",
    re.IGNORECASE,
)

# Explicit objection, tension, budget constraint, or trade-off pressure -> `negotiate`
_PUSHBACK_RE = re.compile(
    r"(?:\b(?:too\s+(?:expensive|high|costly|steep|pricey|slow|long|risky|complex)"
    r"|(?:over|out\s+of|exceeds?|above|beyond)\s+(?:our\s+|the\s+)?budget"
    r"|(?:our|my)\s+budget\s+is\s+(?:only|around|max|capped|tight|limited)"
    r"|we\s+only\s+have\b"
    r"|(?:can\s+you|could\s+you|can\s+we)\s+(?:lower|reduce|cut|drop|waive|discount|match|flex)"
    r"|(?:give\s+us\s+a\s+|any\s+|better\s+)?(?:discount|better\s+rate|cheaper|lower\s+price)"
    r"|(?:competitor|other\s+vendor|another\s+vendor|currently\s+using|already\s+use)\b"
    r"|(?:doesn't|does\s+not|don't|do\s+not|won't|will\s+not|can't|cannot)\s+(?:fit|work|support|integrate|meet)"
    r"|(?:deal\s*breaker|pushback|push\s+back|not\s+feasible|hard\s+no|cannot\s+approve|won't\s+approve)"
    r"|(?:concern(?:ed)?|worried|hesitant)\s+about\s+(?:the\s+)?(?:price|cost|pricing|budget|timeline|risk|migration|security|sla)"
    r"|trade[\s\-]?off|compromise|meet\s+(?:us|in\s+the)\s+(?:halfway|middle))\b"
    r"|quá\s+đắt|cao\s+quá|vượt\s+ngân\s+sách|giảm\s+giá|chiết\s+khấu|khó\s+duyệt|không\s+hỗ\s+trợ|bên\s+khác\s+rẻ\s+hơn)",
    re.IGNORECASE,
)

# Question / clarification intent cues -> `qa`
_QUESTION_RE = re.compile(
    r"(?:\?|\b(?:what|how|why|when|where|who|which|can\s+you|could\s+you|would\s+you|"
    r"do\s+you|does\s+it|did\s+you|are\s+you|is\s+it|is\s+there|are\s+there|"
    r"tell\s+me|explain|clarify|elaborate|walk\s+me\s+through|curious\s+about|wondering\s+(?:if|how|what))\b)",
    re.IGNORECASE,
)

# Concrete agreement / commitment / close / rollout cues -> `close`
_AGREEMENT_CLOSE_RE = re.compile(
    r"(?:\b(?:let(?:'s|\s+us)\s+(?:go\s+with|move\s+forward|proceed|wrap\s+up|lock\s+(?:this|it)\s+in|finalize|kick\s+off|schedule|start|sign)"
    r"|we\s+(?:agree|agreed|are\s+aligned|can\s+move\s+forward|will\s+go\s+with|approve)"
    r"|sounds\s+good,?\s+(?:let(?:'s|\s+us)|send|we(?:'ll|\s+will)|please)"
    r"|(?:send|share|prepare)\s+(?:over\s+)?(?:the\s+)?(?:contract|proposal|quote|sow|agreement|invoice|calendar\s+invite|recap)"
    r"|(?:what\s+are\s+the\s+|confirm\s+(?:the\s+)?)?next\s+steps?"
    r"|(?:who\s+owns|owner\s+for|target\s+date|go[\s\-]?live\s+date|kick[\s\-]?off\s+(?:call|meeting|date)|onboarding\s+(?:plan|schedule|timeline))"
    r"|sign\s+off|approved\s+on\s+our\s+side|it(?:'s|\s+is)\s+a\s+deal)\b"
    r"|chốt\s+(?:nhé|nha|vậy|luôn|phương\s+án|lịch)|bước\s+tiếp\s+theo|gửi\s+hợp\s+đồng|lịch\s+triển\s+khai)",
    re.IGNORECASE,
)

_WORDS_RE = re.compile(r"[A-Za-z0-9\u00c0-\u024f\u1e00-\u1eff']+")


def normalize_node_type(node_type: str | None) -> str:
    """Normalize universal v2 and legacy IT node types into the 6 universal archetypes."""
    raw = (node_type or "").strip().lower()
    if not raw:
        return ""
    return _LEGACY_NODE_TYPE_MAP.get(raw, raw)


def _is_short_backchannel(text: str) -> bool:
    cleaned = re.sub(r"[.,!?;:\"'`~]+", " ", (text or "").lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return True
    if cleaned in _EXTRA_BACKCHANNELS:
        return True
    return is_partner_backchannel(text)


@dataclass(frozen=True, slots=True)
class StageDecision:
    stage: str
    prev_stage: str
    changed: bool
    reason: str
    dwell_count: int
    signals: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "prev_stage": self.prev_stage,
            "changed": self.changed,
            "reason": self.reason,
            "dwell_count": self.dwell_count,
            "signals": dict(self.signals),
        }


class StageRouter:
    """Sustained-dwell auto-router across the 4 universal meeting stages (< 1ms CPU)."""

    def __init__(
        self,
        *,
        initial_stage: StageName = "present",
        dwell_turns: int = 2,
        min_dwell_ms: float = 0.0,
    ) -> None:
        if initial_stage not in VALID_STAGES:
            raise ValueError(f"Invalid initial_stage: {initial_stage!r}")
        self._initial_stage: StageName = initial_stage
        self._dwell_turns: int = max(1, int(dwell_turns))
        self._min_dwell_ms: float = max(0.0, float(min_dwell_ms))

        self._stage: StageName = initial_stage
        self._candidate_stage: StageName | None = None
        self._candidate_dwell: int = 0
        self._candidate_first_ms: float | None = None
        self._stage_entered_ms: float | None = None

    @property
    def stage(self) -> StageName:
        return self._stage

    def reset(self) -> None:
        """Reset router back to initial stage on session reset / teardown."""
        self._stage = self._initial_stage
        self._candidate_stage = None
        self._candidate_dwell = 0
        self._candidate_first_ms = None
        self._stage_entered_ms = None

    def update(
        self,
        *,
        node_type: str | None = None,
        has_active_gap: bool = False,
        has_settled_final: bool = False,
        partner_text: str = "",
        user_text: str = "",
        now_ms: float | None = None,
    ) -> StageDecision:
        """Evaluate latest retrieval & utterance cues and return a hysteresis-filtered `StageDecision`."""
        prev_stage = self._stage
        norm_node = normalize_node_type(node_type)
        p_text = (partner_text or "").strip()
        u_text = (user_text or "").strip()
        combined = f"{p_text} {u_text}".strip()

        is_pushback = bool(_PUSHBACK_RE.search(p_text)) or (
            bool(u_text) and bool(_PUSHBACK_RE.search(u_text)) and norm_node == "boundary"
        )
        is_neutral_price_inquiry = bool(_NEUTRAL_PRICE_INQUIRY_RE.search(p_text)) and not is_pushback
        is_agreement = bool(_AGREEMENT_CLOSE_RE.search(combined))
        is_question = bool(_QUESTION_RE.search(p_text))
        partner_word_count = len(_WORDS_RE.findall(p_text))
        is_backchannel = (
            bool(p_text)
            and not u_text
            and _is_short_backchannel(p_text)
            and not is_pushback
            and not is_agreement
            and not is_question
            and not is_neutral_price_inquiry
        )

        base_signals: dict[str, Any] = {
            "node_type": norm_node or None,
            "has_active_gap": bool(has_active_gap),
            "has_settled_final": bool(has_settled_final),
            "is_question": is_question,
            "is_neutral_price_inquiry": is_neutral_price_inquiry,
            "is_pushback": is_pushback,
            "is_agreement": is_agreement,
            "is_backchannel": is_backchannel,
            "partner_word_count": partner_word_count,
        }

        # 1. Backchannel immunity: short acknowledgements never disturb stage or dwell state
        if is_backchannel and not has_active_gap and not has_settled_final:
            return StageDecision(
                stage=prev_stage,
                prev_stage=prev_stage,
                changed=False,
                reason="backchannel_ignored",
                dwell_count=self._candidate_dwell,
                signals={**base_signals, "candidate_stage": prev_stage, "dwell_required": self._dwell_turns},
            )

        # 2. Score / select target candidate stage + required dwell threshold
        candidate: StageName
        reason_tag: str
        required_dwell = self._dwell_turns

        if has_active_gap:
            candidate = "negotiate"
            reason_tag = "active_gap"
            required_dwell = 1
        elif is_pushback:
            candidate = "negotiate"
            reason_tag = "boundary_pushback" if norm_node == "boundary" else "partner_pushback"
            # Explicit objection on boundary or unambiguous pushback fast-tracks into negotiate
            required_dwell = 1 if (norm_node == "boundary" or partner_word_count >= 4) else self._dwell_turns
        elif has_settled_final and (norm_node == "action" or is_agreement):
            candidate = "close"
            reason_tag = "settled_final_close"
            required_dwell = 1
        elif is_agreement and (norm_node == "action" or prev_stage in {"negotiate", "qa"}):
            candidate = "close"
            reason_tag = "action_agreement_close" if norm_node == "action" else "agreement_close"
            required_dwell = 1 if norm_node == "action" else self._dwell_turns
        elif is_neutral_price_inquiry:
            candidate = "qa"
            reason_tag = "neutral_price_inquiry"
            # Stay/enter Q&A quickly from present; require dwell hysteresis when leaving negotiate
            required_dwell = 1 if prev_stage == "present" else self._dwell_turns
        elif is_question and (norm_node == "evidence" or partner_word_count >= 5):
            candidate = "qa"
            reason_tag = "evidence_question" if norm_node == "evidence" else "partner_question"
            # From present -> qa on substantive question or evidence+question; hysteresis from negotiate/close
            required_dwell = 1 if (prev_stage == "present" and (norm_node == "evidence" or partner_word_count >= 6)) else self._dwell_turns
        elif is_agreement:
            candidate = "close"
            reason_tag = "agreement_cue"
            required_dwell = self._dwell_turns
        elif has_settled_final:
            candidate = "close"
            reason_tag = "settled_final_dwell"
            required_dwell = self._dwell_turns
        elif norm_node == "action" and prev_stage in {"negotiate", "close"}:
            candidate = "close"
            reason_tag = "action_rollout_dwell"
            required_dwell = self._dwell_turns
        elif is_question:
            candidate = "qa"
            reason_tag = "short_question_dwell"
            required_dwell = self._dwell_turns
        elif norm_node == "boundary" and prev_stage == "negotiate":
            # Remain stable in negotiate while still discussing boundaries
            candidate = "negotiate"
            reason_tag = "boundary_hold_negotiate"
            required_dwell = 1
        elif norm_node == "evidence" and prev_stage == "qa":
            candidate = "qa"
            reason_tag = "evidence_hold_qa"
            required_dwell = 1
        elif norm_node in {"subject", "problem", "mechanism"}:
            candidate = "present"
            reason_tag = f"node_{norm_node}_present"
            required_dwell = self._dwell_turns
        else:
            # Ambiguous / neutral utterance with no strong stage cue: hold current stage
            candidate = prev_stage
            reason_tag = "hold_current"
            required_dwell = 1

        signals = {
            **base_signals,
            "candidate_stage": candidate,
            "dwell_required": required_dwell,
        }

        # 3. Same stage -> clear pending candidate transition and hold steady
        if candidate == prev_stage:
            self._candidate_stage = None
            self._candidate_dwell = 0
            self._candidate_first_ms = None
            return StageDecision(
                stage=prev_stage,
                prev_stage=prev_stage,
                changed=False,
                reason=reason_tag,
                dwell_count=0,
                signals=signals,
            )

        # 4. Sustained dwell window + optional time hysteresis
        if self._candidate_stage == candidate:
            self._candidate_dwell += 1
        else:
            self._candidate_stage = candidate
            self._candidate_dwell = 1
            self._candidate_first_ms = now_ms

        dwell_time_ok = True
        if (
            self._min_dwell_ms > 0.0
            and required_dwell > 1
            and now_ms is not None
            and self._candidate_first_ms is not None
        ):
            dwell_time_ok = (now_ms - self._candidate_first_ms) >= self._min_dwell_ms

        if self._candidate_dwell >= required_dwell and dwell_time_ok:
            final_dwell = self._candidate_dwell
            self._stage = candidate
            self._candidate_stage = None
            self._candidate_dwell = 0
            self._candidate_first_ms = None
            self._stage_entered_ms = now_ms
            return StageDecision(
                stage=candidate,
                prev_stage=prev_stage,
                changed=True,
                reason=reason_tag,
                dwell_count=final_dwell,
                signals=signals,
            )

        return StageDecision(
            stage=prev_stage,
            prev_stage=prev_stage,
            changed=False,
            reason=f"hysteresis_hold:{candidate}",
            dwell_count=self._candidate_dwell,
            signals=signals,
        )
