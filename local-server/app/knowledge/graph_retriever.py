"""Step 3 GraphRAG 1-Hop Retrieval, Phase-2 Live Delta Merge & Fact-Level Coverage Tracker (`0 MB VRAM`, `FR-15`).

Pre-embeds all `GraphNode` and `FactItem` texts pre-meeting via CPU ONNX
(`LocalSemanticEmbedder`, gracefully degrading to BM25-only offline). During a live meeting:
- Selects a `seed_node` using hybrid `0.70 * cosine + 0.30 * norm_bm25` plus Phase-2 live
  `change` weighting (`gap` highest priority, `override` boosts new & demotes superseded old,
  `final` low active weight & exposed as settled ledger), with sticky-topic inertia on short
  transitions (`< 2` content words).
- Computes per-slot grounded anchor candidates (`slot_anchors`) and a Pure Silence Gate signal
  (`out_of_doc`, `confidence`, `max_cosine`, `used_topic_inertia`).
- Serializes a plain, natural compact subgraph (`<= 150` tokens default, zero robotic
  `Related (feature) —` labels) shared across all 3 GPU slots.
- Supports atomic Phase-2 live graph mutation strictly at `TURN_END` via `queue_pending_delta()`
  + `apply_pending_delta()`, enforcing bilateral confirmation before `change:gap -> change:final`.
- Marks facts covered in `< 2ms` via lexical containment or single-query cosine, bumping
  `GraphNode.mention_count` ONLY at `TURN_END`.
- Zero-fills all numpy embedding arrays (`arr.fill(0.0)`) and wipes `KnowledgeGraph` on `wipe()` (`FR-15`).
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.knowledge.knowledge_graph import (
    FactItem,
    GraphEdge,
    GraphNode,
    KnowledgeGraph,
    normalize_change_tag,
    normalize_edge_rel,
    normalize_node_type,
    normalize_origin,
)
from app.knowledge.semantic_embedder import EmbedderProtocol, LocalSemanticEmbedder
from app.stt.turn_classifier import strip_fillers

SemanticEmbedder = EmbedderProtocol

EDGE_PRIORITY: dict[str, float] = {
    "solves": 1.00,
    "proves": 0.95,
    "justified_by": 0.92,
    "trade_off": 0.90,
    "uses": 0.85,
    "alternative_to": 0.80,
    "next_step": 0.78,
    # Back-compat fallbacks for legacy edge labels
    "has_feature": 0.85,
    "implements": 0.85,
    "fixes": 1.00,
    "blocks": 0.90,
    "part_of": 0.75,
    "related_to": 0.65,
    "modified_by": 0.50,
}

RELEVANCE_FLOOR: float = 0.32
FACT_COSINE_THRESHOLD: float = 0.72
FACT_LEXICAL_MIN_OVERLAP: int = 3
FACT_LEXICAL_CONTAINMENT: float = 0.55
MIN_MARK_COVERED_WORDS: int = 4

# Pure Silence Gate calibration thresholds (per locked brainstorm-intent.md contract)
SILENCE_COSINE_THRESHOLD: float = 0.34
SILENCE_BM25_RAW_THRESHOLD: float = 1.20
SILENCE_BM25_ONLY_THRESHOLD: float = 0.85
DEFAULT_SUBGRAPH_MAX_TOKENS: int = 150

# Phase-2 live `change` multiplicative weighting (gap highest, override boosts new & demotes old, final low)
CHANGE_GAP_WEIGHT: float = 1.60
CHANGE_OVERRIDE_NEW_WEIGHT: float = 1.35
CHANGE_OVERRIDE_OLD_WEIGHT: float = 0.25
CHANGE_FINAL_WEIGHT: float = 0.30

# Narrative-level weighting: keep `boundary` caveats out of early `present` pitches
# unless explicitly queried or carrying an active negotiation `gap`.
PRESENT_BOUNDARY_SEED_WEIGHT: float = 0.65
PRESENT_BOUNDARY_NEIGHBOR_WEIGHT: float = 0.55

_NODE_TYPE_STARTER_RANK: dict[str, int] = {
    "subject": 0,
    "problem": 1,
    "mechanism": 2,
    "evidence": 3,
    "boundary": 4,
    "action": 5,
    # Legacy fallbacks
    "project": 0,
    "issue": 1,
    "feature": 2,
    "concept": 0,
    "metric": 3,
    "commit": 5,
}

_TERM_RE = re.compile(r"[a-z0-9][a-z0-9\-_/.']{1,30}")
_NORM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_COMPOUND_NUM_RE = re.compile(
    r"\b(phase|issue|bug|pr|ticket|sprint|step|tier|part|milestone|m)[\s\-_#]+(\d{1,4})\b",
    re.IGNORECASE,
)
_REF_ID_RE = re.compile(r"(?:#|bug\s*#?|issue\s*#?|pr\s*#?|ticket\s*#?)(\d{1,6})\b", re.IGNORECASE)

_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
        "could", "should", "about", "there", "their", "which", "when", "where", "what",
        "were", "been", "being", "into", "onto", "also", "just", "very", "more", "some",
        "than", "then", "them", "they", "your", "ours", "only", "both", "each", "other",
        "here", "does", "done", "make", "need", "want", "please", "thanks", "hello",
        "okay", "yeah", "yes", "well", "like", "know", "think", "talk", "let", "lets",
        "our", "are", "was", "not", "can", "you", "all", "but", "how", "why", "who",
        "now", "basically", "actually", "really", "going", "gonna", "said",
        "introduce", "explain", "tell", "show", "look", "start", "next", "first",
        # Common 2-char English stopwords (prevents Pure Silence Gate BM25 false passes)
        "is", "in", "of", "to", "on", "at", "by", "as", "or", "an", "be", "do",
        "go", "it", "my", "no", "so", "up", "us", "we", "he", "me", "am", "if",
    }
)


def _norm_key(text: str) -> str:
    return " ".join(_NORM_TOKEN_RE.findall(text.lower()))


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    return max(int(len(text.split()) * 1.35), int(len(text) / 3.8), 1)


def _content_tokens(text: str) -> set[str]:
    return {
        t
        for t in _NORM_TOKEN_RE.findall(text.lower())
        if len(t) >= 3 and t not in _STOP_WORDS
    }


def _extract_bm25_terms(text: str) -> list[str]:
    lowered = text.lower()
    terms = [
        t.strip(".-_/'")
        for t in _TERM_RE.findall(lowered)
        if len(t.strip(".-_/'")) >= 2 and t.strip(".-_/'") not in _STOP_WORDS
    ]
    for prefix, num in _COMPOUND_NUM_RE.findall(lowered):
        canonical = f"{prefix}-{num}"
        terms.append(canonical)
        terms.append(canonical)
    for num in _REF_ID_RE.findall(lowered):
        ref_tok = f"ref-{num}"
        terms.append(ref_tok)
        terms.append(ref_tok)
    return terms


def _clean_spoken_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" -*•\t")


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-8 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return arr / norms


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if _est_tokens(text) <= max_tokens:
        return text
    lines = text.splitlines()
    kept: list[str] = []
    for line in lines:
        candidate = "\n".join(kept + [line])
        if _est_tokens(candidate) <= max_tokens:
            kept.append(line)
            continue
        words = line.split()
        partial: list[str] = []
        for word in words:
            trial_line = " ".join(partial + [word])
            trial = "\n".join(kept + [trial_line])
            if _est_tokens(trial) > max_tokens:
                break
            partial.append(word)
        if partial:
            kept.append(" ".join(partial).rstrip(",;:-"))
        break
    return "\n".join(kept)


def _node_change_multiplier(node: GraphNode) -> float:
    """Phase-2 live change multiplier: gap=1.60x, override=1.35x, superseded=0.25x, final=0.30x."""
    if node.has_active_gap():
        return CHANGE_GAP_WEIGHT
    has_override = node.change == "override" or any(
        f.change == "override" and not f.superseded for f in node.facts
    )
    if has_override:
        return CHANGE_OVERRIDE_NEW_WEIGHT
    if node.facts and all(f.superseded for f in node.facts):
        return CHANGE_OVERRIDE_OLD_WEIGHT
    if node.change == "final" or (
        node.facts and all(f.change == "final" or f.superseded for f in node.facts)
    ):
        return CHANGE_FINAL_WEIGHT
    return 1.0


@dataclass(frozen=True, slots=True)
class RetrievedSubgraph:
    """Compact 1-hop GraphRAG subgraph shared across all 3 GPU slots inside `shared_head`."""

    seed_node_id: str
    seed_title: str
    neighbor_ids: list[str]
    formatted: str
    seed_unsaid_fact: str
    neighbor_hints: list[str]
    active_terms: list[str]
    source_labels: list[str]
    seed_node_type: str = "subject"
    slot_anchors: list[str] = field(default_factory=list)
    max_cosine: float = 0.0
    max_relevance: float = 0.0
    top_bm25: float = 0.0
    embed_backend: str = "bm25_only"
    used_topic_inertia: bool = False
    out_of_doc: bool = False
    confidence: float = 0.0
    has_active_gap: bool = False
    has_settled_final: bool = False
    active_gap_pairs: list[dict[str, str]] = field(default_factory=list)


class GraphRetriever:
    """In-memory Hybrid Semantic (CPU ONNX) + BM25 1-hop GraphRAG retriever with Phase-2 live delta queue."""

    def __init__(
        self,
        embedder: SemanticEmbedder | None = None,
        *,
        event_bus: Any | None = None,
    ) -> None:
        self._embedder: EmbedderProtocol = embedder if embedder is not None else LocalSemanticEmbedder()
        self._event_bus = event_bus
        self._graph: KnowledgeGraph | None = None
        self._nodes: list[GraphNode] = []
        self._node_idx_by_id: dict[str, int] = {}
        self._node_tfs: list[Counter[str]] = []
        self._node_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 1.0
        self._node_embeddings: np.ndarray | None = None
        self._fact_embeddings: np.ndarray | None = None
        self._fact_refs: list[tuple[int, int, FactItem]] = []
        self._fact_by_id: dict[str, tuple[GraphNode, FactItem]] = {}
        self._fact_content_tokens: list[set[str]] = []
        self._node_title_tokens: list[set[str]] = []
        self._turn_matched_nodes: set[int] = set()
        self._last_covered_fact_id: str = ""
        self._pending_deltas: list[dict[str, Any]] = []
        self.last_embed_ms: float = 0.0
        self.last_embed_backend: str = "bm25_only"
        self.last_retrieval_trace: dict[str, Any] | None = None

    def set_event_bus(self, event_bus: Any | None) -> None:
        self._event_bus = event_bus

    @property
    def graph(self) -> KnowledgeGraph | None:
        return self._graph

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def has_graph(self) -> bool:
        return self._graph is not None and len(self._nodes) > 0

    @property
    def has_pending_delta(self) -> bool:
        return bool(self._pending_deltas)

    @property
    def pending_delta_count(self) -> int:
        return len(self._pending_deltas)

    @property
    def last_covered_fact_id(self) -> str:
        return self._last_covered_fact_id

    def has_active_gap(self) -> bool:
        return self._graph.has_active_gap() if self._graph is not None else False

    def has_settled_final(self) -> bool:
        return self._graph.has_settled_final() if self._graph is not None else False

    def get_settled_finals(self) -> list[dict[str, str]]:
        """Expose settled `change:final` ledger entries for Tier-1 Digest & Stage 4 Close."""
        return self._graph.settled_finals() if self._graph is not None else []

    def get_settled_ledger(self, max_tokens: int = 80) -> str:
        """Render a compact natural bullet block of settled `change:final` agreements for Tier 1."""
        finals = self.get_settled_finals()
        if not finals:
            return ""
        lines: list[str] = []
        for entry in finals:
            txt = _clean_spoken_line(entry.get("text") or entry.get("live_value") or "")
            title = _clean_spoken_line(entry.get("title") or "")
            if not txt:
                continue
            line = f"- {title}: {txt}" if title and title.lower() not in txt.lower() else f"- {txt}"
            lines.append(line)
        return _truncate_to_tokens("\n".join(lines), max_tokens)

    def get_graph_summary_for_delta(self, max_chars: int = 1600) -> str:
        """Compact graph directory for `RunningDigestBuilder` Phase-2 delta extraction."""
        if self._graph is None:
            return ""
        return self._graph.compact_summary_for_delta(max_chars=max_chars)

    def _clear_index_only(self) -> None:
        if self._node_embeddings is not None:
            self._node_embeddings.fill(0.0)
            self._node_embeddings = None
        if self._fact_embeddings is not None:
            self._fact_embeddings.fill(0.0)
            self._fact_embeddings = None
        self._nodes.clear()
        self._node_idx_by_id.clear()
        self._node_tfs.clear()
        self._node_lens.clear()
        self._df.clear()
        self._avg_len = 1.0
        self._fact_refs.clear()
        self._fact_by_id.clear()
        self._fact_content_tokens.clear()
        self._node_title_tokens.clear()
        self._turn_matched_nodes.clear()

    def _rebuild_index(self) -> int:
        """Rebuild BM25 & CPU ONNX embedding indices in-place over `self._graph` (preserving coverage)."""
        self._clear_index_only()
        graph = self._graph
        if graph is None or not graph.nodes:
            return 0

        self._nodes = list(graph.nodes)
        node_embed_texts: list[str] = []
        fact_embed_texts: list[str] = []

        for node_idx, node in enumerate(self._nodes):
            self._node_idx_by_id[node.id] = node_idx
            title = node.title
            summary = node.summary
            active_fact_texts = [
                f.format_natural() for f in node.facts if f.text.strip() and not f.superseded
            ]

            tf: Counter[str] = Counter()
            for tok in _extract_bm25_terms(f"{summary} {' '.join(active_fact_texts)}"):
                tf[tok] += 1
            for tok in _extract_bm25_terms(
                f"{title} {node.source_ref} {node.doc_value} {node.live_value} {' '.join(node.terms)}"
            ):
                tf[tok] += 2
            self._node_tfs.append(tf)
            self._node_lens.append(max(1, sum(tf.values())))
            for term in tf:
                self._df[term] += 1

            self._node_title_tokens.append(_content_tokens(f"{title} {summary}"))

            embed_blob = ". ".join(p for p in [title, summary, *active_fact_texts] if p and p.strip())
            node_embed_texts.append(embed_blob or node.id)

            for fact_local_idx, fact in enumerate(node.facts):
                if fact.id:
                    self._fact_by_id[fact.id] = (node, fact)
                ft = fact.format_natural().strip()
                if not ft or fact.superseded:
                    continue
                self._fact_refs.append((node_idx, fact_local_idx, fact))
                self._fact_content_tokens.append(_content_tokens(ft))
                fact_embed_texts.append(ft)

        if self._node_lens:
            self._avg_len = max(1.0, sum(self._node_lens) / float(len(self._node_lens)))

        t_embed = time.perf_counter()
        if node_embed_texts:
            node_mat = self._embedder.embed_texts(node_embed_texts)
            if node_mat is not None and node_mat.ndim == 2 and node_mat.shape[0] == len(self._nodes):
                self._node_embeddings = _l2_normalize(node_mat)

        if fact_embed_texts:
            fact_mat = self._embedder.embed_texts(fact_embed_texts)
            if fact_mat is not None and fact_mat.ndim == 2 and fact_mat.shape[0] == len(self._fact_refs):
                self._fact_embeddings = _l2_normalize(fact_mat)

        self.last_embed_ms = round((time.perf_counter() - t_embed) * 1000.0, 2)
        self.last_embed_backend = (
            "onnx_bge_small" if self._node_embeddings is not None else "bm25_only"
        )
        return len(self._nodes)

    def ingest(self, graph: KnowledgeGraph) -> int:
        """Index and pre-embed all nodes and facts from `graph` ONCE pre-meeting."""
        prev_graph = self._graph
        self._pending_deltas.clear()
        self._last_covered_fact_id = ""
        self._clear_index_only()
        if prev_graph is not None and prev_graph is not graph:
            prev_graph.wipe()

        self._graph = graph
        return self._rebuild_index()

    def queue_pending_delta(
        self,
        delta: dict[str, Any] | None,
        *,
        expected_epoch: int | None = None,
    ) -> bool:
        """Queue a Phase-2 live graph delta to be merged atomically ONLY at `TURN_END`."""
        if not isinstance(delta, dict):
            return False
        ops = delta.get("operations")
        if not isinstance(ops, list) or not ops:
            return False
        entry = dict(delta)
        if expected_epoch is not None:
            entry["session_epoch"] = expected_epoch
        self._pending_deltas.append(entry)
        return True

    def apply_pending_delta(
        self,
        *,
        turn_id: int | None = None,
        current_epoch: int | None = None,
        applied_at_turn_end: bool = True,
    ) -> dict[str, Any]:
        """Atomically merge all queued `pending_graph_delta` batches into the live graph (call ONLY at `TURN_END`).

        Enforces bilateral confirmation or `user_commitment` before transitioning `change:gap -> change:final`.
        Re-indexes CPU BM25/ONNX embeddings (`0 MB VRAM`) and emits `graph.delta_applied` +
        `change.transition` events via `event_bus` when attached.
        """
        if not self._pending_deltas:
            return {
                "applied": False,
                "turn_id": turn_id,
                "session_epoch": current_epoch,
                "source": "none",
                "added_nodes": [],
                "updated_nodes": [],
                "added_facts": 0,
                "changes_count": 0,
                "applied_at_turn_end": bool(applied_at_turn_end),
                "operations_applied": 0,
                "change_transitions": [],
                "skipped_unconfirmed_finals": 0,
                "graph": None,
            }

        batches = list(self._pending_deltas)
        self._pending_deltas.clear()

        if self._graph is None:
            self._graph = KnowledgeGraph(builder="live_delta")

        ops_applied = 0
        added_nodes: list[str] = []
        updated_nodes: list[str] = []
        updated_nodes_set: set[str] = set()
        added_facts = 0
        change_transitions: list[dict[str, Any]] = []
        skipped_unconfirmed = 0
        last_source = "gemini"

        def _mark_updated(nid: str) -> None:
            if nid and nid not in updated_nodes_set and nid not in added_nodes:
                updated_nodes_set.add(nid)
                updated_nodes.append(nid)

        def _next_fact_id(node: GraphNode) -> str:
            used = {f.id for f in node.facts if f.id}
            idx = len(node.facts) + 1
            while f"{node.id}_f{idx}" in used:
                idx += 1
            return f"{node.id}_f{idx}"

        for batch in batches:
            batch_epoch = batch.get("session_epoch")
            if current_epoch is not None and batch_epoch is not None and batch_epoch != current_epoch:
                continue
            if batch.get("source"):
                last_source = str(batch["source"])
            for raw_op in batch.get("operations", []):
                if not isinstance(raw_op, dict):
                    continue
                op = str(raw_op.get("op") or "").strip().lower()
                node_id = str(raw_op.get("node_id") or "").strip()
                node_title = str(raw_op.get("node_title") or "").strip()
                node_type = normalize_node_type(str(raw_op.get("node_type") or "subject"))
                origin = normalize_origin(str(raw_op.get("origin") or "partner_live"))
                text = _clean_spoken_line(str(raw_op.get("text") or ""))
                doc_val = _clean_spoken_line(str(raw_op.get("doc_value") or ""))
                live_val = _clean_spoken_line(str(raw_op.get("live_value") or ""))
                target_hint = _clean_spoken_line(str(raw_op.get("target_fact_hint") or ""))
                bilateral_confirmed = bool(raw_op.get("bilateral_confirmed", False))

                target_node: GraphNode | None = None
                if node_id:
                    target_node = self._graph.node_by_id(node_id)
                if target_node is None and node_title:
                    target_node = self._graph.find_node_by_title(node_title)

                if op == "add_node" or target_node is None:
                    if op == "resolve_gap" and target_node is None:
                        continue
                    new_id = node_id or f"live_{len(self._graph.nodes) + 1}"
                    if self._graph.node_by_id(new_id) is not None:
                        new_id = f"{new_id}_{len(self._graph.nodes) + 1}"
                    init_change = (
                        "gap" if op == "add_gap"
                        else ("override" if op == "override_fact" else normalize_change_tag(raw_op.get("change")))
                    )
                    fact_text = text or (f"Standard: {doc_val} / Client: {live_val}" if doc_val and live_val else "")
                    init_facts = (
                        [
                            FactItem.create(
                                fact_text,
                                origin=origin,
                                change=init_change,
                                doc_value=doc_val,
                                live_value=live_val,
                            )
                        ]
                        if fact_text
                        else []
                    )
                    new_node = GraphNode.create(
                        node_id=new_id,
                        node_type=node_type,
                        title=node_title or new_id.replace("_", " ").title(),
                        summary=fact_text or node_title,
                        facts=init_facts,
                        origin=origin,
                        change=init_change,
                        doc_value=doc_val,
                        live_value=live_val,
                    )
                    self._graph.nodes.append(new_node)
                    added_nodes.append(new_node.id)
                    added_facts += len(init_facts)
                    ops_applied += 1

                    edge_to = str(raw_op.get("edge_to") or "").strip()
                    if edge_to and self._graph.node_by_id(edge_to) is not None and edge_to != new_node.id:
                        rel, _ = normalize_edge_rel(str(raw_op.get("edge_rel") or "uses"))
                        self._graph.edges.append(GraphEdge(src=new_node.id, dst=edge_to, rel=rel, weight=0.85))
                    if init_change in {"gap", "override"}:
                        change_transitions.append(
                            {
                                "turn_id": turn_id,
                                "node_id": new_node.id,
                                "node_title": new_node.title,
                                "fact_text": fact_text,
                                "from_change": None,
                                "to_change": init_change,
                                "origin": origin,
                                "doc_value": doc_val,
                                "live_value": live_val,
                                "reason": f"live_{op}",
                            }
                        )
                    continue

                if op == "add_fact":
                    if not text:
                        continue
                    if not any(_norm_key(f.text) == _norm_key(text) for f in target_node.facts):
                        target_node.facts.append(
                            FactItem.create(
                                text,
                                origin=origin,
                                change=normalize_change_tag(raw_op.get("change")),
                                fact_id=_next_fact_id(target_node),
                            )
                        )
                        _mark_updated(target_node.id)
                        added_facts += 1
                        ops_applied += 1

                elif op == "override_fact":
                    prev_change = target_node.change
                    matched_fact = self._find_matching_fact(target_node, target_hint or doc_val or text)
                    resolved_doc = doc_val or (matched_fact.text if matched_fact is not None else "")
                    if matched_fact is not None:
                        matched_fact.superseded = True
                    new_txt = text or live_val
                    if new_txt:
                        target_node.facts.insert(
                            0,
                            FactItem.create(
                                new_txt,
                                origin=origin,
                                change="override",
                                doc_value=resolved_doc,
                                live_value=live_val or new_txt,
                                fact_id=_next_fact_id(target_node),
                            ),
                        )
                        added_facts += 1
                    if target_node.change != "gap":
                        target_node.set_change("override", doc_value=resolved_doc, live_value=live_val or new_txt)
                    _mark_updated(target_node.id)
                    ops_applied += 1
                    change_transitions.append(
                        {
                            "turn_id": turn_id,
                            "node_id": target_node.id,
                            "node_title": target_node.title,
                            "fact_text": new_txt,
                            "from_change": prev_change,
                            "to_change": "override",
                            "origin": origin,
                            "doc_value": resolved_doc,
                            "live_value": live_val or new_txt,
                            "reason": "live_override_fact",
                        }
                    )

                elif op == "add_gap":
                    prev_change = target_node.change
                    matched_fact = self._find_matching_fact(target_node, target_hint or doc_val)
                    resolved_doc = doc_val or (matched_fact.text if matched_fact is not None else "")
                    resolved_live = live_val or text
                    gap_text = text or (
                        f"Standard: {resolved_doc} / Client: {resolved_live}"
                        if (resolved_doc and resolved_live)
                        else resolved_live
                    )
                    if not gap_text:
                        continue
                    target_node.facts.insert(
                        0,
                        FactItem.create(
                            gap_text,
                            origin=origin,
                            change="gap",
                            doc_value=resolved_doc,
                            live_value=resolved_live,
                            fact_id=_next_fact_id(target_node),
                            fact_type="constraint",
                        ),
                    )
                    target_node.set_change("gap", doc_value=resolved_doc, live_value=resolved_live)
                    _mark_updated(target_node.id)
                    added_facts += 1
                    ops_applied += 1
                    change_transitions.append(
                        {
                            "turn_id": turn_id,
                            "node_id": target_node.id,
                            "node_title": target_node.title,
                            "fact_text": gap_text,
                            "from_change": prev_change,
                            "to_change": "gap",
                            "origin": origin,
                            "doc_value": resolved_doc,
                            "live_value": resolved_live,
                            "reason": "live_gap_detected",
                        }
                    )

                elif op == "resolve_gap":
                    # Confirmation gate: requires bilateral confirmation OR user_commitment (never partner_live alone)
                    is_confirmed = bilateral_confirmed or (origin == "user_commitment")
                    if not is_confirmed:
                        skipped_unconfirmed += 1
                        continue
                    prev_change = target_node.change
                    resolved_doc = doc_val or target_node.doc_value
                    resolved_live = live_val or text or target_node.live_value
                    final_text = text or (f"Agreed: {resolved_live}" if resolved_live else "")
                    transitioned_any = False
                    for f in target_node.facts:
                        if f.change == "gap" and not f.superseded:
                            f.set_change(
                                "final",
                                doc_value=resolved_doc or f.doc_value,
                                live_value=resolved_live or f.live_value,
                                text=final_text or f.text,
                            )
                            f.origin = "user_commitment"
                            transitioned_any = True
                    if not transitioned_any and final_text:
                        target_node.facts.insert(
                            0,
                            FactItem.create(
                                final_text,
                                origin="user_commitment",
                                change="final",
                                doc_value=resolved_doc,
                                live_value=resolved_live,
                                fact_id=_next_fact_id(target_node),
                                fact_type="constraint",
                            ),
                        )
                        added_facts += 1
                    target_node.set_change("final", doc_value=resolved_doc, live_value=resolved_live)
                    _mark_updated(target_node.id)
                    ops_applied += 1
                    change_transitions.append(
                        {
                            "turn_id": turn_id,
                            "node_id": target_node.id,
                            "node_title": target_node.title,
                            "fact_text": final_text,
                            "from_change": prev_change or "gap",
                            "to_change": "final",
                            "origin": "user_commitment",
                            "doc_value": resolved_doc,
                            "live_value": resolved_live,
                            "reason": "bilateral_confirmed" if bilateral_confirmed else "user_commitment",
                        }
                    )

        if ops_applied > 0:
            self._rebuild_index()

        graph_dict = self._graph.to_dict() if self._graph is not None else None
        summary = {
            "applied": ops_applied > 0,
            "turn_id": turn_id,
            "session_epoch": current_epoch,
            "source": last_source,
            "added_nodes": added_nodes,
            "updated_nodes": updated_nodes,
            "added_facts": added_facts,
            "changes_count": len(change_transitions),
            "applied_at_turn_end": bool(applied_at_turn_end),
            "operations_applied": ops_applied,
            "change_transitions": change_transitions,
            "skipped_unconfirmed_finals": skipped_unconfirmed,
            "graph": graph_dict,
        }

        if self._event_bus is not None and ops_applied > 0:
            self._event_bus.emit("graph.delta_applied", summary, turn_id=turn_id)
            for trans in change_transitions:
                self._event_bus.emit("change.transition", trans, turn_id=turn_id)

        return summary

    @staticmethod
    def _find_matching_fact(node: GraphNode, hint: str) -> FactItem | None:
        if not hint or not node.facts:
            return None
        hint_toks = _content_tokens(hint)
        if not hint_toks:
            return None
        best_fact: FactItem | None = None
        best_overlap = 0.0
        for f in node.facts:
            if f.superseded:
                continue
            ftoks = _content_tokens(f.text)
            if not ftoks:
                continue
            overlap = len(hint_toks & ftoks) / max(1, min(len(hint_toks), len(ftoks)))
            if overlap > best_overlap and overlap >= 0.40:
                best_overlap = overlap
                best_fact = f
        return best_fact

    def _bm25_scores(self, q_terms: set[str]) -> list[float]:
        n_docs = len(self._nodes)
        if n_docs == 0 or not q_terms:
            return [0.0] * n_docs
        k1 = 1.2
        b = 0.5
        scores: list[float] = []
        for idx, tf_map in enumerate(self._node_tfs):
            score = 0.0
            doc_len = self._node_lens[idx]
            for term in q_terms:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0)
                denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_len))
                score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-6))
            scores.append(score)
        return scores

    _QUERY_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("boundary", re.compile(r"\b(?:price|pricing|cost|budget|discount|tier|plan|limit|sla|policy|security|privacy)\b", re.I)),
        ("evidence", re.compile(r"\b(?:roi|benchmark|metric|result|latency|accuracy|performance|speed|before\s+and\s+after)\b", re.I)),
        ("problem", re.compile(r"\b(?:problem|pain\s*point|issue|bug|challenge|bottleneck|risk|fail\w*)\b", re.I)),
        ("action", re.compile(r"\b(?:next\s+step|timeline|onboard\w*|deploy\w*|rollout|schedule|roadmap)\b", re.I)),
        ("mechanism", re.compile(r"\b(?:how\s+does|how\s+it\s+works?|mechanism|architecture|workflow|pipeline|integrat\w*)\b", re.I)),
        ("subject", re.compile(r"\b(?:introduce|introducing|overview|what\s+is|tell\s+me\s+about|about)\b", re.I)),
    )

    @classmethod
    def _infer_query_node_type(cls, query: str) -> str | None:
        """Lightweight (<0.5ms CPU) topic-intent to node-type matcher."""
        if not query:
            return None
        for ntype, pat in cls._QUERY_TYPE_PATTERNS:
            if pat.search(query):
                return ntype
        return None

    def _compute_node_relevances_detailed(
        self, query: str
    ) -> tuple[list[float], list[float], list[float], float]:
        """Return `(totals, cosines, norm_bm25, max_bm25_raw)` for `query`."""
        n_nodes = len(self._nodes)
        if n_nodes == 0:
            return [], [], [], 0.0
        q_clean = (query or "").strip()
        if not q_clean:
            zeros = [0.0] * n_nodes
            return zeros, list(zeros), list(zeros), 0.0

        q_terms = set(_extract_bm25_terms(q_clean))
        bm25_raw = self._bm25_scores(q_terms)
        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        norm_bm25 = [(s / max_bm25) if max_bm25 > 1e-6 else 0.0 for s in bm25_raw]
        inferred_type = self._infer_query_node_type(q_clean)

        if self._node_embeddings is not None:
            q_vec = self._embedder.embed_query(q_clean)
            if q_vec is not None and q_vec.shape[0] == self._node_embeddings.shape[1]:
                q_norm = _l2_normalize(q_vec)
                sims = self._node_embeddings @ q_norm
                cosines = [max(0.0, float(sims[i])) for i in range(n_nodes)]
                totals = [
                    (0.70 * cosines[i])
                    + (0.30 * norm_bm25[i])
                    + (0.14 if inferred_type and self._nodes[i].node_type == inferred_type and cosines[i] >= 0.30 else 0.0)
                    for i in range(n_nodes)
                ]
                return totals, cosines, norm_bm25, max_bm25
        totals_bm25 = [
            norm_bm25[i] + (0.14 if inferred_type and self._nodes[i].node_type == inferred_type and max_bm25 >= 0.85 else 0.0)
            for i in range(n_nodes)
        ]
        return totals_bm25, [0.0] * n_nodes, norm_bm25, max_bm25

    def _compute_node_relevances(self, query: str) -> list[float]:
        totals, _, _, _ = self._compute_node_relevances_detailed(query)
        return totals

    def _has_unsaid(self, node: GraphNode, *, graph_has_facts: bool) -> bool:
        if node.has_active_gap():
            return True
        if graph_has_facts:
            return bool(node.unsaid_facts())
        return node.mention_count == 0 and bool(node.summary.strip())

    @staticmethod
    def _novelty(node: GraphNode) -> float:
        active_facts = [f for f in node.facts if not f.superseded]
        if active_facts:
            unsaid_cnt = sum(1 for f in active_facts if not f.covered)
            ratio = unsaid_cnt / max(1, len(active_facts))
        else:
            ratio = 1.0 if node.mention_count == 0 else 0.0
        return ratio / (1.0 + 0.5 * node.mention_count)

    def _score_neighbor(
        self,
        edge: GraphEdge,
        nbr: GraphNode,
        relevance: float,
        *,
        demote_boundary: bool = False,
    ) -> float:
        edge_prio = EDGE_PRIORITY.get(edge.rel, 0.55) * max(0.0, min(1.0, float(edge.weight)))
        base = (0.55 * relevance) + (0.20 * edge_prio) + (0.25 * self._novelty(nbr))
        mult = _node_change_multiplier(nbr)
        if demote_boundary and nbr.node_type == "boundary" and not nbr.has_active_gap():
            mult *= PRESENT_BOUNDARY_NEIGHBOR_WEIGHT
        return max(0.0, base * mult)

    def _select_seed_node_with_reason(
        self,
        relevances: list[float],
        *,
        q_content_count: int,
        prev_seed_id: str,
        graph_has_facts: bool,
        demote_boundary: bool = False,
    ) -> tuple[GraphNode | None, str]:
        assert self._graph is not None

        # 1. Sticky-topic inertia on short transitions (< 2 content words)
        if q_content_count < 2 and prev_seed_id:
            prev_node = self._graph.node_by_id(prev_seed_id)
            if prev_node is not None:
                if self._has_unsaid(prev_node, graph_has_facts=graph_has_facts):
                    return prev_node, "topic_inertia"
                promoted_prev = self._promote_unsaid_neighbor(
                    prev_node, relevances, graph_has_facts=graph_has_facts, demote_boundary=demote_boundary
                )
                if promoted_prev is not None:
                    return promoted_prev, "seed_exhausted_promoted_neighbor"

        # 2. Hybrid relevance + Phase-2 change multiplicative weighting (gap=1.60x, override=1.35x, final=0.30x)
        max_rel = max(relevances) if relevances else 0.0
        if max_rel > 1e-6:
            def _seed_score(i: int) -> float:
                node = self._nodes[i]
                mult = _node_change_multiplier(node)
                if demote_boundary and node.node_type == "boundary" and not node.has_active_gap():
                    mult *= PRESENT_BOUNDARY_SEED_WEIGHT
                return round(relevances[i] * mult, 6)

            best_idx = max(
                range(len(self._nodes)),
                key=lambda i: (
                    _seed_score(i),
                    1 if self._has_unsaid(self._nodes[i], graph_has_facts=graph_has_facts) else 0,
                    -_NODE_TYPE_STARTER_RANK.get(self._nodes[i].node_type, 9),
                    -i,
                ),
            )
            seed = self._nodes[best_idx]
            reason = "top_score"
        else:
            # Generic opener / empty query -> prioritize unresolved active gap or subject starter
            unsaid_nodes = [
                (i, n)
                for i, n in enumerate(self._nodes)
                if self._has_unsaid(n, graph_has_facts=graph_has_facts)
            ]
            if not unsaid_nodes:
                return None, "graph_exhausted"
            unsaid_nodes.sort(
                key=lambda item: (
                    0 if item[1].has_active_gap() else 1,
                    _NODE_TYPE_STARTER_RANK.get(item[1].node_type, 9),
                    -self._novelty(item[1]),
                    item[0],
                )
            )
            seed = unsaid_nodes[0][1]
            reason = "top_score"

        # 3. Seed promotion if chosen seed has 0 unsaid facts
        if not self._has_unsaid(seed, graph_has_facts=graph_has_facts):
            promoted = self._promote_unsaid_neighbor(
                seed, relevances, graph_has_facts=graph_has_facts, demote_boundary=demote_boundary
            )
            if promoted is not None:
                return promoted, "seed_exhausted_promoted_neighbor"
            remaining = [
                (i, n)
                for i, n in enumerate(self._nodes)
                if n.id != seed.id and self._has_unsaid(n, graph_has_facts=graph_has_facts)
            ]
            if not remaining:
                return None, "graph_exhausted"
            remaining.sort(
                key=lambda item: (
                    1 if (demote_boundary and item[1].node_type == "boundary" and not item[1].has_active_gap()) else 0,
                    -relevances[item[0]],
                    -self._novelty(item[1]),
                    _NODE_TYPE_STARTER_RANK.get(item[1].node_type, 9),
                    item[0],
                )
            )
            return remaining[0][1], "seed_exhausted_promoted_neighbor"

        return seed, reason

    def _select_seed_node(
        self,
        relevances: list[float],
        *,
        q_content_count: int,
        prev_seed_id: str,
        graph_has_facts: bool,
    ) -> GraphNode | None:
        node, _reason = self._select_seed_node_with_reason(
            relevances,
            q_content_count=q_content_count,
            prev_seed_id=prev_seed_id,
            graph_has_facts=graph_has_facts,
        )
        return node

    def _promote_unsaid_neighbor(
        self,
        exhausted_seed: GraphNode,
        relevances: list[float],
        *,
        graph_has_facts: bool,
        demote_boundary: bool = False,
    ) -> GraphNode | None:
        assert self._graph is not None
        candidates: list[tuple[float, float, int, GraphNode]] = []
        for edge, nbr in self._graph.neighbors(exhausted_seed.id):
            if not self._has_unsaid(nbr, graph_has_facts=graph_has_facts):
                continue
            nbr_idx = self._node_idx_by_id.get(nbr.id, 0)
            rel = relevances[nbr_idx] if nbr_idx < len(relevances) else 0.0
            score = self._score_neighbor(edge, nbr, rel, demote_boundary=demote_boundary)
            candidates.append((score, rel, nbr_idx, nbr))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return candidates[0][3]

    @staticmethod
    def _node_display_facts(node: GraphNode, *, max_items: int = 3) -> list[str]:
        """Return spoken-friendly lines respecting `mention_count`, `covered`, `superseded`, and `change`."""
        items = node.unsaid_fact_items()
        # Prioritize active gaps, then overrides, while preserving sequence order on ordered action nodes
        if not node.ordered:
            items = sorted(
                items,
                key=lambda f: (
                    0 if f.change == "gap" else (1 if f.change == "override" else (3 if f.change == "final" else 2)),
                ),
            )
        unsaid = [
            _clean_spoken_line(f.format_natural())
            for f in items
            if _clean_spoken_line(f.format_natural()) and f.change != "final"
        ]
        # If node only has final facts and nothing else, surface cleanly when directly queried
        if not unsaid and items:
            unsaid = [
                _clean_spoken_line(f.format_natural())
                for f in items
                if _clean_spoken_line(f.format_natural())
            ]

        if node.mention_count >= 1:
            return unsaid[:max_items]

        lines: list[str] = []
        seen_keys: set[str] = set()
        for fact in unsaid:
            fk = _norm_key(fact)
            if not fk or fk in seen_keys:
                continue
            seen_keys.add(fk)
            lines.append(fact)
            if len(lines) >= max_items:
                break
        if not lines:
            summary = _clean_spoken_line(node.summary)
            if summary:
                lines.append(summary)
        return lines[:max_items]

    def _build_slot_anchors(
        self,
        seed: GraphNode,
        seed_lines: list[str],
        included_neighbors: list[tuple[GraphEdge, GraphNode]],
        active_gap_pairs: list[dict[str, str]],
        *,
        demote_boundary: bool = False,
    ) -> tuple[list[str], list[str]]:
        """Select up to 3 distinct, concise grounded anchors for Slots 0/1/2.

        Prioritizes:
        1. Unresolved active `change:gap` pair on seed
        2. Outgoing `FactItem.links` (`leads_to`, `elaborates`, `proves`, `contrasts_with`) from
           `_last_covered_fact_id` pointing to unsaid same-node or cross-node `FactItem`s
        3. Core definition (`seed.summary`) on first mention & sequential unsaid seed/neighbor facts.
        Returns `(slot_anchors, linked_anchor_ids)`.
        """
        anchors: list[str] = []
        linked_anchor_ids: list[str] = []
        seen: set[str] = set()

        def _push(raw: str, *, linked_fact_id: str = "") -> bool:
            cleaned = _clean_spoken_line(raw)[:120]
            k = _norm_key(cleaned)
            if cleaned and k and k not in seen and len(anchors) < 3:
                seen.add(k)
                anchors.append(cleaned)
                if linked_fact_id:
                    linked_anchor_ids.append(linked_fact_id)
                return True
            return False

        # 1. Top priority: unresolved active gap on seed
        for gap in active_gap_pairs:
            if gap.get("node_id") == seed.id and gap.get("text"):
                _push(gap["text"])
                break

        # 2. Sub-Graph traversal: outgoing links from `_last_covered_fact_id` -> unsaid FactItems
        # Only traverse when `_last_covered_fact_id` belongs to the active seed or an included
        # 1-hop neighbor so topic switches never pull stale facts from an unrelated prior seed.
        if self._last_covered_fact_id and self._last_covered_fact_id in self._fact_by_id:
            src_node, src_fact = self._fact_by_id[self._last_covered_fact_id]
            active_node_ids = {seed.id} | {nbr.id for _edge, nbr in included_neighbors}
            if src_node.id in active_node_ids:
                rel_order = {"leads_to": 0, "elaborates": 1, "proves": 2, "contrasts_with": 3}
                ordered_links = sorted(
                    src_fact.links,
                    key=lambda lk: rel_order.get(lk.rel, 9),
                )
                for link in ordered_links:
                    if len(anchors) >= 3:
                        break
                    target_entry = self._fact_by_id.get(link.target_id)
                    if target_entry is None:
                        continue
                    tgt_node, tgt_fact = target_entry
                    if tgt_fact.covered or tgt_fact.superseded:
                        continue
                    if (
                        demote_boundary
                        and tgt_node.node_type == "boundary"
                        and not tgt_node.has_active_gap()
                    ):
                        continue
                    nat = _clean_spoken_line(tgt_fact.format_natural())
                    if not nat:
                        continue
                    if tgt_node.id != src_node.id and tgt_node.title:
                        _push(f"{tgt_node.title}: {nat}", linked_fact_id=tgt_fact.id)
                    else:
                        _push(nat, linked_fact_id=tgt_fact.id)

        # 3. Fallback: core definition (`summary`) on first mention, then sequential unsaid facts
        if seed.mention_count == 0 and seed.summary.strip():
            _push(seed.summary)
        if seed_lines:
            _push(seed_lines[0])
        if len(seed_lines) >= 2:
            _push(seed_lines[1])
        ordered_neighbors = (
            sorted(
                included_neighbors,
                key=lambda item: (
                    1 if (item[1].node_type == "boundary" and not item[1].has_active_gap()) else 0,
                ),
            )
            if demote_boundary
            else included_neighbors
        )
        for _edge, nbr in ordered_neighbors:
            if demote_boundary and nbr.node_type == "boundary" and not nbr.has_active_gap() and len(anchors) >= 2:
                continue
            if nbr.mention_count == 0 and nbr.summary.strip():
                _push(f"{nbr.title}: {nbr.summary}")
                continue
            nbr_unsaid = nbr.unsaid_facts()
            if nbr_unsaid:
                _push(f"{nbr.title}: {nbr_unsaid[0]}")

        for extra in seed_lines[2:]:
            _push(extra)
        for gap in active_gap_pairs:
            if gap.get("text"):
                _push(gap["text"])

        return anchors, linked_anchor_ids

    def retrieve_subgraph(
        self,
        query: str,
        *,
        prev_seed_id: str = "",
        max_neighbors: int = 2,
        max_tokens: int = DEFAULT_SUBGRAPH_MAX_TOKENS,
        turn_id: int | None = None,
        emit_event: bool = True,
        stage: str | None = None,
    ) -> RetrievedSubgraph | None:
        """Retrieve a compact, natural 1-hop subgraph (`<= 150` tokens default) + silence-gate signal."""
        t0 = time.perf_counter()
        if self._graph is None or not self._nodes:
            return None

        graph_has_facts = any(bool(n.facts) for n in self._nodes)
        if not any(self._has_unsaid(n, graph_has_facts=graph_has_facts) for n in self._nodes):
            return None

        cleaned_query = strip_fillers(query or "").strip()
        q_content = _content_tokens(cleaned_query)
        inferred_type = self._infer_query_node_type(cleaned_query)
        demote_boundary = stage == "present" and inferred_type != "boundary"
        relevances, cosines, norm_bm25s, max_bm25_raw = self._compute_node_relevances_detailed(
            cleaned_query
        )
        max_cosine = max(cosines) if cosines else 0.0
        max_relevance = max(relevances) if relevances else 0.0

        seed, selection_reason = self._select_seed_node_with_reason(
            relevances,
            q_content_count=len(q_content),
            prev_seed_id=prev_seed_id,
            graph_has_facts=graph_has_facts,
            demote_boundary=demote_boundary,
        )
        if seed is None:
            return None

        used_topic_inertia = selection_reason == "topic_inertia"
        has_embeddings = self._node_embeddings is not None

        # Pure Silence Gate thresholds (per locked brainstorm-intent.md contract)
        if len(q_content) < 2 or used_topic_inertia:
            out_of_doc = False
        elif has_embeddings:
            out_of_doc = (max_cosine < SILENCE_COSINE_THRESHOLD) and (
                max_bm25_raw < SILENCE_BM25_RAW_THRESHOLD
            )
        else:
            out_of_doc = max_bm25_raw < SILENCE_BM25_ONLY_THRESHOLD

        confidence = (
            1.0
            if used_topic_inertia
            else round(min(1.0, max(max_cosine, max_relevance)), 4)
        )

        # Score ALL 1-hop neighbors (including dropped candidates for White-Box telemetry)
        scored_neighbors: list[tuple[float, float, int, GraphEdge, GraphNode]] = []
        raw_neighbor_records: list[dict[str, Any]] = []
        for edge, nbr in self._graph.neighbors(seed.id):
            if nbr.id == seed.id:
                continue
            nbr_idx = self._node_idx_by_id.get(nbr.id, 0)
            rel = relevances[nbr_idx] if nbr_idx < len(relevances) else 0.0
            edge_score = EDGE_PRIORITY.get(edge.rel, 0.55) * max(0.0, min(1.0, float(edge.weight)))
            novelty = self._novelty(nbr)
            total_score = self._score_neighbor(edge, nbr, rel, demote_boundary=demote_boundary)
            has_unsaid = self._has_unsaid(nbr, graph_has_facts=graph_has_facts)
            is_active_gap = nbr.has_active_gap()

            drop_reason: str | None = None
            if not has_unsaid:
                drop_reason = "no_unsaid_facts"
            elif max_neighbors <= 0:
                drop_reason = "max_neighbors_zero"
            elif rel < RELEVANCE_FLOOR and not is_active_gap:
                drop_reason = "below_relevance_floor_0.32"
            else:
                scored_neighbors.append((total_score, rel, nbr_idx, edge, nbr))

            raw_neighbor_records.append(
                {
                    "node_id": nbr.id,
                    "title": nbr.title,
                    "node_type": nbr.node_type,
                    "rel": edge.rel,
                    "weight": round(float(edge.weight), 3),
                    "relevance": round(rel, 4),
                    "edge_score": round(edge_score, 4),
                    "novelty": round(novelty, 4),
                    "change": nbr.change,
                    "total_score": round(total_score, 4),
                    "selected": False,
                    "drop_reason": drop_reason,
                }
            )

        scored_neighbors.sort(key=lambda item: (-item[0], -item[1], item[2]))
        chosen_neighbors = [(e, n) for _, _, _, e, n in scored_neighbors[: max(0, max_neighbors)]]
        chosen_rank_ids = {n.id for _, n in chosen_neighbors}
        for rec in raw_neighbor_records:
            if rec["drop_reason"] is None and rec["node_id"] not in chosen_rank_ids:
                rec["drop_reason"] = f"over_max_neighbors_{max_neighbors}"

        # Build plain natural spoken serialization (NO `Related (feature) —` labels!) within `max_tokens`
        seed_lines = self._node_display_facts(seed, max_items=3)
        seed_unsaid_list = seed.unsaid_facts()
        seed_unsaid_fact = (
            _clean_spoken_line(seed_unsaid_list[0])
            if seed_unsaid_list
            else (_clean_spoken_line(seed.summary) if seed.mention_count == 0 else "")
        )

        out_lines: list[str] = [f"{seed.title}:"]
        for line in seed_lines:
            candidate = "\n".join(out_lines + [f"- {line}"])
            if len(out_lines) > 1 and _est_tokens(candidate) > max_tokens:
                break
            out_lines.append(f"- {line}")

        included_neighbors: list[tuple[GraphEdge, GraphNode]] = []
        neighbor_hints: list[str] = []
        for edge, nbr in chosen_neighbors:
            nbr_lines = self._node_display_facts(nbr, max_items=2)
            if not nbr_lines:
                continue
            header = f"{nbr.title}:"
            first_block = "\n".join(out_lines + [header, f"- {nbr_lines[0]}"])
            if _est_tokens(first_block) > max_tokens:
                continue
            out_lines.append(header)
            out_lines.append(f"- {nbr_lines[0]}")
            for extra in nbr_lines[1:]:
                cand = "\n".join(out_lines + [f"- {extra}"])
                if _est_tokens(cand) > max_tokens:
                    break
                out_lines.append(f"- {extra}")
            included_neighbors.append((edge, nbr))
            nbr_unsaid = nbr.unsaid_facts()
            primary_hint = (
                _clean_spoken_line(nbr_unsaid[0])
                if nbr_unsaid
                else _clean_spoken_line(nbr_lines[0])
            )
            neighbor_hints.append(f"{nbr.title}: {primary_hint}")

        included_ids = {nbr.id for _, nbr in included_neighbors}
        for rec in raw_neighbor_records:
            if rec["node_id"] in included_ids:
                rec["selected"] = True
                rec["drop_reason"] = None
            elif rec["drop_reason"] is None:
                rec["drop_reason"] = "over_max_tokens"

        raw_neighbor_records.sort(key=lambda r: (not r["selected"], -r["total_score"]))

        formatted = _truncate_to_tokens("\n".join(out_lines), max_tokens)

        selected_nodes = [seed] + [nbr for _, nbr in included_neighbors]
        active_terms: list[str] = []
        seen_term_keys: set[str] = set()
        for node in selected_nodes:
            for term in node.terms:
                tk = _norm_key(term)
                if tk and tk not in seen_term_keys:
                    seen_term_keys.add(tk)
                    active_terms.append(term)

        source_labels: list[str] = []
        seen_labels: set[str] = set()
        for node in selected_nodes:
            label = (node.source_ref or node.title)[:26].strip()
            lk = label.lower()
            if label and lk not in seen_labels:
                seen_labels.add(lk)
                source_labels.append(label)

        all_gaps = self._graph.active_gaps()
        has_active_gap = bool(all_gaps)
        has_settled_final = self._graph.has_settled_final()
        slot_anchors, linked_anchor_ids = self._build_slot_anchors(
            seed, seed_lines, included_neighbors, all_gaps, demote_boundary=demote_boundary
        )

        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ranked_seed_indices = sorted(
            range(len(self._nodes)),
            key=lambda i: (-relevances[i], i),
        )[:6]
        seed_candidates = [
            {
                "node_id": self._nodes[i].id,
                "title": self._nodes[i].title,
                "node_type": self._nodes[i].node_type,
                "change": self._nodes[i].change,
                "cosine": round(cosines[i], 4),
                "norm_bm25": round(norm_bm25s[i], 4),
                "total_score": round(relevances[i], 4),
            }
            for i in ranked_seed_indices
        ]
        trace = {
            "turn_id": turn_id,
            "query": cleaned_query,
            "prev_seed_id": prev_seed_id,
            "selected_seed_id": seed.id,
            "seed_node_type": seed.node_type,
            "selection_reason": selection_reason,
            "seed_candidates": seed_candidates,
            "neighbor_candidates": raw_neighbor_records,
            "slot_anchors": slot_anchors,
            "last_covered_fact_id": self._last_covered_fact_id,
            "linked_anchor_ids": linked_anchor_ids,
            "max_cosine": round(max_cosine, 4),
            "max_relevance": round(max_relevance, 4),
            "top_bm25": round(max_bm25_raw, 4),
            "embed_backend": self.last_embed_backend,
            "confidence": confidence,
            "used_topic_inertia": used_topic_inertia,
            "out_of_doc": out_of_doc,
            "has_active_gap": has_active_gap,
            "has_settled_final": has_settled_final,
            "formatted_subgraph_text": formatted,
            "subgraph_tokens": _est_tokens(formatted),
            "retrieval_ms": retrieval_ms,
        }
        self.last_retrieval_trace = trace
        if self._event_bus is not None and emit_event:
            self._event_bus.emit("retrieval.subgraph", trace, turn_id=turn_id)

        return RetrievedSubgraph(
            seed_node_id=seed.id,
            seed_title=seed.title,
            neighbor_ids=[nbr.id for _, nbr in included_neighbors],
            formatted=formatted,
            seed_unsaid_fact=seed_unsaid_fact,
            neighbor_hints=neighbor_hints,
            active_terms=active_terms,
            source_labels=source_labels,
            seed_node_type=seed.node_type,
            slot_anchors=slot_anchors,
            max_cosine=round(max_cosine, 4),
            max_relevance=round(max_relevance, 4),
            top_bm25=round(max_bm25_raw, 4),
            embed_backend=self.last_embed_backend,
            used_topic_inertia=used_topic_inertia,
            out_of_doc=out_of_doc,
            confidence=confidence,
            has_active_gap=has_active_gap,
            has_settled_final=has_settled_final,
            active_gap_pairs=all_gaps,
        )

    def mark_covered(
        self,
        spoken_text: str,
        *,
        is_turn_end: bool = False,
        turn_id: int | None = None,
    ) -> list[str]:
        """Mark matching `FactItem`s as covered (`< 2ms`); bump `mention_count` only at `TURN_END`."""
        t0 = time.perf_counter()
        if self._graph is None or not self._nodes:
            return []

        cleaned = strip_fillers(spoken_text or "").strip()
        words = _NORM_TOKEN_RE.findall(cleaned)
        if len(words) < MIN_MARK_COVERED_WORDS:
            if is_turn_end and self._turn_matched_nodes:
                for node_idx in self._turn_matched_nodes:
                    self._nodes[node_idx].mention_count += 1
                self._turn_matched_nodes.clear()
            return []

        spoken_tokens = _content_tokens(cleaned)
        q_vec: np.ndarray | None = None
        fact_sims: np.ndarray | None = None
        if self._fact_embeddings is not None and self._fact_refs:
            raw_q = self._embedder.embed_query(cleaned)
            if raw_q is not None and raw_q.shape[0] == self._fact_embeddings.shape[1]:
                q_vec = _l2_normalize(raw_q)
                fact_sims = self._fact_embeddings @ q_vec

        newly_covered: list[str] = []
        newly_covered_events: list[tuple[int, int, str, str, float]] = []
        matched_node_indices: set[int] = set()

        for flat_idx, (node_idx, local_idx, fact) in enumerate(self._fact_refs):
            if fact.superseded:
                continue
            if fact.covered and not is_turn_end:
                continue

            fact_toks = self._fact_content_tokens[flat_idx]
            lexical_match = False
            lexical_score = 0.0
            if fact_toks and spoken_tokens:
                overlap = spoken_tokens & fact_toks
                if len(overlap) >= FACT_LEXICAL_MIN_OVERLAP:
                    lexical_score = len(overlap) / len(fact_toks)
                    if lexical_score >= FACT_LEXICAL_CONTAINMENT:
                        lexical_match = True

            cos_score = float(fact_sims[flat_idx]) if fact_sims is not None else 0.0
            semantic_match = fact_sims is not None and cos_score >= FACT_COSINE_THRESHOLD

            if lexical_match or semantic_match:
                matched_node_indices.add(node_idx)
                if fact.id:
                    self._last_covered_fact_id = fact.id
                if not fact.covered:
                    fact.covered = True
                    ft = fact.format_natural()
                    newly_covered.append(ft)
                    if self._event_bus is not None:
                        matched_by = "token_overlap" if lexical_match else "cosine"
                        score = lexical_score if lexical_match else cos_score
                        newly_covered_events.append((node_idx, local_idx, ft, matched_by, score))

        if is_turn_end:
            node_sims: np.ndarray | None = None
            if self._node_embeddings is not None:
                if q_vec is None:
                    raw_q = self._embedder.embed_query(cleaned)
                    if raw_q is not None and raw_q.shape[0] == self._node_embeddings.shape[1]:
                        q_vec = _l2_normalize(raw_q)
                if q_vec is not None and q_vec.shape[0] == self._node_embeddings.shape[1]:
                    node_sims = self._node_embeddings @ q_vec

            for node_idx in range(len(self._nodes)):
                if node_idx in matched_node_indices:
                    continue
                title_toks = self._node_title_tokens[node_idx]
                if title_toks and spoken_tokens:
                    overlap = spoken_tokens & title_toks
                    if len(overlap) >= 3 or (
                        len(overlap) >= 2 and (len(overlap) / len(title_toks)) >= 0.50
                    ):
                        matched_node_indices.add(node_idx)
                        continue
                if node_sims is not None and float(node_sims[node_idx]) >= FACT_COSINE_THRESHOLD:
                    matched_node_indices.add(node_idx)

            all_turn_nodes = matched_node_indices | self._turn_matched_nodes
            for node_idx in all_turn_nodes:
                self._nodes[node_idx].mention_count += 1
            self._turn_matched_nodes.clear()
        else:
            self._turn_matched_nodes.update(matched_node_indices)

        if self._event_bus is not None and newly_covered_events:
            mark_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            for node_idx, local_idx, ft, matched_by, score in newly_covered_events:
                node = self._nodes[node_idx]
                self._event_bus.emit(
                    "fact.covered",
                    {
                        "turn_id": turn_id,
                        "node_id": node.id,
                        "fact_index": local_idx,
                        "fact_text": ft,
                        "matched_by": matched_by,
                        "score": round(score, 4),
                        "is_turn_end": is_turn_end,
                        "new_mention_count": node.mention_count,
                        "mark_ms": mark_ms,
                    },
                    turn_id=turn_id,
                )

        return newly_covered

    def wipe(self) -> float:
        """Zero-fill all embedding arrays, clear pending deltas, and wipe `KnowledgeGraph` (`FR-15`)."""
        t0 = time.perf_counter()
        self._pending_deltas.clear()
        self._last_covered_fact_id = ""
        self._clear_index_only()
        if self._graph is not None:
            self._graph.wipe()
            self._graph = None
        return round((time.perf_counter() - t0) * 1000.0, 3)
