"""Step 3 GraphRAG 1-Hop Retrieval & Fact-Level Coverage Tracker (`0 MB VRAM`, `FR-15`).

Pre-embeds all `GraphNode` and `FactItem` texts ONCE pre-meeting via CPU ONNX
(`LocalSemanticEmbedder`, gracefully degrading to BM25-only offline). During a live meeting:
- Selects a `seed_node` using hybrid `0.70 * cosine + 0.30 * norm_bm25` with sticky-topic
  inertia on short transitions (`< 2` content words).
- Promotes the highest-scoring 1-hop neighbor with `unsaid_facts()` when the chosen seed is
  already exhausted.
- Scores 1-hop neighbors with `0.55 * relevance + 0.20 * (edge_priority * weight) + 0.25 * novelty`
  subject to a hard `RELEVANCE_FLOOR = 0.32`.
- Filters out already-covered facts (`covered == True`) for previously mentioned nodes and
  serializes a single compact spoken-friendly subgraph (`<= max_tokens`) shared across all 3
  GPU slots for >95% KV-cache reuse.
- Marks facts covered in `< 2ms` via lexical containment (`>= 3` content tokens & `>= 0.55`
  coverage) OR single-query cosine (`>= 0.72`), incrementing `GraphNode.mention_count` ONLY
  at `TURN_END`.
- Zero-fills all numpy embedding arrays (`arr.fill(0.0)`) and wipes the underlying
  `KnowledgeGraph` on `wipe()` (`FR-15`).
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.knowledge.knowledge_graph import FactItem, GraphEdge, GraphNode, KnowledgeGraph
from app.knowledge.semantic_embedder import EmbedderProtocol, LocalSemanticEmbedder
from app.stt.turn_classifier import strip_fillers

SemanticEmbedder = EmbedderProtocol

EDGE_PRIORITY: dict[str, float] = {
    "has_feature": 1.00,
    "implements": 0.95,
    "fixes": 0.90,
    "blocks": 0.85,
    "part_of": 0.75,
    "related_to": 0.60,
    "modified_by": 0.45,
}

RELEVANCE_FLOOR: float = 0.32
FACT_COSINE_THRESHOLD: float = 0.72
FACT_LEXICAL_MIN_OVERLAP: int = 3
FACT_LEXICAL_CONTAINMENT: float = 0.55
MIN_MARK_COVERED_WORDS: int = 4

_NODE_TYPE_STARTER_RANK: dict[str, int] = {
    "project": 0,
    "feature": 1,
    "issue": 2,
    "concept": 3,
    "metric": 4,
    "commit": 5,
}

_REL_SPOKEN_LABEL: dict[str, str] = {
    "has_feature": "feature",
    "implements": "implementation",
    "fixes": "fix",
    "blocks": "blocker",
    "part_of": "part of",
    "related_to": "related",
    "modified_by": "recent change",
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
        "now", "basically", "actually", "really", "going", "gonna", "want", "said",
        "introduce", "explain", "tell", "show", "look", "start", "next", "first",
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
        # Trim the overflowing line word-by-word while preserving existing newlines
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


class GraphRetriever:
    """In-memory Hybrid Semantic (CPU ONNX) + BM25 1-hop GraphRAG retriever (`0 MB VRAM`)."""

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
        self._fact_content_tokens: list[set[str]] = []
        self._node_title_tokens: list[set[str]] = []
        self._turn_matched_nodes: set[int] = set()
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
        self._fact_content_tokens.clear()
        self._node_title_tokens.clear()
        self._turn_matched_nodes.clear()

    def ingest(self, graph: KnowledgeGraph) -> int:
        """Index and pre-embed all nodes and facts from `graph` ONCE pre-meeting.

        Wipes any previously loaded graph before indexing the new one.
        Returns the number of indexed nodes.
        """
        prev_graph = self._graph
        self._clear_index_only()
        if prev_graph is not None and prev_graph is not graph:
            prev_graph.wipe()

        self._graph = graph
        if graph is None or not graph.nodes:
            return 0

        self._nodes = list(graph.nodes)
        node_embed_texts: list[str] = []
        fact_embed_texts: list[str] = []

        for node_idx, node in enumerate(self._nodes):
            self._node_idx_by_id[node.id] = node_idx
            title = node.title
            summary = node.summary
            fact_texts = [f.text for f in node.facts if f.text.strip()]

            # Build BM25 term frequencies (weight title + source_ref + terms 2x)
            tf: Counter[str] = Counter()
            for tok in _extract_bm25_terms(f"{summary} {' '.join(fact_texts)}"):
                tf[tok] += 1
            for tok in _extract_bm25_terms(f"{title} {node.source_ref} {' '.join(node.terms)}"):
                tf[tok] += 2
            self._node_tfs.append(tf)
            self._node_lens.append(max(1, sum(tf.values())))
            for term in tf:
                self._df[term] += 1

            self._node_title_tokens.append(_content_tokens(f"{title} {summary}"))

            embed_blob = ". ".join(p for p in [title, summary, *fact_texts] if p and p.strip())
            node_embed_texts.append(embed_blob or node.id)

            for fact_local_idx, fact in enumerate(node.facts):
                ft = fact.text.strip()
                if not ft:
                    continue
                self._fact_refs.append((node_idx, fact_local_idx, fact))
                self._fact_content_tokens.append(_content_tokens(ft))
                fact_embed_texts.append(ft)

        if self._node_lens:
            self._avg_len = max(1.0, sum(self._node_lens) / float(len(self._node_lens)))

        # Pre-embed nodes & facts ONCE pre-meeting (0 MB VRAM CPU ONNX; BM25 fallback offline)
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

    def _compute_node_relevances_detailed(
        self, query: str
    ) -> tuple[list[float], list[float], list[float]]:
        n_nodes = len(self._nodes)
        if n_nodes == 0:
            return [], [], []
        q_clean = (query or "").strip()
        if not q_clean:
            zeros = [0.0] * n_nodes
            return zeros, list(zeros), list(zeros)

        q_terms = set(_extract_bm25_terms(q_clean))
        bm25_raw = self._bm25_scores(q_terms)
        max_bm25 = max(bm25_raw) if bm25_raw else 0.0
        norm_bm25 = [(s / max_bm25) if max_bm25 > 1e-6 else 0.0 for s in bm25_raw]

        if self._node_embeddings is not None:
            q_vec = self._embedder.embed_query(q_clean)
            if q_vec is not None and q_vec.shape[0] == self._node_embeddings.shape[1]:
                q_norm = _l2_normalize(q_vec)
                sims = self._node_embeddings @ q_norm
                cosines = [max(0.0, float(sims[i])) for i in range(n_nodes)]
                totals = [
                    (0.70 * cosines[i]) + (0.30 * norm_bm25[i])
                    for i in range(n_nodes)
                ]
                return totals, cosines, norm_bm25
        return list(norm_bm25), [0.0] * n_nodes, norm_bm25

    def _compute_node_relevances(self, query: str) -> list[float]:
        totals, _, _ = self._compute_node_relevances_detailed(query)
        return totals

    def _has_unsaid(self, node: GraphNode, *, graph_has_facts: bool) -> bool:
        if graph_has_facts:
            return bool(node.unsaid_facts())
        return node.mention_count == 0 and bool(node.summary.strip())

    @staticmethod
    def _novelty(node: GraphNode) -> float:
        if node.facts:
            ratio = len(node.unsaid_facts()) / max(1, len(node.facts))
        else:
            ratio = 1.0 if node.mention_count == 0 else 0.0
        return ratio / (1.0 + 0.5 * node.mention_count)

    def _score_neighbor(self, edge: GraphEdge, nbr: GraphNode, relevance: float) -> float:
        edge_prio = EDGE_PRIORITY.get(edge.rel, 0.50) * max(0.0, min(1.0, float(edge.weight)))
        return (0.55 * relevance) + (0.20 * edge_prio) + (0.25 * self._novelty(nbr))

    def _select_seed_node_with_reason(
        self,
        relevances: list[float],
        *,
        q_content_count: int,
        prev_seed_id: str,
        graph_has_facts: bool,
    ) -> tuple[GraphNode | None, str]:
        assert self._graph is not None

        # 1. Sticky-topic inertia on short transitions (< 2 content words)
        if q_content_count < 2 and prev_seed_id:
            prev_node = self._graph.node_by_id(prev_seed_id)
            if prev_node is not None:
                if self._has_unsaid(prev_node, graph_has_facts=graph_has_facts):
                    return prev_node, "topic_inertia"
                promoted_prev = self._promote_unsaid_neighbor(
                    prev_node, relevances, graph_has_facts=graph_has_facts
                )
                if promoted_prev is not None:
                    return promoted_prev, "seed_exhausted_promoted_neighbor"

        # 2. Hybrid relevance ranking over all nodes
        max_rel = max(relevances) if relevances else 0.0
        if max_rel > 1e-6:
            best_idx = max(
                range(len(self._nodes)),
                key=lambda i: (
                    round(relevances[i], 6),
                    1 if self._has_unsaid(self._nodes[i], graph_has_facts=graph_has_facts) else 0,
                    -_NODE_TYPE_STARTER_RANK.get(self._nodes[i].node_type, 9),
                    -i,
                ),
            )
            seed = self._nodes[best_idx]
            reason = "top_score"
        else:
            # Generic opener / empty query -> pick highest-novelty unsaid node (project first)
            unsaid_nodes = [
                (i, n)
                for i, n in enumerate(self._nodes)
                if self._has_unsaid(n, graph_has_facts=graph_has_facts)
            ]
            if not unsaid_nodes:
                return None, "graph_exhausted"
            unsaid_nodes.sort(
                key=lambda item: (
                    _NODE_TYPE_STARTER_RANK.get(item[1].node_type, 9),
                    -self._novelty(item[1]),
                    item[0],
                )
            )
            seed = unsaid_nodes[0][1]
            reason = "top_score"

        # 3. Seed promotion if chosen seed has 0 unsaid facts
        if not self._has_unsaid(seed, graph_has_facts=graph_has_facts):
            promoted = self._promote_unsaid_neighbor(seed, relevances, graph_has_facts=graph_has_facts)
            if promoted is not None:
                return promoted, "seed_exhausted_promoted_neighbor"
            # If no 1-hop neighbor has unsaid facts, check if any other node in the graph does
            remaining = [
                (i, n)
                for i, n in enumerate(self._nodes)
                if n.id != seed.id and self._has_unsaid(n, graph_has_facts=graph_has_facts)
            ]
            if not remaining:
                return None, "graph_exhausted"
            remaining.sort(
                key=lambda item: (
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
    ) -> GraphNode | None:
        assert self._graph is not None
        candidates: list[tuple[float, float, int, GraphNode]] = []
        for edge, nbr in self._graph.neighbors(exhausted_seed.id):
            if not self._has_unsaid(nbr, graph_has_facts=graph_has_facts):
                continue
            nbr_idx = self._node_idx_by_id.get(nbr.id, 0)
            rel = relevances[nbr_idx] if nbr_idx < len(relevances) else 0.0
            score = self._score_neighbor(edge, nbr, rel)
            candidates.append((score, rel, nbr_idx, nbr))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return candidates[0][3]

    @staticmethod
    def _node_display_facts(node: GraphNode, *, max_items: int = 3) -> list[str]:
        """Return spoken-friendly lines for a node respecting `mention_count` & `covered`."""
        unsaid = [_clean_spoken_line(f) for f in node.unsaid_facts() if _clean_spoken_line(f)]
        if node.mention_count >= 1:
            # Previously mentioned node: surface ONLY uncovered FactItems (never repeat summary)
            return unsaid[:max_items]

        lines: list[str] = []
        seen_keys: set[str] = set()
        summary = _clean_spoken_line(node.summary)
        if summary and not any(_norm_key(summary) == _norm_key(u) for u in unsaid[:max_items]):
            sk = _norm_key(summary)
            if sk:
                seen_keys.add(sk)
                lines.append(summary)
        for fact in unsaid:
            fk = _norm_key(fact)
            if not fk or fk in seen_keys:
                continue
            seen_keys.add(fk)
            lines.append(fact)
            if len(lines) >= max_items + (1 if summary and summary in lines else 0):
                break
        return lines[: max_items + 1]

    def retrieve_subgraph(
        self,
        query: str,
        *,
        prev_seed_id: str = "",
        max_neighbors: int = 2,
        max_tokens: int = 220,
        turn_id: int | None = None,
        emit_event: bool = True,
    ) -> RetrievedSubgraph | None:
        """Retrieve a compact 1-hop subgraph around the active topic (`<= max_tokens`)."""
        t0 = time.perf_counter()
        if self._graph is None or not self._nodes:
            return None

        graph_has_facts = any(bool(n.facts) for n in self._nodes)
        if not any(self._has_unsaid(n, graph_has_facts=graph_has_facts) for n in self._nodes):
            return None

        cleaned_query = strip_fillers(query or "").strip()
        q_content = _content_tokens(cleaned_query)
        relevances, cosines, norm_bm25s = self._compute_node_relevances_detailed(cleaned_query)

        seed, selection_reason = self._select_seed_node_with_reason(
            relevances,
            q_content_count=len(q_content),
            prev_seed_id=prev_seed_id,
            graph_has_facts=graph_has_facts,
        )
        if seed is None:
            return None

        # Score ALL 1-hop neighbors (capturing dropped candidates too for White-Box telemetry)
        scored_neighbors: list[tuple[float, float, int, GraphEdge, GraphNode]] = []
        raw_neighbor_records: list[dict[str, Any]] = []
        for edge, nbr in self._graph.neighbors(seed.id):
            if nbr.id == seed.id:
                continue
            nbr_idx = self._node_idx_by_id.get(nbr.id, 0)
            rel = relevances[nbr_idx] if nbr_idx < len(relevances) else 0.0
            edge_score = EDGE_PRIORITY.get(edge.rel, 0.50) * max(0.0, min(1.0, float(edge.weight)))
            novelty = self._novelty(nbr)
            total_score = self._score_neighbor(edge, nbr, rel)
            has_unsaid = self._has_unsaid(nbr, graph_has_facts=graph_has_facts)

            drop_reason: str | None = None
            if not has_unsaid:
                drop_reason = "no_unsaid_facts"
            elif max_neighbors <= 0:
                drop_reason = "max_neighbors_zero"
            elif rel < RELEVANCE_FLOOR:
                drop_reason = "below_relevance_floor_0.32"
            else:
                scored_neighbors.append((total_score, rel, nbr_idx, edge, nbr))

            raw_neighbor_records.append(
                {
                    "node_id": nbr.id,
                    "title": nbr.title,
                    "rel": edge.rel,
                    "weight": round(float(edge.weight), 3),
                    "relevance": round(rel, 4),
                    "edge_score": round(edge_score, 4),
                    "novelty": round(novelty, 4),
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

        # Build compact spoken-friendly serialization strictly within `max_tokens`
        seed_lines = self._node_display_facts(seed, max_items=3)
        seed_unsaid_list = seed.unsaid_facts()
        seed_unsaid_fact = (
            _clean_spoken_line(seed_unsaid_list[0])
            if seed_unsaid_list
            else (_clean_spoken_line(seed.summary) if seed.mention_count == 0 else "")
        )

        out_lines: list[str] = [f"Main topic — {seed.title}:"]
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
            rel_label = _REL_SPOKEN_LABEL.get(edge.rel, edge.rel.replace("_", " "))
            header = f"Related ({rel_label}) — {nbr.title}:"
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

        retrieval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ranked_seed_indices = sorted(
            range(len(self._nodes)),
            key=lambda i: (-relevances[i], i),
        )[:6]
        seed_candidates = [
            {
                "node_id": self._nodes[i].id,
                "title": self._nodes[i].title,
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
            "selection_reason": selection_reason,
            "seed_candidates": seed_candidates,
            "neighbor_candidates": raw_neighbor_records,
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
        )

    def mark_covered(
        self,
        spoken_text: str,
        *,
        is_turn_end: bool = False,
        turn_id: int | None = None,
    ) -> list[str]:
        """Mark matching `FactItem`s as covered (`< 2ms`); bump `mention_count` only at `TURN_END`.

        Skips utterances with `< 4` cleaned words so short interims never prematurely mark facts.
        Returns the list of newly covered `FactItem.text` strings.
        """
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
            # Skip already-covered facts during interims; still check at turn_end so mention_count updates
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
                if not fact.covered:
                    fact.covered = True
                    ft = fact.text
                    newly_covered.append(ft)
                    if self._event_bus is not None:
                        matched_by = "token_overlap" if lexical_match else "cosine"
                        score = lexical_score if lexical_match else cos_score
                        newly_covered_events.append((node_idx, local_idx, ft, matched_by, score))

        if is_turn_end:
            # Also check title/summary match for nodes not yet matched via facts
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
        """Zero-fill all embedding arrays, wipe underlying `KnowledgeGraph`, and clear caches (`FR-15`)."""
        t0 = time.perf_counter()
        self._clear_index_only()
        if self._graph is not None:
            self._graph.wipe()
            self._graph = None
        return round((time.perf_counter() - t0) * 1000.0, 3)
