import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Edge,
  type EdgeMouseHandler,
  type NodeMouseHandler,
  type OnNodeDrag,
} from '@xyflow/react';
import { ArrowRight, Maximize2, Search, X } from 'lucide-react';
import { useInspectorStore } from '../../store/useInspectorStore';
import type { GraphEdgeData, GraphNodeData } from '../../types/inspector';
import {
  changeTagLabel,
  changeTagTone,
  factLinkRelLabel,
  factTypeLabel,
  formatFixed,
  formatScore,
  nodeTypeLabel,
  normalizeFact,
  originLabel,
} from '../../utils/format';
import { SectionHeader } from '../common/SectionHeader';
import { StatusDot } from '../common/StatusDot';
import { TermHint } from '../common/TermHint';
import { GraphNodeCard, type KgFlowNode } from './GraphNodeCard';

const NODE_TYPES = { kgNode: GraphNodeCard };

type GraphSelection =
  | { kind: 'node'; nodeId: string }
  | { kind: 'edge'; edgeId: string }
  | null;

interface EdgeMeta {
  edgeId: string;
  edge: GraphEdgeData;
  srcNode?: GraphNodeData;
  dstNode?: GraphNodeData;
}

/**
 * Deterministic spacious left-to-right topological layered layout with barycenter
 * row ordering to minimize edge crossings and prevent node/edge collisions.
 */
function computeLayeredPositions(
  nodes: GraphNodeData[],
  edges: GraphEdgeData[],
  seedId?: string | null,
): Record<string, { x: number; y: number }> {
  const positions: Record<string, { x: number; y: number }> = {};
  if (nodes.length === 0) return positions;
  if (nodes.length === 1) {
    positions[nodes[0].id] = { x: 120, y: 160 };
    return positions;
  }

  const nodeIds = new Set(nodes.map((n) => n.id));
  const outMap = new Map<string, string[]>();
  const inMap = new Map<string, string[]>();
  for (const n of nodes) {
    outMap.set(n.id, []);
    inMap.set(n.id, []);
  }
  for (const e of edges) {
    if (nodeIds.has(e.src) && nodeIds.has(e.dst) && e.src !== e.dst) {
      outMap.get(e.src)!.push(e.dst);
      inMap.get(e.dst)!.push(e.src);
    }
  }

  // Assign columns via BFS from roots (in-degree 0, prioritizing seedId)
  const layerOf = new Map<string, number>();
  const roots = nodes
    .filter((n) => (inMap.get(n.id)?.length ?? 0) === 0)
    .sort((a, b) => {
      if (a.id === seedId) return -1;
      if (b.id === seedId) return 1;
      return (outMap.get(b.id)?.length ?? 0) - (outMap.get(a.id)?.length ?? 0) || a.id.localeCompare(b.id);
    });

  const queue: string[] = [];
  if (roots.length > 0) {
    for (const r of roots) {
      layerOf.set(r.id, 0);
      queue.push(r.id);
    }
  } else {
    const startId = seedId && nodeIds.has(seedId) ? seedId : nodes[0].id;
    layerOf.set(startId, 0);
    queue.push(startId);
  }

  while (queue.length > 0) {
    const cur = queue.shift()!;
    const curLayer = layerOf.get(cur) ?? 0;
    for (const nxt of outMap.get(cur) ?? []) {
      const prev = layerOf.get(nxt);
      if (prev === undefined) {
        layerOf.set(nxt, curLayer + 1);
        queue.push(nxt);
      }
    }
  }

  // Handle disconnected or cyclic leftover nodes
  for (const n of nodes) {
    if (!layerOf.has(n.id)) {
      const incoming = (inMap.get(n.id) ?? []).map((id) => layerOf.get(id)).filter((v): v is number => v !== undefined);
      const outgoing = (outMap.get(n.id) ?? []).map((id) => layerOf.get(id)).filter((v): v is number => v !== undefined);
      if (incoming.length > 0) {
        layerOf.set(n.id, Math.max(...incoming) + 1);
      } else if (outgoing.length > 0) {
        layerOf.set(n.id, Math.max(0, Math.min(...outgoing) - 1));
      } else {
        layerOf.set(n.id, 0);
      }
    }
  }

  // Group nodes by column
  const columns = new Map<number, string[]>();
  for (const n of nodes) {
    const col = layerOf.get(n.id) ?? 0;
    if (!columns.has(col)) columns.set(col, []);
    columns.get(col)!.push(n.id);
  }

  const sortedCols = [...columns.keys()].sort((a, b) => a - b);

  // If everything collapsed into 1 tall column (> 4 nodes), split gracefully into balanced columns
  if (sortedCols.length === 1 && nodes.length > 4) {
    const all = columns.get(sortedCols[0])!;
    columns.clear();
    const perCol = Math.ceil(all.length / 3);
    all.forEach((id, idx) => {
      const c = Math.floor(idx / perCol);
      if (!columns.has(c)) columns.set(c, []);
      columns.get(c)!.push(id);
    });
  }

  const finalCols = [...columns.keys()].sort((a, b) => a - b);
  const rankInCol = new Map<string, number>();

  // Order each column by barycenter of neighbors in preceding column to reduce crossings
  finalCols.forEach((col, colIdx) => {
    const list = columns.get(col)!;
    if (colIdx === 0) {
      list.sort((a, b) => {
        if (a === seedId) return -1;
        if (b === seedId) return 1;
        return (outMap.get(b)?.length ?? 0) - (outMap.get(a)?.length ?? 0) || a.localeCompare(b);
      });
    } else {
      const barycenter = (id: string) => {
        const parents = (inMap.get(id) ?? []).filter((p) => rankInCol.has(p));
        if (parents.length === 0) return 999;
        return parents.reduce((acc, p) => acc + (rankInCol.get(p) ?? 0), 0) / parents.length;
      };
      list.sort((a, b) => barycenter(a) - barycenter(b) || a.localeCompare(b));
    }
    list.forEach((id, idx) => rankInCol.set(id, idx));
  });

  // Generous architectural spacing (dx >= 340, dy >= 180)
  const DX = 350;
  const DY = 185;
  const maxRows = Math.max(...finalCols.map((c) => columns.get(c)!.length), 1);
  const totalHeight = (maxRows - 1) * DY;

  finalCols.forEach((col, colIdx) => {
    const list = columns.get(col)!;
    const colHeight = (list.length - 1) * DY;
    const yStart = Math.round((totalHeight - colHeight) / 2) + 60;
    list.forEach((id, rowIdx) => {
      // Slight vertical stagger across alternating columns prevents horizontal edges cutting through middle cards
      const stagger = list.length === 1 && colIdx % 2 === 1 ? 18 : 0;
      positions[id] = {
        x: 60 + colIdx * DX,
        y: yStart + rowIdx * DY + stagger,
      };
    });
  });

  return positions;
}

/**
 * Pick the cleanest directional source/target handles based on actual relative node positions.
 */
function pickDirectionalHandles(
  srcPos: { x: number; y: number },
  dstPos: { x: number; y: number },
): { sourceHandle: string; targetHandle: string } {
  const dx = dstPos.x - srcPos.x;
  const dy = dstPos.y - srcPos.y;
  if (Math.abs(dx) >= Math.abs(dy) * 0.75) {
    return dx >= 0
      ? { sourceHandle: 'right-s', targetHandle: 'left-t' }
      : { sourceHandle: 'left-s', targetHandle: 'right-t' };
  }
  return dy >= 0
    ? { sourceHandle: 'bottom-s', targetHandle: 'top-t' }
    : { sourceHandle: 'top-s', targetHandle: 'bottom-t' };
}

const InteractiveGraphInner: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const selectedTurnId = useInspectorStore((s) => s.selectedTurnId);
  const { fitView } = useReactFlow();

  const [selection, setSelection] = useState<GraphSelection>(null);
  const [highlightedFactId, setHighlightedFactId] = useState<string | null>(null);
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [stateFilter, setStateFilter] = useState<'all' | 'active' | 'changes' | 'covered'>('all');
  const [userPositions, setUserPositions] = useState<Record<string, { x: number; y: number }>>({});

  const resolveNodeChangeState = useCallback((node: GraphNodeData): 'gap' | 'override' | 'final' | null => {
    const direct = (node.change || '').toLowerCase();
    if (direct === 'gap' || direct === 'override' || direct === 'final') return direct;
    let foundOverride = false;
    let foundFinal = false;
    for (const rawFact of node.facts || []) {
      const f = normalizeFact(rawFact);
      const c = (f.change || '').toLowerCase();
      if (c === 'gap') return 'gap';
      if (c === 'override') foundOverride = true;
      if (c === 'final') foundFinal = true;
    }
    if (foundOverride) return 'override';
    if (foundFinal) return 'final';
    return null;
  }, []);

  const graph = data.graph;

  // Determine active retrieval context from selected turn (or latest turn with retrieval)
  const activeRetrieval = useMemo(() => {
    if (selectedTurnId !== null && data.turnsById[selectedTurnId]?.retrieval) {
      return data.turnsById[selectedTurnId].retrieval;
    }
    for (let i = data.turnOrder.length - 1; i >= 0; i -= 1) {
      const r = data.turnsById[data.turnOrder[i]]?.retrieval;
      if (r) return r;
    }
    return undefined;
  }, [data.turnsById, data.turnOrder, selectedTurnId]);

  const seedId = activeRetrieval?.selected_seed_id ?? null;

  const neighborMap = useMemo(() => {
    const map = new Map<
      string,
      {
        selected: boolean;
        relevance?: number;
        edge_score?: number;
        novelty?: number;
        total_score?: number;
        drop_reason?: string | null;
      }
    >();
    for (const nb of activeRetrieval?.neighbor_candidates ?? []) {
      map.set(nb.node_id, {
        selected: nb.selected,
        relevance: nb.relevance,
        edge_score: nb.edge_score ?? nb.weight,
        novelty: nb.novelty,
        total_score: nb.total_score,
        drop_reason: nb.drop_reason,
      });
    }
    return map;
  }, [activeRetrieval]);

  const nodeById = useMemo(() => {
    const map = new Map<string, GraphNodeData>();
    for (const n of graph?.nodes ?? []) {
      map.set(n.id, n);
    }
    return map;
  }, [graph?.nodes]);

  const factIndex = useMemo(() => {
    const map = new Map<
      string,
      { nodeId: string; nodeTitle: string; factIndex: number; text: string; factType: string }
    >();
    for (const n of graph?.nodes ?? []) {
      (n.facts || []).forEach((rawFact, idx) => {
        const fact = normalizeFact(rawFact);
        const fid = fact.id || `${n.id}_f${idx + 1}`;
        map.set(fid, {
          nodeId: n.id,
          nodeTitle: n.title,
          factIndex: idx,
          text: fact.text,
          factType: fact.fact_type,
        });
      });
    }
    return map;
  }, [graph?.nodes]);

  const edgeMetaById = useMemo(() => {
    const map = new Map<string, EdgeMeta>();
    (graph?.edges ?? []).forEach((e, idx) => {
      const edgeId = `e-${e.src}-${e.dst}-${idx}`;
      map.set(edgeId, {
        edgeId,
        edge: e,
        srcNode: nodeById.get(e.src),
        dstNode: nodeById.get(e.dst),
      });
    });
    return map;
  }, [graph?.edges, nodeById]);

  const adjacencyMap = useMemo(() => {
    const adj = new Map<string, Set<string>>();
    for (const e of graph?.edges ?? []) {
      if (!adj.has(e.src)) adj.set(e.src, new Set());
      if (!adj.has(e.dst)) adj.set(e.dst, new Set());
      adj.get(e.src)!.add(e.dst);
      adj.get(e.dst)!.add(e.src);
    }
    return adj;
  }, [graph?.edges]);

  const focusedNodeId = selection?.kind === 'node' ? selection.nodeId : null;
  const selectedEdgeId = selection?.kind === 'edge' ? selection.edgeId : null;
  const selectedEdgeMeta = selectedEdgeId ? edgeMetaById.get(selectedEdgeId) ?? null : null;

  const highlightedNodesSet = useMemo(() => {
    if (focusedNodeId) {
      const set = new Set<string>([focusedNodeId]);
      for (const nb of adjacencyMap.get(focusedNodeId) ?? []) {
        set.add(nb);
      }
      return set;
    }
    if (selectedEdgeMeta) {
      return new Set<string>([selectedEdgeMeta.edge.src, selectedEdgeMeta.edge.dst]);
    }
    return null;
  }, [focusedNodeId, selectedEdgeMeta, adjacencyMap]);

  const basePositions = useMemo(
    () => computeLayeredPositions(graph?.nodes ?? [], graph?.edges ?? [], seedId),
    [graph?.nodes, graph?.edges, seedId],
  );

  const computedFlow = useMemo(() => {
    if (!graph) return { flowNodes: [] as KgFlowNode[], flowEdges: [] as Edge[] };

    const q = searchQuery.trim().toLowerCase();

    const filteredNodes = graph.nodes.filter((n) => {
      if (q) {
        const hay = `${n.id} ${n.title} ${n.summary || ''} ${(n.terms || []).join(' ')}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (stateFilter === 'active') {
        return n.id === seedId || neighborMap.has(n.id);
      }
      if (stateFilter === 'changes') {
        return resolveNodeChangeState(n) !== null;
      }
      if (stateFilter === 'covered') {
        return (n.facts || []).some((f) => normalizeFact(f).covered);
      }
      return true;
    });

    const visibleIds = new Set(filteredNodes.map((n) => n.id));
    const effectivePos: Record<string, { x: number; y: number }> = {};
    for (const n of filteredNodes) {
      effectivePos[n.id] = userPositions[n.id] ?? basePositions[n.id] ?? { x: 100, y: 100 };
    }

    const flowNodes: KgFlowNode[] = filteredNodes.map((n) => {
      const facts = (n.facts || []).map(normalizeFact);
      const coveredCount = facts.filter((f) => f.covered).length;
      const nbInfo = neighborMap.get(n.id);

      let visualState: 'seed' | 'neighbor' | 'dropped' | 'normal' = 'normal';
      let scoreLabel: string | undefined;
      if (n.id === seedId) {
        visualState = 'seed';
        const seedCand = activeRetrieval?.seed_candidates?.find((c) => c.node_id === n.id);
        if (seedCand) scoreLabel = formatScore(seedCand.total_score);
      } else if (nbInfo?.selected) {
        visualState = 'neighbor';
        if (nbInfo.total_score !== undefined) scoreLabel = formatScore(nbInfo.total_score);
      } else if (nbInfo && !nbInfo.selected) {
        visualState = 'dropped';
        if (nbInfo.total_score !== undefined) scoreLabel = formatScore(nbInfo.total_score);
      }

      const dimmed = highlightedNodesSet ? !highlightedNodesSet.has(n.id) : false;
      const changeState = resolveNodeChangeState(n);

      return {
        id: n.id,
        type: 'kgNode',
        position: effectivePos[n.id],
        data: {
          id: n.id,
          title: n.title,
          nodeType: n.node_type,
          summary: n.summary,
          coveredCount,
          totalFacts: facts.length,
          mentionCount: n.mention_count ?? 0,
          sourceRef: n.source_ref,
          visualState,
          changeState,
          ordered: Boolean(n.ordered),
          isFocused: focusedNodeId === n.id,
          dimmed,
          scoreLabel,
        },
      };
    });

    const flowEdges: Edge[] = graph.edges
      .map((e, idx) => ({ e, edgeId: `e-${e.src}-${e.dst}-${idx}` }))
      .filter(({ e }) => visibleIds.has(e.src) && visibleIds.has(e.dst))
      .map(({ e, edgeId }) => {
        const isSelectedEdge = selectedEdgeId === edgeId;
        const isHoveredEdge = hoveredEdgeId === edgeId;
        const connectsFocusedNode =
          focusedNodeId !== null && (e.src === focusedNodeId || e.dst === focusedNodeId);
        const connectsSeedSelected =
          seedId !== null &&
          ((e.src === seedId && neighborMap.get(e.dst)?.selected) ||
            (e.dst === seedId && neighborMap.get(e.src)?.selected));
        const connectsDropped =
          seedId !== null &&
          ((e.src === seedId && neighborMap.get(e.dst)?.selected === false) ||
            (e.dst === seedId && neighborMap.get(e.src)?.selected === false));

        const isActiveFocus = isSelectedEdge || isHoveredEdge || connectsFocusedNode;
        const dimmed =
          (focusedNodeId !== null && !connectsFocusedNode) ||
          (selectedEdgeId !== null && !isSelectedEdge);

        const strokeColor =
          isSelectedEdge || connectsFocusedNode
            ? '#7aa2f7'
            : isHoveredEdge
              ? '#ececef'
              : connectsSeedSelected
                ? '#5fb878'
                : connectsDropped
                  ? '#d9a05b'
                  : 'rgba(255, 255, 255, 0.22)';

        // Avoid label soup: show labels ONLY on selected/hovered/focused-1-hop edges
        // or active seed-connected edges when nothing else is selected
        const showLabel =
          isActiveFocus ||
          (selection === null && (connectsSeedSelected || connectsDropped));

        const { sourceHandle, targetHandle } = pickDirectionalHandles(
          effectivePos[e.src],
          effectivePos[e.dst],
        );

        return {
          id: edgeId,
          source: e.src,
          target: e.dst,
          sourceHandle,
          targetHandle,
          type: 'smoothstep',
          pathOptions: { borderRadius: 14, offset: 24 },
          interactionWidth: 24,
          label: showLabel
            ? `${e.rel}${formatFixed(e.weight, 2) !== '—' ? ` (${formatFixed(e.weight, 2)})` : ''}`
            : undefined,
          animated: isSelectedEdge || connectsFocusedNode || connectsSeedSelected,
          style: {
            stroke: strokeColor,
            strokeWidth: isSelectedEdge ? 2.4 : isActiveFocus || connectsSeedSelected ? 1.8 : 1.25,
            strokeDasharray: connectsDropped ? '5 4' : undefined,
            opacity: dimmed ? 0.12 : 1,
            cursor: 'pointer',
          },
          labelStyle: {
            fill: isActiveFocus ? '#ececef' : '#9494a0',
            fontSize: 10.5,
            fontWeight: isActiveFocus ? 500 : 400,
            fontFamily: 'var(--font-mono)',
          },
          labelBgStyle: {
            fill: '#0e0e11',
            stroke: isActiveFocus ? 'rgba(255, 255, 255, 0.18)' : 'rgba(255, 255, 255, 0.08)',
            strokeWidth: 1,
            fillOpacity: 0.96,
          },
          labelBgPadding: [6, 3] as [number, number],
          labelBgBorderRadius: 4,
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: strokeColor,
            width: 13,
            height: 13,
          },
        };
      });

    return { flowNodes, flowEdges };
  }, [
    graph,
    searchQuery,
    stateFilter,
    seedId,
    neighborMap,
    activeRetrieval,
    highlightedNodesSet,
    focusedNodeId,
    selectedEdgeId,
    hoveredEdgeId,
    selection,
    userPositions,
    basePositions,
    resolveNodeChangeState,
  ]);

  const [nodes, setNodes, onNodesChange] = useNodesState<KgFlowNode>(computedFlow.flowNodes);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(computedFlow.flowEdges);

  useEffect(() => {
    setNodes(computedFlow.flowNodes);
    setEdges(computedFlow.flowEdges);
  }, [computedFlow, setNodes, setEdges]);

  const handleNodeClick: NodeMouseHandler<KgFlowNode> = useCallback((_event, node) => {
    setHighlightedFactId(null);
    setSelection((prev) =>
      prev?.kind === 'node' && prev.nodeId === node.id
        ? null
        : { kind: 'node', nodeId: node.id },
    );
  }, []);

  const handleEdgeClick: EdgeMouseHandler<Edge> = useCallback((_event, edge) => {
    setHighlightedFactId(null);
    setSelection((prev) =>
      prev?.kind === 'edge' && prev.edgeId === edge.id
        ? null
        : { kind: 'edge', edgeId: edge.id },
    );
  }, []);

  const handleFactLinkClick = useCallback(
    (targetFactId: string) => {
      const target = factIndex.get(targetFactId);
      if (!target) {
        setHighlightedFactId(targetFactId);
        return;
      }
      if (target.nodeId !== focusedNodeId) {
        setSelection({ kind: 'node', nodeId: target.nodeId });
      }
      setHighlightedFactId(targetFactId);
    },
    [factIndex, focusedNodeId],
  );

  const handleNodeDragStop: OnNodeDrag<KgFlowNode> = useCallback((_event, node) => {
    setUserPositions((prev) => ({
      ...prev,
      [node.id]: node.position,
    }));
  }, []);

  const focusedNodeData = useMemo(
    () => (focusedNodeId ? nodeById.get(focusedNodeId) ?? null : null),
    [nodeById, focusedNodeId],
  );

  const focusedNodeChangeState = useMemo(
    () => (focusedNodeData ? resolveNodeChangeState(focusedNodeData) : null),
    [focusedNodeData, resolveNodeChangeState],
  );

  const focusedNodeTransitions = useMemo(() => {
    if (!focusedNodeId) return [];
    return (data.changeTransitions || []).filter((ct) => ct.node_id === focusedNodeId);
  }, [data.changeTransitions, focusedNodeId]);

  const focusedConnections = useMemo(() => {
    if (!focusedNodeId || !graph) return { outgoing: [] as Array<{ edgeId: string; otherId: string; otherTitle: string; rel: string; weight?: number }>, incoming: [] as Array<{ edgeId: string; otherId: string; otherTitle: string; rel: string; weight?: number }> };
    const outgoing: Array<{ edgeId: string; otherId: string; otherTitle: string; rel: string; weight?: number }> = [];
    const incoming: Array<{ edgeId: string; otherId: string; otherTitle: string; rel: string; weight?: number }> = [];
    graph.edges.forEach((e, idx) => {
      const edgeId = `e-${e.src}-${e.dst}-${idx}`;
      if (e.src === focusedNodeId) {
        outgoing.push({
          edgeId,
          otherId: e.dst,
          otherTitle: nodeById.get(e.dst)?.title || e.dst,
          rel: e.rel,
          weight: e.weight,
        });
      } else if (e.dst === focusedNodeId) {
        incoming.push({
          edgeId,
          otherId: e.src,
          otherTitle: nodeById.get(e.src)?.title || e.src,
          rel: e.rel,
          weight: e.weight,
        });
      }
    });
    return { outgoing, incoming };
  }, [focusedNodeId, graph, nodeById]);

  // Check if selected edge participated in latest 1-hop retrieval
  const selectedEdgeRetrievalInfo = useMemo(() => {
    if (!selectedEdgeMeta || !activeRetrieval || !seedId) return null;
    const { src, dst } = selectedEdgeMeta.edge;
    if (src === seedId && neighborMap.has(dst)) {
      return {
        targetNodeId: dst,
        targetTitle: nodeById.get(dst)?.title || dst,
        ...neighborMap.get(dst)!,
      };
    }
    if (dst === seedId && neighborMap.has(src)) {
      return {
        targetNodeId: src,
        targetTitle: nodeById.get(src)?.title || src,
        ...neighborMap.get(src)!,
      };
    }
    return null;
  }, [selectedEdgeMeta, activeRetrieval, seedId, neighborMap, nodeById]);

  const hasDrawer = Boolean(focusedNodeData || selectedEdgeMeta);

  return (
    <div className={`graph-main-bento ${hasDrawer ? 'with-drawer' : 'full-canvas'}`}>
      {/* Dominant Interactive Canvas Bento Cell (74%-100% viewport) */}
      <section className="bento-card" aria-label="Đồ thị tri thức tương tác">
        <SectionHeader
          title="Đồ thị tri thức tương tác"
          termHint="1-hop"
          meta={
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 10 }}>
              <StatusDot tone="blue" label="Seed / Override" />
              <StatusDot tone="amber" label="Gap / <0.32" />
              <StatusDot tone="green" label="1-hop / Final" />
              <span className="mono text-muted">
                {graph ? `${graph.nodes.length} nút · ${graph.edges.length} cạnh` : '0 nút'}
              </span>
            </div>
          }
          actions={
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <div style={{ position: 'relative', display: 'inline-flex', alignItems: 'center' }}>
                <Search size={12} style={{ position: 'absolute', left: 7, color: 'var(--text-muted)' }} />
                <input
                  type="text"
                  className="input"
                  placeholder="Tìm nút / thuật ngữ..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  style={{ paddingLeft: 24, width: 150 }}
                />
              </div>
              <div className="seg-group">
                <button
                  type="button"
                  className={`seg-btn ${stateFilter === 'all' ? 'active' : ''}`}
                  onClick={() => setStateFilter('all')}
                >
                  Tất cả
                </button>
                <button
                  type="button"
                  className={`seg-btn ${stateFilter === 'active' ? 'active' : ''}`}
                  onClick={() => setStateFilter('active')}
                >
                  Truy xuất
                </button>
                <button
                  type="button"
                  className={`seg-btn ${stateFilter === 'changes' ? 'active' : ''}`}
                  onClick={() => setStateFilter('changes')}
                >
                  Biến động Live
                </button>
                <button
                  type="button"
                  className={`seg-btn ${stateFilter === 'covered' ? 'active' : ''}`}
                  onClick={() => setStateFilter('covered')}
                >
                  Đã phủ ý
                </button>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => fitView({ padding: 0.18, duration: 240 })}
                title="Thu phóng vừa khung đồ thị"
              >
                <Maximize2 size={12} />
                <span>Vừa khung</span>
              </button>
            </div>
          }
        />

        <div className="bento-card-body no-pad" style={{ position: 'relative' }}>
          {!graph || graph.nodes.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state-title">Chưa có Knowledge Graph trong phiên này</div>
              <div style={{ fontSize: 12 }}>
                Khi nạp tài liệu chuẩn bị hoặc GitHub context, đồ thị node–edge sẽ tự động hiển thị tại đây.
              </div>
            </div>
          ) : (
            <>
              <ReactFlow
                nodes={nodes}
                edges={edges}
                nodeTypes={NODE_TYPES}
                onNodesChange={onNodesChange}
                onEdgesChange={onEdgesChange}
                onNodeClick={handleNodeClick}
                onEdgeClick={handleEdgeClick}
                onEdgeMouseEnter={(_e, edge) => setHoveredEdgeId(edge.id)}
                onEdgeMouseLeave={() => setHoveredEdgeId(null)}
                onNodeDragStop={handleNodeDragStop}
                onPaneClick={() => {
                  setSelection(null);
                  setHighlightedFactId(null);
                }}
                fitView
                fitViewOptions={{ padding: 0.2 }}
                minZoom={0.25}
                maxZoom={2}
                proOptions={{ hideAttribution: true }}
              >
                <Background
                  variant={BackgroundVariant.Dots}
                  gap={22}
                  size={1}
                  color="rgba(255, 255, 255, 0.065)"
                />
                <Controls showInteractive={false} />
                <MiniMap
                  nodeColor={(n) => {
                    const nd = n.data as KgFlowNode['data'];
                    if (nd?.changeState === 'gap') return '#d9a05b';
                    if (nd?.changeState === 'override') return '#7aa2f7';
                    if (nd?.changeState === 'final') return '#5fb878';
                    const st = nd?.visualState;
                    if (st === 'seed') return '#7aa2f7';
                    if (st === 'neighbor') return '#5fb878';
                    if (st === 'dropped') return '#d9a05b';
                    return '#3f3f48';
                  }}
                  maskColor="rgba(11, 11, 13, 0.78)"
                />
              </ReactFlow>

              {!hasDrawer && (
                <div
                  style={{
                    position: 'absolute',
                    left: 14,
                    bottom: 12,
                    fontSize: 11.5,
                    color: 'var(--text-muted)',
                    background: 'rgba(18, 18, 21, 0.88)',
                    border: '1px solid var(--border)',
                    borderRadius: 4,
                    padding: '4px 9px',
                    pointerEvents: 'none',
                  }}
                >
                  Nhấn vào bất kỳ nút hoặc cạnh nào để xem chi tiết · Rê chuột lên cạnh để hiện nhãn quan hệ
                </div>
              )}
            </>
          )}
        </div>
      </section>

      {/* Slide-in Detail Bento Panel: Node Inspector OR Edge Inspector */}
      {focusedNodeData && (
        <aside className="bento-card" aria-label="Chi tiết nút đồ thị" data-inspector-panel="node">
          <SectionHeader
            title={focusedNodeData.title}
            actions={
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                aria-label="Đóng chi tiết"
                onClick={() => setSelection(null)}
              >
                <X size={13} />
              </button>
            }
          />
          <div className="bento-card-body">
            {/* Metadata (flat hairline section) */}
            <div className="flat-section">
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '6px 12px', fontSize: 12 }}>
                <div>
                  <div className="text-muted" style={{ fontSize: 11 }}>ID nút</div>
                  <div className="mono text-primary">{focusedNodeData.id}</div>
                </div>
                <div>
                  <div className="text-muted" style={{ fontSize: 11 }}>Loại nút (6 chuẩn xuyên ngành)</div>
                  <div className="text-primary">
                    {nodeTypeLabel(focusedNodeData.node_type)}
                    {focusedNodeData.ordered ? ' · có thứ tự' : ''}
                  </div>
                </div>
                <div>
                  <div className="text-muted" style={{ fontSize: 11 }}>
                    <TermHint term="Origin" label="Nguồn gốc" />
                  </div>
                  <div className="text-primary">{originLabel(focusedNodeData.origin)}</div>
                </div>
                <div>
                  <div className="text-muted" style={{ fontSize: 11 }}>Nguồn tham chiếu / Nhắc lại</div>
                  <div className="mono text-primary">
                    {focusedNodeData.source_ref || '—'} · {focusedNodeData.mention_count ?? 0} lần
                  </div>
                </div>
              </div>

              {focusedNodeChangeState && (
                <div
                  style={{
                    marginTop: 10,
                    paddingLeft: 10,
                    borderLeft: `2px solid var(--${changeTagTone(focusedNodeChangeState)})`,
                    fontSize: 12,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginBottom: 4 }}>
                    <StatusDot
                      tone={changeTagTone(focusedNodeChangeState)}
                      label={changeTagLabel(focusedNodeChangeState)}
                    />
                    <TermHint term="Change" />
                  </div>
                  {(focusedNodeData.doc_value || focusedNodeData.live_value) && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 3, fontSize: 11.5 }}>
                      <div className="text-secondary">
                        Tài liệu gốc (Doc): <strong className="text-primary">{focusedNodeData.doc_value || '—'}</strong>
                      </div>
                      <div className="text-secondary">
                        Thực tế cuộc họp (Live): <strong className="text-primary">{focusedNodeData.live_value || '—'}</strong>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {focusedNodeData.summary && (
                <div style={{ marginTop: 10, fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                  {focusedNodeData.summary}
                </div>
              )}
            </div>

            {/* Complete FactItem Sub-Graph List with id, fact_type, links & Doc <-> Live comparison */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <TermHint
                    term="Sub-Graph"
                    label={`Danh sách FactItem (${focusedNodeData.facts.filter((f) => normalizeFact(f).covered).length}/${focusedNodeData.facts.length} đã phủ)`}
                  />
                </span>
                {focusedNodeData.facts.some((f) => normalizeFact(f).links.length > 0) && (
                  <TermHint term="Fact Links" label="Liên kết" />
                )}
              </div>
              <div style={{ display: 'flex', flexDirection: 'column' }}>
                {focusedNodeData.facts.map((rawFact, idx) => {
                  const fact = normalizeFact(rawFact);
                  const effectiveFactId = fact.id || `${focusedNodeData.id}_f${idx + 1}`;
                  const typeLabel = factTypeLabel(fact.fact_type);
                  const factChange = fact.change ? changeTagLabel(fact.change) : '';
                  const factChangeTone = changeTagTone(fact.change);
                  const isHighlighted = highlightedFactId === effectiveFactId;
                  return (
                    <div
                      key={effectiveFactId}
                      className="flat-row"
                      data-fact-id={effectiveFactId}
                      style={{
                        fontSize: 12,
                        background: isHighlighted ? 'var(--blue-bg)' : undefined,
                        borderLeft: isHighlighted ? '2px solid var(--blue)' : undefined,
                        paddingLeft: isHighlighted ? 8 : undefined,
                        borderRadius: isHighlighted ? 3 : undefined,
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'flex-start', gap: 7 }}>
                        <span
                          className={`status-dot ${
                            fact.change ? `dot-${factChangeTone}` : fact.covered ? 'dot-green' : 'dot-muted'
                          }`}
                          style={{ marginTop: 6 }}
                        />
                        <div style={{ flex: 1, minWidth: 0 }}>
                          <div
                            style={{
                              display: 'flex',
                              alignItems: 'baseline',
                              justifyContent: 'space-between',
                              gap: 8,
                              marginBottom: 2,
                              fontSize: 11,
                            }}
                          >
                            <span className="mono text-muted">{effectiveFactId}</span>
                            {typeLabel && <span className="text-secondary">{typeLabel}</span>}
                          </div>

                          <div
                            style={{
                              color: fact.superseded
                                ? 'var(--text-muted)'
                                : fact.covered
                                  ? 'var(--text-primary)'
                                  : 'var(--text-secondary)',
                              textDecoration: fact.superseded ? 'line-through' : undefined,
                            }}
                          >
                            {focusedNodeData.ordered ? `${idx + 1}. ` : ''}
                            {fact.text}
                            {fact.superseded ? ' (đã thay thế)' : ''}
                          </div>
                          {factChange && (
                            <div
                              className={`text-${factChangeTone}`}
                              style={{ fontSize: 11, fontWeight: 500, marginTop: 2 }}
                            >
                              {factChange}
                              {fact.origin ? ` · ${originLabel(fact.origin)}` : ''}
                            </div>
                          )}
                          {(fact.doc_value || fact.live_value) && (
                            <div
                              style={{
                                marginTop: 4,
                                paddingLeft: 8,
                                borderLeft: `1px solid var(--${factChangeTone}-border)`,
                                fontSize: 11.5,
                                color: 'var(--text-secondary)',
                              }}
                            >
                              <div>Doc: <span className="text-primary">{fact.doc_value || '—'}</span></div>
                              <div>Live: <span className="text-primary">{fact.live_value || '—'}</span></div>
                            </div>
                          )}

                          {fact.links.length > 0 && (
                            <div
                              style={{
                                marginTop: 5,
                                paddingLeft: 8,
                                borderLeft: '1px solid var(--border)',
                                display: 'flex',
                                flexDirection: 'column',
                                gap: 3,
                              }}
                            >
                              {fact.links.map((lk, lIdx) => {
                                const target = factIndex.get(lk.target_id);
                                const isCrossNode = Boolean(target && target.nodeId !== focusedNodeData.id);
                                return (
                                  <button
                                    key={`${lk.target_id}-${lIdx}`}
                                    type="button"
                                    className="btn-ghost"
                                    style={{
                                      padding: '2px 4px',
                                      textAlign: 'left',
                                      fontSize: 11,
                                      border: 'none',
                                      cursor: 'pointer',
                                      display: 'flex',
                                      alignItems: 'baseline',
                                      gap: 6,
                                      color: 'var(--text-secondary)',
                                    }}
                                    title={
                                      target
                                        ? `${isCrossNode ? `Chuyển sang nút "${target.nodeTitle}" · ` : ''}${target.text}`
                                        : `Tới ${lk.target_id}`
                                    }
                                    onClick={() => handleFactLinkClick(lk.target_id)}
                                  >
                                    <span className="text-blue" style={{ flexShrink: 0 }}>
                                      {factLinkRelLabel(lk.rel)}
                                    </span>
                                    <span className="mono text-primary" style={{ flexShrink: 0 }}>
                                      {lk.target_id}
                                    </span>
                                    {target && (
                                      <span
                                        className="text-muted"
                                        style={{
                                          overflow: 'hidden',
                                          textOverflow: 'ellipsis',
                                          whiteSpace: 'nowrap',
                                        }}
                                      >
                                        {isCrossNode ? `[${target.nodeTitle}] ` : ''}
                                        {target.text}
                                      </span>
                                    )}
                                  </button>
                                );
                              })}
                            </div>
                          )}

                          <div style={{ fontSize: 11, marginTop: 3, color: fact.covered ? 'var(--green)' : 'var(--text-muted)' }}>
                            {fact.covered
                              ? `Đã phủ${fact.turn_id ? ` ở lượt #${fact.turn_id}` : ''}${fact.matched_by ? ` · ${fact.matched_by}` : ''}${fact.score !== undefined ? ` (${formatScore(fact.score)})` : ''}`
                              : 'Chưa đề cập trong cuộc họp'}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Live Change Transition History for this Node */}
            {focusedNodeTransitions.length > 0 && (
              <div className="flat-section">
                <div className="flat-section-title">
                  <TermHint term="Change" label={`Lịch sử chuyển trạng thái (${focusedNodeTransitions.length})`} />
                </div>
                {focusedNodeTransitions.map((ct, idx) => (
                  <div key={idx} className="flat-row" style={{ fontSize: 11.5 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                      <span className={`text-${changeTagTone(ct.to_change)}`}>
                        {ct.from_change ? `${ct.from_change} → ` : ''}
                        {changeTagLabel(ct.to_change) || ct.to_change || '—'}
                      </span>
                      <span className="mono text-muted">
                        {ct.turn_id ? `Lượt #${ct.turn_id}` : ''}
                      </span>
                    </div>
                    {(ct.doc_value || ct.live_value) && (
                      <div className="text-secondary" style={{ marginTop: 2 }}>
                        Doc: {ct.doc_value || '—'} ↔ Live: {ct.live_value || '—'}
                      </div>
                    )}
                    {ct.reason && <div className="text-muted" style={{ marginTop: 2 }}>{ct.reason}</div>}
                  </div>
                ))}
              </div>
            )}

            {/* Attached Terms */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span>Thuật ngữ gắn với nút ({focusedNodeData.terms?.length ?? 0})</span>
              </div>
              <div className="mono text-secondary" style={{ fontSize: 11.5, lineHeight: 1.7 }}>
                {focusedNodeData.terms && focusedNodeData.terms.length > 0
                  ? focusedNodeData.terms.join('  ·  ')
                  : 'Không có thuật ngữ riêng'}
              </div>
            </div>

            {/* Clickable 1-hop Incoming & Outgoing Connections */}
            <div className="flat-section">
              <div className="flat-section-title">
                <TermHint
                  term="1-hop"
                  label={`Kết nối 1-hop (${focusedConnections.outgoing.length + focusedConnections.incoming.length})`}
                />
              </div>

              {focusedConnections.outgoing.length === 0 && focusedConnections.incoming.length === 0 ? (
                <div className="text-muted" style={{ fontSize: 12 }}>Nút độc lập, chưa có cạnh nối.</div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {focusedConnections.outgoing.length > 0 && (
                    <div>
                      <div className="text-muted" style={{ fontSize: 11, marginBottom: 4 }}>Đi ra (Outgoing)</div>
                      {focusedConnections.outgoing.map((c) => (
                        <div
                          key={c.edgeId}
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 6,
                            padding: '5px 0',
                            borderBottom: '1px solid var(--border-subtle)',
                            fontSize: 12,
                          }}
                        >
                          <button
                            type="button"
                            className="btn-ghost"
                            style={{ padding: '2px 4px', textAlign: 'left', color: 'var(--text-primary)', border: 'none', cursor: 'pointer', flex: 1 }}
                            onClick={() => setSelection({ kind: 'node', nodeId: c.otherId })}
                          >
                            → {c.otherTitle}
                          </button>
                          <button
                            type="button"
                            className="btn-ghost mono"
                            style={{ padding: '2px 5px', fontSize: 11, color: 'var(--text-secondary)', border: 'none', cursor: 'pointer' }}
                            title="Xem chi tiết cạnh này"
                            onClick={() => setSelection({ kind: 'edge', edgeId: c.edgeId })}
                          >
                            {c.rel}{formatFixed(c.weight, 2) !== '—' ? ` (${formatFixed(c.weight, 2)})` : ''}
                          </button>
                        </div>
                      ))}
                    </div>
                  )}

                  {focusedConnections.incoming.length > 0 && (
                    <div style={{ marginTop: focusedConnections.outgoing.length > 0 ? 6 : 0 }}>
                      <div className="text-muted" style={{ fontSize: 11, marginBottom: 4 }}>Đi vào (Incoming)</div>
                      {focusedConnections.incoming.map((c) => (
                        <div
                          key={c.edgeId}
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 6,
                            padding: '5px 0',
                            borderBottom: '1px solid var(--border-subtle)',
                            fontSize: 12,
                          }}
                        >
                          <button
                            type="button"
                            className="btn-ghost"
                            style={{ padding: '2px 4px', textAlign: 'left', color: 'var(--text-primary)', border: 'none', cursor: 'pointer', flex: 1 }}
                            onClick={() => setSelection({ kind: 'node', nodeId: c.otherId })}
                          >
                            ← {c.otherTitle}
                          </button>
                          <button
                            type="button"
                            className="btn-ghost mono"
                            style={{ padding: '2px 5px', fontSize: 11, color: 'var(--text-secondary)', border: 'none', cursor: 'pointer' }}
                            title="Xem chi tiết cạnh này"
                            onClick={() => setSelection({ kind: 'edge', edgeId: c.edgeId })}
                          >
                            {c.rel}{formatFixed(c.weight, 2) !== '—' ? ` (${formatFixed(c.weight, 2)})` : ''}
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        </aside>
      )}

      {selectedEdgeMeta && (
        <aside className="bento-card" aria-label="Chi tiết cạnh đồ thị" data-inspector-panel="edge">
          <SectionHeader
            title="Chi tiết quan hệ (Cạnh)"
            actions={
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                aria-label="Đóng chi tiết cạnh"
                onClick={() => setSelection(null)}
              >
                <X size={13} />
              </button>
            }
          />
          <div className="bento-card-body">
            {/* Exact src -> rel -> dst header */}
            <div className="flat-section">
              <div className="text-muted" style={{ fontSize: 11, marginBottom: 6 }}>Quan hệ có hướng</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <button
                  type="button"
                  className="btn"
                  style={{ justifyContent: 'space-between', width: '100%', textAlign: 'left', padding: '7px 10px' }}
                  onClick={() => setSelection({ kind: 'node', nodeId: selectedEdgeMeta.edge.src })}
                >
                  <span>{selectedEdgeMeta.srcNode?.title || selectedEdgeMeta.edge.src}</span>
                  <span className="mono text-muted" style={{ fontSize: 11 }}>Nguồn</span>
                </button>

                <div style={{ display: 'flex', alignItems: 'center', gap: 8, paddingLeft: 10 }}>
                  <ArrowRight size={13} className="text-blue" />
                  <strong className="mono text-blue">{selectedEdgeMeta.edge.rel}</strong>
                  <span className="mono text-secondary" style={{ fontSize: 11.5 }}>
                    · trọng số {formatFixed(selectedEdgeMeta.edge.weight, 2)}
                  </span>
                </div>

                <button
                  type="button"
                  className="btn"
                  style={{ justifyContent: 'space-between', width: '100%', textAlign: 'left', padding: '7px 10px' }}
                  onClick={() => setSelection({ kind: 'node', nodeId: selectedEdgeMeta.edge.dst })}
                >
                  <span>{selectedEdgeMeta.dstNode?.title || selectedEdgeMeta.edge.dst}</span>
                  <span className="mono text-muted" style={{ fontSize: 11 }}>Đích</span>
                </button>
              </div>
            </div>

            {/* Technical attributes */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span>Thuộc tính cạnh</span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px 12px', fontSize: 12 }}>
                <div>
                  <div className="text-muted" style={{ fontSize: 11 }}>ID nguồn (src)</div>
                  <div className="mono">{selectedEdgeMeta.edge.src}</div>
                </div>
                <div>
                  <div className="text-muted" style={{ fontSize: 11 }}>ID đích (dst)</div>
                  <div className="mono">{selectedEdgeMeta.edge.dst}</div>
                </div>
                <div>
                  <div className="text-muted" style={{ fontSize: 11 }}>Loại quan hệ (rel)</div>
                  <div className="mono">{selectedEdgeMeta.edge.rel}</div>
                </div>
                <div>
                  <div className="text-muted" style={{ fontSize: 11 }}>Trọng số (weight)</div>
                  <div className="mono">
                    {formatFixed(selectedEdgeMeta.edge.weight, 2)}
                  </div>
                </div>
              </div>
            </div>

            {/* 1-Hop Retrieval Participation Audit */}
            <div className="flat-section">
              <div className="flat-section-title">
                <TermHint term="Relevance Floor" label="Trạng thái trong truy xuất 1-hop gần nhất" />
              </div>

              {selectedEdgeRetrievalInfo ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10, fontSize: 12 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <StatusDot
                      tone={selectedEdgeRetrievalInfo.selected ? 'green' : 'amber'}
                      label={
                        selectedEdgeRetrievalInfo.selected
                          ? 'Được chọn vào Subgraph 1-hop'
                          : `Bị loại (< 0.32 · ${selectedEdgeRetrievalInfo.drop_reason || 'below_floor'})`
                      }
                    />
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px 12px' }}>
                    <div>
                      <div className="text-muted" style={{ fontSize: 11 }}>Nút ứng viên</div>
                      <div>{selectedEdgeRetrievalInfo.targetTitle}</div>
                    </div>
                    <div>
                      <div className="text-muted" style={{ fontSize: 11 }}>Tổng điểm</div>
                      <strong className="mono text-primary">{formatScore(selectedEdgeRetrievalInfo.total_score)}</strong>
                    </div>
                    <div>
                      <div className="text-muted" style={{ fontSize: 11 }}>Độ liên quan (relevance)</div>
                      <div className="mono">{formatScore(selectedEdgeRetrievalInfo.relevance)}</div>
                    </div>
                    <div>
                      <div className="text-muted" style={{ fontSize: 11 }}>Điểm cạnh (edge_score)</div>
                      <div className="mono">{formatScore(selectedEdgeRetrievalInfo.edge_score)}</div>
                    </div>
                    <div>
                      <div className="text-muted" style={{ fontSize: 11 }}>Độ mới (novelty)</div>
                      <div className="mono">{formatScore(selectedEdgeRetrievalInfo.novelty)}</div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="text-secondary" style={{ fontSize: 12 }}>
                  Cạnh này không nằm trực tiếp trong tập ứng viên 1-hop từ nút Seed hiện tại (
                  <span className="mono text-primary">{seedId || 'chưa có Seed'}</span>).
                </div>
              )}
            </div>
          </div>
        </aside>
      )}
    </div>
  );
};

export const InteractiveGraph: React.FC = () => (
  <ReactFlowProvider>
    <InteractiveGraphInner />
  </ReactFlowProvider>
);
