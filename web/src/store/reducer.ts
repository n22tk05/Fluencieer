import type {
  AudioDeviceStatus,
  AudioMeterSample,
  BookmarkRecord,
  BranchesGeneratedRecord,
  BranchAdoptionRecord,
  ChangeTransitionRecord,
  DigestUpdateRecord,
  FactCoveredRecord,
  GateDecisionRecord,
  GeminiCallRecord,
  GithubFetchEvent,
  GraphDeltaAppliedRecord,
  GraphNodeData,
  HotwordHitEntry,
  HotwordsState,
  InspectorEventEnvelope,
  InspectorSnapshotPayload,
  KnowledgeGraphState,
  MeetingStage,
  MemoryEvictedRecord,
  MemorySnapshotRecord,
  PrepIngestedEvent,
  RetrievalSubgraphRecord,
  SanitizationReport,
  SessionMeta,
  SilenceGateRecord,
  StageChangedRecord,
  SttEngineStatus,
  SttWindowStats,
  SysHealth,
  TurnAggregate,
  TurnState,
  TurnTransitionRecord,
} from '../types/inspector';
import { normalizeFact, toFiniteNumber } from '../utils/format';

function sanitizeHotwordsPayload(raw: unknown): HotwordsState {
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  const toStringList = (v: unknown): string[] =>
    Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string' && x.length > 0) : [];

  const filteredOut = Array.isArray(obj.filtered_out)
    ? obj.filtered_out
        .map((item) => {
          if (typeof item === 'string') return { term: item, reason: 'filtered' };
          if (item && typeof item === 'object') {
            const rec = item as Record<string, unknown>;
            return {
              term: typeof rec.term === 'string' ? rec.term : String(rec.term ?? ''),
              reason: typeof rec.reason === 'string' ? rec.reason : String(rec.reason ?? 'filtered'),
            };
          }
          return null;
        })
        .filter((x): x is { term: string; reason: string } => Boolean(x && x.term))
    : [];

  const scores: Record<string, number> = {};
  if (obj.scores && typeof obj.scores === 'object' && !Array.isArray(obj.scores)) {
    for (const [k, v] of Object.entries(obj.scores as Record<string, unknown>)) {
      const n = toFiniteNumber(v);
      if (n !== null) {
        scores[k] = n;
      }
    }
  }

  return {
    all_terms: toStringList(obj.all_terms),
    deepgram_keyterms: toStringList(obj.deepgram_keyterms),
    pinned_terms: toStringList(obj.pinned_terms),
    filtered_out: filteredOut,
    scores,
  };
}

function sanitizeAudioMeterSample(raw: unknown, fallbackTs: number, fallbackState: TurnState): AudioMeterSample {
  const obj = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {};
  return {
    ts_ms: toFiniteNumber(obj.ts_ms) ?? fallbackTs,
    mic_rms: toFiniteNumber(obj.mic_rms) ?? 0,
    noise_floor: toFiniteNumber(obj.noise_floor) ?? 0,
    snr_ratio: toFiniteNumber(obj.snr_ratio) ?? 0,
    mic_is_speech: Boolean(obj.mic_is_speech),
    partner_rms: toFiniteNumber(obj.partner_rms) ?? 0,
    wasapi_silence_injected: Boolean(obj.wasapi_silence_injected),
    ducking_active: Boolean(obj.ducking_active),
    turn_state: ((obj.turn_state as TurnState) || fallbackState || 'IDLE'),
    silence_ms: toFiniteNumber(obj.silence_ms) ?? 0,
  };
}

export interface DerivedInspectorData {
  sessionMeta: SessionMeta | null;
  githubIngest: GithubFetchEvent | null;
  prepIngested: PrepIngestedEvent | null;
  geminiCalls: GeminiCallRecord[];
  graph: KnowledgeGraphState | null;
  sanitizationReport: SanitizationReport | null;
  hotwords: HotwordsState | null;
  hotwordHits: Record<string, HotwordHitEntry>;
  sttStatus: SttEngineStatus;
  audioDevice: AudioDeviceStatus | null;
  audioMeters: AudioMeterSample[];
  turnsById: Record<number, TurnAggregate>;
  turnOrder: number[];
  digestHistory: DigestUpdateRecord[];
  evictions: MemoryEvictedRecord[];
  promptHeads: Record<string, string>;
  bookmarks: Record<number, BookmarkRecord>;
  latestHealth: SysHealth | null;
  windowStats: SttWindowStats | null;
  latestMemory: MemorySnapshotRecord | null;
  currentTurnState: TurnState;
  currentSilenceMs: number;
  currentStage: MeetingStage | string;
  stageHistory: StageChangedRecord[];
  graphDeltas: GraphDeltaAppliedRecord[];
  changeTransitions: ChangeTransitionRecord[];
  silenceGates: SilenceGateRecord[];
  translationCounts: { gemini: number; envit5_local: number };
  lastSeq: number;
  totalEventsCount: number;
}

export const MAX_AUDIO_METERS = 180;

export function createEmptyDerivedState(): DerivedInspectorData {
  return {
    sessionMeta: null,
    githubIngest: null,
    prepIngested: null,
    geminiCalls: [],
    graph: null,
    sanitizationReport: null,
    hotwords: null,
    hotwordHits: {},
    sttStatus: {},
    audioDevice: null,
    audioMeters: [],
    turnsById: {},
    turnOrder: [],
    digestHistory: [],
    evictions: [],
    promptHeads: {},
    bookmarks: {},
    latestHealth: null,
    windowStats: null,
    latestMemory: null,
    currentTurnState: 'IDLE',
    currentSilenceMs: 0,
    currentStage: 'present',
    stageHistory: [],
    graphDeltas: [],
    changeTransitions: [],
    silenceGates: [],
    translationCounts: { gemini: 0, envit5_local: 0 },
    lastSeq: 0,
    totalEventsCount: 0,
  };
}

function getOrCreateTurn(
  turnsById: Record<number, TurnAggregate>,
  turnOrder: number[],
  turnId: number,
  tsMs?: number,
  currentStage?: MeetingStage | string,
): TurnAggregate {
  const existing = turnsById[turnId];
  if (existing) {
    const copy: TurnAggregate = {
      ...existing,
      transitions: existing.transitions,
      gate_decisions: existing.gate_decisions,
      stage_changes: existing.stage_changes || [],
      change_transitions: existing.change_transitions || [],
      graph_deltas: existing.graph_deltas || [],
      facts_covered: existing.facts_covered,
      branches_runs: existing.branches_runs || [],
      locked_branches: existing.locked_branches || [],
      raw_events: existing.raw_events,
    };
    if (typeof tsMs === 'number' && tsMs > 0) {
      if (!copy.started_ts_ms || tsMs < copy.started_ts_ms) {
        copy.started_ts_ms = tsMs;
      }
      if (!copy.ended_ts_ms || tsMs > copy.ended_ts_ms) {
        copy.ended_ts_ms = tsMs;
      }
    }
    turnsById[turnId] = copy;
    return copy;
  }
  const created: TurnAggregate = {
    turn_id: turnId,
    started_ts_ms: tsMs,
    ended_ts_ms: tsMs,
    stage: currentStage || 'present',
    transitions: [],
    gate_decisions: [],
    stage_changes: [],
    change_transitions: [],
    graph_deltas: [],
    facts_covered: [],
    branches_runs: [],
    locked_branches: [],
    raw_events: [],
  };
  turnsById[turnId] = created;
  turnOrder.push(turnId);
  turnOrder.sort((a, b) => a - b);
  return created;
}

function applyChangeTransitionToGraph(
  graph: KnowledgeGraphState | null,
  evt: ChangeTransitionRecord,
): KnowledgeGraphState | null {
  if (!graph || !evt.node_id) return graph;
  let changed = false;
  const nodes: GraphNodeData[] = graph.nodes.map((node) => {
    if (node.id !== evt.node_id) return node;
    changed = true;
    let matchedFact = false;
    const nextFacts = (node.facts || []).map((rawFact) => {
      const norm = normalizeFact(rawFact);
      if (evt.fact_text && norm.text === evt.fact_text) {
        matchedFact = true;
        return {
          ...norm,
          change: evt.to_change ?? norm.change ?? null,
          origin: evt.origin ?? norm.origin,
          doc_value: evt.doc_value !== undefined ? evt.doc_value : norm.doc_value,
          live_value: evt.live_value !== undefined ? evt.live_value : norm.live_value,
        };
      }
      return norm;
    });
    if (evt.fact_text && !matchedFact) {
      nextFacts.push({
        id: `${node.id}_f${nextFacts.length + 1}`,
        fact_type: 'capability',
        links: [],
        text: evt.fact_text,
        covered: false,
        score: undefined,
        matched_by: undefined,
        turn_id: evt.turn_id ?? null,
        origin: evt.origin || 'partner_live',
        change: evt.to_change ?? null,
        doc_value: evt.doc_value ?? null,
        live_value: evt.live_value ?? null,
        ordered: false,
        superseded: false,
      });
    }
    return {
      ...node,
      change: evt.to_change ?? node.change ?? null,
      origin: evt.origin ?? node.origin,
      doc_value: evt.doc_value !== undefined ? evt.doc_value : node.doc_value,
      live_value: evt.live_value !== undefined ? evt.live_value : node.live_value,
      facts: nextFacts,
    };
  });
  return changed ? { ...graph, nodes } : graph;
}

function markFactOnGraph(graph: KnowledgeGraphState | null, factEvt: FactCoveredRecord): KnowledgeGraphState | null {
  if (!graph) return graph;
  let changed = false;
  const nodes: GraphNodeData[] = graph.nodes.map((node) => {
    if (node.id !== factEvt.node_id) return node;
    changed = true;
    const nextFacts = (node.facts || []).map((f, idx) => {
      const norm = normalizeFact(f);
      if (idx === factEvt.fact_index || (factEvt.fact_text && norm.text === factEvt.fact_text)) {
        return {
          ...norm,
          covered: true,
          score: factEvt.score ?? norm.score,
          matched_by: factEvt.matched_by ?? norm.matched_by,
          turn_id: factEvt.turn_id ?? norm.turn_id,
        };
      }
      return norm;
    });
    return {
      ...node,
      mention_count: factEvt.new_mention_count ?? (node.mention_count ?? 0) + 1,
      facts: nextFacts,
    };
  });
  return changed ? { ...graph, nodes } : graph;
}

export function applyEventMutable(state: DerivedInspectorData, evt: InspectorEventEnvelope): void {
  const payload = (evt.payload ?? {}) as Record<string, unknown>;
  const turnId = evt.turn_id ?? (typeof payload.turn_id === 'number' ? payload.turn_id : null);

  if (typeof evt.seq === 'number' && evt.seq > state.lastSeq) {
    state.lastSeq = evt.seq;
  }
  state.totalEventsCount += 1;

  if (turnId !== null && evt.type !== 'audio.meter') {
    const t = getOrCreateTurn(state.turnsById, state.turnOrder, turnId, evt.ts_ms, state.currentStage);
    t.raw_events = [...t.raw_events, evt];
  }

  switch (evt.type) {
    case 'session.start': {
      const nextSessionId = (payload.session_id as string) || evt.session_id;
      if (state.sessionMeta?.session_id && nextSessionId && state.sessionMeta.session_id !== nextSessionId) {
        // Fresh session started: clear prior session accumulation while keeping ambient health/device/stt status
        const prevHealth = state.latestHealth;
        const prevDevice = state.audioDevice;
        const prevStt = state.sttStatus;
        Object.assign(state, createEmptyDerivedState());
        state.latestHealth = prevHealth;
        state.audioDevice = prevDevice;
        state.sttStatus = prevStt;
        state.lastSeq = typeof evt.seq === 'number' ? evt.seq : 0;
        state.totalEventsCount = 1;
      }
      state.sessionMeta = {
        session_id: nextSessionId,
        started_at: (payload.started_at as string | number) || evt.ts_ms,
        qwen_model: payload.qwen_model as string | undefined,
        max_vram_mb: (payload.max_vram_mb as number | undefined) ?? 2800,
        ctx_per_slot: (payload.ctx_per_slot as number | undefined) ?? 2048,
        stt_user_engine: payload.stt_user_engine as string | undefined,
        stt_partner_engine: payload.stt_partner_engine as string | undefined,
        active: true,
      };
      break;
    }

    case 'session.end': {
      state.sessionMeta = {
        ...(state.sessionMeta ?? { session_id: evt.session_id }),
        ended_at: (payload.ended_at as string | number) || evt.ts_ms,
        active: false,
      };
      break;
    }

    case 'prep.github_fetch': {
      state.githubIngest = {
        ...(payload as GithubFetchEvent),
        ts_ms: evt.ts_ms,
      };
      break;
    }

    case 'prep.ingested': {
      state.prepIngested = {
        ...(payload as PrepIngestedEvent),
        ts_ms: evt.ts_ms,
      };
      break;
    }

    case 'gemini.call': {
      const callRec: GeminiCallRecord = {
        ...(payload as unknown as GeminiCallRecord),
        call_id: (payload.call_id as string) || `call-${evt.seq}`,
        purpose: (payload.purpose as string) || 'unknown',
        ts_ms: evt.ts_ms,
        turn_id: turnId,
      };
      state.geminiCalls = [...state.geminiCalls, callRec];
      break;
    }

    case 'graph.built': {
      const rawGraph = (payload.graph as { nodes?: GraphNodeData[]; edges?: KnowledgeGraphState['edges'] }) || {};
      const nodes = (rawGraph.nodes ?? (payload.nodes as GraphNodeData[]) ?? []).map((n) => ({
        ...n,
        facts: (n.facts || []).map((f) => normalizeFact(f)),
        terms: n.terms || [],
      }));
      const edges = rawGraph.edges ?? (payload.edges as KnowledgeGraphState['edges']) ?? [];
      const sanitization = (payload.sanitization_report as SanitizationReport | undefined) ?? null;

      state.graph = {
        builder: (payload.builder as string) || 'gemini',
        fallback_reason: (payload.fallback_reason as string | null) ?? null,
        build_ms: payload.build_ms as number | undefined,
        embed_ms: payload.embed_ms as number | undefined,
        embed_backend: payload.embed_backend as string | undefined,
        nodes,
        edges,
        sanitization_report: sanitization,
      };
      if (sanitization) {
        state.sanitizationReport = sanitization;
      }
      break;
    }

    case 'hotwords.resolved': {
      state.hotwords = sanitizeHotwordsPayload(payload);
      break;
    }

    case 'hotwords.hit': {
      const term = String(payload.term || '');
      if (term) {
        const prev = state.hotwordHits[term];
        const nextCount = typeof payload.hit_count === 'number' ? payload.hit_count : (prev?.hit_count ?? 0) + 1;
        state.hotwordHits = {
          ...state.hotwordHits,
          [term]: {
            term,
            bucket: (payload.bucket as string) || prev?.bucket,
            hit_count: nextCount,
            last_turn_id: turnId ?? prev?.last_turn_id,
          },
        };
      }
      break;
    }

    case 'stt.engine_status': {
      // Support either nested {user, partner} or flat {role/stream: 'user'|'partner', ...}
      if (payload.user || payload.partner) {
        state.sttStatus = {
          user: (payload.user as SttEngineStatus['user']) ?? state.sttStatus.user,
          partner: (payload.partner as SttEngineStatus['partner']) ?? state.sttStatus.partner,
        };
      } else {
        const role = String(payload.role || payload.stream || payload.channel || 'user').toLowerCase();
        if (role === 'partner' || role === 'opponent') {
          state.sttStatus = {
            ...state.sttStatus,
            partner: {
              engine: payload.engine as string | undefined,
              connected: payload.connected as boolean | undefined,
              degraded_reason: payload.degraded_reason as string | null | undefined,
            },
          };
        } else {
          state.sttStatus = {
            ...state.sttStatus,
            user: {
              engine: payload.engine as string | undefined,
              deepgram_params: payload.deepgram_params as Record<string, unknown> | undefined,
              connected: payload.connected as boolean | undefined,
              reconnect_count: payload.reconnect_count as number | undefined,
              mttr_ms: payload.mttr_ms as number | undefined,
              degraded_reason: payload.degraded_reason as string | null | undefined,
            },
          };
        }
      }
      break;
    }

    case 'stt.user_interim': {
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.user_raw_text = (payload.raw_text as string) ?? t.user_raw_text;
        t.user_clean_text = (payload.clean_text as string) ?? t.user_clean_text;
        t.user_stripped_fillers = (payload.stripped_fillers as string[]) ?? t.user_stripped_fillers;
        t.user_revision_count = (payload.revision_index as number) ?? (t.user_revision_count ?? 0) + 1;
        t.user_is_interim = true;
      }
      break;
    }

    case 'stt.user_final': {
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.user_raw_text = (payload.raw_text as string) ?? t.user_raw_text;
        t.user_clean_text = (payload.clean_text as string) ?? t.user_clean_text;
        t.user_stripped_fillers = (payload.stripped_fillers as string[]) ?? t.user_stripped_fillers;
        t.user_speech_ms = payload.speech_ms as number | undefined;
        t.user_finalization_latency_ms = payload.finalization_latency_ms as number | undefined;
        t.user_revision_count = (payload.revision_count as number | undefined) ?? t.user_revision_count;
        t.user_word_count = payload.word_count as number | undefined;
        t.user_is_interim = false;
      }
      break;
    }

    case 'stt.partner_final': {
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.partner_speaker = (payload.speaker as string) || 'Đối phương';
        t.partner_text_en = (payload.text_en as string) ?? t.partner_text_en;
        t.partner_speech_ms = payload.speech_ms as number | undefined;
        t.partner_is_backchannel = Boolean(payload.is_backchannel);
      }
      break;
    }

    case 'stt.translation': {
      const engine = String(payload.engine || 'gemini').toLowerCase();
      if (engine.includes('envit5')) {
        state.translationCounts = {
          ...state.translationCounts,
          envit5_local: state.translationCounts.envit5_local + 1,
        };
      } else {
        state.translationCounts = {
          ...state.translationCounts,
          gemini: state.translationCounts.gemini + 1,
        };
      }
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.partner_text_en = (payload.text_en as string) ?? t.partner_text_en;
        t.partner_text_vi = (payload.text_vi as string) ?? t.partner_text_vi;
        t.partner_translation_engine = payload.engine as string | undefined;
        t.partner_translation_ms = payload.latency_ms as number | undefined;
      }
      break;
    }

    case 'stt.window_stats': {
      state.windowStats = {
        ...(state.windowStats ?? {}),
        ...(payload as SttWindowStats),
      };
      break;
    }

    case 'audio.device_status': {
      state.audioDevice = {
        ...(payload as AudioDeviceStatus),
      };
      break;
    }

    case 'audio.meter': {
      const sample = sanitizeAudioMeterSample(payload, evt.ts_ms, state.currentTurnState);
      state.currentTurnState = sample.turn_state;
      state.currentSilenceMs = sample.silence_ms;
      const next = [...state.audioMeters, sample];
      state.audioMeters = next.length > MAX_AUDIO_METERS ? next.slice(next.length - MAX_AUDIO_METERS) : next;
      break;
    }

    case 'turn.transition': {
      const rec: TurnTransitionRecord = {
        ...(payload as unknown as TurnTransitionRecord),
        ts_ms: evt.ts_ms,
        turn_id: turnId,
      };
      if (rec.to_state) {
        state.currentTurnState = rec.to_state;
      }
      if (typeof rec.silence_ms === 'number') {
        state.currentSilenceMs = rec.silence_ms;
      }
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.transitions = [...t.transitions, rec];
      }
      break;
    }

    case 'gate.decision': {
      const rec: GateDecisionRecord = {
        ...(payload as unknown as GateDecisionRecord),
        ts_ms: evt.ts_ms,
        turn_id: turnId,
      };
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.gate_decisions = [...t.gate_decisions, rec];
      }
      break;
    }

    case 'retrieval.subgraph': {
      const rec: RetrievalSubgraphRecord = {
        ...(payload as unknown as RetrievalSubgraphRecord),
        turn_id: turnId,
      };
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.retrieval = rec;
      }
      break;
    }

    case 'fact.covered': {
      const rec: FactCoveredRecord = {
        ...(payload as unknown as FactCoveredRecord),
        turn_id: turnId,
      };
      state.graph = markFactOnGraph(state.graph, rec);
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.facts_covered = [...t.facts_covered, rec];
      }
      break;
    }

    case 'memory.snapshot': {
      const rec: MemorySnapshotRecord = {
        ...(payload as unknown as MemorySnapshotRecord),
        turn_id: turnId,
        ts_ms: evt.ts_ms,
      };
      state.latestMemory = rec;
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.memory_snapshot = rec;
      }
      break;
    }

    case 'memory.evicted': {
      const rec: MemoryEvictedRecord = {
        ...(payload as unknown as MemoryEvictedRecord),
        turn_id: turnId,
        ts_ms: evt.ts_ms,
      };
      state.evictions = [...state.evictions, rec];
      break;
    }

    case 'digest.updated': {
      const rec: DigestUpdateRecord = {
        ...(payload as unknown as DigestUpdateRecord),
        turn_id: turnId,
        ts_ms: evt.ts_ms,
      };
      state.digestHistory = [...state.digestHistory, rec];
      break;
    }

    case 'prompt.head_defined': {
      const hash = String(payload.shared_head_hash || '');
      const text = String(payload.shared_head_text || '');
      if (hash) {
        state.promptHeads = {
          ...state.promptHeads,
          [hash]: text,
        };
      }
      break;
    }

    case 'prefill.done': {
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.prefill = {
          shared_head_hash: payload.shared_head_hash as string | undefined,
          prefill_ms: toFiniteNumber(payload.prefill_ms) ?? undefined,
          cache_n: toFiniteNumber(payload.cache_n) ?? undefined,
          min_cache_n: toFiniteNumber(payload.min_cache_n) ?? undefined,
          prompt_n: toFiniteNumber(payload.prompt_n) ?? undefined,
          per_slot: Array.isArray(payload.per_slot)
            ? (payload.per_slot as Array<{ slot_id: number; cache_n?: number; prompt_n?: number }>)
            : undefined,
        };
      }
      break;
    }

    case 'branches.generated': {
      const reqId = typeof payload.request_id === 'string' ? payload.request_id : undefined;
      const rawKind = typeof payload.kind === 'string' ? payload.kind : undefined;
      const resolvedKind =
        rawKind === 'chained' || (reqId && reqId.startsWith('chain-'))
          ? 'chained'
          : rawKind;
      const rec: BranchesGeneratedRecord = {
        ...(payload as unknown as BranchesGeneratedRecord),
        ts_ms: evt.ts_ms,
        turn_id: turnId,
        request_id: reqId,
        kind: resolvedKind,
        slots: Array.isArray(payload.slots) ? (payload.slots as BranchesGeneratedRecord['slots']) : [],
      };
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.branches = rec;
        t.branches_runs = [...(t.branches_runs || []), rec];
      }
      break;
    }

    case 'branch.locked': {
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        const lockRec = {
          ts_ms: evt.ts_ms,
          branch_id: Number(payload.branch_id ?? 0),
          source: payload.source as string | undefined,
          text: payload.text as string | undefined,
        };
        t.locked_branch = lockRec;
        t.locked_branches = [...(t.locked_branches || []), lockRec];
      }
      break;
    }

    case 'branch.adoption': {
      const rec: BranchAdoptionRecord = {
        ...(payload as unknown as BranchAdoptionRecord),
        turn_id: turnId,
      };
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.adoption = rec;
      }
      break;
    }

    case 'sys.health': {
      state.latestHealth = {
        ...(state.latestHealth ?? {}),
        ...(payload as SysHealth),
      };
      break;
    }

    case 'stage.changed': {
      const rec: StageChangedRecord = {
        ts_ms: evt.ts_ms,
        turn_id: turnId,
        stage: String(payload.stage || state.currentStage || 'present'),
        prev_stage: payload.prev_stage ? String(payload.prev_stage) : undefined,
        reason: payload.reason ? String(payload.reason) : undefined,
        dwell_count: toFiniteNumber(payload.dwell_count) ?? undefined,
        signals:
          payload.signals && typeof payload.signals === 'object'
            ? (payload.signals as Record<string, unknown>)
            : undefined,
      };
      state.currentStage = rec.stage;
      state.stageHistory = [...state.stageHistory, rec];
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.stage = rec.stage;
        t.stage_changes = [...t.stage_changes, rec];
      }
      break;
    }

    case 'graph.delta_applied': {
      const rec: GraphDeltaAppliedRecord = {
        ...(payload as unknown as GraphDeltaAppliedRecord),
        ts_ms: evt.ts_ms,
        turn_id: turnId,
      };
      state.graphDeltas = [...state.graphDeltas, rec];
      if (rec.graph && Array.isArray(rec.graph.nodes)) {
        const normalizedNodes = rec.graph.nodes.map((n) => ({
          ...n,
          facts: (n.facts || []).map((f) => normalizeFact(f)),
          terms: n.terms || [],
        }));
        state.graph = {
          ...(state.graph ?? { nodes: [], edges: [] }),
          nodes: normalizedNodes,
          edges: Array.isArray(rec.graph.edges) ? rec.graph.edges : state.graph?.edges ?? [],
        };
      }
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.graph_deltas = [...t.graph_deltas, rec];
      }
      break;
    }

    case 'change.transition': {
      const rec: ChangeTransitionRecord = {
        ts_ms: evt.ts_ms,
        turn_id: turnId,
        node_id: String(payload.node_id || ''),
        node_title: payload.node_title ? String(payload.node_title) : undefined,
        fact_text: payload.fact_text ? String(payload.fact_text) : undefined,
        from_change: payload.from_change != null ? String(payload.from_change) : null,
        to_change: payload.to_change != null ? String(payload.to_change) : null,
        origin: payload.origin ? String(payload.origin) : undefined,
        doc_value: payload.doc_value != null ? String(payload.doc_value) : null,
        live_value: payload.live_value != null ? String(payload.live_value) : null,
        reason: payload.reason ? String(payload.reason) : undefined,
      };
      state.changeTransitions = [...state.changeTransitions, rec];
      state.graph = applyChangeTransitionToGraph(state.graph, rec);
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.change_transitions = [...t.change_transitions, rec];
      }
      break;
    }

    case 'silence.gate': {
      const rec: SilenceGateRecord = {
        ts_ms: evt.ts_ms,
        turn_id: turnId,
        abstained: Boolean(payload.abstained),
        reason: payload.reason ? String(payload.reason) : undefined,
        embed_backend: payload.embed_backend ? String(payload.embed_backend) : undefined,
        top_cosine: toFiniteNumber(payload.top_cosine) ?? undefined,
        top_bm25: toFiniteNumber(payload.top_bm25) ?? undefined,
        topic_inertia_active:
          payload.topic_inertia_active !== undefined ? Boolean(payload.topic_inertia_active) : undefined,
        query: payload.query ? String(payload.query) : undefined,
      };
      state.silenceGates = [...state.silenceGates, rec];
      if (turnId !== null) {
        const t = state.turnsById[turnId];
        t.silence_gate = rec;
      }
      break;
    }

    case 'turn.bookmarked': {
      const tid = typeof payload.turn_id === 'number' ? payload.turn_id : turnId;
      if (tid !== null) {
        const rec: BookmarkRecord = {
          turn_id: tid,
          bookmarked: Boolean(payload.bookmarked),
          note: (payload.note as string) || '',
          ts_ms: evt.ts_ms,
        };
        state.bookmarks = {
          ...state.bookmarks,
          [tid]: rec,
        };
        const t = state.turnsById[tid];
        if (t) {
          t.bookmarked = rec.bookmarked;
          t.bookmark_note = rec.note;
        }
      }
      break;
    }

    default:
      break;
  }
}

export function applyEventsBatch(
  prev: DerivedInspectorData,
  events: InspectorEventEnvelope[],
): DerivedInspectorData {
  if (events.length === 0) return prev;
  const next: DerivedInspectorData = {
    ...prev,
    turnsById: { ...prev.turnsById },
    turnOrder: [...prev.turnOrder],
  };
  for (const evt of events) {
    applyEventMutable(next, evt);
  }
  return next;
}

export function hydrateFromSnapshot(snapshot: InspectorSnapshotPayload): DerivedInspectorData {
  const base = createEmptyDerivedState();

  if (typeof snapshot.seq === 'number') {
    base.lastSeq = snapshot.seq;
  }
  if (snapshot.turn_state) {
    base.currentTurnState = snapshot.turn_state;
  }
  if (snapshot.current_stage || snapshot.stage) {
    base.currentStage = String(snapshot.current_stage || snapshot.stage);
  }
  if (Array.isArray(snapshot.stage_history)) {
    base.stageHistory = [...snapshot.stage_history];
    if (base.stageHistory.length > 0 && !snapshot.current_stage && !snapshot.stage) {
      base.currentStage = base.stageHistory[base.stageHistory.length - 1].stage;
    }
  }
  if (Array.isArray(snapshot.graph_deltas)) {
    base.graphDeltas = [...snapshot.graph_deltas];
  }
  if (Array.isArray(snapshot.change_transitions)) {
    base.changeTransitions = [...snapshot.change_transitions];
  }
  if (Array.isArray(snapshot.silence_gates)) {
    base.silenceGates = [...snapshot.silence_gates];
  }

  if (snapshot.session_meta) {
    base.sessionMeta = {
      ...snapshot.session_meta,
      session_id: snapshot.session_meta.session_id || snapshot.session_id || '',
      active: snapshot.active ?? snapshot.session_meta.active,
    };
  } else if (snapshot.session_id) {
    base.sessionMeta = {
      session_id: snapshot.session_id,
      active: snapshot.active,
    };
  }

  if (snapshot.github_ingest) base.githubIngest = snapshot.github_ingest;
  if (snapshot.prep_ingested) base.prepIngested = snapshot.prep_ingested;
  if (Array.isArray(snapshot.gemini_calls)) base.geminiCalls = [...snapshot.gemini_calls];

  if (snapshot.graph) {
    base.graph = {
      ...snapshot.graph,
      nodes: (snapshot.graph.nodes || []).map((n) => ({
        ...n,
        facts: (n.facts || []).map((f) => normalizeFact(f)),
        terms: n.terms || [],
      })),
      edges: snapshot.graph.edges || [],
    };
  }
  if (snapshot.sanitization_report) {
    base.sanitizationReport = snapshot.sanitization_report;
  } else if (snapshot.graph?.sanitization_report) {
    base.sanitizationReport = snapshot.graph.sanitization_report;
  }

  if (snapshot.hotwords) base.hotwords = sanitizeHotwordsPayload(snapshot.hotwords);
  if (snapshot.hotword_hits && typeof snapshot.hotword_hits === 'object') {
    const mapped: Record<string, HotwordHitEntry> = {};
    for (const [k, v] of Object.entries(snapshot.hotword_hits)) {
      if (typeof v === 'number' && Number.isFinite(v)) {
        mapped[k] = { term: k, hit_count: v };
      } else if (v && typeof v === 'object') {
        mapped[k] = {
          term: v.term || k,
          bucket: v.bucket,
          hit_count: toFiniteNumber(v.hit_count) ?? 0,
          last_turn_id: v.last_turn_id,
        };
      }
    }
    base.hotwordHits = mapped;
  }

  if (snapshot.stt_status && typeof snapshot.stt_status === 'object') base.sttStatus = snapshot.stt_status;
  if (snapshot.audio_device && typeof snapshot.audio_device === 'object') base.audioDevice = snapshot.audio_device;
  if (snapshot.latest_audio_meter && typeof snapshot.latest_audio_meter === 'object') {
    const meter = sanitizeAudioMeterSample(snapshot.latest_audio_meter, Date.now(), base.currentTurnState);
    base.audioMeters = [meter];
    base.currentTurnState = meter.turn_state;
    base.currentSilenceMs = meter.silence_ms;
  }
  if (Array.isArray(snapshot.digest_history)) base.digestHistory = [...snapshot.digest_history];
  const rawEvictions = snapshot.memory_evictions ?? snapshot.evictions;
  if (Array.isArray(rawEvictions)) base.evictions = [...rawEvictions];

  if (snapshot.prompt_heads) {
    const normalizedHeads: Record<string, string> = {};
    for (const [hash, val] of Object.entries(snapshot.prompt_heads)) {
      if (typeof val === 'string') {
        normalizedHeads[hash] = val;
      } else if (val && typeof val === 'object' && typeof val.shared_head_text === 'string') {
        normalizedHeads[hash] = val.shared_head_text;
      }
    }
    base.promptHeads = normalizedHeads;
  }

  if (snapshot.latest_health) base.latestHealth = snapshot.latest_health;
  if (snapshot.window_stats) base.windowStats = snapshot.window_stats;
  if (snapshot.latest_memory) base.latestMemory = snapshot.latest_memory;

  // Hydrate pre-built turns (supports both event_bus nested schema & flat TurnAggregate schema)
  if (Array.isArray(snapshot.turns)) {
    for (const rawTurn of snapshot.turns) {
      if (typeof rawTurn.turn_id !== 'number') continue;
      const lastInterim =
        Array.isArray(rawTurn.user_interims) && rawTurn.user_interims.length > 0
          ? rawTurn.user_interims[rawTurn.user_interims.length - 1]
          : undefined;
      const lastPrefill =
        Array.isArray(rawTurn.prefills) && rawTurn.prefills.length > 0
          ? rawTurn.prefills[rawTurn.prefills.length - 1]
          : rawTurn.prefill;
      const branches =
        rawTurn.latest_branches ??
        rawTurn.branches ??
        (Array.isArray(rawTurn.branches_runs) && rawTurn.branches_runs.length > 0
          ? rawTurn.branches_runs[rawTurn.branches_runs.length - 1]
          : undefined);
      const retrieval =
        rawTurn.retrieval ??
        (Array.isArray(rawTurn.retrievals) && rawTurn.retrievals.length > 0
          ? rawTurn.retrievals[rawTurn.retrievals.length - 1]
          : undefined);

      const rawEvents = rawTurn.raw_events || [];
      const lastRawEventTs =
        rawEvents.length > 0 ? rawEvents[rawEvents.length - 1]?.ts_ms : undefined;
      const normalizedBranchesRuns = Array.isArray(rawTurn.branches_runs)
        ? rawTurn.branches_runs.map((b) => ({
            ...b,
            kind:
              b.kind === 'chained' || (b.request_id && b.request_id.startsWith('chain-'))
                ? 'chained'
                : b.kind,
          }))
        : branches
          ? [branches]
          : [];
      const singleLock = rawTurn.branch_locked ?? rawTurn.locked_branch ?? undefined;
      const normalizedLocks =
        Array.isArray(rawTurn.locked_branches) && rawTurn.locked_branches.length > 0
          ? rawTurn.locked_branches
          : singleLock
            ? [singleLock]
            : [];

      const normalizedTurn: TurnAggregate = {
        turn_id: rawTurn.turn_id,
        started_ts_ms: rawTurn.started_ts_ms,
        ended_ts_ms: rawTurn.ended_ts_ms ?? rawTurn.updated_ts_ms ?? lastRawEventTs ?? rawTurn.started_ts_ms,
        partner_speaker: rawTurn.partner_final?.speaker ?? rawTurn.partner_speaker,
        partner_text_en:
          rawTurn.partner_final?.text_en ?? rawTurn.translation?.text_en ?? rawTurn.partner_text_en,
        partner_text_vi: rawTurn.translation?.text_vi ?? rawTurn.partner_text_vi,
        partner_translation_engine:
          rawTurn.translation?.engine ?? rawTurn.partner_translation_engine,
        partner_translation_ms:
          rawTurn.translation?.latency_ms ?? rawTurn.partner_translation_ms,
        partner_speech_ms: rawTurn.partner_final?.speech_ms ?? rawTurn.partner_speech_ms,
        partner_is_backchannel:
          rawTurn.partner_final?.is_backchannel ?? rawTurn.partner_is_backchannel,

        user_raw_text:
          rawTurn.user_final?.raw_text ?? lastInterim?.raw_text ?? rawTurn.user_raw_text,
        user_clean_text:
          rawTurn.user_final?.clean_text ?? lastInterim?.clean_text ?? rawTurn.user_clean_text,
        user_stripped_fillers:
          rawTurn.user_final?.stripped_fillers ??
          lastInterim?.stripped_fillers ??
          rawTurn.user_stripped_fillers,
        user_speech_ms: rawTurn.user_final?.speech_ms ?? rawTurn.user_speech_ms,
        user_finalization_latency_ms:
          rawTurn.user_final?.finalization_latency_ms ?? rawTurn.user_finalization_latency_ms,
        user_revision_count:
          rawTurn.user_final?.revision_count ??
          lastInterim?.revision_index ??
          rawTurn.user_revision_count,
        user_word_count: rawTurn.user_final?.word_count ?? rawTurn.user_word_count,
        user_is_interim: rawTurn.user_final ? false : Boolean(lastInterim || rawTurn.user_is_interim),

        transitions: rawTurn.transitions || [],
        gate_decisions: rawTurn.gate_decisions || [],
        stage: rawTurn.stage || base.currentStage,
        stage_changes: rawTurn.stage_changes || [],
        change_transitions: rawTurn.change_transitions || [],
        graph_deltas: rawTurn.graph_deltas || [],
        silence_gate: rawTurn.silence_gate ?? undefined,
        retrieval: retrieval ?? undefined,
        facts_covered: rawTurn.facts_covered || [],
        memory_snapshot: rawTurn.memory_snapshot ?? undefined,
        prefill: lastPrefill ?? undefined,
        branches:
          normalizedBranchesRuns.length > 0
            ? normalizedBranchesRuns[normalizedBranchesRuns.length - 1]
            : branches ?? undefined,
        branches_runs: normalizedBranchesRuns,
        locked_branch: singleLock,
        locked_branches: normalizedLocks,
        adoption: rawTurn.adoption ?? undefined,
        bookmarked: rawTurn.bookmarked,
        bookmark_note: rawTurn.bookmark_note,
        raw_events: rawEvents,
      };

      base.turnsById[normalizedTurn.turn_id] = normalizedTurn;
      if (!base.turnOrder.includes(normalizedTurn.turn_id)) {
        base.turnOrder.push(normalizedTurn.turn_id);
      }
      base.totalEventsCount += normalizedTurn.raw_events.length;
      if (normalizedTurn.partner_translation_engine) {
        if (normalizedTurn.partner_translation_engine.toLowerCase().includes('envit5')) {
          base.translationCounts.envit5_local += 1;
        } else {
          base.translationCounts.gemini += 1;
        }
      }
      if (normalizedTurn.memory_snapshot) {
        base.latestMemory = normalizedTurn.memory_snapshot;
      }
    }
    base.turnOrder.sort((a, b) => a - b);
  }

  // Hydrate bookmarks
  if (Array.isArray(snapshot.bookmarks)) {
    for (const bm of snapshot.bookmarks) {
      base.bookmarks[bm.turn_id] = bm;
      if (base.turnsById[bm.turn_id]) {
        base.turnsById[bm.turn_id].bookmarked = bm.bookmarked;
        base.turnsById[bm.turn_id].bookmark_note = bm.note;
      }
    }
  } else if (snapshot.bookmarks && typeof snapshot.bookmarks === 'object') {
    for (const [k, bm] of Object.entries(snapshot.bookmarks)) {
      const tid = bm.turn_id ?? Number(k);
      if (!Number.isNaN(tid)) {
        base.bookmarks[tid] = { ...bm, turn_id: tid };
        if (base.turnsById[tid]) {
          base.turnsById[tid].bookmarked = bm.bookmarked;
          base.turnsById[tid].bookmark_note = bm.note;
        }
      }
    }
  }

  // Fallback if snapshot carries raw events array when turns weren't pre-populated
  if (Array.isArray(snapshot.events) && snapshot.events.length > 0 && base.turnOrder.length === 0) {
    for (const evt of snapshot.events) {
      applyEventMutable(base, evt);
    }
  }

  if (typeof snapshot.seq === 'number' && base.totalEventsCount < snapshot.seq) {
    base.totalEventsCount = snapshot.seq;
  }

  return base;
}

export function replayEventsUpTo(
  events: InspectorEventEnvelope[],
  endIndexInclusive: number,
): DerivedInspectorData {
  const state = createEmptyDerivedState();
  const limit = Math.min(events.length - 1, endIndexInclusive);
  for (let i = 0; i <= limit; i += 1) {
    applyEventMutable(state, events[i]);
  }
  return state;
}
