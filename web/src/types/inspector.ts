// Full 9-Layer White-Box Event & Snapshot Contract for Fluencieer Inspector

export interface InspectorEventEnvelope<T = Record<string, unknown>> {
  seq: number;
  ts_ms: number;
  session_id: string;
  turn_id: number | null;
  type: string;
  payload: T;
}

export type TurnState = 'IDLE' | 'SPEAKING' | 'THINKING_PAUSE' | 'TURN_END';
export type MeetingStage = 'present' | 'qa' | 'negotiate' | 'close';
export type UniversalNodeType = 'subject' | 'problem' | 'mechanism' | 'evidence' | 'boundary' | 'action';
export type FactOrigin = 'doc' | 'partner_live' | 'user_commitment';
export type ChangeTag = 'override' | 'gap' | 'final';
export type FactType = 'definition' | 'capability' | 'metric' | 'constraint' | 'step' | 'trade_off';
export type FactLinkRel = 'elaborates' | 'contrasts_with' | 'proves' | 'leads_to';

export interface FactLink {
  target_id: string;
  rel: FactLinkRel | string;
}

export interface StageChangedRecord {
  ts_ms?: number;
  turn_id?: number | null;
  stage: MeetingStage | string;
  prev_stage?: MeetingStage | string;
  reason?: string;
  dwell_count?: number;
  signals?: Record<string, unknown>;
}

export interface GraphDeltaAppliedRecord {
  ts_ms?: number;
  turn_id?: number | null;
  applied?: boolean;
  session_epoch?: number;
  source?: string;
  added_nodes?: number | string[] | GraphNodeData[];
  updated_nodes?: number | string[] | GraphNodeData[];
  added_facts?: number;
  changes_count?: number;
  operations_applied?: number;
  applied_at_turn_end?: boolean;
  change_transitions?: ChangeTransitionRecord[];
  graph?: { nodes?: GraphNodeData[]; edges?: GraphEdgeData[] } | null;
}

export interface ChangeTransitionRecord {
  ts_ms?: number;
  turn_id?: number | null;
  node_id: string;
  node_title?: string;
  fact_text?: string;
  from_change?: ChangeTag | string | null;
  to_change?: ChangeTag | string | null;
  origin?: FactOrigin | string;
  doc_value?: string | null;
  live_value?: string | null;
  reason?: string;
}

export interface SilenceGateRecord {
  ts_ms?: number;
  turn_id?: number | null;
  abstained: boolean;
  reason?: string;
  embed_backend?: string;
  top_cosine?: number;
  top_bm25?: number;
  topic_inertia_active?: boolean;
  query?: string;
}

export interface SessionMeta {
  session_id: string;
  started_at?: string | number;
  ended_at?: string | number;
  qwen_model?: string;
  max_vram_mb?: number;
  ctx_per_slot?: number;
  stt_user_engine?: string;
  stt_partner_engine?: string;
  active?: boolean;
}

export interface GithubFetchEvent {
  repo?: string;
  kind?: string;
  issue_count?: number;
  comment_count?: number;
  latency_ms?: number;
  raw_chars_before_clean?: number;
  clean_chars?: number;
  truncated_at_16000?: boolean;
  stripped_code_blocks_count?: number;
  clean_notes_text?: string;
  error_code?: string | null;
  ts_ms?: number;
}

export interface PrepIngestedEvent {
  source?: 'github' | 'manual_notes' | string;
  total_chars?: number;
  sent_to_gemini_chars?: number;
  truncated_for_gemini?: boolean;
  ts_ms?: number;
}

export interface GeminiUsageMetadata {
  promptTokenCount?: number;
  candidatesTokenCount?: number;
  totalTokenCount?: number;
}

export interface GeminiCallRecord {
  call_id: string;
  purpose: 'graph_build' | 'running_digest' | 'translate' | string;
  model?: string;
  url?: string;
  latency_ms?: number;
  http_status?: number;
  finish_reason?: string;
  usage_metadata?: GeminiUsageMetadata;
  rate_limited_backoff_s?: number;
  error?: string | null;
  request_prompt?: string;
  raw_response_text?: string;
  ts_ms?: number;
  turn_id?: number | null;
}

export interface FactItem {
  id?: string;
  fact_type?: FactType | string;
  type?: FactType | string;
  text: string;
  links?: FactLink[];
  covered?: boolean;
  score?: number;
  matched_by?: string;
  turn_id?: number | null;
  origin?: FactOrigin | string;
  change?: ChangeTag | string | null;
  doc_value?: string | null;
  live_value?: string | null;
  ordered?: boolean;
  superseded?: boolean;
}

export interface GraphNodeData {
  id: string;
  node_type?: UniversalNodeType | string;
  title: string;
  summary?: string;
  facts: Array<string | FactItem>;
  terms?: string[];
  source_ref?: string;
  date?: string;
  mention_count?: number;
  origin?: FactOrigin | string;
  change?: ChangeTag | string | null;
  doc_value?: string | null;
  live_value?: string | null;
  ordered?: boolean;
  superseded?: boolean;
}

export interface GraphEdgeData {
  src: string;
  dst: string;
  rel: string;
  weight?: number;
}

export interface SanitizationReport {
  gemini_raw_parsed?: Record<string, unknown> | null;
  fallback_warning?: string | null;
  nodes_raw_count?: number;
  nodes_kept_count?: number;
  nodes_dropped?: Array<{ title?: string; id?: string; reason: string }>;
  node_ids_renamed?: Array<{ old_id: string; new_id: string }>;
  facts_truncated?: Array<{ node_id: string; before?: number; after?: number; fact?: string }>;
  facts_cleaned_diffs?: Array<{ node_id?: string; before: string; after: string }>;
  edges_raw_count?: number;
  edges_kept_count?: number;
  edges_dropped?: Array<{ src?: string; dst?: string; rel?: string; reason: string }>;
  edge_rels_coerced?: Array<{ src?: string; dst?: string; raw_rel: string; new_rel: string }>;
  edge_weights_clamped?: Array<{ src?: string; dst?: string; raw_weight: number; clamped_weight: number }>;
  hotwords_audit?: {
    gemini_suggested?: string[];
    gemini_accepted?: string[];
    gemini_rejected?: Array<{ term: string; reason: string }>;
    regex_added?: string[];
  };
}

export interface KnowledgeGraphState {
  builder?: 'gemini' | 'local_fallback' | string;
  fallback_reason?: string | null;
  build_ms?: number;
  embed_ms?: number;
  embed_backend?: string;
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
  sanitization_report?: SanitizationReport | null;
}

export interface HotwordsState {
  all_terms: string[];
  deepgram_keyterms: string[];
  pinned_terms: string[];
  filtered_out: Array<{ term: string; reason: string }>;
  scores: Record<string, number>;
}

export interface HotwordHitEntry {
  term: string;
  bucket?: string;
  hit_count: number;
  last_turn_id?: number | null;
}

export interface SttEngineStatus {
  user?: {
    engine?: string;
    deepgram_params?: Record<string, unknown>;
    connected?: boolean;
    reconnect_count?: number;
    mttr_ms?: number;
    degraded_reason?: string | null;
  };
  partner?: {
    engine?: string;
    connected?: boolean;
    degraded_reason?: string | null;
  };
}

export interface SttWindowStats {
  wpm?: number;
  filler_rate_pct?: number;
  pauses_per_min?: number;
  avg_speech_ms?: number;
  avg_silence_ms?: number;
  interim_revisions_per_turn?: number;
  hotword_hit_rate?: number;
}

export interface AudioDeviceStatus {
  wasapi_device_name?: string;
  src_rate?: number;
  channels?: number;
  running?: boolean;
}

export interface AudioMeterSample {
  ts_ms: number;
  mic_rms: number;
  noise_floor: number;
  snr_ratio: number;
  mic_is_speech: boolean;
  partner_rms: number;
  wasapi_silence_injected: boolean;
  ducking_active: boolean;
  turn_state: TurnState;
  silence_ms: number;
}

export interface TurnTransitionRecord {
  ts_ms?: number;
  turn_id?: number | null;
  from_state: TurnState;
  to_state: TurnState;
  trigger_reason?: string;
  silence_ms?: number;
  rms?: number;
  noise_floor?: number;
  snr_ratio?: number;
  hpf_hz?: number;
  has_filler_tail?: boolean;
  has_connector_tail?: boolean;
  has_repetition_tail?: boolean;
  clause_complete?: boolean;
  raw_text?: string;
  clean_text?: string;
}

export interface GateDecisionRecord {
  ts_ms?: number;
  turn_id?: number | null;
  gate_type: string;
  decision: string;
  detail?: string | number | Record<string, unknown>;
}

export interface SeedCandidate {
  node_id: string;
  title: string;
  cosine?: number;
  norm_bm25?: number;
  total_score: number;
}

export interface NeighborCandidate {
  node_id: string;
  title: string;
  rel?: string;
  weight?: number;
  relevance?: number;
  edge_score?: number;
  novelty?: number;
  total_score: number;
  selected: boolean;
  drop_reason?: string | null;
}

export interface RetrievalSubgraphRecord {
  turn_id?: number | null;
  query?: string;
  prev_seed_id?: string | null;
  selected_seed_id?: string | null;
  selection_reason?: string;
  seed_candidates?: SeedCandidate[];
  neighbor_candidates?: NeighborCandidate[];
  formatted_subgraph_text?: string;
  subgraph_tokens?: number;
  retrieval_ms?: number;
  last_covered_fact_id?: string;
  linked_anchor_ids?: string[];
}

export interface FactCoveredRecord {
  turn_id?: number | null;
  node_id: string;
  fact_index: number;
  fact_text?: string;
  matched_by?: string;
  score?: number;
  is_turn_end?: boolean;
  new_mention_count?: number;
  mark_ms?: number;
}

export interface TokenBudget {
  pinned: number;
  digest: number;
  recent_turns: number;
  subgraph: number;
  spoken_prefix: number;
  slot_tail: number;
  n_predict: number;
  total: number;
  limit: number;
}

export interface MemorySnapshotRecord {
  turn_id?: number | null;
  session_epoch?: number;
  full_transcript_count?: number;
  recent_turns_count?: number;
  compressed_turn_count?: number;
  token_budget?: TokenBudget;
  ts_ms?: number;
}

export interface MemoryEvictedRecord {
  ts_ms?: number;
  turn_id?: number | null;
  evicted_count: number;
  evicted_tokens: number;
  new_recent_tokens: number;
}

export interface DigestUpdateRecord {
  ts_ms?: number;
  turn_id?: number | null;
  session_epoch?: number;
  source: 'gemini' | 'local_fallback' | string;
  latency_ms?: number;
  compressed_until_idx?: number;
  previous_digest: string;
  new_digest: string;
  applied_immediately?: boolean;
  queued_until_turn_end?: boolean;
}

export interface SlotGlossMatch {
  term: string;
  source: 'core' | 'overlay' | string;
  gloss: string;
}

export interface BranchSlotRecord {
  slot_id: number;
  branch_id?: number | null;
  intent_label?: string;
  temperature?: number;
  slot_tail_text?: string;
  raw_llm_output?: string;
  clean_text?: string;
  clean_cut_fell_back_to_s1?: boolean;
  stopped_limit?: boolean;
  anti_repeat?: {
    overlap_ratio?: number;
    threshold?: number;
    dropped?: boolean;
    reference_source?: string;
  };
  llama_timings?: {
    cache_n?: number;
    prompt_n?: number;
    kv_hit_pct?: number;
    predicted_n?: number;
    ttft_ms?: number;
    decode_ms?: number;
    tok_per_s?: number;
    abort_ms?: number;
  };
  gloss?: {
    text_vi?: string;
    matched_terms?: SlotGlossMatch[];
    gloss_ms?: number;
  };
}

export interface WaterfallTimings {
  silence_wait_ms?: number;
  retrieval_ms?: number;
  prefill_ms?: number;
  decode_ms?: number;
  gloss_ms?: number;
  total_e2e_ms?: number;
}

export interface BranchesGeneratedRecord {
  ts_ms?: number;
  turn_id?: number | null;
  request_id?: string;
  kind?: 'pause' | 'proactive' | 'chained' | string;
  mode?: string;
  abstained?: boolean;
  spoken_prefix?: string;
  shared_head_hash?: string;
  kv_head_matched_prefill?: boolean;
  total_ms?: number;
  slots: BranchSlotRecord[];
  waterfall?: WaterfallTimings;
}

export interface BranchAdoptionRecord {
  turn_id?: number | null;
  actual_spoken_text?: string;
  locked_branch_id?: number | null;
  scores_by_branch?: number[];
  best_matched_branch_id?: number | null;
  best_similarity?: number;
  is_ai_miss?: boolean;
}

export interface SysHealth {
  vram_mb?: number;
  max_vram_mb?: number;
  rss_mb?: number;
  private_mb?: number;
  llama_status?: string;
  gpu_backend?: string;
  watchdog_restarts?: number;
  erase_slots_mode?: string;
  extension_ws_connected?: boolean;
}

export interface BookmarkRecord {
  turn_id: number;
  bookmarked: boolean;
  note?: string;
  ts_ms?: number;
}

export interface LockedBranchRecord {
  ts_ms?: number;
  branch_id: number;
  source?: string;
  text?: string;
}

export interface TurnAggregate {
  turn_id: number;
  started_ts_ms?: number;
  ended_ts_ms?: number;
  partner_speaker?: string;
  partner_text_en?: string;
  partner_text_vi?: string;
  partner_translation_engine?: string;
  partner_translation_ms?: number;
  partner_speech_ms?: number;
  partner_is_backchannel?: boolean;

  user_raw_text?: string;
  user_clean_text?: string;
  user_stripped_fillers?: string[];
  user_speech_ms?: number;
  user_finalization_latency_ms?: number;
  user_revision_count?: number;
  user_word_count?: number;
  user_is_interim?: boolean;

  transitions: TurnTransitionRecord[];
  gate_decisions: GateDecisionRecord[];
  stage?: MeetingStage | string;
  stage_changes: StageChangedRecord[];
  change_transitions: ChangeTransitionRecord[];
  graph_deltas: GraphDeltaAppliedRecord[];
  silence_gate?: SilenceGateRecord;
  retrieval?: RetrievalSubgraphRecord;
  facts_covered: FactCoveredRecord[];
  memory_snapshot?: MemorySnapshotRecord;
  prefill?: {
    shared_head_hash?: string;
    prefill_ms?: number;
    cache_n?: number;
    min_cache_n?: number;
    prompt_n?: number;
    per_slot?: Array<{ slot_id: number; cache_n?: number; prompt_n?: number }>;
  };
  branches?: BranchesGeneratedRecord;
  branches_runs?: BranchesGeneratedRecord[];
  locked_branch?: LockedBranchRecord;
  locked_branches?: LockedBranchRecord[];
  adoption?: BranchAdoptionRecord;
  bookmarked?: boolean;
  bookmark_note?: string;
  raw_events: InspectorEventEnvelope[];
}

export interface SessionListItem {
  session_id: string;
  filename: string;
  size_bytes?: number;
  modified_ts?: number;
  started_at?: string | number;
  turn_count?: number;
  event_count?: number;
  bookmark_count?: number;
  active?: boolean;
}

export interface SnapshotPromptHeadEntry {
  shared_head_hash?: string;
  shared_head_text: string;
  approx_tokens?: number;
}

export interface SnapshotTurnItem extends Partial<TurnAggregate> {
  turn_id: number;
  updated_ts_ms?: number;
  partner_final?: {
    speaker?: string;
    text_en?: string;
    speech_ms?: number;
    is_backchannel?: boolean;
  } | null;
  translation?: {
    engine?: string;
    text_en?: string;
    text_vi?: string;
    latency_ms?: number;
  } | null;
  user_interims?: Array<{
    raw_text?: string;
    clean_text?: string;
    stripped_fillers?: string[];
    revision_index?: number;
  }>;
  user_final?: {
    raw_text?: string;
    clean_text?: string;
    stripped_fillers?: string[];
    speech_ms?: number;
    finalization_latency_ms?: number;
    revision_count?: number;
    word_count?: number;
  } | null;
  retrievals?: RetrievalSubgraphRecord[];
  prefills?: Array<{
    shared_head_hash?: string;
    prefill_ms?: number;
    cache_n?: number;
    prompt_n?: number;
  }>;
  branches_runs?: BranchesGeneratedRecord[];
  latest_branches?: BranchesGeneratedRecord | null;
  branch_locked?: {
    branch_id: number;
    source?: string;
    text?: string;
  } | null;
}

export interface InspectorSnapshotPayload {
  session_id?: string;
  active?: boolean;
  seq?: number;
  turn_state?: TurnState;
  current_stage?: MeetingStage | string;
  stage?: MeetingStage | string;
  stage_history?: StageChangedRecord[];
  graph_deltas?: GraphDeltaAppliedRecord[];
  change_transitions?: ChangeTransitionRecord[];
  silence_gates?: SilenceGateRecord[];
  session_meta?: SessionMeta | null;
  github_ingest?: GithubFetchEvent | null;
  prep_ingested?: PrepIngestedEvent | null;
  gemini_calls?: GeminiCallRecord[];
  graph?: KnowledgeGraphState | null;
  sanitization_report?: SanitizationReport | null;
  hotwords?: HotwordsState | null;
  hotword_hits?: Record<string, HotwordHitEntry | number>;
  stt_status?: SttEngineStatus | null;
  audio_device?: AudioDeviceStatus | null;
  latest_audio_meter?: AudioMeterSample | null;
  turns?: SnapshotTurnItem[];
  events?: InspectorEventEnvelope[];
  digest_history?: DigestUpdateRecord[];
  evictions?: MemoryEvictedRecord[];
  memory_evictions?: MemoryEvictedRecord[];
  prompt_heads?: Record<string, string | SnapshotPromptHeadEntry>;
  bookmarks?: Record<string, BookmarkRecord> | BookmarkRecord[];
  latest_health?: SysHealth | null;
  window_stats?: SttWindowStats | null;
  latest_memory?: MemorySnapshotRecord | null;
}

export type ActiveView = 'live' | 'graph' | 'telemetry' | 'memory';
export type ConnectionMode = 'live' | 'replay';
export type WsConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'demo';
