export interface Scope {
  tenant_id: string;
  principal_id: string;
  namespace: string;
}

export interface ScopeSummary {
  scope: Scope;
  scope_generation: number;
  frame_count: number;
  active_count: number;
  review_count: number;
}

export interface StudioMeta {
  mode: "local" | "proxy";
  read_only: boolean;
  default_scope: Scope;
  spa_built: boolean;
}

export interface ProvenanceRecord {
  id: number;
  frame_id?: number;
  source_event_id: number | null;
  source_type: string;
  source_ref: string;
  message_id: string | null;
  verbatim_span: string | null;
  created_at: string;
  message_role: string | null;
  observed_at: string | null;
  span_verified: boolean;
  span_start: number | null;
  span_end: number | null;
}

export interface BCorrection {
  description: string;
  references: number[];
}

export interface MemoryFrame {
  id: number;
  frame_type: "I" | "P" | "B";
  gop_id: string;
  t: number;
  base_frame_id: number | null;
  content: string;
  display_text: string;
  importance: string;
  source: string;
  trust: "trusted" | "normal" | "low" | "quarantined";
  access_count: number;
  created_at: string;
  event_time: string | null;
  last_accessed: string;
  scope: Scope;
  kind: string;
  status: "candidate" | "active" | "superseded" | "expired" | "forgotten" | "tombstoned";
  expires_at: string | null;
  pinned: boolean;
  verified_by_user: boolean;
  confidence: number;
  supersedes: number | null;
  superseded_by: number | null;
  conflicts_with: number | null;
  content_hash?: string | null;
  entity_count?: number;
  provenance: ProvenanceRecord[];
  b_correction?: BCorrection;
  existed_at_view?: boolean;
  in_l0?: boolean;
  in_l1_procedure?: boolean;
  pending_cognify?: PendingCognify | null;
  conflict_target?: MemoryFrame | null;
}

export interface SourceTurn {
  id: number;
  turn_index: number;
  message_id: string | null;
  role: string;
  content: string;
  observed_at: string | null;
  consolidated: number;
}

export interface SourceEventItem {
  id: number;
  event_id: string;
  revision: number;
  source_type: string;
  source_ref: string;
  payload_hash: string;
  redacted: boolean;
  retracted: boolean;
  created_at: string;
  turns?: SourceTurn[];
  turn_count?: number;
  frame_count?: number;
  conflict_count?: number;
}

export interface IndexState {
  frame_id: number;
  fts_current: boolean;
  frame_vec: number;
  chunks: number;
  expected_chunks: number;
  chunk_vecs: number;
  frame_token_vec: number;
  expected_frame_token_vec: number;
  chunk_token_vecs: number;
  expected_chunk_token_vecs: number;
  ready: boolean;
}

export interface LineageRow {
  id: number;
  derived_frame_id: number;
  source_frame_id: number;
  source_frame_type: string;
  source_content_hash: string | null;
  source_source: string;
  source_trust: string;
  source_created_at: string;
  source_event_time: string | null;
  operation: string;
  recorded_at: string;
}

export interface KgEntity {
  id: number;
  entity_type: string;
  name: string;
  valid_from: string;
  valid_to: string | null;
  recorded_at: string;
  active_at_view?: boolean;
  frame_count?: number;
  relation_count?: number;
}

export interface KgRelation {
  id: number;
  source_id: number;
  target_id: number;
  relation_type: string;
  confidence: number;
  valid_from: string;
  valid_to: string | null;
  recorded_at: string;
  intervals: { valid_from: string; valid_to: string | null }[];
  active_at_view: boolean;
}

export interface PendingCognify {
  frame_id?: number;
  entities: { name: string; entity_type: string }[];
  relations: { source: string; target: string; relation_type: string; confidence: number }[];
}

export interface ContextSummary {
  l0_tokens: number;
  l1_tokens: number;
  working_tokens: number;
  l0_frame_ids: number[];
  l1_session_ids: string[];
  l1_procedure_ids: number[];
  prefix_sha256: string;
  l0_text?: string;
  l1_text?: string;
  working_text?: string;
}

export interface OverviewResponse {
  scope: Scope;
  scope_generation: number;
  dialect: string;
  embedder_fingerprint: Record<string, unknown> | null;
  frames: {
    total: number;
    active_clean?: number;
    by_status: Record<string, number>;
    by_kind: Record<string, number>;
    active_by_kind?: Record<string, number>;
    by_trust: Record<string, number>;
    by_frame_type: Record<string, number>;
    review_queue: number;
    conflicts: number;
    quarantined: number;
  };
  sources: {
    events: number;
    outbox_unconsolidated: number;
    retractions: number;
  };
  sessions_count: number;
  tombstones_count: number;
  kg: {
    active_entities: number;
    retired_entities: number;
    active_relations: number;
    retired_relations: number;
    history_intervals: number;
    pending_cognify: number;
    top_entities?: string[];
  };
  procedures: {
    total: number;
    by_status: Record<string, number>;
  };
  working_sessions: {
    session_key: string;
    status: string;
    goal: string;
    compaction_count: number;
    updated_at: string;
  }[];
  context: ContextSummary;
  index_health: {
    checked: number;
    ready: number;
    stale: number;
  };
  queue: Record<string, number>;
  scoring_profiles: string[];
}

export interface NeighborhoodResponse {
  anchor: { type: AnchorType; id: string };
  scope: Scope;
  scope_generation: number;
  as_of: string | null;
  evidence: {
    source_events: SourceEventItem[];
    provenance: ProvenanceRecord[];
  };
  frames: {
    items: MemoryFrame[];
    sessions: Record<string, unknown>[];
    lineage: LineageRow[];
    index_states: Record<string, IndexState>;
    chunks: Record<
      string,
      { id: number; chunk_idx: number; char_start: number; char_end: number; chars: number }[]
    >;
    tombstones: TombstoneItem[];
  };
  kg: {
    entities: KgEntity[];
    relations: KgRelation[];
    entity_frame_links: { entity_id: number; frame_id: number }[];
    relation_frame_links: { relation_id: number; frame_id: number }[];
    pending_cognify: PendingCognify[];
  };
  context: ContextSummary;
}

export interface GraphNode {
  id: number;
  name: string;
  entity_type: string;
  cluster_gop: string;
  valid_from: string;
  valid_to: string | null;
  active_at_view: boolean;
  existed_at_view: boolean;
  frame_count: number;
  active_frame_count: number;
  degree: number;
  has_pending: boolean;
}

export interface GraphEdge {
  id: number;
  source_id: number;
  target_id: number;
  relation_type: string;
  confidence: number;
  valid_from: string;
  valid_to: string | null;
  active_at_view: boolean;
  existed_at_view: boolean;
  support_frame_count: number;
  intervals: { valid_from: string; valid_to: string | null }[];
}

export interface GraphResponse {
  scope: Scope;
  scope_generation: number;
  as_of: string | null;
  total_entities: number;
  matching_entities: number;
  truncated_count: number;
  nodes: GraphNode[];
  edges: GraphEdge[];
  pending: {
    nodes: { name: string; entity_type: string; frame_id: number }[];
    edges: {
      source: string;
      target: string;
      relation_type: string;
      confidence: number;
      frame_id: number;
    }[];
  };
  type_counts: Record<string, number>;
  cluster_gops: { gop_id: string; entity_count: number }[];
  checkpoints: { date: string; iso: string }[];
}

export interface TimelineBucketItem {
  key: string;
  date_from: string;
  date_to: string;
  total: number;
  i_count: number;
  p_count: number;
  b_count: number;
  superseded_count: number;
  candidate_count: number;
  quarantined_count: number;
}

export interface TimelineResponse {
  bucket: "day" | "week" | "month";
  date_min: string | null;
  date_max: string | null;
  total_frames: number;
  buckets: TimelineBucketItem[];
}

export interface EntityBacklinksResponse {
  entity: KgEntity;
  as_of: string | null;
  neighbors: KgEntity[];
  relations: KgRelation[];
  total_linked_frames: number;
  frames: MemoryFrame[];
}

export interface SourceDetailResponse {
  event: SourceEventItem;
  turns: SourceTurn[];
  provenance: ProvenanceRecord[];
  frames: MemoryFrame[];
}

export interface StreamGroup {
  key: string;
  label: string;
  count: number;
  b_count: number;
  candidate_count: number;
}

export interface RecallCandidateTrace {
  rank: number;
  outcome: "returned" | "below_threshold" | "budget_cutoff" | "limit_cutoff";
  frame: MemoryFrame;
  scoring: {
    fts_rank: number | null;
    vec_rank: number | null;
    kg_rank: number | null;
    source_rank: number | null;
    days_since_created: number;
    access_count: number;
    bfs_distance: number;
    importance_level: string;
    signals: {
      temporal: number;
      popularity: number;
      contextual: number;
      importance: number;
    };
    weights: {
      temporal: number;
      popularity: number;
      contextual: number;
      importance: number;
    };
    rrf_k: number;
    rrf: number;
    relevance: number;
    fusion: number;
    rerank: number | null;
    final: number;
  };
}

export interface RecallTraceResponse {
  query: string;
  profile: string;
  latency_ms: number;
  lane_fetch: number;
  kg_lane_errors: number;
  total_candidates: number;
  abstained: boolean;
  abstention: {
    enabled: boolean;
    abstained: boolean;
    reason: string;
    score: string;
    score_identity: string;
    threshold: number;
    calibration: string;
    top_score: number | null;
    candidates: number;
  };
  candidates: RecallCandidateTrace[];
  context: ContextSummary;
}

export interface TombstoneItem {
  id: number;
  frame_id: number | null;
  reason: string;
  content_hash: string;
  suppression_key_prefix: string | null;
  source_event_id?: string | null;
  source_ref: string | null;
  created_at: string;
}

export interface RetractionItem {
  source_ref: string;
  retracted_at: string;
}

export interface ProcedureItem {
  frame_id: number;
  name: string;
  content: string;
  trigger_condition: string;
  steps: string[];
  pitfalls: string[];
  environment: Record<string, unknown>;
  verification_status: "hypothesis" | "supported" | "tested" | "refuted";
  receipts: {
    action: string;
    expected: string;
    actual: string;
    passed: boolean;
    observed_at: string;
  }[];
  updated_at: string;
}

export interface WorkingMemoryItem {
  session_key: string;
  project_id: string | null;
  status: string;
  goal: string;
  plan_markdown: string;
  constraints: string[];
  todos: { id: string; status: string; content: string }[];
  blockers: string[];
  handoff_notes: string;
  compaction_count: number;
  updated_at: string;
}

export interface BlastRadiusResponse {
  action: string;
  scope_generation_current: number;
  affected_frames: { id: number; frame_type: string; status: string; display_text: string }[];
  retained_frame_ids: number[];
  orphaned_kg_entities: { id: number; name: string; entity_type: string }[];
  retired_kg_relations: { id: number; relation_type: string; source_id: number; target_id: number }[];
  pending_kg_promoted: number;
  writes_suppression_key: boolean;
}

export type AnchorType = "frame" | "event" | "gop" | "entity" | "source_ref";
export type StudioMode = "lineage" | "recall" | "gate";
export type ProjectionView = "list" | "timeline" | "graph" | "sources";
export type FilterPreset = "active" | "rules" | "facts" | "playbooks" | "history" | "all";
export type GroupByOption = "gop" | "kind" | "status" | "month" | "source" | "none";
export type SortOption = "recent" | "oldest" | "accessed" | "importance";
export type StreamName =
  | "frames"
  | "events"
  | "sessions"
  | "conflicts"
  | "entities"
  | "procedures"
  | "tombstones"
  | "working_memory";

export interface WorkspaceFilterState {
  q: string;
  preset: FilterPreset;
  gopId: string | null;
  entityId: number | null;
  entityName: string | null;
  sourceRef: string | null;
  dateFrom: string | null;
  dateTo: string | null;
  asOf: string | null;
  entityTypes: string[];
  groupBy: GroupByOption;
  sort: SortOption;
}

export type InspectorFocus =
  | { kind: "frame"; frameId: number; viaEntityId?: number; viaEntityName?: string }
  | { kind: "entity"; entityId: number }
  | null;
