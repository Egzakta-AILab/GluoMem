"""Pydantic-only wire types shared by HTTP transports and the service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

HEADER_TENANT = "X-GluoMem-Tenant"
HEADER_PRINCIPAL = "X-GluoMem-Principal"
HEADER_NAMESPACE = "X-GluoMem-Namespace"
MemoryKind = Literal[
    "fact", "profile", "preference", "decision", "procedure", "episode", "correction", "summary"
]
FrameStatus = Literal["candidate", "active", "superseded", "expired", "forgotten", "tombstoned"]
WorkingStatus = Literal["active", "archived"]
VerificationStatus = Literal["hypothesis", "supported", "tested", "refuted"]
SourceType = Literal[
    "chat_turn",
    "document",
    "doc_chunk",
    "explicit_memory",
    "tool_result",
    "tool_output",
    "import",
]


class _Resp(BaseModel):
    model_config = ConfigDict(extra="ignore", from_attributes=True)


class ScopeModel(_Resp):
    tenant_id: str = "local"
    principal_id: str = "default"
    namespace: str = "personal"


class ProvenanceModel(_Resp):
    id: int
    source_event_id: int | None
    source_type: str
    source_ref: str
    message_id: str | None
    verbatim_span: str | None
    created_at: str
    message_role: str | None = None
    observed_at: str | None = None
    span_verified: bool = False
    span_start: int | None = None
    span_end: int | None = None


class MemoryFrameModel(_Resp):
    id: int
    frame_type: Literal["I", "P", "B"]
    gop_id: str
    t: int
    base_frame_id: int | None
    content: str
    importance: str
    source: str
    trust: str
    access_count: int
    created_at: str
    event_time: str | None
    last_accessed: str
    scope: ScopeModel
    kind: MemoryKind
    status: FrameStatus
    expires_at: str | None
    pinned: bool
    verified_by_user: bool
    confidence: float
    supersedes: int | None
    superseded_by: int | None
    conflicts_with: int | None = None
    provenance: list[ProvenanceModel] = Field(default_factory=list)


class IngestEventResponse(_Resp):
    source_event_row_id: int
    event_id: str
    revision: int
    deduped_event: bool
    frames: list[MemoryFrameModel]
    suppressed_hashes: list[str]


class RecallSourceModel(_Resp):
    event_id: str
    revision: int
    source_ref: str
    message_id: str | None
    message_role: str | None
    observed_at: str | None
    verbatim_span: str
    span_start: int
    span_end: int
    participant_id: str | None = None


class RecallHitModel(_Resp):
    frame: MemoryFrameModel
    rrf: float
    relevance: float
    fusion: float
    rerank: float | None
    final: float
    sources: list[RecallSourceModel] = Field(default_factory=list)


class RecallResponse(_Resp):
    hits: list[RecallHitModel]
    abstained: bool
    abstention: dict[str, Any]
    latency_ms: float


class OutboxTurnModel(_Resp):
    turn_row_id: int
    source_event_id: int
    event_id: str
    source_ref: str
    turn_index: int
    message_id: str | None
    role: str
    content: str
    observed_at: str | None
    consolidated: bool


class OutboxSearchResponse(_Resp):
    hits: list[OutboxTurnModel]
    latency_ms: float


class ListMemoriesResponse(_Resp):
    scope: ScopeModel
    active_frames: list[MemoryFrameModel]
    by_kind: dict[str, list[int]]
    by_source_ref: dict[str, list[int]]
    review_queue: list[MemoryFrameModel]
    next_cursor: int | None = None


class ReviewResponse(_Resp):
    action: Literal["accept", "edit", "dismiss"]
    frame: MemoryFrameModel | None


class CorrectResponse(_Resp):
    superseded_frame: MemoryFrameModel
    replacement_frame: MemoryFrameModel
    scope_generation: int


class ForgetResponse(_Resp):
    frame_id: int
    content_hash: str
    reason: Literal["forgotten", "retracted", "dismissed"]
    retired_entity_ids: list[int]
    retired_relation_ids: list[int]
    scope_generation: int


class RetractSourceResponse(_Resp):
    source_ref: str
    forgotten_frame_ids: list[int]
    retained_frame_ids: list[int]
    scope_generation: int


class SweepExpiredResponse(_Resp):
    scope: ScopeModel
    swept_frame_ids: list[int]
    retired_entity_ids: list[int]
    retired_relation_ids: list[int]
    scope_generation: int


class JobResponse(_Resp):
    id: int
    scope: ScopeModel
    job_type: str
    dedup_key: str
    status: str
    attempt_count: int
    max_attempts: int
    scope_generation: int
    last_error: str | None
    created_at: str
    updated_at: str


class CompiledContextResponse(_Resp):
    l0_text: str
    l0_tokens: int
    l0_frame_ids: list[int] = Field(default_factory=list)
    l1_text: str
    l1_tokens: int
    l1_line_count: int
    l1_session_ids: list[str] = Field(default_factory=list)
    l1_procedure_ids: list[int] = Field(default_factory=list)
    working_text: str
    working_tokens: int
    system_prefix: str
    prefix_sha256: str


class ExpandedUnitModel(_Resp):
    i_frame: MemoryFrameModel
    p_frames: list[MemoryFrameModel] = Field(default_factory=list)
    b_frames: list[MemoryFrameModel] = Field(default_factory=list)


class ExpandedSourceResponse(_Resp):
    scope: ScopeModel
    frame_id: int | None = None
    gop_id: str | None = None
    source_ref: str | None = None
    units: list[ExpandedUnitModel] = Field(default_factory=list)
    version_lineage: list[dict[str, Any]] = Field(default_factory=list)
    provenance: list[ProvenanceModel] = Field(default_factory=list)
    source_turns: list[dict[str, Any]] = Field(default_factory=list)
    redacted_count: int = 0
    rendered_text: str
    estimated_tokens: int


class WorkingMemoryResponse(_Resp):
    session_key: str
    project_id: str | None = None
    status: WorkingStatus
    goal: str = ""
    plan_markdown: str = ""
    constraints: list[str] = Field(default_factory=list)
    todos: list[dict[str, str]] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    handoff_notes: str = ""
    compaction_count: int = 0
    updated_at: str


class ArchiveWorkingMemoryResponse(_Resp):
    state: WorkingMemoryResponse
    summary_frame: MemoryFrameModel | None = None
    gop_id: str
    summary_text: str


class PostCompactResponse(_Resp):
    session_key: str
    reinjection_text: str
    estimated_tokens: int


class ExecutionReceiptModel(_Resp):
    action: str
    expected: str
    actual: str
    passed: bool
    environment: dict[str, Any] = Field(default_factory=dict)
    observed_at: str


class ProcedureResponse(_Resp):
    frame_id: int
    scope: ScopeModel
    name: str
    content: str
    trigger_condition: str
    environment: dict[str, Any] = Field(default_factory=dict)
    steps: list[str] = Field(default_factory=list)
    pitfalls: list[str] = Field(default_factory=list)
    verification_status: VerificationStatus
    receipts: list[ExecutionReceiptModel] = Field(default_factory=list)
    updated_at: str


class ListProceduresResponse(_Resp):
    scope: ScopeModel
    procedures: list[ProcedureResponse] = Field(default_factory=list)


class DreamAuditResponse(_Resp):
    scope: ScopeModel
    scanned_frames: int
    demoted_frame_ids: list[int] = Field(default_factory=list)
    folded_gops: list[str] = Field(default_factory=list)
    skipped_fold_gops: list[str] = Field(default_factory=list)
    refreshed_session_gops: list[str] = Field(default_factory=list)
    scrubbed_session_gops: list[str] = Field(default_factory=list)


class TranscriptCitationModel(_Resp):
    """Half-open Unicode character offsets in the source message and returned packet."""

    frame_id: int
    event_id: str
    revision: int
    message_id: str | None
    participant_id: str | None
    source_ref: str
    span_start: int
    span_end: int
    packet_start: int
    packet_end: int


class TranscriptCandidateModel(_Resp):
    """Factual metadata for a ranked eligible source witness (included or deferred)."""

    frame_id: int
    event_id: str
    revision: int
    source_ref: str
    participant_id: str | None
    observed_at: str | None
    rank: int
    score: float
    score_ratio: float
    included: bool
    bytes_available: int


class TranscriptRecallResponse(_Resp):
    packet: str
    unit_ids: list[int] = Field(default_factory=list)
    observation_ids: list[int] = Field(default_factory=list)
    profile_keys: list[str] = Field(default_factory=list)
    bytes_used: int
    stage1_candidates: int = 0
    citations: list[TranscriptCitationModel] = Field(default_factory=list)
    candidates: list[TranscriptCandidateModel] = Field(default_factory=list)
    deferred_sources: int = 0
    token_rerank_coverage: float = 0.0
    latency_ms: float = 0.0
