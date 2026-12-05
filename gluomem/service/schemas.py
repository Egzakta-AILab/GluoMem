"""Bounded request models and conversion to canonical source events."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from gluomem.client.models import MemoryKind, SourceType, WorkingStatus
from gluomem.storage.scope import MemoryScope
from gluomem.timeutil import parse_utc
from gluomem.write.events import SourceEvent, SourceEventMessage


class _Req(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestEventRequest(_Req):
    event_id: str = Field(min_length=1, max_length=256)
    revision: int = Field(default=1, ge=1)
    source_type: Annotated[
        SourceType,
        Field(
            description=(
                "Host-authenticated provenance. explicit_memory is reserved for authentic user "
                "confirmation of the exact content; never pass an agent-selected source type."
            ),
        ),
    ] = "chat_turn"
    source_ref: str = Field(min_length=1, max_length=1024)
    messages: list[SourceEventMessage] = Field(default_factory=list, max_length=100)
    content: str | None = Field(default=None, max_length=100_000)
    kind: MemoryKind | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    require_review: bool = False
    pinned: bool = False
    event_time: str | None = Field(default=None, max_length=64)
    created_at: str | None = Field(default=None, max_length=64)
    force_reassert: bool = False
    conflicts_with: int | None = Field(default=None, ge=1)
    async_mode: bool | None = None

    @field_validator("event_time", "created_at")
    @classmethod
    def valid_time(cls, value: str | None) -> str | None:
        if value is not None:
            parse_utc(value)
        return value

    @field_validator("messages")
    @classmethod
    def bounded_messages(cls, values: list[SourceEventMessage]) -> list[SourceEventMessage]:
        for message in values:
            if len(message.content) > 100_000 or len(message.message_id) > 256:
                raise ValueError("message content or id exceeds limit")
            if len(message.role) > 64:
                raise ValueError("message role exceeds limit")
            if message.timestamp is not None:
                if len(message.timestamp) > 64:
                    raise ValueError("message timestamp exceeds limit")
                parse_utc(message.timestamp)
        return values

    @model_validator(mode="after")
    def bounded_aggregate_content(self) -> IngestEventRequest:
        """Limit combined content plus all message bodies to 100,000 UTF-8 bytes.

        This bounds the extraction input, not the raw HTTP body; deployments must
        separately limit request bytes at their trusted reverse proxy.
        """
        total = len((self.content or "").encode("utf-8"))
        total += sum(len(message.content.encode("utf-8")) for message in self.messages)
        if total > 100_000:
            raise ValueError("aggregate content exceeds 100000 UTF-8 bytes")
        return self

    def to_source_event(self, scope: MemoryScope) -> SourceEvent:
        return SourceEvent.model_validate(
            {**self.model_dump(exclude={"async_mode"}), "scope": scope}
        )


class RecallRequest(_Req):
    query: str = Field(min_length=1, max_length=4096)
    k: int = Field(default=10, ge=1, le=100)
    profile: str = Field(default="balanced", max_length=128)
    since: str | None = Field(default=None, max_length=64)
    until: str | None = Field(default=None, max_length=64)
    now_iso: str | None = Field(default=None, max_length=64)
    kinds: list[MemoryKind] | None = Field(default=None, max_length=16)
    token_budget: int | None = Field(default=None, ge=1, le=200_000)
    include_sources: bool = False

    @field_validator("since", "until", "now_iso")
    @classmethod
    def valid_time(cls, value: str | None) -> str | None:
        if value is not None:
            parse_utc(value)
        return value


class OutboxSearchRequest(_Req):
    query: str = Field(min_length=1, max_length=4096)
    limit: int = Field(default=10, ge=1, le=100)
    unconsolidated_only: bool = True
    source_ref: str | None = Field(default=None, max_length=1024)


class ReviewRequest(_Req):
    action: Literal["accept", "edit", "dismiss"]
    edited_content: str | None = Field(default=None, max_length=100_000)


class CorrectRequest(_Req):
    new_content: str = Field(min_length=1, max_length=100_000)
    retain_history: bool = False
    event_time: str | None = Field(default=None, max_length=64)

    @field_validator("event_time")
    @classmethod
    def valid_time(cls, value: str | None) -> str | None:
        if value is not None:
            parse_utc(value)
        return value


class RetractSourceRequest(_Req):
    source_ref: str = Field(min_length=1, max_length=1024)


class SweepExpiredRequest(_Req):
    now_iso: str | None = Field(default=None, max_length=64)
    dedup_key: str | None = Field(default=None, min_length=1, max_length=256)
    async_mode: bool = False

    @field_validator("now_iso")
    @classmethod
    def valid_time(cls, value: str | None) -> str | None:
        if value is not None:
            parse_utc(value)
        return value


class CompileContextRequest(_Req):
    session_key: str | None = Field(default=None, min_length=1, max_length=256)
    project_id: str | None = Field(default=None, min_length=1, max_length=256)
    l0_token_budget: int = Field(default=1200, ge=1, le=200_000)
    l1_token_budget: int = Field(default=1500, ge=1, le=200_000)
    l1_max_lines: int = Field(default=200, ge=0, le=2000)


class ExpandSourceRequest(_Req):
    frame_id: int | None = Field(default=None, ge=1)
    gop_id: str | None = Field(default=None, min_length=1, max_length=256)
    source_ref: str | None = Field(default=None, min_length=1, max_length=1024)
    token_budget: int = Field(default=2000, ge=1, le=200_000)
    include_history: bool = False

    @model_validator(mode="after")
    def require_target(self) -> ExpandSourceRequest:
        if self.include_history and (
            self.frame_id is None or self.gop_id is not None or self.source_ref is not None
        ):
            raise ValueError("Historical expansion requires a single frame_id")
        if self.frame_id is None and self.gop_id is None and self.source_ref is None:
            raise ValueError("Provide at least one of frame_id, gop_id, or source_ref")
        return self


class UpsertWorkingMemoryRequest(_Req):
    project_id: str | None = Field(default=None, max_length=256)
    status: WorkingStatus | None = None
    goal: str | None = Field(default=None, max_length=10_000)
    plan_markdown: str | None = Field(default=None, max_length=100_000)
    constraints: list[str] | None = Field(default=None, max_length=200)
    add_constraints: list[str] = Field(default_factory=list, max_length=200)
    todos: list[dict[str, Any]] | None = Field(default=None, max_length=500)
    blockers: list[str] | None = Field(default=None, max_length=200)
    handoff_notes: str | None = Field(default=None, max_length=50_000)


class ArchiveWorkingMemoryRequest(_Req):
    create_episodic_summary: bool = True
    handoff_notes: str | None = Field(default=None, max_length=50_000)


class PreCompactRequest(_Req):
    transcript_tail: str | None = Field(default=None, max_length=100_000)


class PostCompactRequest(_Req):
    token_budget: int = Field(default=2400, ge=1, le=200_000)


class RecordProcedureRequest(_Req):
    name: str = Field(min_length=1, max_length=256)
    content: str = Field(min_length=1, max_length=100_000)
    trigger_condition: str = Field(default="", max_length=4096)
    steps: list[str] = Field(default_factory=list, max_length=200)
    pitfalls: list[str] = Field(default_factory=list, max_length=200)
    environment: dict[str, Any] = Field(default_factory=dict)
    verified_by_user: bool = False
    gop_id: str | None = Field(default=None, min_length=1, max_length=256)


class RecordProcedureExecutionRequest(_Req):
    action: str = Field(default="", max_length=4096)
    expected: str = Field(default="", max_length=4096)
    actual: str = Field(default="", max_length=10_000)
    passed: bool
    environment: dict[str, Any] = Field(default_factory=dict)
    observed_at: str | None = Field(default=None, max_length=64)

    @field_validator("observed_at")
    @classmethod
    def valid_time(cls, value: str | None) -> str | None:
        if value is not None:
            parse_utc(value)
        return value


class DreamAuditRequest(_Req):
    max_frames: int = Field(default=50, ge=0, le=5000)
    fold_p_frames: bool = True
    dedup_key: str | None = Field(default=None, min_length=1, max_length=256)
    async_mode: bool = False


class TranscriptRecallRequest(_Req):
    query: str = Field(min_length=1, max_length=4096)
    max_bytes: int = Field(default=4096, ge=64, le=16384)
    include_observations: bool = True
    include_profile: bool = True
    obs_fraction: float = Field(default=0.55, ge=0.0, le=1.0)
    include_superseded: bool = False
    source_limit: int | None = Field(default=None, ge=1, le=32, strict=True)
    include_candidates: bool = False
    exclude_event_ids: list[str] | None = Field(default=None, max_length=64)
    only_event_ids: list[str] | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def focused_current_only(self) -> TranscriptRecallRequest:
        if self.source_limit is not None and self.include_superseded:
            raise ValueError("Focused source lookup requires current evidence")
        for field_name in ("exclude_event_ids", "only_event_ids"):
            vals = getattr(self, field_name)
            if vals is not None and any(not isinstance(v, str) or not v.strip() for v in vals):
                raise ValueError(f"{field_name} must contain non-empty event_id strings")
        return self
