"""Typed HTTP clients sharing one request-spec operations layer."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar
from urllib.parse import quote

from pydantic import TypeAdapter, ValidationError

from gluomem.client.models import (
    HEADER_NAMESPACE,
    HEADER_PRINCIPAL,
    HEADER_TENANT,
    ArchiveWorkingMemoryResponse,
    CompiledContextResponse,
    CorrectResponse,
    DreamAuditResponse,
    ExpandedSourceResponse,
    ExpandedUnitModel,
    ForgetResponse,
    IngestEventResponse,
    JobResponse,
    ListMemoriesResponse,
    ListProceduresResponse,
    MemoryFrameModel,
    MemoryKind,
    OutboxSearchResponse,
    OutboxTurnModel,
    PostCompactResponse,
    ProcedureResponse,
    ProvenanceModel,
    RecallResponse,
    RetractSourceResponse,
    ReviewResponse,
    ScopeModel,
    SourceType,
    SweepExpiredResponse,
    TranscriptRecallResponse,
    VerificationStatus,
    WorkingMemoryResponse,
    WorkingStatus,
)
from gluomem.embedding.reranker import make_reranker

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from gluomem.config.app_config import AppConfig
    from gluomem.context.evidence_selection import EvidenceSelection
    from gluomem.embedding.base import Embedder
    from gluomem.embedding.reranker import Reranker
    from gluomem.frames.store import Frame, FrameStore
    from gluomem.kg.graph import KnowledgeGraph
    from gluomem.llm.outputs import Extractors
    from gluomem.search.hybrid import HybridSearch
    from gluomem.search.semantic_transcript import SemanticTranscriptSearch
    from gluomem.service.jobs import JobQueue
    from gluomem.storage.db import MindDB
    from gluomem.storage.scope import MemoryScope

T = TypeVar("T")


class GluoMemApiError(RuntimeError):
    """The HTTP service returned a non-success response."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"GluoMem API error ({status_code}): {detail}")
        self.status_code, self.detail = status_code, detail


def _raise_for_error(response: Any) -> None:
    if 200 <= response.status_code < 300:
        return
    try:
        body = response.json()
        detail = str(body.get("detail", body)) if isinstance(body, dict) else str(body)
    except ValueError:
        detail = response.text
    raise GluoMemApiError(response.status_code, detail)


@dataclass(frozen=True)
class _Spec(Generic[T]):
    method: str
    path: str
    response: TypeAdapter[T]
    scope: ScopeModel | None = None
    json: dict[str, Any] | None = None
    params: dict[str, Any] | None = None


class _Operations:
    def __init__(self, default_scope: Any = None) -> None:
        self.scope = (
            ScopeModel.model_validate(default_scope) if default_scope is not None else ScopeModel()
        )

    def _spec(
        self,
        method: str,
        path: str,
        model: Any,
        *,
        scope: Any = None,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        public: bool = False,
    ) -> _Spec[Any]:
        effective = ScopeModel.model_validate(scope) if scope is not None else self.scope
        return _Spec(method, path, TypeAdapter(model), None if public else effective, json, params)

    def healthz(self) -> _Spec[dict[str, Any]]:
        return self._spec("GET", "/healthz", dict[str, Any], public=True)

    def readyz(self) -> _Spec[dict[str, Any]]:
        return self._spec("GET", "/readyz", dict[str, Any], public=True)

    def status(self, *, scope: Any = None) -> _Spec[dict[str, Any]]:
        return self._spec("GET", "/v1/status", dict[str, Any], scope=scope)

    def _event(
        self,
        *,
        event_id: str,
        source_ref: str,
        content: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        revision: int = 1,
        source_type: SourceType = "chat_turn",
        kind: MemoryKind | None = None,
        confidence: float = 1.0,
        require_review: bool = False,
        pinned: bool = False,
        event_time: str | None = None,
        created_at: str | None = None,
        force_reassert: bool = False,
        conflicts_with: int | None = None,
        scope: Any = None,
        async_mode: bool = False,
    ) -> _Spec[Any]:
        body: dict[str, Any] = {
            "event_id": event_id,
            "source_ref": source_ref,
            "content": content,
            "messages": messages or [],
            "revision": revision,
            "source_type": source_type,
            "kind": kind,
            "confidence": confidence,
            "require_review": require_review,
            "pinned": pinned,
            "event_time": event_time,
            "created_at": created_at,
            "force_reassert": force_reassert,
            "async_mode": async_mode,
        }
        if conflicts_with is not None:
            body["conflicts_with"] = conflicts_with
        return self._spec(
            "POST",
            "/v1/events",
            JobResponse if async_mode else IngestEventResponse,
            scope=scope,
            json=body,
        )

    def ingest_event(self, **kwargs: Any) -> _Spec[IngestEventResponse]:
        kwargs.pop("async_mode", None)
        return self._event(async_mode=False, **kwargs)

    def enqueue_event(self, **kwargs: Any) -> _Spec[JobResponse]:
        kwargs.pop("async_mode", None)
        return self._event(async_mode=True, **kwargs)

    def recall(
        self,
        query: str,
        *,
        k: int = 10,
        profile: str = "balanced",
        since: str | None = None,
        until: str | None = None,
        now_iso: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        token_budget: int | None = None,
        include_sources: bool = False,
        scope: Any = None,
    ) -> _Spec[RecallResponse]:
        body: dict[str, Any] = {
            "query": query,
            "k": k,
            "profile": profile,
            "since": since,
            "until": until,
            "now_iso": now_iso,
        }
        if kinds is not None:
            body["kinds"] = list(kinds)
        if token_budget is not None:
            body["token_budget"] = token_budget
        if include_sources:
            body["include_sources"] = True
        return self._spec(
            "POST",
            "/v1/memories:recall",
            RecallResponse,
            scope=scope,
            json=body,
        )

    def search_outbox(
        self,
        query: str,
        *,
        limit: int = 10,
        unconsolidated_only: bool = True,
        source_ref: str | None = None,
        scope: Any = None,
    ) -> _Spec[OutboxSearchResponse]:
        return self._spec(
            "POST",
            "/v1/outbox:search",
            OutboxSearchResponse,
            scope=scope,
            json={
                "query": query,
                "limit": limit,
                "unconsolidated_only": unconsolidated_only,
                "source_ref": source_ref,
            },
        )

    def list_memories(
        self,
        *,
        include_review_queue: bool = True,
        limit: int = 50,
        cursor: int = 0,
        kind: MemoryKind | None = None,
        source_ref: str | None = None,
        scope: Any = None,
    ) -> _Spec[ListMemoriesResponse]:
        params: dict[str, Any] = {
            "include_review_queue": include_review_queue,
            "limit": limit,
            "cursor": cursor,
        }
        if kind is not None:
            params["kind"] = kind
        if source_ref is not None:
            params["source_ref"] = source_ref
        return self._spec("GET", "/v1/memories", ListMemoriesResponse, scope=scope, params=params)

    def get_lineage(self, frame_id: int, *, scope: Any = None) -> _Spec[list[MemoryFrameModel]]:
        return self._spec(
            "GET", f"/v1/memories/{frame_id}/lineage", list[MemoryFrameModel], scope=scope
        )

    def review_memory(
        self,
        frame_id: int,
        action: Literal["accept", "edit", "dismiss"],
        *,
        edited_content: str | None = None,
        scope: Any = None,
    ) -> _Spec[ReviewResponse]:
        return self._spec(
            "POST",
            f"/v1/memories/{frame_id}:review",
            ReviewResponse,
            scope=scope,
            json={"action": action, "edited_content": edited_content},
        )

    def correct_memory(
        self,
        frame_id: int,
        new_content: str,
        *,
        scope: Any = None,
        retain_history: bool = False,
        event_time: str | None = None,
    ) -> _Spec[CorrectResponse]:
        return self._spec(
            "POST",
            f"/v1/memories/{frame_id}:correct",
            CorrectResponse,
            scope=scope,
            json={
                "new_content": new_content,
                **({"retain_history": True} if retain_history else {}),
                **({"event_time": event_time} if event_time is not None else {}),
            },
        )

    def forget_memory(
        self, frame_id: int, *, scope: Any = None, version_only: bool = False
    ) -> _Spec[ForgetResponse]:
        # A distinct path makes an older server reject a version-only request.
        path = f"/v1/memories/{frame_id}" + ("/version" if version_only else "")
        return self._spec("DELETE", path, ForgetResponse, scope=scope)

    def retract_source(self, source_ref: str, *, scope: Any = None) -> _Spec[RetractSourceResponse]:
        return self._spec(
            "POST",
            "/v1/sources:retract",
            RetractSourceResponse,
            scope=scope,
            json={"source_ref": source_ref},
        )

    def _sweep_expired(
        self,
        *,
        now_iso: str | None = None,
        dedup_key: str | None = None,
        scope: Any = None,
        async_mode: bool = False,
    ) -> _Spec[Any]:
        body: dict[str, Any] = {"now_iso": now_iso, "async_mode": async_mode}
        if dedup_key is not None:
            body["dedup_key"] = dedup_key
        return self._spec(
            "POST",
            "/v1/memories:sweep-expired",
            JobResponse if async_mode else SweepExpiredResponse,
            scope=scope,
            json=body,
        )

    def sweep_expired(self, **kwargs: Any) -> _Spec[SweepExpiredResponse]:
        return self._sweep_expired(**kwargs)

    def enqueue_sweep_expired(self, **kwargs: Any) -> _Spec[JobResponse]:
        return self._sweep_expired(async_mode=True, **kwargs)

    def export_memories(self, *, scope: Any = None) -> _Spec[dict[str, Any]]:
        return self._spec("POST", "/v1/memories:export", dict[str, Any], scope=scope)

    def recall_dual_loop(
        self,
        query: str,
        *,
        max_bytes: int = 4096,
        include_observations: bool = True,
        include_profile: bool = True,
        obs_fraction: float = 0.55,
        include_superseded: bool = False,
        source_limit: int | None = None,
        include_candidates: bool = False,
        exclude_event_ids: Sequence[str] | None = None,
        only_event_ids: Sequence[str] | None = None,
        scope: Any = None,
    ) -> _Spec[TranscriptRecallResponse]:
        return self._spec(
            "POST",
            "/v1/transcript:recall",
            TranscriptRecallResponse,
            scope=scope,
            json={
                "query": query,
                "max_bytes": max_bytes,
                "include_observations": include_observations,
                "include_profile": include_profile,
                "obs_fraction": obs_fraction,
                "include_superseded": include_superseded,
                **({"source_limit": source_limit} if source_limit is not None else {}),
                **({"include_candidates": True} if include_candidates else {}),
                **(
                    {"exclude_event_ids": list(exclude_event_ids)}
                    if exclude_event_ids is not None
                    else {}
                ),
                **({"only_event_ids": list(only_event_ids)} if only_event_ids is not None else {}),
            },
        )

    def compile_context(
        self,
        *,
        session_key: str | None = None,
        project_id: str | None = None,
        l0_token_budget: int = 1200,
        l1_token_budget: int = 1500,
        l1_max_lines: int = 200,
        scope: Any = None,
    ) -> _Spec[CompiledContextResponse]:
        return self._spec(
            "POST",
            "/v1/context:compile",
            CompiledContextResponse,
            scope=scope,
            json={
                "session_key": session_key,
                "project_id": project_id,
                "l0_token_budget": l0_token_budget,
                "l1_token_budget": l1_token_budget,
                "l1_max_lines": l1_max_lines,
            },
        )

    def expand_source(
        self,
        *,
        frame_id: int | None = None,
        gop_id: str | None = None,
        source_ref: str | None = None,
        token_budget: int = 2000,
        include_history: bool = False,
        scope: Any = None,
    ) -> _Spec[ExpandedSourceResponse]:
        return self._spec(
            "POST",
            "/v1/memories:expand",
            ExpandedSourceResponse,
            scope=scope,
            json={
                "frame_id": frame_id,
                "gop_id": gop_id,
                "source_ref": source_ref,
                "token_budget": token_budget,
                **({"include_history": True} if include_history else {}),
            },
        )

    def get_working_memory(
        self, session_key: str = "default", *, scope: Any = None
    ) -> _Spec[WorkingMemoryResponse]:
        enc = quote(session_key, safe="")
        return self._spec("GET", f"/v1/working-memory/{enc}", WorkingMemoryResponse, scope=scope)

    def upsert_working_memory(
        self,
        session_key: str = "default",
        *,
        project_id: str | None = None,
        status: WorkingStatus | None = None,
        goal: str | None = None,
        plan_markdown: str | None = None,
        constraints: Sequence[str] | None = None,
        add_constraints: Sequence[str] = (),
        todos: Sequence[dict[str, Any]] | None = None,
        blockers: Sequence[str] | None = None,
        handoff_notes: str | None = None,
        scope: Any = None,
    ) -> _Spec[WorkingMemoryResponse]:
        enc = quote(session_key, safe="")
        body: dict[str, Any] = {
            "project_id": project_id,
            "status": status,
            "goal": goal,
            "plan_markdown": plan_markdown,
            "constraints": list(constraints) if constraints is not None else None,
            "add_constraints": list(add_constraints),
            "todos": [dict(t) for t in todos] if todos is not None else None,
            "blockers": list(blockers) if blockers is not None else None,
            "handoff_notes": handoff_notes,
        }
        return self._spec(
            "PUT", f"/v1/working-memory/{enc}", WorkingMemoryResponse, scope=scope, json=body
        )

    def archive_working_memory(
        self,
        session_key: str = "default",
        *,
        create_episodic_summary: bool = True,
        handoff_notes: str | None = None,
        scope: Any = None,
    ) -> _Spec[ArchiveWorkingMemoryResponse]:
        enc = quote(session_key, safe="")
        return self._spec(
            "POST",
            f"/v1/working-memory/{enc}:archive",
            ArchiveWorkingMemoryResponse,
            scope=scope,
            json={
                "create_episodic_summary": create_episodic_summary,
                "handoff_notes": handoff_notes,
            },
        )

    def pre_compact(
        self,
        session_key: str = "default",
        *,
        transcript_tail: str | None = None,
        scope: Any = None,
    ) -> _Spec[WorkingMemoryResponse]:
        enc = quote(session_key, safe="")
        return self._spec(
            "POST",
            f"/v1/working-memory/{enc}:pre-compact",
            WorkingMemoryResponse,
            scope=scope,
            json={"transcript_tail": transcript_tail},
        )

    def post_compact(
        self,
        session_key: str = "default",
        *,
        token_budget: int = 2400,
        scope: Any = None,
    ) -> _Spec[PostCompactResponse]:
        enc = quote(session_key, safe="")
        return self._spec(
            "POST",
            f"/v1/working-memory/{enc}:post-compact",
            PostCompactResponse,
            scope=scope,
            json={"token_budget": token_budget},
        )

    def record_procedure(
        self,
        *,
        name: str,
        content: str,
        trigger_condition: str = "",
        steps: Sequence[str] = (),
        pitfalls: Sequence[str] = (),
        environment: dict[str, Any] | None = None,
        verified_by_user: bool = False,
        gop_id: str | None = None,
        scope: Any = None,
    ) -> _Spec[ProcedureResponse]:
        return self._spec(
            "POST",
            "/v1/procedures",
            ProcedureResponse,
            scope=scope,
            json={
                "name": name,
                "content": content,
                "trigger_condition": trigger_condition,
                "steps": list(steps),
                "pitfalls": list(pitfalls),
                "environment": dict(environment or {}),
                "verified_by_user": verified_by_user,
                "gop_id": gop_id,
            },
        )

    def record_procedure_execution(
        self,
        frame_id: int,
        *,
        action: str = "",
        expected: str = "",
        actual: str = "",
        passed: bool,
        environment: dict[str, Any] | None = None,
        observed_at: str | None = None,
        scope: Any = None,
    ) -> _Spec[ProcedureResponse]:
        return self._spec(
            "POST",
            f"/v1/procedures/{frame_id}:executions",
            ProcedureResponse,
            scope=scope,
            json={
                "action": action,
                "expected": expected,
                "actual": actual,
                "passed": passed,
                "environment": dict(environment or {}),
                "observed_at": observed_at,
            },
        )

    def list_procedures(
        self,
        *,
        statuses: Sequence[VerificationStatus] | None = None,
        limit: int = 50,
        scope: Any = None,
    ) -> _Spec[ListProceduresResponse]:
        params: dict[str, Any] = {"limit": limit}
        if statuses is not None:
            params["statuses"] = list(statuses)
        return self._spec(
            "GET", "/v1/procedures", ListProceduresResponse, scope=scope, params=params
        )

    def _dream_audit(
        self,
        *,
        max_frames: int = 50,
        fold_p_frames: bool = True,
        dedup_key: str | None = None,
        scope: Any = None,
        async_mode: bool = False,
    ) -> _Spec[Any]:
        body: dict[str, Any] = {
            "max_frames": max_frames,
            "fold_p_frames": fold_p_frames,
            "async_mode": async_mode,
        }
        if dedup_key is not None:
            body["dedup_key"] = dedup_key
        return self._spec(
            "POST",
            "/v1/maintenance/dream-audit",
            JobResponse if async_mode else DreamAuditResponse,
            scope=scope,
            json=body,
        )

    def dream_audit(self, **kwargs: Any) -> _Spec[DreamAuditResponse]:
        kwargs.pop("async_mode", None)
        return self._dream_audit(async_mode=False, **kwargs)

    def enqueue_dream_audit(self, **kwargs: Any) -> _Spec[JobResponse]:
        kwargs.pop("async_mode", None)
        return self._dream_audit(async_mode=True, **kwargs)

    def get_job(self, job_id: int, *, scope: Any = None) -> _Spec[JobResponse]:
        return self._spec("GET", f"/v1/jobs/{job_id}", JobResponse, scope=scope)


class _Transport:
    def _setup(self, service_key: str, default_scope: Any) -> None:
        self._key = service_key
        self._ops = _Operations(default_scope)

    def _request(self, spec: _Spec[Any]) -> dict[str, Any]:
        headers = (
            {}
            if spec.scope is None
            else {
                "Authorization": f"Bearer {self._key}",
                HEADER_TENANT: spec.scope.tenant_id,
                HEADER_PRINCIPAL: spec.scope.principal_id,
                HEADER_NAMESPACE: spec.scope.namespace,
            }
        )
        return {
            "method": spec.method,
            "url": spec.path,
            "headers": headers,
            "json": spec.json,
            "params": spec.params,
        }


class GluoMemClient(_Transport):
    """Synchronous typed client for the GluoMem v1 API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        service_key: str,
        default_scope: Any = None,
        timeout: float = 10.0,
        transport: Any = None,
    ) -> None:
        import httpx

        self._setup(service_key, default_scope)
        self._client = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> GluoMemClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _send(self, spec: _Spec[T]) -> T:
        response = self._client.request(**self._request(spec))
        _raise_for_error(response)
        return spec.response.validate_python(response.json())

    def healthz(self, **kwargs: Any) -> dict[str, Any]:
        return self._send(self._ops.healthz(**kwargs))

    def readyz(self, **kwargs: Any) -> dict[str, Any]:
        return self._send(self._ops.readyz(**kwargs))

    def status(self, **kwargs: Any) -> dict[str, Any]:
        return self._send(self._ops.status(**kwargs))

    def ingest_event(self, **kwargs: Any) -> IngestEventResponse:
        return self._send(self._ops.ingest_event(**kwargs))

    def enqueue_event(self, **kwargs: Any) -> JobResponse:
        return self._send(self._ops.enqueue_event(**kwargs))

    def recall(self, query: str, **kwargs: Any) -> RecallResponse:
        return self._send(self._ops.recall(query, **kwargs))

    def recall_dual_loop(self, query: str, **kwargs: Any) -> TranscriptRecallResponse:
        return self._send(self._ops.recall_dual_loop(query, **kwargs))

    def search_outbox(self, query: str, **kwargs: Any) -> OutboxSearchResponse:
        return self._send(self._ops.search_outbox(query, **kwargs))

    def list_memories(self, **kwargs: Any) -> ListMemoriesResponse:
        return self._send(self._ops.list_memories(**kwargs))

    def get_lineage(self, frame_id: int, **kwargs: Any) -> list[MemoryFrameModel]:
        return self._send(self._ops.get_lineage(frame_id, **kwargs))

    def review_memory(
        self, frame_id: int, action: Literal["accept", "edit", "dismiss"], **kwargs: Any
    ) -> ReviewResponse:
        return self._send(self._ops.review_memory(frame_id, action, **kwargs))

    def correct_memory(self, frame_id: int, new_content: str, **kwargs: Any) -> CorrectResponse:
        return self._send(self._ops.correct_memory(frame_id, new_content, **kwargs))

    def forget_memory(self, frame_id: int, **kwargs: Any) -> ForgetResponse:
        return self._send(self._ops.forget_memory(frame_id, **kwargs))

    def retract_source(self, source_ref: str, **kwargs: Any) -> RetractSourceResponse:
        return self._send(self._ops.retract_source(source_ref, **kwargs))

    def sweep_expired(self, **kwargs: Any) -> SweepExpiredResponse:
        return self._send(self._ops.sweep_expired(**kwargs))

    def enqueue_sweep_expired(self, **kwargs: Any) -> JobResponse:
        return self._send(self._ops.enqueue_sweep_expired(**kwargs))

    def export_memories(self, **kwargs: Any) -> dict[str, Any]:
        return self._send(self._ops.export_memories(**kwargs))

    def compile_context(self, **kwargs: Any) -> CompiledContextResponse:
        return self._send(self._ops.compile_context(**kwargs))

    def expand_source(self, **kwargs: Any) -> ExpandedSourceResponse:
        return self._send(self._ops.expand_source(**kwargs))

    def get_working_memory(
        self, session_key: str = "default", **kwargs: Any
    ) -> WorkingMemoryResponse:
        return self._send(self._ops.get_working_memory(session_key, **kwargs))

    def upsert_working_memory(
        self, session_key: str = "default", **kwargs: Any
    ) -> WorkingMemoryResponse:
        return self._send(self._ops.upsert_working_memory(session_key, **kwargs))

    def archive_working_memory(
        self, session_key: str = "default", **kwargs: Any
    ) -> ArchiveWorkingMemoryResponse:
        return self._send(self._ops.archive_working_memory(session_key, **kwargs))

    def pre_compact(self, session_key: str = "default", **kwargs: Any) -> WorkingMemoryResponse:
        return self._send(self._ops.pre_compact(session_key, **kwargs))

    def post_compact(self, session_key: str = "default", **kwargs: Any) -> PostCompactResponse:
        return self._send(self._ops.post_compact(session_key, **kwargs))

    def record_procedure(self, **kwargs: Any) -> ProcedureResponse:
        return self._send(self._ops.record_procedure(**kwargs))

    def record_procedure_execution(self, frame_id: int, **kwargs: Any) -> ProcedureResponse:
        return self._send(self._ops.record_procedure_execution(frame_id, **kwargs))

    def list_procedures(self, **kwargs: Any) -> ListProceduresResponse:
        return self._send(self._ops.list_procedures(**kwargs))

    def dream_audit(self, **kwargs: Any) -> DreamAuditResponse:
        return self._send(self._ops.dream_audit(**kwargs))

    def enqueue_dream_audit(self, **kwargs: Any) -> JobResponse:
        return self._send(self._ops.enqueue_dream_audit(**kwargs))

    def get_job(self, job_id: int, **kwargs: Any) -> JobResponse:
        return self._send(self._ops.get_job(job_id, **kwargs))


class AsyncGluoMemClient(_Transport):
    """Asynchronous typed client for the GluoMem v1 API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        service_key: str,
        default_scope: Any = None,
        timeout: float = 10.0,
        transport: Any = None,
    ) -> None:
        import httpx

        self._setup(service_key, default_scope)
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> AsyncGluoMemClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def _asend(self, spec: _Spec[T]) -> T:
        response = await self._client.request(**self._request(spec))
        _raise_for_error(response)
        return spec.response.validate_python(response.json())

    async def healthz(self, **kwargs: Any) -> dict[str, Any]:
        return await self._asend(self._ops.healthz(**kwargs))

    async def readyz(self, **kwargs: Any) -> dict[str, Any]:
        return await self._asend(self._ops.readyz(**kwargs))

    async def status(self, **kwargs: Any) -> dict[str, Any]:
        return await self._asend(self._ops.status(**kwargs))

    async def ingest_event(self, **kwargs: Any) -> IngestEventResponse:
        return await self._asend(self._ops.ingest_event(**kwargs))

    async def enqueue_event(self, **kwargs: Any) -> JobResponse:
        return await self._asend(self._ops.enqueue_event(**kwargs))

    async def recall(self, query: str, **kwargs: Any) -> RecallResponse:
        return await self._asend(self._ops.recall(query, **kwargs))

    async def recall_dual_loop(self, query: str, **kwargs: Any) -> TranscriptRecallResponse:
        return await self._asend(self._ops.recall_dual_loop(query, **kwargs))

    async def search_outbox(self, query: str, **kwargs: Any) -> OutboxSearchResponse:
        return await self._asend(self._ops.search_outbox(query, **kwargs))

    async def list_memories(self, **kwargs: Any) -> ListMemoriesResponse:
        return await self._asend(self._ops.list_memories(**kwargs))

    async def get_lineage(self, frame_id: int, **kwargs: Any) -> list[MemoryFrameModel]:
        return await self._asend(self._ops.get_lineage(frame_id, **kwargs))

    async def review_memory(
        self, frame_id: int, action: Literal["accept", "edit", "dismiss"], **kwargs: Any
    ) -> ReviewResponse:
        return await self._asend(self._ops.review_memory(frame_id, action, **kwargs))

    async def correct_memory(
        self, frame_id: int, new_content: str, **kwargs: Any
    ) -> CorrectResponse:
        return await self._asend(self._ops.correct_memory(frame_id, new_content, **kwargs))

    async def forget_memory(self, frame_id: int, **kwargs: Any) -> ForgetResponse:
        return await self._asend(self._ops.forget_memory(frame_id, **kwargs))

    async def retract_source(self, source_ref: str, **kwargs: Any) -> RetractSourceResponse:
        return await self._asend(self._ops.retract_source(source_ref, **kwargs))

    async def sweep_expired(self, **kwargs: Any) -> SweepExpiredResponse:
        return await self._asend(self._ops.sweep_expired(**kwargs))

    async def enqueue_sweep_expired(self, **kwargs: Any) -> JobResponse:
        return await self._asend(self._ops.enqueue_sweep_expired(**kwargs))

    async def export_memories(self, **kwargs: Any) -> dict[str, Any]:
        return await self._asend(self._ops.export_memories(**kwargs))

    async def compile_context(self, **kwargs: Any) -> CompiledContextResponse:
        return await self._asend(self._ops.compile_context(**kwargs))

    async def expand_source(self, **kwargs: Any) -> ExpandedSourceResponse:
        return await self._asend(self._ops.expand_source(**kwargs))

    async def get_working_memory(
        self, session_key: str = "default", **kwargs: Any
    ) -> WorkingMemoryResponse:
        return await self._asend(self._ops.get_working_memory(session_key, **kwargs))

    async def upsert_working_memory(
        self, session_key: str = "default", **kwargs: Any
    ) -> WorkingMemoryResponse:
        return await self._asend(self._ops.upsert_working_memory(session_key, **kwargs))

    async def archive_working_memory(
        self, session_key: str = "default", **kwargs: Any
    ) -> ArchiveWorkingMemoryResponse:
        return await self._asend(self._ops.archive_working_memory(session_key, **kwargs))

    async def pre_compact(
        self, session_key: str = "default", **kwargs: Any
    ) -> WorkingMemoryResponse:
        return await self._asend(self._ops.pre_compact(session_key, **kwargs))

    async def post_compact(
        self, session_key: str = "default", **kwargs: Any
    ) -> PostCompactResponse:
        return await self._asend(self._ops.post_compact(session_key, **kwargs))

    async def record_procedure(self, **kwargs: Any) -> ProcedureResponse:
        return await self._asend(self._ops.record_procedure(**kwargs))

    async def record_procedure_execution(self, frame_id: int, **kwargs: Any) -> ProcedureResponse:
        return await self._asend(self._ops.record_procedure_execution(frame_id, **kwargs))

    async def list_procedures(self, **kwargs: Any) -> ListProceduresResponse:
        return await self._asend(self._ops.list_procedures(**kwargs))

    async def dream_audit(self, **kwargs: Any) -> DreamAuditResponse:
        return await self._asend(self._ops.dream_audit(**kwargs))

    async def enqueue_dream_audit(self, **kwargs: Any) -> JobResponse:
        return await self._asend(self._ops.enqueue_dream_audit(**kwargs))

    async def get_job(self, job_id: int, **kwargs: Any) -> JobResponse:
        return await self._asend(self._ops.get_job(job_id, **kwargs))


def _group_frames(
    frames: Sequence[MemoryFrameModel],
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    kinds: dict[str, list[int]] = {}
    refs: dict[str, list[int]] = {}
    for frame in frames:
        kinds.setdefault(frame.kind, []).append(frame.id)
        for ref in sorted({p.source_ref for p in frame.provenance}) or [f"gop:{frame.gop_id}"]:
            refs.setdefault(ref, []).append(frame.id)
    return kinds, refs


_UNSET: Any = object()


def _is_fake_embedder(embedder: Any) -> bool:
    fp = getattr(embedder, "fingerprint", None)
    return getattr(fp, "implementation", None) == "gluomem.mock"


def _resolve_reranker(
    cfg: AppConfig,
    *,
    reranker: Reranker | None = _UNSET,
    embedder: Any = None,
) -> Reranker | None:
    if reranker is not _UNSET:
        return reranker
    if not cfg.search.rerank.enabled:
        return None
    if cfg.search.abstain.score != "rerank" and _is_fake_embedder(embedder):
        return None
    return make_reranker(cfg)


class EmbeddedMemoryClient:
    """In-process memory client with the same surface and contracts as ``GluoMemClient``."""

    def __init__(
        self,
        db: MindDB,
        store: FrameStore | None = None,
        *,
        cfg: AppConfig | None = None,
        default_scope: Any = None,
        search: HybridSearch | None = None,
        kg: KnowledgeGraph | None = None,
        queue: JobQueue | None = None,
        extractors: Extractors | None = None,
        reranker: Reranker | None = _UNSET,
        owns_db: bool = False,
    ) -> None:
        from gluomem.config.app_config import AppConfig as _AppConfig
        from gluomem.embedding.providers import make_embedder
        from gluomem.frames.store import FrameStore as _FrameStore
        from gluomem.kg.graph import KnowledgeGraph as _KnowledgeGraph
        from gluomem.search.hybrid import HybridSearch as _HybridSearch
        from gluomem.service.jobs import JobQueue as _JobQueue
        from gluomem.storage.scope import (
            DEFAULT_SCOPE,
            resolve_scope,
        )
        from gluomem.storage.scope import (
            MemoryScope as _MemoryScope,
        )

        self.db = db
        self.cfg = cfg if cfg is not None else _AppConfig()
        base_scope = store.scope if store is not None else DEFAULT_SCOPE
        if default_scope is None:
            self._default_scope = resolve_scope(None, default=base_scope)
        elif isinstance(default_scope, _MemoryScope):
            self._default_scope = resolve_scope(default_scope, default=base_scope)
        else:
            sm = ScopeModel.model_validate(default_scope)
            self._default_scope = resolve_scope(
                _MemoryScope(sm.tenant_id, sm.principal_id, sm.namespace),
                default=base_scope,
            )
        if store is None:
            store = _FrameStore(
                db,
                embedder=make_embedder(self.cfg),
                chunking=self.cfg.chunking,
                scope=self._default_scope,
                lifecycle=self.cfg.lifecycle,
            )
        self.store = store
        self.kg = kg if kg is not None else _KnowledgeGraph(db, scope=self._default_scope)
        if search is not None:
            self._reranker: Reranker | None = search._reranker if reranker is _UNSET else reranker
            self.search = search
        else:
            self._reranker = _resolve_reranker(
                self.cfg, reranker=reranker, embedder=self.store.embedder
            )
            self.search = _HybridSearch(
                db, self.store, self.cfg, kg=self.kg, reranker=self._reranker
            )
        self.queue = queue if queue is not None else _JobQueue(db.backend)
        self.extractors = extractors
        self._owns_db = owns_db

    @classmethod
    def open(
        cls,
        path: str | Path | None = None,
        *,
        cfg: AppConfig | None = None,
        default_scope: Any = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = _UNSET,
        extractors: Extractors | None = _UNSET,
    ) -> EmbeddedMemoryClient:
        from gluomem.config.app_config import AppConfig as _AppConfig
        from gluomem.embedding.providers import make_embedder
        from gluomem.frames.store import FrameStore as _FrameStore
        from gluomem.llm import make_extractors
        from gluomem.storage.db import MindDB as _MindDB
        from gluomem.storage.scope import (
            MemoryScope as _MemoryScope,
        )
        from gluomem.storage.scope import (
            resolve_scope,
        )

        eff_cfg = cfg if cfg is not None else _AppConfig()
        eff_embedder = embedder if embedder is not None else make_embedder(eff_cfg)
        eff_reranker = _resolve_reranker(eff_cfg, reranker=reranker, embedder=eff_embedder)
        eff_extractors: Extractors | None = (
            make_extractors(eff_cfg) if extractors is _UNSET else extractors
        )
        if default_scope is None:
            scope = resolve_scope(None)
        elif isinstance(default_scope, _MemoryScope):
            scope = resolve_scope(default_scope)
        else:
            sm = ScopeModel.model_validate(default_scope)
            scope = resolve_scope(_MemoryScope(sm.tenant_id, sm.principal_id, sm.namespace))
        backend_type: Literal["sqlite", "postgres"] = (
            "postgres" if eff_cfg.storage.backend == "postgres" else "sqlite"
        )
        db = _MindDB(
            path if path is not None else eff_cfg.storage.path,
            dim=eff_embedder.dim,
            backend_type=backend_type,
            dsn=eff_cfg.storage.dsn,
            postgres_schema=eff_cfg.storage.postgres_schema,
        )
        store = _FrameStore(
            db,
            embedder=eff_embedder,
            chunking=eff_cfg.chunking,
            scope=scope,
            lifecycle=eff_cfg.lifecycle,
        )
        return cls(
            db,
            store,
            cfg=eff_cfg,
            default_scope=scope,
            reranker=eff_reranker,
            extractors=eff_extractors,
            owns_db=True,
        )

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    def __enter__(self) -> EmbeddedMemoryClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _scope(self, scope: Any = None) -> MemoryScope:
        from gluomem.storage.scope import MemoryScope as _MemoryScope

        if scope is None:
            return self._default_scope
        if isinstance(scope, _MemoryScope):
            return scope
        validated = ScopeModel.model_validate(scope)
        return _MemoryScope(validated.tenant_id, validated.principal_id, validated.namespace)

    def _frames(self, frames: Sequence[Frame], scope: MemoryScope) -> list[MemoryFrameModel]:
        from gluomem.storage.scope import scope_sql

        if not frames:
            return []
        ids = [frame.id for frame in frames]
        rows = self.db.fetchall(
            f"SELECT * FROM memory_provenance WHERE {scope_sql()} "
            f"AND frame_id IN ({','.join('?' for _ in ids)}) ORDER BY id",
            (*scope.as_tuple(), *ids),
        )
        provenance: dict[int, list[ProvenanceModel]] = {}
        for row in rows:
            provenance.setdefault(row["frame_id"], []).append(
                ProvenanceModel.model_validate(dict(row))
            )
        models = [MemoryFrameModel.model_validate(frame) for frame in frames]
        for model in models:
            model.provenance = provenance.get(model.id, [])
        return models

    def _call(self, fn: Callable[[], T]) -> T:
        from gluomem.service.jobs import BackpressureError, EventConflictError

        try:
            return fn()
        except KeyError as exc:
            raise GluoMemApiError(404, "Memory resource not found") from exc
        except EventConflictError as exc:
            raise GluoMemApiError(409, str(exc)) from exc
        except BackpressureError as exc:
            raise GluoMemApiError(429, str(exc)) from exc
        except (ValueError, ValidationError) as exc:
            raise GluoMemApiError(422, str(exc)) from exc

    def healthz(self) -> dict[str, Any]:
        return {"status": "ok"}

    def readyz(self) -> dict[str, Any]:
        if self.db.scalar("SELECT 1") != 1:
            raise GluoMemApiError(503, "Database probe failed")
        return {"status": "ok"}

    def status(self, *, scope: Any = None) -> dict[str, Any]:
        from gluomem.embedding.compat import stored_fingerprint

        def _op() -> dict[str, Any]:
            eff_scope = self._scope(scope)
            fp = stored_fingerprint(self.db)
            return {
                "dialect": self.db.dialect,
                "embedder_fingerprint": fp.to_json() if fp else None,
                "queue": self.queue.queue_stats(eff_scope),
            }

        return self._call(_op)

    def ingest_event(self, *, scope: Any = None, **kwargs: Any) -> IngestEventResponse:
        from gluomem.service.schemas import IngestEventRequest
        from gluomem.write.events import ingest_source_event

        def _op() -> IngestEventResponse:
            eff_scope = self._scope(scope)
            req = IngestEventRequest.model_validate(kwargs)
            result = ingest_source_event(
                req.to_source_event(eff_scope),
                store=self.store,
                kg=self.kg,
                cfg=self.cfg,
                extractors=self.extractors,
            )
            return IngestEventResponse(
                source_event_row_id=result.event_row_id,
                event_id=result.event_id,
                revision=result.revision,
                deduped_event=result.deduplicated,
                frames=self._frames(result.frames, eff_scope),
                suppressed_hashes=result.suppressed_hashes,
            )

        return self._call(_op)

    def enqueue_event(self, *, scope: Any = None, **kwargs: Any) -> JobResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.service.jobs import write_transaction
        from gluomem.service.schemas import IngestEventRequest
        from gluomem.write.outbox import stage_event_outbox

        def _op() -> JobResponse:
            eff_scope = self._scope(scope)
            req = IngestEventRequest.model_validate({**kwargs, "async_mode": True})
            with write_transaction(self.db.backend):
                job = self.queue.enqueue(
                    eff_scope,
                    "ingest_event",
                    f"{req.event_id}:{req.revision}",
                    req.model_dump(exclude={"async_mode"}),
                )
                stage_event_outbox(self.db.backend, req.to_source_event(eff_scope), scope=eff_scope)
            return JobResponse.model_validate(job)

        return self._call(_op)

    def search_outbox(
        self,
        query: str,
        *,
        limit: int = 10,
        unconsolidated_only: bool = True,
        source_ref: str | None = None,
        scope: Any = None,
    ) -> OutboxSearchResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.service.schemas import OutboxSearchRequest
        from gluomem.write.outbox import search_episodic_outbox

        def _op() -> OutboxSearchResponse:
            eff_scope = self._scope(scope)
            req = OutboxSearchRequest.model_validate(
                {
                    "query": query,
                    "limit": limit,
                    "unconsolidated_only": unconsolidated_only,
                    "source_ref": source_ref,
                }
            )
            started = time.perf_counter()
            raw_hits = search_episodic_outbox(
                self.db.backend,
                req.query,
                scope=eff_scope,
                limit=req.limit,
                unconsolidated_only=req.unconsolidated_only,
                source_ref=req.source_ref,
            )
            return OutboxSearchResponse(
                hits=[OutboxTurnModel.model_validate(hit) for hit in raw_hits],
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )

        return self._call(_op)

    def recall(
        self,
        query: str,
        *,
        k: int = 10,
        profile: str = "balanced",
        since: str | None = None,
        until: str | None = None,
        now_iso: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        token_budget: int | None = None,
        include_sources: bool = False,
        scope: Any = None,
    ) -> RecallResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.search.sources import recall_hit_model
        from gluomem.service.schemas import RecallRequest

        def _op() -> RecallResponse:
            eff_scope = self._scope(scope)
            req = RecallRequest.model_validate(
                {
                    "query": query,
                    "k": k,
                    "profile": profile,
                    "since": since,
                    "until": until,
                    "now_iso": now_iso,
                    "kinds": list(kinds) if kinds is not None else None,
                    "token_budget": token_budget,
                    "include_sources": include_sources,
                }
            )
            if req.profile not in self.cfg.scoring.profiles:
                raise ValueError("Unknown scoring profile")
            started = time.perf_counter()
            result = self.search.search(
                req.query,
                limit=req.k,
                profile=req.profile,
                since=req.since,
                until=req.until,
                scope=eff_scope,
                now_iso=req.now_iso,
                kinds=req.kinds,
                token_budget=req.token_budget,
                include_sources=True,
            )
            frames = self._frames([hit.frame for hit in result.hits], eff_scope)
            hits = [
                recall_hit_model(hit, frame, include_sources=req.include_sources)
                for hit, frame in zip(result.hits, frames, strict=True)
            ]
            return RecallResponse(
                hits=hits,
                abstained=result.abstained,
                abstention=asdict(result.abstention) if result.abstention is not None else {},
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )

        return self._call(_op)

    def recall_transcript(
        self,
        query: str,
        *,
        source_event_row_ids: Sequence[int],
        scope: MemoryScope,
        join_pages: bool = False,
        max_bytes: int = 4096,
        rank_adjacent: bool = False,
    ) -> str:
        """Rank active verified transcript excerpts from explicitly admitted events.

        Supply ingest receipt IDs in source chronology and pass an authorized scope.
        For consecutive chunks of a single transcript, request exact page joining.
        Each call reads the current source and frame lifecycle state.
        On embedded SQLite, set `rank_adjacent=True` to expand lexical ranking
        to neighboring units in the same verified segment and dated section.
        """
        from gluomem.search.transcript import recall_transcript
        from gluomem.storage.scope import MemoryScope as _MemoryScope

        def _op() -> str:
            if not isinstance(scope, _MemoryScope):
                raise ValueError("Transcript recall requires an explicit MemoryScope")
            return recall_transcript(
                self.db.backend,
                query,
                tuple(source_event_row_ids),
                scope=scope,
                join_pages=join_pages,
                max_bytes=max_bytes,
                rank_adjacent=rank_adjacent,
            )

        return self._call(_op)

    def recall_transcript_passages(
        self,
        query: str,
        *,
        source_event_row_ids: Sequence[int],
        scope: MemoryScope,
        join_pages: bool = False,
        include_native: bool = True,
        max_bytes: int = 4096,
        now_iso: str | None = None,
    ) -> str:
        """Combine native recall with character-ranked active transcript passages.

        Both lanes require explicit receipt admission and current source verification.
        Supply receipt IDs in transcript order. Native evidence can use up to half the
        byte budget. Set `include_native=False` to use character ranking alone.
        """
        from gluomem.search.transcript_passages import recall_passages
        from gluomem.storage.scope import MemoryScope as _MemoryScope

        def _op() -> str:
            if not isinstance(scope, _MemoryScope):
                raise ValueError("Transcript recall requires an explicit MemoryScope")

            def native_recall() -> RecallResponse:
                return self.recall(query, now_iso=now_iso, include_sources=True, scope=scope)

            return recall_passages(
                self.db.backend,
                query,
                tuple(source_event_row_ids),
                scope=scope,
                join_pages=join_pages,
                max_bytes=max_bytes,
                now_iso=now_iso,
                native_recall=native_recall if include_native else None,
            )

        return self._call(_op)

    def recall_semantic_transcript(
        self,
        query: str,
        *,
        semantic: SemanticTranscriptSearch,
        source_event_row_ids: Sequence[int],
        scope: MemoryScope,
        join_pages: bool = False,
        max_bytes: int = 4096,
    ) -> str:
        """Rank currently verified admitted transcript units with a local encoder.

        Reuse the semantic search object to cache document embeddings across queries.
        Source admission and visibility are checked on every read.
        """
        from gluomem.search.semantic_transcript import SemanticTranscriptSearch

        def _op() -> str:
            if not isinstance(semantic, SemanticTranscriptSearch):
                raise ValueError("Supply a local SemanticTranscriptSearch instance")
            return semantic.recall(
                self.db.backend,
                query,
                tuple(source_event_row_ids),
                scope=scope,
                join_pages=join_pages,
                max_bytes=max_bytes,
            )

        return self._call(_op)

    def replace_transcript_index(
        self, name: str, *, source_event_row_ids: Sequence[int], scope: MemoryScope
    ) -> None:
        """Build a persistent SQLite index of explicitly admitted active source events.

        Pass source-event receipt IDs in transcript order. Events are indexed
        independently, without joining page breaks. Pass an empty sequence to
        delete the named projection, or rebuild it to admit new receipts.
        """
        from gluomem.search.transcript_index import replace_index

        self._call(
            lambda: replace_index(self.db.backend, name, tuple(source_event_row_ids), scope=scope)
        )

    def recall_indexed_transcript(
        self, name: str, query: str, *, scope: MemoryScope, max_bytes: int = 4096
    ) -> str:
        """Rank indexed excerpts and verify their current scoped source provenance."""
        from gluomem.search.transcript_index import recall_index

        return self._call(
            lambda: recall_index(self.db.backend, name, query, scope=scope, max_bytes=max_bytes)
        )

    def recall_evidence(
        self,
        query: str,
        *,
        subject: str | None = None,
        fields: Sequence[str] = (),
        include_history: bool = False,
        max_bytes: int = 4096,
        now_iso: str | None = None,
        scope: Any = None,
    ) -> EvidenceSelection:
        """Recall scoped, verified passages under a UTF-8 byte budget.

        Free-form active requests use the normal hybrid recall ranking and abstention.
        Subject, field, or history requests use bounded verified source search.
        A supplied ranking clock cannot revive evidence past its retention deadline.
        """
        from gluomem.context.evidence_selection import (
            EvidenceCandidate,
            evidence_terms,
            pack_evidence,
            select_evidence,
        )
        from gluomem.search.sources import find_verified_evidence
        from gluomem.timeutil import now_utc_iso, utc_key

        def _op() -> EvidenceSelection:
            eff_scope = self._scope(scope)
            if max_bytes < 0:
                raise ValueError("max_bytes must be non-negative")
            if not subject and not fields and not include_history:
                recalled = self.recall(
                    query, now_iso=now_iso, include_sources=True, scope=eff_scope
                )
                return pack_evidence(
                    [
                        EvidenceCandidate(hit.frame.id, source, event_time=hit.frame.event_time)
                        for hit in recalled.hits
                        for source in hit.sources
                    ],
                    max_bytes=max_bytes,
                )
            now_key = now_utc_iso()
            if now_iso is not None:
                now_key = max(now_key, utc_key(now_iso))
            terms = evidence_terms(" ".join((*fields, query)))
            subject_terms = evidence_terms(subject or "")
            candidates = []
            for historical in (False, True) if include_history else (False,):
                witnesses = list(
                    find_verified_evidence(
                        self.db.backend,
                        terms,
                        subject_terms=subject_terms,
                        scope=eff_scope,
                        now_key=now_key,
                        historical=historical,
                    )
                )
                frames = self.store.get_frames({fid for fid, _ in witnesses}, scope=eff_scope)
                for fid, source in witnesses:
                    frame = frames.get(fid)
                    if frame is None or frame.status != ("superseded" if historical else "active"):
                        continue
                    candidates.append(
                        EvidenceCandidate(
                            fid,
                            source,
                            event_time=frame.event_time,
                            historical=historical,
                            frame_text=frame.indexable_text,
                        )
                    )
            return select_evidence(
                query,
                candidates,
                subject=subject,
                fields=fields,
                include_history=include_history,
                max_bytes=max_bytes,
            )

        return self._call(_op)

    def list_memories(
        self,
        *,
        include_review_queue: bool = True,
        limit: int = 50,
        cursor: int = 0,
        kind: MemoryKind | None = None,
        source_ref: str | None = None,
        scope: Any = None,
    ) -> ListMemoriesResponse:
        from gluomem.storage.scope import eligible_sql, scope_sql
        from gluomem.timeutil import now_utc_iso

        def _op() -> ListMemoriesResponse:
            if not (1 <= limit <= 100):
                raise ValueError("limit must be between 1 and 100")
            if cursor < 0:
                raise ValueError("cursor must be >= 0")
            eff_scope = self._scope(scope)
            where = f"{scope_sql('m')} AND m.id > ? AND ({eligible_sql('m')}"
            where += " OR m.status = 'candidate')" if include_review_queue else ")"
            params: list[Any] = [*eff_scope.as_tuple(), cursor, now_utc_iso()]
            if kind is not None:
                where += " AND m.kind = ?"
                params.append(kind)
            if source_ref is not None:
                where += (
                    f" AND EXISTS (SELECT 1 FROM memory_provenance p WHERE {scope_sql('p')} "
                    "AND p.frame_id = m.id AND p.source_ref = ?)"
                )
                params.extend((*eff_scope.as_tuple(), source_ref))
            rows = self.db.fetchall(
                f"SELECT m.* FROM memory_frames m WHERE {where} ORDER BY m.id LIMIT ?",
                (*params, limit + 1),
            )
            frames = self._frames(
                [self.store._row_to_frame(row) for row in rows[:limit]], eff_scope
            )
            active = [frame for frame in frames if frame.status == "active"]
            kinds, refs = _group_frames(active)
            return ListMemoriesResponse(
                scope=ScopeModel.model_validate(eff_scope),
                active_frames=active,
                by_kind=kinds,
                by_source_ref=refs,
                review_queue=[frame for frame in frames if frame.status == "candidate"],
                next_cursor=frames[-1].id if len(rows) > limit else None,
            )

        return self._call(_op)

    def get_lineage(self, frame_id: int, *, scope: Any = None) -> list[MemoryFrameModel]:
        from gluomem.frames.lifecycle import version_lineage

        def _op() -> list[MemoryFrameModel]:
            eff_scope = self._scope(scope)
            return self._frames(version_lineage(self.store, frame_id, scope=eff_scope), eff_scope)

        return self._call(_op)

    def review_memory(
        self,
        frame_id: int,
        action: Literal["accept", "edit", "dismiss"],
        *,
        edited_content: str | None = None,
        scope: Any = None,
    ) -> ReviewResponse:
        from gluomem.service.schemas import ReviewRequest
        from gluomem.write.events import review_memory

        def _op() -> ReviewResponse:
            eff_scope = self._scope(scope)
            req = ReviewRequest.model_validate({"action": action, "edited_content": edited_content})
            frame = review_memory(
                self.store,
                frame_id,
                action=req.action,
                edited_content=req.edited_content,
                scope=eff_scope,
                kg=self.kg,
                cfg=self.cfg,
                extractors=self.extractors,
            )
            return ReviewResponse(action=req.action, frame=self._frames([frame], eff_scope)[0])

        return self._call(_op)

    def correct_memory(
        self,
        frame_id: int,
        new_content: str,
        *,
        scope: Any = None,
        retain_history: bool = False,
        event_time: str | None = None,
    ) -> CorrectResponse:
        from gluomem.frames.lifecycle import correct_memory
        from gluomem.service.schemas import CorrectRequest

        def _op() -> CorrectResponse:
            eff_scope = self._scope(scope)
            req = CorrectRequest(
                new_content=new_content, retain_history=retain_history, event_time=event_time
            )
            result = correct_memory(
                self.store,
                frame_id,
                req.new_content,
                retain_history=req.retain_history,
                event_time=req.event_time,
                scope=eff_scope,
                kg=self.kg,
                cfg=self.cfg,
                extractors=self.extractors,
            )
            old, new = self._frames([result.superseded_frame, result.replacement_frame], eff_scope)
            return CorrectResponse(
                superseded_frame=old,
                replacement_frame=new,
                scope_generation=result.scope_generation,
            )

        return self._call(_op)

    def forget_memory(
        self, frame_id: int, *, scope: Any = None, version_only: bool = False
    ) -> ForgetResponse:
        from gluomem.frames.lifecycle import forget_memory

        def _op() -> ForgetResponse:
            eff_scope = self._scope(scope)
            return ForgetResponse.model_validate(
                forget_memory(self.store, frame_id, scope=eff_scope, version_only=version_only)
            )

        return self._call(_op)

    def retract_source(self, source_ref: str, *, scope: Any = None) -> RetractSourceResponse:
        from gluomem.frames.lifecycle import retract_source
        from gluomem.service.schemas import RetractSourceRequest

        def _op() -> RetractSourceResponse:
            eff_scope = self._scope(scope)
            req = RetractSourceRequest.model_validate({"source_ref": source_ref})
            return RetractSourceResponse.model_validate(
                retract_source(self.store, req.source_ref, scope=eff_scope)
            )

        return self._call(_op)

    def sweep_expired(
        self,
        *,
        now_iso: str | None = None,
        dedup_key: str | None = None,
        scope: Any = None,
    ) -> SweepExpiredResponse:
        from gluomem.frames.expiry import sweep_expired_episodes
        from gluomem.service.schemas import SweepExpiredRequest

        def _op() -> SweepExpiredResponse:
            eff_scope = self._scope(scope)
            req = SweepExpiredRequest.model_validate({"now_iso": now_iso, "dedup_key": dedup_key})
            return SweepExpiredResponse.model_validate(
                sweep_expired_episodes(self.store, scope=eff_scope, now_iso=req.now_iso)
            )

        return self._call(_op)

    def enqueue_sweep_expired(
        self,
        *,
        now_iso: str | None = None,
        dedup_key: str | None = None,
        scope: Any = None,
    ) -> JobResponse:
        from gluomem.service.schemas import SweepExpiredRequest
        from gluomem.timeutil import now_utc_iso

        def _op() -> JobResponse:
            eff_scope = self._scope(scope)
            req = SweepExpiredRequest.model_validate(
                {"now_iso": now_iso, "dedup_key": dedup_key, "async_mode": True}
            )
            eff_now = req.now_iso or now_utc_iso()
            key = req.dedup_key or f"sweep_expired:{eff_now}"
            payload: dict[str, Any] = {"now_iso": req.now_iso} if req.now_iso is not None else {}
            job = self.queue.enqueue(eff_scope, "sweep_expired", key, payload)
            return JobResponse.model_validate(job)

        return self._call(_op)

    def export_memories(self, *, scope: Any = None) -> dict[str, Any]:
        from gluomem.frames.eligibility import is_recall_eligible
        from gluomem.frames.lifecycle import get_scope_generation

        def _op() -> dict[str, Any]:
            eff_scope = self._scope(scope)
            frames = self._frames(
                [
                    frame
                    for frame in self.store.all_frames(scope=eff_scope)
                    if is_recall_eligible(frame) or frame.status == "candidate"
                ],
                eff_scope,
            )
            active = [frame for frame in frames if frame.status == "active"]
            kinds, refs = _group_frames(active)
            serialized = {
                frame.id: {
                    **frame.model_dump(),
                    "lineage": [
                        {
                            "source_frame_id": entry.source_frame_id,
                            "source_frame_type": entry.source_frame_type,
                            "source_content_hash": entry.source_content_hash,
                            "operation": entry.operation,
                        }
                        for entry in self.store.lineage(frame.id, scope=eff_scope)
                    ],
                }
                for frame in frames
            }
            return {
                "scope": eff_scope.as_dict(),
                "scope_generation": get_scope_generation(self.db.backend, eff_scope),
                "active_memories": [serialized[frame.id] for frame in active],
                "by_kind": kinds,
                "by_source_ref": refs,
                "review_queue": [
                    serialized[frame.id] for frame in frames if frame.status == "candidate"
                ],
            }

        return self._call(_op)

    def get_job(self, job_id: int, *, scope: Any = None) -> JobResponse:
        def _op() -> JobResponse:
            eff_scope = self._scope(scope)
            job = self.queue.get_job(job_id)
            if job.scope != eff_scope:
                raise KeyError(job_id)
            return JobResponse.model_validate(job)

        return self._call(_op)

    def recall_dual_loop(
        self,
        query: str,
        *,
        max_bytes: int = 4096,
        query_multivec: Any = None,
        include_observations: bool = True,
        include_profile: bool = True,
        obs_fraction: float = 0.55,
        include_superseded: bool = False,
        source_limit: int | None = None,
        include_candidates: bool = False,
        exclude_event_ids: Sequence[str] | None = None,
        only_event_ids: Sequence[str] | None = None,
        scope: Any = None,
    ) -> TranscriptRecallResponse:
        from gluomem.search.transcript_store import recall_dual_loop

        def _op() -> TranscriptRecallResponse:
            eff_scope = self._scope(scope)
            started = time.perf_counter()
            res = recall_dual_loop(
                self.db.backend,
                query,
                scope=eff_scope,
                max_bytes=max_bytes,
                query_multivec=query_multivec,
                frame_search=self.search,
                include_observations=include_observations,
                include_profile=include_profile,
                obs_fraction=obs_fraction,
                include_superseded=include_superseded,
                source_limit=source_limit,
                include_candidates=include_candidates,
                exclude_event_ids=exclude_event_ids,
                only_event_ids=only_event_ids,
            )
            return TranscriptRecallResponse.model_validate(
                {**asdict(res), "latency_ms": round((time.perf_counter() - started) * 1000, 3)}
            )

        return self._call(_op)

    def compile_context(
        self,
        *,
        session_key: str | None = None,
        project_id: str | None = None,
        l0_token_budget: int = 1200,
        l1_token_budget: int = 1500,
        l1_max_lines: int = 200,
        scope: Any = None,
    ) -> CompiledContextResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.compiler import compile_session_context
        from gluomem.service.schemas import CompileContextRequest

        def _op() -> CompiledContextResponse:
            eff_scope = self._scope(scope)
            req = CompileContextRequest.model_validate(
                {
                    "session_key": session_key,
                    "project_id": project_id,
                    "l0_token_budget": l0_token_budget,
                    "l1_token_budget": l1_token_budget,
                    "l1_max_lines": l1_max_lines,
                }
            )
            compiled = compile_session_context(
                self.store,
                scope=eff_scope,
                session_key=req.session_key,
                project_id=req.project_id,
                l0_token_budget=req.l0_token_budget,
                l1_token_budget=req.l1_token_budget,
                l1_max_lines=req.l1_max_lines,
            )
            return CompiledContextResponse.model_validate(compiled)

        return self._call(_op)

    def expand_source(
        self,
        *,
        frame_id: int | None = None,
        gop_id: str | None = None,
        source_ref: str | None = None,
        token_budget: int = 2000,
        include_history: bool = False,
        scope: Any = None,
    ) -> ExpandedSourceResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.compiler import expand_memory_source
        from gluomem.service.schemas import ExpandSourceRequest

        def _op() -> ExpandedSourceResponse:
            eff_scope = self._scope(scope)
            req = ExpandSourceRequest.model_validate(
                {
                    "frame_id": frame_id,
                    "gop_id": gop_id,
                    "source_ref": source_ref,
                    "token_budget": token_budget,
                    "include_history": include_history,
                }
            )
            res = expand_memory_source(
                self.store,
                frame_id=req.frame_id,
                gop_id=req.gop_id,
                source_ref=req.source_ref,
                scope=eff_scope,
                token_budget=req.token_budget,
                include_history=req.include_history,
            )
            raw_frames: list[Frame] = []
            seen_ids: set[int] = set()
            for unit in res.units:
                for candidate in (unit["i_frame"], *unit["p_frames"], *unit["b_frames"]):
                    if candidate.id not in seen_ids:
                        seen_ids.add(candidate.id)
                        raw_frames.append(candidate)
            frame_models = {m.id: m for m in self._frames(raw_frames, eff_scope)}
            units = [
                ExpandedUnitModel(
                    i_frame=frame_models[unit["i_frame"].id],
                    p_frames=[frame_models[p.id] for p in unit["p_frames"]],
                    b_frames=[frame_models[b.id] for b in unit["b_frames"]],
                )
                for unit in res.units
            ]
            return ExpandedSourceResponse(
                scope=ScopeModel.model_validate(res.scope),
                frame_id=res.frame_id,
                gop_id=res.gop_id,
                source_ref=res.source_ref,
                units=units,
                version_lineage=list(res.version_lineage),
                provenance=[ProvenanceModel.model_validate(p) for p in res.provenance],
                source_turns=list(res.source_turns),
                redacted_count=res.redacted_count,
                rendered_text=res.rendered_text,
                estimated_tokens=res.estimated_tokens,
            )

        return self._call(_op)

    def get_working_memory(
        self, session_key: str = "default", *, scope: Any = None
    ) -> WorkingMemoryResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.working_memory import get_working_state

        def _op() -> WorkingMemoryResponse:
            eff_scope = self._scope(scope)
            state = get_working_state(self.store, session_key, scope=eff_scope)
            if state is None:
                raise KeyError(session_key)
            return WorkingMemoryResponse.model_validate(state)

        return self._call(_op)

    def upsert_working_memory(
        self,
        session_key: str = "default",
        *,
        project_id: str | None = None,
        status: WorkingStatus | None = None,
        goal: str | None = None,
        plan_markdown: str | None = None,
        constraints: Sequence[str] | None = None,
        add_constraints: Sequence[str] = (),
        todos: Sequence[dict[str, Any]] | None = None,
        blockers: Sequence[str] | None = None,
        handoff_notes: str | None = None,
        scope: Any = None,
    ) -> WorkingMemoryResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.working_memory import upsert_working_state
        from gluomem.service.schemas import UpsertWorkingMemoryRequest

        def _op() -> WorkingMemoryResponse:
            eff_scope = self._scope(scope)
            req = UpsertWorkingMemoryRequest.model_validate(
                {
                    "project_id": project_id,
                    "status": status,
                    "goal": goal,
                    "plan_markdown": plan_markdown,
                    "constraints": list(constraints) if constraints is not None else None,
                    "add_constraints": list(add_constraints),
                    "todos": [dict(t) for t in todos] if todos is not None else None,
                    "blockers": list(blockers) if blockers is not None else None,
                    "handoff_notes": handoff_notes,
                }
            )
            state = upsert_working_state(
                self.store,
                session_key,
                scope=eff_scope,
                project_id=req.project_id,
                status=req.status,
                goal=req.goal,
                plan_markdown=req.plan_markdown,
                constraints=req.constraints,
                add_constraints=req.add_constraints,
                todos=req.todos,
                blockers=req.blockers,
                handoff_notes=req.handoff_notes,
            )
            return WorkingMemoryResponse.model_validate(state)

        return self._call(_op)

    def archive_working_memory(
        self,
        session_key: str = "default",
        *,
        create_episodic_summary: bool = True,
        handoff_notes: str | None = None,
        scope: Any = None,
    ) -> ArchiveWorkingMemoryResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.working_memory import archive_working_state
        from gluomem.service.schemas import ArchiveWorkingMemoryRequest

        def _op() -> ArchiveWorkingMemoryResponse:
            eff_scope = self._scope(scope)
            req = ArchiveWorkingMemoryRequest.model_validate(
                {
                    "create_episodic_summary": create_episodic_summary,
                    "handoff_notes": handoff_notes,
                }
            )
            result = archive_working_state(
                self.store,
                session_key,
                scope=eff_scope,
                create_episodic_summary=req.create_episodic_summary,
                handoff_notes=req.handoff_notes,
            )
            summary_model = (
                self._frames([result.summary_frame], eff_scope)[0]
                if result.summary_frame is not None
                else None
            )
            return ArchiveWorkingMemoryResponse(
                state=WorkingMemoryResponse.model_validate(result.state),
                summary_frame=summary_model,
                gop_id=result.gop_id,
                summary_text=result.summary_text,
            )

        return self._call(_op)

    def pre_compact(
        self,
        session_key: str = "default",
        *,
        transcript_tail: str | None = None,
        scope: Any = None,
    ) -> WorkingMemoryResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.working_memory import record_pre_compact
        from gluomem.service.schemas import PreCompactRequest

        def _op() -> WorkingMemoryResponse:
            eff_scope = self._scope(scope)
            req = PreCompactRequest.model_validate({"transcript_tail": transcript_tail})
            state = record_pre_compact(
                self.store,
                session_key,
                transcript_tail=req.transcript_tail,
                scope=eff_scope,
            )
            return WorkingMemoryResponse.model_validate(state)

        return self._call(_op)

    def post_compact(
        self,
        session_key: str = "default",
        *,
        token_budget: int = 2400,
        scope: Any = None,
    ) -> PostCompactResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.working_memory import (
            build_post_compact_reinjection,
            estimate_tokens,
        )
        from gluomem.service.schemas import PostCompactRequest

        def _op() -> PostCompactResponse:
            eff_scope = self._scope(scope)
            req = PostCompactRequest.model_validate({"token_budget": token_budget})
            text = build_post_compact_reinjection(
                self.store,
                session_key,
                scope=eff_scope,
                token_budget=req.token_budget,
            )
            return PostCompactResponse(
                session_key=session_key,
                reinjection_text=text,
                estimated_tokens=estimate_tokens(text),
            )

        return self._call(_op)

    def record_procedure(
        self,
        *,
        name: str,
        content: str,
        trigger_condition: str = "",
        steps: Sequence[str] = (),
        pitfalls: Sequence[str] = (),
        environment: dict[str, Any] | None = None,
        verified_by_user: bool = False,
        gop_id: str | None = None,
        scope: Any = None,
    ) -> ProcedureResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.procedures import record_procedure as _record_procedure
        from gluomem.service.schemas import RecordProcedureRequest

        def _op() -> ProcedureResponse:
            eff_scope = self._scope(scope)
            req = RecordProcedureRequest.model_validate(
                {
                    "name": name,
                    "content": content,
                    "trigger_condition": trigger_condition,
                    "steps": list(steps),
                    "pitfalls": list(pitfalls),
                    "environment": dict(environment or {}),
                    "verified_by_user": verified_by_user,
                    "gop_id": gop_id,
                }
            )
            proc = _record_procedure(
                self.store,
                name=req.name,
                content=req.content,
                trigger_condition=req.trigger_condition,
                steps=req.steps,
                pitfalls=req.pitfalls,
                environment=req.environment,
                scope=eff_scope,
                verified_by_user=req.verified_by_user,
                gop_id=req.gop_id,
            )
            return ProcedureResponse.model_validate(proc)

        return self._call(_op)

    def record_procedure_execution(
        self,
        frame_id: int,
        *,
        action: str = "",
        expected: str = "",
        actual: str = "",
        passed: bool,
        environment: dict[str, Any] | None = None,
        observed_at: str | None = None,
        scope: Any = None,
    ) -> ProcedureResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.procedures import (
            record_procedure_execution as _record_procedure_execution,
        )
        from gluomem.service.schemas import RecordProcedureExecutionRequest

        def _op() -> ProcedureResponse:
            eff_scope = self._scope(scope)
            req = RecordProcedureExecutionRequest.model_validate(
                {
                    "action": action,
                    "expected": expected,
                    "actual": actual,
                    "passed": passed,
                    "environment": dict(environment or {}),
                    "observed_at": observed_at,
                }
            )
            proc = _record_procedure_execution(
                self.store,
                frame_id,
                action=req.action,
                expected=req.expected,
                actual=req.actual,
                passed=req.passed,
                environment=req.environment,
                scope=eff_scope,
                observed_at=req.observed_at,
            )
            return ProcedureResponse.model_validate(proc)

        return self._call(_op)

    def list_procedures(
        self,
        *,
        statuses: Sequence[VerificationStatus] | None = None,
        limit: int = 50,
        scope: Any = None,
    ) -> ListProceduresResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.procedures import list_procedures as _list_procedures

        def _op() -> ListProceduresResponse:
            if not (1 <= limit <= 200):
                raise ValueError("limit must be between 1 and 200")
            eff_scope = self._scope(scope)
            eff_statuses: Sequence[str] = (
                tuple(statuses) if statuses is not None else ("tested", "supported")
            )
            procs = _list_procedures(
                self.store,
                statuses=eff_statuses,
                scope=eff_scope,
                limit=limit,
            )
            return ListProceduresResponse(
                scope=ScopeModel.model_validate(eff_scope),
                procedures=[ProcedureResponse.model_validate(p) for p in procs],
            )

        return self._call(_op)

    def dream_audit(
        self,
        *,
        max_frames: int = 50,
        fold_p_frames: bool = True,
        dedup_key: str | None = None,
        scope: Any = None,
    ) -> DreamAuditResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.context.dream_audit import run_dream_audit
        from gluomem.service.schemas import DreamAuditRequest

        def _op() -> DreamAuditResponse:
            eff_scope = self._scope(scope)
            req = DreamAuditRequest.model_validate(
                {
                    "max_frames": max_frames,
                    "fold_p_frames": fold_p_frames,
                    "dedup_key": dedup_key,
                    "async_mode": False,
                }
            )
            report = run_dream_audit(
                self.store,
                kg=self.kg,
                cfg=self.cfg,
                scope=eff_scope,
                max_frames=req.max_frames,
                fold_p_frames=req.fold_p_frames,
            )
            return DreamAuditResponse.model_validate(report)

        return self._call(_op)

    def enqueue_dream_audit(
        self,
        *,
        max_frames: int = 50,
        fold_p_frames: bool = True,
        dedup_key: str | None = None,
        scope: Any = None,
    ) -> JobResponse:
        # Lazy imports preserve light `gluomem.client` import boundary (no storage/numpy on import).
        from gluomem.service.schemas import DreamAuditRequest
        from gluomem.timeutil import now_utc_iso

        def _op() -> JobResponse:
            eff_scope = self._scope(scope)
            req = DreamAuditRequest.model_validate(
                {
                    "max_frames": max_frames,
                    "fold_p_frames": fold_p_frames,
                    "dedup_key": dedup_key,
                    "async_mode": True,
                }
            )
            key = req.dedup_key or f"dream_audit:{now_utc_iso()}"
            payload: dict[str, Any] = {
                "max_frames": req.max_frames,
                "fold_p_frames": req.fold_p_frames,
            }
            job = self.queue.enqueue(eff_scope, "dream_audit", key, payload)
            return JobResponse.model_validate(job)

        return self._call(_op)
