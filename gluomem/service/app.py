"""Authenticated, request-isolated GluoMem HTTP service."""

import logging
import threading
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from gluomem.client.models import (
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
    OutboxSearchResponse,
    OutboxTurnModel,
    PostCompactResponse,
    ProcedureResponse,
    ProvenanceModel,
    RecallResponse,
    RetractSourceResponse,
    ReviewResponse,
    ScopeModel,
    SweepExpiredResponse,
    TranscriptRecallResponse,
    VerificationStatus,
    WorkingMemoryResponse,
)
from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.components import component_report
from gluomem.config.app_config import AppConfig
from gluomem.context.compiler import (
    ExpandedSourceResult,
    compile_session_context,
    estimate_tokens,
    expand_memory_source,
)
from gluomem.context.dream_audit import run_dream_audit
from gluomem.context.procedures import (
    list_procedures as list_scoped_procedures,
)
from gluomem.context.procedures import (
    record_procedure,
    record_procedure_execution,
)
from gluomem.context.working_memory import (
    archive_working_state,
    build_post_compact_reinjection,
    get_working_state,
    record_pre_compact,
    upsert_working_state,
)
from gluomem.embedding.compat import stored_fingerprint
from gluomem.embedding.reranker import Reranker, make_reranker
from gluomem.extras import require
from gluomem.frames.eligibility import is_recall_eligible
from gluomem.frames.expiry import sweep_expired_episodes
from gluomem.frames.lifecycle import (
    correct_memory,
    forget_memory,
    get_scope_generation,
    retract_source,
    version_lineage,
)
from gluomem.frames.store import Frame, FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.llm.outputs import Extractors
from gluomem.mcp.server import McpServer
from gluomem.search.hybrid import HybridSearch
from gluomem.search.sources import recall_hit_model
from gluomem.service.auth import (
    HEADER_NAMESPACE,
    HEADER_PRINCIPAL,
    HEADER_TENANT,
    resolve_service_key,
    scope_from_headers,
    verify_bearer_header,
)
from gluomem.service.inspect import mount_inspect_routes
from gluomem.service.jobs import (
    BackpressureError,
    EventConflictError,
    JobQueue,
    write_transaction,
)
from gluomem.service.readiness import worker_is_live
from gluomem.service.schemas import (
    ArchiveWorkingMemoryRequest,
    CompileContextRequest,
    CorrectRequest,
    DreamAuditRequest,
    ExpandSourceRequest,
    IngestEventRequest,
    OutboxSearchRequest,
    PostCompactRequest,
    PreCompactRequest,
    RecallRequest,
    RecordProcedureExecutionRequest,
    RecordProcedureRequest,
    RetractSourceRequest,
    ReviewRequest,
    SweepExpiredRequest,
    TranscriptRecallRequest,
    UpsertWorkingMemoryRequest,
)
from gluomem.storage.db import MindDB
from gluomem.storage.postgres_backend import PostgresConnectionPool
from gluomem.storage.scope import DEFAULT_SCOPE, MemoryKind, MemoryScope, eligible_sql, scope_sql
from gluomem.timeutil import now_utc_iso
from gluomem.write.events import ingest_source_event, review_memory
from gluomem.write.outbox import search_episodic_outbox, stage_event_outbox

_LOG = logging.getLogger(__name__)


@dataclass
class _Runtime:
    db: MindDB
    store: FrameStore
    kg: KnowledgeGraph
    search: HybridSearch
    queue: JobQueue

    def _frames(self, frames: Sequence[Frame], scope: MemoryScope) -> list[MemoryFrameModel]:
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

    def _expanded_source(
        self, res: ExpandedSourceResult, scope: MemoryScope
    ) -> ExpandedSourceResponse:
        raw_frames: list[Frame] = []
        seen_ids: set[int] = set()
        for unit in res.units:
            for candidate in (unit["i_frame"], *unit["p_frames"], *unit["b_frames"]):
                if candidate.id not in seen_ids:
                    seen_ids.add(candidate.id)
                    raw_frames.append(candidate)
        frame_models = {m.id: m for m in self._frames(raw_frames, scope)}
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


def _groups(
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
    search: HybridSearch | None = None,
    embedder: Any = None,
) -> Reranker | None:
    if reranker is not _UNSET:
        return reranker
    if search is not None:
        return search._reranker
    if not cfg.search.rerank.enabled:
        return None
    if cfg.search.abstain.score != "rerank" and _is_fake_embedder(embedder):
        return None
    return make_reranker(cfg)


def create_app(
    db: MindDB,
    store: FrameStore,
    *,
    cfg: AppConfig | None = None,
    service_key: str | None = None,
    search: HybridSearch | None = None,
    kg: KnowledgeGraph | None = None,
    queue: JobQueue | None = None,
    extractors: Extractors | None = None,
    reranker: Reranker | None = _UNSET,
    max_pending_per_scope: int = 50,
    pg_pool: PostgresConnectionPool | None = None,
) -> FastAPI:
    """Use one shared secret; deploy behind a trusted gateway asserting tenant/principal headers."""
    require("service", "GluoMem HTTP service")
    del kg
    cfg = cfg if cfg is not None else AppConfig()
    key = resolve_service_key(service_key)
    if db.dialect == "sqlite" and str(db.path) == ":memory:":
        raise ValueError("HTTP service requires file-backed SQLite or PostgreSQL")
    eff_reranker = _resolve_reranker(cfg, reranker=reranker, search=search, embedder=store.embedder)
    backend: Any = db.backend
    live: dict[int, MindDB] = {}
    lock = threading.Lock()
    pool_ref: list[PostgresConnectionPool | None] = [pg_pool]
    owns_pool = pg_pool is None
    sqlite_pool: list[_Runtime] = []
    max_sqlite_pool = cfg.storage.pool_max_size
    sqlite_generation = 0

    def _ensure_pg_pool() -> PostgresConnectionPool:
        with lock:
            if pool_ref[0] is None:
                pool_ref[0] = PostgresConnectionPool(
                    backend.dsn,
                    dim=db.dim,
                    postgres_schema=backend.postgres_schema,
                    min_size=cfg.storage.pool_min_size,
                    max_size=cfg.storage.pool_max_size,
                )
            return pool_ref[0]

    def _build_runtime(handle: MindDB) -> _Runtime:
        local_store = FrameStore(
            handle,
            embedder=store.embedder,
            chunking=store.chunking,
            scope=store.scope,
            lifecycle=cfg.lifecycle,
        )
        local_kg = KnowledgeGraph(handle, scope=store.scope)
        local_search = HybridSearch(
            handle,
            local_store,
            cfg,
            kg=local_kg,
            reranker=eff_reranker,
            clock=search._clock if search is not None else None,
        )
        local_queue = JobQueue(
            handle.backend,
            max_pending_per_scope=(
                queue._max_pending_per_scope if queue is not None else max_pending_per_scope
            ),
            default_max_attempts=queue._default_max_attempts if queue is not None else 3,
        )
        return _Runtime(handle, local_store, local_kg, local_search, local_queue)

    def _check_restore_ready(handle: MindDB) -> None:
        if handle.meta_get("operations.restore_state") not in (None, "reconciled"):
            raise HTTPException(status_code=503, detail="Restore reconciliation required")

    def _rollback_if_dirty(handle: MindDB) -> None:
        if handle.in_transaction or bool(getattr(handle.conn, "in_transaction", False)):
            handle.rollback()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal sqlite_generation
        if db.dialect == "postgres":
            _app.state.pg_pool = _ensure_pg_pool()
        try:
            yield
        finally:
            with lock:
                sqlite_generation += 1
                sqlite_pool.clear()
                handles = list(live.values())
                live.clear()
                active_pool = pool_ref[0] if owns_pool else None
                if owns_pool:
                    pool_ref[0] = None
            close_error: Exception | None = None
            try:
                for handle in handles:
                    try:
                        handle.close()
                    except Exception as exc:
                        if close_error is None:
                            close_error = exc
            finally:
                if active_pool is not None:
                    active_pool.close()
            if close_error is not None:
                raise close_error

    def _postgres_runtime() -> Iterator[_Runtime]:
        with _ensure_pg_pool().connection() as pooled_conn:
            handle = MindDB(
                dim=db.dim,
                backend_type="postgres",
                dsn=backend.dsn,
                postgres_schema=backend.postgres_schema,
                conn=pooled_conn,
                verify_schema=False,
                owns_connection=False,
            )
            with lock:
                live[id(handle)] = handle
            try:
                _check_restore_ready(handle)
                yield _build_runtime(handle)
            finally:
                _rollback_if_dirty(handle)
                with lock:
                    if live.pop(id(handle), None) is not None:
                        handle.close()

    def _sqlite_runtime() -> Iterator[_Runtime]:
        with lock:
            gen = sqlite_generation
            rt = sqlite_pool.pop() if sqlite_pool else None
        if rt is None:
            handle = MindDB(db.path, dim=db.dim)
            with lock:
                live[id(handle)] = handle
            try:
                rt = _build_runtime(handle)
            except Exception:
                with lock:
                    live.pop(id(handle), None)
                handle.close()
                raise
        broken = False
        try:
            _check_restore_ready(rt.db)
            yield rt
        finally:
            try:
                _rollback_if_dirty(rt.db)
            except Exception:
                broken = True
            should_close = False
            with lock:
                if not broken and gen == sqlite_generation and len(sqlite_pool) < max_sqlite_pool:
                    sqlite_pool.append(rt)
                else:
                    should_close = live.pop(id(rt.db), None) is not None
            if should_close:
                rt.db.close()

    def runtime() -> Iterator[_Runtime]:
        if db.dialect == "postgres":
            yield from _postgres_runtime()
        else:
            yield from _sqlite_runtime()

    @contextmanager
    def _probe_runtime() -> Iterator[_Runtime]:
        if db.dialect == "postgres":
            yield from _postgres_runtime()
            return
        handle = MindDB(db.path, dim=db.dim)
        with lock:
            live[id(handle)] = handle
        try:
            _check_restore_ready(handle)
            yield _build_runtime(handle)
        finally:
            _rollback_if_dirty(handle)
            with lock:
                if live.pop(id(handle), None) is not None:
                    handle.close()

    app = FastAPI(title="GluoMem Service", version=version("gluomem"), lifespan=lifespan)

    @app.middleware("http")
    async def log_requests(request: Request, call_next: Any) -> Response:
        started = time.perf_counter()
        tenant = (request.headers.get(HEADER_TENANT) or "").strip()
        principal = (request.headers.get(HEADER_PRINCIPAL) or "").strip()
        namespace = (request.headers.get(HEADER_NAMESPACE) or "").strip() or DEFAULT_SCOPE.namespace
        req_scope: MemoryScope | None = None
        if tenant and principal:
            try:
                req_scope = MemoryScope(
                    tenant_id=tenant,
                    principal_id=principal,
                    namespace=namespace,
                )
            except ValueError:
                req_scope = None
        response: Response = await call_next(request)
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        extra: dict[str, Any] = {
            "event": "http_request",
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "status_code": response.status_code,
            "latency_ms": latency_ms,
            "scope": req_scope.as_dict() if req_scope is not None else None,
        }
        if req_scope is not None:
            extra["tenant_id"] = req_scope.tenant_id
            extra["principal_id"] = req_scope.principal_id
            extra["namespace"] = req_scope.namespace
        _LOG.info(
            "%s %s -> %s", request.method, request.url.path, response.status_code, extra=extra
        )
        return response

    @app.exception_handler(KeyError)
    async def missing(_request: Request, _error: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Memory resource not found"})

    @app.exception_handler(ValueError)
    @app.exception_handler(ValidationError)
    async def invalid(_request: Request, error: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(EventConflictError)
    async def conflict(_request: Request, error: EventConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(BackpressureError)
    async def backpressure(_request: Request, error: BackpressureError) -> JSONResponse:
        return JSONResponse(status_code=429, content={"detail": str(error)})

    def require_scope(
        authorization: Annotated[str | None, Header(max_length=4096)] = None,
        tenant: Annotated[str | None, Header(alias=HEADER_TENANT, max_length=128)] = None,
        principal: Annotated[str | None, Header(alias=HEADER_PRINCIPAL, max_length=128)] = None,
        namespace: Annotated[str | None, Header(alias=HEADER_NAMESPACE, max_length=128)] = None,
    ) -> MemoryScope:
        verify_bearer_header(authorization, key)
        return scope_from_headers(tenant, principal, namespace)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        try:
            with _probe_runtime() as rt:
                ready = rt.db.scalar("SELECT 1") == 1
        except Exception:
            ready = False
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ok" if ready else "unavailable"},
        )

    @app.get("/readyz/worker")
    def worker_readyz() -> JSONResponse:
        checks = {"database": False, "worker": False}
        try:
            with _probe_runtime() as rt:
                checks["database"] = rt.db.scalar("SELECT 1") == 1
                checks["worker"] = worker_is_live(rt.db.backend)
        except Exception:
            checks["database"] = False  # Do not leak connection strings or driver errors.
        ready = all(checks.values())
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ok" if ready else "unavailable", "checks": checks},
        )

    @app.get("/readyz/ingestion")
    def ingestion_readyz() -> JSONResponse:
        checks = dict.fromkeys(("database", "worker", "components_config", "backlog"), False)
        try:
            with _probe_runtime() as rt:
                checks["database"] = rt.db.scalar("SELECT 1") == 1
                checks["worker"] = worker_is_live(rt.db.backend)
                checks["components_config"] = component_report(cfg)["ready"]
                stats = rt.queue.queue_stats()
                checks["backlog"] = (
                    stats["oldest_pending_age_seconds"] < 300 and stats["dead_letter"] == 0
                )
        except Exception:
            checks["database"] = False
        ready = all(checks.values())
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ok" if ready else "unavailable", "checks": checks},
        )

    @app.get("/v1/status")
    def status(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> dict[str, Any]:
        fp = stored_fingerprint(rt.db)
        return {
            "dialect": rt.db.dialect,
            "embedder_fingerprint": fp.to_json() if fp else None,
            "queue": rt.queue.queue_stats(scope),
        }

    @app.post(
        "/v1/events",
        response_model=IngestEventResponse | JobResponse,
        responses={202: {"model": JobResponse}},
    )
    def post_event(
        req: IngestEventRequest,
        response: Response,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> IngestEventResponse | JobResponse:
        effective_async = (
            req.async_mode if req.async_mode is not None else (req.source_type != "explicit_memory")
        )
        if effective_async:
            with write_transaction(rt.db.backend):
                job = rt.queue.enqueue(
                    scope,
                    "ingest_event",
                    f"{req.event_id}:{req.revision}",
                    req.model_dump(exclude={"async_mode"}),
                )
                stage_event_outbox(rt.db.backend, req.to_source_event(scope), scope=scope)
            response.status_code = 202
            return JobResponse.model_validate(job)
        result = ingest_source_event(
            req.to_source_event(scope),
            store=rt.store,
            kg=rt.kg,
            cfg=cfg,
            extractors=extractors,
        )
        return IngestEventResponse(
            source_event_row_id=result.event_row_id,
            event_id=result.event_id,
            revision=result.revision,
            deduped_event=result.deduplicated,
            frames=rt._frames(result.frames, scope),
            suppressed_hashes=result.suppressed_hashes,
        )

    @app.post("/v1/memories:recall", response_model=RecallResponse)
    def recall(
        req: RecallRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> RecallResponse:
        if req.profile not in cfg.scoring.profiles:
            raise ValueError("Unknown scoring profile")
        started = time.perf_counter()
        result = rt.search.search(
            req.query,
            limit=req.k,
            profile=req.profile,
            since=req.since,
            until=req.until,
            scope=scope,
            now_iso=req.now_iso,
            kinds=req.kinds,
            token_budget=req.token_budget,
            include_sources=True,
        )
        frames = rt._frames([hit.frame for hit in result.hits], scope)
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

    @app.post("/v1/outbox:search", response_model=OutboxSearchResponse)
    def search_outbox(
        req: OutboxSearchRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> OutboxSearchResponse:
        started = time.perf_counter()
        raw_hits = search_episodic_outbox(
            rt.db.backend,
            req.query,
            scope=scope,
            limit=req.limit,
            unconsolidated_only=req.unconsolidated_only,
            source_ref=req.source_ref,
        )
        return OutboxSearchResponse(
            hits=[OutboxTurnModel.model_validate(hit) for hit in raw_hits],
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )

    @app.post("/v1/transcript:recall", response_model=TranscriptRecallResponse)
    def recall_transcript_endpoint(
        req: TranscriptRecallRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> TranscriptRecallResponse:
        from gluomem.search.transcript_store import recall_dual_loop

        started = time.perf_counter()
        result = recall_dual_loop(
            rt.db.backend,
            req.query,
            scope=scope,
            max_bytes=req.max_bytes,
            frame_search=rt.search,
            source_limit=req.source_limit,
            include_observations=req.include_observations,
            include_profile=req.include_profile,
            obs_fraction=req.obs_fraction,
            include_superseded=req.include_superseded,
            include_candidates=req.include_candidates,
            exclude_event_ids=req.exclude_event_ids,
            only_event_ids=req.only_event_ids,
        )
        return TranscriptRecallResponse.model_validate(
            {**asdict(result), "latency_ms": round((time.perf_counter() - started) * 1000, 3)}
        )

    @app.get("/v1/memories", response_model=ListMemoriesResponse)
    def memories(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
        include_review_queue: bool = True,
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
        cursor: Annotated[int, Query(ge=0)] = 0,
        kind: MemoryKind | None = None,
        source_ref: Annotated[str | None, Query(max_length=1024)] = None,
    ) -> ListMemoriesResponse:
        where = f"{scope_sql('m')} AND m.id > ? AND ({eligible_sql('m')}"
        where += " OR m.status = 'candidate')" if include_review_queue else ")"
        params: list[Any] = [*scope.as_tuple(), cursor, now_utc_iso()]
        if kind is not None:
            where += " AND m.kind = ?"
            params.append(kind)
        if source_ref is not None:
            where += (
                f" AND EXISTS (SELECT 1 FROM memory_provenance p WHERE {scope_sql('p')} "
                "AND p.frame_id = m.id AND p.source_ref = ?)"
            )
            params.extend((*scope.as_tuple(), source_ref))
        rows = rt.db.fetchall(
            f"SELECT m.* FROM memory_frames m WHERE {where} ORDER BY m.id LIMIT ?",
            (*params, limit + 1),
        )
        frames = rt._frames([rt.store._row_to_frame(row) for row in rows[:limit]], scope)
        active = [frame for frame in frames if frame.status == "active"]
        kinds, refs = _groups(active)
        return ListMemoriesResponse(
            scope=ScopeModel.model_validate(scope),
            active_frames=active,
            by_kind=kinds,
            by_source_ref=refs,
            review_queue=[frame for frame in frames if frame.status == "candidate"],
            next_cursor=frames[-1].id if len(rows) > limit else None,
        )

    @app.get("/v1/memories/{frame_id}/lineage", response_model=list[MemoryFrameModel])
    def lineage(
        frame_id: int,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> list[MemoryFrameModel]:
        return rt._frames(version_lineage(rt.store, frame_id, scope=scope), scope)

    @app.post("/v1/memories/{frame_id}:review", response_model=ReviewResponse)
    def review(
        frame_id: int,
        req: ReviewRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> ReviewResponse:
        frame = review_memory(
            rt.store,
            frame_id,
            action=req.action,
            edited_content=req.edited_content,
            scope=scope,
            kg=rt.kg,
            cfg=cfg,
            extractors=extractors,
        )
        return ReviewResponse(action=req.action, frame=rt._frames([frame], scope)[0])

    @app.post("/v1/memories/{frame_id}:correct", response_model=CorrectResponse)
    def correct(
        frame_id: int,
        req: CorrectRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> CorrectResponse:
        result = correct_memory(
            rt.store,
            frame_id,
            req.new_content,
            retain_history=req.retain_history,
            event_time=req.event_time,
            scope=scope,
            kg=rt.kg,
            cfg=cfg,
            extractors=extractors,
        )
        old, new = rt._frames([result.superseded_frame, result.replacement_frame], scope)
        return CorrectResponse(
            superseded_frame=old, replacement_frame=new, scope_generation=result.scope_generation
        )

    @app.delete("/v1/memories/{frame_id}", response_model=ForgetResponse)
    def forget(
        frame_id: int,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> ForgetResponse:
        return ForgetResponse.model_validate(forget_memory(rt.store, frame_id, scope=scope))

    @app.delete("/v1/memories/{frame_id}/version", response_model=ForgetResponse)
    def forget_version(
        frame_id: int,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> ForgetResponse:
        return ForgetResponse.model_validate(
            forget_memory(rt.store, frame_id, scope=scope, version_only=True)
        )

    @app.post("/v1/sources:retract", response_model=RetractSourceResponse)
    def retract(
        req: RetractSourceRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> RetractSourceResponse:
        return RetractSourceResponse.model_validate(
            retract_source(rt.store, req.source_ref, scope=scope)
        )

    @app.post(
        "/v1/memories:sweep-expired",
        response_model=SweepExpiredResponse | JobResponse,
        responses={202: {"model": JobResponse}},
    )
    def sweep_expired(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
        response: Response,
        req: SweepExpiredRequest | None = None,
    ) -> SweepExpiredResponse | JobResponse:
        req = req or SweepExpiredRequest()
        if req.async_mode:
            eff_now = req.now_iso or now_utc_iso()
            dedup_key = req.dedup_key or f"sweep_expired:{eff_now}"
            payload: dict[str, Any] = {"now_iso": req.now_iso} if req.now_iso is not None else {}
            job = rt.queue.enqueue(
                scope,
                "sweep_expired",
                dedup_key,
                payload,
            )
            response.status_code = 202
            return JobResponse.model_validate(job)
        return SweepExpiredResponse.model_validate(
            sweep_expired_episodes(rt.store, scope=scope, now_iso=req.now_iso)
        )

    @app.post("/v1/memories:export")
    def export(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> dict[str, Any]:
        frames = rt._frames(
            [
                frame
                for frame in rt.store.all_frames(scope=scope)
                if is_recall_eligible(frame) or frame.status == "candidate"
            ],
            scope,
        )
        active = [frame for frame in frames if frame.status == "active"]
        kinds, refs = _groups(active)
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
                    for entry in rt.store.lineage(frame.id, scope=scope)
                ],
            }
            for frame in frames
        }
        return {
            "scope": scope.as_dict(),
            "scope_generation": get_scope_generation(rt.db.backend, scope),
            "active_memories": [serialized[frame.id] for frame in active],
            "by_kind": kinds,
            "by_source_ref": refs,
            "review_queue": [
                serialized[frame.id] for frame in frames if frame.status == "candidate"
            ],
        }

    @app.post("/v1/context:compile", response_model=CompiledContextResponse)
    def compile_context_endpoint(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
        req: CompileContextRequest | None = None,
    ) -> CompiledContextResponse:
        req = req or CompileContextRequest()
        compiled = compile_session_context(
            rt.store,
            scope=scope,
            session_key=req.session_key,
            project_id=req.project_id,
            l0_token_budget=req.l0_token_budget,
            l1_token_budget=req.l1_token_budget,
            l1_max_lines=req.l1_max_lines,
        )
        return CompiledContextResponse.model_validate(compiled)

    @app.post("/v1/memories:expand", response_model=ExpandedSourceResponse)
    def expand_source_endpoint(
        req: ExpandSourceRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> ExpandedSourceResponse:
        expanded = expand_memory_source(
            rt.store,
            frame_id=req.frame_id,
            gop_id=req.gop_id,
            source_ref=req.source_ref,
            scope=scope,
            token_budget=req.token_budget,
            include_history=req.include_history,
        )
        return rt._expanded_source(expanded, scope)

    @app.get("/v1/working-memory/{session_key}", response_model=WorkingMemoryResponse)
    def get_working_memory_endpoint(
        session_key: str,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> WorkingMemoryResponse:
        state = get_working_state(rt.store, session_key, scope=scope)
        if state is None:
            raise KeyError(session_key)
        return WorkingMemoryResponse.model_validate(state)

    @app.put("/v1/working-memory/{session_key}", response_model=WorkingMemoryResponse)
    def upsert_working_memory_endpoint(
        session_key: str,
        req: UpsertWorkingMemoryRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> WorkingMemoryResponse:
        state = upsert_working_state(
            rt.store,
            session_key,
            scope=scope,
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

    @app.post(
        "/v1/working-memory/{session_key}:archive",
        response_model=ArchiveWorkingMemoryResponse,
    )
    def archive_working_memory_endpoint(
        session_key: str,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
        req: ArchiveWorkingMemoryRequest | None = None,
    ) -> ArchiveWorkingMemoryResponse:
        req = req or ArchiveWorkingMemoryRequest()
        result = archive_working_state(
            rt.store,
            session_key,
            scope=scope,
            create_episodic_summary=req.create_episodic_summary,
            handoff_notes=req.handoff_notes,
        )
        summary_model = (
            rt._frames([result.summary_frame], scope)[0]
            if result.summary_frame is not None
            else None
        )
        return ArchiveWorkingMemoryResponse(
            state=WorkingMemoryResponse.model_validate(result.state),
            summary_frame=summary_model,
            gop_id=result.gop_id,
            summary_text=result.summary_text,
        )

    @app.post(
        "/v1/working-memory/{session_key}:pre-compact",
        response_model=WorkingMemoryResponse,
    )
    def pre_compact_endpoint(
        session_key: str,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
        req: PreCompactRequest | None = None,
    ) -> WorkingMemoryResponse:
        req = req or PreCompactRequest()
        state = record_pre_compact(
            rt.store,
            session_key,
            transcript_tail=req.transcript_tail,
            scope=scope,
        )
        return WorkingMemoryResponse.model_validate(state)

    @app.post(
        "/v1/working-memory/{session_key}:post-compact",
        response_model=PostCompactResponse,
    )
    def post_compact_endpoint(
        session_key: str,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
        req: PostCompactRequest | None = None,
    ) -> PostCompactResponse:
        req = req or PostCompactRequest()
        text = build_post_compact_reinjection(
            rt.store,
            session_key,
            scope=scope,
            token_budget=req.token_budget,
        )
        return PostCompactResponse(
            session_key=session_key,
            reinjection_text=text,
            estimated_tokens=estimate_tokens(text),
        )

    @app.post("/v1/procedures", response_model=ProcedureResponse)
    def record_procedure_endpoint(
        req: RecordProcedureRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> ProcedureResponse:
        proc = record_procedure(
            rt.store,
            name=req.name,
            content=req.content,
            trigger_condition=req.trigger_condition,
            steps=req.steps,
            pitfalls=req.pitfalls,
            environment=req.environment,
            scope=scope,
            verified_by_user=req.verified_by_user,
            gop_id=req.gop_id,
        )
        return ProcedureResponse.model_validate(proc)

    @app.post("/v1/procedures/{frame_id}:executions", response_model=ProcedureResponse)
    def record_procedure_execution_endpoint(
        frame_id: int,
        req: RecordProcedureExecutionRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> ProcedureResponse:
        proc = record_procedure_execution(
            rt.store,
            frame_id,
            action=req.action,
            expected=req.expected,
            actual=req.actual,
            passed=req.passed,
            environment=req.environment,
            scope=scope,
            observed_at=req.observed_at,
        )
        return ProcedureResponse.model_validate(proc)

    @app.get("/v1/procedures", response_model=ListProceduresResponse)
    def list_procedures_endpoint(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
        statuses: Annotated[list[VerificationStatus] | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> ListProceduresResponse:
        eff_statuses: Sequence[str] = (
            tuple(statuses) if statuses is not None else ("tested", "supported")
        )
        procs = list_scoped_procedures(
            rt.store,
            statuses=eff_statuses,
            scope=scope,
            limit=limit,
        )
        return ListProceduresResponse(
            scope=ScopeModel.model_validate(scope),
            procedures=[ProcedureResponse.model_validate(p) for p in procs],
        )

    @app.post(
        "/v1/maintenance/dream-audit",
        response_model=DreamAuditResponse | JobResponse,
        responses={202: {"model": JobResponse}},
    )
    def dream_audit_endpoint(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
        response: Response,
        req: DreamAuditRequest | None = None,
    ) -> DreamAuditResponse | JobResponse:
        req = req or DreamAuditRequest()
        if req.async_mode:
            dedup_key = req.dedup_key or f"dream_audit:{now_utc_iso()}"
            payload: dict[str, Any] = {
                "max_frames": req.max_frames,
                "fold_p_frames": req.fold_p_frames,
            }
            job = rt.queue.enqueue(scope, "dream_audit", dedup_key, payload)
            response.status_code = 202
            return JobResponse.model_validate(job)
        report = run_dream_audit(
            rt.store,
            kg=rt.kg,
            cfg=cfg,
            scope=scope,
            max_frames=req.max_frames,
            fold_p_frames=req.fold_p_frames,
        )
        return DreamAuditResponse.model_validate(report)

    @app.get("/v1/jobs/{job_id}", response_model=JobResponse)
    def job_status(
        job_id: int,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> JobResponse:
        job = rt.queue.get_job(job_id)
        if job.scope != scope:
            raise KeyError(job_id)
        return JobResponse.model_validate(job)

    @app.post("/mcp")
    def mcp_endpoint(
        payload: dict[str, Any],
        response: Response,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[_Runtime, Depends(runtime)],
    ) -> dict[str, Any]:
        embedded = EmbeddedMemoryClient(
            rt.db,
            rt.store,
            cfg=cfg,
            default_scope=scope,
            search=rt.search,
            kg=rt.kg,
            queue=rt.queue,
            extractors=extractors,
            reranker=eff_reranker,
        )
        server = McpServer(embedded, default_scope=scope)
        reply = server.handle_message(payload, scope_override=scope)
        if reply is None:
            response.status_code = 202
            return {"status": "accepted"}
        return reply

    mount_inspect_routes(app, require_scope=require_scope, runtime=runtime, cfg=cfg)

    return app
