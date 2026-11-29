"""Process durable jobs with transactional generation fencing and lease-attempt ownership."""

from __future__ import annotations

import logging
import math
import os
import re
import signal
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from gluomem.config.app_config import AppConfig
from gluomem.context.dream_audit import run_dream_audit
from gluomem.frames.eligibility import is_recall_eligible
from gluomem.frames.expiry import sweep_expired_episodes
from gluomem.frames.generation import current_scope_generation
from gluomem.frames.store import FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.llm.fake import NullExtractors
from gluomem.llm.outputs import CognifyResult, Extractors, KGEntity, KGRelation
from gluomem.service.jobs import (
    _JOB_COLS,
    JobQueue,
    LeaseLostError,
    MemoryJob,
    StaleScopeGenerationError,
    _add_seconds,
    _resolve_now,
    _row_to_job,
    write_transaction,
)
from gluomem.service.readiness import record_worker_poll
from gluomem.service.schemas import IngestEventRequest
from gluomem.storage.db import MindDB
from gluomem.storage.postgres_backend import PostgresBackend, PostgresConnectionPool
from gluomem.storage.scope import scope_sql
from gluomem.timeutil import now_utc_iso, parse_utc
from gluomem.write.cognify import link_and_retire_resolved, resolve_cognify_result
from gluomem.write.events import (
    PreparedSourceEvent,
    SourceEvent,
    _active_extractors,
    _bind_claim_specs,
    commit_source_event,
    ingest_source_event,
    prepare_source_event,
)
from gluomem.write.source_binding import validate_quote_alignment

if TYPE_CHECKING:
    from gluomem.storage.backend import DatabaseBackend

_LOG = logging.getLogger(__name__)

JobHandler = Callable[[MemoryJob], None]

_PAYLOAD_JOB_TYPES = frozenset({"ingest_event", "cognify_frame", "compact_gop"})
_BURST_MID_RE = re.compile(r"^\[?b(?P<idx>\d+):(?P<orig>[^\]]*)\]?$")


class MemoryWorker:
    """Processes leased jobs from ``JobQueue`` with ``scope_generation`` fencing."""

    def __init__(
        self,
        db: MindDB,
        store: FrameStore,
        *,
        cfg: AppConfig | None = None,
        kg: KnowledgeGraph | None = None,
        queue: JobQueue | None = None,
        extractors: Extractors | None = None,
        worker_id: str | None = None,
        lease_seconds: float = 60.0,
        retry_backoff_seconds: float = 5.0,
        should_pause: Callable[[], bool] | None = None,
        pool: PostgresConnectionPool | None = None,
        coalesce_session_bursts: bool = False,
    ) -> None:
        self._db = db
        self._store = store
        self._cfg = cfg if cfg is not None else AppConfig()
        self._kg = kg if kg is not None else KnowledgeGraph(db, scope=store.scope)
        self._queue = queue if queue is not None else JobQueue(db.backend)
        self._extractors = extractors
        self._worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}"
        self._lease_seconds = float(lease_seconds)
        if not math.isfinite(self._lease_seconds) or self._lease_seconds <= 0:
            raise ValueError("lease_seconds must be finite and positive")
        self._retry_backoff_seconds = float(retry_backoff_seconds)
        self._should_pause = should_pause
        self._pool = pool
        self._coalesce_session_bursts = bool(coalesce_session_bursts)
        self._handlers: dict[str, JobHandler] = {
            "ingest_event": self._handle_ingest_event,
            "cognify_frame": self._handle_cognify_frame,
            "compact_gop": self._handle_compact_gop,
            "sweep_expired": self._handle_sweep_expired,
            "dream_audit": self._handle_dream_audit,
        }
        self.stop_event = threading.Event()

    @property
    def queue(self) -> JobQueue:
        return self._queue

    @property
    def worker_id(self) -> str:
        return self._worker_id

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        """Register or override a handler for ``job_type``."""
        self._handlers[job_type] = handler

    def _before_write(self, job: MemoryJob) -> None:
        """Run immediately before opening the fenced write transaction."""

    def _assert_not_fenced(self, job: MemoryJob) -> None:
        backend = self._db.backend
        if backend.dialect == "postgres":
            backend.execute(
                "INSERT INTO scope_generations (tenant_id, principal_id, namespace, "
                "generation, updated_at) VALUES (?, ?, ?, 0, ?) "
                "ON CONFLICT (tenant_id, principal_id, namespace) DO NOTHING",
                (*job.scope.as_tuple(), now_utc_iso()),
            )
            backend.fetchone(
                f"SELECT generation FROM scope_generations WHERE {scope_sql()} FOR UPDATE",
                job.scope.as_tuple(),
            )
        current = current_scope_generation(backend, job.scope)
        if current != job.scope_generation:
            raise StaleScopeGenerationError(job.id, job.scope_generation, current)

    def _renew(self, job: MemoryJob, *, now_iso: str | None = None) -> None:
        self._queue.renew_lease(
            job.id,
            self._worker_id,
            attempt_count=job.attempt_count,
            lease_seconds=self._lease_seconds,
            now_iso=now_iso,
        )

    def _heartbeat_tick(self, hb_backend: DatabaseBackend, job: MemoryJob) -> None:
        queue = JobQueue(hb_backend)
        renewed: Any = queue.renew_lease(
            job.id,
            self._worker_id,
            attempt_count=job.attempt_count,
            lease_seconds=self._lease_seconds,
        )
        if renewed is False:
            raise LeaseLostError(f"job {job.id} lease attempt {job.attempt_count} lost")
        record_worker_poll(hb_backend)

    @contextmanager
    def _lease_heartbeat(
        self,
        job: MemoryJob,
        *,
        extra_jobs: Sequence[MemoryJob] = (),
        now_iso: str | None = None,
    ) -> Iterator[None]:
        """Renew through a pooled or dedicated connection while external computation is blocked."""
        if now_iso is not None or (self._pool is None and str(self._db.path) == ":memory:"):
            yield
            return
        all_jobs = (job, *extra_jobs)
        stopped = threading.Event()
        failures: list[Exception] = []
        interval = min(10.0, self._lease_seconds / 3)
        safety_margin = max(interval, self._lease_seconds - interval)

        def renew() -> None:
            handle: MindDB | None = None
            last_success = time.monotonic()
            consecutive_failures = 0
            try:
                while not stopped.wait(interval):
                    try:
                        if self._pool is not None:
                            with self._pool.connection() as conn:
                                hb_backend = PostgresBackend(
                                    self._pool.dsn,
                                    dim=self._pool.dim,
                                    postgres_schema=self._pool.postgres_schema,
                                    conn=conn,
                                    verify_schema=False,
                                    owns_connection=False,
                                )
                                for target_job in all_jobs:
                                    self._heartbeat_tick(hb_backend, target_job)
                        else:
                            if handle is None:
                                backend = self._db.backend
                                handle = (
                                    MindDB(
                                        dim=self._db.dim,
                                        backend_type="postgres",
                                        dsn=backend.dsn,
                                        postgres_schema=backend.postgres_schema,
                                        verify_schema=False,
                                    )
                                    if isinstance(backend, PostgresBackend)
                                    else MindDB(self._db.path, dim=self._db.dim)
                                )
                            for target_job in all_jobs:
                                self._heartbeat_tick(handle.backend, target_job)
                        consecutive_failures = 0
                        last_success = time.monotonic()
                    except LeaseLostError as exc:
                        failures.append(exc)
                        stopped.set()
                        break
                    except Exception as exc:
                        consecutive_failures += 1
                        if handle is not None:
                            try:
                                handle.close()
                            except Exception:
                                pass
                            handle = None
                        elapsed = time.monotonic() - last_success
                        if elapsed >= safety_margin:
                            failures.append(exc)
                            stopped.set()
                            break
                        _LOG.warning(
                            "Transient lease heartbeat error for job %s (attempt %s, failure %d); "
                            "retrying",
                            job.id,
                            job.attempt_count,
                            consecutive_failures,
                            exc_info=True,
                        )
            finally:
                if handle is not None:
                    try:
                        handle.close()
                    except Exception:
                        pass

        thread = threading.Thread(target=renew, name=f"gluomem-lease-{job.id}", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join()
        if failures:
            raise failures[0]

    def _prepare_ingest_event(
        self, job: MemoryJob, *, now_iso: str | None = None
    ) -> PreparedSourceEvent:
        event = IngestEventRequest.model_validate({**job.payload}).to_source_event(job.scope)
        return prepare_source_event(
            event,
            store=self._store,
            kg=self._kg,
            cfg=self._cfg,
            extractors=self._extractors,
            on_progress=lambda: self._renew(job, now_iso=now_iso),
        )

    def _handle_ingest_event(self, job: MemoryJob) -> None:
        event = IngestEventRequest.model_validate({**job.payload}).to_source_event(job.scope)
        ingest_source_event(
            event,
            store=self._store,
            kg=self._kg,
            cfg=self._cfg,
            extractors=self._extractors,
        )

    def _prepare_cognify_frame(
        self, job: MemoryJob, *, now_iso: str | None = None
    ) -> tuple[int, CognifyResult] | None:
        payload = job.payload
        frame_id = int(payload["frame_id"])
        entities: list[dict[str, Any]] = list(payload.get("entities") or [])
        relations: list[dict[str, Any]] = list(payload.get("relations") or [])

        frame = self._store.get_frame(frame_id, scope=job.scope)
        if not is_recall_eligible(frame):
            return None

        self._renew(job, now_iso=now_iso)
        if entities or relations:
            raw = CognifyResult(
                entities=[
                    KGEntity(
                        name=str(ent.get("name", "")).strip(),
                        entity_type=str(ent.get("entity_type", "concept")).strip() or "concept",
                        properties=ent.get("properties")
                        if isinstance(ent.get("properties"), dict)
                        else {},
                    )
                    for ent in entities
                    if str(ent.get("name", "")).strip()
                ],
                relations=[
                    KGRelation(
                        source=str(rel.get("source", "")).strip(),
                        target=str(rel.get("target", "")).strip(),
                        relation_type=str(rel.get("relation_type", "related_to")).strip()
                        or "related_to",
                        confidence=float(rel.get("confidence", 1.0)),
                    )
                    for rel in relations
                    if str(rel.get("source", "")).strip() and str(rel.get("target", "")).strip()
                ],
            )
        elif (
            self._extractors is not None
            and not isinstance(self._extractors, NullExtractors)
            and self._cfg.write.cognify.enabled
        ):
            raw = self._extractors.cognify(frame.content)
        else:
            return None
        return frame_id, raw

    def _commit_cognify_frame(
        self, job: MemoryJob, prepared: tuple[int, CognifyResult] | None
    ) -> None:
        if prepared is None:
            return
        frame_id, raw = prepared
        frame = self._store.get_frame(frame_id, scope=job.scope)
        if not is_recall_eligible(frame):
            return
        resolved = resolve_cognify_result(
            raw,
            kg=self._kg,
            cfg=self._cfg,
            valid_from=frame.event_time,
            scope=job.scope,
        )
        link_and_retire_resolved(
            resolved,
            frame.id,
            kg=self._kg,
            cfg=self._cfg,
            scope=job.scope,
        )

    def _handle_cognify_frame(self, job: MemoryJob) -> None:
        prepared = self._prepare_cognify_frame(job)
        self._commit_cognify_frame(job, prepared)

    def _handle_compact_gop(self, job: MemoryJob) -> None:
        gop_id = str(job.payload["gop_id"])
        self._store.compact(gop_id, self._cfg, scope=job.scope)

    def _handle_sweep_expired(self, job: MemoryJob) -> None:
        now_iso = job.payload.get("now_iso")
        sweep_expired_episodes(
            self._store,
            scope=job.scope,
            now_iso=str(now_iso) if now_iso is not None else None,
        )

    def _handle_dream_audit(self, job: MemoryJob) -> None:
        max_frames = int(job.payload.get("max_frames", 50))
        fold_p_frames = bool(job.payload.get("fold_p_frames", True))
        run_dream_audit(
            self._store,
            kg=self._kg,
            cfg=self._cfg,
            scope=job.scope,
            max_frames=max_frames,
            fold_p_frames=fold_p_frames,
        )

    def _execute_leased_job(
        self, job: MemoryJob, *, now_iso: str | None = None
    ) -> MemoryJob | None:
        started = time.perf_counter()
        log_ctx: dict[str, Any] = {
            "job_id": job.id,
            "job_type": job.job_type,
            "worker_id": self._worker_id,
            "attempt_count": job.attempt_count,
            "scope": job.scope.as_dict(),
        }
        _LOG.info("Job leased", extra={**log_ctx, "event": "job_leased"})

        try:
            try:
                handler = self._handlers.get(job.job_type)
                if handler is None:
                    raise ValueError(f"unknown_job_type:{job.job_type}")

                # Phase 1: Read + LLM/embedding compute outside the fenced DB write lock.
                prepared_ingest: PreparedSourceEvent | None = None
                prepared_cognify: tuple[int, CognifyResult] | None = None
                has_work = bool(job.payload) or job.job_type not in _PAYLOAD_JOB_TYPES
                if has_work:
                    with self._lease_heartbeat(job, now_iso=now_iso):
                        if job.job_type == "ingest_event" and handler == self._handle_ingest_event:
                            prepared_ingest = self._prepare_ingest_event(job, now_iso=now_iso)
                        elif (
                            job.job_type == "cognify_frame"
                            and handler == self._handle_cognify_frame
                        ):
                            prepared_cognify = self._prepare_cognify_frame(job, now_iso=now_iso)

                # Phase 2: Short atomic DB write transaction holding the scope generation lock.
                self._before_write(job)
                with write_transaction(self._db.backend):
                    self._assert_not_fenced(job)
                    self._queue.renew_lease(
                        job.id,
                        self._worker_id,
                        attempt_count=job.attempt_count,
                        lease_seconds=self._lease_seconds,
                        now_iso=now_iso,
                    )
                    if has_work:
                        if prepared_ingest is not None:
                            commit_source_event(
                                prepared_ingest,
                                store=self._store,
                                kg=self._kg,
                            )
                        elif (
                            job.job_type == "cognify_frame"
                            and handler == self._handle_cognify_frame
                        ):
                            self._commit_cognify_frame(job, prepared_cognify)
                        else:
                            handler(job)
                    completed = self._queue.complete(
                        job.id,
                        worker_id=self._worker_id,
                        attempt_count=job.attempt_count,
                        now_iso=now_iso,
                    )
                duration_ms = round((time.perf_counter() - started) * 1000, 3)
                _LOG.info(
                    "Job succeeded",
                    extra={
                        **log_ctx,
                        "event": "job_succeeded",
                        "status": completed.status,
                        "duration_ms": duration_ms,
                    },
                )
                return completed
            except StaleScopeGenerationError as exc:
                requeued = self._queue.requeue_stale(job, exc.current_generation, now_iso=now_iso)
                duration_ms = round((time.perf_counter() - started) * 1000, 3)
                _LOG.info(
                    "Job requeued after scope generation bump",
                    extra={
                        **log_ctx,
                        "event": "job_requeued_stale",
                        "status": requeued.status,
                        "scope_generation": requeued.scope_generation,
                        "duration_ms": duration_ms,
                    },
                )
                return requeued
            except LeaseLostError:
                raise
            except Exception as exc:
                failed = self._queue.fail(
                    job.id,
                    f"{type(exc).__name__}: {exc}",
                    worker_id=self._worker_id,
                    attempt_count=job.attempt_count,
                    retry_backoff_seconds=self._retry_backoff_seconds,
                    now_iso=now_iso,
                )
                duration_ms = round((time.perf_counter() - started) * 1000, 3)
                event_name = "job_dead_letter" if failed.status == "dead_letter" else "job_failed"
                _LOG.warning(
                    "Job execution failed",
                    extra={
                        **log_ctx,
                        "event": event_name,
                        "status": failed.status,
                        "error": failed.last_error,
                        "duration_ms": duration_ms,
                    },
                )
                return failed
        except LeaseLostError:
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            _LOG.warning(
                "Lost lease for job %s attempt %s",
                job.id,
                job.attempt_count,
                extra={**log_ctx, "event": "job_lease_lost", "duration_ms": duration_ms},
            )
            return None

    def run_once(self, *, now_iso: str | None = None) -> MemoryJob | None:
        """Execute one leased job; Phase 1 runs outside DB lock, Phase 2 commits atomically."""
        if self._db.meta_get("operations.restore_state") not in (None, "reconciled"):
            raise RuntimeError("restore reconciliation required before processing")
        if self._should_pause is not None and self._should_pause():
            return None
        try:
            job = self._queue.lease_next(
                self._worker_id, lease_seconds=self._lease_seconds, now_iso=now_iso
            )
        except ValueError:
            _LOG.exception(
                "Invalid job payload dead-lettered",
                extra={"event": "job_invalid_payload", "worker_id": self._worker_id},
            )
            return None
        record_worker_poll(self._db.backend, now_iso=now_iso)
        if job is None:
            return None
        return self._execute_leased_job(job, now_iso=now_iso)

    def _lease_burst_followers(
        self,
        first_job: MemoryJob,
        *,
        max_extra: int,
        now_iso: str | None = None,
    ) -> list[MemoryJob]:
        """Lease consecutive queued ``chat_turn`` jobs in the same ``(scope, source_ref)``."""
        if max_extra <= 0 or first_job.job_type != "ingest_event" or not first_job.payload:
            return []
        source_type = first_job.payload.get("source_type", "chat_turn")
        source_ref = first_job.payload.get("source_ref")
        if source_type != "chat_turn" or not isinstance(source_ref, str) or not source_ref:
            return []
        now = _resolve_now(now_iso)
        lease_until = _add_seconds(now, self._lease_seconds)
        followers: list[MemoryJob] = []
        with write_transaction(self._db.backend):
            rows = self._db.backend.fetchall(
                f"SELECT {_JOB_COLS} FROM memory_jobs WHERE {scope_sql()} "
                "AND status = 'queued' AND available_at <= ? AND id > ? "
                "ORDER BY id ASC LIMIT ?",
                (*first_job.scope.as_tuple(), now, first_job.id, max_extra),
            )
            candidate_ids: list[int] = []
            for row in rows:
                try:
                    cand = _row_to_job(row)
                except ValueError:
                    break
                if (
                    cand.job_type != "ingest_event"
                    or not cand.payload
                    or cand.payload.get("source_type", "chat_turn") != "chat_turn"
                    or cand.payload.get("source_ref") != source_ref
                    or cand.payload.get("require_review") != first_job.payload.get("require_review")
                    or cand.payload.get("pinned") != first_job.payload.get("pinned")
                    or cand.payload.get("kind") != first_job.payload.get("kind")
                    or cand.scope_generation != first_job.scope_generation
                ):
                    break
                candidate_ids.append(cand.id)
            if not candidate_ids:
                return []
            ph = ",".join("?" for _ in candidate_ids)
            leased_rows = self._db.backend.fetchall(
                f"UPDATE memory_jobs SET status = 'leased', worker_id = ?, "
                "attempt_count = attempt_count + 1, lease_expires_at = ?, updated_at = ? "
                f"WHERE id IN ({ph}) AND status = 'queued' RETURNING {_JOB_COLS}",
                (self._worker_id, lease_until, now, *candidate_ids),
            )
            followers = sorted((_row_to_job(r) for r in leased_rows), key=lambda j: j.id)
        return followers

    def _prepare_coalesced_burst(
        self,
        burst_jobs: list[MemoryJob],
        *,
        now_iso: str | None = None,
    ) -> list[PreparedSourceEvent]:
        events: list[SourceEvent] = [
            IngestEventRequest.model_validate({**j.payload}).to_source_event(j.scope)
            for j in burst_jobs
        ]

        def _renew_burst() -> None:
            for burst_job in burst_jobs:
                self._renew(burst_job, now_iso=now_iso)

        active_ext = _active_extractors(self._extractors)
        if active_ext is None:
            return [
                prepare_source_event(
                    ev,
                    store=self._store,
                    kg=self._kg,
                    cfg=self._cfg,
                    extractors=None,
                    on_progress=_renew_burst,
                )
                for ev in events
            ]

        lines: list[str] = []
        event_texts: list[str] = []
        ref_iso: str | None = None
        for idx, ev in enumerate(events):
            if ev.event_time or ev.created_at:
                ref_iso = ev.event_time or ev.created_at
            ev_lines: list[str] = []
            if ev.messages:
                for msg in ev.messages:
                    if msg.role not in ("user", "assistant", "system", "tool"):
                        continue
                    raw = msg.content.strip()
                    if not raw:
                        continue
                    lines.append(f"[b{idx}:{msg.message_id}] {msg.role}: {raw}")
                    ev_lines.append(raw)
            elif ev.content and ev.content.strip():
                raw = ev.content.strip()
                lines.append(f"[b{idx}:content] user: {raw}")
                ev_lines.append(raw)
            event_texts.append("\n".join(ev_lines))

        specs_by_idx: list[list[Any]] = [[] for _ in events]
        if lines:
            for j in burst_jobs:
                self._renew(j, now_iso=now_iso)
            ref_dt = None
            if ref_iso:
                try:
                    ref_dt = parse_utc(ref_iso)
                except ValueError:
                    ref_dt = None
            raw_specs = active_ext.extract_event_claims("\n".join(lines), reference_date=ref_dt)
            for spec in raw_specs:
                target_idx: int | None = None
                orig_mid = spec.message_id
                if isinstance(orig_mid, str):
                    m = _BURST_MID_RE.match(orig_mid.strip())
                    if m is not None:
                        cand_idx = int(m.group("idx"))
                        if 0 <= cand_idx < len(events):
                            target_idx = cand_idx
                            raw_orig = m.group("orig")
                            orig_mid = (
                                None
                                if raw_orig == "content" and not events[cand_idx].messages
                                else raw_orig
                            )
                if target_idx is None and spec.verbatim_span.strip():
                    span = spec.verbatim_span.strip()
                    matched = [
                        i
                        for i, text in enumerate(event_texts)
                        if text and validate_quote_alignment(text, span)
                    ]
                    if len(matched) == 1:
                        target_idx = matched[0]
                if target_idx is None:
                    target_idx = len(events) - 1
                specs_by_idx[target_idx].append(spec.model_copy(update={"message_id": orig_mid}))

        prepared_list: list[PreparedSourceEvent] = []
        for ev, ev_specs in zip(events, specs_by_idx, strict=True):
            bound_claims = _bind_claim_specs(ev, ev_specs)
            prepared_list.append(
                prepare_source_event(
                    ev,
                    store=self._store,
                    kg=self._kg,
                    cfg=self._cfg,
                    extractors=active_ext,
                    on_progress=_renew_burst,
                    pre_extracted_claims=bound_claims,
                )
            )
        return prepared_list

    def run_coalesced_burst(
        self, *, max_burst: int = 8, now_iso: str | None = None
    ) -> list[MemoryJob]:
        """Lease consecutive ``chat_turn`` jobs for one ``(scope, source_ref)`` as one burst."""
        if self._db.meta_get("operations.restore_state") not in (None, "reconciled"):
            raise RuntimeError("restore reconciliation required before processing")
        if self._should_pause is not None and self._should_pause():
            return []
        try:
            first_job = self._queue.lease_next(
                self._worker_id, lease_seconds=self._lease_seconds, now_iso=now_iso
            )
        except ValueError:
            _LOG.exception(
                "Invalid job payload dead-lettered",
                extra={"event": "job_invalid_payload", "worker_id": self._worker_id},
            )
            return []
        record_worker_poll(self._db.backend, now_iso=now_iso)
        if first_job is None:
            return []

        handler = self._handlers.get(first_job.job_type)
        if max_burst <= 1 or handler != self._handle_ingest_event:
            res = self._execute_leased_job(first_job, now_iso=now_iso)
            return [res] if res is not None else []

        followers = self._lease_burst_followers(first_job, max_extra=max_burst - 1, now_iso=now_iso)
        if not followers:
            res = self._execute_leased_job(first_job, now_iso=now_iso)
            return [res] if res is not None else []

        burst_jobs = [first_job, *followers]
        try:
            try:
                with self._lease_heartbeat(first_job, extra_jobs=followers, now_iso=now_iso):
                    prepared_list = self._prepare_coalesced_burst(burst_jobs, now_iso=now_iso)
                self._before_write(first_job)
                completed_jobs: list[MemoryJob] = []
                with write_transaction(self._db.backend):
                    self._assert_not_fenced(first_job)
                    for job, prepared in zip(burst_jobs, prepared_list, strict=True):
                        self._queue.renew_lease(
                            job.id,
                            self._worker_id,
                            attempt_count=job.attempt_count,
                            lease_seconds=self._lease_seconds,
                            now_iso=now_iso,
                        )
                        commit_source_event(prepared, store=self._store, kg=self._kg)
                        completed_jobs.append(
                            self._queue.complete(
                                job.id,
                                worker_id=self._worker_id,
                                attempt_count=job.attempt_count,
                                now_iso=now_iso,
                            )
                        )
                return completed_jobs
            except StaleScopeGenerationError as exc:
                return [
                    self._queue.requeue_stale(j, exc.current_generation, now_iso=now_iso)
                    for j in burst_jobs
                ]
            except LeaseLostError:
                raise
            except Exception as exc:
                return [
                    self._queue.fail(
                        j.id,
                        f"{type(exc).__name__}: {exc}",
                        worker_id=self._worker_id,
                        attempt_count=j.attempt_count,
                        retry_backoff_seconds=self._retry_backoff_seconds,
                        now_iso=now_iso,
                    )
                    for j in burst_jobs
                ]
        except LeaseLostError:
            return []

    def run_until_empty(
        self, *, max_jobs: int = 100, now_iso: str | None = None
    ) -> list[MemoryJob]:
        """Run jobs sequentially until no eligible queued jobs remain or ``max_jobs`` is reached."""
        processed: list[MemoryJob] = []
        while len(processed) < max_jobs:
            if self._coalesce_session_bursts:
                batch = self.run_coalesced_burst(
                    max_burst=max_jobs - len(processed), now_iso=now_iso
                )
                if not batch:
                    break
                processed.extend(batch)
            else:
                res = self.run_once(now_iso=now_iso)
                if res is None:
                    break
                processed.append(res)
        return processed

    def run_forever(self, *, poll_interval: float = 1.0, max_iterations: int | None = None) -> int:
        """Poll until stopped, logging failures and backing off between idle/error polls."""
        previous: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                previous[signum] = signal.getsignal(signum)
                signal.signal(signum, lambda *_: self.stop_event.set())
        count, iterations = 0, 0
        try:
            while not self.stop_event.is_set():
                if max_iterations is not None and iterations >= max_iterations:
                    break
                iterations += 1
                try:
                    result = self.run_once()
                    if result is not None:
                        count += 1
                        continue
                except Exception:
                    _LOG.exception("Worker poll failed")
                self.stop_event.wait(max(0.01, poll_interval))
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
        return count
