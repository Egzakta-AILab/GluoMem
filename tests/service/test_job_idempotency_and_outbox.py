"""Tests for Phase 0/1 job idempotency, leasing, review supersession, and episodic outbox."""

from __future__ import annotations

import time

import numpy as np
import pytest

from gluomem.config.app_config import ChunkingConfig
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.lifecycle import forget_scope, retract_source
from gluomem.frames.provenance import get_frame_provenance, redact_event_payload
from gluomem.frames.review import review_memory
from gluomem.frames.source_fences import SourceRetractedError
from gluomem.frames.store import FrameStore
from gluomem.service.jobs import JobQueue
from gluomem.storage.db import MindDB
from gluomem.storage.scope import DEFAULT_SCOPE, MemoryScope
from gluomem.write.events import (
    EventConflictError,
    SourceEvent,
    SourceEventMessage,
    ingest_source_event,
)
from gluomem.write.outbox import (
    mark_event_outbox_consolidated,
    scrub_event_outbox,
    search_episodic_outbox,
    stage_event_outbox,
)


class _CountingEmbedder(MockEmbedder):
    def __init__(self, dim: int = 384) -> None:
        super().__init__(dim=dim)
        self.embed_calls = 0
        self.embed_batch_calls = 0

    def embed(self, text: str) -> np.ndarray:
        self.embed_calls += 1
        return super().embed(text)

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        self.embed_batch_calls += 1
        return super().embed_batch(texts)


def test_job_enqueue_idempotent_after_payload_redaction(mind_db: MindDB, cfg) -> None:
    store = FrameStore(mind_db, embedder=MockEmbedder(dim=mind_db.dim), chunking=cfg.chunking)
    queue = JobQueue(mind_db.backend)
    payload = {
        "event_id": "evt-redact-1",
        "revision": 1,
        "source_ref": "chat:secret",
        "content": "Sensitive user note",
    }
    first = queue.enqueue(
        DEFAULT_SCOPE,
        job_type="ingest_event",
        dedup_key="evt-redact-1:1",
        payload=payload,
    )
    assert first.payload_hash != ""

    # Ingest the event so source_events has a receipt row, then redact both payload columns.
    ev = SourceEvent(
        event_id="evt-redact-1",
        revision=1,
        source_ref="chat:secret",
        content="Sensitive user note",
    )
    res = ingest_source_event(ev, store=store, cfg=cfg)
    with mind_db.transaction():
        redact_event_payload(
            mind_db.backend,
            res.event_row_id,
            scope=DEFAULT_SCOPE,
            event_id="evt-redact-1",
            revision=1,
        )

    redacted_job = queue.get_job(first.id)
    assert redacted_job.payload == {}
    assert redacted_job.payload_hash == first.payload_hash

    # Retrying with the exact same payload succeeds idempotently (even with different key order).
    reordered = {
        "content": "Sensitive user note",
        "source_ref": "chat:secret",
        "revision": 1,
        "event_id": "evt-redact-1",
    }
    replayed = queue.enqueue(
        DEFAULT_SCOPE,
        job_type="ingest_event",
        dedup_key="evt-redact-1:1",
        payload=reordered,
    )
    assert replayed.id == first.id

    # Retrying with a different payload still raises EventConflictError.
    with pytest.raises(EventConflictError):
        queue.enqueue(
            DEFAULT_SCOPE,
            job_type="ingest_event",
            dedup_key="evt-redact-1:1",
            payload={**payload, "content": "Tampered payload"},
        )


def test_lease_next_serializes_per_scope_while_parallelizing_across_scopes(mind_db: MindDB) -> None:
    queue = JobQueue(mind_db.backend)
    scope_a = MemoryScope("tenant-a", "user-1", "personal")
    scope_b = MemoryScope("tenant-b", "user-2", "personal")

    job_a1 = queue.enqueue(scope_a, dedup_key="a:1", payload={"n": 1})
    job_a2 = queue.enqueue(scope_a, dedup_key="a:2", payload={"n": 2})
    job_b1 = queue.enqueue(scope_b, dedup_key="b:1", payload={"n": 3})

    # Worker 1 leases scope_A job 1.
    leased_1 = queue.lease_next("worker-1")
    assert leased_1 is not None and leased_1.id == job_a1.id

    # Worker 2 must skip scope_A job 2 and immediately lease scope_B job 1.
    leased_2 = queue.lease_next("worker-2")
    assert leased_2 is not None and leased_2.id == job_b1.id

    # Worker 3 cannot lease scope_A job 2 while scope_A job 1 is still leased.
    assert queue.lease_next("worker-3") is None

    # Once Worker 1 completes scope_A job 1, Worker 3 can lease scope_A job 2.
    queue.complete(leased_1.id, worker_id="worker-1", attempt_count=leased_1.attempt_count)
    leased_3 = queue.lease_next("worker-3")
    assert leased_3 is not None and leased_3.id == job_a2.id


def test_requeue_stale_dead_letters_after_max_stale_requeues(mind_db: MindDB) -> None:
    queue = JobQueue(mind_db.backend, max_stale_requeues=3)
    job = queue.enqueue(DEFAULT_SCOPE, dedup_key="stale-1", payload={"x": 1})

    # Attempts 1 and 2 requeue cleanly without dead-lettering.
    for gen in (1, 2):
        leased = queue.lease_next("worker-1")
        assert leased is not None and leased.id == job.id
        requeued = queue.requeue_stale(leased, generation=gen)
        assert requeued.status == "queued"
        assert requeued.scope_generation == gen

    # Attempt 3 hits max_stale_requeues and transitions to dead_letter.
    leased_3 = queue.lease_next("worker-1")
    assert leased_3 is not None and leased_3.attempt_count == 3
    dead = queue.requeue_stale(leased_3, generation=3)
    assert dead.status == "dead_letter"
    assert dead.worker_id is None
    assert dead.lease_expires_at is None
    assert dead.last_error == "stale_scope_generation_exhausted"


def test_review_memory_accept_and_edit_supersede_conflicting_frame(mind_db: MindDB, cfg) -> None:
    store = FrameStore(mind_db, embedder=MockEmbedder(dim=mind_db.dim), chunking=cfg.chunking)
    old_frame = store.create_i_frame("gop-1", "User lives in Belgrade", status="active")
    candidate = store.create_i_frame(
        "gop-1",
        "User moved to Novi Sad",
        status="candidate",
        conflicts_with=old_frame.id,
    )
    assert candidate.conflicts_with == old_frame.id

    accepted = review_memory(store, candidate.id, action="accept")
    assert accepted.status == "active"
    assert accepted.verified_by_user is True
    assert accepted.supersedes == old_frame.id
    assert accepted.conflicts_with is None

    old_after = store.get_frame(old_frame.id)
    assert old_after.status == "superseded"
    assert old_after.superseded_by == accepted.id
    assert old_after.content == "[forgotten]"
    assert mind_db.fts.get_text(old_frame.id) is None

    lineage = store.lineage(accepted.id)
    assert len(lineage) == 1
    assert lineage[0].source_frame_id == old_frame.id
    assert lineage[0].operation == "supersede"

    # Verify edit supersedes an active conflict target, and inactive targets clear conflicts_with.
    cand2 = store.create_i_frame(
        "gop-1",
        "User moved to Nis",
        status="candidate",
        conflicts_with=accepted.id,
    )
    edited = review_memory(store, cand2.id, action="edit", edited_content="User moved to Subotica")
    assert edited.status == "active"
    assert edited.supersedes == accepted.id
    assert edited.conflicts_with is None
    assert store.get_frame(accepted.id).status == "superseded"

    # Candidate referencing an already-superseded frame simply clears conflicts_with.
    cand3 = store.create_i_frame(
        "gop-1",
        "Independent update",
        status="candidate",
        conflicts_with=old_frame.id,
    )
    accepted3 = review_memory(store, cand3.id, action="accept")
    assert accepted3.status == "active"
    assert accepted3.conflicts_with is None
    assert accepted3.supersedes is None


def test_single_chunk_prepare_index_embeds_once_and_respects_disabled_chunking(
    mind_db: MindDB,
) -> None:
    embedder = _CountingEmbedder(dim=mind_db.dim)
    store = FrameStore(mind_db, embedder=embedder, chunking=ChunkingConfig())
    frame = store.create_i_frame("gop-1", "Short claim under 1500 chars")
    assert embedder.embed_calls == 1
    assert embedder.embed_batch_calls == 0
    state = store.index_state(frame.id)
    assert state.ready is True
    assert state.frame_vec == 1
    assert state.chunks == 1
    assert state.chunk_vecs == 1

    # With chunking disabled, even long text (> 2000 chars) creates 1 chunk and embeds once.
    embedder2 = _CountingEmbedder(dim=mind_db.dim)
    long_text = "alpha beta gamma " * 200
    store2 = FrameStore(mind_db, embedder=embedder2, chunking=ChunkingConfig(enabled=False))
    long_frame = store2.create_i_frame("gop-2", long_text)
    assert embedder2.embed_calls == 1
    assert embedder2.embed_batch_calls == 0
    state2 = store2.index_state(long_frame.id)
    assert state2.ready is True
    assert state2.expected_chunks == 1
    assert state2.chunks == 1
    assert state2.chunk_vecs == 1


def test_provenance_record_exposes_v3_metadata_fields(mind_db: MindDB, cfg) -> None:
    store = FrameStore(mind_db, embedder=MockEmbedder(dim=mind_db.dim), chunking=cfg.chunking)
    frame = store.create_i_frame("gop-prov", "Deployed v3 schema")
    with mind_db.transaction():
        mind_db.execute(
            "INSERT INTO memory_provenance "
            "(tenant_id, principal_id, namespace, frame_id, source_type, source_ref, "
            "message_id, verbatim_span, message_role, observed_at, span_verified) "
            "VALUES (?, ?, ?, ?, 'chat_turn', 'chat:1', 'm1', 'Deployed v3 schema', "
            "'user', '2026-11-29T12:00:00', 1)",
            (*DEFAULT_SCOPE.as_tuple(), frame.id),
        )
    records = get_frame_provenance(mind_db.backend, frame.id, scope=DEFAULT_SCOPE)
    assert len(records) == 1
    rec = records[0]
    assert rec.message_role == "user"
    assert rec.observed_at == "2026-11-29T12:00:00"
    assert rec.span_verified is True


def test_episodic_outbox_stage_search_consolidate_and_erasure(mind_db: MindDB, cfg) -> None:
    store = FrameStore(mind_db, embedder=MockEmbedder(dim=mind_db.dim), chunking=cfg.chunking)
    event = SourceEvent(
        event_id="evt-outbox-1",
        revision=1,
        source_type="chat_turn",
        source_ref="chat:session-42",
        messages=[
            SourceEventMessage(
                message_id="m1",
                role="user",
                content="We switched our deployment region to Frankfurt yesterday.",
                timestamp="2026-11-28T10:00:00Z",
            ),
            SourceEventMessage(
                message_id="m2",
                role="assistant",
                content="Got it, updating the Terraform config for eu-central-1 Frankfurt.",
                timestamp="2026-11-28T10:00:05Z",
            ),
            SourceEventMessage(
                message_id="m3",
                role="tool",
                content="terraform plan succeeded for region eu-central-1",
            ),
            SourceEventMessage(
                message_id="m4",
                role="system",
                content="   ",
            ),
        ],
    )

    t0 = time.perf_counter()
    row_id, dedup = stage_event_outbox(mind_db.backend, event, scope=DEFAULT_SCOPE)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert dedup is False
    assert elapsed_ms < 20.0

    # Idempotent replay deduplicates cleanly; conflicting payload raises EventConflictError.
    row_id2, dedup2 = stage_event_outbox(mind_db.backend, event, scope=DEFAULT_SCOPE)
    assert dedup2 is True and row_id2 == row_id
    with pytest.raises(EventConflictError):
        stage_event_outbox(
            mind_db.backend,
            event.model_copy(update={"content": "divergent"}),
            scope=DEFAULT_SCOPE,
        )

    # Immediate search finds both user and assistant turns before consolidation.
    hits = search_episodic_outbox(
        mind_db.backend,
        "Frankfurt Terraform",
        scope=DEFAULT_SCOPE,
        unconsolidated_only=True,
    )
    assert len(hits) >= 1
    assert any(h.role == "assistant" and "Terraform" in h.content for h in hits)

    user_hits = search_episodic_outbox(
        mind_db.backend,
        "Frankfurt",
        scope=DEFAULT_SCOPE,
        source_ref="chat:session-42",
    )
    assert {h.role for h in user_hits} == {"user", "assistant"}
    assert all(not h.consolidated for h in user_hits)

    # Marking consolidated hides turns from unconsolidated_only=True but keeps full search intact.
    mark_event_outbox_consolidated(mind_db.backend, row_id, scope=DEFAULT_SCOPE)
    assert (
        search_episodic_outbox(
            mind_db.backend, "Frankfurt", scope=DEFAULT_SCOPE, unconsolidated_only=True
        )
        == []
    )
    all_hits = search_episodic_outbox(mind_db.backend, "Frankfurt", scope=DEFAULT_SCOPE)
    assert len(all_hits) == 2 and all(h.consolidated for h in all_hits)

    # redact_event_payload wipes turns and FTS entries completely.
    with mind_db.transaction():
        redact_event_payload(
            mind_db.backend,
            row_id,
            scope=DEFAULT_SCOPE,
            event_id=event.event_id,
            revision=event.revision,
        )
    assert mind_db.scalar("SELECT COUNT(*) FROM source_event_turns") == 0
    assert mind_db.scalar("SELECT COUNT(*) FROM source_event_turns_fts") == 0
    assert search_episodic_outbox(mind_db.backend, "Frankfurt", scope=DEFAULT_SCOPE) == []

    # retract_source wipes outbox turns and prevents future staging for that source_ref.
    ev2 = SourceEvent(
        event_id="evt-outbox-2",
        source_ref="chat:retract-me",
        content="Confidential merger code name Phoenix",
    )
    stage_event_outbox(mind_db.backend, ev2, scope=DEFAULT_SCOPE)
    assert len(search_episodic_outbox(mind_db.backend, "Phoenix", scope=DEFAULT_SCOPE)) == 1
    retract_source(store, "chat:retract-me", scope=DEFAULT_SCOPE)
    assert mind_db.scalar("SELECT COUNT(*) FROM source_event_turns") == 0
    assert mind_db.scalar("SELECT COUNT(*) FROM source_event_turns_fts") == 0
    assert search_episodic_outbox(mind_db.backend, "Phoenix", scope=DEFAULT_SCOPE) == []
    with pytest.raises(SourceRetractedError):
        stage_event_outbox(
            mind_db.backend,
            ev2.model_copy(update={"event_id": "evt-outbox-3"}),
            scope=DEFAULT_SCOPE,
        )

    # forget_scope and scrub_event_outbox also clear all turns and FTS entries cleanly.
    other_scope = MemoryScope("tenant-x", "user-x", "work")
    ev3 = SourceEvent(
        event_id="evt-outbox-4",
        source_ref="chat:other",
        content="Special project Aurora details",
    )
    ev3_id, _ = stage_event_outbox(mind_db.backend, ev3, scope=other_scope)
    assert len(search_episodic_outbox(mind_db.backend, "Aurora", scope=other_scope)) == 1
    forget_scope(store, scope=other_scope)
    assert search_episodic_outbox(mind_db.backend, "Aurora", scope=other_scope) == []
    assert (
        mind_db.scalar(
            "SELECT COUNT(*) FROM source_event_turns WHERE source_event_id = ?", (ev3_id,)
        )
        == 0
    )

    ev4 = SourceEvent(
        event_id="evt-outbox-5",
        source_ref="chat:scrub",
        content="Temporary scratchpad token",
    )
    ev4_id, _ = stage_event_outbox(mind_db.backend, ev4, scope=DEFAULT_SCOPE)
    scrub_event_outbox(mind_db.backend, source_event_id=ev4_id, scope=DEFAULT_SCOPE)
    assert search_episodic_outbox(mind_db.backend, "scratchpad", scope=DEFAULT_SCOPE) == []
