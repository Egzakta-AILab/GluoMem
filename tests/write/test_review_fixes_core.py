"""Focused regression tests for PR #20 core P1/P2/performance review fixes."""

from __future__ import annotations

import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gluomem.config.app_config import AppConfig, load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.lifecycle import correct_memory, forget_memory
from gluomem.frames.provenance import get_frame_provenance
from gluomem.frames.review import review_memory
from gluomem.frames.store import FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.llm.fake import FakeExtractors, NullExtractors
from gluomem.llm.outputs import (
    CognifyResult,
    ConsolidationDecision,
    ExtractedClaimSpec,
    KGEntity,
    KGRelation,
)
from gluomem.search.hybrid import HybridSearch
from gluomem.service.jobs import JobQueue, write_transaction
from gluomem.service.worker import MemoryWorker
from gluomem.storage.db import MindDB
from gluomem.storage.scope import DEFAULT_SCOPE, MemoryScope, scope_sql
from gluomem.write.conversation import Conversation, Session, Turn, ingest_conversation
from gluomem.write.events import SourceEvent, SourceEventMessage, ingest_source_event
from gluomem.write.gate import make_scanner
from gluomem.write.outbox import search_episodic_outbox, stage_event_outbox


def _test_cfg() -> AppConfig:
    return load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
        }
    )


def test_outbox_tombstone_suppression_assistant_only_replay_and_100_turn_latency(
    tmp_path: Path,
) -> None:
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "outbox-user", "personal")
    db = MindDB(tmp_path / "outbox_fixes.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking, scope=scope)
    kg = KnowledgeGraph(db, scope=scope)
    queue = JobQueue(db.backend)
    try:
        # 1. Ingest and then forget a secret fact.
        secret = "Secret deployment vault token FALCON-99."
        orig = ingest_source_event(
            SourceEvent(
                event_id="evt-secret-1",
                source_type="chat_turn",
                source_ref="chat:orig",
                content=secret,
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
        ).frames[0]
        forget_memory(store, orig.id, scope=scope)

        # 2. Replay the forgotten text under a brand new event_id & source_ref via async path.
        replay_evt = SourceEvent(
            event_id="evt-secret-replay-new",
            revision=1,
            source_type="chat_turn",
            source_ref="chat:new-source",
            messages=[
                SourceEventMessage(
                    message_id="m1",
                    role="user",
                    content="secret deployment vault token falcon-99!",
                )
            ],
            scope=scope,
        )
        with write_transaction(db.backend):
            job = queue.enqueue(
                scope,
                "ingest_event",
                f"{replay_evt.event_id}:{replay_evt.revision}",
                replay_evt.model_dump(mode="json", exclude={"scope"}),
            )
            ev_row_id, dedup = stage_event_outbox(db.backend, replay_evt, scope=scope)

        assert dedup is False
        # Suppressed text must NEVER appear in outbox turns, payload_json, or job payload.
        assert search_episodic_outbox(db.backend, "FALCON", scope=scope) == []
        assert (
            db.scalar(
                "SELECT COUNT(*) FROM source_event_turns WHERE source_event_id = ?", (ev_row_id,)
            )
            == 0
        )
        assert (
            db.scalar("SELECT payload_json FROM source_events WHERE id = ?", (ev_row_id,)) == "{}"
        )
        assert queue.get_job(job.id).payload == {}
        assert queue.get_job(job.id).payload_hash != ""

        # 3. Assistant-only replay with 0 claims must leave 0 searchable outbox rows after commit.
        assistant_only = SourceEvent(
            event_id="evt-assistant-only-1",
            revision=1,
            source_type="chat_turn",
            source_ref="chat:assistant-only",
            messages=[
                SourceEventMessage(
                    message_id="a1",
                    role="assistant",
                    content="Sure thing, I checked the canary metrics in Reykjavik.",
                )
            ],
            scope=scope,
        )
        with write_transaction(db.backend):
            queue.enqueue(
                scope,
                "ingest_event",
                f"{assistant_only.event_id}:{assistant_only.revision}",
                assistant_only.model_dump(mode="json", exclude={"scope"}),
            )
            stage_event_outbox(db.backend, assistant_only, scope=scope)

        assert (
            len(
                search_episodic_outbox(
                    db.backend, "Reykjavik", scope=scope, unconsolidated_only=True
                )
            )
            == 1
        )

        # Worker runs with extractor returning 0 claims (pleasantry/assistant-only).
        empty_ext = FakeExtractors(event_claims=[[]], banner=False)
        worker = MemoryWorker(db, store, cfg=cfg, kg=kg, queue=queue, extractors=empty_ext)
        worker.run_until_empty()

        # Turns graduated out of the outbox; even unconsolidated_only=False must return [].
        assert (
            search_episodic_outbox(db.backend, "Reykjavik", scope=scope, unconsolidated_only=False)
            == []
        )
        assert (
            db.scalar(
                f"SELECT COUNT(*) FROM source_event_turns WHERE {scope_sql()}",
                scope.as_tuple(),
            )
            == 0
        )

        # Assistant-only direct replay of forgotten text (0 claims) must redact payload_json.
        assistant_secret = SourceEvent(
            event_id="evt-assistant-secret-direct",
            revision=1,
            source_type="chat_turn",
            source_ref="chat:assistant-secret",
            messages=[
                SourceEventMessage(
                    message_id="a1",
                    role="assistant",
                    content="Secret deployment vault token FALCON-99.",
                )
            ],
            scope=scope,
        )
        res = ingest_source_event(
            assistant_secret,
            store=store,
            kg=kg,
            cfg=cfg,
            extractors=FakeExtractors(event_claims=[[]], banner=False),
        )
        assert len(res.suppressed_hashes) == 1
        assert (
            db.scalar("SELECT payload_json FROM source_events WHERE id = ?", (res.event_row_id,))
            == "{}"
        )

        # 4. 100-turn SQLite outbox staging latency benchmark (median < 15 ms).
        bulk_messages = [
            SourceEventMessage(
                message_id=f"m-{i}",
                role="user" if i % 2 == 0 else "assistant",
                content=f"Turn {i}: deploying service alpha-{i} to region eu-west-1.",
            )
            for i in range(100)
        ]
        # Warm up SQLite page cache once before measuring.
        stage_event_outbox(
            db.backend,
            SourceEvent(
                event_id="evt-warmup",
                source_type="chat_turn",
                source_ref="chat:warmup",
                content="warmup",
                scope=scope,
            ),
            scope=scope,
        )
        samples_ms: list[float] = []
        for run_idx in range(5):
            bulk_event = SourceEvent(
                event_id=f"evt-bulk-100-{run_idx}",
                revision=1,
                source_type="chat_turn",
                source_ref="chat:bulk-100",
                messages=bulk_messages,
                scope=scope,
            )
            t0 = time.perf_counter()
            bulk_row_id, bulk_dedup = stage_event_outbox(db.backend, bulk_event, scope=scope)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
            assert bulk_dedup is False
            assert (
                db.scalar(
                    "SELECT COUNT(*) FROM source_event_turns WHERE source_event_id = ?",
                    (bulk_row_id,),
                )
                == 100
            )
        median_ms = sorted(samples_ms)[len(samples_ms) // 2]
        assert median_ms < 15.0, (
            f"100-turn outbox staging median took {median_ms:.2f} ms (samples={samples_ms})"
        )
    finally:
        db.close()


def test_assistant_agent_inferred_cannot_supersede_or_refine_user_stated_fact(
    tmp_path: Path,
) -> None:
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "auth-user", "personal")
    db = MindDB(tmp_path / "authority.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking, scope=scope)
    kg = KnowledgeGraph(db, scope=scope)
    try:
        # User states a canonical fact (source = 'user_stated', rank 3).
        user_frame = ingest_source_event(
            SourceEvent(
                event_id="evt-user-fact",
                source_type="chat_turn",
                source_ref="chat:auth",
                messages=[
                    SourceEventMessage(
                        message_id="u1",
                        role="user",
                        content="My production PostgreSQL port is 5432.",
                    )
                ],
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
        ).frames[0]
        assert user_frame.source == "user_stated"
        assert user_frame.status == "active"

        # Attributed assistant claim (mapped to 'agent_inferred', rank 1) attempts SUPERSEDE.
        assistant_supersede_ext = FakeExtractors(
            event_claims=[
                [
                    ExtractedClaimSpec(
                        text="Production PostgreSQL port is 6432.",
                        kind="fact",
                        message_id="a1",
                        verbatim_span="Production PostgreSQL port is 6432.",
                    )
                ]
            ],
            consolidation_decisions=[
                ConsolidationDecision(
                    action="SUPERSEDE",
                    target_frame_id=user_frame.id,
                    rationale="Assistant claims port changed.",
                )
            ],
            banner=False,
        )
        res = ingest_source_event(
            SourceEvent(
                event_id="evt-asst-supersede",
                source_type="chat_turn",
                source_ref="chat:auth",
                messages=[
                    SourceEventMessage(
                        message_id="a1",
                        role="assistant",
                        content="Production PostgreSQL port is 6432.",
                    )
                ],
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
            extractors=assistant_supersede_ext,
        )
        cand = res.frames[0]
        assert cand.source == "agent_inferred"
        assert cand.status == "candidate"
        assert cand.conflicts_with == user_frame.id

        # The user_stated fact must remain completely active and unscrubbed.
        user_after = store.get_frame(user_frame.id, scope=scope)
        assert user_after.status == "active"
        assert user_after.content == "My production PostgreSQL port is 5432."
        assert user_after.superseded_by is None

        # Attributed assistant claim attempting REFINE on user_stated fact is also held for review.
        assistant_refine_ext = FakeExtractors(
            event_claims=[
                [
                    ExtractedClaimSpec(
                        text="PostgreSQL port 5432 uses SSL verify-full.",
                        kind="fact",
                        message_id="a2",
                        verbatim_span="PostgreSQL port 5432 uses SSL verify-full.",
                    )
                ]
            ],
            consolidation_decisions=[
                ConsolidationDecision(
                    action="REFINE",
                    target_frame_id=user_frame.id,
                    rationale="Assistant refines port details.",
                )
            ],
            banner=False,
        )
        res_ref = ingest_source_event(
            SourceEvent(
                event_id="evt-asst-refine",
                source_type="chat_turn",
                source_ref="chat:auth",
                messages=[
                    SourceEventMessage(
                        message_id="a2",
                        role="assistant",
                        content="PostgreSQL port 5432 uses SSL verify-full.",
                    )
                ],
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
            extractors=assistant_refine_ext,
        )
        ref_cand = res_ref.frames[0]
        assert ref_cand.status == "candidate"
        assert ref_cand.conflicts_with == user_frame.id
        assert ref_cand.frame_type == "I"
    finally:
        db.close()


def test_superseding_i_frame_invalidates_dependent_p_frame_refinements(tmp_path: Path) -> None:
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "warranty-user", "personal")
    db = MindDB(tmp_path / "warranty.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking, scope=scope)
    kg = KnowledgeGraph(db, scope=scope)
    search = HybridSearch(db, store, cfg, kg=kg, scope=scope)
    try:
        # 1. Base I-frame: 24-month warranty.
        base = ingest_source_event(
            SourceEvent(
                event_id="evt-w1",
                source_type="chat_turn",
                source_ref="chat:warranty",
                content="Acme Laptop includes a 24-month warranty.",
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
        ).frames[0]

        # 2. Dependent P-frame refinement attached to the 24-month warranty I-frame.
        p_text = "The 24-month warranty on Acme Laptop covers battery replacement."
        refine_ext = FakeExtractors(
            event_claims=[
                [
                    ExtractedClaimSpec(
                        text=p_text,
                        kind="fact",
                        verbatim_span=p_text,
                    )
                ]
            ],
            consolidation_decisions=[
                ConsolidationDecision(
                    action="REFINE",
                    target_frame_id=base.id,
                    rationale="Adds battery detail to 24-month warranty.",
                )
            ],
            banner=False,
        )
        p_frame = ingest_source_event(
            SourceEvent(
                event_id="evt-w2",
                source_type="chat_turn",
                source_ref="chat:warranty",
                content="The 24-month warranty on Acme Laptop covers battery replacement.",
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
            extractors=refine_ext,
        ).frames[0]
        assert p_frame.frame_type == "P"
        assert p_frame.base_frame_id == base.id

        # Populate a session summary on base's GOP so we also verify summary invalidation.
        with db.transaction():
            db.execute(
                f"UPDATE sessions SET summary = ? WHERE {scope_sql()} AND gop_id = ?",
                ("Stale 24-month warranty summary.", *scope.as_tuple(), base.gop_id),
            )

        # 3. Supersede the 24-month warranty I-frame with a 12-month warranty I-frame.
        supersede_ext = FakeExtractors(
            event_claims=[
                [
                    ExtractedClaimSpec(
                        text="Acme Laptop warranty was reduced to 12-month warranty.",
                        kind="fact",
                        verbatim_span="Acme Laptop warranty was reduced to 12-month warranty.",
                    )
                ]
            ],
            consolidation_decisions=[
                ConsolidationDecision(
                    action="SUPERSEDE",
                    target_frame_id=base.id,
                    rationale="Warranty changed from 24-month to 12-month.",
                )
            ],
            banner=False,
        )
        replacement = ingest_source_event(
            SourceEvent(
                event_id="evt-w3",
                source_type="chat_turn",
                source_ref="chat:warranty-update",
                content="Acme Laptop warranty was reduced to 12-month warranty.",
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
            extractors=supersede_ext,
        ).frames[0]

        assert replacement.status == "active"
        assert replacement.supersedes == base.id

        # Both the base I-frame AND its dependent 24-month P-frame must be superseded and scrubbed!
        base_after = store.get_frame(base.id, scope=scope)
        p_after = store.get_frame(p_frame.id, scope=scope)
        assert base_after.status == "superseded"
        assert base_after.superseded_by == replacement.id
        assert p_after.status == "superseded"
        assert p_after.superseded_by == replacement.id
        assert p_after.content == "[forgotten]"

        # Lineage records both supersede and supersede_dependent.
        ops = {
            (le.source_frame_id, le.operation) for le in store.lineage(replacement.id, scope=scope)
        }
        assert (base.id, "supersede") in ops
        assert (p_frame.id, "supersede_dependent") in ops

        # Stale session summary was cleared.
        assert (
            db.scalar(
                f"SELECT summary FROM sessions WHERE {scope_sql()} AND gop_id = ?",
                (*scope.as_tuple(), base.gop_id),
            )
            is None
        )

        # Recall returns ONLY the 12-month warranty frame; zero 24-month hits survive!
        recalled = search.search("Acme Laptop warranty", scope=scope, limit=10)
        assert [h.frame.id for h in recalled.hits] == [replacement.id]
        assert "12-month" in recalled.hits[0].frame.content
        battery_recalled = search.search("24-month battery replacement", scope=scope, limit=10)
        assert all(h.frame.id == replacement.id for h in battery_recalled.hits)
        assert db.fts.search("24-month", 10, scope=scope) == []
        assert db.fts.search("battery", 10, scope=scope) == []
    finally:
        db.close()


def test_review_memory_and_correct_memory_cascade_kg_relations(tmp_path: Path) -> None:
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "kg-review-user", "personal")
    db = MindDB(tmp_path / "kg_review.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking, scope=scope)
    kg = KnowledgeGraph(db, scope=scope)
    try:
        # 1. Seed active frame with KG relation: Alice --lives_in--> Belgrade.
        seed_ext = FakeExtractors(
            event_claims=[
                [
                    ExtractedClaimSpec(
                        text="Alice lives in Belgrade.",
                        kind="fact",
                        verbatim_span="Alice lives in Belgrade.",
                        entities=[
                            KGEntity(name="Alice", entity_type="person"),
                            KGEntity(name="Belgrade", entity_type="location"),
                        ],
                        relations=[
                            KGRelation(
                                source="Alice",
                                target="Belgrade",
                                relation_type="lives_in",
                            )
                        ],
                    )
                ]
            ],
            banner=False,
        )
        old_frame = ingest_source_event(
            SourceEvent(
                event_id="evt-kg-1",
                source_type="chat_turn",
                source_ref="chat:kg",
                content="Alice lives in Belgrade.",
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
            extractors=seed_ext,
        ).frames[0]

        alice_ent = kg.find_valid_entities("Alice", cfg.kg, scope=scope)[0]
        old_rels = kg.find_valid_relations(alice_ent.id, "lives_in", scope=scope)
        assert len(old_rels) == 1
        assert kg.get_entity(old_rels[0].target_id, scope=scope).name == "Belgrade"

        # 2. Untrusted/candidate claim with new KG relation: Alice --lives_in--> Vienna.
        cand_ext = FakeExtractors(
            event_claims=[
                [
                    ExtractedClaimSpec(
                        text="Alice lives in Vienna.",
                        kind="fact",
                        verbatim_span="Alice lives in Vienna.",
                        entities=[
                            KGEntity(name="Alice", entity_type="person"),
                            KGEntity(name="Vienna", entity_type="location"),
                        ],
                        relations=[
                            KGRelation(
                                source="Alice",
                                target="Vienna",
                                relation_type="lives_in",
                            )
                        ],
                    )
                ]
            ],
            consolidation_decisions=[
                ConsolidationDecision(
                    action="SUPERSEDE",
                    target_frame_id=old_frame.id,
                    rationale="Alice moved to Vienna.",
                )
            ],
            banner=False,
        )
        cand_frame = ingest_source_event(
            SourceEvent(
                event_id="evt-kg-2",
                source_type="import",
                source_ref="doc:import",
                content="Alice lives in Vienna.",
                scope=scope,
            ),
            store=store,
            kg=kg,
            cfg=cfg,
            extractors=cand_ext,
        ).frames[0]
        assert cand_frame.status == "candidate"
        assert cand_frame.conflicts_with == old_frame.id
        assert db.meta_get(f"pending_cognify:{cand_frame.id}") is not None

        # Before review acceptance, Belgrade is still the sole valid relation.
        assert [
            kg.get_entity(r.target_id, scope=scope).name
            for r in kg.find_valid_relations(alice_ent.id, "lives_in", scope=scope)
        ] == ["Belgrade"]

        # 3. Accept candidate in review_memory with kg wired -> retires Belgrade, links Vienna!
        accepted = review_memory(store, cand_frame.id, action="accept", scope=scope, kg=kg, cfg=cfg)
        assert accepted.status == "active"
        assert accepted.supersedes == old_frame.id
        assert db.meta_get(f"pending_cognify:{cand_frame.id}") is None

        alice_ent = kg.find_valid_entities("Alice", cfg.kg, scope=scope)[0]
        valid_after_review = kg.find_valid_relations(alice_ent.id, "lives_in", scope=scope)
        assert [kg.get_entity(r.target_id, scope=scope).name for r in valid_after_review] == [
            "Vienna"
        ]

        # 4. correct_memory with kg + extractors wired retires Vienna and links Zurich!
        correct_ext = FakeExtractors(
            cognify_results=[
                CognifyResult(
                    entities=[
                        KGEntity(name="Alice", entity_type="person"),
                        KGEntity(name="Zurich", entity_type="location"),
                    ],
                    relations=[
                        KGRelation(source="Alice", target="Zurich", relation_type="lives_in")
                    ],
                )
            ],
            banner=False,
        )
        corrected = correct_memory(
            store,
            accepted.id,
            "Alice lives in Zurich.",
            scope=scope,
            kg=kg,
            cfg=cfg,
            extractors=correct_ext,
        )
        assert corrected.replacement_frame.status == "active"
        alice_ent = kg.find_valid_entities("Alice", cfg.kg, scope=scope)[0]
        valid_after_correct = kg.find_valid_relations(alice_ent.id, "lives_in", scope=scope)
        assert [kg.get_entity(r.target_id, scope=scope).name for r in valid_after_correct] == [
            "Zurich"
        ]
    finally:
        db.close()


def test_pre_limit_kinds_filter_finds_procedure_behind_150_fact_distractors(
    tmp_path: Path,
) -> None:
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "kinds-user", "personal")
    db = MindDB(tmp_path / "kinds.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking, scope=scope)
    search = HybridSearch(db, store, cfg, scope=scope)
    try:
        # Insert 150 'fact' distractors with identical keywords.
        for i in range(150):
            store.create_i_frame(
                f"gop-fact-{i}",
                f"Kubernetes canary rollback checklist note number {i}.",
                kind="fact",
                scope=scope,
            )

        # Insert 1 'procedure' frame sharing the exact same keywords.
        proc_frame = store.create_i_frame(
            "gop-proc",
            "Kubernetes canary rollback checklist runbook procedure.",
            kind="procedure",
            scope=scope,
        )

        # With SQL pre-limit kinds filter, even limit=3 returns the procedure frame immediately!
        res = search.search(
            "Kubernetes canary rollback checklist",
            limit=3,
            kinds=["procedure"],
            scope=scope,
            now=datetime(2026, 11, 29, 12, 0, tzinfo=UTC),
        )
        assert [h.frame.id for h in res.hits] == [proc_frame.id]
        assert res.hits[0].frame.kind == "procedure"
    finally:
        db.close()


def test_ingest_conversation_persists_turn_dia_id_in_memory_provenance(tmp_path: Path) -> None:
    cfg = _test_cfg().with_overrides({"write.raw_turns.enabled": True})
    scope = MemoryScope("egzakta", "bench-user", "personal")
    db = MindDB(tmp_path / "conv_prov.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking, scope=scope)
    kg = KnowledgeGraph(db, scope=scope)
    try:
        conv = Conversation(
            conv_id="conv-42",
            speakers=("Alice", "Bob"),
            sessions=[
                Session(
                    index=1,
                    date_time=datetime(2026, 5, 10, 9, 30, tzinfo=UTC),
                    turns=[
                        Turn(
                            speaker="Alice",
                            text="I adopted a rescue dog named Milo.",
                            dia_id="D1:1",
                        ),
                        Turn(speaker="Bob", text="That is awesome, congrats!", dia_id="D1:2"),
                    ],
                )
            ],
        )
        report = ingest_conversation(
            conv,
            facade=NullExtractors(),
            scanner=make_scanner(cfg),
            store=store,
            kg=kg,
            cfg=cfg,
            scope=scope,
        )
        assert report.turns == 2
        frames = store.all_frames(scope=scope)
        assert len(frames) == 2

        by_msg_id = {}
        for frame in frames:
            provs = get_frame_provenance(db.backend, frame.id, scope=scope)
            assert len(provs) == 1
            prov = provs[0]
            assert prov.source_type == "chat_turn"
            assert prov.source_ref == "conv-42:session:1"
            assert prov.span_verified is True
            assert prov.observed_at == "2026-05-10T09:30:00"
            by_msg_id[prov.message_id] = prov

        assert set(by_msg_id.keys()) == {"D1:1", "D1:2"}
        assert by_msg_id["D1:1"].message_role == "Alice"
        assert "Milo" in (by_msg_id["D1:1"].verbatim_span or "")
        assert by_msg_id["D1:2"].message_role == "Bob"
    finally:
        db.close()


def test_sqlite_partial_unique_index_enforces_one_leased_job_per_scope(tmp_path: Path) -> None:
    db = MindDB(tmp_path / "lease_unique.mind", dim=16)
    queue = JobQueue(db.backend)
    try:
        scope_a = DEFAULT_SCOPE
        scope_b = MemoryScope("egzakta", "other", "personal")
        j1 = queue.enqueue(scope_a, dedup_key="a1", payload={"x": 1})
        j2 = queue.enqueue(scope_a, dedup_key="a2", payload={"x": 2})
        j3 = queue.enqueue(scope_b, dedup_key="b1", payload={"x": 3})

        leased_a = queue.lease_next("w1")
        assert leased_a is not None and leased_a.id == j1.id
        leased_b = queue.lease_next("w2")
        assert leased_b is not None and leased_b.id == j3.id

        # DB-level unique index rejects forcing a second 'leased' row in the same scope.
        with pytest.raises(sqlite3.IntegrityError):
            with db.transaction():
                db.execute(
                    "UPDATE memory_jobs SET status = 'leased', worker_id = 'rogue' WHERE id = ?",
                    (j2.id,),
                )
    finally:
        db.close()
