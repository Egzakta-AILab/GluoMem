"""Test v6 incremental transcripts, dual-loop recall and retraction."""

from __future__ import annotations

import json

import numpy as np

from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.lifecycle import forget_scope, retract_source
from gluomem.frames.store import FrameStore
from gluomem.search.late_interaction import quantize_token_matrix
from gluomem.search.transcript_store import (
    DistilledObservationInput,
    TranscriptUnitInput,
    recall_dual_loop,
    store_distilled_observations,
    upsert_transcript_units,
)
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope


def _insert_source_event(
    db: MindDB,
    *,
    scope: MemoryScope,
    event_id: str,
    source_ref: str,
    content: str,
) -> int:
    return db.backend.insert_returning_id(
        "INSERT INTO source_events("
        "tenant_id, principal_id, namespace, event_id, revision, source_type, "
        "source_ref, payload_json, payload_hash"
        ") VALUES (?, ?, ?, ?, 1, 'chat_turn', ?, ?, ?)",
        (
            *scope.as_tuple(),
            event_id,
            source_ref,
            json.dumps({"content": content}),
            f"hash-{event_id}",
        ),
    )


def test_large_scope_fts_shortlist_applies_scope_before_limit(mind_db):
    local = MemoryScope("org", "user", "local")
    foreign = MemoryScope("org", "user", "other")
    for scope, texts in (
        (foreign, ["private keyword"] * 600),
        (local, ["background"] * 512 + ["local keyword witness"]),
    ):
        eid = _insert_source_event(
            mind_db, scope=scope, event_id="event", source_ref="record", content="source"
        )
        upsert_transcript_units(
            mind_db.backend,
            [TranscriptUnitInput(eid, i, t) for i, t in enumerate(texts)],
            scope=scope,
        )
    statements: list[str] = []
    mind_db.conn.set_trace_callback(statements.append)
    try:
        packet = recall_dual_loop(mind_db.backend, "keyword missing", scope=local, stage1_k=32)
    finally:
        mind_db.conn.set_trace_callback(None)
    assert "local keyword witness" in packet.packet
    assert "private" not in packet.packet
    # Both AND and OR queries run directly against the scope-partitioned FTS5 index
    # ordered by BM25 rank, with no correlated per-row FTS probes.
    matches = [
        s for s in statements if s.startswith("SELECT rowid AS id FROM (  SELECT rowid, bm25")
    ]
    assert len(matches) == 2
    for statement in matches:
        plan = [row["detail"] for row in mind_db.fetchall("EXPLAIN QUERY PLAN " + statement)]
        assert any("VIRTUAL TABLE INDEX" in step for step in plan)
        assert all("CORRELATED" not in step for step in plan)
        assert mind_db.scalar(statement) in (
            None,
            mind_db.scalar(
                "SELECT id FROM transcript_units WHERE content = 'local keyword witness'"
            ),
        )


def test_large_scope_fts_ranks_by_bm25_and_cross_script(mind_db):
    local = MemoryScope("org", "user", "ranked")
    eid = _insert_source_event(
        mind_db, scope=local, event_id="history", source_ref="chat", content="source"
    )
    # 520 older low-relevance filler rows mentioning 'katalog', followed by a later
    # dense match written in Serbian Cyrillic. Oldest-first truncation would drop it.
    filler = [f"[2026-01-01] note {i}: katalog filler text words" for i in range(520)]
    target = "[2026-12-01] Ана: каталог каталог одобрен каталог"
    upsert_transcript_units(
        mind_db.backend,
        [TranscriptUnitInput(eid, i, t) for i, t in enumerate([*filler, target])],
        scope=local,
    )
    res = recall_dual_loop(mind_db.backend, "katalog odobren", scope=local, stage1_k=16)
    assert "одобрен" in res.packet


def test_v6_dual_loop_scope_isolation_and_zero_resurrection_on_retract(tmp_path):
    db = MindDB(tmp_path / "v6.db", dim=384)
    try:
        store = FrameStore(db, MockEmbedder(dim=384))
        scope_a = MemoryScope(tenant_id="t1", principal_id="alice", namespace="work")
        scope_b = MemoryScope(tenant_id="t1", principal_id="bob", namespace="work")

        ev_a1 = _insert_source_event(
            db,
            scope=scope_a,
            event_id="evt-a1",
            source_ref="chat/secret-a",
            content="[2026-05-08] Alice: Yesterday we moved Project Cobalt to Frankfurt.",
        )
        ev_a2 = _insert_source_event(
            db,
            scope=scope_a,
            event_id="evt-a2",
            source_ref="chat/public-a",
            content="[2026-05-10] Alice: Project Amber stays in Belgrade.",
        )
        ev_b1 = _insert_source_event(
            db,
            scope=scope_b,
            event_id="evt-b1",
            source_ref="chat/bob-1",
            content="[2026-05-08] Bob: Project Cobalt is Bob's private code name in Oslo.",
        )

        rng = np.random.default_rng(123)
        mv_a1 = quantize_token_matrix(rng.standard_normal((12, 128)).astype(np.float32), dim=128)
        mv_a2 = quantize_token_matrix(rng.standard_normal((12, 128)).astype(np.float32), dim=128)
        mv_b1 = quantize_token_matrix(rng.standard_normal((12, 128)).astype(np.float32), dim=128)

        upsert_transcript_units(
            db.backend,
            [
                TranscriptUnitInput(
                    source_event_id=ev_a1,
                    unit_ordinal=0,
                    content="[2026-05-08] Alice: Yesterday we moved Project Cobalt to Frankfurt.",
                    session_key="s1",
                    speaker="Alice",
                    is_user=True,
                    multivec=mv_a1,
                ),
                TranscriptUnitInput(
                    source_event_id=ev_a2,
                    unit_ordinal=0,
                    content="[2026-05-10] Alice: Project Amber stays in Belgrade.",
                    session_key="s2",
                    speaker="Alice",
                    is_user=True,
                    multivec=mv_a2,
                ),
            ],
            scope=scope_a,
        )
        upsert_transcript_units(
            db.backend,
            [
                TranscriptUnitInput(
                    source_event_id=ev_b1,
                    unit_ordinal=0,
                    content="[2026-05-08] Bob: Project Cobalt is Bob's private code name in Oslo.",
                    session_key="sb1",
                    speaker="Bob",
                    is_user=True,
                    multivec=mv_b1,
                ),
            ],
            scope=scope_b,
        )

        store_distilled_observations(
            db.backend,
            [
                DistilledObservationInput(
                    session_key="s1",
                    fact="Alice moved Project Cobalt to Frankfurt on 2026-05-07.",
                    event_date="2026-05-07",
                    session_date="2026-05-08",
                    kind="update",
                    entities=("Alice", "Project Cobalt", "Frankfurt"),
                    source_event_ids=(ev_a1,),
                    source_turn_ids=("D1:1",),
                    multivec=mv_a1,
                ),
                DistilledObservationInput(
                    session_key="s2",
                    fact="Project Amber stays in Belgrade.",
                    event_date="2026-05-10",
                    session_date="2026-05-10",
                    kind="fact",
                    entities=("Project Amber", "Belgrade"),
                    source_event_ids=(ev_a2,),
                    source_turn_ids=("D2:1",),
                    multivec=mv_a2,
                ),
            ],
            scope=scope_a,
            profile_entries={
                "cobalt_loc": ("Alice manages Project Cobalt in Frankfurt.", [ev_a1]),
                "amber_loc": ("Alice keeps Project Amber in Belgrade.", [ev_a2]),
            },
        )

        q_mat = rng.standard_normal((6, 128)).astype(np.float32)

        # 1. Scope isolation: Alice sees Frankfurt (and NEVER Bob's Oslo!)
        res_a = recall_dual_loop(
            db.backend,
            "Where was Project Cobalt moved on 2026-05-07?",
            scope=scope_a,
            max_bytes=2048,
            query_multivec=q_mat,
        )
        assert "Frankfurt" in res_a.packet
        assert "Oslo" not in res_a.packet
        assert res_a.bytes_used <= 2048

        # Bob sees Oslo (and NEVER Alice's Frankfurt!)
        res_b = recall_dual_loop(
            db.backend,
            "Where is Project Cobalt?",
            scope=scope_b,
            max_bytes=2048,
            query_multivec=q_mat,
        )
        assert "Oslo" in res_b.packet
        assert "Frankfurt" not in res_b.packet

        # 2. Hard retraction of chat/secret-a purges ALL layers (L0 profile, L1 obs, L2 unit+vec)
        retract_source(store, "chat/secret-a", scope=scope_a)
        res_after = recall_dual_loop(
            db.backend,
            "Project Cobalt Frankfurt 2026-05-07",
            scope=scope_a,
            max_bytes=2048,
            query_multivec=q_mat,
        )
        assert "Frankfurt" not in res_after.packet
        assert "Cobalt" not in res_after.packet

        # Unrelated event chat/public-a remains intact!
        res_amber = recall_dual_loop(
            db.backend,
            "Where is Project Amber?",
            scope=scope_a,
            max_bytes=2048,
            query_multivec=q_mat,
        )
        assert "Belgrade" in res_amber.packet

        # Bob's scope is completely unaffected by Alice's retraction!
        res_b2 = recall_dual_loop(
            db.backend,
            "Where is Project Cobalt?",
            scope=scope_b,
            max_bytes=2048,
            query_multivec=q_mat,
        )
        assert "Oslo" in res_b2.packet

        # 3. forget_scope scrubs remaining Alice v6 layers completely
        forget_scope(store, scope=scope_a)
        res_empty = recall_dual_loop(
            db.backend,
            "Project Amber Belgrade",
            scope=scope_a,
            max_bytes=2048,
        )
        assert res_empty.packet == ""
        assert res_empty.unit_ids == ()
        assert res_empty.observation_ids == ()
        assert res_empty.profile_keys == ()
    finally:
        db.close()
