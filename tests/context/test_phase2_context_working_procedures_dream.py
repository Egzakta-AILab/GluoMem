"""Phase 2 tests: L0/L1/L2 compiler, working memory, procedures, DREAM_AUDIT, and Hermes."""

from __future__ import annotations

import importlib
import json
import sys
import threading
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from gluomem.config.app_config import AppConfig, CompactionConfig, WriteConfig
from gluomem.context import (
    archive_working_state,
    build_post_compact_reinjection,
    compile_session_context,
    estimate_tokens,
    expand_memory_source,
    get_procedure,
    get_working_state,
    list_procedures,
    record_pre_compact,
    record_procedure,
    record_procedure_execution,
    run_dream_audit,
    upsert_working_state,
    verify_fact_recovery,
)
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.lifecycle import (
    correct_memory,
    forget_memory,
    forget_scope,
    retract_source,
)
from gluomem.frames.review import review_memory
from gluomem.frames.sessions import list_active_sessions, update_session_summary
from gluomem.frames.store import FrameStore
from gluomem.service.jobs import JobQueue
from gluomem.service.worker import MemoryWorker
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope, scope_sql
from gluomem.write.events import SourceEvent, SourceEventMessage, ingest_source_event
from gluomem.write.outbox import stage_event_outbox


def test_reconstruct_state_and_gop_units_multiple_i_p_b(frame_store: FrameStore) -> None:
    i1 = frame_store.create_i_frame("gop-multi", "Service runs on port 8080")
    i2 = frame_store.create_i_frame("gop-multi", "Database uses PostgreSQL 16")
    # Late P-frame attached to i1 (created after i2!) must NOT leak into reconstruct_state(i2).
    p1_late = frame_store.create_p_frame("gop-multi", "TLS enabled on port 8080", base_id=i1.id)
    p2 = frame_store.create_p_frame("gop-multi", "pgvector HNSW enabled", base_id=i2.id)
    b1 = frame_store.create_b_frame(
        "gop-multi",
        description="Port moved from 8080 to 8443",
        base_id=i1.id,
        references=[i1.id, p1_late.id],
    )
    frame_store.create_p_frame("gop-multi", "quarantined noise", base_id=i2.id, trust="quarantined")

    latest_i, latest_ps = frame_store.reconstruct_state("gop-multi")
    assert latest_i is not None and latest_i.id == i2.id
    assert [p.id for p in latest_ps] == [p2.id]

    units = frame_store.reconstruct_gop_units("gop-multi")
    assert len(units) == 2
    assert units[0]["i_frame"].id == i1.id
    assert [p.id for p in units[0]["p_frames"]] == [p1_late.id]
    assert [b.id for b in units[0]["b_frames"]] == [b1.id]
    assert units[1]["i_frame"].id == i2.id
    assert [p.id for p in units[1]["p_frames"]] == [p2.id]
    assert units[1]["b_frames"] == []


def test_session_summary_and_list_active_sessions_filtering(
    mind_db: MindDB, frame_store: FrameStore
) -> None:
    other_scope = MemoryScope("tenant-x", "user-x", "work")
    frame_store.create_i_frame("gop-alpha", "Alpha architecture decision")
    frame_store.create_i_frame("gop-alpha", "Alpha quarantined", trust="quarantined")
    update_session_summary(
        mind_db, "gop-alpha", "Alpha summary", project_id="proj-a", scope=frame_store.scope
    )
    frame_store.create_i_frame("gop-beta", "Beta note")
    update_session_summary(
        mind_db, "gop-beta", "Beta summary", project_id="proj-b", scope=frame_store.scope
    )
    frame_store.create_i_frame("gop-other", "Other tenant note", scope=other_scope)
    update_session_summary(
        mind_db, "gop-other", "Other summary", project_id="proj-a", scope=other_scope
    )

    proj_a = list_active_sessions(mind_db, project_id="proj-a", scope=frame_store.scope)
    assert [s.gop_id for s in proj_a] == ["gop-alpha"]
    assert proj_a[0].summary == "Alpha summary"
    assert proj_a[0].frame_count == 1  # Quarantined frame excluded

    all_default = list_active_sessions(mind_db, scope=frame_store.scope)
    assert [s.gop_id for s in all_default] == ["gop-alpha", "gop-beta"]


def test_l0_l1_compiler_kv_cache_prefix_stability_and_budgets(
    mind_db: MindDB, frame_store: FrameStore
) -> None:
    pref = frame_store.create_i_frame(
        "sess-1",
        "User prefers concise pytest output",
        kind="preference",
        verified_by_user=True,
    )
    pinned = frame_store.create_i_frame(
        "sess-1",
        "Production database is read-only from dev laptops",
        kind="fact",
        pinned=True,
    )
    update_session_summary(
        mind_db,
        "sess-1",
        "Worked on Phase 2 compiler",
        project_id="gluomem",
        scope=frame_store.scope,
    )
    # One hypothesis (excluded from L1), one tested (included in L1)
    record_procedure(
        frame_store,
        name="unverified-proc",
        content="Draft procedure not yet tested",
        trigger_condition="when drafting",
    )
    tested_proc = record_procedure(
        frame_store,
        name="run-targeted-pytest",
        content="Run venv pytest on tests/context/",
        trigger_condition="when verifying Phase 2 context modules",
        steps=("activate .venv", "run pytest tests/context/"),
    )
    tested_proc = record_procedure_execution(
        frame_store,
        tested_proc.frame_id,
        action="pytest tests/context/",
        expected="exit 0",
        actual="12 passed in 0.8s",
        passed=True,
    )
    upsert_working_state(
        frame_store,
        "task-1",
        project_id="gluomem",
        goal="Ship Phase 2 compiler",
        constraints=("No inline imports", "Do not touch migrations/0001"),
        todos=[{"id": "t1", "content": "Implement compiler", "status": "in_progress"}],
    )

    compiled_1 = compile_session_context(
        frame_store,
        session_key="task-1",
        project_id="gluomem",
        l0_token_budget=1200,
        l1_token_budget=1500,
        l1_max_lines=200,
    )
    assert compiled_1.l0_frame_ids == (pinned.id, pref.id)
    assert '<l0_core_memory contract="apply_preferences_ground_facts">' in compiled_1.l0_text
    assert "No inline imports" in compiled_1.l0_text
    assert compiled_1.l1_session_ids == ("sess-1",)
    assert compiled_1.l1_procedure_ids == (tested_proc.frame_id,)
    expected_proc_sig = f"[proc:{tested_proc.frame_id} | run-targeted-pytest | status=tested]"
    assert expected_proc_sig in compiled_1.l1_text
    assert "unverified-proc" not in compiled_1.l1_text
    assert compiled_1.l0_tokens <= 1200
    assert compiled_1.l1_tokens <= 1500
    assert compiled_1.l1_line_count <= 200
    assert compiled_1.working_tokens > 0

    # Mutating working goal/todos/plan or adding ordinary facts in an existing session
    # MUST NOT mutate system_prefix or prefix_sha256 (100% KV-cache prefix stability!).
    upsert_working_state(
        frame_store,
        "task-1",
        goal="Ship Phase 2 compiler + dream audit",
        todos=[{"id": "t1", "content": "Implement compiler", "status": "completed"}],
        plan_markdown="## Step 2\nFinish dream audit tests",
    )
    frame_store.create_i_frame("sess-1", "Ordinary unpinned fact added mid-session", kind="fact")

    compiled_2 = compile_session_context(
        frame_store,
        session_key="task-1",
        project_id="gluomem",
        l0_token_budget=1200,
        l1_token_budget=1500,
        l1_max_lines=200,
    )
    assert compiled_1.prefix_sha256 == compiled_2.prefix_sha256
    assert compiled_1.system_prefix == compiled_2.system_prefix
    assert compiled_1.l0_text == compiled_2.l0_text
    assert compiled_1.l1_text == compiled_2.l1_text


def test_expand_memory_source_reconstructs_and_honors_forget_and_retract(
    frame_store: FrameStore, cfg: AppConfig
) -> None:
    ev = SourceEvent(
        event_id="evt-expand-1",
        source_ref="chat:sess-42",
        messages=[
            SourceEventMessage(
                message_id="m1", role="user", content="Deploy region is eu-central-1"
            ),
            SourceEventMessage(message_id="m2", role="assistant", content="Noted eu-central-1"),
        ],
    )
    stage_event_outbox(frame_store._backend, ev, scope=frame_store.scope)
    res = ingest_source_event(
        SourceEvent(
            event_id="evt-expand-2",
            source_ref="chat:sess-42",
            content="Deploy region is eu-central-1",
        ),
        store=frame_store,
        cfg=cfg,
    )
    assert res.frames
    orig_id = res.frames[0].id

    # Correct memory to build version lineage (old frame scrubbed to [forgotten] / superseded)
    corr = correct_memory(frame_store, orig_id, "Deploy region is eu-west-1")
    new_id = corr.replacement_frame.id
    p_delta = frame_store.create_p_frame(
        corr.replacement_frame.gop_id,
        "Failover region is us-east-1",
        base_id=new_id,
    )
    b_corr = frame_store.create_b_frame(
        corr.replacement_frame.gop_id,
        description="Secondary region updated to eu-north-1",
        base_id=new_id,
        references=[new_id, p_delta.id],
    )

    expanded = expand_memory_source(frame_store, frame_id=new_id, token_budget=2000)
    assert len(expanded.units) == 1
    assert expanded.units[0]["i_frame"].id == new_id
    assert [p.id for p in expanded.units[0]["p_frames"]] == [p_delta.id]
    assert [b.id for b in expanded.units[0]["b_frames"]] == [b_corr.id]
    assert len(expanded.version_lineage) == 2
    assert expanded.version_lineage[0]["id"] == orig_id
    assert expanded.version_lineage[0]["redacted"] is True
    assert expanded.version_lineage[0]["content"] is None
    assert "[forgotten]" not in expanded.rendered_text
    assert "Deploy region is eu-west-1" in expanded.rendered_text
    assert expanded.estimated_tokens <= 2000

    # Forgetting the frame must refuse exposing plaintext on expand_memory_source
    forget_memory(frame_store, new_id)
    expanded_forgotten = expand_memory_source(frame_store, frame_id=new_id, token_budget=2000)
    assert expanded_forgotten.units == ()
    assert expanded_forgotten.redacted_count >= 1
    assert "eu-west-1" not in expanded_forgotten.rendered_text
    assert "eu-north-1" not in expanded_forgotten.rendered_text

    # Retracting a source_ref must refuse returning any turns or frames for that source_ref
    ev2 = SourceEvent(
        event_id="evt-secret-1",
        source_ref="doc:secret-roadmap",
        content="Top secret Q4 roadmap codename Orion",
    )
    stage_event_outbox(frame_store._backend, ev2, scope=frame_store.scope)
    before_retract = expand_memory_source(
        frame_store, source_ref="doc:secret-roadmap", token_budget=2000
    )
    assert len(before_retract.source_turns) == 1
    assert "Orion" in before_retract.rendered_text

    retract_source(frame_store, "doc:secret-roadmap")
    after_retract = expand_memory_source(
        frame_store, source_ref="doc:secret-roadmap", token_budget=2000
    )
    assert after_retract.units == ()
    assert after_retract.source_turns == ()
    assert after_retract.redacted_count >= 1
    assert "Orion" not in after_retract.rendered_text


def test_working_memory_three_cycle_compaction_survival_and_handoff(
    mind_db: MindDB, frame_store: FrameStore
) -> None:
    l0_pref = frame_store.create_i_frame(
        "core",
        "Always keep functions typed with strict Python 3.12 annotations",
        kind="preference",
        pinned=True,
    )
    negative_constraints = (
        "Do not modify migrations/0001",
        "No inline imports inside functions",
        "Never weaken multi-tenant scope isolation",
    )
    upsert_working_state(
        frame_store,
        "sprint-phase2",
        project_id="gluomem",
        goal="Complete Phase 2 context architecture",
        constraints=negative_constraints[:2],
        todos=[
            {"id": "t1", "content": "Build L0/L1 compiler", "status": "completed"},
            {"id": "t2", "content": "Verify compaction survival", "status": "in_progress"},
            {"id": "t3", "content": "Wire DREAM_AUDIT", "status": "pending"},
        ],
        blockers=("Waiting on CI runner",),
        plan_markdown="\n".join(
            f"Plan detail line {i}: long architectural step" for i in range(60)
        ),
    )
    # Incremental constraint addition
    state = upsert_working_state(
        frame_store,
        "sprint-phase2",
        add_constraints=(negative_constraints[2], negative_constraints[0]),  # duplicate ignored
    )
    assert state.constraints == negative_constraints

    # Run 3 consecutive compaction cycles with a tight token budget.
    for cycle in range(1, 4):
        pre = record_pre_compact(
            frame_store,
            "sprint-phase2",
            transcript_tail=(
                f"Compaction cycle {cycle}: user reminded us never to touch migrations/0001"
            ),
        )
        assert pre.compaction_count == cycle
        # Canonical L0 frame MUST remain completely untouched (read-only bootstrap protection)
        assert frame_store.get_frame(l0_pref.id).content == l0_pref.content

        reinjected = build_post_compact_reinjection(frame_store, "sprint-phase2", token_budget=260)
        assert f'compaction_count="{cycle}"' in reinjected
        # 0% drop rate on ALL negative & process constraints across all 3 cycles!
        for rule in negative_constraints:
            assert rule in reinjected
        assert "Complete Phase 2 context architecture" in reinjected
        assert "Verify compaction survival" in reinjected
        assert "Build L0/L1 compiler" not in reinjected  # completed todo excluded from active_todos
        assert estimate_tokens(reinjected) <= 260

    # All 3 pre-compact transcript tails were durably staged in the append-only outbox
    turn_count = mind_db.scalar(
        f"SELECT COUNT(*) FROM source_event_turns WHERE {scope_sql()} AND source_ref = ?",
        (*frame_store.scope.as_tuple(), "working:sprint-phase2"),
    )
    assert int(turn_count) == 3

    # /handoff archival: marks archived, updates sessions.summary, creates kind='summary' I-frame
    archived = archive_working_state(
        frame_store,
        "sprint-phase2",
        handoff_notes="Ready for Wave 2 HTTP/MCP wiring",
    )
    assert archived.state.status == "archived"
    assert archived.summary_frame is not None
    assert archived.summary_frame.kind == "summary"
    assert "Ready for Wave 2 HTTP/MCP wiring" in archived.summary_text

    # Archived working state must NOT pollute future active working context
    compiled = compile_session_context(frame_store, session_key="sprint-phase2")
    assert compiled.working_text == ""
    assert compiled.working_tokens == 0

    # forget_scope scrubs working_memory_states cleanly
    forget_scope(frame_store)
    assert get_working_state(frame_store, "sprint-phase2") is None


def test_procedures_lifecycle_receipts_environment_and_erasure_cascade(
    mind_db: MindDB, frame_store: FrameStore, cfg: AppConfig
) -> None:
    proc = record_procedure(
        frame_store,
        name="deploy-sqlite-backup",
        content="Run online SQLite backup before schema upgrade",
        trigger_condition="before upgrading SQLite schema",
        steps=("checkpoint WAL", "copy backup", "verify integrity_check"),
        environment={"os": "linux", "python": "3.12"},
    )
    assert proc.verification_status == "hypothesis"
    assert proc.receipts == ()

    # Mismatched environment does NOT falsely promote hypothesis -> tested
    mismatch_res = record_procedure_execution(
        frame_store,
        proc.frame_id,
        action="sqlite3 backup",
        expected="ok",
        actual="ok",
        passed=True,
        environment={"os": "windows", "python": "3.12"},
    )
    assert mismatch_res.verification_status == "hypothesis"
    assert any("Environment mismatch" in p for p in mismatch_res.pitfalls)

    # Matching environment with concrete action & actual promotes hypothesis -> tested
    tested = record_procedure_execution(
        frame_store,
        proc.frame_id,
        action="sqlite3 backup",
        expected="ok",
        actual="backup verified 100%",
        passed=True,
        environment={"os": "linux", "python": "3.12"},
    )
    assert tested.verification_status == "tested"
    assert [p.frame_id for p in list_procedures(frame_store)] == [proc.frame_id]

    # Receipts are bounded to latest 20
    for idx in range(25):
        tested = record_procedure_execution(
            frame_store,
            proc.frame_id,
            action=f"run-{idx}",
            expected="ok",
            actual=f"ok-{idx}",
            passed=True,
            environment={"os": "linux", "python": "3.12"},
        )
    assert len(tested.receipts) == 20
    assert tested.receipts[-1].action == "run-24"

    # Environment mismatch weakens applicability from tested -> supported
    weakened = record_procedure_execution(
        frame_store,
        proc.frame_id,
        action="run-mac",
        expected="ok",
        actual="failed on macOS flag",
        passed=False,
        environment={"os": "darwin", "python": "3.12"},
    )
    assert weakened.verification_status == "supported"

    # Matching environment failure marks refuted and records counterexample in pitfalls
    refuted = record_procedure_execution(
        frame_store,
        proc.frame_id,
        action="sqlite3 backup",
        expected="ok",
        actual="database is locked",
        passed=False,
        environment={"os": "linux", "python": "3.12"},
    )
    assert refuted.verification_status == "refuted"
    assert any("database is locked" in p for p in refuted.pitfalls)
    assert list_procedures(frame_store, statuses=("tested", "supported")) == []

    # forget_memory cascades deletion of procedure_metadata
    forget_memory(frame_store, proc.frame_id)
    with pytest.raises(KeyError):
        get_procedure(frame_store, proc.frame_id)
    assert (
        mind_db.scalar(
            "SELECT COUNT(*) FROM procedure_metadata WHERE frame_id = ?", (proc.frame_id,)
        )
        == 0
    )

    # retract_source on a procedure backed solely by one source cascades cleanly
    ev = SourceEvent(
        event_id="evt-proc-src",
        source_ref="runbook:cache-flush",
        content="Flush Redis cache with FLUSHDB ASYNC",
        kind="procedure",
    )
    ing = ingest_source_event(ev, store=frame_store, cfg=cfg)
    assert ing.frames
    proc_frame_id = ing.frames[0].id
    mind_db.execute(
        "INSERT INTO procedure_metadata "
        "(frame_id, tenant_id, principal_id, namespace, name, "
        "trigger_condition, verification_status) "
        "VALUES (?, ?, ?, ?, 'flush-redis', 'when cache stale', 'tested')",
        (proc_frame_id, *frame_store.scope.as_tuple()),
    )
    mind_db.commit()
    retract_source(frame_store, "runbook:cache-flush")
    assert (
        mind_db.scalar(
            "SELECT COUNT(*) FROM procedure_metadata WHERE frame_id = ?", (proc_frame_id,)
        )
        == 0
    )


def test_dream_audit_provenance_verified_folding_erasure_refresh_and_worker(
    mind_db: MindDB, frame_store: FrameStore
) -> None:
    # 1. Step A: Provenance support audit
    ev_row_id, _ = stage_event_outbox(
        frame_store._backend,
        SourceEvent(
            event_id="evt-audit-1",
            source_ref="chat:audit-1",
            content="We configured nginx load balancing across three nodes",
        ),
        scope=frame_store.scope,
    )
    hallucinated = frame_store.create_i_frame(
        "gop-audit", "User owns a purple submarine in Antarctica", verified_by_user=False
    )
    verified_frame = frame_store.create_i_frame(
        "gop-audit", "User verified secret preference pineapple", verified_by_user=True
    )
    unretained = frame_store.create_i_frame(
        "gop-audit", "Standalone unretained fact with no provenance", verified_by_user=False
    )
    # Attach unverified provenance pointing to unrelated retained transcript
    mind_db.execute(
        "INSERT INTO memory_provenance "
        "(tenant_id, principal_id, namespace, frame_id, source_event_id, "
        "source_type, source_ref, span_verified) "
        "VALUES (?, ?, ?, ?, ?, 'chat_turn', 'chat:audit-1', 0)",
        (*frame_store.scope.as_tuple(), hallucinated.id, ev_row_id),
    )
    mind_db.execute(
        "INSERT INTO memory_provenance "
        "(tenant_id, principal_id, namespace, frame_id, source_event_id, "
        "source_type, source_ref, span_verified) "
        "VALUES (?, ?, ?, ?, ?, 'chat_turn', 'chat:audit-1', 0)",
        (*frame_store.scope.as_tuple(), verified_frame.id, ev_row_id),
    )
    mind_db.commit()

    # 2. Step B: Closed-loop fact-recovery check
    assert verify_fact_recovery(
        "Service never allows port 22 and uses TLS 1.3",
        ["Service never allows port 22", "Uses TLS 1.3"],
    )
    assert not verify_fact_recovery(
        "Service allows port 22 and uses TLS 1.3",  # Dropped negation "never"!
        ["Service never allows port 22", "Uses TLS 1.3"],
    )
    assert not verify_fact_recovery(
        "Service never allows SSH and uses TLS",  # Dropped numbers 22 and 1.3!
        ["Service never allows port 22", "Uses TLS 1.3"],
    )

    fold_cfg = AppConfig(
        write=WriteConfig(compaction=CompactionConfig(p_frame_trigger=2, keep_recent=0))
    )
    base_i = frame_store.create_i_frame("gop-fold", "Cluster runs 3 replicas")
    frame_store.create_p_frame("gop-fold", "Never enable root SSH", base_id=base_i.id)
    frame_store.create_p_frame("gop-fold", "Timeout is 45 seconds", base_id=base_i.id)
    frame_store.create_p_frame("gop-fold", "Region is eu-central-1", base_id=base_i.id)

    # Lossy fold_builder drops negation -> DREAM_AUDIT skips compaction safely!
    report_lossy = run_dream_audit(
        frame_store,
        cfg=fold_cfg,
        fold_builder=lambda base, _deltas: base,  # Drops all P-frame facts!
    )
    assert hallucinated.id in report_lossy.demoted_frame_ids
    assert frame_store.get_frame(hallucinated.id).status == "candidate"
    assert frame_store.get_frame(verified_frame.id).status == "active"  # verified_by_user protected
    assert frame_store.get_frame(unretained.id).status == "active"  # missing transcript != disproof
    assert "gop-fold" in report_lossy.skipped_fold_gops
    assert "gop-fold" not in report_lossy.folded_gops
    assert len(frame_store.list_gop_frames("gop-fold", frame_type="P")) == 3

    # Full-recovery fold succeeds and compacts P-frames into base I-frame
    report_ok = run_dream_audit(frame_store, cfg=fold_cfg)
    assert "gop-fold" in report_ok.folded_gops
    assert len(frame_store.list_gop_frames("gop-fold", frame_type="P")) == 0
    merged = frame_store.get_frame(base_i.id).content
    assert "Never enable root SSH" in merged and "45" in merged

    # 3. Step C: Erasure-aware sessions.summary refresh + worker job execution
    secret_frame = frame_store.create_i_frame("gop-erasure", "Secret code is ZEBRA-999")
    kept_frame = frame_store.create_i_frame("gop-erasure", "Public endpoint is api.example.com")
    update_session_summary(
        mind_db,
        "gop-erasure",
        "Secret code is ZEBRA-999; Public endpoint is api.example.com",
        scope=frame_store.scope,
    )
    forget_memory(frame_store, secret_frame.id)
    # Re-seed stale summary to simulate out-of-band/prior summary containing erased claim
    update_session_summary(
        mind_db,
        "gop-erasure",
        "Stale summary mentioning ZEBRA-999",
        scope=frame_store.scope,
    )

    queue = JobQueue(mind_db.backend)
    worker = MemoryWorker(mind_db, frame_store, cfg=fold_cfg, queue=queue)
    job = queue.enqueue(
        frame_store.scope,
        "dream_audit",
        "dream:test-1",
        {"max_frames": 50, "fold_p_frames": True},
    )
    completed = worker.run_once()
    assert completed is not None
    assert completed.id == job.id
    assert completed.status == "succeeded"

    refreshed_summary = mind_db.scalar(
        f"SELECT summary FROM sessions WHERE {scope_sql()} AND gop_id = ?",
        (*frame_store.scope.as_tuple(), "gop-erasure"),
    )
    assert refreshed_summary is not None
    assert "ZEBRA-999" not in str(refreshed_summary)
    assert kept_frame.content in str(refreshed_summary)

    # Forget last remaining frame in gop-erasure -> DREAM_AUDIT scrubs summary to NULL
    forget_memory(frame_store, kept_frame.id)
    update_session_summary(mind_db, "gop-erasure", "Lingering summary", scope=frame_store.scope)
    scrub_report = run_dream_audit(frame_store, cfg=fold_cfg)
    assert "gop-erasure" in scrub_report.scrubbed_session_gops
    assert (
        mind_db.scalar(
            f"SELECT summary FROM sessions WHERE {scope_sql()} AND gop_id = ?",
            (*frame_store.scope.as_tuple(), "gop-erasure"),
        )
        is None
    )


def test_dream_audit_two_connection_forget_race_fenced(
    tmp_path: Path, mock_embedder: MockEmbedder, cfg: AppConfig
) -> None:
    db_path = tmp_path / "dream_race.mind"
    db1 = MindDB(db_path, dim=384)
    db2 = MindDB(db_path, dim=384)
    try:
        store1 = FrameStore(db1, embedder=mock_embedder, chunking=cfg.chunking)
        store2 = FrameStore(db2, embedder=mock_embedder, chunking=cfg.chunking)

        # Case 1: Sole frame in a session is forgotten by conn2 right before audit commits summary.
        sole_secret = store1.create_i_frame("gop-race-sole", "Top secret launch code ORION-9182")
        # Case 2: One of two frames is forgotten by conn2 right before audit commits summary.
        partial_secret = store1.create_i_frame("gop-race-partial", "Secret credential TITAN-4421")
        partial_public = store1.create_i_frame(
            "gop-race-partial", "Public health endpoint is /healthz"
        )

        interleaved_gops: list[str] = []

        def _forget_on_conn2(gop_id: str) -> None:
            interleaved_gops.append(gop_id)
            if gop_id == "gop-race-sole":
                forget_memory(store2, sole_secret.id)
            elif gop_id == "gop-race-partial":
                forget_memory(store2, partial_secret.id)

        run_dream_audit(store1, cfg=cfg, before_summary_commit=_forget_on_conn2)
        assert "gop-race-sole" in interleaved_gops
        assert "gop-race-partial" in interleaved_gops

        sole_summary = db2.scalar(
            f"SELECT summary FROM sessions WHERE {scope_sql()} AND gop_id = ?",
            (*store2.scope.as_tuple(), "gop-race-sole"),
        )
        assert sole_summary is None

        partial_summary = db2.scalar(
            f"SELECT summary FROM sessions WHERE {scope_sql()} AND gop_id = ?",
            (*store2.scope.as_tuple(), "gop-race-partial"),
        )
        assert partial_summary is not None
        assert "TITAN-4421" not in str(partial_summary)
        assert partial_public.content in str(partial_summary)

        compiled = compile_session_context(store2)
        assert "ORION-9182" not in compiled.l1_text
        assert "ORION-9182" not in compiled.system_prefix
        assert "TITAN-4421" not in compiled.l1_text
        assert "TITAN-4421" not in compiled.system_prefix
        assert "/healthz" in compiled.l1_text
    finally:
        db1.close()
        db2.close()


def test_dream_audit_bounds_session_and_p_frame_scans(
    mind_db: MindDB, frame_store: FrameStore
) -> None:
    for idx in range(100):
        frame_store.create_i_frame(f"sess-{idx:03d}", f"Session {idx} architecture note")

    report = run_dream_audit(frame_store, max_frames=5)
    assert len(report.refreshed_session_gops) == 5
    assert len(report.scrubbed_session_gops) == 0
    summarized = int(
        mind_db.scalar(
            f"SELECT COUNT(*) FROM sessions WHERE {scope_sql()} AND summary IS NOT NULL",
            frame_store.scope.as_tuple(),
        )
        or 0
    )
    assert summarized == 5

    # Explicit max_sessions overrides the max_frames-derived default
    report_2 = run_dream_audit(frame_store, max_frames=50, max_sessions=3)
    assert len(report_2.refreshed_session_gops) == 3
    summarized_after = int(
        mind_db.scalar(
            f"SELECT COUNT(*) FROM sessions WHERE {scope_sql()} AND summary IS NOT NULL",
            frame_store.scope.as_tuple(),
        )
        or 0
    )
    assert summarized_after == 8

    # Step B P-frame folding is also bounded by max_sessions
    fold_cfg = AppConfig(
        write=WriteConfig(compaction=CompactionConfig(p_frame_trigger=1, keep_recent=0))
    )
    for idx in range(5):
        gop = f"fold-bounded-{idx}"
        base = frame_store.create_i_frame(gop, f"Base {idx}")
        frame_store.create_p_frame(gop, f"Delta A {idx}", base_id=base.id)
        frame_store.create_p_frame(gop, f"Delta B {idx}", base_id=base.id)

    fold_report = run_dream_audit(frame_store, cfg=fold_cfg, max_frames=50, max_sessions=2)
    assert len(fold_report.folded_gops) == 2


def test_procedures_revision_invalidation_on_edit_and_external_frame_mutation(
    mind_db: MindDB, frame_store: FrameStore
) -> None:
    proc = record_procedure(
        frame_store,
        name="run-db-migrate",
        content="Run alembic upgrade head after taking snapshot",
        trigger_condition="before releasing schema migration",
        steps=("pg_dump snapshot", "alembic upgrade head"),
        environment={"os": "linux", "db": "postgres"},
    )
    assert proc.procedure_revision == 1
    assert proc.definition_hash
    assert proc.verification_status == "hypothesis"
    assert proc.receipts == ()

    # Execute passing run on revision 1 -> tested with revision-1 receipt
    tested_v1 = record_procedure_execution(
        frame_store,
        proc.frame_id,
        action="alembic upgrade head",
        expected="exit 0",
        actual="migrated to 0004",
        passed=True,
        environment={"os": "linux", "db": "postgres"},
    )
    assert tested_v1.verification_status == "tested"
    assert tested_v1.procedure_revision == 1
    assert len(tested_v1.receipts) == 1
    assert tested_v1.receipts[0].procedure_revision == 1

    # Idempotent re-record with identical definition preserves revision, status, and receipts
    same = record_procedure(
        frame_store,
        name="run-db-migrate",
        content="Run alembic upgrade head after taking snapshot",
        trigger_condition="before releasing schema migration",
        steps=("pg_dump snapshot", "alembic upgrade head"),
        environment={"os": "linux", "db": "postgres"},
    )
    assert same.procedure_revision == 1
    assert same.verification_status == "tested"
    assert len(same.receipts) == 1

    # Material edit (body, steps, environment) bumps revision and invalidates prior verification
    edited_v2 = record_procedure(
        frame_store,
        name="run-db-migrate",
        content="Run alembic upgrade head --sql dry-run then apply",
        trigger_condition="before releasing schema migration",
        steps=("pg_dump snapshot", "alembic upgrade head --sql", "alembic upgrade head"),
        environment={"os": "linux", "db": "postgres-16"},
    )
    assert edited_v2.frame_id == proc.frame_id
    assert edited_v2.procedure_revision == 2
    assert edited_v2.definition_hash != tested_v1.definition_hash
    assert edited_v2.verification_status == "hypothesis"
    assert edited_v2.receipts == ()
    assert list_procedures(frame_store, statuses=("tested",)) == []

    # Fresh passing run on revision 2 re-establishes tested status bound to revision 2
    tested_v2 = record_procedure_execution(
        frame_store,
        proc.frame_id,
        action="alembic upgrade head",
        expected="exit 0",
        actual="dry-run ok and upgraded",
        passed=True,
        environment={"os": "linux", "db": "postgres-16"},
    )
    assert tested_v2.verification_status == "tested"
    assert tested_v2.procedure_revision == 2
    assert len(tested_v2.receipts) == 1
    assert tested_v2.receipts[0].procedure_revision == 2
    assert [p.frame_id for p in list_procedures(frame_store, statuses=("tested",))] == [
        proc.frame_id
    ]

    # Material edit with verified_by_user=True resets to 'supported' (never 'tested')
    edited_v3 = record_procedure(
        frame_store,
        name="run-db-migrate",
        content="Run alembic upgrade head --sql dry-run then apply",
        trigger_condition="before releasing production schema migration",
        steps=("pg_dump snapshot", "alembic upgrade head --sql", "alembic upgrade head"),
        environment={"os": "linux", "db": "postgres-16"},
        verified_by_user=True,
    )
    assert edited_v3.procedure_revision == 3
    assert edited_v3.verification_status == "supported"
    assert edited_v3.receipts == ()

    # Re-verify revision 3 to tested, then externally mutate memory_frames.content directly
    tested_v3 = record_procedure_execution(
        frame_store,
        proc.frame_id,
        action="alembic upgrade head",
        expected="exit 0",
        actual="verified v3",
        passed=True,
        environment={"os": "linux", "db": "postgres-16"},
    )
    assert tested_v3.verification_status == "tested"

    mind_db.execute(
        f"UPDATE memory_frames SET content = ?, verified_by_user = 0 "
        f"WHERE id = ? AND {scope_sql()}",
        ("Externally altered procedure instructions", proc.frame_id, *frame_store.scope.as_tuple()),
    )
    mind_db.commit()

    mutated = get_procedure(frame_store, proc.frame_id)
    assert mutated.verification_status == "hypothesis"
    assert mutated.receipts == ()
    assert list_procedures(frame_store, statuses=("tested",)) == []
    assert [p.frame_id for p in list_procedures(frame_store, statuses=("hypothesis",))] == [
        proc.frame_id
    ]

    # Also verify external edit via review_memory(action='edit') never leaves status 'tested'
    tested_again = record_procedure_execution(
        frame_store,
        proc.frame_id,
        action="alembic upgrade head",
        expected="exit 0",
        actual="verified after mutation",
        passed=True,
        environment={"os": "linux", "db": "postgres-16"},
    )
    assert tested_again.verification_status == "tested"
    assert tested_again.procedure_revision == 4

    frame_store.set_status(proc.frame_id, "candidate")
    review_memory(
        frame_store,
        proc.frame_id,
        action="edit",
        edited_content="User-edited procedure body via review_memory",
    )
    after_review_edit = get_procedure(frame_store, proc.frame_id)
    assert after_review_edit.verification_status == "supported"
    assert after_review_edit.receipts == ()
    assert list_procedures(frame_store, statuses=("tested",)) == []
    assert [p.frame_id for p in list_procedures(frame_store, statuses=("supported",))] == [
        proc.frame_id
    ]


def _load_hermes_provider_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Import gluomem_hermes.provider with minimal host stubs so tests run in core venv."""
    plugin_root = Path(__file__).resolve().parents[2] / "integrations" / "hermes"
    monkeypatch.syspath_prepend(str(plugin_root))

    agent_mod = types.ModuleType("agent")
    mp_mod = types.ModuleType("agent.memory_provider")

    class _BaseMemoryProvider:
        pass

    class _RecallStatus:
        def __init__(self, name: str, count: int) -> None:
            self.name = name
            self.count = count

    mp_mod.MemoryProvider = _BaseMemoryProvider  # type: ignore[attr-defined]
    mp_mod.RecallStatus = _RecallStatus  # type: ignore[attr-defined]
    mp_mod.spawn_context_thread = lambda fn, name=None: threading.Thread(  # type: ignore[attr-defined]
        target=fn, name=name, daemon=True
    )
    mp_mod.is_trivial_prompt = lambda q: not str(q).strip()  # type: ignore[attr-defined]

    secret_mod = types.ModuleType("agent.secret_scope")
    secret_mod.get_secret = lambda key: "test-key"  # type: ignore[attr-defined]

    utils_mod = types.ModuleType("utils")

    def _atomic_json_write(path: Path, data: dict[str, Any], mode: int = 0o600) -> None:
        del mode
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    def _read_json_or_empty(path: Path) -> dict[str, Any]:
        p = Path(path)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    utils_mod.atomic_json_write = _atomic_json_write  # type: ignore[attr-defined]
    utils_mod.read_json_or_empty = _read_json_or_empty  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "agent", agent_mod)
    monkeypatch.setitem(sys.modules, "agent.memory_provider", mp_mod)
    monkeypatch.setitem(sys.modules, "agent.secret_scope", secret_mod)
    monkeypatch.setitem(sys.modules, "utils", utils_mod)
    sys.modules.pop("gluomem_hermes.provider", None)
    return importlib.import_module("gluomem_hermes.provider")


def test_hermes_provider_nested_scope_whole_line_packing_and_auto_approve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_hermes_provider_module(monkeypatch)
    provider = module.GluoMemProvider()

    # 1. Legacy save_config omits auto_approve_turns when not explicitly provided
    provider.save_config({"endpoint": "http://127.0.0.1:9"}, tmp_path)
    saved_default = json.loads((tmp_path / "gluomem.json").read_text(encoding="utf-8"))
    assert saved_default == {"endpoint": "http://127.0.0.1:9", "automatic_capture": False}

    # 2. Validation rejects non-bool auto_approve_turns
    with pytest.raises(ValueError, match="auto_approve_turns"):
        module._validate_config({"endpoint": "http://127.0.0.1:9", "auto_approve_turns": "yes"})

    # 3. Opt-in auto_approve_turns=True sets require_review=False for automatic turns ONLY
    provider.save_config(
        {
            "endpoint": "http://127.0.0.1:9",
            "automatic_capture": True,
            "auto_approve_turns": True,
        },
        tmp_path,
    )
    provider.initialize("sess-h1", hermes_home=tmp_path, user_id="alice", cwd="repo-a")
    try:
        provider.sync_turn("My deploy target is eu-west-1", "assistant reply ignored")
        provider.handle_tool_call("gluomem_remember", {"content": "Manual candidate note"})
        with provider._db() as db:
            envelopes = [
                json.loads(r[0])
                for r in db.execute("SELECT envelope FROM outbox ORDER BY rowid ASC").fetchall()
            ]
        assert len(envelopes) == 2
        auto_env, manual_env = envelopes
        assert auto_env["payload"]["source_type"] == "chat_turn"
        assert auto_env["payload"]["require_review"] is False
        assert manual_env["payload"]["source_type"] == "import"
        assert manual_env["payload"]["require_review"] is True

        # 4. Nested scope rejection & matching acceptance + whole-line UTF-8 recall packing
        own_scope = provider._scope("alice")
        wrong_scope = {**own_scope, "principal_id": "user-attacker"}
        hit_a = "First complete statement " + ("alpha " * 90)
        hit_b = "Second complete statement " + ("beta " * 90)
        hit_c = "Third statement that would overflow if sliced mid-sentence " + ("gamma " * 90)
        with patch.object(
            module,
            "_request",
            return_value={
                "hits": [
                    {"frame": {"scope": wrong_scope, "content": "LEAKED NESTED SCOPE SECRET"}},
                    {"frame": {"principal_id": "user-attacker", "content": "LEAKED FLAT SECRET"}},
                    {"frame": {"scope": own_scope, "content": hit_a}},
                    {"frame": {"scope": own_scope, "content": hit_b}},
                    {"frame": {"scope": own_scope, "content": hit_c}},
                ]
            },
        ):
            recalled = provider.prefetch("recall project context", session_id="sess-h1")
        assert "LEAKED NESTED SCOPE SECRET" not in recalled
        assert "LEAKED FLAT SECRET" not in recalled
        assert "First complete statement" in recalled
        assert "Second complete statement" in recalled
        # Third hit would exceed 1500 bytes, so it MUST NOT be sliced mid-statement!
        assert "Third statement" not in recalled
        assert len(recalled.encode("utf-8")) <= 1500
        assert provider.recall_status().count == 2

        # 5. Single oversized multibyte UTF-8 hit truncates cleanly on word boundary with "..."
        with patch.object(
            module,
            "_request",
            return_value={
                "hits": [
                    {"frame": {"scope": own_scope, "content": "важно " * 400}},
                ]
            },
        ):
            single = provider.prefetch("multibyte single hit", session_id="sess-h1")
        assert len(single.encode("utf-8")) <= 1500
        assert single.rstrip().endswith("важно...")
        assert provider.recall_status().count == 1
    finally:
        provider.shutdown()


def test_dream_audit_verify_fact_recovery_supports_unicode_serbian_scripts() -> None:
    # Cyrillic salient nouns + negation must survive verification
    constituents = ["Корисник не користи Београд сервер него Нови Сад."]
    assert verify_fact_recovery(
        "Корисник не користи Београд сервер него Нови Сад.",
        constituents,
    )
    # Dropping negation cue ("не") or city must fail verification
    assert not verify_fact_recovery(
        "Корисник користи Београд сервер него Нови Сад.",
        constituents,
    )
    assert not verify_fact_recovery(
        "Корисник не користи Београд сервер.",
        constituents,
    )
    # Latin diacritics (čćžšđ)
    latin = ["Korisnik nikada ne koristi žuti ključ za Đerdap."]
    assert verify_fact_recovery(
        "Korisnik nikada ne koristi žuti ključ za Đerdap.",
        latin,
    )
    assert not verify_fact_recovery(
        "Korisnik koristi žuti ključ za Đerdap.",
        latin,
    )
