"""SQLite v1/v2/v3-to-v4 upgrades preserve existing projections, fences, and add Phase 2 tables."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.lifecycle import retract_source
from gluomem.frames.source_fences import SourceRetractedError
from gluomem.frames.store import FrameStore
from gluomem.storage.db import MindDB
from gluomem.storage.sqlite_backend import SQLITE_SCHEMA_VERSION
from gluomem.write.events import SourceEvent, ingest_source_event


def test_sqlite_v1_upgrade_preserves_data_and_backfills_old_retractions(tmp_path: Path, cfg):
    path = tmp_path / "old.mind"
    db = MindDB(path, dim=384)
    store = FrameStore(db, embedder=MockEmbedder(dim=384), chunking=cfg.chunking)
    event = SourceEvent(event_id="legacy", source_ref="doc:legacy", content="Legacy secret")
    ingest_source_event(event, store=store, cfg=cfg)
    retract_source(store, event.source_ref)
    kept = store.create_i_frame("kept", "Keep indexed content")
    # Reconstruct a real v1 file: no durable source fence, v3 outbox, or v4 tables.
    db.execute("DROP TABLE source_retractions")
    db.execute("DROP TABLE source_event_turns_fts")
    db.execute("DROP TABLE source_event_turns")
    db.execute("DROP TABLE working_memory_states")
    db.execute("DROP TABLE procedure_metadata")
    db.execute("PRAGMA user_version=1")
    db.commit()
    db.close()
    for _ in range(2):
        db = MindDB(path, dim=384)
        store = FrameStore(db, embedder=MockEmbedder(dim=384), chunking=cfg.chunking)
        try:
            assert db.scalar("PRAGMA user_version") == SQLITE_SCHEMA_VERSION == 5
            assert store.get_frame(kept.id).content == "Keep indexed content"
            assert db.fts.search("indexed", 10) == [kept.id]
            assert kept.id in db.frame_vec.ids()
            assert db.scalar("SELECT COUNT(*) FROM source_retractions") == 1
            assert db.scalar("SELECT COUNT(*) FROM source_event_turns") == 0
            assert db.scalar("SELECT COUNT(*) FROM source_event_turns_fts") == 0
            assert db.scalar("SELECT COUNT(*) FROM working_memory_states") == 0
            assert db.scalar("SELECT COUNT(*) FROM procedure_metadata") == 0
            assert (
                db.scalar(
                    "SELECT name FROM sqlite_master WHERE type = 'index' "
                    "AND name = 'idx_memory_jobs_one_leased_per_scope'"
                )
                == "idx_memory_jobs_one_leased_per_scope"
            )
            proc_cols = {
                str(r["name"]) for r in db.fetchall("PRAGMA table_info(procedure_metadata)")
            }
            assert {"procedure_revision", "definition_hash"} <= proc_cols
            with pytest.raises(SourceRetractedError):
                ingest_source_event(
                    event.model_copy(update={"event_id": "new-legacy"}), store=store, cfg=cfg
                )
        finally:
            db.close()


def test_sqlite_v2_to_v4_upgrade_adds_hardening_columns_outbox_and_phase2_tables(
    tmp_path: Path, cfg
):
    path = tmp_path / "v2.mind"
    db = MindDB(path, dim=384)
    store = FrameStore(db, embedder=MockEmbedder(dim=384), chunking=cfg.chunking)
    kept = store.create_i_frame("kept", "Existing v2 frame content")
    db.close()

    # Strip v3/v4 columns & tables to simulate a genuine v2 SQLite database file.
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("DROP INDEX IF EXISTS idx_memory_jobs_one_leased_per_scope")
        conn.execute("DROP TABLE working_memory_states")
        conn.execute("DROP TABLE procedure_metadata")
        conn.execute("DROP TABLE source_event_turns_fts")
        conn.execute("DROP TABLE source_event_turns")
        conn.execute("ALTER TABLE memory_jobs DROP COLUMN payload_hash")
        conn.execute("ALTER TABLE memory_frames DROP COLUMN conflicts_with")
        conn.execute("ALTER TABLE memory_provenance DROP COLUMN message_role")
        conn.execute("ALTER TABLE memory_provenance DROP COLUMN observed_at")
        conn.execute("ALTER TABLE memory_provenance DROP COLUMN span_verified")
        conn.execute("PRAGMA user_version=2")
        conn.commit()

    for _ in range(2):
        db = MindDB(path, dim=384)
        store = FrameStore(db, embedder=MockEmbedder(dim=384), chunking=cfg.chunking)
        try:
            assert db.scalar("PRAGMA user_version") == SQLITE_SCHEMA_VERSION
            assert store.get_frame(kept.id).content == "Existing v2 frame content"
            assert store.get_frame(kept.id).conflicts_with is None
            job_cols = {str(r["name"]) for r in db.fetchall("PRAGMA table_info(memory_jobs)")}
            frame_cols = {str(r["name"]) for r in db.fetchall("PRAGMA table_info(memory_frames)")}
            prov_cols = {
                str(r["name"]) for r in db.fetchall("PRAGMA table_info(memory_provenance)")
            }
            turn_cols = {
                str(r["name"]) for r in db.fetchall("PRAGMA table_info(source_event_turns)")
            }
            wm_cols = {
                str(r["name"]) for r in db.fetchall("PRAGMA table_info(working_memory_states)")
            }
            proc_cols = {
                str(r["name"]) for r in db.fetchall("PRAGMA table_info(procedure_metadata)")
            }
            assert "payload_hash" in job_cols
            assert "conflicts_with" in frame_cols
            assert {"message_role", "observed_at", "span_verified"} <= prov_cols
            assert {
                "source_event_id",
                "event_id",
                "revision",
                "source_ref",
                "turn_index",
                "message_id",
                "role",
                "content",
                "folded_content",
                "observed_at",
                "consolidated",
            } <= turn_cols
            assert {
                "session_key",
                "project_id",
                "status",
                "goal",
                "plan_markdown",
                "constraints_json",
                "todos_json",
                "blockers_json",
                "handoff_notes",
                "compaction_count",
            } <= wm_cols
            assert {
                "frame_id",
                "name",
                "trigger_condition",
                "environment_json",
                "steps_json",
                "pitfalls_json",
                "verification_status",
                "receipts_json",
                "procedure_revision",
                "definition_hash",
            } <= proc_cols
            assert (
                db.scalar(
                    "SELECT name FROM sqlite_master WHERE type = 'index' "
                    "AND name = 'idx_memory_jobs_one_leased_per_scope'"
                )
                == "idx_memory_jobs_one_leased_per_scope"
            )
            fts_ddl = db.scalar(
                "SELECT sql FROM sqlite_master WHERE name = 'source_event_turns_fts'"
            )
            assert fts_ddl is not None and "porter unicode61" in fts_ddl
        finally:
            db.close()


def test_sqlite_v3_to_v4_upgrade_preserves_data_and_adds_phase2_tables(tmp_path: Path, cfg):
    path = tmp_path / "v3.mind"
    db = MindDB(path, dim=384)
    store = FrameStore(db, embedder=MockEmbedder(dim=384), chunking=cfg.chunking)
    kept = store.create_i_frame("kept", "Existing v3 frame content")
    db.close()

    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute("DROP INDEX IF EXISTS idx_memory_jobs_one_leased_per_scope")
        conn.execute("DROP TABLE working_memory_states")
        conn.execute("DROP TABLE procedure_metadata")
        conn.execute("PRAGMA user_version=3")
        conn.commit()

    for _ in range(2):
        db = MindDB(path, dim=384)
        store = FrameStore(db, embedder=MockEmbedder(dim=384), chunking=cfg.chunking)
        try:
            assert db.scalar("PRAGMA user_version") == SQLITE_SCHEMA_VERSION
            assert store.get_frame(kept.id).content == "Existing v3 frame content"
            assert db.scalar("SELECT COUNT(*) FROM working_memory_states") == 0
            assert db.scalar("SELECT COUNT(*) FROM procedure_metadata") == 0
            assert (
                db.scalar(
                    "SELECT name FROM sqlite_master WHERE type = 'index' "
                    "AND name = 'idx_memory_jobs_one_leased_per_scope'"
                )
                == "idx_memory_jobs_one_leased_per_scope"
            )
            proc_cols = {
                str(r["name"]) for r in db.fetchall("PRAGMA table_info(procedure_metadata)")
            }
            assert {"procedure_revision", "definition_hash"} <= proc_cols
        finally:
            db.close()


def test_v4_upgrade_preserves_old_quote_without_guessing_offsets(tmp_path: Path, cfg):
    path = tmp_path / "v4.mind"
    db = MindDB(path, dim=384)
    store = FrameStore(db, embedder=MockEmbedder(dim=384), chunking=cfg.chunking)
    ingest_source_event(
        SourceEvent(event_id="legacy", source_ref="fixture", content="Legacy quote"),
        store=store,
        cfg=cfg,
    )
    db.close()
    with sqlite3.connect(path) as conn:
        conn.execute("ALTER TABLE memory_provenance DROP COLUMN span_start")
        conn.execute("ALTER TABLE memory_provenance DROP COLUMN span_end")
        conn.execute("PRAGMA user_version=4")
    for _ in range(2):
        db = MindDB(path, dim=384)
        try:
            row = db.fetchone("SELECT verbatim_span, span_start, span_end FROM memory_provenance")
            assert row is not None and row["verbatim_span"] == "Legacy quote"
            assert row["span_start"] is None and row["span_end"] is None
            assert db.scalar("PRAGMA user_version") == SQLITE_SCHEMA_VERSION
        finally:
            db.close()


def test_source_fence_survives_database_restart(tmp_path: Path, cfg):
    path = tmp_path / "restart.mind"
    for attempt in range(3):
        db = MindDB(path, dim=384)
        store = FrameStore(db, embedder=MockEmbedder(dim=384), chunking=cfg.chunking)
        try:
            if attempt == 0:
                retract_source(store, "doc:before-receipt")
            with pytest.raises(SourceRetractedError):
                ingest_source_event(
                    SourceEvent(
                        event_id=f"new-{attempt}",
                        source_ref="doc:before-receipt",
                        content="No resurrection",
                        force_reassert=True,
                    ),
                    store=store,
                    cfg=cfg,
                )
            assert db.scalar("SELECT COUNT(*) FROM memory_frames") == 0
        finally:
            db.close()
