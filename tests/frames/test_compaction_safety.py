"""Compaction erasure-fence safety and UTC ISO timestamp regression tests."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from gluomem.config.app_config import AppConfig
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames import compaction as compaction_module
from gluomem.frames.lifecycle import correct_memory, forget_memory
from gluomem.frames.sessions import end_session, get_or_create_session
from gluomem.frames.store import FrameStore
from gluomem.storage.db import MindDB

_UTC_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


def _index_counts(db: MindDB, frame_id: int) -> tuple[int, int, int]:
    fts = db.conn.execute(
        "SELECT COUNT(*) FROM memory_frames_fts WHERE rowid=?", (frame_id,)
    ).fetchone()[0]
    vec = db.conn.execute(
        "SELECT COUNT(*) FROM memory_frames_vec WHERE rowid=?", (frame_id,)
    ).fetchone()[0]
    chunks = db.conn.execute(
        "SELECT COUNT(*) FROM memory_frame_chunks WHERE frame_id=?", (frame_id,)
    ).fetchone()[0]
    return int(fts), int(vec), int(chunks)


def _make_store(tmp_path: Path) -> tuple[MindDB, FrameStore, AppConfig]:
    db = MindDB(tmp_path / "compaction_safety.mind", dim=32)
    store = FrameStore(db, embedder=MockEmbedder(dim=32))
    cfg = AppConfig().with_overrides(
        {
            "write.compaction.p_frame_trigger": 3,
            "write.compaction.keep_recent": 1,
        }
    )
    return db, store, cfg


def test_compact_does_not_resurrect_base_forgotten_during_prepare_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, store, cfg = _make_store(tmp_path)
    try:
        base = store.create_i_frame("gop-erase-base", "secret base credential")
        p_ids = [
            store.create_p_frame("gop-erase-base", f"secret delta {k}", base_id=base.id).id
            for k in range(4)
        ]

        real_prepare = store._prepare_index
        triggered = False

        def race_forget_base(text: str):
            nonlocal triggered
            prepared = real_prepare(text)
            if not triggered:
                triggered = True
                forget_memory(store, base.id)
            return prepared

        monkeypatch.setattr(store, "_prepare_index", race_forget_base)
        store.compact("gop-erase-base", cfg)

        assert triggered is True
        after_base = store.get_frame(base.id)
        assert after_base.status == "forgotten"
        assert after_base.content == "[forgotten]"
        assert _index_counts(db, base.id) == (0, 0, 0)
        assert db.fts.get_text(base.id) is None
        for pid in p_ids:
            after_p = store.get_frame(pid)
            assert after_p.status == "forgotten"
            assert after_p.content == "[forgotten]"
            assert _index_counts(db, pid) == (0, 0, 0)
        assert store.lineage(base.id) == []
    finally:
        db.close()


def test_compact_skips_gop_when_p_frame_forgotten_during_prepare_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, store, cfg = _make_store(tmp_path)
    try:
        base = store.create_i_frame("gop-erase-p", "base fact stays clean")
        p_ids = [
            store.create_p_frame("gop-erase-p", f"sensitive delta {k}", base_id=base.id).id
            for k in range(4)
        ]
        target_p = p_ids[0]

        real_prepare = store._prepare_index
        triggered = False

        def race_forget_p(text: str):
            nonlocal triggered
            prepared = real_prepare(text)
            if not triggered:
                triggered = True
                forget_memory(store, target_p)
            return prepared

        monkeypatch.setattr(store, "_prepare_index", race_forget_p)
        store.compact("gop-erase-p", cfg)

        assert triggered is True
        after_base = store.get_frame(base.id)
        assert after_base.status == "active"
        assert after_base.content == "base fact stays clean"
        assert "sensitive delta 0" not in after_base.content

        after_p = store.get_frame(target_p)
        assert after_p.status == "forgotten"
        assert after_p.content == "[forgotten]"
        assert _index_counts(db, target_p) == (0, 0, 0)
        assert store.lineage(base.id) == []
    finally:
        db.close()


def test_compact_skips_gop_when_base_corrected_during_prepare_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, store, cfg = _make_store(tmp_path)
    try:
        base = store.create_i_frame("gop-correct", "old base fact")
        for k in range(4):
            store.create_p_frame("gop-correct", f"old delta {k}", base_id=base.id)

        real_prepare = store._prepare_index
        triggered = False

        def race_correct(text: str):
            nonlocal triggered
            prepared = real_prepare(text)
            if not triggered:
                triggered = True
                correct_memory(store, base.id, "updated base fact")
            return prepared

        monkeypatch.setattr(store, "_prepare_index", race_correct)
        store.compact("gop-correct", cfg)

        assert triggered is True
        after_base = store.get_frame(base.id)
        assert after_base.status == "superseded"
        assert after_base.content == "[forgotten]"
        assert _index_counts(db, base.id) == (0, 0, 0)
    finally:
        db.close()


def test_compact_acquires_scope_generation_lock_inside_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db, store, cfg = _make_store(tmp_path)
    try:
        base = store.create_i_frame("gop-lock", "base fact")
        for k in range(4):
            store.create_p_frame("gop-lock", f"delta {k}", base_id=base.id)

        observed: list[bool] = []
        real_lock = compaction_module.lock_scope_generation

        def spy_lock(backend, scope):
            observed.append(backend.in_transaction)
            return real_lock(backend, scope)

        monkeypatch.setattr(compaction_module, "lock_scope_generation", spy_lock)
        store.compact("gop-lock", cfg)

        assert observed == [True]
        assert "delta 0" in store.get_frame(base.id).content
    finally:
        db.close()


def test_touch_frames_and_end_session_write_utc_iso_timestamps(tmp_path: Path) -> None:
    db = MindDB(tmp_path / "timestamps.mind", dim=32)
    store = FrameStore(db, embedder=MockEmbedder(dim=32))
    try:
        frame = store.create_i_frame("gop-ts", "timestamped fact")
        store.touch_frames([frame.id])
        touched = store.get_frame(frame.id)
        assert touched.access_count == 1
        assert _UTC_ISO_RE.match(touched.last_accessed), (
            f"unexpected format: {touched.last_accessed}"
        )
        assert "T" in touched.last_accessed and " " not in touched.last_accessed

        get_or_create_session(db, "gop-ts-backend", commit=True)
        end_session(db, "gop-ts-backend", summary="done")
        ended_backend = db.scalar(
            "SELECT ended_at FROM sessions WHERE gop_id = ?", ("gop-ts-backend",)
        )
        assert isinstance(ended_backend, str)
        assert _UTC_ISO_RE.match(ended_backend), f"unexpected format: {ended_backend}"

        get_or_create_session(db.conn, "gop-ts-conn", commit=True)
        end_session(db.conn, "gop-ts-conn", summary="done-conn")
        ended_conn = db.scalar("SELECT ended_at FROM sessions WHERE gop_id = ?", ("gop-ts-conn",))
        assert isinstance(ended_conn, str)
        assert _UTC_ISO_RE.match(ended_conn), f"unexpected format: {ended_conn}"
    finally:
        db.close()
