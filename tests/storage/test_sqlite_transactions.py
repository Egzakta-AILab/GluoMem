"""SQLite BEGIN IMMEDIATE, nested SAVEPOINT, PG pool health-check, and worker heartbeat tests."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg_pool
import pytest

from gluomem.config.app_config import AppConfig
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.llm.fake import FakeExtractors
from gluomem.llm.outputs import ExtractedClaimSpec
from gluomem.service import worker as worker_module
from gluomem.service.jobs import JobQueue, LeaseLostError
from gluomem.service.worker import MemoryWorker
from gluomem.storage.db import MindDB
from gluomem.storage.postgres_backend import PostgresConnectionPool
from gluomem.storage.sqlite_backend import SqliteBackend


def test_sqlite_transaction_uses_autocommit_and_begin_immediate(tmp_path: Path) -> None:
    backend = SqliteBackend(tmp_path / "tx_trace.mind", dim=16)
    try:
        assert backend.conn.isolation_level is None
        traced: list[str] = []
        backend.conn.set_trace_callback(traced.append)

        with backend.transaction():
            assert backend.in_transaction is True
            backend.fetchone("SELECT 1")
            backend.execute("INSERT INTO meta(key, value) VALUES (?, ?)", ("k1", "v1"))

        backend.conn.set_trace_callback(None)
        assert backend.in_transaction is False
        assert backend.scalar("SELECT value FROM meta WHERE key = ?", ("k1",)) == "v1"

        begin_idx = next(i for i, s in enumerate(traced) if s.strip().upper() == "BEGIN IMMEDIATE")
        select_idx = next(i for i, s in enumerate(traced) if s.strip().upper() == "SELECT 1")
        commit_idx = next(i for i, s in enumerate(traced) if s.strip().upper() == "COMMIT")
        assert begin_idx < select_idx < commit_idx
    finally:
        backend.close()


def test_sqlite_nested_savepoint_partial_rollback_preserves_outer_writes(tmp_path: Path) -> None:
    backend = SqliteBackend(tmp_path / "nested_sp.mind", dim=16)
    try:
        with backend.transaction():
            backend.execute("INSERT INTO meta(key, value) VALUES (?, ?)", ("outer_before", "ok"))
            with pytest.raises(RuntimeError, match="inner boom"):
                with backend.transaction():
                    backend.execute(
                        "INSERT INTO meta(key, value) VALUES (?, ?)", ("inner_rolled_back", "bad")
                    )
                    with pytest.raises(ValueError, match="deep boom"):
                        with backend.transaction():
                            backend.execute(
                                "INSERT INTO meta(key, value) VALUES (?, ?)",
                                ("deep_rolled_back", "worse"),
                            )
                            raise ValueError("deep boom")
                    assert (
                        backend.scalar(
                            "SELECT value FROM meta WHERE key = ?", ("deep_rolled_back",)
                        )
                        is None
                    )
                    assert (
                        backend.scalar(
                            "SELECT value FROM meta WHERE key = ?", ("inner_rolled_back",)
                        )
                        == "bad"
                    )
                    raise RuntimeError("inner boom")

            backend.execute("INSERT INTO meta(key, value) VALUES (?, ?)", ("outer_after", "ok"))

        assert backend.in_transaction is False
        assert backend.scalar("SELECT value FROM meta WHERE key = ?", ("outer_before",)) == "ok"
        assert backend.scalar("SELECT value FROM meta WHERE key = ?", ("outer_after",)) == "ok"
        assert (
            backend.scalar("SELECT value FROM meta WHERE key = ?", ("inner_rolled_back",)) is None
        )
        assert backend.scalar("SELECT value FROM meta WHERE key = ?", ("deep_rolled_back",)) is None
    finally:
        backend.close()


def test_sqlite_nested_savepoint_uncaught_exception_rolls_back_everything(tmp_path: Path) -> None:
    backend = SqliteBackend(tmp_path / "nested_uncaught.mind", dim=16)
    try:
        with pytest.raises(RuntimeError, match="abort all"):
            with backend.transaction():
                backend.execute("INSERT INTO meta(key, value) VALUES (?, ?)", ("outer", "1"))
                with backend.transaction():
                    backend.execute("INSERT INTO meta(key, value) VALUES (?, ?)", ("inner", "2"))
                    raise RuntimeError("abort all")

        assert backend.in_transaction is False
        assert backend.scalar("SELECT COUNT(*) FROM meta") == 0
    finally:
        backend.close()


def test_sqlite_begin_immediate_avoids_concurrent_read_to_write_deadlock(tmp_path: Path) -> None:
    path = tmp_path / "concurrent.mind"
    init_backend = SqliteBackend(path, dim=16)
    init_backend.execute("INSERT INTO meta(key, value) VALUES (?, ?)", ("counter", "0"))
    init_backend.close()

    barrier = threading.Barrier(2)

    def read_modify_write(worker_idx: int) -> None:
        backend = SqliteBackend(path, dim=16)
        try:
            barrier.wait(timeout=5)
            for step in range(5):
                with backend.transaction():
                    current = int(
                        backend.scalar("SELECT value FROM meta WHERE key = ?", ("counter",))
                    )
                    time.sleep(0.01)
                    backend.execute(
                        "UPDATE meta SET value = ? WHERE key = ?",
                        (str(current + 1), "counter"),
                    )
                    backend.execute(
                        "INSERT INTO meta(key, value) VALUES (?, ?)",
                        (f"w{worker_idx}_{step}", "done"),
                    )
        finally:
            backend.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(read_modify_write, idx) for idx in range(2)]
        for fut in futures:
            fut.result(timeout=15)

    verify = SqliteBackend(path, dim=16)
    try:
        assert int(verify.scalar("SELECT value FROM meta WHERE key = ?", ("counter",))) == 10
    finally:
        verify.close()


def test_postgres_connection_pool_passes_check_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class SpyConnectionPool:
        @staticmethod
        def check_connection(conn: Any) -> None:
            del conn

        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def open(self, *, wait: bool = True) -> None:
            del wait

        def close(self) -> None:
            pass

    monkeypatch.setattr(psycopg_pool, "ConnectionPool", SpyConnectionPool)

    pool = PostgresConnectionPool(
        "postgresql://localhost/test",
        dim=16,
        postgres_schema="gluomem",
        open_pool=False,
        verify_schema=False,
    )
    assert captured["check"] is SpyConnectionPool.check_connection
    pool.close()


def test_worker_heartbeat_reuses_pool_and_survives_single_transient_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "hb_resilience.mind"
    db = MindDB(db_path, dim=16)
    cfg = AppConfig().with_overrides({"storage.vector_dim": 16, "embedding.model": "mock"})
    store = FrameStore(db, embedder=MockEmbedder(dim=16))

    entered = threading.Event()
    release = threading.Event()

    class SlowExtractors(FakeExtractors):
        def extract_event_claims(
            self, source_text: str, *, reference_date: datetime | None = None
        ) -> list[ExtractedClaimSpec]:
            entered.set()
            assert release.wait(5)
            return super().extract_event_claims(source_text, reference_date=reference_date)

    queue = JobQueue(db.backend)
    job = queue.enqueue(
        dedup_key="hb-transient",
        payload={
            "event_id": "hb-transient",
            "source_ref": "doc:hb",
            "content": "Heartbeat survived transient error.",
        },
    )

    worker = MemoryWorker(
        db,
        store,
        cfg=cfg,
        extractors=SlowExtractors(banner=False),
        worker_id="hb-worker",
        lease_seconds=0.9,
    )

    real_tick = worker._heartbeat_tick
    ticks = 0

    def flaky_tick(hb_backend, j):
        nonlocal ticks
        ticks += 1
        if ticks == 1:
            raise sqlite3.OperationalError("transient database hiccup")
        return real_tick(hb_backend, j)

    monkeypatch.setattr(worker, "_heartbeat_tick", flaky_tick)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker.run_once)
        try:
            assert entered.wait(5)
            deadline = time.monotonic() + 5.0
            while ticks < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            assert ticks >= 2
        finally:
            release.set()
        completed = future.result(timeout=5)

    assert completed is not None
    assert completed.id == job.id
    assert completed.status == "succeeded"
    assert len(store.all_frames()) == 1
    db.close()


def test_worker_heartbeat_uses_injected_pool_without_unpooled_minddb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = MindDB(tmp_path / "hb_pool.mind", dim=16)
    cfg = AppConfig().with_overrides({"storage.vector_dim": 16, "embedding.model": "mock"})
    store = FrameStore(db, embedder=MockEmbedder(dim=16))

    borrow_count = 0

    class StubPool:
        dsn = "postgresql://localhost/test"
        dim = 16
        postgres_schema = "gluomem"

        @contextmanager
        def connection(self):
            nonlocal borrow_count
            borrow_count += 1
            yield object()

    class StubPgBackend:
        def __init__(self, dsn, *, dim, postgres_schema, conn, verify_schema, owns_connection):
            assert verify_schema is False
            assert owns_connection is False
            self.dsn = dsn
            self.dim = dim
            self.postgres_schema = postgres_schema
            self.conn = conn

    worker = MemoryWorker(
        db,
        store,
        cfg=cfg,
        worker_id="pooled-worker",
        lease_seconds=0.3,
        pool=StubPool(),  # type: ignore[arg-type]
    )

    tick_done = threading.Event()
    monkeypatch.setattr(worker_module, "PostgresBackend", StubPgBackend)
    monkeypatch.setattr(
        worker_module,
        "MindDB",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not open unpooled MindDB")),
    )
    monkeypatch.setattr(worker, "_heartbeat_tick", lambda hb_backend, j: tick_done.set())

    job = worker.queue.enqueue(job_type="noop", dedup_key="pooled-hb")
    leased = worker.queue.lease_next("pooled-worker", lease_seconds=0.3)
    assert leased is not None and leased.id == job.id

    with worker._lease_heartbeat(leased):
        assert tick_done.wait(3)

    assert borrow_count >= 1
    db.close()


def test_worker_heartbeat_fails_immediately_when_lease_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = MindDB(tmp_path / "hb_lost.mind", dim=16)
    cfg = AppConfig().with_overrides({"storage.vector_dim": 16, "embedding.model": "mock"})
    store = FrameStore(db, embedder=MockEmbedder(dim=16))

    worker = MemoryWorker(
        db,
        store,
        cfg=cfg,
        worker_id="lost-worker",
        lease_seconds=0.3,
    )
    job = worker.queue.enqueue(job_type="noop", dedup_key="lost-hb")
    leased = worker.queue.lease_next("lost-worker", lease_seconds=0.3)
    assert leased is not None and leased.id == job.id

    tick_called = threading.Event()

    def lose_lease(hb_backend, j):
        del hb_backend
        tick_called.set()
        raise LeaseLostError(f"job {j.id} lost")

    monkeypatch.setattr(worker, "_heartbeat_tick", lose_lease)

    with pytest.raises(LeaseLostError):
        with worker._lease_heartbeat(leased):
            assert tick_called.wait(3)
    db.close()
