"""Tests for Dockerfile extras, reranker wiring/caching, and SQLite thread-local pooling."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient

from gluomem import cli as cli_module
from gluomem.client import sdk as sdk_module
from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import AppConfig, load_config, reranker_calibration_id
from gluomem.embedding import reranker as reranker_module
from gluomem.embedding.providers import MiniLMEmbedder, MockEmbedder
from gluomem.embedding.reranker import StubReranker
from gluomem.frames.store import FrameStore
from gluomem.service import app as app_module
from gluomem.service.app import create_app
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope

_REPO_ROOT = Path(__file__).resolve().parents[2]

HEADERS = {
    "Authorization": "Bearer secret",
    "X-GluoMem-Tenant": "egzakta",
    "X-GluoMem-Principal": "alice",
    "X-GluoMem-Namespace": "default",
}


class _ReversingRecordingReranker:
    """Reranker double that records calls and reverses candidate order with positive logits."""

    def __init__(self, *, score_offset: float = 1.0) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self._offset = score_offset

    def score(self, query: str, docs: list[str]) -> list[float]:
        self.calls.append((query, list(docs)))
        return [self._offset + float(i) for i in range(len(docs))]


def _rerank_abstain_cfg(base: AppConfig | None = None, *, threshold: float = 0.0) -> AppConfig:
    cfg = base if base is not None else load_config()
    return cfg.with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
            "write.extraction_backend": "fake",
            "search.rerank.enabled": True,
            "search.abstain.enabled": True,
            "search.abstain.score": "rerank",
            "search.abstain.threshold": threshold,
            "search.abstain.calibration": reranker_calibration_id(cfg),
        }
    )


def test_dockerfile_uv_sync_includes_all_required_extras() -> None:
    dockerfile = (_REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    sync_lines = [line.strip() for line in dockerfile.splitlines() if "uv sync" in line]
    assert len(sync_lines) == 1
    sync_cmd = sync_lines[0]
    for extra in ("embeddings", "postgres", "service", "llm"):
        assert f"--extra {extra}" in sync_cmd


def test_create_app_reranker_reorders_hits_and_supports_rerank_abstention(
    tmp_path: Path,
) -> None:
    cfg = _rerank_abstain_cfg(threshold=0.5)
    db = MindDB(tmp_path / "service-rerank.mind", dim=16)
    try:
        store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking)
        reranker = _ReversingRecordingReranker(score_offset=1.0)
        app = create_app(db, store, cfg=cfg, service_key="secret", reranker=reranker)
        with TestClient(app) as client:
            for idx, text in (
                (1, "Orion gateway uses port 8080 for metrics telemetry."),
                (2, "Orion gateway uses port 9090 for health probes."),
            ):
                res = client.post(
                    "/v1/events",
                    headers=HEADERS,
                    json={
                        "event_id": f"ev-{idx}",
                        "source_type": "explicit_memory",
                        "source_ref": f"doc:{idx}",
                        "content": text,
                        "kind": "fact",
                    },
                )
                assert res.status_code == 200

            recall = client.post(
                "/v1/memories:recall",
                headers=HEADERS,
                json={"query": "Orion gateway port", "k": 5},
            )
            assert recall.status_code == 200
            body = recall.json()
            assert body["abstained"] is False
            assert body["abstention"]["score"] == "rerank"
            assert body["abstention"]["reason"] == "sufficient"
            assert len(reranker.calls) == 1
            query_seen, docs_seen = reranker.calls[0]
            assert query_seen == "Orion gateway port"
            assert len(docs_seen) == 2

            hits = body["hits"]
            assert len(hits) == 2
            # Reversing reranker assigns higher logit to the last candidate in fusion order.
            assert hits[0]["frame"]["content"] == docs_seen[-1]
            assert hits[1]["frame"]["content"] == docs_seen[0]
            assert hits[0]["rerank"] == pytest.approx(2.0)
            assert hits[1]["rerank"] == pytest.approx(1.0)
            assert hits[0]["final"] == pytest.approx(2.0)

        # Below-threshold rerank logits trigger rerank-scale abstention without ValueError.
        abstaining_app = create_app(
            db,
            store,
            cfg=cfg,
            service_key="secret",
            reranker=StubReranker(logit=-2.5),
        )
        with TestClient(abstaining_app) as client:
            recall = client.post(
                "/v1/memories:recall",
                headers=HEADERS,
                json={"query": "Orion gateway port", "k": 5},
            )
            assert recall.status_code == 200
            body = recall.json()
            assert body["abstained"] is True
            assert body["hits"] == []
            assert body["abstention"]["score"] == "rerank"
            assert body["abstention"]["reason"] == "below_threshold"
            assert body["abstention"]["top_score"] == pytest.approx(-2.5)
    finally:
        db.close()


def test_create_app_caches_factory_reranker_once_and_skips_when_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = MindDB(tmp_path / "factory.mind", dim=384)
    try:
        real_embedder = MiniLMEmbedder("sentence-transformers/all-MiniLM-L6-v2", dim=384)
        store = FrameStore(db, embedder=real_embedder)
        built: list[AppConfig] = []
        sentinel_reranker = StubReranker(logit=3.0)

        def fake_make_reranker(c: AppConfig) -> StubReranker:
            built.append(c)
            return sentinel_reranker

        monkeypatch.setattr(app_module, "make_reranker", fake_make_reranker)

        enabled_cfg = load_config().with_overrides({"search.rerank.enabled": True})
        app = create_app(db, store, cfg=enabled_cfg, service_key="secret")
        assert len(built) == 1
        with TestClient(app) as client:
            assert client.get("/healthz").status_code == 200
            assert client.get("/v1/status", headers=HEADERS).status_code == 200
            assert client.get("/v1/status", headers=HEADERS).status_code == 200
        # Factory was invoked once at app creation, not per request.
        assert len(built) == 1

        built.clear()
        disabled_cfg = load_config().with_overrides({"search.rerank.enabled": False})
        create_app(db, store, cfg=disabled_cfg, service_key="secret")
        assert built == []
    finally:
        db.close()


def test_embedded_client_open_wires_reranker_and_populates_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _rerank_abstain_cfg(threshold=0.5)
    scope = MemoryScope("egzakta", "alice", "sdk")
    recording = _ReversingRecordingReranker(score_offset=2.0)

    with EmbeddedMemoryClient.open(
        tmp_path / "embedded-explicit.mind",
        cfg=cfg,
        default_scope=scope,
        reranker=recording,
    ) as client:
        client.ingest_event(
            event_id="e1",
            source_type="explicit_memory",
            source_ref="notes:1",
            content="Valkey cache listens on port 6379.",
            kind="fact",
        )
        client.ingest_event(
            event_id="e2",
            source_type="explicit_memory",
            source_ref="notes:2",
            content="Valkey cache replica listens on port 6380.",
            kind="fact",
        )
        res = client.recall("Valkey cache port", k=5)
        assert res.abstained is False
        assert res.abstention["score"] == "rerank"
        assert len(recording.calls) == 1
        _, docs_seen = recording.calls[0]
        assert len(res.hits) == 2
        assert res.hits[0].frame.content == docs_seen[-1]
        assert res.hits[0].rerank == pytest.approx(3.0)
        assert res.hits[1].rerank == pytest.approx(2.0)

    # Also verify EmbeddedMemoryClient.open calls make_reranker when abstain.score='rerank'
    # and skips make_reranker when search.rerank.enabled=False.
    factory_calls: list[AppConfig] = []
    factory_reranker = _ReversingRecordingReranker(score_offset=4.0)

    def spy_make_reranker(c: AppConfig) -> _ReversingRecordingReranker:
        factory_calls.append(c)
        return factory_reranker

    monkeypatch.setattr(sdk_module, "make_reranker", spy_make_reranker)

    with EmbeddedMemoryClient.open(
        tmp_path / "embedded-factory.mind",
        cfg=cfg,
        default_scope=scope,
    ) as client:
        assert len(factory_calls) == 1
        client.ingest_event(
            event_id="e3",
            source_type="explicit_memory",
            source_ref="notes:3",
            content="Postgres primary runs version 18.",
            kind="fact",
        )
        res = client.recall("Postgres primary", k=5)
        assert res.abstained is False
        assert len(res.hits) == 1
        assert res.hits[0].rerank == pytest.approx(4.0)

    factory_calls.clear()
    disabled_cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
            "write.extraction_backend": "fake",
            "search.rerank.enabled": False,
        }
    )
    with EmbeddedMemoryClient.open(
        tmp_path / "embedded-disabled.mind",
        cfg=disabled_cfg,
        default_scope=scope,
    ) as client:
        assert factory_calls == []
        assert client._reranker is None


def test_sqlite_service_caches_thread_local_connections_and_closes_on_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
            "write.extraction_backend": "fake",
            "search.rerank.enabled": False,
        }
    )
    db = MindDB(tmp_path / "concurrent.mind", dim=16)
    try:
        store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking)

        opened_ids: list[int] = []
        closed_ids: list[int] = []
        orig_init = MindDB.__init__
        orig_close = MindDB.close

        def spy_init(self: MindDB, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            opened_ids.append(id(self))

        def spy_close(self: MindDB) -> None:
            closed_ids.append(id(self))
            orig_close(self)

        monkeypatch.setattr(MindDB, "__init__", spy_init)
        monkeypatch.setattr(MindDB, "close", spy_close)

        app = create_app(db, store, cfg=cfg, service_key="secret")
        with TestClient(app) as client:
            # Concurrent writes and recalls across multiple threads.
            def write_event(i: int) -> int:
                resp = client.post(
                    "/v1/events",
                    headers=HEADERS,
                    json={
                        "event_id": f"conc-{i}",
                        "source_type": "explicit_memory",
                        "source_ref": f"src:{i}",
                        "content": f"Service worker alpha node {i} runs on shard {i}.",
                        "kind": "fact",
                    },
                )
                return resp.status_code

            def recall_query(i: int) -> int:
                resp = client.post(
                    "/v1/memories:recall",
                    headers=HEADERS,
                    json={"query": f"Service worker alpha node {i}", "k": 5},
                )
                return resp.status_code

            with ThreadPoolExecutor(max_workers=4) as pool:
                write_statuses = list(pool.map(write_event, range(12)))
                recall_statuses = list(pool.map(recall_query, range(20)))

            assert write_statuses == [200] * 12
            assert recall_statuses == [200] * 20

            # 32 requests were served using cached thread-local connections (far fewer than 32).
            assert 1 <= len(opened_ids) < 32
            assert closed_ids == []

            # Verify all 12 events are persisted and readable.
            listed = client.get("/v1/memories", headers=HEADERS, params={"limit": 50}).json()
            assert len(listed["active_frames"]) == 12

        # Lifespan shutdown must close every opened thread-local MindDB handle.
        assert set(opened_ids) == set(closed_ids)
    finally:
        db.close()


def test_cli_serve_wires_reranker_only_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[Any] = []
    reranker_calls: list[AppConfig] = []
    sentinel = StubReranker(logit=1.5)

    def spy_make_reranker(c: AppConfig) -> StubReranker:
        reranker_calls.append(c)
        return sentinel

    def spy_create_app(*args: Any, **kwargs: Any) -> Any:
        captured.append(kwargs.get("reranker"))
        return object()

    monkeypatch.setattr(reranker_module, "make_reranker", spy_make_reranker)
    monkeypatch.setattr(app_module, "create_app", spy_create_app)
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)

    base_args = {
        "db": str(tmp_path / "serve.mind"),
        "host": "127.0.0.1",
        "port": 8080,
        "service_key_file": None,
        "max_pending_per_scope": 50,
    }
    monkeypatch.setenv("GLUOMEM_SERVICE_KEY", "secret")

    rc_on = cli_module._cmd_serve(
        argparse.Namespace(
            **base_args,
            override=[
                ("components.allow_fake", True),
                ("embedding.model", "mock"),
                ("models.mock.dim", 16),
                ("storage.vector_dim", 16),
                ("write.extraction_backend", "fake"),
                ("search.rerank.enabled", True),
            ],
        )
    )
    assert rc_on == 0
    assert len(reranker_calls) == 1
    assert captured[-1] is sentinel

    reranker_calls.clear()
    rc_off = cli_module._cmd_serve(
        argparse.Namespace(
            **base_args,
            override=[
                ("components.allow_fake", True),
                ("embedding.model", "mock"),
                ("models.mock.dim", 16),
                ("storage.vector_dim", 16),
                ("write.extraction_backend", "fake"),
                ("search.rerank.enabled", False),
            ],
        )
    )
    assert rc_off == 0
    assert reranker_calls == []
    assert captured[-1] is None
