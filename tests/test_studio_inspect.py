"""Tests for /v1/inspect/* scale endpoints, 100+ episode seeder, and Studio BFF."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from gluomem.config.app_config import AppConfig
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope
from gluomem.studio.demo_seed import seed_demo_mind
from gluomem.studio.server import create_studio_app


def _make_studio_client(tmp_path: Path, *, read_only: bool = False) -> tuple[TestClient, MindDB]:
    db_path = seed_demo_mind(tmp_path / "demo.mind")
    cfg = AppConfig()
    scope = MemoryScope("egzakta", "mikhail", "personal")
    db = MindDB(db_path, dim=cfg.storage.vector_dim)
    store = FrameStore(
        db,
        embedder=MockEmbedder(dim=cfg.storage.vector_dim),
        chunking=cfg.chunking,
        scope=scope,
        lifecycle=cfg.lifecycle,
    )
    app = create_studio_app(
        db=db,
        store=store,
        cfg=cfg,
        default_scope=scope,
        read_only=read_only,
    )
    return TestClient(app), db


def test_studio_overview_scopes_pagination_and_streams(tmp_path: Path) -> None:
    client, db = _make_studio_client(tmp_path)
    try:
        meta = client.get("/studio-api/meta")
        assert meta.status_code == 200
        assert meta.json()["mode"] == "local"

        scopes = client.get("/studio-api/inspect/scopes")
        assert scopes.status_code == 200
        assert len(scopes.json()["scopes"]) == 2

        ov = client.get("/studio-api/inspect/overview")
        assert ov.status_code == 200
        body = ov.json()
        assert body["frames"]["total"] >= 100
        assert body["frames"]["conflicts"] >= 4
        assert body["frames"]["quarantined"] >= 2
        assert body["kg"]["active_entities"] >= 30
        assert body["kg"]["retired_relations"] >= 5
        assert body["kg"]["pending_cognify"] >= 1
        assert body["tombstones_count"] >= 3
        assert body["sources"]["retractions"] >= 2
        assert body["procedures"]["total"] >= 5
        assert len(body["kg"]["top_entities"]) >= 3

        # Verify offset pagination moves forward cleanly without repeating page 1!
        p1 = client.get("/studio-api/inspect/streams/frames?limit=25&group_by=gop").json()
        assert p1["total_count"] >= 100
        assert len(p1["items"]) == 25
        assert p1["next_offset"] == 25
        assert p1["groups"] is not None and len(p1["groups"]) >= 6

        p2 = client.get(
            f"/studio-api/inspect/streams/frames?limit=25&offset={p1['next_offset']}"
        ).json()
        p1_ids = {f["id"] for f in p1["items"]}
        p2_ids = {f["id"] for f in p2["items"]}
        assert p1_ids.isdisjoint(p2_ids)

        # Verify strict scope isolation on secondary scope.
        other_ov = client.get(
            "/studio-api/inspect/overview",
            headers={
                "X-GluoMem-Tenant": "egzakta",
                "X-GluoMem-Principal": "ana",
                "X-GluoMem-Namespace": "workspace",
            },
        )
        assert other_ov.status_code == 200
        assert other_ov.json()["frames"]["total"] == 6
        assert other_ov.json()["frames"]["conflicts"] == 0
    finally:
        db.close()


def test_studio_graph_timeline_backlinks_and_source_detail(tmp_path: Path) -> None:
    client, db = _make_studio_client(tmp_path)
    try:
        # Whole-scope bitemporal graph endpoint.
        g_live = client.get("/studio-api/inspect/graph?limit=80").json()
        assert g_live["total_entities"] >= 34
        assert len(g_live["nodes"]) >= 34
        assert len(g_live["edges"]) >= 45
        assert any(not e["active_at_view"] for e in g_live["edges"])
        assert len(g_live["checkpoints"]) >= 6

        # As-Of time-travel flips retired edges back to active.
        g_past = client.get(
            "/studio-api/inspect/graph?limit=80&as_of=2026-09-20T12:00:00"
        ).json()
        live_active = {e["id"] for e in g_live["edges"] if e["active_at_view"]}
        past_active = {e["id"] for e in g_past["edges"] if e["active_at_view"]}
        assert live_active != past_active

        # Timeline buckets span 4 months cleanly.
        tl = client.get("/studio-api/inspect/timeline?bucket=week").json()
        assert tl["total_frames"] >= 100
        assert len(tl["buckets"]) >= 12
        assert sum(b["b_count"] for b in tl["buckets"]) >= 9

        # Entity backlinks dossier.
        pg18 = next(n for n in g_live["nodes"] if n["name"] == "PostgreSQL 18")
        bl = client.get(f"/studio-api/inspect/entities/{pg18['id']}/backlinks").json()
        assert bl["entity"]["name"] == "PostgreSQL 18"
        assert bl["total_linked_frames"] >= 6
        assert len(bl["relations"]) >= 4

        # Source detail returns turns + extracted frames.
        events = client.get(
            "/studio-api/inspect/streams/events?q=2026-11-12&limit=20"
        ).json()["items"]
        nov12 = next(e for e in events if e["source_ref"] == "chat/session-2026-11-12")
        sd = client.get(f"/studio-api/inspect/sources/{nov12['id']}").json()
        assert len(sd["turns"]) == 3
        assert len(sd["frames"]) >= 2
    finally:
        db.close()


def test_studio_recall_trace_blast_radius_and_read_only(tmp_path: Path) -> None:
    client, db = _make_studio_client(tmp_path, read_only=True)
    try:
        tr = client.post(
            "/studio-api/inspect/recall:trace",
            json={"query": "staging PostgreSQL port 5433", "k": 8, "profile": "balanced"},
        )
        assert tr.status_code == 200
        trace_body = tr.json()
        assert len(trace_body["candidates"]) >= 1
        assert all(c["frame"]["trust"] != "quarantined" for c in trace_body["candidates"])

        b_frame = next(
            f
            for f in client.get("/studio-api/inspect/streams/frames?limit=120").json()["items"]
            if f["frame_type"] == "B"
        )
        br = client.post(
            "/studio-api/inspect/blast-radius",
            json={"action": "forget", "frame_id": b_frame["id"]},
        )
        assert br.status_code == 200
        assert len(br.json()["affected_frames"]) >= 1

        del_resp = client.delete(f"/studio-api/memories/{b_frame['id']}")
        assert del_resp.status_code == 403
    finally:
        db.close()
