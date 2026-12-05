"""HTTP /v1/transcript:recall endpoint and SDK parity test."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from gluomem.client.sdk import AsyncGluoMemClient, GluoMemClient
from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.search.transcript_store import (
    DistilledObservationInput,
    TranscriptUnitInput,
    store_distilled_observations,
    upsert_transcript_units,
)
from gluomem.service.app import create_app
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope


class _SyncASGITransport(httpx.BaseTransport):
    def __init__(self, app: Any) -> None:
        self.transport = httpx.ASGITransport(app=app)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def send() -> httpx.Response:
            response = await self.transport.handle_async_request(request)
            content = await response.aread()
            await response.aclose()
            return httpx.Response(response.status_code, headers=response.headers, content=content)

        return asyncio.run(send())


def test_http_transcript_recall_endpoint_and_sdk(tmp_path):
    cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
            "write.extraction_backend": "fake",
            "write.source_first": True,
        }
    )
    db_path = tmp_path / "svc.db"
    scope = MemoryScope(tenant_id="t1", principal_id="u1", namespace="work")

    # Seed one source_event + v6 transcript unit + distilled observation
    db = MindDB(db_path, dim=16)
    try:
        ev_id = db.backend.insert_returning_id(
            "INSERT INTO source_events("
            "tenant_id, principal_id, namespace, event_id, revision, source_type, "
            "source_ref, payload_json, payload_hash"
            ") VALUES (?, ?, ?, 'e1', 1, 'chat_turn', 'chat/s1', ?, 'h1')",
            (*scope.as_tuple(), json.dumps({"content": "hello"})),
        )
        upsert_transcript_units(
            db.backend,
            [
                TranscriptUnitInput(
                    source_event_id=ev_id,
                    unit_ordinal=0,
                    content="[2026-06-01] Mira: We migrated billing to Postgres 17 yesterday.",
                    session_key="s1",
                    speaker="Mira",
                    is_user=True,
                )
            ],
            scope=scope,
        )
        store_distilled_observations(
            db.backend,
            [
                DistilledObservationInput(
                    session_key="s1",
                    fact="Mira migrated billing to Postgres 17 on 2026-05-31.",
                    event_date="2026-05-31",
                    session_date="2026-06-01",
                    source_event_ids=(ev_id,),
                    source_turn_ids=("D1:1",),
                )
            ],
            scope=scope,
            profile_entries={"db": ("Mira manages the Postgres 17 billing database.", [ev_id])},
        )
        store = FrameStore(db, MockEmbedder(dim=16))
        app = create_app(
            db,
            store,
            cfg=cfg,
            service_key="test-key",
        )
        sdk = GluoMemClient(
            base_url="http://testserver",
            service_key="test-key",
            default_scope=scope,
            transport=_SyncASGITransport(app),
        )
        try:
            resp = sdk.recall_dual_loop(
                "When did Mira migrate billing to Postgres 17?",
                max_bytes=2048,
            )
            assert "2026-05-31" in resp.packet
            assert "Postgres 17" in resp.packet
            assert resp.bytes_used <= 2048
            assert len(resp.unit_ids) == 1
            assert len(resp.observation_ids) == 1
            quote = "Мина доставља каталог у петак."
            sdk.ingest_event(
                event_id="catalog",
                source_ref="meeting/2",
                messages=[
                    {"message_id": "m2", "role": "user", "participant_id": "Мина", "content": quote}
                ],
            )
            sdk.ingest_event(
                event_id="catalog-update",
                source_ref="meeting/3",
                messages=[
                    {
                        "message_id": "m3",
                        "role": "user",
                        "participant_id": "Лука",
                        "content": "Нови каталог иде Јелени.",
                    }
                ],
            )

            async def read_native():
                async with AsyncGluoMemClient(
                    base_url="http://testserver",
                    service_key="test-key",
                    default_scope=scope,
                    transport=httpx.ASGITransport(app=app),
                ) as async_sdk:
                    first = await async_sdk.recall_dual_loop(
                        "каталог", max_bytes=2048, source_limit=1, include_candidates=True
                    )
                    second = await async_sdk.recall_dual_loop(
                        "каталог",
                        max_bytes=2048,
                        source_limit=1,
                        exclude_event_ids=[first.citations[0].event_id],
                    )
                    return first, second

            native, followup = asyncio.run(read_native())
            assert native.observation_ids == [] and native.unit_ids == []
            assert native.deferred_sources == 1
            assert len(native.candidates) == 2
            assert followup.citations[0].event_id != native.citations[0].event_id
            all_cites = [*native.citations, *followup.citations]
            cite = next(c for c in all_cites if c.event_id == "catalog")
            assert (cite.participant_id, cite.message_id, cite.source_ref) == (
                "Мина",
                "m2",
                "meeting/2",
            )
            src_packet = native.packet if cite in native.citations else followup.packet
            assert (
                src_packet[cite.packet_start : cite.packet_end]
                == quote[cite.span_start : cite.span_end]
            )
        finally:
            sdk.close()
    finally:
        db.close()
