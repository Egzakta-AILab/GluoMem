"""Both SDK transports exercise the same complete HTTP lifecycle."""

import asyncio
import inspect
import json
import subprocess
import sys
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from gluomem.client.sdk import (
    AsyncGluoMemClient,
    EmbeddedMemoryClient,
    GluoMemApiError,
    GluoMemClient,
)
from gluomem.config.app_config import AppConfig
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.llm import ExtractedClaimSpec, FakeExtractors
from gluomem.search.sources import format_source_evidence
from gluomem.service.app import create_app
from gluomem.service.worker import MemoryWorker
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope


class _SyncASGITransport(httpx.BaseTransport):
    def __init__(self, app: Any) -> None:
        self.transport = httpx.ASGITransport(app=app)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def send():
            response = await self.transport.handle_async_request(request)
            content = await response.aread()
            await response.aclose()
            return httpx.Response(response.status_code, headers=response.headers, content=content)

        return asyncio.run(send())


class _Calls:
    def __init__(self, client: Any) -> None:
        self.client = client

    def __getattr__(self, name: str):
        def call(*args: Any, **kwargs: Any):
            result = getattr(self.client, name)(*args, **kwargs)
            if inspect.isawaitable(result):

                async def await_result():
                    return await result

                return asyncio.run(await_result())
            return result

        return call


@pytest.fixture(params=["sync", "async", "embedded"])
def sdk(request: pytest.FixtureRequest, mind_db: MindDB, frame_store: FrameStore, cfg: AppConfig):
    if request.param == "embedded":
        with EmbeddedMemoryClient(
            mind_db, frame_store, cfg=cfg, default_scope=frame_store.scope
        ) as embedded:
            yield _Calls(embedded)
        return
    app = create_app(mind_db, frame_store, cfg=cfg, service_key="secret")
    with TestClient(app):
        if request.param == "sync":
            client = GluoMemClient(
                service_key="secret",
                default_scope=frame_store.scope,
                transport=_SyncASGITransport(app),
            )
        else:
            client = AsyncGluoMemClient(
                service_key="secret",
                default_scope=frame_store.scope,
                transport=httpx.ASGITransport(app=app),
            )
        try:
            yield _Calls(client)
        finally:
            if isinstance(client, GluoMemClient):
                client.close()
            else:
                asyncio.run(client.aclose())


def test_recall_source_is_bound_to_current_scoped_witness(sdk: Any, mind_db: MindDB) -> None:
    quote = "The indigo lantern ships next month."
    original = sdk.ingest_event(
        event_id="lantern",
        source_ref="session:shipping",
        kind="decision",
        event_time="2026-07-04",
        messages=[
            {
                "message_id": "m1",
                "role": "user",
                "participant_id": "ren",
                "content": f"  {quote} ",
                "timestamp": "2026-06-03T10:30:00+02:00",
            },
            {"message_id": "m2", "role": "assistant", "content": "Other speaker's note."},
        ],
    )
    frame_id = original.frames[0].id

    def recall(**kwargs: Any):
        return sdk.recall("indigo lantern", **kwargs).hits

    default_hit = next(hit for hit in recall() if hit.frame.id == frame_id)
    assert default_hit.sources == []
    assert default_hit.frame.provenance[0].verbatim_span == quote
    hit = next(hit for hit in recall(include_sources=True) if hit.frame.id == frame_id)
    [source] = hit.sources
    assert hit.frame.event_time == "2026-07-04"
    assert (source.event_id, source.revision, source.message_id) == ("lantern", 1, "m1")
    assert (source.participant_id, source.message_role) == ("ren", "user")
    assert source.observed_at == "2026-06-03T10:30:00+02:00"
    assert (source.span_start, source.span_end) == (2, len(quote) + 2)
    assert source.verbatim_span == quote
    rendered = format_source_evidence(source, event_time=hit.frame.event_time)
    assert 'speaker "ren"' in rendered
    assert 'observed at "2026-06-03T10:30:00+02:00"' in rendered
    assert 'event date "2026-07-04" | event date precision day' in rendered
    assert "Other speaker's note" not in rendered
    assert recall(include_sources=True, scope=MemoryScope(principal_id="another")) == []

    # A durable source fence prevents evidence reads even if rows have not yet been scrubbed.
    mind_db.execute(
        "INSERT INTO source_retractions (tenant_id, principal_id, namespace, source_ref, "
        "retracted_at) VALUES (?, ?, ?, ?, ?)",
        (*MemoryScope().as_tuple(), "session:shipping", "2026-07-05T00:00:00"),
    )
    hit = next(hit for hit in recall(include_sources=True) if hit.frame.id == frame_id)
    assert hit.sources == []
    assert hit.frame.provenance == []
    mind_db.execute("DELETE FROM source_retractions WHERE source_ref = ?", ("session:shipping",))

    mind_db.execute(
        "UPDATE source_events SET payload_json = ? WHERE event_id = ?", ("{}", "lantern")
    )
    hit = next(hit for hit in recall(include_sources=True) if hit.frame.id == frame_id)
    assert hit.sources == []
    assert hit.frame.provenance == []
    assert "Other speaker's note" not in json.dumps(hit.model_dump())


def test_historical_drilldown_and_single_version_forget(sdk: Any) -> None:
    original = sdk.ingest_event(
        event_id="office-move",
        source_ref="office-chat",
        event_time="2024-01-03",
        source_type="chat_turn",
        async_mode=False,
        messages=[
            {
                "message_id": "address",
                "role": "user",
                "content": "My office is on Juniper Lane.",
                "timestamp": "2024-06-13",
            },
            {"message_id": "drink", "role": "user", "content": "I prefer jasmine tea."},
        ],
    )
    old = next(f for f in original.frames if "Juniper" in f.content)
    current = sdk.correct_memory(
        old.id, "My office is now on Oak Drive.", retain_history=True
    ).replacement_frame
    assert current.event_time is None
    assert "Juniper" not in sdk.expand_source(frame_id=current.id).model_dump_json()
    assert "Juniper" not in sdk.expand_source(source_ref="office-chat").rendered_text
    history = sdk.expand_source(frame_id=current.id, include_history=True)
    past = next(entry for entry in history.version_lineage if entry["id"] == old.id)
    assert past["sources"][0]["message_id"] == "address"
    assert "Juniper" in past["sources"][0]["verbatim_span"]
    assert "superseded" in history.rendered_text
    assert (
        "Juniper"
        not in sdk.expand_source(
            frame_id=current.id, include_history=True, token_budget=8
        ).model_dump_json()
    )

    sdk.forget_memory(old.id, version_only=True)
    assert (
        "Juniper"
        not in sdk.expand_source(frame_id=current.id, include_history=True).model_dump_json()
    )
    assert any(h.frame.id == current.id for h in sdk.recall("office Oak Drive").hits)
    tea = sdk.recall("jasmine tea", include_sources=True)
    assert any("jasmine" in source.verbatim_span for h in tea.hits for source in h.sources)
    sdk.retract_source("office-chat")
    assert all(
        source.source_ref != "office-chat"
        for h in sdk.recall("jasmine tea", include_sources=True).hits
        for source in h.sources
    )


@pytest.mark.parametrize(
    ("query", "evidence"),
    [
        ("Who booked the civic observatory?", "Amira reserved the civic observatory."),
        ("Which courier delivered the kiln?", "Robin's courier brought our kiln on Friday."),
    ],
)
def test_recall_finds_partial_match_source_alongside_an_exact_match(
    mind_db: MindDB, cfg: AppConfig, query: str, evidence: str
) -> None:
    class ExactTextEmbedder(MockEmbedder):
        def _vector(self, text: str) -> np.ndarray:
            # Keep semantic recall from masking a lexical lane miss.
            return np.full(self.dim, float(text == evidence), np.float32)

    cfg = cfg.with_overrides(
        {
            "search.lane_fetch_mult": 1,
            "search.kg_bridge_expansion": False,
            "search.fts_or_fill_partial_results": True,
        }
    )
    store = FrameStore(mind_db, embedder=ExactTextEmbedder(), chunking=cfg.chunking)
    with EmbeddedMemoryClient(mind_db, store, cfg=cfg, extractors=None) as client:
        for event_id, content in [
            ("answer", evidence),
            ("agenda", query),
            ("decoy-1", "Calendar reminder."),
            ("decoy-2", "A notice about lunch."),
        ]:
            client.ingest_event(event_id=event_id, source_ref=event_id, content=content)
        result = client.recall(query, k=3, include_sources=True)
    source_text = {
        source.event_id: source.verbatim_span for hit in result.hits for source in hit.sources
    }
    assert source_text["answer"] == evidence
    assert result.hits[0].sources[0].event_id == "agenda"


def test_source_lexical_recall_nominates_only_verified_eligible_frames(
    mind_db: MindDB, cfg: AppConfig
) -> None:
    claim = "Maintenance approved the replacement."
    passage = "The azurite gearbox should be replaced on Thursday."
    query = "azurite gearbox"

    class DecoyEmbedder(MockEmbedder):
        def _vector(self, text: str) -> np.ndarray:
            return np.full(self.dim, float(text == claim), np.float32)

    cfg = cfg.with_overrides({"search.lane_fetch_mult": 1, "search.kg_bridge_expansion": False})
    enabled = cfg.with_overrides({"search.source_lexical_enabled": True})
    store = FrameStore(mind_db, embedder=DecoyEmbedder(), chunking=cfg.chunking)
    extracts = FakeExtractors(
        event_claims=[
            [ExtractedClaimSpec(text=claim, kind="decision", verbatim_span=passage, message_id="m")]
        ],
        banner=False,
    )
    with EmbeddedMemoryClient(mind_db, store, cfg=cfg, extractors=extracts) as writer:
        target = writer.ingest_event(
            event_id="shop",
            source_ref="maintenance",
            source_type="chat_turn",
            event_time="2025-01-09",
            messages=[{"message_id": "m", "role": "user", "content": passage}],
        ).frames[0]
    with EmbeddedMemoryClient(mind_db, store, cfg=cfg, extractors=None) as baseline:
        baseline.ingest_event(event_id="decoy", source_ref="other", content="An unrelated notice.")
        assert target.id not in {h.frame.id for h in baseline.recall(query, k=1).hits}

    with EmbeddedMemoryClient(mind_db, store, cfg=enabled, extractors=None) as challenger:
        [hit] = challenger.recall(query, k=1, include_sources=True).hits
        assert hit.frame.id == target.id
        assert hit.sources[0].verbatim_span == passage
        assert challenger.recall(query, k=1, scope=MemoryScope(principal_id="another")).hits == []
        assert challenger.recall(query, k=1, since="2025-01-10").hits == []
        assert challenger.recall(query, k=1, kinds=["preference"]).hits == []

        # A tampered payload cannot nominate the frame, even with a stored quote.
        row = mind_db.fetchone(
            "SELECT payload_json FROM source_events WHERE event_id = ?", ("shop",)
        )
        assert row is not None
        mind_db.execute(
            "UPDATE source_events SET payload_json = '{}' WHERE event_id = ?", ("shop",)
        )
        assert target.id not in {h.frame.id for h in challenger.recall(query, k=1).hits}
        mind_db.execute(
            "UPDATE source_events SET payload_json = ? WHERE event_id = ?",
            (row["payload_json"], "shop"),
        )
        challenger.retract_source("maintenance")
        assert target.id not in {h.frame.id for h in challenger.recall(query, k=1).hits}


def test_sdk_full_lifecycle(
    sdk: Any, mind_db: MindDB, frame_store: FrameStore, cfg: AppConfig
) -> None:
    assert sdk.healthz() == sdk.readyz() == {"status": "ok"}
    assert sdk.status()["queue"]["pending"] == 0
    ingested = sdk.ingest_event(
        event_id="decision",
        source_ref="chat",
        content="We decided to use PostgreSQL 18 for GluoMem.",
        kind="decision",
    )
    original = ingested.frames[0]
    assert original.kind == "decision"
    candidate = sdk.ingest_event(
        event_id="candidate",
        source_ref="doc",
        source_type="document",
        content="Our HNSW m is 16.",
        require_review=True,
    ).frames[0]
    listed = sdk.list_memories(limit=1)
    assert listed.next_cursor == original.id
    assert sdk.list_memories(cursor=listed.next_cursor).review_queue[0].id == candidate.id
    assert sdk.review_memory(candidate.id, "accept").frame.status == "active"
    assert any(hit.frame.id == original.id for hit in sdk.recall("PostgreSQL GluoMem").hits)
    correction = sdk.correct_memory(original.id, "We decided to use PostgreSQL 18 with pgvector.")
    replacement = correction.replacement_frame
    assert replacement.supersedes == original.id
    assert [frame.id for frame in sdk.get_lineage(replacement.id)] == [original.id, replacement.id]
    job = sdk.enqueue_event(event_id="pending", source_ref="chat-2", content="I prefer dark mode.")
    worker = MemoryWorker(mind_db, frame_store, cfg=cfg)
    done = worker.run_once()
    assert done is not None and done.status == "succeeded"
    assert sdk.get_job(job.id).status == "succeeded"
    assert len(sdk.export_memories()["active_memories"]) == 3
    ep = sdk.ingest_event(
        event_id="ep-1",
        source_ref="chat-3",
        content="Yesterday a transient outage occurred.",
        kind="episode",
        created_at="2026-01-01T00:00:00",
    ).frames[0]
    assert ep.kind == "episode"
    swept = sdk.sweep_expired(now_iso="2027-01-01T00:00:00")
    assert swept.swept_frame_ids == [ep.id]
    sweep_job = sdk.enqueue_sweep_expired(
        now_iso="2027-01-02T00:00:00", dedup_key="sweep-2027-01-02"
    )
    assert sweep_job.job_type == "sweep_expired"
    done_sweep = worker.run_once()
    assert done_sweep is not None and done_sweep.id == sweep_job.id
    assert sdk.retract_source("doc").forgotten_frame_ids == [candidate.id]
    assert sdk.forget_memory(replacement.id).frame_id == replacement.id
    assert len(sdk.list_memories().active_frames) == 1
    with pytest.raises(GluoMemApiError) as error:
        sdk.get_lineage(99999)
    assert error.value.status_code == 404


def test_client_import_does_not_load_storage_or_server() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "importtime",
            "-c",
            "import sys, gluomem.client; "
            "assert not {'numpy', 'sqlite_vec', 'fastapi'} & sys.modules.keys()",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
