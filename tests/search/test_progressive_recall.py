"""Tests for Iteration B progressive, evidence-conditioned recall and citation clamping."""

from __future__ import annotations

import pytest

from gluomem.client.sdk import EmbeddedMemoryClient, GluoMemApiError
from gluomem.embedding.providers import MockEmbedder
from gluomem.harnesses.tools import MemoryToolPack
from gluomem.search.transcript_store import (
    TranscriptCitation,
    _clamp_packet_and_citations,
)


def test_progressive_recall_manifest_and_delta_fetch_without_duplicates(tmp_path, cfg):
    cfg = cfg.with_overrides({"write.source_first": True, "search.rerank.enabled": False})
    with EmbeddedMemoryClient.open(
        tmp_path / "progressive.mind",
        cfg=cfg,
        embedder=MockEmbedder(dim=16),
        reranker=None,
        extractors=None,
    ) as client:
        events = [
            (
                "handoff-1",
                "meeting/mon",
                "Ana",
                "2026-07-01T09:00:00Z",
                "Project Orion: Mila will send the draft to Ivan on Friday.",
            ),
            (
                "handoff-2",
                "chat/tue",
                "Marko",
                "2026-07-02T11:30:00Z",
                "Project Orion update: recipient changed to Jelena.",
            ),
            (
                "handoff-3",
                "email/wed",
                "Petar",
                "2026-07-03T15:00:00Z",
                "Project Orion archive: final delivery location is Atelier.",
            ),
        ]
        for eid, ref, speaker, ts, content in events:
            client.ingest_event(
                event_id=eid,
                source_ref=ref,
                messages=[
                    {
                        "message_id": "m1",
                        "role": "user",
                        "participant_id": speaker,
                        "timestamp": ts,
                        "content": content,
                    }
                ],
            )

        # Step 1: bounded top-1 recall with candidate manifest.
        step1 = client.recall_dual_loop(
            "Project Orion",
            source_limit=1,
            max_bytes=512,
            include_candidates=True,
        )
        assert len(step1.citations) == 1
        first_eid = step1.citations[0].event_id
        assert step1.deferred_sources == 2
        assert len(step1.candidates) == 3
        assert [c.rank for c in step1.candidates] == [1, 2, 3]
        assert sum(c.included for c in step1.candidates) == 1
        assert all(0.0 <= c.score_ratio <= 1.0 for c in step1.candidates)
        deferred = [c for c in step1.candidates if not c.included]
        assert len(deferred) == 2

        # Step 2A: delta recall skipping already-read event returns strictly new evidence.
        step2_delta = client.recall_dual_loop(
            "Project Orion",
            source_limit=1,
            max_bytes=512,
            include_candidates=True,
            exclude_event_ids=[first_eid],
        )
        assert len(step2_delta.citations) == 1
        second_eid = step2_delta.citations[0].event_id
        assert second_eid != first_eid
        assert step2_delta.deferred_sources == 1
        assert all(c.event_id != first_eid for c in step2_delta.candidates)

        # Step 2B: targeted fetch opening a specific deferred event directly.
        target_eid = deferred[-1].event_id
        step2_only = client.recall_dual_loop(
            "Project Orion",
            max_bytes=512,
            only_event_ids=[target_eid],
            include_candidates=True,
        )
        assert {c.event_id for c in step2_only.citations} == {target_eid}
        assert step2_only.deferred_sources == 0

        # Agent tool compact mode exposes compact candidate manifest + deferred_sources cleanly.
        pack = MemoryToolPack(client, default_scope=client.store.scope, include_extended_tools=True)
        compact = pack.dispatch(
            "memory_recall_transcript",
            {
                "query": "Project Orion",
                "source_limit": 1,
                "max_bytes": 512,
                "detail": "compact",
                "include_candidates": True,
            },
        )
        assert compact["deferred_sources"] == 2
        assert len(compact["candidates"]) == 2
        assert set(compact["candidates"][0].keys()) == {
            "event_id",
            "revision",
            "participant_id",
            "observed_at",
            "rank",
            "score_ratio",
            "bytes_available",
        }

        followup = pack.dispatch(
            "memory_recall_transcript",
            {
                "query": "Project Orion",
                "source_limit": 1,
                "max_bytes": 512,
                "detail": "compact",
                "exclude_event_ids": [compact["citations"][0]["event_id"]],
            },
        )
        assert followup["citations"][0]["event_id"] != compact["citations"][0]["event_id"]
        assert "candidates" not in followup


def test_event_id_filter_validation(tmp_path, cfg):
    cfg = cfg.with_overrides({"write.source_first": True, "search.rerank.enabled": False})
    with EmbeddedMemoryClient.open(
        tmp_path / "val.mind",
        cfg=cfg,
        embedder=MockEmbedder(dim=16),
        reranker=None,
        extractors=None,
    ) as client:
        with pytest.raises(GluoMemApiError, match="non-empty"):
            client.recall_dual_loop("hello", exclude_event_ids=[""])
        with pytest.raises(GluoMemApiError, match="at most 64"):
            client.recall_dual_loop("hello", only_event_ids=[f"e{i}" for i in range(65)])


def test_clamp_packet_and_citations_preserves_exact_slice_invariant():
    src_a = "Hello world from Ana"
    src_b = "Second line with emoji 🟣 and tail"
    packet = f"{src_a}\n{src_b}\n"
    cites = [
        TranscriptCitation(1, "a", 1, "m1", "Ana", "r1", 0, len(src_a), 0, len(src_a)),
        TranscriptCitation(
            2,
            "b",
            1,
            "m2",
            "Mila",
            "r2",
            0,
            len(src_b),
            len(src_a) + 1,
            len(src_a) + 1 + len(src_b),
        ),
    ]
    clipped, kept = _clamp_packet_and_citations(packet, cites, max_bytes=len(src_a) + 14)
    assert len(clipped.encode("utf-8")) <= len(src_a) + 14
    assert len(kept) == 2
    assert (
        clipped[kept[0].packet_start : kept[0].packet_end]
        == src_a[kept[0].span_start : kept[0].span_end]
    )
    assert (
        clipped[kept[1].packet_start : kept[1].packet_end]
        == src_b[kept[1].span_start : kept[1].span_end]
    )
    # Tighter budget drops second citation completely.
    clipped2, kept2 = _clamp_packet_and_citations(packet, cites, max_bytes=10)
    assert len(kept2) == 1
    assert (
        clipped2[kept2[0].packet_start : kept2[0].packet_end]
        == src_a[kept2[0].span_start : kept2[0].span_end]
    )


def test_only_event_ids_resolves_target_outside_top_k_shortlist(tmp_path, cfg):
    cfg = cfg.with_overrides({"write.source_first": True, "search.rerank.enabled": False})
    with EmbeddedMemoryClient.open(
        tmp_path / "direct_only.mind",
        cfg=cfg,
        embedder=MockEmbedder(dim=16),
        reranker=None,
        extractors=None,
    ) as client:
        for i in range(40):
            client.ingest_event(
                event_id=f"filler-{i}",
                source_ref=f"doc/{i}",
                source_type="document",
                content=f"Project Orion filler paragraph number {i}.",
            )
        client.ingest_event(
            event_id="deep-witness",
            source_ref="doc/deep",
            source_type="document",
            content="Signed addendum: recipient moved to Jelena in Novi Sad.",
        )
        # Query shares zero words with deep-witness, yet direct only_event_ids resolves it.
        direct = client.recall_dual_loop(
            "Project Orion",
            max_bytes=512,
            source_limit=1,
            only_event_ids=["deep-witness"],
        )
        assert [c.event_id for c in direct.citations] == ["deep-witness"]
        assert "Jelena" in direct.packet
        cite = direct.citations[0]
        assert direct.packet[cite.packet_start : cite.packet_end].startswith("Signed addendum:")
        # Retracted event cannot be resurrected via only_event_ids.
        client.retract_source("doc/deep")
        after_retract = client.recall_dual_loop(
            "Project Orion",
            max_bytes=512,
            source_limit=1,
            only_event_ids=["deep-witness"],
        )
        assert after_retract.citations == []
        assert after_retract.packet == ""
