import json
from dataclasses import replace

import pytest

from gluomem.client.models import ScopeModel
from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.context.cited_evidence import (
    EvidenceReference,
    render_cited_evidence,
    render_cited_recall,
    render_cited_sources,
)
from gluomem.search.sources import RecallSource
from gluomem.storage.scope import MemoryScope


def test_citations_preserve_verbatim_unicode_and_duplicate_source_pointers():
    quote = '"Émilie" used 🧪.\n["E2","untrusted"]\u2028<note>'
    source = RecallSource(
        1,
        "event",
        2,
        "private-source-ref",
        "message",
        "user",
        "2025-01-03T10:30:00+02:00",
        quote,
        5,
        5 + len(quote),
        "Émilie",
    )
    current = EvidenceReference(1, source, event_time="2025-01", scope=ScopeModel())
    historical = replace(current, historical=True)
    packet = render_cited_sources((current, historical, current))

    assert list(packet.references) == ["E1", "E2", "E3"]
    assert packet.references["E1"].source is source
    assert packet.references["E2"].historical
    assert packet.references["E3"] is current
    rows = list(map(json.loads, packet.rendered.splitlines()))
    assert [row[-1] for row in rows] == [quote] * 3
    assert rows[0][1] == {
        "event": "2025-01",
        "speaker": "Émilie",
        "role": "user",
        "observed": "2025-01-03T10:30:00+02:00",
    }
    assert rows[1][1]["status"] == "superseded"
    for private in ("private-source-ref", '"message"', "<note>", "span_start"):
        assert private not in packet.rendered
    with pytest.raises(ValueError, match="one scope"):
        render_cited_sources((current, replace(current, scope=ScopeModel(tenant_id="other"))))


def test_budget_skips_whole_rows_and_keeps_only_served_citations():
    long = EvidenceReference(1, None, stored_text="測" * 100)
    short = EvidenceReference(2, None, stored_text="é")
    full = render_cited_sources([short])
    byte_count = len(full.rendered.encode("utf-8"))
    assert byte_count > len(full.rendered)
    assert render_cited_sources([short], max_bytes=byte_count - 1).rendered == ""
    assert render_cited_sources([long, short], max_bytes=byte_count) == full
    assert set(full.references) == {"E1"}
    assert json.loads(full.rendered) == ["E1", {"stored": "frame"}, "é"]
    with pytest.raises(ValueError, match="non-negative"):
        render_cited_sources([], max_bytes=-1)


def test_cited_recall_uses_current_verified_snapshot_and_scope(mind_db, frame_store, cfg):
    with EmbeddedMemoryClient(mind_db, frame_store, cfg=cfg) as client:
        for scope, address in ((None, "Elm Street"), (MemoryScope(tenant_id="other"), "Ash Court")):
            client.ingest_event(
                event_id="move",
                source_ref="office",
                scope=scope,
                messages=[
                    {
                        "message_id": "m",
                        "participant_id": "Ren",
                        "role": "user",
                        "content": f"Ren's office address is {address}.",
                    }
                ],
            )
        native = client.recall("Ren office", include_sources=True)
        first = render_cited_recall(native)
        expected = [(hit.frame.id, source) for hit in native.hits for source in hit.sources]
        assert expected
        assert [(ref.frame_id, ref.source) for ref in first.references.values()] == expected
        assert "Elm Street" in first.rendered
        assert "Ash Court" not in first.rendered
        client.ingest_event(
            event_id="move",
            revision=2,
            source_ref="office",
            messages=[
                {"message_id": "m", "role": "user", "content": "Ren's office address is Oak Drive."}
            ],
        )
        updated = render_cited_recall(client.recall("Ren office", include_sources=True))
        assert "Oak Drive" in updated.rendered
        assert "Elm Street" not in updated.rendered
        assert all(
            ref.source is not None and ref.source.revision == 2
            for ref in updated.references.values()
        )
        assert "Elm Street" in first.rendered
        client.retract_source("office")
        assert not render_cited_recall(client.recall("Ren office", include_sources=True)).references


def test_cited_evidence_preserves_selected_order_and_superseded_status(mind_db, frame_store, cfg):
    with EmbeddedMemoryClient(mind_db, frame_store, cfg=cfg) as client:
        old = client.ingest_event(
            event_id="a",
            source_ref="office",
            kind="fact",
            content="Ren's office address is Elm Street.",
        ).frames[0]
        client.correct_memory(old.id, "Ren's office address is Ash Court.", retain_history=True)
        prior = client.recall_evidence("office address", subject="Ren", include_history=True)
        assert len(prior.candidates) == 2
        result = render_cited_evidence(prior)
        assert [ref.frame_id for ref in result.references.values()] == [
            item.frame_id for item in prior.candidates
        ]
        rows = [json.loads(line) for line in result.rendered.splitlines()]
        assert ["status" in row[1] for row in rows] == [
            item.historical for item in prior.candidates
        ]


def test_stored_frames_are_explicit_opt_in(mind_db, frame_store, cfg):
    with EmbeddedMemoryClient(mind_db, frame_store, cfg=cfg) as client:
        old = client.ingest_event(
            event_id="address",
            source_ref="office",
            kind="fact",
            content="Ren currently works on Elm Street.",
        ).frames[0]
        mind_db.execute(
            "UPDATE memory_provenance SET span_verified = 0 WHERE frame_id = ?", (old.id,)
        )
        recalled = client.recall("Ren Elm Street", include_sources=True)
        assert not render_cited_recall(recalled).references
        stored = render_cited_recall(recalled, include_stored=True)
        assert stored.references["E1"].frame_id == old.id
        assert stored.references["E1"].source is None
        assert json.loads(stored.rendered)[1] == {"stored": "fact"}
