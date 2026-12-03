"""Field coverage, subject isolation, and provenance checks for evidence recall."""

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.context.evidence_selection import EvidenceCandidate, select_evidence
from gluomem.search.sources import RecallSource
from gluomem.storage.scope import MemoryScope


def _candidate(frame_id, quote, *, subject=(), field=None, historical=False):
    source = RecallSource(
        frame_id, str(frame_id), 1, str(frame_id), "m", "user", None, quote, 0, len(quote)
    )
    return EvidenceCandidate(frame_id, source, subjects=subject, field=field, historical=historical)


def test_selection_spends_budget_across_requested_fields():
    candidates = [
        _candidate(1, "Stored at locker 17.", subject=("Mira",), field="location"),
        _candidate(2, "Mira was previously at locker 11.", field="location", historical=True),
        _candidate(3, "Robin's access code is amber.", field="access code"),
        _candidate(4, "Mira's access code is blå.", field="access code"),
        _candidate(5, "Mira's access code is blå. Access code confirmed.", field="access code"),
    ]
    options = {"subject": "Mira", "fields": ("location", "access code")}
    expected = select_evidence(
        "Where and how can I access it?", [candidates[0], candidates[3]], **options
    )
    limit = len(expected.rendered.encode("utf-8"))
    result = select_evidence(
        "Where and how can I access it?", candidates, max_bytes=limit, **options
    )
    assert result == expected
    assert len(result.rendered.encode("utf-8")) == limit
    assert select_evidence("access code", candidates, subject="Mira", max_bytes=0).rendered == ""
    historical = select_evidence("locker", candidates, include_history=True, **options)
    assert "Superseded evidence" in historical.rendered
    assert "locker 11" in historical.rendered


def test_embedded_evidence_requires_an_eligible_verified_scoped_source(mind_db, frame_store, cfg):
    with EmbeddedMemoryClient(mind_db, frame_store, cfg=cfg) as client:
        for person, address in (("Mira", "Elm Street"), ("Robin", "Oak Drive")):
            client.ingest_event(
                event_id=person,
                source_ref=person,
                kind="fact",
                messages=[
                    {
                        "message_id": "m",
                        "role": "user",
                        "content": f"{person}'s office address is {address}.",
                    }
                ],
            )
        result = client.recall_evidence("where is the office?", subject="Mira", fields=("address",))
        assert "Elm Street" in result.rendered
        assert "Oak Drive" not in result.rendered
        assert "Oak Drive" in client.recall_evidence("Oak office").rendered
        other = MemoryScope(tenant_id="other")
        client.ingest_event(
            event_id="Mira",
            source_ref="Mira",
            kind="fact",
            content="Mira's office address is Ash Court.",
            scope=other,
        )
        assert "Ash Court" not in client.recall_evidence("office", subject="Mira").rendered
        assert (
            "Elm Street"
            not in client.recall_evidence("office", subject="Mira", scope=other).rendered
        )
        assert "Ash Court" in client.recall_evidence("office", subject="Mira", scope=other).rendered
        assert (
            client.recall_evidence("office", scope=MemoryScope(principal_id="other")).rendered == ""
        )
        mind_db.execute(
            "UPDATE source_events SET payload_json = ? WHERE event_id = ? AND tenant_id = ?",
            ("{}", "Mira", "local"),
        )
        assert client.recall_evidence("office", subject="Mira").rendered == ""
        client.retract_source("Robin")
        assert client.recall_evidence("office", include_history=True).rendered == ""


def test_embedded_evidence_marks_opt_in_history(mind_db, frame_store, cfg):
    with EmbeddedMemoryClient(mind_db, frame_store, cfg=cfg) as client:
        event = client.ingest_event(
            event_id="move",
            source_ref="move",
            kind="fact",
            messages=[
                {
                    "message_id": "m",
                    "role": "user",
                    "content": "Mira's original office address was Elm Street.",
                }
            ],
        )
        [old] = event.frames
        client.correct_memory(old.id, "Mira moved to Oak Drive.", retain_history=True)
        assert "Elm Street" not in client.recall_evidence("office", subject="Mira").rendered
        evidence = client.recall_evidence("office", subject="Mira", include_history=True)
        assert "Superseded evidence" in evidence.rendered
        assert "Elm Street" in evidence.rendered
        assert evidence.candidates[0].historical
        client.forget_memory(old.id, version_only=True)
        assert "Elm Street" not in client.recall_evidence("office", include_history=True).rendered


def test_free_form_evidence_preserves_native_recall_order(mind_db, frame_store, cfg):
    with EmbeddedMemoryClient(mind_db, frame_store, cfg=cfg) as client:
        for index, quote in enumerate(
            (
                "Ren's lantern was repaired by Ana.",
                "Ana repaired the blue lantern yesterday.",
                "The lantern shop is on Elm Street.",
            )
        ):
            client.ingest_event(
                event_id=str(index), source_ref=str(index), kind="fact", content=quote
            )
        query = "Who repaired the lantern?"
        now = "2025-11-01T12:00:00+00:00"
        native = client.recall(query, include_sources=True, now_iso=now)
        selected = client.recall_evidence(query, now_iso=now)
        expected = [(hit.frame.id, source) for hit in native.hits for source in hit.sources]
        assert expected
        assert [(item.frame_id, item.source) for item in selected.candidates] == expected
        assert not client.recall_evidence(query, max_bytes=1).candidates
