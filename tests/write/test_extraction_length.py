import pytest

from gluomem.frames.lifecycle import forget_memory
from gluomem.llm.fake import FakeExtractors
from gluomem.llm.outputs import ExtractedClaimSpec, ExtractionError, ExtractionLengthError
from gluomem.write.events import (
    SourceEvent,
    SourceEventMessage,
    extract_event_claims_from_envelope,
    ingest_source_event,
)


@pytest.mark.parametrize("document", [False, True])
def test_split_commits_original_quotes_once(document, mind_db, frame_store, cfg):
    original = "  Žuti widget A.  Žuti widget B.  "
    calls = []

    class Extract(FakeExtractors):
        def extract_event_claims(self, source_text, *, reference_date=None):
            calls.append((source_text, reference_date))
            if "A." in source_text and "B." in source_text:
                raise ExtractionLengthError("length")
            suffix = "A" if "A." in source_text else "B"
            return [ExtractedClaimSpec(text=f"Widget {suffix}", verbatim_span="Žuti widget")]

    event = SourceEvent(
        event_id="quote",
        source_type="document" if document else "chat_turn",
        source_ref="fixture",
        event_time="2026-01-01",
        content=original if document else None,
        messages=[]
        if document
        else [SourceEventMessage(message_id="a1", role="assistant", content=original)],
    )
    for _ in range(2):
        ingest_source_event(event, store=frame_store, cfg=cfg, extractors=Extract(banner=False))
    assert len(calls) == 3
    assert len({date for _, date in calls}) == 1
    assert mind_db.scalar("SELECT COUNT(*) FROM source_events") == 1
    rows = mind_db.fetchall("SELECT * FROM memory_provenance ORDER BY id")
    assert [r["span_start"] for r in rows] == [original.index("Ž"), original.rindex("Ž")]
    for r in rows:
        assert original[r["span_start"] : r["span_end"]] == r["verbatim_span"] == "Žuti widget"
        assert r["span_verified"] and r["message_id"] == (None if document else "a1")
        assert r["message_role"] == (None if document else "assistant")


def test_child_error_rolls_back_whole_event(mind_db, frame_store, cfg):
    calls = []

    class Extract(FakeExtractors):
        def extract_event_claims(self, source_text, *, reference_date=None):
            calls.append(source_text)
            if len(calls) == 1:
                raise ExtractionLengthError("length")
            if len(calls) == 2:
                return [ExtractedClaimSpec(text="First claim")]
            raise ExtractionError("invalid schema")

    event = SourceEvent(
        event_id="rollback",
        source_type="chat_turn",
        source_ref="fixture",
        messages=[
            SourceEventMessage(message_id=str(i), role="user", content="A fact") for i in range(2)
        ],
    )
    with pytest.raises(ExtractionError, match="invalid schema"):
        ingest_source_event(event, store=frame_store, cfg=cfg, extractors=Extract(banner=False))
    assert calls[1:] == ["[0] user: A fact", "[1] user: A fact"]
    for table in ("source_events", "memory_frames", "memory_provenance"):
        assert mind_db.scalar(f"SELECT COUNT(*) FROM {table}") == 0


@pytest.mark.parametrize(
    ("failure", "content", "expected_calls"),
    [
        (ExtractionLengthError, "long " * 128, 5),
        (ExtractionLengthError, "word", 1),
        (ExtractionError, "long " * 128, 1),
    ],
)
def test_only_confirmed_length_splits_with_a_depth_limit(failure, content, expected_calls):
    calls = []

    class Extract(FakeExtractors):
        def extract_event_claims(self, source_text, *, reference_date=None):
            calls.append(source_text)
            raise failure("fixture failure")

    event = SourceEvent(event_id="bounded", source_ref="fixture", content=content)
    with pytest.raises(failure):
        extract_event_claims_from_envelope(event, extractors=Extract(banner=False))
    assert len(calls) == expected_calls


def test_repeated_ids_leave_location_unknown():
    event = SourceEvent(
        event_id="repeated-ids",
        source_ref="fixture",
        messages=[SourceEventMessage(message_id="duplicate", content=t) for t in ("One", "Two")],
    )
    claims = extract_event_claims_from_envelope(event)
    assert len(claims) == 2
    assert all(c.span_start is None and c.span_end is None for c in claims)


def test_nested_splits_keep_absolute_offsets():
    raw = "  One.   Two.   Six.   Ten.  "

    class Extract(FakeExtractors):
        def extract_event_claims(self, source_text, *, reference_date=None):
            if source_text.count(".") > 1:
                raise ExtractionLengthError("length")
            return [ExtractedClaimSpec(text=source_text, verbatim_span=source_text)]

    claims = extract_event_claims_from_envelope(
        SourceEvent(event_id="nested", source_ref="fixture", content=raw),
        extractors=Extract(banner=False),
    )
    assert [c.content for c in claims] == ["One.", "Two.", "Six.", "Ten."]
    for c in claims:
        assert c.span_start == raw.index(c.content) and raw[c.span_start : c.span_end] == c.content


def test_forgetting_scrubs_quote_coordinates(mind_db, frame_store, cfg):
    result = ingest_source_event(
        SourceEvent(event_id="forget", source_ref="fixture", content="  fixture quote"),
        store=frame_store,
        cfg=cfg,
    )
    assert result.provenance[0].span_start == 2
    forget_memory(frame_store, result.frames[0].id)
    row = mind_db.fetchone("SELECT verbatim_span, span_start, span_end FROM memory_provenance")
    assert row is not None
    assert all(row[key] is None for key in ("verbatim_span", "span_start", "span_end"))
