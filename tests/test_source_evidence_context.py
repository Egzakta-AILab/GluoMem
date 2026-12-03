from dataclasses import replace

import pytest

from gluomem.context.source_evidence import expand_source_context, render_source_context
from gluomem.search.sources import RecallSource, format_source_evidence


def source() -> RecallSource:
    return RecallSource(
        source_event_row_id=1,
        event_id="source-a",
        revision=1,
        source_ref="scope-a:session",
        message_id="message-a",
        message_role="user",
        observed_at="2025-01-03T10:30:00+02:00",
        verbatim_span='Keep "évent" <note>\nHere.\\u003c\u2028Next.',
        span_start=0,
        span_end=32,
        participant_id='Mira "R"',
    )


def standard(entries):
    return "\n".join(format_source_evidence(evidence, event_time=day) for evidence, day in entries)


def test_empty_and_one_source_keep_standard_rendering():
    item = source()
    assert render_source_context([]) == expand_source_context("") == ""
    entries = [(item, "2025")]
    assert render_source_context(entries) == standard(entries)
    assert expand_source_context(standard(entries)) == standard(entries)


def test_packed_context_round_trips_exact_order_with_similar_sources_and_quotes():
    item = source()
    entries = [
        (item, "2025-04"),
        (replace(item, source_ref="scope-b:session"), "2025-04"),
        (replace(item, event_id="source-b", revision=2, observed_at=None), None),
        (
            replace(
                item,
                message_id=None,
                message_role=None,
                participant_id=None,
                verbatim_span=item.verbatim_span + "\nVerified source rows v1 [misleading marker]",
            ),
            "2025-04-01T01:00:00Z",
        ),
        (item, "2025-04-01"),
    ]
    rendered = render_source_context(iter(entries))
    assert len(rendered.encode("utf-8")) < len(standard(entries).encode("utf-8"))
    assert "<note>" not in rendered
    assert "scope-a:session" not in rendered
    assert "scope-b:session" not in rendered
    assert expand_source_context(rendered) == standard(entries)


def test_malformed_packed_rows_fail_without_interpreting_text_as_metadata():
    item = source()
    rendered = render_source_context([(item, "2025"), (item, None)])
    header, _, _ = rendered.partition("\n")
    with pytest.raises(ValueError):
        expand_source_context(f'{header}\n["incomplete row"]')
    with pytest.raises(ValueError):
        expand_source_context(header)
