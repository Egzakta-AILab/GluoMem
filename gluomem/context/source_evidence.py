"""Opt-in compact rendering for previously verified, scoped source evidence."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import NamedTuple

from pydantic import TypeAdapter

from gluomem.search.sources import SourceEvidence, format_source_evidence

_HEADER = (
    "Verified source rows v1 [event ID, revision, message ID, speaker, role, "
    "observed at, event date, quote]"
)


class _SourceRow(NamedTuple):
    event_id: str
    revision: int
    message_id: str | None
    participant_id: str | None
    message_role: str | None
    observed_at: str | None
    event_time: str | None
    verbatim_span: str


_ROW_ADAPTER = TypeAdapter(_SourceRow)


def render_source_context(sources: Iterable[tuple[SourceEvidence, str | None]]) -> str:
    """Render the supplied source and event-time pairs in order.

    Call with already verified sources from a single authorized recall. The
    shorter of the standard rendering and a schema followed by JSON rows is
    returned. Event date precision is implicit in the date string.
    """
    standard_lines = []
    compact_lines = [_HEADER]
    for source, event_time in sources:
        standard_lines.append(format_source_evidence(source, event_time=event_time))
        row = _SourceRow(
            source.event_id,
            source.revision,
            source.message_id,
            source.participant_id,
            source.message_role,
            source.observed_at,
            event_time,
            source.verbatim_span,
        )
        compact_lines.append(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        )
    standard = "\n".join(standard_lines)
    if len(standard_lines) < 2:
        return standard
    compact = "\n".join(compact_lines)
    return compact if len(compact.encode("utf-8")) < len(standard.encode("utf-8")) else standard


def expand_source_context(rendered: str) -> str:
    """Restore the exact newline-joined standard rendering of a source context."""
    header, _, payload = rendered.partition("\n")
    if header != _HEADER:
        return rendered
    if not payload:
        raise ValueError("Compact source context has no rows")
    rows = (_ROW_ADAPTER.validate_json(line, strict=True) for line in payload.split("\n"))
    return "\n".join(format_source_evidence(row, event_time=row.event_time) for row in rows)
