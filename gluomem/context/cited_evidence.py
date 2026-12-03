"""Render an authorized recall snapshot with packet-local citations."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gluomem.client.models import RecallResponse, ScopeModel
    from gluomem.context.evidence_selection import EvidenceSelection
    from gluomem.search.sources import SourceEvidence


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    """Original source or an explicitly included stored frame from one recall."""

    frame_id: int
    source: SourceEvidence | None
    event_time: str | None = None
    historical: bool = False
    scope: ScopeModel | None = None
    stored_text: str | None = None
    stored_kind: str | None = None


@dataclass(frozen=True, slots=True)
class CitedEvidence:
    rendered: str
    references: Mapping[str, EvidenceReference]


def _line(citation: str, reference: EvidenceReference) -> str:
    metadata: dict[str, str] = {}
    if reference.historical:
        metadata["status"] = "superseded"
    if reference.event_time:
        metadata["event"] = reference.event_time
    source = reference.source
    if source is None:
        if reference.stored_text is None:
            raise ValueError("A citation requires a source passage or stored text")
        metadata["stored"] = reference.stored_kind or "frame"
        quote = reference.stored_text
    else:
        for key, value in (
            ("speaker", source.participant_id),
            ("role", source.message_role),
            ("observed", source.observed_at),
        ):
            if value:
                metadata[key] = value
        quote = source.verbatim_span
    row = [citation, metadata, quote] if metadata else [citation, quote]
    return (
        json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_cited_sources(
    evidence: Iterable[EvidenceReference], *, max_bytes: int | None = None
) -> CitedEvidence:
    """Render scoped evidence in the supplied order, skipping rows that exceed the cap.

    Row IDs are local to the returned packet. The reference mapping holds the
    original source pointer and offsets when present. Call with evidence from one
    authorized recall. This adapter does not query storage or refresh a snapshot.
    """
    if max_bytes is not None and max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    references: dict[str, EvidenceReference] = {}
    lines: list[str] = []
    used = 0
    scope = None
    for reference in evidence:
        if reference.scope is not None:
            if scope is not None and scope != reference.scope:
                raise ValueError("Cited evidence must belong to one scope")
            scope = reference.scope
        citation = f"E{len(lines) + 1}"
        line = _line(citation, reference)
        size = len(line.encode("utf-8")) + bool(lines)
        if max_bytes is not None and used + size > max_bytes:
            continue
        references[citation] = reference
        lines.append(line)
        used += size
    return CitedEvidence("\n".join(lines), MappingProxyType(references))


def render_cited_recall(
    recall: RecallResponse, *, max_bytes: int | None = None, include_stored: bool = False
) -> CitedEvidence:
    """Adapt a native RecallResponse produced with include_sources=True.

    By default only verified passages are rendered. Set include_stored to keep
    frame-only hits, labeled as stored frames without source witnesses.
    """
    evidence = []
    for hit in () if recall.abstained else recall.hits:
        frame = hit.frame
        evidence.extend(
            EvidenceReference(frame.id, source, event_time=frame.event_time, scope=frame.scope)
            for source in hit.sources
        )
        if include_stored and not hit.sources:
            evidence.append(
                EvidenceReference(
                    frame.id,
                    None,
                    event_time=frame.event_time,
                    scope=frame.scope,
                    stored_text=frame.content,
                    stored_kind=frame.kind,
                )
            )
    return render_cited_sources(evidence, max_bytes=max_bytes)


def render_cited_evidence(
    selection: EvidenceSelection, *, max_bytes: int | None = None
) -> CitedEvidence:
    """Adapt an EvidenceSelection, preserving its selected order and version markers."""
    return render_cited_sources(
        (
            EvidenceReference(
                item.frame_id, item.source, event_time=item.event_time, historical=item.historical
            )
            for item in selection.candidates
        ),
        max_bytes=max_bytes,
    )
