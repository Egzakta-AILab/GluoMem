"""Resolve scoped source evidence for ranked frames."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from gluomem.storage.backend import DatabaseBackend
from gluomem.storage.event_window import EventWindow, sqlite_event_window_sql
from gluomem.storage.scope import MemoryScope, eligible_sql, kinds_sql, scope_sql
from gluomem.timeutil import parse_utc, utc_key
from gluomem.write.source_binding import aligned_quote_start

if TYPE_CHECKING:
    from gluomem.client.models import MemoryFrameModel, RecallHitModel
    from gluomem.search.hybrid import SearchHit

_SOURCE_SCOPE_SCAN = 2048
_SOURCE_VERIFY_LIMIT = 128
_SOURCE_QUERY_TERMS = 16
_SOURCE_MAX_PAYLOAD_CHARS = 262_144
_WORD = re.compile(r"[^\W_]+")


class SourceEvidence(Protocol):
    @property
    def event_id(self) -> str: ...
    @property
    def revision(self) -> int: ...
    @property
    def message_id(self) -> str | None: ...
    @property
    def message_role(self) -> str | None: ...
    @property
    def participant_id(self) -> str | None: ...
    @property
    def observed_at(self) -> str | None: ...
    @property
    def verbatim_span(self) -> str: ...


@dataclass(frozen=True, slots=True)
class RecallSource:
    source_event_row_id: int
    event_id: str
    revision: int
    source_ref: str
    message_id: str | None
    message_role: str | None
    observed_at: str | None
    verbatim_span: str
    span_start: int
    span_end: int
    participant_id: str | None = None


def format_source_evidence(source: SourceEvidence, *, event_time: str | None) -> str:
    """Describe a verified passage with separate observation and event clocks."""
    if event_time and re.fullmatch(r"\d{4}-\d{2}-\d{2}", event_time):
        precision = "day"
    elif event_time and re.fullmatch(r"\d{4}-\d{2}", event_time):
        precision = "month"
    elif event_time and re.fullmatch(r"\d{4}", event_time):
        precision = "year"
    else:
        precision = "unspecified"
    pointer = json.dumps([source.event_id, source.revision, source.message_id], ensure_ascii=False)
    role = json.dumps(source.message_role or "unknown", ensure_ascii=False)
    observed = json.dumps(source.observed_at or "unknown", ensure_ascii=False)
    event = json.dumps(event_time or "unknown", ensure_ascii=False)
    participant = (
        f" | speaker {json.dumps(source.participant_id, ensure_ascii=False)}"
        if source.participant_id
        else ""
    )
    passage = json.dumps(source.verbatim_span, ensure_ascii=False)
    return (
        f"Source {pointer}{participant} | speaker role {role} | observed at {observed} | "
        f"event date {event} | event date precision {precision} | {passage}"
    ).replace("<", "\\u003c")


def recall_hit_model(
    hit: SearchHit, frame: MemoryFrameModel, *, include_sources: bool
) -> RecallHitModel:
    """Build the wire result and keep only witness-checked inline recall quotes."""
    from gluomem.client.models import RecallHitModel, RecallSourceModel

    checked = {(s.source_event_row_id, s.message_id, s.verbatim_span): s for s in hit.sources}
    provenance = []
    for item in frame.provenance:
        if item.source_event_id is None or item.verbatim_span is None:
            continue
        source = checked.get((item.source_event_id, item.message_id, item.verbatim_span))
        if source is not None:
            item.source_ref = source.source_ref
            item.span_start, item.span_end = source.span_start, source.span_end
            item.message_role, item.observed_at = source.message_role, source.observed_at
            item.span_verified = True
            provenance.append(item)
    frame.provenance = provenance
    return RecallHitModel(
        frame=frame,
        rrf=hit.rrf,
        relevance=hit.relevance,
        fusion=hit.fusion,
        rerank=hit.rerank,
        final=hit.final,
        sources=[RecallSourceModel.model_validate(s) for s in hit.sources]
        if include_sources
        else [],
    )


def _decode_payload(raw: str, expected_hash: str) -> dict[str, Any]:
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    # A serving projection can preserve unchanged messages after another message is erased.
    projection_hash = payload.pop("_redacted", None)
    if isinstance(projection_hash, str):
        projected = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        if hashlib.sha256(projected).hexdigest() == projection_hash:
            return payload
    elif hashlib.sha256(raw.encode("utf-8")).hexdigest() == expected_hash:
        return payload
    return {}


def _resolve_source(
    row: Any, payload: dict[str, Any], *, historical: bool, complete: bool = False
) -> RecallSource | None:
    if any(payload.get(key) != row[key] for key in ("event_id", "revision", "source_ref")):
        return None
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    mid = row["message_id"]
    role = observed = participant = None
    if mid is not None:
        matches = [m for m in messages if isinstance(m, dict) and m.get("message_id") == mid]
        if len(matches) != 1:
            return None
        message = matches[0]
        witness = message.get("content")
        role = message.get("role")
        if not isinstance(role, str) or row["message_role"] not in (None, role):
            return None
        identity = message.get("participant_id")
        if isinstance(identity, str) and identity.strip():
            participant = identity
        timestamp = message.get("timestamp")
        if isinstance(timestamp, str):
            try:
                parse_utc(timestamp)
            except ValueError:
                pass
            else:
                observed = timestamp
    elif messages:
        return None
    else:
        witness = payload.get("content")

    if not isinstance(witness, str):
        return None
    start, end = row["span_start"], row["span_end"]
    quote = row["verbatim_span"]
    if historical:
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start < end <= len(witness)
        ):
            return None
        quote = witness[start:end]
    if not isinstance(quote, str) or not quote.strip():
        return None
    if start is None and end is None:
        # A legacy verified quote can be recovered if its exact location is unambiguous.
        start = aligned_quote_start(witness, quote)
        if start is None or witness.find(quote, start + 1) >= 0:
            return None
        end = start + len(quote)
    if not isinstance(start, int) or not isinstance(end, int) or start < 0:
        return None
    if end != start + len(quote) or witness[start:end] != quote:
        return None
    if complete:
        if witness[:start].strip() or witness[end:].strip():
            return None
        quote, start, end = witness, 0, len(witness)
    return RecallSource(
        source_event_row_id=row["event_row_id"],
        event_id=row["event_id"],
        revision=row["revision"],
        source_ref=row["source_ref"],
        message_id=mid,
        message_role=role,
        observed_at=observed,
        verbatim_span=quote,
        span_start=start,
        span_end=end,
        participant_id=participant,
    )


def load_recall_sources(
    backend: DatabaseBackend,
    frame_ids: list[int],
    *,
    scope: MemoryScope,
    now_key: str,
    historical: bool = False,
    all_witnesses: bool = False,
) -> dict[int, list[RecallSource]]:
    """Return a representative verified passage, or all witnesses for transcript recall."""
    if not frame_ids:
        return {}
    ids = ",".join("?" for _ in frame_ids)
    sources: dict[int, list[RecallSource]] = {}
    for fid, source in _verified_sources(
        backend,
        scope=scope,
        now_key=now_key,
        constraint=f" AND p.frame_id IN ({ids})",
        constraint_params=frame_ids,
        historical=historical,
        per_frame=not all_witnesses,
    ):
        sources.setdefault(fid, []).append(source)
    return sources


def load_transcript_sources(
    backend: DatabaseBackend,
    event_rows: Sequence[int],
    *,
    scope: MemoryScope,
    now_key: str,
    complete: bool,
) -> dict[int, list[RecallSource]]:
    """Verify active witnesses in explicitly admitted source-event rows."""
    if not event_rows:
        return {}
    ids = ",".join("?" for _ in event_rows)
    sources: dict[int, dict[tuple[str | None, int, int], RecallSource]] = {}
    for _, source in _verified_sources(
        backend,
        scope=scope,
        now_key=now_key,
        constraint=f" AND e.id IN ({ids}) AND LENGTH(e.payload_json) <= ?",
        constraint_params=(*event_rows, _SOURCE_MAX_PAYLOAD_CHARS),
        per_frame=False,
        complete=complete,
    ):
        pointer = (source.message_id, source.span_start, source.span_end)
        sources.setdefault(source.source_event_row_id, {}).setdefault(pointer, source)
    return {event: list(witnesses.values()) for event, witnesses in sources.items()}


def search_recall_sources(
    backend: DatabaseBackend,
    query: str,
    limit: int,
    *,
    scope: MemoryScope,
    now_key: str,
    kinds: Sequence[str] | None,
    event_window: EventWindow | None,
    stopwords: frozenset[str],
) -> dict[int, RecallSource]:
    """Rank eligible frames by their verified, query-matching verbatim passages."""
    terms = tuple(dict.fromkeys(w for w in _WORD.findall(query.lower()) if w not in stopwords))[
        :_SOURCE_QUERY_TERMS
    ]
    if not terms or limit <= 0:
        return {}
    kind_clause, kind_params = kinds_sql(kinds, "f")
    if backend.dialect == "sqlite":
        time_clause, time_params = sqlite_event_window_sql(event_window, "f.event_time")
    else:
        # Legacy Postgres event times may include offsets. Apply UTC filtering before ranking.
        time_clause, time_params = "", ()
    term_clause = " OR ".join("LOWER(p.verbatim_span) LIKE ?" for _ in terms)
    rows = _verified_sources(
        backend,
        scope=scope,
        now_key=now_key,
        constraint=(
            f" AND p.id IN (SELECT p0.id FROM memory_provenance p0 WHERE {scope_sql('p0')} "
            "AND p0.span_verified = 1 ORDER BY p0.id DESC LIMIT ?) "
            f"AND ({term_clause}) AND LENGTH(e.payload_json) <= ?{kind_clause}{time_clause}"
        ),
        constraint_params=(
            *scope.as_tuple(),
            _SOURCE_SCOPE_SCAN,
            *(f"%{term}%" for term in terms),
            _SOURCE_MAX_PAYLOAD_CHARS,
            *kind_params,
            *time_params,
        ),
        limit=_SOURCE_VERIFY_LIMIT,
        event_window=event_window if backend.dialect == "postgres" else None,
    )
    best: dict[int, tuple[int, RecallSource]] = {}
    for fid, source in rows:
        words = frozenset(_WORD.findall(source.verbatim_span.lower()))
        matches = len(words.intersection(terms))
        if matches and (fid not in best or matches > best[fid][0]):
            best[fid] = (matches, source)
    return {
        fid: source
        for fid, (_, source) in sorted(best.items(), key=lambda pair: (-pair[1][0], pair[0]))[
            :limit
        ]
    }


def _verified_sources(
    backend: DatabaseBackend,
    *,
    scope: MemoryScope,
    now_key: str,
    constraint: str,
    constraint_params: Sequence[object],
    historical: bool = False,
    limit: int | None = None,
    event_window: EventWindow | None = None,
    per_frame: bool = True,
    complete: bool = False,
) -> Iterator[tuple[int, RecallSource]]:
    eligibility = eligible_sql("f")
    if historical:
        eligibility = eligibility.replace("f.status = 'active'", "f.status = 'superseded'")
    ordering = " ORDER BY p.id" if limit is None else " ORDER BY p.id DESC LIMIT ?"
    rows = backend.fetchall(
        "SELECT p.frame_id, p.message_id, p.message_role, p.verbatim_span, "
        "p.span_start, p.span_end, e.id AS event_row_id, e.event_id, e.revision, e.source_ref, "
        "e.payload_json, e.payload_hash, f.event_time FROM memory_provenance p "
        "JOIN memory_frames f ON f.id = p.frame_id "
        "JOIN source_events e ON e.id = p.source_event_id AND e.source_ref = p.source_ref "
        "AND e.source_type = p.source_type "
        f"WHERE {scope_sql('p')} AND {scope_sql('f')} AND {scope_sql('e')} "
        f"AND {eligibility} AND p.span_verified = 1{constraint} "
        "AND NOT EXISTS ("
        f"SELECT 1 FROM source_retractions r WHERE {scope_sql('r')} AND r.source_ref = e.source_ref"
        ") AND NOT EXISTS ("
        f"SELECT 1 FROM source_events newer WHERE {scope_sql('newer')} "
        f"AND newer.event_id = e.event_id AND newer.revision > e.revision){ordering}",
        (
            *scope.as_tuple(),
            *scope.as_tuple(),
            *scope.as_tuple(),
            now_key,
            *constraint_params,
            *scope.as_tuple(),
            *scope.as_tuple(),
            *((limit,) if limit is not None else ()),
        ),
    )
    payloads: dict[int, dict[str, Any]] = {}
    resolved: set[int] = set()
    for row in rows:
        fid = row["frame_id"]
        if per_frame and limit is None and fid in resolved:
            continue
        if event_window is not None:
            since, until = event_window
            if row["event_time"] is None:
                continue
            key = utc_key(row["event_time"])
            if (since is not None and key < utc_key(since)) or (
                until is not None and key > utc_key(until)
            ):
                continue
        eid = row["event_row_id"]
        if eid not in payloads:
            payloads[eid] = _decode_payload(row["payload_json"], row["payload_hash"])
        source = _resolve_source(row, payloads[eid], historical=historical, complete=complete)
        if source is not None:
            resolved.add(fid)
            yield fid, source


def find_verified_evidence(
    backend: DatabaseBackend,
    terms: Sequence[str],
    *,
    subject_terms: Sequence[str],
    scope: MemoryScope,
    now_key: str,
    historical: bool = False,
) -> Iterator[tuple[int, RecallSource]]:
    """Find scoped witnesses matching passage or frame text for evidence selection."""
    subject_terms = tuple(dict.fromkeys(subject_terms))[:_SOURCE_QUERY_TERMS]
    terms = tuple(dict.fromkeys(terms))[:_SOURCE_QUERY_TERMS]
    if not subject_terms and not terms:
        return
    if historical:
        # Superseding a frame clears its searchable text and provenance quote.
        # Match against the restored, verified passage after this bounded scan.
        yield from _verified_sources(
            backend,
            scope=scope,
            now_key=now_key,
            constraint=" AND LENGTH(e.payload_json) <= ?",
            constraint_params=(_SOURCE_MAX_PAYLOAD_CHARS,),
            historical=True,
            limit=_SOURCE_VERIFY_LIMIT,
        )
        return
    # Subject matches can be useful even when field wording differs from the query.
    tokens = subject_terms or terms
    joiner = " AND " if subject_terms else " OR "
    clause = "(LOWER(p.verbatim_span) LIKE ? OR LOWER(f.content) LIKE ?)"
    text_clause = joiner.join(clause for _ in tokens)
    yield from _verified_sources(
        backend,
        scope=scope,
        now_key=now_key,
        constraint=(
            f" AND p.id IN (SELECT p0.id FROM memory_provenance p0 WHERE {scope_sql('p0')} "
            "AND p0.span_verified = 1 ORDER BY p0.id DESC LIMIT ?) "
            f"AND LENGTH(e.payload_json) <= ? AND ({text_clause})"
        ),
        constraint_params=(
            *scope.as_tuple(),
            _SOURCE_SCOPE_SCAN,
            _SOURCE_MAX_PAYLOAD_CHARS,
            *(f"%{term}%" for term in tokens for _ in range(2)),
        ),
        historical=historical,
        limit=_SOURCE_VERIFY_LIMIT,
    )
