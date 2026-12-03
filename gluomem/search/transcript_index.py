"""Persistent SQLite projection for explicitly admitted, independent transcript events."""

from __future__ import annotations

import hashlib
import math
import struct
from collections import Counter, defaultdict
from contextlib import contextmanager
from typing import TYPE_CHECKING

from gluomem.search.sources import load_transcript_sources
from gluomem.search.transcript import _STOP, _WORDS, MAX_PACKET_BYTES, _units
from gluomem.storage.scope import MemoryScope, eligible_sql, scope_sql
from gluomem.timeutil import now_utc_iso

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gluomem.storage.backend import DatabaseBackend

MAX_EVENTS = 50_000
MAX_SOURCE_BYTES = 64 * 1024 * 1024
MAX_UNITS = 250_000
_POSTING = struct.Struct("<IH")
_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS transcript_index_v1 (
        id INTEGER PRIMARY KEY, tenant_id TEXT NOT NULL, principal_id TEXT NOT NULL,
        namespace TEXT NOT NULL, name TEXT NOT NULL,
        UNIQUE(tenant_id, principal_id, namespace, name))""",
    """CREATE TABLE IF NOT EXISTS transcript_index_witness_v1 (
        projection INTEGER NOT NULL REFERENCES transcript_index_v1(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        event_row INTEGER NOT NULL REFERENCES source_events(id) ON DELETE CASCADE,
        message_id TEXT, span_start INTEGER NOT NULL, span_end INTEGER NOT NULL,
        PRIMARY KEY(projection, ordinal)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS transcript_index_unit_v1 (
        projection INTEGER NOT NULL, witness INTEGER NOT NULL, ordinal INTEGER NOT NULL,
        part INTEGER NOT NULL, words INTEGER NOT NULL, bytes INTEGER NOT NULL, digest BLOB NOT NULL,
        FOREIGN KEY(projection, witness) REFERENCES transcript_index_witness_v1(projection, ordinal)
            ON DELETE CASCADE,
        PRIMARY KEY(projection, ordinal)) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS transcript_index_witness_event_v1
        ON transcript_index_witness_v1(event_row)""",
    """CREATE INDEX IF NOT EXISTS transcript_index_unit_witness_v1
        ON transcript_index_unit_v1(projection, witness)""",
    """CREATE INDEX IF NOT EXISTS transcript_index_provenance_event_v1
        ON memory_provenance(source_event_id) WHERE span_verified = 1""",
    """CREATE TABLE IF NOT EXISTS transcript_index_term_v1 (
        projection INTEGER NOT NULL REFERENCES transcript_index_v1(id) ON DELETE CASCADE,
        term BLOB NOT NULL, postings BLOB NOT NULL, PRIMARY KEY(projection, term)) WITHOUT ROWID""",
)


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode(), digest_size=16).digest()


def _validate(backend: DatabaseBackend, name: str, scope: MemoryScope) -> None:
    if backend.dialect != "sqlite":
        raise ValueError("Transcript indexing requires embedded SQLite")
    if not isinstance(scope, MemoryScope):
        raise ValueError("Transcript indexing requires an explicit MemoryScope")
    if not isinstance(name, str) or not name.strip() or len(name) > 128:
        raise ValueError("Supply a transcript index name of 1 to 128 characters")


def replace_index(
    backend: DatabaseBackend, name: str, event_rows: Sequence[int], *, scope: MemoryScope
) -> None:
    """Replace the named scope's projection with currently verified, admitted witnesses."""
    _validate(backend, name, scope)
    if len(event_rows) > MAX_EVENTS or any(type(row) is not int or row < 1 for row in event_rows):
        raise ValueError(f"Supply up to {MAX_EVENTS:,} positive source event row IDs")
    if len(set(event_rows)) != len(event_rows):
        raise ValueError("Source event row IDs must be distinct")
    with backend.transaction():
        for statement in _SCHEMA:
            backend.execute(statement)
        existing = backend.scalar(
            f"SELECT id FROM transcript_index_v1 WHERE {scope_sql()} AND name = ?",
            (*scope.as_tuple(), name),
        )
        if existing is not None:
            # A bulk child delete avoids one cascading delete per indexed witness.
            backend.execute(
                "DELETE FROM transcript_index_unit_v1 WHERE projection = ?", (existing,)
            )
            backend.execute("DELETE FROM transcript_index_v1 WHERE id = ?", (existing,))
        if not event_rows:
            return
        projection = backend.insert_returning_id(
            "INSERT INTO transcript_index_v1(tenant_id, principal_id, namespace, name) "
            "VALUES (?, ?, ?, ?)",
            (*scope.as_tuple(), name),
        )
        postings: dict[str, bytearray] = defaultdict(bytearray)
        byte_count = witness_id = unit_id = 0
        now_key = now_utc_iso()
        for offset in range(0, len(event_rows), 256):
            batch = event_rows[offset : offset + 256]
            evidence = load_transcript_sources(
                backend, batch, scope=scope, now_key=now_key, complete=False
            )
            witnesses = []
            units = []
            for event in batch:
                for source in evidence.get(event, ()):
                    byte_count += len(source.verbatim_span.encode())
                    if byte_count > MAX_SOURCE_BYTES:
                        raise ValueError("Verified transcript projection exceeds 64 MiB")
                    witnesses.append(
                        (
                            projection,
                            witness_id,
                            event,
                            source.message_id,
                            source.span_start,
                            source.span_end,
                        )
                    )
                    for part, unit in enumerate(_units(source.verbatim_span)):
                        if unit_id >= MAX_UNITS:
                            raise ValueError(f"Verified transcript exceeds {MAX_UNITS:,} units")
                        counts = Counter(_WORDS.findall(unit.casefold()))
                        for term, frequency in counts.items():
                            postings[term].extend(_POSTING.pack(unit_id, frequency))
                        units.append(
                            (
                                projection,
                                witness_id,
                                unit_id,
                                part,
                                counts.total(),
                                len(unit.encode()) + 1,
                                _digest(unit),
                            )
                        )
                        unit_id += 1
                    witness_id += 1
            backend.executemany(
                "INSERT INTO transcript_index_witness_v1 VALUES (?, ?, ?, ?, ?, ?)", witnesses
            )
            backend.executemany(
                "INSERT INTO transcript_index_unit_v1 VALUES (?, ?, ?, ?, ?, ?, ?)", units
            )
        backend.executemany(
            "INSERT INTO transcript_index_term_v1 VALUES (?, ?, ?)",
            ((projection, _digest(term), blob) for term, blob in postings.items()),
        )


def _eligible_units(
    backend: DatabaseBackend,
    projection: int,
    scope: MemoryScope,
    now_key: str,
    ordinal: int | None = None,
):
    scoped = scope.as_tuple()
    constraint = "" if ordinal is None else " AND u.ordinal = ?"
    params = () if ordinal is None else (ordinal,)
    # Persisted witnesses carry no authority. Apply the same scoped lifecycle filters as
    # the source verifier, then run the verifier itself for any text we may return.
    return backend.fetchall(
        "SELECT u.ordinal, u.part, u.words, u.bytes, u.digest, "
        "w.event_row, w.message_id, w.span_start, w.span_end "
        "FROM transcript_index_witness_v1 w "
        "JOIN source_events e ON e.id = w.event_row "
        "JOIN transcript_index_unit_v1 u ON u.projection = w.projection AND u.witness = w.ordinal "
        f"WHERE u.projection = ?{constraint} AND {scope_sql('e')} "
        "AND EXISTS (SELECT 1 FROM memory_provenance p JOIN memory_frames f ON f.id = p.frame_id "
        "WHERE p.source_event_id = e.id AND p.source_type = e.source_type "
        "AND p.source_ref = e.source_ref AND p.message_id IS w.message_id "
        "AND ((p.span_start = w.span_start AND p.span_end = w.span_end) "
        "OR (p.span_start IS NULL AND p.span_end IS NULL)) AND p.span_verified = 1 "
        f"AND {scope_sql('p')} AND {scope_sql('f')} AND {eligible_sql('f')}) "
        f"AND NOT EXISTS (SELECT 1 FROM source_retractions r WHERE {scope_sql('r')} "
        "AND r.source_ref = e.source_ref) "
        f"AND NOT EXISTS (SELECT 1 FROM source_events newer WHERE {scope_sql('newer')} "
        "AND newer.event_id = e.event_id AND newer.revision > e.revision)",
        (projection, *params, *scoped, *scoped, *scoped, now_key, *scoped, *scoped),
    )


@contextmanager
def _read_snapshot(backend: DatabaseBackend):
    # A SQLite savepoint starts a deferred transaction or nests inside the caller's
    # transaction. WAL readers can share this snapshot while another connection writes.
    backend.execute("SAVEPOINT transcript_recall")
    try:
        yield
    finally:
        backend.execute("RELEASE transcript_recall")


def recall_index(
    backend: DatabaseBackend, name: str, query: str, *, scope: MemoryScope, max_bytes: int
) -> str:
    _validate(backend, name, scope)
    if type(max_bytes) is not int or not 0 <= max_bytes <= MAX_PACKET_BYTES:
        raise ValueError("max_bytes must be an integer between 0 and 4096")
    words = set(_WORDS.findall(query.casefold()))
    terms = sorted(words - _STOP or words)
    if not max_bytes or not terms:
        return ""
    with _read_snapshot(backend):
        if not backend.scalar("SELECT 1 FROM sqlite_master WHERE name = 'transcript_index_v1'"):
            return ""
        projection = backend.scalar(
            f"SELECT id FROM transcript_index_v1 WHERE {scope_sql()} AND name = ?",
            (*scope.as_tuple(), name),
        )
        if projection is None:
            return ""
        postings = []
        for term in terms:
            blob = backend.scalar(
                "SELECT postings FROM transcript_index_term_v1 WHERE projection = ? AND term = ?",
                (projection, _digest(term)),
            )
            if blob:
                postings.append(blob)
        if not postings:
            return ""
        now_key = now_utc_iso()
        ordinal, _ = _POSTING.unpack_from(postings[0])
        # A single distinct hit cannot be outranked. Each term has one posting per unit.
        if all(
            len(blob) == _POSTING.size and _POSTING.unpack(blob)[0] == ordinal for blob in postings
        ):
            rows = _eligible_units(backend, projection, scope, now_key, ordinal)
            if not rows:
                return ""
            return _verified_packet(
                backend, [ordinal], {ordinal: rows[0]}, scope, now_key, max_bytes
            )
        available = {r["ordinal"]: r for r in _eligible_units(backend, projection, scope, now_key)}
        if not available:
            return ""
        average = sum(row["words"] for row in available.values()) / len(available) or 1
        scores: dict[int, float] = defaultdict(float)
        for blob in postings:
            matches = [(i, f) for i, f in _POSTING.iter_unpack(blob) if i in available]
            idf = math.log1p((len(available) - len(matches) + 0.5) / (len(matches) + 0.5))
            for index, frequency in matches:
                norm = 1.2 * (0.25 + 0.75 * available[index]["words"] / average)
                scores[index] += idf * frequency * 2.2 / (frequency + norm)
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        return _verified_packet(backend, ranked, available, scope, now_key, max_bytes)


def _verified_packet(backend, ranked, available, scope, now_key, max_bytes):
    room = max_bytes + 1
    selected = {}
    resolved = {}
    for offset in range(0, len(ranked), 16):
        if room <= 1:
            break
        batch = ranked[offset : offset + 16]
        events = tuple(
            dict.fromkeys(
                available[i]["event_row"]
                for i in batch
                if available[i]["bytes"] <= room and available[i]["event_row"] not in resolved
            )
        )
        evidence = load_transcript_sources(
            backend, events, scope=scope, now_key=now_key, complete=False
        )
        for event in events:
            resolved[event] = {
                (w.message_id, w.span_start, w.span_end): tuple(_units(w.verbatim_span))
                for w in evidence.get(event, ())
            }
        for index in batch:
            row = available[index]
            if row["bytes"] > room:
                continue
            pointer = (row["message_id"], row["span_start"], row["span_end"])
            parts = resolved.get(row["event_row"], {}).get(pointer, ())
            if row["part"] < len(parts):
                excerpt = parts[row["part"]]
                if len(excerpt.encode()) + 1 == row["bytes"] and _digest(excerpt) == row["digest"]:
                    selected[index] = excerpt
                    room -= row["bytes"]
    return "\n".join(selected[i] for i in sorted(selected))
