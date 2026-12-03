"""Rank a bounded transcript projection using local BM25 over chronological units."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from statistics import fmean
from typing import TYPE_CHECKING

from gluomem.search.sources import load_transcript_sources
from gluomem.timeutil import now_utc_iso, utc_key

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from gluomem.search.sources import RecallSource
    from gluomem.storage.backend import DatabaseBackend
    from gluomem.storage.scope import MemoryScope

MAX_PACKET_BYTES = 4096
MAX_SOURCE_BYTES = 256 * 1024
MAX_SOURCE_EVENTS = 512
_MAX_UNIT_BYTES = 1000
_TURN = re.compile(r"^\[\d{4}-\d{2}-\d{2}\]\s+[^:\n]{1,40}:")
_WORDS = re.compile(r"[^\W_]+")
_STOP = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i in is "
    "it its me my of on or s she t that the their them they this to us was we were what when "
    "where which who will with would you your".split()
)


def _bounded(text: str, max_bytes: int = _MAX_UNIT_BYTES) -> Iterator[str]:
    while len(text.encode()) > max_bytes:
        prefix = text.encode()[:max_bytes].decode(errors="ignore")
        cut = max(prefix.rfind(" "), prefix.rfind("\n"))
        if cut < len(prefix) // 2:
            cut = len(prefix)
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def _units(text: str) -> Iterator[str]:
    turn: list[str] = []
    for line in text.split("\n"):
        if _TURN.match(line):
            if turn:
                yield from _bounded("\n".join(turn).strip())
            turn = [line]
        elif turn:
            turn.append(line)
        elif line.strip():
            yield from _bounded(line.strip())
    if turn:
        yield from _bounded("\n".join(turn).strip())


def _packet(query: str, units: Sequence[str], max_bytes: int) -> str:
    words = set(_WORDS.findall(query.casefold()))
    query_terms = words - _STOP or words
    if not query_terms or not units:
        return ""
    lengths = []
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, unit in enumerate(units):
        counts = Counter(_WORDS.findall(unit.casefold()))
        lengths.append(counts.total())
        for term in query_terms & counts.keys():
            postings[term].append((index, counts[term]))
    scores = _bm25(lengths, postings)
    chosen = []
    room = max_bytes + 1
    for index in sorted(scores, key=lambda i: (-scores[i], i)):
        size = len(units[index].encode()) + 1
        if size <= room:
            chosen.append(index)
            room -= size
    return "\n".join(units[index] for index in sorted(chosen))


def _bm25(lengths: Sequence[int], postings: dict[str, list[tuple[int, int]]]) -> dict[int, float]:
    if not lengths:
        return {}
    average = fmean(lengths) or 1
    scores: dict[int, float] = defaultdict(float)
    for term in sorted(postings):
        matches = postings[term]
        idf = math.log1p((len(lengths) - len(matches) + 0.5) / (len(matches) + 0.5))
        for index, frequency in matches:
            normalizer = 1.2 * (0.25 + 0.75 * lengths[index] / average)
            scores[index] += idf * frequency * 2.2 / (frequency + normalizer)
    return scores


def _validate_request(event_rows: tuple[int, ...], max_bytes: int) -> None:
    if type(max_bytes) is not int or not 0 <= max_bytes <= MAX_PACKET_BYTES:
        raise ValueError("max_bytes must be an integer between 0 and 4096")
    if len(event_rows) > MAX_SOURCE_EVENTS or any(
        type(row) is not int or row < 1 for row in event_rows
    ):
        raise ValueError("Supply up to 512 positive source event row IDs")
    if len(set(event_rows)) != len(event_rows):
        raise ValueError("Source event row IDs must be distinct")


def _projection_units(
    event_rows: tuple[int, ...], evidence: dict[int, list[RecallSource]], *, join_pages: bool
) -> list[str]:
    return [
        unit
        for segment in _projection_segments(event_rows, evidence, join_pages=join_pages)
        for unit in segment
    ]


def _projection_segments(
    event_rows: tuple[int, ...], evidence: dict[int, list[RecallSource]], *, join_pages: bool
) -> Iterator[tuple[str, ...]]:
    source_bytes = sum(
        len(witness.verbatim_span.encode())
        for witnesses in evidence.values()
        for witness in witnesses
    )
    if source_bytes > MAX_SOURCE_BYTES:
        raise ValueError("Verified transcript projection exceeds 256 KiB")
    pages = []
    for event_row in event_rows:
        witnesses = evidence.get(event_row, [])
        if join_pages and len(witnesses) == 1:
            pages.append(witnesses[0].verbatim_span)
            continue
        if join_pages:
            # A missing or ambiguous page ends the continuous source segment.
            if pages:
                yield tuple(_units("".join(pages)))
            pages.clear()
            continue
        for witness in witnesses:
            yield tuple(_units(witness.verbatim_span))
    if pages:
        yield tuple(_units("".join(pages)))


def recall_transcript(
    backend: DatabaseBackend,
    query: str,
    event_rows: tuple[int, ...],
    *,
    scope: MemoryScope,
    join_pages: bool,
    max_bytes: int,
    rank_adjacent: bool = False,
) -> str:
    _validate_request(event_rows, max_bytes)
    if not max_bytes or not query.strip():
        return ""
    if rank_adjacent:
        return _recall_adjacent(backend, query, event_rows, scope, join_pages, max_bytes)
    evidence = load_transcript_sources(
        backend, event_rows, scope=scope, now_key=utc_key(now_utc_iso()), complete=join_pages
    )
    return _packet(query, _projection_units(event_rows, evidence, join_pages=join_pages), max_bytes)


def _recall_adjacent(
    backend: DatabaseBackend,
    query: str,
    event_rows: tuple[int, ...],
    scope: MemoryScope,
    join_pages: bool,
    max_bytes: int,
) -> str:
    import numpy as np

    from gluomem.search.semantic_transcript import (
        _ADJACENT_WEIGHT,
        MAX_SEMANTIC_UNITS,
        _lexical,
        _units_and_neighbors,
    )
    from gluomem.search.transcript_index import _read_snapshot

    if backend.dialect != "sqlite":
        raise ValueError("Adjacent transcript recall requires embedded SQLite")
    with _read_snapshot(backend):
        evidence = load_transcript_sources(
            backend, event_rows, scope=scope, now_key=now_utc_iso(), complete=join_pages
        )
        segments = tuple(_projection_segments(event_rows, evidence, join_pages=join_pages))
    units, neighbors = _units_and_neighbors(segments)
    if not units:
        return ""
    if len(units) > MAX_SEMANTIC_UNITS:
        raise ValueError(f"Adjacent transcript projection exceeds {MAX_SEMANTIC_UNITS:,} units")
    lexical = _lexical(query, units)
    adjusted = lexical.copy()
    adjusted[1:] += _ADJACENT_WEIGHT * lexical[:-1] * neighbors
    adjusted[:-1] += _ADJACENT_WEIGHT * lexical[1:] * neighbors
    chosen = []
    for index in np.argsort(-adjusted, kind="stable"):
        if adjusted[index] <= 0:
            break
        size = len(units[index].encode()) + 1
        if size <= max_bytes:
            chosen.append(index)
            max_bytes -= size
    return "".join(f"{units[index]}\n" for index in sorted(chosen))
