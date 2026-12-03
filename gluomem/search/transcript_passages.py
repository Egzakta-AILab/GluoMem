"""Pack character-ranked verified passages beside live native scoped evidence."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import sqrt
from typing import TYPE_CHECKING

from gluomem.search.sources import format_source_evidence, load_transcript_sources
from gluomem.search.transcript import _WORDS, _bm25, _projection_units, _validate_request
from gluomem.search.transcript_index import _read_snapshot
from gluomem.timeutil import now_utc_iso, utc_key

if TYPE_CHECKING:
    from collections.abc import Callable

    from gluomem.client.models import RecallResponse, RecallSourceModel
    from gluomem.search.sources import RecallSource
    from gluomem.storage.backend import DatabaseBackend
    from gluomem.storage.scope import MemoryScope


def _grams(word: str) -> Counter[str]:
    padded = f" {word} "
    return Counter(
        padded[i : i + width] for width in (3, 4) for i in range(len(padded) - width + 1)
    )


def _character_scores(query: str, units: list[str]) -> dict[int, float]:
    terms = {gram for word in _WORDS.findall(query.casefold()) for gram in _grams(word)}
    if not terms or not units:
        return {}
    counts: dict[str, Counter[str]] = {}
    lengths = []
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, unit in enumerate(units):
        matches: Counter[str] = Counter()
        length = 0
        for word, frequency in Counter(_WORDS.findall(unit.casefold())).items():
            if word not in counts:
                counts[word] = _grams(word)
            grams = counts[word]
            length += grams.total() * frequency
            for gram in terms.intersection(grams):
                matches[gram] += grams[gram] * frequency
        lengths.append(length)
        for gram, frequency in matches.items():
            postings[gram].append((index, frequency))
    return _bm25(lengths, postings)


def _character_packet(query: str, units: list[str], room: int, excluded: set[str]) -> str:
    if room <= 0:
        return ""
    scores = _character_scores(query, units)
    sizes = [len(unit.encode()) + 1 for unit in units]
    selected = []
    for index in sorted(scores, key=lambda i: (-scores[i] / sqrt(sizes[i]), i)):
        if sizes[index] <= room and units[index] not in excluded:
            selected.append(index)
            room -= sizes[index]
    return "".join(f"{units[i]}\n" for i in sorted(selected))


def _source_key(source: RecallSource | RecallSourceModel) -> tuple[str, int, str, str | None]:
    return source.event_id, source.revision, source.source_ref, source.message_id


def _verified_native(
    result: RecallResponse,
    evidence: dict[int, list[RecallSource]],
) -> list[tuple[RecallSourceModel, str | None]]:
    if result.abstained:
        return []
    current = defaultdict(list)
    for witnesses in evidence.values():
        for witness in witnesses:
            current[_source_key(witness)].append(witness)
    native = []
    seen = set()
    for hit in result.hits:
        for source in hit.sources:
            if not any(
                witness.span_start <= source.span_start <= source.span_end <= witness.span_end
                and witness.verbatim_span[
                    source.span_start - witness.span_start : source.span_end - witness.span_start
                ]
                == source.verbatim_span
                for witness in current[_source_key(source)]
            ):
                continue
            pointer = (_source_key(source), source.span_start, source.span_end)
            if pointer in seen:
                continue
            native.append((source, hit.frame.event_time))
            seen.add(pointer)
    return native


def _verified_prefix(
    native: list[tuple[RecallSourceModel, str | None]], budget: int
) -> tuple[str, set[str]]:
    lines = []
    excerpts = set()
    for source, event_time in native:
        line = format_source_evidence(source, event_time=event_time)
        size = len(line.encode()) + bool(lines)
        if size > budget:
            return "\n".join(lines), excerpts
        lines.append(line)
        budget -= size
        excerpts.add(source.verbatim_span)
    return "\n".join(lines), excerpts


def recall_passages(
    backend: DatabaseBackend,
    query: str,
    event_rows: tuple[int, ...],
    *,
    scope: MemoryScope,
    join_pages: bool,
    max_bytes: int,
    now_iso: str | None,
    native_recall: Callable[[], RecallResponse] | None,
) -> str:
    _validate_request(event_rows, max_bytes)
    if backend.dialect != "sqlite":
        raise ValueError("Transcript passage recall requires embedded SQLite")
    if not max_bytes or not event_rows or not query.strip():
        return ""
    with _read_snapshot(backend):
        now = now_utc_iso()
        if now_iso is not None:
            now = max(now, utc_key(now_iso))
        evidence = load_transcript_sources(
            backend, event_rows, scope=scope, now_key=now, complete=join_pages
        )
        units = _projection_units(event_rows, evidence, join_pages=join_pages)
        native = _verified_native(native_recall(), evidence) if native_recall and units else []
        if not native:
            return _character_packet(query, units, max_bytes, set())
        prefix, excluded = _verified_prefix(native, max_bytes // 2)
        remainder = max_bytes - len(prefix.encode()) - bool(prefix)
        source = _character_packet(query, units, remainder, excluded)
        return "\n".join(item for item in (prefix, source) if item)
