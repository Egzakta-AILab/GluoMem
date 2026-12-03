"""Select and budget source passages for a caller's evidence request."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from gluomem.context.source_evidence import render_source_context
from gluomem.search.sources import SourceEvidence, format_source_evidence

_WORD = re.compile(r"[^\W_]+")
_STOP = frozenset(
    "a an and are as at be by can did do does for from had has have how i in is it "
    "me of on or please show tell than that the their this to was were what when "
    "where which who will with would you".split()
)


@dataclass(frozen=True, slots=True)
class EvidenceCandidate:
    """A passage verified in the caller's authorized scope, with optional ranking hints."""

    frame_id: int
    source: SourceEvidence
    event_time: str | None = None
    subjects: tuple[str, ...] = ()
    field: str | None = None
    historical: bool = False
    frame_text: str = ""


@dataclass(frozen=True, slots=True)
class EvidenceSelection:
    candidates: tuple[EvidenceCandidate, ...]
    rendered: str


def evidence_terms(text: str) -> tuple[str, ...]:
    """Extract distinct searchable terms in their original order."""
    return tuple(dict.fromkeys(word for word in _words(text) if word not in _STOP))


def _words(text: str) -> tuple[str, ...]:
    return tuple(_WORD.findall(text.casefold()))


def _has_phrase(words: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    return any(words[i : i + len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1))


def _render(candidates: Sequence[EvidenceCandidate]) -> str:
    active = [(item.source, item.event_time) for item in candidates if not item.historical]
    historical = [(item.source, item.event_time) for item in candidates if item.historical]
    if not historical:
        return render_source_context(active)
    lines = [format_source_evidence(source, event_time=date) for source, date in active]
    lines.append("Superseded evidence")
    lines.extend(format_source_evidence(source, event_time=date) for source, date in historical)
    return "\n".join(lines)


class _EvidencePack:
    def __init__(self, max_bytes: int) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        self.max_bytes = max_bytes
        self.selected: list[EvidenceCandidate] = []
        self.rendered = ""
        self.seen: set[tuple[str, int, str | None, str | None, str, bool]] = set()

    def add(self, candidate: EvidenceCandidate) -> bool:
        source = candidate.source
        key = (
            source.event_id,
            source.revision,
            source.message_id,
            candidate.event_time,
            source.verbatim_span,
            candidate.historical,
        )
        if key in self.seen:
            return True
        proposed = _render((*self.selected, candidate))
        if len(proposed.encode("utf-8")) > self.max_bytes:
            return False
        self.seen.add(key)
        self.selected.append(candidate)
        self.rendered = proposed
        return True

    def result(self) -> EvidenceSelection:
        return EvidenceSelection(
            tuple(replace(item, frame_text="") for item in self.selected), self.rendered
        )


def pack_evidence(
    candidates: Sequence[EvidenceCandidate], *, max_bytes: int = 4096
) -> EvidenceSelection:
    """Fit whole verified active passages using an existing recall ranking."""
    pack = _EvidencePack(max_bytes)
    for candidate in candidates:
        if not candidate.historical:
            pack.add(candidate)
    return pack.result()


def select_evidence(
    query: str,
    candidates: Sequence[EvidenceCandidate],
    *,
    subject: str | None = None,
    fields: Sequence[str] = (),
    include_history: bool = False,
    max_bytes: int = 4096,
) -> EvidenceSelection:
    """Rank verified candidates and fit complete rendered passages in a UTF-8 byte budget.

    An explicit subject restricts results to candidates that mention it in the passage or
    frame, or carry an exact caller-provided subject label. Fields prefer matching labels,
    then fall back to passage and frame wording. The query also works without any hints.
    """
    pack = _EvidencePack(max_bytes)
    subject_words = _words(subject or "")
    field_words = tuple(dict.fromkeys(words for field in fields if (words := _words(field))))
    query_words = set(evidence_terms(query)).difference(subject_words)
    ranked = []
    for candidate in candidates:
        if candidate.historical and not include_history:
            continue
        quote = _words(candidate.source.verbatim_span)
        frame = _words(candidate.frame_text)
        subject_score = 0
        if subject_words:
            subject_score = max(
                3
                * (
                    _has_phrase(quote, subject_words)
                    or any(_words(label) == subject_words for label in candidate.subjects)
                ),
                2 * _has_phrase(frame, subject_words),
            )
            if not subject_score:
                continue
        quote_set, frame_set = set(quote), set(frame)
        label = _words(candidate.field or "")
        matches = tuple(
            4
            if label == field
            else 3
            if _has_phrase(quote, field)
            else 2
            if _has_phrase(frame, field)
            else 1
            if set(field).issubset(quote_set | frame_set)
            else 0
            for field in field_words
        )
        relevance = 2 * len(query_words & quote_set) + len(query_words & frame_set)
        if not subject_score and not any(matches) and not relevance:
            continue
        rank = (max(matches, default=0), subject_score, relevance, not candidate.historical)
        ranked.append((rank, matches, candidate))
    ranked.sort(key=lambda entry: entry[0], reverse=True)

    covered: set[int] = set()

    def add(candidate: EvidenceCandidate, matches: tuple[int, ...]) -> bool:
        if pack.add(candidate):
            covered.update(index for index, score in enumerate(matches) if score)
            return True
        return False

    for index in range(len(field_words)):
        if index in covered:
            continue
        for _, matches, candidate in sorted(ranked, key=lambda entry: -entry[1][index]):
            if not matches[index] or add(candidate, matches):
                break
    for _, _, candidate in ranked:
        pack.add(candidate)
    return pack.result()
