"""Opt-in lookup for a caller asking about a retained prior version."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from gluomem.search.sources import format_source_evidence

if TYPE_CHECKING:
    from gluomem.client.sdk import EmbeddedMemoryClient

_PAST_VERSION = re.compile(
    r"\b(?:previous|prior|earlier|former|original|old)\b"
    r"|\bbefore\b[^.!?;]{0,50}\b(?:chang\w*|updat\w*|replac\w*|switch\w*|correct\w*)\b"
    r"|\b(?:used to|previously in effect)\b",
    re.IGNORECASE,
)
_MAX_BYTES = 2048


def previous_evidence(
    client: EmbeddedMemoryClient,
    request: str,
    *,
    subject: str | None,
    fields: Sequence[str] = (),
    now_iso: str | None = None,
) -> str:
    """Return whole verified prior passages for an explicitly scoped request.

    The caller opts in by invoking this helper and supplying the subject. Recall
    resolves authorization, provenance, retention and withdrawals as usual.
    The remaining packet capacity is reserved for ordinary active evidence.
    """
    if not subject or not subject.strip() or not _PAST_VERSION.search(request):
        return ""
    selection = client.recall_evidence(
        request,
        subject=subject,
        fields=fields,
        include_history=True,
        max_bytes=4096,
        now_iso=now_iso,
    )
    parts = []
    remaining = _MAX_BYTES
    for candidate in selection.candidates:
        if not candidate.historical:
            continue
        line = (
            "Superseded historical evidence | "
            + format_source_evidence(candidate.source, event_time=candidate.event_time)
            + "\n"
        )
        size = len(line.encode("utf-8"))
        if size <= remaining:
            parts.append(line)
            remaining -= size
    return "".join(parts)
