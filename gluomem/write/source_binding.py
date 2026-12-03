"""Stdlib-only source-binding, lexical quote alignment, and role attribution helpers."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

FrameSourceName = Literal[
    "user_stated",
    "agent_inferred",
    "tool_verified",
    "system",
    "import",
    "personal",
    "team_sync",
    "workspace",
]

_CHAT_ROLE_TO_FRAME_SOURCE: dict[str, FrameSourceName] = {
    "user": "user_stated",
    "assistant": "agent_inferred",
    "tool": "tool_verified",
    "system": "system",
}


@dataclass(frozen=True, slots=True)
class MessageSegment:
    """Lightweight view of one source event message segment."""

    message_id: str
    role: str
    content: str
    timestamp: str | None = None


@dataclass(frozen=True, slots=True)
class BoundProvenance:
    """Resolved per-claim source binding, attribution, and quote verification metadata."""

    message_id: str | None
    message_role: str | None
    frame_source: FrameSourceName
    observed_at: str | None
    event_time: str | None
    verbatim_span: str
    span_verified: bool


def _is_lexical_char(ch: str) -> bool:
    """Return True if ``ch`` is a Unicode letter, number, combining mark, or underscore."""
    return ch == "_" or unicodedata.category(ch)[0] in ("L", "N", "M")


def aligned_quote_start(source: str, quote: str) -> int | None:
    """Locate a verbatim quote on Unicode lexical boundaries.

    Allows interior hyphens and apostrophes (``-'’``) while rejecting accidental
    mid-word substring matches (e.g. ``'cat'`` inside ``'category'`` or ``'54'``
    inside ``'5432'``).
    """
    if not source or not quote or not quote.strip():
        return None
    qlen = len(quote)
    slen = len(source)
    if qlen > slen:
        return None
    starts_lex = _is_lexical_char(quote[0])
    ends_lex = _is_lexical_char(quote[-1])

    start = 0
    while True:
        pos = source.find(quote, start)
        if pos < 0:
            return None
        end = pos + qlen
        left_ok = not starts_lex or pos == 0 or not _is_lexical_char(source[pos - 1])
        right_ok = not ends_lex or end == slen or not _is_lexical_char(source[end])
        if left_ok and right_ok:
            return pos
        start = pos + 1


def validate_quote_alignment(source: str, quote: str) -> bool:
    return aligned_quote_start(source, quote) is not None


def _normalize_message_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if len(cleaned) >= 2 and cleaned[0] == "[" and cleaned[-1] == "]":
        cleaned = cleaned[1:-1].strip()
    return cleaned or None


def map_frame_source(
    source_type: str,
    message_role: str | None,
    default_frame_source: FrameSourceName,
) -> FrameSourceName:
    """Map ``(source_type, message_role)`` to the attributed ``FrameSource``."""
    if source_type == "chat_turn":
        if message_role is None:
            return "user_stated"
        return _CHAT_ROLE_TO_FRAME_SOURCE.get(message_role.strip().lower(), "agent_inferred")
    return default_frame_source


def resolve_claim_provenance(
    *,
    raw_message_id: str | None,
    raw_verbatim_span: str,
    event_date_iso: str | None,
    source_type: str,
    default_frame_source: FrameSourceName,
    messages: Sequence[MessageSegment],
    event_content: str | None = None,
    event_time: str | None = None,
    event_created_at: str | None = None,
    default_mid: str | None = None,
) -> BoundProvenance:
    """Bind one LLM-extracted claim to its originating message, role, time, and verified quote.

    Never copies ``observed_at`` or message timestamps into ``event_time`` and never
    fabricates ``verbatim_span`` from claim text when quote alignment fails.
    """
    non_empty = [m for m in messages if m.content.strip()]
    msg_by_id = {m.message_id: m for m in non_empty}

    eff_default_mid = default_mid
    if eff_default_mid is None and non_empty:
        non_assistant = [m.message_id for m in non_empty if m.role != "assistant"]
        if len(non_assistant) == 1:
            eff_default_mid = non_assistant[0]
        elif not non_assistant and len(non_empty) == 1:
            eff_default_mid = non_empty[0].message_id

    raw_span = raw_verbatim_span.strip()
    cand_mid = _normalize_message_id(raw_message_id)
    mid: str | None
    if cand_mid is not None and cand_mid in msg_by_id:
        mid = cand_mid
    elif raw_span and non_empty:
        aligned = [m.message_id for m in non_empty if validate_quote_alignment(m.content, raw_span)]
        if len(aligned) == 1:
            mid = aligned[0]
        else:
            mid = eff_default_mid if not aligned else None
    else:
        mid = eff_default_mid

    matched_msg = msg_by_id.get(mid) if mid is not None else None
    message_role = matched_msg.role if matched_msg is not None else None
    if source_type == "chat_turn" and non_empty and matched_msg is None:
        frame_source: FrameSourceName = "agent_inferred"
    else:
        frame_source = map_frame_source(source_type, message_role, default_frame_source)

    if matched_msg is not None and matched_msg.timestamp:
        observed_at = matched_msg.timestamp
    else:
        observed_at = event_time or event_created_at

    if matched_msg is not None:
        target_source_text = matched_msg.content
    elif non_empty:
        # A verbatim citation needs one attributable message.
        target_source_text = ""
    else:
        target_source_text = (event_content or "").strip()

    if raw_span and validate_quote_alignment(target_source_text, raw_span):
        verbatim_span = raw_span
        span_verified = True
    else:
        verbatim_span = ""
        span_verified = False

    return BoundProvenance(
        message_id=mid,
        message_role=message_role,
        frame_source=frame_source,
        observed_at=observed_at,
        event_time=event_date_iso,
        verbatim_span=verbatim_span,
        span_verified=span_verified,
    )


__all__ = [
    "BoundProvenance",
    "FrameSourceName",
    "MessageSegment",
    "aligned_quote_start",
    "map_frame_source",
    "resolve_claim_provenance",
    "validate_quote_alignment",
]
