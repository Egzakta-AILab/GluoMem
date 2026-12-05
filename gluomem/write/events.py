"""Scoped SourceEvent ingestion with single-pass extraction, consolidation, and provenance."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, assert_never

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from gluomem.config.app_config import AppConfig, KgConfig, load_config
from gluomem.frames import lifecycle as frame_lifecycle
from gluomem.frames.content_hash import content_hash, suppression_key
from gluomem.frames.eligibility import is_recall_eligible
from gluomem.frames.expiry import episode_expiry
from gluomem.frames.generation import bump_scope_generation
from gluomem.frames.provenance import (
    ProvenanceRecord,
    get_frames_provenance,
    is_suppressed_by_tombstone,
    redact_event_payload,
)
from gluomem.frames.provenance import (
    TombstoneReason as TombstoneReason,
)
from gluomem.frames.provenance import (
    get_frame_provenance as get_frame_provenance,
)
from gluomem.frames.review import (
    ReviewAction as ReviewAction,
)
from gluomem.frames.review import (
    list_review_queue as list_review_queue,
)
from gluomem.frames.review import (
    pin_memory as pin_memory,
)
from gluomem.frames.review import (
    promote_episode_to_fact as promote_episode_to_fact,
)
from gluomem.frames.review import (
    review_memory as review_memory,
)
from gluomem.frames.source_fences import assert_source_not_retracted
from gluomem.frames.store import FrameSource
from gluomem.llm.fake import NullExtractors
from gluomem.llm.outputs import (
    CognifyResult,
    ConsolidationDecision,
    ExtractionLengthError,
    Extractors,
    KGEntity,
    KGRelation,
    StoredCandidate,
)
from gluomem.search.sanitize import sanitize
from gluomem.storage.scope import (
    FrameStatus,
    MemoryKind,
    MemoryScope,
    resolve_scope,
    scope_sql,
)
from gluomem.timeutil import now_utc_iso, parse_utc, to_storage
from gluomem.write import gate as write_gate
from gluomem.write.cognify import (
    link_and_retire_resolved,
    resolve_cognify_result,
    store_pending_cognify,
)
from gluomem.write.gate import Scanner, make_scanner
from gluomem.write.source_binding import (
    MessageSegment,
    aligned_quote_start,
    map_frame_source,
    resolve_claim_provenance,
)

if TYPE_CHECKING:
    from gluomem.frames.store import Frame, FrameStore, _PreparedIndex
    from gluomem.kg.graph import KnowledgeGraph
    from gluomem.storage.backend import DatabaseBackend

SourceType = Literal[
    "chat_turn",
    "document",
    "doc_chunk",
    "explicit_memory",
    "tool_result",
    "tool_output",
    "import",
]

_SOURCE_TYPE_TO_FRAME_SOURCE: dict[str, FrameSource] = {
    "chat_turn": "user_stated",
    "document": "import",
    "doc_chunk": "import",
    "explicit_memory": "user_stated",
    "tool_result": "tool_verified",
    "tool_output": "tool_verified",
    "import": "import",
}

_CONSOLIDATION_RRF_K = 60
_IN_BATCH_COSINE_THRESHOLD = 0.55
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_CONSOLIDATION_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "from",
        "by",
        "about",
        "and",
        "or",
        "but",
        "not",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "user",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "they",
        "them",
        "their",
        "has",
        "have",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "can",
        "could",
        "should",
    }
)


class SourceEventMessage(BaseModel):
    """A single conversational or document segment inside a SourceEvent."""

    model_config = ConfigDict(extra="forbid")

    message_id: str
    role: str = "user"
    content: str
    timestamp: str | None = None
    participant_id: str | None = Field(default=None, min_length=1, max_length=256)


class SourceEvent(BaseModel):
    """Scoped, idempotent ingestion envelope."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    event_id: str
    revision: int = Field(default=1, ge=1)
    source_type: SourceType = "chat_turn"
    source_ref: str
    scope: MemoryScope | None = None
    messages: list[SourceEventMessage] = Field(default_factory=list)
    content: str | None = None
    kind: MemoryKind | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    require_review: bool = False
    pinned: bool = False
    event_time: str | None = None
    created_at: str | None = None
    force_reassert: bool = False
    conflicts_with: int | None = None


@dataclass(frozen=True, slots=True)
class ExtractedClaim:
    """One atomic claim extracted from a source event."""

    content: str
    message_id: str | None
    kind: MemoryKind
    confidence: float
    event_time: str | None = None
    verbatim_span: str = ""
    entities: tuple[KGEntity, ...] = ()
    relations: tuple[KGRelation, ...] = ()
    message_role: str | None = None
    observed_at: str | None = None
    span_verified: bool = False
    frame_source: FrameSource | None = None
    span_start: int | None = None
    span_end: int | None = None


@dataclass(slots=True)
class IngestEventResult:
    """Outcome of ingesting a SourceEvent."""

    event_row_id: int
    event_id: str
    revision: int
    deduplicated: bool
    frames: list[Frame] = field(default_factory=list)
    provenance: list[ProvenanceRecord] = field(default_factory=list)
    suppressed_hashes: list[str] = field(default_factory=list)


def _direct_claims(
    event: SourceEvent,
    *,
    user_turns_only: bool = False,
    include_assistant: bool = False,
) -> list[ExtractedClaim]:
    """Direct claim pass-through when kind is explicitly provided or no extractor is active."""
    source_first_mode = user_turns_only or include_assistant
    effective_kind: MemoryKind = event.kind or ("episode" if source_first_mode else "fact")
    default_source = _SOURCE_TYPE_TO_FRAME_SOURCE[event.source_type]
    claims: list[ExtractedClaim] = []
    if event.messages:
        if user_turns_only and include_assistant:
            allowed_roles: tuple[str, ...] = ("user", "assistant", "tool")
        elif user_turns_only:
            allowed_roles = ("user",)
        else:
            allowed_roles = ("user", "system", "tool")
        for msg in event.messages:
            role = msg.role.strip().lower() if source_first_mode else msg.role
            if role not in allowed_roles:
                continue
            raw = msg.content.strip()
            if not raw:
                continue
            obs_raw = msg.timestamp or (event.event_time if source_first_mode else None)
            obs_raw = obs_raw or event.created_at
            claims.append(
                ExtractedClaim(
                    content=raw,
                    message_id=msg.message_id,
                    kind=effective_kind,
                    confidence=float(event.confidence),
                    event_time=(msg.timestamp or event.event_time)
                    if source_first_mode
                    else event.event_time,
                    verbatim_span=raw,
                    message_role=msg.role,
                    observed_at=to_storage(obs_raw) if obs_raw is not None else None,
                    span_verified=True,
                    frame_source=map_frame_source(event.source_type, role, default_source),
                    span_start=len(msg.content) - len(msg.content.lstrip()),
                    span_end=len(msg.content.rstrip()),
                )
            )
    elif event.content and event.content.strip():
        raw = event.content.strip()
        obs_raw = (event.event_time if user_turns_only else None) or event.created_at
        claims.append(
            ExtractedClaim(
                content=raw,
                message_id=None,
                kind=effective_kind,
                confidence=float(event.confidence),
                event_time=event.event_time,
                verbatim_span=raw,
                message_role=None,
                observed_at=to_storage(obs_raw) if obs_raw is not None else None,
                span_verified=True,
                frame_source=default_source,
                span_start=len(event.content) - len(event.content.lstrip()),
                span_end=len(event.content.rstrip()),
            )
        )
    return claims


def _format_event_source(event: SourceEvent) -> tuple[str, dict[str, str | None], str | None]:
    """Format eligible event segments into a single source string for LLM extraction."""
    msg_timestamps: dict[str, str | None] = {}
    default_mid: str | None = None
    if event.messages:
        lines: list[str] = []
        non_assistant_mids: list[str] = []
        all_mids: list[str] = []
        for msg in event.messages:
            if msg.role not in ("user", "assistant", "system", "tool"):
                continue
            raw = msg.content.strip()
            if not raw:
                continue
            msg_timestamps[msg.message_id] = msg.timestamp or event.event_time
            all_mids.append(msg.message_id)
            if msg.role != "assistant":
                non_assistant_mids.append(msg.message_id)
            labels = []
            if msg.participant_id is not None:
                labels.append(f"participant={json.dumps(msg.participant_id, ensure_ascii=False)}")
            if msg.timestamp:
                labels.append(f"observed_at={json.dumps(msg.timestamp)}")
            if labels:
                lines.append(
                    f"Message metadata for {json.dumps(msg.message_id)}: {', '.join(labels)}"
                )
            lines.append(f"[{msg.message_id}] {msg.role}: {raw}")
        if len(non_assistant_mids) == 1:
            default_mid = non_assistant_mids[0]
        elif not non_assistant_mids and len(all_mids) == 1:
            default_mid = all_mids[0]
        return "\n".join(lines), msg_timestamps, default_mid
    if event.content and event.content.strip():
        return event.content.strip(), msg_timestamps, None
    return "", msg_timestamps, None


def _active_extractors(extractors: Extractors | None) -> Extractors | None:
    if extractors is None or isinstance(extractors, NullExtractors):
        return None
    return extractors


def _message_segments(event: SourceEvent) -> list[MessageSegment]:
    segments: list[MessageSegment] = []
    for msg in event.messages:
        if msg.role not in ("user", "assistant", "system", "tool"):
            continue
        raw = msg.content.strip()
        if not raw:
            continue
        ts = to_storage(msg.timestamp) if msg.timestamp is not None else None
        segments.append(
            MessageSegment(
                message_id=msg.message_id,
                role=msg.role,
                content=raw,
                timestamp=ts,
            )
        )
    return segments


def _is_source_first_pin(event: SourceEvent, cfg: AppConfig) -> bool:
    return (
        cfg.write.source_first
        and event.source_type == "explicit_memory"
        and event.kind is not None
        and event.pinned
        and not event.require_review
        and event.content is not None
        and not event.messages
    )


def extract_event_claims_from_envelope(
    event: SourceEvent,
    *,
    extractors: Extractors | None = None,
    source_first: bool = False,
    source_first_include_assistant: bool = False,
) -> list[ExtractedClaim]:
    """Extract claims with quote positions relative to the original source."""
    if source_first and event.source_type == "chat_turn":
        claims = _direct_claims(
            event,
            user_turns_only=True,
            include_assistant=source_first_include_assistant,
        )
    else:
        claims = _extract_event_claims(event, _active_extractors(extractors))
    id_counts = Counter(msg.message_id for msg in event.messages)
    if any(count > 1 for count in id_counts.values()):
        return [
            replace(claim, span_start=None, span_end=None)
            if claim.message_id is not None and id_counts[claim.message_id] > 1
            else claim
            for claim in claims
        ]
    return claims


def _extract_event_claims(
    event: SourceEvent, active_ext: Extractors | None
) -> list[ExtractedClaim]:
    if (event.source_type == "explicit_memory" and event.kind is not None) or active_ext is None:
        return _direct_claims(event)

    ref_iso = event.event_time or event.created_at
    ref_dt = None
    if ref_iso:
        try:
            ref_dt = parse_utc(ref_iso)
        except ValueError:
            ref_dt = None

    def extract(
        part: SourceEvent, offsets: dict[str | None, int], depth: int
    ) -> list[ExtractedClaim]:
        source, _, default_mid = _format_event_source(part)
        if not source:
            return []
        try:
            specs = active_ext.extract_event_claims(source, reference_date=ref_dt)
        except ExtractionLengthError:
            # Bound the fan-out even if the provider always reports length.
            halves = _bisect_source(part) if depth < 4 else []
            if not halves:
                raise
        else:
            return _bind_claim_specs(part, specs, default_mid=default_mid, offsets=offsets)

        claims: list[ExtractedClaim] = []
        for child, mid, shift in halves:
            child_offsets = offsets if not shift else {**offsets, mid: offsets.get(mid, 0) + shift}
            claims.extend(extract(child, child_offsets, depth + 1))
        return claims

    return extract(event, {}, 0)


def _bisect_source(event: SourceEvent) -> list[tuple[SourceEvent, str | None, int]]:
    """Make ordered extraction views without changing message IDs or splitting a word."""
    messages = [
        m
        for m in event.messages
        if m.role in ("user", "assistant", "system", "tool") and m.content.strip()
    ]
    texts = [m.content for m in messages] if messages else [event.content or ""]
    total = sum(map(len, texts))
    middle = total // 2
    start = 0
    boundaries = []
    for text in texts[:-1]:
        start += len(text)
        boundaries.append(start)
    turn = min(range(len(boundaries)), key=lambda i: abs(boundaries[i] - middle), default=None)
    if turn is not None and abs(boundaries[turn] - middle) <= total // 4:
        cut = turn + 1
    else:
        i = sum(end < middle for end in boundaries)
        text = texts[i]
        pivot = middle - (boundaries[i - 1] if i else 0)
        lo, hi = len(text) - len(text.lstrip()), len(text.rstrip())
        # Prefer paragraph/sentence boundaries near the midpoint, then any whitespace.
        for pattern in (r"\n\s*\n|(?<=[.!?])\s+", r"\s+"):
            cuts = (
                m.end()
                for m in re.finditer(pattern, text)
                if lo < m.end() < hi and abs(m.end() - pivot) <= total // 4
            )
            pos = min(cuts, key=lambda p: abs(p - pivot), default=None)
            if pos is not None:
                if not messages:
                    return [
                        (event.model_copy(update={"content": text[:pos]}), None, 0),
                        (event.model_copy(update={"content": text[pos:]}), None, pos),
                    ]
                msg = messages[i]
                left = [*messages[:i], msg.model_copy(update={"content": text[:pos]})]
                right = [msg.model_copy(update={"content": text[pos:]}), *messages[i + 1 :]]
                return [
                    (
                        event.model_copy(update={"messages": left, "content": None}),
                        msg.message_id,
                        0,
                    ),
                    (
                        event.model_copy(update={"messages": right, "content": None}),
                        msg.message_id,
                        pos,
                    ),
                ]
        if turn is None:
            return []
        cut = turn + 1
    return [
        (event.model_copy(update={"messages": group, "content": None}), None, 0)
        for group in (messages[:cut], messages[cut:])
    ]


def _bind_claim_specs(
    event: SourceEvent,
    specs: Sequence[Any],
    *,
    default_mid: str | None = None,
    offsets: Mapping[str | None, int],
) -> list[ExtractedClaim]:
    """Bind raw ``ExtractedClaimSpec`` outputs to verified provenance on ``event``."""
    default_source = _SOURCE_TYPE_TO_FRAME_SOURCE[event.source_type]
    segments = _message_segments(event)
    sources = {m.message_id: m.content for m in event.messages}
    event_time_iso = to_storage(event.event_time) if event.event_time is not None else None
    created_at_iso = to_storage(event.created_at) if event.created_at is not None else None
    claims: list[ExtractedClaim] = []
    for spec in specs:
        text = spec.text.strip()
        if not text:
            continue
        ev_date_iso = to_storage(spec.event_date) if spec.event_date is not None else None
        bound = resolve_claim_provenance(
            raw_message_id=spec.message_id,
            raw_verbatim_span=spec.verbatim_span,
            event_date_iso=ev_date_iso,
            source_type=event.source_type,
            default_frame_source=default_source,
            messages=segments,
            event_content=event.content,
            event_time=event_time_iso,
            event_created_at=created_at_iso,
            default_mid=default_mid,
        )
        original = (
            sources.get(bound.message_id)
            if bound.message_id is not None
            else (event.content if not event.messages else None)
        )
        start = (
            aligned_quote_start(original, bound.verbatim_span)
            if original and bound.span_verified
            else None
        )
        if start is not None:
            start += offsets.get(bound.message_id, 0)
        claims.append(
            ExtractedClaim(
                content=text,
                message_id=bound.message_id,
                kind=event.kind or spec.kind,
                confidence=min(float(event.confidence), float(spec.confidence)),
                event_time=bound.event_time,
                verbatim_span=bound.verbatim_span,
                entities=tuple(spec.entities),
                relations=tuple(spec.relations),
                message_role=bound.message_role,
                observed_at=bound.observed_at,
                span_verified=bound.span_verified,
                frame_source=bound.frame_source,
                span_start=start,
                span_end=start + len(bound.verbatim_span) if start is not None else None,
            )
        )
    return claims


def _meaningful_tokens(text: str) -> set[str]:
    return {
        tok
        for raw in _TOKEN_RE.findall(text.lower())
        if (tok := raw.strip("_")) and len(tok) >= 2 and tok not in _CONSOLIDATION_STOPWORDS
    }


def _cosine_similarity(vec_a: np.ndarray | None, vec_b: np.ndarray | None) -> float:
    if vec_a is None or vec_b is None:
        return 0.0
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / denom)


def _fts_consolidation_query(text: str) -> str:
    sanitized = sanitize(text)
    if not sanitized:
        return ""
    tokens = sanitized.split()
    filtered = [
        tok
        for tok in tokens
        if tok.strip('"').strip("?!.,;:'\"()[]{}").lower() not in _CONSOLIDATION_STOPWORDS
    ]
    return " ".join(filtered if filtered else tokens)


def _kg_consolidation_ids(
    kg: KnowledgeGraph,
    kg_cfg: KgConfig,
    text: str,
    claim: ExtractedClaim | None,
    *,
    scope: MemoryScope,
    pool: int,
) -> list[int]:
    entity_terms: list[str] = []
    if claim is not None and claim.entities:
        entity_terms.extend(ent.name for ent in claim.entities if ent.name.strip())
    seed_query = " ".join((*entity_terms, text)) if entity_terms else text
    seed_ids = kg.seed_entities(seed_query, kg_cfg, scope=scope)
    if not seed_ids:
        return []
    frame_counts: dict[int, int] = {}
    for eid in seed_ids:
        for fid in kg.frame_ids_for_entity(eid, scope=scope):
            frame_counts[fid] = frame_counts.get(fid, 0) + 1
    ranked = sorted(frame_counts.items(), key=lambda pair: (-pair[1], -pair[0]))
    return [fid for fid, _cnt in ranked[:pool]]


def _select_in_batch_candidates(
    claim: ExtractedClaim | None,
    prepared: _PreparedIndex,
    prior_batch: Sequence[tuple[int, ExtractedClaim, _PreparedIndex]],
    *,
    default_frame_source: FrameSource,
) -> list[StoredCandidate]:
    if not prior_batch:
        return []
    cur_tokens = _meaningful_tokens(prepared.text)
    cur_entities = (
        {e.name.strip().lower() for e in claim.entities if e.name.strip()}
        if claim is not None
        else set()
    )
    scored: list[tuple[float, int, StoredCandidate]] = []
    for prev_idx, prev_claim, prev_index in prior_batch:
        cos = _cosine_similarity(prepared.frame_vec, prev_index.frame_vec)
        prev_tokens = _meaningful_tokens(prev_claim.content)
        shared = cur_tokens & prev_tokens
        overlap_ratio = (
            len(shared) / max(1, min(len(cur_tokens), len(prev_tokens))) if shared else 0.0
        )
        prev_entities = {e.name.strip().lower() for e in prev_claim.entities if e.name.strip()}
        entity_overlap = bool(cur_entities & prev_entities)
        if (
            cos >= _IN_BATCH_COSINE_THRESHOLD
            or (len(shared) >= 1 and overlap_ratio >= 0.34)
            or entity_overlap
        ):
            score = max(cos, overlap_ratio, 0.6 if entity_overlap else 0.0)
            scored.append(
                (
                    score,
                    prev_idx,
                    StoredCandidate(
                        frame_id=-(prev_idx + 1),
                        content=prev_claim.content,
                        kind=prev_claim.kind,
                        source=prev_claim.frame_source or default_frame_source,
                        event_time=prev_claim.event_time,
                    ),
                )
            )
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return [cand for _score, _idx, cand in scored]


def _retrieve_consolidation_candidates(
    store: FrameStore,
    prepared: _PreparedIndex,
    *,
    scope: MemoryScope,
    limit: int = 10,
    claim: ExtractedClaim | None = None,
    kg: KnowledgeGraph | None = None,
    kg_cfg: KgConfig | None = None,
    in_batch_prior: Sequence[tuple[int, ExtractedClaim, _PreparedIndex]] = (),
    default_frame_source: FrameSource = "user_stated",
) -> list[StoredCandidate]:
    """Retrieve top-k recall-eligible active frames via 3-lane RRF (FTS + KNN + KG) + batch."""
    pool = max(limit * 2, 15)

    fts_query = _fts_consolidation_query(prepared.text)
    fts_ids = store._fts.search(fts_query, pool, scope=scope, match_any=True) if fts_query else []
    vec_ids: list[int] = []
    if prepared.frame_vec is not None:
        vec_ids = [
            int(fid) for fid, _ in store._db.frame_vec.search(prepared.frame_vec, pool, scope=scope)
        ]
    kg_ids: list[int] = []
    if kg is not None and kg_cfg is not None:
        kg_ids = _kg_consolidation_ids(
            kg,
            kg_cfg,
            prepared.text,
            claim,
            scope=scope,
            pool=pool,
        )

    fts_ranks = {fid: rank for rank, fid in enumerate(fts_ids)}
    vec_ranks = {fid: rank for rank, fid in enumerate(vec_ids)}
    kg_ranks = {fid: rank for rank, fid in enumerate(kg_ids)}

    all_ids = list(dict.fromkeys([*fts_ids, *vec_ids, *kg_ids]))
    rrf_scores: dict[int, float] = {}
    for fid in all_ids:
        score = 0.0
        if fid in fts_ranks:
            score += 1.0 / (_CONSOLIDATION_RRF_K + fts_ranks[fid] + 1)
        if fid in vec_ranks:
            score += 1.0 / (_CONSOLIDATION_RRF_K + vec_ranks[fid] + 1)
        if fid in kg_ranks:
            score += 1.0 / (_CONSOLIDATION_RRF_K + kg_ranks[fid] + 1)
        rrf_scores[fid] = score
    ranked_ids = sorted(all_ids, key=lambda fid: (-rrf_scores[fid], -fid))

    candidates: list[StoredCandidate] = []
    if ranked_ids:
        frames_map = store.get_frames(ranked_ids[:pool], scope=scope)
        for fid in ranked_ids[:pool]:
            frame = frames_map.get(fid)
            if frame is not None and frame.status == "active" and is_recall_eligible(frame):
                candidates.append(
                    StoredCandidate(
                        frame_id=frame.id,
                        content=frame.content,
                        kind=frame.kind,
                        source=frame.source,
                        event_time=frame.event_time,
                    )
                )
                if len(candidates) >= limit:
                    break

    batch_cands = _select_in_batch_candidates(
        claim,
        prepared,
        in_batch_prior,
        default_frame_source=default_frame_source,
    )
    if batch_cands:
        candidates.extend(batch_cands)
    return candidates


def _canonical_event_payload(event: SourceEvent) -> tuple[str, str]:
    payload: dict[str, Any] = {
        "event_id": event.event_id,
        "revision": event.revision,
        "source_type": event.source_type,
        "source_ref": event.source_ref,
        "scope": event.scope.as_dict() if event.scope is not None else None,
        "messages": [
            m.model_dump(exclude={"participant_id"} if m.participant_id is None else set())
            for m in event.messages
        ],
        "content": event.content,
        "kind": event.kind,
        "confidence": event.confidence,
        "require_review": event.require_review,
        "pinned": event.pinned,
        "event_time": event.event_time,
    }
    if event.conflicts_with is not None:
        payload["conflicts_with"] = event.conflicts_with
    payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
    return payload_json, payload_hash


class EventConflictError(ValueError):
    """An event revision was already ingested with different payload bytes."""


def _gop_for_source_ref(source_ref: str) -> str:
    return "src:" + hashlib.sha256(source_ref.encode("utf-8")).hexdigest()


def _is_pending_outbox_event(
    backend: DatabaseBackend,
    event_row_id: int,
    scope: MemoryScope,
) -> bool:
    """Return True if ``event_row_id`` is only staged in the episodic outbox (unconsolidated)."""
    unconsolidated = backend.fetchone(
        f"SELECT 1 FROM source_event_turns WHERE {scope_sql()} "
        "AND source_event_id = ? AND consolidated = 0 LIMIT 1",
        (*scope.as_tuple(), event_row_id),
    )
    if unconsolidated is None:
        return False
    existing_prov = backend.fetchone(
        f"SELECT 1 FROM memory_provenance WHERE {scope_sql()} AND source_event_id = ? LIMIT 1",
        (*scope.as_tuple(), event_row_id),
    )
    return existing_prov is None


@dataclass(slots=True)
class PreparedSourceEvent:
    """Phase 1 output of SourceEvent ingestion (computed outside any DB write lock)."""

    event: SourceEvent
    scope: MemoryScope
    payload_json: str
    payload_hash: str
    eff_cfg: AppConfig
    scanner: Scanner
    frame_source: FrameSource
    claims: list[ExtractedClaim] = field(default_factory=list)
    prepared: list[_PreparedIndex] = field(default_factory=list)
    verdicts: list[Any] = field(default_factory=list)
    cognified: list[CognifyResult | None] = field(default_factory=list)
    decisions: list[ConsolidationDecision] = field(default_factory=list)
    early_duplicate: bool = False
    allowed_candidate_ids: list[frozenset[int]] = field(default_factory=list)


def _duplicate_result(
    existing: Mapping[str, Any],
    *,
    event: SourceEvent,
    scope: MemoryScope,
    payload_hash: str,
    store: FrameStore,
) -> IngestEventResult:
    backend = store._backend
    if str(existing["payload_hash"]) != payload_hash:
        raise EventConflictError(
            f"SourceEvent ({event.event_id!r}, revision={event.revision}) already "
            f"ingested with a different payload"
        )
    row_id = int(existing["id"])
    rows = backend.fetchall(
        f"SELECT DISTINCT frame_id FROM memory_provenance WHERE {scope_sql()} AND "
        f"source_event_id = ? ORDER BY frame_id",
        (*scope.as_tuple(), row_id),
    )
    ids = [int(r["frame_id"]) for r in rows]
    frames = store.get_frames(ids, scope=scope)
    receipt_frames = [
        frames[i] for i in ids if i in frames and frames[i].status in ("active", "candidate")
    ]
    return IngestEventResult(
        row_id,
        event.event_id,
        event.revision,
        True,
        receipt_frames,
        get_frames_provenance(backend, [frame.id for frame in receipt_frames], scope=scope),
    )


def prepare_source_event(
    event: SourceEvent,
    *,
    store: FrameStore,
    kg: KnowledgeGraph | None = None,
    cfg: AppConfig | None = None,
    scanner: Scanner | None = None,
    extractors: Extractors | None = None,
    on_progress: Callable[[], None] | None = None,
    pre_extracted_claims: Sequence[ExtractedClaim] | None = None,
) -> PreparedSourceEvent:
    """Phase 1: Read + LLM/embedding compute outside any DB write lock."""
    backend = store._backend
    scope = resolve_scope(event.scope, default=store.scope)
    scoped_event = event.model_copy(update={"scope": scope})
    assert_source_not_retracted(backend, scope, scoped_event.source_ref)
    payload_json, payload_hash = _canonical_event_payload(scoped_event)
    eff_cfg = cfg or _default_config()
    eff_scanner = scanner or (_default_scanner() if cfg is None else make_scanner(eff_cfg))
    frame_source = _SOURCE_TYPE_TO_FRAME_SOURCE[scoped_event.source_type]

    lookup_sql = (
        f"SELECT id, payload_hash FROM source_events WHERE {scope_sql()} "
        "AND event_id = ? AND revision = ?"
    )
    lookup_params = (*scope.as_tuple(), scoped_event.event_id, scoped_event.revision)
    existing = backend.fetchone(lookup_sql, lookup_params)
    if existing is not None:
        if str(existing["payload_hash"]) != payload_hash:
            raise EventConflictError(
                f"SourceEvent ({scoped_event.event_id!r}, revision={scoped_event.revision}) "
                "already ingested with a different payload"
            )
        if not _is_pending_outbox_event(backend, int(existing["id"]), scope):
            return PreparedSourceEvent(
                event=scoped_event,
                scope=scope,
                payload_json=payload_json,
                payload_hash=payload_hash,
                eff_cfg=eff_cfg,
                scanner=eff_scanner,
                frame_source=frame_source,
                early_duplicate=True,
            )

    if on_progress is not None:
        on_progress()
    source_first = eff_cfg.write.source_first and scoped_event.source_type == "chat_turn"
    confirmed_pin = _is_source_first_pin(scoped_event, eff_cfg)
    # A confirmed pin must reach the write gate, which promotes an exact match.
    # Semantic consolidation can otherwise turn it into a NOOP before promotion.
    active_ext = None if source_first or confirmed_pin else _active_extractors(extractors)
    if pre_extracted_claims is not None:
        claims = list(pre_extracted_claims)
    else:
        claims = extract_event_claims_from_envelope(
            scoped_event,
            extractors=active_ext,
            source_first=source_first,
            source_first_include_assistant=eff_cfg.write.source_first_include_assistant,
        )
    prepared = [store._prepare_index(claim.content) for claim in claims]
    verdicts = [
        eff_scanner.scan(claim.content, context=claim.frame_source or frame_source)
        for claim in claims
    ]

    cognified: list[CognifyResult | None] = []
    used_single_pass = not (
        scoped_event.source_type == "explicit_memory" and scoped_event.kind is not None
    )
    for claim in claims:
        if eff_cfg.write.cognify.enabled and (claim.entities or claim.relations):
            cognified.append(
                CognifyResult(
                    entities=list(claim.entities),
                    relations=list(claim.relations),
                )
            )
        elif (
            kg is not None
            and eff_cfg.write.cognify.enabled
            and active_ext is not None
            and not used_single_pass
        ):
            if on_progress is not None:
                on_progress()
            cognified.append(active_ext.cognify(claim.content))
        else:
            cognified.append(None)

    decisions: list[ConsolidationDecision] = []
    allowed_candidate_ids: list[frozenset[int]] = []
    projected_active_batch: list[tuple[int, ExtractedClaim, _PreparedIndex]] = []
    for idx, (claim, index) in enumerate(zip(claims, prepared, strict=True)):
        if active_ext is not None:
            candidates = _retrieve_consolidation_candidates(
                store,
                index,
                scope=scope,
                claim=claim,
                kg=kg,
                kg_cfg=eff_cfg.kg,
                in_batch_prior=projected_active_batch,
                default_frame_source=frame_source,
            )
            allowed_candidate_ids.append(frozenset(c.frame_id for c in candidates))
            if candidates:
                if on_progress is not None:
                    on_progress()
                decision = active_ext.consolidate_claim(claim.content, candidates)
            else:
                decision = ConsolidationDecision(action="ADD")
        else:
            allowed_candidate_ids.append(frozenset())
            decision = ConsolidationDecision(action="ADD")
        decisions.append(decision)

        # Maintain projected active in-batch state so subsequent claims see live batch claims.
        if (
            decision.action == "SUPERSEDE"
            and decision.target_frame_id is not None
            and decision.target_frame_id < 0
        ):
            superseded_idx = -decision.target_frame_id - 1
            projected_active_batch = [
                entry for entry in projected_active_batch if entry[0] != superseded_idx
            ]
        if decision.action != "NOOP":
            projected_active_batch.append((idx, claim, index))

    return PreparedSourceEvent(
        event=scoped_event,
        scope=scope,
        payload_json=payload_json,
        payload_hash=payload_hash,
        eff_cfg=eff_cfg,
        scanner=eff_scanner,
        frame_source=frame_source,
        claims=claims,
        prepared=prepared,
        verdicts=verdicts,
        cognified=cognified,
        decisions=decisions,
        allowed_candidate_ids=allowed_candidate_ids,
    )


def _insert_provenance(
    backend: DatabaseBackend,
    *,
    scope: MemoryScope,
    frame_id: int,
    event_row_id: int,
    event: SourceEvent,
    claim: ExtractedClaim,
    now_s: str,
) -> None:
    backend.execute(
        "INSERT INTO memory_provenance (tenant_id, principal_id, namespace, "
        "frame_id, source_event_id, source_type, source_ref, message_id, "
        "verbatim_span, created_at, message_role, observed_at, span_verified, "
        "span_start, span_end) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            *scope.as_tuple(),
            frame_id,
            event_row_id,
            event.source_type,
            event.source_ref,
            claim.message_id,
            claim.verbatim_span,
            now_s,
            claim.message_role,
            claim.observed_at,
            int(claim.span_verified),
            claim.span_start,
            claim.span_end,
        ),
    )


def _follow_db_supersession(
    store: FrameStore,
    frame: Frame,
    *,
    scope: MemoryScope,
) -> Frame | None:
    """Follow ``superseded_by`` links in DB to find the latest active replacement, if any."""
    cur = frame
    seen: set[int] = {cur.id}
    while cur.superseded_by is not None and cur.superseded_by not in seen:
        seen.add(cur.superseded_by)
        try:
            cur = store.get_frame(cur.superseded_by, scope=scope)
        except KeyError:
            return None
    return cur if cur.status == "active" else None


def _base_authority_rank(source: FrameSource, untrusted_sources: Collection[str]) -> int:
    if source in untrusted_sources:
        return 0
    match source:
        case "import":
            return 0
        case "agent_inferred":
            return 1
        case "tool_verified" | "system" | "workspace" | "team_sync":
            return 2
        case "user_stated" | "personal":
            return 3
        case _ as unreachable:  # pragma: no cover
            assert_never(unreachable)


def _incoming_authority_rank(
    source: FrameSource,
    untrusted_sources: Collection[str],
    *,
    pinned: bool,
    is_explicit_memory: bool,
) -> int:
    if pinned or is_explicit_memory:
        return 4
    return _base_authority_rank(source, untrusted_sources)


def _target_authority_rank(target: Frame, untrusted_sources: Collection[str]) -> int:
    if target.pinned:
        return 4
    base = _base_authority_rank(target.source, untrusted_sources)
    if target.verified_by_user:
        return max(base, 3)
    return base


def _raw_event_texts(event: SourceEvent) -> list[str]:
    texts: list[str] = []
    if event.messages:
        for msg in event.messages:
            raw = msg.content.strip()
            if raw:
                texts.append(raw)
    elif event.content and event.content.strip():
        texts.append(event.content.strip())
    return texts


def commit_source_event(
    prepared_event: PreparedSourceEvent,
    *,
    store: FrameStore,
    kg: KnowledgeGraph | None = None,
    write_guard: Callable[[], None] | None = None,
) -> IngestEventResult:
    """Phase 2: Short atomic DB write transaction for a prepared SourceEvent."""
    # Circular dependency: write.outbox imports SourceEvent and _canonical_event_payload from here.
    from gluomem.write.outbox import scrub_event_outbox

    backend = store._backend
    event = prepared_event.event
    scope = prepared_event.scope
    payload_json = prepared_event.payload_json
    payload_hash = prepared_event.payload_hash
    eff_cfg = prepared_event.eff_cfg
    scanner = prepared_event.scanner
    default_frame_source = prepared_event.frame_source
    confirmed_pin = _is_source_first_pin(event, eff_cfg)
    claims = prepared_event.claims
    prepared = prepared_event.prepared
    verdicts = prepared_event.verdicts
    cognified = prepared_event.cognified
    decisions = prepared_event.decisions
    allowed_list = prepared_event.allowed_candidate_ids

    lookup_sql = (
        f"SELECT id, payload_hash FROM source_events WHERE {scope_sql()} "
        "AND event_id = ? AND revision = ?"
    )
    lookup_params = (*scope.as_tuple(), event.event_id, event.revision)
    now_s = to_storage(event.created_at) or now_utc_iso()
    untrusted_sources = set(eff_cfg.safety.untrusted_sources)
    with backend.transaction():
        assert_source_not_retracted(backend, scope, event.source_ref, lock=True)
        if prepared_event.early_duplicate:
            if write_guard is not None:
                write_guard()
            # A correction or withdrawal may have committed since preparation.
            existing = backend.fetchone(lookup_sql, lookup_params)
            assert existing is not None
            return _duplicate_result(
                existing, event=event, scope=scope, payload_hash=payload_hash, store=store
            )
        row = backend.fetchone(
            "INSERT INTO source_events (tenant_id, principal_id, namespace, event_id, "
            "revision, source_type, "
            "source_ref, payload_json, payload_hash, created_at) VALUES (?, ?, ?, ?, ?, "
            "?, ?, ?, ?, ?) "
            "ON CONFLICT (tenant_id, principal_id, namespace, event_id, revision) DO "
            "NOTHING RETURNING id",
            (
                *scope.as_tuple(),
                event.event_id,
                event.revision,
                event.source_type,
                event.source_ref,
                payload_json,
                payload_hash,
                now_s,
            ),
        )
        if write_guard is not None:
            write_guard()
        if row is None:
            existing = backend.fetchone(lookup_sql, lookup_params)
            assert existing is not None
            if str(existing["payload_hash"]) != payload_hash:
                raise EventConflictError(
                    f"SourceEvent ({event.event_id!r}, revision={event.revision}) already "
                    f"ingested with a different payload"
                )
            existing_id = int(existing["id"])
            if not _is_pending_outbox_event(backend, existing_id, scope):
                return _duplicate_result(
                    existing,
                    event=event,
                    scope=scope,
                    payload_hash=payload_hash,
                    store=store,
                )
            event_row_id = existing_id
        else:
            event_row_id = int(row["id"])

        result = IngestEventResult(event_row_id, event.event_id, event.revision, False)
        batch_frame_ids: dict[int, int] = {}
        effective_target: dict[int, int] = {}
        superseded_in_batch: set[int] = set()
        had_rejected_or_quarantined = False

        # Check raw input turns against tombstones even when zero claims were extracted
        # (e.g., an assistant-only replay of forgotten text).
        for raw_text in _raw_event_texts(event):
            raw_chash = content_hash(raw_text)
            if is_suppressed_by_tombstone(
                backend,
                scope=scope,
                content_hash_val=raw_chash,
                suppression_key_val=suppression_key(raw_text),
                event_id=event.event_id,
                force_reassert=event.force_reassert,
            ):
                if raw_chash not in result.suppressed_hashes:
                    result.suppressed_hashes.append(raw_chash)

        for idx, (claim, index, verdict, cognify_res, decision) in enumerate(
            zip(claims, prepared, verdicts, cognified, decisions, strict=True)
        ):
            chash = content_hash(claim.content)
            if is_suppressed_by_tombstone(
                backend,
                scope=scope,
                content_hash_val=chash,
                suppression_key_val=suppression_key(claim.content),
                event_id=event.event_id,
                force_reassert=event.force_reassert,
            ):
                if chash not in result.suppressed_hashes:
                    result.suppressed_hashes.append(chash)
                continue

            claim_source: FrameSource = claim.frame_source or default_frame_source
            incoming_rank = _incoming_authority_rank(
                claim_source,
                untrusted_sources,
                pinned=event.pinned,
                is_explicit_memory=event.source_type == "explicit_memory",
            )
            allowed_ids = allowed_list[idx] if idx < len(allowed_list) else None

            raw_tid = decision.target_frame_id
            ungrounded_target = False
            if raw_tid is not None and allowed_ids is not None and raw_tid not in allowed_ids:
                ungrounded_target = True
                raw_tid = None

            was_superseded_in_batch = False
            resolved_tid: int | None = None
            if raw_tid is not None:
                resolved_tid = batch_frame_ids.get(raw_tid) if raw_tid < 0 else raw_tid
                if resolved_tid is not None:
                    if resolved_tid in superseded_in_batch:
                        was_superseded_in_batch = True
                    seen_chain: set[int] = set()
                    while resolved_tid in effective_target and resolved_tid not in seen_chain:
                        seen_chain.add(resolved_tid)
                        resolved_tid = effective_target[resolved_tid]

            target_frame: Frame | None = None
            concurrent_old: Frame | None = None
            concurrent_latest: Frame | None = None
            if resolved_tid is not None:
                try:
                    cand_frame = store.get_frame(resolved_tid, scope=scope)
                except KeyError:
                    cand_frame = None
                if cand_frame is not None:
                    if cand_frame.status == "active":
                        target_frame = cand_frame
                    elif cand_frame.status == "superseded":
                        concurrent_old = cand_frame
                        concurrent_latest = _follow_db_supersession(store, cand_frame, scope=scope)

            base_needs_review = event.require_review or (
                event.source_type != "explicit_memory"
                and claim.confidence < eff_cfg.lifecycle.review_threshold
            )
            needs_review = base_needs_review
            conflicts_with_id: int | None = None
            admit_frame_type: Literal["I", "P"] = "I"
            admit_base_id: int | None = None
            admit_gop = _gop_for_source_ref(event.source_ref)
            should_supersede_target = False

            match decision.action:
                case "NOOP":
                    if was_superseded_in_batch:
                        continue
                    if target_frame is not None:
                        _insert_provenance(
                            backend,
                            scope=scope,
                            frame_id=target_frame.id,
                            event_row_id=result.event_row_id,
                            event=event,
                            claim=claim,
                            now_s=now_s,
                        )
                        batch_frame_ids[-(idx + 1)] = target_frame.id
                        if target_frame.id not in {f.id for f in result.frames}:
                            result.frames.append(target_frame)
                        continue
                    if concurrent_old is not None:
                        attach_frame = concurrent_old
                        if concurrent_latest is not None and chash == (
                            concurrent_latest.content_hash
                            or content_hash(concurrent_latest.indexable_text)
                        ):
                            attach_frame = concurrent_latest
                        _insert_provenance(
                            backend,
                            scope=scope,
                            frame_id=attach_frame.id,
                            event_row_id=result.event_row_id,
                            event=event,
                            claim=claim,
                            now_s=now_s,
                        )
                        continue

                case "REFINE":
                    refine_target = target_frame or concurrent_latest
                    if refine_target is not None:
                        if incoming_rank < _target_authority_rank(refine_target, untrusted_sources):
                            needs_review = True
                            conflicts_with_id = refine_target.id
                        elif not needs_review and verdict.score < eff_cfg.safety.block_threshold:
                            admit_frame_type = "P"
                            admit_base_id = (
                                refine_target.id
                                if refine_target.frame_type == "I"
                                else (refine_target.base_frame_id or refine_target.id)
                            )
                            admit_gop = refine_target.gop_id
                    elif ungrounded_target:
                        needs_review = True

                case "SUPERSEDE":
                    if ungrounded_target:
                        needs_review = True
                    elif target_frame is None and concurrent_latest is not None:
                        needs_review = True
                        conflicts_with_id = concurrent_latest.id
                    elif target_frame is not None:
                        if incoming_rank < _target_authority_rank(target_frame, untrusted_sources):
                            needs_review = True
                        if needs_review:
                            conflicts_with_id = target_frame.id
                        else:
                            should_supersede_target = True

                case "CANDIDATE":
                    needs_review = True
                    if target_frame is not None:
                        conflicts_with_id = target_frame.id
                    elif concurrent_latest is not None:
                        conflicts_with_id = concurrent_latest.id

                case "ADD":
                    pass

                case _ as unreachable:  # pragma: no cover
                    assert_never(unreachable)

            status: FrameStatus = "candidate" if needs_review else "active"
            if (
                status == "candidate"
                and conflicts_with_id is None
                and event.conflicts_with is not None
            ):
                conflicts_with_id = event.conflicts_with

            admitted = write_gate.admit(
                claim.content,
                gop=admit_gop,
                scanner=scanner,
                store=store,
                kg=kg,
                cfg=eff_cfg,
                frame_type=admit_frame_type,
                base_id=admit_base_id,
                source=claim_source,
                trust="trusted" if event.source_type == "explicit_memory" else "normal",
                event_time=claim.event_time,
                created_at=now_s,
                scope=scope,
                kind=claim.kind,
                status=status,
                confidence=claim.confidence,
                expires_at=episode_expiry(now_s, eff_cfg.lifecycle)
                if claim.kind == "episode" and not event.pinned
                else None,
                pinned=event.pinned,
                verified_by_user=event.source_type == "explicit_memory",
                preserve_episode_expiry=confirmed_pin,
                scope_wide=True,
                prepared=index,
                verdict=verdict,
                conflicts_with=conflicts_with_id if status == "candidate" else None,
            )
            if admitted.frame is None:
                had_rejected_or_quarantined = True
                continue
            frame = admitted.frame
            if frame.trust == "quarantined":
                had_rejected_or_quarantined = True
            elif confirmed_pin and not admitted.deduped and frame.pinned:
                # While pinned this deadline is dormant. It distinguishes
                # source-bound retention from an independent manual pin.
                store._update(frame.id, scope, expires_at=episode_expiry(now_s, eff_cfg.lifecycle))
                frame = store.get_frame(frame.id, scope=scope)
            batch_frame_ids[-(idx + 1)] = frame.id

            if (
                should_supersede_target
                and target_frame is not None
                and target_frame.id != frame.id
                and frame.status == "active"
                and is_recall_eligible(frame)
            ):
                superseded_ids = frame_lifecycle.supersede_frame_and_dependents(
                    store,
                    target_frame,
                    frame.id,
                    scope=scope,
                    kg=kg,
                    exclude_event_row_id=result.event_row_id,
                )
                bump_scope_generation(backend, scope)
                frame = store.get_frame(frame.id, scope=scope)
                for sid in superseded_ids:
                    effective_target[sid] = frame.id
                    superseded_in_batch.add(sid)
                superseded_set = set(superseded_ids)
                result.frames = [f for f in result.frames if f.id not in superseded_set]
            elif (
                should_supersede_target
                and target_frame is not None
                and frame.status == "candidate"
                and frame.conflicts_with is None
            ):
                store._update(frame.id, scope, conflicts_with=target_frame.id)
                frame = store.get_frame(frame.id, scope=scope)

            if cognify_res is not None:
                if kg is not None and is_recall_eligible(frame):
                    resolved = resolve_cognify_result(
                        cognify_res,
                        kg=kg,
                        cfg=eff_cfg,
                        valid_from=frame.event_time,
                        scope=scope,
                    )
                    link_and_retire_resolved(resolved, frame.id, kg=kg, cfg=eff_cfg, scope=scope)
                elif frame.status == "candidate" and (
                    cognify_res.entities or cognify_res.relations
                ):
                    store_pending_cognify(backend, frame.id, cognify_res)
            _insert_provenance(
                backend,
                scope=scope,
                frame_id=frame.id,
                event_row_id=result.event_row_id,
                event=event,
                claim=claim,
                now_s=now_s,
            )
            if frame.id not in {f.id for f in result.frames}:
                result.frames.append(frame)

        scrub_event_outbox(backend, source_event_id=result.event_row_id, scope=scope)
        # Suppressed/rejected envelopes are receipts, not a second plaintext store.
        if result.suppressed_hashes or had_rejected_or_quarantined:
            redact_event_payload(
                backend,
                result.event_row_id,
                scope=scope,
                event_id=event.event_id,
                revision=event.revision,
            )
        result.provenance = get_frames_provenance(
            backend, [f.id for f in result.frames], scope=scope
        )
    return result


def ingest_source_event(
    event: SourceEvent,
    *,
    store: FrameStore,
    kg: KnowledgeGraph | None = None,
    cfg: AppConfig | None = None,
    scanner: Scanner | None = None,
    extractors: Extractors | None = None,
    write_guard: Callable[[], None] | None = None,
) -> IngestEventResult:
    """Two-phase SourceEvent ingestion: Phase 1 outside DB lock, Phase 2 atomic commit."""
    prepared_event = prepare_source_event(
        event,
        store=store,
        kg=kg,
        cfg=cfg,
        scanner=scanner,
        extractors=extractors,
    )
    return commit_source_event(
        prepared_event,
        store=store,
        kg=kg,
        write_guard=write_guard,
    )


@lru_cache(maxsize=1)
def _default_config() -> AppConfig:
    return load_config()


@lru_cache(maxsize=1)
def _default_scanner() -> Scanner:
    return make_scanner(_default_config())
