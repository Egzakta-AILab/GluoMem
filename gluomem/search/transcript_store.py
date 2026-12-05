"""Unified SQLite & PostgreSQL incremental transcript, int8 MaxSim, and Dual-Loop store (v6).

Eliminates the legacy 256 KiB / 4,096-unit manual-``event_rows`` cap by persisting
scope-partitioned ``transcript_units``, compact int8 multi-vectors (``transcript_unit_vec``),
witness-bound ``distilled_observations`` (L1), and ``scope_profiles`` (L0) with
automatic ``ON DELETE CASCADE`` and deterministic retraction purging across every layer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

import numpy as np

from gluomem.search.evolved_ranker import (
    _STOP,
    build_dated_index_text,
    extract_entities,
    parse_anchor_date,
    parse_query_intent,
    score_char_bm25,
    score_word_bm25,
    select_passages_evolved,
)
from gluomem.search.late_interaction import (
    QuantizedMultiVector,
    cpu_maxsim_rerank_int8,
    normalize_maxsim_scores,
)
from gluomem.search.multilingual import (
    cyrillic_to_latin,
    expand_fts5_query,
    fold_multilingual_text,
)
from gluomem.search.sources import load_recall_sources
from gluomem.search.transcript import _bounded
from gluomem.storage.scope import MemoryScope, scope_fts_token, scope_sql
from gluomem.timeutil import now_utc_iso

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gluomem.search.hybrid import FrameRankOutcome, HybridSearch, RankedFrameCandidate
    from gluomem.search.sources import RecallSource
    from gluomem.storage.backend import DatabaseBackend

# Per-backend scope mean-vector cache: (scope_tuple, include_superseded) -> (ids, mat_f32)
_MeanCacheEntry = tuple[np.ndarray, np.ndarray]
_MEAN_CACHE: WeakKeyDictionary[Any, dict[tuple[tuple[str, str, str], bool], _MeanCacheEntry]] = (
    WeakKeyDictionary()
)
_FTS_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _invalidate_mean_cache(backend: Any, scope: MemoryScope) -> None:
    cache = _MEAN_CACHE.get(backend)
    if not cache:
        return
    st = scope.as_tuple()
    for key in [k for k in cache if k[0] == st]:
        cache.pop(key, None)


def _fts5_terms(query: str) -> list[str]:
    toks = [t for t in _FTS_TOKEN_RE.findall(query.casefold()) if len(t) >= 2]
    meaningful = [t for t in toks if t not in _STOP] or toks
    seen: list[str] = []
    for t in meaningful:
        if t not in seen:
            seen.append(t)
        if len(seen) >= 12:
            break
    return seen


def _fts5_or_query(query: str) -> str:
    terms = _fts5_terms(query)
    return " OR ".join(f'"{t}"' for t in terms) if terms else ""


def _fts5_and_query(query: str) -> str:
    terms = _fts5_terms(query)
    return " ".join(f'"{t}"' for t in terms) if terms else ""


@dataclass(frozen=True, slots=True)
class TranscriptUnitInput:
    """Single verbatim transcript unit derived from an admitted ``source_event``."""

    source_event_id: int
    unit_ordinal: int
    content: str
    session_key: str | None = None
    speaker: str | None = None
    event_date: str | None = None
    is_user: bool = False
    multivec: QuantizedMultiVector | None = None


@dataclass(frozen=True, slots=True)
class DistilledObservationInput:
    """Witness-bound sleep-time observation linked to source_event IDs and turn IDs."""

    session_key: str
    fact: str
    event_date: str | None = None
    session_date: str | None = None
    kind: str = "fact"
    entities: tuple[str, ...] = ()
    source_event_ids: tuple[int, ...] = ()
    source_turn_ids: tuple[str, ...] = ()
    multivec: QuantizedMultiVector | None = None


@dataclass(frozen=True, slots=True)
class TranscriptCitation:
    frame_id: int
    event_id: str
    revision: int
    message_id: str | None
    participant_id: str | None
    source_ref: str
    span_start: int
    span_end: int
    packet_start: int
    packet_end: int


@dataclass(frozen=True, slots=True)
class TranscriptCandidate:
    """Factual metadata for one ranked eligible source witness (included or deferred)."""

    frame_id: int
    event_id: str
    revision: int
    source_ref: str
    participant_id: str | None
    observed_at: str | None
    rank: int
    score: float
    score_ratio: float
    included: bool
    bytes_available: int


@dataclass(frozen=True, slots=True)
class DualLoopRecallResult:
    """Structured result from unified v6 transcript + sleep-time recall."""

    packet: str
    unit_ids: tuple[int, ...]
    observation_ids: tuple[int, ...]
    profile_keys: tuple[str, ...]
    bytes_used: int
    stage1_candidates: int
    citations: tuple[TranscriptCitation, ...] = ()
    candidates: tuple[TranscriptCandidate, ...] = ()
    deferred_sources: int = 0
    token_rerank_coverage: float = 0.0


def upsert_transcript_units(
    backend: DatabaseBackend,
    units: Sequence[TranscriptUnitInput],
    *,
    scope: MemoryScope,
) -> list[int]:
    """Incrementally index transcript units (and optional int8 multi-vectors) for ``scope``."""
    if not units:
        return []
    now_s = now_utc_iso()
    unit_ids: list[int] = []
    with backend.transaction():
        for u in units:
            anchor = parse_anchor_date(u.content)
            dated = build_dated_index_text(u.content, anchor)
            ev_date = u.event_date or (anchor.isoformat() if anchor is not None else None)
            ents_json = json.dumps(sorted(extract_entities(u.content)), ensure_ascii=False)
            n_bytes = len(u.content.encode("utf-8")) + 1
            existing = backend.scalar(
                "SELECT id FROM transcript_units WHERE source_event_id = ? AND unit_ordinal = ?",
                (int(u.source_event_id), int(u.unit_ordinal)),
            )
            if existing is not None:
                uid = int(existing)
                backend.execute(
                    f"UPDATE transcript_units SET session_key = ?, speaker = ?, event_date = ?, "
                    f"content = ?, dated_content = ?, entities_json = ?, is_user = ?, bytes = ?, "
                    f"status = 'active' WHERE id = ? AND {scope_sql()}",
                    (
                        u.session_key,
                        u.speaker,
                        ev_date,
                        u.content,
                        dated,
                        ents_json,
                        1 if u.is_user else 0,
                        n_bytes,
                        uid,
                        *scope.as_tuple(),
                    ),
                )
            else:
                uid = backend.insert_returning_id(
                    "INSERT INTO transcript_units("
                    "tenant_id, principal_id, namespace, source_event_id, unit_ordinal, "
                    "session_key, speaker, event_date, content, dated_content, entities_json, "
                    "is_user, bytes, status, created_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)",
                    (
                        *scope.as_tuple(),
                        int(u.source_event_id),
                        int(u.unit_ordinal),
                        u.session_key,
                        u.speaker,
                        ev_date,
                        u.content,
                        dated,
                        ents_json,
                        1 if u.is_user else 0,
                        n_bytes,
                        now_s,
                    ),
                )
            if backend.dialect == "sqlite":
                backend.execute("DELETE FROM transcript_units_fts WHERE rowid = ?", (uid,))
                backend.execute(
                    "INSERT INTO transcript_units_fts("
                    "rowid, scope_status, search_content"
                    ") VALUES (?, ?, ?)",
                    (uid, f"{scope_fts_token(scope)}_active", fold_multilingual_text(dated)),
                )
            if u.multivec is not None:
                mean_blob = np.ascontiguousarray(u.multivec.mean_f16, dtype="<f2").tobytes()
                mv_blob = u.multivec.to_bytes()
                backend.execute("DELETE FROM transcript_unit_vec WHERE unit_id = ?", (uid,))
                backend.execute(
                    "INSERT INTO transcript_unit_vec(unit_id, dim, mean_vec_blob, multivec_blob) "
                    "VALUES (?, ?, ?, ?)",
                    (uid, u.multivec.dim, mean_blob, mv_blob),
                )
            unit_ids.append(uid)
    _invalidate_mean_cache(backend, scope)
    return unit_ids


def store_distilled_observations(
    backend: DatabaseBackend,
    observations: Sequence[DistilledObservationInput],
    *,
    scope: MemoryScope,
    profile_entries: dict[str, tuple[str, Sequence[int]]] | None = None,
) -> list[int]:
    """Persist witness-bound L1 distilled observations and optional L0 scope profile entries."""
    now_s = now_utc_iso()
    obs_ids: list[int] = []
    with backend.transaction():
        for o in observations:
            mv_blob = o.multivec.to_bytes() if o.multivec is not None else None
            oid = backend.insert_returning_id(
                "INSERT INTO distilled_observations("
                "tenant_id, principal_id, namespace, session_key, fact, event_date, "
                "session_date, kind, entities_json, source_event_ids_json, "
                "source_turn_ids_json, multivec_blob, status, created_at"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)",
                (
                    *scope.as_tuple(),
                    o.session_key,
                    o.fact,
                    o.event_date,
                    o.session_date,
                    o.kind,
                    json.dumps(list(o.entities), ensure_ascii=False),
                    json.dumps([int(x) for x in o.source_event_ids]),
                    json.dumps(list(o.source_turn_ids), ensure_ascii=False),
                    mv_blob,
                    now_s,
                ),
            )
            obs_ids.append(oid)
        if profile_entries:
            for key, (content, src_ids) in profile_entries.items():
                src_json = json.dumps([int(x) for x in src_ids])
                backend.execute(
                    f"DELETE FROM scope_profiles WHERE {scope_sql()} AND profile_key = ?",
                    (*scope.as_tuple(), key),
                )
                backend.execute(
                    "INSERT INTO scope_profiles("
                    "tenant_id, principal_id, namespace, profile_key, content, "
                    "source_event_ids_json, updated_at"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (*scope.as_tuple(), key, content, src_json, now_s),
                )
    return obs_ids


def purge_v6_layers_for_source_events(
    backend: DatabaseBackend,
    source_event_ids: Sequence[int],
    *,
    scope: MemoryScope,
) -> dict[str, int]:
    """Physically purge v6 transcript units, vectors, observations & profiles for events.

    Enforces zero resurrections across L0/L1/L2 when a source is forgotten or retracted.
    """
    target_set = {int(eid) for eid in source_event_ids}
    if not target_set:
        return {"units": 0, "observations": 0, "profiles": 0}
    ph = ",".join("?" for _ in target_set)
    id_params = sorted(target_set)
    deleted_units = 0
    deleted_obs = 0
    deleted_profiles = 0
    with backend.transaction():
        # Delete transcript units (transcript_unit_vec cascades on FK delete)
        u_rows = backend.fetchall(
            f"SELECT id FROM transcript_units WHERE {scope_sql()} AND source_event_id IN ({ph})",
            (*scope.as_tuple(), *id_params),
        )
        if u_rows:
            u_ids = [int(r["id"]) for r in u_rows]
            uph = ",".join("?" for _ in u_ids)
            if backend.dialect == "sqlite":
                backend.execute(f"DELETE FROM transcript_units_fts WHERE rowid IN ({uph})", u_ids)
            backend.execute(f"DELETE FROM transcript_unit_vec WHERE unit_id IN ({uph})", u_ids)
            backend.execute(f"DELETE FROM transcript_units WHERE id IN ({uph})", u_ids)
            deleted_units = len(u_ids)

        # Purge any distilled observation referencing any retracted source_event_id
        obs_rows = backend.fetchall(
            f"SELECT id, source_event_ids_json FROM distilled_observations WHERE {scope_sql()}",
            scope.as_tuple(),
        )
        obs_to_delete: list[int] = []
        for r in obs_rows:
            try:
                refs = {int(x) for x in json.loads(str(r["source_event_ids_json"] or "[]"))}
            except Exception:
                refs = set()
            if refs & target_set:
                obs_to_delete.append(int(r["id"]))
        if obs_to_delete:
            oph = ",".join("?" for _ in obs_to_delete)
            backend.execute(
                f"DELETE FROM distilled_observations WHERE id IN ({oph})", obs_to_delete
            )
            deleted_obs = len(obs_to_delete)

        # Purge any L0 profile entry referencing any retracted source_event_id
        prof_rows = backend.fetchall(
            f"SELECT profile_key, source_event_ids_json FROM scope_profiles WHERE {scope_sql()}",
            scope.as_tuple(),
        )
        for r in prof_rows:
            try:
                refs = {int(x) for x in json.loads(str(r["source_event_ids_json"] or "[]"))}
            except Exception:
                refs = set()
            if refs & target_set:
                backend.execute(
                    f"DELETE FROM scope_profiles WHERE {scope_sql()} AND profile_key = ?",
                    (*scope.as_tuple(), str(r["profile_key"])),
                )
                deleted_profiles += 1

    _invalidate_mean_cache(backend, scope)
    return {
        "units": deleted_units,
        "observations": deleted_obs,
        "profiles": deleted_profiles,
    }


def _get_or_build_mean_cache(
    backend: DatabaseBackend,
    scope: MemoryScope,
    include_superseded: bool,
) -> tuple[np.ndarray, np.ndarray]:
    cache = _MEAN_CACHE.setdefault(backend, {})
    key = (scope.as_tuple(), include_superseded)
    cached = cache.get(key)
    if cached is not None:
        return cached
    status_clause = (
        "u.status IN ('active','superseded')" if include_superseded else "u.status = 'active'"
    )
    rows = backend.fetchall(
        f"SELECT v.unit_id, v.dim, v.mean_vec_blob FROM transcript_unit_vec v "
        f"JOIN transcript_units u ON u.id = v.unit_id "
        f"WHERE {scope_sql('u')} AND {status_clause} AND v.mean_vec_blob IS NOT NULL "
        f"ORDER BY v.unit_id ASC",
        scope.as_tuple(),
    )
    if not rows:
        res = (np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32))
    else:
        dim = int(rows[0]["dim"])
        ids = np.array([int(r["unit_id"]) for r in rows], dtype=np.int64)
        mat = np.empty((len(rows), dim), dtype=np.float32)
        for i, r in enumerate(rows):
            mat[i] = np.frombuffer(r["mean_vec_blob"], dtype="<f2").astype(np.float32)[:dim]
        res = (ids, mat)
    cache[key] = res
    return res


def _fetch_stage1_units(
    backend: DatabaseBackend,
    query: str,
    *,
    scope: MemoryScope,
    status_clause: str,
    include_superseded: bool,
    query_multivec: np.ndarray | None,
    stage1_k: int,
) -> tuple[list[Any], int]:
    """Fetch all units for <=512 rows, or FTS5 + mean-vector shortlist for large scopes."""
    is_large = (
        backend.scalar(
            f"SELECT 1 FROM transcript_units WHERE {scope_sql()} AND {status_clause} "
            f"LIMIT 1 OFFSET 512",
            scope.as_tuple(),
        )
        is not None
    )
    if not is_large:
        rows = backend.fetchall(
            f"SELECT u.id, u.source_event_id, u.session_key, u.content, u.dated_content, "
            f"u.entities_json, u.is_user, u.bytes, v.mean_vec_blob, v.multivec_blob "
            f"FROM transcript_units u LEFT JOIN transcript_unit_vec v ON v.unit_id = u.id "
            f"WHERE {scope_sql('u')} AND u.{status_clause} ORDER BY u.id ASC",
            scope.as_tuple(),
        )
        return rows, len(rows)

    cand_ids: list[int] = []
    # Stage-1A: SQLite FTS5 scoped bounded-BM25 prefilter (bounded even on 50k+ common terms)
    if backend.dialect == "sqlite":
        terms = _fts5_terms(query)
        km_lex = max(32, int(round(stage1_k * 0.75)))
        inner_cap = max(192, km_lex * 2)
        if terms:
            scope_tok = scope_fts_token(scope)
            ss_expr = (
                f"scope_status : ({scope_tok}_active OR {scope_tok}_superseded)"
                if include_superseded
                else f"scope_status : {scope_tok}_active"
            )
            fts_sql = (
                "SELECT rowid AS id FROM ("
                "  SELECT rowid, bm25(transcript_units_fts) AS r "
                "  FROM transcript_units_fts "
                "  WHERE transcript_units_fts MATCH ? "
                "  ORDER BY rowid DESC LIMIT ?"
                ") ORDER BY r, id DESC LIMIT ?"
            )
            and_expr = expand_fts5_query(" ".join(terms), match_any=False)
            if and_expr:
                and_match = f"{ss_expr} AND search_content : ({and_expr})"
                fts_rows = backend.fetchall(fts_sql, (and_match, inner_cap, km_lex))
                cand_ids.extend(int(r["id"]) for r in fts_rows)
            if len(cand_ids) < 16 and len(terms) >= 2:
                # Pick rarest/longest terms first so OR stays selective and bounded
                ranked_terms = sorted(terms, key=lambda t: (-len(t), t))[:4]
                or_expr = expand_fts5_query(" ".join(ranked_terms), match_any=True)
                if or_expr:
                    or_match = f"{ss_expr} AND search_content : ({or_expr})"
                    extra_rows = backend.fetchall(fts_sql, (or_match, inner_cap, km_lex))
                    cand_ids.extend(int(r["id"]) for r in extra_rows)

    elif backend.dialect == "postgres" and (terms := _fts5_terms(query)):
        # Tokens are Unicode alphanumerics from _fts5_terms, never raw tsquery syntax.
        rows = backend.fetchall(
            "SELECT u.id FROM transcript_units u "
            "CROSS JOIN to_tsquery('simple', ?) AS t(query) "
            f"WHERE {scope_sql('u')} AND u.{status_clause} "
            "AND to_tsvector('simple', u.dated_content) @@ t.query "
            "ORDER BY ts_rank_cd(to_tsvector('simple', u.dated_content), t.query) "
            "DESC, u.id LIMIT ?",
            (" | ".join(terms), *scope.as_tuple(), stage1_k),
        )
        cand_ids.extend(int(r["id"]) for r in rows)

    # Stage-1B: Cached scope mean-vector matmul
    if query_multivec is not None:
        vec_ids, mean_mat = _get_or_build_mean_cache(backend, scope, include_superseded)
        if len(vec_ids) > 0:
            q_arr = np.asarray(query_multivec, dtype=np.float32)
            q_mean = q_arr.mean(axis=0)
            qm_norm = float(np.linalg.norm(q_mean))
            if qm_norm > 1e-8:
                q_mean = q_mean / qm_norm
            dim = min(mean_mat.shape[1], q_mean.shape[0])
            sims = mean_mat[:, :dim] @ q_mean[:dim]
            km_sem = min(len(vec_ids), max(32, int(round(stage1_k * 0.75))))
            top_pos = np.argpartition(-sims, km_sem - 1)[:km_sem]
            top_pos = top_pos[np.argsort(-sims[top_pos])]
            cand_ids.extend(int(vec_ids[p]) for p in top_pos)

    if not cand_ids:
        return [], 0

    # Deduplicate and expand ±1 neighbor IDs for same-session context spread
    core_ids = list(dict.fromkeys(cand_ids))[:stage1_k]
    expanded: set[int] = set(core_ids)
    for uid in core_ids[:64]:
        if uid > 1:
            expanded.add(uid - 1)
        expanded.add(uid + 1)
    fetch_ids = sorted(expanded)
    ph = ",".join("?" for _ in fetch_ids)
    rows = backend.fetchall(
        f"SELECT u.id, u.source_event_id, u.session_key, u.content, u.dated_content, "
        f"u.entities_json, u.is_user, u.bytes, v.mean_vec_blob, v.multivec_blob "
        f"FROM transcript_units u LEFT JOIN transcript_unit_vec v ON v.unit_id = u.id "
        f"WHERE {scope_sql('u')} AND u.{status_clause} AND u.id IN ({ph}) ORDER BY u.id ASC",
        (*scope.as_tuple(), *fetch_ids),
    )
    return rows, len(core_ids)


def _format_obs(row: Any) -> str:
    sd = str(row["session_date"] or "")
    ed = str(row["event_date"] or "")
    fact = str(row["fact"])
    if ed and ed != sd and ed not in fact:
        return f"[{sd} | ev:{ed}] {fact}"
    return f"[{sd}] {fact}" if sd else fact


@dataclass(frozen=True, slots=True)
class _NativeBinding:
    frame_id: int
    source: RecallSource
    start: int
    prefix: str
    rank: int
    best_char_start: int | None = None
    best_char_end: int | None = None
    best_token_frac: float | None = None


def _source_prefix(src: RecallSource) -> str:
    return (f"[{src.observed_at}] " if src.observed_at else "") + (
        f"{src.participant_id}: " if src.participant_id else ""
    )


def _slice_verbatim_window(
    span: str,
    span_start: int,
    room: int,
    best_char_start: int | None = None,
    best_char_end: int | None = None,
    best_token_frac: float | None = None,
) -> tuple[int, str]:
    """Slice up to ``room`` UTF-8 bytes from ``span``, centered on MaxSim token focus."""
    if room <= 0 or not span:
        return 0, ""
    if len(span.encode("utf-8")) <= room:
        return 0, span
    n = len(span)
    win_lo = 0
    win_hi = n
    if best_char_start is not None:
        rel_lo = max(0, min(best_char_start - span_start, n - 1))
        rel_hi = (
            max(rel_lo + 1, min(best_char_end - span_start, n)) if best_char_end is not None else n
        )
        win_lo, win_hi = rel_lo, rel_hi

    region = span[win_lo:win_hi]
    if best_token_frac is not None and len(region.encode("utf-8")) > room:
        b_region = region.encode("utf-8")
        anchor_byte = int(round(max(0.0, min(1.0, best_token_frac)) * len(b_region)))
        start_byte = max(0, min(anchor_byte - room // 2, len(b_region) - room))
        prefix_chars = len(b_region[:start_byte].decode("utf-8", errors="ignore"))
        rel = win_lo + prefix_chars
        if rel > win_lo and not span[rel - 1].isspace():
            ws = span.find(" ", rel, min(n, rel + 24))
            if ws != -1 and ws + 1 < n:
                rel = ws + 1
        text = span[rel:].encode("utf-8")[:room].decode("utf-8", errors="ignore").rstrip()
        if text:
            return rel, text

    if win_lo > 0:
        text = span[win_lo:].encode("utf-8")[:room].decode("utf-8", errors="ignore").rstrip()
        if text:
            return win_lo, text
    text = span.encode("utf-8")[:room].decode("utf-8", errors="ignore").rstrip()
    return 0, text


def _clamp_packet_and_citations(
    packet: str,
    citations: Sequence[TranscriptCitation],
    max_bytes: int,
) -> tuple[str, tuple[TranscriptCitation, ...]]:
    """Enforce ``max_bytes`` while keeping every returned citation slice exact."""
    raw = packet.encode("utf-8")
    if len(raw) <= max_bytes:
        return packet, tuple(citations)
    clipped = raw[:max_bytes].decode("utf-8", errors="ignore")
    limit = len(clipped)
    valid: list[TranscriptCitation] = []
    for c in citations:
        if c.packet_start >= limit:
            continue
        end = min(c.packet_end, limit)
        if end <= c.packet_start:
            continue
        if end == c.packet_end:
            valid.append(c)
        else:
            valid.append(
                TranscriptCitation(
                    c.frame_id,
                    c.event_id,
                    c.revision,
                    c.message_id,
                    c.participant_id,
                    c.source_ref,
                    c.span_start,
                    c.span_start + (end - c.packet_start),
                    c.packet_start,
                    end,
                )
            )
    return clipped, tuple(valid)


def _normalize_event_filter(values: Sequence[str] | None, name: str) -> frozenset[str] | None:
    if values is None:
        return None
    cleaned: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} must contain non-empty event_id strings")
        cleaned.append(item)
    if len(cleaned) > 64:
        raise ValueError(f"{name} accepts at most 64 event_ids")
    return frozenset(cleaned)


def _event_allowed(
    event_id: str,
    exclude_events: frozenset[str] | None,
    only_events: frozenset[str] | None,
) -> bool:
    if only_events is not None and event_id not in only_events:
        return False
    if exclude_events is not None and event_id in exclude_events:
        return False
    return True


def _build_candidate_manifest(
    ranked: Sequence[RankedFrameCandidate],
    sources: dict[int, list[RecallSource]],
    included_event_ids: set[str],
    *,
    exclude_events: frozenset[str] | None,
    only_events: frozenset[str] | None,
) -> tuple[tuple[TranscriptCandidate, ...], int]:
    """Build factual per-source candidate metadata without heuristic cutoffs."""
    entries: list[tuple[RankedFrameCandidate, RecallSource, int]] = []
    by_event: dict[str, int] = {}
    for cand in ranked:
        for src in sources.get(cand.frame_id, ()):
            if not _event_allowed(src.event_id, exclude_events, only_events):
                continue
            span_bytes = len(src.verbatim_span.encode("utf-8"))
            idx = by_event.get(src.event_id)
            if idx is None:
                by_event[src.event_id] = len(entries)
                entries.append((cand, src, span_bytes))
            else:
                prev_cand, prev_src, prev_bytes = entries[idx]
                entries[idx] = (prev_cand, prev_src, prev_bytes + span_bytes)
    if not entries:
        return (), 0
    top_score = max(cand.score for cand, _, _ in entries)
    manifest: list[TranscriptCandidate] = []
    deferred = 0
    for rank_idx, (cand, src, total_bytes) in enumerate(entries, start=1):
        included = src.event_id in included_event_ids
        if not included:
            deferred += 1
        ratio = round(cand.score / top_score, 6) if top_score > 0.0 else 0.0
        manifest.append(
            TranscriptCandidate(
                frame_id=cand.frame_id,
                event_id=src.event_id,
                revision=src.revision,
                source_ref=src.source_ref,
                participant_id=src.participant_id,
                observed_at=src.observed_at,
                rank=rank_idx,
                score=round(float(cand.score), 6),
                score_ratio=ratio,
                included=included,
                bytes_available=total_bytes,
            )
        )
    return tuple(manifest), deferred


def _focused_recall(
    backend: DatabaseBackend,
    rank_outcome: FrameRankOutcome,
    scope: MemoryScope,
    budget: int,
    source_limit: int,
    *,
    include_candidates: bool,
    exclude_events: frozenset[str] | None,
    only_events: frozenset[str] | None,
) -> DualLoopRecallResult:
    ranked = rank_outcome.candidates
    ids = [c.frame_id for c in ranked]
    sources = load_recall_sources(
        backend,
        ids,
        scope=scope,
        now_key=now_utc_iso(),
        all_witnesses=True,
    )
    events: set[int] = set()
    included_event_ids: set[str] = set()
    seen: set[tuple[int, str | None, int, int]] = set()
    lines: list[str] = []
    citations: list[TranscriptCitation] = []
    offset = 0
    remaining = budget
    for cand in ranked:
        if remaining < 32:
            break
        fid = cand.frame_id
        for src in sources.get(fid, ()):
            if remaining < 32:
                break
            if not _event_allowed(src.event_id, exclude_events, only_events):
                continue
            event = src.source_event_row_id
            key = (event, src.message_id, src.span_start, src.span_end)
            if key in seen or (event not in events and len(events) >= source_limit):
                continue
            prefix = _source_prefix(src)
            room = remaining - len(prefix.encode("utf-8")) - 1
            if room <= 0:
                continue
            rel_start, text = _slice_verbatim_window(
                src.verbatim_span,
                src.span_start,
                room,
                cand.best_char_start,
                cand.best_char_end,
                cand.best_token_frac,
            )
            if not text:
                continue
            line = prefix + text
            citations.append(
                TranscriptCitation(
                    fid,
                    src.event_id,
                    src.revision,
                    src.message_id,
                    src.participant_id,
                    src.source_ref,
                    src.span_start + rel_start,
                    src.span_start + rel_start + len(text),
                    offset + len(prefix),
                    offset + len(line),
                )
            )
            events.add(event)
            included_event_ids.add(src.event_id)
            seen.add(key)
            lines.append(line)
            offset += len(line) + 1
            remaining -= len(line.encode("utf-8")) + 1
    packet, clamped_citations = _clamp_packet_and_citations("\n".join(lines), citations, budget)
    manifest, deferred = _build_candidate_manifest(
        ranked,
        sources,
        included_event_ids,
        exclude_events=exclude_events,
        only_events=only_events,
    )
    return DualLoopRecallResult(
        packet=packet,
        unit_ids=(),
        observation_ids=(),
        profile_keys=(),
        bytes_used=len(packet.encode("utf-8")),
        stage1_candidates=len(ids),
        citations=clamped_citations,
        candidates=manifest if include_candidates else (),
        deferred_sources=deferred,
        token_rerank_coverage=round(rank_outcome.token_rerank_coverage, 6),
    )


def _append_native_spans(
    backend: DatabaseBackend,
    rank_outcome: FrameRankOutcome,
    scope: MemoryScope,
    rem_budget: int,
    u_rows: list[Any],
    *,
    exclude_events: frozenset[str] | None,
    only_events: frozenset[str] | None,
) -> tuple[dict[int, _NativeBinding], int, dict[int, list[RecallSource]]]:
    """Resolve current source spans using token-reranked frame candidates."""
    bindings: dict[int, _NativeBinding] = {}
    native_count = 0
    mixed_candidates = bool(u_rows)
    ranked = rank_outcome.candidates
    sources = load_recall_sources(
        backend,
        [c.frame_id for c in ranked],
        scope=scope,
        now_key=now_utc_iso(),
        all_witnesses=True,
    )
    seen = {(int(r["source_event_id"]), str(r["content"])) for r in u_rows}
    seen_spans: set[tuple[int, str | None, int, int]] = set()
    for rank, cand in enumerate(ranked):
        for src in sources.get(cand.frame_id, ()):
            if not _event_allowed(src.event_id, exclude_events, only_events):
                continue
            identity = (src.source_event_row_id, src.message_id, src.span_start, src.span_end)
            if identity in seen_spans:
                continue
            seen_spans.add(identity)
            if (src.source_event_row_id, src.verbatim_span) in seen:
                continue
            native_count += 1
            prefix = _source_prefix(src)
            room = min(1000, rem_budget - len(prefix.encode("utf-8")) - 1)
            if room < 4:
                continue
            anchor = parse_anchor_date(f"[{src.observed_at[:10]}]") if src.observed_at else None
            if (cand.best_char_start is not None or cand.best_token_frac is not None) and len(
                src.verbatim_span.encode("utf-8")
            ) > room:
                rel_start, part = _slice_verbatim_window(
                    src.verbatim_span,
                    src.span_start,
                    room,
                    cand.best_char_start,
                    cand.best_char_end,
                    cand.best_token_frac,
                )
                parts_with_starts = [(rel_start, part)] if part else []
            else:
                parts_with_starts = []
                offset = 0
                for part in _bounded(src.verbatim_span, room):
                    if not part:
                        continue
                    start = src.verbatim_span.index(part, offset)
                    offset = start + len(part)
                    parts_with_starts.append((start, part))
            for start, part in parts_with_starts:
                line = prefix + part
                bindings[len(u_rows)] = _NativeBinding(
                    cand.frame_id,
                    src,
                    start,
                    prefix,
                    rank,
                    cand.best_char_start,
                    cand.best_char_end,
                    cand.best_token_frac,
                )
                u_rows.append(
                    dict(
                        id=None,
                        source_event_id=src.source_event_row_id,
                        session_key=None,
                        content=line,
                        dated_content=build_dated_index_text(line, anchor)
                        if mixed_candidates
                        else "",
                        entities_json=json.dumps(sorted(extract_entities(part)))
                        if mixed_candidates
                        else "[]",
                        is_user=src.message_role == "user",
                        bytes=len(line.encode("utf-8")) + 1,
                        mean_vec_blob=None,
                        multivec_blob=cand.token_blob,
                    )
                )
    return bindings, native_count, sources


def _filter_unit_rows_by_event_ids(
    backend: DatabaseBackend,
    u_rows: list[Any],
    scope: MemoryScope,
    *,
    exclude_events: frozenset[str] | None,
    only_events: frozenset[str] | None,
) -> list[Any]:
    if not u_rows or (exclude_events is None and only_events is None):
        return u_rows
    row_ids = sorted({int(r["source_event_id"]) for r in u_rows})
    ph = ",".join("?" for _ in row_ids)
    ev_rows = backend.fetchall(
        f"SELECT id, event_id FROM source_events WHERE {scope_sql()} AND id IN ({ph})",
        (*scope.as_tuple(), *row_ids),
    )
    ev_map = {int(r["id"]): str(r["event_id"]) for r in ev_rows}
    return [
        r
        for r in u_rows
        if (eid := ev_map.get(int(r["source_event_id"]))) is not None
        and _event_allowed(eid, exclude_events, only_events)
    ]


def recall_dual_loop(
    backend: DatabaseBackend,
    query: str,
    *,
    scope: MemoryScope,
    max_bytes: int = 4096,
    query_multivec: np.ndarray | None = None,
    stage1_k: int = 128,
    include_observations: bool = True,
    include_profile: bool = True,
    obs_fraction: float = 0.55,
    include_superseded: bool = False,
    complementary_l2: bool = False,
    frame_search: HybridSearch | None = None,
    source_limit: int | None = None,
    include_candidates: bool = False,
    exclude_event_ids: Sequence[str] | None = None,
    only_event_ids: Sequence[str] | None = None,
) -> DualLoopRecallResult:
    """Unified scope-isolated recall with BM25, dense, chunk/frame MaxSim and progressive fetch."""
    if not query.strip() or max_bytes <= 0:
        return DualLoopRecallResult("", (), (), (), 0, 0)
    exclude_events = _normalize_event_filter(exclude_event_ids, "exclude_event_ids")
    only_events = _normalize_event_filter(only_event_ids, "only_event_ids")
    effective_only = (
        only_events - exclude_events
        if (only_events is not None and exclude_events is not None)
        else only_events
    )
    frame_limit = min(
        max(min(stage1_k, 32) + (len(exclude_events) if exclude_events else 0), 32),
        96,
    )
    if source_limit is not None:
        if type(source_limit) is not int or not 1 <= source_limit <= 32:
            raise ValueError("source_limit must be an integer from 1 to 32")
        if frame_search is None or include_superseded:
            raise ValueError(
                "Focused recall needs current frame search and a source_limit from 1 to 32"
            )
        rank_outcome = frame_search.rank_frames_for_recall(
            query,
            scope=scope,
            limit=frame_limit,
            query_multivec=query_multivec,
            only_event_ids=effective_only,
        )
        return _focused_recall(
            backend,
            rank_outcome,
            scope,
            max_bytes,
            source_limit,
            include_candidates=include_candidates,
            exclude_events=exclude_events,
            only_events=only_events,
        )

    rank_outcome: FrameRankOutcome | None = None
    if frame_search is not None:
        rank_outcome = frame_search.rank_frames_for_recall(
            query,
            scope=scope,
            limit=frame_limit,
            query_multivec=query_multivec,
            only_event_ids=effective_only,
        )
        if query_multivec is None and rank_outcome.query_multivec is not None:
            query_multivec = rank_outcome.query_multivec

    intent = parse_query_intent(query)
    status_clause = (
        "status IN ('active','superseded')" if include_superseded else "status = 'active'"
    )

    # 1. Optional L0 compact profile lines (<= 12% of budget)
    prof_lines: list[str] = []
    prof_keys: list[str] = []
    prof_bytes = 0
    if include_profile and max_bytes >= 1536:
        p_rows = backend.fetchall(
            f"SELECT profile_key, content FROM scope_profiles WHERE {scope_sql()} "
            "ORDER BY profile_key ASC",
            scope.as_tuple(),
        )
        if p_rows:
            p_texts = [str(r["content"]) for r in p_rows]
            p_scores = score_word_bm25(query, p_texts)
            prof_budget = int(round(max_bytes * 0.12))
            for idx in np.argsort(-p_scores, kind="stable"):
                i = int(idx)
                if p_scores[i] <= 0.0:
                    break
                line = f"- {p_texts[i]}"
                b = len(line.encode("utf-8")) + 1
                if prof_bytes + b <= prof_budget:
                    prof_lines.append(line)
                    prof_keys.append(str(p_rows[i]["profile_key"]))
                    prof_bytes += b
                if len(prof_lines) >= 5:
                    break

    # 2. Optional L1 witness-bound distilled observations
    obs_lines: list[str] = []
    obs_ids: list[int] = []
    obs_bytes = 0
    covered_event_ids: set[int] = set()
    if include_observations:
        o_rows = backend.fetchall(
            f"SELECT id, session_key, fact, event_date, session_date, source_event_ids_json, "
            f"multivec_blob FROM distilled_observations WHERE {scope_sql()} AND {status_clause} "
            f"ORDER BY id ASC",
            scope.as_tuple(),
        )
        if o_rows:
            o_texts = [_format_obs(r) for r in o_rows]
            o_lex = score_word_bm25(query, o_texts)
            o_sem = np.zeros(len(o_rows), dtype=np.float64)
            if query_multivec is not None:
                mv_indices = [i for i, r in enumerate(o_rows) if r["multivec_blob"] is not None]
                if mv_indices:
                    mvs = [
                        QuantizedMultiVector.from_bytes(o_rows[i]["multivec_blob"])
                        for i in mv_indices
                    ]
                    raw_ms = cpu_maxsim_rerank_int8(query_multivec, mvs)
                    norm_ms = normalize_maxsim_scores(raw_ms)
                    for pos, i in enumerate(mv_indices):
                        o_sem[i] = float(norm_ms[pos])
            has_o_sem = bool(o_sem.max() > 0.0)
            w_o = (0.58 if intent.is_temporal else 0.76) if has_o_sem else 0.0
            o_score = w_o * o_sem + (1.0 - w_o) * o_lex
            obs_budget = int(round((max_bytes - prof_bytes) * obs_fraction))
            picked_o: list[int] = []
            for idx in np.argsort(-o_score, kind="stable"):
                i = int(idx)
                if o_score[i] <= 0.0:
                    break
                b = len(o_texts[i].encode("utf-8")) + 1
                if obs_bytes + b <= obs_budget:
                    picked_o.append(i)
                    obs_bytes += b
            picked_o.sort()
            for i in picked_o:
                obs_lines.append(o_texts[i])
                obs_ids.append(int(o_rows[i]["id"]))
                try:
                    for eid in json.loads(str(o_rows[i]["source_event_ids_json"] or "[]")):
                        covered_event_ids.add(int(eid))
                except Exception:
                    pass

    # 3. L2 Verbatim Transcript Units (Stage-1 FTS5+Mean -> Int8 MaxSim -> Evolved Selector)
    u_rows, stage1_prefilter_n = _fetch_stage1_units(
        backend,
        query,
        scope=scope,
        status_clause=status_clause,
        include_superseded=include_superseded,
        query_multivec=query_multivec,
        stage1_k=stage1_k,
    )
    u_rows = _filter_unit_rows_by_event_ids(
        backend,
        u_rows,
        scope,
        exclude_events=exclude_events,
        only_events=only_events,
    )
    prof_header = "=== PROFILE ===\n" if prof_lines else ""
    obs_header = "=== OBSERVATIONS ===\n" if obs_lines else ""
    verb_header = "=== TRANSCRIPT ===\n" if (prof_lines or obs_lines) else ""
    overhead = (
        len(prof_header.encode("utf-8"))
        + len(obs_header.encode("utf-8"))
        + len(verb_header.encode("utf-8"))
    )
    rem_budget = max(0, max_bytes - prof_bytes - obs_bytes - overhead)

    bindings: dict[int, _NativeBinding] = {}
    native_count = 0
    native_sources: dict[int, list[RecallSource]] = {}
    if rank_outcome is not None and rem_budget >= 64:
        bindings, native_count, native_sources = _append_native_spans(
            backend,
            rank_outcome,
            scope,
            rem_budget,
            u_rows,
            exclude_events=exclude_events,
            only_events=only_events,
        )
    chosen_unit_ids: list[int] = []
    citations: list[TranscriptCitation] = []
    verb_lines: list[str] = []
    stage1_count = stage1_prefilter_n

    if bindings and len(bindings) == len(u_rows):
        # Frame ranking already combines lexical, dense, and token-level MaxSim retrieval.
        # Preserve its order across languages when native frames are the only candidates.
        selected = []
        remaining = rem_budget
        for i, row in enumerate(u_rows):
            line = str(row["content"])
            if row["bytes"] > remaining:
                binding = bindings[i]
                prefix = binding.prefix
                space = remaining - len(prefix.encode("utf-8")) - 1
                if space < 32:
                    continue
                raw_part = line[len(prefix) :]
                rel_start, excerpt = _slice_verbatim_window(
                    raw_part,
                    binding.source.span_start + binding.start,
                    space,
                    binding.best_char_start,
                    binding.best_char_end,
                    binding.best_token_frac,
                )
                if not excerpt:
                    continue
                if rel_start > 0:
                    bindings[i] = _NativeBinding(
                        binding.frame_id,
                        binding.source,
                        binding.start + rel_start,
                        prefix,
                        binding.rank,
                        binding.best_char_start,
                        binding.best_char_end,
                        binding.best_token_frac,
                    )
                line = prefix + excerpt
                row["content"] = line
            selected.append(i)
            remaining -= len(line.encode("utf-8")) + 1
            if remaining < 32:
                break
    elif u_rows and rem_budget >= 64:
        n = len(u_rows)
        dated_docs = [str(r["dated_content"] or r["content"]) for r in u_rows]
        rank_query = cyrillic_to_latin(query)
        rank_docs = [cyrillic_to_latin(doc) for doc in dated_docs]
        lex_dated = score_word_bm25(rank_query, rank_docs)
        char_s = score_char_bm25(rank_query, rank_docs)
        # Keep semantic-only native hits eligible even with no shared query terms.
        for i, binding in bindings.items():
            lex_dated[i] = max(lex_dated[i], 1.0 / (binding.rank + 2))
        sem = np.zeros(n, dtype=np.float64)

        if query_multivec is not None:
            # Stage 1 Hybrid prefilter (mean-vector + dated-BM25 union -> top stage1_k)
            q_arr = np.asarray(query_multivec, dtype=np.float32)
            q_mean = q_arr.mean(axis=0)
            qm_norm = float(np.linalg.norm(q_mean))
            if qm_norm > 1e-8:
                q_mean = q_mean / qm_norm

            vec_idxs = [i for i, r in enumerate(u_rows) if r["multivec_blob"] is not None]
            if vec_idxs:
                if len(vec_idxs) <= stage1_k:
                    cand_idxs = vec_idxs
                else:
                    mean_scores = np.full(n, -1.0, dtype=np.float32)
                    for i in vec_idxs:
                        mb = u_rows[i]["mean_vec_blob"]
                        if mb is not None:
                            mv = np.frombuffer(mb, dtype="<f2").astype(np.float32)
                            d = min(len(mv), len(q_mean))
                            mean_scores[i] = float(np.dot(mv[:d], q_mean[:d]))
                    km = max(1, int(round(stage1_k * 0.70)))
                    kl = max(1, int(round(stage1_k * 0.50)))
                    top_m = [int(i) for i in np.argsort(-mean_scores)[:km] if mean_scores[i] > -1.0]
                    top_l = [
                        int(i)
                        for i in np.argsort(-lex_dated)[:kl]
                        if u_rows[i]["multivec_blob"] is not None
                    ]
                    cand_idxs = list(dict.fromkeys([*top_m, *top_l]))[:stage1_k]

                stage1_count = len(cand_idxs)
                if cand_idxs:
                    mvs = [
                        QuantizedMultiVector.from_bytes(u_rows[i]["multivec_blob"])
                        for i in cand_idxs
                    ]
                    raw_ms = cpu_maxsim_rerank_int8(query_multivec, mvs)
                    norm_ms = normalize_maxsim_scores(raw_ms)
                    for pos, i in enumerate(cand_idxs):
                        sem[i] = float(norm_ms[pos])

        # Optional complementary L2 damping when explicitly enabled
        if complementary_l2 and covered_event_ids and not intent.is_temporal:
            damp = np.array(
                [0.55 if int(r["source_event_id"]) in covered_event_ids else 1.0 for r in u_rows],
                dtype=np.float64,
            )
            lex_dated = lex_dated * damp
            char_s = char_s * damp
            sem = sem * damp

        sizes = [int(r["bytes"]) for r in u_rows]
        unit_entities = [frozenset(json.loads(str(r["entities_json"] or "[]"))) for r in u_rows]
        session_keys = [
            str(r["session_key"]) if r["session_key"] is not None else None for r in u_rows
        ]
        is_user = [bool(r["is_user"]) for r in u_rows]

        selected = select_passages_evolved(
            intent=intent,
            lex_dated=lex_dated,
            char_s=char_s,
            sem=sem,
            sizes=sizes,
            unit_entities=unit_entities,
            session_keys=session_keys,
            is_user=is_user,
            budget=rem_budget,
        )
    else:
        selected = []

    if selected:
        chosen_unit_ids = [int(u_rows[i]["id"]) for i in selected if i not in bindings]
        verb_lines = [str(u_rows[i]["content"]) for i in selected]
        packet_offset = len(prof_header + obs_header + verb_header) + sum(
            len(line) + 1 for line in (*prof_lines, *obs_lines)
        )
        for i, line in zip(selected, verb_lines, strict=True):
            if i in bindings:
                binding = bindings[i]
                src, start, prefix = binding.source, binding.start, binding.prefix
                quote_len = len(line) - len(prefix)
                citations.append(
                    TranscriptCitation(
                        binding.frame_id,
                        src.event_id,
                        src.revision,
                        src.message_id,
                        src.participant_id,
                        src.source_ref,
                        src.span_start + start,
                        src.span_start + start + quote_len,
                        packet_offset + len(prefix),
                        packet_offset + len(line),
                    )
                )
            packet_offset += len(line) + 1

    parts: list[str] = []
    if prof_lines:
        parts.append(prof_header + "\n".join(prof_lines) + "\n")
    if obs_lines:
        parts.append(obs_header + "\n".join(obs_lines) + "\n")
    if verb_lines:
        parts.append(verb_header + "\n".join(verb_lines) + "\n")
    packet, clamped_citations = _clamp_packet_and_citations("".join(parts), citations, max_bytes)
    included_event_ids = {c.event_id for c in clamped_citations}
    manifest: tuple[TranscriptCandidate, ...] = ()
    deferred = 0
    if rank_outcome is not None and native_sources:
        full_manifest, deferred = _build_candidate_manifest(
            rank_outcome.candidates,
            native_sources,
            included_event_ids,
            exclude_events=exclude_events,
            only_events=only_events,
        )
        if include_candidates:
            manifest = full_manifest
    return DualLoopRecallResult(
        packet=packet,
        unit_ids=tuple(chosen_unit_ids),
        observation_ids=tuple(obs_ids),
        profile_keys=tuple(prof_keys),
        bytes_used=len(packet.encode("utf-8")),
        stage1_candidates=stage1_count + native_count,
        citations=clamped_citations,
        candidates=manifest,
        deferred_sources=deferred,
        token_rerank_coverage=(
            round(rank_outcome.token_rerank_coverage, 6) if rank_outcome is not None else 0.0
        ),
    )
