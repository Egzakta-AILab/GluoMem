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
from gluomem.search.multilingual import cyrillic_to_latin
from gluomem.search.sources import load_recall_sources
from gluomem.search.transcript import _bounded
from gluomem.storage.scope import MemoryScope, scope_sql
from gluomem.timeutil import now_utc_iso

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gluomem.search.hybrid import HybridSearch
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
class DualLoopRecallResult:
    """Structured result from unified v6 transcript + sleep-time recall."""

    packet: str
    unit_ids: tuple[int, ...]
    observation_ids: tuple[int, ...]
    profile_keys: tuple[str, ...]
    bytes_used: int
    stage1_candidates: int
    citations: tuple[TranscriptCitation, ...] = ()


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
                    "INSERT INTO transcript_units_fts(rowid, dated_content) VALUES (?, ?)",
                    (uid, dated),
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
    # Stage-1A: SQLite FTS5 lexical prefilter (O(log N) via rare/AND terms first, bounded cap!)
    if backend.dialect == "sqlite":
        terms = _fts5_terms(query)
        km_lex = max(32, int(round(stage1_k * 0.75)))
        if terms:
            # Prefer high-selectivity AND query first (avoids 50k full-corpus OR scans!)
            and_q = " ".join(f'"{t}"' for t in terms)
            # Materialize the posting IDs once. A direct JOIN may prompt SQLite to
            # issue a separate FTS MATCH for every eligible unit in a large scope.
            scoped_matches = (
                f"SELECT u.id FROM transcript_units u WHERE {scope_sql('u')} AND u.{status_clause} "
                "AND u.id IN (SELECT rowid FROM transcript_units_fts "
                "WHERE transcript_units_fts MATCH ?) "
                "ORDER BY u.status, u.event_date, u.id LIMIT ?"
            )
            fts_rows = backend.fetchall(scoped_matches, (*scope.as_tuple(), and_q, km_lex))
            cand_ids.extend(int(r["id"]) for r in fts_rows)
            if len(cand_ids) < 16 and len(terms) >= 2:
                # Pick rarest/longest terms first so OR stays selective and bounded
                ranked_terms = sorted(terms, key=lambda t: (-len(t), t))[:4]
                or_q = " OR ".join(f'"{t}"' for t in ranked_terms)
                extra_rows = backend.fetchall(scoped_matches, (*scope.as_tuple(), or_q, km_lex))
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


def _source_prefix(src: RecallSource) -> str:
    return (f"[{src.observed_at}] " if src.observed_at else "") + (
        f"{src.participant_id}: " if src.participant_id else ""
    )


def _focused_recall(
    backend: DatabaseBackend,
    search: HybridSearch,
    query: str,
    scope: MemoryScope,
    budget: int,
    source_limit: int,
    stage1_k: int,
) -> DualLoopRecallResult:
    ids = search.focused_frame_ids(query, scope=scope, limit=min(stage1_k, 32))
    sources = load_recall_sources(
        backend,
        ids,
        scope=scope,
        now_key=now_utc_iso(),
        all_witnesses=True,
    )
    events: set[int] = set()
    seen: set[tuple[int, str | None, int, int]] = set()
    lines: list[str] = []
    citations: list[TranscriptCitation] = []
    offset = 0
    remaining = budget
    for fid in ids:
        for src in sources.get(fid, ()):
            if remaining < 32:
                break
            event = src.source_event_row_id
            key = (event, src.message_id, src.span_start, src.span_end)
            if key in seen or (event not in events and len(events) >= source_limit):
                continue
            prefix = _source_prefix(src)
            room = remaining - len(prefix.encode()) - 1
            if room <= 0:
                continue
            text = src.verbatim_span.encode()[:room].decode(errors="ignore").rstrip()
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
                    src.span_start,
                    src.span_start + len(text),
                    offset + len(prefix),
                    offset + len(line),
                )
            )
            events.add(event)
            seen.add(key)
            lines.append(line)
            offset += len(line) + 1
            remaining -= len(line.encode()) + 1
    packet = "\n".join(lines)
    return DualLoopRecallResult(
        packet, (), (), (), len(packet.encode()), len(ids), tuple(citations)
    )


def _append_native_spans(
    backend: DatabaseBackend,
    frame_search: HybridSearch,
    query: str,
    scope: MemoryScope,
    stage1_k: int,
    rem_budget: int,
    u_rows: list[Any],
) -> tuple[dict[int, _NativeBinding], int]:
    """Resolve current source spans through the frame indexes maintained by ordinary writes."""
    bindings: dict[int, _NativeBinding] = {}
    native_count = 0
    mixed_candidates = bool(u_rows)
    hits = frame_search.search(query, scope=scope, limit=min(stage1_k, 32)).hits
    sources = load_recall_sources(
        backend,
        [hit.frame.id for hit in hits],
        scope=scope,
        now_key=now_utc_iso(),
        all_witnesses=True,
    )
    seen = {(int(r["source_event_id"]), str(r["content"])) for r in u_rows}
    seen_spans: set[tuple[int, str | None, int, int]] = set()
    for rank, hit in enumerate(hits):
        for src in sources.get(hit.frame.id, ()):
            identity = (src.source_event_row_id, src.message_id, src.span_start, src.span_end)
            if identity in seen_spans:
                continue
            seen_spans.add(identity)
            if (src.source_event_row_id, src.verbatim_span) in seen:
                continue
            native_count += 1
            prefix = _source_prefix(src)
            room = min(1000, rem_budget - len(prefix.encode()) - 1)
            if room < 4:
                continue
            anchor = parse_anchor_date(f"[{src.observed_at[:10]}]") if src.observed_at else None
            offset = 0
            for part in _bounded(src.verbatim_span, room):
                start = src.verbatim_span.index(part, offset)
                offset = start + len(part)
                line = prefix + part
                bindings[len(u_rows)] = _NativeBinding(hit.frame.id, src, start, prefix, rank)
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
                        bytes=len(line.encode()) + 1,
                        mean_vec_blob=None,
                        multivec_blob=None,
                    )
                )
    return bindings, native_count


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
) -> DualLoopRecallResult:
    """Unified scope-isolated v6 recall supporting CPU BM25, Single-Vec, and Int8 MaxSim."""
    if not query.strip() or max_bytes <= 0:
        return DualLoopRecallResult("", (), (), (), 0, 0)
    if source_limit is not None:
        if type(source_limit) is not int or not 1 <= source_limit <= 32:
            raise ValueError("source_limit must be an integer from 1 to 32")
        if frame_search is None or include_superseded:
            raise ValueError(
                "Focused recall needs current frame search and a source_limit from 1 to 32"
            )
        return _focused_recall(
            backend, frame_search, query, scope, max_bytes, source_limit, stage1_k
        )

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
    if frame_search is not None and rem_budget >= 64:
        bindings, native_count = _append_native_spans(
            backend, frame_search, query, scope, stage1_k, rem_budget, u_rows
        )
    chosen_unit_ids: list[int] = []
    citations: list[TranscriptCitation] = []
    verb_lines: list[str] = []
    stage1_count = stage1_prefilter_n

    if bindings and len(bindings) == len(u_rows):
        # Frame ranking already combines lexical and semantic retrieval. Preserve
        # its order across languages when this is the only source of candidates.
        selected = []
        remaining = rem_budget
        for i, row in enumerate(u_rows):
            line = str(row["content"])
            if row["bytes"] > remaining:
                prefix = bindings[i].prefix
                space = remaining - len(prefix.encode()) - 1
                if space < 32:
                    continue
                excerpt = line[len(prefix) :].encode()[:space].decode(errors="ignore").rstrip()
                if not excerpt:
                    continue
                line = prefix + excerpt
                row["content"] = line
            selected.append(i)
            remaining -= len(line.encode()) + 1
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
    packet = "".join(parts)
    raw = packet.encode("utf-8")
    if len(raw) > max_bytes:
        packet = raw[:max_bytes].decode("utf-8", errors="ignore")
    return DualLoopRecallResult(
        packet=packet,
        unit_ids=tuple(chosen_unit_ids),
        observation_ids=tuple(obs_ids),
        profile_keys=tuple(prof_keys),
        bytes_used=len(packet.encode("utf-8")),
        stage1_candidates=stage1_count + native_count,
        citations=tuple(citations),
    )
