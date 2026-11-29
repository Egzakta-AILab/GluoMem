"""Zero-LLM episodic turn outbox for low-latency capture and immediate lexical search."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from gluomem.frames.content_hash import content_hash, suppression_key
from gluomem.frames.source_fences import assert_source_not_retracted
from gluomem.search.multilingual import (
    expand_fts5_query,
    fold_multilingual_text,
    fold_query_text,
    fold_to_ascii,
)
from gluomem.search.sanitize import sanitize
from gluomem.storage.backend import DatabaseBackend
from gluomem.storage.scope import MemoryScope, resolve_scope, scope_sql
from gluomem.timeutil import now_utc_iso, to_storage
from gluomem.write.events import EventConflictError, SourceEvent, _canonical_event_payload

_OUTBOX_INSERT_BATCH_SIZE = 50
_TOMBSTONE_LOOKUP_BATCH_SIZE = 250

_TURN_SELECT_COLS = (
    "t.id, t.source_event_id, t.event_id, t.source_ref, t.turn_index, "
    "t.message_id, t.role, t.content, t.observed_at, t.consolidated"
)

_NOT_RETRACTED_SQL = (
    "NOT EXISTS ("
    "SELECT 1 FROM source_retractions r "
    "WHERE r.tenant_id = t.tenant_id "
    "AND r.principal_id = t.principal_id "
    "AND r.namespace = t.namespace "
    "AND r.source_ref = t.source_ref"
    ")"
)


@dataclass(frozen=True, slots=True)
class EpisodicTurnHit:
    """One episodic turn retrieved from ``source_event_turns``."""

    turn_row_id: int
    source_event_id: int
    event_id: str
    source_ref: str
    turn_index: int
    message_id: str | None
    role: str
    content: str
    observed_at: str | None
    consolidated: bool


def _row_to_hit(row: Mapping[str, Any]) -> EpisodicTurnHit:
    return EpisodicTurnHit(
        turn_row_id=int(row["id"]),
        source_event_id=int(row["source_event_id"]),
        event_id=str(row["event_id"]),
        source_ref=str(row["source_ref"]),
        turn_index=int(row["turn_index"]),
        message_id=str(row["message_id"]) if row["message_id"] is not None else None,
        role=str(row["role"]),
        content=str(row["content"]),
        observed_at=str(row["observed_at"]) if row["observed_at"] is not None else None,
        consolidated=bool(row["consolidated"]),
    )


def _extract_turns(
    event: SourceEvent, default_observed_at: str
) -> list[tuple[str | None, str, str, str]]:
    """Extract ``(message_id, role, content, observed_at)`` tuples for all non-empty turns."""
    turns: list[tuple[str | None, str, str, str]] = []
    event_obs = to_storage(event.event_time) or default_observed_at
    if event.messages:
        for msg in event.messages:
            raw = msg.content.strip()
            if not raw:
                continue
            obs = to_storage(msg.timestamp) if msg.timestamp is not None else event_obs
            role = (msg.role or "user").strip() or "user"
            turns.append((msg.message_id, role, raw, obs or event_obs))
    elif event.content and event.content.strip():
        turns.append((None, "user", event.content.strip(), event_obs))
    return turns


def _find_suppressed_keys(
    backend: DatabaseBackend,
    *,
    scope: MemoryScope,
    content_hashes: list[str],
    suppression_keys: list[str],
    event_id: str | None,
    force_reassert: bool,
) -> tuple[set[str], set[str]]:
    """Return active tombstoned ``(content_hashes, suppression_keys)`` in ``scope``."""
    suppressed_hashes: set[str] = set()
    suppressed_keys: set[str] = set()
    max_len = max(len(content_hashes), len(suppression_keys))
    for start in range(0, max_len, _TOMBSTONE_LOOKUP_BATCH_SIZE):
        h_chunk = content_hashes[start : start + _TOMBSTONE_LOOKUP_BATCH_SIZE]
        k_chunk = suppression_keys[start : start + _TOMBSTONE_LOOKUP_BATCH_SIZE]
        predicates: list[str] = []
        params: list[Any] = [*scope.as_tuple()]
        if h_chunk:
            predicates.append(f"t.content_hash IN ({','.join('?' for _ in h_chunk)})")
            params.extend(h_chunk)
        if k_chunk:
            predicates.append(f"k.suppression_key IN ({','.join('?' for _ in k_chunk)})")
            params.extend(k_chunk)
        if not predicates:
            continue
        rows = backend.fetchall(
            "SELECT t.content_hash, k.suppression_key, t.reason, t.source_event_id "
            "FROM memory_tombstones t "
            "LEFT JOIN memory_tombstone_keys k ON k.tombstone_id = t.id "
            f"WHERE {scope_sql('t')} AND ({' OR '.join(predicates)})",
            params,
        )
        for row in rows:
            reason = str(row["reason"])
            src_evt = str(row["source_event_id"]) if row["source_event_id"] is not None else None
            is_suppressed = (reason in ("forgotten", "retracted") and not force_reassert) or (
                reason == "dismissed"
                and (src_evt is None or event_id is None or src_evt == event_id)
            )
            if not is_suppressed:
                continue
            suppressed_hashes.add(str(row["content_hash"]))
            if row["suppression_key"] is not None:
                suppressed_keys.add(str(row["suppression_key"]))
    return suppressed_hashes, suppressed_keys


def stage_event_outbox(
    backend: DatabaseBackend,
    event: SourceEvent,
    *,
    scope: MemoryScope | None = None,
    now_iso: str | None = None,
) -> tuple[int, bool]:
    """Persist ``event`` and its raw turns into the episodic outbox without LLM/embedding calls.

    Returns ``(event_row_id, deduplicated)``.
    """
    eff_scope = resolve_scope(scope if scope is not None else event.scope)
    scoped_event = event.model_copy(update={"scope": eff_scope})
    payload_json, payload_hash = _canonical_event_payload(scoped_event)
    now_s = to_storage(now_iso) or to_storage(scoped_event.created_at) or now_utc_iso()

    # Pre-lock: extract turns and compute multilingual folding + hashes outside any DB lock.
    raw_turns = _extract_turns(scoped_event, now_s)
    prepared_turns: list[tuple[int, str | None, str, str, str, str, str, str]] = [
        (
            turn_index,
            message_id,
            role,
            content,
            observed_at,
            fold_multilingual_text(content),
            content_hash(content),
            suppression_key(content),
        )
        for turn_index, (message_id, role, content, observed_at) in enumerate(raw_turns)
    ]

    with backend.transaction():
        assert_source_not_retracted(backend, eff_scope, scoped_event.source_ref, lock=True)

        kept_turns = prepared_turns
        any_suppressed = False
        if prepared_turns:
            suppressed_hashes, suppressed_keys = _find_suppressed_keys(
                backend,
                scope=eff_scope,
                content_hashes=sorted({t[6] for t in prepared_turns}),
                suppression_keys=sorted({t[7] for t in prepared_turns}),
                event_id=scoped_event.event_id,
                force_reassert=scoped_event.force_reassert,
            )
            if suppressed_hashes or suppressed_keys:
                kept_turns = [
                    t
                    for t in prepared_turns
                    if t[6] not in suppressed_hashes and t[7] not in suppressed_keys
                ]
                any_suppressed = len(kept_turns) < len(prepared_turns)

        stored_payload_json = "{}" if any_suppressed else payload_json
        row = backend.fetchone(
            "INSERT INTO source_events (tenant_id, principal_id, namespace, event_id, "
            "revision, source_type, source_ref, payload_json, payload_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (tenant_id, principal_id, namespace, event_id, revision) "
            "DO NOTHING RETURNING id",
            (
                *eff_scope.as_tuple(),
                scoped_event.event_id,
                scoped_event.revision,
                scoped_event.source_type,
                scoped_event.source_ref,
                stored_payload_json,
                payload_hash,
                now_s,
            ),
        )
        if row is None:
            existing = backend.fetchone(
                f"SELECT id, payload_hash FROM source_events WHERE {scope_sql()} "
                "AND event_id = ? AND revision = ?",
                (*eff_scope.as_tuple(), scoped_event.event_id, scoped_event.revision),
            )
            assert existing is not None
            if str(existing["payload_hash"]) != payload_hash:
                raise EventConflictError(
                    f"SourceEvent ({scoped_event.event_id!r}, revision={scoped_event.revision}) "
                    "already ingested with a different payload"
                )
            return int(existing["id"]), True

        event_row_id = int(row["id"])
        if any_suppressed:
            backend.execute(
                f"UPDATE memory_jobs SET payload = '{{}}', last_error = NULL "
                f"WHERE {scope_sql()} AND job_type = 'ingest_event' AND dedup_key = ?",
                (*eff_scope.as_tuple(), f"{scoped_event.event_id}:{scoped_event.revision}"),
            )

        if kept_turns:
            content_by_turn_index = {t[0]: (t[3], t[5]) for t in kept_turns}
            fts_rows: list[tuple[int, str, str]] = []
            row_placeholders = "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)"
            for start in range(0, len(kept_turns), _OUTBOX_INSERT_BATCH_SIZE):
                batch = kept_turns[start : start + _OUTBOX_INSERT_BATCH_SIZE]
                values_sql = ", ".join(row_placeholders for _ in batch)
                params: list[Any] = []
                for turn_index, message_id, role, content, observed_at, folded, _ch, _sk in batch:
                    params.extend(
                        (
                            *eff_scope.as_tuple(),
                            event_row_id,
                            scoped_event.event_id,
                            scoped_event.revision,
                            scoped_event.source_ref,
                            turn_index,
                            message_id,
                            role,
                            content,
                            folded,
                            observed_at,
                            now_s,
                        )
                    )
                insert_sql = (
                    "INSERT INTO source_event_turns "
                    "(tenant_id, principal_id, namespace, source_event_id, event_id, revision, "
                    "source_ref, turn_index, message_id, role, content, folded_content, "
                    "observed_at, consolidated, created_at) "
                    f"VALUES {values_sql} "
                    "ON CONFLICT (source_event_id, turn_index) DO NOTHING"
                )
                if backend.dialect == "sqlite":
                    inserted = backend.fetchall(f"{insert_sql} RETURNING id, turn_index", params)
                    for ins in inserted:
                        c_text, f_text = content_by_turn_index[int(ins["turn_index"])]
                        fts_rows.append((int(ins["id"]), c_text, f_text))
                else:
                    backend.execute(insert_sql, params)
            if fts_rows:
                backend.executemany(
                    "INSERT INTO source_event_turns_fts(rowid, content, folded_content) "
                    "VALUES (?, ?, ?)",
                    fts_rows,
                )
        return event_row_id, False


def mark_event_outbox_consolidated(
    backend: DatabaseBackend,
    source_event_id: int,
    *,
    scope: MemoryScope,
) -> None:
    """Mark all turns belonging to ``source_event_id`` in ``scope`` as consolidated."""
    eff_scope = resolve_scope(scope)
    with backend.transaction():
        backend.execute(
            f"UPDATE source_event_turns SET consolidated = 1 "
            f"WHERE source_event_id = ? AND {scope_sql()}",
            (int(source_event_id), *eff_scope.as_tuple()),
        )


def scrub_event_outbox(
    backend: DatabaseBackend,
    *,
    source_event_id: int | None = None,
    source_ref: str | None = None,
    scope: MemoryScope,
) -> None:
    """Delete matching rows from ``source_event_turns`` and SQLite ``source_event_turns_fts``."""
    eff_scope = resolve_scope(scope)
    conditions = [scope_sql()]
    params: list[Any] = [*eff_scope.as_tuple()]
    if source_event_id is not None:
        conditions.append("source_event_id = ?")
        params.append(int(source_event_id))
    if source_ref is not None:
        conditions.append("source_ref = ?")
        params.append(source_ref)
    where = " AND ".join(conditions)
    with backend.transaction():
        if backend.dialect == "sqlite":
            backend.execute(
                "DELETE FROM source_event_turns_fts WHERE rowid IN ("
                f"SELECT id FROM source_event_turns WHERE {where}"
                ")",
                params,
            )
        backend.execute(f"DELETE FROM source_event_turns WHERE {where}", params)


def _escape_like(value: str) -> str:
    return "%" + value.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_") + "%"


def _build_turn_filters(
    scope: MemoryScope,
    *,
    unconsolidated_only: bool,
    source_ref: str | None,
) -> tuple[str, list[Any]]:
    clauses = [scope_sql("t"), _NOT_RETRACTED_SQL]
    params: list[Any] = [*scope.as_tuple()]
    if unconsolidated_only:
        clauses.append("t.consolidated = 0")
    if source_ref is not None:
        clauses.append("t.source_ref = ?")
        params.append(source_ref)
    return " AND ".join(clauses), params


def _search_like_turns(
    backend: DatabaseBackend,
    query: str,
    *,
    filter_sql: str,
    filter_params: list[Any],
    limit: int,
) -> list[EpisodicTurnHit]:
    tokens = [tok for tok in query.strip().split() if tok]
    if not tokens:
        return []
    like_op = "ILIKE" if backend.dialect == "postgres" else "LIKE"

    def _run(joiner: str) -> list[EpisodicTurnHit]:
        clauses = joiner.join(
            f"(t.content {like_op} ? ESCAPE '\\' OR t.folded_content {like_op} ? ESCAPE '\\')"
            for _ in tokens
        )
        like_params: list[Any] = [
            pattern
            for tok in tokens
            for pattern in (_escape_like(tok), _escape_like(fold_to_ascii(tok) or tok))
        ]
        rows = backend.fetchall(
            f"SELECT {_TURN_SELECT_COLS} FROM source_event_turns t "
            f"WHERE ({clauses}) AND {filter_sql} "
            "ORDER BY t.id DESC LIMIT ?",
            (*like_params, *filter_params, int(limit)),
        )
        return [_row_to_hit(r) for r in rows]

    hits = _run(" AND ")
    if not hits and len(tokens) > 1:
        hits = _run(" OR ")
    return hits


def search_episodic_outbox(
    backend: DatabaseBackend,
    query: str,
    *,
    scope: MemoryScope,
    limit: int = 10,
    unconsolidated_only: bool = False,
    source_ref: str | None = None,
) -> list[EpisodicTurnHit]:
    """Search staged episodic turns using FTS5 (SQLite) or tsvector (Postgres) with fallbacks."""
    if limit <= 0 or not query or not query.strip():
        return []
    eff_scope = resolve_scope(scope)
    filter_sql, filter_params = _build_turn_filters(
        eff_scope, unconsolidated_only=unconsolidated_only, source_ref=source_ref
    )

    hits: list[EpisodicTurnHit] = []
    seen: set[int] = set()

    def _extend(rows: list[Any]) -> None:
        for row in rows:
            tid = int(row["id"])
            if tid not in seen:
                seen.add(tid)
                hits.append(_row_to_hit(row))
                if len(hits) >= limit:
                    return

    sanitized = sanitize(query)
    if backend.dialect == "sqlite":
        if sanitized:
            for match_any in (False, True):
                if len(hits) >= limit:
                    break
                match_expr = expand_fts5_query(sanitized, match_any=match_any) or sanitized
                try:
                    rows = backend.fetchall(
                        f"SELECT {_TURN_SELECT_COLS} "
                        "FROM source_event_turns_fts f "
                        "JOIN source_event_turns t ON t.id = f.rowid "
                        f"WHERE source_event_turns_fts MATCH ? AND {filter_sql} "
                        "ORDER BY f.rank, t.id DESC LIMIT ?",
                        (match_expr, *filter_params, int(limit)),
                    )
                except sqlite3.OperationalError:
                    rows = []
                _extend(rows)
    else:
        plain_terms = sanitized.replace('"', " ").strip() or query.strip()
        folded_and = fold_query_text(plain_terms, match_any=False)
        if folded_and:
            tsq_expr = "(to_tsquery('simple', ?) || websearch_to_tsquery('english', ?))"
            rows = backend.fetchall(
                f"SELECT {_TURN_SELECT_COLS} FROM source_event_turns t "
                f"WHERE t.tsv @@ {tsq_expr} AND {filter_sql} "
                f"ORDER BY ts_rank_cd(t.tsv, {tsq_expr}) DESC, t.id DESC LIMIT ?",
                (folded_and, plain_terms, *filter_params, folded_and, plain_terms, int(limit)),
            )
            _extend(rows)
        if len(hits) < limit:
            folded_or = fold_query_text(plain_terms, match_any=True)
            if folded_or and folded_or != folded_and:
                tsq_or = "to_tsquery('simple', ?)"
                rows = backend.fetchall(
                    f"SELECT {_TURN_SELECT_COLS} FROM source_event_turns t "
                    f"WHERE t.tsv @@ {tsq_or} AND {filter_sql} "
                    f"ORDER BY ts_rank_cd(t.tsv, {tsq_or}) DESC, t.id DESC LIMIT ?",
                    (folded_or, *filter_params, folded_or, int(limit)),
                )
                _extend(rows)

    if not hits:
        return _search_like_turns(
            backend,
            query,
            filter_sql=filter_sql,
            filter_params=filter_params,
            limit=limit,
        )
    return hits[:limit]


__all__ = [
    "EpisodicTurnHit",
    "mark_event_outbox_consolidated",
    "scrub_event_outbox",
    "search_episodic_outbox",
    "stage_event_outbox",
]
