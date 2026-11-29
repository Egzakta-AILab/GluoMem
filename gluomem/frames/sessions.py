"""Session (GOP) helpers."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gluomem.storage.scope import MemoryScope, eligible_sql, resolve_scope, scope_sql
from gluomem.timeutil import now_utc_iso, utc_key

if TYPE_CHECKING:
    from gluomem.storage.backend import DatabaseBackend
    from gluomem.storage.db import MindDB


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Structured summary row from ``sessions`` with recall-eligible frame count."""

    gop_id: str
    project_id: str | None
    status: str
    started_at: str | None
    ended_at: str | None
    summary: str | None
    frame_count: int


def get_or_create_session(
    db: MindDB | DatabaseBackend | sqlite3.Connection,
    gop_id: str,
    project_id: str | None = None,
    *,
    scope: MemoryScope | None = None,
    commit: bool = False,
) -> None:
    """Ensure a row exists in ``sessions`` for ``(scope, gop_id)``."""
    eff_scope = resolve_scope(scope)
    params = (
        *eff_scope.as_tuple(),
        gop_id,
        project_id,
    )
    if isinstance(db, sqlite3.Connection):
        db.execute(
            "INSERT OR IGNORE INTO sessions"
            "(tenant_id, principal_id, namespace, gop_id, project_id) "
            "VALUES (?, ?, ?, ?, ?)",
            params,
        )
        if commit:
            db.commit()
        return

    backend: Any = db.backend if hasattr(db, "backend") else db
    if getattr(backend, "dialect", "sqlite") == "postgres":
        sql = (
            "INSERT INTO sessions"
            "(tenant_id, principal_id, namespace, gop_id, project_id) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (tenant_id, principal_id, namespace, gop_id) DO NOTHING"
        )
    else:
        sql = (
            "INSERT OR IGNORE INTO sessions"
            "(tenant_id, principal_id, namespace, gop_id, project_id) "
            "VALUES (?, ?, ?, ?, ?)"
        )
    backend.execute(sql, params)
    if commit:
        backend.commit()


def update_session_summary(
    db: MindDB | DatabaseBackend | sqlite3.Connection,
    gop_id: str,
    summary: str | None,
    *,
    project_id: str | None = None,
    scope: MemoryScope | None = None,
    commit: bool = True,
) -> None:
    """Upsert ``sessions.summary`` (and optional ``project_id``) for ``(scope, gop_id)``."""
    eff_scope = resolve_scope(scope)
    get_or_create_session(db, gop_id, project_id=project_id, scope=eff_scope, commit=False)
    if project_id is not None:
        sql = f"UPDATE sessions SET summary = ?, project_id = ? WHERE {scope_sql()} AND gop_id = ?"
        params: tuple[Any, ...] = (summary, project_id, *eff_scope.as_tuple(), gop_id)
    else:
        sql = f"UPDATE sessions SET summary = ? WHERE {scope_sql()} AND gop_id = ?"
        params = (summary, *eff_scope.as_tuple(), gop_id)

    if isinstance(db, sqlite3.Connection):
        db.execute(sql, params)
        if commit:
            db.commit()
        return

    backend: Any = db.backend if hasattr(db, "backend") else db
    backend.execute(sql, params)
    if commit:
        backend.commit()


def list_active_sessions(
    db: MindDB | DatabaseBackend | sqlite3.Connection,
    *,
    project_id: str | None = None,
    scope: MemoryScope | None = None,
    limit: int = 50,
    include_ended: bool = False,
    now_iso: str | None = None,
) -> list[SessionSummary]:
    """List scoped sessions with their recall-eligible frame counts in deterministic order."""
    if limit <= 0:
        return []
    eff_scope = resolve_scope(scope)
    eff_now = utc_key(now_iso) if now_iso is not None else now_utc_iso()
    status_clause = (
        "(s.status = 'active' OR (s.summary IS NOT NULL AND s.summary != ''))"
        if include_ended
        else "s.status = 'active'"
    )
    where_clauses = [scope_sql("s"), status_clause]
    params: list[Any] = [eff_now, *eff_scope.as_tuple()]
    if project_id is not None:
        where_clauses.append("s.project_id = ?")
        params.append(project_id)
    params.append(int(limit))
    sql = (
        "SELECT s.gop_id, s.project_id, s.status, s.started_at, s.ended_at, s.summary, "
        "(SELECT COUNT(*) FROM memory_frames m "
        " WHERE m.tenant_id = s.tenant_id "
        " AND m.principal_id = s.principal_id "
        " AND m.namespace = s.namespace "
        " AND m.gop_id = s.gop_id "
        f" AND {eligible_sql('m')}) AS frame_count "
        "FROM sessions s "
        f"WHERE {' AND '.join(where_clauses)} "
        "ORDER BY s.id ASC LIMIT ?"
    )

    if isinstance(db, sqlite3.Connection):
        rows = db.execute(sql, params).fetchall()
    else:
        backend: Any = db.backend if hasattr(db, "backend") else db
        rows = backend.fetchall(sql, params)

    results: list[SessionSummary] = []
    for row in rows:
        if isinstance(row, tuple):
            gop_val, proj_val, status_val, started_val, ended_val, summary_val, count_val = row
        else:
            gop_val = row["gop_id"]
            proj_val = row["project_id"]
            status_val = row["status"]
            started_val = row["started_at"]
            ended_val = row["ended_at"]
            summary_val = row["summary"]
            count_val = row["frame_count"]
        results.append(
            SessionSummary(
                gop_id=str(gop_val),
                project_id=str(proj_val) if proj_val is not None else None,
                status=str(status_val) if status_val is not None else "active",
                started_at=str(started_val) if started_val is not None else None,
                ended_at=str(ended_val) if ended_val is not None else None,
                summary=str(summary_val) if summary_val is not None else None,
                frame_count=int(count_val or 0),
            )
        )
    return results


def end_session(
    db: MindDB | DatabaseBackend | sqlite3.Connection,
    gop_id: str,
    summary: str | None = None,
    *,
    scope: MemoryScope | None = None,
    commit: bool = True,
) -> None:
    """Mark a session as ended and optionally store its summary."""
    eff_scope = resolve_scope(scope)
    now_s = now_utc_iso()
    params = (
        now_s,
        summary,
        *eff_scope.as_tuple(),
        gop_id,
    )
    if isinstance(db, sqlite3.Connection):
        db.execute(
            "UPDATE sessions SET status = 'ended', ended_at = ?, summary = ? "
            f"WHERE {scope_sql()} AND gop_id = ?",
            params,
        )
        if commit:
            db.commit()
        return

    backend: Any = db.backend if hasattr(db, "backend") else db
    backend.execute(
        "UPDATE sessions SET status = 'ended', ended_at = ?, summary = ? "
        f"WHERE {scope_sql()} AND gop_id = ?",
        params,
    )
    if commit:
        backend.commit()


__all__ = [
    "SessionSummary",
    "end_session",
    "get_or_create_session",
    "list_active_sessions",
    "update_session_summary",
]
