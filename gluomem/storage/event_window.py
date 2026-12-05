"""SQLite and PostgreSQL predicates for explicit frame event-time windows."""

from __future__ import annotations

from gluomem.timeutil import utc_key

EventWindow = tuple[str | None, str | None]


def sqlite_event_window_sql(window: EventWindow | None, column: str) -> tuple[str, tuple[str, ...]]:
    if window is None:
        return "", ()
    since, until = window
    clauses: list[str] = []
    keys: list[str] = []
    if since is not None:
        clauses.append(f" AND gluomem_utc_key({column}) >= ?")
        keys.append(utc_key(since))
    if until is not None:
        clauses.append(f" AND gluomem_utc_key({column}) <= ?")
        keys.append(utc_key(until))
    return "".join(clauses), tuple(keys)


def pg_event_window_sql(window: EventWindow | None, column: str) -> tuple[str, tuple[str, ...]]:
    """PostgreSQL predicate pushing explicit event-time bounds into indexed SQL queries."""
    if window is None:
        return "", ()
    since, until = window
    clauses: list[str] = []
    keys: list[str] = []
    if since is not None:
        clauses.append(f" AND CAST(NULLIF({column}, '') AS timestamptz) >= CAST(? AS timestamptz)")
        keys.append(utc_key(since))
    if until is not None:
        clauses.append(f" AND CAST(NULLIF({column}, '') AS timestamptz) <= CAST(? AS timestamptz)")
        keys.append(utc_key(until))
    return "".join(clauses), tuple(keys)


def event_window_sql(
    dialect: str, window: EventWindow | None, column: str
) -> tuple[str, tuple[str, ...]]:
    if dialect == "postgres":
        return pg_event_window_sql(window, column)
    return sqlite_event_window_sql(window, column)
