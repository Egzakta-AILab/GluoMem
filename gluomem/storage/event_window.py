"""SQLite predicates for explicit frame event-time windows."""

from gluomem.timeutil import utc_key

EventWindow = tuple[str | None, str | None]


def sqlite_event_window_sql(window: EventWindow | None, column: str) -> tuple[str, tuple[str, ...]]:
    if window is None:
        return "", ()
    since, until = window
    clauses = []
    keys = []
    if since is not None:
        clauses.append(f" AND gluomem_utc_key({column}) >= ?")
        keys.append(utc_key(since))
    if until is not None:
        clauses.append(f" AND gluomem_utc_key({column}) <= ?")
        keys.append(utc_key(until))
    return "".join(clauses), tuple(keys)
