"""SQLite ``DatabaseBackend`` and ``SqliteFts5Store`` implementations."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import sqlite_vec

from gluomem.search.multilingual import (
    expand_fts5_query,
    fold_multilingual_text,
)
from gluomem.storage.backend import IncompatibleSchemaError
from gluomem.storage.event_window import EventWindow, sqlite_event_window_sql
from gluomem.storage.like import search_like
from gluomem.storage.scope import (
    MemoryScope,
    eligible_sql,
    kinds_sql,
    resolve_scope,
    scope_fts_token,
    scope_sql,
)
from gluomem.timeutil import now_iso as format_now_iso
from gluomem.timeutil import utc_key

SQLITE_SCHEMA_VERSION = 7

_SCHEMA_PATH: Path = Path(__file__).with_name("schema.sql")


class SqliteBackend:
    """SQLite database backend with WAL, foreign keys, and ``sqlite-vec`` loaded."""

    dialect: Literal["sqlite", "postgres"] = "sqlite"

    def __init__(self, path: Path | str, *, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError(f"vector dim must be positive, got {dim}")
        raw_str = str(path)
        if raw_str == ":memory:" or raw_str.startswith("file:"):
            self.path: Path = Path(raw_str)
            connect_target = raw_str
        else:
            resolved = Path(path).expanduser()
            resolved.parent.mkdir(parents=True, exist_ok=True)
            self.path = resolved
            connect_target = str(resolved)

        self.dim: int = dim
        self._tx_depth: int = 0
        self._pending_begin: bool = False
        self.conn: sqlite3.Connection = sqlite3.connect(
            connect_target,
            uri=raw_str.startswith("file:"),
            check_same_thread=False,
            isolation_level=None,
        )
        self.conn.row_factory = sqlite3.Row
        try:
            self._configure_connection()
            self._apply_schema()
        except Exception:
            self.conn.close()
            raise

    def _configure_connection(self) -> None:
        self.conn.create_function(
            "gluomem_utc_key",
            1,
            lambda value: utc_key(value) if value is not None else None,
            deterministic=True,
        )
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)

    def _apply_schema(self) -> None:
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {
            row[0]
            for row in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        if 1 <= version <= SQLITE_SCHEMA_VERSION:
            for table in ("sessions", "memory_frames", "knowledge_entities", "knowledge_relations"):
                columns = {row[1] for row in self.conn.execute(f"PRAGMA table_info({table})")}
                if not {"tenant_id", "principal_id", "namespace"} <= columns:
                    raise IncompatibleSchemaError(
                        "Missing SQLite scope columns; recreate the database"
                    )
            if version < SQLITE_SCHEMA_VERSION:
                stmts: list[str] = ["BEGIN IMMEDIATE;"]
                if version < 3:
                    if version == 1:
                        stmts.append(
                            "CREATE TABLE IF NOT EXISTS source_retractions ("
                            "tenant_id TEXT NOT NULL, principal_id TEXT NOT NULL, "
                            "namespace TEXT NOT NULL, source_ref TEXT NOT NULL, "
                            "retracted_at TEXT NOT NULL, "
                            "PRIMARY KEY (tenant_id, principal_id, namespace, source_ref));"
                        )
                        stmts.append(
                            "INSERT INTO source_retractions "
                            "(tenant_id, principal_id, namespace, source_ref, retracted_at) "
                            "SELECT tenant_id, principal_id, namespace, source_ref, "
                            "MIN(created_at) "
                            "FROM memory_tombstones WHERE reason = 'retracted' "
                            "AND source_ref IS NOT NULL "
                            "GROUP BY tenant_id, principal_id, namespace, source_ref "
                            "ON CONFLICT (tenant_id, principal_id, namespace, source_ref) "
                            "DO NOTHING;"
                        )
                    job_cols = {
                        row[1] for row in self.conn.execute("PRAGMA table_info(memory_jobs)")
                    }
                    if "payload_hash" not in job_cols:
                        stmts.append(
                            "ALTER TABLE memory_jobs ADD COLUMN payload_hash "
                            "TEXT NOT NULL DEFAULT '';"
                        )
                    frame_cols = {
                        row[1] for row in self.conn.execute("PRAGMA table_info(memory_frames)")
                    }
                    if "conflicts_with" not in frame_cols:
                        stmts.append(
                            "ALTER TABLE memory_frames ADD COLUMN conflicts_with "
                            "INTEGER REFERENCES memory_frames(id) ON DELETE SET NULL;"
                        )
                    prov_cols = {
                        row[1] for row in self.conn.execute("PRAGMA table_info(memory_provenance)")
                    }
                    if "message_role" not in prov_cols:
                        stmts.append("ALTER TABLE memory_provenance ADD COLUMN message_role TEXT;")
                    if "observed_at" not in prov_cols:
                        stmts.append("ALTER TABLE memory_provenance ADD COLUMN observed_at TEXT;")
                    if "span_verified" not in prov_cols:
                        stmts.append(
                            "ALTER TABLE memory_provenance ADD COLUMN "
                            "span_verified INTEGER NOT NULL DEFAULT 0;"
                        )
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS source_event_turns ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "tenant_id TEXT NOT NULL DEFAULT 'local', "
                        "principal_id TEXT NOT NULL DEFAULT 'default', "
                        "namespace TEXT NOT NULL DEFAULT 'personal', "
                        "source_event_id INTEGER NOT NULL REFERENCES source_events(id) "
                        "ON DELETE CASCADE, "
                        "event_id TEXT NOT NULL, "
                        "revision INTEGER NOT NULL DEFAULT 1, "
                        "source_ref TEXT NOT NULL, "
                        "turn_index INTEGER NOT NULL DEFAULT 0, "
                        "message_id TEXT, "
                        "role TEXT NOT NULL DEFAULT 'user', "
                        "content TEXT NOT NULL, "
                        "folded_content TEXT NOT NULL DEFAULT '', "
                        "observed_at TEXT, "
                        "consolidated INTEGER NOT NULL DEFAULT 0, "
                        "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')), "
                        "UNIQUE(source_event_id, turn_index));"
                    )
                    stmts.append(
                        "CREATE INDEX IF NOT EXISTS idx_event_turns_scope_status "
                        "ON source_event_turns(tenant_id, principal_id, namespace, consolidated);"
                    )
                    stmts.append(
                        "CREATE INDEX IF NOT EXISTS idx_event_turns_scope_ref "
                        "ON source_event_turns(tenant_id, principal_id, namespace, source_ref);"
                    )
                    stmts.append(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS source_event_turns_fts USING fts5("
                        "content, folded_content, content_rowid='id', tokenize='porter unicode61');"
                    )
                    stmts.append(
                        "CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_jobs_one_leased_per_scope "
                        "ON memory_jobs(tenant_id, principal_id, namespace) "
                        "WHERE status = 'leased';"
                    )
                if version < 4:
                    stmts.append(
                        "CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_jobs_one_leased_per_scope "
                        "ON memory_jobs(tenant_id, principal_id, namespace) "
                        "WHERE status = 'leased';"
                    )
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS working_memory_states ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "tenant_id TEXT NOT NULL DEFAULT 'local', "
                        "principal_id TEXT NOT NULL DEFAULT 'default', "
                        "namespace TEXT NOT NULL DEFAULT 'personal', "
                        "session_key TEXT NOT NULL DEFAULT 'default', "
                        "project_id TEXT, "
                        "status TEXT NOT NULL DEFAULT 'active' "
                        "CHECK(status IN ('active','archived')), "
                        "goal TEXT NOT NULL DEFAULT '', "
                        "plan_markdown TEXT NOT NULL DEFAULT '', "
                        "constraints_json TEXT NOT NULL DEFAULT '[]', "
                        "todos_json TEXT NOT NULL DEFAULT '[]', "
                        "blockers_json TEXT NOT NULL DEFAULT '[]', "
                        "handoff_notes TEXT NOT NULL DEFAULT '', "
                        "compaction_count INTEGER NOT NULL DEFAULT 0, "
                        "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')), "
                        "updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')), "
                        "UNIQUE(tenant_id, principal_id, namespace, session_key));"
                    )
                    stmts.append(
                        "CREATE INDEX IF NOT EXISTS idx_working_memory_scope_status "
                        "ON working_memory_states(tenant_id, principal_id, namespace, status);"
                    )
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS procedure_metadata ("
                        "frame_id INTEGER PRIMARY KEY REFERENCES memory_frames(id) "
                        "ON DELETE CASCADE, "
                        "tenant_id TEXT NOT NULL DEFAULT 'local', "
                        "principal_id TEXT NOT NULL DEFAULT 'default', "
                        "namespace TEXT NOT NULL DEFAULT 'personal', "
                        "name TEXT NOT NULL, "
                        "trigger_condition TEXT NOT NULL DEFAULT '', "
                        "environment_json TEXT NOT NULL DEFAULT '{}', "
                        "steps_json TEXT NOT NULL DEFAULT '[]', "
                        "pitfalls_json TEXT NOT NULL DEFAULT '[]', "
                        "verification_status TEXT NOT NULL DEFAULT 'hypothesis' "
                        "CHECK(verification_status IN "
                        "('hypothesis','supported','tested','refuted')), "
                        "receipts_json TEXT NOT NULL DEFAULT '[]', "
                        "procedure_revision INTEGER NOT NULL DEFAULT 1, "
                        "definition_hash TEXT NOT NULL DEFAULT '', "
                        "updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')));"
                    )
                    stmts.append(
                        "CREATE INDEX IF NOT EXISTS idx_procedure_meta_scope_status "
                        "ON procedure_metadata("
                        "tenant_id, principal_id, namespace, verification_status);"
                    )
                prov_cols = {
                    row[1] for row in self.conn.execute("PRAGMA table_info(memory_provenance)")
                }
                for column in ("span_start", "span_end"):
                    if column not in prov_cols:
                        stmts.append(f"ALTER TABLE memory_provenance ADD COLUMN {column} INTEGER;")
                if version < 6:
                    frame_cols_v6 = {
                        row[1] for row in self.conn.execute("PRAGMA table_info(memory_frames)")
                    }
                    for column in ("valid_from", "valid_to"):
                        if column not in frame_cols_v6:
                            stmts.append(f"ALTER TABLE memory_frames ADD COLUMN {column} TEXT;")
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS transcript_units ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "tenant_id TEXT NOT NULL DEFAULT 'local', "
                        "principal_id TEXT NOT NULL DEFAULT 'default', "
                        "namespace TEXT NOT NULL DEFAULT 'personal', "
                        "source_event_id INTEGER NOT NULL "
                        "REFERENCES source_events(id) ON DELETE CASCADE, "
                        "unit_ordinal INTEGER NOT NULL DEFAULT 0, "
                        "session_key TEXT, "
                        "speaker TEXT, "
                        "event_date TEXT, "
                        "content TEXT NOT NULL, "
                        "dated_content TEXT NOT NULL DEFAULT '', "
                        "entities_json TEXT NOT NULL DEFAULT '[]', "
                        "is_user INTEGER NOT NULL DEFAULT 0, "
                        "bytes INTEGER NOT NULL DEFAULT 0, "
                        "status TEXT NOT NULL DEFAULT 'active' "
                        "CHECK(status IN ('active','superseded','retracted')), "
                        "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')), "
                        "UNIQUE(source_event_id, unit_ordinal));"
                    )
                    stmts.append(
                        "CREATE INDEX IF NOT EXISTS idx_transcript_units_scope_status "
                        "ON transcript_units("
                        "tenant_id, principal_id, namespace, status, event_date);"
                    )
                    stmts.append(
                        "CREATE INDEX IF NOT EXISTS idx_transcript_units_event "
                        "ON transcript_units(source_event_id);"
                    )
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS transcript_unit_vec ("
                        "unit_id INTEGER PRIMARY KEY "
                        "REFERENCES transcript_units(id) ON DELETE CASCADE, "
                        "dim INTEGER NOT NULL, "
                        "mean_vec_blob BLOB, "
                        "multivec_blob BLOB NOT NULL);"
                    )
                    stmts.append(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS transcript_units_fts USING fts5("
                        "dated_content, content_rowid='id', tokenize='porter unicode61');"
                    )
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS distilled_observations ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "tenant_id TEXT NOT NULL DEFAULT 'local', "
                        "principal_id TEXT NOT NULL DEFAULT 'default', "
                        "namespace TEXT NOT NULL DEFAULT 'personal', "
                        "session_key TEXT NOT NULL, "
                        "fact TEXT NOT NULL, "
                        "event_date TEXT, "
                        "session_date TEXT, "
                        "kind TEXT NOT NULL DEFAULT 'fact', "
                        "entities_json TEXT NOT NULL DEFAULT '[]', "
                        "source_event_ids_json TEXT NOT NULL DEFAULT '[]', "
                        "source_turn_ids_json TEXT NOT NULL DEFAULT '[]', "
                        "multivec_blob BLOB, "
                        "status TEXT NOT NULL DEFAULT 'active' "
                        "CHECK(status IN ('active','superseded','retracted')), "
                        "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')));"
                    )
                    stmts.append(
                        "CREATE INDEX IF NOT EXISTS idx_distilled_obs_scope_status "
                        "ON distilled_observations("
                        "tenant_id, principal_id, namespace, status, session_key);"
                    )
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS scope_profiles ("
                        "tenant_id TEXT NOT NULL DEFAULT 'local', "
                        "principal_id TEXT NOT NULL DEFAULT 'default', "
                        "namespace TEXT NOT NULL DEFAULT 'personal', "
                        "profile_key TEXT NOT NULL, "
                        "content TEXT NOT NULL, "
                        "source_event_ids_json TEXT NOT NULL DEFAULT '[]', "
                        "updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')), "
                        "PRIMARY KEY (tenant_id, principal_id, namespace, profile_key));"
                    )
                if version < 7:
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS frame_token_vectors ("
                        "frame_id INTEGER PRIMARY KEY REFERENCES memory_frames(id) "
                        "ON DELETE CASCADE,"
                        "multivec_blob BLOB NOT NULL);"
                    )
                    stmts.append(
                        "CREATE TABLE IF NOT EXISTS chunk_token_vectors ("
                        "chunk_id INTEGER PRIMARY KEY REFERENCES memory_frame_chunks(id) "
                        "ON DELETE CASCADE,"
                        "multivec_blob BLOB NOT NULL);"
                    )
                    stmts.append("DROP TABLE IF EXISTS transcript_units_fts;")
                    stmts.append(
                        "CREATE VIRTUAL TABLE IF NOT EXISTS transcript_units_fts USING fts5("
                        "scope_status, search_content, "
                        "content_rowid='id', tokenize='unicode61 remove_diacritics 2');"
                    )
                stmts.append("COMMIT;")
                self.conn.executescript("\n".join(stmts))
                if version < 7:
                    existing_units = self.conn.execute(
                        "SELECT id, tenant_id, principal_id, namespace, status, dated_content "
                        "FROM transcript_units"
                    ).fetchall()
                    self.conn.execute("BEGIN IMMEDIATE")
                    try:
                        if existing_units:
                            fts_backfill = []
                            for r in existing_units:
                                sc = MemoryScope(
                                    str(r["tenant_id"]),
                                    str(r["principal_id"]),
                                    str(r["namespace"]),
                                )
                                fts_backfill.append(
                                    (
                                        int(r["id"]),
                                        f"{scope_fts_token(sc)}_{r['status']}",
                                        fold_multilingual_text(str(r["dated_content"] or "")),
                                    )
                                )
                            self.conn.executemany(
                                "INSERT INTO transcript_units_fts("
                                "rowid, scope_status, search_content"
                                ") VALUES (?, ?, ?)",
                                fts_backfill,
                            )
                        self.conn.execute(f"PRAGMA user_version={SQLITE_SCHEMA_VERSION}")
                        self.conn.execute("COMMIT")
                    except BaseException:
                        if self.conn.in_transaction:
                            self.conn.execute("ROLLBACK")
                        raise
                else:
                    self.conn.execute(f"PRAGMA user_version={SQLITE_SCHEMA_VERSION}")
            return
        if version != 0 or tables:
            raise IncompatibleSchemaError(
                f"Unsupported SQLite schema version {version}; recreate the database"
            )
        sql = _SCHEMA_PATH.read_text(encoding="utf-8")
        self.conn.executescript(
            "BEGIN IMMEDIATE;\n"
            + sql
            + f"CREATE VIRTUAL TABLE memory_frames_vec USING vec0(embedding float[{self.dim}]);"
            f"CREATE VIRTUAL TABLE memory_frame_chunks_vec USING vec0(embedding float[{self.dim}]);"
            f"PRAGMA user_version={SQLITE_SCHEMA_VERSION}; COMMIT;"
        )

    @property
    def in_transaction(self) -> bool:
        return self._tx_depth > 0

    def _ensure_tx_started(self) -> None:
        if self._pending_begin:
            self.conn.execute("BEGIN IMMEDIATE")
            self._pending_begin = False

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        self._ensure_tx_started()
        if (
            self._tx_depth > 0
            and not params
            and sql.strip().rstrip(";").upper() == "BEGIN IMMEDIATE"
        ):
            return self.conn.cursor()
        return self.conn.execute(sql, tuple(params))

    def insert_returning_id(
        self, sql: str, params: Sequence[Any] = (), *, id_col: str = "id"
    ) -> int:
        del id_col
        self._ensure_tx_started()
        cur = self.conn.execute(sql, tuple(params))
        if cur.lastrowid is None:
            raise RuntimeError("INSERT did not return a lastrowid")
        return int(cur.lastrowid)

    def executemany(self, sql: str, seq_of_params: Iterable[Sequence[Any]]) -> None:
        self._ensure_tx_started()
        self.conn.executemany(sql, [tuple(p) for p in seq_of_params])

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> Any:
        self._ensure_tx_started()
        row = self.conn.execute(sql, tuple(params)).fetchone()
        return row if row is not None else None

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[Any]:
        self._ensure_tx_started()
        rows = self.conn.execute(sql, tuple(params)).fetchall()
        return list(rows)

    def scalar(self, sql: str, params: Sequence[Any] = ()) -> Any:
        self._ensure_tx_started()
        row = self.conn.execute(sql, tuple(params)).fetchone()
        return row[0] if row is not None else None

    @contextmanager
    def transaction(self) -> Iterator[None]:
        if self._tx_depth == 0:
            self._tx_depth = 1
            self._pending_begin = True
            try:
                yield
            except BaseException:
                try:
                    if self.conn.in_transaction:
                        self.conn.execute("ROLLBACK")
                finally:
                    self._pending_begin = False
                    self._tx_depth = 0
                raise
            else:
                try:
                    if self.conn.in_transaction:
                        self.conn.execute("COMMIT")
                finally:
                    self._pending_begin = False
                    self._tx_depth = 0
        else:
            self._ensure_tx_started()
            depth = self._tx_depth
            sp = f"gluo_sp_{depth}"
            self.conn.execute(f"SAVEPOINT {sp}")
            self._tx_depth += 1
            try:
                yield
            except BaseException:
                try:
                    if self.conn.in_transaction:
                        self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp}")
                        self.conn.execute(f"RELEASE SAVEPOINT {sp}")
                finally:
                    self._tx_depth -= 1
                raise
            else:
                try:
                    if self.conn.in_transaction:
                        self.conn.execute(f"RELEASE SAVEPOINT {sp}")
                finally:
                    self._tx_depth -= 1

    def commit(self) -> None:
        if self._tx_depth == 0 and self.conn.in_transaction:
            self.conn.commit()

    def rollback(self) -> None:
        if self.conn.in_transaction:
            self.conn.rollback()

    def close(self) -> None:
        self.conn.close()


class SqliteFts5Store:
    """Full-text search store backed by SQLite FTS5 (`memory_frames_fts`)."""

    def __init__(self, backend: SqliteBackend) -> None:
        self._backend: SqliteBackend = backend

    def upsert(self, rowid: int, content: str, *, commit: bool = False) -> None:
        rid = int(rowid)
        folded = fold_multilingual_text(content)
        self._backend.execute("DELETE FROM memory_frames_fts WHERE rowid = ?", (rid,))
        self._backend.execute(
            "INSERT INTO memory_frames_fts(rowid, content, folded_content) VALUES (?, ?, ?)",
            (rid, content, folded),
        )
        self._backend.execute(
            "UPDATE memory_frames SET folded_content = ? WHERE id = ?",
            (folded, rid),
        )
        if commit:
            self._backend.commit()

    def delete(self, rowid: int, *, commit: bool = False) -> None:
        self._backend.execute("DELETE FROM memory_frames_fts WHERE rowid = ?", (int(rowid),))
        if commit:
            self._backend.commit()

    def search(
        self,
        sanitized_query: str,
        limit: int,
        *,
        scope: MemoryScope | None = None,
        now_iso: str | None = None,
        match_any: bool = False,
        kinds: Sequence[str] | None = None,
        event_window: EventWindow | None = None,
    ) -> list[int]:
        if not sanitized_query or limit <= 0:
            return []
        eff_scope = resolve_scope(scope)
        eff_now = format_now_iso(now_iso)
        kind_clause, kind_params = kinds_sql(kinds, "m")
        window_clause, window_params = sqlite_event_window_sql(event_window, "m.event_time")
        match_expr = expand_fts5_query(sanitized_query, match_any=match_any) or sanitized_query
        try:
            rows = self._backend.fetchall(
                "SELECT f.rowid AS rowid FROM memory_frames_fts f "
                "JOIN memory_frames m ON m.id = f.rowid "
                f"WHERE memory_frames_fts MATCH ? AND {scope_sql('m')} "
                f"AND {eligible_sql('m')}{kind_clause}{window_clause} "
                "ORDER BY f.rank, f.rowid ASC LIMIT ?",
                (
                    match_expr,
                    *eff_scope.as_tuple(),
                    eff_now,
                    *kind_params,
                    *window_params,
                    int(limit),
                ),
            )
        except sqlite3.OperationalError:
            return []
        return [int(r["rowid"]) for r in rows]

    def search_like(
        self,
        query: str | list[str],
        limit: int,
        *,
        scope: MemoryScope | None = None,
        now_iso: str | None = None,
        kinds: Sequence[str] | None = None,
        event_window: EventWindow | None = None,
    ) -> list[int]:
        return search_like(
            self._backend,
            query,
            limit,
            scope=scope,
            now=now_iso,
            kinds=kinds,
            event_window=event_window,
        )

    def get_text(self, rowid: int) -> str | None:
        val = self._backend.scalar(
            "SELECT content FROM memory_frames_fts WHERE rowid = ?", (int(rowid),)
        )
        return str(val) if val is not None else None

    def clear(self, *, commit: bool = False) -> None:
        self._backend.execute("DELETE FROM memory_frames_fts")
        if commit:
            self._backend.commit()


__all__ = ["SqliteBackend", "SqliteFts5Store"]
