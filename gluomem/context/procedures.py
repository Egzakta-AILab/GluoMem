"""Verified procedural skills backed by ``procedure_metadata`` and bounded execution receipts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, assert_never

from gluomem.frames.content_hash import content_hash, suppression_key
from gluomem.frames.generation import lock_scope_generation
from gluomem.frames.store import FrameStore
from gluomem.storage.scope import MemoryScope, eligible_sql, resolve_scope, scope_sql
from gluomem.timeutil import now_utc_iso, to_storage

if TYPE_CHECKING:
    from gluomem.storage.backend import DatabaseBackend

VerificationStatus = Literal["hypothesis", "supported", "tested", "refuted"]
_EnvMatch = Literal["exact", "partial", "mismatch"]

_MAX_RECEIPTS = 20

_VALID_STATUSES: frozenset[str] = frozenset({"hypothesis", "supported", "tested", "refuted"})


@dataclass(frozen=True, slots=True)
class ExecutionReceipt:
    """One recorded execution observation for a procedure (never grants shell authority)."""

    action: str
    expected: str
    actual: str
    passed: bool
    environment: dict[str, Any]
    observed_at: str
    procedure_revision: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "expected": self.expected,
            "actual": self.actual,
            "passed": self.passed,
            "environment": dict(self.environment),
            "observed_at": self.observed_at,
            "procedure_revision": self.procedure_revision,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionReceipt:
        env = data.get("environment")
        raw_rev = data.get("procedure_revision", 1)
        try:
            parsed_rev = int(raw_rev)
        except (TypeError, ValueError):
            parsed_rev = 1
        return cls(
            action=str(data.get("action", "")),
            expected=str(data.get("expected", "")),
            actual=str(data.get("actual", "")),
            passed=bool(data.get("passed", False)),
            environment=dict(env) if isinstance(env, Mapping) else {},
            observed_at=str(data.get("observed_at", "")),
            procedure_revision=max(1, parsed_rev),
        )


@dataclass(frozen=True, slots=True)
class ProcedureRecord:
    """Structured procedural skill linked 1:1 with a ``kind='procedure'`` frame."""

    frame_id: int
    scope: MemoryScope
    name: str
    content: str
    trigger_condition: str
    environment: dict[str, Any]
    steps: tuple[str, ...]
    pitfalls: tuple[str, ...]
    verification_status: VerificationStatus
    receipts: tuple[ExecutionReceipt, ...]
    updated_at: str
    procedure_revision: int = 1
    definition_hash: str = ""


def _parse_verification_status(raw: str) -> VerificationStatus:
    match raw:
        case "hypothesis":
            return "hypothesis"
        case "supported":
            return "supported"
        case "tested":
            return "tested"
        case "refuted":
            return "refuted"
        case _:
            raise ValueError(f"Unsupported verification_status: {raw!r}")


def _status_rank(status: VerificationStatus) -> int:
    match status:
        case "tested":
            return 0
        case "supported":
            return 1
        case "hypothesis":
            return 2
        case "refuted":
            return 3
        case _ as unreachable:
            assert_never(unreachable)


def _clean_str_tuple(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _definition_hash(
    *,
    content: str,
    trigger_condition: str,
    steps: Sequence[str],
    pitfalls: Sequence[str],
    environment: Mapping[str, Any],
) -> str:
    payload = {
        "content": content.strip(),
        "trigger_condition": trigger_condition.strip(),
        "steps": list(_clean_str_tuple(steps)),
        "pitfalls": list(_clean_str_tuple(pitfalls)),
        "environment": dict(environment),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _has_revision_columns(backend: DatabaseBackend) -> bool:
    if backend.dialect == "sqlite":
        rows = backend.fetchall("PRAGMA table_info(procedure_metadata)")
        cols = {str(r["name"]) for r in rows}
        return {"procedure_revision", "definition_hash"} <= cols
    rows = backend.fetchall(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = ANY(current_schemas(false)) "
        "AND table_name = 'procedure_metadata' "
        "AND column_name IN ('procedure_revision', 'definition_hash')"
    )
    return len({str(r["column_name"]) for r in rows}) == 2


def _ensure_revision_columns(backend: DatabaseBackend) -> bool:
    if _has_revision_columns(backend):
        return True
    if backend.dialect != "sqlite":
        return False
    rows = backend.fetchall("PRAGMA table_info(procedure_metadata)")
    cols = {str(r["name"]) for r in rows}
    if "procedure_revision" not in cols:
        backend.execute(
            "ALTER TABLE procedure_metadata "
            "ADD COLUMN procedure_revision INTEGER NOT NULL DEFAULT 1"
        )
    if "definition_hash" not in cols:
        backend.execute(
            "ALTER TABLE procedure_metadata ADD COLUMN definition_hash TEXT NOT NULL DEFAULT ''"
        )
    return True


def _procedure_select_columns(has_rev_cols: bool) -> str:
    base = (
        "pm.frame_id, pm.tenant_id, pm.principal_id, pm.namespace, pm.name, "
        "m.content, m.verified_by_user, pm.trigger_condition, pm.environment_json, "
        "pm.steps_json, pm.pitfalls_json, pm.verification_status, pm.receipts_json, "
        "pm.updated_at"
    )
    if has_rev_cols:
        return f"{base}, pm.procedure_revision, pm.definition_hash"
    return base


def _row_to_procedure(row: Mapping[str, Any]) -> ProcedureRecord:
    env_raw = json.loads(str(row["environment_json"] or "{}"))
    steps_raw = json.loads(str(row["steps_json"] or "[]"))
    pitfalls_raw = json.loads(str(row["pitfalls_json"] or "[]"))
    receipts_raw = json.loads(str(row["receipts_json"] or "[]"))

    content = str(row["content"])
    trigger_condition = str(row["trigger_condition"] or "")
    environment = dict(env_raw) if isinstance(env_raw, Mapping) else {}
    steps = _clean_str_tuple(steps_raw if isinstance(steps_raw, list) else [])
    pitfalls = _clean_str_tuple(pitfalls_raw if isinstance(pitfalls_raw, list) else [])

    row_keys = set(row.keys())
    raw_rev = row["procedure_revision"] if "procedure_revision" in row_keys else 1
    procedure_revision = max(1, int(raw_rev or 1))
    stored_hash = str(row["definition_hash"] or "") if "definition_hash" in row_keys else ""
    verified_by_user = bool(row["verified_by_user"]) if "verified_by_user" in row_keys else False

    live_hash = _definition_hash(
        content=content,
        trigger_condition=trigger_condition,
        steps=steps,
        pitfalls=pitfalls,
        environment=environment,
    )
    stored_status = _parse_verification_status(str(row["verification_status"]))
    all_receipts = tuple(
        ExecutionReceipt.from_dict(r) for r in receipts_raw if isinstance(r, Mapping)
    )

    if stored_hash and stored_hash != live_hash:
        effective_status: VerificationStatus = "supported" if verified_by_user else "hypothesis"
        effective_receipts: tuple[ExecutionReceipt, ...] = ()
        effective_hash = live_hash
    else:
        effective_status = stored_status
        effective_receipts = tuple(
            r for r in all_receipts if r.procedure_revision == procedure_revision
        )
        effective_hash = stored_hash or live_hash

    return ProcedureRecord(
        frame_id=int(row["frame_id"]),
        scope=MemoryScope(
            str(row["tenant_id"]),
            str(row["principal_id"]),
            str(row["namespace"]),
        ),
        name=str(row["name"]),
        content=content,
        trigger_condition=trigger_condition,
        environment=environment,
        steps=steps,
        pitfalls=pitfalls,
        verification_status=effective_status,
        receipts=effective_receipts,
        updated_at=str(row["updated_at"]),
        procedure_revision=procedure_revision,
        definition_hash=effective_hash,
    )


def _compare_environment(proc_env: Mapping[str, Any], exec_env: Mapping[str, Any]) -> _EnvMatch:
    if not proc_env:
        return "exact"
    if not exec_env:
        return "partial"
    missing_any = False
    for key, expected_val in proc_env.items():
        if key not in exec_env:
            missing_any = True
            continue
        if str(exec_env[key]).strip().lower() != str(expected_val).strip().lower():
            return "mismatch"
    return "partial" if missing_any else "exact"


def _fetch_procedure_row(
    store: FrameStore,
    frame_id: int,
    *,
    scope: MemoryScope,
    has_rev_cols: bool,
) -> Mapping[str, Any] | None:
    cols = _procedure_select_columns(has_rev_cols)
    return store._backend.fetchone(
        f"SELECT {cols} "
        "FROM procedure_metadata pm "
        "JOIN memory_frames m ON m.id = pm.frame_id "
        f"WHERE pm.frame_id = ? AND {scope_sql('pm')} AND {scope_sql('m')} "
        "AND m.status IN ('active', 'candidate')",
        (frame_id, *scope.as_tuple(), *scope.as_tuple()),
    )


def get_procedure(
    store: FrameStore,
    frame_id: int,
    *,
    scope: MemoryScope | None = None,
) -> ProcedureRecord:
    """Load one active procedure by ``frame_id`` in ``scope``, or raise ``KeyError``."""
    eff_scope = resolve_scope(scope, default=store.scope)
    has_rev_cols = _has_revision_columns(store._backend)
    row = _fetch_procedure_row(store, frame_id, scope=eff_scope, has_rev_cols=has_rev_cols)
    if row is None:
        raise KeyError(f"Procedure {frame_id} not found")
    return _row_to_procedure(row)


def record_procedure(
    store: FrameStore,
    *,
    name: str,
    content: str,
    trigger_condition: str,
    steps: Sequence[str] = (),
    pitfalls: Sequence[str] = (),
    environment: Mapping[str, Any] | None = None,
    scope: MemoryScope | None = None,
    verified_by_user: bool = False,
    gop_id: str | None = None,
) -> ProcedureRecord:
    """Create or update a ``kind='procedure'`` frame and its ``procedure_metadata`` row."""
    clean_name = name.strip()
    clean_content = content.strip()
    if not clean_name:
        raise ValueError("procedure name must be non-empty")
    if not clean_content:
        raise ValueError("procedure content must be non-empty")

    eff_scope = resolve_scope(scope, default=store.scope)
    clean_trigger = trigger_condition.strip()
    clean_steps = _clean_str_tuple(steps)
    clean_pitfalls = _clean_str_tuple(pitfalls)
    clean_env = dict(environment or {})
    new_def_hash = _definition_hash(
        content=clean_content,
        trigger_condition=clean_trigger,
        steps=clean_steps,
        pitfalls=clean_pitfalls,
        environment=clean_env,
    )
    now_s = now_utc_iso()
    has_rev_cols = _ensure_revision_columns(store._backend)
    cols = _procedure_select_columns(has_rev_cols)

    existing_preview = store._backend.fetchone(
        f"SELECT pm.frame_id FROM procedure_metadata pm "
        "JOIN memory_frames m ON m.id = pm.frame_id "
        f"WHERE {scope_sql('pm')} AND {scope_sql('m')} "
        "AND pm.name = ? AND m.status = 'active' "
        "ORDER BY pm.frame_id ASC LIMIT 1",
        (*eff_scope.as_tuple(), *eff_scope.as_tuple(), clean_name),
    )

    if existing_preview is not None:
        prepared = store._prepare_index(clean_content)
        with store._backend.transaction():
            lock_scope_generation(store._backend, eff_scope)
            existing_row = store._backend.fetchone(
                f"SELECT {cols} FROM procedure_metadata pm "
                "JOIN memory_frames m ON m.id = pm.frame_id "
                f"WHERE {scope_sql('pm')} AND {scope_sql('m')} "
                "AND pm.name = ? AND m.status = 'active' "
                "ORDER BY pm.frame_id ASC LIMIT 1",
                (*eff_scope.as_tuple(), *eff_scope.as_tuple(), clean_name),
            )
            if existing_row is not None:
                frame_id = int(existing_row["frame_id"])
                row_keys = set(existing_row.keys())
                current_revision = (
                    max(1, int(existing_row["procedure_revision"] or 1))
                    if "procedure_revision" in row_keys
                    else 1
                )
                old_stored_hash = (
                    str(existing_row["definition_hash"] or "")
                    if "definition_hash" in row_keys
                    else ""
                )
                old_proc = _row_to_procedure(existing_row)
                old_live_hash = _definition_hash(
                    content=old_proc.content,
                    trigger_condition=old_proc.trigger_condition,
                    steps=old_proc.steps,
                    pitfalls=old_proc.pitfalls,
                    environment=old_proc.environment,
                )
                is_material_edit = (new_def_hash != old_live_hash) or (
                    bool(old_stored_hash) and new_def_hash != old_stored_hash
                )
                if is_material_edit:
                    next_revision = current_revision + 1
                    next_status: VerificationStatus = (
                        "supported" if verified_by_user else "hypothesis"
                    )
                    next_receipts_json = "[]"
                else:
                    next_revision = current_revision
                    current_status = old_proc.verification_status
                    next_status = (
                        "supported"
                        if (verified_by_user and current_status == "hypothesis")
                        else current_status
                    )
                    next_receipts_json = json.dumps(
                        [r.to_dict() for r in old_proc.receipts], ensure_ascii=False
                    )

                store._update(
                    frame_id,
                    eff_scope,
                    content=clean_content,
                    content_hash=content_hash(clean_content),
                    suppression_key=suppression_key(clean_content),
                    verified_by_user=1 if verified_by_user else 0,
                )
                store._write_index(frame_id, prepared)
                if has_rev_cols:
                    store._backend.execute(
                        "UPDATE procedure_metadata "
                        "SET trigger_condition = ?, environment_json = ?, steps_json = ?, "
                        "pitfalls_json = ?, verification_status = ?, receipts_json = ?, "
                        "procedure_revision = ?, definition_hash = ?, updated_at = ? "
                        f"WHERE frame_id = ? AND {scope_sql()}",
                        (
                            clean_trigger,
                            json.dumps(clean_env, sort_keys=True, ensure_ascii=False),
                            json.dumps(list(clean_steps), ensure_ascii=False),
                            json.dumps(list(clean_pitfalls), ensure_ascii=False),
                            next_status,
                            next_receipts_json,
                            next_revision,
                            new_def_hash,
                            now_s,
                            frame_id,
                            *eff_scope.as_tuple(),
                        ),
                    )
                else:
                    store._backend.execute(
                        "UPDATE procedure_metadata "
                        "SET trigger_condition = ?, environment_json = ?, steps_json = ?, "
                        "pitfalls_json = ?, verification_status = ?, receipts_json = ?, "
                        "updated_at = ? "
                        f"WHERE frame_id = ? AND {scope_sql()}",
                        (
                            clean_trigger,
                            json.dumps(clean_env, sort_keys=True, ensure_ascii=False),
                            json.dumps(list(clean_steps), ensure_ascii=False),
                            json.dumps(list(clean_pitfalls), ensure_ascii=False),
                            next_status,
                            next_receipts_json,
                            now_s,
                            frame_id,
                            *eff_scope.as_tuple(),
                        ),
                    )
                return get_procedure(store, frame_id, scope=eff_scope)

    initial_status: VerificationStatus = "supported" if verified_by_user else "hypothesis"
    frame = store.create_i_frame(
        gop_id or f"procedures:{eff_scope.namespace}",
        clean_content,
        importance="important",
        source="user_stated" if verified_by_user else "agent_inferred",
        trust="trusted" if verified_by_user else "normal",
        scope=eff_scope,
        kind="procedure",
        verified_by_user=verified_by_user,
        deduplicate=False,
    )
    with store._backend.transaction():
        if has_rev_cols:
            store._backend.execute(
                "INSERT INTO procedure_metadata "
                "(frame_id, tenant_id, principal_id, namespace, name, trigger_condition, "
                "environment_json, steps_json, pitfalls_json, verification_status, "
                "receipts_json, procedure_revision, definition_hash, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', 1, ?, ?)",
                (
                    frame.id,
                    *eff_scope.as_tuple(),
                    clean_name,
                    clean_trigger,
                    json.dumps(clean_env, sort_keys=True, ensure_ascii=False),
                    json.dumps(list(clean_steps), ensure_ascii=False),
                    json.dumps(list(clean_pitfalls), ensure_ascii=False),
                    initial_status,
                    new_def_hash,
                    now_s,
                ),
            )
        else:
            store._backend.execute(
                "INSERT INTO procedure_metadata "
                "(frame_id, tenant_id, principal_id, namespace, name, trigger_condition, "
                "environment_json, steps_json, pitfalls_json, verification_status, "
                "receipts_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '[]', ?)",
                (
                    frame.id,
                    *eff_scope.as_tuple(),
                    clean_name,
                    clean_trigger,
                    json.dumps(clean_env, sort_keys=True, ensure_ascii=False),
                    json.dumps(list(clean_steps), ensure_ascii=False),
                    json.dumps(list(clean_pitfalls), ensure_ascii=False),
                    initial_status,
                    now_s,
                ),
            )
    return get_procedure(store, frame.id, scope=eff_scope)


def _next_verification_status(
    current: VerificationStatus,
    *,
    passed: bool,
    has_concrete_evidence: bool,
    env_match: _EnvMatch,
) -> VerificationStatus:
    match env_match:
        case "mismatch":
            match current:
                case "tested":
                    return "supported"
                case "hypothesis" | "supported" | "refuted":
                    return current
                case _ as unreachable:
                    assert_never(unreachable)
        case "exact" | "partial":
            if not passed:
                return "refuted"
            if not has_concrete_evidence:
                return current
            match current:
                case "hypothesis" | "supported" | "tested":
                    return "tested"
                case "refuted":
                    return "supported"
                case _ as unreachable:
                    assert_never(unreachable)
        case _ as unreachable:
            assert_never(unreachable)


def record_procedure_execution(
    store: FrameStore,
    frame_id: int,
    *,
    action: str,
    expected: str,
    actual: str,
    passed: bool,
    environment: Mapping[str, Any] | None = None,
    scope: MemoryScope | None = None,
    observed_at: str | None = None,
) -> ProcedureRecord:
    """Append an ``ExecutionReceipt`` (capped at 20) and transition ``verification_status``."""
    eff_scope = resolve_scope(scope, default=store.scope)
    now_s = to_storage(observed_at) or now_utc_iso()
    clean_action = action.strip()
    clean_expected = expected.strip()
    clean_actual = actual.strip()
    exec_env = dict(environment or {})
    has_rev_cols = _ensure_revision_columns(store._backend)

    with store._backend.transaction():
        lock_scope_generation(store._backend, eff_scope)
        raw_row = _fetch_procedure_row(store, frame_id, scope=eff_scope, has_rev_cols=has_rev_cols)
        if raw_row is None:
            raise KeyError(f"Procedure {frame_id} not found")
        proc = _row_to_procedure(raw_row)
        row_keys = set(raw_row.keys())
        stored_hash = str(raw_row["definition_hash"] or "") if "definition_hash" in row_keys else ""
        was_externally_mutated = bool(stored_hash) and stored_hash != proc.definition_hash
        target_revision = (
            proc.procedure_revision + 1 if was_externally_mutated else proc.procedure_revision
        )

        receipt = ExecutionReceipt(
            action=clean_action,
            expected=clean_expected,
            actual=clean_actual,
            passed=bool(passed),
            environment=exec_env,
            observed_at=now_s,
            procedure_revision=target_revision,
        )
        receipts = (*proc.receipts, receipt)[-_MAX_RECEIPTS:]
        env_match = _compare_environment(proc.environment, exec_env)
        has_concrete_evidence = bool(clean_action and clean_actual)
        next_status = _next_verification_status(
            proc.verification_status,
            passed=bool(passed),
            has_concrete_evidence=has_concrete_evidence,
            env_match=env_match,
        )

        pitfalls = list(proc.pitfalls)
        if env_match == "mismatch":
            note = (
                f"Environment mismatch ({json.dumps(exec_env, sort_keys=True)} vs "
                f"{json.dumps(proc.environment, sort_keys=True)})"
            )
            if note not in pitfalls:
                pitfalls.append(note)
        if not passed:
            counterexample = (
                f"Failed ({clean_action or 'execution'}): "
                f"expected {clean_expected or 'success'}, got {clean_actual or 'failure'}"
            )
            if counterexample not in pitfalls:
                pitfalls.append(counterexample)

        updated_def_hash = _definition_hash(
            content=proc.content,
            trigger_condition=proc.trigger_condition,
            steps=proc.steps,
            pitfalls=pitfalls,
            environment=proc.environment,
        )

        if has_rev_cols:
            store._backend.execute(
                "UPDATE procedure_metadata "
                "SET verification_status = ?, pitfalls_json = ?, receipts_json = ?, "
                "procedure_revision = ?, definition_hash = ?, updated_at = ? "
                f"WHERE frame_id = ? AND {scope_sql()}",
                (
                    next_status,
                    json.dumps(pitfalls, ensure_ascii=False),
                    json.dumps([r.to_dict() for r in receipts], ensure_ascii=False),
                    target_revision,
                    updated_def_hash,
                    now_s,
                    frame_id,
                    *eff_scope.as_tuple(),
                ),
            )
        else:
            store._backend.execute(
                "UPDATE procedure_metadata "
                "SET verification_status = ?, pitfalls_json = ?, receipts_json = ?, "
                "updated_at = ? "
                f"WHERE frame_id = ? AND {scope_sql()}",
                (
                    next_status,
                    json.dumps(pitfalls, ensure_ascii=False),
                    json.dumps([r.to_dict() for r in receipts], ensure_ascii=False),
                    now_s,
                    frame_id,
                    *eff_scope.as_tuple(),
                ),
            )
        return get_procedure(store, frame_id, scope=eff_scope)


def list_procedures(
    store: FrameStore,
    *,
    statuses: Sequence[str] = ("tested", "supported"),
    scope: MemoryScope | None = None,
    limit: int = 50,
    now_iso: str | None = None,
) -> list[ProcedureRecord]:
    """List recall-eligible scoped procedures matching ``statuses`` in deterministic order."""
    if limit <= 0:
        return []
    wanted = [s for s in statuses if s in _VALID_STATUSES]
    if not wanted:
        return []
    wanted_set = set(wanted)
    eff_scope = resolve_scope(scope, default=store.scope)
    eff_now = to_storage(now_iso) or now_utc_iso()
    has_rev_cols = _has_revision_columns(store._backend)
    cols = _procedure_select_columns(has_rev_cols)

    # External frame edits can only downgrade stored 'tested'/'refuted' rows to
    # 'hypothesis'/'supported'; filter in SQL only when downgrades cannot enter wanted_set.
    if wanted_set <= {"tested", "refuted"}:
        marks = ",".join("?" for _ in wanted)
        rows = store._backend.fetchall(
            f"SELECT {cols} "
            "FROM procedure_metadata pm "
            "JOIN memory_frames m ON m.id = pm.frame_id "
            f"WHERE {scope_sql('pm')} AND {scope_sql('m')} AND {eligible_sql('m')} "
            f"AND pm.verification_status IN ({marks}) "
            "ORDER BY pm.frame_id ASC",
            (*eff_scope.as_tuple(), *eff_scope.as_tuple(), eff_now, *wanted),
        )
    else:
        rows = store._backend.fetchall(
            f"SELECT {cols} "
            "FROM procedure_metadata pm "
            "JOIN memory_frames m ON m.id = pm.frame_id "
            f"WHERE {scope_sql('pm')} AND {scope_sql('m')} AND {eligible_sql('m')} "
            "ORDER BY pm.frame_id ASC",
            (*eff_scope.as_tuple(), *eff_scope.as_tuple(), eff_now),
        )

    matched = [
        proc for r in rows if (proc := _row_to_procedure(r)).verification_status in wanted_set
    ]
    matched.sort(key=lambda p: (_status_rank(p.verification_status), p.frame_id))
    return matched[: int(limit)]


__all__ = [
    "ExecutionReceipt",
    "ProcedureRecord",
    "VerificationStatus",
    "get_procedure",
    "list_procedures",
    "record_procedure",
    "record_procedure_execution",
]
