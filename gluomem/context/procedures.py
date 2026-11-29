"""Verified procedural skills backed by ``procedure_metadata`` and bounded execution receipts."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, assert_never

from gluomem.frames.content_hash import content_hash, suppression_key
from gluomem.frames.store import FrameStore
from gluomem.storage.scope import MemoryScope, eligible_sql, resolve_scope, scope_sql
from gluomem.timeutil import now_utc_iso, to_storage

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "expected": self.expected,
            "actual": self.actual,
            "passed": self.passed,
            "environment": dict(self.environment),
            "observed_at": self.observed_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionReceipt:
        env = data.get("environment")
        return cls(
            action=str(data.get("action", "")),
            expected=str(data.get("expected", "")),
            actual=str(data.get("actual", "")),
            passed=bool(data.get("passed", False)),
            environment=dict(env) if isinstance(env, Mapping) else {},
            observed_at=str(data.get("observed_at", "")),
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


def _parse_verification_status(raw: str) -> VerificationStatus:
    if raw == "hypothesis":
        return "hypothesis"
    if raw == "supported":
        return "supported"
    if raw == "tested":
        return "tested"
    if raw == "refuted":
        return "refuted"
    raise ValueError(f"Unsupported verification_status: {raw!r}")


def _clean_str_tuple(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


def _row_to_procedure(row: Mapping[str, Any]) -> ProcedureRecord:
    env_raw = json.loads(str(row["environment_json"] or "{}"))
    steps_raw = json.loads(str(row["steps_json"] or "[]"))
    pitfalls_raw = json.loads(str(row["pitfalls_json"] or "[]"))
    receipts_raw = json.loads(str(row["receipts_json"] or "[]"))
    receipts = tuple(ExecutionReceipt.from_dict(r) for r in receipts_raw if isinstance(r, Mapping))
    return ProcedureRecord(
        frame_id=int(row["frame_id"]),
        scope=MemoryScope(
            str(row["tenant_id"]),
            str(row["principal_id"]),
            str(row["namespace"]),
        ),
        name=str(row["name"]),
        content=str(row["content"]),
        trigger_condition=str(row["trigger_condition"] or ""),
        environment=dict(env_raw) if isinstance(env_raw, Mapping) else {},
        steps=_clean_str_tuple(steps_raw if isinstance(steps_raw, list) else []),
        pitfalls=_clean_str_tuple(pitfalls_raw if isinstance(pitfalls_raw, list) else []),
        verification_status=_parse_verification_status(str(row["verification_status"])),
        receipts=receipts,
        updated_at=str(row["updated_at"]),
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


def get_procedure(
    store: FrameStore,
    frame_id: int,
    *,
    scope: MemoryScope | None = None,
) -> ProcedureRecord:
    """Load one active procedure by ``frame_id`` in ``scope``, or raise ``KeyError``."""
    eff_scope = resolve_scope(scope, default=store.scope)
    row = store._backend.fetchone(
        "SELECT pm.frame_id, pm.tenant_id, pm.principal_id, pm.namespace, pm.name, "
        "m.content, pm.trigger_condition, pm.environment_json, pm.steps_json, "
        "pm.pitfalls_json, pm.verification_status, pm.receipts_json, pm.updated_at "
        "FROM procedure_metadata pm "
        "JOIN memory_frames m ON m.id = pm.frame_id "
        f"WHERE pm.frame_id = ? AND {scope_sql('pm')} AND {scope_sql('m')} "
        "AND m.status IN ('active', 'candidate')",
        (frame_id, *eff_scope.as_tuple(), *eff_scope.as_tuple()),
    )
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
    now_s = now_utc_iso()

    existing_row = store._backend.fetchone(
        "SELECT pm.frame_id, pm.verification_status "
        "FROM procedure_metadata pm "
        "JOIN memory_frames m ON m.id = pm.frame_id "
        f"WHERE {scope_sql('pm')} AND {scope_sql('m')} "
        "AND pm.name = ? AND m.status = 'active' "
        "ORDER BY pm.frame_id ASC LIMIT 1",
        (*eff_scope.as_tuple(), *eff_scope.as_tuple(), clean_name),
    )

    if existing_row is not None:
        frame_id = int(existing_row["frame_id"])
        current_status = _parse_verification_status(str(existing_row["verification_status"]))
        next_status: VerificationStatus = current_status
        if verified_by_user and current_status == "hypothesis":
            next_status = "supported"
        prepared = store._prepare_index(clean_content)
        with store._backend.transaction():
            store._update(
                frame_id,
                eff_scope,
                content=clean_content,
                content_hash=content_hash(clean_content),
                suppression_key=suppression_key(clean_content),
                verified_by_user=1 if verified_by_user else 0,
            )
            store._write_index(frame_id, prepared)
            store._backend.execute(
                "UPDATE procedure_metadata "
                "SET trigger_condition = ?, environment_json = ?, steps_json = ?, "
                "pitfalls_json = ?, verification_status = ?, updated_at = ? "
                f"WHERE frame_id = ? AND {scope_sql()}",
                (
                    clean_trigger,
                    json.dumps(clean_env, sort_keys=True, ensure_ascii=False),
                    json.dumps(list(clean_steps), ensure_ascii=False),
                    json.dumps(list(clean_pitfalls), ensure_ascii=False),
                    next_status,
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

    with store._backend.transaction():
        proc = get_procedure(store, frame_id, scope=eff_scope)
        receipt = ExecutionReceipt(
            action=clean_action,
            expected=clean_expected,
            actual=clean_actual,
            passed=bool(passed),
            environment=exec_env,
            observed_at=now_s,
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

        store._backend.execute(
            "UPDATE procedure_metadata "
            "SET verification_status = ?, pitfalls_json = ?, receipts_json = ?, updated_at = ? "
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
    eff_scope = resolve_scope(scope, default=store.scope)
    eff_now = to_storage(now_iso) or now_utc_iso()
    marks = ",".join("?" for _ in wanted)
    rows = store._backend.fetchall(
        "SELECT pm.frame_id, pm.tenant_id, pm.principal_id, pm.namespace, pm.name, "
        "m.content, pm.trigger_condition, pm.environment_json, pm.steps_json, "
        "pm.pitfalls_json, pm.verification_status, pm.receipts_json, pm.updated_at "
        "FROM procedure_metadata pm "
        "JOIN memory_frames m ON m.id = pm.frame_id "
        f"WHERE {scope_sql('pm')} AND {scope_sql('m')} AND {eligible_sql('m')} "
        f"AND pm.verification_status IN ({marks}) "
        "ORDER BY CASE pm.verification_status "
        "WHEN 'tested' THEN 0 WHEN 'supported' THEN 1 WHEN 'hypothesis' THEN 2 ELSE 3 END, "
        "pm.frame_id ASC LIMIT ?",
        (*eff_scope.as_tuple(), *eff_scope.as_tuple(), eff_now, *wanted, int(limit)),
    )
    return [_row_to_procedure(r) for r in rows]


__all__ = [
    "ExecutionReceipt",
    "ProcedureRecord",
    "VerificationStatus",
    "get_procedure",
    "list_procedures",
    "record_procedure",
    "record_procedure_execution",
]
