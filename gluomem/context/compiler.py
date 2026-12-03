"""KV-cache-frozen L0/L1 context compiler and L2 progressive source drill-down."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from gluomem.context.procedures import list_procedures
from gluomem.context.working_memory import (
    WorkingMemoryState,
    estimate_tokens,
    get_working_state,
)
from gluomem.frames.eligibility import is_recall_eligible
from gluomem.frames.lifecycle import version_lineage
from gluomem.frames.provenance import ProvenanceRecord, get_frames_provenance
from gluomem.frames.sessions import list_active_sessions
from gluomem.frames.store import _COLUMNS, Frame, FrameStore
from gluomem.storage.scope import MemoryScope, eligible_sql, resolve_scope, scope_sql
from gluomem.timeutil import now_utc_iso, utc_key

_L0_OPEN = '<l0_core_memory contract="apply_preferences_ground_facts">'
_L0_CLOSE = "</l0_core_memory>"
_L1_OPEN = '<l1_memory_index contract="drill_down_with_expand_memory_source">'
_L1_CLOSE = "</l1_memory_index>"


@dataclass(frozen=True, slots=True)
class CompiledContext:
    """Compiled L0 core + L1 signpost index + dynamic working block with prefix hash."""

    l0_text: str
    l0_tokens: int
    l0_frame_ids: tuple[int, ...]
    l1_text: str
    l1_tokens: int
    l1_line_count: int
    l1_session_ids: tuple[str, ...]
    l1_procedure_ids: tuple[int, ...]
    working_text: str
    working_tokens: int
    system_prefix: str
    prefix_sha256: str


@dataclass(frozen=True, slots=True)
class ExpandedSourceResult:
    """L2 drill-down result combining I+P+B units, safe lineage, provenance, and raw turns."""

    scope: MemoryScope
    frame_id: int | None
    gop_id: str | None
    source_ref: str | None
    units: tuple[dict[str, Any], ...]
    version_lineage: tuple[dict[str, Any], ...]
    provenance: tuple[ProvenanceRecord, ...]
    source_turns: tuple[dict[str, Any], ...]
    redacted_count: int
    rendered_text: str
    estimated_tokens: int


def _collapse_line(text: str, *, max_chars: int = 180) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[: max_chars - 3].rsplit(" ", 1)[0].rstrip()
    return f"{cut}..." if cut else collapsed[: max_chars - 3] + "..."


def _format_working_block(state: WorkingMemoryState) -> str:
    lines: list[str] = [f'<working_memory session="{state.session_key}" status="{state.status}">']
    if state.goal:
        lines.append(f"Goal: {state.goal}")
    if state.constraints:
        lines.append("Constraints:")
        for c in state.constraints:
            lines.append(f"- {c}")
    if state.todos:
        lines.append("Todos:")
        for t in state.todos:
            lines.append(f"- [{t['status']}] ({t['id']}) {t['content']}")
    if state.blockers:
        lines.append("Blockers:")
        for b in state.blockers:
            lines.append(f"- {b}")
    if state.plan_markdown.strip():
        lines.append("Plan:")
        lines.append(state.plan_markdown.strip())
    if state.handoff_notes.strip():
        lines.append(f"Handoff: {state.handoff_notes.strip()}")
    lines.append("</working_memory>")
    return "\n".join(lines)


def compile_session_context(
    store: FrameStore,
    *,
    scope: MemoryScope | None = None,
    session_key: str | None = None,
    project_id: str | None = None,
    l0_token_budget: int = 1200,
    l1_token_budget: int = 1500,
    l1_max_lines: int = 200,
) -> CompiledContext:
    """Compile a deterministic KV-cache-stable L0/L1 system prefix and dynamic working block."""
    eff_scope = resolve_scope(scope, default=store.scope)
    eff_now = now_utc_iso()

    working_state: WorkingMemoryState | None = None
    if session_key is not None:
        ws = get_working_state(store, session_key, scope=eff_scope)
        if ws is not None and ws.status == "active":
            working_state = ws

    # --- L0 Core Memory ---
    l0_rows = store._backend.fetchall(
        f"SELECT {_COLUMNS} FROM memory_frames "
        f"WHERE {scope_sql()} AND {eligible_sql()} "
        "AND (pinned = 1 OR kind IN ('preference', 'profile')) "
        "ORDER BY pinned DESC, verified_by_user DESC, id ASC",
        (*eff_scope.as_tuple(), eff_now),
    )
    l0_lines: list[str] = []
    l0_frame_ids: list[int] = []

    def _l0_candidate_text(extra_line: str) -> str:
        return "\n".join((_L0_OPEN, *l0_lines, extra_line, _L0_CLOSE))

    if working_state is not None:
        for constraint in working_state.constraints:
            line = f"- [constraint] {' '.join(constraint.split())}"
            if estimate_tokens(_l0_candidate_text(line)) <= l0_token_budget:
                l0_lines.append(line)

    for row in l0_rows:
        frame = store._row_to_frame(row)
        clean = " ".join(frame.indexable_text.split())
        if not clean:
            continue
        tags = [f"mem:{frame.id}", frame.kind]
        if frame.pinned:
            tags.append("pinned")
        if frame.verified_by_user:
            tags.append("verified")
        line = f"- [{' | '.join(tags)}] {clean}"
        if estimate_tokens(_l0_candidate_text(line)) <= l0_token_budget:
            l0_lines.append(line)
            l0_frame_ids.append(frame.id)

    l0_text = "\n".join((_L0_OPEN, *l0_lines, _L0_CLOSE)) if l0_lines else ""
    l0_tokens = estimate_tokens(l0_text)

    # --- L1 Signpost Index ---
    l1_lines: list[str] = []
    l1_session_ids: list[str] = []
    l1_procedure_ids: list[int] = []

    def _l1_candidate_text(extra_line: str) -> str:
        return "\n".join((_L1_OPEN, *l1_lines, extra_line, _L1_CLOSE))

    sessions = list_active_sessions(
        store.db,
        project_id=project_id,
        scope=eff_scope,
        limit=max(0, l1_max_lines),
        include_ended=True,
        now_iso=eff_now,
    )
    for sess in sessions:
        if len(l1_lines) >= l1_max_lines:
            break
        summary_snippet = _collapse_line(sess.summary) if sess.summary else "(no summary)"
        line = f"- [session:{sess.gop_id} | status={sess.status}] {summary_snippet}"
        if estimate_tokens(_l1_candidate_text(line)) <= l1_token_budget:
            l1_lines.append(line)
            l1_session_ids.append(sess.gop_id)

    if len(l1_lines) < l1_max_lines:
        procs = list_procedures(
            store,
            statuses=("tested", "supported"),
            scope=eff_scope,
            limit=max(0, l1_max_lines - len(l1_lines)),
            now_iso=eff_now,
        )
        for proc in procs:
            if len(l1_lines) >= l1_max_lines:
                break
            trigger = _collapse_line(proc.trigger_condition or proc.content, max_chars=140)
            line = (
                f"- [proc:{proc.frame_id} | {proc.name} | status={proc.verification_status}] "
                f"when: {trigger}"
            )
            if estimate_tokens(_l1_candidate_text(line)) <= l1_token_budget:
                l1_lines.append(line)
                l1_procedure_ids.append(proc.frame_id)

    l1_text = "\n".join((_L1_OPEN, *l1_lines, _L1_CLOSE)) if l1_lines else ""
    l1_tokens = estimate_tokens(l1_text)

    working_text = _format_working_block(working_state) if working_state is not None else ""
    working_tokens = estimate_tokens(working_text)

    system_prefix = "\n\n".join(part for part in (l0_text, l1_text) if part)
    prefix_sha256 = hashlib.sha256(system_prefix.encode("utf-8")).hexdigest()

    return CompiledContext(
        l0_text=l0_text,
        l0_tokens=l0_tokens,
        l0_frame_ids=tuple(l0_frame_ids),
        l1_text=l1_text,
        l1_tokens=l1_tokens,
        l1_line_count=len(l1_lines),
        l1_session_ids=tuple(l1_session_ids),
        l1_procedure_ids=tuple(l1_procedure_ids),
        working_text=working_text,
        working_tokens=working_tokens,
        system_prefix=system_prefix,
        prefix_sha256=prefix_sha256,
    )


def _retracted_refs_for_scope(store: FrameStore, scope: MemoryScope) -> set[str]:
    rows = store._backend.fetchall(
        f"SELECT source_ref FROM source_retractions WHERE {scope_sql()}",
        scope.as_tuple(),
    )
    return {str(r["source_ref"]) for r in rows}


def _safe_lineage_entry(frame: Frame) -> tuple[dict[str, Any], bool]:
    is_redacted = (
        frame.status in ("forgotten", "tombstoned", "superseded")
        or frame.content == "[forgotten]"
        or not is_recall_eligible(frame)
    )
    entry: dict[str, Any] = {
        "id": frame.id,
        "status": frame.status,
        "kind": frame.kind,
        "supersedes": frame.supersedes,
        "superseded_by": frame.superseded_by,
        "created_at": frame.created_at,
        "redacted": is_redacted,
        "content": None if is_redacted else frame.indexable_text,
    }
    return entry, is_redacted


def _load_authorized_turns(
    store: FrameStore,
    scope: MemoryScope,
    *,
    source_refs: set[str],
    source_event_ids: set[int],
    retracted_refs: set[str],
) -> list[dict[str, Any]]:
    allowed_refs = sorted(r for r in source_refs if r not in retracted_refs)
    allowed_eids = sorted(source_event_ids)
    if not allowed_refs and not allowed_eids:
        return []

    # Whole turns can contain a retired fact next to a still-current one.
    # For such envelopes, callers can follow individual verified claim spans.
    def whole_event_visible(event_column: str) -> str:
        return (
            " AND NOT EXISTS (SELECT 1 FROM memory_provenance p "
            "JOIN memory_frames m ON m.id = p.frame_id "
            f"WHERE p.source_event_id = {event_column} AND NOT ({eligible_sql('m')})) "
        )

    now_key = utc_key(now_utc_iso())

    clauses: list[str] = []
    params: list[Any] = [*scope.as_tuple()]
    if allowed_refs:
        rmarks = ",".join("?" for _ in allowed_refs)
        clauses.append(f"t.source_ref IN ({rmarks})")
        params.extend(allowed_refs)
    if allowed_eids:
        emarks = ",".join("?" for _ in allowed_eids)
        clauses.append(f"t.source_event_id IN ({emarks})")
        params.extend(allowed_eids)

    turn_rows = store._backend.fetchall(
        "SELECT t.source_event_id, t.event_id, t.source_ref, t.turn_index, "
        "t.message_id, t.role, t.content, t.observed_at "
        "FROM source_event_turns t "
        f"WHERE {scope_sql('t')} AND ({' OR '.join(clauses)}) "
        "AND NOT EXISTS ("
        "SELECT 1 FROM source_retractions r "
        "WHERE r.tenant_id = t.tenant_id AND r.principal_id = t.principal_id "
        "AND r.namespace = t.namespace AND r.source_ref = t.source_ref"
        ") "
        + whole_event_visible("t.source_event_id")
        + "ORDER BY t.source_event_id ASC, t.turn_index ASC",
        (*params, now_key),
    )
    turns: list[dict[str, Any]] = [
        {
            "source_event_id": int(r["source_event_id"]),
            "event_id": str(r["event_id"]),
            "source_ref": str(r["source_ref"]),
            "turn_index": int(r["turn_index"]),
            "message_id": str(r["message_id"]) if r["message_id"] is not None else None,
            "role": str(r["role"]),
            "content": str(r["content"]),
            "observed_at": str(r["observed_at"]) if r["observed_at"] is not None else None,
        }
        for r in turn_rows
    ]
    if turns:
        return turns

    # Fallback to non-redacted source_events payload_json when outbox turns were not populated.
    ev_clauses: list[str] = []
    ev_params: list[Any] = [*scope.as_tuple()]
    if allowed_refs:
        rmarks = ",".join("?" for _ in allowed_refs)
        ev_clauses.append(f"se.source_ref IN ({rmarks})")
        ev_params.extend(allowed_refs)
    if allowed_eids:
        emarks = ",".join("?" for _ in allowed_eids)
        ev_clauses.append(f"se.id IN ({emarks})")
        ev_params.extend(allowed_eids)

    ev_rows = store._backend.fetchall(
        "SELECT se.id, se.event_id, se.source_ref, se.payload_json, se.created_at "
        "FROM source_events se "
        f"WHERE {scope_sql('se')} AND ({' OR '.join(ev_clauses)}) "
        "AND NOT EXISTS ("
        "SELECT 1 FROM source_retractions r "
        "WHERE r.tenant_id = se.tenant_id AND r.principal_id = se.principal_id "
        "AND r.namespace = se.namespace AND r.source_ref = se.source_ref"
        ")" + whole_event_visible("se.id") + "ORDER BY se.id ASC",
        (*ev_params, now_key),
    )
    for row in ev_rows:
        raw_payload = str(row["payload_json"] or "").strip()
        if not raw_payload or raw_payload == "{}":
            continue
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            for idx, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    continue
                body = str(msg.get("content", "")).strip()
                if not body:
                    continue
                turns.append(
                    {
                        "source_event_id": int(row["id"]),
                        "event_id": str(row["event_id"]),
                        "source_ref": str(row["source_ref"]),
                        "turn_index": idx,
                        "message_id": (
                            str(msg["message_id"]) if msg.get("message_id") is not None else None
                        ),
                        "role": str(msg.get("role") or "user"),
                        "content": body,
                        "observed_at": (
                            str(msg["timestamp"])
                            if msg.get("timestamp") is not None
                            else str(row["created_at"])
                        ),
                    }
                )
        elif isinstance(payload.get("content"), str) and payload["content"].strip():
            turns.append(
                {
                    "source_event_id": int(row["id"]),
                    "event_id": str(row["event_id"]),
                    "source_ref": str(row["source_ref"]),
                    "turn_index": 0,
                    "message_id": None,
                    "role": "user",
                    "content": payload["content"].strip(),
                    "observed_at": str(row["created_at"]),
                }
            )
    return turns


def expand_memory_source(
    store: FrameStore,
    *,
    frame_id: int | None = None,
    gop_id: str | None = None,
    source_ref: str | None = None,
    scope: MemoryScope | None = None,
    token_budget: int = 2000,
    include_history: bool = False,
) -> ExpandedSourceResult:
    """L2 drill-down: reconstruct I+P+B units, safe lineage, provenance, and non-retracted turns."""
    if frame_id is None and gop_id is None and source_ref is None:
        raise ValueError("Provide at least one of frame_id, gop_id, or source_ref")
    if include_history and (frame_id is None or gop_id is not None or source_ref is not None):
        raise ValueError("Historical expansion requires a single frame_id")

    eff_scope = resolve_scope(scope, default=store.scope)
    retracted_refs = _retracted_refs_for_scope(store, eff_scope)
    redacted_count = 0

    units: list[dict[str, Any]] = []
    lineage_entries: list[dict[str, Any]] = []
    retired: dict[int, Frame] = {}
    candidate_refs: set[str] = set()
    candidate_event_ids: set[int] = set()
    unit_frame_ids: list[int] = []

    if source_ref is not None:
        if source_ref in retracted_refs:
            redacted_count += 1
        else:
            candidate_refs.add(source_ref)

    if frame_id is not None:
        target = store.get_frame(frame_id, scope=eff_scope)
        chain = version_lineage(store, target.id, scope=eff_scope)
        for item in chain:
            if include_history and item.status == "superseded":
                retired[item.id] = item
            entry, was_redacted = _safe_lineage_entry(item)
            lineage_entries.append(entry)
            if was_redacted:
                redacted_count += 1
        if is_recall_eligible(target) and target.content != "[forgotten]":
            root_id = target.base_frame_id if target.frame_type in ("P", "B") else target.id
            gop_units = store.reconstruct_gop_units(target.gop_id, scope=eff_scope)
            matched = [
                u
                for u in gop_units
                if u["i_frame"].id == root_id
                or target.id == u["i_frame"].id
                or any(p.id == target.id for p in u["p_frames"])
                or any(b.id == target.id for b in u["b_frames"])
            ]
            units.extend(matched)
        else:
            redacted_count += 1
    elif gop_id is not None:
        units.extend(store.reconstruct_gop_units(gop_id, scope=eff_scope))
    elif source_ref is not None and source_ref not in retracted_refs:
        rows = store._backend.fetchall(
            "SELECT DISTINCT m.gop_id, m.id FROM memory_frames m "
            "JOIN memory_provenance p ON p.frame_id = m.id "
            f"WHERE {scope_sql('m')} AND {scope_sql('p')} AND p.source_ref = ? "
            f"AND {eligible_sql('m')} ORDER BY m.id ASC",
            (*eff_scope.as_tuple(), *eff_scope.as_tuple(), source_ref, now_utc_iso()),
        )
        matched_ids = {int(r["id"]) for r in rows}
        seen_gops: list[str] = []
        for r in rows:
            g = str(r["gop_id"])
            if g not in seen_gops:
                seen_gops.append(g)
        for g in seen_gops:
            for u in store.reconstruct_gop_units(g, scope=eff_scope):
                ids_in_unit = {
                    u["i_frame"].id,
                    *(p.id for p in u["p_frames"]),
                    *(b.id for b in u["b_frames"]),
                }
                if ids_in_unit & matched_ids:
                    units.append(u)

    for unit in units:
        unit_frame_ids.append(unit["i_frame"].id)
        unit_frame_ids.extend(p.id for p in unit["p_frames"])
        unit_frame_ids.extend(b.id for b in unit["b_frames"])

    provenance: list[ProvenanceRecord] = []
    if unit_frame_ids:
        for prov in get_frames_provenance(store._backend, unit_frame_ids, scope=eff_scope):
            if prov.source_ref in retracted_refs:
                redacted_count += 1
                continue
            provenance.append(prov)
            candidate_refs.add(prov.source_ref)
            if prov.source_event_id is not None:
                candidate_event_ids.add(prov.source_event_id)

    raw_turns = _load_authorized_turns(
        store,
        eff_scope,
        source_refs=candidate_refs,
        source_event_ids=candidate_event_ids,
        retracted_refs=retracted_refs,
    )

    # Render deterministically within token_budget.
    rendered_lines: list[str] = ["<expanded_memory_source>"]

    def _fits(extra_line: str) -> bool:
        candidate = "\n".join((*rendered_lines, extra_line, "</expanded_memory_source>"))
        return estimate_tokens(candidate) <= token_budget

    for unit in units:
        i_frame: Frame = unit["i_frame"]
        line = f"[I:{i_frame.id} | {i_frame.kind}] {i_frame.indexable_text}"
        if _fits(line):
            rendered_lines.append(line)
        for p_frame in unit["p_frames"]:
            pline = f"  [P:{p_frame.id}] {p_frame.indexable_text}"
            if _fits(pline):
                rendered_lines.append(pline)
        for b_frame in unit["b_frames"]:
            bline = f"  [B:{b_frame.id}] {b_frame.indexable_text}"
            if _fits(bline):
                rendered_lines.append(bline)

    if lineage_entries:
        for entry in lineage_entries:
            label = "[redacted]" if entry["redacted"] else str(entry["content"])
            lline = f"[lineage:{entry['id']} | status={entry['status']}] {label}"
            if _fits(lline):
                rendered_lines.append(lline)

    if retired:
        from gluomem.search.sources import format_source_evidence, load_recall_sources

        sources = load_recall_sources(
            store._backend,
            list(retired),
            scope=eff_scope,
            now_key=utc_key(now_utc_iso()),
            historical=True,
        )
        for entry in lineage_entries:
            for source in sources.get(entry["id"], ()):
                evidence = format_source_evidence(
                    source, event_time=retired[entry["id"]].event_time
                )
                line = f"[superseded frame {entry['id']}] {evidence}"
                if _fits(line):
                    rendered_lines.append(line)
                    entry.setdefault("sources", []).append(asdict(source))

    fitted_turns: list[dict[str, Any]] = []
    for turn in raw_turns:
        tline = (
            f"[turn:{turn['source_ref']}#{turn['turn_index']} | {turn['role']}] {turn['content']}"
        )
        if _fits(tline):
            rendered_lines.append(tline)
            fitted_turns.append(turn)
        else:
            break

    rendered_lines.append("</expanded_memory_source>")
    rendered_text = "\n".join(rendered_lines)

    return ExpandedSourceResult(
        scope=eff_scope,
        frame_id=frame_id,
        gop_id=gop_id,
        source_ref=source_ref,
        units=tuple(units),
        version_lineage=tuple(lineage_entries),
        provenance=tuple(provenance),
        source_turns=tuple(fitted_turns),
        redacted_count=redacted_count,
        rendered_text=rendered_text,
        estimated_tokens=estimate_tokens(rendered_text),
    )


__all__ = [
    "CompiledContext",
    "ExpandedSourceResult",
    "compile_session_context",
    "estimate_tokens",
    "expand_memory_source",
]
