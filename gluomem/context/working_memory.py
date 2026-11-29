"""Working / task memory with compaction-survival constraint preservation and handoff archival."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, assert_never

from gluomem.frames.sessions import update_session_summary
from gluomem.frames.store import _COLUMNS, Frame, FrameStore
from gluomem.storage.scope import MemoryScope, eligible_sql, resolve_scope, scope_sql
from gluomem.timeutil import now_utc_iso
from gluomem.write.events import SourceEvent
from gluomem.write.outbox import stage_event_outbox

WorkingStatus = Literal["active", "archived"]

_WM_COLS = (
    "session_key, project_id, status, goal, plan_markdown, constraints_json, "
    "todos_json, blockers_json, handoff_notes, compaction_count, updated_at"
)


def estimate_tokens(text: str) -> int:
    """Conservative UTF-8 token estimator (~4 bytes/token, minimum 1 for non-empty text)."""
    if not text:
        return 0
    return max(1, (len(text.encode("utf-8")) + 3) // 4)


@dataclass(frozen=True, slots=True)
class WorkingMemoryState:
    """Scoped working/task state for one active or archived session."""

    session_key: str
    project_id: str | None
    status: WorkingStatus
    goal: str
    plan_markdown: str
    constraints: tuple[str, ...]
    todos: tuple[dict[str, str], ...]
    blockers: tuple[str, ...]
    handoff_notes: str
    compaction_count: int
    updated_at: str


@dataclass(frozen=True, slots=True)
class ArchiveWorkingStateResult:
    """Result of archiving working state into session summary + optional episodic summary frame."""

    state: WorkingMemoryState
    summary_frame: Frame | None
    gop_id: str
    summary_text: str


def _normalize_str_list(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = str(item).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


def _normalize_todos(items: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], ...]:
    out: list[dict[str, str]] = []
    for idx, item in enumerate(items, start=1):
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        todo_id = str(item.get("id") or f"todo-{idx}").strip() or f"todo-{idx}"
        status = str(item.get("status") or "pending").strip() or "pending"
        out.append({"id": todo_id, "content": content, "status": status})
    return tuple(out)


def _parse_status(raw: str) -> WorkingStatus:
    val = str(raw)
    if val == "active":
        return "active"
    if val == "archived":
        return "archived"
    raise ValueError(f"Unsupported working memory status: {raw!r}")


def _row_to_state(row: Mapping[str, Any]) -> WorkingMemoryState:
    raw_constraints = json.loads(str(row["constraints_json"] or "[]"))
    raw_todos = json.loads(str(row["todos_json"] or "[]"))
    raw_blockers = json.loads(str(row["blockers_json"] or "[]"))
    return WorkingMemoryState(
        session_key=str(row["session_key"]),
        project_id=str(row["project_id"]) if row["project_id"] is not None else None,
        status=_parse_status(str(row["status"])),
        goal=str(row["goal"] or ""),
        plan_markdown=str(row["plan_markdown"] or ""),
        constraints=_normalize_str_list(
            raw_constraints if isinstance(raw_constraints, list) else []
        ),
        todos=_normalize_todos(raw_todos if isinstance(raw_todos, list) else []),
        blockers=_normalize_str_list(raw_blockers if isinstance(raw_blockers, list) else []),
        handoff_notes=str(row["handoff_notes"] or ""),
        compaction_count=int(row["compaction_count"] or 0),
        updated_at=str(row["updated_at"]),
    )


def get_working_state(
    store: FrameStore,
    session_key: str = "default",
    *,
    scope: MemoryScope | None = None,
) -> WorkingMemoryState | None:
    """Return the persisted working state for ``(scope, session_key)``, or ``None``."""
    eff_scope = resolve_scope(scope, default=store.scope)
    row = store._backend.fetchone(
        f"SELECT {_WM_COLS} FROM working_memory_states WHERE {scope_sql()} AND session_key = ?",
        (*eff_scope.as_tuple(), session_key),
    )
    return _row_to_state(row) if row is not None else None


def upsert_working_state(
    store: FrameStore,
    session_key: str = "default",
    *,
    scope: MemoryScope | None = None,
    project_id: str | None = None,
    status: WorkingStatus | None = None,
    goal: str | None = None,
    plan_markdown: str | None = None,
    constraints: Sequence[str] | None = None,
    add_constraints: Sequence[str] = (),
    todos: Sequence[Mapping[str, Any]] | None = None,
    blockers: Sequence[str] | None = None,
    handoff_notes: str | None = None,
) -> WorkingMemoryState:
    """Create or update scoped working state, supporting full replace or incremental constraints."""
    if not session_key or not session_key.strip():
        raise ValueError("session_key must be non-empty")
    eff_scope = resolve_scope(scope, default=store.scope)
    now_s = now_utc_iso()

    with store._backend.transaction():
        existing = get_working_state(store, session_key, scope=eff_scope)
        next_project = (
            project_id
            if project_id is not None
            else (existing.project_id if existing is not None else None)
        )
        next_status: WorkingStatus
        if status is not None:
            match status:
                case "active" | "archived":
                    next_status = status
                case _ as unreachable:
                    assert_never(unreachable)
        else:
            next_status = existing.status if existing is not None else "active"

        next_goal = (
            goal.strip() if goal is not None else (existing.goal if existing is not None else "")
        )
        next_plan = (
            plan_markdown
            if plan_markdown is not None
            else (existing.plan_markdown if existing is not None else "")
        )
        base_constraints: Sequence[str] = (
            constraints
            if constraints is not None
            else (existing.constraints if existing is not None else ())
        )
        next_constraints = _normalize_str_list((*base_constraints, *add_constraints))
        next_todos = (
            _normalize_todos(todos)
            if todos is not None
            else (existing.todos if existing is not None else ())
        )
        next_blockers = (
            _normalize_str_list(blockers)
            if blockers is not None
            else (existing.blockers if existing is not None else ())
        )
        next_handoff = (
            handoff_notes
            if handoff_notes is not None
            else (existing.handoff_notes if existing is not None else "")
        )
        next_compactions = existing.compaction_count if existing is not None else 0

        store._backend.execute(
            "INSERT INTO working_memory_states "
            "(tenant_id, principal_id, namespace, session_key, project_id, status, goal, "
            "plan_markdown, constraints_json, todos_json, blockers_json, handoff_notes, "
            "compaction_count, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (tenant_id, principal_id, namespace, session_key) DO UPDATE SET "
            "project_id = EXCLUDED.project_id, "
            "status = EXCLUDED.status, "
            "goal = EXCLUDED.goal, "
            "plan_markdown = EXCLUDED.plan_markdown, "
            "constraints_json = EXCLUDED.constraints_json, "
            "todos_json = EXCLUDED.todos_json, "
            "blockers_json = EXCLUDED.blockers_json, "
            "handoff_notes = EXCLUDED.handoff_notes, "
            "updated_at = EXCLUDED.updated_at",
            (
                *eff_scope.as_tuple(),
                session_key,
                next_project,
                next_status,
                next_goal,
                next_plan,
                json.dumps(list(next_constraints), ensure_ascii=False),
                json.dumps(list(next_todos), ensure_ascii=False),
                json.dumps(list(next_blockers), ensure_ascii=False),
                next_handoff,
                next_compactions,
                now_s,
                now_s,
            ),
        )
        updated = get_working_state(store, session_key, scope=eff_scope)
        assert updated is not None
        return updated


def _build_handoff_summary(state: WorkingMemoryState) -> str:
    parts: list[str] = []
    if state.goal:
        parts.append(f"Goal: {state.goal}")
    if state.constraints:
        parts.append("Constraints: " + "; ".join(state.constraints))
    completed = [t["content"] for t in state.todos if t.get("status") == "completed"]
    remaining = [t["content"] for t in state.todos if t.get("status") != "completed"]
    if completed:
        parts.append("Completed: " + "; ".join(completed))
    if remaining:
        parts.append("Open todos: " + "; ".join(remaining))
    if state.blockers:
        parts.append("Blockers: " + "; ".join(state.blockers))
    if state.handoff_notes.strip():
        parts.append(f"Handoff: {state.handoff_notes.strip()}")
    return " | ".join(parts) if parts else f"Archived session {state.session_key}"


def archive_working_state(
    store: FrameStore,
    session_key: str = "default",
    *,
    scope: MemoryScope | None = None,
    create_episodic_summary: bool = True,
    handoff_notes: str | None = None,
) -> ArchiveWorkingStateResult:
    """Archive working state, record ``sessions.summary``, and emit a summary I-frame."""
    eff_scope = resolve_scope(scope, default=store.scope)
    existing = get_working_state(store, session_key, scope=eff_scope)
    if existing is None:
        raise KeyError(f"Working memory state {session_key!r} not found")

    archived = upsert_working_state(
        store,
        session_key,
        scope=eff_scope,
        status="archived",
        handoff_notes=handoff_notes if handoff_notes is not None else existing.handoff_notes,
    )
    gop_id = f"session:{session_key}"
    summary_text = _build_handoff_summary(archived)

    summary_frame: Frame | None = None
    if create_episodic_summary and summary_text:
        summary_frame = store.create_i_frame(
            gop_id,
            summary_text,
            importance="normal",
            source="system",
            trust="normal",
            scope=eff_scope,
            kind="summary",
            deduplicate=True,
        )
    update_session_summary(
        store.db,
        gop_id,
        summary_text,
        project_id=archived.project_id,
        scope=eff_scope,
        commit=True,
    )
    return ArchiveWorkingStateResult(
        state=archived,
        summary_frame=summary_frame,
        gop_id=gop_id,
        summary_text=summary_text,
    )


def record_pre_compact(
    store: FrameStore,
    session_key: str = "default",
    *,
    transcript_tail: str | None = None,
    scope: MemoryScope | None = None,
) -> WorkingMemoryState:
    """Increment ``compaction_count`` and stage ``transcript_tail`` into the append-only outbox.

    Never modifies or overwrites canonical L0 ``memory_frames``.
    """
    if not session_key or not session_key.strip():
        raise ValueError("session_key must be non-empty")
    eff_scope = resolve_scope(scope, default=store.scope)
    now_s = now_utc_iso()

    with store._backend.transaction():
        existing = get_working_state(store, session_key, scope=eff_scope)
        if existing is None:
            store._backend.execute(
                "INSERT INTO working_memory_states "
                "(tenant_id, principal_id, namespace, session_key, status, compaction_count, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, 'active', 1, ?, ?)",
                (*eff_scope.as_tuple(), session_key, now_s, now_s),
            )
            new_count = 1
        else:
            new_count = existing.compaction_count + 1
            store._backend.execute(
                "UPDATE working_memory_states "
                "SET compaction_count = ?, updated_at = ? "
                f"WHERE {scope_sql()} AND session_key = ?",
                (new_count, now_s, *eff_scope.as_tuple(), session_key),
            )
        if transcript_tail is not None and transcript_tail.strip():
            event = SourceEvent(
                event_id=f"precompact:{session_key}:c{new_count}",
                revision=1,
                source_type="chat_turn",
                source_ref=f"working:{session_key}",
                content=transcript_tail.strip(),
                scope=eff_scope,
            )
            stage_event_outbox(store._backend, event, scope=eff_scope, now_iso=now_s)
        updated = get_working_state(store, session_key, scope=eff_scope)
        assert updated is not None
        return updated


def _truncate_lines_to_budget(text: str, budget_tokens: int) -> str:
    if budget_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= budget_tokens:
        return text
    kept: list[str] = []
    for line in text.splitlines():
        candidate = "\n".join((*kept, line))
        if estimate_tokens(candidate) > budget_tokens:
            break
        kept.append(line)
    if kept:
        return "\n".join(kept)
    max_bytes = max(1, budget_tokens * 4 - 3)
    trimmed = text.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore").rstrip()
    return f"{trimmed}..." if trimmed else ""


def build_post_compact_reinjection(
    store: FrameStore,
    session_key: str = "default",
    *,
    scope: MemoryScope | None = None,
    token_budget: int = 2400,
) -> str:
    """Render deterministic ``<post_compact_working_state>`` prioritizing 100% of constraints."""
    eff_scope = resolve_scope(scope, default=store.scope)
    state = get_working_state(store, session_key, scope=eff_scope)
    compaction_count = state.compaction_count if state is not None else 0
    open_tag = (
        f'<post_compact_working_state session="{session_key}" '
        f'compaction_count="{compaction_count}">'
    )
    close_tag = "</post_compact_working_state>"

    sections: list[str] = []
    # 1. Constraints ALWAYS come first verbatim — 0% compaction drop rate.
    if state is not None and state.constraints:
        constraint_lines = "\n".join(f"- {c}" for c in state.constraints)
        sections.append(f"<constraints>\n{constraint_lines}\n</constraints>")

    def _current_tokens(extra: str = "") -> int:
        parts = [open_tag, *sections]
        if extra:
            parts.append(extra)
        parts.append(close_tag)
        return estimate_tokens("\n".join(parts))

    # 2. Goal
    if state is not None and state.goal:
        block = f"<goal>\n{state.goal}\n</goal>"
        if _current_tokens(block) <= token_budget:
            sections.append(block)

    # 3. Active todos (in_progress / pending)
    if state is not None and state.todos:
        active_todos = [t for t in state.todos if t.get("status") not in ("completed", "cancelled")]
        if active_todos:
            todo_lines: list[str] = []
            for todo in active_todos:
                line = f"- [{todo['status']}] ({todo['id']}) {todo['content']}"
                block = "<active_todos>\n" + "\n".join((*todo_lines, line)) + "\n</active_todos>"
                if _current_tokens(block) <= token_budget:
                    todo_lines.append(line)
                else:
                    break
            if todo_lines:
                sections.append("<active_todos>\n" + "\n".join(todo_lines) + "\n</active_todos>")

    # 4. Blockers
    if state is not None and state.blockers:
        blocker_lines: list[str] = []
        for blocker in state.blockers:
            line = f"- {blocker}"
            block = "<blockers>\n" + "\n".join((*blocker_lines, line)) + "\n</blockers>"
            if _current_tokens(block) <= token_budget:
                blocker_lines.append(line)
            else:
                break
        if blocker_lines:
            sections.append("<blockers>\n" + "\n".join(blocker_lines) + "\n</blockers>")

    # 5. Handoff notes
    if state is not None and state.handoff_notes.strip():
        block = f"<handoff_notes>\n{state.handoff_notes.strip()}\n</handoff_notes>"
        if _current_tokens(block) <= token_budget:
            sections.append(block)

    # 6. Plan markdown (bounded cleanly to remaining budget)
    if state is not None and state.plan_markdown.strip():
        overhead = _current_tokens("<plan>\n\n</plan>")
        remaining = token_budget - overhead
        if remaining > 0:
            fitted = _truncate_lines_to_budget(state.plan_markdown.strip(), remaining)
            if fitted:
                sections.append(f"<plan>\n{fitted}\n</plan>")

    # 7. L0 preferences / pinned facts
    eff_now = now_utc_iso()
    l0_rows = store._backend.fetchall(
        f"SELECT {_COLUMNS} FROM memory_frames "
        f"WHERE {scope_sql()} AND {eligible_sql()} "
        "AND (pinned = 1 OR kind IN ('preference', 'profile')) "
        "ORDER BY pinned DESC, verified_by_user DESC, id ASC",
        (*eff_scope.as_tuple(), eff_now),
    )
    l0_lines: list[str] = []
    for row in l0_rows:
        frame = store._row_to_frame(row)
        clean = " ".join(frame.indexable_text.split())
        if not clean:
            continue
        line = f"- [mem:{frame.id} | {frame.kind}] {clean}"
        block = "<l0_preferences>\n" + "\n".join((*l0_lines, line)) + "\n</l0_preferences>"
        if _current_tokens(block) <= token_budget:
            l0_lines.append(line)
        else:
            break
    if l0_lines:
        sections.append("<l0_preferences>\n" + "\n".join(l0_lines) + "\n</l0_preferences>")

    return "\n".join([open_tag, *sections, close_tag])


__all__ = [
    "ArchiveWorkingStateResult",
    "WorkingMemoryState",
    "WorkingStatus",
    "archive_working_state",
    "build_post_compact_reinjection",
    "estimate_tokens",
    "get_working_state",
    "record_pre_compact",
    "upsert_working_state",
]
