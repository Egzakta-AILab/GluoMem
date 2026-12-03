"""Lifecycle hook adapter for Cursor, Claude Code, Hermes, OpenClaw, and custom harnesses."""

from __future__ import annotations

import hashlib
import json
import re
from typing import TYPE_CHECKING, Any, Literal, assert_never

from gluomem.client.models import RecallSourceModel
from gluomem.search.sources import format_source_evidence
from gluomem.storage.scope import DEFAULT_SCOPE, MemoryScope

if TYPE_CHECKING:
    from gluomem.client.sdk import EmbeddedMemoryClient, GluoMemClient

HookMode = Literal["recall", "capture", "session_start", "pre_compact", "post_compact"]


def _parse_hook_mode(mode: str) -> HookMode:
    if mode == "recall":
        return "recall"
    if mode == "capture":
        return "capture"
    if mode == "session_start":
        return "session_start"
    if mode == "pre_compact":
        return "pre_compact"
    if mode == "post_compact":
        return "post_compact"
    raise ValueError(f"Unknown hook mode: {mode!r}")


_THINKING_RE = re.compile(r"<thinking>.*?</thinking>", re.DOTALL | re.IGNORECASE)


def strip_thinking_blocks(text: str) -> str:
    """Strip ``<thinking>...</thinking>`` blocks before memory ingestion."""
    return _THINKING_RE.sub("", text).strip()


def resolve_hook_scope(
    payload: dict[str, Any],
    *,
    default_scope: MemoryScope = DEFAULT_SCOPE,
) -> MemoryScope:
    """Return the host-selected identity; hook payloads are not identity authorities."""
    return default_scope


def format_memory_context(hits: list[dict[str, Any]], *, max_chars: int = 8000) -> str:
    """Format recalled memory frames into a compact ``<memory_context>`` block."""
    if not hits or max_chars <= 0:
        return ""
    header = "<memory_context>"
    footer = "</memory_context>"
    overhead = len(header) + len(footer) + 2
    if max_chars < overhead:
        return ""
    lines = [header]
    used = overhead
    for hit in hits:
        frame = hit.get("frame", hit)
        fid = frame.get("id", "?")
        kind = frame.get("kind", "fact")
        content = str(frame.get("content", "")).strip()
        if not content:
            continue
        meta_parts = [str(fid), str(kind)]
        source = frame.get("source")
        event_time = frame.get("event_time")
        if source:
            meta_parts.append(str(source))
        if event_time:
            meta_parts.append(f"event date {event_time}")
        elif frame.get("created_at") and not any(
            item.get("observed_at") for item in hit.get("sources", [])
        ):
            meta_parts.append(f"frame recorded {frame['created_at']}")
        line = f"- [{' | '.join(meta_parts)}] {content}"
        added = len(line) + (1 if len(lines) > 1 else 0)
        if used + added > max_chars:
            break
        lines.append(line)
        used += added
        for source in hit.get("sources", []):
            evidence = format_source_evidence(
                RecallSourceModel.model_validate(source), event_time=event_time
            )
            added = len(evidence) + 3
            if used + added <= max_chars:
                lines.append(f"  {evidence}")
                used += added
    if len(lines) == 1:
        return ""
    lines.append(footer)
    return "\n".join(lines)


def handle_recall_hook(
    client: EmbeddedMemoryClient | GluoMemClient,
    payload: dict[str, Any],
    *,
    default_scope: MemoryScope = DEFAULT_SCOPE,
    k: int = 5,
    profile: str = "balanced",
) -> dict[str, Any]:
    """Process a ``beforeSubmitPrompt`` / ``UserPromptSubmit`` recall hook payload."""
    query = str(
        payload.get("prompt")
        or payload.get("query")
        or payload.get("user_message")
        or payload.get("message")
        or ""
    ).strip()
    if not query:
        return {
            "continue": True,
            "abstained": True,
            "additionalContext": "",
            "hits": [],
        }

    scope = resolve_hook_scope(payload, default_scope=default_scope)
    eff_k = int(payload.get("k", k))
    eff_profile = str(payload.get("profile", profile))
    resp = client.recall(
        query,
        k=eff_k,
        profile=eff_profile,
        scope=scope,
        include_sources=payload.get("include_sources") is True,
    )
    dumped = resp.model_dump(mode="json")
    hits = [] if resp.abstained else list(dumped.get("hits", []))
    context_block = format_memory_context(hits)
    return {
        "continue": True,
        "abstained": resp.abstained,
        "additionalContext": context_block,
        "hits": hits,
    }


def handle_capture_hook(
    client: EmbeddedMemoryClient | GluoMemClient,
    payload: dict[str, Any],
    *,
    default_scope: MemoryScope = DEFAULT_SCOPE,
    async_mode: bool = False,
) -> dict[str, Any]:
    """Process a ``stop`` / ``TurnEnd`` capture hook payload."""
    scope = resolve_hook_scope(payload, default_scope=default_scope)
    session_id = str(
        payload.get("session_id")
        or payload.get("conversation_id")
        or payload.get("source_ref")
        or "hook:session"
    )
    source_ref = session_id if ":" in session_id else f"session:{session_id}"

    messages: list[dict[str, Any]] = []
    raw_messages = payload.get("messages")
    if isinstance(raw_messages, list):
        for idx, msg in enumerate(raw_messages):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user"))
            cleaned = strip_thinking_blocks(str(msg.get("content", "")))
            if not cleaned:
                continue
            messages.append(
                {
                    "message_id": str(msg.get("message_id") or f"m{idx + 1}"),
                    "role": role,
                    "content": cleaned,
                    "timestamp": msg.get("timestamp"),
                }
            )
    else:
        user_msg = strip_thinking_blocks(
            str(payload.get("prompt") or payload.get("user_message") or "")
        )
        if user_msg:
            messages.append({"message_id": "m1", "role": "user", "content": user_msg})
        assistant_msg = strip_thinking_blocks(
            str(payload.get("response") or payload.get("assistant_message") or "")
        )
        if assistant_msg:
            messages.append({"message_id": "m2", "role": "assistant", "content": assistant_msg})

    raw_content = strip_thinking_blocks(str(payload.get("content") or ""))
    if not messages and not raw_content:
        return {"continue": True, "ingested": False, "reason": "empty_turn"}

    canonical_seed = json.dumps(
        {"source_ref": source_ref, "messages": messages, "content": raw_content},
        sort_keys=True,
        ensure_ascii=False,
    )
    event_id = str(
        payload.get("event_id")
        or payload.get("turn_id")
        or ("hook-" + hashlib.sha256(canonical_seed.encode("utf-8")).hexdigest()[:20])
    )
    revision = int(payload.get("revision", 1))
    # Capture is observational; only a separate authenticated host confirmation may
    # submit explicit_memory through the privileged SDK ingestion API.
    source_type = "chat_turn"

    kwargs: dict[str, Any] = {
        "event_id": event_id,
        "revision": revision,
        "source_type": source_type,
        "source_ref": source_ref,
        "messages": messages,
        "content": raw_content or None,
        "scope": scope,
    }
    if async_mode or bool(payload.get("async_mode", False)):
        job = client.enqueue_event(**kwargs)
        return {
            "continue": True,
            "ingested": True,
            "async": True,
            "job": job.model_dump(mode="json"),
        }
    res = client.ingest_event(**kwargs)
    return {
        "continue": True,
        "ingested": True,
        "async": False,
        "event_id": res.event_id,
        "deduped_event": res.deduped_event,
        "frame_ids": [f.id for f in res.frames],
    }


def handle_session_start_hook(
    client: EmbeddedMemoryClient | GluoMemClient,
    payload: dict[str, Any],
    *,
    default_scope: MemoryScope = DEFAULT_SCOPE,
) -> dict[str, Any]:
    """Process a session-start hook by compiling the KV-cache-frozen L0+L1 prefix."""
    scope = resolve_hook_scope(payload, default_scope=default_scope)
    raw_session = (
        payload.get("session_key") or payload.get("session_id") or payload.get("conversation_id")
    )
    session_key = (
        str(raw_session).strip() if raw_session is not None and str(raw_session).strip() else None
    )
    raw_project = payload.get("project_id")
    project_id = (
        str(raw_project).strip() if raw_project is not None and str(raw_project).strip() else None
    )
    compiled = client.compile_context(
        session_key=session_key,
        project_id=project_id,
        l0_token_budget=int(payload.get("l0_token_budget", 1200)),
        l1_token_budget=int(payload.get("l1_token_budget", 1500)),
        l1_max_lines=int(payload.get("l1_max_lines", 200)),
        scope=scope,
    )
    return {
        "continue": True,
        "additionalContext": compiled.system_prefix,
        "system_prefix": compiled.system_prefix,
        "prefix_sha256": compiled.prefix_sha256,
        "working_text": compiled.working_text,
        "l0_tokens": compiled.l0_tokens,
        "l1_tokens": compiled.l1_tokens,
        "working_tokens": compiled.working_tokens,
        "l0_frame_ids": list(compiled.l0_frame_ids),
        "l1_session_ids": list(compiled.l1_session_ids),
        "l1_procedure_ids": list(compiled.l1_procedure_ids),
    }


def handle_pre_compact_hook(
    client: EmbeddedMemoryClient | GluoMemClient,
    payload: dict[str, Any],
    *,
    default_scope: MemoryScope = DEFAULT_SCOPE,
) -> dict[str, Any]:
    """Safely flush transcript_tail to append-only outbox before context compaction."""
    scope = resolve_hook_scope(payload, default_scope=default_scope)
    session_key = (
        str(
            payload.get("session_key")
            or payload.get("session_id")
            or payload.get("conversation_id")
            or "default"
        ).strip()
        or "default"
    )
    raw_tail = (
        payload.get("transcript_tail")
        if payload.get("transcript_tail") is not None
        else (payload.get("transcript") or payload.get("content"))
    )
    cleaned_tail = strip_thinking_blocks(str(raw_tail)) if raw_tail is not None else None
    state = client.pre_compact(
        session_key,
        transcript_tail=cleaned_tail or None,
        scope=scope,
    )
    return {
        "continue": True,
        "session_key": state.session_key,
        "compaction_count": state.compaction_count,
        "working_state": state.model_dump(mode="json"),
    }


def handle_post_compact_hook(
    client: EmbeddedMemoryClient | GluoMemClient,
    payload: dict[str, Any],
    *,
    default_scope: MemoryScope = DEFAULT_SCOPE,
) -> dict[str, Any]:
    """Deterministically re-inject constraints, active plan/todos, and L0 preferences."""
    scope = resolve_hook_scope(payload, default_scope=default_scope)
    session_key = (
        str(
            payload.get("session_key")
            or payload.get("session_id")
            or payload.get("conversation_id")
            or "default"
        ).strip()
        or "default"
    )
    token_budget = int(payload.get("token_budget", 2400))
    res = client.post_compact(session_key, token_budget=token_budget, scope=scope)
    return {
        "continue": True,
        "session_key": res.session_key,
        "additionalContext": res.reinjection_text,
        "estimated_tokens": res.estimated_tokens,
    }


def run_hook_cli(
    mode: str,
    raw_stdin: str,
    *,
    client: EmbeddedMemoryClient | GluoMemClient,
    default_scope: MemoryScope = DEFAULT_SCOPE,
    k: int = 5,
    profile: str = "balanced",
    async_mode: bool = False,
) -> str:
    """Parse ``raw_stdin`` JSON, execute the requested lifecycle hook, and return JSON string."""
    payload: dict[str, Any] = json.loads(raw_stdin) if raw_stdin.strip() else {}
    eff_mode = _parse_hook_mode(mode)
    match eff_mode:
        case "recall":
            out = handle_recall_hook(
                client,
                payload,
                default_scope=default_scope,
                k=k,
                profile=profile,
            )
        case "capture":
            out = handle_capture_hook(
                client,
                payload,
                default_scope=default_scope,
                async_mode=async_mode,
            )
        case "session_start":
            out = handle_session_start_hook(
                client,
                payload,
                default_scope=default_scope,
            )
        case "pre_compact":
            out = handle_pre_compact_hook(
                client,
                payload,
                default_scope=default_scope,
            )
        case "post_compact":
            out = handle_post_compact_hook(
                client,
                payload,
                default_scope=default_scope,
            )
        case _ as unreachable:
            assert_never(unreachable)
    return json.dumps(out, ensure_ascii=False)
