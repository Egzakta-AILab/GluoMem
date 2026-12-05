"""Provider-neutral MemoryToolPack for OpenAI, Anthropic, DSPy, LangGraph, and MCP."""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import TYPE_CHECKING, Any, Literal, Protocol, assert_never, runtime_checkable

from gluomem.storage.scope import MEMORY_KINDS, MemoryKind, MemoryScope

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from gluomem.client.models import (
        CorrectResponse,
        ForgetResponse,
        IngestEventResponse,
        MemoryFrameModel,
        RecallResponse,
        TranscriptRecallResponse,
    )

WorkingStateAction = Literal["get", "upsert", "archive", "pre_compact", "post_compact"]
_WORKING_STATE_ACTIONS: tuple[WorkingStateAction, ...] = (
    "get",
    "upsert",
    "archive",
    "pre_compact",
    "post_compact",
)


def _parse_working_state_action(raw: str) -> WorkingStateAction:
    if raw == "get":
        return "get"
    if raw == "upsert":
        return "upsert"
    if raw == "archive":
        return "archive"
    if raw == "pre_compact":
        return "pre_compact"
    if raw == "post_compact":
        return "post_compact"
    raise ValueError(f"Unsupported working state action: {raw!r}")


@runtime_checkable
class MemoryClientProtocol(Protocol):
    """Common client contract satisfied by ``EmbeddedMemoryClient`` and ``GluoMemClient``."""

    def recall_dual_loop(
        self,
        query: str,
        *,
        max_bytes: int = 4096,
        source_limit: int | None = None,
        include_candidates: bool = False,
        exclude_event_ids: Sequence[str] | None = None,
        only_event_ids: Sequence[str] | None = None,
        scope: Any = None,
    ) -> TranscriptRecallResponse: ...

    def recall(
        self,
        query: str,
        *,
        k: int = 10,
        profile: str = "balanced",
        since: str | None = None,
        until: str | None = None,
        now_iso: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        token_budget: int | None = None,
        include_sources: bool = False,
        scope: Any = None,
    ) -> RecallResponse: ...

    def ingest_event(self, *, scope: Any = None, **kwargs: Any) -> IngestEventResponse: ...

    def correct_memory(
        self, frame_id: int, new_content: str, *, scope: Any = None
    ) -> CorrectResponse: ...

    def forget_memory(
        self, frame_id: int, *, scope: Any = None, version_only: bool = False
    ) -> ForgetResponse: ...

    def get_lineage(self, frame_id: int, *, scope: Any = None) -> list[MemoryFrameModel]: ...

    def export_memories(self, *, scope: Any = None) -> dict[str, Any]: ...


TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "memory_recall",
        "description": (
            "Search scoped long-term memory for facts, preferences, decisions, procedures, "
            "or episodes relevant to a query."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query."},
                "k": {
                    "type": "integer",
                    "description": "Maximum number of memory hits to return (1-50).",
                    "default": 10,
                },
                "profile": {
                    "type": "string",
                    "description": "Scoring profile (balanced, recent, important, connected).",
                    "default": "balanced",
                },
                "since": {
                    "type": "string",
                    "description": "Optional ISO-8601 lower bound on event_time.",
                },
                "until": {
                    "type": "string",
                    "description": "Optional ISO-8601 upper bound on event_time.",
                },
                "kinds": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(MEMORY_KINDS)},
                    "description": "Optional list of memory kinds to restrict results to.",
                },
                "token_budget": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "Optional maximum token budget for packing complete memory hits."
                    ),
                },
                "include_sources": {
                    "type": "boolean",
                    "description": "Include verified supporting passages with source references.",
                    "default": False,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_remember",
        "description": (
            "Propose a memory for review in the active scope; not user-verified or recallable yet."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Self-contained memory statement to remember.",
                },
                "kind": {
                    "type": "string",
                    "enum": list(MEMORY_KINDS),
                    "description": "Memory category (defaults to fact for explicit memories).",
                },
                "source_ref": {
                    "type": "string",
                    "description": "Source reference URI or session identifier.",
                    "default": "agent:tool",
                },
                "event_id": {
                    "type": "string",
                    "description": "Optional idempotency key for this write.",
                },
            },
            "required": ["content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_correct",
        "description": (
            "Propose a correction for review; the original remains intact until user confirmation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame_id": {
                    "type": "integer",
                    "description": "ID of the active or candidate memory frame to correct.",
                },
                "new_content": {
                    "type": "string",
                    "description": "Replacement statement.",
                },
            },
            "required": ["frame_id", "new_content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_forget",
        "description": (
            "Hard-erase a memory frame, its version lineage, orphaned KG edges, "
            "and record a tombstone."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame_id": {
                    "type": "integer",
                    "description": "ID of the memory frame to forget.",
                },
                "version_only": {
                    "type": "boolean",
                    "description": "Erase just this superseded version and its dependencies.",
                },
            },
            "required": ["frame_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_inspect_provenance",
        "description": (
            "Inspect the full version lineage and source provenance receipts for a memory frame."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame_id": {
                    "type": "integer",
                    "description": "ID of the memory frame to inspect.",
                },
            },
            "required": ["frame_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_export",
        "description": (
            "Export all active memories, provenance, lineage, and candidate review "
            "queue for a scope."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
)


EXTENDED_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "memory_recall_transcript",
        "description": "Retrieve a bounded transcript packet and source citations for a question.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 4096},
                "max_bytes": {"type": "integer", "minimum": 64, "maximum": 16384},
                "source_limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 32,
                    "description": (
                        "Focus on up to this many current source events. "
                        "Use one for a single-document question."
                    ),
                },
                "detail": {
                    "type": "string",
                    "enum": ["full", "compact"],
                    "default": "full",
                    "description": "Compact returns text, event revisions and quote handles.",
                },
                "include_candidates": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Include factual metadata for ranked eligible sources (both packed "
                        "and deferred) so the agent can decide whether to fetch another witness."
                    ),
                },
                "exclude_event_ids": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "maxItems": 64,
                    "description": "Skip already-read source events on a follow-up recall.",
                },
                "only_event_ids": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1},
                    "maxItems": 64,
                    "description": "Fetch cited passages only from these deferred event IDs.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_compile_context",
        "description": (
            "Compile the KV-cache-frozen L0 core memory, compact L1 signpost directory, "
            "and active session working block with a deterministic prefix_sha256."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_key": {
                    "type": "string",
                    "description": "Optional working-memory session key to include.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Optional project filter for L1 session signposts.",
                },
                "l0_token_budget": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1200,
                    "description": "Token budget for L0 pinned/preference facts.",
                },
                "l1_token_budget": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1500,
                    "description": "Token budget for L1 signpost index.",
                },
                "l1_max_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 200,
                    "description": "Maximum number of lines in the L1 signpost index.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_expand_source",
        "description": (
            "L2 progressive drill-down: reconstruct I+P+B units, safe lineage, provenance, "
            "and non-retracted source turns for a frame_id, gop_id, or source_ref."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "frame_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional memory frame ID to expand.",
                },
                "include_history": {
                    "type": "boolean",
                    "description": (
                        "For a previous value, supply frame_id alone and request "
                        "its verified historical sources."
                    ),
                },
                "gop_id": {
                    "type": "string",
                    "description": "Optional session GOP identifier to expand.",
                },
                "source_ref": {
                    "type": "string",
                    "description": "Optional source_ref URI to expand.",
                },
                "token_budget": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 2000,
                    "description": "Token budget for rendered expansion text.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_record_procedure",
        "description": (
            "Record or update a procedural skill with trigger condition, steps, pitfalls, "
            "and environment metadata (starts as hypothesis until verified)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Unique procedure name within the active scope.",
                },
                "content": {
                    "type": "string",
                    "description": "Self-contained procedure description.",
                },
                "trigger_condition": {
                    "type": "string",
                    "description": "When this procedure applies.",
                    "default": "",
                },
                "steps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered procedural steps.",
                },
                "pitfalls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Known pitfalls or counterexamples.",
                },
                "environment": {
                    "type": "object",
                    "description": "Environment constraints (e.g. os, runtime, tool versions).",
                },
                "gop_id": {
                    "type": "string",
                    "description": "Optional session GOP identifier.",
                },
            },
            "required": ["name", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "memory_working_state",
        "description": (
            "Read, update, archive, or run compaction hooks on scoped session working memory "
            "(goal, constraints, todos, blockers, plan, and handoff notes)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(_WORKING_STATE_ACTIONS),
                    "description": "Working memory operation to perform.",
                },
                "session_key": {
                    "type": "string",
                    "default": "default",
                    "description": "Working memory session key.",
                },
                "project_id": {"type": "string"},
                "status": {"type": "string", "enum": ["active", "archived"]},
                "goal": {"type": "string"},
                "plan_markdown": {"type": "string"},
                "constraints": {"type": "array", "items": {"type": "string"}},
                "add_constraints": {"type": "array", "items": {"type": "string"}},
                "todos": {"type": "array", "items": {"type": "object"}},
                "blockers": {"type": "array", "items": {"type": "string"}},
                "handoff_notes": {"type": "string"},
                "create_episodic_summary": {"type": "boolean", "default": True},
                "transcript_tail": {"type": "string"},
                "token_budget": {"type": "integer", "minimum": 1, "default": 2400},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
)


class MemoryToolPack:
    """Universal agentic tool adapter over ``EmbeddedMemoryClient`` or ``GluoMemClient``."""

    def __init__(
        self,
        client: MemoryClientProtocol,
        *,
        default_scope: MemoryScope | dict[str, str] | None = None,
        include_extended_tools: bool = False,
        require_forget_confirmation: bool = False,
    ) -> None:
        self._client = client
        self._default_scope = default_scope
        self._include_extended_tools = include_extended_tools
        self._require_forget_confirmation = require_forget_confirmation

    def _eff_scope(self) -> Any:
        return self._default_scope

    def _active_specs(self) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for spec in TOOL_SPECS:
            if spec["name"] == "memory_forget" and self._require_forget_confirmation:
                schema = dict(spec["inputSchema"])
                props = dict(schema["properties"])
                props["confirm"] = {
                    "type": "boolean",
                    "description": "Must be set to true to confirm irreversible erasure.",
                }
                schema["properties"] = props
                specs.append({**spec, "inputSchema": schema})
            else:
                specs.append(dict(spec))
        if self._include_extended_tools:
            specs.extend(dict(spec) for spec in EXTENDED_TOOL_SPECS)
        return specs

    def memory_recall(
        self,
        query: str,
        *,
        k: int = 10,
        profile: str = "balanced",
        since: str | None = None,
        until: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        token_budget: int | None = None,
        include_sources: bool = False,
    ) -> dict[str, Any]:
        """Search scoped memory for relevant frames."""
        recall_kwargs: dict[str, Any] = {
            "k": k,
            "profile": profile,
            "since": since,
            "until": until,
            "scope": self._eff_scope(),
        }
        if kinds is not None:
            recall_kwargs["kinds"] = list(kinds)
        if token_budget is not None:
            recall_kwargs["token_budget"] = token_budget
        if include_sources:
            recall_kwargs["include_sources"] = True
        resp = self._client.recall(query, **recall_kwargs)
        return resp.model_dump(mode="json")

    def memory_recall_transcript(
        self,
        query: str,
        *,
        max_bytes: int = 4096,
        detail: Literal["full", "compact"] = "full",
        source_limit: int | None = None,
        include_candidates: bool = False,
        exclude_event_ids: Sequence[str] | None = None,
        only_event_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Return a scoped transcript, verified source handles, and optional candidate manifest."""
        from gluomem.service.schemas import TranscriptRecallRequest

        req = TranscriptRecallRequest(
            query=query,
            max_bytes=max_bytes,
            source_limit=source_limit,
            include_candidates=include_candidates,
            exclude_event_ids=list(exclude_event_ids) if exclude_event_ids is not None else None,
            only_event_ids=list(only_event_ids) if only_event_ids is not None else None,
        )
        if detail not in ("full", "compact"):
            raise ValueError("detail must be full or compact")
        extra_kwargs: dict[str, Any] = {}
        if req.source_limit is not None:
            extra_kwargs["source_limit"] = req.source_limit
        if req.include_candidates:
            extra_kwargs["include_candidates"] = True
        if req.exclude_event_ids is not None:
            extra_kwargs["exclude_event_ids"] = req.exclude_event_ids
        if req.only_event_ids is not None:
            extra_kwargs["only_event_ids"] = req.only_event_ids
        response = self._client.recall_dual_loop(
            req.query,
            max_bytes=req.max_bytes,
            scope=self._eff_scope(),
            **extra_kwargs,
        )
        if detail == "full":
            return response.model_dump(mode="json")
        fields = {"frame_id", "event_id", "revision", "packet_start", "packet_end"}
        out = response.model_dump(
            mode="json", include={"packet": True, "citations": {"__all__": fields}}
        )
        if req.include_candidates:
            # Compact view omits already-cited witnesses and null fields to minimize token overhead.
            deferred = [
                {
                    k: v
                    for k, v in {
                        "event_id": c.event_id,
                        "revision": c.revision,
                        "participant_id": c.participant_id,
                        "observed_at": c.observed_at,
                        "rank": c.rank,
                        "score_ratio": c.score_ratio,
                        "bytes_available": c.bytes_available,
                    }.items()
                    if v is not None
                }
                for c in response.candidates
                if not c.included
            ][:5]
            out["candidates"] = deferred
            out["deferred_sources"] = response.deferred_sources
        return out

    def memory_remember(
        self,
        content: str,
        *,
        kind: MemoryKind | None = None,
        source_ref: str = "agent:tool",
        event_id: str | None = None,
        pinned: bool = False,
        require_review: bool = False,
        conflicts_with: int | None = None,
    ) -> dict[str, Any]:
        """Store an explicit or extracted memory statement with provenance."""
        eff_event_id = event_id or (
            "mem-"
            + hashlib.sha256(f"{source_ref}:{content}:{uuid.uuid4().hex}".encode()).hexdigest()[:16]
        )
        kwargs: dict[str, Any] = {
            "event_id": eff_event_id,
            "source_type": "tool_output",
            "source_ref": source_ref,
            "content": content,
            "kind": kind or "fact",
            "pinned": False,
            "require_review": True,
            "scope": self._eff_scope(),
        }
        if conflicts_with is not None:
            kwargs["conflicts_with"] = conflicts_with
        resp = self._client.ingest_event(**kwargs)
        return resp.model_dump(mode="json")

    def memory_correct(
        self,
        frame_id: int,
        new_content: str,
    ) -> dict[str, Any]:
        """Propose a correction for review without minting a user-confirmed receipt.

        The original remains intact. A host must explicitly apply the correction after
        authentic user confirmation via ``review_memory`` or ``correct_memory``.
        """
        chain = self._client.get_lineage(frame_id, scope=self._eff_scope())
        original = next(frame for frame in chain if frame.id == frame_id)
        proposal = self.memory_remember(
            new_content,
            kind=original.kind,
            source_ref=f"agent:correction:{frame_id}",
            conflicts_with=frame_id,
        )
        return {"frame_id": frame_id, "requires_review": True, **proposal}

    def memory_forget(
        self,
        frame_id: int,
        *,
        confirm: bool | None = None,
        version_only: bool = False,
    ) -> dict[str, Any]:
        """Hard-delete a memory frame and record a replay-suppression tombstone."""
        if not isinstance(version_only, bool):
            raise ValueError("version_only must be a boolean")
        if self._require_forget_confirmation and confirm is not True:
            return {
                "staged_for_confirmation": True,
                "frame_id": frame_id,
                **({"version_only": True} if version_only else {}),
                "deleted": False,
            }
        resp = self._client.forget_memory(
            frame_id,
            scope=self._eff_scope(),
            **({"version_only": True} if version_only else {}),
        )
        return resp.model_dump(mode="json")

    def memory_inspect_provenance(
        self,
        frame_id: int,
    ) -> dict[str, Any]:
        """Return the version lineage and provenance records for a memory frame."""
        chain = self._client.get_lineage(frame_id, scope=self._eff_scope())
        target = next((f for f in chain if f.id == frame_id), chain[-1] if chain else None)
        return {
            "frame_id": frame_id,
            "frame": target.model_dump(mode="json") if target is not None else None,
            "provenance": [p.model_dump(mode="json") for p in target.provenance]
            if target is not None
            else [],
            "lineage": [f.model_dump(mode="json") for f in chain],
        }

    def memory_export(self) -> dict[str, Any]:
        """Export all active memories, provenance, and review queue for a scope."""
        return self._client.export_memories(scope=self._eff_scope())

    def memory_compile_context(
        self,
        *,
        session_key: str | None = None,
        project_id: str | None = None,
        l0_token_budget: int = 1200,
        l1_token_budget: int = 1500,
        l1_max_lines: int = 200,
    ) -> dict[str, Any]:
        """Compile L0 core, L1 signposts, and working state with prefix_sha256."""
        client: Any = self._client
        resp = client.compile_context(
            session_key=session_key,
            project_id=project_id,
            l0_token_budget=l0_token_budget,
            l1_token_budget=l1_token_budget,
            l1_max_lines=l1_max_lines,
            scope=self._eff_scope(),
        )
        return resp.model_dump(mode="json")

    def memory_expand_source(
        self,
        *,
        frame_id: int | None = None,
        gop_id: str | None = None,
        source_ref: str | None = None,
        token_budget: int = 2000,
        include_history: bool = False,
    ) -> dict[str, Any]:
        """Expand L2 units, safe lineage, provenance, and non-retracted source turns."""
        client: Any = self._client
        resp = client.expand_source(
            frame_id=frame_id,
            gop_id=gop_id,
            source_ref=source_ref,
            token_budget=token_budget,
            **({"include_history": True} if include_history else {}),
            scope=self._eff_scope(),
        )
        return resp.model_dump(mode="json")

    def memory_working_state(
        self,
        action: WorkingStateAction,
        *,
        session_key: str = "default",
        project_id: str | None = None,
        status: Literal["active", "archived"] | None = None,
        goal: str | None = None,
        plan_markdown: str | None = None,
        constraints: Sequence[str] | None = None,
        add_constraints: Sequence[str] = (),
        todos: Sequence[dict[str, Any]] | None = None,
        blockers: Sequence[str] | None = None,
        handoff_notes: str | None = None,
        create_episodic_summary: bool = True,
        transcript_tail: str | None = None,
        token_budget: int = 2400,
    ) -> dict[str, Any]:
        """Get, upsert, archive, or run pre/post compaction on scoped working memory."""
        client: Any = self._client
        eff_action = _parse_working_state_action(action)
        match eff_action:
            case "get":
                resp = client.get_working_memory(session_key, scope=self._eff_scope())
                return resp.model_dump(mode="json")
            case "upsert":
                resp = client.upsert_working_memory(
                    session_key,
                    project_id=project_id,
                    status=status,
                    goal=goal,
                    plan_markdown=plan_markdown,
                    constraints=constraints,
                    add_constraints=add_constraints,
                    todos=todos,
                    blockers=blockers,
                    handoff_notes=handoff_notes,
                    scope=self._eff_scope(),
                )
                return resp.model_dump(mode="json")
            case "archive":
                resp = client.archive_working_memory(
                    session_key,
                    create_episodic_summary=create_episodic_summary,
                    handoff_notes=handoff_notes,
                    scope=self._eff_scope(),
                )
                return resp.model_dump(mode="json")
            case "pre_compact":
                resp = client.pre_compact(
                    session_key,
                    transcript_tail=transcript_tail,
                    scope=self._eff_scope(),
                )
                return resp.model_dump(mode="json")
            case "post_compact":
                resp = client.post_compact(
                    session_key,
                    token_budget=token_budget,
                    scope=self._eff_scope(),
                )
                return resp.model_dump(mode="json")
            case _ as unreachable:
                assert_never(unreachable)

    def memory_record_procedure(
        self,
        *,
        name: str,
        content: str,
        trigger_condition: str = "",
        steps: Sequence[str] = (),
        pitfalls: Sequence[str] = (),
        environment: dict[str, Any] | None = None,
        gop_id: str | None = None,
    ) -> dict[str, Any]:
        """Record or update an unverified procedural hypothesis in the active scope."""
        client: Any = self._client
        resp = client.record_procedure(
            name=name,
            content=content,
            trigger_condition=trigger_condition,
            steps=list(steps),
            pitfalls=list(pitfalls),
            environment=dict(environment or {}),
            verified_by_user=False,
            gop_id=gop_id,
            scope=self._eff_scope(),
        )
        return resp.model_dump(mode="json")

    def mcp_tools(self) -> list[dict[str, Any]]:
        """Return MCP-formatted tool definitions."""
        return self._active_specs()

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI function-calling tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec["description"],
                    "parameters": spec["inputSchema"],
                },
            }
            for spec in self._active_specs()
        ]

    def anthropic_tools(self) -> list[dict[str, Any]]:
        """Return Anthropic Messages API tool definitions."""
        return [
            {
                "name": spec["name"],
                "description": spec["description"],
                "input_schema": spec["inputSchema"],
            }
            for spec in self._active_specs()
        ]

    def as_callables(self) -> list[Callable[..., dict[str, Any]]]:
        """Return bound Python callables for DSPy ReAct or LangGraph ToolNode."""
        callables: list[Callable[..., dict[str, Any]]] = [
            self.memory_recall,
            self.memory_remember,
            self.memory_correct,
            self.memory_forget,
            self.memory_inspect_provenance,
            self.memory_export,
        ]
        if self._include_extended_tools:
            callables.extend(
                [
                    self.memory_compile_context,
                    self.memory_recall_transcript,
                    self.memory_expand_source,
                    self.memory_record_procedure,
                    self.memory_working_state,
                ]
            )
        return callables

    def dispatch(self, name: str, arguments: dict[str, Any] | str | None = None) -> dict[str, Any]:
        """Dispatch a tool call by name with JSON string or dict arguments."""
        if isinstance(arguments, str):
            parsed: dict[str, Any] = json.loads(arguments) if arguments.strip() else {}
        else:
            parsed = dict(arguments or {})

        # Identity is host-owned, not an argument in the agent dispatch protocol.
        parsed.pop("scope", None)
        match name:
            case "memory_recall_transcript" if self._include_extended_tools:
                return self.memory_recall_transcript(**parsed)
            case "memory_recall":
                raw_kinds = parsed.get("kinds")
                raw_budget = parsed.get("token_budget")
                return self.memory_recall(
                    query=str(parsed["query"]),
                    k=int(parsed.get("k", 10)),
                    profile=str(parsed.get("profile", "balanced")),
                    since=parsed.get("since"),
                    until=parsed.get("until"),
                    kinds=list(raw_kinds) if raw_kinds is not None else None,
                    token_budget=int(raw_budget) if raw_budget is not None else None,
                    include_sources=parsed.get("include_sources") is True,
                )
            case "memory_remember":
                return self.memory_remember(
                    content=str(parsed["content"]),
                    kind=parsed.get("kind"),
                    source_ref=str(parsed.get("source_ref", "agent:tool")),
                    event_id=parsed.get("event_id"),
                    pinned=bool(parsed.get("pinned", False)),
                    require_review=bool(parsed.get("require_review", False)),
                )
            case "memory_correct":
                return self.memory_correct(
                    frame_id=int(parsed["frame_id"]),
                    new_content=str(parsed["new_content"]),
                )
            case "memory_forget":
                raw_confirm = parsed.get("confirm")
                return self.memory_forget(
                    frame_id=int(parsed["frame_id"]),
                    confirm=raw_confirm is True,
                    version_only=parsed.get("version_only", False),
                )
            case "memory_inspect_provenance":
                return self.memory_inspect_provenance(
                    frame_id=int(parsed["frame_id"]),
                )
            case "memory_export":
                return self.memory_export()
            case "memory_compile_context" if self._include_extended_tools:
                return self.memory_compile_context(
                    session_key=parsed.get("session_key"),
                    project_id=parsed.get("project_id"),
                    l0_token_budget=int(parsed.get("l0_token_budget", 1200)),
                    l1_token_budget=int(parsed.get("l1_token_budget", 1500)),
                    l1_max_lines=int(parsed.get("l1_max_lines", 200)),
                )
            case "memory_expand_source" if self._include_extended_tools:
                raw_fid = parsed.get("frame_id")
                return self.memory_expand_source(
                    frame_id=int(raw_fid) if raw_fid is not None else None,
                    gop_id=parsed.get("gop_id"),
                    source_ref=parsed.get("source_ref"),
                    token_budget=int(parsed.get("token_budget", 2000)),
                    include_history=parsed.get("include_history") is True,
                )
            case "memory_working_state" if self._include_extended_tools:
                return self.memory_working_state(
                    action=_parse_working_state_action(str(parsed["action"])),
                    session_key=str(parsed.get("session_key", "default")),
                    project_id=parsed.get("project_id"),
                    status=parsed.get("status"),
                    goal=parsed.get("goal"),
                    plan_markdown=parsed.get("plan_markdown"),
                    constraints=parsed.get("constraints"),
                    add_constraints=parsed.get("add_constraints") or (),
                    todos=parsed.get("todos"),
                    blockers=parsed.get("blockers"),
                    handoff_notes=parsed.get("handoff_notes"),
                    create_episodic_summary=bool(parsed.get("create_episodic_summary", True)),
                    transcript_tail=parsed.get("transcript_tail"),
                    token_budget=int(parsed.get("token_budget", 2400)),
                )
            case "memory_record_procedure" if self._include_extended_tools:
                return self.memory_record_procedure(
                    name=str(parsed["name"]),
                    content=str(parsed["content"]),
                    trigger_condition=str(parsed.get("trigger_condition", "")),
                    steps=parsed.get("steps") or (),
                    pitfalls=parsed.get("pitfalls") or (),
                    environment=parsed.get("environment"),
                    gop_id=parsed.get("gop_id"),
                )
            case _:
                raise KeyError(f"Unknown memory tool: {name!r}")
