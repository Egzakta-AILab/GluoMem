"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 server (stdio + HTTP)."""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, Literal, assert_never
from urllib.parse import unquote

from gluomem.client.sdk import GluoMemApiError
from gluomem.harnesses.tools import MemoryClientProtocol, MemoryToolPack

if TYPE_CHECKING:
    from typing import TextIO

    from gluomem.storage.scope import MemoryScope

MCP_PROTOCOL_VERSION = "2024-11-05"
MCP_2026_PROTOCOL_VERSION = "2026-07-28"

PromptName = Literal["dream_review", "handoff", "post_compact_restore"]
_JobStatusLiteral = Literal["queued", "leased", "succeeded", "dead_letter"]

_SERVER_INSTRUCTIONS = (
    "Read cacheable L0/L1 memory:// resources (memory://scope/context/l0, "
    "memory://scope/context/l1, memory://scope/context/system-prefix, "
    "memory://scope/working-memory/default) for KV-cache-stable session-start context and "
    "signposts. Use L2 tools (memory_recall, memory_expand_source) on demand for detailed "
    "retrieval, provenance inspection, and verbatim source turns."
)

_STATIC_RESOURCES: tuple[dict[str, Any], ...] = tuple(
    sorted(
        (
            {
                "uri": "memory://scope/context/l0",
                "name": "context_l0",
                "description": "Frozen L0 Session Core (Pinned & Preferences)",
                "mimeType": "text/plain",
            },
            {
                "uri": "memory://scope/context/l1",
                "name": "context_l1",
                "description": "Compact L1 Signpost Directory (GOPs & Verified Procedures)",
                "mimeType": "text/plain",
            },
            {
                "uri": "memory://scope/context/system-prefix",
                "name": "context_system_prefix",
                "description": "Combined KV-Cache-Safe L0+L1 System Prefix",
                "mimeType": "text/plain",
            },
            {
                "uri": "memory://scope/review-queue",
                "name": "review_queue",
                "description": "Candidate Memories Pending Review",
                "mimeType": "application/json",
            },
            {
                "uri": "memory://scope/working-memory/default",
                "name": "working_memory_default",
                "description": "Active Session Working State & Constraints",
                "mimeType": "application/json",
            },
        ),
        key=lambda item: str(item["uri"]),
    )
)

_RESOURCE_TEMPLATES: tuple[dict[str, Any], ...] = tuple(
    sorted(
        (
            {
                "uriTemplate": "memory://scope/working-memory/{session_key}",
                "name": "working_memory_session",
                "description": "Active or Archived Session Working State & Constraints",
                "mimeType": "application/json",
            },
            {
                "uriTemplate": "memory://scope/frames/{frame_id}",
                "name": "frame_expansion",
                "description": "L2 Expanded Frame Source, Lineage, and Provenance",
                "mimeType": "application/json",
            },
            {
                "uriTemplate": "memory://scope/sessions/{gop_id}",
                "name": "session_expansion",
                "description": "L2 Expanded Session GOP Units and Non-Retracted Turns",
                "mimeType": "application/json",
            },
        ),
        key=lambda item: str(item["uriTemplate"]),
    )
)

_PROMPTS: tuple[dict[str, Any], ...] = tuple(
    sorted(
        (
            {
                "name": "handoff",
                "description": (
                    "Compile active session working state, constraints, and open todos into "
                    "a structured handoff packet."
                ),
                "arguments": [
                    {
                        "name": "session_key",
                        "description": "Working memory session key (default: 'default').",
                        "required": False,
                    }
                ],
            },
            {
                "name": "post_compact_restore",
                "description": (
                    "Render the deterministic post-compaction constraint, plan, and L0 "
                    "preference reinjection block."
                ),
                "arguments": [
                    {
                        "name": "session_key",
                        "description": "Working memory session key (default: 'default').",
                        "required": False,
                    },
                    {
                        "name": "token_budget",
                        "description": "Token budget for the reinjection block (default: 2400).",
                        "required": False,
                    },
                ],
            },
            {
                "name": "dream_review",
                "description": (
                    "List candidate memories pending review along with DREAM_AUDIT review "
                    "instructions."
                ),
                "arguments": [],
            },
        ),
        key=lambda item: str(item["name"]),
    )
)


def _capabilities() -> dict[str, Any]:
    return {
        "tools": {"listChanged": False},
        "resources": {"subscribe": False, "listChanged": False},
        "prompts": {"listChanged": False},
        "tasks": {"requests": {"get": True}},
    }


def _server_info() -> dict[str, str]:
    return {
        "name": "gluomem",
        "version": version("gluomem"),
    }


def _parse_prompt_name(raw: str) -> PromptName | None:
    if raw == "dream_review":
        return "dream_review"
    if raw == "handoff":
        return "handoff"
    if raw == "post_compact_restore":
        return "post_compact_restore"
    return None


def _map_job_status(raw: str) -> str:
    parsed: _JobStatusLiteral | None = None
    if raw == "queued":
        parsed = "queued"
    elif raw == "leased":
        parsed = "leased"
    elif raw == "succeeded":
        parsed = "succeeded"
    elif raw == "dead_letter":
        parsed = "dead_letter"
    if parsed is None:
        return "working"
    match parsed:
        case "queued" | "leased":
            return "working"
        case "succeeded":
            return "completed"
        case "dead_letter":
            return "failed"
        case _ as unreachable:
            assert_never(unreachable)


def _is_not_found(exc: Exception) -> bool:
    return isinstance(exc, KeyError) or (
        isinstance(exc, GluoMemApiError) and exc.status_code == 404
    )


class McpServer:
    """Stateless JSON-RPC 2.0 MCP dispatcher supporting 2024-11-05 and 2026-07-28."""

    def __init__(
        self,
        client: MemoryClientProtocol,
        *,
        default_scope: MemoryScope | dict[str, str] | None = None,
        include_extended_tools: bool = False,
        require_forget_confirmation: bool = False,
    ) -> None:
        self._include_extended_tools = include_extended_tools
        self._require_forget_confirmation = require_forget_confirmation
        self.toolpack = MemoryToolPack(
            client,
            default_scope=default_scope,
            include_extended_tools=include_extended_tools,
            require_forget_confirmation=require_forget_confirmation,
        )

    def _effective_scope(
        self, scope_override: MemoryScope | dict[str, str] | None
    ) -> MemoryScope | dict[str, str] | None:
        return scope_override if scope_override is not None else self.toolpack._default_scope

    def _review_queue_items(self, eff_scope: Any) -> list[dict[str, Any]]:
        client: Any = self.toolpack._client
        list_fn = getattr(client, "list_memories", None)
        if callable(list_fn):
            listed: Any = list_fn(include_review_queue=True, limit=100, scope=eff_scope)
            return [item.model_dump(mode="json") for item in listed.review_queue]
        exported = self.toolpack._client.export_memories(scope=eff_scope)
        raw_queue = exported.get("review_queue", [])
        return list(raw_queue) if isinstance(raw_queue, list) else []

    def _read_resource(self, uri: str, *, eff_scope: Any) -> dict[str, Any]:
        client: Any = self.toolpack._client
        if uri == "memory://scope/context/l0":
            compiled = client.compile_context(session_key="default", scope=eff_scope)
            return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": compiled.l0_text}]}
        if uri == "memory://scope/context/l1":
            compiled = client.compile_context(session_key="default", scope=eff_scope)
            return {"contents": [{"uri": uri, "mimeType": "text/plain", "text": compiled.l1_text}]}
        if uri == "memory://scope/context/system-prefix":
            compiled = client.compile_context(session_key="default", scope=eff_scope)
            return {
                "contents": [{"uri": uri, "mimeType": "text/plain", "text": compiled.system_prefix}]
            }
        if uri == "memory://scope/review-queue":
            items = self._review_queue_items(eff_scope)
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(items, ensure_ascii=False),
                    }
                ]
            }
        if uri.startswith("memory://scope/working-memory/"):
            session_key = unquote(uri[len("memory://scope/working-memory/") :]).strip()
            if not session_key:
                raise KeyError(uri)
            try:
                state = client.get_working_memory(session_key, scope=eff_scope)
                payload: dict[str, Any] = state.model_dump(mode="json")
            except Exception as exc:  # noqa: BLE001
                if _is_not_found(exc) and session_key == "default":
                    payload = {"session_key": session_key, "exists": False}
                else:
                    raise
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(payload, ensure_ascii=False),
                    }
                ]
            }
        if uri.startswith("memory://scope/frames/"):
            raw_id = unquote(uri[len("memory://scope/frames/") :]).strip()
            try:
                frame_id = int(raw_id)
            except ValueError as exc:
                raise ValueError(f"Invalid frame_id in resource URI: {uri!r}") from exc
            expanded = client.expand_source(frame_id=frame_id, scope=eff_scope)
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(expanded.model_dump(mode="json"), ensure_ascii=False),
                    }
                ]
            }
        if uri.startswith("memory://scope/sessions/"):
            gop_id = unquote(uri[len("memory://scope/sessions/") :]).strip()
            if not gop_id:
                raise KeyError(uri)
            expanded = client.expand_source(gop_id=gop_id, scope=eff_scope)
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(expanded.model_dump(mode="json"), ensure_ascii=False),
                    }
                ]
            }
        raise KeyError(uri)

    def _get_prompt(
        self, name: PromptName, arguments: dict[str, Any], *, eff_scope: Any
    ) -> dict[str, Any]:
        client: Any = self.toolpack._client
        match name:
            case "handoff":
                session_key = str(arguments.get("session_key") or "default").strip() or "default"
                state_json: str
                try:
                    state = client.get_working_memory(session_key, scope=eff_scope)
                    state_json = json.dumps(state.model_dump(mode="json"), ensure_ascii=False)
                except Exception as exc:  # noqa: BLE001
                    if _is_not_found(exc):
                        state_json = json.dumps(
                            {"session_key": session_key, "exists": False}, ensure_ascii=False
                        )
                    else:
                        raise
                compiled = client.compile_context(session_key=session_key, scope=eff_scope)
                text = (
                    f"Prepare a structured session handoff packet for session '{session_key}'.\n"
                    f"Preserve all active constraints, open todos, blockers, and next steps.\n\n"
                    f"Working state JSON:\n{state_json}\n\n"
                    f"Compiled working block:\n{compiled.working_text or '(none)'}"
                )
                return {
                    "description": "Compile active session working state into a handoff packet.",
                    "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
                }
            case "post_compact_restore":
                session_key = str(arguments.get("session_key") or "default").strip() or "default"
                raw_budget = arguments.get("token_budget")
                token_budget = int(raw_budget) if raw_budget is not None else 2400
                res = client.post_compact(session_key, token_budget=token_budget, scope=eff_scope)
                return {
                    "description": "Post-compaction working state and constraint reinjection.",
                    "messages": [
                        {
                            "role": "user",
                            "content": {"type": "text", "text": res.reinjection_text},
                        }
                    ],
                }
            case "dream_review":
                queue = self._review_queue_items(eff_scope)
                lines = [
                    "Review the candidate memories below and audit provenance/support before "
                    "accepting, editing, or dismissing each item.",
                    f"Candidate count: {len(queue)}",
                ]
                for item in queue:
                    lines.append(
                        f"- [frame:{item.get('id')} | {item.get('kind')}] {item.get('content')}"
                    )
                if not queue:
                    lines.append("(review queue is empty)")
                return {
                    "description": "Candidate review queue and DREAM_AUDIT review instructions.",
                    "messages": [
                        {
                            "role": "user",
                            "content": {"type": "text", "text": "\n".join(lines)},
                        }
                    ],
                }
            case _ as unreachable:
                assert_never(unreachable)

    def handle_message(
        self,
        message: dict[str, Any],
        *,
        scope_override: MemoryScope | dict[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """Handle a single JSON-RPC 2.0 message and return a response dict (or None)."""
        req_id = message.get("id")
        method = message.get("method")
        raw_params = message.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        raw_meta = params.get("_meta")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}

        if not isinstance(method, str):
            return _error_response(req_id, -32600, "Invalid Request: missing method")

        # Notifications have no "id" and expect no response.
        if "id" not in message or method.startswith("notifications/"):
            return None

        eff_scope = self._effective_scope(scope_override)

        match method:
            case "initialize":
                meta_version = meta.get("protocolVersion")
                requested_version = (
                    params.get("protocolVersion")
                    if isinstance(params.get("protocolVersion"), str)
                    else (meta_version if isinstance(meta_version, str) else MCP_PROTOCOL_VERSION)
                )
                return _result_response(
                    req_id,
                    {
                        "protocolVersion": requested_version,
                        "capabilities": _capabilities(),
                        "serverInfo": _server_info(),
                        "instructions": _SERVER_INSTRUCTIONS,
                    },
                )
            case "server/discover":
                return _result_response(
                    req_id,
                    {
                        "protocolVersion": MCP_2026_PROTOCOL_VERSION,
                        "serverInfo": _server_info(),
                        "capabilities": _capabilities(),
                        "instructions": _SERVER_INSTRUCTIONS,
                        "ttlMs": 300000,
                        "cacheScope": "private",
                    },
                )
            case "ping":
                return _result_response(req_id, {})
            case "tools/list":
                return _result_response(req_id, {"tools": self.toolpack.mcp_tools()})
            case "tools/call":
                if not isinstance(raw_params, dict) or "name" not in params:
                    return _error_response(req_id, -32602, "Invalid params: 'name' is required")
                tool_name = str(params["name"])
                raw_args = params.get("arguments") or {}
                if not isinstance(raw_args, dict):
                    return _error_response(
                        req_id, -32602, "Invalid params: 'arguments' must be an object"
                    )
                call_args = dict(raw_args)
                # Transport-authenticated identity is authoritative, never an agent argument.
                pack = (
                    MemoryToolPack(
                        self.toolpack._client,
                        default_scope=scope_override,
                        include_extended_tools=self._include_extended_tools,
                        require_forget_confirmation=self._require_forget_confirmation,
                    )
                    if scope_override is not None
                    else self.toolpack
                )
                try:
                    output = pack.dispatch(tool_name, call_args)
                except KeyError as exc:
                    return _error_response(req_id, -32602, f"Unknown tool: {exc}")
                except Exception as exc:  # noqa: BLE001
                    return _result_response(
                        req_id,
                        {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps({"error": str(exc)}, ensure_ascii=False),
                                }
                            ],
                            "isError": True,
                        },
                    )
                return _result_response(
                    req_id,
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(output, ensure_ascii=False),
                            }
                        ],
                        "structuredContent": output,
                        "isError": False,
                    },
                )
            case "resources/list":
                return _result_response(
                    req_id,
                    {"resources": [dict(item) for item in _STATIC_RESOURCES]},
                )
            case "resources/templates/list":
                return _result_response(
                    req_id,
                    {"resourceTemplates": [dict(item) for item in _RESOURCE_TEMPLATES]},
                )
            case "resources/read":
                uri = params.get("uri")
                if not isinstance(uri, str) or not uri.strip():
                    return _error_response(req_id, -32602, "Invalid params: 'uri' is required")
                try:
                    result = self._read_resource(uri.strip(), eff_scope=eff_scope)
                except ValueError as exc:
                    return _error_response(req_id, -32602, str(exc))
                except Exception as exc:  # noqa: BLE001
                    if _is_not_found(exc):
                        return _error_response(req_id, -32002, f"Resource not found: {uri}")
                    return _error_response(req_id, -32603, f"Resource read failed: {exc}")
                return _result_response(req_id, result)
            case "prompts/list":
                return _result_response(
                    req_id,
                    {"prompts": [dict(item) for item in _PROMPTS]},
                )
            case "prompts/get":
                raw_name = params.get("name")
                if not isinstance(raw_name, str) or not raw_name.strip():
                    return _error_response(req_id, -32602, "Invalid params: 'name' is required")
                prompt_name = _parse_prompt_name(raw_name.strip())
                if prompt_name is None:
                    return _error_response(req_id, -32602, f"Unknown prompt: {raw_name}")
                raw_prompt_args = params.get("arguments") or {}
                if not isinstance(raw_prompt_args, dict):
                    return _error_response(
                        req_id, -32602, "Invalid params: 'arguments' must be an object"
                    )
                try:
                    prompt_result = self._get_prompt(
                        prompt_name, dict(raw_prompt_args), eff_scope=eff_scope
                    )
                except ValueError as exc:
                    return _error_response(req_id, -32602, str(exc))
                except Exception as exc:  # noqa: BLE001
                    return _error_response(req_id, -32603, f"Prompt rendering failed: {exc}")
                return _result_response(req_id, prompt_result)
            case "tasks/get":
                raw_task_id = (
                    params.get("taskId")
                    if params.get("taskId") is not None
                    else (
                        params.get("task_id")
                        if params.get("task_id") is not None
                        else params.get("id")
                    )
                )
                if raw_task_id is None:
                    return _error_response(req_id, -32602, "Invalid params: 'taskId' is required")
                try:
                    job_id = int(raw_task_id)
                except (TypeError, ValueError):
                    return _error_response(
                        req_id,
                        -32602,
                        f"Invalid params: 'taskId' must be an integer: {raw_task_id!r}",
                    )
                get_job_fn = getattr(self.toolpack._client, "get_job", None)
                if not callable(get_job_fn):
                    return _error_response(
                        req_id, -32601, "Client does not support async task inspection"
                    )
                try:
                    job: Any = get_job_fn(job_id, scope=eff_scope)
                except Exception as exc:  # noqa: BLE001
                    if _is_not_found(exc):
                        return _error_response(req_id, -32002, f"Task not found: {job_id}")
                    return _error_response(req_id, -32603, f"Task lookup failed: {exc}")
                return _result_response(
                    req_id,
                    {
                        "taskId": str(job.id),
                        "status": _map_job_status(str(job.status)),
                        "jobStatus": str(job.status),
                        "jobType": str(job.job_type),
                        "dedupKey": str(job.dedup_key),
                        "attemptCount": int(job.attempt_count),
                        "maxAttempts": int(job.max_attempts),
                        "lastError": job.last_error,
                        "createdAt": str(job.created_at),
                        "updatedAt": str(job.updated_at),
                    },
                )
            case _:
                return _error_response(req_id, -32601, f"Method not found: {method}")


def _result_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


def run_stdio_server(
    server: McpServer,
    *,
    instream: TextIO | None = None,
    outstream: TextIO | None = None,
) -> int:
    """Run the MCP server loop over newline-delimited JSON-RPC 2.0 stdio."""
    inp = instream if instream is not None else sys.stdin
    out = outstream if outstream is not None else sys.stdout
    for raw_line in inp:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = _error_response(None, -32700, f"Parse error: {exc}")
            out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out.flush()
            continue
        if not isinstance(msg, dict):
            resp = _error_response(None, -32600, "Invalid Request: expected JSON object")
            out.write(json.dumps(resp, ensure_ascii=False) + "\n")
            out.flush()
            continue
        reply = server.handle_message(msg)
        if reply is not None:
            out.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out.flush()
    return 0
