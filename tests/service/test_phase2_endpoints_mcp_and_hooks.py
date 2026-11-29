"""End-to-end tests for Phase 2A HTTP endpoints, SDK parity, MCP 2026-07-28, and hooks."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from gluomem.client.sdk import (
    AsyncGluoMemClient,
    EmbeddedMemoryClient,
    GluoMemApiError,
    GluoMemClient,
)
from gluomem.config.app_config import AppConfig, load_config
from gluomem.context.working_memory import estimate_tokens
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.lifecycle import forget_memory
from gluomem.frames.store import FrameStore
from gluomem.harnesses import MemoryToolPack, run_hook_cli
from gluomem.mcp import McpServer
from gluomem.service.app import create_app
from gluomem.service.worker import MemoryWorker
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope
from gluomem.write.events import SourceEvent, ingest_source_event


def _test_cfg() -> AppConfig:
    return load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
            "write.extraction_backend": "fake",
        }
    )


class _SyncASGITransport(httpx.BaseTransport):
    def __init__(self, app: Any) -> None:
        self.transport = httpx.ASGITransport(app=app)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def send() -> httpx.Response:
            response = await self.transport.handle_async_request(request)
            content = await response.aread()
            await response.aclose()
            return httpx.Response(response.status_code, headers=response.headers, content=content)

        return asyncio.run(send())


class _Calls:
    def __init__(self, client: Any) -> None:
        self.client = client

    def __getattr__(self, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> Any:
            result = getattr(self.client, name)(*args, **kwargs)
            if inspect.isawaitable(result):

                async def await_result() -> Any:
                    return await result

                return asyncio.run(await_result())
            return result

        return call


@pytest.fixture(params=["sync", "async", "embedded"])
def phase2_sdk(request: pytest.FixtureRequest, tmp_path: Path):
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "alice", "phase2")
    db = MindDB(tmp_path / f"phase2_{request.param}.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), scope=scope)
    if request.param == "embedded":
        with EmbeddedMemoryClient(db, store, cfg=cfg, default_scope=scope) as embedded:
            yield _Calls(embedded), db, store, cfg, scope
        db.close()
        return

    app = create_app(db, store, cfg=cfg, service_key="phase2-secret")
    with TestClient(app):
        if request.param == "sync":
            client: GluoMemClient | AsyncGluoMemClient = GluoMemClient(
                service_key="phase2-secret",
                default_scope=scope,
                transport=_SyncASGITransport(app),
            )
        else:
            client = AsyncGluoMemClient(
                service_key="phase2-secret",
                default_scope=scope,
                transport=httpx.ASGITransport(app=app),
            )
        try:
            yield _Calls(client), db, store, cfg, scope
        finally:
            if isinstance(client, GluoMemClient):
                client.close()
            else:
                asyncio.run(client.aclose())
    db.close()


def test_phase2_sdk_parity_full_workflow(phase2_sdk: Any) -> None:
    sdk, db, store, cfg, scope = phase2_sdk

    # 1. Seed L0 preference, fact, and procedure frames
    pref = sdk.ingest_event(
        event_id="pref-1",
        source_type="explicit_memory",
        source_ref="chat:setup",
        content="Prefer concise bullet summaries and UTC timestamps.",
        kind="preference",
        pinned=True,
    ).frames[0]
    sdk.ingest_event(
        event_id="fact-1",
        source_type="explicit_memory",
        source_ref="chat:setup",
        content="Deployment target cluster is eu-central-1 production Kubernetes.",
        kind="fact",
    )
    sdk.ingest_event(
        event_id="fact-2",
        source_type="explicit_memory",
        source_ref="chat:setup",
        content="Deployment target cluster backup region is eu-west-1 with extra detail " * 8,
        kind="fact",
    )

    proc = sdk.record_procedure(
        name="deploy-eu-central",
        content="Deploy service to eu-central-1 cluster with helm upgrade --atomic.",
        trigger_condition="When releasing to eu-central-1 production",
        steps=["Run pytest -q", "Run helm upgrade --atomic"],
        environment={"os": "linux", "cluster": "eu-central-1"},
        verified_by_user=False,
    )
    assert proc.verification_status == "hypothesis"

    # Record passing execution -> transitions to tested and surfaces in L1 + list_procedures
    tested_proc = sdk.record_procedure_execution(
        proc.frame_id,
        action="helm upgrade --atomic",
        expected="release deployed",
        actual="release deployed in 12s",
        passed=True,
        environment={"os": "linux", "cluster": "eu-central-1"},
    )
    assert tested_proc.verification_status == "tested"
    assert len(tested_proc.receipts) == 1

    listed_procs = sdk.list_procedures()
    assert [p.frame_id for p in listed_procs.procedures] == [proc.frame_id]

    # 2. Recall with kinds=["procedure"] and token_budget whole-unit packing
    proc_recall = sdk.recall("eu-central-1 deploy", k=10, kinds=["procedure"])
    assert len(proc_recall.hits) >= 1
    assert all(h.frame.kind == "procedure" for h in proc_recall.hits)

    # Oversized fact-2 is skipped while fitting hits are packed whole without mid-frame slicing
    small_budget = (
        estimate_tokens("Deployment target cluster is eu-central-1 production Kubernetes.") + 5
    )
    budget_recall = sdk.recall("Deployment target cluster", k=10, token_budget=small_budget)
    assert len(budget_recall.hits) >= 1
    total_tokens = sum(estimate_tokens(h.frame.content) for h in budget_recall.hits)
    assert total_tokens <= small_budget

    # 3. Working memory CRUD + pre-compact + post-compact + compile_context determinism
    with pytest.raises(GluoMemApiError) as missing_wm:
        sdk.get_working_memory("nonexistent")
    assert missing_wm.value.status_code == 404

    wm = sdk.upsert_working_memory(
        "sess-1",
        project_id="proj-alpha",
        goal="Ship Phase 2A HTTP and MCP wiring",
        constraints=["Never drop pinned constraints", "Keep default toolpack at 6 tools"],
        todos=[{"id": "t1", "content": "Wire endpoints", "status": "in_progress"}],
        blockers=["Waiting on CI"],
        plan_markdown="1. Endpoints\n2. MCP\n3. Tests",
    )
    assert wm.goal == "Ship Phase 2A HTTP and MCP wiring"
    assert wm.compaction_count == 0
    assert sdk.get_working_memory("sess-1").constraints == wm.constraints

    c1 = sdk.compile_context(session_key="sess-1", project_id="proj-alpha")
    assert pref.id in c1.l0_frame_ids
    assert proc.frame_id in c1.l1_procedure_ids
    assert "Never drop pinned constraints" in c1.l0_text
    assert "Ship Phase 2A HTTP and MCP wiring" in c1.working_text

    # Pre-compact stages transcript tail to outbox and increments count without altering L0
    pre = sdk.pre_compact("sess-1", transcript_tail="Tail turn: confirmed 100% parity.")
    assert pre.compaction_count == 1
    c2 = sdk.compile_context(session_key="sess-1", project_id="proj-alpha")
    assert c2.prefix_sha256 == c1.prefix_sha256

    post = sdk.post_compact("sess-1", token_budget=2400)
    assert "Never drop pinned constraints" in post.reinjection_text
    assert "Keep default toolpack at 6 tools" in post.reinjection_text
    assert "Wire endpoints" in post.reinjection_text
    assert post.estimated_tokens > 0

    archived = sdk.archive_working_memory(
        "sess-1", create_episodic_summary=True, handoff_notes="Ready for review."
    )
    assert archived.state.status == "archived"
    assert archived.summary_frame is not None
    assert "Ready for review." in archived.summary_text

    # 4. Expand source (I+P+B + erasure redaction)
    i_frame = store.create_i_frame(
        "gop:expand-demo", "Primary deployment spec v1.", scope=scope, kind="fact"
    )
    p_frame = store.create_p_frame(
        "gop:expand-demo", "Delta: added health probe.", i_frame.id, scope=scope
    )
    b_frame = store.create_b_frame(
        "gop:expand-demo",
        "Correction: probe port is 8081.",
        i_frame.id,
        [i_frame.id, p_frame.id],
        scope=scope,
    )
    expanded = sdk.expand_source(frame_id=i_frame.id)
    assert len(expanded.units) == 1
    assert expanded.units[0].i_frame.id == i_frame.id
    assert [p.id for p in expanded.units[0].p_frames] == [p_frame.id]
    assert [b.id for b in expanded.units[0].b_frames] == [b_frame.id]
    assert "Primary deployment spec v1." in expanded.rendered_text
    assert "probe port is 8081" in expanded.rendered_text

    # Forget frame -> expand_source redacts erased content
    sdk.forget_memory(i_frame.id)
    expanded_after = sdk.expand_source(frame_id=i_frame.id)
    assert expanded_after.redacted_count >= 1
    assert expanded_after.units == []
    assert "Primary deployment spec v1." not in expanded_after.rendered_text

    # 5. DREAM_AUDIT sync + async worker job
    sync_report = sdk.dream_audit(max_frames=25, fold_p_frames=True)
    assert sync_report.scanned_frames >= 0

    job = sdk.enqueue_dream_audit(max_frames=25, fold_p_frames=True, dedup_key="dream-run-1")
    assert job.job_type == "dream_audit"
    assert job.status == "queued"

    worker = MemoryWorker(db, store, cfg=cfg)
    completed = worker.run_once()
    assert completed is not None
    assert completed.id == job.id
    assert completed.status == "succeeded"
    assert sdk.get_job(job.id).status == "succeeded"


def test_http_dream_audit_returns_202_in_async_mode(tmp_path: Path) -> None:
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "ops", "audit")
    db = MindDB(tmp_path / "dream_http.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), scope=scope)
    app = create_app(db, store, cfg=cfg, service_key="audit-key")
    headers = {
        "Authorization": "Bearer audit-key",
        "X-GluoMem-Tenant": scope.tenant_id,
        "X-GluoMem-Principal": scope.principal_id,
        "X-GluoMem-Namespace": scope.namespace,
    }
    with TestClient(app) as http:
        r_sync = http.post(
            "/v1/maintenance/dream-audit", headers=headers, json={"async_mode": False}
        )
        assert r_sync.status_code == 200
        assert "scanned_frames" in r_sync.json()

        r_async = http.post(
            "/v1/maintenance/dream-audit",
            headers=headers,
            json={"async_mode": True, "dedup_key": "dream-http-1"},
        )
        assert r_async.status_code == 202
        body = r_async.json()
        assert body["job_type"] == "dream_audit"
        assert body["status"] == "queued"
    db.close()


def test_mcp_2026_07_28_and_extended_toolpack(tmp_path: Path) -> None:
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "carol", "mcp2026")
    with EmbeddedMemoryClient.open(
        tmp_path / "mcp2026.mind",
        cfg=cfg,
        default_scope=scope,
        embedder=MockEmbedder(dim=16),
    ) as client:
        # Default MemoryToolPack keeps exact 6 tools + legacy forget behavior
        default_pack = MemoryToolPack(client, default_scope=scope)
        assert len(default_pack.openai_tools()) == 6
        assert len(default_pack.anthropic_tools()) == 6
        assert len(default_pack.mcp_tools()) == 6
        assert len(default_pack.as_callables()) == 6

        # Extended MemoryToolPack + forget confirmation gate
        ext_pack = MemoryToolPack(
            client,
            default_scope=scope,
            include_extended_tools=True,
            require_forget_confirmation=True,
        )
        assert len(ext_pack.openai_tools()) == 10
        assert len(ext_pack.anthropic_tools()) == 10
        assert len(ext_pack.mcp_tools()) == 10
        assert len(ext_pack.as_callables()) == 10

        # Seed pinned L0 preference, candidate review item, procedure, working state, async job
        pref = client.ingest_event(
            event_id="mcp-pref",
            source_type="explicit_memory",
            source_ref="chat:mcp",
            content="Always include deterministic JSON keys.",
            kind="preference",
            pinned=True,
        ).frames[0]
        candidate = client.ingest_event(
            event_id="mcp-cand",
            source_type="tool_output",
            source_ref="agent:tool",
            content="Candidate memory waiting for human review.",
            require_review=True,
        ).frames[0]

        wm_res = ext_pack.dispatch(
            "memory_working_state",
            {
                "action": "upsert",
                "session_key": "default",
                "goal": "Verify MCP 2026-07-28",
                "constraints": ["Keep resources sorted by URI"],
            },
        )
        assert wm_res["goal"] == "Verify MCP 2026-07-28"

        proc_res = ext_pack.dispatch(
            "memory_record_procedure",
            {
                "name": "mcp-smoke",
                "content": "Call server/discover then resources/list.",
                "trigger_condition": "On MCP client connect",
                "steps": ["server/discover", "resources/list"],
            },
        )
        assert proc_res["verification_status"] == "hypothesis"

        compiled_tool = ext_pack.dispatch("memory_compile_context", {"session_key": "default"})
        assert pref.id in compiled_tool["l0_frame_ids"]

        expanded_tool = ext_pack.dispatch("memory_expand_source", {"frame_id": pref.id})
        assert "deterministic JSON keys" in expanded_tool["rendered_text"]

        # require_forget_confirmation stages without deleting until confirm=True
        staged = ext_pack.dispatch("memory_forget", {"frame_id": candidate.id})
        assert staged == {
            "staged_for_confirmation": True,
            "frame_id": candidate.id,
            "deleted": False,
        }
        assert len(client.list_memories(include_review_queue=True).review_queue) == 1

        # Enqueue a dream audit job to test tasks/get
        job = client.enqueue_dream_audit(dedup_key="mcp-task-1")

        # Test McpServer 2026-07-28 without prior initialize (single-RPC discovery + _meta)
        server = McpServer(
            client,
            default_scope=scope,
            include_extended_tools=True,
            require_forget_confirmation=True,
        )
        disc = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "server/discover",
                "params": {"_meta": {"protocolVersion": "2026-07-28"}},
            }
        )
        assert disc is not None
        assert disc["result"]["protocolVersion"] == "2026-07-28"
        assert disc["result"]["ttlMs"] == 300000
        assert disc["result"]["cacheScope"] == "private"
        assert "memory://" in disc["result"]["instructions"]
        assert set(disc["result"]["capabilities"]) >= {"tools", "resources", "prompts", "tasks"}

        # Deterministic sorted resources/list
        res_list = server.handle_message({"jsonrpc": "2.0", "id": 11, "method": "resources/list"})
        assert res_list is not None
        uris = [r["uri"] for r in res_list["result"]["resources"]]
        assert uris == sorted(uris)
        assert uris == [
            "memory://scope/context/l0",
            "memory://scope/context/l1",
            "memory://scope/context/system-prefix",
            "memory://scope/review-queue",
            "memory://scope/working-memory/default",
        ]

        # resources/templates/list
        tpl_list = server.handle_message(
            {"jsonrpc": "2.0", "id": 12, "method": "resources/templates/list"}
        )
        assert tpl_list is not None
        tpl_uris = [t["uriTemplate"] for t in tpl_list["result"]["resourceTemplates"]]
        assert tpl_uris == sorted(tpl_uris)
        assert "memory://scope/working-memory/{session_key}" in tpl_uris
        assert "memory://scope/frames/{frame_id}" in tpl_uris
        assert "memory://scope/sessions/{gop_id}" in tpl_uris

        # resources/read across L0, L1, system-prefix, review-queue, working-memory, frame, session
        read_l0 = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "resources/read",
                "params": {"uri": "memory://scope/context/l0"},
            }
        )
        assert read_l0 is not None
        assert "deterministic JSON keys" in read_l0["result"]["contents"][0]["text"]

        read_prefix = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "resources/read",
                "params": {"uri": "memory://scope/context/system-prefix"},
            }
        )
        assert read_prefix is not None
        assert "deterministic JSON keys" in read_prefix["result"]["contents"][0]["text"]

        read_queue = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 15,
                "method": "resources/read",
                "params": {"uri": "memory://scope/review-queue"},
            }
        )
        assert read_queue is not None
        queue_json = json.loads(read_queue["result"]["contents"][0]["text"])
        assert [item["id"] for item in queue_json] == [candidate.id]

        read_wm = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 16,
                "method": "resources/read",
                "params": {"uri": "memory://scope/working-memory/default"},
            }
        )
        assert read_wm is not None
        wm_json = json.loads(read_wm["result"]["contents"][0]["text"])
        assert wm_json["goal"] == "Verify MCP 2026-07-28"

        read_frame = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 17,
                "method": "resources/read",
                "params": {"uri": f"memory://scope/frames/{pref.id}"},
            }
        )
        assert read_frame is not None
        frame_exp = json.loads(read_frame["result"]["contents"][0]["text"])
        assert frame_exp["frame_id"] == pref.id

        # prompts/list & prompts/get
        prompts_list = server.handle_message({"jsonrpc": "2.0", "id": 18, "method": "prompts/list"})
        assert prompts_list is not None
        prompt_names = [p["name"] for p in prompts_list["result"]["prompts"]]
        assert prompt_names == ["dream_review", "handoff", "post_compact_restore"]

        for idx, pname in enumerate(prompt_names, start=19):
            pget = server.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": idx,
                    "method": "prompts/get",
                    "params": {"name": pname, "arguments": {"session_key": "default"}},
                }
            )
            assert pget is not None
            assert pget["result"]["messages"][0]["content"]["text"]

        # tasks/get before and after worker execution
        task_queued = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 25,
                "method": "tasks/get",
                "params": {"taskId": str(job.id)},
            }
        )
        assert task_queued is not None
        assert task_queued["result"]["status"] == "working"
        assert task_queued["result"]["jobType"] == "dream_audit"

        MemoryWorker(client.db, client.store, cfg=cfg).run_once()
        task_done = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 26,
                "method": "tasks/get",
                "params": {"taskId": str(job.id)},
            }
        )
        assert task_done is not None
        assert task_done["result"]["status"] == "completed"

        # Confirm deletion via MCP tools/call with confirm=True
        confirmed_del = ext_pack.dispatch(
            "memory_forget", {"frame_id": candidate.id, "confirm": True}
        )
        assert confirmed_del["frame_id"] == candidate.id
        assert client.list_memories(include_review_queue=True).review_queue == []


def test_hooks_session_start_pre_compact_and_post_compact(tmp_path: Path) -> None:
    cfg = _test_cfg()
    scope = MemoryScope("egzakta", "dave", "hooks2")
    with EmbeddedMemoryClient.open(
        tmp_path / "hooks2.mind",
        cfg=cfg,
        default_scope=scope,
        embedder=MockEmbedder(dim=16),
    ) as client:
        client.ingest_event(
            event_id="hk-pref",
            source_type="explicit_memory",
            source_ref="chat:hk",
            content="Always run ruff check before committing.",
            kind="preference",
            pinned=True,
        )
        client.upsert_working_memory(
            "sess-hk",
            goal="Implement Phase 2 hooks",
            constraints=["Zero compaction drop on constraints", "Do not touch L0 on pre_compact"],
            todos=[{"id": "h1", "content": "Add post_compact test", "status": "in_progress"}],
        )

        start1 = json.loads(
            run_hook_cli(
                "session_start",
                json.dumps({"session_id": "sess-hk"}),
                client=client,
                default_scope=scope,
            )
        )
        assert start1["continue"] is True
        assert "Always run ruff check before committing." in start1["system_prefix"]
        assert "Zero compaction drop on constraints" in start1["system_prefix"]
        prefix_hash_before = start1["prefix_sha256"]

        pre_out = json.loads(
            run_hook_cli(
                "pre_compact",
                json.dumps(
                    {
                        "session_id": "sess-hk",
                        "transcript_tail": (
                            "<thinking>private</thinking>Final pre-compact checkpoint alpha."
                        ),
                    }
                ),
                client=client,
                default_scope=scope,
            )
        )
        assert pre_out["continue"] is True
        assert pre_out["compaction_count"] == 1

        # Outbox captured cleaned tail without <thinking> and L0 prefix hash stayed frozen
        outbox = client.search_outbox("checkpoint alpha", scope=scope)
        assert len(outbox.hits) == 1
        assert "private" not in outbox.hits[0].content

        start2 = json.loads(
            run_hook_cli(
                "session_start",
                json.dumps({"session_id": "sess-hk"}),
                client=client,
                default_scope=scope,
            )
        )
        assert start2["prefix_sha256"] == prefix_hash_before

        post_out = json.loads(
            run_hook_cli(
                "post_compact",
                json.dumps({"session_id": "sess-hk", "token_budget": 2400}),
                client=client,
                default_scope=scope,
            )
        )
        assert post_out["continue"] is True
        assert "Zero compaction drop on constraints" in post_out["additionalContext"]
        assert "Do not touch L0 on pre_compact" in post_out["additionalContext"]
        assert "Add post_compact test" in post_out["additionalContext"]
        assert "Always run ruff check before committing." in post_out["additionalContext"]


def test_compacted_lineage_hashes_are_tombstoned_on_forget(tmp_path: Path) -> None:
    cfg = _test_cfg().with_overrides(
        {
            "write.compaction.p_frame_trigger": 1,
            "write.compaction.keep_recent": 0,
        }
    )
    scope = MemoryScope("egzakta", "eve", "lineage-tombstone")
    db = MindDB(tmp_path / "lineage_tombstone.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), scope=scope)
    try:
        base = store.create_i_frame(
            "gop:compact-forget",
            "User lives in Berlin.",
            scope=scope,
            kind="fact",
        )
        p1_text = "User works at Egzakta headquarters in Mitte."
        p2_text = "User commutes via U-Bahn line U6."
        store.create_p_frame("gop:compact-forget", p1_text, base.id, scope=scope)
        store.create_p_frame("gop:compact-forget", p2_text, base.id, scope=scope)

        # Compact P-frames into base I-frame (records source_content_hash in memory_frame_lineage)
        store.compact("gop:compact-forget", cfg, scope=scope)
        lineage = store.lineage(base.id, scope=scope)
        assert any(entry.operation == "compaction_merge" for entry in lineage)

        # Forget the compacted base I-frame
        forget_memory(store, base.id, scope=scope)

        # Re-ingesting either the compacted P-frame or original base content must be suppressed!
        replay_p1 = ingest_source_event(
            SourceEvent(
                event_id="replay-p1",
                source_type="explicit_memory",
                source_ref="chat:replay",
                content=p1_text,
                scope=scope,
            ),
            store=store,
            cfg=cfg,
        )
        assert replay_p1.frames == []
        assert len(replay_p1.suppressed_hashes) == 1

        replay_base = ingest_source_event(
            SourceEvent(
                event_id="replay-base",
                source_type="explicit_memory",
                source_ref="chat:replay",
                content="User lives in Berlin.",
                scope=scope,
            ),
            store=store,
            cfg=cfg,
        )
        assert replay_base.frames == []
        assert len(replay_base.suppressed_hashes) == 1
    finally:
        db.close()
