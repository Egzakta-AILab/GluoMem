"""GluoMem CLI entrypoint (``gluomem``).

Exposes operational commands for the memory engine:
- ``gluomem components`` — effective component implementations and readiness
- ``gluomem index`` — explicit embedding index rebuild and fingerprint adoption
- ``gluomem migrate`` — Alembic PostgreSQL schema migrations
- ``gluomem worker`` — durable background job worker
- ``gluomem serve`` — authenticated FastAPI HTTP service
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gluomem.config.app_config import AppConfig


def _parse_override(raw: str) -> tuple[str, object]:
    """``K=V`` → (dotted key, value); bools/ints/floats coerced, else string."""
    key, sep, value = raw.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"override {raw!r} must be dotted.key=value")
    lowered = value.lower()
    if lowered in ("true", "false"):
        return key, lowered == "true"
    if value[:1] in ("[", "{"):
        import json

        try:
            return key, json.loads(value)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(
                f"override {raw!r}: value looks like JSON but fails to parse ({exc})"
            ) from None
    try:
        return key, int(value)
    except ValueError:
        pass
    try:
        return key, float(value)
    except ValueError:
        pass
    return key, value


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--override",
        action="append",
        type=_parse_override,
        metavar="K=V",
        help="dotted config override, e.g. embedding.model=minilm",
    )


def _config_from(args: argparse.Namespace) -> AppConfig:
    from gluomem.config.app_config import load_config

    return load_config(overrides=dict(args.override or []))


def _open_existing_db(path: str, cfg: AppConfig):  # noqa: ANN202 — MindDB, imported lazily
    from pathlib import Path

    from gluomem.storage.db import MindDB

    if not Path(path).expanduser().is_file():
        raise FileNotFoundError(f"no mind db at {path}")
    return MindDB(path, dim=cfg.storage.vector_dim)


def _cmd_components(args: argparse.Namespace) -> int:
    import json

    from gluomem.components import component_report

    cfg = _config_from(args)
    db = None
    if args.db:
        try:
            db = _open_existing_db(args.db, cfg)
        except FileNotFoundError as exc:
            print(f"gluomem components: {exc}", file=sys.stderr)
            return 1
    try:
        report = component_report(cfg, db=db)
    finally:
        if db is not None:
            db.close()
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.require_ready:
        store_ok = report.get("store", {}).get("embedder_matches") is not False
        return 0 if report["ready"] and store_ok else 3
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    from gluomem.embedding.compat import adopt_embedder
    from gluomem.embedding.providers import make_embedder
    from gluomem.frames.store import FrameStore

    if args.index_command not in ("rebuild", "adopt"):
        print("gluomem index: pick a subcommand (adopt, rebuild)", file=sys.stderr)
        return 1
    cfg = _config_from(args)
    try:
        db = _open_existing_db(args.db, cfg)
    except FileNotFoundError as exc:
        print(f"gluomem index: {exc}", file=sys.stderr)
        return 1
    try:
        embedder = make_embedder(cfg)
        if args.index_command == "rebuild":
            store = FrameStore.rebuild_index(db, embedder, chunking=cfg.chunking)
            n = store.count_frames()
            print(f"rebuilt index for {n} frame(s); fingerprint {store.fingerprint.digest}")
        else:
            fp = adopt_embedder(db, embedder)
            print(f"adopted fingerprint {fp.digest} without re-embedding")
    finally:
        db.close()
    return 0


def _cmd_migrate(args: argparse.Namespace) -> int:
    from gluomem.migrations import get_current, get_heads, run_revision
    from gluomem.migrations.runner import run_migration

    subcmd = args.migrate_command
    if subcmd == "heads":
        print("\n".join(get_heads()))
        return 0
    if subcmd not in ("upgrade", "downgrade", "revision", "current"):
        print(
            "gluomem migrate: pick upgrade, downgrade, revision, heads or current", file=sys.stderr
        )
        return 1
    overrides = dict(args.override or [])
    if "dspy.model" not in overrides and not os.environ.get("GLUOMEM_DSPY__MODEL"):
        from gluomem.config.app_config import StorageConfig

        storage_cfg = StorageConfig()
        schema = (
            args.schema
            or os.environ.get("GLUOMEM_STORAGE__POSTGRES_SCHEMA")
            or (storage_cfg.postgres_schema)
        )
        env_dim = os.environ.get("GLUOMEM_STORAGE__VECTOR_DIM")
        vector_dim = (
            args.vector_dim
            if args.vector_dim is not None
            else (int(env_dim) if env_dim is not None else storage_cfg.vector_dim)
        )
        raw_dsn = args.dsn or os.environ.get("GLUOMEM_STORAGE__DSN") or storage_cfg.dsn
    else:
        cfg = _config_from(args)
        schema = args.schema or cfg.storage.postgres_schema
        vector_dim = args.vector_dim if args.vector_dim is not None else cfg.storage.vector_dim
        raw_dsn = args.dsn or cfg.storage.dsn
    sql = getattr(args, "sql", False)
    dsn = raw_dsn or ("postgresql+psycopg://localhost/gluomem" if sql else None)
    if not dsn:
        print("gluomem migrate: pass --dsn or set storage.dsn", file=sys.stderr)
        return 1
    try:
        if subcmd == "current":
            print("\n".join(get_current(dsn, schema=schema)))
        elif subcmd == "revision":
            revision = run_revision(
                dsn,
                args.message,
                schema=schema,
                vector_dim=vector_dim,
                autogenerate=args.autogenerate,
            )
            print(revision.path)
        else:
            out = run_migration(
                dsn,
                args.revision,
                direction=subcmd,
                schema=schema,
                vector_dim=vector_dim,
                sql=sql,
            )
            if sql:
                print(out.rstrip())
            else:
                print(
                    f"migrate {subcmd}: schema={schema} revision={args.revision} dim={vector_dim}"
                )
    except (ValueError, RuntimeError) as exc:
        print(f"gluomem migrate {subcmd}: {exc}", file=sys.stderr)
        return 1
    return 0


def _add_migrate_parsers(sub: argparse._SubParsersAction) -> None:
    migrate = sub.add_parser("migrate", help="run Alembic PostgreSQL schema migrations")
    commands = migrate.add_subparsers(dest="migrate_command")
    commands.add_parser("heads", help="print Alembic head revisions")
    for name in ("upgrade", "downgrade", "revision", "current"):
        parser = commands.add_parser(name, help=f"Alembic {name}")
        parser.add_argument("--dsn", default=None, help="PostgreSQL DSN (default: storage.dsn)")
        parser.add_argument("--schema", default=None, help="PostgreSQL schema")
        parser.add_argument("--vector-dim", type=int, default=None, help="vector dimension")
        if name in ("upgrade", "downgrade"):
            parser.add_argument(
                "revision", nargs="?", default="head" if name == "upgrade" else "base"
            )
            parser.add_argument("--sql", action="store_true", help="render offline SQL")
        elif name == "revision":
            parser.add_argument("--autogenerate", action="store_true")
            parser.add_argument("-m", "--message", required=True)
        _add_config_args(parser)


def _cmd_worker(args: argparse.Namespace) -> int:
    from gluomem.embedding.providers import make_embedder
    from gluomem.frames.store import FrameStore
    from gluomem.kg.graph import KnowledgeGraph
    from gluomem.llm import make_extractors
    from gluomem.logging import configure_logging
    from gluomem.service.jobs import JobQueue
    from gluomem.service.worker import MemoryWorker
    from gluomem.storage.db import MindDB

    configure_logging()
    cfg = _config_from(args)
    embedder = make_embedder(cfg)
    extractors = make_extractors(cfg)
    db = MindDB.from_config(cfg, path_override=args.db)
    try:
        store = FrameStore(db, embedder=embedder, chunking=cfg.chunking, lifecycle=cfg.lifecycle)
        kg = KnowledgeGraph(db)
        queue = JobQueue(
            db.backend,
            default_max_attempts=args.max_attempts,
        )
        worker = MemoryWorker(
            db,
            store,
            cfg=cfg,
            kg=kg,
            queue=queue,
            extractors=extractors,
            worker_id=args.worker_id,
            lease_seconds=args.lease_seconds,
        )
        if args.once:
            jobs = worker.run_until_empty(max_jobs=args.max_jobs)
            print(f"processed {len(jobs)} job(s)")
            return 0
        count = worker.run_forever(
            poll_interval=args.poll_interval,
            max_iterations=args.max_iterations,
        )
        print(f"processed {count} job(s)")
        return 0
    finally:
        db.close()


def _add_worker_parser(sub: argparse._SubParsersAction) -> None:
    worker = sub.add_parser("worker", help="run durable memory_jobs background worker")
    worker.add_argument("--db", default=None, help="mind db path (default: config)")
    worker.add_argument(
        "--worker-id", default=None, help="worker identifier (default: hostname-pid)"
    )
    worker.add_argument(
        "--lease-seconds",
        type=float,
        default=60.0,
        help="lease duration in seconds (default: 60)",
    )
    worker.add_argument(
        "--poll-interval",
        type=float,
        default=1.0,
        help="idle poll interval in seconds (default: 1.0)",
    )
    worker.add_argument(
        "--once",
        action="store_true",
        help="drain currently queued jobs and exit",
    )
    worker.add_argument(
        "--max-jobs",
        type=int,
        default=100,
        help="maximum jobs to drain when --once is set",
    )
    worker.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="optional max poll iterations before exiting",
    )
    worker.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="default max attempts per job (default: 3)",
    )
    _add_config_args(worker)


def _cmd_serve(args: argparse.Namespace) -> int:
    from pathlib import Path

    from gluomem.embedding.providers import make_embedder
    from gluomem.embedding.reranker import make_reranker
    from gluomem.extras import require
    from gluomem.frames.store import FrameStore
    from gluomem.kg.graph import KnowledgeGraph
    from gluomem.llm import make_extractors
    from gluomem.logging import configure_logging
    from gluomem.service.app import create_app
    from gluomem.service.jobs import JobQueue
    from gluomem.storage.db import MindDB

    require("service", "gluomem serve")
    import uvicorn

    configure_logging()
    cfg = _config_from(args)
    embedder = make_embedder(cfg)
    reranker = make_reranker(cfg) if cfg.search.rerank.enabled else None
    extractors = make_extractors(cfg)
    db = MindDB.from_config(cfg, path_override=args.db)
    try:
        store = FrameStore(db, embedder=embedder, chunking=cfg.chunking, lifecycle=cfg.lifecycle)
        kg = KnowledgeGraph(db)
        queue = JobQueue(db.backend, max_pending_per_scope=args.max_pending_per_scope)
        app = create_app(
            db,
            store,
            cfg=cfg,
            service_key=(
                Path(args.service_key_file).read_text().strip() if args.service_key_file else None
            ),
            kg=kg,
            queue=queue,
            extractors=extractors,
            reranker=reranker,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    finally:
        db.close()


def _add_serve_parser(sub: argparse._SubParsersAction) -> None:
    serve = sub.add_parser("serve", help="run authenticated GluoMem HTTP service")
    serve.add_argument("--db", default=None, help="mind db path (default: config)")
    serve.add_argument("--host", default="127.0.0.1", help="bind host")
    serve.add_argument("--port", type=int, default=8080, help="bind port")
    serve.add_argument(
        "--service-key-file",
        default=None,
        help="file containing bearer secret (default: GLUOMEM_SERVICE_KEY)",
    )
    serve.add_argument(
        "--max-pending-per-scope",
        type=int,
        default=50,
        help="per-scope pending job cap (default: 50)",
    )
    _add_config_args(serve)


def _scope_from_cli_args(args: argparse.Namespace):  # noqa: ANN202
    from gluomem.storage.scope import DEFAULT_SCOPE, MemoryScope

    return MemoryScope(
        tenant_id=getattr(args, "tenant_id", None) or DEFAULT_SCOPE.tenant_id,
        principal_id=getattr(args, "principal_id", None) or DEFAULT_SCOPE.principal_id,
        namespace=getattr(args, "namespace", None) or DEFAULT_SCOPE.namespace,
    )


def _add_scope_and_client_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default=None, help="mind db path (embedded mode)")
    parser.add_argument("--url", default=None, help="GluoMem HTTP service URL (remote mode)")
    parser.add_argument(
        "--service-key",
        default=None,
        help="Bearer service key for remote HTTP mode (or GLUOMEM_SERVICE_KEY)",
    )
    parser.add_argument("--tenant-id", default=None, help="default scope tenant_id")
    parser.add_argument("--principal-id", default=None, help="default scope principal_id")
    parser.add_argument("--namespace", default=None, help="default scope namespace")
    _add_config_args(parser)


def _cmd_mcp(args: argparse.Namespace) -> int:
    import os

    from gluomem.client.sdk import EmbeddedMemoryClient, GluoMemClient
    from gluomem.mcp.server import McpServer, run_stdio_server

    scope = _scope_from_cli_args(args)
    extended = bool(getattr(args, "extended_tools", False))
    confirm_forget = bool(getattr(args, "confirm_forget", False))
    if args.url:
        key = args.service_key or os.environ.get("GLUOMEM_SERVICE_KEY", "")
        with GluoMemClient(args.url, service_key=key, default_scope=scope) as client:
            return run_stdio_server(
                McpServer(
                    client,
                    default_scope=scope,
                    include_extended_tools=extended,
                    require_forget_confirmation=confirm_forget,
                )
            )

    cfg = _config_from(args)
    with EmbeddedMemoryClient.open(args.db, cfg=cfg, default_scope=scope) as client:
        return run_stdio_server(
            McpServer(
                client,
                default_scope=scope,
                include_extended_tools=extended,
                require_forget_confirmation=confirm_forget,
            )
        )


def _add_mcp_parser(sub: argparse._SubParsersAction) -> None:
    mcp_parser = sub.add_parser("mcp", help="run JSON-RPC 2.0 Model Context Protocol stdio server")
    mcp_parser.add_argument(
        "--extended-tools",
        action="store_true",
        help="expose L0/L1/L2 context compile, expand, working-memory, and procedure MCP tools",
    )
    mcp_parser.add_argument(
        "--confirm-forget",
        action="store_true",
        help="require explicit confirm=true before memory_forget deletes a frame",
    )
    _add_scope_and_client_args(mcp_parser)


def _cmd_hook(args: argparse.Namespace) -> int:
    import os

    from gluomem.client.sdk import EmbeddedMemoryClient, GluoMemClient
    from gluomem.harnesses.hooks import run_hook_cli

    if args.hook_command not in (
        "recall",
        "capture",
        "session_start",
        "pre_compact",
        "post_compact",
    ):
        print(
            "gluomem hook: pick recall, capture, session_start, pre_compact, or post_compact",
            file=sys.stderr,
        )
        return 1
    scope = _scope_from_cli_args(args)
    raw_stdin = sys.stdin.read()
    k = getattr(args, "k", 5)
    profile = getattr(args, "profile", "balanced")
    async_mode = getattr(args, "async_mode", False)

    if args.url:
        key = args.service_key or os.environ.get("GLUOMEM_SERVICE_KEY", "")
        with GluoMemClient(args.url, service_key=key, default_scope=scope) as client:
            out = run_hook_cli(
                args.hook_command,
                raw_stdin,
                client=client,
                default_scope=scope,
                k=k,
                profile=profile,
                async_mode=async_mode,
            )
            print(out)
            return 0

    cfg = _config_from(args)
    with EmbeddedMemoryClient.open(args.db, cfg=cfg, default_scope=scope) as client:
        out = run_hook_cli(
            args.hook_command,
            raw_stdin,
            client=client,
            default_scope=scope,
            k=k,
            profile=profile,
            async_mode=async_mode,
        )
        print(out)
        return 0


def _add_hook_parser(sub: argparse._SubParsersAction) -> None:
    hook = sub.add_parser("hook", help="run agentic harness lifecycle hook (recall or capture)")
    hook_sub = hook.add_subparsers(dest="hook_command")
    recall_p = hook_sub.add_parser(
        "recall", help="read prompt JSON on stdin and emit memory context"
    )
    recall_p.add_argument("-k", type=int, default=5, help="max memory hits to inject (default: 5)")
    recall_p.add_argument(
        "--profile", default="balanced", help="scoring profile (default: balanced)"
    )
    _add_scope_and_client_args(recall_p)

    capture_p = hook_sub.add_parser(
        "capture", help="read turn JSON on stdin and ingest SourceEvent"
    )
    capture_p.add_argument(
        "--async",
        dest="async_mode",
        action="store_true",
        help="enqueue durable background job instead of synchronous ingest",
    )
    _add_scope_and_client_args(capture_p)

    session_start_p = hook_sub.add_parser(
        "session_start", help="compile KV-cache-frozen L0+L1 session prefix"
    )
    _add_scope_and_client_args(session_start_p)

    pre_compact_p = hook_sub.add_parser(
        "pre_compact", help="flush transcript_tail to append-only outbox before compaction"
    )
    _add_scope_and_client_args(pre_compact_p)

    post_compact_p = hook_sub.add_parser(
        "post_compact", help="render post-compaction constraint reinjection block"
    )
    _add_scope_and_client_args(post_compact_p)


def _cmd_studio(args: argparse.Namespace) -> int:
    import tempfile
    from pathlib import Path

    from gluomem.embedding.providers import MockEmbedder, make_embedder
    from gluomem.extras import require
    from gluomem.frames.store import FrameStore
    from gluomem.logging import configure_logging
    from gluomem.storage.db import MindDB
    from gluomem.studio.demo_seed import seed_demo_mind
    from gluomem.studio.server import create_studio_app

    require("service", "gluomem studio")
    import uvicorn

    configure_logging()
    scope = _scope_from_cli_args(args)

    if args.service_url:
        key = (
            Path(args.service_key_file).read_text().strip()
            if args.service_key_file
            else (os.environ.get("GLUOMEM_SERVICE_KEY") or "")
        )
        if not key:
            print(
                "gluomem studio: set GLUOMEM_SERVICE_KEY or pass --service-key-file for proxy mode",
                file=sys.stderr,
            )
            return 1
        app = create_studio_app(
            service_url=args.service_url,
            service_key=key,
            default_scope=scope,
            read_only=bool(args.read_only),
        )
        print(f"GluoMem Studio (BFF proxy -> {args.service_url}) on http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    from gluomem.config.app_config import load_config

    overrides = dict(args.override or [])
    if args.demo and "dspy.model" not in overrides and not os.environ.get("GLUOMEM_DSPY__MODEL"):
        overrides["dspy.model"] = "deepseek-flash"
    cfg = load_config(overrides=overrides)
    if args.demo:
        demo_path = Path(tempfile.gettempdir()) / "gluomem-studio-demo.mind"
        seed_demo_mind(demo_path, cfg=cfg)
        db_path = str(demo_path)
        embedder = MockEmbedder(dim=cfg.storage.vector_dim)
        scope = scope if args.tenant_id else _demo_default_scope()
        print(f"Seeded demo store at {demo_path}")
    else:
        db_path = args.db
        if not db_path:
            print(
                "gluomem studio: pass --db <file.mind>, --demo, or --service-url",
                file=sys.stderr,
            )
            return 1
        embedder = (
            MockEmbedder(dim=cfg.storage.vector_dim)
            if args.mock_embedder
            else make_embedder(cfg)
        )

    db = MindDB(db_path, dim=cfg.storage.vector_dim)
    try:
        store = FrameStore(
            db, embedder=embedder, chunking=cfg.chunking, scope=scope, lifecycle=cfg.lifecycle
        )
        app = create_studio_app(
            db=db,
            store=store,
            cfg=cfg,
            default_scope=scope,
            read_only=bool(args.read_only),
        )
        print(f"GluoMem Studio (local .mind: {db_path}) on http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    finally:
        db.close()


def _demo_default_scope():  # noqa: ANN202
    from gluomem.storage.scope import MemoryScope

    return MemoryScope("egzakta", "mikhail", "personal")


def _add_studio_parser(sub: argparse._SubParsersAction) -> None:
    studio = sub.add_parser("studio", help="launch local GluoMem Studio visualization UI & BFF")
    studio.add_argument("--db", default=None, help="local .mind SQLite path")
    studio.add_argument(
        "--demo",
        action="store_true",
        help="seed and open a rich realistic demo .mind database immediately",
    )
    studio.add_argument(
        "--service-url",
        default=None,
        help="proxy to an existing GluoMem HTTP service (keeps bearer key server-side)",
    )
    studio.add_argument(
        "--service-key-file",
        default=None,
        help="file containing bearer secret for --service-url (default: GLUOMEM_SERVICE_KEY)",
    )
    studio.add_argument(
        "--host", default="127.0.0.1", help="loopback bind host (default: 127.0.0.1)"
    )
    studio.add_argument("--port", type=int, default=8787, help="bind port (default: 8787)")
    studio.add_argument("--read-only", action="store_true", help="disable mutations in Studio")
    studio.add_argument(
        "--mock-embedder",
        action="store_true",
        help="use offline MockEmbedder when opening a mock-embedded .mind file",
    )
    studio.add_argument("--tenant-id", default=None, help="initial scope tenant_id")
    studio.add_argument("--principal-id", default=None, help="initial scope principal_id")
    studio.add_argument("--namespace", default=None, help="initial scope namespace")
    _add_config_args(studio)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gluomem",
        description="GluoMem — deterministic memory core.",
    )
    sub = parser.add_subparsers(dest="command")

    components = sub.add_parser(
        "components",
        help="print effective component implementations and readiness (no secrets)",
    )
    components.add_argument("--db", default=None, help="also check this mind db's fingerprint")
    components.add_argument(
        "--require-ready",
        action="store_true",
        help="exit 3 unless every component is real and available",
    )
    _add_config_args(components)

    index = sub.add_parser("index", help="explicit embedding index maintenance")
    index_sub = index.add_subparsers(dest="index_command")
    for name, text in (
        ("rebuild", "re-embed every frame with the configured embedder and record it"),
        ("adopt", "record the configured embedder for a pre-fingerprint file, no re-embed"),
    ):
        p = index_sub.add_parser(name, help=text)
        p.add_argument("--db", required=True, help="mind db path")
        _add_config_args(p)

    _add_migrate_parsers(sub)
    _add_worker_parser(sub)
    _add_serve_parser(sub)
    _add_studio_parser(sub)
    _add_mcp_parser(sub)
    _add_hook_parser(sub)

    args = parser.parse_args(argv)
    from gluomem.components import FakeComponentError, ProviderUnavailableError
    from gluomem.embedding.compat import EmbeddingMismatchError
    from gluomem.extras import MissingExtraError

    try:
        return _dispatch(args, parser)
    except (
        MissingExtraError,
        ProviderUnavailableError,
        FakeComponentError,
        EmbeddingMismatchError,
    ) as exc:
        print(f"gluomem: {exc}", file=sys.stderr)
        return 2


def _dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "components":
        return _cmd_components(args)
    if args.command == "index":
        return _cmd_index(args)
    if args.command == "migrate":
        return _cmd_migrate(args)
    if args.command == "worker":
        return _cmd_worker(args)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "studio":
        return _cmd_studio(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    if args.command == "hook":
        return _cmd_hook(args)
    print(
        f"gluomem: '{args.command}' is not implemented yet.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
