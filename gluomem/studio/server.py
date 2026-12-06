"""Loopback BFF & static asset server for GluoMem Studio.

Security boundary: ``GLUOMEM_SERVICE_KEY`` is never exposed to browser clients.
The Studio frontend calls ``/studio-api/*`` on localhost, and this server attaches
bearer auth + validated scope headers strictly server-side (either against an
in-process local ``MindDB`` ASGI app or an upstream GluoMem HTTP service).
"""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from gluomem.config.app_config import AppConfig
from gluomem.extras import require
from gluomem.frames.store import FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.service.app import create_app
from gluomem.service.auth import HEADER_NAMESPACE, HEADER_PRINCIPAL, HEADER_TENANT
from gluomem.service.jobs import JobQueue
from gluomem.storage.db import MindDB
from gluomem.storage.scope import DEFAULT_SCOPE, MemoryScope

_READ_ONLY_POST_PATHS = frozenset(
    {
        "inspect/recall:trace",
        "inspect/blast-radius",
        "memories:recall",
        "memories:expand",
        "context:compile",
        "outbox:search",
        "transcript:recall",
    }
)


def _default_dist_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "studio" / "dist"


def create_studio_app(
    *,
    db: MindDB | None = None,
    store: FrameStore | None = None,
    cfg: AppConfig | None = None,
    service_url: str | None = None,
    service_key: str | None = None,
    default_scope: MemoryScope = DEFAULT_SCOPE,
    read_only: bool = False,
    dist_dir: Path | None = None,
) -> FastAPI:
    """Create the GluoMem Studio BFF FastAPI application."""
    require("service", "GluoMem Studio")
    import httpx

    if db is None and not service_url:
        raise ValueError("Provide either a local MindDB (`db` + `store`) or `service_url`")
    if db is not None and store is None:
        raise ValueError("Local studio mode requires `store` alongside `db`")

    cfg = cfg if cfg is not None else AppConfig()
    static_root = dist_dir if dist_dir is not None else _default_dist_dir()
    local_app: FastAPI | None = None
    upstream_key = service_key or ""
    upstream_base = (service_url or "").rstrip("/")

    if db is not None and store is not None:
        upstream_key = secrets.token_urlsafe(32)
        local_app = create_app(
            db,
            store,
            cfg=cfg,
            service_key=upstream_key,
            kg=KnowledgeGraph(db, scope=default_scope),
            queue=JobQueue(db.backend),
        )
        upstream_base = "http://gluomem.local"

    studio = FastAPI(title="GluoMem Studio BFF")

    @studio.get("/studio-api/meta")
    async def studio_meta() -> dict[str, Any]:
        return {
            "mode": "local" if local_app is not None else "proxy",
            "read_only": read_only,
            "default_scope": default_scope.as_dict(),
            "spa_built": (static_root / "index.html").is_file(),
        }

    @studio.api_route(
        "/studio-api/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    )
    async def proxy_api(path: str, request: Request) -> Response:
        norm_path = path.lstrip("/")
        if read_only and request.method != "GET" and norm_path not in _READ_ONLY_POST_PATHS:
            return JSONResponse(
                status_code=403,
                content={"detail": "GluoMem Studio is running in --read-only mode"},
            )

        tenant = (request.headers.get(HEADER_TENANT) or "").strip() or default_scope.tenant_id
        principal = (
            request.headers.get(HEADER_PRINCIPAL) or ""
        ).strip() or default_scope.principal_id
        namespace = (
            request.headers.get(HEADER_NAMESPACE) or ""
        ).strip() or default_scope.namespace

        headers = {
            "Authorization": f"Bearer {upstream_key}",
            HEADER_TENANT: tenant,
            HEADER_PRINCIPAL: principal,
            HEADER_NAMESPACE: namespace,
        }
        content_type = request.headers.get("content-type")
        if content_type:
            headers["Content-Type"] = content_type

        body = await request.body()
        target_url = f"{upstream_base}/v1/{norm_path}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"

        if local_app is not None:
            transport = httpx.ASGITransport(app=local_app)
            async with httpx.AsyncClient(transport=transport, base_url=upstream_base) as client:
                upstream_resp = await client.request(
                    request.method,
                    target_url,
                    headers=headers,
                    content=body,
                )
        else:
            async with httpx.AsyncClient(timeout=30.0) as client:
                upstream_resp = await client.request(
                    request.method,
                    target_url,
                    headers=headers,
                    content=body,
                )

        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type", "application/json"),
        )

    assets_dir = static_root / "assets"
    if assets_dir.is_dir():
        studio.mount("/assets", StaticFiles(directory=assets_dir), name="studio-assets")

    @studio.get("/{full_path:path}", response_model=None)
    async def serve_spa(full_path: str) -> Response:
        index_html = static_root / "index.html"
        if index_html.is_file():
            candidate = (static_root / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and static_root.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(index_html)
        return HTMLResponse(
            "<!doctype html><html><body style='font-family:system-ui;padding:32px'>"
            "<h2>GluoMem Studio UI not built yet</h2>"
            "<p>Run <code>cd studio && npm install && npm run build</code>, or start "
            "Vite dev server (<code>npm run dev</code>) proxying to this BFF.</p>"
            "</body></html>",
            status_code=200,
        )

    return studio
