"""Read-only inspection and behavioral trace endpoints for GluoMem Studio."""

import json
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from datetime import date, timedelta
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

from gluomem.client.models import MemoryFrameModel, MemoryKind, ProvenanceModel
from gluomem.config.app_config import AppConfig
from gluomem.context.compiler import compile_session_context, estimate_tokens
from gluomem.context.procedures import list_procedures as list_scoped_procedures
from gluomem.embedding.compat import stored_fingerprint
from gluomem.frames.generation import get_scope_generation
from gluomem.frames.lifecycle import _forget_chain, version_lineage
from gluomem.frames.store import Frame
from gluomem.search.hybrid import SearchHit
from gluomem.search.scoring import contextual, importance, popularity, relevance, rrf, temporal
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope, eligible_sql, scope_sql
from gluomem.timeutil import now_utc_iso, parse_utc, utc_key
from gluomem.write.cognify import load_pending_cognify

AnchorType = Literal["frame", "event", "gop", "entity", "source_ref"]
StreamName = Literal[
    "frames",
    "events",
    "sessions",
    "conflicts",
    "entities",
    "procedures",
    "tombstones",
    "jobs",
    "working_memory",
]
BlastAction = Literal[
    "forget",
    "forget_version",
    "retract_source",
    "review_accept",
    "review_dismiss",
]
FilterPreset = Literal["active", "rules", "facts", "playbooks", "history", "all"]
SortOption = Literal["recent", "oldest", "accessed", "importance"]
GroupByOption = Literal["gop", "kind", "status", "month", "source"]
TimelineBucket = Literal["day", "week", "month"]


class _Req(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RecallTraceRequest(_Req):
    query: str = Field(min_length=1, max_length=4096)
    k: int = Field(default=10, ge=1, le=50)
    profile: str = Field(default="balanced", max_length=128)
    since: str | None = Field(default=None, max_length=64)
    until: str | None = Field(default=None, max_length=64)
    now_iso: str | None = Field(default=None, max_length=64)
    kinds: list[MemoryKind] | None = Field(default=None, max_length=16)
    token_budget: int | None = Field(default=None, ge=1, le=200_000)

    @field_validator("since", "until", "now_iso")
    @classmethod
    def valid_time(cls, value: str | None) -> str | None:
        if value is not None:
            parse_utc(value)
        return value


class BlastRadiusRequest(_Req):
    action: BlastAction
    frame_id: int | None = Field(default=None, ge=1)
    source_ref: str | None = Field(default=None, min_length=1, max_length=1024)


def _decode_b_correction(frame: Frame) -> dict[str, Any] | None:
    if frame.frame_type != "B":
        return None
    try:
        payload = json.loads(frame.content)
        if isinstance(payload, dict) and "description" in payload:
            refs = payload.get("references", [])
            return {
                "description": str(payload["description"]),
                "references": [int(r) for r in refs] if isinstance(refs, list) else [],
            }
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    return {"description": frame.content, "references": []}


def _serialize_frame(
    frame: Frame,
    provenance_map: dict[int, list[ProvenanceModel]],
    *,
    entity_count: int = 0,
    in_l0: bool = False,
    in_l1_procedure: bool = False,
) -> dict[str, Any]:
    model = MemoryFrameModel.model_validate(frame)
    model.provenance = provenance_map.get(frame.id, [])
    data = model.model_dump()
    data["display_text"] = frame.indexable_text
    data["content_hash"] = frame.content_hash
    data["entity_count"] = entity_count
    data["in_l0"] = in_l0
    data["in_l1_procedure"] = in_l1_procedure
    b_corr = _decode_b_correction(frame)
    if b_corr is not None:
        data["b_correction"] = b_corr
    return data


def _load_provenance_map(
    db: MindDB,
    frame_ids: Sequence[int],
    scope: MemoryScope,
) -> dict[int, list[ProvenanceModel]]:
    if not frame_ids:
        return {}
    ph = ",".join("?" for _ in frame_ids)
    rows = db.fetchall(
        f"SELECT * FROM memory_provenance WHERE {scope_sql()} "
        f"AND frame_id IN ({ph}) ORDER BY id ASC",
        (*scope.as_tuple(), *frame_ids),
    )
    out: dict[int, list[ProvenanceModel]] = {}
    for row in rows:
        out.setdefault(int(row["frame_id"]), []).append(ProvenanceModel.model_validate(dict(row)))
    return out


def _load_entity_counts(db: MindDB, frame_ids: Sequence[int]) -> dict[int, int]:
    if not frame_ids:
        return {}
    ph = ",".join("?" for _ in frame_ids)
    rows = db.fetchall(
        f"SELECT frame_id, COUNT(*) AS n FROM kg_entity_frames "
        f"WHERE frame_id IN ({ph}) GROUP BY frame_id",
        frame_ids,
    )
    return {int(r["frame_id"]): int(r["n"]) for r in rows}


def _interval_holds_at(valid_from: str, valid_to: str | None, at_iso: str) -> bool:
    at_k = utc_key(at_iso)
    if utc_key(valid_from) > at_k:
        return False
    return valid_to is None or utc_key(valid_to) > at_k


def _build_frame_where(
    scope: MemoryScope,
    *,
    preset: FilterPreset | None = None,
    status: str | None = None,
    kind: str | None = None,
    trust: str | None = None,
    gop_id: str | None = None,
    entity_id: int | None = None,
    source_ref: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    q: str | None = None,
    l0_frame_ids: Sequence[int] = (),
) -> tuple[list[str], list[Any]]:
    where = [scope_sql("m")]
    params: list[Any] = [*scope.as_tuple()]

    if preset == "active":
        where.append("m.status = 'active' AND m.trust != 'quarantined'")
    elif preset == "rules":
        if l0_frame_ids:
            ph = ",".join("?" for _ in l0_frame_ids)
            where.append(
                f"m.status = 'active' AND m.trust != 'quarantined' "
                f"AND (m.pinned = 1 OR m.kind = 'preference' OR m.id IN ({ph}))"
            )
            params.extend(l0_frame_ids)
        else:
            where.append(
                "m.status = 'active' AND m.trust != 'quarantined' "
                "AND (m.pinned = 1 OR m.kind = 'preference')"
            )
    elif preset == "facts":
        where.append(
            "m.status = 'active' AND m.trust != 'quarantined' "
            "AND m.kind IN ('fact', 'decision', 'profile', 'episode', 'correction', 'summary')"
        )
    elif preset == "playbooks":
        where.append("m.status = 'active' AND m.trust != 'quarantined' AND m.kind = 'procedure'")
    elif preset == "history":
        where.append("m.status IN ('superseded', 'expired') AND m.trust != 'quarantined'")

    if status:
        where.append("m.status = ?")
        params.append(status)
    if kind:
        where.append("m.kind = ?")
        params.append(kind)
    if trust:
        where.append("m.trust = ?")
        params.append(trust)
    if gop_id:
        where.append("m.gop_id = ?")
        params.append(gop_id)
    if entity_id is not None:
        where.append(
            "EXISTS (SELECT 1 FROM kg_entity_frames ef WHERE ef.frame_id = m.id "
            "AND ef.entity_id = ?)"
        )
        params.append(entity_id)
    if source_ref:
        where.append(
            f"EXISTS (SELECT 1 FROM memory_provenance p WHERE {scope_sql('p')} "
            "AND p.frame_id = m.id AND p.source_ref = ?)"
        )
        params.extend((*scope.as_tuple(), source_ref))
    if date_from:
        where.append("SUBSTR(REPLACE(COALESCE(m.event_time, m.created_at), ' ', 'T'), 1, 10) >= ?")
        params.append(date_from[:10])
    if date_to:
        where.append("SUBSTR(REPLACE(COALESCE(m.event_time, m.created_at), ' ', 'T'), 1, 10) <= ?")
        params.append(date_to[:10])
    if q and q.strip():
        needle = f"%{q.strip().lower()}%"
        where.append(
            "(LOWER(m.content) LIKE ? OR LOWER(m.gop_id) LIKE ? OR EXISTS ("
            "SELECT 1 FROM kg_entity_frames ef JOIN knowledge_entities ke ON ke.id = ef.entity_id "
            "WHERE ef.frame_id = m.id AND LOWER(ke.name) LIKE ?))"
        )
        params.extend([needle, needle, needle])

    return where, params


def inspect_scopes(db: MindDB) -> list[dict[str, Any]]:
    """Return every MemoryScope present in the store with frame counts and generation."""
    rows = db.fetchall(
        "SELECT tenant_id, principal_id, namespace FROM ("
        "  SELECT tenant_id, principal_id, namespace FROM memory_frames "
        "  UNION SELECT tenant_id, principal_id, namespace FROM sessions "
        "  UNION SELECT tenant_id, principal_id, namespace FROM source_events "
        "  UNION SELECT tenant_id, principal_id, namespace FROM scope_generations"
        ") s ORDER BY tenant_id, principal_id, namespace"
    )
    frame_stats = {
        (str(r["tenant_id"]), str(r["principal_id"]), str(r["namespace"])): (
            int(r["total"]),
            int(r["active"]),
            int(r["review"]),
        )
        for r in db.fetchall(
            "SELECT tenant_id, principal_id, namespace, COUNT(*) AS total, "
            "SUM(CASE WHEN status = 'active' AND trust != 'quarantined' THEN 1 ELSE 0 END) "
            "AS active, "
            "SUM(CASE WHEN status = 'candidate' THEN 1 ELSE 0 END) AS review "
            "FROM memory_frames GROUP BY tenant_id, principal_id, namespace"
        )
    }
    out: list[dict[str, Any]] = []
    for row in rows:
        key = (str(row["tenant_id"]), str(row["principal_id"]), str(row["namespace"]))
        scope = MemoryScope(*key)
        total, active, review = frame_stats.get(key, (0, 0, 0))
        out.append(
            {
                "scope": scope.as_dict(),
                "scope_generation": get_scope_generation(db.backend, scope),
                "frame_count": total,
                "active_count": active,
                "review_count": review,
            }
        )
    return out


def inspect_overview(rt: Any, scope: MemoryScope, cfg: AppConfig) -> dict[str, Any]:
    """Return Tier-0 Macro Representation Strip & Scope Atlas aggregates."""
    db: MindDB = rt.db
    fp = stored_fingerprint(db)
    s_args = scope.as_tuple()

    def _grouped(col: str, extra_where: str = "") -> dict[str, int]:
        rows = db.fetchall(
            f"SELECT {col} AS k, COUNT(*) AS n FROM memory_frames "
            f"WHERE {scope_sql()} {extra_where} GROUP BY {col}",
            s_args,
        )
        return {str(r["k"]): int(r["n"]) for r in rows}

    by_status = _grouped("status")
    by_kind = _grouped("kind")
    active_by_kind = _grouped("kind", "AND status = 'active' AND trust != 'quarantined'")
    by_trust = _grouped("trust")
    by_frame_type = _grouped("frame_type")
    total_frames = sum(by_status.values())
    active_clean = sum(active_by_kind.values())

    conflicts_count = int(
        db.scalar(
            f"SELECT COUNT(*) FROM memory_frames WHERE {scope_sql()} "
            "AND status = 'candidate' AND conflicts_with IS NOT NULL",
            s_args,
        )
        or 0
    )
    review_queue_count = by_status.get("candidate", 0)
    quarantined_count = by_trust.get("quarantined", 0)

    sessions_count = int(
        db.scalar(f"SELECT COUNT(*) FROM sessions WHERE {scope_sql()}", s_args) or 0
    )
    sources_count = int(
        db.scalar(f"SELECT COUNT(*) FROM source_events WHERE {scope_sql()}", s_args) or 0
    )
    outbox_unconsolidated = int(
        db.scalar(
            f"SELECT COUNT(*) FROM source_event_turns WHERE {scope_sql()} AND consolidated = 0",
            s_args,
        )
        or 0
    )
    tombstones_count = int(
        db.scalar(f"SELECT COUNT(*) FROM memory_tombstones WHERE {scope_sql()}", s_args) or 0
    )
    retractions_count = int(
        db.scalar(f"SELECT COUNT(*) FROM source_retractions WHERE {scope_sql()}", s_args) or 0
    )

    kg_ent_row = db.fetchone(
        f"SELECT "
        "SUM(CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END) AS active_e, "
        "SUM(CASE WHEN valid_to IS NOT NULL THEN 1 ELSE 0 END) AS retired_e "
        f"FROM knowledge_entities WHERE {scope_sql()}",
        s_args,
    )
    active_entities = int((kg_ent_row["active_e"] if kg_ent_row else 0) or 0)
    retired_entities = int((kg_ent_row["retired_e"] if kg_ent_row else 0) or 0)

    kg_rel_row = db.fetchone(
        f"SELECT "
        "SUM(CASE WHEN valid_to IS NULL THEN 1 ELSE 0 END) AS active_r, "
        "SUM(CASE WHEN valid_to IS NOT NULL THEN 1 ELSE 0 END) AS retired_r "
        f"FROM knowledge_relations WHERE {scope_sql()}",
        s_args,
    )
    active_relations = int((kg_rel_row["active_r"] if kg_rel_row else 0) or 0)
    retired_relations = int((kg_rel_row["retired_r"] if kg_rel_row else 0) or 0)

    history_intervals = int(
        db.scalar(
            "SELECT COUNT(*) FROM knowledge_relation_history h "
            "JOIN knowledge_relations r ON r.id = h.relation_id "
            f"WHERE {scope_sql('r')}",
            s_args,
        )
        or 0
    )

    cand_ids = [
        int(r["id"])
        for r in db.fetchall(
            f"SELECT id FROM memory_frames WHERE {scope_sql()} AND status = 'candidate'",
            s_args,
        )
    ]
    pending_cognify_count = 0
    if cand_ids:
        keys = [f"pending_cognify:{cid}" for cid in cand_ids]
        ph = ",".join("?" for _ in keys)
        pending_cognify_count = int(
            db.scalar(f"SELECT COUNT(*) FROM meta WHERE key IN ({ph})", keys) or 0
        )

    proc_rows = db.fetchall(
        f"SELECT verification_status AS k, COUNT(*) AS n FROM procedure_metadata "
        f"WHERE {scope_sql()} GROUP BY verification_status",
        s_args,
    )
    proc_by_status = {str(r["k"]): int(r["n"]) for r in proc_rows}

    wm_rows = db.fetchall(
        f"SELECT session_key, status, goal, compaction_count, updated_at "
        f"FROM working_memory_states WHERE {scope_sql()} ORDER BY updated_at DESC LIMIT 10",
        s_args,
    )
    working_sessions = [dict(r) for r in wm_rows]

    active_sample = [
        int(r["id"])
        for r in db.fetchall(
            f"SELECT id FROM memory_frames WHERE {scope_sql()} AND status = 'active' "
            "AND trust != 'quarantined' ORDER BY id DESC LIMIT 40",
            s_args,
        )
    ]
    ready_count = sum(1 for fid in active_sample if rt.store.index_state(fid, scope=scope).ready)

    active_session_key = next(
        (str(w["session_key"]) for w in working_sessions if w["status"] == "active"),
        None,
    )
    compiled = compile_session_context(rt.store, scope=scope, session_key=active_session_key)

    # Top 4 entities for dynamic Recall Lab starter prompts (never hardcoded!).
    top_entities = [
        str(r["name"])
        for r in db.fetchall(
            "SELECT e.name, COUNT(ef.frame_id) AS n FROM knowledge_entities e "
            "LEFT JOIN kg_entity_frames ef ON ef.entity_id = e.id "
            f"WHERE {scope_sql('e')} AND e.valid_to IS NULL "
            "GROUP BY e.id, e.name ORDER BY n DESC, e.id ASC LIMIT 4",
            s_args,
        )
    ]

    return {
        "scope": scope.as_dict(),
        "scope_generation": get_scope_generation(db.backend, scope),
        "dialect": db.dialect,
        "embedder_fingerprint": fp.to_json() if fp else None,
        "frames": {
            "total": total_frames,
            "active_clean": active_clean,
            "by_status": by_status,
            "by_kind": by_kind,
            "active_by_kind": active_by_kind,
            "by_trust": by_trust,
            "by_frame_type": by_frame_type,
            "review_queue": review_queue_count,
            "conflicts": conflicts_count,
            "quarantined": quarantined_count,
        },
        "sources": {
            "events": sources_count,
            "outbox_unconsolidated": outbox_unconsolidated,
            "retractions": retractions_count,
        },
        "sessions_count": sessions_count,
        "tombstones_count": tombstones_count,
        "kg": {
            "active_entities": active_entities,
            "retired_entities": retired_entities,
            "active_relations": active_relations,
            "retired_relations": retired_relations,
            "history_intervals": history_intervals,
            "pending_cognify": pending_cognify_count,
            "top_entities": top_entities,
        },
        "procedures": {
            "total": sum(proc_by_status.values()),
            "by_status": proc_by_status,
        },
        "working_sessions": working_sessions,
        "context": {
            "l0_tokens": compiled.l0_tokens,
            "l1_tokens": compiled.l1_tokens,
            "working_tokens": compiled.working_tokens,
            "l0_frame_ids": list(compiled.l0_frame_ids),
            "l1_session_ids": list(compiled.l1_session_ids),
            "l1_procedure_ids": list(compiled.l1_procedure_ids),
            "prefix_sha256": compiled.prefix_sha256,
        },
        "index_health": {
            "checked": len(active_sample),
            "ready": ready_count,
            "stale": len(active_sample) - ready_count,
        },
        "queue": rt.queue.queue_stats(scope),
        "scoring_profiles": sorted(cfg.scoring.profiles.keys()),
    }


def inspect_stream(
    rt: Any,
    scope: MemoryScope,
    stream: StreamName,
    *,
    preset: FilterPreset | None = None,
    status: str | None = None,
    kind: str | None = None,
    trust: str | None = None,
    gop_id: str | None = None,
    entity_id: int | None = None,
    source_ref: str | None = None,
    source_type: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort: SortOption = "recent",
    group_by: GroupByOption | None = None,
    q: str | None = None,
    limit: int = 50,
    cursor: int = 0,
    offset: int = 0,
) -> dict[str, Any]:
    """Return a paginated, server-filtered Entry Stream feed with zero N+1 queries."""
    db: MindDB = rt.db
    s_args = scope.as_tuple()
    lim = max(1, min(limit, 250))
    needle = f"%{q.strip().lower()}%" if q and q.strip() else None

    if stream in ("frames", "conflicts"):
        compiled = compile_session_context(rt.store, scope=scope)
        l0_ids = set(compiled.l0_frame_ids)
        l1_proc_ids = set(compiled.l1_procedure_ids)

        if stream == "conflicts":
            where = [scope_sql("m"), "(m.status = 'candidate' OR m.trust = 'quarantined')"]
            params: list[Any] = [*s_args]
            if needle:
                where.append("(LOWER(m.content) LIKE ? OR LOWER(m.gop_id) LIKE ?)")
                params.extend([needle, needle])
        else:
            where, params = _build_frame_where(
                scope,
                preset=preset,
                status=status,
                kind=kind,
                trust=trust,
                gop_id=gop_id,
                entity_id=entity_id,
                source_ref=source_ref,
                date_from=date_from,
                date_to=date_to,
                q=q,
                l0_frame_ids=sorted(l0_ids),
            )

        base_where_sql = " AND ".join(where)
        total_count = int(
            db.scalar(f"SELECT COUNT(*) FROM memory_frames m WHERE {base_where_sql}", params) or 0
        )

        # Optional server-computed group totals (computed once on first page).
        groups_out: list[dict[str, Any]] | None = None
        if group_by is not None and offset == 0 and cursor == 0:
            if group_by == "gop":
                g_expr = "m.gop_id"
            elif group_by == "kind":
                g_expr = "m.kind"
            elif group_by == "status":
                g_expr = "m.status"
            elif group_by == "month":
                g_expr = "SUBSTR(REPLACE(COALESCE(m.event_time, m.created_at), ' ', 'T'), 1, 7)"
            else:
                g_expr = "m.source"
            g_rows = db.fetchall(
                f"SELECT {g_expr} AS gk, COUNT(*) AS n, "
                "SUM(CASE WHEN m.frame_type = 'B' THEN 1 ELSE 0 END) AS b_n, "
                "SUM(CASE WHEN m.status = 'candidate' THEN 1 ELSE 0 END) AS c_n "
                f"FROM memory_frames m WHERE {base_where_sql} "
                f"GROUP BY {g_expr} ORDER BY n DESC, gk ASC",
                params,
            )
            groups_out = [
                {
                    "key": str(gr["gk"]),
                    "label": str(gr["gk"]),
                    "count": int(gr["n"]),
                    "b_count": int(gr["b_n"] or 0),
                    "candidate_count": int(gr["c_n"] or 0),
                }
                for gr in g_rows
            ]

        page_where = list(where)
        page_params = list(params)
        if cursor > 0 and sort == "recent":
            # Fixed descending cursor pagination!
            page_where.append("m.id < ?")
            page_params.append(cursor)
        elif cursor > 0 and sort == "oldest":
            page_where.append("m.id > ?")
            page_params.append(cursor)

        if cursor > 0:
            order_sql = "m.id ASC" if sort == "oldest" else "m.id DESC"
        elif sort == "oldest":
            order_sql = "COALESCE(m.event_time, m.created_at) ASC, m.id ASC"
        elif sort == "accessed":
            order_sql = "m.access_count DESC, m.id DESC"
        elif sort == "importance":
            order_sql = (
                "CASE m.importance WHEN 'critical' THEN 5 WHEN 'important' THEN 4 "
                "WHEN 'normal' THEN 3 WHEN 'temporary' THEN 2 ELSE 1 END DESC, m.id DESC"
            )
        else:
            order_sql = "COALESCE(m.event_time, m.created_at) DESC, m.id DESC"

        offset_sql = " OFFSET ?" if offset > 0 else ""
        if offset > 0:
            page_params.append(offset)

        rows = db.fetchall(
            f"SELECT m.* FROM memory_frames m WHERE {' AND '.join(page_where)} "
            f"ORDER BY {order_sql} LIMIT ?{offset_sql}",
            (*page_params[:-1], lim + 1, page_params[-1])
            if offset > 0
            else (*page_params, lim + 1),
        )
        frames = [rt.store._row_to_frame(r) for r in rows[:lim]]
        f_ids = [f.id for f in frames]
        prov_map = _load_provenance_map(db, f_ids, scope)
        ent_counts = _load_entity_counts(db, f_ids)

        # Batch-load conflict targets (zero N+1).
        target_ids = sorted({f.conflicts_with for f in frames if f.conflicts_with is not None})
        targets_map = rt.store.get_frames(target_ids, scope=scope) if target_ids else {}
        target_prov_map = _load_provenance_map(db, list(targets_map.keys()), scope)

        items: list[dict[str, Any]] = []
        for f in frames:
            item = _serialize_frame(
                f,
                prov_map,
                entity_count=ent_counts.get(f.id, 0),
                in_l0=f.id in l0_ids,
                in_l1_procedure=f.id in l1_proc_ids,
            )
            if f.status == "candidate":
                pending = load_pending_cognify(db.backend, f.id)
                item["pending_cognify"] = pending.model_dump() if pending is not None else None
            if f.conflicts_with is not None and f.conflicts_with in targets_map:
                t_frame = targets_map[f.conflicts_with]
                item["conflict_target"] = _serialize_frame(t_frame, target_prov_map)
            items.append(item)

        has_more = len(rows) > lim
        return {
            "stream": stream,
            "total_count": total_count,
            "groups": groups_out,
            "items": items,
            "next_offset": (offset + len(frames)) if has_more else None,
            "next_cursor": frames[-1].id if has_more and frames else None,
        }

    if stream == "events":
        where = [scope_sql("e")]
        params = [*s_args]
        if cursor > 0:
            where.append("e.id < ?")
            params.append(cursor)
        if source_type:
            where.append("e.source_type = ?")
            params.append(source_type)
        if needle:
            where.append("(LOWER(e.event_id) LIKE ? OR LOWER(e.source_ref) LIKE ?)")
            params.extend([needle, needle])

        total_count = int(
            db.scalar(f"SELECT COUNT(*) FROM source_events e WHERE {' AND '.join(where)}", params)
            or 0
        )
        rows = db.fetchall(
            "SELECT e.id, e.event_id, e.revision, e.source_type, e.source_ref, "
            "e.payload_json, e.payload_hash, e.created_at, "
            "COALESCE(tc.n, 0) AS turn_count, COALESCE(fc.n, 0) AS frame_count, "
            "COALESCE(fc.cand_n, 0) AS conflict_count "
            "FROM source_events e "
            "LEFT JOIN (SELECT source_event_id, COUNT(*) AS n FROM source_event_turns "
            f"WHERE {scope_sql()} GROUP BY source_event_id) tc ON tc.source_event_id = e.id "
            "LEFT JOIN (SELECT p.source_event_id, COUNT(DISTINCT p.frame_id) AS n, "
            "SUM(CASE WHEN m.status = 'candidate' THEN 1 ELSE 0 END) AS cand_n "
            "FROM memory_provenance p JOIN memory_frames m ON m.id = p.frame_id "
            f"WHERE {scope_sql('p')} GROUP BY p.source_event_id) fc "
            "ON fc.source_event_id = e.id "
            f"WHERE {' AND '.join(where)} ORDER BY e.created_at DESC, e.id DESC LIMIT ?",
            (*s_args, *s_args, *params, lim + 1),
        )
        retracted = {
            str(r["source_ref"])
            for r in db.fetchall(
                f"SELECT source_ref FROM source_retractions WHERE {scope_sql()}", s_args
            )
        }
        items = [
            {
                "id": int(r["id"]),
                "event_id": str(r["event_id"]),
                "revision": int(r["revision"]),
                "source_type": str(r["source_type"]),
                "source_ref": str(r["source_ref"]),
                "payload_hash": str(r["payload_hash"]),
                "redacted": str(r["payload_json"]).strip() == "{}",
                "retracted": str(r["source_ref"]) in retracted,
                "turn_count": int(r["turn_count"]),
                "frame_count": int(r["frame_count"]),
                "conflict_count": int(r["conflict_count"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows[:lim]
        ]
        return {
            "stream": stream,
            "total_count": total_count,
            "items": items,
            "next_cursor": items[-1]["id"] if len(rows) > lim and items else None,
        }

    if stream == "sessions":
        where = [scope_sql("s")]
        params = [*s_args]
        if cursor > 0:
            where.append("s.id < ?")
            params.append(cursor)
        if needle:
            where.append("(LOWER(s.gop_id) LIKE ? OR LOWER(COALESCE(s.summary,'')) LIKE ?)")
            params.extend([needle, needle])
        rows = db.fetchall(
            "SELECT s.*, COALESCE(fc.total_n, 0) AS total_frames, "
            "COALESCE(fc.i_n, 0) AS i_n, COALESCE(fc.p_n, 0) AS p_n, "
            "COALESCE(fc.b_n, 0) AS b_n, COALESCE(lc.comp_n, 0) AS compacted_p_frames "
            "FROM sessions s "
            "LEFT JOIN (SELECT gop_id, COUNT(*) AS total_n, "
            "SUM(CASE WHEN frame_type='I' THEN 1 ELSE 0 END) AS i_n, "
            "SUM(CASE WHEN frame_type='P' THEN 1 ELSE 0 END) AS p_n, "
            "SUM(CASE WHEN frame_type='B' THEN 1 ELSE 0 END) AS b_n "
            f"FROM memory_frames WHERE {scope_sql()} GROUP BY gop_id) fc ON fc.gop_id = s.gop_id "
            "LEFT JOIN (SELECT m.gop_id, COUNT(*) AS comp_n FROM memory_frame_lineage l "
            "JOIN memory_frames m ON m.id = l.derived_frame_id "
            f"WHERE {scope_sql('m')} AND l.operation = 'compaction_merge' "
            "GROUP BY m.gop_id) lc ON lc.gop_id = s.gop_id "
            f"WHERE {' AND '.join(where)} ORDER BY total_frames DESC, s.id DESC LIMIT ?",
            (*s_args, *s_args, *params, lim + 1),
        )
        items = [
            {
                "id": int(r["id"]),
                "gop_id": str(r["gop_id"]),
                "project_id": r["project_id"],
                "status": str(r["status"]),
                "started_at": str(r["started_at"]),
                "ended_at": r["ended_at"],
                "summary": r["summary"],
                "frame_counts": {"I": int(r["i_n"]), "P": int(r["p_n"]), "B": int(r["b_n"])},
                "total_frames": int(r["total_frames"]),
                "compacted_p_frames": int(r["compacted_p_frames"]),
            }
            for r in rows[:lim]
        ]
        return {
            "stream": stream,
            "total_count": len(items),
            "items": items,
            "next_cursor": items[-1]["id"] if len(rows) > lim and items else None,
        }

    if stream == "entities":
        where = [scope_sql("e")]
        params = [*s_args]
        if needle:
            where.append("(LOWER(e.name) LIKE ? OR LOWER(COALESCE(e.entity_type,'')) LIKE ?)")
            params.extend([needle, needle])
        total_count = int(
            db.scalar(
                f"SELECT COUNT(*) FROM knowledge_entities e WHERE {' AND '.join(where)}", params
            )
            or 0
        )
        rows = db.fetchall(
            "SELECT e.*, COALESCE(fc.n, 0) AS frame_count, COALESCE(rc.deg, 0) AS relation_count "
            "FROM knowledge_entities e "
            "LEFT JOIN (SELECT entity_id, COUNT(*) AS n FROM kg_entity_frames "
            "GROUP BY entity_id) fc ON fc.entity_id = e.id "
            "LEFT JOIN (SELECT eid, COUNT(*) AS deg FROM ("
            f"SELECT source_id AS eid FROM knowledge_relations WHERE {scope_sql()} "
            "UNION ALL "
            f"SELECT target_id AS eid FROM knowledge_relations WHERE {scope_sql()}"
            ") d GROUP BY eid) rc ON rc.eid = e.id "
            f"WHERE {' AND '.join(where)} "
            "ORDER BY frame_count DESC, relation_count DESC, e.id ASC LIMIT ?",
            (*s_args, *s_args, *params, lim + 1),
        )
        items = [
            {
                "id": int(r["id"]),
                "entity_type": str(r["entity_type"] or "concept"),
                "name": str(r["name"] or ""),
                "valid_from": str(r["valid_from"]),
                "valid_to": r["valid_to"],
                "recorded_at": str(r["recorded_at"]),
                "frame_count": int(r["frame_count"]),
                "relation_count": int(r["relation_count"]),
            }
            for r in rows[:lim]
        ]
        return {
            "stream": stream,
            "total_count": total_count,
            "items": items,
            "next_cursor": items[-1]["id"] if len(rows) > lim and items else None,
        }

    if stream == "procedures":
        procs = list_scoped_procedures(
            rt.store,
            statuses=("tested", "supported", "hypothesis", "refuted"),
            scope=scope,
            limit=lim,
        )
        items = [asdict(p) for p in procs]
        if needle:
            raw_q = q.strip().lower() if q else ""
            items = [
                p
                for p in items
                if raw_q in str(p["name"]).lower() or raw_q in str(p["content"]).lower()
            ]
        return {"stream": stream, "total_count": len(items), "items": items, "next_cursor": None}

    if stream == "tombstones":
        t_rows = db.fetchall(
            "SELECT t.id, t.content_hash, t.reason, t.source_event_id, t.source_ref, "
            "t.frame_id, t.created_at, k.suppression_key "
            "FROM memory_tombstones t "
            "LEFT JOIN memory_tombstone_keys k ON k.tombstone_id = t.id "
            f"WHERE {scope_sql('t')} ORDER BY t.id DESC LIMIT ?",
            (*s_args, lim),
        )
        r_rows = db.fetchall(
            f"SELECT source_ref, retracted_at FROM source_retractions WHERE {scope_sql()} "
            "ORDER BY retracted_at DESC LIMIT ?",
            (*s_args, lim),
        )
        items = [
            {
                "kind": "tombstone",
                "id": int(r["id"]),
                "reason": str(r["reason"]),
                "content_hash": str(r["content_hash"]),
                "suppression_key_prefix": (
                    str(r["suppression_key"])[:16] if r["suppression_key"] else None
                ),
                "source_event_id": r["source_event_id"],
                "source_ref": r["source_ref"],
                "frame_id": r["frame_id"],
                "created_at": str(r["created_at"]),
            }
            for r in t_rows
        ]
        retractions = [
            {
                "kind": "source_retraction",
                "source_ref": str(r["source_ref"]),
                "retracted_at": str(r["retracted_at"]),
            }
            for r in r_rows
        ]
        return {
            "stream": stream,
            "total_count": len(items),
            "items": items,
            "retractions": retractions,
            "next_cursor": None,
        }

    if stream == "jobs":
        rows = db.fetchall(
            f"SELECT id, job_type, dedup_key, status, attempt_count, max_attempts, "
            "scope_generation, worker_id, last_error, created_at, updated_at "
            f"FROM memory_jobs WHERE {scope_sql()} ORDER BY id DESC LIMIT ?",
            (*s_args, lim),
        )
        items = [dict(r) for r in rows]
        return {"stream": stream, "total_count": len(items), "items": items, "next_cursor": None}

    rows = db.fetchall(
        f"SELECT * FROM working_memory_states WHERE {scope_sql()} ORDER BY updated_at DESC LIMIT ?",
        (*s_args, lim),
    )
    items = [
        {
            "session_key": str(r["session_key"]),
            "project_id": r["project_id"],
            "status": str(r["status"]),
            "goal": str(r["goal"]),
            "plan_markdown": str(r["plan_markdown"]),
            "constraints": json.loads(str(r["constraints_json"] or "[]")),
            "todos": json.loads(str(r["todos_json"] or "[]")),
            "blockers": json.loads(str(r["blockers_json"] or "[]")),
            "handoff_notes": str(r["handoff_notes"]),
            "compaction_count": int(r["compaction_count"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]
    return {"stream": stream, "total_count": len(items), "items": items, "next_cursor": None}


def inspect_graph(
    rt: Any,
    scope: MemoryScope,
    *,
    as_of: str | None = None,
    entity_types: list[str] | None = None,
    gop_id: str | None = None,
    q: str | None = None,
    anchor_entity_id: int | None = None,
    anchor_frame_id: int | None = None,
    include_retired: bool = True,
    include_pending: bool = True,
    limit: int = 80,
) -> dict[str, Any]:
    """Return a bounded, ranked bitemporal Knowledge Graph for interactive exploration."""
    db: MindDB = rt.db
    s_args = scope.as_tuple()
    at_check = as_of or now_utc_iso()
    at_k = utc_key(at_check)
    lim = max(10, min(limit, 300))

    # 1. Load scoped entities.
    ent_rows = db.fetchall(
        f"SELECT id, entity_type, name, valid_from, valid_to, recorded_at "
        f"FROM knowledge_entities WHERE {scope_sql()} ORDER BY id ASC",
        s_args,
    )

    # 2. Aggregate frame counts & dominant GOP per entity in one query.
    ef_rows = db.fetchall(
        "SELECT ef.entity_id, m.gop_id, COUNT(*) AS total_n, "
        "SUM(CASE WHEN m.status = 'active' AND m.trust != 'quarantined' THEN 1 ELSE 0 END) "
        "AS active_n "
        "FROM kg_entity_frames ef JOIN memory_frames m ON m.id = ef.frame_id "
        f"WHERE {scope_sql('m')} GROUP BY ef.entity_id, m.gop_id",
        s_args,
    )
    frame_totals: dict[int, int] = {}
    active_totals: dict[int, int] = {}
    entity_gops: dict[int, dict[str, int]] = {}
    for r in ef_rows:
        eid = int(r["entity_id"])
        tn = int(r["total_n"])
        an = int(r["active_n"] or 0)
        gop = str(r["gop_id"])
        frame_totals[eid] = frame_totals.get(eid, 0) + tn
        active_totals[eid] = active_totals.get(eid, 0) + an
        entity_gops.setdefault(eid, {})[gop] = entity_gops.get(eid, {}).get(gop, 0) + tn

    # 3. Aggregate degree per entity in one query.
    deg_rows = db.fetchall(
        "SELECT eid, COUNT(*) AS deg FROM ("
        f"SELECT source_id AS eid FROM knowledge_relations WHERE {scope_sql()} "
        "UNION ALL "
        f"SELECT target_id AS eid FROM knowledge_relations WHERE {scope_sql()}"
        ") d GROUP BY eid",
        (*s_args, *s_args),
    )
    degrees = {int(r["eid"]): int(r["deg"]) for r in deg_rows}

    # Optional anchor priority set (1-hop neighbors around anchor entity or frame).
    anchored_ids: set[int] = set()
    if anchor_entity_id is not None:
        anchored_ids.add(anchor_entity_id)
        for r in db.fetchall(
            f"SELECT source_id, target_id FROM knowledge_relations WHERE {scope_sql()} "
            "AND (source_id = ? OR target_id = ?)",
            (*s_args, anchor_entity_id, anchor_entity_id),
        ):
            anchored_ids.add(int(r["source_id"]))
            anchored_ids.add(int(r["target_id"]))
    if anchor_frame_id is not None:
        for r in db.fetchall(
            "SELECT entity_id FROM kg_entity_frames WHERE frame_id = ?",
            (anchor_frame_id,),
        ):
            anchored_ids.add(int(r["entity_id"]))

    type_filter = {t.strip().lower() for t in (entity_types or []) if t.strip()}
    needle = q.strip().lower() if q and q.strip() else None

    type_counts: dict[str, int] = {}
    cluster_counts: dict[str, int] = {}
    candidates: list[dict[str, Any]] = []

    for r in ent_rows:
        eid = int(r["id"])
        etype = str(r["entity_type"] or "concept").lower()
        name = str(r["name"] or "")
        type_counts[etype] = type_counts.get(etype, 0) + 1

        gops_map = entity_gops.get(eid, {})
        cluster_gop = max(gops_map.items(), key=lambda kv: kv[1])[0] if gops_map else etype
        cluster_counts[cluster_gop] = cluster_counts.get(cluster_gop, 0) + 1

        if type_filter and etype not in type_filter and eid not in anchored_ids:
            continue
        if gop_id and gop_id not in gops_map and eid not in anchored_ids:
            continue
        if (
            needle
            and needle not in name.lower()
            and needle not in etype
            and eid not in anchored_ids
        ):
            continue

        vf = str(r["valid_from"])
        vt = str(r["valid_to"]) if r["valid_to"] is not None else None
        candidates.append(
            {
                "id": eid,
                "name": name,
                "entity_type": etype,
                "cluster_gop": cluster_gop,
                "valid_from": vf,
                "valid_to": vt,
                "active_at_view": _interval_holds_at(vf, vt, at_check),
                "existed_at_view": utc_key(vf) <= at_k,
                "frame_count": frame_totals.get(eid, 0),
                "active_frame_count": active_totals.get(eid, 0),
                "degree": degrees.get(eid, 0),
                "has_pending": False,
            }
        )

    total_matching = len(candidates)
    candidates.sort(
        key=lambda n: (
            1 if n["id"] in anchored_ids else 0,
            n["active_frame_count"] * 2 + n["degree"],
            -n["id"],
        ),
        reverse=True,
    )
    selected_nodes = candidates[:lim]
    selected_ids = {n["id"] for n in selected_nodes}

    # 4. Batch-load edges + history + support counts between selected nodes.
    edges_out: list[dict[str, Any]] = []
    checkpoint_dates: set[str] = set()
    for n in selected_nodes:
        checkpoint_dates.add(n["valid_from"][:10])
        if n["valid_to"]:
            checkpoint_dates.add(n["valid_to"][:10])

    if selected_ids:
        ph = ",".join("?" for _ in selected_ids)
        id_list = sorted(selected_ids)
        rel_rows = db.fetchall(
            f"SELECT id, source_id, target_id, relation_type, confidence, valid_from, "
            f"valid_to, recorded_at FROM knowledge_relations WHERE {scope_sql()} "
            f"AND source_id IN ({ph}) AND target_id IN ({ph}) ORDER BY id ASC",
            (*s_args, *id_list, *id_list),
        )
        rel_ids = [int(r["id"]) for r in rel_rows]

        hist_map: dict[int, list[dict[str, str | None]]] = {}
        support_map: dict[int, int] = {}
        if rel_ids:
            rph = ",".join("?" for _ in rel_ids)
            for hr in db.fetchall(
                f"SELECT relation_id, valid_from, valid_to FROM knowledge_relation_history "
                f"WHERE relation_id IN ({rph}) ORDER BY id ASC",
                rel_ids,
            ):
                hist_map.setdefault(int(hr["relation_id"]), []).append(
                    {"valid_from": str(hr["valid_from"]), "valid_to": str(hr["valid_to"])}
                )
            for sr in db.fetchall(
                f"SELECT relation_id, COUNT(*) AS n FROM kg_relation_frames "
                f"WHERE relation_id IN ({rph}) GROUP BY relation_id",
                rel_ids,
            ):
                support_map[int(sr["relation_id"])] = int(sr["n"])

        for rr in rel_rows:
            rid = int(rr["id"])
            vf = str(rr["valid_from"])
            vt = str(rr["valid_to"]) if rr["valid_to"] is not None else None
            intervals = [
                *hist_map.get(rid, []),
                {"valid_from": vf, "valid_to": vt},
            ]
            for iv in intervals:
                if iv["valid_from"]:
                    checkpoint_dates.add(iv["valid_from"][:10])
                if iv["valid_to"]:
                    checkpoint_dates.add(iv["valid_to"][:10])
            active_now = any(
                _interval_holds_at(str(iv["valid_from"]), iv["valid_to"], at_check)
                for iv in intervals
            )
            existed_now = any(utc_key(str(iv["valid_from"])) <= at_k for iv in intervals)
            if not include_retired and not active_now:
                continue
            edges_out.append(
                {
                    "id": rid,
                    "source_id": int(rr["source_id"]),
                    "target_id": int(rr["target_id"]),
                    "relation_type": str(rr["relation_type"]),
                    "confidence": float(rr["confidence"]),
                    "valid_from": vf,
                    "valid_to": vt,
                    "active_at_view": active_now,
                    "existed_at_view": existed_now,
                    "support_frame_count": support_map.get(rid, 0),
                    "intervals": intervals,
                }
            )

    # Optional staged pending_cognify ghost nodes/edges.
    pending_nodes: list[dict[str, Any]] = []
    pending_edges: list[dict[str, Any]] = []
    if include_pending:
        cand_rows = db.fetchall(
            f"SELECT id FROM memory_frames WHERE {scope_sql()} AND status = 'candidate'",
            s_args,
        )
        seen_p_nodes: set[str] = set()
        for cr in cand_rows:
            cid = int(cr["id"])
            pc = load_pending_cognify(db.backend, cid)
            if pc is None:
                continue
            for pe in pc.entities:
                if pe.name not in seen_p_nodes:
                    seen_p_nodes.add(pe.name)
                    pending_nodes.append(
                        {"name": pe.name, "entity_type": pe.entity_type, "frame_id": cid}
                    )
            for pr in pc.relations:
                pending_edges.append(
                    {
                        "source": pr.source,
                        "target": pr.target,
                        "relation_type": pr.relation_type,
                        "confidence": pr.confidence,
                        "frame_id": cid,
                    }
                )

    sorted_dates = sorted(d for d in checkpoint_dates if len(d) == 10)
    checkpoints = [{"date": d, "iso": f"{d}T23:59:59"} for d in sorted_dates]

    return {
        "scope": scope.as_dict(),
        "scope_generation": get_scope_generation(db.backend, scope),
        "as_of": as_of,
        "total_entities": len(ent_rows),
        "matching_entities": total_matching,
        "truncated_count": max(0, total_matching - len(selected_nodes)),
        "nodes": selected_nodes,
        "edges": edges_out,
        "pending": {"nodes": pending_nodes, "edges": pending_edges},
        "type_counts": type_counts,
        "cluster_gops": [
            {"gop_id": k, "entity_count": v}
            for k, v in sorted(cluster_counts.items(), key=lambda kv: kv[1], reverse=True)
        ],
        "checkpoints": checkpoints,
    }


def inspect_timeline(
    rt: Any,
    scope: MemoryScope,
    *,
    bucket: TimelineBucket = "week",
    preset: FilterPreset | None = None,
    gop_id: str | None = None,
    entity_id: int | None = None,
    source_ref: str | None = None,
    q: str | None = None,
) -> dict[str, Any]:
    """Return zero-filled chronological activity buckets (day | week | month)."""
    db: MindDB = rt.db
    compiled = compile_session_context(rt.store, scope=scope)
    where, params = _build_frame_where(
        scope,
        preset=preset,
        gop_id=gop_id,
        entity_id=entity_id,
        source_ref=source_ref,
        q=q,
        l0_frame_ids=list(compiled.l0_frame_ids),
    )

    rows = db.fetchall(
        "SELECT SUBSTR(REPLACE(COALESCE(m.event_time, m.created_at), ' ', 'T'), 1, 10) AS day_key, "
        "m.frame_type, m.status, m.trust, COUNT(*) AS n "
        f"FROM memory_frames m WHERE {' AND '.join(where)} "
        "GROUP BY day_key, m.frame_type, m.status, m.trust ORDER BY day_key ASC",
        params,
    )

    if not rows:
        return {
            "bucket": bucket,
            "date_min": None,
            "date_max": None,
            "total_frames": 0,
            "buckets": [],
        }

    def _bucket_bounds(day_str: str) -> tuple[str, str, str]:
        d = date.fromisoformat(day_str)
        if bucket == "day":
            return day_str, day_str, day_str
        if bucket == "month":
            first = d.replace(day=1)
            next_m = (
                first.replace(year=first.year + 1, month=1)
                if first.month == 12
                else first.replace(month=first.month + 1)
            )
            last = next_m - timedelta(days=1)
            return first.isoformat()[:7], first.isoformat(), last.isoformat()
        # ISO week (Monday -> Sunday)
        mon = d - timedelta(days=d.weekday())
        sun = mon + timedelta(days=6)
        return mon.isoformat(), mon.isoformat(), sun.isoformat()

    day_keys = [str(r["day_key"]) for r in rows if len(str(r["day_key"])) == 10]
    d_min = date.fromisoformat(min(day_keys))
    d_max = date.fromisoformat(max(day_keys))

    # Pre-seed continuous zero-filled buckets so time gaps stay visually honest.
    bucket_map: dict[str, dict[str, Any]] = {}
    cur = d_min
    while cur <= d_max:
        bkey, bfrom, bto = _bucket_bounds(cur.isoformat())
        if bkey not in bucket_map:
            bucket_map[bkey] = {
                "key": bkey,
                "date_from": bfrom,
                "date_to": bto,
                "total": 0,
                "i_count": 0,
                "p_count": 0,
                "b_count": 0,
                "superseded_count": 0,
                "candidate_count": 0,
                "quarantined_count": 0,
            }
        cur += timedelta(days=1)

    total_frames = 0
    for r in rows:
        dk = str(r["day_key"])
        if len(dk) != 10:
            continue
        bkey, _, _ = _bucket_bounds(dk)
        entry = bucket_map[bkey]
        n = int(r["n"])
        total_frames += n
        entry["total"] += n
        ft = str(r["frame_type"])
        if ft == "I":
            entry["i_count"] += n
        elif ft == "P":
            entry["p_count"] += n
        elif ft == "B":
            entry["b_count"] += n
        if str(r["status"]) == "superseded":
            entry["superseded_count"] += n
        if str(r["status"]) == "candidate":
            entry["candidate_count"] += n
        if str(r["trust"]) == "quarantined":
            entry["quarantined_count"] += n

    return {
        "bucket": bucket,
        "date_min": d_min.isoformat(),
        "date_max": d_max.isoformat(),
        "total_frames": total_frames,
        "buckets": [bucket_map[k] for k in sorted(bucket_map.keys())],
    }


def inspect_entity_backlinks(
    rt: Any,
    scope: MemoryScope,
    entity_id: int,
    *,
    as_of: str | None = None,
    limit: int = 120,
) -> dict[str, Any]:
    """Return full Obsidian-style Entity Dossier: relations, neighbors & all backlinked memories."""
    db: MindDB = rt.db
    s_args = scope.as_tuple()
    at_check = as_of or now_utc_iso()
    at_k = utc_key(at_check)
    ent = rt.kg.get_entity(entity_id, scope=scope)

    rel_rows = db.fetchall(
        f"SELECT * FROM knowledge_relations WHERE {scope_sql()} "
        "AND (source_id = ? OR target_id = ?) ORDER BY id ASC",
        (*s_args, entity_id, entity_id),
    )
    neighbor_ids: set[int] = {entity_id}
    relations_out: list[dict[str, Any]] = []
    for rr in rel_rows:
        rid = int(rr["id"])
        src_id = int(rr["source_id"])
        tgt_id = int(rr["target_id"])
        neighbor_ids.add(src_id)
        neighbor_ids.add(tgt_id)
        intervals = rt.kg.relation_intervals(rid, scope=scope)
        active = any(_interval_holds_at(vf, vt, at_check) for vf, vt in intervals)
        relations_out.append(
            {
                "id": rid,
                "source_id": src_id,
                "target_id": tgt_id,
                "relation_type": str(rr["relation_type"]),
                "confidence": float(rr["confidence"]),
                "valid_from": str(rr["valid_from"]),
                "valid_to": rr["valid_to"],
                "recorded_at": str(rr["recorded_at"]),
                "intervals": [{"valid_from": vf, "valid_to": vt} for vf, vt in intervals],
                "active_at_view": active,
            }
        )

    nph = ",".join("?" for _ in neighbor_ids)
    n_rows = db.fetchall(
        f"SELECT id, entity_type, name, valid_from, valid_to, recorded_at "
        f"FROM knowledge_entities WHERE {scope_sql()} AND id IN ({nph})",
        (*s_args, *sorted(neighbor_ids)),
    )
    neighbors = [
        {
            "id": int(r["id"]),
            "entity_type": str(r["entity_type"] or "concept"),
            "name": str(r["name"] or ""),
            "valid_from": str(r["valid_from"]),
            "valid_to": r["valid_to"],
            "recorded_at": str(r["recorded_at"]),
            "active_at_view": _interval_holds_at(
                str(r["valid_from"]),
                str(r["valid_to"]) if r["valid_to"] is not None else None,
                at_check,
            ),
        }
        for r in n_rows
    ]

    all_fids = rt.kg.frame_ids_for_entity(entity_id, scope=scope)
    fids = all_fids[: max(1, min(limit, 250))]
    frames_map = rt.store.get_frames(fids, scope=scope)
    ordered = [frames_map[fid] for fid in fids if fid in frames_map]
    ordered.sort(key=lambda f: (f.event_time or f.created_at, f.id), reverse=True)
    prov_map = _load_provenance_map(db, [f.id for f in ordered], scope)
    ent_counts = _load_entity_counts(db, [f.id for f in ordered])
    compiled = compile_session_context(rt.store, scope=scope)
    l0_ids = set(compiled.l0_frame_ids)

    frames_out = []
    for f in ordered:
        item = _serialize_frame(
            f, prov_map, entity_count=ent_counts.get(f.id, 0), in_l0=f.id in l0_ids
        )
        item["existed_at_view"] = utc_key(f.created_at) <= at_k
        frames_out.append(item)

    return {
        "entity": {
            "id": ent.id,
            "entity_type": ent.entity_type,
            "name": ent.name,
            "valid_from": ent.valid_from,
            "valid_to": ent.valid_to,
            "recorded_at": ent.recorded_at,
            "active_at_view": _interval_holds_at(ent.valid_from, ent.valid_to, at_check),
        },
        "as_of": as_of,
        "neighbors": neighbors,
        "relations": relations_out,
        "total_linked_frames": len(all_fids),
        "frames": frames_out,
    }


def inspect_source_detail(
    rt: Any,
    scope: MemoryScope,
    source_event_id: int,
) -> dict[str, Any]:
    """Return full annotated source transcript/document with every extracted memory."""
    db: MindDB = rt.db
    s_args = scope.as_tuple()
    er = db.fetchone(
        f"SELECT * FROM source_events WHERE {scope_sql()} AND id = ?",
        (*s_args, source_event_id),
    )
    if er is None:
        raise KeyError(source_event_id)

    retracted = bool(
        db.scalar(
            f"SELECT 1 FROM source_retractions WHERE {scope_sql()} AND source_ref = ?",
            (*s_args, str(er["source_ref"])),
        )
    )
    turn_rows = db.fetchall(
        f"SELECT id, turn_index, message_id, role, content, observed_at, consolidated "
        f"FROM source_event_turns WHERE {scope_sql()} AND source_event_id = ? "
        "ORDER BY turn_index ASC",
        (*s_args, source_event_id),
    )
    turns = [dict(tr) for tr in turn_rows]
    raw_payload = str(er["payload_json"] or "{}")
    redacted = raw_payload.strip() == "{}"

    prov_rows = db.fetchall(
        f"SELECT * FROM memory_provenance WHERE {scope_sql()} AND source_event_id = ? "
        "ORDER BY id ASC",
        (*s_args, source_event_id),
    )
    provenance = [ProvenanceModel.model_validate(dict(r)).model_dump() for r in prov_rows]
    prov_frame_ids = sorted({int(r["frame_id"]) for r in prov_rows})
    frames_map = rt.store.get_frames(prov_frame_ids, scope=scope) if prov_frame_ids else {}
    prov_by_frame = _load_provenance_map(db, prov_frame_ids, scope)
    ent_counts = _load_entity_counts(db, prov_frame_ids)
    frames_out = [
        _serialize_frame(frames_map[fid], prov_by_frame, entity_count=ent_counts.get(fid, 0))
        for fid in prov_frame_ids
        if fid in frames_map
    ]

    return {
        "event": {
            "id": int(er["id"]),
            "event_id": str(er["event_id"]),
            "revision": int(er["revision"]),
            "source_type": str(er["source_type"]),
            "source_ref": str(er["source_ref"]),
            "payload_hash": str(er["payload_hash"]),
            "redacted": redacted,
            "retracted": retracted,
            "created_at": str(er["created_at"]),
        },
        "turns": turns,
        "provenance": [
            {"frame_id": int(r["frame_id"]), **p}
            for r, p in zip(prov_rows, provenance, strict=True)
        ],
        "frames": frames_out,
    }


def inspect_neighborhood(
    rt: Any,
    scope: MemoryScope,
    *,
    anchor_type: AnchorType,
    anchor_id: str,
    as_of: str | None = None,
    kg_depth: int = 1,
    max_nodes: int = 60,
) -> dict[str, Any]:
    """Return a bounded, connected neighborhood around any GluoMem object."""
    db: MindDB = rt.db
    s_args = scope.as_tuple()
    cap_frames = max(6, min(max_nodes // 2, 24))

    seed_frame_ids: list[int] = []
    seed_entity_ids: list[int] = []
    seed_event_row_ids: list[int] = []

    if anchor_type == "frame":
        fid = int(anchor_id)
        anchor_frame = rt.store.get_frame(fid, scope=scope)
        seed_frame_ids.append(anchor_frame.id)
    elif anchor_type == "gop":
        rows = db.fetchall(
            f"SELECT id FROM memory_frames WHERE {scope_sql()} AND gop_id = ? "
            "ORDER BY t ASC, id ASC LIMIT ?",
            (*s_args, anchor_id, cap_frames),
        )
        seed_frame_ids.extend(int(r["id"]) for r in rows)
    elif anchor_type == "event":
        row = (
            db.fetchone(
                f"SELECT id FROM source_events WHERE {scope_sql()} AND id = ?",
                (*s_args, int(anchor_id)),
            )
            if anchor_id.isdigit()
            else db.fetchone(
                f"SELECT id FROM source_events WHERE {scope_sql()} AND event_id = ? "
                "ORDER BY revision DESC LIMIT 1",
                (*s_args, anchor_id),
            )
        )
        if row is not None:
            erid = int(row["id"])
            seed_event_row_ids.append(erid)
            p_rows = db.fetchall(
                f"SELECT DISTINCT frame_id FROM memory_provenance WHERE {scope_sql()} "
                "AND source_event_id = ? ORDER BY frame_id ASC LIMIT ?",
                (*s_args, erid, cap_frames),
            )
            seed_frame_ids.extend(int(r["frame_id"]) for r in p_rows)
    elif anchor_type == "source_ref":
        e_rows = db.fetchall(
            f"SELECT id FROM source_events WHERE {scope_sql()} AND source_ref = ? "
            "ORDER BY id DESC LIMIT 10",
            (*s_args, anchor_id),
        )
        seed_event_row_ids.extend(int(r["id"]) for r in e_rows)
        p_rows = db.fetchall(
            f"SELECT DISTINCT frame_id FROM memory_provenance WHERE {scope_sql()} "
            "AND source_ref = ? ORDER BY frame_id ASC LIMIT ?",
            (*s_args, anchor_id, cap_frames),
        )
        seed_frame_ids.extend(int(r["frame_id"]) for r in p_rows)
    elif anchor_type == "entity":
        eid = int(anchor_id)
        rt.kg.get_entity(eid, scope=scope)
        seed_entity_ids.append(eid)
        f_ids = rt.kg.frame_ids_for_entity(eid, scope=scope)
        seed_frame_ids.extend(f_ids[:cap_frames])

    frame_id_set: set[int] = set(seed_frame_ids)
    gop_ids: set[str] = set()
    initial_frames = rt.store.get_frames(list(frame_id_set), scope=scope)
    for f in initial_frames.values():
        gop_ids.add(f.gop_id)
        if f.base_frame_id is not None:
            frame_id_set.add(f.base_frame_id)
        if f.supersedes is not None:
            frame_id_set.add(f.supersedes)
        if f.superseded_by is not None:
            frame_id_set.add(f.superseded_by)
        if f.conflicts_with is not None:
            frame_id_set.add(f.conflicts_with)
        for v in version_lineage(rt.store, f.id, scope=scope):
            frame_id_set.add(v.id)

    for gop in sorted(gop_ids)[:3]:
        g_rows = db.fetchall(
            f"SELECT id FROM memory_frames WHERE {scope_sql()} AND gop_id = ? "
            "ORDER BY t ASC, id ASC LIMIT ?",
            (*s_args, gop, cap_frames),
        )
        for r in g_rows:
            if len(frame_id_set) < cap_frames:
                frame_id_set.add(int(r["id"]))

    if frame_id_set:
        ph = ",".join("?" for _ in frame_id_set)
        c_rows = db.fetchall(
            f"SELECT id FROM memory_frames WHERE {scope_sql()} AND conflicts_with IN ({ph})",
            (*s_args, *sorted(frame_id_set)),
        )
        for r in c_rows:
            if len(frame_id_set) < cap_frames + 4:
                frame_id_set.add(int(r["id"]))

    ordered_frame_ids = sorted(frame_id_set)
    frames_map = rt.store.get_frames(ordered_frame_ids, scope=scope)
    frames_list = [frames_map[fid] for fid in ordered_frame_ids if fid in frames_map]
    prov_map = _load_provenance_map(db, ordered_frame_ids, scope)
    ent_counts = _load_entity_counts(db, ordered_frame_ids)

    event_row_ids: set[int] = set(seed_event_row_ids)
    all_provenance: list[dict[str, Any]] = []
    for fid in ordered_frame_ids:
        for p in prov_map.get(fid, []):
            all_provenance.append({"frame_id": fid, **p.model_dump()})
            if p.source_event_id is not None:
                event_row_ids.add(p.source_event_id)

    retracted_refs = {
        str(r["source_ref"])
        for r in db.fetchall(
            f"SELECT source_ref FROM source_retractions WHERE {scope_sql()}", s_args
        )
    }

    source_events: list[dict[str, Any]] = []
    if event_row_ids:
        eph = ",".join("?" for _ in event_row_ids)
        e_rows = db.fetchall(
            f"SELECT * FROM source_events WHERE {scope_sql()} AND id IN ({eph}) ORDER BY id ASC",
            (*s_args, *sorted(event_row_ids)),
        )
        for er in e_rows:
            erid = int(er["id"])
            turn_rows = db.fetchall(
                f"SELECT id, turn_index, message_id, role, content, observed_at, consolidated "
                f"FROM source_event_turns WHERE {scope_sql()} AND source_event_id = ? "
                "ORDER BY turn_index ASC",
                (*s_args, erid),
            )
            turns = [dict(tr) for tr in turn_rows]
            raw_payload = str(er["payload_json"] or "{}")
            redacted = raw_payload.strip() == "{}"
            if not turns and not redacted:
                try:
                    parsed = json.loads(raw_payload)
                    for idx, msg in enumerate(parsed.get("messages", [])):
                        turns.append(
                            {
                                "id": -(idx + 1),
                                "turn_index": idx,
                                "message_id": msg.get("message_id"),
                                "role": msg.get("role", "user"),
                                "content": msg.get("content", ""),
                                "observed_at": msg.get("timestamp"),
                                "consolidated": 1,
                            }
                        )
                    if not turns and parsed.get("content"):
                        turns.append(
                            {
                                "id": -1,
                                "turn_index": 0,
                                "message_id": None,
                                "role": "user",
                                "content": str(parsed["content"]),
                                "observed_at": parsed.get("event_time"),
                                "consolidated": 1,
                            }
                        )
                except (json.JSONDecodeError, TypeError):
                    pass
            source_events.append(
                {
                    "id": erid,
                    "event_id": str(er["event_id"]),
                    "revision": int(er["revision"]),
                    "source_type": str(er["source_type"]),
                    "source_ref": str(er["source_ref"]),
                    "payload_hash": str(er["payload_hash"]),
                    "redacted": redacted,
                    "retracted": str(er["source_ref"]) in retracted_refs,
                    "created_at": str(er["created_at"]),
                    "turns": turns,
                }
            )

    lineage_rows: list[dict[str, Any]] = []
    index_states: dict[int, dict[str, Any]] = {}
    chunks_by_frame: dict[int, list[dict[str, Any]]] = {}
    pending_cognify: list[dict[str, Any]] = []
    tombstones: list[dict[str, Any]] = []

    if ordered_frame_ids:
        ph = ",".join("?" for _ in ordered_frame_ids)
        l_rows = db.fetchall(
            f"SELECT * FROM memory_frame_lineage WHERE derived_frame_id IN ({ph}) "
            f"OR source_frame_id IN ({ph}) ORDER BY id ASC",
            (*ordered_frame_ids, *ordered_frame_ids),
        )
        lineage_rows = [dict(r) for r in l_rows]

        c_rows = db.fetchall(
            f"SELECT id, frame_id, chunk_idx, char_start, char_end, LENGTH(content) AS chars "
            f"FROM memory_frame_chunks WHERE frame_id IN ({ph}) ORDER BY frame_id, chunk_idx ASC",
            ordered_frame_ids,
        )
        for cr in c_rows:
            chunks_by_frame.setdefault(int(cr["frame_id"]), []).append(dict(cr))

        t_rows = db.fetchall(
            "SELECT t.id, t.frame_id, t.reason, t.content_hash, t.source_ref, t.created_at, "
            "k.suppression_key FROM memory_tombstones t "
            "LEFT JOIN memory_tombstone_keys k ON k.tombstone_id = t.id "
            f"WHERE {scope_sql('t')} AND t.frame_id IN ({ph})",
            (*s_args, *ordered_frame_ids),
        )
        tombstones = [
            {
                "id": int(r["id"]),
                "frame_id": r["frame_id"],
                "reason": str(r["reason"]),
                "content_hash": str(r["content_hash"]),
                "suppression_key_prefix": (
                    str(r["suppression_key"])[:16] if r["suppression_key"] else None
                ),
                "source_ref": r["source_ref"],
                "created_at": str(r["created_at"]),
            }
            for r in t_rows
        ]

    for f in frames_list:
        st = rt.store.index_state(f.id, scope=scope)
        index_states[f.id] = {**asdict(st), "ready": st.ready}
        if f.status == "candidate":
            pc = load_pending_cognify(db.backend, f.id)
            if pc is not None:
                pending_cognify.append({"frame_id": f.id, **pc.model_dump()})

    entity_ids: set[int] = set(seed_entity_ids)
    entity_frame_links: list[dict[str, int]] = []
    relation_frame_links: list[dict[str, int]] = []
    if ordered_frame_ids:
        ph = ",".join("?" for _ in ordered_frame_ids)
        ef_rows = db.fetchall(
            f"SELECT entity_id, frame_id FROM kg_entity_frames WHERE frame_id IN ({ph})",
            ordered_frame_ids,
        )
        for r in ef_rows:
            eid = int(r["entity_id"])
            entity_ids.add(eid)
            entity_frame_links.append({"entity_id": eid, "frame_id": int(r["frame_id"])})

        rf_rows = db.fetchall(
            f"SELECT relation_id, frame_id FROM kg_relation_frames WHERE frame_id IN ({ph})",
            ordered_frame_ids,
        )
        for r in rf_rows:
            relation_frame_links.append(
                {"relation_id": int(r["relation_id"]), "frame_id": int(r["frame_id"])}
            )

    relations_by_id: dict[int, dict[str, Any]] = {}
    if entity_ids:
        frontier = sorted(entity_ids)[:16]
        for _ in range(max(1, min(kg_depth, 2))):
            if not frontier:
                break
            eph = ",".join("?" for _ in frontier)
            r_rows = db.fetchall(
                f"SELECT * FROM knowledge_relations WHERE {scope_sql()} "
                f"AND (source_id IN ({eph}) OR target_id IN ({eph})) ORDER BY id ASC LIMIT 40",
                (*s_args, *frontier, *frontier),
            )
            next_frontier: list[int] = []
            for rr in r_rows:
                rid = int(rr["id"])
                src_id = int(rr["source_id"])
                tgt_id = int(rr["target_id"])
                if rid not in relations_by_id:
                    intervals = rt.kg.relation_intervals(rid, scope=scope)
                    at_check = as_of or now_utc_iso()
                    is_active = any(_interval_holds_at(vf, vt, at_check) for vf, vt in intervals)
                    relations_by_id[rid] = {
                        "id": rid,
                        "source_id": src_id,
                        "target_id": tgt_id,
                        "relation_type": str(rr["relation_type"]),
                        "confidence": float(rr["confidence"]),
                        "valid_from": str(rr["valid_from"]),
                        "valid_to": rr["valid_to"],
                        "recorded_at": str(rr["recorded_at"]),
                        "intervals": [{"valid_from": vf, "valid_to": vt} for vf, vt in intervals],
                        "active_at_view": is_active,
                    }
                for nid in (src_id, tgt_id):
                    if nid not in entity_ids and len(entity_ids) < 20:
                        entity_ids.add(nid)
                        next_frontier.append(nid)
            frontier = next_frontier

    entities_list: list[dict[str, Any]] = []
    if entity_ids:
        eph = ",".join("?" for _ in entity_ids)
        ent_rows = db.fetchall(
            f"SELECT * FROM knowledge_entities WHERE {scope_sql()} AND id IN ({eph}) "
            "ORDER BY id ASC",
            (*s_args, *sorted(entity_ids)),
        )
        at_check = as_of or now_utc_iso()
        for er in ent_rows:
            entities_list.append(
                {
                    "id": int(er["id"]),
                    "entity_type": str(er["entity_type"] or "concept"),
                    "name": str(er["name"] or ""),
                    "valid_from": str(er["valid_from"]),
                    "valid_to": er["valid_to"],
                    "recorded_at": str(er["recorded_at"]),
                    "active_at_view": _interval_holds_at(
                        str(er["valid_from"]),
                        str(er["valid_to"]) if er["valid_to"] is not None else None,
                        at_check,
                    ),
                }
            )

    present_eids = {e["id"] for e in entities_list}
    relations_list = [
        rel
        for rel in relations_by_id.values()
        if rel["source_id"] in present_eids and rel["target_id"] in present_eids
    ]

    wm_row = db.fetchone(
        f"SELECT session_key FROM working_memory_states WHERE {scope_sql()} "
        "AND status = 'active' ORDER BY updated_at DESC LIMIT 1",
        s_args,
    )
    compiled = compile_session_context(
        rt.store,
        scope=scope,
        session_key=str(wm_row["session_key"]) if wm_row is not None else None,
    )

    sessions_list: list[dict[str, Any]] = []
    if gop_ids:
        gph = ",".join("?" for _ in gop_ids)
        s_rows = db.fetchall(
            f"SELECT * FROM sessions WHERE {scope_sql()} AND gop_id IN ({gph})",
            (*s_args, *sorted(gop_ids)),
        )
        sessions_list = [dict(r) for r in s_rows]

    serialized_frames = []
    at_key = utc_key(as_of) if as_of else None
    for f in frames_list:
        item = _serialize_frame(
            f,
            prov_map,
            entity_count=ent_counts.get(f.id, 0),
            in_l0=f.id in compiled.l0_frame_ids,
            in_l1_procedure=f.id in compiled.l1_procedure_ids,
        )
        item["existed_at_view"] = utc_key(f.created_at) <= at_key if at_key is not None else True
        serialized_frames.append(item)

    return {
        "anchor": {"type": anchor_type, "id": anchor_id},
        "scope": scope.as_dict(),
        "scope_generation": get_scope_generation(db.backend, scope),
        "as_of": as_of,
        "evidence": {
            "source_events": source_events,
            "provenance": all_provenance,
        },
        "frames": {
            "items": serialized_frames,
            "sessions": sessions_list,
            "lineage": lineage_rows,
            "index_states": {str(k): v for k, v in index_states.items()},
            "chunks": {str(k): v for k, v in chunks_by_frame.items()},
            "tombstones": tombstones,
        },
        "kg": {
            "entities": entities_list,
            "relations": relations_list,
            "entity_frame_links": entity_frame_links,
            "relation_frame_links": relation_frame_links,
            "pending_cognify": pending_cognify,
        },
        "context": {
            "l0_tokens": compiled.l0_tokens,
            "l1_tokens": compiled.l1_tokens,
            "working_tokens": compiled.working_tokens,
            "l0_frame_ids": list(compiled.l0_frame_ids),
            "l1_session_ids": list(compiled.l1_session_ids),
            "l1_procedure_ids": list(compiled.l1_procedure_ids),
            "prefix_sha256": compiled.prefix_sha256,
            "l0_text": compiled.l0_text,
            "l1_text": compiled.l1_text,
            "working_text": compiled.working_text,
        },
    }


def inspect_recall_trace(
    rt: Any,
    scope: MemoryScope,
    cfg: AppConfig,
    req: RecallTraceRequest,
) -> dict[str, Any]:
    """Run HybridSearch with full mathematically honest signal & abstention trace."""
    if req.profile not in cfg.scoring.profiles:
        raise ValueError(f"Unknown scoring profile: {req.profile}")
    started = time.perf_counter()
    weights = cfg.scoring.profiles[req.profile].weights
    eff_now = parse_utc(req.now_iso) if req.now_iso else rt.search._clock()

    pool = rt.search.candidates(
        req.query,
        scope=scope,
        now=eff_now,
        limit=req.k,
        since=req.since,
        until=req.until,
        profile=req.profile,
        kinds=req.kinds,
    )

    scored_rows: list[tuple[SearchHit, dict[str, Any]]] = []
    for row in pool.rows:
        if row.fts_rank is None and row.vec_rank is None and row.kg_rank is not None:
            rrf_score = 1.0 / (cfg.search.rrf_k + row.kg_rank)
        else:
            rrf_score = float(rrf(row.fts_rank, row.vec_rank, cfg.search.rrf_k))
        if row.source_rank is not None:
            rrf_score += 1.0 / (cfg.search.rrf_k + row.source_rank)

        sig_t = float(temporal(row.days_since_created, cfg.scoring))
        sig_p = float(popularity(row.access_count, cfg.scoring))
        sig_c = float(contextual(row.bfs_distance, cfg.scoring))
        sig_i = float(importance(row.importance_level, cfg.scoring))
        rel_score = float(
            relevance(
                days_since_created=row.days_since_created,
                access_count=row.access_count,
                bfs_distance=row.bfs_distance,
                importance_level=row.importance_level,
                scoring=cfg.scoring,
                weights=weights,
            )
        )
        fused = rrf_score * rel_score
        hit = SearchHit(
            frame=row.frame,
            rrf=rrf_score,
            relevance=rel_score,
            final=fused,
            fusion=fused,
        )
        breakdown = {
            "fts_rank": row.fts_rank,
            "vec_rank": row.vec_rank,
            "kg_rank": row.kg_rank,
            "source_rank": row.source_rank,
            "days_since_created": round(row.days_since_created, 2),
            "access_count": row.access_count,
            "bfs_distance": row.bfs_distance,
            "importance_level": row.importance_level,
            "signals": {
                "temporal": round(sig_t, 4),
                "popularity": round(sig_p, 4),
                "contextual": round(sig_c, 4),
                "importance": round(sig_i, 4),
            },
            "weights": {
                "temporal": weights.temporal,
                "popularity": weights.popularity,
                "contextual": weights.contextual,
                "importance": weights.importance,
            },
            "rrf_k": cfg.search.rrf_k,
            "rrf": round(rrf_score, 6),
            "relevance": round(rel_score, 4),
            "fusion": round(fused, 6),
        }
        scored_rows.append((hit, breakdown))

    scored_rows.sort(key=lambda pair: (pair[0].final, -pair[0].frame.id), reverse=True)
    hits_only = [pair[0] for pair in scored_rows]
    breakdown_by_id = {pair[0].frame.id: pair[1] for pair in scored_rows}

    if cfg.search.rerank.enabled and rt.search._reranker is not None and hits_only:
        hits_only = rt.search._rerank_pool(req.query, hits_only)

    decision = rt.search._abstention(hits_only, req.profile)
    threshold = float(decision.threshold)
    score_field = decision.score

    admitted_ids: set[int] = set()
    budget_cut_ids: set[int] = set()
    used_tokens = 0
    if not decision.abstained:
        for h in hits_only:
            if len(admitted_ids) >= req.k:
                break
            toks = estimate_tokens(h.frame.indexable_text)
            if req.token_budget is not None and used_tokens + toks > req.token_budget:
                budget_cut_ids.add(h.frame.id)
                continue
            admitted_ids.add(h.frame.id)
            used_tokens += toks

    top_slice = hits_only[: max(req.k + 5, 15)]
    prov_map = _load_provenance_map(rt.db, [h.frame.id for h in top_slice], scope)
    ent_counts = _load_entity_counts(rt.db, [h.frame.id for h in top_slice])
    compiled = compile_session_context(rt.store, scope=scope)

    candidates_out: list[dict[str, Any]] = []
    for idx, h in enumerate(top_slice):
        bd = breakdown_by_id[h.frame.id]
        bd["rerank"] = round(h.rerank, 6) if h.rerank is not None else None
        bd["final"] = round(h.final, 6)
        decision_val = h.rerank if score_field == "rerank" and h.rerank is not None else h.fusion
        if decision.abstained or (decision.enabled and decision_val < threshold):
            outcome = "below_threshold"
        elif h.frame.id in admitted_ids:
            outcome = "returned"
        elif h.frame.id in budget_cut_ids:
            outcome = "budget_cutoff"
        else:
            outcome = "limit_cutoff"

        frame_dict = _serialize_frame(
            h.frame,
            prov_map,
            entity_count=ent_counts.get(h.frame.id, 0),
            in_l0=h.frame.id in compiled.l0_frame_ids,
            in_l1_procedure=h.frame.id in compiled.l1_procedure_ids,
        )
        candidates_out.append(
            {
                "rank": idx + 1,
                "outcome": outcome,
                "frame": frame_dict,
                "scoring": bd,
            }
        )

    return {
        "query": req.query,
        "profile": req.profile,
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "lane_fetch": pool.lane_fetch,
        "kg_lane_errors": pool.kg_lane_errors,
        "total_candidates": len(hits_only),
        "abstained": decision.abstained,
        "abstention": decision.as_dict(),
        "candidates": candidates_out,
        "context": {
            "l0_tokens": compiled.l0_tokens,
            "l1_tokens": compiled.l1_tokens,
            "working_tokens": compiled.working_tokens,
            "l0_frame_ids": list(compiled.l0_frame_ids),
            "l1_session_ids": list(compiled.l1_session_ids),
            "l1_procedure_ids": list(compiled.l1_procedure_ids),
            "prefix_sha256": compiled.prefix_sha256,
            "l0_text": compiled.l0_text,
            "l1_text": compiled.l1_text,
            "working_text": compiled.working_text,
        },
    }


def inspect_blast_radius(
    rt: Any,
    scope: MemoryScope,
    req: BlastRadiusRequest,
) -> dict[str, Any]:
    """Read-only dry-run simulation of forget / retract / review mutations."""
    db: MindDB = rt.db
    s_args = scope.as_tuple()
    now_k = utc_key(now_utc_iso())

    affected_frames: list[Frame] = []
    retained_frame_ids: list[int] = []

    if req.action in ("forget", "forget_version"):
        if req.frame_id is None:
            raise ValueError("frame_id is required for forget blast-radius preview")
        affected_frames = _forget_chain(
            rt.store,
            req.frame_id,
            scope,
            version_only=(req.action == "forget_version"),
        )
    elif req.action == "retract_source":
        if not req.source_ref:
            raise ValueError("source_ref is required for retract_source blast-radius preview")
        p_rows = db.fetchall(
            f"SELECT DISTINCT frame_id FROM memory_provenance WHERE {scope_sql()} "
            "AND source_ref = ?",
            (*s_args, req.source_ref),
        )
        cand_ids = [int(r["frame_id"]) for r in p_rows]
        for fid in cand_ids:
            other = db.scalar(
                f"SELECT COUNT(*) FROM memory_provenance WHERE {scope_sql()} "
                "AND frame_id = ? AND source_ref != ?",
                (*s_args, fid, req.source_ref),
            )
            if int(other or 0) > 0:
                retained_frame_ids.append(fid)
            else:
                try:
                    affected_frames.extend(_forget_chain(rt.store, fid, scope))
                except KeyError:
                    pass
    elif req.action in ("review_accept", "review_dismiss"):
        if req.frame_id is None:
            raise ValueError("frame_id is required for review blast-radius preview")
        frame = rt.store.get_frame(req.frame_id, scope=scope)
        affected_frames = [frame]
        if req.action == "review_accept" and frame.conflicts_with is not None:
            try:
                affected_frames.append(rt.store.get_frame(frame.conflicts_with, scope=scope))
            except KeyError:
                pass

    unique_frames = {f.id: f for f in affected_frames}
    frame_ids = sorted(unique_frames.keys())

    orphan_entities: list[dict[str, Any]] = []
    retired_relations: list[dict[str, Any]] = []
    if frame_ids and req.action in ("forget", "forget_version", "retract_source"):
        ph = ",".join("?" for _ in frame_ids)
        e_rows = db.fetchall(
            "SELECT DISTINCT e.id, e.name, e.entity_type FROM kg_entity_frames ef "
            "JOIN knowledge_entities e ON e.id = ef.entity_id "
            f"WHERE ef.frame_id IN ({ph}) AND {scope_sql('e')} "
            "AND NOT EXISTS ("
            "  SELECT 1 FROM kg_entity_frames ef2 JOIN memory_frames m ON m.id = ef2.frame_id "
            f"  WHERE ef2.entity_id = e.id AND m.id NOT IN ({ph}) "
            f"  AND {scope_sql('m')} AND {eligible_sql('m')}"
            ")",
            (*frame_ids, *s_args, *frame_ids, *s_args, now_k),
        )
        orphan_entities = [dict(r) for r in e_rows]

        r_rows = db.fetchall(
            "SELECT DISTINCT r.id, r.relation_type, r.source_id, r.target_id "
            "FROM kg_relation_frames rf "
            "JOIN knowledge_relations r ON r.id = rf.relation_id "
            f"WHERE rf.frame_id IN ({ph}) AND {scope_sql('r')} "
            "AND NOT EXISTS ("
            "  SELECT 1 FROM kg_relation_frames rf2 JOIN memory_frames m ON m.id = rf2.frame_id "
            f"  WHERE rf2.relation_id = r.id AND m.id NOT IN ({ph}) "
            f"  AND {scope_sql('m')} AND {eligible_sql('m')}"
            ")",
            (*frame_ids, *s_args, *frame_ids, *s_args, now_k),
        )
        retired_relations = [dict(r) for r in r_rows]

    pending_promoted = 0
    if req.action == "review_accept" and req.frame_id is not None:
        pc = load_pending_cognify(db.backend, req.frame_id)
        if pc is not None:
            pending_promoted = len(pc.entities) + len(pc.relations)

    return {
        "action": req.action,
        "scope_generation_current": get_scope_generation(db.backend, scope),
        "affected_frames": [
            {
                "id": f.id,
                "frame_type": f.frame_type,
                "status": f.status,
                "display_text": f.indexable_text,
            }
            for f in (unique_frames[fid] for fid in frame_ids)
        ],
        "retained_frame_ids": sorted(set(retained_frame_ids)),
        "orphaned_kg_entities": orphan_entities,
        "retired_kg_relations": retired_relations,
        "pending_kg_promoted": pending_promoted,
        "writes_suppression_key": req.action
        in ("forget", "forget_version", "retract_source", "review_dismiss"),
    }


def mount_inspect_routes(
    app: FastAPI,
    *,
    require_scope: Callable[..., MemoryScope],
    runtime: Callable[[], Iterator[Any]],
    cfg: AppConfig,
) -> None:
    """Mount all scoped ``/v1/inspect/*`` read & behavioral trace endpoints."""

    @app.get("/v1/inspect/scopes")
    def list_scopes_endpoint(
        _scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
    ) -> dict[str, Any]:
        return {"scopes": inspect_scopes(rt.db)}

    @app.get("/v1/inspect/overview")
    def overview_endpoint(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
    ) -> dict[str, Any]:
        return inspect_overview(rt, scope, cfg)

    @app.get("/v1/inspect/streams/{stream}")
    def stream_endpoint(
        stream: StreamName,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
        preset: FilterPreset | None = None,
        status: str | None = None,
        kind: str | None = None,
        trust: str | None = None,
        gop_id: Annotated[str | None, Query(max_length=256)] = None,
        entity_id: Annotated[int | None, Query(ge=1)] = None,
        source_ref: Annotated[str | None, Query(max_length=1024)] = None,
        source_type: Annotated[str | None, Query(max_length=64)] = None,
        date_from: Annotated[str | None, Query(max_length=32)] = None,
        date_to: Annotated[str | None, Query(max_length=32)] = None,
        sort: SortOption = "recent",
        group_by: GroupByOption | None = None,
        q: Annotated[str | None, Query(max_length=256)] = None,
        limit: Annotated[int, Query(ge=1, le=250)] = 50,
        cursor: Annotated[int, Query(ge=0)] = 0,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        return inspect_stream(
            rt,
            scope,
            stream,
            preset=preset,
            status=status,
            kind=kind,
            trust=trust,
            gop_id=gop_id,
            entity_id=entity_id,
            source_ref=source_ref,
            source_type=source_type,
            date_from=date_from,
            date_to=date_to,
            sort=sort,
            group_by=group_by,
            q=q,
            limit=limit,
            cursor=cursor,
            offset=offset,
        )

    @app.get("/v1/inspect/graph")
    def graph_endpoint(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
        as_of: Annotated[str | None, Query(max_length=64)] = None,
        entity_types: Annotated[str | None, Query(max_length=256)] = None,
        gop_id: Annotated[str | None, Query(max_length=256)] = None,
        q: Annotated[str | None, Query(max_length=256)] = None,
        anchor_entity_id: Annotated[int | None, Query(ge=1)] = None,
        anchor_frame_id: Annotated[int | None, Query(ge=1)] = None,
        include_retired: bool = True,
        include_pending: bool = True,
        limit: Annotated[int, Query(ge=10, le=300)] = 80,
    ) -> dict[str, Any]:
        if as_of is not None:
            parse_utc(as_of)
        parsed_types = (
            [t.strip() for t in entity_types.split(",") if t.strip()] if entity_types else None
        )
        return inspect_graph(
            rt,
            scope,
            as_of=as_of,
            entity_types=parsed_types,
            gop_id=gop_id,
            q=q,
            anchor_entity_id=anchor_entity_id,
            anchor_frame_id=anchor_frame_id,
            include_retired=include_retired,
            include_pending=include_pending,
            limit=limit,
        )

    @app.get("/v1/inspect/timeline")
    def timeline_endpoint(
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
        bucket: TimelineBucket = "week",
        preset: FilterPreset | None = None,
        gop_id: Annotated[str | None, Query(max_length=256)] = None,
        entity_id: Annotated[int | None, Query(ge=1)] = None,
        source_ref: Annotated[str | None, Query(max_length=1024)] = None,
        q: Annotated[str | None, Query(max_length=256)] = None,
    ) -> dict[str, Any]:
        return inspect_timeline(
            rt,
            scope,
            bucket=bucket,
            preset=preset,
            gop_id=gop_id,
            entity_id=entity_id,
            source_ref=source_ref,
            q=q,
        )

    @app.get("/v1/inspect/entities/{entity_id}/backlinks")
    def entity_backlinks_endpoint(
        entity_id: int,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
        as_of: Annotated[str | None, Query(max_length=64)] = None,
        limit: Annotated[int, Query(ge=1, le=250)] = 120,
    ) -> dict[str, Any]:
        if as_of is not None:
            parse_utc(as_of)
        return inspect_entity_backlinks(rt, scope, entity_id, as_of=as_of, limit=limit)

    @app.get("/v1/inspect/sources/{source_event_id}")
    def source_detail_endpoint(
        source_event_id: int,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
    ) -> dict[str, Any]:
        return inspect_source_detail(rt, scope, source_event_id)

    @app.get("/v1/inspect/neighborhood")
    def neighborhood_endpoint(
        anchor_type: AnchorType,
        anchor_id: Annotated[str, Query(min_length=1, max_length=1024)],
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
        as_of: Annotated[str | None, Query(max_length=64)] = None,
        kg_depth: Annotated[int, Query(ge=1, le=2)] = 1,
        max_nodes: Annotated[int, Query(ge=10, le=120)] = 60,
    ) -> dict[str, Any]:
        if as_of is not None:
            parse_utc(as_of)
        return inspect_neighborhood(
            rt,
            scope,
            anchor_type=anchor_type,
            anchor_id=anchor_id,
            as_of=as_of,
            kg_depth=kg_depth,
            max_nodes=max_nodes,
        )

    @app.post("/v1/inspect/recall:trace")
    def recall_trace_endpoint(
        req: RecallTraceRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
    ) -> dict[str, Any]:
        return inspect_recall_trace(rt, scope, cfg, req)

    @app.post("/v1/inspect/blast-radius")
    def blast_radius_endpoint(
        req: BlastRadiusRequest,
        scope: Annotated[MemoryScope, Depends(require_scope)],
        rt: Annotated[Any, Depends(runtime)],
    ) -> dict[str, Any]:
        return inspect_blast_radius(rt, scope, req)
