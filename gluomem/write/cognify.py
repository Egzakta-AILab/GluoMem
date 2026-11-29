"""Resolve extracted entities and relations into the knowledge graph."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from gluomem.kg.normalizer import is_functional_predicate, predicate_family
from gluomem.llm.outputs import CognifyResult
from gluomem.storage.scope import MemoryScope
from gluomem.timeutil import utc_key

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from gluomem.config.app_config import AppConfig, KgConfig
    from gluomem.kg.graph import KnowledgeGraph, Relation
    from gluomem.llm.outputs import Extractors, KGEntity
    from gluomem.storage.backend import DatabaseBackend


_UNTYPED = "unknown"


def _is_integrity_error(exc: Exception) -> bool:
    return isinstance(exc, sqlite3.IntegrityError) or type(exc).__name__ in (
        "IntegrityError",
        "UniqueViolation",
    )


@dataclass
class ResolvedGraph:
    """IDs of the entities and relations a cognify pass resolved or created."""

    entity_ids: list[int] = field(default_factory=list)
    relation_ids: list[int] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)


def _allow_set(cfg: AppConfig) -> frozenset[str]:
    return frozenset(t.strip().lower() for t in cfg.kg.entity_type_allowlist)


def _resolve_entity(
    candidate: KGEntity,
    *,
    kg: KnowledgeGraph,
    cfg: AppConfig,
    valid_from: str | None = None,
    scope: MemoryScope | None = None,
) -> int | None:
    """Resolve one entity candidate to a valid KG entity ID (create if new)."""
    entity_type = candidate.entity_type
    if cfg.kg.entity_type_mode != "off":
        if entity_type.strip().lower() not in _allow_set(cfg):
            if cfg.kg.entity_type_mode == "drop":
                return None
            entity_type = cfg.kg.retype_to
    existing = kg.find_valid_entities(candidate.name, cfg.kg, entity_type=entity_type, scope=scope)
    if existing:
        return existing[0].id
    created = kg.create_entity(
        entity_type,
        candidate.name,
        properties=dict(candidate.properties) or None,
        valid_from=valid_from,
        scope=scope,
    )
    return created.id


def _resolve_endpoint(
    name: str,
    *,
    kg: KnowledgeGraph,
    cfg: AppConfig,
    valid_from: str | None = None,
    scope: MemoryScope | None = None,
) -> int | None:
    """Resolve a relation endpoint by name regardless of type (create untyped)."""
    existing = kg.find_valid_entities(name, cfg.kg, scope=scope)
    if existing:
        return existing[0].id
    if cfg.kg.entity_type_mode == "drop":
        return None
    return kg.create_entity(_UNTYPED, name, valid_from=valid_from, scope=scope).id


def cognify_text(
    text: str,
    *,
    facade: Extractors,
    kg: KnowledgeGraph,
    cfg: AppConfig,
    valid_from: str | None = None,
    scope: MemoryScope | None = None,
) -> ResolvedGraph:
    """Extract and resolve entities and relations from ``text`` into the KG."""
    if not cfg.write.cognify.enabled:
        return ResolvedGraph()
    return resolve_cognify_result(
        facade.cognify(text), kg=kg, cfg=cfg, valid_from=valid_from, scope=scope
    )


def cognify_texts(
    texts: Sequence[str],
    *,
    facade: Extractors,
    kg: KnowledgeGraph,
    cfg: AppConfig,
    valid_from_list: Sequence[str | None],
    max_workers: int,
    scope: MemoryScope | None = None,
) -> list[ResolvedGraph | Exception]:
    """Batch cognify: LLM calls fan out; KG resolution stays sequential."""
    if not cfg.write.cognify.enabled:
        return [ResolvedGraph() for _ in texts]

    def call(text: str) -> Callable[[], CognifyResult]:
        return lambda: facade.cognify(text)

    thunks = [(str(i), call(text)) for i, text in enumerate(texts)]
    raw: list[CognifyResult | Exception] = []
    if max_workers <= 1 or len(thunks) <= 1:
        for _, thunk in thunks:
            try:
                raw.append(thunk())
            except Exception as exc:  # noqa: BLE001
                raw.append(exc)
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(thunks))) as pool:
            futures = [pool.submit(thunk) for _, thunk in thunks]
            for future in futures:
                try:
                    raw.append(future.result())
                except Exception as exc:  # noqa: BLE001
                    raw.append(exc)

    out: list[ResolvedGraph | Exception] = []
    for result, valid_from in zip(raw, valid_from_list, strict=True):
        if isinstance(result, Exception):
            out.append(result)
            continue
        out.append(
            resolve_cognify_result(result, kg=kg, cfg=cfg, valid_from=valid_from, scope=scope)
        )
    return out


def resolve_cognify_result(
    result: CognifyResult,
    *,
    kg: KnowledgeGraph,
    cfg: AppConfig,
    valid_from: str | None = None,
    scope: MemoryScope | None = None,
) -> ResolvedGraph:
    """Resolve one extraction result into KG IDs (single-threaded DB phase)."""
    entity_ids: list[int] = []
    name_to_id: dict[str, int] = {}
    for candidate in result.entities:
        eid = _resolve_entity(candidate, kg=kg, cfg=cfg, valid_from=valid_from, scope=scope)
        if eid is None:
            continue
        if eid not in entity_ids:
            entity_ids.append(eid)
        name_to_id.setdefault(candidate.name, eid)
        name_to_id.setdefault(candidate.name.lower(), eid)

    relation_ids: list[int] = []
    relations: list[Relation] = []
    for rel in result.relations:
        source_id = name_to_id.get(rel.source) or name_to_id.get(rel.source.lower())
        if source_id is None:
            source_id = _resolve_endpoint(
                rel.source, kg=kg, cfg=cfg, valid_from=valid_from, scope=scope
            )
            if source_id is not None:
                name_to_id[rel.source] = source_id
                name_to_id[rel.source.lower()] = source_id
        target_id = name_to_id.get(rel.target) or name_to_id.get(rel.target.lower())
        if target_id is None:
            target_id = _resolve_endpoint(
                rel.target, kg=kg, cfg=cfg, valid_from=valid_from, scope=scope
            )
            if target_id is not None:
                name_to_id[rel.target] = target_id
                name_to_id[rel.target.lower()] = target_id
        if source_id is None or target_id is None:
            continue
        try:
            created = kg.create_relation(
                source_id,
                target_id,
                rel.relation_type,
                confidence=rel.confidence,
                valid_from=valid_from,
                scope=scope,
            )
        except Exception as exc:
            if not _is_integrity_error(exc):
                raise
            existing = [
                r
                for r in kg.find_valid_relations(source_id, rel.relation_type, scope=scope)
                if r.target_id == target_id
            ]
            if existing:
                created = existing[0]
            else:
                retired_row = kg.find_relation_by_triple(
                    source_id, target_id, rel.relation_type, scope=scope
                )
                if retired_row is None:
                    raise
                created = kg.reopen_relation(retired_row.id, valid_from=valid_from, scope=scope)
        if created.id not in relation_ids:
            relation_ids.append(created.id)
            relations.append(created)

    return ResolvedGraph(entity_ids=entity_ids, relation_ids=relation_ids, relations=relations)


def retire_conflicting_relations(
    new_relations: list[Relation],
    *,
    kg: KnowledgeGraph,
    kg_cfg: KgConfig | None = None,
    scope: MemoryScope | None = None,
) -> list[int]:
    """Functional-edge invalidation for ``(s, rtype, t_old != t_new)`` ordered by valid time."""
    retired: list[int] = []
    for rel in new_relations:
        if (
            kg_cfg is not None
            and kg_cfg.retire_mode == "functional_only"
            and not is_functional_predicate(rel.relation_type, kg_cfg)
        ):
            continue
        if kg_cfg is not None:
            rtypes = predicate_family(rel.relation_type, kg_cfg)
        else:
            rtypes = (rel.relation_type,)
        for rtype in rtypes:
            for existing in kg.find_valid_relations(rel.source_id, rtype, scope=scope):
                if (
                    existing.id == rel.id
                    or existing.target_id == rel.target_id
                    or existing.id in retired
                    or rel.id in retired
                ):
                    continue
                if utc_key(rel.valid_from) >= utc_key(existing.valid_from):
                    kg.retire_relation(existing.id, valid_to=rel.valid_from, scope=scope)
                    retired.append(existing.id)
                else:
                    kg.retire_relation(rel.id, valid_to=existing.valid_from, scope=scope)
                    retired.append(rel.id)
    return retired


def link_and_retire_resolved(
    resolved: ResolvedGraph,
    frame_id: int,
    *,
    kg: KnowledgeGraph,
    cfg: AppConfig,
    scope: MemoryScope | None = None,
) -> list[int]:
    """Link resolved entities and relations to ``frame_id`` and retire conflicting edges."""
    for eid in resolved.entity_ids:
        kg.link_entity_frame(eid, frame_id, scope=scope)
    for rid in resolved.relation_ids:
        kg.link_relation_frame(rid, frame_id, scope=scope)
    return retire_conflicting_relations(resolved.relations, kg=kg, kg_cfg=cfg.kg, scope=scope)


def _pending_cognify_key(frame_id: int) -> str:
    return f"pending_cognify:{int(frame_id)}"


def store_pending_cognify(backend: DatabaseBackend, frame_id: int, result: CognifyResult) -> None:
    """Persist serialized ``CognifyResult`` for a candidate frame in ``meta``."""
    backend.execute(
        "INSERT INTO meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = EXCLUDED.value",
        (_pending_cognify_key(frame_id), result.model_dump_json()),
    )


def load_pending_cognify(backend: DatabaseBackend, frame_id: int) -> CognifyResult | None:
    """Read any pending ``CognifyResult`` stored for ``frame_id`` without deleting it."""
    raw = backend.scalar(
        "SELECT value FROM meta WHERE key = ?",
        (_pending_cognify_key(frame_id),),
    )
    if raw is None:
        return None
    return CognifyResult.model_validate_json(str(raw))


def delete_pending_cognify_for_frames(backend: DatabaseBackend, frame_ids: Sequence[int]) -> None:
    """Delete pending ``CognifyResult`` entries for ``frame_ids`` from ``meta``."""
    if not frame_ids:
        return
    keys = [_pending_cognify_key(fid) for fid in frame_ids]
    ph = ",".join("?" for _ in keys)
    backend.execute(f"DELETE FROM meta WHERE key IN ({ph})", keys)
