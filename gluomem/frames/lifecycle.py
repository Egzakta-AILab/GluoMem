"""Hard lifecycle operations: correct, forget, retract_source, list, and export."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from gluomem.config.app_config import AppConfig
from gluomem.frames.content_hash import content_hash, suppression_key
from gluomem.frames.eligibility import is_recall_eligible
from gluomem.frames.expiry import (
    SweepResult as SweepResult,
)
from gluomem.frames.expiry import episode_expiry
from gluomem.frames.expiry import (
    sweep_expired_episodes as sweep_expired_episodes,
)
from gluomem.frames.generation import (
    bump_scope_generation,
    get_scope_generation,
    lock_scope_generation,
)
from gluomem.frames.generation import current_scope_generation as current_scope_generation
from gluomem.frames.provenance import (
    ProvenanceRecord,
    TombstoneReason,
    get_frames_provenance,
    is_suppressed_by_tombstone,
)
from gluomem.frames.review import list_review_queue
from gluomem.frames.source_fences import lock_source
from gluomem.llm.fake import NullExtractors
from gluomem.storage.scope import (
    MEMORY_KINDS,
    MemoryKind,
    MemoryScope,
    eligible_sql,
    resolve_scope,
    scope_sql,
)
from gluomem.timeutil import now_utc_iso, utc_key
from gluomem.write.cognify import (
    delete_pending_cognify_for_frames,
    link_and_retire_resolved,
    resolve_cognify_result,
)

if TYPE_CHECKING:
    from gluomem.frames.store import Frame, FrameStore, LineageEntry
    from gluomem.kg.graph import KnowledgeGraph
    from gluomem.llm.outputs import CognifyResult, Extractors
    from gluomem.storage.backend import DatabaseBackend


@dataclass(frozen=True, slots=True)
class CorrectionResult:
    """Result of correcting an existing memory frame."""

    superseded_frame: Frame
    replacement_frame: Frame
    scope_generation: int


@dataclass(frozen=True, slots=True)
class ForgetResult:
    """Result of forgetting a memory frame."""

    frame_id: int
    content_hash: str
    reason: TombstoneReason
    retired_entity_ids: list[int]
    retired_relation_ids: list[int]
    scope_generation: int


@dataclass(frozen=True, slots=True)
class ScopeForgetResult:
    """Result of erasing all memories, provenance, and KG edges in a scope."""

    scope: MemoryScope
    forgotten_frame_ids: list[int]
    retired_entity_ids: list[int]
    retired_relation_ids: list[int]
    scope_generation: int


@dataclass(frozen=True, slots=True)
class RetractSourceResult:
    """Result of retracting all memories exclusively derived from a source_ref."""

    source_ref: str
    forgotten_frame_ids: list[int]
    retained_frame_ids: list[int]
    scope_generation: int


@dataclass(slots=True)
class GroupedMemories:
    """Active memories grouped by kind and source_ref, plus review queue."""

    scope: MemoryScope
    by_kind: dict[str, list[Frame]] = field(default_factory=dict)
    by_source_ref: dict[str, list[Frame]] = field(default_factory=dict)
    active_frames: list[Frame] = field(default_factory=list)
    review_queue: list[Frame] = field(default_factory=list)


def _retire_orphaned_kg_for_frame(
    backend: DatabaseBackend, frame_ids: list[int], *, scope: MemoryScope, now_s: str
) -> tuple[list[int], list[int]]:
    """Remove frame bridges and erase orphan entities with set-based queries."""
    if not frame_ids:
        return [], []
    ph = ",".join("?" for _ in frame_ids)
    eids = [
        int(r["entity_id"])
        for r in backend.fetchall(
            f"SELECT DISTINCT ef.entity_id FROM kg_entity_frames ef JOIN "
            f"knowledge_entities e ON e.id = ef.entity_id "
            f"WHERE ef.frame_id IN ({ph}) AND {scope_sql('e')}",
            (*frame_ids, *scope.as_tuple()),
        )
    ]
    rids = [
        int(r["relation_id"])
        for r in backend.fetchall(
            f"SELECT DISTINCT rf.relation_id FROM kg_relation_frames rf JOIN "
            f"knowledge_relations r ON r.id = rf.relation_id "
            f"WHERE rf.frame_id IN ({ph}) AND {scope_sql('r')}",
            (*frame_ids, *scope.as_tuple()),
        )
    ]
    backend.execute(f"DELETE FROM kg_entity_frames WHERE frame_id IN ({ph})", frame_ids)
    backend.execute(f"DELETE FROM kg_relation_frames WHERE frame_id IN ({ph})", frame_ids)
    orphan_eids: list[int] = []
    if eids:
        eph = ",".join("?" for _ in eids)
        orphan_eids = [
            int(r["id"])
            for r in backend.fetchall(
                f"SELECT e.id FROM knowledge_entities e WHERE {scope_sql('e')} AND e.id "
                f"IN ({eph}) AND NOT EXISTS "
                f"(SELECT 1 FROM kg_entity_frames ef JOIN memory_frames m ON m.id = ef.frame_id "
                f"WHERE ef.entity_id = e.id AND {scope_sql('m')} AND {eligible_sql('m')})",
                (*scope.as_tuple(), *eids, *scope.as_tuple(), utc_key(now_s)),
            )
        ]
    retired_rids: list[int] = []
    if rids:
        rph = ",".join("?" for _ in rids)
        retired_rids = [
            int(r["id"])
            for r in backend.fetchall(
                f"UPDATE knowledge_relations SET valid_to = ?, properties = '{{}}' WHERE "
                f"{scope_sql()} AND id IN ({rph}) "
                f"AND NOT EXISTS (SELECT 1 FROM kg_relation_frames rf JOIN memory_frames "
                f"m ON m.id = rf.frame_id "
                f"WHERE rf.relation_id = knowledge_relations.id AND {scope_sql('m')} AND "
                f"{eligible_sql('m')}) RETURNING id",
                (now_s, *scope.as_tuple(), *rids, *scope.as_tuple(), utc_key(now_s)),
            )
        ]
    if orphan_eids:
        eph = ",".join("?" for _ in orphan_eids)
        # Entity names must not be recoverable through historical snapshots.
        deleted = backend.fetchall(
            f"DELETE FROM knowledge_relations WHERE {scope_sql()} "
            f"AND (source_id IN ({eph}) OR target_id IN ({eph})) RETURNING id",
            (*scope.as_tuple(), *orphan_eids, *orphan_eids),
        )
        retired_rids.extend(int(r["id"]) for r in deleted)
        backend.execute(
            f"DELETE FROM knowledge_entities WHERE {scope_sql()} AND id IN ({eph})",
            (*scope.as_tuple(), *orphan_eids),
        )
    return orphan_eids, sorted(set(retired_rids))


def _erase_source_turns(
    backend: DatabaseBackend,
    *,
    scope: MemoryScope,
    event: Any,
    bindings: list[Any],
) -> None:
    """Erase bound turns, or the entire envelope when binding is ambiguous."""
    event_row_id = int(event["id"])
    payload = json.loads(str(event["payload_json"]))
    messages = payload.get("messages", [])
    message_ids = {row["message_id"] for row in bindings if row["span_verified"]}
    selective = (
        bool(message_ids)
        and all(row["span_verified"] and row["message_id"] for row in bindings)
        and all(sum(m["message_id"] == mid for m in messages) == 1 for mid in message_ids)
    )
    predicate = ""
    params: list[Any] = [*scope.as_tuple(), event_row_id]
    if selective:
        for message in messages:
            if message["message_id"] in message_ids:
                message["content"] = ""
        payload["content"] = None
        if any(m["content"].strip() for m in messages):
            payload.pop("_redacted", None)
            redacted = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            payload["_redacted"] = hashlib.sha256(redacted.encode("utf-8")).hexdigest()
            placeholders = ",".join("?" for _ in message_ids)
            predicate = f" AND message_id IN ({placeholders})"
            params.extend(sorted(message_ids))
    if not predicate:
        payload = {}
    backend.execute(
        f"UPDATE source_events SET payload_json = ? WHERE {scope_sql()} AND id = ?",
        (json.dumps(payload, sort_keys=True, ensure_ascii=False), *scope.as_tuple(), event_row_id),
    )
    if backend.dialect == "sqlite":
        backend.execute(
            "DELETE FROM source_event_turns_fts WHERE rowid IN ("
            f"SELECT id FROM source_event_turns WHERE {scope_sql()} "
            f"AND source_event_id = ?{predicate})",
            params,
        )
    backend.execute(
        f"DELETE FROM source_event_turns WHERE {scope_sql()} AND source_event_id = ?{predicate}",
        params,
    )
    backend.execute(
        "UPDATE memory_provenance SET verbatim_span = NULL, span_start = NULL, "
        f"span_end = NULL, span_verified = 0 WHERE {scope_sql()} AND source_event_id = ?"
        f"{predicate}",
        params,
    )
    if not message_ids:
        from gluomem.search.transcript_store import purge_v6_layers_for_source_events

        purge_v6_layers_for_source_events(backend, [event_row_id], scope=scope)


def _redact_payloads(
    store: FrameStore,
    frames: list[Frame],
    *,
    scope: MemoryScope,
    exclude_event_row_id: int | None = None,
    preserve_source: bool = False,
) -> None:
    """Clear derived copies and, when withdrawing evidence, scrub its source turns."""
    if not frames:
        return
    backend = store._backend
    ids = [f.id for f in frames]
    ph = ",".join("?" for _ in ids)
    excluded_dedup_key: str | None = None
    if exclude_event_row_id is not None:
        excl_row = backend.fetchone(
            f"SELECT event_id, revision FROM source_events WHERE {scope_sql()} AND id = ?",
            (*scope.as_tuple(), exclude_event_row_id),
        )
        if excl_row is not None:
            excluded_dedup_key = f"{excl_row['event_id']}:{excl_row['revision']}"
    # Summaries have no claim-level provenance: discard the affected sessions'
    # entire derived summary, not substring matches that miss paraphrases.
    gops = sorted({f.gop_id for f in frames})
    gph = ",".join("?" for _ in gops)
    backend.execute(
        f"UPDATE sessions SET summary = NULL WHERE {scope_sql()} AND gop_id IN ({gph})",
        (*scope.as_tuple(), *gops),
    )
    event_sql = (
        f"SELECT DISTINCT se.id, se.event_id, se.revision, se.payload_json FROM source_events se "
        f"JOIN memory_provenance p ON p.source_event_id = se.id WHERE {scope_sql('se')} "
        f"AND p.frame_id IN ({ph})"
    )
    event_params: list[Any] = [*scope.as_tuple(), *ids]
    if exclude_event_row_id is not None:
        event_sql += " AND se.id != ?"
        event_params.append(exclude_event_row_id)
    events = backend.fetchall(event_sql, event_params)
    if events and preserve_source:
        # Retired evidence is historical. Keep it outside the live outbox.
        from gluomem.write.outbox import scrub_event_outbox

        for event in events:
            scrub_event_outbox(backend, source_event_id=int(event["id"]), scope=scope)
    elif events:
        event_ids = [int(r["id"]) for r in events]
        eph = ",".join("?" for _ in event_ids)
        bindings: dict[int, list[Any]] = {event_id: [] for event_id in event_ids}
        for binding in backend.fetchall(
            "SELECT source_event_id, message_id, span_verified FROM memory_provenance "
            f"WHERE {scope_sql()} AND frame_id IN ({ph}) AND source_event_id IN ({eph})",
            (*scope.as_tuple(), *ids, *event_ids),
        ):
            bindings[int(binding["source_event_id"])].append(binding)
        for event in events:
            _erase_source_turns(
                backend, scope=scope, event=event, bindings=bindings[int(event["id"])]
            )
    dedup_keys = {f"{r['event_id']}:{r['revision']}" for r in events}

    def contains_claim(value: Any) -> bool:
        if isinstance(value, dict):
            return any(contains_claim(v) for v in value.values())
        if isinstance(value, list):
            return any(contains_claim(v) for v in value)
        return isinstance(value, str) and any(f.indexable_text in value for f in frames)

    job_ids: list[int] = []
    for row in backend.fetchall(
        f"SELECT id, dedup_key, payload FROM memory_jobs WHERE {scope_sql()}", scope.as_tuple()
    ):
        if excluded_dedup_key is not None and str(row["dedup_key"]) == excluded_dedup_key:
            continue
        payload = json.loads(str(row["payload"]))
        if (
            str(row["dedup_key"]) in dedup_keys
            or payload.get("frame_id") in ids
            or (not preserve_source and contains_claim(payload))
        ):
            job_ids.append(int(row["id"]))
    if job_ids:
        jph = ",".join("?" for _ in job_ids)
        backend.execute(
            f"UPDATE memory_jobs SET payload = '{{}}', last_error = NULL WHERE "
            f"{scope_sql()} AND id IN ({jph})",
            (*scope.as_tuple(), *job_ids),
        )
    clear_binding = (
        "" if preserve_source else ", span_start = NULL, span_end = NULL, span_verified = 0"
    )
    backend.execute(
        f"UPDATE memory_provenance SET verbatim_span = NULL{clear_binding} "
        f"WHERE {scope_sql()} AND frame_id IN ({ph})",
        (*scope.as_tuple(), *ids),
    )


def _scrub_frames(
    store: FrameStore,
    frames: list[Frame],
    *,
    scope: MemoryScope,
    status: str,
    reason: TombstoneReason | None = None,
    source_ref: str | None = None,
    source_event_id: str | None = None,
    exclude_event_row_id: int | None = None,
    preserve_source: bool = False,
) -> tuple[list[int], list[int]]:
    if status == "forgotten":
        frames = [frame for frame in frames if frame.status != "forgotten"]
    if not frames:
        return [], []
    now_s = now_utc_iso()
    _redact_payloads(
        store,
        frames,
        scope=scope,
        exclude_event_row_id=exclude_event_row_id,
        preserve_source=preserve_source,
    )
    for frame in frames:
        store._backend.execute(
            "INSERT INTO memory_frame_keys(frame_id, suppression_key) VALUES (?, ?) "
            "ON CONFLICT (frame_id) DO NOTHING",
            (frame.id, suppression_key(frame.indexable_text)),
        )
        store._delete_index_rows(frame.id, commit=False)
        if reason is not None and frame.status not in ("forgotten", "tombstoned"):
            store._insert_tombstone(
                frame, reason=reason, source_ref=source_ref, source_event_id=source_event_id
            )
    ids = [f.id for f in frames]
    ph = ",".join("?" for _ in ids)
    if reason in ("forgotten", "retracted"):
        seen_hashes: set[str] = {
            f.content_hash or content_hash(f.indexable_text)
            for f in frames
            if f.status not in ("forgotten", "tombstoned")
        }
        lineage_rows = store._backend.fetchall(
            "SELECT DISTINCT source_frame_id, source_content_hash "
            "FROM memory_frame_lineage "
            f"WHERE derived_frame_id IN ({ph}) AND source_content_hash IS NOT NULL",
            ids,
        )
        for lrow in lineage_rows:
            src_hash = str(lrow["source_content_hash"])
            if not src_hash or src_hash in seen_hashes:
                continue
            seen_hashes.add(src_hash)
            src_frame_id = int(lrow["source_frame_id"])
            tombstone_id = store._backend.insert_returning_id(
                "INSERT INTO memory_tombstones "
                "(tenant_id, principal_id, namespace, content_hash, reason, "
                "source_event_id, source_ref, frame_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    *scope.as_tuple(),
                    src_hash,
                    reason,
                    source_event_id,
                    source_ref,
                    src_frame_id,
                    now_s,
                ),
            )
            src_key = store._backend.scalar(
                "SELECT suppression_key FROM memory_frame_keys WHERE frame_id = ?",
                (src_frame_id,),
            )
            if src_key:
                store._backend.execute(
                    "INSERT INTO memory_tombstone_keys(tombstone_id, suppression_key) "
                    "VALUES (?, ?)",
                    (tombstone_id, str(src_key)),
                )
    delete_pending_cognify_for_frames(store._backend, ids)
    store._backend.execute(
        f"DELETE FROM procedure_metadata WHERE {scope_sql()} AND frame_id IN ({ph})",
        (*scope.as_tuple(), *ids),
    )
    store._backend.execute(
        f"UPDATE memory_frames SET content = '[forgotten]', folded_content = '', status "
        f"= ?, pinned = 0, "
        f"last_accessed = ? WHERE {scope_sql()} AND id IN ({ph})",
        (status, now_s, *scope.as_tuple(), *ids),
    )
    return _retire_orphaned_kg_for_frame(store._backend, ids, scope=scope, now_s=now_s)


def supersede_frame_and_dependents(
    store: FrameStore,
    target_frame: Frame,
    new_frame_id: int,
    *,
    scope: MemoryScope,
    kg: KnowledgeGraph | None = None,
    exclude_event_row_id: int | None = None,
    operation: str = "supersede",
    retain_history: bool = True,
) -> list[int]:
    """Supersede ``target_frame`` and all active/candidate dependent ``P``/``B`` refinements."""
    del kg  # _scrub_frames retires orphaned KG edges and entities directly via store._backend.
    eff_scope = resolve_scope(scope, default=store.scope)
    dependents: list[Frame] = []
    queue: list[int] = [target_frame.id]
    seen: set[int] = {target_frame.id, new_frame_id}
    while queue:
        cur_id = queue.pop(0)
        for child in store.frames_based_on(cur_id, scope=eff_scope):
            if child.id in seen:
                continue
            seen.add(child.id)
            if child.status in ("active", "candidate"):
                dependents.append(child)
                queue.append(child.id)

    store._record_lineage(new_frame_id, target_frame, target_frame.content_hash, operation)
    for dep in dependents:
        store._record_lineage(new_frame_id, dep, dep.content_hash, "supersede_dependent")

    to_supersede = [target_frame, *dependents]
    _scrub_frames(
        store,
        to_supersede,
        scope=eff_scope,
        status="superseded",
        exclude_event_row_id=exclude_event_row_id,
        preserve_source=retain_history and all(is_recall_eligible(f) for f in to_supersede),
    )
    now_sup = now_utc_iso()
    for old_frame in to_supersede:
        store._update(old_frame.id, eff_scope, superseded_by=new_frame_id)
        store._backend.execute(
            f"UPDATE memory_frames SET valid_to = COALESCE(valid_to, ?) "
            f"WHERE {scope_sql()} AND id = ?",
            (now_sup, *eff_scope.as_tuple(), old_frame.id),
        )
    store._update(new_frame_id, eff_scope, supersedes=target_frame.id)
    return [f.id for f in to_supersede]


def _forget_chain(
    store: FrameStore, frame_id: int, scope: MemoryScope, *, version_only: bool = False
) -> list[Frame]:
    store.get_frame(frame_id, scope=scope)
    reach = "m.base_frame_id = a.id OR l.source_frame_id = a.id"
    if version_only:
        reach = (
            "m.base_frame_id = a.id OR (l.source_frame_id = a.id "
            "AND l.operation IN ('compaction_base', 'compaction_merge'))"
        )
    else:
        reach = f"m.supersedes = a.id OR m.superseded_by = a.id OR {reach}"
    rows = store._backend.fetchall(
        f"WITH RECURSIVE affected(id) AS ("
        f"SELECT id FROM memory_frames WHERE id = ? AND {scope_sql()} UNION "
        "SELECT m.id FROM memory_frames m "
        "LEFT JOIN memory_frame_lineage l ON l.derived_frame_id = m.id "
        f"JOIN affected a ON ({reach}) WHERE {scope_sql('m')}) "
        f"SELECT m.id FROM memory_frames m JOIN affected a ON m.id = a.id WHERE "
        f"{scope_sql('m')} ORDER BY m.id",
        (frame_id, *scope.as_tuple(), *scope.as_tuple(), *scope.as_tuple()),
    )
    ids = [int(r["id"]) for r in rows]
    frames = store.get_frames(ids, scope=scope)
    return [frames[i] for i in ids]


def _record_correction_source(store: FrameStore, frame: Frame) -> None:
    # events imports lifecycle for consolidation.
    from gluomem.write.events import (
        SourceEvent,
        _canonical_event_payload,
        _direct_claims,
        _insert_provenance,
    )

    ref = f"correction:{uuid4().hex}"
    event = SourceEvent(
        event_id=ref,
        source_type="explicit_memory",
        source_ref=ref,
        scope=frame.scope,
        content=frame.content,
        kind=frame.kind,
        pinned=frame.pinned,
        created_at=frame.created_at,
        event_time=frame.event_time,
    )
    payload_json, payload_hash = _canonical_event_payload(event)
    event_row_id = store._backend.insert_returning_id(
        "INSERT INTO source_events (tenant_id, principal_id, namespace, event_id, "
        "revision, source_type, source_ref, payload_json, payload_hash, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            *frame.scope.as_tuple(),
            event.event_id,
            event.revision,
            event.source_type,
            event.source_ref,
            payload_json,
            payload_hash,
            frame.created_at,
        ),
    )
    _insert_provenance(
        store._backend,
        scope=frame.scope,
        frame_id=frame.id,
        event_row_id=event_row_id,
        event=event,
        claim=_direct_claims(event)[0],
        now_s=frame.created_at,
    )


def correct_memory(
    store: FrameStore,
    frame_id: int,
    new_content: str,
    *,
    kg: KnowledgeGraph | None = None,
    cfg: AppConfig | None = None,
    extractors: Extractors | None = None,
    scope: MemoryScope | None = None,
    created_at: str | None = None,
    event_time: str | None = None,
    retain_history: bool = False,
) -> CorrectionResult:
    """Replace a value, retaining the old source only for an explicit chronological change."""
    scope = resolve_scope(scope, default=store.scope)
    old = store.get_frame(frame_id, scope=scope)
    if old.status not in ("active", "candidate"):
        raise ValueError("Only active or candidate memories can be corrected")
    text = new_content.strip()
    if not text or content_hash(text) == (old.content_hash or content_hash(old.indexable_text)):
        raise ValueError("Correction must change the normalized content")
    eff_cfg = cfg if cfg is not None else AppConfig()
    prepared = store._prepare_index(text)
    cognify_res: CognifyResult | None = None
    if (
        kg is not None
        and extractors is not None
        and not isinstance(extractors, NullExtractors)
        and eff_cfg.write.cognify.enabled
    ):
        cognify_res = extractors.cognify(text)
    with store._backend.transaction():
        lock_scope_generation(store._backend, scope)
        old = store.get_frame(frame_id, scope=scope)
        if old.status not in ("active", "candidate"):
            raise ValueError("Only active or candidate memories can be corrected")
        if is_suppressed_by_tombstone(
            store._backend,
            scope=scope,
            content_hash_val=content_hash(text),
            suppression_key_val=suppression_key(text),
        ):
            raise ValueError("Correction is suppressed by a memory tombstone")
        replacement = store.create_i_frame(
            old.gop_id,
            text,
            importance=old.importance,
            source="user_stated",
            trust="trusted",
            # An edit may correct the original event. A transition describes
            # a new event whose effective date must be established separately.
            event_time=event_time if retain_history else event_time or old.event_time,
            created_at=created_at or now_utc_iso(),
            scope=scope,
            kind=old.kind,
            confidence=1.0,
            expires_at=old.expires_at,
            pinned=old.pinned,
            verified_by_user=True,
            deduplicate=False,
            prepared=prepared,
        )
        if old.pinned and old.expires_at is not None:
            store._update(replacement.id, scope, expires_at=old.expires_at)
            replacement = store.get_frame(replacement.id, scope=scope)
        _record_correction_source(store, replacement)
        supersede_frame_and_dependents(
            store,
            old,
            replacement.id,
            scope=scope,
            kg=kg,
            operation="correct",
            retain_history=retain_history,
        )
        if (
            kg is not None
            and cognify_res is not None
            and (cognify_res.entities or cognify_res.relations)
        ):
            resolved = resolve_cognify_result(
                cognify_res,
                kg=kg,
                cfg=eff_cfg,
                valid_from=replacement.event_time,
                scope=scope,
            )
            link_and_retire_resolved(resolved, replacement.id, kg=kg, cfg=eff_cfg, scope=scope)
        gen = bump_scope_generation(store._backend, scope)
    return CorrectionResult(
        store.get_frame(old.id, scope=scope), store.get_frame(replacement.id, scope=scope), gen
    )


def _check_version_withdrawal(store: FrameStore, frame: Frame, affected: list[Frame]) -> None:
    """Detect a shared turn or an old literal statement repeated by a replacement."""
    scope = frame.scope
    erased_ids = {item.id for item in affected}
    chain = [item for item in _forget_chain(store, frame.id, scope) if item.id not in erased_ids]
    if not chain:
        return
    bindings = get_frames_provenance(
        store._backend, [frame.id, *(item.id for item in chain)], scope=scope
    )
    replacements = [p for p in bindings if p.frame_id != frame.id]
    excerpts = [item.content for item in chain]
    backend = store._backend

    def source_text(binding: ProvenanceRecord) -> str:
        if binding.source_event_id is None:
            return ""
        row = backend.fetchone(
            f"SELECT payload_json FROM source_events WHERE {scope_sql()} AND id = ?",
            (*scope.as_tuple(), binding.source_event_id),
        )
        if row is None:
            return ""
        payload = json.loads(str(row["payload_json"]))
        if binding.message_id is None:
            return str(payload.get("content") or "")
        messages = [
            msg["content"]
            for msg in payload.get("messages", [])
            if msg["message_id"] == binding.message_id
        ]
        return messages[0] if len(messages) == 1 else ""

    def normalized(text: str) -> str:
        return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "

    excerpts.extend(source_text(binding) for binding in replacements)
    normalized_replacements = [normalized(text) for text in excerpts]
    for binding in (p for p in bindings if p.frame_id == frame.id):
        shared_turn = binding.source_event_id is not None and any(
            other.source_event_id == binding.source_event_id
            and (not binding.span_verified or other.message_id == binding.message_id)
            for other in replacements
        )
        original = source_text(binding)
        quote = normalized(original[binding.span_start : binding.span_end])
        repeats_withdrawn = quote.strip() and any(quote in text for text in normalized_replacements)
        if shared_turn or repeats_withdrawn:
            raise ValueError("Replacement repeats withdrawn evidence; forget the full chain")


def forget_memory(
    store: FrameStore,
    frame_id: int,
    *,
    scope: MemoryScope | None = None,
    reason: TombstoneReason = "forgotten",
    source_ref: str | None = None,
    version_only: bool = False,
) -> ForgetResult:
    """Erase a version chain or one superseded version, with its derived frames and sources."""
    scope = resolve_scope(scope, default=store.scope)
    with store._backend.transaction():
        lock_scope_generation(store._backend, scope)
        frame = store.get_frame(frame_id, scope=scope)
        if version_only and (
            frame.status not in ("superseded", "forgotten") or frame.superseded_by is None
        ):
            raise ValueError("Version-only withdrawal requires a superseded memory")
        frames = _forget_chain(store, frame_id, scope, version_only=version_only)
        if version_only and frame.status == "superseded":
            _check_version_withdrawal(store, frame, frames)
        eids, rids = _scrub_frames(
            store, frames, scope=scope, status="forgotten", reason=reason, source_ref=source_ref
        )
        gen = bump_scope_generation(store._backend, scope)
    return ForgetResult(
        frame.id, frame.content_hash or content_hash(frame.content), reason, eids, rids, gen
    )


def forget_scope(
    store: FrameStore,
    *,
    scope: MemoryScope | None = None,
    reason: TombstoneReason = "forgotten",
) -> ScopeForgetResult:
    """Erase all memories, index projections, KG entities/relations, and payloads for ``scope``."""
    eff_scope = resolve_scope(scope, default=store.scope)
    backend = store._backend
    with backend.transaction():
        lock_scope_generation(backend, eff_scope)
        rows = backend.fetchall(
            f"SELECT id FROM memory_frames WHERE {scope_sql()} AND status != 'forgotten' "
            "ORDER BY id",
            eff_scope.as_tuple(),
        )
        frame_ids = [int(r["id"]) for r in rows]
        frames_map = store.get_frames(frame_ids, scope=eff_scope)
        frames = [frames_map[i] for i in frame_ids]
        eids, rids = _scrub_frames(
            store, frames, scope=eff_scope, status="forgotten", reason=reason
        )
        backend.execute(
            f"UPDATE source_events SET payload_json = '{{}}' WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        if backend.dialect == "sqlite":
            backend.execute(
                "DELETE FROM source_event_turns_fts WHERE rowid IN ("
                f"SELECT id FROM source_event_turns WHERE {scope_sql()}"
                ")",
                eff_scope.as_tuple(),
            )
        backend.execute(
            f"DELETE FROM source_event_turns WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        backend.execute(
            f"UPDATE sessions SET summary = NULL WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        backend.execute(
            f"UPDATE memory_jobs SET payload = '{{}}', last_error = NULL WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        backend.execute(
            "UPDATE memory_provenance SET verbatim_span = NULL, span_start = NULL, span_end = NULL "
            f"WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        backend.execute(
            f"DELETE FROM working_memory_states WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        backend.execute(
            f"DELETE FROM procedure_metadata WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        if backend.dialect == "sqlite":
            backend.execute(
                "DELETE FROM transcript_units_fts WHERE rowid IN ("
                f"SELECT id FROM transcript_units WHERE {scope_sql()})",
                eff_scope.as_tuple(),
            )
        backend.execute(
            "DELETE FROM transcript_unit_vec WHERE unit_id IN ("
            f"SELECT id FROM transcript_units WHERE {scope_sql()})",
            eff_scope.as_tuple(),
        )
        backend.execute(
            f"DELETE FROM transcript_units WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        backend.execute(
            f"DELETE FROM distilled_observations WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        backend.execute(
            f"DELETE FROM scope_profiles WHERE {scope_sql()}",
            eff_scope.as_tuple(),
        )
        extra_rids = [
            int(r["id"])
            for r in backend.fetchall(
                f"DELETE FROM knowledge_relations WHERE {scope_sql()} RETURNING id",
                eff_scope.as_tuple(),
            )
        ]
        extra_eids = [
            int(r["id"])
            for r in backend.fetchall(
                f"DELETE FROM knowledge_entities WHERE {scope_sql()} RETURNING id",
                eff_scope.as_tuple(),
            )
        ]
        gen = bump_scope_generation(backend, eff_scope)
    return ScopeForgetResult(
        scope=eff_scope,
        forgotten_frame_ids=frame_ids,
        retired_entity_ids=sorted(set(eids) | set(extra_eids)),
        retired_relation_ids=sorted(set(rids) | set(extra_rids)),
        scope_generation=gen,
    )


def _restore_chat_retention(store: FrameStore, scope: MemoryScope, frame_id: int) -> None:
    """Remove a source-bound pin while preserving independently supported retention."""
    frame = store.get_frame(frame_id, scope=scope)
    if not frame.pinned or frame.expires_at is None or frame.status not in ("active", "candidate"):
        return
    sources = store._backend.fetchall(
        "SELECT p.source_type, e.payload_json, e.created_at FROM memory_provenance p "
        "LEFT JOIN source_events e ON e.id = p.source_event_id "
        f"WHERE {scope_sql('p')} AND p.frame_id = ?",
        (*scope.as_tuple(), frame_id),
    )
    evidence = [
        (row, json.loads(str(row["payload_json"])) if row["payload_json"] is not None else {})
        for row in sources
    ]
    explicit = [payload for row, payload in evidence if row["source_type"] == "explicit_memory"]
    if any(payload.get("pinned") is True for payload in explicit):
        return
    kind = frame.kind
    deadline = frame.expires_at
    if kind != "episode":
        independently_durable = any(
            row["source_type"] not in ("chat_turn", "explicit_memory")
            or payload.get("kind") not in (None, "episode")
            for row, payload in evidence
        )
        if independently_durable:
            deadline = None
        else:
            kind = "episode"
            anchors = [row["created_at"] for row, _ in evidence if row["created_at"] is not None]
            if anchors:
                deadline = episode_expiry(min(anchors, key=utc_key), store._lifecycle)
    store._update(
        frame_id,
        scope,
        pinned=0,
        verified_by_user=int(bool(explicit)),
        kind=kind,
        expires_at=deadline,
    )


def retract_source(
    store: FrameStore, source_ref: str, *, scope: MemoryScope | None = None
) -> RetractSourceResult:
    """Retract one source and scrub its exclusively supported frames in one transaction."""
    # Circular dependency: write.events imports frames.lifecycle during commit_source_event.
    from gluomem.write.events import _gop_for_source_ref

    scope = resolve_scope(scope, default=store.scope)
    backend = store._backend
    with backend.transaction():
        lock_source(backend, scope, source_ref)
        backend.execute(
            "INSERT INTO source_retractions "
            "(tenant_id, principal_id, namespace, source_ref, retracted_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (tenant_id, principal_id, namespace, source_ref) DO NOTHING",
            (*scope.as_tuple(), source_ref, now_utc_iso()),
        )
        rows = backend.fetchall(
            f"SELECT DISTINCT frame_id FROM memory_provenance WHERE {scope_sql()} AND "
            f"source_ref = ? ORDER BY frame_id",
            (*scope.as_tuple(), source_ref),
        )
        ids = [int(r["frame_id"]) for r in rows]
        pin_sources = backend.fetchall(
            "SELECT p.frame_id, e.payload_json FROM memory_provenance p "
            "JOIN source_events e ON e.id = p.source_event_id "
            f"WHERE {scope_sql('p')} AND p.source_ref = ? AND p.source_type = 'explicit_memory'",
            (*scope.as_tuple(), source_ref),
        )
        removed_pins = {
            int(row["frame_id"])
            for row in pin_sources
            if json.loads(str(row["payload_json"])).get("pinned") is True
        }
        if removed_pins:
            lock_scope_generation(backend, scope)
        # Even corroborated frames can have a summary derived from the removed
        # source. Erase those summaries without erasing shared frame evidence.
        backend.execute(
            f"UPDATE sessions SET summary = NULL WHERE {scope_sql()} AND (gop_id = ? "
            f"OR gop_id IN (SELECT m.gop_id FROM memory_frames m JOIN memory_provenance p "
            f"ON p.frame_id = m.id WHERE {scope_sql('m')} AND {scope_sql('p')} "
            "AND p.source_ref = ?))",
            (
                *scope.as_tuple(),
                _gop_for_source_ref(source_ref),
                *scope.as_tuple(),
                *scope.as_tuple(),
                source_ref,
            ),
        )
        backend.execute(
            f"UPDATE source_events SET payload_json = '{{}}' WHERE {scope_sql()} AND "
            f"source_ref = ?",
            (*scope.as_tuple(), source_ref),
        )
        if backend.dialect == "sqlite":
            backend.execute(
                "DELETE FROM source_event_turns_fts WHERE rowid IN ("
                f"SELECT id FROM source_event_turns WHERE {scope_sql()} AND source_ref = ?"
                ")",
                (*scope.as_tuple(), source_ref),
            )
        backend.execute(
            f"DELETE FROM source_event_turns WHERE {scope_sql()} AND source_ref = ?",
            (*scope.as_tuple(), source_ref),
        )
        events = backend.fetchall(
            f"SELECT id, event_id, revision FROM source_events "
            f"WHERE {scope_sql()} AND source_ref = ?",
            (*scope.as_tuple(), source_ref),
        )
        if events:
            from gluomem.search.transcript_store import purge_v6_layers_for_source_events

            purge_v6_layers_for_source_events(
                backend, [int(r["id"]) for r in events], scope=scope
            )
        keys = {f"{r['event_id']}:{r['revision']}" for r in events}
        # Jobs can precede their source_events receipt. Match the scoped envelope
        # as well as receipts, using Python JSON for dialect-independent SQL.
        job_ids = [
            int(row["id"])
            for row in backend.fetchall(
                f"SELECT id, dedup_key, payload FROM memory_jobs WHERE {scope_sql()}",
                scope.as_tuple(),
            )
            if str(row["dedup_key"]) in keys
            or json.loads(str(row["payload"])).get("source_ref") == source_ref
        ]
        if job_ids:
            ph = ",".join("?" for _ in job_ids)
            backend.execute(
                f"UPDATE memory_jobs SET payload = '{{}}', last_error = NULL WHERE "
                f"{scope_sql()} AND id IN ({ph})",
                (*scope.as_tuple(), *job_ids),
            )
        backend.execute(
            f"DELETE FROM memory_provenance WHERE {scope_sql()} AND source_ref = ?",
            (*scope.as_tuple(), source_ref),
        )
        retained = {
            int(r["frame_id"])
            for r in backend.fetchall(
                f"SELECT DISTINCT frame_id FROM memory_provenance WHERE {scope_sql()}",
                scope.as_tuple(),
            )
        }
        for frame_id in sorted(removed_pins & retained):
            _restore_chat_retention(store, scope, frame_id)
        forgotten = [i for i in ids if i not in retained]
        chains = {f.id: f for i in forgotten for f in _forget_chain(store, i, scope)}
        _scrub_frames(
            store,
            list(chains.values()),
            scope=scope,
            status="forgotten",
            reason="retracted",
            source_ref=source_ref,
        )
        gen = bump_scope_generation(backend, scope)
    return RetractSourceResult(source_ref, forgotten, [i for i in ids if i in retained], gen)


def version_lineage(
    store: FrameStore,
    frame_id: int,
    *,
    scope: MemoryScope | None = None,
) -> list[Frame]:
    """Return the chronological supersession chain (oldest -> newest) containing ``frame_id``."""
    eff_scope = resolve_scope(scope, default=store.scope)
    cur = store.get_frame(frame_id, scope=eff_scope)
    seen: set[int] = {cur.id}

    while cur.supersedes is not None and cur.supersedes not in seen:
        seen.add(cur.supersedes)
        cur = store.get_frame(cur.supersedes, scope=eff_scope)

    chain: list[Frame] = [cur]
    visited_fwd: set[int] = {cur.id}
    while cur.superseded_by is not None and cur.superseded_by not in visited_fwd:
        visited_fwd.add(cur.superseded_by)
        cur = store.get_frame(cur.superseded_by, scope=eff_scope)
        chain.append(cur)
    return chain


def list_memories(
    store: FrameStore,
    *,
    scope: MemoryScope | None = None,
    kind: MemoryKind | None = None,
    source_ref: str | None = None,
    now_iso: str | None = None,
) -> GroupedMemories:
    """Return recall-eligible active memories grouped by kind and source_ref plus review queue."""
    from gluomem.frames.store import _COLUMNS

    eff_scope = resolve_scope(scope, default=store.scope)
    backend = store._backend
    rows = backend.fetchall(
        f"SELECT {_COLUMNS} FROM memory_frames WHERE {scope_sql()} AND {eligible_sql()}"
        + (" AND kind = ?" if kind else "")
        + " ORDER BY id",
        (*eff_scope.as_tuple(), utc_key(now_iso or now_utc_iso()), *((kind,) if kind else ())),
    )
    ids = [int(r["id"]) for r in rows]
    active = [store._row_to_frame(row) for row in rows]
    provenance: dict[int, list[ProvenanceRecord]] = {}
    for p in get_frames_provenance(backend, ids, scope=eff_scope):
        provenance.setdefault(p.frame_id, []).append(p)

    by_kind: dict[str, list[Frame]] = {k: [] for k in MEMORY_KINDS}
    by_source_ref: dict[str, list[Frame]] = {}
    filtered_active: list[Frame] = []

    for f in active:
        provs = provenance.get(f.id, [])
        refs = sorted({p.source_ref for p in provs}) if provs else [f"gop:{f.gop_id}"]
        if source_ref is not None and source_ref not in refs:
            continue
        filtered_active.append(f)
        by_kind.setdefault(f.kind, []).append(f)
        for r in refs:
            by_source_ref.setdefault(r, []).append(f)

    by_kind = {k: v for k, v in by_kind.items() if v}
    queue = list_review_queue(store, scope=eff_scope)
    return GroupedMemories(
        scope=eff_scope,
        by_kind=by_kind,
        by_source_ref=by_source_ref,
        active_frames=filtered_active,
        review_queue=queue,
    )


def export_memories(
    store: FrameStore,
    *,
    scope: MemoryScope | None = None,
    now_iso: str | None = None,
) -> dict[str, Any]:
    """Export active memories, provenance, review queue, and lineage for ``scope``."""
    eff_scope = resolve_scope(scope, default=store.scope)
    grouped = list_memories(store, scope=eff_scope, now_iso=now_iso)
    backend = store._backend
    provenance: dict[int, list[ProvenanceRecord]] = {}
    for p in get_frames_provenance(
        backend, [f.id for f in (*grouped.active_frames, *grouped.review_queue)], scope=eff_scope
    ):
        provenance.setdefault(p.frame_id, []).append(p)

    def _serialize_frame(f: Frame) -> dict[str, Any]:
        provs = provenance.get(f.id, [])
        lineage_entries: list[LineageEntry] = store.lineage(f.id, scope=eff_scope)
        return {
            "id": f.id,
            "kind": f.kind,
            "status": f.status,
            "content": f.content,
            "importance": f.importance,
            "source": f.source,
            "trust": f.trust,
            "confidence": f.confidence,
            "pinned": f.pinned,
            "verified_by_user": f.verified_by_user,
            "expires_at": f.expires_at,
            "supersedes": f.supersedes,
            "superseded_by": f.superseded_by,
            "created_at": f.created_at,
            "event_time": f.event_time,
            "provenance": [
                {
                    "source_type": p.source_type,
                    "source_ref": p.source_ref,
                    "message_id": p.message_id,
                    "verbatim_span": p.verbatim_span,
                    "span_start": p.span_start,
                    "span_end": p.span_end,
                    "created_at": p.created_at,
                }
                for p in provs
            ],
            "lineage": [
                {
                    "source_frame_id": le.source_frame_id,
                    "source_frame_type": le.source_frame_type,
                    "source_content_hash": le.source_content_hash,
                    "operation": le.operation,
                }
                for le in lineage_entries
            ],
        }

    return {
        "scope": eff_scope.as_dict(),
        "scope_generation": get_scope_generation(backend, eff_scope),
        "active_memories": [_serialize_frame(f) for f in grouped.active_frames],
        "by_kind": {k: [f.id for f in frames] for k, frames in grouped.by_kind.items()},
        "by_source_ref": {
            ref: [f.id for f in frames] for ref, frames in grouped.by_source_ref.items()
        },
        "review_queue": [_serialize_frame(f) for f in grouped.review_queue],
    }
