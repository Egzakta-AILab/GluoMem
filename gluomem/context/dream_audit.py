"""Bounded DREAM_AUDIT: provenance audit, verified P-frame folding, and summary refresh."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gluomem.config.app_config import AppConfig
from gluomem.frames.eligibility import can_merge_into, is_recall_eligible
from gluomem.frames.provenance import get_frame_provenance
from gluomem.frames.sessions import update_session_summary
from gluomem.frames.store import _COLUMNS, Frame, FrameStore
from gluomem.storage.scope import MemoryScope, resolve_scope, scope_sql

if TYPE_CHECKING:
    from gluomem.kg.graph import KnowledgeGraph

_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)*")
_STOP_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "has",
        "have",
        "had",
        "into",
        "onto",
        "about",
        "user",
        "assistant",
        "said",
        "uses",
        "using",
    }
)
_NEGATION_CUES: frozenset[str] = frozenset(
    {
        "not",
        "never",
        "no",
        "none",
        "cannot",
        "can't",
        "dont",
        "don't",
        "doesn't",
        "didn't",
        "won't",
        "wouldn't",
        "shouldn't",
        "without",
        "forbid",
        "forbidden",
        "prohibit",
        "prohibited",
    }
)


@dataclass(frozen=True, slots=True)
class DreamAuditReport:
    """Summary of one bounded DREAM_AUDIT maintenance pass."""

    scope: MemoryScope
    scanned_frames: int
    demoted_frame_ids: tuple[int, ...]
    folded_gops: tuple[str, ...]
    skipped_fold_gops: tuple[str, ...]
    refreshed_session_gops: tuple[str, ...]
    scrubbed_session_gops: tuple[str, ...]


def _extract_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _salient_tokens(text: str) -> tuple[set[str], Counter[str]]:
    tokens = _extract_tokens(text)
    salient: set[str] = set()
    negations: Counter[str] = Counter()
    for raw_tok in _TOKEN_RE.findall(text):
        low = raw_tok.lower()
        if low in _NEGATION_CUES:
            salient.add(low)
            negations[low] += 1
        elif _NUMBER_RE.fullmatch(raw_tok):
            salient.add(low)
        elif raw_tok[0].isupper() and len(low) >= 2:
            salient.add(low)
        elif len(low) >= 3 and low not in _STOP_WORDS:
            salient.add(low)
    for num in _NUMBER_RE.findall(text):
        salient.add(num)
    if not salient and tokens:
        salient.update(tokens)
    return salient, negations


def verify_fact_recovery(merged_text: str, constituent_texts: Sequence[str]) -> bool:
    """Verify 100% survival of salient tokens, numbers, entities, and negation cues."""
    merged_tokens = set(_extract_tokens(merged_text))
    merged_numbers = set(_NUMBER_RE.findall(merged_text))
    merged_negations = Counter(t for t in _extract_tokens(merged_text) if t in _NEGATION_CUES)

    required_negations: Counter[str] = Counter()
    for text in constituent_texts:
        salient, negs = _salient_tokens(text)
        required_negations.update(negs)
        for token in salient:
            if _NUMBER_RE.fullmatch(token):
                if token not in merged_numbers and token not in merged_tokens:
                    return False
            elif token not in merged_tokens:
                return False

    for cue, needed in required_negations.items():
        if merged_negations[cue] < needed:
            return False
    return True


def _token_overlap_ratio(claim_text: str, source_text: str) -> float:
    claim_salient, _ = _salient_tokens(claim_text)
    if not claim_salient:
        return 1.0
    source_tokens = set(_extract_tokens(source_text)) | set(_NUMBER_RE.findall(source_text))
    if not source_tokens:
        return 0.0
    return len(claim_salient & source_tokens) / len(claim_salient)


def _extract_source_event_text(payload_json: str) -> str:
    raw = payload_json.strip()
    if not raw or raw == "{}":
        return ""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    if not isinstance(data, dict):
        return ""
    parts: list[str] = []
    if isinstance(data.get("content"), str) and data["content"].strip():
        parts.append(data["content"].strip())
    messages = data.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                text = msg["content"].strip()
                if text:
                    parts.append(text)
    return "\n".join(parts)


def _load_retained_source_text(
    store: FrameStore,
    scope: MemoryScope,
    source_event_ids: Sequence[int],
) -> str:
    unique_ids = sorted({int(i) for i in source_event_ids})
    if not unique_ids:
        return ""
    marks = ",".join("?" for _ in unique_ids)
    parts: list[str] = []
    event_rows = store._backend.fetchall(
        f"SELECT payload_json FROM source_events WHERE {scope_sql()} AND id IN ({marks})",
        (*scope.as_tuple(), *unique_ids),
    )
    for row in event_rows:
        extracted = _extract_source_event_text(str(row["payload_json"] or ""))
        if extracted:
            parts.append(extracted)
    turn_rows = store._backend.fetchall(
        f"SELECT content FROM source_event_turns WHERE {scope_sql()} "
        f"AND source_event_id IN ({marks}) ORDER BY id ASC",
        (*scope.as_tuple(), *unique_ids),
    )
    for row in turn_rows:
        text = str(row["content"] or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


def _build_session_summary_from_units(
    units: Sequence[dict[str, Any]], *, max_chars: int = 480
) -> str:
    snippets: list[str] = []
    for unit in units:
        i_frame: Frame = unit["i_frame"]
        parts = [" ".join(i_frame.indexable_text.split())]
        for p_frame in unit["p_frames"]:
            ptxt = " ".join(p_frame.indexable_text.split())
            if ptxt:
                parts.append(ptxt)
        for b_frame in unit["b_frames"]:
            btxt = " ".join(b_frame.indexable_text.split())
            if btxt:
                parts.append(f"[correction] {btxt}")
        snippet = " | ".join(p for p in parts if p)
        if snippet:
            snippets.append(snippet)
    combined = "; ".join(snippets)
    if len(combined) <= max_chars:
        return combined
    cut = combined[: max_chars - 3].rsplit(" ", 1)[0].rstrip()
    return f"{cut}..." if cut else combined[: max_chars - 3] + "..."


def run_dream_audit(
    store: FrameStore,
    *,
    kg: KnowledgeGraph | None = None,
    cfg: AppConfig | None = None,
    scope: MemoryScope | None = None,
    max_frames: int = 50,
    fold_p_frames: bool = True,
    fold_builder: Callable[[str, Sequence[str]], str] | None = None,
) -> DreamAuditReport:
    """Run bounded DREAM_AUDIT: provenance audit, verified P-frame folding, and summary refresh."""
    del kg  # Reserved for future KG consistency passes without breaking signature.
    eff_scope = resolve_scope(scope, default=store.scope)
    eff_cfg = cfg if cfg is not None else AppConfig()
    backend = store._backend

    # --- Step A: Transcript / Provenance Support Audit ---
    retracted_rows = backend.fetchall(
        f"SELECT source_ref FROM source_retractions WHERE {scope_sql()}",
        eff_scope.as_tuple(),
    )
    retracted_refs = {str(r["source_ref"]) for r in retracted_rows}

    scanned_frames = 0
    demoted_frame_ids: list[int] = []
    if max_frames > 0:
        audit_rows = backend.fetchall(
            f"SELECT {_COLUMNS} FROM memory_frames "
            f"WHERE {scope_sql()} AND status = 'active' AND verified_by_user = 0 "
            "ORDER BY id DESC LIMIT ?",
            (*eff_scope.as_tuple(), int(max_frames)),
        )
        for row in audit_rows:
            frame = store._row_to_frame(row)
            scanned_frames += 1
            provs = get_frame_provenance(backend, frame.id, scope=eff_scope)
            if not provs:
                continue
            if all(p.source_ref in retracted_refs for p in provs):
                store.set_status(frame.id, "candidate", scope=eff_scope)
                demoted_frame_ids.append(frame.id)
                continue
            if all(not p.span_verified for p in provs):
                event_ids = [p.source_event_id for p in provs if p.source_event_id is not None]
                source_text = _load_retained_source_text(store, eff_scope, event_ids)
                if source_text and _token_overlap_ratio(frame.indexable_text, source_text) < 0.15:
                    store.set_status(frame.id, "candidate", scope=eff_scope)
                    demoted_frame_ids.append(frame.id)

    # --- Step B: Closed-Loop Fact-Recovery P-Frame Folding ---
    folded_gops: list[str] = []
    skipped_fold_gops: list[str] = []
    if fold_p_frames:
        comp = eff_cfg.write.compaction
        trigger = int(comp.p_frame_trigger)
        keep = int(comp.keep_recent)
        sep = comp.separator

        p_rows = backend.fetchall(
            "SELECT gop_id, id, base_frame_id FROM memory_frames "
            f"WHERE {scope_sql()} AND frame_type = 'P' AND status = 'active' "
            "AND base_frame_id IS NOT NULL ORDER BY gop_id ASC, id ASC",
            eff_scope.as_tuple(),
        )
        by_gop: dict[str, dict[int, list[int]]] = {}
        for row in p_rows:
            by_gop.setdefault(str(row["gop_id"]), {}).setdefault(
                int(row["base_frame_id"]), []
            ).append(int(row["id"]))

        for gop_id, base_map in by_gop.items():
            has_candidate_group = False
            all_verified = True
            for base_id, p_ids in base_map.items():
                if len(p_ids) <= trigger:
                    continue
                try:
                    base = store.get_frame(base_id, scope=eff_scope)
                except KeyError:
                    continue
                if base.status != "active" or not is_recall_eligible(base):
                    continue
                p_frames = store.get_frames(p_ids, scope=eff_scope)
                compatible = [
                    p
                    for pid in p_ids
                    if (p := p_frames.get(pid)) is not None
                    and p.status == "active"
                    and can_merge_into(base, p)
                    and not store.frames_based_on(p.id, scope=eff_scope)
                ]
                if len(compatible) <= trigger:
                    continue
                older_frames = compatible[: len(compatible) - keep] if keep > 0 else compatible
                if not older_frames:
                    continue
                has_candidate_group = True
                older_bodies = [p.content for p in older_frames]
                merged_text = (
                    fold_builder(base.content, older_bodies)
                    if fold_builder is not None
                    else base.content + sep + sep.join(older_bodies)
                )
                if not verify_fact_recovery(merged_text, [base.content, *older_bodies]):
                    all_verified = False
                    break

            if not has_candidate_group:
                continue
            if all_verified:
                store.compact(gop_id, eff_cfg, scope=eff_scope)
                folded_gops.append(gop_id)
            else:
                skipped_fold_gops.append(gop_id)

    # --- Step C: Erasure-Aware sessions.summary Delta Refresh ---
    refreshed_session_gops: list[str] = []
    scrubbed_session_gops: list[str] = []
    session_rows = backend.fetchall(
        "SELECT gop_id, summary FROM sessions "
        f"WHERE {scope_sql()} AND (status = 'active' OR (summary IS NOT NULL AND summary != '')) "
        "ORDER BY id ASC",
        eff_scope.as_tuple(),
    )
    for row in session_rows:
        gop_id = str(row["gop_id"])
        current_summary = str(row["summary"]) if row["summary"] is not None else None
        units = store.reconstruct_gop_units(gop_id, scope=eff_scope)
        has_erased = (
            backend.fetchone(
                "SELECT 1 FROM memory_frames "
                f"WHERE {scope_sql()} AND gop_id = ? "
                "AND status IN ('forgotten', 'superseded', 'tombstoned', 'expired') LIMIT 1",
                (*eff_scope.as_tuple(), gop_id),
            )
            is not None
        )
        if not units:
            if current_summary is not None:
                update_session_summary(store.db, gop_id, None, scope=eff_scope)
                scrubbed_session_gops.append(gop_id)
            continue

        new_summary = _build_session_summary_from_units(units)
        if new_summary != current_summary:
            update_session_summary(store.db, gop_id, new_summary, scope=eff_scope)
            refreshed_session_gops.append(gop_id)
            if has_erased and current_summary is not None:
                scrubbed_session_gops.append(gop_id)

    return DreamAuditReport(
        scope=eff_scope,
        scanned_frames=scanned_frames,
        demoted_frame_ids=tuple(demoted_frame_ids),
        folded_gops=tuple(folded_gops),
        skipped_fold_gops=tuple(skipped_fold_gops),
        refreshed_session_gops=tuple(refreshed_session_gops),
        scrubbed_session_gops=tuple(scrubbed_session_gops),
    )


__all__ = [
    "DreamAuditReport",
    "run_dream_audit",
    "verify_fact_recovery",
]
