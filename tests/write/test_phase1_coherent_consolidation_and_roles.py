"""Phase 1 tests: coherent consolidation, role attribution, source binding, and outbox."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.config.app_config import AppConfig, load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.lifecycle import forget_memory, version_lineage
from gluomem.frames.provenance import get_frame_provenance
from gluomem.frames.review import review_memory
from gluomem.frames.store import FrameStore
from gluomem.harnesses.hooks import format_memory_context
from gluomem.harnesses.tools import TOOL_SPECS, MemoryToolPack
from gluomem.kg.graph import KnowledgeGraph
from gluomem.llm import (
    ConsolidationDecision,
    ExtractedClaimSpec,
    FakeExtractors,
    StoredCandidate,
)
from gluomem.search.hybrid import HybridSearch
from gluomem.service.app import create_app
from gluomem.service.jobs import JobQueue
from gluomem.service.worker import MemoryWorker
from gluomem.storage.db import MindDB
from gluomem.storage.scope import DEFAULT_SCOPE, MemoryScope
from gluomem.write.events import (
    SourceEvent,
    SourceEventMessage,
    commit_source_event,
    ingest_source_event,
    prepare_source_event,
)
from gluomem.write.source_binding import validate_quote_alignment


class _ScriptedSemanticEmbedder:
    """Deterministic embedder where mapped texts share a dedicated semantic axis."""

    def __init__(self, mapping: dict[str, list[float]], dim: int = 16) -> None:
        self._mapping = mapping
        self._dim = dim
        self._fallback = MockEmbedder(dim=dim)

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        if text in self._mapping:
            arr = np.zeros(self._dim, dtype=np.float32)
            vals = self._mapping[text]
            arr[: len(vals)] = vals
            norm = float(np.linalg.norm(arr))
            return arr / norm if norm > 0 else arr
        return self._fallback.embed(text)

    def embed(self, text: str) -> np.ndarray:
        return self._vec(text)

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [self._vec(t) for t in texts]


def test_history_0010_supersede_then_refine_same_target_in_one_event(
    frame_store: FrameStore, cfg: AppConfig
) -> None:
    """SUPERSEDE(44) followed by REFINE(44) in one SourceEvent creates a P-frame on new_i."""
    base_res = ingest_source_event(
        SourceEvent(
            event_id="evt-base-44",
            source_type="chat_turn",
            source_ref="session:h10",
            content="User works as a backend engineer at Acme Corp.",
        ),
        store=frame_store,
        cfg=cfg,
    )
    frame_44 = base_res.frames[0]

    ext = FakeExtractors(
        event_claims=[
            [
                ExtractedClaimSpec(
                    text="User works as a staff engineer at Globex Corp.",
                    kind="fact",
                    verbatim_span="I moved to Globex Corp as a staff engineer.",
                ),
                ExtractedClaimSpec(
                    text="User leads the Globex Corp storage reliability team.",
                    kind="fact",
                    verbatim_span="I lead their storage reliability team.",
                ),
            ]
        ],
        consolidation_decisions=[
            ConsolidationDecision(
                action="SUPERSEDE",
                target_frame_id=frame_44.id,
                rationale="Employer and title changed.",
            ),
            ConsolidationDecision(
                action="REFINE",
                target_frame_id=frame_44.id,
                rationale="Compatible role detail elaborating the same job record.",
            ),
        ],
        banner=False,
    )
    res = ingest_source_event(
        SourceEvent(
            event_id="evt-update-44",
            source_type="chat_turn",
            source_ref="session:h10",
            content=(
                "I moved to Globex Corp as a staff engineer. I lead their storage reliability team."
            ),
        ),
        store=frame_store,
        cfg=cfg,
        extractors=ext,
    )

    assert len(res.frames) == 2
    new_i, p_frame = res.frames
    assert new_i.frame_type == "I"
    assert new_i.status == "active"
    assert new_i.supersedes == frame_44.id

    old_reloaded = frame_store.get_frame(frame_44.id)
    assert old_reloaded.status == "superseded"
    assert old_reloaded.superseded_by == new_i.id

    assert p_frame.frame_type == "P"
    assert p_frame.status == "active"
    assert p_frame.base_frame_id == new_i.id
    assert p_frame.gop_id == new_i.gop_id


def test_duplicate_supersede_same_target_in_one_event_preserves_chain_and_payload(
    frame_store: FrameStore, mind_db: MindDB, cfg: AppConfig
) -> None:
    """Two SUPERSEDE(frame_78) claims in one event produce 78 -> f1 -> f2 without wiping payload."""
    frame_78 = ingest_source_event(
        SourceEvent(
            event_id="evt-base-78",
            source_type="chat_turn",
            source_ref="session:h78",
            content="Database connection pool max size is 20.",
        ),
        store=frame_store,
        cfg=cfg,
    ).frames[0]

    ext = FakeExtractors(
        event_claims=[
            [
                ExtractedClaimSpec(
                    text="Database connection pool max size is 50.",
                    kind="fact",
                    verbatim_span="We bumped the database connection pool max size to 50.",
                ),
                ExtractedClaimSpec(
                    text="Database connection pool max size is 80.",
                    kind="fact",
                    verbatim_span="Actually we raised the database connection pool max size to 80.",
                ),
            ]
        ],
        consolidation_decisions=[
            ConsolidationDecision(
                action="SUPERSEDE",
                target_frame_id=frame_78.id,
                rationale="Pool size updated to 50.",
            ),
            ConsolidationDecision(
                action="SUPERSEDE",
                target_frame_id=frame_78.id,
                rationale="Pool size updated further to 80.",
            ),
        ],
        banner=False,
    )
    res = ingest_source_event(
        SourceEvent(
            event_id="evt-update-78",
            source_type="chat_turn",
            source_ref="session:h78",
            content=(
                "We bumped the database connection pool max size to 50. "
                "Actually we raised the database connection pool max size to 80."
            ),
        ),
        store=frame_store,
        cfg=cfg,
        extractors=ext,
    )

    assert len(res.frames) == 1
    f2 = res.frames[0]
    assert f2.status == "active"
    assert f2.content == "Database connection pool max size is 80."

    chain = version_lineage(frame_store, f2.id)
    assert len(chain) == 3
    assert chain[0].id == frame_78.id
    assert chain[0].status == "superseded"
    assert chain[1].status == "superseded"
    assert chain[1].superseded_by == f2.id
    assert chain[2].id == f2.id
    assert chain[2].status == "active"

    cur_payload = mind_db.scalar(
        "SELECT payload_json FROM source_events WHERE id = ?", (res.event_row_id,)
    )
    assert cur_payload != "{}"
    assert "80" in str(cur_payload)


def test_supersede_then_noop_does_not_resurrect_stale_frame(
    frame_store: FrameStore, cfg: AppConfig
) -> None:
    """SUPERSEDE(frame_44) followed by NOOP(frame_44) does not resurrect stale frame 44."""
    frame_44 = ingest_source_event(
        SourceEvent(
            event_id="evt-sn-base",
            source_type="chat_turn",
            source_ref="session:sn",
            content="Primary region is us-east-1.",
        ),
        store=frame_store,
        cfg=cfg,
    ).frames[0]

    ext = FakeExtractors(
        event_claims=[
            [
                ExtractedClaimSpec(
                    text="Primary region is eu-central-1.",
                    kind="fact",
                    verbatim_span="We migrated our primary region to eu-central-1.",
                ),
                ExtractedClaimSpec(
                    text="Primary region was previously us-east-1.",
                    kind="fact",
                    verbatim_span="Our primary region used to be us-east-1.",
                ),
            ]
        ],
        consolidation_decisions=[
            ConsolidationDecision(
                action="SUPERSEDE",
                target_frame_id=frame_44.id,
                rationale="Region migrated.",
            ),
            ConsolidationDecision(
                action="NOOP",
                target_frame_id=frame_44.id,
                rationale="Refers to old superseded region.",
            ),
        ],
        banner=False,
    )
    res = ingest_source_event(
        SourceEvent(
            event_id="evt-sn-update",
            source_type="chat_turn",
            source_ref="session:sn",
            content=(
                "We migrated our primary region to eu-central-1. "
                "Our primary region used to be us-east-1."
            ),
        ),
        store=frame_store,
        cfg=cfg,
        extractors=ext,
    )

    assert len(res.frames) == 1
    assert res.frames[0].content == "Primary region is eu-central-1."
    active = [f for f in frame_store.all_frames() if f.status == "active"]
    assert [f.id for f in active] == [res.frames[0].id]
    assert frame_store.get_frame(frame_44.id).status == "superseded"


def test_noop_then_supersede_keeps_current_event_and_job_payloads_intact(
    frame_store: FrameStore, mind_db: MindDB, cfg: AppConfig
) -> None:
    """NOOP(frame_44) followed by SUPERSEDE(frame_44) removes 44 and keeps current payloads."""
    frame_44 = ingest_source_event(
        SourceEvent(
            event_id="evt-ns-base",
            source_type="chat_turn",
            source_ref="session:ns",
            content="Release day is Thursday.",
        ),
        store=frame_store,
        cfg=cfg,
    ).frames[0]

    queue = JobQueue(mind_db.backend)
    ev_update = SourceEvent(
        event_id="evt-ns-update",
        source_type="chat_turn",
        source_ref="session:ns",
        content="Release day is Thursday. Wait, we moved release day to Tuesday.",
    )
    job = queue.enqueue(
        DEFAULT_SCOPE,
        job_type="ingest_event",
        dedup_key="evt-ns-update:1",
        payload={
            "event_id": ev_update.event_id,
            "revision": 1,
            "source_type": "chat_turn",
            "source_ref": "session:ns",
            "content": ev_update.content,
        },
    )

    ext = FakeExtractors(
        event_claims=[
            [
                ExtractedClaimSpec(
                    text="Release day is Thursday.",
                    kind="fact",
                    verbatim_span="Release day is Thursday.",
                ),
                ExtractedClaimSpec(
                    text="Release day is Tuesday.",
                    kind="fact",
                    verbatim_span="Wait, we moved release day to Tuesday.",
                ),
            ]
        ],
        consolidation_decisions=[
            ConsolidationDecision(
                action="NOOP",
                target_frame_id=frame_44.id,
                rationale="Matches existing release day.",
            ),
            ConsolidationDecision(
                action="SUPERSEDE",
                target_frame_id=frame_44.id,
                rationale="Self-corrected to Tuesday.",
            ),
        ],
        banner=False,
    )
    res = ingest_source_event(ev_update, store=frame_store, cfg=cfg, extractors=ext)

    assert len(res.frames) == 1
    assert res.frames[0].content == "Release day is Tuesday."
    assert frame_44.id not in [f.id for f in res.frames]
    assert frame_store.get_frame(frame_44.id).status == "superseded"

    cur_event_payload = mind_db.scalar(
        "SELECT payload_json FROM source_events WHERE id = ?", (res.event_row_id,)
    )
    assert cur_event_payload != "{}"
    assert "Tuesday" in str(cur_event_payload)

    reloaded_job = queue.get_job(job.id)
    assert reloaded_job.payload != {}
    assert "Tuesday" in str(reloaded_job.payload.get("content", ""))


def test_intra_batch_self_correction_via_virtual_candidate_id(
    frame_store: FrameStore, cfg: AppConfig
) -> None:
    """Claim 0 ('Deploy on AWS') superseded by Claim 1 ('Wait, deploy on GCP') via virtual -1."""
    seen_candidates: list[list[StoredCandidate]] = []

    class _BatchSpyExtractors:
        def extract_event_claims(
            self, source_text: str, *, reference_date: Any = None
        ) -> list[ExtractedClaimSpec]:
            del source_text, reference_date
            return [
                ExtractedClaimSpec(
                    text="Deploy on AWS.",
                    kind="decision",
                    verbatim_span="Deploy on AWS.",
                ),
                ExtractedClaimSpec(
                    text="Deploy on GCP.",
                    kind="decision",
                    verbatim_span="Wait, deploy on GCP.",
                ),
            ]

        def consolidate_claim(
            self, new_claim: str, candidates: list[StoredCandidate]
        ) -> ConsolidationDecision:
            seen_candidates.append(list(candidates))
            assert any(c.frame_id == -1 and c.content == "Deploy on AWS." for c in candidates)
            assert new_claim == "Deploy on GCP."
            return ConsolidationDecision(
                action="SUPERSEDE",
                target_frame_id=-1,
                rationale="User self-corrected cloud provider from AWS to GCP.",
            )

    res = ingest_source_event(
        SourceEvent(
            event_id="evt-self-correct",
            source_type="chat_turn",
            source_ref="session:sc",
            content="Deploy on AWS. Wait, deploy on GCP.",
        ),
        store=frame_store,
        cfg=cfg,
        extractors=_BatchSpyExtractors(),  # type: ignore[arg-type]
    )

    assert len(seen_candidates) == 1
    assert len(res.frames) == 1
    assert res.frames[0].content == "Deploy on GCP."
    active = [f for f in frame_store.all_frames() if f.status == "active"]
    assert [f.content for f in active] == ["Deploy on GCP."]


@pytest.mark.parametrize("action", ["SUPERSEDE", "REFINE"])
def test_consolidation_decision_requires_target_frame_id(action: str) -> None:
    """KVAD-1415: SUPERSEDE and REFINE must reject target_frame_id=None at validation time."""
    with pytest.raises(ValidationError, match="requires a non-null target_frame_id"):
        ConsolidationDecision(action=action, target_frame_id=None, rationale="missing target")  # type: ignore[arg-type]


def test_hallucinated_target_frame_id_leaves_unrelated_frame_untouched(
    frame_store: FrameStore, cfg: AppConfig
) -> None:
    """A hallucinated target_frame_id not in offered candidates never scrubs unrelated DB frames."""
    unrelated = ingest_source_event(
        SourceEvent(
            event_id="evt-unrelated",
            source_type="chat_turn",
            source_ref="session:unrel",
            content="Completely unrelated secret orchid greenhouse temperature is 24C.",
        ),
        store=frame_store,
        cfg=cfg,
    ).frames[0]
    offered = ingest_source_event(
        SourceEvent(
            event_id="evt-offered",
            source_type="chat_turn",
            source_ref="session:offer",
            content="Deploy service port is 8080.",
        ),
        store=frame_store,
        cfg=cfg,
    ).frames[0]

    # Hallucinate target_frame_id=999 (and also test hallucinating `unrelated.id` if not offered).
    ext = FakeExtractors(
        event_claims=[
            [
                ExtractedClaimSpec(
                    text="Deploy service port is 9090.",
                    kind="fact",
                    verbatim_span="Deploy service port is 9090.",
                )
            ]
        ],
        consolidation_decisions=[
            ConsolidationDecision(
                action="SUPERSEDE",
                target_frame_id=999,
                rationale="Hallucinated ID 999.",
            )
        ],
        banner=False,
    )
    res = ingest_source_event(
        SourceEvent(
            event_id="evt-hallucinated",
            source_type="chat_turn",
            source_ref="session:offer",
            content="Deploy service port is 9090.",
        ),
        store=frame_store,
        cfg=cfg,
        extractors=ext,
    )

    assert len(res.frames) == 1
    assert res.frames[0].status == "candidate"
    assert frame_store.get_frame(unrelated.id).status == "active"
    assert frame_store.get_frame(offered.id).status == "active"


def test_candidate_starvation_fix_surfaces_semantic_target_via_knn_rrf(
    tmp_path: Path,
) -> None:
    """GM-04: 8 lexical distractors cannot starve a semantically matching KNN target."""
    distractors = [
        f"The user project milestone note number {i} tracks routine status." for i in range(8)
    ]
    semantic_target = "Canine companion named Biscuit enjoys morning park walks."
    incoming_claim = "The user project pet dog Biscuit prefers afternoon beach runs."

    vec_map = {
        semantic_target: [1.0, 0.0, 0.0, 0.0],
        incoming_claim: [0.99, 0.1, 0.0, 0.0],
    }
    for idx, text in enumerate(distractors):
        axis = [0.0] * 12
        axis[2 + idx] = 1.0
        vec_map[text] = axis

    embedder = _ScriptedSemanticEmbedder(vec_map, dim=16)
    db = MindDB(tmp_path / "starvation.mind", dim=16)
    cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
        }
    )
    store = FrameStore(db, embedder=embedder, chunking=cfg.chunking)

    for idx, text in enumerate(distractors):
        store.create_i_frame("gop-d", text, created_at=f"2026-01-0{idx + 1}T00:00:00")
    target_frame = store.create_i_frame("gop-t", semantic_target)

    captured_ids: list[int] = []

    class _CapturingExtractors:
        def extract_event_claims(
            self, source_text: str, *, reference_date: Any = None
        ) -> list[ExtractedClaimSpec]:
            del source_text, reference_date
            return [
                ExtractedClaimSpec(
                    text=incoming_claim,
                    kind="fact",
                    verbatim_span=incoming_claim,
                )
            ]

        def consolidate_claim(
            self, new_claim: str, candidates: list[StoredCandidate]
        ) -> ConsolidationDecision:
            del new_claim
            captured_ids.extend(c.frame_id for c in candidates)
            return ConsolidationDecision(
                action="SUPERSEDE",
                target_frame_id=target_frame.id,
                rationale="Updated walking routine.",
            )

    res = ingest_source_event(
        SourceEvent(
            event_id="evt-starve-check",
            source_type="chat_turn",
            source_ref="session:starve",
            content=incoming_claim,
        ),
        store=store,
        cfg=cfg,
        extractors=_CapturingExtractors(),  # type: ignore[arg-type]
    )
    assert target_frame.id in captured_ids
    assert store.get_frame(target_frame.id).status == "superseded"
    assert res.frames[0].supersedes == target_frame.id
    db.close()


def test_attributed_assistant_and_tool_roles_with_bracketed_and_auto_bound_ids(
    frame_store: FrameStore, cfg: AppConfig
) -> None:
    """Assistant turns map to agent_inferred and tool turns in chat_turn map to tool_verified."""
    seen_sources: list[str] = []

    class _RoleExtractors:
        def extract_event_claims(
            self, source_text: str, *, reference_date: Any = None
        ) -> list[ExtractedClaimSpec]:
            del reference_date
            seen_sources.append(source_text)
            return [
                ExtractedClaimSpec(
                    text="The assistant recommended Grilled Snapper with Mango Salsa.",
                    kind="fact",
                    verbatim_span="Grilled Snapper with Mango Salsa",
                    message_id="[s47t3]",
                ),
                ExtractedClaimSpec(
                    text="Menu API confirmed Grilled Snapper is gluten-free.",
                    kind="fact",
                    verbatim_span="gluten-free verified",
                    message_id=None,
                ),
            ]

        def consolidate_claim(
            self, new_claim: str, candidates: list[StoredCandidate]
        ) -> ConsolidationDecision:
            del new_claim, candidates
            return ConsolidationDecision(action="ADD")

    event = SourceEvent(
        event_id="evt-roles-47",
        source_type="chat_turn",
        source_ref="session:s47",
        messages=[
            SourceEventMessage(
                message_id="s47t2",
                role="user",
                content="What seafood dish do you recommend?",
                timestamp="2026-05-01T18:00:00Z",
            ),
            SourceEventMessage(
                message_id="s47t3",
                role="assistant",
                content="I recommend the Grilled Snapper with Mango Salsa tonight.",
                timestamp="2026-05-01T18:00:05Z",
            ),
            SourceEventMessage(
                message_id="s47t4",
                role="tool",
                content="Dish #42: Grilled Snapper — gluten-free verified.",
                timestamp="2026-05-01T18:00:06Z",
            ),
        ],
    )
    res = ingest_source_event(
        event,
        store=frame_store,
        cfg=cfg,
        extractors=_RoleExtractors(),  # type: ignore[arg-type]
    )

    assert "[s47t3] assistant:" in seen_sources[0]
    assert len(res.frames) == 2

    asst_frame, tool_frame = res.frames
    assert asst_frame.source == "agent_inferred"
    assert tool_frame.source == "tool_verified"

    asst_prov = get_frame_provenance(frame_store._backend, asst_frame.id)[0]
    assert asst_prov.message_id == "s47t3"
    assert asst_prov.message_role == "assistant"
    assert asst_prov.verbatim_span == "Grilled Snapper with Mango Salsa"
    assert asst_prov.span_verified is True
    assert asst_prov.observed_at == "2026-05-01T18:00:05"

    tool_prov = get_frame_provenance(frame_store._backend, tool_frame.id)[0]
    assert tool_prov.message_id == "s47t4"
    assert tool_prov.message_role == "tool"
    assert tool_prov.verbatim_span == "gluten-free verified"
    assert tool_prov.span_verified is True


def test_null_event_date_separation_and_non_fabricating_verbatim_span(
    frame_store: FrameStore, cfg: AppConfig
) -> None:
    """LLM event_date=None keeps frame.event_time=None while recording provenance.observed_at."""
    assert validate_quote_alignment("Primary port is 5432.", "5432") is True
    assert validate_quote_alignment("Primary port is 5432.", "54") is False
    assert validate_quote_alignment("O'Connor's café in eu-central-1.", "O'Connor's café") is True
    assert validate_quote_alignment("The category is big.", "cat") is False

    ext = FakeExtractors(
        event_claims=[
            [
                ExtractedClaimSpec(
                    text="User plans to visit the Holiday Market a week before Black Friday.",
                    kind="episode",
                    event_date=None,
                    verbatim_span="completely hallucinated non-existent quote",
                    message_id="m1",
                ),
                ExtractedClaimSpec(
                    text="User wants to buy handmade ornaments at the Holiday Market.",
                    kind="preference",
                    event_date=None,
                    verbatim_span="handmade ornaments",
                    message_id="m1",
                ),
            ]
        ],
        banner=False,
    )
    event = SourceEvent(
        event_id="evt-temporal-sep",
        source_type="chat_turn",
        source_ref="session:holiday",
        event_time="2023-12-10T00:00:00Z",
        messages=[
            SourceEventMessage(
                message_id="m1",
                role="user",
                content=(
                    "I went to the Holiday Market a week before Black Friday to look for "
                    "handmade ornaments."
                ),
                timestamp="2023-12-10T00:00:00Z",
            )
        ],
    )
    res = ingest_source_event(event, store=frame_store, cfg=cfg, extractors=ext)

    assert len(res.frames) == 2
    first_frame, second_frame = res.frames
    assert first_frame.event_time is None
    assert second_frame.event_time is None

    prov1 = get_frame_provenance(frame_store._backend, first_frame.id)[0]
    assert prov1.observed_at == "2023-12-10T00:00:00"
    assert prov1.verbatim_span == ""
    assert prov1.span_verified is False

    prov2 = get_frame_provenance(frame_store._backend, second_frame.id)[0]
    assert prov2.observed_at == "2023-12-10T00:00:00"
    assert prov2.verbatim_span == "handmade ornaments"
    assert prov2.span_verified is True


def test_cross_tx_concurrent_supersession_guards(frame_store: FrameStore, cfg: AppConfig) -> None:
    """Cross-tx supersession between Phase 1 and Phase 2 handles NOOP, SUPERSEDE, and REFINE."""
    base = ingest_source_event(
        SourceEvent(
            event_id="evt-cc-base",
            source_type="chat_turn",
            source_ref="session:cc",
            content="Staging cache backend is Redis 7.",
        ),
        store=frame_store,
        cfg=cfg,
    ).frames[0]

    # Phase 1 prepares three events targeting `base.id` while `base` is still active.
    prep_noop = prepare_source_event(
        SourceEvent(
            event_id="evt-cc-noop",
            source_type="chat_turn",
            source_ref="session:cc-noop",
            content="Staging cache backend is Redis 7.",
        ),
        store=frame_store,
        cfg=cfg,
        extractors=FakeExtractors(
            event_claims=[[ExtractedClaimSpec(text="Staging cache backend is Redis 7.")]],
            consolidation_decisions=[ConsolidationDecision(action="NOOP", target_frame_id=base.id)],
            banner=False,
        ),
    )
    prep_sup = prepare_source_event(
        SourceEvent(
            event_id="evt-cc-sup",
            source_type="chat_turn",
            source_ref="session:cc-sup",
            content="Staging cache backend is Dragonfly.",
        ),
        store=frame_store,
        cfg=cfg,
        extractors=FakeExtractors(
            event_claims=[[ExtractedClaimSpec(text="Staging cache backend is Dragonfly.")]],
            consolidation_decisions=[
                ConsolidationDecision(action="SUPERSEDE", target_frame_id=base.id)
            ],
            banner=False,
        ),
    )
    prep_ref = prepare_source_event(
        SourceEvent(
            event_id="evt-cc-ref",
            source_type="chat_turn",
            source_ref="session:cc-ref",
            content="Staging cache runs with TLS enabled.",
        ),
        store=frame_store,
        cfg=cfg,
        extractors=FakeExtractors(
            event_claims=[[ExtractedClaimSpec(text="Staging cache runs with TLS enabled.")]],
            consolidation_decisions=[
                ConsolidationDecision(action="REFINE", target_frame_id=base.id)
            ],
            banner=False,
        ),
    )

    # Another concurrent writer supersedes `base` with Valkey before Phase 2 commits!
    winner = ingest_source_event(
        SourceEvent(
            event_id="evt-cc-winner",
            source_type="chat_turn",
            source_ref="session:cc-win",
            content="Staging cache backend is Valkey 8.",
        ),
        store=frame_store,
        cfg=cfg,
        extractors=FakeExtractors(
            event_claims=[[ExtractedClaimSpec(text="Staging cache backend is Valkey 8.")]],
            consolidation_decisions=[
                ConsolidationDecision(action="SUPERSEDE", target_frame_id=base.id)
            ],
            banner=False,
        ),
    ).frames[0]
    assert winner.supersedes == base.id

    # 1. NOOP does NOT insert a duplicate active I-frame.
    res_noop = commit_source_event(prep_noop, store=frame_store)
    assert res_noop.frames == []

    # 2. SUPERSEDE holds incoming as candidate with conflicts_with=winner.id.
    res_sup = commit_source_event(prep_sup, store=frame_store)
    assert len(res_sup.frames) == 1
    assert res_sup.frames[0].status == "candidate"
    assert res_sup.frames[0].conflicts_with == winner.id

    # 3. REFINE attaches P-frame to winner.id!
    res_ref = commit_source_event(prep_ref, store=frame_store)
    assert len(res_ref.frames) == 1
    assert res_ref.frames[0].frame_type == "P"
    assert res_ref.frames[0].base_frame_id == winner.id


def test_http_async_outbox_stage_immediate_search_consolidate_and_idempotent_replay_after_forget(
    tmp_path: Path,
) -> None:
    """E2E: POST /v1/events (async) -> <20ms outbox search -> worker -> forget -> 202 replay."""
    cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
        }
    )
    db = MindDB(tmp_path / "e2e_outbox.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking)
    kg = KnowledgeGraph(db)
    app = create_app(db, store, cfg=cfg, service_key="secret")

    headers = {
        "Authorization": "Bearer secret",
        "X-GluoMem-Tenant": "egzakta",
        "X-GluoMem-Principal": "mikhail",
        "X-GluoMem-Namespace": "prod",
    }
    scope = MemoryScope("egzakta", "mikhail", "prod")
    event_body = {
        "event_id": "evt-http-outbox-1",
        "revision": 1,
        "source_type": "chat_turn",
        "source_ref": "session:http-1",
        "messages": [
            {
                "message_id": "u1",
                "role": "user",
                "content": "Our canary deployment region is Zurich eu-central-2.",
                "timestamp": "2026-11-29T10:00:00Z",
            }
        ],
        "async_mode": True,
    }

    with TestClient(app) as http:
        resp = http.post("/v1/events", headers=headers, json=event_body)
        assert resp.status_code == 202
        job_id = resp.json()["id"]

        # Immediate <20ms episodic outbox recall before worker runs.
        t0 = time.perf_counter()
        outbox_resp = http.post(
            "/v1/outbox:search",
            headers=headers,
            json={"query": "Zurich canary", "unconsolidated_only": True},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert outbox_resp.status_code == 200
        hits = outbox_resp.json()["hits"]
        assert len(hits) == 1
        assert "Zurich" in hits[0]["content"]
        assert hits[0]["consolidated"] is False
        assert elapsed_ms < 200.0  # generous CI ceiling; local search itself is <5ms

        # HybridSearch.search_with_outbox also returns the unconsolidated turn.
        search = HybridSearch(db, store, cfg, kg=kg)
        combined = search.search_with_outbox("Zurich canary", scope=scope)
        assert len(combined.outbox_hits) == 1

        # Worker consolidates the staged outbox event into active frames & marks consolidated.
        worker = MemoryWorker(db, store, cfg=cfg, kg=kg)
        done = worker.run_once()
        assert done is not None and done.id == job_id and done.status == "succeeded"

        # Unconsolidated outbox search is now empty; consolidated memory recall finds it.
        after_outbox = http.post(
            "/v1/outbox:search",
            headers=headers,
            json={"query": "Zurich canary", "unconsolidated_only": True},
        )
        assert after_outbox.status_code == 200
        assert after_outbox.json()["hits"] == []

        recalled = http.post(
            "/v1/memories:recall",
            headers=headers,
            json={"query": "Zurich canary"},
        )
        assert recalled.status_code == 200
        assert len(recalled.json()["hits"]) == 1
        frame_id = recalled.json()["hits"][0]["frame"]["id"]

        # Forget the memory (which redacts source_events.payload_json and memory_jobs.payload).
        forget_memory(store, frame_id, scope=scope)

        # Retrying the exact same POST /v1/events returns idempotent 202 (NOT 409!).
        replay = http.post("/v1/events", headers=headers, json=event_body)
        assert replay.status_code == 202
        assert replay.json()["id"] == job_id
    db.close()


def test_toolpack_memory_correct_records_conflicts_with_and_hooks_budget(
    tmp_path: Path,
) -> None:
    """memory_correct links conflicts_with so review accept supersedes; hooks pack whole lines."""
    recall_spec = next(s for s in TOOL_SPECS if s["name"] == "memory_recall")
    assert "precision" not in recall_spec["inputSchema"]["properties"]["profile"]["description"]

    cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
            "write.extraction_backend": "fake",
        }
    )
    scope = MemoryScope("egzakta", "alice", "ops")
    with EmbeddedMemoryClient.open(
        tmp_path / "tools_conflicts.mind",
        cfg=cfg,
        default_scope=scope,
        embedder=MockEmbedder(dim=16),
    ) as client:
        orig = client.ingest_event(
            event_id="orig-1",
            source_type="explicit_memory",
            source_ref="user:manual",
            content="Default SSH port is 22.",
            kind="fact",
            scope=scope,
        ).frames[0]
        pack = MemoryToolPack(client, default_scope=scope)
        proposed = pack.memory_correct(orig.id, "Default SSH port is 2222.")
        cand_id = proposed["frames"][0]["id"]
        assert proposed["frames"][0]["conflicts_with"] == orig.id

        accepted = review_memory(client.store, cand_id, action="accept", scope=scope)
        assert accepted.status == "active"
        assert accepted.supersedes == orig.id
        assert client.store.get_frame(orig.id, scope=scope).status == "superseded"

    # format_memory_context enriches provenance/time and packs whole lines under max_chars.
    sample_hits = [
        {
            "frame": {
                "id": 1,
                "kind": "fact",
                "source": "user_stated",
                "event_time": "2026-11-20T00:00:00",
                "content": "First concise fact.",
            }
        },
        {
            "frame": {
                "id": 2,
                "kind": "decision",
                "source": "tool_verified",
                "event_time": None,
                "content": "Second longer decision that should be dropped when budget is tight.",
            }
        },
    ]
    full_ctx = format_memory_context(sample_hits)
    assert "[1 | fact | user_stated | 2026-11-20T00:00:00] First concise fact." in full_ctx
    assert "[2 | decision | tool_verified] Second longer decision" in full_ctx

    first_only_len = len(format_memory_context(sample_hits[:1]))
    tight_ctx = format_memory_context(sample_hits, max_chars=first_only_len + 10)
    assert "First concise fact." in tight_ctx
    assert "Second longer" not in tight_ctx
    assert tight_ctx.startswith("<memory_context>\n")
    assert tight_ctx.endswith("\n</memory_context>")
    assert len(tight_ctx) <= first_only_len + 10


def test_worker_coalesced_session_burst_extracts_once(tmp_path: Path) -> None:
    """Coalesced worker burst extracts consecutive chat_turn jobs for one source_ref in one call."""
    cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
        }
    )
    db = MindDB(tmp_path / "burst.mind", dim=16)
    store = FrameStore(db, embedder=MockEmbedder(dim=16), chunking=cfg.chunking)
    kg = KnowledgeGraph(db)
    ext = FakeExtractors(banner=False)
    worker = MemoryWorker(
        db,
        store,
        cfg=cfg,
        kg=kg,
        extractors=ext,
        coalesce_session_bursts=True,
    )
    for idx, text in enumerate(
        (
            "Team uses Ruff for linting.",
            "Team uses Pyrefly for type checking.",
            "Team runs pytest in CI.",
        ),
        start=1,
    ):
        worker.queue.enqueue(
            DEFAULT_SCOPE,
            "ingest_event",
            f"burst-{idx}:1",
            {
                "event_id": f"burst-{idx}",
                "revision": 1,
                "source_type": "chat_turn",
                "source_ref": "session:burst-1",
                "messages": [{"message_id": "m1", "role": "user", "content": text}],
            },
        )

    processed = worker.run_until_empty()
    assert len(processed) == 3
    assert all(j.status == "succeeded" for j in processed)
    assert ext.calls["extract_event_claims"] == 1
    contents = {f.content for f in store.all_frames() if f.status == "active"}
    assert contents == {
        "Team uses Ruff for linting.",
        "Team uses Pyrefly for type checking.",
        "Team runs pytest in CI.",
    }
    db.close()
