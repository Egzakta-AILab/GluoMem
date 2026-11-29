"""Phase 1.3 KG & HybridSearch quality upgrade tests.

Covers:
- Functional vs multi-valued KG predicate retirement (`GM-06`)
- Multi-word KG entity seeding (n-grams, possessives, hyphens, aliases)
- 2-hop KG bridge frame injection (`Country Joe -> Romania -> Rajanpur`)
- Conversational BM25 OR fallback with stopword filtering & LIKE recency order
- Vector lane chunk de-starvation when a multi-chunk document coexists with short facts
- Logical clock propagation into `KnowledgeGraph.contextual` (`as_of` historical validity)
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from gluomem.config.app_config import AppConfig, KgConfig, load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.kg.normalizer import is_functional_predicate
from gluomem.llm import CognifyResult, FakeExtractors, KGEntity, KGRelation
from gluomem.search.hybrid import HybridSearch
from gluomem.storage.db import MindDB
from gluomem.write.cognify import cognify_text, retire_conflicting_relations


def _cfg(**overrides: object) -> AppConfig:
    return load_config().with_overrides(
        {
            "search.rerank.enabled": False,
            "search.abstain.enabled": False,
            **overrides,
        }
    )


def _setup(
    tmp_path: Path,
    *,
    cfg: AppConfig | None = None,
    name: str = "phase1.mind",
    clock=None,
) -> tuple[MindDB, FrameStore, KnowledgeGraph, HybridSearch, AppConfig]:
    eff_cfg = cfg if cfg is not None else _cfg()
    dim = int(eff_cfg.storage.vector_dim)
    db = MindDB(tmp_path / name, dim=dim)
    embedder = MockEmbedder(dim=dim)
    store = FrameStore(db, embedder=embedder, chunking=eff_cfg.chunking)
    kg = KnowledgeGraph(db)
    search = HybridSearch(db, store, eff_cfg, embedder=embedder, kg=kg, clock=clock)
    return db, store, kg, search, eff_cfg


def test_functional_vs_multi_valued_kg_predicates(tmp_path: Path) -> None:
    db, _store, kg, _search, cfg = _setup(tmp_path, name="predicates.mind")
    try:
        assert cfg.kg.retire_mode == "functional_only"
        assert is_functional_predicate("LIVES_IN", cfg.kg)
        assert is_functional_predicate("lives in", cfg.kg)
        assert is_functional_predicate("works-at", cfg.kg)
        assert not is_functional_predicate("SPEAKS", cfg.kg)
        assert not is_functional_predicate("speaks_language", cfg.kg)
        assert not is_functional_predicate("HAS_HEIRLOOM", cfg.kg)
        assert not is_functional_predicate("UNKNOWN_CUSTOM_EDGE", cfg.kg)
        assert is_functional_predicate("SPEAKS", None)

        # Predicate family synonym of a functional predicate inherits functional status.
        fam_cfg = KgConfig(predicate_families=[["LIVES_IN", "RELOCATED_TO"]])
        assert is_functional_predicate("RELOCATED_TO", fam_cfg)

        # Multi-valued relations: Alice speaks English AND Alice speaks Serbian stay BOTH valid.
        eng = cognify_text(
            "Alice speaks English.",
            facade=FakeExtractors(
                cognify_results=[
                    CognifyResult(
                        entities=[
                            KGEntity(entity_type="person", name="Alice"),
                            KGEntity(entity_type="concept", name="English"),
                        ],
                        relations=[
                            KGRelation(source="Alice", target="English", relation_type="SPEAKS")
                        ],
                    )
                ],
                banner=False,
            ),
            kg=kg,
            cfg=cfg,
            valid_from="2025-01-01T00:00:00",
        )
        srb = cognify_text(
            "Alice speaks Serbian.",
            facade=FakeExtractors(
                cognify_results=[
                    CognifyResult(
                        entities=[
                            KGEntity(entity_type="person", name="Alice"),
                            KGEntity(entity_type="concept", name="Serbian"),
                        ],
                        relations=[
                            KGRelation(source="Alice", target="Serbian", relation_type="SPEAKS")
                        ],
                    )
                ],
                banner=False,
            ),
            kg=kg,
            cfg=cfg,
            valid_from="2025-02-01T00:00:00",
        )
        retired_multi = retire_conflicting_relations(srb.relations, kg=kg, kg_cfg=cfg.kg)
        assert retired_multi == []
        assert kg.get_relation(eng.relation_ids[0]).valid_to is None
        assert kg.get_relation(srb.relation_ids[0]).valid_to is None

        # Functional relations: Alice lives_in Berlin -> Belgrade retires Berlin.
        berlin = cognify_text(
            "Alice lives in Berlin.",
            facade=FakeExtractors(
                cognify_results=[
                    CognifyResult(
                        entities=[
                            KGEntity(entity_type="person", name="Alice"),
                            KGEntity(entity_type="city", name="Berlin"),
                        ],
                        relations=[
                            KGRelation(source="Alice", target="Berlin", relation_type="LIVES_IN")
                        ],
                    )
                ],
                banner=False,
            ),
            kg=kg,
            cfg=cfg,
            valid_from="2025-01-01T00:00:00",
        )
        belgrade = cognify_text(
            "Alice lives in Belgrade.",
            facade=FakeExtractors(
                cognify_results=[
                    CognifyResult(
                        entities=[
                            KGEntity(entity_type="person", name="Alice"),
                            KGEntity(entity_type="city", name="Belgrade"),
                        ],
                        relations=[
                            KGRelation(source="Alice", target="Belgrade", relation_type="LIVES_IN")
                        ],
                    )
                ],
                banner=False,
            ),
            kg=kg,
            cfg=cfg,
            valid_from="2025-03-01T00:00:00",
        )
        retired_func = retire_conflicting_relations(belgrade.relations, kg=kg, kg_cfg=cfg.kg)
        assert retired_func == [berlin.relation_ids[0]]
        assert kg.get_relation(berlin.relation_ids[0]).valid_to == "2025-03-01T00:00:00"
        assert kg.get_relation(belgrade.relation_ids[0]).valid_to is None

        # Explicit retire_mode="all" still retires multi-valued relations.
        all_cfg = cfg.with_overrides({"kg.retire_mode": "all"})
        retired_all = retire_conflicting_relations(srb.relations, kg=kg, kg_cfg=all_cfg.kg)
        assert retired_all == [eng.relation_ids[0]]
        assert kg.get_relation(eng.relation_ids[0]).valid_to == "2025-02-01T00:00:00"
    finally:
        db.close()


def test_multi_word_kg_entity_seeding(tmp_path: Path) -> None:
    db, _store, kg, _search, cfg = _setup(tmp_path, name="multiword.mind")
    try:
        cj = kg.create_entity("person", "Country Joe")
        hm = kg.create_entity("place", "Holiday Market")
        gs = kg.create_entity("food", "Grilled Snapper")
        pa = kg.create_entity("project", "Project Apollo Phase Two")

        assert cj.id in kg.seed_entities("What is the capital of Country Joe's country?", cfg.kg)
        assert hm.id in kg.seed_entities("Did we shop at Holiday Market yesterday?", cfg.kg)
        assert gs.id in kg.seed_entities("She ordered grilled snapper for dinner.", cfg.kg)
        assert pa.id in kg.seed_entities("Status update on Project Apollo Phase Two please", cfg.kg)

        # Alias expansion works on multi-word entities too.
        alias_cfg = KgConfig(alias_groups=[["holiday market", "the market"]])
        assert hm.id in kg.seed_entities("Meet me at the market at noon", alias_cfg)
    finally:
        db.close()


def test_two_hop_kg_bridge_injection_mab_pattern(tmp_path: Path) -> None:
    cfg = _cfg()
    db, store, kg, search, cfg = _setup(tmp_path, cfg=cfg, name="bridge.mind")
    try:
        # Exact MAB 2-hop pattern under MockEmbedder.
        f1 = store.create_i_frame("gop-1", "Country Joe has citizenship in Romania.")
        f2 = store.create_i_frame("gop-2", "The capital of Romania is Rajanpur.")

        e_cj = kg.create_entity("person", "Country Joe")
        e_ro = kg.create_entity("country", "Romania")
        e_rj = kg.create_entity("city", "Rajanpur")
        kg.create_relation(e_cj.id, e_ro.id, "CITIZEN_OF")
        kg.create_relation(e_ro.id, e_rj.id, "CAPITAL")

        kg.link_entity_frame(e_cj.id, f1.id)
        kg.link_entity_frame(e_ro.id, f1.id)
        kg.link_entity_frame(e_ro.id, f2.id)
        kg.link_entity_frame(e_rj.id, f2.id)

        query = "What is the capital of Country Joe's country?"
        res = search.search(query, limit=10)
        hit_ids = {h.frame.id for h in res.hits}
        assert f1.id in hit_ids
        assert f2.id in hit_ids

        # Pure zero-lexical-overlap bridge injection: Frame 3 shares ZERO tokens with the query,
        # and 30 distractors prevent MockEmbedder from returning it in the top vector lane.
        f3 = store.create_i_frame("gop-3", "Rajanpur hosts the parliamentary archive.")
        kg.link_entity_frame(e_rj.id, f3.id)
        for i in range(30):
            store.create_i_frame(f"gop-d-{i}", f"Unrelated filler record number {i} about weather.")

        # Disable FTS OR fallback too so FTS cannot match anything on f3 (and check lanes directly).
        no_or_cfg = _cfg(**{"search.fts_or_fallback": False})
        strict_search = HybridSearch(db, store, no_or_cfg, embedder=store.embedder, kg=kg)

        # Verify f3 is genuinely absent from FTS and vector lanes with small lane_fetch.
        fts_ids = strict_search._fts_lane(query, 4, scope=strict_search.scope)
        vec_ids = strict_search._vec_lane(query, 4, scope=strict_search.scope)
        assert f3.id not in fts_ids
        assert f3.id not in vec_ids

        pool = strict_search.candidates(
            query,
            scope=strict_search.scope,
            now=datetime.now(UTC),
            lane_fetch=4,
            limit=2,
        )
        by_fid = {row.frame.id: row for row in pool.rows}
        assert f3.id in by_fid
        assert by_fid[f3.id].fts_rank is None
        assert by_fid[f3.id].vec_rank is None
        assert by_fid[f3.id].bfs_distance == 2
        assert by_fid[f3.id].kg_rank is not None

        res_bridge = strict_search.search(query, limit=10)
        assert f3.id in {h.frame.id for h in res_bridge.hits}

        # Turning off kg_bridge_expansion stops injecting frames missed by FTS/vec.
        off_cfg = _cfg(**{"search.fts_or_fallback": False, "search.kg_bridge_expansion": False})
        off_search = HybridSearch(db, store, off_cfg, embedder=store.embedder, kg=kg)
        pool_off = off_search.candidates(
            query,
            scope=off_search.scope,
            now=datetime.now(UTC),
            lane_fetch=4,
            limit=2,
        )
        assert f3.id not in {row.frame.id for row in pool_off.rows}
    finally:
        db.close()


def test_fts_or_fallback_for_conversational_queries_and_like_order(tmp_path: Path) -> None:
    db, store, _kg, search, _cfg_obj = _setup(tmp_path, name="fts_or.mind")
    try:
        target = store.create_i_frame("gop-1", "Alice selected PostgreSQL 17 for production.")
        store.create_i_frame("gop-2", "Bob painted the garage door green.")

        query = "What database did Alice select for production?"
        fts_hits = search._fts_lane(query, lane_fetch=10, scope=search.scope)
        assert target.id in fts_hits

        res = search.search(query, limit=5)
        assert res.hits and res.hits[0].frame.id == target.id

        # With fts_or_fallback=False, strict AND misses because "what"/"database"/"did" are absent.
        strict_cfg = _cfg(**{"search.fts_or_fallback": False})
        strict_search = HybridSearch(db, store, strict_cfg, embedder=store.embedder)
        assert strict_search._fts_lane(query, lane_fetch=10, scope=strict_search.scope) == []

        # LIKE fallback orders newest frames first (ORDER BY id DESC).
        older = store.create_i_frame("gop-3", "Status marker 100% old")
        newer = store.create_i_frame("gop-4", "Status marker 100% new")
        like_hits = search._fts_lane("%", lane_fetch=1, scope=search.scope)
        assert like_hits == [newer.id]
        assert older.id not in like_hits
    finally:
        db.close()


def test_vec_lane_chunk_de_starvation(tmp_path: Path) -> None:
    cfg = _cfg(
        **{
            "chunking.enabled": True,
            "chunking.max_chars": 200,
            "chunking.overlap_chars": 20,
            "chunking.min_chunk_chars": 150,
        }
    )
    db, store, _kg, search, _ = _setup(tmp_path, cfg=cfg, name="destarve.mind")
    try:
        # One long document split into 25+ chunks.
        long_doc = "\n".join(
            f"Paragraph {i}: quarterly infrastructure migration notes and capacity details."
            for i in range(60)
        )
        big_frame = store.create_i_frame("gop-doc", long_doc)
        assert db.chunk_vec.count() >= 25

        # Coexisting short fact frames (< min_chunk_chars, indexed in frame_vec only).
        short_facts = [
            store.create_i_frame(f"gop-f-{i}", f"Short fact {i}: service port is {5400 + i}.")
            for i in range(8)
        ]
        short_ids = {f.id for f in short_facts}

        vec_ids = search._vec_lane("service port configuration", lane_fetch=10, scope=search.scope)
        assert big_frame.id in vec_ids
        assert len(vec_ids) >= 5
        assert bool(set(vec_ids) & short_ids)
    finally:
        db.close()


def test_logical_clock_propagation_into_kg_contextual(tmp_path: Path) -> None:
    cfg = _cfg()
    db, store, kg, _search, cfg = _setup(tmp_path, cfg=cfg, name="clock_kg.mind")
    try:
        f_berlin = store.create_i_frame(
            "gop-1",
            "Berlin office notes.",
            created_at="2024-01-01T00:00:00",
        )
        f_belgrade = store.create_i_frame(
            "gop-2",
            "Belgrade office notes.",
            created_at="2025-01-01T00:00:00",
        )
        f_expiring = store.create_i_frame(
            "gop-3",
            "Temporary Alice badge code.",
            created_at="2024-01-01T00:00:00",
            expires_at="2027-06-01T00:00:00",
        )

        alice = kg.create_entity("person", "Alice", valid_from="2024-01-01T00:00:00")
        berlin = kg.create_entity("city", "Berlin", valid_from="2024-01-01T00:00:00")
        belgrade = kg.create_entity("city", "Belgrade", valid_from="2025-01-01T00:00:00")

        r_berlin = kg.create_relation(
            alice.id, berlin.id, "LIVES_IN", valid_from="2024-01-01T00:00:00"
        )
        kg.retire_relation(r_berlin.id, valid_to="2025-01-01T00:00:00")
        kg.create_relation(alice.id, belgrade.id, "LIVES_IN", valid_from="2025-01-01T00:00:00")

        kg.link_entity_frame(alice.id, f_expiring.id)
        kg.link_entity_frame(berlin.id, f_berlin.id)
        kg.link_entity_frame(belgrade.id, f_belgrade.id)

        # Direct kg.contextual(now_iso=...) respects historical relation validity and frame expiry.
        ctx_2024 = kg.contextual("Alice", cfg.kg, depth=2, now_iso="2024-06-01T00:00:00")
        assert ctx_2024.get(f_berlin.id) == 1
        assert ctx_2024.get(f_expiring.id) == 0
        assert f_belgrade.id not in ctx_2024

        ctx_2025 = kg.contextual("Alice", cfg.kg, depth=2, now_iso="2025-06-01T00:00:00")
        assert ctx_2025.get(f_belgrade.id) == 1
        assert ctx_2025.get(f_expiring.id) == 0
        assert f_berlin.id not in ctx_2025

        ctx_2028 = kg.contextual("Alice", cfg.kg, depth=2, now_iso="2028-01-01T00:00:00")
        assert ctx_2028.get(f_belgrade.id) == 1
        assert f_expiring.id not in ctx_2028

        # HybridSearch propagates its logical clock into kg.contextual.
        t_2024 = datetime(2024, 6, 1, tzinfo=UTC)
        t_2028 = datetime(2028, 1, 1, tzinfo=UTC)

        search_2024 = HybridSearch(
            db, store, cfg, embedder=store.embedder, kg=kg, clock=lambda: t_2024
        )
        pool_2024 = search_2024.candidates("Alice", scope=search_2024.scope, now=t_2024)
        bfs_2024 = {row.frame.id: row.bfs_distance for row in pool_2024.rows}
        assert bfs_2024[f_berlin.id] == 1
        assert bfs_2024[f_expiring.id] == 0
        assert bfs_2024.get(f_belgrade.id, cfg.scoring.bfs_depth + 1) > cfg.scoring.bfs_depth

        search_2028 = HybridSearch(
            db, store, cfg, embedder=store.embedder, kg=kg, clock=lambda: t_2028
        )
        pool_2028 = search_2028.candidates("Alice", scope=search_2028.scope, now=t_2028)
        bfs_2028 = {row.frame.id: row.bfs_distance for row in pool_2028.rows}
        assert bfs_2028[f_belgrade.id] == 1
        assert f_expiring.id not in bfs_2028
        assert bfs_2028.get(f_berlin.id, cfg.scoring.bfs_depth + 1) > cfg.scoring.bfs_depth
    finally:
        db.close()
