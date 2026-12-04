"""Multilingual Serbian (Cyrillic, Latin with diacritics, ASCII-folded) and English FTS tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gluomem.config.app_config import load_config
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.search.hybrid import HybridSearch
from gluomem.search.multilingual import (
    cyrillic_to_latin,
    expand_fts5_query,
    fold_diacritics,
    fold_multilingual_text,
    fold_query_text,
    fold_to_ascii,
)
from gluomem.search.sanitize import sanitize
from gluomem.storage.db import MindDB
from gluomem.storage.postgres_backend import PgTsVectorStore
from gluomem.storage.scope import MemoryScope


def test_cyrillic_latin_and_ascii_folding_primitives() -> None:
    cyr = "Састанак у Београду: извештај је послао Ђорђе Човић за џеп и љубав."
    lat = cyrillic_to_latin(cyr)
    assert "Beogradu" in lat
    assert "izveštaj" in lat
    assert "Đorđe" in lat
    assert "Čović" in lat
    assert "džep" in lat
    assert "ljubav" in lat

    folded = fold_diacritics(lat)
    assert "izvestaj" in folded
    assert "Djordje" in folded
    assert "Covic" in folded
    assert "dzep" in folded

    assert fold_to_ascii("Ђорђе извештај Београд") == "djordje izvestaj beograd"
    assert fold_to_ascii("Đorđe izveštaj Beograd") == "djordje izvestaj beograd"
    assert fold_to_ascii("Djordje izvestaj Beograd") == "djordje izvestaj beograd"

    idx_text = fold_multilingual_text("Састанак у Београду: извештај је послао Ђорђе")
    expected_tokens = (
        "београду",
        "beogradu",
        "извештај",
        "izveštaj",
        "izvestaj",
        "ђорђе",
        "đorđe",
        "djordje",
        "dorde",
    )
    for expected in expected_tokens:
        assert expected in idx_text.split()


@pytest.mark.parametrize(
    ("stored_script", "stored_text"),
    [
        (
            "cyrillic",
            "Квартални извештај за пројекат Београд потписао је Ђорђе Петровић.",
        ),
        (
            "latin_diacritic",
            "Kvartalni izveštaj za projekat Beograd potpisao je Đorđe Petrović.",
        ),
        (
            "ascii_folded",
            "Kvartalni izvestaj za projekat Beograd potpisao je Djordje Petrovic.",
        ),
    ],
)
@pytest.mark.parametrize(
    ("query_script", "query_text"),
    [
        ("cyrillic", "Београд извештај Ђорђе"),
        ("latin_diacritic", "Beograd izveštaj Đorđe"),
        ("ascii_folded", "Beograd izvestaj Djordje"),
    ],
)
def test_sqlite_cross_script_serbian_fts_and_hybrid_search(
    tmp_path: Path,
    stored_script: str,
    stored_text: str,
    query_script: str,
    query_text: str,
) -> None:
    cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
        }
    )
    scope = MemoryScope("egzakta", "mikhail", "personal")
    db = MindDB(tmp_path / f"{stored_script}_{query_script}.mind", dim=16)
    emb = MockEmbedder(dim=16)
    store = FrameStore(db, embedder=emb, scope=scope)

    target = store.create_i_frame("gop-sr", stored_text, scope=scope)
    _distractor = store.create_i_frame(
        "gop-other",
        "Unrelated deployment log for cluster us-east-1.",
        scope=scope,
    )

    sanitized = sanitize(query_text)
    fts_ids = db.fts.search(sanitized, limit=5, scope=scope)
    assert target.id in fts_ids

    hs = HybridSearch(db, store, cfg, embedder=emb, scope=scope)
    res = hs.search(query_text, limit=5, scope=scope)
    assert [h.frame.id for h in res.hits][:1] == [target.id]

    assert store.index_state(target.id).ready
    db.close()


def test_sqlite_like_fallback_matches_across_scripts(tmp_path: Path) -> None:
    scope = MemoryScope("egzakta", "mikhail", "personal")
    db = MindDB(tmp_path / "like.mind", dim=16)
    emb = MockEmbedder(dim=16)
    store = FrameStore(db, embedder=emb, scope=scope)

    f_cyr = store.create_i_frame("gop-1", "Поверљиви извештај Ђорђе", scope=scope)
    assert db.fts.search_like(["izvestaj", "djordje"], limit=5, scope=scope) == [f_cyr.id]
    assert db.fts.search_like(["извештај", "Ђорђе"], limit=5, scope=scope) == [f_cyr.id]
    db.close()


def test_english_stemming_and_technical_tokens_preserved(tmp_path: Path) -> None:
    cfg = load_config().with_overrides(
        {
            "components.allow_fake": True,
            "embedding.model": "mock",
            "models.mock.dim": 16,
            "storage.vector_dim": 16,
        }
    )
    db = MindDB(tmp_path / "en.mind", dim=16)
    emb = MockEmbedder(dim=16)
    store = FrameStore(db, embedder=emb)

    f1 = store.create_i_frame(
        "gop-en",
        "The worker service was running GPT-4 v1.2.3 on node.alpha.",
    )
    # Porter stemming: 'run' matches 'running', technical tokens stay intact
    assert f1.id in db.fts.search(sanitize("run GPT-4 v1.2.3"), limit=5)

    hs = HybridSearch(db, store, cfg, embedder=emb)
    res = hs.search("run GPT-4 v1.2.3", limit=5)
    assert any(h.frame.id == f1.id for h in res.hits)
    db.close()


def test_postgres_tsvector_store_combines_simple_folded_and_english_queries() -> None:
    executed: list[tuple[str, tuple[Any, ...]]] = []

    class _FakePgBackend:
        dialect = "postgres"

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            executed.append((sql, tuple(params)))

        def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
            executed.append((sql, tuple(params)))
            return [{"rowid": 42}]

        def commit(self) -> None:
            pass

    backend = _FakePgBackend()
    pg_fts = PgTsVectorStore(backend)  # type: ignore[arg-type]
    scope = MemoryScope("egzakta", "mikhail", "workspace")

    pg_fts.upsert(42, "Извештај за Београд је послао Ђорђе.")
    upsert_sql, upsert_params = executed[-1]
    assert "INSERT INTO memory_frames_fts(rowid, content, folded_content)" in upsert_sql
    assert upsert_params[0] == 42
    assert "izvestaj" in upsert_params[2]
    assert "beograd" in upsert_params[2]
    assert "djordje" in upsert_params[2]

    for query in (
        "Београд извештај Ђорђе",
        "Beograd izveštaj Đorđe",
        "Beograd izvestaj Djordje",
    ):
        pg_fts.search(sanitize(query), limit=5, scope=scope, now_iso="2026-06-01T00:00:00")
        search_sql, search_params = executed[-1]
        assert "to_tsquery('simple', ?)" in search_sql
        assert "plainto_tsquery('english', ?)" in search_sql
        assert search_params[0] == fold_query_text(query)
        assert search_params[2:5] == ("egzakta", "mikhail", "workspace")

    assert "'beograd'" in fold_query_text("Београд извештај Ђорђе")
    assert expand_fts5_query(sanitize("GPT-4 v1.2.3")) == '"gpt-4" AND "v1.2.3"'


@pytest.mark.parametrize(
    "forms",
    [
        ("Beograd", "Београд"),
        ("Đorđe", "Djordje", "Dorde", "Ђорђе"),
        ("Ljiljana", "ǈiljana", "Љиљана", "LJiljana"),
        ("Džep", "ǅep", "Џеп", "Dzep"),
        ("Njegoš", "ǋegoš", "Његош", "Njegos"),
    ],
)
def test_sqlite_variants_match_symmetrically_in_both_directions(
    forms: tuple[str, ...], tmp_path: Path
) -> None:
    with MindDB(tmp_path / "variants.mind", dim=16) as db:
        store = FrameStore(db, embedder=MockEmbedder(dim=16))
        frames = [store.create_i_frame(f"g{i}", form) for i, form in enumerate(forms)]
        for query in forms:
            assert set(db.fts.search(sanitize(query), limit=10)) == {frame.id for frame in frames}


def test_postgres_query_expression_quotes_user_words_and_folds_scripts() -> None:
    assert fold_query_text("or -x") == "('or') & ('x')"
    folded = fold_query_text("Beograd Đorđe")
    assert "'beograd'" in folded
    assert "'djordje'" in folded
    assert "'dorde'" in folded
    assert cyrillic_to_latin("Љ Њ Џ") == "Lj Nj Dž"
    assert fold_to_ascii("ǅ ǈ ǋ") == "dz lj nj"
    assert expand_fts5_query(sanitize("one two")) == '"one" AND "two"'


def test_match_any_ors_terms_in_both_dialects(tmp_path: Path) -> None:
    assert fold_query_text("one two", match_any=True) == "('one') | ('two')"
    assert expand_fts5_query(sanitize("one two"), match_any=True) == '"one" OR "two"'

    with MindDB(tmp_path / "any.mind", dim=16) as db:
        store = FrameStore(db, embedder=MockEmbedder(dim=16))
        both = store.create_i_frame("g1", "Главни трезор Београд")
        one = store.create_i_frame("g2", "Rezervni trezor Nis")
        store.create_i_frame("g3", "unrelated note")
        query = sanitize("glavni trezor beograd")
        assert db.fts.search(query, limit=10) == [both.id]
        assert db.fts.search(query, limit=10, match_any=True) == [both.id, one.id]


def test_postgres_match_any_uses_only_the_folded_or_query() -> None:
    executed: list[tuple[str, tuple[Any, ...]]] = []

    class _FakePgBackend:
        dialect = "postgres"

        def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
            executed.append((sql, tuple(params)))
            return []

    pg_fts = PgTsVectorStore(_FakePgBackend())  # type: ignore[arg-type]
    pg_fts.search(sanitize("trezor beograd"), limit=5, match_any=True)
    sql, params = executed[-1]
    assert "plainto_tsquery" not in sql
    assert params[0] == fold_query_text("trezor beograd", match_any=True)
    assert " | " in params[0]


def test_cross_language_question_reaches_english_claims_only_through_or_fallback(
    tmp_path: Path,
) -> None:
    """A Serbian question against claims the writer stored in English.

    No question word appears in the claim except the identifier, so the strict AND query
    returns nothing and the lexical lane depends entirely on ``search.fts_or_fallback``. In
    MemoryBench-KVARK (Serbian notes and questions, English claims) strict AND returned no
    frames for every one of 5,281 questions.
    """
    base = {"search.rerank.enabled": False, "search.abstain.enabled": False}
    with MindDB(tmp_path / "cross.mind", dim=16) as db:
        store = FrameStore(db, embedder=MockEmbedder(dim=16))
        target = store.create_i_frame("g1", "The budget of project P-014 is 120000 EUR.")
        other = store.create_i_frame("g2", "The status of project P-022 is active.")
        store.create_i_frame("g3", "Vendor V-007 delivered the hardware.")
        query = "Koliki je budžet projekta P-014 danas?"

        fallback = HybridSearch(
            db, store, load_config().with_overrides(base), embedder=store.embedder
        )
        hits = fallback._fts_lane(query, lane_fetch=10, scope=fallback.scope)
        assert hits and hits[0] == target.id
        assert other.id not in hits

        strict_cfg = load_config().with_overrides({**base, "search.fts_or_fallback": False})
        strict = HybridSearch(db, store, strict_cfg, embedder=store.embedder)
        assert strict._fts_lane(query, lane_fetch=10, scope=strict.scope) == []
