"""Unit tests for GluoMem int8 late-interaction codec and graduated Stage-1 evolved ranker."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from gluomem.search.evolved_ranker import (
    build_dated_index_text,
    extract_entities,
    extract_resolved_dates,
    parse_query_intent,
    score_char_bm25,
    score_word_bm25,
    select_passages_evolved,
)
from gluomem.search.late_interaction import (
    QuantizedMultiVector,
    TopKMultiVectorEncoder,
    cpu_maxsim_rerank_int8,
    cpu_maxsim_score_int8,
    normalize_maxsim_scores,
    quantize_token_matrix,
)


def test_int8_multivector_roundtrip_and_accuracy():
    rng = np.random.default_rng(7)
    doc_raw = rng.standard_normal((32, 256)).astype(np.float32)
    q_raw = rng.standard_normal((10, 256)).astype(np.float32)

    qmv = quantize_token_matrix(doc_raw, dim=128)
    assert qmv.n_tokens == 32
    assert qmv.dim == 128

    blob = qmv.to_bytes()
    # 8B header + 256B mean + 64B scales + 4096B int8 = 4424 bytes (~4.3 KB)
    assert len(blob) == 8 + 128 * 2 + 32 * 2 + 32 * 128

    restored = QuantizedMultiVector.from_bytes(blob)
    assert np.array_equal(restored.tokens_i8, qmv.tokens_i8)
    assert np.array_equal(restored.scales_f16, qmv.scales_f16)
    assert np.array_equal(restored.mean_f16, qmv.mean_f16)

    # Compare FP32 exact MaxSim vs Int8 MaxSim (error should be < 0.01)
    q_u = q_raw[:, :128]
    q_u = q_u / np.linalg.norm(q_u, axis=-1, keepdims=True)
    d_u = doc_raw[:, :128]
    d_u = d_u / np.linalg.norm(d_u, axis=-1, keepdims=True)
    exact = float((q_u @ d_u.T).max(axis=1).mean())
    approx = cpu_maxsim_score_int8(q_u, restored)
    assert abs(exact - approx) < 0.01

    batch = cpu_maxsim_rerank_int8(q_raw, [restored, restored], dim=128)
    assert batch.shape == (2,)
    assert batch[0] == pytest.approx(approx, abs=1e-5)


def test_topk_frame_vectors_use_role_specific_normalized_means(tmp_path, monkeypatch):
    snapshot = tmp_path / ("a" * 40)
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    encoder = TopKMultiVectorEncoder(snapshot, dim=64)
    doc_tokens = np.eye(64, dtype=np.float32)[:2]
    query_tokens = np.eye(64, dtype=np.float32)[2:3]
    monkeypatch.setattr(
        encoder,
        "encode_documents",
        lambda texts: [quantize_token_matrix(doc_tokens) for _ in texts],
    )
    monkeypatch.setattr(encoder, "encode_query", lambda _: query_tokens)
    assert encoder.embed_batch([]) == []
    assert np.allclose(encoder.embed("sample")[:2], [2**-0.5] * 2)
    assert np.array_equal(encoder.embed_query("sample"), query_tokens[0])
    assert encoder.fingerprint.revision == snapshot.name


def test_normalize_maxsim_scores():
    normed = normalize_maxsim_scores(np.array([0.4, 0.6, 0.8]))
    assert normed.tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert normalize_maxsim_scores(np.array([0.0, 0.0])).tolist() == [0.0, 0.0]


def test_resolved_dates_en_and_sr():
    anchor = date(2023, 5, 8)  # Monday
    en = extract_resolved_dates("I went hiking yesterday and saw her last Friday.", anchor)
    assert "2023-05-07" in en
    assert "2023-05-05" in en

    sr_lat = extract_resolved_dates("Bili smo juče na sastanku, a sledeći petak idemo.", anchor)
    assert "2023-05-07" in sr_lat
    assert "2023-05-12" in sr_lat

    sr_cyr = extract_resolved_dates("Био сам јуче у Београду, а сутра путујем.", anchor)
    assert "2023-05-07" in sr_cyr
    assert "2023-05-09" in sr_cyr
    assert "2023-05-05" in extract_resolved_dates("Предали смо мапу прошлог петка.", anchor)
    assert parse_query_intent("Када је Ана предала мапу?").is_temporal

    anchored = build_dated_index_text("[2023-05-08] Marko: Putovao sam juče.")
    assert "2023-05-07" in anchored


def test_evolved_selector_bridges_cross_session_entity_and_respects_budget():
    docs = [
        "[2023-05-01] Alice: I adopted a rescue greyhound named Zephyr.",
        "[2023-05-01] Bob: That is wonderful news!",
        "[2023-06-15] Alice: Zephyr won first place at the agility meet in Austin.",
        "[2023-07-01] Bob: The weather is quite sunny today.",
    ]
    dated = [build_dated_index_text(d) for d in docs]
    query = "Where did Alice's rescue greyhound win first place?"
    intent = parse_query_intent(query)
    lex = score_word_bm25(query, dated)
    c4 = score_char_bm25(query, dated)
    sem = np.array([0.85, 0.10, 0.90, 0.05], dtype=np.float64)
    sizes = [len(d.encode("utf-8")) + 1 for d in docs]
    ents = [extract_entities(d) for d in docs]
    skeys = ["s1", "s1", "s2", "s3"]
    is_user = [False, False, False, False]

    budget = sizes[0] + sizes[2] + 5
    chosen = select_passages_evolved(
        intent=intent,
        lex_dated=lex,
        char_s=c4,
        sem=sem,
        sizes=sizes,
        unit_entities=ents,
        session_keys=skeys,
        is_user=is_user,
        budget=budget,
    )
    assert sum(sizes[i] for i in chosen) <= budget
    assert 0 in chosen and 2 in chosen
    assert chosen == sorted(chosen)
