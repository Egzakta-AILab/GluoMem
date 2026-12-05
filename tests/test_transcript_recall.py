import json
from pathlib import Path

import pytest

from gluomem.client.sdk import EmbeddedMemoryClient, GluoMemApiError
from gluomem.harnesses.tools import MemoryToolPack
from gluomem.storage.scope import MemoryScope


@pytest.fixture
def transcript_client(tmp_path, cfg, frame_store):
    source_first = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    with EmbeddedMemoryClient.open(
        tmp_path / "transcript.mind",
        cfg=source_first,
        embedder=frame_store.embedder,
        extractors=None,
    ) as client:
        yield client


def _ingest(client, scope, event_id, content, *, revision=1, require_review=False, when=None):
    return client.ingest_event(
        scope=scope,
        event_id=event_id,
        revision=revision,
        source_ref=f"{event_id}:r{revision}",
        source_type="chat_turn",
        messages=[{"message_id": event_id, "role": "user", "content": content, "timestamp": when}],
        event_time=when,
        require_review=require_review,
    )


def test_scoped_current_witnesses_and_correction(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "project")
    other_scopes = [
        MemoryScope("other-team", "sam", "project"),
        MemoryScope("team", "other-person", "project"),
        MemoryScope("team", "sam", "other-project"),
    ]
    initial = _ingest(client, scope, "initial", "The hinge uses a screw.")
    foreign = [
        _ingest(client, other, "initial", f"A hinge uses a secret part {i}.")
        for i, other in enumerate(other_scopes)
    ]
    pending = _ingest(client, scope, "draft", "The hinge may use a pin.", require_review=True)
    previous = initial.source_event_row_id
    admitted = [previous, pending.source_event_row_id, *(r.source_event_row_id for r in foreign)]

    assert client.recall_transcript("hinge", scope=scope, source_event_row_ids=admitted) == (
        "The hinge uses a screw."
    )
    correction = client.correct_memory(
        initial.frames[0].id, "The hinge uses a bolt.", retain_history=True, scope=scope
    )
    replacement = correction.replacement_frame.provenance[0].source_event_id
    assert replacement is not None
    assert client.recall_transcript("hinge", scope=scope, source_event_row_ids=admitted) == ""
    admitted.append(replacement)
    assert client.recall_transcript("hinge", scope=scope, source_event_row_ids=admitted) == (
        "The hinge uses a bolt."
    )
    client.retract_source("initial:r1", scope=scope)
    assert client.recall_transcript("hinge", scope=scope, source_event_row_ids=admitted) == ""


def test_new_revision_and_withdrawal_break_page_join(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "transcript")
    first = _ingest(client, scope, "one", "[2025-01-01] Lee: The micro")
    middle = _ingest(client, scope, "two", "scope records data.\n")
    last = _ingest(client, scope, "three", " lens finish.\n")
    input_ids = [row.source_event_row_id for row in (first, middle, last)]

    def read(term, ids=input_ids, budget=4096):
        return client.recall_transcript(
            term, source_event_row_ids=ids, scope=scope, join_pages=True, max_bytes=budget
        )

    assert "microscope" in read("microscope")
    new_middle = _ingest(client, scope, "two", "film records data.\n", revision=2)
    assert not read("microscope")
    assert "microfilm" in read("microfilm", [input_ids[0], new_middle.source_event_row_id])
    client.retract_source("two:r2", scope=scope)
    assert not read("microfilm", [input_ids[0], new_middle.source_event_row_id])
    assert read("micro", budget=5) == ""


def test_dual_loop_native_span_offsets_and_current_revision(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "reader", "handoff")
    foreign = MemoryScope("team", "reader", "other")
    original = "  Željka је примила мапу 🗺️. " * 18
    written = _ingest(client, scope, "map", original)
    _ingest(client, foreign, "map", "Željka PRIVATNO")
    _ingest(client, scope, "draft", "Željka NEODOBRENO", require_review=True)
    packet = client.recall_dual_loop("Željka", scope=scope, max_bytes=128)
    assert 0 < packet.bytes_used == len(packet.packet.encode()) <= 128
    assert len(packet.citations) == 1
    cite = packet.citations[0]
    assert (cite.frame_id, cite.event_id, cite.revision, cite.message_id) == (
        written.frames[0].id,
        "map",
        1,
        "map",
    )
    assert (
        packet.packet[cite.packet_start : cite.packet_end]
        == original[cite.span_start : cite.span_end]
    )
    assert "PRIVATNO" not in packet.packet and "NEODOBRENO" not in packet.packet
    _ingest(client, scope, "map", "Željka је примила кључ.", revision=2)
    updated = client.recall_dual_loop("Željka", scope=scope, max_bytes=128)
    assert "кључ" in updated.packet and "мапу" not in updated.packet
    assert {c.revision for c in updated.citations} == {2}
    client.retract_source("map:r2", scope=scope)
    assert not client.recall_dual_loop("Željka", scope=scope).citations


def test_dual_loop_preserves_distinct_speakers_of_identical_words(transcript_client):
    client = transcript_client
    words = "Прихватам предлог."
    client.ingest_event(
        event_id="decision",
        source_ref="minutes",
        messages=[
            {"message_id": name, "role": "user", "participant_id": name, "content": words}
            for name in ("Мина", "Лука")
        ],
    )
    result = client.recall_dual_loop("предлог")
    assert {(c.message_id, c.participant_id) for c in result.citations} == {
        ("Мина", "Мина"),
        ("Лука", "Лука"),
    }
    assert all(result.packet[c.packet_start : c.packet_end] == words for c in result.citations)
    pack = MemoryToolPack(client, default_scope=client.store.scope, include_extended_tools=True)
    compact = pack.dispatch("memory_recall_transcript", {"query": "предлог", "detail": "compact"})
    assert compact["packet"] == result.packet
    assert [
        (c["frame_id"], c["event_id"], c["revision"], c["packet_start"], c["packet_end"])
        for c in compact["citations"]
    ] == [
        (c.frame_id, c.event_id, c.revision, c.packet_start, c.packet_end) for c in result.citations
    ]


def test_utf8_cap_and_explicit_scope(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "project")
    rows = [
        _ingest(client, scope, "a", "antenna " + "ș" * 120),
        _ingest(client, scope, "b", "antenna antenna"),
    ]
    ids = [row.source_event_row_id for row in rows]
    assert (
        client.recall_transcript("antenna", scope=scope, source_event_row_ids=ids, max_bytes=160)
        == "antenna antenna"
    )
    with pytest.raises(GluoMemApiError, match="explicit MemoryScope"):
        client.recall_transcript("antenna", scope=None, source_event_row_ids=ids)
    with pytest.raises(GluoMemApiError, match="explicit MemoryScope"):
        client.recall_transcript("antenna", scope={}, source_event_row_ids=ids)
    with pytest.raises(GluoMemApiError, match="4096"):
        client.recall_transcript("antenna", scope=scope, source_event_row_ids=ids, max_bytes=4097)
    with pytest.raises(GluoMemApiError, match="distinct"):
        client.recall_transcript("antenna", scope=scope, source_event_row_ids=[ids[0], ids[0]])


def test_database_witness_is_required_for_every_source_turn(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "project")
    event = client.ingest_event(
        scope=scope,
        event_id="chat",
        source_ref="chat",
        messages=[
            {"message_id": "a", "role": "user", "content": "A verified statement."},
            {"message_id": "b", "role": "assistant", "content": "A guessed statement."},
        ],
    )
    ids = [event.source_event_row_id]
    assert (
        client.recall_transcript(
            "statement", scope=scope, source_event_row_ids=ids, join_pages=True
        )
        == "A verified statement."
    )
    client.db.execute(
        "UPDATE source_events SET payload_json = '{}' WHERE id = ?",
        (event.source_event_row_id,),
    )
    assert client.recall_transcript("statement", scope=scope, source_event_row_ids=ids) == ""


def test_indexed_transcript_current_scope_and_active_provenance(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "index")
    foreign = MemoryScope("team", "other", "index")
    first = _ingest(client, scope, "first", "A hinge hinge uses a screw.")
    second = _ingest(client, scope, "second", "A hinge uses a lower bolt.")
    secret = _ingest(client, foreign, "secret", "A hinge hinge hinge is secret.")
    draft = _ingest(client, scope, "draft", "The hinge is a draft.", require_review=True)
    ids = [r.source_event_row_id for r in (second, first, secret, draft)]
    client.replace_transcript_index("project", source_event_row_ids=ids, scope=scope)
    for budget in (1, 32, 4096):
        assert client.recall_indexed_transcript(
            "project", "hinge", scope=scope, max_bytes=budget
        ) == (
            client.recall_transcript(
                "hinge", scope=scope, source_event_row_ids=ids, max_bytes=budget
            )
        )
    assert client.recall_indexed_transcript("project", "hinge", scope=foreign) == ""
    assert client.recall_indexed_transcript("project", "secret draft", scope=scope) == ""

    correction = client.correct_memory(first.frames[0].id, "The hinge uses a pin.", scope=scope)
    replacement = correction.replacement_frame.provenance[0].source_event_id
    assert replacement is not None
    assert client.recall_indexed_transcript("project", "hinge", scope=scope) == (
        "A hinge uses a lower bolt."
    )
    client.replace_transcript_index(
        "project", source_event_row_ids=[*ids, replacement], scope=scope
    )
    assert client.recall_indexed_transcript("project", "hinge", scope=scope) == (
        "A hinge uses a lower bolt.\nThe hinge uses a pin."
    )
    client.db.execute(
        "UPDATE memory_frames SET expires_at = '2000-01-01T00:00:00' WHERE id = ?",
        (second.frames[0].id,),
    )
    assert (
        client.recall_indexed_transcript("project", "hinge", scope=scope) == "The hinge uses a pin."
    )
    client.retract_source("first:r1", scope=scope)
    assert client.recall_indexed_transcript("project", "hinge", scope=scope) == ""


def test_indexed_transcript_revalidates_payload_and_allows_replacement(
    transcript_client, monkeypatch
):
    from gluomem.search import transcript_index

    client = transcript_client
    scope = MemoryScope("team", "sam", "index")
    event = _ingest(client, scope, "chat", "A verified statement.")
    ids = [event.source_event_row_id]
    client.replace_transcript_index("project", source_event_row_ids=ids, scope=scope)
    assert client.recall_indexed_transcript("project", "statement", scope=scope) == (
        "A verified statement."
    )
    with monkeypatch.context() as patch:
        patch.setattr(transcript_index, "MAX_SOURCE_BYTES", 1)
        with pytest.raises(GluoMemApiError, match="projection exceeds"):
            client.replace_transcript_index("project", source_event_row_ids=ids, scope=scope)
    assert client.recall_indexed_transcript("project", "statement", scope=scope) == (
        "A verified statement."
    )
    client.db.execute("UPDATE source_events SET payload_json = '{}' WHERE id = ?", tuple(ids))
    assert client.recall_indexed_transcript("project", "statement", scope=scope) == ""
    assert (
        client.recall_transcript_passages(
            "statement", scope=scope, source_event_row_ids=ids, include_native=True
        )
        == ""
    )
    client.replace_transcript_index("project", source_event_row_ids=[], scope=scope)
    assert client.recall_indexed_transcript("project", "statement", scope=scope) == ""


def test_indexed_read_shares_wal_with_writer_and_preserves_snapshot(transcript_client, monkeypatch):
    import sqlite3
    from contextlib import closing

    from gluomem.search import transcript_index

    client = transcript_client
    scope = MemoryScope("team", "sam", "wal")
    receipt = _ingest(client, scope, "note", "This gondola uses an amber flag.")
    client.replace_transcript_index(
        "course", scope=scope, source_event_row_ids=[receipt.source_event_row_id]
    )
    backend = client.db.backend
    backend.execute("PRAGMA busy_timeout=100")
    with closing(sqlite3.connect(backend.path, isolation_level=None, timeout=0.1)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        original = transcript_index._eligible_units

        def update_after_read(*args):
            rows = original(*args)
            writer.execute(
                "UPDATE memory_frames SET trust='quarantined' WHERE id=?", (receipt.frames[0].id,)
            )
            writer.commit()
            return rows

        with monkeypatch.context() as patch:
            patch.setattr(transcript_index, "_eligible_units", update_after_read)
            assert "amber" in client.recall_indexed_transcript("course", "gondola", scope=scope)
        assert client.recall_indexed_transcript("course", "gondola", scope=scope) == ""


def test_indexed_misses_and_singleton_hits_keep_active_visibility(transcript_client, monkeypatch):
    from gluomem.search import transcript_index

    client = transcript_client
    scope = MemoryScope("team", "sam", "fast-index")
    hits = (
        _ingest(client, scope, "first", "A violet skråning.", revision=1),
        _ingest(client, scope, "second", "A green canoe."),
    )
    ids = [hit.source_event_row_id for hit in hits]
    client.replace_transcript_index("course", scope=scope, source_event_row_ids=ids)

    eligible = transcript_index._eligible_units
    checked = []

    def track(backend, projection, scope, now_key, ordinal=None):
        checked.append(ordinal)
        return eligible(backend, projection, scope, now_key, ordinal)

    monkeypatch.setattr(transcript_index, "_eligible_units", track)

    def check(query, budget=4096):
        actual = client.recall_indexed_transcript("course", query, scope=scope, max_bytes=budget)
        expected = client.recall_transcript(
            query, scope=scope, source_event_row_ids=ids, max_bytes=budget
        )
        assert actual == expected
        return actual

    assert check("absent") == ""
    assert checked == []
    assert check("violet skråning absent") == "A violet skråning."
    assert checked == [0]
    assert check("skråning", budget=17) == ""
    assert check("violet green") == "A violet skråning.\nA green canoe."
    assert checked[-2:] == [0, None]

    _ingest(client, scope, "first", "A newer note.", revision=2)
    assert check("violet") == ""
    assert check("canoe") == "A green canoe."
    client.retract_source("second:r1", scope=scope)
    assert check("canoe") == ""
    assert checked[-3:] == [0, 1, 1]


def test_character_passages_mix_native_and_complete_admitted_source(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "passages")
    public = _ingest(
        client,
        scope,
        "public",
        "[2025-01-01] Ada: The gröne tram uses ticket 48.\n"
        "[2025-01-02] Bo: The tram returns to Tórshavn.",
    )
    _ingest(client, scope, "not-admitted", "The tram moves a confidential crate.")
    foreign = _ingest(
        client, MemoryScope("other", "sam", "passages"), "foreign", "A tram key is private."
    )
    ids = [public.source_event_row_id, foreign.source_event_row_id]
    word = client.recall_transcript("tram", source_event_row_ids=ids, scope=scope)
    assert "ticket 48" in word
    query = "tram ticket"
    source = client.recall_transcript_passages(
        query,
        source_event_row_ids=ids,
        scope=scope,
        join_pages=True,
        include_native=False,
    )
    mixed = client.recall_transcript_passages(
        query,
        source_event_row_ids=ids,
        scope=scope,
        join_pages=True,
    )
    assert "Source [" not in source
    assert "Tórshavn" in source and "\n[2025-01-02]" in source
    assert mixed.startswith("Source [") and mixed.endswith(source)
    assert "confidential" not in mixed and "private" not in mixed
    limited = client.recall_transcript_passages(
        query,
        source_event_row_ids=ids,
        scope=scope,
        max_bytes=69,
    )
    assert len(limited.encode()) <= 69
    assert "ticket 48" in limited
    assert client.recall_transcript("tram", source_event_row_ids=ids, scope=scope) == word
    with pytest.raises(GluoMemApiError, match="MemoryScope"):
        client.recall_transcript_passages(query, source_event_row_ids=ids, scope=None)


def test_character_passages_check_retention_revision_and_withdrawal(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "passages")
    first = _ingest(client, scope, "one", "[2025-01-01] Ada: The drift sensor")
    second = _ingest(client, scope, "two", " uses a control relay.\n")
    ids = [first.source_event_row_id, second.source_event_row_id]

    def recall(query, *, join=True, native=False):
        return client.recall_transcript_passages(
            query, source_event_row_ids=ids, scope=scope, join_pages=join, include_native=native
        )

    assert "sensor uses" in recall("sensor")
    client.db.execute(
        "UPDATE memory_frames SET expires_at = '2000-01-01T00:00:00' WHERE id = ?",
        (second.frames[0].id,),
    )
    assert "control relay" not in recall("sensor relay", native=True)
    revision = _ingest(client, scope, "one", "A replacement alarm.", revision=2)
    assert recall("drift sensor", native=True) == ""
    ids.append(revision.source_event_row_id)
    assert "replacement alarm" in recall("alarm")
    client.retract_source("one:r2", scope=scope)
    assert recall("alarm", native=True) == ""


def test_public_native_ingestion_reproduces_all_frozen_packets(transcript_client):
    client = transcript_client
    archive = Path(__file__).resolve().parents[2] / "gluomem-bench" / "autoresearch"
    corpus_path = archive / "unified-261203/public/inputs/holdout.json"
    packet_path = archive / "transfer-261203/conversation/unexpanded/packets.jsonl"
    if not (corpus_path.is_file() and packet_path.is_file()):
        pytest.skip("Frozen regression corpus is in the adjacent benchmark checkout")
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    expected = {
        row["id"]: row["text"]
        for row in map(json.loads, packet_path.read_text(encoding="utf-8").splitlines())
    }
    completed = set()
    for history in corpus["histories"]:
        scope = MemoryScope("transcript-pilot", "fixture", history["id"])
        ids = []
        for step in history["steps"]:
            if step["op"] == "write":
                receipt = _ingest(client, scope, step["source"], step["text"], when=step["time"])
                ids.append(receipt.source_event_row_id)
            else:
                packet = client.recall_transcript(
                    step["query"], scope=scope, source_event_row_ids=ids, join_pages=True
                )
                assert packet == expected[step["id"]], step["id"]
                completed.add(step["id"])
    assert len(completed) == len(expected) == 25


def test_semantic_transcript_caches_only_current_verified_documents(transcript_client):
    from gluomem.embedding.providers import MockEmbedder
    from gluomem.search.semantic_transcript import SemanticTranscriptSearch

    class Instruments(MockEmbedder):
        def __init__(self):
            super().__init__(dim=32)
            self.document_calls = []
            self.query_calls = []

        def embed_batch(self, texts):
            self.document_calls.append(tuple(texts))
            return super().embed_batch(texts)

        def embed_query(self, text):
            self.query_calls.append(text)
            return super().embed_query(text)

    client = transcript_client
    scope = MemoryScope("semantic-team", "sam", "admitted")
    first = _ingest(client, scope, "first", "[2025-01-01] Ada: A žeton opens the usual tram.")
    second = _ingest(client, scope, "second", "[2025-01-02] Bo: The tram stops by the quay.")
    blocked = _ingest(
        client, MemoryScope("semantic-team", "sam", "other"), "foreign", "A secret tram code."
    )
    ids = [r.source_event_row_id for r in (first, second, blocked)]
    encoder = Instruments()
    semantic = SemanticTranscriptSearch(encoder)

    def recall(query, budget=4096):
        return client.recall_semantic_transcript(
            query,
            semantic=semantic,
            scope=scope,
            source_event_row_ids=ids,
            max_bytes=budget,
        )

    original = recall("tram")
    assert "žeton" in original and "secret" not in original
    assert "[2025-01-01] Ada:" in original
    assert len(recall("tram", budget=44).encode()) <= 44
    assert len(encoder.document_calls) == 1 and encoder.query_calls == ["tram", "tram"]
    assert semantic.cache_info() == {"hits": 1, "builds": 1, "projections": 1}

    revision = _ingest(client, scope, "first", "The updated tram key is a relay.", revision=2)
    assert "žeton" not in recall("tram")
    assert "relay" not in recall("tram")
    assert semantic.cache_info()["builds"] == 2
    ids.append(revision.source_event_row_id)
    assert "relay" in recall("relay")
    client.retract_source("first:r2", scope=scope)
    assert "relay" not in recall("relay")
    client.db.execute(
        "UPDATE memory_frames SET expires_at = '2000-01-01T00:00:00' WHERE id = ?",
        (second.frames[0].id,),
    )
    assert recall("tram") == ""
    semantic.clear_cache()
    assert semantic.cache_info()["projections"] == 0


def test_semantic_source_boundaries_and_local_model_requirement(tmp_path):
    from gluomem.search.semantic_transcript import LocalTranscriptEncoder, _units_and_neighbors

    with pytest.raises(ValueError, match="local text-embedding model snapshot"):
        LocalTranscriptEncoder(tmp_path / "missing", query_prefix="q", document_prefix="doc")
    units, neighbors = _units_and_neighbors(
        (
            ("[2025-01-01] Ada: First.", "[2025-01-01] Bo: Second.", "[2025-01-02] Ada: Third."),
            ("[2025-01-02] Bo: Other record.",),
        )
    )
    assert len(units) == 4
    assert neighbors.tolist() == [True, False, False]


def test_adjacent_transcript_respects_source_dates_scope_and_withdrawal(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "adjacent")
    first = _ingest(
        client,
        scope,
        "first",
        "[2025-01-01] Ada: Copper lantern.\n[2025-01-01] Bo: Keep the nautical tag.\n"
        "[2025-01-02] Ada: A different day has a private schedule.\n",
    )
    foreign = _ingest(
        client,
        MemoryScope("team", "someone", "adjacent"),
        "foreign",
        "[2025-01-02] Bo: Copper lantern is confidential.\n",
    )
    last = _ingest(client, scope, "last", "[2025-01-02] Bo: A separate record.\n")
    ids = [r.source_event_row_id for r in (first, foreign, last)]

    def recall(*, adjacent, budget=4096):
        return client.recall_transcript(
            "copper lantern",
            scope=scope,
            source_event_row_ids=ids,
            join_pages=True,
            max_bytes=budget,
            rank_adjacent=adjacent,
        )

    default = recall(adjacent=False)
    assert default == "[2025-01-01] Ada: Copper lantern."
    assert recall(adjacent=True) == (
        "[2025-01-01] Ada: Copper lantern.\n[2025-01-01] Bo: Keep the nautical tag.\n"
    )
    assert len(recall(adjacent=True, budget=37).encode()) <= 37
    client.retract_source("first:r1", scope=scope)
    assert recall(adjacent=True) == ""


def test_adjacent_transcript_does_not_bridge_missing_same_date_page(transcript_client):
    client = transcript_client
    scope = MemoryScope("team", "sam", "adjacent-gap")
    first = _ingest(client, scope, "first", "[2025-01-01] Ada: Copper lantern.\n")
    gap = _ingest(client, scope, "middle", "[2025-01-01] Bo: A middle page.\n", require_review=True)
    tail = _ingest(client, scope, "tail", "[2025-01-01] Ada: Unrelated footer.\n")
    ids = [r.source_event_row_id for r in (first, gap, tail)]
    assert (
        client.recall_transcript(
            "copper lantern",
            scope=scope,
            source_event_row_ids=ids,
            join_pages=True,
            rank_adjacent=True,
        )
        == "[2025-01-01] Ada: Copper lantern.\n"
    )
