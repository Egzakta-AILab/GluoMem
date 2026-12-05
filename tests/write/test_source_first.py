from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.llm import FakeExtractors
from gluomem.search.sources import load_recall_sources
from gluomem.timeutil import now_utc_iso, utc_key


def test_source_first_stores_verbatim_turn_and_uses_explicit_lifecycle(
    tmp_path,
    cfg,
    frame_store,
):
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    extractors = FakeExtractors(banner=False)
    with EmbeddedMemoryClient.open(
        tmp_path / "source-first.mind",
        cfg=cfg,
        embedder=frame_store._embedder,
        extractors=extractors,
    ) as client:
        quote = "The allowable fasteners are brass and steel. The limit is 20 kg."
        messages = [
            {
                "message_id": "alice",
                "role": "user",
                "content": "  " + quote + "  ",
                "timestamp": "2026-03-02T09:00:00Z",
                "participant_id": "alice",
            },
            {"message_id": "assistant", "role": "assistant", "content": "I infer 40 kg."},
        ]
        initial = client.ingest_event(event_id="initial", source_ref="initial", messages=messages)
        (frame,) = initial.frames
        assert frame.content == quote
        assert frame.kind == "episode"
        scope = client.store.scope
        witnesses = load_recall_sources(
            client.db.backend,
            [frame.id],
            scope=scope,
            now_key=utc_key(now_utc_iso()),
        )
        (witness,) = witnesses[frame.id]
        assert (witness.verbatim_span, witness.span_start, witness.span_end) == (
            quote,
            2,
            2 + len(quote),
        )
        assert witness.participant_id == "alice"
        assert witness.observed_at == messages[0]["timestamp"]
        assert client.ingest_event(
            event_id="initial",
            source_ref="initial",
            messages=messages,
        ).deduped_event

        (candidate,) = client.ingest_event(
            event_id="review",
            source_ref="review",
            content="The limit may be wrong.",
            require_review=True,
        ).frames
        assert candidate.status == "candidate"
        assert candidate.id not in {item.id for item in client.list_memories().active_frames}

        replacement = client.correct_memory(
            frame.id,
            "The allowable fasteners are brass and steel. The limit is 25 kg.",
            retain_history=True,
        ).replacement_frame
        assert [item.id for item in client.list_memories().active_frames] == [replacement.id]
        hist = load_recall_sources(
            client.db.backend,
            [frame.id],
            scope=scope,
            historical=True,
            now_key=utc_key(now_utc_iso()),
        )
        assert hist[frame.id][0].verbatim_span == quote
        client.retract_source("initial")
        assert not load_recall_sources(
            client.db.backend,
            [frame.id],
            scope=scope,
            historical=True,
            now_key=utc_key(now_utc_iso()),
        )
        assert not client.list_memories().active_frames
    assert not sum(extractors.calls.values())


def test_incumbent_still_extracts_and_consolidates(tmp_path, cfg, frame_store):
    extractors = FakeExtractors(banner=False)
    with EmbeddedMemoryClient.open(
        tmp_path / "incumbent.mind",
        cfg=cfg,
        embedder=frame_store._embedder,
        extractors=extractors,
    ) as client:
        quote = "The allowable fasteners are brass and steel. The limit is 20 kg."
        client.ingest_event(event_id="one", source_ref="one", content=quote)
        client.ingest_event(event_id="two", source_ref="two", content=quote)
    assert extractors.calls["extract_event_claims"] == 2
    assert extractors.calls["consolidate_claim"] >= 2


def test_source_first_include_assistant_retains_attributed_turns(tmp_path, cfg, frame_store):
    cfg = cfg.with_overrides(
        {
            "write.source_first": True,
            "write.source_first_include_assistant": True,
            "write.cognify.enabled": False,
        }
    )
    extractors = FakeExtractors(banner=False)
    with EmbeddedMemoryClient.open(
        tmp_path / "source-first-assistant.mind",
        cfg=cfg,
        embedder=frame_store._embedder,
        extractors=extractors,
    ) as client:
        messages = [
            {
                "message_id": "m1",
                "role": "user",
                "content": "Which guitar bridge should I try?",
                "timestamp": "2026-03-02T09:00:00Z",
                "participant_id": "alice",
            },
            {
                "message_id": "m2",
                "role": "assistant",
                "content": "Try a brass compensated saddle for brighter attack.",
                "timestamp": "2026-03-02T09:00:05Z",
            },
            {
                "message_id": "m3",
                "role": "tool",
                "content": "inventory_check: brass saddle in stock",
                "timestamp": "2026-03-02T09:00:06Z",
            },
        ]
        res = client.ingest_event(event_id="e1", source_ref="chat:1", messages=messages)
        assert len(res.frames) == 3
        by_source = {f.source: f.content for f in res.frames}
        assert by_source["user_stated"] == "Which guitar bridge should I try?"
        assert by_source["agent_inferred"] == "Try a brass compensated saddle for brighter attack."
        assert by_source["tool_verified"] == "inventory_check: brass saddle in stock"
    assert not sum(extractors.calls.values())
