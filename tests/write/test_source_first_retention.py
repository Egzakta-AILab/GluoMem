from datetime import UTC, datetime, timedelta

import pytest

from gluomem.client.sdk import EmbeddedMemoryClient, GluoMemApiError
from gluomem.frames.review import pin_memory
from gluomem.llm import FakeExtractors
from gluomem.storage.scope import MemoryScope


def test_confirmed_pin_preserves_revocable_retention(tmp_path, cfg, mock_embedder):
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    fake = FakeExtractors(banner=False)
    now = datetime.now(UTC)
    with EmbeddedMemoryClient.open(
        tmp_path / "retention.mind", cfg=cfg, embedder=mock_embedder, reranker=None, extractors=fake
    ) as client:
        text = "Put draft diagrams in the Design inbox."
        receipt = {"event_id": "chat", "source_ref": "chat", "content": text}
        consent = {
            "event_id": "confirmed",
            "source_ref": "consent",
            "content": text,
            "source_type": "explicit_memory",
            "kind": "preference",
            "pinned": True,
        }
        (episode,) = client.ingest_event(**receipt).frames
        other = MemoryScope("other")
        (other_episode,) = client.ingest_event(scope=other, **receipt).frames
        with pytest.raises(GluoMemApiError, match="409"):
            client.ingest_event(**{**consent, "event_id": "chat"})
        (pin,) = client.ingest_event(**consent).frames
        assert pin.id == episode.id
        assert pin.pinned and pin.verified_by_user
        assert pin.expires_at == episode.expires_at
        retry = client.ingest_event(**consent)
        assert retry.deduped_event
        assert [frame.id for frame in retry.frames] == [pin.id]

        day_30 = (now + timedelta(days=30)).isoformat()
        day_91 = (now + timedelta(days=91)).isoformat()
        recall = client.recall("Draft diagrams Design inbox", now_iso=day_91, include_sources=True)
        (hit,) = recall.hits
        assert hit.frame.id == pin.id
        assert {source.source_ref for source in pin.provenance} == {"chat", "consent"}
        assert client.recall("Draft diagrams Design inbox", now_iso=day_91, scope=other).hits == []
        assert not client.store.get_frame(other_episode.id, scope=other).pinned

        second = {**consent, "event_id": "confirmed-again", "source_ref": "consent-again"}
        assert client.ingest_event(**second).frames[0].id == pin.id
        client.retract_source("consent")
        assert client.recall("Draft diagrams Design inbox", now_iso=day_91).hits[0].frame.pinned
        client.retract_source("consent-again")
        recall = client.recall("Draft diagrams Design inbox", now_iso=day_30, include_sources=True)
        (hit,) = recall.hits
        assert not hit.frame.pinned and not hit.frame.verified_by_user
        assert hit.frame.expires_at == episode.expires_at
        assert {source.source_ref for source in hit.sources} == {"chat"}
        assert client.recall("Draft diagrams Design inbox", now_iso=day_91).hits == []

        third = {**consent, "event_id": "third", "source_ref": "third"}
        assert client.ingest_event(**third).frames[0].id == pin.id
        client.retract_source("chat")
        recall = client.recall("Draft diagrams Design inbox", now_iso=day_91, include_sources=True)
        (hit,) = recall.hits
        assert {source.source_ref for source in hit.sources} == {"third"}
        client.retract_source("third")
        assert not client.recall("Draft diagrams Design inbox", now_iso=day_30).hits
        assert not client.ingest_event(
            **{**receipt, "event_id": "new-chat", "source_ref": "new-chat"}
        ).frames
        assert not sum(fake.calls.values())


@pytest.mark.parametrize("manual_pin", [False, True])
def test_retracting_confirmation_distinguishes_pin_authority(
    tmp_path, cfg, mock_embedder, manual_pin
):
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    with EmbeddedMemoryClient.open(
        tmp_path / "authority.mind", cfg=cfg, embedder=mock_embedder, reranker=None, extractors=None
    ) as client:
        text = "Keep the fixtures in storage box 7."
        (episode,) = client.ingest_event(event_id="chat", source_ref="chat", content=text).frames
        for ref, pinned in (("pin", True), ("unattached-confirmation", False)):
            assert (
                client.ingest_event(
                    event_id=ref,
                    source_ref=ref,
                    content=text,
                    source_type="explicit_memory",
                    kind="preference",
                    pinned=pinned,
                )
                .frames[0]
                .id
                == episode.id
            )
        if manual_pin:
            pin_memory(client.store, episode.id)
        client.retract_source("pin")
        frame = client.store.get_frame(episode.id)
        assert frame.pinned is manual_pin
        assert frame.verified_by_user
        assert frame.expires_at == (None if manual_pin else episode.expires_at)
        (memory,) = client.list_memories().active_frames
        assert {source.source_ref for source in memory.provenance} == {
            "chat",
            "unattached-confirmation",
        }


@pytest.mark.parametrize("chat_kind", [None, "fact"])
def test_pin_before_chat_restores_later_chat_retention(tmp_path, cfg, mock_embedder, chat_kind):
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    now = datetime.now(UTC)

    def read_at(days):
        return (now + timedelta(days=days)).isoformat()

    with EmbeddedMemoryClient.open(
        tmp_path / "pin-first.mind", cfg=cfg, embedder=mock_embedder, reranker=None, extractors=None
    ) as client:
        text = "File invoices under incoming payments."
        pin_args = {
            "content": text,
            "source_type": "explicit_memory",
            "kind": "preference",
            "pinned": True,
        }
        (first,) = client.ingest_event(event_id="first", source_ref="first", **pin_args).frames
        assert first.pinned and first.expires_at is not None
        assert client.recall(text, now_iso=read_at(91)).hits
        (chat,) = client.ingest_event(
            event_id="later",
            source_ref="later",
            content=text,
            kind=chat_kind,
            created_at=read_at(10),
        ).frames
        assert chat.id == first.id
        assert (
            client.ingest_event(event_id="second", source_ref="second", **pin_args).frames[0].id
            == first.id
        )
        client.retract_source("first")
        assert client.store.get_frame(first.id).pinned
        client.retract_source("second")
        assert not client.store.get_frame(first.id).pinned
        (hit,) = client.recall(text, now_iso=read_at(91), include_sources=True).hits
        assert {source.source_ref for source in hit.sources} == {"later"}
        assert bool(client.recall(text, now_iso=read_at(101)).hits) == (chat_kind == "fact")
        client.retract_source("later")
        assert not client.recall(text, now_iso=read_at(91)).hits


def test_confirm_only_the_approved_excerpt_and_forget_its_correction(tmp_path, cfg, mock_embedder):
    cfg = cfg.with_overrides({"write.source_first": True, "write.cognify.enabled": False})
    fake = FakeExtractors(banner=False)
    now = datetime.now(UTC)
    day_180 = (now + timedelta(days=180)).isoformat()
    with EmbeddedMemoryClient.open(
        tmp_path / "excerpt.mind", cfg=cfg, embedder=mock_embedder, reranker=None, extractors=fake
    ) as client:
        chat = client.ingest_event(
            event_id="chat",
            source_ref="chat",
            content="Keep invoice amounts in euros. Batch 38 needs a one-time audit.",
        ).frames[0]
        args = {
            "source_type": "explicit_memory",
            "kind": "preference",
            "pinned": True,
            "content": "Keep invoice amounts in euros.",
        }
        pin = client.ingest_event(event_id="pin", source_ref="pin", **args).frames[0]
        assert pin.id != chat.id
        assert not client.store.get_frame(chat.id).pinned
        replacement = client.correct_memory(
            pin.id, "Keep invoice amounts in dollars."
        ).replacement_frame
        hits = client.recall("Invoice amounts", now_iso=day_180, include_sources=True).hits
        assert [hit.frame.id for hit in hits] == [replacement.id]
        assert all(
            "one-time audit" not in source.verbatim_span for hit in hits for source in hit.sources
        )
        client.forget_memory(replacement.id)
        assert not client.recall("Invoice amounts", now_iso=day_180).hits
        assert not client.ingest_event(event_id="replay", source_ref="replay", **args).frames
        assert not sum(fake.calls.values())
