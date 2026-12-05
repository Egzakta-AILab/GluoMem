"""Current scoped evidence, partial-index fallback and token index lifecycle."""

import numpy as np

from gluomem.client.sdk import EmbeddedMemoryClient
from gluomem.embedding.providers import MockEmbedder
from gluomem.frames.store import FrameStore
from gluomem.search.late_interaction import quantize_token_matrix
from gluomem.storage.db import MindDB
from gluomem.storage.scope import MemoryScope


class IndexedFixture(MockEmbedder):
    def __init__(self):
        super().__init__(dim=16)
        self.index_tokens = True
        self.query_calls = 0

    def encode_for_frame(self, text):
        sample = np.eye(16, dtype=np.float32)[[2 if "violet" in text else 1]]
        blob = quantize_token_matrix(sample).to_bytes() if self.index_tokens else None
        return self.embed(text), blob

    def encode_for_search(self, query):
        self.query_calls += 1
        return self.embed_query(query), np.eye(16, dtype=np.float32)[[2]]


def test_token_lookup_and_rebuild_preserve_source_authority(tmp_path, cfg):
    encoder = IndexedFixture()
    cfg = cfg.with_overrides({"write.source_first": True, "search.rerank.enabled": False})
    with EmbeddedMemoryClient.open(
        tmp_path / "test.mind", cfg=cfg, embedder=encoder, reranker=None, extractors=None
    ) as client:
        scope = client.store.scope
        foreign = MemoryScope("elsewhere", scope.principal_id, scope.namespace)
        for eid, txt, owner in (
            ("plain", "invoice in green", scope),
            ("chosen", "invoice in violet 🟣", scope),
            ("foreign", "invoice in violet private", foreign),
        ):
            client.ingest_event(
                event_id=eid, source_ref=eid, source_type="document", content=txt, scope=owner
            )
        selected = client.recall_dual_loop("invoice", source_limit=1, max_bytes=64)
        assert [c.event_id for c in selected.citations] == ["chosen"]
        cite = selected.citations[0]
        assert selected.packet[cite.packet_start : cite.packet_end] == "invoice in violet 🟣"
        assert encoder.query_calls == 1
        assert {
            c.event_id for c in client.recall_dual_loop("invoice", source_limit=2).citations
        } == {"chosen", "plain"}
        assert {c.event_id for c in client.recall_dual_loop("invoice").citations} == {
            "chosen",
            "plain",
        }
        assert client.db.scalar("SELECT count(*) FROM frame_token_vectors") == 3
        client.db.execute("DELETE FROM frame_token_vectors WHERE frame_id=?", (cite.frame_id,))
        client.db.commit()
        native = client.search.search("invoice", scope=scope, limit=32)
        assert client.search.focused_frame_ids("invoice", scope=scope, limit=32) == [
            hit.frame.id for hit in native.hits
        ]
        FrameStore.rebuild_index(client.db, encoder, chunking=cfg.chunking)
        assert client.db.scalar("SELECT count(*) FROM frame_token_vectors") == 3
        client.retract_source("chosen")
        assert (
            client.db.scalar(
                "SELECT count(*) FROM frame_token_vectors WHERE frame_id=?", (cite.frame_id,)
            )
            == 0
        )
        assert {
            c.event_id for c in client.recall_dual_loop("invoice", source_limit=2).citations
        } == {"plain"}
        encoder.index_tokens = False
        FrameStore.rebuild_index(client.db, encoder, chunking=cfg.chunking)
        assert client.db.scalar("SELECT count(*) FROM frame_token_vectors") == 0


def test_v6_database_upgrades_without_reencoding(tmp_path):
    path = tmp_path / "old.mind"
    with MindDB(path, dim=16) as db:
        frame = FrameStore(db, MockEmbedder(dim=16)).create_i_frame("meeting", "Existing evidence.")
        db.execute("DROP TABLE frame_token_vectors")
        db.execute("PRAGMA user_version=6")
        db.commit()
    with MindDB(path, dim=16) as db:
        assert db.scalar("PRAGMA user_version") == 7
        assert db.scalar("SELECT count(*) FROM frame_token_vectors") == 0
        assert (
            FrameStore(db, MockEmbedder(dim=16)).get_frame(frame.id).content == "Existing evidence."
        )
