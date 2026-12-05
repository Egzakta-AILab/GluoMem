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


def test_default_multisource_uses_maxsim_and_partial_index_reorders_indexed_slots(tmp_path, cfg):
    encoder = IndexedFixture()
    cfg = cfg.with_overrides({"write.source_first": True, "search.rerank.enabled": False})
    with EmbeddedMemoryClient.open(
        tmp_path / "default_maxsim.mind", cfg=cfg, embedder=encoder, reranker=None, extractors=None
    ) as client:
        for eid, txt in (
            ("plain_a", "invoice in green alpha"),
            ("plain_b", "invoice in blue beta"),
            ("chosen", "invoice in violet 🟣"),
        ):
            client.ingest_event(event_id=eid, source_ref=eid, source_type="document", content=txt)

        # Default multi-source recall (source_limit=None) must also rank 'chosen' first via MaxSim.
        default_res = client.recall_dual_loop("invoice", max_bytes=1024)
        assert default_res.citations[0].event_id == "chosen"
        assert default_res.token_rerank_coverage == 1.0

        # Deleting one unrelated frame's token vector must NOT abort MaxSim for the remaining two.
        plain_a_id = next(c.frame_id for c in default_res.citations if c.event_id == "plain_a")
        client.db.execute("DELETE FROM frame_token_vectors WHERE frame_id = ?", (plain_a_id,))
        client.db.commit()

        partial_res = client.recall_dual_loop("invoice", max_bytes=1024)
        assert partial_res.token_rerank_coverage == round(2 / 3, 6)
        order = [c.event_id for c in partial_res.citations]
        assert order.index("chosen") < order.index("plain_b")


def test_chunk_token_vectors_center_excerpt_and_repair_index(tmp_path, cfg):
    class ChunkFixture(IndexedFixture):
        @property
        def indexes_token_vectors(self) -> bool:
            return self.index_tokens

        def encode_for_frame(self, text):
            sample = np.eye(16, dtype=np.float32)[[2 if "NEEDLE_LATE" in text else 1]]
            blob = quantize_token_matrix(sample).to_bytes() if self.index_tokens else None
            return self.embed(text), blob

    encoder = ChunkFixture()
    cfg = cfg.with_overrides(
        {
            "write.source_first": True,
            "search.rerank.enabled": False,
            "chunking.enabled": True,
            "chunking.max_chars": 120,
            "chunking.overlap_chars": 20,
            "chunking.min_chunk_chars": 60,
        }
    )
    long_doc = (
        "Introductory filler sentence about quarterly logistics. " * 6
    ) + "Final signed clause: NEEDLE_LATE approved for Jelena on Friday."
    with EmbeddedMemoryClient.open(
        tmp_path / "chunks.mind", cfg=cfg, embedder=encoder, reranker=None, extractors=None
    ) as client:
        written = client.ingest_event(
            event_id="contract", source_ref="contract/v1", source_type="document", content=long_doc
        )
        fid = written.frames[0].id
        assert client.db.scalar("SELECT count(*) FROM chunk_token_vectors") > 1
        assert client.store.index_state(fid).ready is True

        # Tight byte budget cannot fit byte 0..end, so chunk MaxSim must center on NEEDLE_LATE.
        res = client.recall_dual_loop("logistics", source_limit=1, max_bytes=160)
        assert "NEEDLE_LATE" in res.packet
        cite = res.citations[0]
        assert cite.span_start > 100
        assert (
            res.packet[cite.packet_start : cite.packet_end]
            == long_doc[cite.span_start : cite.span_end]
        )

        # Deleting chunk token vectors marks index unhealthy and repair_indexes restores them.
        client.db.execute("DELETE FROM chunk_token_vectors")
        client.db.commit()
        assert client.store.index_state(fid).ready is False
        assert fid in client.store.repair_indexes()
        assert client.store.index_state(fid).ready is True
        assert client.db.scalar("SELECT count(*) FROM chunk_token_vectors") > 1


def test_v6_database_upgrades_without_reencoding(tmp_path):
    path = tmp_path / "old.mind"
    with MindDB(path, dim=16) as db:
        frame = FrameStore(db, MockEmbedder(dim=16)).create_i_frame("meeting", "Existing evidence.")
        db.execute("DROP TABLE frame_token_vectors")
        db.execute("DROP TABLE chunk_token_vectors")
        db.execute("PRAGMA user_version=6")
        db.commit()
    with MindDB(path, dim=16) as db:
        assert db.scalar("PRAGMA user_version") == 7
        assert db.scalar("SELECT count(*) FROM frame_token_vectors") == 0
        assert db.scalar("SELECT count(*) FROM chunk_token_vectors") == 0
        assert (
            FrameStore(db, MockEmbedder(dim=16)).get_frame(frame.id).content == "Existing evidence."
        )
