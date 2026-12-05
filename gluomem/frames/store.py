"""I/P/B frame store backed by MindDB."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, assert_never

import numpy as np

from gluomem.config.app_config import AppConfig, ChunkingConfig, LifecycleConfig
from gluomem.embedding.base import Embedder, FrameTokenEncoder, assert_dim
from gluomem.embedding.chunker import Chunk, chunk
from gluomem.embedding.compat import bind_embedder, write_fingerprint
from gluomem.embedding.fingerprint import EmbedderFingerprint, fingerprint_of
from gluomem.frames.content_hash import content_hash, suppression_key
from gluomem.frames.expiry import episode_expiry
from gluomem.frames.sessions import get_or_create_session
from gluomem.storage.db import MindDB
from gluomem.storage.scope import (
    DEFAULT_SCOPE,
    FrameSource,
    FrameStatus,
    MemoryKind,
    MemoryScope,
    eligible_sql,
    scope_sql,
)
from gluomem.timeutil import now_utc_iso, to_storage, utc_key

if TYPE_CHECKING:
    from gluomem.storage.backend import DatabaseBackend, FtsStore, VectorStore

FrameType = Literal["I", "P", "B"]
Importance = Literal["critical", "important", "normal", "temporary", "deprecated"]
Trust = Literal["trusted", "normal", "low", "quarantined"]

_DEFAULT_IMPORTANCE: Importance = "normal"
_DEFAULT_SOURCE: FrameSource = "user_stated"
_DEFAULT_TRUST: Trust = "normal"
_B_SOURCE: FrameSource = "agent_inferred"

_COLUMNS = (
    "id, frame_type, gop_id, t, base_frame_id, content, importance, "
    "source, trust, access_count, created_at, event_time, last_accessed, "
    "tenant_id, principal_id, namespace, kind, status, confidence, "
    "superseded_by, supersedes, conflicts_with, expires_at, pinned, "
    "verified_by_user, content_hash"
)


def _chunk_text(text: str, cfg: ChunkingConfig) -> list[Chunk]:
    """Return a single whole-text chunk when chunking is disabled, else delegate to ``chunk``."""
    if not cfg.enabled:
        return [Chunk(content=text, char_start=0, char_end=len(text))]
    return chunk(text, cfg)


@dataclass
class Frame:
    """In-memory representation of a ``memory_frames`` row."""

    id: int
    frame_type: FrameType
    gop_id: str
    t: int
    base_frame_id: int | None
    content: str
    importance: Importance
    source: FrameSource
    trust: Trust
    access_count: int
    created_at: str
    event_time: str | None
    last_accessed: str
    tenant_id: str = "local"
    principal_id: str = "default"
    namespace: str = "personal"
    kind: MemoryKind = "fact"
    status: FrameStatus = "active"
    confidence: float = 1.0
    superseded_by: int | None = None
    supersedes: int | None = None
    expires_at: str | None = None
    pinned: bool = False
    verified_by_user: bool = False
    content_hash: str | None = None
    conflicts_with: int | None = None

    @property
    def scope(self) -> MemoryScope:
        """Return the ``MemoryScope`` owning this frame."""
        return MemoryScope(self.tenant_id, self.principal_id, self.namespace)

    @property
    def indexable_text(self) -> str:
        """Human-readable text for FTS, vector, and reranker indexing."""
        if self.frame_type == "B":
            try:
                payload = json.loads(self.content)
                if isinstance(payload, dict) and "description" in payload:
                    return str(payload["description"])
            except (json.JSONDecodeError, TypeError):
                pass
        return self.content


@dataclass(frozen=True)
class BCorrection:
    """Decoded payload of a B-frame (contradiction / correction)."""

    description: str
    references: list[int]


@dataclass(frozen=True)
class IndexState:
    """Readiness of a single frame's FTS, vector, chunk, and token projections."""

    frame_id: int
    fts_current: bool
    frame_vec: int
    chunks: int
    expected_chunks: int
    chunk_vecs: int
    frame_token_vec: int = 0
    expected_frame_token_vec: int = 0
    chunk_token_vecs: int = 0
    expected_chunk_token_vecs: int = 0

    @property
    def ready(self) -> bool:
        return (
            self.fts_current
            and self.frame_vec == 1
            and self.chunks == self.expected_chunks
            and self.chunk_vecs == self.expected_chunks
            and self.frame_token_vec == self.expected_frame_token_vec
            and self.chunk_token_vecs == self.expected_chunk_token_vecs
        )


@dataclass(frozen=True)
class LineageEntry:
    """Audit row for a frame constituent folded during compaction."""

    derived_frame_id: int
    source_frame_id: int
    source_frame_type: FrameType
    source_content_hash: str | None
    source_source: FrameSource
    source_trust: Trust
    source_created_at: str
    source_event_time: str | None
    operation: str


@dataclass(frozen=True)
class _PreparedIndex:
    """Embeddings computed before opening a database transaction."""

    text: str
    frame_vec: np.ndarray
    chunks: list[Chunk]
    chunk_vecs: list[np.ndarray]
    token_blob: bytes | None = None
    chunk_token_blobs: tuple[bytes | None, ...] = ()


def _frame_vectors(embedder: Embedder, text: str) -> tuple[np.ndarray, bytes | None]:
    if isinstance(embedder, FrameTokenEncoder):
        return embedder.encode_for_frame(text)
    return embedder.embed(text), None


def _frame_vectors_batch(
    embedder: Embedder, texts: list[str], *, include_tokens: bool
) -> tuple[list[np.ndarray], tuple[bytes | None, ...]]:
    if not texts:
        return [], ()
    if include_tokens and isinstance(embedder, FrameTokenEncoder):
        batch_fn = getattr(embedder, "encode_for_frames", None)
        if batch_fn is not None:
            pairs: list[tuple[np.ndarray, bytes | None]] = batch_fn(texts)
        else:
            pairs = [embedder.encode_for_frame(t) for t in texts]
        return [v for v, _ in pairs], tuple(b for _, b in pairs)
    return embedder.embed_batch(texts), ()


class FrameStore:
    """Read/write store for I/P/B frames and their search projections."""

    def __init__(
        self,
        db: MindDB,
        embedder: Embedder | None = None,
        *,
        chunking: ChunkingConfig | None = None,
        scope: MemoryScope = DEFAULT_SCOPE,
        lifecycle: LifecycleConfig | None = None,
    ) -> None:
        if embedder is None:
            raise TypeError("FrameStore requires an embedder")
        if embedder.dim != db.dim:
            raise ValueError(f"embedder.dim ({embedder.dim}) != db.dim ({db.dim})")
        self._fingerprint: EmbedderFingerprint = bind_embedder(db, embedder)
        self._db = db
        self._backend: DatabaseBackend = db.backend
        self._embedder = embedder
        self._chunking = chunking or ChunkingConfig()
        self._lifecycle = lifecycle or LifecycleConfig()
        self._scope: MemoryScope = scope
        self._fts: FtsStore = db.fts
        self._frames_vec: VectorStore = db.frame_vec
        self._chunks_vec: VectorStore = db.chunk_vec

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    def _eff_scope(self, scope: MemoryScope | None = None) -> MemoryScope:
        return scope if scope is not None else self._scope

    @property
    def db(self) -> MindDB:
        return self._db

    @property
    def _conn(self) -> sqlite3.Connection:
        return self._db.conn

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    @property
    def chunking(self) -> ChunkingConfig:
        return self._chunking

    @property
    def fingerprint(self) -> EmbedderFingerprint:
        return self._fingerprint

    @classmethod
    def rebuild_index(
        cls,
        db: MindDB,
        embedder: Embedder,
        *,
        chunking: ChunkingConfig | None = None,
    ) -> FrameStore:
        """Re-embed every stored frame with ``embedder`` and swap the index atomically."""
        if embedder.dim != db.dim:
            raise ValueError(
                f"embedder.dim ({embedder.dim}) != db.dim ({db.dim}); "
                "dimension changes require a new MindDB"
            )
        cfg = chunking or ChunkingConfig()
        rows = db.backend.fetchall(f"SELECT {_COLUMNS} FROM memory_frames ORDER BY id ASC")
        frames = [cls._row_to_frame(r) for r in rows]

        prepared: list[tuple[int, _PreparedIndex]] = []
        for frame in frames:
            if frame.status not in ("active", "candidate"):
                continue
            text = frame.indexable_text
            fvec, token_blob = _frame_vectors(embedder, text)
            assert_dim(fvec, embedder.dim)
            chunks = _chunk_text(text, cfg)
            if len(chunks) == 1 and chunks[0].content == text and fvec is not None:
                cvecs = [fvec]
                ctokens: tuple[bytes | None, ...] = ()
            else:
                cvecs, ctokens = _frame_vectors_batch(
                    embedder, [c.content for c in chunks], include_tokens=token_blob is not None
                )
                if len(cvecs) != len(chunks):
                    raise RuntimeError(
                        f"embed_batch returned {len(cvecs)} vectors for "
                        f"{len(chunks)} chunks; rebuild aborted"
                    )
                for cv in cvecs:
                    assert_dim(cv, embedder.dim)
            prepared.append(
                (
                    frame.id,
                    _PreparedIndex(text, fvec, chunks, cvecs, token_blob, ctokens),
                )
            )

        fp = fingerprint_of(embedder)
        with db.transaction():
            from gluomem.frames.generation import lock_scope_generation

            for scope_tuple in sorted({frame.scope.as_tuple() for frame in frames}):
                lock_scope_generation(db.backend, MemoryScope(*scope_tuple))
            for frame in frames:
                row = db.backend.fetchone(
                    f"SELECT {_COLUMNS} FROM memory_frames WHERE id = ? AND {scope_sql()}",
                    (frame.id, *frame.scope.as_tuple()),
                )
                current = cls._row_to_frame(row) if row is not None else None
                if (
                    current is None
                    or current.status != frame.status
                    or current.content_hash != frame.content_hash
                    or current.indexable_text != frame.indexable_text
                ):
                    raise ValueError("Memory changed during index rebuild; retry rebuild")
            for fid, _ in prepared:
                chunk_rows = db.backend.fetchall(
                    "SELECT id FROM memory_frame_chunks WHERE frame_id = ?",
                    (fid,),
                )
                for (cid,) in chunk_rows:
                    db.chunk_vec.delete(int(cid), commit=False)
                db.frame_vec.delete(fid, commit=False)
                db.backend.execute("DELETE FROM frame_token_vectors WHERE frame_id = ?", (fid,))
                db.fts.delete(fid, commit=False)
                db.backend.execute(
                    "DELETE FROM memory_frame_chunks WHERE frame_id = ?",
                    (fid,),
                )
            for fid, prep in prepared:
                if prep.token_blob is not None:
                    db.backend.execute(
                        "INSERT INTO frame_token_vectors(frame_id, multivec_blob) VALUES (?, ?)",
                        (fid, prep.token_blob),
                    )
                db.fts.upsert(fid, prep.text, commit=False)
                db.frame_vec.add(fid, prep.frame_vec, commit=False)
                for idx, (ch, cvec) in enumerate(zip(prep.chunks, prep.chunk_vecs, strict=True)):
                    cid = db.backend.insert_returning_id(
                        "INSERT INTO memory_frame_chunks"
                        "(frame_id, chunk_idx, content, char_start, char_end) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (fid, idx, ch.content, ch.char_start, ch.char_end),
                    )
                    db.chunk_vec.add(cid, cvec, commit=False)
                    ctok = (
                        prep.chunk_token_blobs[idx] if idx < len(prep.chunk_token_blobs) else None
                    )
                    if ctok is not None:
                        db.backend.execute(
                            "INSERT INTO chunk_token_vectors(chunk_id, multivec_blob) "
                            "VALUES (?, ?)",
                            (cid, ctok),
                        )
            write_fingerprint(db, fp)
        return cls(db, embedder=embedder, chunking=cfg)

    def create_i_frame(
        self,
        gop: str,
        content: str,
        importance: Importance = _DEFAULT_IMPORTANCE,
        source: FrameSource = _DEFAULT_SOURCE,
        event_time: str | None = None,
        *,
        trust: Trust = _DEFAULT_TRUST,
        created_at: str | None = None,
        scope: MemoryScope | None = None,
        kind: MemoryKind = "fact",
        status: FrameStatus = "active",
        confidence: float = 1.0,
        expires_at: str | None = None,
        pinned: bool = False,
        verified_by_user: bool = False,
        deduplicate: bool = True,
        scope_wide: bool = False,
        prepared: _PreparedIndex | None = None,
        conflicts_with: int | None = None,
    ) -> Frame:
        """Create an indexed I-frame, optionally deduplicating within a GOP or scope."""
        eff_scope = self._eff_scope(scope)
        h = content_hash(content)
        existing = (
            self._find_by_hash(None if scope_wide else gop, h, frame_type="I", scope=eff_scope)
            if deduplicate
            else None
        )
        if existing is not None:
            self.ensure_indexed(existing, prepared=prepared)
            return existing

        return self._insert_indexed(
            index_text=content,
            prepared=prepared,
            scope=eff_scope,
            gop=gop,
            frame_type="I",
            base_frame_id=None,
            content=content,
            kind=kind,
            status=status,
            importance=importance,
            source=source,
            trust=trust,
            confidence=confidence,
            conflicts_with=conflicts_with,
            expires_at=expires_at,
            pinned=pinned,
            verified_by_user=verified_by_user,
            event_time=event_time,
            content_hash=h,
            created_at=created_at,
        )

    def create_p_frame(
        self,
        gop: str,
        content: str,
        base_id: int,
        importance: Importance = _DEFAULT_IMPORTANCE,
        source: FrameSource = _DEFAULT_SOURCE,
        *,
        trust: Trust = _DEFAULT_TRUST,
        event_time: str | None = None,
        created_at: str | None = None,
        scope: MemoryScope | None = None,
        kind: MemoryKind = "fact",
        status: FrameStatus = "active",
        confidence: float = 1.0,
        expires_at: str | None = None,
        pinned: bool = False,
        verified_by_user: bool = False,
        prepared: _PreparedIndex | None = None,
    ) -> Frame:
        """Create a P-frame (delta attached to ``base_id`` in the same scope)."""
        eff_scope = self._eff_scope(scope)
        self.get_frame(base_id, scope=eff_scope)
        return self._insert_indexed(
            index_text=content,
            prepared=prepared,
            scope=eff_scope,
            gop=gop,
            frame_type="P",
            base_frame_id=base_id,
            content=content,
            kind=kind,
            status=status,
            importance=importance,
            source=source,
            trust=trust,
            confidence=confidence,
            expires_at=expires_at,
            pinned=pinned,
            verified_by_user=verified_by_user,
            event_time=event_time,
            content_hash=content_hash(content),
            created_at=created_at,
        )

    def create_b_frame(
        self,
        gop: str,
        description: str,
        base_id: int,
        references: list[int],
        importance: Importance | None = None,
        *,
        source: FrameSource = _B_SOURCE,
        trust: Trust = _DEFAULT_TRUST,
        event_time: str | None = None,
        created_at: str | None = None,
        scope: MemoryScope | None = None,
        kind: MemoryKind = "correction",
        status: FrameStatus = "active",
        confidence: float = 1.0,
        supersedes: int | None = None,
        expires_at: str | None = None,
        pinned: bool = False,
        verified_by_user: bool = False,
    ) -> Frame:
        """Create a B-frame (correction payload attached to ``base_id`` in the same scope)."""
        eff_scope = self._eff_scope(scope)
        base = self.get_frame(base_id, scope=eff_scope)
        if importance is None:
            resolved_importance: Importance = base.importance
        else:
            resolved_importance = importance

        payload = json.dumps(
            {"description": description, "references": list(references)},
            separators=(",", ":"),
        )
        return self._insert_indexed(
            index_text=description,
            scope=eff_scope,
            gop=gop,
            frame_type="B",
            base_frame_id=base_id,
            content=payload,
            kind=kind,
            status=status,
            importance=resolved_importance,
            source=source,
            trust=trust,
            confidence=confidence,
            supersedes=supersedes,
            expires_at=expires_at,
            pinned=pinned,
            verified_by_user=verified_by_user,
            event_time=event_time,
            content_hash=content_hash(description),
            created_at=created_at,
        )

    def get_frame(self, frame_id: int, *, scope: MemoryScope | None = None) -> Frame:
        """Load a single frame by id within ``scope``, or raise ``KeyError``."""
        eff_scope = self._eff_scope(scope)
        row = self._backend.fetchone(
            f"SELECT {_COLUMNS} FROM memory_frames WHERE id = ? AND {scope_sql()}",
            (
                frame_id,
                *eff_scope.as_tuple(),
            ),
        )
        if row is None:
            raise KeyError(f"Frame {frame_id} not found")
        return self._row_to_frame(row)

    def find_frame_by_hash(
        self,
        gop: str | None,
        content: str,
        *,
        scope: MemoryScope | None = None,
    ) -> Frame | None:
        """Return the first active/candidate hash match, optionally within ``gop``."""
        return self._find_by_hash(gop, content_hash(content), scope=self._eff_scope(scope))

    def frames_based_on(self, base_id: int, *, scope: MemoryScope | None = None) -> list[Frame]:
        """Return all frames (P or B) whose ``base_frame_id == base_id`` in ``scope``."""
        eff_scope = self._eff_scope(scope)
        rows = self._backend.fetchall(
            f"SELECT {_COLUMNS} FROM memory_frames "
            f"WHERE {scope_sql()} "
            "AND base_frame_id = ? ORDER BY id ASC",
            (
                *eff_scope.as_tuple(),
                base_id,
            ),
        )
        return [self._row_to_frame(r) for r in rows]

    def set_importance(
        self,
        frame_id: int,
        importance: Importance,
        *,
        scope: MemoryScope | None = None,
    ) -> None:
        """Update ``importance`` for ``frame_id`` in ``scope`` (raises ``KeyError`` if missing)."""
        eff_scope = self._eff_scope(scope)
        self.get_frame(frame_id, scope=eff_scope)
        with self._db.transaction():
            self._backend.execute(
                f"UPDATE memory_frames SET importance = ? WHERE id = ? AND {scope_sql()}",
                (
                    importance,
                    frame_id,
                    *eff_scope.as_tuple(),
                ),
            )

    def set_status(
        self,
        frame_id: int,
        status: FrameStatus,
        *,
        superseded_by: int | None = None,
        scope: MemoryScope | None = None,
    ) -> None:
        """Update ``status`` (and optional ``superseded_by``) for ``frame_id`` in ``scope``."""
        eff_scope = self._eff_scope(scope)
        self.get_frame(frame_id, scope=eff_scope)
        with self._db.transaction():
            self._backend.execute(
                "UPDATE memory_frames SET status = ?, superseded_by = ? "
                f"WHERE id = ? AND {scope_sql()}",
                (
                    status,
                    superseded_by,
                    frame_id,
                    *eff_scope.as_tuple(),
                ),
            )

    def get_b_correction(self, frame_id: int) -> BCorrection:
        """Decode and return the ``BCorrection`` payload of a B-frame."""
        frame = self.get_frame(frame_id)
        if frame.frame_type != "B":
            raise ValueError(f"Frame {frame_id} is of type {frame.frame_type!r}, not 'B'")
        try:
            data = json.loads(frame.content)
            return BCorrection(
                description=str(data["description"]),
                references=[int(r) for r in data["references"]],
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Frame {frame_id} B content is not a valid correction payload: {frame.content!r}"
            ) from exc

    def get_frames(
        self,
        frame_ids: list[int] | set[int],
        *,
        scope: MemoryScope | None = None,
    ) -> dict[int, Frame]:
        """Batch-load frames by id in ``scope`` in a single query."""
        ids = list(frame_ids)
        if not ids:
            return {}
        eff_scope = self._eff_scope(scope)
        marks = ",".join("?" * len(ids))
        rows = self._backend.fetchall(
            f"SELECT {_COLUMNS} FROM memory_frames WHERE id IN ({marks}) AND {scope_sql()}",
            [
                *ids,
                *eff_scope.as_tuple(),
            ],
        )
        return {int(r["id"]): self._row_to_frame(r) for r in rows}

    def resolve_chunk_frames(
        self,
        chunk_ids: list[int],
        *,
        scope: MemoryScope | None = None,
    ) -> dict[int, int]:
        """Batch-resolve ``chunk_id -> frame_id`` in ``scope`` in a single query."""
        if not chunk_ids:
            return {}
        eff_scope = self._eff_scope(scope)
        marks = ",".join("?" * len(chunk_ids))
        rows = self._backend.fetchall(
            f"SELECT c.id AS id, c.frame_id AS frame_id "
            f"FROM memory_frame_chunks c "
            f"JOIN memory_frames f ON f.id = c.frame_id "
            f"WHERE c.id IN ({marks}) "
            f"AND {scope_sql('f')}",
            [
                *chunk_ids,
                *eff_scope.as_tuple(),
            ],
        )
        return {int(r["id"]): int(r["frame_id"]) for r in rows}

    def filter_eligible_ids(
        self,
        frame_ids: list[int] | set[int],
        *,
        scope: MemoryScope | None = None,
        now_iso: str | None = None,
    ) -> set[int]:
        """Return the subset of ``frame_ids`` in ``scope`` that are recall-eligible."""
        ids = list(frame_ids)
        if not ids:
            return set()
        eff_scope = self._eff_scope(scope)
        eff_now = utc_key(now_iso) if now_iso is not None else now_utc_iso()
        id_marks = ",".join("?" * len(ids))
        rows = self._backend.fetchall(
            f"SELECT id FROM memory_frames WHERE id IN ({id_marks}) "
            f"AND {scope_sql()} AND {eligible_sql()}",
            [*ids, *eff_scope.as_tuple(), eff_now],
        )
        return {int(r["id"]) for r in rows}

    def list_gop_frames(
        self,
        gop: str,
        *,
        frame_type: FrameType | None = None,
        scope: MemoryScope | None = None,
    ) -> list[Frame]:
        """List frames in ``(scope, gop)`` ordered by ``id`` ascending."""
        eff_scope = self._eff_scope(scope)
        if frame_type is None:
            rows = self._backend.fetchall(
                f"SELECT {_COLUMNS} FROM memory_frames "
                f"WHERE {scope_sql()} "
                "AND gop_id = ? ORDER BY id ASC",
                (
                    *eff_scope.as_tuple(),
                    gop,
                ),
            )
        else:
            rows = self._backend.fetchall(
                f"SELECT {_COLUMNS} FROM memory_frames "
                f"WHERE {scope_sql()} "
                "AND gop_id = ? AND frame_type = ? ORDER BY id ASC",
                (
                    *eff_scope.as_tuple(),
                    gop,
                    frame_type,
                ),
            )
        return [self._row_to_frame(r) for r in rows]

    def all_frames(self, *, scope: MemoryScope | None = None) -> list[Frame]:
        """Return every frame in ``scope`` ordered by ``id`` ascending."""
        eff_scope = self._eff_scope(scope)
        rows = self._backend.fetchall(
            f"SELECT {_COLUMNS} FROM memory_frames WHERE {scope_sql()} ORDER BY id ASC",
            (*eff_scope.as_tuple(),),
        )
        return [self._row_to_frame(r) for r in rows]

    def count_frames(self, *, scope: MemoryScope | None = None) -> int:
        """Return total number of frames in ``scope``."""
        eff_scope = self._eff_scope(scope)
        val = self._backend.scalar(
            f"SELECT COUNT(*) FROM memory_frames WHERE {scope_sql()}",
            (*eff_scope.as_tuple(),),
        )
        return int(val) if val is not None else 0

    def get_frame_hashes(
        self,
        frame_ids: list[int],
        *,
        scope: MemoryScope | None = None,
    ) -> dict[int, str | None]:
        """Return ``frame_id -> content_hash`` for ``frame_ids`` in ``scope``."""
        if not frame_ids:
            return {}
        eff_scope = self._eff_scope(scope)
        marks = ",".join("?" * len(frame_ids))
        rows = self._backend.fetchall(
            f"SELECT id, content_hash FROM memory_frames WHERE id IN ({marks}) AND {scope_sql()}",
            [
                *frame_ids,
                *eff_scope.as_tuple(),
            ],
        )
        return {
            int(r["id"]): (str(r["content_hash"]) if r["content_hash"] is not None else None)
            for r in rows
        }

    def touch_frames(
        self,
        frame_ids: list[int],
        *,
        scope: MemoryScope | None = None,
    ) -> None:
        """Increment ``access_count`` and refresh ``last_accessed`` in ``scope``."""
        if not frame_ids:
            return
        eff_scope = self._eff_scope(scope)
        marks = ",".join("?" * len(frame_ids))
        now_s = now_utc_iso()
        with self._db.transaction():
            self._backend.execute(
                f"UPDATE memory_frames "
                f"SET access_count = access_count + 1, last_accessed = ? "
                f"WHERE id IN ({marks}) "
                f"AND {scope_sql()}",
                [
                    now_s,
                    *frame_ids,
                    *eff_scope.as_tuple(),
                ],
            )

    def reconstruct_state(
        self,
        gop: str,
        *,
        include_ineligible: bool = False,
        scope: MemoryScope | None = None,
        now_iso: str | None = None,
    ) -> tuple[Frame | None, list[Frame]]:
        """Return ``(latest_i_frame, p_frames_for_latest_i)`` for ``(scope, gop)``."""
        eff_scope = self._eff_scope(scope)
        eff_now = utc_key(now_iso) if now_iso is not None else now_utc_iso()
        elig_clause = "" if include_ineligible else f" AND {eligible_sql()}"
        elig_params: tuple[str, ...] = () if include_ineligible else (eff_now,)
        i_row = self._backend.fetchone(
            f"SELECT {_COLUMNS} FROM memory_frames "
            f"WHERE {scope_sql()} "
            f"AND gop_id = ? AND frame_type = 'I'{elig_clause} "
            "ORDER BY id DESC LIMIT 1",
            (
                *eff_scope.as_tuple(),
                gop,
                *elig_params,
            ),
        )
        if i_row is None:
            return None, []
        latest_i = self._row_to_frame(i_row)
        p_rows = self._backend.fetchall(
            f"SELECT {_COLUMNS} FROM memory_frames "
            f"WHERE {scope_sql()} "
            f"AND gop_id = ? AND frame_type = 'P' AND base_frame_id = ?{elig_clause} "
            "ORDER BY id ASC",
            (
                *eff_scope.as_tuple(),
                gop,
                latest_i.id,
                *elig_params,
            ),
        )
        return latest_i, [self._row_to_frame(r) for r in p_rows]

    def reconstruct_gop_units(
        self,
        gop: str,
        *,
        include_ineligible: bool = False,
        scope: MemoryScope | None = None,
        now_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return all I-frames in ``(scope, gop)`` with their P-refinements and B-corrections."""
        eff_scope = self._eff_scope(scope)
        eff_now = utc_key(now_iso) if now_iso is not None else now_utc_iso()
        elig_clause = "" if include_ineligible else f" AND {eligible_sql()}"
        elig_params: tuple[str, ...] = () if include_ineligible else (eff_now,)
        rows = self._backend.fetchall(
            f"SELECT {_COLUMNS} FROM memory_frames "
            f"WHERE {scope_sql()} AND gop_id = ?{elig_clause} "
            "ORDER BY id ASC",
            (*eff_scope.as_tuple(), gop, *elig_params),
        )
        frames = [self._row_to_frame(r) for r in rows]
        i_frames: list[Frame] = []
        p_by_base: dict[int, list[Frame]] = {}
        b_frames: list[tuple[Frame, set[int]]] = []
        for frame in frames:
            match frame.frame_type:
                case "I":
                    i_frames.append(frame)
                case "P":
                    if frame.base_frame_id is not None:
                        p_by_base.setdefault(frame.base_frame_id, []).append(frame)
                case "B":
                    refs: set[int] = set()
                    if frame.base_frame_id is not None:
                        refs.add(frame.base_frame_id)
                    try:
                        decoded = json.loads(frame.content)
                        raw_refs = decoded.get("references") if isinstance(decoded, dict) else None
                        if isinstance(raw_refs, list):
                            for ref_id in raw_refs:
                                if isinstance(ref_id, int):
                                    refs.add(ref_id)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        pass
                    b_frames.append((frame, refs))
                case _ as unreachable:
                    assert_never(unreachable)

        units: list[dict[str, Any]] = []
        for i_frame in i_frames:
            attached_p = p_by_base.get(i_frame.id, [])
            unit_ids = {i_frame.id, *(p.id for p in attached_p)}
            attached_b = [b for b, refs in b_frames if refs & unit_ids]
            units.append(
                {
                    "i_frame": i_frame,
                    "p_frames": attached_p,
                    "b_frames": attached_b,
                }
            )
        return units

    def compact(
        self,
        gop: str,
        cfg: AppConfig,
        *,
        scope: MemoryScope | None = None,
    ) -> None:
        """Compact eligible P-frames in ``(scope, gop)`` into their base I-frame."""
        from gluomem.frames.compaction import compact

        compact(self, gop, cfg, scope=self._eff_scope(scope))

    def lineage(
        self, derived_frame_id: int, *, scope: MemoryScope | None = None
    ) -> list[LineageEntry]:
        """Return lineage audit entries for ``derived_frame_id`` ordered by id."""
        self.get_frame(derived_frame_id, scope=scope)
        rows = self._backend.fetchall(
            "SELECT derived_frame_id, source_frame_id, source_frame_type, "
            "source_content_hash, source_source, source_trust, "
            "source_created_at, source_event_time, operation "
            "FROM memory_frame_lineage WHERE derived_frame_id = ? ORDER BY id ASC",
            (derived_frame_id,),
        )
        return [
            LineageEntry(
                derived_frame_id=int(r["derived_frame_id"]),
                source_frame_id=int(r["source_frame_id"]),
                source_frame_type=r["source_frame_type"],
                source_content_hash=r["source_content_hash"],
                source_source=r["source_source"],
                source_trust=r["source_trust"],
                source_created_at=str(r["source_created_at"]),
                source_event_time=(
                    str(r["source_event_time"]) if r["source_event_time"] is not None else None
                ),
                operation=str(r["operation"]),
            )
            for r in rows
        ]

    def _record_lineage(
        self,
        derived_frame_id: int,
        source: Frame,
        source_hash: str | None,
        operation: str,
    ) -> None:
        """Insert one lineage row inside the caller's transaction."""
        self._backend.execute(
            "INSERT INTO memory_frame_lineage "
            "(derived_frame_id, source_frame_id, source_frame_type, "
            " source_content_hash, source_source, source_trust, "
            " source_created_at, source_event_time, operation) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                derived_frame_id,
                source.id,
                source.frame_type,
                source_hash,
                source.source,
                source.trust,
                source.created_at,
                source.event_time,
                operation,
            ),
        )

    def _content_hash_of(self, frame_id: int, *, scope: MemoryScope | None = None) -> str | None:
        return self.get_frame(frame_id, scope=scope).content_hash

    def _update(self, frame_id: int, scope: MemoryScope, **cols: Any) -> None:
        """Update frame columns inside the caller's transaction."""
        self.get_frame(frame_id, scope=scope)
        key = cols.pop("suppression_key", None)
        if key is not None:
            self._backend.execute(
                "INSERT INTO memory_frame_keys(frame_id, suppression_key) VALUES (?, ?) "
                "ON CONFLICT (frame_id) DO UPDATE SET suppression_key = EXCLUDED.suppression_key",
                (frame_id, key),
            )
        if not cols or not set(cols).issubset(set(_COLUMNS.split(", ")) | {"folded_content"}):
            raise ValueError("Unsupported frame columns")
        assignments = ", ".join(f"{col} = ?" for col in cols)
        self._backend.execute(
            f"UPDATE memory_frames SET {assignments} WHERE id = ? AND {scope_sql()}",
            (*cols.values(), frame_id, *scope.as_tuple()),
        )

    def _insert_tombstone(
        self,
        frame: Frame,
        *,
        reason: str,
        source_ref: str | None = None,
        source_event_id: str | None = None,
    ) -> None:
        """Record a hash-only replay suppression receipt."""
        key = self._backend.scalar(
            "SELECT suppression_key FROM memory_frame_keys WHERE frame_id = ?", (frame.id,)
        ) or suppression_key(frame.indexable_text)
        tombstone_id = self._backend.insert_returning_id(
            "INSERT INTO memory_tombstones "
            "(tenant_id, principal_id, namespace, content_hash, reason, "
            "source_event_id, source_ref, frame_id, created_at) VALUES (?, ?, ?, ?, ?, "
            "?, ?, ?, ?)",
            (
                *frame.scope.as_tuple(),
                frame.content_hash or content_hash(frame.indexable_text),
                reason,
                source_event_id,
                source_ref,
                frame.id,
                now_utc_iso(),
            ),
        )

        self._backend.execute(
            "INSERT INTO memory_tombstone_keys(tombstone_id, suppression_key) VALUES (?, ?)",
            (tombstone_id, key),
        )

    def index_state(self, frame_id: int, *, scope: MemoryScope | None = None) -> IndexState:
        """Inspect whether ``frame_id`` has complete, current search projections."""
        frame = self.get_frame(frame_id, scope=scope)
        expected_text = frame.indexable_text
        expected_chunks = len(_chunk_text(expected_text, self._chunking))

        fts_text = self._fts.get_text(frame_id)
        fts_current = fts_text == expected_text
        frame_vec_count = self._frames_vec.count_by_ids([frame_id])

        chunk_rows = self._backend.fetchall(
            "SELECT id FROM memory_frame_chunks WHERE frame_id = ? ORDER BY chunk_idx ASC",
            (frame_id,),
        )
        chunk_ids = [int(r["id"]) for r in chunk_rows]
        chunk_vec_count = self._chunks_vec.count_by_ids(chunk_ids)

        expects_tokens = isinstance(self._embedder, FrameTokenEncoder) and bool(
            getattr(self._embedder, "indexes_token_vectors", False)
        )
        frame_token_vec = int(
            self._backend.scalar(
                "SELECT COUNT(*) FROM frame_token_vectors WHERE frame_id = ?", (frame_id,)
            )
            or 0
        )
        chunk_token_vecs = 0
        if chunk_ids:
            marks = ",".join("?" for _ in chunk_ids)
            chunk_token_vecs = int(
                self._backend.scalar(
                    f"SELECT COUNT(*) FROM chunk_token_vectors WHERE chunk_id IN ({marks})",
                    chunk_ids,
                )
                or 0
            )
        expected_frame_token_vec = 1 if expects_tokens else frame_token_vec
        expected_chunk_token_vecs = (
            expected_chunks
            if (expects_tokens and expected_chunks > 1)
            else (0 if expects_tokens else chunk_token_vecs)
        )

        return IndexState(
            frame_id=frame_id,
            fts_current=fts_current,
            frame_vec=frame_vec_count,
            chunks=len(chunk_ids),
            expected_chunks=expected_chunks,
            chunk_vecs=chunk_vec_count,
            frame_token_vec=frame_token_vec,
            expected_frame_token_vec=expected_frame_token_vec,
            chunk_token_vecs=chunk_token_vecs,
            expected_chunk_token_vecs=expected_chunk_token_vecs,
        )

    def ensure_indexed(self, frame: Frame, *, prepared: _PreparedIndex | None = None) -> bool:
        """Repair authoritative projections under the scope's generation lock."""
        from gluomem.frames.generation import lock_scope_generation

        with self._db.transaction():
            lock_scope_generation(self._backend, frame.scope)
            frame = self.get_frame(frame.id, scope=frame.scope)
            if frame.status not in ("active", "candidate"):
                return False
            state = self.index_state(frame.id, scope=frame.scope)
            if state.ready:
                return False
        # Preparation may run outside this repair transaction. _index reacquires
        # generation and revalidates before publishing; an admission caller's
        # outer transaction still protects its complete repair/graph operation.
        return self._index(frame, prepared=prepared)

    def repair_indexes(self) -> list[int]:
        """Repair active/candidate projections in this store's scope."""
        repaired: list[int] = []
        for frame in self.all_frames():
            if self.ensure_indexed(frame):
                repaired.append(frame.id)
        return repaired

    def _index(self, frame: Frame, *, prepared: _PreparedIndex | None = None) -> bool:
        """Publish only a still-current active/candidate snapshot's projections."""
        from gluomem.frames.generation import lock_scope_generation

        if prepared is None or prepared.text != frame.indexable_text:
            prepared = self._prepare_index(frame.indexable_text)
        with self._db.transaction():
            lock_scope_generation(self._backend, frame.scope)
            current = self.get_frame(frame.id, scope=frame.scope)
            if (
                current.status not in ("active", "candidate")
                or current.content_hash != frame.content_hash
                or current.indexable_text != prepared.text
            ):
                return False
            self._write_index(current.id, prepared)
            return True

    def _prepare_index(self, text: str) -> _PreparedIndex:
        """Compute embeddings outside any DB transaction."""
        frame_vec, token_blob = _frame_vectors(self._embedder, text)
        assert_dim(frame_vec, self._embedder.dim)
        chunks = _chunk_text(text, self._chunking)
        if len(chunks) == 1 and chunks[0].content == text and frame_vec is not None:
            chunk_vecs = [frame_vec]
            chunk_token_blobs: tuple[bytes | None, ...] = ()
        else:
            chunk_vecs, chunk_token_blobs = _frame_vectors_batch(
                self._embedder, [c.content for c in chunks], include_tokens=token_blob is not None
            )
            if len(chunk_vecs) != len(chunks):
                raise RuntimeError(
                    f"embed_batch returned {len(chunk_vecs)} vectors for "
                    f"{len(chunks)} chunks; index not written"
                )
            for cv in chunk_vecs:
                assert_dim(cv, self._embedder.dim)
        return _PreparedIndex(
            text=text,
            frame_vec=frame_vec,
            chunks=chunks,
            chunk_vecs=chunk_vecs,
            token_blob=token_blob,
            chunk_token_blobs=chunk_token_blobs,
        )

    def _write_index(self, frame_id: int, prepared: _PreparedIndex) -> None:
        """Replace FTS, frame vec, and chunk rows inside the active transaction."""
        self._index_fts(frame_id, prepared.text)
        self._index_frame_vec(frame_id, prepared.frame_vec)
        if prepared.token_blob is None:
            self._backend.execute("DELETE FROM frame_token_vectors WHERE frame_id = ?", (frame_id,))
        else:
            self._backend.execute(
                "INSERT INTO frame_token_vectors(frame_id, multivec_blob) VALUES (?, ?) "
                "ON CONFLICT(frame_id) DO UPDATE SET multivec_blob = excluded.multivec_blob",
                (frame_id, prepared.token_blob),
            )
        self._index_chunks(
            frame_id, prepared.chunks, prepared.chunk_vecs, prepared.chunk_token_blobs
        )

    def _index_fts(self, frame_id: int, text: str) -> None:
        self._fts.upsert(frame_id, text, commit=False)

    def _index_frame_vec(self, frame_id: int, vec: np.ndarray) -> None:
        self._frames_vec.delete(frame_id, commit=False)
        self._frames_vec.add(frame_id, vec, commit=False)

    def _index_chunks(
        self,
        frame_id: int,
        chunks: list[Chunk],
        chunk_vecs: list[np.ndarray],
        chunk_token_blobs: tuple[bytes | None, ...] = (),
    ) -> None:
        self._delete_chunk_vecs(frame_id, commit=False)
        self._backend.execute(
            "DELETE FROM memory_frame_chunks WHERE frame_id = ?",
            (frame_id,),
        )
        for idx, (ch, vec) in enumerate(zip(chunks, chunk_vecs, strict=True)):
            chunk_id = self._backend.insert_returning_id(
                "INSERT INTO memory_frame_chunks"
                "(frame_id, chunk_idx, content, char_start, char_end) "
                "VALUES (?, ?, ?, ?, ?)",
                (frame_id, idx, ch.content, ch.char_start, ch.char_end),
            )
            self._chunks_vec.add(chunk_id, vec, commit=False)
            ctok = chunk_token_blobs[idx] if idx < len(chunk_token_blobs) else None
            if ctok is not None:
                self._backend.execute(
                    "INSERT INTO chunk_token_vectors(chunk_id, multivec_blob) VALUES (?, ?)",
                    (chunk_id, ctok),
                )

    def _delete_chunk_vecs(self, frame_id: int, *, commit: bool = True) -> None:
        chunk_rows = self._backend.fetchall(
            "SELECT id FROM memory_frame_chunks WHERE frame_id = ?",
            (frame_id,),
        )
        for (cid,) in chunk_rows:
            self._chunks_vec.delete(int(cid), commit=commit)

    def _delete_index_rows(self, frame_id: int, *, commit: bool = True) -> None:
        """Delete all FTS, frame vec, chunk, and chunk vec rows for ``frame_id``."""
        if commit:
            with self._db.transaction():
                self._delete_index_rows(frame_id, commit=False)
            return
        self._delete_chunk_vecs(frame_id, commit=False)
        self._fts.delete(frame_id, commit=False)
        self._frames_vec.delete(frame_id, commit=False)
        self._backend.execute("DELETE FROM frame_token_vectors WHERE frame_id = ?", (frame_id,))
        self._backend.execute(
            "DELETE FROM memory_frame_chunks WHERE frame_id = ?",
            (frame_id,),
        )

    def _find_by_hash(
        self,
        gop: str | None,
        h: str,
        *,
        frame_type: FrameType | None = None,
        scope: MemoryScope | None = None,
    ) -> Frame | None:
        eff_scope = self._eff_scope(scope)
        conditions = [scope_sql(), "content_hash = ?", "status IN ('active', 'candidate')"]
        params: list[Any] = [*eff_scope.as_tuple(), h]
        if gop is not None:
            conditions.append("gop_id = ?")
            params.append(gop)
        if frame_type is not None:
            conditions.append("frame_type = ?")
            params.append(frame_type)
        row = self._backend.fetchone(
            f"SELECT {_COLUMNS} FROM memory_frames WHERE {' AND '.join(conditions)} "
            f"ORDER BY id LIMIT 1",
            params,
        )
        return self._row_to_frame(row) if row is not None else None

    def _insert(
        self,
        *,
        scope: MemoryScope | None = None,
        gop: str,
        frame_type: FrameType,
        base_frame_id: int | None,
        content: str,
        kind: MemoryKind = "fact",
        status: FrameStatus = "active",
        importance: Importance,
        source: FrameSource,
        trust: Trust,
        confidence: float = 1.0,
        superseded_by: int | None = None,
        supersedes: int | None = None,
        conflicts_with: int | None = None,
        expires_at: str | None = None,
        pinned: bool = False,
        verified_by_user: bool = False,
        event_time: str | None,
        content_hash: str,
        created_at: str | None = None,
    ) -> int:
        """Insert a frame row (uncommitted) and return its assigned id."""
        eff_scope = self._eff_scope(scope)
        created_at_s = to_storage(created_at)
        event_time_s = to_storage(event_time)
        expires_at_s = None if pinned else to_storage(expires_at)
        if kind == "episode" and expires_at_s is None and not pinned:
            expires_at_s = episode_expiry(created_at_s or now_utc_iso(), self._lifecycle)
        max_t = self._backend.scalar(
            f"SELECT COALESCE(MAX(t), -1) FROM memory_frames WHERE {scope_sql()} AND gop_id = ?",
            (*eff_scope.as_tuple(), gop),
        )
        t = (int(max_t) if max_t is not None else -1) + 1
        common_cols = (
            "tenant_id, principal_id, namespace, frame_type, gop_id, t, "
            "base_frame_id, content, kind, status, importance, source, trust, "
            "confidence, superseded_by, supersedes, conflicts_with, expires_at, pinned, "
            "verified_by_user, event_time, content_hash"
        )
        common_vals = (
            *eff_scope.as_tuple(),
            frame_type,
            gop,
            t,
            base_frame_id,
            content,
            kind,
            status,
            importance,
            source,
            trust,
            float(confidence),
            superseded_by,
            supersedes,
            conflicts_with,
            expires_at_s,
            1 if pinned else 0,
            1 if verified_by_user else 0,
            event_time_s,
            content_hash,
        )
        cols, vals = common_cols, common_vals
        if created_at_s is not None:
            cols += ", created_at"
            vals = (*vals, created_at_s)
        placeholders = ", ".join("?" for _ in vals)
        frame_id = self._backend.insert_returning_id(
            f"INSERT INTO memory_frames ({cols}) VALUES ({placeholders})", vals
        )
        text = json.loads(content)["description"] if frame_type == "B" else content
        self._backend.execute(
            "INSERT INTO memory_frame_keys(frame_id, suppression_key) VALUES (?, ?)",
            (frame_id, suppression_key(text)),
        )
        return frame_id

    def _insert_indexed(
        self, *, index_text: str, prepared: _PreparedIndex | None = None, **row: Any
    ) -> Frame:
        """Embed ``index_text``, then insert the row and its index in one transaction."""
        prepared = prepared or self._prepare_index(index_text)
        eff_scope: MemoryScope = row["scope"]
        with self._db.transaction():
            get_or_create_session(self._backend, row["gop"], scope=eff_scope, commit=False)
            frame_id = self._insert(**row)
            self._write_index(frame_id, prepared)
        return self.get_frame(frame_id, scope=eff_scope)

    @staticmethod
    def _row_to_frame(row: Any) -> Frame:
        values = {col: row[col] for col in _COLUMNS.split(", ")}
        values["pinned"] = bool(values["pinned"])
        values["verified_by_user"] = bool(values["verified_by_user"])
        return Frame(**values)
