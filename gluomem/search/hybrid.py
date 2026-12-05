"""Hybrid BM25 + vector search with RRF fusion, relevance scoring, reranking, and abstention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial

import numpy as np

from gluomem.config.app_config import (
    AppConfig,
    reranker_calibration_id,
)
from gluomem.context.working_memory import estimate_tokens
from gluomem.embedding.base import Embedder, QueryTokenEncoder, embed_query_text
from gluomem.embedding.compat import bind_embedder
from gluomem.embedding.reranker import Reranker
from gluomem.frames.eligibility import is_recall_eligible
from gluomem.frames.store import Frame, FrameStore
from gluomem.kg.graph import KnowledgeGraph
from gluomem.search.sanitize import sanitize
from gluomem.search.scoring import relevance, rrf
from gluomem.search.sources import (
    RecallSource,
    format_source_evidence,
    load_recall_sources,
    search_recall_sources,
)
from gluomem.storage.backend import FtsStore, VectorStore
from gluomem.storage.db import MindDB
from gluomem.storage.event_window import EventWindow
from gluomem.storage.postgres_backend import PgTsVectorStore, PgVectorStore
from gluomem.storage.scope import MemoryKind, MemoryScope, eligible_sql, resolve_scope, scope_sql
from gluomem.storage.sqlite_backend import SqliteFts5Store
from gluomem.storage.sqlite_vec import SqliteVecStore
from gluomem.timeutil import Clock, now_iso, parse_utc, to_storage, utc_key, utc_now
from gluomem.write.outbox import EpisodicTurnHit, search_episodic_outbox

__all__ = [
    "AbstentionDecision",
    "CandidatePool",
    "HybridOutboxSearchResult",
    "FrameRankOutcome",
    "HybridSearch",
    "RankedFrameCandidate",
    "SearchCandidate",
    "SearchHit",
    "SearchResult",
]

_FTS_OR_STOPWORDS: frozenset[str] = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "did",
        "does",
        "do",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "from",
        "by",
        "about",
        "my",
        "i",
        "me",
        "you",
        "your",
    }
)
_STRIP_PUNCT = "?!.,;:'\"()[]{}"


@dataclass(frozen=True, slots=True)
class RankedFrameCandidate:
    """One ranked frame candidate with optional chunk/token-matched focus coordinates."""

    frame_id: int
    score: float
    best_char_start: int | None = None
    best_char_end: int | None = None
    best_token_frac: float | None = None
    token_scored: bool = False
    token_blob: bytes | None = None


@dataclass(frozen=True, slots=True)
class FrameRankOutcome:
    """Ranked frame candidates plus query multi-vector and token-rerank coverage."""

    candidates: tuple[RankedFrameCandidate, ...]
    query_multivec: np.ndarray | None
    token_rerank_coverage: float


@dataclass
class SearchHit:
    """A single ranked search hit."""

    frame: Frame
    rrf: float
    relevance: float
    final: float
    rank: int = 0
    fusion: float = 0.0
    rerank: float | None = None
    sources: list[RecallSource] = field(default_factory=list)


@dataclass(frozen=True)
class AbstentionDecision:
    """Why a search did or did not abstain, on which scale."""

    enabled: bool
    abstained: bool
    reason: str
    score: str
    score_identity: str
    threshold: float
    calibration: str
    top_score: float | None
    candidates: int

    def as_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


@dataclass
class SearchResult:
    """The outcome of a :meth:`HybridSearch.search` call."""

    hits: list[SearchHit] = field(default_factory=list)
    abstained: bool = False
    lane_fetch: int = 0
    profile: str = "balanced"
    kg_lane_errors: int = 0
    abstention: AbstentionDecision | None = None


@dataclass
class HybridOutboxSearchResult:
    """Combined consolidated search result and unconsolidated episodic outbox hits."""

    result: SearchResult
    outbox_hits: list[EpisodicTurnHit] = field(default_factory=list)


@dataclass(frozen=True)
class SearchCandidate:
    """Eligible frame and raw features from the runtime retrieval lanes."""

    frame: Frame
    fts_rank: int | None
    vec_rank: int | None
    days_since_created: float
    access_count: int
    bfs_distance: int
    importance_level: str
    kg_rank: int | None = None
    source_rank: int | None = None
    source: RecallSource | None = None


@dataclass
class CandidatePool:
    """Raw candidates and lane diagnostics before fusion or reranking."""

    rows: list[SearchCandidate]
    lane_fetch: int
    kg_lane_errors: int


class HybridSearch:
    """Config-driven hybrid BM25 + vector search."""

    def __init__(
        self,
        db: MindDB,
        store: FrameStore,
        cfg: AppConfig,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        kg: KnowledgeGraph | None = None,
        clock: Clock | None = None,
        scope: MemoryScope | None = None,
    ) -> None:
        self._db: MindDB = db
        self._clock: Clock = clock or utc_now
        self._store: FrameStore = store
        self._cfg: AppConfig = cfg
        self._scope: MemoryScope = resolve_scope(scope) if scope is not None else store.scope
        if embedder is None:
            embedder = store.embedder
        elif embedder is not store.embedder:
            bind_embedder(db, embedder)
        self._embedder: Embedder = embedder
        abstain = cfg.search.abstain
        if abstain.enabled and abstain.score == "rerank" and reranker is None:
            raise ValueError(
                "search.abstain.score='rerank' needs a reranker; none was given, "
                "so the gate would have no logit to read"
            )
        self._reranker: Reranker | None = reranker
        self._kg: KnowledgeGraph | None = kg
        self._fts: FtsStore = db.fts
        self._frames_vec: VectorStore = db.frame_vec
        self._chunks_vec: VectorStore = db.chunk_vec

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    def search(
        self,
        query: str,
        *,
        profile: str | None = None,
        limit: int = 10,
        since: str | None = None,
        until: str | None = None,
        scope: MemoryScope | None = None,
        now: datetime | str | None = None,
        now_iso: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        token_budget: int | None = None,
        include_sources: bool = False,
        query_vector: np.ndarray | None = None,
    ) -> SearchResult:
        """Run a hybrid BM25 + vector search and return a :class:`SearchResult`."""
        cfg = self._cfg
        s = resolve_scope(scope, default=self._scope)
        prof_name = profile or cfg.search.default_profile
        weights = cfg.scoring.profiles[prof_name].weights

        eff_now = (
            parse_utc(now)
            if now is not None
            else (parse_utc(now_iso) if now_iso is not None else self._clock())
        )
        pool = self.candidates(
            query,
            scope=s,
            now=eff_now,
            limit=limit,
            since=since,
            until=until,
            profile=prof_name,
            kinds=kinds,
            query_vector=query_vector,
        )
        hits: list[SearchHit] = []
        for row in pool.rows:
            if row.fts_rank is None and row.vec_rank is None and row.kg_rank is not None:
                rrf_score = 1.0 / (cfg.search.rrf_k + row.kg_rank)
            else:
                rrf_score = rrf(row.fts_rank, row.vec_rank, cfg.search.rrf_k)
            if row.source_rank is not None:
                rrf_score += 1.0 / (cfg.search.rrf_k + row.source_rank)
            rel = relevance(
                days_since_created=row.days_since_created,
                access_count=row.access_count,
                bfs_distance=row.bfs_distance,
                importance_level=row.importance_level,
                scoring=cfg.scoring,
                weights=weights,
            )
            fused = rrf_score * rel
            hits.append(
                SearchHit(frame=row.frame, rrf=rrf_score, relevance=rel, final=fused, fusion=fused)
            )

        hits.sort(key=lambda h: (h.final, -h.frame.id), reverse=True)

        if cfg.search.rerank.enabled and self._reranker is not None and hits:
            hits = self._rerank_pool(query, hits)

        for i, h in enumerate(hits):
            h.rank = i

        decision = self._abstention(hits, prof_name)
        abstained = decision.abstained
        max_hits = max(0, limit)
        if abstained:
            hits = []
        elif token_budget is not None:
            if token_budget <= 0 or max_hits == 0:
                hits = []
            else:
                packed: list[SearchHit] = []
                used_tokens = 0
                for hit in hits:
                    if len(packed) >= max_hits:
                        break
                    hit_tokens = estimate_tokens(hit.frame.indexable_text)
                    if used_tokens + hit_tokens <= token_budget:
                        packed.append(hit)
                        used_tokens += hit_tokens
                for i, h in enumerate(packed):
                    h.rank = i
                hits = packed
        else:
            hits = hits[:max_hits]

        if include_sources and hits:
            matched_sources = {row.frame.id: row.source for row in pool.rows if row.source}
            sources = load_recall_sources(
                self._db.backend,
                [hit.frame.id for hit in hits if hit.frame.id not in matched_sources],
                scope=s,
                now_key=max(utc_key(eff_now), utc_key(self._clock())),
            )
            remaining_bytes = 8192
            remaining_tokens = (
                token_budget - sum(estimate_tokens(hit.frame.indexable_text) for hit in hits)
                if token_budget is not None
                else None
            )
            for hit in hits:
                matched = matched_sources.get(hit.frame.id)
                for source in [matched] if matched is not None else sources.get(hit.frame.id, []):
                    evidence = format_source_evidence(source, event_time=hit.frame.event_time)
                    size = len(evidence.encode("utf-8"))
                    tokens = estimate_tokens(evidence)
                    if size > remaining_bytes or (
                        remaining_tokens is not None and tokens > remaining_tokens
                    ):
                        continue
                    hit.sources.append(source)
                    remaining_bytes -= size
                    if remaining_tokens is not None:
                        remaining_tokens -= tokens

        return SearchResult(
            hits=hits,
            abstained=abstained,
            lane_fetch=pool.lane_fetch,
            profile=prof_name,
            kg_lane_errors=pool.kg_lane_errors,
            abstention=decision,
        )

    def rank_frames_for_recall(
        self,
        query: str,
        *,
        scope: MemoryScope,
        limit: int,
        query_multivec: np.ndarray | None = None,
        only_event_ids: frozenset[str] | None = None,
    ) -> FrameRankOutcome:
        """Rank a scoped hybrid shortlist with chunk- and frame-level token MaxSim when available.

        When ``only_event_ids`` is given, resolves active scoped frames for those exact
        source events directly so targeted follow-up fetches never miss events outside
        a top-K shortlist. If only a subset of frames carry stored token vectors,
        unindexed frames retain their original positions while indexed frames reorder
        strictly among their own occupied slots (no score-scale mixing).
        """
        from gluomem.search.late_interaction import (
            QuantizedMultiVector,
            cpu_maxsim_score_and_focus_int8,
        )

        mean: np.ndarray | None = None
        tokens: np.ndarray | None = None
        if query_multivec is not None:
            q_arr = np.asarray(query_multivec, dtype=np.float32)
            if q_arr.ndim == 2 and q_arr.shape[0] > 0:
                tokens = q_arr
                q_mean = q_arr.mean(axis=0)
                if q_mean.shape[0] == self._embedder.dim:
                    norm = float(np.linalg.norm(q_mean))
                    if norm > 1e-12:
                        mean = q_mean / norm
        elif isinstance(self._embedder, QueryTokenEncoder):
            mean, tokens = self._embedder.encode_for_search(query)

        if only_event_ids is not None:
            if not only_event_ids:
                return FrameRankOutcome((), tokens, 0.0)
            ev_list = sorted(only_event_ids)
            ev_marks = ",".join("?" for _ in ev_list)
            now_key = now_iso()
            ev_rows = self._db.backend.fetchall(
                "SELECT DISTINCT p.frame_id FROM memory_provenance p "
                "JOIN memory_frames f ON f.id = p.frame_id "
                "JOIN source_events e ON e.id = p.source_event_id "
                f"WHERE {scope_sql('p')} AND {scope_sql('f')} AND {scope_sql('e')} "
                f"AND {eligible_sql('f')} AND p.span_verified = 1 "
                f"AND e.event_id IN ({ev_marks}) "
                "AND NOT EXISTS ("
                f"  SELECT 1 FROM source_retractions r "
                f"  WHERE {scope_sql('r')} AND r.source_ref = e.source_ref"
                ") AND NOT EXISTS ("
                f"  SELECT 1 FROM source_events newer "
                f"  WHERE {scope_sql('newer')} "
                "  AND newer.event_id = e.event_id AND newer.revision > e.revision"
                ") ORDER BY p.frame_id ASC LIMIT ?",
                (
                    *scope.as_tuple(),
                    *scope.as_tuple(),
                    *scope.as_tuple(),
                    now_key,
                    *ev_list,
                    *scope.as_tuple(),
                    *scope.as_tuple(),
                    max(1, limit),
                ),
            )
            ids = [int(r["frame_id"]) for r in ev_rows]
            if not ids:
                return FrameRankOutcome((), tokens, 0.0)
            base = [RankedFrameCandidate(fid, 1.0) for fid in ids]
        else:
            hits = self.search(query, scope=scope, limit=limit, query_vector=mean).hits
            if not hits:
                return FrameRankOutcome((), tokens, 0.0)
            ids = [hit.frame.id for hit in hits]
            base = [RankedFrameCandidate(hit.frame.id, float(hit.final)) for hit in hits]
        if tokens is None or tokens.ndim != 2 or tokens.shape[0] == 0:
            return FrameRankOutcome(tuple(base), tokens, 0.0)

        marks = ",".join("?" for _ in ids)
        frame_rows = self._db.backend.fetchall(
            "SELECT v.frame_id, v.multivec_blob FROM frame_token_vectors v "
            "JOIN memory_frames f ON f.id = v.frame_id "
            f"WHERE {scope_sql('f')} AND v.frame_id IN ({marks})",
            (*scope.as_tuple(), *ids),
        )
        frame_blobs = {int(r["frame_id"]): bytes(r["multivec_blob"]) for r in frame_rows}

        chunk_rows = self._db.backend.fetchall(
            "SELECT c.frame_id, c.char_start, c.char_end, v.multivec_blob "
            "FROM chunk_token_vectors v "
            "JOIN memory_frame_chunks c ON c.id = v.chunk_id "
            "JOIN memory_frames f ON f.id = c.frame_id "
            f"WHERE {scope_sql('f')} AND c.frame_id IN ({marks}) "
            "ORDER BY c.frame_id, c.chunk_idx ASC",
            (*scope.as_tuple(), *ids),
        )
        chunks_by_frame: dict[int, list[tuple[int | None, int | None, bytes]]] = {}
        for r in chunk_rows:
            chunks_by_frame.setdefault(int(r["frame_id"]), []).append(
                (
                    int(r["char_start"]) if r["char_start"] is not None else None,
                    int(r["char_end"]) if r["char_end"] is not None else None,
                    bytes(r["multivec_blob"]),
                )
            )

        indexed_positions: list[int] = []
        scored_candidates: list[RankedFrameCandidate] = []
        scored_scores: list[float] = []

        for pos, fid in enumerate(ids):
            chunk_entries = chunks_by_frame.get(fid)
            if chunk_entries:
                chunk_docs = [QuantizedMultiVector.from_bytes(b) for _, _, b in chunk_entries]
                if chunk_docs[0].dim <= tokens.shape[1]:
                    c_scores, c_focus = cpu_maxsim_score_and_focus_int8(tokens, chunk_docs)
                    best_idx = int(np.argmax(c_scores))
                    c_start, c_end, c_blob = chunk_entries[best_idx]
                    best_score = float(c_scores[best_idx])
                    indexed_positions.append(pos)
                    scored_scores.append(best_score)
                    scored_candidates.append(
                        RankedFrameCandidate(
                            frame_id=fid,
                            score=best_score,
                            best_char_start=c_start,
                            best_char_end=c_end,
                            best_token_frac=float(c_focus[best_idx]),
                            token_scored=True,
                            token_blob=c_blob,
                        )
                    )
                    continue
            f_blob = frame_blobs.get(fid)
            if f_blob is not None:
                f_doc = QuantizedMultiVector.from_bytes(f_blob)
                if f_doc.dim <= tokens.shape[1]:
                    f_scores, f_focus = cpu_maxsim_score_and_focus_int8(tokens, [f_doc])
                    f_score = float(f_scores[0])
                    indexed_positions.append(pos)
                    scored_scores.append(f_score)
                    scored_candidates.append(
                        RankedFrameCandidate(
                            frame_id=fid,
                            score=f_score,
                            best_token_frac=float(f_focus[0]),
                            token_scored=True,
                            token_blob=f_blob,
                        )
                    )

        coverage = len(indexed_positions) / len(ids)
        if not indexed_positions:
            return FrameRankOutcome(tuple(base), tokens, 0.0)

        order = np.argsort(-np.asarray(scored_scores, dtype=np.float64), kind="stable")
        merged = list(base)
        for slot, idx in zip(indexed_positions, order, strict=True):
            merged[slot] = scored_candidates[int(idx)]
        return FrameRankOutcome(tuple(merged), tokens, coverage)

    def focused_frame_ids(self, query: str, *, scope: MemoryScope, limit: int) -> list[int]:
        """Return scoped frame IDs ranked with token MaxSim when indexed."""
        outcome = self.rank_frames_for_recall(query, scope=scope, limit=limit)
        return [c.frame_id for c in outcome.candidates]

    def search_with_outbox(
        self,
        query: str,
        *,
        profile: str | None = None,
        limit: int = 10,
        outbox_limit: int = 10,
        unconsolidated_only: bool = True,
        source_ref: str | None = None,
        since: str | None = None,
        until: str | None = None,
        scope: MemoryScope | None = None,
        now: datetime | str | None = None,
        now_iso: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        token_budget: int | None = None,
    ) -> HybridOutboxSearchResult:
        """Run consolidated hybrid recall alongside zero-LLM episodic outbox search."""
        s = resolve_scope(scope, default=self._scope)
        result = self.search(
            query,
            profile=profile,
            limit=limit,
            since=since,
            until=until,
            scope=s,
            now=now,
            now_iso=now_iso,
            kinds=kinds,
            token_budget=token_budget,
        )
        outbox_hits = search_episodic_outbox(
            self._db.backend,
            query,
            scope=s,
            limit=outbox_limit,
            unconsolidated_only=unconsolidated_only,
            source_ref=source_ref,
        )
        return HybridOutboxSearchResult(result=result, outbox_hits=outbox_hits)

    def candidates(
        self,
        query: str,
        *,
        scope: MemoryScope,
        now: datetime,
        lane_fetch: int | None = None,
        limit: int = 10,
        since: str | None = None,
        until: str | None = None,
        profile: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        query_vector: np.ndarray | None = None,
    ) -> CandidatePool:
        """Retrieve raw features using runtime scope, eligibility and logical time."""
        cfg = self._cfg
        prof_name = profile or cfg.search.default_profile
        weights = cfg.scoring.profiles[prof_name].weights
        allowed_kinds = frozenset(kinds) if kinds else None
        mult = (
            cfg.search.lane_fetch_time_mult
            if since is not None or until is not None
            else cfg.search.lane_fetch_mult
        )
        fetch = lane_fetch if lane_fetch is not None else max(1, limit) * int(mult)
        if allowed_kinds is not None and lane_fetch is None:
            fetch = max(fetch, max(1, limit) * max(4, int(cfg.search.lane_fetch_time_mult)))
        now_str = now_iso(now)
        event_window = (since, until) if since is not None or until is not None else None
        fts_ids = self._fts_lane(
            query, fetch, scope=scope, now_iso=now_str, kinds=kinds, event_window=event_window
        )
        vec_ids = self._vec_lane(
            query,
            fetch,
            scope=scope,
            now_iso=now_str,
            kinds=kinds,
            event_window=event_window,
            query_vector=query_vector,
        )
        fts_ranks = {fid: rank for rank, fid in enumerate(fts_ids)}
        vec_ranks = {fid: rank for rank, fid in enumerate(vec_ids)}
        sources = (
            search_recall_sources(
                self._db.backend,
                query,
                fetch,
                scope=scope,
                now_key=max(now_str, utc_key(self._clock())),
                kinds=kinds,
                event_window=event_window,
                stopwords=_FTS_OR_STOPWORDS,
            )
            if cfg.search.source_lexical_enabled
            else {}
        )
        source_ranks = {fid: rank for rank, fid in enumerate(sources)}
        ids = list(dict.fromkeys([*fts_ids, *vec_ids, *sources]))
        seen_ids = set(ids)
        errors = 0
        ctx: dict[int, int] = {}
        if self._kg is not None:
            try:
                ctx = self._kg.contextual(
                    query,
                    cfg.kg,
                    depth=cfg.scoring.bfs_depth,
                    scope=scope,
                    now_iso=to_storage(now),
                )
            except Exception:
                errors += 1

        kg_bridge_ids: list[int] = []
        if cfg.search.kg_bridge_expansion and weights.contextual > 0 and ctx:
            kg_missing = sorted(
                (
                    (hop, fid)
                    for fid, hop in ctx.items()
                    if fid not in seen_ids and 0 <= hop <= cfg.scoring.bfs_depth
                ),
                key=lambda pair: (pair[0], -pair[1]),
            )
            kg_bridge_ids = [fid for _hop, fid in kg_missing[:fetch]]

        frames = self._store.get_frames([*ids, *kg_bridge_ids], scope=scope)
        rows: list[SearchCandidate] = []
        for fid in ids:
            frame = frames.get(fid)
            if frame is None or not is_recall_eligible(frame, now=now):
                continue
            if allowed_kinds is not None and frame.kind not in allowed_kinds:
                continue
            if not _event_time_in_range(frame.event_time, since, until):
                continue
            rows.append(
                SearchCandidate(
                    frame,
                    fts_ranks.get(fid),
                    vec_ranks.get(fid),
                    _days_since_created(frame.created_at, now),
                    frame.access_count,
                    ctx.get(fid, cfg.scoring.bfs_depth + 1),
                    frame.importance,
                    source_rank=source_ranks.get(fid),
                    source=sources.get(fid),
                )
            )

        bridge_rank = 0
        for fid in kg_bridge_ids:
            frame = frames.get(fid)
            if frame is None or not is_recall_eligible(frame, now=now):
                continue
            if allowed_kinds is not None and frame.kind not in allowed_kinds:
                continue
            if not _event_time_in_range(frame.event_time, since, until):
                continue
            bridge_rank += 1
            rows.append(
                SearchCandidate(
                    frame,
                    None,
                    None,
                    _days_since_created(frame.created_at, now),
                    frame.access_count,
                    ctx[fid],
                    frame.importance,
                    kg_rank=bridge_rank,
                )
            )
        return CandidatePool(rows, fetch, errors)

    def _abstention(self, hits: list[SearchHit], profile: str) -> AbstentionDecision:
        cfg = self._cfg
        abstain = cfg.search.abstain
        if abstain.score == "rerank":
            identity = f"rerank/{reranker_calibration_id(cfg)}"
            scores = [h.rerank for h in hits if h.rerank is not None]
        else:
            identity = f"fusion/rrf_k={cfg.search.rrf_k}/profile={profile}"
            scores = [h.fusion for h in hits]
        top = max(scores) if scores else None
        if top is None:
            reason = "no_hits"
        elif not abstain.enabled:
            reason = "disabled"
        elif top < abstain.threshold:
            reason = "below_threshold"
        else:
            reason = "sufficient"
        return AbstentionDecision(
            enabled=abstain.enabled,
            abstained=abstain.enabled and reason in ("no_hits", "below_threshold"),
            reason=reason,
            score=abstain.score,
            score_identity=identity,
            threshold=abstain.threshold,
            calibration=abstain.calibration or "uncalibrated",
            top_score=top,
            candidates=len(hits),
        )

    def _fts_lane(
        self,
        query: str,
        lane_fetch: int,
        *,
        scope: MemoryScope,
        now_iso: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        event_window: EventWindow | None = None,
    ) -> list[int]:
        """BM25 lane: sanitize query and run FTS MATCH (with OR and LIKE fallbacks)."""
        s = resolve_scope(scope, default=self._scope)
        fetch = int(lane_fetch)
        if fetch <= 0:
            return []
        sanitized = sanitize(query)
        if event_window is not None and isinstance(self._fts, (SqliteFts5Store, PgTsVectorStore)):
            search = partial(self._fts.search, event_window=event_window)
            search_like = partial(self._fts.search_like, event_window=event_window)
        else:
            search = self._fts.search
            search_like = self._fts.search_like
        if not sanitized:
            return search_like(query, fetch, scope=s, now_iso=now_iso, kinds=kinds)
        strict_ids = search(
            sanitized, fetch, scope=s, now_iso=now_iso, match_any=False, kinds=kinds
        )
        search_cfg = self._cfg.search
        fill_partial = search_cfg.fts_or_fill_partial_results and len(strict_ids) < fetch
        if search_cfg.fts_or_fallback and (not strict_ids or fill_partial):
            raw_tokens = sanitized.split()
            if len(raw_tokens) >= 2:
                meaningful = [
                    tok
                    for tok in raw_tokens
                    if tok.strip('"').strip(_STRIP_PUNCT).lower() not in _FTS_OR_STOPWORDS
                ]
                if not meaningful:
                    meaningful = raw_tokens
                relaxed_ids = search(
                    " ".join(meaningful),
                    fetch,
                    scope=s,
                    now_iso=now_iso,
                    match_any=True,
                    kinds=kinds,
                )
                seen = set(strict_ids)
                for fid in relaxed_ids:
                    if fid not in seen:
                        seen.add(fid)
                        strict_ids.append(fid)
                        if len(strict_ids) >= fetch:
                            break
        return strict_ids[:fetch]

    def _vec_lane(
        self,
        query: str,
        lane_fetch: int,
        *,
        scope: MemoryScope,
        now_iso: str | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        event_window: EventWindow | None = None,
        query_vector: np.ndarray | None = None,
    ) -> list[int]:
        """Vector lane: chunk-level KNN primary, supplemented by whole-frame KNN."""
        s = resolve_scope(scope, default=self._scope)
        fetch = int(lane_fetch)
        if fetch <= 0:
            return []
        qvec = query_vector if query_vector is not None else embed_query_text(self._embedder, query)
        chunk_search = self._chunks_vec.search
        if event_window is not None and isinstance(
            self._chunks_vec, (SqliteVecStore, PgVectorStore)
        ):
            chunk_search = partial(self._chunks_vec.search, event_window=event_window)
        chunk_hits = chunk_search(qvec, fetch, scope=s, now_iso=now_iso, kinds=kinds)
        ids: list[int] = []
        seen: set[int] = set()
        if chunk_hits:
            chunk_ids = [int(cid) for cid, _dist in chunk_hits]
            chunk_to_frame = self._store.resolve_chunk_frames(chunk_ids, scope=s)
            for cid in chunk_ids:
                fid = chunk_to_frame.get(cid)
                if fid is not None and fid not in seen:
                    seen.add(fid)
                    ids.append(fid)
            ids = self._eligible(ids, scope=s, now_iso=now_iso)
            seen = set(ids)
            if len(ids) >= min(fetch, 5):
                return ids[:fetch]

        frame_search = self._frames_vec.search
        if event_window is not None and isinstance(
            self._frames_vec, (SqliteVecStore, PgVectorStore)
        ):
            frame_search = partial(self._frames_vec.search, event_window=event_window)
        frame_hits = frame_search(qvec, fetch, scope=s, now_iso=now_iso, kinds=kinds)
        frame_ids = self._eligible(
            [int(fid) for fid, _dist in frame_hits], scope=s, now_iso=now_iso
        )
        for fid in frame_ids:
            if fid not in seen:
                seen.add(fid)
                ids.append(fid)
                if len(ids) >= fetch:
                    break
        return ids[:fetch]

    def _eligible(
        self,
        ids: list[int],
        *,
        scope: MemoryScope,
        now_iso: str | None = None,
    ) -> list[int]:
        """Drop recall-ineligible frame ids, preserving lane order."""
        eligible = self._store.filter_eligible_ids(ids, scope=scope, now_iso=now_iso)
        return [fid for fid in ids if fid in eligible]

    def _rerank_pool(
        self,
        query: str,
        hits: list[SearchHit],
    ) -> list[SearchHit]:
        """Rerank the top ``rerank.pool`` hits with the cross-encoder."""
        pool_size = int(self._cfg.search.rerank.pool)
        if pool_size <= 0 or not hits:
            return hits
        pooled = hits[:pool_size]
        rest = hits[pool_size:]

        docs = [h.frame.indexable_text for h in pooled]
        logits = self._reranker.score(query, docs) if self._reranker else []
        for h, logit in zip(pooled, logits, strict=True):
            h.rerank = float(logit)
            h.final = h.rerank

        pooled.sort(key=lambda h: (h.final, -h.frame.id), reverse=True)
        return pooled + rest


def _days_since_created(created_at: str, now: datetime) -> float:
    try:
        dt = parse_utc(created_at)
    except ValueError:
        return 0.0
    delta = (parse_utc(now) - dt).total_seconds() / 86400.0
    return max(0.0, delta)


def _event_time_in_range(event_time: str | None, since: str | None, until: str | None) -> bool:
    if since is None and until is None:
        return True
    if event_time is None:
        return False
    et = utc_key(event_time)
    if since is not None and et < utc_key(since):
        return False
    if until is not None and et > utc_key(until):
        return False
    return True
