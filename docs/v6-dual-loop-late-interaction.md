# GluoMem v6 — Dual-Loop Memory, Int8 Late Interaction & 50k Fast-Path Architecture

Date: `2026-12-05`  
Schema Version: `SQLITE_SCHEMA_VERSION = 6` / Alembic `0006_v6_incremental_transcript_and_temporal`

## Overview

GluoMem `v6` graduates the verified Phase-1–Phase-4 meta-optimization architecture into core `GluoMem` with full SQLite + PostgreSQL parity and zero relaxation of source-event provenance or retraction fences.

### Three-Layer Dual-Loop Storage (`gluomem/search/transcript_store.py`)
1. **L0 — `scope_profiles`:** Compact living scope profile bullets updated asynchronously during sleep-time consolidation.
2. **L1 — `distilled_observations`:** Dated `[YYYY-MM-DD] fact` observations explicitly bound to `source_event_id` witness records.
3. **L2 — `transcript_units` + `transcript_unit_vec` + `transcript_units_fts`:** Incremental, scope-partitioned verbatim transcript index storing:
   - Native `GMV1` symmetric per-token `int8` + `fp16` scale multi-vector BLOBs (`5.21 KB/turn` at `d=128`, `10.34 KB/turn` at `d=256`, `0.00 pp` accuracy loss vs FP16).
   - Cached per-unit `fp16` mean vector for sub-3ms Stage-1 matrix prefiltering.
   - SQLite FTS5 lexical index with `LIMIT 1 OFFSET 512` large-scope routing (bounded high-selectivity `AND` + rare-term `OR` fallback).

### Key Modules Added / Updated
- `gluomem/search/late_interaction.py` — Native pure-PyTorch `TopKMultiVectorEncoder` (`Qwen3_5TextModel` + `head.weight`, zero `trust_remote_code`, zero `fla`), `QuantizedMultiVector` (`GMV1`) codec, and CPU `cpu_maxsim_rerank_int8`.
- `gluomem/search/evolved_ranker.py` — Graduated Stage-1 SkyDiscover `AdaEvolve` ranker (peak-gated IDF cross-session entity bridging, radius-2 asymmetric context spread, delayed soft session diversity, median-size density scaling) + EN/SR (Latin & Cyrillic) relative-date anchoring.
- `gluomem/search/transcript_store.py` — Incremental L0/L1/L2 persistence, `recall_dual_loop(...)`, and `purge_v6_layers_for_source_events(...)`.
- `gluomem/storage/event_window.py`, `postgres_backend.py`, `pg_schema.py`, `sqlite_backend.py`, `schema.sql`, `migrations/versions/0006_v6_incremental_transcript_and_temporal.py` — Schema `v6` DDL and PostgreSQL `event_window` SQL pushdown.
- `gluomem/frames/lifecycle.py` — Hard deletion cascade wired into `_scrub_source_event`, `retract_source`, and `forget_scope`, plus `valid_to` supersession timestamping in `supersede_frame_and_dependents`.
- `gluomem/service/app.py`, `service/schemas.py`, `client/models.py`, `client/sdk.py` — `POST /v1/transcript:recall` and `recall_dual_loop(...)` parity across HTTP and Embedded SDKs.

## Verified Performance & Safety
- **50,000-unit Real SQLite `v6` Scale Benchmark:** Bulk load `1.47 s`; Tier-1 CPU BM25 **`15.65 ms p50 / 19.36 ms p95`** (39× faster than legacy `760 ms`); Tier-3 Hybrid Int8 MaxSim (`K=128`) **`22.85 ms p50 / 24.15 ms p95`**.
- **Retraction & Scope Isolation:** `0` cross-scope leaks and `0` L0/L1/L2 resurrections across unit tests (`tests/search/test_v6_transcript_store_and_retraction.py`) and Stage-3 Sealed Holdout (`0/0` post-withdrawal leaks across all 3 readers vs `1/1` on Mem0 2.2.1, Hindsight 4-Net, and Mastra OM).
- **Stage-3 Sealed Holdout (`gluomem-bench`):** Full results, paired bootstrap 95% CIs, and Control A/B fixed-backbone ablations in `gluomem-bench/docs/research/GLUOMEM_V6_META_OPTIMIZATION_REPORT.md`.

## Recalling ordinary writes through the agent API

The embedded, synchronous HTTP and asynchronous HTTP clients accept `recall_dual_loop(query, max_bytes=...)`. The extended agent tool pack exposes the same operation as `memory_recall_transcript`. The host supplies tenant, principal and namespace. The HTTP endpoint accepts a UTF-8 packet budget from 64 to 16,384 bytes.

Use `detail="compact"` on the agent tool to keep the evidence text, frame IDs, event IDs, revisions and quote offsets. The default full response also includes source coordinates, participant identity and retrieval diagnostics. The byte budget applies to packet text in both views.

Ordinary indexed frames contribute eligible, verified passages from the current source revision. This also works with documents written before this reader was installed, when their stored provenance verifies. Each selected native passage has a citation with its frame ID, event ID, revision, source reference, message and participant when available. The source and packet offsets are half-open **Unicode character** offsets. A caller can quote `packet[c.packet_start:c.packet_end]` and open the supporting record with `expand_source(frame_id=c.frame_id)` in the same scope.

Materialized v6 units, observations and profiles continue to return their respective IDs. Their lines may appear alongside native citations. A packet can therefore contain text outside the cited character ranges. Historical inspection of ordinary frames uses explicit source expansion with `include_history=True` where history was retained.

To use the same multilingual text encoder as the v7 experiment, pass a `TopKMultiVectorEncoder(snapshot, dim=256, device="cuda")` instance as `embedder=` to `EmbeddedMemoryClient.open` or the service's `FrameStore`. Configure a 256-dimensional embedding entry and store. The instance implements document and query mean pooling for normal frame indexes and continues to expose token vectors for late interaction. Use an immutable checkpoint directory named after its revision for a portable index fingerprint.

For a question answerable from one current source, call `recall_dual_loop(query, source_limit=1, max_bytes=2048)`. The extended agent tool accepts the same arguments plus `detail="compact"`. The limit counts distinct source events. A source can contribute multiple frames or attributed messages. For a timeline, handoff, or comparison across records, omit the limit to search the ordinary multi-source and materialized memory layers.

To enable token-level reranking, construct the encoder with `index_token_vectors=True` and ingest through the normal write path. The store saves one quantized token matrix per frame (and per chunk in `chunk_token_vectors` when a frame spans multiple chunks). Token-level MaxSim reranking applies automatically to both default multi-source recall and explicit `source_limit` recall, and centers clipped excerpts on the best-matching chunk window. If only a subset of shortlisted frames carry stored token vectors, unindexed frames retain their hybrid shortlist slots while indexed frames reorder among their own slots, and `token_rerank_coverage` reports the scored fraction. Existing databases upgrade without encoding old records. Use `FrameStore.rebuild_index(db, encoder, chunking=cfg.chunking)` or `store.repair_indexes()` to populate the projection for existing frames.

For progressive, evidence-conditioned multi-step recall without a pre-retrieval router, pass `include_candidates=True` to receive factual metadata (`rank`, `score`, `score_ratio`, `participant_id`, `observed_at`, `included`, `bytes_available`) for both packed and deferred eligible sources alongside `deferred_sources`. On a follow-up step, pass `exclude_event_ids=[...]` (to fetch only unread delta witnesses) or `only_event_ids=[...]` (to open specific deferred witnesses under a byte budget) without re-sending already-read evidence.
