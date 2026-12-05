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
