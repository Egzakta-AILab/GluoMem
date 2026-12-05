# Handoff: GluoMem v6 Dual-Loop & Late-Interaction Unification

- **Goal:** Ship unified GluoMem `v6` (L0 profile + L1 witness-bound observations + L2 Int8 late-interaction MaxSim + graduated `AdaEvolve` ranker + PG `event_window` pushdown + hard retraction cascade) to `main` with verified 50k-unit scale latency and zero-leak safety. (Linear: N/A — meta-optimization campaign.)

## Done
- Implemented `gluomem/search/late_interaction.py` (native pure-PyTorch `TopKMultiVectorEncoder`, zero `trust_remote_code`/`fla`, `GMV1` Int8 codec), `gluomem/search/evolved_ranker.py` (graduated `AdaEvolve` + EN/SR date anchoring), and `gluomem/search/transcript_store.py` (incremental L0/L1/L2 SQLite+PG store, FTS5 50k fast path, `recall_dual_loop`, `purge_v6_layers_for_source_events`).
- Upgraded schema to `v6` (`SQLITE_SCHEMA_VERSION = 6`, Alembic `0006_v6_incremental_transcript_and_temporal.py`), added PG `event_window` SQL pushdown, wired retraction purge into `_scrub_source_event`/`retract_source`/`forget_scope`, stamped `valid_to` on frame supersession, and exposed `POST /v1/transcript:recall` + SDK `recall_dual_loop`.
- Verified:
  - `GluoMem\.venv\Scripts\ruff.exe check gluomem/search/... gluomem/storage/... gluomem/frames/lifecycle.py gluomem/service/... gluomem/client/...` → `All checks passed!`
  - `GluoMem\.venv\Scripts\pytest.exe tests/search tests/storage tests/migrations tests/frames tests/context tests/kg tests/write/test_source_first.py tests/test_transcript_recall.py -q` → `174 passed in 6.87s`
  - `pytest tests/test_harnesses_and_mcp.py tests/service/test_transcript_recall_endpoint.py` (outside Windows loopback sandbox) → `4/4 passed`
  - Real 50,000-unit SQLite `v6` benchmark → Tier-1 CPU BM25 `19.36 ms p95` (`<20 ms`), Tier-3 Hybrid Int8 MaxSim `24.15 ms p95` (`<45 ms`).

## Not Done
- **PostgreSQL live integration run:** Done when `pytest tests/migrations/test_alembic_postgres.py` runs against a live Postgres 16+ instance (unit/DDL parity tests pass; no live PG server was provisioned in this session).
- **QMSum 2 KiB L2 verbatim floor:** Done when `recall_dual_loop` reserves a configurable minimum L2 verbatim byte floor for dense meeting transcripts at `2 KiB` budgets (currently `2.8%–5.6%` on DeepSeek/GPT-6-Luna vs `22.2%` on GLM-5.3; recovers at `4 KiB`).
- **Cloud single-vector embedder wiring in `TranscriptStore`:** Done when `recall_dual_loop` accepts an optional OpenAI `text-embedding-3-small` adapter alongside `TopKMultiVectorEncoder` (validated in `gluomem-bench` Control A1 at `61.6%` GPT-6-Luna / `62.2%` GLM-5.3 4k).

## Next Command
```powershell
GluoMem\.venv\Scripts\pytest.exe GluoMem/tests/search GluoMem/tests/storage GluoMem/tests/migrations GluoMem/tests/frames -q
```

## Links
- Architecture doc: `docs/v6-dual-loop-late-interaction.md`
- Companion benchmark report: `../gluomem-bench/docs/research/GLUOMEM_V6_META_OPTIMIZATION_REPORT.md`
