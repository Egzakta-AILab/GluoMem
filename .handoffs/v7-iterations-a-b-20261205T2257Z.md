# Handoff: GluoMem v7 Iterations A & B → Iteration C (Multimodal & Multilingual)

- **Goal:** Ship zero-heuristic, chunk/token-aware multilingual MaxSim recall and progressive evidence-conditioned recall on `main`, then build native multimodal memory (vision/audio/video) without brittle heuristics. (Linear: N/A)

## Done
- **Iteration A (PR #24 hardening):**
  - Enabled MaxSim token reranking on default multi-source recall (`source_limit=None`) and HTTP `/v1/transcript:recall`, reusing a single query forward pass across L1, L2, and native frames (`gluomem/search/hybrid.py`, `gluomem/search/transcript_store.py`).
  - Added `chunk_token_vectors` (SQLite v7 + Alembic `0007_frame_tokens`), wired token vectors into `IndexState`/`repair_indexes`, and added `cpu_maxsim_score_and_focus_int8()` for zero-heuristic sub-chunk window centering.
  - Replaced silent all-or-nothing fallback with slot-preserving partial-index reranking + `token_rerank_coverage`.
  - Replaced oldest-first SQLite FTS5 query with scope-partitioned `(scope_status, search_content)` (`unicode61 remove_diacritics 2`) bounded-BM25 FTS5 and added PostgreSQL GIN index `idx_transcript_units_dated_fts`.
  - Added `_clamp_packet_and_citations()` to preserve exact citation slices under UTF-8 truncation, cross-script entity folding, and portable `TopKMultiVectorEncoder.fingerprint`.
- **Iteration B (Progressive recall API):**
  - Added `include_candidates`, `exclude_event_ids`, `only_event_ids` (with direct scoped event-ID resolution), `TranscriptCandidateModel`, and `deferred_sources` across core, SDK, HTTP service, and `memory_recall_transcript` (`detail="compact"` emits top-5 deferred candidates with nulls stripped).
- **Verified:**
  - `GluoMem\.venv\Scripts\ruff.exe check GluoMem && ruff format --check GluoMem` → `All checks passed! 229 files already formatted`
  - `GluoMem\.venv\Scripts\pyrefly.exe check` → `0 errors`
  - `GluoMem\.venv\Scripts\pytest.exe tests/search tests/frames tests/storage tests/migrations tests/test_transcript_recall.py tests/test_cited_evidence.py tests/test_docs_links.py tests/test_evidence_selection.py tests/test_previous_evidence.py tests/test_source_evidence_context.py -q` → `178 passed in 6.66s`
  - 50k SQLite latency benchmark (`bench_v6_50k_latency.py`) → Hybrid MaxSim p95 `28.85 ms` (`PASS < 45 ms`), CPU BM25 p95 `25.64 ms`.

## Not Done
- **Iteration B live-reader verification:** Done when `tests/service/test_transcript_recall_endpoint.py` passes outside the Windows loopback sandbox and `gluomem-bench/docs/research/v7_progressive_eval.py` runs with a live `--reader-endpoint` and `--encoder-snapshot`.
- **Iteration C (Native multimodal):** Done when `SourceEvent` supports `AssetRef` (`asset_id`, `content_sha256`, `mime_type`, `modality`, `uri`), citations generalize to typed `EvidenceLocator` (`text`, `image`/`document_page` bbox, `audio`/`video` time interval + speaker track), and `TopKMultiVectorEncoder` enables its vision tower to index visual patches into the same MaxSim space (with patch-focus localization).
- **Scale & sparse retrieval:** Done when MUVERA FDE single-vector proxies scale late interaction past 100k–1M units in SQLite/pgvector and Hindi/Arabic/CJK lexical recall is benchmarked with a language-agnostic sparse lane.

## Next Command
```powershell
GluoMem\.venv\Scripts\pytest.exe GluoMem\tests\service\test_transcript_recall_endpoint.py GluoMem\tests\search\test_progressive_recall.py -v
```

## Links
- PR: https://github.com/Egzakta-AILab/GluoMem/pull/24
- Companion PR: https://github.com/Egzakta-AILab/gluomem-bench/pull/9
- Docs: `docs/v6-dual-loop-late-interaction.md`
