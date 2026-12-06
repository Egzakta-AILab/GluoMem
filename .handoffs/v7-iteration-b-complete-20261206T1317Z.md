# Handoff: GluoMem v7 Iteration B Complete → Iteration C (Native Multimodal)

- **Goal:** Finish Iteration B live-reader & HTTP verification on `main`, then build Iteration C native multimodal memory (`AssetRef`, typed `EvidenceLocator`, `TopKMultiVectorEncoder` vision tower + patch-focus localization) and Iteration D scaling (MUVERA FDE + non-Latin sparse lane). (Linear: N/A)

## Done
- **Iteration A & B verified end-to-end:**
  - `GluoMem\.venv\Scripts\pytest.exe GluoMem\tests\service\test_transcript_recall_endpoint.py GluoMem\tests\search\test_progressive_recall.py -v` (outside Windows loopback sandbox) → `5 passed in 1.03s`.
  - Live CUDA `TopKMultiVectorEncoder` (`topk-embed-v1-small`, `dim=256`, `index_token_vectors=True`) + calibrated hosted flash reader (`deepseek/deepseek-v4.1-flash-1017`, 4/4 preflight pass) ran end-to-end through `EmbeddedMemoryClient` + `MemoryToolPack` across 88 cases (`core`, `belebele`, `hotpotqa`, `locomo`) in `gluomem-bench/docs/research/v7_progressive_eval.py`:
    - `progressive`: **70/88 (79.5%) accuracy**, 0.5417 mean F1, 1.59 mean tool calls, 1,601 B mean wire payload (-31.8% vs `wide`), 914.8 mean total tokens, 0 leaks, 0 duplicate witnesses, 100% verified citations.
    - `wide`: 66/88 (75.0%) accuracy, 2,346 B wire payload, 660.7 total tokens.
    - `fixed_two`: 66/88 (75.0%) accuracy, 833 B wire payload, 365.3 total tokens.
    - `fixed_one`: 48/88 (54.5%) accuracy, 446 B wire payload, 290.8 total tokens.

## Not Done
- **Iteration C (Native multimodal):** Done when:
  1. `SourceEvent` supports `AssetRef` (`asset_id`, `content_sha256`, `mime_type`, `modality`, `uri`) under scope, revision, ACL, and retraction/erasure lifecycle.
  2. Citations generalize to typed `EvidenceLocator` (`text` span, `image`/`document_page` page + bbox, `audio`/`video` time interval + speaker track).
  3. `TopKMultiVectorEncoder` enables its vision tower to index visual patches into the same Int8 MaxSim space with patch-focus localization.
- **Iteration D (Scale & sparse retrieval):** Done when MUVERA FDE single-vector proxies scale late interaction past 100k–1M units in SQLite/pgvector and Hindi/Arabic/CJK lexical recall is benchmarked with a language-agnostic sparse lane.

## Next Command
```powershell
GluoMem\.venv\Scripts\pytest.exe GluoMem\tests\service\test_transcript_recall_endpoint.py GluoMem\tests\search\test_progressive_recall.py -v
```

## Links
- Previous handoff: `.handoffs/v7-iterations-a-b-20261205T2257Z.md`
- Live Iteration B results: `../gluomem-bench/docs/research/V7_PROGRESSIVE_RECALL_RESULTS.md`
- Proposal: `../gluomem-bench/docs/research/GLUOMEM_V7_PROPOSAL.md`
