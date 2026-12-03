# Local semantic transcript recall

For ordinary native recall, the keyword lane first looks for matches containing all search terms. If that search returns no hits, it can fall back to matching any term. Set `search.fts_or_fill_partial_results=true` to include partial keyword matches when strict results leave room in the candidate list. This setting applies to native search. The two transcript methods below rank their admitted source passages independently.

The embedded SQLite client can rank verified transcript excerpts with a local embedding model and lexical matching. Install the package's `embeddings` extra and supply a local model snapshot supported by your Transformers version. Keep one search object per model for repeated queries. The example below uses the role prompts tested with `google/embeddinggemma-2` at revision `914f7f89142e33e77833254d9c9b90c3cef7303b`.

```python
from gluomem.search.semantic_transcript import LocalTranscriptEncoder, SemanticTranscriptSearch

encoder = LocalTranscriptEncoder(
    local_snapshot_path,
    query_prefix="task: search result | query: ",
    document_prefix="title: none | text: ",
    device="cuda",
    dtype="bfloat16",
    batch_size=48,
)
semantic = SemanticTranscriptSearch(encoder)
packet = client.recall_semantic_transcript(
    query,
    semantic=semantic,
    source_event_row_ids=admitted_receipt_ids,
    scope=scope,
    join_pages=True,
    max_bytes=2048,
)
```

Use the snapshot's query and document prompts. The model must expose token hidden states compatible with attention-masked mean pooling and normalized cosine. The loader requires local files and disables remote model code. The CPU and float32 defaults can run a compatible local model without CUDA. Setting `join_pages=True` is appropriate for consecutive chunks of one transcript. It requires one whole verified witness per event. A missing or ambiguous page breaks the join.

Each request checks active source and provenance in a SQLite snapshot before looking at the document embedding cache. An event corrected, superseded, expired or withdrawn before that snapshot cannot appear in the returned packet. Changes to verified text replace the corresponding cached vectors on the next read. Freshly verified source text always supplies the returned excerpts. The process-local cache stores vectors and text digests, no raw duplicate corpus, and evicts the least recently accessed projection when full. Use `semantic.clear_cache()` to release the cache explicitly. `semantic.cache_info()` reports cumulative hits and document builds.

The source projection is bounded to 512 distinct receipts, 256 KiB of verified source text and 4,096 transcript units. The returned packet is capped at the requested 0–4,096 UTF-8 bytes. The ranker mixes nonnegative embedding cosine with maximum-normalized lexical BM25 and adds weight from adjacent passages in the same continuous segment and dated section. It emits whole bounded transcript units in source order. It does not use a model or network service for grading. Existing native recall, word transcript, and indexed word-BM25 paths keep their defaults.

## Adjacent lexical recall

Use `rank_adjacent=True` on the embedded SQLite transcript API for CPU-only word BM25 with neighboring context. It requires no encoder or vector cache.

```python
packet = client.recall_transcript(
    query,
    source_event_row_ids=admitted_receipt_ids,
    scope=scope,
    join_pages=True,
    rank_adjacent=True,
    max_bytes=4096,
)
```

Each unit receives 40% of the normalized lexical score of each immediate neighbor in the same continuous verified segment and dated section. Context stops at date changes, independent witnesses, and gaps caused by missing, unverified, or withdrawn pages. Selected whole units appear in source order within the UTF-8 cap. The projection limits and active source checks are shared with semantic recall. Plain `recall_transcript()` keeps its existing ranking and output.
