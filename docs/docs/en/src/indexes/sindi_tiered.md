<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp
-->

# SINDI Tiered

Use `Factory::CreateIndex("sindi_tiered", parameters)` to build a separate sparse inner-product index for single-query k-NN with optional ID filtering. Build once with unique document labels, distinct terms per vector and finite non-negative weights. The index does not support incremental updates or range search.

```json
{
  "dtype": "sparse",
  "metric_type": "ip",
  "dim": 1024,
  "index_param": {
    "adaptive": true,
    "memory_budget": 14630000000,
    "use_reorder": true,
    "rerank_type": "fp16",
    "rerank_io": {
      "type": "async_io",
      "file_path": "/data/index/shard-0.fp16"
    }
  }
}
```

- The head of each term’s posting list generates candidates. Window-local middle entries add scores to those candidates. The tail is stored by document and scored only for shortlisted rows. Each retained posting belongs to exactly one tier.
- With `adaptive: true`, the builder uses document weights, list lengths and block size to select cuts, window size and value widths. It never needs a query sample. The optional `memory_budget` is an integer byte limit on the index memory reported by `GetMemoryUsage()`, including labels and rerank offsets. Allow extra memory for construction, input data and search scratch space. A budget too small for the required structures fails the build. With an explicit budget the planner sets the posting cutoff by capacity. Without one, it can stop after covering 98% of the squared document weights in a block. Isolated peaks still count toward the space limit but are excluded from this soft energy target.
- Adaptive mode stores extreme head weights separately when a gap in a posting list would make smaller weights round to zero. This keeps the smaller weights on their own scale. The extra storage counts toward `memory_budget`. Each block in `GetStats()` reports the number of these entries as `outliers`.
- With `adaptive` omitted or false, the manual defaults are `head_size=20506`, `middle_end=262144`, `window_size=8192`, `min_weight=0.038` and `tail_threshold=0.045`. In adaptive mode only `window_size` can override the planner. Set it to 4096 or 8192 for four or three middle value bits respectively. Omit it to choose per block. A forced width is accounted for in the memory budget and must match the saved layout on reload. In either mode, `build_thread_count` defaults to 1.
- Set `index_param.low_memory_build` to `true` to reduce temporary memory in either build mode. The builder reserves bucket capacity before inserting postings. Once sorted, each temporary posting takes six bytes instead of eight. The default is `false`. This option leaves the index layout, snapshot format and search parameters unchanged.
- For large C++ inputs, you can map the term IDs and weights from read-only files. Set `Dataset::Owner(false)` and keep the mappings and row descriptors alive until `Build` returns. The builder may read the input more than once. Peak memory still depends on the input, retained postings, reranking data and allocator. The adaptive `memory_budget` applies to the final index.
- Both modes support optional FP16 or FP32 reranking. Set `use_reorder` to true and specify `rerank_io`. Choose `rerank_type` of `fp16` (default, document weights up to 65504) or `fp32`. The manual pruning threshold limit of 16 does not apply to document weights.
  - For in-memory reranking, set `rerank_io` to `{"type": "memory_io"}` and omit `file_path`.
  - For disk reranking, set `rerank_io.type` to `"async_io"` and assign each index a distinct writable `rerank_io.file_path`. See [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md#deployment-and-os-tuning).
- In-memory DMQ8 reranking is available in both modes. Set `use_reorder` to true and `rerank_type` to `dmq8`. Omit `rerank_io` or set it to `{"type": "memory_io"}`. File paths and disk backends are invalid for DMQ8. The optional `dmq_shared_codebook_threshold` defaults to 1024 and accepts integers from 0 to 4294967295. Terms appearing in at most this many rows share a codebook. DMQ8 compresses the rerank vectors only. The tiered postings keep their own encoding.

For in-memory reranking, use the following `index_param` with `rerank_type` set to `dmq8`, `fp16` or `fp32`.

```json
{
  "adaptive": true,
  "use_reorder": true,
  "rerank_type": "dmq8",
  "rerank_io": {"type": "memory_io"}
}
```

Reranking uses unpruned document vectors. With an explicit `memory_budget`, the builder reserves space for resident codes, offsets and the quantizer before sizing the posting lists. A row with `n` terms takes `4 + 6n` bytes rounded up to a multiple of four for FP16, or `4 + 8n` bytes for FP32. Changing precision or storage at a fixed budget can change the posting layout. `GetStats()` reports `rerank_memory_bytes` and `rerank_disk_bytes` (zero for `memory_io`).

## Disk-backed postings

To reduce resident memory without reranking, use these settings in `index_param`.

```json
{
  "adaptive": true,
  "use_reorder": false,
  "term_io": {"type": "async_io", "file_path": "tiered.postings"}
}
```

By default, `term_io` uses `memory_io`. With `async_io`, each block reads the matching terms’ head and middle codes together in one batch. Tail codes, row offsets, per-window counts, outlier weights, labels and term metadata stay in memory. Allow working memory for the matched lists and I/O buffers per concurrent query. VSAG uses its buffered fallback on builds without libaio.

Use a dedicated writable file for each live index. Build and restore overwrite this file. Keep it separate from snapshots and any `rerank_io` file. A new file is removed when the index closes. A pre-existing file stays on disk.

The builder plans the same layout at a given `memory_budget` and moves the two encoded arrays to disk after building each block. Budget for these temporary arrays during construction. `GetStats().term_disk_bytes` reports their combined payload in bytes. `GetMemoryUsage()` excludes this payload. Snapshots contain both arrays and can switch `term_io` on reload. Streaming restore copies the codes in chunks of up to 4 MiB.

## Search and snapshots

For an index with reranking enabled, the following search settings use `k=100`.

```json
{
  "sindi_tiered": {
    "n_candidate": 500,
    "query_prune_ratio": 0.2,
    "rerank_candidates": 150,
    "filter_callback_limit": 200000
  }
}
```

`n_candidate` (default 1800) controls the shortlist for tail scoring in each block. When reranking is enabled, `rerank_candidates` defaults to `n_candidate`. A positive value reranks at least `k` rows when available. Use 0 to skip reranking for a request. The index retains its rerank data. The example scores tails for up to 500 candidates per block, merges the blocks, then reads up to 150 full vectors and returns up to 100 hits. `filter_callback_limit` bounds filter calls across all blocks. Zero means unlimited. Scores are returned as distances `1 - inner_product`.

To set a maximum distance, pass the optional `threshold` alongside `sindi_tiered` at the root of the search JSON. Only finite final distances at or below this limit qualify, so the search can return fewer than `k` hits. With reranking enabled, the limit applies to the reranked distances.

Adaptive indexes and indexes with reranking enabled support serialization. For large indexes use a stream to avoid holding the entire image in memory. Restore with matching dimension, adaptive mode and rerank precision. The snapshot includes the rerank data. FP16 and FP32 snapshots can switch between `memory_io` and `async_io` on reload. The saved layout is preserved, so a memory budget must also cover any newly resident codes. DMQ8 restores the codes and trained dictionary in memory.

Snapshots with separate outlier weights require a reader that supports the extended format. Upgrade all readers before publishing a rebuilt index. Snapshots without these weights keep the original format. You can load existing snapshots, but recovering precision lost during quantization requires rebuilding from the original vectors.

`query_prune_ratio` is in [0, 1) and defaults to zero. A positive ratio keeps the highest-weight `floor((1 - query_prune_ratio) * query_length)` entries, with a minimum of one for a nonempty query. Pruning affects candidate search and tier scoring only. Reranking always uses the original query. An optional `timeout_ms` bounds the search. A timeout fails the request.

In manual mode `min_weight` applies to all postings and `tail_threshold` to postings outside the head. Set `0 <= min_weight <= tail_threshold < 16` and `0 < head_size < middle_end`. Blocks hold at most 2^25 documents each. Reranking takes place after merging the block results.
