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
- With `adaptive: true`, the builder uses document weights, list lengths and block size to select cuts, window size and value widths. It never needs a query sample. The optional `memory_budget` is an integer byte limit on the index memory reported by `GetMemoryUsage()`, including labels and rerank offsets. Allow extra memory for construction, input data and search scratch space. A budget too small for the required structures fails the build. With an explicit budget the planner sets the posting cutoff by capacity. Without one it uses a soft target and can stop after covering 98% of the squared document weights in a block.
- With `adaptive` omitted or false, the manual defaults are `head_size=20506`, `middle_end=262144`, `window_size=8192`, `min_weight=0.038` and `tail_threshold=0.045`. In adaptive mode only `window_size` can override the planner. Set it to 4096 or 8192 for four or three middle value bits respectively. Omit it to choose per block. A forced width is accounted for in the memory budget and must match the saved layout on reload. In either mode, `build_thread_count` defaults to 1.
- Disk reranking is optional in both modes. Set `use_reorder` to true and provide a new, writable file under an existing directory. Use a distinct path per live index. VSAG removes the scratch file on close. `rerank_type` accepts `fp16` (default, document weights up to 65504) or `fp32`. The upper bound of 16 on manual pruning thresholds does not apply to document weights. `GetStats()` reports each block's layout, memory bytes and separate disk bytes.
- In-memory DMQ8 reranking is available in both modes. Set `use_reorder` to true and `rerank_type` to `dmq8`. Omit `rerank_io` or set it to `{"type": "memory_io"}`. File paths and disk backends are invalid for DMQ8. The optional `dmq_shared_codebook_threshold` defaults to 1024 and accepts integers from 0 to 4294967295. Terms appearing in at most this many rows share a codebook. DMQ8 compresses the rerank vectors only. The tiered postings keep their own encoding.

For a resident index, use the following `index_param` instead of the disk settings above.

```json
{
  "adaptive": true,
  "use_reorder": true,
  "rerank_type": "dmq8",
  "rerank_io": {"type": "memory_io"}
}
```

The builder trains DMQ8 on the unpruned document vectors. With an explicit `memory_budget`, it reserves the resident codes, offsets and quantizer before sizing the posting lists. A fixed total budget can therefore change the layout when switching the rerank format. `GetStats()` reports `rerank_memory_bytes` and `rerank_disk_bytes` (zero with DMQ8).

For example, request the following search parameters with `k=100`.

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

Adaptive indexes and indexes with reranking enabled support serialization. For large indexes use a stream to avoid holding the entire image in memory. Restore with matching dimension, adaptive mode and rerank precision. The snapshot contains the rerank data. Restore builds a fresh scratch file for disk reranking or loads the DMQ8 codes and trained dictionary in memory.

`query_prune_ratio` is in [0, 1) and defaults to zero. A positive ratio keeps the highest-weight `floor((1 - query_prune_ratio) * query_length)` entries, with a minimum of one for a nonempty query. Pruning affects the in-memory candidate search and tier scoring only. Reranking always uses the original query. An optional `timeout_ms` bounds the search. A timeout fails the request.

In manual mode `min_weight` applies to all postings and `tail_threshold` to postings outside the head. Set `0 <= min_weight <= tail_threshold < 16` and `0 < head_size < middle_end`. Blocks hold at most 2^25 documents each. Reranking takes place after merging the block results.
