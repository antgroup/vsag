<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# SINDI_V2

SINDI_V2 is the recommended VSAG index for sparse vectors such as BM25 term weights, SPLADE embeddings and the sparse output of BGE-M3. It groups postings by term so queries can read only the lists they need from memory or disk.

| Capability | Value |
| --- | --- |
| Factory name | `"sindi_v2"` (Tier 1, recommended) |
| Input | `"dtype": "sparse"`, `"metric_type": "ip"`. Supply `(term_id, weight)` pairs for each document and query. |
| Distance | `1 - inner_product`, smallest first. An inner product above 1 gives a negative distance. |
| Quick links | [Quick start](#quick-start) · [Build parameters](#build-parameters) · [Search parameters](#search-parameters) · [Index operations](#index-operations-and-constraints) |

## Main features

| Feature | What you can do |
| --- | --- |
| [Index creation and maintenance](#index-operations-and-constraints) | Build an index in bulk, append documents, change document IDs and switch to read-only mode. |
| [Term ID remapping](#vocabulary-and-pruning) | Map widely spaced term IDs to consecutive internal IDs. |
| [Windowed inverted index](#how-it-works) | Read posting lists by term on demand and compute inner products one window at a time. |
| [Pruning](#vocabulary-and-pruning) | Prune document terms, query terms and posting lists. |
| [Posting weight quantization](#quantization-and-reranking) | Store posting weights as FP32, FP16 or SQ8. |
| [Candidate reranking](#quantization-and-reranking) | Rescore candidates using FP32, FP16 or DMQ8 vectors. |
| [Top-k and range search](#search-parameters) | Find the nearest documents with an optional distance cutoff or search within a given radius. |
| [Filtering](#range-search-and-filters-c) | Filter by document ID. KNN also supports filters by host and publication date. |
| [Parallel search](#parallel-knn-c) | Run KNN across multiple windows in parallel on immutable in-memory indexes. |
| [Query limits](#search-parameters) | Set a timeout and limit filter callbacks per query. |
| [Hybrid memory and disk storage](#hybrid-memory-and-disk-storage) | Keep postings in memory and rerank vectors on disk, or read postings from disk and rerank in memory. |
| [Posting cache](#storage-and-persistence) | Reuse posting lists through an LRU cache to reduce repeated reads. |
| [Lookup by ID](#index-operations-and-constraints) | Retrieve vectors and compute distances for individual IDs or batches of IDs. |
| [Index persistence](#storage-and-persistence) | Save and load indexes using standard or streaming serialization. |
| [Statistics and diagnostics](#index-operations-and-constraints) | Estimate memory use, inspect search statistics, profile performance and investigate missed results. |

## Quick start

Both examples query terms 1 and 3 with weight 1 each. The expected `(ID, distance)` pairs are **`(101, -2)` and `(103, 0)`**. Document 101 has weights 1 and 2, so its distance is `1 - (1 × 1 + 2 × 1) = -2`. Document 102 has distance `0.5` and falls outside the top two.

### Python (pyvsag)

Pass compressed sparse rows (CSR). For row `i`, slice both `indices` and `values` from `index_pointers[i]` up to, but excluding, `index_pointers[i + 1]`.

```python
import json
import numpy as np
import pyvsag

config = {
    "dtype": "sparse", "metric_type": "ip",
    "index_param": {"term_id_limit": 3, "term_io": {"type": "memory_io"}},
}
index = pyvsag.Index("sindi_v2", json.dumps(config))
failed = index.build(
    index_pointers=np.array([0, 2, 3, 4], dtype=np.uint32),
    indices=np.array([1, 3, 1, 3], dtype=np.uint32),
    values=np.array([1, 2, 0.5, 1], dtype=np.float32),
    ids=np.array([101, 102, 103], dtype=np.int64),
)
assert len(failed) == 0

ids, distances = index.knn_search(
    index_pointers=np.array([0, 2], dtype=np.uint32),
    indices=np.array([1, 3], dtype=np.uint32),
    values=np.array([1, 1], dtype=np.float32),
    k=2,
    parameters='{"sindi_v2": {}}',
)
print(ids[0], distances[0])
```

The result arrays have shape `(num_queries, k)`. Missing hits have ID `-1` and distance `+inf`.

### C++

Use one nonempty query per call. With `Owner(false)`, keep the input arrays alive until the call returns. Read the actual result count from `GetDim()`.

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <iostream>
#include <string>

int main() {
    const std::string config = R"({
        "dtype": "sparse", "metric_type": "ip",
        "index_param": {"term_id_limit": 3, "term_io": {"type": "memory_io"}}
    })";
    auto index = vsag::Factory::CreateIndex("sindi_v2", config).value();

    int64_t ids[] = {101, 102, 103};
    uint32_t terms[] = {1, 3, 1, 3};
    float weights[] = {1.0F, 2.0F, 0.5F, 1.0F};
    vsag::SparseVector docs[] = {
        {2, terms, weights}, {1, terms + 2, weights + 2}, {1, terms + 3, weights + 3}
    };
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Ids(ids)->SparseVectors(docs)->Owner(false);
    auto built = index->Build(base);
    if (!built || !built.value().empty()) {
        return 1;
    }

    uint32_t q_terms[] = {1, 3};
    float q_weights[] = {1.0F, 1.0F};
    vsag::SparseVector q{2, q_terms, q_weights};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&q)->Owner(false);
    auto hits = index->KnnSearch(query, 2, R"({"sindi_v2": {}})").value();
    for (int64_t i = 0; i < hits->GetDim(); ++i) {
        std::cout << hits->GetIds()[i] << " " << hits->GetDistances()[i] << "\n";
    }
}
```

The examples use a tiny vocabulary with a maximum term ID of 3. Adjust `term_id_limit` for your data. Give each document a unique ID. Combine duplicate terms within each vector and sort by term ID. Check the failed IDs returned by `Build` and `Add` for skipped documents such as empty rows or duplicate document IDs. See [Sparse vector search](../scenarios/sparse_search.md) for batch queries and save/load examples.

## Build parameters

Place the following options in `index_param`. Top-level `dim` is optional (default `4096`). Use `term_id_limit` to size the vocabulary. Set `extra_info_size` at the top level to store a fixed number of bytes of [binary metadata](../advanced/extra_info.md) per vector.

### Vocabulary and pruning

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `term_id_limit` | uint32 | `1000000` | Maximum term ID, inclusive, in `[1, 50000000]`. With remapping, limits the number of distinct terms. |
| `remap_term_ids` | bool | `false` | Map widely spaced external uint32 IDs to consecutive internal IDs. Keep using external IDs for queries. |
| `window_size` | uint32 | `50000` | Documents per window, in `[10000, 60000]`. |
| `immutable` | bool | `false` | Build compact read-only postings. Disables incremental `Add`. |
| `avg_doc_term_length` | uint32 | `100` | Positive mean number of terms per document for `EstimateMemory` only. |
| `doc_prune_ratio` | float | `0.0` | During `Build` and `Add`, keep the highest weights until their sum reaches `1 - ratio` of the document total. Range `[0, 1)`. |
| `term_prune_ratio` | float | `0.0` | During `Build`, drop this fraction of low-weight postings per term in each window. Range `[0, 1)`. |
| `term_retain_threshold` | uint64 | `0` | Per-term posting budget for `Build`, divided across windows. Zero disables the budget. |

**Build-time pruning is permanent.** Later calls to `Add` apply only document pruning. The rerank store keeps all terms. Reranking can only rescore documents that reached the candidate set.

### Quantization and reranking

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `use_quantization` | bool or string | `false` | Posting weights use FP32 for `false`, FP16 for `"fp16"` and SQ8 for `true`. |
| `use_reorder` | bool | `false` | Store a separate vector per document and rescore candidates with the full query. |
| `rerank_type` | string | `"fp32"` | Rerank encoding. Both `"fp16"` and `"dmq8"` require `use_reorder: true`. |
| `rerank_layout` | uint32 | `0` | Positive values sort the forward rerank store during construction and require `use_reorder: true`. For `"dmq8"`, set `use_reorder: true` and keep `rerank_layout: 0`. |
| `dmq_shared_codebook_threshold` | uint32 | `1024` | Frequency threshold for low-frequency terms to share a DMQ8 codebook. |

For SQ8 postings and FP32 reranking, add `"use_quantization": true, "use_reorder": true` to the example's `index_param`. DMQ8 requires in-memory `block_memory_io` and disables incremental writes.

### Storage and persistence

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `term_io` | object | `{"type":"reader_io"}` | Posting backend for `Deserialize`. Choose `memory_io`, `reader_io`, `buffer_io`, `mmap_io` or `async_io`. |
| `rerank_io` | object | `{"type":"block_memory_io"}` | Rerank backend. Accepts the same file and reader types. `memory_io` maps to `block_memory_io`. Use a writable backend for builds with reranking. |
| `posting_cache_capacity_bytes` | uint64 | `0` | Runtime LRU budget in bytes for decoded postings. Zero disables caching. Memory and mmap bypass the cache. |

- **Single file.** Use `SerializeStreaming` and `Index::Load` to restore postings in memory. See [Persistence](../scenarios/persistence.md).
- **On-demand reads.** `Build` creates postings in memory. Use `Serialize`, create a new index with matching build settings and the desired I/O backends, then call `Deserialize`. Use `reader_io` with a `ReaderSet` for an external reader.
- **File paths.** Give `buffer_io`, `mmap_io` and `async_io` distinct `file_path` values. If a file-backed rerank store omits its path, VSAG uses `<term_io.file_path>.rerank` when a posting path exists.
- **Cache lifetime.** Reloading or rebinding I/O clears the cache. Active queries may retain evicted buffers, so process memory can exceed the cache budget.

### Hybrid memory and disk storage

With `use_reorder: true`, choose which data to keep in memory based on the size of each store. The examples below use `buffer_io` with a separate `file_path` for the disk-backed data.

| Goal | `term_io.type` | `rerank_io.type` |
| --- | --- | --- |
| Keep posting scans in memory and read only candidate vectors from disk | `memory_io` | `buffer_io` |
| Read posting lists on demand and rerank candidates in memory | `buffer_io` | `block_memory_io` |

Use FP32 or FP16 for disk-backed reranking. See [Sparse vector search](../scenarios/sparse_search.md) for a complete configuration.

## Search parameters

Pass `{"sindi_v2": {}}` for defaults. For KNN, place the optional maximum distance `threshold` **beside** `sindi_v2`. For example, the following search with `k = 2` keeps only document 101 from the quick start. The cutoff applies to the final distance, including reranking.

```json
{"sindi_v2": {"n_candidate": 20}, "threshold": -1.0}
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `must_terms` | array | omitted | Hard AND of required terms or OR groups. |
| `rank` | object | omitted | Optional bonus on the candidates retrieved with `must_terms`. |
| `boolean_query` | object | omitted | Expanded Hard AND with explicit slots for rescoring. |
| `andor_query` | object | omitted | Fused retrieval, forward entity ranking and missing-slot penalties. |
| `n_candidate` | uint32 | `0` | Ordinary KNN candidate capacity. Zero uses `500 * k`. Positive values below `k` use `k`. Values above `500 * k` fail. |
| `query_prune_ratio` | float | `0.0` | Drop low-weight query terms by count, keeping at least one available term. Range `[0, 1)`. |
| `term_prune_ratio` | float | `0.0` | Skip a fraction of the lowest-weight postings per term per window for this query. Range `[0, 1)`. |
| `term_retain_threshold` | uint64 | `0` | Per-term scan budget divided across windows. Zero disables the budget. |
| `filter_callback_limit` | uint64 | `0` | Limit calls to `Filter::CheckValid` per search. Zero means unlimited. Hitting the limit can yield partial results. |
| `timeout_ms` | int64 | unset | Time budget in milliseconds. Serial scans may return partial results. Partitioned KNN returns `INTERNAL_ERROR` on timeout. |
| `window_parallelism` | uint32 | `1` | Requested KNN execution slots including the caller, in `[1, 16]`. |
| `parallel_n_candidate_ratio` | double | `2.0` | Finite multiplier ≥ 1 for the combined capacity of partition candidate pools. The merged pool still uses the KNN candidate limit. |

**Tune one setting at a time.** Measure recall and latency without pruning. For long queries, try `query_prune_ratio` first. For frequent terms, try a scan budget. If reranking costs too much, lower `n_candidate` and recheck recall.

The same two term limits apply at build and query time. Each window keeps the smaller of the ratio-based count and the enabled budget, rounded down, with a minimum of one per nonempty list. For example, a budget of 100 across four windows allows up to 25 entries per window. Search settings leave stored postings unchanged.

### Range search and filters (C++)

Use `KnnSearch` with `k > 0` for a ranked list. Use `RangeSearch(query, radius, parameters, limited_size)` for distances up to a nonnegative radius. The default `limited_size = -1` removes the result cap. Both support [ID filters](../advanced/filtered_search.md).

**Host and publication time apply only to KNN.** Supply one value per document before `Build` and keep the same fields on every `Add`. Both persistence formats preserve these fields. Insert these lines before `Build` in the C++ example.

```cpp
std::string hosts[] = {"docs.example.com", "blog.example.com", ""};
int64_t times[] = {1777593600, 1777680000, 0};
base->StringMetadata("host", hosts)->Int64Metadata("publish_time_stamp", times);
```

Before `KnnSearch`, add the following conditions to return only document 101.

```cpp
std::string host = "docs.example.com";
int64_t day = 1777593600;
query->StringMetadata("host", &host)->Int64Metadata("publish_time_stamp", &day);
```

- `host` matches exact bytes. Omit it to search all hosts. An empty string selects missing hosts. An unknown host yields no hits on a host-aware index. An index built without hosts ignores this condition.
- Use Unix seconds with `timestamp / 86400 <= INT32_MAX`. A document timestamp of `0` means missing and fails any time filter. Query timestamps must be positive. A single `publish_time_stamp` matches the entire UTC day.
- For an inclusive range of UTC days, replace the single timestamp with both `publish_time_stamp_begin` and `publish_time_stamp_end` (`begin <= end`). Time filtering requires indexed timestamps and disables query-time posting truncation in matching windows.

### Parallel KNN (C++)

Set `immutable: true` and `term_io.type: "memory_io"` in the build configuration. Replace the factory call in the quick start with the following lines. Keep the shared `SearchResource` alive while the engine uses it.

```cpp
vsag::Resource common(vsag::Engine::CreateDefaultAllocator(), nullptr);
vsag::SearchResource resources(common);
vsag::Engine engine(&resources);
auto index = engine.CreateIndex("sindi_v2", config).value();
```

Request up to four slots with `{"sindi_v2":{"window_parallelism":4}}`. Actual concurrency depends on the window count and available resources. Partition-local candidate limits can change results near the cutoff.

Mutable postings, disk postings, range searches, recall attribution and indexes without search resources use serial execution. For partitioned KNN, a custom filter must implement `vsag::ConcurrentFilterProvider`. Use `window_parallelism: 1` with a regular filter.

### Choose a search path

**Ordinary search** uses the native sparse inner product and the index's existing optional reranking. Omit all structured options. This path performs no slot evaluation or additional forward reads.

**Hard AND with optional RANK** intersects the required postings before selecting candidates by the supplied inner product. For `A RANK B`, include only A in the retrieval vector. Documents matching A alone remain eligible. Documents matching only B cannot enter the pool. Use external term IDs. Write `[[1, 2], 3]` for `(1 OR 2) AND 3`.

```json
{
  "sindi_v2": {
    "must_terms": [1, 3],
    "n_candidate": 200,
    "rank": {"entities": [[[6, 1]], [[7, 1]]], "weight": 2}
  }
}
```

Without `rank`, return the best k matches directly. No forward store is needed. With `rank`, read the forward vector of each selected candidate once and add `weight * max(entity dot product)` to its first-pass score. The default weight is 1. A missing preference contributes zero. In the example, document weights 2 and 3 for terms 6 and 7 earn a bonus of 6. RANK cannot rescue a document outside the top N.

For the same Hard AND path, `boolean_query` is an expanded alternative to `must_terms` and top-level `rank`. Use it to recompute the main score from explicit `slots`. At least one slot needs `match_terms`. Each such group requires one matching posting before selection. In the forward pass, sum the maximum complete entity dot product per slot, add signed `aux` once and optionally apply the nested `rank` bonus. Slots marked `soft` also apply the logarithmic adjustment below with default `mu=1`. See the [hotel example](https://github.com/antgroup/vsag/blob/main/examples/python/116_index_sindi_v2_boolean.py) for the complete request.

**Soft AND, OR and NOT** uses `andor_query` alone. For the following example, supply the fused vector `{1:1, 2:1, 3:1, 4:0.25, 5:-1}`. The caller takes the maximum per term over positive entities and adds signed AUX once. Prepare SHOULD weights and differential NOT terms upstream.

```json
{
  "sindi_v2": {
    "andor_query": {
      "slots": [
        {"entities": [[[1, 1]], [[2, 1]]]},
        {"entities": [[[3, 1]]]}
      ],
      "aux": [[4, 0.25], [5, -1]]
    }
  }
}
```

1. Use one native signed inner product for the entire filtered corpus. A missing slot leaves the document eligible. Zero overlap outranks a negative score.
2. Read each candidate's forward vector once. In each slot take the maximum complete entity inner product `s`. Sum `s + mu * weight * ln(epsilon + clamp(s / c, 0, 1))` over slots and add the signed AUX dot product once. Defaults are `mu=15`, `epsilon=0.01`, `c=3` and per-slot `weight=1`. Only the logarithm uses the cap.
3. For multiple branches, replace top-level `slots` and `aux` with `branches`, an array of objects containing `slots` and optional `aux`. Return the maximum complete branch score on the shared candidate pool.

Both structured paths require unpruned builds and serial unpruned KNN without reasoning, timeouts or callback budgets. Entity weights must be nonnegative. Negative document contributions retain their sign in the linear score and receive zero credit inside the logarithm. Each entity is an array of unique `[term_id, weight]` pairs. Build with `use_reorder=true` for any forward pass. The candidate depth defaults to `max(k, 200)`, increasing to `max(k, 1000)` for soft ANDOR with at least three alternatives in any slot. The default is capped at `500 * k`. To override it, set `k <= n_candidate <= 500 * k`. The `complete` flag describes distance counter coverage. Structured scoring bypasses these counters, so a finished scan can report `false`. Read the score as `1 - distance`. Enable `trace` inside `andor_query` or `boolean_query` to inspect `boolean_stage1`.

## How it works

![Posting lists grouped by term and document window](../figures/indexes/sindi-overview.svg)

SINDI_V2 splits documents into fixed-size windows and stores each term's nonempty posting lists together. A query reads the retained terms and accumulates inner products within each window. Pruning reduces scanning work but can miss relevant documents. Optional reranking reads separate document vectors to refine candidate scores at the cost of extra storage and reads.

## Index operations and constraints

| Task | C++ API and behavior |
| --- | --- |
| Maintain the index | Use `Build` once. Incremental `Add` requires mutable in-memory postings and, for reranking, a writable FP32 or FP16 store. `UpdateId` changes a label. Use an ID filter to hide documents. `Remove` and `UpdateVector` are unsupported. |
| Freeze writes | `SetImmutable()` blocks subsequent writes. It leaves the posting layout unchanged. Choose `immutable: true` when building for parallel KNN. |
| Score known IDs | `CalcDistanceById` scores one ID. `CalcDistancesById` takes one row of IDs per query. With `calculate_precise_distance: true`, both use the rerank store when available. |
| Read stored data | `GetRawVectorByIds` reads rerank vectors when available or reconstructs them from postings. Pruning and quantization can affect the values. |
| Plan and inspect | Use `EstimateMemory`, `GetMemoryUsageDetail` and `GetStats`. For missed hits, use `SearchWithRequest` and inspect [search diagnostics](../tuning/diagnostics.md). |

### Migrating from SINDI

- **Rebuild from the original vectors.** Snapshots from [SINDI](sindi.md) are incompatible with SINDI_V2. Change the factory name and search key from `"sindi"` to `"sindi_v2"`. Omit the legacy load options `deserialize_without_footer` and `deserialize_without_buffer`.
- **Set the KNN candidate budget explicitly.** Omitting `n_candidate` or setting it to zero selects `k` in SINDI and `500 * k` in SINDI_V2. For example, set `n_candidate: 10` when `k = 10` to keep the old default capacity.
- **Review document updates.** SINDI supports `Remove` with `MARK_REMOVE`. In SINDI_V2, exclude deleted IDs with a filter or rebuild. SINDI's `UpdateVector` only checks containment. SINDI_V2 rejects this call.

## Experimental and advanced parameters (Tier 3)

These optional search keys belong in `sindi_v2`. Read the statistics through `GetStatistics()` on the result or Python's `knn_search_with_statistics`.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `parallel_rerank_reads` | bool | `false` | [Experimental] Schedule batches of `async_io` rerank reads across shared search resources during partitioned KNN. |
| `profile_search` | bool | `false` | [Experimental] Report the execution strategy, fallback reason, stage times and rerank reads. |
| `diagnose_search` | bool | `false` | [Experimental] Compute candidate and result digests for comparison across runs. |
| `profile_cpu` | bool | `false` | [Experimental] Collect caller and worker CPU time where supported. |

For profiling, `sindi_v2_rerank_read_us` measures elapsed time and `sindi_v2_rerank_read_sum_us` sums task times. Concurrent work can overlap. Check `sindi_v2_execution_complete` for scan completion. The `complete` flag describes distance-counter coverage.

Omit `parallelism`, `factor`, `enable_reorder` and the [Legacy] key `use_term_lists_heap_insert`. SINDI_V2 ignores them. Use `window_parallelism` for parallelism and the build option `use_reorder` for reranking.
