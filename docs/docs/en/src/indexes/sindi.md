<!-- vsag-doc
tier: 3
category: index
status: legacy
languages: cpp, python
-->

# SINDI (Legacy)

SINDI (**S**parse **IN**verted **D**ense **I**ndex) is VSAG's legacy in-memory window-first inverted index for sparse term-weight vectors (`dtype: "sparse"`, `metric_type: "ip"`). Use **[SINDI_V2](sindi_v2.md)** (`"sindi_v2"`) for all new sparse workloads; `"sindi"` is retained for compatibility with existing persisted snapshots.

> [!IMPORTANT]
> **`[Legacy]`** Use SINDI to load existing `"sindi"` snapshots. For new indexes, see [SINDI_V2 features](sindi_v2.md#main-features).

| Capability | Value |
| --- | --- |
| Factory name | `"sindi"` |
| Tier / Status | Tier 3 — `[Legacy]` (use `"sindi_v2"` for new workloads) |
| Supported `dtype` | `sparse` |
| Supported `metric_type` | `ip` (`distance = 1 - inner_product`) |
| Posting value formats | `false` (FP32), `"fp16"` (FP16), `true` (SQ8) |
| Operations | `Build`, `Add` (mutable non-DMQ8 mode), `Remove` (`MARK_REMOVE`, optional `FORCE_REMOVE`), `UpdateId`, `KnnSearch`, `RangeSearch`, `CalcDistanceById`, `SetImmutable` |
| Persistence | `SerializeStreaming` / `Index::Load` and `Serialize` / `Deserialize` (incompatible with `"sindi_v2"` files) |

## When to choose

- **Choose [SINDI_V2](sindi_v2.md) (`"sindi_v2"`)** for all new BM25, SPLADE, and BGE-M3 sparse indexes, disk-backed postings or rerank stores, and per-vector `extra_info` payloads; see [Sparse Vector Search](../scenarios/sparse_search.md).
- **Keep SINDI (`"sindi"`)** only when serving or updating pre-existing window-first `"sindi"` snapshots that have not yet been rebuilt on `"sindi_v2"`.
- **Choose [HGraph](hgraph.md) or [IVF](ivf.md)** for dense embeddings, or **[SIMQ](simq.md)** for multi-vector MaxSim token sets.

## Quick start

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();

    std::vector<int64_t> ids = {101, 102};
    std::vector<uint32_t> doc0_ids = {0, 3, 12};
    std::vector<float> doc0_vals = {1.0F, 2.0F, 0.4F};
    std::vector<uint32_t> doc1_ids = {1, 3, 25};
    std::vector<float> doc1_vals = {1.5F, 0.8F, 3.0F};
    std::vector<vsag::SparseVector> docs = {
        {static_cast<uint32_t>(doc0_ids.size()), doc0_ids.data(), doc0_vals.data()},
        {static_cast<uint32_t>(doc1_ids.size()), doc1_ids.data(), doc1_vals.data()},
    };

    const std::string build_params = R"({
        "dtype": "sparse",
        "metric_type": "ip",
        "dim": 128,
        "index_param": {
            "term_id_limit": 30000,
            "window_size": 50000,
            "use_quantization": "fp16",
            "use_reorder": true,
            "rerank_type": "fp32"
        }
    })";
    auto index = vsag::Factory::CreateIndex("sindi", build_params).value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(static_cast<int64_t>(docs.size()))
                    ->Ids(ids.data())
                    ->SparseVectors(docs.data())
                    ->Owner(false);
    index->Build(base);

    std::vector<uint32_t> q_ids = {0, 3};
    std::vector<float> q_vals = {1.0F, 1.5F};
    vsag::SparseVector q_vec{static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals.data()};
    auto query = vsag::Dataset::Make()->NumElements(1)->SparseVectors(&q_vec)->Owner(false);
    auto result = index->KnnSearch(
        query, /*k=*/2, R"({"sindi": {"n_candidate": 50}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag

index_pointers = np.array([0, 3, 6], dtype=np.uint32)
indices = np.array([0, 3, 12, 1, 3, 25], dtype=np.uint32)
values = np.array([1.0, 2.0, 0.4, 1.5, 0.8, 3.0], dtype=np.float32)
ids = np.array([101, 102], dtype=np.int64)

build_params = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "use_quantization": "fp16",
        "use_reorder": True,
    },
})

index = pyvsag.Index("sindi", build_params)
index.build(index_pointers=index_pointers, indices=indices, values=values, ids=ids)

q_ptrs = np.array([0, 2], dtype=np.uint32)
q_idx = np.array([0, 3], dtype=np.uint32)
q_vals = np.array([1.0, 1.5], dtype=np.float32)
hit_ids, hit_dists = index.knn_search(
    index_pointers=q_ptrs,
    indices=q_idx,
    values=q_vals,
    k=2,
    parameters='{"sindi": {"n_candidate": 50}}',
)
print(hit_ids, hit_dists)
```

### Runnable examples

- C++ sparse build and search: `examples/cpp/109_index_sindi.cpp`.
- Python CSR build, search, and DMQ8 reranking: `examples/python/109_index_sindi.py` and `examples/python/110_index_sindi_sq8_dmq_reorder.py`.

## Build parameters

Build keys sit under `index_param`. Top-level `dtype` must be `"sparse"` and `metric_type` must be `"ip"`. Top-level `dim` is optional (default `4096`) and does not bound term IDs; set `term_id_limit` to at least the largest term ID unless remapping is enabled.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `term_id_limit` | int | `1000000` | Inclusive maximum term ID in `[1, 50000000]`. With remapping, limits the number of distinct terms. |
| `window_size` | int | `50000` | Documents grouped per inverted-list window, in `[10000, 60000]`. |
| `doc_prune_ratio` | float | `0.0` | Fraction `[0.0, 1.0)` of lowest-weight terms dropped per document during build. |
| `term_prune_ratio` | float | `0.0` | Fraction `[0.0, 1.0)` of lowest-weight postings permanently trimmed per term per window during `Build`. |
| `term_retain_threshold` | uint64 | `0` | Build-time posting cap per term divided across windows (`0` disables the cap). |
| `use_quantization` | bool or string | `false` | Posting value format: `false` (FP32), `"fp16"` (FP16), or `true` (SQ8 learned on initial build). |
| `use_reorder` | bool | `false` | Retain an in-memory forward store to rescore coarse candidates after inverted-list scoring. |
| `rerank_type` | string | `"fp32"` | Forward-store format (`use_reorder: true` required for non-default): `"fp32"`, `"fp16"`, or `"dmq8"`. |
| `dmq_shared_codebook_threshold` | uint32 | `1024` | `rerank_type: "dmq8"` only: terms occurring at most this many times share one codebook (`0` disables sharing). |
| `remap_term_ids` | bool | `false` | Remap sparse or hashed 32-bit term IDs into dense internal IDs bounded by `term_id_limit`. |
| `avg_doc_term_length` | int | `100` | Positive average non-zero terms per document hint used only for `EstimateMemory`. |
| `enable_hard_remove` | bool | `false` | Enable physical deletion and reuse of document slots in mutable SINDI. |
| `immutable` | bool | `false` | Compact each completed window during `Build` to lower peak RAM; rejects incremental `Add`. |
| `deserialize_without_footer` | bool | `false` | Skip trailing footer detection when loading pre-footer legacy snapshots. |
| `deserialize_without_buffer` | bool | `false` | Stream mutable snapshot loads directly from `Reader` instead of staging an in-memory buffer. |

- **Immutable snapshots**: a snapshot saved with `immutable: true` must be loaded into an index created with `immutable: true`. Mutable and immutable runtimes both support `SerializeStreaming` / `Index::Load`, `Serialize` / `Deserialize`, and `CalcDistanceById` (`DatasetPtr` overload; see [Query Modes](../scenarios/query_modes.md#calculate-distance-by-id)).
- **Build-time term pruning**: when both `term_prune_ratio` and `term_retain_threshold` are active during `Build`, each window retains `min(floor(count * (1 - term_prune_ratio)), floor(term_retain_threshold / window_count))` highest-weight postings (at least one for non-empty lists). Subsequent `Add` calls do not apply build-time term pruning.

### Hard removal

Set `index_param.enable_hard_remove` to `true` when creating a mutable `sindi` index. Rebuild from source vectors when changing this option. Both snapshot APIs require the same mode on read and write. Older releases cannot load the slot format.

```cpp
auto removed = index->Remove(std::vector<int64_t>{42, 43}, vsag::RemoveMode::FORCE_REMOVE);
```

- Each distinct existing ID counts once, including previously marked IDs. Missing IDs count as zero. The default `MARK_REMOVE` still retains storage. `GetNumberRemoved()` counts only marked IDs.
- A hard removal compacts the affected posting lists and releases the document record. Subsequent inserts reuse vacant slots. Batch IDs to share posting scans. Writes take an exclusive lock, so a large batch can delay queries. Avoid calling back into the same index from a filter.
- Without reranking, each document stores compressed term IDs to locate its postings. Slot metadata and allocator capacity may remain at peak usage. RSS may stay high even when memory can be reused. `GetMemoryUsage()` scans slot and posting capacities. `GetStats()` reports counts only and search analysis is unavailable.
- This option excludes `sindi_v2`, immutable storage, DMQ8, footerless loading, and host or time metadata. Calling `SetImmutable()` prevents subsequent writes. With term remapping, a batch that exhausts the dictionary fails. Hard-remove old IDs first to release unused terms.

### Host filtering

Both SINDI and [SINDI_V2](sindi_v2.md) can partition internal IDs by source host during `Build` or mutable `Add` and restrict `KnnSearch` to a matching host string (`""` represents missing host):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <string>

void attach_host_metadata(const vsag::DatasetPtr& base,
                          const std::string* base_hosts,
                          const vsag::DatasetPtr& query,
                          const std::string* query_host) {
    base->StringMetadata("host", base_hosts);
    query->StringMetadata("host", query_host);
}
```

- Host strings match byte-for-byte without case folding; VSAG persists the internal string dictionary automatically (numeric `host_id` is rejected).
- Once a mutable index is built with `"host"` metadata, every subsequent `Add` batch must also supply a complete `"host"` array.
- Omitting `"host"` on the query searches all documents; querying `""` matches only missing-host documents; an unknown host returns zero hits. Host filtering applies to `KnnSearch` only (`RangeSearch` scans the full index).

### Publish-time filtering

Attach one Unix timestamp in seconds (`int64_t`) per document via `"publish_time_stamp"` (`0` marks documents without a timestamp) to filter `KnnSearch` by UTC day (`timestamp / 86400`):

```cpp
#include <vsag/vsag.h>

#include <cstdint>

void attach_publish_time(const vsag::DatasetPtr& base,
                         const int64_t* base_times,
                         const vsag::DatasetPtr& single_day_query,
                         const int64_t* query_time,
                         const vsag::DatasetPtr& range_query,
                         const int64_t* time_begin,
                         const int64_t* time_end) {
    base->Int64Metadata("publish_time_stamp", base_times);
    single_day_query->Int64Metadata("publish_time_stamp", query_time);
    range_query->Int64Metadata("publish_time_stamp_begin", time_begin)
        ->Int64Metadata("publish_time_stamp_end", time_end);
}
```

- Base timestamps must be `>= 0` with UTC epoch day `<= INT32_MAX`; documents with `0` match queries without time selectors, never time-filtered queries.
- Queries supply either `"publish_time_stamp"` (`> 0`, matching that UTC day) or both `"publish_time_stamp_begin"` and `"publish_time_stamp_end"` (`0 < begin <= end`, inclusive UTC-day range), never both at once.
- Time-aware builds sort documents by timestamp into `window_size` partitions (and by `"host"` inside each partition when host metadata is present). Mutable indexes accept later time-aware `Add` batches as new segments (`immutable: true` and `rerank_type: "dmq8"` remain read-only).

## Search parameters

Pass search options under `"sindi"`. An optional root-level `"threshold"` float (sibling of `"sindi"`) discards `KnnSearch` hits whose distance exceeds that value.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `algorithm` | string | `"sindi"` | `"sindi"` uses the default sparse inner-product search. `"maxscore"` uses window-level MaxScore for weak AND retrieval. |
| `n_candidate` | int | `0` | Coarse candidate pool budget; effective size is `N = max(n_candidate, topk)` (`0` uses `topk`). |
| `query_prune_ratio` | float | `0.0` | Fraction `[0.0, 1.0)` of lowest-weight query terms skipped before scanning postings. MaxScore requires `0`. |
| `term_prune_ratio` | float | `0.0` | Fraction `[0.0, 1.0)` of lowest-value postings skipped from the tail of each scanned term list. MaxScore requires `0`. |
| `term_retain_threshold` | uint64 | `0` | Total posting scan cap per term across windows (`0` disables; scans `>= 1` per non-empty window). MaxScore requires `0`. |
| `filter_callback_limit` | uint64 | `0` | Maximum user `Filter::CheckValid` calls per filtered query (`0` disables; returns partial hits when reached). |
| `window_parallelism` | int | `1` | Execution slots including the caller (`[1, 16]`); `> 1` enables approximate parallel KNN on `immutable: true` indexes. MaxScore requires `1`. |
| `parallel_n_candidate_ratio` | double | `2.0` | Multiplier (`>= 1.0`) sizing total parallel partition heap capacity to `ceil(ratio * max(n_candidate, topk))`. |
| `profile_cpu` | bool | `false` | Record caller and background worker CPU microseconds (`sindi_search_cpu_us`, `sindi_worker_cpu_us`) in search statistics. |
| `timeout_ms` | int | unlimited | Soft elapsed-time budget in milliseconds across window scans. MaxScore checks the budget after each window and may return partial results. |

- **Parallel immutable KNN**: `window_parallelism > 1` requires an `immutable: true` in-memory index and a `vsag::Engine` initialized with `vsag::SearchResource` (from `include/vsag/search_resource.h`; otherwise queries fall back to serial `window_parallelism = 1`). Filtered parallel queries require a `Filter` implementing `vsag::ConcurrentFilterProvider` (`include/vsag/concurrent_filter.h`); see [Runtime Integration](../tuning/runtime_integration.md).
- **Inherited and legacy keys**: `parallelism`, `factor`, `enable_reorder`, and `use_term_lists_heap_insert` are accepted but ignored (`use_reorder` is fixed at build time); `worker_n_candidate`, `filter_callback_limit_weight`, and `window_scheduler` are rejected.

### MaxScore for precomputed BM25 scores

For weak AND retrieval on an existing SINDI index, pass the following search parameters to `KnnSearch`. Store each term ID once per document in
`SparseVector::ids_` and its BM25 contribution in `vals_`. Use finite, nonnegative document values and query weights.
Supply FP32 query weights (`dtype` set to `sparse` or `float32`). MaxScore rejects packed FP16 and BF16 queries even with `remap_term_ids` enabled.
Posting storage is independent of the query format. MaxScore supports both FP16 and SQ8 posting quantization.
If the stored scores include IDF and length normalization, use unit query weights. You can also supply
IDF on the query side, counting it only once.

```json
{
    "sindi": {
        "algorithm": "maxscore"
    }
}
```

A document may match a subset of terms. MaxScore returns positive scores computed as
`sum(query_weight * document_value)`, with distance `1 - score`. VSAG does not compute TF, document lengths or IDF
at query time. Both algorithms read the same values, so a single field cannot hold two independent sets of weights.

MaxScore derives each window's term bounds from the first entries of the value-ordered posting lists.
Terms whose combined upper bound falls below the heap cutoff only contribute to existing candidates.
Candidates and bounds are query-local. Existing indexes need no new fields or rebuild. Because lists are
ordered by value, refining candidates can still require scanning a whole list of document IDs.

- Both mutable and immutable SINDI support serial KNN. Keep `window_parallelism = 1` and set search-time `query_prune_ratio`, `term_prune_ratio` and `term_retain_threshold` to zero. Range search and `expected_labels` diagnostics are unsupported.
- To retain the original BM25 scores, use FP32 with build-time pruning and reranking disabled. Build-time pruning permanently drops postings. FP16 uses rounded values and SQ8 scores stored codes as in the default path. Existing reranking applies to the candidate set when enabled. Timeouts and filter callback limits can cause partial results.

## How it works

![SINDI overview](../figures/indexes/sindi-overview.svg)

SINDI partitions documents into fixed-size windows (`window_size`) and maintains per-term inverted lists of `(doc_id, weight)` pairs inside each window, optionally quantized to FP16 or SQ8 and trimmed by `doc_prune_ratio` or `term_prune_ratio`. At query time, SINDI walks only the posting lists matching the query's retained non-zero terms window by window, accumulates inner-product scores into an `N = max(n_candidate, topk)` candidate heap, and converts scores to `distance = 1 - inner_product`. When `use_reorder: true` is configured, the candidate heap is rescored against an unpruned forward store (`fp32`, `fp16`, or `dmq8`) before returning the top-`k` results. Because all term headers are stored window-first in memory rather than term-first on demand, new deployments should prefer [SINDI_V2](sindi_v2.md).

## Constraints and pitfalls

- **Sparse inner-product only**: `"dtype"` must be `"sparse"` and `"metric_type"` must be `"ip"`. Unnormalized weights with `inner_product > 1` produce negative distances (`1 - inner_product < 0`), while `RangeSearch` requires `radius >= 0.0`.
- **`dim` vs `term_id_limit`**: for `{0: 0.1, 2: 0.5, 177: 0.8}`, the non-zero length is `3` while `term_id_limit` must be at least `177` without remapping. Enable `remap_term_ids: true` when external term IDs have large gaps.
- **No `extra_info` support**: creating `"sindi"` with `extra_info_size > 0` fails with `INVALID_ARGUMENT`; use [SINDI_V2](sindi_v2.md) when attaching fixed-width per-vector metadata.
- **Mutation limits**: `FORCE_REMOVE` requires `enable_hard_remove: true`. Incremental `Add` and `UpdateVector` are rejected when `immutable: true` or `rerank_type: "dmq8"`.
- **Snapshot format boundaries**: `"sindi"` snapshots cannot be loaded by `"sindi_v2"` (and vice versa), `"immutable"` must match between writer and reader, and snapshots using `"fp16"` values or v2 publish-time metadata cannot be opened by older VSAG binaries that predate those formats.
