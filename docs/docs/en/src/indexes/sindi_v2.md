<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# SINDI_V2

SINDI_V2 is VSAG's default sparse-vector inverted index for lexical BM25 and learned sparse representations (such as SPLADE and BGE-M3). It evaluates inner-product distance (`1 - inner_product`) over fixed-size document windows while persisting postings by term so queries read only matching term lists from memory or disk.

| Capability | Value |
| --- | --- |
| Factory name | `"sindi_v2"` |
| Tier / Status | Tier 1 — Recommended default (sparse vector search) |
| Supported `dtype` | `sparse` (top-level `dim` is optional and defaults to `4096`) |
| Supported `metric_type` | `ip` (`distance = 1 - inner_product`) |
| Storage & reranking | Postings: `fp32`, `fp16`, or `sq8` (`use_quantization`); Rerank (`use_reorder: true`): `fp32`, `fp16`, or `dmq8` |
| Operations | `Build`, `Add` (mutable in-memory `term_io` without `dmq8`), `Remove`, `UpdateId`, `UpdateVector`, `GetStats`, `AnalyzeIndexBySearch`, `KnnSearch`, `RangeSearch`, `CalcDistanceById`, `Clone`, `EstimateMemory`, `SetImmutable` |
| Persistence | `SerializeStreaming` / `Index::Load` and `Serialize` / `Deserialize` (supports one-way SINDI import) |

## When to choose

- **Choose SINDI_V2** for all new sparse term-weight collections, whether fully resident in RAM (`"term_io": {"type": "memory_io"}`) or offloading postings and forward rerank records to SSD (`buffer_io`, `mmap_io`, `async_io`, `reader_io`).
- Keep [SINDI](sindi.md) if the application still needs to write window-first snapshots.
- **Choose [HGraph](hgraph.md) or [IVF](ivf.md)** for dense single-vector embeddings, or **[SIMQ](simq.md)** for multi-vector token sets scored with MaxSim.

## Quick start

The snippets below build an in-memory SINDI_V2 index using `"fp16"` posting values paired with `"fp32"` exact reranking (`use_reorder: true`). Notice that `"term_io"` must be set explicitly to `{"type": "memory_io"}` (or a writable file-backed backend) when calling `Build` directly, because `"term_io"` defaults to read-only `{"type": "reader_io"}`.

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    std::vector<int64_t> ids = {101, 102, 103};
    std::vector<uint32_t> d0_ids = {0, 3, 12};
    std::vector<float> d0_vals = {1.0F, 2.0F, 0.4F};
    std::vector<uint32_t> d1_ids = {1, 2, 12, 25};
    std::vector<float> d1_vals = {1.5F, 1.0F, 0.8F, 3.0F};
    std::vector<uint32_t> d2_ids = {0, 1, 2};
    std::vector<float> d2_vals = {0.8F, 0.9F, 1.1F};

    std::vector<vsag::SparseVector> docs = {
        {static_cast<uint32_t>(d0_ids.size()), d0_ids.data(), d0_vals.data(), 0, nullptr},
        {static_cast<uint32_t>(d1_ids.size()), d1_ids.data(), d1_vals.data(), 0, nullptr},
        {static_cast<uint32_t>(d2_ids.size()), d2_ids.data(), d2_vals.data(), 0, nullptr},
    };

    const std::string build_params = R"({
        "dtype": "sparse",
        "metric_type": "ip",
        "index_param": {
            "term_id_limit": 30000,
            "window_size": 50000,
            "doc_prune_ratio": 0.1,
            "use_quantization": "fp16",
            "use_reorder": true,
            "rerank_type": "fp32",
            "term_io": {"type": "memory_io"},
            "rerank_io": {"type": "block_memory_io"}
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("sindi_v2", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(static_cast<int64_t>(docs.size()))
        ->Ids(ids.data())
        ->SparseVectors(docs.data())
        ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    std::vector<uint32_t> q_ids = {0, 3};
    std::vector<float> q_vals = {1.0F, 1.5F};
    vsag::SparseVector q_vec{
        static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals.data(), 0, nullptr};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&q_vec)->Owner(false);

    auto result = index->KnnSearch(
        query, /*topk=*/2, R"({"sindi_v2": {"n_candidate": 50, "query_prune_ratio": 0.0}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Python (`pyvsag`)

In `pyvsag`, pass sparse batches in Compressed Sparse Row (CSR) format (`index_pointers`, `indices`, `values`):

```python
import json
import numpy as np
import pyvsag

index_pointers = np.array([0, 3, 7, 10], dtype=np.uint32)
indices = np.array([0, 3, 12, 1, 2, 12, 25, 0, 1, 2], dtype=np.uint32)
values = np.array([1.0, 2.0, 0.4, 1.5, 1.0, 0.8, 3.0, 0.8, 0.9, 1.1], dtype=np.float32)
ids = np.array([101, 102, 103], dtype=np.int64)

build_params = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": "fp16",
        "use_reorder": True,
        "rerank_type": "fp32",
        "term_io": {"type": "memory_io"},
        "rerank_io": {"type": "block_memory_io"},
    },
})

index = pyvsag.Index("sindi_v2", build_params)
index.build(index_pointers=index_pointers, indices=indices, values=values, ids=ids)

q_ptrs = np.array([0, 2], dtype=np.uint32)
q_indices = np.array([0, 3], dtype=np.uint32)
q_values = np.array([1.0, 1.5], dtype=np.float32)

hit_ids, hit_dists = index.knn_search(
    index_pointers=q_ptrs,
    indices=q_indices,
    values=q_values,
    k=2,
    parameters=json.dumps({"sindi_v2": {"n_candidate": 50, "query_prune_ratio": 0.0}}),
)
print(hit_ids, hit_dists)
```

### Runnable examples

- End-to-end sparse guide and disk I/O recipes: [Sparse Vector Search](../scenarios/sparse_search.md).
- Sparse C++ and Python scripts: `examples/cpp/109_index_sindi.cpp`, `examples/python/109_index_sindi.py`, `examples/python/110_index_sindi_sq8_dmq_reorder.py`, and HDF5 helpers in `python/pyvsag/sparse.py`.

## Build parameters

Place SINDI_V2 options inside `index_param`. Top-level `dtype` must be `"sparse"` and `metric_type` must be `"ip"`; top-level `dim` may be omitted (defaults to `4096`), and optional top-level `extra_info_size` attaches fixed-width binary metadata (see [Extra Info](../advanced/extra_info.md)).

### Windowing, dictionary, and build-time pruning

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `term_id_limit` | uint32 | `1000000` | Maximum vocabulary term bound in `(0, 50000000]` (caps raw term IDs unless `remap_term_ids: true`, where it caps distinct terms). |
| `window_size` | uint32 | `50000` | Documents grouped per posting window, in `[10000, 60000]`. |
| `remap_term_ids` | bool | `false` | Map sparse or arbitrary `uint32` external term IDs into compact internal IDs up to `term_id_limit`. |
| `avg_doc_term_length` | uint32 | `100` | Positive average non-zero terms per document (`> 0`); used only by `EstimateMemory`. |
| `immutable` | bool | `false` | Build the compact read-only in-memory term layout immediately (disables incremental `Add`). |
| `doc_prune_ratio` | float | `0.0` | Fraction of lowest-weight mass pruned per document during `Build` and `Add`, in `[0.0, 1.0)`. |
| `term_prune_ratio` | float | `0.0` | Fraction of lowest-weight postings permanently trimmed per term per window during `Build`, in `[0.0, 1.0)`. |
| `term_retain_threshold` | uint64 | `0` | Global posting cap per term during `Build`, divided evenly across windows (`0` disables the cap). |

### Quantization, reranking, and IO

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `use_quantization` | bool or string | `false` | Posting value encoding: `false` stores `fp32`, `true` stores 8-bit `sq8`, and `"fp16"` stores half precision.  The strings `"fp32"` and `"sq8"` are also accepted. |
| `use_reorder` | bool | `false` | Retain a forward document store to rescore coarse candidates with exact or `dmq8` inner products. |
| `rerank_type` | string | `"fp32"` | Forward rerank encoding (`use_reorder: true` required for non-`"fp32"`): `"fp32"`, `"fp16"`, or `"dmq8"`. |
| `dmq_shared_codebook_threshold` | uint32 | `1024` | Posting-frequency floor below which terms share one DMQ codebook (`rerank_type: "dmq8"` only). |
| `rerank_layout` | uint32 | `0` | Leading high-weight term count used to sort forward rerank records for locality (`0` disables; requires `use_reorder: true`, non-`dmq8`). |
| `term_io` | object | `{"type": "reader_io"}` | Term-posting backend: `memory_io`, `reader_io`, or file-backed `mmap_io`, `buffer_io`, `async_io` (requires `"file_path"`). |
| `rerank_io` | object | `{"type": "block_memory_io"}` | Rerank store backend: `block_memory_io` (`memory_io` maps here), `reader_io`, `mmap_io`, `buffer_io`, or `async_io`. |
| `posting_cache_capacity_bytes` | uint64 | `0` | Runtime LRU cache byte budget for parsed term postings on disk read backends (`0` disables; unused by `memory_io` and `mmap_io`). |

### Build-time pruning and file-backed IO rules

- **Build-time term pruning**: When `term_prune_ratio > 0` or `term_retain_threshold > 0`, `Build` sorts each term's postings per window by descending weight and permanently keeps `min(floor(count * (1 - term_prune_ratio)), floor(term_retain_threshold / window_count))` postings (always keeping at least `1` posting per non-empty list). Forward rerank vectors stay intact; subsequent `Add` calls do not apply build-time term pruning.
- **File paths and `dmq8` rules**: File-backed `term_io` and `rerank_io` (`mmap_io`, `buffer_io`, `async_io`) must not share the same `"file_path"`; omitting `"file_path"` on file-backed `rerank_io` derives `<term_io.file_path>.rerank` automatically. Setting `rerank_type: "dmq8"` requires `use_reorder: true`, `rerank_layout: 0`, and `rerank_io: {"type": "block_memory_io"}`, and disables incremental `Add`.
- **Runtime posting cache**: `posting_cache_capacity_bytes` caches parsed posting buffers in RAM across queries and resets on reload or `SetIO`. Active queries can briefly hold evicted buffers, so process memory may momentarily exceed the configured byte cap.

### Host and publish-time metadata filtering (C++)

Both mutable and immutable SINDI_V2 indexes can partition and filter `KnnSearch` by exact byte-matched source `"host"` strings (`Dataset::StringMetadata`) and UTC-day `"publish_time_stamp"` Unix seconds (`Dataset::Int64Metadata`), preserved across standard and streaming serialization (`RangeSearch` remains unfiltered):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <string>
#include <vector>

void AttachSparseMetadata(const vsag::DatasetPtr& base, const vsag::DatasetPtr& query) {
    static const std::vector<std::string> base_hosts = {"docs.example.com", "blog.example.com", ""};
    static const std::vector<int64_t> base_times = {1777593600, 1777680000, 0};  // 0 = missing time
    base->StringMetadata("host", base_hosts.data())
        ->Int64Metadata("publish_time_stamp", base_times.data());

    static const std::string query_host = "docs.example.com";
    static const int64_t day_begin = 1777593600;
    static const int64_t day_end = 1777766399;
    query->StringMetadata("host", &query_host)
        ->Int64Metadata("publish_time_stamp_begin", &day_begin)
        ->Int64Metadata("publish_time_stamp_end", &day_end);
}
```

- **Host rules**: Pass one string per base document (`""` denotes missing host); VSAG assigns and persists compact dictionary IDs internally. Querying `"host"` restricts KNN to that host (`""` matches missing-host documents; unknown hosts return empty results; omitting `"host"` searches all hosts). Once enabled, every subsequent mutable `Add` batch must also supply `"host"`.
- **Publish-time rules**: Base timestamps are non-negative Unix seconds (`0` means missing time: included in unfiltered or host-only queries, excluded from time queries). Positive timestamps normalize to UTC epoch days (`timestamp / 86400`, `<= INT32_MAX`). Queries pass either positive `"publish_time_stamp"` (single UTC day) or both positive `"publish_time_stamp_begin"` and `"publish_time_stamp_end"` (`begin <= end`, inclusive UTC-day range). Exact day checks disable term-level posting pruning in matched windows.

## Search parameters

Pass search options under `"sindi_v2"`. An optional root-level `"threshold"` float (sibling of `"sindi_v2"`) discards `KnnSearch` candidates whose final distance exceeds that cutoff. Inherited keys `parallelism`, `factor`, and `enable_reorder`, along with legacy `use_term_lists_heap_insert`, are accepted and ignored (`use_reorder` at build time controls reranking, and heap insertion adapts automatically).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `n_candidate` | uint32 | `0` | Coarse candidate pool size before reranking (`0` uses `500 * topk`; explicit values must be `<= 500 * topk`). |
| `query_prune_ratio` | float | `0.0` | Fraction of lowest-weight query terms skipped before scanning postings, in `[0.0, 1.0)`. |
| `term_prune_ratio` | float | `0.0` | Fraction of lowest-weight postings skipped at the tail of each queried term list, in `[0.0, 1.0)`. |
| `term_retain_threshold` | uint64 | `0` | Global scan cap per term; positive values scan at most `max(1, floor(threshold / window_count))` postings per non-empty window. |
| `filter_callback_limit` | uint64 | `0` | Maximum `Filter::CheckValid` calls per filtered KNN or range query (`0` unlimited; returns partial hits once reached). |
| `window_parallelism` | uint32 | `1` | Execution slots including the caller (`[1, 16]`) for partitioned parallel KNN on immutable in-memory indexes. |
| `parallel_n_candidate_ratio` | double | `2.0` | Finite multiplier `R >= 1.0` sizing total per-partition candidate capacity `ceil(R * n_candidate)` before merging to `n_candidate`. |
| `timeout_ms` | int64 | unlimited | Soft elapsed-time budget in milliseconds over posting scans (returns partial hits serially, or `INTERNAL_ERROR` under `window_parallelism > 1`). |

After combining `term_prune_ratio` and `term_retain_threshold`, SINDI_V2 still scans at least one posting from every non-empty queried term list. Heap insertion adapts automatically: when both build `doc_prune_ratio` and search `query_prune_ratio` are `<= 0.1`, SINDI_V2 uses contiguous distance-array accumulation; if either exceeds `0.1`, it switches to term-list heap insertion.

### Partitioned parallel KNN (`SearchResource`, C++)

To run `window_parallelism > 1` on immutable in-memory KNN indexes (`immutable: true` or after `SetImmutable()`, with `term_io: {"type": "memory_io"}`), construct a `vsag::SearchResource` that outlives the borrowing `vsag::Engine`:

```cpp
#include <vsag/vsag.h>

#include <memory>
#include <string>

vsag::IndexPtr CreateParallelSindiV2(const std::string& build_params) {
    vsag::Resource common(vsag::Engine::CreateDefaultAllocator(), nullptr);
    vsag::SearchExecutionOptions execution;
    execution.helper_policy = vsag::SearchHelperPolicy::ELASTIC;
    execution.io = vsag::SearchIOResourceOptions{};  // Optional isolated blocking-read pool.

    static vsag::SearchResource search_resource(common, {}, execution);
    vsag::Engine engine(&search_resource);
    return engine.CreateIndex("sindi_v2", build_params).value();
}
```

- Non-null `Filter` instances under parallel execution must implement `vsag::ConcurrentFilterProvider` (`include/vsag/concurrent_filter.h`); mutable indexes, disk postings, `RangeSearch`, search reasoning, or missing `SearchResource` retain serial execution.
- Because partitions truncate local heaps (`G = min(16, W, floor(ceil(R * N) / K_plan))` partitions), tie breaking and boundary candidates can differ slightly from serial approximate search. Reaching `timeout_ms` under `window_parallelism > 1` drains workers and returns `ErrorType::INTERNAL_ERROR` rather than a partial `Dataset`.

## How it works

![SINDI_V2 windowed inverted-list overview](../figures/indexes/sindi-overview.svg)

SINDI_V2 partitions documents into fixed-size windows of `window_size` internal IDs so window-local accumulation buffers fit in CPU cache, while serializing each term's payload contiguously across its non-empty windows (`{window_id, posting_count}[]`, local document IDs, and encoded weights). At query time, SINDI_V2 optionally drops low-mass query terms (`query_prune_ratio`), loads postings only for the retained query terms from memory or disk, and accumulates partial inner products window by window into an `n_candidate` coarse heap. When `use_reorder: true` is configured, it fetches the top `n_candidate` documents from `rerank_io`, evaluates higher-precision `1 - inner_product` distances, and returns the top `k` results.

## Migrating from SINDI

`Factory::CreateIndex("sindi", ...)` and automatically loaded SINDI snapshots run on V2 while preserving the `SINDI` type and legacy statistics. This entry point keeps writing window-first snapshots until there are tombstones. A save with tombstones uses layout version 3 and changes the BinarySet key and streaming index name to `"sindi_v2"`. Older readers cannot open the upgraded snapshot.

Mutable snapshots without footers lack self-describing parameters. Create the index with matching build settings before loading them. Detection is automatic, including when `deserialize_without_footer` is unset. Immutable layouts require their original format metadata.

Early FP32 snapshots used 32-bit local IDs and a default of 100,000 documents per window. The reader takes the original width from the footer. For a footerless image whose width differs from the current setting, add `"legacy_window_size": 100000` (or its actual width) to `index_param`. Keep `window_size` within the current range, for example 50,000. The importer redistributes postings by global document ID, preserving labels and weights. Recheck recall when using per-window pruning or candidate limits.

1. Keep the original snapshot. Create a `"sindi_v2"` index with the original build settings and add `"term_io": {"type":"memory_io"}` under `index_param`. Keep the default `block_memory_io` rerank storage. Match window size, quantization, remapping and `immutable`.
2. Call `Deserialize` on that instance for a BinarySet, ReaderSet or input stream. Use `DeserializeStreaming` for streaming snapshots. Calling `Index::Load` directly preserves the original index type.
3. Legacy snapshots omit logical deletions. Restore deletions from application records and verify live IDs, results and recall before saving the V2 snapshot to a new location. Rebuild from live data if the deleted set is unknown.

Sparse inner-product distances can be negative because the distance is `1 - inner_product`. `RangeSearch` accepts finite negative radii.

The `"sindi"` search key preserves legacy behavior for `n_candidate: 0` (use k) and returns no matches if remapping drops all query terms. The `"sindi_v2"` key takes precedence when both are present. Parallel strategy statistics use `sindi_v2_strategy`.

## Diagnostics

`GetStats()` reports physical, live and deleted rows, windows and posting distributions. Structural counts include retained tombstones. Quality samples cover live rows only. `AnalyzeIndexBySearch` accepts a sparse query batch and reports latency, result count, estimated postings scanned, recall, pruning and quantization errors, and recall before and after reranking. Filtered, threshold and range requests report actual latency and result counts and skip comparisons with unfiltered ground truth.

Add `"analyze": {"base_path":"base.csr","save_groundtruth_path":"gt.bin"}` at the search root to generate ground truth. Supply CSR rows in physical insertion order including deleted rows. Reuse matching queries and live labels with `groundtruth_path`. Without a base file, FP32 reranking provides an exact reference and FP16 or DMQ8 provides an approximate one. See `_analysis.skipped` for unavailable metrics.

When generating ground truth, `doc_prune_recall` compares top-k before and after document pruning. `quantization_recall` measures SQ8 candidate coverage without query pruning. With a supplied ground truth file, the former uses the legacy candidate coverage estimate identified by `doc_prune_recall_reference`. Use an offline sample because generating ground truth scans live documents for each query.

## Constraints and pitfalls

- New snapshots require a V2 reader. Upgrade all readers before enabling removal, as snapshots with deleted rows use layout version 3.
- **Override `term_io` when building directly**: `"term_io"` defaults to read-only `{"type": "reader_io"}` for external reader binding. Set `"term_io": {"type": "memory_io"}` for in-memory builds, or configure `"buffer_io"`, `"mmap_io"`, or `"async_io"` with `"file_path"` for disk-backed builds.
- `Remove` supports `MARK_REMOVE` only. As in SINDI, `UpdateVector` checks compatibility without changing postings or rerank vectors. DMQ8 reranking does not support this check. Incremental writes require a mutable memory index without DMQ8 reranking.
- **Term ID bounds**: when `remap_term_ids: false`, every input term ID must be `<= term_id_limit`; enable `remap_term_ids: true` when external vocabularies have wide or sparse `uint32` IDs.
- **Negative distances are expected**: because distance is `1 - inner_product`, unnormalized BM25 or SPLADE vectors with `inner_product > 1.0` produce negative distances (smaller / more negative means closer).

## Experimental and advanced parameters (Tier 3)

> [!NOTE]
> The `"sindi_v2"` search keys below are **`[Experimental]`** (Tier 3) parallel-IO and profiling controls intended for controlled latency and quality benchmarking.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `parallel_rerank_reads` | bool | `false` | `[Experimental]` Distribute multi-batch `async_io` (libaio) rerank reads across shared `SearchResource` slots during partitioned KNN. |
| `profile_search` | bool | `false` | `[Experimental]` Record partition wall times, overlapping work phases, and logical rerank read metrics (`sindi_v2_rerank_read_*`). |
| `diagnose_search` | bool | `false` | `[Experimental]` Hash bounded candidate heaps and final results for controlled determinism checks (not a proof of equality). |
| `profile_cpu` | bool | `false` | `[Experimental]` Sample caller and background-worker thread CPU times (marks unavailable OS clocks explicitly). |

- In `profile_search` output, cumulative worker phase durations overlap wall time and must not be summed; `sindi_v2_rerank_read_us` measures caller wall time while `sindi_v2_rerank_read_sum_us` sums task durations (including synchronous direct-read fallbacks recorded as `sindi_v2_rerank_read_tasks=1`). `execution_complete` reports scan completion, whereas `complete` reports distance-counter coverage.
