<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp
-->

# SIMQ

SIMQ (Single Index for Multi-vector Query) is VSAG's default two-stage index for late-interaction multi-vector retrieval (such as ColBERT), where each document and query is a variable-length set of token embeddings. It routes query tokens through a quantized representative graph (`coarse_k`) to gather candidate documents and rescores the top `rerank_k` candidates with MaxSim over inner-product distance.

| Capability | Value |
| --- | --- |
| Factory name | `"simq"` |
| Tier / Status | Tier 1 — Recommended default (multi-vector MaxSim search; C++ only) |
| Supported `dtype` | `float32` (`Dataset::MultiVectors`), `float16` (`Dataset::Float16MultiVectors`) |
| Supported `metric_type` | `ip` (document distance sums `min(1 - inner_product)` per query token) |
| Token storage & reranking | `fp32`, `fp16`, `bf16`, `sq8_uniform`, `int8`, or static `rabitq_split` (`rabitq_split_3_5` legacy alias) |
| Operations | `Build`, `Add` (except after `SetImmutable` or with `rabitq_split`), `KnnSearch`, `RangeSearch`, `CalcDistanceById`, `SetImmutable` |
| Persistence | `Serialize` / `Deserialize` (`SetImmutable()` writes compact format v4; `SerializeStreaming` unsupported) |

## When to choose

- **Choose SIMQ** for production multi-vector retrieval where exhaustive MaxSim across every document is too slow and two-stage coarse routing plus candidate reranking delivers sub-linear latency.
- **Choose [WARP](warp.md)** for small multi-vector collections (thousands of documents), exact MaxSim recall ground-truth generation, `l2` multi-vector distance, `MARK_REMOVE` deletions, or `SerializeStreaming` / `Index::Load`.
- **Choose [HGraph](hgraph.md) or [IVF](ivf.md)** when each document is a single dense vector, or **[SINDI_V2](sindi_v2.md)** for sparse `(term_id, weight)` vectors.

## Quick start

Multi-vector types (`vsag::MultiVector`, `vsag::MultiVector16`, and `Dataset::MultiVectorDim`) are available in C++17+ (`include/vsag/dataset.h`). Allocate document tokens in one flat buffer and pass `Owner(false)` so the `Dataset` borrows slices without per-document heap allocations:

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    constexpr int64_t num_docs = 200;
    constexpr int64_t dim = 32;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> val_dist(0.0F, 1.0F);
    std::uniform_int_distribution<uint32_t> tok_dist(4, 16);

    std::vector<int64_t> ids(num_docs);
    std::vector<uint32_t> doc_lens(num_docs);
    uint64_t total_tokens = 0;
    for (int64_t i = 0; i < num_docs; ++i) {
        ids[i] = i;
        doc_lens[i] = tok_dist(rng);
        total_tokens += doc_lens[i];
    }

    std::vector<float> token_pool(total_tokens * static_cast<uint64_t>(dim));
    for (float& v : token_pool) {
        v = val_dist(rng);
    }
    std::vector<vsag::MultiVector> base_mvs(num_docs);
    float* cursor = token_pool.data();
    for (int64_t i = 0; i < num_docs; ++i) {
        base_mvs[i].len_ = doc_lens[i];
        base_mvs[i].vectors_ = cursor;
        cursor += static_cast<uint64_t>(doc_lens[i]) * static_cast<uint64_t>(dim);
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "ip",
        "dim": 32,
        "index_param": {
            "base_io_type": "memory_io",
            "quantization_type": "fp16",
            "init_cluster_ratio": 0.2,
            "max_cluster_size": 64,
            "split_start_idx": 32,
            "coarse_k": 8,
            "rerank_k": 50
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("simq", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_docs)->Dim(dim)->Ids(ids.data())
        ->MultiVectors(base_mvs.data())->MultiVectorDim(dim)->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    constexpr uint32_t query_tokens = 5;
    std::vector<float> query_buf(static_cast<uint64_t>(query_tokens) * dim, 0.5F);
    vsag::MultiVector query_mv{query_tokens, query_buf.data()};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)
        ->MultiVectors(&query_mv)->MultiVectorDim(dim)->Owner(false);

    auto result = index->KnnSearch(
        query, /*topk=*/10, R"({"simq": {"coarse_k": 16, "rerank_k": 80}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Half-precision (`float16`) multi-vector input

When `"dtype": "float16"` is configured, supply IEEE 754 binary16 bit patterns (`uint16_t*`) via `vsag::MultiVector16` and `Dataset::Float16MultiVectors(...)` on both base and query datasets (never set both `MultiVectors` and `Float16MultiVectors` on the same `Dataset`):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <vector>

void AttachFp16MultiVectors(const vsag::DatasetPtr& base,
                            const vsag::DatasetPtr& query,
                            int64_t dim,
                            const std::vector<uint32_t>& doc_lens,
                            const std::vector<uint16_t*>& doc_bits,
                            uint32_t query_len,
                            uint16_t* query_bits,
                            std::vector<vsag::MultiVector16>& half_docs,
                            vsag::MultiVector16& half_query) {
    half_docs.resize(doc_lens.size());
    for (uint64_t i = 0; i < doc_lens.size(); ++i) {
        half_docs[i] = {doc_lens[i], doc_bits[i]};
    }
    base->Dim(dim)->Float16MultiVectors(half_docs.data())->MultiVectorDim(dim)->Owner(false);

    half_query = {query_len, query_bits};
    query->NumElements(1)->Dim(dim)->Float16MultiVectors(&half_query)->MultiVectorDim(dim)->Owner(false);
}
```

| Struct field | Type | Description |
| --- | --- | --- |
| `len_` | `uint32_t` | Number of token vectors in the document or query. |
| `vectors_` | `float*` (`MultiVector`) or `uint16_t*` (`MultiVector16`) | Pointer to `len_ * MultiVectorDim()` contiguous `float` values or IEEE binary16 bit patterns. |

### Runnable examples

- Side-by-side SIMQ and WARP recall comparison: [Multi-Vector Search](../scenarios/multi_vector_search.md).
- Standalone C++ SIMQ script: `examples/cpp/114_index_simq.cpp`.

## Build parameters

Place SIMQ options inside `index_param` (unknown keys inside `index_param` are rejected). At the top level, set `"dtype"` (`"float32"` or `"float16"`), `"metric_type": "ip"`, and `"dim"` (positive token dimension, matching `MultiVectorDim(dim)`); optional `"repr": "multi_vector"` documents the layout explicitly, while `"extra_info_size"` should remain `0` because SIMQ neither stores nor returns extra info.

### Clustering, representative graph, and defaults

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `init_cluster_ratio` | float | `0.2` | Fraction of base tokens sampled as initial cluster seeds, in `(0.0, 1.0]`. |
| `max_cluster_size` | int64 | `64` | Token-count threshold (`> 1`) above which an overflowing token partition splits. |
| `split_start_idx` | int64 | `32` | Offset (`(1, max_cluster_size)`) in the distance-sorted overflowing cluster where the new partition starts. |
| `split_delay_seconds` | double | `0.0` | Non-negative delay after first overflow before incremental `Add` splits execute (`0.0` splits immediately). |
| `random_seed` | int64 | `42` | Seed for initial token shuffling and bounded 4096-token quantizer training samples. |
| `enable_build_centroid_updates` | bool | `false` | Update cluster centroids online during parallel `Build` and populate the representative graph with cluster means. |
| `build_thread_count` | uint64 | `1` | Worker thread count (`>= 1`) for clustering and internal construction/representative HGraphs. |
| `support_duplicate` | bool | `false` | Share one representative-HGraph node across bitwise-identical representative vectors. |
| `deduplicate_storage` | bool | `false` | Share storage slots for duplicate vectors inside the representative HGraph (requires `support_duplicate: true`). |
| `coarse_k` | int64 | `8` | Default nearest representative clusters probed per query token (`> 0`); overridable per query. |
| `rerank_k` | int64 | `100` | Default maximum candidate documents rescored with MaxSim (`> 0`); overridable per query. |

### Token quantization, split reranking, and IO

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `quantization_type` | string | `"fp32"` | Token and representative-graph storage encoding: `"fp32"`, `"fp16"`, `"bf16"`, `"sq8_uniform"`, or `"int8"`. |
| `rerank_quantization_type` | string | `"fp32"` | `"fp32"` keeps `quantization_type` storage; `"rabitq_split"` (or legacy `"rabitq_split_3_5"`) enables static split reranking. |
| `rabitq_bits_per_dim_base` | int | unset | Required for `"rabitq_split"`: resident filter bits `x` in `[1, 7]`. |
| `rabitq_bits_per_dim_precise` | int | unset | Required for `"rabitq_split"`: supplement bits `y` in `[1, 7]`, with `x + y <= 8`. |
| `rabitq_bits_per_dim_query` | int | `32` | Optional query bits for `"rabitq_split"` (`32` is the only supported value). |
| `base_io_type` | string | `"async_io"` | Document-token IO backend: `async_io`, `uring_io`, `buffer_io`, `mmap_io`, `memory_io`, `block_memory_io`, or `reader_io`. |
| `base_file_path` | string | `"./default_file_path"` | Backing file path when `base_io_type` uses disk storage (`async_io`, `uring_io`, `buffer_io`, `mmap_io`). |
| `base_enable_read_cache` | bool | `false` | Enable the 128 KiB-page LRU read cache on `async_io`, `uring_io`, `buffer_io`, or `reader_io`. |
| `base_cache_total_size` | uint64 | `268435456` | Byte budget (default 256 MiB, rounded down to 128 KiB pages; `< 128 KiB` disables caching) for `base_enable_read_cache`. |

### Static RaBitQ split reranking (`rabitq_split`)

Configure `rerank_quantization_type: "rabitq_split"` with `rabitq_bits_per_dim_base` (`x`) and `rabitq_bits_per_dim_precise` (`y`, `x + y <= 8`, for example `3 + 5` or `2 + 6`) alongside `dtype: "float32"`, `metric_type: "ip"`, and `quantization_type: "fp32"`. Filter `x`-bit records stay resident in RAM while `y`-bit supplements live on `base_io_type` (`memory_io`, `block_memory_io`, `buffer_io`, or `async_io`), allowing KNN pruning (`rabitq_pruning: true`) to skip supplement I/O using probabilistic lower bounds; see [RaBitQ x+y Split](../quantization/rabitq_split.md).

- Document and query tokens must be finite with squared L2 norm `<= FLT_MAX / 2^24`.
- Split storage is static: `Add` is unsupported before or after `Build` and `Deserialize`. Legacy `"rabitq_split_3_5"` uses fixed `3 + 5` bits without explicit `rabitq_bits_per_dim_*` keys.

## Search parameters

Pass search options under `"simq"`. For `KnnSearch` only, an optional finite root-level `"threshold"` float (sibling of `"simq"`) keeps only final distances `<= threshold` (`RangeSearch` uses its `radius` and `limited_size` arguments instead). Inherited keys `parallelism`, `factor`, and `enable_reorder` are accepted by the shared parser and ignored.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `coarse_k` | int64 | `-1` (build value) | Positive override for representative clusters probed per query token (`<= 0` uses build `coarse_k`). |
| `rerank_k` | int64 | `-1` (build value) | Positive override for maximum candidate documents rescored with MaxSim (`<= 0` uses build `rerank_k`). |
| `rabitq_pruning` | bool | `true` | `rabitq_split` KNN only: prune supplement reads using probabilistic lower bounds (`false` refines all retained candidates; ignored by `RangeSearch`). |
| `adaptive_rerank` | bool | `false` | Ignore `rerank_k` and evaluate all coarse candidates (requires `rabitq_split` KNN with `rabitq_pruning: true`; rejected otherwise). |
| `timeout_ms` | int64 | unlimited | Soft elapsed-time budget in milliseconds checked after coarse routing and between rerank batches (omit to disable; `<= 0` expires immediately). |

### Search statistics

Both `KnnSearch` and `RangeSearch` attach JSON counters to the returned `Dataset` so you can separate coarse-pool recall from filtering and reranking limits:

```cpp
#include <vsag/vsag.h>

#include <iostream>
#include <string>
#include <vector>

void PrintSimqStats(const vsag::DatasetPtr& result) {
    std::cout << result->GetStatistics() << "\n";
    std::vector<std::string> counters = result->GetStatistics(
        {"simq_coarse_candidate_count", "simq_rerank_candidate_count"});
    std::cout << "coarse=" << counters[0] << " rerank=" << counters[1] << "\n";
}
```

| Statistic key | Meaning |
| --- | --- |
| `dist_cmp` | Full stored-code MaxSim distance evaluations during reranking (excludes split lower-bound checks). |
| `simq_coarse_dist_cmp` | Distance evaluations executed inside representative-graph token probes. |
| `simq_coarse_probe_count` | Total representative clusters probed across all query tokens. |
| `simq_coarse_candidate_count` | Unique candidate documents found by coarse routing before capping at `rerank_k`. |
| `simq_rerank_candidate_count` | Candidates admitted to reranking before split pruning (uncapped when `adaptive_rerank: true`). |
| `simq_filtered_candidate_count` | Rerank candidates rejected by the caller's `Filter`. |
| `simq_result_count` | Final results returned after reranking and `topk` / `limited_size` truncation. |
| `simq_limited_size_applied` | Whether `RangeSearch` truncated matching results to `limited_size`. |

## How it works

During `Build`, SIMQ encodes input tokens into a temporary pool, samples `init_cluster_ratio` seed tokens to batch-construct a partitioning HGraph, routes remaining tokens to their nearest clusters, and dynamically splits clusters exceeding `max_cluster_size` tokens at `split_start_idx`. One representative token (or cluster mean when `enable_build_centroid_updates: true`) per partition is indexed into a quantized representative HGraph, while full document token sets are written to `base_io_type`. At query time, each query token probes `coarse_k` representative clusters and merges their posting lists into unique candidate documents. SIMQ then reads and decodes the top `rerank_k` documents from memory or disk, computes MaxSim distance (`sum_q min_d (1 - <q, d>)` over stored representations), and returns the top `k` documents.

## Constraints and pitfalls

- **Default `base_io_type` is `"async_io"`**: set `"base_io_type": "memory_io"` (or `"block_memory_io"`) for in-memory indexes, or provide a unique `"base_file_path"` when using disk backends. `"reader_io"` is read-only and cannot be used for `Build` or `Add`.
- **Borrow shared token pools with `Owner(false)`**: setting `Owner(true)` on a multi-vector `Dataset` frees each element's `vectors_` pointer separately on destruction and crashes if pointers slice a single flat buffer.
- **Avoid `quantization_type: "int8"` on float workflows**: the `"int8"` token encoder copies raw input bytes rather than quantizing `float32` scalars; use `"fp32"`, `"fp16"`, `"bf16"`, or `"sq8_uniform"` instead.
- **Timeout behavior under `rabitq_split` pruning**: passing `timeout_ms <= 0` expires immediately (omit `timeout_ms` to disable deadlines), and timing out during the `rabitq_split` lower-bound scan returns zero hits (`is_timeout = true`) because lower bounds are not refined scores.
- **Single-query calls and `SetImmutable()` snapshots**: `KnnSearch` and `RangeSearch` require `NumElements(1)`, and `Remove` / `SerializeStreaming` are unsupported. Call `SetImmutable()` before `Serialize` on read-only indexes to drop maintenance vectors and write compact format v4.
- **Cluster sizing rule of thumb**: start with `init_cluster_ratio` in `0.1`–`0.2` and `max_cluster_size = 2 * split_start_idx` for balanced splits, then raise `rerank_k` first when tuning recall.
- **Python (`pyvsag`) & C API**: see [Python (`pyvsag`) Multi-Vector Indexes](../guide/pyvsag.md#multi-vector-indexes-simq) and `examples/python/114_index_simq.py`.
