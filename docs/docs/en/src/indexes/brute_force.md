<!-- vsag-doc
tier: 2
category: index
status: specialized
languages: cpp, python
-->

# BruteForce

BruteForce is VSAG's exact flat index for dense and sparse single-vector similarity search. It evaluates queries exhaustively against every live vector without graph or bucket routing, serving as the 100%-recall ground-truth baseline and a zero-tuning option for small collections.

| Capability | Value |
| --- | --- |
| Factory name | `"brute_force"` |
| Tier / Status | Tier 2 — Specialized |
| Supported `dtype` | `float32`, `float16`, `bfloat16`, `sparse` |
| Supported `metric_type` | `l2`, `ip`, `cosine` |
| Base quantizers | `fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `sq8_local`, `sq4_local`, `pq`, `pqfs`, `rabitq`, `saq` |
| Operations | `Build`, `Train`, `Add`, `Remove` (`MARK_REMOVE` and `FORCE_REMOVE`), `UpdateVector`, `UpdateAttribute`, `UpdateExtraInfo`, `KnnSearch`, `RangeSearch`, `CalcDistanceById`, `Clone` |
| Persistence | `SerializeStreaming` / `Index::Load` and `Serialize` / `Deserialize` (`pyvsag` `save` / `load`) |

For `dtype: "sparse"`, set `metric_type: "ip"` and pass FP32 weights through `Dataset::SparseVectors`. The index stores the original term/value pairs and reports `1 - inner_product`. Set `dim` to the maximum nonzero count per vector. Use a sparse dataset for single-ID and batch distance queries. Sparse indexes support mark removal only and do not support vector updates or dense vector export. Sparse BruteForce accepts only `memory_io` and `block_memory_io` for `base_io_type` so that clones and loaded indexes have independent storage.

## When to choose

- **Choose BruteForce** to compute exact recall ground truth (as used by [Evaluation Tool](../tuning/autotune_and_eval.md#evaluation-tool)), to serve small tables (up to tens of thousands of vectors) with zero graph build or parameter tuning, or to isolate quantizer distortion without graph routing effects.
- **Choose [LazyHGraph](lazy_hgraph.md)** when a collection starts small enough for exact flat scans today, but should promote automatically to [HGraph](hgraph.md) once it grows past a threshold.
- **Choose [HGraph](hgraph.md) or [IVF](ivf.md)** for medium-to-large dense corpora where linear scan latency is too high.
- **Choose [WARP](warp.md)** when each document is a multi-vector token set scored with exact MaxSim rather than a single dense vector.

## Quick start

For exact search at input precision, pass only the three top-level fields (`dtype`, `metric_type`, and `dim`) and an empty search JSON object `"{}"`.

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 1000;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.1F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128
    })";
    auto index_res = vsag::Factory::CreateIndex("brute_force", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto res = index->Build(base); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(query, /*topk=*/10, R"({"parallelism": 4})").value();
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

dim = 128
num_elements = 1000
rng = np.random.default_rng(42)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

index = pyvsag.Index(
    "brute_force",
    json.dumps({"dtype": "float32", "metric_type": "l2", "dim": dim}),
)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(vector=vectors[0], k=10, parameters="{}")
print(hit_ids, hit_dists)
```

### Runnable examples

- Basic C++ and Python exact search: `examples/cpp/105_index_brute_force.cpp` and `examples/python/105_index_brute_force.py`.
- Streaming single-file persistence and `Index::Load`: `examples/cpp/403_persistent_streaming_load.cpp`.

## Build parameters

`index_param` is optional; omit it for default `fp32` in-memory storage. Common fields (`dtype`, `metric_type`, `dim`, and optional `extra_info_size`) sit at the top level (`dtype: "int8"` is not supported). For `dtype: "float16"` or `"bfloat16"`, pass packed 16-bit buffers via `Dataset::Float16Vectors` in C++ (`numpy.float16` or raw `numpy.uint16` bits in `pyvsag`).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | Storage quantizer (`fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `sq8_local`, `sq4_local`, `pq`, `pqfs`, `rabitq`, `saq`); see [Quantization](../quantization/). |
| `base_io_type` | string | `"block_memory_io"` | Storage backend: `block_memory_io`, `memory_io`, `mmap_io`, `buffer_io`, `async_io`, `uring_io`, or `reader_io`. |
| `base_file_path` | string | `"./default_file_path"` | Backing file path when `base_io_type` uses disk storage. |
| `base_pq_dim` | int | `1` | Subspace count for `pq` or `pqfs`; must divide `dim`. |
| `store_raw_vector` | bool | `false` | Retain vector norms on `fp32` codes so `cosine` indexes support `GetRawVectorByIds` (no separate raw-vector store is allocated). |
| `thread_count` | int | `1` | Internal worker count used for build tasks when no external `Resource` thread pool is attached. |
| `use_attribute_filter` | bool | `false` | Build attribute inverted lists for filter expressions; see [Filtering and Hybrid Search](../advanced/filtered_search.md). |
| `resize_increase_count_bit` | int | `10` | `log2` of slot-growth batch size (`[1, 31]`; `10` grows in 1024-slot increments). |
| `use_residual` | bool | `false` | Legacy compatibility flag enabling `precise` code allocation; BruteForce never performs search-time reranking. |
| `precise_quantization_type` | string | `"fp32"` | Legacy precise-store quantizer key; unused by BruteForce linear scan. |
| `precise_io_type` | string | `"block_memory_io"` | Legacy precise-store IO backend key; unused by BruteForce linear scan. |
| `precise_file_path` | string | `"./default_file_path"` | Legacy precise-store file path key; unused by BruteForce linear scan. |

## Search parameters

Pass search options at the JSON root (for example `{"parallelism": 8}`), or nested under `"brute_force"` or `"hgraph"`. Pass `"{}"` when using defaults. For radius-bounded scans, see [Range Search](../scenarios/query_modes.md#range-search).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `parallelism` | int | `1` | Intra-query scan threads (`<= 0` clamps to `1`; requires an `Engine` thread-pool `Resource` or `thread_count > 1`). |
| `use_extra_info_filter` | bool | `false` | Evaluate query filter predicates against stored `extra_info` bytes (requires top-level `extra_info_size`); see [Extra Info](../advanced/extra_info.md). |
| `threshold` | float | unset | Root-level `KnnSearch` distance ceiling; results with `distance > threshold` are discarded. |
| `enable_reorder`, `factor`, `timeout_ms` | bool / float / int | `true` / `0.0` / unlimited | Accepted by the shared search parser for compatibility, but unused by the exhaustive linear scan. |

## How it works

![BruteForce overview](../figures/indexes/brute_force-overview.svg)

BruteForce stores vectors sequentially in a single flat array encoded with `base_quantization_type`. Uncompressed codecs (`fp32`, `fp16`, `bf16`) skip training and allow `Add` on an empty index, whereas trained quantizers calibrate once during `Build` or `Train` before encoding rows. At query time, SIMD distance kernels score every live vector passing optional ID, extra-info, or attribute filters and maintain a top-`k` heap (or radius filter for `RangeSearch`). When `parallelism > 1` and a thread pool is attached, the flat range is partitioned across worker threads and per-thread heaps are merged before returning exact results for the chosen codec.

## Constraints and pitfalls

- **Trained quantizers reduce feature availability and exactness**: selecting a trained quantizer (`sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `sq8_local`, `sq4_local`, `pq`, `pqfs`, `rabitq`, `saq`) introduces quantization error, sets `NEED_TRAIN` (disabling `Add` from empty before `Train` / `Build`), and disables `RangeSearch` and `CalcDistanceById`. Only `fp32`, `fp16`, and `bf16` preserve all three capabilities.
- **Deletion modes and attribute-filter exclusion**: BruteForce supports both `RemoveMode::MARK_REMOVE` (default tombstoning) and `RemoveMode::FORCE_REMOVE` (exclusive-lock swap-with-last physical compaction that releases trailing full `block_memory_io` blocks) without extra build flags. However, enabling `use_attribute_filter: true` disables `Remove` completely; rebuild to purge deleted attribute rows.
- **`GetRawVectorByIds` requirements**: available only when `base_quantization_type` is `"fp32"` and either `metric_type` is not `"cosine"` or `store_raw_vector: true` was set at creation time.
- **Half-precision distance by ID**: on `float16` and `bfloat16` indexes, call `CalcDistanceById` and `CalcDistancesById` through the `DatasetPtr` overload with matching 16-bit buffers rather than `const float*`.
- **Unsupported lifecycle operations**: BruteForce does not implement `UpdateId`, `ExportModel`, `Merge`, or `Tune`.
