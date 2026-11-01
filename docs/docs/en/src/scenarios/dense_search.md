<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Dense Vector Search

Dense vector search retrieves nearest single-vector embeddings—such as text, image, or multimodal representations—under squared Euclidean (`l2`), inner-product (`ip`), or cosine (`cosine`) distance. Start with [HGraph](../indexes/hgraph.md) for general low-latency retrieval, or select [IVF](../indexes/ivf.md), [LazyHGraph](../indexes/lazy_hgraph.md), or [BruteForce](../indexes/brute_force.md) when collection scale, RAM budget, or table growth pattern calls for a different layout.

| At a glance | Details |
| --- | --- |
| Recommended default | [HGraph](../indexes/hgraph.md) (`"hgraph"`) with `sq8` traversal and `fp16` or `fp32` reorder |
| Alternatives | [IVF](../indexes/ivf.md) (`"ivf"`), [LazyHGraph](../indexes/lazy_hgraph.md) (`"lazy_hgraph"`), [BruteForce](../indexes/brute_force.md) (`"brute_force"`) |
| Supported `dtype` | `float32`, `float16`, `bfloat16`, `int8` (`int8` on C++ / C API `hgraph` only) |
| Metrics | `l2` (squared L2), `ip` (`1 - dot`), `cosine` (`1 - cosine_similarity`) |
| Languages | C++17+ (`include/vsag/vsag.h`) and Python 3.10+ (`pyvsag`) |

## Choosing a dense index

| Index | Tier | Supported `dtype` | Architecture and trade-offs | Best when |
| --- | --- | --- | --- | --- |
| [HGraph](../indexes/hgraph.md) (`"hgraph"`) | Tier 1 | `float32`, `float16`, `bfloat16`, `int8` | Hierarchical proximity graph with quantized traversal, precise reranking, and online `Add` / `Remove`. | You want low single-query latency and high recall across thousands to hundreds of millions of vectors. |
| [IVF](../indexes/ivf.md) (`"ivf"`) | Tier 1 | `float32`, `float16`, `bfloat16` | Centroid-partitioned buckets scanned sequentially without per-node graph edge memory. | You run high-throughput batch workloads or tight-RAM deployments at hundred-million-plus scale. |
| [LazyHGraph](../indexes/lazy_hgraph.md) (`"lazy_hgraph"`) | Tier 2 | `float32`, `float16`, `bfloat16` | Starts as an exact flat store and converts in place to `HGraph` at `transition_threshold`. | Collections start small and only growing ones should pay graph construction cost. |
| [BruteForce](../indexes/brute_force.md) (`"brute_force"`) | Tier 2 | `float32`, `float16`, `bfloat16` | Exhaustive linear scan with zero index structure overhead; 100% recall with `fp32`. | You compute recall ground truth or serve tiny tables (up to tens of thousands of rows) requiring exact results. |

If every query scopes strictly to a tenant or hierarchical catalog prefix (such as `"tenant_a/region_us"`), use [Pyramid](../indexes/pyramid.md) instead; see [Multi-Tenant and Partitioned Search](multi_tenant_search.md).

## General-purpose graph search (HGraph)

For production serving, pair `"base_quantization_type": "sq8"` (1 byte per dimension during graph hops) with `"use_reorder": true` and `"precise_quantization_type": "fp16"` (or `"fp32"`) so top candidates are rescored at higher precision before returning `k` results.

### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 2000
rng = np.random.default_rng(42)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)
query = rng.random(dim, dtype=np.float32)

build_params = json.dumps({
    "dtype": "float32", "metric_type": "cosine", "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8", "use_reorder": True,
        "precise_quantization_type": "fp16", "max_degree": 32, "ef_construction": 200,
    },
})
index = pyvsag.Index("hgraph", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=query, k=10, parameters='{"hgraph": {"ef_search": 100}}'
)
print(hit_ids[:3], hit_dists[:3])
```

### C++17

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    vsag::init();

    constexpr int64_t kNumVectors = 2000;
    constexpr int64_t kDim = 128;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);

    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
    }
    for (float& v : vectors) {
        v = dist(rng);
    }

    const std::string build_params = R"({
        "dtype": "float32", "metric_type": "cosine", "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8", "use_reorder": true,
            "precise_quantization_type": "fp16", "max_degree": 32, "ef_construction": 200
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/10, R"({"hgraph": {"ef_search": 100}})");
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }
    std::cout << "top-1 id=" << res.value()->GetIds()[0]
              << " dist=" << res.value()->GetDistances()[0] << "\n";
    return 0;
}
```

See `examples/cpp/103_index_hgraph.cpp` and `examples/python/103_index_hgraph.py` for complete scripts.

## Large-scale partitioned search (IVF)

[IVF](../indexes/ivf.md) clusters vectors into `buckets_count` inverted lists (a common starting range is `sqrt(N)` to `4 * sqrt(N)`) using `ivf_train_type` (`"kmeans"` by default, or `"e_means"`, `"kmedoids"`, `"balanced_kmeans"`, `"random"`). For hundred-million-scale corpora, setting `"partition_strategy_type": "gno_imi"` replaces single-level centroids with a two-level product partition (`first_order_buckets_count` x `second_order_buckets_count`; see `examples/cpp/108_index_gno_imi.cpp`). At query time, tune recall and throughput with `"scan_buckets_count"` (probed buckets) and `"factor"` (coarse candidate multiplier before reranking).

### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 4000
rng = np.random.default_rng(7)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

ivf_params = json.dumps({
    "dtype": "float32", "metric_type": "l2", "dim": dim,
    "index_param": {
        "partition_strategy_type": "ivf", "ivf_train_type": "kmeans", "buckets_count": 64,
        "base_quantization_type": "sq8", "use_reorder": True, "precise_quantization_type": "fp16",
    },
})
index = pyvsag.Index("ivf", ivf_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=vectors[0], k=10, parameters='{"ivf": {"scan_buckets_count": 12, "factor": 2.0}}'
)
```

### C++17

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kNumVectors = 4000;
    constexpr int64_t kDim = 128;
    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim, 0.1F);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
        vectors[i * kDim] = static_cast<float>(i) * 0.001F;
    }

    const std::string ivf_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 128,
        "index_param": {
            "partition_strategy_type": "ivf", "ivf_train_type": "kmeans", "buckets_count": 64,
            "base_quantization_type": "sq8", "use_reorder": true, "precise_quantization_type": "fp16"
        }
    })";
    auto index = vsag::Factory::CreateIndex("ivf", ivf_params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base).value();

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(
        query, /*k=*/10, R"({"ivf": {"scan_buckets_count": 12, "factor": 2.0}})").value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

See `examples/cpp/106_index_ivf.cpp` and `examples/python/106_index_ivf.py` for runnable examples.

## Small-to-growing collections (LazyHGraph)

[LazyHGraph](../indexes/lazy_hgraph.md) configures a top-level `"lazy_hgraph"` object containing `"transition_threshold"` and nested `"hgraph"` build parameters. Incremental `Add` calls stay in an exact flat store while `GetNumElements() < transition_threshold` and build the configured HGraph automatically once total elements reach the threshold. Queries use `"hgraph"` search parameters across both phases (`ef_search` is ignored before transition and required afterward; see `examples/cpp/111_index_lazy_hgraph.cpp`):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kDim = 128;

    const std::string params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 128,
        "lazy_hgraph": {
            "transition_threshold": 500,
            "hgraph": {
                "base_quantization_type": "sq8", "use_reorder": true,
                "precise_quantization_type": "fp16", "max_degree": 32, "ef_construction": 200
            }
        }
    })";
    auto index = vsag::Factory::CreateIndex("lazy_hgraph", params).value();

    auto make_batch = [&](int64_t start_id, int64_t count,
                          std::vector<int64_t>& ids, std::vector<float>& vecs) {
        ids.resize(count);
        vecs.assign(count * kDim, 0.2F);
        for (int64_t i = 0; i < count; ++i) {
            ids[i] = start_id + i;
            vecs[i * kDim] = static_cast<float>(start_id + i) * 0.01F;
        }
        return vsag::Dataset::Make()
            ->NumElements(count)->Dim(kDim)->Ids(ids.data())
            ->Float32Vectors(vecs.data())->Owner(false);
    };

    std::vector<int64_t> ids_a, ids_b;
    std::vector<float> vecs_a, vecs_b;
    index->Add(make_batch(0, 100, ids_a, vecs_a)).value();    // exact flat phase (100 < 500)
    index->Add(make_batch(100, 450, ids_b, vecs_b)).value();  // transitions to HGraph (550 >= 500)

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)->Dim(kDim)->Float32Vectors(vecs_a.data())->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/5, R"({"hgraph": {"ef_search": 100}})").value();
    std::cout << "elements=" << index->GetNumElements()
              << " top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

## Memory vs. recall recipes

Vector-code sizes below are relative to raw `fp32` (`4 * dim` bytes per vector, excluding graph edges or bucket headers). See [Quantization](../quantization/) for per-codec details.

| Target code budget | `index_param` recipe | Trade-off summary |
| --- | --- | --- |
| ~2x smaller (`2 * dim` B) | `"base_quantization_type": "fp16"`, `"use_reorder": false` | No quantizer training; near-FP32 recall with half the vector-code RAM ([Half-Precision](../quantization/fp16_bf16.md)). |
| ~2.5x–4x smaller traversal (`1 * dim` B base) | `"base_quantization_type": "sq8"`, `"use_reorder": true`, `"precise_quantization_type": "fp16"` (in RAM or on `async_io` disk) | Default latency-recall balance; move `precise_io_type` to disk to keep RAM near ~4x compression ([Scalar Quantization](../quantization/sq.md)). |
| ~4x smaller without FP16/FP32 reorder store | `"base_quantization_type": "rabitq"`, `"precise_quantization_type": "rabitq"`, `"use_reorder": true`, `"rabitq_bits_per_dim_base": 3`, `"rabitq_bits_per_dim_precise": 5` | Traverses 3-bit filter codes and reranks with 5-bit supplements (~`1 * dim` code bytes total; see [RaBitQ x+y Split](../quantization/rabitq_split.md)). |
| Up to ~32x smaller base RAM (`ceil(dim / 8)` B base) | `"base_quantization_type": "rabitq"`, `"rabitq_bits_per_dim_base": 1`, `"rabitq_use_fht": true`, `"use_reorder": true`, `"precise_quantization_type": "fp16"` | Smallest in-memory traversal footprint; requires reorder (often disk-backed via `async_io`) to recover top-`k` accuracy ([RaBitQ](../quantization/rabitq.md)). |

## Constraints and pitfalls

- **Keep `ef_search >= k` and set `scan_buckets_count`**: `hgraph` (and `lazy_hgraph` once transitioned) requires `ef_search` under `"hgraph"` and needs `ef_search >= k`. `ivf` requires `"scan_buckets_count"` under `"ivf"`.
- **Do not confuse input `dtype` with `base_quantization_type`**: `dtype` fixes the caller buffer format (`Float32Vectors`, `Float16Vectors` with packed FP16/BF16 `uint16_t` bits, or `Int8Vectors` on C++ `hgraph`). Setting `"base_quantization_type": "fp16"` on a `"dtype": "float32"` index still requires `float32` buffers at build and query time.
- **Account for `ip` and `cosine` distance conventions**: Results sort in ascending distance order. `cosine` normalizes vectors internally (`1 - cosine_similarity`), whereas `ip` does not normalize and returns `1 - dot(q, x)`, producing negative distances whenever `dot(q, x) > 1`.
- **Nest `LazyHGraph` graph keys inside `"hgraph"`**: Top-level HGraph keys such as `max_degree` outside `"lazy_hgraph": {"hgraph": {...}}` are ignored. Persist `lazy_hgraph` indexes with `Serialize` / `Deserialize` (`save` / `load` in `pyvsag`), as `SerializeStreaming` and `Index::Load` are not supported on `lazy_hgraph`.
- **Pass `Owner(false)` when borrowing `std::vector` memory**: `Dataset::Make()` defaults to `Owner(true)` and calls `delete[]` on destruction.

## Next steps

- [Filtering and Hybrid Search](../advanced/filtered_search.md) — evaluate ID bitsets, callbacks, or attribute predicates during traversal.
- [Query Modes: Range, Iterator, and ID Distance](query_modes.md) — run radius cutoffs, paginated streaming, or targeted ID scoring.
- [Disk-Backed and Low-Memory Search](disk_search.md) — offload precise reorder or supplement codes to SSD via `async_io`.
