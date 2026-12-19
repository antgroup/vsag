<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Index and Quantizer Selection Guide

Choose a VSAG index, quantizer, storage tier, and build/search configuration systematically from your vector modality, dataset scale, filter selectivity, and RAM budget. Default to [HGraph](../indexes/hgraph.md) (`"hgraph"`) with `sq8` traversal and `fp16` (or `fp32`) reorder for dense vectors, [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`) for sparse vectors, and [SIMQ](../indexes/simq.md) (`"simq"`) for multi-vector MaxSim retrieval.

| Item | Details |
| --- | --- |
| Recommended defaults | Dense: `"hgraph"` (`sq8` + `fp16` reorder); Sparse: `"sindi_v2"`; Multi-vector: `"simq"` |
| Languages | C++17+ (`include/vsag/vsag.h`) and Python 3.10+ (`pyvsag`; multi-vector and `Dataset::Paths` are C++-only) |
| Related | [Automated Tuning and Evaluation](autotune_and_eval.md), [Online Optimization and Diagnostics](diagnostics.md), [Production Runtime Integration](runtime_integration.md) |

## Index selection by workload

Select the index family first from your vector representation and query pattern:

| Workload and modality | Recommended index | Tier | Supported `dtype` / `metric_type` | Selection boundary |
| --- | --- | --- | --- | --- |
| Dense single-vector, low latency and high recall | [HGraph](../indexes/hgraph.md) (`"hgraph"`) | Tier 1 | `float32`, `float16`, `bfloat16`, `int8`; `l2`, `ip`, `cosine` | Default for thousands to hundreds of millions of vectors (`64`–`4096` dims) with online `Add` / `Remove` and disk reorder. |
| Dense single-vector, batch throughput or tight RAM at 100M+ scale | [IVF](../indexes/ivf.md) (`"ivf"`) | Tier 1 | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | Centroid-partitioned buckets avoid per-node graph edge RAM and parallelize cleanly across batch scans. |
| Dense tables starting small with uncertain growth | [LazyHGraph](../indexes/lazy_hgraph.md) (`"lazy_hgraph"`) | Tier 2 | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | Serves exact flat scans below `transition_threshold` and converts in place to `HGraph` once a table grows. |
| Dense small tables or exact recall baselines | [BruteForce](../indexes/brute_force.md) (`"brute_force"`) | Tier 2 | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | Exhaustive linear scan with zero index overhead and 100% recall on `fp32` (up to tens of thousands of rows). |
| Bit-packed binary vectors (binary descriptors or embeddings) | [HGraph](../indexes/hgraph.md) (`"hgraph"`) or [BruteForce](../indexes/brute_force.md) (`"brute_force"`) | Tier 2 | `binary`; `hamming` | Approximate graph search, or an exact scan for small collections and ground truth, over rows of `ceil(dim / 8)` bytes. |
| Sparse lexical or learned term-weight vectors (BM25, SPLADE, BGE-M3) | [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`) | Tier 1 | `sparse`; `ip` (`1 - inner_product`) | Term-first inverted index supporting both in-memory and disk-backed posting and rerank I/O. |
| Multi-vector token sets (ColBERT / MaxSim), production scale | [SIMQ](../indexes/simq.md) (`"simq"`) | Tier 1 | `float32`, `float16`; `ip` (C++ only) | Two-stage representative-graph token routing (`coarse_k`) plus MaxSim candidate reranking (`rerank_k`). |
| Multi-vector token sets, small corpora or exact ground truth | [WARP](../indexes/warp.md) (`"warp"`) | Tier 2 | `float32`, `float16`; `ip`, `l2` (C++ only) | Exhaustive parallel MaxSim scan over every document without graph routing loss. |
| Multi-tenant or hierarchical `/` path catalogs | [Pyramid](../indexes/pyramid.md) (`"pyramid"`) | Tier 2 | `float32`, `float16`, `bfloat16`, `int8`; `l2`, `ip`, `cosine` (C++ `Dataset::Paths`) | Builds dedicated sub-graphs per path prefix inside one shared vector store, avoiding low-selectivity cross-tenant hops. |

See [Dense Vector Search](../scenarios/dense_search.md), [Sparse Vector Search](../scenarios/sparse_search.md), [Multi-Vector Search](../scenarios/multi_vector_search.md), [Binary Vector Search](../scenarios/binary_vector_search.md), and [Multi-Tenant and Partitioned Search](../scenarios/multi_tenant_search.md) for runnable end-to-end examples.

### Dataset scale and write dynamics

Match your ingestion and update lifecycle to the index's mutation capabilities (see [Index Lifecycle and Updates](../scenarios/index_lifecycle.md)):

| Write pattern | Recommended API flow | Operational notes |
| --- | --- | --- |
| Static or periodic full-snapshot rebuilds | `Build(base)` -> `SetImmutable()` | Enables batch `"graph_type": "odescent"` on `hgraph` and `pyramid`, and drops mutation locks during concurrent reads. |
| Continuous streaming inserts and deletes | `Train(sample)` -> batched `Add` / `Remove` | Fit trained quantizers on `>= 512` representative vectors first. `hgraph` supports both `MARK_REMOVE` tombstones and `FORCE_REMOVE` slot reclamation. |
| Multi-shard horizontal partitioning | `Train(sample)` -> `ExportModel()` -> `Clone()` | Shares identical quantizer codebooks and `ivf` centroids across shards; `hgraph` and `ivf` also support `Merge`. |

## Filtering and tenant isolation

Always push predicates into VSAG traversal instead of post-filtering top-`k` results in application code. Choose the mechanism that matches your metadata shape and selectivity (pass rate):

| Predicate shape and selectivity | Mechanism | Supported indexes | Trade-offs and polarity contract |
| --- | --- | --- | --- |
| Fixed `/` tenant or catalog prefix (even `< 1%` global share) | [Pyramid](../indexes/pyramid.md) (`Dataset::Paths`) or per-tenant `HGraph` | `pyramid` (or separate `hgraph` instances) | Searches only the tenant's sub-graph; eliminates cross-tenant traversal waste and recall collapse. |
| Multi-field integer/string predicates (`AND`, `OR`, `IN`, ranges) | `Attribute Filter` (`"use_attribute_filter": true`) | `hgraph`, `ivf`, `brute_force` | Evaluates SQL-like expressions or pre-parsed `AstParse` ASTs over per-field inverted lists. |
| Per-query allowlist or dynamic selectivity hint | `vsag::Filter` subclass (`CheckValid`, `ValidRatio`) | All indexes (`KnnSearch` / `RangeSearch`) | **Allowlist polarity**: `CheckValid(id) == true` **keeps** `id`; `ValidRatio()` helps graph traversal adapt to low pass rates. |
| 32-bit deletion bitmap or inline ID blocklist | `vsag::Bitset` or `std::function<bool(int64_t)>` | All indexes (`KnnSearch` / `RangeSearch`) | **Blocklist polarity**: `Test(id) == true` or `callback(id) == true` **excludes** `id` (`Bitset` covers `0 <= id < 2^32`). |
| Fixed-width binary metadata per vector | [Extra Info](../advanced/extra_info.md) (`CheckValid(const char*)`) | `hgraph`, `lazy_hgraph`, `brute_force` | Evaluates custom fixed-size byte payloads inline during candidate visits. |

Check boolean polarity carefully when mixing C++ `Bitset` / callbacks (exclude on `true`) with `vsag::Filter` or the C API (keep on `true`); see [Filtering and Hybrid Search](../advanced/filtered_search.md).

## Memory budget and quantization decision tree

Every dense index encodes vectors with `base_quantization_type` for graph hops or bucket scans, and optionally rescores top candidates with `precise_quantization_type` when `use_reorder: true`.

![Quantization decision tree](../figures/quantization/quantization-overview.svg)

Pick your quantization layout by working down from your available vector RAM budget (excluding per-node graph edges, roughly `4 * max_degree` bytes per vector on `hgraph`):

| Vector RAM budget vs. FP32 | Quantization configuration | Vector bytes (`dim = D`) | Recall and latency trade-off |
| --- | --- | --- | --- |
| **1.0x** (Exact baseline) | `"base_quantization_type": "fp32"`, `"use_reorder": false` | `4 * D` in RAM | Zero quantization distortion; use for small tables, exact baselines, or strict recall targets. |
| **2.0x** (Near-lossless) | `"base_quantization_type": "fp16"` (or `"bf16"`), `"use_reorder": false` | `2 * D` in RAM | Halves vector RAM with no training step (`Train` is a no-op) and negligible recall loss; pick `bf16` for wide dynamic ranges. |
| **2.5x–4.0x** (Recommended default) | `"base_quantization_type": "sq8"` (or `"sq8_uniform"`), `"use_reorder": true` | `1 * D` base + `2 * D` (`fp16` RAM) or SSD `precise` | Fast 8-bit SIMD traversal (`sq8_uniform` excels on `l2`/`ip`); `fp16` in RAM yields `1.33x`–`2.7x` savings, or put `fp16`/`fp32` `precise` on `async_io` SSD for **4x** RAM savings. |
| **~4.0x in RAM** (No float copy) | [RaBitQ x+y Split](../quantization/rabitq_split.md) (`"rabitq"` base + `"rabitq"` precise, `3 + 5` bits, `"rabitq_bits_per_dim_query": 32`) | `1 * D` total in RAM (`3` filter + `5` supplement bits) | Traverses 3-bit codes and reranks top candidates with full 8-bit RaBitQ codes without storing an `fp16`/`fp32` copy. Add `"rabitq_use_fht": true` for fast rotation. |
| **8x–32x RAM savings** (SSD-tiered) | [RaBitQ](../quantization/rabitq.md) 1-bit in RAM + SSD reorder (`precise_io_type: "async_io"`, `build_by_base: true`) | `~0.125 * D` (+ metadata) in RAM; `2 * D`–`4 * D` on SSD | Fits hundred-million-vector collections in minimal RAM while recovering recall via batched SSD reranking; see [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md). |

### Specialized quantizers (Tier 2)

When Tier 1 options do not fit your compression or hardware envelope, consider these Tier 2 quantizers (full reference in [Quantization](../quantization/)):

- **[Product Quantization (`pq`)](../quantization/pq.md) and [PQ FastScan (`pqfs`)](../quantization/pqfs.md)**: Subspace codebook compression controlled by `base_pq_dim` (must divide `dim`); `pqfs` packs 4-bit codes for SIMD lookup-table scans on high-dimensional vectors.
- **[SAQ (`saq`)](../quantization/saq.md)**: PCA plus variance-aware segmented CAQ (`saq_avg_bits` in `1`–`8`, start with `4`) for higher low-bit accuracy at extra build-time encoding cost.
- **[SQ4 Uniform (`sq4_uniform`)](../quantization/sq_uniform.md)**: 4-bit uniform scalar codes (`0.5 * D` base bytes, optional `sq4_uniform_trunc_rate`) paired with `fp16` or `fp32` reranking (`2.5 * D` total with `fp16` in RAM).
- **[Transform Quantizer (`tq`)](../quantization/quantization_transform.md)**: Prepends orthogonal or dimensionality-reducing transforms (such as `"tq_chain": "pca,rom,rabitq"` or `"fht"`) to decorrelate anisotropic embeddings before quantization.

## Production build and search checklist

### Build-time checklist

1. **Lock `metric_type` and `dim` upfront**: `"l2"`, `"ip"`, `"cosine"`, and `"hamming"` cannot be changed without rebuilding the index.
2. **Size graph degree (`max_degree`) and beam width (`ef_construction`)**: On `hgraph` and `pyramid`, set `max_degree` to `16`–`32` for `64`–`256` dims or tight RAM, and `32`–`64` for `512+` dims or `> 0.98` recall targets. Set `ef_construction` to `200`–`500` (`ef_construction >= max_degree`); higher values improve graph quality at linear build-time cost.
3. **Size IVF partitions (`buckets_count`)**: On `ivf`, choose `buckets_count` around `sqrt(N)` to `4 * sqrt(N)` (for example `1024`–`4096` at 1M vectors, `8192`–`65536` at 10M–100M vectors), or use `"partition_strategy_type": "gno_imi"` above 100M vectors.
4. **Control build concurrency (`build_thread_count`)**: Call `vsag::Options::Instance().set_num_threads_building(n)` (`include/vsag/options.h`) or `with pyvsag.eval.num_threads_building(n):` **before** creating the index, and match `"build_thread_count"` in `hgraph` `index_param` (default `100`) or bind a host `ThreadPool` via `vsag::Resource` (see [Memory and resource management](runtime_integration.md#memory-and-resource-management)).

### Search-time checklist

1. **Sweep `ef_search` or `scan_buckets_count`**:
   - On `hgraph` and `pyramid`, enforce `ef_search >= k` (typically `max(k, 40)` to `10 * k`). Use [AutoTune](autotune_and_eval.md#autotune) to binary-search the smallest `ef_search` meeting your recall floor, and run `Index::Tune` on production query samples ([Online tuning](diagnostics.md#online-tuning)).
   - On `ivf`, sweep `scan_buckets_count` across `1%`–`5%` of `buckets_count` (`1 <= scan_buckets_count <= buckets_count`), adjusting `factor` when `use_reorder: true`.
2. **Batch offline and high-throughput queries**: Pass multi-vector query `Dataset` batches (`NumElements(Q)`) to `KnnSearch` / `SearchWithRequest` on `hgraph` and `ivf` (or 2D `(Q, dim)` / multi-row CSR arrays in `pyvsag`) to amortize dispatch overhead and improve cache locality.
3. **Isolate scratch query memory**: In high-concurrency C++ services, attach a thread-local arena `vsag::Allocator*` to `SearchRequest::search_allocator_` (`include/vsag/search_request.h`) via `Index::SearchWithRequest` (or `OpenSearchSession(query, allocator)`) to eliminate global heap lock contention; see [Per-search temporary allocator](runtime_integration.md#per-search-allocator).
4. **Freeze read-only snapshots**: Call `index->SetImmutable()` after building or loading read-only C++ `hgraph`, `pyramid`, `sindi_v2`, or `simq` indexes.

### Baseline production configuration

The snippets below configure the recommended Tier 1 dense baseline (`hgraph`, `sq8` traversal + `fp16` reorder, bounded build threads, and `SetImmutable()` in C++; see `examples/cpp/103_index_hgraph.cpp` and `examples/python/103_index_hgraph.py`).

#### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag
from pyvsag.eval import num_threads_building

dim, n = 128, 2000
rng = np.random.default_rng(42)
vectors = rng.random((n, dim), dtype=np.float32)
ids = np.arange(n, dtype=np.int64)

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": True,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300,
        "build_thread_count": 8,
    },
})

with num_threads_building(8):
    index = pyvsag.Index("hgraph", build_params)
    index.build(vectors=vectors, ids=ids, num_elements=n, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=vectors[0], k=10, parameters='{"hgraph": {"ef_search": 80}}'
)
```

#### C++17

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    vsag::Options::Instance().set_num_threads_building(8);

    constexpr int64_t kNumVectors = 2000;
    constexpr int64_t kDim = 128;
    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim, 0.1F);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "cosine",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 300,
            "build_thread_count": 8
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
    index->SetImmutable();

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/10, R"({"hgraph": {"ef_search": 80}})");
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }
    std::cout << "top-1 id=" << res.value()->GetIds()[0] << "\n";
    return 0;
}
```

## Next steps

- Benchmark recall, latency, and memory or sweep parameters automatically in [Automated Tuning and Evaluation](autotune_and_eval.md).
- Tune live instances with `Index::Tune` and inspect missed neighbors in [Online Optimization and Diagnostics](diagnostics.md).
- Bind custom allocators, thread pools, and block readers in [Production Runtime Integration](runtime_integration.md).
- Look up exhaustive per-index and per-quantizer schemas in [Indexes](../indexes/), [Quantization](../quantization/), and [Index Parameters](../resources/index_parameters.md).
