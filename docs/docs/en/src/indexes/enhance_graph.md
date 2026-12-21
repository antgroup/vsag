<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp
-->

# Graph Enhancement (Experimental)

Conjugate graph enhancement is an `[Experimental]` C++ recall-patching mechanism for [HGraph](hgraph.md) (`"hgraph"`). When built with `"use_conjugate_graph": true`, HGraph records lightweight shortcut edges from local search optima to true nearest neighbors via online `Feedback` or offline `Pretrain`, improving tail recall on hard queries without rebuilding the base graph.

> [!NOTE]
> **`[Experimental]` (Tier 3)** — Before enabling the conjugate graph, try standard Tier 1 recall levers first: increase `ef_search` or `ef_construction`, enable `use_reorder: true` with `fp16` / `fp32` precise codes, or use `Index::Tune` (see [Diagnostics and Online Tuning](../tuning/diagnostics.md#online-tuning)).

| Capability | Value |
| --- | --- |
| Host index factory | `"hgraph"` with `"use_conjugate_graph": true` in `index_param` |
| Tier / Status | Tier 3 — `[Experimental]` |
| Public C++ APIs | `Index::Feedback(...)` and `Index::Pretrain(...)` (`include/vsag/index.h`) |
| Supported `dtype` | All HGraph `dtype` values for `Feedback`; `float32` only for `Pretrain` |
| Search toggle | `"use_conjugate_graph_search"` in `"hgraph"` search JSON (default `true` when built enabled) |
| Persistence | Serialized and restored automatically with HGraph snapshots |
| Runnable example | `examples/cpp/304_feature_enhance_graph.cpp` |

## When to choose

- **Evaluate conjugate graph enhancement** for C++ online services with skewed clusters or outlier vectors where P99 recall lags despite tuned `ef_search`, and hard queries (or representative `float32` base IDs) can be fed back incrementally.
- **Stay on standard [HGraph](hgraph.md)** (`use_conjugate_graph: false`) when uniform `ef_search` tuning or two-stage quantized reranking (`use_reorder: true`) already meets your recall target.
- **Combine with `Index::Tune`** when optimizing both routing quality (conjugate graph) and CPU prefetch latency ([Online tuning](../tuning/diagnostics.md#online-tuning)).

## Quick start

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t dim = 32;
    constexpr int64_t num_vectors = 128;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.1F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        vectors[i * dim] = static_cast<float>(i);
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 100,
            "use_conjugate_graph": true
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(num_vectors)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    index->Build(base).value();

    const std::string train_search =
        R"({"hgraph": {"ef_search": 16, "use_conjugate_graph_search": false}})";
    auto pretrained_edges = index->Pretrain({0, 1, 2}, /*k=*/5, train_search).value();

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto feedback_edges =
        index->Feedback(query, /*k=*/5, train_search, /*global_optimum_tag_id=*/0).value();

    const std::string enhanced_search =
        R"({"hgraph": {"ef_search": 16, "use_conjugate_graph_search": true}})";
    auto res = index->KnnSearch(query, /*k=*/5, enhanced_search).value();
    std::cout << "edges=" << (pretrained_edges + feedback_edges)
              << " top-1=" << res->GetIds()[0] << "\n";
    return 0;
}
```

## Parameters and C++ APIs

### Build and search JSON parameters

| Parameter | Location | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `use_conjugate_graph` | `index_param` (build) | bool | `false` | Allocate and persist the auxiliary conjugate graph alongside HGraph. |
| `use_conjugate_graph_search` | `"hgraph"` (search) | bool | `true` | Expand final KNN results through conjugate edges when built with `use_conjugate_graph: true`. |

### `vsag::Index` enhancement methods

| Method | Return type | Behavior |
| --- | --- | --- |
| `Feedback(query, k, parameters, global_optimum_tag_id)` | `tl::expected<uint32_t, Error>` | Runs `KnnSearch(query, k, parameters)` and links returned local optima to `global_optimum_tag_id` (computes exact top-1 if omitted). |
| `Pretrain(base_tag_ids, k, parameters)` | `tl::expected<uint32_t, Error>` | Synthesizes interpolated `float32` queries between each listed base ID and its neighbors, feeding missed top-`k` routes into `Feedback`. |

Both methods return the number of newly inserted conjugate edges (`0` when all edges already exist).

## How it works

Hard queries get trapped in local minima when the sparse NSW graph lacks a direct bridge across low-density regions to the true nearest neighbor. During `Feedback`, HGraph runs a standard `KnnSearch` and records directed conjugate links from each returned local result label to the known global optimum label in a compact side table. Offline `Pretrain` automates this process on `float32` indexes by generating synthetic queries interpolated between selected base vectors and their graph neighbors. At query time, when `use_conjugate_graph_search: true` is active, HGraph finishes normal beam traversal and inspects the conjugate neighbors of the top candidates at minimal memory and latency cost.

## Constraints and pitfalls

- **Must be enabled at creation**: calling `Feedback` or `Pretrain` on an index created with `use_conjugate_graph: false` returns `ErrorType::UNSUPPORTED_INDEX_OPERATION`.
- **No boolean `KnnSearch` overload**: toggle search enhancement exclusively through `"use_conjugate_graph_search"` inside the `"hgraph"` search JSON string.
- **`Pretrain` requires `dtype: "float32"`**: `Pretrain` rejects `float16`, `bfloat16`, `int8`, and `binary` HGraph indexes with `INVALID_ARGUMENT`, whereas `Feedback` accepts any HGraph `dtype`.
- **Label updates and persistence**: conjugate edges are keyed by external IDs, updated automatically by `UpdateId(old_id, new_id)`, and saved/restored together with the HGraph index snapshot.
