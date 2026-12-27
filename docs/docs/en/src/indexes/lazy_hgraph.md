<!-- vsag-doc
tier: 2
category: index
status: specialized
languages: cpp, python
-->

# LazyHGraph

LazyHGraph is an adaptive dense-vector index that starts as an exact flat store and converts in place to [HGraph](hgraph.md) once the collection reaches `transition_threshold`. It keeps tiny tables exact without paying graph construction overhead until growth justifies approximate graph routing.

| Capability | Value |
| --- | --- |
| Factory name | `"lazy_hgraph"` |
| Tier / Status | Tier 2 — Specialized |
| Supported `dtype` | `float32`, `float16`, `bfloat16` |
| Supported `metric_type` | `l2`, `ip`, `cosine` |
| Base quantizers | Flat phase: exact storage matching `dtype`; Graph phase: all [HGraph](hgraph.md) quantizers |
| Operations | `Build`, `Add`, `Remove`, `UpdateVector`, `UpdateExtraInfo`, `KnnSearch`, `RangeSearch`, `CalcDistanceById`, `Clone` |
| Persistence | `Serialize` / `Deserialize` (`pyvsag` `save` / `load`); `SerializeStreaming` / `Index::Load` unsupported |

## When to choose

- **Choose LazyHGraph** for multi-table workloads where many dense floating-point tables start with dozens or hundreds of rows and only a subset grows past `transition_threshold`.
- **Choose [HGraph](hgraph.md)** directly when initial collections already exceed a few thousand vectors, or when you need `dtype: "int8"`, `SerializeStreaming` / `Index::Load`, `Merge`, or `use_attribute_filter`.
- **Choose [BruteForce](brute_force.md)** when a collection stays permanently small or requires 100% exact recall regardless of size.

## Quick start

Queries use the `"hgraph"` search parameter object across both phases. Always supply `ef_search` so search calls keep working without code changes after the index transitions from flat scan to HGraph.

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t batch_size = 600;
    std::vector<int64_t> ids_a(batch_size);
    std::vector<int64_t> ids_b(batch_size);
    std::vector<float> vectors(batch_size * dim, 0.2F);
    for (int64_t i = 0; i < batch_size; ++i) {
        ids_a[i] = i;
        ids_b[i] = batch_size + i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "lazy_hgraph": {
            "transition_threshold": 1000,
            "hgraph": {
                "base_quantization_type": "sq8",
                "use_reorder": true,
                "precise_quantization_type": "fp16",
                "max_degree": 32,
                "ef_construction": 200,
                "build_thread_count": 4
            }
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("lazy_hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    // 600 vectors < 1000: stays in the exact flat phase.
    auto batch1 = vsag::Dataset::Make();
    batch1->NumElements(batch_size)->Dim(dim)->Ids(ids_a.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto res = index->Add(batch1); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    // 1200 vectors >= 1000: automatically promotes in place to HGraph.
    auto batch2 = vsag::Dataset::Make();
    batch2->NumElements(batch_size)->Dim(dim)->Ids(ids_b.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto res = index->Add(batch2); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, /*topk=*/10, R"({"hgraph": {"ef_search": 100}})").value();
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
rng = np.random.default_rng(42)
batch_a = rng.random((600, dim), dtype=np.float32)
batch_b = rng.random((600, dim), dtype=np.float32)

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "lazy_hgraph": {
        "transition_threshold": 1000,
        "hgraph": {
            "base_quantization_type": "sq8",
            "use_reorder": True,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 200,
        },
    },
})

index = pyvsag.Index("lazy_hgraph", build_params)
index.add(vectors=batch_a, ids=np.arange(0, 600, dtype=np.int64), num_elements=600, dim=dim)
index.add(vectors=batch_b, ids=np.arange(600, 1200, dtype=np.int64), num_elements=600, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=batch_a[0],
    k=10,
    parameters=json.dumps({"hgraph": {"ef_search": 100}}),
)
print(hit_ids, hit_dists)
```

### Runnable examples

- Flat-to-graph promotion workflow: `examples/cpp/111_index_lazy_hgraph.cpp`.
- Per-vector `extra_info` filtering across flat and graph phases: `examples/cpp/324_feature_lazy_hgraph_extra_info.cpp`.

## Build parameters

Place LazyHGraph options inside a top-level `"lazy_hgraph"` object (or `"index_param"` for generic factory compatibility; when both are present, `"lazy_hgraph"` takes precedence). Common fields (`dtype`, `metric_type`, `dim`, and optional `extra_info_size`) stay at the root level.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `transition_threshold` | uint64 | `1000` | Positive live-vector count (`>= 1`) at which the index promotes from flat storage to HGraph. |
| `hgraph` | object | `{}` | Target [HGraph build parameters](hgraph.md#build-parameters) applied upon transition (`precise_io_type: "user_defined_io"` is unsupported). |

- **Fixed flat-phase storage**: the flat phase selects exact storage automatically from `dtype` (`float32`, `float16`, or `bfloat16`; half-precision `cosine` retains unrounded values so graph promotion replays clean vectors). Keys named `brute_force`, `bruteforce`, `flat`, `flat_quantization_type`, or `flat_base_quantization_type` are rejected.
- **Nest all HGraph keys inside `"hgraph"`**: HGraph settings placed directly under `"lazy_hgraph"` (such as `"max_degree"`) are ignored by the wrapper, except `"precise_io_type": "user_defined_io"`, which is rejected at both levels.

## Search parameters

Pass runtime options inside `"hgraph"` (plus an optional root-level `"threshold"` distance ceiling for `KnnSearch`), matching [HGraph search parameters](hgraph.md#search-parameters):

```json
{"hgraph": {"ef_search": 100, "parallelism": 2}}
```

| Phase | Active condition | Consumed search keys |
| --- | --- | --- |
| Flat phase | Before promotion (`GetNumElements() < transition_threshold`) | Exact linear scan; consumes `parallelism`, `use_extra_info_filter`, and root `threshold`. `ef_search` is optional and ignored; `enable_reorder`, `factor`, and `timeout_ms` are accepted as no-ops. |
| Graph phase | At or after promotion (`GetNumElements() >= transition_threshold`) | Approximate HGraph traversal; `ef_search` is mandatory and all [HGraph search parameters](hgraph.md#search-parameters) take effect. |

## How it works

Before reaching `transition_threshold`, LazyHGraph holds vectors in an internal flat store at input precision and answers `KnnSearch` and `RangeSearch` by exhaustive linear scan without graph memory overhead. If `Build` receives at least `transition_threshold` vectors, LazyHGraph constructs the configured HGraph directly and skips the flat phase. Otherwise, incremental `Add` calls append to the flat store until the live element count reaches `transition_threshold`, triggering a one-way in-place HGraph build over all stored vectors and `extra_info` records. Once promoted, the index stays in the graph phase permanently even if subsequent `Remove` calls drop the count below `transition_threshold`.

## Constraints and pitfalls

- **Always pass `ef_search` in `"hgraph"`**: although the flat phase does not require `ef_search`, omitting it causes queries to fail as soon as an `Add` call promotes the index to HGraph.
- **Phase-dependent deletion behavior**: flat-phase `Remove` always performs physical removal (even when `RemoveMode::MARK_REMOVE` is requested) so graph promotion starts without tombstones. After promotion, standard [HGraph deletion rules](hgraph.md#constraints-and-pitfalls) (`support_remove` and `support_force_remove`) apply.
- **Footer serialization only**: LazyHGraph supports `Serialize` / `Deserialize` (and `save` / `load` in `pyvsag`), preserving the active phase (`flat` or `graph`), but does not support `SerializeStreaming` or `Index::Load`; see [Persistence and Loading](../scenarios/persistence.md).
- **Half-precision distance by ID**: on `float16` and `bfloat16` indexes, `CalcDistanceById` and `CalcDistancesById` require the `DatasetPtr` overload with matching 16-bit buffers (`Float16Vectors`) rather than `const float*`.
- **Unsupported HGraph features on the wrapper**: `dtype: "int8"`, `precise_io_type: "user_defined_io"`, `use_attribute_filter`, `Merge`, and `Tune` are not available on `"lazy_hgraph"`; use [HGraph](hgraph.md) directly when you need them. Fixed-width [Extra Info](../advanced/extra_info.md) (`extra_info_size` > 0) works across both phases.
