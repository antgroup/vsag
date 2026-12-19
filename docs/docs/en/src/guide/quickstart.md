<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 5-Minute Quickstart

Build a dense vector index, run a k-nearest neighbor search, and save and reload the index from disk in under five minutes. Start with `hgraph` and 8-bit scalar quantization (`sq8`), the default configuration for in-memory dense retrieval.

| Item | Details |
| --- | --- |
| Recommended index | `hgraph` with `sq8` or `fp16` base quantization |
| Languages | C++17+ and Python 3.10+ via `pyvsag` |
| Prerequisites | VSAG installed — see [Installation](installation.md) |

## Minimal working example

### Python (`pyvsag`)

```python
import numpy as np
import pyvsag

dim = 128
num_elements = 1000
k = 5

rng = np.random.default_rng(47)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)
query = rng.random(dim, dtype=np.float32)

build_params = """
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "ef_construction": 200,
        "use_reorder": true,
        "precise_quantization_type": "fp32"
    }
}
"""
search_params = '{"hgraph": {"ef_search": 100}}'

index = pyvsag.Index("hgraph", build_params)
failed_ids = index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)
assert failed_ids == []

neighbor_ids, distances = index.knn_search(vector=query, k=k, parameters=search_params)
for neighbor_id, dist in zip(neighbor_ids, distances):
    print(f"id={neighbor_id} distance={dist:.6f}")

index.save("hgraph.index")

reloaded = pyvsag.Index("hgraph", build_params)
reloaded.load("hgraph.index")
reloaded_ids, reloaded_dists = reloaded.knn_search(
    vector=query, k=k, parameters=search_params
)
assert np.array_equal(neighbor_ids, reloaded_ids)
```

`pyvsag.Index` and `knn_search` accept either a JSON `str` or a Python `dict`; passing a pre-encoded JSON string skips per-query serialization in tight loops. See `examples/python/103_index_hgraph.py` for another standalone script.

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int
main() {
    vsag::init();

    constexpr int64_t num_vectors = 1000;
    constexpr int64_t dim = 128;
    constexpr int64_t k = 5;

    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);

    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim);
    std::vector<float> query_vector(dim);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }
    for (float& v : vectors) {
        v = dist(rng);
    }
    for (float& v : query_vector) {
        v = dist(rng);
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 32,
            "ef_construction": 200,
            "use_reorder": true,
            "precise_quantization_type": "fp32"
        }
    })";
    const std::string search_params = R"({"hgraph": {"ef_search": 100}})";

    auto created = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!created.has_value()) {
        std::cerr << "CreateIndex failed: " << created.error().message << "\n";
        return 1;
    }
    auto index = created.value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(num_vectors)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << "Build failed: " << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(query_vector.data())
                     ->Owner(false);
    auto searched = index->KnnSearch(query, k, search_params);
    if (!searched.has_value()) {
        std::cerr << "KnnSearch failed: " << searched.error().message << "\n";
        return 1;
    }
    auto result = searched.value();
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        std::cout << "id=" << result->GetIds()[i]
                  << " distance=" << result->GetDistances()[i] << "\n";
    }

    {
        std::ofstream out("hgraph.streaming", std::ios::binary);
        if (auto saved = index->SerializeStreaming(out); !saved.has_value()) {
            std::cerr << "SerializeStreaming failed: " << saved.error().message << "\n";
            return 1;
        }
    }

    std::ifstream in("hgraph.streaming", std::ios::binary);
    auto loaded = vsag::Index::Load(in);
    if (!loaded.has_value()) {
        std::cerr << "Load failed: " << loaded.error().message << "\n";
        return 1;
    }
    auto reloaded_search = loaded.value()->KnnSearch(query, k, search_params);
    if (!reloaded_search.has_value()) {
        std::cerr << "Reloaded KnnSearch failed: " << reloaded_search.error().message << "\n";
        return 1;
    }
    return 0;
}
```

Compile client programs with C++17 or newer (`-std=c++17`) and link against `libvsag`. See `examples/cpp/103_index_hgraph.cpp` and `examples/cpp/403_persistent_streaming_load.cpp` for runnable samples.

## Key concepts in the example

### JSON parameter envelope

`vsag::Factory::CreateIndex(name, build_params)` and `pyvsag.Index(name, build_params)` share the same JSON schema:

| Field | Accepted values | Purpose |
| --- | --- | --- |
| `dim` | Positive integer | Vector dimension; fixed at creation (optional only for `sparse` indexes). |
| `dtype` | `"float32"`, `"float16"`, `"bfloat16"`, `"int8"`, `"sparse"`, `"binary"` | Input vector representation passed to build and search calls. `"binary"` takes bit-packed rows and counts `dim` in bits; see [Binary Vectors](../scenarios/binary_vector_search.md). |
| `metric_type` | `"l2"`, `"ip"`, `"cosine"`, `"hamming"` | Distance metric; fixed for the lifetime of the index. `"hamming"` and `dtype: "binary"` require each other. |
| `index_param` | JSON object | Index-specific build settings such as `base_quantization_type` and `max_degree`. |

At query time, nest index-specific search settings under the index name, such as `{"hgraph": {"ef_search": 100}}`. You can also include an optional top-level `"threshold"` number (for example, `{"threshold": 4.0, "hgraph": {"ef_search": 100}}`) to discard neighbors with `distance > threshold`. For other index types (`ivf`, `sindi_v2`, `simq`, `pyramid`, `brute_force`), see [Indexes](../indexes/) and [Index Parameters](../resources/index_parameters.md).

### Dataset ownership (`Owner`)

`vsag::Dataset::Make()` (declared in `include/vsag/dataset.h`) wraps raw vector and ID pointers without copying the underlying arrays:

- `Owner(false)` borrows caller-owned buffers. Your `std::vector` or heap allocation must stay alive until the VSAG call returns, and `Dataset` never frees it.
- `Owner(true)` (the default when `Owner` is omitted) transfers ownership to `Dataset`, which releases buffers on destruction with `delete[]` or `allocator->Deallocate` when `Owner(true, allocator)` is used.
- Every `DatasetPtr` returned by `KnnSearch` or `RangeSearch` already owns its result buffers (`Owner(true)`) and frees them automatically when the `DatasetPtr` goes out of scope.

### Result layout and distance ordering

`GetIds()` and `GetDistances()` (or the `(ids, distances)` tuple in `pyvsag`) contain up to `k` neighbors sorted from smallest distance to largest:

- `l2` returns squared Euclidean distance (`L2Sqr`, in `[0, +inf)`).
- `ip` returns `1 - dot(q, x)` (values can be negative when `dot(q, x) > 1`).
- `cosine` returns `1 - cosine_similarity(q, x)`.
- `hamming` returns the number of differing bits between two [binary vectors](../scenarios/binary_vector_search.md).

See [Metric Semantics](core_concepts.md#metric-semantics) for metric details. For a single query (`NumElements(1)`), `result->GetNumElements()` is `1` and `result->GetDim()` reports the actual neighbor count (`<= k` when the index, filter, or `threshold` matches fewer items). Indexes that report `SUPPORT_BATCH_SEARCH` via `Index::CheckFeature` (`hgraph` and `ivf`) also accept batched queries (`NumElements(num_queries)`), returning a row-major `GetNumElements() x GetDim()` matrix where `hgraph` pads unfilled slots with `id = -1` and `+infinity`.

### Error handling

C++ factory and index operations (`include/vsag/index.h` and `include/vsag/errors.h`) return `tl::expected<T, vsag::Error>`. Check `has_value()` before calling `value()`; on failure, inspect `error().type` (`vsag::ErrorType`) and `error().message`. `Build` and `Add` return `tl::expected<std::vector<int64_t>, vsag::Error>`, where the vector lists any rejected IDs (empty when all vectors succeeded). In `pyvsag`, wrong array `dtype`, shape, or contiguity raises `ValueError`, invalid parameter types raise `TypeError`, file I/O failures in `save` or `load` raise `OSError`, and native library errors raise `RuntimeError`.

## Common pitfalls

- **Keep `ef_search >= k`**: In `hgraph`, `ef_search` sets the search candidate queue size and must be at least `k`.
- **Match `dim` and `dtype` across build and query**: Passing vectors whose length differs from `dim` fails with `DIMENSION_NOT_EQUAL` (or `ValueError` in Python). In `pyvsag`, dense vectors must be C-contiguous arrays matching `dtype` (`np.float32` for `"float32"`), and `ids` must be 1D `int64`.
- **Pass `Owner(false)` for `std::vector` or stack pointers**: `Dataset::Make()` defaults to `Owner(true)`. Wrapping `vec.data()` without `->Owner(false)` causes an invalid `delete[]` when the `DatasetPtr` is destroyed.
- **Do not mix metrics or serialization formats**: `metric_type` is immutable after index creation. Likewise, load `SerializeStreaming` files with `Index::Load` (or `DeserializeStreaming`), and load `Serialize` outputs with `Deserialize`.

## Next steps

- [HGraph](../indexes/hgraph.md) — tune graph degree, quantization, and disk-backed precise reranking.
- [Filtering and Hybrid Search](../advanced/filtered_search.md) — restrict candidates during traversal with ID bitsets, callbacks, or attribute expressions.
- [Quantization](../quantization/) — compare `fp32`, `fp16`, `sq8`, `pq`, and `rabitq` memory-accuracy trade-offs.
- [pyvsag](pyvsag.md) — explore Python CSR sparse search, incremental updates, and index diagnostics.
