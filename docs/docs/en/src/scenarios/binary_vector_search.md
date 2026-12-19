<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp, python, c
-->

# Binary Vector Search

VSAG indexes bit-packed binary vectors, such as binary descriptors, binary embeddings, or the sign bits of float embeddings, and ranks them by Hamming distance, the number of bits that differ. Use `brute_force` for exact results and `hgraph` for approximate search over large collections.

| At a glance | Details |
| --- | --- |
| Approximate search | [HGraph](../indexes/hgraph.md) (`"hgraph"`) |
| Exact search | [BruteForce](../indexes/brute_force.md) (`"brute_force"`) |
| Required `dtype` / `metric_type` | `"binary"` / `"hamming"`; `dim` counts bits, and each row takes `ceil(dim / 8)` bytes |
| Distance | The number of bits that differ, an integer in `[0, dim]` |
| Languages | C++17+ (`Dataset::BinaryVectors`), Python 3.10+ (`pyvsag`, `numpy.uint8` arrays), and [C API](../guide/c_api.md) (`vsag_dataset_set_binary_vectors`) |
| Related | [Core Concepts](../guide/core_concepts.md#metric-semantics), [Query Modes](query_modes.md), [pyvsag](../guide/pyvsag.md), [Hamming Kernel Benchmark](../resources/hamming_benchmark.md) |

## When to use which index

| Index | Results | Best when |
| --- | --- | --- |
| `brute_force` | Exact k-NN and range results | The collection is small enough to scan, or you need ground truth. |
| `hgraph` | Approximate neighbors with exact distances | The collection is large, and low latency matters more than complete recall. |

## Minimal working example

Both programs index 1,000 random vectors of 100 bits and search for the five nearest neighbors of the first one. The first result is ID `0` at distance `0`.

### Python (`pyvsag`)

```python
import numpy as np
import pyvsag

dim = 100  # bits
num_elements = 1000

rng = np.random.default_rng(47)
bits = rng.integers(0, 2, size=(num_elements, dim), dtype=np.uint8)
vectors = np.packbits(bits, axis=-1)  # shape (1000, 13): ceil(100 / 8) bytes per vector
ids = np.arange(num_elements, dtype=np.int64)

build_params = {
    "dtype": "binary",
    "metric_type": "hamming",
    "dim": dim,
    "index_param": {"max_degree": 32, "ef_construction": 200},
}
index = pyvsag.Index("hgraph", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

neighbor_ids, distances = index.knn_search(
    vector=vectors[0], k=5, parameters={"hgraph": {"ef_search": 100}}
)
for neighbor_id, distance in zip(neighbor_ids, distances):
    print(f"id={neighbor_id} distance={distance:.0f}")
```

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

int
main() {
    vsag::init();

    constexpr int64_t num_vectors = 1000;
    constexpr int64_t dim = 100;                  // bits
    constexpr int64_t row_bytes = (dim + 7) / 8;  // 13 bytes per vector

    std::mt19937 rng(47);
    std::vector<uint8_t> vectors(num_vectors * row_bytes);  // packed bits, row after row
    for (auto& value : vectors) {
        value = static_cast<uint8_t>(rng());
    }
    std::vector<int64_t> ids(num_vectors);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    auto created = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype": "binary",
        "metric_type": "hamming",
        "dim": 100,
        "index_param": {"max_degree": 32, "ef_construction": 200}
    })");
    if (!created.has_value()) {
        std::cerr << "CreateIndex failed: " << created.error().message << "\n";
        return 1;
    }
    auto index = created.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->BinaryVectors(vectors.data())
        ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << "Build failed: " << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->BinaryVectors(vectors.data())->Owner(false);
    auto searched = index->KnnSearch(query, 5, R"({"hgraph": {"ef_search": 100}})");
    if (!searched.has_value()) {
        std::cerr << "KnnSearch failed: " << searched.error().message << "\n";
        return 1;
    }
    auto result = searched.value();
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        std::cout << "id=" << result->GetIds()[i]
                  << " distance=" << result->GetDistances()[i] << "\n";
    }
    return 0;
}
```

`examples/cpp/116_index_binary_hamming.cpp` and `examples/python/116_index_binary_hamming.py` also check every returned distance against a scalar bit count.

## Key concepts

### Bit layout

- `dim` is the number of bits, from 1 to 16,777,216 (2^24). It does not have to be a multiple of eight.
- Each vector takes `ceil(dim / 8)` bytes, and the rows of a dataset follow each other without gaps.
- Bits are packed MSB-first: bit `i` is `(bytes[i / 8] >> (7 - i % 8)) & 1`. `numpy.packbits` produces this layout by default, and `numpy.packbits(numpy.array([c == "1" for c in "10110011"]))` packs a bit string.
- When `dim` is not a multiple of eight, the low bits of the last byte of each row are padding and never change a distance. With `dim = 13`, a row takes two bytes, and the low three bits of the second byte are padding.

### Distances

- A distance is the number of differing bits, returned as a `float` that holds an exact integer from `0` to `dim`.
- k-NN search returns the smallest distances first. The order of equal distances is not specified.
- Range search returns vectors whose distance is at most the radius, so `radius = 0` finds exact duplicates of the query.

### Parameters and errors

Binary indexes store the bits unchanged with the `binary` quantizer, so `index_param` needs no quantization type. `CreateIndex` rejects these combinations with `INVALID_ARGUMENT`:

| Configuration | Error message |
| --- | --- |
| `hamming` with another `dtype` | `parameters[metric_type]=hamming requires parameters[dtype]=binary` |
| `binary` with `l2`, `ip`, or `cosine` | `parameters[dtype]=binary requires parameters[metric_type]=hamming` |
| `binary` with an index other than `brute_force` or `hgraph` | `dtype binary is supported only by brute_force and hgraph` |
| A quantization type other than `binary` | `parameters[...] must be binary when dtype is binary` |
| `repr` other than `dense`, or `dim` above 2^24 | Names the parameter |

### Supported operations

| Operation | `brute_force` | `hgraph` |
| --- | --- | --- |
| `Build`, `Add` | Yes | Yes |
| k-NN and range search, with or without an ID filter | Exact | Approximate, with exact distances |
| Several k-NN queries in one request | No | Yes |
| Iterator pages and `SearchSession` | No | Yes |
| `UpdateVector` | Yes | Yes; without `force_update`, it rejects a vector that moves closer to a neighbor than to its old position |
| `Remove` with `MARK_REMOVE` | Yes | Yes |
| `Remove` with `FORCE_REMOVE` | Yes | With `"support_force_remove": true`; add `"use_reverse_edges": true` to repair incoming edges |
| `Merge` | No | Yes |
| `CalcDistanceById`, `CalcDistancesById` | With a `Dataset` query | With a `Dataset` query |
| `GetRawVectorByIds` | Packed bits | Packed bits |
| `GetDataByIds` (float32 vectors) | One `0.0` or `1.0` per bit, without padding | The same with `"store_raw_vector": true`; otherwise no vectors, as for every `dtype` |
| `GetStats`, `AnalyzeIndexBySearch` | No | Yes, with binary queries |
| `Feedback` | No | With `"use_conjugate_graph": true` |
| Serialization | Yes | Yes |

HGraph features that need numeric vectors are not available for binary vectors:

- **Rejected by `CreateIndex`:** other quantizers and their options (`tq_chain`, `mrle_dim`, `rabitq_fused_datacell`), `graph_type: "pipnn"`, MCI (`use_mci: true` or an `mci_*` parameter), and `lazy` construction.
- **Rejected when called:** `Pretrain`, searches with `early_stop`, and the `CalcDistanceById` and `CalcDistancesById` overloads that take a `const float*` query.
- **No effect:** `Tune` returns `false`, because binary codes cannot be converted to another quantizer.

### Input buffers

In C++, `Dataset::Dim()` is the number of bits, and the buffer passed to `BinaryVectors` must hold `NumElements() * ceil(Dim() / 8)` bytes. `Owner(false)` borrows the buffer and `Owner(true)` hands it to the dataset, as for the other vector fields. An index rejects a dataset without binary vectors and a query of another dimension.

In Python, `pyvsag` passes C-contiguous `numpy.uint8` arrays to the library without a copy and never converts other input. Another `dtype`, another shape, or a non-contiguous array raises `ValueError`.

| Input | Accepted shapes |
| --- | --- |
| Vectors for `build` and `add` | `(num_elements, ceil(dim / 8))` or `(num_elements * ceil(dim / 8),)` |
| Query for `knn_search`, `range_search`, and `calc_distances_by_id` | `(ceil(dim / 8),)` |

### CPU support

VSAG selects the fastest Hamming kernel the CPU supports at run time: AVX-512 VPOPCNTDQ, AVX-512BW, AVX2, POPCNT, SVE, NEON, or portable scalar code. Every kernel returns the same distances. [Hamming Kernel Benchmark](../resources/hamming_benchmark.md) reports kernel speed and the recall and throughput of both indexes.

## Common pitfalls

- **Count `dim` in bits**: a 32-byte vector has `dim = 256`, not `32`.
- **Keep the MSB-first order**: `numpy.packbits(bits, bitorder="little")` puts the padding in the wrong bits when `dim` is not a multiple of eight.
- **Copy non-contiguous arrays**: a view such as `packed[:, ::2]` is rejected; pass `numpy.ascontiguousarray(packed[:, ::2])`.
- **Query with packed bits**: a float32 query is rejected, even when its length equals `dim`.

## Next steps

- [HGraph](../indexes/hgraph.md) — tune graph degree, build beam, and search beam.
- [BruteForce](../indexes/brute_force.md) — exact scans and ground truth.
- [pyvsag](../guide/pyvsag.md) — diagnose a binary HGraph index and reopen its file.
- [Hamming Kernel Benchmark](../resources/hamming_benchmark.md) — measure kernels and indexes on your own hardware.
