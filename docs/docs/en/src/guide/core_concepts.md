<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Core Concepts

Every VSAG workflow uses the same four building blocks: a factory or engine that constructs an index, an `Index` handle that stores and searches vectors, a `Dataset` container that passes buffers across API boundaries, and JSON strings that configure build and query behavior. Understanding buffer ownership, distance polarity, two-tier quantization, and the JSON envelope prevents the most common integration bugs in both C++ and Python (`pyvsag`).

| Abstraction | Role | Primary C++ / Python entry points |
| --- | --- | --- |
| `Factory` / `Engine` | Construct empty indexes with default or custom runtime resources. | `vsag::Factory::CreateIndex`, `vsag::Engine` / `pyvsag.Index` |
| `Index` | Train, build, mutate, search, and persist vector collections. | `Build`, `Train`, `Add`, `KnnSearch`, `RangeSearch`, `SerializeStreaming`, `Index::Load` |
| `Dataset` | Wrap input vectors, IDs, attributes, and returned search results. | `vsag::Dataset::Make()` / NumPy & CSR arrays in `pyvsag` |
| JSON parameters | Declare immutable index schema at creation and search knobs per query. | `build_params` (`index_param`) and `search_params` (`{"hgraph": ...}`) |

## Core objects

In C++, include `include/vsag/vsag.h` and call `vsag::init()` once at process startup. Factory and index operations return `tl::expected<T, vsag::Error>` (`include/vsag/errors.h`): check `has_value()` before reading `value()`, and inspect `error().type` and `error().message` on failure.

| Component | Header | Responsibilities |
| --- | --- | --- |
| `Factory` / `Engine` | `include/vsag/factory.h`, `include/vsag/engine.h` | `Factory::CreateIndex(name, json, allocator)` builds an index using default resources. Use `Engine(resource)` when binding a shared `Resource` across indexes, and call `Engine::Shutdown()` after releasing those indexes. |
| `Index` | `include/vsag/index.h` | Exposes lifecycle methods (`Build`, `Train`, `Add`, `Remove`), queries (`KnnSearch`, `RangeSearch`, `CalcDistanceById`), and persistence (`SerializeStreaming` / `Index::Load` and `Serialize` / `Deserialize`). |
| `Dataset` | `include/vsag/dataset.h` | Fluent pointer wrapper (`DatasetPtr`) carrying element counts, dimensions, IDs, dense/sparse/multi-vector payloads, attributes, and query results. |
| `Resource` & `Options` | `include/vsag/resource.h`, `include/vsag/options.h` | `Resource` pairs a custom `Allocator` with an optional `ThreadPool` (see [Memory and resource management](../tuning/runtime_integration.md#memory-and-resource-management)). `Options::Instance()` sets process-wide build threads, allocation block size, and logger. |

In [Python (`pyvsag`)](pyvsag.md), `pyvsag.Index(name, build_params)` wraps the same native model. Methods such as `build`, `add`, `knn_search`, `range_search`, `save`, and `load` accept NumPy arrays (or CSR arrays for sparse data) and raise `ValueError`, `TypeError`, `OSError`, or `pyvsag.VsagError` (`RuntimeError`) on error.

## Dataset and memory ownership

### Fluent builder and data modalities

`vsag::Dataset::Make()` constructs a `DatasetPtr` through chained setters (`include/vsag/dataset.h`). Populate the vector setter that matches the index's top-level `dtype` or representation:

| Modality / `dtype` | Setter(s) in `include/vsag/dataset.h` | Buffer layout |
| --- | --- | --- |
| Dense `"float32"` | `Float32Vectors(const float*)` | Row-major array of `NumElements() * Dim()` 32-bit floats. |
| Dense `"float16"` or `"bfloat16"` | `Float16Vectors(const uint16_t*)` | Row-major `NumElements() * Dim()` 16-bit bit patterns (`Float16Vectors` serves both `"float16"` and `"bfloat16"`). |
| Dense `"int8"` | `Int8Vectors(const int8_t*)` | Row-major array of `NumElements() * Dim()` signed 8-bit integers. |
| Bit-packed `"binary"` | `BinaryVectors(const uint8_t*)` | `NumElements()` rows of `ceil(Dim() / 8)` bytes. `Dim()` counts bits, packed MSB-first; see [Binary Vectors](../scenarios/binary_vector_search.md). |
| Sparse `"sparse"` | `SparseVectors(const SparseVector*)` | Array of `NumElements()` `SparseVector` structs (`len_`, `ids_`, `vals_`). |
| Multi-vector (MaxSim) | `MultiVectors(const MultiVector*)` or `Float16MultiVectors(const MultiVector16*)` + `MultiVectorDim(dim)` | Array of `NumElements()` per-document token sets, each holding `len_ * MultiVectorDim()` values. |
| Filtering & metadata | `AttributeSets(const AttributeSet*)`, `ExtraInfos(const char*)` + `ExtraInfoSize(bytes)`, `Paths(...)` | Per-element structured attributes, fixed-width byte payloads, or `/` hierarchy paths. |

### `Owner(false)` vs `Owner(true)`

`Dataset` never copies vector or ID buffers when setters are called; `Owner(...)` controls who releases those pointers when the `DatasetPtr` is destroyed:

- **`Owner(false)` (zero-copy borrow)**: `Dataset` borrows caller-managed memory and frees nothing on destruction. Keep the underlying `std::vector`, stack buffer, or arena alive until the VSAG call returns.
- **`Owner(true)` (default when `Owner` is omitted)**: transfers deallocation responsibility to `Dataset`. On destruction, `Dataset` releases attached pointers with `delete[]`, or via `allocator->Deallocate(...)` when configured with `Owner(true, allocator)`. For `SparseVectors`, `MultiVectors`, and `Float16MultiVectors`, each element's inner array (`ids_`, `vals_`, `vectors_`) is also freed individually. Never pass `std::vector::data()`, stack addresses, or interior pointers into a shared buffer with `Owner(true)`.

```cpp
// Borrowed std::vector buffers: MUST set Owner(false)
auto borrowed = vsag::Dataset::Make()
                    ->NumElements(num_vectors)
                    ->Dim(dim)
                    ->Ids(ids_vec.data())
                    ->Float32Vectors(floats_vec.data())
                    ->Owner(false);

// Heap-allocated buffers handed over to Dataset: Owner(true) frees with delete[]
auto* heap_ids = new int64_t[num_vectors];
auto* heap_vecs = new float[num_vectors * dim];
auto owned = vsag::Dataset::Make()
                 ->NumElements(num_vectors)
                 ->Dim(dim)
                 ->Ids(heap_ids)
                 ->Float32Vectors(heap_vecs)
                 ->Owner(true);
```

In `pyvsag`, pass C-contiguous NumPy arrays matching `dtype` (`np.float32` for `"float32"`, `np.float16` for `"float16"`, `np.uint16` raw bits for `"bfloat16"`, bit-packed `np.uint8` rows for `"binary"`) and 1D `np.int64` IDs, or 1D CSR arrays for `"sparse"` indexes; `pyvsag` borrows the NumPy memory automatically for the duration of each native call:

```python
# Dense vectors: C-contiguous (N, dim) matrix + 1D int64 IDs
dense_index.build(vectors=vecs_f32, ids=ids_i64, num_elements=len(ids_i64), dim=128)

# Sparse CSR vectors: uint32 indptr/indices + float32 values + 1D int64 IDs
sparse_index.build(index_pointers=indptr_u32, indices=term_ids_u32, values=weights_f32, ids=ids_i64)
```

### Search result layout

Every `DatasetPtr` returned by `KnnSearch` or `RangeSearch` is created with `Owner(true)` and frees its result buffers automatically when it leaves scope:

- **Single query (`NumElements(1)`)**: `result->GetNumElements()` is `1`, and `result->GetDim()` is the actual number of returned neighbors (`<= k` when the index, filter, or distance cutoff matches fewer items). Read `result->GetIds()[i]` and `result->GetDistances()[i]` for `0 <= i < result->GetDim()`.
- **Batched KNN (`NumElements(B)`)**: indexes advertising `SUPPORT_BATCH_SEARCH` via `Index::CheckFeature` ([HGraph](../indexes/hgraph.md) and [IVF](../indexes/ivf.md)) return a row-major `B * result->GetDim()` matrix (`hgraph` pads unfilled slots with `id = -1` and `+infinity`).

## Metric semantics

VSAG enforces a universal **"smaller distance = closer match"** convention across `KnnSearch`, [Range Search](../scenarios/query_modes.md#range-search) `radius` cutoffs, root-level `"threshold"` filters, and [Calculate Distance by ID](../scenarios/query_modes.md#calculate-distance-by-id) (`CalcDistanceById` / `CalcDistancesById`). Results are always sorted in ascending distance order.

| `metric_type` | Returned distance formula | Value range | Practical notes |
| --- | --- | --- | --- |
| `"l2"` | `L2Sqr(q, x) = sum((q_i - x_i)^2)` | `[0, +inf)` | Uses squared Euclidean distance (`L2Sqr`) without `sqrt`. Returned distances, `RangeSearch` `radius`, and `"threshold"` are all **squared**. |
| `"ip"` | `1 - dot(q, x)` | `(-inf, +inf)` | Larger dot products produce smaller distances; values are **negative** whenever `dot(q, x) > 1`. Multi-vector MaxSim (`simq`) sums per-query-token minimum `1 - dot` distances. |
| `"cosine"` | `1 - cosine_similarity(q, x)` | Ideal `[0, 2]` | Normalizes vectors (or caches norms) internally to reuse inner-product kernels; floating-point rounding can push scores slightly outside `[0, 2]`. |
| `"hamming"` | Number of bits that differ | Integers in `[0, dim]` | Requires `dtype: "binary"`, and `"binary"` requires it. Distances are exact, so a `radius` of `3` keeps vectors that differ in at most 3 bits. See [Binary Vectors](../scenarios/binary_vector_search.md). |

Keep three rules in mind when choosing and evaluating metrics:

- **`metric_type` is immutable**: an index fixes its metric at creation time; `l2`, `ip`, `cosine`, and `hamming` cannot be switched at query time or when reloading snapshots.
- **Modality constraints**: dense indexes (`hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, `brute_force`) support `l2`, `ip`, and `cosine`; `hgraph` and `brute_force` also support `hamming` for `"binary"` vectors. Sparse indexes ([SINDI_V2](../indexes/sindi_v2.md), `sindi`) and [SIMQ](../indexes/simq.md) require `metric_type: "ip"`; [WARP](../indexes/warp.md) supports `ip` and `l2`.
- **Ground-truth alignment**: when computing recall or comparing against external libraries that output raw inner products, cosine similarities, or unsquared L2 norms, convert thresholds and reference scores to `L2Sqr`, `1 - dot`, or `1 - cos` first.

## Quantization and reorder pipeline

Dense indexes separate **input `dtype`** (the scalar format you pass in `Dataset`) from **internal quantization** (how vectors are encoded for traversal and reranking; see [Quantization](../quantization/)).

1. **Base quantizer (`base_quantization_type`)**: encodes every vector into a compact store scanned during graph hops or IVF bucket scans. Tier 1 choices include `"fp32"` (32-bit exact), `"fp16"` (16-bit half precision), `"sq8"` / `"sq8_uniform"` (8-bit scalar quantization, ~4x smaller than `fp32`), and `"rabitq"` (1-bit to multi-bit binary quantization). Tier 2 options add `"bf16"`, `"sq4_uniform"`, `"pq"`, `"pqfs"`, `"saq"`, and `"tq"` transform chains.
2. **Optional precise reorder (`use_reorder: true`)**: retains a second, higher-precision store (`precise_quantization_type`, typically `"fp32"` or `"fp16"` in RAM or on disk via `precise_io_type`) to rescore the top coarse candidates before returning the final `k` neighbors. Alternatively, [RaBitQ x+y Split](../quantization/rabitq_split.md) splits a single quantized code into `x` resident filter bits (`rabitq_bits_per_dim_base`) and `y` supplement bits (`rabitq_bits_per_dim_precise`, `x + y <= 8`) to rerank without storing full-precision floats.

| Storage pattern | `index_param` keys | Memory vs accuracy trade-off |
| --- | --- | --- |
| Half-precision single tier | `"base_quantization_type": "fp16"` | ~50% of `fp32` vector memory, no training step, near-lossless recall. |
| SQ8 + FP16/FP32 reorder | `"base_quantization_type": "sq8", "use_reorder": true, "precise_quantization_type": "fp16"` | Fast 8-bit graph traversal with high recall; precise codes can reside in RAM or on SSD. |
| RaBitQ `x+y` split | `"base_quantization_type": "rabitq", "use_reorder": true, "precise_quantization_type": "rabitq", "rabitq_bits_per_dim_base": 2, "rabitq_bits_per_dim_precise": 6` | Ultra-compact `x`-bit traversal plus `y`-bit supplement reranking (`x + y <= 8`). |

### Training requirement (`Build` vs `Train` + `Add`)

Lossless and direct formats (`fp32`, `fp16`, `bf16`, `binary`) need no training: you can call `Add` immediately on an empty `hgraph` index. Data-dependent quantizers (`sq8*`, `sq4*`, `pq`, `pqfs`, `rabitq`, `saq`) and centroid-partitioned indexes (`ivf`) must learn codebooks, bounds, or centroids first:

- `Build(base)` trains automatically on the input dataset and inserts all vectors in one step.
- For incremental ingestion via `Add`, call `Train(sample)` on a representative sample (`>= 512` vectors recommended) before the first `Add`. See [Build vs. Train and Add](../scenarios/index_lifecycle.md#build-and-train).

## JSON parameter layout

Both C++ and Python accept the same JSON schema for index creation and querying (see [Indexes](../indexes/) and [Index Parameters](../resources/index_parameters.md)):

**Build JSON** (passed to `Factory::CreateIndex("hgraph", build_json)` or `pyvsag.Index("hgraph", build_json)`):

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "ef_construction": 200,
        "use_reorder": true,
        "precise_quantization_type": "fp16"
    }
}
```

**Search JSON** (passed to `KnnSearch` / `RangeSearch`, or as a `str` or `dict` in `pyvsag`):

```json
{
    "threshold": 4.0,
    "hgraph": {
        "ef_search": 100
    }
}
```

- **Build envelope**: `"dtype"`, `"metric_type"`, and `"dim"` sit at the top level (`"dim"` is optional only when `"dtype": "sparse"`, defaulting to `4096`), while algorithm-specific options go under `"index_param"`. Exception: [LazyHGraph](../indexes/lazy_hgraph.md) reads `"transition_threshold"` and its nested `"hgraph"` config from a top-level `"lazy_hgraph"` block (also accepted under `"index_param"`).
- **Search envelope**: nest query-time parameters under the index name, with an optional root-level `"threshold"` number on `KnnSearch` to drop candidates with `distance > threshold`:

| Index | Search JSON key | Representative search payload |
| --- | --- | --- |
| [HGraph](../indexes/hgraph.md) / [LazyHGraph](../indexes/lazy_hgraph.md) | `"hgraph"` | `{"hgraph": {"ef_search": 100, "enable_reorder": true}}` |
| [IVF](../indexes/ivf.md) | `"ivf"` | `{"ivf": {"scan_buckets_count": 32, "factor": 2.0}}` |
| [SINDI_V2](../indexes/sindi_v2.md) | `"sindi_v2"` | `{"sindi_v2": {"n_candidate": 100, "query_prune_ratio": 0.1, "term_prune_ratio": 0.2}}` |
| [SIMQ](../indexes/simq.md) | `"simq"` | `{"simq": {"coarse_k": 600, "rerank_k": 5000}}` |

## Constraints and pitfalls

- **Forgetting `Owner(false)` on borrowed C++ buffers causes a double-free crash**: `Dataset::Make()` defaults to `Owner(true)`. Always append `->Owner(false)` when wrapping `std::vector::data()`, stack memory, or slices of a shared allocation.
- **Passing unsquared `l2` cutoffs filters out valid neighbors**: `"l2"` computes `L2Sqr`. Square any Euclidean distance cutoff before passing it as `RangeSearch` `radius` or `KnnSearch` `"threshold"` (for Euclidean distance `0.5`, pass `0.25`).
- **Calling `Add` on an untrained quantized or IVF index returns an error**: compressed quantizers (`sq8*`, `pq*`, `rabitq`, `saq`) and `ivf` require trained state. Run `Build` on an initial batch or call `Train` before the first `Add`.
- **Mismatching `dim` or `dtype` between build and query fails validation**: queries must match the index's `dim` and `dtype` (`Float16Vectors` for both `"float16"` and `"bfloat16"` in C++; C-contiguous NumPy arrays of matching `dtype` in `pyvsag`).

## Next steps

- [5-Minute Quickstart](quickstart.md) — run a complete build, search, and streaming save/load script in Python or C++.
- [Indexes](../indexes/) — compare `hgraph`, `ivf`, `sindi_v2`, `simq`, and specialized index structures.
- [Quantization](../quantization/) — choose between `fp16`, `sq8`, `rabitq`, `pq`, and `saq` for your memory budget.
- [Filtering and Hybrid Search](../advanced/filtered_search.md) — combine vector traversal with ID bitsets, callbacks, or structured attributes.
