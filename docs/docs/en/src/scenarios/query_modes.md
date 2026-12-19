<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Query Modes: Range, Iterator, and ID Distance

Beyond standard top-`k` `KnnSearch`, VSAG provides radius-bounded `RangeSearch`, stateful pagination via `IteratorContext` or `SearchSession`, and targeted scoring of known vector IDs via `CalcDistanceById` and `CalcDistancesById`. Choose the mode that matches whether your pipeline bounds results by distance, streams candidates on demand, or rescores an external candidate set.

| At a glance | Summary |
| --- | --- |
| Query modes | `RangeSearch`, `KnnSearch` root `"threshold"`, `IteratorContext` / `SearchSession`, `CalcDistanceById` / `CalcDistancesById` |
| Languages | C++17+ (all modes); Python `pyvsag` (`range_search`, `"threshold"`, `calc_distances_by_id`); [C API](../guide/c_api.md) |
| Public headers | `include/vsag/index.h`, `include/vsag/iterator_context.h`, `include/vsag/search_session.h`, `include/vsag/search_request.h` |
| Related | [Core Concepts](../guide/core_concepts.md#metric-semantics), [Filtering and Hybrid Search](../advanced/filtered_search.md), [Extra Info](../advanced/extra_info.md) |

## Choosing a query mode

| Mode | Output contract | Best when |
| --- | --- | --- |
| `KnnSearch` + root `"threshold"` | Up to `k` nearest neighbors with `distance <= threshold` | You have a fixed `k` budget and want to drop weak matches above a distance cutoff. |
| `RangeSearch` | Every match with `distance <= radius` (optional `limited_size` cap) | De-duplication, clustering, or threshold retrieval where hit counts vary by query density. |
| `IteratorContext` / `SearchSession` | Disjoint candidate pages fetched incrementally without restarting traversal | Cursor pagination or progressive external post-filtering on [HGraph](../indexes/hgraph.md) when final `k` is unknown. |
| `CalcDistanceById` / `CalcDistancesById` | Direct query-to-ID distances (optional `topk` sorting) without graph/bucket search | Reranking external candidates, hybrid fusion scoring, or recall verification against known IDs. |

### Index support matrix

| Index | `KnnSearch` `"threshold"` | `RangeSearch` | Iterator / `SearchSession` | `CalcDistanceById` / `CalcDistancesById` |
| --- | :---: | :---: | :---: | :---: |
| [HGraph](../indexes/hgraph.md) (`"hgraph"`) | Yes | Yes (1) | Yes (2) | Yes (3) |
| [IVF](../indexes/ivf.md) (`"ivf"`) | Yes | Yes (1) | No | Yes (3) |
| [LazyHGraph](../indexes/lazy_hgraph.md) (`"lazy_hgraph"`) | Yes | Yes (1) | No | Yes (3) |
| [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`) | Yes | Yes | No | Yes (`DatasetPtr`) |
| [SINDI](../indexes/sindi.md) (`"sindi"`) | Yes | Yes | No | Yes (`DatasetPtr`) |
| [SIMQ](../indexes/simq.md) (`"simq"`) | Yes | Yes | No | Yes (`DatasetPtr`) |
| [WARP](../indexes/warp.md) (`"warp"`) | Yes | Yes (1) | No | Yes (`DatasetPtr`) |
| [Pyramid](../indexes/pyramid.md) (`"pyramid"`) | Yes | Yes | No | Yes (3) |
| [BruteForce](../indexes/brute_force.md) (`"brute_force"`) | Yes | Yes (1) | No | Yes (3) |

1. `CheckFeature(vsag::SUPPORT_RANGE_SEARCH)` (Python `index.supports("range_search")`) is advertised for untrained base quantizers: `fp32`, `fp16`, `bf16`, `sq8_local`, `sq4_local`, or `binary` on HGraph; `fp32`, `fp16`, or `bf16` on IVF; `fp32`, `fp16`, `bf16`, or `binary` on BruteForce; `fp32` or `bf16` on WARP; and always on LazyHGraph, Pyramid, SINDI_V2, SINDI, and SIMQ. Generic lazy mode (`"lazy": {"enabled": true}`) wrapping HGraph or IVF with a trained quantizer (such as `sq8`) rejects `RangeSearch` with `UNSUPPORTED_INDEX_OPERATION`.
2. Only HGraph advertises `SUPPORT_KNN_ITERATOR_FILTER_SEARCH` (`IteratorContext`) and `SUPPORT_CONTINUE_SEARCH_SESSION` (`SearchSession`). Always check `index->CheckFeature(...)` at runtime.
3. All nine indexes advertise `SUPPORT_CAL_DISTANCE_BY_ID` and `SUPPORT_BATCH_CALC_DISTANCE_BY_ID`. Raw `const float*` overloads require a `"float32"` dense single-vector index; non-FP32 dense (`float16`, `bfloat16`, `int8`), binary, sparse, and multi-vector indexes require `DatasetPtr`.

## Range search

`RangeSearch` (`include/vsag/index.h`) accepts a single query (`NumElements(1)`) and returns every matching neighbor with **`distance <= radius`** (`radius >= 0.0F`) in ascending distance order. Like `KnnSearch`, it provides four overloads: unfiltered, `BitsetPtr`, `std::function<bool(int64_t)>`, and `FilterPtr` (see [Filtering and Hybrid Search](../advanced/filtered_search.md) for filter polarity and `examples/cpp/302_feature_range_search.cpp` for a full runnable program).

### Radius metrics, `limited_size`, and `"threshold"`

- **Metric units**: `radius` uses the index's `metric_type` convention where smaller values mean closer matches (see [Metric Semantics](../guide/core_concepts.md#metric-semantics)):
  - `"l2"`: squared Euclidean distance (`sum((q_i - x_i)^2) <= radius`, **no `sqrt`**).
  - `"ip"`: `1 - dot(q, x) <= radius`. Note that `RangeSearch` requires `radius >= 0.0F`; if unnormalized inner products exceed `1.0` (`1 - dot < 0`) and you need a negative cutoff, use root `"threshold"` on `KnnSearch`.
  - `"cosine"`: `1 - cosine_similarity(q, x) <= radius` (nominal range `[0, 2]`).
- **`limited_size` result cap**:
  - `limited_size = -1` (default, or any negative value): return all vectors inside `radius`.
  - `limited_size >= 1`: return at most the `limited_size` closest vectors within `radius` to bound memory on dense clusters.
  - `limited_size = 0`: rejected with `ErrorType::INVALID_ARGUMENT`.
- **Root `"threshold"` alternative on `KnnSearch`**: Pass `"threshold"` at the root of the search JSON (or set `SearchRequest::threshold_`) to cap `KnnSearch` results to `distance <= threshold`. Unlike `RangeSearch`, root `"threshold"` works with all quantizers (including `sq8`, `pq`, and `rabitq`) and accepts negative cutoffs under `"ip"`.

### C++ and Python examples

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kRows = 500;
    constexpr int64_t kDim = 32;
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.0F);
    for (int64_t i = 0; i < kRows; ++i) {
        ids[i] = i;
        vecs[i * kDim] = static_cast<float>(i) * 0.02F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"base_quantization_type": "fp16", "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    index->Build(base).value();

    std::vector<float> qvec(kDim, 0.0F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);

    // 1. RangeSearch: closest <= 20 vectors with squared L2 distance <= 0.25.
    if (index->CheckFeature(vsag::SUPPORT_RANGE_SEARCH)) {
        const char* range_params = R"({"hgraph": {"ef_search": 64}})";
        auto hits = index->RangeSearch(query, /*radius=*/0.25F, range_params, /*limited_size=*/20).value();
        std::cout << "Range hits: " << hits->GetDim() << "\n";
    }

    // 2. KnnSearch with root "threshold": up to k=10 hits with distance <= 0.25.
    const char* knn_cutoff_params = R"({"threshold": 0.25, "hgraph": {"ef_search": 64}})";
    auto top_hits = index->KnnSearch(query, /*k=*/10, knn_cutoff_params).value();
    std::cout << "Thresholded KNN hits: " << top_hits->GetDim() << "\n";
    return 0;
}
```

In Python (`pyvsag`), `index.range_search(point, threshold, parameters)` accepts a 1D dense query vector (`float32`, `float16`, or `bfloat16`; packed `uint8` for a `"binary"` index) and returns `(ids, distances)` as 1D `np.int64` and `np.float32` arrays (`range_search_with_statistics` appends the statistics JSON string). `pyvsag` fixes `limited_size` to `-1`; use `knn_search` with root `"threshold"` when you also need a result-count cap in Python:

```python
import json
import numpy as np
import pyvsag

dim = 32
index = pyvsag.Index("hgraph", json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {"base_quantization_type": "fp16", "max_degree": 16, "ef_construction": 100},
}))
vectors = np.random.default_rng(42).random((500, dim), dtype=np.float32)
ids = np.arange(500, dtype=np.int64)
index.build(vectors=vectors, ids=ids, num_elements=500, dim=dim)

query = vectors[0]
assert index.supports("range_search")
hit_ids, hit_dists = index.range_search(query, 0.5, json.dumps({"hgraph": {"ef_search": 64}}))

# Cap both count (k=10) and distance (threshold=0.5):
capped_ids, capped_dists = index.knn_search(
    query, 10, json.dumps({"threshold": 0.5, "hgraph": {"ef_search": 64}})
)
```

## Iterator search

Iterator search streams non-overlapping candidate batches from an [HGraph](../indexes/hgraph.md) index while retaining graph traversal state across calls. It is available in C++ via two complementary interfaces (`pyvsag` does not expose stateful iterators):

| Interface | Feature flag & header | Ownership & per-call flexibility |
| --- | --- | --- |
| `vsag::IteratorContext*` | `SUPPORT_KNN_ITERATOR_FILTER_SEARCH` (`include/vsag/iterator_context.h`) | Raw pointer allocated on first call; caller must `delete ctx`. Query, filter, and metric stay fixed across calls. |
| `vsag::SearchSession` `[Experimental]` | `SUPPORT_CONTINUE_SEARCH_SESSION` (`include/vsag/search_session.h`) | RAII `std::unique_ptr<SearchSession>` from `OpenSearchSession`. Allows updating `max_candidates`, `ef_search`, `"threshold"`, and `filter` per `Next` call. |

### `IteratorContext` pagination and external post-filtering

Pass a null `vsag::IteratorContext*` to `KnnSearch(query, k, params, filter, iter_ctx, is_last_search)` (or set `enable_iterator_search_ = true` and `p_iter_ctx_ = &ctx` on `vsag::SearchRequest`; the older `vsag::SearchParam` wrapper in `include/vsag/search_param.h` is deprecated). The first call allocates `ctx`; follow-up calls resume traversal and emit disjoint IDs in ascending distance order (see `examples/cpp/313_feature_search_allocator.cpp` and `examples/cpp/314_feature_hgraph_search_allocator.cpp`):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kRows = 400;
    constexpr int64_t kDim = 16;
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.1F);
    for (int64_t i = 0; i < kRows; ++i) {
        ids[i] = i;
        vecs[i * kDim] = static_cast<float>(i) * 0.01F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 16,
        "index_param": {"base_quantization_type": "sq8", "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    index->Build(base).value();

    std::vector<float> qvec(kDim, 0.2F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);
    const char* search_params = R"({"hgraph": {"ef_search": 64, "skip_ratio": 0.7}})";

    // Pull pages of 16 candidates until 10 pass an external check.
    std::vector<int64_t> accepted;
    vsag::IteratorContext* ctx = nullptr;
    while (accepted.size() < 10) {
        auto page = index->KnnSearch(query, /*k=*/16, search_params,
                                     /*filter=*/vsag::FilterPtr{}, ctx,
                                     /*is_last_search=*/false);
        if (!page.has_value() || page.value()->GetDim() == 0) {
            break;
        }
        for (int64_t i = 0; i < page.value()->GetDim() && accepted.size() < 10; ++i) {
            int64_t id = page.value()->GetIds()[i];
            if (id % 3 == 0) {  // stand-in for external business check
                accepted.push_back(id);
            }
        }
    }
    // Optional: call once with is_last_search=true if you want buffered tail candidates.
    delete ctx;  // required: caller owns ctx and releases iterator state here
    std::cout << "Collected: " << accepted.size() << "\n";
    return 0;
}
```

Key `IteratorContext` rules:

- **`delete ctx` releases memory**: `is_last_search = true` is **not** a cleanup step; it merely drains candidates already buffered in `ctx` (still capped by that call's `k`). Always `delete ctx` when done.
- **`SearchWithRequest` restrictions**: Iterator mode on `SearchRequest` supports single-query HGraph KNN with `req.filter_` and `req.threshold_` (`"threshold"` inside `params_str_` is ignored). It rejects `SearchMode::RANGE_SEARCH`, `distance_batch_func_`, `enable_attribute_filter_`, and `expected_labels_`.

### RAII `SearchSession` (Experimental)

`Index::OpenSearchSession` (`include/vsag/search_session.h`, `examples/cpp/332_feature_search_session.cpp`) deep-copies the query, retains backend storage, and returns a single-consumer `std::unique_ptr<vsag::SearchSession>` whose destructor (or idempotent `Close()`) frees traversal state automatically:

```cpp
#include <vsag/vsag.h>

void StreamWithSession(const vsag::IndexPtr& index, const vsag::DatasetPtr& query) {
    if (!index->CheckFeature(vsag::SUPPORT_CONTINUE_SEARCH_SESSION)) {
        return;
    }
    auto opened = index->OpenSearchSession(query);
    if (!opened.has_value()) {
        return;
    }
    auto session = std::move(opened.value());
    vsag::SearchSessionNextOptions opts{
        /*max_candidates=*/10,
        R"({"hgraph": {"ef_search": 64}})",
        /*filter=*/nullptr,
    };
    while (session->HasMore()) {
        auto page = session->Next(opts);
        if (!page.has_value() || page.value()->GetDim() == 0) {
            break;  // stop when current filter/threshold yields an empty batch
        }
        // Consume page.value(); results are sorted within each page and never repeat IDs.
    }
}
```

`SearchSession` re-evaluates discovered undelivered IDs whenever you change `opts.filter`, `"threshold"`, or reorder between `Next` calls. Because an empty filtered batch does not close the session, always break on `page.value()->GetDim() == 0` rather than looping on `HasMore()` alone. `SearchSession` supports standard HGraph label/extra-info filters, thresholds, and precise reorder, and rejects shared duplicate storage, force removal, active MCI or conjugate search, specialized RaBitQ search, parallel/timed/factored/brute-force/hop-limited search, and explicit skip strategies.

## Calculate distance by ID

`CalcDistanceById` (single ID) and `CalcDistancesById` (batch IDs) compute distances between query vector(s) and stored vectors referenced by external ID, bypassing index traversal (`include/vsag/index.h`, `examples/cpp/306_feature_calculate_distance_by_id.cpp`):

```cpp
// Single ID: returns ErrorType::INVALID_ARGUMENT if id is missing or removed.
tl::expected<float, Error>
CalcDistanceById(const float* vector, int64_t id, bool calculate_precise_distance = true) const;
tl::expected<float, Error>
CalcDistanceById(const DatasetPtr& vector, int64_t id, bool calculate_precise_distance = true) const;

// Batch IDs: missing/removed IDs set GetValids()[i] == false and GetDistances()[i] == NaN.
tl::expected<DatasetPtr, Error>
CalcDistancesById(const float* query, const int64_t* ids, int64_t count,
                  bool calculate_precise_distance = true, int64_t topk = -1) const;
tl::expected<DatasetPtr, Error>
CalcDistancesById(const DatasetPtr& query, const int64_t* ids, int64_t count,
                  bool calculate_precise_distance = true, int64_t topk = -1) const;
```

<a id="c-implementation-migration"></a>

> **Deprecation and C++ implementation migration (`CalDistanceById` -> `CalcDistancesById`)**: `CalDistanceById` remains available as a `[[deprecated]]` public forwarding alias to the canonical virtual `CalcDistancesById` during the 1.1 migration window. Custom `vsag::Index` subclasses must override `CalcDistancesById` directly and recompile against matching headers.

### Query representations, missing IDs, and precision

| Index / `dtype` configuration | Single-ID query | Multi-query batch (`Q = NumElements()`) |
| --- | --- | --- |
| Dense `"float32"` (`hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, `brute_force`) | `const float*` or 1-row `DatasetPtr` (`Float32Vectors`) | `DatasetPtr` with `Float32Vectors` |
| Dense `"float16"`, `"bfloat16"`, `"int8"` | 1-row `DatasetPtr` (`Float16Vectors` or `Int8Vectors`) | `DatasetPtr` (`Float16Vectors` or `Int8Vectors`) |
| Binary `"binary"` (`hgraph`, `brute_force`) | 1-row `DatasetPtr` (`BinaryVectors`) | `DatasetPtr` with `BinaryVectors` |
| Sparse `"sparse"` (`sindi_v2`, `sindi`, sparse `hgraph`) | 1-row `DatasetPtr` (`SparseVectors`) | `DatasetPtr` with `SparseVectors` |
| Multi-vector (`simq`, `warp`) | 1-row `DatasetPtr` (`MultiVectors` / `Float16MultiVectors` + `MultiVectorDim`) | `DatasetPtr` (`MultiVectors` / `Float16MultiVectors` + `MultiVectorDim`) |

- **Missing or removed IDs (no `-1` sentinel)**: VSAG never uses `-1` to signal missing IDs (negative distances are valid under `"ip"` when `dot > 1`). Single-ID `CalcDistanceById` returns `tl::unexpected` (`ErrorType::INVALID_ARGUMENT`). Batch `CalcDistancesById` marks each output slot in `const bool* result->GetValids()` (`nullptr` only when `count == 0`): missing IDs have `GetValids()[i] == false` and `GetDistances()[i]` set to `quiet_NaN()`.
- **Batch `topk` and multi-query row-major layout**: For `Q` queries and `count` candidates per query, pass `Q * count` IDs in row-major order (`ids[q * count + j]`); candidate lists are not broadcast. With `topk == -1`, `GetDim()` is `count` in input order (no `GetIds()`). With `topk > 0`, `GetDim()` is `min(topk, count)` sorted ascending per row with matching `GetIds()`, placing invalid IDs last only when fewer than `topk` valid IDs exist.
- **`calculate_precise_distance`**: `true` (default) prefers retained raw vectors or reorder/rerank codes (which may read from disk on disk-backed stores) without reconstructing discarded original vectors; `false` scores base codes directly. On IVF, `pqfs` is supported for base bucket lookups (decoding a 32-vector package per lookup) rather than flat reorder storage.

### C++ and Python examples

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kDim = 8;
    std::vector<int64_t> base_ids = {10, 20, 30};
    std::vector<float> base_vecs(3 * kDim, 0.5F);

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 8,
        "index_param": {"base_quantization_type": "sq8", "use_reorder": true,
                        "precise_quantization_type": "fp32", "max_degree": 8, "ef_construction": 32}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Dim(kDim)->Ids(base_ids.data())->Float32Vectors(base_vecs.data())->Owner(false);
    index->Build(base).value();

    std::vector<float> qvec(kDim, 0.25F);

    // 1. Single ID: missing ID 99 returns ErrorType::INVALID_ARGUMENT.
    auto d10 = index->CalcDistanceById(qvec.data(), /*id=*/10);
    auto d99 = index->CalcDistanceById(qvec.data(), /*id=*/99);
    std::cout << "id=10 dist=" << d10.value() << ", id=99 valid=" << d99.has_value() << "\n";

    // 2. Batch IDs with topk=2: check GetValids() to detect missing IDs.
    std::vector<int64_t> candidates = {99, 30, 10};
    auto batch = index->CalcDistancesById(
        qvec.data(), candidates.data(), static_cast<int64_t>(candidates.size()),
        /*calculate_precise_distance=*/true, /*topk=*/2).value();
    const int64_t* out_ids = batch->GetIds();
    const float* out_dists = batch->GetDistances();
    const bool* valids = batch->GetValids();
    for (int64_t i = 0; i < batch->GetDim(); ++i) {
        if (valids[i]) {
            std::cout << "rank " << i << ": id=" << out_ids[i] << " dist=" << out_dists[i] << "\n";
        }
    }
    return 0;
}
```

In `pyvsag`, `index.calc_distances_by_id(query, ids)` (aliased as `cal_distance_by_id`) accepts a 1D `float32` query (packed `uint8` for a `"binary"` index) and 1D `int64` IDs, returning a 1D `np.float32` distance array where missing or removed IDs appear as `NaN`:

```python
import numpy as np

# Using the dense float32 HGraph index built earlier:
candidates = np.array([0, 2, 999999], dtype=np.int64)
dists = index.calc_distances_by_id(query, candidates)
valid_mask = ~np.isnan(dists)  # [True, True, False]
```

## Constraints and pitfalls

- **Squared L2 and negative IP scores**: Under `"l2"`, `RangeSearch` `radius`, `"threshold"`, and returned distances are squared (`L2Sqr`). Under `"ip"`, `1 - dot(q, x)` becomes negative when `dot > 1`; `RangeSearch` rejects `radius < 0`, so use `KnnSearch` root `"threshold"` for negative cutoffs.
- **`RangeSearch` `limited_size == 0` and quantizer checks**: Passing `limited_size = 0` fails with `INVALID_ARGUMENT` (pass `-1` for no limit or `>= 1`). Always verify `CheckFeature(vsag::SUPPORT_RANGE_SEARCH)` (`index.supports("range_search")`), or use `KnnSearch` with root `"threshold"` on trained quantizers.
- **Iterator state leaks, live mutations, and `HasMore()` loops**: Always `delete iter_ctx` after `IteratorContext` paging (`is_last_search = true` does not free memory). Never mutate the index or share an `IteratorContext` or `SearchSession` across threads while active, and always stop `SearchSession` loops when `page->GetDim() == 0`.
- **Never check `distance == -1` for missing IDs**: Single-ID `CalcDistanceById` returns `ErrorType::INVALID_ARGUMENT` for missing or deleted IDs, while batch `CalcDistancesById` sets `GetValids()[i] = false` and `GetDistances()[i] = NaN` (`np.isnan` in Python).
- **Row-major IDs in multi-query `CalcDistancesById`**: When `query->GetNumElements() > 1`, `ids` must hold `NumElements() * count` entries (`ids[q * count + j]`); a 1D candidate list is never broadcast across rows.

## Next steps

- Combine range, iterator, or KNN queries with predicates in [Filtering and Hybrid Search](../advanced/filtered_search.md).
- Review metric formulas and quantization tiers in [Core Concepts](../guide/core_concepts.md#metric-semantics).
- Inspect per-index runtime search parameters under [Indexes](../indexes/).
