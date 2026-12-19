<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Dataset

`vsag::Dataset` (declared in `include/vsag/dataset.h`) is the container VSAG uses for both **inputs** (base vectors to build or add, query vectors to search) and **outputs** (search results, batch ID-distance lookups, and retrieved data). Callers hold datasets through `DatasetPtr`:

```cpp
using DatasetPtr = std::shared_ptr<Dataset>;
```

## Builder pattern

`Dataset::Make()` allocates a new dataset instance, and setter methods return the same `DatasetPtr` for fluent method chaining. Pointer-based setters record the supplied pointer directly without copying; value-based setters (such as structured Pyramid `Paths`) store a copy inside the `Dataset`.

```cpp
#include <cstdint>
#include <vsag/vsag.h>

vsag::DatasetPtr
wrap_dense_batch(const int64_t* ids, const float* vectors, int64_t count, int64_t dim) {
    return vsag::Dataset::Make()
        ->Dim(dim)
        ->NumElements(count)
        ->Ids(ids)
        ->Float32Vectors(vectors)
        ->Owner(false);  // caller retains ownership of ids and vectors
}
```

### Ownership

`Owner(...)` controls whether the `Dataset` frees attached pointer buffers when destroyed:

| Call | Meaning |
| --- | --- |
| `Owner(true)` | Dataset owns attached pointer buffers and frees them via the default allocator on destruction. |
| `Owner(true, allocator)` | Dataset owns attached pointer buffers and frees them through the supplied [`Allocator`](resource.md#allocator). |
| `Owner(false)` | Caller retains buffer ownership; borrowed pointers must outlive the `Dataset`. |

Pass `Owner(false)` when wrapping caller-managed `std::vector` or arena buffers for `Build`, `Add`, or `SearchWithRequest`. Search and retrieval results returned by VSAG already carry `Owner(true)` and release their buffers automatically when the returned `DatasetPtr` goes out of scope.

```cpp
static DatasetPtr Make();

DatasetPtr Owner(bool is_owner, Allocator* allocator);
DatasetPtr Owner(bool is_owner);                            // uses default allocator
DatasetPtr Append(const DatasetPtr& other);                 // concatenate another dataset
DatasetPtr DeepCopy(Allocator* allocator = nullptr) const;  // independent buffer copy
```

## Metadata

| Setter | Getter | Type | Meaning |
| --- | --- | --- | --- |
| `NumElements(int64_t)` | `GetNumElements()` | `int64_t` | Number of elements (vectors, documents, or query rows). |
| `Dim(int64_t)` | `GetDim()` | `int64_t` | Dense vector dimension on input, or per-query result width on search output. |
| `Ids(const int64_t*)` | `GetIds()` | `const int64_t*` | External 64-bit IDs (`NumElements` on input; `NumElements * Dim` on output). |
| `Distances(const float*)` | `GetDistances()` | `const float*` | Output distances (`NumElements * Dim` entries in row-major order). |
| `Valids(const bool*)` | `GetValids()` | `const bool*` | Per-distance validity flags set by `CalcDistancesById` (`nullptr` when absent). |

- On `CalcDistancesById` outputs, `GetValids()[i] == false` marks a missing or deleted ID whose corresponding distance is quiet `NaN`.

## Vector payloads

Each dataset carries one vector representation matching the index's `dtype` and `repr`:

| Setter | Getter | Element type | Matching index config |
| --- | --- | --- | --- |
| `Float32Vectors(const float*)` | `GetFloat32Vectors()` | `float` | `dtype: "float32"` (dense row-major `NumElements * Dim`) |
| `Float16Vectors(const uint16_t*)` | `GetFloat16Vectors()` | `uint16_t` | `dtype: "float16"` or `"bfloat16"` (raw 16-bit bit patterns) |
| `Int8Vectors(const int8_t*)` | `GetInt8Vectors()` | `int8_t` | `dtype: "int8"` (dense row-major `NumElements * Dim`) |
| `BinaryVectors(const uint8_t*)` | `GetBinaryVectors()` | `uint8_t` | `dtype: "binary"` (`NumElements` rows of `ceil(Dim / 8)` bytes, packed MSB-first; see [Binary Vectors](../scenarios/binary_vector_search.md)) |
| `SparseVectors(const SparseVector*)` | `GetSparseVectors()` | [`SparseVector`](#sparsevector) | `dtype: "sparse"` (`sindi_v2`, legacy `sindi`) |

### Multi-vector payloads

For multi-vector indexes (`simq` and `warp`, where each document holds a variable number of token embeddings):

| Setter | Getter | Type | Meaning |
| --- | --- | --- | --- |
| `MultiVectors(const MultiVector*)` | `GetMultiVectors()` | [`MultiVector`](#multivector) | Per-document `float32` token embeddings (`length == NumElements`). |
| `Float16MultiVectors(const MultiVector16*)` | `GetFloat16MultiVectors()` | [`MultiVector16`](#multivector) | Per-document IEEE 754 binary16 token embeddings (`length == NumElements`). |
| `MultiVectorDim(int64_t)` | `GetMultiVectorDim()` | `int64_t` | Sub-vector dimensionality (elements per token vector, independent of `Dim()`). |
| `VectorCounts(const uint32_t*)` | `GetVectorCounts()` | `const uint32_t*` | Optional per-document sub-vector counts. |

See [Multi-Vector Search](../scenarios/multi_vector_search.md).

## Metadata payloads

| Setter | Getter | Type | Meaning |
| --- | --- | --- | --- |
| `AttributeSets(const AttributeSet*)` | `GetAttributeSets()` | [`AttributeSet`](types.md#attributeset) | Per-element structured attributes for hybrid filtering. |
| `ExtraInfos(const char*)` | `GetExtraInfos()` | `const char*` | Contiguous extra-info byte array (`NumElements * ExtraInfoSize` bytes). |
| `ExtraInfoSize(int64_t)` | `GetExtraInfoSize()` | `int64_t` | Fixed byte size of one element's extra-info payload. |
| `Paths(const std::string*)` | `GetPaths()` | `const std::string*` | Single-path Pyramid hierarchy strings for the default hierarchy. |
| `Paths(const std::string& hierarchy, const std::string*)` | `GetPaths(const std::string& hierarchy)` | `const std::string*` | Single-path Pyramid strings for a named `hierarchy` (`""` targets default). |
| `Paths(const std::string& hierarchy, std::vector<std::vector<std::string>>)` | `GetPaths(const std::string& hierarchy, std::vector<std::vector<std::string>>& paths)` | Structured paths | One or multiple `'/'`-separated Pyramid paths per element, stored by value. |
| `SourceID(const std::string*)` | `GetSourceID()` | `const std::string*` | Per-element stable source identifier used by HGraph build caching. |

Structured `Paths` notes:
- The outer vector must contain `NumElements()` entries, and every inner vector must be non-empty (`{""}` places an element at the hierarchy root).
- Because `Dataset` stores structured paths by value, their lifetime is independent of `Owner()`. Pointer-based `GetPaths(...)` returns `nullptr` when a hierarchy uses structured paths; the `bool GetPaths(hierarchy, out)` overload normalizes both representations and returns `false` if the hierarchy is absent.
- See [Filtering and Hybrid Search](../advanced/filtered_search.md), [Extra Info](../advanced/extra_info.md), and [Build Acceleration Cache](../scenarios/index_lifecycle.md#build-cache).

## Diagnostics payloads

| Setter | Getter | Type | Meaning |
| --- | --- | --- | --- |
| `Statistics(const std::string&)` | `GetStatistics()` / `GetStatistics(stat_keys)` | `std::string` / `std::vector<std::string>` | Per-search statistics JSON string, or extracted values for `stat_keys`. |
| — | `GetSearchMetrics()` | `std::optional<SearchResultMetrics>` | Typed per-search metrics snapshot (`std::nullopt` when uncollected). |
| `Reasoning(const std::string&)` | `GetReasoning()` | `const std::string&` | Missed-recall reasoning JSON produced when `SearchRequest::expected_labels_` is set. |

## Reading search results

Read returned IDs and distances from the output `DatasetPtr`:

```cpp
#include <cstdint>
#include <string>
#include <vsag/vsag.h>

void
read_single_knn(const vsag::IndexPtr& index,
                const vsag::DatasetPtr& query,
                const std::string& search_params) {
    auto result = index->KnnSearch(query, 10, search_params);
    if (result.has_value()) {
        auto r = result.value();
        for (int64_t i = 0; i < r->GetDim(); ++i) {
            int64_t id = r->GetIds()[i];
            float dist = r->GetDistances()[i];
            (void)id;
            (void)dist;
        }
    }
}
```

Result layout rules:
- **Single-query KNN:** `GetNumElements() == 1` and `GetDim()` equals the returned result count (`0` on an empty index).
- **Batched HGraph / IVF KNN:** `GetNumElements()` equals the query count and `GetDim()` is the row stride (`k` on an empty HGraph index, or `min(k, live_elements)` on a non-empty HGraph index). Missing slots are padded with `id == -1` and `+infinity` distance.
- **Range search:** `GetNumElements() == 1` and `GetDim()` equals the number of matched neighbors.

## `SparseVector`

```cpp
struct SparseVector {
    uint32_t len_ = 0;                    // number of non-zero entries
    uint32_t* ids_ = nullptr;             // term IDs, length len_ (sorted ascending in index)
    float* vals_ = nullptr;               // term weights, length len_

    uint32_t token_seq_len_ = 0;          // optional raw token sequence length
    uint32_t* token_sequence_ = nullptr;  // optional raw token IDs preserving order/duplicates
};
```

Sort `ids_` in ascending order before insertion. `token_sequence_` is optional and used only by sparse configurations that consume original token order.

## `MultiVector`

```cpp
struct MultiVector {
    uint32_t len_ = 0;          // number of sub-vectors in this document
    float* vectors_ = nullptr;  // flat array of len_ * MultiVectorDim() floats
};

struct MultiVector16 {
    uint32_t len_ = 0;             // number of FP16 sub-vectors in this document
    uint16_t* vectors_ = nullptr;  // flat array of len_ * MultiVectorDim() IEEE 754 binary16 values
};
```

When `Owner(true)` is set on the `Dataset`, every element's `vectors_` pointer in `MultiVector` or `MultiVector16` must be independently allocated (never an interior pointer into a shared buffer), because the `Dataset` destructor frees each `vectors_` buffer separately.

## Named metadata

| Setter | Getter | Element type |
| --- | --- | --- |
| `UInt32Metadata(name, const uint32_t*)` | `GetUInt32Metadata(name)` | `uint32_t` |
| `Int64Metadata(name, const int64_t*)` | `GetInt64Metadata(name)` | `int64_t` |
| `StringMetadata(name, const std::string*)` | `GetStringMetadata(name)` | `std::string` |

- Each named array holds `NumElements()` entries, returns `nullptr` when absent, and obeys the dataset's `Owner()`, `DeepCopy()`, and `Append()` rules.
- `SINDI_V2` and legacy `SINDI` consume `"host"` (`StringMetadata`) and `"publish_time_stamp"` (`Int64Metadata`, where `0` denotes a missing timestamp that never matches time selectors) on base datasets, and `"publish_time_stamp_begin"` / `"publish_time_stamp_end"` on one-element query datasets. See [Sparse Vector Search](../scenarios/sparse_search.md).

## Per-search distance statistics

Declared in `include/vsag/search_metrics.h` and exposed on search results via both `Dataset::GetSearchMetrics()` (typed snapshot) and `Dataset::GetStatistics()` (JSON string):

```cpp
enum class DistanceEvaluationPhase : uint8_t { ROUTING = 0, APPROXIMATE, RERANK, COUNT };

enum class DistanceEvaluationBackend : uint8_t {
    FP32 = 0, FP16, BF16, INT8, SQ8, SQ4, SQ8_UNIFORM, SQ4_UNIFORM,
    PQ, PQ_FASTSCAN, RABITQ, BINARY, SPARSE_FP32, SPARSE_FP16, SPARSE_SQ8, UNKNOWN, COUNT,
};

struct SearchResultMetrics {
    bool is_timeout{false};
    uint32_t dist_cmp{0};
    uint32_t hops{0};
    uint32_t io_cnt{0};
    uint32_t io_time_ms{0};
    uint32_t reorder_distance_count{0};
    uint64_t distance_evaluations{0};
    bool complete{true};

    uint64_t DistanceEvaluations(DistanceEvaluationPhase phase) const;
    uint64_t DistanceEvaluations(DistanceEvaluationBackend backend) const;
    const std::map<std::string, MetricValue>& Extensions() const;
    std::string Dump() const;
};
```

```json
{
  "distance_evaluations": 1164,
  "distance_evaluations_by_phase": {"routing": 64, "approximate": 1000, "rerank": 100},
  "distance_evaluations_by_backend": {"sq8": 1000, "fp32": 100, "unknown": 0},
  "complete": true
}
```

- Each logical query-to-candidate distance or lower-bound evaluation counts once (a batch of `N` adds `N`; lower-bound and exact rerank evaluations count in their respective phases; pre-distance filter rejects, graph hops, and heap operations count `0`).
- `distance_evaluations` equals the sum across `routing`, `approximate`, and `rerank` (`APPROXIMATE` covers the main candidate scan, including exact `BruteForce`).
- Unknown backends or saturated 64-bit counters set `complete` to `false`. `SINDI_V2` and `SINDI` omit hot-path posting-list approximate counts and report `complete: false` whenever approximate evaluations occur.
- `MetricsSchema::Base()` inspects the baseline field catalog (`MetricsField`, `MetricValueType`), while index-specific counters appear in `SearchResultMetrics::Extensions()`. See [Per-query search statistics](../tuning/diagnostics.md#search-statistics) and `examples/cpp/330_feature_search_statistics.cpp`.

## See also

- [Index](index_class.md) — build, search, ID-distance, and retrieval methods that consume or return `DatasetPtr`.
- [Search Request & Filters](search.md) — passing a query `DatasetPtr` inside `SearchRequest`.
- [Auxiliary Types](types.md) — `AttributeSet` and attribute value classes.
