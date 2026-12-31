<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Auxiliary Types

This page documents the remaining public C++ declarations: [attributes](#attributes) (`include/vsag/attribute.h`), [`IndexFeature`](#indexfeature) capability flags (`include/vsag/index_features.h`), [index detail info](#index-detail-info) introspection types (`include/vsag/index_detail_info.h`), [utility functions](#utility-functions) (`include/vsag/utils.h`), and JSON key [constants](#constants) (`include/vsag/constants.h`).

## Attributes

Declared in `include/vsag/attribute.h`. Attributes attach typed, single- or multi-valued metadata fields to vectors for structured hybrid filtering (see [Filtering and Hybrid Search](../advanced/filtered_search.md)).

### `AttrValueType`

```cpp
enum AttrValueType {
    INT32 = 1,
    UINT32 = 2,
    INT64 = 3,
    UINT64 = 4,
    INT8 = 5,
    UINT8 = 6,
    INT16 = 7,
    UINT16 = 8,
    STRING = 9,
};
```

Identifies the scalar value type stored by an `Attribute`.

### `Attribute`

```cpp
class Attribute {
public:
    std::string name_{};

    virtual ~Attribute() = default;
    virtual AttrValueType GetValueType() const = 0;
    virtual uint64_t GetValueCount() const = 0;
    virtual Attribute* DeepCopy() const = 0;
    virtual bool Equal(const Attribute* other) const = 0;
};
using AttributePtr = std::shared_ptr<Attribute>;
```

| Member | Description |
| --- | --- |
| `name_` | Attribute field name referenced in filter expressions. |
| `GetValueType()` | Returns the [`AttrValueType`](#attrvaluetype) of stored elements. |
| `GetValueCount()` | Number of values stored in this attribute (`>= 1` for multi-valued tags). |
| `DeepCopy()` | Allocates and returns an independent heap copy. |
| `Equal(other)` | Compares attribute name, type, and values for equality. |

### `AttributeValue<T>`

```cpp
template <class T>
class AttributeValue : public Attribute {
public:
    AttrValueType GetValueType() const override;
    uint64_t GetValueCount() const override;
    std::vector<T>& GetValue();
    const std::vector<T>& GetValue() const;
    Attribute* DeepCopy() const override;
    bool Equal(const Attribute* other) const override;
};
```

Concrete typed implementation of `Attribute`. Instantiate `AttributeValue<T>` with the C++ type matching [`AttrValueType`](#attrvaluetype) (`int32_t`, `uint32_t`, `int64_t`, `uint64_t`, `int8_t`, `uint8_t`, `int16_t`, `uint16_t`, or `std::string`), assign `name_`, and populate `GetValue()`:

```cpp
#include <cstdint>
#include <memory>
#include <vsag/vsag.h>

inline std::shared_ptr<vsag::AttributeValue<int32_t>>
make_category_attr(int32_t category_id) {
    auto tag = std::make_shared<vsag::AttributeValue<int32_t>>();
    tag->name_ = "category";
    tag->GetValue().push_back(category_id);
    return tag;
}
```

### `AttributeSet`

```cpp
struct AttributeSet {
    std::vector<Attribute*> attrs_;
};
```

Holds all attributes attached to one vector. Pass an array of `NumElements()` `AttributeSet` entries to [`Dataset::AttributeSets`](dataset.md#metadata-payloads) during `Build` / `Add`, or pass one `AttributeSet` to [`Index::UpdateAttribute`](index_class.md#update--remove).

## `IndexFeature`

Declared in `include/vsag/index_features.h`. Enumerates optional capabilities probed through [`Index::CheckFeature`](index_class.md#checkfeature) before invoking index-specific methods.

```cpp
enum IndexFeature {
    NEED_TRAIN = 1,
    SUPPORT_BUILD,
    SUPPORT_ADD_AFTER_BUILD,
    SUPPORT_ADD_FROM_EMPTY,
    SUPPORT_KNN_SEARCH,
    SUPPORT_RANGE_SEARCH,
    SUPPORT_DELETE_BY_ID,
    SUPPORT_SERIALIZE_BINARY_SET,
    SUPPORT_CAL_DISTANCE_BY_ID,
    SUPPORT_BATCH_CALC_DISTANCE_BY_ID,
    SUPPORT_CONTINUE_SEARCH_SESSION,
    SUPPORT_GET_STATS,
    SUPPORT_ANALYZE_INDEX_BY_SEARCH,
    /* ... see table below for all capability families ... */
    INDEX_FEATURE_COUNT  // sentinel; always the final enumerator
};
```

| Family | Capability flags |
| --- | --- |
| Lifecycle | `NEED_TRAIN`, `SUPPORT_BUILD`, `SUPPORT_ADD_AFTER_BUILD`, `SUPPORT_ADD_FROM_EMPTY`, `SUPPORT_DELETE_BY_ID`, `SUPPORT_RESET` |
| Search & sessions | `SUPPORT_KNN_SEARCH`, `SUPPORT_RANGE_SEARCH`, `SUPPORT_KNN_SEARCH_WITH_ID_FILTER`, `SUPPORT_RANGE_SEARCH_WITH_ID_FILTER`, `SUPPORT_KNN_SEARCH_WITH_EX_FILTER`, `SUPPORT_KNN_ITERATOR_FILTER_SEARCH`, `SUPPORT_CONTINUE_SEARCH_SESSION`, `SUPPORT_BATCH_SEARCH` |
| Metrics | `SUPPORT_METRIC_TYPE_L2`, `SUPPORT_METRIC_TYPE_INNER_PRODUCT`, `SUPPORT_METRIC_TYPE_COSINE` |
| Serialization | `SUPPORT_SERIALIZE_FILE`, `SUPPORT_SERIALIZE_BINARY_SET`, `SUPPORT_SERIALIZE_WRITE_FUNC`, `SUPPORT_DESERIALIZE_FILE`, `SUPPORT_DESERIALIZE_BINARY_SET`, `SUPPORT_DESERIALIZE_READER_SET` |
| Multi-threading & concurrency | `SUPPORT_*_WITH_MULTI_THREAD` (`TRAIN`, `BUILD`, `BATCH_ADD`, `SEARCH_ONE`, `BATCH_SEARCH`), `SUPPORT_*_CONCURRENT` (`ADD`, `UPDATE_ID`, `UPDATE_VECTOR`, `UPDATE_EXTRA_INFO`, `SEARCH`, `DELETE`, `ADD_SEARCH`, `ADD_DELETE`, `SEARCH_DELETE`, `ADD_SEARCH_DELETE`) |
| Distance, ops & diagnostics | `SUPPORT_CAL_DISTANCE_BY_ID`, `SUPPORT_BATCH_CALC_DISTANCE_BY_ID`, `SUPPORT_ESTIMATE_MEMORY`, `SUPPORT_GET_MEMORY_USAGE`, `SUPPORT_CHECK_ID_EXIST`, `SUPPORT_MERGE_INDEX`, `SUPPORT_CLONE`, `SUPPORT_EXPORT_MODEL`, `SUPPORT_EXPORT_IDS`, `SUPPORT_TUNE`, `SUPPORT_FEEDBACK`, `SUPPORT_GET_EXTRA_INFO_BY_ID`, `SUPPORT_GET_RAW_VECTOR_BY_IDS`, `SUPPORT_GET_DATA_BY_IDS`, `SUPPORT_GET_STATS`, `SUPPORT_ANALYZE_INDEX_BY_SEARCH` |

`INDEX_FEATURE_COUNT` is an upper-bound sentinel rather than a real capability. See `examples/cpp/307_feature_check_features.cpp`.

## Index detail info

Declared in `include/vsag/index_detail_info.h` (alongside well-known field constants `INDEX_DETAIL_NAME_NUM_ELEMENTS`, `INDEX_DETAIL_NAME_LABEL_TABLE`, and `INDEX_DETAIL_DATA_TYPE`). Used by [`Index::GetIndexDetailInfos`](index_class.md#data-retrieval) and [`Index::GetDetailDataByName`](index_class.md#data-retrieval); see [Index Introspection](../tuning/diagnostics.md#index-introspection) and `examples/cpp/317_feature_get_detail_data.cpp`.

### `IndexDetailDataType`

```cpp
enum class IndexDetailDataType {
    TYPE_2DArray_INT64,
    TYPE_1DArray_INT64,
    TYPE_SCALAR_INT64,
    TYPE_SCALAR_DOUBLE,
    TYPE_SCALAR_STRING,
    TYPE_SCALAR_BOOL,
};
```

Specifies which typed accessor on `DetailData` holds the field's value.

### `IndexDetailInfo`

```cpp
class IndexDetailInfo {
public:
    std::string name;
    std::string description;
    IndexDetailDataType type;
};
```

Describes one introspectable field (`name`, human-readable `description`, and value `type`).

### `DetailData`

```cpp
class DetailData {
public:
    virtual ~DetailData() = default;
    virtual std::vector<int64_t> GetData1DArrayInt64() = 0;
    virtual const std::vector<int64_t>& GetData1DArrayInt64() const = 0;
    virtual std::vector<std::vector<int64_t>> GetData2DArrayInt64() = 0;
    virtual const std::vector<std::vector<int64_t>>& GetData2DArrayInt64() const = 0;
    virtual std::string GetDataScalarString() = 0;
    virtual const std::string& GetDataScalarString() const = 0;
    virtual bool GetDataScalarBool() = 0;
    virtual int64_t GetDataScalarInt64() = 0;
    virtual double GetDataScalarDouble() = 0;
};
using DetailDataPtr = std::shared_ptr<DetailData>;
```

Call only the getter matching [`IndexDetailDataType`](#indexdetaildatatype).

## Utility functions

Declared in `include/vsag/utils.h`. Standalone helpers for clustering, random-projection partitioning, and recall calculation.

### `kmeans_clustering`

```cpp
float kmeans_clustering(uint64_t d,
                        uint64_t n,
                        uint64_t k,
                        const float* x,
                        float* centroids,
                        const std::string& dis_type);
```

Clusters `n` row-major vectors of dimension `d` into `k` centroids written to caller-allocated `centroids` (`k * d` floats). `dis_type` accepts `"l2"`, `"cosine"`, or `"ip"`. Returns the final quantization error (sum of squared distances to nearest centroids).

### `balanced_kmeans_partition`

```cpp
struct BalancedKMeansPartitionParams {
    uint64_t bucket_size{1000};
    uint64_t seed{0};
};

tl::expected<std::vector<std::vector<int64_t>>, Error>
balanced_kmeans_partition(uint64_t d, uint64_t n, const float* x,
                          const BalancedKMeansPartitionParams& params);
```

Pass `n` contiguous FP32 vectors of dimension `d` in row-major order. The function reads the
caller-owned buffer only during the call.

For nonempty input and a positive bucket limit `L = params.bucket_size`, the result has
`K = ceil(n / L)` nonempty buckets. Each zero-based input row index appears exactly
once, and each bucket holds `floor(n / K)` or `ceil(n / K)` rows.

The function trains all K centroids together using squared L2 distance. It moves rows
from overfilled buckets in order of increasing cost, measured as the change in squared
distance to the assigned centroid. When a destination fills up, affected candidates
are reprioritized using the nearest remaining bucket with spare capacity. The function
returns the partitions as soon as all buckets reach their quotas.

For `1 < K < n` and `K < 10000`, training makes three mini-batch E-Means passes over
all rows. The seed controls initialization and shuffling. After the first pass, a
capacity penalty increases the assignment cost of centroids whose estimated share
exceeds their quota and decreases it for underfilled ones. The penalty also applies
to the final assignment. Quota repair uses the original squared L2 distances.

For `10000 <= K < n`, Lloyd training uses HGraph for approximate nearest-centroid
assignment on CPU. Training runs for 25 iterations.

With a positive dimension and bucket limit, `n == 0` returns an empty list and `x` may be null.
Zero dimension, zero bucket limit, a null pointer for nonempty input, and unsupported sizes
or values return `INVALID_ARGUMENT`. For nonempty input, `n` must fit in a signed 32-bit integer,
`d` must be at most half of `INT32_MAX`, and the buffer size in bytes must fit in `ptrdiff_t`.
When `1 < K < n`, the largest centroid offset `K * d - 1` must fit in an `int32_t`.
Rows must be finite, with squared L2 norms no greater than `FLT_MAX / 8` to leave headroom
for FP32 distance calculations.

```cpp
vsag::BalancedKMeansPartitionParams params;
params.bucket_size = 3;
params.seed = 42;
auto result = vsag::balanced_kmeans_partition(dim, count, vectors.data(), params);
if (result.has_value()) {
    const auto& buckets = result.value();  // Input row indices grouped by bucket.
}
```

The [complete C++ example](https://github.com/antgroup/vsag/blob/main/examples/cpp/602_utils_balanced_kmeans_partition.cpp)
uses only public headers and prints the three buckets for seven two-dimensional vectors.
Build and run it from the repository root:

```bash
cmake -S . -B build-examples -DENABLE_EXAMPLES=ON
cmake --build build-examples --target 602_utils_balanced_kmeans_partition
./build-examples/examples/cpp/602_utils_balanced_kmeans_partition
```

### `l2_and_filtering`

```cpp
BitsetPtr l2_and_filtering(int64_t dim,
                           int64_t nb,
                           const float* base,
                           const float* query,
                           float threshold);
```

Returns a [`Bitset`](search.md#bitset) whose bit `i` is `true` when base vector `i` lies *within* L2 distance `threshold` of `query` (the ground-truth format consumed by `range_search_recall`). Note that search pre-filters use the opposite polarity (`Test(id) == true` *excludes* `id`; see [`Bitset`](search.md#bitset)), so invert bits before passing as a search filter.

### `knn_search_recall` / `range_search_recall`

```cpp
float knn_search_recall(const float* base,
                        const int64_t* id_map,
                        int64_t base_num,
                        const float* query,
                        int64_t data_dim,
                        const int64_t* result_ids,
                        int64_t result_size);

float range_search_recall(const float* base,
                          const int64_t* base_ids,
                          int64_t num_base,
                          const float* query,
                          int64_t dim,
                          const int64_t* result_ids,
                          int64_t result_size,
                          float threshold);
```

Compute exact KNN or range-search recall of `result_ids[0..result_size)` against ground truth computed over `base`. See [Automated Tuning and Evaluation](../tuning/autotune_and_eval.md#benchmarks).

### `rpt_partition` and `RPTPartitionParams`

```cpp
using RPTPartitionBucket = std::vector<int64_t, AllocatorWrapper<int64_t>>;
using RPTPartitionResult = std::vector<RPTPartitionBucket, AllocatorWrapper<RPTPartitionBucket>>;

struct RPTPartitionParams {
    uint64_t bucket_size{1000};  // target max vectors per partition (> 0)
    uint64_t max_depth{64};      // tree depth bound (0 disables projection splits)
    uint64_t seed{0};            // deterministic PRNG seed
};

tl::expected<std::vector<std::vector<int64_t>>, Error>
rpt_partition(uint64_t d, uint64_t n, const float* x, const RPTPartitionParams& params);

tl::expected<RPTPartitionResult, Error>
rpt_partition(uint64_t d,
              uint64_t n,
              const float* x,
              const RPTPartitionParams& params,
              Allocator* allocator);
```

Partitions `n` dense `float32` vectors of dimension `d` into `ceil(n / bucket_size)` size-balanced buckets using a random projection tree (`[Experimental]`). For cosine locality, L2-normalize `x` first. See [Random Projection Tree Partitioning (Experimental)](../indexes/rpt_partition.md) and `examples/cpp/601_utils_rpt_partition.cpp`.

## Constants

Declared in `include/vsag/constants.h`. String constants (`extern const char* const`) for factory names, dataset keys, and JSON parameter names so C++ callers avoid string-literal typos:

| Group | Representative constants |
| --- | --- |
| Index factory names | `INDEX_HGRAPH`, `INDEX_IVF`, `INDEX_SINDI_V2`, `INDEX_SIMQ`, `INDEX_LAZY_HGRAPH`, `INDEX_PYRAMID`, `INDEX_BRUTE_FORCE`, `INDEX_WARP`, `INDEX_SINDI` |
| Dataset field names | `DIM`, `NUM_ELEMENTS`, `IDS`, `DISTS`, `FLOAT32_VECTORS`, `FLOAT16_VECTORS`, `INT8_VECTORS`, `SPARSE_VECTORS`, `MULTI_VECTORS`, `MULTI_VECTOR_DIM` |
| Metrics & representations | `METRIC_L2`, `METRIC_COSINE`, `METRIC_IP`, `PARAMETER_REPR`, `REPR_DENSE`, `REPR_SPARSE`, `REPR_MULTI_VECTOR` |
| Data types | `DATATYPE_FLOAT32`, `DATATYPE_FLOAT16`, `DATATYPE_BFLOAT16`, `DATATYPE_INT8`, `DATATYPE_SPARSE` |
| Top-level JSON keys | `PARAMETER_DTYPE`, `PARAMETER_DIM`, `PARAMETER_METRIC_TYPE`, `INDEX_PARAM` |
| Per-index & quantizer keys | `HGRAPH_*`, `IVF_*`, `PYRAMID_*`, `BRUTE_FORCE_*`, `RABITQ_*`, `SAQ_*`, `INDEX_TQ_CHAIN` |
| Statistics & serialization | `STATSTIC_MEMORY`, `STATSTIC_KNN_TIME`, `STATSTIC_RANGE_TIME`, `SERIAL_STREAM_MAGIC` |

For JSON parameter semantics and defaults, see [Indexes](../indexes/), [Quantization](../quantization/), and [Index Parameters](../resources/index_parameters.md).

## See also

- [Index](index_class.md) — `CheckFeature`, `GetIndexDetailInfos`, and `UpdateAttribute`.
- [Dataset](dataset.md) — attaching `AttributeSet` arrays to datasets.
- [Search Request & Filters](search.md) — attribute filter expressions and `Bitset`.
