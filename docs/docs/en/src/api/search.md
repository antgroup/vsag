<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Search Request & Filters

This page documents the public types that configure similarity search and candidate filtering: [`SearchRequest`](#searchrequest), [`Filter`](#filter) (plus `ConcurrentFilterProvider`), [`Bitset`](#bitset), [`IteratorContext`](#iteratorcontext), [`SearchSession`](#searchsession), and the deprecated [`SearchParam`](#searchparam-deprecated).

## `SearchRequest`

Declared in `include/vsag/search_request.h`. `SearchRequest` bundles all options for [`Index::SearchWithRequest`](index_class.md#searchwithrequest) into one value struct; populate the fields you need and keep defaults for the rest.

```cpp
#include <vsag/vsag.h>

tl::expected<vsag::DatasetPtr, vsag::Error>
run_knn(const vsag::IndexPtr& index, const vsag::DatasetPtr& query) {
    vsag::SearchRequest request;
    request.query_ = query;  // DatasetPtr with one query vector (or batch for HGraph/IVF)
    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.topk_ = 10;
    request.params_str_ = R"({"hgraph": {"ef_search": 100}})";
    return index->SearchWithRequest(request);
}
```

### `SearchMode`

```cpp
enum class SearchMode {
    KNN_SEARCH = 1,    // return the top-k nearest vectors
    RANGE_SEARCH = 2,  // return all vectors within radius_
};
```

### Basic fields

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `query_` | `DatasetPtr` | `nullptr` | Query vector(s); HGraph and IVF KNN requests also accept multi-row batched queries. |
| `mode_` | `SearchMode` | `KNN_SEARCH` | Selects KNN search (`KNN_SEARCH`) or radius search (`RANGE_SEARCH`). |
| `topk_` | `int64_t` | `10` | Number of nearest neighbors to return in KNN mode (`> 0`). |
| `threshold_` | `std::optional<float>` | `std::nullopt` | Optional inclusive distance ceiling (`distance <= *threshold_`) in KNN mode. |
| `radius_` | `float` | `0.5F` | Maximum distance threshold in range mode (`>= 0.0F`). |
| `limited_size_` | `int64_t` | `-1` | Maximum returned matches in range mode (`-1` means unlimited). |
| `params_str_` | `std::string` | `""` | Algorithm-specific runtime search JSON (such as `ef_search` or `scan_buckets_count`). |

### Custom query distance callback

`distance_batch_func_` lets application code score candidate external IDs directly (smaller finite scores rank better), keeping custom query representations outside VSAG:

```cpp
#include <cstdint>
#include <vsag/vsag.h>

void
attach_custom_scorer(vsag::SearchRequest& request) {
    request.distance_batch_size_ = 32;
    request.distance_batch_func_ = [](const int64_t* ids, uint64_t count, float* scores) {
        for (uint64_t i = 0; i < count; ++i) {
            scores[i] = static_cast<float>(ids[i] % 97);
        }
    };
}
```

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `distance_batch_func_` | `SearchDistanceBatchFunc` | `nullptr` | Writes one lower-is-better finite score per input external ID in `ids[0..count)`. |
| `distance_batch_size_` | `uint64_t` | `1` | Maximum external IDs passed per callback invocation (`>= 1` when callback is set). |
| `profile_` | `std::shared_ptr<SearchProfile>` | `nullptr` | Optional timing/CPU breakdown for single-query IVF custom-distance KNN (`include/vsag/search_profile.h`). |

Caller requirements and index behavior:
- **Callback contract:** Scores must be finite, deterministic within one request, independent of batch grouping or call order, and thread-safe when IVF `parallelism > 1` is enabled.
- **`brute_force`:** Supports exact callback KNN and range search.
- **`hgraph`:** Supports single-query callback KNN (`query_` may be `nullptr`). Traversal uses the callback over the pre-built graph, may score filtered bridge nodes without returning them, and rejects parallel search or `brute_force_threshold`.
- **`ivf`:** Supports single-query callback KNN (reordering disabled; range search, `disable_bucket_scan`, and bucket-graph search rejected). Standard IVF routes buckets with `query_` using the index metric; IVF trained with `kmedoids` (and empty `bucket_ids_`) scores medoid document IDs through the callback instead, so all medoid IDs must remain scoreable.
- **Parallel IVF & `SearchProfile`:** With `{"ivf":{"scan_buckets_count":8,"parallelism":4}}`, workers apply attribute filters before scoring and invoke `filter_` only for candidates that pass score pruning (or in global score order when an attribute index is active without timeout). Attach a non-shared `std::make_shared<vsag::SearchProfile>()` to `profile_` and inspect `profile_->ToString()` after `SearchWithRequest` returns.

### IVF bucket routing

Passing `{"ivf":{"scan_buckets_count":N,"disable_bucket_scan":true}}` in `params_str_` runs routing-only mode and returns selected bucket IDs rather than vector labels: `GetNumElements()` is the query count, `GetDim()` is `scan_buckets_count`, `GetIds()` holds bucket IDs (`-1` for empty slots), and `GetDistances()` holds centroid distances. Candidate filters, `topk_`, range limits, reordering, and `expected_labels_` are ignored.

### IVF bucket IDs bypass

`bucket_ids_` supplies caller-chosen bucket IDs so IVF skips internal centroid routing and scans only the listed buckets:

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `bucket_ids_` | `std::vector<std::vector<int64_t>>` | `{}` | Per-query ordered bucket ID lists; empty uses standard IVF bucket routing. |

Constraints when `bucket_ids_` is non-empty:
- Supported for single-query and batched IVF KNN (`GetNumElements()` queries by `topk_` results, padded with `-1` and `+infinity`).
- Provide exactly one non-empty inner vector per query row, with unique bucket IDs in `[0, bucket_count)` ordered by caller preference.
- Incompatible with `disable_bucket_scan: true`; batched IVF KNN also rejects `distance_batch_func_` and `expected_labels_`.

### Filtering fields

Multiple enabled filters combine with logical **AND**:

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enable_attribute_filter_` | `bool` | `false` | Enables structured attribute filtering. |
| `attribute_filter_str_` | `std::string` | `""` | SQL-like filter string parsed when `enable_attribute_filter_` is `true` and `expression_` is null. |
| `expression_` | `ExprPtr` | `nullptr` | Pre-parsed attribute filter AST (`AstParse`); takes priority over `attribute_filter_str_`. |
| `enable_filter_` | `bool` | `false` | Enables custom [`Filter`](#filter) evaluation. |
| `filter_` | `FilterPtr` | `nullptr` | `Filter` instance (`CheckValid(id) == true` **keeps** `id`). |
| `enable_bitset_filter_` | `bool` | `false` | Enables [`Bitset`](#bitset) pre-filtering. |
| `bitset_filter_` | `BitsetPtr` | `nullptr` | `Bitset` mask (`Test(id) == true` **excludes** `id`). |

Pre-parse repeated attribute expressions once with `AstParse` (declared in `include/vsag/search_request.h`) using `Index::GetAttrTypeSchema()`:

```cpp
// ExprPtr AstParse(const std::string& filter_condition_str, const AttrTypeSchema* schema = nullptr);
auto expr = vsag::AstParse(R"(category = "electronics" AND price != 1000)",
                           index->GetAttrTypeSchema());
```

See [Filtering and Hybrid Search](../advanced/filtered_search.md).

### Resource & iterator fields

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `search_allocator_` | `Allocator*` | `nullptr` | Per-search temporary allocator; falls back to the index allocator when `nullptr`. |
| `enable_iterator_search_` | `bool` | `false` | Enables stateful pagination on single-query HGraph KNN. |
| `p_iter_ctx_` | `IteratorContext**` | `nullptr` | Pointer to caller's `IteratorContext*` handle (`nullptr` on first page). |
| `is_last_search_` | `bool` | `false` | Signals the final iterator step; `delete` the context once finished. |
| `expected_labels_` | `std::vector<int64_t>` | `{}` | Target IDs for missed-recall diagnosis (`Dataset::GetReasoning()`). |

See [Per-search temporary allocator](../tuning/runtime_integration.md#per-search-allocator), [Iterator Search](../scenarios/query_modes.md#iterator-search), [Missed-recall search reasoning](../tuning/diagnostics.md#search-reasoning), and runnable examples `examples/cpp/313_feature_search_allocator.cpp`, `examples/cpp/314_feature_hgraph_search_allocator.cpp`, and `examples/cpp/327_feature_search_reasoning.cpp`.

## `Filter`

Declared in `include/vsag/filter.h` (with optional concurrency extension in `include/vsag/concurrent_filter.h`). Implement `Filter` to express custom candidate predicates and hold it via `FilterPtr` (`std::shared_ptr<Filter>`).

```cpp
class Filter {
public:
    enum class Distribution { NONE = 0, RELATED_TO_VECTOR };

    virtual ~Filter() = default;
    virtual bool CheckValid(int64_t id) const = 0;               // true => KEEP id
    virtual bool CheckValid(const char* data) const;              // extra-info predicate (default true)
    virtual float ValidRatio() const;                             // pass ratio in [0, 1] (default 1.0F)
    virtual Distribution FilterDistribution() const;              // correlation hint (default NONE)
    virtual void GetValidIds(const int64_t** valid_ids, int64_t& count) const;
    virtual const uint8_t* GetValidBitmap(uint64_t* size) const;  // optional dense validity bytes
};
```

> **Polarity warning:** `Filter::CheckValid(id)` returns `true` to **keep** a candidate. By contrast, `Bitset` and `std::function<bool(int64_t)>` pre-filters on [`Index::KnnSearch`](index_class.md#knnsearch-overloads) treat `true` as **filtered out**.

| Member | Purpose |
| --- | --- |
| `CheckValid(int64_t id)` | Pure virtual ID predicate; returning `true` allows `id` into results. |
| `CheckValid(const char* data)` | Optional predicate over an element's extra-info bytes (`true` by default). |
| `ValidRatio()` | Estimated pass ratio (`1.0F` means unfiltered), guiding search traversal strategy. |
| `FilterDistribution()` | `RELATED_TO_VECTOR` hints that filter validity correlates with vector locality. |
| `GetValidIds(valid_ids, count)` | Optionally exposes an explicit array of allowed IDs. |
| `GetValidBitmap(size)` | Optionally returns a byte-per-ID validity table (`!= 0` keeps) in the checked ID space. |

For parallel search with stateful evaluators, a `Filter` subclass can also inherit `ConcurrentFilterProvider` (`include/vsag/concurrent_filter.h`) and implement `TryLease(uint32_t maximum) const` to hand out exclusive per-slot `FilterPtr` evaluators in a `ConcurrentFilterLease`. See `examples/cpp/301_feature_filter.cpp`.

## `Bitset`

Declared in `include/vsag/bitset.h` and held via `BitsetPtr` (`std::shared_ptr<Bitset>`). Used as an exclusion mask in search pre-filters and returned by [`l2_and_filtering`](types.md#utility-functions).

```cpp
static BitsetPtr Random(int64_t length);
static BitsetPtr Make();

virtual void Set(int64_t pos, bool value) = 0;
void Set(int64_t pos);                      // Set(pos, true)
virtual bool Test(int64_t pos) const = 0;
virtual uint64_t Count() = 0;               // number of bits set to true
virtual std::string Dump() = 0;
```

> When passed as `SearchRequest::bitset_filter_` or the `invalid` argument of `KnnSearch` / `RangeSearch`, `Test(id) == true` means `id` is **excluded**.

## `IteratorContext`

Declared in `include/vsag/iterator_context.h`. Opaque state handle allocated by VSAG on the first page of an iterator search so subsequent `SearchWithRequest` or `KnnSearch` calls resume traversal.

```cpp
class IteratorContext {
public:
    virtual ~IteratorContext() = default;
};
```

Initialize `vsag::IteratorContext* ctx = nullptr;`, pass `&ctx` in `SearchRequest::p_iter_ctx_` (with `enable_iterator_search_ = true`), and `delete ctx;` once pagination finishes. See [Iterator Search](../scenarios/query_modes.md#iterator-search).

## `SearchSession`

Declared in `include/vsag/search_session.h` and created via [`Index::OpenSearchSession`](index_class.md#opensearchsession). `SearchSession` provides an RAII, single-consumer continuation cursor over a fixed query (currently backed by `hgraph`):

```cpp
struct SearchSessionNextOptions {
    uint64_t max_candidates{10};
    std::string search_parameters{R"({"hgraph":{"ef_search":100}})"};
    FilterPtr filter{nullptr};
};

class SearchSession {
public:
    virtual ~SearchSession() noexcept = default;
    virtual tl::expected<DatasetPtr, Error> Next(uint64_t max_candidates) = 0;
    virtual tl::expected<DatasetPtr, Error> Next(const SearchSessionNextOptions& options) = 0;
    virtual bool HasMore() const noexcept = 0;
    virtual void Close() noexcept = 0;
};
```

- Each `Next(...)` call returns up to `max_candidates` newly delivered neighbors sorted within that page; already delivered IDs never repeat.
- `Next(options)` overrides `search_parameters` and `filter` for that call only without mutating the session's open-time defaults, and re-evaluates previously rejected undelivered vertices under the new filter.
- Do not mutate the index or call `Next` / `HasMore` / `Close` concurrently on the same session. Stop pagination when a page returns empty for your current filter as well as when `HasMore()` becomes `false`. See `examples/cpp/332_feature_search_session.cpp`.

## `SearchParam` (deprecated)

Declared in `include/vsag/search_param.h` and retained only for the deprecated `Index::KnnSearch(query, k, SearchParam&)` overload:

```cpp
struct SearchParam {  // [[deprecated("Use SearchRequest instead")]]
    bool is_iter_filter{false};
    bool is_last_search{false};
    const std::string& parameters;
    FilterPtr filter{nullptr};
    Allocator* allocator{nullptr};
    IteratorContext* iter_ctx{nullptr};
};
```

Use [`SearchRequest`](#searchrequest) and [`Index::SearchWithRequest`](index_class.md#searchwithrequest) for all new code. Note that `SearchParam::parameters` is a reference, so the backing `std::string` must outlive the search call.

## See also

- [Index](index_class.md) — `SearchWithRequest`, `OpenSearchSession`, `KnnSearch`, and `RangeSearch`.
- [Dataset](dataset.md) — constructing `query_` datasets and inspecting result metrics.
- [Auxiliary Types](types.md) — `AttributeSet` and `AttrValueType` for hybrid search.
