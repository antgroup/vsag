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

### Pruning segments before opening their indexes

A **segment** is a group of vectors with its own search index. Its **summary** stores a center and radius covering all vectors in that segment and, optionally, a graph of compressed cluster centers and their covering radii. VSAG can check the summary before loading the index.

For a single dense FP32 KNN query, set `request.threshold_` to the current kth distance from previously searched segments. Leave it unset until you have k eligible hits. Use the same [distance units](../guide/core_concepts.md) throughout, including **squared** distance for `l2`. Ties at the threshold remain eligible.

1. Optionally use `vsag::balanced_kmeans_partition(base, segment_count, options)` to group input row offsets into segments whose sizes differ by at most one. Set `options.metric` to match every index (`l2`, `ip`, or `cosine`).
2. Call `vsag::SegmentSummary::Build(segment, options)` on all rows of each immutable segment. Keep the summaries resident and persist them separately with `Serialize()` and `Deserialize()`. Rebuild a summary before publishing new or changed vectors. Pass `nullptr` for a missing or stale summary to force a search.
3. Call `vsag::search_segments(summaries, request, search)`. It checks the enclosing ball first, then the 1-bit RaBitQ graph of cluster representatives. The bounds account for the distance from each decoded representative to the rows it covers. `options.graph_nodes` limits the representatives per segment (default `32`, maximum `256`, `0` disables the graph). Use `summary->Probe(request)` to inspect one segment's decision and distance bounds.
4. Open each surviving index inside the callback and forward the supplied request to `SearchWithRequest`. The cutoff tightens as hits accumulate. Return globally unique IDs and exact FP32 distances. Keep indexes that own result buffers alive until `search_segments` returns.

Without an initial cutoff, the first search uses the segment with the smallest upper bound. The remaining segments follow increasing lower bounds. Only actual eligible hits set a new cutoff. Merge earlier hits with `result.neighbors` in the caller.

The graph skips a segment only when the bounds exclude every cluster, including those covered by neighboring nodes. When loading a summary, VSAG verifies the reconstructed centers before using their covering radii. If it cannot reproduce a legacy checksum, distance pruning for that segment uses only its outer ball. Broadly overlapping clusters can still require a search of every segment. Compare `searched`, `skipped_by_ball`, `skipped_by_rabitq`, and `visited_nodes` on representative queries before increasing `graph_nodes`.

See the [runnable C++ example](https://github.com/antgroup/vsag/blob/main/examples/cpp/602_utils_segment_pruning.cpp) for separate summary storage and lazy index loading.

### Routing queries to remote segments

The **coordinator** is the database node that receives a query and merges results from other nodes. It runs `vsag::SegmentRouter` using only the summaries and optional calibration statistics. Each worker keeps its own vectors and search index.

```text
Build    Workers  →  segment IDs, versions and summaries  →  Coordinator
Search   Query    →  SegmentRouter::Select                →  segment IDs
         Database →  RPCs to the selected workers         →  merged top-k
```

`Select` accepts one dense FP32 KNN request and returns segment IDs in ascending order. The database maps IDs to workers and sends the RPCs.

1. Each worker publishes its segment ID, version, and the `Binary` from `SegmentSummary::Serialize()`. Register every live segment with `router.AddSegment(id, version, binary)`. Register `nullptr` for a missing summary so that the ID is always returned.
2. For probabilistic pruning with `l2`, load the same summaries into an offline router. Call `Calibrate(queries, topk, truth_segment_ids)` with representative queries. For each query, supply the IDs of every segment containing an exact global top-k result, including all ties at rank k.
3. Install the returned `SegmentRoutingCalibration` with `offline.SetCalibration(calibration)`. Publish the `Binary` from `offline.Serialize()`. It contains segment IDs, versions, summaries and the installed calibration statistics.
4. On the coordinator, call `vsag::SegmentRouter::Deserialize(snapshot)` once and reuse the returned router for queries. The coordinator needs no segment vectors, indexes or calibration queries. To load segments individually, use `AddSegment` for each one and call `SetCalibration` after loading the matching catalog.

```cpp
#include <vsag/vsag.h>

tl::expected<std::vector<uint64_t>, vsag::Error>
route(const vsag::SegmentRouter& router, const vsag::SearchRequest& request) {
    vsag::RoutingParameters params;
    params.confidence = 0.95;
    return router.Select(request, params);
}
```

The router ranks each segment by the minimum estimated distance to its 1-bit RaBitQ representatives. Segments without encoded representatives bypass rank pruning. For each calibration query, record the worst rank among the required segments, or rank 1 if none have encoded representatives. Sort these n ranks and take the value M at position `ceil((n + 1) * p)` (one-based) for confidence p in `(0, 1]`. The router keeps the first M ranked segments. If the position exceeds n, it keeps all ranks.

Confidence targets the probability of retaining **all** required segments for a query. Measure recall and fanout on separate queries before deployment.

`Calibrate` and `Select` use the same RaBitQ scoring path and retain the v1 summary and snapshot formats. By default, segments share the same fast Hadamard transform (FHT) signs. The router checks each model and reuses a query rotation only when the signs match. Each segment keeps its own centroid and uses its own rotation when the signs differ.

With the same v1 snapshot, FP32 query and request parameters, x86-64 and ARM64 select the same segment IDs. Rotation, normalization and distance estimation follow a fixed arithmetic order. The AVX-512 and portable implementations use the same reduction order for blocks of 32 representatives. Equal scores are ordered by segment ID.

Ranking uses the saved codes directly. If a legacy center checksum cannot be reproduced, the router keeps the calibration and still ranks that segment. An invalid snapshot checksum fails deserialization.

The router disables probabilistic pruning at the default `confidence = 1.0`, when calibration is missing, when k changes, or when a request includes a filter. A supplied `request.threshold_` still allows conservative pruning.

Use a higher version to replace a summary and `RemoveSegment(id, version)` to retire the matching version. If loading a replacement fails, the previous summary remains active. Register the new version with `nullptr` before serving changed data without its summary. Catalog changes invalidate calibration. Keep each query on a consistent catalog snapshot through RPC dispatch.

See the [C++ routing example](https://github.com/antgroup/vsag/blob/main/examples/cpp/603_utils_segment_router.cpp) for separate offline and online routers.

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
