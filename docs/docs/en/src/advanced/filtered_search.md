<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Filtering and Hybrid Search

Filtered search restricts `KnnSearch` and `RangeSearch` results to vectors that satisfy a caller-supplied predicate. VSAG evaluates predicates during index traversal rather than post-filtering top-`k` results, avoiding recall loss and extra candidate fetches.

| At a glance | Summary |
| --- | --- |
| Approaches | ID filters (`Bitset`, callback, `vsag::Filter`) and structured `Attribute Filter` (`use_attribute_filter`) |
| Languages | C++ (ID and attribute filters); C API (ID filters); Python `pyvsag` (`supports()` checks only) |
| Public headers | `include/vsag/bitset.h`, `include/vsag/filter.h`, `include/vsag/attribute.h`, `include/vsag/search_request.h` |
| Related | [Extra Info](extra_info.md), [HGraph MCI Companion](../indexes/hgraph_mci_companion.md), [Iterator Search](../scenarios/query_modes.md#iterator-search), [C API](../guide/c_api.md) |

## When to use which filter

Pick the narrowest filter mechanism that matches your metadata layout:

| Approach | Input shape | Best when |
| --- | --- | --- |
| `vsag::Bitset` | Excluded-ID bitmap (`0 <= id < 2^32`) | You maintain a deletion bitmap or blocklist over 32-bit IDs and want single-bit lookups. |
| Function callback | `std::function<bool(int64_t)>` | You need inline exclusion logic over arbitrary signed 64-bit IDs without defining a class. |
| `vsag::Filter` subclass | `CheckValid(int64_t)` + `ValidRatio()` | You want inclusion polarity and selectivity hints for graph buffer sizing or fallback routing. |
| `Attribute Filter` | `AttributeSet` + SQL-like string or `ExprPtr` | You filter on named integer or string fields (`AND`, `OR`, `!(...)`, `IN`, ranges) via inverted lists. |
| [Extra Info](extra_info.md) | Fixed-size per-vector byte payload | You evaluate custom binary metadata (`CheckValid(const char*)`) in place during traversal. |

### Index support matrix

| Index | ID filter (`KnnSearch` / `RangeSearch`) | Iterator ID filter | Attribute filter | Extra Info filter |
| --- | :---: | :---: | :---: | :---: |
| [HGraph](../indexes/hgraph.md) (`"hgraph"`) | Yes (1) | Yes | Yes | Yes |
| [LazyHGraph](../indexes/lazy_hgraph.md) (`"lazy_hgraph"`) | Yes (1) | No | No | Yes |
| [IVF](../indexes/ivf.md) (`"ivf"`) | Yes (1) | No | Yes | No |
| [SINDI_V2](../indexes/sindi_v2.md) (`"sindi_v2"`) | Yes | No | No | No |
| [SINDI](../indexes/sindi.md) (`"sindi"`) | Yes | No | No | No |
| [SIMQ](../indexes/simq.md) (`"simq"`) | Yes | No | No | No |
| [Pyramid](../indexes/pyramid.md) (`"pyramid"`) | Yes | No | No | No |
| [BruteForce](../indexes/brute_force.md) (`"brute_force"`) | Yes (1) | No | Yes (2) | Yes |
| [WARP](../indexes/warp.md) (`"warp"`) | Yes (1) | No | No | No |

1. `CheckFeature(vsag::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER)` (and `index.supports("range_search_with_id_filter")`) is advertised for base quantizers `fp32`, `fp16`, `bf16`, `sq8_local`, or `sq4_local` on HGraph; `fp32`, `fp16`, or `bf16` on IVF and BruteForce; `fp32` or `bf16` on WARP; and always on LazyHGraph. Query filter capabilities at runtime via `index->CheckFeature(...)` (`SUPPORT_KNN_SEARCH_WITH_ID_FILTER`, `SUPPORT_RANGE_SEARCH_WITH_ID_FILTER`, `SUPPORT_KNN_ITERATOR_FILTER_SEARCH`, `SUPPORT_KNN_SEARCH_WITH_EX_FILTER`).
2. `BruteForce` rejects `Remove` calls when built with `"use_attribute_filter": true`.

## Truth-value polarity warning

VSAG's ID filter APIs do **not** share the same boolean polarity. Verify whether `true` drops or keeps an ID before mixing overloads:

| API | Entry point | `true` / non-zero means | Notes |
| --- | --- | --- | --- |
| C++ `vsag::Bitset` | `bitset->Set(id)` / `Test(id)` | **Excludes** `id` | Blocklist semantics; IDs are masked with `0xFFFFFFFF`. |
| C++ function callback | `callback(id)` | **Excludes** `id` | Blocklist semantics over full `int64_t` IDs. |
| C++ `vsag::Filter` | `filter->CheckValid(id)` | **Keeps** `id` | Allowlist semantics; also exposes `ValidRatio()`. |
| C API (`libvsag_c`) | `vsag_filter_create_bitmap` / `vsag_filter_fn` | **Keeps** `id` | `vsag_filter_create_id_list` takes `VSAG_FILTER_ALLOW` or `VSAG_FILTER_DENY`. |
| Python `pyvsag` | Not yet exposed on `pyvsag.Index` | N/A | `knn_search` / `range_search` omit `filter`; `analyze` requires `filter=None`. |

## ID-based filtering

`KnnSearch` and `RangeSearch` (`include/vsag/index.h`) accept `BitsetPtr`, `std::function<bool(int64_t)>`, or `FilterPtr`. The example below builds an `hgraph` index and runs all three ID filter forms to keep only odd IDs (see `examples/cpp/301_feature_filter.cpp`):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

class OddIdFilter : public vsag::Filter {
public:
    [[nodiscard]] bool CheckValid(int64_t id) const override {
        return id % 2 != 0;  // true keeps the ID
    }
    [[nodiscard]] float ValidRatio() const override {
        return 0.5F;         // ~50% of vectors pass
    }
};

int main() {
    vsag::init();
    constexpr int64_t kNumVectors = 1000;
    constexpr int64_t kDim = 32;
    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim, 0.1F);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
        vectors[i * kDim] = static_cast<float>(i) * 0.01F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"base_quantization_type": "fp16", "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base).value();

    std::vector<float> qvec(kDim, 0.25F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);
    const char* search_params = R"({"hgraph": {"ef_search": 64}})";

    // 1. Bitset filter: Set(id) marks the ID as excluded (0 <= id < 2^32).
    auto excluded = vsag::Bitset::Make();
    for (int64_t id : ids) {
        if (id % 2 == 0) {
            excluded->Set(id);
        }
    }
    auto r1 = index->KnnSearch(query, 5, search_params, excluded).value();

    // 2. Callback filter: returning true excludes the ID.
    std::function<bool(int64_t)> drop_even = [](int64_t id) { return id % 2 == 0; };
    auto r2 = index->KnnSearch(query, 5, search_params, drop_even).value();

    // 3. Filter subclass: CheckValid returning true keeps the ID.
    auto odd_filter = std::make_shared<OddIdFilter>();
    auto r3 = index->KnnSearch(query, 5, search_params, odd_filter).value();
    auto r_range = index->RangeSearch(query, /*radius=*/2.0F, search_params,
                                      odd_filter, /*limited_size=*/20).value();

    std::cout << "KNN hits: " << r3->GetDim()
              << ", Range hits: " << r_range->GetDim() << "\n";
    return 0;
}
```

Key `vsag::Filter` hooks (`include/vsag/filter.h`):

- `CheckValid(int64_t id)` (required): return `true` to keep `id`. Keep this method fast because traversal calls it per visited candidate.
- `ValidRatio()` (default `1.0F`): estimated fraction in `[0.0F, 1.0F]` of vectors that pass. Used to size candidate queues and trigger selectivity routing.
- `CheckValid(const char* data)` (default `true`): evaluates per-vector extra-info bytes when `"use_extra_info_filter": true` is set; see [Extra Info](extra_info.md) and `examples/cpp/320_feature_extra_info.cpp`.
- `GetValidIds(...)` / `GetValidBitmap(...)`: optional dense allowlist or byte-per-ID bitmap hooks that let supported searchers avoid per-candidate virtual calls.

For incremental paging over filtered results on HGraph, pass an `IteratorContext*` or use `SearchSession`; see [Iterator Search](../scenarios/query_modes.md#iterator-search).

### Python (`pyvsag`) status and C API filters

`pyvsag.Index.knn_search` and `range_search` do not yet accept a `filter` argument (`pyvsag` omits per-candidate Python callbacks to avoid acquiring the GIL during graph traversal). You can query filter capability flags from Python with `index.supports(...)`:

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
vectors = np.random.default_rng(7).random((200, dim), dtype=np.float32)
ids = np.arange(200, dtype=np.int64)
index.build(vectors=vectors, ids=ids, num_elements=200, dim=dim)

assert index.supports("knn_search_with_id_filter")
assert index.supports("range_search_with_id_filter")
```

To execute filtered searches today, use the C++ API above or the data-only filter handles in the [C API](../guide/c_api.md) (`vsag_filter_create_id_list`, `vsag_filter_create_bitmap`, `vsag_filter_create_id_range`).

## Attribute filtering (structured hybrid search)

Attribute filtering builds an inverted index over typed per-vector fields so `SearchWithRequest` can prune non-matching candidates during traversal. This feature is available in C++ on `hgraph`, `ivf`, and `brute_force` (`pyvsag` and the C API do not bind `AttributeSet` or `SearchRequest`).

### End-to-end C++ workflow

1. Enable `"use_attribute_filter": true` inside `index_param` when creating the index (do not pass `attr_params`).
2. Populate one `vsag::AttributeSet` per vector using `vsag::AttributeValue<T>` (`include/vsag/attribute.h`), attach the contiguous array via `Dataset::AttributeSets(...)`, and call `Build` or `Add`. Update attributes in place with `UpdateAttribute`.
3. Query through `SearchWithRequest` (`include/vsag/search_request.h`) using either `attribute_filter_str_` or a pre-parsed `vsag::AstParse(..., index->GetAttrTypeSchema())` expression in `request.expression_`.

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

static vsag::AttributeSet MakeRowAttrs(const std::string& category,
                                       int32_t price,
                                       const std::vector<std::string>& tags) {
    auto* cat = new vsag::AttributeValue<std::string>();
    cat->name_ = "category";
    cat->GetValue() = {category};

    auto* pr = new vsag::AttributeValue<int32_t>();
    pr->name_ = "price";
    pr->GetValue() = {price};

    auto* tg = new vsag::AttributeValue<std::string>();
    tg->name_ = "tag";
    tg->GetValue() = tags;  // multi-value field

    vsag::AttributeSet set;
    set.attrs_ = {cat, pr, tg};
    return set;
}

static void FreeRowAttrs(vsag::AttributeSet& set) {
    for (auto* attr : set.attrs_) {
        delete attr;
    }
    set.attrs_.clear();
}

int main() {
    vsag::init();
    constexpr int64_t kRows = 4;
    constexpr int64_t kDim = 8;

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 8,
        "index_param": {"use_attribute_filter": true, "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    std::vector<int64_t> ids = {10, 11, 12, 13};
    std::vector<float> vectors(kRows * kDim, 0.2F);
    std::vector<vsag::AttributeSet> sets = {
        MakeRowAttrs("electronics", 899, {"promo", "new"}),
        MakeRowAttrs("electronics", 1499, {"pro"}),
        MakeRowAttrs("books", 49, {"promo"}),
        MakeRowAttrs("electronics", 699, {"clearance"}),
    };

    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->AttributeSets(sets.data())->Owner(false);
    index->Build(base).value();
    for (auto& s : sets) {
        FreeRowAttrs(s);  // Owner(false): caller frees Attribute* entries after Build
    }

    // Update row 13's attributes in place without re-inserting its vector.
    vsag::AttributeSet updated = MakeRowAttrs("electronics", 699, {"promo"});
    if (auto up = index->UpdateAttribute(/*id=*/13, updated); !up.has_value()) {
        std::cerr << up.error().message << "\n";
        FreeRowAttrs(updated);
        return 1;
    }
    FreeRowAttrs(updated);

    std::vector<float> qvec(kDim, 0.2F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);

    // Pre-parse once against the index schema and reuse across requests.
    auto expr = vsag::AstParse(
        R"(category = "electronics" AND price <= 1000 AND multi_in(tag, "promo|new", "|"))",
        index->GetAttrTypeSchema());

    vsag::SearchRequest req;
    req.query_ = query;
    req.mode_ = vsag::SearchMode::KNN_SEARCH;
    req.topk_ = 5;
    req.params_str_ = R"({"hgraph": {"ef_search": 64}})";
    req.enable_attribute_filter_ = true;
    req.expression_ = expr;  // or set req.attribute_filter_str_ directly

    auto res = index->SearchWithRequest(req).value();
    for (int64_t i = 0; i < res->GetDim(); ++i) {
        std::cout << "id=" << res->GetIds()[i] << " dist=" << res->GetDistances()[i] << "\n";
    }
    return 0;
}
```

### Attribute types and expression syntax

| Element | Supported forms | Rules and examples |
| --- | --- | --- |
| Field value types | `int8_t`, `int16_t`, `int32_t`, `int64_t`, `uint8_t`, `uint16_t`, `uint32_t`, `uint64_t`, `std::string` | Every `AttributeValue<T>` stores a `std::vector<T>` (scalar or multi-value). Float fields are not supported, though numeric comparisons accept float literals. |
| Numeric comparison | `=`, `!=`, `<`, `<=`, `>`, `>=` (with `+`, `-`, `*`, `/`) | `price <= 999.5`, `(end_ts - start_ts) > 3600`. |
| String comparison | `=`, `!=` | Always use double quotes: `category = "electronics"`. Single quotes are rejected. |
| Logical & grouping | `AND` (`and`, `&&`), `OR` (`or`, `\|\|`), `!(expr)`, `(...)` | Negation requires prefix `!(...)`, for example `!(status = "archived")`. |
| Bracket set predicates | `field IN [...]`, `field NOT_IN [...]` | Integer or double-quoted lists: `id IN [1, 2, 3]`, `tag NOT_IN ["old", "draft"]`. |
| Pipe-string predicates | `multi_in(field, "a\|b", "\|")`, `multi_notin(...)` | Pipe-delimited literal string (`"\|"` argument optional). Matches if any value in a multi-value field is listed. |

Keywords `IN` / `in` / `MULTI_IN` / `multi_in` and `NOT_IN` / `not_in` / `NOTIN` / `notin` / `MULTI_NOTIN` / `multi_notin` are interchangeable aliases within their respective bracket or function syntax. FastBitset-backed attribute indexes also accept the specialized integer predicate `region_filter(type_field, region_field, residence_field, "10|20", "30", "40")`.

### Combining ID and attribute filters

`SearchRequest` combines all enabled filters with logical `AND`:

```cpp
vsag::SearchRequest req;
req.query_ = query;
req.mode_ = vsag::SearchMode::KNN_SEARCH;
req.topk_ = 10;
req.params_str_ = R"({"hgraph": {"ef_search": 200}})";
req.enable_attribute_filter_ = true;
req.attribute_filter_str_ = R"(category = "electronics" AND price <= 1000)";
req.enable_filter_ = true;
req.filter_ = std::make_shared<OddIdFilter>();
// On HGraph and Pyramid, req.enable_bitset_filter_ / req.bitset_filter_ can also be combined.
auto res = index->SearchWithRequest(req).value();
```

On `ivf` and `brute_force`, pass ID predicates inside `SearchRequest` through `req.filter_` (`req.bitset_filter_` is consumed only by `hgraph` and `pyramid`).

For HGraph, set `enable_filter_` to use a callback. When reusing a request, clearing that flag disables the callback even when `filter_` still points to it. An enabled request bitset excludes external labels. KNN and range scans apply all enabled filters before selecting results. If an older ODescent build omitted attributes, rebuild with the original attribute sets and `use_attribute_filter` enabled.

## High-selectivity tuning and constraints

When a filter keeps less than ~5% of the index, standard graph beam search expands many disqualified neighbors and recall drops unless you tune traversal:

- **Raise `ef_search` moderately** when pass rates stay above ~2–5%.
- **Enable HGraph `brute_force_threshold`** for selective `vsag::Filter` queries: set `"brute_force_threshold"` (for example `0.01` to `0.05`) inside `"hgraph"` search parameters. Whenever `Filter::ValidRatio() <= brute_force_threshold`, HGraph skips graph traversal and runs an exact scan over valid vectors. See [HGraph](../indexes/hgraph.md#brute-force-fallback-under-highly-selective-filters-brute_force_threshold) and `examples/cpp/322_feature_hgraph_brute_force_threshold.cpp`.
- **Evaluate [HGraph MCI Companion](../indexes/hgraph_mci_companion.md) (Experimental, Tier 3)** only for heavy, sustained low-selectivity ID-filter workloads on HGraph (`"use_mci": true`, routed below `"hgraph_valid_ratio_threshold"`). Benchmark build memory and mutation overhead before adopting MCI in production (`examples/cpp/324_feature_hgraph_mci_companion.cpp`).

### Hard constraints and pitfalls

- **`Bitset` low-32-bit ID mask**: When used as a search filter, `vsag::Bitset` masks each vector ID with `0xFFFFFFFF`. Any two IDs sharing the same low 32 bits (including IDs `>= 2^32`) collide. Keep IDs in `[0, 2^32)` for `Bitset`, or use `std::function<bool(int64_t)>` / `vsag::Filter`.
- **`BruteForce` deletion with `use_attribute_filter`**: `BruteForce` does not support `Remove` when `"use_attribute_filter": true` is enabled. Rebuild the index to purge deleted rows, or use `HGraph` / `IVF`.
- **`AstParse` schema lifetime**: `index->GetAttrTypeSchema()` returns a pointer borrowed from `index` (`nullptr` when attribute filtering is off). Do not retain the schema pointer past the `Index` lifetime, and treat shared `ExprPtr` instances as immutable during concurrent searches.
- **Attribute schema locking and `Dataset::Owner`**: Field `(name, type)` pairs lock on first insert (only IVF's three-argument `UpdateAttribute(id, new_attrs, origin_attrs)` can add unseen fields later). With `Dataset::Owner(true)` (default), `Dataset` deletes both the `AttributeSet[]` array and each `Attribute*`; with `Owner(false)`, the caller must free them after `Build` or `Add`.
- **Result count and `RangeSearch` limits**: Single-query `result->GetDim()` can be smaller than `topk` when fewer vectors match (batched `HGraph`/`IVF` `KnnSearch` pads missing slots with `id = -1` and `distance = +inf`). In `RangeSearch`, `limited_size == 0` returns an error; pass `-1` for no cap or a positive integer to bound memory. HGraph iterator search (`enable_iterator_search_ = true`) supports ID filters only and rejects `enable_attribute_filter_ = true`.
