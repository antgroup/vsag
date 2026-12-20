<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp
-->

# Multi-Tenant and Partitioned Search

Multi-tenant and partitioned search isolates tenant namespaces or hierarchical catalogs inside one shared vector index so queries never return items from outside the requested partition. VSAG's [Pyramid](../indexes/pyramid.md) index tags each vector with one or more `/`-delimited path strings (such as `"tenant_a/region_us/docs"`) and builds dedicated proximity sub-graphs along the path tree while storing each vector's encoded payload once.

| At a glance | Details |
| --- | --- |
| Recommended index | [Pyramid](../indexes/pyramid.md) (`"pyramid"`, Tier 2 — Specialized) |
| Supported `dtype` | `float32`, `float16`, `bfloat16`, `int8` (`int8` with `int8` or `pq` base quantization, non-PiPNN) |
| Metrics | `l2` (squared L2), `ip` (`1 - dot`), `cosine` (`1 - cosine_similarity`) |
| Languages | C++17+ (`Dataset::Paths` in `include/vsag/dataset.h`; `Paths` is not yet exposed in `pyvsag` or the C API) |
| Related | [Pyramid](../indexes/pyramid.md), [Filtering and Hybrid Search](../advanced/filtered_search.md), [Dense Vector Search](dense_search.md) |

## When to use Pyramid vs. filtering

| Dimension | [Pyramid](../indexes/pyramid.md) (`"pyramid"`) | [Filtering and Hybrid Search](../advanced/filtered_search.md) (`"hgraph"` / `"ivf"`) |
| --- | --- | --- |
| Query scope shape | Known `/`-delimited path prefix or union of prefixes (such as `"tenant_a"` or `"tenant_a/kb_1"`). | Ad-hoc multi-field `AND` / `OR` / negation predicates, numeric ranges (`price <= 100`), or ID bitsets. |
| Tenant isolation & recall | Dedicated sub-graph per built prefix; zero cross-tenant hops or low-selectivity recall degradation. | Shared global graph or buckets; <1% tenant pass rates require high `ef_search` or brute-force fallback. |
| Many uneven tenants | Hosts hundreds or thousands of tenants in one index; `index_min_size` keeps tiny partitions flat. | Best when selectivity varies across independent fields rather than fixed tenant trees. |
| Shared catalog items | Multi-path and multi-hierarchy vectors share one encoded vector slot across all assigned paths. | Single vector store paired with per-field attribute inverted lists or per-query bitmaps. |

If you have only a handful of large, permanently isolated tenants with independent lifecycles, maintaining one [HGraph](../indexes/hgraph.md) instance per tenant is simpler and exposes Python (`pyvsag`) bindings directly.

## Minimal working example

`Dataset::Paths` (`include/vsag/dataset.h`) attaches path assignments to both base and query datasets:

- `Paths(const std::string* paths)` assigns one `/`-delimited path per element in the default unnamed hierarchy.
- `Paths(const std::string& hierarchy_name, std::vector<std::vector<std::string>> paths)` (pass `""` for the default hierarchy) assigns one or multiple independent paths per element by value, allowing shared items to appear under multiple tenants without duplicating vector storage.

The C++17 example below builds a multi-tenant `pyramid` index that skips root graph construction (`"no_build_levels": [0]`), assigns both tenant-private and shared multi-path items, freezes the index for lock-free serving with `SetImmutable()`, and queries a single tenant prefix (see `examples/cpp/107_index_pyramid.cpp` and `examples/cpp/112_index_pyramid_multi_hierarchy.cpp`):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    vsag::init();

    constexpr int64_t kNumVectors = 600;
    constexpr int64_t kDim = 128;
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);

    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim);
    std::vector<std::vector<std::string>> tenant_paths(kNumVectors);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
        if (i % 20 == 0) {
            // Shared catalog vector visible to both tenants; payload is stored once.
            tenant_paths[i] = {"tenant_a/shared", "tenant_b/shared"};
        } else if (i % 2 == 0) {
            tenant_paths[i] = {"tenant_a/kb_docs"};
        } else {
            tenant_paths[i] = {"tenant_b/tickets"};
        }
    }
    for (float& v : vectors) {
        v = dist(rng);
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 200,
            "no_build_levels": [0],
            "index_min_size": 32,
            "build_thread_count": 4
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("pyramid", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(kNumVectors)
                    ->Dim(kDim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths("", std::move(tenant_paths))
                    ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    // Optional: freeze a read-only serving snapshot to drop per-point search locks.
    if (auto frozen = index->SetImmutable(); !frozen.has_value()) {
        std::cerr << frozen.error().message << "\n";
        return 1;
    }

    // Query everything under "tenant_a" (searches tenant_a's sub-tree only).
    std::string query_path = "tenant_a";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(kDim)
                     ->Float32Vectors(vectors.data())
                     ->Paths(&query_path)
                     ->Owner(false);
    const std::string search_params = R"({
        "pyramid": {
            "ef_search": 100,
            "subindex_ef_search": 50
        }
    })";
    auto res = index->KnnSearch(query, /*k=*/5, search_params);
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }
    for (int64_t i = 0; i < res.value()->GetDim(); ++i) {
        std::cout << "id=" << res.value()->GetIds()[i]
                  << " dist=" << res.value()->GetDistances()[i] << "\n";
    }
    return 0;
}
```

When partitioning the same collection along orthogonal axes simultaneously (for example `"site"` and `"category"`), declare `"hierarchies"` in `index_param`, attach `Paths("site", ...)` and `Paths("category", ...)` during `Build`, and select one hierarchy per query via `"hierarchies": ["site"]` inside `"pyramid"` search parameters (`examples/cpp/112_index_pyramid_multi_hierarchy.cpp`).

## Key configuration decisions

### Path tree design, `no_build_levels`, and `index_min_size`

- **0-indexed tree levels**: Level `0` is the unprefixed root, level `1` is the first segment (`"tenant_a"`), and level `2` is the second segment (`"tenant_a/kb_docs"`).
- **Skip unqueried coarse levels (`no_build_levels`)**: If every request supplies a tenant prefix, set `"no_build_levels": [0]` so Pyramid skips building a global cross-tenant root graph, cutting build time and graph RAM. If a query targets a skipped intermediate level `L > 0` (such as `"tenant_a"` when `"no_build_levels": [0, 1]`), Pyramid fans out across its built child sub-graphs and merges their results.
- **Keep tiny tenants flat (`index_min_size`)**: Partitions with fewer than `index_min_size` vectors skip graph allocation and run an exact flat scan, automatically promoting to a proximity graph once `Add` grows them to `index_min_size`.

### `ef_search` vs. `subindex_ef_search`

- **`ef_search` (required)** sets the overall candidate queue ceiling (`[1, max(100 * k, 1000)]` for `KnnSearch`) and directly controls level-`0` root graph searches.
- **`subindex_ef_search` (default `50`)** scales the adaptive beam width used inside non-root sub-graphs (`level >= 1`): `< 1,000` vectors caps at `max(1.5 * k, subindex_ef_search)`, `< 100,000` at `max(2 * k, 2 * subindex_ef_search)`, `< 1,000,000` at `max(3 * k, 4 * subindex_ef_search)`, and `>= 1,000,000` at `max(4 * k, 8 * subindex_ef_search)`, bounded above by `max(ef_search, k)`. When raising recall on tenant sub-graphs, increase **both** `ef_search` and `subindex_ef_search`.

### Duplicate vectors and unique IDs (`support_duplicate`)

- **External IDs must remain globally unique**: Even across distinct tenant paths, `Build` and `Add` reject duplicate `int64_t` labels and return them in the failed-ID vector. Namespace tenant IDs (or attach multiple paths to one shared ID) when onboarding independent tenants.
- **Duplicate vector grouping (`"support_duplicate": true`)**: When distinct IDs within a tenant share identical encoded embeddings, default graph construction (`false`) can fill neighbor lists with zero-distance duplicates. Setting `"support_duplicate": true` (matching [HGraph](../indexes/hgraph.md) duplicate-vector semantics) groups code-equivalent vectors under one representative graph node and expands all member IDs during search.

### Read-only freezing (`SetImmutable()`)

Calling `index->SetImmutable()` after `Build` or `Deserialize` permanently disables mutations (`Add` and `Remove` return errors) and replaces per-point mutexes with no-op locks, removing lock contention on high-concurrency read-only serving nodes while keeping the reverse ID map for `CalcDistanceById` and `GetDataByIds`.

## Constraints and pitfalls

- **Query path is mandatory when level `0` is skipped**: Omitting `Dataset::Paths` on a query when `0` is in `no_build_levels` fails with an invalid-argument error (`query_path is required when level0 is not built`). Do not set `root_graph_type` explicitly when `0` is in `no_build_levels`.
- **`ef_search` ceiling at `k <= 10`**: `Pyramid` validates `ef_search` in `[1, max(100 * k, 1000)]`; passing `ef_search > 1000` when `k = 10` returns an error.
- **Single-hierarchy query execution**: In multi-hierarchy indexes, pass a single named hierarchy in `"hierarchies"` (for example `"hierarchies": ["site"]`) and omit `"hierarchy_op"` (cross-hierarchy `"union"` and `"intersection"` are not yet implemented and return an error, and `"hierarchy_op"` does not accept `"single"` in JSON). Within one hierarchy, pass multiple paths on the query `Dataset` (or `"path_a|path_b"` in the legacy string overload, where `|` is a reserved union delimiter) to search a union of prefixes.
- **Deletion and path retrieval**: `Pyramid` supports `RemoveMode::MARK_REMOVE` (tombstoning) and rejects `FORCE_REMOVE`. Retrieving stored paths via `GetDataByIdsWithFlag(..., DATA_FLAG_PATH)` requires `"store_paths": true` at build time.
- **No `Attribute Filter` pushdown**: `Pyramid` supports ID filters (`Bitset`, callback, `vsag::Filter`), not `use_attribute_filter`. Combine path prefixes for coarse tenant isolation with a `vsag::Filter` for fine-grained per-item checks; see [Filtering and Hybrid Search](../advanced/filtered_search.md) and [Query Modes](query_modes.md).
