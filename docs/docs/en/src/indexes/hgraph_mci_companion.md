<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp
-->

# HGraph MCI Companion (Experimental)

The Maximal Clique Index (MCI) companion is an optional `[Experimental]` dense-clique overlay attached to an [HGraph](hgraph.md) (`"hgraph"`) index for highly selective ID-filtered KNN search. It shares HGraph's vector storage and routes queries whose `Filter::ValidRatio()` falls below `hgraph_valid_ratio_threshold` through dense local cliques instead of sparse graph hops.

> [!NOTE]
> **`[Experimental]` (Tier 3)** — MCI is not a standalone factory name; create the index as `"hgraph"` with `"use_mci": true`. Evaluate standard HGraph filtered traversal and `brute_force_threshold` first (see [Filtering and Hybrid Search](../advanced/filtered_search.md)), and benchmark MCI's extra build memory and mutation cost before production deployment.

| Capability | Value |
| --- | --- |
| Host index factory | `"hgraph"` with `"use_mci": true` (or any non-zero `mci_*` build parameter) |
| Tier / Status | Tier 3 — `[Experimental]` |
| Supported query path | Single-query ID-filtered `KnnSearch` via `vsag::Filter` (`ValidRatio()` hint), `Bitset`, or callback |
| Mutation support | `Build`, `Add` (incremental join/build + optional single-row retirement), `Remove` (`MARK_REMOVE` and `FORCE_REMOVE`) |
| Persistence | `Serialize` / `Deserialize` only (`SerializeStreaming` and `Index::Load` are **unsupported**) |
| Runnable examples | `examples/cpp/324_feature_hgraph_mci_companion.cpp`, `examples/cpp/333_feature_hgraph_mci_clique_retirement.cpp` |

## When to choose

- **Evaluate MCI** only when `"hgraph"` serves sustained low-selectivity ID-filtered `KnnSearch` (for example `1%`–`5%` pass rate) where sparse NSW edges disconnect and exact flat scan (`brute_force_threshold`) is too slow on large valid sets.
- **Stay on standard [HGraph](hgraph.md)** with `skip_ratio` (`0.2` default) for moderate filter pass rates (`> 10%`) or `brute_force_threshold` (`0.01`–`0.05`) when the valid ID count is small enough to scan directly.
- **Use [Attribute Filter](../advanced/filtered_search.md)** or **[Pyramid](pyramid.md)** when predicates express structured scalar expressions or `/` hierarchical path prefixes.

## Quick start

```cpp
#include <vsag/filter.h>
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
class ModuloFilter : public vsag::Filter {
public:
    ModuloFilter(int64_t divisor, int64_t total) : divisor_(divisor), total_(total) {
        for (int64_t id = 0; id < total_; ++id) {
            if (CheckValid(id)) {
                valid_ids_.push_back(id);
            }
        }
    }
    [[nodiscard]] bool CheckValid(int64_t id) const override {
        return id >= 0 && (id % divisor_ == 0);
    }
    [[nodiscard]] float ValidRatio() const override {
        return static_cast<float>(valid_ids_.size()) / static_cast<float>(total_);
    }
    void GetValidIds(const int64_t** ids, int64_t& count) const override {
        *ids = valid_ids_.data();
        count = static_cast<int64_t>(valid_ids_.size());
    }

private:
    int64_t divisor_;
    int64_t total_;
    std::vector<int64_t> valid_ids_;
};
}  // namespace

int main() {
    vsag::init();
    constexpr int64_t dim = 32;
    constexpr int64_t num_vectors = 256;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.25F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    const std::string build_json = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 200,
            "support_force_remove": true,
            "use_mci": true,
            "mci_mcs": 100,
            "mci_clique_max": 30,
            "mci_alpha": 1.2
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_json).value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(num_vectors)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    index->Build(base).value();
    index->Remove({0, 50}, vsag::RemoveMode::FORCE_REMOVE).value();

    auto filter = std::make_shared<ModuloFilter>(/*divisor=*/25, num_vectors);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    const std::string search_json = R"({
        "hgraph": {
            "ef_search": 120,
            "use_mci": true,
            "hgraph_valid_ratio_threshold": 0.1
        }
    })";
    auto res = index->KnnSearch(query, /*k=*/5, search_json, filter).value();
    std::cout << "hits=" << res->GetDim() << "\n";
    return 0;
}
```

## Build and incremental maintenance parameters

All MCI build and maintenance keys are flat fields inside `index_param` alongside standard [HGraph build parameters](hgraph.md#build-parameters). Setting `"use_mci": true` or any MCI build key (except `"mci_clique_retirement_interval": 0`) enables the companion.

### Clique construction parameters (`index_param`)

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `use_mci` | bool | `false` | Build the MCI companion alongside HGraph using the configured or default `mci_*` settings. |
| `mci_mcs` | uint64 | `200` | Positive candidate neighbor count (`> 0`) evaluated per node during clique construction. |
| `mci_clique_max` | uint64 | `50` | Minimum maximal-clique size (`>= 1`) retained by full build (lower bound, not a size cap). |
| `mci_alpha` | float | `1.2` | Clique distance-expansion pruning factor (`>= 1.0`). |
| `mci_knng_source` | string | `"hgraph"` | KNN graph used for full-build cliques: `"hgraph"` (bottom graph) or `"odescent"`. |
| `mci_clique_activation_order` | bool | `false` | Greedily order each node's incident cliques by new KNN coverage during full build (`<= 32` unchanged). |

### Incremental `Add` and `Remove` maintenance parameters (`index_param`)

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `mci_clique_retirement_interval` | uint64 | `0` | Retire redundant whole cliques when single-row `Add` reaches multiples of this physical row interval (`0` disables). |
| `mci_incremental_join_ratio_threshold` | float | `0.6` | Candidate-overlap ratio `\|KNN ∩ C\| / \|C\|` in `[0.0, 1.0]` required to join an existing clique. |
| `mci_incremental_degree_min` | uint64 | `50` | Positive floor (`>= 1`) in the incremental unique-neighbor degree target formula. |
| `mci_incremental_degree_n_divisor` | uint64 | `10000` | Positive live-count divisor (`N / divisor`) in the incremental degree target formula. |
| `mci_incremental_degree_mcs_divisor` | uint64 | `2` | Positive candidate-budget divisor (`mci_mcs / divisor`) in the incremental degree target formula. |
| `mci_incremental_clique_max` | uint64 | `50` | Clique size cap (`>= 2`) for incremental joins and new cliques (initial threshold when retirement is active). |
| `mci_delete_clique_size_threshold` | uint64 | `30` | Positive threshold: affected cliques with strictly fewer live survivors after `Remove` are retired. |
| `mci_delete_node_mct_threshold` | uint64 | `3` | Positive threshold: survivors of retired cliques with strictly fewer remaining cliques are repaired. |

### Incremental degree stopping target

During `Add` and post-delete survivor repair, MCI measures a node's degree as the deduplicated union of live neighbors across all active cliques covering that node (neither HGraph out-degree nor clique count). Joining existing cliques and building local cliques stop once the node reaches:

```text
target = (N <= 1) ? 0
       : min(N - 1,
             max(mci_incremental_degree_min,
                 min(N / mci_incremental_degree_n_divisor,
                     mci_mcs / mci_incremental_degree_mcs_divisor)))
```

Here `N` is the live vector count (including the completed HGraph insertion batch and excluding marked deletions), and integer division rounds down. Whole-clique joins can overshoot `target`, while candidate exhaustion can stop below it.

> [!WARNING]
> **Removed parameter `mci_incremental_added_mct`**: the old clique-count key `mci_incremental_added_mct` is no longer supported and is **not** ignored. Leaving it in `index_param` fails index creation with `invalid config param: mci_incremental_added_mct`. Remove it, configure `mci_incremental_degree_min`, `mci_incremental_degree_n_divisor`, and `mci_incremental_degree_mcs_divisor` instead, and rebuild snapshots produced with the removed parameter.

## Search parameters

Pass MCI and hybrid-traversal options inside the `"hgraph"` search JSON object (`mci_seed_count` is unsupported; use `mci_seed_ratio`):

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `ef_search` | int64 | required | Search candidate beam width (`>= 1`). |
| `use_mci` | bool | `true` | Enable MCI routing on MCI-built indexes (`false` forces ordinary HGraph traversal). |
| `hgraph_valid_ratio_threshold` | float | `0.05` | Selectivity cutoff (`[0.0, 1.0]`): filters with `ValidRatio()` below this route to MCI. |
| `mci_seed_ratio` | float | `0.1` | Non-negative multiplier in the baseline seed budget `ceil(sqrt(N) * mci_seed_ratio)` (minimum `1`). |
| `mci_seed_coverage` | float | `1.0` | Non-negative fraction raising seed budget to `ceil(mci_seed_coverage * valid_count)` within `mci_seed_max_count`. |
| `mci_seed_max_count` | int64 | `32768` | Valid-set size cap for `mci_seed_coverage` (`0` means unlimited; above this cap, coverage is dropped). |
| `use_hybrid_traversal` | bool | `false` | Expand HGraph edges and MCI clique members jointly in one pass instead of binary routing. |
| `hybrid_vob` | double | `0.0` | Non-negative virtual-overhead budget (`O_dist` units) bounding clique checks in hybrid traversal (`0.0` disables cap). |
| `hybrid_filter_cost_ratio` | double | `1.0` | Non-negative relative cost of one filter check to one distance check (`O_filter / O_dist`) in hybrid traversal. |
| `mci_packed_filter` | bool | `true` | Build a query-private packed bitmap from complete valid IDs for SIMD filtering on static CSR cliques. |
| `mci_batch_distance` | bool | `true` | Score up to 64 newly visited valid points per SIMD distance batch. |
| `mci_activation_cap` | uint32 | `0` | Maximum incident cliques inspected per expanded node (`0` means all; pair nonzero caps with `mci_clique_activation_order: true`). |
| `mci_hops_limit` | uint32 | `4294967295` | Maximum MCI expansion depth (`1` for seeds; nodes at the limit are scored without expanding). |
| `mci_expansion_idle_window` | uint32 | `0` | Stop MCI expansion after N consecutive expanded parents insert no new candidates (`0` disables). |
| `search_no_lock` | bool | `false` | Skip reader locks for single-thread (`parallelism: 1`) queries when caller excludes all mutations; pure MCI requires compacted CSR. |

- **Exact seed shortcut**: when the seed budget covers all valid IDs (for example `valid_count <= mci_seed_max_count` with `mci_seed_coverage: 1.0`), both routed MCI and hybrid traversal score the valid seeds directly and skip clique expansion.
- **Hybrid virtual-overhead stop**: when `use_hybrid_traversal: true` and `hybrid_vob > 0`, clique scanning for an expanded node stops once `considered * (hybrid_filter_cost_ratio + local_selectivity) >= hybrid_vob`:

```json
{
    "hgraph": {
        "ef_search": 400,
        "use_hybrid_traversal": true,
        "hybrid_vob": 32.0,
        "hybrid_filter_cost_ratio": 1.0,
        "mci_seed_ratio": 1.0,
        "mci_seed_coverage": 1.0
    }
}
```

## Lifecycle, persistence, and diagnostics

- **`Add`, `Remove`, and automatic compaction**: `Add` and `MARK_REMOVE` record incremental clique updates in immediately searchable delta tables and automatically compact delta into bidirectional CSR every 100 successful vector mutations (or on the `mci_clique_retirement_interval` schedule for single-row `Add`). `RemoveMode::FORCE_REMOVE` (`support_force_remove: true`, requiring `graph_storage_type: "flat"` without `deduplicate_storage`, duplicate groups, or `use_attribute_filter`) compacts tail slots, remaps CSR IDs, repairs under-covered survivors, and flushes automatically. No public `Flush` call is needed.
- **Persistence (`Serialize` / `Deserialize` only)**: MCI data is saved and restored inside the HGraph snapshot via `Serialize` and `Deserialize` (flushing pending single-row retirement work first, or returning `NO_ENOUGH_MEMORY` if flush allocation fails). **`SerializeStreaming`, `DeserializeStreaming`, and `Index::Load` are incompatible with `use_mci: true`**; reloading via `Deserialize` requires matching `use_mci` and non-interval `mci_*` build parameters. See [Persistence](../scenarios/persistence.md) and [RaBitQ x+y Split](../quantization/rabitq_split.md).
- **Introspection and query statistics**: `GetStats()` exposes `mci_has_index`, `mci_total_nodes`, `mci_covered_nodes`, `mci_total_clique_count`, `mci_retired_clique_count`, `mci_inactive_node_count`, `mci_total_membership_count`, `mci_avg_membership_per_node`, `mci_avg_clique_size`, `mci_max_clique_size`, and `mci_memory_usage`. Per-query `GetStatistics()` reports `mci_raw_float_csr` on direct FP32 MCI queries and `mci_hybrid_route`, `hybrid_seed_budget`, `hybrid_seeded_entries`, `hybrid_expansion_skipped`, `hybrid_expanded_nodes`, `hybrid_mci_members_considered`, `hybrid_dist_computations`, and `hybrid_mci_stopped_early` when hybrid traversal runs.
