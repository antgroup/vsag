<!-- vsag-doc
tier: 2
category: index
status: specialized
languages: cpp
-->

# Pyramid

Pyramid is VSAG's path-partitioned hierarchical proximity-graph index for multi-tenant and catalog-scoped dense search. Each vector can belong to one or multiple `/`-delimited paths (such as `"tenant_a/region_us/docs"`), and Pyramid maintains dedicated sub-graphs along the path tree while storing each vector's encoded payload once.

| Capability | Value |
| --- | --- |
| Factory name | `"pyramid"` |
| Tier / Status | Tier 2 — Specialized (C++17+ via `Dataset::Paths`) |
| Supported `dtype` | `float32`, `float16`, `bfloat16` |
| Supported `metric_type` | `l2`, `ip`, `cosine` |
| Base quantizers | `fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `sq8_local`, `sq4_local`, `pq`, `pqfs`, `rabitq`, `saq`, `tq` |
| Operations | `Build`, `Train`, `Add`, `Remove` (`MARK_REMOVE` only), `UpdateExtraInfo`, `KnnSearch`, `RangeSearch`, `CalcDistanceById`, `Clone`, `ExportModel`, `SetImmutable` |
| Persistence | `SerializeStreaming` / `Index::Load` (except with `pipnn_incremental_add: true`) and `Serialize` / `Deserialize` |

## When to choose

- **Choose Pyramid** for multi-tenant services or hierarchical tag catalogs where queries scope strictly to a known `/`-delimited path prefix (or union of prefixes) and must avoid cross-tenant graph hops; see [Multi-Tenant and Partitioned Search](../scenarios/multi_tenant_search.md).
- **Choose [HGraph](hgraph.md)** when queries span the entire collection, use ad-hoc multi-field boolean/numeric [Attribute Filters](../advanced/filtered_search.md), require `dtype: "int8"`, or run from Python (`pyvsag`).
- **Choose per-tenant HGraph instances** when you have only a handful of large tenants with independent lifecycles and snapshots.

## Quick start

`Dataset::Paths` (`include/vsag/dataset.h`) attaches `/`-delimited path assignments to both base and query datasets. Skipping level `0` (`"no_build_levels": [0]`) avoids building a global cross-tenant root graph when every query supplies a tenant prefix.

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 400;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.1F);
    std::vector<std::string> paths(num_vectors);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        paths[i] = (i % 2 == 0) ? "tenant_a/docs" : "tenant_b/tickets";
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

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Paths(paths.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    if (auto res = index->Build(base); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    std::string query_path = "tenant_a";
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(vectors.data())
        ->Paths(&query_path)
        ->Owner(false);
    auto result = index->KnnSearch(
        query, /*topk=*/5, R"({"pyramid": {"ef_search": 100, "subindex_ef_search": 50}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Runnable examples

- Single-hierarchy and multi-hierarchy path search: `examples/cpp/107_index_pyramid.cpp` and `examples/cpp/112_index_pyramid_multi_hierarchy.cpp`.
- Streaming single-file persistence (`SerializeStreaming` / `Index::Load`) and search tuning: `examples/cpp/403_persistent_streaming_load.cpp` and `examples/cpp/328_feature_autotune_existing_pyramid.cpp`.
- Experimental 3+5 fused RaBitQ split with memory or disk supplements: `examples/cpp/115_index_pyramid_fused_split.cpp`.

## Build parameters

All Pyramid build options belong inside the required `index_param` object (`Factory::CreateIndex("pyramid", ...)` rejects configurations without `index_param`). Common fields (`dtype`, `metric_type`, `dim`, and optional `extra_info_size`) stay at the top level. Experimental Tier 3 build keys (`pipnn_*`, `adaptive_pruning*`, `rabitq_fused_*`, `fast_encode_rabitq*`, and MRLE split) are listed in [Experimental and advanced parameters (Tier 3)](#experimental-and-advanced-parameters-tier-3).

### Hierarchy and graph topology

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `hierarchies` | array | `[]` | Named trees (`"site"` or `{"name": "category", ...}` overriding `max_degree`, `ef_construction`, `alpha`, `no_build_levels`, `index_min_size`, `root_graph_type`). |
| `no_build_levels` | int[] | `[]` | 0-indexed tree levels (`0` is root) that skip graph construction; queries at skipped intermediate levels fan out to built descendants. |
| `index_min_size` | int | `0` | Minimum partition size to build a sub-graph; smaller partitions stay flat and promote automatically when `Add` grows them. |
| `root_graph_type` | string | `"single_layer"` | Root layout: `"single_layer"` (sparse) or `"multi_layer"` (flat/compressed bottom + routing layers; `nsw`/`pipnn` only; omit if `0` is in `no_build_levels`). |
| `graph_type` | string | `"nsw"` | Sub-graph builder: `"nsw"` (incremental insertion), `"odescent"` (batch refinement), or experimental `"pipnn"`. |
| `graph_storage_type` | string | `"flat"` | Bottom-graph layout for `"multi_layer"` roots: `"flat"` or `"compressed"` (`max_degree <= 255`); single-layer roots and child graphs stay sparse. |
| `max_degree` | int | `64` | Maximum out-degree per node (`> 0`; `"multi_layer"` requires `> 1`) within each sub-graph. |
| `ef_construction` | int | `400` | Build candidate beam width (`> 0`) for `"nsw"` construction. |
| `alpha` | float | `1.2` | Relative-neighborhood pruning factor (`> 0`; PiPNN requires `>= 1.0`). |
| `build_thread_count` | int | `1` | Parallel build worker threads (`> 1` also attaches an internal thread pool enabling search `parallelism`). |
| `graph_iter_turn` | int | `30` | `odescent` only: neighbor refinement iteration rounds. |
| `neighbor_sample_rate` | float | `0.2` | `odescent` only: fraction of neighbors sampled per refinement round. |
| `min_in_degree` | int | `1` | `odescent` only: minimum incoming degree enforced during refinement. |
| `build_block_size` | int | `10000` | Points per `odescent` build block (also sizes `"multi_layer"` root routing blocks under `pipnn`). |

### Storage, quantization, and lifecycle options

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | Traversal quantizer (`fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `sq8_local`, `sq4_local`, `pq`, `pqfs`, `rabitq`, `saq`, `tq`); see [Quantization](../quantization/). |
| `use_reorder` | bool | `false` | Retain high-precision codes to rescore coarse search candidates before returning top-`k`. |
| `precise_quantization_type` | string | `"fp32"` | Reorder quantizer when `use_reorder: true` (set `"rabitq"` with `rabitq_bits_per_dim_precise` for [RaBitQ x+y Split](../quantization/rabitq_split.md)). |
| `base_io_type`, `precise_io_type` | string | `"block_memory_io"` | Storage backend: `block_memory_io`, `memory_io`, `buffer_io`, `async_io`, `uring_io`, or `mmap_io`. |
| `base_file_path`, `precise_file_path` | string | `"./default_file_path"` | Backing file path when the matching `*_io_type` uses disk storage. |
| `base_supplement_io_type` | string | unset | IO backend for RaBitQ `x+y` split supplements (`block_memory_io`, `async_io`, or `buffer_io`; defaults to `base_io_type`; `uring_io` unsupported). |
| `base_supplement_file_path` | string | derived | File path when `base_supplement_io_type` uses disk storage. |
| `base_pq_dim` | int | `1` | Subspace count for `pq` or `pqfs`; must divide `dim`. |
| `rabitq_bits_per_dim_base` | int | `1` | RaBitQ base bits per dimension (`[1, 8]`), or filter bits `x` in RaBitQ `x+y` split. |
| `rabitq_bits_per_dim_precise` | int | unset | Supplement bits `y` for RaBitQ `x+y` split (`x + y <= 8`; requires `use_reorder: true` and `precise_quantization_type: "rabitq"`). |
| `rabitq_bits_per_dim_query` | uint32 | `32` | Query bit width for RaBitQ (`4` or `32`; split storage requires `32`). |
| `rabitq_pca_dim` | uint32 | `0` | Optional PCA dimension before RaBitQ encoding (`0` disables PCA; unsupported with fused split). |
| `rabitq_use_fht` | bool | `false` | Use Fast Hadamard Transform rotation instead of random orthogonal rotation in RaBitQ. |
| `rabitq_error_rate` | float | `1.9` | Positive lower-bound error multiplier applied during RaBitQ base and precise encoding. |
| `saq_avg_bits` | float | `4.0` | Average bits per dimension for `saq`, in `[1.0, 8.0]`. |
| `saq_segment_count` | int | `0` | Segment count for `saq` (`0` selects segment boundaries automatically). |
| `saq_random_rotation` | bool | `true` | Apply an independent orthogonal random rotation per `saq` segment. |
| `tq_chain` | string | unset | Transform chain (for example `"mrle, rabitq"`); valid only when `base_quantization_type: "tq"`. |
| `mrle_dim` | int | `0` | Prefix dimension retained by MRLE in `tq_chain` (`[0, dim]`; `0` keeps `dim`). |
| `store_raw_vector` | bool | `false` | Retain raw `fp32` vectors for `GetRawVectorByIds` and exact distance-by-ID lookups. |
| `store_paths` | bool | `false` | Global switch persisting original input paths across all hierarchies for `GetDataByIdsWithFlag(..., DATA_FLAG_PATH)`. |
| `support_duplicate` | bool | `false` | Group identical encoded vectors under one sub-graph node while preserving distinct external IDs (aligned with [HGraph](hgraph.md)). |
| `persist_source_id` | bool | `false` | Persist `Dataset::SourceID` entries in `Serialize` snapshots for [Build Cache](../scenarios/index_lifecycle.md#build-cache) warm builds. |
| `extra_info` | object | `block_memory_io` | IO config (`{"io_params": {"type": "..."}}`) for per-node extra info when top-level `extra_info_size > 0`. |

### Input types, multi-path assignments, and duplicate grouping

- **Half-precision inputs (`dtype: "float16"` / `"bfloat16"`)**: pass packed 16-bit bit patterns via `Dataset::Float16Vectors` across `Build`, `Add`, search, and `CalcDistanceById(DatasetPtr, ...)` (the `const float*` distance overloads accept `float32` indexes only). Input `dtype` is independent of `base_quantization_type` (`"fp16"` / `"bf16"`).
- **Named hierarchies and multi-path items**: attach per-hierarchy paths via `Dataset::Paths(name, const std::string*)` or assign multiple paths to one vector via `Dataset::Paths(name, std::vector<std::vector<std::string>>)` (pass `""` for the default unnamed hierarchy; an inner `{""}` attaches to the root, while an empty inner `{}` is invalid). With `store_paths: true`, retrieve all paths via `data->GetPaths(name, out_nested_vec)` on the `Dataset` returned by `GetDataByIdsWithFlag(..., DATA_FLAG_ID | DATA_FLAG_PATH)` (`GetPaths(name)` returns `nullptr` if any requested ID has zero or multiple paths).
- **Duplicate vector grouping (`support_duplicate: true`)**: consistent with [HGraph](hgraph.md), enabling `support_duplicate: true` merges vectors whose encoded construction codes match under one representative node per sub-graph so duplicate embeddings do not crowd out diverse neighbors, expanding all member IDs at query time. External IDs must still be globally unique across the index, and HGraph-only `deduplicate_storage` / `duplicate_distance_threshold` keys are not exposed on Pyramid (`support_duplicate` cannot combine with `pipnn_incremental_add: true`).
- **NSW Build Cache (`ExportCache` / `ImportCache`)**: with `graph_type: "nsw"`, `persist_source_id: true`, unique `Dataset::SourceID` labels, and `>= 80%` overlap (including per-graph membership overlap when `support_duplicate: true`), `ImportCache` warm-starts `Build`; otherwise Pyramid falls back cleanly to a cold build.

## Search parameters

Pass runtime options inside `"pyramid"`. An optional root-level `"threshold"` float (sibling of `"pyramid"`) discards `KnnSearch` results whose distance exceeds that bound (`enable_reorder` in search JSON is ignored; reordering is controlled by build-time `use_reorder`).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `ef_search` | int | required | Candidate beam ceiling (`[1, max(100 * topk, 1000)]` on `KnnSearch`) and level-`0` root search width. |
| `subindex_ef_search` | int | `50` | Base beam width scaled adaptively (`1x`–`8x` by sub-graph size) on non-root sub-graphs, capped by `max(ef_search, topk)`. |
| `hops_limit` | uint32 | unlimited | Per-graph KNN expansion hop cap (`[0, 2^32 - 1]`); ignored unless `> ef_search` (does not cap root routing layers or flat scans). |
| `factor` | float | unset | Positive KNN reorder cap multiplier; when `> 1.0`, caps merged candidates sent to reorder at `min(max(ef_search, topk), floor(topk * factor))`. |
| `parallelism` | int | `1` | Maximum routed sub-graphs searched concurrently (`<= 0` clamps to `1`; requires an `Engine` thread pool or `build_thread_count > 1`). |
| `timeout_ms` | int | unlimited | Soft per-query timeout in milliseconds checked during traversal and between reorder batches (omit to disable; `0` times out immediately). |
| `hierarchies` | string[] | `[]` | Named hierarchy to query (for example `["site"]`); omit or pass default paths when using a single unnamed hierarchy. |
| `hierarchy_op` | string | single | Cross-hierarchy combiner (`"union"` or `"intersection"` with 2+ `hierarchies`); parsed, but multi-hierarchy search execution is not yet implemented and returns an error. |
| `rabitq_one_bit_search` | bool | auto | Enable RaBitQ lower-bound safety screening (defaults to `true` when `use_reorder: true` with RaBitQ split base codes, else `false`). |
| `rabitq_error_rate` | float | `1.9` | Positive per-query override for the RaBitQ lower-bound error multiplier. |

- **Querying path unions**: within one hierarchy, pass multiple atomic paths per query via `Dataset::Paths(name, std::vector<std::vector<std::string>>{{"path_a", "path_b"}})` (allows literal `|` inside segments), or use `"path_a|path_b"` in the legacy `const std::string*` overload where `|` is a reserved union delimiter. Results deduplicate shared vectors by keeping the smallest distance.

## How it works

![Pyramid overview](../figures/indexes/pyramid-overview.svg)

Pyramid organizes vectors into one or more `/`-delimited prefix trees while storing each vector's encoded payload and external ID once in shared flat storage. Every prefix node not excluded by `no_build_levels` and containing at least `index_min_size` vectors maintains its own proximity sub-graph built via `nsw`, `odescent`, or `pipnn` (smaller nodes remain flat and promote automatically as `Add` grows them). At query time, Pyramid resolves the query path(s) to the matching sub-graph(s) (or fans out to built child sub-graphs when an intermediate level was skipped), runs bounded beam search (`ef_search` / `subindex_ef_search`) concurrently across up to `parallelism` sub-graphs, merges deduplicated candidates, and optionally rescores them against `precise_quantization_type`.

## Constraints and pitfalls

- **`ef_search` is mandatory and upper-bounded**: omitting `ef_search` fails parsing, and `KnnSearch` enforces `1 <= ef_search <= max(100 * topk, 1000)` (so at `topk = 10`, values above `1000` are rejected). Raise both `ef_search` and `subindex_ef_search` when tuning non-root sub-graph recall.
- **Skipped root requires query paths**: when `0` is in `no_build_levels`, omitting `Dataset::Paths` on a query returns an invalid-argument error, and `root_graph_type` must not be set explicitly. Also note `"multi_layer"` roots do not support `graph_type: "odescent"`.
- **Freeze read-only serving snapshots with `SetImmutable()`**: calling `SetImmutable()` (before or after deserialization, without changing the serialized format) permanently rejects further writes and replaces per-vector mutexes with no-op locks, while retaining the reverse ID map for fast `CalcDistanceById` and `GetDataByIds` lookups.
- **Mark-remove only and label `0` semantics**: `Remove` supports `RemoveMode::MARK_REMOVE` (tombstoning without reclaiming memory until rebuild) and rejects `FORCE_REMOVE`. Label `0` is a valid external ID (`CheckIdExist(0)` returns `false` until inserted, and `CalcDistanceById` errors on missing or mark-removed IDs).
- **Filtering and diagnostics**: Pyramid supports ID filters (`Bitset`, callback, `vsag::Filter`) rather than `use_attribute_filter` or `use_extra_info_filter`. Use C++ `GetStats()` and path-carrying `AnalyzeIndexBySearch` for tree and recall inspection (`pyvsag-analyze-index` targets HGraph only); see [Index Diagnosis](../tuning/diagnostics.md#index-diagnosis) and [Graph Enhancement](enhance_graph.md).

## Experimental and advanced parameters (Tier 3)

> [!NOTE]
> Everything in this section is **`[Experimental]`** (Tier 3). Validate recall, build cost, and snapshot compatibility on your own workload before enabling these options.

### PiPNN batch and incremental construction

**[Experimental]** Setting `graph_type: "pipnn"` batch-builds all constructed path graphs (and `"multi_layer"` root routing layers) for dense `float32`, `float16`, or `bfloat16` inputs (`ef_construction` is unused; `alpha >= 1.0` controls pruning; per-hierarchy `max_degree` and `alpha` overrides still apply). PiPNN also supports versioned `ExportCache` / `ImportCache` reservoir reuse on non-duplicate graphs; see [PiPNN reservoir cache](../scenarios/index_lifecycle.md#pipnn-reservoir-cache).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `pipnn_leaf_neighbor_count` | int | `5` | Primary build-quality knob: nearest candidates contributed per point per leaf (undersized leaves use at least `4`). |
| `pipnn_fanout` | int[] | `[10, 2]` | Nearest leader partitions joined at successive PiPNN tree levels. |
| `pipnn_max_leaf_size` | int | `1024` | Maximum points per partition leaf before splitting. |
| `pipnn_min_leaf_size` | int | `64` | Target leaf floor when merging undersized partitions. |
| `pipnn_leader_sample_rate` | float | `0.005` | Leader sampling ratio per partition (clamped to `[2, 1000]` and partition size). |
| `pipnn_hash_plane_count` | int | `12` | Directional hash bits (`[1, 15]`; requires `max_degree <= 2^pipnn_hash_plane_count`). |
| `pipnn_reservoir_size` | int | `64` | Pre-pruning candidate slots per point (effective floor is `max_degree`). |
| `pipnn_build_quantization_type` | string | `"fp32"` | Initial build precision: `"fp32"`, `"sq8_local"`, or `"rabitq"` (quantized modes require `dim <= 65535` and `pipnn_incremental_add: false`). |
| `pipnn_incremental_add` | bool | `false` | Persist PiPNN partition state for `float32` incremental `Add` (incompatible with `SerializeStreaming` and `support_duplicate`). |
| `pipnn_add_use_codes` | bool | `false` | Use stored symmetric quantized codes (or `store_raw_vector: true` for plain RaBitQ) during incremental PiPNN `Add`, dropping historical FP32 rows. |
| `pipnn_adaptive_pruning` | bool | `false` | Enable L2-only dynamic-`alpha` pruning across batch-built PiPNN path and root routing graphs (`adaptive_pruning` must stay `false`). |
| `pipnn_adaptive_pruning_adjust_step` | float | `0.06` | Non-negative `alpha` step for `pipnn_adaptive_pruning` (`alpha >= 1.0`, `alpha - 2 * step > 0`). |

On a `"multi_layer"` PiPNN root, if an unfiltered `KnnSearch` reaches fewer than `k` candidates from its initial bottom entry, standard graph search retries unvisited neighbors of that entry in the lowest routing layer before reordering (skipped when a distance `threshold`, `timeout_ms`, an active `hops_limit`, or duplicate expansion applies).

### Experimental adaptive NSW pruning

**[Experimental]** Reuses the multi-pass L2 neighbor selector documented in [Adaptive neighbor pruning](adaptive_pruning.md) across all NSW bottom sub-graphs (including `"single_layer"` roots, `"multi_layer"` bottom graphs, and flat nodes once promoted). Requires `graph_type: "nsw"`, `metric_type: "l2"`, and no non-empty imported Build Cache; routing layers keep fixed `alpha`, and reloading a snapshot requires matching `adaptive_pruning*` and `alpha` values.

```json
{
    "graph_type": "nsw",
    "alpha": 1.06,
    "adaptive_pruning": true,
    "adaptive_pruning_adjust_step": 0.06,
    "adaptive_pruning_apply_to_reverse": true,
    "adaptive_pruning_apply_to_upper": false
}
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `adaptive_pruning` | bool | `false` | Enable multi-pass L2 adaptive neighbor selection on NSW bottom sub-graphs. |
| `adaptive_pruning_adjust_step` | float | `0.06` | Non-negative `alpha` step delta (`alpha - 2 * step > 0`, finite `alpha + 3 * step`). |
| `adaptive_pruning_apply_to_reverse` | bool | `false` | Also re-prune overflowing reverse neighbor lists around existing neighbors. |
| `adaptive_pruning_apply_to_upper` | bool | `false` | Reserved flag; `true` is rejected during parameter validation. |

### Pyramid fused split

**[Experimental]** Setting `rabitq_fused_datacell: true` packs the root graph's `flat` adjacency (`max_degree` neighbors), external label, cluster ID, and `x`-bit RaBitQ filter code (`1 <= x <= 4`, `x + y <= 8`) into one cache-aligned in-memory record while keeping `y`-bit supplement codes separate in RAM or on disk (`"external_supplement"` is Pyramid's only fused layout; in multi-hierarchy configs, the lexicographically first root owns the fused records, while path sub-graphs keep their own adjacency and share the codes). Requires `l2` or `ip`, `use_reorder: true`, in-memory `base_io_type` (`memory_io` or `block_memory_io`), `rabitq_pca_dim: 0`, and plain `"rabitq"` (no `tq_chain`).

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `rabitq_fused_datacell` | bool | `false` | Fuse flat root adjacency, label, cluster ID, and RaBitQ filter bits in memory (`l2` / `ip` only). |
| `rabitq_fused_layout` | string | `"external_supplement"` | Fused supplement layout; Pyramid supports `"external_supplement"` only (requires `rabitq_fused_datacell: true`). |
| `rabitq_fused_train_type` | string | `"kmeans"` | Fused 16-centroid trainer: `"kmeans"` or `"e_means"` (requires `rabitq_fused_datacell: true`). |
| `fast_encode_rabitq` | bool | `true` | Use fast coordinate-refinement multi-bit RaBitQ encoding (`false` selects exact encoding). |
| `fast_encode_rabitq_rounds` | int | `6` | Refinement rounds for `fast_encode_rabitq`, in `[1, 32]`. |

Example 3+5 fused build configuration (`examples/cpp/115_index_pyramid_fused_split.cpp`):

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 64,
    "index_param": {
        "graph_type": "pipnn",
        "root_graph_type": "multi_layer",
        "graph_storage_type": "flat",
        "max_degree": 64,
        "no_build_levels": [1],
        "index_min_size": 8,
        "build_thread_count": 4,
        "base_io_type": "block_memory_io",
        "use_reorder": true,
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_use_fht": true,
        "rabitq_fused_datacell": true,
        "rabitq_fused_layout": "external_supplement"
    }
}
```

To place the 5-bit supplements on disk when deserializing a serialized snapshot, add `"base_supplement_io_type": "async_io"` (or `"buffer_io"`) and a dedicated `"base_supplement_file_path"` to the destination index's `index_param` before calling `Deserialize`, then query root KNN (omitting query paths) with `{"pyramid": {"ef_search": 128, "rabitq_one_bit_search": true}}`; see [RaBitQ x+y Split](../quantization/rabitq_split.md).

### MRLE with split RaBitQ

**[Experimental]** For Matryoshka Representation Learning embeddings trained for prefix truncation, Pyramid can truncate dimensions via `tq_chain: "mrle, rabitq"` before encoding `x+y` split RaBitQ filter and supplement planes:

```json
{
    "base_quantization_type": "tq",
    "tq_chain": "mrle, rabitq",
    "mrle_dim": 1280,
    "precise_quantization_type": "rabitq",
    "rabitq_bits_per_dim_base": 3,
    "rabitq_bits_per_dim_precise": 5,
    "use_reorder": true
}
```

Both the 3-bit traversal plane and 5-bit reorder supplement encode the same `mrle_dim`-truncated vector, and flat-to-graph promotion uses split code-to-code distances without retaining raw `fp32` vectors (enable `store_raw_vector: true` if `GetRawVectorByIds` or decodable analyzer metrics are required). Only use `mrle_dim < dim` on embeddings explicitly trained for prefix dimensions.
