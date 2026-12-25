<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# HGraph

HGraph is VSAG's default hierarchical proximity-graph index for dense vector similarity search. It pairs layered graph navigation with configurable vector quantization, optional high-precision reranking, and incremental updates.

| Capability | Value |
| --- | --- |
| Factory name | `"hgraph"` |
| Tier / Status | Tier 1 — Recommended default |
| Supported `dtype` | `float32`, `float16`, `bfloat16`, `int8` |
| Supported `metric_type` | `l2`, `ip`, `cosine` |
| Base quantizers | `fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `sq8_local`, `sq4_local`, `pq`, `pqfs`, `rabitq`, `saq`, `tq` |
| Operations | `Build`, `Train`, `Add`, `UpdateId`, `UpdateVector`, `UpdateExtraInfo`, `UpdateAttribute`, `Remove`, `Merge`, `KnnSearch`, `RangeSearch`, `Tune` |
| Persistence | `SerializeStreaming` / `Index::Load` (except with `use_mci: true` or `pipnn_incremental_add: true`) and `Serialize` / `Deserialize` |

## When to choose

- **Choose HGraph** for dense single-vector collections (typically 64–4096 dimensions, thousands to hundreds of millions of vectors) that need low latency, high recall, memory compression with optional reranking, or online `Add` and `Remove` updates.
- **Choose [LazyHGraph](lazy_hgraph.md)** for tiny `float32` collections that start with exact flat scans and convert to HGraph only after crossing a size threshold.
- **Choose [IVF](ivf.md)** for coarse-partitioned batch scans or SSD-bound workloads where queries inspect fixed buckets instead of random graph hops.
- **Choose [SINDI_V2](sindi_v2.md)** for sparse term-weight vectors, **[SIMQ](simq.md)** for multi-vector token sets scored with MaxSim, or **[Pyramid](pyramid.md)** when queries scope by `/` hierarchical path prefixes.

## Quick start

The snippets below use a production-ready layout: in-memory `sq8` base codes for fast graph traversal plus `fp16` precise codes (`use_reorder: true`) to recover accuracy.

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 1000;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.1F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 400
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, /*topk=*/10, R"({"hgraph": {"ef_search": 100}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 1000
rng = np.random.default_rng(42)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": True,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 400,
    },
})

index = pyvsag.Index("hgraph", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=vectors[0],
    k=10,
    parameters=json.dumps({"hgraph": {"ef_search": 100}}),
)
print(hit_ids, hit_dists)
```

### Runnable examples

- Basic `float32` build and search: `examples/cpp/103_index_hgraph.cpp` and `examples/python/103_index_hgraph.py`.
- Disk-backed precise reranking with a block read cache: `examples/cpp/406_feature_read_cache.cpp` keeps `sq8` base codes in memory, stores `fp32` precise codes via `async_io` with `precise_enable_read_cache: true`, and sets `build_by_base: true` so graph construction reads in-memory base codes instead of paging disk storage.
- Non-FP32 inputs: `examples/cpp/316_index_int8_hgraph.cpp` (`int8` via `Int8Vectors`), `examples/cpp/321_index_fp16_hgraph.cpp` (`float16` and `bfloat16` both pass packed `uint16_t` buffers via `Float16Vectors`), and `examples/python/104_index_hgraph_fp16_bf16.py`.

## Build parameters

Build options belong inside `index_param`. Common fields (`dtype`, `metric_type`, `dim`, and optional `extra_info_size`) sit at the top level; see [5-Minute Quickstart](../guide/quickstart.md) and [Index Parameters](../resources/index_parameters.md). Experimental Tier 3 build keys are listed in [Experimental and advanced parameters (Tier 3)](#experimental-and-advanced-parameters-tier-3).

### Graph topology and construction

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `max_degree` | int | `64` | Maximum bottom-layer out-degree per node (`[4, max(dim, 128)]`); upper layers use `max_degree / 2`. |
| `ef_construction` | int | `400` | Build beam width (`[max_degree, max(1000, 100 * max_degree)]`). Higher values improve recall at slower build speed. |
| `alpha` | float | `1.0` | Relative-neighborhood pruning factor for NSW and PiPNN (`>= 1.0` required for PiPNN). |
| `graph_type` | string | `"nsw"` | Graph builder: `"nsw"` (incremental insertion), `"odescent"` (batch refinement), or experimental `"pipnn"`. |
| `build_thread_count` | int | `100` | Worker threads for parallel build. Set `1` to insert vectors sequentially. |
| `graph_storage_type` | string | `"flat"` | Adjacency layout: `"flat"` or `"compressed"`. `"compressed"` cannot combine with `use_reverse_edges`. |
| `use_reverse_edges` | bool | `false` | Maintain incoming-edge lists for fast reverse lookup; roughly doubles graph edge memory. |
| `hgraph_init_capacity` | int | `100` | Initial node-capacity reservation hint; does not cap final index size. |
| `resize_increase_count_bit` | int | `10` | `log2` of capacity growth batch size (`[1, 31]`; `10` grows in 1024-slot increments). |
| `graph_iter_turn` | int | `30` | `odescent` only: refinement iteration rounds. |
| `neighbor_sample_rate` | float | `0.2` | `odescent` only: fraction of neighbors sampled per refinement round. |
| `min_in_degree` | int | `1` | `odescent` only: minimum incoming degree enforced during graph construction. |
| `build_block_size` | int | `10000` | `odescent` only: points processed per parallel construction block. |

### Storage, quantization, and IO

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | Traversal quantizer (`fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `sq8_local`, `sq4_local`, `pq`, `pqfs`, `rabitq`, `saq`, `tq`); see [Quantization](../quantization/). |
| `use_reorder` | bool | `false` | Retain a second higher-precision representation to rescore coarse search candidates. |
| `precise_quantization_type` | string | `"fp32"` | Quantizer for the reranking store when `use_reorder: true`. |
| `reorder_source` | string | `"precise"` | Rerank from `"precise"` or `"base"` codes. RaBitQ `x+y` split sets `"base"` automatically. |
| `build_by_base` | bool | `false` | Build the graph using base codes instead of precise codes when `use_reorder: true`. |
| `ignore_reorder` | bool | `false` | Keep precise codes stored on disk or RAM, but skip reading them during search. |
| `store_raw_vector` | bool | `false` | Retain raw unquantized input vectors alongside quantized storage. |
| `train_sample_count` | int | `65536` | Maximum vectors sampled for quantizer training (`>= 512` when set explicitly). Ginger PCA trains on the entire HGraph training input. |
| `base_io_type`, `precise_io_type`, `graph_io_type`, `raw_vector_io_type` | string | `"block_memory_io"` | Storage backend per component: `block_memory_io`, `memory_io`, `buffer_io`, `async_io`, `uring_io`, or `mmap_io` (`precise_io_type` also accepts `user_defined_io`). |
| `base_file_path`, `precise_file_path`, `graph_file_path`, `raw_vector_file_path` | string | `"./default_file_path"` | Backing file path when the matching `*_io_type` uses disk storage; see [Disk-Backed Search](../scenarios/disk_search.md). |
| `base_direct_read`, `precise_direct_read` | bool | `false` | Open `uring_io` backing files with direct I/O instead of the OS page cache. |
| `base_enable_read_cache`, `precise_enable_read_cache`, `graph_enable_read_cache`, `raw_vector_enable_read_cache` | bool | `false` | Enable the in-memory block read cache for block-based disk backends on the matching component. |
| `base_cache_total_size`, `precise_cache_total_size`, `graph_cache_total_size`, `raw_vector_cache_total_size` | uint64 | `268435456` | Block read-cache byte budget (default 256 MiB) for the matching component. |
| `precise_user_defined_io` | string | unset | Registered custom IO name; required when `precise_io_type: "user_defined_io"` (requires in-memory `sq8` base + `fp32` precise reorder). |
| `base_supplement_io_type` | string | unset | IO backend for RaBitQ `x+y` split supplement codes (`uring_io` unsupported); defaults to `base_io_type`. |
| `base_supplement_file_path` | string | derived | File path for disk-backed RaBitQ split supplement codes; defaults to `<base_file_path>_supplement`. |

### Quantizer tuning

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_pq_dim` | int | `1` | Number of subspaces for `pq` and `pqfs`; set explicitly to a valid divisor of `dim`. |
| `sq4_uniform_trunc_rate` | float | `0.05` | Tail truncation fraction for `sq4_uniform`, in `[0.0, 0.5]`. |
| `tq_chain` | string | unset | Transform chain (for example `"mrle, rabitq"`); valid only when `base_quantization_type: "tq"`. |
| `mrle_dim` | int | `0` | Output dimension for an MRLE stage in `tq_chain` (`[0, dim]`; `0` keeps `dim`). |
| `rabitq_bits_per_dim_base` | int | `1` | RaBitQ base bits per dimension (`[1, 8]`), or filter bits `x` in [RaBitQ x+y Split](../quantization/rabitq_split.md). |
| `rabitq_bits_per_dim_precise` | int | unset | Supplement bits `y` for RaBitQ `x+y` split (`x + y <= 8`; requires `use_reorder: true` and `precise_quantization_type: "rabitq"`). |
| `rabitq_bits_per_dim_query` | int | `32` | RaBitQ query bits per dimension (`4` or `32`; split storage requires `32`). |
| `rabitq_pca_dim` | int | `0` | PCA dimension for RaBitQ encoding. Keep this at `0` for fused layouts, including those with PCA navigation. |
| `rabitq_use_fht` | bool | `false` | Apply Fast Hadamard Transform rotation inside RaBitQ. |
| `rabitq_error_rate` | float | `1.9` | Positive lower-bound error multiplier stored in RaBitQ codes; overridable per query. |
| `saq_avg_bits` | float | `4.0` | Average bits per dimension for `saq`, in `[1.0, 8.0]`. |
| `saq_segment_count` | int | `0` | Segment count for `saq` (`0` picks segment boundaries automatically). |
| `saq_random_rotation` | bool | `true` | Apply an orthogonal random rotation inside each `saq` segment. |

For `fast_encode_rabitq`, `fast_encode_rabitq_rounds`, and `rabitq_fused_*`, see [Fused RaBitQ with MCI selectivity routing](#fused-rabitq-with-mci-selectivity-routing).

### Updates, attributes, and lifecycle options

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `use_attribute_filter` | bool | `false` | Build attribute inverted lists for structured filter pushdown; see [Filtering and Hybrid Search](../advanced/filtered_search.md). |
| `support_remove` | bool | `false` | Enable per-node version bits in graph edge records for delete tracking. Snapshot persistence of marked deletions depends on the graph layout. |
| `remove_flag_bit` | uint32 | `8` | Bit offset of the delete marker inside graph records; keep unchanged when reloading snapshots. |
| `support_force_remove` | bool | `false` | Enable `RemoveMode::FORCE_REMOVE` physical deletion and graph repair. |
| `support_duplicate` | bool | `false` | Group identical or near-duplicate vectors under one graph node while preserving distinct IDs. |
| `deduplicate_storage` | bool | `false` | Share one physical vector slot per duplicate group (`nsw` or `pipnn` only; requires `support_duplicate: true`). |
| `duplicate_distance_threshold` | float | `0.0` | Distance cutoff for duplicate grouping (`0.0` matches identical encoded vectors). |
| `use_elp_optimizer` | bool | `false` | Run runtime prefetch auto-tuning after build; see [Online tuning](../tuning/diagnostics.md#online-tuning). |
| `use_conjugate_graph` | bool | `false` | Enable `Feedback` and `Pretrain` conjugate-graph enhancement; see [Graph Enhancement](enhance_graph.md). |
| `persist_source_id` | bool | `false` | Persist `Dataset::SourceID` metadata across serialization for [Build Cache](../scenarios/index_lifecycle.md#build-cache) export. |
| `label_remap_type` | string | `"pg"` | Internal ID-map structure: `"pg"` or `"robin"`; must match when restoring snapshots. |
| `merge_strategy` | string | `"odescent"` | `Index::Merge` algorithm: `"odescent"` or `"fgim"` (homogeneous `float32`/`l2`/`fp32` graphs without deletions or attributes). |
| `fgim_refinement_iterations` | uint64 | `4` | Refinement iteration budget when `merge_strategy: "fgim"` (`0` skips refinement). |

- Fixed-width per-vector metadata uses the top-level `"extra_info_size"` integer field (outside `index_param`); see [Extra Info](../advanced/extra_info.md).
- Enabling `deduplicate_storage: true` disables `support_force_remove`, `Merge`, `ImportCache`, and `UpdateVector` on shared duplicate slots.

## Search parameters

Pass search options in a JSON string under `"hgraph"`. An optional root-level `"threshold"` float (sibling of `"hgraph"`) discards `KnnSearch` results whose distance exceeds that cutoff.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `ef_search` | int64 | required | Search beam width (`>= 1`). Higher values raise recall, latency, and per-query memory. |
| `enable_reorder` | bool | `true` | Rescore coarse candidates using precise codes when built with `use_reorder: true`. |
| `factor` | float | `0.0` | Reorder pool cap multiplier; when `> 1.0`, caps reranked candidates at `floor(topk * factor)`. |
| `hops_limit` | uint32 | unlimited | Maximum graph expansion hops; ignored unless set strictly greater than `ef_search`. |
| `early_stop` | object / `false` | on for eligible fused TQ4 only | Set `{"type":"distance","alpha":1.19}` to configure distance stopping or `false` to disable it. |
| `use_extra_info_filter` | bool | `false` | Evaluate query filter predicates against stored `extra_info` bytes rather than IDs. |
| `skip_ratio` | float | `0.2` | Fraction of invalid-candidate filter checks skipped during filtered traversal (`[0.0, 1.0]`). |
| `skip_strategy` | string | `"deterministic_accumulative"` | Filter-skip scheduling mode: `"deterministic_accumulative"` or `"random"`. |
| `brute_force_threshold` | float | `0.0` | Filter pass-rate cutoff (`[0.0, 1.0]`) for exact scan fallback (`0.02` on inline fused KNN without MCI). |
| `parallelism` | int | `1` | Intra-query worker threads (requires a thread-pool `Resource`; `<= 0` resets to `1`). |
| `timeout_ms` | int | unlimited | Best-effort per-query wall-clock budget in milliseconds checked between distance batches. |
| `use_conjugate_graph_search` | bool | `true` | Expand final results through the conjugate graph when built with `use_conjugate_graph: true`. |
| `search_no_lock` | bool | `false` | Skip read locks when `parallelism: 1` and the caller guarantees zero concurrent mutations. |
| `rabitq_one_bit_search` | bool | `false` | Enable RaBitQ lower-bound screening (uses all `x` filter bits on `x+y` split indexes). |
| `rabitq_rerank_candidates` | uint32 | unset | Hard cap (`>= topk`) on full-code evaluations for `external_supplement` fused RaBitQ. |
| `rabitq_error_rate` | float | build value | Per-query override for the positive RaBitQ lower-bound error multiplier. |

For experimental filtered-traversal and MCI routing keys (`use_pathseer`, `use_mci`, `hgraph_valid_ratio_threshold`, `use_hybrid_traversal`, `hybrid_*`, and `mci_*`), see [Fused RaBitQ with MCI selectivity routing](#fused-rabitq-with-mci-selectivity-routing) and [HGraph MCI Companion](hgraph_mci_companion.md).

### Distance-based early termination

When `ef_search` is sized for hard queries, easy queries waste hops after finding all true neighbors. Adding `early_stop` ends traversal once `k` eligible results exist and the nearest unexpanded candidate is at least `alpha` times as far as the current `k`-th result:

```json
{"hgraph": {"ef_search": 400, "early_stop": {"type": "distance", "alpha": 1.15}}}
```

- For an explicit `early_stop` object, omit `alpha` to use the conservative `k`-based default (`1.85` at `k = 1`, `1.5` at `k = 10`, `1.15` for `k >= 100`, log-linear in between), or calibrate a smaller `alpha >= 1.0` on held-out queries for higher QPS.
- Supported for `l2` and `cosine` `KnnSearch` (including filters and `use_reorder`). Rejected on `ip`, `RangeSearch`, iterators, search sessions and custom distance callbacks. Fused RaBitQ has additional requirements below.
- Automatically skipped when `ef_search <= 1.25 * k` or when MCI / brute-force routing handles the query. Queries that run the rule report `early_stop_count` in search statistics.

#### TQ4 navigation with fused RaBitQ

Adaptive early stopping is enabled by default for unfiltered L2 KNN on immutable Ginger PCA indexes with compressed CSR, external 4+4 and `support_duplicate: false`. Call `SetImmutable()` first. Omit distance thresholds, reasoning targets and `d2_rerank`. Both locked and `search_no_lock: true` queries are eligible. Other queries retain their existing defaults.

```json
{"hgraph":{"ef_search":174}}
```

- Omit `early_stop`. The first request for each `(k, ef_search)` samples up to 256 nodes across the index and converts rotated TQ4 codes to query codes. Each probe excludes its source from routing and bottom traversal. Calibration uses only the graph and navigation codes and takes the median of valid peak distance ratios adjusted for quantization error. The last 16 inserted configurations are cached in memory per index. Warm up common configurations after loading to avoid first-query calibration costs. Thresholds are never serialized.
- The bottom graph compares approximate squared L2 distances from the query to candidates. It requires at least 12 expansions, a full queue, the current best `k` nodes expanded and a positive k-th distance unchanged for `ceil(sqrt(k × ef_search))` steps. Stop when the nearest unexpanded distance exceeds the calibrated ratio times the k-th distance and the gap exceeds the largest one-step distance drop in the current and previous blocks. Full 4+4 reranking follows.
- The fixed k-based rule applies for fewer than 512 nodes, widths over 1024 or at least the node count, timed or hop-limited searches and insufficient valid samples. Widths at most `1.25 × k` skip early stopping. Set `"early_stop":{"type":"distance"}` to use the fixed rule with its optional `alpha` override. Set `"early_stop":false` to disable stopping.
- Stopping can affect recall. Validate `ef_search` on held-out queries and adjust the width for your application.

### Brute-force fallback under highly selective filters (`brute_force_threshold`)

When a filter rejects almost all vectors (for example keeping `<= 1%`), graph beam search expands many dead-end nodes and loses recall. Setting `brute_force_threshold` switches low-pass-rate queries directly to a flat scan over matching IDs:

```json
{"hgraph": {"ef_search": 200, "brute_force_threshold": 0.01}}
```

- Applies to non-iterator `KnnSearch` (including `SearchWithRequest`) and `RangeSearch` when a filter is supplied and the measured or `Filter::ValidRatio()` pass rate is `<= brute_force_threshold`.
- Scans compute distances in 64-vector batches using the most accurate stored representation (`store_raw_vector`, then `precise` codes, then `base` codes) and skip redundant post-search reranking.
- Start around `0.01`–`0.05` for selective filters. See [Filtering and Hybrid Search](../advanced/filtered_search.md) and `examples/cpp/322_feature_hgraph_brute_force_threshold.cpp`.

## How it works

![HGraph overview](../figures/indexes/hgraph-overview.svg)

HGraph arranges vectors in a multi-layer proximity graph where sparse upper layers route queries quickly to the target neighborhood and the dense bottom layer connects every vector up to `max_degree` neighbors. During build, nodes are linked via incremental `nsw` insertion (default) or batch `odescent` refinement. Base vector storage uses `base_quantization_type` so in-traversal distance checks stay compact and cache-friendly. At query time, greedy routing descends to the bottom layer and expands a frontier of `ef_search` candidates. When `use_reorder: true` is configured, HGraph rescores the top candidates against `precise_quantization_type` before returning the final `topk` results.

## Constraints and pitfalls

- **`ef_search` is mandatory and should be `>= topk`**: omitting `ef_search` fails JSON parsing; setting `ef_search < topk` starves the beam of exploration headroom.
- **Degree and build-beam bounds**: `max_degree` must lie in `[4, max(dim, 128)]`, and `ef_construction` must lie in `[max_degree, max(1000, 100 * max_degree)]`.
- **Duplicate IDs are skipped, not overwritten**: `Build` and `Add` ignore any ID already in the index (or repeated in the same call) and return it in the failed-IDs list. Use `UpdateVector` or `Remove` then `Add` to replace a vector.
- **Freeze read-only indexes with `SetImmutable()`**: calling `SetImmutable()` permanently disables mutations (`Add`, `Remove`, `Update*`, `Tune`) and drops per-node search locks; it is required before using `search_no_lock: true` with `external_supplement`.
- **Check deletion persistence before saving.** HGraph with [Ginger CSR](../quantization/rabitq_split.md#ginger-csr) preserves `RemoveMode::MARK_REMOVE` across snapshots. After loading a mutable index, you can reuse a deleted external ID with `Add`. Without MCI or Ginger CSR, HGraph keeps deletion markers only in memory, even with `support_remove: true`. Marked IDs may reappear after loading. Rebuild from live rows before saving, reapply deletions after loading, or use `RemoveMode::FORCE_REMOVE` where supported. A promoted generic `lazy` HGraph with marked deletions rejects `Serialize` and `Clone` with `UNSUPPORTED_INDEX_OPERATION`.
- **`SerializeStreaming` / `Index::Load` exclusions**: streaming serialization is unsupported when `use_mci: true` or `pipnn_incremental_add: true`; use `Serialize` / `Deserialize` (or `save` / `load` in `pyvsag`).
- **Distinct disk paths**: disk IO backends default to `"./default_file_path"`; always set unique `*_file_path` paths per index and component to avoid overwriting files.

## Experimental and advanced parameters (Tier 3)

> [!NOTE]
> Everything in this section is **`[Experimental]`** (Tier 3). Do not enable these options in standard deployments unless you are benchmarking a specific build, pruning, or low-selectivity routing trade-off.

### PiPNN batch graph construction

**[Experimental]** Set `graph_type: "pipnn"` in `index_param` to build the bottom graph with partition-based batch candidate generation. PiPNN accepts dense `float32`, `float16`, or `bfloat16` input (`int8`, sparse vectors, and `ImportCache` with storage deduplication are unsupported); `ef_construction` is unused, and `alpha >= 1.0` controls final pruning.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `pipnn_leaf_neighbor_count` | int | `5` | Primary build-quality knob: nearest candidates contributed per point in each leaf. |
| `pipnn_fanout` | int[] | `[10, 2]` | Nearest leader partitions joined per listed tree level (`1` at deeper levels). |
| `pipnn_max_leaf_size` | int | `1024` | Maximum points per partition leaf before splitting. |
| `pipnn_min_leaf_size` | int | `64` | Target leaf floor when merging undersized partitions. |
| `pipnn_leader_sample_rate` | float | `0.005` | Fraction of points sampled as partition leaders (clamped to `[2, 1000]` per partition). |
| `pipnn_hash_plane_count` | int | `12` | Directional hash bits (`[1, 15]`; requires `max_degree <= 2^pipnn_hash_plane_count`). |
| `pipnn_reservoir_size` | int | `64` | Pre-pruning candidate slots per node (effective floor is `max_degree`). |
| `pipnn_build_quantization_type` | string | `"fp32"` | Candidate-generation precision: `"fp32"`, `"sq8_local"`, or `"rabitq"` (quantized modes require `dim <= 65535` and `pipnn_incremental_add: false`). |
| `pipnn_cng_reverse` | bool | `false` | Enable L2-only Alpha-CNG pruning and reverse insertion (incompatible with `pipnn_adaptive_pruning` and `pipnn_incremental_add`). |
| `pipnn_incremental_add` | bool | `false` | Persist PiPNN partition state for `float32` incremental `Add` (disables `SerializeStreaming`, MCI, fused RaBitQ, and force remove). |
| `pipnn_add_use_codes` | bool | `false` | Use stored symmetric quantized codes instead of retained `float32` rows during incremental PiPNN `Add`. |
| `pipnn_adaptive_pruning` | bool | `false` | Enable L2-only per-node adaptive `alpha` adjustment during initial PiPNN pruning. |
| `pipnn_adaptive_pruning_adjust_step` | float | `0.06` | Step size for `pipnn_adaptive_pruning` (`>= 0`, `alpha - 2 * step > 0`). |

With `pipnn_cng_reverse` enabled and `max_degree` up to 35, Alpha-CNG checks up to 256 evenly spaced local IDs and skips non-representatives. If forward pruning fills at least three quarters of the sampled rows, it reserves room for reverse edges. At degree 32 this means aiming for 24 forward neighbors and protecting up to 16 of the closest survivors. Only protected edges generate reverse proposals. Each row merges the proposals in one batch and backfills unused slots with the remaining forward neighbors.

The batch merge skips a second alpha pruning pass. This preserves more reverse links but can admit neighbors close to an already protected neighbor, reducing diversity. A source with no protected incoming edge gives one proposal priority at its least contested destination. Several sources can prefer the same destination. When space runs out, priority proposals compete first, then ordinary proposals. Within each group, shorter distances win, with local ID breaking ties. Priority does not guarantee a slot or reachability.

For a Ginger PCA configuration with `ginger_csr`, let M be `max_degree`. If M is 2–35 and the fraction of full rows is above zero but below three quarters, Alpha-CNG can build a wider temporary graph. Its degree limit is the smaller of `2 * M` and the effective reservoir size (at least M). For example, M=32 and a reservoir of 64 allow up to 64 candidates per row during forward pruning and reverse insertion.

After reverse insertion, each row with more than M edges keeps its nearest neighbor. For each remaining candidate, subtract its smallest squared L2 distance to any earlier candidate from its squared L2 distance to the source. The builder retains the M−1 smallest scores. It orders candidates by source distance before scoring and breaks ties by local ID in both steps. This favors neighbors that are harder to reach through nearby nodes. It can increase build time and peak build memory. Published rows still contain at most M edges.

In other cases without batch merging, the forward target remains `min(max_degree, 35)` and Alpha-CNG re-prunes full rows on reverse insertion. Rebuild an existing index to change its graph.

### Experimental adaptive pruning

**[Experimental]** Enables a multi-pass L2 neighbor selector for `graph_type: "nsw"` bottom-layer construction during `Build` and `Add` (`ip`, `cosine`, `odescent`, and cache-imported builds are unsupported). Reloading a snapshot requires matching `adaptive_pruning*` and `alpha` values. See [Adaptive neighbor pruning](adaptive_pruning.md) for the multi-pass schedule.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `adaptive_pruning` | bool | `false` | Enable adaptive L2 forward-edge pruning on the NSW bottom layer. |
| `adaptive_pruning_adjust_step` | float | `0.06` | `alpha` step delta (`>= 0`, requiring `alpha - 2 * delta > 0`). |
| `adaptive_pruning_apply_to_reverse` | bool | `false` | Also apply adaptive pruning when full bottom-layer reverse neighbor lists overflow. |
| `adaptive_pruning_apply_to_upper` | bool | `false` | Reserved flag; `true` is rejected. |

### Fused RaBitQ with MCI selectivity routing

**[Experimental]** `rabitq_fused_datacell: true` enables a flat in-memory bottom graph with RaBitQ `x+y` split codes (`x` in `[1, 4]`, `x + y <= 8`, `rabitq_pca_dim: 0`, `l2` or `ip` only). By default, cache-aligned records hold neighbors alongside the codes. You can store the neighbors separately in [compressed sparse row format](../quantization/rabitq_split.md#ginger-csr). Fused indexes do not support `Tune`.

With standard HGraph or `rabitq_fused_layout: "inline"`, set `use_mci: true` to build a Maximal Clique Index companion. ID-filtered KNN queries with `ValidRatio() < hgraph_valid_ratio_threshold` route to MCI. Wider predicates stay on HGraph or use the `0.02` fused scan fallback. See [RaBitQ x+y Split](../quantization/rabitq_split.md) and [HGraph MCI Companion](hgraph_mci_companion.md).

#### Fused RaBitQ and MCI build parameters (`index_param`)

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `rabitq_fused_datacell` | bool | `false` | Enable the fused in-memory bottom graph with RaBitQ `x+y` split codes (`l2` / `ip`). |
| `rabitq_fused_train_type` | string | `"kmeans"` | Fused centroid trainer: `"kmeans"` or `"e_means"` (requires `rabitq_fused_datacell: true`). |
| `rabitq_fused_layout` | string | `"inline"` | Store supplement codes with filter codes (`"inline"`) or separately (`"external_supplement"`). The latter requires `use_mci: false`. |
| `rabitq_fused_graph_storage` | string | `"inline"` | Store neighbors with filter codes (`"inline"`) or in a separate [compressed graph](../quantization/rabitq_split.md#ginger-csr) (`"ginger_csr"`). Requires `rabitq_fused_datacell: true`. |
| `rabitq_fused_graph_reorder` | bool | `false` | Reorder physical rows by graph partition at build or first load. Requires Ginger CSR, Ginger PCA and an in-memory external supplement. |
| `rabitq_fused_csr_buffer_size` | uint64 | `4096` | Positive merge threshold in distinct pending rows for `"ginger_csr"`. Set `1` to merge after each `Add` batch with pending rows. Each full merge blocks adjacency reads and needs temporary memory. |
| `rabitq_fused_pca_type` | string | `"sq8_local"` | Choose SQ8 Local or `"ginger"` for [bottom-layer PCA navigation](../quantization/rabitq_split.md#pca-navigation). PCA requires FP32, L2, PiPNN Alpha-CNG and `"external_supplement"`. |
| `rabitq_fused_pca_dim` | int | `0` | Set `1` through `dim - 1` to fix the navigation dimension. Omitting it or setting `0` disables PCA for `"sq8_local"` and selects the dimension automatically for `"ginger"`. |
| `fast_encode_rabitq` | bool | `true` | Use the fast coordinate-refinement encoder for multi-bit RaBitQ (`false` uses exact encoding). |
| `fast_encode_rabitq_rounds` | int | `6` | Coordinate-refinement rounds for `fast_encode_rabitq`, in `[1, 32]`. |
| `use_mci` | bool | `false` | Build the MCI clique companion (setting any positive `mci_*` build key also enables MCI). |
| `mci_mcs` | uint64 | `200` | Positive candidate neighbor budget used during MCI clique construction. |
| `mci_clique_max` | uint64 | `50` | Minimum maximal-clique size retained by full MCI build (`>= 1`). |
| `mci_alpha` | float | `1.2` | MCI clique expansion pruning factor (`>= 1.0`). |
| `mci_knng_source` | string | `"hgraph"` | Source KNN graph for MCI cliques: `"hgraph"` or `"odescent"`. |
| `mci_clique_activation_order` | bool | `false` | Traverse MCI cliques in activation order instead of index order during build. |
| `mci_clique_retirement_interval` | uint64 | `0` | Retire redundant cliques every N single-row `Add` calls (`0` disables periodic retirement). |
| `mci_incremental_join_ratio_threshold` | float | `0.6` | Candidate-overlap ratio required to join an existing clique during `Add`, in `[0.0, 1.0]`. |
| `mci_incremental_degree_min` | uint64 | `50` | Positive floor on the target MCI neighbor union size during incremental `Add`. |
| `mci_incremental_degree_n_divisor` | uint64 | `10000` | Positive point-count divisor `N / divisor` in the incremental MCI degree target. |
| `mci_incremental_degree_mcs_divisor` | uint64 | `2` | Positive cluster-size divisor `mci_mcs / divisor` in the incremental MCI degree target. |
| `mci_incremental_clique_max` | uint64 | `50` | Maximum clique size created during incremental MCI maintenance (`>= 2`). |
| `mci_delete_clique_size_threshold` | uint64 | `30` | Positive clique-size threshold triggering MCI delete-repair bookkeeping. |
| `mci_delete_node_mct_threshold` | uint64 | `3` | Positive per-node clique-membership threshold for MCI delete-repair bookkeeping. |

#### Experimental filtered-search, MCI, and hybrid-traversal parameters (`"hgraph"`)

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `use_pathseer` | bool | `false` | `[Experimental]` Enable two-hop PathSeer filtered KNN traversal on ordinary HGraph (`parallelism: 1`, when neither MCI nor `brute_force_threshold` scan runs; replaces `skip_ratio` / `skip_strategy`). |
| `use_mci` | bool | `true` | Enable MCI companion routing on indexes built with MCI. |
| `hgraph_valid_ratio_threshold` | float | `0.05` | Selectivity cutoff (`[0.0, 1.0]`): ID filters with `ValidRatio()` below this route to MCI. |
| `use_hybrid_traversal` | bool | `false` | Jointly expand HGraph edges and MCI cliques instead of picking one route. |
| `hybrid_vob` | float | `0.0` | Non-negative virtual out-degree budget bounding MCI expansion in hybrid traversal. |
| `hybrid_filter_cost_ratio` | float | `1.0` | Non-negative cost weight of one filter evaluation relative to one distance check. |
| `mci_packed_filter` | bool | `true` | Evaluate MCI filter predicates over packed candidate blocks. |
| `mci_batch_distance` | bool | `true` | Compute MCI distances in multi-candidate SIMD batches. |
| `mci_activation_cap` | uint32 | `0` | Maximum MCI cliques activated per query (`0` means unlimited). |
| `mci_hops_limit` | uint32 | `4294967295` | Maximum hop count during the MCI routing phase. |
| `mci_expansion_idle_window` | uint32 | `0` | Stop MCI expansion after N consecutive non-improving candidates (`0` disables idle stop). |
| `mci_seed_ratio` | float | `0.1` | Non-negative multiplier on `sqrt(N)` for the baseline MCI seed budget. |
| `mci_seed_coverage` | float | `1.0` | Non-negative fraction of valid IDs targeted during MCI seeding when within `mci_seed_max_count`. |
| `mci_seed_max_count` | int64 | `32768` | Maximum valid-set size eligible for `mci_seed_coverage` (`0` means unlimited). |

### D²Graph (experimental, static in-memory indexes only)

Add `"use_d2graph": true` to PiPNN `index_param` to select the PCA navigation width from sampled neighbor coverage. The extra codes increase resident memory. This is off by default. The earlier Draft option `d2_dim` still enables a fixed width by itself and conflicts with `use_d2graph: false`.

With fewer than 1024 training rows, automatic selection keeps the full width. D²Graph shares the bottom graph and reranks with the existing codes (full split scores for fused RaBitQ). It stores no separate adjacency list or residual codes. For quantized indexes the returned distances depend on the existing quantizer.

Search example: `{"hgraph":{"ef_search":64,"d2_rerank":64}}`. Here `ef_search` budgets node expansions, `d2_rerank` must be at least K, and distances approximate squared L2. Omit `d2_rerank` for ordinary HGraph search.

During initial Build or PiPNN Add, mutations such as MARK_REMOVE are rejected. Before any rows are visible a search can return empty. Once rows are visible, `d2_rerank` reports `D2Graph build in progress` until the snapshot is ready. Retry after successful construction; there is no fallback to ordinary search.

Provide a nonempty batch with a non-null ID array and unique external labels. D²Graph requires `support_duplicate: false` (default): navigation does not expand the aliases of representative nodes. For grouped duplicates use ordinary HGraph. Invalid labels and unsupported grouping are rejected before rows are published. Non-finite coordinates, excessive finite norms and quantization overflow have distinct error messages.

D²Graph requires finite training and query vectors. To leave headroom for FP32 covariance and distance calculations, the squared training-row norm must not exceed `FLT_MAX / (16 * min(80000, row_count))`, and the centered squared query norm must not exceed `FLT_MAX / 8`. Invalid inputs or overflowing projections return `INVALID_ARGUMENT`.

Automatic mode uses 384-slot INT4 records for nearly constant sampled norms with at least 1024 training rows and dimension at least 384. Other inputs and explicit `d2_dim` use INT8. Each record starts with eight bytes for scale and original-space norm, leaving 16 fewer components for INT4 or eight fewer for INT8. The projection matrix uses INT8. Compact searches may read only a 256-slot prefix at low budgets and stop early on a distance gap for Top10. `ef_search` caps expansions; check recall on representative queries.

With `d2_rerank`, only `ef_search`, `search_no_lock` and `use_conjugate_graph_search: false` are accepted alongside it in `hgraph`. Disable conjugate search explicitly on conjugate indexes. Ordinary HGraph tuning options are unsupported. Results include stored extra information.

For fused RaBitQ with `rabitq_fused_layout: "external_supplement"`, D²Graph requires a 4+4 split, `use_reorder: true`, `reorder_source: "base"` and both halves in memory. Use `memory_io` for both `base_io_type` and `base_supplement_io_type`, or `block_memory_io` for both. D²Graph uses its own navigation codes, then scores the shortlist with both 4-bit halves. Disk supplements are unsupported with `d2_rerank`. Use `search_no_lock: true` only after `SetImmutable()`.

Requires FP32, L2, dimensions divisible by 64 (64–2048), degree at most 64, unique labels, at most ten million rows, no build cache, and single-query unfiltered KNN. The trained snapshot is read-only. Serialization omits D²Graph codes: after loading, rebuild from original vectors in a fresh index before using `d2_rerank`.
