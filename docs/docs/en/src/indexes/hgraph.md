# HGraph

HGraph is VSAG's flagship **graph-based** index. It builds a hierarchical proximity graph
and offers a rich set of quantization options, a unified
build-parameter schema (`index_param`), and first-class support for reordering,
incremental updates, deletion, and ELP-based runtime tuning.

For most dense-vector workloads (text / image / multimodal embeddings, 64–4096 dims,
from a few thousand up to hundreds of millions of points), HGraph is the recommended
default.

- Source: `src/algorithm/hgraph.{h,cpp}`
- Example: [`examples/cpp/103_index_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/103_index_hgraph.cpp)

## How it works

1. **Graph construction.** Vectors are organised in a layered proximity graph; upper
   layers act as navigation aids, the bottom layer connects every data point to its
   nearest neighbours within a `max_degree` budget. The construction algorithm can be
   NSW-style insertion (`graph_type: "nsw"`, the default), ODescent
   (`graph_type: "odescent"`), or PiPNN (`graph_type: "pipnn"`).
2. **Quantization.** The base storage is compressed with a configurable quantizer
   (`base_quantization_type` — `fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`,
   `pq`, `pqfs`, `rabitq`, `tq`). Optionally, a second high-precision copy is kept
   (`use_reorder: true` with `precise_quantization_type`) and used to re-rank the
   candidates returned by the coarse search.
3. **Search.** Greedy beam search traverses the graph top-down, expanding the current
   frontier up to `ef_search` candidates. When reordering is enabled, the final list is
   re-scored against the precise representation.

## Quick start

```cpp
#include <vsag/vsag.h>

std::string params = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "ef_construction": 400
    }
})";
auto index = vsag::Factory::CreateIndex("hgraph", params).value();

// Build.
auto base = vsag::Dataset::Make();
base->NumElements(n)->Dim(128)->Ids(ids)->Float32Vectors(data)->Owner(false);
index->Build(base);

// Search.
auto query = vsag::Dataset::Make();
query->NumElements(1)->Dim(128)->Float32Vectors(q)->Owner(false);
auto result = index->KnnSearch(
    query, /*topk=*/10, R"({"hgraph": {"ef_search": 100}})").value();
```

## Build parameters

Build-time parameters live under `index_param`. The table below highlights the keys
most users need; the exhaustive list is in [Index Parameters](../resources/index_parameters.md).

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base_quantization_type` | string | — (required) | `fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `pq`, `pqfs`, `rabitq`, `tq` — see the [Quantization chapter](../quantization/README.md) for per-quantizer details |
| `max_degree` | int | `64` | Maximum out-degree per graph node |
| `ef_construction` | int | `400` | Candidate list size during build (higher = better recall, slower build) |
| `alpha` | float | `1.0` | Final robust-pruning factor; PiPNN requires a finite value at least `1.0`. |
| `graph_type` | string | `"nsw"` | Graph algorithm: `nsw`, `odescent`, or `pipnn` |
| `pipnn_max_leaf_size` | int | `1024` | Maximum partition leaf size. Larger leaves increase candidate coverage and leaf distance work. |
| `pipnn_min_leaf_size` | int | `64` | Target used when merging undersized leaves. |
| `pipnn_leader_sample_rate` | float | `0.005` | Fraction sampled as partition leaders; each partition uses at least `2` and at most `1000` leaders, bounded by its point count. |
| `pipnn_fanout` | int[] | `[10, 2]` | Number of nearest leader partitions joined at each listed partition level; deeper levels use `1`. |
| `pipnn_leaf_neighbor_count` | int | `5` | Nearest candidates contributed per point in each leaf. This is the primary PiPNN quality/build-work knob; leaves smaller than `pipnn_min_leaf_size` use at least `4`. |
| `pipnn_hash_plane_count` | int | `12` | Direction-hash bits, in `[1, 15]`; `max_degree <= 2^pipnn_hash_plane_count`. |
| `pipnn_reservoir_size` | int | `64` | Candidate slots retained per point before final pruning; effective capacity is at least `max_degree`. |
| `pipnn_adaptive_pruning` | bool | `false` | Experimental per-point alpha adjustment in PiPNN final pruning; L2 only. |
| `pipnn_adaptive_pruning_adjust_step` | float | `0.06` | Alpha adjustment step; finite, non-negative, `alpha - 2*step > 0`, and `alpha + 3*step` finite when enabled. |
| `pipnn_cng_reverse` | bool | `false` | Enable squared-L2 Alpha-CNG pruning and reverse edge insertion for batch PiPNN builds. Defaults `pipnn_fanout` to `[10, 3]` and `pipnn_build_quantization_type` to `"sq8_local"`. |
| `pipnn_build_quantization_type` | string | `"fp32"` | Internal precision used during CPU PiPNN batch graph construction: `"fp32"` (lossless default) or `"sq8_local"` (opt-in per-vector asymmetric 8-bit quantization accelerated by CPU SIMD; requires `dim <= 65535`, affects initial `Build` only). |
| `use_reorder` | bool | `false` | Keep a high-precision copy and re-rank after the coarse search |
| `precise_quantization_type` | string | `"fp32"` | Quantizer used for reordering (takes effect only with `use_reorder: true`) |
| `rabitq_split_cluster_count` | int | `1` | Use `16` for multi-center Split (FP32, L2, no PCA). |
| `base_pq_dim` | int | `1` | Number of PQ subspaces. When using `pq` / `pqfs`, set this explicitly instead of relying on the default. |
| `build_thread_count` | int | `100` | Threads used to parallelise build |
| `support_duplicate` | bool | `false` | Group duplicate vectors while retaining their individual labels |
| `deduplicate_storage` | bool | `false` | Share vector storage between duplicates; requires `support_duplicate: true` |
| `duplicate_distance_threshold` | float | `0.0` | Duplicate-detection distance threshold. When greater than `0`, deduplicate by the nearest candidate distance; when `0`, compare codes with the nearest candidate first, then check the remaining returned build candidates until a match is found |
| `support_remove` | bool | `false` | Enable graph delete-tracking metadata used by mark-remove recovery paths |
| `support_force_remove` | bool | `false` | Enable `RemoveMode::FORCE_REMOVE` and its extra synchronization. Physical deletion requires flat graph storage without attribute filters or duplicate groups. |
| `store_raw_vector` | bool | `false` | Keep the raw vector in addition to the quantized copy (useful for `cosine`) |
| `use_elp_optimizer` | bool | `false` | Auto-tune search parameters after build |
| `base_io_type` / `precise_io_type` | string | `"block_memory_io"` | Storage backend (`memory_io`, `block_memory_io`, `buffer_io`, `async_io`, `mmap_io`) |
| `base_file_path` / `precise_file_path` | string | — | File path; required when the corresponding `*_io_type` is disk-backed (`buffer_io`, `async_io`, `mmap_io`) |
| `hgraph_init_capacity` | int | `100` | Initial capacity hint (doesn't cap the final size) |

Use `MARK_REMOVE` with `graph_storage_type: "compressed"`, `use_attribute_filter: true`
or `support_duplicate: true`. Compressed graphs cannot move the last vector into a deleted
slot. On flat graphs, this move can break attribute bitmaps or duplicate groups even when
`deduplicate_storage: false`.

MCI rejects `support_force_remove: true` with any of these three options at creation.
Without MCI, HGraph still accepts these combinations when `deduplicate_storage: false`,
so existing snapshots can be reloaded and searched. For those indexes, `FORCE_REMOVE` returns
`UNSUPPORTED_INDEX_OPERATION` before changing the index if any requested label exists,
including a label marked for deletion. If all requested labels are missing, it returns zero.

The optional [MCI companion](../advanced/hgraph_mci_companion.md) supports filtered
search. Set `mci_knng_source` in `index_param` to `hgraph` (default) or `odescent`
to select its candidate graph source and enable the companion.

### PiPNN build boundary

Set `graph_type: "pipnn"` to use [PiPNN](https://arxiv.org/abs/2602.21247) for the initial,
full `Build`. The PiPNN builder accepts dense `float32` input with `metric_type` set to `"l2"`,
`"ip"`, or `"cosine"`. It builds the bottom graph from the original build vectors, then reuses
HGraph's route layers, storage, search, filtering, reordering, incremental `Add`, removal, and
serialization paths. The persistent base storage may use a supported quantizer such as `sq8`,
including RaBitQ with SQ8 reorder. Build cache (`ExportCache`/`ImportCache` with `source_id`) is supported for PiPNN builds except when duplicate grouping (`support_duplicate` / `duplicate_distance_threshold`) is active.
The `pipnn_*` parameters in the table above tune this builder;
`ef_construction` does not. The existing `alpha` parameter controls PiPNN's final robust pruning.

After pruning, HGraph checks whether all representative vertices in the bottom graph
can reach each other along directed edges. It connects separate strongly connected
components within the degree bound, replacing edges if necessary. This also runs on
cache-assisted builds. The check adds a graph traversal and temporary storage linear
in the number of vertices. Reachability holds at build time. A finite `ef_search`
can still limit recall. Rebuild existing snapshots to obtain the new connections.

`build_thread_count` parallelizes vector preparation, partitioning, candidate generation, and
final pruning. Keep `OPENBLAS_NUM_THREADS=1` when benchmarking so BLAS threads do not obscure
builder scaling. The reproducible `tools/eval/pipnn_parallel.yaml` workload compares NSW,
ODescent, and PiPNN at a matched Recall@10 target on SIFT1M and query-validates every graph.

PiPNN is also supported by the Pyramid index via `graph_type: "pipnn"`.

### PiPNN Alpha-CNG pruning and reverse edges

For L2 HGraph, use the following `index_param` preset to score candidates with SQ8 Local and store/search vectors in FP32:

```json
{
  "graph_type": "pipnn",
  "base_quantization_type": "fp32",
  "use_reorder": false,
  "max_degree": 70,
  "pipnn_cng_reverse": true,
  "pipnn_build_quantization_type": "sq8_local",
  "pipnn_fanout": [10, 3],
  "pipnn_leaf_neighbor_count": 5,
  "pipnn_hash_plane_count": 12
}
```

Each point joins its 10 nearest partitions at the root and up to 3 sub-partitions at the next split level. Leaves collect bidirectional 5-NN edges filtered by 12-bit relative hashes. Explicit `pipnn_fanout` and `pipnn_build_quantization_type` values override the preset defaults.

Both pruning passes recompute squared L2 from input vectors starting at `alpha = 0.9` and `tau = 0.02`. Forward pruning steps `alpha` by `0.05` toward `min(35, max_degree)`. Reverse edge insertion re-prunes full rows by stepping `alpha` by `0.1` toward `max_degree`. Both passes use the same squared-L2 predicate, and each full row is replaced by its selected neighbors, freeing slots for later proposals. Only forward edges generate reverse proposals, grouped by destination and processed in local source ID order for deterministic results. Leave `pipnn_adaptive_pruning` disabled when `pipnn_cng_reverse: true`.

### Experimental PiPNN adaptive alpha

Set `pipnn_adaptive_pruning: true` under `index_param` to apply [PR #2933](https://github.com/antgroup/vsag/pull/2933)'s per-node count-based schedule to the final PiPNN reservoir pruning. This opt-in experiment supports L2 and affects the initial batch `Build` only. It leaves partitioning, leaf neighbors, relative hashes, reservoir contents, incremental `Add`, and ODescent route-layer construction unchanged.

For target degree K, scan the existing ordered reservoir at the configured `alpha`, yielding accepted A and scanned rejects B. Unscanned tail candidates do not count toward B. With a nonzero step, if `0 < |A| < K`, keep A and retry B with alpha increased by 1, 2, or 3 steps for `K/|A| <= 1.5`, `(1.5, 3]`, or `> 3`. If `|A| = K`, clear A and rescan the complete original reservoir, including the tail, with alpha decreased by 2, 1, or 0 steps for `|B|/K < 2.5`, `[2.5, 5)`, or `>= 5`. If the tightened pass is short, keep its accepted neighbors and retry its new rejects at the original alpha. Rejected neighbors are never appended unconditionally.

The strict rejection rule remains `alpha * d(selected, candidate) < d(source, candidate)`. PiPNN retains its BF16 source-distance cache, FP32 pairwise squared-L2 calculations, and `(distance, source-ID gap, ID)` order. Unlike the NSW selector's disabled fast path, PiPNN already prunes short reservoirs, so zero adjustment step reproduces its original single-pass adjacency. Greedy selection and the degree cap mean recall need not improve monotonically with alpha.

The policy and step are serialized. Loading an enabled index requires matching policy, base alpha, and step. Missing fields mean disabled. The disabled path preserves legacy behavior. This is experimental: compare build cost and query throughput at matched recall.

### Deduplicating vector storage

Set both `support_duplicate: true` and `deduplicate_storage: true` to let duplicate
vectors share one physical code slot while retaining their individual labels. This option
supports dense-vector HGraph indexes using `graph_type: "nsw"` or `"pipnn"`;
the separate HNSW index and `graph_type: "odescent"` are not supported.

With `support_duplicate: true`, PiPNN initial `Build` groups byte-identical input rows.
For L2 (`l2`), a positive `duplicate_distance_threshold` also groups near duplicates:
a point joins the lowest-ID existing representative that shares a partition leaf and whose
**squared** L2 distance is at most the threshold. Grouping is greedy and non-transitive:
a group member cannot bring in another point that is outside the threshold of the
representative. Points that never share a leaf may be missed. Zero threshold and non-L2
metrics keep byte-identical grouping during initial `Build`.
Incremental `Add` keeps its existing threshold/code rules, including distance-based
matching for non-L2 metrics when a positive threshold is set.

A positive L2 threshold adds a candidate scan before graph construction. Build time may
increase, especially when many points share leaves and a wide threshold or low-variance
first coordinate leaves many candidate pairs to check.

Labels, attributes, and extra information remain independent. A near duplicate may be
returned with its representative's distance, including at a range-search boundary.
With storage deduplication, each representative is encoded once and the original codes
of its members are not stored. Quantizer training still uses the original sample.

The following operations and configurations are not supported while storage deduplication
is enabled:

- force removal (`support_force_remove: true`);
- cache-assisted build after `ImportCache()`;
- `Merge`;
- legacy v0.14 serialization.

`UpdateVector` is supported only for IDs whose vector storage is not shared with another
duplicate-group member.

With storage deduplication, the initial `Add` batch excludes overlapping `Add` calls while temporary
build codes are in use. Later `Add` batches may overlap; `UpdateVector` excludes all deduplicated
`Add` probes and publications while checking and overwriting storage. Workers within a batch still
run in parallel. Concurrent searches skip logical IDs whose code slots are not yet published. During
the first PiPNN `Add` with storage deduplication, external searches see an empty index until
construction finishes, including the MCI companion when enabled. Internal MCI candidate queries
can read the completed graph and codes during that final stage. Failures before ID reservation
allow a valid retry. If construction fails after IDs are reserved, recreate the index; partial
storage stays hidden and subsequent `Add` or `UpdateVector` reports an error.

Current serialization and streaming serialization are supported.

### PiPNN build cache

When `graph_type: "pipnn"` is used with FP32 inputs and unique non-empty `SourceID` values,
`ExportCache()` and `ImportCache()` retain PiPNN reservoir candidates and final graph rows across
rebuilds with high Source-ID overlap (at least 80% eligible rows), falling back to an ordinary cold
build otherwise. `GetStats()` reports `pipnn_build` phase timings and reuse counts, and
`GetMemoryUsageDetail()` reports `"pipnn_build_cache"`. When `pipnn_cng_reverse: true`, candidate
reservoirs are cached and Alpha-CNG forward + reverse passes are replayed live on warm rebuilds.

## Supported input data types

The `dtype` field in the top-level build config selects how `Dataset` interprets the raw vector
bytes. HGraph supports four input types; the `dtype` value, the corresponding `Dataset` setter,
and the example demonstrating each combination are summarised below.

| `dtype`     | Element type | `Dataset` setter         | Example                                                                                                |
|-------------|--------------|--------------------------|--------------------------------------------------------------------------------------------------------|
| `float32`   | `float`      | `Float32Vectors`         | [`103_index_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/103_index_hgraph.cpp) |
| `int8`      | `int8_t`     | `Int8Vectors`            | [`316_index_int8_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/316_index_int8_hgraph.cpp) |
| `float16`   | `uint16_t` (IEEE 754 binary16, bit-pattern packed) | `Float16Vectors` | [`321_index_fp16_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/321_index_fp16_hgraph.cpp) |
| `bfloat16`  | `uint16_t` (Brain Float, bit-pattern packed) | `Float16Vectors` (shared with FP16) | adapt `321_index_fp16_hgraph.cpp` per the notes below                                                  |

The `dim` value is the logical vector dimensionality (number of elements), not the byte length, so
the same `dim` is reused across all four data types.

### `int8` input

Quantized `int8` vectors are passed directly via `Int8Vectors`:

```cpp
std::vector<int8_t> data(num_vectors * dim);  // populate with int8 elements
auto base = vsag::Dataset::Make();
base->NumElements(num_vectors)->Dim(dim)->Ids(ids)
    ->Int8Vectors(data.data())->Owner(false);
```

Build config (note `dtype: "int8"`):

```json
{
    "dtype": "int8",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "pq",
        "max_degree": 26,
        "ef_construction": 100,
        "alpha": 1.2
    }
}
```

Queries use the same `Int8Vectors` setter and the same `dtype`. A runnable example is
[`316_index_int8_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/316_index_int8_hgraph.cpp).

### `float16` / `bfloat16` input

FP16 and BF16 vectors are both passed through `Float16Vectors`, which takes a `const uint16_t*`
that points at the 16-bit storage of each element. Conversion from `float` is up to the caller;
inside the VSAG source tree there are convenience helpers (`vsag::generic::FloatToFP16` in
[`src/simd/fp16_simd.h`](https://github.com/antgroup/vsag/blob/main/src/simd/fp16_simd.h)
and `vsag::generic::FloatToBF16` in
[`src/simd/bf16_simd.h`](https://github.com/antgroup/vsag/blob/main/src/simd/bf16_simd.h)),
but these are **internal headers** that are not installed under `include/vsag/`. Application code
linking against an installed VSAG library should provide its own conversion (for example, copy
the small helper, use `_cvtss_sh` / F16C intrinsics, or any FP16 library of choice). The snippet
below uses the in-tree helper for brevity:

```cpp
// The fp16/bf16 helpers below live in src/simd/ and are not part of the public
// installed headers. Replace with your own float -> uint16_t conversion when
// linking against an installed VSAG.
#include "simd/fp16_simd.h"  // FloatToFP16 (for BF16, use simd/bf16_simd.h / FloatToBF16)

std::vector<uint16_t> data(num_vectors * dim);
for (size_t i = 0; i < data.size(); ++i) {
    data[i] = vsag::generic::FloatToFP16(some_float_source());
}
auto base = vsag::Dataset::Make();
base->NumElements(num_vectors)->Dim(dim)->Ids(ids)
    ->Float16Vectors(data.data())->Owner(false);
```

Build config:

```json
{
    "dtype": "float16",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "pq",
        "max_degree": 26,
        "ef_construction": 100,
        "alpha": 1.2
    }
}
```

To switch the example to BF16, change `dtype` to `"bfloat16"` and replace `FloatToFP16` with
`FloatToBF16`; the `Float16Vectors` setter and the rest of the build/search flow stay the same.
A runnable FP16 example is
[`321_index_fp16_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/321_index_fp16_hgraph.cpp).

> **Note.** The header comment at the top of `321_index_fp16_hgraph.cpp` currently mentions a
> `BFloat16Vectors()` setter, but no such setter exists — `Float16Vectors` is the single entry
> point for both FP16 and BF16. Use it for both `dtype: "float16"` and `dtype: "bfloat16"`.

### Choosing an input type

- Pick `float32` when accuracy matters most and memory budget allows; this is the default.
- Pick `float16` / `bfloat16` to halve the input storage. FP16 has a smaller exponent range; BF16
  has fewer mantissa bits but the same exponent range as FP32, which is often preferable for
  embedding-style vectors.
- Pick `int8` when your data is already integer-quantised (e.g. produced by an upstream quantiser
  or by a model with int8 outputs). With `int8` input you typically still combine a coarse
  quantizer such as `pq` / `sq8` for the in-index storage.

The chosen `dtype` only constrains the **input** representation. The on-disk / in-memory storage is
still controlled by `base_quantization_type` (and optionally `precise_quantization_type` when
`use_reorder: true`), so e.g. `dtype: "float16"` + `base_quantization_type: "sq8"` is valid.

## Search parameters

Search-time parameters live under the `hgraph` sub-object:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ef_search` | int | — (required) | Size of the search frontier. Larger = higher recall, slower query. |
| `hops_limit` | int | unlimited | Hard cap on the number of hops the beam search performs before returning the current frontier. |
| `skip_ratio` | float | `0.2` | Performance tuning parameter for filtered search. Controls the ratio of invalid points to skip, in range `[0.0, 1.0]`. `skip_ratio=0.2` means skip 20% of invalid points and only check 80%. Higher values improve performance but may reduce recall. [PathSeer](#pathseer) ignores this setting. See [Filter Skip Strategy](#filter-skip-strategy-skip_ratio-and-skip_strategy) below. |
| `skip_strategy` | string | `"deterministic_accumulative"` | Filter skip strategy. [PathSeer](#pathseer) ignores this setting. Options: `"random"` (random skipping) or `"deterministic_accumulative"` (deterministic cumulative skipping). See [Filter Skip Strategy](#filter-skip-strategy-skip_ratio-and-skip_strategy) below. |
| `max_duplicates_per_group` | int | `-1` | With `support_duplicate=true`, limits additional members per group during standard, parallel, and iterator KNN graph search. `-1` means unlimited; `0` disables expansion; positive values count members accepted by the filter, excluding the representative. Does not affect RangeSearch or brute-force fallback. |
| `brute_force_threshold` | float | `0.0` | Selectivity-aware brute-force fallback. When `> 0` and the supplied filter's `ValidRatio()` is `≤ brute_force_threshold`, the search **bypasses the graph traversal entirely** and runs an exact scan over the valid ids using the best available flatten codes (see the section below). Must lie in `[0.0, 1.0]`; the default `0.0` disables the feature and preserves legacy behavior. |
| `use_pathseer` | bool | `true` | Use [PathSeer](#pathseer) for eligible single-worker filtered KNN queries. Set to `false` to opt out. |
| `rabitq_one_bit_search` | bool | `false` | Enables the RaBitQ filter/lower-bound path. On an x+y split index it uses all x filter bits; see [RaBitQ x+y Split](../quantization/rabitq_split.md). |
| `rabitq_error_rate` | float | index default | Positive lower-bound error multiplier for this search. It can be tuned without rebuilding the split index. |

When duplicate groups are built from identical precise codes, a large group can
fill the coarse candidate heap. With reranking enabled, standard and parallel
KNN keep up to `k` eligible siblings per group in that heap. Extra siblings
share a second heap of the same capacity so an individually updated vector
can still reach reranking. A smaller `max_duplicates_per_group` still applies.
Bounded range searches use their requested result count for this optimization
and apply the final limit after reranking. Iterators and threshold-based groups
are unchanged.

If labels change during a Bitset KNN query, HGraph rechecks the copied result
labels against the mask and any label predicate before returning them. A concurrent
rename can reduce the result count. Filter callbacks run outside the rename lock.

```cpp
auto result = index->KnnSearch(
    query, topk, R"({"hgraph": {"ef_search": 200}})").value();
```

### Brute-force fallback under highly selective filters (`brute_force_threshold`)

Graph traversal is the right strategy when most candidates pass the filter — the
graph quickly reaches the neighborhood of the query. As filter selectivity
increases (only a tiny fraction of vectors survive), the beam has to expand far
more nodes just to fill `ef_search` with **valid** candidates, and recall drops.
At some point an exhaustive scan over the surviving ids is both faster *and*
exact.

`brute_force_threshold` lets HGraph make that switch automatically on a
per-query basis:

```cpp
// When the active filter keeps ≤ 1% of ids, run an exact scan instead.
auto params = R"({"hgraph": {"ef_search": 200, "brute_force_threshold": 0.01}})";
auto result = index->KnnSearch(query, topk, params, my_filter).value();
```

How it works (`src/algorithm/hgraph/hgraph_search.cpp`):

- HGraph scans when `brute_force_threshold > 0.0` and the valid ratio is at most
  that threshold. Without a filter the default ratio is 1, so a threshold of 1
  also selects a full scan.
- The accuracy of `Filter::ValidRatio()` matters — it is the user-supplied hint
  the dispatcher checks against the threshold. See
  [Filtered Search](../advanced/filtered_search.md) for the API contract.
- The scan iterates every valid inner id and computes distances in batches of
  64 using the most precise flatten storage available (raw vectors if
  `store_raw_vector` was set, otherwise the high-precision reorder codes when
  `use_reorder=true`, otherwise the base quantized codes).
- A direct scan skips rows reserved by unfinished Add batches. If a later
  batch finishes first, its published rows are still eligible for the scan.
- The result statistic `dist_cmp` counts each candidate scored after filtering
  once, before applying top-k, radius or result limits. A range search with no
  hits can therefore have a positive count. Scans skip upper-layer navigation
  and report zero `hops`.
- Because the scan already uses precise codes when present, the post-search
  reorder pass is **skipped** for queries that took the brute-force branch.
- Applies to `KnnSearch` (the non-iterator overload, which is what
  `SearchWithRequest` and the standard `KnnSearch(query, k, params, filter)`
  call) and to `RangeSearch`. It does **not** apply to the iterator-style
  `KnnSearch(..., IteratorContext*&, ...)`, because a single sweep cannot be
  paged across multiple iterator calls.

Picking a value:

- Leave at `0.0` (default) for unfiltered or weakly filtered workloads.
- For highly selective filters, `0.01–0.05` is a reasonable starting point.
  Setting it higher than that effectively turns the index into a brute-force
  scanner whenever a filter is present.
- The cost of the brute-force scan is roughly `O(N × dim)` where `N` is the
  total number of indexed vectors (regardless of selectivity, because every id
  is visited to check `CheckValid`). The benefit grows when graph search would
  otherwise need a much larger `ef_search` to recover recall.

See
[`322_feature_hgraph_brute_force_threshold.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/322_feature_hgraph_brute_force_threshold.cpp)
for a runnable brute-force fallback example.

### Sparse Bitset KNN results

An MCI seed sample can miss eligible labels. A graph search can also exhaust its
frontier before it reaches them. If a standard Bitset KNN query returns fewer than
`k` candidates, HGraph rechecks the live candidates against the full filter and
returns up to `k` matches. Queries that already filled `k` keep their original results.

For the built-in sparse bitset with identity labels, HGraph can enumerate unmasked
IDs within the index when the list fits the search budget. With remapped labels,
custom bitsets or larger lists it may check all internal IDs. Only matching vectors
are scored. The original route remains in `mci_hybrid_route`. The
`bitset_knn_fallback` flag indicates a retry and `dist_cmp` includes both stages.

This retry is independent of `brute_force_threshold`. It skips range and iterator
queries, direct scans, queries with an effective `hops_limit` or a duplicate-group cap,
and timed-out searches. If an Add operation is in progress when the retry starts,
HGraph skips the entire retry and keeps the original results. It also keeps the
original results if the retry times out. During Add, hybrid and MCI queries
skip Bitset seed sampling so the filter never sees a reserved label through
that path.

### PathSeer

HGraph uses [Weaviate's PathSeer traversal][pathseer] by default on the bottom layer
for single-worker KNN queries with an active filter. Existing indexes need no rebuild.
Brute-force scans and MCI take priority. Unfiltered queries, range searches, iterator KNN,
parallel traversal, hybrid traversal and indexes built with `support_duplicate=true` keep
their usual behavior.

When PathSeer runs, `GetStatistics()` reports `"pathseer"` in `mci_hybrid_route`.
PathSeer ignores `skip_ratio` and `skip_strategy`. To restore the previous graph traversal
for a query, set `use_pathseer` to `false`. This leaves MCI and brute-force routing unchanged.

```json
{
  "hgraph": {
    "ef_search": 200,
    "use_pathseer": false
  }
}
```

To test PathSeer in isolation, pass a filter, leave `use_pathseer` at its default and set
`parallelism=1`, `use_mci=false` and `brute_force_threshold=0.0`.

- While the result heap has fewer than `ef = max(ef_search, k)` matches, each expansion
  also checks two-hop neighbors. If the bottom layer has maximum degree `M`, each expansion
  inspects at most `M` two-hop entries. Only unvisited two-hop neighbors that pass the filter
  qualify for distance computation.
- Once the heap reaches `ef` or a smaller exact count of eligible IDs, the search skips
  one-hop edges whose endpoints both fail the filter. A skipped neighbor stays unvisited
  and can still be reached from a matching node. The distance-based stopping rule uses
  the same threshold. An estimated pass rate alone cannot lower it.

A highly selective filter can still require visiting most of the graph. Compare recall and
latency with MCI and brute-force scans on your workload.

[pathseer]: https://weaviate.io/blog/pathseer-filtered-vector-search

### Filter Skip Strategy (skip_ratio and skip_strategy)

For single-worker filtered KNN, set `use_pathseer=false` to use `skip_ratio` and
`skip_strategy` during ordinary graph traversal. These parameters can reduce the cost of
calling `Filter::CheckValid()` for complex filters, at the risk of lower recall.

#### How It Works

This is a probabilistic optimization strategy: we don't know in advance which points are valid, so we decide probabilistically whether to visit each point.

- skip_ratio (default 0.2): Controls the aggressiveness of skipping filter checks. skip_ratio=0.2 means skip 20% of candidate checks and only check 80%. Higher values skip more, making search faster but potentially reducing recall.
- skip_strategy (default "deterministic_accumulative"): Determines how skipping is distributed:
  - "random": Random skipping. Each point is visited independently with probability `visit_ratio = valid_ratio + (1 - valid_ratio) * (1 - skip_ratio)`, so roughly a `1 - skip_ratio` fraction of invalid points are skipped.
  - "deterministic_accumulative": Deterministic cumulative skipping. Emits visit decisions at fixed intervals so that the long-run visit ratio matches the target `visit_ratio`, with lower variance than the random strategy.

The specific formula:
- Let valid_ratio be the filter's global validity rate (from Filter::ValidRatio())
- Probability of visiting each point = valid_ratio + (1 - valid_ratio) * (1 - skip_ratio)
- In expectation, this targets skipping about skip_ratio of invalid candidate checks when Filter::ValidRatio() is accurate

#### Usage Examples

```cpp
// Conservative skipping for higher recall
auto conservative = R"({"hgraph": {
    "ef_search": 200, "use_pathseer": false, "use_mci": false, "skip_ratio": 0.1
}})";
auto first = index->KnnSearch(query, topk, conservative, my_filter).value();

// Random skipping
auto randomized = R"({"hgraph": {
    "ef_search": 200, "use_pathseer": false, "use_mci": false,
    "skip_ratio": 0.2, "skip_strategy": "random"
}})";
auto second = index->KnnSearch(query, topk, randomized, my_filter).value();

// Aggressive skipping for lower latency
auto aggressive = R"({"hgraph": {
    "ef_search": 200, "use_pathseer": false, "use_mci": false, "skip_ratio": 0.5
}})";
auto third = index->KnnSearch(query, topk, aggressive, my_filter).value();
```

#### Choosing Values

- Default 0.2: Suitable for most scenarios, balancing performance and recall.
- 0.1 or lower: Conservative setting, suitable for scenarios with high recall requirements where latency is less critical.
- 0.5 or higher: Aggressive skipping, suitable for latency-sensitive scenarios where recall degradation is acceptable (e.g., real-time recommendation systems).
- 0.0: Don't skip any points, equivalent to disabling this optimization (all points will be checked).

Important notes:
- Only applies to searches with filters. These parameters are ignored when no filter is present.
- Performance optimization works better when Filter::ValidRatio() is accurately estimated.
- Can be used together with brute_force_threshold: when the filter is very strict (ValidRatio is very small), brute_force_threshold will trigger brute-force fallback; otherwise, graph traversal + skip optimization is used.

## When to use HGraph

- Dense float vectors with dimensions roughly between 64 and 4096.
- Latency-sensitive queries where high recall matters.
- Mixed workloads with incremental insertion (optionally force removal via `support_force_remove`).
- Memory-constrained deployments that benefit from `sq8` / `sq4_uniform` / `pq` — often
  in combination with `use_reorder` to recover recall.

If your workload is partition-heavy (coarse-grained buckets scanned per query) or
strongly I/O-bound on a SSD, compare against [IVF](ivf.md) before committing to HGraph.

## See also

- [Creating an Index](../guide/create_index.md)
- [Graph Enhancement](../advanced/enhance_graph.md)
- [Optimizer (Tune)](../advanced/optimizer.md)
- [Serialization](../advanced/serialization.md)
