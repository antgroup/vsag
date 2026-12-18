# Pyramid

![Pyramid: a tree of per-node proximity sub-graphs keyed by path strings; vectors can belong to multiple paths and search walks the requested path prefixes](../figures/indexes/pyramid-overview.svg)

Pyramid is VSAG's **hierarchical, path-partitioned** graph index. A vector can be
tagged with one or multiple path strings such as `"a/d/f"`, and Pyramid
builds a graph per node in those path trees. At query time you supply one or more
path prefixes, and Pyramid restricts the search to the corresponding sub-trees.

This is ideal for multi-tenant deployments, tag-partitioned catalogs, or any
scenario where one logical index serves many groups that must not cross-contaminate
results.

- Source: `src/algorithm/pyramid.{h,cpp}`, `src/algorithm/pyramid_zparameters.{h,cpp}`
- Example (single hierarchy): [`examples/cpp/107_index_pyramid.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/107_index_pyramid.cpp)
- Example (multi-hierarchy): [`examples/cpp/112_index_pyramid_multi_hierarchy.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/112_index_pyramid_multi_hierarchy.cpp)

## Read-only indexes

`SetImmutable()` rejects further writes and releases per-vector locks, while retaining
the reverse ID map for efficient ID-based distance and retrieval operations. The map
uses additional memory compared with discarding it, but avoids linear ID scans.
This applies whether the index is frozen before or after deserialization; the
serialized format is unchanged.

## How it works

1. **Path tree.** Each vector can carry independent paths in addition to its id.
   Paths use `/` as separator (e.g. `"tenant_a/lang_en/topic_news"`). Pyramid
   builds one sub-index for every path prefix seen during build. The vector data
   and id are stored once even when the vector belongs to multiple paths.
2. **Per-level sub-graphs.** By default every level gets its own proximity graph.
   Use `no_build_levels` to skip levels that are too small or too coarse to
   benefit from graph indexing — those levels still exist as passthrough
   containers, but search degrades to a scan.
3. **Graph construction.** Each sub-graph is built with the same machinery as
   HGraph: `nsw` insertion or `odescent` with `graph_iter_turn`,
   `neighbor_sample_rate`, and `alpha` for pruning. Base vectors are stored in
   `base_quantization_type`; optional reordering keeps a high-precision copy.
4. **Search.** Query vectors also carry a path. The search walks down the tree
   to the most specific sub-graph matching the query path and runs a graph search
   there with `ef_search` (and `subindex_ef_search` for intermediate levels).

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
        "alpha": 1.2,
        "graph_type": "odescent",
        "graph_iter_turn": 15,
        "neighbor_sample_rate": 0.2,
        "no_build_levels": [0, 1],
        "use_reorder": true,
        "build_thread_count": 16
    }
})";
auto index = vsag::Factory::CreateIndex("pyramid", params).value();

// Build with per-vector paths.
auto base = vsag::Dataset::Make();
base->NumElements(n)
    ->Dim(128)
    ->Ids(ids)
    ->Paths(paths)          // std::string* of length n, e.g. "a/d/f"
    ->Float32Vectors(data)
    ->Owner(false);
index->Build(base);

// Search restricted to a path prefix.
std::string query_path = "a/d";
auto query = vsag::Dataset::Make();
query->NumElements(1)
    ->Dim(128)
    ->Float32Vectors(q)
    ->Paths(&query_path)
    ->Owner(false);
auto result = index->KnnSearch(
    query, /*topk=*/10,
    R"({"pyramid": {"ef_search": 100}})").value();
```

## Input data type

Pyramid accepts `dtype: "float16"` and `dtype: "bfloat16"` input for `Build`, `Add`, and search, as well as the existing `"float32"` input. The input `dtype` is distinct from the storage quantizer: use `"float16"` / `"bfloat16"` for `dtype`, but `"fp16"` / `"bf16"` for quantization parameters.

For either half input type, supply `Dataset::Float16Vectors` with a contiguous `uint16_t` buffer containing the **encoded FP16 or BF16 bit patterns**, not integers obtained by numerically casting floats. `dtype` determines how these bits are interpreted. Build/Add buffers contain `NumElements() * Dim()` entries; query buffers must use the same input format as the index. Supply IDs and paths as in the example above, replacing `Float32Vectors(data)` and `Float32Vectors(q)` with `Float16Vectors(half_data)` and `Float16Vectors(half_query)`. With `Owner(false)`, keep the borrowed buffers (including IDs and paths) alive for the operation.

FP16/BF16 input supports the same originally legal FP32 storage-quantizer configurations, not a separate limited quantizer list: `fp32`, `fp16`, `bf16`, ordinary `sq4`/`sq8`, `sq4_uniform`/`sq8_uniform`, `sq4_local`/`sq8_local`, `pq`, `pqfs`, `rabitq`, and eligible `tq` chains. This applies to base storage and, when enabled, precise storage; it does not make every base/precise combination legal. Existing metric, dimension, training, graph, and IO restrictions still apply. Local SQ4/SQ8 remain prohibited inside TQ chains. Split RaBitQ supports 3+5 bits, including MRLE; a split TQ chain is restricted to `"mrle, rabitq"`. HGraph fused RaBitQ remains L2/IP-only, requires flat in-memory graph storage and its existing IO constraints, and does not support TQ. Half input does not relax any of these restrictions.

A minimal matching-format configuration is:

```json
{
    "dtype": "float16",
    "metric_type": "l2",
    "dim": 32,
    "index_param": {
        "graph_type": "nsw",
        "base_quantization_type": "fp16",
        "use_reorder": false
    }
}
```

For BF16 input with BF16 storage, change `dtype` to `"bfloat16"` and `base_quantization_type` to `"bf16"`. Cross-format storage conversion is also supported, such as FP16 input with BF16 storage or BF16 input with FP32 storage; this does not change the required input format of subsequent queries. `metric_type: "cosine"` normalizes vectors before encoding, so matching-format input does not imply byte-for-byte preservation for cosine.

For L2/IP, matching FP16-to-FP16 and BF16-to-BF16 storage preserves the input bit patterns verbatim. Cross-format storage and other quantizers use FP32 conversion as required; they do not provide the same half-bit preservation guarantee.

For `CalcDistanceById` and `CalcDistancesById` on half-input indexes, use the `DatasetPtr` overload with a native half query buffer matching the index dtype. The raw `const float*` overloads accept only float32 indexes and reject half-input indexes.

An FP16 or BF16 stored vector code occupies `2 * dim` bytes, compared with `4 * dim` for FP32. This is **vector-code size, not total index memory**: graphs, IDs, paths, allocation overhead, and any reorder/raw-vector copies also consume space. Half input alone does not select half storage or halve total memory.

Half input supports `graph_type: "nsw"`, `"odescent"`, and `"pipnn"`. These guarantees describe Pyramid, not every VSAG index.

## Build parameters

Build-time parameters live under `index_param`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `base_quantization_type` | string | `"fp32"` | Coarse storage quantizer (`fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_local`, `sq4_local`, `sq8_uniform`, `sq4_uniform`, `pq`, `pqfs`, `rabitq`, `saq`, `tq`). See the [Quantization chapter](../quantization/) for per-quantizer details. |
| `tq_chain` | string | — | Transform chain used when `base_quantization_type` is `tq`, for example `"mrle, rabitq"`. |
| `mrle_dim` | int | `0` | Prefix dimension retained by MRLE; `0` keeps the input dimension. |
| `max_degree` | int | `64` | Maximum out-degree per node within a sub-graph. |
| `graph_type` | string | `"nsw"` | `nsw`, `odescent`, or `pipnn`. With `pipnn`, PiPNN builds the root bottom graph and path graphs. ODescent builds the routing layers of a `multi_layer` root by default. With `pipnn_incremental_add`, PiPNN builds and maintains these layers. |
| `graph_storage_type` | string | `"flat"` | Bottom-graph storage for a `multi_layer` root: `flat` favors construction and search speed, while `compressed` reduces graph memory. Compressed storage requires `max_degree <= 255`. Single-layer roots, routing graphs, and child graphs remain sparse. |
| `ef_construction` | int | `400` | Candidate list size for `nsw` builds. |
| `alpha` | float | `1.2` | Pruning factor during graph construction; PiPNN requires a finite value at least `1.0`. |
| `adaptive_pruning` | boolean | `false` | Optional NSW bottom forward/reverse L2 selector; see [configuration and scope](#experimental-adaptive-nsw-pruning). |
| `graph_iter_turn` | int | — | ODescent iterations (effective with `graph_type: "odescent"`). |
| `neighbor_sample_rate` | float | — | ODescent neighbor sampling rate. |
| `pipnn_incremental_add` | bool | `false` | Persist PiPNN state for incremental Add with dense FP32 input. |
| `pipnn_add_use_codes` | bool | `false` | Use stored code distances for incremental PiPNN routing, leaf neighbors and pruning. Requires `pipnn_incremental_add`. |
| `pipnn_max_leaf_size` | int | `1024` | Maximum PiPNN partition leaf size. |
| `pipnn_min_leaf_size` | int | `64` | Target used when PiPNN merges undersized leaves. |
| `pipnn_leader_sample_rate` | float | `0.005` | Fraction sampled as leaders; each partition uses `2` to `1000`, bounded by its point count. |
| `pipnn_fanout` | int[] | `[10, 2]` | Nearest leader partitions joined at successive PiPNN partition levels. |
| `pipnn_leaf_neighbor_count` | int | `5` | Nearest candidates contributed per point and leaf; the primary PiPNN quality/build-work knob. Undersized leaves use at least `4`. |
| `pipnn_hash_plane_count` | int | `12` | Direction-hash bits, in `[1, 15]`; `max_degree <= 2^pipnn_hash_plane_count`. |
| `pipnn_reservoir_size` | int | `64` | Candidate slots retained per point before final pruning; effective capacity is at least `max_degree`. |
| `pipnn_adaptive_pruning` | bool | `false` | Use HGraph's shared PiPNN dynamic-alpha selector during L2 batch builds. |
| `pipnn_adaptive_pruning_adjust_step` | float | `0.06` | Alpha adjustment step for the PiPNN selector. |
| `pipnn_build_quantization_type` | string | `"fp32"` | CPU PiPNN defaults to lossless initial construction. `"sq8_local"` uses per-vector asymmetric 8-bit quantization. `"rabitq"` builds from 8-bit RaBitQ scalar codes, then splits them into filter and supplement. With `rabitq_fused_datacell=true`, it uses cluster residuals and corrects cross-cluster distances for L2 and IP. Set `rabitq_fused_train_type="e_means"` for E-means training. Requires `fast_encode_rabitq=true` without PCA reduction, TQ or storage slot deduplication. Both quantized modes require `dim <= 65535` and `pipnn_incremental_add=false`. |
| `no_build_levels` | int[] | `[]` | Tree levels that skip graph construction (0-indexed from the root). |
| `use_reorder` | bool | `false` | Keep a high-precision copy for rescoring. |
| `precise_quantization_type` | string | `"fp32"` | Quantizer for reordering. Use `"rabitq"` with `rabitq_bits_per_dim_precise` to enable RaBitQ x+y split reorder from base storage. |
| `rabitq_bits_per_dim_base` | int | `1` | RaBitQ stored-code bits. In x+y split mode, this is `x`, the filter bits used during graph traversal; allowed range is `[1, 8]`. |
| `rabitq_bits_per_dim_precise` | int | unset | RaBitQ split `y` bits. When set with `base_quantization_type: "rabitq"` and `precise_quantization_type: "rabitq"`, Pyramid uses split storage; `rabitq_bits_per_dim_base` remains `x`, and `x + y <= 8`. |
| `rabitq_fused_datacell` | bool | `false` | Store the root adjacency (up to `max_degree` neighbors), label, cluster ID and short RaBitQ code together. Requires L2 or IP, in-memory filter codes, split RaBitQ and reordering. |
| `rabitq_fused_train_type` | string | `"kmeans"` | Uses K-means++ training by default. Set to `"e_means"` to use three passes of mini-batch E-means for the 16 RaBitQ cluster centers. The adjustment applies to newly trained fused models. |
| `rabitq_fused_layout` | string | `"external_supplement"` when enabled | Each internal ID has one separate supplement record, in memory or on disk. Full-root KNN uses the fused filter scan and lower-bound reranker. Routed path graphs retain their own adjacency and access the same vector codes. In a named hierarchy configuration the lexicographically first root owns the records. |
| `fast_encode_rabitq` | bool | `true` | Use the fast multi-bit RaBitQ encoder for RaBitQ base or precise storage; set to `false` for the exact encoder. |
| `fast_encode_rabitq_rounds` | int | `6` | Fast RaBitQ refinement rounds in `[1, 32]`. |
| `saq_avg_bits` | float | `4.0` | SAQ average record bits per dimension, in `[1, 8]`. |
| `saq_segment_count` | int | `0` | SAQ segment count; `0` selects boundaries dynamically. |
| `saq_random_rotation` | bool | `true` | Apply an independent orthogonal rotation inside each SAQ segment. |
| `base_io_type` / `precise_io_type` | string | `"block_memory_io"` | Base and reorder storage backends; `uring_io` is available in builds with liburing. |
| `base_file_path` / `precise_file_path` | string | — | Required for disk-backed storage such as `buffer_io`, `async_io`, `uring_io`, or `mmap_io`. |
| `store_raw_vector` | bool | `false` | Preserve an FP32 copy for `GetRawVectorByIds` and precise distance-by-id calculations. |
| `store_paths` | bool | `false` | Top-level switch that preserves the original paths supplied to `Build` and `Add` so `GetDataByIdsWithFlag` can return them when `DATA_FLAG_PATH` is selected. It applies to every configured hierarchy and cannot be overridden per hierarchy. |
| `index_min_size` | int | `0` | Minimum sub-index size; smaller groups fall back to scan. |
| `root_graph_type` | string | `"single_layer"` | Root graph layout: `single_layer` preserves the original sparse bottom graph; `multi_layer` uses a preallocated Flat or Compressed bottom graph with HGraph-style sparse routing layers and joint construction. `multi_layer` supports `graph_type: "nsw"` and `"pipnn"`. Do not specify this option when `no_build_levels` disables level 0. |
| `support_duplicate` | bool | `false` | Group code-equivalent vectors with distinct external labels, using construction-code `CompareVectors` semantics. External labels must remain unique. |
| `build_thread_count` | int | `1` | Threads used for parallel build. |
| `rabitq_error_rate` | float | `1.9` | RaBitQ lower-bound error multiplier applied during encoding for both base and precise quantizers. Must be finite and positive. |
| `rabitq_bits_per_dim_query` | uint | `32` | Query-side bit precision for RaBitQ encoding, either `4` or `32`. Must be `32` when split storage is used. |
| `rabitq_pca_dim` | uint | `0` | Optional PCA dimension reduction applied before RaBitQ encoding; `0` disables PCA. |
| `rabitq_use_fht` | bool | `false` | Use FHT instead of a random rotation in RaBitQ encoding. |
| `base_pq_dim` | int | `1` | Product Quantizer subspace dimension. Effective only when `base_quantization_type` is `pq` or `pqfs`. |
| `base_supplement_io_type` | string | — | Separate IO backend for RaBitQ split supplement planes. Supported values: `block_memory_io`, `async_io`, `buffer_io`. When this key is omitted, the supplement shares `base_io_type`. Homogeneous backends (same type for base and supplement) are always supported. Mixed backends support only `base_io_type` = `block_memory_io` with `base_supplement_io_type` = `async_io` (falls back to `buffer_io` when libaio is unavailable). `uring_io` is not supported for split supplements regardless of the base backend. Effective only in RaBitQ split mode. |
| `base_supplement_file_path` | string | — | File path for the RaBitQ supplement IO backend, required when `base_supplement_io_type` is disk-backed. |
| `build_block_size` | int | `10000` | Number of points per ODescent build block. A single-thread PiPNN root routing build uses one block per layer if this value is nonpositive. Multi-thread PiPNN routing sizes blocks by layer and worker count. |
| `min_in_degree` | int | `1` | ODescent minimum in-degree; effective only with `graph_type: "odescent"`. |
| `extra_info` | object | `{"io_params": {...block_memory_io...}}` | IO configuration for the extra-info block associated with each bottom-graph node. Use when `extra_info_size` is set in the common parameters. |
| `persist_source_id` | bool | `false` | Persist the SourceID table so build-cache imports can match source identities across builds. Set to `true` before serializing an index whose cache will be reused. |
| `adaptive_pruning_adjust_step` | float | `0.06` | Alpha adjustment step for the experimental NSW adaptive pruning selector. Requires `adaptive_pruning: true`. |
| `adaptive_pruning_apply_to_reverse` | bool | `false` | Apply the adaptive pruning policy to reverse edges during NSW graph construction. Experimental. |
| `adaptive_pruning_apply_to_upper` | bool | `false` | Apply the adaptive pruning policy to upper routing layers. Experimental; currently unsupported, setting it causes construction to fail. |
| `hierarchies` | array | `[]` | Named hierarchy definitions. Each element is either a string (inherits all top-level params) or an object with `name` and optional overrides (`max_degree`, `ef_construction`, `alpha`, `no_build_levels`, `index_min_size`, `root_graph_type`). When present, multi-hierarchy mode is activated and each hierarchy maintains its own independent path tree. |

PiPNN supports dense Pyramid builds with `dtype: "float32"`, `"float16"`, or `"bfloat16"` and
`metric_type` set to `"l2"`, `"ip"`, or `"cosine"`; sparse and `int8` inputs are not supported.
For FP16/BF16 input, PiPNN borrows the full input rows in their original half format rather than
materializing a full FP32 input copy. It converts bounded, local partition/leaf operands to FP32
for BLAS matrix operations and accumulates in FP32; this is not a native half-precision matrix
backend. Final vector-storage quantization is configured independently of the input dtype,
subject to the supported quantizers listed above.
Quantizer training is separate from PiPNN graph construction: training may still materialize the full selected training sample in an FP32 buffer (potentially the full dataset when all rows are selected). Borrowing half input therefore does not guarantee that the complete build avoids a full-sample FP32 buffer. Validation of these half-input paths is in progress; no performance or non-regression claim is made.
It batch-builds every constructed graph in each hierarchy; with
`root_graph_type: "multi_layer"`, this also includes every root routing layer. Search, incremental
`Add`, removal, duplicate handling, reorder, and serialization retain the standard Pyramid
behavior. Levels in `no_build_levels` are still skipped.
The `pipnn_*` values are global to the Pyramid index; hierarchy objects may continue to override
`max_degree` and `alpha`, and those overrides are applied when PiPNN builds that hierarchy.
`ef_construction` does not tune PiPNN.

### Incremental PiPNN Add

Set `graph_type: "pipnn"` and `pipnn_incremental_add: true` before the initial Build. The default uses ordinary Add. In the default distance mode, incremental PiPNN uses the original FP32 rows for partition routing, projections, leaf neighbors, hash selection and graph pruning. Add reuses the quantizers trained during Build. SQ8 and ordinary RaBitQ use base codes. For split RaBitQ set the base and precise bit counts and use RaBitQ reorder. For 3-bit RaBitQ with independent SQ8 reorder set `rabitq_bits_per_dim_base: 3`, `use_reorder: true` and `precise_quantization_type: "sq8"`. Omit `rabitq_bits_per_dim_precise` in this configuration.

Set `pipnn_add_use_codes: true` before Build or when loading an exact incremental snapshot (Pyramid v2). Loading in code mode keeps the existing graph and drops PiPNN’s historical FP32 rows. Future Add calls use stored codes. Save and reload the converted snapshot with code mode enabled. Build uses its FP32 input and saves the leaf top-k and hash projections. Add uses stored code distances for new comparisons, including splits and RobustPrune. Split RaBitQ uses both code segments. A 3-bit RaBitQ base with independent SQ8 reorder uses the SQ8 codes. Set `store_raw_vector: false` to omit the separate original-vector store as well. For plain RaBitQ without reorder, set `store_raw_vector: true`. PiPNN then reads distances from that FP32 store and keeps no additional historical FP32 rows. Plain RaBitQ without a symmetric distance source cannot use this mode. Pyramid stores projections by global ID so flat nodes can be promoted after a reload.

In the default distance mode, Pyramid keeps one exact row per global internal ID across all paths and root routing layers, including points in flat nodes. On promotion it can build from the original old and new rows after a reload. When exact FP32 codes are available it borrows them. Otherwise its shared FP32 payload costs 4 × dimension bytes per point (3.84 GB for one million 960-dimensional points), in addition to graph state and query codes. File-stream and BinarySet snapshots save this shared payload once. Chunked streaming export is unavailable in incremental mode. Loading an ordinary snapshot, including a chunked snapshot, without incremental state retains ordinary Add. Incremental Pyramid does not support duplicate tracking.

### Adaptive PiPNN pruning

Set the following fields under `index_param` to enable the same final-reservoir pruning policy
used by HGraph PiPNN:

```json
{
    "graph_type": "pipnn",
    "alpha": 1.2,
    "pipnn_adaptive_pruning": true,
    "pipnn_adaptive_pruning_adjust_step": 0.06
}
```

This policy requires `metric_type: "l2"` and applies to every batch-built path graph and root
routing graph. Each hierarchy supplies its own effective `alpha` and degree limit; the policy
and step are shared. Incremental `Add` retains the existing NSW insertion policy. The separate
`adaptive_pruning` switch controls NSW and must remain disabled for PiPNN.

Enabled policies require finite `alpha >= 1`, a finite nonnegative step,
`alpha - 2*step > 0`, and finite `alpha + 3*step`. A zero step preserves fixed-alpha PiPNN
selection. Loading an enabled index requires matching policy, base alpha, step, and hierarchy
configuration. Older indexes without the fields default to disabled; rebuild to change policy.

### RaBitQ split configuration

Set all five parameters together to enable RaBitQ x+y split storage and reordering:

```json
{
    "use_reorder": true,
    "base_quantization_type": "rabitq",
    "precise_quantization_type": "rabitq",
    "rabitq_bits_per_dim_base": 3,
    "rabitq_bits_per_dim_precise": 5
}
```

Pyramid uses split-code code-to-code distances for incremental flat-to-graph promotion, so it does
not retain an internal FP32 copy by default. Set `store_raw_vector` to `true` at build time when
raw-vector access and complete analyzer metrics are required.

### Pyramid fused split

In the 3+5 layout, each in-memory root record holds `max_degree` neighbor slots, the label, cluster ID and 3-bit filter code. The separate 5-bit supplement can live in memory or on disk. Pyramid’s only fused layout is `external_supplement`. It requires L2 or inner product, flat root storage, reordering and an in-memory RaBitQ filter. Choose a degree supported by the root graph and its builder. Use the same degree when loading a snapshot. Use plain RaBitQ without PCA or a transform chain. Use 1–4 filter bits and at least one supplement bit, with at most 8 bits in total. HGraph also offers an inline layout.

Pass the following configuration to `CreateIndex("pyramid", …)`. PiPNN builds the bottom graph and ODescent builds the upper navigation layers of the multi-layer root with the default `pipnn_incremental_add=false`. The codec trains 16 centers with K-means by default. Set `rabitq_fused_train_type` to `e_means` before building to train them with E-means.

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
    "no_build_levels": [
      1
    ],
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

Build once in memory and serialize the index. To load memory-backed supplements, create the destination index with the same configuration and call `Deserialize`. To load disk-backed supplements, add these two fields to the destination’s `index_param` before calling `Deserialize` on the same snapshot. Use a dedicated writable backing path for this index. Builds without libaio use buffered file I/O.

```json
{
  "base_supplement_io_type": "async_io",
  "base_supplement_file_path": "./pyramid-supplement.codes"
}
```

For root KNN, omit query paths and pass these search parameters to `KnnSearch`. The traversal scores the 3-bit filters in memory. Reranking reads 5-bit supplements in batches while the remaining distance bounds can improve the current top-k.

```json
{"pyramid": {"ef_search": 128, "rabitq_one_bit_search": true}}
```

The [C++ example](https://github.com/antgroup/vsag/blob/main/examples/cpp/115_index_pyramid_fused_split.cpp) checks `root_graphs.default.rabitq_fused_layout` in `GetStats()` on both loaded indexes, verifies that the disk supplement file contains data, and compares the ordered top-10 IDs and distances for 16 queries. Run it from the repository root.

```bash
cmake -S . -B build -DENABLE_EXAMPLES=ON
cmake --build build --target 115_index_pyramid_fused_split
./build/examples/cpp/115_index_pyramid_fused_split
```

### MRLE with split RaBitQ

Pyramid can truncate embeddings trained with Matryoshka Representation Learning before encoding
them as split RaBitQ codes:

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

The 3-bit filter planes are used for graph traversal and the 5-bit supplement planes for
reordering; both encode the same truncated vector. Pyramid uses split code-to-code distances for
graph promotion and does not retain the original FP32 vectors. Metrics that require decodable
vectors are marked unavailable unless `store_raw_vector` was enabled at build time. Truncation can
reduce recall unless the embedding model was trained for prefix dimensions.

## Build cache

`ExportCache` captures per-hierarchy, per-node NSW graph seeds and `ImportCache` makes them available to a later `Build`. Cache data uses the index cache payload format, not the streaming index serialization format. Set `persist_source_id: true` before footer-serializing an index whose cache will be reused, and provide a unique `Dataset::SourceID` and external label for every vector in both builds. The following NSW warm-build rules apply to `graph_type: "nsw"`; ODescent, missing source IDs, and repeated source IDs or labels fall back to a normal cold build (which retains its normal repeated-label rejection behavior). `ef_construction` is not an eligibility condition. At least 80% of input source IDs must overlap the imported cache. Cache misses are constructed normally. Single-layer root hits receive forward-row repair; multi-layer nodes rebuild routing overlays, which are not cached.

With `support_duplicate: true`, Pyramid stores explicit per-graph group membership and the actual adjacency-row owner, not the minimum label or inner ID. Warm construction remaps SourceIDs and verifies current graph membership and construction-code equality. Missing or moved representatives, changed equivalence classes and unusable class rows turn the affected classes into misses; unrelated valid classes remain reusable. Removed aliases alone do not invalidate their class. Newly merged code classes are conservatively rebuilt. Hash-keyed ordered indexes compare exact construction-code bytes to resolve collisions, rather than assuming hash equality. At least 80% of each graph's memberships must remain reusable; missing/legacy group metadata or insufficient reuse triggers graph-level cold fallback. All-identical graphs without useful cached adjacency still cold-build. Representative adjacency is restored before aliases, and edges to invalid classes are filtered. Aliases count as memberships, not restored edges or routing entries.

Concurrent insertion uses a transient graph-local exact-code representative registry, holding only the corresponding admission stripe through representative publication. It references existing construction codes instead of copying full vectors and is rehydrated when needed after loading an index. After cold construction and warm refinement, duplicate-enabled NSW `Build` checks both forward reachability from each bottom graph's entry and return reachability to that entry. When needed, bounded, geometrically selected bridges preserve the protected forward tree and maximum degree. Together these checks ensure strong connectivity among the graph's physical representatives, including those selected as query-specific entries by routed descent. Return-path checking uses CSR reverse adjacency with O(R + E) temporary memory for R representatives and E edges, released per graph. This is a Build-time invariant, not a guarantee for arbitrary later `Add` operations. Finite-budget approximate search can still miss whole vector groups. No universal recall or construction speedup is guaranteed. After deserialization, sparse empty adjacency rows retain physical-owner identity. Legacy dense/compressed storage can lose that identity for an isolated empty duplicate group; admission first preserves owners observable through rows, incoming edges or routing, then normalizes an otherwise unobservable persisted duplicate group without changing its labels. This does not recover historical owner identity or restore arbitrary incremental graph connectivity. The one-time legacy admission scan uses O(H + A + E) traversal work and O(H) visitation memory, where H is the stored ID high-water mark, A is the visited duplicate membership count and E is the traversed edge count; exact-code ordered-index operations add their usual comparison cost.

Duplicate-aware cache payloads use a versioned Pyramid-only format. This reader accepts legacy ordinary caches; older readers cannot read the new duplicate payload. Ordinary caches without group metadata retain the legacy format. Legacy NSW cache and index serialization formats are unchanged. `GetStats()` separates vector and graph-membership hit/miss counts from restored-edge counts; graph fallback contributes misses, not restored groups.

### PiPNN reservoir cache

`graph_type: "pipnn"` supports versioned reservoir export/import through the same cache APIs.
Source IDs and FP32 content fingerprints identify reusable rows; incompatible/legacy snapshots
and duplicate-group graphs cold-build. Pyramid isolates caches by hierarchy and node path.
See [PiPNN reservoir cache](../scenarios/index_lifecycle.md#pipnn-reservoir-cache) for the lifecycle,
compatibility, memory cost, approximate quality and diagnostics.

## Search parameters

Search-time parameters live under the `pyramid` sub-object:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ef_search` | int | — (required) | Candidate list size for the leaf-level graph search. Omitting it fails parsing; `KnnSearch` further requires it in `[1, max(100 * topk, 1000)]`. The `100` in the parameter struct is not an omittable default. |
| `factor` | float | unset | KNN reorder candidate multiplier. Values `<= 1` add no limit. When greater than `1`, Pyramid first completes the unchanged subgraph searches and merges their results, then sends at most `min(max(ef_search, topk), floor(topk * factor))` main-graph candidates to reorder. RaBitQ lower-bound safety candidates may be merged after this limit, matching HGraph; `reorder_candidate_count` reports the actual merged count. The value must be finite and positive. It has no effect on range search or when reorder is disabled. |
| `hops_limit` | int | unlimited | Per-graph KNN hop cap for the root bottom graph and every non-root graph; ignored when it is not greater than `ef_search`. Sparse root routing layers are never hop-limited. FLAT scans and range search are unaffected. |
| `subindex_ef_search` | int | `50` | Candidate list size used when traversing intermediate sub-graphs on the path. |
| `parallelism` | int | `1` | Maximum concurrent sub-graph searches for one request. Values greater than `1` use the index thread pool; results are merged and de-duplicated before reordering. See the thread pool requirement below. |
| `hierarchies` | string[] | `[]` | Select which hierarchy to search. Empty means use the default (unnamed) hierarchy. |
| `hierarchy_op` | string | `"single"` | How to combine results across hierarchies: `single` (search one hierarchy), `union`, or `intersection`. **Note:** `union` and `intersection` are not yet implemented — setting them will cause `KnnSearch`/`RangeSearch` to return an error. |
| `rabitq_one_bit_search` | bool | auto | Enable RaBitQ one-bit lower-bound safety-candidate collection during graph traversal. When not set, defaults to `true` when both `use_reorder` is enabled and the base codes are stored as RaBitQ split data cells; otherwise `false`. |
| `timeout_ms` | int | — | Soft timeout in milliseconds; graph traversal stops expanding during the coarse search after the timeout, and reorder batch loops check the timer between batches. **Omit** the key to disable the timeout; setting `0` causes an immediate timeout, not unlimited. |
| `rabitq_error_rate` | float | `1.9` | Positive lower-bound error multiplier for this search. The default `1.9` is relatively large; increasing it improves accuracy but slows down search. |
| `threshold` | float | — | (root-level) KNN distance upper bound. Candidates whose distance exceeds the threshold are discarded during search. Only effective for `KnnSearch`, not `RangeSearch`. |


> **Note:** `enable_reorder` in the root-level search JSON is accepted but **ignored** by Pyramid; reorder is controlled at build time by `use_reorder`.


```cpp
auto result = index->KnnSearch(
    query, topk,
    R"({"pyramid": {"ef_search": 200, "subindex_ef_search": 80}})").value();
```

### Thread pool requirement for `parallelism`

`parallelism` only takes effect when the index owns a thread pool. An index created through an `Engine` whose `Resource` supplies a `ThreadPool` (for example `Engine::CreateThreadPool(n)`), or an index built with `build_thread_count > 1`, has one. `Factory::CreateIndex` and `Index::Load` do not attach a thread pool, so on those paths `parallelism` is ignored and the routed sub-graphs are searched one after another. When the parameter cannot be honored, Pyramid logs a warning once per index.

Values `<= 0` are clamped to `1`. With `parallelism >= 2`, Pyramid searches at most `parallelism` resolved sub-graphs concurrently. The effective concurrency is bounded by `min(parallelism, thread pool size, number of resolved sub-graphs)`; contention with other requests may reduce it. Thus `parallelism: 2` uses at most two simultaneous sub-graph searches even with a 32-thread pool.

Results are merged by inner id, keeping the smallest distance. A path ending at an intermediate node can expand to multiple descendant index nodes; those nodes share the same request budget.

## Multi-Hierarchy Support

A single Pyramid index can maintain **multiple independent path trees**, each
identified by a name (e.g. `"site"`, `"category"`). Vectors share IDs and data
across all hierarchies — only the paths differ. Each hierarchy can optionally
override graph construction parameters.

This is useful when the same set of vectors needs to be partitioned along
different dimensions simultaneously. For example, an e-commerce platform might
partition products by **site** (`site-a/lang-en`) and by **category**
(`electronics/phones`) at the same time, and search can target either hierarchy
independently.

### Build configuration

Add a `hierarchies` array inside `index_param`. Each element is either:
- A **string** (inherits all top-level params): `"site"`
- An **object** with `name` and optional per-hierarchy overrides:
  `{"name": "category", "max_degree": 64, "no_build_levels": [0]}`

Overridable per-hierarchy parameters: `max_degree`, `ef_construction`, `alpha`,
`no_build_levels`, `index_min_size`, `root_graph_type`.

`root_graph_type: "multi_layer"` changes only the selected hierarchy's root. Its bottom graph uses
the top-level `graph_storage_type`: Flat by default, or Compressed to trade construction and search
speed for lower graph memory. Sparse routing graphs choose a better entry point before the bottom
search; child graphs remain sparse. NSW Build and incremental Add jointly construct the route and
bottom layers with the same HGraph-style insertion protocol. PiPNN Build batch-constructs both
layers. Combining `multi_layer` with `odescent` is rejected during parameter validation. Bottom
and routing edges use the precise codes when an independent precise store
exists, otherwise they use the base codes. Query traversal continues to use the base codes, and
final reordering uses the configured reorder source.

For a multi-layer PiPNN root, an unfiltered KNN search can reach fewer than `k` candidates
from its first bottom entry. The standard graph search then tries unvisited neighbors of that
entry in the lowest routing layer before reordering. This bounded retry skips searches with
a distance threshold, a timeout, an active hop limit or duplicate expansion. It cannot guarantee
`k` results if all those entries reach the same small component.

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "alpha": 1.2,
        "graph_type": "odescent",
        "graph_iter_turn": 15,
        "neighbor_sample_rate": 0.2,
        "no_build_levels": [0, 1],
        "use_reorder": true,
        "build_thread_count": 16,
        "hierarchies": [
            "site",
            {"name": "category", "max_degree": 64, "no_build_levels": [0]}
        ]
    }
}
```

### Dataset API for named hierarchies

Use the overloaded `Paths(hierarchy_name, paths)` methods to assign paths per
hierarchy. The same `Ids()` and `Float32Vectors()` are shared across all
hierarchies. The pointer overload keeps the existing one-path-per-vector form:

```cpp
auto base = vsag::Dataset::Make();
base->NumElements(n)
    ->Dim(128)
    ->Ids(ids)
    ->Float32Vectors(data)
    ->Paths("site", site_paths)         // std::string* of length n
    ->Paths("category", category_paths) // independent paths for 2nd hierarchy
    ->Owner(false);
index->Build(base);
```

### Retrieving paths by ID

Set the top-level build parameter `store_paths` to `true` to retain the original paths for ID-based
retrieval. Select `DATA_FLAG_PATH` in `GetDataByIdsWithFlag`; the returned paths follow the requested
ID order. Use `GetPaths()` for the default unnamed hierarchy and `GetPaths(hierarchy_name)` for a
named hierarchy:

```cpp
int64_t requested_ids[] = {product_id_b, product_id_a};
auto data = index->GetDataByIdsWithFlag(
    requested_ids, 2, DATA_FLAG_ID | DATA_FLAG_PATH).value();

const std::string* site_paths = data->GetPaths("site");
const std::string* category_paths = data->GetPaths("category");
```

`GetDataByIds` and `GetDataByIdsWithFlag` calls without `DATA_FLAG_PATH` do not attach path arrays.
Selecting `DATA_FLAG_PATH` while `store_paths` is `false` returns an invalid-argument error. When
path storage is enabled, these legacy getters include a hierarchy only if every requested ID has
exactly one recorded path in that hierarchy. If any requested ID has no recorded path or multiple
paths, its getter returns `nullptr`; other hierarchies whose requested paths are complete are returned.
In single-hierarchy mode, the same rule applies to `GetPaths()`.

Use the structured overload to retrieve every path regardless of the stored representation:

```cpp
std::vector<std::vector<std::string>> tag_paths;
if (data->GetPaths("tag", tag_paths)) {
    // tag_paths[i] contains every path for requested_ids[i].
}
```

To assign multiple independent paths to one vector in the same hierarchy, pass
a nested vector. The outer vector has one entry per dataset element; each inner
vector has one or multiple paths:

```cpp
std::vector<std::vector<std::string>> tag_paths = {
    {"technology", "military"}, // vector 0 belongs to both paths
    {"sports"},                  // vector 1 belongs to one path
    {""},                        // vector 2 belongs to the hierarchy root
};

auto base = vsag::Dataset::Make();
base->NumElements(3)
    ->Dim(128)
    ->Ids(ids)
    ->Float32Vectors(data)
    ->Paths("tag", std::move(tag_paths))
    ->Paths("site", site_paths) // legacy pointer form can coexist
    ->Owner(false);
index->Build(base);
```

An empty inner vector is invalid. An inner vector containing `""` assigns the vector to the root.
Duplicate paths and shared prefixes are inserted once per tree node. `Add()` accepts the same form,
and serialization preserves every resulting path assignment.

### Searching a specific hierarchy

Specify which hierarchy to search via `"hierarchies"` in the search parameters.
The query dataset must also set its path on the matching hierarchy name:

```cpp
auto query = vsag::Dataset::Make();
query->NumElements(1)
    ->Dim(128)
    ->Float32Vectors(q)
    ->Paths("site", &query_path)   // target the "site" hierarchy
    ->Owner(false);

auto result = index->KnnSearch(
    query, /*topk=*/10,
    R"({"pyramid": {"ef_search": 100, "hierarchies": ["site"]}})").value();
```

The legacy query form uses `|` for a union of path alternatives, for example
`"technology|military"`; a vector reachable through both alternatives appears
once in the result. In this legacy string form, `|` is reserved and has no
escaping syntax. A structured query avoids that delimiter convention and also
allows a literal `|` inside a path segment:

```cpp
auto query = vsag::Dataset::Make();
query->NumElements(1)
    ->Dim(128)
    ->Float32Vectors(q)
    ->Paths("tag", std::vector<std::vector<std::string>>{{"technology", "military"}})
    ->Owner(false);
```

### Incremental insertion (Add)

`Add()` works the same as `Build()` — provide either single or structured named
paths and the index inserts each accepted vector into all matching paths:

```cpp
auto new_data = vsag::Dataset::Make();
new_data->NumElements(count)
    ->Dim(128)
    ->Ids(new_ids)
    ->Float32Vectors(new_vectors)
    ->Paths("site", new_site_paths)
    ->Paths("category", new_cat_paths);
index->Add(new_data);
```

### RangeSearch

RangeSearch also supports hierarchy selection via the same search parameters:

```cpp
auto result = index->RangeSearch(
    query, /*radius=*/20.0f,
    R"({"pyramid": {"ef_search": 100, "hierarchies": ["category"]}})").value();
```

### Serialize & Deserialize

Multi-hierarchy indexes serialize and deserialize transparently. The serialized format includes
all hierarchy names and their graph structures. With `store_paths: true`, both regular and
streaming serialization also persist the retained original paths, making them available through
`GetDataByIdsWithFlag` after deserialization. With the default `false`, the graph hierarchy is
persisted but the original per-ID paths are not:

```cpp
// Serialize
auto binary_set = index->Serialize().value();

// Deserialize into a new index (must use the same build params)
auto new_index = vsag::Factory::CreateIndex("pyramid", build_params).value();
new_index->Deserialize(binary_set);
```

## When to use Pyramid

- Multi-tenant services where each tenant must see results only from its own
  partition, and you would otherwise maintain one index per tenant.
- Content catalogs with hierarchical tags (language / region / category) where
  queries always scope to a known prefix.
- Workloads with many small partitions: `no_build_levels` and `index_min_size`
  let you skip graph construction for partitions too small to benefit.

If you don't need path-based scoping, [HGraph](hgraph.md) is simpler and generally
faster.

Use [Index Diagnosis](../tuning/diagnostics.md#index-diagnosis) to inspect Pyramid tree structure,
per-subindex quality, sampled base recall, and duplicate ratios reported by `GetStats()`.
For each hierarchy, `root_graphs` reports `root_graph_type`, `bottom_graph_storage_type`,
`bottom_graph_node_count`, `bottom_graph_size`, `route_graph_count`, `route_node_counts`, and
`route_graph_size`.
`AnalyzeIndexBySearch` also reports path-scoped query recall, distance, latency, and, when reorder
is enabled, quantization metrics. Its query dataset must carry the same default or named-hierarchy
paths required by `KnnSearch`. For a batched dataset, the outer path collection has one row per
query: the legacy overload supplies one path string per row (and uses `|` for a union), while the
structured overload supplies one or many atomic paths per row and permits literal `|`
characters. The C++ `analyze_index` tool (deprecated; the pip CLI `pyvsag-analyze-index` supports HGraph
indexes only, so this tool remains available for other index types until its removal) cannot
currently load hierarchy paths from its dense query file, so use the C++ API for path-scoped dynamic
analysis.

## Mark remove

Pyramid supports `RemoveMode::MARK_REMOVE`. Calling `Remove(ids)` (the default
mode) tombstones the given ids: they are excluded from subsequent search results,
`GetNumElements()` drops by the number removed, and `GetNumberRemoved()` reports
the running total. Removing an id that is absent or already removed is a no-op.
`RemoveMode::FORCE_REMOVE` is not supported and returns an error.

Mark-removed vectors still occupy memory until the index is rebuilt; the space is
not physically reclaimed.

## Label lookup and persistence

Label `0` is valid. Reserved capacity does not create labels: `CheckIdExist(0)` is false
when no vector has that label, and single-ID `CalcDistanceById` returns an error for a
missing or mark-removed label.

Pyramid writes only populated label slots using the existing length-prefixed vector format.
When reading older payloads containing unused slots, it uses the stored vector count to
discard the unused suffix and rebuild label mappings. Both seekable and streaming formats
support this recovery. Older readers can still parse newly written payloads, but do not gain
the corrected lookup behavior; upgrade the reader as well.

## See also

- [5-Minute Quickstart](../guide/quickstart.md)
- [Index Parameters](../resources/index_parameters.md)
- [Graph Enhancement](../advanced/enhance_graph.md)
- [HGraph](hgraph.md)

## Experimental adaptive NSW pruning

Pyramid reuses the [adaptive neighbor selector](adaptive_pruning.md) used by HGraph. Parameters are flat fields under `index_param` and `adaptive_pruning` is a boolean; the old
experimental nested object and the removed `fill_rejected` option are rejected, so indexes
using that experimental schema must be rebuilt. Configure its flat fields once under `index_param`; it applies to the bottom graph of each built path node, including a `single_layer` root and the bottom of a `multi_layer` root. Routing layers keep their existing fixed-alpha selection. Flat nodes start using the policy when they are promoted to NSW graphs.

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

These fields belong inside `index_param`; the example is an experiment configuration, not a recommended default for every dataset.

| Field | Default | Meaning |
| --- | --- | --- |
| `adaptive_pruning` | `false` | Use the shared multi-pass selector during NSW insertion |
| `adaptive_pruning_adjust_step` | `0.06` | Step used to relax or tighten the hierarchy's baseline alpha |
| `adaptive_pruning_apply_to_reverse` | `false` | Also re-prune full reverse lists, centered on the existing neighbor |
| `adaptive_pruning_apply_to_upper` | `false` | Reserved; enabling upper-layer adaptation is unsupported |

The policy is global, while each hierarchy retains its own effective `alpha` and maximum degree. There is no hierarchy-specific `adaptive_pruning` override. Every effective alpha must be finite, with `adjust_step >= 0`, `alpha - 2*adjust_step > 0`, and finite `alpha + 3*adjust_step`. For alpha 1.06 and step 0.06, the possible adjusted values span 0.94–1.24; these constants are not derived automatically from vector dimension.

Enabled mode requires `graph_type: "nsw"` and `metric_type: "l2"`. A build with a nonempty imported cache is rejected; an empty cache is accepted. ODescent, routing-layer adaptation, and update/refinement paths are outside this policy's scope. Reverse lists with spare capacity still append directly. The distance provider and quantizer are unchanged.

Serialization records the policy. Reload requires matching enabled state and, when enabled, matching alpha, step and scope settings. Parameters saved without this field mean disabled mode. This allows consistent subsequent `Add` operations; it does not guarantee that older VSAG binaries can read newly serialized indexes.

Compare QPS at comparable recall, together with build time and memory. Extra pruning passes can increase construction time even when the resulting graph accelerates queries. For `k=10`, Pyramid currently accepts `ef_search` only in `[1, 1000]`. A root-only GIST run with empty build paths and no query `Paths` measures unfiltered root search; its gains do not establish gains for path-filtered workloads. For RaBitQ + SQ8 reorder, construction uses the existing SQ8 distance provider; this configuration is distinct from RaBitQ 3+5 split storage.


In the GIST 1M four-combination ablation, the single-factor QPS change from filling ranged from −3.4% to +4.7%, without consistent benefit, so unconditional filling and its option were removed. Reverse adaptation remains optional: it slowed all matched recall targets at alpha=1.06 and improved them at alpha=1.2 in this experiment. Each configuration used one parallel-built index; small differences do not establish stable gains. Select the reverse setting for the dataset and target recall.
