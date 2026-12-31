<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp, python, c, typescript
-->

# Index Parameters

VSAG configures index creation and query execution with two JSON strings shared across C++, Python (`pyvsag`), C, and TypeScript (`vsag`). This page summarizes the top-level Build and Search JSON envelopes, machine-readable JSON Schemas, shared cross-index quantization and IO keys, and core per-index parameters.

| Resource | Location |
| --- | --- |
| Online JSON Schemas | <https://vsag.io/docs/schemas/> (`index-build.schema.json`, `index-search.schema.json`) |
| In-repo JSON Schemas | `docs/schemas/index-build.schema.json`, `docs/schemas/index-search.schema.json`, `docs/schemas/README.md` |
| Public C++ constants | `include/vsag/constants.h` |
| Related guides | [Indexes](../indexes/), [Quantization](../quantization/), [Index and Quantizer Selection Guide](../tuning/selection_guide.md) |

## JSON Schemas

Every build and search JSON parameter is modeled in [JSON Schema Draft 2020-12](https://json-schema.org/draft/2020-12/schema) under `docs/schemas/` and published at <https://vsag.io/docs/schemas/>:

| Schema | Online URL | Scope |
| --- | --- | --- |
| `docs/schemas/index-build.schema.json` | <https://vsag.io/docs/schemas/index-build.schema.json> | Master Build JSON envelope across all index factory names. |
| `docs/schemas/index-search.schema.json` | <https://vsag.io/docs/schemas/index-search.schema.json> | Master Search JSON envelope across `KnnSearch` and `RangeSearch`. |
| `docs/schemas/hgraph.schema.json` | <https://vsag.io/docs/schemas/hgraph.schema.json> | Tier 1 `"hgraph"` build (`#/$defs/build`) and search (`#/$defs/search`). |
| `docs/schemas/ivf.schema.json` | <https://vsag.io/docs/schemas/ivf.schema.json> | Tier 1 `"ivf"` build and search definitions. |
| `docs/schemas/sindi_v2.schema.json` | <https://vsag.io/docs/schemas/sindi_v2.schema.json> | Tier 1 `"sindi_v2"` sparse build and search definitions. |
| `docs/schemas/simq.schema.json` | <https://vsag.io/docs/schemas/simq.schema.json> | Tier 1 `"simq"` multi-vector MaxSim build and search definitions. |
| `docs/schemas/lazy_hgraph.schema.json` | <https://vsag.io/docs/schemas/lazy_hgraph.schema.json> | Tier 2 `"lazy_hgraph"` flat-to-HGraph build and search definitions. |
| `docs/schemas/pyramid.schema.json` | <https://vsag.io/docs/schemas/pyramid.schema.json> | Tier 2 `"pyramid"` path-tree build and search definitions. |
| `docs/schemas/brute_force.schema.json` | <https://vsag.io/docs/schemas/brute_force.schema.json> | Tier 2 `"brute_force"` flat build and root/`brute_force` search definitions. |
| `docs/schemas/warp.schema.json` | <https://vsag.io/docs/schemas/warp.schema.json> | Tier 2 `"warp"` exact multi-vector MaxSim build and search definitions. |
| `docs/schemas/sindi.schema.json` | <https://vsag.io/docs/schemas/sindi.schema.json> | Tier 3 `[Legacy]` `"sindi"` build and search definitions (`"deprecated": true`). |

Each schema property carries `"x-vsag-tier"` (`1` for recommended defaults, `2` for specialized options, `3` for experimental or legacy keys) so editors, validators, and AI coding agents prioritize production defaults.

## Build JSON envelope

Pass the Build JSON string to `vsag::Factory::CreateIndex(name, json)`, `vsag::Engine::CreateIndex(name, json)`, `pyvsag.Index(name, json)`, `vsag_create_index`, or `new Index(name, json)`. Place dataset descriptors at the JSON root and nest index-specific options inside `"index_param"`:

```json
{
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
}
```

| Root field | Type | Default | Description |
| --- | --- | --- | --- |
| `dtype` | string | required | Input buffer scalar type: `"float32"`, `"float16"`, `"bfloat16"`, `"int8"`, or `"sparse"`. |
| `metric_type` | string | required | Distance metric: `"l2"` (squared Euclidean), `"ip"` (`1 - dot`), or `"cosine"` (`1 - cos_sim`). |
| `dim` | int | required (`4096` for `"sparse"`) | Positive vector or token dimension; required whenever `dtype` is not `"sparse"`. |
| `repr` | string | inferred | Optional layout hint: `"dense"`, `"sparse"`, or `"multi_vector"` (`"sparse"` required if explicit with `dtype: "sparse"`). |
| `extra_info_size` | int | `0` | Fixed byte width per vector for attached binary metadata (`0` disables); see [Extra Info](../advanced/extra_info.md). |
| `index_param` | object | `{}` (required on `"pyramid"`) | Index-specific construction, quantization, and storage IO options. |
| `lazy_hgraph` | object | unset | `"lazy_hgraph"` only: preferred top-level wrapper for `transition_threshold` and `hgraph`. |
| `lazy` | object | unset | Optional `{"enabled": true, "transition_threshold": 1000}` wrapper on `"hgraph"` or `"ivf"`. |

- **`dtype` vs. quantizer names:** root `dtype` uses `"float16"` and `"bfloat16"` to describe input `Dataset` buffers, whereas `base_quantization_type` and `precise_quantization_type` inside `index_param` use `"fp16"` and `"bf16"` to select internal storage codecs.
- **Strict key validation:** VSAG rejects unrecognized keys inside `index_param` with `INVALID_ARGUMENT`. Never place `max_degree`, `buckets_count`, or `base_quantization_type` at the JSON root.

## Search JSON envelope

Pass the Search JSON string to `KnnSearch`, `RangeSearch`, `SearchWithRequest`, `knn_search`, or `range_search`. Nest runtime traversal parameters under the index family key, and place the optional `KnnSearch` distance ceiling `"threshold"` at the JSON root:

```json
{
    "threshold": 4.0,
    "hgraph": {
        "ef_search": 100,
        "brute_force_threshold": 0.02
    }
}
```

| Index factory name | Search JSON wrapper | Mandatory inner key | Notes |
| --- | --- | --- | --- |
| `"hgraph"`, `"lazy_hgraph"` | `{"hgraph": {...}}` | `ef_search` | `"lazy_hgraph"` uses `"hgraph"` across both flat and graph phases. |
| `"ivf"` | `{"ivf": {...}}` | `scan_buckets_count` | Controls probed centroid buckets and coarse `factor` pool size. |
| `"sindi_v2"` | `{"sindi_v2": {...}}` | none (`n_candidate` defaults to `0`) | `n_candidate: 0` defaults the coarse pool to `500 * topk` (`<= 500 * topk`). |
| `"simq"` | `{"simq": {...}}` | none (`coarse_k` / `rerank_k` inherit build values) | Positive values override build-time `coarse_k` and `rerank_k`. |
| `"pyramid"` | `{"pyramid": {...}}` | `ef_search` | Enforces `1 <= ef_search <= max(100 * topk, 1000)` on `KnnSearch`. |
| `"brute_force"`, `"warp"` | root `{"parallelism": 4}` or `{"brute_force": {...}}` | none (`{}` uses defaults) | Do **not** nest WARP search options under `"warp"`. |
| `"sindi"` (`[Legacy]`) | `{"sindi": {...}}` | none (`n_candidate` defaults to `0`) | Use `"algorithm": "maxscore"` for serial KNN on legacy snapshots with precomputed BM25 scores. The default is `"sindi"`. |

### Shared runtime search keys

| Parameter | Placement | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `threshold` | JSON root | float | unset | Finite `KnnSearch` distance ceiling; hits with `distance > threshold` are discarded. |
| `parallelism` | index object (or root on flat indexes) | int | `1` | Intra-query worker threads (`<= 0` clamps to `1`; requires an `Engine` thread-pool `Resource`). |
| `timeout_ms` | index object | int | unlimited | Best-effort per-query elapsed-time budget in milliseconds; omit to disable. |
| `enable_reorder` | `hgraph`, `ivf` | bool | `true` | Rescore coarse candidates against precise codes when built with `use_reorder: true`. |
| `factor` | `hgraph`, `ivf`, `pyramid` | float | `0.0` (`hgraph`), `2.0` (`ivf`) | Coarse candidate pool multiplier (`factor * topk`) retained before precise reranking. |

## Common cross-index build parameters

Dense indexes ([HGraph](../indexes/hgraph.md), [IVF](../indexes/ivf.md), [LazyHGraph](../indexes/lazy_hgraph.md) inside `hgraph`, [Pyramid](../indexes/pyramid.md), and [BruteForce](../indexes/brute_force.md)) share a consistent set of quantization, IO, and attribute keys inside `index_param`.

### Quantization and reranking

| Parameter | Type | Default | Supported indexes | Description |
| --- | --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | `hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, `brute_force`, `warp` | Base traversal codec; Tier 1 defaults are `fp32`, `fp16`, `sq8`, `sq8_uniform`, and `rabitq`. See [Quantization](../quantization/). |
| `use_reorder` | bool | `false` | `hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, `sindi_v2`, `sindi` | Maintain a higher-precision store to rescore top coarse candidates. |
| `precise_quantization_type` | string | `"fp32"` | `hgraph`, `ivf`, `lazy_hgraph`, `pyramid` | Rerank codec when `use_reorder: true` (`"fp32"`, `"fp16"`, `"bf16"`, or `"rabitq"` for `x+y` split). |
| `store_raw_vector` | bool | `false` | `hgraph`, `pyramid`, `brute_force` | Retain unquantized raw vectors (or cosine norms on BruteForce) for `GetRawVectorByIds`. |
| `train_sample_count` | int | `65536` | `hgraph`, `ivf` | Vectors sampled for quantizer and centroid training (`>= 512` when set explicitly). [Ginger PCA](../quantization/rabitq_split.md#pca-navigation) uses the entire HGraph training input. |
| `use_attribute_filter` | bool | `false` | `hgraph`, `ivf`, `brute_force` | Build attribute inverted lists for structured predicates; see [Filtering and Hybrid Search](../advanced/filtered_search.md). |

### Quantizer tuning keys

| Parameter | Type | Default | Applies to | Description |
| --- | --- | --- | --- | --- |
| `base_pq_dim` | int | `1` | `pq`, `pqfs` | Subspace count; set explicitly to an exact divisor of `dim` (or reduced TQ dimension). |
| `sq4_uniform_trunc_rate` | float | `0.05` | `sq4_uniform` (`hgraph`, `lazy_hgraph`) | Symmetric outlier clipping fraction in `[0.0, 0.5]`. |
| `rabitq_bits_per_dim_base` | int | `1` | `rabitq`, `simq` (`rabitq_split`) | Base bits per dimension (`[1, 8]`), or filter bits `x` in [RaBitQ x+y Split](../quantization/rabitq_split.md). |
| `rabitq_bits_per_dim_precise` | int | unset | `rabitq` split, `simq` (`rabitq_split`) | Supplement bits `y` (`x + y <= 8`); activates `x+y` split when paired with `use_reorder: true`. |
| `rabitq_bits_per_dim_query` | int | `32` | `rabitq`, `simq` (`rabitq_split`) | Query quantization bit width (`4` or `32`; split mode requires `32`). |
| `rabitq_use_fht` | bool | `false` | `rabitq` (`hgraph`, `ivf`, `pyramid`) | Apply Fast Hadamard Transform rotation before RaBitQ quantization. |
| `rabitq_pca_dim` | int | `0` | `rabitq`, `tq` (`pca`) | PCA output dimension (`0` keeps full input dimension). |
| `rabitq_error_rate` | float | `1.9` | `rabitq` (`hgraph`, `ivf`, `pyramid`) | Positive lower-bound error multiplier stored in RaBitQ codes. |
| `fast_encode_rabitq` | bool | `true` | `rabitq` (`hgraph`, `ivf`, `pyramid`) | Enable coordinate-adjustment fast encoding for multi-bit RaBitQ (`> 1` bit). |
| `fast_encode_rabitq_rounds` | int | `6` | `rabitq` (`hgraph`, `ivf`, `pyramid`) | Coordinate-adjustment rounds in `[1, 32]` when `fast_encode_rabitq` is `true`. |
| `saq_avg_bits` | float | `4.0` | `saq` (`hgraph`, `ivf`, `pyramid`) | Target average bits per dimension in `[1.0, 8.0]`; see [SAQ](../quantization/saq.md). |
| `saq_segment_count` | int | `0` | `saq` (`hgraph`, `ivf`, `pyramid`) | `0` learns 64-dim-aligned segment boundaries automatically; positive values fix segment count. |
| `saq_random_rotation` | bool | `true` | `saq` (`hgraph`, `ivf`, `pyramid`) | Apply a deterministic orthogonal rotation inside each SAQ segment. |
| `tq_chain` | string | unset | `tq` (`hgraph`, `lazy_hgraph`, `pyramid`) | Comma-separated pipeline ending in a terminal quantizer (such as `"pca, rom, sq8_uniform"`). |
| `mrle_dim` | int | `0` | `tq` (`mrle`) | Prefix output dimension in `[0, dim]` for an `mrle` stage (`0` keeps `dim`). |

### Storage IO and block read caches

| Parameter | Type | Default | Supported indexes | Description |
| --- | --- | --- | --- | --- |
| `base_io_type` | string | `"block_memory_io"` (`"memory_io"` on `ivf`, `"async_io"` on `simq`) | `hgraph`, `ivf`, `pyramid`, `brute_force`, `warp`, `simq` | Base vector storage backend (`block_memory_io`, `memory_io`, `buffer_io`, `async_io`, `uring_io`, `mmap_io`, `reader_io`). |
| `precise_io_type` | string | `"block_memory_io"` | `hgraph`, `ivf`, `pyramid` | Precise rerank storage backend (`hgraph` also accepts `user_defined_io`; `ivf` supports `reader_io`). |
| `base_supplement_io_type` | string | `base_io_type` | `hgraph`, `ivf`, `pyramid` | Separate backend (such as `"async_io"`) for RaBitQ `x+y` split `y`-bit supplement records. |
| `base_file_path`, `precise_file_path` | string | `"./default_file_path"` | disk-backed `*_io_type` | Backing file path; always assign distinct paths per index and component. See [Disk-Backed Search](../scenarios/disk_search.md). |
| `base_enable_read_cache`, `precise_enable_read_cache` | bool | `false` | `hgraph`, `ivf` (`base_*` also on `simq`) | Enable the in-memory block LRU read cache on disk-backed IO backends. |
| `base_cache_total_size`, `precise_cache_total_size` | uint64 | `268435456` | `hgraph`, `ivf` (`base_*` also on `simq`) | Block read-cache byte budget (default 256 MiB). |

## Tier 1 index parameters (recommended defaults)

### HGraph (`"hgraph"`)

General-purpose hierarchical proximity graph for dense single-vector search (`examples/cpp/103_index_hgraph.cpp`). Full parameter catalog: [HGraph](../indexes/hgraph.md).

```json
{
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
}
```

| Parameter | Phase | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `max_degree` | build | int | `64` | Maximum bottom-layer out-degree in `[4, max(dim, 128)]` (typical `16`–`64`). |
| `ef_construction` | build | int | `400` | Build beam width in `[max_degree, max(1000, 100 * max_degree)]`. |
| `build_thread_count` | build | int | `100` | Worker threads for parallel graph construction. |
| `graph_type` | build | string | `"nsw"` | Graph builder: `"nsw"` (incremental), `"odescent"` (batch), or Tier 3 `"pipnn"`. |
| `support_force_remove` | build | bool | `false` | Enable physical deletion and graph repair (`RemoveMode::FORCE_REMOVE`). |
| `ef_search` | search (`"hgraph"`) | int64 | required | Search candidate beam width (`>= 1`; keep `>= topk`). |
| `brute_force_threshold` | search (`"hgraph"`) | float | `0.0` | Filter `ValidRatio()` cutoff in `[0.0, 1.0]` triggering exact flat-scan fallback. |
| `early_stop` | search (`"hgraph"`) | object | unset | L2/cosine distance-ratio early stop: `{"type": "distance", "alpha": 1.15}`. |
| `skip_ratio` | search (`"hgraph"`) | float | `0.2` | Invalid-candidate filter skip ratio in `[0.0, 1.0]` (`skip_strategy`: `"deterministic_accumulative"` or `"random"`). |
| `rabitq_one_bit_search` | search (`"hgraph"`) | bool | `false` | Enable RaBitQ filter-bit traversal and lower-bound screening. |

### IVF (`"ivf"`)

Centroid-partitioned inverted-file index for batch throughput and tight-RAM dense corpora (`examples/cpp/106_index_ivf.cpp`). Full parameter catalog: [IVF](../indexes/ivf.md).

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "partition_strategy_type": "ivf",
        "ivf_train_type": "kmeans",
        "buckets_count": 256,
        "base_quantization_type": "sq8",
        "use_residual": true,
        "use_reorder": true,
        "precise_quantization_type": "fp16"
    }
}
```

```json
{
    "ivf": {
        "scan_buckets_count": 16,
        "factor": 2.0
    }
}
```

| Parameter | Phase | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `partition_strategy_type` | build | string | `"ivf"` | `"ivf"` (single-level centroids) or `"gno_imi"` (two-level product centroids). |
| `buckets_count` | build | int | `10` | Total inverted-list buckets under `"ivf"` (typically `sqrt(N)` to `4 * sqrt(N)`). |
| `ivf_train_type` | build | string | `"kmeans"` | Centroid trainer: `"kmeans"`, `"e_means"`, `"kmedoids"` (`float32`), or `"random"`. |
| `use_residual` | build | bool | `false` | Encode vectors as centroid residuals (`x - c`). |
| `precise_codes_layout` | build | string | `"flat"` | Precise store layout: `"flat"` or bucket-colocated `"bucket"` (`buckets_per_data: 1`). |
| `thread_count` | build | int | `1` | Internal worker thread pool size for IVF build tasks. |
| `scan_buckets_count` | search (`"ivf"`) | int64 | required | Number of nearest buckets probed per query. |
| `factor` | search (`"ivf"`) | float | `2.0` | Coarse candidate pool multiplier (`factor * topk`) retained before reranking. |

### SINDI_V2 (`"sindi_v2"`)

Term-first sparse inverted index for BM25 and learned sparse vectors across memory and disk IO (`examples/cpp/109_index_sindi.cpp`). Full parameter catalog: [SINDI_V2](../indexes/sindi_v2.md).

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": "fp16",
        "use_reorder": true,
        "rerank_type": "fp32",
        "term_io": {
            "type": "memory_io"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
}
```

```json
{
    "sindi_v2": {
        "n_candidate": 50,
        "query_prune_ratio": 0.0
    }
}
```

| Parameter | Phase | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `term_id_limit` | build | uint32 | `1000000` | Vocabulary bound in `(0, 50000000]` (`>= max_term_id` unless `remap_term_ids: true`). |
| `window_size` | build | uint32 | `50000` | Documents grouped per posting window, in `[10000, 60000]`. |
| `doc_prune_ratio` | build | float | `0.0` | Lowest-weight mass fraction pruned per document during ingestion, in `[0.0, 1.0)`. |
| `use_quantization` | build | bool or `"fp16"` | `false` | Posting weight codec: `false` (`fp32`), `true` (`sq8`), or `"fp16"`. |
| `rerank_type` | build | string | `"fp32"` | Forward rerank format when `use_reorder: true`: `"fp32"`, `"fp16"`, or `"dmq8"`. |
| `remap_term_ids` | build | bool | `false` | Map wide or sparse external `uint32` term IDs into compact internal IDs. |
| `term_io` | build | object | `{"type": "reader_io"}` | Posting backend for `Deserialize`. `Build` creates postings in memory. |
| `rerank_io` | build | object | `{"type": "block_memory_io"}` | Forward rerank backend (`block_memory_io`, `reader_io`, `mmap_io`, `buffer_io`, `async_io`). |
| `n_candidate` | search (`"sindi_v2"`) | uint32 | `0` | Coarse candidate pool before reranking (`0` uses `500 * topk`; must be `<= 500 * topk`). |
| `query_prune_ratio` | search (`"sindi_v2"`) | float | `0.0` | Fraction of low-weight query terms skipped by count, in `[0.0, 1.0)`. |
| `filter_callback_limit` | search (`"sindi_v2"`) | uint64 | `0` | Maximum `Filter::CheckValid` calls per filtered query (`0` means unlimited). |
| `window_parallelism` | search (`"sindi_v2"`) | uint32 | `1` | Parallel KNN slots (`[1, 16]`) on immutable in-memory indexes with `SearchResource`. |

### SIMQ (`"simq"`)

Two-stage representative-graph token routing and MaxSim reranking for multi-vector retrieval in C++ (`examples/cpp/114_index_simq.cpp`). Requires `metric_type: "ip"` and `dtype` in `{"float32", "float16"}`. Full parameter catalog: [SIMQ](../indexes/simq.md).

```json
{
    "dtype": "float32",
    "metric_type": "ip",
    "dim": 128,
    "repr": "multi_vector",
    "index_param": {
        "base_io_type": "memory_io",
        "quantization_type": "fp16",
        "init_cluster_ratio": 0.2,
        "max_cluster_size": 64,
        "split_start_idx": 32,
        "coarse_k": 8,
        "rerank_k": 100
    }
}
```

```json
{
    "simq": {
        "coarse_k": 16,
        "rerank_k": 120
    }
}
```

| Parameter | Phase | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `base_io_type` | build | string | `"async_io"` | Document-token backend; override to `"memory_io"` or `"block_memory_io"` for pure RAM builds. |
| `quantization_type` | build | string | `"fp32"` | Token storage codec: `"fp32"`, `"fp16"`, `"bf16"`, `"sq8_uniform"`, or `"int8"`. |
| `rerank_quantization_type` | build | string | `"fp32"` | `"fp32"` keeps `quantization_type`; `"rabitq_split"` enables static `x+y` split reranking. |
| `init_cluster_ratio` | build | float | `0.2` | Fraction of base tokens sampled as initial cluster seeds, in `(0.0, 1.0]`. |
| `max_cluster_size` | build | int64 | `64` | Token-count threshold (`> 1`) triggering cluster splitting. |
| `split_start_idx` | build | int64 | `32` | Split offset in `(1, max_cluster_size)` within the distance-sorted overflowing cluster. |
| `coarse_k` | build & `"simq"` search | int64 | `8` (search `-1` uses build) | Representative clusters probed per query token. |
| `rerank_k` | build & `"simq"` search | int64 | `100` (search `-1` uses build) | Maximum candidate documents rescored with MaxSim. |
| `rabitq_pruning` | search (`"simq"`) | bool | `true` | Prune `rabitq_split` KNN supplement reads using probabilistic lower bounds. |

## Tier 2 index parameters (specialized)

### LazyHGraph (`"lazy_hgraph"`)

Serves exact flat scans on tiny tables and promotes in place to HGraph at `transition_threshold` (`examples/cpp/111_index_lazy_hgraph.cpp`). Queries always use the `"hgraph"` search wrapper. Full parameter catalog: [LazyHGraph](../indexes/lazy_hgraph.md).

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "lazy_hgraph": {
        "transition_threshold": 1000,
        "hgraph": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 200
        }
    }
}
```

| Parameter | Location | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `transition_threshold` | `lazy_hgraph` (or `index_param`) | uint64 | `1000` | Positive live-vector count (`>= 1`) triggering one-way flat-to-HGraph promotion. |
| `hgraph` | `lazy_hgraph` (or `index_param`) | object | `{}` | Target [HGraph](../indexes/hgraph.md) `index_param` object (`user_defined_io` unsupported). |

### Pyramid (`"pyramid"`)

Path-partitioned hierarchical proximity graph for `/`-delimited multi-tenant and catalog trees via `Dataset::Paths` (`examples/cpp/107_index_pyramid.cpp`). `index_param` is mandatory at creation time. Full parameter catalog: [Pyramid](../indexes/pyramid.md).

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 200,
        "no_build_levels": [0],
        "index_min_size": 32,
        "store_paths": true
    }
}
```

```json
{
    "pyramid": {
        "ef_search": 100,
        "subindex_ef_search": 50
    }
}
```

| Parameter | Phase | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `hierarchies` | build | array | `[]` | Named path trees (`"site"` or `{"name": "site", ...}` per-hierarchy overrides). |
| `no_build_levels` | build | int[] | `[]` | 0-indexed tree levels (`0` is root) that skip sub-graph construction. |
| `index_min_size` | build | int | `0` | Minimum partition size to construct a sub-graph (smaller nodes stay flat). |
| `root_graph_type` | build | string | `"single_layer"` | Level-`0` root topology: `"single_layer"` or `"multi_layer"` (omit if `0` is in `no_build_levels`). |
| `store_paths` | build | bool | `false` | Persist original input paths for `GetDataByIdsWithFlag(..., DATA_FLAG_PATH)`. |
| `ef_search` | search (`"pyramid"`) | int | required | Beam ceiling and level-`0` root width (`1 <= ef_search <= max(100 * topk, 1000)` on `KnnSearch`). |
| `subindex_ef_search` | search (`"pyramid"`) | int | `50` | Base beam width scaled adaptively across non-root sub-graphs. |

### BruteForce (`"brute_force"`) and WARP (`"warp"`)

Exhaustive exact baselines for single-vector ([BruteForce](../indexes/brute_force.md), `examples/cpp/105_index_brute_force.cpp`) and multi-vector MaxSim ([WARP](../indexes/warp.md), `examples/cpp/110_index_warp.cpp`) collections. `index_param` is optional on both, and queries take root-level options such as `{"parallelism": 4}` or `"{}"`:

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128
}
```

```json
{
    "parallelism": 4
}
```

| Parameter | `"brute_force"` | `"warp"` | Default | Description |
| --- | --- | --- | --- | --- |
| `base_quantization_type` | all dense quantizers except `tq`/`int8` | `fp32`, `fp16`, `bf16`, `sq8_uniform`, `int8` | `"fp32"` | Vector or token storage codec. |
| `base_io_type`, `base_file_path` | supported | supported | `"block_memory_io"` | Flat storage IO backend and disk file path. |
| `resize_increase_count_bit` | supported | supported | `10` | `log2` of capacity growth increment (`[1, 31]`). |
| `base_pq_dim`, `store_raw_vector`, `thread_count`, `use_attribute_filter` | supported | rejected | see [BruteForce](../indexes/brute_force.md) | Single-vector BruteForce options (rejected by WARP). |

## Runtime parameter tuning

After building an index, you can adjust runtime prefetch strides or switch select quantizer/reorder configurations online via `Index::Tune`; see [Online Optimization and Diagnostics](../tuning/diagnostics.md#online-tuning-indextune). For automated build and search parameter sweeps against recall and latency targets, see [Automated Tuning and Evaluation](../tuning/autotune_and_eval.md).

## Experimental and advanced parameters (Tier 3)

Tier 3 options (`"x-vsag-tier": 3` in `docs/schemas/index-build.schema.json` and `docs/schemas/index-search.schema.json`) are isolated from default configurations and carry explicit `[Experimental]` or `[Legacy]` markers:

| Feature or index | Marker | Schema / keys | Canonical reference |
| --- | --- | --- | --- |
| Legacy SINDI (`"sindi"`) | `[Legacy]` | `docs/schemas/sindi.schema.json` (`"deprecated": true`) | [SINDI (Legacy)](../indexes/sindi.md) — use [SINDI_V2](../indexes/sindi_v2.md) for all new sparse indexes. |
| PiPNN batch graph builder | `[Experimental]` | `graph_type: "pipnn"`, `pipnn_*` (`hgraph`, `pyramid`) | [HGraph Tier 3](../indexes/hgraph.md#pipnn-batch-graph-construction), [Pyramid Tier 3](../indexes/pyramid.md#pipnn-batch-and-incremental-construction). |
| Adaptive L2 neighbor pruning | `[Experimental]` | `adaptive_pruning*` (`hgraph`, `pyramid`) | [Adaptive Neighbor Pruning](../indexes/adaptive_pruning.md). |
| HGraph Ginger preset | `[Experimental]` | `rabitq_fused_datacell`, `use_ginger` | [Enable TQ4 PCA, in-memory 4+4 and compressed CSR on fused split](../quantization/rabitq_split.md#pca-navigation). |
| Fused RaBitQ & MCI routing | `[Experimental]` | `rabitq_fused_*`, `use_mci`, `mci_*`, `use_hybrid_traversal`, `use_pathseer` | [HGraph MCI Companion](../indexes/hgraph_mci_companion.md), [RaBitQ x+y Split Tier 3](../quantization/rabitq_split.md#experimental-and-legacy-variants-tier-3). |
| Conjugate graph enhancement | `[Experimental]` | `use_conjugate_graph`, `use_conjugate_graph_search` (`hgraph`) | [Graph Enhancement](../indexes/enhance_graph.md). |
| Local scalar quantizers & SQ4 | `[Experimental]` | `sq8_local`, `sq4_local`, `sq4` | [Scalar Quantization Tier 3](../quantization/sq.md#experimental-and-legacy-variants-tier-3). |
| SINDI_V2 parallel profiling | `[Experimental]` | `parallel_rerank_reads`, `profile_search`, `diagnose_search`, `profile_cpu` | [SINDI_V2 Tier 3](../indexes/sindi_v2.md#experimental-and-advanced-parameters-tier-3). |
