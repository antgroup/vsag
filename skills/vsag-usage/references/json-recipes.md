# VSAG Build & Search JSON Recipes

Copy-ready, schema-validated Build JSON (`Factory::CreateIndex(name, build_json)` / `pyvsag.Index(name, build_json)`) and Search JSON (`KnnSearch` / `RangeSearch` / `knn_search`) templates for VSAG's Tier 1 defaults and core Tier 2 workflows.

- Online Draft 2020-12 JSON Schemas: `https://vsag.io/docs/schemas/index-build.schema.json` and `https://vsag.io/docs/schemas/index-search.schema.json`
- Full AI context bundle: `https://vsag.io/llms-core.txt`

---

## 1. HGraph (`"hgraph"`) — Tier 1 Dense Default

Recommended general-purpose dense configuration: 8-bit scalar traversal (`sq8`) with half-precision (`fp16`) reorder in memory (`use_reorder: true`). For 2x RAM savings with zero training (`Add` works on an empty index), set `"base_quantization_type": "fp16"` and `"use_reorder": false`.

### Build JSON (`"hgraph"`)

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300,
        "build_thread_count": 8
    }
}
```

### Search JSON (`"hgraph"`)

Enforce `ef_search >= k`. Optional root-level `"threshold"` discards results with `distance > threshold` (for `"l2"`, square the Euclidean cutoff).

```json
{
    "hgraph": {
        "ef_search": 120,
        "enable_reorder": true
    }
}
```

---

## 2. IVF (`"ivf"`) — Tier 1 Partitioned & Batch Dense Search

Centroid-partitioned buckets without per-node graph edge RAM overhead. Size `buckets_count` roughly in `sqrt(N)` to `4 * sqrt(N)` (`1024`–`4096` around `1M` vectors; use `"partition_strategy_type": "gno_imi"` at `100M+` scale).

### Build JSON (`"ivf"`)

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "partition_strategy_type": "ivf",
        "ivf_train_type": "kmeans",
        "buckets_count": 1024,
        "base_quantization_type": "sq8",
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "thread_count": 8
    }
}
```

### Search JSON (`"ivf"`)

Probe `1%`–`5%` of `buckets_count`; `factor` retains `factor * k` coarse candidates for precise reranking.

```json
{
    "ivf": {
        "scan_buckets_count": 32,
        "factor": 2.0
    }
}
```

---

## 3. SINDI_V2 (`"sindi_v2"`) — Tier 1 Sparse Inverted Index

Default index for lexical (`BM25`) and learned sparse (`SPLADE`, `BGE-M3`) vectors (`dtype: "sparse"`, `metric_type: "ip"`). Never default to legacy `"sindi"`. Always specify `"term_io"` explicitly when calling `Build` (`term_io` defaults to read-only `"reader_io"`). Note `"window_size"` must fall in `[10000, 60000]`, and `"use_quantization"` accepts `"fp16"`, `true` (`sq8`), or `false` (`fp32`).

### Build JSON (`"sindi_v2"` in-memory)

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 30522,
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

### Search JSON (`"sindi_v2"`)

```json
{
    "sindi_v2": {
        "n_candidate": 100,
        "query_prune_ratio": 0.1,
        "term_prune_ratio": 0.2
    }
}
```

---

## 4. SIMQ (`"simq"`) — Tier 1 Multi-Vector MaxSim (C++17 Only)

Two-stage ColBERT/late-interaction retrieval (`Dataset::MultiVectors` for `"float32"` or `Dataset::Float16MultiVectors` for `"float16"`, paired with `Dataset::MultiVectorDim(dim)`). Requires `"metric_type": "ip"`, and persists via `Serialize` / `Deserialize` (`SerializeStreaming` is unsupported on `"simq"`).

### Build JSON (`"simq"`)

```json
{
    "dtype": "float32",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "base_io_type": "memory_io",
        "quantization_type": "fp16",
        "init_cluster_ratio": 0.1,
        "max_cluster_size": 160,
        "split_start_idx": 80,
        "coarse_k": 50,
        "rerank_k": 1000
    }
}
```

### Search JSON (`"simq"`)

```json
{
    "simq": {
        "coarse_k": 50,
        "rerank_k": 1000
    }
}
```

---

## 5. Pyramid (`"pyramid"`) — Multi-Tenant `/` Path Hierarchy (C++17)

Builds dedicated sub-graphs along `/`-delimited paths supplied via `Dataset::Paths` (for example `"tenant_a/docs"`). Setting `"no_build_levels": [0]` skips constructing a global cross-tenant root graph when every query supplies a tenant prefix.

### Build JSON (`"pyramid"`)

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 768,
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
}
```

### Search JSON (`"pyramid"`)

Attach the target path string on the query `Dataset` via `query->Paths(&query_path)`.

```json
{
    "pyramid": {
        "ef_search": 100,
        "subindex_ef_search": 50
    }
}
```

---

## 6. LazyHGraph (`"lazy_hgraph"`) — Adaptive Flat-to-Graph Promotion

Starts as an exact flat scan while live vectors stay below `transition_threshold`, then promotes in place to `HGraph` automatically. Persist with footer `Serialize` / `Deserialize` or `pyvsag` `save` / `load` (`SerializeStreaming` is unsupported).

### Build JSON (`"lazy_hgraph"`)

Note the top-level `"lazy_hgraph"` key wrapping `"transition_threshold"` and `"hgraph"`:

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 256,
    "lazy_hgraph": {
        "transition_threshold": 1000,
        "hgraph": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 200,
            "build_thread_count": 4
        }
    }
}
```

### Search JSON (`"lazy_hgraph"`)

Always use the `"hgraph"` search key with `ef_search >= k` across both flat and graph phases:

```json
{
    "hgraph": {
        "ef_search": 100
    }
}
```

---

## 7. BruteForce (`"brute_force"`) & Exact Baselines (`"warp"`)

100% recall linear scan for ground-truth computation or small tables (`"warp"` provides the corresponding C++ exact MaxSim baseline for multi-vector `Dataset::MultiVectors`).

### Build JSON (`"brute_force"`)

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128
}
```

### Search JSON (`"brute_force"` and `"warp"`)

Place `"parallelism"` and optional `"threshold"` at the JSON root (or pass `"{}"`; never wrap WARP search options in `{"warp": {...}}`).

```json
{
    "parallelism": 4
}
```

---

## 8. Disk-Backed Search (`async_io` SSD Tiering)

Keep hot graph edges and compact traversal codes in RAM (`block_memory_io`) while placing cold precise codes (HGraph) or term postings (`sindi_v2`) on NVMe SSD (`async_io`). Always assign a unique `*_file_path` per index/component (never share default `"./default_file_path"`), set `"build_by_base": true` when building HGraph directly against disk `precise_io_type`, and size read caches to at least `131072` bytes (128 KiB page multiple).

### Build JSON (`"hgraph"` RAM `sq8` + SSD `async_io` `fp32` reorder)

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "sq8",
        "base_io_type": "block_memory_io",
        "max_degree": 32,
        "ef_construction": 200,
        "use_reorder": true,
        "build_by_base": true,
        "precise_quantization_type": "fp32",
        "precise_io_type": "async_io",
        "precise_file_path": "/tmp/vsag_shard0_precise.data",
        "precise_enable_read_cache": true,
        "precise_cache_total_size": 67108864
    }
}
```

### Build JSON (`"sindi_v2"` SSD `async_io` postings + RAM rerank)

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 30522,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": true,
        "use_reorder": true,
        "remap_term_ids": true,
        "posting_cache_capacity_bytes": 134217728,
        "term_io": {
            "type": "async_io",
            "file_path": "/tmp/vsag_shard0_sindi_v2.terms"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
}
```

---

## 9. RaBitQ `3+5` Split (`"hgraph"` / `"ivf"` / `"pyramid"`)

Splits each 8-bit quantized code (`x + y <= 8`, `"rabitq_bits_per_dim_query": 32`) into a `3`-bit filter record for fast graph/bucket traversal and a `5`-bit supplement record for candidate reranking (~1 byte/dim total, zero separate `fp16`/`fp32` copy). Set `"base_supplement_io_type": "async_io"` + `"base_file_path"` to spill the `5`-bit supplement to SSD.

### Build JSON (`"hgraph"` in-memory RaBitQ `3+5` split)

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "use_reorder": true,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_error_rate": 1.9,
        "rabitq_use_fht": true,
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

### Build JSON (`"hgraph"` hybrid RAM `3`-bit filter + SSD `async_io` `5`-bit supplement)

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "use_reorder": true,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_error_rate": 1.9,
        "rabitq_use_fht": true,
        "base_io_type": "block_memory_io",
        "base_supplement_io_type": "async_io",
        "base_file_path": "/tmp/vsag_shard0_rabitq_split",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

### Search JSON (`"hgraph"` RaBitQ `3+5` split)

Always enable `"rabitq_one_bit_search": true` on `"hgraph"` and `"pyramid"` so traversal evaluates the `x`-bit filter with lower-bound pruning (IVF split buckets scan `x` bits automatically via `{"ivf": {"scan_buckets_count": 32, "factor": 10.0}}`):

```json
{
    "hgraph": {
        "ef_search": 200,
        "rabitq_one_bit_search": true,
        "rabitq_error_rate": 1.9
    }
}
```

---

## 10. Structured `Attribute Filter` (`"hgraph"`, `"ivf"`, `"brute_force"`, C++17)

Enables inverted-list attribute pruning during traversal via `Dataset::AttributeSets` and `Index::SearchWithRequest`. Supported field types are signed/unsigned 8–64-bit integers and `std::string` (float attribute fields are unsupported). String literals in filter expressions **must** use double quotes (`category = "electronics"`), negation uses prefix `!(...)`, and set membership uses `field IN [1, 2]` or `multi_in(tag, "promo|new", "|")`. Note: `"brute_force"` disables `Remove` when `"use_attribute_filter": true` is enabled.

### Build JSON (`"hgraph"` with `use_attribute_filter`)

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 256,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "use_attribute_filter": true,
        "max_degree": 32,
        "ef_construction": 200
    }
}
```

### Search JSON (`SearchRequest::params_str_`, paired with `enable_attribute_filter_ = true`)

When combining with a selective `vsag::Filter` subclass (`ValidRatio()`), set `"brute_force_threshold"` (e.g. `0.02`) to fall back automatically to an exact scan over valid rows at low pass rates:

```json
{
    "hgraph": {
        "ef_search": 120,
        "brute_force_threshold": 0.02
    }
}
```

---

## 11. Binary Vectors (`"hgraph"`, `"brute_force"`)

Bit-packed vectors ranked by Hamming distance. `"dim"` counts bits, and each row takes `ceil(dim / 8)` bytes, packed MSB-first as `np.packbits` does (`np.uint8` in `pyvsag`, `Dataset::BinaryVectors` in C++, `vsag_dataset_set_binary_vectors` in C). `"binary"` and `"hamming"` require each other; omit the quantization types. Distances are exact bit counts, so a radius of `3` keeps vectors that differ in at most 3 bits.

### Build JSON (`"hgraph"`; `"brute_force"` takes the same root keys without `index_param`)

```json
{
    "dtype": "binary",
    "metric_type": "hamming",
    "dim": 256,
    "index_param": {
        "max_degree": 32,
        "ef_construction": 200
    }
}
```

Search with the `"hgraph"` or `"brute_force"` search JSON shown above.
