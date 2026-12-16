# Creating an Index

All VSAG indexes are built through `vsag::Factory::CreateIndex(name, build_params_json)`. The
`name` selects the implementation; `build_params_json` configures dimension, metric, and
index-specific options.

## Supported Index Types

| Name | Description | Page | Example |
|------|-------------|------|---------|
| `hgraph` | Improved graph index with richer quantization options | [HGraph](../indexes/hgraph.md) | `examples/cpp/103_index_hgraph.cpp` |
| `ivf` | Inverted file with quantization | [IVF](../indexes/ivf.md) | `examples/cpp/106_index_ivf.cpp` |
| `sindi` | Sparse-vector index (e.g. BM25, SPLADE) | [SINDI](../indexes/sindi.md) | `examples/cpp/109_index_sindi.cpp` |
| `sindi_v2` | Sparse-vector index (e.g. BM25, SPLADE) supporting both in-memory and disk-based I/O | [SINDI_V2](../indexes/sindi_v2.md) | See below |
| `pyramid` | Multi-tenant / tag-partitioned graph index | [Pyramid](../indexes/pyramid.md) | `examples/cpp/107_index_pyramid.cpp` |
| `brute_force` | Exact exhaustive search; useful as baseline | — | `examples/cpp/105_index_brute_force.cpp` |

## Common Top-Level Fields

| Field | Values | Notes |
|-------|--------|-------|
| `dim` | positive integer | Fixed after build |
| `dtype` | `float32` / `fp16` / `bf16` / `int8` | Public API currently uses `float32` |
| `metric_type` | `l2` / `ip` / `cosine` | Must match at query time |

## Optional lazy construction

Enable the top-level `lazy` feature on `hgraph` or `ivf` to start with an
exhaustive BruteForce index and materialize the selected target synchronously
when the collection grows. Target build parameters remain in `index_param`.
For example:

```json
{
    "dim": 128,
    "dtype": "float32",
    "metric_type": "l2",
    "lazy": {"enabled": true, "transition_threshold": 1000},
    "index_param": {"base_quantization_type": "fp32", "max_degree": 32}
}
```

Pass this JSON to `Factory::CreateIndex("hgraph", params)`. The threshold is a
positive integer (default `1000`). Omit `lazy`, or set `enabled` to `false`,
to use the ordinary index. Other enabled targets and unknown lazy keys are rejected.

- `Build` below the threshold stays flat; at or above it the target is built
  directly. `Add` can trigger a one-way transition based on the live flat count.
  If promotion fails, successfully inserted flat data remains present; a later
  `Add` can retry. Promotion temporarily holds both indexes and replay data.
- Search uses the target's search object (`hgraph` or `ivf`) in both phases;
  use valid target search parameters even when the collection is small. Only
  single-query search is supported, including ID filtering. Iterator/session,
  batch search, `UpdateId` and streaming serialization are not supported.
- HGraph supports dense `float32`, `fp16`, `bf16` inputs, with extra-info
  filtering when configured. Attribute filtering, fused RaBitQ, incremental
  PIPNN and MCI are excluded. Only independent in-memory I/O is supported.
  Generic lazy HGraph requires the current payload format and persistent reorder
  settings. It rejects `use_old_serial_format=true` and `ignore_reorder=true`
  to avoid losing raw vectors or precise codes during serialization or cloning.
  Generic lazy rejects `graph_type="odescent"` and `build_by_base=true` because
  the snapshot configuration cannot preserve them. RaBitQ base codes require
  `store_raw_vector=true` or precise-code reordering to keep accepting `Add`
  after promotion. Reordering from base codes alone does not suffice.
  Range search and raw-vector retrieval depend on the configuration; check
  `CheckFeature` before use.
- IVF is restricted to FP32 input and FP32 base quantization, ordinary IVF
  K-means partitioning on CPU, one bucket per vector, no residual coding,
  reorder, attributes, extra info or bucket graph. Both threshold and training
  sample count must cover the bucket count. Remove and vector update are not
  supported; `disable_bucket_scan` must not be enabled.
- Generic lazy KNN and range search require one query and nonempty target parameters
  in both phases (`hgraph.ef_search` or `ivf.scan_buckets_count`). Do not rely on
  legacy flat defaults or batch behavior. KNN requires positive `k`.
  Flat IVF validates the IVF parameters but scans every row: only `ivf.parallelism`
  controls the scan. Bucket selection, reordering and timeout do not limit it.
- Generic HGraph capabilities stay fixed across promotion. Range search requires
  FP32, FP16, BF16, SQ8-local or SQ4-local base codes. Raw vector retrieval requires
  float32 input, FP32 base codes and a non-cosine metric. Cosine norms retained for
  replay do not enable raw retrieval. `GetIndexType()` identifies the target, not
  the current phase; use `CheckFeature` to check operations.
- Lazy serialization uses a separate format with target, phase and configuration
  checks. Restore using the same lazy target and configuration; native target
  files are not interchangeable with lazy files.

The legacy [`lazy_hgraph`](../indexes/lazy_hgraph.md) entry point keeps its
existing nested parameters, identity and serialization format. Do not combine
it with the top-level `lazy` option.
Load existing v1 files through `lazy_hgraph`, not through `hgraph` with `lazy` enabled.
To migrate, rebuild from the original vectors and IDs with the new configuration and
serialize the new index. Saving the legacy index again still writes v1.

For both entry points, the `Add` that reaches the threshold builds the target
synchronously. Searches, writes and serialization wait for the build to finish.
Serialization also takes exclusive access for the snapshot; do not call back into
the same index from a writer.

After generic lazy HGraph promotion, `Serialize` and `Clone` reject snapshots with
outstanding marked deletions (`UNSUPPORTED_INDEX_OPERATION`). The native payload
does not retain those deletion markers. Rebuild from live rows before saving.

## Examples

### HGraph

HGraph uses `index_param` as the build-time sub-object (`hgraph` is reserved for search-time
parameters like `ef_search`). See `examples/cpp/103_index_hgraph.cpp`.

```cpp
std::string params = R"(
{
    "dim": 128,
    "dtype": "float32",
    "metric_type": "l2",
    "index_param": {
        "base_quantization_type": "fp32",
        "max_degree": 32,
        "ef_construction": 400
    }
}
)";
auto index = vsag::Factory::CreateIndex("hgraph", params).value();
```

### HGraph with SQ8 quantization

Switch `base_quantization_type` to `sq8` to store base vectors as 8-bit scalar-quantized codes
(roughly a 4× reduction versus `fp32`) with minimal recall impact; other quantization types
(`fp16`, `bf16`, `pq`, …) are selected the same way.

```cpp
std::string params = R"(
{
    "dim": 768,
    "dtype": "float32",
    "metric_type": "ip",
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "ef_construction": 400
    }
}
)";
auto index = vsag::Factory::CreateIndex("hgraph", params).value();
```

### SINDI_V2 with disk-based I/O

```cpp
std::string params = R"(
{
    "dim": 1024,
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 30000,
        "use_reorder": true,
        "term_io": {
            "type": "async_io",
            "file_path": "/path/to/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "async_io",
            "file_path": "/path/to/sindi_v2.rerank"
        }
    }
}
)";
auto index = vsag::Factory::CreateIndex("sindi_v2", params).value();
```

See [Index Parameters](../resources/index_parameters.md) for the full reference.
