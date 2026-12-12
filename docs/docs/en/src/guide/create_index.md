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
  Range search and raw-vector retrieval depend on the configuration; check
  `CheckFeature` before use.
- IVF is restricted to FP32 input and FP32 base quantization, ordinary IVF
  K-means partitioning on CPU, one bucket per vector, no residual coding,
  reorder, attributes, extra info or bucket graph. Both threshold and training
  sample count must cover the bucket count. Remove and vector update are not
  supported; `disable_bucket_scan` must not be enabled.
- Lazy serialization uses a separate format with target, phase and configuration
  checks. Restore using the same lazy target and configuration; native target
  files are not interchangeable with lazy files.

The legacy [`lazy_hgraph`](../indexes/lazy_hgraph.md) entry point keeps its
existing nested parameters, identity and serialization format. Do not combine
it with the top-level `lazy` option.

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
