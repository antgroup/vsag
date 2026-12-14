# Indexes

VSAG ships a family of index implementations that share a single builder-style API,
one serialization format, and one set of operations (`Build`, `Add`, `KnnSearch`,
`RangeSearch`, `Remove`, `Serialize` / `Deserialize`, ...). They differ in the data
structures and trade-offs they use under the hood.

The pages in this section cover the actively developed indexes:

| Index | Page | Best for |
|-------|------|----------|
| `hgraph` | [HGraph](hgraph.md) | General-purpose, high-recall graph with rich quantization options |
| `lazy_hgraph` | [LazyHGraph](lazy_hgraph.md) | Small-to-growing FP32 collections that start exact and later convert to HGraph |
| `ivf` | [IVF](ivf.md) | Partition-based search, high-throughput batch queries, large corpora |
| `sindi` | [SINDI](sindi.md) | Sparse vectors (BM25 / learned sparse) on inner-product |
| `simq` | [SIMQ](simq.md) | ColBERT-style multi-vector retrieval (MaxSim) |
| `sindi_v2` | [SINDI_V2](sindi_v2.md) | Sparse vectors (BM25 / learned sparse) on inner-product; supports both in-memory and disk-based I/O |
| `pyramid` | [Pyramid](pyramid.md) | Multi-tenant or tag-partitioned corpora with hierarchical paths |
| `warp` | [WARP](warp.md) | Multi-vector (ColBERT-style) documents scored with MaxSim, exact search |

`brute_force` is also available as an exact-search baseline (see
[5-Minute Quickstart](../guide/quickstart.md) and `examples/cpp/105_index_brute_force.cpp`).
WARP is the multi-vector variant of `brute_force`: same exhaustive scan, but each document is a
set of token vectors.

## Parameter conventions

All indexes share the same top-level build fields:

| Field | Values | Notes |
|-------|--------|-------|
| `dim` | positive integer | Vector dimensionality; fixed after build |
| `dtype` | `float32` / `float16` / `bfloat16` / `int8` / `sparse` | `sparse` is for SINDI / SINDI_V2 |
| `metric_type` | `l2` / `ip` / `cosine` | Must match at query time (SINDI / SINDI_V2 are `ip` only) |

Index-specific build parameters live under the `index_param` sub-object; search-time
parameters live under a sub-object named after the index (e.g. `hgraph`, `ivf`,
`sindi`, `sindi_v2`, `pyramid`). LazyHGraph also uses the `hgraph` search object after it
converts to graph phase. Concrete schemas are documented on each page and enumerated in
[Index Parameters](../resources/index_parameters.md).

For cells using `async_io` or `uring_io`, see [Async write durability](../resources/disk_index.md#async-write-durability). This applies to every index, not only disk-backed HGraph.

For cells using `async_io` or `uring_io`, see [Async write durability](../resources/disk_index.md#async-write-durability). This applies to every index, not only disk-backed HGraph.
