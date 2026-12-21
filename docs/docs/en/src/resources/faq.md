<!-- vsag-doc
tier: 2
category: guide
status: recommended
-->

# FAQ

This page answers common questions about choosing indexes, tuning recall and latency, persisting indexes, and filtering. Each answer links to the page with full details.

## Which index should I choose?

Choose by data type first, then by scale and update pattern:

| Workload | Recommended index | Why |
| --- | --- | --- |
| Dense vectors, online search (default) | [`hgraph`](../indexes/hgraph.md) | Graph index with high recall at low latency, quantization with reorder, incremental insert and delete, and automatic tuning. |
| Large dense collections or batch queries | [`ivf`](../indexes/ivf.md) | Partitions vectors into buckets and scans only the closest buckets, which lowers memory and raises throughput. |
| Sparse vectors (BM25, SPLADE, BGE-M3 sparse) | [`sindi_v2`](../indexes/sindi_v2.md) | Inverted index for `dtype: "sparse"` with `metric_type: "ip"`. |
| Multi-vector documents (ColBERT-style MaxSim) | [`simq`](../indexes/simq.md) | Scores documents that hold several vectors each. |

Tier 2 indexes cover narrower cases: [`lazy_hgraph`](../indexes/lazy_hgraph.md) for collections that start small and grow, [`pyramid`](../indexes/pyramid.md) for tenant or path partitions, and [`brute_force`](../indexes/brute_force.md) for small datasets and exact-recall baselines.

VSAG 1.1.0 removed the `hnsw`, `fresh_hnsw`, and `diskann` index types; creating them now returns an unsupported-index error. Use `hgraph` for in-memory graph search, and see [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md) for workloads that previously used DiskANN.

Related pages: [Index Overview](../indexes/), [Index and Quantizer Selection Guide](../tuning/selection_guide.md).

## How should I save and load an index?

VSAG has two binary formats, and they are not interchangeable:

| Format | Write and read calls | Use it for |
| --- | --- | --- |
| Streaming (recommended for C++) | `SerializeStreaming` → `Index::Load` (or `DeserializeStreaming`) | Single-file C++ serving. `Index::Load` creates the index from file metadata and lets `LoadParameters` choose memory or disk placement. |
| Segment and stream | `Serialize` → `Deserialize` with `BinarySet`, `ReaderSet`, or a stream; `pyvsag` `save` / `load` | Key-value or object storage, Python, and indexes that need this format: `simq`, `lazy_hgraph`, and HGraph MCI. |

The legacy `Serialize` / `BinarySet` path remains supported. Always read a file with the API family that wrote it.

Related pages: [Persistence and Loading](../scenarios/persistence.md), [Serialization Types](../api/serialization.md).

## Why does the same parameter set perform very differently on different datasets?

Search difficulty depends on the data distribution, not only on vector count and dimension. Datasets with clear neighbor structure reach the right region quickly. Datasets with blurred neighbor boundaries, uneven per-dimension ranges, or noisy embeddings need more candidates for the same recall.

For HGraph, `ef_search` sets how many candidates the search keeps and expands. A larger value raises recall and latency, and latency grows roughly linearly with it. If dataset A reaches 95% recall at `ef_search = 80` and dataset B needs `ef_search = 300`, B is harder to search; the index has not degraded.

Compare datasets at a fixed target recall instead of a fixed `ef_search`:

1. Tune `ef_search` on each dataset until it reaches the target recall, such as 95% or 98%.
2. Compare QPS and P50 / P95 / P99 latency at that recall.
3. Report dataset name and size, dimension, index parameters, target and measured recall, `ef_search`, QPS, and latency percentiles.

Related pages: [HGraph](../indexes/hgraph.md), [Automated Tuning and Evaluation](../tuning/autotune_and_eval.md#evaluation-tool).

## Why is `sq8_uniform` usually faster than `sq8`? When should I enable `use_reorder`?

Both are 8-bit scalar quantizers with different scaling:

| Quantizer | Scaling | Effect |
| --- | --- | --- |
| `sq8` | One `min` / `max` / `scale` per dimension | Fits uneven per-dimension ranges, but distance kernels must apply a scale per dimension. |
| `sq8_uniform` | One `min` / `max` / `scale` for all dimensions | Distances run in the integer domain with SIMD (AVX-512, AMX, NEON), so kernels are faster. |

`sq8_uniform` works best on normalized vectors (especially `cosine`) whose dimensions share a similar range. Prefer `sq8` when dimensions have very different ranges, heavy tails, or concatenated heterogeneous feature blocks.

`use_reorder` ranks candidates with the compressed base codes, then recomputes distances for the top candidates with `precise_quantization_type`. A typical HGraph build configuration:

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "sq8_uniform",
        "use_reorder": true,
        "precise_quantization_type": "fp32"
    }
}
```

- Enable it with lossy quantizers (`sq4_uniform`, `pq`, `pqfs`, `rabitq`), when `sq8` or `sq8_uniform` recall is unstable, or when a small `topk` needs exact final ordering.
- Skip it when `fp32`, `fp16`, or `sq8_uniform` alone meets the recall target, or when memory cannot hold a second, higher-precision copy.

Related pages: [Scalar Uniform Quantization](../quantization/sq_uniform.md), [Scalar Quantization](../quantization/sq.md).

## What are the distance semantics of `l2`, `ip`, and `cosine`?

VSAG always returns distances, and smaller values rank first:

| `metric_type` | Returned distance | `RangeSearch` radius example |
| --- | --- | --- |
| `l2` | Squared L2 distance (`L2Sqr`) | For L2 distance below `2.0`, pass radius `4.0`. |
| `ip` | `1 - inner_product` | For inner product at least `0.8`, pass radius `0.2`. |
| `cosine` | `1 - cosine_similarity` | For cosine similarity at least `0.8`, pass radius `0.2`. |
| `hamming` | Number of differing bits between [binary vectors](../scenarios/binary_vector_search.md) | For vectors that differ in at most 3 bits, pass radius `3`. |

`L2Sqr` keeps the same ordering as L2 and skips the square root. Confirm the scoring semantics before you compare results with another library or ground truth. `metric_type` is fixed when the index is created.

Related pages: [Metric Semantics](../guide/core_concepts.md#metric-semantics), [Range Search](../scenarios/query_modes.md#range-search).

## What is the difference between `base_quantization_type` and `precise_quantization_type`?

`base_quantization_type` sets the main storage format. The index uses it for every distance during graph traversal or bucket scanning, so it drives memory use, speed, and first-pass recall. `precise_quantization_type` sets a second, higher-precision copy that takes effect only with `use_reorder: true` and recomputes distances for the top candidates.

| Goal | `base_quantization_type` | `use_reorder` | `precise_quantization_type` |
| --- | --- | --- | --- |
| Highest recall, enough memory | `fp32` | `false` | — |
| General production default | `sq8_uniform` (or `sq8` for uneven ranges) | `true` | `fp32` |
| Lower memory | `sq4_uniform` or `rabitq` | `true` | `fp32` |
| Strongest compression | `pq` | `true` | `fp32` |

Start with `precise_quantization_type: "fp32"`; switch to `fp16`, `bf16`, or `sq8` when memory is tight. `dtype` is the input type and is independent of the storage format: a `dtype: "float32"` index can store `sq8_uniform` codes.

Related pages: [Quantization Overview](../quantization/), [HGraph](../indexes/hgraph.md), [IVF](../indexes/ivf.md).

## Should I use Bitset, lambda, `Filter`, attribute filtering, or `extra_info`?

Pick the narrowest mechanism that matches how your metadata is stored:

| Approach | Return value meaning | Best when |
| --- | --- | --- |
| `Bitset` | `Test(id) == true` removes the id | You exclude a known id set, such as tombstones or blocklists. |
| Lambda `std::function<bool(int64_t)>` | `true` removes the id | You need short inline exclusion logic. |
| `vsag::Filter` subclass | `CheckValid(id) == true` keeps the id | Logic is complex, or you can report a pass ratio through `ValidRatio()`. |
| Attribute filter (`SearchRequest`) | Expression match keeps the vector | You filter on named, typed fields, such as `category = "book" AND price <= 100`. |
| [`extra_info`](../advanced/extra_info.md) filter | `CheckValid(const char*) == true` keeps the vector | Metadata is a fixed-size byte payload stored with each vector. |

`Bitset` and lambdas use removal polarity; `Filter` uses keep polarity. Keep bitset ids in `[0, 2^32)` to avoid low-32-bit collisions. A very selective filter forces graph search to expand more candidates; on HGraph, set `brute_force_threshold` so such filters fall back to a brute-force scan.

Related pages: [Filtering and Hybrid Search](../advanced/filtered_search.md), [Extra Info](../advanced/extra_info.md).

## Why do C ABI structs use `lower_case` while internal C++ and test structs use `CamelCase`?

VSAG applies one naming rule per layer, so the public C interface stays idiomatic for C and FFI callers while the rest of the repository follows one lintable style:

| Layer | Naming | Reason |
| --- | --- | --- |
| Public C ABI handles in `include/vsag/vsag_c_api.h` | `lower_case` with a library prefix: `struct vsag_index` (`vsag_index_t`), `vsag_dataset_t`, `vsag_error_t` | C hosts and FFI bindings expect the `<lib>_<type>_t` convention used by RocksDB, DuckDB, SQLite, libuv, and libgit2. Renaming would break ABI and source expectations. |
| Internal C++ structs, including helpers in the C ABI implementation | `CamelCase`, for example `DatasetView`, `EngineState`, `LogSink` | VSAG follows Google C++ naming: types use `CamelCase`, variables and free functions use `lower_case`. |
| Structs in `.c` test and client files such as `tests/c_client/vsag_c_client.c` | `CamelCase`, for example `struct MemoryStorage` | The repository has few `.c` files, so one repository-wide rule with a small allowlist keeps linting simple and remains valid C11. |

Only the declared public handles are allowlisted, in `.clang-tidy` (`StructIgnoredRegexp`) and `scripts/linters/check-struct-names.py`. This keeps C-style structs out of the C++ implementation. If VSAG later ships a large standalone C SDK, a separate rule for `.c` files would be reasonable.

Rules for contributors:

- For a new public C ABI opaque handle in `include/vsag/vsag_c_api.h`, use `vsag_<name>` / `vsag_<name>_t`. Then update `C_ABI_TAGS` in `scripts/linters/check-struct-names.py` and `StructIgnoredRegexp` in `.clang-tidy`; `tests/scripts/check_struct_names_test.py` checks that both lists match.
- For any other named `struct`, in C++ code, C ABI helpers, or C client tests, use `CamelCase`.

Related pages: [C++ Coding Guide](../development/coding_style.md), [C API](../guide/c_api.md).
