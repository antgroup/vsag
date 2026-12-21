<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# RaBitQ x+y Split

RaBitQ `x+y` split partitions each low-bit vector code into two records: an `x`-bit **filter record** scanned during graph traversal or IVF bucket evaluation, and a `y`-bit **supplement record** fetched only for candidates that reach reranking (`1 <= x, y <= 8`, `x + y <= 8`). It achieves `x+y`-bit RaBitQ ranking accuracy while restricting hot traversal bandwidth to `x` bits per dimension and allowing the colder `y`-bit supplement to reside on SSD.

| Capability | Value |
| --- | --- |
| `base_quantization_type` | `"rabitq"` paired with `precise_quantization_type: "rabitq"` and `rabitq_bits_per_dim_precise` |
| Tier / Status | Tier 1 — Recommended default (Tier 3 `[Experimental]` for `rabitq_fused_*` layouts) |
| Bits per dim | `x` filter bits + `y` supplement bits (`1 <= x, y <= 8`, `x + y <= 8`; `~(x + y) * dim / 8` code bytes) |
| Needs training | Yes (`NEED_TRAIN` is `true`) |
| Supported metrics | `l2`, `ip`, `cosine` (Tier 3 `rabitq_fused_datacell` supports `l2` and `ip` only) |
| Supported indexes | `hgraph`, `ivf`, `lazy_hgraph` (graph phase), `pyramid` (plus `simq` via `rerank_quantization_type: "rabitq_split"`) |
| Recommended reorder pairing | Built-in (`use_reorder: true` combines `x` filter bits and `y` supplement bits for final `x+y`-bit ranking) |

## When to choose

- **Choose `3+5` or `2+6` split in memory** when you want ~1 byte per dimension total storage with high multi-bit recall and no separate `fp16` or `fp32` precise store.
- **Choose hybrid RAM filter + disk supplement** (`base_io_type: "block_memory_io"`, `base_supplement_io_type: "async_io"`) for large corpora where `x`-bit traversal stays hot in RAM and `y`-bit supplements page in from SSD during reranking ([Disk-Backed and Low-Memory Search](../scenarios/disk_search.md#rabitq-xy-split-ram-filter--disk-supplement)).
- **Choose `1+7` split on [IVF](../indexes/ivf.md)** when maximizing coarse bucket-scan throughput via 32-vector SIMD FastScan blocks outweighs a small recall tradeoff relative to `2+6` or `3+5`.
- **Choose standard 1-bit [RaBitQ](rabitq.md) + `fp16` / `fp32` reorder** when exact floating-point reranking is required.

## Canonical JSON example

Enable `x+y` split on [HGraph](../indexes/hgraph.md), [IVF](../indexes/ivf.md), or [Pyramid](../indexes/pyramid.md) by setting both quantization types to `"rabitq"`, enabling `use_reorder: true`, and specifying `rabitq_bits_per_dim_base` (`x`) plus `rabitq_bits_per_dim_precise` (`y`):

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 960,
    "index_param": {
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "use_reorder": true,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_error_rate": 1.9,
        "rabitq_use_fht": true,
        "max_degree": 64,
        "ef_construction": 400
    }
}
```

At query time, enable the `x`-bit filter and lower-bound search path on HGraph or Pyramid (IVF scans `x` filter bits automatically and forwards `ivf.factor * topk` candidates to `y`-bit reranking):

```json
{
    "hgraph": {
        "ef_search": 200,
        "rabitq_one_bit_search": true,
        "rabitq_error_rate": 1.9
    }
}
```

```json
{
    "ivf": {
        "scan_buckets_count": 32,
        "factor": 10.0
    }
}
```

### C++17 snippet

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 512;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i * 11 + d) % 43) * 0.02F;
        }
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "use_reorder": true,
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 3,
            "rabitq_bits_per_dim_precise": 5,
            "rabitq_use_fht": true,
            "max_degree": 32,
            "ef_construction": 200
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    const std::string search_params = R"({
        "hgraph": {
            "ef_search": 100,
            "rabitq_one_bit_search": true,
            "rabitq_error_rate": 1.9
        }
    })";
    auto res = index->KnnSearch(query, 5, search_params).value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

See `examples/cpp/323_index_hgraph_rabitq_split.cpp` for a complete runnable demo loading one snapshot across pure in-memory, pure on-disk, and hybrid IO modes.

## Parameters

### Build parameters (`index_param`)

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | Set to `"rabitq"` to select RaBitQ base encoding. |
| `precise_quantization_type` | string | `"fp32"` | Set to `"rabitq"` alongside `rabitq_bits_per_dim_precise` to activate `x+y` split storage. |
| `use_reorder` | bool | `false` | Enable (`true`) so final candidate ranking evaluates all `x + y` bits. |
| `rabitq_bits_per_dim_base` | int | `1` | Filter bit width `x` (`1 <= x <= 8`) read during graph hops or bucket scans. |
| `rabitq_bits_per_dim_precise` | int | unset | Supplement bit width `y` (`1 <= y <= 8`, `x + y <= 8`) fetched during reranking. |
| `rabitq_bits_per_dim_query` | int | `32` | Query quantization width; split storage requires `32`. |
| `rabitq_error_rate` | float | `1.9` | Positive default multiplier on the `x`-bit lower-bound error term. |
| `rabitq_use_fht` | bool | `false` | Use Fast Hadamard rotation (`O(dim log dim)`) instead of a dense orthogonal matrix. |
| `rabitq_pca_dim` | int | `0` | PCA dimension for RaBitQ encoding. Keep this at `0` for fused layouts, including those with PCA navigation. |
| `fast_encode_rabitq` | bool | `true` | Accelerate multi-bit build encoding via CAQ rounds and scalar SIMD graph construction. |
| `fast_encode_rabitq_rounds` | int | `6` | CAQ coordinate-adjustment rounds in `[1, 32]` when `fast_encode_rabitq` is `true`. |
| `base_io_type` | string | `"block_memory_io"` | IO backend for the `x`-bit filter store (and `y`-bit supplement when `base_supplement_io_type` is unset). |
| `base_supplement_io_type` | string | unset | Optional separate IO backend (such as `"async_io"` or `"buffer_io"`) for the `y`-bit supplement store. |
| `base_file_path` | string | `""` | Base file prefix for disk-backed filter and derived supplement files. |
| `base_supplement_file_path` | string | `""` | Optional explicit file path for disk-backed `y`-bit supplement records. |

### Search parameters

| Parameter | Host object | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `rabitq_one_bit_search` | `hgraph`, `pyramid` | bool | `false` (`hgraph`), `true` (`pyramid` split) | Activate `x`-bit filter traversal and lower-bound candidate pruning (uses all `x` filter bits). |
| `rabitq_error_rate` | `hgraph`, `pyramid` | float | build `rabitq_error_rate` | Per-query positive lower-bound error multiplier override; requires no index rebuild. |
| `factor` | `ivf` | float | `2.0` | Retains `factor * topk` filter-stage candidates from scanned IVF buckets for `y`-bit supplement reranking. |

On [SIMQ](../indexes/simq.md), static multi-vector split reranking is configured via `"rerank_quantization_type": "rabitq_split"` with `rabitq_bits_per_dim_base` (`x` in `[1, 7]`), `rabitq_bits_per_dim_precise` (`y` in `[1, 7]`, `x + y <= 8`), and runtime `"rabitq_pruning": true`.

## Memory, disk, and hybrid IO modes

Both split records share `base_io_type` unless `base_supplement_io_type` overrides the `y`-bit supplement backend:

1. **Pure in-memory** (lowest latency):
   ```json
   {
       "base_io_type": "block_memory_io"
   }
   ```
2. **Pure on-disk** (ordinary split; VSAG creates separate backing files for filter and supplement records, falling back from `async_io` to buffered file IO when `libaio` is unavailable):
   ```json
   {
       "base_io_type": "async_io",
       "base_file_path": "/data/hgraph_rabitq_split"
   }
   ```
3. **Hybrid RAM filter + disk supplement** (recommended low-RAM setup — `x`-bit graph hops or IVF FastScan blocks stay in memory while batched reads fetch only `y`-bit supplements during reranking):
   ```json
   {
       "base_io_type": "block_memory_io",
       "base_supplement_io_type": "async_io",
       "base_file_path": "/data/hgraph_rabitq_split",
       "base_supplement_file_path": "/data/hgraph_rabitq_split.supplement"
   }
   ```

Use standard index persistence (`SerializeStreaming` / `Index::Load` or `Serialize` / `Deserialize`; see [Persistence and Serialization](../scenarios/persistence.md)) to save and reload split indexes as a single snapshot. When calling `Deserialize` into a pre-created index, match `dim`, `metric_type`, `x`, `y`, and `rabitq_bits_per_dim_query: 32` while choosing your target IO mode.

## How it works

![RaBitQ: encode each coordinate by its sign relative to a random hyperplane](../figures/quantization/rabitq-hyperplane.svg)

Each `B = x + y` unsigned code `u_i = 2^y * f_i + s_i` is split into its top `x` most-significant bit planes (`x * ceil(d / 8)` payload bytes plus norm and error scalars in the filter record) and its bottom `y` bit planes (`y * ceil(d / 8)` payload bytes plus full-code metadata in the supplement record). On HGraph and Pyramid (`rabitq_one_bit_search: true`), byte lookup-table or popcount SIMD kernels score `x`-bit filter estimates and retain candidates whose geometric lower bound (`rabitq_error_rate`) can improve the top-`k` heap. On IVF with `x` in `1..3`, each bucket transposes 32 candidates into SIMD FastScan blocks (require `buckets_per_data: 1` and `graph_build_threshold: 0`) and forwards the best `factor * topk` candidates. During reranking, `x >= 2` paths reuse the saved `x`-bit filter inner product so reranking reads and evaluates only the `y` supplement bit planes to recover the full `x+y`-bit distance.

## Constraints and pitfalls

- **Bit-width bounds:** `1 <= x <= 8`, `1 <= y <= 8`, `x + y <= 8`, and `rabitq_bits_per_dim_query: 32` are mandatory. Omitting `rabitq_bits_per_dim_precise` selects single-record [RaBitQ](rabitq.md) instead of split storage.
- **Keep `use_reorder: true`:** disabling reorder discards the `y`-bit supplement during ranking and scores queries solely on the `x`-bit filter approximation.
- **Rebuild vs. runtime tuning:** changing `x`, `y`, `metric_type`, `rabitq_use_fht`, or `rabitq_pca_dim` requires rebuilding the index; adjusting `hgraph.rabitq_error_rate`, `pyramid.rabitq_error_rate`, or `ivf.factor` takes effect per query.

## Experimental and legacy variants (Tier 3)

### Fused graph and split-code layouts (`rabitq_fused_*`) `[Experimental]`

On [HGraph](../indexes/hgraph.md) and [Pyramid](../indexes/pyramid.md), opt-in fused layouts co-locate bottom-layer or root-layer graph neighbor lists with split RaBitQ codes inside 64-byte-aligned records so a single cache-line prefetch brings in adjacency links and filter bits together:

| Parameter | Location | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `rabitq_fused_datacell` | `index_param` | bool | `false` | `[Experimental]` Enable fused graph + split RaBitQ storage on `hgraph` or `pyramid`. |
| `rabitq_fused_layout` | `index_param` | string | `"inline"` (`hgraph`), `"external_supplement"` (`pyramid`) | `[Experimental]` `"inline"` co-locates neighbors, `x` bits, and `y` bits in RAM (`hgraph` only); `"external_supplement"` stores `y` bits separately in RAM or on disk. |
| `rabitq_fused_train_type` | `index_param` | string | `"kmeans"` | `[Experimental]` Residual 16-cluster training algorithm (`"kmeans"` or `"e_means"`). |
| `rabitq_fused_pca_dim` | `index_param` | int | `0` | `[Experimental]` PCA dimension for bottom-layer navigation on HGraph with PiPNN Alpha-CNG and `"external_supplement"`. Zero disables it. |
| `rabitq_rerank_candidates` | `hgraph` search | int | unset | `[Experimental]` Hard cap (`>= topk`) on full `x+y` evaluations per query for `external_supplement`. |

Fused layout constraints:

- **Bit widths and metrics:** requires `1 <= x <= 4`, `y >= 1`, `x + y <= 8`, `metric_type` in `{"l2", "ip"}` (`cosine` and `rabitq_pca_dim > 0` are unsupported), and in-memory flat graph storage.
- **HGraph `"inline"` lifecycle:** keeps graph, `x`-bit filter, and `y`-bit supplement in RAM; supports post-build `Add`, `MARK_REMOVE`, updates, range/iterator/filtered search, and optional [HGraph MCI Companion](../indexes/hgraph_mci_companion.md) (`use_mci: true`; see [HGraph fused MCI routing](../indexes/hgraph.md#fused-rabitq-with-mci-selectivity-routing)). Call `SetImmutable()` to drop per-node locks for read-only serving. `FORCE_REMOVE`, `deduplicate_storage`, `use_reverse_edges`, `Merge`, `Tune`, and `Clone` are unsupported.
- **`"external_supplement"` lifecycle:** keeps fused neighbors and `x`-bit filter codes in RAM while placing `y`-bit supplements in memory or on disk (`base_supplement_io_type: "async_io"`). On HGraph, `external_supplement` requires `use_reorder: true`, runs single-thread graph expansion per query, does not support range or iterator search, and requires `SetImmutable()` plus `parallelism: 1` before setting `search_no_lock: true` (set `use_conjugate_graph_search: false` if a conjugate graph is present). For Pyramid's fused root configuration and `examples/cpp/115_index_pyramid_fused_split.cpp`, see [Pyramid fused split](../indexes/pyramid.md#pyramid-fused-split).

<a id="pca-navigation"></a>

### PCA navigation on HGraph `[Experimental]`

For `float32` vectors and `l2`, enable `rabitq_fused_datacell: true` with `rabitq_fused_layout: "external_supplement"`, `graph_type: "pipnn"` and `pipnn_cng_reverse: true`. Use `pipnn_build_quantization_type: "sq8_local"` or the default `"fp32"`. PCA navigation does not support `pipnn_build_quantization_type: "rabitq"`. Keep `use_reorder: true`, `reorder_source: "base"` and `rabitq_pca_dim: 0`.

Set `index_param.rabitq_fused_pca_dim` between `1` and `dim - 1`. For example, use `240` with 960-dimensional input. PCA needs at least two training vectors. The index stores the projection and mean. Changing the dimension or toggling PCA requires a rebuild.

Each query uses a single projection to search the bottom graph against an extra SQ8 Local code per node. With 240 components, each node uses 256 extra bytes including metadata and alignment. Graph construction, upper-layer routing and RaBitQ reranking retain the original dimension. The reranker recomputes filter distances and bounds for the final candidates before reading supplements. Tune `hgraph.ef_search` for recall and use `hgraph.rabitq_rerank_candidates` to cap full-code evaluations.

## Related pages

- [Quantization overview](./)
- [RaBitQ](rabitq.md)
- [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md)
- [HGraph](../indexes/hgraph.md) · [IVF](../indexes/ivf.md) · [Pyramid](../indexes/pyramid.md)
