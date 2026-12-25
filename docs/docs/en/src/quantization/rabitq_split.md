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

On [HGraph](../indexes/hgraph.md) and [Pyramid](../indexes/pyramid.md), fused layouts store split RaBitQ codes in 64-byte-aligned records. By default, each record also holds a neighbor list from the bottom graph on HGraph or the root graph on Pyramid. HGraph can store those lists separately.

| Parameter | Location | Type | Default | Description |
| --- | --- | --- | --- | --- |
| `rabitq_fused_datacell` | `index_param` | bool | `false` | `[Experimental]` Enable fused graph + split RaBitQ storage on `hgraph` or `pyramid`. |
| `rabitq_fused_layout` | `index_param` | string | `"inline"` (`hgraph`), `"external_supplement"` (`pyramid`) | `[Experimental]` Store `y` bits with the `x` bits in RAM (`"inline"`, HGraph only) or separately in RAM or on disk (`"external_supplement"`). |
| `rabitq_fused_graph_storage` | `index_param` | string | `"inline"` | `[Experimental]` Fused HGraph only. Select inline neighbors or a separate compressed graph (`"ginger_csr"`). |
| `rabitq_fused_graph_reorder` | `index_param` | bool | `false` | Reorder physical rows by graph partition at build or first load. Requires Ginger CSR, Ginger PCA and an in-memory external supplement. |
| `rabitq_fused_csr_buffer_size` | `index_param` | uint64 | `4096` | `[Experimental]` Positive merge threshold in distinct pending adjacency rows. Requires `rabitq_fused_graph_storage: "ginger_csr"`. |
| `rabitq_fused_train_type` | `index_param` | string | `"kmeans"` | `[Experimental]` Residual 16-cluster training algorithm (`"kmeans"` or `"e_means"`). |
| `rabitq_fused_pca_type` | `index_param` | string | `"sq8_local"` | `[Experimental]` Choose `"sq8_local"` or `"ginger"` for [HGraph PCA navigation](#pca-navigation). |
| `rabitq_fused_pca_dim` | `index_param` | int | `0` | `[Experimental]` Fix the navigation dimension between `1` and `dim - 1`. Zero disables PCA for `"sq8_local"` and selects the dimension automatically for `"ginger"`. |
| `rabitq_rerank_candidates` | `hgraph` search | int | unset | `[Experimental]` Hard cap (`>= topk`) on full `x+y` evaluations per query for `external_supplement`. |

Fused layout constraints:

- **Bit widths and metrics:** requires `1 <= x <= 4`, `y >= 1`, `x + y <= 8`, `metric_type` in `{"l2", "ip"}` (`cosine` and `rabitq_pca_dim > 0` are unsupported), and in-memory flat graph storage.
- **HGraph `"inline"` lifecycle:** keeps graph, `x`-bit filter, and `y`-bit supplement in RAM; supports post-build `Add`, `MARK_REMOVE`, updates, range/iterator/filtered search, and optional [HGraph MCI Companion](../indexes/hgraph_mci_companion.md) (`use_mci: true`; see [HGraph fused MCI routing](../indexes/hgraph.md#fused-rabitq-with-mci-selectivity-routing)). Call `SetImmutable()` to drop per-node locks for read-only serving. `FORCE_REMOVE`, `deduplicate_storage`, `use_reverse_edges`, `Merge`, `Tune`, and `Clone` are unsupported.
- **`"external_supplement"` lifecycle:** keeps fused neighbors and `x`-bit filter codes in RAM while placing `y`-bit supplements in memory or on disk (`base_supplement_io_type: "async_io"`). On HGraph, `external_supplement` requires `use_reorder: true`, runs single-thread graph expansion per query, does not support range or iterator search, and requires `SetImmutable()` plus `parallelism: 1` before setting `search_no_lock: true` (set `use_conjugate_graph_search: false` if a conjugate graph is present). For Pyramid's fused root configuration and `examples/cpp/115_index_pyramid_fused_split.cpp`, see [Pyramid fused split](../indexes/pyramid.md#pyramid-fused-split).

<a id="ginger-csr"></a>

### Compressed adjacency on HGraph `[Experimental]`

Set `rabitq_fused_datacell: true` and `rabitq_fused_graph_storage: "ginger_csr"` in `index_param`. Keep `graph_storage_type: "flat"`. Either supplement layout works, and PCA is optional. Changing the graph layout requires a rebuild.

HGraph sorts each bottom-layer neighbor list by internal ID, computes gaps between IDs and compresses the gaps adaptively using Ginger’s default compressed sparse row (CSR) encoding. This saves space for unused neighbor slots and adds decoding work when expanding a node. Sorting can change traversal order, so check recall and latency on your data.

HGraph writes the initial CSR graph after the first build. Each update replaces a whole adjacency row in a buffer that queries can read immediately. Repeated changes to one row count once. After each `Add` batch, HGraph checks whether the number of distinct pending rows has reached `rabitq_fused_csr_buffer_size` (default `4096`). Set the threshold to `1` to merge after every batch with pending rows.

Each merge rewrites the entire CSR graph, blocks adjacency reads and needs temporary memory for the replacement graph. Raising the threshold can reduce merge frequency at the cost of more buffer memory. If an automatic merge cannot allocate memory, pending changes remain readable and HGraph can retry after the next batch.

Snapshots include pending updates and preserve `RemoveMode::MARK_REMOVE` even when MCI is disabled. A marked node remains available for graph traversal but cannot appear in results. After loading a mutable snapshot, you can reuse its external ID by calling `Add` with a new vector. The old node stays marked. You can also load a CSR snapshot with a different merge threshold. Calling `SetImmutable()` merges remaining rows before the index becomes read-only.

#### Read-only loading and node reordering

When restoring a fused CSR snapshot, HGraph allocates point locks on first use in blocks of 1,024 nodes. For read-only serving, call `SetImmutable()` after loading. Ordinary builds still allocate write locks. An identity mapping of labels 0 through N−1 needs no reverse array. Permuted labels in that range use a 32-bit reverse table. Other labels use the configured hash table.

Set `rabitq_fused_graph_reorder: true` to group connected nodes at build time or on first loading an existing snapshot. Use `ginger_csr`, `rabitq_fused_pca_type: "ginger"`, `rabitq_fused_layout: "external_supplement"` and `base_supplement_io_type: "memory_io"`. Use a standalone fused index without MCI, duplicate labels, attributes, extra information or a separate raw vector store. Run build and load exclusively.

The built-in implementation follows Ginger's recursive partitioning scheme with deterministic region growth and label propagation. Set `VSAG_GINGER_RGP_LIBRARY` at compile time to use upstream Ginger with KaMinPar. See `tools/ginger_reorder/README.md` in the repository for build instructions. Both implementations operate on the current VSAG graph, preserve directed edges and external labels, and keep the fixed-stride PCA codes separate. New internal IDs can change tie breaking and traversal order.

Reordering needs a temporary symmetric graph and a replacement CSR. Budget extra memory and time for the first load. Save the converted snapshot to skip this step on subsequent loads. The snapshot uses the existing CSR encoding. A mutable index continues to buffer and merge updates.

<a id="pca-navigation"></a>

### PCA navigation on HGraph `[Experimental]`

HGraph uses PCA to score neighbors in the bottom graph. Graph construction and RaBitQ reranking use the original dimension. PCA works with inline and [compressed adjacency lists](#ginger-csr).

With Ginger PCA and a 4+4 split, HGraph projects and encodes each query once. Upper-layer routing and bottom-layer traversal share the TQ4 query code. This can change the entry point and recall at a given `ef_search`. Other split widths, SQ8 Local PCA and requests with `hgraph.timeout_ms` keep full-dimensional upper-layer routing.

On AVX-512 VNNI machines with the D²Graph projection kernel enabled, HGraph also uses that kernel for Ginger PCA when the input dimension is a multiple of 64 up to 2,048 and the output has at least 64 dimensions. At training or load time, HGraph expands the TQ4 axes into tiles of 64 axes each. The tiles and scales take 257 KiB per index for a 1,024-to-240 projection and are omitted from snapshots. This optimization works without `use_d2graph` or `d2_rerank`. Other configurations keep the packed TQ4 projection. The two kernels can round the scale multiplications differently. AVX-512 builds also vectorize the int8 query quantization before projection on CPUs with AVX-512F for input dimensions of at least 64 divisible by 16.

This HGraph build configuration enables Ginger's automatic dimension selection with a 4+4 split. PCA requires `float32` vectors, `l2`, PiPNN Alpha-CNG and external supplements. Use `"fp32"` or `"sq8_local"` for `pipnn_build_quantization_type`. Keep `rabitq_pca_dim` at `0` so the split codes retain all input dimensions.

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 960,
    "index_param": {
        "graph_type": "pipnn",
        "pipnn_cng_reverse": true,
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 4,
        "rabitq_bits_per_dim_precise": 4,
        "use_reorder": true,
        "reorder_source": "base",
        "rabitq_fused_datacell": true,
        "rabitq_fused_layout": "external_supplement",
        "rabitq_fused_pca_type": "ginger"
    }
}
```

**Automatic selection.** With `"ginger"`, omit `rabitq_fused_pca_dim` or set it to `0`. For inputs with at least 512 dimensions, HGraph finds the smallest number of principal components that explain at least 90% of the training variance. It rounds that count up to the next value of the form `128 × k − 16` (112, 240, 368, 496, …). HGraph uses PCA only if the result is strictly below half the input dimension. Otherwise, or for inputs below 512 dimensions, traversal uses the original RaBitQ filter codes. For 960-dimensional input, a count of 200 becomes 240. A count of 370 becomes 496, so HGraph skips PCA.

**Fixed dimension.** Set `index_param.rabitq_fused_pca_dim` to an integer from `1` through `dim - 1` to bypass the automatic rules. For example, set it to `240` in the configuration above. The default type `"sq8_local"` also accepts a fixed dimension. With this type, omitting the dimension or setting it to `0` disables PCA. A 240-dimensional SQ8 Local code adds 256 bytes per node including metadata and alignment.

**Training and scoring.** Ginger PCA uses every vector in the initial `Build` or first `Add` batch, regardless of `train_sample_count`. Provide at least two training vectors. Later updates reuse the trained projection. HGraph centers the data to estimate covariance and projects raw vectors without subtracting the mean. HGraph quantizes each projection axis to 4 bits per coefficient. Bottom-layer traversal scores an 8-bit projected query against 4-bit projected database vectors (TQ4). These widths are independent of the RaBitQ split. Keep `rabitq_bits_per_dim_query` at `32` for RaBitQ. The reranker recomputes filter distances and bounds for the final candidates before reading supplements. Tune `hgraph.ef_search` for recall and `hgraph.rabitq_rerank_candidates` to cap full-code evaluations.

**Persistence.** In memory, HGraph stores Ginger PCA codes in separate blocks so traversal can read them without loading the full-dimensional filters. Each snapshot keeps the navigation code in its original position in the node record. This memory layout change requires no rebuild. VSAG saves the trained projection and selected dimension in its own snapshot format. Upstream Ginger and VSAG snapshots are binary-incompatible. Rebuild when changing the PCA type, switching between automatic and fixed dimensions or changing the fixed dimension.

## Related pages

- [Quantization overview](./)
- [RaBitQ](rabitq.md)
- [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md)
- [HGraph](../indexes/hgraph.md) · [IVF](../indexes/ivf.md) · [Pyramid](../indexes/pyramid.md)
