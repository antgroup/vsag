<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Disk-Backed and Low-Memory Search

When a vector collection outgrows available RAM, VSAG tiers storage per index component so hot traversal structures stay in memory while cold high-precision codes or posting lists live on SSD. Graph hops and coarse routing touch only resident memory, and disk I/O runs in bounded batches at the end of a query for final reranking or targeted term fetches.

![Disk-backed HGraph overview](../figures/resources/disk-index-overview.svg)

| At a glance | Details |
| --- | --- |
| Recommended dense layout | [HGraph](../indexes/hgraph.md) (`"hgraph"`) with `sq8` in RAM and `fp32` or `fp16` precise codes on `async_io` SSD |
| Ultra-low-RAM dense layout | [RaBitQ x+y Split](../quantization/rabitq_split.md) (`1`–`4` filter bits in `block_memory_io`, `y` supplement bits on `async_io`) |
| Sparse & multi-vector disk | [SINDI_V2](../indexes/sindi_v2.md) (`term_io` on disk, `rerank_io` in RAM) and [SIMQ](../indexes/simq.md) (`base_io_type` on disk) |
| Languages | C++17+ (`include/vsag/vsag.h`) and Python 3.10+ (`pyvsag` supports JSON memory/file IO; `reader_io` is C++-only) |
| Related | [Persistence and Loading](persistence.md), [Dense Vector Search](dense_search.md), [Index Lifecycle and Updates](index_lifecycle.md) |

## IO backend comparison

Indexes expose independent storage slots (such as `base_io_type` / `precise_io_type` on [HGraph](../indexes/hgraph.md) and [IVF](../indexes/ivf.md), `term_io` / `rerank_io` on [SINDI_V2](../indexes/sindi_v2.md), and `base_io_type` on [SIMQ](../indexes/simq.md)) that each bind one of the following IO backends:

| IO backend | Resident memory | Page cache vs. direct / async I/O | Platform and binding support |
| --- | --- | --- | --- |
| `memory_io` | Full component size in one contiguous heap allocation. | Pure RAM pointers; no file descriptor, OS page cache, or block read cache. | All platforms; C++ and `pyvsag` JSON. |
| `block_memory_io` | Full component size in fixed heap blocks (default in-memory backend). | Pure RAM block table; grows incrementally without reallocating existing blocks. | All platforms; C++ and `pyvsag` JSON. |
| `mmap_io` | Virtual mapping only; physical RAM tracks active OS page-cache pages. | OS page cache handles paging and eviction; ignores the VSAG block read cache. | POSIX filesystems (`*_file_path` required); C++ and `pyvsag` JSON. |
| `buffer_io` | Minimal descriptor state plus optional 128 KiB LRU read cache. | Synchronous POSIX `pread` through the OS page cache. | All platforms (`*_file_path` required); C++ and `pyvsag` JSON. |
| `async_io` | Pooled 100-slot AIO contexts plus optional 128 KiB LRU read cache. | Batched kernel-async direct I/O (`O_DIRECT`, bypasses OS page cache); buffered fallback without `libaio`. | Linux with `libaio` (`*_file_path` required; portable fallback elsewhere); C++ and `pyvsag` JSON. |
| `uring_io` | Pooled 512-entry rings plus optional 128 KiB LRU read cache. | Batched `io_uring` reads via page cache by default, or `O_DIRECT` with `*_direct_read: true`. | Linux with `-DENABLE_LIBURING=ON` (`*_file_path` required; `buffer_io` fallback otherwise); C++ and `pyvsag` JSON. |
| `reader_io` | Caller `Reader` state plus optional 128 KiB LRU read cache. | Read-only on-demand callbacks to a caller `vsag::Reader` (and optional `ReaderPrefetcher`). | All platforms, C++ only (`ReaderSet` or `LoadParameters::SetReader`; not writable for `Build`). |

- **Linux compile flags and Python wheels**: C++ builds enable `ENABLE_LIBAIO=ON` (`VSAG_ENABLE_LIBAIO=ON` in the `Makefile`) by default on Linux and leave `ENABLE_LIBURING=OFF` opt-in (`cmake -DENABLE_LIBURING=ON`; see `examples/cpp/325_feature_uring_io.cpp`). When `libaio` or `liburing` is absent at compile time or blocked by the host kernel, VSAG logs a one-time warning and falls back to buffered file reads. Prebuilt `pyvsag` wheels ship with `ENABLE_LIBAIO=OFF` for portability; rebuild locally on Linux with `VSAG_ENABLE_LIBAIO=ON pip install python/` to activate native `libaio` batching in Python.
- **Custom callback IO (`user_defined_io`)**: C++ applications can also set `"precise_io_type": "user_defined_io"` with `"precise_user_defined_io"` on HGraph (`sq8` in-memory base + `fp32` precise reorder); see [User-Defined IO](../tuning/runtime_integration.md#user-defined-io).
- **Page-cache prefetch hints**: File-backed IO objects and `reader_io` accept `"enable_prefetch_hint": true` (exposed as `"precise_enable_prefetch_hint": true` in HGraph and IVF `LoadParameters`; see `examples/cpp/408_feature_reader_prefetch.cpp`) to issue best-effort OS readahead advice or `ReaderPrefetcher::Prefetch` callbacks during search. Direct-I/O paths ignore page-cache hints.

## HGraph in-memory graph + on-disk precise reorder

[HGraph](../indexes/hgraph.md) separates storage into four components—`graph`, `base`, `precise`, and `raw_vector`—each configured with `<component>_io_type` (default `"block_memory_io"`), `<component>_file_path`, `<component>_enable_read_cache` (default `false`), and `<component>_cache_total_size` (default `268435456`, 256 MiB), plus `base_direct_read` and `precise_direct_read` for `uring_io`.

Keeping `graph` and `sq8` `base` codes in RAM while placing `fp32` (or `fp16`) `precise` codes on `async_io` (or `buffer_io`) restricts disk traffic to the final candidate reorder batch:

- **`build_by_base` trade-off**: When `use_reorder: true`, HGraph constructs graph edges using `precise` codes by default (`build_by_base: false`). If `precise_io_type` already points to disk during `Build`, every insertion hop triggers random disk reads. Setting `"build_by_base": true` builds the graph from in-memory `base` codes while writing `precise` codes sequentially for query-time reranking—eliminating build-time disk seeks at a minor recall trade-off. If you want `precise`-guided graph construction without build-time disk seeks, build in memory and switch `precise_io_type` on load via `LoadParameters` (see [Persistence and Loading](persistence.md)).
- **128 KiB LRU block read cache**: Setting `"precise_enable_read_cache": true` allocates an in-process LRU cache of 128 KiB (`131072`-byte) pages capped by `"precise_cache_total_size"` (rounded down to whole pages; values below `131072` disable caching). The cache sits in front of `async_io`, `uring_io`, `buffer_io`, and `reader_io` (and is ignored by `memory_io`, `block_memory_io`, and `mmap_io`), shielding `O_DIRECT` backends from repeated SSD reads on skewed query distributions.

### C++17

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    vsag::init();

    constexpr int64_t kNumVectors = 1000;
    constexpr int64_t kDim = 128;
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);

    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
    }
    for (float& v : vectors) {
        v = dist(rng);
    }

    const std::string precise_path = "/tmp/vsag_hgraph_precise.data";
    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "base_io_type": "block_memory_io",
            "max_degree": 32,
            "ef_construction": 200,
            "use_reorder": true,
            "build_by_base": true,
            "precise_quantization_type": "fp32",
            "precise_io_type": "async_io",
            "precise_file_path": ")" + precise_path + R"(",
            "precise_enable_read_cache": true,
            "precise_cache_total_size": 67108864
        }
    })";

    auto index_res = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/10, R"({"hgraph": {"ef_search": 100}})");
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }
    std::cout << "top-1 id=" << res.value()->GetIds()[0]
              << " dist=" << res.value()->GetDistances()[0] << "\n";

    std::error_code ec;
    std::filesystem::remove(precise_path, ec);
    return 0;
}
```

### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 1000
rng = np.random.default_rng(47)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

build_params = json.dumps({
    "dtype": "float32", "metric_type": "l2", "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8", "base_io_type": "block_memory_io",
        "max_degree": 32, "ef_construction": 200,
        "use_reorder": True, "build_by_base": True,
        "precise_quantization_type": "fp32", "precise_io_type": "buffer_io",
        "precise_file_path": "/tmp/pyvsag_hgraph_precise.data",
        "precise_enable_read_cache": True, "precise_cache_total_size": 67108864,
    },
})
index = pyvsag.Index("hgraph", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)
hit_ids, hit_dists = index.knn_search(
    vector=vectors[0], k=10, parameters='{"hgraph": {"ef_search": 100}}'
)
```

See `examples/cpp/406_feature_read_cache.cpp` for a complete build, serialize, restore, and search workflow.

## RaBitQ x+y split (RAM filter + disk supplement)

When even `sq8` (`1 * dim` bytes per vector) exceeds the memory budget, [RaBitQ x+y Split](../quantization/rabitq_split.md) divides each `(x + y)`-bit quantized vector (`x + y <= 8`, `"rabitq_bits_per_dim_query": 32`) into two records: an `x`-bit filter record (`1`–`4` bits, roughly `x * ceil(dim / 8)` plane bytes plus norm and error metadata) kept in RAM for traversal, and a `y`-bit supplement record stored on disk and fetched in batches only for reranked finalists.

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
        "base_io_type": "block_memory_io",
        "base_supplement_io_type": "async_io",
        "base_file_path": "/data/vsag/hgraph_rabitq_split",
        "max_degree": 32,
        "ef_construction": 400
    }
}
```

Enable lower-bound filter screening at query time on HGraph (`"rabitq_one_bit_search": true` evaluates all `x` configured filter bits on a split index; IVF split buckets scan `x` bits automatically):

```json
{"hgraph": {"ef_search": 200, "rabitq_one_bit_search": true}}
```

For ordinary split storage, the supported mixed RAM/disk pair is `"base_io_type": "block_memory_io"` with `"base_supplement_io_type": "async_io"` (falling back to buffered reads when `libaio` is absent). If `"base_supplement_file_path"` is omitted, VSAG derives `<base_file_path>_supplement` automatically. HGraph also supports a cache-line-aligned fused variant (`"rabitq_fused_datacell": true`, `"rabitq_fused_layout": "external_supplement"`) for `l2` and `ip`; see [RaBitQ x+y Split](../quantization/rabitq_split.md) and `examples/cpp/323_index_hgraph_rabitq_split.cpp`.

## On-disk sparse and multi-vector postings

### Sparse term-first postings (`sindi_v2`)

[SINDI_V2](../indexes/sindi_v2.md) organizes sparse inverted lists by term so each query reads only the posting windows for its active query terms. Place `term_io` on disk (`"async_io"`, `"buffer_io"`, or `"mmap_io"` with `"file_path"`, plus optional `"posting_cache_capacity_bytes"` to cache parsed term lists in RAM) and keep `rerank_io` in `"block_memory_io"` (or on a separate disk `file_path`, derived as `<term_io.file_path>.rerank` if omitted):

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 30000,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": true,
        "use_reorder": true,
        "remap_term_ids": true,
        "posting_cache_capacity_bytes": 134217728,
        "term_io": {
            "type": "async_io",
            "file_path": "/data/vsag/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
}
```

See [Sparse Vector Search](sparse_search.md) and [SINDI_V2](../indexes/sindi_v2.md) for pruning and query parameters.

### Multi-vector token storage (`simq`)

[SIMQ](../indexes/simq.md) (C++ only) keeps its quantized representative HGraph in RAM for coarse token-to-cluster routing while storing per-document token codes on `base_io_type` (default `"async_io"`) at `base_file_path`. Enable `base_enable_read_cache` and `base_cache_total_size` (128 KiB pages) to cache hot document token payloads during MaxSim reranking:

```json
{
    "dtype": "float32",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "base_io_type": "async_io",
        "base_file_path": "/data/vsag/simq_tokens.data",
        "base_enable_read_cache": true,
        "base_cache_total_size": 268435456,
        "quantization_type": "fp16",
        "init_cluster_ratio": 0.1,
        "max_cluster_size": 160,
        "split_start_idx": 80,
        "coarse_k": 50,
        "rerank_k": 1000
    }
}
```

See [Multi-Vector Search](multi_vector_search.md) and [SIMQ](../indexes/simq.md) for `Dataset::MultiVectors` construction and `rabitq_split` token reranking.

## Deployment and OS tuning

- **Provision local NVMe SSDs and check kernel queue limits**: Reorder latency scales with 4 KiB–16 KiB random-read latency. Use local NVMe drives rather than network-attached block volumes. On Linux, `async_io` pools 100-request `libaio` contexts (`O_DIRECT`) and `uring_io` pools 512-entry `io_uring` rings: raise `sysctl fs.aio-max-nr` (for example to `1048576`) when serving many `async_io` shards in one host, and verify container seccomp profiles plus `RLIMIT_MEMLOCK` permit `io_uring_setup` when using `uring_io`.
- **Build in RAM, then rebind IO on load (`LoadParameters`)**: Building directly against disk-backed cells slows construction unless `build_by_base: true` is active. In C++, you can build at full speed in `block_memory_io`, write a single stream with `SerializeStreaming`, and pass `vsag::LoadParameters` (`include/vsag/load_parameters.h`) to `Index::Load` to rebind `precise_io_type` / `precise_file_path` (or attach a `precise_reader` for `reader_io`) at startup; see `examples/cpp/325_feature_uring_io.cpp`, `examples/cpp/408_feature_reader_prefetch.cpp`, and [Persistence and Loading](persistence.md).
- **Size RAM vs. SSD and warm the page cache**: Vector payloads occupy roughly `4 * dim` (`fp32`), `2 * dim` (`fp16`), `1 * dim` (`sq8`), or `ceil(dim * b / 8)` (`b`-bit `rabitq`, plus norm/error metadata) bytes per vector, plus `~4 * max_degree` bytes per flat HGraph node. After loading `mmap_io` or `buffer_io` files, read backing files sequentially or run a warm-up query batch before taking production traffic.
- **Common pitfalls**:
  - **Sharing the default `"./default_file_path"`**: Every disk-backed component defaults its path to `"./default_file_path"`. Always assign a distinct `*_file_path` per index and component, and remove stale backing files before rebuilding.
  - **Forgetting `build_by_base: true` when building directly on disk**: Leaving `build_by_base: false` while `precise_io_type` is disk-backed forces random disk reads on every build hop. Set `build_by_base: true` or rebind IO at load time ([Persistence and Loading](persistence.md)).
  - **Sub-page `*_cache_total_size` budgets**: The LRU read cache quantizes budgets into 128 KiB (`131072`-byte) pages; setting `precise_cache_total_size` or `base_cache_total_size` below `131072` disables caching even when `*_enable_read_cache: true`.
  - **Using `reader_io` for `Build` or `Add`**: `reader_io` is a read-only external-reader backend for loaded snapshots (`include/vsag/readerset.h`). Use [Index Lifecycle and Updates](index_lifecycle.md) and `SetImmutable()` for read-only serving workflows.

## Next steps

- [Persistence and Loading](persistence.md) — persist snapshots with `SerializeStreaming` / `Index::Load` and apply `LoadParameters` IO overrides.
- [Index Lifecycle and Updates](index_lifecycle.md) — manage incremental `Add` / `Remove` updates and freeze read-only indexes with `SetImmutable()`.
- [Automated Tuning and Evaluation](../tuning/autotune_and_eval.md#evaluation-tool) and [Online Tuning (`Index::Tune`)](../tuning/diagnostics.md#online-tuning) — benchmark recall vs. disk latency and tune search parameters.

## Async write durability

With `async_io`, a successful write does not mean the data is on stable storage. VSAG defers `fdatasync` until a read reaches the same dirty backend or an explicit flush runs (for example, during serialization or merge). A query that skips that backend is not a durability barrier. Delayed writeback errors such as `ENOSPC` or `EIO` can surface at synchronization. Exiting before synchronization can lose recent writes; do not rely on process exit to flush them.
