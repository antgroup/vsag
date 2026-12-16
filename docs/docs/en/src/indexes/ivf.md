<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# IVF

IVF (Inverted File) is VSAG's centroid-partitioned index for large-scale dense vector search. It groups vectors into inverted-list buckets during training and probes only the `scan_buckets_count` nearest buckets at query time, trading a small recall margin against graph indexes for lower memory overhead and high batch throughput.

| Capability | Value |
| --- | --- |
| Factory name | `"ivf"` |
| Tier / Status | Tier 1 — Recommended default (partitioned dense search) |
| Supported `dtype` | `float32`, `float16`, `bfloat16` (`kmedoids` training requires `float32`; `int8` unsupported) |
| Supported `metric_type` | `l2`, `ip`, `cosine` |
| Base quantizers | `fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `pq`, `pqfs`, `rabitq`, `saq` |
| Operations | `Build`, `Train`, `Add` (except `pqfs`), `UpdateId`, `UpdateAttribute`, `Remove` (`MARK_REMOVE`), `Merge`, `KnnSearch`, `RangeSearch`, `CalcDistanceById`, `Clone`, `ExportModel` |
| Persistence | `SerializeStreaming` / `Index::Load` and `Serialize` / `Deserialize` |

## When to choose

- **Choose IVF** for hundred-million-plus dense collections, tight-RAM deployments that avoid per-node graph edge overhead, shard-aligned layouts, or batch workloads maximizing queries per second.
- **Choose [HGraph](hgraph.md)** when low single-query latency, top recall at small probe budgets, `int8` inputs, or physical vector deletion (`FORCE_REMOVE`) are primary requirements.
- **Choose [Pyramid](pyramid.md)** when queries scope strictly to hierarchical `/` path prefixes (`Dataset::Paths`).
- **Choose [BruteForce](brute_force.md)** for exact `100%` recall ground-truth generation or tiny tables where clustering overhead is unnecessary.

## Quick start

The snippets below train `64` buckets with `sq8` coarse storage and `fp16` precise reranking (`use_reorder: true`), then probe `8` buckets at search time. A common production starting range for `buckets_count` on `N` vectors is `sqrt(N)` to `4 * sqrt(N)`.

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 2000;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.2F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        vectors[i * dim] = static_cast<float>(i % 64) * 0.05F;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "partition_strategy_type": "ivf",
            "ivf_train_type": "kmeans",
            "buckets_count": 64,
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16"
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("ivf", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, /*topk=*/10, R"({"ivf": {"scan_buckets_count": 8, "factor": 2.0}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 2000
rng = np.random.default_rng(42)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {
        "partition_strategy_type": "ivf",
        "ivf_train_type": "kmeans",
        "buckets_count": 64,
        "base_quantization_type": "sq8",
        "use_reorder": True,
        "precise_quantization_type": "fp16",
    },
})

index = pyvsag.Index("ivf", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=vectors[0],
    k=10,
    parameters=json.dumps({"ivf": {"scan_buckets_count": 8, "factor": 2.0}}),
)
print(hit_ids, hit_dists)
```

### Runnable examples

- Single-level IVF build and search: `examples/cpp/106_index_ivf.cpp` and `examples/python/106_index_ivf.py`.
- Two-level GNO-IMI partitioning: `examples/cpp/108_index_gno_imi.cpp`.
- Intra-bucket proximity graphs (`graph_build_threshold > 0`): `examples/cpp/113_index_ivf_graph_bucket.cpp`.
- Bucket-aligned precise codes and disk read cache: `examples/cpp/329_feature_ivf_precise_bucket.cpp` and `examples/cpp/407_feature_ivf_read_cache.cpp`.

## Build parameters

Place IVF build options inside `index_param`. Top-level common fields (`dtype`, `metric_type`, `dim`) are documented in [5-Minute Quickstart](../guide/quickstart.md) and [Index Parameters](../resources/index_parameters.md). In C++, `float16` and `bfloat16` inputs pass packed `uint16_t` buffers via `Dataset::Float16Vectors(...)`.

### Partitioning, training, and GPU build

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `partition_strategy_type` | string | `"ivf"` | Partitioning scheme: `"ivf"` (single-level centroids) or `"gno_imi"` (two-level orthogonal product centroids). |
| `buckets_count` | int | `10` | Inverted-list bucket count when `partition_strategy_type: "ivf"`. |
| `first_order_buckets_count` | int | `10` | First-level centroid count when `partition_strategy_type: "gno_imi"`. |
| `second_order_buckets_count` | int | `10` | Second-level residual centroid count when `partition_strategy_type: "gno_imi"`. |
| `buckets_per_data` | int | `1` | Number of nearest buckets each vector joins (`1` required for `"bucket"` precise layout or RaBitQ split). |
| `ivf_train_type` | string | `"kmeans"` | Centroid trainer: `"kmeans"`, `"e_means"` (`"ivf"` only), `"kmedoids"` (`"ivf"` + `float32` only), `"balanced_kmeans"` (`"ivf"` only; [equal-size buckets](#balanced-k-means-training)), or `"random"`. Other names are rejected. |
| `kmeans_iter_count` | int | `25` (`ivf`), `30` (`gno_imi`) | Positive iteration count for `"kmeans"` and `"balanced_kmeans"` centroid clustering. |
| `e_means_epochs` | int | `3` | Positive passes over the training sample when `ivf_train_type: "e_means"`. |
| `train_sample_count` | int | `max(65536, 64 * buckets_count)` | Vectors sampled for centroid and quantizer training (`>= 512` when set explicitly). |
| `use_route_graph` | bool | `true` | Build an HGraph over `"ivf"` centroids to accelerate large-bucket-count routing; ignored by `"gno_imi"`. |
| `graph_build_threshold` | int | `0` | Build an in-bucket graph (degree `64`) for buckets exceeding this size (`0` disables; unsupported with RaBitQ split). |
| `thread_count` | int | `1` | Worker thread pool size created internally for IVF build operations. |
| `use_residual` | bool | `false` | Encode vectors relative to their assigned centroid (`x - c`); standard RaBitQ residual encoding requires `rabitq_pca_dim: 0`. |
| `use_attribute_filter` | bool | `false` | Build per-bucket attribute inverted lists for filter pushdown; see [Filtering and Hybrid Search](../advanced/filtered_search.md). |
| `enable_gpu_build` | bool | `false` | Offload `"ivf"` centroid clustering and assignment to CUDA when built with `ENABLE_CUDA=ON`. |
| `gpu_device_id` | int | `0` | CUDA device ordinal (`"ivf"` only); falls back silently to CPU if unavailable. |
| `gpu_memory_budget` | uint64 | `0` | Maximum device working-set bytes during GPU build (`0` derives budget from free device memory). |
| `gpu_min_work_threshold` | uint64 | `0` | Minimum `count * buckets_count * dim` required before offloading to GPU (`0` uses calibrated default). |

### Storage, quantization, and IO

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | Coarse bucket quantizer: `fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `pq`, `pqfs`, `rabitq`, `saq`; see [Quantization](../quantization/). |
| `use_reorder` | bool | `false` | Maintain a higher-precision store to rescore top coarse candidates. |
| `precise_quantization_type` | string | `"fp32"` | Quantizer used for reranking when `use_reorder: true` (`pqfs` unsupported). |
| `precise_codes_layout` | string | `"flat"` | Precise store layout: `"flat"` (one record per vector) or `"bucket"` (co-located by bucket and offset; requires `buckets_per_data: 1`). |
| `base_io_type` | string | `"memory_io"` | Coarse bucket IO backend: `memory_io`, `block_memory_io`, `mmap_io`, `buffer_io`, `async_io`, or `uring_io` (`reader_io` unsupported). |
| `base_file_path` | string | `"./default_file_path"` | Backing file path when `base_io_type` uses disk storage; see [Disk-Backed Search](../scenarios/disk_search.md). |
| `base_enable_read_cache` | bool | `false` | Enable the in-memory block read cache on disk-backed `base_io_type`. |
| `base_cache_total_size` | uint64 | `268435456` | Byte budget (default 256 MiB) for the base IO read cache. |
| `precise_io_type` | string | `"block_memory_io"` | Precise store IO backend: `memory_io`, `block_memory_io`, `mmap_io` (`"flat"` only), `buffer_io`, `async_io`, `uring_io`, or `reader_io`. |
| `precise_file_path` | string | `"./default_file_path"` | Backing file path when `precise_io_type` uses disk storage. |
| `precise_enable_read_cache` | bool | `false` | Enable the in-memory block read cache on `precise_io_type`. |
| `precise_cache_total_size` | uint64 | `268435456` | Byte budget (default 256 MiB) for the precise IO read cache. |
| `base_supplement_io_type` | string | unset | IO backend for RaBitQ `x+y` split supplement codes; defaults to `base_io_type`. |
| `base_supplement_file_path` | string | derived | File path for disk-backed RaBitQ split supplement codes; defaults to `<base_file_path>_supplement`. |

### Quantizer tuning

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_pq_dim` | int | `1` | Number of subspaces for `pq` and `pqfs`; set explicitly to an exact divisor of `dim`. |
| `rabitq_bits_per_dim_base` | int | `1` | RaBitQ base bits per dimension (`[1, 8]`), or filter bits `x` in [RaBitQ x+y Split](../quantization/rabitq_split.md). |
| `rabitq_bits_per_dim_precise` | int | unset | Supplement bits `y` (`[1, 8]`, `x + y <= 8`) enabling RaBitQ split storage (`use_reorder: true` and `rabitq` precise required). |
| `rabitq_bits_per_dim_query` | int | `32` | RaBitQ query bits per dimension (`4` or `32`; split storage requires `32`). |
| `rabitq_version` | string | `"standard"` | RaBitQ encoding layout: `"standard"` or `"split"` (`"split_1bit_7bit"` is an alias for `"split"`). |
| `rabitq_pca_dim` | int | `0` | Optional PCA projection dimension before RaBitQ encoding (`0` disables PCA). |
| `rabitq_use_fht` | bool | `false` | Apply Fast Hadamard Transform rotation before RaBitQ quantization. |
| `rabitq_error_rate` | float | `1.9` | Positive error-bound multiplier stored in RaBitQ codes. |
| `fast_encode_rabitq` | bool | `true` | Use fast coordinate-adjustment encoding for multi-bit RaBitQ (`false` uses exact encoding). |
| `fast_encode_rabitq_rounds` | int | `6` | Coordinate-adjustment rounds for `fast_encode_rabitq`, in `[1, 32]`. |
| `saq_avg_bits` | float | `4.0` | Average bits per dimension for `saq`, in `[1.0, 8.0]`. |
| `saq_segment_count` | int | `0` | Segment count for `saq` (`0` selects segment boundaries automatically). |
| `saq_random_rotation` | bool | `true` | Apply an independent orthogonal random rotation per `saq` segment. |

### External `reader_io` placement for precise codes

Build with a writable `precise_io_type`, export via `SerializeStreaming`, and rebind precise codes at load time to an external read-only `vsag::Reader` exposing the `high_precision_codes` (`"flat"`) or `ivf_precise_bucket` (`"bucket"`) block payload:

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <istream>
#include <memory>

vsag::IndexPtr LoadIvfWithExternalPreciseReader(
    std::istream& stream, const std::shared_ptr<vsag::Reader>& precise_codes_reader) {
    vsag::LoadParameters load_parameters;
    load_parameters.Set("precise_io_type", "reader_io")
        .Set("precise_enable_read_cache", true)
        .Set("precise_cache_total_size", uint64_t{256} * 1024 * 1024)
        .SetReader("precise_reader", precise_codes_reader);
    return vsag::Index::Load(stream, load_parameters).value();
}
```

### RaBitQ `x+y` split storage

Setting both `base_quantization_type` and `precise_quantization_type` to `"rabitq"` with `use_reorder: true`, `rabitq_bits_per_dim_query: 32`, `rabitq_bits_per_dim_base` (`x`), and `rabitq_bits_per_dim_precise` (`y`, with `x + y <= 8`) packs `x`-bit filter planes into 32-vector bucket blocks and stores `y`-bit supplements separately. Coarse scanning scores only `x` bits and carries the saved inner product forward so reranking reads only `y`-bit supplements without unpacking `x` bits again. Split storage requires `buckets_per_data: 1` and `graph_build_threshold: 0`, and supports homogeneous `memory_io`, `block_memory_io`, `buffer_io`, `async_io`, `mmap_io`, `reader_io`, or hybrid `block_memory_io` filter + `async_io` supplement; see [RaBitQ x+y Split](../quantization/rabitq_split.md).

### Balanced k-means training

Plain k-means lets the data decide how large each bucket is, so skewed or duplicated data leaves a few oversized buckets that slow down every query routed to them. Set `ivf_train_type: "balanced_kmeans"` to fill the buckets of the first `Build` evenly: each one receives `floor(n / buckets_count)` or `ceil(n / buckets_count)` vectors.

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "partition_strategy_type": "ivf",
        "ivf_train_type": "balanced_kmeans",
        "buckets_count": 4096
    }
}
```

Each training iteration assigns the sample under that size limit and then moves every centroid to the mean of its cluster, as k-means does. The assignment is an auction with one price per cluster: a vector bids for the cluster with the lowest distance plus price, and a full cluster keeps its highest bidders. Within a small tolerance, for the distances as computed in `float32`, the result is optimal for the current centroids and cluster sizes, so the loss does not grow between iterations. Each vector remembers its 16 cheapest clusters and a lower bound for the others, so no `n x buckets_count` distance matrix is needed. If dense data exceeds a fixed work budget, training switches to a two-level split that keeps the exact sizes.

| Per iteration, for `n` vectors and `k` buckets | `"kmeans"` | `"balanced_kmeans"` |
| --- | --- | --- |
| Distance computations | `O(n * k * dim)` | `O(n * k * dim)`, plus `O(r * k * dim)` for `r` re-scored vectors |
| Assignment | Nearest centroid | Auction, `O(16 * b)` for `b` bids |
| Working memory | One `min(n, 65536) x k` distance block (`k` below 10000) | `O(16 * n + k * dim)`, plus one distance tile per thread |
| Cluster sizes | Unconstrained | `floor(n / k)` or `ceil(n / k)` |

Trade-offs against `"kmeans"`, measured with [`cluster_benchmark`](../resources/cluster_benchmark.md#measured-results):

- **Loss:** within 0.3% on uniform and SIFT data and lower on GloVe, but 1.2% to 4.6% higher on overlapping skewed mixtures. It is several times higher when small, far-apart groups have to share clusters.
- **Training cost:** 1.4 to 3.9 times faster with 11 to 17 times less memory at 4096 buckets; on small skewed sets it can take about four times as long.
- **Search:** at the same `scan_buckets_count` a query scans fewer vectors, with about the same recall on SIFT and lower recall on GloVe. At about the same throughput, recall is equal or higher.

Choose it when the largest bucket matters: skewed or duplicated data, buckets kept on disk or moved between shards, or latency that must stay predictable. On evenly spread data it builds about the same index as `"kmeans"`.

What to expect when you enable it:

- Later `Add` calls place vectors in their nearest bucket, so bucket sizes drift as the index grows.
- With `buckets_per_data` above `1`, only the first copy of each vector is balanced.
- A `Build` on a trained or exported model may bring fewer vectors than buckets; each vector then gets a bucket of its own.
- Codes stored relative to a centroid (`use_residual`, RaBitQ split) are trained on residuals from both the balanced and the nearest buckets, so they cover `Build` and later `Add` calls.
- With `dtype` `float16` or `bfloat16`, a `Build` into an empty index decodes all its vectors to `float32` for the assignment, which takes `4 * n * dim` bytes.
- `enable_gpu_build` keeps training and the buckets of the first `Build` on the host; the device only finds nearest buckets, for later `Add` calls and for training residual codes.
- `"gno_imi"` rejects `"balanced_kmeans"`, as it rejects `"e_means"` and `"kmedoids"`.
- An index loads into a reader configured with another trainer, except that `"kmedoids"` indexes and readers only match each other.

### CUDA-accelerated build and `kmedoids` callbacks

- **CUDA build (`enable_gpu_build: true`)**: When compiled with `ENABLE_CUDA=ON` under `partition_strategy_type: "ivf"`, k-means++ seeding, centroid assignment/accumulation, and base-vector bucket assignment stream on the GPU within `gpu_memory_budget` (`ip` bucket routing and reproducible reductions stay on CPU). Missing CUDA support, invalid device ordinals, or insufficient work/memory fall back silently to CPU. Snapshots built on GPU load normally on CPU-only hosts.
- **`kmedoids` with `distance_batch_func_`**: Training with `ivf_train_type: "kmedoids"` (`"ivf"` + `float32` only) selects real document vectors as bucket medoids. Single-query KNN requests supplying `SearchRequest::distance_batch_func_` score medoid document IDs first (unless `SearchRequest::bucket_ids_` is set explicitly) to pick `scan_buckets_count` buckets, then score candidates inside those buckets with the same callback. Keep all medoid IDs scoreable; removing or renaming a medoid ID is rejected.

## Search parameters

Pass search options under `"ivf"`. An optional root-level `"threshold"` float (sibling of `"ivf"`) discards `KnnSearch` hits whose final distance exceeds that value.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `scan_buckets_count` | int64 | required | Number of nearest buckets probed per query (clamped to total buckets unless `disable_bucket_scan: true`). |
| `disable_bucket_scan` | bool | `false` | Return the `scan_buckets_count` routed bucket IDs and centroid distances directly without scanning vectors. |
| `first_order_scan_ratio` | float | `1.0` | `"gno_imi"` only: fraction of first-order centroids inspected (`max(1, floor(first_order_buckets_count * ratio))`). |
| `ef_search` | int64 | `100` | Beam width (`> 0`) for centroid route-graph and intra-bucket graph (`graph_build_threshold > 0`) traversal. |
| `enable_reorder` | bool | `true` | Rescore coarse candidates with precise codes when built with `use_reorder: true` (`false` skips reranking). |
| `factor` | float | `2.0` | Coarse candidate multiplier (`> 0` for limited `RangeSearch`); retains `factor * topk` candidates before reranking. |
| `parallelism` | int64 | `1` | Worker threads scanning probed buckets within one query (requires a thread-pool `Resource` or `thread_count > 1`). |
| `timeout_ms` | int64 | unlimited | Soft per-query bucket-scan budget in milliseconds; omit to disable (`0` expires immediately). |

### Worker diagnostics (`SearchProfile`, C++)

For single-query KNN requests using `SearchRequest::distance_batch_func_`, attach a dedicated `vsag::SearchProfile` per in-flight request to inspect parallel worker utilization (unsupported on built-in metrics, `RangeSearch`, batch queries, iterators, or `disable_bucket_scan`):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <memory>

void RunProfiledIvfSearch(const vsag::IndexPtr& index, vsag::SearchRequest& request, uint64_t qid) {
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    auto result = index->SearchWithRequest(request);
    if (result.has_value()) {
        std::cout << request.profile_->ToString(qid);
    }
    request.profile_ = nullptr;  // Reset to disable collection on subsequent requests.
}
```

When custom-distance KNN combines `use_attribute_filter: true` and an external `Filter` without `timeout_ms`, IVF scores attribute-matching entries first, merges them in global score order, and evaluates the external `Filter` in a bounded parallel rank window (`RankedStages` metrics in `[IVF_PROFILE]`):

| Profile fields | Meaning |
| --- | --- |
| `total_wall_ms`, `scan_wall_ms` | Total IVF call wall time and parallel bucket-scan wall time (including task dispatch and drain). |
| `worker_cpu_ms`, `scan_avg_cores` | Summed worker-thread CPU time and `worker_cpu_ms / scan_wall_ms` (`NA` when OS thread CPU clocks are unavailable). |
| `score_wall_ms`, `merge_wall_ms`, `sort_wall_ms`, `filter_wall_ms` | Score-ordered filter path only: non-overlapping scoring, heap-head merge init, selection/dedup, and parallel filter stages (`dedup_wall_ms` is `0`; `sort_candidates` counts pre-dedup entries). |
| `start_ms`, `end_ms`, `wall_ms`, `cpu_ms` | Per-worker `[IVF_WORKER]` execution window relative to scan start and worker thread CPU consumed. |
| `buckets`, `candidates`, `batches`, `attr_ms`, `dist_ms` | Per-worker buckets scanned, callback candidate/batch counts, attribute executor time, and distance callback time. |

## How it works

![IVF overview](../figures/indexes/ivf-overview.svg)

At build time, IVF clusters a training sample into `buckets_count` Voronoi centroids (or `first_order_buckets_count` x `second_order_buckets_count` product centroids under `"gno_imi"`) and appends each vector to its nearest `buckets_per_data` inverted lists using `base_quantization_type` (optionally residual-encoded as `x - c`). Under `"ivf"`, an optional HGraph over centroids (`use_route_graph: true`) accelerates bucket selection when `buckets_count` is large. At query time, IVF identifies the `scan_buckets_count` closest centroids and scans only those inverted lists, lowering work from `O(N)` to roughly `O(N * scan_buckets_count / buckets_count)`. When `use_reorder: true` is enabled, the coarse scan keeps `factor * topk` candidates and rescores them against `precise_quantization_type` before returning `topk`. With [`"balanced_kmeans"`](#balanced-k-means-training), the first `Build` fills all inverted lists evenly instead.

## Constraints and pitfalls

- **`scan_buckets_count` is mandatory**: omitting `scan_buckets_count` under `"ivf"` fails parameter parsing. Sweep `1%`–`5%` of total buckets to balance recall and throughput.
- **Training sample floor**: explicit `train_sample_count` values below `512` are rejected. Before streaming `Add` into an empty index with trained quantizers, call `Train(sample)` first.
- **Layout and quantizer exclusions**: `pqfs` disables post-build `Add` and cannot serve as `precise_quantization_type`. Setting `precise_codes_layout: "bucket"` requires `use_reorder: true`, `buckets_per_data: 1`, and non-`mmap_io` precise storage.
- **`RangeSearch` with quantized base codes**: `CheckFeature(SUPPORT_RANGE_SEARCH)` reports `true` only for `fp32`, `fp16`, and `bf16` base quantizers because lossy coarse codes distort absolute radius cutoffs; enable `use_reorder: true` when running range queries over compressed buckets.
- **Unique disk file paths**: both `base_file_path` and `precise_file_path` default to `"./default_file_path"`; assign separate paths whenever disk IO backends are active.
