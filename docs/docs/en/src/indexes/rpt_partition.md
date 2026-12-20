<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp
-->

# Random Projection Tree Partitioning (Experimental)

`vsag::rpt_partition` is an `[Experimental]` standalone C++ utility (`include/vsag/utils.h`) that splits a dense `float32` vector array into near-uniform, locality-preserving buckets using a Random Projection Tree (RPT). It does not build or retain an `Index`; use it to shard large collections before building per-shard indexes or balancing parallel graph/partition jobs.

> [!NOTE]
> **`[Experimental]` (Tier 3)** — `vsag::rpt_partition` is a C++ helper function rather than an index factory. For built-in coarse-bucket vector indexing and search, use **[IVF](ivf.md)** (`"ivf"`).

| Capability | Value |
| --- | --- |
| Public C++ header | `include/vsag/utils.h` (`vsag::rpt_partition`, `vsag::RPTPartitionParams`) |
| Tier / Status | Tier 3 — `[Experimental]` |
| Input format | Row-major `const float*` buffer (`n * d` elements, `n <= 2^32 - 1`, owned by caller) |
| Distance geometry | Euclidean (`l2`); L2-normalize vectors beforehand when partitioning for `cosine` |
| Size guarantee (`n > 0`) | Exactly `K = ceil(n / bucket_size)` buckets, each holding `floor(n / K)` or `ceil(n / K)` row indices |
| Runnable example | `examples/cpp/601_utils_rpt_partition.cpp` |

## When to choose

- **Use `vsag::rpt_partition`** when pre-sharding a large `float32` dataset into strictly size-balanced buckets (`<= bucket_size`, max-to-min ratio `<= 2` when `n >= bucket_size`) that preserve Euclidean neighborhood locality better than random hashing.
- **Choose [IVF](ivf.md)** (`"ivf"`) when you want a searchable partitioned index with k-means or GNO-IMI centroids, quantization, and persistence.
- **Choose [HGraph](hgraph.md)** (`"hgraph"`) when indexing the collection directly in a single proximity graph without external sharding.

## Quick start

```cpp
#include <vsag/vsag.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr uint64_t dim = 32;
    constexpr uint64_t num_vectors = 250;
    std::vector<float> data(num_vectors * dim, 0.5F);
    for (uint64_t i = 0; i < num_vectors; ++i) {
        data[i * dim] = static_cast<float>(i);
    }

    vsag::RPTPartitionParams params;
    params.bucket_size = 64;
    params.max_depth = 64;
    params.seed = 42;

    auto res = vsag::rpt_partition(dim, num_vectors, data.data(), params);
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    const auto& partitions = res.value();
    std::cout << "partitions=" << partitions.size()
              << " bucket0_size=" << partitions[0].size() << "\n";
    return 0;
}
```

## Parameters and signatures

Declarations in `include/vsag/utils.h`:

```cpp
#include <vsag/utils.h>

// Standard std::vector return overload:
// tl::expected<std::vector<std::vector<int64_t>>, vsag::Error>
// vsag::rpt_partition(uint64_t d, uint64_t n, const float* x,
//                     const vsag::RPTPartitionParams& params);

// Allocator-backed overload (allocator must outlive RPTPartitionResult):
// tl::expected<vsag::RPTPartitionResult, vsag::Error>
// vsag::rpt_partition(uint64_t d, uint64_t n, const float* x,
//                     const vsag::RPTPartitionParams& params,
//                     vsag::Allocator* allocator);
```

| Argument / Field | Type | Default | Description |
| --- | --- | --- | --- |
| `d` | `uint64_t` | required | Vector dimensionality (`> 0`). |
| `n` | `uint64_t` | required | Vector count (`0` returns an empty vector; maximum `2^32 - 1`). |
| `x` | `const float*` | required | Row-major `n * d` float buffer owned by the caller; neither modified nor retained. |
| `params.bucket_size` | `uint64_t` | `1000` | Target maximum bucket size `L` (`> 0`). Every output bucket holds at most `L` row indices. |
| `params.max_depth` | `uint64_t` | `64` | Recursion depth cap (`0` skips projections and splits initial IDs into balanced contiguous chunks). |
| `params.seed` | `uint64_t` | `0` | Deterministic PRNG seed; change `seed` whenever an independent random partition is needed. |
| `allocator` | `Allocator*` | optional | Five-argument overload only: non-null VSAG allocator tracking outer and inner result vectors. |

Each inner vector in the returned result contains `int64_t` row indices (`[0, n)`) into `x`.

## Size guarantees and how it works

For `n > 0` vectors and target `L = params.bucket_size`, let `K = ceil(n / L)`. By construction — independent of data distribution, duplicates, or `seed` — `vsag::rpt_partition` always produces:

- **Exact partition count**: `K` non-empty partitions.
- **Tight per-bucket bounds**: every partition contains either `floor(n / K)` or `ceil(n / K)` row indices (at most `L`; when `n >= L`, at least `floor(L / 2)`, so the largest bucket is never more than `2x` the smallest).

At each tree node holding `n_node` points and assigned `k = ceil(n_node / L)` target leaves (`n_node = q * k + r`), the splitter draws a deterministic random direction hashed from `(params.seed, node_position)`, projects the node's points via inner products, and uses `std::nth_element` to route `ceil(k / 2)` leaves (`q * ceil(k / 2) + min(r, ceil(k / 2))` points) to the left child. Ties break deterministically by row index (`NaN` projections sort last). Scratch memory beyond `x` is `8 * n + 4 * d` bytes (`n` 32-bit IDs, `n` floats of projections, and `d` floats for the direction vector) with zero vector copies.

## Constraints and errors

- **Cosine normalization**: projections assume Euclidean geometry and do not normalize `x`. L2-normalize each row of `x` before calling `rpt_partition` when downstream indexes use `cosine`.
- **Seed independence**: because node directions depend on `(seed, node_position)`, changing only `n` or `bucket_size` reuses upper-tree directions; pass a distinct `seed` when you need an independent split.

| Invalid condition | Returned error |
| --- | --- |
| `d == 0` or `params.bucket_size == 0` | `ErrorType::INVALID_ARGUMENT` |
| `x == nullptr` while `n > 0` | `ErrorType::INVALID_ARGUMENT` |
| `n > 2^32 - 1` (`UINT32_MAX`) | `ErrorType::INVALID_ARGUMENT` |
| `allocator == nullptr` (5-argument overload) | `ErrorType::INVALID_ARGUMENT` |

## Benchmark input

The `rpt_bench` CLI flag `--bucket_sizes` (`-L`) accepts a comma-separated list of positive `uint64` integers (`[1, UINT64_MAX]`, optional surrounding whitespace); empty or malformed entries fail argument validation before dataset loading.
