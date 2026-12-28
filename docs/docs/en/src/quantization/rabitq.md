<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# RaBitQ

`rabitq` is VSAG's randomized binary and low-bit quantizer, encoding each coordinate with `1` bit by default (`ceil(dim / 8)` code bytes per vector, a 32x code reduction relative to [`fp32`](fp32.md)) or up to `8` bits. On [HGraph](../indexes/hgraph.md), [IVF](../indexes/ivf.md), [LazyHGraph](../indexes/lazy_hgraph.md), and [Pyramid](../indexes/pyramid.md), it also supports an [`x+y` split layout](rabitq_split.md) that scans `x` filter bits during traversal and fetches `y` supplement bits only during reranking.

| Capability | Value |
| --- | --- |
| `base_quantization_type` | `"rabitq"` (set `precise_quantization_type: "rabitq"` with `rabitq_bits_per_dim_precise` for [`x+y` split](rabitq_split.md)) |
| Tier / Status | Tier 1 — Recommended default (extreme compression and `x+y` split search) |
| Bits per dim | `1` default (`[1, 8]` configurable; `x + y <= 8` in split mode) |
| Needs training | Yes (`NEED_TRAIN` is `true`) |
| Supported metrics | `l2`, `ip`, `cosine` |
| Supported indexes | `hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, `brute_force` (split mode on `hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, and `simq`) |
| Recommended reorder pairing | `use_reorder: true` with `precise_quantization_type: "fp16"` / `"fp32"` (1-bit mode) or `"rabitq"` (`x+y` split mode) |

## When to choose

- **Choose 1-bit `rabitq` + `fp16` / `fp32` reorder** when in-memory graph or bucket codes must be compressed as aggressively as possible (~96 code bytes at `dim = 768`) while precise vectors sit in RAM or on SSD ([Disk-Backed and Low-Memory Search](../scenarios/disk_search.md)).
- **Choose [RaBitQ `x+y` Split](rabitq_split.md)** (such as `3+5` or `2+6`) when you want ~1 byte per dimension total without maintaining a separate `fp16` or `fp32` copy, optionally placing the `y`-bit supplement on disk.
- **Choose [SQ8 Uniform](sq_uniform.md) or [SQ8](sq.md)** when RAM fits 1 byte per dimension for single-stage traversal with faster build throughput and minimal quantization variance.
- **Choose [PQ FastScan](pqfs.md) or [SAQ](saq.md)** when benchmarking alternative codebook or variance-segmented multi-bit encodings at 2–8 bits per dimension.

## Canonical JSON example

Standard 1-bit `rabitq` traversal with Fast Hadamard rotation (`rabitq_use_fht: true`) and `fp16` precise reranking on [HGraph](../indexes/hgraph.md):

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "rabitq",
        "rabitq_use_fht": true,
        "rabitq_bits_per_dim_base": 1,
        "rabitq_bits_per_dim_query": 32,
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

Switch to `3+5` [`x+y` split mode](rabitq_split.md) by setting both `base_quantization_type` and `precise_quantization_type` to `"rabitq"` and adding `rabitq_bits_per_dim_precise`:

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "use_reorder": true,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_use_fht": true,
        "max_degree": 32,
        "ef_construction": 300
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
            vectors[i * dim + d] = static_cast<float>((i * 13 + d) % 41) * 0.02F;
        }
    }

    const std::string params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "rabitq",
            "rabitq_use_fht": true,
            "rabitq_bits_per_dim_base": 1,
            "rabitq_bits_per_dim_query": 32,
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 200
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(query, 5, R"({"hgraph": {"ef_search": 100}})").value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

See `examples/cpp/323_index_hgraph_rabitq_split.cpp` for a complete runnable split-mode example.

## Parameters

Pass RaBitQ configuration keys at the top level of `index_param` on `hgraph`, `ivf`, `lazy_hgraph` (`hgraph` sub-object), and `pyramid`:

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `rabitq_bits_per_dim_base` | int | `1` | Stored bits per dimension in `[1, 8]` for standard mode, or filter bits `x` in [`x+y` split mode](rabitq_split.md). |
| `rabitq_bits_per_dim_query` | int | `32` | Query quantization width (`4` or `32`; split mode requires `32`). |
| `rabitq_bits_per_dim_precise` | int | unset | Supplement bits `y` (`1 <= y <= 8`, `x + y <= 8`) when both base and precise types are `"rabitq"`. |
| `rabitq_error_rate` | float | `1.9` | Positive lower-bound error multiplier for split search; overridable per query on `hgraph` and `pyramid`. |
| `rabitq_use_fht` | bool | `false` | Replace the dense orthogonal matrix with an `O(dim log dim)` Fast Hadamard rotation before quantization. |
| `rabitq_pca_dim` | int | `0` | Optional internal PCA target dimension (`0` keeps the original input dimension without PCA). |
| `rabitq_version` | string | `"standard"` | IVF mode selector (`"standard"` or `"split"`; set automatically when `rabitq_bits_per_dim_precise` is provided). |
| `fast_encode_rabitq` | bool | `true` | Enable `O(rounds * dim)` CAQ fast encoding for multi-bit codes (`> 1` bit); ignored for 1-bit codes. |
| `fast_encode_rabitq_rounds` | int | `6` | Number of CAQ coordinate-adjustment rounds in `[1, 32]` when `fast_encode_rabitq` is `true`. |

On [BruteForce](../indexes/brute_force.md), `"base_quantization_type": "rabitq"` uses the built-in 1-bit defaults without exposing `rabitq_*` tuning keys.

## How it works

![RaBitQ: encode each coordinate by its sign relative to a random hyperplane](../figures/quantization/rabitq-hyperplane.svg)

During training, RaBitQ prepares a random orthogonal rotation (or a fixed Fast Hadamard Transform when `rabitq_use_fht: true`, optionally preceded by PCA when `rabitq_pca_dim > 0`) so coordinate energy is distributed evenly across axes. Each rotated vector is quantized into 1-bit hyperplane signs (`ceil(dim / 8)` code bytes) or `[2, 8]`-bit grid levels alongside compact norm and error-correction scalars. Multi-bit builds (`fast_encode_rabitq: true`) initialize codes with lattice quantization and refine them in fixed CAQ rounds, accelerating HGraph and Pyramid graph construction with temporary scalar SIMD distances before packing final bit planes. At query time, bitwise popcount or byte lookup-table SIMD kernels compute unbiased inner-product and distance estimates, while `use_reorder: true` removes binary quantization noise on the final top-k candidates.

## PCA scoring and snapshot compatibility

When internal PCA reduces the dimension, the default `ip` and `cosine` scores use
the retained subspace. For the centered transform `T(x) = P(x - mean)`, the query
and base norms are both computed from `T(x) - T(0) = Px`. Changing only a discarded
coordinate leaves the score unchanged when the projection stays the same.

Newly trained [RaBitQ Split](rabitq_split.md) models and standard RaBitQ models
with PCA reduction and `ip` or `cosine` store a 16-byte version header per model.
The per-vector code size stays the same. These models use true residual lengths,
including zero at the centroid.

Upgrade all readers before saving new models. When loading an unversioned index,
queries and subsequent inserts keep the original norm convention, including the
input prefix norm for PCA. Rebuild the index to use the corrected scores. Only
merge shards trained with the same model and norm convention.

## Constraints and pitfalls

- **Always pair 1-bit codes with reranking:** standalone 1-bit distances carry high variance; enable `use_reorder: true` with `"fp16"`, `"fp32"`, or [`x+y` split](rabitq_split.md) supplement bits unless 1-bit recall has been validated on your dataset.
- **Decorrelate anisotropic data:** enable `rabitq_use_fht: true` (especially for latency-sensitive single-query workloads) or wrap RaBitQ in a [Transform Quantizer](quantization_transform.md) chain such as `"pca, rom, rabitq"`.
- **Snapshot compatibility of fast encoding:** `fast_encode_rabitq` and `fast_encode_rabitq_rounds` are build-only controls; serialized snapshots load identically regardless of which encoder built them.

## Related pages

- [Quantization overview](./)
- [RaBitQ x+y Split](rabitq_split.md)
- [Transform Quantizer (TQ)](quantization_transform.md)
- [HGraph](../indexes/hgraph.md)
