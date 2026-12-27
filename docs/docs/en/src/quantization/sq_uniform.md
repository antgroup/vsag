<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# Scalar Uniform Quantization (SQ8 / SQ4 Uniform)

`sq8_uniform` (Tier 1 recommended) and `sq4_uniform` (Tier 2 specialized) quantize every coordinate across all dimensions onto a single shared `[min, max]` grid. Sharing one global scale and offset keeps distance evaluation in the integer domain, delivering higher SIMD throughput than per-dimension [`sq8`](sq.md) on normalized or rotated embeddings.

| Capability | Value |
| --- | --- |
| `base_quantization_type` | `"sq8_uniform"`, `"sq4_uniform"` (also valid as `precise_quantization_type`) |
| Tier / Status | `sq8_uniform`: Tier 1 — Recommended default; `sq4_uniform`: Tier 2 — Specialized (4-bit with outlier clipping) |
| Bits per dim | `sq8_uniform`: `8` (`~dim` code bytes + scalar metadata); `sq4_uniform`: `4` (`~ceil(dim / 2)` code bytes + metadata) |
| Needs training | Yes (`NEED_TRAIN` is `true`) |
| Supported metrics | `l2`, `ip`, `cosine` |
| Supported indexes | `hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, `brute_force` (`sq8_uniform` also on `simq` and `warp`) |
| Recommended reorder pairing | `use_reorder: true` with `precise_quantization_type: "fp16"` or `"fp32"` (required for high recall on `sq4_uniform`; optional on `sq8_uniform`) |

## When to choose

- **Choose `sq8_uniform` (Tier 1)** for `cosine`-normalized vectors, pre-normalized `l2` / `ip` embeddings, or as the terminal quantizer of a [Transform Quantizer](quantization_transform.md) rotation chain (`"rom, sq8_uniform"` or `"pca, rom, sq8_uniform"`).
- **Choose `sq4_uniform` (Tier 2)** when memory budgets demand ~8x traversal compression (`0.5` bytes/dim) with symmetric outlier clipping (`sq4_uniform_trunc_rate`) and `use_reorder: true`.
- **Choose per-dimension [SQ8](sq.md)** (`"sq8"`) when raw coordinates vary widely in scale across dimensions and you do not apply a rotation transform.

## Canonical JSON example

Recommended Tier 1 `sq8_uniform` setup on [HGraph](../indexes/hgraph.md):

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "sq8_uniform",
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

For Tier 2 `sq4_uniform` on HGraph, set `"base_quantization_type": "sq4_uniform"` and optionally tune `"sq4_uniform_trunc_rate"`:

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq4_uniform",
        "sq4_uniform_trunc_rate": 0.05,
        "use_reorder": true,
        "precise_quantization_type": "fp32",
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
            vectors[i * dim + d] = static_cast<float>((i * 7 + d) % 29) * 0.03F;
        }
    }

    const std::string params = R"({
        "dtype": "float32",
        "metric_type": "cosine",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8_uniform",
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
    auto res = index->KnnSearch(query, 5, R"({"hgraph": {"ef_search": 64}})").value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

See `examples/cpp/501_quantization_transform.cpp` for a runnable `"pca, rom, sq8_uniform"` pipeline example.

## Parameters

`sq8_uniform` takes no quantizer-specific JSON parameters. `sq4_uniform` accepts one tuning key:

| Parameter | Type | Default | Applies to | Description |
| --- | --- | --- | --- | --- |
| `sq4_uniform_trunc_rate` | float | `0.05` | `sq4_uniform` (`hgraph`, `lazy_hgraph`) | Finite symmetric tail-clipping fraction in `[0.0, 0.5]`. Higher values clip extreme outliers so interior coordinates retain finer 4-bit step resolution. |

On `ivf`, `pyramid`, and `brute_force`, `sq4_uniform` runs with its built-in default `0.05` truncation rate.

## How it works

![Uniform (global range) vs per-dimension Scalar Quantization](../figures/quantization/sq-uniform-vs-perdim.svg)

During training, the quantizer estimates one global `[min, max]` range across all coordinates of the training sample (clipping the upper and lower `sq4_uniform_trunc_rate` quantiles first for `sq4_uniform`). At query time, the query vector is quantized once onto the same global integer grid (rounding half-steps upward) instead of staying in floating point. Inner-loop SIMD kernels (`AVX-512`, `AVX2`, `ARM NEON`) accumulate dot products directly over packed `uint8` (`sq8_uniform`) or 4-bit nibble (`sq4_uniform`) integer lanes with zero per-element float dequantization. A single shared scale, offset, and precomputed per-vector code sum convert the integer dot product back into a floating-point `l2` or `ip` distance outside the inner loop.

## Constraints and pitfalls

- **Training lifecycle:** `NEED_TRAIN` is `true`. `Build` trains automatically; call `Train` before `Add` when ingesting incrementally into an empty index (see [Build vs. Train and Add](../scenarios/index_lifecycle.md#build-and-train)).
- **Anisotropic coordinates:** a single dimension with a 100x wider numeric span forces every other dimension onto a coarse global grid. Normalize inputs (`metric_type: "cosine"`), prepend an orthogonal rotation via [Transform Quantizer](quantization_transform.md) (`tq_chain: "rom, sq8_uniform"`), or use per-dimension [`sq8`](sq.md).
- **4-bit recall ceiling:** standalone `sq4_uniform` loses recall on dense high-dimensional embeddings; pair it with `use_reorder: true` and `precise_quantization_type: "fp16"` or `"fp32"`.

## Related pages

- [Quantization overview](./)
- [Scalar Quantization (SQ8)](sq.md)
- [Transform Quantizer (TQ)](quantization_transform.md)
