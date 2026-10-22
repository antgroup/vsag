<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# Scalar Quantization (SQ8)

`sq8` maps each vector coordinate independently from floating point to an 8-bit unsigned integer using per-dimension `[min, max]` bounds learned during training. It cuts vector code storage by 4x relative to [`fp32`](fp32.md) while adapting to heterogeneous coordinate scales across dimensions.

| Capability | Value |
| --- | --- |
| `base_quantization_type` | `"sq8"` (also valid as `precise_quantization_type`; Tier 3 variants: `"sq4"`, `"sq8_local"`, `"sq4_local"`) |
| Tier / Status | Tier 1 — Recommended default (`sq8`) |
| Bits per dim | `8` (`dim` bytes per vector, plus `8 * dim` bytes shared range metadata) |
| Needs training | Yes (`NEED_TRAIN` is `true` for `sq8` / `sq4`; `false` for `sq8_local` / `sq4_local`) |
| Supported metrics | `l2`, `ip`, `cosine` |
| Supported indexes | `hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, `brute_force` |
| Recommended reorder pairing | `use_reorder: true` with `precise_quantization_type: "fp16"` or `"fp32"` (optional when standalone `sq8` recall suffices) |

## When to choose

- **Choose `sq8`** as the general-purpose 4x compression default when vector coordinates have uneven value spans across dimensions (such as unnormalized features or anisotropic embeddings).
- **Choose [SQ8 Uniform](sq_uniform.md)** (`"sq8_uniform"`) when dimensions share a similar range (`cosine`-normalized vectors or outputs of a [Transform Quantizer](quantization_transform.md) rotation) and you want faster integer-domain SIMD throughput.
- **Choose [SQ4 Uniform](sq_uniform.md)** (`"sq4_uniform"`) with `sq4_uniform_trunc_rate` and `use_reorder: true` when memory budgets require 8x compression (`0.5` bytes/dim).
- **Choose [FP16](fp16_bf16.md)** when training-free ingestion or 16-bit floating-point precision outweighs saving 1 byte per dimension.

## Canonical JSON example

Pair `sq8` traversal codes with an `fp16` (or `fp32`) precise reranking store on [HGraph](../indexes/hgraph.md):

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": true,
        "precise_quantization_type": "fp16",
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
            vectors[i * dim + d] = static_cast<float>((i + d) % 37) * 0.05F;
        }
    }

    const std::string params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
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

## Parameters

`sq8` accepts no quantizer-specific JSON parameters. Select it via `"base_quantization_type": "sq8"` or `"precise_quantization_type": "sq8"`.

## How it works

![Scalar Quantization: map a coordinate into one of 2^b bins on its per-dim range](../figures/quantization/sq-axis.svg)

During training, `sq8` scans sampled input vectors (normalized first when `metric_type` is `"cosine"`) to record a separate `[min_i, max_i]` interval for every dimension `i`. At ingestion, each coordinate is linearly scaled onto `[0, 255]`, rounded to the nearest integer (half-steps round upward), and stored in `dim` contiguous bytes per vector. During search, SIMD kernels reconstruct scaled floating-point coordinates from the shared `8 * dim`-byte range table to evaluate `l2` or `ip` distances against the `float32` query. Keeping independent bounds per dimension preserves full 256-level resolution on narrow-range coordinates alongside wide-range coordinates, trading slightly more decode arithmetic than [`sq8_uniform`](sq_uniform.md) for higher unrotated accuracy.

## Constraints and pitfalls

- **Training lifecycle:** `NEED_TRAIN` is `true`. `Build` trains automatically on the input batch; if you populate an empty index via `Add`, call `Train` on a representative sample first (see [Build vs. Train and Add](../scenarios/index_lifecycle.md#build-and-train)).
- **Outlier sensitivity:** extreme heavy-tailed coordinates widen `[min_i, max_i]` without clipping, coarsening interior bins on that axis. For heavy-tailed vectors, rotate first with a [Transform Quantizer](quantization_transform.md) chain such as `"rom, sq8_uniform"`.

## Experimental and legacy variants (Tier 3)

### Per-dimension SQ4 (`sq4`) `[Experimental]`

`"sq4"` applies the same per-dimension `[min_i, max_i]` grid at 4 bits per coordinate (`16` levels, `ceil(dim / 2)` bytes per vector, `NEED_TRAIN: true`) across `hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, and `brute_force`. Because `"sq4"` has no outlier truncation parameter, quantization distortion is noticeably higher than 8-bit codes; always pair `"sq4"` with `use_reorder: true`, or prefer Tier 2 [`"sq4_uniform"`](sq_uniform.md) (`sq4_uniform_trunc_rate`).

<a id="local-sq4--sq8-float32-l2-ip-and-cosine"></a>
### Local per-vector SQ4 / SQ8 (`sq4_local`, `sq8_local`) `[Experimental]`

`"sq8_local"` and `"sq4_local"` compute an independent `[min, max]` range per stored vector rather than training shared per-dimension bounds. They are supported on `hgraph`, `lazy_hgraph`, `pyramid`, and `brute_force` with `dtype: "float32"` and `metric_type` in `{"l2", "ip", "cosine"}` — either as `base_quantization_type` or as a compact lossy `precise_quantization_type` with `use_reorder: true`:

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "rabitq",
        "use_reorder": true,
        "precise_quantization_type": "sq4_local",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

| Type | Marker | Levels | Record layout and payload | Bytes per vector |
| --- | --- | --- | --- | --- |
| `"sq8_local"` | `[Experimental]` | `256` | 4-byte `float32` `min`, 4-byte `float32` `scale`, then `dim` unsigned bytes | `dim + 8` |
| `"sq4_local"` | `[Experimental]` | `16` | 4-byte `float32` `min`, 4-byte `float32` `scale`, then packed low/high nibbles | `ceil(dim / 2) + 8` |

Caller contract for `sq8_local` and `sq4_local`:

- **Training-free:** `NEED_TRAIN` is `false`; each vector computes its own `min` and `scale = (max - min) / (2^bits - 1)` during encoding, while queries remain `float32`.
- **Input validation:** requires `dtype: "float32"` and finite coordinates (`NaN`, `Inf`, non-`float32` `dtype`, and `tq` transform wrappers are rejected). Constant vectors encode with zero `scale` and zero codes.
- **Metric semantics:** `l2` scores squared Euclidean distance against reconstructed coordinates; `ip` scores `1 - dot(query, decoded)`; `cosine` normalizes database vectors before encoding and queries before scoring (`1 - dot`) without renormalizing decoded vectors.
- **Persistence and `Tune`:** serialized snapshots preserve base and precise local stores; `Index::Tune` can build local stores only when raw vectors or `fp32` codes are retained. Because local stores are lossy (especially 16-level `sq4_local`), benchmark recall on your own dataset before production use.

## Related pages

- [Quantization overview](./)
- [Scalar Uniform Quantization (SQ8 / SQ4 Uniform)](sq_uniform.md)
- [Transform Quantizer (TQ)](quantization_transform.md)

### Shared local SQ4 traversal and SQ8 reranking

HGraph can derive its coarse local SQ4 levels from the same local SQ8 record used for reranking. Configure `base_quantization_type: "sq4_local_shared"`, `precise_quantization_type: "sq8_local"`, `use_reorder: true`, and `ignore_reorder: false`. This combination supports dense float32 L2, IP, and cosine; other precise quantizers and reorder-from-base are rejected. Tune is not supported for this shared view.

```json
{"dtype":"float32","metric_type":"l2","dim":128,
 "index_param":{"base_quantization_type":"sq4_local_shared",
                "precise_quantization_type":"sq8_local","use_reorder":true,
                "max_degree":32,"ef_construction":300}}
```

Each vector stores just one `dim + 8`-byte SQ8 local record. Traversal derives each coarse code as `floor((code8 + 8) / 17)` (equivalent to rounding `code8 / 17`); reranking uses the original byte. The coarse reconstruction uses the same minimum and 17 times the SQ8 scale. This eliminates a separate SQ4 record, though code decoding during traversal costs work. Floating-point rounding can differ near a quantization boundary from independently encoded `sq4_local`.
