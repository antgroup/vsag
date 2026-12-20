<!-- vsag-doc
tier: 2
category: quantizer
status: specialized
languages: cpp, python
-->

# Transform Quantizer (TQ)

Transform Quantizer (`"tq"`) chains one or more linear vector transformations (`pca`, `rom`, `fht`, `mrle`) in front of a terminal quantizer via the `tq_chain` parameter. It is a Tier 2 specialized quantizer used to decorrelate anisotropic embeddings or reduce dimensionality before encoding base vectors on graph indexes.

| Capability | Value |
| --- | --- |
| `base_quantization_type` | `"tq"` (configured via `tq_chain`) |
| Tier / Status | Tier 2 — Specialized |
| Bits per dim | Terminal quantizer code at transformed dimension (4-byte aligned) + per-transform metadata |
| Needs training | Yes when `tq_chain` includes `pca`, `mrle`, or a trained terminal quantizer |
| Supported `dtype` | `float32`, `float16`, `bfloat16` |
| Supported metrics | `l2`, `ip`, `cosine` |
| Supported indexes | [HGraph](../indexes/hgraph.md), [LazyHGraph](../indexes/lazy_hgraph.md), [Pyramid](../indexes/pyramid.md) |
| Recommended reorder pairing | `use_reorder: true` with `precise_quantization_type: "fp32"` or `"fp16"` |

## When to choose

- **Choose `"tq"`** when embeddings are anisotropic or heavy-tailed and prepending an orthogonal rotation (`"rom, sq8_uniform"`, `"fht, sq4_uniform"`, or `"rom, pq"`) spreads variance evenly across coordinates before quantization.
- **Choose `"tq"`** when you want PCA (`"pca, rom, sq8_uniform"`) or metric-recoverable low-rank projection (`"mrle, fp32"` or `"mrle, rabitq"`) to shrink base-code dimensions before the terminal quantizer runs.
- **Use standalone [RaBitQ](rabitq.md) or [SAQ](saq.md) directly** when you do not need custom transform chaining: RaBitQ already incorporates FHT/ROM rotation and `rabitq_pca_dim`, and SAQ includes full-dimensional PCA plus per-segment rotations.
- **Note index scope**: [IVF](../indexes/ivf.md) and [BruteForce](../indexes/brute_force.md) do not expose `tq_chain` in external `index_param`.

## Canonical JSON

Set `"base_quantization_type": "tq"` and provide a comma-separated `"tq_chain"` ending in a supported terminal quantizer. The C++17 snippet below projects 128-dimensional vectors to 64 dimensions with `pca`, rotates with `rom`, encodes base codes as `sq8_uniform`, and reranks candidates against `fp32` precise codes (`examples/cpp/501_quantization_transform.cpp`):

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 1000;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.1F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "tq",
            "tq_chain": "pca, rom, sq8_uniform",
            "rabitq_pca_dim": 64,
            "use_reorder": true,
            "precise_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 300
        }
    })";

    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    index->Build(base);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(query, 10, R"({"hgraph": {"ef_search": 100}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0] << "\n";
    return 0;
}
```

## Parameters

### Pipeline parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `tq_chain` | `string` | required | Comma-separated `"<transform1>, ..., <quantizer>"` with at least one transformer and one terminal quantizer. |
| `rabitq_pca_dim` | `int` | `0` | Output dimension of the `pca` transformer (`0` preserves input dimension). Shared historical key name. |
| `mrle_dim` | `int` | `0` | Output dimension in `[0, dim]` for the `mrle` transformer (`0` preserves input dimension). |

Sibling parameters for the terminal quantizer (such as `base_pq_dim`, `sq4_uniform_trunc_rate`, `rabitq_bits_per_dim_base`, or `saq_avg_bits`) live in the same `index_param` object and configure the terminal quantizer at the transformed output dimension.

### Supported transformers

| Transformer | Output dimension | Behavior |
| --- | --- | --- |
| `pca` | `rabitq_pca_dim` (or input `dim` when `0`) | Principal Component Analysis projection retaining highest-variance axes. |
| `rom` | Same as input | Random Orthogonal Matrix rotation that decorrelates coordinate axes. |
| `fht` | Same as input | Fast Hadamard / KAC pseudorandom rotation with lower transform cost than `rom` at high dimensions. |
| `mrle` | `mrle_dim` (`<= dim`, or `dim` when `0`) | Metric-Recoverable Low-rank Encoding for `l2` / `ip`; must appear first in `tq_chain`. |

### Terminal quantizers and common chains

Standard flatten storage accepts `fp32`, `fp16`, `bf16`, `sq8`, `sq4`, `sq8_uniform`, `sq4_uniform`, `pq`, `pqfs`, `rabitq`, and `saq` as the final token of `tq_chain`.

| Goal | Suggested `tq_chain` | Pairing notes |
| --- | --- | --- |
| Decorrelate anisotropic embeddings | `"rom, sq8_uniform"` or `"fht, sq8_uniform"` | Lossless rotation + fast uniform 8-bit codes; use `fht` on high dimensions. |
| Aggressive compression with reranking | `"pca, rom, sq8_uniform"` | Set `rabitq_pca_dim` (for example `dim / 2`) + `use_reorder: true`. |
| Rotated subspace codebooks | `"rom, pq"` | Balances coordinate variance across `base_pq_dim` subspaces. |
| Metric-recoverable reduction + split RaBitQ | `"mrle, rabitq"` | Only transformed chain supported with [RaBitQ `x+y` split](rabitq_split.md); set `mrle_dim`. |

## How it works

During `Train` or `Build`, `TransformQuantizer` trains each stage in `tq_chain` sequentially on the output of the preceding stage, then trains the terminal quantizer on the final transformed vectors. Encoding runs each input vector through the transformer sequence, stores the terminal quantizer's aligned code at offset `0`, and appends any per-stage recovery metadata (such as residual norm terms for `pca` or `mrle`) to the same fixed-width record. At query time, VSAG transforms the query once, evaluates the terminal quantizer's fast distance kernel, and reverses per-stage metadata adjustments in chain order to recover the metric estimate. Enabling `use_reorder: true` keeps an independent `precise_quantization_type` store (`fp32` or `fp16`) to re-score top graph candidates; see [Memory and resource management](../tuning/runtime_integration.md#memory-and-resource-management) for dual-store capacity planning.

## Constraints and pitfalls

- **Chain grammar and unsupported terminals**: `tq_chain` must contain at least two comma-separated tokens (`>= 1` recognized transformer followed by `1` terminal quantizer). `sq8_local`, `sq4_local`, `int8`, `sparse`, and nested `tq` are rejected as terminal quantizers, and passing `tq_chain` or `mrle_dim` when `base_quantization_type != "tq"` raises `INVALID_ARGUMENT`.
- **`mrle` ordering and split RaBitQ**: `mrle` must be the **first** token in `tq_chain` with `0 <= mrle_dim <= dim`. When combined with [RaBitQ `x+y` split storage](rabitq_split.md), only the exact chain `"mrle, rabitq"` is supported (automatically keeping raw/precise decode support when needed).
- **Subspace divisibility after reduction**: When `tq_chain` reduces dimensionality via `pca` or `mrle` and terminates in [`pq`](pq.md) or [`pqfs`](pqfs.md), `base_pq_dim` must divide the **reduced** dimension (`rabitq_pca_dim` or `mrle_dim`), not the original `dim`.
- **Compatibility across snapshots and merges**: `CheckCompatibility` verifies `tq_chain`, `rabitq_pca_dim`, `mrle_dim`, and every terminal quantizer parameter. Keep the entire parameter set identical across indexes you plan to serialize, load, or merge.

## Related pages

- [Quantization Overview](./)
- [Uniform Scalar Quantization (`sq8_uniform` / `sq4_uniform`)](sq_uniform.md)
- [Product Quantization (`pq`)](pq.md)
- [RaBitQ](rabitq.md)
- [RaBitQ x+y Split](rabitq_split.md)
- [HGraph](../indexes/hgraph.md)
- [Pyramid](../indexes/pyramid.md)
