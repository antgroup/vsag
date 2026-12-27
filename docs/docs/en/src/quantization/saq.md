<!-- vsag-doc
tier: 2
category: quantizer
status: specialized
languages: cpp, python
-->

# SAQ (Segmented Code Adjustment Quantization)

SAQ (`"saq"`) is a trained low-bit quantizer for high-dimensional dense embeddings that combines full-dimensional PCA rotation, variance-ordered 64-dimension segmentation, dynamic bit allocation, and Code Adjustment Quantization (CAQ), following [SAQ: Pushing the Limits of Vector Quantization through Code Adjustment and Dimension Segmentation](https://arxiv.org/abs/2509.12086). It is a Tier 2 specialized quantizer for memory-tight deployments seeking higher accuracy per bit than uniform low-bit codes.

| Capability | Value |
| --- | --- |
| `base_quantization_type` | `"saq"` (or terminal stage in `"tq"` `tq_chain`) |
| Tier / Status | Tier 2 — Specialized |
| Bits per dim | `saq_avg_bits` in `[1.0, 8.0]` (default `4.0`) + `12`-byte fixed record overhead |
| Needs training | Yes (requires `>= 2` vectors; samples up to `65536` vectors for PCA and segment planning) |
| Supported `dtype` | `float32`, `float16`, `bfloat16` |
| Supported metrics | `l2`, `ip`, `cosine` |
| Supported indexes | [HGraph](../indexes/hgraph.md), [LazyHGraph](../indexes/lazy_hgraph.md), [IVF](../indexes/ivf.md), [Pyramid](../indexes/pyramid.md), [BruteForce](../indexes/brute_force.md) |
| Recommended reorder pairing | `use_reorder: true` with `precise_quantization_type: "fp32"` or `"fp16"` |

## When to choose

- **Choose `"saq"`** for high-dimensional embeddings (`dim >= 128`, typically `256`–`1536`) at `2`–`6` bits per dimension when leading principal components concentrate variance and dynamic per-segment bit widths outperform uniform scalar or fixed subspace quantizers.
- **Choose Tier 1 [RaBitQ](rabitq.md) (`x+y` split)** when you want faster index construction without `O(dim^2)` full-PCA training or need hybrid in-memory filter bits plus disk-backed supplement bits ([RaBitQ x+y Split](rabitq_split.md)).
- **Choose [Uniform Scalar Quantization (`sq4_uniform` / `sq8_uniform`)](sq_uniform.md)** when build speed matters most and embeddings are already well-balanced across coordinates.

## Canonical JSON

Start with `saq_avg_bits: 4`, automatic dynamic-programming segmentation (`saq_segment_count: 0`), and segment rotations (`saq_random_rotation: true`). For a complete C++ build-and-query program, see `examples/cpp/502_quantization_saq.cpp`:

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "saq",
        "saq_avg_bits": 4,
        "saq_segment_count": 0,
        "saq_random_rotation": true,
        "use_reorder": true,
        "precise_quantization_type": "fp32",
        "max_degree": 32,
        "ef_construction": 400
    }
}
```

[HGraph](../indexes/hgraph.md), [IVF](../indexes/ivf.md) (training SAQ on residuals when `use_residual: true`), and [Pyramid](../indexes/pyramid.md) expose all three `saq_*` keys in `index_param`. [BruteForce](../indexes/brute_force.md) accepts `"base_quantization_type": "saq"` with its built-in defaults.

## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `saq_avg_bits` | `float` | `4.0` | Target average bits per dimension in `[1.0, 8.0]`. Total record bytes match equal-bit multi-bit RaBitQ (`12`-byte envelope; `8` metadata bytes per segment). |
| `saq_segment_count` | `uint64` | `0` | `0` chooses segment count and 64-dim boundaries via dynamic programming. Positive integers request evenly spaced 64-dim-aligned segments. |
| `saq_random_rotation` | `bool` | `true` | Applies a deterministic pseudorandom orthogonal rotation inside each segment to equalize coordinate magnitudes. |

Each selected segment deducts `8` bytes of per-vector metadata (one adjusted scale and one metric-specific squared norm) from the fixed record budget, so requesting more segments leaves slightly fewer payload bits. Bit-plane record width is fixed before training, keeping memory and disk layouts deterministic.

## How it works

During training, SAQ learns a full-dimensional PCA rotation and sorts components by decreasing variance (centering `l2` data by the learned mean, normalizing `cosine` vectors in double precision, and retaining uncentered second moments for `ip` and `cosine`). Dynamic programming then splits the ordered axes on 64-dimension boundaries and assigns `1`–`13` bits to each segment under the `saq_avg_bits` record budget. Within every segment, SAQ applies an optional seeded orthogonal rotation (`saq_random_rotation`), symmetric scalar quantization, and CAQ coordinate refinement to improve vector direction before packing codes into fixed-width bit planes. At query time, VSAG projects the query once, constructs byte lookup tables, and scans four candidates per batch with SIMD bit-plane kernels (`AVX-512` / `AVX2` / generic fallback) without reconstructing `float32` vectors. Under `l2`, thresholded scans visit high-variance segments first and stop early as soon as the accumulated non-negative partial distance exceeds the current search bound.

## Constraints and pitfalls

- **At least two training vectors**: Initial `Train`, `Build`, or first-batch `Add` requires `>= 2` vectors so PCA variance estimation is well-defined; single-vector `Add` works normally once the index is trained.
- **Full-PCA memory and sampling**: The persisted PCA matrix occupies `O(dim^2)` memory. Training deterministically samples at most `65536` evenly spaced input vectors to fit PCA and the segment plan, then encodes the full dataset.
- **Budget vs explicit `saq_segment_count`**: If an explicit positive `saq_segment_count` consumes more `8`-byte segment headers plus minimum 1-bit payloads than `saq_avg_bits` allows, training fails; prefer `saq_segment_count: 0` unless benchmarking fixed layouts.
- **Serialization and cosine edge cases**: Snapshots persist the PCA matrix, `l2` mean, segment plan, bit widths, and seeded segment rotations (no retraining on load); empty untrained HGraph and Pyramid snapshots also round-trip cleanly. If either vector has zero norm under `cosine`, VSAG defines the distance as `1.0`.

## Related pages

- [RaBitQ](rabitq.md)
- [Transform Quantizer (`tq`)](quantization_transform.md)
- [HGraph](../indexes/hgraph.md)
- [IVF](../indexes/ivf.md)
- [Pyramid](../indexes/pyramid.md)
- [Quantization Overview](./)
