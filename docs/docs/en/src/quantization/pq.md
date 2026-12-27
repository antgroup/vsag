<!-- vsag-doc
tier: 2
category: quantizer
status: specialized
languages: cpp, python
-->

# Product Quantization (PQ)

Product Quantization (`"pq"`) splits each vector into `base_pq_dim` equal-width subspaces and encodes every subspace into a 1-byte centroid index from a 256-entry learned codebook. It serves as a specialized Tier 2 quantizer for memory-constrained high-dimensional collections where 8-bit scalar codes remain too large.

| Capability | Value |
| --- | --- |
| `base_quantization_type` | `"pq"` (or terminal stage in `"tq"` `tq_chain`) |
| Tier / Status | Tier 2 — Specialized |
| Bits per dim | `8 * base_pq_dim / dim` (`base_pq_dim` bytes per vector + `256 * dim * 4`-byte shared codebook) |
| Needs training | Yes (per-subspace 256-centroid k-means on up to `65536` sampled vectors) |
| Supported `dtype` | `float32`, `float16`, `bfloat16` (`int8` also supported on [HGraph](../indexes/hgraph.md)) |
| Supported metrics | `l2`, `ip`, `cosine` |
| Supported indexes | [HGraph](../indexes/hgraph.md), [LazyHGraph](../indexes/lazy_hgraph.md), [IVF](../indexes/ivf.md), [Pyramid](../indexes/pyramid.md), [BruteForce](../indexes/brute_force.md) |
| Recommended reorder pairing | `use_reorder: true` with `precise_quantization_type: "fp16"` or `"fp32"` |

## When to choose

- **Choose `"pq"`** for high-dimensional embeddings (`dim >= 128`) requiring `8x`–`32x` code compression relative to `fp32` (for example `base_pq_dim = dim / 4` or `dim / 8`), paired with an `fp16` or `fp32` reorder store.
- **Choose Tier 1 [RaBitQ](rabitq.md) (`x+y` split)** when you want low-bit compression with fast random-rotation encoding instead of multi-subspace k-means training, or when placing supplement bits on disk.
- **Choose [SAQ](saq.md)** when embeddings have skewed variance across principal components and dynamic per-segment bit allocation achieves higher recall at `2`–`6` bits per dimension.
- **Choose [PQ FastScan (`pqfs`)](pqfs.md)** when 4-bit subspaces (`16` centroids) with reranking meet your recall target and you want higher SIMD batch scan throughput on [IVF](../indexes/ivf.md) buckets.

## Canonical JSON

Configure `"base_quantization_type": "pq"` and set `"base_pq_dim"` to a divisor of `dim`. At `dim = 128` and `base_pq_dim = 32`, each base code occupies `32` bytes (`16x` smaller than `512`-byte `fp32`):

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "pq",
        "base_pq_dim": 32,
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

On [IVF](../indexes/ivf.md), combine `"base_quantization_type": "pq"` and `"base_pq_dim"` with `"use_residual": true` so subspace codebooks quantize intra-bucket residuals around each coarse centroid.

## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_pq_dim` | `int` | `1` | Number of equal-width subspaces (`1` byte per subspace). Must divide `dim` evenly; typical values are `dim / 4` or `dim / 8`. |

Each subspace uses a fixed 8-bit codebook (`256` centroids) and is not configurable via external `index_param`. When `"pq"` appears at the end of a [Transform Quantizer](quantization_transform.md) chain after `pca` or `mrle`, `base_pq_dim` must divide the transformed output dimension evenly.

## How it works

![Product Quantization: sub-vector split and codebook lookup](../figures/quantization/pq-codebook.svg)

During training (`Train` or `Build`), VSAG partitions the `dim` coordinates into `base_pq_dim` contiguous `subspace_dim = dim / base_pq_dim` slices and runs 256-centroid k-means independently on each slice (sampling up to `65536` input vectors and normalizing inputs first for `cosine`). Encoding replaces each slice with the 1-byte ID of its nearest centroid, yielding a fixed `base_pq_dim`-byte record per vector plus a single shared codebook of `256 * dim * 4` bytes. At query time, VSAG precomputes an asymmetric lookup table of `base_pq_dim * 256` partial squared-L2 or inner-product terms once per query, reducing candidate scoring to `base_pq_dim` table lookups and additions. Because subspace quantization introduces lossy distortion, enabling `use_reorder: true` re-scores the top candidates against `fp16` or `fp32` precise codes before returning final top-K results.

## Constraints and pitfalls

- **Always set `base_pq_dim` explicitly**: The default `base_pq_dim: 1` encodes the entire vector into a single byte (`256` global centroids), severely degrading recall. Choose `dim / 4` or `dim / 8` and ensure `dim % base_pq_dim == 0` (non-divisible values fail with `INVALID_ARGUMENT`).
- **Training sample size**: Subspace k-means learns `256` centroids per slice; supply at least several thousand training vectors (ideally `>= 4096`) during `Train` or initial `Build` to avoid empty or overfitted centroids.
- **Anisotropic embeddings**: Coordinate-aligned subspace splits lose accuracy when variance concentrates in a few dimensions. Prepend an orthogonal rotation with [Transform Quantizer](quantization_transform.md) (`"base_quantization_type": "tq"`, `"tq_chain": "rom, pq"`) to balance energy across subspaces.

## Related pages

- [PQ FastScan (`pqfs`)](pqfs.md)
- [Transform Quantizer (`tq`)](quantization_transform.md)
- [RaBitQ](rabitq.md)
- [HGraph](../indexes/hgraph.md)
- [IVF](../indexes/ivf.md)
- [Quantization Overview](./)
