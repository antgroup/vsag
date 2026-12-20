<!-- vsag-doc
tier: 2
category: quantizer
status: specialized
languages: cpp, python
-->

# PQ FastScan (`pqfs`)

PQ FastScan (`"pqfs"`) is a 4-bit SIMD-accelerated variant of [Product Quantization](pq.md) that fixes each subspace codebook to `16` centroids and evaluates quantized byte lookup tables with register-resident shuffle kernels. It is a Tier 2 specialized quantizer targeting high batch-scan throughput and compact coarse codes paired with precise reranking.

| Capability | Value |
| --- | --- |
| `base_quantization_type` | `"pqfs"` (or terminal stage in `"tq"` `tq_chain`) |
| Tier / Status | Tier 2 — Specialized |
| Bits per dim | `4 * base_pq_dim / dim` (`(base_pq_dim + 1) / 2` bytes per vector + `16 * dim * 4`-byte shared codebook) |
| Needs training | Yes (per-subspace 16-centroid k-means on up to `65536` sampled vectors) |
| Supported `dtype` | `float32`, `float16`, `bfloat16` |
| Supported metrics | `l2`, `ip`, `cosine` |
| Supported indexes | [IVF](../indexes/ivf.md) (`Build` only), [HGraph](../indexes/hgraph.md), [LazyHGraph](../indexes/lazy_hgraph.md), [Pyramid](../indexes/pyramid.md), [BruteForce](../indexes/brute_force.md) |
| Recommended reorder pairing | `use_reorder: true` with `precise_quantization_type: "fp16"` or `"fp32"` |

## When to choose

- **Choose `"pqfs"`** on [IVF](../indexes/ivf.md) static builds when bucket scan throughput is CPU-bound: IVF packs 32 vectors per block and scans 4-bit codes with SIMD shuffle instructions (`AVX-512`, `AVX2`, `ARM SVE` / `NEON`).
- **Choose `"pqfs"`** on graph or flat indexes when you want half the code footprint and `16x` smaller codebooks compared with 8-bit [`"pq"`](pq.md) at the same `base_pq_dim` (or twice as many subspaces at the same byte budget), backed by `fp16` / `fp32` reorder.
- **Choose [`"pq"`](pq.md) or Tier 1 [RaBitQ](rabitq.md)** instead when you need incremental `Add` after `Build` on IVF, `int8` input vectors on HGraph, or higher pre-reorder accuracy without reranking.

## Canonical JSON

On [IVF](../indexes/ivf.md), pair `"pqfs"` base buckets with residual encoding and `fp16` reranking:

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "buckets_count": 256,
        "base_quantization_type": "pqfs",
        "base_pq_dim": 64,
        "use_residual": true,
        "use_reorder": true,
        "precise_quantization_type": "fp16"
    }
}
```

On [HGraph](../indexes/hgraph.md), set the same `"base_quantization_type": "pqfs"` and `"base_pq_dim"` keys alongside graph construction parameters (`max_degree`, `ef_construction`, and `use_reorder: true`).

## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `base_pq_dim` | `int` | `1` | Number of equal-width 4-bit subspaces (`2` subspaces per byte). Must divide `dim` evenly; multiples of `32` align best with SIMD kernels. |

Subspace bit width is fixed to `4` bits (`16` centroids per subspace) and cannot be changed. Both even and odd `base_pq_dim` divisors of `dim` are accepted (`(base_pq_dim + 1) / 2` bytes per vector).

## How it works

![PQ FastScan: 16-vector 4-bit interleaved block and SIMD LUT lookup](../figures/quantization/pqfs-block.svg)

Training splits `dim` into `base_pq_dim` slices and runs 16-centroid k-means per slice on up to `65536` vectors (normalizing first for `cosine`), finishing faster and storing a `16x` smaller codebook than 8-bit `pq`. For each query, VSAG computes the `16` partial distances per subspace and linearly quantizes the lookup table into `uint8` entries with floating-point scale and offset terms so tables fit inside SIMD registers. On [IVF](../indexes/ivf.md), bucket storage transposes and packs 4-bit nibbles across 32-vector blocks so a single SIMD shuffle pass accumulates 32 candidate distances simultaneously; flatten-backed indexes ([HGraph](../indexes/hgraph.md), [Pyramid](../indexes/pyramid.md), [BruteForce](../indexes/brute_force.md)) store two 4-bit subspaces per byte in row layout. Because 16 centroids per slice + 8-bit LUT quantization are coarse approximations, production deployments pair `pqfs` with `use_reorder: true` to rescore top candidates accurately.

## Constraints and pitfalls

- **Set `base_pq_dim` explicitly**: Leaving the default `base_pq_dim: 1` compresses each vector into a single 4-bit nibble (`16` global values). Because each subspace uses only 4 bits, choose `dim / 2` or `dim / 4` (preferring multiples of `32` such as `32`, `64`, or `128`) and ensure `dim % base_pq_dim == 0`.
- **IVF restrictions**: On [IVF](../indexes/ivf.md), `"pqfs"` is supported only as `base_quantization_type` for batch `Build`; calling `Add` on a `pqfs` IVF index is unsupported, and setting `precise_quantization_type: "pqfs"` is rejected with `INVALID_ARGUMENT`.
- **Always pair with reorder for high recall**: Without `use_reorder: true`, 4-bit subspace quantization caps achievable recall noticeably earlier than `sq8`, `rabitq`, or `saq`.

## Related pages

- [Product Quantization (`pq`)](pq.md)
- [Transform Quantizer (`tq`)](quantization_transform.md)
- [IVF](../indexes/ivf.md)
- [HGraph](../indexes/hgraph.md)
- [Quantization Overview](./)
