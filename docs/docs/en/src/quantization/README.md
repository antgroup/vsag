<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# Quantization

Vector quantization controls the tradeoff among memory footprint, distance throughput, and recall across dense indexes in VSAG. Every dense index encodes vectors with a **base quantizer** (`base_quantization_type`) for graph traversal or bucket scanning, and can keep a second **precise quantizer** (`precise_quantization_type` with `use_reorder: true`) to rerank top candidates.

![Quantization decision tree: pick a quantizer by memory budget](../figures/quantization/quantization-overview.svg)

For end-to-end workload matching and memory sizing across index families, see the [Index and Quantizer Selection Guide](../tuning/selection_guide.md).

## Storage and search pipeline

```text
                 +---------------------+
   raw vector -->|  optional transform |   (TQ chain: pca / rom / fht / mrle)
                 +----------+----------+
                            |
                            v
                 +---------------------+
                 |   base quantizer    |   Tier 1: fp32 / fp16 / sq8 /
                 |                     |           sq8_uniform / rabitq (x+y)
                 |                     |   Tier 2: bf16 / sq4_uniform /
                 |                     |           pq / pqfs / saq
                 +----------+----------+
                            |
                            v
                  +-------------------+
                  |   index storage   |   (HGraph / IVF / LazyHGraph /
                  |                   |    Pyramid / BruteForce)
                  +---------+---------+
                            |
                            v
                   graph / bucket scan
                            |
            +---------------+-----------------+
            |                                 |
   use_reorder: false                use_reorder: true
            |                                 |
            v                                 v
       top-k result               +---------------------+
                                  | precise quantizer   |  rerank candidates
                                  | (fp32 / fp16 / bf16 |
                                  |  or rabitq y-bits)  |
                                  +----------+----------+
                                             |
                                             v
                                        top-k result
```

`use_reorder` and `precise_quantization_type` apply across all reorder-capable dense indexes ([HGraph](../indexes/hgraph.md), [IVF](../indexes/ivf.md), [LazyHGraph](../indexes/lazy_hgraph.md), and [Pyramid](../indexes/pyramid.md)). You can keep precise codes in RAM or place them on SSD (`precise_io_type`); see [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md).

## Quantizer catalog by tier

### Tier 1 — Recommended defaults

Start new dense deployments with a Tier 1 quantizer matched to your memory budget:

| `base_quantization_type` | Bits / dim | Needs training | Lossless | Primary role and reference |
| --- | --- | --- | --- | --- |
| [`"fp32"`](fp32.md) | `32` | No | Yes | Exact 32-bit float baseline and default `precise_quantization_type` reranking store. |
| [`"fp16"`](fp16_bf16.md) | `16` | No | Near-lossless | Drop-in 2x memory reduction and compact reranking store for normalized or bounded embeddings. |
| [`"sq8"`](sq.md) | `8` | Yes | No | Per-dimension 8-bit scalar quantization (~4x compression) for general unrotated float vectors. |
| [`"sq8_uniform"`](sq_uniform.md) | `8` | Yes | No | Global-range 8-bit scalar quantization with integer-domain SIMD dot products for normalized or rotated vectors. |
| [`"rabitq"`](rabitq.md) | `1` or [`x+y`](rabitq_split.md) | Yes | No | 1-bit binary compression (32x code reduction) or [`x+y` split](rabitq_split.md) filter-plus-supplement search. |

### Tier 2 — Specialized quantizers

Choose a Tier 2 quantizer when wide dynamic ranges, 4-bit scalar budgets, subspace codebooks, variance segmentation, or preprocessing transforms fit better than Tier 1 defaults:

| `base_quantization_type` | Bits / dim | Needs training | When to choose over Tier 1 |
| --- | --- | --- | --- |
| [`"bf16"`](fp16_bf16.md) | `16` | No | Unnormalized features whose magnitudes exceed the `fp16` range (`±6.55e4`) and need full `fp32` exponent width. |
| [`"sq4_uniform"`](sq_uniform.md) | `4` | Yes | Tight-RAM graph traversal (~8x compression) with `sq4_uniform_trunc_rate` outlier clipping and precise reranking. |
| [`"pq"`](pq.md) | `8 * pq_dim / dim` | Yes | Subspace codebook compression when memory budget sits below 4 bits per dimension. |
| [`"pqfs"`](pqfs.md) | `4 * pq_dim / dim` | Yes | 4-bit SIMD-transposed Product Quantization (FastScan) for high-throughput coarse scans. |
| [`"saq"`](saq.md) | `1–8` (`saq_avg_bits`) | Yes | PCA plus variance-aware segmented coordinate-adjustment quantization for high-recall 2–8 bit budgets. |
| [`"tq"`](quantization_transform.md) | Depends on chain | Depends on chain | Prepend `pca`, `rom`, `fht`, or `mrle` transforms before a terminal quantizer (`tq_chain`). |

### Tier 3 — Experimental and legacy variants

Tier 3 covers experimental low-bit variants and specialized fused storage layouts. Do not enable these for standard production workloads without dataset-specific validation:

| Variant or knob | Marker | Supported indexes | Role and guidance |
| --- | --- | --- | --- |
| [`"sq4"`](sq.md#experimental-and-legacy-variants-tier-3) | `[Experimental]` | `hgraph`, `ivf`, `lazy_hgraph`, `pyramid`, `brute_force` | Per-dimension 4-bit scalar quantizer without outlier clipping; prefer Tier 2 [`"sq4_uniform"`](sq_uniform.md) with reorder. |
| [`"sq8_local"` / `"sq4_local"`](sq.md#local-sq4--sq8-float32-l2-ip-and-cosine) | `[Experimental]` | `hgraph`, `lazy_hgraph`, `pyramid`, `brute_force` (`float32`) | Training-free per-vector `[min, max]` scalar codes for direct storage or compact lossy reranking. |
| [`rabitq_fused_*`](rabitq_split.md#experimental-and-legacy-variants-tier-3) | `[Experimental]` | `hgraph`, `pyramid` (`l2`, `ip`) | Fuses graph adjacency and `x+y` split RaBitQ codes (`rabitq_fused_datacell`, `rabitq_fused_layout`, `rabitq_fused_train_type`). |

Two additional internal encodings are bound automatically to specific data representations rather than selected as general dense compression modes:

- `"int8"` is selected automatically when `dtype: "int8"` on [HGraph](../indexes/hgraph.md), or passed as `quantization_type` / `base_quantization_type` on [SIMQ](../indexes/simq.md) and [WARP](../indexes/warp.md).
- `"binary"` is selected automatically when `dtype: "binary"` on [HGraph](../indexes/hgraph.md) or [BruteForce](../indexes/brute_force.md). It stores the packed bits unchanged and supports `"hamming"` only; the other quantizers are rejected for [binary vectors](../scenarios/binary_vector_search.md).
- `"sparse"` and `"sparse_fp16"` back posting lists inside [SINDI_V2](../indexes/sindi_v2.md) and legacy [SINDI](../indexes/sindi.md).

## Choosing a quantizer

1. **Exact distances or high-precision reranking store:** use [`fp32`](fp32.md).
2. **2x memory cut with no training step and minimal recall loss:** use [`fp16`](fp16_bf16.md) for normalized or bounded embeddings, or [`bf16`](fp16_bf16.md) for wide-range unnormalized features.
3. **4x memory cut (`1` byte/dim) for general dense search:** use [`sq8`](sq.md) on raw heterogeneous features, or [`sq8_uniform`](sq_uniform.md) on `cosine`-normalized or rotated vectors for faster integer SIMD kernels. Pair with `use_reorder: true` and `precise_quantization_type: "fp16"` or `"fp32"` when top-k recall must match `fp32`.
4. **8x memory cut (`0.5` bytes/dim):** use [`sq4_uniform`](sq_uniform.md) (or [`saq`](saq.md) with `saq_avg_bits: 4`) paired with `use_reorder: true`.
5. **Sub-byte codebook or 1-bit compression (`<= 0.5` bytes/dim):** use [`pqfs`](pqfs.md) / [`pq`](pq.md) for subspace codebooks, 1-bit [`rabitq`](rabitq.md) (`rabitq_use_fht: true`) with an `fp16`/`fp32` reorder store, or [`rabitq` `x+y` split](rabitq_split.md) (such as `3+5` or `2+6`) to avoid storing a separate float copy.

## Training and metric compatibility

Quantizers marked **Yes** under **Needs training** advertise `NEED_TRAIN`. Calling `Build` trains the quantizer automatically on the input batch; if you populate an empty index incrementally via `Add`, call `Train` first. On [HGraph](../indexes/hgraph.md) and [Pyramid](../indexes/pyramid.md), training samples the input vectors directly; on residual [IVF](../indexes/ivf.md), centroids are trained first and residuals are passed to the base quantizer. See [Build vs. Train and Add](../scenarios/index_lifecycle.md#build-and-train).

All Tier 1 and Tier 2 quantizers support `"l2"`, `"ip"`, and `"cosine"`:

- Under `"cosine"`, VSAG normalizes input and query vectors to unit length before quantization, so original vector magnitudes are not preserved unless `store_raw_vector: true` is configured on supported indexes.
- [`rabitq`](rabitq.md) and [`sq8_uniform`](sq_uniform.md) reach highest accuracy when coordinate variance is balanced across dimensions — enable `rabitq_use_fht: true` on RaBitQ or wrap the quantizer in a [`tq`](quantization_transform.md) rotation chain such as `"rom, sq8_uniform"`.

## Parameter exposure by index

Dense indexes expose quantizer selection and tuning keys directly inside `index_param`:

| Index | Exposed quantization keys in `index_param` |
| --- | --- |
| [HGraph](../indexes/hgraph.md), [LazyHGraph](../indexes/lazy_hgraph.md) (`hgraph` sub-object) | `base_quantization_type`, `precise_quantization_type`, `use_reorder`, `sq4_uniform_trunc_rate`, `base_pq_dim`, `rabitq_pca_dim`, `rabitq_bits_per_dim_query`, `rabitq_bits_per_dim_base`, `rabitq_bits_per_dim_precise`, `rabitq_error_rate`, `rabitq_use_fht`, `fast_encode_rabitq`, `fast_encode_rabitq_rounds`, `saq_avg_bits`, `saq_segment_count`, `saq_random_rotation`, `tq_chain`, `mrle_dim`, plus Tier 3 `rabitq_fused_*` |
| [IVF](../indexes/ivf.md) | `base_quantization_type`, `precise_quantization_type`, `use_reorder`, `base_pq_dim`, `rabitq_pca_dim`, `rabitq_bits_per_dim_query`, `rabitq_bits_per_dim_base`, `rabitq_bits_per_dim_precise`, `rabitq_version`, `rabitq_error_rate`, `rabitq_use_fht`, `fast_encode_rabitq`, `fast_encode_rabitq_rounds`, `saq_avg_bits`, `saq_segment_count`, `saq_random_rotation` |
| [Pyramid](../indexes/pyramid.md) | `base_quantization_type`, `precise_quantization_type`, `use_reorder`, `base_pq_dim`, `rabitq_pca_dim`, `rabitq_bits_per_dim_query`, `rabitq_bits_per_dim_base`, `rabitq_bits_per_dim_precise`, `rabitq_error_rate`, `rabitq_use_fht`, `fast_encode_rabitq`, `fast_encode_rabitq_rounds`, `saq_avg_bits`, `saq_segment_count`, `saq_random_rotation`, `tq_chain`, `mrle_dim`, plus Tier 3 `rabitq_fused_*` |
| [BruteForce](../indexes/brute_force.md) | `base_quantization_type`, `precise_quantization_type`, `base_pq_dim` (other quantizers run with their built-in parameter defaults) |
| [SIMQ](../indexes/simq.md), [WARP](../indexes/warp.md) | SIMQ: `quantization_type` (`fp32`, `fp16`, `bf16`, `sq8_uniform`, `int8`) and `rerank_quantization_type` (`fp32`, `rabitq_split`); WARP: `base_quantization_type` (`fp32`, `fp16`, `bf16`, `sq8_uniform`, `int8`) |

## Pages in this section

- **Tier 1 (Core):** [FP32](fp32.md) · [Half-Precision (FP16 / BF16)](fp16_bf16.md) · [Scalar Quantization (SQ8)](sq.md) · [Scalar Uniform (SQ8 / SQ4 Uniform)](sq_uniform.md) · [RaBitQ](rabitq.md) · [RaBitQ x+y Split](rabitq_split.md)
- **Tier 2 (Specialized):** [Product Quantization (PQ)](pq.md) · [PQ FastScan (PQFS)](pqfs.md) · [SAQ](saq.md) · [Transform Quantizer (TQ)](quantization_transform.md)
