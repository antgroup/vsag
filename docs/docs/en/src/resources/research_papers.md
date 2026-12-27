<!-- vsag-doc
tier: 3
category: project
status: specialized
-->

# Research Papers

This page summarizes academic papers behind algorithms integrated into VSAG and points to the corresponding index or feature pages.

## 1. Effective and General Distance Computation for Approximate Nearest Neighbor Search [[ICDE'25]](https://arxiv.org/abs/2404.16322)

Distance computation dominates approximate K-nearest-neighbor (AKNN) runtime in high-dimensional spaces. Earlier projection methods such as ADSampling couple both distance estimation and error correction to random projections, limiting accuracy and generality across distributions.

This paper replaces random projections with data-aware orthogonal projections and decouples error correction into a separate data-driven step. Across real-world benchmarks, the method runs 1.6x–2.1x faster than ADSampling at higher recall.

> Integrated into VSAG as BSA progressive reranking to cut high-precision vector reads on disk-backed indexes; see [Disk-Backed and Low-Memory Search](../scenarios/disk_search.md).

## 2. VSAG: An Optimized Search Framework for Graph-based Approximate Nearest Neighbor Search [[VLDB'25]](https://arxiv.org/abs/2503.17911)

Graph-based approximate nearest-neighbor search (ANNS) is often bottlenecked in production by random memory accesses, distance kernel latency, and costly index rebuilds during parameter tuning.

This paper presents the VSAG architecture deployed at Ant Group around three techniques:

- Software prefetching and cache-aligned vector layouts that reduce L3 cache misses during graph traversal.
- Online parameter tuning that selects runtime execution settings without rebuilding the graph.
- Hardware-accelerated distance kernels combining SIMD instructions, scalar quantization, and low-precision candidate filtering.

On production and public datasets, VSAG reaches up to 4x higher query throughput than HNSWlib at matched recall.

> Implemented in [HGraph](../indexes/hgraph.md) and exposed through the [`Tune`](../tuning/diagnostics.md#online-tuning) API (historically configured via `use_elp_optimizer`).

## 3. EnhanceGraph: A Continuously Enhanced Graph-based Index for High-dimensional Approximate Nearest Neighbor Search [[TKDE]](https://ieeexplore.ieee.org/document/11663430)

Static proximity graphs discard two useful signals generated over their lifecycle: edges pruned during index construction and local-optimum trajectories observed during online queries.

EnhanceGraph captures both signals in an auxiliary **conjugate graph**:

- From search logs, it records edges connecting local optima to the global nearest neighbor to escape routing traps.
- From construction logs, it retains selected pruned edges that recover missed neighbors during top-`k` expansion.

On public and industrial datasets, EnhanceGraph raises recall on hard query sets (up to 93.42% from 41.74%) without increasing search latency.

> Available in HGraph through the [`use_conjugate_graph`](../indexes/enhance_graph.md) parameter.

## 4. SINDI: an Efficient Index for Approximate Maximum Inner Product Search on Sparse Vectors [[arXiv]](https://arxiv.org/abs/2509.08395)

Sparse maximum inner product search (MIPS) powers lexical and learned sparse retrieval in RAG pipelines, where traditional inverted and graph indexes suffer from redundant identifier lookups, random raw-vector reads, and irregular memory layouts that hinder SIMD vectorization.

The Sparse Inverted Non-redundant Distance Index (SINDI) addresses these bottlenecks with three mechanisms:

- Batched SIMD inner-product accumulation that eliminates repeated document-ID lookups.
- Sequential inverted-list scanning that replaces random access to raw sparse vectors.
- Magnitude-based pruning that retains high-weight non-zero terms to raise throughput while preserving recall.

On MS MARCO at Recall@50 above 99%, SINDI achieves 4.2x–26.4x higher single-thread QPS than SEISMIC and PyANNs.

> Available in VSAG through [`sindi_v2`](../indexes/sindi_v2.md) (recommended default) and legacy [`sindi`](../indexes/sindi.md).
