<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python, c, typescript
-->

# Indexes

VSAG provides a unified `Factory::CreateIndex` / `pyvsag.Index` builder API across dense single-vector, sparse term-weight, multi-vector MaxSim, and path-partitioned index structures. Every index shares common lifecycle operations (`Build`, `Add`, `KnnSearch`, `RangeSearch`, `Serialize`, `Deserialize`) while trading off memory footprint, update cost, and query traversal pattern.

![VSAG index matrix](../figures/indexes/index-matrix.svg)

For step-by-step workload matching, quantization memory sizing, and filter selectivity routing, start with the [Index and Quantizer Selection Guide](../tuning/selection_guide.md).

## Index catalog by tier

### Tier 1 — Recommended defaults

Start every new deployment with a Tier 1 index matched to your vector representation:

| Index | Factory name | Supported `dtype` & `metric_type` | Bindings | Primary workload |
| --- | --- | --- | --- | --- |
| [HGraph](hgraph.md) | `"hgraph"` | `float32`, `float16`, `bfloat16`, `int8`; `l2`, `ip`, `cosine` | C++, Python, C, Node.js | General-purpose dense proximity graph with quantized traversal, precise reranking, and online `Add` / `Remove`. |
| [IVF](ivf.md) | `"ivf"` | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | C++, Python, C, Node.js | Centroid-partitioned inverted lists for high-throughput batch scans and tight-RAM corpora at 100M+ scale. |
| [SINDI_V2](sindi_v2.md) | `"sindi_v2"` | `sparse`; `ip` (`1 - inner_product`) | C++, Python, C | Term-first sparse inverted index for BM25 and learned sparse vectors across memory and disk I/O. |
| [SIMQ](simq.md) | `"simq"` | `float32`, `float16`; `ip` (MaxSim) | C++ | Two-stage representative-graph token routing plus MaxSim document reranking for ColBERT-style multi-vector sets. |

### Tier 2 — Specialized indexes

Choose a Tier 2 index when table growth thresholds, hierarchical path prefixes, or exact exhaustive baselines fit better than Tier 1 defaults:

| Index | Factory name | Supported `dtype` & `metric_type` | Bindings | When to choose over Tier 1 |
| --- | --- | --- | --- | --- |
| [LazyHGraph](lazy_hgraph.md) | `"lazy_hgraph"` | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | C++, Python, C, Node.js | Tiny collections that serve exact flat scans initially and convert in place to HGraph at `transition_threshold`. |
| [Pyramid](pyramid.md) | `"pyramid"` | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | C++ | Multi-tenant or catalog workloads where every query scopes strictly to `/` hierarchical path prefixes (`Dataset::Paths`). |
| [BruteForce](brute_force.md) | `"brute_force"` | `float32`, `float16`, `bfloat16`; `l2`, `ip`, `cosine` | C++, Python, C, Node.js | Exhaustive linear scan for recall ground-truth generation or small tables (up to tens of thousands of vectors). |
| [WARP](warp.md) | `"warp"` | `float32`, `float16`; `ip`, `l2` (MaxSim) | C++ | Exhaustive parallel MaxSim baseline for small multi-vector collections and exact recall evaluation against SIMQ. |

Note on binding input types: C++ and the [C API](../guide/c_api.md) accept all dense (`float32`, `float16`, `bfloat16`, `int8`) and CSR `sparse` inputs; [Python (`pyvsag`)](../guide/pyvsag.md) accepts dense `float32`, `float16`, `bfloat16`, and CSR `sparse`; and [Node.js / TypeScript (`vsag`)](../api/typescript.md) accepts dense `float32` (`Float32Array`). Multi-vector datasets (`simq`, `warp`) and `Dataset::Paths` (`pyramid`) are C++-only.

### Tier 3 — Legacy and experimental

Tier 3 covers legacy snapshot compatibility and opt-in experimental algorithms or companions. Do not select these for standard production workloads unless matching an existing snapshot format or running targeted benchmarks:

| Page | Marker | Applies to | Role and migration guidance |
| --- | --- | --- | --- |
| [SINDI (Legacy)](sindi.md) | `[Legacy]` | `"sindi"` | Window-first in-memory sparse index retained for existing snapshots; use [SINDI_V2](sindi_v2.md) (`"sindi_v2"`) for all new sparse indexes. |
| [Adaptive Neighbor Pruning](adaptive_pruning.md) | `[Experimental]` | `"hgraph"`, `"pyramid"` | Multi-pass L2 neighbor selection schedule (`adaptive_pruning: true`) on NSW bottom-layer graphs. |
| [HGraph MCI Companion](hgraph_mci_companion.md) | `[Experimental]` | `"hgraph"` | Maximal Clique Index companion (`use_mci: true`) accelerating highly selective ID-filtered KNN queries. |
| [Graph Enhancement](enhance_graph.md) | `[Experimental]` | `"hgraph"` | Query-driven `Feedback` and `Pretrain` conjugate-graph edges (`use_conjugate_graph: true`) for hard neighborhoods. |
| [RPT Partitioning](rpt_partition.md) | `[Experimental]` | `include/vsag/utils.h` | Standalone Random Projection Tree partitioning helper (`vsag::rpt_partition`) for external vector bucketing. |

## Parameter conventions

Every index creation call takes a single JSON object containing top-level dataset descriptors and an `index_param` sub-object:

| Top-level field | Type | Requirement and values |
| --- | --- | --- |
| `dtype` | string | Required: `"float32"`, `"float16"`, `"bfloat16"`, `"int8"`, or `"sparse"` (`"sparse"` is for `sindi_v2` and legacy `sindi`). |
| `metric_type` | string | Required: `"l2"`, `"ip"`, or `"cosine"` (`sindi_v2`, `sindi`, and `simq` accept `"ip"` only; `warp` accepts `"ip"` or `"l2"`). |
| `dim` | int | Positive vector or token dimension; required except when `dtype: "sparse"` (defaults to `4096`). |
| `repr` | string | Optional layout hint (`"dense"`, `"sparse"`, or `"multi_vector"`); must be `"sparse"` if supplied with `dtype: "sparse"`. |
| `extra_info_size` | int | Optional fixed byte width (`0` by default) for per-vector binary metadata on supported indexes; see [Extra Info](../advanced/extra_info.md). |

At query time, pass runtime knobs inside a JSON object keyed by the index family (such as `{"hgraph": {"ef_search": 100}}`, `{"ivf": {"scan_buckets_count": 32}}`, `{"sindi_v2": {"n_candidate": 100}}`, or `{"simq": {"coarse_k": 50, "rerank_k": 500}}`). Notice that `lazy_hgraph` accepts `"hgraph"` across both its flat and graph phases, while `brute_force` and `warp` accept root-level search keys (such as `{"parallelism": 4}`) or a `"brute_force"` sub-object. An optional root-level `"threshold"` float (sibling of the index search key) filters out `KnnSearch` hits whose final distance exceeds that upper bound.

See [Core Concepts](../guide/core_concepts.md), [Quantization](../quantization/), and [Index Parameters](../resources/index_parameters.md) for cross-index parameter details.

For `async_io` storage, see [Async write durability](../scenarios/disk_search.md#async-write-durability) for synchronization points and delayed write errors.
