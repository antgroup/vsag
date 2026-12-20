<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp, python
-->

# Adaptive Neighbor Pruning (Experimental)

Adaptive neighbor pruning is an `[Experimental]` build-time edge-selection policy for `graph_type: "nsw"` bottom-layer construction in [HGraph](hgraph.md#experimental-adaptive-pruning) and [Pyramid](pyramid.md#experimental-adaptive-nsw-pruning). Instead of applying one fixed relative-neighborhood threshold `alpha` to every node, it relaxes or tightens `alpha` per node based on first-pass accept and reject counts during `Build` and `Add`, with zero runtime overhead during search.

> [!NOTE]
> **`[Experimental]` (Tier 3)** — Leave `adaptive_pruning: false` for standard deployments. Enable it only when benchmarking L2 graph degree utilization and recall–QPS curves on your target dataset.

| Capability | Value |
| --- | --- |
| Host index factories | `"hgraph"` (`graph_type: "nsw"`) and `"pyramid"` (NSW bottom graphs) |
| Tier / Status | Tier 3 — `[Experimental]` |
| Supported `metric_type` | `l2` only (`ip` and `cosine` are rejected) |
| Execution phase | `Build` and `Add` only (no query-time overhead or parameters) |
| Incompatible build paths | `graph_type: "odescent"`, imported build caches, and `adaptive_pruning_apply_to_upper: true` |
| Snapshot compatibility | Reloading requires identical `adaptive_pruning*` flags and baseline `alpha` |

## When to choose

- **Evaluate adaptive neighbor pruning** on L2 NSW graphs when a single global `alpha` leaves sparse boundary nodes under-connected while allowing dense cluster hubs to saturate `max_degree` too loosely.
- **Keep default fixed `alpha` (`adaptive_pruning: false`)** for `ip` or `cosine` metrics, `odescent` batch builds, build-cache imports, or write-heavy pipelines sensitive to extra `Build`/`Add` pruning passes.
- **Note on PiPNN**: `graph_type: "pipnn"` uses its own separate `pipnn_adaptive_pruning` and `pipnn_adaptive_pruning_adjust_step` parameters; see [HGraph PiPNN parameters](hgraph.md#pipnn-batch-graph-construction).

## Quick start

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t dim = 64;
    constexpr int64_t num_vectors = 200;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.2F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 200,
            "alpha": 1.06,
            "adaptive_pruning": true,
            "adaptive_pruning_adjust_step": 0.06,
            "adaptive_pruning_apply_to_reverse": false
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(num_vectors)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    index->Build(base).value();

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/5, R"({"hgraph": {"ef_search": 64}})").value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

## Build parameters

All adaptive pruning keys are flat fields under `index_param` (the legacy nested object schema and removed `fill_rejected` key are rejected):

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `adaptive_pruning` | bool | `false` | Enable multi-pass L2 adaptive neighbor selection for NSW bottom-layer forward edges. |
| `adaptive_pruning_adjust_step` | float | `0.06` | `alpha` adjustment step `delta` (`>= 0`, requiring finite `alpha + 3 * delta` and `alpha - 2 * delta > 0`). |
| `adaptive_pruning_apply_to_reverse` | bool | `false` | Also apply adaptive selection when full bottom-layer reverse neighbor lists overflow. |
| `adaptive_pruning_apply_to_upper` | bool | `false` | Reserved upper-layer flag; setting `true` fails parameter validation. |

In [Pyramid](pyramid.md#experimental-adaptive-nsw-pruning), one global `adaptive_pruning*` policy applies to every path node's NSW bottom graph (including promoted flat nodes, `single_layer` roots, and the bottom layer of `multi_layer` roots) using each hierarchy's effective `alpha`, while upper routing layers keep fixed `alpha`.

## How the multi-pass schedule works

### Pairwise L2 pruning rule

Let `u` be the center node, `c` a candidate, `s` an already accepted neighbor, and `K` the target bottom-layer degree (`max_degree`). Using squared L2 distances from the active build quantizer, candidate `c` is rejected whenever any accepted neighbor `s` satisfies:

$$
\alpha \, d(s, c) < d(u, c)
$$

Strict inequality means equality does **not** reject `c`. Before scanning, candidates are sorted by `(distance, internal_id)`, self-edges are stripped, and duplicate internal IDs keep their closest entry.

### Two-sided `alpha` adjustment schedule

Let `alpha0` be the baseline `alpha` and `delta` be `adaptive_pruning_adjust_step`:

1. **First pass (`alpha0`)**: scan normalized candidates in order until `K` neighbors are accepted into list `A` or input ends, recording rejected candidates in list `B` (unscanned tail entries are not counted in `|B|`). If `delta == 0`, return `A` immediately without backfilling.
2. **Relaxation branch (`0 < |A| < K`)**: keep `A` and rescan only `B` once at a relaxed threshold to recover sparse degree without unconditional backfilling:

| Under-fill ratio `K / \|A\|` | Second-pass relaxed `alpha` |
| --- | --- |
| `<= 1.5` | `alpha0 + delta` |
| `> 1.5` and `<= 3.0` | `alpha0 + 2 * delta` |
| `> 3.0` | `alpha0 + 3 * delta` |

3. **Tightening branch (`|A| == K`)**: pick a stricter threshold from the first-pass reject ratio `|B| / K`:

| Reject ratio `\|B\| / K` | Second-pass tightened `alpha` |
| --- | --- |
| `>= 5.0` | `alpha0` (keep `A` as-is; skip rescan) |
| `>= 2.5` and `< 5.0` | `alpha0 - delta` |
| `< 2.5` | `alpha0 - 2 * delta` |

When tightened below `alpha0`, clear `A` and rescan the **entire normalized candidate list** (including the previously unscanned tail). If fewer than `K` neighbors survive the tightened pass, keep them and rescan the new rejects once at `alpha0`.

### Worked 2-D L2 example

With center `u = (0, 0)`, candidates `a = (1, 0)`, `b = (0.5, 1)`, `c = (-2, 0)`, target `K = 2`, `alpha0 = 1.06`, and `delta = 0.06`:

- Pass 1 (`alpha = 1.06`) accepts `a` and `b` (`d(a, b) = d(u, b) = 1.25`) and stops before `c` with `|B| = 0`.
- Because `|A| == K` and `|B| / K = 0 < 2.5`, pass 2 tightens `alpha` to `1.06 - 2 * 0.06 = 0.94` and rescans `[a, b, c]`: `a` is accepted, `b` is rejected (`0.94 * 1.25 < 1.25`), and `c` is accepted (`0.94 * 9 >= 4`), yielding better angular diversity `[a, c]`.

## Constraints and references

- **Build cost vs recall–QPS curve**: extra `O(C * K)` pruning scans increase `Build` and `Add` CPU time (especially with `adaptive_pruning_apply_to_reverse: true`, which re-prunes full reverse lists under each neighbor's lock). Compare full recall–QPS curves rather than assuming identical latency at a fixed `ef_search`.
- **Snapshot reload rules**: serialized snapshots record the pruning policy; reloading requires matching `adaptive_pruning`, `alpha`, `adaptive_pruning_adjust_step`, and `adaptive_pruning_apply_to_reverse` values.
- **Related literature**: the count-based two-sided schedule adapts per-node degree feedback related to [Descartes](https://github.com/01-ai/Descartes), [HNSW Algorithm 4](https://arxiv.org/pdf/1603.09320), [Vamana](https://intel.github.io/ScalableVectorSearch/advanced/graph_search.html), [SymphonyQG §3.2.2](https://arxiv.org/html/2411.12229v1#S3.SS2.SSS2), and [Alpha-CNG §4.2](https://arxiv.org/html/2510.05975v1#S4.SS2).
