<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp, python, c
-->

# Online Optimization and Diagnostics

Once an index is built or deployed, VSAG provides in-place quantization re-encoding (`Index::Tune`), static and query-driven index health diagnosis (`pyvsag analyze` and `AnalyzeIndexBySearch`), per-query missed-recall attribution (`Dataset::GetReasoning`), per-query execution counters (`Dataset::GetSearchMetrics` and `GetStatistics`), and read-only runtime introspection. Use these tools to triage recall regressions, latency spikes, and memory budgets without rebuilding graphs from scratch.

| At a glance | Summary |
| --- | --- |
| Tier / Status | Tier 2 — Specialized operational tuning and diagnostics |
| Languages | C++17+, Python 3.10+ (`pyvsag` API and `pyvsag analyze` CLI), and [C API](../guide/c_api.md) |
| Public headers | `include/vsag/index.h`, `include/vsag/dataset.h`, `include/vsag/search_metrics.h`, `include/vsag/search_request.h`, `include/vsag/index_features.h`, `include/vsag/index_detail_info.h`, `include/vsag/vsag_c_api.h` |
| Related | [Index and Quantizer Selection Guide](selection_guide.md), [Automated Tuning and Evaluation](autotune_and_eval.md), [Production Runtime Integration](runtime_integration.md) |

## Diagnostic tool selection

| Capability | Primary entry points | Index scope | When to use |
| --- | --- | --- | --- |
| [Online tuning](#online-tuning) | C++ `Index::Tune(params, disable_future_tuning)`, HGraph `"use_elp_optimizer"` | `hgraph` only | Re-encode HGraph quantization or reorder storage in place without rebuilding the graph, or auto-tune CPU prefetch strides. |
| [Index diagnosis](#index-diagnosis) | `pyvsag analyze` (`pyvsag-analyze-index`), Python `Index.get_stats()` / `Index.analyze()`, C++ `GetStats()` / `AnalyzeIndexBySearch()` | Python & CLI: `hgraph`; C++ & C API: all factory indexes | Audit graph connectivity, quantization distortion, recall on sample queries, and aggregate missed-recall causes on a built snapshot. |
| [Search reasoning](#search-reasoning) | C++ `SearchRequest::expected_labels_` + `SearchWithRequest()` -> `Dataset::GetReasoning()` | `hgraph`, `ivf`, `sindi_v2`, `sindi`, `pyramid`, `brute_force`, `warp` | Explain why specific ground-truth IDs were missed on an individual query (not visited, filtered, quantized, or evicted). |
| [Search statistics](#search-statistics) | C++ `Dataset::GetSearchMetrics()` / `GetStatistics()`, Python `*_with_statistics()`, C `vsag_search_result_statistics()` | Typed snapshot: `brute_force`; JSON counters: all indexes | Monitor per-query distance evaluations, graph hops, disk I/O counts, timeout status, and early-stop counters in production. |
| [Index introspection](#index-introspection) | C++ `GetNumElements()`, `GetMemoryUsage*()`, `EstimateMemory()`, `CheckFeature()`, `GetDataByIds()`, `GetExtraInfoByIds()`, `GetIndexDetailInfos()` | Capability-dependent (`CheckFeature`) | Query element counts, component memory breakdown, feature flags, stored vectors or extra info, and ID tables at runtime. |

For offline build/search parameter sweeps before deployment, start with [Automated Tuning and Evaluation](autotune_and_eval.md).

<a id="online-tuning"></a>

## Online tuning (Index::Tune)

[HGraph](../indexes/hgraph.md) exposes two complementary runtime optimization mechanisms that avoid repeating graph construction:

- **In-place quantization and reorder tuning (`Index::Tune`)**: re-trains and re-encodes `base_quantization_type`, `use_reorder`, `precise_quantization_type`, and `reorder_source` on an already built HGraph (`examples/cpp/318_feature_tune.cpp`), swapping the new vector stores atomically under an exclusive lock so concurrent read-only searches never observe partial state. Pair `Tune` with representative traffic samples evaluated through `KnnSearch` or `AnalyzeIndexBySearch` to compare recall and latency across quantizers on the same graph.
- **Automatic prefetch stride optimization (`"use_elp_optimizer": true`)**: historically called the ELP Optimizer. Setting `"use_elp_optimizer": true` in HGraph `index_param` runs internal probe searches automatically at the end of `Build()` and after `Deserialize` / `Index::Load` to select CPU code-prefetch strides (`prefetch_stride_code`) for the host hardware.

### Prerequisites, freezing, and persistence

- **Complete lossless source required**: `Index::Tune` can rebuild vector codes only when a lossless source covers every active internal ID — either `"store_raw_vector": true` configured at creation, or an existing `"fp32"` base or precise code store.
- **Freezing with `disable_future_tuning`**: the second argument `disable_future_tuning` defaults to `false`, keeping raw vectors available for further `Tune` trials. Passing `disable_future_tuning = true` clears `vsag::SUPPORT_TUNE` and releases the separate raw-vector buffer (unless required by the target quantizer) to reclaim memory before serving.
- **Snapshot persistence**: tuned quantization and reorder settings persist across `Serialize` / `Deserialize` and `SerializeStreaming` / `Index::Load`. When restoring via `Deserialize` into a pre-created empty `Index`, pass the tuned build parameters to `Factory::CreateIndex`.
- **Incomplete `Add` slots block `Tune` and `Merge`**: if an earlier `Add()` failed mid-write and left any reserved internal ID without complete raw or FP32 vector data, `Tune()` returns `false` without mutating the index, and `Merge()` rejects the index with `INVALID_ARGUMENT`. Unfinished-slot tracking persists across serialization and later `Add()` calls never reuse missing slots; rebuild an incomplete index from original source data before tuning or merging.
- **Unsupported states**: `Tune()` returns `false` after `SetImmutable()` or after `disable_future_tuning = true`, and returns `UNSUPPORTED_INDEX_OPERATION` on non-HGraph indexes and `rabitq_fused_datacell` HGraph.

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kRows = 256, kDim = 32;
    const char* kPath = "/tmp/vsag_doc_tuned_hgraph.index";
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.2F);
    for (int64_t i = 0; i < kRows; ++i) { ids[i] = i; vecs[i * kDim] = static_cast<float>(i) * 0.01F; }

    const char* initial_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"max_degree": 16, "ef_construction": 100, "store_raw_vector": true,
                        "use_elp_optimizer": true, "base_quantization_type": "sq4"}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", initial_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    if (!index->Build(base)) return 1;

    // Re-encode to sq8 + fp16 reorder in place, then freeze to drop the separate raw copy.
    const char* tuned_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"max_degree": 16, "ef_construction": 100, "base_quantization_type": "sq8",
                        "use_reorder": true, "precise_quantization_type": "fp16"}
    })";
    auto tuned = index->Tune(tuned_params, /*disable_future_tuning=*/true);
    if (!tuned || !tuned.value()) return 1;

    { std::ofstream out(kPath, std::ios::binary); if (!index->Serialize(out)) return 1; }
    auto restored = vsag::Factory::CreateIndex("hgraph", tuned_params).value();
    { std::ifstream in(kPath, std::ios::binary); if (!restored->Deserialize(in)) return 1; }
    std::remove(kPath);
    return restored->GetNumElements() == kRows ? 0 : 1;
}
```

<a id="index-diagnosis"></a>

## Index diagnosis (pyvsag-analyze-index)

Index diagnosis inspects a built or serialized index without rebuilding it, combining static structure checks (`GetStats`) with query-driven recall, latency, quantization distortion, and missed-recall attribution (`AnalyzeIndexBySearch`).

<a id="command-line-pip"></a>

### HGraph CLI workflow (pyvsag analyze)

Installing `pyvsag` provides `pyvsag analyze` (also runnable as `python -m pyvsag analyze`) alongside the backward-compatible `pyvsag-analyze-index` command (`python -m pyvsag.analyze`). Both commands diagnose **footer-serialized HGraph indexes only**: non-HGraph files exit with status `1` before loading, and HGraph snapshots that combine file-backed `store_raw_vector` (`buffer_io` or `mmap_io`) with `fp32` base or precise codes cannot be reopened in memory.

```bash
pip install pyvsag

# Static graph and quantization health report (JSON when stdout is piped; text on a TTY)
pyvsag analyze hgraph.index > report.json

# Query analysis with exact base vectors, missed-recall attribution (default on), and Markdown output
pyvsag analyze hgraph.index -q queries.fvecs -b base.bin --ef 200 -k 10 -o report.md

# Save generated ground truth once, then reuse it and render a Chinese HTML report
pyvsag analyze hgraph.index -q queries.bin -b base.bin -k 10 --save-gt gt.bin > /dev/null
pyvsag analyze hgraph.index -q queries.bin -g gt.bin -k 10 --lang zh -o report.html
```

Native VSAG logs are routed to `stderr`, so piping `stdout` into `jq` is safe. Operational failures exit with status `1`; invalid CLI arguments or unsupported `VSAG_REPORT_LANG` values exit with status `2`.

| Option | Aliases | Purpose |
| --- | --- | --- |
| `INDEX` / `--index-path` | `-i`, `--index_path` | Path to the serialized HGraph file (pass positional `INDEX` or `-i`, not both). |
| `--build-parameter` | `-bp`, `--build_parameter` | Fallback build JSON for legacy files without complete footer metadata (disk I/O paths are ignored). |
| `--query-path` | `-q`*, `-qp`, `--query` | Dense query dataset path; omitting it runs static analysis only. (*In `pyvsag-analyze-index`, `-q` means `--quiet`.) |
| `--query-data-type` | `--query_data_type` | `auto` (default), `dense` (`uint32 rows, uint32 dim, values...`), `npy`, `fvecs`, `bvecs`, or `ivecs`. |
| `--base-path` | `-b`, `--base` | Exact `float32` base dataset used to compute exact ground truth (requires `--query-path`). |
| `--groundtruth-path` | `-g`, `--gt`, `--groundtruth` | Precomputed `.dev.gt` file (`uint32 rows, uint32 k, int32 ids, float32 distances`); sliced with `--max-queries`. |
| `--save-groundtruth-path` | `--save-gt` | Atomically saves generated ground truth; mutually exclusive with `--groundtruth-path`. |
| `--search-parameter` / `--ef N` | `-sp` | Search parameter JSON, or `--ef N` shorthand for `'{"hgraph":{"ef_search":N}}'` (mutually exclusive). |
| `--topk` / `--max-queries` | `-k` | Neighbors per query (default `10` in `pyvsag analyze`, `100` in `pyvsag-analyze-index`) and query sample limit `N`. |
| `--missed-recall` / `--no-missed` | `-m`, `--missed` | Per-query missed-recall attribution (default on with queries in `pyvsag analyze`; opt-in via `-m` in `pyvsag-analyze-index`). |
| `--missed-recall-max-queries` / `--missed-recall-max-details` | underscore forms | Attribution caps: max attributed queries (default `100`) and max sample rows kept (default `20`). |
| `--format` / `--output` | `-f`, `-o` | `text`, `json`, `markdown`, or `html`. Inferred from `-o` extension, `text` on TTY, or `json` when piped (`json` in legacy CLI). |
| `--lang` / `--quiet` | `-q` (legacy) | Report prose language (`en` or `zh`, fallback `VSAG_REPORT_LANG`; metric keys/codes stay English) and native logger toggle. |

### Python diagnosis and health reports

[Python `pyvsag`](../guide/pyvsag.md) exposes the same HGraph diagnosis pipeline programmatically, plus `pyvsag.analyze.inspect_file` for reading footer metadata from any serialized index type:

| Python API | Returns | Behavior |
| --- | --- | --- |
| `pyvsag.analyze.inspect_file(path)` | `dict` | Reads footer metadata (`index_name`, `dim`, `data_type`, `metric_type`, `build_params`, `vsag_version`) without loading vectors. |
| `pyvsag.Index.from_file(path, build_parameter=None)` | `Index` | Reopens a saved HGraph snapshot in memory using embedded metadata (`RuntimeError` on non-HGraph files). |
| `index.supports(feature)` | `bool` | Checks lowercase feature names (`"get_stats"`, `"analyze_index_by_search"`, `"knn_search"`); diagnosis names return `False` outside HGraph. |
| `index.get_stats()` | `dict` | Static HGraph metrics (`total_count`, `deleted_count`, `connect_components`, `average_degree`, `recall_base`, `quantization_*`, `build_cache_hit_rate`). |
| `index.analyze(queries, k, parameters=None, *, groundtruth=None, base=None, save_groundtruth=None, filter=None, missed_recall=None)` | `dict` | Runs query analysis (`recall_query`, `time_cost_query`, `quantization_*_query`) and optional `missed_recall` attribution (`filter` must be `None`). |
| `pyvsag.analyze.build_report(...)` & `render_report(report, fmt)` | `Report` / `str` | Evaluates health rules (`Thresholds`, `RULES_VERSION = 2`) in `"en"` or `"zh"` and deterministically renders `"text"`, `"markdown"`, `"html"`, or `"json"`. |

```python
import pyvsag
from pyvsag.analyze import Thresholds, build_report, inspect_file, render_report

meta = inspect_file("hgraph.index")
index = pyvsag.Index.from_file("hgraph.index")

stats = index.get_stats()
analysis = index.analyze(
    queries, k=10, parameters={"hgraph": {"ef_search": 128}},
    base=base_vectors,
    missed_recall={"max_queries": 50, "max_details": 10},
)
report = build_report(
    stats=stats,
    analysis=analysis,
    index=meta,
    missed_recall=analysis.get("missed_recall"),
    thresholds=Thresholds(low_recall_warning=0.95),
    lang="en",
)
print(render_report(report, "markdown"))
```

When `missed_recall` is enabled on HGraph, the analyzer replays each sampled query plus a non-reordered candidate-pool probe (`max(ef_search, topk)`), classifying every live, unfiltered missed reference neighbor into five structural buckets under `missed_recall.summary`:

| `missed_recall` cause | Meaning | Recommended tuning action |
| --- | --- | --- |
| `never_reached` | Bottom-layer graph traversal never visited the target node. | Increase `ef_search`; inspect `connect_components`, `average_degree`, and `proximity_recall_neighbor`, or rebuild with higher `max_degree`. |
| `evicted_from_candidates` | Visited during traversal, but absent from the final `max(ef_search, topk)` candidate pool. | Increase `ef_search`; if `quantization.contributor_count > 0`, switch `base_quantization_type` to a higher-precision code. |
| `lost_in_reorder` | Survived the coarse candidate pool, but precise reranking placed it outside `topk`. | Raise `ef_search` / reorder pool `factor`, or upgrade `precise_quantization_type` to `"fp32"`. |
| `topk_cut` | Survived the candidate pool with no reorder active, but coarse distance ranked it below `topk`. | Enable `use_reorder: true` with `fp16`/`fp32` precise codes, or raise `topk` when search codes are already lossless. |
| `unknown` | Route lacks full attribution replay (for example fused RaBitQ, parallel search, `early_stop`, threshold, or MCI). | Inspect `missed_recall.samples` and run single-query [Search reasoning](#search-reasoning). |

`build_report` evaluates a versioned health-rule registry (`RULES_VERSION = 2`) and supports partial overrides via `Thresholds`:

| Rule family | Finding codes | Default `Thresholds` | What triggers a finding |
| --- | --- | --- | --- |
| Graph topology | `empty-index`, `hgraph-components`, `isolated-nodes`, `low-average-degree` | `min_max_component_ratio` = 0.99, `isolated_degree_ratio_warning` = 0.05, `average_degree_warning` = 4.0 | Empty index (`INFO`), fragmented largest component, excess out-degree-0 nodes, or low mean degree (`WARNING`). |
| Recall quality | `low-recall-base`, `low-recall-query`, `approximate-reference` | `low_recall_warning` = 0.90, `low_recall_critical` = 0.70 | Base self-recall (`CRITICAL` below `0.70`, `WARNING` below `0.90`), low query recall (`WARNING`), or lossy recall reference (`INFO`). |
| Quantization | `quantization-bias`, `quantization-inversion` | `quantization_bias_warning` = 0.10, `quantization_inversion_warning` = 0.05 | Distance drift or neighbor-pair rank inversions exceeding warning thresholds on static or query metrics. |
| Data hygiene & skips | `deleted-ratio`, `duplicate-ratio`, `skipped-analysis:<key>` | `deleted_ratio_warning` = 0.20, `duplicate_ratio_info` = 0.10 | High delete-tombstone share (`WARNING`), high duplicate-vector ratio (`INFO`), or skipped `_analysis.skipped` metrics (`INFO`). |
| Dominant missed recall | `missed-recall-never-reached`, `missed-recall-evicted-from-candidates`, `missed-recall-lost-in-reorder`, `missed-recall-topk-cut`, `missed-recall-unknown` | `missed_recall_dominant_share` = 0.30, `missed_recall_min_misses` = 10 | Any cause accounting for `>= 30%` of at least `10` total misses (`WARNING`, downgraded to `INFO` on `approximate` references or `unknown`). |

### C++ and C API analysis

In C++ (`include/vsag/index.h`), `Index::GetStats()` and `Index::AnalyzeIndexBySearch(const SearchRequest&)` are available on all factory-registered indexes (`HGraph`, `Pyramid`, `SINDI`, and `SIMQ` implement dedicated analyzers; `IVF` reports query-time quantization bias and inversion rates when `use_reorder` is enabled; other indexes report baseline counts and latency). Every payload includes an `_analysis` metadata block reporting `status` (`"complete"`, `"partial"`, or `"not_applicable"`), `reference` (`"exact"`, `"approximate"`, or `"none"`), `skipped` reasons, and `consistency` (`"weak_snapshot"` — safe alongside concurrent read-only searches, but do not run concurrently with `Add`, `Remove`, `Update*`, or `Merge`).

`HGraph::GetStats()` runs a fused directed BFS and degree pass over the bottom graph, computes base ground truth in L2-sized candidate blocks, reuses the first sample's exact distances inside the duplicate-ratio sieve with a flat CSR layout, and memoizes quantization error and inversion rate per call. When the index is configured with `build_thread_count > 1` on a default thread pool, large scans parallelize on the index's existing thread pool without modifying search or build hot paths or retaining stale state across calls. To reproduce `HGraph::GetStats()` stage profiling and latency benchmarks locally, build and run `examples/cpp/hgraph_getstats_benchmark.cpp`.

Pass file-backed recall references or HGraph missed-recall caps in the `"analyze"` object of `SearchRequest::params_str_` (`"base_path"`, `"groundtruth_path"`, `"save_groundtruth_path"`, and `"missed_recall": {"enable": true, "max_queries": 100, "max_details": 20}`). In the [C API](../guide/c_api.md) (`include/vsag/vsag_c_api.h`), call `vsag_inspect_index_file`, `vsag_index_load_file`, `vsag_index_get_stats`, `vsag_index_analyze_by_search`, and `vsag_index_check_feature`, releasing returned `char*` JSON strings with `vsag_string_destroy()`.

```cpp
#include <vsag/vsag.h>
#include <iostream>
#include <string>
#include <vector>

void DiagnoseHGraph(const vsag::IndexPtr& index, const vsag::DatasetPtr& queries) {
    std::string static_stats = index->GetStats();

    vsag::SearchRequest req;
    req.query_ = queries;
    req.topk_ = 10;
    req.params_str_ = R"({
        "hgraph": {"ef_search": 128},
        "analyze": {"missed_recall": {"enable": true, "max_queries": 50, "max_details": 10}}
    })";
    std::string search_analysis = index->AnalyzeIndexBySearch(req);
    std::cout << static_stats << "\n" << search_analysis << "\n";
}
```

> **Legacy C++ CLI note**: The build-tree C++ executable `analyze_index` (`VSAG_ENABLE_TOOLS=ON`, see `tools/analyze_index/README.md`) is deprecated in favor of `pyvsag analyze` / `pyvsag-analyze-index` for HGraph indexes and will be removed in a future release. Until removal, it remains available only for offline CLI inspection of non-HGraph indexes such as `sindi` and `pyramid`.

<a id="search-reasoning"></a>

## Missed-recall search reasoning

While `AnalyzeIndexBySearch` aggregates missed-recall statistics across a query sample on HGraph, **Search Reasoning** explains why specific expected vector IDs were or were not recalled on a single C++ query across `hgraph`, `ivf`, `sindi_v2`, `sindi`, `pyramid`, `brute_force`, and `warp`. Populate `SearchRequest::expected_labels_`, invoke `index->SearchWithRequest(request)`, and inspect the JSON string returned by `Dataset::GetReasoning()`.

```cpp
#include <vsag/vsag.h>
#include <iostream>
#include <vector>

int ExplainSingleQuery(const vsag::IndexPtr& index, const vsag::DatasetPtr& single_query) {
    vsag::SearchRequest request;
    request.query_ = single_query;
    request.topk_ = 10;
    request.params_str_ = R"({"hgraph": {"ef_search": 64}})";
    request.expected_labels_ = {42, 108, 256};

    auto result = index->SearchWithRequest(request);
    if (!result) {
        std::cerr << result.error().message << "\n";
        return 1;
    }
    std::cout << result.value()->GetReasoning() << "\n";
    return 0;
}
```

### Reasoning report schema and remedies

A full v1 report contains `meta` (`schema_version: 1`, `status: "ok"`, `index_type`, `search_mode`, `topk`, `use_reorder`, `filter_active`, `termination_reason`, `total_hops`, `total_distance_computations`) and `expected_analysis` (`summary` plus `missed_targets[]` entries with `label`, `inner_id`, `diagnosis`, `true_distance`, `quantized_distance`, `was_visited`, `visited_at_hop`, `was_evicted`, `filter_rejected`, `reorder_evicted`). Status-only reports (such as `meta.status == "empty_index"`) omit `expected_analysis` and optional `meta` fields, so consumers must check `meta.status` before reading `expected_analysis`.

Missed targets are classified by first-match priority in the order below (`quantization_error` precedes `ef_too_small` when both hold):

| `diagnosis` value | Traversal condition | Actionable parameter remedy |
| --- | --- | --- |
| `not_reachable` | Target was never visited (`was_visited == false`), or distance early stop ended traversal first. | If `meta.termination_reason == "distance_early_stop"`, raise `early_stop.alpha` or remove `early_stop`; otherwise raise `ef_search` / `scan_buckets_count` or rebuild with higher `max_degree`. |
| `filter_rejected` | Target was visited, but an active ID, bitset, extra-info, or attribute filter rejected it. | Verify filter predicate membership, [bitset polarity](../advanced/filtered_search.md), and `use_extra_info_filter` configuration. |
| `quantization_error` | Heuristic `quantized_distance > 1.5 * true_distance` matched (checked only when `true_distance > 0`; interpret signed `ip` scores carefully). | Enable `use_reorder: true` with `fp16`/`fp32` precise codes, or switch `base_quantization_type` to a higher-precision quantizer (`sq8`, `fp16`, or RaBitQ `3+5` split). |
| `ef_too_small` | Target was visited at `visited_at_hop` but evicted from the bounded candidate frontier (`was_evicted == true`). | Increase `ef_search` on HGraph/Pyramid, `n_candidate` on `sindi_v2`, or `scan_buckets_count` on IVF. |
| `reorder_evicted` | Target survived coarse search, but reranking evicted it (`reorder_evicted == true`). | Increase reorder pool `factor` / `ef_search`, use `"fp32"` for `precise_quantization_type`, or check near-tie distances at the `topk` boundary. |
| `unknown` / `success` | No specific failure rule matched, or target was returned in the final result (`success`). | Inspect `visited_at_hop`, `true_distance`, and `quantized_distance` directly on the `missed_targets` entry. |

Range-mode reasoning (`SearchMode::RANGE_SEARCH`) is supported on `ivf`, `sindi_v2`, `sindi`, `brute_force`, and `warp`. On range requests, `hgraph` ignores `expected_labels_` (leaving `GetReasoning()` empty), whereas `pyramid` rejects range requests carrying non-empty `expected_labels_` with `INVALID_ARGUMENT`.

<a id="search-statistics"></a>

## Per-query search statistics

Every search result `Dataset` carries per-query execution counters for production observability and latency debugging (`examples/cpp/330_feature_search_statistics.cpp`):

- **Typed C++ snapshot (`Dataset::GetSearchMetrics()`)**: returns `std::optional<vsag::SearchResultMetrics>` (`include/vsag/search_metrics.h`), a detached value snapshot safe to read after search workers finish. Currently populated by `brute_force` (returns `std::nullopt` on indexes that have not yet adopted typed snapshots or when statistics are disabled).
- **JSON view (`Dataset::GetStatistics()` and `GetStatistics(keys)`)**: returns a JSON object string (or selected key values, with `""` for missing keys) across all indexes. In Python `pyvsag`, call `knn_search_with_statistics(...)` or `range_search_with_statistics(...)`; in C, call `vsag_search_result_statistics(result)`.
- **Per-request suppression**: statistics are enabled by default. Passing `"want_statistics": false` at the top level of `SearchRequest::params_str_` in `SearchWithRequest` causes `GetSearchMetrics()` to return `std::nullopt` and `GetStatistics()` to return `"{}"` without changing returned IDs or distances.

| Field / extension | C++ type | Description |
| --- | --- | --- |
| `distance_evaluations` | `uint64_t` | Saturating count of recorded distance evaluations across the query. |
| `distance_evaluations_by_phase` | `array<uint64_t, 3>` | Breakdown across `ROUTING`, `APPROXIMATE` (main candidate scan, even when exact), and `RERANK`. |
| `distance_evaluations_by_backend` | `array<uint64_t, 16>` | Breakdown by distance kernel (`FP32`, `FP16`, `SQ8`, `RABITQ`, `SPARSE_FP32`, ...); partitions the same total as phases. |
| `complete` | `bool` | `true` unless an unknown backend or `UINT64_MAX` counter saturation occurred (independent of `is_timeout` and recall). |
| `is_timeout` | `bool` | Whether the query hit its configured `timeout_ms` budget. |
| `dist_cmp` / `hops` | `uint32_t` | Index-reported distance comparisons and graph traversal hops (`dist_cmp` can differ from `distance_evaluations`). |
| `io_cnt` / `io_time_ms` | `uint32_t` | Disk/reader I/O operation count and cumulative I/O latency in milliseconds. |
| `reorder_distance_count` / `reorder_candidate_count` | `uint32_t` | Exact distances computed and candidates examined during reranking (plus `reorder_lower_bound_probe_count`). |
| `rabitq_filter_count` / `rabitq_full_count` | `uint32_t` | RaBitQ lower-bound filter evaluations and full-code evaluations (plus `rabitq_*_fallback_full_count`). |
| `early_stop_count` (HGraph extension) | `uint32_t` | Queries ended early by HGraph [distance-based early termination](../indexes/hgraph.md#distance-based-early-termination); omitted when the rule did not run. |

```cpp
#include <vsag/vsag.h>
#include <iostream>
#include <string>
#include <vector>

int InspectQueryStats(const vsag::IndexPtr& index, const vsag::DatasetPtr& query) {
    vsag::SearchRequest req;
    req.query_ = query;
    req.topk_ = 10;
    req.params_str_ = R"({})";  // Enabled by default; set {"want_statistics": false} to suppress.

    auto res = index->SearchWithRequest(req);
    if (!res) return 1;

    if (auto metrics = res.value()->GetSearchMetrics(); metrics.has_value()) {
        std::cout << "total evals=" << metrics->distance_evaluations << ", main phase="
                  << metrics->DistanceEvaluations(vsag::DistanceEvaluationPhase::APPROXIMATE)
                  << "\n";
    }
    auto selected = res.value()->GetStatistics({"dist_cmp", "hops", "io_cnt"});
    std::cout << "json=" << res.value()->GetStatistics() << ", hops=" << selected[1] << "\n";
    return 0;
}
```

## Index introspection

Read-only introspection methods on `vsag::Index` (`include/vsag/index.h`) let host services check index capabilities, track memory budgets, and read stored records concurrently with search. Always probe optional operations with `CheckFeature` (`include/vsag/index_features.h`, `examples/cpp/307_feature_check_features.cpp`) rather than catching runtime exceptions.

| Method | C++ signature / return | Python / C equivalent & notes |
| --- | --- | --- |
| `CheckFeature` | `bool CheckFeature(IndexFeature feature) const` | Python `index.supports(name)`, C `vsag_index_check_feature`. Constant-time capability check (`vsag::SUPPORT_*`). |
| `GetNumElements` / `GetNumberRemoved` | `int64_t GetNumElements() const` / `int64_t GetNumberRemoved() const` | Python `index.get_num_elements()`, C `vsag_index_get_num_elements`. Total stored and delete-marked element counts. |
| `CheckIdExist` / `GetMinAndMaxId` | `bool CheckIdExist(int64_t id) const` / `tl::expected<std::pair<int64_t, int64_t>, Error> GetMinAndMaxId() const` | Python `check_id_exist(id)` / `get_min_max_id()`, C `vsag_index_check_id_exist` / `vsag_index_get_min_max_id`. |
| `GetMemoryUsage` | `uint64_t GetMemoryUsage() const` | Python `index.get_memory_usage()`, C `vsag_index_get_memory_usage`. Current resident memory in bytes. |
| `GetMemoryUsageDetail` | `std::unordered_map<std::string, uint64_t> GetMemoryUsageDetail() const` | C++-only per-component byte map (implemented on `hgraph`, `pyramid`, `sindi_v2`, `sindi`; throws on unsupported indexes). |
| `EstimateMemory` / `EstimateBuildMemory` | `uint64_t EstimateMemory(uint64_t n) const` / `uint64_t EstimateBuildMemory(uint64_t n) const` | C++-only capacity estimators in bytes for `n` elements; guard `EstimateMemory` with `vsag::SUPPORT_ESTIMATE_MEMORY`. |
| `GetDataByIds` / `GetDataByIdsWithFlag` | `tl::expected<DatasetPtr, Error> GetDataByIds(const int64_t* ids, int64_t count) const` (+ `uint64_t selected_data_flag`) | Fetches stored vectors, IDs, attributes, paths, or extra info (`DATA_FLAG_*` bitmask; guard with `vsag::SUPPORT_GET_DATA_BY_IDS`). |
| `GetRawVectorByIds` | `tl::expected<DatasetPtr, Error> GetRawVectorByIds(const int64_t* ids, int64_t count, Allocator* alloc = nullptr) const` | C `vsag_index_get_vectors_by_ids`. Reconstructs vectors (approximate when quantized; guard with `vsag::SUPPORT_GET_RAW_VECTOR_BY_IDS`). |
| `GetExtraInfoByIds` | `tl::expected<void, Error> GetExtraInfoByIds(const int64_t* ids, int64_t count, char* extra_infos) const` | Copies fixed-width metadata into a `count * extra_info_size` byte buffer (`vsag::SUPPORT_GET_EXTRA_INFO_BY_ID`). |
| `CalcDistanceById` / `CalcDistancesById` | `tl::expected<DatasetPtr, Error> CalcDistancesById(..., bool precise = true, int64_t topk = -1) const` | Python `calc_distances_by_id`, C `vsag_index_calc_distances_by_ids` (`examples/cpp/306_feature_calculate_distance_by_id.cpp`; see [Query Modes](../scenarios/query_modes.md#calculate-distance-by-id)). |
| `GetIndexDetailInfos` / `GetDetailDataByName` | `tl::expected<std::vector<IndexDetailInfo>, Error>` / `tl::expected<DetailDataPtr, Error>` | Typed metadata inspection (`INDEX_DETAIL_NAME_NUM_ELEMENTS`, `INDEX_DETAIL_NAME_LABEL_TABLE`, `INDEX_DETAIL_DATA_TYPE`; `examples/cpp/317_feature_get_detail_data.cpp`). |

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int InspectIndex(const vsag::IndexPtr& index, int64_t extra_info_size) {
    if (index->CheckFeature(vsag::SUPPORT_ESTIMATE_MEMORY)) {
        std::cout << "estimated 100k bytes=" << index->EstimateMemory(100'000) << "\n";
    }
    std::cout << "elements=" << index->GetNumElements()
              << ", memory=" << index->GetMemoryUsage() << "\n";

    if (index->GetIndexType() == vsag::IndexType::HGRAPH) {
        for (const auto& [component, bytes] : index->GetMemoryUsageDetail()) {
            std::cout << component << ": " << bytes << "\n";
        }
    }

    const std::vector<int64_t> ids = {0, 1};
    if (index->CheckFeature(vsag::SUPPORT_GET_DATA_BY_IDS)) {
        auto data = index->GetDataByIds(ids.data(), static_cast<int64_t>(ids.size()));
        if (!data) return 1;
    }
    if (extra_info_size > 0 && index->CheckFeature(vsag::SUPPORT_GET_EXTRA_INFO_BY_ID)) {
        std::vector<char> buf(ids.size() * static_cast<uint64_t>(extra_info_size));
        if (!index->GetExtraInfoByIds(ids.data(), static_cast<int64_t>(ids.size()), buf.data())) {
            return 1;
        }
    }

    if (auto infos = index->GetIndexDetailInfos(); infos.has_value()) {
        vsag::IndexDetailInfo info;
        auto n = index->GetDetailDataByName(vsag::INDEX_DETAIL_NAME_NUM_ELEMENTS, info);
        if (n) std::cout << "detail count=" << n.value()->GetDataScalarInt64() << "\n";
    }
    return 0;
}
```

## Common pitfalls

- **Calling `Index::Tune` without a lossless vector source**: if an HGraph index was built with lossy base codes (`sq8`, `sq4`, `rabitq`) and neither `"store_raw_vector": true` nor `"fp32"` reorder codes were retained, `Tune()` returns `false`. Enable `"store_raw_vector": true` during initial build and pass `disable_future_tuning = true` on the final `Tune()` call to release raw vectors before serving.
- **Running `GetStats` or `AnalyzeIndexBySearch` alongside writes**: diagnosis reads operate under `"weak_snapshot"` consistency. Run them offline or concurrently with read-only searches only — never concurrently with `Add`, `Remove`, `Update*`, or `Merge`.
- **Treating `approximate` recall references as ground truth**: when neither `groundtruth` nor `base` is supplied and the index stores only quantized codes, `_analysis.reference` is `"approximate"`, which can overstate recall. Supply exact base vectors (`-b`) or precomputed ground truth (`-g`) when triaging quantization loss.
- **Assuming `GetReasoning()` always contains `expected_analysis`**: empty indexes emit a status-only JSON payload (`{"meta":{"schema_version":1,"status":"empty_index",...}}`). Always inspect `meta.status` before accessing `expected_analysis`.
- **Summing `distance_evaluations_by_phase` and `distance_evaluations_by_backend`**: both arrays partition the same `distance_evaluations` total along different dimensions; adding them double-counts evaluations.

## Next steps

- [Index and Quantizer Selection Guide](selection_guide.md) — choose baseline index structures, quantizers, and build/search parameters.
- [Automated Tuning and Evaluation](autotune_and_eval.md) — benchmark recall, QPS, and memory offline with `eval_performance` and `AutoTune`.
- [Production Runtime Integration](runtime_integration.md) — bind custom allocators, thread pools, per-search arenas, and `Reader` backends.
- [HGraph](../indexes/hgraph.md) and [Persistence and Loading](../scenarios/persistence.md) — review HGraph build/search parameters and snapshot formats.
