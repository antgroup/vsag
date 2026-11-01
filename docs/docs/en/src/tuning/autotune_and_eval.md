<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Automated Tuning and Evaluation

Measure recall, latency, throughput, and memory reproducibly across VSAG configurations, and sweep build and search parameters under explicit SLO constraints. Use the standard HDF5 benchmark schema with `eval_performance` (or Python `pyvsag.eval`) to record baselines, split disjoint calibration and validation queries, and run `autotune` to select an optimal feasible configuration.

| Pipeline stage | Tool or API | Primary use |
| --- | --- | --- |
| 1. Dataset preparation | [HDF5 dataset format](#hdf5-dataset-format), `pyvsag.sparse`, `tools/eval/prepare_query_split.py` | Package dense, sparse, or multi-vector benchmarks and split calibration/validation query sets. |
| 2. Controlled evaluation | [Evaluation tool](#evaluation-tool) (`eval_performance`, `pyvsag.eval`, `pyvsag eval`) | Measure build TPS, peak memory, QPS, P50/P99 latency, `recall@k`, and query-level recall coverage. |
| 3. Constraint-driven sweep | [AutoTune](#autotune) (`autotune` CLI, `[Experimental]` `vsag::autotune`) | Sweep candidate build/search spaces and pick the best trial meeting recall, latency, and RAM bounds. |
| 4. Baseline comparison | [Benchmarks](#benchmarks) | Reproduce standard `ann-benchmarks` curves on controlled hardware and build profiles. |

## HDF5 dataset format

VSAG's evaluation and tuning tools consume HDF5 files compatible with [ann-benchmarks](https://github.com/erikbern/ann-benchmarks) (such as `sift-128-euclidean.hdf5` and `gist-960-euclidean.hdf5`), extended with packed layouts for sparse and multi-vector corpora.

### Global HDF5 attributes

| Attribute | HDF5 type | Required | Allowed values and semantics |
| --- | --- | --- | --- |
| `type` | ASCII string | No | `"dense"` (default when omitted), `"sparse"`, or `"multi_vector"`. |
| `distance` | ASCII string | Yes | `"euclidean"` (L2), `"ip"` (`1 - inner_product`), or `"angular"` (`1 - cosine_similarity`). Sparse accepts `"ip"` only. |
| `multi_vector_dim` | `INT64` | When `type="multi_vector"` | Dimensionality `D` (floats per sub-vector) for multi-vector token matrices. |

### Dataset schemas by modality

All matrices use contiguous row-major layout. Ground-truth distances follow VSAG's lower-is-better convention (`1 - inner_product` for `"ip"` and `1 - cosine_similarity` for `"angular"`).

| Dataset path | Modality | Shape | HDF5 type | Contents and invariants |
| --- | --- | --- | --- | --- |
| `/train`, `/test` | `dense` | `(N, D)`, `(Q, D)` | `FLOAT32` or `INT8` | Base (`N`) and query (`Q`) feature matrices; element types and dimension `D` must match. |
| `/neighbors` | All | `(Q, K)` | `INT64` (or `INT32`) | Precomputed top-`K` row indices into `/train` (`0 <= id < N`), nearest first. |
| `/distances` | All | `(Q, K)` | `FLOAT32` | Ground-truth distances aligned position-by-position with `/neighbors`. |
| `/train_labels`, `/test_labels` | Optional filter | `(N,)`, `(Q,)` | `INT64` | Non-negative integer filter labels; if one dataset is present, both must exist. |
| `/valid_ratios` | Optional filter | `(L,)` | `FLOAT32` | Per-label pass ratios indexed directly by label value (`L > max(label)`). |
| `/train`, `/test` | `sparse` | `(X,)` | `INT8` (byte stream) | Packed little-endian records: `uint32 len \| uint32 ids[len] \| float32 vals[len]` (`len == 0` takes 4 bytes). |
| `/train_offsets`, `/test_offsets` | Optional `sparse` | `(N + 1,)`, `(Q + 1,)` | `UINT64` | Byte offsets into sparse `/train` and `/test` for O(1) lookup (`offsets[N] == X`; verified on load). |
| `/train_token_sequences`, `/test_token_sequences` | Optional `sparse` | `(X,)` | `INT8` (byte stream) | Packed `uint32 seq_len \| uint32 term_ids[seq_len]` preserving original token order; requires paired `*_token_sequences_offsets` (`UINT64`). |
| `/train_multi_vectors`, `/test_multi_vectors` | `multi_vector` | `(sum_train, D)`, `(sum_test, D)` | `FLOAT32` | Concatenated sub-vectors across all base or query documents (replaces `/train` and `/test`). |
| `/train_vector_counts`, `/test_vector_counts` | `multi_vector` | `(N,)`, `(Q,)` | `UINT32` | Sub-vector count per base (`N`) or query (`Q`) document; sums equal `sum_train` and `sum_test`. |

### Inspecting sparse HDF5 files in Python

While `pyvsag.Index` accepts in-memory sparse batches as CSR arrays (`index_pointers`, `indices`, `values`), `pyvsag.sparse` decodes sparse evaluation HDF5 files (requires `h5py`) or raw packed byte buffers:

```python
from pyvsag.sparse import decode_sparse_bytes, load_sparse_hdf5

data = load_sparse_hdf5("sparse_benchmark.hdf5")
# data["type"] == "sparse", data["distance"] == "ip"
# data["train"], data["test"] -> list[dict[int, float]] with ascending term IDs
# data["neighbors"] -> (Q, K) int64 ndarray, data["distances"] -> (Q, K) float32 ndarray
```

## Evaluation tool

VSAG ships one shared C++ measurement core exposed both as the `eval_performance` binary and through Python's `pyvsag.eval` module (`pyvsag eval` CLI).

### Building `eval_performance`

System HDF5 headers and libraries are required (`apt install libhdf5-dev` on Ubuntu/Debian or `yum install hdf5-devel` on RHEL/CentOS). Tools are disabled in default SDK builds; enable `-DENABLE_TOOLS=ON`:

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_TOOLS=ON
cmake --build build-release --target eval_performance -j
# Binary: ./build-release/tools/eval/eval_performance (or build via: VSAG_ENABLE_TOOLS=ON make release)
```

### C++ CLI and YAML batch modes

Use CLI flags for quick single-case checks (`--type` accepts `build` or `search`; `--search_mode` accepts `knn`, `range`, `knn_filter`, or `range_filter`):

```bash
./build-release/tools/eval/eval_performance \
  --datapath /tmp/sift-128-euclidean.hdf5 \
  --index_name hgraph \
  --type search \
  --index_path /tmp/vsag_eval/hgraph_sq8 \
  --create_params '{"dim":128,"dtype":"float32","metric_type":"l2","index_param":{"base_quantization_type":"sq8","use_reorder":true,"precise_quantization_type":"fp16","max_degree":32,"ef_construction":300}}' \
  --search_params '{"hgraph":{"ef_search":80}}' \
  --topk 10 \
  --recall_target 0.95
```

For multi-case sweeps or combined `build,search` runs, pass a YAML job file directly as a positional argument (do **not** pass `--config`; see `tools/eval/eval_template.yaml` for all fields):

```yaml
global:
  num_threads_building: 8
  num_threads_searching: 16
  http_server:
    enabled: false
    port: 8080
  exporters:
    console:
      to: stdout
      format: table
    json-report:
      to: "file:///tmp/eval_results.json"
      format: json

hgraph_sq8_case:
  datapath: /tmp/sift-128-euclidean.hdf5
  type: "build,search"
  index_name: hgraph
  index_path: /tmp/vsag_eval/hgraph_sq8
  create_params: '{"dim":128,"dtype":"float32","metric_type":"l2","index_param":{"base_quantization_type":"sq8","use_reorder":true,"precise_quantization_type":"fp16","max_degree":32,"ef_construction":300}}'
  search_params: '{"hgraph":{"ef_search":80}}'
  search_mode: knn
  topk: 10
  recall_target: 0.95
```

```bash
./build-release/tools/eval/eval_performance eval_job.yaml
```

Each entry under `global.exporters` is a named YAML map pairing `format` (`table` / `text`, `json`, or `line_protocol`) with `to` (`stdout`, `file://<path>`, or `influxdb://<host>:<port>/<path>?<query>` with `vars.token: "Token <influxdb-token>"`).

### Python evaluation (`pyvsag.eval` and `pyvsag eval`)

Install optional HDF5 and YAML dependencies with `pip install "pyvsag[eval]"`, then measure NumPy or HDF5 workloads programmatically or run the same YAML jobs from the command line (see `examples/python/333_feature_eval_api.py` and `examples/python/334_feature_eval_job.py`):

```python
import json
import pyvsag
from pyvsag.eval import EvalDataset, evaluate_build, evaluate_search, num_threads_building

dataset = EvalDataset.from_hdf5("/tmp/sift-128-euclidean.hdf5")
# Or from NumPy arrays: EvalDataset.from_arrays(base, queries, metric="l2").with_ground_truth(10)

build_params = json.dumps({
    "dim": dataset.dim,
    "dtype": "float32",
    "metric_type": dataset.metric,
    "index_param": {"base_quantization_type": "sq8", "max_degree": 32, "ef_construction": 200},
})

with num_threads_building(4):  # set process-wide build threads before creating Index
    index = pyvsag.Index("hgraph", build_params)
    build_metrics = evaluate_build(index, dataset)

search_metrics = evaluate_search(
    index,
    dataset,
    top_k=10,
    search_param={"hgraph": {"ef_search": 80}},
    num_threads_searching=8,
)
print(build_metrics["tps"], search_metrics["qps"], search_metrics["recall_avg"])
```

Run YAML jobs directly via `pyvsag eval eval_job.yaml` (or `python -m pyvsag eval eval_job.yaml`). In the Python job runner, `build,search` keeps the index in memory without touching `index_path`, `http_server` is ignored with a warning, and RSS memory metrics read `/proc` on Linux (`0` on macOS).

### Measurement semantics and query-level recall coverage

- **Isolated timing pass**: Latency wraps each `Index::KnnSearch` call with `std::chrono::steady_clock`; QPS divides successful queries by the measured search pass wall duration. Recall computation, search statistics, and memory sampling run outside the timed pass. No implicit warm-up runs before measurement.
- **Query-level recall coverage (`recall_target`)**: Setting `recall_target` in `[0, 1]` on `knn` or `knn_filter` (rejected on `range` / `range_filter`) adds a `query_coverage` object (`recall_target`, `reached_queries`, `query_count`, `rate`) reporting the fraction of query executions returning at least `ceil(recall_target * topk)` true neighbors.

### Prepare calibration and validation inputs

Tuning search knobs on the same queries used to report final accuracy overfits parameters to that sample. `tools/eval/prepare_query_split.py` splits an unfiltered dense HDF5 dataset (`float32` or `int8` `train`/`test`, integer `neighbors`, `distances`) into disjoint calibration and validation files:

```bash
python3 -m pip install numpy h5py
cat > query_rows.json <<'JSON'
{
  "calibration": [0, 2, 4, 6, 8],
  "validation": [1, 3, 5, 7, 9]
}
JSON
python3 tools/eval/prepare_query_split.py \
  /tmp/sift-128-euclidean.hdf5 query_rows.json /tmp/sift-query-split
```

Both index lists must be non-empty; duplicate row indices or identical query vectors across the two splits are rejected. The output directory (which must not pre-exist) receives `calibration.hdf5`, `validation.hdf5`, and an audit `query_rows.json`. Both HDF5 files reference the source `/train` dataset via a relative HDF5 external link without copying base vectors—keep their relative paths intact, select parameters on `calibration.hdf5`, and report final metrics on `validation.hdf5` using the same built index.

## AutoTune

`autotune` automates build-and-search parameter selection for one dense `float32` KNN workload using the shared evaluation core. V1 builds and tunes `hgraph` and `ivf`, and also tunes search parameters on an existing `hgraph`, `ivf`, or `pyramid` index. For the full JSON request, candidate-expansion, and report schema, see [AutoTune V1 CLI JSON Contract](../resources/autotune_api_v1.md).

### Building and running the CLI

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_TOOLS=ON
cmake --build build-release --target autotune -j
./build-release/tools/autotune/autotune request.json
```

Save a tuning specification such as `request.json` (`dim`, `dtype`, and `metric_type` are inferred automatically from `data_path`; see `tools/autotune/examples/sift_hgraph_autotune_request.json`):

```json
{
  "version": 1,
  "data_path": "/tmp/sift-128-euclidean.hdf5",
  "indexes": [
    {
      "name": "hgraph",
      "create_params": {
        "index_param": {
          "base_quantization_type": ["fp32", "sq8_uniform"],
          "max_degree": [16, 32],
          "ef_construction": 200
        }
      },
      "search_params": {
        "hgraph": {
          "ef_search": {"$range": {"start": 40, "stop": 1000}}
        }
      }
    }
  ],
  "workload": {"top_k": 10, "concurrency": 16},
  "constraints": {"recall_at_k": 0.95, "index_memory_mb": 8192},
  "objective": {"metric": "latency_avg_ms"},
  "tuning_config": {
    "workspace_path": "/tmp/vsag_autotune",
    "keep_intermediate": false,
    "max_trials": 1000
  }
}
```

- **Candidate expressions**: Parameter leaves accept fixed scalars, discrete arrays (`[16, 32]`), or stepped ranges (`{"$range": {"start": 40, "stop": 120, "step": 40}}`). On `hgraph`, `ef_search` also accepts a step-less integer `$range`: AutoTune doubles `ef_search` from `start` until `recall_at_k` passes, then binary-searches the bracket for the smallest passing value.
- **Build sharing and search-only mode**: Candidates sharing identical concrete `create_params` build once and reuse the loaded index across search trials. To tune search parameters on a persisted snapshot without rebuilding, set `"index_path"` and supply its exact concrete `"create_params"` in a single `indexes` entry.
- **Constraints, objectives, and exit status**:

| Metric | Constraint check | Objective direction | Existing-index mode |
| --- | --- | --- | --- |
| `recall_at_k`, `qps` | `actual >= threshold` | Maximize | Supported |
| `latency_avg_ms`, `latency_p99_ms`, `search_seconds` | `actual <= threshold` | Minimize | Supported |
| `index_memory_mb` | `actual <= threshold` | Minimize | Constraint only |
| `index_size_mb`, `build_seconds`, `build_and_search_seconds` | `actual <= threshold` | Minimize | Unavailable |

The CLI prints a compact summary (`recommendation`, `best_effort`, `failure`, `status`, `elapsed_seconds`, `report_path`, `version`) and persists the full trial report to `report_path`. Both `status="success"` and `status="no_feasible_candidate"` exit with code `0`; always inspect `status` rather than relying on the process exit code alone.

### Experimental build-tree C++ API (`vsag::autotune`)

`[Experimental]` Targets built inside the VSAG CMake tree with `-DENABLE_TOOLS=ON` can link `vsag::autotune` (`tools/autotune/autotune.h`; not installed with `libvsag`) to run `TuneIndex` or `TuneSearch` directly on in-memory `Dataset` and `Index` objects:

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

#include "autotune.h"

int main() {
    vsag::init();
    vsag::Options::Instance().set_block_size_limit(2UL * 1024 * 1024);

    constexpr int64_t kDim = 4;
    std::vector<int64_t> base_ids{1, 2, 3, 4};
    std::vector<float> base_vecs(4 * kDim, 0.2F);
    std::vector<float> query_vecs(2 * kDim, 0.2F);
    std::vector<int64_t> gt_ids{1, 1};

    auto base = vsag::Dataset::Make();
    base->NumElements(4)->Dim(kDim)->Ids(base_ids.data())
        ->Float32Vectors(base_vecs.data())->Owner(false);
    auto queries = vsag::Dataset::Make();
    queries->NumElements(2)->Dim(kDim)->Float32Vectors(query_vecs.data())->Owner(false);
    auto gt = vsag::Dataset::Make();
    gt->NumElements(2)->Dim(1)->Ids(gt_ids.data())->Owner(false);

    vsag::autotune::IndexRequest req;
    req.base = base;
    req.metric_type = vsag::METRIC_L2;
    req.workload = {queries, gt, /*top_k=*/1, /*concurrency=*/1};
    req.index_spaces = {
        {"hgraph",
         R"({"index_param":{"base_quantization_type":"fp32","max_degree":8,"ef_construction":40}})",
         R"({"hgraph":{"ef_search":[10,20]}})"},
    };
    req.constraints = {{vsag::autotune::Metric::RECALL_AT_K, 1.0}};
    req.objective = vsag::autotune::Metric::LATENCY_AVG_MS;

    auto tuned = vsag::autotune::TuneIndex(req);
    if (tuned.has_value() && tuned->status == vsag::autotune::TuneStatus::SUCCESS) {
        auto hits = tuned->index->KnnSearch(queries, 1, tuned->search_parameters);
        std::cout << "selected search_params=" << tuned->search_parameters
                  << " hits=" << hits.has_value() << "\n";
    }
    return 0;
}
```

Use `vsag::autotune::TuneSearch` (`SearchRequest`) to tune an already loaded `IndexPtr` in place—including path-scoped `pyramid` workloads supplied via `Dataset::Paths()`. Runnable build-tree examples live at `examples/cpp/326_feature_create_index_with_constraints.cpp`, `examples/cpp/327_feature_autotune_existing_index.cpp`, and `examples/cpp/328_feature_autotune_existing_pyramid.cpp`.

## Benchmarks

Official VSAG benchmark curves measure release builds against standard [ann-benchmarks](https://github.com/erikbern/ann-benchmarks) datasets on controlled server environments. Reproduce numbers on your own target SKU before sizing production clusters.

### Reference environment and standard datasets

- **Hardware and OS**: Mainstream `x86_64` server CPUs with AVX2 / AVX-512, DDR4/DDR5 memory sized to hold the resident index plus OS page cache, running Linux (Ubuntu 20.04/22.04 or RHEL/CentOS 7/8).
- **Build configuration**: `VSAG_ENABLE_TOOLS=ON make release` (`-DCMAKE_BUILD_TYPE=Release`). Intel MKL acceleration is **off** by default (`VSAG_ENABLE_INTEL_MKL=OFF`); enable it on Intel CPUs with `VSAG_ENABLE_INTEL_MKL=ON VSAG_ENABLE_TOOLS=ON make release` (or `-DENABLE_INTEL_MKL=ON`).

| Dataset | Dimensions | Metric (`distance`) | Base vectors (`N`) | Typical evaluation focus |
| --- | --- | --- | --- | --- |
| SIFT-1M | 128 | L2 (`euclidean`) | 1,000,000 | Standard dense graph and SQ8/FP16 latency-recall baseline. |
| GIST-1M | 960 | L2 (`euclidean`) | 1,000,000 | High-dimensional quantization (`rabitq` split, `pqfs`, `saq`) and SIMD throughput. |
| Deep-10M | 96 | L2 (`euclidean`) | 10,000,000 | Multi-million scale memory footprint, build time, and SSD-tiered reorder. |
| Text-to-Image-1M | 200 | IP (`ip`) | 1,000,000 | Asymmetric cross-modal inner-product distribution sensitivity. |

### Reproducing and interpreting recall-QPS curves

Run a multi-case YAML sweep across increasing `ef_search` or `scan_buckets_count` points:

```bash
VSAG_ENABLE_TOOLS=ON make release
./build-release/tools/eval/eval_performance tools/eval/eval_template.yaml
```

When comparing two indexes or quantizers:

1. **Compare QPS and latency at equal recall**: Plot QPS (or P99 latency) against `recall_avg` (for example at `0.90`, `0.95`, and `0.99`) and check `query_coverage` (`recall_target`) to catch long-tail query regressions hidden by mean recall.
2. **Separate concurrency regimes**: Measure single-thread (`num_threads_searching: 1`) P50/P99 latency independently from multi-thread saturated QPS, and pin CPU cores / NUMA nodes to avoid scheduler jitter.
3. **Account for warm-up and cache state**: Neither `eval_performance` nor `autotune` runs an implicit warm-up pass; execute an explicit warm-up run first, especially for `mmap_io`, `buffer_io`, or `async_io` disk-backed configurations.

## Next steps

- Look up every AutoTune JSON field, status code, and report record in [AutoTune V1 CLI JSON Contract](../resources/autotune_api_v1.md).
- Compare the IVF trainers `"kmeans"` and `"balanced_kmeans"` on cluster sizes, loss, time, and memory with [Clustering Benchmark](../resources/cluster_benchmark.md).
- Pick baseline index families and quantizers in [Index and Quantizer Selection Guide](selection_guide.md).
- Tune live HGraph runtime pipelines and diagnose missed neighbors in [Online Optimization and Diagnostics](diagnostics.md).
- Configure custom allocators, thread pools, and compatibility checks in [Production Runtime Integration](runtime_integration.md).
