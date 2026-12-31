# VSAG C++ Examples

Small, self-contained C++ programs that show how to build, query, and
manage VSAG indexes from native code. Each file is independent: pick
one, read it top-to-bottom, then adapt it to your data.

## Prerequisites

- A C++17 (or newer) compiler (`clang-format` / `clang-tidy` 20 are
  required only for development, not for running these examples).
- CMake 3.18+.
- The build prerequisites listed in
  [`docs/agents/build-and-test.md`](../../docs/agents/build-and-test.md).

## Build

Examples are gated behind `ENABLE_EXAMPLES=ON`. The shortest path is
`make dev`, which enables tests, Python bindings, tools, and
the examples in a single configure:

```bash
make dev
# binaries land in build/examples/cpp/
./build/examples/cpp/103_index_hgraph
```

To build only one example without the full developer set:

```bash
cmake -B build -DENABLE_EXAMPLES=ON
cmake --build build --target 103_index_hgraph
./build/examples/cpp/103_index_hgraph
```

## File naming convention

Examples are grouped by a three-digit prefix so related ones sit
together when the directory is listed:

| Prefix | Topic |
| --- | --- |
| `1xx` | Index types — one example per supported algorithm. |
| `2xx` | Resource management — custom IO, allocator, logger, and thread pool injection. |
| `3xx` | Per-search and per-index features — filter, range search, remove, update, introspection, tuning. |
| `4xx` | Persistence — serializing and streaming an index in/out of storage. |
| `5xx` | Quantization — quantizer-level recipes. |
| `6xx` | Utilities — dataset partitioning and standalone helpers. |

## Examples

### Index types

| File | Index | Notes |
| --- | --- | --- |
| [`103_index_hgraph.cpp`](103_index_hgraph.cpp) | HGraph | VSAG's headline in-memory graph index; start here. |
| [`105_index_brute_force.cpp`](105_index_brute_force.cpp) | BruteForce | Exact reference for recall calibration. |
| [`106_index_ivf.cpp`](106_index_ivf.cpp) | IVF | Inverted file, tuned for large-`k` / batch queries. |
| [`107_index_pyramid.cpp`](107_index_pyramid.cpp) | Pyramid | Multi-tenant index. |
| [`108_index_gno_imi.cpp`](108_index_gno_imi.cpp) | GNO-IMI | IVF variant with multi-index partitioning. |
| [`109_index_sindi.cpp`](109_index_sindi.cpp) | SINDI | Sparse vector index (text / inverted retrieval). |
| [`110_index_warp.cpp`](110_index_warp.cpp) | Warp | Exact multi-vector MaxSim baseline (`Dataset::MultiVectors`). |
| [`111_index_lazy_hgraph.cpp`](111_index_lazy_hgraph.cpp) | LazyHGraph | Starts as exact BruteForce for small data, then converts to HGraph after a threshold. |
| [`112_index_pyramid_multi_hierarchy.cpp`](112_index_pyramid_multi_hierarchy.cpp) | Pyramid | Multi-hierarchy path partitioning (such as independent site and category trees) in a single Pyramid index. |
| [`113_index_ivf_graph_bucket.cpp`](113_index_ivf_graph_bucket.cpp) | IVF | IVF with graph-based approximate intra-bucket search above `graph_build_threshold`. |
| [`114_index_simq.cpp`](114_index_simq.cpp) | SIMQ | Multi-vector token-level MaxSim retrieval (ColBERT-style late interaction via `Dataset::MultiVectors`). |
| [`115_index_pyramid_fused_split.cpp`](115_index_pyramid_fused_split.cpp) | Pyramid | Build fused 3+5 once with PiPNN and compare top-10 results from memory and disk supplements. |
| [`316_index_int8_hgraph.cpp`](316_index_int8_hgraph.cpp) | HGraph + INT8 | HGraph with INT8-quantized vectors. |
| [`321_index_fp16_hgraph.cpp`](321_index_fp16_hgraph.cpp) | HGraph + FP16 | HGraph with FP16-quantized vectors. |
| [`323_index_hgraph_rabitq_split.cpp`](323_index_hgraph_rabitq_split.cpp) | HGraph + RaBitQ Split | RaBitQ `x+y` split layout keeping filter bits in memory and supplement bits for candidate refinement. |

> Note: `316_*`, `321_*`, and `323_*` carry a `3xx` numeric prefix for historical
> reasons but are topically index-type demos, so they are grouped here
> rather than under "Per-index / per-search features" below.

### Resource management (`2xx`)

| File | What it shows |
| --- | --- |
| [`200_user_defined_io.cpp`](200_user_defined_io.cpp) | Plug in custom `UserDefinedIO` read/write/resize callbacks backed by caller-managed storage. |
| [`201_custom_allocator.cpp`](201_custom_allocator.cpp) | Plug in a custom `vsag::Allocator` for per-index memory isolation. |
| [`202_custom_logger.cpp`](202_custom_logger.cpp) | Redirect VSAG's logs to your own sink. |
| [`203_custom_thread_pool.cpp`](203_custom_thread_pool.cpp) | Inject a custom `vsag::ThreadPool` to control parallelism. |

### Per-index / per-search features (`3xx`)

| File | What it shows |
| --- | --- |
| [`301_feature_filter.cpp`](301_feature_filter.cpp) | Filtered KNN search via `vsag::Filter`. |
| [`302_feature_range_search.cpp`](302_feature_range_search.cpp) | Range search (`RangeSearch`). |
| [`303_feature_remove.cpp`](303_feature_remove.cpp) | Soft-remove ids from an index. |
| [`304_feature_enhance_graph.cpp`](304_feature_enhance_graph.cpp) | Conjugate graph enhancement (`EnhanceGraph` / `use_conjugate_graph_search`) to recover hard-query recall. |
| [`305_feature_update.cpp`](305_feature_update.cpp) | In-place id/vector update. |
| [`306_feature_calculate_distance_by_id.cpp`](306_feature_calculate_distance_by_id.cpp) | `CalcDistanceById` API. |
| [`307_feature_check_features.cpp`](307_feature_check_features.cpp) | Query an index's capability flags (`CheckFeature`). |
| [`308_feature_estimate_memory.cpp`](308_feature_estimate_memory.cpp) | Pre-build memory estimation. |
| [`309_feature_clone.cpp`](309_feature_clone.cpp) | Clone an index without re-building. |
| [`310_feature_export_model.cpp`](310_feature_export_model.cpp) | Export the trained model component. |
| [`311_feature_train.cpp`](311_feature_train.cpp) | Train a model separately from build. |
| [`312_feature_odescent.cpp`](312_feature_odescent.cpp) | OD-Escent graph construction. |
| [`313_feature_search_allocator.cpp`](313_feature_search_allocator.cpp) | Per-search scratch allocator. |
| [`314_feature_hgraph_search_allocator.cpp`](314_feature_hgraph_search_allocator.cpp) | Per-search scratch allocator on HGraph. |
| [`315_feature_hgraph_merge.cpp`](315_feature_hgraph_merge.cpp) | Merge multiple HGraph indexes (FGIM). |
| [`317_feature_get_detail_data.cpp`](317_feature_get_detail_data.cpp) | Introspect raw index detail data. |
| [`318_feature_tune.cpp`](318_feature_tune.cpp) | Online `Tune()` optimizer. |
| [`319_feature_get_memory_usage.cpp`](319_feature_get_memory_usage.cpp) | Live memory-usage reporting. |
| [`320_feature_extra_info.cpp`](320_feature_extra_info.cpp) | Attach per-vector extra info / payload. |
| [`322_feature_hgraph_brute_force_threshold.cpp`](322_feature_hgraph_brute_force_threshold.cpp) | HGraph search-time `brute_force_threshold`: automatically switch to an exact scan under highly selective filters. |
| [`324_feature_hgraph_mci_companion.cpp`](324_feature_hgraph_mci_companion.cpp) | Experimental HGraph MCI companion routing for selective filtered search. |
| [`324_feature_lazy_hgraph_extra_info.cpp`](324_feature_lazy_hgraph_extra_info.cpp) | LazyHGraph `extra_info` filtering across flat and graph phases. |
| [`325_feature_uring_io.cpp`](325_feature_uring_io.cpp) | Disk-backed HGraph search using the `uring_io` backend (with automatic `buffer_io` fallback). |
| [`326_feature_create_index_with_constraints.cpp`](326_feature_create_index_with_constraints.cpp) | Experimental `vsag::autotune` joint build-and-search tuning under recall constraints. |
| [`327_feature_autotune_existing_index.cpp`](327_feature_autotune_existing_index.cpp) | Experimental `vsag::autotune` search-parameter tuning on an already built index. |
| [`327_feature_search_reasoning.cpp`](327_feature_search_reasoning.cpp) | Inspect per-query search reasoning and diagnostic trace metadata. |
| [`328_feature_autotune_existing_pyramid.cpp`](328_feature_autotune_existing_pyramid.cpp) | Experimental `vsag::autotune` search tuning across existing `Pyramid` sub-index paths. |
| [`329_feature_ivf_precise_bucket.cpp`](329_feature_ivf_precise_bucket.cpp) | Disk-backed IVF precise codes using the bucket-aligned layout. |
| [`330_feature_search_statistics.cpp`](330_feature_search_statistics.cpp) | Read typed query statistics, use the compatible JSON view, and disable result statistics per request. |
| [`330_feature_timeout_search.cpp`](330_feature_timeout_search.cpp) | Per-query search timeout budget (`timeout_ms`) and partial-result handling. |
| [`332_feature_search_session.cpp`](332_feature_search_session.cpp) | Stateful iterative retrieval across multiple `Next` batches via `SearchSession`. |
| [`333_feature_hgraph_mci_clique_retirement.cpp`](333_feature_hgraph_mci_clique_retirement.cpp) | Add individual rows to an empty HGraph with MCI whole-clique retirement, restore a snapshot, and search the resumed index. |

### Persistence (`4xx`)

| File | What it shows |
| --- | --- |
| [`401_persistent_kv.cpp`](401_persistent_kv.cpp) | Serialize / deserialize against a key-value backend. |
| [`402_persistent_streaming.cpp`](402_persistent_streaming.cpp) | Streaming serialization for large indexes. |
| [`403_persistent_streaming_load.cpp`](403_persistent_streaming_load.cpp) | Static `Index::Load` from streaming serialization across index types. |
| [`404_persistent_streaming_load_hybrid.cpp`](404_persistent_streaming_load_hybrid.cpp) | Static `Index::Load` for a hybrid HGraph index with memory and disk-backed RaBitQ split codes. |
| [`405_persistent_streaming_transfer.cpp`](405_persistent_streaming_transfer.cpp) | Stream a serialized index directly across an in-memory channel into `Index::Load`. |
| [`406_feature_read_cache.cpp`](406_feature_read_cache.cpp) | Build HGraph with in-memory SQ8 codes, then restore and query disk-backed FP32 codes with a one-page read cache. See the [Disk-Backed Search guide](../../docs/docs/en/src/scenarios/disk_search.md#hgraph-in-memory-graph--on-disk-precise-reorder). |
| [`407_feature_ivf_read_cache.cpp`](407_feature_ivf_read_cache.cpp) | Disk-backed IVF precise codes accelerated by a bounded page read cache. |
| [`408_feature_reader_prefetch.cpp`](408_feature_reader_prefetch.cpp) | Optional `ReaderPrefetcher` implementation, public load parameter activation, and observable search-time hints. |
| [`409_person_agent.cpp`](409_person_agent.cpp) | Batch-add vectors with text and metadata to OSS and run a filtered search. |
| [`410_person_agent_recovery.cpp`](410_person_agent_recovery.cpp) | Recover an automatic snapshot and a later log entry in a separate process. |
| [`411_ivf_oss_centroids.cpp`](411_ivf_oss_centroids.cpp) | Train one global IVF centroid matrix from OSS shards, then initialize a worker index from it. |

The two [PersonAgent examples](../../docs/docs/en/src/scenarios/person_agent.md) require
`-DENABLE_PERSON_AGENT=ON` and `-DENABLE_EXAMPLES=ON`. For `410`, set `OSS_BUCKET`,
`OSS_REGION`, `OSS_PREFIX`, `OSS_ACCESS_KEY_ID` and `OSS_ACCESS_KEY_SECRET`. Choose a
fresh private prefix. The demo stores five rows under `$OSS_PREFIX/person-agent-demo`.
Use `write` for a normal exit or `crash` to skip destruction immediately after the last
confirmed write. Keep the same settings for `recover`.

```bash
cmake -S . -B build-agent -DENABLE_EXAMPLES=ON -DENABLE_PERSON_AGENT=ON
cmake --build build-agent --target 410_person_agent_recovery --parallel 4
./build-agent/examples/cpp/410_person_agent_recovery crash
./build-agent/examples/cpp/410_person_agent_recovery recover
```

For [shared IVF centroids](../../docs/docs/en/src/indexes/ivf.md), use the same build
flags and OSS environment. Set `OSS_PREFIX` to the directory containing the input
shards. Choose a new output key for each run. The positional arguments are dimension,
bucket count, format (`raw`, `fbin` or `fvecs`), output key and input keys.

```bash
cmake --build build-agent --target 411_ivf_oss_centroids --parallel 4
./build-agent/examples/cpp/411_ivf_oss_centroids 128 256 fbin models/v1.fbin part-00.fbin part-01.fbin
```

### Quantization (`5xx`)

| File | What it shows |
| --- | --- |
| [`501_quantization_transform.cpp`](501_quantization_transform.cpp) | Transform Quantizer (TQ) recipe. |
| [`502_quantization_saq.cpp`](502_quantization_saq.cpp) | Build and query HGraph with SAQ base codes and FP32 reordering. |

### Utilities (`6xx`)

| File | What it shows |
| --- | --- |
| [`601_utils_rpt_partition.cpp`](601_utils_rpt_partition.cpp) | Random projection tree (RPT) partitioning: split vectors into near-uniform buckets with `vsag::rpt_partition`. |

## Where to go next

- For the equivalent recipes in other languages, see
  [`examples/python/`](../python/) and [`examples/typescript/`](../typescript/).
- For deeper conceptual material, see the user guide at
  [https://vsag.io/docs/en/](https://vsag.io/docs/en/) or its in-repo source
  under [`docs/docs/en/src/`](../../docs/docs/en/src/).
