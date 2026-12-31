<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# Index Lifecycle and Updates

Index lifecycle APIs govern how you construct an index from scratch, stream incremental inserts and deletions, merge or clone shards, freeze read-only serving instances, and warm-start recurring snapshot rebuilds. Call `Build` when the full dataset is ready upfront, or pair `Train` with batched `Add` for streaming ingestion and call `SetImmutable()` once an instance transitions to read-only serving.

| Item | Details |
| --- | --- |
| Recommended workflow | `Build` for full-snapshot loads; `Train` + batched `Add` for streaming writes; `SetImmutable()` for read-only serving |
| Languages | C++17+ (`include/vsag/index.h`); Python 3.10+ (`pyvsag`: `build`, `add`, `remove`, `supports`) |
| Related | [HGraph](../indexes/hgraph.md), [Persistence and Loading](persistence.md), [Disk-Backed and Low-Memory Search](disk_search.md) |

## Operation support matrix

Each index implements a subset of the `vsag::Index` lifecycle surface (`include/vsag/index.h`); unsupported calls return `ErrorType::UNSUPPORTED_INDEX_OPERATION`.

| Index | `Build` | `Train` + `Add` | `Remove` | `UpdateId` / `Vector` / `Attr` | `Merge` | `Clone` / `ExportModel` | `SetImmutable` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [HGraph](../indexes/hgraph.md) (`"hgraph"`) | Yes | Yes | `MARK_REMOVE`, `FORCE_REMOVE` | All three | Yes | Both | Yes |
| [IVF](../indexes/ivf.md) (`"ivf"`) | Yes | Yes (except `pqfs` `Add`) | `MARK_REMOVE` only | `UpdateId`, `UpdateAttribute` | Yes | Both | — |
| [SINDI v2](../indexes/sindi_v2.md) (`"sindi_v2"`) | Yes | `Add` only (mutable `memory_io`) | — | `UpdateId` only | — | `Clone` only | Yes |
| [SIMQ](../indexes/simq.md) (`"simq"`) | Yes | `Add` after `Build` (non-split) | — | `UpdateId` only | — | — | Yes |
| [LazyHGraph](../indexes/lazy_hgraph.md) (`"lazy_hgraph"`) | Yes | `Add` from empty or built | Yes (physical while flat) | `UpdateVector` only | — | `Clone` only | — |
| [Pyramid](../indexes/pyramid.md) (`"pyramid"`) | Yes | Yes | `MARK_REMOVE` only | `UpdateId` only | — | Both | Yes |
| [BruteForce](../indexes/brute_force.md) (`"brute_force"`) | Yes | Yes | `MARK_REMOVE`, `FORCE_REMOVE` | All three | — | `Clone` only | — |
| [WARP](../indexes/warp.md) (`"warp"`) | Yes | Yes | `MARK_REMOVE` only | `UpdateId` only | — | `Clone` only | — |
| [SINDI](../indexes/sindi.md) (`"sindi"`, `[Legacy]`) | Yes | `Add` only (mutable mode) | `MARK_REMOVE` only | `UpdateId` only | — | — | Yes |

- **Capability probing**: Check optional flags at runtime with `index->CheckFeature(vsag::IndexFeature::SUPPORT_*)` (`include/vsag/index_features.h`) in C++ or `index.supports("<feature>")` in `pyvsag` (lowercased without the `SUPPORT_` prefix, such as `"add_after_build"`, `"delete_by_id"`, or `"clone"`).
- **Mode-specific exclusions**: Enabling `deduplicate_storage: true` on `hgraph` disables `FORCE_REMOVE`, `UpdateVector`, `Merge`, and `ImportCache`; fused RaBitQ and `user_defined_io` on `hgraph` also disable `Clone` and `ExportModel`. On `brute_force`, enabling `use_attribute_filter: true` disables `Remove`. On `[Legacy]` `sindi`, `UpdateVector` only validates subset compatibility without modifying postings.
- **Python (`pyvsag`) coverage**: `pyvsag.Index` binds `build`, `add`, `remove` (`MARK_REMOVE`), `check_id_exist`, `get_num_elements`, and `supports`. `Train`, `FORCE_REMOVE`, `Update*`, `Merge`, `Clone`, `ExportModel`, `SetImmutable`, and build-cache APIs are C++-only.

<a id="build-and-train"></a>

## Build vs. Train and Add

VSAG separates index construction into quantizer/partitioner fitting (`Train`) and vector insertion (`Add`), while `Build` executes both on one dataset.

| Workflow | API sequence | Fits encoders/centroids? | Best for |
| --- | --- | --- | --- |
| Bulk build | `Build(base)` | Yes | Full corpus available upfront; also unlocks batch `graph_type: "odescent"` on `hgraph` and `pyramid`. |
| Streaming ingestion | `Train(sample)` -> `Add(batch)` | Yes, on `sample` (`>= 512` vectors recommended) | Incremental streams or datasets too large to stage in one buffer (`examples/cpp/311_feature_train.cpp`). |
| Shared model across shards | `Train(sample)` -> `ExportModel()` -> `Clone()` | Yes, once for all shards | Partitioned `ivf`, `hgraph`, or `pyramid` shards sharing identical centroids and quantizer codebooks (`examples/cpp/310_feature_export_model.cpp`). |

- **When `Train` is required**: Uncompressed or half-precision types (`fp32`, `fp16`, `bf16`) require no training (`Train` is a no-op). Trained quantizers (`sq8`, `sq8_uniform`, `sq4_uniform`, `pq`, `pqfs`, `rabitq`, `saq`, `tq`) and `ivf` centroids must be fitted via `Build` or `Train` before `Add`. On `pyramid`, always call `Train` explicitly before `Add` on an empty index with a trained quantizer because `pyramid` does not set `IndexFeature::NEED_TRAIN`.
- **Duplicate IDs and `failed_ids`**: Both `Build` and `Add` return `tl::expected<std::vector<int64_t>, Error>` in C++ and `list[int]` in Python containing external IDs that were skipped. Duplicate IDs (already present in the index or repeated within the same batch) are skipped rather than overwritten and appear in this failed-ID vector.
- **Batch graph construction (`odescent`)**: On `hgraph` and `pyramid`, setting `"graph_type": "odescent"` in `index_param` replaces insertion-by-insertion `"nsw"` linking during `Build` with parallel NN-Descent refinement (`graph_iter_turn` default `30`, `neighbor_sample_rate` default `0.2`, `alpha` default `1.2`, `min_in_degree` default `1`, `build_block_size` default `10000`; see `examples/cpp/312_feature_odescent.cpp`). Query-time search parameters remain identical.

### Python (`pyvsag`) incremental ingestion example

In `pyvsag`, fit trained quantizers (`sq8`) by calling `build` on an initial representative batch, then append new batches with `add` and tombstone deleted IDs with `remove`:

```python
import numpy as np
import pyvsag

rng = np.random.default_rng(47)
dim = 128
params = {
    "dtype": "float32", "metric_type": "l2", "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8", "use_reorder": True,
        "precise_quantization_type": "fp16", "max_degree": 32, "ef_construction": 200,
    },
}
index = pyvsag.Index("hgraph", params)

init_vecs = rng.random((512, dim), dtype=np.float32)
assert index.build(init_vecs, np.arange(512, dtype=np.int64), 512, dim) == []
assert index.supports("add_after_build")

batch_vecs = rng.random((64, dim), dtype=np.float32)
batch_ids = np.arange(512, 576, dtype=np.int64)
batch_ids[-1] = 10  # duplicate of existing ID 10 -> skipped and returned
assert index.add(batch_vecs, batch_ids, 64, dim) == [10]

assert index.remove([0, 1]) == 2 and not index.check_id_exist(0)
ids, dists = index.knn_search(init_vecs[2], 5, {"hgraph": {"ef_search": 100}})
```

### C++17 `Train`, `ExportModel`, and streaming `Add` example

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kDim = 128, kSample = 512, kBatch = 256;
    std::vector<int64_t> sample_ids(kSample), batch_ids(kBatch);
    std::iota(sample_ids.begin(), sample_ids.end(), 0);
    std::iota(batch_ids.begin(), batch_ids.end(), 1000);
    batch_ids.back() = 1000;  // intentional duplicate ID
    std::vector<float> sample_vecs(kSample * kDim, 0.25F), batch_vecs(kBatch * kDim, 0.5F);

    const std::string params = R"({"dtype":"float32","metric_type":"l2","dim":128,
        "index_param":{"base_quantization_type":"sq8","use_reorder":true,
                       "precise_quantization_type":"fp16","max_degree":32,"ef_construction":200}})";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();

    // 1. Fit quantizers on a representative sample without inserting vectors.
    auto sample = vsag::Dataset::Make()->NumElements(kSample)->Dim(kDim)
                      ->Ids(sample_ids.data())->Float32Vectors(sample_vecs.data())->Owner(false);
    if (auto trained = index->Train(sample); !trained.has_value()) {
        std::cerr << trained.error().message << "\n";
        return 1;
    }
    auto sibling_model = index->ExportModel().value();  // empty pre-trained index for another shard
    (void)sibling_model;

    // 2. Stream a batch and inspect skipped duplicate IDs.
    auto batch = vsag::Dataset::Make()->NumElements(kBatch)->Dim(kDim)
                     ->Ids(batch_ids.data())->Float32Vectors(batch_vecs.data())->Owner(false);
    auto failed_ids = index->Add(batch).value();
    std::cout << "Inserted=" << index->GetNumElements()
              << " SkippedDuplicates=" << failed_ids.size() << "\n";
    return 0;
}
```

<a id="incremental-updates"></a>

## Incremental updates and deletion

### Deletion modes and snapshot persistence (`Remove`)

`Remove(id, mode)` and `Remove(ids, mode)` return `tl::expected<uint32_t, Error>` holding the count of removed vectors; nonexistent IDs are skipped and not counted (`examples/cpp/303_feature_remove.cpp`).

| Mode | Required configuration | Storage & snapshot behavior |
| --- | --- | --- |
| `RemoveMode::MARK_REMOVE` (default) | None (`support_remove: true` on `hgraph` adds edge-record delete version bits at `remove_flag_bit`). | Search skips marked IDs without freeing their storage. HGraph preserves these markers in snapshots with MCI or the [fused Ginger preset](../quantization/rabitq_split.md#pca-navigation). |
| `RemoveMode::FORCE_REMOVE` | `"support_force_remove": true` on `hgraph`; no flag needed on `brute_force` (without `use_attribute_filter`). | Physically removes vectors, repairs `hgraph` neighbor edges, compacts trailing slots, and persists cleanly across snapshots. Takes an exclusive write lock; batch IDs off the hot query path. |

- **Fused HGraph with [Ginger CSR](../quantization/rabitq_split.md#ginger-csr)** preserves marked deletions even with MCI disabled. After loading, searches still exclude the deleted ID. On a mutable index, you can reuse it by calling `Add` with a new vector. Only the new vector is eligible for results under that ID.
- **HGraph without MCI or Ginger CSR** keeps deletion markers only in memory. Marked IDs may reappear after saving and loading. Rebuild from live rows before saving, reapply deletions after loading, or use `RemoveMode::FORCE_REMOVE` with `support_force_remove: true` where supported. Fused HGraph does not support physical removal. Promoted generic `lazy` HGraph rejects `Serialize` and `Clone` when marked deletions exist.
- **Other index rules**: `ivf`, `pyramid`, `warp`, and `sindi` support `MARK_REMOVE` only (`ivf` rejects deleting partition medoid IDs). `lazy_hgraph` forces physical `FORCE_REMOVE` while in its flat phase so later graph promotion skips deleted slots, then delegates `mode` to `hgraph` after promotion.

### In-place vector, ID, and attribute updates

- **`UpdateVector(id, new_base, force_update = false)` -> `tl::expected<bool, Error>`**: Replaces a vector in place on `hgraph`, `lazy_hgraph`, and `brute_force` (`examples/cpp/305_feature_update.cpp`). On `hgraph`, `force_update = false` runs a graph neighborhood connectivity check and returns `false` without mutating the index when the new vector lies too far from the old neighborhood — fall back to `Remove` + `Add`. Passing `force_update = true` bypasses the connectivity check at the risk of lower recall. `brute_force` has no graph structure and always updates in place.
- **`UpdateId(old_id, new_id)` -> `tl::expected<bool, Error>`**: Renames an external label in the label table without moving vector data. Returns `true` on success, or an `Error` if `old_id` does not exist, `new_id` is already occupied, or `old_id` is an `ivf` medoid.
- **`UpdateAttribute(id, new_attrs)` / `UpdateAttribute(id, new_attrs, origin_attrs)` -> `tl::expected<void, Error>`**: Updates attribute inverted bitsets in place on `hgraph`, `ivf`, and `brute_force` created with `"use_attribute_filter": true` (see [Filtering and Hybrid Search](../advanced/filtered_search.md)). Passing `origin_attrs` avoids scanning unrelated attribute buckets when clearing previous values.

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

static vsag::AttributeSet MakeTierAttr(int32_t tier,
                                       std::vector<std::unique_ptr<vsag::Attribute>>& pool) {
    auto attr = std::make_unique<vsag::AttributeValue<int32_t>>();
    attr->name_ = "tier";
    attr->GetValue() = {tier};
    vsag::AttributeSet set{std::vector<vsag::Attribute*>{attr.get()}};
    pool.push_back(std::move(attr));
    return set;
}

int main() {
    vsag::init();
    constexpr int64_t kCount = 200, kDim = 64;
    std::vector<int64_t> ids(kCount);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vecs(kCount * kDim, 0.1F);
    std::vector<std::unique_ptr<vsag::Attribute>> pool;
    std::vector<vsag::AttributeSet> attrs(kCount);
    for (int64_t i = 0; i < kCount; ++i) {
        attrs[i] = MakeTierAttr(static_cast<int32_t>(i % 3), pool);
    }

    const std::string params = R"({"dtype":"float32","metric_type":"l2","dim":64,
        "index_param":{"base_quantization_type":"sq8","use_reorder":true,
                       "precise_quantization_type":"fp32","max_degree":16,"ef_construction":100,
                       "support_force_remove":true,"use_attribute_filter":true}})";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    auto base = vsag::Dataset::Make()->NumElements(kCount)->Dim(kDim)->Ids(ids.data())
                    ->Float32Vectors(vecs.data())->AttributeSets(attrs.data())->Owner(false);
    (void)index->Build(base).value();

    int64_t target_id = 42;
    std::vector<float> replacement(kDim, 0.5F);
    auto new_attr = MakeTierAttr(2, pool);
    auto upd = vsag::Dataset::Make()->NumElements(1)->Dim(kDim)->Ids(&target_id)
                   ->Float32Vectors(replacement.data())->AttributeSets(&new_attr)->Owner(false);

    auto upd_res = index->UpdateVector(target_id, upd, /*force_update=*/false);
    if (!upd_res.has_value()) {
        return 1;
    }
    if (!upd_res.value()) {  // rejected by connectivity check -> Remove + Add
        (void)index->Remove(target_id, vsag::RemoveMode::FORCE_REMOVE).value();
        (void)index->Add(upd).value();
    } else if (auto ar = index->UpdateAttribute(target_id, new_attr); !ar.has_value()) {
        return 1;
    }
    (void)index->UpdateId(/*old_id=*/10, /*new_id=*/10010).value();
    std::cout << "Removed="
              << index->Remove(std::vector<int64_t>{11, 12}, vsag::RemoveMode::FORCE_REMOVE).value()
              << "\n";
    return 0;
}
```

<a id="merging-and-freezing"></a>

## Merging, cloning, and immutable serving

- **Shard merging (`Merge(merge_units)` -> `tl::expected<void, Error>`)**: Supported on `hgraph` and `ivf` (`examples/cpp/315_feature_hgraph_merge.cpp`). Build compatible shards from one shared model (`Train` -> `ExportModel` -> `Clone`) so every shard uses identical quantizer parameters and `ivf` centroids. Each `vsag::MergeUnit` supplies a source `IndexPtr` and an `IdMapFunction` (`std::function<std::tuple<bool, int64_t>(int64_t)>`) returning `{keep, target_id}`. `hgraph` refines cross-shard edges with `"merge_strategy": "odescent"` (default) or `"fgim"` (`"fgim_refinement_iterations"`, default `4`, for homogeneous `float32`/`l2`/`fp32` graphs without deletions or attributes). On `ivf` configured with `graph_build_threshold > 0`, call `RebuildIVFBucketGraphs()` after `Add` or `Merge` to refresh per-bucket graphs.
- **Deep copy and model reuse (`Clone` / `ExportModel` -> `tl::expected<IndexPtr, Error>`)**: `Clone(allocator)` duplicates all vectors, graph edges, and trained parameters into an independent index, optionally backed by a separate `Allocator` (`examples/cpp/309_feature_clone.cpp`; see [Memory and resource management](../tuning/runtime_integration.md#memory-and-resource-management)). `ExportModel()` returns an empty index preserving trained quantizers and centroids without copying vector payloads.
- **Read-only freezing (`SetImmutable()` -> `tl::expected<void, Error>`)**: Permanently transitions `hgraph`, `sindi_v2`, `simq`, `pyramid`, and `sindi` into read-only serving mode. Subsequent `Build`, `Train`, `Add`, `Remove`, `Update*`, `Merge`, or `Tune` calls return `UNSUPPORTED_INDEX_OPERATION`. On `hgraph` and `pyramid`, `SetImmutable()` replaces per-node mutexes with no-op locks to eliminate lock contention under high query concurrency; on `simq`, it also releases build-only token-clustering buffers.
- **Concurrency and thread-safety contract**: Concurrent read queries (`KnnSearch`, `RangeSearch`, `SearchWithRequest`, `CalcDistanceById`) are thread-safe across all indexes (`SUPPORT_SEARCH_CONCURRENT`). Mixing concurrent reads with online writes is safe only when advertised by `CheckFeature` (for example `SUPPORT_ADD_SEARCH_CONCURRENT` on `hgraph` and `pyramid`, and `SUPPORT_ADD_SEARCH_DELETE_CONCURRENT`, `SUPPORT_UPDATE_VECTOR_CONCURRENT`, `SUPPORT_UPDATE_ID_CONCURRENT` on `hgraph`). `Build`, `Train`, `Merge`, `SetImmutable`, `Deserialize`, `ImportCache`, and `RebuildIVFBucketGraphs` require exclusive ownership with no concurrent readers or writers.

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kDim = 64, kShard = 300;
    std::vector<int64_t> ids(kShard * 2);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vecs(kShard * 2 * kDim, 0.2F);

    const std::string params = R"({"dtype":"float32","metric_type":"l2","dim":64,
        "index_param":{"base_quantization_type":"sq8","max_degree":24,"ef_construction":120}})";
    auto trainer = vsag::Factory::CreateIndex("hgraph", params).value();
    auto train_set = vsag::Dataset::Make()->NumElements(kShard * 2)->Dim(kDim)
                         ->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    if (auto tr = trainer->Train(train_set); !tr.has_value()) {
        return 1;
    }

    auto model = trainer->ExportModel().value();
    auto shard0 = model->Clone().value(), shard1 = model->Clone().value();
    (void)shard0->Build(vsag::Dataset::Make()->NumElements(kShard)->Dim(kDim)
                            ->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false)).value();
    (void)shard1->Build(vsag::Dataset::Make()->NumElements(kShard)->Dim(kDim)
                            ->Ids(ids.data() + kShard)
                            ->Float32Vectors(vecs.data() + kShard * kDim)->Owner(false)).value();

    std::vector<vsag::MergeUnit> units = {
        vsag::MergeUnit{shard1, [](int64_t id) { return std::make_tuple(true, id); }},
    };
    if (!shard0->Merge(units).has_value() || !shard0->SetImmutable().has_value()) {
        return 1;
    }
    std::cout << "Merged immutable elements=" << shard0->GetNumElements() << "\n";
    return 0;
}
```

<a id="build-cache"></a>

## Build acceleration cache (Tier 2/3)

For recurring full-snapshot rebuilds over mostly overlapping corpora, `hgraph` and `pyramid` can export graph-neighbor seeds from one `Build` via `ExportCache(out_stream)` and warm-start a subsequent `Build` on a fresh empty index via `ImportCache(in_stream)`. Build caches are construction accelerators, not searchable index files; persist serving snapshots with [Persistence and Loading](persistence.md).

- **Matching contract**: Attach stable, unique string identifiers via `Dataset::SourceID(const std::string*)` (`include/vsag/dataset.h`) on every build dataset and keep the `std::string` array alive until `Build` returns. Numeric `Dataset::Ids` and row order may change across snapshots; matched `SourceID` rows warm-start from cached neighbors while new or unmatched rows run normal refinement and a final serial connectivity-join pass.
- **Persisting `SourceID` across index serialization**: Source IDs are omitted from serialized indexes by default. Set `"persist_source_id": true` in `index_param` only when a deserialized index must later call `ExportCache()`.
- **Measuring cache hit rates**: Inspect `GetStats()` after the warm-started build for `build_cache_hit_rate`, `build_cache_hit_nodes`, and `build_cache_missed_nodes` (plus per-subgraph `build_cache_hit_memberships` on `pyramid`, or `skipped_reason` when the cache did not participate; see [Index Diagnosis](../tuning/diagnostics.md#index-diagnosis)).

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int WarmStartRebuild(const std::string& params, int64_t dim,
                     const std::vector<int64_t>& ids1, const std::vector<float>& vecs1,
                     const std::vector<std::string>& src1,
                     const std::vector<int64_t>& ids2, const std::vector<float>& vecs2,
                     const std::vector<std::string>& src2) {
    auto base1 = vsag::Dataset::Make()->NumElements(static_cast<int64_t>(ids1.size()))->Dim(dim)
                     ->Ids(ids1.data())->Float32Vectors(vecs1.data())
                     ->SourceID(src1.data())->Owner(false);
    auto idx1 = vsag::Factory::CreateIndex("hgraph", params).value();
    (void)idx1->Build(base1).value();
    {
        std::ofstream out("hgraph_build.cache", std::ios::binary);
        if (!idx1->ExportCache(out).has_value()) {
            return 1;
        }
    }

    auto idx2 = vsag::Factory::CreateIndex("hgraph", params).value();
    {
        std::ifstream in("hgraph_build.cache", std::ios::binary);
        if (!idx2->ImportCache(in).has_value()) {
            return 1;
        }
    }
    auto base2 = vsag::Dataset::Make()->NumElements(static_cast<int64_t>(ids2.size()))->Dim(dim)
                     ->Ids(ids2.data())->Float32Vectors(vecs2.data())
                     ->SourceID(src2.data())->Owner(false);
    (void)idx2->Build(base2).value();
    std::cout << idx2->GetStats() << "\n";
    return 0;
}
```

<a id="pipnn-reservoir-cache"></a>

### PiPNN reservoir cache (Tier 3, `[Experimental]`)

When `hgraph` or `pyramid` uses `"graph_type": "pipnn"` on dense `float32` input, `ExportCache` / `ImportCache` persist a versioned candidate-reservoir snapshot containing `SourceID` strings, 64-bit input content fingerprints, candidate IDs with BF16 distance keys, and pruned adjacency rows (`pyramid` matches caches per hierarchy name and node path while rebuilding routing overlays):

- **Eligibility and cold fallback**: Dimensions, metric, `max_degree`, random projection signature, and all PiPNN policy parameters must match. Unchanged rows reuse leaf reservoirs and valid adjacency (or fixed-`alpha` pruning certificates), while modified or added rows recompute leaf distances via rectangular GEMM. Half-precision (`float16` / `bfloat16`) inputs, `support_duplicate: true`, incompatible policies, missing/ambiguous `SourceID` values, or graphs with `< 80%` eligible rows fall back to cold PiPNN construction.
- **Memory and serialization lifecycle**: The reservoir snapshot remains in memory after `Build` (proportional to `num_elements * reservoir_size`, reported as `pipnn_build_cache` in `GetMemoryUsageDetail()`). Standard index serialization does **not** retain PiPNN reservoirs even when `persist_source_id: true` is set, and post-build mutations do not regenerate them — call `ExportCache` directly after batch `Build` and keep cache files within the same trusted boundary as index snapshots.
- **Diagnostics**: `GetStats()` reports `build_cache_hit_nodes`, `build_cache_hit_rate`, `pipnn_build.reused_graph_rows` (`0` when `pipnn_cng_reverse` is enabled because only candidate reservoirs are reused), `pipnn_build.certificate_rows`, and `pipnn_build.phase_seconds`.

## Constraints and pitfalls

- **Duplicate IDs are never overwritten**: `Build` and `Add` skip duplicate external IDs and return them in the failed-ID list. Call `UpdateVector` or `Remove` followed by `Add` to replace an existing record.
- **`MARK_REMOVE` does not persist across ordinary `hgraph` snapshots**: Reloading a serialized ordinary `hgraph` restores `MARK_REMOVE` rows to search results, and promoted `lazy` HGraph refuses `Serialize` and `Clone` while tombstones exist. Enable `"support_force_remove": true` and pass `RemoveMode::FORCE_REMOVE` when deletions must survive serialization and reclaim memory.
- **Handle `UpdateVector` connectivity rejections**: Always check both `res.has_value()` (operation error) and `res.value()` (`false` when `hgraph` rejects a distant in-place replacement), falling back to `Remove` + `Add` when `res.value()` is `false`.
- **`SetImmutable()` is one-way**: Once frozen, an index rejects all mutations and tuning calls; clone or serialize before calling `SetImmutable()` if a mutable branch is still needed.
- **Build-cache preconditions**: Call `ImportCache` on an empty compatible index before `Build`, pass the complete current snapshot with `Dataset::SourceID` set, and do not combine `ImportCache` with `"deduplicate_storage": true`.
