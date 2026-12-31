<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 索引生命周期与增量更新

索引生命周期接口覆盖从初始化建库、流式追加与删除、分片合并与深拷贝，到只读服务冻结以及周期性快照温启动重建的全流程。全量数据就绪时优先调用 `Build` 一次性构建；流式写入场景使用 `Train` 配合分批 `Add`，并在实例切换为只读检索服务前调用 `SetImmutable()`。

| 速览项 | 说明 |
| --- | --- |
| 推荐用法 | 全量导入使用 `Build`；流式写入使用 `Train` + 分批 `Add`；只读服务调用 `SetImmutable()` |
| 语言支持 | C++17+（`include/vsag/index.h`）；Python 3.10+（`pyvsag`：`build`、`add`、`remove`、`supports`） |
| 相关文档 | [HGraph](../indexes/hgraph.md)、[持久化与加载](persistence.md)、[磁盘与低内存检索](disk_search.md) |

## 各索引生命周期能力矩阵

不同索引实现了 `vsag::Index`（`include/vsag/index.h`）生命周期接口的子集；调用未支持的操作会返回 `ErrorType::UNSUPPORTED_INDEX_OPERATION`。

| 索引 | `Build` | `Train` + `Add` | `Remove` | `UpdateId` / `Vector` / `Attr` | `Merge` | `Clone` / `ExportModel` | `SetImmutable` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [HGraph](../indexes/hgraph.md)（`"hgraph"`） | 支持 | 支持 | `MARK_REMOVE`、`FORCE_REMOVE` | 全部支持 | 支持 | 均支持 | 支持 |
| [IVF](../indexes/ivf.md)（`"ivf"`） | 支持 | 支持（`pqfs` 不支持 `Add`） | 仅 `MARK_REMOVE` | `UpdateId`、`UpdateAttribute` | 支持 | 均支持 | — |
| [SINDI v2](../indexes/sindi_v2.md)（`"sindi_v2"`） | 支持 | 仅 `Add`（可变 `memory_io`） | — | 仅 `UpdateId` | — | 仅 `Clone` | 支持 |
| [SIMQ](../indexes/simq.md)（`"simq"`） | 支持 | `Build` 后可 `Add`（非拆分存储） | — | 仅 `UpdateId` | — | — | 支持 |
| [LazyHGraph](../indexes/lazy_hgraph.md)（`"lazy_hgraph"`） | 支持 | 空索引或已构建后均可 `Add` | 支持（平坦阶段为物理删除） | 仅 `UpdateVector` | — | 仅 `Clone` | — |
| [Pyramid](../indexes/pyramid.md)（`"pyramid"`） | 支持 | 支持 | 仅 `MARK_REMOVE` | 仅 `UpdateId` | — | 均支持 | 支持 |
| [BruteForce](../indexes/brute_force.md)（`"brute_force"`） | 支持 | 支持 | `MARK_REMOVE`、`FORCE_REMOVE` | 全部支持 | — | 仅 `Clone` | — |
| [WARP](../indexes/warp.md)（`"warp"`） | 支持 | 支持 | 仅 `MARK_REMOVE` | 仅 `UpdateId` | — | 仅 `Clone` | — |
| [SINDI](../indexes/sindi.md)（`"sindi"`，`[Legacy]`） | 支持 | 仅 `Add`（可变模式） | 仅 `MARK_REMOVE` | 仅 `UpdateId` | — | — | 支持 |

- **运行时能力探测**：C++ 可调用 `index->CheckFeature(vsag::IndexFeature::SUPPORT_*)`（`include/vsag/index_features.h`），Python 可调用 `index.supports("<feature>")`（去掉 `SUPPORT_` 前缀并转为小写，例如 `"add_after_build"`、`"delete_by_id"`、`"clone"`）。
- **特定配置互斥项**：`hgraph` 开启 `deduplicate_storage: true` 后会禁用 `FORCE_REMOVE`、`UpdateVector`、`Merge` 与 `ImportCache`；融合 RaBitQ 或 `user_defined_io` 下同样禁用 `Clone` 与 `ExportModel`。`brute_force` 开启 `use_attribute_filter: true` 后不支持 `Remove`。`[Legacy]` `sindi` 的 `UpdateVector` 仅校验子集包含关系，不会改写倒排链。
- **Python（`pyvsag`）覆盖范围**：`pyvsag.Index` 提供 `build`、`add`、`remove`（`MARK_REMOVE`）、`check_id_exist`、`get_num_elements` 与 `supports`；`Train`、`FORCE_REMOVE`、`Update*`、`Merge`、`Clone`、`ExportModel`、`SetImmutable` 与构建缓存接口仅在 C++ 中提供。

<a id="构建与训练"></a>

## 一次性构建与先训练后写入

VSAG 将索引构建拆分为编码器/分区器拟合（`Train`）与向量写入（`Add`）两步；`Build` 则在同一批数据上依次执行这两步。

| 构建模式 | 调用顺序 | 是否拟合编码器/聚类中心 | 适用场景 |
| --- | --- | --- | --- |
| 全量一次性构建 | `Build(base)` | 是 | 完整语料已就绪；同时可在 `hgraph` 与 `pyramid` 上启用 `graph_type: "odescent"` 批量构图。 |
| 抽样训练 + 流式写入 | `Train(sample)` -> `Add(batch)` | 是，在 `sample` 上拟合（建议 `>= 512` 条） | 数据持续到达或全量数据无法一次装入单块缓冲区（见 `examples/cpp/311_feature_train.cpp`）。 |
| 跨分片复用训练模型 | `Train(sample)` -> `ExportModel()` -> `Clone()` | 是，训练一次供多分片共享 | 多个 `ivf`、`hgraph` 或 `pyramid` 分片共享同一套聚类中心与量化码本（见 `examples/cpp/310_feature_export_model.cpp`）。 |

- **何时必须显式调用 `Train`**：未压缩或半精度直存类型（`fp32`、`fp16`、`bf16`）无需训练（调用 `Train` 为无副作用空操作）。带训练参数的量化器（`sq8`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`、`saq`、`tq`）以及 `ivf` 聚类中心，必须在首次 `Add` 前通过 `Build` 或 `Train` 完成拟合。`pyramid` 不会置位 `IndexFeature::NEED_TRAIN`，在空索引上配合需训练量化器做增量 `Add` 前请务必显式调用 `Train`。
- **重复 ID 与 `failed_ids` 处理**：`Build` 与 `Add` 在 C++ 中返回 `tl::expected<std::vector<int64_t>, Error>`，在 Python 中返回 `list[int]`，记录被跳过而未写入的外部 ID。已存在于索引中或同一批次内重复出现的 ID 不会被覆盖，而是直接跳过并写入该列表。
- **批量构图算法（`odescent`）**：在 `hgraph` 或 `pyramid` 的 `index_param` 中设置 `"graph_type": "odescent"`，会在 `Build` 阶段用多核并行的 NN-Descent 候选交换迭代替代默认的逐点 `"nsw"` 插入（`graph_iter_turn` 默认 `30`、`neighbor_sample_rate` 默认 `0.2`、`alpha` 默认 `1.2`、`min_in_degree` 默认 `1`、`build_block_size` 默认 `10000`，详见 `examples/cpp/312_feature_odescent.cpp`），查询期参数保持不变。

### Python（`pyvsag`）增量写入与删除示例

在 `pyvsag` 中使用需训练的量化器（如 `sq8`）时，先在首批代表性数据上调用 `build` 完成训练与首批入库，再通过 `add` 持续追加批次、用 `remove` 标记删除：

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
batch_ids[-1] = 10  # 与已有 ID 10 冲突，会被跳过并返回在失败列表中
assert index.add(batch_vecs, batch_ids, 64, dim) == [10]

assert index.remove([0, 1]) == 2 and not index.check_id_exist(0)
ids, dists = index.knn_search(init_vecs[2], 5, {"hgraph": {"ef_search": 100}})
```

### C++17 `Train`、`ExportModel` 与流式 `Add` 示例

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
    batch_ids.back() = 1000;  // 构造同批次重复 ID
    std::vector<float> sample_vecs(kSample * kDim, 0.25F), batch_vecs(kBatch * kDim, 0.5F);

    const std::string params = R"({"dtype":"float32","metric_type":"l2","dim":128,
        "index_param":{"base_quantization_type":"sq8","use_reorder":true,
                       "precise_quantization_type":"fp16","max_degree":32,"ef_construction":200}})";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();

    // 1. 在代表性样本上拟合量化器，不向索引写入样本向量
    auto sample = vsag::Dataset::Make()->NumElements(kSample)->Dim(kDim)
                      ->Ids(sample_ids.data())->Float32Vectors(sample_vecs.data())->Owner(false);
    if (auto trained = index->Train(sample); !trained.has_value()) {
        std::cerr << trained.error().message << "\n";
        return 1;
    }
    auto sibling_model = index->ExportModel().value();  // 导出共享训练状态的空模型供其他分片使用
    (void)sibling_model;

    // 2. 分批流式追加向量并检查被跳过的重复 ID
    auto batch = vsag::Dataset::Make()->NumElements(kBatch)->Dim(kDim)
                     ->Ids(batch_ids.data())->Float32Vectors(batch_vecs.data())->Owner(false);
    auto failed_ids = index->Add(batch).value();
    std::cout << "Inserted=" << index->GetNumElements()
              << " SkippedDuplicates=" << failed_ids.size() << "\n";
    return 0;
}
```

## 增量更新与删除

### 删除模式与快照持久性（`Remove`）

`Remove(id, mode)` 与 `Remove(ids, mode)` 返回 `tl::expected<uint32_t, Error>`，表示本次实际删除的向量条数；原本不存在的 ID 会被跳过且不计入返回值（见 `examples/cpp/303_feature_remove.cpp`）。

| 删除模式 | 所需构建配置 | 存储回收与快照行为 |
| --- | --- | --- |
| `RemoveMode::MARK_REMOVE`（默认） | 无需额外开关（`hgraph` 的 `support_remove: true` 配合 `remove_flag_bit` 在图边记录中启用节点删除版本位）。 | 查询跳过已标记的 ID，底层存储仍然保留。使用 MCI 或 [Ginger 融合预设](../quantization/rabitq_split.md#pca-navigation) 的 HGraph 快照会保存删除标记。 |
| `RemoveMode::FORCE_REMOVE` | `hgraph` 需开启 `"support_force_remove": true`；`brute_force`（未开启 `use_attribute_filter`）无需额外开关。 | 物理移除向量、修复 `hgraph` 邻居边并收缩尾部槽位，删除状态可随快照持久化；执行时持有独占写锁，建议离线或低峰期批量调用。 |

- **采用 [Ginger CSR](../quantization/rabitq_split.md#ginger-csr) 的融合 HGraph** 即使关闭 MCI 也会保存删除标记。重载后查询仍会排除已删除的 ID。如果索引可写，可以调用 `Add` 为新向量复用该 ID。此后只有新向量能以该 ID 出现在结果中。
- **未启用 MCI 且未使用 Ginger CSR 的 HGraph** 仅在内存中记录删除标记，保存并重载后仍可能检索到已删除的 ID。可在保存前用存活数据重建索引，或在加载后重新执行删除。支持物理删除的配置也可开启 `support_force_remove: true` 并使用 `RemoveMode::FORCE_REMOVE`。融合 HGraph 不支持物理删除。通用 `lazy` 索引升级为 HGraph 后，若仍有删除标记，会拒绝 `Serialize` 与 `Clone`。
- **其他索引的删除规则**：`ivf`、`pyramid`、`warp` 与 `sindi` 仅支持 `MARK_REMOVE`（其中 `ivf` 禁止删除分区中心点 medoid ID）。`lazy_hgraph` 在平坦阶段固定执行物理 `FORCE_REMOVE` 以免后续升图混入墓碑，升级为 `hgraph` 后按传入的 `mode` 执行。

### 原地更新向量、ID 与属性

- **`UpdateVector(id, new_base, force_update = false)` -> `tl::expected<bool, Error>`**：在 `hgraph`、`lazy_hgraph` 与 `brute_force` 上原地替换已有 ID 的向量（见 `examples/cpp/305_feature_update.cpp`）。在 `hgraph` 上，默认 `force_update = false` 会执行图邻域连通性检查：若新向量偏离原邻域过远导致图质量下降，会返回 `false` 且不修改索引，调用方应回退为 `Remove` + `Add`；`force_update = true` 会跳过检查强制写入，但可能拉低召回率。`brute_force` 无图结构，始终直接替换。
- **`UpdateId(old_id, new_id)` -> `tl::expected<bool, Error>`**：仅修改标签表中的外部 ID 映射而不搬移底层向量。成功时返回 `true`；若 `old_id` 不存在、`new_id` 已被占用或 `old_id` 为 `ivf` medoid，则返回 `Error`。
- **`UpdateAttribute(id, new_attrs)` / `UpdateAttribute(id, new_attrs, origin_attrs)` -> `tl::expected<void, Error>`**：在开启 `"use_attribute_filter": true` 的 `hgraph`、`ivf` 与 `brute_force` 上原地更新属性倒排位图（详见[过滤与混合搜索](../advanced/filtered_search.md)）。传入 `origin_attrs` 可直接定位旧属性值并跳过无关属性桶扫描。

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
    if (!upd_res.value()) {  // 连通性检查拒绝 -> 回退为物理删除再重新写入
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

<a id="合并克隆与只读冻结"></a>

## 索引合并、模型复用与只读冻结

- **分片合并（`Merge(merge_units)` -> `tl::expected<void, Error>`）**：`hgraph` 与 `ivf` 支持将多个同构分片合并进目标索引（见 `examples/cpp/315_feature_hgraph_merge.cpp`）。合并前应通过同一预训练模型（`Train` -> `ExportModel` -> `Clone`）构建各分片，确保量化参数与 `ivf` 聚类中心完全一致。每个 `vsag::MergeUnit` 包含源分片 `IndexPtr` 与 `IdMapFunction`（`std::function<std::tuple<bool, int64_t>(int64_t)>`，返回 `{是否保留, 目标ID}`）。`hgraph` 支持 `"merge_strategy": "odescent"`（默认）或 `"fgim"`（通过 `"fgim_refinement_iterations"` 控制精修轮数，默认 `4`，适用于无删除且无属性的同构 `float32`/`l2`/`fp32` 图）。开启 `graph_build_threshold > 0` 的 `ivf` 在执行 `Add` 或 `Merge` 后，需调用 `RebuildIVFBucketGraphs()` 重建桶内子图。
- **深拷贝与模型导出（`Clone` / `ExportModel` -> `tl::expected<IndexPtr, Error>`）**：`Clone(allocator)` 复制完整向量、图结构与训练状态生成独立索引，并可绑定独立 `Allocator`（见 `examples/cpp/309_feature_clone.cpp` 与[内存与资源管理](../tuning/runtime_integration.md#内存与资源管理)）；`ExportModel()` 仅复制训练好的量化码本与聚类中心，返回不含向量的空索引。
- **只读服务冻结（`SetImmutable()` -> `tl::expected<void, Error>`）**：将 `hgraph`、`sindi_v2`、`simq`、`pyramid` 或 `sindi` 永久切换为只读状态，后续调用 `Build`、`Train`、`Add`、`Remove`、`Update*`、`Merge` 或 `Tune` 均返回 `UNSUPPORTED_INDEX_OPERATION`。冻结后，`hgraph` 与 `pyramid` 会将逐节点读写锁替换为空锁以消除高并发检索锁竞争；`simq` 还会释放仅供动态分裂使用的聚类辅助缓冲区。
- **并发与线程安全契约**：所有索引均支持多线程并发只读检索（`SUPPORT_SEARCH_CONCURRENT`）。读写混合并发仅在 `CheckFeature` 声明对应标志时受保证（如 `hgraph` 与 `pyramid` 支持 `SUPPORT_ADD_SEARCH_CONCURRENT`，`hgraph` 同时支持 `SUPPORT_ADD_SEARCH_DELETE_CONCURRENT`、`SUPPORT_UPDATE_VECTOR_CONCURRENT` 与 `SUPPORT_UPDATE_ID_CONCURRENT`）。`Build`、`Train`、`Merge`、`SetImmutable`、`Deserialize`、`ImportCache` 与 `RebuildIVFBucketGraphs` 必须独占索引实例，调用期间不得与任何读写操作并发执行。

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

<a id="构建缓存"></a>

## 图构建缓存（Tier 2/3）

针对数据高度重叠的周期性全量重建任务，`hgraph` 与 `pyramid` 支持在一次 `Build` 后通过 `ExportCache(out_stream)` 导出图邻居种子，并在下一次重建前通过 `ImportCache(in_stream)` 导入全新的空索引以温启动 `Build`。构建缓存仅用于加速构图，本身不可直接检索；持久化线上可检索快照请使用[持久化与加载](persistence.md)。

- **跨快照匹配契约**：每次 `Build` 均需通过 `Dataset::SourceID(const std::string*)`（`include/vsag/dataset.h`）传入稳定且唯一的业务字符串 ID，并在 `Build` 返回前保持 `std::string` 数组存活。不同快照间的数值型 `Dataset::Ids` 与行顺序均可变化；命中 `SourceID` 的记录直接从缓存邻居温启动，新增或未命中记录走常规构图精修与末尾串行连通性接入。
- **随索引序列化保留 `SourceID`**：序列化默认不写入 `SourceID` 表；仅当反序列化恢复后的索引仍需调用 `ExportCache()` 时，才需在 `index_param` 中开启 `"persist_source_id": true`。
- **缓存命中率观测**：温启动构建完成后调用 `GetStats()`，可查看 `build_cache_hit_rate`、`build_cache_hit_nodes` 与 `build_cache_missed_nodes`（`pyramid` 还会输出按子图统计的 `build_cache_hit_memberships`；若缓存未生效则输出 `skipped_reason`，详见[索引诊断](../tuning/diagnostics.md#索引诊断)）。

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

<a id="pipnn-reservoir-缓存"></a>

### PiPNN reservoir 缓存（Tier 3，`[Experimental]`）

当 `hgraph` 或 `pyramid` 在稠密 `float32` 输入上启用 `"graph_type": "pipnn"` 时，`ExportCache` / `ImportCache` 会读写带版本号的候选池（reservoir）快照，内含 `SourceID`、原始输入的 64 位指纹、候选 ID 与 BF16 距离键以及剪枝后的最终邻接边（`pyramid` 按层级树名称与节点路径分别匹配缓存，并正常重建路由层）：

- **复用条件与冷构建回退**：维度、距离度量、`max_degree`、随机投影签名与全部 PiPNN 策略参数必须完全一致。未变化行直接跳过叶内 Top-K 并复用有效邻接表（或固定 `alpha` 的剪枝证明），新增或内容变化行通过矩形 GEMM 重算叶内距离。半精度（`float16` / `bfloat16`）输入、`support_duplicate: true`、策略不兼容、`SourceID` 缺失或冲突，以及单图可复用行低于 `80%` 时，均自动回退为 PiPNN 冷构建。
- **内存占用与序列化边界**：reservoir 快照在 `Build` 完成后保留于内存中（开销与 `点数 * reservoir_size` 成正比，在 `GetMemoryUsageDetail()` 中记为 `pipnn_build_cache`）。常规索引序列化即便开启 `persist_source_id: true` 也**不会**保存 PiPNN reservoir，且构建后的增删改不会刷新 reservoir——请在批量 `Build` 后立即调用 `ExportCache` 单独落盘，并将缓存文件置于与索引快照相同的可信存储边界内。
- **统计指标**：`GetStats()` 输出 `build_cache_hit_nodes`、`build_cache_hit_rate`、`pipnn_build.reused_graph_rows`（开启 `pipnn_cng_reverse` 时仅复用候选池，该值为 `0`）、`pipnn_build.certificate_rows` 与 `pipnn_build.phase_seconds`。

## 常见约束

- **重复 ID 不会覆盖旧数据**：`Build` 与 `Add` 遇到已存在的外部 ID 时会跳过并将其放入返回的失败 ID 列表；替换已有记录请调用 `UpdateVector`，或先 `Remove` 再 `Add`。
- **常规 `hgraph` 的 `MARK_REMOVE` 不跨快照持久化**：将常规 `hgraph` 序列化后重新加载会让 `MARK_REMOVE` 墓碑失效，且已升图的 `lazy` HGraph 在含墓碑时拒绝 `Serialize` 与 `Clone`。需要跨快照保留删除结果并回收内存时，请开启 `"support_force_remove": true` 并传入 `RemoveMode::FORCE_REMOVE`。
- **检查 `UpdateVector` 的连通性拒绝返回值**：调用后须同时检查 `res.has_value()`（接口报错）与 `res.value()`（在 `hgraph` 上返回 `false` 表示新旧向量距离过远而被拒绝），返回 `false` 时应回退为 `Remove` + `Add`。
- **`SetImmutable()` 不可逆**：冻结后的索引会拒绝一切增删改与调优操作；若后续仍需可变分支，请在调用 `SetImmutable()` 前先完成序列化或 `Clone()`。
- **构建缓存前置条件**：必须在空索引调用 `Build` 之前执行 `ImportCache`，每次传入携带 `Dataset::SourceID` 的完整当前快照，且不可与 `"deduplicate_storage": true` 同时开启。
