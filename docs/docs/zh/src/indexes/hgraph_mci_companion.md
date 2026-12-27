<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp
-->

# HGraph MCI 伴随索引（实验性）

极大团伴随索引（Maximal Clique Index，MCI）是挂载在 [HGraph](hgraph.md)（`"hgraph"`）之上的 `[Experimental]` 稠密团结构扩展，专为高选择性（极低通过率）的 ID 过滤 KNN 检索设计。它直接复用 HGraph 的底层向量存储，当过滤器的 `Filter::ValidRatio()` 低于 `hgraph_valid_ratio_threshold` 时，自动将查询切换至稠密局部团遍历以避免稀疏图边断连。

> [!NOTE]
> **`[Experimental]`（实验性，Tier 3）** — MCI 不是独立索引名称；创建时仍使用 `"hgraph"` 并设置 `"use_mci": true`。常规过滤场景请优先评估标准 HGraph 过滤遍历与 `brute_force_threshold` 平扫回退（见[过滤与混合搜索](../advanced/filtered_search.md)），上线 MCI 前请实测其额外的构团内存与增删维护开销。

| 能力项 | 取值 |
| --- | --- |
| 宿主索引工厂 | `"hgraph"` 搭配 `"use_mci": true`（或配置任意非零 `mci_*` 构建参数） |
| 层级 / 状态 | Tier 3 — `[Experimental]` |
| 支持的检索路径 | 携带 `vsag::Filter`（提供 `ValidRatio()` 提示）、`Bitset` 或回调函数的单请求 `KnnSearch` |
| 增删改维护 | `Build`、`Add`（增量入团/构团 + 可选单条整团淘汰）、`Remove`（`MARK_REMOVE` 与 `FORCE_REMOVE`） |
| 持久化接口 | 仅支持 `Serialize` / `Deserialize`（**不支持** `SerializeStreaming` 与 `Index::Load`） |
| 可运行示例 | `examples/cpp/324_feature_hgraph_mci_companion.cpp`、`examples/cpp/333_feature_hgraph_mci_clique_retirement.cpp` |

## 适用场景与选型边界

- **按需评估 MCI**：仅当 `"hgraph"` 长期承担极低通过率（例如通过率 `1%`–`5%`）的 ID 过滤 `KnnSearch`，普通稀疏图边频繁被过滤截断，且合格候选集规模又过大导致平扫过慢时启用。
- **优先保持标准 [HGraph](hgraph.md)**：中等通过率（`> 10%`）直接使用默认 `skip_ratio`（`0.2`）；合格向量极少时直接配置 `brute_force_threshold`（如 `0.01`–`0.05`）切换精确平扫。
- **结构化或层级前缀过滤**：多字段标量表达式请使用[属性过滤](../advanced/filtered_search.md)；`/` 层级路径前缀隔离请使用 **[Pyramid](pyramid.md)**。

## 快速示例

```cpp
#include <vsag/filter.h>
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
class ModuloFilter : public vsag::Filter {
public:
    ModuloFilter(int64_t divisor, int64_t total) : divisor_(divisor), total_(total) {
        for (int64_t id = 0; id < total_; ++id) {
            if (CheckValid(id)) {
                valid_ids_.push_back(id);
            }
        }
    }
    [[nodiscard]] bool CheckValid(int64_t id) const override {
        return id >= 0 && (id % divisor_ == 0);
    }
    [[nodiscard]] float ValidRatio() const override {
        return static_cast<float>(valid_ids_.size()) / static_cast<float>(total_);
    }
    void GetValidIds(const int64_t** ids, int64_t& count) const override {
        *ids = valid_ids_.data();
        count = static_cast<int64_t>(valid_ids_.size());
    }

private:
    int64_t divisor_;
    int64_t total_;
    std::vector<int64_t> valid_ids_;
};
}  // namespace

int main() {
    vsag::init();
    constexpr int64_t dim = 32;
    constexpr int64_t num_vectors = 256;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.25F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    const std::string build_json = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 200,
            "support_force_remove": true,
            "use_mci": true,
            "mci_mcs": 100,
            "mci_clique_max": 30,
            "mci_alpha": 1.2
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_json).value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(num_vectors)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    index->Build(base).value();
    index->Remove({0, 50}, vsag::RemoveMode::FORCE_REMOVE).value();

    auto filter = std::make_shared<ModuloFilter>(/*divisor=*/25, num_vectors);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    const std::string search_json = R"({
        "hgraph": {
            "ef_search": 120,
            "use_mci": true,
            "hgraph_valid_ratio_threshold": 0.1
        }
    })";
    auto res = index->KnnSearch(query, /*k=*/5, search_json, filter).value();
    std::cout << "hits=" << res->GetDim() << "\n";
    return 0;
}
```

## 构建与增量维护参数

所有 MCI 构建与增量维护参数均直接平铺在 `index_param` 内（与常规 [HGraph 构建参数](hgraph.md#构建参数)同级）。设置 `"use_mci": true` 或提供任意 MCI 构建键（仅设置 `"mci_clique_retirement_interval": 0` 除外）即可启用伴随索引。

### 全量构团参数（`index_param`）

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `use_mci` | bool | `false` | 在 HGraph 内启用 MCI 伴随索引，未指定的 `mci_*` 项采用默认值。 |
| `mci_mcs` | uint64 | `200` | 构团阶段每个节点考察的候选近邻数上限（正整数）。 |
| `mci_clique_max` | uint64 | `50` | 全量构建保留极大团的最小成员数门槛（`>= 1`，团完整保存，属下限而非上限）。 |
| `mci_alpha` | float | `1.2` | 构团距离扩张与剪枝系数（`>= 1.0`）。 |
| `mci_knng_source` | string | `"hgraph"` | 全量构团使用的近邻图来源：`"hgraph"`（复用底层图）或 `"odescent"`（独立构图）。 |
| `mci_clique_activation_order` | bool | `false` | 全量构建后按新增 KNN 覆盖度贪心重排每点的所属团顺序（`<= 32` 项保持原序）。 |

### 增量 `Add` 与 `Remove` 维护参数（`index_param`）

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `mci_clique_retirement_interval` | uint64 | `0` | 单条 `Add` 使物理行数达到该间隔整数倍时淘汰冗余整团（`0` 关闭，`1` 表示逐条检查）。 |
| `mci_incremental_join_ratio_threshold` | float | `0.6` | 增量并入已有团所需的候选重叠比例 `\|KNN ∩ C\| / \|C\|`，范围 `[0.0, 1.0]`。 |
| `mci_incremental_degree_min` | uint64 | `50` | 增量去重邻居度数目标公式中的正整数下限（`>= 1`）。 |
| `mci_incremental_degree_n_divisor` | uint64 | `10000` | 增量度数目标公式中存活向量规模项 `N / divisor` 的正整数除数。 |
| `mci_incremental_degree_mcs_divisor` | uint64 | `2` | 增量度数目标公式中候选规模项 `mci_mcs / divisor` 的正整数除数。 |
| `mci_incremental_clique_max` | uint64 | `50` | 增量入团与新建团的成员数上限（`>= 2`；开启整团淘汰时作单条构团初始门槛）。 |
| `mci_delete_clique_size_threshold` | uint64 | `30` | 删除批次结束后，受影响团剩余存活成员数严格小于该正整数时整团废弃。 |
| `mci_delete_node_mct_threshold` | uint64 | `3` | 被废弃团的存活成员中，预计剩余有效覆盖团数严格小于该正整数时触发修复。 |

### 增量度数停止目标公式

在增量 `Add` 与删除后存活点修复阶段，MCI 将节点的“度数”定义为覆盖该点的所有有效团中其他存活成员的去重并集大小（既非 HGraph 出度，也非所属团数）。并入已有团与新建局部团达到以下目标度数时停止：

```text
target = (N <= 1) ? 0
       : min(N - 1,
             max(mci_incremental_degree_min,
                 min(N / mci_incremental_degree_n_divisor,
                     mci_mcs / mci_incremental_degree_mcs_divisor)))
```

其中 `N` 为当前存活向量总数（含已完成图插入的 `Add` 批次，扣除已标记删除的向量），整数除法向下取整。并入完整大团可能超过 `target`，候选耗尽或扩张无进展时则允许低于 `target` 结束。

> [!WARNING]
> **已移除旧参数 `mci_incremental_added_mct`**：旧版按团数限制的 `mci_incremental_added_mct` 已被彻底移除且**不会**被静默忽略；保留在 `index_param` 中会导致创建索引直接报错 `invalid config param: mci_incremental_added_mct`。请删除该键，改用 `mci_incremental_degree_min`、`mci_incremental_degree_n_divisor` 与 `mci_incremental_degree_mcs_divisor`，并用新配置重建历史快照。

## 搜索参数

MCI 路由与混合遍历参数位于搜索 JSON 的 `"hgraph"` 对象下（旧键 `mci_seed_count` 已废弃，请使用 `mci_seed_ratio`）：

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `ef_search` | int64 | 必填 | 搜索候选队列宽度（`>= 1`）。 |
| `use_mci` | bool | `true` | 在已构建 MCI 的索引上启用 MCI 检索路由（设为 `false` 强制走普通 HGraph）。 |
| `hgraph_valid_ratio_threshold` | float | `0.05` | 通过率分流阈值（`[0.0, 1.0]`）：`Filter::ValidRatio()` 低于该值时路由至 MCI。 |
| `mci_seed_ratio` | float | `0.1` | 基础种子采样预算 `ceil(sqrt(N) * mci_seed_ratio)` 的非负系数（至少保留 `1` 个种子）。 |
| `mci_seed_coverage` | float | `1.0` | 当目标不超过 `mci_seed_max_count` 时，将种子数提高至 `ceil(mci_seed_coverage * 合格点数)`。 |
| `mci_seed_max_count` | int64 | `32768` | 允许应用 `mci_seed_coverage` 的合格集合规模上限（`0` 表示不限；超出时丢弃覆盖项）。 |
| `use_hybrid_traversal` | bool | `false` | 单趟联合展开 HGraph 稀疏边与 MCI 团成员，替代二选一路由。 |
| `hybrid_vob` | double | `0.0` | 混合遍历中限制团成员检查开销的非负虚拟开销预算（以单次距离计算为单位，`0.0` 关闭截断）。 |
| `hybrid_filter_cost_ratio` | double | `1.0` | 混合遍历中单次过滤检查相对于单次距离计算的非负成本比（`O_filter / O_dist`）。 |
| `mci_packed_filter` | bool | `true` | 基于完整合格 ID 构造查询私有紧凑位图，在静态 CSR 团上执行 SIMD 批量过滤。 |
| `mci_batch_distance` | bool | `true` | 每批最多收集 64 个首次访问的合格候选执行 SIMD 批量距离打分。 |
| `mci_activation_cap` | uint32 | `0` | 每个展开节点最多考察的团入口前缀数（`0` 不限；非零值建议配合 `mci_clique_activation_order: true`）。 |
| `mci_hops_limit` | uint32 | `4294967295` | MCI 扩展最大深度上限（种子深度为 `1`；达到上限的节点仅打分不再继续展开）。 |
| `mci_expansion_idle_window` | uint32 | `0` | 连续 N 个展开父节点未能向候选队列插入新点时提前终止（`0` 关闭）。 |
| `search_no_lock` | bool | `false` | 单线程查询（`parallelism: 1`）且调用方保证无并发增删销毁时跳过读锁；纯 MCI 要求已压实的静态 CSR。 |

- **全覆盖种子直出**：当种子预算已覆盖全部合格 ID（例如 `valid_count <= mci_seed_max_count` 且 `mci_seed_coverage: 1.0`）时，分流 MCI 与混合遍历均直接对合格种子批量打分返回，跳过冗余的团展开。
- **混合遍历虚拟开销早停**：开启 `use_hybrid_traversal: true` 且 `hybrid_vob > 0` 时，单个展开节点的团成员扫描在 `considered * (hybrid_filter_cost_ratio + local_selectivity) >= hybrid_vob` 时截断：

```json
{
    "hgraph": {
        "ef_search": 400,
        "use_hybrid_traversal": true,
        "hybrid_vob": 32.0,
        "hybrid_filter_cost_ratio": 1.0,
        "mci_seed_ratio": 1.0,
        "mci_seed_coverage": 1.0
    }
}
```

## 生命周期、持久化与诊断统计

- **`Add`、`Remove` 与自动压实**：`Add` 与 `MARK_REMOVE` 将新增团关系写入立即可查的增量（delta）表，并在每累计 100 次成功向量变更后（或单条 `Add` 命中 `mci_clique_retirement_interval` 时）自动合并压实为双向 CSR。`RemoveMode::FORCE_REMOVE`（需创建时开启 `support_force_remove: true` 且使用 `graph_storage_type: "flat"`，不兼容 `deduplicate_storage`、重复点分组及 `use_attribute_filter`）会用尾部向量回填槽位、重映射 CSR ID、修复低覆盖存活点并自动完成压实，无需任何手动 `Flush` 接口。
- **持久化限制（仅支持 `Serialize` / `Deserialize`）**：MCI 团数据随 HGraph 快照通过 `Serialize` 与 `Deserialize` 自动落盘与恢复（写出前自动刷盘待整理的单条淘汰变更，内存不足时返回 `NO_ENOUGH_MEMORY`）。**启用 `use_mci: true` 的索引不支持 `SerializeStreaming`、`DeserializeStreaming` 与 `Index::Load`**；通过 `Deserialize` 恢复时，`use_mci` 及除淘汰间隔外的 `mci_*` 构建参数必须与快照一致。详见[持久化](../scenarios/persistence.md)与 [RaBitQ x+y 拆分](../quantization/rabitq_split.md)。
- **状态自省与查询统计**：`GetStats()` 输出 `mci_has_index`、`mci_total_nodes`、`mci_covered_nodes`、`mci_total_clique_count`、`mci_retired_clique_count`、`mci_inactive_node_count`、`mci_total_membership_count`、`mci_avg_membership_per_node`、`mci_avg_clique_size`、`mci_max_clique_size` 与 `mci_memory_usage`。单次查询 `GetStatistics()` 在连续 FP32 快速路径上记录 `mci_raw_float_csr`，在混合遍历路径上记录 `mci_hybrid_route`、`hybrid_seed_budget`、`hybrid_seeded_entries`、`hybrid_expansion_skipped`、`hybrid_expanded_nodes`、`hybrid_mci_members_considered`、`hybrid_dist_computations` 与 `hybrid_mci_stopped_early`。
