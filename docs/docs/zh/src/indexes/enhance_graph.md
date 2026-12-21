<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp
-->

# 图索引增强（实验性）

共轭图增强（Conjugate Graph）是面向 [HGraph](hgraph.md)（`"hgraph"`）的 `[Experimental]` C++ 尾部召回修补机制。在构建时开启 `"use_conjugate_graph": true` 后，HGraph 可通过在线 `Feedback` 或离线 `Pretrain` 记录从局部搜索极值指向真实全局最近邻的轻量捷径边，无需重建底图即可改善困难查询的尾部召回率。

> [!NOTE]
> **`[Experimental]`（实验性，Tier 3）** — 在启用共轭图之前，建议优先使用常规 Tier 1 召回调优手段：增大 `ef_search` 或 `ef_construction`、开启 `use_reorder: true` 配合 `fp16` / `fp32` 精排，或使用 `Index::Tune`（见[诊断与在线调优](../tuning/diagnostics.md#在线调优)）。

| 能力项 | 取值 |
| --- | --- |
| 宿主索引工厂 | `"hgraph"`，构建 `index_param` 中配置 `"use_conjugate_graph": true` |
| 层级 / 状态 | Tier 3 — `[Experimental]` |
| C++ 公开接口 | `Index::Feedback(...)` 与 `Index::Pretrain(...)`（声明于 `include/vsag/index.h`） |
| 支持的 `dtype` | `Feedback` 支持 HGraph 全部 `dtype`；`Pretrain` 仅支持 `float32` |
| 搜索期开关 | `"hgraph"` 搜索 JSON 中的 `"use_conjugate_graph_search"`（启用构建时默认为 `true`） |
| 持久化支持 | 随 HGraph 序列化快照一并落盘与恢复 |
| 可运行示例 | `examples/cpp/304_feature_enhance_graph.cpp` |

## 适用场景与选型边界

- **按需评估共轭图增强**：数据分布存在稀疏簇或离群点、常规 `ef_search` 调优后 P99 尾部召回仍偏低，且业务可在 C++ 侧增量回流困难查询或对代表性 `float32` 底库点执行离线预训练的在线服务。
- **保持标准 [HGraph](hgraph.md)**（`use_conjugate_graph: false`）：统一调大 `ef_search` 或开启量化加高精度重排（`use_reorder: true`）即可满足目标召回率的常规场景。
- **与 `Index::Tune` 组合使用**：共轭图优化图路由连通性，`Index::Tune` 优化预取等运行时执行延迟，二者互不冲突（见[在线调优](../tuning/diagnostics.md#在线调优)）。

## 快速示例

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t dim = 32;
    constexpr int64_t num_vectors = 128;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.1F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        vectors[i * dim] = static_cast<float>(i);
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 100,
            "use_conjugate_graph": true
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

    const std::string train_search =
        R"({"hgraph": {"ef_search": 16, "use_conjugate_graph_search": false}})";
    auto pretrained_edges = index->Pretrain({0, 1, 2}, /*k=*/5, train_search).value();

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto feedback_edges =
        index->Feedback(query, /*k=*/5, train_search, /*global_optimum_tag_id=*/0).value();

    const std::string enhanced_search =
        R"({"hgraph": {"ef_search": 16, "use_conjugate_graph_search": true}})";
    auto res = index->KnnSearch(query, /*k=*/5, enhanced_search).value();
    std::cout << "edges=" << (pretrained_edges + feedback_edges)
              << " top-1=" << res->GetIds()[0] << "\n";
    return 0;
}
```

## 参数与 C++ 接口说明

### 构建与搜索 JSON 参数

| 参数 | 所属位置 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `use_conjugate_graph` | `index_param`（构建） | bool | `false` | 在 HGraph 内部分配并持久化共轭图辅助邻接表。 |
| `use_conjugate_graph_search` | `"hgraph"`（搜索） | bool | `true` | 构建启用共轭图时，在常规遍历末尾沿共轭边补充候选结果。 |

### `vsag::Index` 增强方法

| 方法签名 | 返回类型 | 行为说明 |
| --- | --- | --- |
| `Feedback(query, k, parameters, global_optimum_tag_id)` | `tl::expected<uint32_t, Error>` | 执行 `KnnSearch(query, k, parameters)`，将返回的局部候选连接至 `global_optimum_tag_id`（省略该 ID 时自动精确平扫计算 top-1）。 |
| `Pretrain(base_tag_ids, k, parameters)` | `tl::expected<uint32_t, Error>` | 在指定 `float32` 底库点与其近邻之间插值生成合成查询，将召回失败样本写入 `Feedback`。 |

两个接口均返回本次新插入的共轭边数量（若边已存在则返回 `0`）。

## 工作原理

当稀疏近邻图在低密度区域缺少跨越簇边界的桥梁时，困难查询容易陷入局部极小值而漏掉真实最近邻。调用 `Feedback` 时，HGraph 先运行常规 `KnnSearch`，再在紧凑的附加共轭表中建立从当前返回的局部结果标签指向真实全局最近邻标签的有向捷径。离线 `Pretrain` 则在 `float32` 底库向量与其图近邻之间自动做线性插值生成困难查询并批量回写共轭边。查询阶段开启 `use_conjugate_graph_search: true` 后，HGraph 在完成常规队列遍历的末尾检查候选节点的共轭邻居并补充打分，以极小的内存和延迟增量修补尾部漏召。

## 约束与常见问题

- **必须在创建时开启**：在 `use_conjugate_graph: false` 的索引上调用 `Feedback` 或 `Pretrain` 会直接返回 `ErrorType::UNSUPPORTED_INDEX_OPERATION`。
- **搜索开关位于 JSON 内**：`KnnSearch` 没有额外的布尔开关重载，按请求启停共轭图补充请通过搜索 JSON 中的 `"use_conjugate_graph_search"` 控制。
- **`Pretrain` 仅支持 `float32`**：在 `float16`、`bfloat16`、`int8` 或 `binary` HGraph 索引上调用 `Pretrain` 会返回 `INVALID_ARGUMENT`；`Feedback` 则支持 HGraph 全部数据类型。
- **标签更新与持久化**：共轭边直接关联外部标签，调用 `UpdateId(old_id, new_id)` 时会同步更新 HGraph 标签表与共轭边，且共轭图数据随索引快照一并序列化保存。
