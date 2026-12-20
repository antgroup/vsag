<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp, python
-->

# 自适应邻居剪枝（实验性）

自适应邻居剪枝是面向 [HGraph](hgraph.md#实验性自适应剪枝) 与 [Pyramid](pyramid.md#实验性-nsw-自适应剪枝) 中 `graph_type: "nsw"` 底层构图的 `[Experimental]` 选边策略。它不再对所有节点使用单一固定剪枝系数 `alpha`，而是在 `Build` 与 `Add` 阶段根据每个节点首轮扫描的接受数与拒绝数按点放宽或收紧 `alpha`；检索阶段无任何额外运行时开销。

> [!NOTE]
> **`[Experimental]`（实验性，Tier 3）** — 常规部署请保持默认的 `adaptive_pruning: false`。仅在针对 L2 数据集专项评测底层图度数利用率与召回–吞吐曲线时按需开启。

| 能力项 | 取值 |
| --- | --- |
| 宿主索引工厂 | `"hgraph"`（`graph_type: "nsw"`）与 `"pyramid"`（NSW 底层子图） |
| 层级 / 状态 | Tier 3 — `[Experimental]` |
| 支持的 `metric_type` | 仅支持 `l2`（`ip` 与 `cosine` 会直接报错拒绝） |
| 生效阶段 | 仅在 `Build` 与 `Add` 构图阶段执行（不影响查询阶段逻辑） |
| 不兼容路径 | `graph_type: "odescent"`、导入构建缓存以及 `adaptive_pruning_apply_to_upper: true` |
| 快照恢复约束 | 加载快照时，`adaptive_pruning*` 各字段与基准 `alpha` 必须与写出端一致 |

## 适用场景与选型边界

- **按需评估自适应剪枝**：在 L2 NSW 构图中，单一全局 `alpha` 容易导致稀疏边界节点出度过低、稠密簇中心又过早占满 `max_degree` 时，可通过双向反馈平衡局部连通性与方向多样性。
- **保持默认固定 `alpha`（`adaptive_pruning: false`）**：使用 `ip` 或 `cosine` 度量、采用 `odescent` 批量构图、复用构建缓存，或写入吞吐敏感且不希望承担多轮剪枝 CPU 开销的场景。
- **PiPNN 说明**：`graph_type: "pipnn"` 使用独立的 `pipnn_adaptive_pruning` 与 `pipnn_adaptive_pruning_adjust_step` 参数；详见 [HGraph PiPNN 参数说明](hgraph.md#pipnn-批量构图)。

## 快速示例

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

## 构建参数

所有自适应剪枝参数均平铺在 `index_param` 下（早期实验性的嵌套对象写法与已废弃的 `fill_rejected` 字段均会报错拒绝）：

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `adaptive_pruning` | bool | `false` | 为 NSW 底层正向选边启用多轮 L2 自适应邻居剪枝。 |
| `adaptive_pruning_adjust_step` | float | `0.06` | `alpha` 调整步长 `delta`（`>= 0`，要求 `alpha + 3 * delta` 有限且 `alpha - 2 * delta > 0`）。 |
| `adaptive_pruning_apply_to_reverse` | bool | `false` | 已满的底层反向邻居表发生溢出重剪枝时也应用自适应策略（未满时仍直接追加）。 |
| `adaptive_pruning_apply_to_upper` | bool | `false` | 上层图预留开关；设为 `true` 会触发参数校验报错。 |

在 [Pyramid](pyramid.md#实验性-nsw-自适应剪枝) 中，全局配置一次即可作用于各路径节点的 NSW 底图（含平面节点晋升、单层根图及多层根图底层），基准值取对应层级的有效 `alpha`；上层路由层仍保持固定 `alpha`。

## 多轮自适应规则与原理

### L2 相对近邻判定不等式

记 `u` 为当前选边中心，`c` 为待考察候选，`s` 为已接受邻居，`K` 为底层目标出度（`max_degree`）。距离由构图阶段的量化距离计算器提供平方 L2 距离。只要存在任意已接受邻居 `s` 满足下式，即拒绝候选 `c`：

$$
\alpha \, d(s, c) < d(u, c)
$$

严格不等号意味着相等时不拒绝。扫描开始前，候选集按 `(距离, 内部 ID)` 升序规范化，剔除自环并对重复内部 ID 仅保留最近项。

### 双向动态 `alpha` 调度表

记基准剪枝系数为 `alpha0`，调整步长 `adaptive_pruning_adjust_step` 为 `delta`：

1. **首轮扫描（`alpha0`）**：按序扫描规范化候选，直至接受列表 `A` 满 `K` 条或候选耗尽，将被拒绝的候选记入 `B`（尚未扫描的尾部不计入 `|B|`）。若 `delta == 0`，直接返回 `A` 且不补边。
2. **放宽分支（`0 < |A| < K`）**：保留 `A`，按欠满比例选取放宽后的 `alpha` 对拒绝列表 `B` 重扫一轮（仍被拒绝的候选不无条件强行补齐）：

| 欠满比例 `K / \|A\|` | 第二轮放宽后的 `alpha` |
| --- | --- |
| `<= 1.5` | `alpha0 + delta` |
| `> 1.5` 且 `<= 3.0` | `alpha0 + 2 * delta` |
| `> 3.0` | `alpha0 + 3 * delta` |

3. **收紧分支（`|A| == K`）**：根据首轮拒绝比例 `|B| / K` 计算收紧后的 `alpha`：

| 拒绝比例 `\|B\| / K` | 第二轮收紧后的 `alpha` |
| --- | --- |
| `>= 5.0` | `alpha0`（直接保留首轮 `A`，跳过重扫） |
| `>= 2.5` 且 `< 5.0` | `alpha0 - delta` |
| `< 2.5` | `alpha0 - 2 * delta` |

当实际触发收紧（`< alpha0`）时，清空 `A` 并对**完整的原始规范化列表**（含首轮未扫描的尾部）重新扫描；若收紧后存活邻居不足 `K` 条，则保留当前结果并以 `alpha0` 对新拒绝列表补扫一轮。

### 二维几何示例

取平方 L2 距离，中心 `u = (0, 0)`，候选 `a = (1, 0)`、`b = (0.5, 1)`、`c = (-2, 0)`，`K = 2`、`alpha0 = 1.06`、`delta = 0.06`：

- 首轮（`alpha = 1.06`）依次接受 `a` 与 `b`（`d(a, b) = d(u, b) = 1.25`），满 `K = 2` 后在扫描 `c` 前停止，此时 `|B| = 0`。
- 因 `|A| == K` 且 `|B| / K = 0 < 2.5`，第二轮收紧至 `0.94` 并重扫完整列表 `[a, b, c]`：接受 `a`，因 `0.94 * 1.25 < 1.25` 拒绝同侧过近的 `b`，再因 `0.94 * 9 >= 4` 接受反方向的 `c`，最终得到空间覆盖更均匀的 `[a, c]`。

## 约束与相关文献

- **构图开销与评测方式**：多轮 `O(C * K)` 距离比较会增加 `Build` 与 `Add` 耗时（开启 `adaptive_pruning_apply_to_reverse: true` 频繁重剪已满反向邻接表时尤为明显）。同一 `ef_search` 下的展开跳数可能随图拓扑改变，请对比完整的 recall–QPS 曲线与构建耗时。
- **快照兼容性**：策略参数会写入索引元数据；反序列化加载时必须保持完全一致的 `adaptive_pruning`、`alpha`、`adaptive_pruning_adjust_step` 与 `adaptive_pruning_apply_to_reverse`。
- **相关文献参考**：该按计数双向反馈规则参考并适配了公开近邻选边技术，可对照 [Descartes](https://github.com/01-ai/Descartes)、[HNSW Algorithm 4](https://arxiv.org/pdf/1603.09320)、[Vamana](https://intel.github.io/ScalableVectorSearch/advanced/graph_search.html)、[SymphonyQG §3.2.2](https://arxiv.org/html/2411.12229v1#S3.SS2.SSS2) 与 [Alpha-CNG §4.2](https://arxiv.org/html/2510.05975v1#S4.SS2)。
