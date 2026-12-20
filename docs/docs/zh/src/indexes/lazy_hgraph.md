<!-- vsag-doc
tier: 2
category: index
status: specialized
languages: cpp, python
-->

# LazyHGraph

LazyHGraph 是一款自适应稠密向量索引：数据规模较小时采用精确扁平存储执行全量扫描，当向量数达到 `transition_threshold` 时原地自动转换为 [HGraph](hgraph.md)。它让小表无需提前承担构图开销即可获得精确结果，并在数据增长后平滑切换至近似图检索。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"lazy_hgraph"` |
| 层级 / 状态 | Tier 2 — 专用索引 |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16` |
| 支持的 `metric_type` | `l2`、`ip`、`cosine` |
| 基础量化器 | 扁平阶段：按输入 `dtype` 精确存储；图阶段：支持 [HGraph](hgraph.md) 的全部量化器 |
| 支持的操作 | `Build`、`Add`、`Remove`、`UpdateVector`、`UpdateExtraInfo`、`KnnSearch`、`RangeSearch`、`CalcDistanceById`、`Clone` |
| 持久化接口 | `Serialize` / `Deserialize`（`pyvsag` 中为 `save` / `load`）；不支持 `SerializeStreaming` / `Index::Load` |

## 适用场景与选型边界

- **优先选择 LazyHGraph**：多表业务中大量稠密浮点表起步仅有数十至数百条向量，且只有部分表会持续增长越过 `transition_threshold`。
- **直接选择 [HGraph](hgraph.md)**：初始建库规模已超过数千条，或需要 `dtype: "int8"`、`SerializeStreaming` / `Index::Load`、`Merge`、`use_attribute_filter` 等能力。
- **改选 [BruteForce](brute_force.md)**：数据规模长期固定在较小范围，或在任意规模下都必须保证 100% 精确召回。

## 快速示例

两个阶段统一使用 `"hgraph"` 搜索参数对象。请始终显式传入 `ef_search`，这样索引从扁平扫描自动晋升为 HGraph 后，业务查询代码无需任何修改。

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t batch_size = 600;
    std::vector<int64_t> ids_a(batch_size);
    std::vector<int64_t> ids_b(batch_size);
    std::vector<float> vectors(batch_size * dim, 0.2F);
    for (int64_t i = 0; i < batch_size; ++i) {
        ids_a[i] = i;
        ids_b[i] = batch_size + i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "lazy_hgraph": {
            "transition_threshold": 1000,
            "hgraph": {
                "base_quantization_type": "sq8",
                "use_reorder": true,
                "precise_quantization_type": "fp16",
                "max_degree": 32,
                "ef_construction": 200,
                "build_thread_count": 4
            }
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("lazy_hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    // 600 条 < 1000：保持在精确扁平阶段。
    auto batch1 = vsag::Dataset::Make();
    batch1->NumElements(batch_size)->Dim(dim)->Ids(ids_a.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto res = index->Add(batch1); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    // 1200 条 >= 1000：自动原地构建并切换为 HGraph。
    auto batch2 = vsag::Dataset::Make();
    batch2->NumElements(batch_size)->Dim(dim)->Ids(ids_b.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto res = index->Add(batch2); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, /*topk=*/10, R"({"hgraph": {"ef_search": 100}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Python (`pyvsag`)

```python
import json
import numpy as np
import pyvsag

dim = 128
rng = np.random.default_rng(42)
batch_a = rng.random((600, dim), dtype=np.float32)
batch_b = rng.random((600, dim), dtype=np.float32)

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "lazy_hgraph": {
        "transition_threshold": 1000,
        "hgraph": {
            "base_quantization_type": "sq8",
            "use_reorder": True,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 200,
        },
    },
})

index = pyvsag.Index("lazy_hgraph", build_params)
index.add(vectors=batch_a, ids=np.arange(0, 600, dtype=np.int64), num_elements=600, dim=dim)
index.add(vectors=batch_b, ids=np.arange(600, 1200, dtype=np.int64), num_elements=600, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=batch_a[0],
    k=10,
    parameters=json.dumps({"hgraph": {"ef_search": 100}}),
)
print(hit_ids, hit_dists)
```

### 可运行示例

- 扁平阶段向图阶段自动晋升：`examples/cpp/111_index_lazy_hgraph.cpp`。
- 跨扁平阶段与图阶段的 `extra_info` 过滤：`examples/cpp/324_feature_lazy_hgraph_extra_info.cpp`。

## 构建参数

LazyHGraph 的构建配置位于顶层 `"lazy_hgraph"` 对象中（也兼容通用工厂的 `"index_param"` 写法；两者同时存在时优先读取 `"lazy_hgraph"`）。公共字段（`dtype`、`metric_type`、`dim` 及可选的 `extra_info_size`）保持在根级。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `transition_threshold` | uint64 | `1000` | 触发从扁平存储切换为 HGraph 的存活向量数正整数阈值（`>= 1`）。 |
| `hgraph` | object | `{}` | 晋升后内部 HGraph 使用的[构建参数](hgraph.md#构建参数)（不支持 `precise_io_type: "user_defined_io"`）。 |

- **扁平阶段存储自动固定**：扁平阶段根据输入 `dtype`（`float32`、`float16` 或 `bfloat16`）自动采用精确存储（半精度 `cosine` 会保留未舍入的原始值，确保晋升构图时不产生二次舍入误差），不接受 `brute_force`、`bruteforce`、`flat`、`flat_quantization_type` 或 `flat_base_quantization_type` 等键。
- **HGraph 参数必须写在 `"hgraph"` 内**：直接放在 `"lazy_hgraph"` 外层的其他 HGraph 键（如 `"max_degree"`）会被包装层忽略；`"precise_io_type": "user_defined_io"` 则无论放在外层还是 `"hgraph"` 内都会直接报错拒绝。

## 搜索参数

检索参数统一通过 `"hgraph"` 子对象传入（`KnnSearch` 还可附带平级的根层距离上限 `"threshold"`），与 [HGraph 搜索参数](hgraph.md#搜索参数)保持一致：

```json
{"hgraph": {"ef_search": 100, "parallelism": 2}}
```

| 阶段 | 生效条件 | 实际消费的搜索键 |
| --- | --- | --- |
| 扁平阶段 | 晋升前（`GetNumElements() < transition_threshold`） | 精确线性扫描；消费 `parallelism`、`use_extra_info_filter` 与根级 `threshold`。`ef_search` 非必填且被忽略；`enable_reorder`、`factor`、`timeout_ms` 仅做兼容解析。 |
| 图阶段 | 晋升后（`GetNumElements() >= transition_threshold`） | 近似 HGraph 图遍历；`ef_search` 为必填项，[HGraph 搜索参数](hgraph.md#搜索参数)全部生效。 |

## 工作原理

在达到 `transition_threshold` 之前，LazyHGraph 将输入向量保存在内部精确扁平存储中，无需分配图邻接内存，直接通过全量线性扫描执行 `KnnSearch` 与 `RangeSearch`。若首次 `Build` 传入的向量数已不少于 `transition_threshold`，索引会跳过扁平阶段直接构建目标 HGraph。否则，后续 `Add` 会持续追加至扁平存储，一旦存活向量总数达到 `transition_threshold`，便用已有向量（含绑定的 `extra_info`）一次性原地构建配置好的 HGraph。晋升是单向过程：切换完成后，即使后续 `Remove` 使元素数回落到阈值以下，索引仍保持在图阶段。

## 约束与常见问题

- **始终在 `"hgraph"` 中传入 `ef_search`**：虽然扁平阶段不强制要求 `ef_search`，但省略它会导致某次 `Add` 触发晋升后线上查询立即报解析错误。
- **删除语义随阶段变化**：扁平阶段的 `Remove` 始终执行物理删除（即使传入 `RemoveMode::MARK_REMOVE`），确保晋升构图时不携带墓碑标记；晋升为图阶段后，遵循 [HGraph 的删除规则](hgraph.md#约束与常见问题)（`support_remove` 与 `support_force_remove`）。
- **仅支持 Footer 序列化格式**：LazyHGraph 支持 `Serialize` / `Deserialize`（及 `pyvsag` 的 `save` / `load`），快照会记录当前所处的 `flat` 或 `graph` 阶段，但不支持 `SerializeStreaming` 与 `Index::Load`；详见[持久化与加载](../scenarios/persistence.md)。
- **半精度按 ID 算距离**：在 `float16` 与 `bfloat16` 索引上调用 `CalcDistanceById` 或 `CalcDistancesById` 时，必须使用携带 `Float16Vectors` 缓冲区的 `DatasetPtr` 重载，不能调用 `const float*` 重载。
- **包装层未开放的部分 HGraph 能力**：`"lazy_hgraph"` 不支持 `dtype: "int8"`、`precise_io_type: "user_defined_io"`、`use_attribute_filter`、`Merge` 与 `Tune`，需要这些能力时请直接使用 [HGraph](hgraph.md)。定长 [Extra Info](../advanced/extra_info.md)（顶层 `extra_info_size > 0`）在两个阶段均可正常读写与过滤。
