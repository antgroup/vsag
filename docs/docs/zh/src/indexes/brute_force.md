<!-- vsag-doc
tier: 2
category: index
status: specialized
languages: cpp, python
-->

# BruteForce

BruteForce 是 VSAG 面向稠密和稀疏单向量检索的精确扁平索引。查询时它不经过任何图路由或分桶裁剪，直接对所有存活向量执行全量距离计算，常用于生成 100% 召回的评测真值（Ground Truth）或承载免调参的小规模集合。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"brute_force"` |
| 层级 / 状态 | Tier 2 — 专用索引 |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16`、`sparse` |
| 支持的 `metric_type` | `l2`、`ip`、`cosine` |
| 基础量化器 | `fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`sq8_local`、`sq4_local`、`pq`、`pqfs`、`rabitq`、`saq` |
| 支持的操作 | `Build`、`Train`、`Add`、`Remove`（`MARK_REMOVE` 与 `FORCE_REMOVE`）、`UpdateVector`、`UpdateAttribute`、`UpdateExtraInfo`、`KnnSearch`、`RangeSearch`、`CalcDistanceById`、`Clone` |
| 持久化接口 | `SerializeStreaming` / `Index::Load` 与 `Serialize` / `Deserialize`（`pyvsag` 中为 `save` / `load`） |

使用 `dtype: "sparse"` 时，指定 `metric_type: "ip"` 并通过 `Dataset::SparseVectors` 传入 FP32 权重。索引保存原始词项和权重，返回距离 `1 - inner_product`。`dim` 表示每条向量的最大非零项数。单个和批量 ID 距离查询均需使用稀疏数据集。稀疏索引仅支持标记删除，不支持更新向量或导出稠密向量。稀疏 BruteForce 的 `base_io_type` 仅支持 `memory_io` 和 `block_memory_io`，以确保克隆和重新加载的索引拥有独立存储。

## 适用场景与选型边界

- **优先选择 BruteForce**：计算近似索引评测所需的精确召回真值（如[性能评估工具](../tuning/autotune_and_eval.md#性能评估工具)）、服务数万条以内且要求零构图与零调参开销的小表，或在排除图路由干扰的前提下单独对比不同量化器的精度损失。
- **改选 [LazyHGraph](lazy_hgraph.md)**：集合起步很小、初期希望精确平扫，但后续数据增长越过阈值后需要自动晋升为 [HGraph](hgraph.md)。
- **改选 [HGraph](hgraph.md) 或 [IVF](ivf.md)**：中大规模稠密向量集合，全量线性扫描的单次延迟已无法满足线上要求。
- **改选 [WARP](warp.md)**：每篇文档由一组多向量 token 表示，且需要基于精确 MaxSim 打分检索。

## 快速示例

若需在输入精度下执行精确检索，构建时只需提供顶层 `dtype`、`metric_type` 与 `dim`，检索时传入空 JSON 对象 `"{}"` 即可。

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 1000;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.1F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128
    })";
    auto index_res = vsag::Factory::CreateIndex("brute_force", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto res = index->Build(base); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(query, /*topk=*/10, R"({"parallelism": 4})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Python（`pyvsag`）

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 1000
rng = np.random.default_rng(42)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

index = pyvsag.Index(
    "brute_force",
    json.dumps({"dtype": "float32", "metric_type": "l2", "dim": dim}),
)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(vector=vectors[0], k=10, parameters="{}")
print(hit_ids, hit_dists)
```

### 可运行示例

- C++ 与 Python 基础精确检索：`examples/cpp/105_index_brute_force.cpp` 与 `examples/python/105_index_brute_force.py`。
- 单文件流式持久化与 `Index::Load`：`examples/cpp/403_persistent_streaming_load.cpp`。

## 构建参数

`index_param` 为可选项；省略时默认采用内存 `fp32` 扁平存储。公共字段（`dtype`、`metric_type`、`dim` 及可选的 `extra_info_size`）位于顶层（不支持 `dtype: "int8"`）。使用 `dtype: "float16"` 或 `"bfloat16"` 时，C++ 通过 `Dataset::Float16Vectors` 传入按位打包的 `uint16_t` 缓冲区（`pyvsag` 传入 `numpy.float16` 或保存原始位模式的 `numpy.uint16` 数组）。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | 扫描存储量化器（`fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`sq8_local`、`sq4_local`、`pq`、`pqfs`、`rabitq`、`saq`）；详见[量化章节](../quantization/)。 |
| `base_io_type` | string | `"block_memory_io"` | 向量存储 IO 后端：`block_memory_io`、`memory_io`、`mmap_io`、`buffer_io`、`async_io`、`uring_io` 或 `reader_io`。 |
| `base_file_path` | string | `"./default_file_path"` | `base_io_type` 使用磁盘后端时的落盘路径。 |
| `base_pq_dim` | int | `1` | `pq` 或 `pqfs` 的子空间数量；必须整除 `dim`。 |
| `store_raw_vector` | bool | `false` | 在 `fp32` 编码中保留向量模长，使 `cosine` 索引支持 `GetRawVectorByIds`（不额外分配独立原始向量表）。 |
| `thread_count` | int | `1` | 未通过 `Resource` 挂载外部线程池时，构建阶段创建的内部工作线程数。 |
| `use_attribute_filter` | bool | `false` | 构建属性倒排表以支持属性表达式过滤；详见[过滤与混合搜索](../advanced/filtered_search.md)。 |
| `resize_increase_count_bit` | int | `10` | 槽位扩容步长的 `log2` 值（范围 `[1, 31]`；`10` 表示每次按 1024 个槽位扩容）。 |
| `use_residual` | bool | `false` | 历史兼容开关，启用 `precise` 编码分配；BruteForce 线性扫描不会执行检索期精排。 |
| `precise_quantization_type` | string | `"fp32"` | 历史精排存储量化类型兼容键；BruteForce 检索不使用。 |
| `precise_io_type` | string | `"block_memory_io"` | 历史精排存储 IO 后端兼容键；BruteForce 检索不使用。 |
| `precise_file_path` | string | `"./default_file_path"` | 历史精排存储文件路径兼容键；BruteForce 检索不使用。 |

## 搜索参数

检索选项可直接放在 JSON 根层（例如 `{"parallelism": 8}`），也可嵌套在 `"brute_force"` 或 `"hgraph"` 子对象内；使用默认行为时传 `"{}"` 即可。按距离半径检索的用法见[范围搜索](../scenarios/query_modes.md#范围搜索)。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `parallelism` | int | `1` | 单次查询内部的并行扫描线程数（`<= 0` 钳制为 `1`；需挂载 `Engine` 线程池 `Resource` 或设置 `thread_count > 1`）。 |
| `use_extra_info_filter` | bool | `false` | 基于绑定的 `extra_info` 字节载荷执行过滤判定（需顶层设置 `extra_info_size`）；详见 [Extra Info](../advanced/extra_info.md)。 |
| `threshold` | float | 未设置 | 根级 `KnnSearch` 距离上限；距离超过该阈值的结果会被剔除。 |
| `enable_reorder`, `factor`, `timeout_ms` | bool / float / int | `true` / `0.0` / 不限 | 共享检索解析器保留的兼容字段；全量线性扫描不会消费它们。 |

## 工作原理

![BruteForce overview](../figures/indexes/brute_force-overview.svg)

BruteForce 将所有向量按 `base_quantization_type` 编码后顺序存放在单一扁平数组中。非训练型编码（`fp32`、`fp16`、`bf16`）无需训练即可直接对空索引调用 `Add`；训练型量化器则在首次 `Build` 或 `Train` 时完成码本校准。检索时，SIMD 距离算子逐一扫描通过 ID、extra-info 或属性过滤的存活向量，并通过大小固定的堆维护最近邻（或按半径筛选 `RangeSearch` 结果）。当 `parallelism > 1` 且索引持有线程池时，单条查询的扫描区间会被切分到多个工作线程并行计算，最后归并各线程的局部堆，在所选编码精度下返回精确结果。

## 约束与常见问题

- **训练型量化器对能力与精确性的影响**：选用需训练的量化器（`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`sq8_local`、`sq4_local`、`pq`、`pqfs`、`rabitq`、`saq`）会引入量化误差、置位 `NEED_TRAIN`（未训练前无法直接对空索引 `Add`），并关闭 `RangeSearch` 与 `CalcDistanceById`；仅 `fp32`、`fp16` 与 `bf16` 同时保留这三项能力。
- **双删除模式与属性过滤互斥**：BruteForce 无需额外构建开关即可同时支持 `RemoveMode::MARK_REMOVE`（默认墓碑标记）与 `RemoveMode::FORCE_REMOVE`（加独占锁将末尾槽位交换至被删位置，并释放 `block_memory_io` 尾部完整内存块）。但开启 `use_attribute_filter: true` 后所有删除模式均不可用，需通过重建清理已删数据。
- **`GetRawVectorByIds` 前置条件**：仅当 `base_quantization_type` 为 `"fp32"`，且 `metric_type` 不是 `"cosine"`（或创建时显式开启了 `store_raw_vector: true`）时可用。
- **半精度按 ID 算距离**：在 `float16` 与 `bfloat16` 索引上调用 `CalcDistanceById` 与 `CalcDistancesById` 时，必须使用传入对应 16 位缓冲区的 `DatasetPtr` 重载，不支持 `const float*` 重载。
- **不支持的生命周期操作**：BruteForce 不支持 `UpdateId`、`ExportModel`、`Merge` 与 `Tune`。
