<!-- vsag-doc
tier: 2
category: index
status: specialized
languages: cpp
-->

# WARP

WARP 是 VSAG 面向 ColBERT 等后期交互（Late-Interaction）模型的精确多向量检索索引。它将每篇文档存储为变长的 token 向量集合，并在查询时对所有存活文档逐一执行精确的 MaxSim 距离打分。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"warp"` |
| 层级 / 状态 | Tier 2 — 专用索引 |
| 支持的 `dtype` | `float32`（`Dataset::MultiVectors`）、`float16`（`Dataset::Float16MultiVectors`） |
| 支持的 `metric_type` | `ip`、`l2`（不支持 `cosine`） |
| 基础量化器 | `fp32`、`fp16`、`bf16`、`sq8_uniform`、`int8` |
| 支持的操作 | `Build`、`Train`、`Add`、`Remove`（仅 `MARK_REMOVE`）、`KnnSearch`、`RangeSearch`（`fp32` / `bf16`）、`CalcDistanceById`（`DatasetPtr`）、`Clone` |
| 持久化接口 | `SerializeStreaming` / `Index::Load` 与 `Serialize` / `Deserialize` |

## 适用场景与选型边界

- **优先选择 WARP**：生成精确 MaxSim 评测真值（Ground Truth），或承载数千篇规模以内、要求零路由损失的中小规模多向量文档集合。
- **改选 [SIMQ](simq.md)**：中大规模 `"ip"` 多向量语料，需要借助两阶段代表图粗排与 MaxSim 精排将检索延迟降至亚线性；详见[多向量检索](../scenarios/multi_vector_search.md)。
- **改选 [BruteForce](brute_force.md)**：每条数据仅对应单条稠密向量而非 token 向量集合。

## 快速示例

多向量载荷类型（`vsag::MultiVector`、`vsag::MultiVector16` 与 `Dataset::MultiVectorDim`）当前仅提供 C++ 接口（`include/vsag/dataset.h`）。检索时请将 `"parallelism"` 等选项直接写在 JSON 根层。

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 32;
    constexpr int64_t num_docs = 100;
    constexpr uint32_t tokens_per_doc = 6;

    std::vector<int64_t> ids(num_docs);
    std::vector<float> token_pool(num_docs * tokens_per_doc * dim, 0.1F);
    std::vector<vsag::MultiVector> docs(num_docs);
    for (int64_t i = 0; i < num_docs; ++i) {
        ids[i] = i;
        docs[i].len_ = tokens_per_doc;
        docs[i].vectors_ = token_pool.data() + i * tokens_per_doc * dim;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "ip",
        "dim": 32
    })";
    auto index_res = vsag::Factory::CreateIndex("warp", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_docs)
        ->Dim(dim)
        ->Ids(ids.data())
        ->MultiVectors(docs.data())
        ->MultiVectorDim(dim)
        ->Owner(false);
    if (auto res = index->Build(base); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    vsag::MultiVector query_mv{tokens_per_doc, token_pool.data()};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->MultiVectors(&query_mv)
        ->MultiVectorDim(dim)
        ->Owner(false);

    auto result = index->KnnSearch(query, /*topk=*/5, R"({"parallelism": 4})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### 可运行示例

- 多向量精确检索独立示例：`examples/cpp/110_index_warp.cpp`。
- 与 [SIMQ](simq.md) 同数据集对比：[多向量检索](../scenarios/multi_vector_search.md)。

## 构建参数

顶层公共字段必须指定正整数 `dim`（单 token 维度）、`dtype`（`"float32"` 或 `"float16"`）以及 `metric_type`（`"ip"` 或 `"l2"`）。`index_param` 为可选项，且**仅接受**下表中的四个键；传入任何其他键（包括单向量 BruteForce 的 `precise_*`、`base_pq_dim`、`thread_count`、`store_raw_vector`、`use_attribute_filter` 或 `use_residual`）均会报 `invalid config param`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | Token 存储编码：`fp32`、`fp16`、`bf16`、`sq8_uniform` 或 `int8`（其中 `fp16`、`sq8_uniform`、`int8` 需在 `Build` 或 `Train` 时校准）。 |
| `base_io_type` | string | `"block_memory_io"` | Token 存储 IO 后端：`block_memory_io`、`memory_io`、`buffer_io`、`async_io`、`uring_io`、`mmap_io` 或 `reader_io`。 |
| `base_file_path` | string | `"./default_file_path"` | 磁盘型 `base_io_type` 的文件路径；不同索引实例请使用互不冲突的独立路径。 |
| `resize_increase_count_bit` | int | `10` | 容量增长批次的 `log2` 值（范围 `[1, 31]`；`10` 表示每次按 1024 篇文档扩容）。 |

- **半精度输入（`dtype: "float16"`）**：将 IEEE 754 FP16 位模式填入 `vsag::MultiVector16`（`uint16_t* vectors_`），在 `Build`、`Add`、检索及 `CalcDistanceById` 中统一通过 `Dataset::Float16MultiVectors(...)` 传入并设置 `MultiVectorDim(dim)`。
- **浮点 token 压缩选型**：对浮点多向量输入做压缩时，优先选择 `sq8_uniform`、`fp16` 或 `bf16`，避免在浮点输入上配置 `int8`。

## 搜索参数

请直接将检索参数写在 JSON 根层（如 `{"parallelism": 4}`）或 `"brute_force"` 子对象内。**不要**嵌套在 `{"warp": {...}}` 中——解析器不识别 `"warp"` 子对象名，写在其中的参数会被忽略。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `parallelism` | int | `1` | 单次查询内部的并行文档扫描线程数（`<= 0` 钳制为 `1`；需通过带线程池 `Resource` 的 `Engine` 创建索引）。 |
| `threshold` | float | 未设置 | 根级有限浮点 `KnnSearch` 距离上限；距离超过该阈值的文档会被剔除。 |
| `enable_reorder`, `factor`, `timeout_ms`, `use_extra_info_filter` | bool / float / int / bool | `true` / `0.0` / 不限 / `false` | 共享解析器保留的兼容字段；WARP 无重排与 extra-info 存储，不会消费它们。 |

## 工作原理

WARP 将变长多向量文档顺序追加到扁平 token 存储中，每条记录依次保存 `uint32` 类型的 token 数量及对应数量的编码 token 向量。检索时，WARP 解码每篇通过可选 ID 过滤的存活文档并计算精确 MaxSim 距离：对查询中的每个 token $q_i$，在文档全部 token $d_j$ 中找出最小单 token 距离（`"ip"` 下为 $1 - \langle q_i, d_j \rangle$，`"l2"` 下为 $\|q_i - d_j\|^2$），再对所有查询 token 求和。返回距离始终越小越相似（`"ip"` 下当内积大于 `1.0` 时距离可为负数）。当索引挂载了 `Engine` 线程池且 `parallelism > 1` 时，文档扫描范围会切分至多个线程并行计算并归并到最终的 top-`k` 堆。

## 约束与常见问题

- **检索参数必须放在根层**：写成 `{"warp": {"parallelism": 4}}` 会导致 `parallelism` 保持默认值 `1`，请直接传 `{"parallelism": 4}`。
- **缓冲区所有权与非空校验**：每篇文档与查询都必须满足 `len_ >= 1`，且 `MultiVectorDim(dim)` 与顶层 `dim` 一致。当多个元素的 `vectors_` 切片指向同一块连续内存时，务必设置 `Owner(false)`，否则默认的 `Owner(true)` 会对每个元素的 `vectors_` 单独执行 `delete[]`。
- **单查询限制与距离量纲**：`KnnSearch`、`RangeSearch` 与 `CalcDistanceById`（`DatasetPtr` 重载）均要求 `query->GetNumElements() == 1`。由于总距离由 $|Q|$ 个查询 token 项累加而成，设定 `RangeSearch` 的 `radius` 或 `KnnSearch` 的 `threshold` 时须按查询 token 数 $|Q|$ 等比例缩放。
- **训练型编码的功能边界**：`fp32` 与 `bf16` 支持对空索引直接 `Add` 以及执行 `RangeSearch`；而 `fp16`、`sq8_uniform` 与 `int8` 会置位 `NEED_TRAIN`（须先 `Build` 或 `Train`），且不声明 `RangeSearch`。
- **更新、过滤与内存估算**：`Remove` 仅支持 `RemoveMode::MARK_REMOVE`（`FORCE_REMOVE` 与 `UpdateVector` 会报错；`Add` 遇到重复 ID 会放入 `failed_ids` 返回）。WARP 不支持属性过滤与 `extra_info`，请改用基于 ID 的过滤器（`Bitset`、回调或 `vsag::Filter`）；详见[过滤与混合搜索](../advanced/filtered_search.md)。`EstimateMemory` 按每篇文档平均 10 个 `fp32` token 做粗略估算。
