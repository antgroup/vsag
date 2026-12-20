<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp
-->

# 多向量检索（ColBERT / MaxSim）

ColBERT 等延迟交互（late-interaction）模型将每篇文档和每条查询表示为变长的 token 级向量集合而非单一池化向量，并通过跨 token 的 MaxSim 聚合相关性得分。生产规模的多向量语料推荐默认使用两阶段近似索引 [SIMQ](../indexes/simq.md)（`"simq"`），小规模文档集或召回率真值（ground truth）评测则使用精确暴扫基线 [WARP](../indexes/warp.md)（`"warp"`）。

| 速览项 | 说明 |
| --- | --- |
| 推荐默认索引 | [SIMQ](../indexes/simq.md)（`"simq"`） |
| 精确基线索引 | [WARP](../indexes/warp.md)（`"warp"`） |
| 数据集载荷 | `vsag::MultiVector`（`MultiVectors`）或 `vsag::MultiVector16`（`Float16MultiVectors`）+ `MultiVectorDim(dim)` |
| 支持 `dtype` / `metric_type` | `"float32"` 或 `"float16"`；`simq` 仅支持 `"ip"`，`warp` 支持 `"ip"` 与 `"l2"`（均不支持 `"cosine"`） |
| 语言支持 | 仅 C++17+（定义于 `include/vsag/dataset.h`；`pyvsag`、C API 与 TypeScript 暂未绑定） |
| 相关文档 | [过滤与混合搜索](../advanced/filtered_search.md)、[查询模式](query_modes.md)、[RaBitQ x+y Split](../quantization/rabitq_split.md) |

## SIMQ 与 WARP 选型对比

`simq` 与 `warp` 共用完全一致的 `Dataset` 多向量数据结构，无需改动数据构造代码即可在同一份底库与查询上对比近似召回率与精确真值：

| 对比维度 | [SIMQ](../indexes/simq.md)（`"simq"`） | [WARP](../indexes/warp.md)（`"warp"`） |
| --- | --- | --- |
| 检索流水线 | 两阶段检索：代表图 token 分区粗排（`coarse_k`）+ 候选文档 MaxSim 精排（`rerank_k`）。 | 全量精确扫描：遍历所有存活文档计算精确 MaxSim（可通过 `parallelism` 多线程加速）。 |
| 支持的 `metric_type` | 仅 `"ip"`。 | `"ip"` 与 `"l2"`。 |
| Token 量化与存储 | 支持 `fp32`、`fp16`、`bf16`、`sq8_uniform` 及静态 `rabitq_split`；`base_io_type` 默认 `"async_io"`。 | 支持 `fp32`、`fp16`、`bf16`、`sq8_uniform`；`base_io_type` 默认 `"block_memory_io"`。 |
| 增删改能力 | 支持 `Build` 与增量 `Add`（`SetImmutable` 后或 `rabitq_split` 下除外）；不支持 `Remove` 与 `UpdateVector`。 | 支持 `Build`、`Add` 与 `Remove`（仅 `MARK_REMOVE`）；不支持 `UpdateVector`。 |
| 持久化方式 | 支持 `Serialize` / `Deserialize`（调用 `SetImmutable()` 后输出紧凑 v4 格式）；不支持 `SerializeStreaming`。 | 同时支持 `Serialize` / `Deserialize` 与 `SerializeStreaming` / `Index::Load`。 |
| 典型适用场景 | 中大规模多向量语料的在线低延迟延迟交互检索。 | 数千篇规模的小型集合检索，以及评测 `simq` 召回率的精确真值生成。 |

目前多向量数据结构（`vsag::MultiVector`、`vsag::MultiVector16` 与 `Dataset::MultiVectorDim`）仅通过 C++ 接口暴露，Python `pyvsag`、[C API](../guide/c_api.md) 与 TypeScript 绑定暂不支持。

## 最小可运行示例

每个 `vsag::MultiVector`（见 `include/vsag/dataset.h`）包含 `len_`（该文档或查询的 token 数）和 `vectors_`（长度为 `len_ * dim` 的连续浮点数组）。以下示例在内存中构建并查询 `"simq"`，随后复用同一份 `base` 与 `query` 仅用 3 行代码切换至 `"warp"` 计算精确 MaxSim 真值：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int
main() {
    vsag::init();

    constexpr int64_t num_docs = 200;
    constexpr int64_t dim = 32;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> val_dist(0.0F, 1.0F);
    std::uniform_int_distribution<uint32_t> tok_dist(4, 16);

    std::vector<int64_t> ids(num_docs);
    std::vector<uint32_t> doc_lens(num_docs);
    uint64_t total_tokens = 0;
    for (int64_t i = 0; i < num_docs; ++i) {
        ids[i] = i;
        doc_lens[i] = tok_dist(rng);
        total_tokens += doc_lens[i];
    }

    // 将所有文档的 token 连续存放在一块缓冲区中，配合 Owner(false) 零拷贝切片引用
    std::vector<float> token_pool(total_tokens * static_cast<uint64_t>(dim));
    for (float& v : token_pool) {
        v = val_dist(rng);
    }
    std::vector<vsag::MultiVector> base_mvs(num_docs);
    float* cursor = token_pool.data();
    for (int64_t i = 0; i < num_docs; ++i) {
        base_mvs[i].len_ = doc_lens[i];
        base_mvs[i].vectors_ = cursor;
        cursor += static_cast<uint64_t>(doc_lens[i]) * static_cast<uint64_t>(dim);
    }

    auto base = vsag::Dataset::Make()
                    ->NumElements(num_docs)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->MultiVectors(base_mvs.data())
                    ->MultiVectorDim(dim)
                    ->Owner(false);

    const std::string simq_build_params = R"({
        "dtype": "float32",
        "metric_type": "ip",
        "dim": 32,
        "index_param": {
            "base_io_type": "memory_io",
            "quantization_type": "fp16",
            "init_cluster_ratio": 0.2,
            "max_cluster_size": 64,
            "split_start_idx": 32,
            "coarse_k": 8,
            "rerank_k": 50
        }
    })";
    auto simq = vsag::Factory::CreateIndex("simq", simq_build_params).value();
    if (auto built = simq->Build(base); !built.has_value()) {
        std::cerr << "SIMQ Build failed: " << built.error().message << "\n";
        return 1;
    }

    // 构造包含 5 个查询 token 的多向量查询（NumElements 必须为 1）
    constexpr uint32_t query_tokens = 5;
    std::vector<float> query_buf(static_cast<uint64_t>(query_tokens) * dim);
    for (float& v : query_buf) {
        v = val_dist(rng);
    }
    vsag::MultiVector query_mv{query_tokens, query_buf.data()};
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->MultiVectors(&query_mv)
                     ->MultiVectorDim(dim)
                     ->Owner(false);

    auto approx = simq->KnnSearch(
        query, /*k=*/5, R"({"simq": {"coarse_k": 16, "rerank_k": 80}})").value();
    for (int64_t i = 0; i < approx->GetDim(); ++i) {
        std::cout << "simq id=" << approx->GetIds()[i]
                  << " distance=" << approx->GetDistances()[i] << "\n";
    }

    // 复用同一份 base 与 query，3 行切换至 WARP 获取精确 MaxSim 真值：
    auto warp = vsag::Factory::CreateIndex(
        "warp", R"({"dtype": "float32", "metric_type": "ip", "dim": 32})").value();
    warp->Build(base).value();
    auto exact = warp->KnnSearch(query, /*k=*/5, R"({"parallelism": 4})").value();
    std::cout << "warp exact top-1 id=" << exact->GetIds()[0]
              << " distance=" << exact->GetDistances()[0] << "\n";

    // 冻结只读状态并通过 Serialize / Deserialize 持久化 SIMQ（紧凑 v4 格式）
    if (auto frozen = simq->SetImmutable(); !frozen.has_value()) {
        std::cerr << "SetImmutable failed: " << frozen.error().message << "\n";
        return 1;
    }
    {
        std::ofstream out("simq.index", std::ios::binary);
        if (auto saved = simq->Serialize(out); !saved.has_value()) {
            std::cerr << "Serialize failed: " << saved.error().message << "\n";
            return 1;
        }
    }
    return 0;
}
```

独立运行示例参见 `examples/cpp/114_index_simq.cpp` 与 `examples/cpp/110_index_warp.cpp`。若输入已经是 IEEE 754 binary16 半精度数据（`"dtype": "float16"`），请改用 `vsag::MultiVector16`（`uint16_t* vectors_`）配合 `Dataset::Float16MultiVectors(...)` 传入，并同样设置 `MultiVectorDim(dim)`。

## MaxSim 距离语义与核心调优

### 查询 Token 级距离聚合公式

为与其他索引保持统一的**距离升序**返回约定（返回距离越小代表匹配度越高），VSAG 将每个查询 token 的最佳匹配转换为距离后再求和：

- **内积（`"ip"`，`simq` 与 `warp` 均支持）**：对每个查询 token $q_i$（$i = 1 \dots |Q|$），取文档所有 token 中的最小内积距离 $\min_{d_j \in D}(1 - \langle q_i, d_j \rangle) = 1 - \max_{d_j \in D}\langle q_i, d_j \rangle$，并对全部查询 token 求和：
  `distance = sum_{i=1..|Q|} (1 - max_{j=1..|D|} dot(q_i, d_j))`。当 token 内积大于 `1.0` 时，总距离可以为负数。
- **欧氏距离平方（`"l2"`，仅 `warp` 支持）**：对每个查询 token 取文档中最邻近 token 的 L2 平方距离并求和：
  `distance = sum_{i=1..|Q|} min_{j=1..|D|} ||q_i - d_j||^2`（恒为非负数）。

由于总距离由 $|Q|$ 个查询 token 的子项累加而成，其数值随查询 token 数 $|Q|$ 线性增长。配置 `RangeSearch` 的 `radius` 或 `KnnSearch` JSON 顶层的 `"threshold"` 时，需按实际查询 token 长度换算阈值。

### SIMQ 召回率、内存与磁盘 I/O 调优

| 参数 | 作用位置 | 默认值 | 作用与调优建议 |
| --- | --- | --- | --- |
| `coarse_k` | `index_param` 与 `"simq"` 搜索参数 | `8`（构建）/ `-1`（沿用构建值） | 每个查询 token 探测的代表图分区数；粗排漏召回时调高至 `16`–`64+`。 |
| `rerank_k` | `index_param` 与 `"simq"` 搜索参数 | `100`（构建）/ `-1`（沿用构建值） | 进入 MaxSim 精排的候选文档上限（建议 `>= topk`），直接决定召回率上限与精排 I/O 开销。 |
| `init_cluster_ratio` | `index_param` | `0.2` | 初始采样为种子中心的 token 比例 `(0, 1]`，常用起步区间为 `0.1`–`0.2`。 |
| `max_cluster_size` / `split_start_idx` | `index_param` | `64` / `32` | 触发分区分裂的 token 数阈值（`> 1`）与分裂起点 `(1, max_cluster_size)`，建议保持 `max_cluster_size` 约为 `2 * split_start_idx`。 |
| `quantization_type` | `index_param` | `"fp32"` | 文档与代表图存储量化：`"fp32"`、`"fp16"`（省一半空间）、`"bf16"` 或 `"sq8_uniform"`（约 4 倍压缩）。 |
| `rerank_quantization_type` | `index_param` | `"fp32"` | 静态 FP32 构建下可设为 `"rabitq_split"`（`rabitq_bits_per_dim_base` + `rabitq_bits_per_dim_precise <= 8`），用内存下界剪枝磁盘精排读取。 |
| `base_io_type` / `base_file_path` | `index_param` | `"async_io"` / `"./default_file_path"` | 纯内存检索显式设为 `"memory_io"` 或 `"block_memory_io"`；超内存语料用 `"async_io"` 搭配独立 `base_file_path` 与可选 `base_enable_read_cache`。 |

调优时可读取 `result->GetStatistics({"simq_coarse_candidate_count", "simq_rerank_candidate_count"})`，快速区分召回瓶颈来自 `coarse_k` 粗排候选不足还是 `rerank_k` 截断。

## 常见约束

- **必须设置 `MultiVectorDim(dim)` 且仅挂载一种多向量载荷**：底库与查询 `Dataset` 均须设置与顶层 `dim` 一致的 `MultiVectorDim(dim)`，并按 `dtype` 选择 `MultiVectors`（`"float32"`）或 `Float16MultiVectors`（`"float16"`）之一，不可同时设置。所有文档与查询都必须至少包含 1 个 token（`len_ >= 1`）。
- **共享扁平缓冲区切片务必调用 `Owner(false)`**：在默认的 `Dataset::Owner(true)` 下，`Dataset` 析构时会对每条记录的 `vectors_` 指针逐个执行 `delete[]`。若 `vectors_` 指向同一个 `std::vector<float>` 的内部切片而未设置 `->Owner(false)`，会导致非法释放崩溃。
- **仅支持单条查询调用（`NumElements(1)`）**：`simq` 与 `warp` 在 `KnnSearch`、`RangeSearch` 和 `CalcDistanceById` 中均拒绝批量查询（`query->GetNumElements() > 1`）。每次调用只能传入 1 条多向量查询；按 ID 计算距离时需调用接收 `DatasetPtr` 的重载（详见[查询模式](query_modes.md)）。
- **`SIMQ` 默认 `async_io` 路径与序列化方式**：`simq` 的 `base_io_type` 默认是 `"async_io"`（占位路径 `"./default_file_path"`）；纯内存场景请显式指定 `"base_io_type": "memory_io"`（或 `"block_memory_io"`），磁盘场景请为每个索引实例分配独立的 `"base_file_path"`。`simq` 使用 `Serialize` / `Deserialize` 持久化（序列化前调用 `SetImmutable()` 可省去构建维护数组），不支持 `SerializeStreaming` 与 `Index::Load`（`warp` 两种格式均支持）。
- **WARP 搜索 JSON 层级与更新限制**：`warp` 会忽略嵌套在 `{"warp": {...}}` 内的搜索键，`"parallelism"` 与 `"threshold"` 必须直接写在 JSON 顶层（如 `{"parallelism": 4}`）。`warp` 仅支持 `RemoveMode::MARK_REMOVE`，而 `simq` 不支持 `Remove` 与 `UpdateVector`（且在 `SetImmutable()` 后或 `"rabitq_split"` 模式下不支持增量 `Add`）。FP32 多向量输入切勿选用 `"int8"` 量化，压缩存储请使用 `"sq8_uniform"` 或 `"fp16"`。
