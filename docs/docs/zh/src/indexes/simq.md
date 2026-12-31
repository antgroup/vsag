<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp
-->

# SIMQ

SIMQ（Single Index for Multi-vector Query）是 VSAG 面向晚交互（late-interaction）多向量检索（如 ColBERT）的默认两阶段索引，其中每篇文档与查询均由变长 token 向量集合表示。它通过量化代表图（`coarse_k`）为每个查询 token 快速路由候选文档，再对前 `rerank_k` 篇候选文档按内积距离执行 MaxSim 精排打分。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"simq"` |
| 层级 / 状态 | Tier 1 — 推荐默认索引（多向量 MaxSim 检索；仅 C++） |
| 支持的 `dtype` | `float32`（`Dataset::MultiVectors`）、`float16`（`Dataset::Float16MultiVectors`） |
| 支持的 `metric_type` | `ip`（文档距离等于各查询 token 在文档 token 上最小 `1 - inner_product` 之和） |
| Token 存储与精排 | `fp32`、`fp16`、`bf16`、`sq8_uniform`、`int8`，或静态 `rabitq_split`（兼容别名 `rabitq_split_3_5`） |
| 支持的操作 | `Build`、`Add`（调用 `SetImmutable` 后或启用 `rabitq_split` 时除外）、`KnnSearch`、`RangeSearch`、`CalcDistanceById`、`SetImmutable` |
| 持久化接口 | `Serialize` / `Deserialize`（调用 `SetImmutable()` 后输出紧凑 v4 格式；不支持 `SerializeStreaming`） |

## 适用场景与选型边界

- **优先选择 SIMQ**：中大规模多向量语料的在线检索，全量暴力 MaxSim 开销过高，需要通过两阶段粗排路由加候选精排将延迟降至亚线性级别。
- **改选 [WARP](warp.md)**：数千篇以内的小规模多向量集合、生成精确 MaxSim 召回真值、使用 `l2` 多向量度量、需要 `MARK_REMOVE` 删除，或需要 `SerializeStreaming` / `Index::Load` 的场景。
- **改选其他模态索引**：每篇文档仅对应单条稠密向量时选 **[HGraph](hgraph.md)** 或 **[IVF](ivf.md)**；稀疏词项权重向量选 **[SINDI_V2](sindi_v2.md)**。

## 快速示例

多向量数据结构（`vsag::MultiVector`、`vsag::MultiVector16` 与 `Dataset::MultiVectorDim`）当前仅在 C++17+（`include/vsag/dataset.h`）中提供。推荐在单个连续缓冲区中集中存放所有 token 并设置 `Owner(false)`，避免逐篇文档独立分配堆内存：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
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

    const std::string build_params = R"({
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
    auto index_res = vsag::Factory::CreateIndex("simq", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_docs)->Dim(dim)->Ids(ids.data())
        ->MultiVectors(base_mvs.data())->MultiVectorDim(dim)->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    constexpr uint32_t query_tokens = 5;
    std::vector<float> query_buf(static_cast<uint64_t>(query_tokens) * dim, 0.5F);
    vsag::MultiVector query_mv{query_tokens, query_buf.data()};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)
        ->MultiVectors(&query_mv)->MultiVectorDim(dim)->Owner(false);

    auto result = index->KnnSearch(
        query, /*topk=*/10, R"({"simq": {"coarse_k": 16, "rerank_k": 80}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### 半精度（`float16`）多向量输入

设置 `"dtype": "float16"` 时，底库与查询均通过 `vsag::MultiVector16` 与 `Dataset::Float16MultiVectors(...)` 传入连续的 IEEE 754 binary16 位模式（`uint16_t*`）；切勿在同一 `Dataset` 上同时设置 `MultiVectors` 与 `Float16MultiVectors`：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <vector>

void AttachFp16MultiVectors(const vsag::DatasetPtr& base,
                            const vsag::DatasetPtr& query,
                            int64_t dim,
                            const std::vector<uint32_t>& doc_lens,
                            const std::vector<uint16_t*>& doc_bits,
                            uint32_t query_len,
                            uint16_t* query_bits,
                            std::vector<vsag::MultiVector16>& half_docs,
                            vsag::MultiVector16& half_query) {
    half_docs.resize(doc_lens.size());
    for (uint64_t i = 0; i < doc_lens.size(); ++i) {
        half_docs[i] = {doc_lens[i], doc_bits[i]};
    }
    base->Dim(dim)->Float16MultiVectors(half_docs.data())->MultiVectorDim(dim)->Owner(false);

    half_query = {query_len, query_bits};
    query->NumElements(1)->Dim(dim)->Float16MultiVectors(&half_query)->MultiVectorDim(dim)->Owner(false);
}
```

| 结构体字段 | 类型 | 说明 |
| --- | --- | --- |
| `len_` | `uint32_t` | 当前文档或查询包含的 token 向量数量。 |
| `vectors_` | `float*`（`MultiVector`）或 `uint16_t*`（`MultiVector16`） | 指向 `len_ * MultiVectorDim()` 个连续 `float` 或 IEEE binary16 半精度位模式。 |

### 可运行示例

- SIMQ 与 WARP 精确基线对照指南：[多向量检索](../scenarios/multi_vector_search.md)。
- 独立 C++ 示例程序：`examples/cpp/114_index_simq.cpp`。

## 构建参数

SIMQ 专有构建选项位于 `index_param` 内（传入未定义键会直接报错）。顶层需指定 `"dtype"`（`"float32"` 或 `"float16"`）、`"metric_type": "ip"` 与正整数 token 维度 `"dim"`（与 `MultiVectorDim(dim)` 一致）；可显式设置 `"repr": "multi_vector"`，而 `"extra_info_size"` 应保持默认 `0`（SIMQ 不读写 extra info）。

### 聚类切分、代表图与默认检索预算

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `init_cluster_ratio` | float | `0.2` | 抽样作为初始聚类种子的底库 token 比例，范围 `(0.0, 1.0]`。 |
| `max_cluster_size` | int64 | `64` | 触发 token 分区切分的簇内 token 数阈值（须 `> 1`）。 |
| `split_start_idx` | int64 | `32` | 溢出分区按距离排序后拆出新分区的起始下标，范围 `(1, max_cluster_size)`。 |
| `split_delay_seconds` | double | `0.0` | 增量 `Add` 首次溢出后延迟切分的非负秒数（`0.0` 表示立即切分）。 |
| `random_seed` | int64 | `42` | 初始 token 打乱与最多 4096 条量化训练采样的随机种子。 |
| `enable_build_centroid_updates` | bool | `false` | 初次 `Build` 并行插入 token 时动态更新簇中心，并以簇均值构建最终代表图。 |
| `build_thread_count` | uint64 | `1` | 聚类与内部构建图 / 代表图使用的工作线程数（建议 `>= 1`）。 |
| `support_duplicate` | bool | `false` | 允许编码完全相同的代表向量共享同一个代表 HGraph 节点。 |
| `deduplicate_storage` | bool | `false` | 在代表 HGraph 内共享重复向量的物理编码槽位（须同时开启 `support_duplicate: true`）。 |
| `coarse_k` | int64 | `8` | 每个查询 token 默认探测的最近代表簇数（`> 0`），可在查询时按请求覆盖。 |
| `rerank_k` | int64 | `100` | 默认送入 MaxSim 精排的候选文档上限（`> 0`），可在查询时按请求覆盖。 |

### Token 量化、分离编码精排与 IO

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `quantization_type` | string | `"fp32"` | 文档 token 与代表图的存储量化类型：`"fp32"`、`"fp16"`、`"bf16"`、`"sq8_uniform"` 或 `"int8"`。 |
| `rerank_quantization_type` | string | `"fp32"` | `"fp32"` 沿用 `quantization_type` 存储；`"rabitq_split"`（或兼容别名 `"rabitq_split_3_5"`）启用静态分离编码精排。 |
| `rabitq_bits_per_dim_base` | int | 未设置 | `"rabitq_split"` 必填：常驻内存的过滤位宽 `x`（范围 `[1, 7]`）。 |
| `rabitq_bits_per_dim_precise` | int | 未设置 | `"rabitq_split"` 必填：补充位宽 `y`（范围 `[1, 7]`，且 `x + y <= 8`）。 |
| `rabitq_bits_per_dim_query` | int | `32` | `"rabitq_split"` 可选查询位宽（仅支持 `32`）。 |
| `base_io_type` | string | `"async_io"` | 文档 token 编码 IO 后端：`async_io`、`uring_io`、`buffer_io`、`mmap_io`、`memory_io`、`block_memory_io` 或 `reader_io`。 |
| `base_file_path` | string | `"./default_file_path"` | `base_io_type` 采用磁盘后端（`async_io`、`uring_io`、`buffer_io`、`mmap_io`）时的文件路径。 |
| `base_enable_read_cache` | bool | `false` | 为 `async_io`、`uring_io`、`buffer_io` 或 `reader_io` 启用 128 KiB 页粒度的 LRU 读缓存。 |
| `base_cache_total_size` | uint64 | `268435456` | 读缓存字节上限（默认 256 MiB，按 128 KiB 页向下取整；不足一页时自动关闭缓存）。 |

### 静态 RaBitQ 分离编码精排（`rabitq_split`）

在 `dtype: "float32"`、`metric_type: "ip"` 且 `quantization_type: "fp32"` 的前提下，将 `rerank_quantization_type` 设为 `"rabitq_split"` 并配置 `rabitq_bits_per_dim_base`（`x`）与 `rabitq_bits_per_dim_precise`（`y`，满足 `x + y <= 8`，如 `3 + 5` 或 `2 + 6`）。此时 `x` 位过滤记录常驻内存，`y` 位补充记录存放在 `base_io_type`（支持 `memory_io`、`block_memory_io`、`buffer_io` 与 `async_io`），KNN 检索可通过概率下界剪枝（`rabitq_pruning: true`）跳过不必要的补充记录读取；详见 [RaBitQ x+y 拆分](../quantization/rabitq_split.md)。

- 文档与查询 token 必须为有限数值，且 L2 范数平方不超过 `FLT_MAX / 2^24`。
- 分离编码仅支持静态 `Build`：构建前后与反序列化后均不支持 `Add`。兼容模式 `"rabitq_split_3_5"` 固定采用 `3 + 5` 位宽，不接受 `rabitq_bits_per_dim_*` 字段。

## 搜索参数

检索参数传入 `"simq"` 子对象。仅对 `KnnSearch`，可附加与 `"simq"` 平级的有限顶层浮点键 `"threshold"`，仅保留最终返回距离 `<= threshold` 的文档（`RangeSearch` 改用接口参数 `radius` 与 `limited_size`）。共享解析器虽接受 `parallelism`、`factor` 与 `enable_reorder`，但 SIMQ 忽略这三项。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `coarse_k` | int64 | `-1`（沿用构建值） | 正数覆盖每个查询 token 探测的代表簇数（省略或 `<= 0` 时回退到构建值）。 |
| `rerank_k` | int64 | `-1`（沿用构建值） | 正数覆盖进入 MaxSim 精排的最大候选文档数（省略或 `<= 0` 时回退到构建值）。 |
| `rabitq_pruning` | bool | `true` | 仅 `rabitq_split` KNN：用概率下界剪枝补充码读取（`false` 对保留候选做全量 8 位打分；`RangeSearch` 忽略）。 |
| `adaptive_rerank` | bool | `false` | 忽略 `rerank_k` 上限，对粗排召回的全部候选做分离编码剪枝（仅支持开启 `rabitq_pruning: true` 的 `rabitq_split` KNN）。 |
| `timeout_ms` | int64 | 不限 | 在粗排后及精排批次间检查的毫秒级软超时预算（省略表示不限时；`<= 0` 会立即超时）。 |

### 搜索统计指标

`KnnSearch` 与 `RangeSearch` 均会在结果 `Dataset` 上附带 JSON 统计对象，便于区分粗排候选池过窄、过滤淘汰与精排截断的影响：

```cpp
#include <vsag/vsag.h>

#include <iostream>
#include <string>
#include <vector>

void PrintSimqStats(const vsag::DatasetPtr& result) {
    std::cout << result->GetStatistics() << "\n";
    std::vector<std::string> counters = result->GetStatistics(
        {"simq_coarse_candidate_count", "simq_rerank_candidate_count"});
    std::cout << "coarse=" << counters[0] << " rerank=" << counters[1] << "\n";
}
```

| 统计键 | 含义 |
| --- | --- |
| `dist_cmp` | 精排阶段在完整存储编码上执行的 MaxSim 距离计算次数（不含分离编码下界筛查）。 |
| `simq_coarse_dist_cmp` | 代表图 token 搜索阶段执行的距离计算次数。 |
| `simq_coarse_probe_count` | 所有查询 token 累计探测的代表簇总数。 |
| `simq_coarse_candidate_count` | 应用 `rerank_k` 截断前粗排召回的去重候选文档数。 |
| `simq_rerank_candidate_count` | 分离编码剪枝前保留的精排候选数（`adaptive_rerank: true` 时不受 `rerank_k` 限制）。 |
| `simq_filtered_candidate_count` | 精排阶段被调用方 `Filter` 拒绝的候选数。 |
| `simq_result_count` | 精排并应用 `topk` / `limited_size` 截断后最终返回的结果数。 |
| `simq_limited_size_applied` | `RangeSearch` 结果是否因 `limited_size` 被截断。 |

## 工作原理

`Build` 阶段，SIMQ 先对输入 token 编码并按 `init_cluster_ratio` 抽样种子 token 批量构建初始分区 HGraph，再将其余 token 路由至最近分区，并对超过 `max_cluster_size` 的溢出分区在 `split_start_idx` 处动态切分。随后每个分区选出一个代表 token（开启 `enable_build_centroid_updates: true` 时取簇均值）构建量化代表 HGraph，同时将完整文档 token 集合写入 `base_io_type`。查询时，每个查询 token 在代表图上探测 `coarse_k` 个簇并将关联文档去重合并为粗排候选池；接着 SIMQ 从内存或磁盘读取前 `rerank_k` 篇候选文档，在存储编码上计算 MaxSim 距离（`sum_q min_d (1 - <q, d>)`）并返回最终 `topk` 文档。

## 约束与常见问题

- **`base_io_type` 默认为 `"async_io"`**：纯内存索引请显式设为 `"memory_io"` 或 `"block_memory_io"`；使用磁盘后端时务必提供独立的 `"base_file_path"`。`"reader_io"` 为只读外部绑定后端，不能用于 `Build` 或 `Add`。
- **共享连续缓冲区务必配合 `Owner(false)`**：多向量 `Dataset` 若设为 `Owner(true)`，析构时会逐个释放每条记录的 `vectors_` 指针，指向同一扁平数组切片会导致崩溃。
- **浮点输入请勿选用 `quantization_type: "int8"`**：当前 `"int8"` 编码器直接按原始字节拷贝输入，不会对 `float32` 数值做标量压缩；请选用 `"fp32"`、`"fp16"`、`"bf16"` 或 `"sq8_uniform"`。
- **`rabitq_split` 剪枝下的超时返回**：`timeout_ms <= 0` 代表预算立即耗尽（不限时请直接省略该键）；`rabitq_split` KNN 若在下界扫描阶段超时会返回空结果（`is_timeout = true`），因为概率下界不能直接作为精排分数输出。
- **单条查询限制与 `SetImmutable()` 快照压缩**：`KnnSearch` 与 `RangeSearch` 要求 `NumElements(1)`，且不支持 `Remove` 与 `SerializeStreaming`。只读索引在 `Serialize` 前调用 `SetImmutable()` 可释放构建期维护向量并输出紧凑的 v4 格式。
- **聚类参数经验起点**：建议从 `init_cluster_ratio = 0.1`–`0.2`、`max_cluster_size = 2 * split_start_idx` 起步以保证切分均衡；调高召回时优先增大查询侧的 `rerank_k`。
- **Python（`pyvsag`）与 C API**：参见 [`pyvsag` 多向量索引指南](../guide/pyvsag.md#多向量索引simq) 与离线示例 `examples/python/114_index_simq.py`。
