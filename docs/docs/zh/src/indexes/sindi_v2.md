<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# SINDI_V2

SINDI_V2 是 VSAG 面向词法 BM25 与学习型稀疏表示（如 SPLADE、BGE-M3）的默认稀疏向量倒排索引。它基于固定大小文档窗口计算内积距离（`1 - inner_product`），并按词项（term-first）持久化倒排链，使检索仅从内存或磁盘按需读取查询命中的词项列表。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"sindi_v2"` |
| 层级 / 状态 | Tier 1 — 推荐默认索引（稀疏向量检索） |
| 支持的 `dtype` | `sparse`（顶层 `dim` 可省略，默认 `4096`） |
| 支持的 `metric_type` | `ip`（`distance = 1 - inner_product`） |
| 存储与精排编码 | 倒排链：`fp32`、`fp16` 或 `sq8`（`use_quantization`）；精排（`use_reorder: true`）：`fp32`、`fp16` 或 `dmq8` |
| 支持的操作 | `Build`、`Add`（可变内存 `term_io` 且非 `dmq8`）、`Remove`、`UpdateId`、`UpdateVector`、`GetStats`、`AnalyzeIndexBySearch`、`KnnSearch`、`RangeSearch`、`CalcDistanceById`、`Clone`、`EstimateMemory`、`SetImmutable` |
| 持久化接口 | `SerializeStreaming` / `Index::Load` 与 `Serialize` / `Deserialize`（支持导入旧版 SINDI） |

## 适用场景与选型边界

- **优先选择 SINDI_V2**：所有新建稀疏词项权重检索场景，无论全量常驻内存（`"term_io": {"type": "memory_io"}`）还是将倒排链与正排精排数据卸载至 SSD（`buffer_io`、`mmap_io`、`async_io`、`reader_io`）。
- 需要继续写出旧格式时保留 [SINDI](sindi.md)。
- **改选其他模态索引**：稠密单向量选 **[HGraph](hgraph.md)** 或 **[IVF](ivf.md)**；基于 MaxSim 打分的多向量集合选 **[SIMQ](simq.md)**。

## 快速示例

以下示例在内存中构建使用 `"fp16"` 倒排权重与 `"fp32"` 精排（`use_reorder: true`）的 SINDI_V2 索引。注意 `"term_io"` 默认是面向外部加载的只读 `{"type": "reader_io"}`，直接调用 `Build` 时需显式设为 `{"type": "memory_io"}` 或可写磁盘后端。

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    std::vector<int64_t> ids = {101, 102, 103};
    std::vector<uint32_t> d0_ids = {0, 3, 12};
    std::vector<float> d0_vals = {1.0F, 2.0F, 0.4F};
    std::vector<uint32_t> d1_ids = {1, 2, 12, 25};
    std::vector<float> d1_vals = {1.5F, 1.0F, 0.8F, 3.0F};
    std::vector<uint32_t> d2_ids = {0, 1, 2};
    std::vector<float> d2_vals = {0.8F, 0.9F, 1.1F};

    std::vector<vsag::SparseVector> docs = {
        {static_cast<uint32_t>(d0_ids.size()), d0_ids.data(), d0_vals.data(), 0, nullptr},
        {static_cast<uint32_t>(d1_ids.size()), d1_ids.data(), d1_vals.data(), 0, nullptr},
        {static_cast<uint32_t>(d2_ids.size()), d2_ids.data(), d2_vals.data(), 0, nullptr},
    };

    const std::string build_params = R"({
        "dtype": "sparse",
        "metric_type": "ip",
        "index_param": {
            "term_id_limit": 30000,
            "window_size": 50000,
            "doc_prune_ratio": 0.1,
            "use_quantization": "fp16",
            "use_reorder": true,
            "rerank_type": "fp32",
            "term_io": {"type": "memory_io"},
            "rerank_io": {"type": "block_memory_io"}
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("sindi_v2", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(static_cast<int64_t>(docs.size()))
        ->Ids(ids.data())
        ->SparseVectors(docs.data())
        ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    std::vector<uint32_t> q_ids = {0, 3};
    std::vector<float> q_vals = {1.0F, 1.5F};
    vsag::SparseVector q_vec{
        static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals.data(), 0, nullptr};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&q_vec)->Owner(false);

    auto result = index->KnnSearch(
        query, /*topk=*/2, R"({"sindi_v2": {"n_candidate": 50, "query_prune_ratio": 0.0}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Python（`pyvsag`）

在 `pyvsag` 中，稀疏批次通过压缩稀疏行（CSR）数组（`index_pointers`、`indices`、`values`）传入：

```python
import json
import numpy as np
import pyvsag

index_pointers = np.array([0, 3, 7, 10], dtype=np.uint32)
indices = np.array([0, 3, 12, 1, 2, 12, 25, 0, 1, 2], dtype=np.uint32)
values = np.array([1.0, 2.0, 0.4, 1.5, 1.0, 0.8, 3.0, 0.8, 0.9, 1.1], dtype=np.float32)
ids = np.array([101, 102, 103], dtype=np.int64)

build_params = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": "fp16",
        "use_reorder": True,
        "rerank_type": "fp32",
        "term_io": {"type": "memory_io"},
        "rerank_io": {"type": "block_memory_io"},
    },
})

index = pyvsag.Index("sindi_v2", build_params)
index.build(index_pointers=index_pointers, indices=indices, values=values, ids=ids)

q_ptrs = np.array([0, 2], dtype=np.uint32)
q_indices = np.array([0, 3], dtype=np.uint32)
q_values = np.array([1.0, 1.5], dtype=np.float32)

hit_ids, hit_dists = index.knn_search(
    index_pointers=q_ptrs,
    indices=q_indices,
    values=q_values,
    k=2,
    parameters=json.dumps({"sindi_v2": {"n_candidate": 50, "query_prune_ratio": 0.0}}),
)
print(hit_ids, hit_dists)
```

### 可运行示例

- 稀疏检索端到端指南与落盘配置：[稀疏向量检索](../scenarios/sparse_search.md)。
- 仓库示例与工具：`examples/cpp/109_index_sindi.cpp`、`examples/python/109_index_sindi.py`、`examples/python/110_index_sindi_sq8_dmq_reorder.py` 以及 `python/pyvsag/sparse.py` 中的稀疏 HDF5 加载辅助函数。

## 构建参数

SINDI_V2 构建参数均位于 `index_param` 内。顶层 `dtype` 固定为 `"sparse"`，`metric_type` 固定为 `"ip"`；顶层 `dim` 可省略（默认 `4096`），可选顶层 `extra_info_size` 用于附加定长二进制载荷（见 [Extra Info](../advanced/extra_info.md)）。

### 窗口划分、词典与构建期剪枝

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `term_id_limit` | uint32 | `1000000` | 词表上界，范围 `(0, 50000000]`（未开启 `remap_term_ids` 时限制最大原始 term ID，开启后限制不同词项总数）。 |
| `window_size` | uint32 | `50000` | 单个倒排窗口包含的文档数，范围 `[10000, 60000]`。 |
| `remap_term_ids` | bool | `false` | 将稀疏或跨度较大的外部 `uint32` term ID 紧凑重映射为内部连续编号。 |
| `avg_doc_term_length` | uint32 | `100` | 单篇文档平均非零词项数（`> 0`），仅用于 `EstimateMemory` 内存估算。 |
| `immutable` | bool | `false` | 构建阶段直接生成紧凑的只读内存倒排结构（开启后不支持增量 `Add`）。 |
| `doc_prune_ratio` | float | `0.0` | `Build` 与 `Add` 时按文档裁剪末尾低权重质量的比例，范围 `[0.0, 1.0)`。 |
| `term_prune_ratio` | float | `0.0` | `Build` 时在各窗口内按词项永久裁剪低权重倒排项的比例，范围 `[0.0, 1.0)`。 |
| `term_retain_threshold` | uint64 | `0` | `Build` 时单词项保留的全局倒排项上限，均摊至各窗口（`0` 表示不限制）。 |

### 量化、精排与 IO

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `use_quantization` | bool 或 string | `false` | 倒排权重编码：`false` 存 `fp32`，`true` 存 8 位 `sq8`，`"fp16"` 存半精度浮点。  同时支持字符串 `"fp32"` 和 `"sq8"`。 |
| `use_reorder` | bool | `false` | 保留正排文档存储，对粗排候选重新计算高精度或 `dmq8` 内积。 |
| `rerank_type` | string | `"fp32"` | 正排精排编码（非 `"fp32"` 须开启 `use_reorder: true`）：`"fp32"`、`"fp16"` 或 `"dmq8"`。 |
| `dmq_shared_codebook_threshold` | uint32 | `1024` | `rerank_type: "dmq8"` 下低频词项改用共享 DMQ 码本的倒排频次阈值。 |
| `rerank_layout` | uint32 | `0` | 按前 N 个高权重词项签名重排正排存储以提升局部性（`0` 关闭；需 `use_reorder: true` 且非 `dmq8`）。 |
| `term_io` | object | `{"type": "reader_io"}` | 倒排链 IO 后端：`memory_io`、`reader_io`，或需配置 `"file_path"` 的 `mmap_io`、`buffer_io`、`async_io`。 |
| `rerank_io` | object | `{"type": "block_memory_io"}` | 正排精排 IO 后端：`block_memory_io`（`memory_io` 自动归一至此）、`reader_io`、`mmap_io`、`buffer_io` 或 `async_io`。 |
| `posting_cache_capacity_bytes` | uint64 | `0` | 磁盘读取后端已解析倒排链的运行时 LRU 缓存字节上限（`0` 关闭；`memory_io` 与 `mmap_io` 不使用）。 |

### 构建期词项裁剪与磁盘 IO 规则

- **构建期词项裁剪**：当 `term_prune_ratio > 0` 或 `term_retain_threshold > 0` 时，`Build` 会在每个窗口内将各词项倒排链按权重降序排列，永久保留 `min(floor(count * (1 - term_prune_ratio)), floor(term_retain_threshold / window_count))` 条记录（非空链至少保留 `1` 条）。正排精排向量保持完整；后续增量 `Add` 不执行构建期词项裁剪。
- **文件路径与 `dmq8` 约束**：文件型 `term_io` 与 `rerank_io`（`mmap_io`、`buffer_io`、`async_io`）不可共用同一 `"file_path"`；文件型 `rerank_io` 省略 `"file_path"` 时自动派生为 `<term_io.file_path>.rerank`。设置 `rerank_type: "dmq8"` 时要求 `use_reorder: true`、`rerank_layout: 0` 且 `rerank_io` 为 `block_memory_io`，并禁用增量 `Add`。
- **运行时倒排缓存**：`posting_cache_capacity_bytes` 仅驻留于运行期内存，重新加载或调用 `SetIO` 时清空；在途查询持有的已淘汰缓冲区在查询返回后才释放，进程瞬时内存可能短暂略超该预算。

### Host 与发布时间元数据过滤（C++）

可变与不可变 SINDI_V2 索引均支持在 `KnnSearch` 中按精确字节匹配的来源域名 `"host"`（`Dataset::StringMetadata`）和按 UTC 自然日对齐的 `"publish_time_stamp"` Unix 秒级时间戳（`Dataset::Int64Metadata`）做分组路由与过滤，且跨普通与流式序列化完整保留（`RangeSearch` 不应用此过滤）：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <string>
#include <vector>

void AttachSparseMetadata(const vsag::DatasetPtr& base, const vsag::DatasetPtr& query) {
    static const std::vector<std::string> base_hosts = {"docs.example.com", "blog.example.com", ""};
    static const std::vector<int64_t> base_times = {1777593600, 1777680000, 0};  // 0 表示无发布时间
    base->StringMetadata("host", base_hosts.data())
        ->Int64Metadata("publish_time_stamp", base_times.data());

    static const std::string query_host = "docs.example.com";
    static const int64_t day_begin = 1777593600;
    static const int64_t day_end = 1777766399;
    query->StringMetadata("host", &query_host)
        ->Int64Metadata("publish_time_stamp_begin", &day_begin)
        ->Int64Metadata("publish_time_stamp_end", &day_end);
}
```

- **Host 过滤约定**：构建时每篇文档提供一条字符串（`""` 代表缺失 host），VSAG 内部自动分配并持久化紧凑字典编号。查询携带 `"host"` 时仅检索对应 host（`""` 仅匹配缺失 host 文档，未知 host 返回空集，省略 `"host"` 则检索全库）；一旦开启，后续每次可变 `Add` 都必须提供完整的 `"host"` 数组。
- **发布时间约定**：底库时间戳须为非负 Unix 秒（`0` 代表无时间戳：不带时间条件的查询包含该文档，带时间条件的查询排除该文档）；正数按 `timestamp / 86400` 归一为 UTC 自然日（须 `<= INT32_MAX`）。查询可传单个正数 `"publish_time_stamp"`（匹配同一 UTC 日）或成对正数 `"publish_time_stamp_begin"` 与 `"publish_time_stamp_end"`（`begin <= end`，UTC 日闭区间）。为保证精确按日过滤，命中窗口内会关闭词项级倒排截断。

## 搜索参数

检索参数传入 `"sindi_v2"` 子对象；与 `"sindi_v2"` 平级的可选顶层浮点键 `"threshold"` 用于丢弃 `KnnSearch` 中最终距离超过该上限的结果。共享解析器接受的 `parallelism`、`factor`、`enable_reorder` 以及旧版兼容键 `use_term_lists_heap_insert` 均被接受但忽略（是否精排由构建时的 `use_reorder` 决定，入堆策略自动自适应）。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `n_candidate` | uint32 | `0` | 送入精排的粗排候选数（`0` 默认取 `500 * topk`，显式设置须 `<= 500 * topk`）。 |
| `query_prune_ratio` | float | `0.0` | 扫描倒排链前跳过查询向量末尾低权重词项的比例，范围 `[0.0, 1.0)`。 |
| `term_prune_ratio` | float | `0.0` | 每条命中词项倒排链末尾跳过低存储权重的比例，范围 `[0.0, 1.0)`。 |
| `term_retain_threshold` | uint64 | `0` | 单词项全局扫描上限；正数限制每个非空窗口最多扫描 `max(1, floor(threshold / window_count))` 条。 |
| `filter_callback_limit` | uint64 | `0` | 单次带过滤 KNN 或范围检索调用 `Filter::CheckValid` 的次数上限（`0` 不限；触顶后返回已命中部分结果）。 |
| `window_parallelism` | uint32 | `1` | 不可变内存索引分区并行 KNN 请求的执行槽位数（含调用线程，范围 `[1, 16]`）。 |
| `parallel_n_candidate_ratio` | double | `2.0` | 分区局部候选总容量倍率 `R`（有限且 `>= 1.0`），各分区配额之和为 `ceil(R * n_candidate)`，归并后仍受 `n_candidate` 约束。 |
| `timeout_ms` | int64 | 不限 | 倒排扫描毫秒级软超时预算（串行路径超时返回部分结果，`window_parallelism > 1` 超时返回 `INTERNAL_ERROR`）。 |

叠加 `term_prune_ratio` 与 `term_retain_threshold` 后，每条非空查询词项链仍至少扫描 `1` 条记录。入堆策略按剪枝比例自动切换：当构建 `doc_prune_ratio` 与查询 `query_prune_ratio` 均 `<= 0.1` 时使用连续距离数组累加；任一大于 `0.1` 时切换为基于词项链的入堆路径。

### 分区并行 KNN（`SearchResource`，C++）

在不可变纯内存索引（`immutable: true` 或调用 `SetImmutable()` 后，且 `term_io` 为 `memory_io`）上启用 `window_parallelism > 1` 时，需先构造生命周期长于 `vsag::Engine` 的共享 `vsag::SearchResource`：

```cpp
#include <vsag/vsag.h>

#include <memory>
#include <string>

vsag::IndexPtr CreateParallelSindiV2(const std::string& build_params) {
    vsag::Resource common(vsag::Engine::CreateDefaultAllocator(), nullptr);
    vsag::SearchExecutionOptions execution;
    execution.helper_policy = vsag::SearchHelperPolicy::ELASTIC;
    execution.io = vsag::SearchIOResourceOptions{};  // 可选：启用独立的阻塞读 IO 线程池。

    static vsag::SearchResource search_resource(common, {}, execution);
    vsag::Engine engine(&search_resource);
    return engine.CreateIndex("sindi_v2", build_params).value();
}
```

- 并行路径下传入的非空 `Filter` 必须实现 `vsag::ConcurrentFilterProvider`（`include/vsag/concurrent_filter.h`）；可变索引、磁盘倒排、`RangeSearch`、归因分析或未注入 `SearchResource` 时自动保持串行执行。
- 由于各分区独立维护局部候选堆（规划分区数 `G = min(16, W, floor(ceil(R * N) / K_plan))`），截断与同分边界可能与串行近似检索存在细微差异；开启 `window_parallelism > 1` 后若触发 `timeout_ms`，会在安全回收后台任务后返回 `ErrorType::INTERNAL_ERROR` 而非部分结果集。

## 工作原理

![SINDI_V2 windowed inverted-list overview](../figures/indexes/sindi-overview.svg)

SINDI_V2 按 `window_size` 个内部 ID 将文档切分为固定窗口，使单窗口累加数组能够常驻 CPU 缓存，同时在存储层按词项（term-first）连续组织该词项的所有非空窗口（`{window_id, posting_count}[]`、窗口内局部文档号及量化权重）。查询时，SINDI_V2 先按 `query_prune_ratio` 过滤查询尾部的低权重词项，仅从内存或磁盘后端读取保留词项的倒排链，并逐窗口将部分内积累加进容量为 `n_candidate` 的粗排候选堆。若开启了 `use_reorder: true`，检索最后会从 `rerank_io` 读取前 `n_candidate` 篇候选文档的正排记录，按高精度计算 `1 - inner_product` 并返回最终 `topk` 结果。

## 从 SINDI 迁移

`Factory::CreateIndex("sindi", ...)` 和从旧快照自动加载的索引均使用 V2 执行，保留 `SINDI` 类型及旧统计字段。无删除时该入口继续写出旧格式。首次保存含删除标记的索引时，BinarySet 键和流式索引名切换为 `"sindi_v2"`，布局版本为 3。旧程序无法读取升级后的快照。

无 footer 的历史可变索引不包含自描述参数，需用匹配的构建参数显式创建实例。读取时自动识别，无需启用 `deserialize_without_footer`。不可变布局需要原始格式元数据。

2025 年早期的 FP32 格式使用 32 位窗口内 ID，窗口默认大小为 100,000。有 footer 时直接读取原始宽度。没有 footer 且原始窗口宽度不同于当前设置时，在 `index_param` 增加 `"legacy_window_size": 100000`（或实际宽度）。`window_size` 使用当前支持的范围，例如 50,000。导入按全局文档 ID 重新分窗，标签和权重保持不变。按窗口裁剪或限制候选数时，请重新评估召回率。

1. 保留旧快照。用旧版构建参数创建 `"sindi_v2"`，在 `index_param` 增加 `"term_io": {"type":"memory_io"}`，精排存储使用默认的 `block_memory_io`。保持窗口大小、量化、重映射和 `immutable` 等配置一致。
2. 在该实例上调用 `Deserialize`（BinarySet、ReaderSet 或输入流），流式格式用 `DeserializeStreaming`。直接调用 `Index::Load` 仍会按快照中的索引类型加载。
3. 旧快照没有保存逻辑删除标记。先从业务记录恢复删除状态，核对有效 ID、结果和召回率，再用 V2 序列化到新位置。无法核对时应从有效数据重建。

稀疏内积距离为 `1 - inner_product`，可以为负。使用 `RangeSearch` 时可传有限的负半径。

检索可以继续传 `"sindi"`。该键保留旧版 `n_candidate: 0` 取 k、重映射后查询词全部缺失时返回空结果等语义。同时提供两个键时优先使用 `"sindi_v2"`。并行策略统计使用 `sindi_v2_strategy`。

## 诊断

`GetStats()` 报告物理行数、有效行数、删除数、窗口与倒排链分布。结构指标包含尚未回收的记录，质量抽样只使用有效行。`AnalyzeIndexBySearch` 支持批量稀疏查询，输出耗时、结果数、预计扫描的倒排项数、召回率、裁剪与量化偏差、精排前后召回率。过滤、阈值或范围请求只报告实际搜索的结果数和耗时，不使用无过滤的全库真值。

在搜索参数顶层添加 `"analyze": {"base_path":"base.csr","save_groundtruth_path":"gt.bin"}` 可生成真值。CSR 需按内部插入顺序包含每个物理行，包括已删除行。再次分析用 `groundtruth_path` 读取与当前有效标签和查询匹配的真值。未提供原始数据时，FP32 精排提供精确参考，FP16 和 DMQ8 提供近似参考。缺失指标的原因见 `_analysis.skipped`。

使用原始向量生成真值时，`doc_prune_recall` 比较文档裁剪前后的 top-k，`quantization_recall` 衡量关闭查询裁剪后的 SQ8 候选覆盖率。直接加载真值时，前者沿用旧版候选覆盖率，并通过 `doc_prune_recall_reference` 标明。生成真值需要逐查询扫描有效文档，建议离线抽样分析。

## 约束与常见问题

- 新写入的快照需要 V2 读取器。含删除标记的快照使用布局版本 3，升级所有读取器后再启用删除。
- **直接构建需显式指定可写 `term_io`**：`"term_io"` 默认是供外部 Reader 挂载的只读 `{"type": "reader_io"}`；内存构建请设为 `{"type": "memory_io"}`，落盘构建请设为带 `"file_path"` 的 `"buffer_io"`、`"mmap_io"` 或 `"async_io"`。
- `Remove` 只支持逻辑删除（`MARK_REMOVE`）。`UpdateVector` 沿用旧版的向量兼容性检查，不改写倒排或精排向量，DMQ8 精排不支持此检查。增量写入需使用可变内存索引和非 DMQ8 精排。
- **词项编号越界检查**：`remap_term_ids: false` 时，输入中的每个 term ID 都必须 `<= term_id_limit`；外部词表编号稀疏或跨度很大时请开启 `remap_term_ids: true`。
- **距离出现负值属于正常现象**：由于距离定义为 `1 - inner_product`，未归一化的 BM25 或 SPLADE 向量在 `inner_product > 1.0` 时会返回负距离（数值越小 / 越负代表越相似）。

## 实验性与高阶参数（Tier 3）

> [!NOTE]
> 以下 `"sindi_v2"` 搜索键属于 **`[Experimental]`（实验性，Tier 3）** 并行精排读取与诊断开关，仅用于受控的性能剖析与一致性对照评测。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `parallel_rerank_reads` | bool | `false` | `[Experimental]` 分区并行 KNN 下，在共享 `SearchResource` 槽位上限内并行调度多批次 `async_io`（libaio）精排读取。 |
| `profile_search` | bool | `false` | `[Experimental]` 采集分区墙钟耗时、重叠阶段工作量与精排逻辑读取指标（`sindi_v2_rerank_read_*`）。 |
| `diagnose_search` | bool | `false` | `[Experimental]` 对有界候选堆与最终结果计算摘要哈希用于受控对比（哈希相同不等价于逐项证明相等）。 |
| `profile_cpu` | bool | `false` | `[Experimental]` 采集调用线程与后台 worker 的线程 CPU 时间（系统时钟不可用时显式标注）。 |

- 开启 `profile_search` 时，各阶段累计工作耗时与墙钟耗时相互重叠，不可直接相加；`sindi_v2_rerank_read_us` 记录调用线程墙钟耗时，而 `sindi_v2_rerank_read_sum_us` 累加各读取任务耗时（同步直接读取回退也会记为 `sindi_v2_rerank_read_tasks=1`）。`execution_complete` 表示扫描完整结束，`complete` 仅表示距离计数覆盖。
