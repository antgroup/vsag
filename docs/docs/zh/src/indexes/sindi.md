<!-- vsag-doc
tier: 3
category: index
status: legacy
languages: cpp, python
-->

# SINDI（旧版）

SINDI（**S**parse **IN**verted **D**ense **I**ndex）是 VSAG 早期的纯内存、按窗口优先组织的稀疏向量倒排索引（固定 `dtype: "sparse"`、`metric_type: "ip"`）。所有新建稀疏检索业务请直接使用 **[SINDI_V2](sindi_v2.md)**（`"sindi_v2"`）；`"sindi"` 仅保留用于兼容存量持久化快照。

> [!IMPORTANT]
> **`[Legacy]`** 使用 SINDI 加载已有的 `"sindi"` 快照。新建索引请参考 [SINDI_V2 主要功能](sindi_v2.md#主要功能)。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"sindi"` |
| 层级 / 状态 | Tier 3 — `[Legacy]`（新业务请改用 `"sindi_v2"`） |
| 支持的 `dtype` | `sparse` |
| 支持的 `metric_type` | `ip`（返回距离 `1 - inner_product`） |
| 倒排权重格式 | `false`（FP32）、`"fp16"`（FP16）、`true`（SQ8） |
| 支持的操作 | `Build`、`Add`（可变且非 DMQ8 模式）、`Remove`（`MARK_REMOVE`、可选的 `FORCE_REMOVE`）、`UpdateId`、`KnnSearch`、`RangeSearch`、`CalcDistanceById`、`SetImmutable` |
| 持久化接口 | `SerializeStreaming` / `Index::Load` 与 `Serialize` / `Deserialize`（与 `"sindi_v2"` 快照不互通） |

## 适用场景与选型边界

- **优先选择 [SINDI_V2](sindi_v2.md)（`"sindi_v2"`）**：所有新建 BM25、SPLADE、BGE-M3 稀疏检索场景，需要磁盘倒排或正排卸载，或需要绑定 `extra_info` 附加元数据时；详见[稀疏向量检索](../scenarios/sparse_search.md)。
- **仅在存量兼容时保留 SINDI（`"sindi"`）**：线上已有 `"sindi"` 持久化快照且暂不重刷索引时用于加载与维护。
- **改选其他索引**：稠密单向量检索选 **[HGraph](hgraph.md)** 或 **[IVF](ivf.md)**；多向量集合 MaxSim 检索选 **[SIMQ](simq.md)**。

## 快速示例

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();

    std::vector<int64_t> ids = {101, 102};
    std::vector<uint32_t> doc0_ids = {0, 3, 12};
    std::vector<float> doc0_vals = {1.0F, 2.0F, 0.4F};
    std::vector<uint32_t> doc1_ids = {1, 3, 25};
    std::vector<float> doc1_vals = {1.5F, 0.8F, 3.0F};
    std::vector<vsag::SparseVector> docs = {
        {static_cast<uint32_t>(doc0_ids.size()), doc0_ids.data(), doc0_vals.data()},
        {static_cast<uint32_t>(doc1_ids.size()), doc1_ids.data(), doc1_vals.data()},
    };

    const std::string build_params = R"({
        "dtype": "sparse",
        "metric_type": "ip",
        "dim": 128,
        "index_param": {
            "term_id_limit": 30000,
            "window_size": 50000,
            "use_quantization": "fp16",
            "use_reorder": true,
            "rerank_type": "fp32"
        }
    })";
    auto index = vsag::Factory::CreateIndex("sindi", build_params).value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(static_cast<int64_t>(docs.size()))
                    ->Ids(ids.data())
                    ->SparseVectors(docs.data())
                    ->Owner(false);
    index->Build(base);

    std::vector<uint32_t> q_ids = {0, 3};
    std::vector<float> q_vals = {1.0F, 1.5F};
    vsag::SparseVector q_vec{static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals.data()};
    auto query = vsag::Dataset::Make()->NumElements(1)->SparseVectors(&q_vec)->Owner(false);
    auto result = index->KnnSearch(
        query, /*k=*/2, R"({"sindi": {"n_candidate": 50}})").value();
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

index_pointers = np.array([0, 3, 6], dtype=np.uint32)
indices = np.array([0, 3, 12, 1, 3, 25], dtype=np.uint32)
values = np.array([1.0, 2.0, 0.4, 1.5, 0.8, 3.0], dtype=np.float32)
ids = np.array([101, 102], dtype=np.int64)

build_params = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 128,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "use_quantization": "fp16",
        "use_reorder": True,
    },
})

index = pyvsag.Index("sindi", build_params)
index.build(index_pointers=index_pointers, indices=indices, values=values, ids=ids)

q_ptrs = np.array([0, 2], dtype=np.uint32)
q_idx = np.array([0, 3], dtype=np.uint32)
q_vals = np.array([1.0, 1.5], dtype=np.float32)
hit_ids, hit_dists = index.knn_search(
    index_pointers=q_ptrs,
    indices=q_idx,
    values=q_vals,
    k=2,
    parameters='{"sindi": {"n_candidate": 50}}',
)
print(hit_ids, hit_dists)
```

### 可运行示例

- C++ 稀疏向量构建与检索：`examples/cpp/109_index_sindi.cpp`。
- Python CSR 构建、检索与 DMQ8 压缩精排：`examples/python/109_index_sindi.py` 与 `examples/python/110_index_sindi_sq8_dmq_reorder.py`。

## 构建参数

构建参数位于 `index_param` 内。顶层 `dtype` 必须为 `"sparse"`，`metric_type` 必须为 `"ip"`。顶层 `dim` 可省略（默认 `4096`），它不限制词项 ID 范围。未开启重映射时，`term_id_limit` 应不小于最大词项 ID。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `term_id_limit` | int | `1000000` | 允许的最大词项 ID，含上界，取值 `[1, 50000000]`。开启重映射后限制去重后的词项数。 |
| `window_size` | int | `50000` | 单个倒排窗口容纳的文档数，范围 `[10000, 60000]`。 |
| `doc_prune_ratio` | float | `0.0` | 构建时每篇文档按权重丢弃尾部低权词项的比例，范围 `[0.0, 1.0)`。 |
| `term_prune_ratio` | float | `0.0` | `Build` 时每窗口内各词项永久裁剪低权重倒排项的比例，范围 `[0.0, 1.0)`。 |
| `term_retain_threshold` | uint64 | `0` | `Build` 时单词项跨窗口保留的倒排项总上限（均分至各窗口，`0` 表示不限）。 |
| `use_quantization` | bool 或 string | `false` | 倒排权重存储格式：`false`（FP32）、`"fp16"`（FP16）或 `true`（首次构建校准的 SQ8）。 |
| `use_reorder` | bool | `false` | 在内存中保留完整正排存储，对倒排粗排候选集重新精确打分。 |
| `rerank_type` | string | `"fp32"` | 正排存储格式（非默认值须开启 `use_reorder: true`）：`"fp32"`、`"fp16"` 或 `"dmq8"`。 |
| `dmq_shared_codebook_threshold` | uint32 | `1024` | 仅 `rerank_type: "dmq8"`：出现次数不超过该阈值的低频词共享同一码本（`0` 关闭共享）。 |
| `remap_term_ids` | bool | `false` | 将稀疏或哈希产生的 32 位外部词项 ID 紧凑重映射为受 `term_id_limit` 约束的内部 ID。 |
| `avg_doc_term_length` | int | `100` | 每篇文档平均非零词项数正整数提示值，仅用于 `EstimateMemory` 内存估算。 |
| `enable_hard_remove` | bool | `false` | 允许可变 SINDI 物理删除文档并复用空槽。 |
| `immutable` | bool | `false` | `Build` 期间逐窗口压实为只读布局以大幅降低峰值内存；开启后拒绝增量 `Add`。 |
| `deserialize_without_footer` | bool | `false` | 加载无尾部元数据（footer）的早期历史快照时跳过 footer 读取。 |
| `deserialize_without_buffer` | bool | `false` | 可变快照加载时直接从 `Reader` 流式读取，省去整体读入内存缓冲区的加载峰值。 |

- **只读（`immutable`）快照要求**：以 `immutable: true` 保存的快照必须加载到同样配置了 `immutable: true` 的实例中。可变与只读运行态均支持 `SerializeStreaming` / `Index::Load`、`Serialize` / `Deserialize` 以及基于 `DatasetPtr` 的 `CalcDistanceById`（见[查询模式](../scenarios/query_modes.md#按-id-计算距离)）。
- **构建期词项裁剪**：`Build` 同时启用 `term_prune_ratio` 与 `term_retain_threshold` 时，每个非空窗口列表按权重降序保留 `min(floor(count * (1 - term_prune_ratio)), floor(term_retain_threshold / window_count))` 条（至少保留 1 条）；后续增量 `Add` 不执行构建期词项裁剪。

### 硬删除

创建可变 `sindi` 索引时设置 `index_param.enable_hard_remove` 为 `true`。切换此选项需要用原始向量重建。两种快照接口都要求读写端使用相同模式，旧版程序无法读取新格式。

```cpp
auto removed = index->Remove(std::vector<int64_t>{42, 43}, vsag::RemoveMode::FORCE_REMOVE);
```

- 每个存在的 ID 只计一次，包括之前已标记删除的 ID。不存在的 ID 计零次。默认的 `MARK_REMOVE` 仍保留存储，`GetNumberRemoved()` 仅统计标记删除的数量。
- 硬删除会压实受影响的倒排表、释放文档记录，后续写入优先复用空槽。批量提交 ID 能合并倒排表扫描。写操作持有独占锁，大批量写入可能延长查询等待时间。过滤回调中请避免再次调用同一索引。
- 关闭精排时，每个文档会额外存储压缩词项 ID，用于定位倒排表。槽位元数据和分配器容量可能保留在历史峰值，内存可复用后 RSS 也可能保持高位。`GetMemoryUsage()` 会遍历槽位和倒排表容量。`GetStats()` 仅提供计数，暂不支持检索分析。
- 此选项不适用于 `sindi_v2`、只读布局、DMQ8、无 footer 加载以及 host 或时间元数据。调用 `SetImmutable()` 后禁止继续写入。开启词项重映射时，若词典容量耗尽，整批写入失败。可先硬删除旧 ID 来释放不再使用的词项。

### Host 过滤

SINDI 与 [SINDI_V2](sindi_v2.md) 均支持在 `Build` 或可变 `Add` 时按来源域名（`"host"` 字符串元数据，无 host 传空串 `""`）分组内部 ID，并在 `KnnSearch` 时仅检索目标 host：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <string>

void attach_host_metadata(const vsag::DatasetPtr& base,
                          const std::string* base_hosts,
                          const vsag::DatasetPtr& query,
                          const std::string* query_host) {
    base->StringMetadata("host", base_hosts);
    query->StringMetadata("host", query_host);
}
```

- `"host"` 字符串按字节精确匹配，不做大小写折叠；内部字典随索引自动序列化（旧版数值型 `host_id` 会被拒绝）。
- 可变索引一旦在构建时启用 `"host"` 元数据，后续每次 `Add` 都必须提供完整的 `"host"` 数组。
- 查询省略 `"host"` 时检索全库；传 `""` 仅匹配缺失 host 的文档；未知 host 返回空结果。Host 过滤仅作用于 `KnnSearch`，`RangeSearch` 保持全库扫描。

### 发布时间过滤

通过 `"publish_time_stamp"` 为每篇文档附加一个秒级 Unix 时间戳（`int64_t`，`0` 表示无发布时间），即可在 `KnnSearch` 中按 UTC 自然日（`timestamp / 86400`）做单日或闭区间过滤：

```cpp
#include <vsag/vsag.h>

#include <cstdint>

void attach_publish_time(const vsag::DatasetPtr& base,
                         const int64_t* base_times,
                         const vsag::DatasetPtr& single_day_query,
                         const int64_t* query_time,
                         const vsag::DatasetPtr& range_query,
                         const int64_t* time_begin,
                         const int64_t* time_end) {
    base->Int64Metadata("publish_time_stamp", base_times);
    single_day_query->Int64Metadata("publish_time_stamp", query_time);
    range_query->Int64Metadata("publish_time_stamp_begin", time_begin)
        ->Int64Metadata("publish_time_stamp_end", time_end);
}
```

- 底库时间戳须 `>= 0` 且换算后的 UTC 日不超过 `INT32_MAX`；取值为 `0` 的文档在不带时间条件时可正常检索，但不会命中任何时间过滤查询。
- 查询侧可传单日 `"publish_time_stamp"`（`> 0`），或成对传入闭区间 `"publish_time_stamp_begin"` 与 `"publish_time_stamp_end"`（`0 < begin <= end`），二者不可混用。
- 启用时间元数据的构建会先按时间排序切分 `window_size` 分区（若同时提供 `"host"` 则在分区内继续按 host 聚合）。可变索引支持后续带时间戳的增量 `Add` 追加新时间段（`immutable: true` 与 `rerank_type: "dmq8"` 仍为只读）。

## 搜索参数

搜索选项位于 `"sindi"` 子对象内；与 `"sindi"` 平级的顶层可选浮点键 `"threshold"` 可丢弃距离超过该阈值的 `KnnSearch` 结果。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `algorithm` | string | `"sindi"` | `"sindi"` 使用原有的稀疏内积检索，`"maxscore"` 使用窗口级 MaxScore 执行弱与（Weak AND）检索。 |
| `n_candidate` | int | `0` | 粗排候选堆容量预算，实际生效值为 `N = max(n_candidate, topk)`（`0` 即取 `topk`）。 |
| `query_prune_ratio` | float | `0.0` | 扫描倒排链前跳过查询向量中最低权重词项的比例，范围 `[0.0, 1.0)`。 MaxScore 只接受 `0`。 |
| `term_prune_ratio` | float | `0.0` | 查询时跳过每条倒排链尾部低权重倒排项的比例，范围 `[0.0, 1.0)`。 MaxScore 只接受 `0`。 |
| `term_retain_threshold` | uint64 | `0` | 单词项跨所有窗口最多扫描的倒排项总数（`0` 关闭；非空窗口至少扫描 1 条）。 MaxScore 只接受 `0`。 |
| `filter_callback_limit` | uint64 | `0` | 单次过滤检索调用用户 `Filter::CheckValid` 的上限（`0` 不限；触达后提前返回已匹配候选）。 |
| `window_parallelism` | int | `1` | 含调用线程的执行槽位上限（`[1, 16]`）；`> 1` 启用 `immutable: true` 内存索引的近似并行 KNN。 MaxScore 只接受 `1`。 |
| `parallel_n_candidate_ratio` | double | `2.0` | 并行分区局部堆总容量倍率（`>= 1.0`），总容量为 `ceil(ratio * max(n_candidate, topk))`。 |
| `profile_cpu` | bool | `false` | 在检索统计中采集调用线程与后台工作线程的 CPU 微秒耗时（`sindi_search_cpu_us` 等）。 |
| `timeout_ms` | int | 不限 | 窗口扫描阶段的毫秒级软超时预算。 MaxScore 在每个窗口结束后检查超时，可能返回部分结果。 |

- **只读并行 KNN 要求**：`window_parallelism > 1` 仅支持 `immutable: true` 的内存 KNN 查询，且宿主需以 `vsag::SearchResource`（声明于 `include/vsag/search_resource.h`）初始化 `vsag::Engine`，否则自动回退至串行 `window_parallelism = 1`。带过滤的并行查询还要求 `Filter` 实现 `vsag::ConcurrentFilterProvider`（`include/vsag/concurrent_filter.h`）；详见[运行时集成与资源管理](../tuning/runtime_integration.md)。
- **继承键与废弃键处理**：`parallelism`、`factor`、`enable_reorder` 与 `use_term_lists_heap_insert` 会被忽略（是否精排由构建期 `use_reorder` 决定）；`worker_n_candidate`、`filter_callback_limit_weight` 与 `window_scheduler` 会直接报错拒绝。

### 用 MaxScore 检索预计算的 BM25 分数

在已有 SINDI 索引上执行弱与检索时，将下方搜索参数传给 `KnnSearch`。文档的 `SparseVector::ids_` 保存词项 ID，
`vals_` 保存每个词项对该文档的 BM25 分数。每篇文档内的词项 ID 必须唯一，文档分数与查询权重必须为非负有限数。
MaxScore 要求查询权重使用 FP32（`dtype` 为 `sparse` 或 `float32`）。即使启用 `remap_term_ids`，也不接受按 FP16 或 BF16 紧密排列的查询权重。
倒排表的存储精度可独立配置，支持 FP16 和 SQ8 量化。
如果文档分数已包含 IDF 和长度归一化，查询权重填 1 即可。也可以把 IDF 放在查询端，只计入一次。

```json
{
    "sindi": {
        "algorithm": "maxscore"
    }
}
```

文档只需命中部分词项。MaxScore 返回正分文档，得分为 `sum(query_weight * document_value)`，距离为 `1 - score`。
VSAG 不在查询时计算词频、文档长度或 IDF。两种算法读取相同的 value，无法在这一个字段里同时存储两套独立权重。

MaxScore 直接取每个窗口中按 value 降序排列的倒排表首项计算得分上界。上界之和达不到当前入堆门槛的词项只为已有候选补分。
候选和上界仅在查询期间存在，无需新增索引字段或重建已有索引。倒排表按 value 排序，补分时仍可能扫描整条文档 ID 列表。

- 适用于 mutable 和 immutable SINDI 的串行 KNN。保持 `window_parallelism = 1`，查询时的 `query_prune_ratio`、`term_prune_ratio`、`term_retain_threshold` 均为 0。不支持范围检索或 `expected_labels` 诊断。
- 要保留原始 BM25 分数，使用 FP32，关闭构建裁剪和重排。构建裁剪会永久删除部分词项，FP16 使用舍入后的权重，SQ8 与默认路径一样使用量化码粗排。启用重排时，仍对候选集执行原有重排。超时或达到过滤回调上限可能只返回部分结果。

## 工作原理

![SINDI overview](../figures/indexes/sindi-overview.svg)

SINDI 将文档按固定 `window_size` 划分为多个窗口，在每个窗口内部为每个词项维护 `(doc_id, weight)` 倒排表，并支持在构建期按 `doc_prune_ratio` / `term_prune_ratio` 裁剪低权项以及按 FP16 或 SQ8 量化权重。查询时，SINDI 仅遍历查询保留非零词项对应的各窗口倒排表，在容量为 `N = max(n_candidate, topk)` 的候选堆中累加内积得分并换算为 `distance = 1 - inner_product`。若启用了 `use_reorder: true`，候选集会在未裁剪的内存正排存储（`fp32`、`fp16` 或 `dmq8`）上重新打分后输出最终 `topk`。由于其窗口优先内存布局不支持按词项的磁盘按需读取，新建部署请迁移至 [SINDI_V2](sindi_v2.md)。

## 约束与常见问题

- **仅支持稀疏内积**：`dtype` 必须为 `"sparse"`，`metric_type` 必须为 `"ip"`。当未归一化权重的 `inner_product > 1` 时，返回距离 `1 - inner_product` 为负数（越小越相似）；但 `RangeSearch` 要求 `radius >= 0.0`。
- **区分 `dim` 与 `term_id_limit`**：对于 `{0: 0.1, 2: 0.5, 177: 0.8}`，非零项数为 `3`，未开启重映射时 `term_id_limit` 至少须设为 `177`。外部词表 ID 存在大段空洞时请开启 `remap_term_ids: true`。
- **不支持 `extra_info`**：以 `extra_info_size > 0` 创建 `"sindi"` 会返回 `INVALID_ARGUMENT`；需要定长附加字节载荷时请改用 [SINDI_V2](sindi_v2.md)。
- **增删改限制**：`FORCE_REMOVE` 需要开启 `enable_hard_remove: true`。开启 `immutable: true` 或 `rerank_type: "dmq8"` 后不支持增量 `Add` 与 `UpdateVector`。
- **快照格式边界**：`"sindi"` 与 `"sindi_v2"` 快照互不兼容；加载时 `immutable` 配置必须与写出端一致；启用了 `"fp16"` 权重或 v2 发布时间元数据的快照无法被早于该格式引入的旧版 VSAG 读取。
