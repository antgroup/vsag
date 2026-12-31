<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# SINDI_V2

SINDI_V2 是 VSAG 推荐的稀疏向量索引，适用于 BM25 词项权重、SPLADE 和 BGE-M3 的稀疏向量。索引按词项组织倒排表，查询时可从内存或磁盘按需读取相关词项的数据。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"sindi_v2"`（Tier 1，推荐） |
| 输入配置 | `"dtype": "sparse"`，`"metric_type": "ip"`。文档和查询均由一组 `(词项 ID, 权重)` 表示。 |
| 距离 | `1 - 内积`，按距离升序返回。内积大于 1 时，距离为负数。 |
| 快速导航 | [快速上手](#快速上手) · [构建参数](#构建参数) · [搜索参数](#搜索参数) · [索引维护](#索引维护与使用限制) |

## 主要功能

| 功能 | 说明 |
| --- | --- |
| [索引构建与维护](#索引维护与使用限制) | 支持批量构建、增量写入、修改文档 ID 和只读模式。 |
| [词项 ID 重映射](#词表与剪枝) | 将分布稀疏的词项 ID 映射为连续的内部编号。 |
| [分窗倒排索引](#工作原理) | 按词项组织倒排表，按需读取并逐窗口计算内积。 |
| [剪枝](#词表与剪枝) | 支持文档剪枝、查询剪枝和倒排表剪枝。 |
| [倒排权重量化](#量化与重排) | 支持 FP32、FP16 和 SQ8。 |
| [候选重排](#量化与重排) | 支持 FP32、FP16 和 DMQ8 重排。 |
| [Top-k 与范围检索](#搜索参数) | 支持近邻检索、距离阈值和范围检索。 |
| [条件过滤](#范围检索与过滤c) | 支持 ID 过滤，KNN 还支持域名和发布时间过滤。 |
| [并行检索](#并行-knnc) | 支持只读内存索引的多窗口并行 KNN。 |
| [查询资源控制](#搜索参数) | 支持查询超时和过滤回调次数限制。 |
| [内存与磁盘混合存储](#内存与磁盘混合存储) | 支持内存倒排搭配磁盘重排，以及磁盘倒排搭配内存重排。 |
| [倒排表缓存](#存储与持久化) | 通过 LRU 缓存减少重复读取。 |
| [按 ID 查询](#索引维护与使用限制) | 支持向量读取、单条及批量距离计算。 |
| [索引持久化](#存储与持久化) | 支持普通序列化和流式序列化。 |
| [统计与诊断](#索引维护与使用限制) | 支持内存估算、检索统计、性能分析和召回归因。 |

## 快速上手

下面用词项 1 和 3 检索三篇文档，两个查询词的权重均为 1。前两名的 **`(文档 ID, 距离)` 为 `(101, -2)` 和 `(103, 0)`**。文档 101 的两个词项权重分别为 1 和 2，距离为 `1 - (1 × 1 + 2 × 1) = -2`。文档 102 的距离为 `0.5`，排在第三。

### Python（pyvsag）

使用压缩稀疏行（CSR）格式。第 `i` 行的词项 ID 和权重分别存放在 `indices` 和 `values` 中，两个数组共用切片 `[index_pointers[i]:index_pointers[i + 1]]`。

```python
import json
import numpy as np
import pyvsag

config = {
    "dtype": "sparse", "metric_type": "ip",
    "index_param": {"term_id_limit": 3, "term_io": {"type": "memory_io"}},
}
index = pyvsag.Index("sindi_v2", json.dumps(config))
failed = index.build(
    index_pointers=np.array([0, 2, 3, 4], dtype=np.uint32),
    indices=np.array([1, 3, 1, 3], dtype=np.uint32),
    values=np.array([1, 2, 0.5, 1], dtype=np.float32),
    ids=np.array([101, 102, 103], dtype=np.int64),
)
assert len(failed) == 0

ids, distances = index.knn_search(
    index_pointers=np.array([0, 2], dtype=np.uint32),
    indices=np.array([1, 3], dtype=np.uint32),
    values=np.array([1, 1], dtype=np.float32),
    k=2,
    parameters='{"sindi_v2": {}}',
)
print(ids[0], distances[0])
```

两个结果数组的形状都是 `(查询数, k)`。命中不足 `k` 条时，空位的 ID 为 `-1`，距离为 `+inf`。

### C++

每次传入一条非空查询。使用 `Owner(false)` 时，调用方需保证输入数组在调用结束前有效。通过 `GetDim()` 获取实际命中数。

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <iostream>
#include <string>

int main() {
    const std::string config = R"({
        "dtype": "sparse", "metric_type": "ip",
        "index_param": {"term_id_limit": 3, "term_io": {"type": "memory_io"}}
    })";
    auto index = vsag::Factory::CreateIndex("sindi_v2", config).value();

    int64_t ids[] = {101, 102, 103};
    uint32_t terms[] = {1, 3, 1, 3};
    float weights[] = {1.0F, 2.0F, 0.5F, 1.0F};
    vsag::SparseVector docs[] = {
        {2, terms, weights}, {1, terms + 2, weights + 2}, {1, terms + 3, weights + 3}
    };
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Ids(ids)->SparseVectors(docs)->Owner(false);
    auto built = index->Build(base);
    if (!built || !built.value().empty()) {
        return 1;
    }

    uint32_t q_terms[] = {1, 3};
    float q_weights[] = {1.0F, 1.0F};
    vsag::SparseVector q{2, q_terms, q_weights};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&q)->Owner(false);
    auto hits = index->KnnSearch(query, 2, R"({"sindi_v2": {}})").value();
    for (int64_t i = 0; i < hits->GetDim(); ++i) {
        std::cout << hits->GetIds()[i] << " " << hits->GetDistances()[i] << "\n";
    }
}
```

示例中最大的词项 ID 是 3。接入自己的数据时，请按实际词表设置 `term_id_limit`。每篇文档需要唯一的 ID。建议先合并向量内的重复词项，再按词项 ID 升序排列。检查 `Build` 和 `Add` 返回的失败 ID 列表，确认是否跳过了空向量或重复文档。批量查询与保存、加载示例见[稀疏向量检索](../scenarios/sparse_search.md)。

## 构建参数

下表参数放在 `index_param` 中。顶层 `dim` 可省略，默认值为 `4096`。词表上限由 `term_id_limit` 控制。如需为每条向量附加[定长二进制元数据](../advanced/extra_info.md)，请在顶层设置 `extra_info_size`，指定每条向量的元数据字节数。

### 词表与剪枝

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `term_id_limit` | uint32 | `1000000` | 允许的最大词项 ID，含上界，取值 `[1, 50000000]`。开启重映射后限制去重后的词项数。 |
| `remap_term_ids` | bool | `false` | 将跨度大的外部 uint32 词项 ID 映射为连续的内部编号。查询仍使用原始 ID。 |
| `window_size` | uint32 | `50000` | 每个窗口的文档数，取值 `[10000, 60000]`。 |
| `immutable` | bool | `false` | 构建紧凑的只读倒排表，禁止增量 `Add`。 |
| `avg_doc_term_length` | uint32 | `100` | 每篇文档平均词项数，须大于 0，仅用于 `EstimateMemory`。 |
| `doc_prune_ratio` | float | `0.0` | `Build` 和 `Add` 时按权重从高到低保留词项，直到累计权重达到文档总权重的 `1 - ratio`。取值 `[0, 1)`。 |
| `term_prune_ratio` | float | `0.0` | `Build` 时，在每个窗口内按比例删除各词项的低权重倒排项。取值 `[0, 1)`。 |
| `term_retain_threshold` | uint64 | `0` | `Build` 时每个词项的倒排项保留预算，均分给各窗口。设为 0 表示不限。 |

**构建时剪掉的倒排项无法通过查询参数恢复。** 后续 `Add` 只执行文档剪枝。重排向量保留全部词项，但重排只能调整已入选候选文档的顺序。

### 量化与重排

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `use_quantization` | bool 或 string | `false` | 倒排权重编码。填 `false` 使用 FP32，填 `"fp16"` 使用 FP16，填 `true` 使用 SQ8。 |
| `use_reorder` | bool | `false` | 额外保存每篇文档的向量，用完整查询对候选文档重新打分。 |
| `rerank_type` | string | `"fp32"` | 重排向量编码。选择 `"fp16"` 或 `"dmq8"` 时须开启 `use_reorder`。 |
| `rerank_layout` | uint32 | `0` | 取正值时须开启 `use_reorder`，构建时会对重排向量进行排序存储。选择 `"dmq8"` 时须设置 `use_reorder: true` 并保持 `rerank_layout: 0`。 |
| `dmq_shared_codebook_threshold` | uint32 | `1024` | DMQ8 重排中，低频词项共用码本的频次阈值。 |

如需 SQ8 倒排和 FP32 重排，在示例的 `index_param` 中加入 `"use_quantization": true, "use_reorder": true`。DMQ8 仅支持内存后端 `block_memory_io`，不支持增量追加文档。

### 存储与持久化

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `term_io` | object | `{"type":"reader_io"}` | `Deserialize` 加载倒排表时使用的后端。可选 `memory_io`、`reader_io`、`buffer_io`、`mmap_io`、`async_io`。 |
| `rerank_io` | object | `{"type":"block_memory_io"}` | 重排向量支持相同的文件和 Reader 后端。内存配置 `memory_io` 自动转为 `block_memory_io`。开启重排时，构建需使用可写后端。 |
| `posting_cache_capacity_bytes` | uint64 | `0` | 已解析倒排表的运行时 LRU 缓存预算，单位为字节。设为 0 关闭。内存和 mmap 后端不使用此缓存。 |

- **单文件保存和加载**可使用 `SerializeStreaming` 和 `Index::Load`，加载时会将倒排表恢复到内存。详见[持久化指南](../scenarios/persistence.md)。
- **按需读取倒排表**时，先用 `Build` 在内存中构建倒排表并调用 `Serialize`。再用相同的构建参数创建新索引，切换到目标 I/O 后端，调用 `Deserialize`。使用外部 Reader 时可搭配 `reader_io` 和 `ReaderSet`。
- **倒排文件和重排文件须使用不同路径。** `buffer_io`、`mmap_io` 和 `async_io` 使用 `file_path` 指定文件。提供了倒排文件路径时，文件型重排后端可省略路径，默认使用 `<term_io.file_path>.rerank`。
- **缓存**在重新加载或重新绑定 I/O 时清空。执行中的查询仍可持有已淘汰的缓存，进程实际内存可能超过缓存预算。

### 内存与磁盘混合存储

开启 `use_reorder: true` 后，可根据倒排表和重排向量的大小，选择常驻内存的数据。下表以 `buffer_io` 为例，磁盘后端还需指定 `file_path`。

| 使用场景 | 倒排表 `term_io.type` | 重排向量 `rerank_io.type` |
| --- | --- | --- |
| 在内存中扫描倒排表，仅从磁盘读取候选文档的重排向量 | `memory_io` | `buffer_io` |
| 从磁盘按需读取倒排表，在内存中完成重排 | `buffer_io` | `block_memory_io` |

重排向量放在磁盘时，选择 FP32 或 FP16 编码。完整配置见[稀疏向量检索](../scenarios/sparse_search.md)。

## 搜索参数

使用 `{"sindi_v2": {}}` 即可按默认参数检索。KNN 的距离上限 `threshold` 与 `sindi_v2` **放在同一层**，按最终距离过滤，开启重排时以重排后的距离为准。将快速示例的查询参数换成下面的配置，即使 `k = 2`，也只会返回文档 101。

```json
{"sindi_v2": {"n_candidate": 20}, "threshold": -1.0}
```

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `must_terms` | array | 省略 | Hard AND，每项为必选词或 OR 组。 |
| `rank` | object | 省略 | 与 `must_terms` 配合，仅给入围文档加分。 |
| `boolean_query` | object | 省略 | Hard AND 的展开写法，用于显式槽位重算主分。 |
| `andor_query` | object | 省略 | 融合向量初筛，正排多实体精排并惩罚缺槽。 |
| `n_candidate` | uint32 | `0` | 普通 KNN 候选数。设为 0 时取 `500 * k`，正值小于 `k` 时取 `k`，超过 `500 * k` 会报错。 |
| `query_prune_ratio` | float | `0.0` | 按词项个数跳过权重较低的查询词，有可用词项时至少保留一个。取值 `[0, 1)`。 |
| `term_prune_ratio` | float | `0.0` | 本次查询在每个窗口内跳过各词项低权重倒排项的比例。取值 `[0, 1)`。 |
| `term_retain_threshold` | uint64 | `0` | 本次查询每个词项的扫描预算，均分给各窗口。设为 0 表示不限。 |
| `filter_callback_limit` | uint64 | `0` | 每次检索调用 `Filter::CheckValid` 的次数上限。设为 0 表示不限。达到上限时可能只返回部分结果。 |
| `timeout_ms` | int64 | 不限 | 超时预算，单位为毫秒。串行扫描超时可能返回部分结果，分区并行 KNN 超时返回 `INTERNAL_ERROR`。 |
| `window_parallelism` | uint32 | `1` | KNN 请求的并行度，含调用线程，取值 `[1, 16]`。 |
| `parallel_n_candidate_ratio` | double | `2.0` | 各分区候选容量之和相对 KNN 候选数的倍数，须为不小于 1 的有限数。合并后仍受候选数限制。 |

**调参时先关闭剪枝，记录召回率和延迟，再逐项调整。** 查询词多时先试 `query_prune_ratio`，高频词的倒排表过长时先试 `term_retain_threshold`。重排耗时较高时，可逐步调低 `n_candidate` 并复测召回率。

构建和查询都支持按比例和按预算限制倒排项数量。两者同时开启时，每个窗口取较小值并向下取整，每条非空倒排表至少保留一项。例如，预算为 100、共有 4 个窗口时，每个词项在每个窗口最多扫描 25 项。查询时的设置不会修改索引。

### 范围检索与过滤（C++）

需要排名前 `k` 的结果时，调用 `KnnSearch`，要求 `k > 0`。需要距离不超过给定半径的结果时，调用 `RangeSearch(query, radius, parameters, limited_size)`，要求 `radius >= 0`，默认 `limited_size = -1` 表示不限制返回条数。两种接口均支持 [ID 过滤](../advanced/filtered_search.md)。

**只有 KNN 支持按域名和发布时间过滤。** 构建时为每篇文档提供对应字段，后续每次 `Add` 保持字段一致。两种持久化格式都会保存这些字段。在 C++ 示例调用 `Build` 前加入以下代码。

```cpp
std::string hosts[] = {"docs.example.com", "blog.example.com", ""};
int64_t times[] = {1777593600, 1777680000, 0};
base->StringMetadata("host", hosts)->Int64Metadata("publish_time_stamp", times);
```

再在 `KnnSearch` 前指定域名和日期，结果只包含文档 101。

```cpp
std::string host = "docs.example.com";
int64_t day = 1777593600;
query->StringMetadata("host", &host)->Int64Metadata("publish_time_stamp", &day);
```

- `host` 按字节精确匹配。省略时检索所有域名，空串只匹配缺少域名的文档。构建时提供了域名的索引遇到未知域名会返回空集。构建时未提供域名的索引会忽略该条件。
- 时间戳使用 Unix 秒，且 `时间戳 / 86400 <= INT32_MAX`。文档时间戳为 `0` 表示缺失，带时间条件的查询会排除这类文档。查询时间戳必须为正数，单个 `publish_time_stamp` 匹配所在的整个 UTC 自然日。
- 查询日期范围时，改用 `publish_time_stamp_begin` 和 `publish_time_stamp_end`，要求 `begin <= end`，包含首尾两天。时间过滤要求构建时提供时间戳，检索时会关闭命中窗口内的倒排项截断。

### 并行 KNN（C++）

构建时设置 `immutable: true` 和 `term_io.type: "memory_io"`。将快速示例中的工厂调用换成以下代码，并确保 `SearchResource` 的生命周期覆盖 `Engine` 的使用期。

```cpp
vsag::Resource common(vsag::Engine::CreateDefaultAllocator(), nullptr);
vsag::SearchResource resources(common);
vsag::Engine engine(&resources);
auto index = engine.CreateIndex("sindi_v2", config).value();
```

查询时传入 `{"sindi_v2":{"window_parallelism":4}}`，最多使用 4 个执行线程。实际并行度受窗口数量和可用资源限制。各分区独立筛选候选，排名靠近截断位置的结果可能与串行检索不同。

使用可变倒排表、磁盘倒排表或未配置搜索资源时，KNN 串行执行。范围检索和召回归因也串行执行。分区并行 KNN 的自定义过滤器须实现 `vsag::ConcurrentFilterProvider`。普通过滤器请使用 `window_parallelism: 1`。

### 选择检索路径

**普通检索**省略结构化参数，沿用原生稀疏内积和原有可选精排，不计算槽分，也不增加正排读取。

**Hard AND 与可选 RANK** 先对必选词的倒排求交，再按传入的查询向量内积选候选。对于 `A RANK B`，召回向量只包含 A。只命中 A 可以入围，只命中 B 无法入围。使用外部词项 ID，`[[1, 2], 3]` 表示 `(1 OR 2) AND 3`。

```json
{
  "sindi_v2": {
    "must_terms": [1, 3],
    "n_candidate": 200,
    "rank": {"entities": [[[6, 1]], [[7, 1]]], "weight": 2}
  }
}
```

省略 `rank` 时直接返回前 k 篇，无需正排。配置 `rank` 后，每个候选只读一次正排，在初筛分上加 `weight × 最大实体内积`。权重默认 1，未命中加 0 分。上例中，文档词项 6 和 7 的权重若分别为 2 和 3，则加 6 分。未进入 Top-N 的文档无法靠 RANK 入围。

同一条 Hard AND 路径还支持用 `boolean_query` 替代 `must_terms` 和顶层 `rank`，通过显式 `slots` 重算主分。至少一个槽需指定 `match_terms`，每个这样的槽都要命中组内至少一个词才能入围。正排精排时，对各槽取完整实体内积的最大值，跨槽求和，加一次带符号的 `aux` 内积和可选的内嵌 `rank` 加分。标记为 `soft` 的槽还使用下述对数调整，此写法默认 `mu=1`。完整请求见[酒店示例](https://github.com/antgroup/vsag/blob/main/examples/python/116_index_sindi_v2_boolean.py)。

**Soft AND、OR 与 NOT** 单独使用 `andor_query`。下例的融合向量为 `{1:1, 2:1, 3:1, 4:0.25, 5:-1}`。调用方对正向实体逐词取最大权重，再加一次带符号的 AUX。SHOULD 降权与 NOT 差分由上游完成。

```json
{
  "sindi_v2": {
    "andor_query": {
      "slots": [
        {"entities": [[[1, 1]], [[2, 1]]]},
        {"entities": [[[3, 1]]]}
      ],
      "aux": [[4, 0.25], [5, -1]]
    }
  }
}
```

1. 对过滤范围内的所有文档做一次原生带符号内积。缺槽文档仍可入围，未命中的零分排在负分之前。
2. 每篇候选读取一次正排。每槽取完整实体内积的最大值 `s`。各槽的 `s + mu * weight * ln(epsilon + clamp(s / c, 0, 1))` 求和后，加一次带符号的 AUX 内积。默认 `mu=15`、`epsilon=0.01`、`c=3`、每槽 `weight=1`。只有对数项使用截断。
3. 多分支时用 `branches` 数组替代顶层的 `slots` 和 `aux`。每个分支包含 `slots` 和可选的 `aux`。共享候选池，取各分支完整得分的最大值。

两条结构化路径都要求关闭建库和查询剪枝，使用串行 KNN，关闭推理、超时和回调次数限制。实体权重必须非负。文档产生的负槽分在线性项中保留符号，在对数项内按零计算。每个实体由不重复的 `[词项 ID, 权重]` 对组成。需要正排时，建库须设置 `use_reorder=true`。两阶段检索默认取 `max(k, 200)` 篇候选，软约束模式任一槽包含至少三个实体时改为 `max(k, 1000)`。默认候选数最多为 `500 * k`，可指定 `k <= n_candidate <= 500 * k` 覆盖。`complete` 表示距离计算计数是否完整。结构化打分未计入这些计数，即使扫描结束也可能返回 `false`。分数为 `1 - distance`。在 `andor_query` 或 `boolean_query` 内打开 `trace` 可查看统计项 `boolean_stage1`。

## 工作原理

![按词项和文档窗口组织的倒排表](../figures/indexes/sindi-overview.svg)

SINDI_V2 将文档划分为固定大小的窗口，把同一词项在各窗口中的非空倒排表连续存放。查询时只读取保留词项的倒排表，逐窗口累加内积。剪枝可以减少扫描量，也可能漏掉相关文档。开启重排后，索引会额外存储并读取候选文档的向量，重新计算距离。

## 索引维护与使用限制

| 任务 | C++ 接口与注意事项 |
| --- | --- |
| 写入和更新 | `Build` 只调用一次。增量 `Add` 要求可变的内存倒排表，重排仅支持可写的 FP32 或 FP16 存储。`UpdateId` 可修改文档 ID。不支持 `Remove` 和 `UpdateVector`，可用 ID 过滤屏蔽文档。 |
| 禁止写入 | `SetImmutable()` 禁止后续写入，保留原倒排表布局。需要并行 KNN 时，在构建阶段设置 `immutable: true`。 |
| 给指定文档打分 | `CalcDistanceById` 计算单个 ID 的距离，`CalcDistancesById` 为每条查询接收一行 ID。启用重排并指定 `calculate_precise_distance: true` 时使用重排向量。 |
| 按 ID 读取数据 | `GetRawVectorByIds` 优先读取重排向量，否则从倒排表重建。剪枝和量化可能影响返回值。 |
| 估算资源与排查问题 | `EstimateMemory` 估算内存，`GetMemoryUsageDetail` 和 `GetStats` 查看用量与统计。排查漏召回可用 `SearchWithRequest`，详见[检索诊断](../tuning/diagnostics.md)。 |

### 从 SINDI 迁移

- **使用原始向量重建索引。** [SINDI](sindi.md) 与 SINDI_V2 的快照格式不兼容。将工厂名称和搜索参数中的 `"sindi"` 改为 `"sindi_v2"`，移除旧版加载参数 `deserialize_without_footer` 和 `deserialize_without_buffer`。
- **显式设置 KNN 候选数。** 省略 `n_candidate` 或设为 0 时，SINDI 取 `k`，SINDI_V2 取 `500 * k`。例如，`k = 10` 时，如需沿用旧版默认候选数，请设置 `n_candidate: 10`。
- **检查删除和更新逻辑。** SINDI 支持通过 `MARK_REMOVE` 标记删除。SINDI_V2 不支持 `Remove`，可用 ID 过滤屏蔽文档或重建索引。旧版 `UpdateVector` 只检查向量包含关系，SINDI_V2 不支持该调用。

## 实验性与高阶参数（Tier 3）

以下可选搜索参数放在 `sindi_v2` 中。可通过结果的 `GetStatistics()` 或 Python 的 `knn_search_with_statistics` 查看统计信息。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `parallel_rerank_reads` | bool | `false` | [Experimental] 在分区并行 KNN 中，利用共享搜索资源并行读取多批 `async_io` 重排数据。 |
| `profile_search` | bool | `false` | [Experimental] 记录执行策略、串行回退原因、阶段耗时和重排读取指标。 |
| `diagnose_search` | bool | `false` | [Experimental] 计算候选集和结果集摘要，用于对比多次检索。 |
| `profile_cpu` | bool | `false` | [Experimental] 在系统支持时采集调用线程和工作线程的 CPU 时间。 |

`sindi_v2_rerank_read_us` 是重排读取实际经过的时间，`sindi_v2_rerank_read_sum_us` 是各读取任务耗时之和，并行任务的耗时可能重叠。用 `sindi_v2_execution_complete` 判断扫描是否完成，`complete` 表示距离计算计数是否完整。

可省略 `parallelism`、`factor`、`enable_reorder` 和旧版 [Legacy] 参数 `use_term_lists_heap_insert`，SINDI_V2 会忽略这些键。并行度由 `window_parallelism` 控制，重排由构建参数 `use_reorder` 控制。
