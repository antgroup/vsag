<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 稀疏向量检索

稀疏向量检索面向由词法 BM25 打分器或 SPLADE、BGE-M3 等稀疏编码模型生成的变长 `(term_id, weight)` 词项权重对。新建稀疏索引推荐统一使用 [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`）：它基于内积相似度（`distance = 1 - inner_product`）打分，采用按词项组织的倒排布局，同时支持纯内存与磁盘卸载部署。

| 速览项 | 说明 |
| --- | --- |
| 推荐默认索引 | [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`） |
| 旧版兼容索引 | [SINDI](../indexes/sindi.md)（`"sindi"`，`[Legacy]`） |
| 必填 `dtype` / `metric_type` | `"sparse"` / `"ip"` |
| 距离公式 | `1 - inner_product`（按距离升序返回；当 `inner_product > 1` 时距离为负数） |
| 语言支持 | C++17+（`vsag::SparseVector`）、Python 3.10+（`pyvsag` CSR 数组）与 [C API](../guide/c_api.md) |
| 相关文档 | [过滤与混合搜索](../advanced/filtered_search.md)、[查询模式](query_modes.md)、[Extra Info（附加信息）](../advanced/extra_info.md) |

## 选型建议：优先使用 SINDI_V2

`"sindi_v2"` 与 `"sindi"` 均将文档划分为固定大小的窗口（`window_size`）并在倒排链上累加内积，但两者的持久化倒排布局与存储能力存在本质差异：

| 对比维度 | [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`） | [SINDI](../indexes/sindi.md)（`"sindi"`，`[Legacy]`） |
| --- | --- | --- |
| 倒排组织方式 | 按词项（term-first）聚合非空窗口，查询只读取命中词项的倒排链。 | 按窗口（window-first）组织并序列化全部词项列表。 |
| 倒排 I/O（`term_io`） | 支持内存（`memory_io`）与磁盘读取（`buffer_io`、`mmap_io`、`async_io`、`reader_io`）。 | 仅支持常驻内存，不支持磁盘按词项按需读取。 |
| 重排 I/O（`rerank_io`） | 支持内存（`block_memory_io`）与磁盘后端（`buffer_io`、`mmap_io`、`async_io`、`reader_io`）。 | 正排重排表仅常驻内存。 |
| 内存与磁盘混合存储 | 支持[内存倒排与磁盘重排，或磁盘倒排与内存重排](../indexes/sindi_v2.md#内存与磁盘混合存储)。 | 倒排表和重排向量均常驻内存。 |
| 序列化接口 | 同时支持 `SerializeStreaming` / `Index::Load` 与 `Serialize` / `Deserialize`。 | 同时支持 `SerializeStreaming` / `Index::Load` 与 `Serialize` / `Deserialize`。 |
| Extra Info 负载 | 支持（`extra_info_size > 0`）。 | 不支持（设置 `extra_info_size > 0` 会返回 `INVALID_ARGUMENT`）。 |

新建索引推荐使用 `"sindi_v2"`。迁移已有的 `"sindi"` 快照需要用原始稀疏向量重建索引，详见[迁移说明](../indexes/sindi_v2.md#从-sindi-迁移)。

## 最小可运行示例

### Python（`pyvsag`）

`pyvsag` 采用压缩稀疏行（CSR）格式（`index_pointers`、`indices`、`values`）批量传入稀疏向量：

```python
import json
import numpy as np
import pyvsag

# 三条 CSR 格式稀疏文档：第 i 行对应 indices[ptrs[i] : ptrs[i + 1]]
index_pointers = np.array([0, 3, 7, 10], dtype=np.uint32)
indices = np.array([0, 3, 12, 1, 2, 12, 25, 0, 1, 2], dtype=np.uint32)
values = np.array(
    [1.0, 2.0, 0.4, 1.5, 1.0, 0.8, 3.0, 0.8, 0.9, 1.1], dtype=np.float32
)
ids = np.array([1001, 1002, 1003], dtype=np.int64)

build_params = json.dumps({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 128,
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
failed_ids = index.build(
    index_pointers=index_pointers, indices=indices, values=values, ids=ids
)
assert failed_ids == []

# 稀疏 knn_search 支持单条或多条 CSR 查询，返回形状为 (num_queries, k) 的二维数组
q_ptrs = np.array([0, 2, 4], dtype=np.uint32)
q_indices = np.array([0, 3, 1, 25], dtype=np.uint32)
q_values = np.array([1.0, 1.5, 1.0, 2.0], dtype=np.float32)
search_params = '{"sindi_v2": {"n_candidate": 50, "query_prune_ratio": 0.0}}'

res_ids, res_dists = index.knn_search(
    index_pointers=q_ptrs,
    indices=q_indices,
    values=q_values,
    k=2,
    parameters=search_params,
)
for q_idx in range(res_ids.shape[0]):
    print(f"query {q_idx}: ids={res_ids[q_idx].tolist()} dists={res_dists[q_idx].tolist()}")

index.save("sindi_v2.index")
reloaded = pyvsag.Index("sindi_v2", build_params)
reloaded.load("sindi_v2.index")
```

读取稀疏评测 HDF5 数据集可使用 `python/pyvsag/sparse.py` 中的 `load_sparse_hdf5` 与 `decode_sparse_bytes`；字典转 CSR 数组的辅助写法参见 `examples/python/109_index_sindi.py` 与 `examples/python/110_index_sindi_sq8_dmq_reorder.py`。

### C++

在 C++ 中，每条稀疏向量由 `vsag::SparseVector`（见 `include/vsag/dataset.h` 中的 `len_`、`ids_`、`vals_`）表示，并通过 `Dataset::SparseVectors(...)` 挂载到数据集：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int
main() {
    vsag::init();

    // 三条稀疏文档：每篇文档内部的 uint32_t 词项 ID 互不重复且按升序排列
    std::vector<int64_t> ids = {1001, 1002, 1003};
    std::vector<uint32_t> doc0_ids = {0, 3, 12};
    std::vector<float> doc0_vals = {1.0F, 2.0F, 0.4F};
    std::vector<uint32_t> doc1_ids = {1, 2, 12, 25};
    std::vector<float> doc1_vals = {1.5F, 1.0F, 0.8F, 3.0F};
    std::vector<uint32_t> doc2_ids = {0, 1, 2};
    std::vector<float> doc2_vals = {0.8F, 0.9F, 1.1F};

    std::vector<vsag::SparseVector> base_vecs = {
        {static_cast<uint32_t>(doc0_ids.size()), doc0_ids.data(), doc0_vals.data()},
        {static_cast<uint32_t>(doc1_ids.size()), doc1_ids.data(), doc1_vals.data()},
        {static_cast<uint32_t>(doc2_ids.size()), doc2_ids.data(), doc2_vals.data()},
    };

    const std::string build_params = R"({
        "dtype": "sparse",
        "metric_type": "ip",
        "dim": 128,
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
    auto index = vsag::Factory::CreateIndex("sindi_v2", build_params).value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(static_cast<int64_t>(base_vecs.size()))
                    ->Ids(ids.data())
                    ->SparseVectors(base_vecs.data())
                    ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << "Build failed: " << built.error().message << "\n";
        return 1;
    }

    std::vector<uint32_t> q_ids = {0, 3};
    std::vector<float> q_vals = {1.0F, 1.5F};
    vsag::SparseVector query_vec{static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals.data()};

    auto query = vsag::Dataset::Make()->NumElements(1)->SparseVectors(&query_vec)->Owner(false);
    const std::string search_params =
        R"({"sindi_v2": {"n_candidate": 50, "query_prune_ratio": 0.0, "term_prune_ratio": 0.0}})";
    auto res = index->KnnSearch(query, /*k=*/2, search_params).value();
    for (int64_t i = 0; i < res->GetDim(); ++i) {
        std::cout << "id=" << res->GetIds()[i]
                  << " distance=" << res->GetDistances()[i] << "\n";
    }

    {
        std::ofstream out("sindi_v2.streaming", std::ios::binary);
        if (auto saved = index->SerializeStreaming(out); !saved.has_value()) {
            std::cerr << "SerializeStreaming failed: " << saved.error().message << "\n";
            return 1;
        }
    }
    std::ifstream in("sindi_v2.streaming", std::ios::binary);
    auto reloaded = vsag::Index::Load(in).value();
    auto res2 = reloaded->KnnSearch(query, /*k=*/2, search_params).value();
    std::cout << "reloaded hits=" << res2->GetDim() << "\n";
    return 0;
}
```

更多 C++ 稀疏数据构造方式可参考 `examples/cpp/109_index_sindi.cpp`。

### 磁盘倒排链搭配内存重排配置

当倒排索引体积超出可用内存时，可将加载后的 `term_io` 设为文件后端（`"buffer_io"`、`"mmap_io"` 或 `"async_io"`），同时将 `rerank_io` 保留在内存中（`"block_memory_io"`）：

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 250000,
        "window_size": 50000,
        "use_quantization": true,
        "use_reorder": true,
        "rerank_type": "fp16",
        "posting_cache_capacity_bytes": 268435456,
        "term_io": {
            "type": "async_io",
            "file_path": "/var/lib/vsag/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
}
```

若同时将 `rerank_io` 设为文件型后端且省略其 `file_path`，VSAG 会自动派生路径 `<term_io.file_path>.rerank`。

## 精度、内存与延迟调优

### 构建参数（`index_param`）

| 参数 | 类型 | 默认值 | 作用与调优建议 |
| --- | --- | --- | --- |
| `term_id_limit` | int | `1000000` | 词表 ID 上界，范围 `(0, 50000000]`；应不小于最大词项 ID（`>= max_term_id`）。 |
| `remap_term_ids` | bool | `false` | 将分布稀疏或哈希生成的 32 位外部词项 ID 紧凑重映射至 `term_id_limit` 以内。 |
| `window_size` | int | `50000` | 单窗口文档数（`[10000, 60000]`），使窗口距离累加数组尽量驻留于 CPU 缓存。 |
| `doc_prune_ratio` | float | `0.0` | 构建时按文档总权重裁掉尾部低权词项的比例（`[0.0, 1.0)`）。 |
| `term_prune_ratio` | float | `0.0` | `Build` 时在各窗口内按词项永久裁掉最低权重倒排项的比例（`[0.0, 1.0)`）。 |
| `term_retain_threshold` | uint64 | `0` | 构建期单词项跨窗口保留倒排上限（`0` 关闭）；开启剪枝时建议配合 `use_reorder: true`。 |
| `use_quantization` | bool 或 string | `false` | 倒排权重精度：`false` 存 FP32，`"fp16"` 存半精度（免校准省一半字节），`true` 存 SQ8。 |
| `use_reorder` | bool | `false` | 维护未剪枝的正排存储，对粗排候选做高精度重排以弥补剪枝与量化损失。 |
| `rerank_type` | string | `"fp32"` | `use_reorder: true` 时的正排格式：`"fp32"`、`"fp16"` 或 `"dmq8"`（8 位码本压缩，开启后不支持增量 `Add`）。 |
| `immutable` | bool | `false` | 构建期间逐窗口紧凑化以显著降低峰值构建内存，构建后拒绝增量 `Add`。 |

### 搜索参数（`{"sindi_v2": {...}}`）

| 参数 | 类型 | 默认值 | 作用与调优建议 |
| --- | --- | --- | --- |
| `n_candidate` | int | `0` | 粗排候选池容量；`0` 默认取 `500 * k`。开启重排时建议显式设为 `[k, 500 * k]` 内的值（如 `100`–`500`）。 |
| `query_prune_ratio` | float | `0.0` | 跳过查询向量中最低权重词项的比例（`[0.0, 1.0)`）；长查询设为 `0.05`–`0.2` 可明显降延迟。 |
| `term_prune_ratio` | float | `0.0` | 查询时跳过每条倒排链尾部低权重项的比例（`[0.0, 1.0)`）。 |
| `term_retain_threshold` | uint64 | `0` | 查询期单词项跨窗口扫描上限，单窗口最多扫 `max(1, floor(threshold / window_count))` 条（`0` 关闭）。 |
| `filter_callback_limit` | uint64 | `0` | 单次过滤检索允许调用 `Filter::CheckValid` 的最大次数（`0` 不限）；触顶后提前返回已命中候选。 |
| `timeout_ms` | int | 未设置 | 窗口扫描的软超时毫秒预算；JSON 顶层还可并列设置 `"threshold"` 过滤 KNN 返回距离。 |

## 常见约束

- **严格要求 `"dtype": "sparse"` 与 `"metric_type": "ip"`**：`sindi_v2` 与 `sindi` 均拒绝 `l2`、`cosine` 以及稠密向量输入。用于 BM25 检索时，将文档侧 TF 权重写入底库向量、查询侧 IDF 权重写入查询向量即可。
- **`dim` 不代表词表大小**：顶层 `dim` 在稀疏索引中可省略（默认 `4096`），不会限制词项 ID 上界。必须按实际词表设置 `term_id_limit >= max_term_id`；若外部词项 ID 跨度大或来自哈希分词，请开启 `"remap_term_ids": true` 并确保去重后总词数不超过 `term_id_limit`。
- **词项 ID 必须非空、无重复且建议升序**：每条 `SparseVector`（或 CSR 行）需满足 `len_ >= 1` 且词项 ID 互不重复。空向量在 `Build`/`Add` 时会被记入 `failed_ids`，在查询时会直接报错；同一向量内的重复词项 ID 会破坏归并重排打分。写入前按 `ids_` 升序排列可省去编码阶段的逐向量排序开销。
- **`term_io` 后端类型与快照隔离**：`term_io` 仅接受 `"memory_io"`、`"reader_io"`（默认）、`"buffer_io"`、`"mmap_io"` 或 `"async_io"`，传入 `"block_memory_io"` 会校验失败（`"block_memory_io"` 仅用于 `rerank_io`）。`"sindi"` 与 `"sindi_v2"` 的持久化文件格式互不通用。
- **负距离与单查询契约**：由于返回距离为 `1 - inner_product`，未归一化权重在 `inner_product > 1` 时会产生负距离（越负越相似），但 `RangeSearch` 仍要求 `radius >= 0.0`。C++ `KnnSearch` 与 `RangeSearch` 要求单次传入单条查询（`query->NumElements(1)`）；`pyvsag` 的 `knn_search` 内部逐行执行批量 CSR 查询，并用 `id = -1` 与 `+inf` 补齐不足 `k` 的槽位（详见[查询模式](query_modes.md)）。
