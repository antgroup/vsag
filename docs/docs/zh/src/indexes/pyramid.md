<!-- vsag-doc
tier: 2
category: index
status: specialized
languages: cpp
-->

# Pyramid

Pyramid 是 VSAG 面向多租户与目录层级检索的路径分区近邻图索引。每条向量可绑定一条或多条以 `/` 分隔的路径字符串（例如 `"tenant_a/region_us/docs"`），Pyramid 沿路径树按前缀节点维护独立子图，而底层编码向量与外部 ID 仅存储一份。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"pyramid"` |
| 层级 / 状态 | Tier 2 — 专用索引（C++17+，通过 `Dataset::Paths` 传路径） |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16` |
| 支持的 `metric_type` | `l2`、`ip`、`cosine` |
| 基础量化器 | `fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`sq8_local`、`sq4_local`、`pq`、`pqfs`、`rabitq`、`saq`、`tq` |
| 支持的操作 | `Build`、`Train`、`Add`、`Remove`（仅 `MARK_REMOVE`）、`UpdateExtraInfo`、`KnnSearch`、`RangeSearch`、`CalcDistanceById`、`Clone`、`ExportModel`、`SetImmutable` |
| 持久化接口 | `SerializeStreaming` / `Index::Load`（开启 `pipnn_incremental_add: true` 时除外）与 `Serialize` / `Deserialize` |

## 适用场景与选型边界

- **优先选择 Pyramid**：多租户服务或层级标签物料库，查询始终严格限定在已知的 `/` 路径前缀（或多条前缀的并集）内，需要消除跨租户无效图跳转；详见[多租户与分区检索](../scenarios/multi_tenant_search.md)。
- **改选 [HGraph](hgraph.md)**：查询面向全库、使用多字段自由组合的布尔/数值[属性过滤](../advanced/filtered_search.md)、需要 `dtype: "int8"`，或通过 Python（`pyvsag`）调用。
- **改选每租户独立 HGraph 实例**：仅有少量大规模租户，且各租户需要独立加载、快照与生命周期隔离。

## 快速示例

C++ 通过 `Dataset::Paths`（`include/vsag/dataset.h`）为底库和查询数据集绑定 `/` 分隔路径。当所有查询都携带租户前缀时，设置 `"no_build_levels": [0]` 可跳过全局跨租户根图构建，节省构图耗时与图内存。

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 400;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.1F);
    std::vector<std::string> paths(num_vectors);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        paths[i] = (i % 2 == 0) ? "tenant_a/docs" : "tenant_b/tickets";
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 200,
            "no_build_levels": [0],
            "index_min_size": 32,
            "build_thread_count": 4
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("pyramid", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Paths(paths.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    if (auto res = index->Build(base); !res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }

    std::string query_path = "tenant_a";
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(vectors.data())
        ->Paths(&query_path)
        ->Owner(false);
    auto result = index->KnnSearch(
        query, /*topk=*/5, R"({"pyramid": {"ef_search": 100, "subindex_ef_search": 50}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### 可运行示例

- 单层级与多命名层级路径检索：`examples/cpp/107_index_pyramid.cpp` 与 `examples/cpp/112_index_pyramid_multi_hierarchy.cpp`。
- 单文件流式持久化（`SerializeStreaming` / `Index::Load`）与检索调优：`examples/cpp/403_persistent_streaming_load.cpp` 与 `examples/cpp/328_feature_autotune_existing_pyramid.cpp`。
- 实验性 3+5 融合 RaBitQ 拆分与内存/磁盘补码加载：`examples/cpp/115_index_pyramid_fused_split.cpp`。

## 构建参数

Pyramid 的所有构建参数均位于必填的 `index_param` 对象内（缺少 `index_param` 时 `CreateIndex("pyramid", ...)` 会直接报错）；顶层放置公共字段（`dtype`、`metric_type`、`dim` 及可选的 `extra_info_size`）。实验性 Tier 3 构建参数（`pipnn_*`、`adaptive_pruning*`、`rabitq_fused_*`、`fast_encode_rabitq*` 及 MRLE 拆分）见下文 [实验性与高阶参数（Tier 3）](#实验性与高阶参数tier-3)。

### 层级树与图拓扑参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `hierarchies` | array | `[]` | 命名层级列表（字符串 `"site"` 或对象 `{"name": "category", ...}`，可覆盖 `max_degree`、`ef_construction`、`alpha`、`no_build_levels`、`index_min_size`、`root_graph_type`）。 |
| `no_build_levels` | int[] | `[]` | 跳过构图的 0-based 层级下标（`0` 为根节点）；命中跳过中间层的查询会自动扇出至已构图的后代节点。 |
| `index_min_size` | int | `0` | 触发构建子图的最小分区向量数；不足该规模的节点保持扁平扫描，`Add` 增长达标后自动晋升构图。 |
| `root_graph_type` | string | `"single_layer"` | 根图布局：`"single_layer"`（稀疏底图）或 `"multi_layer"`（平坦/压缩底图加路由层，仅限 `nsw`/`pipnn`；`no_build_levels` 含 `0` 时勿显式指定）。 |
| `graph_type` | string | `"nsw"` | 子图构建算法：`"nsw"`（逐点插入）、`"odescent"`（批量细化）或实验性 `"pipnn"`。 |
| `graph_storage_type` | string | `"flat"` | `"multi_layer"` 根节点的底图布局：`"flat"` 或 `"compressed"`（要求 `max_degree <= 255`）；单层根图与子图固定为稀疏图。 |
| `max_degree` | int | `64` | 各子图节点最大出度（`> 0`，`"multi_layer"` 要求 `> 1`）。 |
| `ef_construction` | int | `400` | `"nsw"` 构图时的候选搜索队列宽度（`> 0`）。 |
| `alpha` | float | `1.2` | 相对近邻剪枝系数（`> 0`；PiPNN 要求 `>= 1.0`）。 |
| `build_thread_count` | int | `1` | 并行构建线程数（`> 1` 时还会挂载内部线程池，使检索侧 `parallelism` 生效）。 |
| `graph_iter_turn` | int | `30` | 仅 `odescent`：图邻接迭代细化轮数。 |
| `neighbor_sample_rate` | float | `0.2` | 仅 `odescent`：每轮细化的邻居采样比例。 |
| `min_in_degree` | int | `1` | 仅 `odescent`：构图细化保障的最小入度。 |
| `build_block_size` | int | `10000` | `odescent` 单个构建分块处理的点数（也用于 `pipnn` 多层根路由图分块）。 |

### 存储、量化与生命周期参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | 遍历基础量化器（`fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`sq8_local`、`sq4_local`、`pq`、`pqfs`、`rabitq`、`saq`、`tq`）；详见[量化章节](../quantization/)。 |
| `use_reorder` | bool | `false` | 保留高精度编码副本，在返回最终 top-`k` 前对粗排候选集重新打分。 |
| `precise_quantization_type` | string | `"fp32"` | `use_reorder: true` 时的精排量化器（配合 `rabitq_bits_per_dim_precise` 设为 `"rabitq"` 可启用 [RaBitQ x+y 拆分](../quantization/rabitq_split.md)）。 |
| `base_io_type`, `precise_io_type` | string | `"block_memory_io"` | 基础码与精排码 IO 后端：`block_memory_io`、`memory_io`、`buffer_io`、`async_io`、`uring_io` 或 `mmap_io`。 |
| `base_file_path`, `precise_file_path` | string | `"./default_file_path"` | 对应 `*_io_type` 使用磁盘后端时的文件路径。 |
| `base_supplement_io_type` | string | 未设置 | RaBitQ `x+y` 拆分补充码 IO 后端（`block_memory_io`、`async_io` 或 `buffer_io`；默认同 `base_io_type`，不支持 `uring_io`）。 |
| `base_supplement_file_path` | string | 自动派生 | `base_supplement_io_type` 为磁盘后端时的补充码文件路径。 |
| `base_pq_dim` | int | `1` | `pq` 或 `pqfs` 的子空间数量；必须整除 `dim`。 |
| `rabitq_bits_per_dim_base` | int | `1` | RaBitQ 每维基础位宽（`[1, 8]`），或 RaBitQ `x+y` 拆分中的过滤位宽 `x`。 |
| `rabitq_bits_per_dim_precise` | int | 未设置 | RaBitQ `x+y` 拆分的补充位宽 `y`（要求 `x + y <= 8`、`use_reorder: true` 且精排为 `"rabitq"`）。 |
| `rabitq_bits_per_dim_query` | uint32 | `32` | RaBitQ 查询侧每维量化位宽（`4` 或 `32`；拆分存储要求 `32`）。 |
| `rabitq_pca_dim` | uint32 | `0` | RaBitQ 编码前的可选 PCA 降维维度（`0` 关闭 PCA；fused 拆分不支持）。 |
| `rabitq_use_fht` | bool | `false` | 在 RaBitQ 编码中使用快速 Hadamard 变换（FHT）替代随机正交旋转。 |
| `rabitq_error_rate` | float | `1.9` | RaBitQ 基础码与精排码编码写入的正数距离下界误差倍率。 |
| `saq_avg_bits` | float | `4.0` | `saq` 每维平均位预算，范围 `[1.0, 8.0]`。 |
| `saq_segment_count` | int | `0` | `saq` 分段数（`0` 表示动态划分分段边界）。 |
| `saq_random_rotation` | bool | `true` | 在每个 `saq` 分段内应用独立正交随机旋转。 |
| `tq_chain` | string | 未设置 | 变换量化链（例如 `"mrle, rabitq"`）；仅当 `base_quantization_type: "tq"` 时有效。 |
| `mrle_dim` | int | `0` | `tq_chain` 中 MRLE 保留的前缀维度（范围 `[0, dim]`；`0` 表示保持 `dim`）。 |
| `store_raw_vector` | bool | `false` | 保留 `fp32` 原始向量副本，供 `GetRawVectorByIds` 与精确按 ID 距离计算使用。 |
| `store_paths` | bool | `false` | 全局开关：持久化所有层级的原始输入路径，供 `GetDataByIdsWithFlag(..., DATA_FLAG_PATH)` 按 ID 取回。 |
| `support_duplicate` | bool | `false` | 将编码等价的重复向量合并至同一子图代表节点并保留各自独立的外部 ID（与 [HGraph](hgraph.md) 语义一致）。 |
| `persist_source_id` | bool | `false` | 在 `Serialize` 快照中持久化 `Dataset::SourceID` 映射表，供[构建缓存](../scenarios/index_lifecycle.md#构建缓存)跨构建预热复用。 |
| `extra_info` | object | `block_memory_io` | 顶层设置 `extra_info_size > 0` 时附加字节块的 IO 配置（`{"io_params": {"type": "..."}}`）。 |

### 输入类型、多路径归属与重复向量分组

- **半精度输入（`dtype: "float16"` / `"bfloat16"`）**：在 `Build`、`Add`、检索与 `CalcDistanceById(DatasetPtr, ...)` 中统一通过 `Dataset::Float16Vectors` 传入已编码的 16 位 `uint16_t` 位模式缓冲区（`const float*` 距离重载仅接受 `float32` 索引）。输入 `dtype` 与内部量化存储类型（`"fp16"` / `"bf16"`）相互独立。
- **多命名层级与单向量多路径**：通过 `Dataset::Paths(name, const std::string*)` 绑定命名层级单路径，或通过 `Dataset::Paths(name, std::vector<std::vector<std::string>>)` 为同一条向量分配多条路径（默认匿名层级传 `""`；内层 `{""}` 挂到根节点，空内层 `{}` 非法）。开启 `store_paths: true` 后，对 `GetDataByIdsWithFlag(..., DATA_FLAG_ID | DATA_FLAG_PATH)` 返回的 `Dataset` 调用结构化 `data->GetPaths(name, out_nested_vec)` 可完整取回任意单/多路径（若任一请求 ID 无路径或含多条路径，旧指针重载 `GetPaths(name)` 会返回 `nullptr`）。
- **重复向量分组（`support_duplicate: true`）**：与 [HGraph](hgraph.md) 的重复向量设计一致，开启后各子图会将构建编码等价的向量归并到同一个代表图节点下，避免零距离重复点占满邻居表，并在检索时自动展开组内全部成员 ID。注意外部 ID 在整个索引内仍须全局唯一；Pyramid 不提供 HGraph 专属的 `deduplicate_storage` 与 `duplicate_distance_threshold` 参数，且 `support_duplicate` 不能与 `pipnn_incremental_add: true` 同开。
- **NSW 构建缓存（`ExportCache` / `ImportCache`）**：在 `graph_type: "nsw"`、`persist_source_id: true`、每次构建均提供唯一 `Dataset::SourceID` 与标签且重合率 `>= 80%`（开启 `support_duplicate` 时还要求每图成员重合率 `>= 80%`）的前提下，`ImportCache` 可加速预热建图；不满足条件时自动安全回退至冷构建。

## 搜索参数

检索参数放入 `"pyramid"` 子对象。`KnnSearch` 还支持与 `"pyramid"` 平级的根层浮点键 `"threshold"` 剔除超界结果（检索 JSON 中的 `enable_reorder` 会被忽略，是否精排完全由构建期 `use_reorder` 决定）。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `ef_search` | int | 必填 | 候选队列总上限（`KnnSearch` 要求位于 `[1, max(100 * topk, 1000)]`）及第 `0` 层根图搜索宽度。 |
| `subindex_ef_search` | int | `50` | 非根子图（`level >= 1`）的基础队列宽度，按子图规模动态放大 `1x`–`8x` 并受 `max(ef_search, topk)` 封顶。 |
| `hops_limit` | uint32 | 不限 | 逐图 KNN 扩展跳数上限（`[0, 2^32 - 1]`）；不大于 `ef_search` 时忽略（不限制根稀疏路由层与扁平扫描）。 |
| `factor` | float | 未设置 | 正数 KNN 精排倍率上限；`> 1.0` 时至多将 `min(max(ef_search, topk), floor(topk * factor))` 个主图归并候选送入精排。 |
| `parallelism` | int | `1` | 单次请求并发检索的路由子图数上限（`<= 0` 钳制为 `1`；需挂载 `Engine` 线程池或设置 `build_thread_count > 1`）。 |
| `timeout_ms` | int | 不限 | 毫秒级软超时，在粗排遍历与精排批次间检查（不传表示不限时；设为 `0` 会立即超时）。 |
| `hierarchies` | string[] | `[]` | 指定要检索的命名层级（如 `["site"]`）；单匿名层级时省略即可。 |
| `hierarchy_op` | string | 单层级 | 跨层级合并算子（传入 2 个以上 `hierarchies` 时可选 `"union"` 或 `"intersection"`）；仅完成参数解析，执行期尚未实现并会报错。 |
| `rabitq_one_bit_search` | bool | 自动 | 启用 RaBitQ 下界安全候选收集（`use_reorder: true` 且采用 RaBitQ 拆分存储时默认 `true`，其余默认 `false`）。 |
| `rabitq_error_rate` | float | `1.9` | 按查询覆盖 RaBitQ 距离下界的正数误差倍率。 |

- **单层级多路径并集查询**：在同一层级内检索多条路径前缀的并集时，推荐在查询 `Dataset` 上调用结构化 `Paths(name, std::vector<std::vector<std::string>>{{"path_a", "path_b"}})`（允许路径段包含字面量 `|`）；旧字符串指针重载则使用保留分隔符 `|`（如 `"path_a|path_b"`）。跨子图命中的同一向量会自动去重并保留最小距离。

## 工作原理

![Pyramid overview](../figures/indexes/pyramid-overview.svg)

Pyramid 将向量按 `/` 分隔的前缀组织为一棵或多棵路径树，同时在共享扁平存储中仅保存一份编码向量与外部 ID。凡未被 `no_build_levels` 排除且规模达到 `index_min_size` 的树节点都会通过 `nsw`、`odescent` 或 `pipnn` 维护专属近邻子图（小节点保持扁平存储，随 `Add` 增长达标后自动原地晋升构图）。查询时，Pyramid 顺路径树定位匹配的子图（命中跳过构图的中间层时自动展开到已构图的后代子图），在至多 `parallelism` 个子图上并发执行受 `ef_search` / `subindex_ef_search` 约束的图遍历，按内部 ID 去重归并候选集，并在开启 `use_reorder: true` 时用精排编码重打分输出最终结果。

## 约束与常见问题

- **`ef_search` 必填且有上界校验**：省略 `ef_search` 会解析失败，且 `KnnSearch` 强制要求 `1 <= ef_search <= max(100 * topk, 1000)`（例如 `topk = 10` 时传 `> 1000` 会直接报错）。调高租户子图召回率时需同时增大 `ef_search` 与 `subindex_ef_search`。
- **跳过第 `0` 层时查询必须传路径**：当 `no_build_levels` 包含 `0` 时，查询未绑定 `Dataset::Paths` 会报参数错误，且构建参数中不得显式设置 `root_graph_type`。此外 `"multi_layer"` 根图不支持搭配 `graph_type: "odescent"`。
- **只读服务建议调用 `SetImmutable()`**：在反序列化前或后调用 `SetImmutable()`（序列化格式不变）会永久拒绝后续写入并将逐向量互斥锁替换为空锁，同时保留反向 ID 映射表以支撑高效的 `CalcDistanceById` 与 `GetDataByIds` 查询。
- **仅支持标记删除与标签 `0` 语义**：`Remove` 仅支持 `RemoveMode::MARK_REMOVE`（打墓碑标记，重建前不物理回收空间），调用 `FORCE_REMOVE` 会报错。标签 `0` 是合法外部 ID（未插入时 `CheckIdExist(0)` 为 `false`，对缺失或已删 ID 调用单条 `CalcDistanceById` 会报错）。
- **过滤与诊断方式**：Pyramid 支持基于 ID 的过滤器（`Bitset`、回调、`vsag::Filter`），不支持 `use_attribute_filter` 或 `use_extra_info_filter`。检查树结构与路径召回请使用 C++ `GetStats()` 与携带路径的 `AnalyzeIndexBySearch`（`pyvsag-analyze-index` 仅支持 HGraph）；详见[索引诊断](../tuning/diagnostics.md#索引诊断)与[图索引增强](enhance_graph.md)。

## 实验性与高阶参数（Tier 3）

> [!NOTE]
> 本节所有能力均带有 **`[Experimental]`（实验性，Tier 3）** 标记。在生产工作负载启用前，请务必针对目标数据集独立验证召回率、构建开销与快照兼容性。

### PiPNN 批量与增量构图

**[Experimental]** 设置 `graph_type: "pipnn"` 可对稠密 `float32`、`float16` 或 `bfloat16` 输入批量构建所有路径子图及 `"multi_layer"` 根路由层（`ef_construction` 不生效，由 `alpha >= 1.0` 控制剪枝，各命名层级仍可单独覆盖 `max_degree` 与 `alpha`）。非重复组图还支持通过 `ExportCache` / `ImportCache` 复用版本化候选池；详见 [PiPNN reservoir 缓存](../scenarios/index_lifecycle.md#pipnn-reservoir-缓存)。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `pipnn_leaf_neighbor_count` | int | `5` | 核心构图质量旋钮：每个点在单个分区叶内贡献的最近候选数（过小叶子至少取 `4`）。 |
| `pipnn_fanout` | int[] | `[10, 2]` | 连续分区树层级加入的最近 leader 分区数。 |
| `pipnn_max_leaf_size` | int | `1024` | 触发继续拆分的分区叶子最大点数。 |
| `pipnn_min_leaf_size` | int | `64` | 合并过小分区叶子时的目标规模下限。 |
| `pipnn_leader_sample_rate` | float | `0.005` | 分区 leader 采样比例（单分区限制在 `[2, 1000]` 且不超过分区点数）。 |
| `pipnn_hash_plane_count` | int | `12` | 方向哈希位数（范围 `[1, 15]`，要求 `max_degree <= 2^pipnn_hash_plane_count`）。 |
| `pipnn_reservoir_size` | int | `64` | 最终剪枝前每点保留的候选槽数（实际下限不低于 `max_degree`）。 |
| `pipnn_build_quantization_type` | string | `"fp32"` | 首次构建精度：`"fp32"`、`"sq8_local"` 或 `"rabitq"`（量化模式要求 `dim <= 65535` 且关闭 `pipnn_incremental_add`）。 |
| `pipnn_incremental_add` | bool | `false` | 保存 PiPNN 分区状态以支持 `float32` 增量 `Add`（不支持 `SerializeStreaming` 与 `support_duplicate`）。 |
| `pipnn_add_use_codes` | bool | `false` | 增量 PiPNN `Add` 改用已存储的对称量化码（无精排普通 RaBitQ 需开启 `store_raw_vector: true`）估距，释放历史 FP32 行。 |
| `pipnn_adaptive_pruning` | bool | `false` | 为批量构建的 PiPNN 路径图与根路由图启用仅限 L2 的动态 `alpha` 剪枝（`adaptive_pruning` 须保持 `false`）。 |
| `pipnn_adaptive_pruning_adjust_step` | float | `0.06` | `pipnn_adaptive_pruning` 的非负步长（要求 `alpha >= 1.0` 且 `alpha - 2 * step > 0`）。 |

在 `"multi_layer"` PiPNN 根图上，若无过滤 `KnnSearch` 从首个底图入口收集到的候选少于 `k` 条，常规图搜索会在精排前尝试该入口在最低路由层中未访问的邻居（设置距离 `threshold`、`timeout_ms`、有效 `hops_limit` 或开启重复向量展开时跳过此重试）。

### 实验性 NSW 自适应剪枝

**[Experimental]** 在所有 NSW 底层子图（含 `"single_layer"` 根图、`"multi_layer"` 根底图以及后续晋升为 NSW 图的扁平节点）上复用[自适应剪枝算法文档](adaptive_pruning.md)中的多轮 L2 选边器。要求 `graph_type: "nsw"`、`metric_type: "l2"` 且未导入非空构建缓存；上层路由图仍保持固定 `alpha`，重新加载快照时必须保持一致的 `adaptive_pruning*` 与 `alpha` 配置。

```json
{
    "graph_type": "nsw",
    "alpha": 1.06,
    "adaptive_pruning": true,
    "adaptive_pruning_adjust_step": 0.06,
    "adaptive_pruning_apply_to_reverse": true,
    "adaptive_pruning_apply_to_upper": false
}
```

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `adaptive_pruning` | bool | `false` | 在 NSW 底层子图插入时启用多轮 L2 自适应选边策略。 |
| `adaptive_pruning_adjust_step` | float | `0.06` | 相对基准 `alpha` 放宽或收紧的非负步长（要求 `alpha - 2 * step > 0` 且 `alpha + 3 * step` 有限）。 |
| `adaptive_pruning_apply_to_reverse` | bool | `false` | 底层反向邻居表满溢时也按自适应策略重新剪枝。 |
| `adaptive_pruning_apply_to_upper` | bool | `false` | 预留字段；设为 `true` 会在参数校验阶段报错。 |

<a id="pyramid-fused-split"></a>

### Pyramid 融合拆分存储

**[Experimental]** 设置 `rabitq_fused_datacell: true` 可将根图的 `flat` 邻接表（`max_degree` 个邻居槽）、外部标签、簇 ID 与 `x` 位 RaBitQ 过滤码（`1 <= x <= 4`、`x + y <= 8`）打包进同一条缓存对齐的内存记录，而将 `y` 位补充码独立存放在内存或磁盘（Pyramid 仅支持 `"external_supplement"` 融合布局；多命名层级下由字典序第一个根图持有融合记录，各路径子图保留自身邻接表并共享向量编码）。要求 `l2` 或 `ip`、`use_reorder: true`、内存型 `base_io_type`（`memory_io` 或 `block_memory_io`）、`rabitq_pca_dim: 0` 且不使用 `tq_chain`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `rabitq_fused_datacell` | bool | `false` | 将根图 `flat` 邻接表、标签、簇 ID 与 RaBitQ 过滤短码融合存入内存（仅支持 `l2` / `ip`）。 |
| `rabitq_fused_layout` | string | `"external_supplement"` | 融合补充码布局；Pyramid 仅支持 `"external_supplement"`（需开启 `rabitq_fused_datacell: true`）。 |
| `rabitq_fused_train_type` | string | `"kmeans"` | 16 个融合簇中心的训练方式：`"kmeans"` 或 `"e_means"`（需开启 `rabitq_fused_datacell: true`）。 |
| `fast_encode_rabitq` | bool | `true` | 多比特 RaBitQ 使用快速坐标微调编码器（设为 `false` 切回精确编码器）。 |
| `fast_encode_rabitq_rounds` | int | `6` | `fast_encode_rabitq` 的坐标微调轮数，范围 `[1, 32]`。 |

3+5 融合构建示例配置（对应 `examples/cpp/115_index_pyramid_fused_split.cpp`）：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 64,
    "index_param": {
        "graph_type": "pipnn",
        "root_graph_type": "multi_layer",
        "graph_storage_type": "flat",
        "max_degree": 64,
        "no_build_levels": [1],
        "index_min_size": 8,
        "build_thread_count": 4,
        "base_io_type": "block_memory_io",
        "use_reorder": true,
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_use_fht": true,
        "rabitq_fused_datacell": true,
        "rabitq_fused_layout": "external_supplement"
    }
}
```

若需在反序列化同一份快照时将 5-bit 补充码放到磁盘，只需在目标索引的 `index_param` 中追加 `"base_supplement_io_type": "async_io"`（无 libaio 时回退 `"buffer_io"`）与互不冲突的 `"base_supplement_file_path"` 后调用 `Deserialize`，查询全库根图时省略查询路径并传入 `{"pyramid": {"ef_search": 128, "rabitq_one_bit_search": true}}`；详见 [RaBitQ x+y 拆分](../quantization/rabitq_split.md)。

<a id="mrle-with-split-rabitq"></a>

### MRLE 与 split RaBitQ

**[Experimental]** 对于针对前缀维度训练的 Matryoshka Representation Learning（MRL）向量，Pyramid 可通过 `tq_chain: "mrle, rabitq"` 先截断前缀维度，再编码为 `x+y` 拆分 RaBitQ：

```json
{
    "base_quantization_type": "tq",
    "tq_chain": "mrle, rabitq",
    "mrle_dim": 1280,
    "precise_quantization_type": "rabitq",
    "rabitq_bits_per_dim_base": 3,
    "rabitq_bits_per_dim_precise": 5,
    "use_reorder": true
}
```

3-bit 遍历过滤平面与 5-bit 精排补充平面编码同一个截断至 `mrle_dim` 的向量，扁平节点向图节点晋升直接复用拆分码的对称距离，默认不保留原始 `fp32` 向量（需要 `GetRawVectorByIds` 或依赖可解码向量的诊断指标时请开启 `store_raw_vector: true`）。仅在嵌入模型本身支持前缀截断时才应将 `mrle_dim` 设为小于 `dim`。
