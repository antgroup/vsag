<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# HGraph

HGraph 是 VSAG 面向稠密向量相似性检索的默认分层近邻图索引。它将分层图路由与可配置的向量量化、可选高精度精排以及在线增量更新结合在一起。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"hgraph"` |
| 层级 / 状态 | Tier 1 — 推荐默认索引 |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16`、`int8` |
| 支持的 `metric_type` | `l2`、`ip`、`cosine` |
| 基础量化器 | `fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`sq8_local`、`sq4_local`、`pq`、`pqfs`、`rabitq`、`saq`、`tq` |
| 支持的操作 | `Build`、`Train`、`Add`、`UpdateId`、`UpdateVector`、`UpdateExtraInfo`、`UpdateAttribute`、`Remove`、`Merge`、`KnnSearch`、`RangeSearch`、`Tune` |
| 持久化接口 | `SerializeStreaming` / `Index::Load`（开启 `use_mci: true` 或 `pipnn_incremental_add: true` 时除外）与 `Serialize` / `Deserialize` |

## 适用场景与选型边界

- **优先选择 HGraph**：常规稠密单向量集合（通常 64–4096 维，规模从数千到数亿），需要低延迟与高召回、量化压缩配合精排，或在线 `Add` / `Remove` 增量维护。
- **改选 [LazyHGraph](lazy_hgraph.md)**：起步规模极小的 `float32` 集合，希望初期直接精确平扫，越过阈值后再自动转为 HGraph。
- **改选 [IVF](ivf.md)**：按分桶批量扫描或受限于 SSD I/O 带宽的场景，查询只需顺序读取固定数量的粗分桶而非随机图跳转。
- **改选其他专用索引**：稀疏词项权重向量选 **[SINDI_V2](sindi_v2.md)**；基于 MaxSim 打分的多向量集合选 **[SIMQ](simq.md)**；按 `/` 层级路径前缀严格限定检索范围时选 **[Pyramid](pyramid.md)**。

## 快速示例

以下示例采用推荐的生产配置：内存中保存 `sq8` 基础编码加速图遍历，同时开启 `fp16` 精排（`use_reorder: true`）保障召回精度。

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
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
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 400
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, /*topk=*/10, R"({"hgraph": {"ef_search": 100}})").value();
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

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": True,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 400,
    },
})

index = pyvsag.Index("hgraph", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=vectors[0],
    k=10,
    parameters=json.dumps({"hgraph": {"ef_search": 100}}),
)
print(hit_ids, hit_dists)
```

### 可运行示例

- 基础 `float32` 构建与检索：`examples/cpp/103_index_hgraph.cpp` 与 `examples/python/103_index_hgraph.py`。
- 磁盘精排编码与块读缓存：`examples/cpp/406_feature_read_cache.cpp` 将 `sq8` 基础编码留在内存，通过 `async_io` 与 `precise_enable_read_cache: true` 在磁盘上存放 `fp32` 精排编码，并设置 `build_by_base: true` 让构图直接读取内存基础编码，避免建图阶段反复触发磁盘换页。
- 非 FP32 输入类型：`examples/cpp/316_index_int8_hgraph.cpp`（通过 `Int8Vectors` 传入 `int8`）、`examples/cpp/321_index_fp16_hgraph.cpp`（`float16` 与 `bfloat16` 在 C++ 中均通过 `Float16Vectors` 传入按位打包的 `uint16_t` 缓冲区）以及 `examples/python/104_index_hgraph_fp16_bf16.py`。

## 构建参数

构建选项均位于 `index_param` 对象内；顶层公共字段（`dtype`、`metric_type`、`dim` 以及可选的 `extra_info_size`）见 [5 分钟快速上手](../guide/quickstart.md) 与 [索引参数](../resources/index_parameters.md)。实验性 Tier 3 构建参数见 [实验性与高阶参数（Tier 3）](#实验性与高阶参数tier-3)。

### 图拓扑与构建

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `max_degree` | int | `64` | 底层图节点最大出度（范围 `[4, max(dim, 128)]`）；上层路由图使用 `max_degree / 2`。 |
| `ef_construction` | int | `400` | 构图搜索队列宽度（范围 `[max_degree, max(1000, 100 * max_degree)]`）；值越大图质量越高但构建越慢。 |
| `alpha` | float | `1.0` | NSW 与 PiPNN 的相对近邻剪枝系数（PiPNN 要求 `>= 1.0`）。 |
| `graph_type` | string | `"nsw"` | 构图算法：`"nsw"`（逐点插入）、`"odescent"`（批量迭代细化）或实验性 `"pipnn"`。 |
| `build_thread_count` | int | `100` | 并行构建工作线程数；设为 `1` 时改为单线程顺序插入。 |
| `graph_storage_type` | string | `"flat"` | 邻接表存储布局：`"flat"` 或 `"compressed"`（`"compressed"` 不支持开启 `use_reverse_edges`）。 |
| `use_reverse_edges` | bool | `false` | 维护入边列表以加速反向邻居查找；图边内存开销约翻倍。 |
| `hgraph_init_capacity` | int | `100` | 初始节点容量预留提示，不限制索引最终规模。 |
| `resize_increase_count_bit` | int | `10` | 扩容步长的 `log2` 值（范围 `[1, 31]`；`10` 表示每次按 1024 个槽位扩容）。 |
| `graph_iter_turn` | int | `30` | 仅 `odescent`：图邻接细化迭代轮数。 |
| `neighbor_sample_rate` | float | `0.2` | 仅 `odescent`：每轮细化的邻居采样比例。 |
| `min_in_degree` | int | `1` | 仅 `odescent`：构图时保障的最小入度。 |
| `build_block_size` | int | `10000` | 仅 `odescent`：单个并行构建块处理的向量数。 |

### 存储、量化与 IO

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | 图遍历基础量化器（`fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`sq8_local`、`sq4_local`、`pq`、`pqfs`、`rabitq`、`saq`、`tq`）；详见[量化章节](../quantization/)。 |
| `use_reorder` | bool | `false` | 额外保存高精度向量表示，对粗排候选集重新打分排序。 |
| `precise_quantization_type` | string | `"fp32"` | `use_reorder: true` 时精排存储使用的量化类型。 |
| `reorder_source` | string | `"precise"` | 精排数据源：`"precise"` 或 `"base"`（RaBitQ `x+y` 拆分模式自动设为 `"base"`）。 |
| `build_by_base` | bool | `false` | 开启 `use_reorder: true` 时，改用基础编码而非精排编码构图。 |
| `ignore_reorder` | bool | `false` | 存储中保留精排编码，但检索时跳过精排读取。 |
| `store_raw_vector` | bool | `false` | 在量化编码之外额外保留未量化的原始输入向量。 |
| `train_sample_count` | int | `65536` | 量化器训练的最大采样条数（显式设置时须 `>= 512`）。Ginger PCA 使用传给 HGraph 训练的全部向量。 |
| `base_io_type`, `precise_io_type`, `graph_io_type`, `raw_vector_io_type` | string | `"block_memory_io"` | 各组件 IO 后端：`block_memory_io`、`memory_io`、`buffer_io`、`async_io`、`uring_io` 或 `mmap_io`（`precise_io_type` 还支持 `user_defined_io`）。 |
| `base_file_path`, `precise_file_path`, `graph_file_path`, `raw_vector_file_path` | string | `"./default_file_path"` | 对应 `*_io_type` 使用磁盘后端时的落盘路径；详见[磁盘与低内存检索](../scenarios/disk_search.md)。 |
| `base_direct_read`, `precise_direct_read` | bool | `false` | 使用 `uring_io` 时开启 Direct I/O，绕过操作系统页缓存。 |
| `base_enable_read_cache`, `precise_enable_read_cache`, `graph_enable_read_cache`, `raw_vector_enable_read_cache` | bool | `false` | 为对应组件的块式磁盘 IO 后端启用内存块读缓存。 |
| `base_cache_total_size`, `precise_cache_total_size`, `graph_cache_total_size`, `raw_vector_cache_total_size` | uint64 | `268435456` | 对应组件的块读缓存字节上限（默认 256 MiB）。 |
| `precise_user_defined_io` | string | 未设置 | 已注册的自定义 IO 名称；`precise_io_type: "user_defined_io"` 时必填（要求内存 `sq8` 基础码搭配 `fp32` 精排）。 |
| `base_supplement_io_type` | string | 未设置 | RaBitQ `x+y` 拆分补充码的 IO 后端（不支持 `uring_io`）；默认与 `base_io_type` 一致。 |
| `base_supplement_file_path` | string | 自动派生 | 磁盘 RaBitQ 拆分补充码路径；默认为 `<base_file_path>_supplement`。 |

### 量化器专项参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_pq_dim` | int | `1` | `pq` 与 `pqfs` 的子空间数量；使用时请显式设为合法的维度约数。 |
| `sq4_uniform_trunc_rate` | float | `0.05` | `sq4_uniform` 量化器的尾部截断比例，范围 `[0.0, 0.5]`。 |
| `tq_chain` | string | 未设置 | 变换量化链（如 `"mrle, rabitq"`）；仅在 `base_quantization_type: "tq"` 时有效。 |
| `mrle_dim` | int | `0` | `tq_chain` 中 MRLE 变换的输出维度（范围 `[0, dim]`；`0` 表示保持 `dim`）。 |
| `rabitq_bits_per_dim_base` | int | `1` | RaBitQ 每维基础位宽（`[1, 8]`），或 [RaBitQ x+y 拆分](../quantization/rabitq_split.md) 中的过滤位宽 `x`。 |
| `rabitq_bits_per_dim_precise` | int | 未设置 | RaBitQ `x+y` 拆分的补充位宽 `y`（要求 `x + y <= 8`、`use_reorder: true` 且精排为 `"rabitq"`）。 |
| `rabitq_bits_per_dim_query` | int | `32` | RaBitQ 查询向量每维量化位宽（`4` 或 `32`；拆分存储要求 `32`）。 |
| `rabitq_pca_dim` | int | `0` | RaBitQ 编码使用的 PCA 维度。融合布局要求此项为 `0`，开启 PCA 导航时也要保持该值。 |
| `rabitq_use_fht` | bool | `false` | 在 RaBitQ 内启用快速 Hadamard 变换（FHT）。 |
| `rabitq_error_rate` | float | `1.9` | 编码写入的 RaBitQ 距离下界正数误差倍率；可在查询时按请求覆盖。 |
| `saq_avg_bits` | float | `4.0` | `saq` 每维平均位预算，范围 `[1.0, 8.0]`。 |
| `saq_segment_count` | int | `0` | `saq` 分段数量（`0` 表示自动划分分段边界）。 |
| `saq_random_rotation` | bool | `true` | 在每个 `saq` 分段内应用独立的正交随机旋转。 |

`fast_encode_rabitq`、`fast_encode_rabitq_rounds` 及 `rabitq_fused_*` 参数见下文 [Fused RaBitQ 与 MCI 按通过率路由](#fused-rabitq-与-mci-按通过率路由)。

### 更新、属性与生命周期选项

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `use_attribute_filter` | bool | `false` | 构建结构化属性倒排索引以支持谓词下推；详见[过滤与混合搜索](../advanced/filtered_search.md)。 |
| `support_remove` | bool | `false` | 在图边记录中启用节点版本位，用于跟踪删除。快照能否保留删除标记取决于图存储方式。 |
| `remove_flag_bit` | uint32 | `8` | 图记录内删除标记的 bit 偏移；恢复已有快照时不可更改。 |
| `support_force_remove` | bool | `false` | 启用 `RemoveMode::FORCE_REMOVE` 物理删除与图连接修复。 |
| `support_duplicate` | bool | `false` | 将相同或近似重复向量合并到同一图节点，同时保留各自独立的 ID。 |
| `deduplicate_storage` | bool | `false` | 同一重复向量组共享物理存储槽位（仅支持 `nsw` 或 `pipnn`，须同时开启 `support_duplicate: true`）。 |
| `duplicate_distance_threshold` | float | `0.0` | 重复向量合并的距离阈值（`0.0` 表示按编码完全一致判重）。 |
| `use_elp_optimizer` | bool | `false` | 构建完成后自动搜索预取等运行时参数；详见[在线调优](../tuning/diagnostics.md#在线调优)。 |
| `use_conjugate_graph` | bool | `false` | 启用 `Feedback` 与 `Pretrain` 共轭图召回增强；详见[图索引增强](enhance_graph.md)。 |
| `persist_source_id` | bool | `false` | 序列化时持久化 `Dataset::SourceID` 元数据，供[构建缓存](../scenarios/index_lifecycle.md#构建缓存)导出复用。 |
| `label_remap_type` | string | `"pg"` | 外部 ID 到内部槽位的哈希表实现：`"pg"` 或 `"robin"`；恢复快照时须一致。 |
| `merge_strategy` | string | `"odescent"` | `Index::Merge` 合并策略：`"odescent"` 或 `"fgim"`（要求同构 `float32`/`l2`/`fp32` 且无删除与属性）。 |
| `fgim_refinement_iterations` | uint64 | `4` | `merge_strategy: "fgim"` 时的图细化迭代轮数预算（`0` 表示跳过细化）。 |

- 定长附加字节载荷通过顶层整型字段 `"extra_info_size"`（位于 `index_param` 之外）开启；详见 [Extra Info](../advanced/extra_info.md)。
- 开启 `deduplicate_storage: true` 后，不支持 `support_force_remove`、`Merge`、`ImportCache`，也不支持对共享槽位的 ID 调用 `UpdateVector`。

## 搜索参数

检索参数以 JSON 字符串传入 `"hgraph"` 子对象。`KnnSearch` 还支持与 `"hgraph"` 平级的顶层浮点键 `"threshold"`，用于丢弃距离超过该上限的结果。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `ef_search` | int64 | 必填 | 搜索候选队列宽度（`>= 1`）；值越大召回越高，延迟与单次查询内存也随之增加。 |
| `enable_reorder` | bool | `true` | 在 `use_reorder: true` 的索引上使用精排编码重打分；设为 `false` 直接返回粗排结果。 |
| `factor` | float | `0.0` | 精排候选池倍率上限；`> 1.0` 时将参与精排的候选数限制在 `floor(topk * factor)` 以内。 |
| `hops_limit` | uint32 | 不限 | 图扩展最大跳数上限；仅当严格大于 `ef_search` 时生效。 |
| `early_stop` | object / `false` | 仅符合条件的融合 TQ4 默认开启 | 传 `{"type":"distance","alpha":1.19}` 配置距离早停，传 `false` 关闭。 |
| `use_extra_info_filter` | bool | `false` | 基于向量绑定的 `extra_info` 字节载荷而非 ID 执行查询过滤。 |
| `skip_ratio` | float | `0.2` | 带过滤图遍历时跳过无效候选过滤检查的比例（范围 `[0.0, 1.0]`）。 |
| `skip_strategy` | string | `"deterministic_accumulative"` | 过滤跳过调度策略：`"deterministic_accumulative"`（确定性累积）或 `"random"`（随机）。 |
| `brute_force_threshold` | float | `0.0` | 触发平扫回退的过滤通过率上限（范围 `[0.0, 1.0]`；未走 MCI 的内联 fused KNN 默认 `0.02`）。 |
| `parallelism` | int | `1` | 单次查询内部并行线程数（需为索引配置线程池 `Resource`；`<= 0` 自动重置为 `1`）。 |
| `timeout_ms` | int | 不限 | 单次查询的毫秒级超时预算，在距离计算批次之间按尽最大努力原则检查。 |
| `use_conjugate_graph_search` | bool | `true` | 构建时开启 `use_conjugate_graph: true` 的情况下，查询末尾通过共轭图补充近邻。 |
| `search_no_lock` | bool | `false` | 免除检索侧读锁（要求 `parallelism: 1`，且调用方保证查询期间无并发写操作）。 |
| `rabitq_one_bit_search` | bool | `false` | 启用 RaBitQ 距离下界粗筛（在 `x+y` 拆分索引上使用全部 `x` 位过滤码）。 |
| `rabitq_rerank_candidates` | uint32 | 未设置 | `external_supplement` 布局下读取完整补充码的最大候选数硬上限（须 `>= topk`）。 |
| `rabitq_error_rate` | float | 构建值 | 按查询覆盖构建时写入的 RaBitQ 正数下界误差倍率。 |

实验性过滤遍历与 MCI 按通过率路由相关的检索键（`use_pathseer`、`use_mci`、`hgraph_valid_ratio_threshold`、`use_hybrid_traversal`、`hybrid_*` 与 `mci_*`）见下文 [Fused RaBitQ 与 MCI 按通过率路由](#fused-rabitq-与-mci-按通过率路由) 及 [HGraph MCI 伴随索引](hgraph_mci_companion.md)。

### 基于距离比的早停

当固定 `ef_search` 按困难查询配置时，简单查询在集齐真实近邻后仍会继续无效扩展。配置 `early_stop` 后，一旦已收集满 `k` 条合格结果，且最近的待扩展候选距离不小于当前第 `k` 名结果距离的 `alpha` 倍，图遍历即提前终止：

```json
{"hgraph": {"ef_search": 400, "early_stop": {"type": "distance", "alpha": 1.15}}}
```

- 显式配置 `early_stop` 对象并省略 `alpha` 时，自动按 `k` 选取偏保守的默认值（`k = 1` 为 `1.85`，`k = 10` 为 `1.5`，`k >= 100` 为 `1.15`，中间按 `log10(k)` 线性插值）；也可在独立验证集上校准更接近 `1.0` 的阈值换取更高吞吐。
- 支持 `l2` 与 `cosine` 度量下的 `KnnSearch`（含过滤与 `use_reorder`）；在 `ip`、`RangeSearch`、迭代器检索、搜索会话、自定义距离回调上会直接报错拒绝。融合 RaBitQ 的适用条件见下文。
- 当 `ef_search <= 1.25 * k` 或查询由 MCI / 暴搜路径接管时自动跳过；实际运行该规则的查询会在统计信息中输出 `early_stop_count`。

#### 融合 RaBitQ 的 TQ4 导航

符合以下条件的融合 RaBitQ 检索默认使用自适应早停。索引已调用 `SetImmutable()`，使用 Ginger PCA、压缩 CSR、外置 4+4 和 `support_duplicate: false`，查询为无过滤的 L2 KNN，未指定距离阈值、推理目标或 `d2_rerank`。保留读锁和使用 `search_no_lock: true` 时均可启用。其他索引和不符合条件的查询保留原有默认行为。

```json
{"hgraph":{"ef_search":174}}
```

- 省略 `early_stop` 即可。每个 `(k, ef_search)` 组合首次使用时，从索引内分层采样至多 256 个节点，把旋转后的 TQ4 导航码还原为查询码，路由和底层搜索均排除采样节点自身。校准只使用导航码和图，不读取外置补充码。各样本记录搜索过程中经量化误差修正的最大距离比，取有效样本的中位数。每个索引在内存中缓存最近写入的 16 个组合。首次查询会有额外耗时，可在加载后按常用组合预热。阈值不写入索引文件。
- 底层导航比较查询到候选的近似平方 L2 距离。至少展开 12 个节点，队列已满，前 `k` 均已展开，且第 `k` 名距离为正、连续 `ceil(sqrt(k × ef_search))` 步保持稳定时，才会尝试早停。最近未展开候选的距离既要超过校准阈值乘以第 `k` 名距离，两者之差也要大于最近两个搜索块内的最大单步距离回落。随后正常执行 4+4 精排。
- 少于 512 个节点、搜索宽度超过 1024 或不小于节点数、限时或限制跳数、有效样本不足等情况沿用按 `k` 取值的固定规则。搜索宽度不超过 `1.25 × k` 时跳过早停。显式传入 `"early_stop":{"type":"distance"}` 使用原固定规则，仍可指定已有的 `alpha`。传入 `"early_stop":false` 关闭早停。
- 自适应规则可能改变召回率。建议用独立查询集检验 `ef_search`，并按应用需要调整搜索宽度。

### 高选择性过滤下的暴搜回退（`brute_force_threshold`）

当过滤条件极严（例如仅 `<= 1%` 的向量通过）时，图遍历需要展开大量无效节点才能凑满 `ef_search`，延迟升高且召回下降。设置 `brute_force_threshold` 后，低通过率查询会自动跳过图路由，直接平扫合格 ID：

```json
{"hgraph": {"ef_search": 200, "brute_force_threshold": 0.01}}
```

- 作用于携带过滤条件的非迭代器 `KnnSearch`（含 `SearchWithRequest`）与 `RangeSearch`：当实测通过率或 `Filter::ValidRatio()` 提示值 `<= brute_force_threshold` 时切换为平扫。
- 平扫按 64 条一批读取当前最高精度的扁平存储（优先级：`store_raw_vector` > `precise` 精排编码 > `base` 基础编码），因此不再重复执行检索后精排。
- 高选择性过滤场景可从 `0.01`–`0.05` 开始调优；详见[过滤与混合搜索](../advanced/filtered_search.md)与可运行示例 `examples/cpp/322_feature_hgraph_brute_force_threshold.cpp`。

## 工作原理

![HGraph overview](../figures/indexes/hgraph-overview.svg)

HGraph 将向量组织为多层近邻图：稀疏的上层充当快速路由通道，稠密的底层在 `max_degree` 出度上限内连接每个节点的局部近邻。建图阶段默认通过 `nsw` 增量插入连接节点，也可切换为 `odescent` 批量迭代细化。底层存储采用 `base_quantization_type` 压缩编码，使图遍历过程中的距离估算紧凑且对缓存友好。检索时，查询从顶层入口贪心下降到底层，并在底层维护宽度为 `ef_search` 的候选队列。若开启了 `use_reorder: true`，HGraph 会在返回最终 `topk` 结果前使用 `precise_quantization_type` 对粗排候选集重新精确打分。

## 约束与常见问题

- **`ef_search` 必填且建议 `>= topk`**：省略 `ef_search` 会直接触发参数解析错误；若 `ef_search < topk`，搜索队列缺乏探索余量，召回会显著受损。
- **度数与构图队列范围限制**：`max_degree` 必须位于 `[4, max(dim, 128)]`，`ef_construction` 必须位于 `[max_degree, max(1000, 100 * max_degree)]`。
- **重复 ID 会被跳过而非覆盖**：`Build` 与 `Add` 遇到索引中已存在（或同批次重复出现）的 ID 时会跳过该向量，并将其放入失败 ID 列表返回；如需更新向量，请调用 `UpdateVector` 或先 `Remove` 再 `Add`。
- **只读服务建议调用 `SetImmutable()`**：调用后永久关闭写入与 `Tune` 接口，同时移除逐节点检索互斥锁开销；`external_supplement` 布局启用 `search_no_lock: true` 前必须先调用 `SetImmutable()`。
- **保存前确认删除标记能否保留**。使用 [Ginger CSR](../quantization/rabitq_split.md#ginger-csr) 时，HGraph 快照会保留 `RemoveMode::MARK_REMOVE` 的删除标记。重新加载可写索引后，可通过 `Add` 复用已删除的外部 ID。若既未启用 MCI，也未使用 Ginger CSR，HGraph 仅在内存中记录删除标记，即使开启 `support_remove: true`，重新加载后仍可能检索到已删除的 ID。可在保存前用存活数据重建索引，或在加载后重新执行删除。支持物理删除的配置也可使用 `RemoveMode::FORCE_REMOVE`。通用 `lazy` 索引升级为 HGraph 后，若仍有删除标记，调用 `Serialize` 或 `Clone` 会返回 `UNSUPPORTED_INDEX_OPERATION`。
- **`SerializeStreaming` / `Index::Load` 限制**：开启 `use_mci: true` 或 `pipnn_incremental_add: true` 的索引不支持流式序列化，请改用 `Serialize` / `Deserialize`（`pyvsag` 中为 `save` / `load`）。
- **磁盘后端路径隔离**：磁盘 IO 后端默认共用 `"./default_file_path"`；多组件或多索引落盘时务必显式配置互不冲突的 `*_file_path`。

## 实验性与高阶参数（Tier 3）

> [!NOTE]
> 本节所有能力均带有 **`[Experimental]`（实验性，Tier 3）** 标记。除非你正在针对特定批量构图、剪枝策略或极低通过率过滤做专项评测，否则生产环境无需开启。

### PiPNN 批量构图

**[Experimental]** 在 `index_param` 中设置 `graph_type: "pipnn"` 可改用基于分区的批量候选生成算法构建底层图。PiPNN 仅接收稠密 `float32`、`float16` 或 `bfloat16` 输入（不支持 `int8`、稀疏向量以及开启存储去重时的缓存导入构建）；`ef_construction` 在该模式下不生效，最终剪枝由 `alpha >= 1.0` 控制。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `pipnn_leaf_neighbor_count` | int | `5` | 核心构图质量旋钮：每个点在单个分区叶内贡献的最近候选数。 |
| `pipnn_fanout` | int[] | `[10, 2]` | 各分区树层级加入的最近 leader 分区数（更深层固定取 `1`）。 |
| `pipnn_max_leaf_size` | int | `1024` | 触发继续拆分的分区叶子最大点数。 |
| `pipnn_min_leaf_size` | int | `64` | 合并过小分区叶子时的目标规模下限。 |
| `pipnn_leader_sample_rate` | float | `0.005` | 分区 leader 采样比例（单分区限制在 `[2, 1000]` 之间）。 |
| `pipnn_hash_plane_count` | int | `12` | 方向哈希位数（范围 `[1, 15]`，要求 `max_degree <= 2^pipnn_hash_plane_count`）。 |
| `pipnn_reservoir_size` | int | `64` | 最终剪枝前每节点保留的候选池容量（实际下限不低于 `max_degree`）。 |
| `pipnn_build_quantization_type` | string | `"fp32"` | 候选生成精度：`"fp32"`、`"sq8_local"` 或 `"rabitq"`（量化模式要求 `dim <= 65535` 且关闭 `pipnn_incremental_add`）。 |
| `pipnn_cng_reverse` | bool | `false` | 启用仅限 L2 的 Alpha-CNG 剪枝与反向插边（不可与 `pipnn_adaptive_pruning` 或 `pipnn_incremental_add` 同开）。 |
| `pipnn_incremental_add` | bool | `false` | 保存 PiPNN 分区状态以支持 `float32` 增量 `Add`（不支持流式序列化、MCI、fused RaBitQ 与物理删除）。 |
| `pipnn_add_use_codes` | bool | `false` | 增量 PiPNN `Add` 改用已存储的对称量化码计算距离，释放历史 `float32` 副本。 |
| `pipnn_adaptive_pruning` | bool | `false` | 在首次 PiPNN 批量构图的最终剪枝中启用仅限 L2 的逐点动态 `alpha`。 |
| `pipnn_adaptive_pruning_adjust_step` | float | `0.06` | `pipnn_adaptive_pruning` 的 `alpha` 调整步长（`>= 0` 且 `alpha - 2 * step > 0`）。 |

启用 `pipnn_cng_reverse` 且 `max_degree` 不超过 35 时，Alpha-CNG 会等距抽取最多 256 个本地 ID，跳过非代表节点。如果前向剪枝后至少四分之三的抽样行已满，就为反向边预留空间。以最大出度 32 为例，此时前向剪枝的目标是 24 个邻居，优先保留其中最近的至多 16 个。只有这些受保护的边会生成反向候选。每行一次性合并反向候选，再用其余前向邻居补齐空位。

批量合并时不再做第二轮 Alpha 剪枝。这样能保留更多反向边，但也可能选入与受保护邻居很接近的节点，降低邻居的多样性。没有收到受保护前向边的源节点，可以在竞争最少的目标节点上为一个反向候选设置优先级。多个源节点可以选择同一目标。空位不足时，优先候选先参与竞争，再考虑普通候选。同组内距离较近者优先，距离相等时优先选本地 ID 较小的节点。优先级不能保证候选入选，也不能保证所有节点都可达。

同时配置 Ginger PCA 和 `ginger_csr` 时，设 M 为 `max_degree`。如果 M 在 2 到 35 之间，且抽样满行比例大于零、低于四分之三，Alpha-CNG 可以在构建期间放宽临时图的出度限制。临时上限取 `2 * M` 和有效候选池容量（至少为 M）中的较小值。例如，M=32 且候选池容量为 64 时，前向剪枝和反向插边阶段每行最多可保留 64 个候选。

反向插边结束后，超过 M 条边的行先按候选点到源点的距离升序排列，保留最近邻。对其余每个候选点，用它到源点的平方 L2 距离，减去它到排在它之前的所有候选点的最小平方 L2 距离。保留得分最低的 M−1 个候选。两次排序遇到同分时都优先选择本地 ID 较小的点。这样能优先保留较难通过近邻到达的点。构建时间和峰值内存可能增加，写入索引时每行仍最多 M 条边。

其他未采用批量合并的情况仍以前向剪枝目标 `min(max_degree, 35)` 构图，插入反向边时对满行重新剪枝。已有索引需重建才能应用新的构图策略。

### 实验性自适应剪枝

**[Experimental]** 为 `graph_type: "nsw"` 的底层构图（含 `Build` 与 `Add`）启用多轮 L2 动态选边策略（不支持 `ip`、`cosine`、`odescent` 及缓存导入构建）。重新加载快照时必须保持相同的 `adaptive_pruning*` 与 `alpha` 配置。完整多轮规则见[自适应剪枝算法文档](adaptive_pruning.md)。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `adaptive_pruning` | bool | `false` | 为 NSW 底层正向选边启用 L2 自适应剪枝。 |
| `adaptive_pruning_adjust_step` | float | `0.06` | `alpha` 调整步长 `delta`（`>= 0`，要求 `alpha - 2 * delta > 0`）。 |
| `adaptive_pruning_apply_to_reverse` | bool | `false` | 底层反向邻居表满溢重剪枝时也应用自适应策略。 |
| `adaptive_pruning_apply_to_upper` | bool | `false` | 预留字段；设为 `true` 会被拒绝。 |

### Fused RaBitQ 与 MCI 按通过率路由

**[Experimental]** `rabitq_fused_datacell: true` 启用内存 `flat` 底层图与 RaBitQ `x+y` 拆分编码的融合存储（`x` 取值为 `[1, 4]`、`x + y <= 8`、`rabitq_pca_dim: 0`，仅支持 `l2` 或 `ip`）。默认将邻居与编码存入同一条按缓存行对齐的记录。也可单独存储[压缩邻接表](../quantization/rabitq_split.md#ginger-csr)。融合索引不支持 `Tune`。

普通 HGraph 或 `rabitq_fused_layout: "inline"` 的融合索引可设置 `use_mci: true` 构建最大团伴随索引（MCI）。携带 ID 过滤且 `ValidRatio() < hgraph_valid_ratio_threshold` 的非迭代 KNN 查询会路由至 MCI，其余查询继续走 HGraph 或采用内联融合布局默认的 `0.02` 扫描回退。详见 [RaBitQ x+y 拆分](../quantization/rabitq_split.md) 与 [HGraph MCI 伴随索引](hgraph_mci_companion.md)。

#### Fused RaBitQ 与 MCI 构建参数（`index_param`）

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `rabitq_fused_datacell` | bool | `false` | 启用内存 `flat` 底层图与 RaBitQ `x+y` 拆分码的融合存储（仅限 `l2` / `ip`）。 |
| `rabitq_fused_train_type` | string | `"kmeans"` | 融合质心训练方式：`"kmeans"` 或 `"e_means"`（需开启 `rabitq_fused_datacell: true`）。 |
| `rabitq_fused_layout` | string | `"inline"` | 将补充码与过滤码存放在一起（`"inline"`），或将补充码单独存放（`"external_supplement"`）。后者需关闭 `use_mci`。 |
| `rabitq_fused_graph_storage` | string | `"inline"` | 将邻居与过滤码存放在一起（`"inline"`），或单独存储[压缩邻接表](../quantization/rabitq_split.md#ginger-csr)（`"ginger_csr"`）。需开启 `rabitq_fused_datacell`。 |
| `rabitq_fused_graph_reorder` | bool | `false` | 构建或首次加载时按图分区重排物理行，复用原版压缩 CSR。要求 Ginger PCA 和内存外置补充码。 |
| `rabitq_fused_csr_buffer_size` | uint64 | `4096` | `"ginger_csr"` 的合并阈值，按待合并的不同邻接行数计，取正整数。设为 `1` 时，每批 `Add` 结束后只要有待合并行就执行全表合并，期间会阻塞邻接表读取并占用额外内存。 |
| `rabitq_fused_pca_type` | string | `"sq8_local"` | [底层图 PCA 导航](../quantization/rabitq_split.md#pca-navigation)可选 `"sq8_local"` 或 `"ginger"`。启用 PCA 需使用 FP32、L2、PiPNN Alpha-CNG 和 `"external_supplement"`。 |
| `rabitq_fused_pca_dim` | int | `0` | 取 `1` 至 `dim - 1` 可固定导航维度。省略或设为 `0` 时，`"sq8_local"` 关闭 PCA，`"ginger"` 自动选维。 |
| `fast_encode_rabitq` | bool | `true` | 多比特 RaBitQ 使用快速坐标微调编码器（设为 `false` 切回精确编码器）。 |
| `fast_encode_rabitq_rounds` | int | `6` | `fast_encode_rabitq` 的坐标微调迭代轮数，范围 `[1, 32]`。 |
| `use_mci` | bool | `false` | 构建 MCI 最大团伴随索引（显式设置任意非零 `mci_*` 构建参数也会自动开启）。 |
| `mci_mcs` | uint64 | `200` | MCI 构团阶段的候选近邻预算（正整数）。 |
| `mci_clique_max` | uint64 | `50` | 全量 MCI 构建保留极大团的最小成员数下限（`>= 1`）。 |
| `mci_alpha` | float | `1.2` | MCI 团扩展剪枝系数（`>= 1.0`）。 |
| `mci_knng_source` | string | `"hgraph"` | MCI 构团使用的近邻图来源：`"hgraph"` 或 `"odescent"`。 |
| `mci_clique_activation_order` | bool | `false` | 构建阶段按激活顺序而非索引顺序遍历 MCI 团。 |
| `mci_clique_retirement_interval` | uint64 | `0` | 单行 `Add` 每累计 N 次触发一轮冗余整团清理（`0` 关闭定期清理）。 |
| `mci_incremental_join_ratio_threshold` | float | `0.6` | 增量 `Add` 并入已有团所需的候选重叠比例阈值，范围 `[0.0, 1.0]`。 |
| `mci_incremental_degree_min` | uint64 | `50` | 增量 `Add` 阶段 MCI 目标去重邻居并集规模的正整数下限。 |
| `mci_incremental_degree_n_divisor` | uint64 | `10000` | 增量 MCI 目标度公式中总点数缩放项 `N / divisor` 的正整数除数。 |
| `mci_incremental_degree_mcs_divisor` | uint64 | `2` | 增量 MCI 目标度公式中簇规模项 `mci_mcs / divisor` 的正整数除数。 |
| `mci_incremental_clique_max` | uint64 | `50` | 增量 MCI 维护阶段新建团的成员数上限（`>= 2`）。 |
| `mci_delete_clique_size_threshold` | uint64 | `30` | 触发 MCI 删除修复统计的正整数团规模阈值。 |
| `mci_delete_node_mct_threshold` | uint64 | `3` | 触发 MCI 删除修复统计的节点所属团数正整数阈值。 |

#### 实验性过滤遍历、MCI 与混合遍历搜索参数（`"hgraph"`）

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `use_pathseer` | bool | `false` | `[Experimental]` 在普通 HGraph（`parallelism: 1`，未触发 MCI 或 `brute_force_threshold` 扫描时）启用两跳 PathSeer 过滤 KNN 遍历，替代 `skip_ratio` / `skip_strategy`。 |
| `use_mci` | bool | `true` | 在已构建 MCI 伴随索引的实例上启用 MCI 检索路由。 |
| `hgraph_valid_ratio_threshold` | float | `0.05` | 通过率分流阈值（`[0.0, 1.0]`）：ID 过滤 `ValidRatio()` 低于该值时走 MCI。 |
| `use_hybrid_traversal` | bool | `false` | 在同一轮搜索中联合扩展 HGraph 图边与 MCI 团，而非二选一路由。 |
| `hybrid_vob` | float | `0.0` | 混合遍历中约束 MCI 团扩展开销的非负虚拟出度预算。 |
| `hybrid_filter_cost_ratio` | float | `1.0` | 混合遍历中单次过滤判定相对于单次距离计算的非负开销权重。 |
| `mci_packed_filter` | bool | `true` | 按紧凑打包的候选块批量评估 MCI 过滤条件。 |
| `mci_batch_distance` | bool | `true` | 按多候选 SIMD 批次批量计算 MCI 距离。 |
| `mci_activation_cap` | uint32 | `0` | 单次查询最多激活的 MCI 团数量（`0` 表示不限）。 |
| `mci_hops_limit` | uint32 | `4294967295` | MCI 路由阶段的最大跳数上限。 |
| `mci_expansion_idle_window` | uint32 | `0` | 连续 N 个候选无改进后提前停止 MCI 扩展（`0` 关闭提前停止）。 |
| `mci_seed_ratio` | float | `0.1` | 乘以 `sqrt(N)` 决定 MCI 基础种子采样预算的非负系数。 |
| `mci_seed_coverage` | float | `1.0` | 当目标不超过 `mci_seed_max_count` 时，将 MCI 种子预算提升至覆盖有效集的比例。 |
| `mci_seed_max_count` | int64 | `32768` | 允许应用 `mci_seed_coverage` 的有效集最大规模（`0` 表示不限）。 |

### D²Graph（实验性，仅静态内存索引）

在 PiPNN 的 `index_param` 中加入 `"use_d2graph": true`，按采样近邻覆盖率自动选择 PCA 导航维度。额外编码会增加常驻内存。默认不启用；早期 Draft 的 `d2_dim` 仍可单独启用并指定维度，不能与 `use_d2graph: false` 同用。

训练样本少于 1024 条时，自动选维保留原始维度。D²Graph 复用底层图和已有编码精排（融合 RaBitQ 使用完整的分段编码），不额外保存邻接表或残差编码。量化索引返回的距离精度取决于已有量化器。

检索示例：`{"hgraph":{"ef_search":64,"d2_rerank":64}}`。`ef_search` 是节点扩展预算，`d2_rerank` 不小于 K，返回近似平方 L2 距离。省略 `d2_rerank` 仍走普通 HGraph。

首次 Build 或 PiPNN Add 期间拒绝 MARK_REMOVE 等修改。数据行尚不可见时搜索可能返回空结果；数据行可见但快照尚未就绪时，`d2_rerank` 报 `D2Graph build in progress`。请在构建成功后重试，不会自动回退到普通搜索。

输入批次不能为空，必须提供非空 ID 数组且外部标签唯一。D²Graph 不展开代表节点的分组成员，要求 `support_duplicate: false`（默认值）；需要重复向量分组时请使用普通 HGraph。非法标签和不支持的分组配置会在发布数据行前被拒绝。非有限坐标、有限值范数过大及量化溢出有不同错误提示。

D²Graph 要求训练向量与查询向量均为有限值。为 FP32 协方差和距离计算预留余量，训练行平方范数不得超过 `FLT_MAX / (16 * min(80000, row_count))`，中心化查询平方范数不得超过 `FLT_MAX / 8`。非法输入或投影溢出返回 `INVALID_ARGUMENT`。

自动模式对至少 1024 条训练样本、原始维度不低于 384 且采样范数近似恒定的数据使用 384 槽 INT4 记录，其他情况和显式 `d2_dim` 使用 INT8。记录的前 8 字节保存缩放系数和原空间范数，因此有效维度比槽位数少 16（INT4）或 8（INT8）。投影矩阵使用 INT8。紧凑模式下，低预算查询可能只读取 256 槽前缀，Top10 还可按距离间隔提前停止。`ef_search` 是上限而非保证扩展次数；请在目标查询集上验证召回。

设置 `d2_rerank` 后，`hgraph` 内只允许同时指定 `ef_search`、`search_no_lock` 和 `use_conjugate_graph_search: false`。启用共轭图的索引必须显式关闭共轭搜索。不支持普通 HGraph 调优参数。结果按返回顺序携带已存储的附加信息。

融合 RaBitQ 使用 `rabitq_fused_layout: "external_supplement"` 时，D²Graph 要求 4+4 拆分、`use_reorder: true` 和 `reorder_source: "base"`，且两部分编码均在内存中。将 `base_io_type` 与 `base_supplement_io_type` 同时设为 `memory_io` 或同时设为 `block_memory_io`。D²Graph 使用自己的导航码生成候选，再读取前后两组 4 位编码精排。补充码落盘时不能使用 `d2_rerank`。只有调用 `SetImmutable()` 后才能设 `search_no_lock: true`。

仅支持 FP32、L2、64 的倍数维度（64–2048）、出度不超过 64、唯一标签、最多一千万条、无构建缓存、单查询无过滤 KNN。训练后仅支持静态索引。序列化不保存 D²Graph 编码；加载后要使用 `d2_rerank`，须用原始向量重新建库。
