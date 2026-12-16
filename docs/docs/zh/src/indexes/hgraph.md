# HGraph

HGraph 是 VSAG 的旗舰 **图索引**。它构建的是多层近邻图，
提供了丰富的量化方案、统一的构建参数 schema（`index_param`），并原生支持精排（reorder）、
增量更新、删除、以及基于 ELP 的运行时自动调优。

对于大多数稠密向量场景（文本 / 图像 / 多模态 embedding，维度 64–4096，规模从数千到数亿），
HGraph 都是推荐的默认索引。

- 源码：`src/algorithm/hgraph.{h,cpp}`
- 示例：[`examples/cpp/103_index_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/103_index_hgraph.cpp)

## 磁盘读缓存示例

[`406_feature_read_cache.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/406_feature_read_cache.cpp)
使用 1,000 个 64 维向量，基础 SQ8 编码存于内存，精排 FP32 编码存于磁盘（`async_io`）。
示例设置 `build_by_base: true`，让构图读取内存中的基础编码，避免在这个小型用法示例中反复填充磁盘读缓存。
这会改变构图所用的量化编码，因此该示例不是召回率基准，也不演示使用精排编码构图。

读缓存保持启用，预算为 131,072 字节（一个 128-KiB 页）；256,000 字节的 FP32 数据跨越两页。
示例序列化为 `BinarySet` 后恢复新索引，并检查恢复后的元素数量、top-10 结果形状、ID 范围及距离是否有限。
请在新的工作目录中使用可写文件路径运行。写入和持久化行为保持不变。
专门的 AsyncIO 测试覆盖单页缓存的淘汰与重新加载、写入失效及无效读取；
HGraph 读缓存功能测试继续覆盖使用精排编码构图的路径。

## 工作原理

1. **构图。** 向量被组织成层级近邻图：上层作为导航入口，底层连接每个数据点到在
   `max_degree` 预算内的最近邻。构图算法可以是 NSW 风格插入（`graph_type: "nsw"`，默认）、
   ODescent（`graph_type: "odescent"`）或 PiPNN（`graph_type: "pipnn"`）。
2. **量化。** 底层存储使用可配置的量化器进行压缩（`base_quantization_type` —
   `fp32`、`fp16`、`bf16`、`sq8`、`sq8_local`、`sq4_local`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`、`saq`、`tq`）。
   可选地再保留一份高精度副本（`use_reorder: true` 搭配 `precise_quantization_type`），
   用于对粗排结果进行重打分。
3. **搜索。** 自顶向下在图上做贪心 beam search，扩展候选集到 `ef_search` 个节点；如启用精排，
   最终结果会在高精度表示上重新打分。

## 快速开始

```cpp
#include <vsag/vsag.h>

std::string params = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "ef_construction": 400
    }
})";
auto index = vsag::Factory::CreateIndex("hgraph", params).value();

// 构建索引。
auto base = vsag::Dataset::Make();
base->NumElements(n)->Dim(128)->Ids(ids)->Float32Vectors(data)->Owner(false);
index->Build(base);

// 执行检索。
auto query = vsag::Dataset::Make();
query->NumElements(1)->Dim(128)->Float32Vectors(q)->Owner(false);
auto result = index->KnnSearch(
    query, /*topk=*/10, R"({"hgraph": {"ef_search": 100}})").value();
```

## 构建参数

构建参数放在 `index_param` 下。下表是 HGraph 接受的**全部**公开构建键；
[索引参数](../resources/index_parameters.md) 另外记录跨索引默认值与顶层公共字段。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `base_quantization_type` | string | `"fp32"` | `fp32`、`fp16`、`bf16`、`sq8`、`sq8_local`、`sq4_local`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`、`saq`、`tq` —— 各量化器细节见[量化章节](../quantization/) |
| `max_degree` | int | `64` | 图节点最大出度 |
| `ef_construction` | int | `400` | 构建阶段的候选集大小（越大召回越高，构建越慢） |
| `alpha` | float | `1.0` | 最终 robust pruning 的系数；PiPNN 要求有限且不小于 `1.0` |
| `graph_type` | string | `"nsw"` | 构图算法：`nsw`、`odescent` 或 `pipnn` |
| `pipnn_incremental_add` | bool | `false` | 保存 PiPNN 分区及叶内状态，支持稠密 FP32 输入的增量 Add。 |
| `pipnn_add_use_codes` | bool | `false` | 增量 PiPNN 使用已存储的编码估算路由、叶内近邻和剪枝距离。需开启 `pipnn_incremental_add`。 |
| `pipnn_max_leaf_size` | int | `1024` | 分区叶子的最大点数；越大候选覆盖可能越高，叶内距离计算也越多 |
| `pipnn_min_leaf_size` | int | `64` | 合并过小叶子时使用的目标规模 |
| `pipnn_leader_sample_rate` | float | `0.005` | 分区 leader 的采样比率；每个分区最少使用 `2` 个、最多 `1000` 个 leader，且不超过分区点数 |
| `pipnn_fanout` | int[] | `[10, 2]` | 每个列出的分区层级中，一个点加入的最近 leader 分区数；更深层使用 `1` |
| `pipnn_leaf_neighbor_count` | int | `5` | 每个点在每个叶子中贡献的最近候选数，是 PiPNN 主要的质量/构建工作量旋钮；小于 `pipnn_min_leaf_size` 的叶子至少使用 `4` |
| `pipnn_hash_plane_count` | int | `12` | 方向 hash 位数，范围 `[1, 15]`；`max_degree` 不能超过 `2` 的该次幂 |
| `pipnn_reservoir_size` | int | `64` | 最终剪枝前每个点保留的候选槽数；实际容量至少为 `max_degree` |
| `pipnn_adaptive_pruning` | bool | `false` | 实验性逐点动态 alpha，仅用于 PiPNN 最终剪枝，要求 L2 |
| `pipnn_adaptive_pruning_adjust_step` | float | `0.06` | 调整步长；启用时要求有限、非负、`alpha - 2*step > 0`，且 `alpha + 3*step` 有限 |
| `pipnn_cng_reverse` | bool | `false` | 启用 PiPNN 批量构图的平方 L2 Alpha-CNG 剪枝和反向插边。启用后，分叶参数默认取 `[10, 3]`，构图精度默认取 `sq8_local`。 |
| `pipnn_build_quantization_type` | string | `"fp32"` | CPU PiPNN 初始 `Build` 默认使用无损路径。`"sq8_local"` 按向量做非对称 8-bit 量化。`"rabitq"` 复用 RaBitQ 8 位标量码构图，最后拆分为过滤码和补码。开启 `rabitq_fused_datacell=true` 时使用簇内残差码，并校正跨簇 L2 和 IP 距离。可设 `rabitq_fused_train_type="e_means"` 训练质心。要求 `fast_encode_rabitq=true`，不支持 PCA 降维、TQ 或存储槽去重。两种量化构图均要求 `dim <= 65535`，且不能开启 `pipnn_incremental_add`。 与 Alpha-CNG 搭配时，RaBitQ 用于生成候选，两轮剪枝均在输入向量上计算平方 L2 距离。 |
| `use_reverse_edges` | bool | `false` | 跟踪入边，实现 O(1) 反向邻居查找；边存储约翻倍，且 `graph_storage_type: "compressed"` 不支持 |
| `label_remap_type` | string | `"pg"` | label 到内部 ID 的 map 实现：`"pg"` 或 `"robin"`；恢复或组合兼容索引时应保持一致 |
| `use_reorder` | bool | `false` | 是否额外保留一份高精度副本用于精排 |
| `reorder_source` | string | `"precise"` | 从 `"precise"` 编码或直接从 `"base"` 编码重排；RaBitQ x+y split（包括 `tq_chain: "mrle, rabitq"`）会自动设置为 `"base"` |
| `precise_quantization_type` | string | `"fp32"` | 精排使用的量化类型（仅在 `use_reorder: true` 时生效） |
| `base_pq_dim` | int | `1` | PQ 子空间数。使用 `pq` / `pqfs` 时应显式设置，不要依赖默认值；取值须通过量化器的维度校验 |
| `mrle_dim` | int | `0` | `tq_chain` 中 MRLE 的输出维度，范围 `[0, dim]`；`0` 表示输入维度 |
| `fast_encode_rabitq` | bool | `true` | 使用多 bit RaBitQ 快速编码；设为 `false` 使用原有精确编码器 |
| `fast_encode_rabitq_rounds` | int | `6` | RaBitQ 快速编码的坐标微调轮数，范围 `[1, 32]` |
| `saq_avg_bits` | float | `4.0` | SAQ 每维平均记录位预算，范围 `[1, 8]` |
| `saq_segment_count` | int | `0` | SAQ 分段数；`0` 表示动态选择边界 |
| `saq_random_rotation` | bool | `true` | 在每个 SAQ 分段内使用独立正交旋转 |
| `rabitq_fused_datacell` | bool | `false` | 将底层 HGraph 节点与 RaBitQ split 编码融合到一条内存记录中；要求 L2/IP、flat 内存图、x 在 `[1, 4]` 的 RaBitQ x+y split 编码，并满足 [RaBitQ x+y split](../quantization/rabitq_split.md) 中的其他约束 |
| `rabitq_fused_train_type` | string | `"kmeans"` | 设为 `"e_means"` 时，使用三轮 E-means 训练 16 个质心。要求 `rabitq_fused_datacell=true`。 |
| `rabitq_fused_layout` | string | `inline` | 启用 fused RaBitQ 后，选择 `external_supplement` 可将底层图（每个节点最多 `max_degree` 个邻居）和 filter 留在内存，把 supplement 独立存储并用于 KNN 批量精排。 |
| `train_sample_count` | int | `65536` | 量化器训练的最大采样向量数；显式配置时最小为 `512` |
| `build_thread_count` | int | `100` | 构建阶段并发线程数。设为 `1` 时，`Add` 和 NSW 图的 `Build` 逐条插入向量，即使索引持有 `Resource` 提供的线程池 |
| `support_duplicate` | bool | `false` | 合并重复向量的图节点，并保留各自的标签 |
| `deduplicate_storage` | bool | `false` | 让重复向量共享存储；需同时设置 `support_duplicate: true` |
| `duplicate_distance_threshold` | float | `0.0` | 重复判定距离阈值。大于 `0` 时按最近候选的距离判重；等于 `0` 时先比较最近候选的编码，不匹配则继续检查构建搜索返回的其余候选，直到找到匹配 |
| `support_remove` | bool | `false` | 是否启用 mark-remove 恢复路径所需的图删除追踪元数据 |
| `support_force_remove` | bool | `false` | 是否启用 `RemoveMode::FORCE_REMOVE` 及其额外同步 |
| `store_raw_vector` | bool | `false` | 除量化副本外再保留原始向量（`cosine` 场景有用） |
| `use_elp_optimizer` | bool | `false` | 构建完成后自动调优检索参数 |
| `base_io_type` / `precise_io_type` | string | `"block_memory_io"` | 存储后端（`memory_io`、`block_memory_io`、`buffer_io`、`async_io`、`uring_io`、`mmap_io`） |
| `base_file_path` / `precise_file_path` | string | `"./default_file_path"` | 对应的 `*_io_type` 为磁盘后端（`mmap_io` / `async_io` / `uring_io` / `buffer_io`）时使用的文件路径。解析层不强制要求该键，但多个索引共用默认路径会互相覆盖，磁盘索引应显式指定不同路径 |
| `base_direct_read` / `precise_direct_read` | bool | `false` | 使用 `uring_io` 时，以 direct IO 打开对应文件而非经过页缓存 |
| `hgraph_init_capacity` | int | `100` | 初始容量提示（不会限制最终规模） |
| `persist_source_id` | bool | `false` | 序列化时保留 Source ID 元数据，使恢复后的索引仍可导出可复用的构建缓存 |
| `use_conjugate_graph` | bool | `false` | 启用 `Feedback`/`Pretrain` 图增强；详见[图索引增强](../advanced/enhance_graph.md) |
| `resize_increase_count_bit` | int | `10` | 扩容批次 slot 数的 `log2`，取值范围为 `1` 到 `31`。`1` 表示每次按 2 个 slot 对齐，`10` 表示按 1024 个 slot 对齐。较小取值减少预分配，但可能增加重分配次数。 |
| `graph_storage_type` | string | `"flat"` | 图存储布局：`flat` 或 `compressed`；`compressed` 不支持与 `use_reverse_edges` 同时使用 |
| `graph_iter_turn` | int | `30` | 仅 ODescent：图迭代轮数 |
| `neighbor_sample_rate` | float | `0.2` | 仅 ODescent：构图细化时的邻居采样比率 |
| `min_in_degree` | int | `1` | 仅 ODescent：构图时保证的最小入度 |
| `build_block_size` | int | `10000` | 仅 ODescent：每个构建块处理的点数 |
| `build_by_base` | bool | `false` | 存在精排编码时，改用 base 编码构图而非精确编码。与 `use_reorder: true`、`reorder_source: "base"` 配合，可以牺牲图质量换取内存 |
| `ignore_reorder` | bool | `false` | 仍然保留精排编码，但查询时完全不用。实际精排开关为 `use_reorder && !ignore_reorder`；兼容性检查要求 `use_reorder` 与 `ignore_reorder` 取值一致 |
| `use_attribute_filter` | bool | `false` | 构建属性倒排索引，使 `extra_info` 谓词可以下推到检索中。倒排链布局由索引内部默认值决定；`attr_params` **不是** 公开键 |
| `graph_io_type` | string | `"block_memory_io"` | 图结构的存储后端（`memory_io`、`block_memory_io`、`buffer_io`、`async_io`、`uring_io`、`mmap_io`） |
| `graph_file_path` | string | `"./default_file_path"` | `graph_io_type` 为磁盘后端时使用的文件路径 |
| `raw_vector_io_type` | string | `"block_memory_io"` | 保留原始向量（`store_raw_vector: true`）的存储后端 |
| `raw_vector_file_path` | string | `"./default_file_path"` | `raw_vector_io_type` 为磁盘后端时使用的文件路径 |
| `base_supplement_io_type` | string | 未设置 | RaBitQ split 补充码的 IO 后端。仅在 split base 编码下有意义：split datacell 允许两半使用同一后端（`block_memory_io`、`memory_io`、`buffer_io`、`async_io`、`mmap_io`；`uring_io` 始终不支持），或使用「base `block_memory_io` + supplement `async_io`」的混合组合（无 libaio 时回退为 `buffer_io`）。内联 fused 要求两段码均在内存。外置 fused supplement 也支持上述混合磁盘组合。 |
| `base_supplement_file_path` | string | 派生 | split 补充后端的文件路径；默认在 base 路径后加 `_supplement` 后缀 |
| `precise_user_defined_io` | string | 未设置 | 已注册的自定义 IO 类名。仅在 `precise_io_type: "user_defined_io"` 时需要，该组合还要求 `use_reorder: true`、精排 `fp32`、base 为 `sq8`，且 base 与图存储均为 `block_memory_io` |
| `base_enable_read_cache` | bool | `false` | 为 base 编码开启块读缓存。仅对块式磁盘后端有意义 |
| `precise_enable_read_cache` | bool | `false` | 为精排编码开启块读缓存 |
| `graph_enable_read_cache` | bool | `false` | 为图数据开启块读缓存 |
| `raw_vector_enable_read_cache` | bool | `false` | 为保留的原始向量开启块读缓存 |
| `base_cache_total_size` | uint64 | `268435456` | base 编码的读缓存预算（字节，默认 256 MiB） |
| `precise_cache_total_size` | uint64 | `268435456` | 精排编码的读缓存预算（字节） |
| `graph_cache_total_size` | uint64 | `268435456` | 图数据的读缓存预算（字节） |
| `raw_vector_cache_total_size` | uint64 | `268435456` | 保留原始向量的读缓存预算（字节） |
| `tq_chain` | string | 未设置 | 变换链，例如 `"mrle, rabitq"`。仅当 `base_quantization_type: "tq"` 时合法，其他基础量化器下设置会被拒绝 |
| `rabitq_pca_dim` | int | `0` | RaBitQ 的 PCA 输出维度；`0` 表示关闭 PCA，只能使用与 `dim` 兼容的取值 |
| `rabitq_bits_per_dim_query` | int | `32` | RaBitQ 每维查询 bit 数。只能取 `4` 或 `32`；split 存储要求 `32` |
| `rabitq_bits_per_dim_base` | int | `1` | RaBitQ 每维 base bit 数，范围 `[1, 8]`。split 存储下即 `x + y` 中的 `x` |
| `rabitq_bits_per_dim_precise` | int | 未设置 | RaBitQ 每维精排 bit 数，即 split 的 `y`；要求 `x + y <= 8`，并配合精确 RaBitQ 编码的精排 |
| `rabitq_error_rate` | float | `1.9` | 固化在构建出的 RaBitQ 编码中的 lower-bound 误差倍率，须为有限正数。检索层的 `rabitq_error_rate` 可按查询覆盖 |
| `rabitq_use_fht` | bool | `false` | 在 RaBitQ 中使用快速 Hadamard 变换 |
| `sq4_uniform_trunc_rate` | float | `0.05` | `sq4_uniform` 基础量化器的截断比例，须为有限值且位于 `[0, 0.5]` |
| `remove_flag_bit` | uint32 | `8` | 图记录中删除追踪标志的 bit 位置。需与 `support_remove` 元数据一致；对已有索引修改会让兼容性检查失败 |
| `use_mci` | bool | `false` | 启用 Multi-Cluster Indexing。设置任意 `mci_*` 构建键也会一并启用 |
| `mci_mcs` | int | `200` | MCI 目标簇规模，须为正整数 |
| `mci_clique_max` | int | `50` | 全量团阶段使用的 MCI 团规模下限，是下限而不是上限 |
| `mci_alpha` | float | `1.2` | MCI 剪枝 alpha，取值不小于 `1.0` |
| `mci_knng_source` | string | `"hgraph"` | MCI 使用的 k-NNG 源图：`"hgraph"` 或 `"odescent"` |
| `mci_incremental_join_ratio_threshold` | float | `0.6` | 增量 MCI 阶段的 join 比例阈值，范围 `[0, 1]` |
| `mci_incremental_degree_min` | int | `50` | 增量 MCI 阶段的最小度，须为正整数 |
| `mci_incremental_degree_n_divisor` | int | `10000` | 增量度按点数缩放时使用的除数，须为正整数 |
| `mci_incremental_degree_mcs_divisor` | int | `2` | 增量度按 MCI 簇规模缩放时使用的除数，须为正整数 |
| `mci_incremental_clique_max` | int | `50` | 增量 MCI 阶段的团规模上限，须为不小于 `2` 的整数 |
| `mci_delete_clique_size_threshold` | int | `30` | MCI 删除统计触发的团规模阈值，须为正整数 |
| `mci_delete_node_mct_threshold` | int | `3` | MCI 删除统计的节点 MCT 阈值，须为正整数 |
| `mci_clique_activation_order` | bool | `false` | 构建时按激活顺序而非索引顺序遍历 MCI 团 |

看起来相关但**不是** HGraph 公开构建参数的键：`attr_params`（由索引默认值构造的内部对象）、
`fill_rejected` / `adaptive_pruning_fill_rejected`（mapper 接受但会被自适应剪枝解析器拒绝）、
`mci`（拒绝标记）、`mci_incremental_added_mct`（已移除的旧 MCI 键）、`mci_knng_path`（仅内部）、
`precise_enable_prefetch_hint`、`rabitq_version`、`rabitq_bits_per_dim_filter`（由 split 辅助逻辑派生）。
传入上述任一键都会抛 `invalid config param` 或对应的参数错误。

`sq8_local` 和 `sq4_local` 支持 float32/float16/bfloat16 输入下 L2/IP/cosine 的基础与精排存储（包括 RaBitQ + local SQ4/SQ8 精排）。布局、数值限制和 Tune 兼容性见[local SQ4/SQ8](../quantization/sq.md)。

`use_reverse_edges` 面向需要快速检查入邻居、图分析或图维护算法的负载。维护反向邻接表会让边
存储约翻倍，因此默认关闭。

`label_remap_type` 只改变内部 label map，不改变用户 ID。默认值为 `"pg"`；
`"robin"` 选择另一种 robin-map 实现，建议针对实际 ID 分布实测后再调整。

### PiPNN 构建边界

设置 `graph_type: "pipnn"` 可让初次全量 `Build` 使用
[PiPNN](https://arxiv.org/abs/2602.21247)。PiPNN 构建器接收 `dtype: "float32"`、`"float16"` 或
`"bfloat16"`，以及 `metric_type: "l2"`、`"ip"` 或 `"cosine"` 的稠密向量输入；不支持稀疏向量或 `int8` 输入。
对于 FP16/BF16 输入，它以原生半精度格式借用完整输入行，不生成完整输入的 FP32 副本；
仅将有界的局部分区/叶子操作数转换为 FP32 供 BLAS 矩阵运算使用，并以 FP32 累加。
这不是原生半精度矩阵后端。最终向量存储量化与输入 dtype 独立配置，仍须遵守索引与量化器的支持限制。
量化器训练与 PiPNN 构图是独立阶段：训练仍可能将完整的选定训练样本物化为 FP32 缓冲区（选中全部行时可能覆盖整个数据集）。因此，借用半精度输入不保证整个 Build 都没有完整训练样本的 FP32 缓冲区。这些半精度输入路径仍在验证中，不作性能或无回归声明。
它从原始构建向量生成底层图，并复用
HGraph 现有的路由层、向量存储、搜索、过滤、精排、增量 `Add`、删除和序列化路径。持久化底层
存储可以使用 `sq8` 等受支持的量化器，包括 RaBitQ 配合 SQ8 精排。缓存辅助构建暂不支持 PiPNN。
上表的 `pipnn_*` 参数用于调节该构建器，`ef_construction` 不生效；
现有的 `alpha` 参数控制 PiPNN 的最终 robust pruning。

`build_thread_count` 会并行化向量预处理、分区、候选边生成和最终剪枝。性能测试时应固定
`OPENBLAS_NUM_THREADS=1`，避免 BLAS 线程影响构建线程扩展性。可复现配置
`tools/eval/pipnn_parallel.yaml` 会在 SIFT1M 上以相同 Recall@10 目标比较 NSW、ODescent 和
PiPNN，并通过查询验证每一份生成的图。


### PiPNN 增量 Add

在首次 Build 前设置 `graph_type: "pipnn"` 和 `pipnn_incremental_add: true`，默认仍使用普通 Add。默认距离模式接收稠密 FP32，分区路由、投影、叶内近邻、哈希筛选和图剪枝均读取原始行。Add 复用首次 Build 训练的查询量化器。SQ8 和普通 RaBitQ 使用底层码。RaBitQ split 同时指定基础位宽、补充位宽和 RaBitQ 精排。3-bit RaBitQ 配独立 SQ8 精排时，设置 `rabitq_bits_per_dim_base: 3`、`use_reorder: true`、`precise_quantization_type: "sq8"`，省略 `rabitq_bits_per_dim_precise`。

默认精确模式下，底层码、精排码或原始向量存储只要在内存中保留了输入的 FP32 坐标，且未开启向量去重，HGraph 和 PiPNN 就共用这份向量，快照也只写一份。余弦距离要求 FP32 存储保留原坐标及其范数。没有合适的存储时，PiPNN 单独保存 FP32 行。加载旧版精确快照时，HGraph 分块核对历史坐标，完全一致才共用存储。Tune 移除共享存储时，PiPNN 会保留历史坐标供后续 Add 使用。

在 Build 前或加载已有的精确增量快照时设置 `pipnn_add_use_codes: true`。切换后保留原图，释放 PiPNN 为历史点保存的 FP32 行，后续 Add 使用量化码估距。转换后的快照需使用编码模式重载。首次 Build 使用输入 FP32，并保存叶内 top-k 和哈希投影。Add 的新距离计算（含叶分裂和 RobustPrune）使用已存储的编码，split RaBitQ 同时使用两段码。3-bit RaBitQ 加独立 SQ8 精排且 `build_by_base=false` 时，增量构图使用 SQ8 码。设置 `store_raw_vector: false` 可同时省去独立的原始向量存储。普通 RaBitQ 无精排时，开启 `store_raw_vector: true`并保持 `build_by_base=false`可让 PiPNN 复用这份 FP32 存储计算距离，无需再保存一份历史原始向量。普通 RaBitQ 缺少对称距离源时不支持此模式。

HGraph 的底图使用 PiPNN，上层使用 HGraph 的路由插入逻辑。开启 L2 向量去重时，增量 PiPNN 要求 `duplicate_distance_threshold: 0`，按 FP32 行的字节内容跨批分组。设置 `deduplicate_storage: true` 后，同组向量共用一个物理码槽。增量模式暂不支持 fused RaBitQ 存储。

### PiPNN 的 Alpha-CNG 剪枝和反向插边

对 L2 HGraph，在 `index_param` 中使用以下配置，以 SQ8 Local 生成候选，以 FP32 存储向量并检索。

```json
{
  "graph_type": "pipnn",
  "base_quantization_type": "fp32",
  "use_reorder": false,
  "max_degree": 70,
  "pipnn_cng_reverse": true,
  "pipnn_build_quantization_type": "sq8_local",
  "pipnn_fanout": [10, 3],
  "pipnn_leaf_neighbor_count": 5,
  "pipnn_hash_plane_count": 12
}
```

每个点在根层加入最近的 10 个分区，下一层在每个仍需拆分的分区中最多加入 3 个子分区。每片叶内进行双向 5-NN 选边，再通过 12 位方向哈希筛选候选。可显式指定分叶参数和构图精度来覆盖预设值。

两轮剪枝都从输入向量重新计算平方 L2，初始 α 为 0.9，τ 为 0.02。正向剪枝以 0.05 为步长增大 α，目标邻居数为 35 和最大度中的较小值。反向插边遇到满度行时，以 0.1 为步长重新剪枝，目标为 `max_degree`。两轮使用相同的平方 L2 判定。满度行重剪枝后只写回选中的邻居，空出的槽位可用于后续反向边。

只有正向图中的边会产生反向插边请求。构图器按目标点分组，每组由一个线程按源点局部 ID 顺序处理。给定同一份正向图，线程调度不会影响反向插边的结果。构图缓存保存候选池，复用时重新执行两轮剪枝。

该模式使用独立的 α 调整规则，需关闭 `pipnn_adaptive_pruning` 和 `pipnn_incremental_add`。

### 实验性 PiPNN 动态 alpha

在 `index_param` 中设置 `pipnn_adaptive_pruning: true`，将 [PR #2933](https://github.com/antgroup/vsag/pull/2933) 的逐点计数反馈规则用于 PiPNN 最终 reservoir 剪枝。此实验功能默认关闭，仅支持 L2 和初始批量 `Build`；分区、leaf 内候选、relative hash、reservoir 内容、后续增量 `Add` 及 ODescent 路由层构建保持原有行为。

设目标度数为 K，首轮按配置的 alpha 扫描原有有序 reservoir，得到接受集合 A 和已扫描的拒绝集合 B；未扫描尾部不计入 B。步长非零时，若 `0 < |A| < K`，保留 A，根据 `K/|A| <= 1.5`、`(1.5, 3]`、`> 3` 分别将 alpha 增加 1、2、3 个步长，重扫 B。若 `|A| = K`，根据 `|B|/K < 2.5`、`[2.5, 5)`、`>= 5` 分别将 alpha 减少 2、1、0 个步长，清空 A 并重扫完整原候选列表（包括首轮未扫描尾部）。收紧后若不足 K，保留当前接受项，按原 alpha 重扫收紧阶段新产生的拒绝集合。不会无条件补入被拒绝的邻居。

拒绝条件仍为 `alpha * d(已选邻居, 候选) < d(源点, 候选)`。保留 PiPNN 的 BF16 源点距离缓存、FP32 两点平方 L2 计算和 `(距离, 源点 ID 差, ID)` 排序。PiPNN 原算法已对较短 reservoir 剪枝，因此零步长会复现其原单轮邻接结果。贪心选择和度数上限意味着 Recall 不一定随 alpha 单调增加。

策略和步长会序列化；加载已启用的索引要求策略、基础 alpha、步长一致，旧参数缺失字段按关闭处理。关闭时保留原有行为。该功能属于实验性质，需对比构建开销和匹配召回率时的查询吞吐。

### 向量存储去重

同时设置 `support_duplicate: true` 和 `deduplicate_storage: true` 后，重复向量会共享
同一个物理编码槽位，但仍保留各自的标签。该选项支持使用 `graph_type: "nsw"` 或 `"pipnn"` 的
稠密向量 HGraph 索引；`graph_type: "odescent"` 不支持。

启用 `support_duplicate: true` 时，PiPNN 初始 `Build` 会合并原始输入字节完全相同的向量。
使用 L2（`l2`）且 `duplicate_distance_threshold` 为正时，还会合并同叶近重复点：在共享叶子且
**平方 L2** 距离不超过阈值的现有代表点中，选择内部 ID 最小的一个。分组是贪心且非传递的：组内
成员不能将超出代表点距离阈值的其他点拉进组。始终不同叶的近邻可能漏判。阈值为零或使用非 L2
度量时，初始 `Build` 仍仅按输入字节分组。后续增量 `Add` 沿用现有规则，包括非 L2 度量下
正阈值仍按距离判重。

L2 下使用正阈值会在构图前增加一次候选扫描。同叶点较多时，如果阈值较宽或第一维的差异较小，
需要验证的候选点对会增多，可能延长构建时间。

各标签、属性和 extra_info 仍独立保存。近重复点可能复用代表点的距离，包括范围检索的边界。
开启存储去重后，每个代表点只编码一次，不再保存成员自己的编码；量化器仍使用原有训练样本。

启用存储去重后，暂不支持以下操作和配置：

- 强制删除（`support_force_remove: true`）；
- 调用 `ImportCache()` 后基于缓存加速构建；
- `Merge`；
- v0.14 旧版序列化格式。

`UpdateVector` 仅支持尚未与其他重复组成员共享向量存储的 ID。

当前序列化格式和 streaming serialization 均受支持。

## 支持的输入数据类型

顶层构建配置中的 `dtype` 字段决定 `Dataset` 如何解释原始向量字节。HGraph 支持四种输入类型，
`dtype` 值、对应的 `Dataset` setter 与演示示例见下表。

| `dtype`     | 元素类型 | `Dataset` setter         | 示例                                                                                                  |
|-------------|----------|--------------------------|-------------------------------------------------------------------------------------------------------|
| `float32`   | `float`  | `Float32Vectors`         | [`103_index_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/103_index_hgraph.cpp) |
| `int8`      | `int8_t` | `Int8Vectors`            | [`316_index_int8_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/316_index_int8_hgraph.cpp) |
| `float16`   | `uint16_t`（按 IEEE 754 binary16 位模式打包） | `Float16Vectors` | [`321_index_fp16_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/321_index_fp16_hgraph.cpp) |
| `bfloat16`  | `uint16_t`（按 Brain Float 位模式打包） | `Float16Vectors`（与 FP16 共用） | 在 `321_index_fp16_hgraph.cpp` 基础上按下文调整                                                       |

`dim` 始终表示逻辑维度（元素数量），与字节长度无关，因此四种数据类型下 `dim` 取值相同。

### `int8` 输入

量化好的 `int8` 向量直接通过 `Int8Vectors` 传入：

```cpp
std::vector<int8_t> data(num_vectors * dim);  // 填入 int8 元素
auto base = vsag::Dataset::Make();
base->NumElements(num_vectors)->Dim(dim)->Ids(ids)
    ->Int8Vectors(data.data())->Owner(false);
```

对应构建配置（注意 `dtype: "int8"`）：

```json
{
    "dtype": "int8",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "pq",
        "max_degree": 26,
        "ef_construction": 100,
        "alpha": 1.2
    }
}
```

查询时同样使用 `Int8Vectors` 和相同的 `dtype`。可运行示例：
[`316_index_int8_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/316_index_int8_hgraph.cpp)。

### `float16` / `bfloat16` 输入

FP16 与 BF16 都通过 `Float16Vectors` 传入，参数类型为 `const uint16_t*`，指向各元素的 16 位
存储。从 `float` 到 16 位格式的转换由调用方负责。VSAG 源码树内提供了便捷辅助函数
（`vsag::generic::FloatToFP16` 位于
[`src/simd/fp16_simd.h`](https://github.com/antgroup/vsag/blob/main/src/simd/fp16_simd.h)，
`vsag::generic::FloatToBF16` 位于
[`src/simd/bf16_simd.h`](https://github.com/antgroup/vsag/blob/main/src/simd/bf16_simd.h)），
但它们是**内部头文件**，并未通过 `include/vsag/` 对外安装。链接已安装版 VSAG 库的应用需要自行
完成转换（例如复制这段小工具函数、使用 `_cvtss_sh` / F16C 内置指令，或调用任意 FP16 库）。下面
的示例代码为了简洁直接使用了源码树内的辅助函数：

```cpp
// 下面的 fp16/bf16 辅助函数位于 src/simd/，并未随 VSAG 一并安装。
// 链接已安装版 VSAG 时，请替换为自行实现的 float -> uint16_t 转换。
#include "simd/fp16_simd.h"  // FloatToFP16（BF16 场景改为 simd/bf16_simd.h / FloatToBF16）

std::vector<uint16_t> data(num_vectors * dim);
for (size_t i = 0; i < data.size(); ++i) {
    data[i] = vsag::generic::FloatToFP16(some_float_source());
}
auto base = vsag::Dataset::Make();
base->NumElements(num_vectors)->Dim(dim)->Ids(ids)
    ->Float16Vectors(data.data())->Owner(false);
```

构建配置：

```json
{
    "dtype": "float16",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "pq",
        "max_degree": 26,
        "ef_construction": 100,
        "alpha": 1.2
    }
}
```

切换到 BF16 时，将 `dtype` 改为 `"bfloat16"`、把 `FloatToFP16` 替换为 `FloatToBF16` 即可；
`Float16Vectors` setter 与构建/检索流程不变。可运行 FP16 示例：
[`321_index_fp16_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/321_index_fp16_hgraph.cpp)。

> **注意。** `321_index_fp16_hgraph.cpp` 文件头注释提到 `BFloat16Vectors()`，但该 setter 并不
> 存在 —— FP16 与 BF16 都通过 `Float16Vectors` 传入。无论 `dtype` 是 `"float16"` 还是
> `"bfloat16"`，都使用同一个 setter。

FP16/BF16 输入支持原来对 FP32 合法的同一组存储量化器配置，而非单独的受限列表：`fp32`、`fp16`、`bf16`、普通 `sq4`/`sq8`、`sq4_uniform`/`sq8_uniform`、`sq4_local`/`sq8_local`、`pq`、`pqfs`、`rabitq` 以及符合条件的 `tq` 链。此说明适用于基础存储和启用后的精排存储，并不意味着任意 base/precise 组合都合法；原有的 metric、维度、训练、图和 IO 限制仍然适用。TQ 链内仍禁止 local SQ4/SQ8。split RaBitQ 支持 3+5 bits（包括 MRLE），split TQ 链仅允许 `"mrle, rabitq"`。HGraph fused RaBitQ 仍仅支持 L2/IP，要求 flat 内存图并遵守原有 IO 限制，不支持 TQ。半精度输入不会放宽这些限制。

### 输入类型选择建议

- 对精度要求最高、且内存预算充裕时，选 `float32`（默认）。
- 想把输入存储减半，选 `float16` / `bfloat16`。FP16 指数范围更小，BF16 尾数位更少但指数范围
  与 FP32 一致，对 embedding 类向量通常更友好。
- 数据本身已是整数量化结果（来自上游量化器或 int8 输出的模型）时，选 `int8`。此时通常仍配合
  `pq` / `sq8` 之类的索引内量化器使用。

`dtype` 仅约束**输入**表示；索引内的实际存储仍由 `base_quantization_type`（以及
`use_reorder: true` 下的 `precise_quantization_type`）决定，因此
`dtype: "float16"` + `base_quantization_type: "sq8"` 这样的组合是允许的。

## 检索参数

检索参数放在 `hgraph` 子对象下：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `ef_search` | int64 | —（必填） | 正数搜索前沿大小；接受到 `INT64_MAX`，不存在与 `topk` 相关的上限。值越大，召回、延迟和前沿内存通常都越高。省略该键会直接解析失败；参数结构体中的 `30` 并不是可用的查询默认值。 |
| `hops_limit` | int | 不限 | beam search 在返回当前前沿前允许的最大跳数。取值 **不大于** `ef_search` 时不会生效：解析器会打印告警并恢复为不限，因此跳数上限只在大于 `ef_search` 时起作用。 |
| `skip_ratio` | float | `0.2` | 过滤场景下的性能调优参数。控制跳过无效点的比例，取值范围 `[0.0, 1.0]`。`skip_ratio=0.2` 表示跳过 20% 的无效点，只检查 80% 的无效点。值越大性能越好但召回率可能越低。仅在带 filter 的搜索中生效。详见下文[过滤跳过策略](#过滤跳过策略skip_ratio-与-skip_strategy)。 |
| `skip_strategy` | string | `"deterministic_accumulative"` | 过滤跳过的策略。可选值：`"random"`（随机跳过）或 `"deterministic_accumulative"`（确定性累积跳过）。详见下文[过滤跳过策略](#过滤跳过策略skip_ratio-与-skip_strategy)。 |
| `early_stop` | object | 不设置（关闭） | 基于距离比的早停：`{"type": "distance", "alpha": <float>}`。`alpha` 不小于 1，可省略，省略时按 `k` 取值。详见[基于距离比的早停](#基于距离比的早停)。 |
| `brute_force_threshold` | float | 普通 HGraph：`0.0`；无 MCI 路由的 inline fused KNN：`0.02` | 选择率感知的暴搜回退开关。当过滤通过率小于等于阈值时，跳过图遍历，直接扫描合格 ID。准备过过滤集合的路径使用实际通过率，其余路径使用 `ValidRatio()` 提示（详见下一节）。取值范围 `[0.0, 1.0]`；显式设置 `0.0` 可关闭自动扫描。 |
| `rabitq_one_bit_search` | bool | `false` | 启用 RaBitQ filter/lower-bound 路径；对 x+y split 索引会使用全部 x 个 filter bits，详见 [RaBitQ x+y Split](../quantization/rabitq_split.md)。 |
| `rabitq_rerank_candidates` | integer | 未设置 | 外置 supplement 完整评分数的可选硬上限，至少为 k。默认根据候选下界和当前第 k 名的完整距离决定何时停止精排。 |
| `rabitq_error_rate` | float | 索引默认值 | 本次搜索使用的正数 lower-bound 误差倍率；调整它不需要重建 split 索引。 |
| `enable_reorder` | bool | `true` | 是否用精排编码对粗排候选做重打分。设为 `false` 跳过精排，直接返回近似结果。需在 `index_param` 中设置 `use_reorder: true` 以存储精排所需的精确编码。 |
| `factor` | float | `0.0` | 精排候选倍率。候选池初值为 `max(ef_search, topk)`；当 `> 1.0` 时上限为 `min(max(ef_search, topk), floor(topk * factor))`，因此最终可能**低于** `ef_search`。默认 `0.0` 保持 `ef_search` 候选池。启用共轭图时最终候选池不低于其 look-at-`k` 下限。无法精排时不生效。 |
| `parallelism` | int | `1` | 单次 HGraph 搜索的并行 worker 数。`<= 0` 的值在解析时重置为 `1`；并行执行需要已配置的执行器，否则搜索回退为顺序执行。 |
| `timeout_ms` | int | 不限 | 每次查询的墙上时间超时（毫秒）。普通图查询在路由完成后启动计时；准备过滤集合的查询还将准备和路由计入预算（见下文）。超时后返回已完成的结果。仅尽最大努力——不会中断正在执行的距离计算批次。 |
| `use_extra_info_filter` | bool | `false` | 从 extra-info 构造查询 filter，而非基于普通 label 成员关系。需在构建时配置对应 extra-info 列。 |
| `use_conjugate_graph_search` | bool | `true` | 搜索增强阶段。当构建时 `use_conjugate_graph: true` 时，通过共轭图扩展结果以提升召回；设为 `false` 跳过。仅在已构建共轭图时生效。如果 `external_supplement` 索引已建共轭图，查询时须设置 `use_conjugate_graph_search=false`，以保证完整码读取次数在精排预算内。 |
| `use_mci` | bool | `true` | 遍历时使用已构建的 MCI 路由阶段。索引需启用 MCI，否则该开关无副作用 |
| `use_pathseer` | bool | `false` | 为普通 HGraph 底层图的带过滤 KNN 搜索启用 [PathSeer](#pathseer)。 |
| `use_hybrid_traversal` | bool | `false` | 将 MCI 路由与图遍历混合执行，而不是二选一 |
| `search_no_lock` | bool | `false` | 跳过检索侧加锁。要求 `parallelism` 为 `1`，并由调用方保证查询期间不会并发修改或销毁索引。使用 `external_supplement` 时还须先调用 `SetImmutable()`。 |
| `mci_packed_filter` | bool | `true` | 以打包的候选块为单位评估 MCI 过滤 |
| `mci_batch_distance` | bool | `true` | 对一个候选批次批量计算 MCI 距离 |
| `mci_activation_cap` | uint32 | `0` | 单次查询激活的 MCI 团数量上限；`0` 表示不限 |
| `mci_hops_limit` | uint32 | `4294967295` | 仅作用于 MCI 路由阶段的跳数上限 |
| `mci_expansion_idle_window` | uint32 | `0` | 连续这么多个候选没有改进后停止 MCI 扩展；`0` 表示关闭提前停止。字段类型虽为 `uint64`，解析器把取值限制在 `uint32` 范围内 |
| `hybrid_vob` | float | `0.0` | 混合遍历的虚拟出度预算，须为有限非负数 |
| `hybrid_filter_cost_ratio` | float | `1.0` | 混合遍历中过滤评估相对图扩展的开销权重，须为有限非负数 |
| `mci_seed_ratio` | float | `0.1` | 乘以 `sqrt(N)` 决定 MCI 种子预算基线，须为有限非负数。与 `mci_seed_coverage` 同时设为 `0` 时关闭种子采样 |
| `mci_seed_coverage` | float | `1.0` | 把种子预算提升到覆盖有效集合的该比例。仅当提升后的目标不超过 `mci_seed_max_count` 且不超过当前数量时才生效，否则整段 coverage 目标会被丢弃而非截断。须为有限非负数 |
| `mci_seed_max_count` | int64 | `32768` | 上述 `mci_seed_coverage` 项的上限；`0` 表示不限。它是已移除的 `mci_seed_count` 的替代项，后者会被直接拒绝 |
| `hgraph_valid_ratio_threshold` | float | `0.05` | 低于该过滤选择率时 MCI 路由可被跳过，范围 `[0, 1]` |

根级 `threshold` 键（与 `hgraph` 平级，不属于它）同样生效：取有限数值时，距离超过该值的
KNN 候选会被丢弃。它在解析 `hgraph` 对象之前由 `ParseSearchThreshold` 读取。

```cpp
auto result = index->KnnSearch(
    query, topk, R"({"hgraph": {"ef_search": 200}})").value();
```

### fused RaBitQ 与 MCI 按通过率路由

构建 inline fused 索引时设置 `use_mci: true`，生成 MCI 伴随索引。对于能提供合格 ID 列表或支持的位图种子来源的 ID 过滤，非迭代 KNN 使用以下路由规则：`p < hgraph_valid_ratio_threshold` 选中 MCI，否则继续走 fused HGraph/扫描路径。`p` 为过滤器的 `ValidRatio()`，阈值默认 `0.05`。选中 MCI 的查询不再抽样过滤器，也不套用 fused 默认的 2% 自动扫描阈值；MCI 拒绝的查询仍保留 fused 默认的选择率准备和 2% 扫描回退。MCI 使用当前最佳精度编码搜索伴随索引，不调用专用 fused 遍历循环。

```json
{"hgraph":{"ef_search":100,"use_mci":true,"hgraph_valid_ratio_threshold":0.05,"rabitq_one_bit_search":true}}
```

在 AVX-512 上，fused 3+5 的 MCI 搜索通过 `rabitq_one_bit_search: true` 和 `mci_batch_distance: true` 启用 Batch4 3-bit 粗筛。使用针对全码距离的保守下界决定哪些候选需要计算剩余 5-bit，重排复用已经计算的 3-bit 内积。结果边界使用用户请求的 `topk`；团扩展仍以完整距离维护 `ef_search` 大小的前沿，只有无法改善前沿和结果集的候选才跳过重排。候选数不超过 `topk` 时，直接使用全码 Batch4。三个投影和下界标量复用已有 affine 元数据，记录大小不变，也不增加完整码缓存。codec 版本 2 保存这些字段；加载版本 1 时重建一次，加载版本 2 不再重写记录。

显式设置正数 `brute_force_threshold` 时，扫描仍优先；显式设为零时，关闭扫描并保留 MCI/HGraph 分流。MCI 伴随索引或种子来源不可用，以及带属性或 SearchRequest 位图条件的查询，继续使用原有 fused HGraph/扫描路由。`use_hybrid_traversal` 是独立的联合遍历模式，本次不改变其行为。通过统计字段 `mci_hybrid_route`（`mci`、`hgraph`、`brute_force`）确认实际路径。

### 基于距离比的早停

要让绝大多数查询都达到召回目标，固定的 `ef_search` 需要按其中较难的查询来设置。可选的 `early_stop` 配置让查询在剩余候选明显比已有结果远时提前结束，不必等到固定宽度的搜索自行终止。

#### 开启方式

保持原有的 `ef_search` 不变，在搜索参数的 `hgraph` 对象中加入 `early_stop`，并将 `type` 设为 `"distance"` 即可开启。最简单的写法省略 `alpha`，使用按 `k` 计算的默认值：

```json
{"hgraph":{"ef_search":600,"early_stop":{"type":"distance"}}}
```

也可以在 `early_stop` 中自行指定 `alpha`：

```json
{"hgraph":{"ef_search":600,"early_stop":{"type":"distance","alpha":1.1}}}
```

`alpha` 必须有限且不小于 1；`early_stop` 中的其他键会报错。

#### 预期效果

开启早停后，搜索只会比原配置更早结束；在 FP32 基础编码、不重排且未启用共轭图时，单条查询的结果要么与原来相同，要么少命中一部分近邻。

吞吐量的提升取决于省下的距离计算比例；当固定的 `ef_search` 远高于大多数查询所需时，这一比例会很大。在 10 个公开数据集上，将 `ef_search` 校准到使 99% 的校准查询达到召回目标，并按下文所述校准 `alpha` 后，其中 8 个数据集在至少两个召回目标下，1 或 8 个查询线程的 QPS 提升了至少 10%，而平均召回率损失不超过 0.5 个百分点；实测数据见 [#3149](https://github.com/antgroup/vsag/pull/3149)。这一规则在用文本查询检索图像向量（COCO-T2I）时没有效果，在 SIFT 上也很少见效，且在 `ef_search` 接近 `k` 时收益很小。默认 `alpha` 省下的计算量远少于校准后的 `alpha`。

最慢的那部分查询很少满足早停条件，所以 P99 延迟通常变化不大。不应指望它降低 P99 延迟。

#### `alpha` 的选取

省略 `alpha` 时按 `k` 取值：`k = 10` 时为 `1.5`，`k >= 100` 时为 `1.15`，两者之间按 `log10(k)` 线性变化，`k = 1` 时升到 `1.85`。`k` 越大，第 k 近距离越靠外，同一个比值结束得越晚，所以默认的 `alpha` 随 `k` 增大而减小。

默认的 `alpha` 偏保守。在上述按 99% 校准的测量中，按配置单独校准的值在 `k = 10` 时为 1.06 到 1.52，`k = 100` 时为 1.02 到 1.21；多数低于默认值，能省下更多距离计算。如果希望在自身业务数据上校准 `alpha`，校准和检查应使用不同的查询，上述评测也是这样做的（见 #2941）：

1. 准备两组带真值、互不重复的查询，一组用于校准，一组用于检查。
2. 关闭早停，在对宽度的搜索中，找到使所需比例的校准查询达到召回目标的最小 `ef_search`。
3. 固定这个 `ef_search`，开启早停，在网格上尝试不同的 `alpha`。保留满足以下条件的值：该值以及网格上所有更大的值都仍能使所需比例的查询达标，并且平均召回损失加两倍标准误不超过容许值（上述测量取 0.5 个百分点）。从中取距离计算最少的一个，通常就是其中最小的那个。
4. 在检查查询上检查召回、query coverage 和端到端耗时（或 QPS），确认达标。

这样选出的 `alpha` 在新查询上是否依然达标，取决于校准查询的数量。有约 5000 条校准查询时（六个数据集），这样选出的 `alpha` 在全部配置上都通过。只有 398 到 1270 条校准查询时（DBpedia、Cohere、LAION），在固定宽度搜索通过的 15 个配置中有 3 个未通过；把 `alpha - 1` 放大 25% 作为余量后，这 3 个配置全部通过，15 个配置的平均距离计算节省比例由 38.6% 降为 27.9%。校准查询较少时，应加上这样的余量。

在相同 `ef_search` 下，较大的 `alpha` 走的是同一条遍历、只是结束得更晚，所以在 FP32 基础编码、不重排且未启用共轭图时不会返回更差的结果。使用量化基础编码时，规则比较的是遍历中的近似距离；启用重排或共轭图时，交给后一阶段的候选会不同。因此召回不一定随 `alpha` 单调变化，这几种设置下需要分别校准。

#### 适用范围

- **支持**：`l2` 或 `cosine` 的 KNN 搜索（基础量化类型不限）、重排（规则作用于遍历中的基础编码距离，之后重排阶段再对保留的候选重新计算距离）、共轭图搜索、`parallelism`、过滤、批量查询和并发请求。
- **不支持，设置后直接报错**：内积度量（距离可能为负，比值没有意义；对归一化向量，`cosine` 给出相同的排序）、自定义距离、范围搜索、迭代器搜索、搜索会话和融合的 RaBitQ 拆分存储。
- **不受影响**：由 MCI、混合遍历或暴力扫描路径回答查询时，规则不运行，搜索照常进行。

当搜索宽度（`ef_search`，小于 `k` 时按 `k` 计）不超过 `k` 的 1.25 倍时，规则也不生效：搜索按未设置 `early_stop` 的方式进行，索引在第一次遇到这种情况时打印一条警告。这时规则很少能提前结束搜索，却仍要维护自己的前 k 个结果。

#### 运行情况的确认

运行了规则的搜索会在统计中返回 `early_stop_count`：单条查询被规则提前结束为 `1`，否则为 `0`；批量请求返回被规则提前结束的查询数。规则没有运行时（未设置、因接近 `k` 被跳过，或由图遍历以外的路径回答）不返回这个字段。在搜索推理报告中，被规则提前结束的搜索终止原因为 `distance_early_stop`。

#### 判定规则

结果数达到 `k` 后，如果最近的待展开候选的距离不小于当前第 k 近结果距离的 `alpha` 倍，搜索就会结束。候选准入和固定 `ef_search` 的正常终止条件不变，所以从未满足这个条件的查询，遍历路径和返回结果与不设置 `early_stop` 时相同；维护停止状态仍要花一些时间。设置了距离 `threshold` 时，仍在选出结果后再筛选，返回数量可能少于 `k`。

比较使用 VSAG 的距离分数：`l2` 为平方距离，`cosine` 为 `1 - cosine`。对归一化向量，`1 - cosine` 等于平方 L2 距离的一半，所以同一个 `alpha` 对两种度量含义相同。

该规则改编自 [Distance Adaptive Beam Search 的 Algorithm 2](https://arxiv.org/html/2505.15636v1#A2)。这里保留了 VSAG 的固定宽度遍历和距离分数，论文针对度量空间和可导航图的理论保证不适用。

### 高选择性过滤下的暴搜回退（`brute_force_threshold`）

图搜索在大多数候选都能通过过滤时是最优策略——图遍历能很快进入查询邻域。但是当
过滤越来越严格（只有极少数向量能通过）时，beam 需要扩展非常多的节点才能凑够
`ef_search` 个**通过过滤的**候选，此时召回率会下降，延迟反而上升。在某个临界点，
直接扫描通过过滤的 ID 可以省去大部分图遍历。

`brute_force_threshold` 允许 HGraph 在每次查询时自动按 filter 选择率做这个切换：

```cpp
// 当 filter 仅保留 ≤ 1% 的 id 时，自动改走暴力扫描。
auto params = R"({"hgraph": {"ef_search": 200, "brute_force_threshold": 0.01}})";
auto result = index->KnnSearch(query, topk, params, my_filter).value();
```

`external_supplement` 布局的过滤 KNN 在内存图上遍历，只为通过过滤的精排候选读取 supplement。扫描阈值不会改变这条路径，该布局要求关闭 MCI。

inline fused RaBitQ 的非迭代 KNN 查询在查询未选中 MCI 时默认启用 `0.02` 阈值；显式设置
`brute_force_threshold: 0` 可关闭。ID 过滤、属性表达式、位图以及删除标记按 AND
共同判定。属性过滤要求构建时设置 `use_attribute_filter: true`。

fused 对普通回调先抽样估计通过率，再对可能适合扫描的谓词枚举实际合格 ID；只有实际通过率
不大于阈值时才选择扫描。`ValidRatio()` 提示不准确不会造成漏判过滤条件。属性表达式每个
请求执行一次，批量查询复用准备结果。属性结果仅在命中数不超过扫描预算时枚举 ID，再检查 ID、位图及删除条件；高通过率或显式禁用扫描的查询保留紧凑过滤器。回调枚举一旦超过阈值就停止，不分配 N 字节位图，稀疏 ID 列表直接移动而不复制。扫描直接访问合格 ID，跳过图路由和后续重排。
属性表达式和 SearchRequest 位图条件使用 HGraph 图搜索或扫描路径；MCI 快路径仅处理原有 ID 过滤条件。
扫描使用最终量化编码或原始向量，仍保留对应编码的量化误差。扫描在距离计算批次之间检查 `timeout_ms`；超时后返回已完成批次的结果，并设置 `is_timeout=true`，不会中断正在计算的批次。 准备阶段在抽样和枚举谓词时定期检查截止时间。首条查询的预算包含共享过滤准备和路由，后续批量查询各自重新开始计时。若搜索开始前已超时，则不计算距离，并报告 `mci_hybrid_route="timeout"`；批量结果保留 `-1`/无穷大填充值，`batch_routes.timeout` 统计尚未执行搜索路径就超时的行。即使乱序发布使索引水位越过未完成的 Add 槽位，扫描也会排除这些尚未写完编码的记录。

普通 HGraph 最多暂存 1,024 个命中 ID（4 KiB）；超过后仍按实际通过率路由，但改为边检查谓词边按 64 条一批评分，不保留完整命中集合。显式阈值 `1.0` 直接流式扫描，不准备 ID 列表。fused 保持原有扫描预算。

工作原理（实现位于 `src/algorithm/hgraph/hgraph_search.cpp`）：

- 普通 HGraph 的显式回退需要启用阈值并提供过滤条件；准备过滤集合后按实际通过率判断。未准备集合的路径仍使用以下提示值条件：
    - `brute_force_threshold > 0.0`，**并且**
    - 提供了 filter，**并且**
    - `filter->ValidRatio() <= brute_force_threshold`。
- 对没有准备合格集合的路径，用户提供的 `Filter::ValidRatio()` 提示决定是否切换。
  详见 [带过滤的搜索](../advanced/filtered_search.md) 中关于该方法的约定。
- 暴搜会遍历所有通过过滤的内部 id，并按 64 一批用当前最精确的 flatten 存储
  计算距离（顺序：若启用了 `store_raw_vector` 则用原始向量；否则若
  `use_reorder=true` 则用精排副本；否则用基础量化编码）。
- 由于暴搜在有精排副本时本身就用了精确编码，**走暴搜分支的查询不会再做精排**。
- 该机制对 `KnnSearch`（非迭代器重载，也即 `SearchWithRequest` 与标准的
  `KnnSearch(query, k, params, filter)` 走的入口）和 `RangeSearch` 生效；对
  迭代器风格的 `KnnSearch(..., IteratorContext*&, ...)` **不生效**，因为一次
  扫描无法分页跨越多次迭代调用。

取值建议：

- 普通 HGraph 保持默认 `0.0`；inline fused KNN 在查询未选中 MCI 时默认使用 `0.02`。
- 高选择性过滤（如 `ValidRatio` ≤ 0.05）下，`0.01–0.05` 是合理起点。再往上调
  实际上等于「只要带 filter 就走暴搜」。
- 回调过滤先抽样最多 256 条记录，必要时再遍历 N 条索引记录；属性结果只在扫描预算内枚举 ID，高通过率图搜索保留紧凑过滤器。扫描阶段只计算通过全部条件的 M 条向量的距离；批量查询复用准备结果。

可运行示例：
[`322_feature_hgraph_brute_force_threshold.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/322_feature_hgraph_brute_force_threshold.cpp)。

### PathSeer

设置 `use_pathseer` 为 `true` 即可在已有 HGraph 索引上使用 [Weaviate 版 PathSeer 遍历策略](https://weaviate.io/blog/pathseer-filtered-vector-search)。暴搜和 MCI 路由优先。要单独测试 PathSeer，可为带过滤的 KNN 查询设置以下搜索参数。

```json
{
  "hgraph": {
    "ef_search": 200,
    "parallelism": 1,
    "use_pathseer": true,
    "use_mci": false,
    "brute_force_threshold": 0.0
  }
}
```

普通单线程遍历启用 PathSeer 后，`skip_ratio` 和 `skip_strategy` 不再生效。无过滤查询、范围搜索、自定义距离、多线程遍历、fused 搜索、混合遍历以及启用了 `support_duplicate` 的索引保持原有行为。

- 合格候选数小于搜索宽度 `ef` 时，每轮额外检查二跳邻居，检查条目数上限为底层图的最大度数。只有通过过滤的二跳邻居才参与距离计算。
- 结果堆达到剪枝门槛后，若当前节点和一跳邻居均未通过过滤，则跳过这条边。跳过这条边时不会将该邻居标记为已访问，若后续从合格节点再次遇到它，仍可计算其距离。若已知合格节点的精确数量，门槛为 `min(ef, 合格节点数)`，否则为 `ef`。常规距离收敛判断使用同一门槛。

过滤通过率极低时，搜索仍可能遍历大量节点。建议在实际负载上与 MCI 或暴搜对比召回率和延迟。

### 过滤跳过策略（skip_ratio 与 skip_strategy）

fused KNN 同样使用这两个参数，但将被跳过的桥接节点放入延后队列。启用重排时，被拒绝桥接节点按距离下界参与遍历，避免粗估距离较差时被提前剪枝。主队列耗尽后，
仍会恢复检查这些节点，并按合格候选边界决定是否展开。被过滤节点不占合格候选名额；
即使已有 topk 条结果，也不会直接丢弃尚未检查的桥接节点。

以下概率性行为针对普通 HGraph 搜索循环。

当搜索带有 filter 时，HGraph 在图遍历过程中需要频繁调用 Filter::CheckValid() 来验证每个候选点是否有效。这个检查可能很耗时（特别是复杂过滤逻辑）。skip_ratio 和 skip_strategy 提供了一种概率性优化：通过跳过部分 filter 检查来加速搜索，但可能降低召回率。

#### 工作原理

这是一个概率性优化策略：我们事先不知道哪些点是有效的，因此按概率决定是否访问每个点。

- skip_ratio（默认 0.2）：控制跳过 filter 检查的激进程度。skip_ratio=0.2 表示跳过 20% 的无效点，只检查 80% 的无效点。值越大，跳过的越多，速度越快，但召回率可能越低。
- skip_strategy（默认 "deterministic_accumulative"）：决定如何分配跳过：
  - "random"：随机跳过。每个点被访问的概率为 `visit_ratio = valid_ratio + (1 - valid_ratio) * (1 - skip_ratio)`，大约跳过 `skip_ratio` 比例的无效点。
  - "deterministic_accumulative"：确定性累积跳过。按固定间隔做出访问决策，使长期访问比例趋近于目标 `visit_ratio`，相比 random 策略方差更小。

具体公式：
- 设 valid_ratio 为 filter 的全局有效率（来自 Filter::ValidRatio()）
- 每个点被访问的概率 = valid_ratio + (1 - valid_ratio) * (1 - skip_ratio)
- 如果 Filter::ValidRatio() 估计准确，期望跳过约 skip_ratio 比例的无效候选检查

#### 使用示例

```cpp
// 保守设置：跳过 10% 的无效候选检查，适合召回率要求高、延迟不那么关键的场景
auto params = R"({"hgraph": {"ef_search": 200, "skip_ratio": 0.1}})";
auto result = index->KnnSearch(query, topk, params, my_filter).value();

// 使用随机策略
auto params = R"({"hgraph": {"ef_search": 200, "skip_ratio": 0.2, "skip_strategy": "random"}})";
auto result = index->KnnSearch(query, topk, params, my_filter).value();

// 激进跳过：跳过 50% 的无效候选检查，以更低延迟为目标
auto params = R"({"hgraph": {"ef_search": 200, "skip_ratio": 0.5}})";
auto result = index->KnnSearch(query, topk, params, my_filter).value();
```

#### 取值建议

- 默认 0.2：适合大多数场景，在性能和召回率之间取得平衡。
- 0.1 或更低：保守设置，适合对召回率要求高、延迟不那么关键、可接受召回率下降的场景（如实时推荐系统）。
- 0.5 或更高：激进跳过，适合对延迟敏感、可接受召回率下降的场景。
- 0.0：不跳过任何点，等同于关闭此优化（所有点都会被检查）。

注意事项：
- 仅在带 filter 的搜索中生效。无 filter 时这些参数会被忽略。
- 如果 Filter::ValidRatio() 估计准确，性能优化效果更好。
- 与 brute_force_threshold 可同时使用：当 filter 非常严格（ValidRatio 很小）时，brute_force_threshold 会触发暴搜回退；否则使用图遍历 + skip 优化。

## 何时选择 HGraph

- 维度大约在 64–4096 的稠密 float 向量。
- 对延迟敏感且要求高召回的场景。
- 需要增量插入（可选通过 `support_force_remove` 打开物理删除）的混合负载。
- 内存受限环境，可用 `sq8` / `sq4_uniform` / `pq` 压缩，再配合 `use_reorder` 弥补召回。

对于 Source ID 稳定的每日构建或快照构建，参见
[HGraph 构建缓存](../advanced/build_cache.md)。其中说明了 `Dataset::SourceID`、
`ExportCache`/`ImportCache`、`persist_source_id` 与缓存命中率诊断。

如果你的业务偏向粗粒度分桶（每次查询只扫部分桶）或严重受 SSD I/O 制约，建议先对比
[IVF](ivf.md) 再决定是否选择 HGraph。

## FGIM 合并（显式启用）

在目标 HGraph 参数中设置 `merge_strategy: "fgim"`，即可通过现有
`Index::Merge(vector<MergeUnit>)` 接口使用 FGIM。默认策略仍为 `"odescent"`。
`fgim_refinement_iterations` 为非负整数，默认 4；设置为 0 时不执行 refinement。
单独设置此参数仍使用默认的 `odescent` 策略；为其他策略提供此参数时，VSAG 会输出警告。
持久 k-NNG 的度数上限 k 使用目标索引的 `max_degree`；CrossQuery 的 top-k
和搜索宽度均为 `ceil(k / (源图数量 - 1))`。

非空目标索引作为第一张源图，总共至少需要两张非空源图。源图须正常完成 Build，
使用同维度 float32/L2/FP32 存储，且合并期间不得并发修改。
第一版拒绝删除、重复向量跟踪/去重存储、conjugate graph、MCI、属性、
extra information 和持久 source ID。请显式设置 `support_duplicate: false`
及 `deduplicate_storage: false`。

目标已有标签保持不变。每个 MergeUnit 回调仅对 external label 执行一次；
空回调表示保持原标签。回调返回 false（过滤节点）或最终标签发生冲突时，
会在修改目标数据前拒绝合并。源索引不会被修改。

FGIM 依次构建 initial k-NNG、refinement、bottom 邻居选择及反向连接，
再复用 HGraph 原有插入能力重建上层，不拼接旧上层。
性能和召回率取决于数据与度数/迭代参数；此选项不保证加速比或全图连通。
发布阶段发生内存分配或存储异常时，不提供事务回滚保证。

FGIM 的迭代次数是工作预算，不保证达到收敛。Refinement 和 reconstruction
各需要一个大小约为 `N * dimension * sizeof(float)` 字节的 FP32 向量工作缓冲；
两个缓冲按阶段释放，总峰值还包括源索引和中间邻接表。目的图必须可写，
只读的 `reader_io` 图存储会在修改目的数据前被拒绝。合并持有目的图结构锁期间，
目的图查询通常会等待；扩容前后释放锁的间隙中，读者仍可访问原来已发布的有效索引。

### PiPNN reservoir 缓存

`graph_type: "pipnn"` 可通过同一缓存 API 导出和导入带版本的 reservoir。
通过 Source ID 和原始 FP32 内容指纹识别可复用行；不兼容、旧版快照以及重复组图走冷构建。
Pyramid 按层级名称和节点路径隔离缓存。生命周期、兼容性、内存开销、近似质量和诊断字段见
[PiPNN reservoir 缓存](../advanced/build_cache.md#pipnn-reservoir-缓存)。

## 相关文档

- [创建索引](../guide/create_index.md)
- [图索引增强](../advanced/enhance_graph.md)
- [优化器](../advanced/optimizer.md)
- [序列化格式](../advanced/serialization.md)

## 实验性自适应剪枝

完整规则、几何示例与相关研究见[自适应剪枝算法文档](adaptive_pruning.md)。

参数平铺在 `index_param` 下，`adaptive_pruning` 是布尔开关；旧实验版嵌套对象和已删除的 `fill_rejected` 参数会报错。使用旧实验格式的索引需重新构建。

`index_param.adaptive_pruning` 为 NSW **底层新节点正向选边**启用多轮 L2 剪枝，默认关闭。
普通 `Build`、并行插入、`Add` 以及 NSW 优化构建（包括 RaBitQ split/fused）共用该选择器。
设置 `adaptive_pruning_apply_to_reverse: true` 后，底层已满的反向邻居表也使用自适应剪枝。
邻居表未满时仍直接追加新节点；已满时以被更新的旧节点为中心，将旧邻居与新节点合并为候选，
在原有节点锁内使用相同的 alpha 和步长策略完成选边和写回。
上层和更新/细化仍使用固定 alpha。启用时仍拒绝 ODescent、导入缓存后的构建、IP/cosine
以及 `adaptive_pruning_apply_to_upper: true`。

将以下字段放在 `index_param` 内。这是 GIST 参考实验配置，不按维度自动设置，也不代表已验证性能收益：

```json
{
    "alpha": 1.06,
    "graph_type": "nsw",
    "adaptive_pruning": true,
    "adaptive_pruning_adjust_step": 0.06,
    "adaptive_pruning_apply_to_reverse": false,
    "adaptive_pruning_apply_to_upper": false
}
```

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `adaptive_pruning` | `false` | 启用自适应选择器 |
| `adaptive_pruning_adjust_step` | `0.06` | alpha 调整步长 δ |
| `adaptive_pruning_apply_to_reverse` | `false` | 对已满的底层反向邻居表启用自适应剪枝；需同时 `adaptive_pruning: true` |
| `adaptive_pruning_apply_to_upper` | `false` | 预留；启用时不支持 `true` |

基准值沿用已有 `alpha`。启用时要求 alpha 和 δ 有限，δ 非负，`alpha - 2*δ > 0`，
且 `alpha + 3*δ` 有限。距离来自原有建图距离提供器，必须为有限、非负的 L2 值；
此开关不改变建图量化器。

候选按 `(距离, 内部 ID)` 排序、去重并删除自环。若已选 s 满足
`alpha * d(s,c) < d(center,c)`，则拒绝候选 c。第一轮接受数达到图的实际最大度 K 时停止，保留未扫描尾部。

- 接受集合 A 不满 K：保留 A，以 `alpha + k*δ` 重扫拒绝集合。
  `K/|A| > 3` 取 k=3，`1.5 < K/|A| <= 3` 取 k=2，其余取 k=1。
  不追加仍被拒绝的候选，允许邻接表不足 K。
- A 达到 K：清空 A，以 `alpha - k*δ` 重扫完整排序候选（含原尾部）。
  以第一轮拒绝集合 B 计算：`|B|/K >= 5` 取 k=0，`2.5 <= |B|/K < 5` 取 k=1，其余取 k=2。
  若仍不满 K，以基准 alpha 重扫新的拒绝集合；此分支不无条件补边。
- δ=0：只执行一次基准扫描，不补边。关闭功能时保留 legacy 的全部规则，
  包括候选不足 K 时直接返回的短路，因此两者不等价。

临时数据和可选统计仅属于单次调用；不增加全局计数或修改图锁协议。
序列化保存该配置。加载时 adaptive_pruning 必须相同；启用时还要求 alpha、步长和作用范围一致，
否则兼容性检查失败。没有该字段的旧索引按关闭处理。
