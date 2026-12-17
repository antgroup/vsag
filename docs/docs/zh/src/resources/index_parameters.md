# 索引参数

本页汇总 VSAG 各索引类型的常用参数。完整枚举请参考源码：

- 构建参数键：`src/constants.cpp`
- 公开常量：`include/vsag/constants.h`
- 每个索引的示例：`examples/cpp/*_index_*.cpp`（例如 `103_index_hgraph.cpp`）

## 通用参数

所有索引在构建时都接受以下顶层字段。其中 `dtype`、`metric_type` 必填，`repr` 可选。
非稀疏数据必须提供 `dim`；`dtype: "sparse"` 省略 `dim` 时默认使用 `4096`：

| 字段 | 取值 | 说明 |
|------|------|------|
| `dim` | 正整数 | 向量维度，构建后不可更改 |
| `dtype` | `float32` / `fp16` / `bf16` / `int8` / `sparse` / `binary` | 标量值类型；`sparse` 为稀疏索引兼容取值；`binary` 表示按位打包的二进制向量，`dim` 为 bit 数（见[二进制向量](../guide/binary_vectors.md)） |
| `repr` | `dense` / `sparse` / `multi_vector` | 可选的数据布局；省略时，`dtype: "sparse"` 推断为 `sparse`，其他类型推断为 `dense` |
| `metric_type` | `l2` / `ip` / `cosine` / `hamming` | 距离度量；`hamming` 与 `dtype: binary` 必须同时使用 |

`dtype` 与 `repr` 描述不同维度：前者是标量编码，后者是记录布局。显式设置 `repr` 时，
`dtype: "sparse"` 要求 `repr: "sparse"`。受支持的多向量索引使用
`repr: "multi_vector"`，并配合 `float32` 等标量 `dtype`。

## HGraph

HGraph 的构建参数使用通用的 `index_param` 键（参见 `examples/cpp/103_index_hgraph.cpp`）；
`hgraph` 键则保留给搜索期参数。

```json
{
    "dim": 128,
    "dtype": "float32",
    "metric_type": "l2",
    "index_param": {
        "base_quantization_type": "fp32",
        "max_degree": 32,
        "ef_construction": 400
    }
}
```

| 字段 | 典型值 | 说明 |
|------|-------|------|
| `adaptive_pruning` | `false` | 实验性 NSW 底层正向/反向 L2 剪枝；详见 [HGraph](../indexes/hgraph.md#实验性自适应剪枝) |
| `max_degree` | 16~48 | 每节点最大出边数 |
| `mci_clique_retirement_interval` | `0`（关闭） | 非负整数。设为 `1` 时，每次单条 Add 后检查并整团淘汰冗余团。设为更大的值时，单条 Add 使物理行数达到该间隔的整数倍才全量检查。详见 [MCI 维护指南](../advanced/hgraph_mci_companion.md)。 |
| `ef_construction` | 200~500 | 构建阶段候选集大小，越大召回越高、构建越慢 |
| `alpha` | `1.0` | 最终 robust pruning 的系数；PiPNN 要求有限且不小于 `1.0` |
| `base_quantization_type` | `fp32` / `fp16` / `bf16` / `sq8` / `sq8_local` / `sq4_local` / `sq4` / `pq` / `rabitq` / `saq` / `tq` | 主存储的量化策略；具体行为及各索引限制见[量化章节](../quantization/) |
| `use_reverse_edges` | `false` | 跟踪入边，实现 O(1) 反向邻居查找；边存储约翻倍，且压缩图存储不支持 |
| `label_remap_type` | `pg` | label map 实现：默认 `pg`，或 `robin` |
| `reorder_source` | `precise` | 从 `precise` 存储或直接从 `base` 重排；RaBitQ x+y split（包括 `tq_chain="mrle, rabitq"`）会自动选择 `base` |
| `persist_source_id` | `false` | 序列化 HGraph 时保留 Source ID 元数据；适用于恢复索引后继续导出构建缓存 |
| `use_conjugate_graph` | `false` | 启用 HGraph 反馈/预训练并持久化辅助共轭图 |
| `mrle_dim` | `0` | MRLE 输出维度，范围 `[0, dim]`；`0` 表示输入维度 |
| `fast_encode_rabitq` | `true` | 使用多 bit RaBitQ 快速编码；设为 `false` 恢复精确编码器 |
| `fast_encode_rabitq_rounds` | `6` | 快速编码器微调轮数，范围 `[1, 32]` |

HGraph float32 L2/IP/cosine 的 `base_quantization_type` 和 `precise_quantization_type` 均可选择 `sq8_local` 或 `sq4_local`（后者需要 `use_reorder: true`）。内存、持久化及限制见[local SQ4/SQ8](../quantization/sq.md)。

### SAQ 基础量化参数

当 `base_quantization_type` 为 `saq` 时，HGraph、IVF 和 Pyramid 接受下列参数。它们属于
构建期模型状态，因此加载或合并兼容索引状态时必须保持一致。

| 字段 | 类型 | 默认值 | 有效取值 | 说明 |
|------|------|--------|----------|------|
| `saq_avg_bits` | float | `4.0` | `[1, 8]` | 每个输入维度的平均 payload 目标。完整记录预留与等长 multi-bit RaBitQ 相同的 12 字节额度；SAQ 的每段 8 字节元数据和字节对齐位平面均在该固定记录预算内计费。 |
| `saq_segment_count` | 无符号整数 | `0` | `0` 或可行的正整数 | `0` 表示联合学习段数、64 维对齐边界和位宽；正数表示固定均匀分配的对齐边界并学习各段位宽。维度或记录预算无法容纳请求时训练失败。 |
| `saq_random_rotation` | 布尔值 | `true` | `true` / `false` | 在每段内应用确定性、可持久化的正交旋转。 |

记录布局、度量语义、持久化方式和完整 HGraph 示例见 [SAQ 指南](../quantization/saq.md)。

### PiPNN 构建参数

当 `graph_type` 为 `pipnn` 时，HGraph 和 Pyramid 还会从 `index_param` 接受以下构建参数，
两者使用相同的默认值和校验规则：

| 字段 | 默认值 | 说明 |
|------|--------|------|
| `pipnn_max_leaf_size` | `1024` | 分区叶子的最大点数，范围 `[2, 2147483647]` |
| `pipnn_min_leaf_size` | `64` | 合并过小叶子时的目标规模，必须为正数且不超过 `pipnn_max_leaf_size` |
| `pipnn_leader_sample_rate` | `0.005` | leader 采样比率，范围 `(0, 1]`；每个分区使用 `2` 到 `1000` 个 leader，且不超过分区点数 |
| `pipnn_fanout` | `[10, 2]` | 连续分区层级的正数最近 leader fanout；更深层使用 `1` |
| `pipnn_leaf_neighbor_count` | `5` | 每个点在每个叶子中贡献的最近候选数，必须为正数；过小叶子至少使用 `4` |
| `pipnn_hash_plane_count` | `12` | 方向 hash 位数，范围 `[1, 15]`，且 `max_degree <= 2^pipnn_hash_plane_count` |
| `pipnn_reservoir_size` | `64` | 最终剪枝前每个点的候选容量，必须为正数；实际容量为 `max(value, max_degree)` 且不能超过 `65535` |
| `pipnn_build_quantization_type` | `"fp32"` | CPU PiPNN 初始 `Build` 默认使用无损路径。`"sq8_local"` 按向量做非对称 8-bit 量化。`"rabitq"` 复用 RaBitQ 8 位标量码构图，最后拆分为过滤码和补码。开启 `rabitq_fused_datacell=true` 时使用簇内残差码，并校正跨簇 L2 和 IP 距离。可设 `rabitq_fused_train_type="e_means"` 训练质心。要求 `fast_encode_rabitq=true`，不支持 PCA 降维、TQ 或存储槽去重。两种量化构图均要求 `dim <= 65535`，且不能开启 `pipnn_incremental_add`。 |

现有的 `alpha` 字段控制 PiPNN 的最终 robust pruning。`ef_construction` 只调节 NSW，
对 PiPNN 不生效。

HGraph 还支持实验性的 L2 参数 `pipnn_adaptive_pruning`（默认 `false`）和 `pipnn_adaptive_pruning_adjust_step`（默认 `0.06`），在首次 `Build` 时逐点调整最终剪枝阈值。详情见 [HGraph 动态 PiPNN 剪枝](../indexes/hgraph.md)。Pyramid 也公开了这两个选项，见其[构建参数表](../indexes/pyramid.md#构建参数)。

搜索时：

```json
{"hgraph": {"ef_search": 100}}
```

`ef_search` 接受任意正的有符号 64 位整数，不再存在与 `topk` 相关的上限。非常大的取值会
明显增加延迟和搜索前沿占用的内存。
`use_conjugate_graph_search` 为布尔值（默认 `true`）；当构建时设置
`use_conjugate_graph: true` 后，它控制是否使用已学习的共轭边。

`hgraph` 搜索参数还接受 `brute_force_threshold`（`[0.0, 1.0]` 区间的 float，
默认 `0.0`）。当取值 `> 0` 且当前请求的 filter 的 `ValidRatio()` 不超过该
阈值时，HGraph 会跳过图遍历，直接在通过过滤的 id 上做精确暴扫。详见
[HGraph 索引文档](../indexes/hgraph.md#高选择性过滤下的暴搜回退brute_force_threshold)。

## LazyHGraph

LazyHGraph 的构建参数可以放在顶层 `lazy_hgraph` 对象中（推荐，语义更清晰），也可以放在
通用的 `index_param` 对象中。`hgraph` 子对象会转交给转换后的内部 HGraph。

```json
{
    "dim": 128,
    "dtype": "float32",
    "metric_type": "l2",
    "lazy_hgraph": {
        "transition_threshold": 1000,
        "hgraph": {
            "base_quantization_type": "sq8",
            "max_degree": 26,
            "ef_construction": 100
        }
    }
}
```

| 字段 | 典型值 | 说明 |
|------|-------|------|
| `transition_threshold` | `1000` 或按业务规模设置 | 从精确 flat 搜索转换到 HGraph 的正整数向量数量阈值 |
| `hgraph` | HGraph 构建对象 | graph 阶段的参数；见 [HGraph](../indexes/hgraph.md) |

LazyHGraph 只支持 `dtype: "float32"`。搜索参数使用 `hgraph` 对象，例如
`{"hgraph": {"ef_search": 100}}`。详见 [LazyHGraph 索引文档](../indexes/lazy_hgraph.md)。

`hgraph` 搜索参数还接受以下 filter 相关参数：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `skip_ratio` | float | `0.2` | 控制带 filter 搜索时跳过候选检查的比例，取值范围为 `[0.0, 1.0]`。值越大，跳过越激进，搜索越快但可能影响召回。 |
| `skip_strategy` | string | `"deterministic_accumulative"` | 跳过策略。支持 `"random"` 和 `"deterministic_accumulative"`。 |

## IVF

```json
{
    "ivf": {
        "buckets_count": 4096,
        "base_quantization_type": "sq8"
    }
}
```

完整构建参数表见 [IVF 索引页](../indexes/ivf.md)。

## Brute Force

```json
{"brute_force": {}}
```

量化、IO 和线程池参数均可在 `index_param` 下配置，
完整参数表见 [BruteForce 索引页](../indexes/brute_force.md)。

## Pyramid

启用融合 RaBitQ 时，设置 `rabitq_fused_datacell=true` 和 `rabitq_fused_layout="external_supplement"`。`rabitq_fused_train_type` 可选 `kmeans`（默认）或 `e_means`。完整的 3+5 配置和磁盘补码加载参数见 [Pyramid fused split](../indexes/pyramid.md#pyramid-fused-split)。

`adaptive_pruning` 默认值为 `false`。实验性 NSW 底图正向/反向 L2 剪枝配置见 [Pyramid](../indexes/pyramid.md#实验性-nsw-自适应剪枝)。

Pyramid 构建参数同样放在 `index_param` 下：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 24,
        "ef_construction": 300,
        "store_paths": true
    }
}
```

`graph_type: "pipnn"` 可调节的项见上文 [PiPNN 构建参数](#pipnn-构建参数)。

`store_paths` 是 Pyramid 顶层构建参数，默认值为 `false`。需要通过
`GetDataByIdsWithFlag` 和 `DATA_FLAG_PATH` 返回默认或命名 hierarchy 的原始路径时应启用它；路径完整性与持久化语义见
[Pyramid 参数表](../indexes/pyramid.md#构建参数)。

MRLE 与 split RaBitQ 组合使用 `base_quantization_type: "tq"`、
`tq_chain: "mrle, rabitq"`、`mrle_dim`，以及
`rabitq_bits_per_dim_base`/`rabitq_bits_per_dim_precise`。该配置会从 split base codes 精排，且 **不** 保留原始 FP32 向量：Pyramid 只在变换量化器需要 raw 向量
**且** 不是「MRLE + RaBitQ split」这一组合时才自动打开 `store_raw_vector`（`RequiresRawVectorForTransformQuantizer`
为真而 `RequiresRawVectorForMRLERaBitQSplit` 为假）。HGraph 在该组合下则会自动打开。完整配置及存储/召回权衡见
[Pyramid 页面](../indexes/pyramid.md)。

## SINDI（稀疏向量）

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 1024,
    "index_param": {
        "term_id_limit": 30000,
        "doc_prune_ratio": 0.1
    }
}
```

`use_quantization`、不可变构建与 `n_candidate` 等搜索参数见
[SINDI 页面](../indexes/sindi.md)。

## SINDI_V2（稀疏向量）

SINDI_V2 兼容 SINDI 的全部功能，并支持内存与磁盘 I/O。

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 1024,
    "index_param": {
        "term_id_limit": 30000,
        "use_reorder": true,
        "term_io": {
            "type": "async_io",
            "file_path": "/path/to/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "async_io",
            "file_path": "/path/to/sindi_v2.rerank"
        }
    }
}
```

构建参数及 `n_candidate`、`filter_callback_limit` 等检索参数详见
[SINDI_V2 页面](../indexes/sindi_v2.md)。

## SIMQ（多向量检索）

SIMQ 要求顶层 `dim > 0`、`dtype: "float32"`（常规模式也支持 `"float16"`）、`metric_type: "ip"`；
可用 `repr: "multi_vector"` 显式描述布局。全部 20 个公开构建字段位于 `index_param`：
`base_io_type`、`base_file_path`、`base_enable_read_cache`、`base_cache_total_size`、
`quantization_type`、`rerank_quantization_type`、`rabitq_bits_per_dim_base`、`rabitq_bits_per_dim_precise`、
`rabitq_bits_per_dim_query`、`build_thread_count`、`enable_build_centroid_updates`、
`init_cluster_ratio`、`max_cluster_size`、
`split_start_idx`、`random_seed`、`coarse_k`、`rerank_k`、`split_delay_seconds`、
`support_duplicate`、`deduplicate_storage`。

KNN 和范围搜索均接受 `simq.coarse_k`、`simq.rerank_k`（省略或非正值回退构建默认值）
以及软预算 `simq.timeout_ms`。拆分精排（`rabitq_split`）要求 FP32 输入及粗排量化，仅支持静态 Build；
过滤与补充位宽均为 1–7，且总和不超过 8，查询位宽仅支持 32（默认值）。
`rabitq_split_3_5` 为固定 3+5 的旧版别名。`simq.rabitq_pruning` 仅影响 KNN，默认 `true`（概率性剪枝），
设为 `false` 时完整精排所有保留候选。启用剪枝的分离编码 KNN 可设置 `simq.adaptive_rerank: true`（默认 `false`）跳过 `rerank_k` 截断。
根级有限 `threshold` 仅限制 KNN 最终距离；范围搜索使用
`radius`。共享的 `parallelism`、`factor`、`enable_reorder` 可在 `simq` 内解析但不生效，
不能关闭 MaxSim 精排。默认值、约束、存储/量化限制及输入 dtype 与存储格式的区别，
详见 [SIMQ 参数表](../indexes/simq.md)。

## 运行期参数

除构建参数外，`Index::Tune` 与 `SearchParam` 可在运行时调整 `ef_search`、`nprobe` 等参数。参考
[优化器](../advanced/optimizer.md) 与各 `examples/cpp/3xx_feature_*.cpp` 示例。
