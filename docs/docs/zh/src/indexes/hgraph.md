# HGraph

HGraph 是 VSAG 的旗舰 **图索引**。它构建的是多层近邻图，
提供了丰富的量化方案、统一的构建参数 schema（`index_param`），并原生支持精排（reorder）、
增量更新、删除、以及基于 ELP 的运行时自动调优。

对于大多数稠密向量场景（文本 / 图像 / 多模态 embedding，维度 64–4096，规模从数千到数亿），
HGraph 都是推荐的默认索引。

- 源码：`src/algorithm/hgraph.{h,cpp}`
- 示例：[`examples/cpp/103_index_hgraph.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/103_index_hgraph.cpp)

## 工作原理

1. **构图。** 向量被组织成层级近邻图：上层作为导航入口，底层连接每个数据点到在
   `max_degree` 预算内的最近邻。构图算法可以是 NSW 风格插入（`graph_type: "nsw"`，默认）、
   ODescent（`graph_type: "odescent"`）或 PiPNN（`graph_type: "pipnn"`）。
2. **量化。** 底层存储使用可配置的量化器进行压缩（`base_quantization_type` —
   `fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`、`tq`）。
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

构建参数放在 `index_param` 下。下表列出最常用的配置项；完整列表请见
[索引参数](../resources/index_parameters.md)。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `base_quantization_type` | string | —（必填） | `fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`、`tq` —— 各量化器细节见[量化章节](../quantization/README.md) |
| `max_degree` | int | `64` | 图节点最大出度 |
| `ef_construction` | int | `400` | 构建阶段的候选集大小（越大召回越高，构建越慢） |
| `alpha` | float | `1.0` | 最终 robust pruning 的系数；PiPNN 要求有限且不小于 `1.0` |
| `graph_type` | string | `"nsw"` | 构图算法：`nsw`、`odescent` 或 `pipnn` |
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
| `pipnn_build_quantization_type` | string | `"fp32"` | CPU PiPNN 批量构图阶段使用的内部精度：`"fp32"`（默认无损）或 `"sq8_local"`（显式开启逐向量非对称 8-bit 量化与多指令集 SIMD 加速，要求 `dim <= 65535`，仅影响初始 `Build`） |
| `use_reorder` | bool | `false` | 是否额外保留一份高精度副本用于精排 |
| `precise_quantization_type` | string | `"fp32"` | 精排使用的量化类型（仅在 `use_reorder: true` 时生效） |
| `rabitq_split_cluster_count` | int | `1` | Split 设为 `16` 可启用多中心，要求 float32、L2 且无 PCA 降维。 |
| `base_pq_dim` | int | `1` | PQ 子空间数（`pq` / `pqfs` 时必填） |
| `build_thread_count` | int | `100` | 构建阶段并发线程数 |
| `support_duplicate` | bool | `false` | 合并重复向量的图节点，并保留各自的标签 |
| `deduplicate_storage` | bool | `false` | 让重复向量共享存储；需同时设置 `support_duplicate: true` |
| `duplicate_distance_threshold` | float | `0.0` | 重复判定距离阈值。大于 `0` 时按最近候选的距离判重；等于 `0` 时先比较最近候选的编码，不匹配则继续检查构建搜索返回的其余候选，直到找到匹配 |
| `support_remove` | bool | `false` | 是否启用 mark-remove 恢复路径所需的图删除追踪元数据 |
| `support_force_remove` | bool | `false` | 是否启用 `RemoveMode::FORCE_REMOVE` 及其额外同步。物理删除要求使用 flat 图存储，且未启用属性过滤或重复向量分组。 |
| `store_raw_vector` | bool | `false` | 除量化副本外再保留原始向量（`cosine` 场景有用） |
| `use_elp_optimizer` | bool | `false` | 构建完成后自动调优检索参数 |
| `base_io_type` / `precise_io_type` | string | `"block_memory_io"` | 存储后端（`memory_io`、`block_memory_io`、`buffer_io`、`async_io`、`mmap_io`） |
| `base_file_path` / `precise_file_path` | string | — | 磁盘后端时的文件路径（使用 `mmap_io` / `async_io` / `buffer_io` 时必填） |
| `hgraph_init_capacity` | int | `100` | 初始容量提示（不会限制最终规模） |

设置 `graph_storage_type: "compressed"`、`use_attribute_filter: true` 或
`support_duplicate: true` 时，请使用 `MARK_REMOVE`。压缩图不支持将尾部向量移到被删除的槽位。
使用 flat 图时，即使设置了 `deduplicate_storage: false`，搬移也可能破坏属性位图或重复向量分组。

启用 MCI 时，若同时设置上述任一选项和 `support_force_remove: true`，创建索引会失败。
未启用 MCI 且设置 `deduplicate_storage: false` 时，HGraph 仍接受这些组合，可重载并查询已有快照。
对这类索引调用 `FORCE_REMOVE` 时，只要请求中有一个标签存在（包括已软删除的标签），
操作就会在修改索引前返回 `UNSUPPORTED_INDEX_OPERATION`。如果所有标签都不存在，则返回零。

可选的 [MCI 挂件](../advanced/hgraph_mci_companion.md) 支持过滤搜索。
在 `index_param` 中设置 `mci_knng_source` 为 `hgraph`（默认）或 `odescent`，
即可选择候选图来源并启用挂件。

### PiPNN 构建边界

设置 `graph_type: "pipnn"` 可让初次全量 `Build` 使用
[PiPNN](https://arxiv.org/abs/2602.21247)。PiPNN 构建器接收 `dtype: "float32"`、
`metric_type: "l2"`、`"ip"` 或 `"cosine"` 的稠密向量输入，从原始构建向量生成底层图，并复用
HGraph 现有的路由层、向量存储、搜索、过滤、精排、增量 `Add`、删除和序列化路径。持久化底层
存储可以使用 `sq8` 等受支持的量化器，包括 RaBitQ 配合 SQ8 精排。PiPNN 支持通过 `ExportCache`/`ImportCache`（配合 `source_id`）进行构建缓存复用；启用重复向量分组（`support_duplicate` / `duplicate_distance_threshold`）时不启用该缓存。
上表的 `pipnn_*` 参数用于调节该构建器，`ef_construction` 不生效；
现有的 `alpha` 参数控制 PiPNN 的最终 robust pruning。

PiPNN 剪枝后，HGraph 检查底图中各代表点是否能沿有向边互相到达。若有多个强连通分量，
就在出度上限内补充跨分量边，必要时替换已有边。复用构建缓存时也执行检查。
这一步增加一次图遍历和与点数成正比的临时空间。它保证建图完成时的可达性，
有限的 `ef_search` 仍会限制召回。已有快照需重建才能获得这些连接。

`build_thread_count` 会并行化向量预处理、分区、候选边生成和最终剪枝。性能测试时应固定
`OPENBLAS_NUM_THREADS=1`，避免 BLAS 线程影响构建线程扩展性。可复现配置
`tools/eval/pipnn_parallel.yaml` 会在 SIFT1M 上以相同 Recall@10 目标比较 NSW、ODescent 和
PiPNN，并通过查询验证每一份生成的图。

Pyramid 索引同样支持通过 `graph_type: "pipnn"` 使用 PiPNN 构建。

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

两轮剪枝都从输入向量重新计算平方 L2，初始 α 为 0.9，τ 为 0.02。正向剪枝以 0.05 为步长增大 α，目标邻居数为 35 和最大度中的较小值。反向插边遇到满度行时，以 0.1 为步长重新剪枝，目标为 `max_degree`。两轮使用相同的平方 L2 判定。满度行重剪枝后只写回选中的邻居，空出的槽位可用于后续反向边。只有正向图中的边会产生反向插边请求，构图器按目标点分组并按源点局部 ID 顺序处理，保证线程调度不影响最终结果。该模式使用独立的 α 调整规则，需关闭 `pipnn_adaptive_pruning`。

### 实验性 PiPNN 动态 alpha

在 `index_param` 中设置 `pipnn_adaptive_pruning: true`，将 [PR #2933](https://github.com/antgroup/vsag/pull/2933) 的逐点计数反馈规则用于 PiPNN 最终 reservoir 剪枝。此实验功能默认关闭，仅支持 L2 和初始批量 `Build`；分区、leaf 内候选、relative hash、reservoir 内容、后续增量 `Add` 及 ODescent 路由层构建保持原有行为。

设目标度数为 K，首轮按配置的 alpha 扫描原有有序 reservoir，得到接受集合 A 和已扫描的拒绝集合 B；未扫描尾部不计入 B。步长非零时，若 `0 < |A| < K`，保留 A，根据 `K/|A| <= 1.5`、`(1.5, 3]`、`> 3` 分别将 alpha 增加 1、2、3 个步长，重扫 B。若 `|A| = K`，根据 `|B|/K < 2.5`、`[2.5, 5)`、`>= 5` 分别将 alpha 减少 2、1、0 个步长，清空 A 并重扫完整原候选列表（包括首轮未扫描尾部）。收紧后若不足 K，保留当前接受项，按原 alpha 重扫收紧阶段新产生的拒绝集合。不会无条件补入被拒绝的邻居。

拒绝条件仍为 `alpha * d(已选邻居, 候选) < d(源点, 候选)`。保留 PiPNN 的 BF16 源点距离缓存、FP32 两点平方 L2 计算和 `(距离, 源点 ID 差, ID)` 排序。PiPNN 原算法已对较短 reservoir 剪枝，因此零步长会复现其原单轮邻接结果。贪心选择和度数上限意味着 Recall 不一定随 alpha 单调增加。

策略和步长会序列化；加载已启用的索引要求策略、基础 alpha、步长一致，旧参数缺失字段按关闭处理。关闭时保留原有行为。该功能属于实验性质，需对比构建开销和匹配召回率时的查询吞吐。

### 向量存储去重

同时设置 `support_duplicate: true` 和 `deduplicate_storage: true` 后，重复向量会共享
同一个物理编码槽位，但仍保留各自的标签。该选项支持使用 `graph_type: "nsw"` 或 `"pipnn"` 的
稠密向量 HGraph 索引；独立的 HNSW 索引以及 `graph_type: "odescent"` 均不支持。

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

启用存储去重时，初次 `Add` 使用临时构图编码，期间不会与其他 `Add` 重叠。
后续 `Add` 批次可以并发执行；`UpdateVector` 在检查和更新存储时，与去重 `Add` 的探测及发布互斥。
单个批次内仍可并行执行。并发搜索会跳过尚未发布编码槽位的逻辑 ID。 启用存储去重的初次 PiPNN `Add` 期间，外部搜索先返回空结果，待构建完成后再可见（包括已启用的 MCI 伴随索引）。
MCI 构建阶段的内部候选查询可以读取已完成的图和编码。保留内部 ID 之前的失败支持正常重试；
若失败时已保留 ID，则需要重新创建索引，未完成的存储保持隐藏，后续 `Add` 或 `UpdateVector` 会返回错误。

当前序列化格式和 streaming serialization 均受支持。

### PiPNN 构建缓存（Build Cache）

使用 `graph_type: "pipnn"`、FP32 输入以及唯一非空 `SourceID` 时，可通过 `ExportCache()` 与
`ImportCache()` 在高重合度重建（至少 80% 行可复用）场景下复用 PiPNN 候选池与终图边，重合度不足
或策略变化时自动回退到冷构建。`GetStats()` 会输出 `pipnn_build` 各阶段耗时与复用统计，
`GetMemoryUsageDetail()` 会报告 `"pipnn_build_cache"`。启用 `pipnn_cng_reverse: true` 时，
缓存仅保存候选池并在热重建时重新执行 Alpha-CNG 正向剪枝与反向插边。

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
| `ef_search` | int | —（必填） | 搜索前沿候选集的大小，越大召回越高、查询越慢。 |
| `hops_limit` | int | 不限 | beam search 在返回当前前沿前允许的最大跳数。 |
| `skip_ratio` | float | `0.2` | 过滤场景下的性能调优参数。控制跳过无效点的比例，取值范围 `[0.0, 1.0]`。`skip_ratio=0.2` 表示跳过 20% 的无效点，只检查 80% 的无效点。值越大性能越好但召回率可能越低。[PathSeer](#pathseer) 会忽略该设置。详见下文[过滤跳过策略](#过滤跳过策略skip_ratio-与-skip_strategy)。 |
| `skip_strategy` | string | `"deterministic_accumulative"` | 过滤跳过的策略。[PathSeer](#pathseer) 会忽略该设置。可选值：`"random"`（随机跳过）或 `"deterministic_accumulative"`（确定性累积跳过）。详见下文[过滤跳过策略](#过滤跳过策略skip_ratio-与-skip_strategy)。 |
| `max_duplicates_per_group` | int | `-1` | 在 `support_duplicate=true` 时，限制普通、并行和迭代式 KNN 图搜索中每组额外展开的成员数。`-1` 表示不限制；`0` 表示不展开；正数只计入通过过滤的成员，不含代表节点。不影响 RangeSearch 或暴搜回退。 |
| `brute_force_threshold` | float | `0.0` | 选择率感知的暴搜回退开关。当取值 `> 0` 且当前 filter 的 `ValidRatio()` 小于等于 `brute_force_threshold` 时，搜索会**完全跳过图遍历**，直接在通过过滤的 id 上用最佳精度的 flatten 编码做一次暴力扫描（细节见下一节）。取值范围 `[0.0, 1.0]`；默认 `0.0` 表示关闭，保持原有行为。 |
| `use_pathseer` | bool | `true` | 带过滤的单线程 KNN 查询满足条件时默认使用 [PathSeer](#pathseer)。设为 `false` 可关闭。 |
| `rabitq_one_bit_search` | bool | `false` | 启用 RaBitQ filter/lower-bound 路径；对 x+y split 索引会使用全部 x 个 filter bits，详见 [RaBitQ x+y Split](../quantization/rabitq_split.md)。 |
| `rabitq_error_rate` | float | 索引默认值 | 本次搜索使用的正数 lower-bound 误差倍率；调整它不需要重建 split 索引。 |

按相同精排编码分组时，大量重复向量可能在粗排阶段挤掉其他候选。开启精排后，
普通和并行 KNN 在主候选堆中每组最多额外保留 `k` 个通过过滤的成员。
各组其余成员共享一个同等容量的候选堆，让单独更新过的向量仍有机会进入精排。
若 `max_duplicates_per_group` 更小，仍按该设置执行。有返回数量上限的范围检索
按自身的上限保留每组成员，精排后再限制总数。迭代查询和按距离阈值分组的行为保持不变。

如果 Bitset KNN 查询期间标签发生变化，HGraph 会在返回前用位图和标签过滤条件
复核已复制的结果标签。并发改名可能减少返回数量。执行过滤回调时不持有改名锁。

```cpp
auto result = index->KnnSearch(
    query, topk, R"({"hgraph": {"ef_search": 200}})").value();
```

### 高选择性过滤下的暴搜回退（`brute_force_threshold`）

图搜索在大多数候选都能通过过滤时是最优策略——图遍历能很快进入查询邻域。但是当
过滤越来越严格（只有极少数向量能通过）时，beam 需要扩展非常多的节点才能凑够
`ef_search` 个**通过过滤的**候选，此时召回率会下降，延迟反而上升。在某个临界点，
对通过过滤的 id 做一次完整暴扫既更快又精确。

`brute_force_threshold` 允许 HGraph 在每次查询时自动按 filter 选择率做这个切换：

```cpp
// 当 filter 仅保留 ≤ 1% 的 id 时，自动改走暴力扫描。
auto params = R"({"hgraph": {"ef_search": 200, "brute_force_threshold": 0.01}})";
auto result = index->KnnSearch(query, topk, params, my_filter).value();
```

工作原理（实现位于 `src/algorithm/hgraph/hgraph_search.cpp`）：

- 当 `brute_force_threshold > 0.0` 且有效比例小于或等于该阈值时使用暴搜。
  无过滤条件时默认比例为 1，阈值为 1 时也可触发全量扫描。
- `Filter::ValidRatio()` 的准确性会直接影响是否切换 —— 这是用户提供的提示值。
  详见 [带过滤的搜索](../advanced/filtered_search.md) 中关于该方法的约定。
- 暴搜会遍历所有通过过滤的内部 id，并按 64 一批用当前最精确的 flatten 存储
  计算距离（顺序：若启用了 `store_raw_vector` 则用原始向量；否则若
  `use_reorder=true` 则用精排副本；否则用基础量化编码）。
- 暴搜跳过尚未完成的 Add 批次所预留的行。如果后启动的批次先完成，
  其已发布的行仍可参与本次扫描。
- 结果统计中的 `dist_cmp` 记录通过过滤并实际计算距离的候选数。每个候选只计一次。
  Top-k、半径与返回条数限制在计算距离后生效，所以即使范围搜索没有命中，
  `dist_cmp` 也可能大于零。暴搜跳过上层图导航，`hops` 为 0。
- 由于暴搜在有精排副本时本身就用了精确编码，**走暴搜分支的查询不会再做精排**。
- 该机制对 `KnnSearch`（非迭代器重载，也即 `SearchWithRequest` 与标准的
  `KnnSearch(query, k, params, filter)` 走的入口）和 `RangeSearch` 生效；对
  迭代器风格的 `KnnSearch(..., IteratorContext*&, ...)` **不生效**，因为一次
  扫描无法分页跨越多次迭代调用。

取值建议：

- 不带过滤或过滤通过率较高的场景，保持默认 `0.0`。
- 高选择性过滤（如 `ValidRatio` ≤ 0.05）下，`0.01–0.05` 是合理起点。再往上调
  实际上等于「只要带 filter 就走暴搜」。
- 暴搜的代价大致是 `O(N × dim)`，`N` 是索引内总向量数（与选择率无关，因为
  每个 id 都要走一次 `CheckValid`）。当原本需要把 `ef_search` 调到很大才能
  维持召回时，暴搜带来的收益最明显。

可运行示例：
[`322_feature_hgraph_brute_force_threshold.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/322_feature_hgraph_brute_force_threshold.cpp)。

### 极稀疏 Bitset 下的 KNN 结果

MCI 采样可能漏掉合法标签，图搜索也可能在访问这些标签前耗尽候选。标准 Bitset KNN
查询返回不足 `k` 条时，HGraph 会按完整过滤条件重新核对存活候选，最多返回 `k` 条。
已返回 `k` 条的查询保持原结果。

若使用内置稀疏位图且外部标签等于内部 ID，未屏蔽的 ID 数量在搜索预算内时可直接枚举。
标签重映射、自定义位图或候选列表过大时，可能需要检查全部内部 ID，只对通过过滤的向量
计算距离。`mci_hybrid_route` 保留初始路线，`bitset_knn_fallback` 表示是否触发复查，
`dist_cmp` 包含两阶段的实际打分次数。

该机制独立于 `brute_force_threshold`。范围查询、迭代查询、直接暴扫、设置了生效的
`hops_limit` 或重复组上限的查询以及已超时查询均跳过复查。若复查开始时有正在执行的
Add 操作，HGraph 会跳过整次复查，保留原搜索结果。若复查过程中超时，也保留原搜索结果。
Add 期间，混合遍历和 MCI 查询也会跳过 Bitset 种子采样，避免将预留行的标签传给过滤回调。

### PathSeer

带有效过滤条件的单线程 KNN 查询默认在底层图使用 [Weaviate 版 PathSeer][pathseer]。
已有 HGraph 索引无需重建。暴搜和 MCI 路由优先。无过滤查询、范围搜索、迭代式 KNN、
并行遍历、混合遍历以及启用 `support_duplicate=true` 的索引均保持原有行为。

实际使用 PathSeer 时，`GetStatistics()` 返回的 `mci_hybrid_route` 为 `"pathseer"`，
此时 `skip_ratio` 和 `skip_strategy` 不生效。如需为某次查询恢复原有的图遍历方式，
可将 `use_pathseer` 设为 `false`。该设置不改变 MCI 和暴搜的路由规则。

```json
{
  "hgraph": {
    "ef_search": 200,
    "use_pathseer": false
  }
}
```

如需单独测试 PathSeer，请传入过滤器，保留 `use_pathseer` 的默认值，
并设置 `parallelism=1`、`use_mci=false` 和 `brute_force_threshold=0.0`。

- 结果堆中合格节点数小于 `ef = max(ef_search, k)` 时，每轮额外检查二跳邻居，
  检查的条目数上限为底层图的最大度数。只有尚未访问且通过过滤的二跳邻居才参与距离计算。
- 结果堆达到 `ef` 或更小的精确合格 ID 数量后，若当前节点和一跳邻居均未通过过滤，
  搜索会跳过这条边。被跳过的邻居仍保持未访问状态，后续还可以从合格节点访问它。
  距离收敛判断使用同一门槛。仅有通过率估计值时，门槛仍为 `ef`。

过滤通过率极低时，搜索仍可能遍历大部分节点。建议在实际负载上与 MCI 和暴搜对比召回率和延迟。

[pathseer]: https://weaviate.io/blog/pathseer-filtered-vector-search

### 过滤跳过策略（skip_ratio 与 skip_strategy）

对于带过滤的单线程 KNN 查询，请先设置 `use_pathseer=false`，再用 `skip_ratio` 和
`skip_strategy` 调整普通图遍历中的过滤跳过策略。这可以减少复杂过滤条件下调用
`Filter::CheckValid()` 的开销，但可能降低召回率。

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
// 保守跳过，优先保证召回率
auto conservative = R"({"hgraph": {
    "ef_search": 200, "use_pathseer": false, "use_mci": false, "skip_ratio": 0.1
}})";
auto first = index->KnnSearch(query, topk, conservative, my_filter).value();

// 随机跳过
auto randomized = R"({"hgraph": {
    "ef_search": 200, "use_pathseer": false, "use_mci": false,
    "skip_ratio": 0.2, "skip_strategy": "random"
}})";
auto second = index->KnnSearch(query, topk, randomized, my_filter).value();

// 激进跳过，优先降低延迟
auto aggressive = R"({"hgraph": {
    "ef_search": 200, "use_pathseer": false, "use_mci": false, "skip_ratio": 0.5
}})";
auto third = index->KnnSearch(query, topk, aggressive, my_filter).value();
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

如果你的业务偏向粗粒度分桶（每次查询只扫部分桶）或严重受 SSD I/O 制约，建议先对比
[IVF](ivf.md) 再决定是否选择 HGraph。

## 相关文档

- [创建索引](../guide/create_index.md)
- [图索引增强](../advanced/enhance_graph.md)
- [优化器](../advanced/optimizer.md)
- [序列化格式](../advanced/serialization.md)
