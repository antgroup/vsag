<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python, c, typescript
-->

# 索引总览

VSAG 通过统一的 `Factory::CreateIndex` 与 `pyvsag.Index` 构建接口覆盖稠密单向量、稀疏词项权重、多向量 MaxSim 以及层级路径分区检索。各索引共享一致的生命周期操作（`Build`、`Add`、`KnnSearch`、`RangeSearch`、`Serialize`、`Deserialize`），在内存开销、增量写入成本与查询访问模式上各有侧重。

![VSAG 索引矩阵](../figures/indexes/index-matrix.svg)

如需按数据模态、内存预算与过滤通过率逐步完成选型，请先阅读[索引与量化选型指南](../tuning/selection_guide.md)。

## 分层索引目录

### Tier 1 — 推荐默认索引

新建业务优先从与向量模态匹配的 Tier 1 索引起步：

| 索引 | 工厂名称 | 支持的 `dtype` 与 `metric_type` | 语言绑定 | 核心适用场景 |
| --- | --- | --- | --- | --- |
| [HGraph](hgraph.md) | `"hgraph"` | `float32`、`float16`、`bfloat16`、`int8`；`l2`、`ip`、`cosine` | C++、Python、C、Node.js | 通用稠密分层近邻图，支持量化遍历、高精度精排与在线 `Add` / `Remove` 更新。 |
| [IVF](ivf.md) | `"ivf"` | `float32`、`float16`、`bfloat16`；`l2`、`ip`、`cosine` | C++、Python、C、Node.js | 基于质心分桶的倒排索引，适合亿级以上低内存部署与高吞吐批量扫描。 |
| [SINDI_V2](sindi_v2.md) | `"sindi_v2"` | `sparse`；`ip`（`1 - inner_product`） | C++、Python、C | 按词项组织的稀疏倒排索引，面向 BM25 与学习型稀疏向量，支持内存与磁盘 I/O。 |
| [SIMQ](simq.md) | `"simq"` | `float32`、`float16`；`ip`（MaxSim） | C++ | 代表图粗排结合 MaxSim 文档精排的两阶段索引，面向 ColBERT 类多向量检索。 |

### Tier 2 — 专用场景索引

当集合规模动态跨阈值增长、查询严格按层级路径前缀隔离，或需要精确全量扫描基线时，选用 Tier 2 索引：

| 索引 | 工厂名称 | 支持的 `dtype` 与 `metric_type` | 语言绑定 | 相比 Tier 1 的选型边界 |
| --- | --- | --- | --- | --- |
| [LazyHGraph](lazy_hgraph.md) | `"lazy_hgraph"` | `float32`、`float16`、`bfloat16`；`l2`、`ip`、`cosine` | C++、Python、C、Node.js | 起步规模极小的集合：低于 `transition_threshold` 时直接精确平扫，超阈值后原地转为 HGraph。 |
| [Pyramid](pyramid.md) | `"pyramid"` | `float32`、`float16`、`bfloat16`；`l2`、`ip`、`cosine` | C++ | 查询严格限定在 `/` 层级路径前缀内（`Dataset::Paths`）的多租户或目录检索场景。 |
| [BruteForce](brute_force.md) | `"brute_force"` | `float32`、`float16`、`bfloat16`；`l2`、`ip`、`cosine` | C++、Python、C、Node.js | 全量线性扫描，用于生成精确召回真值（Ground Truth）或数万条以内的小表精确检索。 |
| [WARP](warp.md) | `"warp"` | `float32`、`float16`；`ip`、`l2`（MaxSim） | C++ | 多向量集合的并行全量 MaxSim 精确扫描基线，适合小规模文档库或评估 SIMQ 召回率。 |

各语言绑定输入类型说明：C++ 与 [C API](../guide/c_api.md) 支持全部稠密类型（`float32`、`float16`、`bfloat16`、`int8`）及 CSR `sparse` 输入；[Python（`pyvsag`）](../guide/pyvsag.md) 支持稠密 `float32`、`float16`、`bfloat16` 及 CSR `sparse`；[Node.js / TypeScript（`vsag`）](../api/typescript.md) 支持稠密 `float32`（`Float32Array`）。多向量载荷（`simq`、`warp`）与 `Dataset::Paths`（`pyramid`）目前仅限 C++。

### Tier 3 — 旧版兼容与实验特性

Tier 3 收录历史快照兼容索引以及需显式开启的实验性算法与伴随组件。除加载存量快照或开展专项基准评测外，常规生产服务无需启用：

| 文档页面 | 状态标记 | 作用对象 | 定位与迁移建议 |
| --- | --- | --- | --- |
| [SINDI（旧版）](sindi.md) | `[Legacy]` | `"sindi"` | 按窗口序列化的旧版纯内存稀疏索引，仅用于加载存量快照；新建稀疏业务请统一使用 [SINDI_V2](sindi_v2.md)（`"sindi_v2"`）。 |
| [自适应近邻剪枝](adaptive_pruning.md) | `[Experimental]` | `"hgraph"`、`"pyramid"` | 作用于 NSW 底层图的多轮 L2 动态选边策略（`adaptive_pruning: true`）。 |
| [HGraph MCI 伴随索引](hgraph_mci_companion.md) | `[Experimental]` | `"hgraph"` | 最大团伴随索引（`use_mci: true`），加速极低通过率 ID 过滤条件下的 KNN 检索。 |
| [图索引增强](enhance_graph.md) | `[Experimental]` | `"hgraph"` | 基于历史查询的 `Feedback` 与 `Pretrain` 共轭图召回增强（`use_conjugate_graph: true`）。 |
| [RPT 随机投影树分区](rpt_partition.md) | `[Experimental]` | `include/vsag/utils.h` | 独立的随机投影树外部向量分桶辅助函数（`vsag::rpt_partition`）。 |

## 参数结构约定

所有索引在创建时均接收同一个顶层 JSON 结构，其中包含公共数据描述字段与 `index_param` 索引专有子对象：

| 顶层字段 | 类型 | 约束与取值说明 |
| --- | --- | --- |
| `dtype` | string | 必填：`"float32"`、`"float16"`、`"bfloat16"`、`"int8"` 或 `"sparse"`（`"sparse"` 专用于 `sindi_v2` 与旧版 `sindi`）。 |
| `metric_type` | string | 必填：`"l2"`、`"ip"` 或 `"cosine"`（`sindi_v2`、`sindi` 与 `simq` 仅支持 `"ip"`；`warp` 支持 `"ip"` 与 `"l2"`）。 |
| `dim` | int | 正整数向量或 token 维度；除 `dtype: "sparse"` 可省略（默认 `4096`）外均为必填。 |
| `repr` | string | 可选数据形态标识（`"dense"`、`"sparse"` 或 `"multi_vector"`）；`dtype: "sparse"` 时若显式传入须为 `"sparse"`。 |
| `extra_info_size` | int | 可选定长附加字节宽度（默认 `0`），在支持的索引上随向量存储二进制元数据；见 [Extra Info](../advanced/extra_info.md)。 |

检索时，运行期参数统一放在以索引族命名的 JSON 子对象中传入（如 `{"hgraph": {"ef_search": 100}}`、`{"ivf": {"scan_buckets_count": 32}}`、`{"sindi_v2": {"n_candidate": 100}}` 或 `{"simq": {"coarse_k": 50, "rerank_k": 500}}`）。注意 `lazy_hgraph` 在平扫与图检索两个阶段均使用 `"hgraph"` 搜索键，而 `brute_force` 与 `warp` 支持顶层搜索键（如 `{"parallelism": 4}`）或 `"brute_force"` 子对象。`KnnSearch` 还支持与索引搜索键平级的顶层浮点键 `"threshold"`，用于过滤最终距离超过该上限的结果。

跨索引公共概念与完整字段速查可进一步参考[核心概念](../guide/core_concepts.md)、[量化总览](../quantization/)与[索引参数](../resources/index_parameters.md)。

使用 `async_io` 存储时，请参阅[异步写入持久化](../scenarios/disk_search.md#异步写入持久化)，了解同步时机与延迟写回错误。
