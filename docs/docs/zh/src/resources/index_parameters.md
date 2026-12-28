<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp, python, c, typescript
-->

# 索引参数

VSAG 在 C++、Python（`pyvsag`）、C 与 TypeScript（`vsag`）各语言绑定中统一使用两份 JSON 字符串配置索引构建与查询行为。本页汇总顶层构建与搜索 JSON 外层结构、机器可读的 JSON Schema、跨索引公共量化与 IO 参数，以及各索引的核心参数速查表。

| 资源 | 位置 |
| --- | --- |
| 在线 JSON Schema | <https://vsag.io/docs/schemas/>（`index-build.schema.json`、`index-search.schema.json`） |
| 仓库内 JSON Schema | `docs/schemas/index-build.schema.json`、`docs/schemas/index-search.schema.json`、`docs/schemas/README.md` |
| C++ 公开常量头文件 | `include/vsag/constants.h` |
| 关联参考文档 | [索引总览](../indexes/)、[量化总览](../quantization/)、[索引与量化选型指南](../tuning/selection_guide.md) |

## JSON Schema 规范

所有构建期与搜索期 JSON 参数均基于 [JSON Schema Draft 2020-12](https://json-schema.org/draft/2020-12/schema) 在 `docs/schemas/` 下建模，并发布于 <https://vsag.io/docs/schemas/>：

| Schema 文件 | 在线地址 | 覆盖范围 |
| --- | --- | --- |
| `docs/schemas/index-build.schema.json` | <https://vsag.io/docs/schemas/index-build.schema.json> | 全部索引工厂名称共用的主构建 JSON 外层约束。 |
| `docs/schemas/index-search.schema.json` | <https://vsag.io/docs/schemas/index-search.schema.json> | `KnnSearch` 与 `RangeSearch` 共用的主搜索 JSON 外层约束。 |
| `docs/schemas/hgraph.schema.json` | <https://vsag.io/docs/schemas/hgraph.schema.json> | Tier 1 `"hgraph"` 构建（`#/$defs/build`）与搜索（`#/$defs/search`）定义。 |
| `docs/schemas/ivf.schema.json` | <https://vsag.io/docs/schemas/ivf.schema.json> | Tier 1 `"ivf"` 构建与搜索参数定义。 |
| `docs/schemas/sindi_v2.schema.json` | <https://vsag.io/docs/schemas/sindi_v2.schema.json> | Tier 1 `"sindi_v2"` 稀疏倒排构建与搜索参数定义。 |
| `docs/schemas/simq.schema.json` | <https://vsag.io/docs/schemas/simq.schema.json> | Tier 1 `"simq"` 多向量 MaxSim 构建与搜索参数定义。 |
| `docs/schemas/lazy_hgraph.schema.json` | <https://vsag.io/docs/schemas/lazy_hgraph.schema.json> | Tier 2 `"lazy_hgraph"` 平坦转 HGraph 自适应索引参数定义。 |
| `docs/schemas/pyramid.schema.json` | <https://vsag.io/docs/schemas/pyramid.schema.json> | Tier 2 `"pyramid"` 路径前缀树索引参数定义。 |
| `docs/schemas/brute_force.schema.json` | <https://vsag.io/docs/schemas/brute_force.schema.json> | Tier 2 `"brute_force"` 精确暴搜构建与根级/`brute_force` 搜索定义。 |
| `docs/schemas/warp.schema.json` | <https://vsag.io/docs/schemas/warp.schema.json> | Tier 2 `"warp"` 精确多向量 MaxSim 构建与搜索定义。 |
| `docs/schemas/sindi.schema.json` | <https://vsag.io/docs/schemas/sindi.schema.json> | Tier 3 `[Legacy]` `"sindi"` 旧版稀疏索引定义（标记 `"deprecated": true`）。 |

每个属性均标注 `"x-vsag-tier"`（`1` 表示默认推荐，`2` 表示专用能力，`3` 表示实验性或旧版兼容参数），便于编辑器校验插件与 AI 编程助手优先选用生产默认配置。

## 构建 JSON 外层结构

将构建 JSON 字符串传入 `vsag::Factory::CreateIndex(name, json)`、`vsag::Engine::CreateIndex(name, json)`、`pyvsag.Index(name, json)`、`vsag_create_index` 或 `new Index(name, json)`。数据集描述符置于 JSON 顶层，索引专属配置放在 `"index_param"` 子对象内：

```json
{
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
}
```

| 顶层字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `dtype` | string | 必填 | 输入缓冲区标量类型：`"float32"`、`"float16"`、`"bfloat16"`、`"int8"` 或 `"sparse"`。 |
| `metric_type` | string | 必填 | 距离度量：`"l2"`（平方欧氏距离）、`"ip"`（`1 - dot`）或 `"cosine"`（`1 - cos_sim`）。 |
| `dim` | int | 必填（`"sparse"` 默认 `4096`） | 正整数向量或 Token 维度；`dtype` 非 `"sparse"` 时必填。 |
| `repr` | string | 自动推断 | 可选记录布局：`"dense"`、`"sparse"` 或 `"multi_vector"`（`dtype: "sparse"` 显式指定时须为 `"sparse"`）。 |
| `extra_info_size` | int | `0` | 每条记录附加定长二进制元数据的字节宽度（`0` 表示关闭）；见[附加信息（Extra Info）](../advanced/extra_info.md)。 |
| `index_param` | object | `{}`（`"pyramid"` 必填） | 索引专属构图、分桶、量化与存储 IO 参数对象。 |
| `lazy_hgraph` | object | 未设置 | 仅 `"lazy_hgraph"` 使用：承载 `transition_threshold` 与 `hgraph` 的推荐顶层对象。 |
| `lazy` | object | 未设置 | `"hgraph"` 与 `"ivf"` 可选的通用延迟晋升包装：`{"enabled": true, "transition_threshold": 1000}`。 |

- **区分 `dtype` 与量化器名称：** 顶层 `dtype` 使用 `"float16"` 与 `"bfloat16"` 描述调用方传入 `Dataset` 的内存类型；而 `index_param` 内的 `base_quantization_type` 与 `precise_quantization_type` 使用 `"fp16"` 与 `"bf16"` 指定内部存储编码。
- **严格未知键校验：** `index_param` 中出现未定义字段会直接返回 `INVALID_ARGUMENT` 错误；切勿将 `max_degree`、`buckets_count` 或 `base_quantization_type` 放在 JSON 根级。

## 搜索 JSON 外层结构

将搜索 JSON 字符串传入 `KnnSearch`、`RangeSearch`、`SearchWithRequest`、`knn_search` 或 `range_search`。运行期遍历参数置于索引家族同名子对象下，可选的 `KnnSearch` 距离上限 `"threshold"` 放在 JSON 根级：

```json
{
    "threshold": 4.0,
    "hgraph": {
        "ef_search": 100,
        "brute_force_threshold": 0.02
    }
}
```

| 索引工厂名称 | 搜索 JSON 包装对象 | 内部必填键 | 说明 |
| --- | --- | --- | --- |
| `"hgraph"`、`"lazy_hgraph"` | `{"hgraph": {...}}` | `ef_search` | `"lazy_hgraph"` 在平坦阶段与图阶段统一使用 `"hgraph"`。 |
| `"ivf"` | `{"ivf": {...}}` | `scan_buckets_count` | 控制探测倒排桶数与重排前的粗排 `factor` 倍率。 |
| `"sindi_v2"` | `{"sindi_v2": {...}}` | 无（`n_candidate` 默认 `0`） | `n_candidate: 0` 时粗排候选池大小默认取 `500 * topk`（上限 `500 * topk`）。 |
| `"simq"` | `{"simq": {...}}` | 无（默认继承构建期 `coarse_k` / `rerank_k`） | 传入正整数可按查询覆盖构建期默认值。 |
| `"pyramid"` | `{"pyramid": {...}}` | `ef_search` | `KnnSearch` 校验 `1 <= ef_search <= max(100 * topk, 1000)`。 |
| `"brute_force"`、`"warp"` | 根级 `{"parallelism": 4}` 或 `{"brute_force": {...}}` | 无（`{}` 使用默认值） | **切勿**将 WARP 搜索参数嵌套在 `"warp"` 子对象内。 |
| `"sindi"`（`[Legacy]`） | `{"sindi": {...}}` | 无（`n_candidate` 默认 `0`） | 已有快照存储预计算的 BM25 分数时，可为串行 KNN 指定 `"algorithm": "maxscore"`。默认算法为 `"sindi"`。 |

### 跨索引公共运行期搜索参数

| 参数 | 所在位置 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `threshold` | JSON 根级 | float | 未设置 | `KnnSearch` 有限距离上限；最终 `distance > threshold` 的结果会被过滤。 |
| `parallelism` | 索引子对象（平坦索引可在根级） | int | `1` | 单查询内部并行线程数（`<= 0` 归一为 `1`；需为 `Engine` 挂载线程池 `Resource`）。 |
| `timeout_ms` | 索引子对象 | int | 无上限 | 单查询软性耗时预算（毫秒）；省略则不启用超时检查。 |
| `enable_reorder` | `hgraph`、`ivf` | bool | `true` | 构建期开启 `use_reorder: true` 时，是否使用高精度编码精排粗排候选。 |
| `factor` | `hgraph`、`ivf`、`pyramid` | float | `0.0`（`hgraph`）、`2.0`（`ivf`） | 送入精排阶段的粗排候选倍率（`factor * topk`）。 |

## 跨索引公共构建参数

各稠密向量索引（[HGraph](../indexes/hgraph.md)、[IVF](../indexes/ivf.md)、[LazyHGraph](../indexes/lazy_hgraph.md) 的 `hgraph` 子对象、[Pyramid](../indexes/pyramid.md) 与 [BruteForce](../indexes/brute_force.md)）在 `index_param` 内共用统一的量化、IO 与属性过滤配置键。

### 量化与高精度重排（Reorder）

| 参数 | 类型 | 默认值 | 支持的索引 | 说明 |
| --- | --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | `hgraph`、`ivf`、`lazy_hgraph`、`pyramid`、`brute_force`、`warp` | 主遍历量化器；Tier 1 推荐取值为 `fp32`、`fp16`、`sq8`、`sq8_uniform` 与 `rabitq`。详见[量化总览](../quantization/)。 |
| `use_reorder` | bool | `false` | `hgraph`、`ivf`、`lazy_hgraph`、`pyramid`、`sindi_v2`、`sindi` | 保留第二份高精度编码，在返回前对粗排候选精排。 |
| `precise_quantization_type` | string | `"fp32"` | `hgraph`、`ivf`、`lazy_hgraph`、`pyramid` | `use_reorder: true` 时的精排量化器（`"fp32"`、`"fp16"`、`"bf16"`，或 `"rabitq"` 用于 `x+y` 拆分编码）。 |
| `store_raw_vector` | bool | `false` | `hgraph`、`pyramid`、`brute_force` | 保留未量化原始向量（BruteForce 下保留余弦模长），支持 `GetRawVectorByIds`。 |
| `train_sample_count` | int | `65536` | `hgraph`、`ivf` | 量化器与质心训练的最大采样向量数（显式设置时须 `>= 512`）。[Ginger PCA](../quantization/rabitq_split.md#pca-navigation) 使用传给 HGraph 训练的全部向量。 |
| `use_attribute_filter` | bool | `false` | `hgraph`、`ivf`、`brute_force` | 构建属性倒排索引以支持结构化条件过滤；见[过滤与混合检索](../advanced/filtered_search.md)。 |

### 量化器专项调优键

| 参数 | 类型 | 默认值 | 适用量化器与索引 | 说明 |
| --- | --- | --- | --- | --- |
| `base_pq_dim` | int | `1` | `pq`、`pqfs` | 乘积量化子空间数；必须显式设为整除 `dim`（或 TQ 降维后维度）的正整数。 |
| `sq4_uniform_trunc_rate` | float | `0.05` | `sq4_uniform`（`hgraph`、`lazy_hgraph`） | 对称尾部离群值截断比例，范围 `[0.0, 0.5]`。 |
| `rabitq_bits_per_dim_base` | int | `1` | `rabitq`、`simq`（`rabitq_split`） | RaBitQ 主存储每维位数（`[1, 8]`），或 [RaBitQ x+y 拆分编码](../quantization/rabitq_split.md)的过滤位数 `x`。 |
| `rabitq_bits_per_dim_precise` | int | 未设置 | `rabitq` 拆分、`simq`（`rabitq_split`） | 补充位数 `y`（`x + y <= 8`）；配合 `use_reorder: true` 激活 `x+y` 拆分存储。 |
| `rabitq_bits_per_dim_query` | int | `32` | `rabitq`、`simq`（`rabitq_split`） | 查询端量化位宽（`4` 或 `32`；拆分存储要求 `32`）。 |
| `rabitq_use_fht` | bool | `false` | `rabitq`（`hgraph`、`ivf`、`pyramid`） | 在 RaBitQ 量化前使用快速哈达玛变换（FHT）旋转替代稠密正交矩阵。 |
| `rabitq_pca_dim` | int | `0` | `rabitq`、`tq`（`pca`） | PCA 投影输出维度（`0` 表示不降维）。 |
| `rabitq_error_rate` | float | `1.9` | `rabitq`（`hgraph`、`ivf`、`pyramid`） | RaBitQ 下界剪枝误差倍率（正数；`hgraph` 与 `pyramid` 支持按查询覆盖）。 |
| `fast_encode_rabitq` | bool | `true` | `rabitq`（`hgraph`、`ivf`、`pyramid`） | 多比特 RaBitQ（`> 1` bit）启用坐标微调快速编码。 |
| `fast_encode_rabitq_rounds` | int | `6` | `rabitq`（`hgraph`、`ivf`、`pyramid`） | `fast_encode_rabitq` 的坐标微调轮数，范围 `[1, 32]`。 |
| `saq_avg_bits` | float | `4.0` | `saq`（`hgraph`、`ivf`、`pyramid`） | SAQ 每维目标平均位数，范围 `[1.0, 8.0]`；见 [SAQ](../quantization/saq.md)。 |
| `saq_segment_count` | int | `0` | `saq`（`hgraph`、`ivf`、`pyramid`） | `0` 自动通过动态规划学习 64 维对齐分段；正整数指定固定均匀分段数。 |
| `saq_random_rotation` | bool | `true` | `saq`（`hgraph`、`ivf`、`pyramid`） | 在每个 SAQ 分段内应用确定性正交随机旋转。 |
| `tq_chain` | string | 未设置 | `tq`（`hgraph`、`lazy_hgraph`、`pyramid`） | 以终端量化器结尾的逗号分隔变换链（如 `"pca, rom, sq8_uniform"`）。 |
| `mrle_dim` | int | `0` | `tq`（`mrle`） | `tq_chain` 中 `mrle` 阶段保留的前缀维度，范围 `[0, dim]`（`0` 保持原维度）。 |

### 存储 IO 与块级读缓存

| 参数 | 类型 | 默认值 | 支持的索引 | 说明 |
| --- | --- | --- | --- | --- |
| `base_io_type` | string | `"block_memory_io"`（`ivf` 为 `"memory_io"`，`simq` 为 `"async_io"`） | `hgraph`、`ivf`、`pyramid`、`brute_force`、`warp`、`simq` | 主向量存储后端（`block_memory_io`、`memory_io`、`buffer_io`、`async_io`、`uring_io`、`mmap_io`、`reader_io`）。 |
| `precise_io_type` | string | `"block_memory_io"` | `hgraph`、`ivf`、`pyramid` | 精排编码存储后端（`hgraph` 另支持 `user_defined_io`；`ivf` 支持 `reader_io`）。 |
| `base_supplement_io_type` | string | 同 `base_io_type` | `hgraph`、`ivf`、`pyramid` | RaBitQ `x+y` 拆分编码中 `y` 比特补充码的独立 IO 后端（如 `"async_io"`）。 |
| `base_file_path`、`precise_file_path` | string | `"./default_file_path"` | 磁盘类 `*_io_type` | 磁盘后端文件路径；不同索引和组件必须配置互不冲突的路径。见[磁盘与低内存检索](../scenarios/disk_search.md)。 |
| `base_enable_read_cache`、`precise_enable_read_cache` | bool | `false` | `hgraph`、`ivf`（`simq` 支持 `base_*`） | 为磁盘 IO 后端启用内存块级 LRU 读缓存。 |
| `base_cache_total_size`、`precise_cache_total_size` | uint64 | `268435456` | `hgraph`、`ivf`（`simq` 支持 `base_*`） | 块级读缓存容量上限（字节，默认 256 MiB）。 |

## Tier 1 索引核心参数（默认推荐）

### HGraph（`"hgraph"`）

单稠密向量检索的默认分层近邻图索引（`examples/cpp/103_index_hgraph.cpp`）。完整参数说明见 [HGraph](../indexes/hgraph.md)。

```json
{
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
}
```

| 参数 | 阶段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `max_degree` | 构建 | int | `64` | 底图每节点最大出度，范围 `[4, max(dim, 128)]`（常用 `16`–`64`）。 |
| `ef_construction` | 构建 | int | `400` | 构图候选束宽，范围 `[max_degree, max(1000, 100 * max_degree)]`。 |
| `build_thread_count` | 构建 | int | `100` | 并行构图工作线程数。 |
| `graph_type` | 构建 | string | `"nsw"` | 构图算法：`"nsw"`（增量插入）、`"odescent"`（批量优化）或 Tier 3 `"pipnn"`。 |
| `support_force_remove` | 构建 | bool | `false` | 启用物理删除与图边修复（`RemoveMode::FORCE_REMOVE`）。 |
| `ef_search` | 搜索（`"hgraph"`） | int64 | 必填 | 搜索候选束宽（`>= 1`，建议保持 `>= topk`）。 |
| `brute_force_threshold` | 搜索（`"hgraph"`） | float | `0.0` | 过滤通过率 `ValidRatio()` 阈值（`[0.0, 1.0]`），不高于该值时自动切换精确暴扫。 |
| `early_stop` | 搜索（`"hgraph"`） | object | 未设置 | L2/cosine 距离比早停配置：`{"type": "distance", "alpha": 1.15}`。 |
| `skip_ratio` | 搜索（`"hgraph"`） | float | `0.2` | 过滤遍历时跳过失效候选检查的比例（`[0.0, 1.0]`；配合 `skip_strategy`）。 |
| `rabitq_one_bit_search` | 搜索（`"hgraph"`） | bool | `false` | 启用 RaBitQ 过滤位平面遍历与几何下界筛选。 |

### IVF（`"ivf"`）

面向高吞吐批处理与低内存开销的质心分区倒排索引（`examples/cpp/106_index_ivf.cpp`）。完整参数说明见 [IVF](../indexes/ivf.md)。

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "partition_strategy_type": "ivf",
        "ivf_train_type": "kmeans",
        "buckets_count": 256,
        "base_quantization_type": "sq8",
        "use_residual": true,
        "use_reorder": true,
        "precise_quantization_type": "fp16"
    }
}
```

```json
{
    "ivf": {
        "scan_buckets_count": 16,
        "factor": 2.0
    }
}
```

| 参数 | 阶段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `partition_strategy_type` | 构建 | string | `"ivf"` | 分区策略：`"ivf"`（单层质心）或 `"gno_imi"`（双层正交乘积质心）。 |
| `buckets_count` | 构建 | int | `10` | `"ivf"` 模式下的倒排桶总数（生产环境通常取 `sqrt(N)` 至 `4 * sqrt(N)`）。 |
| `ivf_train_type` | 构建 | string | `"kmeans"` | 质心训练器：`"kmeans"`、`"e_means"`、`"kmedoids"`（仅 `float32`）或 `"random"`。 |
| `use_residual` | 构建 | bool | `false` | 按所属桶质心的残差（`x - c`）对向量编码。 |
| `precise_codes_layout` | 构建 | string | `"flat"` | 精排存储布局：`"flat"` 或按桶聚合的 `"bucket"`（要求 `buckets_per_data: 1`）。 |
| `thread_count` | 构建 | int | `1` | IVF 构建任务内部创建的工作线程池大小。 |
| `scan_buckets_count` | 搜索（`"ivf"`） | int64 | 必填 | 每次查询探测的最近倒排桶数量。 |
| `factor` | 搜索（`"ivf"`） | float | `2.0` | 送入精排前保留的粗排候选倍率（`factor * topk`）。 |

### SINDI_V2（`"sindi_v2"`）

支持内存与磁盘 IO 的词项优先（term-first）稀疏向量倒排索引，适用于 BM25、SPLADE 与 BGE-M3（`examples/cpp/109_index_sindi.cpp`）。完整参数说明见 [SINDI_V2](../indexes/sindi_v2.md)。

```json
{
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": "fp16",
        "use_reorder": true,
        "rerank_type": "fp32",
        "term_io": {
            "type": "memory_io"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
}
```

```json
{
    "sindi_v2": {
        "n_candidate": 50,
        "query_prune_ratio": 0.0
    }
}
```

| 参数 | 阶段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `term_id_limit` | 构建 | uint32 | `1000000` | 词表上限，范围 `(0, 50000000]`（未开启 `remap_term_ids` 时须 `>= max_term_id`）。 |
| `window_size` | 构建 | uint32 | `50000` | 每个倒排窗口聚合的文档数，范围 `[10000, 60000]`。 |
| `doc_prune_ratio` | 构建 | float | `0.0` | 写入时按文档总权重剪除低权重词项的比例，范围 `[0.0, 1.0)`。 |
| `use_quantization` | 构建 | bool 或 `"fp16"` | `false` | 倒排权重编码：`false`（`fp32`）、`true`（8-bit `sq8`）或 `"fp16"`。 |
| `rerank_type` | 构建 | string | `"fp32"` | `use_reorder: true` 时的正排精排编码：`"fp32"`、`"fp16"` 或 `"dmq8"`。 |
| `remap_term_ids` | 构建 | bool | `false` | 将稀疏或大跨度外部 `uint32` 词项 ID 紧凑重映射为内部连续 ID。 |
| `term_io` | 构建 | object | `{"type": "reader_io"}` | `Deserialize` 加载倒排表时使用的后端。`Build` 在内存中构建倒排表。 |
| `rerank_io` | 构建 | object | `{"type": "block_memory_io"}` | 正排精排存储后端（`block_memory_io`、`reader_io`、`mmap_io`、`buffer_io`、`async_io`）。 |
| `n_candidate` | 搜索（`"sindi_v2"`） | uint32 | `0` | 精排前的粗排候选池大小（`0` 默认取 `500 * topk`，显式设置须 `<= 500 * topk`）。 |
| `query_prune_ratio` | 搜索（`"sindi_v2"`） | float | `0.0` | 按词项个数跳过低权重查询词的比例，范围 `[0.0, 1.0)`。 |
| `filter_callback_limit` | 搜索（`"sindi_v2"`） | uint64 | `0` | 带过滤查询最多执行的 `Filter::CheckValid` 次数（`0` 表示不限）。 |
| `window_parallelism` | 搜索（`"sindi_v2"`） | uint32 | `1` | 不可变内存索引配合 `SearchResource` 时的分区并行槽位数（`[1, 16]`）。 |

### SIMQ（`"simq"`）

面向 ColBERT 等迟交互模型（C++）的两阶段代表图路由与 MaxSim 多向量检索索引（`examples/cpp/114_index_simq.cpp`）。要求 `metric_type: "ip"` 且 `dtype` 为 `"float32"` 或 `"float16"`。完整参数说明见 [SIMQ](../indexes/simq.md)。

```json
{
    "dtype": "float32",
    "metric_type": "ip",
    "dim": 128,
    "repr": "multi_vector",
    "index_param": {
        "base_io_type": "memory_io",
        "quantization_type": "fp16",
        "init_cluster_ratio": 0.2,
        "max_cluster_size": 64,
        "split_start_idx": 32,
        "coarse_k": 8,
        "rerank_k": 100
    }
}
```

```json
{
    "simq": {
        "coarse_k": 16,
        "rerank_k": 120
    }
}
```

| 参数 | 阶段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `base_io_type` | 构建 | string | `"async_io"` | 文档 Token 存储后端；纯内存构建请显式设为 `"memory_io"` 或 `"block_memory_io"`。 |
| `quantization_type` | 构建 | string | `"fp32"` | Token 存储编码：`"fp32"`、`"fp16"`、`"bf16"`、`"sq8_uniform"` 或 `"int8"`。 |
| `rerank_quantization_type` | 构建 | string | `"fp32"` | `"fp32"` 沿用 `quantization_type`；`"rabitq_split"` 启用静态 `x+y` 拆分精排。 |
| `init_cluster_ratio` | 构建 | float | `0.2` | 采样为初始簇种子的底库 Token 比例，范围 `(0.0, 1.0]`。 |
| `max_cluster_size` | 构建 | int64 | `64` | 触发 Token 簇分裂的容量阈值（`> 1`）。 |
| `split_start_idx` | 构建 | int64 | `32` | 溢出簇按距离排序后新分区的起始偏移，范围 `(1, max_cluster_size)`。 |
| `coarse_k` | 构建与 `"simq"` 搜索 | int64 | `8`（搜索 `-1` 继承构建值） | 每个查询 Token 探测的代表簇数量。 |
| `rerank_k` | 构建与 `"simq"` 搜索 | int64 | `100`（搜索 `-1` 继承构建值） | 进入 MaxSim 精排的最大候选文档数。 |
| `rabitq_pruning` | 搜索（`"simq"`） | bool | `true` | `rabitq_split` KNN 查询时利用概率下界剪枝补充码读取。 |

## Tier 2 索引核心参数（专用场景）

### LazyHGraph（`"lazy_hgraph"`）

在小规模表上先执行精确平坦扫描，当有效向量数达到 `transition_threshold` 时原地晋升为 HGraph（`examples/cpp/111_index_lazy_hgraph.cpp`）。查询期始终使用 `"hgraph"` 搜索对象。完整参数说明见 [LazyHGraph](../indexes/lazy_hgraph.md)。

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "lazy_hgraph": {
        "transition_threshold": 1000,
        "hgraph": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 200
        }
    }
}
```

| 参数 | 所在位置 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `transition_threshold` | `lazy_hgraph`（或 `index_param`） | uint64 | `1000` | 触发从平坦扫描原地晋升为 HGraph 的正整数有效向量阈值（`>= 1`）。 |
| `hgraph` | `lazy_hgraph`（或 `index_param`） | object | `{}` | 晋升后使用的 [HGraph](../indexes/hgraph.md) `index_param` 配置对象（不支持 `user_defined_io`）。 |

### Pyramid（`"pyramid"`）

面向多租户与目录层级检索的路径前缀树分层近邻图索引，通过 C++ `Dataset::Paths` 传入 `/` 分隔路径（`examples/cpp/107_index_pyramid.cpp`）。创建时必须提供 `index_param`。完整参数说明见 [Pyramid](../indexes/pyramid.md)。

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 200,
        "no_build_levels": [0],
        "index_min_size": 32,
        "store_paths": true
    }
}
```

```json
{
    "pyramid": {
        "ef_search": 100,
        "subindex_ef_search": 50
    }
}
```

| 参数 | 阶段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `hierarchies` | 构建 | array | `[]` | 命名路径层级树列表（字符串 `"site"` 或带局部覆盖参数的 `{"name": "site", ...}`）。 |
| `no_build_levels` | 构建 | int[] | `[]` | 跳过构图的树深度列表（`0` 为根节点）。 |
| `index_min_size` | 构建 | int | `0` | 构建子图的最小分区规模（不足该规模的节点保持平坦扫描）。 |
| `root_graph_type` | 构建 | string | `"single_layer"` | 根图结构：`"single_layer"` 或 `"multi_layer"`（若 `0` 在 `no_build_levels` 中请勿显式设置）。 |
| `store_paths` | 构建 | bool | `false` | 持久化原始路径，以支持 `GetDataByIdsWithFlag(..., DATA_FLAG_PATH)`。 |
| `ef_search` | 搜索（`"pyramid"`） | int | 必填 | 搜索候选束宽上限及根图宽度（`KnnSearch` 要求 `1 <= ef_search <= max(100 * topk, 1000)`）。 |
| `subindex_ef_search` | 搜索（`"pyramid"`） | int | `50` | 非根子图按节点规模自适应放大的基准搜索束宽。 |

### BruteForce（`"brute_force"`）与 WARP（`"warp"`）

分别用于单稠密向量（[BruteForce](../indexes/brute_force.md)，`examples/cpp/105_index_brute_force.cpp`）与多向量 MaxSim（[WARP](../indexes/warp.md)，`examples/cpp/110_index_warp.cpp`）的精确全量扫描基线索引。两者均可省略 `index_param`，查询期直接在 JSON 根级传入 `{"parallelism": 4}` 或 `"{}"`：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128
}
```

```json
{
    "parallelism": 4
}
```

| 参数 | `"brute_force"` | `"warp"` | 默认值 | 说明 |
| --- | --- | --- | --- | --- |
| `base_quantization_type` | 除 `tq`/`int8` 外的稠密量化器 | `fp32`、`fp16`、`bf16`、`sq8_uniform`、`int8` | `"fp32"` | 向量或 Token 存储编码格式。 |
| `base_io_type`、`base_file_path` | 支持 | 支持 | `"block_memory_io"` | 平坦存储 IO 后端及磁盘文件路径。 |
| `resize_increase_count_bit` | 支持 | 支持 | `10` | 容量扩容步长的 `log2` 位数（`[1, 31]`）。 |
| `base_pq_dim`、`store_raw_vector`、`thread_count`、`use_attribute_filter` | 支持 | 拒绝（报错） | 见 [BruteForce](../indexes/brute_force.md) | 单向量 BruteForce 专属配置（WARP 不接受）。 |

## 运行期在线调优

索引构建完成后，可通过 `Index::Tune` 在线调整运行期预取步长或切换部分量化与精排配置，详见[在线调优与索引诊断](../tuning/diagnostics.md#在线调优indextune)。如需围绕召回率与延迟目标自动搜索构建与查询参数组合，请参考[自动调参与性能评测](../tuning/autotune_and_eval.md)。

## 实验性与高阶参数（Tier 3）

Tier 3 参数在 `docs/schemas/index-build.schema.json` 与 `docs/schemas/index-search.schema.json` 中统一标记为 `"x-vsag-tier": 3`，与常规生产参数隔离，并带有明确的 `[Experimental]` 或 `[Legacy]` 标识：

| 特性或索引 | 标识 | Schema / 关联键 | 详细参考文档 |
| --- | --- | --- | --- |
| 旧版 SINDI（`"sindi"`） | `[Legacy]` | `docs/schemas/sindi.schema.json`（`"deprecated": true`） | [SINDI（旧版）](../indexes/sindi.md) —— 新建稀疏索引请统一使用 [SINDI_V2](../indexes/sindi_v2.md)。 |
| PiPNN 批量构图器 | `[Experimental]` | `graph_type: "pipnn"`、`pipnn_*`（`hgraph`、`pyramid`） | [HGraph Tier 3](../indexes/hgraph.md#pipnn-批量构图)、[Pyramid Tier 3](../indexes/pyramid.md#pipnn-批量与增量构图)。 |
| 自适应 L2 邻居剪枝 | `[Experimental]` | `adaptive_pruning*`（`hgraph`、`pyramid`） | [自适应邻居剪枝](../indexes/adaptive_pruning.md)。 |
| HGraph Ginger 预设 | `[Experimental]` | `rabitq_fused_datacell`、`use_ginger` | [在融合拆分上启用 TQ4 PCA、内存 4+4 与压缩 CSR](../quantization/rabitq_split.md#pca-navigation)。 |
| Fused RaBitQ 与 MCI 路由 | `[Experimental]` | `rabitq_fused_*`、`use_mci`、`mci_*`、`use_hybrid_traversal`、`use_pathseer` | [HGraph MCI 伴生索引](../indexes/hgraph_mci_companion.md)、[RaBitQ x+y 拆分 Tier 3](../quantization/rabitq_split.md#实验性与旧版变体tier-3)。 |
| 共轭图增强 | `[Experimental]` | `use_conjugate_graph`、`use_conjugate_graph_search`（`hgraph`） | [图增强（Graph Enhancement）](../indexes/enhance_graph.md)。 |
| 局部标量量化与 SQ4 | `[Experimental]` | `sq8_local`、`sq4_local`、`sq4` | [标量量化 Tier 3](../quantization/sq.md#实验性与旧版变体tier-3)。 |
| SINDI_V2 并行剖析开关 | `[Experimental]` | `parallel_rerank_reads`、`profile_search`、`diagnose_search`、`profile_cpu` | [SINDI_V2 Tier 3](../indexes/sindi_v2.md#实验性与高阶参数tier-3)。 |
