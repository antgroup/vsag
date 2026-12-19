<!-- vsag-doc
tier: 2
category: guide
status: recommended
-->

# FAQ 常见问题

本页汇总 VSAG 在索引选型、召回与延迟调优、索引持久化以及过滤检索方面的常见问题，并在每条回答末尾给出详细文档链接。

## 我应该选择哪个索引？

先按数据类型选择，再结合数据规模与写入方式细分：

| 场景 | 推荐索引 | 选型理由 |
| --- | --- | --- |
| 稠密向量在线检索（默认） | [`hgraph`](../indexes/hgraph.md) | 兼顾高召回与低延迟，支持量化加精排、增量增删与自动调优。 |
| 大规模稠密集合或批量查询 | [`ivf`](../indexes/ivf.md) | 将向量分桶并只扫描最近邻分桶，内存开销更低、批量吞吐更高。 |
| 稀疏向量（BM25、SPLADE、BGE-M3 sparse） | [`sindi_v2`](../indexes/sindi_v2.md) | 面向 `dtype: "sparse"` 与 `metric_type: "ip"` 的稀疏倒排索引。 |
| 多向量文档（ColBERT 风格 MaxSim） | [`simq`](../indexes/simq.md) | 对每篇文档包含多条向量的集合执行多向量打分检索。 |

Tier 2 索引覆盖更细分的场景：从小规模起步并逐步增长的集合用 [`lazy_hgraph`](../indexes/lazy_hgraph.md)，多租户或路径分区检索用 [`pyramid`](../indexes/pyramid.md)，小数据集与精确召回基线用 [`brute_force`](../indexes/brute_force.md)。

VSAG 1.1.0 已移除 `hnsw`、`fresh_hnsw` 与 `diskann` 索引类型，创建这些名称会直接返回不支持该索引的错误。内存图检索请迁移到 `hgraph`；原先使用 DiskANN 的场景请参考[磁盘与低内存检索](../scenarios/disk_search.md)。

相关页面：[索引总览](../indexes/)、[索引与量化选型指南](../tuning/selection_guide.md)。

## 索引应该如何持久化与加载？

VSAG 提供两种互不兼容的二进制持久化格式：

| 格式 | 写出与加载接口 | 适用场景 |
| --- | --- | --- |
| 流式格式（C++ 推荐） | `SerializeStreaming` → `Index::Load`（或 `DeserializeStreaming`） | C++ 单文件服务部署。`Index::Load` 根据文件头部元数据自动创建索引，并支持用 `LoadParameters` 指定内存或磁盘落盘方式。 |
| 分段与流格式 | `Serialize` → `Deserialize`（配合 `BinarySet`、`ReaderSet` 或输入流）；`pyvsag` `save` / `load` | 键值或对象存储、Python 环境，以及需要该格式的索引：`simq`、`lazy_hgraph` 与开启 MCI 的 HGraph。 |

原有的 `Serialize` / `BinarySet` 接口仍然继续支持。读取索引文件时必须使用与写出时同一套接口族。

相关页面：[持久化与加载](../scenarios/persistence.md)、[序列化类型](../api/serialization.md)。

## 为什么同一套参数在不同数据集上的性能差很多？

检索难度由数据分布决定，而不只取决于向量条数和维度。近邻结构清晰的数据集能很快收敛到目标区域；近邻边界模糊、各维数值跨度悬殊或噪声较大的数据集，则需要扩展更多候选才能达到相同召回率。

在 HGraph 中，`ef_search` 控制搜索保留与扩展的候选数量。增大 `ef_search` 会同时提高召回率和单次查询延迟，且延迟通常与 `ef_search` 近似线性相关。如果数据集 A 在 `ef_search = 80` 时达到 95% 召回率，而数据集 B 需要 `ef_search = 300`，说明 B 本身更难检索，而不是索引发生了退化。

跨数据集对比性能时，应固定目标召回率，而不是固定 `ef_search`：

1. 在各数据集上分别调整 `ef_search`，使召回率达到同一目标（如 95% 或 98%）。
2. 在该目标召回率下对比 QPS 与 P50 / P95 / P99 延迟。
3. 报告中同时记录数据集名称与规模、维度、索引参数、目标与实测召回率、`ef_search`、QPS 以及各分位延迟。

相关页面：[HGraph](../indexes/hgraph.md)、[自动调优与性能评估](../tuning/autotune_and_eval.md#性能评估工具)。

## `sq8_uniform` 为什么通常比 `sq8` 更快？什么时候该开启 `use_reorder`？

两者都是 8-bit 标量量化，区别在于缩放粒度：

| 量化器 | 缩放方式 | 影响 |
| --- | --- | --- |
| `sq8` | 每个维度各自维护 `min` / `max` / `scale` | 能适配各维数值范围不一致的数据，但距离核必须按维做缩放换算。 |
| `sq8_uniform` | 所有维度共用一组 `min` / `max` / `scale` | 可直接在整数域结合 SIMD（AVX-512、AMX、NEON）算距离，热路径更快。 |

`sq8_uniform` 适合已归一化（尤其是 `cosine`）、各维数值范围接近的向量。若不同维度数值跨度差异大、存在重尾离群值或由多段异构特征拼接而成，优先选 `sq8`。

`use_reorder` 先用压缩后的主量化编码做粗排，再用 `precise_quantization_type` 对靠前的候选重算距离。常见的 HGraph 构建配置如下：

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "sq8_uniform",
        "use_reorder": true,
        "precise_quantization_type": "fp32"
    }
}
```

- 建议开启：使用有损程度较高的量化（`sq4_uniform`、`pq`、`pqfs`、`rabitq`），单靠 `sq8` 或 `sq8_uniform` 召回不稳定，或 `topk` 较小但要求最终排序准确。
- 可以关闭：`fp32`、`fp16` 或单独 `sq8_uniform` 已达到目标召回率，或内存预算无法再存一份高精度编码。

相关页面：[Uniform 标量量化](../quantization/sq_uniform.md)、[标量量化](../quantization/sq.md)。

## `l2`、`ip`、`cosine` 的距离语义是什么？

VSAG 返回的都是距离值，统一按数值越小越靠前排序：

| `metric_type` | 返回距离定义 | `RangeSearch` 半径示例 |
| --- | --- | --- |
| `l2` | 平方 L2 距离（`L2Sqr`） | 希望 L2 距离小于 `2.0` 时，传入半径 `4.0`。 |
| `ip` | `1 - inner_product` | 希望内积不低于 `0.8` 时，传入半径 `0.2`。 |
| `cosine` | `1 - cosine_similarity` | 希望余弦相似度不低于 `0.8` 时，传入半径 `0.2`。 |
| `hamming` | [二进制向量](../scenarios/binary_vector_search.md)之间取值不同的 bit 数 | 希望最多相差 3 个 bit 时，传入半径 `3`。 |

`L2Sqr` 与标准 L2 距离排序一致，且省去了开方运算。与其他检索库或真值集对比前，请先核对打分语义。`metric_type` 在索引创建时固定，查询期不可切换。

相关页面：[度量语义](../guide/core_concepts.md#度量语义)、[范围搜索](../scenarios/query_modes.md#范围搜索)。

## `base_quantization_type` 和 `precise_quantization_type` 有什么区别？

`base_quantization_type` 指定主存储量化格式，图遍历或分桶扫描阶段的所有粗排距离都基于它计算，直接决定内存占用、查询速度与粗排召回率。`precise_quantization_type` 指定第二份高精度编码，仅在 `use_reorder: true` 时生效，用于对粗排候选重算距离。

| 目标 | `base_quantization_type` | `use_reorder` | `precise_quantization_type` |
| --- | --- | --- | --- |
| 召回优先、内存充裕 | `fp32` | `false` | — |
| 通用线上默认 | `sq8_uniform`（各维跨度悬殊时用 `sq8`） | `true` | `fp32` |
| 降低内存占用 | `sq4_uniform` 或 `rabitq` | `true` | `fp32` |
| 高倍率压缩 | `pq` | `true` | `fp32` |

开启重排时建议先用 `precise_quantization_type: "fp32"`；内存吃紧时再改用 `fp16`、`bf16` 或 `sq8`。注意 `dtype` 表示外部输入数据类型，与内部存储格式相互独立，例如 `dtype: "float32"` 的索引内部可以按 `sq8_uniform` 存储。

相关页面：[量化](../quantization/)、[HGraph](../indexes/hgraph.md)、[IVF](../indexes/ivf.md)。

## 过滤搜索应该用 Bitset、lambda、`Filter`、属性过滤还是 `extra_info`？

按元数据的存放形态选择最匹配的过滤机制：

| 方式 | 返回值含义 | 适用场景 |
| --- | --- | --- |
| `Bitset` | `Test(id) == true` 表示剔除该 id | 排除已知 id 集合，如删除位图或黑名单。 |
| Lambda `std::function<bool(int64_t)>` | 返回 `true` 表示剔除该 id | 简短的内联排除判断。 |
| `vsag::Filter` 子类 | `CheckValid(id) == true` 表示保留该 id | 过滤逻辑较复杂，或可通过 `ValidRatio()` 提供通过率估计。 |
| 属性过滤（`SearchRequest`） | 表达式命中时保留该向量 | 按具名强类型字段过滤，如 `category = "book" AND price <= 100`。 |
| [`extra_info`](../advanced/extra_info.md) 过滤 | `CheckValid(const char*) == true` 表示保留该向量 | 元数据以定长字节负载形式与向量一同存储。 |

注意布尔极性差异：`Bitset` 与 lambda 返回 `true` 代表剔除，`Filter` 返回 `true` 代表保留。使用 `Bitset` 时尽量将 id 控制在 `[0, 2^32)` 内，避免低 32 位冲突。过滤通过率很低时，图搜索需要扩展更多候选；HGraph 可配置 `brute_force_threshold`，在严苛过滤下自动回退到精确扫描。

相关页面：[过滤与混合搜索](../advanced/filtered_search.md)、[Extra Info（附加信息）](../advanced/extra_info.md)。

## 为什么公开 C ABI 结构体使用小写，而内部 C++ 和测试代码中的结构体要求 `CamelCase`？

VSAG 按代码层次划分命名规则，使公开 C 接口符合 C 与 FFI 调用方习惯，同时让仓库其余代码保持统一的静态检查规范：

| 层次 | 命名规则 | 原因 |
| --- | --- | --- |
| `include/vsag/vsag_c_api.h` 中的公开 C ABI 句柄 | 带库前缀的 `lower_case`：`struct vsag_index`（`vsag_index_t`）、`vsag_dataset_t`、`vsag_error_t` | C 宿主与跨语言 FFI 绑定普遍采用 `<lib>_<type>_t` 约定（如 RocksDB、DuckDB、SQLite、libuv、libgit2），改名会破坏源码与 ABI 预期。 |
| 内部 C++ 结构体（含 C ABI 实现层辅助结构） | `CamelCase`，如 `DatasetView`、`EngineState`、`LogSink` | VSAG 遵循 Google C++ 命名规范：类型名用 `CamelCase`，变量与自由函数用 `lower_case`。 |
| 纯 `.c` 测试与客户端文件（如 `tests/c_client/vsag_c_client.c`） | `CamelCase`，如 `struct MemoryStorage` | 仓库内 `.c` 文件很少，采用全仓统一规则加最小白名单可简化 lint 维护，且完全符合标准 C11。 |

白名单仅在 `.clang-tidy`（`StructIgnoredRegexp`）与 `scripts/linters/check-struct-names.py` 中放行已声明的公开句柄，防止 C 风格结构体渗入 C++ 实现。若未来拆出规模较大的独立 C SDK，再为 `.c` 文件单列规则即可。

贡献者准则：

- 在 `include/vsag/vsag_c_api.h` 中新增公开 C ABI 不透明句柄时，使用 `vsag_<name>` / `vsag_<name>_t`，并同步更新 `scripts/linters/check-struct-names.py` 的 `C_ABI_TAGS` 与 `.clang-tidy` 的 `StructIgnoredRegexp`（`tests/scripts/check_struct_names_test.py` 会校验两处一致）。
- 新增其他任何具名 `struct`（包括 C++ 代码、C ABI 内部辅助结构与 C 客户端测试）时，统一使用 `CamelCase`。

相关页面：[C++ 编码指南](../development/coding_style.md)、[C API](../guide/c_api.md)。
