<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 核心概念

VSAG 的所有检索流程都围绕四个核心抽象展开：用于创建空索引的工厂或引擎（`Factory` / `Engine`）、负责存储与检索的索引句柄（`Index`）、跨接口传递数据缓冲区的容器（`Dataset`），以及声明构建与查询配置的 JSON 参数。理解缓冲区内存所有权、距离度量语义、“基础量化 + 高精度重排”两级流水线以及 JSON 参数结构约定，能够避免 C++ 与 Python（`pyvsag`）集成中最常见的线上隐患。

| 核心抽象 | 职责定位 | C++ / Python 主要入口 |
| --- | --- | --- |
| `Factory` / `Engine` | 使用默认资源或自定义运行时资源构造空索引实例。 | `vsag::Factory::CreateIndex`、`vsag::Engine` / `pyvsag.Index` |
| `Index` | 执行向量训练、全量构建、增量写入、近邻搜索与持久化读写。 | `Build`、`Train`、`Add`、`KnnSearch`、`RangeSearch`、`SerializeStreaming`、`Index::Load` |
| `Dataset` | 封装输入向量、ID、属性负载以及搜索返回结果。 | `vsag::Dataset::Make()` / `pyvsag` 中的 NumPy 与 CSR 数组 |
| JSON 参数 | 在创建阶段声明固定的索引结构，在查询阶段按需调节搜索参数。 | `build_params`（`index_param`）与 `search_params`（`{"hgraph": ...}`） |

## 核心对象模型

C++ 接入只需引入 `include/vsag/vsag.h`，并在进程启动时调用一次 `vsag::init()`。工厂与索引接口统一返回 `tl::expected<T, vsag::Error>`（见 `include/vsag/errors.h`）：调用 `value()` 前需先检查 `has_value()`，失败时可通过 `error().type` 与 `error().message` 读取错误码和原因。

| 组件 | 头文件 | 核心职责 |
| --- | --- | --- |
| `Factory` / `Engine` | `include/vsag/factory.h`、`include/vsag/engine.h` | `Factory::CreateIndex(name, json, allocator)` 使用默认资源创建索引；若多个索引需共享同一套 `Resource`，可使用 `Engine(resource)` 创建，并在所有索引释放后调用 `Engine::Shutdown()`。 |
| `Index` | `include/vsag/index.h` | 提供生命周期管理（`Build`、`Train`、`Add`、`Remove`）、检索（`KnnSearch`、`RangeSearch`、`CalcDistanceById`）与持久化（`SerializeStreaming` / `Index::Load` 及 `Serialize` / `Deserialize`）。 |
| `Dataset` | `include/vsag/dataset.h` | 链式指针包装器（`DatasetPtr`），承载元素数量、维度、ID、稠密/稀疏/多向量数据、属性集合及搜索结果。 |
| `Resource` 与 `Options` | `include/vsag/resource.h`、`include/vsag/options.h` | `Resource` 用于绑定自定义 `Allocator` 与可选 `ThreadPool`（见[内存与资源管理](../tuning/runtime_integration.md#内存与资源管理)）；`Options::Instance()` 配置进程级构建线程数、内存块上限与日志器。 |

在 [Python（`pyvsag`）](pyvsag.md) 中，`pyvsag.Index(name, build_params)` 封装了同一套底层模型。`build`、`add`、`knn_search`、`range_search`、`save` 与 `load` 直接接收 NumPy 数组（稀疏检索接收 CSR 数组），遇到参数或运行错误时分别抛出 `ValueError`、`TypeError`、`OSError` 或 `pyvsag.VsagError`（`RuntimeError`）。

## Dataset 与内存所有权

### 链式构造与数据模态

`vsag::Dataset::Make()` 通过链式 Setter 构造 `DatasetPtr`（定义于 `include/vsag/dataset.h`）。写入或查询时，需调用与索引顶层 `dtype` 或向量形态严格对应的 Setter：

| 数据模态 / `dtype` | `include/vsag/dataset.h` 中的 Setter | 缓冲区内存布局 |
| --- | --- | --- |
| 稠密 `"float32"` | `Float32Vectors(const float*)` | 长度为 `NumElements() * Dim()` 的行优先 32 位浮点数组。 |
| 稠密 `"float16"` 或 `"bfloat16"` | `Float16Vectors(const uint16_t*)` | 长度为 `NumElements() * Dim()` 的 16 位原始位模式数组（`"float16"` 与 `"bfloat16"` 共用 `Float16Vectors`）。 |
| 稠密 `"int8"` | `Int8Vectors(const int8_t*)` | 长度为 `NumElements() * Dim()` 的行优先有符号 8 位整数数组。 |
| 按位打包 `"binary"` | `BinaryVectors(const uint8_t*)` | 共 `NumElements()` 行，每行 `ceil(Dim() / 8)` 字节；`Dim()` 为 bit 数，高位在前打包，见[二进制向量](../scenarios/binary_vector_search.md)。 |
| 稀疏 `"sparse"` | `SparseVectors(const SparseVector*)` | 长度为 `NumElements()` 的 `SparseVector` 结构体数组（含 `len_`、`ids_`、`vals_`）。 |
| 多向量（MaxSim） | `MultiVectors(const MultiVector*)` 或 `Float16MultiVectors(const MultiVector16*)` + `MultiVectorDim(dim)` | 长度为 `NumElements()` 的文档 token 向量组，每项含 `len_ * MultiVectorDim()` 个元素。 |
| 过滤属性与附加负载 | `AttributeSets(const AttributeSet*)`、`ExtraInfos(const char*)` + `ExtraInfoSize(bytes)`、`Paths(...)` | 按元素对齐的结构化属性、定长字节附加信息或 `/` 层级路径。 |

### `Owner(false)` 与 `Owner(true)`

调用 `Dataset` 的 Setter 仅记录裸指针，不会复制底层数组；`Owner(...)` 决定了 `DatasetPtr` 析构时由谁释放这些指针：

- **`Owner(false)`（零拷贝借用）**：`Dataset` 仅借用调用方内存，析构时不执行任何释放操作。调用方必须保证底层 `std::vector`、栈数组或内存池在本次 VSAG 调用返回前始终有效。
- **`Owner(true)`（省略 `Owner` 时的默认值）**：将内存释放权移交给 `Dataset`。析构时，`Dataset` 默认使用 `delete[]` 释放挂载的数组；若通过 `Owner(true, allocator)` 指定了分配器，则调用 `allocator->Deallocate(...)` 释放。对于 `SparseVectors`、`MultiVectors` 与 `Float16MultiVectors`，每个元素内部的 `ids_`、`vals_` 或 `vectors_` 指针也会被逐一单独释放。切勿在使用 `Owner(true)` 时传入 `std::vector::data()`、栈地址或共享缓冲区的内部偏移指针。

```cpp
// 借用 std::vector 缓冲区：必须显式设置 Owner(false)
auto borrowed = vsag::Dataset::Make()
                    ->NumElements(num_vectors)
                    ->Dim(dim)
                    ->Ids(ids_vec.data())
                    ->Float32Vectors(floats_vec.data())
                    ->Owner(false);

// 将 new[] 分配的堆内存移交给 Dataset：Owner(true) 会在析构时调用 delete[]
auto* heap_ids = new int64_t[num_vectors];
auto* heap_vecs = new float[num_vectors * dim];
auto owned = vsag::Dataset::Make()
                 ->NumElements(num_vectors)
                 ->Dim(dim)
                 ->Ids(heap_ids)
                 ->Float32Vectors(heap_vecs)
                 ->Owner(true);
```

在 `pyvsag` 中，稠密索引直接传入与 `dtype` 匹配的 C 连续 NumPy 数组（`"float32"` 对应 `np.float32`，`"float16"` 对应 `np.float16`，`"bfloat16"` 对应存有原始位模式的 `np.uint16`，`"binary"` 对应按位打包的 `np.uint8`）与一维 `np.int64` ID 数组；稀疏索引传入一维 CSR 数组，`pyvsag` 会在底层调用期间自动安全借用数组内存：

```python
# 稠密向量：C 连续 (N, dim) 矩阵 + 一维 int64 ID
dense_index.build(vectors=vecs_f32, ids=ids_i64, num_elements=len(ids_i64), dim=128)

# 稀疏 CSR 向量：uint32 行偏移/词项下标 + float32 权重 + 一维 int64 ID
sparse_index.build(index_pointers=indptr_u32, indices=term_ids_u32, values=weights_f32, ids=ids_i64)
```

### 搜索结果内存布局

`KnnSearch` 与 `RangeSearch` 返回的 `DatasetPtr` 均自动设为 `Owner(true)`，离开作用域时会自行释放结果内存：

- **单条查询（`NumElements(1)`）**：`result->GetNumElements()` 为 `1`，`result->GetDim()` 为实际返回的近邻数量（当索引规模较小、过滤条件严格或设置了距离阈值时可能小于 `k`）。读取 `result->GetIds()[i]` 与 `result->GetDistances()[i]` 时，循环上限应始终使用 `result->GetDim()`。
- **批量 KNN 查询（`NumElements(B)`）**：通过 `Index::CheckFeature` 声明支持 `SUPPORT_BATCH_SEARCH` 的索引（[HGraph](../indexes/hgraph.md) 与 [IVF](../indexes/ivf.md)）返回 `B * result->GetDim()` 的行优先矩阵（`hgraph` 对未填满的槽位填充 `id = -1` 与 `+infinity`）。

## 度量语义

VSAG 在 `KnnSearch`、[范围搜索](../scenarios/query_modes.md#范围搜索)的 `radius` 阈值、JSON 顶层 `"threshold"` 截断以及[按 ID 计算距离](../scenarios/query_modes.md#按-id-计算距离)（`CalcDistanceById` / `CalcDistancesById`）中统一遵循 **“距离越小表示越相近”** 的约定，返回结果始终按距离升序排列。

| `metric_type` | 返回距离公式 | 取值范围 | 工程注意事项 |
| --- | --- | --- | --- |
| `"l2"` | `L2Sqr(q, x) = sum((q_i - x_i)^2)` | `[0, +inf)` | 直接计算欧氏距离的平方（`L2Sqr`），不做开方。返回距离、`RangeSearch` 的 `radius` 以及 `"threshold"` 均为**平方值**。 |
| `"ip"` | `1 - dot(q, x)` | `(-inf, +inf)` | 内积越大则距离越小；当 `dot(q, x) > 1` 时返回距离为**负数**。多向量 MaxSim（`simq`）对每个查询 token 的最小 `1 - dot` 求和。 |
| `"cosine"` | `1 - cosine_similarity(q, x)` | 理论值 `[0, 2]` | 内部会对向量做归一化（或缓存模长）以复用内积算子；浮点舍入误差可能使结果略微超出 `[0, 2]`。 |
| `"hamming"` | 取值不同的 bit 数 | `[0, dim]` 内的整数 | 与 `dtype: "binary"` 必须同时使用。距离是精确值，例如 `radius` 取 `3` 会保留最多相差 3 个 bit 的向量。见[二进制向量](../scenarios/binary_vector_search.md)。 |

选型与评测时需注意以下三条规则：

- **`metric_type` 创建后不可变**：距离度量在创建索引时固定，查询阶段或加载快照后均无法在 `l2`、`ip`、`cosine` 与 `hamming` 之间切换。
- **索引模态约束**：稠密索引（`hgraph`、`ivf`、`lazy_hgraph`、`pyramid`、`brute_force`）支持 `l2`、`ip` 与 `cosine`，其中 `hgraph` 与 `brute_force` 还支持用于 `"binary"` 向量的 `hamming`；稀疏索引（[SINDI_V2](../indexes/sindi_v2.md)、`sindi`）与 [SIMQ](../indexes/simq.md) 仅支持 `metric_type: "ip"`，而 [WARP](../indexes/warp.md) 支持 `ip` 与 `l2`。
- **评测真值对齐**：与其他直接输出原始内积、余弦相似度或开方欧氏距离的工具对比召回率时，需先将参考分数和过滤阈值换算为 `L2Sqr`、`1 - dot` 或 `1 - cos`。

## 量化与重排流水线

稠密索引将**输入 `dtype`**（调用方通过 `Dataset` 传入的标量类型）与**内部量化编码**（遍历与重排阶段实际存储的压缩格式，详见[量化总览](../quantization/)）解耦为两级流水线：

1. **基础量化器（`base_quantization_type`）**：将向量压缩后存入主存储，供图游走或 IVF 分桶扫描高频访问。Tier 1 推荐选项包括 `"fp32"`（32 位精确浮点）、`"fp16"`（16 位半精度）、`"sq8"` / `"sq8_uniform"`（8 位标量量化，内存约为 `fp32` 的 1/4）以及 `"rabitq"`（1 位至多比特二值量化）；Tier 2 还提供 `"bf16"`、`"sq4_uniform"`、`"pq"`、`"pqfs"`、`"saq"` 与 `"tq"` 变换链。
2. **可选高精度重排（`use_reorder: true`）**：额外保留一份高精度编码（`precise_quantization_type`，通常为驻留内存或通过 `precise_io_type` 落盘的 `"fp32"` / `"fp16"`），对粗搜候选集重新打分后再返回最终 top-`k` 结果。此外也可使用 [RaBitQ x+y Split](../quantization/rabitq_split.md)，将同一份量化码拆分为常驻内存的 `x` 位过滤码（`rabitq_bits_per_dim_base`）与按需读取的 `y` 位补充码（`rabitq_bits_per_dim_precise`，满足 `x + y <= 8`），无需额外保存浮点向量即可完成重排。

| 典型存储方案 | `index_param` 核心配置 | 内存与召回权衡 |
| --- | --- | --- |
| 单层半精度存储 | `"base_quantization_type": "fp16"` | 向量内存减半，无需训练步骤，召回率接近无损。 |
| SQ8 + FP16/FP32 重排 | `"base_quantization_type": "sq8", "use_reorder": true, "precise_quantization_type": "fp16"` | 8 位编码加速图遍历并用半精度重排恢复高召回；重排编码可放内存或 SSD。 |
| RaBitQ `x+y` 拆分重排 | `"base_quantization_type": "rabitq", "use_reorder": true, "precise_quantization_type": "rabitq", "rabitq_bits_per_dim_base": 2, "rabitq_bits_per_dim_precise": 6` | 极低内存 `x` 位粗筛配合 `y` 位补充码重排（`x + y <= 8`）。 |

### 训练要求（`Build` vs `Train` + `Add`）

无损及直接编码（`fp32`、`fp16`、`bf16`、`binary`）无需训练，创建空 `hgraph` 索引后即可直接调用 `Add`。依赖数据分布的有损量化器（`sq8*`、`sq4*`、`pq`、`pqfs`、`rabitq`、`saq`）以及基于聚类的分区索引（`ivf`）则必须先学习统计边界、码本或聚类中心：

- 调用 `Build(base)` 会利用输入数据集自动完成训练并一次性写入全部向量。
- 若需在空索引上通过 `Add` 增量写入，必须在首次 `Add` 前使用代表性样本（建议不少于 `512` 条向量）显式调用一次 `Train(sample)`，详见[一次性构建与先训练后写入](../scenarios/index_lifecycle.md#构建与训练)。

## JSON 参数结构约定

C++ 与 Python 共用同一套构建与搜索 JSON 结构（完整参数表见[索引总览](../indexes/)与[索引参数](../resources/index_parameters.md)）：

**构建 JSON**（传给 `Factory::CreateIndex("hgraph", build_json)` 或 `pyvsag.Index("hgraph", build_json)`）：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "ef_construction": 200,
        "use_reorder": true,
        "precise_quantization_type": "fp16"
    }
}
```

**搜索 JSON**（传给 `KnnSearch` / `RangeSearch`，在 `pyvsag` 中也可直接传 `dict`）：

```json
{
    "threshold": 4.0,
    "hgraph": {
        "ef_search": 100
    }
}
```

- **构建参数外层结构**：顶层放置 `"dtype"`、`"metric_type"` 与 `"dim"`（仅 `"dtype": "sparse"` 时可省略 `"dim"`，默认值为 `4096`），索引专属构建参数统一放在 `"index_param"` 子对象内。特例：[LazyHGraph](../indexes/lazy_hgraph.md) 从顶层 `"lazy_hgraph"` 对象读取 `"transition_threshold"` 与嵌套的 `"hgraph"` 配置（同时兼容 `"index_param"` 写法）。
- **搜索参数外层结构**：将查询期参数嵌套在对应索引名字段下；调用 `KnnSearch` 时还可在顶层附加可选的 `"threshold"` 浮点数，自动剔除 `distance > threshold` 的候选结果：

| 索引类型 | 搜索 JSON 键名 | 典型搜索参数示例 |
| --- | --- | --- |
| [HGraph](../indexes/hgraph.md) / [LazyHGraph](../indexes/lazy_hgraph.md) | `"hgraph"` | `{"hgraph": {"ef_search": 100, "enable_reorder": true}}` |
| [IVF](../indexes/ivf.md) | `"ivf"` | `{"ivf": {"scan_buckets_count": 32, "factor": 2.0}}` |
| [SINDI_V2](../indexes/sindi_v2.md) | `"sindi_v2"` | `{"sindi_v2": {"n_candidate": 100, "query_prune_ratio": 0.1, "term_prune_ratio": 0.2}}` |
| [SIMQ](../indexes/simq.md) | `"simq"` | `{"simq": {"coarse_k": 600, "rerank_k": 5000}}` |

## 常见约束

- **借用 C++ 缓冲区时漏写 `Owner(false)` 会触发非法释放崩溃**：`Dataset::Make()` 默认启用 `Owner(true)`；包装 `std::vector::data()`、栈内存或共享缓冲区分片时，务必显式调用 `->Owner(false)`。
- **在 `"l2"` 度量下传入未平方的距离阈值会误筛近邻**：`"l2"` 计算的是欧氏距离平方（`L2Sqr`）。向 `RangeSearch` 的 `radius` 或 `KnnSearch` 的 `"threshold"` 传参前必须先取平方（例如欧氏距离阈值为 `0.5` 时应传 `0.25`）。
- **对未训练的量化索引或 IVF 索引直接调用 `Add` 会报错**：压缩量化器（`sq8*`、`pq*`、`rabitq`、`saq`）与 `ivf` 依赖训练状态；应先用首批数据调用 `Build`，或在首次 `Add` 前显式调用 `Train`。
- **查询向量的 `dim` 或 `dtype` 与构建配置不一致会被拒绝**：查询输入必须与索引声明的 `dim` 和 `dtype` 严格匹配（C++ 中 `"float16"` 与 `"bfloat16"` 均使用 `Float16Vectors`；`pyvsag` 中需传入对应 `dtype` 的 C 连续 NumPy 数组）。

## 下一步

- [5 分钟快速上手](quickstart.md) — 运行完整的 Python 与 C++ 构建、搜索及流式序列化示例。
- [索引总览](../indexes/) — 对比 `hgraph`、`ivf`、`sindi_v2`、`simq` 及其他专用索引的适用边界。
- [量化总览](../quantization/) — 根据内存预算在 `fp16`、`sq8`、`rabitq`、`pq` 与 `saq` 之间选型。
- [过滤与混合搜索](../advanced/filtered_search.md) — 在向量检索过程中结合 ID 位图、回调函数或结构化属性过滤。
