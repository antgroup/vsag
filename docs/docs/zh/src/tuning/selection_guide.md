<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 索引与量化选型指南

根据向量模态、数据规模、过滤通过率与内存预算，系统化选择 VSAG 的索引类型、量化方案、存储分层以及构建与查询参数。稠密单向量检索推荐默认使用 [HGraph](../indexes/hgraph.md)（`"hgraph"`，搭配 `sq8` 遍历与 `fp16` 或 `fp32` 重排），稀疏检索推荐 [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`），多向量 MaxSim 检索推荐 [SIMQ](../indexes/simq.md)（`"simq"`）。

| 项目 | 说明 |
| --- | --- |
| 默认推荐 | 稠密向量：`"hgraph"`（`sq8` + `fp16` 重排）；稀疏向量：`"sindi_v2"`；多向量：`"simq"` |
| 支持语言 | C++17+（`include/vsag/vsag.h`）与 Python 3.10+（`pyvsag`；多向量与 `Dataset::Paths` 仅限 C++） |
| 相关文档 | [自动调优与性能评估](autotune_and_eval.md)、[在线调优与索引诊断](diagnostics.md)、[生产运行时与内核集成](runtime_integration.md) |

## 按业务负载选择索引

首先根据向量表示形式与查询访问模式确定索引族：

| 业务负载与向量模态 | 推荐索引 | 分层 | 支持的 `dtype` / `metric_type` | 选型边界 |
| --- | --- | --- | --- | --- |
| 稠密单向量，低延迟高召回在线检索 | [HGraph](../indexes/hgraph.md)（`"hgraph"`） | Tier 1 | `float32`, `float16`, `bfloat16`, `int8`；`l2`, `ip`, `cosine` | 千级至亿级向量（`64`–`4096` 维）默认首选，支持在线 `Add` / `Remove` 与磁盘重排。 |
| 稠密单向量，亿级以上高吞吐批查询或内存受限 | [IVF](../indexes/ivf.md)（`"ivf"`） | Tier 1 | `float32`, `float16`, `bfloat16`；`l2`, `ip`, `cosine` | 基于质心分桶顺序扫描，省去图边内存开销，适合批量并发扫描。 |
| 初始规模较小、后续可能增长的稠密表 | [LazyHGraph](../indexes/lazy_hgraph.md)（`"lazy_hgraph"`） | Tier 2 | `float32`, `float16`, `bfloat16`；`l2`, `ip`, `cosine` | 低于 `transition_threshold` 时走精确平铺扫描，越过阈值后原地转换为 `HGraph`。 |
| 小规模稠密表或精确召回真值基线 | [BruteForce](../indexes/brute_force.md)（`"brute_force"`） | Tier 2 | `float32`, `float16`, `bfloat16`；`l2`, `ip`, `cosine` | 零索引结构开销的穷举扫描，`fp32` 下提供 100% 召回率（适合数万行以内）。 |
| 按位打包的二进制向量（二进制描述子或 embedding） | [HGraph](../indexes/hgraph.md)（`"hgraph"`）或 [BruteForce](../indexes/brute_force.md)（`"brute_force"`） | Tier 2 | `binary`；`hamming` | 近似图检索，或面向小规模数据与真值计算的精确扫描；每行占 `ceil(dim / 8)` 字节。 |
| 稀疏词项权重向量（BM25、SPLADE、BGE-M3） | [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`） | Tier 1 | `sparse`；`ip`（`1 - inner_product`） | 按词项组织的倒排布局，倒排链与重排存储均支持纯内存或磁盘后端。 |
| 多向量词元集合（ColBERT / MaxSim），生产规模 | [SIMQ](../indexes/simq.md)（`"simq"`） | Tier 1 | `float32`, `float16`；`ip`（仅 C++） | 代表向量图粗排路由（`coarse_k`）加候选文档 MaxSim 精排（`rerank_k`）。 |
| 多向量词元集合，小规模语料或精确真值计算 | [WARP](../indexes/warp.md)（`"warp"`） | Tier 2 | `float32`, `float16`；`ip`, `l2`（仅 C++） | 多线程穷举计算全部文档的精确 MaxSim 得分，无图路由召回损失。 |
| 多租户或 `/` 层级目录隔离检索 | [Pyramid](../indexes/pyramid.md)（`"pyramid"`） | Tier 2 | `float32`, `float16`, `bfloat16`, `int8`；`l2`, `ip`, `cosine`（C++ `Dataset::Paths`） | 共享单份编码向量并按路径前缀构建独立子图，避免低占比租户跨分区空跳。 |

完整可运行示例请参考[稠密向量检索](../scenarios/dense_search.md)、[稀疏向量检索](../scenarios/sparse_search.md)、[多向量检索](../scenarios/multi_vector_search.md)、[二进制向量检索](../scenarios/binary_vector_search.md)与[多租户与分区检索](../scenarios/multi_tenant_search.md)。

### 数据规模与写入动态

根据数据写入与更新频率选择对应的索引生命周期接口（详见[索引生命周期与增量更新](../scenarios/index_lifecycle.md)）：

| 写入模式 | 推荐接口流程 | 运维要点 |
| --- | --- | --- |
| 静态或周期性全量快照重建 | `Build(base)` -> `SetImmutable()` | 在 `hgraph` 与 `pyramid` 上可启用 `"graph_type": "odescent"` 批式构图，冻结后免锁服务并发读。 |
| 持续流式写入与删除 | `Train(sample)` -> 批量 `Add` / `Remove` | 需训练的量化器先用 `>= 512` 条代表性样本调用 `Train`；`hgraph` 支持 `MARK_REMOVE` 与物理回收 `FORCE_REMOVE`。 |
| 多分片水平扩展 | `Train(sample)` -> `ExportModel()` -> `Clone()` | 各分片共享同一套量化码本与 `ivf` 质心；`hgraph` 与 `ivf` 还支持跨分片 `Merge`。 |

## 过滤选择率与多租户隔离

过滤条件应始终下推到 VSAG 检索遍历过程中执行，避免在业务层对 top-`k` 结果做后置过滤。请根据元数据形态与过滤通过率（选择率）选择机制：

| 过滤条件形态与通过率 | 过滤机制 | 支持的索引 | 适用边界与布尔极性契约 |
| --- | --- | --- | --- |
| 固定 `/` 租户或目录前缀（即使全局占比 `< 1%`） | [Pyramid](../indexes/pyramid.md)（`Dataset::Paths`）或每租户独立 `HGraph` | `pyramid`（或按租户拆分 `hgraph`） | 直接在目标租户子图内检索，消除跨租户遍历开销与低通过率召回断崖。 |
| 多字段整型/字符串结构化条件（`AND`、`OR`、`IN`、范围） | `Attribute Filter`（`"use_attribute_filter": true`） | `hgraph`、`ivf`、`brute_force` | 基于字段倒排链执行类 SQL 表达式或 `AstParse` 预解析语法树过滤。 |
| 单次查询白名单或带通过率提示的动态谓词 | `vsag::Filter` 子类（`CheckValid`、`ValidRatio`） | 全部索引（`KnnSearch` / `RangeSearch`） | **白名单极性**：`CheckValid(id) == true` 表示**保留**该 ID；`ValidRatio()` 辅助低通过率下的搜索队列扩缩。 |
| 32 位删除位图或内联 ID 黑名单 | `vsag::Bitset` 或 `std::function<bool(int64_t)>` | 全部索引（`KnnSearch` / `RangeSearch`） | **黑名单极性**：`Test(id) == true` 或 `callback(id) == true` 表示**剔除**该 ID（`Bitset` 仅限 `0 <= id < 2^32`）。 |
| 定长二进制附加元数据 | [Extra Info](../advanced/extra_info.md)（`CheckValid(const char*)`） | `hgraph`、`lazy_hgraph`、`brute_force` | 在访问候选节点时原地读取定长字节负载并执行自定义过滤。 |

混用 C++ `Bitset` / 函数回调（`true` 为剔除）与 `vsag::Filter` 或 C API（`true` 为保留）时务必核对布尔极性，详见[过滤与混合搜索](../advanced/filtered_search.md)。

## 内存预算与量化选型决策树

稠密索引通过 `base_quantization_type` 存储用于图遍历或分桶扫描的基础编码，并在开启 `"use_reorder": true` 时使用 `precise_quantization_type` 对候选集执行高精度重排。

![量化选型决策树](../figures/quantization/quantization-overview.svg)

按单向量可用内存预算（不含图边开销，`hgraph` 图边约为每向量 `4 * max_degree` 字节）自上而下选型：

| 相对 FP32 的向量内存压缩比 | 量化配置 | 单向量字节数（维度 `D`） | 召回率与延迟特征 |
| --- | --- | --- | --- |
| **1.0x**（精确基线） | `"base_quantization_type": "fp32"`，`"use_reorder": false` | 内存 `4 * D` | 无量化误差；适用于小规模表、召回真值基线或极严苛精度场景。 |
| **2.0x**（近无损压缩） | `"base_quantization_type": "fp16"`（或 `"bf16"`），`"use_reorder": false` | 内存 `2 * D` | 无需训练（`Train` 为空操作），内存减半且召回几乎无损；未归一化宽动态范围向量选 `bf16`。 |
| **2.5x–4.0x**（生产默认推荐） | `"base_quantization_type": "sq8"`（或 `"sq8_uniform"`），`"use_reorder": true` | `1 * D` 基础码 + `2 * D`（`fp16` 内存）或 SSD 重排码 | 8-bit SIMD 快速遍历（`l2`/`ip` 下 `sq8_uniform` 吞吐更高）；`fp16` 放内存可省 `1.33x`–`2.7x`，将重排码放 `async_io` SSD 可省 **4x** 内存。 |
| **约 4.0x 纯内存**（免存浮点副本） | [RaBitQ x+y Split](../quantization/rabitq_split.md)（基础与重排均设 `"rabitq"`，`3 + 5` bit，`"rabitq_bits_per_dim_query": 32`） | 内存共 `1 * D`（`3` bit 过滤码 + `5` bit 补充码） | 图遍历只读 3-bit 编码，重排合并 8-bit 完整编码，无需额外保存 `fp16`/`fp32` 副本；单查询低延迟场景可开启 `"rabitq_use_fht": true`。 |
| **8x–32x 内存缩减**（SSD 分层重排） | [RaBitQ](../quantization/rabitq.md) 1-bit 驻留内存 + SSD 重排（`precise_io_type: "async_io"`，`build_by_base: true`） | 内存约 `0.125 * D`（加元数据）；SSD `2 * D`–`4 * D` | 以极小内存容纳亿级向量，通过批量异步 SSD 读取恢复高召回率，详见[磁盘与低内存检索](../scenarios/disk_search.md)。 |

### 专用进阶量化器（Tier 2）

当上述 Tier 1 组合无法满足特定压缩比或数据分布时，可进一步评估以下 Tier 2 量化器（完整参数见[量化章节](../quantization/)）：

- **[乘积量化（`pq`）](../quantization/pq.md) 与 [PQ FastScan（`pqfs`）](../quantization/pqfs.md)**：按 `base_pq_dim`（需整除 `dim`）划分子空间训练码本；`pqfs` 采用 4-bit 打包与 SIMD 查表加速高维向量扫描。
- **[分段码字调整量化（`saq`）](../quantization/saq.md)**：结合 PCA 与方差感知分段编码（`saq_avg_bits` 取 `1`–`8`，建议从 `4` 起步），以更高的构建编码耗时换取更优的低比特精度。
- **[4-bit 均匀标量量化（`sq4_uniform`）](../quantization/sq_uniform.md)**：基础码仅占 `0.5 * D` 字节（支持 `sq4_uniform_trunc_rate` 截断极值），搭配内存 `fp16` 重排共占 `2.5 * D` 字节。
- **[量化变换链（`tq`）](../quantization/quantization_transform.md)**：在终端量化器前串联正交旋转或降维变换（如 `"tq_chain": "pca,rom,rabitq"` 或 `"fht"`），消除各向异性分布导致的低比特量化失真。

## 生产环境构建与查询检查清单

### 构建阶段检查项

1. **前置锁定 `metric_type` 与 `dim`**：`"l2"`、`"ip"`、`"cosine"` 与 `"hamming"` 在索引创建后不可更改，切换距离度量必须重建索引。
2. **设定图出度（`max_degree`）与构图队列宽度（`ef_construction`）**：在 `hgraph` 与 `pyramid` 上，`64`–`256` 维或内存紧凑场景取 `max_degree` 为 `16`–`32`；`512+` 维或 `> 0.98` 高召回场景取 `32`–`64`。`ef_construction` 通常设为 `200`–`500`（须满足 `ef_construction >= max_degree`）。
3. **设定 IVF 分桶数（`buckets_count`）**：一般取 `sqrt(N)` 至 `4 * sqrt(N)`（如百万级向量取 `1024`–`4096`，千万至亿级取 `8192`–`65536`）；超大规模语料可改用二级正交分区 `"partition_strategy_type": "gno_imi"`。
4. **控制构建并发度（`build_thread_count`）**：在创建索引**之前**调用 `vsag::Options::Instance().set_num_threads_building(n)`（`include/vsag/options.h`）或 `with pyvsag.eval.num_threads_building(n):`，并同步调整 `hgraph` `index_param` 中的 `"build_thread_count"`（默认 `100`），或通过 `vsag::Resource` 注入宿主线程池（见[内存与资源管理](runtime_integration.md#内存与资源管理)）。

### 查询阶段检查项

1. **扫描 `ef_search` 或 `scan_buckets_count`**：
   - `hgraph` 与 `pyramid` 须满足 `ef_search >= k`（常取 `max(k, 40)` 至 `10 * k`）。可使用 [AutoTune](autotune_and_eval.md#autotune) 二分搜索满足召回下限的最小 `ef_search`，并在真实流量样本上运行 `Index::Tune`（见[在线调优](diagnostics.md#在线调优)）。
   - `ivf` 通常在 `buckets_count` 的 `1%`–`5%` 区间内扫描 `scan_buckets_count`（`1 <= scan_buckets_count <= buckets_count`），开启重排时配合调整 `factor`。
2. **合并批量查询**：离线批处理或高吞吐场景下，向 `hgraph` 和 `ivf` 的 `KnnSearch` / `SearchWithRequest` 传入多行查询 `Dataset`（`NumElements(Q)`，或在 `pyvsag` 中传入二维 `(Q, dim)` 数组 / 多行 CSR 稀疏矩阵），摊薄调度开销并提升缓存局部性。
3. **隔离单次查询临时内存**：高并发 C++ 在线服务可通过 `SearchRequest::search_allocator_`（`include/vsag/search_request.h`，配合 `Index::SearchWithRequest` 或 `OpenSearchSession(query, allocator)`）传入线程局部内存池（Arena `vsag::Allocator*`），消除全局堆锁争用，详见[单次查询分配器](runtime_integration.md#单次查询分配器)。
4. **冻结只读服务实例**：C++ 侧只读查询的 `hgraph`、`pyramid`、`sindi_v2` 或 `simq` 索引在构建或加载完成后调用 `index->SetImmutable()`。

### 生产基线配置模板

以下代码展示 Tier 1 稠密检索推荐基线配置（`hgraph`，`sq8` 遍历 + `fp16` 重排、显式限制构建线程数，并在 C++ 中调用 `SetImmutable()`；完整示例见 `examples/cpp/103_index_hgraph.cpp` 与 `examples/python/103_index_hgraph.py`）。

#### Python（`pyvsag`）

```python
import json
import numpy as np
import pyvsag
from pyvsag.eval import num_threads_building

dim, n = 128, 2000
rng = np.random.default_rng(42)
vectors = rng.random((n, dim), dtype=np.float32)
ids = np.arange(n, dtype=np.int64)

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8",
        "use_reorder": True,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300,
        "build_thread_count": 8,
    },
})

with num_threads_building(8):
    index = pyvsag.Index("hgraph", build_params)
    index.build(vectors=vectors, ids=ids, num_elements=n, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=vectors[0], k=10, parameters='{"hgraph": {"ef_search": 80}}'
)
```

#### C++17

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    vsag::Options::Instance().set_num_threads_building(8);

    constexpr int64_t kNumVectors = 2000;
    constexpr int64_t kDim = 128;
    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim, 0.1F);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "cosine",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 300,
            "build_thread_count": 8
        }
    })";

    auto index_res = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }
    index->SetImmutable();

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/10, R"({"hgraph": {"ef_search": 80}})");
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }
    std::cout << "top-1 id=" << res.value()->GetIds()[0] << "\n";
    return 0;
}
```

## 下一步

- 使用[自动调优与性能评估](autotune_and_eval.md)测量召回率、延迟与内存占用，或在约束条件下自动搜索最优参数。
- 使用[在线调优与索引诊断](diagnostics.md)在运行时调用 `Index::Tune` 并排查漏召回原因。
- 阅读[生产运行时与内核集成](runtime_integration.md)接入宿主自定义内存分配器、线程池与块存储读取器。
- 在[索引](../indexes/)、[量化](../quantization/)与[索引参数](../resources/index_parameters.md)参考手册中查阅各组件完整参数表。
