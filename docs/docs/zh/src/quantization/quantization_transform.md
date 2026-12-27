<!-- vsag-doc
tier: 2
category: quantizer
status: specialized
languages: cpp, python
-->

# 量化变换（TQ）

量化变换（`"tq"`）通过 `tq_chain` 参数在末端量化器之前串联一个或多个线性向量变换（`pca`、`rom`、`fht`、`mrle`）。它属于 Tier 2 专用量化器，用于在图索引编码前对各向异性嵌入做正交去相关或线性降维。

| 能力项 | 取值 |
| --- | --- |
| `base_quantization_type` | `"tq"`（通过 `tq_chain` 指定变换与末端量化器） |
| 层级 / 状态 | Tier 2 —— 专用场景 |
| 每维比特数 | 降维后维度的末端量化器码长（4 字节对齐）+ 各变换阶段恢复元数据 |
| 是否需要训练 | 当 `tq_chain` 含 `pca`、`mrle` 或训练型末端量化器时需要训练 |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16` |
| 支持的距离度量 | `l2`、`ip`、`cosine` |
| 支持的索引 | [HGraph](../indexes/hgraph.md)、[LazyHGraph](../indexes/lazy_hgraph.md)、[Pyramid](../indexes/pyramid.md) |
| 推荐重排搭配 | `use_reorder: true` 搭配 `precise_quantization_type: "fp32"` 或 `"fp16"` |

## 何时选择

- **选择 `"tq"` 做正交去相关**：向量存在长尾或各向异性坐标分布时，前置随机旋转（如 `"rom, sq8_uniform"`、`"fht, sq4_uniform"` 或 `"rom, pq"`）可将方差均匀打散到各个坐标轴。
- **选择 `"tq"` 做前置降维**：高维向量希望先用 PCA（`"pca, rom, sq8_uniform"`）或距离可恢复低秩投影（`"mrle, fp32"`、`"mrle, rabitq"`）缩减维度，再交由末端量化器压缩存储。
- **直接使用独立 [RaBitQ](rabitq.md) 或 [SAQ](saq.md)**：若无需自定义变换组合，独立 RaBitQ 已内置 FHT/ROM 旋转与 `rabitq_pca_dim`，SAQ 已内置全维 PCA 与段内随机旋转。
- **注意索引范围**：[IVF](../indexes/ivf.md) 与 [BruteForce](../indexes/brute_force.md) 当前未在外部 `index_param` 中开放 `tq_chain`。

## 标准配置示例

将 `"base_quantization_type"` 设为 `"tq"`，并传入以逗号分隔、以目标量化器结尾的 `"tq_chain"`。以下 C++17 示例先用 `pca` 将 128 维向量降至 64 维，经 `rom` 随机旋转后以 `sq8_uniform` 存储基础码，并使用 `fp32` 精确副本做重排（完整示例见 `examples/cpp/501_quantization_transform.cpp`）：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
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
            "base_quantization_type": "tq",
            "tq_chain": "pca, rom, sq8_uniform",
            "rabitq_pca_dim": 64,
            "use_reorder": true,
            "precise_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 300
        }
    })";

    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    index->Build(base);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(query, 10, R"({"hgraph": {"ef_search": 100}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0] << "\n";
    return 0;
}
```

## 参数说明

### 变换链路参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `tq_chain` | `string` | 必填 | 逗号分隔的 `"<变换1>, ..., <末端量化器>"`，至少含 1 个变换器与 1 个末端量化器。 |
| `rabitq_pca_dim` | `int` | `0` | `pca` 变换器的输出维度（`0` 表示保持输入维度）；沿用历史参数键名。 |
| `mrle_dim` | `int` | `0` | `mrle` 变换器的输出维度，范围 `[0, dim]`（`0` 表示保持输入维度）。 |

末端量化器的配套参数（例如 `base_pq_dim`、`sq4_uniform_trunc_rate`、`rabitq_bits_per_dim_base` 或 `saq_avg_bits`）写在同一个 `index_param` 对象下，直接作用于变换输出维度上的末端量化器。

### 支持的变换器

| 变换器 | 输出维度 | 作用 |
| --- | --- | --- |
| `pca` | `rabitq_pca_dim`（为 `0` 时同输入维） | 主成分分析投影，在保留主要方差的同时降低维度。 |
| `rom` | 与输入维度相同 | 随机正交矩阵旋转，消除各坐标轴相关性。 |
| `fht` | 与输入维度相同 | 快速 Hadamard / KAC 伪随机旋转，高维下计算开销低于 `rom`。 |
| `mrle` | `mrle_dim`（`<= dim`，为 `0` 时同输入维） | 面向 `l2` / `ip` 的距离可恢复低秩编码；必须位于 `tq_chain` 首位。 |

### 末端量化器与常用链路配方

常规扁平存储支持将 `fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq` 和 `saq` 作为 `tq_chain` 的最后一个节点。

| 优化目标 | 推荐 `tq_chain` | 搭配说明 |
| --- | --- | --- |
| 各向异性数据去相关 | `"rom, sq8_uniform"` 或 `"fht, sq8_uniform"` | 无损旋转 + 8 位均匀标量量化；高维优先选 `fht`。 |
| 激进降维压缩 + 精确重排 | `"pca, rom, sq8_uniform"` | 设置 `rabitq_pca_dim`（如 `dim / 2`）并开启 `use_reorder: true`。 |
| 均衡乘积量化子空间能量 | `"rom, pq"` | 旋转后再按 `base_pq_dim` 切分子空间训练码本。 |
| 低秩降维 + 拆分式 RaBitQ | `"mrle, rabitq"` | [RaBitQ `x+y` 拆分存储](rabitq_split.md)唯一支持的变换链；通过 `mrle_dim` 设定维度。 |

## 工作原理

在 `Train` 或 `Build` 阶段，`TransformQuantizer` 按 `tq_chain` 顺序逐级训练变换器，并用最后一级变换的输出训练末端量化器。编码向量时，数据依次流经各变换器，末端量化器生成的对齐码字存放在记录起始偏移 `0` 处，各变换阶段产生的距离恢复元数据（如 `pca` 或 `mrle` 的残差能量项）紧随其后拼成定长记录。查询阶段，VSAG 先对查询向量执行一次完整变换链，调用末端量化器计算压缩距离，再按链路顺序结合元数据补偿还原目标度量估计值。有损变换链搭配 `use_reorder: true` 时，索引额外维护一份 `precise_quantization_type` 精确存储（`fp32` 或 `fp16`）对图搜索候选重打分；双份存储的容量评估见[内存与资源管理](../tuning/runtime_integration.md#内存与资源管理)。

## 约束与常见陷阱

- **链路语法与禁用末端类型**：`tq_chain` 至少包含两个逗号分隔节点（`>= 1` 个合法变换器 + `1` 个末端量化器）。`sq8_local`、`sq4_local`、`int8`、`sparse` 及嵌套 `tq` 不能作为末端量化器；当 `base_quantization_type != "tq"` 时传入 `tq_chain` 或 `mrle_dim` 会报 `INVALID_ARGUMENT`。
- **`mrle` 位置与拆分式 RaBitQ 限制**：`mrle` 必须是 `tq_chain` 的**第一个**节点且满足 `0 <= mrle_dim <= dim`。启用 [RaBitQ `x+y` 拆分存储](rabitq_split.md)时，仅允许精确链路 `"mrle, rabitq"`，其他带变换的拆分链路均会被拒绝。
- **降维后的子空间整除约束**：若 `tq_chain` 经 `pca` 或 `mrle` 降维后以 [`pq`](pq.md) 或 [`pqfs`](pqfs.md) 结尾，`base_pq_dim` 必须整除**降维后**的输出维度（`rabitq_pca_dim` 或 `mrle_dim`），而非原始 `dim`。
- **快照与索引合并兼容性**：兼容性检查会同时核对 `tq_chain`、`rabitq_pca_dim`、`mrle_dim` 以及末端量化器的全部参数；需要跨构建加载、克隆或合并索引时，必须保持整套变换与量化配置完全一致。

## 相关页面

- [量化总览](./)
- [Uniform 标量量化（`sq8_uniform` / `sq4_uniform`）](sq_uniform.md)
- [乘积量化（`pq`）](pq.md)
- [RaBitQ](rabitq.md)
- [RaBitQ x+y Split](rabitq_split.md)
- [HGraph](../indexes/hgraph.md)
- [Pyramid](../indexes/pyramid.md)
