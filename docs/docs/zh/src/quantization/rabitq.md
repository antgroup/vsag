<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# RaBitQ

`rabitq` 是 VSAG 的随机化二值与低比特量化器，默认以每维 `1` 比特编码（每条向量编码仅占 `ceil(dim / 8)` 字节，相比 [`fp32`](fp32.md) 压缩 32 倍），最高可配置至 `8` 比特。在 [HGraph](../indexes/hgraph.md)、[IVF](../indexes/ivf.md)、[LazyHGraph](../indexes/lazy_hgraph.md) 与 [Pyramid](../indexes/pyramid.md) 上，它还支持 [`x+y` 拆分存储](rabitq_split.md)：粗排遍历仅扫描 `x` 位过滤码，精排阶段再按需读取 `y` 位补充码。

| 能力项 | 取值 |
| --- | --- |
| `base_quantization_type` | `"rabitq"`（同时将 `precise_quantization_type` 设为 `"rabitq"` 并配置 `rabitq_bits_per_dim_precise` 即启用 [`x+y` 拆分](rabitq_split.md)） |
| 分级 / 状态 | Tier 1 —— 推荐默认项（极限压缩与 `x+y` 拆分检索） |
| 每维位数 | 默认 `1`（可配置 `[1, 8]`；拆分模式下满足 `x + y <= 8`） |
| 需要训练 | 是（`NEED_TRAIN` 为 `true`） |
| 支持度量 | `l2`、`ip`、`cosine` |
| 支持索引 | `hgraph`、`ivf`、`lazy_hgraph`、`pyramid`、`brute_force`（拆分模式支持 `hgraph`、`ivf`、`lazy_hgraph`、`pyramid` 与 `simq`） |
| 推荐重排搭配 | `use_reorder: true` 配合 `precise_quantization_type: "fp16"` / `"fp32"`（1 比特模式）或 `"rabitq"`（`x+y` 拆分模式） |

## 适用场景与选型边界

- **选用 1 比特 `rabitq` + `fp16` / `fp32` 重排**：需要将常驻内存的图遍历或分桶扫描编码压到极致（`dim = 768` 时仅 96 字节编码），并将精确向量保存在内存或 SSD 上（见[磁盘与低内存检索](../scenarios/disk_search.md)）。
- **选用 [RaBitQ `x+y` 拆分存储](rabitq_split.md)**（如 `3+5` 或 `2+6`）：希望整体编码控制在每维约 1 字节以内、不额外保留 `fp16` / `fp32` 副本，且支持将 `y` 位补充码落盘。
- **改选 [SQ8 Uniform](sq_uniform.md) 或 [SQ8](sq.md)**：内存足以容纳每维 1 字节的单阶段遍历编码，且更看重构建速度与低单阶段量化噪声时。
- **改选 [PQ FastScan](pqfs.md) 或 [SAQ](saq.md)**：在 2–8 比特预算下对比子空间码本量化或方差感知分段量化方案时。

## 标准 JSON 配置示例

在 [HGraph](../indexes/hgraph.md) 上配置开启快速 Hadamard 旋转（`rabitq_use_fht: true`）的 1 比特 `rabitq` 遍历与 `fp16` 精确重排：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "rabitq",
        "rabitq_use_fht": true,
        "rabitq_bits_per_dim_base": 1,
        "rabitq_bits_per_dim_query": 32,
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

将 `base_quantization_type` 与 `precise_quantization_type` 均设为 `"rabitq"` 并补充 `rabitq_bits_per_dim_precise`，即可切换为 `3+5` [`x+y` 拆分模式](rabitq_split.md)：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "use_reorder": true,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_use_fht": true,
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

### C++17 示例

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 512;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i * 13 + d) % 41) * 0.02F;
        }
    }

    const std::string params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "rabitq",
            "rabitq_use_fht": true,
            "rabitq_bits_per_dim_base": 1,
            "rabitq_bits_per_dim_query": 32,
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "max_degree": 32,
            "ef_construction": 200
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(query, 5, R"({"hgraph": {"ef_search": 100}})").value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

`x+y` 拆分模式的完整可运行程序参见 `examples/cpp/323_index_hgraph_rabitq_split.cpp`。

## 参数说明

在 `hgraph`、`ivf`、`lazy_hgraph`（`hgraph` 子对象）与 `pyramid` 的 `index_param` 顶层配置以下参数：

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `rabitq_bits_per_dim_base` | int | `1` | 标准模式下底库每维位数（`[1, 8]`）；[`x+y` 拆分模式](rabitq_split.md)下表示过滤位数 `x`。 |
| `rabitq_bits_per_dim_query` | int | `32` | 查询向量的编码位宽，仅支持 `4` 或 `32`（拆分模式必须为 `32`）。 |
| `rabitq_bits_per_dim_precise` | int | 未设置 | 基础与精确量化均为 `"rabitq"` 时启用拆分模式，指定精排补充位数 `y`（满足 `x + y <= 8`）。 |
| `rabitq_error_rate` | float | `1.9` | 拆分检索的默认下界误差正数倍率；可在 `hgraph` 与 `pyramid` 查询参数中按次覆盖。 |
| `rabitq_use_fht` | bool | `false` | 以 `O(dim log dim)` 快速 Hadamard 变换替代稠密随机正交矩阵，降低高维旋转耗时。 |
| `rabitq_pca_dim` | int | `0` | RaBitQ 内置可选 PCA 降维目标维度；`0` 表示保持原始输入维度不做 PCA。 |
| `rabitq_version` | string | `"standard"` | IVF 模式开关（`"standard"` 或 `"split"`；提供 `rabitq_bits_per_dim_precise` 时自动设为 `"split"`）。 |
| `fast_encode_rabitq` | bool | `true` | 对大于 1 比特的底库码启用 `O(rounds * dim)` CAQ 快速编码；1 比特模式忽略该项。 |
| `fast_encode_rabitq_rounds` | int | `6` | `fast_encode_rabitq: true` 时执行的 CAQ 坐标微调轮数，取值范围 `[1, 32]`。 |

在 [BruteForce](../indexes/brute_force.md) 上配置 `"base_quantization_type": "rabitq"` 时固定使用 1 比特默认参数，不暴露上述 `rabitq_*` 调优键。

## 工作原理

![RaBitQ：按坐标相对随机超平面的符号进行编码](../figures/quantization/rabitq-hyperplane.svg)

训练阶段，RaBitQ 生成随机正交旋转（开启 `rabitq_use_fht: true` 时改用固定快速 Hadamard 变换，`rabitq_pca_dim > 0` 时先训练 PCA 投影矩阵），将向量能量均匀分散到各个坐标轴。旋转后的每条向量被编码为 1 比特超平面符号位（`ceil(dim / 8)` 字节）或 `[2, 8]` 比特量化网格，并附带紧凑的模长与无偏误差修正标量。构建多比特索引且开启 `fast_encode_rabitq: true` 时，编码器采用格点初始化加固定轮数 CAQ 坐标微调，并在 HGraph 与 Pyramid 首次 `Build` 期间利用临时标量 SIMD 加速构图，随后一次性打包位平面。查询时，SIMD 内核通过按位异或 `popcount` 或字节查找表评估无偏距离估计，再经 `use_reorder: true` 对候选集精确重排以消除低比特噪声。

## PCA 评分与快照兼容性

启用内部 PCA 降维后，默认配置下的 `ip` 和 `cosine` 在保留的子空间内评分。
对于中心化变换 `T(x) = P(x - mean)`，查询向量和库向量都用 `T(x) - T(0) = Px` 计算范数。
只要保留的投影相同，丢弃分量的变化就不会影响评分。

新训练的 [RaBitQ Split](rabitq_split.md) 模型，以及启用 PCA 降维且使用 `ip` 或 `cosine`
的标准 RaBitQ 模型，每个模型增加 16 字节的版本头，单条向量的编码大小不变。
这些模型使用真实残差长度，位于质心的向量残差长度为零。

保存新模型前，请先升级所有读取端。加载无版本头的旧索引后，查询和追加写入仍沿用旧模型的范数规则，
包括 PCA 降维时使用的输入向量前缀范数。重建索引后才会使用修正后的评分。
仅合并使用相同训练模型和范数规则的分片。

## 约束与常见问题

- **1 比特模式务必开启重排**：单阶段 1 比特距离方差较大，除非已在目标数据集上确认 1 比特召回达标，否则请始终设置 `use_reorder: true` 并搭配 `"fp16"`、`"fp32"` 或 [`x+y` 拆分](rabitq_split.md)补充位。
- **各向异性数据先做旋转去相关**：对单查询延迟敏感的高维向量，建议开启 `rabitq_use_fht: true`，或结合[量化变换](quantization_transform.md)链路（如 `"pca, rom, rabitq"`）。
- **快速编码不影响快照兼容性**：`fast_encode_rabitq` 与 `fast_encode_rabitq_rounds` 仅作用于构建期多比特编码，生成的序列化快照在加载时完全兼容。

## 相关页面

- [量化总览](./)
- [RaBitQ x+y 拆分存储](rabitq_split.md)
- [量化变换（TQ）](quantization_transform.md)
- [HGraph](../indexes/hgraph.md)
