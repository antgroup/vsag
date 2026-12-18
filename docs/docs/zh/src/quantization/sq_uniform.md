<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# Uniform 标量量化（SQ8 / SQ4 Uniform）

`sq8_uniform`（Tier 1 推荐默认项）与 `sq4_uniform`（Tier 2 专用项）在所有维度上共享同一组全局 `[min, max]` 量化区间。由于所有坐标共用相同的缩放步长与零点偏移，距离计算可全程停留在整数域，在归一化向量或旋转变换后的向量上提供比逐维 [`sq8`](sq.md) 更高的 SIMD 吞吐。

| 能力项 | 取值 |
| --- | --- |
| `base_quantization_type` | `"sq8_uniform"`、`"sq4_uniform"`（同样可作为 `precise_quantization_type`） |
| 分级 / 状态 | `sq8_uniform`：Tier 1 —— 推荐默认项；`sq4_uniform`：Tier 2 —— 专用项（带离群截断的 4 比特量化） |
| 每维位数 | `sq8_uniform`：`8`（约 `dim` 字节 + 标量元数据）；`sq4_uniform`：`4`（约 `ceil(dim / 2)` 字节 + 元数据） |
| 需要训练 | 是（`NEED_TRAIN` 为 `true`） |
| 支持度量 | `l2`、`ip`、`cosine` |
| 支持索引 | `hgraph`、`ivf`、`lazy_hgraph`、`pyramid`、`brute_force`（`sq8_uniform` 亦支持 `simq` 与 `warp`） |
| 推荐重排搭配 | `use_reorder: true` 配合 `precise_quantization_type: "fp16"` 或 `"fp32"`（`sq4_uniform` 高召回必选；`sq8_uniform` 可选） |

## 适用场景与选型边界

- **选用 `sq8_uniform`（Tier 1）**：面向 `cosine` 归一化向量、预归一化的 `l2` / `ip` 嵌入，或作为[量化变换](quantization_transform.md)旋转链（如 `"rom, sq8_uniform"`、`"pca, rom, sq8_uniform"`）的末端量化器。
- **选用 `sq4_uniform`（Tier 2）**：内存预算要求约 8 倍粗排压缩（每维 `0.5` 字节），希望通过 `sq4_uniform_trunc_rate` 截断尾部离群值并配合 `use_reorder: true` 恢复高召回时。
- **改选逐维 [SQ8](sq.md)**（`"sq8"`）：当原始特征各维度量纲差异悬殊，且未配置前置正交旋转变换时。

## 标准 JSON 配置示例

在 [HGraph](../indexes/hgraph.md) 上配置 Tier 1 `sq8_uniform` 配合 `fp16` 重排：

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "sq8_uniform",
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

在 HGraph 上切换到 Tier 2 `sq4_uniform` 时，可按需调整 `"sq4_uniform_trunc_rate"`：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq4_uniform",
        "sq4_uniform_trunc_rate": 0.05,
        "use_reorder": true,
        "precise_quantization_type": "fp32",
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
            vectors[i * dim + d] = static_cast<float>((i * 7 + d) % 29) * 0.03F;
        }
    }

    const std::string params = R"({
        "dtype": "float32",
        "metric_type": "cosine",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8_uniform",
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
    auto res = index->KnnSearch(query, 5, R"({"hgraph": {"ef_search": 64}})").value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

结合变换链 `"pca, rom, sq8_uniform"` 的完整可运行示例参见 `examples/cpp/501_quantization_transform.cpp`。

## 参数说明

`sq8_uniform` 没有量化器专属 JSON 参数；`sq4_uniform` 支持一项截断调优键：

| 参数 | 类型 | 默认值 | 适用范围 | 说明 |
| --- | --- | --- | --- | --- |
| `sq4_uniform_trunc_rate` | float | `0.05` | `sq4_uniform`（`hgraph`、`lazy_hgraph`） | 闭区间 `[0.0, 0.5]` 内的有限对称尾部截断比例；增大该值可裁掉极端离群坐标，为主体分布保留更精细的 4 比特步长。 |

在 `ivf`、`pyramid` 与 `brute_force` 上，`sq4_uniform` 固定使用内置默认截断比例 `0.05`。

## 工作原理

![Uniform（全局范围）与逐维标量量化对比](../figures/quantization/sq-uniform-vs-perdim.svg)

训练阶段，量化器在全部训练样本的所有坐标上统计单一全局 `[min, max]` 区间（`sq4_uniform` 会先按 `sq4_uniform_trunc_rate` 对称截断首尾分位点）。查询时，查询向量只需按同一全局网格量化一次（中点向上取整），无需保留浮点查询参与内层循环。SIMD 内核（`AVX-512`、`AVX2`、`ARM NEON`）直接在 `uint8`（`sq8_uniform`）或打包半字节（`sq4_uniform`）整数通道上完成点积累加，彻底省去逐元素浮点反量化。循环结束后，仅需用共享缩放系数、偏移量及预存的每向量码字和做一次标量补偿，即可还原出近似 `l2` 或 `ip` 浮点距离。

## 约束与常见问题

- **训练生命周期**：`NEED_TRAIN` 为 `true`。`Build` 会自动完成训练；对空索引增量 `Add` 前须先调用 `Train`（见[一次性构建与先训练后写入](../scenarios/index_lifecycle.md#构建与训练)）。
- **跨维量纲不均**：若某一个维度的数值跨度比其余维度大上百倍，会迫使所有维度共用粗糙的全局步长。此类数据请使用 `"cosine"` 归一化、前置[量化变换](quantization_transform.md)（`tq_chain: "rom, sq8_uniform"`），或改用逐维 [`sq8`](sq.md)。
- **4 比特单阶段召回上限**：单独使用 `sq4_uniform` 在高维嵌入上存在明显量化损失，生产环境建议开启 `use_reorder: true` 并搭配 `"fp16"` 或 `"fp32"` 精排。

## 相关页面

- [量化总览](./)
- [标量量化（SQ8）](sq.md)
- [量化变换（TQ）](quantization_transform.md)
