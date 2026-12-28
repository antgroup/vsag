<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# 标量量化（SQ8）

`sq8` 利用训练阶段统计的逐维 `[min, max]` 区间，将每个向量坐标独立从浮点数映射为 8 位无符号整数。相比 [`fp32`](fp32.md)，它将向量编码存储压缩至 1/4，同时能够适应不同维度之间悬殊的数值尺度。

| 能力项 | 取值 |
| --- | --- |
| `base_quantization_type` | `"sq8"`（同样可作为 `precise_quantization_type`；Tier 3 变体：`"sq4"`、`"sq8_local"`、`"sq4_local"`） |
| 分级 / 状态 | Tier 1 —— 推荐默认项（`sq8`） |
| 每维位数 | `8`（每条向量 `dim` 字节，外加全局共享的 `8 * dim` 字节范围元数据） |
| 需要训练 | 是（`sq8` / `sq4` 的 `NEED_TRAIN` 为 `true`；`sq8_local` / `sq4_local` 为 `false`） |
| 支持度量 | `l2`、`ip`、`cosine` |
| 支持索引 | `hgraph`、`ivf`、`lazy_hgraph`、`pyramid`、`brute_force` |
| 推荐重排搭配 | `use_reorder: true` 配合 `precise_quantization_type: "fp16"` 或 `"fp32"`（若单阶段 `sq8` 召回已达标也可关闭重排） |

## 适用场景与选型边界

- **选用 `sq8`**：当各维度取值范围差异较大（例如未归一化特征或各向异性嵌入）且目标约 4 倍内存压缩时，作为通用默认选项。
- **改选 [SQ8 Uniform](sq_uniform.md)**（`"sq8_uniform"`）：当各维度范围相近（如 `cosine` 归一化向量，或经过[量化变换](quantization_transform.md)旋转后的向量）且希望利用纯整数域 SIMD 内核提升距离吞吐时。
- **改选 [SQ4 Uniform](sq_uniform.md)**（`"sq4_uniform"`）：当内存预算要求约 8 倍压缩（每维 `0.5` 字节），需借助 `sq4_uniform_trunc_rate` 截断离群值并配合 `use_reorder: true` 时。
- **改选 [FP16](fp16_bf16.md)**：当免训练直接写入或 16 位浮点精度比每维再省 1 字节更重要时。

## 标准 JSON 配置示例

在 [HGraph](../indexes/hgraph.md) 上使用 `sq8` 进行图遍历，并搭配 `fp16`（或 `fp32`）精确重排：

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
            vectors[i * dim + d] = static_cast<float>((i + d) % 37) * 0.05F;
        }
    }

    const std::string params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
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

## 参数说明

`sq8` 没有量化器专属 JSON 参数，仅通过 `"base_quantization_type": "sq8"` 或 `"precise_quantization_type": "sq8"` 启用。

## 工作原理

![标量量化：按逐维 [min, max] 范围将坐标映射到 2^b 个 bin 之一](../figures/quantization/sq-axis.svg)

训练阶段，`sq8` 扫描采样向量（`metric_type` 为 `"cosine"` 时先做单位归一化），为每个维度 `i` 独立记录 `[min_i, max_i]` 区间。入库时，每个坐标被线性缩放到 `[0, 255]` 并四舍五入至最近整数（中点向上取整），紧凑存储为每条向量 `dim` 字节。检索时，SIMD 内核根据共享的 `8 * dim` 字节范围表将整数码还原为缩放浮点数，与 `float32` 查询向量计算 `l2` 或 `ip` 距离。逐维保留独立动态范围使窄范围维度不会受宽范围维度牵连而损失 256 级分辨率，以略高于 [`sq8_uniform`](sq_uniform.md) 的解码计算换取未旋转数据上更稳健的精度。

## 约束与常见问题

- **训练生命周期**：`NEED_TRAIN` 为 `true`。调用 `Build` 时会自动训练；若对空索引分批调用 `Add`，须先在代表性样本上调用 `Train`（见[一次性构建与先训练后写入](../scenarios/index_lifecycle.md#构建与训练)）。
- **重尾离群值影响**：未截断的极端离群值会拉宽对应维度的 `[min_i, max_i]` 跨度，降低主体区间的量化分辨率。重尾分布数据建议先通过[量化变换](quantization_transform.md)旋转（如 `"rom, sq8_uniform"`）。

## 实验性与旧版变体（Tier 3）

### 逐维 4 比特标量量化（`sq4`）`[Experimental]`

`"sq4"` 采用相同的逐维 `[min_i, max_i]` 网格，将每个坐标编码为 4 比特（`16` 级量化，每条向量 `ceil(dim / 2)` 字节，`NEED_TRAIN: true`），支持 `hgraph`、`ivf`、`lazy_hgraph`、`pyramid` 与 `brute_force`。由于 `"sq4"` 不提供离群值截断参数，单阶段量化失真显著高于 8 比特编码；使用时务必搭配 `use_reorder: true`，或优先改用 Tier 2 [`"sq4_uniform"`](sq_uniform.md)（支持 `sq4_uniform_trunc_rate`）。

<a id="local-sq4--sq8-float32-l2-ip-and-cosine"></a>
### 逐向量局部标量量化（`sq4_local` / `sq8_local`）`[Experimental]`

`"sq8_local"` 与 `"sq4_local"` 为每条向量单独计算 `[min, max]` 范围，无需跨样本训练共享边界。两者支持在 `dtype: "float32"` 且 `metric_type` 为 `"l2"`、`"ip"` 或 `"cosine"` 的 `hgraph`、`lazy_hgraph`、`pyramid` 与 `brute_force` 中作为 `base_quantization_type`，或在启用 `use_reorder: true` 时作为紧凑有损 `precise_quantization_type`（例如 RaBitQ 粗排遍历加 `sq4_local` 精排）：

```json
{
    "dtype": "float32",
    "metric_type": "cosine",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "rabitq",
        "use_reorder": true,
        "precise_quantization_type": "sq4_local",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

| 类型 | 标记 | 量化级数 | 记录布局与负载 | 每条向量字节数 |
| --- | --- | --- | --- | --- |
| `"sq8_local"` | `[Experimental]` | `256` | 4 字节 `float32` `min` + 4 字节 `float32` `scale` + `dim` 个无符号字节 | `dim + 8` |
| `"sq4_local"` | `[Experimental]` | `16` | 4 字节 `float32` `min` + 4 字节 `float32` `scale` + 低/高半字节打包编码 | `ceil(dim / 2) + 8` |

`sq8_local` 与 `sq4_local` 的调用约定：

- **免训练**：`NEED_TRAIN` 为 `false`；每条向量在编码时即时计算自身的 `min` 与 `scale = (max - min) / (2^bits - 1)`，查询向量保持 `float32`。
- **输入校验**：仅接受 `dtype: "float32"` 与有限浮点数（拒绝 `NaN`、`Inf`、其他 `dtype` 以及 `tq` 变换包裹）；常量向量使用零步长与零编码。
- **度量语义**：`l2` 计算 `float32` 查询与重建向量的平方欧氏距离；`ip` 计算 `1 - dot(query, decoded)`；`cosine` 在编码入库向量和评估查询前分别做单位归一化并计算 `1 - dot`，解码后不再二次归一化。
- **持久化与 `Tune`**：索引序列化完整保留基础与精排局部编码；`Index::Tune` 仅在索引保留了原始向量或 `fp32` 编码时可转换生成局部编码。由于局部编码为有损存储（尤其是 16 级的 `sq4_local`），上线前请在实际业务数据上验证召回率。

## 相关页面

- [量化总览](./)
- [Uniform 标量量化（SQ8 / SQ4 Uniform）](sq_uniform.md)
- [量化变换（TQ）](quantization_transform.md)

### 共用编码的 local SQ4 粗排与 SQ8 精排

HGraph 可在同一份 local SQ8 编码上做 SQ4 粗排和 SQ8 精排。设置 `base_quantization_type: "sq4_local_shared"`、`precise_quantization_type: "sq8_local"`、`use_reorder: true`、`ignore_reorder: false`。仅支持稠密 float32 的 L2、IP、cosine；不能搭配其他精排量化器或从基础存储精排。此共享视图不支持 Tune。

```json
{"dtype":"float32","metric_type":"l2","dim":128,
 "index_param":{"base_quantization_type":"sq4_local_shared",
                "precise_quantization_type":"sq8_local","use_reorder":true,
                "max_degree":32,"ef_construction":300}}
```

每个向量仅保存一条 `dim + 8` 字节的 SQ8 local 记录。粗排将每个 8-bit 编码换算为 `floor((code8 + 8) / 17)`，等价于对 `code8 / 17` 四舍五入；精排直接使用原始字节。粗排使用同一个最小值与 17 倍 SQ8 步长重建向量。这样省去独立 SQ4 记录，但粗排解码需要额外计算。浮点舍入可能使临界值附近的编码与独立 `sq4_local` 有差异。
