<!-- vsag-doc
tier: 2
category: quantizer
status: specialized
languages: cpp, python
-->

# PQ FastScan（`pqfs`）

PQ FastScan（`"pqfs"`）是[乘积量化](pq.md)的 4 位 SIMD 加速变体，将每个子空间的码本固定为 `16` 个聚类中心，并把查询查找表量化为紧凑字节以利用寄存器级 SIMD shuffle 内核批量评估距离。它属于 Tier 2 专用量化器，适合追求高批处理扫描吞吐并配合精确重排的检索工作负载。

| 能力项 | 取值 |
| --- | --- |
| `base_quantization_type` | `"pqfs"`（或作为 `"tq"` `tq_chain` 的末端量化器） |
| 层级 / 状态 | Tier 2 —— 专用场景 |
| 每维比特数 | `4 * base_pq_dim / dim`（每向量 `(base_pq_dim + 1) / 2` 字节 + 共享码本 `16 * dim * 4` 字节） |
| 是否需要训练 | 是（最多采样 `65536` 条向量，逐子空间聚类 `16` 个中心） |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16` |
| 支持的距离度量 | `l2`、`ip`、`cosine` |
| 支持的索引 | [IVF](../indexes/ivf.md)（仅 `Build`）、[HGraph](../indexes/hgraph.md)、[LazyHGraph](../indexes/lazy_hgraph.md)、[Pyramid](../indexes/pyramid.md)、[BruteForce](../indexes/brute_force.md) |
| 推荐重排搭配 | `use_reorder: true` 搭配 `precise_quantization_type: "fp16"` 或 `"fp32"` |

## 何时选择

- **在 [IVF](../indexes/ivf.md) 静态构建中选择 `"pqfs"`**：IVF 倒排桶按 32 条向量交错打包 4 位编码，利用 SIMD shuffle 指令（`AVX-512`、`AVX2`、`ARM SVE` / `NEON`）并行扫描桶内候选，显著提升计算受限场景的 QPS。
- **在图索引或扁平索引中选择 `"pqfs"`**：相比相同 `base_pq_dim` 的 8 位 [`"pq"`](pq.md)，基础码体积减半、码本缩小 `16x`（或在相同字节预算下划分双倍子空间），配合 `fp16` / `fp32` 重排即可恢复精度。
- **改选 [`"pq"`](pq.md) 或 Tier 1 [RaBitQ](rabitq.md)**：需要在 IVF 构建后继续增量 `Add`、在 HGraph 上处理 `int8` 输入，或不开启重排仍要求较高粗排精度时。

## 标准配置示例

在 [IVF](../indexes/ivf.md) 中，推荐将 `"pqfs"` 桶存储与残差编码及 `fp16` 精确重排搭配：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "buckets_count": 256,
        "base_quantization_type": "pqfs",
        "base_pq_dim": 64,
        "use_residual": true,
        "use_reorder": true,
        "precise_quantization_type": "fp16"
    }
}
```

在 [HGraph](../indexes/hgraph.md) 中，同样在 `index_param` 内配置 `"base_quantization_type": "pqfs"` 与 `"base_pq_dim"`，并开启 `"use_reorder": true`。

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_pq_dim` | `int` | `1` | 等宽 4 位子空间数量（每字节打包 `2` 个子空间）。必须整除 `dim`；取 `32` 的倍数最利于对齐 SIMD 批宽。 |

子空间位宽固定为 `4` 位（每子空间 `16` 个中心），不可修改。奇数与偶数的 `base_pq_dim` 因子均受支持（单向量码长为 `(base_pq_dim + 1) / 2` 字节）。

## 工作原理

![PQ FastScan：16 向量 4 位交错块与 SIMD LUT 查表](../figures/quantization/pqfs-block.svg)

训练阶段将 `dim` 均分为 `base_pq_dim` 个子空间，最多采样 `65536` 条向量（`cosine` 先归一化）在各子空间训练 16 中心 k-means，训练开销与码本大小均显著低于 8 位 `pq`。查询阶段，VSAG 先计算各子空间到 `16` 个中心的浮点距离，再将查找表线性量化为带缩放与偏移系数的 `uint8` 表项，使其可常驻 SIMD 寄存器。在 [IVF](../indexes/ivf.md) 倒排桶中，编码按 32 条向量一组做 4 位转置交错打包，单轮寄存器查表即可同时累加 32 个候选的距离；在基于扁平存储的索引（[HGraph](../indexes/hgraph.md)、[Pyramid](../indexes/pyramid.md)、[BruteForce](../indexes/brute_force.md)）中，每字节按行紧凑存放相邻两个子空间的半字节编码。由于 16 中心码本与 8 位查表属于粗粒度近似，生产部署通常配合 `use_reorder: true` 对粗筛候选做精确重排。

## 约束与常见陷阱

- **显式配置 `base_pq_dim`**：默认值 `base_pq_dim: 1` 会把整条向量压成 4 比特（仅 `16` 个离散值）；由于每子空间仅占 4 位，常取 `dim / 2` 或 `dim / 4`（优先选择 `32`、`64`、`128` 等 `32` 的倍数），并确保 `dim % base_pq_dim == 0`。
- **IVF 使用限制**：在 [IVF](../indexes/ivf.md) 中，`"pqfs"` 仅可用作批量 `Build` 的 `base_quantization_type`，构建后不支持增量 `Add`，且不能将 `precise_quantization_type` 设为 `"pqfs"`（否则抛出 `INVALID_ARGUMENT`）。
- **高召回场景必须搭配重排**：不开启 `use_reorder: true` 时，4 位子空间量化的召回上限明显低于 `sq8`、`rabitq` 或 `saq`。

## 相关页面

- [乘积量化（`pq`）](pq.md)
- [量化变换（`tq`）](quantization_transform.md)
- [IVF](../indexes/ivf.md)
- [HGraph](../indexes/hgraph.md)
- [量化总览](./)
