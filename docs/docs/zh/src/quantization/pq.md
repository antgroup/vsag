<!-- vsag-doc
tier: 2
category: quantizer
status: specialized
languages: cpp, python
-->

# 乘积量化（PQ）

乘积量化（`"pq"`）将每条向量切分为 `base_pq_dim` 个等宽子空间，并使用训练得到的 256 中心码本将每个子空间独立编码为 1 字节中心下标。它属于 Tier 2 专用量化器，适用于 8 位标量量化（`sq8`）仍超出内存预算的高维稠密向量检索。

| 能力项 | 取值 |
| --- | --- |
| `base_quantization_type` | `"pq"`（或作为 `"tq"` `tq_chain` 的末端量化器） |
| 层级 / 状态 | Tier 2 —— 专用场景 |
| 每维比特数 | `8 * base_pq_dim / dim`（每向量 `base_pq_dim` 字节 + 全局共享码本 `256 * dim * 4` 字节） |
| 是否需要训练 | 是（最多采样 `65536` 条向量，逐子空间聚类 `256` 个中心） |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16`（[HGraph](../indexes/hgraph.md) 同时支持 `int8`） |
| 支持的距离度量 | `l2`、`ip`、`cosine` |
| 支持的索引 | [HGraph](../indexes/hgraph.md)、[LazyHGraph](../indexes/lazy_hgraph.md)、[IVF](../indexes/ivf.md)、[Pyramid](../indexes/pyramid.md)、[BruteForce](../indexes/brute_force.md) |
| 推荐重排搭配 | `use_reorder: true` 搭配 `precise_quantization_type: "fp16"` 或 `"fp32"` |

## 何时选择

- **选择 `"pq"`**：高维向量（`dim >= 128`）需要相对 `fp32` 达到 `8x`–`32x` 的基础码压缩率（常取 `base_pq_dim = dim / 4` 或 `dim / 8`），并配合 `fp16` / `fp32` 精确存储重排恢复召回率。
- **选择 Tier 1 [RaBitQ](rabitq.md)（`x+y` 拆分）**：希望通过确定性随机旋转实现低比特压缩、免去多子空间 k-means 训练开销，或将补充码卸载到磁盘。
- **选择 [SAQ](saq.md)**：向量各主成分方差分布显著不均，期望在 `2`–`6` bit/dim 预算下通过分段动态比特分配获得更高精度。
- **选择 [PQ FastScan（`pqfs`）](pqfs.md)**：4 位子空间码本（`16` 中心）配合重排即可满足召回目标，且需要在 [IVF](../indexes/ivf.md) 倒排桶扫描中获得更高 SIMD 批处理吞吐。

## 标准配置示例

将 `"base_quantization_type"` 设为 `"pq"`，并把 `"base_pq_dim"` 配置为能够整除 `dim` 的正整数。当 `dim = 128`、`base_pq_dim = 32` 时，每条基础码仅占 `32` 字节（比 `512` 字节的 `fp32` 缩小 `16x`）：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "pq",
        "base_pq_dim": 32,
        "use_reorder": true,
        "precise_quantization_type": "fp16",
        "max_degree": 32,
        "ef_construction": 300
    }
}
```

在 [IVF](../indexes/ivf.md) 中，建议将 `"base_quantization_type": "pq"`、`"base_pq_dim"` 与 `"use_residual": true` 搭配使用，使子空间码本对桶内残差而非原始坐标编码。

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_pq_dim` | `int` | `1` | 等宽子空间数量（每子空间占 `1` 字节）。必须整除 `dim`，常取 `dim / 4` 或 `dim / 8`。 |

每个子空间固定使用 8 位码本（`256` 个聚类中心），外部 `index_param` 不支持修改子空间位宽。当 `"pq"` 作为[量化变换](quantization_transform.md)链路末端接在 `pca` 或 `mrle` 降维之后时，`base_pq_dim` 必须整除降维后的输出维度。

## 工作原理

![乘积量化：子向量切分与码本查表](../figures/quantization/pq-codebook.svg)

训练阶段（`Train` 或 `Build`），VSAG 将 `dim` 维向量均分为 `base_pq_dim` 段（每段 `subspace_dim = dim / base_pq_dim` 维），最多采样前 `65536` 条输入（`cosine` 度量先做归一化）在各子空间独立运行 256 中心 k-means。编码时，每段替换为最近中心的 1 字节编号，单条记录固定为 `base_pq_dim` 字节，全表仅维护一份 `256 * dim * 4` 字节的共享码本。查询阶段，VSAG 先为查询向量一次性构建 `base_pq_dim * 256` 个浮点分量的非对称查找表（LUT），此后评估任一候选距离只需执行 `base_pq_dim` 次查表累加。由于子空间量化有损，开启 `use_reorder: true` 后索引会使用 `fp16` 或 `fp32` 精确码对粗筛候选重打分，以低内存代价恢复 Top-K 精度。

## 约束与常见陷阱

- **务必显式设置 `base_pq_dim`**：默认值 `base_pq_dim: 1` 会把整条向量压成 1 个字节（仅 `256` 个全局中心），导致召回率严重退化；请显式设为 `dim / 4` 或 `dim / 8`，并确保 `dim % base_pq_dim == 0`（不整除会报 `INVALID_ARGUMENT`）。
- **保证充足训练样本**：每个子空间需要拟合 `256` 个中心，`Train` 或首次 `Build` 应提供至少数千条代表性向量（建议 `>= 4096` 条），避免空簇或过拟合。
- **各向异性向量分布**：当能量集中在少数坐标轴时，按原始维度直接切分子空间会浪费码本分辨率；可通过[量化变换](quantization_transform.md)前置正交旋转（`"base_quantization_type": "tq"`、`"tq_chain": "rom, pq"`）均衡各子空间方差。

## 相关页面

- [PQ FastScan（`pqfs`）](pqfs.md)
- [量化变换（`tq`）](quantization_transform.md)
- [RaBitQ](rabitq.md)
- [HGraph](../indexes/hgraph.md)
- [IVF](../indexes/ivf.md)
- [量化总览](./)
