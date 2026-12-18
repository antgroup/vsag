<!-- vsag-doc
tier: 2
category: quantizer
status: specialized
languages: cpp, python
-->

# SAQ（分段码字调整量化）

SAQ（`"saq"`）是面向高维稠密向量的训练型低比特量化器，融合了全维 PCA 旋转、按方差排序的 64 维分段、动态规划比特分配与码字调整量化（CAQ），算法源自论文 [SAQ: Pushing the Limits of Vector Quantization through Code Adjustment and Dimension Segmentation](https://arxiv.org/abs/2509.12086)。它属于 Tier 2 专用量化器，适用于在相同低比特预算下追求比均匀位宽量化更高精度的内存受限场景。

| 能力项 | 取值 |
| --- | --- |
| `base_quantization_type` | `"saq"`（或作为 `"tq"` `tq_chain` 的末端量化器） |
| 层级 / 状态 | Tier 2 —— 专用场景 |
| 每维比特数 | `saq_avg_bits` 取值 `[1.0, 8.0]`（默认 `4.0`）+ 固定 `12` 字节记录头开销 |
| 是否需要训练 | 是（至少需要 `2` 条训练向量；最多均匀采样 `65536` 条拟合 PCA 与分段方案） |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16` |
| 支持的距离度量 | `l2`、`ip`、`cosine` |
| 支持的索引 | [HGraph](../indexes/hgraph.md)、[LazyHGraph](../indexes/lazy_hgraph.md)、[IVF](../indexes/ivf.md)、[Pyramid](../indexes/pyramid.md)、[BruteForce](../indexes/brute_force.md) |
| 推荐重排搭配 | `use_reorder: true` 搭配 `precise_quantization_type: "fp32"` 或 `"fp16"` |

## 何时选择

- **选择 `"saq"`**：高维嵌入向量（`dim >= 128`，常见 `256`–`1536` 维）各主成分方差高度不均，需要在 `2`–`6` bit/dim 预算内通过动态分段位宽分配取得优于固定位宽量化的召回率。
- **选择 Tier 1 [RaBitQ](rabitq.md)（`x+y` 拆分）**：希望免去 `O(dim^2)` 全维 PCA 训练开销以加快建库速度，或需要将过滤码常驻内存、补充码卸载至磁盘（见 [RaBitQ x+y Split](rabitq_split.md)）。
- **选择 [Uniform 标量量化（`sq4_uniform` / `sq8_uniform`）](sq_uniform.md)**：向量各轴分布已较均衡，且优先关注最低编码耗时。

## 标准配置示例

建议从 `saq_avg_bits: 4`、自动分段（`saq_segment_count: 0`）与段内随机旋转（`saq_random_rotation: true`）起步。完整的 C++ 构建与检索示例见 `examples/cpp/502_quantization_saq.cpp`：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "saq",
        "saq_avg_bits": 4,
        "saq_segment_count": 0,
        "saq_random_rotation": true,
        "use_reorder": true,
        "precise_quantization_type": "fp32",
        "max_degree": 32,
        "ef_construction": 400
    }
}
```

[HGraph](../indexes/hgraph.md)、[IVF](../indexes/ivf.md)（开启 `use_residual: true` 时在残差上训练 SAQ）和 [Pyramid](../indexes/pyramid.md) 均在 `index_param` 中开放上述三个 `saq_*` 参数；[BruteForce](../indexes/brute_force.md) 支持以内置默认参数启用 `"base_quantization_type": "saq"`。

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `saq_avg_bits` | `float` | `4.0` | 每维平均目标位数，范围 `[1.0, 8.0]`。总记录长度与同位宽多比特 RaBitQ 对齐（含 `12` 字节头；每段占 `8` 字节元数据）。 |
| `saq_segment_count` | `uint64` | `0` | `0` 由动态规划自动决定分段数与 64 维边界；正整数显式指定等距 64 维对齐的分段数量。 |
| `saq_random_rotation` | `bool` | `true` | 在每个分段内施加确定性伪随机正交旋转，均衡段内各坐标轴幅值。 |

每个分段会在固定记录长度预算内占用 `8` 字节元数据（包含调整后的缩放因子与度量相关的平方范数），因此分段越多，留给量化码字的净比特数越少。位平面记录总宽度在训练前即已固定，不会因训练出的分段方案改变内存或磁盘布局。

## 工作原理

训练阶段，SAQ 先拟合全维 PCA 正交矩阵并按主成分方差递减排列维度（`l2` 使用训练均值中心化，`cosine` 先以双精度归一化，`ip` 与 `cosine` 均按未中心化二阶矩统计能量），随后通过动态规划在 64 维边界上切分维度并为每段分配 `1`–`13` 位的最优位宽。每个分段依次执行固定种子的段内正交旋转（`saq_random_rotation`）、对称标量量化以及 CAQ 坐标迭代微调，再按位平面打包为定长记录。查询阶段，VSAG 仅对查询向量做一次投影并构建字节查找表，使用四候选批量 SIMD 位平面内核（`AVX-512` / `AVX2` / 通用回退）直接扫描编码，无需还原 `float32` 向量。在 `l2` 阈值扫描中，内核按方差从高到低依次累加各段非负距离，一旦部分和超过当前搜索上界即可提前剪枝终止。

## 约束与常见陷阱

- **至少两条训练向量**：首次 `Train`、`Build` 或首批 `Add` 至少需要输入 `2` 条向量以计算 PCA 方差；训练完成后即可通过 `Add` 单条增量写入。
- **全维 PCA 空间开销与采样**：持久化 PCA 矩阵占用 `O(dim^2)` 空间；训练时最多确定性均匀采样 `65536` 条向量拟合 PCA 与分段方案，但全部输入向量仍会完整编码入库。
- **预算不足导致显式分段失败**：当显式设置较大的正整数 `saq_segment_count` 时，若 `saq_avg_bits` 总预算不足以容纳各段 `8` 字节元数据与至少 1 位码字，训练将直接报错；常规场景建议保持 `saq_segment_count: 0`。
- **序列化与零范数约定**：快照完整保存 PCA 矩阵、`l2` 投影均值、分段位宽与段内旋转矩阵（加载不重训），未训练的空 HGraph / Pyramid 索引也可正常往返序列化。`cosine` 度量下若任一向量为零范数，距离固定定义为 `1.0`。

## 相关页面

- [RaBitQ](rabitq.md)
- [量化变换（`tq`）](quantization_transform.md)
- [HGraph](../indexes/hgraph.md)
- [IVF](../indexes/ivf.md)
- [Pyramid](../indexes/pyramid.md)
- [量化总览](./)
