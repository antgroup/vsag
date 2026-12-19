<!-- vsag-doc
tier: 1
category: quantizer
status: recommended
languages: cpp, python
-->

# 量化

向量量化决定了 VSAG 稠密索引在内存占用、距离计算吞吐与召回率上限之间的权衡。每种稠密索引都通过**基础量化器**（`base_quantization_type`）压缩向量以加速图遍历或分桶扫描，并可选配**精确量化器**（`precise_quantization_type` 配合 `use_reorder: true`）对候选集执行高精度重排。

![量化器选择决策树：按内存预算挑选量化器](../figures/quantization/quantization-overview.svg)

如需结合数据规模、过滤通过率与内存预算联合选型，请参阅[索引与量化选型指南](../tuning/selection_guide.md)。

## 存储与检索流水线

```text
                  +---------------------+
   原始向量 ----->|  可选预处理变换     |   (TQ 链：pca / rom / fht / mrle)
                  +----------+----------+
                             |
                             v
                  +---------------------+
                  |   基础量化器        |   Tier 1: fp32 / fp16 / sq8 /
                  |                     |           sq8_uniform / rabitq (x+y)
                  |                     |   Tier 2: bf16 / sq4_uniform /
                  |                     |           pq / pqfs / saq
                  +----------+----------+
                             |
                             v
                   +-------------------+
                   |   索引存储        |   (HGraph / IVF / LazyHGraph /
                   |                   |    Pyramid / BruteForce)
                   +---------+---------+
                             |
                             v
                    图游走 / 倒排桶扫描
                             |
             +---------------+-----------------+
             |                                 |
    use_reorder: false                use_reorder: true
             |                                 |
             v                                 v
        top-k 结果                  +---------------------+
                                    | 精确量化器          |  候选重排
                                    | (fp32 / fp16 / bf16 |
                                    |  或 rabitq y-bits)  |
                                    +----------+----------+
                                               |
                                               v
                                          top-k 结果
```

`use_reorder` 与 `precise_quantization_type` 适用于所有支持重排的稠密索引（[HGraph](../indexes/hgraph.md)、[IVF](../indexes/ivf.md)、[LazyHGraph](../indexes/lazy_hgraph.md) 与 [Pyramid](../indexes/pyramid.md)）。精确编码既可常驻内存，也可通过 `precise_io_type` 落盘按需读取，详见[磁盘与低内存检索](../scenarios/disk_search.md)。

## 量化器分级目录

### Tier 1 —— 推荐默认项

新建稠密向量索引时，优先根据内存预算从 Tier 1 量化器中选择：

| `base_quantization_type` | 每维位数 | 需要训练 | 是否无损 | 核心定位与参考页 |
| --- | --- | --- | --- | --- |
| [`"fp32"`](fp32.md) | `32` | 否 | 是 | 32 位浮点精确基线，也是 `precise_quantization_type` 的默认重排存储。 |
| [`"fp16"`](fp16_bf16.md) | `16` | 否 | 近似无损 | 免训练直接减半内存，适合归一化或有界嵌入的直接检索与紧凑重排存储。 |
| [`"sq8"`](sq.md) | `8` | 是 | 否 | 逐维 8 比特标量量化（约 4 倍压缩），适合未经旋转变换的通用浮点向量。 |
| [`"sq8_uniform"`](sq_uniform.md) | `8` | 是 | 否 | 全局共享范围的 8 比特标量量化，纯整数域 SIMD 点积，适合归一化或旋转后向量。 |
| [`"rabitq"`](rabitq.md) | `1` 或 [`x+y`](rabitq_split.md) | 是 | 否 | 1 比特二值量化（约 32 倍压缩）及 [`x+y` 拆分存储](rabitq_split.md)过滤加补码检索。 |

### Tier 2 —— 专用进阶量化器

当特征动态范围极宽、内存预算压至 4 比特及以下、或需要前置正交旋转/降维变换时选用 Tier 2：

| `base_quantization_type` | 每维位数 | 需要训练 | 相比 Tier 1 的选用边界 |
| --- | --- | --- | --- |
| [`"bf16"`](fp16_bf16.md) | `16` | 否 | 未归一化特征幅值可能超出 `fp16` 上限（`±6.55e4`），需保留完整 `fp32` 指数范围。 |
| [`"sq4_uniform"`](sq_uniform.md) | `4` | 是 | 紧凑内存下的图遍历（约 8 倍压缩），支持 `sq4_uniform_trunc_rate` 离群截断并配合重排。 |
| [`"pq"`](pq.md) | `8 * pq_dim / dim` | 是 | 内存预算低于每维 4 比特时的子空间码本压缩。 |
| [`"pqfs"`](pqfs.md) | `4 * pq_dim / dim` | 是 | 4 比特 SIMD 寄存器查表乘积量化（FastScan），适合高吞吐粗排扫描。 |
| [`"saq"`](saq.md) | `1–8`（`saq_avg_bits`） | 是 | PCA 加方差感知分段坐标调整量化，在 2–8 比特区间提供更高单阶段或重排前召回。 |
| [`"tq"`](quantization_transform.md) | 取决于链路 | 取决于链路 | 通过 `tq_chain` 在末端量化器前串接 `pca`、`rom`、`fht` 或 `mrle` 预处理变换。 |

### Tier 3 —— 实验性与旧版变体

Tier 3 包含实验性低比特变体与融合存储布局。除非针对特定数据集完成了充分验证，否则不建议作为常规生产默认项：

| 变体或参数 | 标记 | 适用索引 | 定位与选型建议 |
| --- | --- | --- | --- |
| [`"sq4"`](sq.md#实验性与旧版变体tier-3) | `[Experimental]` | `hgraph`、`ivf`、`lazy_hgraph`、`pyramid`、`brute_force` | 无离群截断的逐维 4 比特标量量化；4 比特场景优先选用 Tier 2 [`"sq4_uniform"`](sq_uniform.md) 配合重排。 |
| [`"sq8_local"` / `"sq4_local"`](sq.md#local-sq4--sq8-float32-l2-ip-and-cosine) | `[Experimental]` | `hgraph`、`lazy_hgraph`、`pyramid`、`brute_force`（`float32`） | 免训练逐向量 `[min, max]` 局部标量量化，可用于直接存储或紧凑有损精排。 |
| [`rabitq_fused_*`](rabitq_split.md#实验性与旧版变体tier-3) | `[Experimental]` | `hgraph`、`pyramid`（`l2`、`ip`） | 将图邻接表与 `x+y` 拆分编码融合（`rabitq_fused_datacell`、`rabitq_fused_layout`、`rabitq_fused_train_type`）。 |

此外还有两类随数据表示自动或专用绑定的内部编码，不作为通用稠密浮点压缩模式使用：

- `"int8"`：在 [HGraph](../indexes/hgraph.md) 设置 `dtype: "int8"` 时自动启用，也可在 [SIMQ](../indexes/simq.md) 和 [WARP](../indexes/warp.md) 中作为多向量 token 量化类型。
- `"binary"`：在 [HGraph](../indexes/hgraph.md) 或 [BruteForce](../indexes/brute_force.md) 设置 `dtype: "binary"` 时自动启用，按原样存储打包后的 bit，仅支持 `"hamming"`；[二进制向量](../scenarios/binary_vector_search.md)不接受其他量化器。
- `"sparse"` 与 `"sparse_fp16"`：供 [SINDI_V2](../indexes/sindi_v2.md) 与旧版 [SINDI](../indexes/sindi.md) 存储稀疏倒排链表。

## 量化器选型步骤

1. **需要精确浮点距离或高精度重排底座：** 选用 [`fp32`](fp32.md)。
2. **希望免训练直接将向量内存减半且召回几乎无损：** 归一化或有界嵌入选 [`fp16`](fp16_bf16.md)；动态范围宽的未归一化特征选 [`bf16`](fp16_bf16.md)。
3. **目标约 4 倍压缩（每维 1 字节）：** 各维分布差异较大的原始特征选 [`sq8`](sq.md)；`cosine` 归一化向量或经旋转变换的向量选 [`sq8_uniform`](sq_uniform.md) 以获得更高 SIMD 吞吐。若需追平 `fp32` 召回率，开启 `use_reorder: true` 并搭配 `"fp16"` 或 `"fp32"` 精排。
4. **目标约 8 倍压缩（每维 0.5 字节）：** 选用 [`sq4_uniform`](sq_uniform.md)（或 `saq_avg_bits: 4` 的 [`saq`](saq.md)）并开启 `use_reorder: true`。
5. **亚字节码本或 1 比特极限压缩（每维 `<= 0.5` 字节）：** 子空间码本选 [`pqfs`](pqfs.md) / [`pq`](pq.md)；极限遍历内存选 1 比特 [`rabitq`](rabitq.md)（开启 `rabitq_use_fht: true`）配合内存或磁盘精排；若不想保留独立浮点副本，选 [`rabitq` `x+y` 拆分存储](rabitq_split.md)（如 `3+5` 或 `2+6`）。

## 训练机制与度量兼容性

上表中**需要训练**标记为“是”的量化器均设置了 `NEED_TRAIN` 标志。调用 `Build` 时会在输入批次上自动完成训练；若对空索引分批调用 `Add`，须先调用 `Train`。在 [HGraph](../indexes/hgraph.md) 与 [Pyramid](../indexes/pyramid.md) 中，量化器直接在采样原始向量上训练；在残差模式 [IVF](../indexes/ivf.md) 中，先训练分桶聚类中心，再用残差向量训练基础量化器。详见[一次性构建与先训练后写入](../scenarios/index_lifecycle.md#构建与训练)。

所有 Tier 1 与 Tier 2 量化器均支持 `"l2"`、`"ip"` 与 `"cosine"`：

- 在 `"cosine"` 度量下，VSAG 会在量化前将入库向量和查询向量归一化为单位长度；除非在支持的索引上开启 `store_raw_vector: true`，否则不会保留原始模长。
- [`rabitq`](rabitq.md) 与 [`sq8_uniform`](sq_uniform.md) 在各维度方差均衡时精度最高——建议为 RaBitQ 开启 `rabitq_use_fht: true`，或使用 [`tq`](quantization_transform.md) 旋转链（如 `"rom, sq8_uniform"`）预处理。

## 各索引暴露的量化参数

各稠密索引在 `index_param` 顶层暴露的量化选择与调优键如下：

| 索引 | `index_param` 中暴露的量化相关键 |
| --- | --- |
| [HGraph](../indexes/hgraph.md)、[LazyHGraph](../indexes/lazy_hgraph.md)（`hgraph` 子对象） | `base_quantization_type`、`precise_quantization_type`、`use_reorder`、`sq4_uniform_trunc_rate`、`base_pq_dim`、`rabitq_pca_dim`、`rabitq_bits_per_dim_query`、`rabitq_bits_per_dim_base`、`rabitq_bits_per_dim_precise`、`rabitq_error_rate`、`rabitq_use_fht`、`fast_encode_rabitq`、`fast_encode_rabitq_rounds`、`saq_avg_bits`、`saq_segment_count`、`saq_random_rotation`、`tq_chain`、`mrle_dim` 及 Tier 3 `rabitq_fused_*` |
| [IVF](../indexes/ivf.md) | `base_quantization_type`、`precise_quantization_type`、`use_reorder`、`base_pq_dim`、`rabitq_pca_dim`、`rabitq_bits_per_dim_query`、`rabitq_bits_per_dim_base`、`rabitq_bits_per_dim_precise`、`rabitq_version`、`rabitq_error_rate`、`rabitq_use_fht`、`fast_encode_rabitq`、`fast_encode_rabitq_rounds`、`saq_avg_bits`、`saq_segment_count`、`saq_random_rotation` |
| [Pyramid](../indexes/pyramid.md) | `base_quantization_type`、`precise_quantization_type`、`use_reorder`、`base_pq_dim`、`rabitq_pca_dim`、`rabitq_bits_per_dim_query`、`rabitq_bits_per_dim_base`、`rabitq_bits_per_dim_precise`、`rabitq_error_rate`、`rabitq_use_fht`、`fast_encode_rabitq`、`fast_encode_rabitq_rounds`、`saq_avg_bits`、`saq_segment_count`、`saq_random_rotation`、`tq_chain`、`mrle_dim` 及 Tier 3 `rabitq_fused_*` |
| [BruteForce](../indexes/brute_force.md) | `base_quantization_type`、`precise_quantization_type`、`base_pq_dim`（其余量化器使用内置默认参数运行） |
| [SIMQ](../indexes/simq.md)、[WARP](../indexes/warp.md) | SIMQ：`quantization_type`（`fp32`、`fp16`、`bf16`、`sq8_uniform`、`int8`）与 `rerank_quantization_type`（`fp32`、`rabitq_split`）；WARP：`base_quantization_type`（`fp32`、`fp16`、`bf16`、`sq8_uniform`、`int8`） |

## 本节页面

- **Tier 1（核心推荐）：** [FP32](fp32.md) · [半精度浮点（FP16 / BF16）](fp16_bf16.md) · [标量量化（SQ8）](sq.md) · [Uniform 标量量化（SQ8 / SQ4 Uniform）](sq_uniform.md) · [RaBitQ](rabitq.md) · [RaBitQ x+y 拆分存储](rabitq_split.md)
- **Tier 2（专用进阶）：** [乘积量化（PQ）](pq.md) · [PQ FastScan（PQFS）](pqfs.md) · [SAQ](saq.md) · [量化变换（TQ）](quantization_transform.md)
