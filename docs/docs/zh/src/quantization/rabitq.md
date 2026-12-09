# RaBitQ

`rabitq` 是 VSAG 的二值 / 低比特量化器。默认模式下每个坐标用 **1 比特**
编码，给出所有内建量化器中最高的压缩率。在 HGraph、IVF 和 Pyramid 上，
`x+y` split 模式把底库码拆成 `x` 个过滤 bit 和 `y` 个 supplement bit：
图遍历或 IVF 桶扫描只使用 filter code，重排 / full-distance 阶段只额外读取
supplement bits。

![RaBitQ：按坐标相对随机超平面的符号进行编码](../figures/quantization/rabitq-hyperplane.svg)

> 实现：`src/quantization/rabitq_quantization/rabitq_quantizer.cpp`，
> 参数文件 `rabitq_quantizer_parameter.cpp`。
> split 的完整存储布局、lower bound 公式和 IO 模式见
> [RaBitQ x+y Split](rabitq_split.md)。

## 何时使用

- **最强压缩。** 1 比特码是稠密向量可能的最小存储。
- **高维嵌入**——旋转 + 二值化后仍能保留足够近邻搜索所需的几何信息。
- 配合精确重排存储（`fp16` / `fp32`）——标准做法就是 "RaBitQ + 重排"，
  因为 1 比特距离本身噪声较大。

为获得最佳精度，请同时启用 `rabitq_use_fht: true`，或者用
[量化变换](../advanced/quantization_transform.md) 链路如
`"pca, rom, rabitq"` 包一层。

## 内存代价（仅码）

- `rabitq_bits_per_dim_base = 1`：每向量 `ceil(dim / 8)` 字节。`dim = 768`
  时为 96 字节（对比 fp32 的 3072 → 小 32×）。
- HGraph、IVF 或 Pyramid 上 `rabitq_bits_per_dim_base = x` 且
  `rabitq_bits_per_dim_precise = y`：split 模式约存储
  `(x + y) * dim / 8` 字节的 RaBitQ code。例如 `3+5` 约为每向量 `dim`
  字节。

## 参数

| Key | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `pca_dim` | int | `0`（= 输入维度） | RaBitQ 内部可选的 PCA 预处理维度。`0` 表示不做 PCA 降维（`rabitq_quantizer_parameter.cpp:30-32`）。 |
| `rabitq_bits_per_dim_query` | int | `32` | 搜索时**查询**的每维位数。允许值：`4` 或 `32`（`rabitq_quantizer_parameter.cpp:38-43`）。 |
| `rabitq_bits_per_dim_base` | int | `1` | standard RaBitQ 下表示底库码每维位数；HGraph/IVF/Pyramid `x+y` split 下，这个外部 key 表示 `x`，即过滤阶段使用的 filter bits。范围 `[1, 8]`。 |
| `rabitq_bits_per_dim_precise` | int | 未设置 | HGraph/IVF/Pyramid split 模式 key。和 `base_quantization_type: "rabitq"`、`precise_quantization_type: "rabitq"` 一起出现时表示 `y`，即重排 / full-distance 阶段读取的 supplement bits。要求 `x + y <= 8`。 |
| `rabitq_error_rate` | float | `1.9` | HGraph/IVF/Pyramid split 搜索的默认 lower-bound 误差倍率；必须为有限正数，也可以在 `hgraph` 或 `pyramid` 搜索参数中按次覆盖。 |
| `use_fht` | bool | `false` | `true` 时在二值化前应用快速 Hadamard 变换旋转。以 O(dim log dim) 的廉价代价提升各向异性数据上的精度（`rabitq_quantizer_parameter.cpp:76-78`）。 |
| `fast_encode_rabitq` | bool | `true` | 对大于 1 bit 的底库码启用基于 CAQ 的快速编码；设为 `false` 时使用原有精确编码。1 bit 编码会忽略此参数。 |
| `fast_encode_rabitq_rounds` | int | `6` | CAQ 坐标微调轮数，范围 `[1, 32]`；每个坐标在每轮最多移动一级。 |

启用 `fast_encode_rabitq` 后，多 bit RaBitQ 先进行 LVQ 初始化，再执行固定轮数的
坐标微调，把码字选择复杂度从约 `O(2^B * dim * log(dim))` 降到
`O(rounds * dim)`，且不改变编码布局和查询估计器。实现参考
[SAQ](https://arxiv.org/abs/2509.12086) 中的 CAQ；在新数据集上评估质量与速度
权衡时可关闭该参数使用精确编码。两个参数仅影响构建，不影响已保存索引的加载
兼容性。VSAG 采用 clean-room 实现，不依赖采用 Apache-2.0 许可证的
[SAQ 参考仓库](https://github.com/howarlii/saq/)。


各索引页会把 RaBitQ 设置暴露为 `index_param` 顶层 key：HGraph 暴露
`rabitq_pca_dim`、`rabitq_bits_per_dim_query`、`rabitq_bits_per_dim_base`、
`rabitq_bits_per_dim_precise`、`rabitq_error_rate`、`rabitq_use_fht`；IVF
暴露 `rabitq_pca_dim`、`rabitq_bits_per_dim_query`、
`rabitq_bits_per_dim_base`、`rabitq_bits_per_dim_precise`、`rabitq_version`、
`rabitq_error_rate`、
`rabitq_use_fht`；Pyramid 为底层量化器暴露 PCA、底库/查询位数、split precise 位数、误差倍率和 FHT
相关 key。其中 `rabitq_use_fht` 是索引层对量化器内部 `use_fht` key
的别名，会由索引层重写。

`fast_encode_rabitq` 和 `fast_encode_rabitq_rounds` 同时适用于 HGraph、IVF
和 Pyramid，并会传播给 base 与 precise RaBitQ 量化器。

对于启用 split RaBitQ 和 `fast_encode_rabitq=true` 的普通首次 HGraph
或 Pyramid 构建时，索引会先把所有向量编码为逐维一个无符号字节的
scalar code，同时保存标准 RaBitQ metadata，并在独立数组中为每个
向量保存 8 字节 code sum。编码完成后才启动构图任务，使用 scalar SIMD
计算 code-code 距离。raw inner-product 内核不感知配置的 `x+y` 总位数，
量化器仍会应用对应的量化范围和中心值。构图完成后，scalar code 只执行
一次 bit-plane pack，并写入最终 filter 与 supplement 存储，不会重新执行
PCA、ROM/FHT 或 RaBitQ 量化。scalar record 与 code-sum 数组都会在
`Build` 返回前释放。总位数为 8 时，scalar 与 packed payload 大小相同；
总位数更低时会以额外构建内存换取更快的构图距离计算。

Pyramid 的首次普通 `Build`（NSW 和 ODescent）同样复用上述 scalar SIMD 构图路径，包含 `3+5` split 配置。构图使用完整 `x+y` 位码的对称距离，构建完成后一次性打包为 filter/supplement records 并释放临时存储。关闭 `fast_encode_rabitq` 会回退到原有构建路径；命中 Build Cache 的构建和后续 `Add` 不启用该临时构建模式。Pyramid 在存储已预分配且 IO 支持时并行编码，否则顺序编码；两种情况都使用 scalar SIMD 构图。可选的融合根图布局见 [Pyramid fused split](../indexes/pyramid.md#pyramid-fused-split)。

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 768,
    "index_param": {
        "base_quantization_type": "rabitq",
        "rabitq_use_fht": true,
        "rabitq_pca_dim": 0,
        "rabitq_bits_per_dim_base": 1,
        "rabitq_bits_per_dim_query": 32,
        "max_degree": 32,
        "ef_construction": 300,
        "use_reorder": true,
        "precise_quantization_type": "fp32"
    }
}
```

切换到高精度的 `x+y` split 模式：把 base 和 precise 量化都设置为 RaBitQ，
并提供 `rabitq_bits_per_dim_precise`。HGraph、IVF 和 Pyramid 会自动选择
split datacell。
下面例子中，过滤阶段使用 `x = 3` 个 filter bits，重排只读取 `y = 5` 个
supplement bits：

```json
{
    "base_quantization_type": "rabitq",
    "precise_quantization_type": "rabitq",
    "rabitq_bits_per_dim_base": 3,
    "rabitq_bits_per_dim_precise": 5,
    "rabitq_use_fht": true
}
```

## 训练

设置了 `NEED_TRAIN`。训练学习让 1 比特编码均衡的旋转与逐维统计。可选的
FHT 旋转是固定的（无需学习），因此不增加训练代价；PCA 预处理（`pca_dim
> 0`）会训练一个投影矩阵。

## 度量兼容性

`l2`、`ip`、`cosine`——全部支持。二值距离内核是对 XOR 后的码字做 popcount；
对 `ip` / `cosine`，实现还会追踪一份残差范数，使内积估计无偏。

## 实践要点

- **始终启用重排**，除非你已经验证 1 比特召回在你的数据上可接受。
  `use_reorder: true` + `precise_quantization_type: "fp32"` 是稳妥默认。
- **先旋转。** 对未归一化数据，设 `rabitq_use_fht: true`，或在 `tq` 链路
  中包含 `rom` / `fht`。
- **精度优先时用 split 模式。** HGraph/IVF/Pyramid `x+y` split 保留 `x` bit
  快速过滤路径，再添加 `y` 个 supplement bits 用于重排；相对纯 1 比特，使用
  更多总 bit 时召回明显更高。

## 相关页面

- [量化变换](../advanced/quantization_transform.md)
- [HGraph 索引](../indexes/hgraph.md)
- [RaBitQ x+y Split](rabitq_split.md)
- [量化总览](./)
