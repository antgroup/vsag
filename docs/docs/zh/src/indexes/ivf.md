# IVF

![IVF：基于 k-means 中心的 Voronoi 分桶，仅扫描距离 q 最近的 scan_buckets_count 个桶，并支持可选的精排](../figures/indexes/ivf-overview.svg)

IVF（Inverted File，倒排索引）是 VSAG 的 **分桶式** 索引。它在构建时将语料聚类成若干桶，
查询时只扫描与查询距离最近的若干个桶的中心对应的倒排列表，把 O(N) 的线性扫描降为
O(N · `scan_buckets_count` / `buckets_count`)，并通过这两个参数在召回与延迟之间进行权衡。

与图索引相比，IVF 在召回上略有损失，但换来了更低的内存开销、更高的批量吞吐以及更简单的
切片方式——因此在语料非常大（数亿及以上）、内存紧张、或查询可天然并行化的场景中，
IVF 通常是一个更合适的默认选择。

- 源码：`src/algorithm/ivf.{h,cpp}`、`src/algorithm/ivf_parameter.{h,cpp}`
- 示例：[`examples/cpp/106_index_ivf.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/106_index_ivf.cpp)

## 工作原理

1. **聚类。** 在数据集的采样上运行 k-means（或随机采样，`ivf_train_type: "random"`）
   得到 `buckets_count` 个中心（centroid）。
2. **分配。** 每条向量被写入距离最近的中心对应的倒排列表，以配置的粗量化
   （`base_quantization_type`）存储；可选地再保留一份高精度副本（`use_reorder: true`）
   用于精排。
3. **检索。** 查询时先计算查询向量与所有中心的距离，选出最近的 `scan_buckets_count`
   个桶；然后只在这些桶内对向量打分。启用精排时，`factor` 控制从粗排阶段多取多少候选
   再送入精排器重打分。

此外还有一种 **GNO-IMI** 策略（`partition_strategy_type: "gno_imi"`），它把空间按两组
正交中心划分（`first_order_buckets_count` × `second_order_buckets_count`），在超大规模
语料上能得到更精细的分区。

## 快速开始

```cpp
#include <vsag/vsag.h>

std::string params = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "buckets_count": 256,
        "base_quantization_type": "sq8",
        "partition_strategy_type": "ivf",
        "ivf_train_type": "kmeans"
    }
})";
auto index = vsag::Factory::CreateIndex("ivf", params).value();

// 构建索引。
auto base = vsag::Dataset::Make();
base->NumElements(n)->Dim(128)->Ids(ids)->Float32Vectors(data)->Owner(false);
index->Build(base);

// 执行检索。
auto query = vsag::Dataset::Make();
query->NumElements(1)->Dim(128)->Float32Vectors(q)->Owner(false);
auto result = index->KnnSearch(
    query, /*topk=*/10,
    R"({"ivf": {"scan_buckets_count": 16}})").value();
```

## 支持的输入数据类型

当前公开的 `Build`、`Add` 和检索路径接收通过 `Dataset::Float32Vectors` 提供的 FP32 向量，`dtype` 应设为 `"float32"`。`base_quantization_type` 选择的是内部编码和存储，不会使 API 接受 FP16/BF16 输入。创建 IVF 索引时不支持 `dtype: "int8"`。

## 构建参数

构建参数放在 `index_param` 下。完整列表请见 [索引参数](../resources/index_parameters.md)。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `partition_strategy_type` | string | `"ivf"` | 分桶策略：`ivf`（单层）或 `gno_imi`（双层正交） |
| `buckets_count` | int | `10` | 倒排列表数量（`ivf` 策略下生效） |
| `first_order_buckets_count` | int | `10` | 第一级桶数（`gno_imi` 策略下生效） |
| `second_order_buckets_count` | int | `10` | 第二级桶数（`gno_imi` 策略下生效） |
| `ivf_train_type` | string | `"kmeans"` | 中心训练方式：`kmeans`、`e_means`（mini-batch EMA 聚类，[arXiv:2611.09501](https://arxiv.org/abs/2611.09501)，仅 `partition_strategy_type: "ivf"` 支持）、`kmedoids`（真实文档作为中心，仅支持 FP32 和 `partition_strategy_type: "ivf"`）或 `random` |
| `e_means_epochs` | int | `3` | 训练采样的遍历轮数（`ivf_train_type: "e_means"` 时生效）。 |
| `kmeans_iter_count` | int | `25`（`ivf`）、`30`（`gno_imi`） | KMeans 质心训练的迭代次数（`ivf_train_type: "kmeans"` 时生效）。越大桶划分质量越好，构建越慢。 |
| `enable_gpu_build` | bool | `false` | 构建时使用 CUDA 后端（`ivf` 策略下生效），参见 [GPU 加速构建](#gpu-加速构建) |
| `gpu_device_id` | int | `0` | CUDA 设备序号（`ivf` 策略下生效）；机器上不存在该序号时构建留在 CPU |
| `gpu_memory_budget` | int | `0` | 设备工作集的字节上限（`ivf` 策略下生效）；`0` 表示按设备空闲显存推导 |
| `gpu_min_work_threshold` | int | `0` | 值得下放的最小 `count * buckets_count * dim`（`ivf` 策略下生效）；`0` 表示使用标定的默认值 |
| `base_quantization_type` | string | `"fp32"` | `fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`、`saq` —— 各量化器细节见[量化章节](../quantization/) |
| `base_pq_dim` | int | `1` | PQ 子空间维度。仅在 `base_quantization_type` 为 `pq` 或 `pqfs` 时有效。必须整除 `dim`。 |
| `rabitq_pca_dim` | int | `0` | `base_quantization_type: "rabitq"` 时可选的 PCA 预处理维度 |
| `rabitq_bits_per_dim_query` | int | `32` | `rabitq` 查询每维位数；允许值为 `4` 或 `32` |
| `rabitq_bits_per_dim_base` | int | `1` | `rabitq` 底库存储码每维位数；允许范围为 `[1, 8]` |
| `rabitq_bits_per_dim_precise` | int | 未设置 | 启用 RaBitQ split storage 并设置补充码（`y`）位数；`rabitq_bits_per_dim_base` 表示过滤码（`x`）位数，且 `x + y <= 8` |
| `rabitq_version` | string | `"standard"` | `rabitq` 布局：`"standard"`、`"split"` 或 `"split_1bit_7bit"`。`"split"` 与 `"split_1bit_7bit"` 互为别名。取值选择 RaBitQ 编码版本：`"standard"` 为单编解码 RaBitQ，`"split"` 为分离式 filter+supplement。 |
| `rabitq_error_rate` | float | `1.9` | `rabitq` 编码的正数误差预算参数 |
| `rabitq_use_fht` | bool | `false` | `rabitq` 二值化前是否启用 FHT 旋转 |
| `fast_encode_rabitq` | bool | `true` | 多 bit `rabitq` 是否使用 CAQ 快速构建；设为 `false` 时使用精确编码 |
| `fast_encode_rabitq_rounds` | int | `6` | CAQ 微调轮数，允许范围 `[1, 32]` |
| `use_residual` | bool | `false` | 是否相对所属 IVF bucket centroid 编码残差 `x-c`。 普通 RaBitQ 启用残差时必须保留原始维度，请省略 `rabitq_pca_dim` 或关闭降维。 |
| `saq_avg_bits` | float | `4.0` | SAQ 每维平均记录位预算，范围 `[1, 8]` |
| `saq_segment_count` | int | `0` | SAQ 分段数；`0` 表示动态选择边界 |
| `saq_random_rotation` | bool | `true` | 在每个 SAQ 分段内使用独立正交旋转 |
| `base_file_path` | string | `"./default_file_path"` | IO 类型为磁盘后端时的文件路径 |
| `base_cache_total_size` | int | `268435456` | base IO 后端的读缓存大小（字节） |
| `precise_file_path` | string | `"./default_file_path"` | 精排 IO 为磁盘后端时的文件路径 |
| `precise_cache_total_size` | int | `268435456` | 精排 IO 后端的读缓存大小（字节） |
| `use_route_graph` | bool | `true` | 为 `ivf` 质心扫描启用路由图；`gno_imi` 忽略 |
| `buckets_per_data` | int | `1` | 每个向量分配到的桶数。当 `precise_codes_layout` 为 `bucket` 或使用 RaBitQ split 存储时必须为 `1`。 |
| `use_attribute_filter` | bool | `false` | 启用基于属性的过滤（参见 [过滤与混合搜索](../advanced/filtered_search.md)） |
| `thread_count` | int | `1` | 构建时的内部线程池大小 |
| `train_sample_count` | int | `max(65536, 64*buckets_count)` | 训练采样数量。必须 ≥ 512。 |
| `graph_build_threshold` | int | `0` | 每个桶中向量数超过此值时构建桶内图（度固定为 64）。RaBitQ split 存储要求此值为 `0`。 |
| `base_enable_read_cache` | bool | `false` | 启用 base IO 后端的读缓存 |
| `precise_enable_read_cache` | bool | `false` | 启用精排 IO 后端的读缓存 |
| `use_reorder` | bool | `false` | 是否保留高精度副本用于精排 |
| `precise_quantization_type` | string | `"fp32"` | 精排量化类型（`use_reorder: true` 时使用） |
| `precise_codes_layout` | string | `"flat"` | 精排 codes 的存储布局：`"flat"` 保持旧的一向量一码布局；`"bucket"` 在 basic posting 的相同 bucket 和 offset 保存高精度 code |
| `base_io_type` | string | `"memory_io"` | 粗排向量的存储后端；以 liburing 构建时支持 `uring_io` |
| `base_supplement_io_type` | string | 未设置 | RaBitQ split 补充码可选的 IO 后端 |
| `base_supplement_file_path` | string | 自动派生 | 磁盘型 RaBitQ 补充码可选的文件路径 |
| `precise_io_type` | string | `"block_memory_io"` | 精排向量的存储后端（`memory_io`、`block_memory_io`、`mmap_io`、`buffer_io`、`async_io`、`uring_io`、`reader_io`） |

设为 `ivf_train_type: "kmedoids"` 时，单查询 KNN 若提供 `distance_batch_func_`，会按 `distance_batch_size_` 分批对所有 medoid 文档 ID 打分，选出分数最低的 `scan_buckets_count` 个桶（同分按桶号排序），再用同一回调给桶内候选打分。显式指定 `bucket_ids_` 时跳过回调选桶；无回调或其他训练方式仍按向量距离选桶。查询过滤器不影响选桶时的 medoid 打分。即使使用单独训练或导出的模型，也要保证所有 medoid ID 可打分。删除或重命名 medoid ID 会被拒绝。

`precise_codes_layout: "bucket"` 要求 `use_reorder: true`，支持 `memory_io`、
`block_memory_io`、`buffer_io`、`async_io` 和 `uring_io`
（需要构建环境支持 io_uring）。不支持 `mmap_io` 和 `pqfs` 精排量化。bucket 布局当前
要求 `buckets_per_data: 1`；一个向量分配到多个 bucket 的配置会被拒绝。

对于 `flat` 和 `bucket` 两种布局，序列化后的精排 codes 都可以通过外部 `Reader`
只读加载。向 `Index::Load` 传入 `precise_io_type: "reader_io"` 和 `precise_reader`。
`flat` 布局的 reader 必须恰好对应 `high_precision_codes` block payload，`bucket` 布局
则必须对应 `ivf_precise_bucket` block payload。启用 `precise_enable_read_cache` 后，
`reader_io` 会使用通用读缓存。

```cpp
vsag::LoadParameters load_parameters;
load_parameters.Set("precise_io_type", "reader_io")
    .Set("precise_enable_read_cache", true)
    .Set("precise_cache_total_size", 256ULL * 1024 * 1024)
    .SetReader("precise_reader", precise_codes_reader);
auto loaded = vsag::Index::Load(stream, load_parameters).value();
```

`reader_io` 是加载与查询阶段的只读放置策略。构建时应使用可写的 precise IO，序列化后
再在查询服务加载索引时绑定外部 reader。

`buckets_count` 的经验值一般为 `sqrt(N)` ~ `4 * sqrt(N)`，其中 `N` 是语料规模。

### GPU 加速构建

构建 IVF 索引的开销主要在两处：把训练样本聚类成中心点，以及随后把每条底库
向量分配到桶。聚类量随 `buckets_count` 增长，因为样本量也随之增长
（`train_sample_count` 默认为 `max(65536, 64 * buckets_count)`），而
`ivf_train_type: "kmeans"` 下仅播种一步就是
`O(buckets_count * train_sample_count * dim)` 且为单线程。

当 VSAG 以 `ENABLE_CUDA=ON` 构建时，这两处都可以交给 CUDA 设备。设置
`enable_gpu_build` 即可开启：

```json
{
    "buckets_count": 4096,
    "base_quantization_type": "fp32",
    "partition_strategy_type": "ivf",
    "ivf_train_type": "kmeans",
    "enable_gpu_build": true,
    "gpu_device_id": 0
}
```

有四个环节在设备上执行：聚类内部的 k-means++ 播种、最近中心赋值、中心累加，
以及之后把底库向量分配到桶。`ivf_train_type: "random"` 不做聚类，因此只有
最后一项对它生效。

这四个设置只作用于 `ivf` 分区策略。在 `partition_strategy_type: "gno_imi"` 下
它们会被接受但忽略，与表中其他按策略生效的参数一致，该构建全程留在主机。

**范围。** 只有构建过程改变。检索不受影响：查询仍走图路由，那正是单条查询合适的
形状。四个设置会像其他构建参数一样记入索引 footer，因此两次在其他方面相同的构建
并非逐字节相同；但加载时的兼容性检查会忽略它们：开启后端构建出的索引可以载入任何
其他配置的读取端，包括没有 GPU 的机器，之后按该读取端自己的配置运行。质心与主机
构建的结果可能有细微差异：两条路径的随机选择都来自调用方的随机源，但设备用原子加
对每个簇求和，顺序不固定。

**回退。** 某一环节放弃时由主机接手，过程静默，结果与关闭后端的构建一致。以下情况
会发生回退：VSAG 未启用 CUDA 编译、机器上没有设备、`gpu_device_id` 指定了不存在的
序号、问题规模低于 `gpu_min_work_threshold`、预算放不下某一环节所需，或任何 CUDA
调用失败。构建不会因为这个后端而失败。

有两种情况按设计留在主机。内积度量按点积本身排序，这与设备这一遍所最小化的
量不同，因此它保持图路由。要求可复现归约的构建也会把中心累加留在主机，因为
设备用原子加求和，其顺序不固定。

**显存。** 向量按块流式传输，因此语料不必装入显存，只有中心点和一个数据块需要。
工作集受 `gpu_memory_budget` 限制，默认按设备报告的空闲显存推导，因此同一份
构建在小卡上能跑、在大卡上也用得上。播种只是形态不同：它每选一个中心就扫一遍
整个训练样本，因此样本必须常驻而非分块；预算装不下样本时，播种回到主机，其余
环节仍在设备上。未指定预算时，分块环节取一个默认上限，因为数据块大到足以喂满
设备之后再增大只是更费；播种取设备空闲显存，因为在这里设默认上限只会把大样本
推回主机。

在 SIFT1M 上实测（100 万条底库向量、128 维），以 48 线程的主机构建为基准：

| `buckets_count` | CPU 构建 | GPU 构建 | 加速比 | Recall@10 变化 |
|-----------------|----------|----------|--------|----------------|
| 1000 | 59.45 s | 6.30 s | 9.43x | +0.058 pt |
| 4096 | 167.66 s | 8.02 s | 20.90x | +0.075 pt |
| 16384 | 729.04 s | 27.21 s | 26.79x | +0.079 pt |

加速比随 `buckets_count` 增大，因为聚类在构建中的占比上升。具体倍数取决于机器上
CPU 与 GPU 的相对性能，`gpu_min_work_threshold` 也正是为此而设。

召回率变化的原因是：设备会与每个中心点比较，而主机在两处不是这样。

一处是把底库向量分配到桶。在默认的 `use_route_graph: true` 布局下，这一步走
路由图检索，是近似的。在 20000 条 64 维随机向量上，两条路径在 `buckets_count`
为 16 时结果完全一致；为 256 和 1000 时，分别约有 10% 和 12% 的向量落入不同的
桶，且这些情形中设备每一次给出的都是更近的中心点，到所属中心点的平均距离分别
改善不到 1% 和约 2%。这些数字在不同次运行间会小幅浮动，因为训练没有固定随机种
子、每次聚类结果不同；在单位化与未单位化的随机数据上都成立。扫描布局两条路径
都是精确的，不会变化。

另一处是聚类，在中心点超过 10000 时，主机为控制训练开销改用在中心点上做图检索。

所以开启后端不只是更快，赋值质量也略好。但支撑这一点的是上面的距离比较，不是
召回率那一列：表中每种配置只跑了一次，而两个分别训练的索引之间，召回率的浮动
大于表里给出的差值。在 50000 条 128 维随机向量上，四次相同设置的构建，召回率
跨度达到整整一个百分点，而表里的差值只有百分点的百分之几。那一列应读作"没有
退化"，而不是"测到了增益"。在上述规模以下，两者只在某点到两个中心点的距离于
浮点舍入意义上相等时才不同。

## RaBitQ split storage

将粗排和精排量化器都设为 `rabitq`，并把存储精度拆成过滤码
（`x`）和补充码（`y`）：

```json
{
    "base_quantization_type": "rabitq",
    "precise_quantization_type": "rabitq",
    "rabitq_bits_per_dim_query": 32,
    "rabitq_bits_per_dim_base": 3,
    "rabitq_bits_per_dim_precise": 5,
    "use_reorder": true
}
```

IVF 将 `x` bit filter planes 保存为 bucket-local 32-vector packed blocks，并单独
保存 `y` bit supplement。默认 `candidate_reorder` 只扫描 packed x bits，保留
`factor * topk` 个候选，同时携带 byte-LUT 量化得到的 x-bit 内积以及候选的
source bucket、offset 和 version。正常重排直接把保存的 x-bit 内积与 y-bit
supplement contribution 合并，不重新读取或 unpack x-bit planes，也不从距离 hint
反推内积。

对 residual L2 candidate 检索，所有已路由 bucket 共享一份由原始变换 query
构建的 LUT。每个 lane 的 factors 用于恢复原始 filter-code contribution，并在
原始 query 下与 supplement 合并；正常重排不再构建 `q-c` computer。只有保存值
或 factors 非法、source provenance 过期，或 FastScan lane 未产生有效结果时，
正确性 fallback 才会 unpack x bits。

split 配置要求 `x >= 1`、`y >= 1`、`x + y <= 8`、
`rabitq_bits_per_dim_query: 32`、`use_reorder: true` 和
`buckets_per_data: 1`。split storage 暂不支持桶内图
（`graph_build_threshold > 0`）。同构 IO 支持 `memory_io`、
`block_memory_io`、`buffer_io`、`async_io`、`mmap_io` 和
`reader_io`；混合 IO 支持过滤码使用 `block_memory_io`、补充码使用
`async_io`。

## 检索参数

检索参数放在 `ivf` 子对象下：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `scan_buckets_count` | int | —（必填） | 每次查询扫描的桶数。超过实际桶数的值会被截断到桶数上限，除非 `disable_bucket_scan` 为 `true`（此时使用请求值原样）。 |
| `disable_bucket_scan` | bool | `false` | 返回桶 ID 和距离而非重排结果。支持批量查询。 |
| `first_order_scan_ratio` | float | `1.0` | 扫描的 GNO-IMI 一级桶比例；实际数量为 `max(1, floor(first_order_buckets * ratio))`。仅在 `gno_imi` 下有效。 |
| `ef_search` | int | `100` | 桶内路由图遍历的搜索广度。≤ 0 使用默认值。 |
| `factor` | float | `2.0` | 启用精排时，粗排阶段会预取 `factor * topk` 个候选再重打分 |
| `enable_reorder` | bool | `true` | 即使索引构建时启用了 reorder，也可以在单次请求里设为 `false` 跳过最终精排 |
| `parallelism` | int | `1` | 单次查询内扫描桶时使用的线程数。需要线程池，无池时回退到单线程。 |
| `timeout_ms` | int | 不限 | 每桶扫描的毫秒级软截止。设为 `0` 会立即超时；不传该参数则不限制。 |

根级 `threshold` 键（与 `ivf` 平级，不属于它）同样生效：取有限数值时，距离超过该值的 KNN
候选会被丢弃。它在解析 `ivf` 对象之前读取。

```cpp
auto result = index->KnnSearch(
    query, topk,
    R"({"ivf": {"scan_buckets_count": 32, "factor": 2.0, "parallelism": 4}})").value();
```

```cpp
auto fast_result = index->KnnSearch(
    query, topk,
    R"({"ivf": {"scan_buckets_count": 32, "factor": 2.0, "enable_reorder": false}})").value();
```

## 何时选择 IVF

- 超大规模语料（数亿及以上），工作集无法完全放入内存。
- 对每秒查询数（QPS）敏感、对单次延迟相对宽松的批量或高吞吐场景。
- 内存紧张的部署，可使用激进的量化方案（`sq8`、`sq4_uniform`、`pq`、`pqfs`）配合
  `use_reorder` 恢复召回。
- 对切片友好的部署：桶天然映射到分片或磁盘块。

对于延迟敏感、要求高召回的稠密 embedding 场景，请优先比较 [HGraph](hgraph.md)。

## 相关文档

- [5 分钟快速上手](../guide/quickstart.md)
- [索引参数](../resources/index_parameters.md)
- [序列化格式](../advanced/serialization.md)

### 可选 worker 诊断（C++）

当 IVF 单 query KNN 同时使用自定义距离回调、已启用的属性索引及属性过滤、已启用的非空外部过滤器时，未配置超时的请求先对属性匹配候选打分，再按全局分数排序，以有界并行排名窗口执行外部过滤。这可以减少昂贵过滤器的调用次数，但需要 O(N) 临时候选缓存，通过局部建堆和按需归并完成排序，最坏时间复杂度为 O(N log N)，其中 N 是去重前通过属性过滤并完成评分的条目数。排名窗口限制的是额外的并行过滤调用，而非候选缓存；外部过滤拒绝较多时，为保证精确 TopK，可能需要访问全部排名。配置超时的请求保留流式执行，以保持部分结果语义。其他搜索路径不变。

对于带外部 `distance_batch_func_` 的 IVF 单 query KNN，可附加 `SearchProfile`，
定位请求并行度已开启但 CPU 利用不足的问题。**默认关闭**；不改变检索结果及
attribute、距离回调、通用 Filter 的执行顺序。

```cpp
request.profile_ = std::make_shared<vsag::SearchProfile>();
auto result = index->SearchWithRequest(request);
std::cout << request.profile_->ToString(query_id) << '\n';
request.profile_ = nullptr;  // 关闭采集，而不只是停止打印。
```

仅在查询返回后读取或格式化。每个同时在途请求应有独立 profile；同一对象并发复用会拒绝，
顺序复用会重置。库不在 worker 中打印。不支持的 IVF 路径（内置距离、范围查询、批量 query、
迭代器、仅路由）会拒绝诊断；其他索引类型不采集此 profile。

`ToString(query_id)` 返回一行 `[IVF_PROFILE]` 汇总和每个逻辑 worker 一行 `[IVF_WORKER]`：

| 字段 | 含义 |
| --- | --- |
| `total_wall_ms`、`scan_wall_ms` | IVF 请求及并行扫描 elapsed 时间，扫描包含提交任务和等待；不含格式化和打印。 |
| `score_wall_ms`、`filter_wall_ms` | 仅全局排序路径：并行属性扫描、评分及局部建堆耗时；各批并行过滤（含排名窗口等待和按序提交）的累计耗时。两者均包含任务提交和等待结束，不累加各线程耗时。 |
| `merge_wall_ms`、`sort_wall_ms` | 以各局部堆顶初始化归并队列的耗时；各批按需选取及去重的累计耗时。这两段与上述两段互不重叠，均计入 `scan_wall_ms`，后者还包括准备和清理开销。 |
| `dedup_wall_ms`、`sort_candidates` | 兼容计时字段恒为 0：去重已计入 `sort_wall_ms`，不再单独计时。候选数统计阈值过滤后、去重前的全部条目，即使只选取了前缀。 |
| `worker_cpu_ms`、`scan_avg_cores` | worker 线程 CPU 增量总和及其除以扫描 wall 时间的平均核数；不含回调派生线程的 CPU。 |
| `start_ms`、`end_ms`、`wall_ms`、`cpu_ms` | 相对扫描起点的执行区间、区间长度和线程 CPU。wall/CPU 差距本身不能区分阻塞、抢占或配额。 |
| `buckets`、`candidates`、`batches` | 处理的有效桶数、提交距离回调的条目数、回调批次数；副本可能重复标签，抛异常的批次也计已提交条目。 |
| `attr_ms`、`dist_ms` | 桶属性 executor `Clear/Run`、距离回调 elapsed，包含内部等待；不单独计时逐候选属性检查及通用 Filter。 |

线程 CPU 使用 Linux `CLOCK_THREAD_CPUTIME_ID`；不可用输出 `NA`，不是零核。
`complete=true` 表示正常返回，包含超时部分返回，不保证完整扫描。
只在 worker 首尾、桶和批次边界采集，不逐候选埋点。诊断仍可能扰动性能，应按需开启；
不表示开启零开销，也不保证关闭后与原版绝对无退化。

## E-Means 可选 CUDA 训练后端

使用 `-DENABLE_CUDA=ON` 编译时，`vsag::EMeansCluster`（以及配置 `ivf_train_type: "e_means"` 且
`enable_gpu_build: true` 的 IVF 索引）支持在 CUDA 上执行 FP32 E-Means 训练，同时默认保持 CPU 执行
（`KMeansGpuConfig::enabled = false`）：

- **编译开关**：CMake 传入 `-DENABLE_CUDA=ON`（可配合 `-DVSAG_CUDA_ARCHITECTURES=<arch>`）；
  关闭 `-DENABLE_CUDA=OFF` 时由 stub 后端无条件链接，所有训练均留在 CPU。
- **运行时配置**：向 `EMeansCluster` 传入 `KMeansGpuConfig`（`enabled`、`device_id`、
  `memory_budget`、`min_work_threshold`），或在 IVF `index_param` 中设置 `enable_gpu_build`、
  `gpu_device_id`、`gpu_memory_budget` 与 `gpu_min_work_threshold`。
- **跨批常驻状态与严格语义一致**：中心、范数平方、EMA 累加和（`float`）与计数（`double`）及
  batch/final 累加器跨 mini-batch 常驻显存，batch 数据与最终全量重分配按 `vsag::gpu::PlanEMeans`
  规划的有界分块流式处理；严格保持 batch 顺序、逐批 EMA 更新、周期性弱簇复活、末轮均值化与最终全量分配语义。
- **安全回退与一致性保障**：低于 `min_work_threshold` 的小规模负载、无可用设备或无效设备序号、
  非 CUDA 构建、显存预算不足或运行中途任意 GPU 错误，均保证不污染输出缓冲，并从原始输入与同一种子干净重跑 CPU 训练，绝不在半更新状态上重复施加 EMA。
- **可复现基准**：详见 `examples/cpp/emeans_cuda_benchmark.cpp`。
