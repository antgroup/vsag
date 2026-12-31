<!-- vsag-doc
tier: 1
category: index
status: recommended
languages: cpp, python
-->

# IVF

IVF（Inverted File，倒排文件索引）是 VSAG 面向大规模稠密向量检索的质心分桶索引。它在训练阶段将向量空间划分为若干倒排桶，检索时仅扫描距离查询最近的 `scan_buckets_count` 个分桶，以略低于图索引的同预算召回换取更低的内存开销与更高的批量查询吞吐。

| 能力项 | 取值 |
| --- | --- |
| 工厂名称 | `"ivf"` |
| 层级 / 状态 | Tier 1 — 推荐默认索引（分桶稠密检索） |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16`（`kmedoids` 训练仅支持 `float32`；不支持 `int8`） |
| 支持的 `metric_type` | `l2`、`ip`、`cosine` |
| 基础量化器 | `fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`、`saq` |
| 支持的操作 | `Build`、`Train`、`Add`（`pqfs` 除外）、`UpdateId`、`UpdateAttribute`、`Remove`（`MARK_REMOVE`）、`Merge`、`KnnSearch`、`RangeSearch`、`CalcDistanceById`、`Clone`、`ExportModel` |
| 持久化接口 | `SerializeStreaming` / `Index::Load` 与 `Serialize` / `Deserialize` |

## 适用场景与选型边界

- **优先选择 IVF**：亿级以上稠密向量集合、需要省去逐节点图边内存的紧内存部署、天然按桶分片或落盘的架构，以及追求高 QPS 的批量扫描负载。
- **改选 [HGraph](hgraph.md)**：追求更低的单查询延迟与更高召回、输入为 `int8`，或需要 `FORCE_REMOVE` 物理删除槽位回收的场景。
- **改选 [Pyramid](pyramid.md)**：每次查询都严格限定在 `/` 层级路径前缀内（`Dataset::Paths`）的多租户检索。
- **改选 [BruteForce](brute_force.md)**：生成 `100%` 精确召回真值，或无需聚类开销的数万条以内小表。

## 快速示例

以下示例使用 `sq8` 粗排分桶存储搭配 `fp16` 精排（`use_reorder: true`）构建 `64` 个分桶，并在查询时扫描最近的 `8` 个分桶。对于规模为 `N` 的数据集，生产上通常在 `sqrt(N)` 到 `4 * sqrt(N)` 之间选取 `buckets_count`。

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    constexpr int64_t dim = 128;
    constexpr int64_t num_vectors = 2000;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim, 0.2F);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        vectors[i * dim] = static_cast<float>(i % 64) * 0.05F;
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "partition_strategy_type": "ivf",
            "ivf_train_type": "kmeans",
            "buckets_count": 64,
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16"
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("ivf", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)->Dim(dim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, /*topk=*/10, R"({"ivf": {"scan_buckets_count": 8, "factor": 2.0}})").value();
    std::cout << "top-1 id=" << result->GetIds()[0]
              << " dist=" << result->GetDistances()[0] << "\n";
    return 0;
}
```

### Python（`pyvsag`）

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 2000
rng = np.random.default_rng(42)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

build_params = json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {
        "partition_strategy_type": "ivf",
        "ivf_train_type": "kmeans",
        "buckets_count": 64,
        "base_quantization_type": "sq8",
        "use_reorder": True,
        "precise_quantization_type": "fp16",
    },
})

index = pyvsag.Index("ivf", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=vectors[0],
    k=10,
    parameters=json.dumps({"ivf": {"scan_buckets_count": 8, "factor": 2.0}}),
)
print(hit_ids, hit_dists)
```

### 可运行示例

- 单层 IVF 构建与检索：`examples/cpp/106_index_ivf.cpp` 与 `examples/python/106_index_ivf.py`。
- 双层 GNO-IMI 正交分桶：`examples/cpp/108_index_gno_imi.cpp`。
- 桶内近邻图加速（`graph_build_threshold > 0`）：`examples/cpp/113_index_ivf_graph_bucket.cpp`。
- 按桶对齐的精排存储与磁盘块读缓存：`examples/cpp/329_feature_ivf_precise_bucket.cpp` 与 `examples/cpp/407_feature_ivf_read_cache.cpp`。

## 构建参数

构建参数均位于 `index_param` 对象内；顶层公共字段（`dtype`、`metric_type`、`dim`）见 [5 分钟快速上手](../guide/quickstart.md) 与 [索引参数](../resources/index_parameters.md)。在 C++ 中使用 `float16` 或 `bfloat16` 输入时，通过 `Dataset::Float16Vectors(...)` 传入按位打包的 `uint16_t` 缓冲区。

### 分桶策略、训练与 GPU 构建

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `partition_strategy_type` | string | `"ivf"` | 分桶策略：`"ivf"`（单层质心）或 `"gno_imi"`（双层正交乘积质心）。 |
| `buckets_count` | int | `10` | `partition_strategy_type: "ivf"` 时的倒排桶数量。 |
| `first_order_buckets_count` | int | `10` | `partition_strategy_type: "gno_imi"` 时的一级质心数。 |
| `second_order_buckets_count` | int | `10` | `partition_strategy_type: "gno_imi"` 时的二级残差质心数。 |
| `buckets_per_data` | int | `1` | 每条向量写入的最近分桶数（使用 `"bucket"` 精排布局或 RaBitQ 拆分时须为 `1`）。 |
| `ivf_train_type` | string | `"kmeans"` | 质心训练算法：`"kmeans"`、`"e_means"`（仅 `"ivf"`）、`"kmedoids"`（仅 `"ivf"` + `float32`）或 `"random"`。 |
| `kmeans_iter_count` | int | `25`（`ivf`）、`30`（`gno_imi`） | `"kmeans"` 质心聚类的正整数迭代轮数。 |
| `e_means_epochs` | int | `3` | `ivf_train_type: "e_means"` 时遍历训练样本的正整数轮数。 |
| `train_sample_count` | int | `max(65536, 64 * buckets_count)` | 质心与量化器训练采样上限（显式设置时须 `>= 512`）。 |
| `use_route_graph` | bool | `true` | 在 `"ivf"` 质心上构建 HGraph 路由图以加速大桶数选桶；`"gno_imi"` 忽略此项。 |
| `global_graph_degree` | int | `0` | 首次对稠密 float32 数据执行 `Build` 时构建内存跨桶图的最大出度（`0` 关闭，否则为 `2`–`256`）。 |
| `graph_build_threshold` | int | `0` | 单桶向量数超过该值时构建桶内图（固定出度 `64`；`0` 关闭，不支持 RaBitQ 拆分）。 |
| `thread_count` | int | `1` | IVF 构建阶段内部创建的工作线程池并发度。 |
| `use_residual` | bool | `false` | 按相对所属桶质心的残差 `x - c` 编码；普通 RaBitQ 残差模式要求 `rabitq_pca_dim: 0`。 |
| `use_attribute_filter` | bool | `false` | 构建分桶属性倒排索引以支持过滤下推；见[过滤与混合搜索](../advanced/filtered_search.md)。 |
| `enable_gpu_build` | bool | `false` | 以 `ENABLE_CUDA=ON` 编译时，将 `"ivf"` 聚类与分桶分配卸载至 CUDA 设备。 |
| `gpu_device_id` | int | `0` | CUDA 设备序号（仅 `"ivf"`）；设备不存在或不可用时静默回退至 CPU。 |
| `gpu_memory_budget` | uint64 | `0` | GPU 构建工作集显存上限（字节；`0` 表示按设备当前空闲显存自动推导）。 |
| `gpu_min_work_threshold` | uint64 | `0` | 触发 GPU 卸载的最小 `count * buckets_count * dim` 规模（`0` 使用标定默认值）。 |

### 存储、量化与 IO

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_quantization_type` | string | `"fp32"` | 粗排分桶量化器：`fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`、`saq`；见[量化总览](../quantization/)。 |
| `use_reorder` | bool | `false` | 保存高精度向量副本，在粗排扫描后对候选集重打分精排。 |
| `precise_quantization_type` | string | `"fp32"` | `use_reorder: true` 时精排存储使用的量化器（不支持 `pqfs`）。 |
| `precise_codes_layout` | string | `"flat"` | 精排布局：`"flat"`（按全局槽位平铺）或 `"bucket"`（与粗排同桶同偏移存放，要求 `buckets_per_data: 1`）。 |
| `base_io_type` | string | `"memory_io"` | 粗排桶 IO 后端：`memory_io`、`block_memory_io`、`mmap_io`、`buffer_io`、`async_io` 或 `uring_io`（不支持 `reader_io`）。 |
| `base_file_path` | string | `"./default_file_path"` | `base_io_type` 为磁盘后端时的文件路径；见[磁盘与低内存检索](../scenarios/disk_search.md)。 |
| `base_enable_read_cache` | bool | `false` | 为磁盘 `base_io_type` 后端启用内存块读缓存。 |
| `base_cache_total_size` | uint64 | `268435456` | 粗排 IO 块读缓存字节上限（默认 256 MiB）。 |
| `precise_io_type` | string | `"block_memory_io"` | 精排 IO 后端：`memory_io`、`block_memory_io`、`mmap_io`（仅 `"flat"`）、`buffer_io`、`async_io`、`uring_io` 或 `reader_io`。 |
| `precise_file_path` | string | `"./default_file_path"` | `precise_io_type` 为磁盘后端时的文件路径。 |
| `precise_enable_read_cache` | bool | `false` | 为 `precise_io_type` 后端启用内存块读缓存。 |
| `precise_cache_total_size` | uint64 | `268435456` | 精排 IO 块读缓存字节上限（默认 256 MiB）。 |
| `base_supplement_io_type` | string | 未设置 | RaBitQ `x+y` 拆分补充码的 IO 后端；默认与 `base_io_type` 相同。 |
| `base_supplement_file_path` | string | 自动派生 | 磁盘 RaBitQ 拆分补充码路径；默认为 `<base_file_path>_supplement`。 |

### 量化器专项参数

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `base_pq_dim` | int | `1` | `pq` 与 `pqfs` 的子空间数量；使用时须显式设为可整除 `dim` 的正整数。 |
| `rabitq_bits_per_dim_base` | int | `1` | RaBitQ 每维基础位宽（`[1, 8]`），或 [RaBitQ x+y 拆分](../quantization/rabitq_split.md) 中的过滤位宽 `x`。 |
| `rabitq_bits_per_dim_precise` | int | 未设置 | RaBitQ 拆分补充位宽 `y`（`[1, 8]`，`x + y <= 8`；须开启 `use_reorder: true` 且精排设为 `"rabitq"`）。 |
| `rabitq_bits_per_dim_query` | int | `32` | RaBitQ 查询每维位宽（`4` 或 `32`；拆分存储要求 `32`）。 |
| `rabitq_version` | string | `"standard"` | RaBitQ 编码模式：`"standard"` 或 `"split"`（`"split_1bit_7bit"` 为 `"split"` 的兼容别名）。 |
| `rabitq_pca_dim` | int | `0` | RaBitQ 编码前可选的 PCA 降维维度（`0` 表示不降维）。 |
| `rabitq_use_fht` | bool | `false` | 在 RaBitQ 量化前启用快速 Hadamard 变换（FHT）旋转。 |
| `rabitq_error_rate` | float | `1.9` | 写入 RaBitQ 编码的正数误差界倍率。 |
| `fast_encode_rabitq` | bool | `true` | 多比特 RaBitQ 使用 CAQ 快速坐标微调编码（设为 `false` 改用精确编码）。 |
| `fast_encode_rabitq_rounds` | int | `6` | `fast_encode_rabitq` 的坐标微调轮数，范围 `[1, 32]`。 |
| `saq_avg_bits` | float | `4.0` | `saq` 每维平均位预算，范围 `[1.0, 8.0]`。 |
| `saq_segment_count` | int | `0` | `saq` 分段数量（`0` 表示自动确定分段边界）。 |
| `saq_random_rotation` | bool | `true` | 在每个 `saq` 分段内应用独立正交随机旋转。 |

### 通过外部 `reader_io` 只读挂载精排编码

构建阶段请使用可写的 `precise_io_type` 并通过 `SerializeStreaming` 导出；在线服务调用 `Index::Load` 时，可将精排数据重绑定到暴露 `high_precision_codes`（`"flat"` 布局）或 `ivf_precise_bucket`（`"bucket"` 布局）块载荷的只读 `vsag::Reader`：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <istream>
#include <memory>

vsag::IndexPtr LoadIvfWithExternalPreciseReader(
    std::istream& stream, const std::shared_ptr<vsag::Reader>& precise_codes_reader) {
    vsag::LoadParameters load_parameters;
    load_parameters.Set("precise_io_type", "reader_io")
        .Set("precise_enable_read_cache", true)
        .Set("precise_cache_total_size", uint64_t{256} * 1024 * 1024)
        .SetReader("precise_reader", precise_codes_reader);
    return vsag::Index::Load(stream, load_parameters).value();
}
```

### RaBitQ `x+y` 拆分存储

将 `base_quantization_type` 与 `precise_quantization_type` 同时设为 `"rabitq"`，并配置 `use_reorder: true`、`rabitq_bits_per_dim_query: 32`、`rabitq_bits_per_dim_base`（`x`）与 `rabitq_bits_per_dim_precise`（`y`，满足 `x + y <= 8`）后，IVF 会将 `x` 位过滤平面按桶内 32 向量块紧凑打包，并将 `y` 位补充码独立存放。粗排仅扫描 `x` 位并保存量化内积，精排直接叠加 `y` 位补充贡献，无需二次读取或解包 `x` 位。该模式要求 `buckets_per_data: 1` 且 `graph_build_threshold: 0`，支持同构 `memory_io`、`block_memory_io`、`buffer_io`、`async_io`、`mmap_io`、`reader_io`，以及 `block_memory_io` 过滤码加 `async_io` 补充码的混合布局；详见 [RaBitQ x+y 拆分](../quantization/rabitq_split.md)。

### CUDA 加速构建与 `kmedoids` 自定义距离选桶

- **CUDA 构建（`enable_gpu_build: true`）**：当编译开启 `ENABLE_CUDA=ON` 且 `partition_strategy_type: "ivf"` 时，k-means++ 播种、质心分配与累加以及底库向量分桶会在 `gpu_memory_budget` 显存预算内按块流式卸载到 GPU（`ip` 度量选桶与可复现归约仍留在 CPU）。若未编译 CUDA、设备不可用或规模低于阈值，构建会自动静默回退到 CPU；GPU 构建产出的快照可在无 GPU 机器上直接加载检索。
- **`kmedoids` 与 `distance_batch_func_`**：设置 `ivf_train_type: "kmedoids"`（仅限 `"ivf"` 与 `float32`）会选取真实文档作为桶中心（medoid）。携带 `SearchRequest::distance_batch_func_` 的单查询 KNN 请求会先批量给所有 medoid 文档 ID 打分（除非显式指定了 `SearchRequest::bucket_ids_`）以选出 `scan_buckets_count` 个分桶，再用同一回调为桶内候选打分。使用期间须保证所有 medoid ID 均可打分，删除或重命名 medoid ID 会被直接拒绝。

## 搜索参数

检索参数位于 `"ivf"` 子对象内；与 `"ivf"` 平级的可选顶层浮点键 `"threshold"` 用于丢弃 `KnnSearch` 中最终距离超过该上限的结果。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `scan_buckets_count` | int64 | 必填 | 单次查询探测的最近分桶数（默认截断至总桶数，`disable_bucket_scan: true` 时保留原值）。 |
| `disable_bucket_scan` | bool | `false` | 仅路由并返回 `scan_buckets_count` 个桶 ID 及中心距离，不扫描桶内向量。 |
| `first_order_scan_ratio` | float | `1.0` | 仅 `"gno_imi"`：扫描的一级质心比例，实际探测 `max(1, floor(first_order_buckets_count * ratio))` 个。 |
| `ef_search` | int64 | `100` | 质心路由图与桶内近邻图（`graph_build_threshold > 0`）的搜索队列宽度（`> 0`）。 |
| `enable_reorder` | bool | `true` | 在 `use_reorder: true` 的索引上执行高精度重排；设为 `false` 可按请求跳过精排。 |
| `factor` | float | `2.0` | 精排前保留的粗排候选倍率（`factor * topk`；带 `limited_size` 的精排 `RangeSearch` 要求 `> 0`）。 |
| `parallelism` | int64 | `1` | 单次查询内部并行扫桶的工作线程数（需配置线程池 `Resource` 或 `thread_count > 1`）。 |
| `timeout_ms` | int64 | 不限 | 按桶检查的毫秒级软超时预算；省略表示不限时，设为 `0` 会立即超时。 |

### Worker 并行扫描诊断（`SearchProfile`，C++）

针对携带外部 `SearchRequest::distance_batch_func_` 的单查询 IVF KNN 请求，可为每个在途请求绑定独立的 `vsag::SearchProfile` 排查多线程 CPU 利用率（内置度量、`RangeSearch`、批量查询、迭代器与 `disable_bucket_scan` 不支持采集）：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <memory>

void RunProfiledIvfSearch(const vsag::IndexPtr& index, vsag::SearchRequest& request, uint64_t qid) {
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    auto result = index->SearchWithRequest(request);
    if (result.has_value()) {
        std::cout << request.profile_->ToString(qid);
    }
    request.profile_ = nullptr;  // 置空以关闭后续请求的埋点采集。
}
```

当自定义距离 KNN 同时启用 `use_attribute_filter: true` 与非空外部 `Filter` 且未设置 `timeout_ms` 时，IVF 会先为满足属性条件的条目打分并按全局分数归并，再在有界并行排名窗口内调用外部 `Filter`（对应 `[IVF_PROFILE]` 中的阶段耗时）：

| 诊断字段 | 含义 |
| --- | --- |
| `total_wall_ms`、`scan_wall_ms` | IVF 请求总墙钟耗时与并行扫桶墙钟耗时（含任务派发与回收等待）。 |
| `worker_cpu_ms`、`scan_avg_cores` | 各 worker 线程 CPU 耗时总和与平均活跃核数（系统线程 CPU 时钟不可用时输出 `NA`）。 |
| `score_wall_ms`、`merge_wall_ms`、`sort_wall_ms`、`filter_wall_ms` | 仅全局排序过滤路径：互不重叠的打分建堆、堆顶初始化、按需选优去重及并行过滤耗时（`dedup_wall_ms` 恒为 `0`，`sort_candidates` 为去重前候选数）。 |
| `start_ms`、`end_ms`、`wall_ms`、`cpu_ms` | 每个 `[IVF_WORKER]` 槽位记录相对扫描起点的首次开始和最后结束时刻。图搜索的资格扫描、各轮打分分片和建堆可能在不同的线程池线程上执行。累计任务耗时请读 `wall_ms`，因为 `end_ms - start_ms` 还包含任务间的空闲时间。`cpu_ms` 累加执行各段任务的线程在该段消耗的 CPU 时间。 |
| `buckets`、`candidates`、`batches`、`attr_ms`、`dist_ms` | 单 worker 扫描桶数、提交距离回调的候选数与批次数、属性过滤耗时及距离回调耗时。 |
| `attr_rejected` | 评分前被属性条件拒绝的有效桶条目数。副本分别计数，不含无效槽位和后置过滤拒绝。仅在成功且未超时的完整桶扫描中用 `sum(attr_rejected) / (sum(attr_rejected) + sum(candidates))`。 |
| `graph_eligible_postings` | 图去重及预算截断前通过属性条件的物理条目总数（请求级）。成功且未超时的图搜索改用 `sum(attr_rejected) / (sum(attr_rejected) + graph_eligible_postings)`。两种公式分母为零时均不计算。`candidates` 仍计实际传入打分回调的候选数。 |

### 实验性候选打分预算

构建时设置 `global_graph_degree: 16`（启用时取 `2` 至 `256` 的整数，默认 `0` 表示关闭）。跨桶图独立于桶内图，会增加构建时间和内存占用。

对同时启用自定义批量打分、属性过滤和请求过滤器且未设置超时的单查询 KNN，在 `ivf` 下将 `graph_score_budget` 设为 `50000` 即可限制去重后的候选打分量，不计 medoid 路由打分。预算取 `0` 至 `4294967295` 的整数；省略或设为 `0` 时保留原扫描方式。搜索可以经过不符合条件的邻居访问下一跳，但不会给该邻居打分。

构建时会临时将 N × D 个 FP32 值完整复制到独立的内存编码存储中。仅输入与副本就需约 `2 × N × D × 4` 字节，此外还要为 IVF 桶、图和构建临时空间预留内存。即使打分预算很小，每个并发图查询仍需要两张 N 位的位图，按 64 位字对齐。

仅对选中桶内通过属性过滤的候选打分。预算足够时对全部去重候选打分；预算不足可能损失召回或返回不足 K 条结果。请求过滤器仍按已打分候选的分数顺序执行。请与扫描方式对照：图扩散可能增加延迟，自定义分数与向量距离相关性弱时容易漏掉优质候选。

预算只在该路径生效。无可用图时（包括新增数据、实际删除、合并或加载序列化索引后）会退回扫描，打分量可能超过预算。如需恢复图，请重新构建。

## 工作原理

![IVF overview](../figures/indexes/ivf-overview.svg)

构建阶段，IVF 从训练样本聚类生成 `buckets_count` 个 Voronoi 质心（或 `"gno_imi"` 下的 `first_order_buckets_count` x `second_order_buckets_count` 双层正交质心），并将每条向量按 `base_quantization_type`（可选 `x - c` 残差编码）写入最近的 `buckets_per_data` 条倒排链。在 `"ivf"` 策略下，默认开启的质心路由图（`use_route_graph: true`）可避免大桶数下的线性中心比对。查询到达时，IVF 先定位最近的 `scan_buckets_count` 个分桶并仅扫描这些桶内的编码，将搜索复杂度由 `O(N)` 降至约 `O(N * scan_buckets_count / buckets_count)`。若开启了 `use_reorder: true`，粗排会保留 `factor * topk` 个候选，再读取 `precise_quantization_type` 重打分并返回最终 `topk` 结果。

## 约束与常见问题

- **`scan_buckets_count` 必填**：`"ivf"` 搜索对象内省略 `scan_buckets_count` 会直接报错；调优时通常在总桶数的 `1%`–`5%` 区间内扫描以平衡召回与吞吐。
- **训练采样下限**：显式指定 `train_sample_count` 时必须 `>= 512`。若向空索引流式 `Add` 需训练的量化编码，请先使用代表性样本调用 `Train(sample)`。
- **布局与量化器互斥约束**：`pqfs` 构建后不支持增量 `Add`，也不能用作 `precise_quantization_type`；`precise_codes_layout: "bucket"` 要求开启 `use_reorder: true`、`buckets_per_data: 1`，且精排 IO 不能为 `mmap_io`。
- **有损量化下的 `RangeSearch`**：`CheckFeature(SUPPORT_RANGE_SEARCH)` 仅在 `fp32`、`fp16`、`bf16` 基础量化下返回 `true`，因为有损粗排编码会偏移绝对距离半径；压缩分桶如需执行范围查询，建议开启 `use_reorder: true`。
- **磁盘文件路径隔离**：`base_file_path` 与 `precise_file_path` 默认均为 `"./default_file_path"`；同时落盘或并发存在多个索引时务必配置独立路径。
