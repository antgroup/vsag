<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 稠密向量检索

稠密向量检索用于在平方欧氏距离（`l2`）、内积（`ip`）或余弦距离（`cosine`）下查找最相近的单向量特征（如文本、图像与多模态 Embedding）。通用低延迟在线检索推荐默认使用 [HGraph](../indexes/hgraph.md)；当数据规模、内存预算或表增长曲线对存储结构有特殊要求时，可按需选用 [IVF](../indexes/ivf.md)、[LazyHGraph](../indexes/lazy_hgraph.md) 或 [BruteForce](../indexes/brute_force.md)。

| 速览项 | 说明 |
| --- | --- |
| 默认推荐 | [HGraph](../indexes/hgraph.md)（`"hgraph"`），采用 `sq8` 遍历搭配 `fp16` 或 `fp32` 重排 |
| 其他可选索引 | [IVF](../indexes/ivf.md)（`"ivf"`）、[LazyHGraph](../indexes/lazy_hgraph.md)（`"lazy_hgraph"`）、[BruteForce](../indexes/brute_force.md)（`"brute_force"`） |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16`、`int8`（`int8` 仅 C++ / C API 的 `hgraph` 支持） |
| 距离度量 | `l2`（欧氏距离平方）、`ip`（`1 - dot`）、`cosine`（`1 - cosine_similarity`） |
| 语言支持 | C++17+（`include/vsag/vsag.h`）与 Python 3.10+（`pyvsag`） |

## 稠密索引选型

| 索引 | 分级 | 支持的 `dtype` | 结构特点与权衡 | 适用场景 |
| --- | --- | --- | --- | --- |
| [HGraph](../indexes/hgraph.md)（`"hgraph"`） | Tier 1 | `float32`、`float16`、`bfloat16`、`int8` | 分层近邻图结构，支持量化图遍历、高精度重排以及在线 `Add` / `Remove`。 | 数千至数亿规模下追求低单次查询延迟与高召回率的默认在线检索方案。 |
| [IVF](../indexes/ivf.md)（`"ivf"`） | Tier 1 | `float32`、`float16`、`bfloat16` | 基于聚类中心分桶并顺序扫描倒排链，无逐节点图边内存开销。 | 高吞吐批量查询、内存受限部署，或亿级以上大规模向量库。 |
| [LazyHGraph](../indexes/lazy_hgraph.md)（`"lazy_hgraph"`） | Tier 2 | `float32`、`float16`、`bfloat16` | 初始采用平坦精确存储，数据量达到 `transition_threshold` 时原地自动转为 `HGraph`。 | 集合从零散小表起步，仅在持续增长后才需承担建图开销的多表服务。 |
| [BruteForce](../indexes/brute_force.md)（`"brute_force"`） | Tier 2 | `float32`、`float16`、`bfloat16` | 全量线性扫描，无任何图或聚类结构开销；`fp32` 下保持 100% 精确召回。 | 计算召回率评测真值（Ground Truth），或数万条以内要求零误差的小规模检索。 |

若每次查询都固定限定在某个租户或层级目录前缀下（例如 `"tenant_a/region_us"`），请优先选用 [Pyramid](../indexes/pyramid.md)，详见[多租户与分区检索](multi_tenant_search.md)。

## 通用图索引检索（HGraph）

生产环境通常将 `"base_quantization_type": "sq8"`（图遍历阶段每维仅占 1 字节）与 `"use_reorder": true`、`"precise_quantization_type": "fp16"`（或 `"fp32"`）组合使用：先在压缩编码上快速完成图路由，再对头部候选做高精度重排以恢复召回率。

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
query = rng.random(dim, dtype=np.float32)

build_params = json.dumps({
    "dtype": "float32", "metric_type": "cosine", "dim": dim,
    "index_param": {
        "base_quantization_type": "sq8", "use_reorder": True,
        "precise_quantization_type": "fp16", "max_degree": 32, "ef_construction": 200,
    },
})
index = pyvsag.Index("hgraph", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=query, k=10, parameters='{"hgraph": {"ef_search": 100}}'
)
print(hit_ids[:3], hit_dists[:3])
```

### C++17

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    vsag::init();

    constexpr int64_t kNumVectors = 2000;
    constexpr int64_t kDim = 128;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);

    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
    }
    for (float& v : vectors) {
        v = dist(rng);
    }

    const std::string build_params = R"({
        "dtype": "float32", "metric_type": "cosine", "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8", "use_reorder": true,
            "precise_quantization_type": "fp16", "max_degree": 32, "ef_construction": 200
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/10, R"({"hgraph": {"ef_search": 100}})");
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }
    std::cout << "top-1 id=" << res.value()->GetIds()[0]
              << " dist=" << res.value()->GetDistances()[0] << "\n";
    return 0;
}
```

完整工程脚本可参考 `examples/cpp/103_index_hgraph.cpp` 与 `examples/python/103_index_hgraph.py`。

## 大规模分区检索（IVF）

[IVF](../indexes/ivf.md) 在构建阶段通过 `ivf_train_type`（默认 `"kmeans"`，另支持 `"e_means"`、`"kmedoids"`、`"balanced_kmeans"` 与 `"random"`）将向量聚类到 `buckets_count` 个倒排桶中（常见经验区间为 `sqrt(N)` 至 `4 * sqrt(N)`）。面对亿级以上语料时，可将 `"partition_strategy_type"` 设为 `"gno_imi"`，以两级正交聚类中心（`first_order_buckets_count` x `second_order_buckets_count`，见 `examples/cpp/108_index_gno_imi.cpp`）做更细粒度分区。查询时通过 `"scan_buckets_count"` 控制探测桶数，配合 `"factor"` 控制送入重排的粗筛候选倍数。

### Python（`pyvsag`）

```python
import json
import numpy as np
import pyvsag

dim = 128
num_elements = 4000
rng = np.random.default_rng(7)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)

ivf_params = json.dumps({
    "dtype": "float32", "metric_type": "l2", "dim": dim,
    "index_param": {
        "partition_strategy_type": "ivf", "ivf_train_type": "kmeans", "buckets_count": 64,
        "base_quantization_type": "sq8", "use_reorder": True, "precise_quantization_type": "fp16",
    },
})
index = pyvsag.Index("ivf", ivf_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

hit_ids, hit_dists = index.knn_search(
    vector=vectors[0], k=10, parameters='{"ivf": {"scan_buckets_count": 12, "factor": 2.0}}'
)
```

### C++17

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kNumVectors = 4000;
    constexpr int64_t kDim = 128;
    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim, 0.1F);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
        vectors[i * kDim] = static_cast<float>(i) * 0.001F;
    }

    const std::string ivf_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 128,
        "index_param": {
            "partition_strategy_type": "ivf", "ivf_train_type": "kmeans", "buckets_count": 64,
            "base_quantization_type": "sq8", "use_reorder": true, "precise_quantization_type": "fp16"
        }
    })";
    auto index = vsag::Factory::CreateIndex("ivf", ivf_params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base).value();

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(vectors.data())->Owner(false);
    auto res = index->KnnSearch(
        query, /*k=*/10, R"({"ivf": {"scan_buckets_count": 12, "factor": 2.0}})").value();
    std::cout << "top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

可运行示例见 `examples/cpp/106_index_ivf.cpp` 与 `examples/python/106_index_ivf.py`。

## 小表动态转图（LazyHGraph）

[LazyHGraph](../indexes/lazy_hgraph.md) 在顶层 `"lazy_hgraph"` 对象中配置转换阈值 `"transition_threshold"` 与嵌套的 `"hgraph"` 构建参数。当累计向量数小于 `transition_threshold` 时，`Add` 直接写入平坦精确存储，省去小表建图成本；一旦元素总数达到阈值，索引会自动原地构建并切换为 `HGraph`。两个阶段共用 `"hgraph"` 搜索参数对象（平坦阶段忽略 `ef_search`，转图后 `ef_search` 为必填项；见 `examples/cpp/111_index_lazy_hgraph.cpp`）：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kDim = 128;

    const std::string params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 128,
        "lazy_hgraph": {
            "transition_threshold": 500,
            "hgraph": {
                "base_quantization_type": "sq8", "use_reorder": true,
                "precise_quantization_type": "fp16", "max_degree": 32, "ef_construction": 200
            }
        }
    })";
    auto index = vsag::Factory::CreateIndex("lazy_hgraph", params).value();

    auto make_batch = [&](int64_t start_id, int64_t count,
                          std::vector<int64_t>& ids, std::vector<float>& vecs) {
        ids.resize(count);
        vecs.assign(count * kDim, 0.2F);
        for (int64_t i = 0; i < count; ++i) {
            ids[i] = start_id + i;
            vecs[i * kDim] = static_cast<float>(start_id + i) * 0.01F;
        }
        return vsag::Dataset::Make()
            ->NumElements(count)->Dim(kDim)->Ids(ids.data())
            ->Float32Vectors(vecs.data())->Owner(false);
    };

    std::vector<int64_t> ids_a, ids_b;
    std::vector<float> vecs_a, vecs_b;
    index->Add(make_batch(0, 100, ids_a, vecs_a)).value();    // 平坦精确阶段（100 < 500）
    index->Add(make_batch(100, 450, ids_b, vecs_b)).value();  // 自动转为 HGraph（550 >= 500）

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)->Dim(kDim)->Float32Vectors(vecs_a.data())->Owner(false);
    auto res = index->KnnSearch(query, /*k=*/5, R"({"hgraph": {"ef_search": 100}})").value();
    std::cout << "elements=" << index->GetNumElements()
              << " top-1 id=" << res->GetIds()[0] << "\n";
    return 0;
}
```

## 内存与召回率常用配方

下表以原始 `fp32` 编码（每条向量 `4 * dim` 字节，不含图邻接边或倒排桶元数据）为基准对比常用量化方案；各算法细节参见[量化总览](../quantization/)。

| 向量编码预算 | `index_param` 配置配方 | 收益与权衡 |
| --- | --- | --- |
| 约 2 倍压缩（`2 * dim` 字节） | `"base_quantization_type": "fp16"`，`"use_reorder": false` | 无需量化训练，向量内存减半且召回率接近 FP32（见[半精度浮点](../quantization/fp16_bf16.md)）。 |
| 约 2.5–4 倍遍历压缩（`1 * dim` 基础字节） | `"base_quantization_type": "sq8"`，`"use_reorder": true`，`"precise_quantization_type": "fp16"`（内存或 `async_io` 落盘） | 生产默认配方；将 `precise_io_type` 放到磁盘可使常驻内存保持约 4 倍压缩（见[标量量化](../quantization/sq.md)）。 |
| 约 4 倍压缩（免独立 FP16/FP32 重排库） | `"base_quantization_type": "rabitq"`，`"precise_quantization_type": "rabitq"`，`"use_reorder": true`，`"rabitq_bits_per_dim_base": 3`，`"rabitq_bits_per_dim_precise": 5` | 用 3-bit 过滤码遍历、5-bit 补充码重排，合计约 `1 * dim` 编码字节（见 [RaBitQ x+y Split](../quantization/rabitq_split.md)）。 |
| 最高约 32 倍基础内存压缩（`ceil(dim / 8)` 字节） | `"base_quantization_type": "rabitq"`，`"rabitq_bits_per_dim_base": 1`，`"rabitq_use_fht": true`，`"use_reorder": true`，`"precise_quantization_type": "fp16"` | 常驻遍历编码最小；需搭配内存或 `async_io` 磁盘重排以恢复 top-`k` 精度（见 [RaBitQ](../quantization/rabitq.md)）。 |

## 常见约束

- **保证 `ef_search >= k` 并显式传入 `scan_buckets_count`**：`hgraph`（以及转图后的 `lazy_hgraph`）要求在 `"hgraph"` 下提供 `ef_search` 且满足 `ef_search >= k`；`ivf` 要求在 `"ivf"` 下提供 `"scan_buckets_count"`。
- **区分输入 `dtype` 与内部 `base_quantization_type`**：`dtype` 决定调用方传入的缓冲区格式（`Float32Vectors`、打包 FP16/BF16 `uint16_t` 位的 `Float16Vectors`，或 C++ `hgraph` 的 `Int8Vectors`）。在 `"dtype": "float32"` 的索引上设置 `"base_quantization_type": "fp16"` 时，写入与查询仍须传入 `float32` 数组。
- **留意 `ip` 与 `cosine` 的距离符号约定**：返回结果统一按距离升序排列。`cosine` 会在内部做向量归一化并返回 `1 - cosine_similarity`；`ip` 不做归一化，返回 `1 - dot(q, x)`，当内积大于 `1` 时距离为负数。
- **将 `LazyHGraph` 的图参数放入嵌套 `"hgraph"` 对象内**：写在 `"lazy_hgraph"` 顶层的 `max_degree` 等键会被忽略。此外，`lazy_hgraph` 请使用 `Serialize` / `Deserialize`（或 `pyvsag` 的 `save` / `load`）持久化，暂不支持 `SerializeStreaming` 与 `Index::Load`。
- **借用 `std::vector` 缓冲区时显式设置 `Owner(false)`**：`Dataset::Make()` 默认 `Owner(true)`，析构时会对所绑定的裸指针执行 `delete[]`。

## 下一步

- [过滤与混合搜索](../advanced/filtered_search.md) — 在遍历期间按 ID 位图、回调函数或结构化属性表达式过滤候选。
- [查询模式：范围、迭代与按 ID 算距离](query_modes.md) — 按半径阈值检索、流式分页拉取结果或对指定 ID 计算距离。
- [磁盘与低内存检索](disk_search.md) — 通过 `async_io` 将高精度重排编码或补充码卸载到 SSD。
