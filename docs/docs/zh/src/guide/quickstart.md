<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 5 分钟快速上手

本文演示如何在 5 分钟内完成稠密向量索引的构建、k 近邻搜索以及落盘保存与加载。通用内存检索场景建议优先使用 `hgraph` 搭配 8 位标量量化（`sq8`）。

| 项目 | 说明 |
| --- | --- |
| 推荐索引 | `hgraph` 搭配 `sq8` 或 `fp16` 基础量化 |
| 支持语言 | C++17+ 与 Python 3.10+（`pyvsag`） |
| 前置条件 | 已安装 VSAG，详见[安装](installation.md) |

## 最小可运行示例

### Python（`pyvsag`）

```python
import numpy as np
import pyvsag

dim = 128
num_elements = 1000
k = 5

rng = np.random.default_rng(47)
vectors = rng.random((num_elements, dim), dtype=np.float32)
ids = np.arange(num_elements, dtype=np.int64)
query = rng.random(dim, dtype=np.float32)

build_params = """
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "ef_construction": 200,
        "use_reorder": true,
        "precise_quantization_type": "fp32"
    }
}
"""
search_params = '{"hgraph": {"ef_search": 100}}'

index = pyvsag.Index("hgraph", build_params)
failed_ids = index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)
assert failed_ids == []

neighbor_ids, distances = index.knn_search(vector=query, k=k, parameters=search_params)
for neighbor_id, dist in zip(neighbor_ids, distances):
    print(f"id={neighbor_id} distance={dist:.6f}")

index.save("hgraph.index")

reloaded = pyvsag.Index("hgraph", build_params)
reloaded.load("hgraph.index")
reloaded_ids, reloaded_dists = reloaded.knn_search(
    vector=query, k=k, parameters=search_params
)
assert np.array_equal(neighbor_ids, reloaded_ids)
```

`pyvsag.Index` 与 `knn_search` 的参数既支持 JSON `str`，也支持 Python `dict`；在高频查询循环中直接传入预编码的 JSON 字符串可省去每次调用的序列化开销。更多示例见 `examples/python/103_index_hgraph.py`。

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int
main() {
    vsag::init();

    constexpr int64_t num_vectors = 1000;
    constexpr int64_t dim = 128;
    constexpr int64_t k = 5;

    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);

    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim);
    std::vector<float> query_vector(dim);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }
    for (float& v : vectors) {
        v = dist(rng);
    }
    for (float& v : query_vector) {
        v = dist(rng);
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 32,
            "ef_construction": 200,
            "use_reorder": true,
            "precise_quantization_type": "fp32"
        }
    })";
    const std::string search_params = R"({"hgraph": {"ef_search": 100}})";

    auto created = vsag::Factory::CreateIndex("hgraph", build_params);
    if (!created.has_value()) {
        std::cerr << "CreateIndex failed: " << created.error().message << "\n";
        return 1;
    }
    auto index = created.value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(num_vectors)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << "Build failed: " << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(query_vector.data())
                     ->Owner(false);
    auto searched = index->KnnSearch(query, k, search_params);
    if (!searched.has_value()) {
        std::cerr << "KnnSearch failed: " << searched.error().message << "\n";
        return 1;
    }
    auto result = searched.value();
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        std::cout << "id=" << result->GetIds()[i]
                  << " distance=" << result->GetDistances()[i] << "\n";
    }

    {
        std::ofstream out("hgraph.streaming", std::ios::binary);
        if (auto saved = index->SerializeStreaming(out); !saved.has_value()) {
            std::cerr << "SerializeStreaming failed: " << saved.error().message << "\n";
            return 1;
        }
    }

    std::ifstream in("hgraph.streaming", std::ios::binary);
    auto loaded = vsag::Index::Load(in);
    if (!loaded.has_value()) {
        std::cerr << "Load failed: " << loaded.error().message << "\n";
        return 1;
    }
    auto reloaded_search = loaded.value()->KnnSearch(query, k, search_params);
    if (!reloaded_search.has_value()) {
        std::cerr << "Reloaded KnnSearch failed: " << reloaded_search.error().message << "\n";
        return 1;
    }
    return 0;
}
```

客户端工程使用 C++17 或更高标准（`-std=c++17`）编译并链接 `libvsag` 即可。完整示例可参考 `examples/cpp/103_index_hgraph.cpp` 与 `examples/cpp/403_persistent_streaming_load.cpp`。

## 核心概念速览

### JSON 参数结构

`vsag::Factory::CreateIndex(name, build_params)` 与 `pyvsag.Index(name, build_params)` 共用同一套 JSON 参数结构：

| 字段 | 可选值 | 用途 |
| --- | --- | --- |
| `dim` | 正整数 | 向量维度，创建后不可更改（仅 `sparse` 索引可省略）。 |
| `dtype` | `"float32"`、`"float16"`、`"bfloat16"`、`"int8"`、`"sparse"`、`"binary"` | 写入与查询时传入的向量元素类型。`"binary"` 接收按位打包的向量，`dim` 按 bit 计，见[二进制向量](../scenarios/binary_vector_search.md)。 |
| `metric_type` | `"l2"`、`"ip"`、`"cosine"`、`"hamming"` | 距离度量类型，在索引生命周期内固定不变。`"hamming"` 与 `dtype: "binary"` 必须同时使用。 |
| `index_param` | JSON 对象 | 索引专属构建参数，如 `base_quantization_type` 与 `max_degree`。 |

查询阶段将索引专属搜索参数放在同名字段下，例如 `{"hgraph": {"ef_search": 100}}`。KNN 搜索参数还可在 JSON 顶层附带可选的 `"threshold"` 数值（如 `{"threshold": 4.0, "hgraph": {"ef_search": 100}}`），仅保留 `distance <= threshold` 的近邻。其他索引类型（`ivf`、`sindi_v2`、`simq`、`pyramid`、`brute_force`）参见[索引总览](../indexes/)与[索引参数](../resources/index_parameters.md)。

### 数据集所有权（`Owner`）

`vsag::Dataset::Make()`（定义于 `include/vsag/dataset.h`）只包装原始向量与 ID 指针，不会复制底层数组：

- `Owner(false)` 表示仅借用调用方缓冲区：在 VSAG 接口返回前，调用方的 `std::vector` 或堆内存必须保持有效，`Dataset` 析构时不会释放它们。
- `Owner(true)`（未显式调用 `Owner` 时的默认值）会将释放权交给 `Dataset`，析构时通过 `delete[]` 释放，或在使用 `Owner(true, allocator)` 时通过 `allocator->Deallocate` 释放。
- `KnnSearch` 与 `RangeSearch` 返回的 `DatasetPtr` 默认持有结果缓冲区（`Owner(true)`），离开作用域后会自动释放。

### 结果布局与距离排序

`GetIds()` 与 `GetDistances()`（以及 `pyvsag` 返回的 `(ids, distances)` 二元组）按距离从小到大排列，最多包含 `k` 个近邻：

- `l2` 返回欧氏距离的平方（`L2Sqr`，取值 `[0, +inf)`）。
- `ip` 返回 `1 - dot(q, x)`（当内积大于 `1` 时距离为负数）。
- `cosine` 返回 `1 - cosine_similarity(q, x)`。
- `hamming` 返回两个[二进制向量](../scenarios/binary_vector_search.md)之间取值不同的 bit 数。

具体计算细节见[度量语义](core_concepts.md#度量语义)。单条查询（`NumElements(1)`）返回结果的 `result->GetNumElements()` 为 `1`，`result->GetDim()` 表示实际命中数（当索引元素不足、过滤条件严格或设置了 `threshold` 时可能小于 `k`），遍历结果时应始终以 `result->GetDim()` 为上限。若索引通过 `Index::CheckFeature` 声明支持 `SUPPORT_BATCH_SEARCH`（如 `hgraph` 与 `ivf`），也可传入多条查询（`NumElements(num_queries)`），返回行优先的 `GetNumElements() x GetDim()` 矩阵，其中 `hgraph` 会用 `id = -1` 与 `+infinity` 填充未命中的槽位。

### 错误处理

C++ 工厂与索引方法（见 `include/vsag/index.h` 与 `include/vsag/errors.h`）统一返回 `tl::expected<T, vsag::Error>`。读取 `value()` 前应先检查 `has_value()`；失败时可通过 `error().type`（`vsag::ErrorType`）与 `error().message` 获取错误类型和原因。`Build` 与 `Add` 返回 `tl::expected<std::vector<int64_t>, vsag::Error>`，其中的向量记录未能写入的 ID（全部成功时为空）。在 `pyvsag` 中，数组 `dtype`、形状或内存连续性不匹配会抛出 `ValueError`，参数类型不合法抛出 `TypeError`，`save` / `load` 文件读写失败抛出 `OSError`，底层库错误抛出 `RuntimeError`。

## 常见注意事项

- **保证 `ef_search >= k`**：`hgraph` 的 `ef_search` 决定搜索候选队列宽度，必须大于或等于 `k`。
- **构建与查询保持 `dim` 和 `dtype` 一致**：传入向量维度与 `dim` 不符会返回 `DIMENSION_NOT_EQUAL`（Python 中抛出 `ValueError`）。`pyvsag` 要求稠密向量为 C 连续且 `dtype` 精确匹配（`"float32"` 对应 `np.float32`），`ids` 为一维 `int64` 数组。
- **借用 `std::vector` 或栈内存时务必调用 `Owner(false)`**：`Dataset::Make()` 默认启用 `Owner(true)`；若直接传入 `vec.data()` 而不调用 `->Owner(false)`，`DatasetPtr` 析构时会对该指针执行非法的 `delete[]`。
- **切勿混用距离度量或序列化格式**：`metric_type` 在创建索引后不可更改；同理，`SerializeStreaming` 生成的文件需使用 `Index::Load`（或 `DeserializeStreaming`）读取，`Serialize` 生成的数据需使用 `Deserialize` 读取。

## 下一步

- [HGraph](../indexes/hgraph.md) — 调整图度数、量化方案与基于磁盘的高精度重排。
- [过滤与混合搜索](../advanced/filtered_search.md) — 在图遍历过程中结合 ID 位图、回调函数或属性表达式过滤候选集。
- [量化总览](../quantization/) — 对比 `fp32`、`fp16`、`sq8`、`pq` 与 `rabitq` 的内存占用与召回率权衡。
- [pyvsag](pyvsag.md) — 了解 Python CSR 稀疏检索、增量更新与索引诊断接口。
