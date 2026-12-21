<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp, python, c
-->

# 二进制向量检索

VSAG 可以对按位打包的二进制向量建立索引，例如二进制描述子、二进制 embedding 或浮点 embedding 的符号位，并按 Hamming 距离（取值不同的 bit 数）排序。需要精确结果时使用 `brute_force`，在大规模数据上做近似搜索时使用 `hgraph`。

| 速览项 | 说明 |
| --- | --- |
| 近似检索 | [HGraph](../indexes/hgraph.md)（`"hgraph"`） |
| 精确检索 | [BruteForce](../indexes/brute_force.md)（`"brute_force"`） |
| 必填 `dtype` / `metric_type` | `"binary"` / `"hamming"`；`dim` 按 bit 计，每行占 `ceil(dim / 8)` 字节 |
| 距离 | 取值不同的 bit 数，为 `[0, dim]` 内的整数 |
| 语言支持 | C++17+（`Dataset::BinaryVectors`）、Python 3.10+（`pyvsag`，`numpy.uint8` 数组）与 [C API](../guide/c_api.md)（`vsag_dataset_set_binary_vectors`） |
| 相关文档 | [核心概念](../guide/core_concepts.md#度量语义)、[查询模式](query_modes.md)、[pyvsag](../guide/pyvsag.md)、[Hamming kernel 基准测试工具](../resources/hamming_benchmark.md) |

## 如何选择索引

| 索引 | 结果 | 适用场景 |
| --- | --- | --- |
| `brute_force` | 精确的 k 近邻与范围搜索结果 | 数据量小到可以全量扫描，或需要生成真值。 |
| `hgraph` | 近邻为近似结果，距离精确 | 数据量大，且低延迟比召回完整更重要。 |

## 最小可运行示例

两个程序都对 1,000 个随机的 100 bit 向量建索引，再搜索与第一个向量最近的 5 个近邻。排在首位的结果是 ID `0`，距离为 `0`。

### Python（`pyvsag`）

```python
import numpy as np
import pyvsag

dim = 100  # bit 数
num_elements = 1000

rng = np.random.default_rng(47)
bits = rng.integers(0, 2, size=(num_elements, dim), dtype=np.uint8)
vectors = np.packbits(bits, axis=-1)  # 形状 (1000, 13)：每个向量 ceil(100 / 8) 字节
ids = np.arange(num_elements, dtype=np.int64)

build_params = {
    "dtype": "binary",
    "metric_type": "hamming",
    "dim": dim,
    "index_param": {"max_degree": 32, "ef_construction": 200},
}
index = pyvsag.Index("hgraph", build_params)
index.build(vectors=vectors, ids=ids, num_elements=num_elements, dim=dim)

neighbor_ids, distances = index.knn_search(
    vector=vectors[0], k=5, parameters={"hgraph": {"ef_search": 100}}
)
for neighbor_id, distance in zip(neighbor_ids, distances):
    print(f"id={neighbor_id} distance={distance:.0f}")
```

### C++

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

int
main() {
    vsag::init();

    constexpr int64_t num_vectors = 1000;
    constexpr int64_t dim = 100;                  // bit 数
    constexpr int64_t row_bytes = (dim + 7) / 8;  // 每个向量 13 字节

    std::mt19937 rng(47);
    std::vector<uint8_t> vectors(num_vectors * row_bytes);  // 按位打包，逐行相接
    for (auto& value : vectors) {
        value = static_cast<uint8_t>(rng());
    }
    std::vector<int64_t> ids(num_vectors);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
    }

    auto created = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype": "binary",
        "metric_type": "hamming",
        "dim": 100,
        "index_param": {"max_degree": 32, "ef_construction": 200}
    })");
    if (!created.has_value()) {
        std::cerr << "CreateIndex failed: " << created.error().message << "\n";
        return 1;
    }
    auto index = created.value();

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->BinaryVectors(vectors.data())
        ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << "Build failed: " << built.error().message << "\n";
        return 1;
    }

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->BinaryVectors(vectors.data())->Owner(false);
    auto searched = index->KnnSearch(query, 5, R"({"hgraph": {"ef_search": 100}})");
    if (!searched.has_value()) {
        std::cerr << "KnnSearch failed: " << searched.error().message << "\n";
        return 1;
    }
    auto result = searched.value();
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        std::cout << "id=" << result->GetIds()[i]
                  << " distance=" << result->GetDistances()[i] << "\n";
    }
    return 0;
}
```

`examples/cpp/116_index_binary_hamming.cpp` 与 `examples/python/116_index_binary_hamming.py` 还会用逐 bit 计数的标量实现校验每个返回的距离。

## 核心概念

### bit 布局

- `dim` 是 bit 数，取值范围为 1 到 16,777,216（2^24），不要求是 8 的倍数。
- 每个向量占 `ceil(dim / 8)` 字节，数据集中各行首尾相接，中间没有空隙。
- bit 按高位在前（MSB-first）打包：第 `i` 个 bit 是 `(bytes[i / 8] >> (7 - i % 8)) & 1`。`numpy.packbits` 默认就是这种布局；bit 串可以用 `numpy.packbits(numpy.array([c == "1" for c in "10110011"]))` 打包。
- `dim` 不是 8 的倍数时，每行最后一个字节的低位是填充位，不影响任何距离。例如 `dim = 13` 时每行占 2 字节，第二个字节的低 3 位是填充位。

### 距离

- 距离是取值不同的 bit 数，以 `float` 返回，其值是 `0` 到 `dim` 之间的精确整数。
- k 近邻搜索按距离从小到大返回；距离相同的结果之间不保证先后顺序。
- 范围搜索返回距离不超过半径的向量，因此 `radius = 0` 会找出与查询完全相同的向量。

### 参数与错误

二进制索引使用 `binary` 量化器原样保存 bit，因此 `index_param` 中不需要指定量化类型。以下组合会在 `CreateIndex` 时返回 `INVALID_ARGUMENT`：

| 配置 | 错误信息 |
| --- | --- |
| `hamming` 搭配其他 `dtype` | `parameters[metric_type]=hamming requires parameters[dtype]=binary` |
| `binary` 搭配 `l2`、`ip` 或 `cosine` | `parameters[dtype]=binary requires parameters[metric_type]=hamming` |
| `binary` 用于 `brute_force` 和 `hgraph` 以外的索引 | `dtype binary is supported only by brute_force and hgraph` |
| 指定 `binary` 以外的量化类型 | `parameters[...] must be binary when dtype is binary` |
| `repr` 不是 `dense`，或 `dim` 超过 2^24 | 写明出错的参数 |

### 支持的操作

| 操作 | `brute_force` | `hgraph` |
| --- | --- | --- |
| `Build`、`Add` | 支持 | 支持 |
| k 近邻与范围搜索（可带 ID 过滤） | 精确 | 近似，返回的距离精确 |
| 一次请求传入多条 k 近邻查询 | 不支持 | 支持 |
| 迭代器分页与 `SearchSession` | 不支持 | 支持 |
| `UpdateVector` | 支持 | 支持；不带 `force_update` 时，如果新向量离某个邻居比离原位置更近，则拒绝更新 |
| `Remove`（`MARK_REMOVE`） | 支持 | 支持 |
| `Remove`（`FORCE_REMOVE`） | 支持 | 需要 `"support_force_remove": true`；同时设置 `"use_reverse_edges": true` 才会修复入边 |
| `Merge` | 不支持 | 支持 |
| `CalcDistanceById`、`CalcDistancesById` | 查询放在 `Dataset` 中传入 | 查询放在 `Dataset` 中传入 |
| `GetRawVectorByIds` | 返回打包的 bit | 返回打包的 bit |
| `GetDataByIds`（float32 向量） | 每个 bit 对应一个 `0.0` 或 `1.0`，不含填充位 | 设置 `"store_raw_vector": true` 时同左；否则不返回向量，与其他 `dtype` 一致 |
| `GetStats`、`AnalyzeIndexBySearch` | 不支持 | 支持，查询使用二进制向量 |
| `Feedback` | 不支持 | 需要 `"use_conjugate_graph": true` |
| 序列化 | 支持 | 支持 |

HGraph 中依赖数值向量的功能不适用于二进制向量：

- **创建时拒绝：** 其他量化器及其选项（`tq_chain`、`mrle_dim`、`rabitq_fused_datacell`）、`graph_type: "pipnn"`、MCI（`use_mci: true` 或任一 `mci_*` 参数），以及 `lazy` 延迟构建。
- **调用时拒绝：** `Pretrain`、带 `early_stop` 的搜索，以及 `CalcDistanceById` 和 `CalcDistancesById` 中接收 `const float*` 查询的重载。
- **不生效：** `Tune` 返回 `false`，因为二进制编码无法转换为其他量化器。

### 输入缓冲区

在 C++ 中，`Dataset::Dim()` 是 bit 数，传给 `BinaryVectors` 的缓冲区必须包含 `NumElements() * ceil(Dim() / 8)` 字节。与其他向量字段一样，`Owner(false)` 表示借用缓冲区，`Owner(true)` 表示交给数据集释放。数据集中没有二进制向量，或查询维度不一致时，索引会拒绝。

在 Python 中，`pyvsag` 把 C 连续的 `numpy.uint8` 数组直接传给底层库，不做复制，也不转换其他输入。`dtype` 或形状不符、数组不连续时抛出 `ValueError`。

| 输入 | 接受的形状 |
| --- | --- |
| `build` 与 `add` 的向量 | `(num_elements, ceil(dim / 8))` 或 `(num_elements * ceil(dim / 8),)` |
| `knn_search`、`range_search` 与 `calc_distances_by_id` 的查询 | `(ceil(dim / 8),)` |

### CPU 支持

VSAG 在运行时选择当前 CPU 支持的最快 Hamming 计算实现：AVX-512 VPOPCNTDQ、AVX-512BW、AVX2、POPCNT、SVE、NEON 或可移植的标量代码，各实现返回的距离完全相同。[Hamming kernel 基准测试](../resources/hamming_benchmark.md)给出了各实现的速度，以及两种索引的召回率与吞吐量。

## 常见注意事项

- **`dim` 按 bit 计**：32 字节的向量应设置 `dim = 256`，而不是 `32`。
- **保持高位在前的顺序**：`dim` 不是 8 的倍数时，`numpy.packbits(bits, bitorder="little")` 会把填充位放到错误的位置。
- **先复制不连续的数组**：`packed[:, ::2]` 这样的视图会被拒绝，请传入 `numpy.ascontiguousarray(packed[:, ::2])`。
- **查询也要按位打包**：float32 查询会被拒绝，即使长度等于 `dim`。

## 下一步

- [HGraph](../indexes/hgraph.md) — 调整图度数、构建队列与搜索队列宽度。
- [BruteForce](../indexes/brute_force.md) — 精确扫描与生成真值。
- [pyvsag](../guide/pyvsag.md) — 诊断二进制 HGraph 索引，或重新打开索引文件。
- [Hamming kernel 基准测试](../resources/hamming_benchmark.md) — 在自己的硬件上测量计算实现与索引。
