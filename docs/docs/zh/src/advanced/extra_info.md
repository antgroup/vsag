<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp
-->

# Extra Info（附加信息）

`extra_info` 在索引内部为每条向量保存一段定长字节负载。可以用它存放类目 id、时间戳、权限标签等少量逐向量元数据，按 id 或随搜索结果读取，原地更新，并在搜索过程中基于它做过滤。

| 概览 | 说明 |
| --- | --- |
| 启用方式 | 顶层构建参数 `extra_info_size`：每条向量的负载字节数，创建索引后不可更改 |
| 完整支持 | [HGraph](../indexes/hgraph.md)、[LazyHGraph](../indexes/lazy_hgraph.md)、[BruteForce](../indexes/brute_force.md) |
| 语言 | 仅支持 C++17 及以上；`pyvsag` 未提供 `extra_info` |
| 公开头文件 | `include/vsag/dataset.h`、`include/vsag/index.h`、`include/vsag/filter.h`、`include/vsag/index_features.h` |
| 示例 | `examples/cpp/320_feature_extra_info.cpp`、`examples/cpp/324_feature_lazy_hgraph_extra_info.cpp` |
| 相关页面 | [过滤与混合搜索](filtered_search.md)、[持久化与加载](../scenarios/persistence.md) |

## 索引支持情况

| 索引 | `Build` / `Add` 时写入 | `GetExtraInfoByIds` | `UpdateExtraInfo` | 搜索结果携带负载 | `use_extra_info_filter` |
| --- | :---: | :---: | :---: | :---: | :---: |
| [HGraph](../indexes/hgraph.md)（`"hgraph"`） | 是 | 是 | 是 | 是 | 是 |
| [LazyHGraph](../indexes/lazy_hgraph.md)（`"lazy_hgraph"`） | 是 | 是 | 是 | 是 | 是 |
| [BruteForce](../indexes/brute_force.md)（`"brute_force"`） | 是 | 是 | 是 | 是 | 是 |
| [Pyramid](../indexes/pyramid.md)（`"pyramid"`） | 是 | 是 | 是 | 是 | 否（1） |
| [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`） | 是 | 是 | 否 | 否 | 否 |
| [IVF](../indexes/ivf.md)（`"ivf"`） | 是 | 否 | 否 | 否 | 否 |
| [SINDI](../indexes/sindi.md)（`"sindi"`）`[Legacy]` | 否（2） | 否 | 否 | 否 | 否 |

1. Pyramid 会设置 `SUPPORT_KNN_SEARCH_WITH_EX_FILTER`，但其搜索不读取 `use_extra_info_filter`；传给 Pyramid 的 `vsag::Filter` 仍通过 `CheckValid(int64_t)` 接收 id。
2. 以 `extra_info_size > 0` 创建 `sindi` 索引会返回 `INVALID_ARGUMENT`。稀疏向量需要负载时请使用 `sindi_v2`。

当 `extra_info_size > 0` 时，支持相应操作的索引会设置对应的能力标志。调用前请先用 `index->CheckFeature(...)` 检查：

| 能力标志 | 含义 |
| --- | --- |
| `vsag::SUPPORT_GET_EXTRA_INFO_BY_ID` | `GetExtraInfoByIds` 可返回已存储的负载。 |
| `vsag::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT` | `UpdateExtraInfo` 可替换单条负载，且线程安全。 |
| `vsag::SUPPORT_KNN_SEARCH_WITH_EX_FILTER` | 索引接受 `use_extra_info_filter`（Pyramid 见注 1）。 |

## 启用 Extra Info

在构建参数顶层添加整型字段 `extra_info_size`。不设置或设为 `0` 即禁用该特性。索引创建后该值不可更改；各索引与序列化格式的持久化规则见[持久化与内存](#持久化与内存)。

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "extra_info_size": 8,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 26,
        "ef_construction": 100
    }
}
```

LazyHGraph 同样从顶层读取 `extra_info_size`，不要把它放进 `lazy_hgraph` 或 `hgraph` 对象：

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "extra_info_size": 8,
    "lazy_hgraph": {
        "transition_threshold": 1000,
        "hgraph": {
            "base_quantization_type": "sq8",
            "max_degree": 26,
            "ef_construction": 100
        }
    }
}
```

## 最小可运行示例

下面的 C++17 程序构建一个负载为 8 字节（`uint32_t` 类目 id 加 `uint32_t` 时间戳）的 HGraph 索引，按 id 读取负载、更新一条负载，并在搜索时按类目 id 过滤。完整的可运行版本见 `examples/cpp/320_feature_extra_info.cpp`。

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

// 负载布局由调用方定义：第 0-3 字节为类目 id，第 4-7 字节为时间戳。
constexpr int64_t kExtraInfoSize = 8;

class CategoryFilter : public vsag::Filter {
public:
    CategoryFilter(uint32_t lo, uint32_t hi) : lo_(lo), hi_(hi) {
    }

    // use_extra_info_filter 为 true 时不会调用该重载。
    [[nodiscard]] bool
    CheckValid(int64_t /*id*/) const override {
        return true;
    }

    // 接收候选向量的负载；返回 true 表示保留该候选。
    [[nodiscard]] bool
    CheckValid(const char* data) const override {
        uint32_t category_id = 0;
        std::memcpy(&category_id, data, sizeof(category_id));
        return category_id >= lo_ && category_id <= hi_;
    }

    [[nodiscard]] float
    ValidRatio() const override {
        return 0.5F;
    }

private:
    uint32_t lo_;
    uint32_t hi_;
};

int
main() {
    vsag::init();
    const int64_t num_vectors = 1000;
    const int64_t dim = 128;

    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim);
    std::vector<char> extra_infos(num_vectors * kExtraInfoSize);
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist;
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        const uint32_t category_id = static_cast<uint32_t>(i % 10) + 1;
        const uint32_t timestamp = 1700000000U + static_cast<uint32_t>(i);
        char* payload = extra_infos.data() + i * kExtraInfoSize;
        std::memcpy(payload, &category_id, sizeof(category_id));
        std::memcpy(payload + sizeof(category_id), &timestamp, sizeof(timestamp));
    }
    for (auto& value : vectors) {
        value = dist(rng);
    }

    // 第 i 条向量的负载位于字节偏移 i * kExtraInfoSize 处。
    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->ExtraInfos(extra_infos.data())
        ->ExtraInfoSize(kExtraInfoSize)
        ->Owner(false);

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "extra_info_size": 8,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 26,
            "ef_construction": 100
        }
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    if (!index->Build(base).has_value()) {
        return 1;
    }

    // 按 id 读取负载，写入调用方分配的 count * kExtraInfoSize 字节缓冲区。
    if (index->CheckFeature(vsag::SUPPORT_GET_EXTRA_INFO_BY_ID)) {
        const std::vector<int64_t> lookup_ids = {0, 1, 2};
        const auto count = static_cast<int64_t>(lookup_ids.size());
        std::vector<char> out(count * kExtraInfoSize);
        if (!index->GetExtraInfoByIds(lookup_ids.data(), count, out.data()).has_value()) {
            return 1;
        }
    }

    // 只替换某条向量的负载，不改动向量本身。
    if (index->CheckFeature(vsag::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT)) {
        int64_t id = 0;
        std::vector<char> payload(kExtraInfoSize, 0);
        const uint32_t new_category = 5;
        std::memcpy(payload.data(), &new_category, sizeof(new_category));
        auto update = vsag::Dataset::Make();
        update->NumElements(1)
            ->Ids(&id)
            ->ExtraInfos(payload.data())
            ->ExtraInfoSize(kExtraInfoSize)
            ->Owner(false);
        auto updated = index->UpdateExtraInfo(update);
        if (!updated.has_value() || !updated.value()) {
            return 1;
        }
    }

    // 遍历过程中基于负载过滤，并从结果中读取负载。
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    const std::string search_params = R"({
        "hgraph": {"ef_search": 100, "use_extra_info_filter": true}
    })";
    vsag::FilterPtr filter = std::make_shared<CategoryFilter>(3, 7);
    auto result = index->KnnSearch(query, 10, search_params, filter);
    if (!result.has_value()) {
        return 1;
    }
    const char* infos = result.value()->GetExtraInfos();
    const int64_t info_size = result.value()->GetExtraInfoSize();
    for (int64_t i = 0; infos != nullptr && i < result.value()->GetDim(); ++i) {
        uint32_t category_id = 0;
        std::memcpy(&category_id, infos + i * info_size, sizeof(category_id));
        std::cout << result.value()->GetIds()[i] << " category=" << category_id << "\n";
    }
    return 0;
}
```

## 关键概念

### 负载布局与所有权

- VSAG 把负载视为不透明字节，只按偏移复制。布局、字节序和编码由调用方决定。
- `ExtraInfos` 缓冲区必须连续，长度为 `NumElements * extra_info_size` 字节，第 `i` 条向量从字节偏移 `i * extra_info_size` 开始。
- 数据集上的 `ExtraInfoSize` 必须等于索引的 `extra_info_size`。HGraph、SINDI_V2 和 `UpdateExtraInfo` 会拒绝不一致的调用。
- 设置 `Owner(false)` 时缓冲区仍归调用方所有，VSAG 在调用期间复制其中的字节。

### 读取负载

- **从搜索结果读取：** 支持该能力的索引会为每个返回 id 在结果 `Dataset` 中填入一条负载。通过 `GetExtraInfos()` 读取，并以 `GetExtraInfoSize()` 作为步长。
- **按 id 读取：** `GetExtraInfoByIds(ids, count, out)` 向调用方分配的缓冲区写入 `count * extra_info_size` 字节。不支持该能力的索引返回 `UNSUPPORTED_INDEX_OPERATION`。

### 更新负载

`UpdateExtraInfo` 接收只含一条记录（`NumElements(1)`）的数据集，包含该记录的 id 和 `extra_info_size` 字节的负载。id 不在索引中时返回 `false`。向量与图结构均保持不变。

### 基于负载过滤

- 在搜索参数的 `hgraph` 对象中设置 `"use_extra_info_filter": true`，并向 `KnnSearch` 传入 `vsag::FilterPtr`。BruteForce 也接受写在 `brute_force` 对象中或顶层的该字段。
- 开启后，搜索会把每个候选的负载传给 `CheckValid(const char* data)`，不再调用 `CheckValid(int64_t id)`。返回 `true` 表示保留该候选。
- 被拒绝的候选不会进入结果集，因此不会出现先取 top-`k` 再过滤导致的召回损失。
- 搜索会为每个待检查的候选读取负载，因此请保持负载紧凑，并把参与过滤的字段放在负载开头。

### LazyHGraph

- flat 阶段写入的负载会在转换时迁移到内部 HGraph。
- `GetExtraInfoByIds`、`UpdateExtraInfo`、搜索结果携带负载以及 `use_extra_info_filter` 在转换前后均可用；转换前，过滤在精确扫描中执行。
- 序列化 LazyHGraph 会保留当前阶段和全部已存储负载，参见 `examples/cpp/324_feature_lazy_hgraph_extra_info.cpp`。

### 持久化与内存

- **基于 footer 的 `Serialize` / `Deserialize`：** HGraph、LazyHGraph、BruteForce、Pyramid 和 SINDI_V2 会持久化 `extra_info_size` 与全部负载；调用 `Deserialize` 前需以相同的 `extra_info_size` 创建目标索引。IVF 仅在内存中保留负载，序列化时会将 `extra_info_size` 写为 `0`。
- **流式 `SerializeStreaming` / `Index::Load`（及 `DeserializeStreaming`）：** HGraph、Pyramid 和 SINDI_V2 会在流式快照中保存 `extra_info_size` 与负载数据块。**BruteForce 的 `SerializeStreaming` 不会写入 `extra_info_size` 或负载数据块**：通过 `Index::Load` 或 `DeserializeStreaming` 恢复流式 BruteForce 快照会得到 `extra_info_size == 0` 的索引并丢失全部负载，同时导致开启 `use_extra_info_filter` 的搜索回退为 ID 过滤（`CheckValid(int64_t)`）。BruteForce 携带 `extra_info`（尤其是权限或访问控制标签）时，请务必使用基于 footer 的 `Serialize` / `Deserialize`。LazyHGraph 不支持流式序列化（返回 `UNSUPPORTED_INDEX_OPERATION`）。
- 负载存储开销为 `extra_info_size * num_elements` 字节；支持内存估算的索引会将其计入 `EstimateMemory`。

## 常见问题

- VSAG 只从构建参数顶层读取 `extra_info_size`，不会从 `index_param`、`lazy_hgraph` 或 `hgraph` 中读取。
- 对 `extra_info_size > 0` 的 BruteForce 索引使用 `SerializeStreaming` 会在恢复后丢失负载，并使负载过滤回退为 ID 过滤；请改用基于 footer 的 `Serialize` / `Deserialize`。
- 数据集的 `ExtraInfoSize` 与索引的 `extra_info_size` 不一致时，HGraph、SINDI_V2 和 `UpdateExtraInfo` 会拒绝调用。无论使用哪种索引，都应保持两者一致。
- 开启 `use_extra_info_filter` 但未重写 `CheckValid(const char*)` 时，所有候选都会被保留，因为默认实现返回 `true`。
- `UpdateExtraInfo` 一次只能更新一条记录，传入多条会失败。
- 该特性仅提供 C++ 接口，`pyvsag` 中无法使用 `extra_info`。

## 后续阅读

- [过滤与混合搜索](filtered_search.md)：对比 `extra_info` 过滤、ID 过滤和属性过滤。
- [HGraph](../indexes/hgraph.md) 与 [LazyHGraph](../indexes/lazy_hgraph.md)：完整支持该特性的索引的构建与搜索参数。
- [持久化与加载](../scenarios/persistence.md)：保存和恢复携带负载的索引。
