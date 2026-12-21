<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 查询模式：范围、迭代与按 ID 算距离

除常规 top-`k` 近邻检索（`KnnSearch`）外，VSAG 还提供按距离半径截断的范围搜索（`RangeSearch`）、保留遍历状态的分页迭代搜索（`IteratorContext` / `SearchSession`），以及对指定向量 ID 直接打分的距离计算接口（`CalcDistanceById` / `CalcDistancesById`）。请根据业务是按距离阈值过滤、按需流式补召，还是对外部候选集重排来选择对应的查询模式。

| 速览项 | 说明 |
| --- | --- |
| 查询模式 | `RangeSearch`、`KnnSearch` 顶层 `"threshold"`、`IteratorContext` / `SearchSession`、`CalcDistanceById` / `CalcDistancesById` |
| 语言支持 | C++17+（全部模式）；Python `pyvsag`（`range_search`、`"threshold"`、`calc_distances_by_id`）；[C API](../guide/c_api.md) |
| 公开头文件 | `include/vsag/index.h`、`include/vsag/iterator_context.h`、`include/vsag/search_session.h`、`include/vsag/search_request.h` |
| 相关文档 | [核心概念](../guide/core_concepts.md#度量语义)、[过滤与混合搜索](../advanced/filtered_search.md)、[Extra Info（附加信息）](../advanced/extra_info.md) |

## 查询模式对比与选型

| 查询模式 | 输出契约 | 适用场景 |
| --- | --- | --- |
| `KnnSearch` + 顶层 `"threshold"` | 返回最多 `k` 条且满足 `distance <= threshold` 的近邻 | 已有明确 `k` 上限，同时希望剔除距离超过阈值的弱相关结果。 |
| `RangeSearch` | 返回所有满足 `distance <= radius` 的结果（可用 `limited_size` 封顶） | 相似去重、聚类邻域提取或按阈值召回，命中条数随查询点局部密度变化。 |
| `IteratorContext` / `SearchSession` | 不重启图遍历，按批次增量拉取互不重叠的候选页 | [HGraph](../indexes/hgraph.md) 上的游标分页，或配合外部业务规则边拉取边后过滤。 |
| `CalcDistanceById` / `CalcDistancesById` | 不执行图或分桶检索，直接计算查询与指定 ID 的距离（支持 `topk` 排序） | 外部召回候选重排、多路混合检索融合打分或离线召回率核验。 |

### 索引能力支持矩阵

| 索引 | `KnnSearch` `"threshold"` | `RangeSearch` | 迭代 / `SearchSession` | `CalcDistanceById` / `CalcDistancesById` |
| --- | :---: | :---: | :---: | :---: |
| [HGraph](../indexes/hgraph.md)（`"hgraph"`） | 支持 | 支持 (1) | 支持 (2) | 支持 (3) |
| [IVF](../indexes/ivf.md)（`"ivf"`） | 支持 | 支持 (1) | 不支持 | 支持 (3) |
| [LazyHGraph](../indexes/lazy_hgraph.md)（`"lazy_hgraph"`） | 支持 | 支持 (1) | 不支持 | 支持 (3) |
| [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`） | 支持 | 支持 | 不支持 | 支持（`DatasetPtr`） |
| [SINDI](../indexes/sindi.md)（`"sindi"`） | 支持 | 支持 | 不支持 | 支持（`DatasetPtr`） |
| [SIMQ](../indexes/simq.md)（`"simq"`） | 支持 | 支持 | 不支持 | 支持（`DatasetPtr`） |
| [WARP](../indexes/warp.md)（`"warp"`） | 支持 | 支持 (1) | 不支持 | 支持（`DatasetPtr`） |
| [Pyramid](../indexes/pyramid.md)（`"pyramid"`） | 支持 | 支持 | 不支持 | 支持 (3) |
| [BruteForce](../indexes/brute_force.md)（`"brute_force"`） | 支持 | 支持 (1) | 不支持 | 支持 (3) |

1. `CheckFeature(vsag::SUPPORT_RANGE_SEARCH)`（Python `index.supports("range_search")`）仅在无需训练的基础量化器下公布：HGraph 要求 `fp32`、`fp16`、`bf16`、`sq8_local`、`sq4_local` 或 `binary`；IVF 要求 `fp32`、`fp16` 或 `bf16`；BruteForce 要求 `fp32`、`fp16`、`bf16` 或 `binary`；WARP 要求 `fp32` 或 `bf16`；LazyHGraph、Pyramid、SINDI_V2、SINDI 与 SIMQ 始终开启。若通过通用懒加载（`"lazy": {"enabled": true}`）包装使用有损训练量化器（如 `sq8`）的 HGraph 或 IVF，调用 `RangeSearch` 会返回 `UNSUPPORTED_INDEX_OPERATION`。
2. 目前仅 HGraph 支持 `SUPPORT_KNN_ITERATOR_FILTER_SEARCH`（`IteratorContext`）与 `SUPPORT_CONTINUE_SEARCH_SESSION`（`SearchSession`），调用前请通过 `index->CheckFeature(...)` 动态检查。
3. 全部九种索引均支持 `SUPPORT_CAL_DISTANCE_BY_ID` 与多查询批量能力 `SUPPORT_BATCH_CALC_DISTANCE_BY_ID`。裸指针 `const float*` 重载仅适用于 `"float32"` 稠密单向量索引；非 FP32 稠密索引（`float16`、`bfloat16`、`int8`）、二进制索引、稀疏索引及多向量索引必须传入 `DatasetPtr`。

## 范围搜索

`RangeSearch`（`include/vsag/index.h`）接收单条查询向量（`NumElements(1)`），按距离升序返回所有满足 **`distance <= radius`**（要求 `radius >= 0.0F`）的近邻结果。与 `KnnSearch` 一样，它提供无过滤、`BitsetPtr`、`std::function<bool(int64_t)>` 和 `FilterPtr` 四种重载（过滤器布尔极性见[过滤与混合搜索](../advanced/filtered_search.md)，完整工程示例见 `examples/cpp/302_feature_range_search.cpp`）。

### 半径度量、`limited_size` 与 `"threshold"` 替代方案

- **半径与距离度量一致**：`radius` 遵循创建索引时指定的 `metric_type` 及“距离越小越相近”约定（详见[度量语义](../guide/core_concepts.md#度量语义)）：
  - `"l2"`：欧氏距离的**平方**（`sum((q_i - x_i)^2) <= radius`，**不开方**）。
  - `"ip"`：`1 - dot(q, x) <= radius`。注意 `RangeSearch` 要求 `radius >= 0.0F`；若未归一化向量的内积大于 `1.0`（即 `1 - dot < 0`）且需要按负数距离截断，请改用 `KnnSearch` 的顶层 `"threshold"`。
  - `"cosine"`：`1 - cosine_similarity(q, x) <= radius`（理论范围 `[0, 2]`）。
- **`limited_size` 条数封顶**：
  - `limited_size = -1`（默认，或任意负数）：返回半径内的全部命中结果，不设上限。
  - `limited_size >= 1`：在满足半径条件的候选中最多返回距离最近的 `limited_size` 条，防止热点区域结果集暴涨。
  - `limited_size = 0`：非法参数，直接返回 `ErrorType::INVALID_ARGUMENT`。
- **`KnnSearch` 顶层 `"threshold"` 替代方案**：在 `KnnSearch` 搜索参数 JSON 顶层传入 `"threshold"`（或在 `SearchRequest` 上设置 `threshold_`），即可将 top-`k` 结果截断到 `distance <= threshold`。与 `RangeSearch` 不同，顶层 `"threshold"` 支持全部量化器（包括 `sq8`、`pq` 与 `rabitq`），且在 `"ip"` 下允许负数阈值。

### C++ 与 Python 示例

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kRows = 500;
    constexpr int64_t kDim = 32;
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.0F);
    for (int64_t i = 0; i < kRows; ++i) {
        ids[i] = i;
        vecs[i * kDim] = static_cast<float>(i) * 0.02F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"base_quantization_type": "fp16", "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    index->Build(base).value();

    std::vector<float> qvec(kDim, 0.0F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);

    // 1. RangeSearch：返回平方 L2 距离 <= 0.25 的最近 20 条结果
    if (index->CheckFeature(vsag::SUPPORT_RANGE_SEARCH)) {
        const char* range_params = R"({"hgraph": {"ef_search": 64}})";
        auto hits = index->RangeSearch(query, /*radius=*/0.25F, range_params, /*limited_size=*/20).value();
        std::cout << "Range 命中数: " << hits->GetDim() << "\n";
    }

    // 2. KnnSearch 配合顶层 "threshold"：返回最多 10 条且距离 <= 0.25 的结果
    const char* knn_cutoff_params = R"({"threshold": 0.25, "hgraph": {"ef_search": 64}})";
    auto top_hits = index->KnnSearch(query, /*k=*/10, knn_cutoff_params).value();
    std::cout << "带阈值 KNN 命中数: " << top_hits->GetDim() << "\n";
    return 0;
}
```

在 Python（`pyvsag`）中，`index.range_search(point, threshold, parameters)` 接收一维稠密查询向量（`float32`、`float16` 或 `bfloat16`；`"binary"` 索引为按位打包的 `uint8`），返回一维 `np.int64` 与 `np.float32` 组成的 `(ids, distances)` 元组（`range_search_with_statistics` 额外返回统计 JSON 字符串）。`pyvsag` 内部固定 `limited_size = -1`；若需在 Python 中同时限制返回条数与距离上界，请使用带顶层 `"threshold"` 的 `knn_search`：

```python
import json
import numpy as np
import pyvsag

dim = 32
index = pyvsag.Index("hgraph", json.dumps({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": dim,
    "index_param": {"base_quantization_type": "fp16", "max_degree": 16, "ef_construction": 100},
}))
vectors = np.random.default_rng(42).random((500, dim), dtype=np.float32)
ids = np.arange(500, dtype=np.int64)
index.build(vectors=vectors, ids=ids, num_elements=500, dim=dim)

query = vectors[0]
assert index.supports("range_search")
hit_ids, hit_dists = index.range_search(query, 0.5, json.dumps({"hgraph": {"ef_search": 64}}))

# 同时限制返回条数（k=10）与距离上界（threshold=0.5）：
capped_ids, capped_dists = index.knn_search(
    query, 10, json.dumps({"threshold": 0.5, "hgraph": {"ef_search": 64}})
)
```

## 迭代式搜索

迭代式搜索在多次调用之间保留 [HGraph](../indexes/hgraph.md) 的图遍历前沿与已访问状态，分批拉取互不重叠的候选结果。该能力目前面向 C++ 提供两套互补接口（`pyvsag` 尚未暴露有状态迭代器）：

| 接口 | 能力枚举与头文件 | 生命周期归属与单次调用灵活性 |
| --- | --- | --- |
| `vsag::IteratorContext*` | `SUPPORT_KNN_ITERATOR_FILTER_SEARCH`（`include/vsag/iterator_context.h`） | 首次调用分配裸指针，调用方必须负责 `delete ctx`；同一上下文内查询、过滤器与度量保持固定。 |
| `vsag::SearchSession` `[Experimental]` | `SUPPORT_CONTINUE_SEARCH_SESSION`（`include/vsag/search_session.h`） | `OpenSearchSession` 返回 RAII `std::unique_ptr<SearchSession>`；允许每次 `Next` 动态调整 `max_candidates`、`ef_search`、`"threshold"` 与 `filter`。 |

### 使用 `IteratorContext` 分页与外部后过滤

将初始为 `nullptr` 的 `vsag::IteratorContext*` 传入 `KnnSearch(query, k, params, filter, iter_ctx, is_last_search)`（或在 `vsag::SearchRequest` 中设置 `enable_iterator_search_ = true` 与 `p_iter_ctx_ = &ctx`；旧版 `include/vsag/search_param.h` 中的 `vsag::SearchParam` 已弃用）。首次调用自动初始化 `ctx`，后续调用在原有图游标上继续扩展并返回不重复的候选页（参考 `examples/cpp/313_feature_search_allocator.cpp` 与 `examples/cpp/314_feature_hgraph_search_allocator.cpp`）：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kRows = 400;
    constexpr int64_t kDim = 16;
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.1F);
    for (int64_t i = 0; i < kRows; ++i) {
        ids[i] = i;
        vecs[i * kDim] = static_cast<float>(i) * 0.01F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 16,
        "index_param": {"base_quantization_type": "sq8", "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    index->Build(base).value();

    std::vector<float> qvec(kDim, 0.2F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);
    const char* search_params = R"({"hgraph": {"ef_search": 64, "skip_ratio": 0.7}})";

    // 每批拉取 16 条候选，直到攒够 10 条通过外部业务校验的 ID
    std::vector<int64_t> accepted;
    vsag::IteratorContext* ctx = nullptr;
    while (accepted.size() < 10) {
        auto page = index->KnnSearch(query, /*k=*/16, search_params,
                                     /*filter=*/vsag::FilterPtr{}, ctx,
                                     /*is_last_search=*/false);
        if (!page.has_value() || page.value()->GetDim() == 0) {
            break;
        }
        for (int64_t i = 0; i < page.value()->GetDim() && accepted.size() < 10; ++i) {
            int64_t id = page.value()->GetIds()[i];
            if (id % 3 == 0) {  // 模拟外部后过滤或精排判定
                accepted.push_back(id);
            }
        }
    }
    // 可选：若还需取出上下文内部已缓存的尾部候选，可再发起一次 is_last_search=true 的调用
    delete ctx;  // 必须执行：由调用方销毁 ctx 以释放堆与位图内存
    std::cout << "收集结果数: " << accepted.size() << "\n";
    return 0;
}
```

`IteratorContext` 关键规则：

- **资源释放依赖 `delete ctx`**：`is_last_search = true` **不是**清理步骤，它仅把已缓存在 `ctx` 内部的尾部候选吐出（仍受当次调用的 `k` 截断）；无论是否执行尾部排空，结束时都必须 `delete ctx`。
- **`SearchWithRequest` 组合限制**：在 `SearchRequest` 上开启迭代模式仅支持 HGraph 单查询 KNN，可配合 `req.filter_` 与 `req.threshold_`（此时 `params_str_` 中的 `"threshold"` 会被忽略），不支持 `SearchMode::RANGE_SEARCH`、`distance_batch_func_`、`enable_attribute_filter_` 及 `expected_labels_`。

### RAII `SearchSession`（实验性）

`Index::OpenSearchSession`（`include/vsag/search_session.h`，完整示例见 `examples/cpp/332_feature_search_session.cpp`）会深拷贝查询向量并持有底层存储引用，返回单消费者 `std::unique_ptr<vsag::SearchSession>`，在析构或调用幂等的 `Close()` 时自动释放遍历状态：

```cpp
#include <vsag/vsag.h>

void StreamWithSession(const vsag::IndexPtr& index, const vsag::DatasetPtr& query) {
    if (!index->CheckFeature(vsag::SUPPORT_CONTINUE_SEARCH_SESSION)) {
        return;
    }
    auto opened = index->OpenSearchSession(query);
    if (!opened.has_value()) {
        return;
    }
    auto session = std::move(opened.value());
    vsag::SearchSessionNextOptions opts{
        /*max_candidates=*/10,
        R"({"hgraph": {"ef_search": 64}})",
        /*filter=*/nullptr,
    };
    while (session->HasMore()) {
        auto page = session->Next(opts);
        if (!page.has_value() || page.value()->GetDim() == 0) {
            break;  // 当前过滤/阈值条件下无更多匹配时必须退出循环
        }
        // 消费 page.value()；单页内按距离排序，已交付的 ID 不会再次返回
    }
}
```

在两次 `Next` 调用之间更换 `opts.filter`、放宽 `"threshold"` 或切换重排开关时，`SearchSession` 会重新评估所有已发现但尚未交付的候选 ID。由于过滤导致的空批次不会关闭会话，循环内必须检查 `page.value()->GetDim() == 0` 并退出，切勿仅凭 `while (session->HasMore())` 循环。`SearchSession` 支持常规 HGraph 标签/附加信息过滤、距离阈值与精确重排；拒绝共享去重存储、强制删除、开启中的 MCI 或共轭图搜索、专用 RaBitQ 搜索、并行/超时/factor/暴搜回退/跳数限制及显式跳过策略。

## 按 ID 计算距离

`CalcDistanceById`（单 ID）与 `CalcDistancesById`（批量 ID）无需执行索引遍历，直接计算查询向量与指定外部 ID 已存向量之间的距离（声明见 `include/vsag/index.h`，完整示例见 `examples/cpp/306_feature_calculate_distance_by_id.cpp`）：

```cpp
// 单 ID：若 id 不存在或已删除，返回 ErrorType::INVALID_ARGUMENT 错误
tl::expected<float, Error>
CalcDistanceById(const float* vector, int64_t id, bool calculate_precise_distance = true) const;
tl::expected<float, Error>
CalcDistanceById(const DatasetPtr& vector, int64_t id, bool calculate_precise_distance = true) const;

// 批量 ID：缺失或已删除的 ID 对应 GetValids()[i] == false 且 GetDistances()[i] == NaN
tl::expected<DatasetPtr, Error>
CalcDistancesById(const float* query, const int64_t* ids, int64_t count,
                  bool calculate_precise_distance = true, int64_t topk = -1) const;
tl::expected<DatasetPtr, Error>
CalcDistancesById(const DatasetPtr& query, const int64_t* ids, int64_t count,
                  bool calculate_precise_distance = true, int64_t topk = -1) const;
```

<a id="c-implementation-migration"></a>

> **弃用别名与 C++ 实现迁移（`CalDistanceById` -> `CalcDistancesById`）**：历史批量拼写 `CalDistanceById` 在 1.1 迁移窗口内作为 `[[deprecated]]` 公共转发别名保留，直接转发至正式虚函数 `CalcDistancesById`。自定义 `vsag::Index` 子类必须直接重写 `CalcDistancesById`，并使用匹配版本的头文件与库重新编译。

### 查询表示、缺失 ID 判定与计算精度

| 索引与 `dtype` 配置 | 单 ID 查询入参 | 多查询批量入参（`Q = NumElements()`） |
| --- | --- | --- |
| 稠密 `"float32"`（`hgraph`、`ivf`、`lazy_hgraph`、`pyramid`、`brute_force`） | `const float*`，或单行 `DatasetPtr`（`Float32Vectors`） | 含 `Float32Vectors` 的 `DatasetPtr` |
| 稠密 `"float16"`、`"bfloat16"`、`"int8"` | 单行 `DatasetPtr`（`Float16Vectors` 或 `Int8Vectors`） | 含 `Float16Vectors` 或 `Int8Vectors` 的 `DatasetPtr` |
| 二进制 `"binary"`（`hgraph`、`brute_force`） | 单行 `DatasetPtr`（`BinaryVectors`） | 含 `BinaryVectors` 的 `DatasetPtr` |
| 稀疏 `"sparse"`（`sindi_v2`、`sindi`、稀疏 `hgraph`） | 单行 `DatasetPtr`（`SparseVectors`） | 含 `SparseVectors` 的 `DatasetPtr` |
| 多向量（`simq`、`warp`） | 单行 `DatasetPtr`（`MultiVectors` / `Float16MultiVectors` + `MultiVectorDim`） | 含 `MultiVectors` / `Float16MultiVectors` + `MultiVectorDim` 的 `DatasetPtr` |

- **缺失或已删除 ID 的返回语义（不再使用 `-1`）**：在 `"ip"` 度量下合法距离可能为负数，因此 VSAG **不会**用 `-1` 表示缺失 ID。单 ID `CalcDistanceById` 在 ID 不存在或已标记删除时返回 `tl::unexpected`（`ErrorType::INVALID_ARGUMENT`）；批量 `CalcDistancesById` 则通过 `const bool* result->GetValids()`（仅当 `count == 0` 时为 `nullptr`）逐项标记有效性，缺失项的 `GetValids()[i]` 为 `false`、距离值为 `quiet_NaN()`。
- **批量 `topk` 与多查询行优先布局**：对 `Q` 条查询、每条查询 `count` 个候选 ID，必须按行优先传入 `Q * count` 个 ID（`ids[q * count + j]`），接口不会将单份候选列表隐式广播到多条查询。`topk == -1` 时 `GetDim()` 为 `count`，保持输入顺序且不返回 `GetIds()`；`topk > 0` 时每行返回按距离升序排列的 `min(topk, count)` 条结果并填充 `GetIds()`，无效 ID 排在所有有效距离之后（仅当有效 ID 不足 `topk` 时才出现在行尾）。
- **`calculate_precise_distance` 精度选择**：`true`（默认）优先读取索引保留的原始向量或重排/rerank 高精度编码（若重排层落盘则可能触发磁盘 I/O），但**不会**还原构建时已丢弃的原始浮点向量；`false` 直接使用基础量化编码打分。IVF 的 `pqfs` 仅支持作为基础分桶编码按 32 向量打包解码算距离，不支持作为 flat 重排编码。

### C++ 与 Python 示例

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kDim = 8;
    std::vector<int64_t> base_ids = {10, 20, 30};
    std::vector<float> base_vecs(3 * kDim, 0.5F);

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 8,
        "index_param": {"base_quantization_type": "sq8", "use_reorder": true,
                        "precise_quantization_type": "fp32", "max_degree": 8, "ef_construction": 32}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Dim(kDim)->Ids(base_ids.data())->Float32Vectors(base_vecs.data())->Owner(false);
    index->Build(base).value();

    std::vector<float> qvec(kDim, 0.25F);

    // 1. 单 ID：缺失 ID 99 返回 ErrorType::INVALID_ARGUMENT
    auto d10 = index->CalcDistanceById(qvec.data(), /*id=*/10);
    auto d99 = index->CalcDistanceById(qvec.data(), /*id=*/99);
    std::cout << "id=10 dist=" << d10.value() << ", id=99 valid=" << d99.has_value() << "\n";

    // 2. 批量 ID（topk=2）：通过 GetValids() 判断条目是否有效
    std::vector<int64_t> candidates = {99, 30, 10};
    auto batch = index->CalcDistancesById(
        qvec.data(), candidates.data(), static_cast<int64_t>(candidates.size()),
        /*calculate_precise_distance=*/true, /*topk=*/2).value();
    const int64_t* out_ids = batch->GetIds();
    const float* out_dists = batch->GetDistances();
    const bool* valids = batch->GetValids();
    for (int64_t i = 0; i < batch->GetDim(); ++i) {
        if (valids[i]) {
            std::cout << "rank " << i << ": id=" << out_ids[i] << " dist=" << out_dists[i] << "\n";
        }
    }
    return 0;
}
```

在 `pyvsag` 中，`index.calc_distances_by_id(query, ids)`（兼容旧别名 `cal_distance_by_id`）接收一维 `float32` 查询向量（`"binary"` 索引为按位打包的 `uint8`）与一维 `int64` ID 数组，返回一维 `np.float32` 距离数组；缺失或已删除的 ID 表现为 `NaN`：

```python
import numpy as np

# 复用前文构建的 float32 HGraph 索引：
candidates = np.array([0, 2, 999999], dtype=np.int64)
dists = index.calc_distances_by_id(query, candidates)
valid_mask = ~np.isnan(dists)  # [True, True, False]
```

## 常见约束

- **平方 L2 与负数内积距离**：`"l2"` 度量下的 `RangeSearch` `radius`、`"threshold"` 及返回距离均为平方值（`L2Sqr`）。`"ip"` 度量返回 `1 - dot(q, x)`，当 `dot > 1` 时距离为负数；`RangeSearch` 拒绝 `radius < 0`，负数阈值截断请使用 `KnnSearch` 顶层 `"threshold"`。
- **`RangeSearch` 禁止 `limited_size == 0` 且受量化器限制**：传入 `limited_size = 0` 会报错 `INVALID_ARGUMENT`（不限数量请传 `-1`，封顶请传正整数）。调用前请检查 `CheckFeature(vsag::SUPPORT_RANGE_SEARCH)`（`index.supports("range_search")`），有损训练量化器场景可改用带顶层 `"threshold"` 的 `KnnSearch`。
- **迭代器内存释放、并发变更禁忌与 `HasMore()` 空页退出**：`IteratorContext` 使用完毕后必须执行 `delete iter_ctx`（`is_last_search = true` 不会释放内存）。`IteratorContext` 或 `SearchSession` 存活期间严禁并发修改索引或跨线程共享同一实例；`SearchSession` 循环中遇到 `page->GetDim() == 0` 必须立即退出。
- **切勿用 `distance == -1` 检测缺失 ID**：单 ID `CalcDistanceById` 对不存在或已删除的 ID 返回 `ErrorType::INVALID_ARGUMENT`；批量 `CalcDistancesById` 则将 `GetValids()[i]` 置为 `false` 并写入 `NaN` 距离（Python 中用 `np.isnan` 判断）。
- **多查询 `CalcDistancesById` 不自动广播候选 ID**：当 `query->GetNumElements() > 1` 时，`ids` 数组长度必须为 `NumElements() * count`（按行优先 `ids[q * count + j]` 排列）。

## 下一步

- 在范围、迭代或近邻检索中叠加过滤条件：[过滤与混合搜索](../advanced/filtered_search.md)。
- 核对距离公式与量化分级模型：[核心概念](../guide/core_concepts.md#度量语义)。
- 查阅各索引的运行期搜索参数：[索引总览](../indexes/)。
