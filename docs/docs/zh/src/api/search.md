<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# 搜索请求与过滤器

本页介绍控制相似性检索与候选过滤的公开类型：[`SearchRequest`](#searchrequest)、[`Filter`](#filter)（含 `ConcurrentFilterProvider`）、[`Bitset`](#bitset)、[`IteratorContext`](#iteratorcontext)、[`SearchSession`](#searchsession)，以及已废弃的 [`SearchParam`](#searchparam已废弃)。

## `SearchRequest`

声明于 `include/vsag/search_request.h`。`SearchRequest` 将 [`Index::SearchWithRequest`](index_class.md#searchwithrequest) 的全部检索选项聚合在同一个值结构体中；按需填写字段，其余保持默认值即可。

```cpp
#include <vsag/vsag.h>

tl::expected<vsag::DatasetPtr, vsag::Error>
run_knn(const vsag::IndexPtr& index, const vsag::DatasetPtr& query) {
    vsag::SearchRequest request;
    request.query_ = query;  // 单条查询向量（HGraph/IVF 亦支持多行批量查询）
    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.topk_ = 10;
    request.params_str_ = R"({"hgraph": {"ef_search": 100}})";
    return index->SearchWithRequest(request);
}
```

### `SearchMode`

```cpp
enum class SearchMode {
    KNN_SEARCH = 1,    // 返回 top-k 个最近邻向量
    RANGE_SEARCH = 2,  // 返回距离不超过 radius_ 的全部向量
};
```

### 基础字段

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `query_` | `DatasetPtr` | `nullptr` | 查询数据集；HGraph 与 IVF 的 KNN 模式支持多向量批量查询，其余请求要求单条查询。 |
| `mode_` | `SearchMode` | `KNN_SEARCH` | 选择 KNN 检索（`KNN_SEARCH`）或范围检索（`RANGE_SEARCH`）。 |
| `topk_` | `int64_t` | `10` | KNN 模式返回的近邻数量（必须为正整数）。 |
| `threshold_` | `std::optional<float>` | `std::nullopt` | KNN 模式的可选闭区间距离上限（仅返回 `distance <= *threshold_` 的结果）。 |
| `radius_` | `float` | `0.5F` | 范围检索的最大距离阈值（必须非负）。 |
| `limited_size_` | `int64_t` | `-1` | 范围检索的最大返回条数（`-1` 表示不限制）。 |
| `params_str_` | `std::string` | `""` | 算法特有的运行期搜索 JSON 参数（如 `ef_search`、`scan_buckets_count`）。 |

### 自定义查询距离回调

`distance_batch_func_` 允许应用代码直接按稳定的外部向量 ID 计算查询打分（有限值，越小越优），从而在 VSAG 外部维护自定义查询表示：

```cpp
#include <cstdint>
#include <vsag/vsag.h>

void
attach_custom_scorer(vsag::SearchRequest& request) {
    request.distance_batch_size_ = 32;
    request.distance_batch_func_ = [](const int64_t* ids, uint64_t count, float* scores) {
        for (uint64_t i = 0; i < count; ++i) {
            scores[i] = static_cast<float>(ids[i] % 97);
        }
    };
}
```

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `distance_batch_func_` | `SearchDistanceBatchFunc` | `nullptr` | 按顺序为 `ids[0..count)` 写入有限距离分（值越小排序越靠前）。 |
| `distance_batch_size_` | `uint64_t` | `1` | 单次回调提交的最大 ID 数量（启用回调时必须 `>= 1`）。 |
| `profile_` | `std::shared_ptr<SearchProfile>` | `nullptr` | IVF 单查询自定义距离 KNN 的可选耗时与 CPU 剖析对象（`include/vsag/search_profile.h`）。 |

调用契约与各索引支持情况：
- **回调契约**：单次请求内同一 ID 的分值必须稳定且为有限浮点数，不得依赖批次划分或调用顺序；开启 IVF `parallelism > 1` 时回调与 `filter_` 均须线程安全。
- **`brute_force`**：支持自定义回调下的精确 KNN 与范围搜索。
- **`hgraph`**：仅支持单查询回调 KNN（允许 `query_` 为 `nullptr`）。回调驱动图遍历与结果排序，为保持图连通性可能评估被过滤节点但绝不将其返回；不支持并行检索或 `brute_force_threshold`。
- **`ivf`**：支持单查询回调 KNN（自动关闭重排，拒绝范围搜索、`disable_bucket_scan` 与桶内子图检索）。常规 IVF 用 `query_` 和内置度量做桶路由；以 `kmedoids` 训练且未显式指定 `bucket_ids_` 的 IVF 则先通过该回调对所有中心点文档 ID 打分选桶，因此所有 medoid ID 必须保持可打分。
- **IVF 并行与 `SearchProfile`**：设置 `{"ivf":{"scan_buckets_count":8,"parallelism":4}}` 时，工作线程先执行属性过滤再调用打分回调，并仅对通过分数门槛的候选执行 `filter_`（当存在属性索引且未设超时时按全局分数顺序过滤）。为单次请求绑定独立的 `std::make_shared<vsag::SearchProfile>()`，检索返回后调用 `profile_->ToString()` 即可输出剖析报告。

### IVF 桶路由

在 `params_str_` 中传入 `{"ivf":{"scan_buckets_count":N,"disable_bucket_scan":true}}` 会启用仅路由模式，结果 `Dataset` 返回选中的桶 ID 而非向量标签：`GetNumElements()` 为查询条数，`GetDim()` 为 `scan_buckets_count`，`GetIds()` 存放桶 ID（空槽位为 `-1`），`GetDistances()` 存放到桶中心的距离。此时所有过滤器、`topk_`、范围限制、重排与 `expected_labels_` 均被忽略。

### IVF 桶 ID 旁路

`bucket_ids_` 允许调用方直接指定待扫描的桶 ID，跳过 IVF 内部的中心点桶路由：

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `bucket_ids_` | `std::vector<std::vector<int64_t>>` | `{}` | 按查询行组织的预选桶 ID 列表；为空时执行默认 IVF 桶路由。 |

`bucket_ids_` 非空时的约束：
- 支持单查询与批量 IVF KNN（返回 `GetNumElements() x topk_` 矩阵，缺失项填充 `-1` 与 `+infinity`）。
- 外层向量长度必须等于查询条数，每条查询对应一个非空桶 ID 列表，桶 ID 须位于 `[0, bucket_count)` 范围内且无重复，扫描顺序由调用方决定。
- 与 `disable_bucket_scan: true` 互斥；批量 IVF KNN 同时拒绝 `distance_batch_func_` 与 `expected_labels_`。

### 过滤字段

同时启用多种过滤机制时，各过滤条件按逻辑**与（AND）**组合：

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `enable_attribute_filter_` | `bool` | `false` | 启用结构化属性过滤。 |
| `attribute_filter_str_` | `std::string` | `""` | 类 SQL 属性过滤表达式（`enable_attribute_filter_` 为 `true` 且 `expression_` 为空时解析）。 |
| `expression_` | `ExprPtr` | `nullptr` | 由 `AstParse` 预解析的属性过滤语法树；非空时优先于 `attribute_filter_str_`。 |
| `enable_filter_` | `bool` | `false` | 启用自定义 [`Filter`](#filter) 谓词过滤。 |
| `filter_` | `FilterPtr` | `nullptr` | `Filter` 实例（`CheckValid(id) == true` 表示**保留**）。 |
| `enable_bitset_filter_` | `bool` | `false` | 启用 [`Bitset`](#bitset) 位图过滤。 |
| `bitset_filter_` | `BitsetPtr` | `nullptr` | `Bitset` 掩码（`Test(id) == true` 表示**排除**）。 |

对于高频复用的属性过滤条件，可配合 `Index::GetAttrTypeSchema()` 调用 `AstParse`（声明于 `include/vsag/search_request.h`）预先解析一次：

```cpp
// ExprPtr AstParse(const std::string& filter_condition_str, const AttrTypeSchema* schema = nullptr);
auto expr = vsag::AstParse(R"(category = "electronics" AND price != 1000)",
                           index->GetAttrTypeSchema());
```

详见[过滤与混合搜索](../advanced/filtered_search.md)。

### 资源与迭代器字段

| 字段 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `search_allocator_` | `Allocator*` | `nullptr` | 单次搜索临时内存分配器；为 `nullptr` 时使用索引绑定的分配器。 |
| `enable_iterator_search_` | `bool` | `false` | 启用单查询 HGraph KNN 的迭代分页检索。 |
| `p_iter_ctx_` | `IteratorContext**` | `nullptr` | 指向调用方 `IteratorContext*` 句柄的二级指针（首页传指向 `nullptr` 的指针）。 |
| `is_last_search_` | `bool` | `false` | 标记迭代序列的最后一次拉取；分页结束后需 `delete` 该上下文指针。 |
| `expected_labels_` | `std::vector<int64_t>` | `{}` | 期望召回的目标 ID 列表；非空时生成漏召回归因报告（`Dataset::GetReasoning()`）。 |

详见[单次查询分配器](../tuning/runtime_integration.md#单次查询分配器)、[迭代式搜索](../scenarios/query_modes.md#迭代式搜索)、[搜索归因分析](../tuning/diagnostics.md#搜索归因分析)，以及示例 `examples/cpp/313_feature_search_allocator.cpp`、`examples/cpp/314_feature_hgraph_search_allocator.cpp` 与 `examples/cpp/327_feature_search_reasoning.cpp`。

## `Filter`

声明于 `include/vsag/filter.h`（并发扩展声明于 `include/vsag/concurrent_filter.h`）。继承 `Filter` 可表达任意候选保留逻辑，并通过 `FilterPtr`（`std::shared_ptr<Filter>`）传递。

```cpp
class Filter {
public:
    enum class Distribution { NONE = 0, RELATED_TO_VECTOR };

    virtual ~Filter() = default;
    virtual bool CheckValid(int64_t id) const = 0;               // true => 保留该 id
    virtual bool CheckValid(const char* data) const;              // extra-info 判定（默认 true）
    virtual float ValidRatio() const;                             // 预估通过率 [0, 1]（默认 1.0F）
    virtual Distribution FilterDistribution() const;              // 分布相关性提示（默认 NONE）
    virtual void GetValidIds(const int64_t** valid_ids, int64_t& count) const;
    virtual const uint8_t* GetValidBitmap(uint64_t* size) const;  // 可选稠密有效位字节表
};
```

> **布尔极性提示**：`Filter::CheckValid(id)` 返回 `true` 表示**保留**该候选；而 [`Index::KnnSearch`](index_class.md#knnsearch-重载) 的 `Bitset` 与 `std::function<bool(int64_t)>` 预过滤重载中返回 `true` 表示**过滤排除**。

| 成员 | 用途 |
| --- | --- |
| `CheckValid(int64_t id)` | 纯虚核心谓词；返回 `true` 时允许该 `id` 进入检索结果。 |
| `CheckValid(const char* data)` | 基于元素 extra-info 字节块的谓词（默认返回 `true`）。 |
| `ValidRatio()` | 预估过滤通过率（`1.0F` 表示全通过），供检索引擎选择遍历策略。 |
| `FilterDistribution()` | `RELATED_TO_VECTOR` 提示有效性与向量空间局部性相关。 |
| `GetValidIds(valid_ids, count)` | 可选导出显式的合法 ID 数组。 |
| `GetValidBitmap(size)` | 可选导出同一 ID 空间内按字节存储的稠密有效表（非零字节表示保留）。 |

若带状态的自定义 `Filter` 需要参与多线程并行检索，可同时继承 `ConcurrentFilterProvider`（`include/vsag/concurrent_filter.h`）并实现 `TryLease(uint32_t maximum) const`，通过 `ConcurrentFilterLease` 为每个并发执行槽位分发独占的 `FilterPtr` 实例。见 `examples/cpp/301_feature_filter.cpp`。

## `Bitset`

声明于 `include/vsag/bitset.h`，通过 `BitsetPtr`（`std::shared_ptr<Bitset>`）持有。既可作为搜索预过滤排除掩码，也是 [`l2_and_filtering`](types.md#工具函数) 的返回类型。

```cpp
static BitsetPtr Random(int64_t length);
static BitsetPtr Make();

virtual void Set(int64_t pos, bool value) = 0;
void Set(int64_t pos);                      // 等价于 Set(pos, true)
virtual bool Test(int64_t pos) const = 0;
virtual uint64_t Count() = 0;               // 置为 true 的总位数
virtual std::string Dump() = 0;
```

> 当 `Bitset` 用作 `SearchRequest::bitset_filter_` 或 `KnnSearch` / `RangeSearch` 的 `invalid` 参数时，`Test(id) == true` 表示该 `id` 被**排除**。

## `IteratorContext`

声明于 `include/vsag/iterator_context.h`。由 VSAG 在首次迭代检索时分配的不透明状态句柄，供后续 `SearchWithRequest` 或 `KnnSearch` 调用从上次中断处继续遍历。

```cpp
class IteratorContext {
public:
    virtual ~IteratorContext() = default;
};
```

先声明 `vsag::IteratorContext* ctx = nullptr;`，将其地址 `&ctx` 赋给 `SearchRequest::p_iter_ctx_`（并开启 `enable_iterator_search_ = true`），分页结束后调用 `delete ctx;` 释放。详见[迭代式搜索](../scenarios/query_modes.md#迭代式搜索)。

## `SearchSession`

声明于 `include/vsag/search_session.h`，通过 [`Index::OpenSearchSession`](index_class.md#opensearchsession) 创建。`SearchSession` 为固定查询提供 RAII 风格的单消费者续查会话（目前由 `hgraph` 支持）：

```cpp
struct SearchSessionNextOptions {
    uint64_t max_candidates{10};
    std::string search_parameters{R"({"hgraph":{"ef_search":100}})"};
    FilterPtr filter{nullptr};
};

class SearchSession {
public:
    virtual ~SearchSession() noexcept = default;
    virtual tl::expected<DatasetPtr, Error> Next(uint64_t max_candidates) = 0;
    virtual tl::expected<DatasetPtr, Error> Next(const SearchSessionNextOptions& options) = 0;
    virtual bool HasMore() const noexcept = 0;
    virtual void Close() noexcept = 0;
};
```

- 每次 `Next(...)` 返回最多 `max_candidates` 条尚未交付过的候选结果（单页内按输出分数有序，已返回 ID 绝不重复）。
- `Next(options)` 仅在当次调用中替换 `search_parameters` 与 `filter`，不改动打开会话时的默认参数，并会按新过滤条件重新评估此前已访问但未交付的候选点。
- 会话存活期间禁止修改底层索引，也不可在同一会话上并发调用 `Next` / `HasMore` / `Close`。当某次过滤分页返回空集或 `HasMore()` 返回 `false` 时即可结束循环。见 `examples/cpp/332_feature_search_session.cpp`。

## `SearchParam`（已废弃）

声明于 `include/vsag/search_param.h`，仅为兼容已废弃的 `Index::KnnSearch(query, k, SearchParam&)` 重载而保留：

```cpp
struct SearchParam {  // [[deprecated("Use SearchRequest instead")]]
    bool is_iter_filter{false};
    bool is_last_search{false};
    const std::string& parameters;
    FilterPtr filter{nullptr};
    Allocator* allocator{nullptr};
    IteratorContext* iter_ctx{nullptr};
};
```

所有新代码请改用 [`SearchRequest`](#searchrequest) 与 [`Index::SearchWithRequest`](index_class.md#searchwithrequest)。注意 `SearchParam::parameters` 按引用绑定字符串，因此外部 `std::string` 的生命周期必须覆盖整个检索调用。

## 参见

- [Index](index_class.md) —— `SearchWithRequest`、`OpenSearchSession`、`KnnSearch` 与 `RangeSearch`。
- [Dataset](dataset.md) —— 构造 `query_` 数据集并读取统计指标。
- [辅助类型](types.md) —— 结构化属性过滤使用的 `AttributeSet` 与 `AttrValueType`。
