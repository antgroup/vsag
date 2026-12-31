<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 过滤与混合搜索

带过滤的搜索将 `KnnSearch` 与 `RangeSearch` 的候选限定在满足指定谓词的向量集合内。VSAG 在索引遍历过程中实时判定过滤条件，避免“先取 top-`k` 再事后剔除”带来的召回率损失与重复补召开销。

| 速览项 | 说明 |
| --- | --- |
| 过滤方式 | 基于 ID 的过滤（`Bitset`、函数回调、`vsag::Filter`）与结构化属性过滤（`use_attribute_filter`） |
| 语言支持 | C++（完整支持 ID 与属性过滤）；C API（支持 ID 过滤）；Python `pyvsag`（仅 `supports()` 能力查询） |
| 公开头文件 | `include/vsag/bitset.h`、`include/vsag/filter.h`、`include/vsag/attribute.h`、`include/vsag/search_request.h` |
| 相关文档 | [Extra Info（附加信息）](extra_info.md)、[HGraph MCI 伴随索引](../indexes/hgraph_mci_companion.md)、[迭代式搜索](../scenarios/query_modes.md#迭代式搜索)、[C API](../guide/c_api.md) |

## 过滤方案选型

请按元数据形态与查询条件选择最匹配的过滤机制：

| 方案 | 输入形态 | 适用场景 |
| --- | --- | --- |
| `vsag::Bitset` | 排除 ID 位图（`0 <= id < 2^32`） | 已维护 32 位范围内的删除位图或黑名单，追求单比特判定的最低开销。 |
| 函数回调 | `std::function<bool(int64_t)>` | 需要在完整 `int64_t` ID 上编写简短的自定义排除逻辑，无需单独定义子类。 |
| `vsag::Filter` 子类 | `CheckValid(int64_t)` + `ValidRatio()` | 采用“返回 `true` 保留”的白名单语义，并向图搜索提供通过率提示以做路由优化。 |
| 结构化属性过滤 | `AttributeSet` + SQL 风格条件或 `ExprPtr` | 在具名整型或字符串字段上按倒排链执行 `AND`、`OR`、`!(...)`、`IN` 与区间组合检索。 |
| [Extra Info（附加信息）](extra_info.md) | 每条向量定长字节负载 | 在遍历期间直接按自定义二进制负载（`CheckValid(const char*)`）原地过滤候选。 |

### 索引支持矩阵

| 索引 | ID 过滤（`KnnSearch` / `RangeSearch`） | 迭代式 ID 过滤 | 结构化属性过滤 | Extra Info 过滤 |
| --- | :---: | :---: | :---: | :---: |
| [HGraph](../indexes/hgraph.md)（`"hgraph"`） | 支持 (1) | 支持 | 支持 | 支持 |
| [LazyHGraph](../indexes/lazy_hgraph.md)（`"lazy_hgraph"`） | 支持 (1) | 不支持 | 不支持 | 支持 |
| [IVF](../indexes/ivf.md)（`"ivf"`） | 支持 (1) | 不支持 | 支持 | 不支持 |
| [SINDI_V2](../indexes/sindi_v2.md)（`"sindi_v2"`） | 支持 | 不支持 | 不支持 | 不支持 |
| [SINDI](../indexes/sindi.md)（`"sindi"`） | 支持 | 不支持 | 不支持 | 不支持 |
| [SIMQ](../indexes/simq.md)（`"simq"`） | 支持 | 不支持 | 不支持 | 不支持 |
| [Pyramid](../indexes/pyramid.md)（`"pyramid"`） | 支持 | 不支持 | 不支持 | 不支持 |
| [BruteForce](../indexes/brute_force.md)（`"brute_force"`） | 支持 (1) | 不支持 | 支持 (2) | 支持 |
| [WARP](../indexes/warp.md)（`"warp"`） | 支持 (1) | 不支持 | 不支持 | 不支持 |

1. `CheckFeature(vsag::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER)`（及 Python `index.supports("range_search_with_id_filter")`）在 HGraph 上要求基础量化器为 `fp32`、`fp16`、`bf16`、`sq8_local` 或 `sq4_local`；在 IVF 与 BruteForce 上要求为 `fp32`、`fp16` 或 `bf16`；在 WARP 上要求为 `fp32` 或 `bf16`；在 LazyHGraph 上始终开启。运行时可通过 `index->CheckFeature(...)` 检查 `SUPPORT_KNN_SEARCH_WITH_ID_FILTER`、`SUPPORT_RANGE_SEARCH_WITH_ID_FILTER`、`SUPPORT_KNN_ITERATOR_FILTER_SEARCH` 与 `SUPPORT_KNN_SEARCH_WITH_EX_FILTER`。
2. `BruteForce` 在开启 `"use_attribute_filter": true` 构建后不支持调用 `Remove`。

## 布尔返回值极性对照（必读）

各过滤接口中 `true` 的含义**并不统一**。混用接口前务必核对下表，避免把“保留”与“剔除”写反：

| 接口层 | 判定入口 | 返回 `true` / 非零表示 | 备注 |
| --- | --- | --- | --- |
| C++ `vsag::Bitset` | `bitset->Set(id)` / `Test(id)` | **剔除**该 `id` | 黑名单语义；内部按低 32 位 `0xFFFFFFFF` 掩码寻址。 |
| C++ 函数回调 | `callback(id)` | **剔除**该 `id` | 黑名单语义；支持完整 `int64_t` 范围 ID。 |
| C++ `vsag::Filter` | `filter->CheckValid(id)` | **保留**该 `id` | 白名单语义；可同时重写 `ValidRatio()`。 |
| C API（`libvsag_c`） | `vsag_filter_create_bitmap` / `vsag_filter_fn` | **保留**该 `id` | `vsag_filter_create_id_list` 通过 `VSAG_FILTER_ALLOW` 或 `VSAG_FILTER_DENY` 显式指定。 |
| Python `pyvsag` | `pyvsag.Index` 尚未暴露过滤入参 | 不适用 | `knn_search` / `range_search` 无 `filter` 参数；`analyze` 要求 `filter=None`。 |

## 基于 ID 的过滤

`KnnSearch` 与 `RangeSearch`（`include/vsag/index.h`）均提供接收 `BitsetPtr`、`std::function<bool(int64_t)>` 和 `FilterPtr` 的重载。以下示例构建 `hgraph` 索引，并分别用三种方式过滤掉偶数 ID、仅保留奇数 ID（完整工程示例见 `examples/cpp/301_feature_filter.cpp`）：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

class OddIdFilter : public vsag::Filter {
public:
    [[nodiscard]] bool CheckValid(int64_t id) const override {
        return id % 2 != 0;  // 返回 true 表示保留该 ID
    }
    [[nodiscard]] float ValidRatio() const override {
        return 0.5F;         // 约 50% 向量通过过滤
    }
};

int main() {
    vsag::init();
    constexpr int64_t kNumVectors = 1000;
    constexpr int64_t kDim = 32;
    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim, 0.1F);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
        vectors[i * kDim] = static_cast<float>(i) * 0.01F;
    }

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"base_quantization_type": "fp16", "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    auto base = vsag::Dataset::Make();
    base->NumElements(kNumVectors)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->Owner(false);
    index->Build(base).value();

    std::vector<float> qvec(kDim, 0.25F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);
    const char* search_params = R"({"hgraph": {"ef_search": 64}})";

    // 1. Bitset 过滤：Set(id) 将该 ID 标记为剔除（要求 0 <= id < 2^32）
    auto excluded = vsag::Bitset::Make();
    for (int64_t id : ids) {
        if (id % 2 == 0) {
            excluded->Set(id);
        }
    }
    auto r1 = index->KnnSearch(query, 5, search_params, excluded).value();

    // 2. 回调函数过滤：返回 true 表示剔除该 ID
    std::function<bool(int64_t)> drop_even = [](int64_t id) { return id % 2 == 0; };
    auto r2 = index->KnnSearch(query, 5, search_params, drop_even).value();

    // 3. Filter 子类过滤：CheckValid 返回 true 表示保留该 ID
    auto odd_filter = std::make_shared<OddIdFilter>();
    auto r3 = index->KnnSearch(query, 5, search_params, odd_filter).value();
    auto r_range = index->RangeSearch(query, /*radius=*/2.0F, search_params,
                                      odd_filter, /*limited_size=*/20).value();

    std::cout << "KNN 命中数: " << r3->GetDim()
              << ", Range 命中数: " << r_range->GetDim() << "\n";
    return 0;
}
```

`vsag::Filter`（`include/vsag/filter.h`）常用虚函数说明：

- `CheckValid(int64_t id)`（纯虚函数）：返回 `true` 保留该 `id`。图遍历会对大量访问节点调用此函数，实现应尽量轻量且并发安全。
- `ValidRatio()`（默认 `1.0F`）：返回 `[0.0F, 1.0F]` 内的预估通过率，供搜索器调整内部候选池规模并触发低通过率路由。
- `CheckValid(const char* data)`（默认返回 `true`）：开启 `"use_extra_info_filter": true` 时按每条向量的定长字节负载过滤；详见 [Extra Info（附加信息）](extra_info.md) 与 `examples/cpp/320_feature_extra_info.cpp`。
- `GetValidIds(...)` / `GetValidBitmap(...)`：可选的稠密合法 ID 列表或单字节位图钩子，便于底层索引内联判定、省去逐候选虚函数调用。

如需在 HGraph 上按距离顺序分页拉取过滤结果，可传入 `IteratorContext*` 或使用 `SearchSession`，详见[迭代式搜索](../scenarios/query_modes.md#迭代式搜索)。

### Python（`pyvsag`）支持现状与 C API 方案

为避免遍历期间逐个候选获取 Python GIL，`pyvsag.Index.knn_search` 与 `range_search` 目前尚未提供 `filter` 参数。你可以在 Python 中通过 `index.supports(...)` 查询索引是否具备过滤能力：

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
vectors = np.random.default_rng(7).random((200, dim), dtype=np.float32)
ids = np.arange(200, dtype=np.int64)
index.build(vectors=vectors, ids=ids, num_elements=200, dim=dim)

assert index.supports("knn_search_with_id_filter")
assert index.supports("range_search_with_id_filter")
```

如需执行带过滤的检索，请使用上文 C++ 接口，或通过 [C API](../guide/c_api.md) 中的纯数据过滤器句柄（`vsag_filter_create_id_list`、`vsag_filter_create_bitmap`、`vsag_filter_create_id_range`）调用底层引擎。

## 结构化属性过滤（混合搜索）

属性过滤在向量索引旁维护一份字段倒排索引，使 `SearchWithRequest` 能在遍历阶段提前剪除不满足结构化表达式的候选。该能力目前面向 C++ 提供，支持 `hgraph`、`ivf` 与 `brute_force`（`pyvsag` 与 C API 尚未封装 `AttributeSet` 和 `SearchRequest`）。

### C++ 完整接入流程

1. 创建索引时在 `index_param` 内设置 `"use_attribute_filter": true`（无需、也不能传入内部键 `attr_params`）。
2. 使用 `vsag::AttributeValue<T>`（`include/vsag/attribute.h`）为每条向量构造 `vsag::AttributeSet`，通过 `Dataset::AttributeSets(...)` 绑定连续数组后调用 `Build` 或 `Add`；后续可调用 `UpdateAttribute` 原地更新字段值。
3. 构造 `vsag::SearchRequest`（`include/vsag/search_request.h`）并调用 `SearchWithRequest`：既可直接填写 `attribute_filter_str_`，也可调用 `vsag::AstParse(..., index->GetAttrTypeSchema())` 预解析表达式并赋给 `request.expression_` 跨请求复用。

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

static vsag::AttributeSet MakeRowAttrs(const std::string& category,
                                       int32_t price,
                                       const std::vector<std::string>& tags) {
    auto* cat = new vsag::AttributeValue<std::string>();
    cat->name_ = "category";
    cat->GetValue() = {category};

    auto* pr = new vsag::AttributeValue<int32_t>();
    pr->name_ = "price";
    pr->GetValue() = {price};

    auto* tg = new vsag::AttributeValue<std::string>();
    tg->name_ = "tag";
    tg->GetValue() = tags;  // 多值标签字段

    vsag::AttributeSet set;
    set.attrs_ = {cat, pr, tg};
    return set;
}

static void FreeRowAttrs(vsag::AttributeSet& set) {
    for (auto* attr : set.attrs_) {
        delete attr;
    }
    set.attrs_.clear();
}

int main() {
    vsag::init();
    constexpr int64_t kRows = 4;
    constexpr int64_t kDim = 8;

    const char* build_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 8,
        "index_param": {"use_attribute_filter": true, "max_degree": 16, "ef_construction": 100}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", build_params).value();

    std::vector<int64_t> ids = {10, 11, 12, 13};
    std::vector<float> vectors(kRows * kDim, 0.2F);
    std::vector<vsag::AttributeSet> sets = {
        MakeRowAttrs("electronics", 899, {"promo", "new"}),
        MakeRowAttrs("electronics", 1499, {"pro"}),
        MakeRowAttrs("books", 49, {"promo"}),
        MakeRowAttrs("electronics", 699, {"clearance"}),
    };

    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())
        ->Float32Vectors(vectors.data())->AttributeSets(sets.data())->Owner(false);
    index->Build(base).value();
    for (auto& s : sets) {
        FreeRowAttrs(s);  // Owner(false) 下由调用方在 Build 返回后释放 Attribute*
    }

    // 原地更新 ID 13 的属性，无需重新插入向量
    vsag::AttributeSet updated = MakeRowAttrs("electronics", 699, {"promo"});
    if (auto up = index->UpdateAttribute(/*id=*/13, updated); !up.has_value()) {
        std::cerr << up.error().message << "\n";
        FreeRowAttrs(updated);
        return 1;
    }
    FreeRowAttrs(updated);

    std::vector<float> qvec(kDim, 0.2F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(qvec.data())->Owner(false);

    // 基于索引 schema 预解析一次，可在多次并发查询间只读复用
    auto expr = vsag::AstParse(
        R"(category = "electronics" AND price <= 1000 AND multi_in(tag, "promo|new", "|"))",
        index->GetAttrTypeSchema());

    vsag::SearchRequest req;
    req.query_ = query;
    req.mode_ = vsag::SearchMode::KNN_SEARCH;
    req.topk_ = 5;
    req.params_str_ = R"({"hgraph": {"ef_search": 64}})";
    req.enable_attribute_filter_ = true;
    req.expression_ = expr;  // 或直接设置 req.attribute_filter_str_

    auto res = index->SearchWithRequest(req).value();
    for (int64_t i = 0; i < res->GetDim(); ++i) {
        std::cout << "id=" << res->GetIds()[i] << " dist=" << res->GetDistances()[i] << "\n";
    }
    return 0;
}
```

### 字段类型与过滤表达式语法

| 语法要素 | 支持形式 | 规则与示例 |
| --- | --- | --- |
| 字段值类型 | `int8_t`、`int16_t`、`int32_t`、`int64_t`、`uint8_t`、`uint16_t`、`uint32_t`、`uint64_t`、`std::string` | 每个 `AttributeValue<T>` 均存储 `std::vector<T>`（单值或多值共用）；不支持浮点字段，但数值比较右侧可使用浮点字面量。 |
| 数值比较 | `=`、`!=`、`<`、`<=`、`>`、`>=`（支持 `+`、`-`、`*`、`/`） | `price <= 999.5`、`(end_ts - start_ts) > 3600`。 |
| 字符串比较 | `=`、`!=` | 字符串字面量必须用双引号（如 `category = "electronics"`），不支持单引号。 |
| 逻辑与分组 | `AND`（`and`、`&&`）、`OR`（`or`、`\|\|`）、`!(expr)`、`(...)` | 取反仅支持前缀函数式写法 `!(...)`，例如 `!(status = "archived")`。 |
| 方括号集合匹配 | `field IN [...]`、`field NOT_IN [...]` | 元素为整数字面量或双引号字符串：`id IN [1, 2, 3]`、`tag NOT_IN ["old", "draft"]`。 |
| 竖线字符串匹配 | `multi_in(field, "a\|b", "\|")`、`multi_notin(...)` | 候选集拼为 `\|` 分隔字符串（末尾 `"\|"` 可省）；多值字段任一值命中即匹配。 |

`IN` / `in` / `MULTI_IN` / `multi_in` 与 `NOT_IN` / `not_in` / `NOTIN` / `notin` / `MULTI_NOTIN` / `multi_notin` 在各自语法形态下互为别名。底层采用 FastBitset 的属性索引还支持地域专用整型谓词 `region_filter(type_field, region_field, residence_field, "10|20", "30", "40")`。

### 组合 ID 过滤与属性过滤

同一个 `SearchRequest` 中启用的所有过滤器按逻辑 `AND` 联合生效：

```cpp
vsag::SearchRequest req;
req.query_ = query;
req.mode_ = vsag::SearchMode::KNN_SEARCH;
req.topk_ = 10;
req.params_str_ = R"({"hgraph": {"ef_search": 200}})";
req.enable_attribute_filter_ = true;
req.attribute_filter_str_ = R"(category = "electronics" AND price <= 1000)";
req.enable_filter_ = true;
req.filter_ = std::make_shared<OddIdFilter>();
// 在 HGraph 与 Pyramid 上还可同时启用 req.enable_bitset_filter_ / req.bitset_filter_
auto res = index->SearchWithRequest(req).value();
```

在 `ivf` 与 `brute_force` 上使用 `SearchRequest` 组合过滤时，请通过 `req.filter_` 传入 ID 过滤器（`req.bitset_filter_` 仅被 `hgraph` 与 `pyramid` 读取）。

HGraph 通过 `enable_filter_` 启用回调。复用请求时，关闭该开关即可停用回调，即使 `filter_` 仍保留原来的指针。启用位图后，位图会按外部标签排除记录。KNN 和范围检索在暴力扫描时都会先应用所有已启用的过滤条件，再选择结果。如果旧版 ODescent 构建时漏建了属性索引，请启用 `use_attribute_filter` 并使用原始属性集重建。

## 低通过率调优与常见约束

当过滤通过率低于约 5% 时，常规图遍历需要展开大量被拒节点才能凑齐候选，容易出现召回下滑或延迟升高：

- **适度调大 `ef_search`**：通过率在 2%–5% 左右时，按比例提高 `ef_search` 即可恢复收敛。
- **启用 HGraph `brute_force_threshold` 自动回退**：在 `"hgraph"` 搜索参数中设置 `"brute_force_threshold"`（如 `0.01`–`0.05`）。当 `Filter::ValidRatio() <= brute_force_threshold` 时，HGraph 会直接跳过图遍历，对合法向量做精确暴扫。详见 [HGraph 索引文档](../indexes/hgraph.md#高选择性过滤下的暴搜回退brute_force_threshold) 与 `examples/cpp/322_feature_hgraph_brute_force_threshold.cpp`。
- **按需评估 [HGraph MCI 伴随索引](../indexes/hgraph_mci_companion.md)（实验性，Tier 3）**：仅当 HGraph 长期承担极低通过率的 ID 过滤主负载时，才考虑开启极大团挂件（`"use_mci": true`，低于 `"hgraph_valid_ratio_threshold"` 时路由至 MCI）。上线前请结合 `examples/cpp/324_feature_hgraph_mci_companion.cpp` 实测额外的内存与增删维护成本。

### 硬性约束与常见踩坑

- **`Bitset` 低 32 位 ID 掩码冲突**：作为搜索过滤器时，`vsag::Bitset` 会先用 `0xFFFFFFFF` 截取向量 ID 的低 32 位。若存在 `>= 2^32` 的 ID，低 32 位相同的不同向量会发生冲突；此时请改用 `std::function<bool(int64_t)>` 或 `vsag::Filter`。
- **`BruteForce` 开启属性过滤后不支持 `Remove`**：`"use_attribute_filter": true` 下调用 `BruteForce::Remove` 会直接报错；需删除数据时请重建索引，或改用 `HGraph` / `IVF`。
- **`AstParse` 的 schema 指针生命周期**：`index->GetAttrTypeSchema()` 返回的指针由 `Index` 实例持有（未开启属性过滤时为 `nullptr`），不得在 `Index` 销毁后继续访问；并发查询复用的 `ExprPtr` 应保持只读。
- **字段类型锁定与 `Dataset::Owner` 内存归属**：字段 `(名称, 类型)` 在首次写入时锁定（仅 IVF 的三参数重载 `UpdateAttribute(id, new_attrs, origin_attrs)` 允许增量引入新字段）。`Dataset::Owner(true)`（默认）会在析构时 `delete[]` `AttributeSet` 数组并 `delete` 每个 `Attribute*`；设为 `Owner(false)` 时必须由调用方在 `Build` / `Add` 返回后自行释放。
- **返回条数不足 `topk` 与 `RangeSearch` 上限**：单查询下若满足过滤条件的向量不足 `topk`，`result->GetDim()` 会小于 `topk`（HGraph/IVF 批量 KNN 查询则以 `id = -1`、`distance = +inf` 补齐行宽）。`RangeSearch` 中 `limited_size == 0` 会报错，不限条数请传 `-1`，宽范围过滤建议设置正整数上限。此外，HGraph 迭代搜索（`enable_iterator_search_ = true`）仅支持 ID 过滤，不能与 `enable_attribute_filter_ = true` 同时开启。
