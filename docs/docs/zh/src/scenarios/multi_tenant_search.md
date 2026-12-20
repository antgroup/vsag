<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp
-->

# 多租户与分区检索

多租户与分区检索在单个共享向量索引内部隔离不同租户命名空间或层级目录，确保查询只返回目标分区内的结果。VSAG 的 [Pyramid](../indexes/pyramid.md) 索引支持为每条向量绑定一个或多个以 `/` 分隔的路径字符串（例如 `"tenant_a/region_us/docs"`），沿路径树按需构建独立的近邻子图，同时对同一条向量的编码数据仅存储一份。

| 速览项 | 说明 |
| --- | --- |
| 推荐索引 | [Pyramid](../indexes/pyramid.md)（`"pyramid"`，Tier 2 — 专用索引） |
| 支持的 `dtype` | `float32`、`float16`、`bfloat16`、`int8`（`int8` 需搭配 `int8` 或 `pq` 基础量化且不支持 PiPNN） |
| 距离度量 | `l2`（欧氏距离平方）、`ip`（`1 - dot`）、`cosine`（`1 - cosine_similarity`） |
| 语言支持 | C++17+（通过 `include/vsag/dataset.h` 的 `Dataset::Paths` 传路径；`pyvsag` 与 C API 暂未暴露 `Paths`） |
| 相关文档 | [Pyramid](../indexes/pyramid.md)、[过滤与混合搜索](../advanced/filtered_search.md)、[稠密向量检索](dense_search.md) |

## Pyramid 与过滤检索的选型边界

| 对比维度 | [Pyramid](../indexes/pyramid.md)（`"pyramid"`） | [过滤与混合搜索](../advanced/filtered_search.md)（`"hgraph"` / `"ivf"`） |
| --- | --- | --- |
| 查询限定条件 | 已知的 `/` 层级路径前缀或多个前缀并集（如 `"tenant_a"` 或 `"tenant_a/kb_1"`）。 | 多字段任意 `AND` / `OR` / 取反组合、数值区间（`price <= 100`）或动态 ID 位图。 |
| 租户隔离与召回率 | 每个已建图前缀拥有专属子图；无跨租户图跳转，小租户不会因低通过率损失召回。 | 共享全局图或倒排桶；租户占比低于 1% 时需大幅调高 `ef_search` 或回退暴扫。 |
| 海量大小不均租户 | 单实例可承载数百至数千租户；`index_min_size` 让极小分区自动保持平坦扫描。 | 更适合按多个正交属性动态组合筛选，而非固定租户目录树。 |
| 跨分区共享向量 | 绑定多路径或多棵层级树的同一向量仅存一份编码，被各路径子图共享引用。 | 单份向量存储配合字段倒排链或每次查询传入的 ID 过滤器。 |

若业务仅有少量规模较大且生命周期彼此独立的租户，直接为每个租户维护一个独立的 [HGraph](../indexes/hgraph.md) 实例会更简单，且可直接使用 Python（`pyvsag`）接口。

## 最小可运行示例

`Dataset::Paths`（声明于 `include/vsag/dataset.h`）用于向写入数据集和查询数据集绑定路径：

- `Paths(const std::string* paths)`：在默认未命名层级树上为每个元素指定一条 `/` 分隔路径。
- `Paths(const std::string& hierarchy_name, std::vector<std::vector<std::string>> paths)`（默认层级树传 `""`）：按值传入每个元素的一条或多条独立路径，使公共目录条目能够同时归属多个租户而不重复占用向量内存。

以下 C++17 示例构建一个跳过根节点建图（`"no_build_levels": [0]`）的多租户 `pyramid` 索引，同时写入租户私有向量与跨租户共享向量，调用 `SetImmutable()` 冻结为无锁只读服务状态后，在 `"tenant_a"` 前缀下检索（完整工程示例见 `examples/cpp/107_index_pyramid.cpp` 与 `examples/cpp/112_index_pyramid_multi_hierarchy.cpp`）：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

int main() {
    vsag::init();

    constexpr int64_t kNumVectors = 600;
    constexpr int64_t kDim = 128;
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> dist(0.0F, 1.0F);

    std::vector<int64_t> ids(kNumVectors);
    std::vector<float> vectors(kNumVectors * kDim);
    std::vector<std::vector<std::string>> tenant_paths(kNumVectors);
    for (int64_t i = 0; i < kNumVectors; ++i) {
        ids[i] = i;
        if (i % 20 == 0) {
            // 两个租户共享的公共条目，底层向量编码仅存一份
            tenant_paths[i] = {"tenant_a/shared", "tenant_b/shared"};
        } else if (i % 2 == 0) {
            tenant_paths[i] = {"tenant_a/kb_docs"};
        } else {
            tenant_paths[i] = {"tenant_b/tickets"};
        }
    }
    for (float& v : vectors) {
        v = dist(rng);
    }

    const std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "sq8",
            "use_reorder": true,
            "precise_quantization_type": "fp16",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 200,
            "no_build_levels": [0],
            "index_min_size": 32,
            "build_thread_count": 4
        }
    })";
    auto index_res = vsag::Factory::CreateIndex("pyramid", build_params);
    if (!index_res.has_value()) {
        std::cerr << index_res.error().message << "\n";
        return 1;
    }
    auto index = index_res.value();

    auto base = vsag::Dataset::Make()
                    ->NumElements(kNumVectors)
                    ->Dim(kDim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths("", std::move(tenant_paths))
                    ->Owner(false);
    if (auto built = index->Build(base); !built.has_value()) {
        std::cerr << built.error().message << "\n";
        return 1;
    }

    // 可选：只读服务实例调用 SetImmutable() 释放逐点读写锁开销
    if (auto frozen = index->SetImmutable(); !frozen.has_value()) {
        std::cerr << frozen.error().message << "\n";
        return 1;
    }

    // 限定在 "tenant_a" 前缀下检索（仅遍历 tenant_a 子树）
    std::string query_path = "tenant_a";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(kDim)
                     ->Float32Vectors(vectors.data())
                     ->Paths(&query_path)
                     ->Owner(false);
    const std::string search_params = R"({
        "pyramid": {
            "ef_search": 100,
            "subindex_ef_search": 50
        }
    })";
    auto res = index->KnnSearch(query, /*k=*/5, search_params);
    if (!res.has_value()) {
        std::cerr << res.error().message << "\n";
        return 1;
    }
    for (int64_t i = 0; i < res.value()->GetDim(); ++i) {
        std::cout << "id=" << res.value()->GetIds()[i]
                  << " dist=" << res.value()->GetDistances()[i] << "\n";
    }
    return 0;
}
```

若需要同时按多个正交维度（例如按站点 `"site"` 与按类目 `"category"`）对同一批向量维护独立路径树，可在 `index_param` 中声明 `"hierarchies"`，写入时分别绑定 `Paths("site", ...)` 与 `Paths("category", ...)`，查询时在 `"pyramid"` 搜索参数中通过 `"hierarchies": ["site"]` 指定目标树（见 `examples/cpp/112_index_pyramid_multi_hierarchy.cpp`）。

## 关键配置决策

### 路径树层级、`no_build_levels` 与 `index_min_size`

- **从 `0` 起算的树层级**：第 `0` 层为无前缀根节点，第 `1` 层为首段前缀（如 `"tenant_a"`），第 `2` 层为次段前缀（如 `"tenant_a/kb_docs"`）。
- **跳过无需直接建图的粗粒度层（`no_build_levels`）**：若所有线上请求都携带租户前缀，建议设置 `"no_build_levels": [0]`，跳过全局跨租户根图以节省建图时间与图内存。当查询命中的某个中间层 `L > 0` 被列入 `no_build_levels`（如设置 `[0, 1]` 时查询 `"tenant_a"`），Pyramid 会自动向下扇出检索其已建图的后代子图并归并候选。
- **小租户自动保持平坦扫描（`index_min_size`）**：向量数不足 `index_min_size` 的分区节点不会分配图结构，查询时直接做精确线性扫描；后续 `Add` 使其规模达到 `index_min_size` 时会自动升级为近邻图。

### `ef_search` 与 `subindex_ef_search` 的协同关系

- **`ef_search`（必填）** 设定整体候选队列上限（`KnnSearch` 要求取值在 `[1, max(100 * k, 1000)]` 内），并直接决定第 `0` 层根图的搜索宽度。
- **`subindex_ef_search`（默认 `50`）** 决定非根子图（`level >= 1`）按分区规模自适应缩放的搜索宽度：`< 1,000` 条时为 `max(1.5 * k, subindex_ef_search)`，`< 100,000` 条时为 `max(2 * k, 2 * subindex_ef_search)`，`< 1,000,000` 条时为 `max(3 * k, 4 * subindex_ef_search)`，`>= 1,000,000` 条时为 `max(4 * k, 8 * subindex_ef_search)`，且最终不超过 `max(ef_search, k)`。在租户子图上调高召回率时，需**同时增大** `ef_search` 与 `subindex_ef_search`。

### 重复向量聚合与全局唯一 ID（`support_duplicate`）

- **外部 ID 必须全局唯一**：即便位于不同租户路径下，`Build` 与 `Add` 也会拒绝重复的 `int64_t` ID 并将其写入返回的失败 ID 列表。独立租户接入时请对租户 ID 做命名空间编码，或对共享条目使用多路径绑定。
- **重复向量节点聚合（`"support_duplicate": true`）**：当租户内存在多条不同 ID 但编码完全一致的重复向量时，默认建图（`false`）可能让零距离副本占满邻居槽位。开启 `"support_duplicate": true`（与 [HGraph](../indexes/hgraph.md) 的重复向量语义一致）会将编码等价的向量聚合到同一代表节点下，并在检索命中时展开全部关联 ID。

### 只读冻结优化（`SetImmutable()`）

在 `Build` 或 `Deserialize` 完成后调用 `index->SetImmutable()`，会将索引永久切换为只读状态（后续 `Add` 与 `Remove` 返回错误），并将逐点互斥锁替换为空锁以消除高并发只读检索时的锁竞争，同时完整保留反向 ID 映射供 `CalcDistanceById` 与 `GetDataByIds` 使用。

## 常见约束

- **跳过第 `0` 层时查询必须携带路径**：当 `no_build_levels` 包含 `0` 时，未通过 `Dataset::Paths` 绑定路径的查询会直接报错（`query_path is required when level0 is not built`）；此时同样不能显式指定 `root_graph_type`。
- **`k <= 10` 时的 `ef_search` 上限**：`Pyramid` 校验 `ef_search` 位于 `[1, max(100 * k, 1000)]` 区间，`k = 10` 时传入大于 `1000` 的 `ef_search` 会报错。
- **单次查询仅能检索一棵命名层级树**：多层级模式下请在 `"hierarchies"` 中指定单个树名（例如 `"hierarchies": ["site"]`）并省略 `"hierarchy_op"`（跨命名树的 `"union"` 与 `"intersection"` 尚未实现并会返回错误，且 JSON 中的 `"hierarchy_op"` 不接受 `"single"`）。同一棵层级树内如需检索多个前缀的并集，可通过查询 `Dataset` 的结构化多路径重载传入多条路径（或在字符串指针重载中使用 `|` 分隔，如 `"path_a|path_b"`）。
- **删除模式与路径回查**：`Pyramid` 仅支持 `RemoveMode::MARK_REMOVE` 墓碑标记删除，不支持 `FORCE_REMOVE`。如需通过 `GetDataByIdsWithFlag(..., DATA_FLAG_PATH)` 按 ID 反查原始路径，必须在构建时开启 `"store_paths": true`。
- **不支持结构化 `Attribute Filter`**：`Pyramid` 支持基于 ID 的过滤器（`Bitset`、回调函数、`vsag::Filter`），不支持 `use_attribute_filter`。推荐用路径前缀做粗粒度租户隔离，再按需叠加 `vsag::Filter` 做细粒度过滤；详见[过滤与混合搜索](../advanced/filtered_search.md)与[查询模式](query_modes.md)。
