# Pyramid

![Pyramid：以路径字符串为键的"每节点一个邻近子图"的树形结构；搜索沿查询路径前缀下行到叶子子图后再执行 ef_search](../figures/indexes/pyramid-overview.svg)

Pyramid 是 VSAG 的 **层级路径分区** 图索引。每条向量都附带一个路径字符串（例如
`"a/d/f"`），Pyramid 会按路径树为每个节点构建一个子图；查询时提供一个路径前缀，
检索即被限定在相应的子树内。

这种设计非常适合多租户部署、标签分区的物料库，或者任何“一个逻辑索引服务多个群体、
群体之间不允许结果交叉”的场景。

- 源码：`src/algorithm/pyramid.{h,cpp}`、`src/algorithm/pyramid_zparameters.{h,cpp}`
- 示例（单层级）：[`examples/cpp/107_index_pyramid.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/107_index_pyramid.cpp)
- 示例（多层级）：[`examples/cpp/112_index_pyramid_multi_hierarchy.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/112_index_pyramid_multi_hierarchy.cpp)

## 工作原理

1. **路径树。** 每条向量在 ID 之外还携带一个 `path`，分隔符为 `/`
   （例如 `"tenant_a/lang_en/topic_news"`）。Pyramid 会为构建期间出现过的每个路径前缀
   维护一个子索引。
2. **按层构建子图。** 默认情况下每一层都会独立构建一张近邻图。可以用 `no_build_levels`
   跳过那些太小或太粗、不适合构图的层级——这些层级仍作为透传容器存在，但检索会退化为
   线性扫描。
3. **图的构建。** 每个子图与 HGraph 采用同一套机制：`nsw` 插入、`odescent`（配合
   `graph_iter_turn`、`neighbor_sample_rate`）或并行批量构图 `pipnn`，并通过 `alpha`
   控制构图剪枝。底层向量按 `base_quantization_type` 存储；启用精排时另外保留一份高精度副本。
4. **检索。** 查询向量同样要附带路径。搜索会顺路径树向下走到最具体匹配查询路径的子图，
   然后在该子图内执行图检索（`ef_search`；中间层由 `subindex_ef_search` 控制）。

## 快速开始

```cpp
#include <vsag/vsag.h>

std::string params = R"({
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "alpha": 1.2,
        "graph_type": "odescent",
        "graph_iter_turn": 15,
        "neighbor_sample_rate": 0.2,
        "no_build_levels": [0, 1],
        "use_reorder": true,
        "build_thread_count": 16
    }
})";
auto index = vsag::Factory::CreateIndex("pyramid", params).value();

// 构建时为每条向量提供路径。
auto base = vsag::Dataset::Make();
base->NumElements(n)
    ->Dim(128)
    ->Ids(ids)
    ->Paths(paths)          // std::string* 长度为 n，例如 "a/d/f"
    ->Float32Vectors(data)
    ->Owner(false);
index->Build(base);

// 按路径前缀执行检索。
std::string query_path = "a/d";
auto query = vsag::Dataset::Make();
query->NumElements(1)
    ->Dim(128)
    ->Float32Vectors(q)
    ->Paths(&query_path)
    ->Owner(false);
auto result = index->KnnSearch(
    query, /*topk=*/10,
    R"({"pyramid": {"ef_search": 100}})").value();
```

## 构建参数

构建参数放在 `index_param` 下。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `base_quantization_type` | string | — | 底层量化类型（`fp32`、`fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform`、`sq4_uniform`、`pq`、`pqfs`、`rabitq`）。各量化器细节见[量化章节](../quantization/README.md)。 |
| `max_degree` | int | `64` | 子图内节点的最大出度 |
| `graph_type` | string | `"nsw"` | `nsw`、`odescent` 或 `pipnn`。PiPNN 批量构建每棵 hierarchy 中所有实际构建的图。 |
| `ef_construction` | int | `400` | `nsw` 构图时的候选集大小 |
| `alpha` | float | `1.2` | 构图剪枝系数；PiPNN 要求有限且不小于 `1.0` |
| `graph_iter_turn` | int | — | ODescent 迭代轮数（`graph_type: "odescent"` 时生效） |
| `neighbor_sample_rate` | float | — | ODescent 的邻居采样比率 |
| `pipnn_max_leaf_size` | int | `1024` | PiPNN 分区叶子的最大点数 |
| `pipnn_min_leaf_size` | int | `64` | PiPNN 合并过小叶子时的目标规模 |
| `pipnn_leader_sample_rate` | float | `0.005` | 分区 leader 的采样比率；每个分区使用 `2` 到 `1000` 个 leader，且不超过分区点数 |
| `pipnn_fanout` | int[] | `[10, 2]` | PiPNN 连续分区层级中一个点加入的最近 leader 分区数 |
| `pipnn_leaf_neighbor_count` | int | `5` | 每个点在每个叶子中贡献的最近候选数，是 PiPNN 主要的质量/构建工作量旋钮；过小叶子至少使用 `4` |
| `pipnn_hash_plane_count` | int | `12` | 方向 hash 位数，范围 `[1, 15]`；`max_degree` 不能超过 `2` 的该次幂 |
| `pipnn_reservoir_size` | int | `64` | 最终剪枝前每个点保留的候选槽数；实际容量至少为 `max_degree` |
| `pipnn_adaptive_pruning` | bool | `false` | 在 L2 批量构图时使用与 HGraph 共享的 PiPNN 动态 alpha 选择器 |
| `pipnn_adaptive_pruning_adjust_step` | float | `0.06` | PiPNN 选择器的 alpha 调整步长 |
| `pipnn_build_quantization_type` | string | `"fp32"` | CPU PiPNN 批量构图阶段使用的内部精度：`"fp32"`（默认无损）或 `"sq8_local"`（显式开启逐向量非对称 8-bit 量化与 SIMD 加速，要求 `dim <= 65535`） |
| `no_build_levels` | int[] | `[]` | 跳过构图的层级（从根节点开始的 0-based 下标） |
| `use_reorder` | bool | `false` | 是否保留高精度副本用于精排 |
| `precise_quantization_type` | string | `"fp32"` | 精排使用的量化类型 |
| `index_min_size` | int | `0` | 子索引的最小规模；小于该值的分区会退化为线性扫描 |
| `support_duplicate` | bool | `false` | 是否允许重复 ID |
| `persist_source_id` | bool | `false` | 序列化 Pyramid 索引时持久化 `SourceID` 映射表，供构建缓存流程使用 |
| `build_thread_count` | int | `1` | 构建阶段并发线程数 |
| `hierarchies` | array | `[]` | 命名层级定义。每个元素可以是字符串（继承全部顶层参数）或对象（含 `name` 及可选覆盖参数：`max_degree`、`ef_construction`、`alpha`、`no_build_levels`、`index_min_size`）。设置后激活多层级模式，每个层级维护独立的路径树。 |

PiPNN 支持 `dtype: "float32"`，并支持 `metric_type: "l2"`、`"ip"` 或 `"cosine"` 的 Pyramid
构建。它批量构建每棵 hierarchy 中所有实际构建的图；搜索、增量 `Add`、删除、重复处理、精排
和序列化保持标准 Pyramid 行为；`no_build_levels` 中列出的层级仍会跳过构图。
`pipnn_*` 参数在整个 Pyramid 索引中共享；hierarchy 对象仍可分别覆盖 `max_degree` 和
`alpha`，PiPNN 构建该 hierarchy 时会使用这些覆盖值。`ef_construction` 不调节 PiPNN。

### PiPNN 动态 alpha 剪枝

在 `index_param` 下设置以下字段，即可启用与 HGraph PiPNN 共享的最终候选池剪枝策略：

```json
{
    "graph_type": "pipnn",
    "alpha": 1.2,
    "pipnn_adaptive_pruning": true,
    "pipnn_adaptive_pruning_adjust_step": 0.06
}
```

该策略要求 `metric_type: "l2"`，作用于所有批量构建的路径图。各 hierarchy 使用自己的有效
`alpha` 和度数上限，动态策略和步长全局共享。增量 `Add` 沿用现有 NSW 插入策略。

启用时要求 `alpha` 有限且不小于 1，步长有限且非负，`alpha - 2*step > 0`，且
`alpha + 3*step` 有限。零步长保持固定 alpha 的 PiPNN 选边结果。
加载已启用策略的索引时，策略、基础 alpha、步长和 hierarchy 配置必须匹配；
旧索引缺少这些字段时默认关闭。改变已有索引的策略需要重建。

### PiPNN 构建缓存（Build Cache）

使用 `graph_type: "pipnn"`、FP32 输入和唯一非空 `SourceID` 时，Pyramid 支持通过 `ExportCache()`
与 `ImportCache()` 跨重建复用各路径子图的 PiPNN 候选池与终图边。设置 `persist_source_id: true`
可在索引序列化时保留 `SourceID` 映射表。`GetStats()` 会输出 `pipnn_build` 与缓存命中统计，
`GetMemoryUsageDetail()` 会报告 `"pipnn_build_cache"`。在 `1.0` 分支上，Pyramid 的
`ExportCache()` 与 `ImportCache()` 仅支持 `graph_type: "pipnn"`（`nsw` 与 `odescent` 返回
`UNSUPPORTED_INDEX_OPERATION`）。

## 检索参数

检索参数放在 `pyramid` 子对象下：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `ef_search` | int | `100` | 叶子层子图检索的候选集大小 |
| `subindex_ef_search` | int | `50` | 沿路径向下遍历中间子图时的候选集大小 |
| `hierarchies` | string[] | `[]` | 指定检索哪个层级。空数组表示使用默认（匿名）层级。 |
| `hierarchy_op` | string | `"single"` | 多层级结果合并方式：`single`（检索单个层级）、`union`、`intersection`。**注意：** `union` 和 `intersection` 尚未实现——设置后 `KnnSearch`/`RangeSearch` 会返回错误。 |

```cpp
auto result = index->KnnSearch(
    query, topk,
    R"({"pyramid": {"ef_search": 200, "subindex_ef_search": 80}})").value();
```

## 多层级支持 (Multi-Hierarchy)

一个 Pyramid 索引可以同时维护**多棵独立的路径树**，每棵树由名称标识（如
`"site"`、`"category"`）。所有层级共享向量 ID 和数据——只有路径不同。每个层级可以
选择性地覆盖图构建参数。

当同一组向量需要沿多个维度同时分区时，这个特性非常有用。例如，一个电商平台可能
需要按**站点**（`site-a/lang-en`）和按**品类**（`electronics/phones`）同时分区，
检索时可以独立选择任一层级。

### 构建配置

在 `index_param` 中添加 `hierarchies` 数组。每个元素可以是：
- **字符串**（继承全部顶层参数）：`"site"`
- **对象**（含 `name` 和可选的参数覆盖）：
  `{"name": "category", "max_degree": 64, "no_build_levels": [0]}`

可按层级覆盖的参数：`max_degree`、`ef_construction`、`alpha`、`no_build_levels`、
`index_min_size`。

```json
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "sq8",
        "max_degree": 32,
        "alpha": 1.2,
        "graph_type": "odescent",
        "graph_iter_turn": 15,
        "neighbor_sample_rate": 0.2,
        "no_build_levels": [0, 1],
        "use_reorder": true,
        "build_thread_count": 16,
        "hierarchies": [
            "site",
            {"name": "category", "max_degree": 64, "no_build_levels": [0]}
        ]
    }
}
```

### 命名层级的 Dataset API

使用重载方法 `Paths(hierarchy_name, paths)` 为每个层级设置路径。所有层级共享同一份
`Ids()` 和 `Float32Vectors()`：

```cpp
auto base = vsag::Dataset::Make();
base->NumElements(n)
    ->Dim(128)
    ->Ids(ids)
    ->Float32Vectors(data)
    ->Paths("site", site_paths)         // std::string* 长度为 n
    ->Paths("category", category_paths) // 第二个层级的独立路径
    ->Owner(false);
index->Build(base);
```

### 检索指定层级

通过检索参数中的 `"hierarchies"` 指定要检索的层级。查询 Dataset 也需要在对应的
层级名称上设置路径：

```cpp
auto query = vsag::Dataset::Make();
query->NumElements(1)
    ->Dim(128)
    ->Float32Vectors(q)
    ->Paths("site", &query_path)   // 指向 "site" 层级
    ->Owner(false);

auto result = index->KnnSearch(
    query, /*topk=*/10,
    R"({"pyramid": {"ef_search": 100, "hierarchies": ["site"]}})").value();
```

### 增量插入 (Add)

`Add()` 的用法与 `Build()` 一致——提供命名路径，索引会自动插入到所有匹配的层级：

```cpp
auto new_data = vsag::Dataset::Make();
new_data->NumElements(count)
    ->Dim(128)
    ->Ids(new_ids)
    ->Float32Vectors(new_vectors)
    ->Paths("site", new_site_paths)
    ->Paths("category", new_cat_paths);
index->Add(new_data);
```

### 范围检索 (RangeSearch)

RangeSearch 同样支持通过检索参数选择层级：

```cpp
auto result = index->RangeSearch(
    query, /*radius=*/20.0f,
    R"({"pyramid": {"ef_search": 100, "hierarchies": ["category"]}})").value();
```

### 序列化与反序列化

多层级索引的序列化和反序列化完全透明。序列化格式包含所有层级名称及其图结构：

```cpp
// 序列化
auto binary_set = index->Serialize().value();

// 反序列化到新索引（必须使用相同的构建参数）
auto new_index = vsag::Factory::CreateIndex("pyramid", build_params).value();
new_index->Deserialize(binary_set);
```

## 何时选择 Pyramid

- 多租户服务：每个租户只能看到自己分区的结果，且希望避免为每个租户单独维护一份索引。
- 带有层级标签的物料库（语言 / 地域 / 品类），查询永远限定在某个已知的前缀下。
- 小分区非常多的负载：可以用 `no_build_levels` 与 `index_min_size` 跳过那些小到不值得
  构图的分区。

如果不需要按路径限定查询范围，[HGraph](hgraph.md) 更简洁，性能通常也更高。

## 标记删除

Pyramid 支持 `RemoveMode::MARK_REMOVE`。调用 `Remove(ids)`（默认模式）会为给定的 id
打上删除标记：它们会从后续检索结果中排除，`GetNumElements()` 相应减少，
`GetNumberRemoved()` 返回累计删除数量。删除不存在或已删除的 id 不会有任何效果。
`RemoveMode::FORCE_REMOVE` 不支持，调用会返回错误。

被标记删除的向量在索引重建前仍占用内存，空间不会被物理回收。

## 相关文档

- [创建索引](../guide/create_index.md)
- [索引参数](../resources/index_parameters.md)
- [图索引增强](../advanced/enhance_graph.md)
- [HGraph](hgraph.md)
