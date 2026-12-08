# 索引分析（`AnalyzeIndexBySearch` 与 `analyze_index`）

VSAG 提供了对**已构建或已加载索引**进行内省诊断的能力，可以在不重建索引的情况下排查召回率回归、
量化质量、图结构健康度以及查询性能问题。该能力通过两种方式对外暴露：

- C++ 接口 `Index::AnalyzeIndexBySearch`（声明在 `include/vsag/index.h`）；
- 命令行诊断工具 `analyze_index`，位于 `tools/analyze_index/`。

## 命令行（pip）

安装 `pyvsag` wheel 后会提供 `pyvsag-analyze-index` 命令。它加载序列化索引文件，收集静态分析结果
（`Index.get_stats()`），可选地分析查询数据集（`Index.analyze()`），套用 `pyvsag.analyze` 的诊断
规则，并渲染出一份自包含的报告。这是把索引文件变成可评审诊断结论的最快方式，也可以用
`python -m pyvsag.analyze` 启动。

```bash
pip install pyvsag

# 静态分析：输出已构建索引的结构与健康度，JSON 写到标准输出。
pyvsag-analyze-index -i index.bin > report.json

# 查询分析：召回率、距离质量与时延。
pyvsag-analyze-index -i index.bin \
    --query_path queries.fvecs \
    --search_parameter '{"hgraph": {"ef_search": 128}}' \
    --topk 50 --format text

# 使用 sparse base 对 SINDI 索引做静态分析。
pyvsag-analyze-index -i sindi.bin --base_path base.bin > report.json

# 复用或生成标准答案，并把报告写入文件。
pyvsag-analyze-index -i index.bin --query_path queries.bin \
    --groundtruth_path gt.bin --topk 10 --format markdown --output report.md
pyvsag-analyze-index -i index.bin --query_path queries.bin \
    --topk 10 --save_groundtruth_path gt.bin > /dev/null
```

### 选项

所有下划线写法同时接受中划线写法（`--index_path` 与 `--index-path` 等价）。

| 选项 | 别名 | 说明 |
| --- | --- | --- |
| `--index_path` | `--index-path`、`-i` | **必填**。序列化 VSAG 索引文件路径。 |
| `--build_parameter` | `--build-parameter`、`-bp` | 构建参数 JSON。仅当文件尾部的元信息不足以自行重开索引时才需要。 |
| `--query_path` | `--query-path`、`-qp` | 查询数据集路径。不提供时只做静态分析。 |
| `--query_data_type` | `--query-data-type` | `auto`（默认）、`dense`、`sparse`、`npy`、`fvecs`、`bvecs` 或 `ivecs`。`auto` 自动识别格式；`dense` 为 VSAG 的 `(uint32 rows, uint32 dim, values...)` 布局，`sparse` 为 CSR。 |
| `--base_path` | `--base-path` | 底库数据集：查询分析时用于计算精确标准答案；不提供查询时作为静态分析的底库（仅 SINDI）。 |
| `--groundtruth_path` | `--groundtruth-path` | 已有的标准答案文件（`uint32 rows, uint32 k, int32 ids, float32 distances`）。 |
| `--save_groundtruth_path` | `--save-groundtruth-path` | 将分析器生成的标准答案写出到该路径。 |
| `--search_parameter` | `--search-parameter`、`-sp` | 搜索参数 JSON，例如 `{"hgraph": {"ef_search": 128}}`。省略时使用绑定层针对该索引类型的默认值；配合 `--base_path` 做 SINDI 静态分析时也会使用。 |
| `--topk` | `--top-k`、`-k` | 每个查询保留的近邻数（默认 `100`，与 C++ 工具一致）。 |
| `--max_queries` | `--max-queries` | 只分析前 N 个查询。 |
| `--format` | | `text`、`json`、`markdown` 或 `html`（默认 `json`）。 |
| `--output` | `-o` | 将渲染后的报告写入文件而不是标准输出。 |
| `--quiet` | `-q` | 关闭 VSAG 原生日志。 |

`--groundtruth_path`、`--save_groundtruth_path` 与 `--max_queries` 必须与 `--query_path`
一起使用。`--base_path` 也可以单独使用：对 SINDI 索引，静态分析会据此计算依赖底库的指标；
对其他索引则该选项被忽略，并在标准错误上给出警告。`--search_parameter` 需要与
`--query_path` 或 `--base_path` 一起使用。

稠密查询数据集统一按 float32 解码，再转换成索引的原生表示，因此 `-qp` 同样适用于 `float16`
与 `bfloat16` 索引。

### 输出

报告格式有 `text`、`json`、`markdown` 与 `html`，默认 `json`，也是工具链应当消费的格式。JSON
报告包含 `index` 信息块、归一化后的 `analysis_meta` 摘要、`reference` 块、规则产生的 `findings`、
原始 `stats`，查询分析时还包含原始 `analysis` 块（其中有 `recall_query`、`time_cost_query` 等
字段）。

渲染后的报告是写入标准输出的**唯一**内容。VSAG 原生日志（包括启动横幅）都走标准错误，因此
`pyvsag-analyze-index -i index.bin | jq .` 是安全的；`--output` 会把报告写入文件，标准输出保持为空。
加载、读取或分析失败时，向标准错误输出 `pyvsag-analyze-index: <message>` 并返回 1，不打印
traceback；参数错误返回 2。

### 截断查询

`--max_queries N` 只分析前 `N` 个查询。`--groundtruth_path` 提供的标准答案会自动裁剪到相同的 `N`
行，因此在查询数据集大于抽样规模时召回率仍然有效。

## `AnalyzeIndexBySearch` 接口

```cpp
// include/vsag/index.h
virtual std::string
AnalyzeIndexBySearch(const SearchRequest& request);
```

- **输入**：`SearchRequest`（查询数据集 + `topk` + 搜索参数 JSON）。
- **输出**：JSON 字符串，包含基于查询的动态指标。
- **支持的索引类型**：工厂注册的全部索引（例如 `HGraph`、`Pyramid`、`SINDI`、`SIMQ`、`IVF`、
  `BruteForce`、`WARP`、`SINDI_V2`、`LazyHGraph`），它们都设置了
  `IndexFeature::SUPPORT_GET_STATS` 与 `IndexFeature::SUPPORT_ANALYZE_INDEX_BY_SEARCH`。
  `HGraph`、`Pyramid`、`SINDI` 与 `SIMQ` 提供专用 analyzer，输出索引专属指标；`IVF` 自带查询分析
  （量化指标）；其余索引使用通用 analyzer，只输出计数、`GetStats()` 结构字段、搜索耗时，并把无法
  计算的指标与 `analyze` 选项记录到 `_analysis.skipped`。

该接口与 `Index::GetStats()` 互为补充：后者无需查询数据，只输出索引的静态结构指标。
对于基于图的索引，度分布、入口点质量、子索引召回率以及低召回热点节点等图健康度信息，
通过 `GetStats()` 而非 `AnalyzeIndexBySearch` 输出。

### 公共输出契约

每次成功的静态或动态分析都会返回 JSON 对象，并包含 `_analysis` 成员：

```json
{
  "_analysis": {
    "schema_version": 1,
    "index_type": "hgraph",
    "analysis_type": "search",
    "status": "partial",
    "reference": "exact",
    "sample_count": 10,
    "topk": 10,
    "consistency": "weak_snapshot",
    "skipped": { "recall_query": "ground truth was not requested" }
  }
}
```

为保持兼容，已有索引专属字段继续位于 JSON 根节点。全部适用指标均已计算时 `status` 为
`complete`；部分指标因依赖不足而位于 `skipped` 时为 `partial`；请求合法但无法计算任何指标
（例如对空索引执行搜索分析）时为 `not_applicable`。非法参数和执行失败仍然抛出异常。
专用 Analyzer 可以把不可用的根级指标表示为包含字符串 `skipped_reason` 的对象；公共元数据层
会将该原因同步到 `_analysis.skipped.<metric>`。基线 Analyzer 则直接写入相同的公共表示
`_analysis.skipped`。索引对不可用的指标与不可用的 `analyze` 选项都会直接写入 `_analysis.skipped`。
使用方应以 `_analysis.skipped` 为准，而将 `skipped_reason` 视为索引专属的兼容性细节。

`_analysis.reference` 说明召回率参照集的来源（见下文）。`HGraph` 与 `SINDI` 以用户提供、自动生成
或索引内存储的向量为参照计算召回率，`Pyramid` 以可解码 code 计算路径范围内的真值，`SIMQ` 只输出
静态聚类统计、不计算召回率。通用 analyzer 同样不计算召回率，输出耗时并把 `reference` 置为
`none`。

### 召回率参照集（`_analysis.reference`）

每个包含 `_analysis` 的输出都带有 `_analysis.reference`，说明召回率参照集的来源：

| 取值 | 含义 |
| --- | --- |
| `exact` | 召回率以真实最近邻为参照：用户提供的真值集、用户提供的原始 base 向量，或索引中无损存储的向量（原始 fp32 / 精排 code） |
| `approximate` | 召回率以索引中量化 code 还原出的近邻为参照，因此结果可能偏乐观 |
| `none` | 未计算召回率，因此没有参照集 |

| 索引 | `reference` |
| --- | --- |
| `HGraph` | 提供 `analyze.groundtruth_path`、提供 `analyze.base_path`，或索引保留了原始 fp32 code 时为 `exact`；真值来自量化 code 时为 `approximate`；空索引为 `none` |
| `Pyramid` | 可解码 code 为原始 fp32 时为 `exact`，否则为 `approximate`；缺少采样或搜索参数、无法进行召回分析时为 `none` |
| `SINDI` | 使用用户提供或自动生成的 sparse 真值集时为 `exact`；无法生成 sparse 真值集时为 `none` |
| `SIMQ` | 恒为 `none`，因为 SIMQ 不计算召回率 |
| `IVF` 与其他索引 | 恒为 `none`，因为其分析不计算召回率 |

Analysis 是同步、面向离线诊断的操作，可能扫描大量索引数据，专用 Analyzer 还可能计算精确
真值。Analysis 不修改搜索或序列化配置，可与只读 Search 并发执行。除非索引提供更强的加锁
快照，否则 `_analysis.consistency` 为 `weak_snapshot`；不要让 Analysis 与 Add、Remove、Update
或 phase transition 并发执行。

Pyramid 的查询分析遵循与 `KnnSearch` 相同的路径限定语义。对于默认 hierarchy，
使用 `Dataset::Paths` 设置路径；对于命名 hierarchy，使用
`Dataset::Paths(hierarchy_name, paths)` 设置路径，并在 Pyramid 搜索参数中选择该
hierarchy。当选中 hierarchy 的根节点为 `NO_INDEX` 时必须提供路径。批量 query 数据集的
外层路径集合每行对应一条 query：旧重载每行保存一个路径字符串，并将 `|` 解释为并集；
结构化重载每行可保存一条或多条原子路径，并将 `|` 当作普通路径字符。Pyramid 只在
每条 query 的 hierarchy 和路径并集所允许的向量中计算真值集，并排除已标记删除的向量。
Pyramid 查询分析目前只支持 KNN 请求，并使用 `SearchRequest` 中的 `query_`、`topk_` 和
`params_str_`；不支持带过滤条件或 iterator 的请求。分析期间应保持索引稳定，不要并发执行
add 或 remove。

### `GetStats()` 输出的静态指标

#### HGraph 指标

| 指标 | 含义 |
| --- | --- |
| `total_count` | 索引中向量总数 |
| `deleted_count` | 被标记为删除的向量数 |
| `connect_components` | 邻近图中的连通分量数 |
| `maximal_component_size` | 最大连通分量大小 |
| `in_degree_distribution` | 图入度分布直方图 |
| `out_degree_distribution` | 图出度分布直方图 |
| `average_degree` | 有效节点的平均图度数 |
| `duplicate_ratio` | 数据集中重复向量比例 |
| `avg_distance_base` | 基础数据集采样向量的平均距离 |
| `recall_base` | 基础数据集采样向量的自召回率 |
| `time_cost_query` | 使用采样 base 向量作为查询时的平均耗时 |
| `proximity_recall_neighbor` | 邻居列表相对真实最近邻的召回率 |
| `quantization_bias_ratio` | 量化距离相对精确距离的偏差比率 |
| `quantization_inversion_count_rate` | 量化导致的距离顺序倒置比率 |
| `build_cache_hit_rate` | 上一次 `Build()` 中从导入缓存完成 warm-start 的节点占比；当索引并非由 `ImportCache()` 导入的缓存构建时，输出 `skipped_reason` |
| `build_cache_hit_nodes` / `build_cache_missed_nodes` | `build_cache_hit_rate` 背后的命中 / 未命中节点数（仅在索引由导入缓存构建时存在） |

#### Pyramid 指标

| 指标 | 含义 |
| --- | --- |
| `total_count` | 索引中的向量总数 |
| `index_node_structure` | 路径树节点数、深度、逐层节点数及节点状态分布 |
| `leaf_node_size_distribution` | 各叶节点向量数量的分布 |
| `subindex_quality` | 各叶子 GRAPH/FLAT 子索引的状态与规模，以及图/暴搜数量和向量覆盖率 |
| `recall_base` | 各图节点按规模加权的召回率；仅在采样和分析搜索参数可用时输出 |
| `graph_node_count` / `total_graph_size` | 参与召回分析的图节点数量及总规模 |
| `skipped_node_count` / `low_recall_nodes` | 未参与召回分析的节点数，以及低于召回阈值的节点详情 |
| `duplicate_ratio` | 当前 hierarchy 内的重复向量比例 |
| `hierarchy_count` / `hierarchies` | 多 hierarchy 数量及按名称组织的上述指标；单个匿名 hierarchy 直接在顶层输出 |

#### SINDI 指标

| 指标 | 含义 |
| --- | --- |
| `total_count` | 稀疏索引中的向量总数 |
| `window_count` | SINDI window 数量 |
| `active_term_count.mean` / `min` / `max` | 每个 window 中非空 term 数占 term capacity 的比例统计 |
| `active_term_count.avg_count` | 每个 window 的平均非空 term 数 |
| `posting_length_distribution.mean` / `max` / `p95` / `p99` | 非空 posting list 长度分布 |
| `posting_length_distribution.long_tail_threshold` | 作为长尾阈值的 P99 posting list 长度 |
| `posting_length_distribution.long_tail_mean` | 长度超过 P99 阈值的 posting list 比例 |
| `mean_doc_retained.mean` | doc prune 后每个文档平均保留的 term 比例 |
| `recall_base` | 使用采样 base 向量作为 query、基于精确 sparse 真值集计算的自召回 |
| `doc_prune_recall` | 禁用 query prune 时，doc-pruned 索引返回候选相对真值 top-k 的召回 |
| `doc_prune_bias_mean` | doc-pruned 距离相对原始精确 sparse 距离的平均相对偏差 |
| `doc_prune_inversion_count_rate` | doc prune 在候选集合内导致的距离顺序倒置比例 |
| `quantization_range.min_val` / `max_val` / `diff` | SQ8 量化范围，仅在开启量化时输出 |
| `quantization_recall` | 量化粗筛候选相对真值 top-k 的召回，仅在开启量化时输出 |
| `quantization_bias_ratio` | 量化距离相对解码后 doc-pruned 距离的平均相对偏差 |
| `quantization_inversion_count_rate` | 量化在候选集合内导致的距离顺序倒置比例 |

依赖原始 base 向量的 SINDI 指标在数据不可用时会输出 `skipped_reason`。当
`use_reorder=true` 时，索引内可读取原始向量；否则需要通过 analyze 参数或下方命令行参数
传入 SINDI `base_path`。

### `AnalyzeIndexBySearch` 输出的动态指标

#### HGraph 指标

| 指标 | 含义 |
| --- | --- |
| `recall_query` | 用户查询集相对 `_analysis.reference` 所述参照集的召回率（请求带 filter 时以过滤后的参照集为准） |
| `avg_distance_query` | 查询向量与检索结果之间的平均距离 |
| `time_cost_query` | 平均单次查询耗时，单位毫秒 |
| `quantization_bias_ratio_query` | 查询阶段观察到的量化距离偏差 |
| `quantization_inversion_count_rate_query` | 查询阶段量化导致的距离顺序倒置率 |

#### Pyramid 指标

| 指标 | 含义 |
| --- | --- |
| `recall_query` | 搜索结果相对每条 query 所选 hierarchy 和路径内精确真值集的召回率 |
| `avg_distance_query` | 路径范围内精确真值邻居的平均距离 |
| `time_cost_query` | 平均单次查询耗时，单位毫秒 |
| `quantization_error_query` | base 量化引入的查询距离误差；开启 reorder 时输出 |
| `quantization_inversion_ratio_query` | base 量化引入的查询顺序倒置率；开启 reorder 时输出 |

#### SINDI 指标

| 指标 | 含义 |
| --- | --- |
| `recall_query` | 搜索结果相对用户提供或自动生成 sparse 真值集的召回率 |
| `mean_latency_ms` | 调用 `KnnSearch` 时测得的平均单 query 耗时 |
| `time_cost_query` | `mean_latency_ms` 的别名，用于和其他 analyzer 保持输出习惯一致 |
| `postings_scanned.query_term_count_after_prune_mean` | query prune 后平均剩余 query term 数 |
| `postings_scanned.query_term_with_posting_mean` | 剩余 query term 中平均有多少 term 命中至少一个非空 posting list |
| `postings_scanned.posting_hit_mean` | 剩余 query term 命中非空 posting list 的平均比例 |
| `doc_prune_recall` | 禁用 query prune 时，doc-pruned 粗筛候选相对 sparse 真值集的召回 |
| `doc_prune_bias_mean` | 抽样 query 上 doc-pruned 距离相对原始精确 sparse 距离的平均相对偏差 |
| `doc_prune_inversion_count_rate` | 抽样 query 上 doc prune 在候选集合内导致的顺序倒置比例 |
| `quantization_recall` | 量化粗筛候选召回，仅在开启量化时输出 |
| `quantization_bias_ratio` | 量化距离相对解码后 doc-pruned 距离的平均相对偏差 |
| `quantization_inversion_count_rate` | 量化在候选集合内导致的顺序倒置比例 |
| `reorder_recall.before_reorder_recall_k_at_k` | 精排前粗筛 top-k 候选相对真值 top-k 的召回 |
| `reorder_recall.after_reorder_recall_k_at_k` | 精排后最终 top-k 相对真值 top-k 的召回 |
| `last_topk_rank_in_heap.mean` / `p95` / `p99` / `max` | 最终 top-k 结果在精排前候选堆中的最差名次分布 |

SINDI 动态召回和距离质量指标需要真值集。可通过 `groundtruth_path` 复用已有 `.dev.gt`，
也可通过 `base_path` 让 analyzer 基于原始 sparse base 生成精确真值集；`save_groundtruth_path`
可保存生成结果便于后续复用。没有可用真值集时，这些字段会输出 `skipped_reason`；
`postings_scanned` 只依赖 query 和索引 posting，仍可正常输出。

量化相关字段在不同索引下命名不一致：

| 索引 | 字段 | 含义 |
| --- | --- | --- |
| `HGraph` | `quantization_bias_ratio_query` | 搜索阶段观察到的量化偏差 |
| `HGraph` | `quantization_inversion_count_rate_query` | 搜索阶段量化引起的距离顺序倒置率 |
| `Pyramid` | `quantization_error_query` | 搜索阶段的量化距离误差（仅在开启 reorder 时输出） |
| `Pyramid` | `quantization_inversion_ratio_query` | 搜索阶段量化引起的顺序倒置率（仅在开启 reorder 时输出） |

### `analyze` 参数

`AnalyzeIndexBySearch` 会从请求参数串中读取可选的 `analyze` 对象：

```json
{
  "hgraph": { "ef_search": 128 },
  "analyze": {
    "base_path": "/data/base.f32",
    "groundtruth_path": "/data/base.gt",
    "save_groundtruth_path": "/data/out.gt"
  }
}
```

| 选项 | 文件格式 | 作用 |
| --- | --- | --- |
| `base_path` | 稠密：`uint32 rows, uint32 dim, float32 rows*dim`；稀疏：CSR `int64 rows, int64 cols, int64 nnz, int64 indptr[rows+1], int32 indices[nnz], float32 values[nnz]` | 原始 base 向量，用于计算精确的召回率参照集。`rows` 必须等于索引元素数，`dim` 必须等于索引维度 |
| `groundtruth_path` | `uint32 rows, uint32 dim, int32 ids[rows*dim], float32 distances[rows*dim]`（即 `.dev.gt` 格式） | 复用已有真值集，不再自行计算。`rows` 必须等于 query 向量数 |
| `save_groundtruth_path` | 与 `groundtruth_path` 相同 | 保存 analyzer 自动生成的真值集；用户提供的真值集不会被覆盖 |

`HGraph`（稠密文件）与 `SINDI`（CSR 文件）支持全部三个选项。`Pyramid`、`SIMQ` 与 `IVF` 无法读取
输入文件，会以 `<index> analysis does not use <option>` 的形式在
`_analysis.skipped.<option>` 中记录跳过原因；其余索引使用的通用 analyzer 会对每个被请求的选项
记录 `"generic analyzer does not use analyze input files"`。存在 skipped 选项时 `status` 为
`partial`，若完全无法计算任何指标则为 `not_applicable`。文件不可读或格式非法时分析会抛出异常。
加载器接受完整 payload 之后的多余字节，但在分配前会拒绝比头部声明更短的文件。若某个选项的取值
不是字符串，会以 `INVALID_ARGUMENT` 报错，而不是被静默忽略。

`HGraph` 的查询分析还会遵循 `SearchRequest::filter_`（需同时设置 `enable_filter_ = true`）：
检索与自动生成的真值集都只保留 filter 接受的 id，因此召回率以过滤后的参照集为准。

静态结构和健康度信息（包括度分布、入口点分析与 Pyramid 子索引质量）请查看
`GetStats()` 的 JSON 输出。

## `analyze_index` 工具

`analyze_index` 是上述分析接口的命令行封装。它从磁盘加载一个已序列化的 VSAG 索引，
打印元数据与 `GetStats()` 结果，并可选地针对查询文件运行 `AnalyzeIndexBySearch`。

### 构建

`tools/` 默认不会编译，需要显式开启：

```bash
# 通过项目 Makefile
VSAG_ENABLE_TOOLS=ON make release

# 也可直接通过 CMake
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_TOOLS=ON
cmake --build build-release -j
# 产物：./build-release/tools/analyze_index/analyze_index
```

### 命令行参数

| 参数 | 缩写 | 是否必需 | 描述 |
| --- | --- | --- | --- |
| `--index_path` | `-i` | **是** | 待分析的 VSAG 索引文件路径。 |
| `--build_parameter` | `-bp` | 否 | 覆盖索引文件中内嵌信息的构建参数（JSON）。仅当文件 footer 未记录足够信息、无法重新打开时才有必要提供。 |
| `--query_path` | `-qp` | 否 | 查询向量数据集的文件路径，不是 Pyramid hierarchy 路径元数据。如果未提供，则只进行静态分析。 |
| `--query_data_type` | | 否 | 查询数据类型：`auto`、`dense` 或 `sparse`。`auto` 会对 SINDI 使用 sparse 加载。 |
| `--base_path` | | 否 | SINDI 分析可选的 sparse CSR 原始 base 数据集路径。 |
| `--groundtruth_path` | | 否 | SINDI 可选的 `.dev.gt` 真值集路径；提供后直接复用。 |
| `--save_groundtruth_path` | | 否 | SINDI 自动生成真值集时的可选保存路径。 |
| `--search_parameter` | `-sp` | 否 | 动态分析时使用的搜索参数（JSON）。 |
| `--topk` | `-k` | 否 | 动态分析的 top-K（默认 `100`）。 |

查询文件格式为 `tools/analyze_index/analyze_index.cpp` 中 `load_query()` 所读取的简单二进制
布局：`(uint32 rows, uint32 cols, float32 data...)`。

该 dense query 格式只包含向量。当前工具无法向加载后的 `Dataset` 附加默认或命名
Pyramid hierarchy 路径。因此，工具无法表达按路径限定的 Pyramid query，也无法在选中
hierarchy 的根节点为 `NO_INDEX` 时运行动态分析。通过 `GetStats()` 执行的 Pyramid 静态分析
仍可正常使用。如需按路径执行动态分析，请调用 C++ 接口并为 query 数据集设置路径。

SINDI 的 query/base 数据使用 CSR sparse 二进制布局：`int64 nrow, int64 ncol, int64 nnz`，
随后是 `int64 indptr[nrow + 1]`、`int32 indices[nnz]` 和 `float32 data[nnz]`。SINDI 真值集
使用 `.dev.gt` 布局：`uint32 query_count, uint32 topk`，随后是展开后的 `int32 ids` 与
`float32 distances`。如果没有提供 `--groundtruth_path` 但提供了 `--base_path`，SINDI 分析会
基于原始 sparse base 生成真值集，并可通过 `--save_groundtruth_path` 保存复用。

### 两种分析模式

**1. 仅静态分析（不提供查询文件）**

```bash
./build-release/tools/analyze_index/analyze_index \
    --index_path /path/to/my_index.hgraph
```

输出索引名、维度、数据类型、距离度量、构建参数，以及 `GetStats()` 的 JSON。

**2. 静态 + 动态分析**

```bash
./build-release/tools/analyze_index/analyze_index \
    --index_path /path/to/my_index.hgraph \
    --query_path /path/to/queries.bin \
    --search_parameter '{"hgraph":{"ef_search":128}}' \
    --topk 50
```

除静态信息外，还会额外打印由 `AnalyzeIndexBySearch` 产出的 `Search Analyze: { ... }` JSON 块。

本版本写出的索引文件会记录重新打开索引所需的全部 metadata——维度、度量方式、数据类型、
extra_info 大小以及索引参数，因此 `analyze_index` 可以在**不提供** `--build_parameter` 的情况下
重新打开 HGraph、IVF、Pyramid、SINDI、SINDI_V2 与 BruteForce/WARP 文件。工具会使用文件中保存的
参数形式（索引内部参数）重建索引，因此不再需要额外的覆盖参数。

由更早版本写出的文件，其 footer 只内嵌 `index_param`，既不记录维度、度量方式，也不记录数据类型。
`analyze_index` 仍会把这类文件标记为 metadata 不完整，并在没有提供 `--build_parameter` 时拒绝
加载——因为猜测维度或度量方式可能静默加载出错误的数据。此时请传入创建该索引时使用的构建参数，
工具会像以前一样通过 `--build_parameter` 加载。

加载时还会打印写入该文件的 VSAG 版本（`index vsag version`），该值来自 footer 中的 `_version`
记录；由更早版本写入的文件不包含该记录，此时打印 `unknown`。

## 诊断报告（`pyvsag.analyze`）

上述分析接口返回的是原始 JSON。`pyvsag.analyze` 把这份 JSON 整理成一份自包含、可直接评审的
诊断报告：归一化后的 `_analysis` 摘要、原始输入，以及由固定规则集产生的诊断结论（finding）。
规则集通过 `RULES_VERSION`（可从 `pyvsag.analyze` 导入）进行版本管理，目前为
`RULES_VERSION = 1`；每当新增、删除规则，调整规则适用的索引类型，或修改某个默认阈值时，
都需要递增该版本号。

### 构建与渲染报告

```python
from pyvsag.analyze import build_report, render_report

stats = open("stats.json").read()             # Index::GetStats() 输出的 JSON（字符串或 dict）
analysis = open("analysis.json").read()       # 可选：Index::AnalyzeIndexBySearch() 输出的 JSON
report = build_report(
    stats=stats,
    analysis=analysis,                        # 可选
    index={"index_name": "hgraph", "dim": 128},  # 可选的索引描述信息
    missed_recall=None,                       # 可选的 missed-recall 数据块
    thresholds=None,                          # 可选的规则阈值，见下文
)

print(render_report(report, "text"))          # text | markdown | html | json
```

- `stats` 与 `analysis` 分别是 `Index::GetStats()` 与 `Index::AnalyzeIndexBySearch` 返回的字典
  （或 JSON 字符串）。统计字典内嵌的 `_analysis` 块会先被采用，再由分析字典的 `_analysis` 覆盖，
  因此仅传入 `build_report(stats=stats)` 时，索引专属规则同样会生效。
- `index` 用于补充摘要行（索引名、维度、数据类型、距离度量、元素数量、VSAG 版本），并且在
  没有任何 `_analysis.index_type` 时作为索引类型的最后兜底来源。
- `missed_recall` 是描述漏召邻居的可选数据块，其 `reference.type` 决定 `approximate-reference`
  规则是否触发。
- `render_report(report, fmt)` 支持四种格式名：

| 格式 | 说明 |
| --- | --- |
| `text` | 面向终端与日志的纯 ASCII 报告，换行宽度不超过 96 个字符。 |
| `markdown` | Markdown 表格，适合 PR 评论与 wiki 页面。 |
| `html` | 内联 CSS 的单文件 HTML 文档，不依赖任何外部资源。 |
| `json` | `Report.to_dict()` 的结构化 JSON 表示。 |

渲染结果是确定性的：不读取系统时间、不使用随机顺序、不输出绝对路径，因此同一输入两次渲染
的结果逐字节一致。除 `render_report` 外，模块还提供 `Report.to_dict()` / `Report.from_dict()`
（JSON 往返）、`report.findings`、`report.sorted_findings()`（先按严重度、再按 code 排序）以及
`report.summary_counts()`。

### 规则

所有检查都注册在规则集 `pyvsag.analyze.rules.RULES` 中。规则是防御式的：指标缺失、非数值或
非有限值时，规则只是不触发，绝不会抛出异常。

| Code | 适用索引 | 检查内容 | 读取的统计字段 | 默认阈值 | 严重度 | 建议摘要 |
| --- | --- | --- | --- | --- | --- | --- |
| `empty-index` | 全部 | 索引中没有任何可度量的元素，无法评估任何指标 | `total_count`（以及是否存在任一已知指标字段作为兜底信号） | — | info | 先构建索引，再进行诊断。 |
| `hgraph-components` | `hgraph` | 近邻图被拆分为多个连通分量，或最大分量未覆盖全部可达槽位 | `connect_components`、`maximal_component_size`、`total_count`、`deleted_count`、`duplicate_ratio` | `min_max_component_ratio` = 0.99 | warning | 重建索引，或提高 `max_degree` 以保持图连通。 |
| `isolated-nodes` | `hgraph` | 出度为 0 的节点过多 | `out_degree_distribution`、`total_count` | `isolated_degree_ratio_warning` = 0.05 | warning | 重建索引，并检查图度数与数据插入顺序。 |
| `low-average-degree` | `hgraph` | 节点平均度过低 | `average_degree` | `average_degree_warning` = 4.0 | warning | 提高 `max_degree`（或 `base_degree`）后重建。 |
| `low-recall-base` | 全部 | 基于 base 数据测得的召回率过低（多 hierarchy 的 Pyramid 会按 hierarchy 分别评估） | `recall_base` | `low_recall_warning` = 0.90，`low_recall_critical` = 0.70 | 低于 0.70 为 critical，否则至多 0.90 为 warning | 提高 `ef_search` 或图度数，并检查索引的量化参数。 |
| `low-recall-query` | 全部 | 基于查询样本测得的召回率过低 | `recall_query`（stats 或 analysis） | `low_recall_warning` = 0.90 | warning | 提高 `ef_search`，或增加参与分析的查询数量。 |
| `quantization-bias` | 全部 | 量化距离相对精确距离的偏移过大 | `quantization_bias_ratio` / `quantization_error`，`quantization_bias_ratio_query` / `quantization_error_query` | `quantization_bias_warning` = 0.10 | warning | 开启 reorder，或改用更精细的量化（如 `sq8`/`fp32`）。 |
| `quantization-inversion` | 全部 | 量化导致邻居对的排序反转 | `quantization_inversion_count_rate` / `quantization_inversion_ratio`，以及对应的 `_query` 变体 | `quantization_inversion_warning` = 0.05 | warning | 开启 reorder，或改用更精细的量化。 |
| `deleted-ratio` | 全部 | 索引中残留的已删除槽位过多 | `deleted_count`、`total_count` | `deleted_ratio_warning` = 0.20 | warning | 重建索引或执行压缩（compaction）。 |
| `duplicate-ratio` | `hgraph`、`pyramid` | 重复向量过多（多 hierarchy 的 Pyramid 会按 hierarchy 分别评估） | `duplicate_ratio` | `duplicate_ratio_info` = 0.10 | info | 若重复并非有意为之，请对 base 数据去重。 |
| `pyramid-low-recall-nodes` | `pyramid` | Pyramid 子索引节点对召回率的贡献过低 | `low_recall_nodes`（节点路径到 `recall`/`size` 的映射，或 id 列表） | `pyramid_low_recall_nodes_warning` = 1（只要有一个节点即触发） | warning | 检查报告中的节点路径，提高 `no_build_levels` 或构建采样规模后重建。 |
| `sindi-doc-prune` | `sindi`、`sindi_v2` | 文档裁剪或量化造成召回损失 | `doc_prune_recall`、`quantization_recall` | `low_recall_warning` = 0.90 | warning | 提高 `doc_prune_ratio` 或改用更精细的量化后重建。 |
| `skipped-analysis:<key>` | 全部 | `_analysis.skipped` 中每一项对应一条结论 | `_analysis.skipped` | — | info | 补全 `<key>` 所需的输入后重新运行分析。 |
| `approximate-reference` | 全部 | 召回率是对近似参考结果而非精确真值测得的 | `missed_recall.reference.type` | — | info | 提供基于暴力检索的真值集。 |

说明：

- `low-recall-base` 在规则集中声明为 `critical`；当
  `low_recall_critical <= recall_base < low_recall_warning` 时实际以 `warning` 上报。
- `全部` 表示所有会输出对应字段的索引类型；若某个索引不输出规则所读取的字段，该规则对它保持静默。
- 对于包含多个 hierarchy 的 Pyramid 索引，`low-recall-base`、`duplicate-ratio` 与
  `pyramid-low-recall-nodes` 会按 hierarchy 分别评估，结论的 code 会带上 hierarchy 名
  （如 `low-recall-base:text`），hierarchy 名同时出现在 evidence 中。单 hierarchy 的 Pyramid
  仍然使用不带后缀的 code。
- 分析器放入 `_analysis.skipped` 的步骤会以“未评估”（not evaluated）的形式呈现：text、Markdown
  与 HTML 渲染器都会把它们列在标题为 **Not evaluated** 的区块中（渲染器输出的标题统一为英文），
  同时每条都会产生一条 `skipped-analysis:<key>` 的 `info` 结论。报告不会臆测分析器已明确跳过的
  指标。

### 阈值

`build_report(thresholds=...)` 既接受“阈值名 -> 取值”的映射，也接受已经构造好的 `Thresholds`
实例；映射可以只覆盖部分阈值名。

| 阈值 | 默认值 | 使用该阈值的规则 |
| --- | --- | --- |
| `low_recall_warning` | 0.90 | `low-recall-base`、`low-recall-query`、`sindi-doc-prune` |
| `low_recall_critical` | 0.70 | `low-recall-base`（切换严重度） |
| `quantization_bias_warning` | 0.10 | `quantization-bias` |
| `quantization_inversion_warning` | 0.05 | `quantization-inversion` |
| `deleted_ratio_warning` | 0.20 | `deleted-ratio` |
| `duplicate_ratio_info` | 0.10 | `duplicate-ratio` |
| `average_degree_warning` | 4.0 | `low-average-degree` |
| `isolated_degree_ratio_warning` | 0.05 | `isolated-nodes` |
| `min_max_component_ratio` | 0.99 | `hgraph-components` |
| `pyramid_low_recall_nodes_warning` | 1 | `pyramid-low-recall-nodes` |

```python
from pyvsag.analyze import Thresholds, build_report, render_report

report = build_report(stats=stats, thresholds={"low_recall_warning": 0.95})
# 等价写法，其余阈值保持默认：
report = build_report(stats=stats, thresholds=Thresholds(low_recall_warning=0.95))

print(render_report(report, "json"))
```

阈值名拼写错误会抛出 `ValueError` 并列出所有合法名称；取值非数值或非有限值会抛出
`TypeError` / `ValueError`，因此拼写错误不会静默退回默认值。

## 典型使用场景

- **召回率回归排查**：根据指标定位问题来源——是量化质量（`quantization_*`）、图结构
  （`connect_components`、`proximity_recall_neighbor`），还是查询端参数
  （对比 `recall_query` 与 `recall_base`）。
- **数据健康度体检**：发现重复数据（`duplicate_ratio`）、断连分量或过多删除等情况。
- **参数调优**：使用不同的 `search_parameter` 反复运行 `AnalyzeIndexBySearch`，
  在 `recall_query` 与 `time_cost_query` 之间选择合适的工作点，无需重建索引。
- **假设性实验**：通过 `--build_parameter` 在加载时覆盖原始构建参数，对未在文件中嵌入参数的索引
  进行不同配置的评估。

## 参考

- 接口：`include/vsag/index.h` 中的 `Index::AnalyzeIndexBySearch`
- 实现：`src/analyzer/{analyzer,hgraph_analyzer,pyramid_analyzer}.h`
- 工具源码：`tools/analyze_index/`
- Python 报告工具：`python/pyvsag/analyze/`（`report.py`、`rules.py`、`render.py`）
- 本地工具入口：`tools/analyze_index/README_zh.md`
