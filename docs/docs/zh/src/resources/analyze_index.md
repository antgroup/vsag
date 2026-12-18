# 索引分析（`AnalyzeIndexBySearch` 与 `pyvsag-analyze-index`）

VSAG 提供了对**已构建或已加载索引**进行内省诊断的能力，可以在不重建索引的情况下排查召回率回归、
量化质量、图结构健康度以及查询性能问题。该能力通过以下方式对外暴露：

- pip 安装的命令行工具 `pyvsag analyze`（也保留旧命令 `pyvsag-analyze-index`；**推荐**，仅支持 HGraph 索引，见下文「命令行（pip）」）；
- Python 接口 `Index.get_stats()` / `Index.analyze()` 以及报告构建器 `pyvsag.analyze`
  （见下文「诊断报告」）；
- C++ 接口 `Index::AnalyzeIndexBySearch`（声明在 `include/vsag/index.h`）；
- `tools/analyze_index/` 下的 C++ 命令行工具 `analyze_index`，**已废弃**：对 HGraph 索引请改用
  `pyvsag-analyze-index`，该工具将在后续版本中移除；在移除之前，其它索引类型仍可使用它。保留
  该节只是为了说明旧参数以及它们与 pip CLI 的对应关系。

## 命令行（pip）

安装 `pyvsag` wheel 后会提供 `pyvsag` 命令；`pyvsag analyze`（也可 `python -m pyvsag analyze`）
加载序列化索引文件，收集静态分析结果（`Index.get_stats()`），可选地分析查询数据集
（`Index.analyze()`），套用 `pyvsag.analyze` 的诊断规则，并渲染出一份自包含的报告。这是把索引
文件变成可评审诊断结论的最快方式。历史命令 `pyvsag-analyze-index`（也可 `python -m pyvsag.analyze`）
仍按原有默认值工作，见下文「旧命令」。

该命令**仅支持 HGraph 索引**。其他类型的索引会在加载前被拒绝：命令向标准错误输出
`pyvsag analyze: only HGraph indexes are supported; ...` 并以状态码 `1` 退出。索引总是加载到内存中，因此若 HGraph 索引将原始向量存放在文件存储中（`store_raw_vector` 且 `raw_vector_io_type` 为 `buffer_io`、`mmap_io` 等），同时基础编码或重排编码为 FP32，则无法分析：在内存中这些原始向量与 FP32 编码共用存储，与文件布局不一致，加载会报错而不是误读文件。

```bash
pip install pyvsag
# 在已打开的 zsh 会话中安装后若找不到命令，先执行 `rehash`。

# 静态分析：输出已构建索引的结构与健康度，管道输出的标准输出为 JSON。
pyvsag analyze index.bin > report.json

# 查询分析：召回率、距离质量与时延。
pyvsag analyze hgraph.index -q queries.fvecs -b base.bin \
    --ef 300 -k 50 -f text

# 复用或生成标准答案，并把报告写入文件（格式由扩展名推断）。
pyvsag analyze index.bin -q queries.bin -g gt.bin -k 10 -o report.md
pyvsag analyze index.bin -q queries.bin -k 10 --save-gt gt.bin > /dev/null

# 未召回归因（仅 HGraph）在给出查询时默认开启，可调整其上限。
pyvsag analyze index.bin -q query.bin -g gt.bin --missed_recall_max_details 10 -o report.md
```

### 选项

所有下划线写法同时接受中划线写法（`--index_path` 与 `--index-path` 等价）。

| 选项 | 别名 | 说明 |
| --- | --- | --- |
| `INDEX` | | 位置参数：序列化 HGraph 索引文件路径。与 `--index_path` 二选一，不能同时提供。 |
| `--index_path` | `--index-path`、`-i` | 序列化 HGraph 索引文件路径。 |
| `--build_parameter` | `--build-parameter`、`-bp` | 构建参数 JSON。仅当文件尾部的元信息不足以自行重开索引时才需要。其中指定的文件存储会被忽略，索引加载到内存中。 |
| `--query_path` | `--query-path`、`--query`、`-qp`、`-q`* | 查询数据集路径。不提供时只做静态分析。*在 `pyvsag analyze` 中 `-q` 是查询路径；在旧命令中 `-q` 是 `--quiet`。 |
| `--query_data_type` | `--query-data-type` | `auto`（默认）、`dense`、`npy`、`fvecs`、`bvecs` 或 `ivecs`。`auto` 自动识别格式，`dense` 为 VSAG 的 `(uint32 rows, uint32 dim, values...)` 布局。`bvecs`/`ivecs` 的整数在所有值都能精确表示时转换为索引 dtype（`float32` 要求绝对值不超过 2^24，`float16` 不超过 2^11，`bfloat16` 不超过 2^8，`int8` 要求在 [-128, 127] 内）。|
| `--base_path` | `--base-path`、`--base`、`-b` | 查询分析的底库数据集：作为计算精确标准答案的参照向量。必须与 `--query_path` 一起使用；不提供查询时该选项被忽略，并在标准错误上给出警告。 |
| `--groundtruth_path` | `--groundtruth-path`、`--groundtruth`、`--gt`、`-g` | 已有的标准答案文件（`uint32 rows, uint32 k, int32 ids, float32 distances`）。对 HGraph，无论是否使用 `--max_queries`，分析前都会检查该文件：文件缺失或被截断、行数不足、列数少于 `--topk` 时以状态码 `1` 退出。 |
| `--save_groundtruth_path` | `--save-groundtruth-path`、`--save-gt` | 将分析器生成的标准答案写出到该路径。只有完整的标准答案才会替换该文件；若分析器未写出，已有文件保持不变，报告仍输出到标准输出，命令以状态码 `1` 退出。已存在的目标必须是普通文件；若为符号链接，替换的是链接本身，不会写入其指向的文件。其所在目录在校验参数时即被打开，因此加载索引期间重命名该目录或将其替换为链接都无法改变写出位置；此时不保存标准答案，命令以状态码 `1` 退出。不能与 `--groundtruth_path` 同时使用。 |
| `--search_parameter` | `--search-parameter`、`-sp` | 搜索参数 JSON，例如 `{"hgraph": {"ef_search": 128}}`。必须与 `--query_path` 一起使用；省略时使用绑定层针对该索引类型的默认值。其中的 `analyze` 对象不能设置 `base_path`、`groundtruth_path` 或 `save_groundtruth_path`，请改用对应的专用选项，这些选项会校验相应文件。 |
| `--ef` | | `--search_parameter '{"hgraph": {"ef_search": N}}'` 的简写（N >= 1）。需要与 `--query_path` 一起使用，不能与 `--search_parameter` 同时使用。 |
| `--topk` | `--top-k`、`-k` | 每个查询保留的近邻数（`pyvsag analyze` 默认 `10`，旧命令默认 `100`，与 C++ 工具一致）。 |
| `--max_queries` | `--max-queries` | 只分析前 N 个查询。 |
| `--missed_recall` | `--missed-recall`、`-m` | 对未被召回的参照近邻做归因，并在报告中增加**未召回**（Missed recall）一节。在 `pyvsag analyze` 中给出 `--query_path` 时默认开启；旧命令中默认关闭。需要与 `--query_path` 一起使用，详见下文「未召回归因」。 |
| `--no-missed` | | 在 `pyvsag analyze` 中关闭未召回归因。 |
| `--missed_recall_max_queries` | `--missed-recall-max-queries` | 在被分析的查询中最多归因 N 个（正整数，默认 `100`）。需要开启未召回归因。 |
| `--missed_recall_max_details` | `--missed-recall-max-details` | 报告中最多保留 M 条未召回明细（非负整数，默认 `20`）。需要开启未召回归因。 |
| `--format` | `-f` | `text`、`json`、`markdown` 或 `html`。`pyvsag analyze` 默认按 `--output` 扩展名推断（`.json`、`.md`/`.markdown`、`.html`/`.htm`、`.txt`，其它为 `json`）；没有 `--output` 时，标准输出是终端则用 `text`，否则为 `json`。旧命令始终默认 `json`。 |
| `--lang` | | 报告标签与结论文本的语言：`en` 或 `zh`（默认取环境变量 `VSAG_REPORT_LANG`，未设置时为 `en`）。显式指定 `--lang` 会覆盖环境变量且不报错；未指定 `--lang` 时，不受支持的 `VSAG_REPORT_LANG` 取值属于参数错误（退出码 `2`）。无论使用哪种语言，结论 code、指标名、统计字段名、原因名、参数名与严重度标记均保持英文。 |
| `--output` | `-o` | 将渲染后的报告写入文件而不是标准输出。不能与 `--save_groundtruth_path` 或任何输入文件指向同一文件（包括通过符号链接或硬链接）；`--save_groundtruth_path` 同样如此。写出报告前会对已打开的文件再次检查，因此分析期间被替换的链接、或大小写不敏感文件系统上同一文件的两个名字，会以状态码 `1` 退出，而不会覆盖输入文件或已保存的标准答案。分析期间被重命名到输出文件名上的输入文件同样会被识别（检查时同时比对参数校验时记录的输入文件和当前的输入文件）；保存的标准答案也不会覆盖被重命名到其文件名上的输入文件。 |
| `--quiet` | `-q`（仅旧命令） | 关闭 VSAG 原生日志。 |

`--groundtruth_path`、`--save_groundtruth_path`、`--search_parameter`、`--ef` 与 `--max_queries`
必须与 `--query_path` 一起使用。`--base_path` 同样需要 `--query_path`：不提供查询时该选项
被忽略，并在标准错误上给出警告，因为它只服务于查询分析。
`--missed_recall` 需要与 `--query_path` 一起使用，两个 `--missed_recall_max_*` 选项需要开启
未召回归因（`--missed_recall`，或在 `pyvsag analyze` 中给出查询数据集）。注意 `--max_queries`
限制的是总共分析多少个查询，而 `--missed_recall_max_queries` 限制的是这些被分析的查询中有多少个
会做归因。

### 旧命令

`pyvsag-analyze-index`（也可 `python -m pyvsag.analyze`）保持原有默认值：`-q` 是 `--quiet`，
`-k` 默认 `100`，格式默认 `json`（与 `--output` 无关），未召回归因默认关闭（需 `--missed_recall`
/ `-m`）。它也接受不冲突的新写法：位置参数 `INDEX`、`--query`、`--ef`、`-b`/`--base`、
`-g`/`--gt`、`--save-gt`、`-m`/`--missed`、`--no-missed` 与 `-f`。在已打开的 zsh 会话中安装后
若找不到命令，先执行 `rehash`。

稠密查询数据集统一按 float32 解码，再转换成索引的原生表示，因此 `-qp` 同样适用于 `float16`
与 `bfloat16` 索引。

### 输出

报告格式有 `text`、`json`、`markdown` 与 `html`，默认 `json`，也是工具链应当消费的格式。JSON
报告包含 `index` 信息块、归一化后的 `analysis_meta` 摘要、`reference` 块、规则产生的 `findings`、
原始 `stats`，查询分析时还包含原始 `analysis` 块（其中有 `recall_query`、`time_cost_query` 等
字段）。

渲染后的报告是写入标准输出的**唯一**内容。VSAG 原生日志（包括启动横幅）都走标准错误，因此
`pyvsag analyze index.bin | jq .` 是安全的；`--output` 会把报告写入文件，标准输出保持为空。
加载、读取或分析失败时，向标准错误输出 `<prog>: <message>`（`pyvsag analyze:`，旧命令为
`pyvsag-analyze-index:`）并返回 1，不打印 traceback；参数错误返回 2。

### 报告语言

报告默认以英文输出。指定 `--lang zh`，或在未指定 `--lang` 时设置 `VSAG_REPORT_LANG=zh`，会把
报告标签与结论文本切换为中文：报告标题、各节标题、摘要行、表头、结论的标题/详情/建议、
未召回一节的标签，以及 HTML 的 `lang` 属性。中文 JSON 报告的顶层带有 `"lang": "zh"`；英文
报告不带该键，不含 `"lang"` 的数据按英文处理。

以下内容在任何语言下都保持英文：指标名与统计字段名（`recall_base`、`total_count` 等）、结论
code（`low-recall-base` 等）、未召回原因名（`never_reached`、`evicted_from_candidates` 等）、
参数名（`ef_search`、`max_degree` 等）、严重度标记（`CRITICAL` / `WARNING` / `INFO`）、数字，
以及原生分析器输出的原因字符串（例如 `_analysis.skipped` 中的原因）。因此依赖这些 token 的
脚本不会受报告语言影响。

`--lang` 优先于 `VSAG_REPORT_LANG`；只有未指定该选项时才会读取环境变量。取值不区分大小写
（`EN`、`Zh` 均可）。未指定 `--lang` 时，不受支持的 `VSAG_REPORT_LANG` 取值（`en`、`zh`
以外的任何值）属于参数错误：命令会在标准错误上输出包含 `VSAG_REPORT_LANG` 的提示，并以
状态码 `2` 退出。显式给出合法的 `--lang` 时，无效的环境变量会被忽略且不报错。

`text` 渲染器的英文输出保持纯 ASCII；中文输出直接输出 UTF-8，并按显示宽度换行（CJK 宽字符按
两列计算），因此每行不超过 96 列。JSON 渲染器对中文直接输出 UTF-8 文本，不再使用 `\u` 转义。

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
静态聚类统计、不计算召回率。通用 analyzer 与 `SIMQ` 的查询分析同样不计算召回率，输出耗时
（`time_cost_query`、`result_count`）并把 `reference` 置为 `none`。

### 召回率参照集（`_analysis.reference`）

每个包含 `_analysis` 的输出都带有 `_analysis.reference`，说明召回率参照集的来源：

| 取值 | 含义 |
| --- | --- |
| `exact` | 召回率以真实最近邻为参照：用户提供的真值集、用户提供的原始 base 向量，或索引中无损存储的向量（原始 fp32 / 精排 code） |
| `approximate` | 召回率以索引中量化 code 还原出的近邻为参照，因此结果可能偏乐观 |
| `none` | 未计算召回率，因此没有参照集 |

| 索引 | `reference` |
| --- | --- |
| `HGraph` | 提供 `analyze.groundtruth_path`、提供 `analyze.base_path`，或索引保留了原始 fp32 code 时为 `exact`；真值来自量化 code 时为 `approximate`；空索引或没有任何参照近邻通过 filter 时为 `none` |
| `Pyramid` | 可解码 code 为原始 fp32 时为 `exact`，否则为 `approximate`；未实际计算召回时为 `none`：缺少采样或搜索参数、没有足够大的叶子图可评估（`GetStats`），或所有 query 在其路径范围内都没有参照近邻 |
| `SINDI` | 提供 `analyze.groundtruth_path`、提供 `analyze.base_path`，或由 fp32 rerank 向量生成真值集时为 `exact`；由有损（`fp16`/`dmq8`）rerank 向量生成时为 `approximate`；无法生成 sparse 真值集时为 `none`。`GetStats()` 按同样规则标注 `recall_base` 的参照集 |
| `SIMQ` | 恒为 `none`，因为 SIMQ 不计算召回率；单条查询的查询分析仍输出耗时 |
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

`HGraph::GetStats()` 在单次融合扫描中完成底层图的有向 BFS 连通分量与入度/出度分布统计，按 L2
块大小计算 base 真值集，在重复率筛查中复用首个采样点的精确距离并采用扁平 CSR 结构，同时在单次调用内
缓存量化误差与量化倒置率计算结果。当索引在默认线程池上配置 `build_thread_count > 1` 时，大规模扫描
会复用索引已有线程池并行执行，不改动检索/构建热路径，也不跨调用保留过期缓存。如需复现分阶段耗时与延迟
基准测试，可编译运行 `examples/cpp/hgraph_getstats_benchmark.cpp`。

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
| `IVF` | `quantization_bias_ratio` | 搜索阶段观察到的量化偏差（仅在 `use_reorder_` 启用时输出；未启用或索引为空时该字段为 `skipped_reason`） |
| `IVF` | `quantization_inversion_count_rate` | 搜索阶段量化引起的距离顺序倒置率（仅在 `use_reorder_` 启用时输出；未启用或索引为空时该字段为 `skipped_reason`） |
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
| `save_groundtruth_path` | 与 `groundtruth_path` 相同 | 保存 analyzer 自动生成的真值集；用户提供的真值集不会被覆盖。`HGraph` 至少写入 `topk` 列，不足的行以 id `-1` 补齐，因此同一 `topk` 下可直接作为 `groundtruth_path` 读回；读取时忽略不在索引中的 id（包括补齐用的 `-1`）。若需要补齐而 `-1` 恰好是索引中的有效 label，则不写文件并输出警告 |

`HGraph`（稠密文件）与 `SINDI`（CSR 文件）支持全部三个选项。`Pyramid`、`SIMQ` 与 `IVF` 无法读取
输入文件，会以 `<index> analysis does not use <option>` 的形式在
`_analysis.skipped.<option>` 中记录跳过原因；其余索引使用的通用 analyzer 会对每个被请求的选项
记录 `"generic analyzer does not use analyze input files"`。存在 skipped 选项时 `status` 为
`partial`，若完全无法计算任何指标则为 `not_applicable`。`base_path` 不可读或格式非法时，`HGraph`
与 `SINDI` 的分析都会抛出异常；`groundtruth_path` 不可读或格式非法时，`HGraph` 抛出异常，`SINDI`
则输出警告并跳过召回指标；`save_groundtruth_path` 写入失败时 `SINDI` 仅输出警告。
加载器接受完整 payload 之后的多余字节，但在分配前会拒绝比头部声明更短的文件。若某个选项的取值
不是字符串，会以 `INVALID_ARGUMENT` 报错，而不是被静默忽略。

`HGraph` 的查询分析还会遵循 `SearchRequest::filter_`（需同时设置 `enable_filter_ = true`）：
参照集使用与检索相同的过滤器，因此会遵循 `hgraph.use_extra_info_filter`（此时 filter 检查每个向量的
extra info 而非 label），并排除已删除的向量。无论真值集是自动生成还是用户提供，召回率都以过滤后的
参照集为准。

静态结构和健康度信息（包括度分布、入口点分析与 Pyramid 子索引质量）请查看
`GetStats()` 的 JSON 输出。

### 未召回归因（`analyze.missed_recall`）

未召回归因（missed-recall attribution）只回答一个问题：对于某次检索**没有**返回的每一个参照近邻，
**它为什么被漏掉**。对每个采样查询，analyzer 会开启 search reasoning 重放一次同样的检索，并根据
记录下来的推理证据（是否访问到、在第几跳访问到、以及候选池是如何把它淘汰的）对每条缺失的参照近邻
进行分类。

该能力为可选开启，且仅用于分析：

- 默认关闭。关闭时不会记录任何推理信息，也不会输出 `missed_recall` 键，已有分析结果保持不变。
- 只在 `AnalyzeIndexBySearch` 中运行：普通 `KnnSearch` 的行为、耗时和检索质量都不受影响。
- 仅 `HGraph` 支持。
- 每个被分析的查询都会额外执行两次**单查询**的 HGraph 检索：一次开启 search reasoning 的重放，
  一次用于复现该重放候选池的探测检索（关闭 reorder，并把返回数量提升到候选池宽度）。因此开销大致随
  `max_queries` 线性增长，约为单纯重放的两倍。归因属于抽样诊断，请分析有代表性的查询子集，而不是整个
  业务查询集。

#### 开启归因

`missed_recall` 是搜索参数中 `analyze` 对象内的一个子对象：

```json
{
  "hgraph": { "ef_search": 100 },
  "analyze": {
    "missed_recall": { "enable": true, "max_queries": 100, "max_details": 20 }
  }
}
```

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `enable` | 布尔 | `false` | 是否开启归因。为 `false` 时不执行归因，也不输出 `missed_recall` 键 |
| `max_queries` | 正整数 | `100` | 按查询采样顺序被归因的查询数 |
| `max_details` | 非负整数 | `20` | 输出中 `samples` 条目的总数上限 |

取值类型错误、`max_queries` 非正、`max_details` 为负都会以 `INVALID_ARGUMENT` 报错，并指明
出错的字段。

#### 输出结构

归因结果位于分析 JSON 根节点的 `missed_recall` 键下：

```json
{
  "missed_recall": {
    "reference": { "type": "exact", "source": "groundtruth" },
    "queries_analyzed": 100,
    "expected_total": 1000,
    "missed_total": 87,
    "excluded": { "removed": 12, "filtered_out": 0 },
    "summary": {
      "never_reached":           { "count": 51, "ratio": 0.586 },
      "evicted_from_candidates": { "count": 22, "ratio": 0.253 },
      "lost_in_reorder":         { "count": 9,  "ratio": 0.103 },
      "topk_cut":                { "count": 4,  "ratio": 0.046 },
      "unknown":                 { "count": 1,  "ratio": 0.011 }
    },
    "quantization": {
      "evaluated": false,
      "contributor_count": 0,
      "reason": "the index does not keep lossless precise vectors"
    },
    "samples": [
      {
        "query_index": 3,
        "label": 42,
        "cause": "lost_in_reorder",
        "true_distance": 0.8125,
        "quantized_distance": 0.814,
        "visited": true,
        "visited_at_hop": 2
      }
    ]
  }
}
```

| 字段 | 说明 |
| --- | --- |
| `reference.type` / `reference.source` | 参照近邻的来源：`exact` 或 `approximate`，分别来自 `groundtruth`、`base` 或索引内部存储的向量。与 `_analysis.reference` 一致 |
| `queries_analyzed` | 实际完成归因的查询数 |
| `expected_total` | 被分析的查询所对应的有效参照近邻总数，即这些查询的召回率分母 |
| `missed_total` | 有效参照近邻中未被返回的数量 |
| `excluded.removed` | 参照 id 在索引中不存在或已被删除。不计入未召回 |
| `excluded.filtered_out` | 参照 id 被请求的 filter 过滤。不计入未召回 |
| `summary.<cause>.count` / `.ratio` | 各原因的未召回数量，以及占 `missed_total` 的比例。五个原因键始终存在；`missed_total` 为 `0` 时 `ratio` 为 `0` |
| `quantization` | 量化贡献评估结果，见下文 |
| `samples[]` | 最多 `max_details` 条未召回明细，包含 `query_index`、`label`、`cause`、`true_distance`、`quantized_distance`、`visited` 与 `visited_at_hop`。`true_distance` 取自参考结果；当 `reference.type` 为 `approximate` 时只知道量化距离，该字段省略。仅当 `quantization.evaluated` 为 `true` 时，每条明细才额外带有 `quantization_contributor` |

#### 未召回原因

| 原因 | 含义 | 常见调优动作 |
| --- | --- | --- |
| `never_reached` | 底层图检索始终没有访问到该近邻 | 调大 `ef_search`；检查图连通性（`connect_components`、`maximal_component_size`、`proximity_recall_neighbor`）与入口点质量 |
| `evicted_from_candidates` | 该近邻被访问到过，但不在最终候选池中：它被挤出候选池，或因为候选池已满而未被接收 | 调大 `ef_search`，扩大候选池 |
| `lost_in_reorder` | 该近邻在最终候选池中，但重排把它排出了最终结果 | 扩大重排候选池（reorder 的候选数量），或在精确阶段使用更精确的编码 |
| `topk_cut` | 该近邻在最终候选池中，且没有执行重排，但检索编码把它排在结果截断线之外 | 开启 reorder，或为检索编码使用更精细的量化器 |
| `unknown` | 缺少可解释该次遗漏的证据：reasoning 报告不可用、该检索路径不记录事件，或探测检索没有复现出重放时的候选池 | 查看对应的 `samples` 明细与原始 reasoning 日志 |

归因依据的是底层检索的**最终候选池**，而不是淘汰标记：检索也可能在未记录淘汰的情况下丢弃候选——
距离打不过已满候选池的近邻根本不会被接收，重排阶段也会丢弃未能进入其有界堆的候选。因此 analyzer
会为每个被归因的查询额外执行一次单查询检索：参数、filter 与距离阈值都与重放一致，但关闭 reorder，
并把返回数量提升到该重放的底层候选池宽度（被分析检索的 `max(ef_search, topk)`）。关闭 reorder 后，
这次检索返回的正是被分析检索所使用的重排前候选池：缺失的近邻不在池中即归因为
`evicted_from_candidates`，在池中则归因为 `lost_in_reorder` 或 `topk_cut`。若重放返回的标签并非
全部落在该候选池内，该查询的遗漏一律归因为 `unknown`。对于探测检索无法复现候选池的路径，同样归因为
`unknown`：融合 RaBitQ 布局、并行检索、支持重复标签的索引、共轭图、距离阈值、距离提前终止，以及
MCI、hybrid 与暴力检索路径。

只有真实存在、未被删除且被请求 filter 接受的参照近邻才可能计入未召回。被删除（`removed`）与被
过滤（`filtered_out`）的目标记录在 `excluded` 中，不计入 `expected_total`、`missed_total`，也不
计入任何原因桶。`excluded` 在参照结果被截断到 `topk` 之前统计，因此各原因桶描述的是检索本来
应当返回、但实际漏掉的参照近邻。

#### 量化贡献

`quantization` 说明量化导致的排序误差能否解释这些未召回：

- 仅当召回参照集为 `exact`，**且**索引把无损的精确向量与检索编码分开保存（例如开启 reorder）时
  才会评估。此时 `evaluated` 为 `true`，每条 `samples` 明细都带有 `quantization_contributor` 标记。
- 否则 `evaluated` 为 `false`，`contributor_count` 为 `0`，并在 `reason` 中说明原因，例如参照集为
  approximate，或索引没有保存无损的精确向量。此时 `samples` 中不出现 `quantization_contributor`。
- 量化**永远不会**作为首要原因上报。五个原因桶始终给出近邻丢失的结构性原因；量化标记只用于标注
  那些排序误差可能同时解释的遗漏。
- 不会推断"不可达"。未被访问到的近邻只会被上报为 `never_reached`，analyzer 不会断言它无法被检索到。

#### 其他索引的行为

未召回归因仅由 `HGraph` 实现。在其它索引上请求该选项时，会在 `_analysis.skipped.missed_recall`
中写入原因 `"missed-recall attribution is only implemented for HGraph"`，其余指标仍照常计算，不受
影响。

#### 从 Python 使用（`Index.analyze`）

`pyvsag` 把同一选项暴露为 `Index.analyze` 的 `missed_recall` 关键字参数，因此不必再把归因写在
搜索参数的 JSON 里：

```python
report = index.analyze(
    queries, 10, {"hgraph": {"ef_search": 100}},
    groundtruth=ground_truth,
    missed_recall=True,
)
print(report["missed_recall"]["summary"])
```

- `missed_recall=True` 以默认值开启归因（`max_queries=100`、`max_details=20`）；默认的 `None`
  （或 `False`）表示关闭。
- 传入字典可限制规模，例如 `missed_recall={"max_queries": 50, "max_details": 10}`。只接受
  `enable`、`max_queries` 与 `max_details` 三个键：出现未知键抛出 `ValueError`，取值类型错误抛出
  `TypeError`，计数越界（`max_queries < 1`、`max_details < 0`）抛出 `ValueError`。
- 同时传入 `missed_recall` 与已经包含 `analyze.missed_recall` 的 `parameters` 会抛出
  `ValueError`。
- 结果字典在根节点增加上文所述的 `missed_recall` 键。

完整的 Python 诊断能力见 [pyvsag](../guide/pyvsag.md#诊断)。

#### 从命令行使用

`pyvsag analyze` 把同一选项拆成若干命令行参数；给出查询数据集时默认就会归因，旧命令中才需要用 `-m`
显式开启：

```bash
pyvsag analyze index.bin -q query.bin -g gt.bin \
    --missed_recall_max_details 10 -o report.md
```

| 参数 | 说明 |
| --- | --- |
| `--missed_recall` / `-m` | 执行归因，并在报告中增加**未召回**一节。需要 `--query_path`。在 `pyvsag analyze` 中给出查询数据集时默认开启；旧命令中默认关闭。 |
| `--no-missed` | 关闭归因（`pyvsag analyze`）。不能与 `--missed_recall_max_*` 同时使用。 |
| `--missed_recall_max_queries N` | 在被分析的查询中最多归因 `N` 个（正整数，默认 `100`）。需要开启未召回归因（`--missed_recall`，或带查询的 `pyvsag analyze`）。 |
| `--missed_recall_max_details M` | 报告中最多保留 `M` 条未召回明细（非负整数，默认 `20`）。需要开启未召回归因（`--missed_recall`，或带查询的 `pyvsag analyze`）。 |

中划线写法（`--missed-recall`、`--missed-recall-max-queries`、`--missed-recall-max-details`）
等价。`--max_queries` 仍然限制总共分析多少个查询，而 `--missed_recall_max_queries` 限制这些查询中
有多少个会做归因——后者才是真正的开销旋钮，因为每个被归因的查询都会额外重放一次单查询检索。

#### 在诊断报告中

只要执行了归因，每种渲染格式（`text`、`json`、`markdown`、`html`）都会包含**未召回**
（Missed recall）一节：

- 参照集信息——`exact` 或 `approximate`，参照集为近似结果时给出警告；
- 总量 `queries_analyzed`、`expected_total`、`missed_total`，以及 `excluded` 中的
  `removed` / `filtered_out` 计数；
- 按占 `missed_total` 比例排序的五种未召回原因；
- 量化评估结果——是否评估、能解释多少条未召回，未评估时给出原因；
- 最多 `max_details` 条未召回明细表。

JSON 报告在 `missed_recall` 键下给出同样的数据。若使用 `build_report` 手工组装报告，请通过它的
`missed_recall` 参数传入该数据块；命令行工具会自动填入。

健康检查会在某一种原因占主导时追加一条 `missed-recall-<cause>` finding：该原因占 `missed_total`
的比例需达到 `missed_recall_dominant_share`，且观测到的未召回总数不少于
`missed_recall_min_misses`。每条规则的条件与建议见下文「诊断报告」中的规则表。参照集为近似结果
时严重度下调一档，并在详情中补充说明。

建议与各原因的含义一致：`quantization.evaluated` 只有在 HGraph 已保留无损精确副本并开启重排时才
为 `true`，因此 `evicted_from_candidates` 的建议不会要求开启 reorder——只有在分析器标记了量化贡献
时，才会补充「改用更精细的检索编码」。`topk_cut` 恰好相反：只有在没有重排阶段时才会被归因，所以
其建议是加一个精确重排阶段或改用更精细的检索编码；但当 `quantization.reason` 为
`the search codes are lossless` 时，这些未召回是截断线附近的真实近似平局，建议改为提高 `topk`。

## `analyze_index` 工具（已废弃）

> **已废弃：** C++ 可执行文件 `analyze_index` 已废弃，将在后续版本中移除。请改用 pip 安装的
> `pyvsag-analyze-index` 命令（`pip install pyvsag && pyvsag-analyze-index --help`）。
> `pyvsag-analyze-index` 仅支持 HGraph 索引；在移除之前，其它索引类型仍可使用（已废弃的）C++
> `analyze_index` 工具。对 HGraph 索引，它读取同样的索引文件、套用同样的分析器，并能额外生成
> 诊断报告。本节后续内容仅用于说明旧参数及其迁移方式。

`analyze_index` 是上述分析接口的命令行封装。它从磁盘加载一个已序列化的 VSAG 索引，
打印元数据与 `GetStats()` 结果，并可选地针对查询文件运行 `AnalyzeIndexBySearch`。

### 迁移到 `pyvsag-analyze-index`

pip CLI 仅支持 HGraph 索引；在移除之前，其它索引类型仍可使用（已废弃的）C++ 工具。对 HGraph
索引，pip CLI 接受与 C++ 工具相同的选项名，因此绝大多数命令只需替换可执行文件：

```bash
# 旧写法
./build-release/tools/analyze_index/analyze_index \
    --index_path my_index.hgraph --query_path q.bin --topk 50

# 新写法
pyvsag-analyze-index -i my_index.hgraph --query_path q.bin --topk 50 --format json
```

| `analyze_index` | `pyvsag-analyze-index` | 说明 |
| --- | --- | --- |
| `--index_path` / `-i` | `--index_path` / `-i` | 含义相同；pip CLI 还接受所有下划线选项的中划线写法。 |
| `--build_parameter` / `-bp` | `--build_parameter` / `-bp` | 含义相同；仅当文件 footer 未记录足够元信息时才需要提供。 |
| `--query_path` / `-qp` | `--query_path` / `-qp` | 含义相同；不提供时只做静态分析。 |
| `--query_data_type` | `--query_data_type` | pip CLI 支持 `auto`、`dense`、`npy`、`fvecs`、`bvecs`、`ivecs`，并默认自动识别布局（`auto`）。C++ 的 `sparse` 取值没有对应项：pip CLI 只读取稠密查询数据集。 |
| `--base_path` | `--base_path` | 查询分析的底库数据集（用于生成真值）；需要 `--query_path`，否则会被忽略并在 stderr 给出警告。 |
| `--groundtruth_path` | `--groundtruth_path` | 含义相同；pip CLI 会随 `--max_queries` 一起截断。 |
| `--save_groundtruth_path` | `--save_groundtruth_path` | 含义相同。 |
| `--search_parameter` / `-sp` | `--search_parameter` / `-sp` | 含义相同。 |
| `--topk` / `-k` | `--topk` / `-k` | 两者默认值均为 `100`。 |
| — | `--max_queries` | pip CLI 新增：仅分析前 N 个查询。 |
| — | `--format`、`--output`、`--quiet` | pip CLI 新增：报告格式（默认 `json`，另有 `text`、`markdown`、`html`）、报告写入文件、关闭原生日志。 |

C++ 工具会向标准输出打印日志行，其中包含索引元数据、`GetStats()` JSON，以及在提供 `--query_path` 时的
`Search Analyze: { ... }` JSON。`pyvsag-analyze-index` 改为输出一份结构化报告：使用 `--format json`
（默认值），即可从其 `stats` 与 `analysis` 字段读取 `GetStats()` 与 `AnalyzeIndexBySearch`
产生的原始 JSON。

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
| `--query_data_type` | | 否 | 查询数据类型：`auto`、`dense` 或 `sparse`。`auto` 会对 SINDI、SINDI_V2 以及以 `dtype: sparse` 构建的索引使用 sparse 加载。目前尚不支持对 float16/bfloat16 取值的 SINDI/SINDI_V2 索引做查询分析，工具会直接报错，而不是给出错误的分数。 |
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

本版本写出的索引文件会记录重新打开索引所需的全部 metadata——维度、度量方式、数据类型（包括稀疏
索引的 float32/float16/bfloat16 取值）、extra_info 大小以及索引参数，因此 `analyze_index` 可以在
**不提供** `--build_parameter` 的情况下重新打开 HGraph、IVF、Pyramid、SINDI、SINDI_V2 与
BruteForce/WARP 文件。工具会使用文件中保存的参数形式（索引内部参数）重建索引，因此不再需要额外的
覆盖参数。原本存放在内存之外的存储（例如带文件路径的 `buffer_io` 或 `mmap_io`）会在内存中重新打开，
因此工具不会打开或覆盖写出该索引的进程所使用的后端文件。

metadata 不完整的文件在没有提供 `--build_parameter` 时会被拒绝加载，因为猜测可能静默加载出错误的
数据。这包括：由更早版本写出、footer 只内嵌 `index_param`（不记录维度、度量方式、数据类型或
extra-info 宽度）的文件；在记录数据类型之前写出的 SINDI/SINDI_V2 文件（其取值可能是
float16/bfloat16）；以及带 extra info 的 SINDI 文件（SINDI 不序列化 extra-info 数据块）。此时请传入
创建该索引时使用的构建参数，工具会像以前一样通过 `--build_parameter` 加载。

加载时还会打印写入该文件的 VSAG 版本（`index vsag version`），该值来自 footer 中的 `_version`
记录；由更早版本写入的文件不包含该记录，此时打印 `unknown`。

## 诊断报告（`pyvsag.analyze`）

上述分析接口返回的是原始 JSON。`pyvsag.analyze` 把这份 JSON 整理成一份自包含、可直接评审的
诊断报告：归一化后的 `_analysis` 摘要、原始输入，以及由固定规则集产生的诊断结论（finding）。
规则集通过 `RULES_VERSION`（可从 `pyvsag.analyze` 导入）进行版本管理，目前为
`RULES_VERSION = 2`；每当新增、删除规则，调整规则适用的索引类型，或修改某个默认阈值时，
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
    lang="en",                                # 可选："en"（默认）或 "zh"
)

print(render_report(report, "text"))          # text | markdown | html | json
```

- `stats` 与 `analysis` 分别是 `Index::GetStats()` 与 `Index::AnalyzeIndexBySearch` 返回的字典
  （或 JSON 字符串）。统计字典内嵌的 `_analysis` 块会先被采用，再由分析字典的 `_analysis` 覆盖，
  因此仅传入 `build_report(stats=stats)` 时，索引专属规则同样会生效。
- `index` 用于补充摘要行（索引名、维度、数据类型、距离度量、元素数量、VSAG 版本），并且在
  没有任何 `_analysis.index_type` 时作为索引类型的最后兜底来源。
- `missed_recall` 是描述漏召邻居的可选数据块。报告的参考类型优先取其 `reference.type`，其次取
  分析器记录的 `_analysis.reference`（`exact`、`approximate` 或 `none`），并决定
  `approximate-reference` 规则是否触发；该数据块会被渲染为每种格式中的**未召回**
  （Missed recall）一节，详见上文「未召回归因」。
- `stats`、`analysis`、`missed_recall` 与 `index` 也可以是 JSON 文本；不是 JSON 对象的文本会抛出
  `ValueError`。
- `lang` 选择报告语言：`"en"`（默认）或 `"zh"`（去除首尾空白后不区分大小写），其他取值抛出
  `ValueError`。它决定渲染器的固定标签（标题、摘要行、表头）以及结论的标题、详情与建议。
  语言在构建报告时就已确定，因为结论文本在构建时生成：`report.lang` 会记录它，
  `render_report(report, fmt, lang=...)` 接受一个可选的 `lang`，但必须与 `report.lang` 一致——
  要求其他语言会抛出 `ValueError`，此时应使用 `build_report(..., lang=...)` 重新构建报告。
  无论使用哪种语言，指标名、统计字段名、结论 code、未召回原因名、参数名、严重度标记
  （`CRITICAL` / `WARNING` / `INFO`）、数字以及原生原因字符串都保持英文，因此依赖这些 token
  的脚本不受报告语言影响。`Report.to_dict()` 仅在非英文报告中包含 `"lang"`；不含 `"lang"` 的
  数据按英文读回。命令行以 `--lang` / `VSAG_REPORT_LANG` 提供同样的选择。
- `render_report(report, fmt)` 支持四种格式名：

| 格式 | 说明 |
| --- | --- |
| `text` | 面向终端与日志的纯文本报告。英文输出为 ASCII，中文输出为 UTF-8；按显示宽度换行，每行不超过 96 列（CJK 宽字符按两列计）。 |
| `markdown` | Markdown 表格，适合 PR 评论与 wiki 页面。 |
| `html` | 内联 CSS 的单文件 HTML 文档，不依赖任何外部资源；`<html lang>` 属性标明报告语言。 |
| `json` | `Report.to_dict()` 的结构化 JSON 表示（中文输出真实 UTF-8 文本，英文保持 ASCII 转义）。 |

渲染结果是确定性的：不读取系统时间、不使用随机顺序、不输出绝对路径，因此同一输入两次渲染
的结果逐字节一致。除 `render_report` 外，模块还提供 `Report.to_dict()` / `Report.from_dict()`
（JSON 往返）、`report.findings`、`report.sorted_findings()`（先按严重度、再按 code 排序）以及
`report.summary_counts()`。

### 规则

所有检查都注册在规则集 `pyvsag.analyze.rules.RULES` 中。规则是防御式的：指标缺失、非数值或
非有限值时，规则只是不触发，绝不会抛出异常。规则面向 HGraph 索引：索引专属规则只适用于
`hgraph`，通用规则读取 HGraph 输出的指标字段。

| Code | 适用索引 | 检查内容 | 读取的统计字段 | 默认阈值 | 严重度 | 建议摘要 |
| --- | --- | --- | --- | --- | --- | --- |
| `empty-index` | 全部 | 索引中没有任何可度量的元素，无法评估任何指标 | `total_count`；缺失时，存在任一已知指标字段或搜索分析中的数值指标，即视为非空 | — | info | 先构建索引，再进行诊断。 |
| `hgraph-components` | `hgraph` | 近邻图被拆分为多个连通分量，或最大分量未覆盖全部可达槽位 | `connect_components`、`maximal_component_size`、`total_count`、`deleted_count`、`duplicate_ratio` | `min_max_component_ratio` = 0.99 | warning | 重建索引，或提高 `max_degree` 以保持图连通。 |
| `isolated-nodes` | `hgraph` | 出度为 0 的节点过多 | `out_degree_distribution`、`total_count` | `isolated_degree_ratio_warning` = 0.05 | warning | 重建索引，并检查图度数与数据插入顺序。 |
| `low-average-degree` | `hgraph` | 节点平均度过低 | `average_degree` | `average_degree_warning` = 4.0 | warning | 提高 `max_degree`（或 `base_degree`）后重建。 |
| `low-recall-base` | 全部 | 基于 base 数据测得的召回率过低 | `recall_base`（stats） | `low_recall_warning` = 0.90，`low_recall_critical` = 0.70 | 低于 0.70 为 critical，否则至多 0.90 为 warning | 提高 `ef_search` 或图度数，并检查索引的量化参数。 |
| `low-recall-query` | 全部 | 基于查询样本测得的召回率过低 | `recall_query`（stats 或 analysis） | `low_recall_warning` = 0.90 | warning | 提高 `ef_search`，或增加参与分析的查询数量。 |
| `quantization-bias` | 全部 | 量化距离相对精确距离的偏移过大 | `quantization_bias_ratio`（stats）、`quantization_bias_ratio_query`（analysis） | `quantization_bias_warning` = 0.10 | warning | 开启 reorder，或改用更精细的量化（如 `sq8`/`fp32`）。 |
| `quantization-inversion` | 全部 | 量化导致邻居对的排序反转 | `quantization_inversion_count_rate`（stats）、`quantization_inversion_count_rate_query`（analysis） | `quantization_inversion_warning` = 0.05 | warning | 开启 reorder，或改用更精细的量化。 |
| `deleted-ratio` | 全部 | 索引中残留的已删除槽位过多 | `deleted_count`、`total_count`（缺少 `total_count` 时不触发） | `deleted_ratio_warning` = 0.20 | warning | 重建索引或执行压缩（compaction）。 |
| `duplicate-ratio` | `hgraph` | 重复向量过多 | `duplicate_ratio` | `duplicate_ratio_info` = 0.10 | info | 若重复并非有意为之，请对 base 数据去重。 |
| `skipped-analysis:<key>` | 全部 | `_analysis.skipped` 中每一项对应一条结论 | `_analysis.skipped` | — | info | 补全 `<key>` 所需的输入后重新运行分析。 |
| `approximate-reference` | 全部 | 召回率是对近似参考结果而非精确真值测得的 | `missed_recall.reference.type`，否则取 `_analysis.reference` | — | info | 提供基于暴力检索的真值集。 |
| `missed-recall-never-reached` | `hgraph` | 绝大多数未召回的参照近邻在图检索中从未被访问到 | `missed_recall.summary.never_reached`、`missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30，`missed_recall_min_misses` = 10 | warning | 提高 `ef_search`；检查图连通性与入口点，或用更大的 `max_degree` 重建索引。 |
| `missed-recall-evicted-from-candidates` | `hgraph` | 绝大多数未召回近邻被访问过，但未被 `ef_search` 规模的候选池保留 | `missed_recall.summary.evicted_from_candidates`、`missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30，`missed_recall_min_misses` = 10 | warning | 提高 `ef_search`；量化确有贡献时改用更精细的检索编码（`sq8`，或以 `fp32` 作为 `base_quantization_type`）——不要建议开启 reorder，该模式本就已开启重排。 |
| `missed-recall-lost-in-reorder` | `hgraph` | 绝大多数未召回近邻进入了重排阶段，但被排出了 top-k | `missed_recall.summary.lost_in_reorder`、`missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30，`missed_recall_min_misses` = 10 | warning | 扩大重排候选池（提高重排候选数或 `ef_search`），或使用更精确的重排编码（以 `fp32` 作为 `precise_quantization_type`）。 |
| `missed-recall-topk-cut` | `hgraph` | 绝大多数未召回近邻进入了候选池，但按检索距离只排在 top-k 之外，且没有重排阶段重新排序 | `missed_recall.summary.topk_cut`、`missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30，`missed_recall_min_misses` = 10 | warning | 开启精确重排（`use_reorder` 配更精细的 `precise_quantization_type`）或改用更精细的检索编码；当 `quantization.reason` 为 `the search codes are lossless` 时，这些未召回是真实的近似平局，建议提高 `topk`。 |
| `missed-recall-unknown` | `hgraph` | 绝大多数未召回近邻没有记录到可解释的证据 | `missed_recall.summary.unknown`、`missed_recall.missed_total` | `missed_recall_dominant_share` = 0.30，`missed_recall_min_misses` = 10 | info | 查看对应的 `missed_recall.samples`；部分检索路径无法完整归因。 |

说明：

- `low-recall-base` 在规则集中声明为 `critical`；当
  `low_recall_critical <= recall_base < low_recall_warning` 时实际以 `warning` 上报。
- `全部` 表示所有会输出对应字段的索引类型；若某个索引不输出规则所读取的字段，该规则对它保持静默。
  规则面向 HGraph 索引，即 pyvsag 诊断工具唯一支持的索引类型。
- 分析器放入 `_analysis.skipped` 的步骤会以“未评估”（not evaluated）的形式呈现：text、Markdown
  与 HTML 渲染器都会把它们列在标题为 **Not evaluated**（`lang="zh"` 时为 **未评估**）的区块中，
  同时每条都会产生一条 `skipped-analysis:<key>` 的 `info` 结论。报告不会臆测分析器已明确跳过的
  指标。`lang="zh"` 时结论的标题、详情与建议会被翻译，而 code、严重度与 `evidence` 取值保持不变。
- `missed-recall-*` 规则读取的是 `missed_recall` 数据块而不是统计字段。某种原因占 `missed_total`
  的比例达到 `missed_recall_dominant_share`，且观测到的未召回总数不少于
  `missed_recall_min_misses` 时，才会为该原因产生一条结论，因此样本过小时保持静默。参照集为
  `approximate` 时严重度下调一档（`warning` → `info`），并在详情中说明这些比例是相对近似参考
  结果计算的。
- `missed-recall-evicted-from-candidates` 只有在 `missed_recall.quantization.evaluated` 为
  `true` 且 `contributor_count` 大于 0 时才补充「改用更精细的检索编码」；它不会建议开启 reorder，
  因为该已评估模式本就已开启重排。`missed-recall-topk-cut` 没有量化贡献分支（两者不可能同时
  出现）：其建议是加一个精确重排阶段；当 `quantization.reason` 为
  `the search codes are lossless` 时，则建议提高 `topk`，因为这些未召回是截断线附近的真实近似平局。

### 阈值

`build_report(thresholds=...)` 既接受“阈值名 -> 取值”的映射，也接受已经构造好的 `Thresholds`
实例；映射可以只覆盖部分阈值名。

| 阈值 | 默认值 | 使用该阈值的规则 |
| --- | --- | --- |
| `low_recall_warning` | 0.90 | `low-recall-base`、`low-recall-query` |
| `low_recall_critical` | 0.70 | `low-recall-base`（切换严重度） |
| `quantization_bias_warning` | 0.10 | `quantization-bias` |
| `quantization_inversion_warning` | 0.05 | `quantization-inversion` |
| `deleted_ratio_warning` | 0.20 | `deleted-ratio` |
| `duplicate_ratio_info` | 0.10 | `duplicate-ratio` |
| `average_degree_warning` | 4.0 | `low-average-degree` |
| `isolated_degree_ratio_warning` | 0.05 | `isolated-nodes` |
| `min_max_component_ratio` | 0.99 | `hgraph-components` |
| `missed_recall_dominant_share` | 0.30 | `missed-recall-*` |
| `missed_recall_min_misses` | 10 | `missed-recall-*` |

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
