<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp, python, c
-->

# 在线调优与索引诊断

索引完成构建或上线服务后，VSAG 提供原地重编码在线调优（`Index::Tune`）、静态与查询驱动的索引健康度诊断（`pyvsag analyze` 与 `AnalyzeIndexBySearch`）、单次查询未召回归因（`Dataset::GetReasoning`）、逐查询执行统计（`Dataset::GetSearchMetrics` 与 `GetStatistics`）以及只读运行时自省接口。借助这些能力，无需从头重建图拓扑，即可定位召回率回退、延迟抖动与内存占用问题。

| 速览项 | 说明 |
| --- | --- |
| 层级 / 状态 | Tier 2 — 运维调优与线上诊断专项指南 |
| 语言支持 | C++17+、Python 3.10+（`pyvsag` API 与 `pyvsag analyze` CLI）以及 [C API](../guide/c_api.md) |
| 公开头文件 | `include/vsag/index.h`、`include/vsag/dataset.h`、`include/vsag/search_metrics.h`、`include/vsag/search_request.h`、`include/vsag/index_features.h`、`include/vsag/index_detail_info.h`、`include/vsag/vsag_c_api.h` |
| 相关文档 | [索引与量化选型指南](selection_guide.md)、[自动调优与性能评估](autotune_and_eval.md)、[生产运行时与内核集成](runtime_integration.md) |

## 诊断与调优工具选型

| 能力模块 | 主要入口 | 适用索引范围 | 适用场景 |
| --- | --- | --- | --- |
| [在线调优](#在线调优) | C++ `Index::Tune(params, disable_future_tuning)`、HGraph `"use_elp_optimizer"` | 仅 `hgraph` | 不重建图结构原地切换 HGraph 量化与重排编码，或自动搜索硬件预取步长。 |
| [索引诊断](#索引诊断) | `pyvsag analyze`（`pyvsag-analyze-index`）、Python `Index.get_stats()` / `Index.analyze()`、C++ `GetStats()` / `AnalyzeIndexBySearch()` | Python 与 CLI：仅 `hgraph`；C++ 与 C API：全部工厂索引 | 对已有索引快照体检图连通性、量化失真、抽样查询召回率以及聚合未召回原因分布。 |
| [搜索归因分析](#搜索归因分析) | C++ `SearchRequest::expected_labels_` + `SearchWithRequest()` -> `Dataset::GetReasoning()` | `hgraph`、`ivf`、`sindi_v2`、`sindi`、`pyramid`、`brute_force`、`warp` | 逐条排查单次查询漏召指定真值 ID 的具体环节（未访问、过滤剔除、量化误差或候选淘汰）。 |
| [查询统计信息](#查询统计信息) | C++ `Dataset::GetSearchMetrics()` / `GetStatistics()`、Python `*_with_statistics()`、C `vsag_search_result_statistics()` | 类型化快照：`brute_force`；JSON 计数：全部索引 | 线上采集单次查询的距离计算次数、图遍历跳数、磁盘 I/O 耗时、超时状态与早停计数。 |
| [索引自省](#索引自省) | C++ `GetNumElements()`、`GetMemoryUsage*()`、`EstimateMemory()`、`CheckFeature()`、`GetDataByIds()`、`GetExtraInfoByIds()`、`GetIndexDetailInfos()` | 按索引能力标志决定（`CheckFeature`） | 运行期只读查询元素规模、组件级内存明细、能力支持标志、已存向量/附加信息及 ID 映射表。 |

若需在上线前离线扫描构建与查询参数空间，请先阅读[自动调优与性能评估](autotune_and_eval.md)。

<a id="在线调优"></a>

## 在线调优（Index::Tune）

[HGraph](../indexes/hgraph.md) 提供两项无需重新构图的运行期优化机制：

- **原地重编码量化与重排（`Index::Tune`）**：在已构建的 HGraph 上重新训练并编码 `base_quantization_type`、`use_reorder`、`precise_quantization_type` 与 `reorder_source`（参见 `examples/cpp/318_feature_tune.cpp`），并在独占锁下原子替换底层编码存储，并发只读查询不会读到中间态。结合真实业务流量样本（通过 `KnnSearch` 或 `AnalyzeIndexBySearch` 评测），可在同一张图拓扑上对比不同量化方案的召回率与延迟。
- **硬件预取步长自动寻优（`"use_elp_optimizer": true`）**：即历史文献中的 ELP Optimizer。在 HGraph 的 `index_param` 中开启 `"use_elp_optimizer": true` 后，`Build()` 结束以及 `Deserialize` / `Index::Load` 加载完成时会自动执行内部探测查询，针对宿主 CPU 寻优编码预取步长（`prefetch_stride_code`）。

### 前置条件、参数冻结与持久化契约

- **必须保留完整无损向量源**：只有当索引持有覆盖全部有效内部 ID 的无损向量源（创建时开启 `"store_raw_vector": true`，或现有基础/精排编码本身为 `"fp32"`）时，`Index::Tune` 才能重建编码。
- **使用 `disable_future_tuning` 冻结配置**：第二个参数 `disable_future_tuning` 默认为 `false`，保留原始向量以便多次调优对比。确认最终上线配置后传入 `disable_future_tuning = true`，索引会清除 `vsag::SUPPORT_TUNE` 标志并释放独立的原始向量副本（目标量化器自身依赖原始向量时除外），回收内存。
- **序列化持久化**：调优后的量化与重排配置会随索引元数据写入 `Serialize` / `Deserialize` 及 `SerializeStreaming` / `Index::Load`。若使用 `Deserialize` 恢复到预先构造的空 `Index`，请向 `Factory::CreateIndex` 传入调优后的构建参数。
- **存在未完成 `Add` 槽位时禁止 `Tune` 与 `Merge`**：若此前某次 `Add()` 中途失败，导致已预留的内部 ID 缺少完整的原始或 FP32 向量写入，`Tune()` 会直接返回 `false` 且不修改索引，`Merge()` 则以 `INVALID_ARGUMENT` 拒绝合入。未完成槽位标记会跨序列化保留，后续成功的 `Add()` 也不会回填缺失槽位；遇到此类不完整索引，请先基于完整原始数据重新构建，再执行调优或合并。
- **不支持的状态**：调用 `SetImmutable()` 或 `disable_future_tuning = true` 之后再次调用 `Tune()` 会返回 `false`；非 HGraph 索引以及开启 `rabitq_fused_datacell` 的融合 HGraph 则返回 `UNSUPPORTED_INDEX_OPERATION`。

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

int main() {
    vsag::init();
    constexpr int64_t kRows = 256, kDim = 32;
    const char* kPath = "/tmp/vsag_doc_tuned_hgraph_zh.index";
    std::vector<int64_t> ids(kRows);
    std::vector<float> vecs(kRows * kDim, 0.2F);
    for (int64_t i = 0; i < kRows; ++i) { ids[i] = i; vecs[i * kDim] = static_cast<float>(i) * 0.01F; }

    const char* initial_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"max_degree": 16, "ef_construction": 100, "store_raw_vector": true,
                        "use_elp_optimizer": true, "base_quantization_type": "sq4"}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", initial_params).value();
    auto base = vsag::Dataset::Make();
    base->NumElements(kRows)->Dim(kDim)->Ids(ids.data())->Float32Vectors(vecs.data())->Owner(false);
    if (!index->Build(base)) return 1;

    // 原地重编码为 sq8 + fp16 重排，并冻结调优开关以释放独立原始向量缓冲。
    const char* tuned_params = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 32,
        "index_param": {"max_degree": 16, "ef_construction": 100, "base_quantization_type": "sq8",
                        "use_reorder": true, "precise_quantization_type": "fp16"}
    })";
    auto tuned = index->Tune(tuned_params, /*disable_future_tuning=*/true);
    if (!tuned || !tuned.value()) return 1;

    { std::ofstream out(kPath, std::ios::binary); if (!index->Serialize(out)) return 1; }
    auto restored = vsag::Factory::CreateIndex("hgraph", tuned_params).value();
    { std::ifstream in(kPath, std::ios::binary); if (!restored->Deserialize(in)) return 1; }
    std::remove(kPath);
    return restored->GetNumElements() == kRows ? 0 : 1;
}
```

<a id="索引诊断"></a>

## 索引诊断（pyvsag-analyze-index）

索引诊断在不重建索引的前提下对已构建或已落盘索引做健康度检查，将静态结构分析（`GetStats`）与基于查询样本的召回率、耗时、量化失真及未召回归因（`AnalyzeIndexBySearch`）结合起来。

<a id="command-line-pip"></a>

### HGraph 命令行工作流（pyvsag analyze）

安装 `pyvsag` 后即可使用 `pyvsag analyze`（等价于 `python -m pyvsag analyze`）以及兼容旧默认值的 `pyvsag-analyze-index`（`python -m pyvsag.analyze`）。这两个命令**仅支持 footer 格式序列化的 HGraph 索引**：其他索引类型在加载前即以退出码 `1` 拒绝；若 HGraph 将 `store_raw_vector` 配置为文件存储（`buffer_io` 或 `mmap_io`）且同时使用 `fp32` 基础或精排编码，因内存别名布局与文件不一致，同样不支持加载分析。

```bash
pip install pyvsag

# 静态图结构与量化健康度体检（管道标准输出默认 JSON；终端默认纯文本）
pyvsag analyze hgraph.index > report.json

# 查询质量分析：基于原始底库计算精确真值，默认开启未召回归因，输出 Markdown 报告
pyvsag analyze hgraph.index -q queries.fvecs -b base.bin --ef 200 -k 10 -o report.md

# 首次运行生成并保存真值文件，后续复用真值并输出中文 HTML 报告
pyvsag analyze hgraph.index -q queries.bin -b base.bin -k 10 --save-gt gt.bin > /dev/null
pyvsag analyze hgraph.index -q queries.bin -g gt.bin -k 10 --lang zh -o report.html
```

VSAG 原生日志全部重定向至 `stderr`，因此可直接将 `stdout` 管道传给 `jq`。运行期错误返回退出码 `1`；命令行参数错误或 `VSAG_REPORT_LANG` 取值非法返回退出码 `2`。

| 选项 | 别名 | 作用说明 |
| --- | --- | --- |
| `INDEX` / `--index-path` | `-i`、`--index_path` | 待分析 HGraph 索引文件路径（位置参数 `INDEX` 与 `-i` 二选一）。 |
| `--build-parameter` | `-bp`、`--build_parameter` | 为 footer 元数据不完整的旧索引补充构建 JSON（其中的磁盘 I/O 路径会被忽略）。 |
| `--query-path` | `-q`*、`-qp`、`--query` | 稠密查询集路径；省略时仅执行静态分析。（*在旧命令 `pyvsag-analyze-index` 中 `-q` 表示 `--quiet`。） |
| `--query-data-type` | `--query_data_type` | `auto`（默认自动识别）、`dense`（`uint32 rows, uint32 dim, values...`）、`npy`、`fvecs`、`bvecs` 或 `ivecs`。`binary` 索引读取 `npy` 或 `bvecs`，每行为 `ceil(dim / 8)` 个打包字节。 |
| `--base-path` | `-b`、`--base` | 用于计算精确真值的原始 `float32` 底库文件（需配合 `--query-path`）。`binary` 索引会跳过该文件，其编码本身就能给出精确参照。 |
| `--groundtruth-path` | `-g`、`--gt`、`--groundtruth` | 复用已有 `.dev.gt` 真值文件（`uint32 rows, uint32 k, int32 ids, float32 distances`），随 `--max-queries` 自动截断。 |
| `--save-groundtruth-path` | `--save-gt` | 原子写出自动生成的真值文件；不可与 `--groundtruth-path` 同时指定。 |
| `--search-parameter` / `--ef N` | `-sp` | 搜索参数 JSON，或使用 `--ef N` 简写 `'{"hgraph":{"ef_search":N}}'`（两者互斥）。 |
| `--topk` / `--max-queries` | `-k` | 每条查询保留近邻数（`pyvsag analyze` 默认 `10`，旧命令默认 `100`）及抽样查询上限 `N`。 |
| `--missed-recall` / `--no-missed` | `-m`、`--missed` | 逐查询未召回归因（`pyvsag analyze` 提供查询集时默认开启；旧命令需显式传 `-m`）。 |
| `--missed-recall-max-queries` / `--missed-recall-max-details` | 下划线等价写法 | 归因规模上限：最多归因查询数（默认 `100`）与报告保留样本明细数（默认 `20`）。 |
| `--format` / `--output` | `-f`、`-o` | `text`、`json`、`markdown` 或 `html`。默认按 `-o` 扩展名推断，无 `-o` 时终端为 `text`、管道为 `json`。 |
| `--lang` / `--quiet` | `-q`（仅旧命令） | 报告文本语言（`en` 或 `zh`，回退 `VSAG_REPORT_LANG`；指标键名与规则 code 保持英文）及关闭原生日志。 |

在 `pyvsag analyze` 中，`binary` 索引同样支持抽样查询与 HDF5 查询：`--sample` 从 `npy` 或 `bvecs` 格式的 `--base-path` 中抽取打包后的行；`--dataset` 读取 `test`，每个 bit 对应一个 0/1 值，与 ann-benchmarks 的 Hamming 数据集一致。召回率以索引编码给出的精确参照为准，不使用数据集中存储的近邻。

### Python 诊断接口与健康报告

[Python `pyvsag`](../guide/pyvsag.md) 在代码层暴露了同一套 HGraph 诊断接口，并提供可读取任意 footer 序列化索引元数据的 `pyvsag.analyze.inspect_file`：

| Python 接口 | 返回值 | 行为说明 |
| --- | --- | --- |
| `pyvsag.analyze.inspect_file(path)` | `dict` | 不加载向量直接读取文件尾部元数据（`index_name`、`dim`、`data_type`、`metric_type`、`build_params`、`vsag_version`）。 |
| `pyvsag.Index.from_file(path, build_parameter=None)` | `Index` | 利用内嵌元数据在内存中重开已保存的 HGraph 快照（非 HGraph 文件抛出 `RuntimeError`）。 |
| `index.supports(feature)` | `bool` | 查询小写能力名（如 `"get_stats"`、`"analyze_index_by_search"`、`"knn_search"`）；非 HGraph 的诊断特性返回 `False`。 |
| `index.get_stats()` | `dict` | 获取 HGraph 静态结构指标（`total_count`、`deleted_count`、`connect_components`、`average_degree`、`recall_base`、`quantization_*`、`build_cache_hit_rate`）。 |
| `index.analyze(queries, k, parameters=None, *, groundtruth=None, base=None, save_groundtruth=None, filter=None, missed_recall=None)` | `dict` | 执行查询质量分析（`recall_query`、`time_cost_query`、`quantization_*_query`）及可选 `missed_recall` 归因（`filter` 须为 `None`）。 |
| `pyvsag.analyze.build_report(...)` 与 `render_report(report, fmt)` | `Report` / `str` | 按规则集（`Thresholds`，`RULES_VERSION = 2`）生成 `"en"` 或 `"zh"` 诊断结论，并确定性渲染为 `"text"`、`"markdown"`、`"html"` 或 `"json"`。 |

```python
import pyvsag
from pyvsag.analyze import Thresholds, build_report, inspect_file, render_report

meta = inspect_file("hgraph.index")
index = pyvsag.Index.from_file("hgraph.index")

stats = index.get_stats()
analysis = index.analyze(
    queries, k=10, parameters={"hgraph": {"ef_search": 128}},
    base=base_vectors,
    missed_recall={"max_queries": 50, "max_details": 10},
)
report = build_report(
    stats=stats,
    analysis=analysis,
    index=meta,
    missed_recall=analysis.get("missed_recall"),
    thresholds=Thresholds(low_recall_warning=0.95),
    lang="zh",
)
print(render_report(report, "markdown"))
```

在 HGraph 上开启 `missed_recall` 后，分析器会对每条抽样查询额外执行推理重放与无重排候选池探测（池宽 `max(ef_search, topk)`），将所有存活且通过过滤但未返回的参照近邻归入 `missed_recall.summary` 下的五类结构性原因：

| `missed_recall` 原因 | 含义 | 推荐调优动作 |
| --- | --- | --- |
| `never_reached` | 底层图遍历全程未访问到该目标节点。 | 调大 `ef_search`；检查 `connect_components`、`average_degree` 与 `proximity_recall_neighbor`，或增大 `max_degree` 重建。 |
| `evicted_from_candidates` | 遍历期间曾访问该节点，但最终未留在 `max(ef_search, topk)` 候选池内。 | 调大 `ef_search`；若 `quantization.contributor_count > 0`，将 `base_quantization_type` 换为更高精度编码。 |
| `lost_in_reorder` | 进入了最终粗筛候选池，但在精排阶段被排出 `topk`。 | 调大 `ef_search` 或重排候选倍数 `factor`，或将 `precise_quantization_type` 升级为 `"fp32"`。 |
| `topk_cut` | 进入了候选池且未启用重排，按粗筛编码距离排在 `topk` 截断线之外。 | 开启 `use_reorder: true` 并配置 `fp16`/`fp32` 精排编码；若检索编码本身无损，说明存在距离近似平局，可增大 `topk`。 |
| `unknown` | 当前检索路径不支持完整候选池复现（如融合 RaBitQ、并行搜索、`early_stop`、距离阈值或 MCI）。 | 查看 `missed_recall.samples` 明细，并针对具体查询使用[搜索归因分析](#搜索归因分析)。 |

`build_report` 按带版本号的健康检查规则集（`RULES_VERSION = 2`）生成诊断结论，支持通过 `Thresholds` 按需覆盖单个阈值：

| 规则类别 | 结论代码（Finding code） | 默认 `Thresholds` 阈值 | 触发条件与严重度 |
| --- | --- | --- | --- |
| 图拓扑健康度 | `empty-index`、`hgraph-components`、`isolated-nodes`、`low-average-degree` | `min_max_component_ratio` = 0.99、`isolated_degree_ratio_warning` = 0.05、`average_degree_warning` = 4.0 | 空索引（`INFO`）、最大连通分量覆盖不足、出度为 0 孤立点过多或平均度数偏低（`WARNING`）。 |
| 召回质量 | `low-recall-base`、`low-recall-query`、`approximate-reference` | `low_recall_warning` = 0.90、`low_recall_critical` = 0.70 | 底库自召回过低（低于 `0.70` 为 `CRITICAL`，低于 `0.90` 为 `WARNING`）、查询召回偏低（`WARNING`）或近似参照集提示（`INFO`）。 |
| 量化失真 | `quantization-bias`、`quantization-inversion` | `quantization_bias_warning` = 0.10、`quantization_inversion_warning` = 0.05 | 静态或查询期量化距离偏移率、近邻排序倒置率超出告警阈值（`WARNING`）。 |
| 数据卫生与未评估项 | `deleted-ratio`、`duplicate-ratio`、`skipped-analysis:<key>` | `deleted_ratio_warning` = 0.20、`duplicate_ratio_info` = 0.10 | 删除墓碑占比过高（`WARNING`）、重复向量较多（`INFO`）或 `_analysis.skipped` 未评估项提示（`INFO`）。 |
| 主导未召回原因 | `missed-recall-never-reached`、`missed-recall-evicted-from-candidates`、`missed-recall-lost-in-reorder`、`missed-recall-topk-cut`、`missed-recall-unknown` | `missed_recall_dominant_share` = 0.30、`missed_recall_min_misses` = 10 | 总漏召数不少于 `10` 且单一原因占比达到 `30%`（`WARNING`；近似参照集或 `unknown` 下调为 `INFO`）。 |

### C++ 与 C API 分析接口

在 C++（`include/vsag/index.h`）中，所有工厂注册索引均提供 `Index::GetStats()` 与 `Index::AnalyzeIndexBySearch(const SearchRequest&)`（其中 `HGraph`、`Pyramid`、`SINDI` 与 `SIMQ` 提供专属分析器；`IVF` 在开启 `use_reorder` 时输出查询期量化偏差与倒置率；其余索引输出基础计数与查询耗时）。返回 JSON 均包含 `_analysis` 元数据块，标明 `status`（`"complete"`、`"partial"` 或 `"not_applicable"`）、`reference`（`"exact"`、`"approximate"` 或 `"none"`）、`skipped` 跳过原因以及 `consistency`（`"weak_snapshot"` —— 可与只读检索并发，但严禁与 `Add`、`Remove`、`Update*` 或 `Merge` 并发执行）。

如需传入底库/真值文件路径或开启 HGraph 未召回归因，可在 `SearchRequest::params_str_` 的 `"analyze"` 子对象中配置 `"base_path"`、`"groundtruth_path"`、`"save_groundtruth_path"` 及 `"missed_recall": {"enable": true, "max_queries": 100, "max_details": 20}`。在 [C API](../guide/c_api.md)（`include/vsag/vsag_c_api.h`）中，可调用 `vsag_inspect_index_file`、`vsag_index_load_file`、`vsag_index_get_stats`、`vsag_index_analyze_by_search` 与 `vsag_index_check_feature`，返回的字符串需通过 `vsag_string_destroy()` 释放。

```cpp
#include <vsag/vsag.h>
#include <iostream>
#include <string>
#include <vector>

void DiagnoseHGraph(const vsag::IndexPtr& index, const vsag::DatasetPtr& queries) {
    std::string static_stats = index->GetStats();

    vsag::SearchRequest req;
    req.query_ = queries;
    req.topk_ = 10;
    req.params_str_ = R"({
        "hgraph": {"ef_search": 128},
        "analyze": {"missed_recall": {"enable": true, "max_queries": 50, "max_details": 10}}
    })";
    std::string search_analysis = index->AnalyzeIndexBySearch(req);
    std::cout << static_stats << "\n" << search_analysis << "\n";
}
```

> **旧版 C++ 命令行工具废弃说明**：构建树内的 C++ 可执行工具 `analyze_index`（需开启 `VSAG_ENABLE_TOOLS=ON` 编译，见 `tools/analyze_index/README_zh.md`）已废弃，将在后续版本移除；HGraph 索引请统一迁移至 `pyvsag analyze` / `pyvsag-analyze-index`。在正式移除前，该 C++ 工具仅保留用于 `sindi`、`pyramid` 等非 HGraph 索引的离线命令行检查。

## 搜索归因分析

`AnalyzeIndexBySearch` 面向 HGraph 批量汇总抽样查询的未召回分布，而**搜索归因分析（Search Reasoning）**面向单次 C++ 查询，支持在 `hgraph`、`ivf`、`sindi_v2`、`sindi`、`pyramid`、`brute_force` 与 `warp` 上逐个解释期望真值 ID 为何命中或漏召。向 `SearchRequest::expected_labels_` 填入目标标签并调用 `index->SearchWithRequest(request)`，即可从返回结果 `Dataset::GetReasoning()` 读取 JSON 报告。

```cpp
#include <vsag/vsag.h>
#include <iostream>
#include <vector>

int ExplainSingleQuery(const vsag::IndexPtr& index, const vsag::DatasetPtr& single_query) {
    vsag::SearchRequest request;
    request.query_ = single_query;
    request.topk_ = 10;
    request.params_str_ = R"({"hgraph": {"ef_search": 64}})";
    request.expected_labels_ = {42, 108, 256};

    auto result = index->SearchWithRequest(request);
    if (!result) {
        std::cerr << result.error().message << "\n";
        return 1;
    }
    std::cout << result.value()->GetReasoning() << "\n";
    return 0;
}
```

### 归因报告结构与调参对策

完整的 v1 报告包含 `meta`（`schema_version: 1`、`status: "ok"`、`index_type`、`search_mode`、`topk`、`use_reorder`、`filter_active`、`termination_reason`、`total_hops`、`total_distance_computations`）与 `expected_analysis`（`summary` 摘要，以及记录 `label`、`inner_id`、`diagnosis`、`true_distance`、`quantized_distance`、`was_visited`、`visited_at_hop`、`was_evicted`、`filter_rejected`、`reorder_evicted` 的 `missed_targets[]` 数组）。空索引等仅状态报告（如 `meta.status == "empty_index"`）不包含 `expected_analysis` 及可选 `meta` 字段，解析方须先检查 `meta.status`。

未命中目标按以下首次匹配优先级判定（同时满足时 `quantization_error` 优先于 `ef_too_small`）：

| `diagnosis` 诊断值 | 遍历期触发条件 | 参数调优对策 |
| --- | --- | --- |
| `not_reachable` | 目标节点从未被访问（`was_visited == false`），或遍历被距离比早停提前终止。 | 若 `meta.termination_reason == "distance_early_stop"`，先调大 `early_stop.alpha` 或移除早停；否则调大 `ef_search` / `scan_buckets_count`，或提高 `max_degree` 重建图。 |
| `filter_rejected` | 节点已被访问，但被 ID、位图、extra_info 或属性过滤器剔除。 | 核对过滤谓词集合、[位图极性语义](../advanced/filtered_search.md)以及 `use_extra_info_filter` 开关。 |
| `quantization_error` | 触发启发式规则 `quantized_distance > 1.5 * true_distance`（仅在 `true_distance > 0` 时评估；带符号 `ip` 距离需谨慎解读）。 | 开启 `use_reorder: true` 并搭配 `fp16`/`fp32` 精排编码，或将 `base_quantization_type` 换为更高精度量化器（如 `sq8`、`fp16` 或 RaBitQ `3+5` 拆分）。 |
| `ef_too_small` | 节点在 `visited_at_hop` 跳被访问，但从有界候选前沿中被淘汰（`was_evicted == true`）。 | 在 HGraph/Pyramid 上调大 `ef_search`，在 `sindi_v2` 上调大 `n_candidate`，或在 IVF 上增加 `scan_buckets_count`。 |
| `reorder_evicted` | 节点保留在粗筛候选集中，但在精排阶段被淘汰（`reorder_evicted == true`）。 | 调大重排池倍数 `factor` / `ef_search`，将 `precise_quantization_type` 设为 `"fp32"`，或检查 `topk` 截断处的近似等距样本。 |
| `unknown` / `success` | 未匹配上述失败规则，或目标已进入最终结果集（`success`）。 | 直接检查 `missed_targets` 条目中的 `visited_at_hop`、`true_distance` 与 `quantized_distance`。 |

范围搜索模式（`SearchMode::RANGE_SEARCH`）归因支持 `ivf`、`sindi_v2`、`sindi`、`brute_force` 与 `warp`。对于范围请求，`hgraph` 会忽略 `expected_labels_`（`GetReasoning()` 保持为空），而 `pyramid` 会以 `INVALID_ARGUMENT` 拒绝携带非空 `expected_labels_` 的范围请求。

## 查询统计信息

每次搜索返回的结果 `Dataset` 均可附带逐查询运行期计数器，用于线上监控、慢查询排障与参数对比（`examples/cpp/330_feature_search_statistics.cpp`）：

- **C++ 类型化快照（`Dataset::GetSearchMetrics()`）**：返回脱离查询线程状态的独立值快照 `std::optional<vsag::SearchResultMetrics>`（`include/vsag/search_metrics.h`）。目前 `brute_force` 已接入类型化快照；尚未接入的索引或关闭统计时返回 `std::nullopt`。
- **JSON 统计视图（`Dataset::GetStatistics()` 与 `GetStatistics(keys)`）**：面向全部索引返回 JSON 字符串（或指定键的字符串数组，缺失键返回 `""`）。Python `pyvsag` 可调用 `knn_search_with_statistics(...)` 与 `range_search_with_statistics(...)`；C API 可调用 `vsag_search_result_statistics(result)`。
- **按请求关闭统计**：统计默认开启。在 `SearchWithRequest` 的 `SearchRequest::params_str_` 顶层传入 `"want_statistics": false`，可使 `GetSearchMetrics()` 返回 `std::nullopt` 且 `GetStatistics()` 返回 `"{}"`，不影响返回的近邻 ID 与距离。

| 统计字段 / 扩展项 | C++ 类型 | 含义说明 |
| --- | --- | --- |
| `distance_evaluations` | `uint64_t` | 本次查询记录的距离计算总次数（在 `UINT64_MAX` 处饱和不回绕）。 |
| `distance_evaluations_by_phase` | `array<uint64_t, 3>` | 按 `ROUTING`、`APPROXIMATE`（主候选搜索阶段，含精确扫描）与 `RERANK` 三阶段划分的计数。 |
| `distance_evaluations_by_backend` | `array<uint64_t, 16>` | 按距离算子后端（`FP32`、`FP16`、`SQ8`、`RABITQ`、`SPARSE_FP32` 等）划分的计数，与阶段数组划分同一总数。 |
| `complete` | `bool` | 诊断性距离记账是否完整（遇到未知算子后端或 64 位计数饱和时置为 `false`，与召回率及超时无关）。 |
| `is_timeout` | `bool` | 本次查询是否触达 `timeout_ms` 耗时上限。 |
| `dist_cmp` / `hops` | `uint32_t` | 各索引沿用的距离比较计数与图遍历跳数（`dist_cmp` 口径因索引而异，不等同于 `distance_evaluations`）。 |
| `io_cnt` / `io_time_ms` | `uint32_t` | 查询触发的磁盘/Reader I/O 次数与累计 I/O 毫秒耗时。 |
| `reorder_distance_count` / `reorder_candidate_count` | `uint32_t` | 精排阶段计算的精确距离次数与审视候选数（另有 `reorder_lower_bound_probe_count`）。 |
| `rabitq_filter_count` / `rabitq_full_count` | `uint32_t` | RaBitQ 下界粗筛次数与完整编码距离计算次数（另有 `rabitq_*_fallback_full_count`）。 |
| `early_stop_count`（HGraph 扩展） | `uint32_t` | HGraph [基于距离比的早停](../indexes/hgraph.md#基于距离比的早停)实际提前终止的搜索次数；规则未运行时不输出该字段。 |

```cpp
#include <vsag/vsag.h>
#include <iostream>
#include <string>
#include <vector>

int InspectQueryStats(const vsag::IndexPtr& index, const vsag::DatasetPtr& query) {
    vsag::SearchRequest req;
    req.query_ = query;
    req.topk_ = 10;
    req.params_str_ = R"({})";  // 默认开启；传入 {"want_statistics": false} 可按请求关闭。

    auto res = index->SearchWithRequest(req);
    if (!res) return 1;

    if (auto metrics = res.value()->GetSearchMetrics(); metrics.has_value()) {
        std::cout << "total evals=" << metrics->distance_evaluations << ", main phase="
                  << metrics->DistanceEvaluations(vsag::DistanceEvaluationPhase::APPROXIMATE)
                  << "\n";
    }
    auto selected = res.value()->GetStatistics({"dist_cmp", "hops", "io_cnt"});
    std::cout << "json=" << res.value()->GetStatistics() << ", hops=" << selected[1] << "\n";
    return 0;
}
```

## 索引自省

`vsag::Index`（`include/vsag/index.h`）提供一组只读自省方法，方便宿主系统在与搜索并发的同时探测索引能力、核算内存预算并读取已存储记录。对可选接口，请始终先用常数时间的 `CheckFeature`（`include/vsag/index_features.h`、`examples/cpp/307_feature_check_features.cpp`）探测，而不要依赖捕获异常。

| 方法 | C++ 签名 / 返回类型 | Python / C 对应接口与说明 |
| --- | --- | --- |
| `CheckFeature` | `bool CheckFeature(IndexFeature feature) const` | Python `index.supports(name)`、C `vsag_index_check_feature`。探测 `vsag::SUPPORT_*` 能力标志。 |
| `GetNumElements` / `GetNumberRemoved` | `int64_t GetNumElements() const` / `int64_t GetNumberRemoved() const` | Python `index.get_num_elements()`、C `vsag_index_get_num_elements`。查询当前元素总数与已标记删除数。 |
| `CheckIdExist` / `GetMinAndMaxId` | `bool CheckIdExist(int64_t id) const` / `tl::expected<std::pair<int64_t, int64_t>, Error> GetMinAndMaxId() const` | Python `check_id_exist(id)` / `get_min_max_id()`、C `vsag_index_check_id_exist` / `vsag_index_get_min_max_id`。 |
| `GetMemoryUsage` | `uint64_t GetMemoryUsage() const` | Python `index.get_memory_usage()`、C `vsag_index_get_memory_usage`。返回索引当前常驻内存字节数。 |
| `GetMemoryUsageDetail` | `std::unordered_map<std::string, uint64_t> GetMemoryUsageDetail() const` | 仅 C++：按内部组件拆分内存字节数（`hgraph`、`pyramid`、`sindi_v2`、`sindi` 已实现；不支持的索引抛出异常）。 |
| `EstimateMemory` / `EstimateBuildMemory` | `uint64_t EstimateMemory(uint64_t n) const` / `uint64_t EstimateBuildMemory(uint64_t n) const` | 仅 C++：按元素规模 `n` 预估服务期与构建期内存字节数；调用 `EstimateMemory` 前先检查 `vsag::SUPPORT_ESTIMATE_MEMORY`。 |
| `GetDataByIds` / `GetDataByIdsWithFlag` | `tl::expected<DatasetPtr, Error> GetDataByIds(const int64_t* ids, int64_t count) const`（及 `uint64_t selected_data_flag` 重载） | 按 ID 批量读取向量、标签、属性、路径或附加信息（`DATA_FLAG_*` 位掩码；先检查 `vsag::SUPPORT_GET_DATA_BY_IDS`）。 |
| `GetRawVectorByIds` | `tl::expected<DatasetPtr, Error> GetRawVectorByIds(const int64_t* ids, int64_t count, Allocator* alloc = nullptr) const` | C `vsag_index_get_vectors_by_ids`。读取或解码还原向量（有损量化索引返回近似向量；先检查 `vsag::SUPPORT_GET_RAW_VECTOR_BY_IDS`）。 |
| `GetExtraInfoByIds` | `tl::expected<void, Error> GetExtraInfoByIds(const int64_t* ids, int64_t count, char* extra_infos) const` | 将定长附加信息复制到调用方提供的 `count * extra_info_size` 字节缓冲区（`vsag::SUPPORT_GET_EXTRA_INFO_BY_ID`）。 |
| `CalcDistanceById` / `CalcDistancesById` | `tl::expected<DatasetPtr, Error> CalcDistancesById(..., bool precise = true, int64_t topk = -1) const` | Python `calc_distances_by_id`、C `vsag_index_calc_distances_by_ids`（`examples/cpp/306_feature_calculate_distance_by_id.cpp`；详见[按 ID 计算距离](../scenarios/query_modes.md#按-id-计算距离)）。 |
| `GetIndexDetailInfos` / `GetDetailDataByName` | `tl::expected<std::vector<IndexDetailInfo>, Error>` / `tl::expected<DetailDataPtr, Error>` | 按名称读取类型化结构详情（`INDEX_DETAIL_NAME_NUM_ELEMENTS`、`INDEX_DETAIL_NAME_DIM`（C `vsag_index_get_dim`）、`INDEX_DETAIL_NAME_LABEL_TABLE`、`INDEX_DETAIL_DATA_TYPE`；见 `examples/cpp/317_feature_get_detail_data.cpp`）。 |

```cpp
#include <vsag/vsag.h>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

int InspectIndex(const vsag::IndexPtr& index, int64_t extra_info_size) {
    if (index->CheckFeature(vsag::SUPPORT_ESTIMATE_MEMORY)) {
        std::cout << "estimated 100k bytes=" << index->EstimateMemory(100'000) << "\n";
    }
    std::cout << "elements=" << index->GetNumElements()
              << ", memory=" << index->GetMemoryUsage() << "\n";

    if (index->GetIndexType() == vsag::IndexType::HGRAPH) {
        for (const auto& [component, bytes] : index->GetMemoryUsageDetail()) {
            std::cout << component << ": " << bytes << "\n";
        }
    }

    const std::vector<int64_t> ids = {0, 1};
    if (index->CheckFeature(vsag::SUPPORT_GET_DATA_BY_IDS)) {
        auto data = index->GetDataByIds(ids.data(), static_cast<int64_t>(ids.size()));
        if (!data) return 1;
    }
    if (extra_info_size > 0 && index->CheckFeature(vsag::SUPPORT_GET_EXTRA_INFO_BY_ID)) {
        std::vector<char> buf(ids.size() * static_cast<uint64_t>(extra_info_size));
        if (!index->GetExtraInfoByIds(ids.data(), static_cast<int64_t>(ids.size()), buf.data())) {
            return 1;
        }
    }

    if (auto infos = index->GetIndexDetailInfos(); infos.has_value()) {
        vsag::IndexDetailInfo info;
        auto n = index->GetDetailDataByName(vsag::INDEX_DETAIL_NAME_NUM_ELEMENTS, info);
        if (n) std::cout << "detail count=" << n.value()->GetDataScalarInt64() << "\n";
    }
    return 0;
}
```

## 常见误区

- **未保留无损向量源即调用 `Index::Tune`**：若 HGraph 构建时采用有损基础编码（如 `sq8`、`sq4`、`rabitq`），且既未开启 `"store_raw_vector": true` 也未保留 `"fp32"` 精排编码，`Tune()` 会直接返回 `false`。首次构建时请开启 `"store_raw_vector": true`，并在最终确定上线量化方案的那次 `Tune()` 中传入 `disable_future_tuning = true` 释放原始向量。
- **在并发写入期间执行 `GetStats` 或 `AnalyzeIndexBySearch`**：分析接口采用 `"weak_snapshot"` 一致性语义，仅可离线运行或与只读查询并发，切勿与 `Add`、`Remove`、`Update*` 或 `Merge` 并发调用。
- **将 `approximate` 参照集当成真实召回率**：未提供 `groundtruth` 或 `base` 且索引仅存有损量化编码时，`_analysis.reference` 为 `"approximate"`，测得的召回率可能偏乐观。排查量化损失时请传入原始底库（`-b`）或精确真值文件（`-g`）。
- **假定 `GetReasoning()` 必定包含 `expected_analysis`**：空索引会输出仅包含 `meta` 的状态报告（`{"meta":{"schema_version":1,"status":"empty_index",...}}`）。读取 `expected_analysis` 前必须先校验 `meta.status`。
- **将 `distance_evaluations_by_phase` 与 `distance_evaluations_by_backend` 相加**：两个数组分别从搜索阶段与算子后端两个维度切分同一个 `distance_evaluations` 总数，相加会导致重复计数。

## 下一步

- [索引与量化选型指南](selection_guide.md) —— 根据数据模态、过滤选择率与内存预算确定基线索引与量化方案。
- [自动调优与性能评估](autotune_and_eval.md) —— 使用 `eval_performance` 与 `AutoTune` 离线评测召回率、QPS 与内存曲线。
- [生产运行时与内核集成](runtime_integration.md) —— 接入宿主内存分配器、线程池、单次查询临时分配器与自定义 `Reader`。
- [HGraph](../indexes/hgraph.md) 与 [持久化与加载](../scenarios/persistence.md) —— 查阅 HGraph 完整参数表与快照格式边界。
