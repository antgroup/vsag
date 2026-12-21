<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python
-->

# 自动调优与性能评估

在可复现的基准流程中测量不同 VSAG 配置的召回率、延迟、吞吐与内存开销，并在显式服务指标约束下自动搜索最优构建与查询参数。按标准 HDF5 格式组织评测数据，通过 `eval_performance` 或 Python `pyvsag.eval` 记录基线指标、切分独立的校准集与验证集，最后使用 `autotune` 自动选出满足约束的参数组合。

| 流水线阶段 | 工具或接口 | 核心用途 |
| --- | --- | --- |
| 1. 数据集准备 | [HDF5 数据集格式](#hdf5-数据集格式)、`pyvsag.sparse`、`tools/eval/prepare_query_split.py` | 封装稠密、稀疏或多向量基准数据，并切分互不重叠的校准集与验证集。 |
| 2. 受控性能评估 | [性能评估工具](#性能评估工具)（`eval_performance`、`pyvsag.eval`、`pyvsag eval`） | 测量构建 TPS、峰值内存、查询 QPS、P50/P99 延迟、`recall@k` 与单查询召回覆盖率。 |
| 3. 约束驱动自动寻优 | [AutoTune](#autotune)（`autotune` CLI、`[Experimental]` `vsag::autotune`） | 遍历候选构建与查询空间，选出满足召回、延迟与内存上限的最优可行配置。 |
| 4. 标准基线对比 | [标准环境性能参考](#标准环境性能参考) | 在受控机型与统一编译选项下复现并解读 `ann-benchmarks` 召回-吞吐曲线。 |

## HDF5 数据集格式

VSAG 评估与自动调优工具读取与 [ann-benchmarks](https://github.com/erikbern/ann-benchmarks) 兼容的 HDF5 数据集（如 `sift-128-euclidean.hdf5`、`gist-960-euclidean.hdf5`），并在此基础上扩展了稀疏向量字节流与多向量平铺矩阵布局。

### 全局 HDF5 属性

| 属性名 | HDF5 类型 | 必填 | 允许取值与含义 |
| --- | --- | --- | --- |
| `type` | ASCII 字符串 | 否 | `"dense"`（缺省默认值）、`"sparse"` 或 `"multi_vector"`。 |
| `distance` | ASCII 字符串 | 是 | `"euclidean"`（L2）、`"ip"`（`1 - inner_product`）或 `"angular"`（`1 - cosine_similarity`）；稀疏数据仅支持 `"ip"`。 |
| `multi_vector_dim` | `INT64` | `type="multi_vector"` 时必填 | 多向量数据集中每个子向量（词元向量）的浮点维度 `D`。 |

### 各模态数据集结构

所有矩阵均按连续行主序（Row-major）存储；真值距离遵循 VSAG“越小越优”约定（内积为 `1 - inner_product`，余弦为 `1 - cosine_similarity`）。

| 数据集路径 | 适用模态 | 形状 | HDF5 类型 | 内容与约束约定 |
| --- | --- | --- | --- | --- |
| `/train`, `/test` | `dense` | `(N, D)`, `(Q, D)` | `FLOAT32` 或 `INT8` | 底库（`N`）与查询（`Q`）特征矩阵；元素类型与维度 `D` 必须一致。 |
| `/neighbors` | 全部模态 | `(Q, K)` | `INT64`（或 `INT32`） | 预计算的 top-`K` 真值底库行号（`0 <= id < N`），按距离从近到远排列。 |
| `/distances` | 全部模态 | `(Q, K)` | `FLOAT32` | 与 `/neighbors` 逐位置一一对应的真值距离矩阵。 |
| `/train_labels`, `/test_labels` | 可选过滤 | `(N,)`, `(Q,)` | `INT64` | 非负整数过滤标签；若启用标签过滤，两个数据集必须同时存在。 |
| `/valid_ratios` | 可选过滤 | `(L,)` | `FLOAT32` | 按标签值直接索引的各类别过滤通过率（要求 `L > max(label)`）。 |
| `/train`, `/test` | `sparse` | `(X,)` | `INT8`（字节流） | 紧凑小端记录流：`uint32 len \| uint32 ids[len] \| float32 vals[len]`（`len == 0` 占 4 字节）。 |
| `/train_offsets`, `/test_offsets` | 可选 `sparse` | `(N + 1,)`, `(Q + 1,)` | `UINT64` | 稀疏字节流的记录起始字节偏移，支持 O(1) 随机定位（`offsets[N] == X`，加载时校验）。 |
| `/train_token_sequences`, `/test_token_sequences` | 可选 `sparse` | `(X,)` | `INT8`（字节流） | 紧凑 `uint32 seq_len \| uint32 term_ids[seq_len]` 原始词元序列；须成对提供 `*_token_sequences_offsets`（`UINT64`）。 |
| `/train_multi_vectors`, `/test_multi_vectors` | `multi_vector` | `(sum_train, D)`, `(sum_test, D)` | `FLOAT32` | 所有底库或查询文档的子向量按行拼接矩阵（替代 `/train` 与 `/test`）。 |
| `/train_vector_counts`, `/test_vector_counts` | `multi_vector` | `(N,)`, `(Q,)` | `UINT32` | 每篇底库（`N`）或查询（`Q`）文档包含的子向量数量，总和分别等于 `sum_train` 与 `sum_test`。 |

### 在 Python 中读取稀疏 HDF5 数据集

`pyvsag.Index` 在内存中接收 CSR 数组格式（`index_pointers`、`indices`、`values`）的稀疏向量批次；读取评测用稀疏 HDF5 文件（需安装 `h5py`）或原始字节流时，可直接使用 `pyvsag.sparse`：

```python
from pyvsag.sparse import decode_sparse_bytes, load_sparse_hdf5

data = load_sparse_hdf5("sparse_benchmark.hdf5")
# data["type"] == "sparse", data["distance"] == "ip"
# data["train"], data["test"] -> list[dict[int, float]]，词项 ID 已按升序排列
# data["neighbors"] -> (Q, K) int64 数组，data["distances"] -> (Q, K) float32 数组
```

## 性能评估工具

VSAG 的 C++ 命令行工具 `eval_performance` 与 Python 模块 `pyvsag.eval`（及 `pyvsag eval` CLI）共用同一套原生评测内核。

### 编译 `eval_performance`

构建前需安装系统 HDF5 开发库（Ubuntu/Debian：`apt install libhdf5-dev`；RHEL/CentOS：`yum install hdf5-devel`）。工具目标默认关闭，需显式传入 `-DENABLE_TOOLS=ON`：

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_TOOLS=ON
cmake --build build-release --target eval_performance -j
# 产物：./build-release/tools/eval/eval_performance（也可执行 VSAG_ENABLE_TOOLS=ON make release）
```

### C++ 命令行模式与 YAML 批量模式

单次快速验证可直接通过命令行参数运行（`--type` 取 `build` 或 `search`；`--search_mode` 支持 `knn`、`range`、`knn_filter`、`range_filter`）：

```bash
./build-release/tools/eval/eval_performance \
  --datapath /tmp/sift-128-euclidean.hdf5 \
  --index_name hgraph \
  --type search \
  --index_path /tmp/vsag_eval/hgraph_sq8 \
  --create_params '{"dim":128,"dtype":"float32","metric_type":"l2","index_param":{"base_quantization_type":"sq8","use_reorder":true,"precise_quantization_type":"fp16","max_degree":32,"ef_construction":300}}' \
  --search_params '{"hgraph":{"ef_search":80}}' \
  --topk 10 \
  --recall_target 0.95
```

多组参数对比或 `build,search` 连跑时，将 YAML 配置文件作为**位置参数**直接传入（**不要**加 `--config` 标志；完整字段参考 `tools/eval/eval_template.yaml`）：

```yaml
global:
  num_threads_building: 8
  num_threads_searching: 16
  http_server:
    enabled: false
    port: 8080
  exporters:
    console:
      to: stdout
      format: table
    json-report:
      to: "file:///tmp/eval_results.json"
      format: json

hgraph_sq8_case:
  datapath: /tmp/sift-128-euclidean.hdf5
  type: "build,search"
  index_name: hgraph
  index_path: /tmp/vsag_eval/hgraph_sq8
  create_params: '{"dim":128,"dtype":"float32","metric_type":"l2","index_param":{"base_quantization_type":"sq8","use_reorder":true,"precise_quantization_type":"fp16","max_degree":32,"ef_construction":300}}'
  search_params: '{"hgraph":{"ef_search":80}}'
  search_mode: knn
  topk: 10
  recall_target: 0.95
```

```bash
./build-release/tools/eval/eval_performance eval_job.yaml
```

`global.exporters` 下的每一项都是具名 YAML 映射（Map），由 `format`（`table` / `text`、`json` 或 `line_protocol`）与 `to`（`stdout`、`file://<path>`，或搭配 `vars.token: "Token <influxdb-token>"` 的 `influxdb://<host>:<port>/<path>?<query>`）组成。

### Python 性能评估（`pyvsag.eval` 与 `pyvsag eval`）

执行 `pip install "pyvsag[eval]"` 安装 `h5py` 与 `pyyaml` 可选依赖后，即可在 Python 代码中评测 NumPy 或 HDF5 数据，或通过命令行运行同款 YAML 任务（完整示例见 `examples/python/333_feature_eval_api.py` 与 `examples/python/334_feature_eval_job.py`）：

```python
import json
import pyvsag
from pyvsag.eval import EvalDataset, evaluate_build, evaluate_search, num_threads_building

dataset = EvalDataset.from_hdf5("/tmp/sift-128-euclidean.hdf5")
# 或从 NumPy 数组构造并计算精确真值：EvalDataset.from_arrays(base, queries, metric="l2").with_ground_truth(10)

build_params = json.dumps({
    "dim": dataset.dim,
    "dtype": "float32",
    "metric_type": dataset.metric,
    "index_param": {"base_quantization_type": "sq8", "max_degree": 32, "ef_construction": 200},
})

with num_threads_building(4):  # 必须在创建 Index 实例前设置全局构建线程数
    index = pyvsag.Index("hgraph", build_params)
    build_metrics = evaluate_build(index, dataset)

search_metrics = evaluate_search(
    index,
    dataset,
    top_k=10,
    search_param={"hgraph": {"ef_search": 80}},
    num_threads_searching=8,
)
print(build_metrics["tps"], search_metrics["qps"], search_metrics["recall_avg"])
```

命令行可直接执行 `pyvsag eval eval_job.yaml`（或 `python -m pyvsag eval eval_job.yaml`）。Python 任务运行器在 `build,search` 模式下直接在内存中复用索引而不读写 `index_path`，忽略 `http_server` 并提示警告；内存指标通过 Linux `/proc` 采集（macOS 上固定为 `0`）。

### 计量口径与单查询召回覆盖率

- **独立计时阶段**：单次延迟使用单调时钟 `std::chrono::steady_clock` 包围每次 `Index::KnnSearch` 调用；QPS 为被测搜索阶段的成功查询总数除以该阶段墙钟耗时。召回率计算、查询统计提取与内存采样均在计时阶段之外独立运行；工具不做隐式预热。
- **单查询召回覆盖率（`recall_target`）**：在 `knn` 或 `knn_filter` 模式下将 `recall_target` 设为 `[0, 1]` 内的目标值（`range` 与 `range_filter` 不支持），JSON 输出会新增 `query_coverage`（含 `recall_target`、`reached_queries`、`query_count`、`rate`），统计单次返回至少 `ceil(recall_target * topk)` 个正确近邻的查询占比。

### 准备校准与验证输入

在同一批查询上反复调参并报告最终精度容易导致参数过拟合。`tools/eval/prepare_query_split.py` 可将不带过滤字段的稠密 HDF5 数据集（`float32` 或 `int8` 的 `train`/`test`，整型 `neighbors` 与 `distances`）切分为互不重叠的校准集与验证集：

```bash
python3 -m pip install numpy h5py
cat > query_rows.json <<'JSON'
{
  "calibration": [0, 2, 4, 6, 8],
  "validation": [1, 3, 5, 7, 9]
}
JSON
python3 tools/eval/prepare_query_split.py \
  /tmp/sift-128-euclidean.hdf5 query_rows.json /tmp/sift-query-split
```

两组行号列表均须非空；工具会拒绝重复行号或跨组出现完全相同的查询向量。新建的输出目录（不能预先存在）包含 `calibration.hdf5`、`validation.hdf5` 以及记录行号映射的 `query_rows.json`。两个 HDF5 文件均通过相对外部链接指向原文件的 `/train`，无需重复复制底库向量——移动文件时请保持相对路径不变，在 `calibration.hdf5` 上选定参数并冻结后，复用同一份索引在 `validation.hdf5` 上产出最终指标。

## AutoTune

`autotune` 基于共享评测内核，针对单个稠密 `float32` KNN 负载自动遍历构建与查询候选空间。V1 支持 `hgraph` 与 `ivf` 的构建加查询联合调优，也支持对已有 `hgraph`、`ivf` 或 `pyramid` 索引仅调优查询参数。完整的 JSON 请求字段、候选展开规则与报告结构详见 [AutoTune V1 CLI JSON 契约](../resources/autotune_api_v1.md)。

### 编译与运行命令行工具

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DENABLE_TOOLS=ON
cmake --build build-release --target autotune -j
./build-release/tools/autotune/autotune request.json
```

编写调优请求 `request.json`（`dim`、`dtype` 与 `metric_type` 自动从 `data_path` 读取，完整模板见 `tools/autotune/examples/sift_hgraph_autotune_request.json`）：

```json
{
  "version": 1,
  "data_path": "/tmp/sift-128-euclidean.hdf5",
  "indexes": [
    {
      "name": "hgraph",
      "create_params": {
        "index_param": {
          "base_quantization_type": ["fp32", "sq8_uniform"],
          "max_degree": [16, 32],
          "ef_construction": 200
        }
      },
      "search_params": {
        "hgraph": {
          "ef_search": {"$range": {"start": 40, "stop": 1000}}
        }
      }
    }
  ],
  "workload": {"top_k": 10, "concurrency": 16},
  "constraints": {"recall_at_k": 0.95, "index_memory_mb": 8192},
  "objective": {"metric": "latency_avg_ms"},
  "tuning_config": {
    "workspace_path": "/tmp/vsag_autotune",
    "keep_intermediate": false,
    "max_trials": 1000
  }
}
```

- **候选表达式**：参数叶子节点支持固定标量、离散数组（`[16, 32]`）以及带步长的区间（`{"$range": {"start": 40, "stop": 120, "step": 40}}`）。`hgraph` 的 `ef_search` 额外支持省略 `step` 的正整数 `$range`：AutoTune 从 `start` 起倍增探测直至满足 `recall_at_k` 约束，再在首个达标区间内二分查找最小可行值。
- **构建复用与已有索引模式**：具体 `create_params` 完全一致的候选共享同一次构建与内存索引实例。若只需对已落盘索引调优查询参数，设置 `"index_path"` 并在单个 `indexes` 元素中填入创建该快照时的具体 `"create_params"` 即可跳过构建。
- **约束指标、优化方向与退出码**：

| 指标名称 | 约束判定条件 | 目标优化方向 | 已有索引模式支持 |
| --- | --- | --- | --- |
| `recall_at_k`, `qps` | `实测值 >= 阈值` | 最大化 | 支持 |
| `latency_avg_ms`, `latency_p99_ms`, `search_seconds` | `实测值 <= 阈值` | 最小化 | 支持 |
| `index_memory_mb` | `实测值 <= 阈值` | 最小化 | 仅支持作为约束 |
| `index_size_mb`, `build_seconds`, `build_and_search_seconds` | `实测值 <= 阈值` | 最小化 | 不支持 |

CLI 向标准输出打印精简摘要（`recommendation`、`best_effort`、`failure`、`status`、`elapsed_seconds`、`report_path`、`version`），并将完整评测证据写入 `report_path`。注意 `status="success"` 与 `status="no_feasible_candidate"` 的进程退出码均为 `0`，自动化脚本必须检查 `status` 字段来判断是否存在可行推荐。

### 实验性构建树 C++ 接口（`vsag::autotune`）

`[Experimental]` 在 VSAG CMake 构建树内开启 `-DENABLE_TOOLS=ON` 时，可直接链接 `vsag::autotune` 目标（头文件 `tools/autotune/autotune.h`，不随 `libvsag` 安装），在内存 `Dataset` 与 `Index` 对象上同步调用 `TuneIndex` 或 `TuneSearch`：

```cpp
#include <vsag/vsag.h>

#include <cstdint>
#include <iostream>
#include <vector>

#include "autotune.h"

int main() {
    vsag::init();
    vsag::Options::Instance().set_block_size_limit(2UL * 1024 * 1024);

    constexpr int64_t kDim = 4;
    std::vector<int64_t> base_ids{1, 2, 3, 4};
    std::vector<float> base_vecs(4 * kDim, 0.2F);
    std::vector<float> query_vecs(2 * kDim, 0.2F);
    std::vector<int64_t> gt_ids{1, 1};

    auto base = vsag::Dataset::Make();
    base->NumElements(4)->Dim(kDim)->Ids(base_ids.data())
        ->Float32Vectors(base_vecs.data())->Owner(false);
    auto queries = vsag::Dataset::Make();
    queries->NumElements(2)->Dim(kDim)->Float32Vectors(query_vecs.data())->Owner(false);
    auto gt = vsag::Dataset::Make();
    gt->NumElements(2)->Dim(1)->Ids(gt_ids.data())->Owner(false);

    vsag::autotune::IndexRequest req;
    req.base = base;
    req.metric_type = vsag::METRIC_L2;
    req.workload = {queries, gt, /*top_k=*/1, /*concurrency=*/1};
    req.index_spaces = {
        {"hgraph",
         R"({"index_param":{"base_quantization_type":"fp32","max_degree":8,"ef_construction":40}})",
         R"({"hgraph":{"ef_search":[10,20]}})"},
    };
    req.constraints = {{vsag::autotune::Metric::RECALL_AT_K, 1.0}};
    req.objective = vsag::autotune::Metric::LATENCY_AVG_MS;

    auto tuned = vsag::autotune::TuneIndex(req);
    if (tuned.has_value() && tuned->status == vsag::autotune::TuneStatus::SUCCESS) {
        auto hits = tuned->index->KnnSearch(queries, 1, tuned->search_parameters);
        std::cout << "selected search_params=" << tuned->search_parameters
                  << " hits=" << hits.has_value() << "\n";
    }
    return 0;
}
```

对已构建或反序列化的 `IndexPtr` 可直接调用 `vsag::autotune::TuneSearch`（`SearchRequest`），包括通过 `Dataset::Paths()` 传入查询路径来按子图调优 `pyramid` 索引。完整示例见 `examples/cpp/326_feature_create_index_with_constraints.cpp`、`examples/cpp/327_feature_autotune_existing_index.cpp` 与 `examples/cpp/328_feature_autotune_existing_pyramid.cpp`。

## 标准环境性能参考

官方性能基线均在受控服务器环境下使用 Release 编译产物与标准 [ann-benchmarks](https://github.com/erikbern/ann-benchmarks) 数据集测得。在规划生产集群容量前，请务必在目标部署机型上实测复现。

### 参考软硬件环境与标准数据集

- **硬件与操作系统**：支持 AVX2 / AVX-512 指令集的主流 `x86_64` 服务器 CPU，足以容纳常驻索引与操作系统页缓存的 DDR4/DDR5 内存，运行 Linux（Ubuntu 20.04/22.04 或 RHEL/CentOS 7/8）。
- **编译配置**：`VSAG_ENABLE_TOOLS=ON make release`（`-DCMAKE_BUILD_TYPE=Release`）。Intel MKL 默认**关闭**（`VSAG_ENABLE_INTEL_MKL=OFF`）；在 Intel 平台上可通过 `VSAG_ENABLE_INTEL_MKL=ON VSAG_ENABLE_TOOLS=ON make release`（或 CMake `-DENABLE_INTEL_MKL=ON`）显式开启。

| 数据集 | 维度 | 距离度量（`distance`） | 底库规模（`N`） | 典型评估侧重点 |
| --- | --- | --- | --- | --- |
| SIFT-1M | 128 | L2（`euclidean`） | 1,000,000 | 标准稠密图索引与 SQ8/FP16 延迟-召回基线对比。 |
| GIST-1M | 960 | L2（`euclidean`） | 1,000,000 | 高维低比特量化（`rabitq` 拆分、`pqfs`、`saq`）与 SIMD 距离计算吞吐。 |
| Deep-10M | 96 | L2（`euclidean`） | 10,000,000 | 千万级规模内存占用、构图耗时与 SSD 分层重排表现。 |
| Text-to-Image-1M | 200 | IP（`ip`） | 1,000,000 | 跨模态非对称内积分布下的量化精度稳定性。 |

### 复现与解读召回-吞吐曲线

通过多 case YAML 配置在一系列递增的 `ef_search` 或 `scan_buckets_count` 参数点上批量运行评估：

```bash
VSAG_ENABLE_TOOLS=ON make release
./build-release/tools/eval/eval_performance tools/eval/eval_template.yaml
```

横向对比不同索引或量化方案时，请遵循以下准则：

1. **在对齐召回率的前提下比较 QPS 与延迟**：绘制 `recall_avg`（如 `0.90`、`0.95`、`0.99`）对应的 QPS 或 P99 延迟曲线，并结合 `query_coverage`（`recall_target`）排查被均值掩盖的长尾低召回查询。
2. **区分单线程延迟与多线程饱和吞吐**：分别记录单线程（`num_threads_searching: 1`）P50/P99 延迟与固定高并发下的峰值 QPS，建议绑定 CPU 核与 NUMA 节点以消除调度抖动。
3. **显式控制预热与缓存状态**：`eval_performance` 与 `autotune` 均不会隐式预热；评测 `mmap_io`、`buffer_io` 或 `async_io` 磁盘检索前，请先执行预热轮次或明确区分冷热缓存状态。

## 下一步

- 在 [AutoTune V1 CLI JSON 契约](../resources/autotune_api_v1.md)中查阅 AutoTune 完整请求字段、错误码与报告结构。
- 用[聚类基准](../resources/cluster_benchmark.md)对比 IVF 的 `"kmeans"` 与 `"balanced_kmeans"` 训练方式的簇大小、损失、耗时与内存。
- 回到[索引与量化选型指南](selection_guide.md)确定索引族与量化内存预算基线。
- 使用[在线调优与索引诊断](diagnostics.md)在运行时执行 `Index::Tune` 并做漏召回归因诊断。
- 阅读[生产运行时与内核集成](runtime_integration.md)配置自定义内存分配器、线程池与版本兼容性检查。
