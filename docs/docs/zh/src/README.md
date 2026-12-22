<!-- vsag-doc
tier: 1
category: guide
status: recommended
languages: cpp, python, c, typescript
-->

# VSAG 文档

VSAG 是一个基于 C++ 编写的向量相似性检索索引库，覆盖稠密向量、稀疏向量与多向量（MaxSim）检索，并提供 Python（`pyvsag`）、C 与 Node.js / TypeScript（`vsag`）语言绑定。项目遵循 Apache 2.0 许可证开源，在 Linux（`x86_64`、`aarch64`）与 macOS（`arm64`）上提供可配置的向量量化与重排、遍历期过滤、流式及内存块持久化以及自动调参工具。

| 速览项 | 说明 |
| --- | --- |
| 新手起步 | [安装](guide/installation.md) -> [5 分钟快速上手](guide/quickstart.md) -> [核心概念](guide/core_concepts.md) |
| 距离度量 | `l2`（欧氏距离平方）、`ip`（`1 - dot(q, x)`）、`cosine`（`1 - cos(q, x)`） |
| 运行平台 | Linux（`x86_64`、`aarch64`，glibc 2.28+）与 macOS Apple Silicon（`arm64`） |
| 可运行示例 | C++（`examples/cpp/103_index_hgraph.cpp`、`examples/cpp/403_persistent_streaming_load.cpp`）与 Python（`examples/python/103_index_hgraph.py`） |
| 开源协议 | Apache License 2.0 |

## 核心能力概览

除非业务场景命中特定约束，建议优先采用下表列出的 Tier 1 推荐默认方案；专用索引与量化器可查阅下方的[参考手册](#阅读路径指引)。

| 场景与能力域 | 推荐默认方案（Tier 1） | 参考入口 |
| --- | --- | --- |
| 稠密向量检索 | [HGraph](indexes/hgraph.md)（`"hgraph"`）适用于低延迟图检索与增量更新；[IVF](indexes/ivf.md)（`"ivf"`）适用于分桶批量查询或 SSD 驻留扫描。 | [稠密向量检索](scenarios/dense_search.md)、[索引总览](indexes/) |
| 稀疏向量检索 | [SINDI_V2](indexes/sindi_v2.md)（`"sindi_v2"`）面向 BM25 与学习型稀疏向量的内积（`ip`）检索，支持内存与磁盘倒排链。 | [稀疏向量检索](scenarios/sparse_search.md)、[SINDI_V2](indexes/sindi_v2.md) |
| 多向量（MaxSim）检索 | [SIMQ](indexes/simq.md)（`"simq"`）面向 ColBERT 风格的多 token 向量集合，结合量化剪枝执行 MaxSim 聚合打分。 | [多向量检索](scenarios/multi_vector_search.md)、[SIMQ](indexes/simq.md) |
| 量化与高精度重排 | `fp32` 与 `fp16` 免训练直接使用；`sq8` / `sq8_uniform` 与 `rabitq`（[`x+y` 拆分](quantization/rabitq_split.md)）可配合 `use_reorder: true` 高精度重排。 | [量化总览](quantization/) |
| 过滤与持久化 | 遍历期间执行 ID 与属性过滤（`Bitset`、回调、`Filter`、`AttributeSet`）；通过 `SerializeStreaming` / `Index::Load` 或 `BinarySet` / `ReaderSet` 持久化。 | [过滤与混合搜索](advanced/filtered_search.md)、[持久化与加载](scenarios/persistence.md) |
| 多语言绑定 | C++17+ 公开头文件（`include/vsag/vsag.h`）、Python 3.10+（[`pyvsag`](guide/pyvsag.md)）、版本化 [C API](guide/c_api.md)（`include/vsag/vsag_c_api.h`）以及 [Node.js / TypeScript（`vsag`）](api/typescript.md)。 | [C++ API](api/)、[pyvsag](guide/pyvsag.md)、[C API](guide/c_api.md)、[Node.js / TypeScript（`vsag`）](api/typescript.md) |

当默认配置不满足特定数据分布或部署限制时，可按需选用以下专用能力：

- **专用索引**：[LazyHGraph](indexes/lazy_hgraph.md) 在小规模 `float32`、`float16` 或 `bfloat16` 数据集上先走精确扫描、达阈值后再转为图索引；[Pyramid](indexes/pyramid.md) 按 `/` 层级路径前缀隔离检索（详见[多租户与分区检索](scenarios/multi_tenant_search.md)）；[BruteForce](indexes/brute_force.md) 与 [WARP](indexes/warp.md) 分别提供单向量与多向量的精确检索基线。
- **高压缩比与变换量化**：[乘积量化（`pq`）](quantization/pq.md)、[PQ FastScan（`pqfs`）](quantization/pqfs.md)、[SAQ](quantization/saq.md) 与[量化变换（`tq`）](quantization/quantization_transform.md) 面向更严苛的内存预算或非均匀向量分布。
- **评估与自动调参**：[AutoTune 工具](tuning/autotune_and_eval.md#autotune) 与[性能评估工具](tuning/autotune_and_eval.md#性能评估工具) 支持在目标召回率约束下搜索构建与查询参数组合。
- **轻量运行时**：[VSAG Lite](development/lite_first.md)（`[Experimental]`）提供精简第三方依赖的独立 C++17 子集，适合资源受限环境集成。

## 阅读路径指引

全书与左侧导航栏保持一致，按由浅入深及查阅需求划分为五个部分：

- **快速上手与核心概念** — 完成环境安装并在接入业务代码前掌握核心抽象：
  - [安装](guide/installation.md)：安装 `pyvsag`、`vsag` 或 C++/C 预编译包，或使用 Docker 与源码构建。
  - [5 分钟快速上手](guide/quickstart.md)：使用 Python 与 C++ 完成 `hgraph` 索引的构建、KNN 查询、落盘与重新加载。
  - [核心概念](guide/core_concepts.md)：理解 `Dataset` 内存所有权、距离度量公式、基础量化加高精度重排流水线以及构建/查询 JSON 参数约定。
- **场景实战指南** — 按具体业务任务查阅接入方案：
  - 向量模态与多租户隔离：[稠密向量检索](scenarios/dense_search.md)、[稀疏向量检索](scenarios/sparse_search.md)、[多向量检索（ColBERT / MaxSim）](scenarios/multi_vector_search.md)与[多租户与分区检索](scenarios/multi_tenant_search.md)。
  - 搜索与过滤模式：[过滤与混合搜索](advanced/filtered_search.md)、[Extra Info（附加信息）](advanced/extra_info.md)与[查询模式：范围、迭代与按 ID 算距离](scenarios/query_modes.md)。
  - 持久化与磁盘存储：[磁盘与低内存检索](scenarios/disk_search.md)与[持久化与加载](scenarios/persistence.md)。
  - 构建、训练与增量生命周期：[索引生命周期与增量更新](scenarios/index_lifecycle.md)。
- **选型、调优与生产集成** — 完成索引选型、召回率与吞吐压测以及宿主系统资源对接：
  - 选型与自动调优：[索引与量化选型指南](tuning/selection_guide.md)、[自动调优与性能评估](tuning/autotune_and_eval.md)与[在线调优（`Index::Tune`）](tuning/diagnostics.md#在线调优)。
  - 评测与在线诊断：[在线调优与索引诊断](tuning/diagnostics.md)、[索引诊断（`pyvsag-analyze-index`）](tuning/diagnostics.md#索引诊断)与[查询统计信息](tuning/diagnostics.md#查询统计信息)。
  - 宿主运行时集成：[生产运行时与内核集成](tuning/runtime_integration.md)（自定义 `Allocator`、`ThreadPool`、单次查询分配器、自定义 `Reader` IO、`Logger` 及二进制兼容性校验）。
- **参考手册** — 按模块检索完整 JSON 参数表、数据类型与公开接口契约：
  - 算法与压缩参数：[索引总览](indexes/)、[量化总览](quantization/)与[索引参数](resources/index_parameters.md)。
  - 多语言接口参考：[C++ API 参考](api/)、[pyvsag](guide/pyvsag.md)、[C API](guide/c_api.md) 与 [Node.js / TypeScript（vsag）](api/typescript.md)。
  - 轻量子集：[VSAG Lite](development/lite_first.md)（`[Experimental]`）。
- **架构、贡献与项目资源** — 面向源码编译、二次开发、问题反馈与版本查阅：
  - 源码构建与工程结构：[编译构建](development/building.md)、[离线 / 内网环境构建](development/offline_build.md)、[代码目录结构](development/code_structure.md)与[运行测试](development/testing.md)。
  - 社区贡献规范：[贡献到 VSAG](development/contributing.md)、[C++ 编码指南](development/coding_style.md)、[新索引接入检查清单](development/new_index_checklist.md)与[使用 AI Agent 创建 Issue](resources/filing_issues_with_agent.md)。
  - 项目资料：[FAQ 常见问题](resources/faq.md)、[版本日志](resources/release_notes.md)、[科研论文](resources/research_papers.md)、[关联项目](resources/related_projects.md)、[开源社区](resources/community.md)与[贡献者列表](misc/contributors.md)。

首次评估或接入 VSAG 时，建议先完整读完**快速上手与核心概念**，再按需调整索引参数。若已在生产环境运行索引，需要进一步压缩内存、提升吞吐或对接宿主内存分配器与自定义 IO，可直接前往**选型、调优与生产集成**及对应的**参考手册**章节。

## 配合 AI 编程助手使用

VSAG 提供机器可读的文档索引、JSON Schema 以及随包分发的编程助手技能（Skill），方便在对话式大模型、IDE `@Docs` 检索与自动化配置校验中直接接入：

- **文档爬虫与 IDE `@Docs` 索引**：抓取 <https://vsag.io/llms.txt>（按全书五部分组织的原始 `.md` 链接目录，附带 Tier 分级标签）；获取单页原始 Markdown 时，可直接点击页面顶栏的**复制 Markdown** 按钮，或将页面 URL 末尾的 `.html` 替换为 `.md`（以 `/` 或 `/index.html` 结尾的目录页对应 `README.md`）。
- **单文件对话上下文**：直接向大模型提问时可挂载 <https://vsag.io/llms-core.txt>（聚合全部 Tier 1 完整文档与 Tier 2 核心快速上手摘要，剔除实验性或旧版功能及贡献者内部章节）。
- **JSON 参数配置校验**：基于 Draft 2020-12 规范的 <https://vsag.io/docs/schemas/index-build.schema.json> 与 <https://vsag.io/docs/schemas/index-search.schema.json> 校验 `CreateIndex` 与 `KnnSearch` 的 JSON 参数。
- **本地编程助手技能（`vsag-usage`）**：执行 `pip install pyvsag` 后，运行 `pyvsag skill --path`（或在 Python 中调用 `pyvsag.get_skill_path()`；运行 `pyvsag skill --print` 可将 `SKILL.md` 内容输出至标准输出），即可在 Claude Code、Cursor、Codex 或 Antigravity 中挂载内置技能包。

## 项目链接

- **GitHub 代码仓库**：<https://github.com/antgroup/vsag>
- **版本发布与预编译包（Releases）**：<https://github.com/antgroup/vsag/releases>
- **问题与需求跟踪（Issues）**：<https://github.com/antgroup/vsag/issues>
- **VSAG 技术博客**：<https://vsag.io/blogs/zh/>
- **英文文档（English Documentation）**：<https://vsag.io/docs/en/>
