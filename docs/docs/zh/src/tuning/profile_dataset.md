<!-- vsag-doc
tier: 2
category: guide
status: specialized
languages: cpp
-->

# 数据集特征分析

`profile_dataset` 测量稠密或稀疏 HDF5 数据集中影响索引选型、量化效果、召回率与检索速度的特征，并写出带版本号的 JSON 报告和自包含的 HTML 报告。建议在选择索引或量化方案之前先运行它，再用 [`eval_performance`](autotune_and_eval.md#性能评估工具) 验证所做的选择。

| 速览项 | 说明 |
| --- | --- |
| 层级 / 状态 | Tier 2 — 离线分析专项工具 |
| 输入 | 符合 [HDF5 数据集格式](autotune_and_eval.md#hdf5-数据集格式)的稠密或稀疏文件 |
| 输出 | `<stem>.profile.json` 与 `<stem>.profile.html` |
| 网络访问 | 无；只有配置了 AI 服务时才会联网 |
| 相关文档 | [索引与量化选型指南](selection_guide.md)、[自动调优与性能评估](autotune_and_eval.md)、[数据集特征分析：技术报告](../development/profile_dataset_design.md) |

## 适用场景

`profile_dataset` 分析的是向量数据，不是索引。如果要检查已经构建好的索引，请使用[索引诊断](diagnostics.md#索引诊断)。

| 想回答的问题 | 查看的报告部分 | 下一步 |
| --- | --- | --- |
| 文件是否适用于当前度量，是否符合 `eval_performance` 的要求？ | `input`、`invalid_values`、`norms` | 构建索引前先清理数据或修正文件布局。 |
| 文件自带的真值是否可信？ | `ground_truth` | 测量召回率之前重新计算真值。 |
| 近邻检索有多难？ | `relative_contrast`、`intrinsic_dimensionality`、`hubness` | 扩大 `ef_search` 或 `scan_buckets_count` 的扫描范围。 |
| 哪些量化方案值得尝试？ | `quantization`、`dimensions`、`pca` | 分别在开启和关闭 `use_reorder` 时做基准测试。 |
| 查询与底库向量是否相似？ | `cross_split` | 用真实查询调参，不要用底库行代替。 |
| 稀疏索引的参数如何设置？ | `terms` | 先设置 `term_id_limit`，再测试 `doc_prune_ratio`。 |

## 快速上手

```bash
VSAG_ENABLE_TOOLS=ON make release
./build-release/tools/profile_dataset/profile_dataset \
    --datapath /tmp/data/sift-128-euclidean.hdf5
```

工具会分析文件中的每个划分（`/train`、`/test`），并在当前目录写出 `sift-128-euclidean.profile.json` 和 `sift-128-euclidean.profile.html`。HTML 报告用浏览器直接打开即可，不需要服务器。进度信息输出到 stderr；stdout 上的摘要列出报告路径、指标摘要值，以及按严重程度统计的观察结论数量：

```text
profile_dataset: sift-128-euclidean.hdf5 (dense, metric l2)
  JSON report: sift-128-euclidean.profile.json
  HTML report: sift-128-euclidean.profile.html
  metrics SHA-256: 3c1f...
  observations: 0 critical 1 warning 3 notice 2 info
  AI analysis: disabled
```

- 默认构建不包含工具。直接使用 CMake 时，请传入 `-DENABLE_TOOLS=ON`，并保持 `ENABLE_CXX11_ABI` 为默认值 `ON`。
- 该程序不链接 `libvsag`，运行时不需要设置 `LD_LIBRARY_PATH`。

## 支持的输入

| 布局 | `type` 属性 | 读取的内容 |
| --- | --- | --- |
| 稠密 | `dense` 或缺省 | `/train` 与 `/test`，形状为 `(N, D)`，类型为 `float32` 或 `int8`。`uint8`、`float64` 和更宽的整数也能读取，但会被标记。 |
| 稀疏 | `sparse` | `/train` 与 `/test` 记录流。存在 `/train_offsets`、`/test_offsets` 时由它们确定记录数，实际记录数不符则报错。 |
| 多向量 | `multi_vector` | 不支持，工具会报错退出。 |

- **可选数据**：文件中如果有成对的 `/neighbors` 与 `/distances`、`/train_labels` 与 `/test_labels`，或者有 `/valid_ratios`，工具也会一并检查。
- **度量**：由 `distance` 属性决定（`euclidean` → `l2`，`ip` → `ip`，`angular` → `cosine`），可用 `--metric` 覆盖。工具也能识别 `l2` 和 `cosine` 这两个写法，但会标记出来，因为 `eval_performance` 不接受它们。
- **稀疏数据的度量**：工具支持 `ip` 和 `cosine`；`eval_performance` 对稀疏文件只接受 `ip`。
- **兼容性**：`input.eval_compatibility` 列出 `eval_performance` 会拒绝或误读的所有问题，例如缺少真值、以 `uint8` 存储、标签数组长度不符。报告会把每一项显示为警告。

## 命令行选项

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `--datapath`、`-d` | | 待分析的 HDF5 文件 |
| `--output`、`-o` / `--html` | `<stem>.profile.json` / `<stem>.profile.html` | 报告路径；`--no-html` 不生成 HTML 报告 |
| `--splits` | 文件中的全部划分 | `train`、`test` 或 `train,test` |
| `--metric` | `auto` | `auto`、`l2`、`ip` 或 `cosine` |
| `--seed` | `42` | 所有采样使用的随机种子 |
| `--sample-size` | `10000` | 每个划分采样的行数 |
| `--knn-queries`、`--knn-k` | `1000`、`20` | 在完整划分中精确检索近邻的采样行数，以及每行的近邻数 |
| `--pair-count` | `100000` | 计算两两距离分布所用的随机行对数 |
| `--clusters` | `16` | k-means 的簇数；`0` 表示跳过聚类 |
| `--pca-max-dim` | `2048` | 执行 PCA 的最高维度 |
| `--near-duplicate-threshold` | `0.01` | 近似重复的距离阈值，以两两距离中位数的比例表示 |
| `--disable` | | 要跳过的部分：`duplicates`、`knn`、`pca`、`clustering`、`hubness`、`quantization`、`ground_truth`、`labels` |
| `--duplicate-memory-mb` | `4096` | 重复检测的内存预算（每行 24 字节）；超出时只在样本上检测 |
| `--threads`、`--chunk-mb` | 全部核心、`64` | 工作线程数（最多 4096）与 I/O 块大小；两者都不影响结果 |
| `--from-profile` | | 从已保存的 JSON 报告开始：重新生成 HTML 或执行 AI 解读，不再读取数据集 |

使用 `--from-profile` 时，除非请求新的 AI 分析，已保存的分析会保留；`--output` 会写出一份报告副本。完整选项见 `profile_dataset --help`。

## 阅读报告

### 报告结构

| 部分 | 内容 |
| --- | --- |
| `schema`、`schema_version`、`generator` | `vsag.dataset_profile`、布局版本 `1.0`，以及构建时的 VSAG 版本 |
| `input` | 文件名与大小、向量类型、属性、HDF5 数据集、`eval_compatibility` 和警告 |
| `config` | 所有会影响数值的选项，以及最终使用的度量及其来源 |
| `splits.train`、`splits.test` | 各划分的指标，见[指标参考](#指标参考) |
| `cross_split` | 查询（`test`）与底库（`train`）的对比 |
| `ground_truth`、`labels` | 对自带近邻与距离的检查；标签与过滤统计 |
| `signals` | 基于规则的观察结论 |
| `determinism` | `metrics_sha256`，即除 `run` 与 `ai_analysis` 外所有部分的摘要值 |
| `run` | 开始时间、耗时、线程数、块大小和峰值内存 |
| `ai_analysis` | 可选 AI 解读的结果，仅在执行过该步骤时出现 |

### 统计范围与样本

每个指标部分都写明 `definition`（定义）和 `scope`（统计范围）：`full` 覆盖整个划分，`sample` 只覆盖样本，`mixed` 两者兼有，并逐字段标注。采样部分还带有 `sample` 对象，记录采样方法、划分大小（`population`）、采样行数与有效行数，以及该分析实际使用的行数（`used_rows`）。直方图会统计落在绘图范围之外的 `below` 与 `above` 数量；统计摘要始终覆盖全部数值。

### 基于规则的观察结论

`signals` 列出由固定规则触发的观察结论，每条都记录严重程度、规则和引用的报告字段，不需要任何 AI 服务。示例如下：

| 观察结论 | 规则 | 严重程度 |
| --- | --- | --- |
| 存在 NaN 或无穷值 | `invalid_values.total > 0` | `critical` |
| 真值与数据不符 | `ground_truth.distance_recall_at_k < 0.99` | `critical` |
| 存在精确重复 | `duplicates.duplicate_ratio > 0` | `info`；超过 1% 时为 `warning` |
| 相对对比度低 | `relative_contrast.summary.p50 < 2` | `notice`；低于 1.5 时为 `warning` |
| 存在枢纽点 | `hubness.skewness > 1` | `notice` |
| 方差集中在少数主成分 | `pca.components_for_variance.90 <= 0.25 * dim` | `info` |
| 8 位编码损失召回率 | `quantization.schemes.sq8.recall_at_k < 0.95` | `notice` |
| 查询与底库分布不同 | 范数 KS 统计量大于 0.1，或分布外比例大于 0.1 | `warning` |
| 少数词项占据多数倒排条目 | `terms.top_1pct_terms_posting_share > 0.5` | `notice` |

## 指标参考

距离遵循 VSAG 的[度量语义](../guide/core_concepts.md#度量语义)：`l2` 为平方 L2，`ip` 为 `1 - <x, y>`，`cosine` 为 `1 - cos(x, y)`。内在维度、相对对比度和近似重复需要满足三角不等式的度量，因此改用*几何*距离：欧氏距离；对 `cosine` 则使用归一化向量之间的弦距离。

### 稠密划分

| 字段 | 范围 | 定义 | 作用 |
| --- | --- | --- | --- |
| `basic` | full | 行数、维度和元素类型 | 估算内存，选择 `dtype` |
| `invalid_values` | full | NaN 与无穷坐标的数量，以及包含它们的行数 | 这些行的距离没有定义，范数与距离类指标会排除它们 |
| `norms` | full | 每个有效行的 L2 范数：摘要、直方图、变异系数、`unit_norm_ratio`、零向量、离群值 | 范数为 1 时 `l2`、`ip`、`cosine` 的近邻排序一致；范数分散会使 `ip` 偏向大范数向量 |
| `values` | full | 全部有限坐标的分布，以及偏离所在维度 6 个标准差以上的比例 | 标量量化器能否充分利用取值范围 |
| `dimensions` | full | 每个维度的均值、标准差、取值范围、零值比例、偏度和峰度，以及跨维度的汇总 | 发现无效维度；比较逐维 `sq8` 与单一范围的 `sq8_uniform` |
| `sparsity` | full | 精确为零的坐标、全零行和每行非零元个数 | 判断稀疏表示是否更合适 |
| `duplicates` | full | 取值完全相同的行，并给出示例行号 | 重复数据浪费内存，并占满 top-k 结果 |
| `pairwise_distances` | sample | 随机行对的距离与余弦相似度；`concentration_ratio` 为标准差除以均值 | 距离越集中，近邻越难区分 |
| `nearest_neighbors` | sample 对 full | 采样行在完整划分中的精确近邻：第一近邻与第 k 近邻距离、精确重复、近似重复、孤立行 | 确定范围检索半径，发现重复数据和图中难以连通的行 |
| `intrinsic_dimensionality` | sample | 由 k 个近邻距离得到的 Levina-Bickel 估计（LID），以及由前两个近邻得到的 TwoNN 估计 | LID 越高，每个查询需要的候选越多 |
| `relative_contrast` | sample | 到采样行的平均距离除以第一近邻距离 | 对比度低说明检索更难，需要更大的 `ef_search` |
| `hubness` | sample | 每个采样行出现在其他行近邻列表中的次数：偏度、从不出现的行占比、前 1% 的占比 | 枢纽点会吸引图遍历；从不出现的行很难被访问到 |
| `anisotropy` | mixed | 两两余弦的均值、均值向量范数与平均范数之比、第一主成分占比 | 向量集中在窄锥内会压缩余弦距离 |
| `pca` | sample | 解释方差、解释 50% 至 99% 方差所需的主成分数、有效秩、参与比 | 判断 `tq_chain` 中加入 `pca` 是否值得尝试 |
| `clustering` | sample | k-means 的簇大小、不均衡程度和轮廓系数 | 判断 IVF 分桶一类的粗分区是否均衡 |
| `projection` | sample | 采样行的二维 PCA 坐标 | 供 HTML 报告绘制散点图 |
| `quantization` | sample | 六种[模拟量化器](#模拟量化)的召回率与重建误差 | 判断哪些编码需要 `use_reorder` |

- **单位范数**：`unit_norm_ratio` 是范数与 1 相差不超过 1e-3 的行占比。
- **重复**：`-0.0` 与 `0.0` 视为相等，所有 NaN 视为同一个值；行与行之间通过 128 位哈希比较。
- **离群值与孤立行**：范数比四分位数再偏离三倍四分位距以上的行是离群值；第一近邻距离比上四分位数再高出这么多的行是孤立行。

### 模拟量化

`quantization` 把采样得到的底库行分别编码为 `fp16`、`bf16`、`sq8`、`sq4`、`sq8_uniform` 和 `sq4_uniform`，用采样查询检索，再与同一批数据上的精确检索结果比较，给出 recall@k、平均相对重建误差和每个向量的字节数（含元数据与对齐）。

- 模拟过程采用 VSAG 的训练范围与编码方式：`sq8` 和 `sq4` 每个维度一个范围，`sq8_uniform` 和 `sq4_uniform` 所有维度共用一个范围。
- 与 VSAG 一致，使用 `fp16`、`bf16` 和 uniform 量化器时查询也会被编码；使用 `sq8` 和 `sq4` 时查询保持全精度。
- 检索是穷举的，因此召回率只反映编码造成的损失，不包含图或 IVF 分桶的损失。请用 [`eval_performance`](autotune_and_eval.md#性能评估工具) 确认。

### 稀疏划分

| 字段 | 范围 | 定义 |
| --- | --- | --- |
| `basic` | full | 记录数、存储条目数、字节流大小、`max_nonzeros`（即 `eval_performance` 推导出的 `dim`）、是否有 offsets，以及 id 未排序或重复的记录数 |
| `invalid_values`、`norms`、`values` | full | 与稠密数据相同，基于存储的取值；`values` 还统计负值和显式零值 |
| `sparsity` | full | 空记录数、每条记录的条目数，以及在 id 空间上的密度 |
| `terms` | full | 词项 id、倒排条目、文档频率，以及文档剪枝的效果 |
| `duplicates` | full | id 与取值完全相同的记录 |
| `pairwise_distances` | sample | 随机记录对的距离与余弦相似度，以及没有共同词项的比例 |
| `nearest_neighbors` | sample 对 full | 采样记录在完整划分中的精确近邻 |
| `hubness` | sample | 与稠密数据相同 |

- **词项 id**：`terms.min_term_id_limit` 是能容纳该数据的最小 `term_id_limit`。`terms.term_id_density` 较低时，可以尝试 `remap_term_ids`。
- **倒排链**：文档频率摘要、Zipf 指数、Gini 系数和前 1% 词项的倒排占比，可以说明计算量是否集中在少数长链上。
- **剪枝**：`terms.doc_prune_retained_term_fraction` 给出 `doc_prune_ratio` 取 0.1、0.2、0.3、0.5 时，每条记录平均保留的词项比例。
- **没有共同词项的近邻**：距离恰为 1，按行号排序，并排在内积为负的记录之前。`nearest_neighbors.queries_with_fewer_than_k_overlaps` 统计与不足 k 条记录有共同词项的查询数。
- **被排除的记录**：近邻类指标会排除含非有限值或重复词项 id 的记录。

### 查询、真值与标签

| 字段 | 范围 | 定义 |
| --- | --- | --- |
| `cross_split.norm_ks_statistic` | full | train 与 test 范数的双样本 Kolmogorov-Smirnov 统计量 |
| `cross_split.standardized_mean_shift` | full | 仅稠密数据：每个维度均值的偏移，以 train 标准差为单位。`shifted_constant_dimensions` 统计在 train 中恒定、但在 test 中均值不同的维度。 |
| `cross_split.out_of_distribution_ratio` | sample | 到 train 的最近距离超过 train 内部近邻距离第 95 百分位的采样查询占比 |
| `cross_split.query_term_coverage`、`postings_per_query`、`nonzeros_ks_statistic` | sample / full | 仅稀疏数据：查询词项在 train 中出现的比例、穷举扫描需要读取的倒排条目数，以及条目数分布的 KS 统计量 |
| `ground_truth` | sample | 采样查询自带的近邻与距离，同重新计算的精确近邻对比 |
| `labels` | full | 标签数量、最大标签占比、熵、每个查询的过滤选择率、标签在底库中不存在的查询数，以及 `/valid_ratios` 的摘要 |

- **召回率**：`ground_truth.id_recall_at_k` 按 id 比较。`ground_truth.distance_recall_at_k` 统计重新计算的距离不超过精确第 k 近邻距离的不重复 id，因此并列的近邻不算错误。
- **缺陷**：统计重复的 id、超出 `/train` 范围的 id、非有限的距离，以及未按距离排序的行。
- **距离约定**：`ground_truth.best_matching_distance_convention` 给出与文件中的距离最吻合的公式，例如 `euclidean` 对应 `sqrt(L2Sqr)` 还是平方 L2。
- **带标签过滤的真值**：文件同时包含两个标签数组时，工具还会让每个查询只在与其标签相同的行中检索，与 `eval_performance` 的 `knn_filter` 模式一致。`search_scope` 给出文件中的近邻更符合哪一种检索，`scope_distance_recall` 给出两种检索各自的得分。

## 可复现性、采样与内存

- **输入相同，指标相同**：文件、选项和种子相同，在任意 `--threads` 与 `--chunk-mb` 下都得到相同的指标。比较 `determinism.metrics_sha256` 即可核对两次运行。
- **采样**：按无放回方式均匀抽取行，再按带种子的随机顺序排列。每项分析都使用该顺序中最靠前的若干行，因此每个子集本身也是均匀样本。同一种子在任何编译器和平台上选出的行都相同。
- **耗时**：每个划分读取两遍。文件较大时，大部分时间花在精确近邻检索上，减小 `--knn-queries` 可以缩短耗时。
- **内存**：稠密数据每行占用 13 字节，重复检测每行另需 16 字节（分组时为 24 字节）。所有采样类计算都受选项约束，工具从不构建 `N x N` 的距离矩阵。

可以用公开的 [ann-benchmarks](https://github.com/erikbern/ann-benchmarks) 数据集验证（`scripts/download_annbench_datasets.sh` 可下载其中几个）：

```bash
mkdir -p /tmp/data
wget http://ann-benchmarks.com/fashion-mnist-784-euclidean.hdf5 \
    -O /tmp/data/fashion-mnist-784-euclidean.hdf5
./build-release/tools/profile_dataset/profile_dataset \
    -d /tmp/data/fashion-mnist-784-euclidean.hdf5 -o run1.json --html run1.html
./build-release/tools/profile_dataset/profile_dataset \
    -d /tmp/data/fashion-mnist-784-euclidean.hdf5 -o run2.json --no-html --threads 3 --chunk-mb 8
```

两次运行输出的 `metrics SHA-256` 相同，两份 JSON 只有 `run` 部分不同。更换 `--seed` 会改变采样部分，而 `norms`、`dimensions` 等全量部分保持不变。

## HTML 报告

HTML 报告是单个文件，样式、图表和一小段脚本都内联在其中。内容安全策略会阻止所有网络请求，并且只允许页面自带的脚本运行。

- 总览页给出关键数字和基于规则的观察结论。
- 每个划分一个标签页，稠密数据与稀疏数据使用不同的图表。
- 其他标签页包括查询与底库的对比、真值、标签和 AI 分析。
- 配置页提供可搜索的指标索引，以及下载 JSON 报告的按钮。

每张图表都标明指标字段、定义和统计范围：完整划分显示 `N = ...`，样本显示 `n = ... of ...` 和种子。直方图可以切换为对数坐标；点击证据链接，可以从观察结论跳转到对应的图表。

## AI 辅助解读

AI 服务可以把聚合指标整理成发现，以及有待基准测试验证的假设。这一步默认关闭，只有配置了服务才会执行。工具先写出确定性报告，再发送请求，因此请求失败不会影响报告。

### 配置服务

| 选项 | 环境变量 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `--ai-provider` | `VSAG_PROFILE_AI_PROVIDER` | `none` | `openai` 用于 OpenAI API 及任何兼容 chat completions 的服务，`anthropic` 用于 Messages API |
| `--ai-endpoint` | `VSAG_PROFILE_AI_ENDPOINT` | 服务默认值 | 基础 URL，例如 `https://api.openai.com/v1`；以 `/chat/completions` 结尾的 URL 会原样使用 |
| `--ai-model` | `VSAG_PROFILE_AI_MODEL` | | 模型名称，必填 |
| `--ai-api-key-env` | | `VSAG_PROFILE_AI_API_KEY` | 保存密钥的环境变量名 |
| `--ai-auth-header` | | `Authorization` | 携带密钥的请求头。`Authorization` 发送 `Bearer <key>`；其他名称（如 Azure OpenAI 的 `api-key`）只发送密钥本身。 |
| `--ai-language` | `VSAG_PROFILE_AI_LANGUAGE` | `en` | 生成文本的语言：`en` 或 `zh` |
| `--ai-max-tokens` | | `8192` | 单次回复的输出上限；对先思考再回答的模型，思考内容也计算在内 |
| `--ai-timeout` | | `300` | 单次尝试的时限（秒），最多 3600 |
| `--ai-retries` | | `1` | 遇到网络错误、HTTP 429 或 5xx 时的重试次数，最多 10 |
| `--ai-dry-run`、`--ai-request-out` | | | 只构建请求而不发送，并把请求体保存到文件 |
| `--ai-output` | | | 另外把 `ai_analysis` 部分写入单独的文件 |
| `--ai-required` | | 关闭 | AI 解读失败时以退出码 3 结束；需要同时设置 `--ai-provider` |

```bash
# OpenAI；兼容服务请加上 --ai-endpoint
export VSAG_PROFILE_AI_API_KEY=...        # 不要把密钥作为参数传入
./build-release/tools/profile_dataset/profile_dataset -d /tmp/data/sift-128-euclidean.hdf5 \
    --ai-provider openai --ai-model gpt-5.4-mini

# 由 Ollama 提供的本地模型：无需密钥，数据不离开本机
./build-release/tools/profile_dataset/profile_dataset -d /tmp/data/sift-128-euclidean.hdf5 \
    --ai-provider openai --ai-endpoint http://127.0.0.1:11434/v1 --ai-model qwen2.5:7b

# 查看将要发送的完整内容，但不发送
./build-release/tools/profile_dataset/profile_dataset -d /tmp/data/sift-128-euclidean.hdf5 \
    --ai-provider openai --ai-dry-run --ai-request-out request.json

# 用中文解读已保存的报告，不再读取数据集
./build-release/tools/profile_dataset/profile_dataset --from-profile sift-128-euclidean.profile.json \
    --ai-provider anthropic --ai-model claude-sonnet-5-5 --ai-language zh
```

- **API 密钥**：工具只从 `--ai-api-key-env` 指定的环境变量读取密钥。没有任何选项接收密钥，因此它不会出现在 shell 历史或进程列表中。密钥只放在请求头里，并会从所有消息和报告中去除。
- **端点**：工具在开始分析之前检查 URL。IPv6 地址要写在方括号里（`http://[::1]:8000/v1`）。`https://` 端点要求构建时有 OpenSSL 3（`apt install libssl-dev`）；如果没有，工具会提示只能使用 `http://`。
- **Azure OpenAI**：请使用 v1 端点 `https://<resource>.openai.azure.com/openai/v1`。工具用 `max_completion_tokens` 字段发送输出上限，早于 `2024-09-01-preview` 的 API 版本不接受该字段。
- **代理**：支持 `HTTPS_PROXY`、`HTTP_PROXY` 和 `NO_PROXY`。代理必须是 `http://` URL，其他取值会使请求报错停止。本机回环端点从不使用代理。
- **时限**：所有尝试及其间隔合计不超过（重试次数 + 1）x 时限，按默认值计算是 10 分钟。无效的端点或代理设置不会重试。

### 发送的内容

- **会发送**：白名单内的聚合指标（摘要、比例、计数和较短的谱）、基于规则的观察结论、所用度量和采样配置。
- **从不发送**：向量、采样行、行号、PCA 坐标、逐维数组、直方图、词项 id、标签值、文件路径和认证信息。
- **文件名**：只有设置 `--ai-include-file-name` 时才发送。
- **大小**：无论数据有多少行，都不超过 48 KiB。指标超过上限时，依次去掉分位数、采样细节和谱；`evidence_dropped_keys` 记录去掉的字段数。

`--ai-dry-run` 可以查看完整请求。报告会记录请求的哈希（`request_sha256`）和 `raw_vectors_sent: false`。

### 回复的校验

模型必须返回一个 JSON 对象，包含摘要、发现、建议、不确定性和需要补充的测量。遇到以下情况，工具会拒绝该条目：证据缺失或不在请求中、字段不合法，或者把某个配置说成必然有效或最优。被拒绝的条目列在 `ai_analysis.rejected_items` 中。

| `ai_analysis.status` | 含义 |
| --- | --- |
| `ok` | 至少有一条发现或建议通过校验 |
| `invalid_response` | 回复格式错误或不完整、模型拒绝了请求，或没有任何有效条目 |
| `failed` | 设置无效、服务不可达、服务返回错误，或回复超过 1 MiB |
| `dry_run` | 已构建请求但未发送 |

这一步失败时，工具会输出警告并以退出码 0 结束；设置了 `--ai-required` 时退出码为 3。HTML 报告会转义模型输出的全部内容。

### 验证建议

请把每条建议都当作假设：

1. 在 HTML 报告中打开它引用的证据。如果某个采样指标接近阈值，请用更大的 `--sample-size` 重新运行。
2. 把假设转化为带基线的 [`eval_performance`](autotune_and_eval.md#性能评估工具) 对比实验，例如 `sq8` 开启与关闭 `use_reorder`，或者 `sq8` 与 `tq_chain` 中的 `"rom, sq8_uniform"`。
3. 为每个候选方案分别调整 `ef_search` 或 `scan_buckets_count`，使用数据集的真实查询，在相同召回率下比较延迟与 QPS。
4. 只有基准测试证实后才采纳改动，并把画像的 `metrics_sha256` 和基准测试配置与结果一起保存。

## 退出码

| 退出码 | 含义 |
| --- | --- |
| `0` | 报告已写出；AI 解读如有警告，也已输出 |
| `1` | 选项或输入文件无效 |
| `3` | 设置了 `--ai-required` 且 AI 解读失败；报告仍已写出 |

## 常见误区

- **采样得到的数值是估计值。** 比较两个数据集之前先核对 `used_rows`；如果某个数值决定了方案取舍，请增大 `--sample-size`。
- **模拟召回率不等于索引召回率。** 它不包含图、分桶和重排的影响。
- **LID 与 TwoNN 可能不一致。** TwoNN 只看前两个近邻，LID 使用全部 k 个近邻；两者都假设数据在局部近似均匀。
- **报告中含有由行数据派生的内容**，例如示例行号和二维坐标。分享报告时，请像对待数据集本身一样谨慎。
- **稀疏数据的指标较少。** 内在维度、相对对比度、PCA、聚类和模拟量化只适用于稠密数据。
- **AI 生成的内容即使通过校验也可能有误。** 它只提示值得测试的方向，不能代替决策。

## 下一步

- 使用[索引与量化选型指南](selection_guide.md)选择索引与量化方案。
- 使用[自动调优与性能评估](autotune_and_eval.md)测试并调优候选方案。
- 在[技术报告](../development/profile_dataset_design.md)中了解各项指标的计算与验证方法。
