# UHG 混合检索

UHG（Unified Hybrid Graph）在一张固定图上使用查询级权重检索稠密、稀疏向量对。通过 `Factory::CreateIndex("uhg", parameters)` 创建索引，在同一个 Dataset 中同时设置 `Float32Vectors` 和 `SparseVectors`，两种表示共享外部文档 ID。

返回距离为 `alpha * (1 - dense_dot) + (1 - alpha) * (1 - sparse_dot)`，越小越相似。若希望稠密分量等价于余弦距离，请在写入前归一化稠密向量；索引不自动归一化，也不校准两种分数的尺度。

## 建图

```json
{
  "dtype": "float32",
  "metric_type": "ip",
  "dim": 1024,
  "index_param": {
    "max_degree": 64,
    "neighbors_per_alpha": 32,
    "construction_candidates": 200,
    "alpha_intervals": 10,
    "hgraph": {"max_degree": 64, "ef_construction": 200},
    "sindi": {"term_id_limit": 500000, "window_size": 50000}
  }
}
```

HGraph 和 SINDI 离线生成候选。每个文档分别从两种索引取最多 `construction_candidates + 1` 个候选（包含中心点余量），合并去重后计算精确分量距离。默认在 `a / alpha_intervals`（`a=0,...,alpha_intervals`）的每个权重下选择 `neighbors_per_alpha` 个邻居，按入选频次保留最多 `max_degree` 条出边。频次相同按外部 ID 排序。查询改变权重时无需重建图。

设置 `index_param.alpha_sampling` 为 `legal_interval` 可启用区间采样。每个节点最多保留四个见证邻居，先选纯稀疏和纯稠密最近邻，再从靠前的 Pareto 层补选。见证在自身合法且两条替代距离都严格更小时遮挡候选边。默认 11 个权重中包含 0、1，最多四个点用于长度小于 0.1 的正宽窄段，其余点在合法分段内填充最大空档。默认 64 条出边优先保留见证、各定向窄段进入 Top‑32 的一个目标，以及各采样点的前四名，再以区间长度加权补齐。缩小出度或扩大采样点数时，预留名额受实际出度限制。区间仅用于建图，查询仍遍历普通邻接表。加载时使用与构建一致的模式，老归档使用 `uniform`。

设置 `alpha_sampling="grid_rng"` 后，每个节点在双路去重候选池上以 0.05 为步长，从 0 到 1 独立做 21 次贪心 RNG 剪枝。v4 归档中每个入选邻居只占一个 32 位 ID 和一个 32 位掩码，第 `k` 位对应权重 `k/20`，邻居并集不限出度。查询按最近网格点决定哪些边可走，正中间选较大的一档。向量打分仍使用查询传入的原始 α。

设置 `candidate_search="reverse"` 后，先固定所有节点的双路候选池。若节点 u 提名 v 且 v 尚未提名 u，就将 u 加入 v 的备选列表。每个节点最多接收 `construction_candidates` 个新候选，优先选择在初始候选池中被提名次数少的节点，同次数按内部 ID 升序。候选总数最多为每路预算的三倍。所有候选一起参与 21 档独立 RNG 剪枝，反向提名不直接产生可走的边。构图需临时存储所有候选 ID，可能增加出度和查询耗时。该模式需要重新构图，加载时须指定相同模式。

设置 `alpha_sampling=exact_rng` 后，UHG 对每个节点的双路去重候选池构建有向 RNG。固定 α 时，按到中心的混合距离从近到远处理候选。只有某个已保留邻居到中心、到候选的两段距离都严格小于中心到候选的距离，才遮蔽这条候选边。构图跟踪整个 α 范围内这些比较发生变化的位置。每个邻居 ID 只保存一次，随边记录全部活跃区间，包括孤立的 α。查询先检查区间，再标记邻居已访问。逐 α 的等价性以实际候选池为范围。`max_degree`、`neighbors_per_alpha` 和 `alpha_intervals` 仅用于投票模式，exact RNG 行没有出度上限。新模式的区间归档使用 v3 格式。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `candidate_search` | `dual_guide` | `legal_weighted` 可选 `pareto`，在双路引导建好的初始图上搜索多层 Pareto 候选，再按合法区间正票选边。加载时使用建图时的取值。 `grid_rng` 和 `grid_cng` 可选 `reverse`，先补充反向候选，再逐档剪枝。 |
| `grid_rng_candidates_per_alpha` | 0 | `grid_rng` 和 `grid_cng` 可设为正数。在每档混合距离排序后，按名次取最近的候选再做 RNG，包含截止位置的全部同分候选。0 表示使用完整候选池。此参数不限制出度。 |
| `cng_alpha_slots` | 21 | 仅限 `grid_cng`，可选 8 或 21 个混合权重，包含 0 和 1 |
| `cng_alpha_r` | `[1,1.01,1.02,1.05,1.10]` | 1–32 个严格递增的剪枝系数，范围 [1,2)，最多六位小数 |
| `cng_target_degree` | 18 | 每个节点在每档混合权重下的活跃出度软目标，正整数，不截断出度 |
| `cng_tau` | 0 | 有限非负的剪枝裕量，单位与距离相同 |
| `cng_alpha_r_by_slot` | 不指定 | 可选的逐档系数表，长度等于 `cng_alpha_slots`，按混合权重从 0 到 1 排列，每项必须出现在 `cng_alpha_r` 中。指定后覆盖自动选择 |
| `max_degree` | 64 | 投票模式的 UHG 最大出度 |
| `neighbors_per_alpha` | 32 | 每个采样权重保留的邻居数 |
| `construction_candidates` | 200 | 单路候选数，不含中心点余量；投票模式下不得小于 `neighbors_per_alpha` |
| `alpha_intervals` | 10 | 投票模式的构图采样点数减一，范围为 1–1000。 |
| `alpha_sampling` | `uniform` | `uniform` 和 `legal_positions` 分别使用等距点和按节点合法区间选出的采样点，均对完整候选池做 Top-k 频次投票，只保留得票的边。`legal_interval` 同时使用合法区间选边。`legal_weighted` 在每个采样点选出合法 Top-k，累加区间重叠长度作为票数，按票数选择最多 `max_degree` 条正票边，同票按外部标签升序。`exact_rng` 保存逐 α 的贪心 RNG 邻居及其活跃区间。 `grid_rng` 在 21 档上做 RNG 剪枝。`grid_cng` 在 8 或 21 档上做 α-CNG 剪枝。 |
| `hgraph` | `{}` | 稠密引导索引配置：`max_degree`、`ef_construction`、`build_thread_count` |
| `sindi` | `{"window_size":50000}` | 稀疏引导索引配置：`term_id_limit`、`window_size`、`remap_term_ids` |

HGraph 和 SINDI 保留引导召回职责。UHG 另存 FP32 稠密向量及稀疏正排向量，用于批量距离计算，增加存储以避免逐节点公共接口调用和倒排点距扫描；同时保存邻接表及稀疏范数。为保证精确分量距离，HGraph 固定 `base_quantization_type="fp32"`，SINDI 固定 `use_quantization=false`、`doc_prune_ratio=0`，两者固定 `use_reorder=false`；冲突配置会报错。

使用 `"alpha_sampling":"legal_weighted","candidate_search":"pareto"` 时，第二遍建图从每个节点的初始邻居出发，扩展仍有未访问邻接表的最浅 Pareto 层。邻居的邻居可以进入候选池。每个节点最多保留 `min(节点数 − 1, 2 × construction_candidates)` 个候选，再沿用相同的区间加权规则选边。第二遍只读初始图，构图期间需要同时容纳两套邻接表。最终索引只保存选定的图。

### 二维 α-CNG

使用 `alpha_sampling="grid_cng"` 可在每个节点、每档混合权重 `k/(cng_alpha_slots−1)` 下独立选择剪枝系数。以下参数放在 `index_param` 内。只有此模式接受 `cng_*` 配置。

```json
{
  "alpha_sampling": "grid_cng",
  "cng_alpha_slots": 8,
  "candidate_search": "reverse",
  "construction_candidates": 100,
  "grid_rng_candidates_per_alpha": 150,
  "cng_alpha_r": [1, 1.01, 1.02, 1.05, 1.10],
  "cng_target_degree": 18,
  "cng_tau": 0
}
```

候选池、可选的反向提名及每档候选名次限制沿用 `grid_rng`。到中心等距的候选互不遮挡。设 X 为中心到候选 v 的混合距离，Y 为已选且严格更近的邻居到 v 的混合距离。当 `X − Y − 2τ > (r − 1)(|Y| + τ)` 时，该邻居遮挡 v。若 Y 非负，判定与 α-CNG 一致。若 1−IP 为负，绝对值保证 r 增大时，同一个见证不会变得更容易遮挡候选。

每个 r 的临时位表示独立的贪心选边状态。选择首个达到目标的系数，若均未达标，取出度最高的一组，同度取最小系数。每组都保留完整结果。指定逐档系数表后只计算对应的系数。在默认的 21 档下使用 `cng_alpha_r=[1]` 和 `cng_tau=0` 时，相同候选池会得到原 grid_rng 的边掩码。

21 档沿用 v4，每条物理边存一个 32 位 ID 和一个 32 位掩码，其中低 21 位有效。8 档使用 v5，每行依次存 64 位出度、连续的 32 位邻居 ID 和相同数量的 8 位掩码。出度为 d 的行占 `8 + 5d` 字节。每个邻居只存一次，掩码的第 k 位表示在 `k/7` 处可走，支持不连续的活跃档位。

查询时按最近档筛边，中点取较大的一档。例如 α=0.5 时按 4/7 筛边，打分仍用 0.5。8 档搜索预取候选堆顶节点的掩码和 ID。在支持的 x86-64 CPU 上，AVX-512BW 每批最多筛 64 条边，AVX2 每次筛 32 条并处理余数。其余平台可用标量路径。两种档数共用稠密向量批量打分和稀疏正排预取。

更改这些参数需要重新构图，加载时使用与构图一致的参数。离线工具会在 `metadata.json` 的 `grid_cng_histogram` 中记录各档系数的选择次数。

## 查询

```cpp
auto index = vsag::Factory::CreateIndex("uhg", build_parameters).value();
auto base = vsag::Dataset::Make()
                ->Owner(false)
                ->NumElements(count)
                ->Dim(1024)
                ->Ids(ids)
                ->Float32Vectors(dense_vectors)
                ->SparseVectors(sparse_vectors);
auto built = index->Build(base);
if (!built.has_value()) {
    throw std::runtime_error(built.error().message);
}
auto query = vsag::Dataset::Make()
                 ->Owner(false)
                 ->NumElements(1)
                 ->Dim(1024)
                 ->Float32Vectors(query_dense)
                 ->SparseVectors(&query_sparse);
auto result = index->KnnSearch(query, 10, R"({
    "uhg": {
        "alpha": 0.3,
        "ef_search": 300,
        "entry_points": 8,
        "guide_ef_search": 100,
        "use_pruning": true,
        "pruning_scale": 1.0
    }
})");
```

默认情况下，稀疏查询向量非空且 `alpha <= 0.5` 时使用 SINDI 入口，其他情况使用 HGraph。引导结果为空时从首个顶点开始。

设置 `sparse_entry_points` 可以独立指定入口配比。示例中目标为 602 个不同的入口，其中 SINDI 提供 450 个，HGraph 提供 152 个。每个启用的引导索引均请求 602 个候选。按配额比例交错取两路结果，遇到重复 ID 时从同一路继续取，某一路候选耗尽时由另一条已启用的路补足。入口预算超过库大小时按比例缩小。空稀疏查询仍使用纯稠密入口。

```json
{
  "uhg": {
    "alpha": 0.5,
    "entry_points": 602,
    "sparse_entry_points": 450,
    "guide_ef_search": 602,
    "ef_search": 602
  }
}
```

显式配额模式允许 `entry_points` 大于 `ef_search`。UHG 先按原混合距离计算所有唯一入口的分数，再用搜索束保留最佳候选。入口配比不改变索引或邻接表，`grid_rng` 和 `grid_cng` 扩展时仍只走当前权重档激活的边。

可单独降低两路引导开销。例如，602 个入口由两路各提供 301 个时，设置 `dense_guide_ef_search=365` 可让 HGraph 首轮取 365 个候选，其中 64 个用于去重补位。设置 `sindi_query_prune_ratio=0.5` 可让 SINDI 仅保留权重最高的一半查询词项，非空查询至少保留一项。这两项设置会影响入口覆盖率和最终召回率。UHG 仍用完整查询向量计算混合距离。

`sindi_term_retain_threshold=T` 可限制 SINDI 首次引导时读取的倒排项。设索引有 W 个窗口，T 大于 0 时，每个保留的查询词在每个非空倒排分片中最多读取权重最高的 `max(1, floor(T / W))` 项。余数不再分配，T 小于 W 时实际总数可能超过 T。此设置与查询词剪枝独立，均不改变最终打分所用的完整向量。

低召回目标可在验证集上单独调整入口数与 `max_graph_expansions`，后者按实际展开的节点计数。设为 0 且候选已满 k 时，仅对入口做混合打分并取前 k 个。候选不足 k 时仍可继续走图，带过滤条件时忽略此上限。缩小预算可能损失召回。以上参数均可在查询时设置，无需重新构图。

若去重后候选不足，缩小过候选数的 HGraph 最多按完整入口数重试一次，启用任一剪枝的 SINDI 最多同时关闭查询词剪枝和倒排项截断重试一次。重试保留已选入口并跳过重复 ID。

设置 `rerank_entries=true` 后，UHG 用完整查询向量计算当前权重下的混合距离，分别重排两路候选和重试返回的新候选，再按原配额交错去重。只有选中的入口会标记为已访问并复用预先计算的分数。其余候选仍可在走图时访问。开启重排会增加候选打分和排序开销，可能改变入口覆盖率与最终召回率。

| 查询参数 | 默认值 | 含义 |
| --- | --- | --- |
| `alpha` | 0.5 | 稠密权重，范围 [0,1]，每次查询独立指定 |
| `ef_search` | 100 | 图遍历束宽，不得小于 k |
| `entry_points` | 8 | 唯一入口目标数。未指定配额时上限为图搜索束宽 |
| `sparse_entry_points` | 不指定 | SINDI 入口的整数配额，范围为 0 至 `entry_points`。其余由 HGraph 提供 |
| `guide_ef_search` | 100 | SINDI 候选预算和默认 HGraph 束宽，至少等于入口数 |
| `dense_guide_ef_search` | 不指定 | HGraph 初始束宽，整数 1 至 1000000，至少取稠密入口配额 |
| `sindi_query_prune_ratio` | 0 | SINDI 引导阶段的查询词项剪枝比例，范围 [0, 1) |
| `sindi_term_retain_threshold` | 0 | 每个词的倒排读取预算，非负整数，0 表示不限制 |
| `max_graph_expansions` | 不指定 | 满 k 个候选后生效的展开节点数上限，非负整数，省略时沿用原停止条件 |
| `rerank_entries` | false | 布尔值。按完整混合距离分别重排各路入口候选 |
| `sparse_prefetch` | true | 混合查询在稠密打分前批量预取稀疏位置表，再提前 4 条预取剪枝后保留的正排记录。仅用于内存正排，支持查询时关闭。 |
| `use_pruning` | true | 是否启用稠密优先的稀疏距离剪枝 |
| `pruning_scale` | 1.0 | γ，范围 [0,1]；1 使用 Cauchy–Schwarz 下界，更小的值属于启发式剪枝，可能降低召回 |

剪枝估计为 `alpha * dense_distance + (1-alpha) * (1-gamma*query_sparse_norm*document_sparse_norm)`。束已满且估计超过当前最差距离（加上 FP32 舍入余量）时，跳过精确稀疏距离计算。alpha=0 时跳过稠密计算，alpha=1 时跳过稀疏计算；`use_pruning=false` 关闭估计剪枝。

## 支持范围与限制

支持空索引 Build、单查询 KNN、外部 ID 过滤、并发读取、ID 导出、内存统计及 BinarySet/流/ReaderSet 序列化。加载需使用相同建图参数和维度。构建或加载完全成功后才发布索引状态。不支持 Add、Remove、UpdateId/UpdateVector、范围检索、量化向量、extra info 或属性过滤。

基库稀疏向量必须非空，term ID 严格升序且不重复，值为有限非负 FP32；查询稀疏向量允许为空。稠密值必须有限。基库 ID 不得重复或等于 -1。过滤节点仍可作为遍历桥接点；过滤非常严格时可能返回少于 k 个结果，增大 `ef_search` 可改善覆盖。

召回受离线候选池、图出度、查询束宽和剪枝比例影响，实现不使用全库精确扫描兜底。论文中的性能提升不代表本实现的性能保证；请使用业务向量及对应动态权重的精确混合 ground truth 评估 Recall/QPS。

## MS MARCO 对比实验

独立程序 `tools/uhg_benchmark` 对比生产 UHG 查询与 HGraph + SINDI 等候选预算检索。两路分别取 100、150、200、300、500 个候选，取并集、去重，对每条候选重新计算两项完整距离，按混合距离重排取 top-100。计时包含检索、去重和完整重排。UHG 束宽为 100、200、300、500、1000，入口数与束宽相同，剪枝系数为 0.3。两种方法在线稀疏查询均不剪枝。

```sh
cmake -S tools/uhg_benchmark -B build-uhg-benchmark \
  -DVSAG_BUILD="$PWD/build-release" -DVSAG_DEPS="$PWD/build-release/_deps"
cmake --build build-uhg-benchmark --parallel 8
OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64 \
  build-uhg-benchmark/uhg_benchmark \
  /data/datasets/msmarco-1024-8m-ip.hdf5 /data/results/uhg-msmarco-full 0 0 64 3
```

先构建 release 版 VSAG。实验工具还需要 HDF5、BLAS、OpenMP 开发库；`VSAG_DEPS` 指向解压后的 VSAG 依赖源码。末尾参数依次为基库条数上限、查询条数上限（0 表示全部）、离线构建线程数和计时重复次数。查询在一个线程上顺序执行。固定权重为 0.3、0.5、0.7；混合场景将这三种权重近似均分给查询，用种子 42 打乱。

精确答案穷举整个选定基库，采用 FP32 稠密、稀疏内积和双精度加权分数。Recall@100 衡量精确混合邻居的覆盖率，不是 MS MARCO 相关性标注指标。索引与答案缓存在输出目录；更改数据或参数时请使用新目录。

在命令末尾的重复次数之后传入 `legal_positions`、`legal_interval`、`legal_weighted`、`exact_rng`、`grid_rng` 或 `grid_cng` 可选择构图模式。每种模式使用不同的输出目录。验证小候选池时，末尾传入 `exact_rng dual_guide 4` 即可使用每路最多 4 个候选。

大数据集使用所选模式的邻居选择规则并行构图，然后经生产 UHG 反序列化接口加载。复用两路基线的引导索引，离线稠密束宽为 200、稀疏查询剪枝比例为 0.9；该离线构建过程独立于公共串行 `UHG::Build` 接口。报告分别记录引导索引构建时间、图构建时间和查询耗时。`metadata.json` 保存配置，`results.json` 保存 Recall@100、QPS、延迟分位数和平均并集大小。

## 查询实现与兼容性

查询为每次搜索创建一次稠密、稀疏计算器，复用邻居批次的缓冲区和池化访问标记；先批量计算稠密距离，再对通过剪枝的节点批量计算稀疏距离。无过滤查询直接复用搜索束作为输出，过滤查询保留独立结果堆，使被过滤节点仍可作为桥接节点。批次内使用固定剪枝阈值，启发式剪枝的召回率可能与逐节点实现略有不同。

静态邻接表使用 v2，连续 RNG 区间使用 v3，21 档掩码使用 v4，8 档 Alpha-CNG 掩码使用 v5。四种格式均保存正排向量。切换档数时需要重新构图。仍可读取 v1 索引，v1 使用公共距离接口回退路径。实验工具可利用原始数据升级缓存，保留原有图和引导索引。当 ID、FP32 编码及打分方式一致时，可复用 HGraph 引导搜索中的稠密距离。
