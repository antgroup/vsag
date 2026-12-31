# HGraph MCI 挂件

HGraph 可以选择构建一个 MCI（Maximal Clique Index）挂件，用于带过滤条件的 KNN
搜索。这个挂件把团信息存放在 HGraph 索引内部，并复用 HGraph 的向量存储。它不是
独立索引类型：创建索引时仍然使用 `hgraph`，不要使用 `mci`。

当主要负载是过滤搜索，并且过滤后只保留较小比例的向量时，可以启用这个功能。搜索
时，HGraph 会比较 `Filter::ValidRatio()` 和阈值，自动选择普通 HGraph 搜索或 MCI
挂件搜索。

## 构建配置

MCI 构建参数直接放在 `index_param` 下。将 `use_mci` 设为 true 或提供 MCI 构建参数
即可启用挂件。若唯一的 MCI 选项是 `mci_clique_retirement_interval`，正值会启用 MCI，
设为零或省略该字段时使用普通 HGraph。`mci_knng_source` 用于
选择构团所需 KNN 图的来源：可以从已经构建好的 HGraph bottom graph 派生，也可以
单独构建一张 ODescent 图。

```json
{
  "dtype": "float32",
  "metric_type": "l2",
  "dim": 128,
  "index_param": {
    "base_quantization_type": "fp32",
    "max_degree": 32,
    "ef_construction": 400,
    "mci_mcs": 200,
    "mci_clique_max": 50,
    "mci_alpha": 1.2,
    "mci_knng_source": "odescent"
  }
}
```

`mci_knng_source` 默认为 `hgraph`，保持现有行为不变。设为 `odescent` 时，
MCI 会直接基于已存储向量构建专用 KNN 图。若内部配置了外部 KNN 图文件路径，
外部文件的优先级高于此选项。

浮点快速路径和通用全量构建路径共用最终补覆盖流程。极大团枚举结束后，仍未被覆盖的点
会与图邻居组成兜底团；没有可用邻居时使用单点团。此流程放宽团内距离约束，按团大小上限
截断时保留当前点，并且只统计实际保存的成员关系。

| 参数 | 作用 |
| --- | --- |
| `use_mci` | 设为 `true` 时使用默认构建参数启用 MCI。 |
| `mci_mcs` | 构建团时使用的候选邻居数量。 |
| `mci_clique_max` | 全量构建时保留的极大团的最小大小。团始终完整保存，因此这是下限而非上限。 |
| `mci_knng_source` | KNN 图来源：`hgraph`（默认）或 `odescent`。 |
| `mci_alpha` | 团构建扩展系数。 |

### 增量维护参数

以下参数仍放在 `index_param` 下，控制 ADD 以及删除后存活点的修复。
删除修复读取已有点的向量，优先尝试加入已有团。

这里的度数是覆盖当前点的所有有效团中，其他存活成员的去重并集大小。
单条 Add 默认以 98 个不同邻居为目标，最多取当前其他存活点数。可用 `mci_single_add_degree` 调整。
多行 Add 和删除修复使用下列自适应公式。单条 Add 显式指定 `mci_single_add_degree=0`，
或沿用旧配置中自定义的度数下限或除数且省略新参数时，也使用该公式。

```cpp
target = N <= 1 ? 0 :
    min(N - 1,
        max(mci_incremental_degree_min,
            min(N / mci_incremental_degree_n_divisor,
                mcs / mci_incremental_degree_mcs_divisor)));
```

`N` 为当前存活向量数，包含已完成图插入的 ADD 批次，不包含已标记删除的点；
`mcs` 对应 `mci_mcs`，除法向下取整。这是停止目标，而非保证达到的最低度数或硬性上限：
加入一个完整团可能超过目标；候选耗尽或构团无进展时，也可能在目标以下停止。

迁移提示：不再支持 `mci_incremental_added_mct`。请从 `index_param` 中删除这一旧的
团数量配置，改用 `mci_incremental_degree_min`、`mci_incremental_degree_n_divisor`
和 `mci_incremental_degree_mcs_divisor`。旧键会被忽略，不会自动转换；若保留旧键且未
显式设置度数参数，将使用新默认值。由于团之间存在重叠，不同团贡献的去重邻居数量不同，
不存在一一对应的转换公式。迁移后应重新评估 recall 和增删成本，并以新配置重建旧快照，
不能认为删除参数就能保证快照兼容。

MCS 除数默认 `2`，是为了在应用度数下限之前，将自适应项限制在 KNN 候选预算的一半，
并不是将最终目标限制为团大小的一半。MCS 默认 `200`，与 `mci_clique_max` 不同。
若 `mcs=32` 且下限为 `50`，对任意 N，目标都是 `min(N-1, 50)`，并非
`max(50, N/10000)`。这是一项调参启发式，不保证一半候选会成为邻居；下限可以主导目标，
加入完整团也可能超过目标。

| 参数 | 默认值与取值范围 | 含义 |
| --- | --- | --- |
| `mci_single_add_degree` | 默认 `98`。 | 单条 Add 的不同邻居数目标。正整数指定固定目标，`0` 使用自适应公式。 |
| `mci_rabitq_scalar_cache` | 默认 `false`。 | 为符合复用条件的内存 Split RaBitQ 单条写入缓存解包后的整数码。开启后插图评分方式会变化，可写阶段会增加内存占用。 |
| `mci_clique_retirement_interval` | 非负整数，默认 `0`（关闭）。 | 单条 Add 成功后，物理行数达到该间隔的整数倍时，检查并淘汰冗余整团。 |
| `mci_incremental_join_ratio_threshold` | 默认 `0.6`；范围 `[0, 1]`。 | 多行 Add 和删除修复加入已有团时使用的重叠比例阈值，比例为当前点的 KNN 候选与团有效成员的交集数量，除以该团有效成员数量。例如团有 10 个有效成员，其中 6 个在 KNN 候选中，比例为 `0.6`：阈值 `0.6` 时满足条件，`0.7` 时不满足。还需满足团未满、加入后能增加新邻居等条件；该比例不是与每个成员逐一验证距离约束。降低阈值会放宽加入条件，提高阈值则更严格，可能使更多度数缺口依赖新建团补足。可比较 `0.5 / 0.6 / 0.7`，同时观察 recall、ADD 耗时和成员关系总量。 |
| `mci_incremental_degree_min` | 默认 `50`；正整数。 | 度数目标公式中的下限，最终仍受 `N-1` 限制。例如 `N=10000、mcs=200` 时，自适应目标为 `50`；将本参数改为 `70`，目标变为 `70`。但 `N≈3m、mcs=200` 时，下限为 `50` 或 `70`，目标都是 `100`。低度数点较多时可尝试提高下限，验证 recall 是否改善；降低下限可减少达到目标所需的维护工作，但可能减少搜索连接。调参前应先确认本参数是否实际决定目标。 |
| `mci_incremental_degree_n_divisor` | 默认 `10000`；正整数。 | 控制规模项 `N / divisor`。例如 `N=800000、mcs=200、degree_min=50` 时，自适应目标为 `80`；将除数改为 `20000`，规模项变为 `40`，最终目标受下限约束，为 `50`。减小除数会提高规模项，增大除数会降低规模项，适合调整目标随数据规模增长的速度；效果仍受度数下限和 MCS 项限制，被其他项限制时可能没有变化。 |
| `mci_incremental_degree_mcs_divisor` | 默认 `2`；正整数。 | 控制候选规模项 `mcs / divisor`，与规模项取较小值后，再应用度数下限。例如 `N≈3m、mcs=200、degree_min=50` 时，除数为 `2`，目标为 `100`；改为 `4`，目标为 `50`。减小除数可以提高目标，增大除数可以降低目标，但仍受规模项和下限限制。本参数不改变 KNN 候选数量；要改变候选规模，应调整 `mci_mcs`。 |
| `mci_incremental_clique_max` | 默认 `50`，整数且不小于 `2`。 | 限制加入已有团后的总人数，也限制多行 Add 和删除修复中新建团的大小。单条 Add 用它设置新团的初始构团门槛，人数包含新点。找到初始团后继续在完整候选池内按当前距离半径扩团。例如 `mci_mcs=400` 时，新团最多可包含 401 个点。 |
| `mci_delete_clique_size_threshold` | 默认 `30`；正整数。 | 对本批删除影响到的团，统计整批删除后剩余的有效成员数，严格小于阈值才废弃整个团：默认剩 29 个成员时废弃，剩 30 个时保留。废弃的是团及其成员关系，不是剩余存活向量；也不会扫描废弃无关的小团。这不是构建团大小上限。提高阈值会扩大废弃范围，可能增加修复成本和结构变化；降低阈值会保留更多小团。可围绕 `30` 按 `10` 小步增减，对比废弃团数、修复点数、删除耗时和 recall，不假定越大越好。若构建团大小上限低于此阈值，删除触及的这类团都会被废弃，应配套评估。 |
| `mci_delete_node_mct_threshold` | 默认 `3`；正整数。 | 从被废弃团的存活成员中，筛选预计有效覆盖团数严格小于阈值的点作为修复候选。统计时扣除本批即将废弃的团，并对候选点去重。例如默认剩余覆盖团数为 0、1、2 时进入候选，为 3 时不进入；这里统计的是团数，不是邻居度数。提高阈值会扩大候选范围，降低阈值会缩小范围；设为 `1` 时只选择预计失去全部团覆盖的候选点。可按 `3 → 4 → 5 → 6` 比较修复成本和查询质量。实际修复前会再次检查覆盖情况，进入候选不代表一定新建团。 |

以上调参方向来自代码机制，不是已验证的最优参数。建议固定数据阶段、增删 ID、
ground truth 和其他配置，每次只调整一项，同时比较查询质量、吞吐、增删耗时及内存。
例如 `N≈3m、mcs=100、degree_min=50` 时，自适应目标为 `50`；仅修改存活点数除数，
只要规模项仍不低于 50，目标就不会改变。
显式配置仍优先于默认值，加载已有索引需要匹配其序列化参数；历史实验中的阈值 3
不代表当前删除团大小阈值 30 的性能结果。

## 搜索配置

搜索参数放在 `hgraph` 搜索对象下：

```json
{
    "hgraph": {
      "ef_search": 120,
      "use_mci": true,
      "mci_seed_ratio": 0.1,
      "hgraph_valid_ratio_threshold": 0.2
    }
}
```

`use_mci` 在搜索时默认为 true，可以设为 false 来仅对本次查询关闭 MCI。
`hgraph_valid_ratio_threshold` 是搜索路由阈值：`ValidRatio()` 低于该阈值时走 MCI，
否则走 HGraph。默认值是 `0.05`。

seed 数量按 `ceil(sqrt(当前向量总数) * mci_seed_ratio)` 计算，并且至少为 1。
`mci_seed_ratio` 默认值为 `0.1`，必须是有限的非负数。最终 seed 数量不会超过
满足过滤条件的点数。

当该目标不超过 `mci_seed_max_count`、也不超过向量总数时，`mci_seed_coverage` 会把
seed 数量提高到 `ceil(mci_seed_coverage * 合法点数)`；否则覆盖项整体丢弃，而不是
截断。`mci_seed_coverage` 默认 `1.0`，`mci_seed_max_count` 默认 `32768`（`0` 表示
不限）。seed 数量不会低于 1，所以播种无法被完全关闭——把两项都设为 `0` 只会留下
一个 seed。

正因为覆盖项是整体丢弃而不是钳制，当合法集超过 `mci_seed_max_count` 时
`mci_seed_coverage` 就不起作用了：这类宽过滤查询的 seed 数量会静默退回到
`ceil(sqrt(N) * mci_seed_ratio)` 这个下限。想扩大“精确播种”的适用范围就要调大
上限，代价是更长的播种阶段。默认值 `32768` 让枚举本身在绝对量级上仍然便宜——
32768 个 inner id 是 128 KiB，可以留在 cache 里——所以饱和跳过依然划算，而不会把
宽谓词变成接近全扫描规模的播种阶段。

对于向量非连续存储的纯 MCI 路由，如果已确认有序种子列表覆盖全部合法点，就可以直接
通过现有的批量距离后端评分，省去访问标记初始化和展开队列维护。该路径要求静态 CSR、
完整合法 bitmap、没有超时设置且无需重新验证可变谓词，并在使用前校验 ID 和固定的
删除集合读视图；其他查询继续使用原有遍历。结果堆仍保留 `max(k, ef_search)` 个点，
以保持已有的重排语义。该优化仅减少执行开销，不改变种子预算、距离精度或索引格式。

MCI 挂件依赖过滤器提供合理的 `ValidRatio()`。bitset 和函数过滤器也可以
使用，但自定义 `Filter` 能给搜索规划提供更准确的选择率信息。

## 动态邻居遍历

`use_hybrid_traversal`（默认 `false`）把上面的“二选一”路由换成一次遍历：对每个
被展开的向量，在同一趟里同时处理它的两个邻居来源——

- 先按距离优先处理 HGraph 稀疏邻居，并把它们压入候选堆，这样无论选择率多低，
  搜索子图都保持连通；
- 再按谓词优先处理同一向量的团成员，这部分由一个虚拟开销预算提前截断。

当 `considered * (hybrid_filter_cost_ratio + local_selectivity)` 达到 `hybrid_vob`
时，团部分停止。其中 `hybrid_filter_cost_ratio` 是 `O_filter / O_dist`（一次谓词
过滤相对于一次距离计算的代价），`local_selectivity` 是当前邻居遍历中谓词的实时
命中率。`hybrid_vob` 非正时关闭提前停止。这两个参数默认值分别是 `0.0` 和 `1.0`，
`hybrid_vob` 的单位是 `O_dist`。

```json
{
    "hgraph": {
      "ef_search": 600,
      "use_hybrid_traversal": true,
      "hybrid_vob": 32.0,
      "mci_seed_ratio": 1.0,
      "mci_seed_coverage": 1.0
    }
}
```

遍历的 seed 来自谓词的合法集，与 MCI 路由使用完全相同的预算公式和采样器，因此两条
路线的对比不会被 seed 策略干扰。当该预算最终覆盖了全部合法点时，所有合法距离都已
算出，遍历直接由 seed 给出答案；此时跳过展开是因为它可证明是多余的，而不是近似。
`GetStatistics()` 通过 `mci_hybrid_route`（遍历实际运行时为 `"hybrid"`）、
`hybrid_seed_budget`、`hybrid_seeded_entries`、`hybrid_expansion_skipped`、
`hybrid_expanded_nodes`、`hybrid_mci_members_considered`、
`hybrid_dist_computations` 和 `hybrid_mci_stopped_early` 报告这些行为。

## 代码入口与维护

下表中的文件路径均相对于仓库根目录。

| 文件 | 重点入口 / 职责 |
| --- | --- |
| `include/vsag/index.h`、`src/index/index_impl.h` | 公共 Build/Add/Remove/Search 接口及错误包装 |
| `src/algorithm/hgraph/hgraph_build.cpp` | `Add` → `add_impl`：先插入 HGraph，再维护成功插入点的 MCI |
| `src/algorithm/hgraph/hgraph_mci.cpp` | 全量构团；`search_mci_knn`、`incremental_update_mci_clique`、`repair_mci_clique`、`force_remove_with_mci`、`maybe_compact_mci` |
| `src/algorithm/hgraph/hgraph_modify.cpp` | Remove 模式分流、图边修补、尾部 ID 搬移、存储缩容 |
| `src/datacell/clique_datacell.{h,cpp}` | 两向 CSR、delta、内存容量记账、团废弃、节点重映射和 Flush |
| `src/impl/searcher/mci_searcher.cpp` | `search_clique_view`：统一遍历 base CSR + delta + 删除标记 |
| `src/impl/label_table/label_table.{h,cpp}` | 外部标签映射、删除集合、一次查询固定删除集合的读视图 |
| `src/algorithm/hgraph/hgraph_parameter.{h,cpp}`、`hgraph_param_mapping.cpp` | 参数默认值、校验和外部 JSON 映射 |
| `src/algorithm/hgraph/hgraph_serialize.cpp` | MCI 格式版本及序列化恢复 |
| `src/analyzer/hgraph_analyzer.cpp` | 团覆盖、大小、成员数及内存统计 |

### 1.1 数据布局

基础层包含两向 CSR：`clique → nodes` 和 `node → cliques`。增量层与 ADD/删除修复共享：

| 字段 | 保存内容 |
| --- | --- |
| `delta_cliques_` | 新建团的完整成员 |
| `delta_clique_extra_` | 追加到基础团的成员 |
| `delta_node_to_cids_` | 增量产生的 node → clique 关系 |

节点删除标记、团废弃标记独立维护。Flush 清空 delta 并重建两向 CSR；它不会改变向量 inner ID，
但可能重新编号团。FORCE_REMOVE 会移动向量 inner ID，因此还必须同步重映射 MCI。
团存储在底层缓冲区容量变化时更新字节总数，`CliqueDataCell::GetMemoryUsage()` 直接读取该值。

### 1.2 ADD 与删除修复流程

1. 先把本批向量插入 HGraph，再按顺序为每个成功插入的点更新 MCI。
2. 收集至多 `min(mci_mcs, visible_total - 1)` 个互不相同的有效旧点。单条 Add 使用内存 FP32
   平方 L2、普通向量存储、关闭重复向量处理和重排，且 `ef_construction >= mci_mcs` 时，
   仅分配到底层的新点直接从 HGraph 入口点开始底层搜索；分配到上层的新点仍先沿上层下降。
   HGraph 也用这次底层搜索的结果为新点选边，因此启用候选复用可能改变底层图的边。
   Split RaBitQ 在 FP32 输入、平方 L2、两段码均驻内存、无独立重排库、无原始向量、
   无去重或重复向量处理、插图和 MCI 共用同一套完整码，且 `ef_construction >= mci_mcs`
   时也支持复用。Split 保留原有上层下降路径。可选的 `mci_rabitq_scalar_cache`
   让插图搜索以两端的整数码评分，详见 [Split RaBitQ](../quantization/rabitq_split.md)。
   `GetStats()` 的 `mci_add_candidate_reuse_count` 统计当前实例成功复用的次数，重载后从零计数。
   MCI 复用底层插入时裁边前的候选，按距离选取最近的有效点，同距时按 ID 选择。
   候选堆不可用或去重后的有效点不足时，调用常规 HGraph 搜索（`use_mci=false`）。
3. 单条 Add 先用新点与尚未覆盖的
   近邻构团，再遍历完整候选池扩团，包括先前的团已覆盖的点。扩团结束时，在所选半径下，每个剩余候选
   都无法通过与新点或某个团成员的距离检查。多行 Add 和删除修复先加入满足重叠率要求且仍有容量的已有团，
   剩余度数缺口由有大小上限的增量构团路径补充。
4. 删除只废弃受影响且删除后大小 **小于** `delete_size` 的团；从这些团中收集预计有效覆盖团数
   **小于** `delete_mct` 的存活点。修复前再次检查覆盖数，避免已经恢复覆盖的点重复修复。
5. 纯 FP32 修复从存储中取得或解码该点向量，搜索候选、加入已有团并按需创建有大小上限的新团。
   不再次调用公共 ADD 插入已有向量，也不产生新的向量标签。ADD 的候选可见范围是插入前缀；
   修复已有点时可见范围是当前整张 HGraph。

ADD 的团数限制参数已移除；`delete_mct=3` 仍是修复候选触发阈值。
自适应度数目标为 `max(mci_incremental_degree_min, min(N/10000, mcs/2))`，N≤1 时为 0，否则不超过 N-1；
N 是当前存活点数，包含图插入完成的批次，整数除法向下取整。下限默认 50，10k、mcs=200 时目标是 50。
加入完整团可以超过目标；无法继续增加邻居时允许低于目标停止。
非 FP32 修复仍保留成对距离候选路径，本指南不把 FP32 的结论推广到 RaBitQ。

### 1.3 三种维护操作

| 操作 | 向量槽位 | MCI 维护 | 是否落盘 |
| --- | --- | --- | --- |
| MARK_REMOVE（默认） | 保留，仅逻辑删除 | 小团筛选、低覆盖点修复，结果进入 delta | 否 |
| FORCE_REMOVE | 尾点搬移填洞，减少物理槽位并尝试缩容 | 批量快照、ID 重映射、修复、自动 Flush | 否 |
| 内部自动压缩 | 不删除或移动向量 | 合并 delta、移除废弃成员、压紧团编号、重建两向 CSR | 否 |

## 基准配置与 C++ 接入

### Codefilter FP32 构建配置

将下面 JSON 字符串传给 `Factory::CreateIndex("hgraph", config_json)`。
所有 MCI 构建参数直接放在 `index_param` 下，不使用嵌套 `mci` 对象。

```json
{
  "dtype": "float32",
  "metric_type": "cosine",
  "dim": 384,
  "index_param": {
    "base_quantization_type": "fp32",
    "base_io_type": "memory_io",
    "graph_type": "nsw",
    "max_degree": 32,
    "ef_construction": 200,
    "build_thread_count": 16,
    "support_force_remove": true,
    "use_mci": true,
    "mci_knng_source": "hgraph",
    "mci_mcs": 200,
    "mci_clique_max": 50,
    "mci_alpha": 1.2,
    "mci_incremental_join_ratio_threshold": 0.6,
    "mci_single_add_degree": 98,
    "mci_incremental_degree_min": 50,
    "mci_incremental_degree_n_divisor": 10000,
    "mci_incremental_degree_mcs_divisor": 2,
    "mci_incremental_clique_max": 50,
    "mci_delete_clique_size_threshold": 30,
    "mci_delete_node_mct_threshold": 3
  }
}
```

这是测试配置，不是所有库参数的默认值。`support_force_remove` 必须在创建时启用；
MCI FORCE_REMOVE 要求 flat 图存储，会自动启用反向边，并拒绝不兼容的去重、重复分组或属性存储配置。

| 参数 | 库默认值 | 基准程序 CLI / 说明 |
| --- | ---: | --- |
| `mci_mcs` | 200 | `--mci-mcs`；基准默认 50，限制候选邻居数 |
| `mci_clique_max` | 50 | `--mci-clique-max`；全量团大小上限 |
| `mci_alpha` | 1.2 | `--mci-alpha`；构团扩展系数 |
| `mci_incremental_join_ratio_threshold` | 0.6 | `--mci-incremental-join-ratio-threshold`；范围 [0,1] |
| `mci_single_add_degree` | 98 | 单条 Add 的固定邻居目标，设为零使用自适应公式 |
| `mci_clique_retirement_interval` | 0 | 单条 Add 触发整团淘汰检查的物理行数间隔 |
| `mci_incremental_degree_min` | 50 | 度数目标下限，正整数，随索引参数序列化 |
| `mci_incremental_degree_n_divisor` | 10000 | 度数目标中的存活点数除数，正整数 |
| `mci_incremental_degree_mcs_divisor` | 2 | 度数目标中的 MCS 除数，正整数 |
| `mci_incremental_clique_max` | 50 | `--mci-incremental-clique-max`；至少 2；基准未指定时继承 `mci_clique_max` |
| `mci_delete_clique_size_threshold` | 30 | 正整数；默认废弃剩余有效成员数小于 30 的受影响团，恰好为 30 时保留 |
| `mci_delete_node_mct_threshold` | 3 | `--mci-delete-node-mct-threshold`；正整数，严格小于才修复 |

例如 `delete_size=4` 会考虑删除后只剩 0–3 个成员的受影响团，并不废弃所有包含被删点的团。
没有小团被废弃时，单独提高 `delete_mct` 可能完全不触发额外修复。

### 搜索配置

```json
{
  "hgraph": {
    "ef_search": 320,
    "use_mci": true,
    "mci_seed_ratio": 0.1,
    "hgraph_valid_ratio_threshold": 1.0
  }
}
```

构建用 `index_param`，搜索用 `hgraph`。库的路由阈值默认是 **0.05**；上面和基准程序使用 **1.0**，
使选择率低于 1 的过滤查询优先尝试 MCI，仍不能保证每次一定走 MCI。
必须提供实际过滤器及合理的 `ValidRatio()`；不要伪报选择率来强制路由。
`use_mci=false` 可在同一个索引上对照普通 HGraph 搜索。

### C++ 调用片段

以下是接入片段，不是完整数据加载程序。`config_json`、`search_json` 为前面的 JSON 字符串；
`base`、`added`、`query` 是调用方准备好的 Dataset，`filter` 是过滤器，`removed_labels` 是外部标签数组。
使用 `Owner(false)` 时，调用方应保持向量及标签缓冲区在调用期间有效。

```cpp
auto created = vsag::Factory::CreateIndex("hgraph", config_json);
if (!created.has_value()) {
    throw std::runtime_error(created.error().message);
}
auto index = created.value();
auto check = [](const auto& result) {
    if (!result.has_value()) {
        throw std::runtime_error(result.error().message);
    }
};

auto built = index->Build(base);
check(built);
// Build/Add 返回未成功插入的标签；也要检查列表，而不只检查 expected。
if (!built.value().empty()) {
    throw std::runtime_error("some initial vectors were not inserted");
}
auto removed = index->Remove(removed_labels, vsag::RemoveMode::FORCE_REMOVE);
check(removed);
// 改为 MARK_REMOVE 即保留物理槽位；removed.value() 是实际删除数量。
auto appended = index->Add(added);
check(appended);
if (!appended.value().empty()) {
    throw std::runtime_error("some added vectors were not inserted");
}
// MCI 自动压缩，不需要也不再提供公共 Flush 调用。
auto result = index->KnnSearch(query, 10, search_json, filter);
check(result);
```

Remove 使用外部标签，不接受把内部槽位当成标签；物理删除后不要缓存 inner ID 或团 ID。
完整的 Dataset 与 Filter 示例见 `examples/cpp/324_feature_hgraph_mci_companion.cpp`。

## Add、删除、序列化和统计

通过扁平构建参数启用 MCI 后，`HGraph::Add()` 先完成 HGraph 插入批次，
再更新成功插入点的 MCI。单条 Add 在候选池上构建局部极大团。多行 Add 先尝试加入合适的已有团，
再为剩余邻居缺口构建增量团。

这一批次的 MCI 维护是逐行串行进行的：`HGraph::Add()` 按插入顺序遍历成功插入的行，
对每一行调用 `incremental_update_mci_clique`（随后 `maybe_compact_mci`），然后才处理下一行。
1.0 上没有分块规划阶段、没有跨行共享的冻结只读视图，也没有并行计划合并，因此维护顺序就是
插入顺序。不同线程数仍可能得到不同的候选 KNN 集合，因为候选检索本身由 HGraph 构建线程并发执行。

初始数据已经齐备时，建议先用 `Build()` 批量构建。流式写入可创建空 HGraph，
每次向 `Add()` 传入只含一条向量的 Dataset。

使用 [split RaBitQ](../quantization/rabitq_split.md) 从空索引逐条写入时，
建议先用有代表性的样本调用 `Train(sample)`，再逐条调用 `Add()`。
设置 `store_raw_vector: false` 后，MCI 局部构团使用两个点的完整 `x+y`
量化码计算点对距离，因此写入时可能读取磁盘上的补充码。设置
`store_raw_vector: true` 时，MCI 仍用原始向量计算点对距离。

单条 Add 创建新团时，先从度数缺口、未覆盖候选数和 `mci_incremental_clique_max - 1` 三者中
取最小值，作为初始需要补充的近邻数。找到初始团后再扩展为局部极大团，因此最终人数可以超过初始门槛，
新增邻居也可以超过度数缺口。孤立点没有可用邻居时会得到单点团。

从空索引逐条写入时，可以把 `index_param.mci_clique_retirement_interval` 设为正整数，
定期检查冗余团。检查过程从旧到新考察有效团，只使用团成员关系，与查询过滤条件无关。
成员数严格大于当前单条 Add 有效度数目标的团
算作大团。目标为 98 时，99 人团中的每个点都有 98 个不同邻居。原先有大团的点至少保留一个
大团。原先没有大团的点保留全部原有团入口。只有删除后每个成员都满足对应条件，才淘汰整团。

将间隔设为 `1`，每次单条 `Add()` 返回前就会淘汰符合条件的团。MCI 在内存中记录每个点所属的
有效大团数。度数目标稳定时，只更新受影响成员的计数，并按创建顺序复查新团和受影响的旧团。
设计数为 `L(v)`。小团中的每个成员都要满足 `L(v) >= 1` 才能整团淘汰。大团退役会让每个成员失去一份
大团覆盖，因此要求每个成员都满足 `L(v) >= 2`。只有 0 升到 1 或 1 升到 2 会让原本必须保留、成员不变的旧团
获得退役资格，沿这些点的反向入口即可找到这些团。整团淘汰立即对两个查询方向生效，从点查团会跳过该团，从团查成员会得到空集。
保留下来的团维持其完整成员和构团时的局部极大性。

从快照恢复后的首次退役检查会重建常驻计数，度数目标改变等使计数失效的操作也会触发重建。
间隔为 `1` 时，若已淘汰的团槽位至少有 4,096 个且占全部槽位的一半或以上，
触发条件的那次 Add 会同步重建两向 CSR，可能出现延迟尖峰。若这次压实分配内存失败，
该条写入和逻辑退役仍然生效。后续每次增量检查都会重新判断压实条件。
索引空闲时，已退役的槽位可能一直占用内存。只要仍有待整理的单条写入，
`Serialize()` 和 `SetImmutable()` 在低于阈值时也会整理两向 CSR。

间隔为 `N > 1` 时，单条 Add 使物理行数达到 `N` 的整数倍才会触发全量退役检查。
MARK_REMOVE 保留物理槽位，连续单条追加仍会到达下一个整数倍。FORCE_REMOVE 会减少物理行数，
批量写入也可能跨过整数倍，因此混合负载下无法保证每调用 `N` 次就检查一次。
收尾时若仍有待整理的单条写入，也会全量检查。用实际过滤条件评估查询召回和吞吐。
若写入期间也提供查询服务，应同时测试写入期间的表现。

恢复写入时，用相同参数创建 HGraph，调用 `Deserialize()`，然后追加下一条向量。
[C++ 示例](https://github.com/antgroup/vsag/blob/1.0/examples/cpp/325_feature_hgraph_mci_clique_retirement.cpp)
逐条插入 152 个独热向量，每条执行退役，生成快照，恢复后用带过滤的 MCI 查询找到新插入的向量。
在仓库根目录执行以下命令。

```sh
cmake -S . -B build -DENABLE_EXAMPLES=ON
cmake --build build --target 325_feature_hgraph_mci_clique_retirement
./build/examples/cpp/325_feature_hgraph_mci_clique_retirement
```

`MARK_REMOVE` 会同步更新 MCI 挂件。删除一个点后，若受影响团剩余的有效成员数
不小于 `mci_delete_clique_size_threshold`，该团会被保留；只有更小的团才会被废弃。
MCI 仅收集这些废弃团中预计有效团数低于 `mci_delete_node_mct_threshold` 的有效点，
并通过与 `Add()` 相同的增量加团/构团流程修复它们，因此新增关系和团仍然复用
Add 的 delta 存储。这样无需重建完整的一跳邻居集合。
`MARK_REMOVE` 仍是默认模式：只做逻辑删除，不回收向量槽位。

启用 `index_param.support_force_remove: true` 后，可调用
`index->Remove(ids, vsag::RemoveMode::FORCE_REMOVE)` 物理删除指定向量。
无论是否启用 MCI，物理删除都要求使用 flat 图存储，并自动启用底层图和上层图的反向边。
同时启用物理删除和 `deduplicate_storage: true` 时，创建索引会失败。
启用 MCI 时，物理删除与 `graph_storage_type: "compressed"`、`support_duplicate: true`
或 `use_attribute_filter: true` 的组合也会在创建索引时被拒绝。
未启用 MCI 且向量独立存储时，[HGraph](../indexes/hgraph.md) 仍可重载这些配置的索引。
请对此类索引使用 `MARK_REMOVE`。对已有标签的物理删除会在修改索引前被拒绝。
已有未启用该选项的索引需要重新构建。

标准 RaBitQ 在执行 `FORCE_REMOVE`（无论是否启用 MCI）或启用 MCI 后执行
`MARK_REMOVE` 时，需要计算已存向量之间的距离。建库时可设置 `store_raw_vector=true`，
或设置 `use_reorder=true` 并将 `precise_quantization_type` 设为 `sq8` 或 `fp32`。
如果只有标准 RaBitQ 编码，且请求中有可删除的 ID，操作会在修改索引前返回
`UNSUPPORTED_INDEX_OPERATION`。Split RaBitQ 可直接使用完整的 `x+y` 位编码进行修复，
无需保留原向量。

物理删除先修补 HGraph 边，再用尾部向量填入删除位置，同时更新标签和图引用。
MCI 根据同一 ID 映射重建两向 CSR，保留未被指定删除的软删除标记，并通过 Add
共用的增量构团流程修复小团中覆盖不足的点，最后自动 flush 并缩小向量/图存储。
同批重复 ID 只计一次，不存在的 ID 不计数；已软删除的 ID 也可以显式物理删除。
成功后，物理槽位数减少，后续 Add 从新的尾部追加，不再积累本次删除的旧槽位。

FORCE_REMOVE 与 Add、MARK_REMOVE、Flush 串行。ID 搬移及最终缩容阶段阻塞查询；
修复阶段释放 force-remove 锁，MCI 仍未发布，查询可能回退到 HGraph。
该操作不承诺事务回滚：出错前已经完成的物理删除可能保留，未完成的 MCI 不会发布给
快速搜索。CSR 替换本身在分配成功后才提交，但操作期间新旧缓冲区会同时占用内存。
实际 RSS 还受分配器和 IO 分块大小影响，不能保证与索引统计内存同比例下降。

单条 Add 把新增团写入 delta，查询可以立即访问。持续单条追加时，delta 的内存占用随待合并成员关系增长。
查询按访问到的点和团读取对应的 delta 行。打包过滤可同时扫描基础行和增量行。
MCI 先检查点是否有效，再标记已访问。遍历期间即使多个团包含同一个点，
用户谓词拒绝该点后也不会对它重复调用。
调用 `Serialize()` 保存或 `SetImmutable()` 冻结时，
一次性将待整理的单条 Add 合并入两向 CSR。满足打包过滤条件时，内存中的索引和
重新加载的快照都可走 CSR 打包过滤路径。

多行 Add 和 MARK_REMOVE 共用 100 个成功增删向量的整理阈值，计数包含单条 Add。
多行 Add 每插入一行检查阈值，MARK_REMOVE 在整批删除修复完成后检查。
FORCE_REMOVE 在重映射后整理。整理成功、全量重建或加载快照后，计数清零。

内部 flush 合并新建 delta 团和
基础团追加成员，移除废弃团及已删除成员，压紧团 ID 并重建 node → clique 关系。
flush 会清空 delta，但保留向量 inner ID 和删除标记；重复执行不改变有效成员关系。
它不重建 HGraph，也不写入磁盘，持久化仍需调用 `Serialize()`。

flush 与 Add/Remove 串行执行，构建和发布新 CSR 期间持有团存储独占锁，查询可能等待。
所有替换缓冲区分配成功后才发布，分配失败不会破坏原有团数据。
自动维护遇到分配失败会保留 delta，不让已完成的 ADD/MARK_REMOVE 因压缩失败而报错，
下次触发整理时重试。这不改变 FORCE_REMOVE 原有的错误语义。
临时内存需要同时容纳新旧 CSR；不要跨 flush 保存并复用团 ID。
加载已验证的紧凑 CSR 时，若没有 delta 成员、空团行或删除/废弃标记，会保留干净状态，
首次 flush 不再重建 CSR；其他快照仍保守地在 flush 时进行压缩。

启用读锁时，MCI 和混合遍历在一次查询中用同一把共享锁固定 CSR、delta 和删除标记，
确保跨点展开时团 ID 始终有效。MCI 对连续 FP32 向量在 Add/Remove 后、flush 前后
均可直接计算距离。统计字段
`mci_raw_float_csr` 也包含直接遍历 delta 的快速查询。其他向量布局复用相同的遍历和
候选队列，通过其原有距离接口计算。删除集合在一次 MCI 查询期间固定，先检查用户
过滤条件，再检查删除集合，避免每访问一个点都获取删除集合锁。

Add/MARK_REMOVE 期间 MCI 可能暂时不可用，并发查询仍按已有语义回退到 HGraph，
不保证修改期间的完整召回；图入口点已删除时，回退结果可能为空。
单条写入、批量维护或序列化期间都可能触发整理，查询在必要时等待团存储锁。
回退查询在结果打包前，会根据同一删除集合视图重新检查候选 ID，丢弃遍历过程中
被删除的旧候选，包括同一 label 已在新槽位重新添加的旧槽位。
这并不意味着整个并发查询具有事务快照语义。
若候选在遍历期间被删除，即使索引仍有足够的存活向量，KNN 回退结果也可能不足 `k` 条。
并发修改期间结果为尽力返回，不执行第二轮补齐搜索，因为补搜同样可能遇到新的修改。

团数据会作为 HGraph 索引的一部分序列化。加载 HGraph 索引时，
MCI 挂件会自动恢复。

`GetStats()` 会包含以下 MCI 质量字段：

- `mci_has_index`
- `mci_total_nodes`
- `mci_covered_nodes`
- `mci_total_clique_count`
- `mci_retired_clique_count`
- `mci_inactive_node_count`
- `mci_total_membership_count`
- `mci_avg_membership_per_node`
- `mci_avg_clique_size`
- `mci_max_clique_size`
- `mci_memory_usage`

## 示例

最小构建和过滤搜索流程见
[`examples/cpp/324_feature_hgraph_mci_companion.cpp`](https://github.com/antgroup/vsag/blob/main/examples/cpp/324_feature_hgraph_mci_companion.cpp)。

## 评测说明

开发阶段使用的 benchmark、脚本及原始结果不属于本 PR；下表字段说明历史测试程序产出的 CSV 格式。

### 如何读结果

五阶段保护评测查询的 top-k 真值点，五次使用同一真值；随机增删不保护真值点，
每个检查点从精确全库排序中取当前存活 top-k。两种实验不能混用 recall 结论。

| CSV 字段 | 解释 |
| --- | --- |
| `stage`、`active_vectors`、`index_elements` | 阶段、存活数量、索引对外元素计数；后者不能代替物理存储统计 |
| `ef_search`、`recall_at_k`、`qps` | 搜索宽度、recall、计时吞吐；固定 ef 不等于固定质量 |
| `build_seconds`、`mutation_seconds`、`flush_seconds` | 历史构建、增删与显式整理耗时。启用定期淘汰后，单条 Add 也会在检查点整理团存储。 |
| `index_memory_bytes`、`vector_memory_bytes`、`graph_memory_bytes`、`mci_memory_bytes` | 索引及分项统计，不是进程 RSS |
| `mci_route_ratio`、`mci_raw_float_ratio` | MCI 路由与直接 FP32 路径命中比例；不能只看配置判断路由 |
| `mci_total_cliques`、`mci_delta_cliques`、`mci_total_memberships` | 团数、增量团数、成员关系总数 |
| `avg_dist_cmp`、`avg_hops`、`avg_seed_count` | 距离计算、遍历及 seed 开销，用来分析 QPS 变化 |

MiB = bytes / 1,048,576。相同阶段不同 ef 行会重复阶段内存/耗时，不能相加。
QPS 是多线程吞吐，`1000 / QPS` 不是单请求延迟；当前 CSV 不含延迟分位数或逐阶段 RSS。

本 PR 不包含原始结果文件；这是适配新版 main 前的开发版本测量，不是当前 PR HEAD 的重新压测。

## 回归测试与边界

```bash
make debug VSAG_ENABLE_TESTS=ON COMPILE_JOBS=12
build/tests/unittests '[mci],[LabelTable],RaBitQSplitDataCell serialize and methods'
```

文档编写前验证：C++ 定向测试 38 个用例、3,294 条断言通过；脚本测试 10+1+3 项通过，
其中两个集成测试当时使用 Debug 基准程序作正确性验证。未完成全量 lint、全量测试和 90% 覆盖率验证。
review 后另补充了反向边恢复及加载后 FORCE_REMOVE 回归。大数据集加载复测、ABI、序列化兼容
及更全面的并发修改仍需独立验证；不能把定向测试当作生产就绪证明。

## 可选的内存 RaBitQ 搜索与磁盘 SQ8 精排

在 `hgraph` 搜索对象中设置 `mci_use_memory_quantization: true`，让 MCI
种子和团成员使用内存中的 RaBitQ base 评分。默认值为 `false`，保留原来使用
最高可用精度的 MCI 路径。该查询参数不要求重建索引，不改变序列化格式，也不改变
路由规则、范围搜索、迭代器搜索或 Hybrid 联合遍历。

例如建库时设置 `base_quantization_type: "rabitq"`、
`base_io_type: "block_memory_io"`、`use_reorder: true`、
`precise_quantization_type: "sq8"`、`precise_io_type: "buffer_io"`，并提供
`precise_file_path`。查询时使用：

```json
{"hgraph":{"ef_search":200,"use_mci":true,"mci_use_memory_quantization":true}}
```

现有规则选中 MCI 后，种子评分、前沿初始化和团扩展只读取内存 base。
即使种子覆盖全部合法点，也保留 `max(k, ef_search)` 个候选。开启精排时，只有
这些最终候选读取 precise；因此作为最终候选保留下来的种子可以在精排阶段读取
SQ8。RaBitQ 的评分不作为 SQ8 的内积复用。`enable_reorder: false` 时，结果
保留 RaBitQ 距离，MCI 搜索不读取 precise。量化候选筛选可能改变召回，需要在
相同 Recall@k 下比较性能并调整 `ef_search`；SQ8 距离也不是原始 FP32 距离。

该 base 评分路径与 `mci_packed_filter`、`mci_batch_distance` 组合使用。
SIMD pack 先筛选静态 CSR 团成员，再将首次访问且存活的成员收集为每批最多
64 个 ID 的 base 距离调用。重叠团与种子先去重再评分，选择下一父节点之前
提交剩余批次。该路径将 base 传给距离接口，precise 只在最终精排时访问。

内存量化路径展开紧凑的静态 CSR 团时，会自动提前 4 个团预取成员 ID。
从成员行起点每隔 64 字节预取一条缓存行，每团最多 5 条，短行只预取行内地址。
启用 packed 过滤时，搜索会在查询私有位图中清除已访问的种子和团成员，
后续团在 SIMD 过滤阶段就能跳过这些 ID。

MCI 用完整位宽评分时，RaBitQ base 必须全部驻留内存。若 split 索引把 x-bit
过滤码放在内存、y-bit 补充码放在磁盘，请按下例开启低位评分。

要在该 MCI 新路径上使用与 HGraph 相同的 one-bit 评分分派，还需设置
`rabitq_one_bit_search: true`，其默认值仍为 `false`：

```json
{"hgraph":{"ef_search":200,"mci_use_memory_quantization":true,"rabitq_one_bit_search":true}}
```

种子评分、完整种子扫描和团扩展将调用 HGraph 使用的
`QueryWithDistanceLowerBound()`。split RaBitQ 后端使用内存中的 x-bit 过滤码评分；
普通 RaBitQ 与 HGraph 一样回退到完整 base 评分。打开查询参数不会自动给已有的
普通 RaBitQ 索引增加 split 码或新的 one-bit 表示。补充码在磁盘时，MCI 低位遍历
对退化记录也只使用内存中的过滤码。最终重排才读取 y-bit 补充码，得到 x+y 位宽的距离。

当精排使用同一 RaBitQ base 时，通过 HGraph 现有精排接口恢复符合下界条件的
候选，因此可能精算超过 `ef_search` 条记录。独立 SQ8 精排只接收保留的
候选堆，不把 RaBitQ 下界当作 SQ8 下界使用。与 HGraph 一样，即使没有单独配置
精排，`enable_reorder: true` 也会对 one-bit 结果使用完整位宽的 base 进行精算；
`enable_reorder: false` 则保留粗评分结果。

## 压缩过滤位图与按点限制团激活

以下参数位于搜索 JSON 的 `hgraph` 对象内，作用于分流后的 MCI 路径。
它们不改变稀疏图搜索或 `use_hybrid_traversal=true` 的联合展开算法。

| 搜索参数 | 默认值 | 含义 |
| --- | --- | --- |
| `mci_use_memory_quantization` | `false` | 独立 MCI KNN 使用内存中的 RaBitQ 编码对种子和团成员评分。split 低位模式只在最终重排读取 y-bit 补充码。 |
| `mci_packed_filter` | `true` | 从完整的合法 inner ID 或身份映射下的字节位图构造查询私有的单比特位图。静态 CSR 支持运行时选择 AVX512／AVX2 和标量回退，保留成员顺序；没有完整来源时沿用原谓词检查。 |
| `mci_batch_distance` | `true` | 每批最多对 64 个首次访问的合法点调用距离接口；选择下一父节点和检查收敛前提交剩余批次。FP32 内核可能选择不同的严格等距 ID。 |
| `mci_activation_cap` | `0` | 每个展开点只考虑其存储顺序中的前若干条团归属，0 表示不限。已经访问过的团仍占用前缀。这会改变搜索图，可能降低召回。 |
| `mci_hops_limit` | `4294967295` | 独立于旧 HGraph `hops_limit` 的深度限制：种子深度为 1，孩子深度为父节点加 1；达到限制的点已经打分，但不继续展开。 |
| `mci_expansion_idle_window` | `0` | 连续若干父节点没有成功插入新候选时结束，0 为关闭。判断的是候选队列，不只是最终 top-k 结果堆。 |
| `search_no_lock` | `false` | 同步查询期间跳过索引读锁。调用者必须排除一切索引修改和销毁；查询内部 `parallelism` 必须为 1，可运行多条独立并发查询。共享可变查询池仍保留同步。MCI 无锁路径要求已经压实的静态 CSR，存在待合并 delta／墓碑时拒绝执行。 |

关闭压缩位图和距离合批，保持激活上限为零、深度与收敛参数为默认值，可关闭这些优化。
分流 MCI 与联合 Hybrid 使用相同的 coverage 种子预算；种子已经计算全部合法点时，
直接跳过团展开和 packed bitmap 构造。

完整 ID 集合的准备只在验证标签为身份映射后直接转换，其余情况仍查询反向映射表。
未知标签和已删除标签被排除，重复 ID 被去重，已排序的输入无需再次排序。
工作线程复用临时缓冲区，同时保证并发及嵌套查询不会覆盖彼此的数据。
遍历的 epoch 标记和压缩成员缓冲区也按嵌套深度使用独立缓存槽。最外层查询返回后，
每个工作线程最多保留两个缓存对象；更深层的临时槽在全部活动视图结束后释放。
团遍历中，只有回调来源的过滤器会记录已判定的 ID（包括拒绝点），重叠团不会重复执行同一点的过滤回调。
压缩位图路径可根据已准备的完整合法集合省略用户回调。这里不统计种子收集或合法集合准备阶段的判定次数，
并要求过滤谓词在一次查询期间保持不变。若查询过程中成员资格发生变化，结果可能与前后任一版本的过滤集合都不一致。
这些准备工作仍计入查询时间。
可变索引的有锁查询在计算新访问点的距离前，会按当前标签重新检查过滤条件，避免标签重命名绕过谓词。
距离读取等其他公共索引操作也会在入口恢复默认锁策略。
嵌套的公共同步搜索在 API 入口先恢复默认加锁；HGraph 再应用本请求自己的 `search_no_lock` 设置（默认 `false`），
其他后端不会继承外层 HGraph 的无锁选择。
返回或异常退出后恢复外层策略。
回调也必须遵守外层查询禁止修改和销毁索引的约定。

要获得有用的团激活顺序，在构建的 `index_param` 中设置
`"mci_clique_activation_order": true`，默认关闭。排序先贪心选择对该点既有输入 KNN
候选带来最多新增覆盖的团，再按近边密度排列剩余团。归属不超过 32 个团的点保持原顺序。
该过程不新增距离计算，直接重排现有“点→团”CSR，使用当前 MCI 格式序列化，
无需额外 sidecar 或持久化的归属副本；它与全局团 ID 重排序是两项不同的操作。

对于开启排序的新建静态索引，激活上限至少为 `max(32, 输入 KNN 行宽)` 时，能保留原团已经
表示的全部输入 KNN 边，包含未重排的短行。这不保证保留过滤后所需的更远邻居，也不保证过滤召回。旧索引不排序仍可使用，
但限制的是它原有的存储顺序，而非有意义的激活优先级。建议在开启排序的索引上调节非零上限并重新验证召回。
这是位置前缀，不是新增团的配额：前缀中的团若都已访问，该父节点就不会展开新团。
上面的 KNN 边性质描述的是截断后存储图的覆盖，不保证每个父节点能新增多少工作，也不保证召回。
增量修改和压实保留归属关系，却可能改变优先级；
需要完整重建才能恢复构建时的贪心顺序，并重新验证召回，不能假设 flush 会恢复排序。

例如，采用少量种子的纯 MCI 查询可以配置为：

```json
{
  "hgraph": {
    "ef_search": 80,
    "use_mci": true,
    "use_hybrid_traversal": false,
    "hgraph_valid_ratio_threshold": 1.0,
    "mci_seed_ratio": 0.05,
    "mci_seed_coverage": 0,
    "mci_activation_cap": 128,
    "mci_hops_limit": 9,
    "mci_expansion_idle_window": 0,
    "mci_packed_filter": true,
    "mci_batch_distance": true,
    "search_no_lock": true,
    "parallelism": 1
  }
}
```

以上只是工作量控制的示例，不是跨数据集通用的召回参数。应在验证集标定 cap、种子预算和 ef。
压缩位图与合批降低执行开销，团激活、深度和收敛限制还会以召回为代价减少搜索工作。

有锁与无锁的分流 MCI 都在 HGraph 导航前先尝试执行；成功时不会计算无用的导航距离，也不申请
HGraph 访问列表。MCI 不可用时仍正常回退到图导航与搜索。
