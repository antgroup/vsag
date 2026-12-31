<!-- vsag-doc
tier: 3
category: index
status: experimental
languages: cpp
-->

# SINDI Tiered

通过 `Factory::CreateIndex("sindi_tiered", parameters)` 创建独立的稀疏内积索引。索引支持单条 query 的 k-NN 检索和 ID 过滤，只能构建一次，不支持增量更新或范围检索。文档标签应唯一，同一向量内的词项不能重复，权重须为有限非负数。

```json
{
  "dtype": "sparse",
  "metric_type": "ip",
  "dim": 1024,
  "index_param": {
    "adaptive": true,
    "memory_budget": 14630000000,
    "use_reorder": true,
    "rerank_type": "fp16",
    "rerank_io": {
      "type": "async_io",
      "file_path": "/data/index/shard-0.fp16"
    }
  }
}
```

- 每个词项的头部倒排负责产生候选，窗口内的中部倒排为候选累加分数。尾部按文档存储，只对入围文档计分。同一个词项可以跨层，每条保留的倒排项只存一层。
- 设置 `adaptive: true` 后，构建器根据文档权重、倒排长度和块内文档数选择分层边界、窗口大小和量化位宽，无需 query 样本。可选的 `memory_budget` 以字节为单位，限制 `GetMemoryUsage()` 统计的索引内存，包含标签和重排偏移表。原始数据、构建临时空间和检索临时空间需要另行预留。指定的预算无法容纳必要结构时，构建会失败。指定预算后，构建器按可容纳的倒排项数选择权重阈值。省略该参数时，保留的权重平方和达到块内总量的 98% 后即可停止纳入更小的权重。计算这个软目标时会排除孤立的极大值，这些值仍占用存储空间。
- 自适应模式下，如果同一倒排头部的相邻权重相差过大，导致较小的权重在统一量化时舍入为零，构建器会单独保存离群权重，为其余权重重新确定量化范围。新增空间计入 `memory_budget`。可在 `GetStats()` 返回的各个块中查看 `outliers`，即单独保存的权重数。
- 省略 `adaptive` 或设为 false 时，手动模式的默认参数为 `head_size=20506`、`middle_end=262144`、`window_size=8192`、`min_weight=0.038` 和 `tail_threshold=0.045`。自适应模式仅允许覆盖其中的 `window_size`。指定 4096 或 8192 分别使用 4 bit 或 3 bit 的中部权重，省略时由各块自行选择。强制窗口的目录占用计入预算，加载时指定的窗口须与已存布局一致。两种模式的 `build_thread_count` 均默认为 1。
- 两种构建模式均可设置 `index_param.low_memory_build=true` 来减少临时内存占用，默认关闭。构建器先为各桶预留容量，排序后将每条临时倒排记录从 8 字节压缩到 6 字节。索引布局、快照格式和检索参数保持不变。
- 在 C++ 中处理大规模输入时，可将词项 ID 和权重数组映射到只读文件，设置 `Dataset::Owner(false)`，并保留映射和行描述信息直到 `Build` 返回。构建器可能多次读取输入。构建峰值仍取决于输入的驻留量、保留的倒排项、重排数据和内存分配器。自适应模式下的 `memory_budget` 仅约束最终索引的内存占用。
- 两种模式均可启用 FP16 或 FP32 重排。将 `use_reorder` 设为 true 并指定 `rerank_io`。`rerank_type` 支持默认的 `fp16`（文档权重上限 65504）和 `fp32`。手动模式的剪枝阈值须小于 16，文档权重不受此限制。
  - 内存重排使用 `"rerank_io": {"type": "memory_io"}`，不填 `file_path`。
  - 使用磁盘重排时，将 `rerank_io.type` 设为 `"async_io"`，为每个索引指定独立、可写的 `rerank_io.file_path`。详见[磁盘与低内存检索](../scenarios/disk_search.md#部署与系统调优要点)。
- 两种模式也支持 DMQ8 内存重排。设置 `use_reorder=true` 和 `rerank_type="dmq8"`，省略 `rerank_io` 或显式指定 `{"type": "memory_io"}`。DMQ8 不接受磁盘后端或文件路径。可选参数 `dmq_shared_codebook_threshold` 默认为 1024，取值为 0 到 4294967295 之间的整数。出现文档数不超过该阈值的词项共用一个码本。DMQ8 只压缩重排正排，各层倒排沿用分层索引的编码。

使用内存重排时，可将上例中的 `index_param` 替换为以下配置，`rerank_type` 可选 `dmq8`、`fp16` 或 `fp32`。

```json
{
  "adaptive": true,
  "use_reorder": true,
  "rerank_type": "dmq8",
  "rerank_io": {"type": "memory_io"}
}
```

重排使用未剪枝的文档向量。指定 `memory_budget` 后，构建器先为常驻编码、偏移表和量化器预留空间，再为倒排分配预算。含 `n` 个词项的正排向量按 FP16 编码占 `4 + 6n` 字节，向上对齐到 4 字节，按 FP32 编码占 `4 + 8n` 字节。总预算不变时，切换精度或存储方式可能改变倒排布局。`GetStats()` 分别通过 `rerank_memory_bytes` 和 `rerank_disk_bytes` 报告重排内存和磁盘占用，使用 `memory_io` 时磁盘占用为 0。

## 倒排落盘

如需降低常驻内存并关闭重排，可在 `index_param` 中使用以下配置。

```json
{
  "adaptive": true,
  "use_reorder": false,
  "term_io": {"type": "async_io", "file_path": "tiered.postings"}
}
```

`term_io` 默认为 `memory_io`。设为 `async_io` 后，每个块将查询命中词项的 Head 和 Mid 编码合并为一批读取。Tail 编码、行偏移、各窗口计数、离群权重、标签和词项元数据仍驻留内存。每个并发查询还需为命中的倒排和 I/O 缓冲区预留内存。未启用 libaio 的构建使用缓冲读兼容实现。

每个活动索引须使用独立的可写文件。构建和加载会覆盖该文件，须与快照文件和 `rerank_io` 文件分开。索引关闭时会删除新建文件，已有文件则保留。

在相同的 `memory_budget` 下，构建器按原有方式规划分层，每个块完成编码后再将两个数组写入磁盘。构建期间需为这些临时数组预留内存。`GetStats()` 中的 `term_disk_bytes` 以字节为单位统计两者的磁盘用量，`GetMemoryUsage()` 不计入这部分数据。快照包含这两个数组，加载时可以切换 `term_io`。流式加载按最多 4 MiB 一块搬运编码。

## 检索与快照

对于启用重排的索引，以 `k=100` 为例，可以使用以下检索参数。

```json
{
  "sindi_tiered": {
    "n_candidate": 500,
    "query_prune_ratio": 0.2,
    "rerank_candidates": 150,
    "filter_callback_limit": 200000
  }
}
```

`n_candidate` 控制每块参与尾部计分的候选数，默认为 1800。启用重排时，`rerank_candidates` 默认取 `n_candidate`。指定正数时，候选充足的情况下至少重排 `k` 条。设为 0 可在本次请求中跳过重排，索引仍保留已构建的重排数据。示例中每块最多对 500 条候选计算尾部分数，合并后读取至多 150 条完整向量重排，最终返回至多 100 条。`filter_callback_limit` 限制所有块合计的过滤回调次数，0 表示不限制。结果按距离 `1 - 内积` 升序返回。

可在检索 JSON 顶层设置与 `sindi_tiered` 同级的 `threshold`，指定距离上限。检索只返回最终距离为有限数且不超过上限的结果，数量可能少于 `k`。启用重排时，以重排后的距离为准。

启用自适应或重排后支持序列化。大索引建议使用流式接口，避免将完整快照放入内存。恢复时，维度、自适应模式和重排精度须保持一致。快照包含重排数据。FP16 和 FP32 快照在加载时可切换 `memory_io` 和 `async_io`。加载会保留原有倒排布局，切回内存时，预算还需容纳常驻的正排编码。DMQ8 在内存中恢复编码和训练好的词典。

含独立离群权重的快照需要支持扩展格式的读取端。请先升级所有读取端，再发布重建后的索引。没有独立离群权重时，快照沿用原格式。新版可以加载已有快照，若要恢复量化时丢失的精度，需用原始向量重建索引。

`query_prune_ratio` 取值为 [0, 1)，默认为 0。设为正值时，按查询权重从大到小保留前 `floor((1 - query_prune_ratio) × 词项数)` 项。非空查询至少保留一项。该设置只影响候选生成和分层计分。重排仍使用完整的查询向量。可选的 `timeout_ms` 是检索时间预算，超时请求会报错。

手动模式下，`min_weight` 作用于所有倒排，`tail_threshold` 作用于头部以外的倒排，两者须满足 `0 ≤ min_weight ≤ tail_threshold < 16`。分层边界须满足 `0 < head_size < middle_end`。每块最多容纳 2^25 份文档，跨块合并后再做重排。
