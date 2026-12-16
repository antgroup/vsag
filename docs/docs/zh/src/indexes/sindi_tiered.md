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
- 设置 `adaptive: true` 后，构建器根据文档权重、倒排长度和块内文档数选择分层边界、窗口大小和量化位宽，无需 query 样本。可选的 `memory_budget` 以字节为单位，限制 `GetMemoryUsage()` 统计的索引内存，包含标签和重排偏移表。原始数据、构建临时空间和检索临时空间需要另行预留。指定的预算无法容纳必要结构时，构建会失败。指定预算后，构建器按可容纳的倒排项数选择权重阈值。省略该参数时，构建器使用软目标，保留的权重平方和达到块内总量的 98% 后即可停止纳入更小的权重。
- 省略 `adaptive` 或设为 false 时，手动模式的默认参数为 `head_size=20506`、`middle_end=262144`、`window_size=8192`、`min_weight=0.038` 和 `tail_threshold=0.045`。自适应模式仅允许覆盖其中的 `window_size`。指定 4096 或 8192 分别使用 4 bit 或 3 bit 的中部权重，省略时由各块自行选择。强制窗口的目录占用计入预算，加载时指定的窗口须与已存布局一致。两种模式的 `build_thread_count` 均默认为 1。
- 两种模式均可启用磁盘重排。将 `use_reorder` 设为 true，指定已有可写目录下的新文件。每个同时使用的索引须有独立路径，索引关闭时会清理该临时文件。`rerank_type` 支持默认的 `fp16`（文档权重上限 65504）和 `fp32`。手动模式下，必须小于 16 的是剪枝阈值，文档权重可以超过 16。`GetStats()` 分别列出各块布局、索引内存和正排磁盘占用。
- 两种模式也支持 DMQ8 内存重排。设置 `use_reorder=true` 和 `rerank_type="dmq8"`，省略 `rerank_io` 或显式指定 `{"type": "memory_io"}`。DMQ8 不接受磁盘后端或文件路径。可选参数 `dmq_shared_codebook_threshold` 默认为 1024，取值为 0 到 4294967295 之间的整数。出现文档数不超过该阈值的词项共用一个码本。DMQ8 只压缩重排正排，各层倒排沿用分层索引的编码。

使用 DMQ8 时，可将上例中的 `index_param` 替换为以下配置。

```json
{
  "adaptive": true,
  "use_reorder": true,
  "rerank_type": "dmq8",
  "rerank_io": {"type": "memory_io"}
}
```

构建器使用未剪枝的文档向量训练 DMQ8。指定 `memory_budget` 后，先扣除常驻编码、偏移表和量化器的实际内存，再为倒排分配预算。总预算不变时，切换重排格式可能改变倒排布局。`GetStats()` 分别通过 `rerank_memory_bytes` 和 `rerank_disk_bytes` 报告重排内存和磁盘占用，DMQ8 的磁盘占用为 0。

以 `k=100` 为例，可以使用以下检索参数。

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

启用自适应或重排后支持序列化。大索引建议使用流式接口，避免将完整快照放入内存。恢复时，维度、自适应模式和重排精度须保持一致。快照包含重排数据。磁盘重排在指定的新路径重建正排文件，DMQ8 在内存中恢复编码和训练好的词典。

`query_prune_ratio` 取值为 [0, 1)，默认为 0。设为正值时，按查询权重从大到小保留前 `floor((1 - query_prune_ratio) × 词项数)` 项。非空查询至少保留一项。该设置只影响内存中的候选生成和分层计分。重排仍使用完整的查询向量。可选的 `timeout_ms` 是检索时间预算，超时请求会报错。

手动模式下，`min_weight` 作用于所有倒排，`tail_threshold` 作用于头部以外的倒排，两者须满足 `0 ≤ min_weight ≤ tail_threshold < 16`。分层边界须满足 `0 < head_size < middle_end`。每块最多容纳 2^25 份文档，跨块合并后再做重排。
