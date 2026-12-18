# SINDI_V2

SINDI_V2 是 VSAG 的 term-first 稀疏向量索引。它与
[SINDI](sindi.md) 使用相同的窗口化倒排检索模型和 `1 - inner_product`
距离定义，但按 term 保存 posting，因此搜索时只需读取查询实际使用的倒排链。

- 工厂入口：`sindi_v2`
- 源码：`src/algorithm/sindi_v2/`
- `dtype` 必须为：`sparse`
- `metric_type` 必须为：`ip`

## 存储布局

每个 term payload 只保存非空 window：

```text
non_empty_window_count
ordered {window_id, posting_count}[]
local_doc_ids[]
alignment padding
encoded_values[]
```

查询时，SINDI_V2 将稀疏 metadata 展开为 `window_count + 1` 个 window offset，
并通过 `reader_io`、`mmap_io`、`buffer_io`、`async_io` 或内存后端，只加载
查询保留 term 对应的 posting。

这与 SINDI 的 window-first 序列化不同。两个工厂入口使用不同的持久化格式，
加载索引时不能互换。

## 快速开始

```cpp
#include <vsag/vsag.h>

std::string params = R"({
    "dtype": "sparse",
    "metric_type": "ip",
    "dim": 1024,
    "index_param": {
        "term_id_limit": 30000,
        "window_size": 50000,
        "doc_prune_ratio": 0.1,
        "use_quantization": true,
        "use_reorder": true,
        "remap_term_ids": true,
        "term_io": {
            "type": "buffer_io",
            "file_path": "/tmp/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "block_memory_io"
        }
    }
})";
auto index = vsag::Factory::CreateIndex("sindi_v2", params).value();
index->Build(base);

auto result = index->KnnSearch(
    query, 10,
    R"({"sindi_v2": {
        "n_candidate": 100,
        "filter_callback_limit": 10000,
        "query_prune_ratio": 0.1,
        "term_prune_ratio": 0.2,
        "term_retain_threshold": 10000
    }})").value();
```

## 构建参数

构建参数放在 `index_param` 下。`dim` 是**顶层**字段，不属于 `index_param`：稀疏数据可以
省略，省略后取默认值 `4096`（`MAX_DIM_SPARSE`）。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `term_id_limit` | int | `1000000` | term ID 上界，最高为 50 000 000。 |
| `window_size` | int | `50000` | 每个 window 的文档数，范围为 10 000 到 60 000。 |
| `doc_prune_ratio` | float | `0.0` | 构建时丢弃最低权重文档 term 的比例，范围为 `[0.0, 1.0)`。 |
| `term_prune_ratio` | float | `0.0` | `Build` 时每个窗口内各 term 永久裁剪的低权重 postings 比例，范围 `[0, 1)`，默认关闭。 |
| `term_retain_threshold` | integer | `0` | 构建时每个 term 的 postings 数量上限，平均分配到各窗口；`0` 表示不限制。 |
| `use_quantization` | bool 或 string | `false` | `false` 存 FP32，`true` 存 SQ8，`"fp16"` 存 FP16。 |
| `use_reorder` | bool | `false` | 保存高精度向量并对粗排候选重排。 |
| `rerank_type` | string | `"fp32"` | 重排存储类型：`fp32`、`fp16` 或 `dmq8`。FP16 以半精度保存文档 value，并以 FP32 打分。 |
| `dmq_shared_codebook_threshold` | int | `1024` | 低频 term 使用共享 DMQ codebook 的阈值。 |
| `remap_term_ids` | bool | `false` | 压缩稀疏或间隔很大的外部 term ID。 |
| `avg_doc_term_length` | int | `100` | 仅用于内存估算。 |
| `immutable` | bool | `false` | 选择紧凑的只读内存 term DataCell。 |
| `posting_cache_capacity_bytes` | uint64 | `0` | 磁盘读取后端的倒排 term LRU 缓存容量，单位为字节；`0` 关闭。内存和 mmap 后端不填充此缓存。 |
| `term_io` | object | `{"type": "reader_io"}` | 加载后保存 term-first posting 的后端。 |
| `rerank_io` | object | `{"type": "block_memory_io"}` | 保存重排向量的后端。 |
| `rerank_layout` | uint32 | `0` | top-terms-signature 布局使用的前导 term 数量；`0` 表示关闭。 |

文件型 `term_io` 支持 `mmap_io`、`buffer_io` 和 `async_io`，并要求设置
`file_path`。文件型 `rerank_io` 未设置 `file_path` 时，VSAG 使用
`<term_io.file_path>.rerank`。

使用 `async_io` 时，被确认的写入尚未落盘：后端把 flush 推迟到第一次经同一索引
对象进行的读取（或 VSAG 在发布索引变更结果前执行的显式提交边界）。延迟写回错误
在该边界上报，而不是在写入调用本身。进程在没有任何后续读取的情况下退出时，该
策略不会 flush 最后的写入，磁盘状态只有经过上述边界后才算最终——需要落盘保证时，
请依赖搜索、序列化/反序列化往返或变更提交边界，而不是进程退出。

`rerank_type: "fp16"` 要求 `use_reorder: true`，并支持与 `fp32` 相同的重排 I/O 和布局
选项。`rerank_layout > 0` 要求 `use_reorder: true`。`rerank_type: "dmq8"` 要求
`rerank_layout: 0`，并使用默认的 `block_memory_io` 重排后端。

继承自 `IndexSearchParameter` 的字段中只有 `timeout_ms` 生效，作为 posting 扫描的软超时；
`parallelism`、`factor`、`enable_reorder` 虽被接受但对 SINDI_V2 无效果（`enable_reorder`
取自构建时的 `use_reorder`）。根级 `threshold` 键（与 `sindi_v2` 平级）同样生效：取有限数值时，
距离超过该值的 KNN 候选会被丢弃。

### Host filtering

SINDI_V2 支持与 [SINDI](sindi.md#host-过滤) 相同的字符串 `host` 构建数据和 KNN 查询
metadata 约定。mutable 与 immutable 索引均支持该功能。两者共用 host 分组与路由组件，同时
SINDI_V2 保持自己的 term-first posting 存储。host 成员检查统一在 posting-window 检索中执行，
并支持 mutable `Add()` 产生的多个区间。空字符串缺失 host、持久化内部字典、mutable `Add()`
metadata、streaming 序列化及仅支持 KNN 的规则均与 SINDI 相同。

### 发布时间过滤

SINDI_V2 同样支持 [SINDI 的 Unix 秒输入、UTC 日匹配与闭区间时间范围约定](sindi.md#发布时间过滤)。
两个索引共用一个 metadata 过滤组件，统一处理仅时间、仅 host 以及时间与 host 组合的 KNN 路由；
SINDI_V2 仍保留 term-first posting 布局。发布时间过滤支持 mutable、immutable 以及
`use_reorder` 的任意设置，并由普通与 streaming 序列化共同保存；范围搜索仍不参与过滤。mutable
时间 SINDI_V2 与 SINDI 一样支持 mutable 增量 `Add()`：每批必须提供 `publish_time_stamp`，
并保持 host metadata 模式一致，允许补录旧日期。base 时间戳 `0` 沿用 SINDI 的无时间语义：无时间条件和
仅 host 查询会包含这些文档，时间查询会排除它们。为了执行精确 day 过滤，每个选中 window 都会
关闭 term 级 posting 剪枝，因此时间查询可能比仅 host 查询扫描更多 posting。在启用时间的索引上，
仅 host 查询也遵循 SINDI 所述的边界 window 行为。

## 检索参数

检索参数放在 `{"sindi_v2": {...}}` 下。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `n_candidate` | int | `0` | 粗排候选数量；`0` 使用根据 `topk` 推导的索引默认值。 |
| `window_parallelism` | integer | `1` | 请求执行槽位数，包含调用线程，范围 `[1,16]`；符合条件的immutable内存KNN在分区内完成累分、过滤和候选维护。 |
| `parallel_n_candidate_ratio` | number | `2` | 总局部容量倍率R，有限且>=1；归并精排候选仍不超过N。 |
| `parallel_rerank_reads` | bool | `false` | 在现有槽位上限内并行多个AsyncIO/libaio精排读取批次。 |
| `profile_search` | bool | `false` | 采集阶段墙钟、window 工作量、批次摘要及精排逻辑读取量。 |
| `diagnose_search` | bool | `false` | 采集有界候选堆和最终结果摘要，用于受控一致性对比；摘要相同不能代替逐项比较。 |
| `profile_cpu` | bool | `false` | 采集调用线程及后台worker CPU时间；时钟不可用时明确标识。 |
| `filter_callback_limit` | uint64 | `0` | 单次带过滤检索最多调用用户 `Filter::CheckValid` 回调的次数；`0` 表示不限制。达到正数上限时，在正常处理最后一次回调结果后停止候选及后续 window 扫描，并返回此前已经通过过滤的候选，因此结果可能不完整。该限制适用于常规 KNN 和范围检索 API。 |
| `query_prune_ratio` | float | `0.0` | 跳过最低权重查询 term 的比例，范围为 `[0.0, 1.0)`。 |
| `term_prune_ratio` | float | `0.0` | 每条 term list 中跳过最低存储权重的比例，范围为 `[0.0, 1.0)`。 |
| `term_retain_threshold` | uint64 | `0` | 单个 term 在所有 window 中最多扫描的 posting 总数；`0` 表示关闭，正数使每个非空 window posting list 最多扫描 `max(1, floor(threshold / window_count))` 条。 |

合并 ratio 与 threshold 限制后，每条非空 term list 至少扫描一个 posting。

SINDI V2 会根据构建阶段的 `doc_prune_ratio` 与检索阶段的 `query_prune_ratio`
自动选择堆插入策略。按当前 `0.1` 阈值，当两个比例都 `<= 0.1` 时，使用基于距离数组的
入堆路径；只要任一比例大于 `0.1`，就使用基于 term-list 的入堆路径。

### 分区并行 KNN

创建/加载索引前通过Engine注入共享SearchResource，请求示例：
`{"sindi_v2":{"window_parallelism":4,"parallel_n_candidate_ratio":2}}`。
P1、无资源、mutable/文件posting、范围和reasoning保持串行；符合条件但实际仅获准1槽时仍保留分区计划与deadline。

原有`SearchResource`构造器保留一次性申请及CPU/读取共用辅助线程的行为。
如需公平回补与独立的阻塞IO线程池，可在创建共享资源时显式选择：

```cpp
vsag::SearchExecutionOptions execution;
execution.helper_policy = vsag::SearchHelperPolicy::ELASTIC;
execution.io = vsag::SearchIOResourceOptions{};
vsag::SearchResource search_resource(common_resources, {}, execution);
```

CPU辅助线程默认是可见CPU预算减去调用线程。独立IO辅助线程默认采用
`min(32, max(4, 2 * visible CPU slots))`；显式数量超过512会被拒绝，
设为0则由调用线程读取且不借用CPU辅助线程。省略`execution.io`保留共享CPU/读取线程。
Engine借用该资源期间，调用方必须保持它存活。ELASTIC会在资源归还时为待执行工作回补，
不为每个请求预留或保证固定槽位；计算和读取独立申请，实际并行度可能不同。

每分区持有局部候选堆，少量持久槽位完成累分、独立Filter和候选维护，调用线程归并最多N个候选，
保持原精排的候选、距离计算及入堆顺序。显式设置parallel_rerank_reads=true且AsyncIO具备libaio时，超过一个批次的全局合并读取范围
可按相同请求槽位上限重新申请共享资源，并行读取；单批次保持完整，不按候选拆散读取计划。
读取任务全部drain后才计算距离或传播异常；内存、mmap及其他精排后端保持原路径。
读取准入与分区准入分开，实际槽位数可能不同；并行读取会占用共享worker槽位，也可能增加在途IO buffer内存。
非空并行Filter必须实现ConcurrentFilterProvider，串行回退租借1个evaluator，不能用全局锁伪装独立Filter。

精排并行读取默认关闭，仅作用于符合条件的分区检索；P1和串行回退保持原路径。
设置parallel_rerank_reads=true可与原P4读取路径对照，不改变P/R/N及分区配额；
非法类型即使在串行回退时也会被校验。

C=ceil(R*N)，W为路由window数，K_plan通常为K、带distance threshold时为N。
规划G=min(16,W,floor(C/K_plan))，配额之和为C；16是上限，并不保证恰好16区。
分区数与请求、瞬时获准槽位数独立，槽位准入不改变G与配额。
局部截断、剪枝及同分边界可能造成结果差异；串行近似结果不是真值。P1不启用分区与倍率。

并行deadline覆盖锁等待、准备、执行、归并、精排和输出；取消是协作式，异常前先drain。
回调预算在一次VSAG调用的所有分区间共享；额度耗尽可返回部分候选。
并行deadline超时在回收任务后以`ErrorType::INTERNAL_ERROR`返回错误，不返回结果Dataset。
原串行超时路径仍可返回部分结果并在检索统计中设置`is_timeout=true`；启用window并行会改变这一超时返回契约。

每个执行槽位的距离缓存只初始化一次。不可变索引的稀疏窗口随后仅清理实际扫描的posting位置，
包括正负残值；密集窗口保留连续整块清零，无匹配posting的窗口不增加缓存写入。

profile_search记录分区墙钟、累计累分/消费/清零/Filter、join等待、归并及精排读算。
累计工作时间与墙钟重叠，不能相加。profile_cpu记录caller及后台worker CPU。
diagnose_search只摘要有界候选与结果，不再哈希全window距离数组。默认均关闭。
execution_complete表示扫描完整性，原complete只描述距离计数覆盖。

精排读取统计区分调用线程墙钟`sindi_v2_rerank_read_us`与重叠的任务累计读取时间`sindi_v2_rerank_read_sum_us`，
并提供读取槽位、计划任务数、准入与等待时间；不能把这些指标相加。
启用`profile_search`时，`ReadSparseRanges`的非空直接回退（例如范围数不超过100、IO线程数为0或libaio不可用）
不向执行器提交任务，但会记录一个逻辑读取任务（`sindi_v2_rerank_read_tasks=1`），
并将同步读取耗时计入`sindi_v2_rerank_read_sum_us`。因此不能从任务数推断是否提交了后台任务。
空读取不增加任务或读取耗时；读取墙钟、范围数与字节数记录实际读取。

## 如何选择 SINDI 与 SINDI_V2

完整稀疏索引常驻内存、且 window-first 序列化合适时选择 SINDI。需要按 term
组织持久化 posting，或希望搜索时只从外部存储读取查询 term list 时选择 SINDI_V2。

### 构建时 term 裁剪

索引创建参数也支持 `term_prune_ratio`（浮点数，范围 `[0, 1)`，默认 `0`）和 `term_retain_threshold`（非负整数，默认 `0`），默认均不开启。`Build` 时，每个窗口内各 term 的倒排列表按存储权重降序排列，永久保留 `floor(posting_count * (1 - term_prune_ratio))` 与 `floor(term_retain_threshold / window_count)` 中较小数量的 postings；阈值为 0 表示不限制数量，非空列表至少保留一条。可变、不可变构建均支持 FP32、FP16 和 SQ8。重排向量及文档标签保持完整。搜索时裁剪作用于构建后保留的 postings，无法恢复已删除的 postings。后续 `Add` 不执行构建时裁剪。

例如，在索引构建参数中设置 `"term_prune_ratio": 0.2, "term_retain_threshold": 0`，可删除每个窗口内各倒排列表中权重最低的 20% postings。

倒排缓存仅存在于运行时，重新加载或绑定 IO 时清空。容量统计包括驻留的解析后 buffer 和估算的条目开销。查询持有的 buffer 可在淘汰后继续存活，因此进程内存可能暂时超过该预算。此缓存不缓存重排向量。
