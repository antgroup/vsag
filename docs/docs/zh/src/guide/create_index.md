# 创建索引

VSAG 中所有检索能力都围绕 `Index` 接口展开。要使用某种索引，首先需要通过工厂方法 `vsag::Factory::CreateIndex(name, parameters)` 创建实例，其中：

- `name` 是索引类型名称，对应 `include/vsag/constants.h` 中定义的常量；
- `parameters` 是一段 JSON 字符串，声明数据类型、距离度量、维度等构建参数。

## 当前支持的索引类型

| 名称           | `name` 字符串   | 文档                                  | 适用场景                                            |
| -------------- | --------------- | ------------------------------------- | --------------------------------------------------- |
| HGraph         | `hgraph`        | [HGraph](../indexes/hgraph.md)        | VSAG 自研图索引，支持多级量化和调优（详见 `examples/cpp/103_index_hgraph.cpp`） |
| IVF            | `ivf`           | [IVF](../indexes/ivf.md)              | 倒排索引，适合大 `k` 和批量查询                     |
| SINDI          | `sindi`         | [SINDI](../indexes/sindi.md)          | 稀疏向量上的倒排索引                                |
| SINDI_V2       | `sindi_v2`      | [SINDI_V2](../indexes/sindi_v2.md) | 支持内存与磁盘 I/O 的稀疏向量索引 |
| Pyramid        | `pyramid`       | [Pyramid](../indexes/pyramid.md)      | 多层级 / 按路径分区的索引结构                       |
| BruteForce     | `brute_force`   | —                                     | 暴力搜索，用作基准或小数据集                        |
| GNO-IMI        | `gno_imi`       | —                                     | 基于 GNO-IMI 的倒排索引变体（作为 `ivf` 的 `partition_strategy_type`）|

> 完整示例可在 [`examples/cpp/`](https://github.com/antgroup/vsag/tree/main/examples/cpp) 目录中按照前缀编号依次查看（`101_` ~ `109_` 为索引类型，`2xx_` 为自定义资源，`3xx_` 为功能特性）。

### 使用磁盘 I/O 的 SINDI_V2

```cpp
std::string params = R"(
{
    "dim": 1024,
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "term_id_limit": 30000,
        "use_reorder": true,
        "term_io": {
            "type": "async_io",
            "file_path": "/path/to/sindi_v2.terms"
        },
        "rerank_io": {
            "type": "async_io",
            "file_path": "/path/to/sindi_v2.rerank"
        }
    }
}
)";
auto index = vsag::Factory::CreateIndex("sindi_v2", params).value();
```

## 通用的构建参数

所有索引在创建时都需要声明以下字段：

- `dtype`：向量数据类型，当前常用为 `"float32"`；部分索引也支持 `"fp16"`、`"bf16"`、`"int8"`；
- `metric_type`：距离度量方式，支持 `"l2"`、`"ip"`、`"cosine"`；
- `dim`：向量维度，必须与后续写入的数据一致。

索引特有参数以嵌套对象形式提供，例如 HGraph 在构建期使用 `index_param` 子对象（`hgraph` 保留给 `ef_search` 等查询期参数）。

## 可选的延迟构建（Lazy）

在 `hgraph` 或 `ivf` 上启用顶层 `lazy` 特性，可先使用穷举检索的 BruteForce
索引，在集合增长后同步构建目标索引。目标索引的构建参数仍放在 `index_param` 中，例如：

```json
{
    "dim": 128,
    "dtype": "float32",
    "metric_type": "l2",
    "lazy": {"enabled": true, "transition_threshold": 1000},
    "index_param": {"base_quantization_type": "fp32", "max_degree": 32}
}
```

将上述 JSON 传给 `Factory::CreateIndex("hgraph", params)`。阈值必须为正整数，默认
`1000`。省略 `lazy` 或设置 `enabled: false` 时使用普通索引。不支持的目标索引及未知
lazy 参数会被拒绝。

- `Build` 时低于阈值保持 flat，达到阈值直接构建目标索引。`Add` 根据 flat 存活向量数
  触发单向转换。若转换失败，已经成功写入 flat 的数据仍然存在，后续 `Add` 可重试。
  转换期间会暂时同时持有两个索引及回放数据。
- 两阶段均使用目标索引的查询参数子对象（`hgraph` 或 `ivf`）；即使集合较小，也应传入
  合法的目标查询参数。仅支持单条查询，支持 ID 过滤。不支持 iterator/session、批量查询、
  `UpdateId` 及流式（streaming）序列化接口。
- HGraph 支持稠密 `float32`、`fp16`、`bf16` 输入，配置 extra info 时支持其过滤；
  不支持属性过滤、融合 RaBitQ、增量 PIPNN 和 MCI。仅允许独立的内存 I/O。
  通用 Lazy HGraph 不支持 `use_old_serial_format=true` 或 `ignore_reorder=true`，
  以免序列化或克隆时丢失原始向量或精排编码。
  通用 Lazy 拒绝快照配置无法保留的 `graph_type="odescent"` 和 `build_by_base=true`。
  使用 RaBitQ 基础编码时，必须设置 `store_raw_vector=true` 或使用精排编码重排，
  才能在晋升后继续 `Add`。仅用基础编码重排不满足此条件。
  范围查询和原始向量读取取决于具体配置，调用前请使用 `CheckFeature` 检查。
- IVF 限定为 FP32 输入及 FP32 基础量化，普通 IVF CPU K-means 分区，每向量一个桶，
  不支持残差编码、重排、属性、extra info 和桶内图。阈值和训练样本数均不得小于桶数。
  不支持删除及向量更新，不得启用 `disable_bucket_scan`。
- 通用 Lazy 的 KNN 和范围查询在两个阶段都仅接受一条查询，参数不能为空，须提供
  `hgraph.ef_search` 或 `ivf.scan_buckets_count`。不要依赖旧版平坦阶段的默认参数或批量行为。
  KNN 的 `k` 必须为正。平坦阶段的 IVF 会校验参数，但执行全量扫描，仅 `ivf.parallelism`
  控制扫描并行度，选桶、重排和超时参数不限制扫描。
- 通用 HGraph 的能力在晋升前后保持一致。范围查询要求基础编码为 FP32、FP16、BF16、
  SQ8-local 或 SQ4-local。读取原始向量要求 float32 输入、FP32 基础编码和非余弦度量。
  余弦回放所保留的模长不意味着可读取原始向量。`GetIndexType()` 表示目标类型而非当前阶段，
  请使用 `CheckFeature` 检查操作支持情况。
- Lazy 使用独立的序列化格式，校验目标类型、阶段及配置。反序列化时使用相同的 lazy
  目标和配置；不能与普通目标索引的文件互换。

旧版 [`lazy_hgraph`](../indexes/lazy_hgraph.md) 入口保留原有嵌套参数、索引身份及序列化格式，
不得与顶层 `lazy` 参数混用。
已有 v1 文件须通过 `lazy_hgraph` 加载，不能用开启 `lazy` 的 `hgraph` 直接读取。
迁移时，请用原始向量和 ID 按新配置重新构建索引，再序列化新索引。重新保存旧索引仍会写出 v1 格式。

两个入口中，触发阈值的 `Add` 都会同步构建目标索引。构建期间，查询、写入及序列化均需等待。
序列化也会在生成快照期间独占索引，请勿在写入回调中再次访问同一索引。

通用 lazy HGraph 晋升后，若仍有标记删除的记录，`Serialize` 和 `Clone` 会返回
`UNSUPPORTED_INDEX_OPERATION`，因为原生格式不保存这些删除标记。请用有效数据重建后再保存。

## 示例：创建 HGraph 索引

```cpp
#include <vsag/vsag.h>

auto hgraph_build_parameters = R"(
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "base_quantization_type": "fp32",
        "max_degree": 16,
        "ef_construction": 100
    }
}
)";
auto index = vsag::Factory::CreateIndex("hgraph", hgraph_build_parameters).value();
```

## 示例：创建 HGraph 索引（SQ8 量化）

```cpp
auto hgraph_build_parameters = R"(
{
    "dtype": "float32",
    "metric_type": "l2",
    "dim": 128,
    "index_param": {
        "max_degree": 32,
        "ef_construction": 100,
        "base_quantization_type": "sq8"
    }
}
)";
auto index = vsag::Factory::CreateIndex("hgraph", hgraph_build_parameters).value();
```

不同索引支持的参数及其语义，请参考 [索引参数](../resources/index_parameters.md)。
