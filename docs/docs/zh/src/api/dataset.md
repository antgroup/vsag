<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Dataset

`vsag::Dataset`（声明于 `include/vsag/dataset.h`）是 VSAG 统一承载**输入**（构建或增量插入的基础向量、查询向量）与**输出**（检索结果、批量按 ID 算距结果及取回数据）的数据容器。调用方始终通过 `DatasetPtr` 持有它：

```cpp
using DatasetPtr = std::shared_ptr<Dataset>;
```

## Builder 模式

`Dataset::Make()` 创建新实例，各 setter 方法均返回同一个 `DatasetPtr` 以支持链式调用。指针类型的 setter 直接记录外部缓冲区地址而不执行拷贝；按值接收的 setter（如 Pyramid 的结构化 `Paths` 重载）则在 `Dataset` 内部保存独立副本。

```cpp
#include <cstdint>
#include <vsag/vsag.h>

vsag::DatasetPtr
wrap_dense_batch(const int64_t* ids, const float* vectors, int64_t count, int64_t dim) {
    return vsag::Dataset::Make()
        ->Dim(dim)
        ->NumElements(count)
        ->Ids(ids)
        ->Float32Vectors(vectors)
        ->Owner(false);  // 调用方保留 ids 与 vectors 的所有权
}
```

### 所有权

`Owner(...)` 决定 `Dataset` 析构时是否负责释放所挂载的指针缓冲区：

| 调用 | 含义 |
| --- | --- |
| `Owner(true)` | `Dataset` 接管指针缓冲区所有权，析构时通过内置默认分配器释放。 |
| `Owner(true, allocator)` | `Dataset` 接管指针缓冲区所有权，析构时通过指定的 [`Allocator`](resource.md#allocator) 释放。 |
| `Owner(false)` | 调用方保留缓冲区所有权；`Dataset` 仅借用指针，外部缓冲区生命周期必须长于 `Dataset`。 |

封装调用方已持有的 `std::vector` 或内存池缓冲区用于 `Build`、`Add` 或查询时，请设置 `Owner(false)`。VSAG 搜索与数据取回接口返回的结果 `Dataset` 默认均为 `Owner(true)`，`DatasetPtr` 离开作用域时会自动释放内存。

```cpp
static DatasetPtr Make();

DatasetPtr Owner(bool is_owner, Allocator* allocator);
DatasetPtr Owner(bool is_owner);                            // 使用默认 allocator
DatasetPtr Append(const DatasetPtr& other);                 // 拼接另一个 Dataset
DatasetPtr DeepCopy(Allocator* allocator = nullptr) const;  // 深拷贝独立缓冲区
```

## 元信息

| Setter | Getter | 类型 | 含义 |
| --- | --- | --- | --- |
| `NumElements(int64_t)` | `GetNumElements()` | `int64_t` | 元素（向量、文档或查询行）数量。 |
| `Dim(int64_t)` | `GetDim()` | `int64_t` | 输入时为稠密向量维度；搜索输出时为单查询行返回的结果宽度。 |
| `Ids(const int64_t*)` | `GetIds()` | `const int64_t*` | 64 位外部 ID 数组（输入长度为 `NumElements`，输出长度为 `NumElements * Dim`）。 |
| `Distances(const float*)` | `GetDistances()` | `const float*` | 输出距离数组（按行主序排列，长度为 `NumElements * Dim`）。 |
| `Valids(const bool*)` | `GetValids()` | `const bool*` | `CalcDistancesById` 填充的逐项有效标记（未设置时返回 `nullptr`）。 |

- 在 `CalcDistancesById` 返回结果中，`GetValids()[i] == false` 表示对应请求 ID 不存在或已删除，其距离槽位值为 quiet `NaN`。

## 向量负载

每个 `Dataset` 承载一种与索引 `dtype` 及 `repr` 对应的向量表示：

| Setter | Getter | 元素类型 | 适用索引配置 |
| --- | --- | --- | --- |
| `Float32Vectors(const float*)` | `GetFloat32Vectors()` | `float` | `dtype: "float32"`（行主序 `NumElements * Dim`） |
| `Float16Vectors(const uint16_t*)` | `GetFloat16Vectors()` | `uint16_t` | `dtype: "float16"` 或 `"bfloat16"`（原始 16 位编码值） |
| `Int8Vectors(const int8_t*)` | `GetInt8Vectors()` | `int8_t` | `dtype: "int8"`（行主序 `NumElements * Dim`） |
| `BinaryVectors(const uint8_t*)` | `GetBinaryVectors()` | `uint8_t` | `dtype: "binary"`（共 `NumElements` 行，每行 `ceil(Dim / 8)` 字节，高位在前打包；见[二进制向量](../scenarios/binary_vector_search.md)） |
| `SparseVectors(const SparseVector*)` | `GetSparseVectors()` | [`SparseVector`](#sparsevector) | `dtype: "sparse"`（`sindi_v2`、旧版 `sindi`） |

### 多向量负载

适用于多向量索引（`simq` 与 `warp`，每篇文档包含可变数量的 token 子向量）：

| Setter | Getter | 类型 | 含义 |
| --- | --- | --- | --- |
| `MultiVectors(const MultiVector*)` | `GetMultiVectors()` | [`MultiVector`](#multivector) | 逐文档 `float32` 子向量数组（长度为 `NumElements`）。 |
| `Float16MultiVectors(const MultiVector16*)` | `GetFloat16MultiVectors()` | [`MultiVector16`](#multivector) | 逐文档 IEEE 754 binary16 半精度子向量数组（长度为 `NumElements`）。 |
| `MultiVectorDim(int64_t)` | `GetMultiVectorDim()` | `int64_t` | 单个子向量的维度（独立于 `Dim()`）。 |
| `VectorCounts(const uint32_t*)` | `GetVectorCounts()` | `const uint32_t*` | 可选的逐文档子向量计数数组。 |

详见[多向量检索（ColBERT / MaxSim）](../scenarios/multi_vector_search.md)。

## 元数据负载

| Setter | Getter | 类型 | 含义 |
| --- | --- | --- | --- |
| `AttributeSets(const AttributeSet*)` | `GetAttributeSets()` | [`AttributeSet`](types.md#attributeset) | 用于结构化属性过滤的逐元素属性集合。 |
| `ExtraInfos(const char*)` | `GetExtraInfos()` | `const char*` | 连续打包的 extra-info 字节数组（总长 `NumElements * ExtraInfoSize`）。 |
| `ExtraInfoSize(int64_t)` | `GetExtraInfoSize()` | `int64_t` | 单个元素 extra-info 负载的固定字节数。 |
| `Paths(const std::string*)` | `GetPaths()` | `const std::string*` | Pyramid 默认层级的单路径字符串数组。 |
| `Paths(const std::string& hierarchy, const std::string*)` | `GetPaths(const std::string& hierarchy)` | `const std::string*` | Pyramid 具名层级 `hierarchy` 的单路径数组（`""` 表示默认层级）。 |
| `Paths(const std::string& hierarchy, std::vector<std::vector<std::string>>)` | `GetPaths(const std::string& hierarchy, std::vector<std::vector<std::string>>& paths)` | 结构化路径 | 按值存储的 Pyramid 多路径集合（每个元素可绑定一条或多条 `'/'` 分隔路径）。 |
| `SourceID(const std::string*)` | `GetSourceID()` | `const std::string*` | 逐元素稳定来源标识，供 HGraph 跨快照匹配构建缓存条目。 |

结构化 `Paths` 说明：
- 外层 `vector` 长度必须等于 `NumElements()`，且每个内层 `vector` 至少包含一条路径（`{""}` 表示挂载到该层级根节点）。
- 结构化路径按值保存在 `Dataset` 内，生命周期不受 `Owner()` 影响。当某层级使用结构化路径时，返回裸指针的 `GetPaths(...)` 会返回 `nullptr`；`bool GetPaths(hierarchy, out)` 重载可同时兼容单路径与多路径表示，层级不存在时清空输出并返回 `false`。
- 见[过滤与混合搜索](../advanced/filtered_search.md)、[Extra Info（附加信息）](../advanced/extra_info.md)与[图构建缓存](../scenarios/index_lifecycle.md#构建缓存)。

## 诊断负载

| Setter | Getter | 类型 | 含义 |
| --- | --- | --- | --- |
| `Statistics(const std::string&)` | `GetStatistics()` / `GetStatistics(stat_keys)` | `std::string` / `std::vector<std::string>` | 单次搜索的统计 JSON 字符串，或按 `stat_keys` 提取对应指标值。 |
| — | `GetSearchMetrics()` | `std::optional<SearchResultMetrics>` | 强类型搜索统计快照（未采集时返回 `std::nullopt`）。 |
| `Reasoning(const std::string&)` | `GetReasoning()` | `const std::string&` | 设置 `SearchRequest::expected_labels_` 时生成的漏召回归因 JSON 报告。 |

## 读取搜索结果

通过输出 `DatasetPtr` 的 getter 读取命中的 ID 与距离：

```cpp
#include <cstdint>
#include <string>
#include <vsag/vsag.h>

void
read_single_knn(const vsag::IndexPtr& index,
                const vsag::DatasetPtr& query,
                const std::string& search_params) {
    auto result = index->KnnSearch(query, 10, search_params);
    if (result.has_value()) {
        auto r = result.value();
        for (int64_t i = 0; i < r->GetDim(); ++i) {
            int64_t id = r->GetIds()[i];
            float dist = r->GetDistances()[i];
            (void)id;
            (void)dist;
        }
    }
}
```

输出布局规则：
- **单查询 KNN**：`GetNumElements() == 1`，`GetDim()` 为实际返回结果条数（空索引时为 `0`）。
- **HGraph / IVF 批量 KNN**：`GetNumElements()` 等于查询条数，`GetDim()` 为每行步长（空 HGraph 索引为请求的 `k`，非空 HGraph 索引为 `min(k, 存活元素数)`）。不足槽位由 HGraph 填充 `id == -1` 与 `+infinity` 距离。
- **范围搜索**：`GetNumElements() == 1`，`GetDim()` 为命中的近邻总数。

## `SparseVector`

```cpp
struct SparseVector {
    uint32_t len_ = 0;                    // 非零项数量
    uint32_t* ids_ = nullptr;             // 词项 ID 数组，长度 len_（索引内按升序排列）
    float* vals_ = nullptr;               // 词项权重数组，长度 len_

    uint32_t token_seq_len_ = 0;          // 可选原始分词序列长度
    uint32_t* token_sequence_ = nullptr;  // 可选原始分词 ID 序列（保留原始顺序与重复项）
};
```

建议在写入索引前将 `ids_` 按升序排列。`token_sequence_` 为可选项，仅在需要消费原始分词顺序的稀疏检索配置下使用。

## `MultiVector`

```cpp
struct MultiVector {
    uint32_t len_ = 0;          // 当前文档包含的子向量数量
    float* vectors_ = nullptr;  // 长度为 len_ * MultiVectorDim() 的扁平 float 数组
};

struct MultiVector16 {
    uint32_t len_ = 0;             // 当前文档包含的 FP16 子向量数量
    uint16_t* vectors_ = nullptr;  // 长度为 len_ * MultiVectorDim() 的 IEEE 754 binary16 数组
};
```

当 `Dataset` 设置为 `Owner(true)` 时，`MultiVector` 或 `MultiVector16` 中每个文档元素的 `vectors_` 指针都必须单独分配（不可指向同一块共享缓冲区的内部偏移），因为 `Dataset` 析构函数会逐个释放每个 `vectors_`。

## 命名 metadata

| Setter | Getter | 元素类型 |
| --- | --- | --- |
| `UInt32Metadata(name, const uint32_t*)` | `GetUInt32Metadata(name)` | `uint32_t` |
| `Int64Metadata(name, const int64_t*)` | `GetInt64Metadata(name)` | `int64_t` |
| `StringMetadata(name, const std::string*)` | `GetStringMetadata(name)` | `std::string` |

- 每个具名数组包含 `NumElements()` 个元素，未设置时 getter 返回 `nullptr`，并遵循 `Dataset` 的 `Owner()`、`DeepCopy()` 与 `Append()` 规则。
- `SINDI_V2` 与旧版 `SINDI` 在基础数据集上使用 `"host"`（`StringMetadata`）做站点过滤、使用 `"publish_time_stamp"`（`Int64Metadata`，其中 `0` 保留表示缺失时间戳且不匹配任何时间条件）做 UTC 日粒度过滤，并在单元素查询数据集上读取 `"publish_time_stamp_begin"` 与 `"publish_time_stamp_end"`。详见[稀疏向量检索](../scenarios/sparse_search.md)。

## 单次搜索距离统计

`include/vsag/search_metrics.h` 定义了强类型搜索统计结构，可通过结果数据集的 `Dataset::GetSearchMetrics()`（强类型快照）或 `Dataset::GetStatistics()`（JSON 字符串）读取：

```cpp
enum class DistanceEvaluationPhase : uint8_t { ROUTING = 0, APPROXIMATE, RERANK, COUNT };

enum class DistanceEvaluationBackend : uint8_t {
    FP32 = 0, FP16, BF16, INT8, SQ8, SQ4, SQ8_UNIFORM, SQ4_UNIFORM,
    PQ, PQ_FASTSCAN, RABITQ, BINARY, SPARSE_FP32, SPARSE_FP16, SPARSE_SQ8, UNKNOWN, COUNT,
};

struct SearchResultMetrics {
    bool is_timeout{false};
    uint32_t dist_cmp{0};
    uint32_t hops{0};
    uint32_t io_cnt{0};
    uint32_t io_time_ms{0};
    uint32_t reorder_distance_count{0};
    uint64_t distance_evaluations{0};
    bool complete{true};

    uint64_t DistanceEvaluations(DistanceEvaluationPhase phase) const;
    uint64_t DistanceEvaluations(DistanceEvaluationBackend backend) const;
    const std::map<std::string, MetricValue>& Extensions() const;
    std::string Dump() const;
};
```

```json
{
  "distance_evaluations": 1164,
  "distance_evaluations_by_phase": {"routing": 64, "approximate": 1000, "rerank": 100},
  "distance_evaluations_by_backend": {"sq8": 1000, "fp32": 100, "unknown": 0},
  "complete": true
}
```

- 每次逻辑上的查询-候选距离或距离下界评估记 `1` 次（批宽为 `N` 的批量算距记 `N` 次；下界初筛与精确重排分别计入对应阶段；算距前的过滤剔除、图边遍历、预取与堆操作均记 `0`）。
- `distance_evaluations` 等于 `routing`、`approximate` 与 `rerank` 三阶段之和（其中 `APPROXIMATE` 代表主候选扫描阶段，包含 `BruteForce` 的精确扫描）。
- 遇到未归类后端或 64 位饱和计数时，`complete` 置为 `false`。`SINDI_V2` 与 `SINDI` 为避免倒排热路径开销省略了 `approximate` 阶段计数，因此发生近似阶段扫描时 `complete` 为 `false`。
- 可通过 `MetricsSchema::Base()` 查看稳定基线指标定义（`MetricsField`、`MetricValueType`），索引特有扩展指标存放在 `SearchResultMetrics::Extensions()` 中。见[查询统计信息](../tuning/diagnostics.md#查询统计信息)与 `examples/cpp/330_feature_search_statistics.cpp`。

## 参见

- [Index](index_class.md) —— 消费或返回 `DatasetPtr` 的构建、搜索、按 ID 算距与数据取回接口。
- [搜索请求与过滤器](search.md) —— 在 `SearchRequest` 中封装查询 `DatasetPtr`。
- [辅助类型](types.md) —— `AttributeSet` 与属性值类型。
