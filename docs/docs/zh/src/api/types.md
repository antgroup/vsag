<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# 辅助类型

本页汇总其余公开 C++ 声明：用于结构化混合过滤的[属性](#attributes)系统（`include/vsag/attribute.h`）、[`IndexFeature`](#indexfeature) 能力枚举（`include/vsag/index_features.h`）、[索引细节信息](#索引细节信息)自省类型（`include/vsag/index_detail_info.h`）、[工具函数](#工具函数)（`include/vsag/utils.h`），以及 JSON 配置键[常量](#常量)（`include/vsag/constants.h`）。

## Attributes

声明于 `include/vsag/attribute.h`。属性系统为每条向量附加具名、强类型的单值或多值元数据字段，支持在检索时执行类 SQL 条件过滤（见[过滤与混合搜索](../advanced/filtered_search.md)）。

### `AttrValueType`

```cpp
enum AttrValueType {
    INT32 = 1,
    UINT32 = 2,
    INT64 = 3,
    UINT64 = 4,
    INT8 = 5,
    UINT8 = 6,
    INT16 = 7,
    UINT16 = 8,
    STRING = 9,
};
```

标识 `Attribute` 中存储的元素值类型。

### `Attribute`

```cpp
class Attribute {
public:
    std::string name_{};

    virtual ~Attribute() = default;
    virtual AttrValueType GetValueType() const = 0;
    virtual uint64_t GetValueCount() const = 0;
    virtual Attribute* DeepCopy() const = 0;
    virtual bool Equal(const Attribute* other) const = 0;
};
using AttributePtr = std::shared_ptr<Attribute>;
```

| 成员 | 说明 |
| --- | --- |
| `name_` | 过滤表达式中引用的属性字段名称。 |
| `GetValueType()` | 返回所存元素的 [`AttrValueType`](#attrvaluetype)。 |
| `GetValueCount()` | 返回当前属性持有的值数量（多值标签场景可 `>= 1`）。 |
| `DeepCopy()` | 分配并返回一份独立深拷贝对象。 |
| `Equal(other)` | 比较属性名称、类型及取值列表是否完全相等。 |

### `AttributeValue<T>`

```cpp
template <class T>
class AttributeValue : public Attribute {
public:
    AttrValueType GetValueType() const override;
    uint64_t GetValueCount() const override;
    std::vector<T>& GetValue();
    const std::vector<T>& GetValue() const;
    Attribute* DeepCopy() const override;
    bool Equal(const Attribute* other) const override;
};
```

`Attribute` 的具体模板实现。使用与 [`AttrValueType`](#attrvaluetype) 对应的 C++ 类型（`int32_t`、`uint32_t`、`int64_t`、`uint64_t`、`int8_t`、`uint8_t`、`int16_t`、`uint16_t` 或 `std::string`）实例化 `AttributeValue<T>`，设置 `name_` 并向 `GetValue()` 写入取值：

```cpp
#include <cstdint>
#include <memory>
#include <vsag/vsag.h>

inline std::shared_ptr<vsag::AttributeValue<int32_t>>
make_category_attr(int32_t category_id) {
    auto tag = std::make_shared<vsag::AttributeValue<int32_t>>();
    tag->name_ = "category";
    tag->GetValue().push_back(category_id);
    return tag;
}
```

### `AttributeSet`

```cpp
struct AttributeSet {
    std::vector<Attribute*> attrs_;
};
```

描述单个向量元素的属性集合。可在 `Build` / `Add` 时通过 [`Dataset::AttributeSets`](dataset.md#元数据负载) 传入长度为 `NumElements()` 的 `AttributeSet` 数组，也可将单个 `AttributeSet` 传给 [`Index::UpdateAttribute`](index_class.md#更新与删除)。

## `IndexFeature`

声明于 `include/vsag/index_features.h`。列出可通过 [`Index::CheckFeature`](index_class.md#checkfeature) 在运行期探测的可选索引能力。

```cpp
enum IndexFeature {
    NEED_TRAIN = 1,
    SUPPORT_BUILD,
    SUPPORT_ADD_AFTER_BUILD,
    SUPPORT_ADD_FROM_EMPTY,
    SUPPORT_KNN_SEARCH,
    SUPPORT_RANGE_SEARCH,
    SUPPORT_DELETE_BY_ID,
    SUPPORT_SERIALIZE_BINARY_SET,
    SUPPORT_CAL_DISTANCE_BY_ID,
    SUPPORT_BATCH_CALC_DISTANCE_BY_ID,
    SUPPORT_CONTINUE_SEARCH_SESSION,
    SUPPORT_GET_STATS,
    SUPPORT_ANALYZE_INDEX_BY_SEARCH,
    /* ... 完整分组见下表 ... */
    INDEX_FEATURE_COUNT  // 边界哨兵；固定为最后一个枚举值
};
```

| 能力分组 | 包含标志 |
| --- | --- |
| 生命周期 | `NEED_TRAIN`、`SUPPORT_BUILD`、`SUPPORT_ADD_AFTER_BUILD`、`SUPPORT_ADD_FROM_EMPTY`、`SUPPORT_DELETE_BY_ID`、`SUPPORT_RESET` |
| 搜索与续查会话 | `SUPPORT_KNN_SEARCH`、`SUPPORT_RANGE_SEARCH`、`SUPPORT_KNN_SEARCH_WITH_ID_FILTER`、`SUPPORT_RANGE_SEARCH_WITH_ID_FILTER`、`SUPPORT_KNN_SEARCH_WITH_EX_FILTER`、`SUPPORT_KNN_ITERATOR_FILTER_SEARCH`、`SUPPORT_CONTINUE_SEARCH_SESSION`、`SUPPORT_BATCH_SEARCH` |
| 距离度量 | `SUPPORT_METRIC_TYPE_L2`、`SUPPORT_METRIC_TYPE_INNER_PRODUCT`、`SUPPORT_METRIC_TYPE_COSINE` |
| 序列化 | `SUPPORT_SERIALIZE_FILE`、`SUPPORT_SERIALIZE_BINARY_SET`、`SUPPORT_SERIALIZE_WRITE_FUNC`、`SUPPORT_DESERIALIZE_FILE`、`SUPPORT_DESERIALIZE_BINARY_SET`、`SUPPORT_DESERIALIZE_READER_SET` |
| 多线程与并发安全 | `SUPPORT_*_WITH_MULTI_THREAD`（`TRAIN`、`BUILD`、`BATCH_ADD`、`SEARCH_ONE`、`BATCH_SEARCH`）、`SUPPORT_*_CONCURRENT`（`ADD`、`UPDATE_ID`、`UPDATE_VECTOR`、`UPDATE_EXTRA_INFO`、`SEARCH`、`DELETE`、`ADD_SEARCH`、`ADD_DELETE`、`SEARCH_DELETE`、`ADD_SEARCH_DELETE`） |
| 算距、运维与诊断 | `SUPPORT_CAL_DISTANCE_BY_ID`、`SUPPORT_BATCH_CALC_DISTANCE_BY_ID`、`SUPPORT_ESTIMATE_MEMORY`、`SUPPORT_GET_MEMORY_USAGE`、`SUPPORT_CHECK_ID_EXIST`、`SUPPORT_MERGE_INDEX`、`SUPPORT_CLONE`、`SUPPORT_EXPORT_MODEL`、`SUPPORT_EXPORT_IDS`、`SUPPORT_TUNE`、`SUPPORT_FEEDBACK`、`SUPPORT_GET_EXTRA_INFO_BY_ID`、`SUPPORT_GET_RAW_VECTOR_BY_IDS`、`SUPPORT_GET_DATA_BY_IDS`、`SUPPORT_GET_STATS`、`SUPPORT_ANALYZE_INDEX_BY_SEARCH` |

`INDEX_FEATURE_COUNT` 仅作枚举上界哨兵，不代表具体功能。见 `examples/cpp/307_feature_check_features.cpp`。

## 索引细节信息

声明于 `include/vsag/index_detail_info.h`（同时导出常用字段名常量 `INDEX_DETAIL_NAME_NUM_ELEMENTS`、`INDEX_DETAIL_NAME_LABEL_TABLE` 与 `INDEX_DETAIL_DATA_TYPE`）。供 [`Index::GetIndexDetailInfos`](index_class.md#数据获取) 与 [`Index::GetDetailDataByName`](index_class.md#数据获取) 返回结构化内部元数据，详见[索引自省](../tuning/diagnostics.md#索引自省)与 `examples/cpp/317_feature_get_detail_data.cpp`。

### `IndexDetailDataType`

```cpp
enum class IndexDetailDataType {
    TYPE_2DArray_INT64,
    TYPE_1DArray_INT64,
    TYPE_SCALAR_INT64,
    TYPE_SCALAR_DOUBLE,
    TYPE_SCALAR_STRING,
    TYPE_SCALAR_BOOL,
};
```

指示应当调用 `DetailData` 上的哪一个强类型读取方法。

### `IndexDetailInfo`

```cpp
class IndexDetailInfo {
public:
    std::string name;
    std::string description;
    IndexDetailDataType type;
};
```

单项可自省字段的描述信息（字段名 `name`、可读说明 `description` 与负载类型 `type`）。

### `DetailData`

```cpp
class DetailData {
public:
    virtual ~DetailData() = default;
    virtual std::vector<int64_t> GetData1DArrayInt64() = 0;
    virtual const std::vector<int64_t>& GetData1DArrayInt64() const = 0;
    virtual std::vector<std::vector<int64_t>> GetData2DArrayInt64() = 0;
    virtual const std::vector<std::vector<int64_t>>& GetData2DArrayInt64() const = 0;
    virtual std::string GetDataScalarString() = 0;
    virtual const std::string& GetDataScalarString() const = 0;
    virtual bool GetDataScalarBool() = 0;
    virtual int64_t GetDataScalarInt64() = 0;
    virtual double GetDataScalarDouble() = 0;
};
using DetailDataPtr = std::shared_ptr<DetailData>;
```

读取时请调用与 [`IndexDetailDataType`](#indexdetaildatatype) 一一对应的 getter。

## 工具函数

声明于 `include/vsag/utils.h`。提供聚类、随机投影树均衡分区与召回率评估等独立辅助函数。

### `kmeans_clustering`

```cpp
float kmeans_clustering(uint64_t d,
                        uint64_t n,
                        uint64_t k,
                        const float* x,
                        float* centroids,
                        const std::string& dis_type);
```

对 `n` 条维度为 `d` 的行主序 `float32` 向量执行 k-means 聚类，将 `k` 个聚类中心写入调用方预分配的 `centroids`（长度 `k * d`）。`dis_type` 支持 `"l2"`、`"cosine"` 或 `"ip"`，返回最终量化误差（各点到最近中心距离平方和）。

### `balanced_kmeans_partition`

```cpp
struct BalancedKMeansPartitionParams {
    uint64_t bucket_size{1000};
    uint64_t seed{0};
};

tl::expected<std::vector<std::vector<int64_t>>, Error>
balanced_kmeans_partition(uint64_t d, uint64_t n, const float* x,
                          const BalancedKMeansPartitionParams& params);
```

输入是按行连续存储的 `n` 个 `d` 维 FP32 向量。缓冲区由调用方持有，函数只在调用期间读取。

输入非空且桶上限 `L = params.bucket_size` 为正时，返回 `K = ceil(n / L)` 个非空桶。
每个从 0 开始的原始行号恰好出现一次，每桶包含 `floor(n / K)` 或 `ceil(n / K)` 行。

函数使用平方 L2 距离一次训练全部 K 个质心，再按迁移代价从小到大移动超额桶中的向量。
迁移代价是向量到新旧质心的平方距离之差。目标桶满后，受影响的候选向量会重新寻找
最近的未满桶，并按新代价重新参与排序。所有桶达到配额后，函数直接返回分桶结果。

当 `1 < K < n` 且 `K < 10000` 时，使用小批量 E-Means 遍历全部向量三轮。种子控制质心初始化和每轮的随机排列。
从第二轮起，容量惩罚会提高估计占比超过配额的桶的分配代价，降低未满桶的分配代价。
最终分配也使用容量惩罚，配额修复则使用原始平方 L2 距离。

当 `10000 <= K < n` 时，使用 Lloyd 训练，CPU 路径通过 HGraph 近似查找最近质心。
训练运行 25 轮。

维度和桶上限为正时，`n == 0` 返回空列表，此时 `x` 可以为空指针。维度为零、桶上限为零、
非空输入传入空指针，或输入尺寸或数值超出支持范围，均返回 `INVALID_ARGUMENT`。非空输入的
`n` 必须能用有符号 32 位整数表示，`d` 不得超过 `INT32_MAX` 的一半，缓冲区字节数必须能用
`ptrdiff_t` 表示。当 `1 < K < n` 时，最大质心偏移 `K * d - 1` 必须能用 `int32_t` 表示。
每行向量须为有限值，平方 L2 范数不超过 `FLT_MAX / 8`，为 FP32 距离计算留出余量。

```cpp
vsag::BalancedKMeansPartitionParams params;
params.bucket_size = 3;
params.seed = 42;
auto result = vsag::balanced_kmeans_partition(dim, count, vectors.data(), params);
if (result.has_value()) {
    const auto& buckets = result.value();  // 按桶分组的原始行号。
}
```

[完整 C++ 示例](https://github.com/antgroup/vsag/blob/main/examples/cpp/602_utils_balanced_kmeans_partition.cpp)
只包含公开头文件，将 7 个二维向量分成 3 个桶并打印结果。在仓库根目录构建并运行：

```bash
cmake -S . -B build-examples -DENABLE_EXAMPLES=ON
cmake --build build-examples --target 602_utils_balanced_kmeans_partition
./build-examples/examples/cpp/602_utils_balanced_kmeans_partition
```

### `l2_and_filtering`

```cpp
BitsetPtr l2_and_filtering(int64_t dim,
                           int64_t nb,
                           const float* base,
                           const float* query,
                           float threshold);
```

返回 [`Bitset`](search.md#bitset)：当基础向量 `i` 与 `query` 的 L2 距离落入 `threshold` **以内**时，第 `i` 位置为 `true`（可直接作为 `range_search_recall` 的真值参考）。注意该极性与搜索预过滤相反（预过滤中 `Test(id) == true` 表示**排除**该 ID，见 [`Bitset`](search.md#bitset)），若要复用作预过滤掩码需先按位取反。

### `knn_search_recall` / `range_search_recall`

```cpp
float knn_search_recall(const float* base,
                        const int64_t* id_map,
                        int64_t base_num,
                        const float* query,
                        int64_t data_dim,
                        const int64_t* result_ids,
                        int64_t result_size);

float range_search_recall(const float* base,
                          const int64_t* base_ids,
                          int64_t num_base,
                          const float* query,
                          int64_t dim,
                          const int64_t* result_ids,
                          int64_t result_size,
                          float threshold);
```

基于 `base` 计算精确真值，评估 `result_ids[0..result_size)` 的 KNN 或范围检索召回率。见[自动调优与性能评估](../tuning/autotune_and_eval.md#标准环境性能参考)。

### `rpt_partition` 与 `RPTPartitionParams`

```cpp
using RPTPartitionBucket = std::vector<int64_t, AllocatorWrapper<int64_t>>;
using RPTPartitionResult = std::vector<RPTPartitionBucket, AllocatorWrapper<RPTPartitionBucket>>;

struct RPTPartitionParams {
    uint64_t bucket_size{1000};  // 单桶目标最大向量数（> 0）
    uint64_t max_depth{64};      // 最大树深（0 表示关闭随机投影切分）
    uint64_t seed{0};            // 确定性随机种子
};

tl::expected<std::vector<std::vector<int64_t>>, Error>
rpt_partition(uint64_t d, uint64_t n, const float* x, const RPTPartitionParams& params);

tl::expected<RPTPartitionResult, Error>
rpt_partition(uint64_t d,
              uint64_t n,
              const float* x,
              const RPTPartitionParams& params,
              Allocator* allocator);
```

利用随机投影树将 `n` 条维度为 `d` 的 `float32` 向量切分为 `ceil(n / bucket_size)` 个容量均衡的分区桶（`[Experimental]`）。若针对余弦相似度保持局部性，请先对输入向量执行 L2 归一化。见[随机投影树分区（实验性）](../indexes/rpt_partition.md)与 `examples/cpp/601_utils_rpt_partition.cpp`。

## 常量

声明于 `include/vsag/constants.h`。导出一系列 `extern const char* const` 字符串常量，覆盖索引名称、Dataset 字段与 JSON 参数键名，避免手写字符串拼写错误：

| 分组 | 代表常量 |
| --- | --- |
| 索引工厂名称 | `INDEX_HGRAPH`、`INDEX_IVF`、`INDEX_SINDI_V2`、`INDEX_SIMQ`、`INDEX_LAZY_HGRAPH`、`INDEX_PYRAMID`、`INDEX_BRUTE_FORCE`、`INDEX_WARP`、`INDEX_SINDI` |
| Dataset 字段名 | `DIM`、`NUM_ELEMENTS`、`IDS`、`DISTS`、`FLOAT32_VECTORS`、`FLOAT16_VECTORS`、`INT8_VECTORS`、`SPARSE_VECTORS`、`MULTI_VECTORS`、`MULTI_VECTOR_DIM` |
| 度量与数据形态 | `METRIC_L2`、`METRIC_COSINE`、`METRIC_IP`、`PARAMETER_REPR`、`REPR_DENSE`、`REPR_SPARSE`、`REPR_MULTI_VECTOR` |
| 数据类型名 | `DATATYPE_FLOAT32`、`DATATYPE_FLOAT16`、`DATATYPE_BFLOAT16`、`DATATYPE_INT8`、`DATATYPE_SPARSE` |
| 顶层 JSON 键 | `PARAMETER_DTYPE`、`PARAMETER_DIM`、`PARAMETER_METRIC_TYPE`、`INDEX_PARAM` |
| 各索引与量化参数键 | `HGRAPH_*`、`IVF_*`、`PYRAMID_*`、`BRUTE_FORCE_*`、`RABITQ_*`、`SAQ_*`、`INDEX_TQ_CHAIN` |
| 统计与序列化键 | `STATSTIC_MEMORY`、`STATSTIC_KNN_TIME`、`STATSTIC_RANGE_TIME`、`SERIAL_STREAM_MAGIC` |

各参数键的具体语义与默认值见[索引](../indexes/)、[量化](../quantization/)与[索引参数](../resources/index_parameters.md)。

## 参见

- [Index](index_class.md) —— `CheckFeature`、`GetIndexDetailInfos` 与 `UpdateAttribute`。
- [Dataset](dataset.md) —— 为数据集元素挂载 `AttributeSet` 数组。
- [搜索请求与过滤器](search.md) —— 属性过滤表达式与 `Bitset`。
