<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Index

`vsag::Index`（声明于 `include/vsag/index.h`）是所有具体索引（`hgraph`、`ivf`、`sindi_v2`、`simq`、`lazy_hgraph`、`pyramid`、`brute_force`、`warp` 及旧版 `sindi`）共同实现的核心接口。调用方不直接构造 `Index`，而是通过 [`Factory::CreateIndex`](factory_engine.md#createindex)、[`Engine::CreateIndex`](factory_engine.md#createindex-1) 或 [`Index::Load`](#序列化) 获取实例，并以 `IndexPtr` 持有：

```cpp
using IndexPtr = std::shared_ptr<Index>;
```

## 如何阅读本参考

`Index` 同时定义了通用必选方法与特定算法才支持的可选能力：

- 标注为 *（纯虚函数）* 的方法由所有具体索引实现。
- 大多数可选虚函数在当前索引不支持该操作时返回 `tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, ...))`。
- 少数历史统计接口在不支持时**抛出 `std::runtime_error`**（而非返回 `tl::expected`），已在表格中明确标注；调用前请用 [`CheckFeature`](#checkfeature) 探测或以 `try`/`catch` 保护。

本页常用句柄类型：`DatasetPtr`（[Dataset](dataset.md)）、`FilterPtr`（[Filter](search.md#filter)）、`BitsetPtr`（[Bitset](search.md#bitset)），以及 `BinarySet` / `ReaderSet` / `LoadParameters`（[序列化类型](serialization.md)）。

## 枚举与辅助类型

### `IndexType`

```cpp
enum class IndexType {
    // 序号 0 和 1 曾分配给已移除的 HNSW 与 DiskANN，保留不复用。
    HGRAPH = 2,
    IVF = 3,
    PYRAMID = 4,
    BRUTEFORCE = 5,
    SPARSE = 6,
    SINDI = 7,
    WARP = 8,
    LAZY_HGRAPH = 9,
    SIMQ = 10,
    SINDI_V2 = 11
};
```

由 [`GetIndexType`](#getindextype) 返回。

### `RemoveMode`

```cpp
enum class RemoveMode {
    MARK_REMOVE = 0,   // 仅标记墓碑，不收缩或重连图结构（轻量快速）
    FORCE_REMOVE = 1,  // 物理回收槽位并修复图邻居连接（开销较高）
};
```

传给 [`Remove`](#remove)。

### MergeUnit 与 IdMapFunction

```cpp
using IdMapFunction = std::function<std::tuple<bool, int64_t>(int64_t)>;

struct MergeUnit {
    IndexPtr index = nullptr;             // 待合并的源子索引
    IdMapFunction id_map_func = nullptr;  // 逐源 ID 的保留过滤与目标 ID 重映射
};
```

对每个源 ID，`id_map_func` 返回 `{keep, target_id}`；当 `keep` 为 `true` 时，该向量以 `target_id` 合入目标索引。供 [`Merge`](#merge) 使用。

### `Checkpoint`

```cpp
struct Index::Checkpoint {
    BinarySet data;       // 序列化的中间构建状态
    bool finish = false;  // 分阶段构建完成后置为 true
};
```

由 [`ContinueBuild`](#continuebuild) 返回。

### 数据选择标志

传给 [`GetDataByIdsWithFlag`](#getdatabyidswithflag) 的按位或组合标志：

| 宏 | 值 | 选择读取的字段 |
| --- | --- | --- |
| `DATA_FLAG_FLOAT32_VECTOR` | `0x01` | `float32` 向量 |
| `DATA_FLAG_INT8_VECTOR` | `0x02` | `int8` 向量 |
| `DATA_FLAG_SPARSE_VECTOR` | `0x04` | 稀疏向量（`SparseVector`） |
| `DATA_FLAG_EXTRA_INFO` | `0x10` | 附加信息（extra info）字节块 |
| `DATA_FLAG_ATTRIBUTE` | `0x20` | 结构化属性（`AttributeSet`） |
| `DATA_FLAG_ID` | `0x40` | 元素 ID |
| `DATA_FLAG_PATH` | `0x80` | Pyramid 开启 `store_paths: true` 时保留的层级路径 |

### `WriteFuncType`

```cpp
using OffsetType = uint64_t;
using SizeType = uint64_t;
using WriteFuncType = std::function<void(OffsetType, SizeType, const void*)>;
```

用于 [`Serialize(WriteFuncType)`](#serialize) 的写入回调：每次调用将源指针处的 `SizeType` 个字节写至输出的逻辑偏移 `OffsetType`。

### `StreamingBlockLayout` 与 `StreamingIndexMetadata`

```cpp
struct StreamingBlockLayout {
    std::string name;
    uint32_t tag{0};
    uint32_t version{0};
    bool critical{false};
    uint64_t header_offset{0};
    uint64_t payload_offset{0};
    uint64_t payload_size{0};
};

struct StreamingIndexMetadata {
    std::string metadata_json;
    std::vector<StreamingBlockLayout> blocks;
};
```

由 [`Index::GetStreamingMetadata`](#序列化) 返回，用于在不加载底层向量和图块的前提下检查流式快照文件的元数据与块布局。

## 构建与训练

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| `Build` | `tl::expected<std::vector<int64_t>, Error> Build(const DatasetPtr& base)` | *（纯虚函数）* 用全量基础向量构建索引，返回插入失败的 ID 列表。 |
| `Train` | `tl::expected<void, Error> Train(const DatasetPtr& data)` | 使用样本训练聚类中心或量化码本，不写入向量数据。 |
| `Add` | `tl::expected<std::vector<int64_t>, Error> Add(const DatasetPtr& base)` | 向空索引或已构建索引增量插入新向量，返回插入失败的 ID。 |
| `Tune` | `tl::expected<bool, Error> Tune(const std::string& parameters, bool disable_future_tuning = false)` | 应用在线调优参数；传 `true` 可禁止后续再次调优。见[在线调优](../tuning/diagnostics.md#在线调优)。 |
| <a id="continuebuild"></a>`ContinueBuild` | `tl::expected<Checkpoint, Error> ContinueBuild(const DatasetPtr& base, const BinarySet& binary_set)` | 传入上一轮 [`Checkpoint`](#checkpoint) 的 `BinarySet` 推进分阶段构建。 |
| `RebuildIVFBucketGraphs` | `tl::expected<void, Error> RebuildIVFBucketGraphs()` | 在配置了 `graph_build_threshold > 0` 的 IVF 索引执行 `Add` 后显式重建桶内子图。 |

- `RebuildIVFBucketGraphs` 需要独占索引访问权限，不得与 `Add`、`Remove`、`Build` 或 `Serialize` 并发执行。
- 详见[索引生命周期与增量更新](../scenarios/index_lifecycle.md#构建与训练)及 `examples/cpp/311_feature_train.cpp`。

## 更新与删除

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| <a id="remove"></a>`Remove` | `tl::expected<uint32_t, Error> Remove(const std::vector<int64_t>& ids, RemoveMode mode = RemoveMode::MARK_REMOVE)` | 批量删除指定 ID，返回实际成功删除的元素数量。 |
| `Remove` | `tl::expected<uint32_t, Error> Remove(int64_t id, RemoveMode mode = RemoveMode::MARK_REMOVE)` | 删除单个 ID 的便捷重载。 |
| `UpdateId` | `tl::expected<bool, Error> UpdateId(int64_t old_id, int64_t new_id)` | 原地将已有向量的标签从 `old_id` 修改为 `new_id`。 |
| `UpdateVector` | `tl::expected<bool, Error> UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update = false)` | 更新 `id` 对应的向量；`force_update = false` 时会检查图连通性。 |
| `UpdateExtraInfo` | `tl::expected<bool, Error> UpdateExtraInfo(const DatasetPtr& new_base)` | 按 `new_base` 中的 ID 原地替换对应的 extra-info 字节块。 |
| `UpdateAttribute` | `tl::expected<void, Error> UpdateAttribute(int64_t id, const AttributeSet& new_attrs)` | 替换 `id` 绑定的属性集合。 |
| `UpdateAttribute` | `tl::expected<void, Error> UpdateAttribute(int64_t id, const AttributeSet& new_attrs, const AttributeSet& origin_attrs)` | 同时传入旧属性 `origin_attrs`，加速属性倒排索引的原地更新。 |

详见[增量更新与删除](../scenarios/index_lifecycle.md#增量更新与删除)、`examples/cpp/303_feature_remove.cpp` 与 `examples/cpp/305_feature_update.cpp`。

## 搜索

新代码推荐优先调用 [`SearchWithRequest`](#searchwithrequest)，通过单个 [`SearchRequest`](search.md#searchrequest) 统一承载查询负载、KNN/范围参数、属性/回调/位图过滤、自定义距离回调与迭代上下文。针对固定查询的多页持续拉取场景，可使用 `OpenSearchSession`。

所有搜索方法均返回 `DatasetPtr`：
- 单查询 KNN：`GetNumElements() == 1`，`GetDim()` 为实际返回的近邻数。
- HGraph 与 IVF 批量 KNN：返回按行主序排列的 `GetNumElements() x GetDim()` 矩阵（HGraph 对不足槽位填充 `id == -1` 与 `+infinity` 距离，并在批量模式下拒绝外部标签 `-1`）。
- 范围搜索：`GetNumElements() == 1`，`GetDim()` 为命中结果数。

### `SearchWithRequest`

```cpp
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
SearchWithRequest(const SearchRequest& request) const;
```

执行由 [`SearchRequest`](search.md#searchrequest) 配置的统一 KNN 或范围搜索。

### `OpenSearchSession`

```cpp
[[nodiscard]] tl::expected<std::unique_ptr<SearchSession>, Error>
OpenSearchSession(const DatasetPtr& query, Allocator* allocator = nullptr) const;

[[nodiscard]] tl::expected<std::unique_ptr<SearchSession>, Error>
OpenSearchSession(const DatasetPtr& query,
                  int64_t k_per_call,
                  const std::string& parameters,
                  const FilterPtr& filter = nullptr,
                  Allocator* allocator = nullptr) const;
```

创建独占状态的 [`SearchSession`](search.md#searchsession) 会话以按批次持续拉取候选结果（目前 `hgraph` 支持，可通过 `SUPPORT_CONTINUE_SEARCH_SESSION` 探测）。会话打开期间不得修改底层索引，且自定义 `allocator` 的生命周期必须覆盖整个会话。见[迭代式搜索](../scenarios/query_modes.md#迭代式搜索)与 `examples/cpp/332_feature_search_session.cpp`。

### KnnSearch 重载

```cpp
// (1) Bitset 预过滤 —— 纯虚函数
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query,
          int64_t k,
          const std::string& parameters,
          BitsetPtr invalid = nullptr) const = 0;

// (2) 回调预过滤 —— 纯虚函数
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query,
          int64_t k,
          const std::string& parameters,
          const std::function<bool(int64_t)>& filter) const = 0;

// (3) Filter 对象
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query,
          int64_t k,
          const std::string& parameters,
          const FilterPtr& filter) const;

// (4) Filter + 迭代上下文
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query,
          int64_t k,
          const std::string& parameters,
          const FilterPtr& filter,
          IteratorContext*& iter_ctx,
          bool is_last_search) const;

// (5) SearchParam —— [[deprecated("use SearchWithrequest instead")]]
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query, int64_t k, SearchParam& search_param) const;
```

过滤参数极性约定：
- 在重载 `(1)` 与 `(2)` 中，`true` 表示**过滤排除**：`invalid->Test(id) == true` 或 `filter(id) == true` 会将该 ID 剔除。
- 在重载 `(3)` 与 `(4)` 中，[`Filter::CheckValid(id)`](search.md#filter) 采用相反极性（`true` 表示**保留**）。详见[过滤与混合搜索](../advanced/filtered_search.md)与 `examples/cpp/301_feature_filter.cpp`。
- 重载 `(4)` 通过复用 [`IteratorContext`](search.md#iteratorcontext) 支持分页检索，最后一次调用时需传入 `is_last_search = true` 以释放上下文。

### `RangeSearch` 重载

```cpp
// (1) 无过滤 —— 纯虚函数
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
RangeSearch(const DatasetPtr& query,
            float radius,
            const std::string& parameters,
            int64_t limited_size = -1) const = 0;

// (2) Bitset 预过滤 —— 纯虚函数
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
RangeSearch(const DatasetPtr& query,
            float radius,
            const std::string& parameters,
            BitsetPtr invalid,
            int64_t limited_size = -1) const = 0;

// (3) 回调预过滤 —— 纯虚函数
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
RangeSearch(const DatasetPtr& query,
            float radius,
            const std::string& parameters,
            const std::function<bool(int64_t)>& filter,
            int64_t limited_size = -1) const = 0;

// (4) Filter 对象
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
RangeSearch(const DatasetPtr& query,
            float radius,
            const std::string& parameters,
            const FilterPtr& filter,
            int64_t limited_size = -1) const;
```

返回距离不超过 `radius` 的所有近邻。`limited_size < 0` 表示不限制返回数量，`limited_size >= 1` 限制最大返回条数，`limited_size == 0` 返回错误。过滤极性与 `KnnSearch` 相同。见[范围搜索](../scenarios/query_modes.md#范围搜索)与 `examples/cpp/302_feature_range_search.cpp`。

## 按 id 计算距离

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| `CalcDistanceById` | `tl::expected<float, Error> CalcDistanceById(const float* vector, int64_t id, bool calculate_precise_distance = true) const` | 计算连续 `float32` 查询向量到 `id` 的距离；`id` 不存在或已删除时返回 `INVALID_ARGUMENT`。 |
| `CalcDistanceById` | `tl::expected<float, Error> CalcDistanceById(const DatasetPtr& vector, int64_t id, bool calculate_precise_distance = true) const` | 单查询通用重载，支持稠密 `Float32Vectors`、稀疏 `SparseVectors` 及 `MultiVectors`（`WARP`/`SIMQ`）。 |
| `CalcDistancesById` | `tl::expected<DatasetPtr, Error> CalcDistancesById(const float* query, const int64_t* ids, int64_t count, bool calculate_precise_distance = true, int64_t topk = -1) const` | 单条稠密 `float32` 查询对 `count` 个目标 ID 的批量算距，可选 `topk` 排序截断。 |
| `CalcDistancesById` | `tl::expected<DatasetPtr, Error> CalcDistancesById(const DatasetPtr& query, const int64_t* ids, int64_t count, bool calculate_precise_distance = true, int64_t topk = -1) const` | 基于 `DatasetPtr` 的单查询或多查询批量算距（多查询需支持 `SUPPORT_BATCH_CALC_DISTANCE_BY_ID`）。 |
| `CalDistanceById` | 与 `CalcDistancesById` 签名一致（`[[deprecated]]`） | 已废弃的兼容转发别名，内部直接转发至 `CalcDistancesById`。见[实现迁移说明](../scenarios/query_modes.md#c-implementation-migration)。 |

批量算距说明：
- `calculate_precise_distance = true` 会优先读取高精度向量（磁盘模式下可能触发 I/O）；设为 `false` 允许使用量化编码快速近似算距。
- `topk == -1`（默认）时，`GetDim() == count`，按输入 ID 顺序返回全部距离且不返回 ID 数组；`topk > 0` 时，`GetDim() == min(topk, count)`，每行按距离升序返回前 `topk` 个距离与对应 `GetIds()`（缺失 ID 排在末尾）。
- 缺失或已删除 ID 的距离值为 quiet `NaN`，且 `GetValids()[i] == false`（掩码长度为 `GetNumElements() * GetDim()`，`count == 0` 时为 `nullptr`）。请始终通过 `GetValids()` 判断 ID 有效性。
- 见[按 ID 计算距离](../scenarios/query_modes.md#按-id-计算距离)与 `examples/cpp/306_feature_calculate_distance_by_id.cpp`。

## 共轭图增强

配合 `use_conjugate_graph: true` 使用的 Tier 3 `[Experimental]` 接口：

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| `Pretrain` | `tl::expected<uint32_t, Error> Pretrain(const std::vector<int64_t>& base_tag_ids, uint32_t k, const std::string& parameters)` | `[Experimental]` 对指定基础向量生成扰动查询并写入共轭边，返回成功插入边数。 |
| `Feedback` | `tl::expected<uint32_t, Error> Feedback(const DatasetPtr& query, int64_t k, const std::string& parameters, int64_t global_optimum_tag_id = INT64_MAX)` | `[Experimental]` 将真实最近邻反馈写入共轭图，返回成功插入边数。 |

见[图索引增强（实验性）](../indexes/enhance_graph.md)。

## 数据获取

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| `GetMinAndMaxId` | `tl::expected<std::pair<int64_t, int64_t>, Error> GetMinAndMaxId() const` | 返回当前存活元素的 `{最小 ID, 最大 ID}`。 |
| `GetExtraInfoByIds` | `tl::expected<void, Error> GetExtraInfoByIds(const int64_t* ids, int64_t count, char* extra_infos) const` | 将 `ids` 对应的 extra-info 字节块复制到调用方缓冲区 `extra_infos`。 |
| `GetRawVectorByIds` | `tl::expected<DatasetPtr, Error> GetRawVectorByIds(const int64_t* ids, int64_t count, Allocator* specified_allocator = nullptr) const` | 重建并返回 `ids` 的存储向量；受量化或变换影响，不保证与原始输入逐位相同。 |
| `GetDataByIds` | `tl::expected<DatasetPtr, Error> GetDataByIds(const int64_t* ids, int64_t count) const` | 返回该索引实现为 `ids` 默认导出的已存字段。 |
| <a id="getdatabyidswithflag"></a>`GetDataByIdsWithFlag` | `tl::expected<DatasetPtr, Error> GetDataByIdsWithFlag(const int64_t* ids, int64_t count, uint64_t selected_data_flag) const` | 按 [`DATA_FLAG_*`](#数据选择标志) 掩码提取字段（`DATA_FLAG_PATH` 要求 Pyramid 开启 `store_paths: true`）。 |
| `GetIndexDetailInfos` | `tl::expected<std::vector<IndexDetailInfo>, Error> GetIndexDetailInfos() const` | 列出该索引支持的所有自省字段描述，见 [`IndexDetailInfo`](types.md#索引细节信息)。 |
| `GetDetailDataByName` | `tl::expected<DetailDataPtr, Error> GetDetailDataByName(const std::string& name, IndexDetailInfo& info) const` | 按字段名读取单项自省数据并填充 `info`。 |

见[索引自省](../tuning/diagnostics.md#索引自省)与 `examples/cpp/317_feature_get_detail_data.cpp`。

## 能力探测、合并、克隆与导出

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| <a id="checkfeature"></a>`CheckFeature` | `bool CheckFeature(IndexFeature feature) const` | 探测当前索引是否支持指定的 [`IndexFeature`](types.md#indexfeature)。 |
| <a id="merge"></a>`Merge` | `tl::expected<void, Error> Merge(const std::vector<MergeUnit>& merge_units)` | 按 `MergeUnit` 过滤并重映射 ID，将同构子索引合并至当前独占索引。 |
| `Clone` | `tl::expected<IndexPtr, Error> Clone(const std::shared_ptr<Allocator>& allocator = nullptr) const` | 深拷贝当前索引并返回独立实例。 |
| `ExportModel` | `tl::expected<IndexPtr, Error> ExportModel() const` | 导出仅保留已训练聚类中心、变换与量化码本的空索引。 |
| `ExportIDs` | `tl::expected<DatasetPtr, Error> ExportIDs() const` | 以 `Dataset` 形式导出索引内所有存活 ID。 |
| `SetImmutable` | `tl::expected<void, Error> SetImmutable()` | 将索引切换为只读服务态，后续增删改调用将被拒绝。 |
| `GetAttrTypeSchema` | `const AttrTypeSchema* GetAttrTypeSchema() const` | 返回属性过滤 schema（供 [`AstParse`](search.md#过滤字段) 预编译表达式）；未启用时返回 `nullptr`。 |

见[索引生命周期与增量更新](../scenarios/index_lifecycle.md)、`examples/cpp/309_feature_clone.cpp`、`examples/cpp/310_feature_export_model.cpp` 与 `examples/cpp/315_feature_hgraph_merge.cpp`。

## 序列化

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| `SerializeStreaming` | `tl::expected<void, Error> SerializeStreaming(std::ostream& out_stream) const` | 写出推荐的单文件 header-first 流式序列化快照。 |
| `Load` | `static tl::expected<IndexPtr, Error> Load(std::istream& in_stream, const LoadParameters& parameters = LoadParameters(), Allocator* allocator = nullptr)` | 静态加载入口：读取流式快照元数据、自动创建匹配索引并应用 [`LoadParameters`](serialization.md#loadparameters) 加载策略。 |
| `DeserializeStreaming` | `tl::expected<void, Error> DeserializeStreaming(std::istream& in_stream)` | 将流式快照全量恢复到已创建的空兼容索引内存中。 |
| `GetStreamingMetadata` | `static tl::expected<StreamingIndexMetadata, Error> GetStreamingMetadata(std::istream& in_stream)` | 从流式快照头部提取 `StreamingIndexMetadata`（JSON 元数据与块偏移表）。 |
| <a id="serialize"></a>`Serialize` | `tl::expected<BinarySet, Error> Serialize() const` | *（纯虚函数）* 将索引各组件序列化为内存 [`BinarySet`](serialization.md#binaryset)。 |
| `Serialize` | `tl::expected<void, Error> Serialize(WriteFuncType write_func) const` | 通过 [`WriteFuncType`](#writefunctype) 回调写出分段格式索引。 |
| `Serialize` | `tl::expected<void, Error> Serialize(std::ostream& out_stream)` | 将分段格式索引序列化至输出流。 |
| `Serialize` | `tl::expected<void, Error> Serialize(SerializeWriter& writer, uint64_t chunk_size = DEFAULT_SERIALIZE_CHUNK_SIZE)` | 通过 [`SerializeWriter`](serialization.md#serializewriter-与-deserializereader) 写出按帧分块（可选压缩）的快照。 |
| `Deserialize` | `tl::expected<void, Error> Deserialize(const BinarySet& binary_set)` | *（纯虚函数）* 从内存 `BinarySet` 恢复到空索引。 |
| `Deserialize` | `tl::expected<void, Error> Deserialize(const ReaderSet& reader_set)` | *（纯虚函数）* 从按需读取的 [`ReaderSet`](serialization.md#readerset) 恢复到空索引。 |
| `Deserialize` | `tl::expected<void, Error> Deserialize(std::istream& in_stream)` | 从分段格式输入流恢复到空索引。 |
| `ParallelDeserialize` | `tl::expected<void, Error> ParallelDeserialize(DeserializeReader& reader)` | 通过 [`DeserializeReader`](serialization.md#serializewriter-与-deserializereader) 多线程并行加载分块或普通文件。 |

- 在非空索引实例上调用 `Deserialize`、`DeserializeStreaming` 或 `ParallelDeserialize` 会返回 `ErrorType::INDEX_NOT_EMPTY`。
- `ParallelDeserialize` 会由多个工作线程并发调用索引分配器，因此自定义 `Allocator` 必须保证线程安全。
- 详见[持久化与加载](../scenarios/persistence.md)及 `examples/cpp/401_persistent_kv.cpp`、`examples/cpp/402_persistent_streaming.cpp`、`examples/cpp/403_persistent_streaming_load.cpp`。

## 缓存（构建加速）

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| `ExportCache` | `tl::expected<void, Error> ExportCache(std::ostream& out_stream) const` | 导出构建期图邻居缓存至 `out_stream`，供后续重构建复用。 |
| `ImportCache` | `tl::expected<void, Error> ImportCache(std::istream& in_stream)` | 向空索引导入已导出的缓存，下一次 `Build` 自动复用命中邻居。 |

HGraph 通过 `Dataset::SourceID` 跨快照对齐缓存条目；请在调用 `Build()` 前将缓存导入兼容的空索引。详见[图构建缓存](../scenarios/index_lifecycle.md#构建缓存)。

## 统计与自省

下表方法直接返回值而非 `tl::expected`。**标注为“抛出”的方法在当前索引未实现时会抛出 `std::runtime_error`**。

| 方法 | 签名 | 说明 |
| --- | --- | --- |
| <a id="getindextype"></a>`GetIndexType` | `IndexType GetIndexType() const` | 不支持时**抛出**。返回当前索引的 [`IndexType`](#indextype)。 |
| `GetNumElements` | `int64_t GetNumElements() const` | *（纯虚函数）* 返回索引当前存储的元素总数。 |
| `GetNumberRemoved` | `int64_t GetNumberRemoved() const` | 不支持时**抛出**。返回已标记删除的元素数量。 |
| `GetMemoryUsage` | `uint64_t GetMemoryUsage() const` | *（纯虚函数）* 返回索引当前占用的内存字节数。 |
| `GetMemoryUsageDetail` | `std::unordered_map<std::string, uint64_t> GetMemoryUsageDetail() const` | 不支持时**抛出**。返回各子组件名称到内存占用字节数的映射。 |
| `EstimateMemory` | `uint64_t EstimateMemory(uint64_t num_elements) const` | 不支持时**抛出**。估算容纳 `num_elements` 条向量所需的服务态内存字节数。 |
| `EstimateBuildMemory` | `uint64_t EstimateBuildMemory(uint64_t num_elements) const` | 不支持时**抛出**。估算构建 `num_elements` 条向量时的峰值内存字节数。 |
| `GetStats` | `std::string GetStats() const` | 不支持时**抛出**。以 JSON 字符串返回索引结构与运行期统计信息。 |
| `AnalyzeIndexBySearch` | `std::string AnalyzeIndexBySearch(const SearchRequest& request)` | 不支持时**抛出**。基于探测查询执行在线分析并返回 JSON 诊断报告。 |
| `CheckIdExist` | `bool CheckIdExist(int64_t id) const` | 不支持时**抛出**。检查指定 `id` 是否存在于索引中且未被删除。 |

详见[在线调优与索引诊断](../tuning/diagnostics.md#索引诊断)、`examples/cpp/308_feature_estimate_memory.cpp` 与 `examples/cpp/319_feature_get_memory_usage.cpp`。

## 参见

- [Dataset](dataset.md) —— 组装构建/查询输入并读取检索输出。
- [搜索请求与过滤器](search.md) —— `SearchRequest`、`SearchSession`、`Filter` 与 `Bitset`。
- [序列化类型](serialization.md) —— `LoadParameters`、`BinarySet`、`ReaderSet`、`SerializeWriter` 与 `DeserializeReader`。
- [辅助类型](types.md) —— `IndexFeature`、`IndexDetailInfo` 与 `AttributeSet`。
