<!-- vsag-doc
tier: 1
category: api
status: recommended
languages: cpp
-->

# Index

`vsag::Index` (declared in `include/vsag/index.h`) is the central interface implemented by every VSAG index (`hgraph`, `ivf`, `sindi_v2`, `simq`, `lazy_hgraph`, `pyramid`, `brute_force`, `warp`, and legacy `sindi`). Callers never instantiate `Index` directly; obtain an instance from [`Factory::CreateIndex`](factory_engine.md#createindex), [`Engine::CreateIndex`](factory_engine.md#createindex-1), or [`Index::Load`](#serialization) and hold it through `IndexPtr`:

```cpp
using IndexPtr = std::shared_ptr<Index>;
```

## How to read this reference

`Index` defines both core operations and optional algorithm-specific capabilities:

- Methods marked *(pure virtual)* are implemented by every concrete index.
- Most optional virtual methods return `tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, ...))` when a concrete index does not implement them.
- Legacy statistics accessors marked **Throws** raise `std::runtime_error` instead of returning `tl::expected` when unsupported; guard calls with [`CheckFeature`](#checkfeature) or `try`/`catch`.

Common handle types on this page: `DatasetPtr` ([Dataset](dataset.md)), `FilterPtr` ([Filter](search.md#filter)), `BitsetPtr` ([Bitset](search.md#bitset)), and `BinarySet` / `ReaderSet` / `LoadParameters` ([Serialization Types](serialization.md)).

## Enumerations and helper types

### `IndexType`

```cpp
enum class IndexType {
    // Ordinals 0 and 1 were retired HNSW and DiskANN values and remain reserved.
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

Returned by [`GetIndexType`](#getindextype).

### `RemoveMode`

```cpp
enum class RemoveMode {
    MARK_REMOVE = 0,   // tombstone mark only; no graph shrink or repair (fast)
    FORCE_REMOVE = 1,  // physically reclaim slot and repair graph links (heavy)
};
```

Passed to [`Remove`](#remove).

### `MergeUnit` and `IdMapFunction`

```cpp
using IdMapFunction = std::function<std::tuple<bool, int64_t>(int64_t)>;

struct MergeUnit {
    IndexPtr index = nullptr;             // source sub-index to merge from
    IdMapFunction id_map_func = nullptr;  // per-ID filter and target-ID remap
};
```

For each source ID, `id_map_func` returns `{keep, target_id}`; when `keep` is `true`, the vector enters the destination index under `target_id`. Consumed by [`Merge`](#merge).

### `Checkpoint`

```cpp
struct Index::Checkpoint {
    BinarySet data;       // serialized intermediate build state
    bool finish = false;  // true once the incremental build finishes
};
```

Returned by [`ContinueBuild`](#continuebuild).

### Data-selection flags

Bit flags passed to [`GetDataByIdsWithFlag`](#getdatabyidswithflag), combinable with bitwise OR:

| Macro | Value | Selected payload |
| --- | --- | --- |
| `DATA_FLAG_FLOAT32_VECTOR` | `0x01` | `float32` vectors |
| `DATA_FLAG_INT8_VECTOR` | `0x02` | `int8` vectors |
| `DATA_FLAG_SPARSE_VECTOR` | `0x04` | Sparse vectors (`SparseVector`) |
| `DATA_FLAG_EXTRA_INFO` | `0x10` | Extra-info byte blobs |
| `DATA_FLAG_ATTRIBUTE` | `0x20` | Structured attributes (`AttributeSet`) |
| `DATA_FLAG_ID` | `0x40` | Element IDs |
| `DATA_FLAG_PATH` | `0x80` | Pyramid hierarchy paths retained with `store_paths: true` |

### `WriteFuncType`

```cpp
using OffsetType = uint64_t;
using SizeType = uint64_t;
using WriteFuncType = std::function<void(OffsetType, SizeType, const void*)>;
```

Callback sink for [`Serialize(WriteFuncType)`](#serialize); each invocation writes `SizeType` bytes from the source buffer to logical offset `OffsetType`.

### `StreamingBlockLayout` and `StreamingIndexMetadata`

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

Returned by [`Index::GetStreamingMetadata`](#serialization) when inspecting a streaming index file without loading its vector/graph blocks.

## Build & train

| Method | Signature | Notes |
| --- | --- | --- |
| `Build` | `tl::expected<std::vector<int64_t>, Error> Build(const DatasetPtr& base)` | *(pure virtual)* Builds the index from `base` and returns any IDs that failed insertion. |
| `Train` | `tl::expected<void, Error> Train(const DatasetPtr& data)` | Trains centroids or quantizer codebooks on `data` without inserting vectors. |
| `Add` | `tl::expected<std::vector<int64_t>, Error> Add(const DatasetPtr& base)` | Inserts new vectors into an empty or already-built index; returns failed IDs. |
| `Tune` | `tl::expected<bool, Error> Tune(const std::string& parameters, bool disable_future_tuning = false)` | Applies runtime tuning; pass `true` to lock further tuning. See [Online tuning](../tuning/diagnostics.md#online-tuning). |
| <a id="continuebuild"></a>`ContinueBuild` | `tl::expected<Checkpoint, Error> ContinueBuild(const DatasetPtr& base, const BinarySet& binary_set)` | Advances staged construction using the previous [`Checkpoint`](#checkpoint) `BinarySet`. |
| `RebuildIVFBucketGraphs` | `tl::expected<void, Error> RebuildIVFBucketGraphs()` | Rebuilds internal bucket graphs on IVF indexes (`graph_build_threshold > 0`) after `Add` calls. |

- `RebuildIVFBucketGraphs` requires exclusive access: do not run concurrently with `Add`, `Remove`, `Build`, or `Serialize`.
- See [Index Lifecycle and Updates](../scenarios/index_lifecycle.md#build-and-train) and `examples/cpp/311_feature_train.cpp`.

## Update & remove

| Method | Signature | Notes |
| --- | --- | --- |
| <a id="remove"></a>`Remove` | `tl::expected<uint32_t, Error> Remove(const std::vector<int64_t>& ids, RemoveMode mode = RemoveMode::MARK_REMOVE)` | Removes a batch of IDs and returns the count actually removed. |
| `Remove` | `tl::expected<uint32_t, Error> Remove(int64_t id, RemoveMode mode = RemoveMode::MARK_REMOVE)` | Convenience overload for removing a single ID. |
| `UpdateId` | `tl::expected<bool, Error> UpdateId(int64_t old_id, int64_t new_id)` | Relabels an existing vector from `old_id` to `new_id` in place. |
| `UpdateVector` | `tl::expected<bool, Error> UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update = false)` | Replaces the vector stored at `id`; `force_update = false` checks neighborhood connectivity first. |
| `UpdateExtraInfo` | `tl::expected<bool, Error> UpdateExtraInfo(const DatasetPtr& new_base)` | Replaces stored extra-info blobs for the IDs in `new_base`. |
| `UpdateAttribute` | `tl::expected<void, Error> UpdateAttribute(int64_t id, const AttributeSet& new_attrs)` | Replaces the attributes attached to `id`. |
| `UpdateAttribute` | `tl::expected<void, Error> UpdateAttribute(int64_t id, const AttributeSet& new_attrs, const AttributeSet& origin_attrs)` | Updates `id`'s attributes using `origin_attrs` to accelerate inverted-index updates. |

See [Incremental updates and deletion](../scenarios/index_lifecycle.md#incremental-updates), `examples/cpp/303_feature_remove.cpp`, and `examples/cpp/305_feature_update.cpp`.

## Search

Use [`SearchWithRequest`](#searchwithrequest) for new C++ code: it accepts a single [`SearchRequest`](search.md#searchrequest) combining query payload, KNN or range parameters, attribute/callback/bitset filters, custom distance callbacks, and iterator state. For multi-page continuation over a fixed query, use `OpenSearchSession`.

Every search call returns a `DatasetPtr`:
- Single-query KNN sets `GetNumElements() == 1` and `GetDim()` to the returned neighbor count.
- Batched HGraph and IVF KNN return a row-major `GetNumElements() x GetDim()` matrix (HGraph pads missing slots with `id == -1` and `+infinity` distance, and rejects active label `-1` in batch mode).
- Range search sets `GetNumElements() == 1` and `GetDim()` to the match count.

### `SearchWithRequest`

```cpp
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
SearchWithRequest(const SearchRequest& request) const;
```

Executes KNN or range search configured by [`SearchRequest`](search.md#searchrequest).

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

Opens an owning, single-consumer [`SearchSession`](search.md#searchsession) for progressive candidate pagination (currently supported on `hgraph`, probed via `SUPPORT_CONTINUE_SEARCH_SESSION`). Do not mutate the index while a session is open, and ensure any caller-supplied `allocator` outlives the session. See [RAII `SearchSession`](../scenarios/query_modes.md#iterator-search) and `examples/cpp/332_feature_search_session.cpp`.

### `KnnSearch` overloads

```cpp
// (1) Bitset pre-filter — pure virtual
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query,
          int64_t k,
          const std::string& parameters,
          BitsetPtr invalid = nullptr) const = 0;

// (2) Callback pre-filter — pure virtual
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query,
          int64_t k,
          const std::string& parameters,
          const std::function<bool(int64_t)>& filter) const = 0;

// (3) Filter object
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query,
          int64_t k,
          const std::string& parameters,
          const FilterPtr& filter) const;

// (4) Filter + iterator context
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query,
          int64_t k,
          const std::string& parameters,
          const FilterPtr& filter,
          IteratorContext*& iter_ctx,
          bool is_last_search) const;

// (5) SearchParam — [[deprecated("use SearchWithrequest instead")]]
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
KnnSearch(const DatasetPtr& query, int64_t k, SearchParam& search_param) const;
```

Filter polarity notes:
- In overloads `(1)` and `(2)`, `true` means **exclude**: `invalid->Test(id) == true` or `filter(id) == true` filters `id` out.
- In overloads `(3)` and `(4)`, [`Filter::CheckValid(id)`](search.md#filter) uses the opposite polarity (`true` means **keep**). See [Filtering and Hybrid Search](../advanced/filtered_search.md) and `examples/cpp/301_feature_filter.cpp`.
- Overload `(4)` drives stateful pagination via [`IteratorContext`](search.md#iteratorcontext); reuse `iter_ctx` across calls and pass `is_last_search = true` on the final call.

### `RangeSearch` overloads

```cpp
// (1) Unfiltered — pure virtual
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
RangeSearch(const DatasetPtr& query,
            float radius,
            const std::string& parameters,
            int64_t limited_size = -1) const = 0;

// (2) Bitset pre-filter — pure virtual
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
RangeSearch(const DatasetPtr& query,
            float radius,
            const std::string& parameters,
            BitsetPtr invalid,
            int64_t limited_size = -1) const = 0;

// (3) Callback pre-filter — pure virtual
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
RangeSearch(const DatasetPtr& query,
            float radius,
            const std::string& parameters,
            const std::function<bool(int64_t)>& filter,
            int64_t limited_size = -1) const = 0;

// (4) Filter object
[[nodiscard]] virtual tl::expected<DatasetPtr, Error>
RangeSearch(const DatasetPtr& query,
            float radius,
            const std::string& parameters,
            const FilterPtr& filter,
            int64_t limited_size = -1) const;
```

Returns neighbors within distance `radius`. Pass `limited_size < 0` for no cap or `limited_size >= 1` to cap returned matches (`limited_size == 0` returns an error). Filter polarity matches `KnnSearch`. See [Range Search](../scenarios/query_modes.md#range-search) and `examples/cpp/302_feature_range_search.cpp`.

## Distance by id

| Method | Signature | Notes |
| --- | --- | --- |
| `CalcDistanceById` | `tl::expected<float, Error> CalcDistanceById(const float* vector, int64_t id, bool calculate_precise_distance = true) const` | Computes distance from a contiguous `float32` query to `id`; returns `INVALID_ARGUMENT` if `id` is missing. |
| `CalcDistanceById` | `tl::expected<float, Error> CalcDistanceById(const DatasetPtr& vector, int64_t id, bool calculate_precise_distance = true) const` | Single-query overload accepting dense `Float32Vectors`, sparse `SparseVectors`, or `MultiVectors` (`WARP`/`SIMQ`). |
| `CalcDistancesById` | `tl::expected<DatasetPtr, Error> CalcDistancesById(const float* query, const int64_t* ids, int64_t count, bool calculate_precise_distance = true, int64_t topk = -1) const` | Batch distance lookup for one dense `float32` query across `count` target IDs, with optional `topk` selection. |
| `CalcDistancesById` | `tl::expected<DatasetPtr, Error> CalcDistancesById(const DatasetPtr& query, const int64_t* ids, int64_t count, bool calculate_precise_distance = true, int64_t topk = -1) const` | Dataset-backed single- or multi-query batch lookup (`NumElements() * count` row-major IDs when `SUPPORT_BATCH_CALC_DISTANCE_BY_ID` holds). |
| `CalDistanceById` | Same signatures as `CalcDistancesById` (`[[deprecated]]`) | Deprecated forwarding alias to `CalcDistancesById`. See [C++ implementation migration](../scenarios/query_modes.md#c-implementation-migration). |

Batch distance behavior:
- Setting `calculate_precise_distance = true` evaluates full-precision codes (which may trigger disk I/O); `false` allows approximate quantized distances.
- When `topk == -1` (default), `GetDim() == count` and distances stay in input ID order without returned IDs. When `topk > 0`, `GetDim() == min(topk, count)` and each row returns the smallest distances sorted ascending along with matching `GetIds()` (missing IDs sort last).
- Missing or deleted IDs produce a quiet-`NaN` distance and `GetValids()[i] == false` (length `GetNumElements() * GetDim()`, or `nullptr` when `count == 0`). Always inspect `GetValids()` rather than comparing floating-point distances.
- See [Calculate Distance by ID](../scenarios/query_modes.md#calculate-distance-by-id) and `examples/cpp/306_feature_calculate_distance_by_id.cpp`.

## Conjugate-graph enhancement

Tier 3 `[Experimental]` methods used with `use_conjugate_graph: true`:

| Method | Signature | Notes |
| --- | --- | --- |
| `Pretrain` | `tl::expected<uint32_t, Error> Pretrain(const std::vector<int64_t>& base_tag_ids, uint32_t k, const std::string& parameters)` | `[Experimental]` Enhances selected base IDs with perturbed queries; returns added conjugate edges. |
| `Feedback` | `tl::expected<uint32_t, Error> Feedback(const DatasetPtr& query, int64_t k, const std::string& parameters, int64_t global_optimum_tag_id = INT64_MAX)` | `[Experimental]` Records missed-neighbor feedback edges into the conjugate graph. |

See [Graph Enhancement (Experimental)](../indexes/enhance_graph.md).

## Data retrieval

| Method | Signature | Notes |
| --- | --- | --- |
| `GetMinAndMaxId` | `tl::expected<std::pair<int64_t, int64_t>, Error> GetMinAndMaxId() const` | Returns `{min_id, max_id}` across active elements in the index. |
| `GetExtraInfoByIds` | `tl::expected<void, Error> GetExtraInfoByIds(const int64_t* ids, int64_t count, char* extra_infos) const` | Copies extra-info records for `ids` into caller buffer `extra_infos`. |
| `GetRawVectorByIds` | `tl::expected<DatasetPtr, Error> GetRawVectorByIds(const int64_t* ids, int64_t count, Allocator* specified_allocator = nullptr) const` | Reconstructs stored vectors for `ids`; quantization or transforms may prevent bitwise identity. |
| `GetDataByIds` | `tl::expected<DatasetPtr, Error> GetDataByIds(const int64_t* ids, int64_t count) const` | Retrieves the index's default stored fields for `ids`. |
| <a id="getdatabyidswithflag"></a>`GetDataByIdsWithFlag` | `tl::expected<DatasetPtr, Error> GetDataByIdsWithFlag(const int64_t* ids, int64_t count, uint64_t selected_data_flag) const` | Retrieves fields selected via [`DATA_FLAG_*`](#data-selection-flags) (`DATA_FLAG_PATH` requires Pyramid `store_paths: true`). |
| `GetIndexDetailInfos` | `tl::expected<std::vector<IndexDetailInfo>, Error> GetIndexDetailInfos() const` | Lists available introspection fields. See [`IndexDetailInfo`](types.md#index-detail-info). |
| `GetDetailDataByName` | `tl::expected<DetailDataPtr, Error> GetDetailDataByName(const std::string& name, IndexDetailInfo& info) const` | Fetches one detail payload by `name` and populates `info`. |

See [Index Introspection](../tuning/diagnostics.md#index-introspection) and `examples/cpp/317_feature_get_detail_data.cpp`.

## Capabilities, merge, clone, export

| Method | Signature | Notes |
| --- | --- | --- |
| <a id="checkfeature"></a>`CheckFeature` | `bool CheckFeature(IndexFeature feature) const` | Returns `true` when the index supports [`IndexFeature`](types.md#indexfeature). |
| <a id="merge"></a>`Merge` | `tl::expected<void, Error> Merge(const std::vector<MergeUnit>& merge_units)` | Merges compatible sub-indexes with ID filtering/remapping (`MergeUnit`). Requires exclusive destination access. |
| `Clone` | `tl::expected<IndexPtr, Error> Clone(const std::shared_ptr<Allocator>& allocator = nullptr) const` | Returns an independent deep copy of the index. |
| `ExportModel` | `tl::expected<IndexPtr, Error> ExportModel() const` | Exports an empty index retaining trained centroids, transforms, and quantizer codebooks. |
| `ExportIDs` | `tl::expected<DatasetPtr, Error> ExportIDs() const` | Exports all active IDs in a `Dataset`. |
| `SetImmutable` | `tl::expected<void, Error> SetImmutable()` | Transitions the index to read-only serving mode; subsequent mutations are rejected. |
| `GetAttrTypeSchema` | `const AttrTypeSchema* GetAttrTypeSchema() const` | Returns the index's attribute schema for [`AstParse`](search.md#filtering-fields), or `nullptr` if unconfigured. |

See [Index Lifecycle and Updates](../scenarios/index_lifecycle.md), `examples/cpp/309_feature_clone.cpp`, `examples/cpp/310_feature_export_model.cpp`, and `examples/cpp/315_feature_hgraph_merge.cpp`.

## Serialization

| Method | Signature | Notes |
| --- | --- | --- |
| `SerializeStreaming` | `tl::expected<void, Error> SerializeStreaming(std::ostream& out_stream) const` | Writes the recommended single-file header-first streaming snapshot to `out_stream`. |
| `Load` | `static tl::expected<IndexPtr, Error> Load(std::istream& in_stream, const LoadParameters& parameters = LoadParameters(), Allocator* allocator = nullptr)` | Static loader: reads streaming metadata, creates the matching index, and applies [`LoadParameters`](serialization.md#loadparameters). |
| `DeserializeStreaming` | `tl::expected<void, Error> DeserializeStreaming(std::istream& in_stream)` | Restores a streaming snapshot into an existing empty, parameter-compatible index in memory. |
| `GetStreamingMetadata` | `static tl::expected<StreamingIndexMetadata, Error> GetStreamingMetadata(std::istream& in_stream)` | Reads `StreamingIndexMetadata` (JSON metadata and block offsets) from a streaming snapshot header. |
| <a id="serialize"></a>`Serialize` | `tl::expected<BinarySet, Error> Serialize() const` | *(pure virtual)* Serializes index segments into an in-memory [`BinarySet`](serialization.md#binaryset). |
| `Serialize` | `tl::expected<void, Error> Serialize(WriteFuncType write_func) const` | Streams footer-format segments through a [`WriteFuncType`](#writefunctype) callback. |
| `Serialize` | `tl::expected<void, Error> Serialize(std::ostream& out_stream)` | Writes footer-format serialized bytes to an output stream. |
| `Serialize` | `tl::expected<void, Error> Serialize(SerializeWriter& writer, uint64_t chunk_size = DEFAULT_SERIALIZE_CHUNK_SIZE)` | Writes chunked frames (optionally compressed) via [`SerializeWriter`](serialization.md#serializewriter-and-deserializereader). |
| `Deserialize` | `tl::expected<void, Error> Deserialize(const BinarySet& binary_set)` | *(pure virtual)* Restores an empty index from an in-memory `BinarySet`. |
| `Deserialize` | `tl::expected<void, Error> Deserialize(const ReaderSet& reader_set)` | *(pure virtual)* Restores an empty index from lazy [`ReaderSet`](serialization.md#readerset) handles. |
| `Deserialize` | `tl::expected<void, Error> Deserialize(std::istream& in_stream)` | Restores an empty index from a footer-format input stream. |
| `ParallelDeserialize` | `tl::expected<void, Error> ParallelDeserialize(DeserializeReader& reader)` | Loads chunked or plain footer-format files concurrently via [`DeserializeReader`](serialization.md#serializewriter-and-deserializereader). |

- Calling `Deserialize`, `DeserializeStreaming`, or `ParallelDeserialize` on a non-empty index returns `ErrorType::INDEX_NOT_EMPTY`.
- `ParallelDeserialize` invokes the index allocator from multiple worker threads concurrently, so any custom `Allocator` must be thread-safe.
- See [Persistence and Loading](../scenarios/persistence.md) and `examples/cpp/401_persistent_kv.cpp`, `examples/cpp/402_persistent_streaming.cpp`, and `examples/cpp/403_persistent_streaming_load.cpp`.

## Cache (build acceleration)

| Method | Signature | Notes |
| --- | --- | --- |
| `ExportCache` | `tl::expected<void, Error> ExportCache(std::ostream& out_stream) const` | Exports build-time graph neighborhood cache entries to `out_stream`. |
| `ImportCache` | `tl::expected<void, Error> ImportCache(std::istream& in_stream)` | Imports an exported cache into an empty index so the next `Build` reuses cached neighbors. |

HGraph matches cache entries across snapshots using `Dataset::SourceID`. Import the cache into a compatible empty index before calling `Build()`. See [Build Acceleration Cache](../scenarios/index_lifecycle.md#build-cache).

## Statistics & introspection

Methods in this table return plain values rather than `tl::expected`. **Methods marked "Throws" raise `std::runtime_error`** when the concrete index does not implement them.

| Method | Signature | Notes |
| --- | --- | --- |
| <a id="getindextype"></a>`GetIndexType` | `IndexType GetIndexType() const` | **Throws** if unsupported. Returns the concrete [`IndexType`](#indextype). |
| `GetNumElements` | `int64_t GetNumElements() const` | *(pure virtual)* Returns total elements stored in the index. |
| `GetNumberRemoved` | `int64_t GetNumberRemoved() const` | **Throws** if unsupported. Returns count of tombstoned/removed elements. |
| `GetMemoryUsage` | `uint64_t GetMemoryUsage() const` | *(pure virtual)* Returns current in-memory footprint in bytes. |
| `GetMemoryUsageDetail` | `std::unordered_map<std::string, uint64_t> GetMemoryUsageDetail() const` | **Throws** if unsupported. Maps each component name to its byte usage. |
| `EstimateMemory` | `uint64_t EstimateMemory(uint64_t num_elements) const` | **Throws** if unsupported. Estimates serving memory in bytes for `num_elements`. |
| `EstimateBuildMemory` | `uint64_t EstimateBuildMemory(uint64_t num_elements) const` | **Throws** if unsupported. Estimates peak build memory in bytes for `num_elements`. |
| `GetStats` | `std::string GetStats() const` | **Throws** if unsupported. Returns index statistics and structure diagnostics as JSON. |
| `AnalyzeIndexBySearch` | `std::string AnalyzeIndexBySearch(const SearchRequest& request)` | **Throws** if unsupported. Runs probe-query analysis and returns a JSON report. |
| `CheckIdExist` | `bool CheckIdExist(int64_t id) const` | **Throws** if unsupported. Returns `true` when `id` exists and has not been removed. |

See [Online Optimization and Diagnostics](../tuning/diagnostics.md#index-diagnosis), `examples/cpp/308_feature_estimate_memory.cpp`, and `examples/cpp/319_feature_get_memory_usage.cpp`.

## See also

- [Dataset](dataset.md) — construct input datasets and inspect search outputs.
- [Search Request & Filters](search.md) — `SearchRequest`, `SearchSession`, `Filter`, and `Bitset`.
- [Serialization Types](serialization.md) — `LoadParameters`, `BinarySet`, `ReaderSet`, `SerializeWriter`, and `DeserializeReader`.
- [Auxiliary Types](types.md) — `IndexFeature`, `IndexDetailInfo`, and `AttributeSet`.
