// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstdint>
#include <functional>
#include <iosfwd>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vsag/allocator.h"
#include "vsag/binaryset.h"
#include "vsag/bitset.h"
#include "vsag/dataset.h"
#include "vsag/deserialize_reader.h"
#include "vsag/errors.h"
#include "vsag/expected.hpp"
#include "vsag/filter.h"
#include "vsag/index_detail_info.h"
#include "vsag/index_features.h"
#include "vsag/iterator_context.h"
#include "vsag/load_parameters.h"
#include "vsag/readerset.h"
#include "vsag/search_param.h"
#include "vsag/search_request.h"
#include "vsag/search_session.h"
#include "vsag/serialize_writer.h"

namespace vsag {

class AttrTypeSchema;
class Index;
using IndexPtr = std::shared_ptr<Index>;
using IdMapFunction = std::function<std::tuple<bool, int64_t>(int64_t)>;

struct MergeUnit {
    IndexPtr index = nullptr;
    IdMapFunction id_map_func = nullptr;
};

enum class IndexType {
    // Values 0 and 1 were assigned to the removed HNSW and DiskANN types. Do not reuse them:
    // maintained index ordinals must remain stable for API and serialization compatibility.
    HGRAPH = 2,
    IVF = 3,
    PYRAMID = 4,
    BRUTEFORCE = 5,
    SPARSE = 6,
    SINDI = 7,
    WARP = 8,
    LAZY_HGRAPH = 9,
    SIMQ = 10,  ///< Single Index for Multi-vector Query.
    SINDI_V2 = 11,
    UHG = 12  ///< Unified dense-sparse hybrid graph.
};
#define DATA_FLAG_FLOAT32_VECTOR 0x01
#define DATA_FLAG_INT8_VECTOR 0x02
#define DATA_FLAG_SPARSE_VECTOR 0x04
#define DATA_FLAG_EXTRA_INFO 0x10
#define DATA_FLAG_ATTRIBUTE 0x20
#define DATA_FLAG_ID 0x40
#define DATA_FLAG_PATH 0x80

using OffsetType = uint64_t;
using SizeType = uint64_t;
using WriteFuncType = std::function<void(OffsetType, SizeType, const void*)>;

enum class RemoveMode {
    /** mark the vector as deleted, but not remove it from index, no shrink and repair,
        * this mode is fast */
    MARK_REMOVE = 0,

    /** remove the vector from index and repair the index, this mode is heavy */
    FORCE_REMOVE = 1,

};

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

class Index {
public:
    /**
     * @brief Get Index Type
     * @return IndexType
     */
    [[nodiscard]] virtual IndexType
    GetIndexType() const {
        throw std::runtime_error("Index does not support GetIndexType");
    }

public:
    // [basic methods]

    /**
      * @brief Building index with all vectors
      * 
      * @param base should contains dim, num_elements, ids and vectors
      * @return IDs that failed to insert into the index
      */
    virtual tl::expected<std::vector<int64_t>, Error>
    Build(const DatasetPtr& base) = 0;

    /**
     * @brief Tunes the index using the specified parameters.
     *
     * @param parameters Parameters used to configure the tuning process.
     * @param disable_future_tuning If true, further tuning will be disabled after this call.
     * @return An expected containing:
     *         - bool: true if tuning was applied successfully; false otherwise.
     *         - Error: error details if the tuning operation fails.
     */
    virtual tl::expected<bool, Error>
    Tune(const std::string& parameters, bool disable_future_tuning = false) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support Tune"));
    }

    /**
      * @brief Training index with given vectors
      *
      * @param datas should contains dim, num_elements, ids and vectors
      * @return result indicates whether the train operation is successful.
      */
    virtual tl::expected<void, Error>
    Train(const DatasetPtr& data) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support Train"));
    }

    struct Checkpoint {
        BinarySet data;
        bool finish = false;
    };

    /**
      * @brief Provide dynamism for indexes that do not support insertions
      *
      * @param base should contains dim, num_elements, ids and vectors
      * @param binary_set contains intermediate data from the last checkpoint
      * @return intermediate data of the current checkpoint
      */
    virtual tl::expected<Checkpoint, Error>
    ContinueBuild(const DatasetPtr& base, const BinarySet& binary_set) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support partial build"));
    }

    /**
      * @brief Add new vectors into the index
      *
      * @param base should contains dim, num_elements, ids and vectors
      * @return IDs that failed to insert into the index
      */
    [[nodiscard]] virtual tl::expected<std::vector<int64_t>, Error>
    Add(const DatasetPtr& base) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support adding vectors"));
    }

    /**
     * @brief Remove the vectors corresponding to the given IDs from the index
     *
     * @param ids of the vectors that need to be removed from the index
     * @return number of vectors that successfully removed from the index
     */
    virtual tl::expected<uint32_t, Error>
    Remove(const std::vector<int64_t>& ids, RemoveMode mode = RemoveMode::MARK_REMOVE) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support Remove"));
    }

    /**
     * @brief Remove the vector corresponding to the given ID from the index
     *
     * @param id of the vector that need to be removed from the index
     * @return number of vectors that successfully removed from the index
     */
    virtual tl::expected<uint32_t, Error>
    Remove(int64_t id, RemoveMode mode = RemoveMode::MARK_REMOVE) {
        return this->Remove(std::vector<int64_t>({id}), mode);
    }

    /**
     * @brief Update the id of a base point from the index
     *
     * @param old_id indicates the old id of a base point in index
     * @param new_id is the updated new id of the base point
     * @return result indicates whether the update operation is successful.
     */
    virtual tl::expected<bool, Error>
    UpdateId(int64_t old_id, int64_t new_id) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support update id"));
    }

    /**
     * @brief Update the vector of a base point from the index
     *
     * @param id indicates the old id of a base point in index
     * @param new_base is the updated new vector of the base point
     * @param force_update is false means that a check of the connectivity of the graph updated by this operation is performed
     * @return result indicates whether the update operation is successful.
     */
    virtual tl::expected<bool, Error>
    UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update = false) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support update vector"));
    }

    virtual tl::expected<bool, Error>
    UpdateExtraInfo(const DatasetPtr& new_base) {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support update extra info"));
    }

    /**
     * @brief Update the attribute of a base point from the index
     *
     * @param id indicates the id of a base point in index
     * @param origin_attrs is the origin attributes of the base point
     * @param new_attrs is the new attributes of the base point
     * @return result indicates whether the update operation is successful.
     */
    virtual tl::expected<void, Error>
    UpdateAttribute(int64_t id, const AttributeSet& new_attrs) {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support update attribute"));
    }

    /**
     * @brief Update the attribute of a base point from the index
     *
     * @param id indicates the id of a base point in index
     * @param new_attrs is the new attributes of the base point
     * @param origin_attrs is the origin attributes of the base point
     * @return result indicates whether the update operation is successful.
     */
    virtual tl::expected<void, Error>
    UpdateAttribute(int64_t id, const AttributeSet& new_attrs, const AttributeSet& origin_attrs) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                  "Index does not support update attribute with origin attributes"));
    }

public:
    // [search methods]

    /**
      * @brief Perform KNN search; HGraph and IVF also accept batched queries.
      * 
      * @param query should contains dim, num_elements and vectors
      * @param k the result size of every query
      * @param invalid represents whether an element is filtered out by pre-filter
      * @return result contains 
      *                - single-query: num_elements = 1, dim is the actual result count
      *                - batched HGraph/IVF KNN: num_elements is the query count;
      *                  ids and distances use row-major num_elements x dim storage
      *                - HGraph missing neighbors use id = -1, distance = +infinity;
      *                  active external label -1 is rejected for batched HGraph KNN
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              BitsetPtr invalid = nullptr) const = 0;

    /**
      * @brief Perform KNN search; HGraph and IVF also accept batched queries.
      *
      * @param query should contains dim, num_elements and vectors
      * @param k the result size of every query
      * @param filter represents whether an element is filtered out by pre-filter
      * @return result contains
      *                - single-query: num_elements = 1, dim is the actual result count
      *                - batched HGraph/IVF KNN: num_elements is the query count;
      *                  ids and distances use row-major num_elements x dim storage
      *                - HGraph missing neighbors use id = -1, distance = +infinity;
      *                  active external label -1 is rejected for batched HGraph KNN
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const std::function<bool(int64_t)>& filter) const = 0;

    /**
      * @brief Perform KNN search; HGraph and IVF also accept batched queries.
      *
      * @param query should contains dim, num_elements and vectors
      * @param k the result size of every query
      * @param filter represents whether an element is filtered out by pre-filter
      * @return result contains
      *                - single-query: num_elements = 1, dim is the actual result count
      *                - batched HGraph/IVF KNN: num_elements is the query count;
      *                  ids and distances use row-major num_elements x dim storage
      *                - HGraph missing neighbors use id = -1, distance = +infinity;
      *                  active external label -1 is rejected for batched HGraph KNN
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support KnnSearch with FilterPtr"));
    }

    /**
     * @brief Open an owning, fixed-query continuation session.
     * The index must not be mutated while the session is open. A caller-supplied
     * allocator must outlive the session; returned datasets own independent buffers.
     * Supply filter/search parameters to each Next. The defaults in both overloads
     * resolve to @c {"hgraph":{"ef_search":100}}, which is the only supported
     * backend currently. Future backends must accept or replace that JSON; callers
     * should not rely on it remaining backend-neutral.
     */
    [[nodiscard]] tl::expected<std::unique_ptr<SearchSession>, Error>
    OpenSearchSession(const DatasetPtr& query, Allocator* allocator = nullptr) const {
        // Intentionally share the options default: these two convenience paths must agree.
        return OpenSearchSession(
            query, 1, SearchSessionNextOptions{}.search_parameters, nullptr, allocator);
    }

    // Nonvirtual entry point preserves the public Index vtable relative to the base revision.
    [[nodiscard]] tl::expected<std::unique_ptr<SearchSession>, Error>
    OpenSearchSession(const DatasetPtr& query,
                      int64_t k_per_call,
                      const std::string& parameters,
                      const FilterPtr& filter = nullptr,
                      Allocator* allocator = nullptr) const;

    /**
      * @brief Performing search with request on index
      * 
      * @param request @see SearchRequest
      * @return result contains
      *                - single-query: num_elements = 1 and dim is the actual result count
      *                - HGraph/IVF batched KNN: num_elements is the query count; ids and
      *                  distances form a row-major num_elements x dim matrix. Missing HGraph
      *                  neighbors are padded with id = -1 and distance = +infinity.
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    SearchWithRequest(const SearchRequest& request) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support Search With Request"));
    }

    /**
      * @brief Performing single KNN search on index
      *
      * @param query should contains dim, num_elements and vectors
      * @param k the result size of every query
      * @param filter represents whether an element is filtered out by pre-filter
      * @param iter_ctx iterative filter context
      * @param is_last_search last iterator filter search flag
      * @return result contains
      *                - num_elements: 1
      *                - ids, distances: length is (num_elements * k)
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter,
              IteratorContext*& iter_ctx,
              bool is_last_search) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support KnnSearch with IteratorContext"));
    }

    /**
      * [[deprecated("use SearchWithrequest instead")]]
      *
      * @brief Performing single KNN search on index
      *
      * @param query should contains dim, num_elements and vectors
      * @param k the result size of every query
      * @param search_param search param contains filter, iter_ctx and allocator
      * @return result contains
      *                - num_elements: 1
      *                - ids, distances: length is (num_elements * k)
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    KnnSearch(const DatasetPtr& query, int64_t k, SearchParam& search_param) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support KnnSearch with SearchParam"));
    }

    /**
      * @brief Performing single range search on index
      *
      * @param query should contains dim, num_elements and vectors
      * @param radius of search, determines which results will be returned
      * @param limited_size of search result size.
      *                - limited_size <= 0 : no limit
      *                - limited_size == 0 : error
      *                - limited_size >= 1 : limit result size to limited_size
      * @return result contains
      *                - num_elements: 1
      *                - dim: the size of results
      *                - ids, distances: length is dim
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                int64_t limited_size = -1) const = 0;

    /**
      * @brief Performing single range search on index
      *
      * @param query should contains dim, num_elements and vectors
      * @param radius of search, determines which results will be returned
      * @param limited_size of search result size.
      *                - limited_size <= 0 : no limit
      *                - limited_size == 0 : error
      *                - limited_size >= 1 : limit result size to limited_size
      * @param invalid represents whether an element is filtered out by pre-filter
      * @return result contains
      *                - num_elements: 1
      *                - dim: the size of results
      *                - ids, distances: length is dim
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                BitsetPtr invalid,
                int64_t limited_size = -1) const = 0;

    /**
      * @brief Performing single range search on index
      *
      * @param query should contains dim, num_elements and vectors
      * @param radius of search, determines which results will be returned
      * @param limited_size of search result size.
      *                - limited_size <= 0 : no limit
      *                - limited_size == 0 : error
      *                - limited_size >= 1 : limit result size to limited_size
      * @param filter represents whether an element is filtered out by pre-filter
      * @return result contains
      *                - num_elements: 1
      *                - dim: the size of results
      *                - ids, distances: length is dim
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const std::function<bool(int64_t)>& filter,
                int64_t limited_size = -1) const = 0;

    /**
      * @brief Performing single range search on index
      *
      * @param query should contains dim, num_elements and vectors
      * @param radius of search, determines which results will be returned
      * @param limited_size of search result size.
      *                - limited_size <= 0 : no limit
      *                - limited_size == 0 : error
      *                - limited_size >= 1 : limit result size to limited_size
      * @param filter represents whether an element is filtered out by pre-filter
      * @return result contains
      *                - num_elements: 1
      *                - dim: the size of results
      *                - ids, distances: length is dim
      */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const FilterPtr& filter,
                int64_t limited_size = -1) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support RangeSearch with FilterPtr"));
    }

    /**
     * @brief Pretraining the conjugate graph involves searching with generated queries and providing feedback.
     *
     * @param base_tag_ids is the label of choosen base vectors that need to be enhanced
     * @param k is the number of edges inserted into conjugate graph
     * @return result is the number of successful insertions into conjugate graph
     */
    virtual tl::expected<uint32_t, Error>
    Pretrain(const std::vector<int64_t>& base_tag_ids, uint32_t k, const std::string& parameters) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support pretrain"));
    }

    /**
     * @brief Performing feedback on conjugate graph
     *
     * @param query should contains dim, num_elements and vectors
     * @param k is the number of edges inserted into conjugate graph
     * @param global_optimum_tag_id is the label of exact nearest neighbor
     * @return result is the number of successful insertions into conjugate graph
     */
    virtual tl::expected<uint32_t, Error>
    Feedback(const DatasetPtr& query,
             int64_t k,
             const std::string& parameters,
             int64_t global_optimum_tag_id = std::numeric_limits<int64_t>::max()) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support feedback"));
    }

    /**
     * @brief Calculate the distance between the query and the vector of the given ID.
     *
     * Suitable for dense vector indexes such as HGraph, BruteForce, IVF, and Pyramid.
     * The query must be a contiguous float32 array with dimension matching the index.
     * For sparse vector indexes (SINDI, SINDI_V2), this overload is not applicable;
     * use CalcDistanceById(DatasetPtr, int64_t, bool) instead.
     *
     * @param vector The embedding of the query (float32 array for dense vectors).
     * @param id The unique identifier of the vector in the index for which the distance is computed.
     * @param calculate_precise_distance If true, the function will attempt to use high-precision
     *        vectors (e.g., full-precision float32) for distance computation, even if it requires
     *        loading data from disk, which may incur I/O overhead. If false, the implementation may
     *        use quantized or approximate representations for faster computation.
     * @return result is the distance between the query and the vector of the given ID.
     *         An Error with ErrorType::INVALID_ARGUMENT is returned if the label does not exist
     *         or has been removed.
     */
    [[nodiscard]] virtual tl::expected<float, Error>
    CalcDistanceById(const float* vector,
                     int64_t id,
                     bool calculate_precise_distance = true) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support get distance by id"));
    }

    /**
     * @brief Calculate the distance between the query and the vector of the given ID.
     *
     * Accepts one query in the index's native representation: Float32Vectors for dense indexes,
     * SparseVectors for SINDI/SINDI_V2, or MultiVectors and MultiVectorDim for WARP/SIMQ.
     * Dense Dataset queries and raw float pointers have the same distance semantics.
     * Use CalcDistancesById for multiple query rows.
     *
     * @param vector A Dataset containing exactly one native query.
     * @param id is the unique identifier of the vector to be calculated in the index.
     * @param calculate_precise_distance If true, the function will attempt to use high-precision
     *        vectors (e.g., full-precision float32) for distance computation, even if it requires
     *        loading data from disk, which may incur I/O overhead. If false, the implementation may
     *        use quantized or approximate representations for faster computation.
     * @return result is the distance between the query and the vector of the given ID.
     *         An Error with ErrorType::INVALID_ARGUMENT is returned if the label does not exist
     *         or has been removed.
     */
    [[nodiscard]] virtual tl::expected<float, Error>
    CalcDistanceById(const DatasetPtr& vector,
                     int64_t id,
                     bool calculate_precise_distance = true) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support get distance by id"));
    }

    /**
     * @brief Calculate the distance between the query and the vector of the given ID for batch.
     *
     * Suitable for dense vector indexes. HGraph, BruteForce, IVF, and Pyramid support top-k
     * output when they advertise the corresponding batch distance feature.
     * The query must be a contiguous float32 array. For sparse vector indexes
     * (SINDI, SINDI_V2), this overload is not applicable; use
     * CalDistanceById(DatasetPtr, const int64_t*, int64_t, bool) instead.
     *
     * @param query is the embedding of query (float32 array for dense vectors).
     * @param ids is the unique identifier of the vector to be calculated in the index.
     * @param count is the count of ids
     * @param calculate_precise_distance If true, the function will attempt to use high-precision
     *        vectors (e.g., full-precision float32) for distance computation, even if it requires
     *        loading data from disk, which may incur I/O overhead. If false, the implementation may
     *        use quantized or approximate representations for faster computation.
     * @param topk If -1 (default), returns all count distances without IDs and without sorting.
     *        If positive, returns the top-k smallest distances in ascending order along with
     *        matching IDs. The result Dim is min(topk, count). Invalid IDs (missing labels) are
     *        ranked last and only appear if there are fewer than topk valid IDs.
     * @return result is valid distance of input ids. If topk == -1, Dim() is count and the
    *         distance buffer contains count entries. If topk is positive, Dim() is
     *         min(topk, count), IDs are returned, and the distance/ID buffers contain Dim()
     *         entries. Entries for missing or removed IDs have a quiet-NaN distance, and the
     *         result's GetValids() flags every entry: with topk == -1 it has count entries
     *         aligned with the input IDs; with a positive topk it has Dim() entries aligned
     *         with the output order. Validity means the label existed at lookup time. GetValids()
     *         is nullptr when count is 0.
     */
    [[deprecated("use CalcDistancesById instead")]] [[nodiscard]] tl::expected<DatasetPtr, Error>
    CalDistanceById(const float* query,
                    const int64_t* ids,
                    int64_t count,
                    bool calculate_precise_distance = true,
                    int64_t topk = -1) const {
        return this->CalcDistancesById(query, ids, count, calculate_precise_distance, topk);
    }

    /**
     * @brief Calculate distances between query(queries) and vectors of given IDs for batch.
     *
     * Suitable for Dataset-backed batch query formats. Sparse vector indexes
     * (SINDI, SINDI_V2) use GetSparseVectors(). Dense vector indexes that advertise
     * SUPPORT_BATCH_CALC_DISTANCE_BY_ID can use Float32Vectors() through the
     * forwarding alias to CalcDistancesById(DatasetPtr).
     *
     * When the query DatasetPtr contains multiple vectors (NumElements > 1),
     * this method computes distances for each query against its own row of IDs.
     * Callers should check SUPPORT_BATCH_CALC_DISTANCE_BY_ID before relying on
     * multi-query behavior; unsupported indexes return an error. Both the input
     * IDs and result distances use row-major layout with count IDs per query:
     * ids[i * count + j] is the j-th ID for query i, and distances[i * count + j]
     * is the distance from query i to that ID. Missing or removed IDs yield a quiet-NaN
     * distance and a false flag in GetValids().
     *
     * @param query is the embedding of query(queries) (sparse or dense via DatasetPtr).
     *        When NumElements() > 1, each element is a separate query.
     * @param ids is the unique identifier matrix of vectors to be calculated. For
     *        multiple queries, it must contain NumElements() * count IDs in row-major layout.
     * @param count is the count of ids per query
     * @param calculate_precise_distance If true, the function will attempt to use
     *        high-precision vectors (e.g., full-precision float32) for distance
     *        computation, even if it requires loading data from disk, which may
     *        incur I/O overhead. If false, the implementation may use quantized
     *        or approximate representations for faster computation.
     * @param topk If -1 (default), returns all count distances per query without IDs
     *        and without sorting. If positive, returns the top-k smallest distances
     *        per query in ascending order along with matching IDs. The result Dim is
     *        min(topk, count). Invalid IDs (missing labels) are ranked last per query
     *        row and only appear if there are fewer than topk valid IDs in that row.
     * @return result distances. Use result->GetDim() as the row stride. When topk == -1,
     *         Dim() is count and the distance buffer contains NumElements() * count entries.
     *         When topk is positive, Dim() is min(topk, count), IDs are returned, and the
     *         distance/ID buffers contain NumElements() * Dim() entries in row-major layout.
     *         Entries for missing or removed IDs have a quiet-NaN distance. GetValids() flags
     *         every distance entry (NumElements() * Dim() flags, aligned with the distance
     *         buffer, so with topk it follows the output order). Validity means the label
     *         existed at lookup time. GetValids() is nullptr when count is 0.
     */
    [[deprecated("use CalcDistancesById instead")]] [[nodiscard]] tl::expected<DatasetPtr, Error>
    CalDistanceById(const DatasetPtr& query,
                    const int64_t* ids,
                    int64_t count,
                    bool calculate_precise_distance = true,
                    int64_t topk = -1) const {
        return this->CalcDistancesById(query, ids, count, calculate_precise_distance, topk);
    }

    /**
     * @brief Calculate the maximum and minimum labels.
     *
     * @param min_id The minimum id returned
     * @param max_id The maximum id returned
     */
    [[nodiscard]] virtual tl::expected<std::pair<int64_t, int64_t>, Error>
    GetMinAndMaxId() const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support get Min and Max id"));
    }

    /**
     * @brief Retrieve additional data associated with vectors identified by given IDs.
     *
     * This method fetches non-vector metadata stored alongside the vectors in the index
     * (e.g., timestamps, labels, or application-specific fields).
     * The format and content of the extra data depend on how they were stored during index creation.
     *
     * @param ids Array of vector IDs for which extra information is requested.
     * @param count Number of IDs in the 'ids' array.
     * @param extra_infos A char* pointer to the retrieved extra data if successful
     * (format is implementation-specific). Returns an error object
     * if any retrieval failure occurs (e.g., invalid ID, out of memory).
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index implementation does not support this operation
     * (default behavior for base class).
     */
    virtual tl::expected<void, Error>
    GetExtraInfoByIds(const int64_t* ids, int64_t count, char* extra_infos) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support GetExtraInfoByIds"));
    }

    /**
     * @brief Retrieve raw vector data associated with given IDs.
     *
     * This method fetches the actual vector data stored in the index for specified IDs.
     * The returned dataset typically contains the original vector values in a format
     * compatible with the index implementation (e.g., float arrays or binary embeddings).
     * This is useful for operations requiring direct access to vector contents,
     * such as retraining models or data migration.
     *
     * @param ids Array of vector IDs for which raw data is requested.
     * @param count Number of IDs in the 'ids' array.
     * @param specified_allocator Optional Allocator for memory management (default is nullptr).
     * @return tl::expected<DatasetPtr, Error>
     *         - On success: A DatasetPtr containing the raw vector data
     *           (format depends on implementation, but typically includes vector arrays).
     *         - On failure: An error object (e.g., invalid ID, out of memory).
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index implementation does not support this operation
     *            (default behavior for base class).
     *
     * @note The returned vectors are guaranteed to have a distance **close to 0** (e.g., Euclidean
     * distance) compared to the original vectors stored in the index. However, **exact equality is
     * not guaranteed** due to potential implementation-specific factors such as:
     *       - Floating-point precision limitations (e.g., 32-bit vs. 64-bit storage).
     *       - Quantization or compression techniques used by the index (e.g., product quantization
     *       for approximate nearest neighbors).
     *       - Internal transformations (e.g., normalization, dimensionality reduction).
     * Users should not assume bitwise identicality between the returned vectors and the originally
     * inserted ones, even if the IDs match.
     */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    GetRawVectorByIds(const int64_t* ids,
                      int64_t count,
                      Allocator* specified_allocator = nullptr) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support GetRawVectorByIds"));
    }

    /**
     * @brief Retrieve selected data associated with vectors identified by given IDs.
     *
     * This method fetches data stored with the vectors in the index
     * (e.g., attributes, labels, or extra infos).
     *
     * @param ids Array of vector IDs for which extra information is requested.
     * @param count Number of IDs in the 'ids' array.
     * @param selected_data_flag selected data flag, set with DATA_FLAG_*
     * @return tl::expected<DatasetPtr, Error>
     *         - On success: A DatasetPtr containing the selected supported fields
     *         - On failure: An error object (e.g., invalid ID, out of memory).
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index implementation does not support this operation
     *            (default behavior for base class).
     */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    GetDataByIdsWithFlag(const int64_t* ids, int64_t count, uint64_t selected_data_flag) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support GetDataByIdsWithFlag"));
    }

    /*
     * @brief Retrieve all detail information associated with the index.
     *
     * This method fetches all detail information stored with the index for following get detail datas by name
     * @see IndexDetailInfo
     *
     * @return tl::expected<std::vector<IndexDetailInfo>, Error>
     *         - On success: A vector of IndexDetailInfo structs containing the detail information.
     *         - On failure: An error object (e.g., out of memory).
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index implementation does not support this operation
     *            (default behavior for base class).
     */
    [[nodiscard]] virtual tl::expected<std::vector<IndexDetailInfo>, Error>
    GetIndexDetailInfos() const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support GetIndexDetailInfos"));
    }

    /*
     * @brief Retrieve one detail data associated with the index.
     *
     * @param name The detail information name to retrieve.
     * @param info The detail information struct to retrieve, as return value.
     * @return tl::expected<DetailDataPtr, Error>
     *         - On success: A DetailDataPtr containing the detail data.
     *         - On failure: An error object (e.g., no such detail information name).
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index implementation does not support this operation
     *            (default behavior for base class).
     */
    virtual tl::expected<DetailDataPtr, Error>
    GetDetailDataByName(const std::string& name, IndexDetailInfo& info) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support GetDetailDataByName"));
    }

    /**
     * @brief Retrieve the default data fields associated with vectors identified by given IDs.
     *
     * This method fetches data stored with the vectors in the index
     * (e.g., attributes, labels, or extra infos).
     *
     * @param ids Array of vector IDs for which extra information is requested.
     * @param count Number of IDs in the 'ids' array.
     * @return tl::expected<DatasetPtr, Error>
     *         - On success: A DatasetPtr containing the implementation's default fields
     *         - On failure: An error object (e.g., invalid ID, out of memory).
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index implementation does not support this operation
     *            (default behavior for base class).
     * @note Optional fields may require explicit selection through GetDataByIdsWithFlag.
     */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    GetDataByIds(const int64_t* ids, int64_t count) const {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support GetDataByIds"));
    }

    /**
     * @brief Checks if the specified feature is supported by the index.
     *
     * This method checks whether the given `feature` is supported by the index.
     * @see IndexFeature
     *
     * @param feature The feature to check for support.
     * @return bool Returns true if the feature is supported, false otherwise.
     */
    [[nodiscard]] virtual bool
    CheckFeature(IndexFeature feature) const {
        return false;
    }

    /**
     * @brief Merges multiple graph indexes with ID mapping into the current index
     *
     * Processes MergeUnit entries to incorporate sub-indexes into this index. For each element:
     * - id_map_func determines which IDs from the sub-index are retained
     * - Specifies the ID remapping into the destination index space
     *
     * Merge requires exclusive ownership of the destination index: do not call Add,
     * Remove, or another Merge concurrently with this operation. A mapping callback
     * can inspect destination labels before each row is published, and other index
     * components besides the label table are also updated during the merge.
     *
     * @param merge_units Vector containing:
     *   - index: Source sub-index to merge from
     *   - id_map_func: Filter+remap function that for each source ID (int64_t) returns:
     *     * bool: true if the ID should be included in the merge
     *     * int64_t: Target ID in destination index (only valid when bool is true)
     */
    virtual tl::expected<void, Error>
    Merge(const std::vector<MergeUnit>& merge_units) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support merge"));
    }

    /**
     * @brief Clones the index.
     *
     * Creates a new index that is a deep copy of the current index.
     *
     * @return IndexPtr A pointer to the cloned index.
     */
    [[nodiscard]] virtual tl::expected<IndexPtr, Error>
    Clone(const std::shared_ptr<Allocator>& allocator = nullptr) const {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support Clone"));
    }

    /**
     * @brief Export the index's model as an empty index.
     * 
     * @return IndexPtr A pointer to the exported model index.
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index does not support exporting the model.
     */
    [[nodiscard]] virtual tl::expected<IndexPtr, Error>
    ExportModel() const {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support ExportModel"));
    }

    /**
     * @brief Export the index's IDs as a dataset.
     * 
     * @return DatasetPtr A pointer to the exported IDs dataset.
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index does not support exporting the IDs.
     */
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    ExportIDs() const {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support ExportIDs"));
    }

    /**
     * @brief set the index to immutable state.
     * After setting this state, no further modifications are supported, such as no additions or deletions 
     *
     * @note The default base-class implementation returns tl::unexpected(ErrorType::UNSUPPORTED_INDEX_OPERATION) If the index does not support to set immutable
     */
    virtual tl::expected<void, Error>
    SetImmutable() {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support SetImmutable"));
    }

    /**
     * @brief Return the attribute schema used by this index.
     * @return nullptr when attribute filtering is not configured.
     */
    [[nodiscard]] virtual const AttrTypeSchema*
    GetAttrTypeSchema() const {
        return nullptr;
    }

public:
    // [serialize/deserialize with binaryset]

    /**
      * @brief Serialize index to a set of byte array
      *
      * @return binaryset contains all parts of the index
      */
    [[nodiscard]] virtual tl::expected<BinarySet, Error>
    Serialize() const = 0;

    /**
      * @brief Serialize index by write function
      *
      * @param write_func is a function to write serialized index
      */
    [[nodiscard]] virtual tl::expected<void, Error>
    Serialize(WriteFuncType write_func) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support Serialize with write function"));
    }

    /**
      * @brief Deserialize index from a set of byte array. Causing exception if this index is not empty
      *
      * @param binaryset contains all parts of the index
      */
    virtual tl::expected<void, Error>
    Deserialize(const BinarySet& binary_set) = 0;

    /**
      * @brief Deserialize index from a set of reader array. Causing exception if this index is not empty
      *
      * @param reader contains all parts of the index
      */
    virtual tl::expected<void, Error>
    Deserialize(const ReaderSet& reader_set) = 0;

public:
    // [serialize/deserialize with file stream]

    /**
      * @brief Serialize index to a file stream
      *
      * @param out_stream is a already opened file stream for outputing the serialized index
      */
    virtual tl::expected<void, Error>
    Serialize(std::ostream& out_stream) {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support serialize to a file stream"));
    }

    /**
      * @brief Serialize index through the given writer in the chunked format.
      *
      * The io data of large components is split into independently
      * decompressible frames of chunk_size logical bytes, and the physical
      * layout of every component is recorded in the index footer. Whether
      * the frames are compressed is decided solely by the injected writer;
      * with a plain writer the body bytes are written verbatim.
      *
      * @param writer is the byte sink (optionally compressing) for the serialized index
      * @param chunk_size is the logical granularity of one compressed frame in bytes
      */
    virtual tl::expected<void, Error>
    Serialize(SerializeWriter& writer, uint64_t chunk_size = DEFAULT_SERIALIZE_CHUNK_SIZE) {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support chunked serialize"));
    }

    /**
      * @brief Serialize the full index to the header-first streaming format.
      *
      * The stream starts with the VSAG streaming magic/version header, followed by metadata and
      * TLV body blocks, and ends with a SECTION_END block. Use DeserializeStreaming or Load to
      * read this format.
      */
    virtual tl::expected<void, Error>
    SerializeStreaming(std::ostream& out_stream) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support streaming serialize"));
    }

    /**
      * @brief Deserialize index from a file stream
      * 
      * @param in_stream is a already opened file stream contains serialized index
      * @param length is the length of serialized index(may differ from the actual file size
      *   if there is additional content in the file)
      */
    virtual tl::expected<void, Error>
    Deserialize(std::istream& in_stream) {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support deserialize from a file stream"));
    }

    /**
      * @brief Deserialize index in parallel from a positioned reader.
      *
      * The reader provides positioned reads (and decompression for
      * compressed frames) over an index file written in the chunked format;
      * the physical layout is taken from the index footer. Uncompressed
      * files without a recorded layout are probed and loaded in parallel
      * as well. The chunk granularity is decided at serialization time.
      *
      * Concurrency is driven by the thread pool bound to the Engine at
      * creation time (see Resource); when the Engine has no thread pool
      * bound, the implementation falls back to an internal default pool.
      *
      * Note: the index allocator is invoked concurrently by the worker
      * threads, so a custom allocator must be thread-safe.
      *
      * @param reader is the positioned-read (optionally decompressing) data source
      */
    virtual tl::expected<void, Error>
    ParallelDeserialize(DeserializeReader& reader) {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support parallel deserialization"));
    }

    /**
      * @brief Restore the full in-memory index from the streaming format.
      *
      * The target index must be empty and compatible with the serialized build parameters. This
      * API does not accept loading policy options; use Load for policy-based placement.
      */
    virtual tl::expected<void, Error>
    DeserializeStreaming(std::istream& in_stream) {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support streaming deserialize"));
    }

    /**
      * @brief Load an index from the streaming format using a loading policy.
      *
      * This static API reads the serialized metadata, creates the matching index internally, and
      * then loads the index body according to the loading policy. The parameters object can be
      * constructed from a JSON string, and can also carry Reader objects for reader_io-backed
      * blocks. Policy keys are index-specific; supported keys include IO-related keys from
      * CreateIndex, such as base_io_type, precise_io_type, raw_vector_io_type and their file path
      * counterparts. Invalid parameter JSON or values return INVALID_ARGUMENT; unsupported loading
      * policies return UNSUPPORTED_INDEX_OPERATION.
      */
    static tl::expected<StreamingIndexMetadata, Error>
    GetStreamingMetadata(std::istream& in_stream);

    static tl::expected<IndexPtr, Error>
    Load(std::istream& in_stream,
         const LoadParameters& parameters = LoadParameters(),
         Allocator* allocator = nullptr);

public:
    // [statstics methods]

    /**
      * @brief Return the number of elements in the index
      *
      * @return number of elements in the index.
      */
    [[nodiscard]] virtual int64_t
    GetNumElements() const = 0;

    /**
      * @brief Return the number of removed elements in the index
      *
      * @return number of removed elements in the index.
      */
    [[nodiscard]] virtual int64_t
    GetNumberRemoved() const {
        throw std::runtime_error("Index does not support GetNumberRemoved");
    }

    /**
      * @brief Return the memory occupied by the index
      *
      * @return number of bytes occupied by the index.
      */
    [[nodiscard]] virtual uint64_t
    GetMemoryUsage() const = 0;

    /**
      * @brief Return the memory usage of every component in the index
      *
      * @return a map from component name to memory usage in bytes
      */
    [[nodiscard]] virtual std::unordered_map<std::string, uint64_t>
    GetMemoryUsageDetail() const {
        throw std::runtime_error("Index does not support GetMemoryUsageDetail");
    }

    /**
      * @brief estimate the memory used by the index with given element counts
      *
      * @param num_elements
      * @return number of bytes estimate used.
      */
    [[nodiscard]] virtual uint64_t
    EstimateMemory(uint64_t num_elements) const {
        throw std::runtime_error("Index does not support estimate the memory by element counts");
    }

    /**
      * @brief Return the estimated memory required during building
      *
      * @param num_elements denotes the amount of data used to build the index.
      * @return estimated memory required during building.
      */
    [[nodiscard]] virtual uint64_t
    EstimateBuildMemory(uint64_t num_elements) const {
        throw std::runtime_error("Index does not support EstimateBuildMemory");
    }

    /**
      * @brief Get the statstics from index
      *
      * @return a json string contains runtime statstics of the index.
      */
    [[nodiscard]] virtual std::string
    GetStats() const {
        throw std::runtime_error("Index does not support GetStats");
    }

    /**
      * @brief Perform analysis on the index using a search request.
      *
      *
      * @param request The search request to use for index analysis.
      * @return A JSON-formatted string containing the index analysis result
      */
    virtual std::string
    AnalyzeIndexBySearch(const SearchRequest& request) {
        throw std::runtime_error("Index does not support analyze index by search");
    }

    /**
      * @brief Check if a specific ID exists in the index.
      *
      * @param id The ID to check for existence in the index.
      * @return True if the ID exists, otherwise false.
      * @throws std::runtime_error if the index does not support checking ID existence.
      */
    [[nodiscard]] virtual bool
    CheckIdExist(int64_t id) const {
        throw std::runtime_error("Index does not support check id exist");
    }

    /**
     * @brief Export the index's build-time cache (e.g. graph neighbors keyed by
     * source id) into the given stream so it can be reused to accelerate a
     * later Build().
     *
     * @param out_stream Destination stream to write the cache blob into.
     * @return tl::expected<void, Error>; an Error is returned if the index
     * does not support exporting a build cache or the export fails.
     */
    virtual tl::expected<void, Error>
    ExportCache(std::ostream& out_stream) const {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support ExportCache"));
    }

    /**
     * @brief Import a previously exported build-time cache. Once imported, the
     * next Build() call will use the cache to accelerate construction.
     *
     * @param in_stream Source stream containing a blob produced by ExportCache.
     * @return tl::expected<void, Error>; an Error is returned if the index
     * does not support importing a build cache or the import fails.
     */
    virtual tl::expected<void, Error>
    ImportCache(std::istream& in_stream) {
        return tl::unexpected(
            Error(ErrorType::UNSUPPORTED_INDEX_OPERATION, "Index does not support ImportCache"));
    }

    /**
     * @brief Rebuild per-bucket graphs for IVF indices after Add operations.
     *
     * When an IVF index is configured with graph_build_threshold > 0, large buckets
     * get internal graphs for faster search. After Add() operations, these graphs
     * become stale. This method explicitly rebuilds them using bucket-internal
     * distance computation (no external dataset needed).
     *
     * Requirements:
     * - Index must be IVF with graph_build_threshold > 0
     * - Not safe for concurrent use with Add/Remove/Build/Serialize
     *
     * @return tl::expected<void, Error>; an Error is returned if the index does not
     * support this operation or if graph_build_threshold was not configured.
     */
    virtual tl::expected<void, Error>
    RebuildIVFBucketGraphs() {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support RebuildIVFBucketGraphs"));
    }

public:
    virtual ~Index() = default;

    // Canonical virtual batch distance-by-ID. Index implementations override this
    // in InnerIndexInterface; the deprecated CalDistanceById alias forwards here.
    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    CalcDistancesById(const float* query,
                      const int64_t* ids,
                      int64_t count,
                      bool calculate_precise_distance = true,
                      int64_t topk = -1) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support CalcDistancesById"));
    }

    [[nodiscard]] virtual tl::expected<DatasetPtr, Error>
    CalcDistancesById(const DatasetPtr& query,
                      const int64_t* ids,
                      int64_t count,
                      bool calculate_precise_distance = true,
                      int64_t topk = -1) const {
        return tl::unexpected(Error(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "Index does not support CalcDistancesById"));
    }
};

}  // namespace vsag
