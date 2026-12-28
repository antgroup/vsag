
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

#include <chrono>
#include <mutex>
#include <optional>
#include <string>

#include "algorithm/inner_index_interface.h"
#include "algorithm/sindi/term_id_mapper.h"
#include "algorithm/sindi_metadata_filter.h"
#include "datacell/flatten_interface.h"
#include "datacell/immutable_sindi_term_datacell.h"
#include "datacell/mutable_sindi_term_datacell.h"
#include "vsag/allocator.h"

namespace vsag {

class ReasoningContext;
class SindiSlots;
struct SindiParallelState;

/**
 * @brief SINDI: Sparse INverted Index with windowed term lists.
 *
 * SINDI is designed for high-dimensional sparse vectors (e.g. learned sparse
 * representations such as SPLADE).  The index partitions the internal-id
 * space into fixed-size windows; each window maintains per-term inverted
 * lists so that a query only touches the windows that overlap the query's
 * non-zero dimensions.
 *
 * Optional features:
 *  - Quantization: compress stored term values.
 *  - Reranking: use an embedded sparse-vector data cell for precise re-scoring.
 *  - Term-id remapping: remap external dim-ids to a dense [0,N) range to
 *    save memory when the vocabulary is sparse.
 *
 * Fork() is intentionally unsupported (returns nullptr) because the window
 * layout depends on the insertion order and cannot be trivially cloned.
 */
class SINDI : public InnerIndexInterface {
public:
    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& external_param,
                                 const IndexCommonParam& common_param);

    friend class SINDIAnalyzer;

    explicit SINDI(const SINDIParameterPtr& param, const IndexCommonParam& common_param);

    SINDI(const ParamPtr& param, const IndexCommonParam& common_param)
        : SINDI(std::dynamic_pointer_cast<SINDIParameter>(param), common_param) {};

    ~SINDI() override = default;

    std::string
    GetName() const override {
        return "sindi";
    }

    void
    InitFeatures() override;

    std::unordered_map<std::string, uint64_t>
    GetMemoryUsageDetail() const override;

    std::string
    GetStats() const override;

    [[nodiscard]] AnalyzerBasePtr
    CreateAnalyzer(const AnalyzerParam& param) const override;

    std::string
    AnalyzeIndexBySearch(const SearchRequest& request) override;

    std::vector<int64_t>
    Add(const DatasetPtr& base) override;

    std::vector<int64_t>
    Build(const DatasetPtr& base) override;

    bool
    UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update = false) override;

    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const override;

    DatasetPtr
    KnnSearch(const vsag::DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const vsag::FilterPtr& filter,
              vsag::Allocator* allocator) const override;

    DatasetPtr
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const FilterPtr& filter,
                int64_t limited_size = -1) const override;

    DatasetPtr
    SearchWithRequest(const SearchRequest& request) const override;

    InnerIndexPtr
    Fork(const IndexCommonParam& param) override {
        return nullptr;
    };

    BinarySet
    Serialize() const override;

    void
    SerializeStreaming(std::ostream& out_stream) const override;

    DatasetPtr
    GetVectorByIds(const int64_t* ids, int64_t count, Allocator* allocator) const override;

    bool
    CheckIdExist(int64_t id) const override;

    DatasetPtr
    ExportIDs() const override;

    bool
    UpdateId(int64_t old_id, int64_t new_id) override;

    uint64_t
    GetMemoryUsage() const override;

    void
    Serialize(StreamWriter& writer) const override;

    void
    Deserialize(StreamReader& reader) override;

    void
    GetSparseVectorByInnerId(InnerIdType inner_id,
                             SparseVector* data,
                             Allocator* specified_allocator) const override;

    IndexType
    GetIndexType() const override {
        return IndexType::SINDI;
    }

    int64_t
    GetNumElements() const override {
        if (slots_) {
            return live_count_.load();
        }
        auto total = cur_element_count_.load();
        auto deleted = delete_count_.load();
        return total > deleted ? total - deleted : 0;
    }

    int64_t
    GetNumberRemoved() const override {
        return delete_count_.load();
    }

    uint32_t
    Remove(const std::vector<int64_t>& ids, RemoveMode mode) override;

    [[nodiscard]] uint64_t
    EstimateMemory(uint64_t num_elements) const override;

    float
    CalcDistanceById(const DatasetPtr& vector,
                     int64_t id,
                     bool calculate_precise_distance = true) const override;

    DatasetPtr
    CalcDistancesById(const DatasetPtr& query,
                      const int64_t* ids,
                      int64_t count,
                      bool calculate_precise_distance = true,
                      int64_t topk = -1) const override;

    std::pair<int64_t, int64_t>
    GetMinAndMaxId() const override;

    void
    SetImmutable() override;

private:
    DatasetPtr
    knn_search_impl(const DatasetPtr& query,
                    int64_t k,
                    const std::string& parameters,
                    const FilterPtr& filter,
                    Allocator* allocator,
                    std::chrono::steady_clock::time_point entered) const;

    static constexpr float K_TERM_LISTS_HEAP_INSERT_PRUNE_THRESHOLD = 0.1F;

    /**
     * @brief Core search implementation shared by KnnSearch / RangeSearch.
     *
     * @tparam mode   KNN_SEARCH or RANGE_SEARCH.
     * @param computer  evaluates partial IP contributions per window.
     * @param inner_param  top-k / radius / ef parameters.
     * @param allocator  scratch allocator for the result heap.
     * @param use_term_lists_heap_insert  when true, accumulate candidates via
     *                                    per-term heap insertion (faster for
     *                                    very sparse queries).
     * @param original_query  non-null only when reranking is needed.
     */
    template <InnerSearchMode mode>
    DatasetPtr
    search_impl(const SparseTermComputerPtr& computer,
                const InnerSearchParam& inner_param,
                Allocator* allocator,
                bool use_term_lists_heap_insert,
                const SparseVector* original_query = nullptr,
                ReasoningContext* reasoning_ctx = nullptr,
                SearchStatistics* statistics = nullptr,
                const uint64_t* filter_callback_remaining = nullptr,
                const SindiMetadataSearchRoute& metadata_route = {},
                SindiParallelState* parallel = nullptr,
                bool use_maxscore = false) const;

    bool
    UseTermListsHeapInsert(const SINDISearchParameter& search_param,
                           const std::optional<float>& distance_threshold = std::nullopt) const;

#ifdef VSAG_SINDI_TEST_ACCESS
    friend class SINDITestAccess;
#endif

    /**
     * @brief Derive the [min_window_id, max_window_id] range that could
     *        contain vectors passing @p filter.
     */
    std::pair<int64_t, int64_t>
    get_min_max_window_id(const FilterPtr& filter) const;

    MetadataPtr
    collect_streaming_header() const override;

    void
    serialize_streaming_body(StreamWriter& writer) const override;

    void
    deserialize_streaming_body(StreamReader& reader, const MetadataPtr& metadata) override;

    void
    load_streaming_body(StreamReader& reader,
                        const MetadataPtr& metadata,
                        const LoadParameters& parameters) override;

    void
    read_streaming_body(StreamReader& reader, const MetadataPtr& metadata);

    void
    serialize_windows(StreamWriter& writer) const;

    void
    deserialize_windows(StreamReader& reader_ref, bool postings_sorted);

    void
    trim_deserialized_trailing_windows();

    void
    deserialize_immutable_window(StreamReader& reader_ref,
                                 ImmutableSINDIWindow& window,
                                 bool postings_sorted = false) const;

    void
    serialize_immutable_window(StreamWriter& writer, const ImmutableSINDIWindow& window) const;

    std::vector<int64_t>
    add(const DatasetPtr& base, bool sort_affected_windows);

    std::vector<int64_t>
    build_immutable(const DatasetPtr& base);

    void
    AttachReasoningReport(const DatasetPtr& dataset_results, ReasoningContext* reasoning_ctx) const;

    SparseVector
    sort_and_prune_sparse_vector_for_build(const SparseVector& input,
                                           Vector<std::pair<uint32_t, float>>& sorted_terms,
                                           Vector<uint32_t>& pruned_ids,
                                           Vector<float>& pruned_vals) const;

    void
    init_quantization_params_from_vectors(const DatasetPtr& base);

    /// Recalculate and cache the memory-usage counter.
    void
    cal_memory_usage();

    /**
     * @brief Compact a sparse vector's dim-ids into the remapped space
     *        during Build.  Uses @p tmp_ids as scratch buffer.
     */
    SparseVector
    remap_sparse_vector_for_build(const SparseVector& input, Vector<uint32_t>& tmp_ids);

    /**
     * @brief Map a query's dim-ids into the remapped space.
     *
     * Unlike the Build variant this does not mutate the index and uses
     * @p tmp_ids / @p tmp_vals as scratch buffers.
     */
    SparseVector
    remap_sparse_vector_for_query(const SparseVector& input,
                                  Vector<uint32_t>& tmp_ids,
                                  Vector<float>& tmp_vals) const;

private:
    // Pin slot identity across multi-step base-class operations (including the two
    // passes of BinarySet serialization). Writers acquire this before global_mutex_.
    mutable std::shared_mutex slot_mutex_;
    std::shared_ptr<SindiSlots> slots_;
    std::atomic<int64_t> live_count_{0};

    std::vector<int64_t>
    add_slots(const DatasetPtr& base, bool build);

    uint32_t
    remove_slots(const std::vector<int64_t>& labels);

    void
    serialize_labels(StreamWriter& writer) const;

    void
    deserialize_labels(StreamReader& reader);

    void
    validate_slots();

    void
    load_slots(StreamReader& reader, const MetadataPtr& metadata);

    void
    deserialize_in_place(StreamReader& reader);

    void
    read_streaming_in_place(StreamReader& reader, const MetadataPtr& metadata);

    FilterPtr
    slot_filter(const FilterPtr& user_filter) const;

    void
    query_rerank(float* results,
                 const ComputerInterfacePtr& computer,
                 const InnerIdType* ids,
                 InnerIdType count,
                 QueryContext* ctx = nullptr) const;

    void
    read_rerank(InnerIdType id, SparseVector* data, Allocator* allocator) const;

    mutable std::shared_mutex global_mutex_;  // protects structural mutations

    uint32_t term_id_limit_{0};  // max number of distinct terms per window
    uint32_t window_size_{0};    // number of vectors per window

    // Active search backend; aliases either the mutable or immutable concrete DataCell below.
    SindiSearchTermDataCellPtr term_datacell_{nullptr};
    MutableSindiTermDataCellPtr mutable_term_datacell_{nullptr};

    std::atomic<int64_t> cur_element_count_{0};  // total inserted vectors
    std::atomic<int64_t> delete_count_{0};       // soft-deleted vectors

    bool use_reorder_{false};  // enable reranking stage

    float build_term_prune_ratio_{0};
    uint64_t build_term_retain_threshold_{0};

    float doc_prune_ratio_{0};  // ratio of docs pruned during build

    FlattenInterfacePtr rerank_flat_{nullptr};  // re-rank datacell

    SparseValueQuantizationType sparse_value_quant_type_{SparseValueQuantizationType::FP32};

    std::string rerank_type_{"fp32"};
    uint32_t dmq_shared_codebook_threshold_{DEFAULT_SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD};
    SindiMetadataFilter metadata_filter_;

    bool deserialize_without_footer_{false};  // backward-compat: old format lacks footer
    bool deserialize_without_buffer_{false};  // backward-compat: old format lacks buffer

    std::shared_ptr<QuantizationParams> quantization_params_;
    uint32_t avg_doc_term_length_{100};  // average non-zero terms per doc (estimation)

    bool remap_term_ids_{false};                             // enable dense dim-id remapping
    std::shared_ptr<TermIdMapper> term_id_mapper_{nullptr};  // maps external->internal ids

    bool immutable_enabled_{false};
    bool immutable_build_started_{false};
    ImmutableSindiTermDataCellPtr immutable_term_datacell_{nullptr};
};

}  // namespace vsag
