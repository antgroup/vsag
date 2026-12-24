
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

#include <atomic>
#include <mutex>
#include <shared_mutex>

#include "algorithm/inner_index_interface.h"
#include "algorithm/sindi/term_id_mapper.h"
#include "algorithm/sindi_metadata_filter.h"
#include "algorithm/sindi_v2/sindi_v2_parallel_search.h"
#include "algorithm/sindi_v2/sindi_v2_parameter.h"
#include "datacell/disk_sindi_term_datacell.h"
#include "datacell/flatten_interface.h"
#include "datacell/immutable_sindi_term_datacell.h"
#include "datacell/mutable_sindi_term_datacell.h"
#include "index_common_param.h"
#include "vsag/allocator.h"

namespace vsag {

class SINDIV2 : public InnerIndexInterface {
public:
    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& external_param,
                                 const IndexCommonParam& common_param);

    /// Gives the parameters an in-memory extra-info block when the index stores extra info and
    /// none is configured. Both the factory and the streaming load path call it.
    static void
    ApplyDefaultExtraInfoParam(const SINDIV2ParameterPtr& param,
                               const IndexCommonParam& common_param);

    explicit SINDIV2(const SINDIV2ParameterPtr& param, const IndexCommonParam& common_param);

    SINDIV2(const ParamPtr& param, const IndexCommonParam& common_param)
        : SINDIV2(std::dynamic_pointer_cast<SINDIV2Parameter>(param), common_param) {};

    ~SINDIV2() override = default;

    std::string
    GetName() const override {
        return "sindi_v2";
    }

    friend class SINDIAnalyzer;
    friend class SINDI;
#ifdef VSAG_SINDI_TEST_ACCESS
    friend class SINDITestAccess;
#endif

    AnalyzerBasePtr
    CreateAnalyzer(const AnalyzerParam& param) const override;

    std::string
    AnalyzeIndexBySearch(const SearchRequest& request) override;

    void
    InitFeatures() override;

    std::unordered_map<std::string, uint64_t>
    GetMemoryUsageDetail() const override;

    std::string
    GetStats() const override;

    std::vector<int64_t>
    Add(const DatasetPtr& base) override;

    std::vector<int64_t>
    Build(const DatasetPtr& base) override;

    bool
    UpdateId(int64_t old_id, int64_t new_id) override;

    uint32_t
    Remove(const std::vector<int64_t>& ids, RemoveMode mode) override;

    DatasetPtr
    ExportIDs() const override;

    bool
    UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update = false) override;

    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const override;

    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter,
              Allocator* allocator) const override;

    DatasetPtr
    SearchWithRequest(const SearchRequest& request) const override;

    DatasetPtr
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const FilterPtr& filter,
                int64_t limited_size = -1) const override;

    BinarySet
    Serialize() const override;

    void
    SerializeStreaming(std::ostream& out_stream) const override;

    void
    Deserialize(const ReaderSet& readers) override;

    void
    Serialize(StreamWriter& writer) const override;

    void
    Deserialize(const BinarySet& binary_set) override;

    void
    Deserialize(std::istream& in_stream) override;

    void
    Deserialize(StreamReader& reader) override;

    void
    GetSparseVectorByInnerId(InnerIdType inner_id,
                             SparseVector* data,
                             Allocator* specified_allocator) const override;

    IndexType
    GetIndexType() const override {
        return IndexType::SINDI_V2;
    }

    int64_t
    GetNumElements() const override {
        const auto deleted = delete_count_.load();
        return cur_element_count_.load() - deleted;
    }

    int64_t
    GetNumberRemoved() const override {
        return delete_count_.load();
    }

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

    void
    SetIO(const std::shared_ptr<Reader> reader) override;

    InnerIndexPtr
    Clone(const IndexCommonParam& param) override;

private:
    static constexpr float K_TERM_LISTS_HEAP_INSERT_PRUNE_THRESHOLD = 0.1F;

#ifdef VSAG_SINDI_V2_TEST_ACCESS
    friend class SINDIV2TestAccess;
#endif

    template <InnerSearchMode mode>
    DatasetPtr
    search_impl(const SparseTermComputerPtr& computer,
                const InnerSearchParam& inner_param,
                Allocator* allocator,
                bool use_term_lists_heap_insert,
                SindiQueryContext& query_context,
                SindiV2SearchProfile& profile,
                const SparseVector* original_query = nullptr,
                SearchStatistics* statistics = nullptr,
                const uint64_t* filter_callback_remaining = nullptr,
                const SindiMetadataSearchRoute& metadata_route = {},
                ReasoningContext* reasoning_ctx = nullptr,
                SindiParallelState* parallel = nullptr,
                bool use_maxscore = false) const;

    DatasetPtr
    knn_search(const DatasetPtr& query,
               int64_t k,
               const std::string& parameters,
               const FilterPtr& filter,
               Allocator* allocator,
               SindiV2SearchProfile::Clock::time_point entry_time) const;

    bool
    UseTermListsHeapInsert(const SINDIV2SearchParameter& search_param,
                           const std::optional<float>& threshold = std::nullopt) const;

    void
    AttachReasoningReport(const DatasetPtr& dataset_results, ReasoningContext* reasoning_ctx) const;

    /**
     * Validates the incoming request and derives the flags the search path relies on.
     *
     * Split out of SearchWithRequest so that the argument checks live in a small
     * translation-unit-local function; keeping them inline made the enclosing
     * function large enough that clang-tidy's path-sensitive
     * bugprone-unchecked-optional-access analysis did not terminate in CI.
     */
    static void
    ValidateSearchRequest(const SearchRequest& request, bool is_range);

    /**
     * Builds the reasoning context for a request carrying expected labels and
     * resolves those labels to inner ids, recording the true distances when a
     * rerank path is available.
     */
    std::shared_ptr<ReasoningContext>
    PrepareReasoningContext(const SearchRequest& request,
                            const SparseVector& sparse_query,
                            Allocator* search_allocator,
                            bool is_range,
                            bool filter_enabled) const;

    /**
     * Classifies the query against the metadata filter and installs the filter
     * on the inner search parameters. Returns false when the metadata route is
     * empty, in which case no search should be executed.
     */
    bool
    ResolveSearchRoute(const SearchRequest& request,
                       bool filter_enabled,
                       SindiMetadataSearchRoute& metadata_route,
                       InnerSearchParam& inner_param) const;

    std::pair<int64_t, int64_t>
    get_min_max_window_id(const FilterPtr& filter) const;

    void
    cal_memory_usage();

    SparseVector
    sort_and_prune_sparse_vector_for_build(const SparseVector& input,
                                           Vector<std::pair<uint32_t, float>>& sorted_terms,
                                           Vector<uint32_t>& pruned_ids,
                                           Vector<float>& pruned_vals) const;

    Vector<uint8_t>
    init_quantization_params(const DatasetPtr& base);

    SparseVector
    remap_sparse_vector_for_build(const SparseVector& input, Vector<uint32_t>& tmp_ids);

    SparseVector
    remap_sparse_vector_for_query(const SparseVector& input,
                                  Vector<uint32_t>& tmp_ids,
                                  Vector<float>& tmp_vals) const;

    std::vector<int64_t>
    add(const DatasetPtr& base);

    std::vector<int64_t>
    build_immutable(const DatasetPtr& base);

    /// Rejects a dataset whose extra-info records are missing or not as wide as the index's.
    void
    check_extra_infos(const DatasetPtr& base) const;

    [[nodiscard]] MutableSindiTermDataCellPtr
    get_mutable_term_datacell() const;

    [[nodiscard]] uint32_t
    get_term_dict_count() const;

    void
    serialize_term_layout(StreamWriter& writer) const;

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
    serialize_streaming_term_layout(StreamWriter& writer) const;

    void
    deserialize_streaming_term_layout(StreamReader& reader);

private:
    // Caller holds global_mutex_ for the entire read.
    void
    get_sparse_vector_locked(InnerIdType inner_id,
                             SparseVector* data,
                             Allocator* specified_allocator) const;

    void
    serialize_labels(StreamWriter& writer) const;

    void
    deserialize_labels(StreamReader& reader, bool has_deletions);

    void
    import_legacy(StreamReader& reader,
                  const MetadataPtr& metadata = nullptr,
                  bool streaming = false);

    void
    read_legacy_streaming_body(StreamReader& reader, const MetadataPtr& metadata);
    void
    read_legacy_body(StreamReader& reader, const MetadataPtr& footer);
    void
    read_legacy_windows(StreamReader& reader,
                        bool postings_sorted,
                        uint32_t source_window_size = 0,
                        bool has_scan_limits = false);
    SINDIParameter
    legacy_parameters() const;

    // Multi-pass serialization and analysis call locking helpers. Pin mutations across
    // the passes without recursively acquiring the search lock.
    mutable std::mutex mutation_mutex_;
    mutable std::shared_mutex global_mutex_;

    uint32_t term_id_limit_{0};
    uint32_t window_size_{0};

    // Active search backend selected from mutable, immutable, or disk term storage.
    SindiSearchTermDataCellPtr term_datacell_;

    std::atomic<int64_t> cur_element_count_{0};
    std::atomic<int64_t> delete_count_{0};

    bool use_reorder_{false};
    SparseValueQuantizationType sparse_value_quant_type_{SparseValueQuantizationType::FP32};
    std::string rerank_type_{SPARSE_RERANK_TYPE_FP32};
    uint32_t dmq_shared_codebook_threshold_{DEFAULT_SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD};
    SindiMetadataFilter metadata_filter_;
    float build_term_prune_ratio_{0};
    uint64_t build_term_retain_threshold_{0};

    float doc_prune_ratio_{0};

    FlattenInterfacePtr rerank_flat_{nullptr};

    QuantizationParamsPtr quantization_params_;
    uint32_t avg_doc_term_length_{100};

    bool remap_term_ids_{false};
    std::shared_ptr<TermIdMapper> term_id_mapper_{nullptr};

    bool immutable_enabled_{false};

    uint32_t rerank_layout_{0};

    SINDIV2ParameterPtr param_;
    IndexCommonParam common_param_;
};

}  // namespace vsag
