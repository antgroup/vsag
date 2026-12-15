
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

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <utility>

#include "algorithm/inner_index_interface.h"
#include "algorithm/pyramid/pyramid_build_cache.h"
#include "algorithm/pyramid/pyramid_fast_build.h"
#include "algorithm/pyramid/pyramid_path_store.h"
#include "datacell/flatten_optimized_build_interface.h"
#include "datacell/graph_interface.h"
#include "datacell/sparse_graph_datacell_parameter.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/filter/filter_headers.h"
#include "impl/heap/distance_heap.h"
#include "impl/odescent/odescent_graph_builder.h"
#include "impl/pipnn/pipnn_incremental.h"
#include "impl/reorder/flatten_reorder.h"
#include "impl/searcher/basic_searcher.h"
#include "impl/searcher/hgraph_rabitq_searcher.h"
#include "index_common_param.h"
#include "index_feature_list.h"
#include "io/memory_io/memory_io_parameter.h"
#include "pyramid_index_node.h"
#include "pyramid_zparameters.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "query_context.h"
#include "utils/lock_strategy.h"

namespace vsag {

std::vector<std::string>
split(const std::string& str, char delimiter);

/**
 * @brief Pyramid: hierarchical graph index for path-labeled vectors.
 *
 * Organizes vectors into a tree of IndexNode graphs keyed by hierarchical
 * path labels (e.g. "country/city"). Search traverses matching branches.
 * Introduced since v0.14.
 */
class RaBitQSplitDataCellInterface;

class Pyramid : public InnerIndexInterface {
public:
    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& external_param,
                                 const IndexCommonParam& common_param);

public:
    Pyramid(const PyramidParamPtr& pyramid_param, const IndexCommonParam& common_param)
        : InnerIndexInterface(pyramid_param, common_param),
          common_param_(common_param),
          hierarchies_(common_param.allocator_.get()),
          odescent_param_(pyramid_param->odescent_param),
          pipnn_param_(pyramid_param->pipnn_param),
          index_min_size_(pyramid_param->index_min_size),
          graph_type_(pyramid_param->graph_type),
          adaptive_pruning_(pyramid_param->adaptive_pruning),
          default_rabitq_one_bit_search_(pyramid_param->use_reorder and
                                         pyramid_param->base_codes_param->name ==
                                             RABITQ_SPLIT_DATA_CELL),
          fused_use_e_means_(pyramid_param->fused_use_e_means),
          support_duplicate_(pyramid_param->support_duplicate),
          persist_source_id_(pyramid_param->persist_source_id),
          store_paths_(pyramid_param->store_paths),
          cache_(std::make_unique<PyramidBuildCache>(common_param.allocator_.get())) {
        // No-op unless adaptive pruning is enabled.
        adaptive_pruning_.Validate(pyramid_param->alpha);
        if (adaptive_pruning_.enabled) {
            CHECK_ARGUMENT(graph_type_ == GRAPH_TYPE_VALUE_NSW,
                           "adaptive_pruning currently supports only nsw graph construction");
            CHECK_ARGUMENT(common_param.metric_ == MetricType::METRIC_TYPE_L2SQR,
                           "adaptive_pruning currently supports only L2 distance");
            for (const auto& hierarchy : pyramid_param->hierarchies) {
                adaptive_pruning_.Validate(hierarchy.alpha);
            }
        }
        // Only admit input representations covered by Pyramid's public contract.
        // The shared get_data helper also supports int8 for other index types.
        if (common_param.data_type_ != DataTypes::DATA_TYPE_FLOAT &&
            common_param.data_type_ != DataTypes::DATA_TYPE_FP16 &&
            common_param.data_type_ != DataTypes::DATA_TYPE_BF16) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("Pyramid does not support this data type: {}",
                                            static_cast<int>(common_param.data_type_)));
        }
        if (graph_type_ == GRAPH_TYPE_VALUE_PIPNN and
            (common_param.repr_ != RecordRepr::DENSE or
             (common_param.data_type_ != DataTypes::DATA_TYPE_FLOAT and
              common_param.data_type_ != DataTypes::DATA_TYPE_FP16 and
              common_param.data_type_ != DataTypes::DATA_TYPE_BF16))) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "Pyramid PiPNN only supports dense floating-point indexes");
        }
        CHECK_ARGUMENT(not pipnn_param_.adaptive_pruning or
                           common_param.metric_ == MetricType::METRIC_TYPE_L2SQR,
                       "Pyramid PiPNN adaptive pruning only supports L2");
        base_codes_ = FlattenInterface::MakeInstance(pyramid_param->base_codes_param, common_param);
        if (pipnn_param_.UsesRaBitQ()) {
            PiPNNGraphBuilderParameter::ValidateBuildCodes(*base_codes_, common_param.dim_);
        }
        if (pipnn_param_.incremental_add)
            CHECK_ARGUMENT(
                graph_type_ == GRAPH_TYPE_VALUE_PIPNN &&
                    common_param.data_type_ == DataTypes::DATA_TYPE_FLOAT && !support_duplicate_,
                "Pyramid incremental PiPNN requires dense FP32 input without duplicate tracking");
        if (pyramid_param->has_hierarchies) {
            for (const auto& h_param : pyramid_param->hierarchies) {
                auto graph_param = pyramid_param->graph_param;
                if (h_param.max_degree != pyramid_param->max_degree) {
                    auto new_gp = std::make_shared<SparseGraphDatacellParameter>();
                    new_gp->FromJson(graph_param->ToJson());
                    new_gp->max_degree_ = h_param.max_degree;
                    graph_param = new_gp;
                }
                auto root = create_root_node(graph_param,
                                             h_param.index_min_size,
                                             h_param.root_graph_type,
                                             pyramid_param->root_graph_storage_type);
                auto h = std::make_unique<Hierarchy>(h_param.name, std::move(root), allocator_);
                h->no_build_levels.assign(h_param.no_build_levels.begin(),
                                          h_param.no_build_levels.end());
                h->ef_construction = h_param.ef_construction;
                h->alpha = h_param.alpha;
                if (store_paths_) {
                    h->path_store = std::make_unique<PyramidPathStore>(allocator_);
                }
                hierarchies_.insert({h_param.name, std::move(h)});
            }
        } else {
            auto root = create_root_node(pyramid_param->graph_param,
                                         index_min_size_,
                                         pyramid_param->root_graph_type,
                                         pyramid_param->root_graph_storage_type);
            auto h = std::make_unique<Hierarchy>("", std::move(root), allocator_);
            h->no_build_levels.assign(pyramid_param->no_build_levels.begin(),
                                      pyramid_param->no_build_levels.end());
            h->ef_construction = pyramid_param->ef_construction;
            h->alpha = pyramid_param->alpha;
            if (store_paths_) {
                h->path_store = std::make_unique<PyramidPathStore>(allocator_);
            }
            hierarchies_.insert({"", std::move(h)});
        }
        points_mutex_ = std::make_shared<PointsMutex>(max_capacity_, allocator_);
        searcher_ = std::make_unique<BasicSearcher>(common_param, points_mutex_);
        if (pyramid_param->fused_split) {
            init_fused_root();
        }
        if (has_precise_reorder()) {
            precise_codes_ =
                FlattenInterface::MakeInstance(pyramid_param->precise_codes_param, common_param);
        }
        if (use_reorder_) {
            reorder_ = std::make_shared<FlattenReorder>(get_reorder_codes(), allocator_);
        }
        if (pyramid_param->store_raw_vector) {
            raw_vector_ =
                FlattenInterface::MakeInstance(pyramid_param->raw_vector_param, common_param);
            has_raw_vector_ = true;
        }
        if (pipnn_param_.add_use_codes) {
            const auto codes = construction_codes();
            CHECK_ARGUMENT(codes != raw_vector_ ||
                               raw_vector_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32,
                           "plain RaBitQ PiPNN Add requires FP32 raw storage");
            pipnn_param_.ValidateAddDistanceCodes(*codes);
        }
    }

    explicit Pyramid(const ParamPtr& param, const IndexCommonParam& common_param)
        : Pyramid(std::dynamic_pointer_cast<PyramidParameters>(param), common_param) {};

    ~Pyramid() override = default;

    std::vector<int64_t>
    Add(const DatasetPtr& base) override;

    std::vector<int64_t>
    Build(const DatasetPtr& base) override;

    float
    CalcDistanceById(const DatasetPtr& query,
                     int64_t id,
                     bool calculate_precise_distance = true) const override;

    DatasetPtr
    CalcDistancesById(const DatasetPtr& query,
                      const int64_t* ids,
                      int64_t count,
                      bool calculate_precise_distance = true,
                      int64_t topk = -1) const override;

    float
    CalcDistanceById(const float* query,
                     int64_t id,
                     bool calculate_precise_distance = true) const override;

    DatasetPtr
    CalcDistancesById(const float* query,
                      const int64_t* ids,
                      int64_t count,
                      bool calculate_precise_distance = true,
                      int64_t topk = -1) const override;

    DatasetPtr
    GetDataByIdsWithFlag(const int64_t* ids,
                         int64_t count,
                         uint64_t selected_data_flag) const override;

    void
    Deserialize(StreamReader& reader) override;

    [[nodiscard]] InnerIndexPtr
    ExportModel(const IndexCommonParam& param) const override;

    [[nodiscard]] InnerIndexPtr
    Fork(const IndexCommonParam& param) override {
        return std::make_shared<Pyramid>(this->create_param_ptr_, param);
    }

    IndexType
    GetIndexType() const override {
        return IndexType::PYRAMID;
    }

    std::string
    GetName() const override {
        return INDEX_PYRAMID;
    }

    int64_t
    GetNumElements() const override;

    int64_t
    GetNumberRemoved() const override;

    [[nodiscard]] uint64_t
    GetMemoryUsage() const override;

    [[nodiscard]] std::unordered_map<std::string, uint64_t>
    GetMemoryUsageDetail() const override;

    bool
    UpdateId(int64_t old_id, int64_t new_id) override;

    uint32_t
    Remove(const std::vector<int64_t>& ids, RemoveMode mode) override;

    std::string
    GetStats() const override;

    [[nodiscard]] AnalyzerBasePtr
    CreateAnalyzer(const AnalyzerParam& param) const override;

    std::string
    AnalyzeIndexBySearch(const SearchRequest& request) override;

    void
    InitFeatures() override;

    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const override;

    DatasetPtr
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const FilterPtr& filter,
                int64_t limited_size = -1) const override;

    DatasetPtr
    SearchWithRequest(const SearchRequest& request) const override;

    void
    Serialize(StreamWriter& writer) const override;

    void
    SetImmutable() override;

    void
    Train(const vsag::DatasetPtr& base) override;

    void
    ExportCache(std::ostream& out_stream) const override;

    void
    ImportCache(std::istream& in_stream) override;

    void
    GetVectorByInnerId(InnerIdType inner_id, float* data) const override;

    void
    GetFloat32VectorByInnerId(InnerIdType inner_id, float* data) const override;

    friend class PyramidAnalyzer;
    friend class PyramidDuplicateTestPeer;
    friend struct PiPNNQuantizedAddTestAccess;
    friend class PyramidOptimizedBuildSession;

private:
    void
    validate_input_vectors(const DatasetPtr& base) const;

    void
    train_validated(const DatasetPtr& base);

    void
    train_for_build(const DatasetPtr& base);

    std::vector<int64_t>
    add_validated(const DatasetPtr& base);

    float
    calc_native_distance_by_id(const void* query,
                               int64_t id,
                               bool calculate_precise_distance) const;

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
    serialize_hierarchies(StreamWriter& writer) const;

    void
    deserialize_hierarchies(StreamReader& reader, const JsonType& basic_info);

    void
    serialize_paths(StreamWriter& writer) const;

    void
    deserialize_paths(StreamReader& reader, uint64_t max_count);

    // RAII guard that returns the VisitedList to the pool on scope exit,
    // ensuring no leak if the search throws.
    class VisitedListGuard {
    public:
        explicit VisitedListGuard(VisitedListPool* pool) : pool_(pool), vl_(pool->TakeOne()) {
        }
        ~VisitedListGuard() {
            if (vl_ != nullptr) {
                pool_->ReturnOne(vl_);
            }
        }
        VisitedListGuard(const VisitedListGuard&) = delete;
        VisitedListGuard&
        operator=(const VisitedListGuard&) = delete;
        [[nodiscard]] const VisitedListPtr&
        get() const {
            return vl_;
        }

    private:
        VisitedListPool* pool_;
        VisitedListPtr vl_;
    };
    void
    serialize_source_id_table(StreamWriter& writer) const;

    void
    deserialize_source_id_table(StreamReader& reader);

    /// One named hierarchy with its own root IndexNode and build parameters.
    struct Hierarchy {
        std::string name;                          // hierarchy name (empty = default)
        std::unique_ptr<IndexNode> root{nullptr};  // root node of the tree
        Vector<int32_t> no_build_levels;           // depths where graph build is skipped
        uint64_t ef_construction{400};             // expansion factor during graph build
        float alpha{1.2F};  // Relative Neighborhood Graph pruning coefficient
        std::unique_ptr<PyramidPathStore> path_store{nullptr};

        Hierarchy(const std::string& n, std::unique_ptr<IndexNode> r, Allocator* alloc)
            : name(n), root(std::move(r)), no_build_levels(alloc) {
        }
    };

    struct AddBatch {
        explicit AddBatch(Allocator* allocator) : input_indices(allocator) {
        }

        int64_t first_inner_id{0};
        Vector<int64_t> input_indices;
        std::vector<int64_t> failed_ids;
        bool storage_preallocated{false};
    };

    AddBatch
    prepare_add_batch(const DatasetPtr& base);

    void
    encode_add_batch(const DatasetPtr& base, const AddBatch& batch);

    void
    insert_add_batch(const DatasetPtr& base, const AddBatch& batch);

    /// Pre-create the IndexNode tree structure from the path labels.
    static void
    populate_path_tree(Hierarchy& h,
                       const DatasetPtr& dataset,
                       const std::string& hierarchy_name,
                       int64_t count,
                       const Vector<int64_t>* input_indices = nullptr);

    /// Resolve path strings to unique tree nodes, preserving first-seen order.
    static std::vector<IndexNode*>
    collect_path_nodes(Hierarchy& h, const std::string* paths, uint64_t path_count);

    void
    populate_hierarchy_trees(const DatasetPtr& base,
                             const Vector<int64_t>* input_indices = nullptr);

    /// Insert vectors and their path labels into the hierarchy tree.
    void
    add_to_hierarchy(Hierarchy& h,
                     const void* data_vectors,
                     const DatasetPtr& dataset,
                     const std::string& hierarchy_name,
                     const Vector<int64_t>& input_indices,
                     int64_t first_inner_id);

    /// Search a single hierarchy along a path prefix, accumulating candidates.
    void
    search_hierarchy(const Hierarchy& h,
                     const SearchFunc& search_func,
                     const VisitedListPtr& vl,
                     DistHeapPtr& search_result,
                     const std::vector<std::vector<std::string>>& parsed_paths,
                     const InnerSearchParam& search_param,
                     ReasoningContext* reasoning_ctx) const;

    /// Grow internal storage to accommodate new_max_capacity vectors.
    void
    resize(int64_t new_max_capacity, bool defer_codes = false);

    void
    resize_code_storage(int64_t new_max_capacity);

    /// Execute search across hierarchies and return results as a Dataset.
    DatasetPtr
    search_impl(const DatasetPtr& query,
                const SearchFunc& search_func,
                InnerSearchParam& search_param,
                int64_t final_topk,
                std::optional<int64_t> reorder_candidate_limit,
                QueryContext& ctx,
                const std::string& hierarchy_name,
                const DistanceRecordVector* rabitq_lower_bound_candidates = nullptr,
                std::optional<float> range_search_radius = std::nullopt) const;

    InnerSearchParam
    create_knn_search_param(const PyramidSearchParameters& parsed_param,
                            int64_t k,
                            const FilterPtr& filter,
                            const std::optional<float>& threshold = std::nullopt) const;

    /// Probabilistic check: should total_count trigger a new entry-point update?
    bool
    is_update_entry_point(uint64_t total_count) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double rand_value = distribution(level_generator_);
        return static_cast<double>(total_count) * rand_value < 1.0;
    }

    /// Offset a vector block produced by `get_data` by `element_index` elements.
    ///
    /// The stride follows the dataset representation, not a fixed float32 width:
    /// fp16 and bf16 inputs are two bytes per dimension. `block` must come from
    /// `get_data(base, 0)` for the same dataset, and this helper is the only
    /// legal way to advance it.
    [[nodiscard]] const void*
    element_ptr(const void* block, int64_t element_index) const {
        if (block == nullptr) {
            return nullptr;
        }
        CHECK_ARGUMENT(element_index >= 0, "element index must be non-negative");
        CHECK_ARGUMENT(dim_ >= 0, "vector dimension must be non-negative");
        const auto element_size = data_type_element_size();
        const auto max_offset = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        CHECK_ARGUMENT(static_cast<uint64_t>(dim_) <= max_offset / element_size,
                       "vector byte stride exceeds int64_t range");
        const auto stride = static_cast<uint64_t>(dim_) * element_size;
        const bool offset_in_range =
            stride == 0 || static_cast<uint64_t>(element_index) <= max_offset / stride;
        CHECK_ARGUMENT(offset_in_range, "vector byte offset exceeds int64_t range");
        return static_cast<const uint8_t*>(block) + static_cast<uint64_t>(element_index) * stride;
    }

    /// Byte width of one dimension for the configured dataset representation.
    [[nodiscard]] uint64_t
    data_type_element_size() const {
        switch (data_type_) {
            case DataTypes::DATA_TYPE_FLOAT:
                return sizeof(float);
            case DataTypes::DATA_TYPE_INT8:
                return sizeof(int8_t);
            case DataTypes::DATA_TYPE_FP16:
            case DataTypes::DATA_TYPE_BF16:
                return sizeof(uint16_t);
            default:
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    "Pyramid does not support this data type");
        }
    }

    /// Build all hierarchy graphs in batch mode.
    std::vector<int64_t>
    build_by_batch_graph(const DatasetPtr& base);

    static GraphInterfaceParamPtr
    make_route_graph_param(const GraphInterfaceParamPtr& bottom_graph_param);

    static GraphInterfaceParamPtr
    make_root_graph_param(const GraphInterfaceParamPtr& child_graph_param,
                          GraphStorageTypes storage_type);

    std::unique_ptr<IndexNode>
    create_root_node(const GraphInterfaceParamPtr& child_graph_param,
                     uint32_t index_min_size,
                     const std::string& root_graph_type,
                     GraphStorageTypes root_graph_storage_type);

    int
    draw_route_level(uint64_t max_degree);

    Vector<int>
    sample_route_levels(const IndexNode& node, uint64_t count);

    void
    insert_route_graph_point(const Hierarchy& hierarchy,
                             const GraphInterfacePtr& graph,
                             const FlattenInterfacePtr& codes,
                             InnerIdType& entry_point,
                             InnerIdType inner_id,
                             const void* vector);

    DistHeapPtr
    search_graph_for_add(const GraphInterfacePtr& graph,
                         const FlattenInterfacePtr& codes,
                         InnerIdType inner_id,
                         const void* vector,
                         InnerSearchParam& search_param);

    void
    connect_cached_graph_point(InnerIdType inner_id,
                               const void* vector,
                               const DistHeapPtr& candidates,
                               const GraphInterfacePtr& graph,
                               const FlattenInterfacePtr& codes,
                               float alpha);

    InnerIdType
    add_routed_point(const Hierarchy& hierarchy,
                     IndexNode& node,
                     InnerIdType inner_id,
                     const void* vector,
                     uint64_t ef_construction,
                     bool use_self_as_entry,
                     int sampled_level);

    // Build-only barrier: restore directed reachability without changing alias ownership.
    void
    repair_duplicate_connectivity(IndexNode& node,
                                  const Vector<InnerIdType>* cached_representatives = nullptr);

    void
    add_graph_point(const Hierarchy& hierarchy,
                    IndexNode& node,
                    InnerIdType inner_id,
                    const void* vector,
                    uint64_t ef_construction,
                    bool use_self_as_entry,
                    int sampled_route_level);

    struct BottomGraphBuildOperations;

    InnerIdType
    add_bottom_graph_point(const Hierarchy& hierarchy,
                           IndexNode& node,
                           InnerIdType inner_id,
                           const void* vector,
                           uint64_t ef_construction,
                           bool use_self_as_entry);

    void
    run_parallel_insertions(const IndexNode& node,
                            uint64_t count,
                            const std::function<void(uint64_t index, int sampled_level)>& task);

    /// Resolve the bottom-graph entry for a node. The caller holds node.mutex_.
    InnerIdType
    resolve_entry_point(const IndexNode& node,
                        const VisitedListPtr& vl,
                        const void* query,
                        const FlattenInterfacePtr& codes,
                        const ComputerInterfacePtr& computer,
                        const InnerSearchParam& search_param,
                        QueryContext& ctx) const;

    /// Recursively insert a single vector into the hierarchy tree.
    void
    add_one_point(const Hierarchy& h,
                  IndexNode* node,
                  InnerIdType inner_id,
                  const void* vector,
                  uint64_t ef_construction = 0,
                  bool use_self_as_entry = false,
                  int sampled_route_level = std::numeric_limits<int>::min());

    /// Split one atomic path string into its hierarchical segments.
    static std::vector<std::string>
    parse_atomic_path(const std::string& path);

    /// Split a legacy path string into independent paths and hierarchical segments.
    static std::vector<std::vector<std::string>>
    parse_path(const std::string& path);

    /// Search a single IndexNode's graph, returning candidate heap.
    DistHeapPtr
    search_node(const IndexNode* node,
                const VisitedListPtr& vl,
                const InnerSearchParam& search_param,
                const DatasetPtr& query,
                const FlattenInterfacePtr& codes,
                QueryContext& ctx,
                uint64_t subindex_ef_search,
                DistanceRecordVector* rabitq_lower_bound_candidates = nullptr) const;

    [[nodiscard]] bool
    has_precise_reorder() const {
        return use_reorder_ and not base_codes_->SupportSplitCodeStorage();
    }

    [[nodiscard]] FlattenInterfacePtr
    get_reorder_codes() const {
        return base_codes_->SupportSplitCodeStorage() ? base_codes_ : precise_codes_;
    }

    [[nodiscard]] FlattenInterfacePtr
    construction_codes() const {
        if (has_precise_reorder())
            return precise_codes_;
        // Plain RaBitQ cannot compare two stored codes when NSW prunes graph edges.
        if (raw_vector_ && !base_codes_->SupportSplitCodeStorage() &&
            GetBaseQuantizerName(base_codes_->GetQuantizerName()) == QUANTIZATION_TYPE_VALUE_RABITQ)
            return raw_vector_;
        return base_codes_;
    }

    // Null requests a temporary SQ8 store for PiPNN root routing.
    [[nodiscard]] FlattenInterfacePtr
    existing_route_build_codes() const;

    [[nodiscard]] bool
    needs_scalar_build_codes() const;

    [[nodiscard]] bool
    defer_pipnn_codes() const;

    [[nodiscard]] FlattenInterfacePtr
    decodable_codes() const {
        return raw_vector_ != nullptr ? raw_vector_
                                      : (has_precise_reorder() ? precise_codes_ : base_codes_);
    }

    bool
    has_loaded_cache() const {
        return this->cache_ != nullptr && not this->cache_->Empty();
    }

    void
    fulfill_cache(PyramidBuildCache& cache_snapshot) const;

    std::vector<int64_t>
    build_with_cache(const DatasetPtr& base);

    static void
    collect_graph_nodes(IndexNode* node,
                        const std::string& node_path,
                        std::vector<std::pair<std::string, IndexNode*>>& out);

    void
    init_index_nodes_with_ids(IndexNode* node) const;

private:
    IndexCommonParam common_param_;
    ODescentParameterPtr odescent_param_{nullptr};  // ODescent build parameters
    UnorderedMap<std::string, std::unique_ptr<Hierarchy>> hierarchies_;  // named hierarchies
    FlattenOptimizedBuildInterfacePtr optimized_build_codes_{nullptr};
    void
    init_fused_root();

    void
    restore_fused_model();

    DistHeapPtr
    search_fused_root(const IndexNode& root,
                      const VisitedListPtr& vl,
                      const DatasetPtr& query,
                      InnerSearchParam params,
                      int64_t final_topk,
                      QueryContext& ctx) const;

    HGraphRaBitQFusedDataCellPtr fused_root_;
    std::unique_ptr<HGraphRaBitQSearcher> fused_searcher_;
    std::shared_ptr<RaBitQSplitDataCellInterface> fused_codes_;
    FlattenInterfacePtr base_codes_{nullptr};     // coarse codes for online graph traversal
    FlattenInterfacePtr precise_codes_{nullptr};  // default construction/reorder codes when present
    FlattenInterfacePtr raw_vector_{nullptr};     // original vectors for decode-only paths
    std::unique_ptr<VisitedListPool> pool_ = nullptr;  // pool of visited-lists for search

    MutexArrayPtr points_mutex_{nullptr};                // per-point locks for concurrent access
    std::unique_ptr<BasicSearcher> searcher_ = nullptr;  // graph traversal engine
    int64_t max_capacity_{0};                            // allocated capacity
    int64_t cur_element_count_{0};                       // number of vectors currently stored
    std::atomic<int64_t> delete_count_{0};               // number of deleted vectors
    bool support_duplicate_{false};                      // whether to allow duplicate ids
    mutable std::shared_mutex resize_mutex_;             // guards flatten storage resize/write/read
    mutable std::mutex cur_element_count_mutex_;         // guards cur_element_count_ updates
    mutable std::once_flag parallel_without_pool_warned_;  // one-shot latch for the pool warning
    std::string graph_type_{GRAPH_TYPE_VALUE_NSW};         // graph algorithm type
    std::unordered_map<const GraphInterface*, std::shared_ptr<PiPNNIncrementalState>>
        pipnn_graph_states_;
    mutable std::mutex pipnn_add_mutex_;
    struct PiPNNRowView {
        std::vector<const float*> rows;
        std::vector<FlattenCodesLease> owned;  // buffers for rows spanning storage blocks
    };
    // Derived from the exact storage; invalidate before its addresses change.
    PiPNNRowView pipnn_row_view_;
    PiPNNFloatRows pipnn_exact_rows_;
    PiPNNProjectionState pipnn_projections_;
    FlattenInterfacePtr
    pipnn_exact_codes() const;
    void
    disable_pipnn_incremental_add();

    void
    restore_pipnn_projections_from_exact(StreamReader& reader);
    void
    add_pipnn_to_hierarchy(Hierarchy& hierarchy,
                           const DatasetPtr& dataset,
                           const std::string& name,
                           const AddBatch& batch,
                           std::span<const float* const> exact);
    std::vector<GraphInterfacePtr>
    pipnn_graphs_in_path_order() const;
    PiPNNGraphBuilderParameter pipnn_param_{};   // PiPNN build parameters
    AdaptivePruningParameter adaptive_pruning_;  // bottom-layer adaptive NSW policy
    bool default_rabitq_one_bit_search_{false};  // default split lower-bound search
    bool fused_use_e_means_{false};

    std::mutex random_generator_mutex_;
    std::default_random_engine level_generator_{
        2021};                              // random number generator for level promotion
    ReorderInterfacePtr reorder_{nullptr};  // reorder helper (if use_reorder_)

    uint32_t index_min_size_{0};  // min node size before graph is built

    bool persist_source_id_{false};  // whether to persist source_id in serialization
    bool store_paths_{false};        // whether to retain paths for ID-based retrieval

    std::unique_ptr<PyramidBuildCache> cache_{nullptr};  // per-graph caches for warm-start build
    std::atomic<uint64_t> pipnn_cache_memory_{0};

    float build_cache_hit_rate_{-1.0F};           // cache hit rate from last cache-based build
    uint64_t build_cache_hit_nodes_{0};           // number of nodes with cache hit
    uint64_t build_cache_missed_nodes_{0};        // number of nodes without cache hit
    uint64_t build_cache_hit_memberships_{0};     // cache-hit hierarchy graph memberships
    uint64_t build_cache_missed_memberships_{0};  // cache-miss hierarchy graph memberships
    uint64_t build_cache_restored_edges_{0};      // outgoing edges loaded before refinement
};

}  // namespace vsag
