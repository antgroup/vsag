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

#include <fmt/format.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <future>
#include <limits>
#include <new>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "d2_graph.h"
#include "datacell/duplicate_group_resolver.h"
#include "datacell/flatten_build_utils.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/hgraph_rabitq_fused_datacell.h"
#include "datacell/rabitq_split_datacell.h"
#include "dataset_impl.h"
#include "hgraph.h"
#include "hgraph_fast_build.h"
#include "hgraph_mci_add.h"  // IWYU pragma: keep
#include "hgraph_pipnn_add.h"
#include "impl/heap/standard_heap.h"
#include "impl/logger/logger.h"
#include "impl/odescent/odescent_graph_builder.h"
#include "impl/pipnn/pipnn_graph_builder.h"
#include "impl/pruning_strategy.h"
#include "impl/searcher/basic_searcher.h"
#include "io/memory_io/memory_io_parameter.h"
#include "io/user_defined_io/user_defined_io_parameter.h"
#include "mci_add_candidates.h"
#include "pipnn_storage_build.h"
#include "quantization/gdaq/gdaq_parameter.h"
#include "simd/bf16_simd.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "utils/half_input.h"
#include "utils/util_functions.h"
#include "vsag/options.h"

namespace vsag {

// Check the entire batch before reserving IDs, including rows outside the PCA and
// neighborhood samples. A finite input can still overflow after standardization.
void
HGraph::validate_gdaq_input(const DatasetPtr& data, int64_t dim) {
    CHECK_ARGUMENT(data && dim > 0 && data->GetDim() == dim, "invalid GDAQ input dimension");
    const auto count = data->GetNumElements();
    CHECK_ARGUMENT(count > 0 &&
                       static_cast<uint64_t>(count) <= std::numeric_limits<InnerIdType>::max() &&
                       static_cast<uint64_t>(count) <=
                           std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float) / dim,
                   "invalid GDAQ input extent");
    const float* input = data->GetFloat32Vectors();
    CHECK_ARGUMENT(input != nullptr, "GDAQ requires FP32 vectors");
    // Bound centered dot products by 2 * dim * max_abs (unit PCA rows).
    // Leave headroom for rounding and the 1e-8 minimum projection scale.
    constexpr float kMinScale = 1e-8F;
    const float limit = std::numeric_limits<float>::max() * kMinScale / (8.0F * dim);
    for (uint64_t i = 0; i < static_cast<uint64_t>(count) * dim; ++i) {
        if (!IsFiniteRaBitQValue(input[i]) || std::abs(input[i]) > limit) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "GDAQ input outside safe projection range");
        }
    }
}

namespace {

// Build entry/completion lines describe one user-visible index build. Indexes created through
// InnerIndexInterface::FastCreateIndex (e.g. the throw-away centroid graph rebuilt by KMeans on
// every clustering run) would otherwise log at INFO once per iteration, so they log at DEBUG.
template <typename... Args>
void
log_hgraph_build(const InnerIndexInterface& index,
                 fmt::format_string<Args...> fmt,
                 Args&&... args) {
    if (index.IsInternalCreate()) {
        logger::debug(fmt, std::forward<Args>(args)...);
    } else {
        logger::info(fmt, std::forward<Args>(args)...);
    }
}

}  // namespace

static FlattenInterfacePtr
make_temporary_sq8_flatten(MetricType metric,
                           DataTypes data_type,
                           int64_t dim,
                           int64_t extra_info_size,
                           const std::shared_ptr<SafeThreadPool>& thread_pool,
                           Allocator* allocator) {
    IndexCommonParam common_param;
    common_param.metric_ = metric;
    common_param.data_type_ = data_type;
    common_param.dim_ = dim;
    common_param.extra_info_size_ = extra_info_size;
    common_param.thread_pool_ = thread_pool;
    common_param.allocator_ = std::shared_ptr<Allocator>(allocator, [](Allocator*) {});
    return ODescent::MakeSQ8BuildFlatten(common_param);
}

static FlattenInterfacePtr
make_temporary_flatten_like(const FlattenInterfaceParamPtr& source_param,
                            MetricType metric,
                            DataTypes data_type,
                            int64_t dim,
                            int64_t extra_info_size,
                            const std::shared_ptr<SafeThreadPool>& thread_pool,
                            Allocator* allocator) {
    auto temporary_param_json = source_param->ToJson();
    temporary_param_json[IO_PARAMS_KEY].SetJson(MemoryIOParameter().ToJson());
    temporary_param_json.Erase(SUPPLEMENT_IO_PARAMS_KEY);
    auto temporary_param = CreateFlattenParam(temporary_param_json);

    IndexCommonParam common_param;
    common_param.metric_ = metric;
    common_param.data_type_ = data_type;
    common_param.dim_ = dim;
    common_param.extra_info_size_ = extra_info_size;
    common_param.thread_pool_ = thread_pool;
    common_param.allocator_ = std::shared_ptr<Allocator>(allocator, [](Allocator*) {});
    return FlattenInterface::MakeInstance(temporary_param, common_param);
}

static bool
need_temporary_sq8_build_data(const FlattenInterfacePtr& basic_flatten_codes,
                              bool has_precise_reorder) {
    const auto name = basic_flatten_codes->GetQuantizerName();
    return not has_precise_reorder and GetBaseQuantizerName(name) == QUANTIZATION_TYPE_VALUE_RABITQ;
}

// A non-split RaBitQ code supports a raw query against a stored target, but cannot
// act as the source of a pairwise comparison. PiPNN already owns the exact source.
class PiPNNRouteDistanceProvider final : public DistanceProviderForGraph {
public:
    PiPNNRouteDistanceProvider(const PiPNNIncrementalState& state,
                               const FlattenInterfacePtr& codes,
                               InnerIdType query_id,
                               const HGraphPiPNNRows* exact_rows)
        : state_(state), codes_(codes), query_id_(query_id), exact_rows_(exact_rows) {
    }

    float
    QueryDistance(InnerIdType id, QueryContext* /*ctx*/ = nullptr) const override {
        return PairwiseDistance(query_id_, id, nullptr);
    }

    [[nodiscard]] float
    PairwiseDistance(InnerIdType source,
                     InnerIdType target,
                     const ComputerInterfacePtr& computer) const override {
        float distance;
        codes_->Query(&distance, computer ? computer : FactoryComputerById(source), &target, 1);
        return distance;
    }

    [[nodiscard]] ComputerInterfacePtr
    FactoryComputerById(InnerIdType id) const override {
        return codes_->FactoryComputer(
            (exact_rows_ != nullptr) ? exact_rows_->Get(id) : state_.GetVector(state_.LocalId(id)));
    }

    [[nodiscard]] bool
    SupportsComputerById() const override {
        return true;
    }

private:
    const PiPNNIncrementalState& state_;
    const FlattenInterfacePtr& codes_;
    InnerIdType query_id_;
    const HGraphPiPNNRows* exact_rows_;
};

static void
wait_all_futures(std::vector<std::future<void>>& futures) {
    std::exception_ptr first_exception = nullptr;
    for (auto& future : futures) {
        if (not future.valid()) {
            continue;
        }
        try {
            future.get();
        } catch (...) {
            if (not first_exception) {
                first_exception = std::current_exception();
            }
        }
    }
    if (first_exception) {
        std::rethrow_exception(first_exception);
    }
}

void
HGraph::Train(const DatasetPtr& base) {
    auto d2_guard = lock_d2_mutation();
    this->check_fused_mutation_supported("Train");
    auto sample = this->sample_train_dataset(base);
    if (gdaq_live_.load() >= 0) {
        basic_flatten_codes_->Train(get_data(sample), sample->GetNumElements());
        return;
    }
    this->train_codes_with_dataset(sample);
}

DatasetPtr
HGraph::sample_train_dataset(const DatasetPtr& base) const {
    // GDAQ selects disjoint PCA and local samples and fits prefix statistics
    // across the corpus. Do not first truncate it to the generic training cap.
    if (gdaq_live_.load() >= 0) {
        validate_gdaq_input(base, dim_);
        return base;
    }
    int64_t total_elements = base->GetNumElements();
    int64_t dim = base->GetDim();
    if (rabitq_fused_datacell_ != nullptr) {
        return vsag::sample_train_data(
            base, total_elements, dim, train_sample_count_, allocator_, 0x52425131U, data_type_);
    }
    return vsag::sample_train_data(
        base, total_elements, dim, train_sample_count_, allocator_, std::nullopt, data_type_);
}

void
HGraph::train_codes_with_dataset(const DatasetPtr& train_data) {
    const auto* data_ptr = get_data(train_data);
    if (gdaq_live_.load() >= 0) {
        dynamic_cast<GDAQTraining&>(*basic_flatten_codes_)
            .TrainForIngestion(data_ptr, train_data->GetNumElements(), false);
    } else {
        this->basic_flatten_codes_->Train(data_ptr, train_data->GetNumElements());
    }
    if (rabitq_fused_datacell_ != nullptr) {
        CHECK_ARGUMENT(rabitq_split_codes_ != nullptr, "fused HGraph lost its RaBitQ split codes");
        Vector<float> train_scratch(allocator_);
        rabitq_split_codes_->TrainFusedCodec(
            fused_float_input(data_ptr, train_data->GetNumElements(), train_scratch),
            train_data->GetNumElements(),
            K_FUSED_CLUSTER_COUNT,
            std::static_pointer_cast<HGraphParameter>(create_param_ptr_)->fused_use_e_means);
        rabitq_fused_datacell_->SetCodecModel(rabitq_split_codes_->ExportFusedCodec());
    }
    if (has_precise_reorder()) {
        this->high_precise_codes_->Train(data_ptr, train_data->GetNumElements());
    }
    if (create_new_raw_vector_) {
        // nothing to do since raw_vector_ is fp32
        this->raw_vector_->Train(data_ptr, train_data->GetNumElements());
    }
}

std::unique_lock<std::mutex>
HGraph::lock_d2_mutation() const {
    if (!use_d2graph_) {
        return {};
    }
    std::unique_lock<std::mutex> guard(d2_lifecycle_mutex_, std::try_to_lock);
    CHECK_ARGUMENT(guard.owns_lock(), "D2Graph initialization or mutation in progress");
    CHECK_ARGUMENT(!d2_, "D2Graph is read-only after build");
    return guard;
}

std::shared_ptr<D2Graph>
HGraph::d2_snapshot() const {
    std::lock_guard<std::mutex> guard(d2_snapshot_mutex_);
    CHECK_ARGUMENT(!d2_building_, "D2Graph build in progress; retry after completion");
    return d2_;
}

std::vector<int64_t>
HGraph::Build(const DatasetPtr& data) {
    if (!use_d2graph_) {
        return build_impl(data);
    }
    auto lifecycle = lock_d2_mutation();
    CHECK_ARGUMENT(!has_loaded_cache(), "D2Graph does not support imported cache");
    const bool valid_data = data && data->GetDim() == dim_ && data->GetNumElements() > 0 &&
                            data->GetNumElements() <= 10000000 && dim_ >= 64 && dim_ <= 2048;
    CHECK_ARGUMENT(valid_data, "invalid D2 training dataset");
    const bool supported_build = metric_ == MetricType::METRIC_TYPE_L2SQR &&
                                 data_type_ == DataTypes::DATA_TYPE_FLOAT && dim_ % 64 == 0 &&
                                 dim_ >= d2_dim_ && graph_type_ == GRAPH_TYPE_VALUE_PIPNN;
    CHECK_ARGUMENT(supported_build, "unsupported D2 build");
    CHECK_ARGUMENT(!support_duplicate_, "D2Graph requires support_duplicate=false");
    CHECK_ARGUMENT(bottom_graph_->MaximumDegree() <= 64, "unsupported D2 graph degree");
    const auto* labels = data->GetIds();
    CHECK_ARGUMENT(labels, "D2Graph requires non-null IDs");
    {
        // PiPNN can publish a partial batch on duplicate labels. Validate first and
        // release the temporary copy before allocating graph storage.
        std::vector<int64_t> sorted(labels, labels + data->GetNumElements());
        std::sort(sorted.begin(), sorted.end());
        CHECK_ARGUMENT(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
                       "D2Graph requires unique labels");
    }
    // Reject invalid vectors before PiPNN publishes any labels or trains its own codes.
    D2Graph::ValidateTrainingData(
        data->GetFloat32Vectors(), data->GetNumElements(), static_cast<int>(dim_));
    struct BuildScope {
        HGraph& graph;
        explicit BuildScope(HGraph& index) : graph(index) {
            std::lock_guard<std::mutex> lock(graph.d2_snapshot_mutex_);
            graph.d2_building_ = true;
        }
        ~BuildScope() {
            std::lock_guard<std::mutex> lock(graph.d2_snapshot_mutex_);
            graph.d2_building_ = false;
        }
    } scope(*this);
    return build_impl(data);
}

std::vector<int64_t>
HGraph::build_impl(const DatasetPtr& data) {
    CHECK_ARGUMENT(GetNumElements() == 0, "index is not empty");
    // Cache and ODescent can consume labels before the normal Add validation.
    if (this->rabitq_fused_datacell_ != nullptr ||
        basic_flatten_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_GDAQ) {
        this->validate_add_data(data);
    }
    this->build_cache_hit_rate_ = -1.0F;
    this->build_cache_hit_nodes_ = 0;
    this->build_cache_missed_nodes_ = 0;
    std::vector<int64_t> ret;
    auto build_begin = std::chrono::steady_clock::now();
    const auto nodes = data->GetNumElements();
    const bool using_build_cache = this->has_loaded_cache();
    if (mci_parameters_.enabled && graph_type_ != GRAPH_TYPE_VALUE_NSW && !using_build_cache &&
        basic_flatten_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_GDAQ &&
        total_count_.load() != 0) {
        // An unsuccessful initial Add can leave only retired reservations. Exclusive
        // Build must start the graph and MCI at the same dense input offset. Never
        // reuse IDs from a previously populated graph (even if all labels were removed).
        CHECK_ARGUMENT(entry_point_id_ == INVALID_ENTRY_POINT && bottom_graph_->TotalCount() == 0 &&
                           delete_count_.load() == total_count_.load(),
                       "MCI rebuild requires an empty graph");
        std::scoped_lock reset_lock(label_lookup_mutex_, persistent_codes_mutex_);
        label_table_->ResetRemap();
        label_table_->RestoreDeletedIds(Vector<InnerIdType>(allocator_), 0);
        label_table_->ReplaceSourceIdTable(Vector<std::string>(allocator_));
        pending_code_writes_.clear();
        basic_flatten_codes_->total_count_.store(0);
        if (create_new_raw_vector_) {
            raw_vector_->total_count_.store(0);
        }
        mci_cliques_->Clear(0);
        total_count_.store(0);
        delete_count_.store(0);
        PublishThroughTotalCount();
    }
    // Only an empty, unrouted graph can discard the previous implicit fit.
    // Existing graph nodes (even if marked removed) still depend on their model.
    if (gdaq_live_.load() == 0 && !using_build_cache && entry_point_id_ == INVALID_ENTRY_POINT &&
        bottom_graph_->TotalCount() == 0) {
        dynamic_cast<GDAQTraining&>(*basic_flatten_codes_)
            .TrainForIngestion(get_data(data), nodes, true);
    }
    log_hgraph_build(*this,
                     "[hgraph_build] build starting nodes={} cache={} graph_type={}",
                     nodes,
                     using_build_cache,
                     graph_type_);
    if (using_build_cache and graph_type_ != GRAPH_TYPE_VALUE_PIPNN) {
        CHECK_ARGUMENT(
            not adaptive_pruning_.enabled,
            "adaptive_pruning does not yet support building from imported cache; disable "
            "adaptive_pruning or build without importing a cache");
        CHECK_ARGUMENT(basic_flatten_codes_->GetQuantizerName() != QUANTIZATION_TYPE_VALUE_GDAQ,
                       "GDAQ does not support building from an imported graph cache");
        this->check_fused_mutation_supported("Build with imported cache");
        if (this->using_dedup_storage()) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "HGraph deduplicate_storage does not support build_with_cache");
        }
        // A previously exported cache has been imported via ImportCache().
        // Take the accelerated build path that warm-starts neighbours from
        // the cache and refines them, instead of building from scratch.
        ret = this->build_with_cache(data);
    } else {
        auto optimized_result = this->try_optimized_build(data);
        if (optimized_result.has_value()) {
            ret = std::move(optimized_result.value());
        } else if (graph_type_ == GRAPH_TYPE_VALUE_NSW) {
            ret = this->add_impl(data);
        } else if (graph_type_ == GRAPH_TYPE_VALUE_ODESCENT) {
            ret = this->build_by_odescent(data);
        } else if (graph_type_ == GRAPH_TYPE_VALUE_PIPNN) {
            ret = this->build_by_pipnn(data);
        } else {
            throw VsagException(ErrorType::INTERNAL_ERROR, "unknown HGraph graph_type");
        }
    }
    if (use_elp_optimizer_) {
        elp_optimize();
    }
    if (this->mci_parameters_.enabled and
        (using_build_cache or graph_type_ != GRAPH_TYPE_VALUE_NSW)) {
        CHECK_ARGUMENT(!ret.empty() || total_count_.load() <= static_cast<uint64_t>(nodes),
                       "MCI build requires dense input IDs");
        this->build_mci_clique_index(ret.empty() ? this->get_data(data) : nullptr);
    }
    if (use_d2graph_) {
        const bool complete = ret.empty() && GetNumElements() == nodes;
        CHECK_ARGUMENT(complete, "incomplete D2 build");
        std::vector<int> rows(nodes, -1);
        for (int i = 0; i < nodes; ++i) {
            auto id = label_table_->GetIdByLabel(data->GetIds()[i]);
            const bool valid_id = id < nodes && rows[id] == -1;
            CHECK_ARGUMENT(valid_id, "invalid D2 label mapping");
            rows[id] = i;
        }
        auto d2 = std::make_shared<D2Graph>();
        d2->Train(data->GetFloat32Vectors(), rows, static_cast<int>(dim_), d2_dim_);
        log_hgraph_build(*this, "[hgraph_build] D2 navigation dimension={}", d2->D);
        // Initial PiPNN Add can overlap searches. Publish only the fully trained snapshot.
        std::lock_guard<std::mutex> lock(d2_snapshot_mutex_);
        d2_ = std::move(d2);
    }
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - build_begin)
                              .count();
    log_hgraph_build(*this,
                     "[hgraph_build] build completed nodes={} failed={} duration={}ms",
                     nodes,
                     ret.size(),
                     total_ms);
    return ret;
}

std::vector<int64_t>
HGraph::build_by_odescent(const DatasetPtr& data) {
    return this->build_by_batch_graph(data, false);
}

std::vector<int64_t>
HGraph::build_by_pipnn(const DatasetPtr& data) {
    this->validate_add_data(data);
    if (this->extra_infos_ != nullptr) {
        CHECK_ARGUMENT(data->GetExtraInfos() != nullptr, "extra_infos is nullptr");
        CHECK_ARGUMENT(data->GetExtraInfoSize() == static_cast<int64_t>(this->extra_info_size_),
                       "extra_infos size mismatch");
    }
    return this->build_by_batch_graph(data, true);
}

RaBitQFusedCodeView
HGraph::FusedBatchCodes::View(uint64_t input_idx) const {
    const auto* one_bit_code = codes.data() + input_idx * stride;
    return {one_bit_code, one_bit_code + one_bit_size, clusters[input_idx]};
}

std::vector<int64_t>
HGraph::build_by_batch_graph(const DatasetPtr& data, bool use_pipnn) {
    if (basic_flatten_codes_->GetQuantizerName() != QUANTIZATION_TYPE_VALUE_GDAQ) {
        return build_batch_graph_impl(data, use_pipnn);
    }
    // The initial PiPNN batch in either mode owns the whole label space. Protect
    // validation through publication or rollback without a per-row reservation
    // table. Do not hold the label lock across code writes or graph construction.
    struct InitialLabels {
        HGraph& graph;
        bool active;
        InitialLabels(HGraph& owner, bool enabled) : graph(owner), active(enabled) {
            if (active) {
                std::unique_lock lock(graph.label_lookup_mutex_);
                graph.initial_pipnn_labels_pending_ = true;
            }
        }
        ~InitialLabels() {
            if (active) {
                std::unique_lock lock(graph.label_lookup_mutex_);
                graph.initial_pipnn_labels_pending_ = false;
            }
        }
    } labels(*this, use_pipnn);
    const auto begin = total_count_.load();
    try {
        return build_batch_graph_impl(data, use_pipnn);
    } catch (...) {
        // All insertion tasks have drained. Neither the batched nor the sparse
        // writer publishes the range until the entire graph is ready.
        const auto end = total_count_.load();
        {
            std::unique_lock codes_lock(persistent_codes_mutex_);
            for (auto id = begin; id < end; ++id) {
                pending_code_writes_[id] |= INSERT_PENDING;
            }
        }
        // Release the codes lock before retirement acquires the label lock.
        for (auto id = begin; id < end; ++id) {
            retire_gdaq_row(id);
        }
        throw;
    }
}

std::vector<int64_t>
HGraph::build_batch_graph_impl(const DatasetPtr& data, bool use_pipnn) {
    std::vector<int64_t> failed_ids;

    auto pipnn_parameter = this->pipnn_param_;
    if (use_pipnn) {
        pipnn_parameter.alpha = this->alpha_;
        pipnn_parameter.duplicate_distance_threshold = this->duplicate_distance_threshold_;
        pipnn_parameter.Validate(bottom_graph_->MaximumDegree());
    }
    auto total = data->GetNumElements();
    const auto* labels = data->GetIds();
    const auto* vectors = get_data(data);
    const auto* extra_infos = data->GetExtraInfos();
    const auto* attr_sets = data->GetAttributeSets();
    const auto* source_id = data->GetSourceID();
    Vector<int64_t> valid_indices(allocator_);
    const bool labels_are_strictly_increasing =
        total <= 1 or std::adjacent_find(labels, labels + total, [](LabelType lhs, LabelType rhs) {
                          return lhs >= rhs;
                      }) == labels + total;
    UnorderedSet<LabelType> seen_labels(allocator_);
    if (not labels_are_strictly_increasing) {
        seen_labels.reserve(static_cast<uint64_t>(total));
    }
    for (int64_t i = 0; i < total; ++i) {
        auto label = labels[i];
        const bool is_duplicate =
            not labels_are_strictly_increasing and not seen_labels.emplace(label).second;
        if (this->label_table_->CheckLabel(label) or is_duplicate) {
            failed_ids.emplace_back(label);
            continue;
        }
        valid_indices.emplace_back(i);
    }
    if (use_pipnn) {
        CHECK_ARGUMENT(valid_indices.size() <= std::numeric_limits<InnerIdType>::max(),
                       "PiPNN point count exceeds the internal ID limit");
    }

    auto inner_ids = this->get_unique_inner_ids(static_cast<InnerIdType>(valid_indices.size()));
    auto current_count = total_count_.load();
    uint64_t new_ids_count = 0;
    for (auto inner_id : inner_ids) {
        if (inner_id >= current_count) {
            ++new_ids_count;
        }
    }
    Vector<Vector<InnerIdType>> route_graph_ids(allocator_);
    const bool use_precise_for_build =
        this->has_precise_reorder() &&
        !(use_pipnn && pipnn_param_.incremental_add && build_by_base_);
    auto need_sq8_build_data =
        !(use_pipnn && (pipnn_param_.add_use_codes || pipnn_param_.UsesRaBitQ())) &&
        need_temporary_sq8_build_data(this->basic_flatten_codes_, use_precise_for_build);
    FlattenInterfacePtr temporary_sq8_build_data = nullptr;
    if (need_sq8_build_data and raw_vector_ == nullptr) {
        temporary_sq8_build_data =
            make_temporary_sq8_flatten(this->metric_,
                                       this->data_type_,
                                       this->dim_,
                                       static_cast<int64_t>(this->extra_info_size_),
                                       this->thread_pool_,
                                       this->allocator_);
        temporary_sq8_build_data->Train(vectors, total);
    }

    // GDAQ labels must not resolve until both code streams have been written,
    // even when a temporary SQ8 layout drives graph construction.
    const bool gdaq = basic_flatten_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_GDAQ;
    bool defer_persistent_codes = temporary_sq8_build_data != nullptr && !gdaq;
    if (not defer_persistent_codes or this->rabitq_fused_datacell_ != nullptr) {
        this->train_codes_with_dataset(this->sample_train_dataset(data));
    }
    // Validate every encoding before publishing IDs, and retain it for the actual code write.
    auto fused_codes = this->prepare_fused_codes(data);
    this->resize(current_count + new_ids_count);
    if (!gdaq)
        this->total_count_ += new_ids_count;
    const bool all_rows_are_valid =
        valid_indices.size() == static_cast<uint64_t>(total) and not this->using_dedup_storage();
    auto batch_insert_flatten_codes = [&](const FlattenInterfacePtr& flatten) {
        if (flatten == nullptr) {
            return;
        }
        ParallelBatchInsertVector(flatten,
                                  static_cast<InnerIdType>(total),
                                  inner_ids.data(),
                                  this->thread_pool_.get(),
                                  this->build_thread_count_,
                                  [&](InnerIdType begin) { return get_data(data, begin); });
    };
    auto batch_insert_persistent_codes = [&]() {
        batch_insert_flatten_codes(this->basic_flatten_codes_);
        if (has_precise_reorder()) {
            batch_insert_flatten_codes(this->high_precise_codes_);
        }
        if (create_new_raw_vector_) {
            batch_insert_flatten_codes(this->raw_vector_);
        }
    };
    auto insert_persistent_row = [&](int64_t input_idx, InnerIdType inner_id) {
        if (fused_codes != nullptr) {
            const auto view = fused_codes->View(static_cast<uint64_t>(input_idx));
            this->insert_persistent_codes(get_data(data, input_idx), inner_id, &view);
        } else {
            this->insert_persistent_codes(get_data(data, input_idx), inner_id);
        }
    };
    bool persistent_codes_batched = false;
    if (gdaq) {
        // Exclusive build: no labels, routing or logical IDs are published until
        // all streams succeed. A retry must start at the original vector offset.
        const auto base_start = basic_flatten_codes_->TotalCount();
        const auto raw_start = create_new_raw_vector_ ? raw_vector_->TotalCount() : 0;
        try {
            if (all_rows_are_valid) {
                batch_insert_persistent_codes();
            } else {
                for (uint64_t i = 0; i < valid_indices.size(); ++i) {
                    insert_persistent_row(valid_indices[i], inner_ids[i]);
                }
            }
        } catch (...) {
            basic_flatten_codes_->total_count_.store(base_start);
            if (create_new_raw_vector_)
                raw_vector_->total_count_.store(raw_start);
            throw;
        }
        this->total_count_ += new_ids_count;
        persistent_codes_batched = true;
    } else if (not defer_persistent_codes and all_rows_are_valid) {
        batch_insert_persistent_codes();
        persistent_codes_batched = true;
    }
    bool temporary_codes_batched = false;
    if (temporary_sq8_build_data != nullptr and all_rows_are_valid) {
        batch_insert_flatten_codes(temporary_sq8_build_data);
        temporary_codes_batched = true;
    }
    if (!gdaq && !this->using_dedup_storage()) {
        this->PublishThroughTotalCount();
    }
    Vector<std::pair<InnerIdType, int64_t>> deferred_code_ids(allocator_);
    Vector<const void*> pipnn_vectors(allocator_);
    if (use_pipnn) {
        pipnn_vectors.reserve(valid_indices.size());
    }
    for (InnerIdType cur_size = 0; cur_size < valid_indices.size(); ++cur_size) {
        auto i = valid_indices[cur_size];
        auto label = labels[i];
        InnerIdType inner_id = inner_ids.at(cur_size);
        std::unique_lock<std::shared_mutex> label_lock(label_lookup_mutex_, std::defer_lock);
        if (gdaq) {
            label_lock.lock();
        }
        this->label_table_->Insert(inner_id, label);
        if (rabitq_fused_datacell_ && pipnn_param_.UsesRaBitQ()) {
            rabitq_fused_datacell_->SetLabel(inner_id, label);
        }
        // Persist source_id alongside label so day2 ExportCache produces a
        // non-empty source_id_table_. Same array-indexing semantics as Add().
        if (source_id != nullptr && not source_id[i].empty()) {
            this->label_table_->InsertSourceId(inner_id, source_id[i]);
        }
        if (label_lock.owns_lock()) {
            label_lock.unlock();
        }
        if (defer_persistent_codes) {
            deferred_code_ids.emplace_back(inner_id, i);
        } else if (!gdaq && !persistent_codes_batched && !this->using_dedup_storage()) {
            insert_persistent_row(i, inner_id);
        }
        if (temporary_sq8_build_data != nullptr and not temporary_codes_batched) {
            temporary_sq8_build_data->InsertVector(get_data(data, i), inner_id);
        }
        if (use_pipnn and this->extra_infos_ != nullptr) {
            const auto* extra_info = extra_infos + i * extra_info_size_;
            this->extra_infos_->InsertExtraInfo(extra_info, inner_id);
        }
        if (use_pipnn and attr_sets != nullptr and this->use_attribute_filter_) {
            this->attr_filter_index_->Insert(attr_sets[i], inner_id);
        }
        if (use_pipnn) {
            pipnn_vectors.emplace_back(
                static_cast<const void*>(get_data(data, static_cast<uint32_t>(i))));
        }
        auto level = this->get_random_level() - 1;
        if (level >= 0) {
            if (level >= static_cast<int>(route_graph_ids.size()) || route_graph_ids.empty()) {
                for (auto k = static_cast<int>(route_graph_ids.size()); k <= level; ++k) {
                    route_graph_ids.emplace_back(allocator_);
                }
                entry_point_id_ = inner_id;
            }
            for (int j = 0; j <= level; ++j) {
                route_graph_ids[j].emplace_back(inner_id);
            }
        }
    }

    if (this->rabitq_fused_datacell_ != nullptr && !pipnn_param_.UsesRaBitQ() &&
        all_rows_are_valid && !inner_ids.empty()) {
        const bool use_parallel = this->thread_pool_ != nullptr and
                                  this->build_thread_count_ > 1 and
                                  not this->thread_pool_->IsCurrentThread();
        const auto worker_count =
            use_parallel ? std::min<uint64_t>(this->build_thread_count_, inner_ids.size()) : 1;
        const auto batch_size = (inner_ids.size() + worker_count - 1) / worker_count;
        std::vector<std::future<void>> futures;
        HGraphBuildTaskGuard future_guard(futures, use_parallel ? worker_count : 0);
        for (uint64_t begin = 0; begin < inner_ids.size(); begin += batch_size) {
            const auto end = std::min<uint64_t>(begin + batch_size, inner_ids.size());
            auto publish_batch = [this, data, &inner_ids, &fused_codes, begin, end]() {
                for (uint64_t i = begin; i < end; ++i) {
                    if (fused_codes != nullptr) {
                        const auto view = fused_codes->View(i);
                        this->rabitq_fused_datacell_->SetNodeCodes(
                            inner_ids[i],
                            label_table_->GetLabelById(inner_ids[i]),
                            view.cluster_id,
                            view.one_bit_code,
                            view.supplement_code);
                    } else {
                        this->sync_fused_node_codes(inner_ids[i],
                                                    get_data(data, static_cast<int64_t>(i)));
                    }
                }
            };
            if (use_parallel) {
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(std::move(publish_batch)));
            } else {
                publish_batch();
            }
        }
        wait_all_futures(futures);
        // The common case no longer needs a second full code buffer while PiPNN builds its graph.
        fused_codes.reset();
    }

    auto build_data = PiPNNAdd::DistanceCodes(*this);
    if (need_sq8_build_data) {
        build_data = raw_vector_ != nullptr ? raw_vector_ : temporary_sq8_build_data;
    }
    auto materialize_storage = [this, data, &inner_ids, &valid_indices]() {
        materialize_pipnn_storage(
            inner_ids,
            valid_indices,
            bottom_graph_,
            *code_slot_map_,
            allocator_,
            thread_pool_.get(),
            build_thread_count_,
            [this](CodeSlotIdType capacity) { this->ensure_physical_code_capacity(capacity); },
            [this, data](int64_t row, CodeSlotIdType slot) {
                this->insert_persistent_codes_to_slot(get_data(data, row), slot);
            });
    };
    if (use_pipnn) {
        const bool half_input = this->data_type_ == DataTypes::DATA_TYPE_FP16 ||
                                this->data_type_ == DataTypes::DATA_TYPE_BF16;
        // Keep borrowed half rows in their native format throughout graph building.
        Vector<const float*> pipnn_f32_vectors(allocator_);
        Vector<const uint16_t*> pipnn_half_vectors(allocator_);
        if (half_input) {
            pipnn_half_vectors.reserve(pipnn_vectors.size());
            for (const auto* vec : pipnn_vectors) {
                pipnn_half_vectors.emplace_back(static_cast<const uint16_t*>(vec));
            }
        } else {
            pipnn_f32_vectors.reserve(pipnn_vectors.size());
            for (const auto* vec : pipnn_vectors) {
                pipnn_f32_vectors.emplace_back(static_cast<const float*>(vec));
            }
        }
        PiPNNGraphBuilder pipnn_builder(pipnn_parameter,
                                        static_cast<uint64_t>(this->dim_),
                                        this->metric_,
                                        this->allocator_,
                                        this->thread_pool_.get(),
                                        this->build_thread_count_);
        if (pipnn_parameter.UsesRaBitQ()) {
            pipnn_builder.SetBuildCodes(*basic_flatten_codes_);
        }
        if (pipnn_parameter.incremental_add) {
            auto incremental = std::make_unique<PiPNNAdd>();
            if (auto exact = PiPNNAdd::ExactStore(*this); !pipnn_param_.add_use_codes && exact) {
                // Build consumes original inputs, including when query-code writes are deferred.
                Vector<const float*> by_id(current_count + new_ids_count, nullptr, allocator_);
                for (size_t i = 0; i < inner_ids.size(); ++i) {
                    by_id[inner_ids[i]] = pipnn_f32_vectors[i];
                }
                pipnn_builder.UpdateFromSharedRows(
                    bottom_graph_, inner_ids, by_id, incremental->state);
                incremental->exact_rows = std::make_unique<HGraphPiPNNRows>(std::move(exact));
            } else {
                pipnn_builder.Update(
                    bottom_graph_, inner_ids, pipnn_f32_vectors, incremental->state);
            }
            pipnn_add_ = std::move(incremental);
        } else if (half_input) {
            pipnn_builder.Build(bottom_graph_, inner_ids, pipnn_half_vectors, data_type_);
        } else {
            std::vector<std::string> pipnn_sources;
            if (source_id != nullptr) {
                pipnn_sources.reserve(valid_indices.size());
                for (const auto index : valid_indices) {
                    pipnn_sources.emplace_back(source_id[index]);
                }
            }
            const auto imported_snapshot = cache_->pipnn;
            auto refresh_cache_memory = [&]() {
                pipnn_cache_memory_.store(
                    cache_->pipnn == nullptr ? 0 : cache_->pipnn->GetMemoryUsage(),
                    std::memory_order_release);
                mark_memory_usage_dirty();
            };
            try {
                pipnn_builder.Build(bottom_graph_,
                                    inner_ids,
                                    pipnn_f32_vectors,
                                    source_id == nullptr ? nullptr : &pipnn_sources,
                                    imported_snapshot.get(),
                                    &cache_->pipnn);
            } catch (...) {
                refresh_cache_memory();
                throw;
            }
            refresh_cache_memory();
            if (imported_snapshot != nullptr) {
                build_cache_hit_nodes_ = cache_->pipnn == nullptr ? 0 : cache_->pipnn->reused_rows;
                build_cache_missed_nodes_ = inner_ids.size() - build_cache_hit_nodes_;
                build_cache_hit_rate_ = inner_ids.empty()
                                            ? 0.0F
                                            : static_cast<float>(build_cache_hit_nodes_) /
                                                  static_cast<float>(inner_ids.size());
            }
        }
        if (this->using_dedup_storage() and not defer_persistent_codes) {
            materialize_storage();
        }
        if (this->support_duplicate_) {
            DuplicateGroupResolver resolver(bottom_graph_.get(), allocator_);
            entry_point_id_ = resolver.Resolve(entry_point_id_);
            for (auto& route_graph_id : route_graph_ids) {
                for (auto& id : route_graph_id) {
                    id = resolver.Resolve(id);
                }
                std::sort(route_graph_id.begin(), route_graph_id.end());
                route_graph_id.erase(std::unique(route_graph_id.begin(), route_graph_id.end()),
                                     route_graph_id.end());
            }
        }
    } else {
        odescent_param_->max_degree = bottom_graph_->MaximumDegree();
        ODescent odescent_builder(
            odescent_param_, build_data, allocator_, this->thread_pool_.get());
        odescent_builder.Build();
        odescent_builder.SaveGraph(bottom_graph_);
    }

    auto route_odescent_param = this->odescent_param_;
    if (route_odescent_param == nullptr) {
        route_odescent_param = std::make_shared<ODescentParameter>();
    }
    for (auto& route_graph_id : route_graph_ids) {
        auto current_route_odescent_param =
            use_pipnn ? std::make_shared<ODescentParameter>(*route_odescent_param)
                      : route_odescent_param;
        current_route_odescent_param->max_degree = bottom_graph_->MaximumDegree() / 2;
        ODescent sparse_odescent_builder(
            current_route_odescent_param, build_data, allocator_, this->thread_pool_.get());
        auto graph = this->generate_one_route_graph();
        sparse_odescent_builder.BuildRouteGraph(
            route_graph_id, graph, use_pipnn ? this->build_thread_count_ : 1);
        this->route_graphs_.emplace_back(graph);
    }
    // The level walk above is the only place that selects an entry point, and a fixed-seed
    // sampler can draw level zero for every node (the standard library maps the draws to
    // uniforms). Fall back to the first inserted id, a node of the bottom graph just saved.
    // The guard preserves a higher-level entry point and keeps front() safe for an empty batch.
    if (entry_point_id_ == INVALID_ENTRY_POINT and not inner_ids.empty()) {
        entry_point_id_ = inner_ids.front();
    }

    if (defer_persistent_codes) {
        build_data.reset();
        temporary_sq8_build_data.reset();
        if (this->rabitq_fused_datacell_ == nullptr) {
            this->train_codes_with_dataset(this->sample_train_dataset(data));
        }
        if (this->using_dedup_storage()) {
            materialize_storage();
        } else if (all_rows_are_valid) {
            batch_insert_persistent_codes();
        } else {
            for (const auto& [inner_id, local_idx] : deferred_code_ids) {
                insert_persistent_row(local_idx, inner_id);
            }
        }
    }
    if (gdaq || this->using_dedup_storage()) {
        // All logical IDs now have complete codes, labels and any required slot mapping.
        this->PublishThroughTotalCount();
    }
    return failed_ids;
}

std::vector<int64_t>
HGraph::Add(const DatasetPtr& data) {
    if (graph_type_ == GRAPH_TYPE_VALUE_PIPNN) {
        std::unique_lock<std::mutex> initial_build_lock(pipnn_initial_build_mutex_);
        if (this->total_count_.load() == 0) {
            return this->Build(data);
        }
        CHECK_ARGUMENT(!use_d2graph_, "D2Graph is read-only after build");
        if (pipnn_add_) {
            return pipnn_add_->Add(*this, data);
        }
    }
    return this->add_impl(data);
}

std::vector<int64_t>
HGraph::add_impl(const DatasetPtr& data) {
    // Match FORCE_REMOVE: acquire mutation serialization before pinning vector IDs.
    // Reversing these locks could block a remover that needs to reacquire its write lock.
    std::unique_lock<std::mutex> mci_mutation_lock(this->mci_mutation_mutex_, std::defer_lock);
    if (this->mci_parameters_.enabled) {
        mci_mutation_lock.lock();
    }
    const auto mci_start_total = this->total_count_.load();
    const bool had_mci_clique_index = this->mci_parameters_.enabled and
                                      this->mci_cliques_ != nullptr and
                                      this->mci_cliques_->HasCliqueIndex(mci_start_total);
    std::shared_lock<std::shared_mutex> force_remove_rlock;
    if (this->support_force_remove()) {
        force_remove_rlock = std::shared_lock<std::shared_mutex>(this->force_remove_mutex_);
    }

    this->validate_add_data(data);
    auto context = this->prepare_add_context(data);
    context.fused_codes = this->prepare_fused_codes(data);
    this->prepare_graph_read_codes(data, context);
    Vector<DistanceHeap::DistanceRecord> scores(this->allocator_);
    Vector<InnerIdType> candidate_ids(this->allocator_);
    if (data->GetNumElements() == 1 and had_mci_clique_index and
        this->mci_parameters_.clique_retirement_interval != 0 and not context.use_dedup_storage and
        not this->support_duplicate_ and not this->has_precise_reorder() and
        this->data_type_ == DataTypes::DATA_TYPE_FLOAT and
        this->metric_ == MetricType::METRIC_TYPE_L2SQR and context.graph_read_codes->InMemory() and
        context.graph_read_codes->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32 and
        this->ef_construct_ >= this->mci_parameters_.mcs) {
        // Reserve before assigning an ID. The worker is joined before these buffers go away.
        try {
            scores.reserve(this->ef_construct_);
            candidate_ids.reserve(std::min<uint64_t>(mci_start_total, this->mci_parameters_.mcs));
            context.mci_candidate_scores = &scores;
        } catch (const std::bad_alloc&) {
            // If the second reserve failed, release the first buffer before the fallback search.
            Vector<DistanceHeap::DistanceRecord>(this->allocator_).swap(scores);
        }
    }
    AddBatch batch(allocator_);
    try {
        this->prepare_add_batch(data, false, batch);
        this->prepare_temporary_graph_read_codes(data, context, batch);
        if (had_mci_clique_index) {
            this->mci_cliques_->MarkUnavailable();
        }
        this->insert_add_batch(data, context, batch);
    } catch (...) {
        retire_gdaq_batch(batch);
        throw;
    }
    if (this->mci_parameters_.enabled) {
        // MCI candidate generation enters public search, which pins the force-remove lock.
        // The mutation lock still excludes MCI physical deletion; avoid recursive read locking.
        if (force_remove_rlock.owns_lock()) {
            force_remove_rlock.unlock();
        }
        if (had_mci_clique_index) {
            if (context.mci_candidate_scores != nullptr and batch.rows.size() == 1 and
                batch.rows.front().inner_id == mci_start_total) {
                const auto k = std::min<uint64_t>(mci_start_total, this->mci_parameters_.mcs);
                std::shared_lock label_lock(this->label_lookup_mutex_);
                SelectMciAddCandidates(
                    scores,
                    batch.rows.front().inner_id,
                    k,
                    [&](InnerIdType id) { return this->label_table_->IsRemoved(id); },
                    candidate_ids);
            }
            MciIncrementalAddExecutor(*this).Run(batch, data, std::move(candidate_ids));
            this->mci_cliques_->MarkAvailable(this->total_count_.load());
        } else {
            const void* vectors = nullptr;
            if (mci_start_total == 0 and batch.failed_ids.empty()) {
                vectors = this->get_data(data);
            }
            this->build_mci_clique_index(vectors);
            if (this->support_force_remove()) {
                const auto removed = this->label_table_->GetAllDeletedIds(this->allocator_);
                this->remove_from_mci(removed);
                this->mci_cliques_->MarkAvailable(this->total_count_.load());
            }
        }
        // A per-element Add must not pay the O(total) breakdown; GetMemoryUsage() recalculates.
        this->mark_memory_usage_dirty();
    }
    return batch.failed_ids;
}

void
HGraph::validate_fused_vector_data(const void* input, uint64_t count) const {
    if (this->rabitq_fused_datacell_ == nullptr) {
        return;
    }
    CHECK_ARGUMENT(input != nullptr, "fused RaBitQ base vectors must not be null");
    Vector<float> scratch(allocator_);
    const auto dim = static_cast<uint64_t>(this->dim_);
    const auto bytes =
        (data_type_ == DataTypes::DATA_TYPE_FP16 or data_type_ == DataTypes::DATA_TYPE_BF16)
            ? sizeof(uint16_t)
            : sizeof(float);
    for (uint64_t row = 0; row < count; ++row) {
        const auto* data =
            fused_float_input(static_cast<const uint8_t*>(input) + row * dim * bytes, 1, scratch);
        for (uint64_t d = 0; d < dim; ++d, ++data) {
            if (not IsFiniteRaBitQValue(*data)) {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    "fused RaBitQ base vectors must contain only finite values");
            }
        }
    }
}

std::unique_ptr<HGraph::FusedBatchCodes>
HGraph::prepare_fused_codes(const DatasetPtr& data) const {
    if (this->rabitq_fused_datacell_ == nullptr or this->optimized_build_codes_ != nullptr) {
        return nullptr;
    }
    CHECK_ARGUMENT(rabitq_split_codes_ != nullptr, "fused HGraph lost its RaBitQ split codes");
    auto encoded = std::make_unique<FusedBatchCodes>(this->allocator_);
    const auto count = static_cast<uint64_t>(data->GetNumElements());
    const auto dim = static_cast<uint64_t>(this->dim_);
    encoded->one_bit_size = rabitq_split_codes_->OneBitCodeSize();
    encoded->stride = encoded->one_bit_size + rabitq_split_codes_->SupplementCodeSize();
    if (encoded->stride == 0 or count > std::numeric_limits<uint64_t>::max() / encoded->stride) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "fused batch code buffer size overflow");
    }
    encoded->codes.resize(count * encoded->stride);
    encoded->clusters.resize(count);
    const auto* vectors = static_cast<const uint8_t*>(get_data(data));
    const auto element_bytes =
        (data_type_ == DataTypes::DATA_TYPE_FP16 or data_type_ == DataTypes::DATA_TYPE_BF16)
            ? sizeof(uint16_t)
            : sizeof(float);
    auto encode_range = [&](uint64_t begin, uint64_t end) {
        Vector<float> scratch(allocator_);
        RaBitQEncodeWorkspace workspace(allocator_);
        for (uint64_t row = begin; row < end; ++row) {
            auto* code = encoded->codes.data() + row * encoded->stride;
            CHECK_ARGUMENT(rabitq_split_codes_->EncodeFused(
                               fused_float_input(vectors + row * dim * element_bytes, 1, scratch),
                               code,
                               code + encoded->one_bit_size,
                               &encoded->clusters[row],
                               &workspace),
                           "failed to encode fused RaBitQ node codes");
        }
    };
    // Do not reserve IDs or publish labels until the complete batch is encodable.
    // One task per range avoids a future/allocation for every input vector.
    const auto workers = std::min<uint64_t>(this->build_thread_count_, count);
    if (this->thread_pool_ != nullptr and workers > 1 and
        not this->thread_pool_->IsCurrentThread()) {
        const uint64_t block = (count + workers - 1) / workers;
        std::vector<std::future<void>> futures;
        HGraphBuildTaskGuard guard(futures, workers);
        try {
            for (uint64_t begin = 0; begin < count; begin += block) {
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(
                    encode_range, begin, std::min(count, begin + block)));
            }
        } catch (...) {
            const auto enqueue_exception = std::current_exception();
            // A packaged-task future can become ready before its pool wrapper returns.
            try {
                this->thread_pool_->WaitUntilEmpty();
            } catch (const std::exception& e) {
                logger::error("fused preencoding pool failed while draining: {}", e.what());
            } catch (...) {
                logger::error("fused preencoding pool failed with an unknown exception");
            }
            // Drain every accepted task before releasing the batch buffers. Keep the enqueue
            // error primary, but report any secondary worker/pool failure instead of hiding it.
            try {
                wait_all_futures(futures);
            } catch (const std::exception& e) {
                logger::error("fused preencoding worker failed while draining: {}", e.what());
            } catch (...) {
                logger::error("fused preencoding worker failed with an unknown exception");
            }
            std::rethrow_exception(enqueue_exception);
        }
        wait_all_futures(futures);
    } else {
        encode_range(0, count);
    }
    return encoded;
}

void
HGraph::validate_add_data(const DatasetPtr& data) const {
    if (gdaq_live_.load() >= 0) {
        validate_gdaq_input(data, dim_);
        CHECK_ARGUMENT(data->GetIds() != nullptr, "GDAQ requires vector IDs");
    }
    auto base_dim = data->GetDim();
    if (data_type_ != DataTypes::DATA_TYPE_SPARSE) {
        CHECK_ARGUMENT(base_dim == dim_,
                       fmt::format("base.dim({}) must be equal to index.dim({})", base_dim, dim_));
    }
    const auto* base_data = get_data(data);
    CHECK_ARGUMENT(base_data != nullptr, "base.float_vector is nullptr");
    this->validate_fused_vector_data(static_cast<const float*>(base_data),
                                     static_cast<uint64_t>(data->GetNumElements()));
}

HGraph::AddContext
HGraph::prepare_add_context(const DatasetPtr& data) {
    AddContext context;
    context.use_dedup_storage = this->using_dedup_storage();
    context.need_temporary_sq8_build_data = this->need_temporary_sq8_build_data_for_add();
    // A pool can come from the Resource even when build_thread_count is 1. Gate on the
    // count like the other build steps, so that 1 keeps insertion order deterministic.
    context.use_parallel_add = this->thread_pool_ != nullptr and this->build_thread_count_ > 1;

    if (context.need_temporary_sq8_build_data and this->total_count_ != 0 and
        raw_vector_ == nullptr) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            "adding to a non-empty HGraph that needs temporary SQ8 build data requires raw "
            "vectors");
    }

    {
        std::scoped_lock lock(this->add_mutex_);
        if (this->total_count_ == 0) {
            const bool reuse_fused_codec = this->rabitq_fused_datacell_ != nullptr and
                                           not this->rabitq_fused_datacell_->CodecModel().empty();
            if (reuse_fused_codec) {
                context.train_data = data;
            } else {
                context.train_data = this->sample_train_dataset(data);
                this->train_codes_with_dataset(context.train_data);
            }
        }
    }
    context.first_empty_add = context.train_data != nullptr;
    return context;
}

void
HGraph::assign_batch_levels(Vector<AddRow>& rows) {
    if (rows.empty()) {
        return;
    }
    std::scoped_lock lock(this->add_mutex_);
    for (auto& row : rows) {
        row.level = this->get_random_level() - 1;
    }
}

void
HGraph::complete_gdaq_row(InnerIdType id) {
    std::unique_lock label_lock(label_lookup_mutex_, std::defer_lock);
    std::unique_lock codes_lock(persistent_codes_mutex_, std::defer_lock);
    std::lock(label_lock, codes_lock);
    finish_code_write(id, INSERT_PENDING);
    unpublished_gdaq_labels_.erase(id);
    ++gdaq_live_;
}

void
HGraph::retire_gdaq_row(InnerIdType id) {
    // A pinned deletion reader may call UpdateId. Wait without the outer
    // label lock: RetireReservation synchronizes deletion and storage by ID.
    // Keep the pending marker until the slot is no longer addressable.
    const bool retired = label_table_->RetireReservation(id);
    std::unique_lock label_lock(label_lookup_mutex_);
    unpublished_gdaq_labels_.erase(id);
    delete_count_ += retired;
    PublishNode(id);
}

void
HGraph::retire_gdaq_batch(const AddBatch& batch) {
    // Only retire this batch's unfinished rows after all workers have drained.
    Vector<InnerIdType> inactive(allocator_);
    for (const auto& row : batch.rows) {
        {
            std::shared_lock codes_lock(persistent_codes_mutex_);
            const auto it = pending_code_writes_.find(row.inner_id);
            if (it == pending_code_writes_.end() || !(it->second & INSERT_PENDING)) {
                continue;
            }
        }
        retire_gdaq_row(row.inner_id);
        if (mci_cliques_ && mci_parameters_.enabled)
            inactive.push_back(row.inner_id);
    }
    if (!inactive.empty()) {
        // Delta rows must cover the full reserved range even when Add failed
        // before normal clique maintenance. Failed nodes have no memberships.
        Vector<InnerIdType> no_cliques(allocator_);
        mci_cliques_->CommitDelete(inactive, no_cliques, total_count_.load());
    }
}

HGraph::AddBatch
HGraph::prepare_add_batch(const DatasetPtr& data, bool defer_labels) {
    AddBatch batch(allocator_);
    prepare_add_batch(data, defer_labels, batch);
    return batch;
}

void
HGraph::prepare_add_batch(const DatasetPtr& data, bool defer_labels, AddBatch& batch) {
    const bool track_gdaq = gdaq_live_.load() >= 0;
    std::unordered_set<int64_t> batch_labels;
    auto total = data->GetNumElements();
    const bool publish_after_codes = track_gdaq && !defer_labels;
    if (track_gdaq) {
        batch.rows.reserve(total);
    }
    const auto* labels = data->GetIds();
    const auto* source_id = data->GetSourceID();
    for (int64_t j = 0; j < total; ++j) {
        if (track_gdaq && defer_labels) {
            std::unique_lock label_lock(label_lookup_mutex_);
            if (label_table_->TryGetIdByLabel(labels[j]).first ||
                !pending_pipnn_labels_.insert(labels[j]).second) {
                batch.failed_ids.emplace_back(labels[j]);
                continue;
            }
        } else {
            std::shared_lock label_lock(this->label_lookup_mutex_);
            auto [found, _] = this->label_table_->TryGetIdByLabel(labels[j]);
            if (found || (defer_labels && !batch_labels.insert(labels[j]).second)) {
                batch.failed_ids.emplace_back(labels[j]);
                continue;
            }
        }

        InnerIdType inner_id;
        {
            std::scoped_lock lock(this->add_mutex_);
            inner_id = this->get_unique_inner_ids(1).at(0);
            if (inner_id >= total_count_) {
                this->resize(total_count_.load() + 1);
            }
            // Normal Add may finish out of order. Track every unfinished code slot, including
            // fused records. The exclusive optimized bulk build uses a separate writer.
            if (not this->using_dedup_storage() and (this->rabitq_fused_datacell_ == nullptr or
                                                     this->optimized_build_codes_ == nullptr)) {
                std::unique_lock codes_lock(this->persistent_codes_mutex_);
                this->pending_code_writes_[inner_id] = BASE_CODE |
                                                       (track_gdaq ? INSERT_PENDING : 0) |
                                                       (has_precise_reorder() ? PRECISE_CODE : 0) |
                                                       (raw_vector_ != nullptr ? RAW_CODE : 0);
            }
            if (inner_id >= total_count_) {
                ++total_count_;
                // Deliberately NOT published here: this only reserves the id. The node
                // becomes visible when insert_one_logical_point has written both its codes
                // and its link lists.
            }
        }

        AddRow row;
        row.input_idx = j;
        row.inner_id = inner_id;
        if (publish_after_codes) {
            // Capacity was reserved before assigning IDs, so even a failure on
            // the current row is covered by add_impl's cleanup.
            batch.rows.emplace_back(row);
            // Distance-by-ID and expected-label lookups can bypass graph publication.
            // Finish both streams (and optional raw data) before exposing the label.
            this->insert_persistent_codes(get_data(data, j), inner_id);
            batch.rows.back().codes_ready = true;
        }
        if (!defer_labels) {
            std::unique_lock label_lock(this->label_lookup_mutex_);
            // Another Add or UpdateId may have won the label while we wrote
            // the streams. Retire only our unpublished slot, never the winner.
            if (publish_after_codes && label_table_->TryGetIdByLabel(labels[j]).first) {
                label_lock.unlock();
                retire_gdaq_row(inner_id);
                // The incremental executor will never see this slot, even when it
                // was the only row. Extend the companion before dropping it.
                if (mci_parameters_.enabled && mci_cliques_) {
                    Vector<InnerIdType> inactive(1, inner_id, allocator_);
                    Vector<InnerIdType> no_cliques(allocator_);
                    mci_cliques_->CommitDelete(inactive, no_cliques, total_count_.load());
                }
                batch.rows.pop_back();
                batch.failed_ids.emplace_back(labels[j]);
                continue;
            }
            if (publish_after_codes) {
                unpublished_gdaq_labels_.insert(inner_id);
            }
            this->label_table_->Insert(inner_id, labels[j]);
            // Same array-indexing semantics as build_with_cache().
            if (source_id != nullptr && not source_id[j].empty()) {
                this->label_table_->InsertSourceId(inner_id, source_id[j]);
            }
        }
        if (!publish_after_codes)
            batch.rows.emplace_back(row);
    }

    // Assign all levels up front, in input order, so the value is a pure function of
    // the batch contents rather than of the order workers reach the insert path.
    this->assign_batch_levels(batch.rows);
}

void
HGraph::prepare_graph_read_codes(const DatasetPtr& data, AddContext& context) {
    context.graph_read_codes = this->basic_flatten_codes_;
    if (context.need_temporary_sq8_build_data and context.first_empty_add and
        raw_vector_ == nullptr) {
        context.graph_read_codes =
            make_temporary_sq8_flatten(this->metric_,
                                       this->data_type_,
                                       this->dim_,
                                       static_cast<int64_t>(this->extra_info_size_),
                                       this->thread_pool_,
                                       this->allocator_);
        context.graph_read_codes->Train(get_data(data), data->GetNumElements());
    } else if (context.need_temporary_sq8_build_data and raw_vector_ != nullptr) {
        context.graph_read_codes = raw_vector_;
    } else if (has_precise_reorder() and not build_by_base_) {
        context.graph_read_codes = high_precise_codes_;
    } else if (context.use_dedup_storage and context.first_empty_add) {
        // Keep a logical-id-indexed in-memory flatten during the first build. Using the
        // persistent adapter here would add Resolve and mapped-id copying to the
        // O(N * ef_construction) graph-construction hot path.
        auto hgraph_param = std::dynamic_pointer_cast<HGraphParameter>(this->create_param_ptr_);
        CHECK_ARGUMENT(hgraph_param != nullptr, "HGraphParameter is required for temporary codes");
        context.graph_read_codes =
            make_temporary_flatten_like(hgraph_param->base_codes_param,
                                        this->metric_,
                                        this->data_type_,
                                        this->dim_,
                                        static_cast<int64_t>(this->extra_info_size_),
                                        this->thread_pool_,
                                        this->allocator_);
        context.graph_read_codes->Train(get_data(context.train_data),
                                        context.train_data->GetNumElements());
    }
}

void
HGraph::prepare_temporary_graph_read_codes(const DatasetPtr& data,
                                           const AddContext& context,
                                           const AddBatch& batch) {
    if (not this->graph_read_codes_is_temporary(context)) {
        return;
    }
    for (const auto& row : batch.rows) {
        context.graph_read_codes->InsertVector(get_data(data, row.input_idx), row.inner_id);
    }
}

void
HGraph::insert_add_batch(const DatasetPtr& data, const AddContext& context, const AddBatch& batch) {
    // A worker must not submit and join nested tasks on the same pool.
    const bool effective_parallel =
        context.use_parallel_add and not this->thread_pool_->IsCurrentThread();
    std::vector<std::future<void>> futures;
    HGraphBuildTaskGuard future_guard(
        futures, effective_parallel ? static_cast<uint64_t>(batch.rows.size()) : 0);

    this->prepare_build_codes(data, batch.rows);

    const auto* extra_infos = data->GetExtraInfos();
    const auto* attr_sets = data->GetAttributeSets();

    auto add_func = [&](const void* vector_data,
                        AddRow row,
                        const char* extra_info,
                        const AttributeSet* attrs) -> void {
        if (this->extra_infos_ != nullptr) {
            this->extra_infos_->InsertExtraInfo(extra_info, row.inner_id);
        }
        if (attrs != nullptr and this->use_attribute_filter_) {
            this->attr_filter_index_->Insert(*attrs, row.inner_id);
        }
        this->insert_one_logical_point(vector_data, row, context);
        if (row.codes_ready) {
            // GDAQ writes codes before enqueue. A rejected or throwing worker must
            // leave a durable hole even if a later Add raises the scan watermark.
            complete_gdaq_row(row.inner_id);
        }
    };

    for (const auto& row : batch.rows) {
        const auto* extra_info =
            extra_infos == nullptr ? nullptr : extra_infos + row.input_idx * extra_info_size_;
        const AttributeSet* cur_attr_set = nullptr;
        if (attr_sets != nullptr) {
            cur_attr_set = attr_sets + row.input_idx;
        }
        if (effective_parallel) {
            auto future = this->thread_pool_->GeneralEnqueue(
                add_func, get_data(data, row.input_idx), row, extra_info, cur_attr_set);
            futures.emplace_back(std::move(future));
        } else {
            add_func(get_data(data, row.input_idx), row, extra_info, cur_attr_set);
        }
    }
    if (effective_parallel) {
        wait_all_futures(futures);
    }
}

bool
HGraph::graph_read_codes_is_temporary(const AddContext& context) const {
    return context.graph_read_codes != nullptr and
           context.graph_read_codes != basic_flatten_codes_ and
           context.graph_read_codes != high_precise_codes_ and
           context.graph_read_codes != raw_vector_;
}

void
HGraph::insert_persistent_codes(const void* data,
                                InnerIdType inner_id,
                                const RaBitQFusedCodeView* preencoded) {
    std::shared_lock<std::shared_mutex> add_lock;
    if (not this->support_force_remove()) {
        add_lock = std::shared_lock<std::shared_mutex>(this->add_mutex_);
    }
    std::unique_lock<std::shared_mutex> codes_lock(this->persistent_codes_mutex_);
    this->insert_persistent_codes_unlocked(data, inner_id, preencoded);
}

void
HGraph::finish_code_write(InnerIdType inner_id, uint8_t code) {
    auto it = this->pending_code_writes_.find(inner_id);
    if (it != this->pending_code_writes_.end()) {
        it.value() &= ~code;
        if (it->second == 0) {
            this->pending_code_writes_.erase(it);
        }
    }
}

void
HGraph::insert_persistent_codes_unlocked(const void* data,
                                         InnerIdType inner_id,
                                         const RaBitQFusedCodeView* preencoded) {
    this->basic_flatten_codes_->InsertVector(data, inner_id);
    if (preencoded != nullptr) {
        // InsertVector above advances the flatten count; fused storage owns the actual bytes.
        this->rabitq_fused_datacell_->SetNodeCodes(inner_id,
                                                   label_table_->GetLabelById(inner_id),
                                                   preencoded->cluster_id,
                                                   preencoded->one_bit_code,
                                                   preencoded->supplement_code);
    } else if (!(optimized_build_codes_ && pipnn_param_.UsesRaBitQ())) {
        this->sync_fused_node_codes(inner_id, data);
    }
    this->finish_code_write(inner_id,
                            BASE_CODE | (raw_vector_ == basic_flatten_codes_ ? RAW_CODE : 0));
    if (has_precise_reorder()) {
        this->high_precise_codes_->InsertVector(data, inner_id);
        this->finish_code_write(inner_id,
                                PRECISE_CODE | (raw_vector_ == high_precise_codes_ ? RAW_CODE : 0));
    }
    if (create_new_raw_vector_) {
        raw_vector_->InsertVector(data, inner_id);
        this->finish_code_write(inner_id, RAW_CODE);
    }
}
void
HGraph::insert_fused_optimized_build_codes(const void* data, InnerIdType inner_id) {
    CHECK_ARGUMENT(
        this->rabitq_fused_datacell_ != nullptr and this->optimized_build_codes_ != nullptr,
        "fused optimized build is not active");
    this->basic_flatten_codes_->InsertVector(data, inner_id);
    this->sync_fused_node_codes(inner_id, data);

    // Fused HGraph always reorders from the base code. Keep the fallback guarded so an internal
    // parameter configuration cannot silently skip auxiliary storage.
    if (has_precise_reorder() or create_new_raw_vector_) {
        std::unique_lock<std::shared_mutex> codes_lock(this->persistent_codes_mutex_);
        if (has_precise_reorder()) {
            this->high_precise_codes_->InsertVector(data, inner_id);
        }
        if (create_new_raw_vector_) {
            this->raw_vector_->InsertVector(data, inner_id);
        }
    }
}

void
HGraph::sync_fused_node_codes(InnerIdType inner_id, const void* data, bool replacing) {
    if (rabitq_fused_datacell_ == nullptr) {
        return;
    }
    CHECK_ARGUMENT(rabitq_split_codes_ != nullptr, "fused HGraph lost its RaBitQ split codes");
    const auto label = label_table_->GetLabelById(inner_id);
    ByteBuffer one_bit(rabitq_split_codes_->OneBitCodeSize(), allocator_);
    ByteBuffer supplement(rabitq_split_codes_->SupplementCodeSize(), allocator_);
    uint32_t cluster_id = 0;
    Vector<float> scratch(allocator_);
    CHECK_ARGUMENT(
        rabitq_split_codes_->EncodeFused(
            fused_float_input(data, 1, scratch), one_bit.data, supplement.data, &cluster_id),
        "failed to encode fused RaBitQ node codes");
    rabitq_fused_datacell_->SetNodeCodes(
        inner_id, label, cluster_id, one_bit.data, supplement.data, replacing);
}

void
HGraph::insert_persistent_codes_to_slot(const void* data, CodeSlotIdType code_slot_id) {
    InsertVectorToCodeSlot(this->basic_flatten_codes_, data, code_slot_id);
    if (has_precise_reorder()) {
        InsertVectorToCodeSlot(this->high_precise_codes_, data, code_slot_id);
    }
    if (create_new_raw_vector_) {
        InsertVectorToCodeSlot(this->raw_vector_, data, code_slot_id);
    }
}

// Adding one logical point is split into probe and publish phases. The publish_* helpers commit
// the probe result by binding deduplicated storage, updating duplicate tracking, or inserting a
// unique point into the graph.
bool
HGraph::insert_one_logical_point(const void* data, const AddRow& row, const AddContext& context) {
    const auto inner_id = row.inner_id;
    const auto level = row.level;
    this->prepare_codes_before_probe_if_needed(data, row, context);

    auto make_search_param = [&]() {
        InnerSearchParam param;
        param.topk = 1;
        param.ep = this->entry_point_id_;
        param.ef = 1;
        param.is_inner_id_allowed = nullptr;
        return param;
    };

    std::unique_lock<std::shared_mutex> add_lock(this->add_mutex_);
    auto needs_update_structure = this->unique_add_needs_structure_update(level);
    if (not needs_update_structure) {
        add_lock.unlock();
    }

    auto rlock = this->acquire_global_read_lock();

    auto param = make_search_param();
    auto probe = this->probe_graph_for_add(data, level, inner_id, param, context);
    if (context.mci_candidate_scores != nullptr and probe.neighbors != nullptr and
        not probe.neighbors->Empty() and
        probe.neighbors->Size() <= context.mci_candidate_scores->capacity()) {
        const auto* records = probe.neighbors->GetData();
        context.mci_candidate_scores->assign(records, records + probe.neighbors->Size());
    }
    if (this->publish_duplicate_if_found(probe, inner_id, context)) {
        // The duplicate still consumed an inner id and was fully ingested (its storage was
        // published above), so it must count as visible; otherwise the visibility mark lags
        // the reserved range and GetNumElements() under-reports.
        this->PublishNode(inner_id);
        return false;
    }

    if (this->unique_add_needs_structure_update(level)) {
        rlock.unlock();
        {
            std::scoped_lock<std::shared_mutex> wlock(this->global_mutex_);
            this->publish_unique_under_unique_global_lock(
                data, level, inner_id, param, probe, context);
        }
        this->PublishNode(inner_id);
        return true;
    }

    this->publish_unique_under_shared_global_lock(
        data, level, inner_id, param, probe, context, rlock);
    this->PublishNode(inner_id);
    return true;
}

void
HGraph::prepare_codes_before_probe_if_needed(const void* data,
                                             const AddRow& row,
                                             const AddContext& context) {
    if (!row.codes_ready && this->should_insert_codes_before_probe(context.use_dedup_storage)) {
        if (context.fused_codes != nullptr) {
            const auto view = context.fused_codes->View(static_cast<uint64_t>(row.input_idx));
            this->insert_persistent_codes(data, row.inner_id, &view);
        } else {
            this->insert_persistent_codes(data, row.inner_id);
        }
    }
}

void
HGraph::publish_duplicate_storage_if_needed(InnerIdType group_id,
                                            InnerIdType duplicate_id,
                                            const AddContext& context) {
    if (context.use_dedup_storage) {
        auto code_slot_id = this->code_slot_map_->Resolve(group_id);
        this->code_slot_map_->PublishSlot(duplicate_id, code_slot_id);
    }
}

bool
HGraph::publish_duplicate_if_found(const GraphAddProbeResult& probe,
                                   InnerIdType inner_id,
                                   const AddContext& context) {
    if (probe.duplicate_id < 0) {
        return false;
    }
    auto group_id = static_cast<InnerIdType>(probe.duplicate_id);
    auto duplicate_id = inner_id;
    this->publish_duplicate_storage_if_needed(group_id, duplicate_id, context);
    this->publish_duplicate_to_tracker(group_id, duplicate_id);
    return true;
}

void
HGraph::publish_unique_storage_if_needed(const void* data,
                                         InnerIdType inner_id,
                                         const AddContext& context) {
    if (not context.use_dedup_storage) {
        return;
    }
    auto code_slot_id = this->code_slot_map_->AllocateSlot();
    this->ensure_physical_code_capacity_unlocked(code_slot_id + 1);
    this->insert_persistent_codes_to_slot(data, code_slot_id);
    this->code_slot_map_->PublishSlot(inner_id, code_slot_id);
}

void
HGraph::publish_unique_storage_if_needed(const void* data,
                                         InnerIdType inner_id,
                                         const AddContext& context,
                                         std::shared_lock<std::shared_mutex>& read_lock) {
    if (not context.use_dedup_storage) {
        return;
    }
    auto code_slot_id = this->code_slot_map_->AllocateSlot();
    if (this->physical_code_capacity_.load(std::memory_order_acquire) < code_slot_id + 1) {
        read_lock.unlock();
        this->ensure_physical_code_capacity(code_slot_id + 1);
        read_lock.lock();
    }
    this->insert_persistent_codes_to_slot(data, code_slot_id);
    this->code_slot_map_->PublishSlot(inner_id, code_slot_id);
}

bool
HGraph::unique_add_needs_structure_update(int level) const {
    return this->bottom_graph_->TotalCount() == 0 ||
           level >= static_cast<int>(this->route_graphs_.size());
}

void
HGraph::ensure_route_graphs_for_level(int level) {
    for (auto j = static_cast<int>(this->route_graphs_.size()); j <= level; ++j) {
        this->route_graphs_.emplace_back(this->generate_one_route_graph());
    }
}

void
HGraph::publish_unique_under_shared_global_lock(const void* data,
                                                int level,
                                                InnerIdType inner_id,
                                                InnerSearchParam& param,
                                                const GraphAddProbeResult& probe,
                                                const AddContext& context,
                                                std::shared_lock<std::shared_mutex>& read_lock) {
    this->publish_unique_storage_if_needed(data, inner_id, context, read_lock);
    this->publish_unique_to_graphs(data, level, inner_id, param, probe, context);
}

void
HGraph::publish_unique_under_unique_global_lock(const void* data,
                                                int level,
                                                InnerIdType inner_id,
                                                InnerSearchParam& param,
                                                const GraphAddProbeResult& probe,
                                                const AddContext& context) {
    auto should_update_entry_point = this->unique_add_needs_structure_update(level);
    this->ensure_route_graphs_for_level(level);
    this->publish_unique_storage_if_needed(data, inner_id, context);
    this->publish_unique_to_graphs(data, level, inner_id, param, probe, context);
    if (should_update_entry_point) {
        // Only move the entry point once the node's codes and links are published: publishing
        // no longer takes the node's own lock, so nothing may reach it before its link lists
        // are written.
        this->entry_point_id_ = inner_id;
    }
}

void
HGraph::publish_unique_to_graphs(const void* data,
                                 int level,
                                 InnerIdType inner_id,
                                 InnerSearchParam& param,
                                 const GraphAddProbeResult& probe,
                                 const AddContext& context) {
    this->publish_unique_to_bottom_graph(inner_id, probe.neighbors, context.graph_read_codes);
    this->publish_unique_to_route_graphs(data, level, inner_id, param, context.graph_read_codes);
}

HGraph::GraphAddProbeResult
HGraph::probe_graph_for_add(const void* data,
                            int level,
                            InnerIdType inner_id,
                            InnerSearchParam& param,
                            const AddContext& context) const {
    const auto& flatten_codes = context.graph_read_codes;
    DistHeapPtr result = nullptr;
    const auto build_computer = this->make_build_computer(data, inner_id);

    // Bottom-only rows sharing their beam with MCI start at the HGraph entry point.
    // Upper-layer insertions still descend greedily before the construction search.
    const auto top = context.mci_candidate_scores != nullptr and level < 0
                         ? level
                         : static_cast<int64_t>(this->route_graphs_.size()) - 1;
    for (auto j = top; j > level; --j) {
        result = this->search_graph_for_build(
            data, route_graphs_[j], flatten_codes, param, build_computer);
        if (not result->Empty()) {
            param.ep = result->Top().second;
        }
    }

    param.ef = this->ef_construct_;
    param.topk = static_cast<int64_t>(ef_construct_);
    if (this->support_duplicate_) {
        param.find_duplicate = true;
        param.duplicate_query_id =
            this->using_dedup_storage() or this->rabitq_fused_datacell_ != nullptr
                ? std::numeric_limits<InnerIdType>::max()
                : inner_id;
        param.duplicate_distance_threshold = this->duplicate_distance_threshold_;
    }

    if (bottom_graph_->TotalCount() != 0) {
        result = this->search_graph_for_build(
            data, this->bottom_graph_, flatten_codes, param, build_computer);
        if (this->support_duplicate_ && param.duplicate_id >= 0) {
            return GraphAddProbeResult{nullptr, param.duplicate_id};
        }
        auto filtered_result = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
        while (not result->Empty()) {
            auto [dist, id] = result->Top();
            result->Pop();
            if (id != inner_id) {
                filtered_result->Push(dist, id);
            }
        }
        return GraphAddProbeResult{filtered_result, -1};
    }
    return GraphAddProbeResult{};
}

void
HGraph::publish_unique_to_bottom_graph(InnerIdType inner_id,
                                       const DistHeapPtr& neighbors,
                                       const FlattenInterfacePtr& flatten_codes) {
    // No lock on inner_id: it has not been published to the graph yet, so no other thread
    // can reach it (entry_point_id_ is updated only after this returns). Only its own
    // slots are written here; the neighbour locks taken inside mutually_connect_new_element
    // protect the existing nodes it links back from.
    if (neighbors != nullptr and not neighbors->Empty()) {
        mutually_connect_new_element(inner_id,
                                     neighbors,
                                     this->bottom_graph_,
                                     flatten_codes,
                                     neighbors_mutex_,
                                     allocator_,
                                     alpha_,
                                     &adaptive_pruning_,
                                     /*ensure_incoming=*/true);
        return;
    }
    bottom_graph_->InsertNeighborsById(inner_id, Vector<InnerIdType>(allocator_));
}

void
HGraph::publish_unique_to_route_graphs(const void* data,
                                       int level,
                                       InnerIdType inner_id,
                                       InnerSearchParam& param,
                                       const FlattenInterfacePtr& flatten_codes) {
    DistHeapPtr result = nullptr;
    const auto build_computer = this->make_build_computer(data, inner_id);

    FlattenDistanceProvider stored_distances(flatten_codes, nullptr);
    std::optional<PiPNNRouteDistanceProvider> raw_query_distances;
    if (pipnn_add_ && !pipnn_param_.add_use_codes && !flatten_codes->SupportSplitCodeStorage() &&
        GetBaseQuantizerName(flatten_codes->GetQuantizerName()) == QUANTIZATION_TYPE_VALUE_RABITQ) {
        raw_query_distances.emplace(
            pipnn_add_->state, flatten_codes, inner_id, pipnn_add_->exact_rows.get());
    }
    const DistanceProviderForGraph& distances =
        raw_query_distances ? static_cast<const DistanceProviderForGraph&>(*raw_query_distances)
                            : static_cast<const DistanceProviderForGraph&>(stored_distances);
    for (int64_t j = 0; j <= level; ++j) {
        if (route_graphs_[j]->TotalCount() != 0) {
            result = this->search_graph_for_build(
                data, route_graphs_[j], flatten_codes, param, build_computer);
            auto filtered_result = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
            while (not result->Empty()) {
                auto [dist, id] = result->Top();
                result->Pop();
                if (id != inner_id) {
                    filtered_result->Push(dist, id);
                }
            }
            if (not filtered_result->Empty()) {
                mutually_connect_new_element(inner_id,
                                             filtered_result,
                                             route_graphs_[j],
                                             distances,
                                             neighbors_mutex_,
                                             allocator_,
                                             alpha_);
            } else {
                route_graphs_[j]->InsertNeighborsById(inner_id, Vector<InnerIdType>(allocator_));
            }
        } else {
            route_graphs_[j]->InsertNeighborsById(inner_id, Vector<InnerIdType>(allocator_));
        }
    }
}

void
HGraph::ensure_physical_code_capacity(CodeSlotIdType required_capacity) {
    if (not this->using_dedup_storage()) {
        return;
    }
    if (this->physical_code_capacity_.load(std::memory_order_acquire) >= required_capacity) {
        return;
    }
    std::scoped_lock resize_lock(this->physical_code_resize_mutex_);
    if (this->physical_code_capacity_.load(std::memory_order_acquire) >= required_capacity) {
        return;
    }
    this->physical_code_resize_pending_.store(true, std::memory_order_release);
    struct PendingResetGuard {
        std::atomic<bool>& pending;
        ~PendingResetGuard() {
            pending.store(false, std::memory_order_release);
        }
    } pending_reset{this->physical_code_resize_pending_};
    std::scoped_lock lock(this->global_mutex_);
    this->ensure_physical_code_capacity_unlocked(required_capacity);
}

void
HGraph::ensure_physical_code_capacity_unlocked(CodeSlotIdType required_capacity) {
    if (not this->using_dedup_storage()) {
        return;
    }
    if (this->physical_code_capacity_.load(std::memory_order_acquire) >= required_capacity) {
        return;
    }

    auto new_capacity = static_cast<InnerIdType>(
        next_multiple_of_power_of_two(required_capacity, this->resize_increase_count_bit_));
    GetCodeSlotPhysicalFlatten(this->basic_flatten_codes_)->Resize(new_capacity);
    if (has_precise_reorder()) {
        GetCodeSlotPhysicalFlatten(this->high_precise_codes_)->Resize(new_capacity);
    }
    if (create_new_raw_vector_) {
        GetCodeSlotPhysicalFlatten(this->raw_vector_)->Resize(new_capacity);
    }
    this->physical_code_capacity_.store(new_capacity, std::memory_order_release);
    this->cal_memory_usage();
}

void
HGraph::publish_duplicate_to_tracker(InnerIdType group_id, InnerIdType duplicate_id) {
    std::unique_lock lock(this->label_lookup_mutex_);
    bottom_graph_->SetDuplicateId(group_id, duplicate_id);
}

void
HGraph::resize(uint64_t new_size) {
    auto cur_size = this->max_capacity_.load();
    uint64_t new_size_power_2 =
        next_multiple_of_power_of_two(new_size, this->resize_increase_count_bit_);
    if (cur_size >= new_size_power_2) {
        return;
    }
    std::scoped_lock lock(this->global_mutex_);
    cur_size = this->max_capacity_.load();
    if (cur_size < new_size_power_2) {
        this->neighbors_mutex_->Resize(new_size_power_2);
        pool_ = std::make_shared<VisitedListPool>(1, allocator_, new_size_power_2, allocator_);
        this->label_table_->Resize(new_size_power_2);
        bottom_graph_->Resize(new_size_power_2);
        if (this->using_dedup_storage()) {
            this->code_slot_map_->ReserveLogicalSize(static_cast<InnerIdType>(new_size_power_2));
        }
        if (not this->using_dedup_storage()) {
            // Serialise with insert_persistent_codes so resize cannot reallocate the
            // flatten storage while a concurrent InsertVector is writing into it.
            std::unique_lock<std::shared_mutex> codes_lock(this->persistent_codes_mutex_);
            this->basic_flatten_codes_->Resize(new_size_power_2);
            if (has_precise_reorder()) {
                this->high_precise_codes_->Resize(new_size_power_2);
            }
            if (create_new_raw_vector_) {
                this->raw_vector_->Resize(new_size_power_2);
            }
            this->physical_code_capacity_.store(static_cast<InnerIdType>(new_size_power_2),
                                                std::memory_order_release);
        }
        if (this->extra_infos_ != nullptr) {
            this->extra_infos_->Resize(new_size_power_2);
        }
        this->max_capacity_.store(new_size_power_2);
        this->cal_memory_usage();
    }
}
void
HGraph::InitFeatures() {
    // Common Init
    // Build & Add
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_BUILD,
        IndexFeature::SUPPORT_BUILD_WITH_MULTI_THREAD,
        IndexFeature::SUPPORT_ADD_AFTER_BUILD,
    });
    if (not this->using_dedup_storage() && !pipnn_param_.incremental_add) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_MERGE_INDEX);
    }
    // search
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_KNN_SEARCH,
        IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_KNN_ITERATOR_FILTER_SEARCH,
        IndexFeature::SUPPORT_BATCH_SEARCH,
        IndexFeature::SUPPORT_CONTINUE_SEARCH_SESSION,
    });
    // update
    if (data_type_ != DataTypes::DATA_TYPE_SPARSE && !pipnn_param_.incremental_add) {
        this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT});
    }
    this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_UPDATE_ID_CONCURRENT});
    // concurrency
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_SEARCH_CONCURRENT);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_CONCURRENT);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_SEARCH_CONCURRENT);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_SEARCH_DELETE_CONCURRENT);
    // serialize
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_FILE,
        IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
        IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_SERIALIZE_FILE,
        IndexFeature::SUPPORT_SERIALIZE_WRITE_FUNC,
    });
    // other
    this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_ESTIMATE_MEMORY,
                                            IndexFeature::SUPPORT_GET_MEMORY_USAGE,
                                            IndexFeature::SUPPORT_CHECK_ID_EXIST,
                                            IndexFeature::SUPPORT_CLONE,
                                            IndexFeature::SUPPORT_EXPORT_MODEL,
                                            IndexFeature::SUPPORT_TUNE});

    // About Train
    auto name = this->basic_flatten_codes_->GetQuantizerName();
    if (name == QUANTIZATION_TYPE_VALUE_GDAQ) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_TUNE, false);
    }

    // Adapter names are accepted only by this no-train/range classification.
    // Preserve name unchanged for independent raw-get and other feature gates.
    const auto terminal_name = GetBaseQuantizerName(name);
    const bool no_train_terminal = terminal_name == QUANTIZATION_TYPE_VALUE_FP32 or
                                   terminal_name == QUANTIZATION_TYPE_VALUE_BF16 or
                                   terminal_name == QUANTIZATION_TYPE_VALUE_FP16 or
                                   terminal_name == QUANTIZATION_TYPE_VALUE_SQ8_LOCAL or
                                   terminal_name == QUANTIZATION_TYPE_VALUE_SQ4_LOCAL;
    if (not no_train_terminal) {
        this->index_feature_list_->SetFeature(IndexFeature::NEED_TRAIN);
    } else {
        this->index_feature_list_->SetFeatures({
            IndexFeature::SUPPORT_RANGE_SEARCH,
            IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER,
        });
    }

    bool have_fp32 = false;
    bool hold_molds = false;
    if (name == QUANTIZATION_TYPE_VALUE_FP32) {
        have_fp32 = true;
        hold_molds |= this->basic_flatten_codes_->HoldMolds();
    }
    if (has_precise_reorder() and not ignore_reorder_ and
        this->high_precise_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32) {
        have_fp32 = true;
        hold_molds |= this->high_precise_codes_->HoldMolds();
    }
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID);
    if (have_fp32) {
        if (metric_ != MetricType::METRIC_TYPE_COSINE || hold_molds) {
            this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS);
        }
    }

    if (raw_vector_ != nullptr) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS);
    }

    // metric
    if (metric_ == MetricType::METRIC_TYPE_IP) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_METRIC_TYPE_INNER_PRODUCT);
    } else if (metric_ == MetricType::METRIC_TYPE_L2SQR) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_METRIC_TYPE_L2);
    } else if (metric_ == MetricType::METRIC_TYPE_COSINE) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_METRIC_TYPE_COSINE);
    }

    if (this->extra_infos_ != nullptr) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_KNN_SEARCH_WITH_EX_FILTER);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT);
    }

    if (this->rabitq_fused_datacell_ != nullptr) {
        this->index_feature_list_->SetFeature(IndexFeature::NEED_TRAIN, false);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_MERGE_INDEX, false);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_TUNE, false);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_CLONE, false);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_EXPORT_MODEL, false);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_CONCURRENT, false);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_SEARCH_CONCURRENT, false);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_SEARCH_DELETE_CONCURRENT,
                                              false);
    }

    // Lifecycle copies (Clone / ExportModel) re-create datacells through the same IO
    // parameters. For user-defined IO this re-binds the *source* Reader/Writer pair: the copy
    // would either share one backing store (Clone) or resize that store through the shared
    // Writer during later builds (ExportModel). Both silently corrupt the original index, so
    // reject the operations until the pair can supply independent storage for copies.
    const auto hgraph_param = std::dynamic_pointer_cast<HGraphParameter>(this->create_param_ptr_);
    if (this->has_precise_reorder() and this->high_precise_codes_ != nullptr and
        hgraph_param != nullptr and hgraph_param->precise_codes_param != nullptr and
        std::dynamic_pointer_cast<UserDefinedIOParameter>(
            hgraph_param->precise_codes_param->io_parameter) != nullptr) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_CLONE, false);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_EXPORT_MODEL, false);
    }
}

void
HGraph::elp_optimize() {
    InnerSearchParam param;
    param.ep = 0;
    param.ef = 80;
    param.topk = 10;
    param.is_inner_id_allowed = nullptr;
    searcher_->SetMockParameters(bottom_graph_, basic_flatten_codes_, pool_, param, dim_);
    // TODO(ZXY): optimize PREFETCH_DEPTH_CODE and add default value for the others
    const auto stride = static_cast<float>(basic_flatten_codes_->prefetch_stride_code_);
    if (stride > 1) {
        // Start at the current stride so an unsuccessful sweep restores it.
        optimizer_->RegisterParameter(RuntimeParameter(PREFETCH_STRIDE_CODE, stride, 1, -1));
    } else {
        optimizer_->RegisterParameter(RuntimeParameter(PREFETCH_STRIDE_CODE, 1, 10, 1));
    }
    // PREFETCH_STRIDE_VISIT is not swept: the unfiltered search measured here prefetches all
    // visited tags upfront, so every candidate value would run the same code.
    optimizer_->Optimize(searcher_);
}

void
HGraph::reorder(const void* query,
                const FlattenInterfacePtr& flatten,
                DistHeapPtr& candidate_heap,
                int64_t k,
                IteratorFilterContext* iter_ctx,
                QueryContext& ctx,
                const RaBitQSearchCandidateBuffers* rabitq_candidates,
                const std::optional<float>& distance_threshold) const {
    uint64_t size = candidate_heap->Size();
    if (k <= 0) {
        k = static_cast<int64_t>(size);
    }
    const auto fused_graph =
        flatten.get() == basic_flatten_codes_.get() ? rabitq_fused_datacell_ : nullptr;
    if (fused_graph != nullptr) {
        RaBitQCandidateVector adapted_candidates(select_query_allocator(ctx.alloc, allocator_));
        const RaBitQCandidateVector* fused_candidates = nullptr;
        if (rabitq_candidates != nullptr) {
            if (rabitq_candidates->fused_search_used) {
                fused_candidates = &rabitq_candidates->fused;
            } else {
                adapted_candidates.reserve(rabitq_candidates->generic.size());
                for (const auto& [lower_bound, id] : rabitq_candidates->generic) {
                    adapted_candidates.push_back(
                        {lower_bound, std::numeric_limits<float>::quiet_NaN(), id});
                }
                fused_candidates = &adapted_candidates;
            }
        }
        auto fused_reorder = std::dynamic_pointer_cast<FlattenReorder>(reorder_);
        if (fused_reorder == nullptr) {
            fused_reorder = std::make_shared<FlattenReorder>(flatten, allocator_, fused_graph);
        }
        candidate_heap = fused_reorder->ReorderFused(candidate_heap,
                                                     static_cast<const float*>(query),
                                                     k,
                                                     ctx,
                                                     iter_ctx,
                                                     fused_candidates,
                                                     distance_threshold);
        return;
    }

    const auto* generic_candidates =
        rabitq_candidates == nullptr ? nullptr : &rabitq_candidates->generic;
    auto generic_reorder = reorder_;
    if (generic_reorder == nullptr) {
        generic_reorder = std::make_shared<FlattenReorder>(flatten, allocator_);
    }
    candidate_heap = generic_reorder->Reorder(candidate_heap,
                                              static_cast<const float*>(query),
                                              k,
                                              ctx,
                                              iter_ctx,
                                              generic_candidates,
                                              distance_threshold);
}

DatasetPtr
HGraph::ExportIDs() const {
    if (gdaq_live_.load() < 0) {
        return InnerIndexInterface::ExportIDs();
    }
    // Publication may advance past failed or in-flight reservations. Neither the
    // label count nor a padding value identifies the occupied physical slots.
    std::shared_lock label_lock(label_lookup_mutex_, std::defer_lock);
    std::shared_lock codes_lock(persistent_codes_mutex_, std::defer_lock);
    std::lock(label_lock, codes_lock);
    const auto total = PublishedCount();
    auto result = Dataset::Make();
    result->Dim(1)->Owner(true, allocator_);
    auto* ids = static_cast<LabelType*>(allocator_->Allocate(sizeof(LabelType) * total));
    result->Ids(ids);
    label_table_->CopyAllLabels(ids, total);
    uint64_t count = 0;
    for (InnerIdType id = 0; id < total; ++id) {
        const auto pending = pending_code_writes_.find(id);
        if (pending == pending_code_writes_.end() || !(pending->second & INSERT_PENDING)) {
            ids[count++] = ids[id];
        }
    }
    result->NumElements(count);
    return result;
}

void
HGraph::ExportCache(std::ostream& out_stream) const {
    this->check_fused_mutation_supported("ExportCache");
    IOStreamWriter writer(out_stream);
    this->fullfill_cache();
    this->cache_->Serialize(writer);
}

void
HGraph::ImportCache(std::istream& in_stream) {
    this->check_fused_mutation_supported("ImportCache");
    IOStreamReader reader(in_stream);
    this->cache_->Deserialize(reader);
    pipnn_cache_memory_.store(cache_->pipnn == nullptr ? 0 : cache_->pipnn->GetMemoryUsage(),
                              std::memory_order_release);
    mark_memory_usage_dirty();
}

void
HGraph::fullfill_cache() const {
    auto& source_ids = this->cache_->source_ids_;
    auto& source_cache_map = this->cache_->neighbors_;
    source_ids.clear();
    source_cache_map.clear();
    source_ids.reserve(this->total_count_);
    Vector<InnerIdType> inner_id_list(allocator_);
    for (InnerIdType inner_id = 0; inner_id < this->total_count_; ++inner_id) {
        auto source_id = this->label_table_->GetSourceId(inner_id);
        source_ids.push_back(source_id);
        if (source_id.empty()) {
            continue;
        }
        auto [it, _] = source_cache_map.try_emplace(source_id, Vector<InnerIdType>(allocator_));
        auto& cached = it.value();
        cached.push_back(inner_id);
        inner_id_list.clear();
        this->bottom_graph_->GetNeighbors(inner_id, inner_id_list);
        cached.insert(cached.end(), inner_id_list.begin(), inner_id_list.end());
    }
}

namespace {

uint64_t
build_cache_now_us() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

}  // namespace

DistHeapPtr
HGraph::collect_refine_candidates(const DatasetPtr& data,
                                  InnerIdType inner_id,
                                  uint32_t input_idx,
                                  const FlattenInterfacePtr& flatten_codes,
                                  uint32_t refine_ef,
                                  bool use_self_as_entry) const {
    const uint32_t effective_refine_ef = refine_ef == 0 ? this->ef_construct_ : refine_ef;
    CHECK_ARGUMENT(effective_refine_ef > 0, "refine ef must be greater than 0");

    auto candidates = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
    std::unordered_set<InnerIdType> seen;

    Vector<InnerIdType> current_neighbors(allocator_);
    {
        SharedLock lock(neighbors_mutex_, inner_id);
        this->bottom_graph_->GetNeighbors(inner_id, current_neighbors);
    }
    seen.reserve(current_neighbors.size() + effective_refine_ef);

    // Optimisation #2: replace the per-neighbour ComputePairVectors loop with
    // a single batched flatten->Query call. The original code looped 64 times
    // (max_degree per node) and each call paid for a separate query-vector
    // load + distance kernel invocation; with N nodes refined we performed
    // N*64 scalar distance computations. The batched path uses
    // FactoryComputer(query) once and then asks the flatten cell to fill an
    // array of N distances in one shot, which lets the underlying SIMD /
    // prefetching code amortise the query load across all neighbours. Bit
    // equivalence with the scalar path is preserved because Query() is the
    // canonical primitive that ComputePairVectors itself delegates to.
    if (not current_neighbors.empty()) {
        // De-duplicate against `seen` and skip self-loops before issuing the
        // batched Query so we never spend SIMD cycles on rows we will discard.
        Vector<InnerIdType> filtered_ids(allocator_);
        filtered_ids.reserve(current_neighbors.size());
        for (const auto neighbor : current_neighbors) {
            if (neighbor == inner_id || not seen.emplace(neighbor).second) {
                continue;
            }
            filtered_ids.push_back(neighbor);
        }
        if (not filtered_ids.empty()) {
            auto computer = flatten_codes->FactoryComputer(get_data(data, input_idx));
            Vector<float> filtered_dists(filtered_ids.size(), allocator_);
            flatten_codes->Query(filtered_dists.data(),
                                 computer,
                                 filtered_ids.data(),
                                 static_cast<InnerIdType>(filtered_ids.size()),
                                 nullptr);
            for (uint64_t k = 0; k < filtered_ids.size(); ++k) {
                candidates->Push(filtered_dists[k], filtered_ids[k]);
            }
        }
    }

    if (this->entry_point_id_ != INVALID_ENTRY_POINT && this->bottom_graph_->TotalCount() > 0) {
        // For cache-hit nodes, start the search from inner_id itself so the
        // warm-started stale neighbours act as the initial frontier and refine
        // exploits the local neighbourhood efficiently. For cache-missed /
        // cold-start nodes, use the global entry point for broad exploration.
        // When the node has no cached neighbours, self-entry is meaningless,
        // so fall back to the global entry point.
        const auto search_entry_point =
            (use_self_as_entry && not current_neighbors.empty()) ? inner_id : this->entry_point_id_;
        InnerSearchParam param;
        param.topk = static_cast<int64_t>(effective_refine_ef);
        param.ef = effective_refine_ef;
        param.ep = search_entry_point;
        param.is_inner_id_allowed = nullptr;
        auto result = this->search_one_graph(get_data(data, input_idx),
                                             this->bottom_graph_,
                                             flatten_codes,
                                             param,
                                             (VisitedListPtr) nullptr,
                                             nullptr);
        // Optimisation #1: reuse the (dist, inner_id) records produced by
        // search_one_graph instead of recomputing the same distance via
        // ComputePairVectors. The searcher already computed dist(query, id)
        // for every node it visited; the heap returned here stores those
        // exact (dist, id) pairs. Re-running ComputePairVectors would do the
        // same fp32 kernel call a second time for every candidate (~64 per
        // node for hit_refine, ~400 for missed_refine), which dominates the
        // candidate-collection cost. Dropping the recompute is bit-equivalent:
        // both paths go through flatten_codes->ComputePairVectors with the
        // same query and same inner_ids.
        while (not result->Empty()) {
            auto candidate = result->Top();
            const InnerIdType candidate_id = candidate.second;
            if (candidate_id == inner_id || not seen.emplace(candidate_id).second) {
                result->Pop();
                continue;
            }
            candidates->Push(candidate.first, candidate.second);
            result->Pop();
        }
    }

    return candidates;
}

void
HGraph::select_refine_neighbors_with_distances(const DatasetPtr& data,
                                               InnerIdType inner_id,
                                               uint32_t input_idx,
                                               const FlattenInterfacePtr& flatten_codes,
                                               uint32_t refine_ef,
                                               bool use_self_as_entry,
                                               Vector<InnerIdType>& out_neighbors,
                                               Vector<float>& out_distances) const {
    out_neighbors.clear();
    out_distances.clear();

    auto candidates = this->collect_refine_candidates(
        data, inner_id, input_idx, flatten_codes, refine_ef, use_self_as_entry);

    if (candidates->Empty()) {
        return;
    }

    const uint64_t max_size = this->bottom_graph_->MaximumDegree();
    select_edges_by_heuristic(candidates, max_size, flatten_codes, allocator_, this->alpha_);

    out_neighbors.reserve(candidates->Size());
    out_distances.reserve(candidates->Size());
    while (not candidates->Empty()) {
        out_neighbors.emplace_back(candidates->Top().second);
        out_distances.emplace_back(candidates->Top().first);
        candidates->Pop();
    }
}

void
HGraph::refine_nodes_two_phase(
    const DatasetPtr& data,
    const std::vector<InnerIdType>& ids_to_refine,
    std::string_view phase_name,
    uint32_t rounds,
    uint32_t refine_ef,
    bool use_self_as_entry,
    const FlattenInterfacePtr& flatten_codes,
    const std::unordered_map<InnerIdType, uint32_t>& inner_id_to_input_idx) {
    if (ids_to_refine.empty() || rounds == 0) {
        return;
    }

    const uint32_t effective_refine_ef = refine_ef == 0 ? this->ef_construct_ : refine_ef;
    CHECK_ARGUMENT(effective_refine_ef > 0, "refine ef must be greater than 0");

    const bool use_parallel = this->thread_pool_ != nullptr &&
                              not this->thread_pool_->IsCurrentThread() &&
                              this->build_thread_count_ > 1 && ids_to_refine.size() > 1;

    constexpr uint64_t block_size = cache_refine_block_size_;
    const size_t num_blocks =
        use_parallel ? (ids_to_refine.size() + block_size - 1) / block_size : 1;
    const size_t effective_parallelism =
        use_parallel ? std::min(num_blocks, static_cast<size_t>(this->build_thread_count_)) : 1;

    logger::info(
        "[hgraph_build_cache] starting {} nodes={} rounds={} parallelism={} mode=incremental",
        phase_name,
        ids_to_refine.size(),
        rounds,
        effective_parallelism);

    const uint64_t max_degree = this->bottom_graph_->MaximumDegree();
    const auto begin = build_cache_now_us();

    // Incremental refine: each node searches, then immediately writes back
    // forward edges + reverse edges (like the standard add path / mutually_connect_new_element).
    // Later nodes see edges written by earlier nodes within the same round.
    // Parallelism is achieved via thread pool with per-node mutex protection.
    auto refine_one_node = [this,
                            &data,
                            &flatten_codes,
                            &inner_id_to_input_idx,
                            effective_refine_ef,
                            use_self_as_entry,
                            max_degree](InnerIdType inner_id) {
        auto data_iter = inner_id_to_input_idx.find(inner_id);
        CHECK_ARGUMENT(data_iter != inner_id_to_input_idx.end(),
                       fmt::format("missing input row for inner_id {}", inner_id));
        const uint32_t input_idx = data_iter->second;

        // Step 1: search for candidates and select neighbors via heuristic
        auto candidates = this->collect_refine_candidates(
            data, inner_id, input_idx, flatten_codes, effective_refine_ef, use_self_as_entry);

        if (candidates->Empty()) {
            return;
        }

        // Step 2: heuristic edge selection (same as mutually_connect_new_element)
        select_edges_by_heuristic(candidates, max_degree, flatten_codes, allocator_, this->alpha_);

        // Step 3: immediately write forward edges + install reverse edges.
        // IMPORTANT: to avoid deadlock when two parallel nodes are mutual
        // neighbors (A locks self then B, B locks self then A), we NEVER
        // nest locks. Write forward edges under inner_id's lock, release it,
        // then lock each neighbor independently for reverse-edge install.
        // This matches the lock discipline in mutually_connect_new_element.
        Vector<InnerIdType> selected_neighbors(allocator_);
        selected_neighbors.reserve(candidates->Size());
        while (not candidates->Empty()) {
            selected_neighbors.emplace_back(candidates->Top().second);
            candidates->Pop();
        }

        // Keep the complete forward read-modify-write under one node lock. Releasing it
        // after the snapshot would let a competing reverse-edge update be overwritten.
        // Candidate search and initial selection above do not hold this lock.
        {
            LockGuard cur_lock(neighbors_mutex_, inner_id);
            Vector<InnerIdType> existing_neighbors(allocator_);
            this->bottom_graph_->GetNeighbors(inner_id, existing_neighbors);

            // Merge and prune the current adjacency before publishing its replacement.
            auto merged = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
            std::unordered_set<InnerIdType> seen_ids;
            seen_ids.reserve(existing_neighbors.size() + selected_neighbors.size());
            for (auto nid : existing_neighbors) {
                if (nid != inner_id && seen_ids.emplace(nid).second) {
                    merged->Push(flatten_codes->ComputePairVectors(nid, inner_id), nid);
                }
            }
            for (auto nid : selected_neighbors) {
                if (nid != inner_id && seen_ids.emplace(nid).second) {
                    merged->Push(flatten_codes->ComputePairVectors(nid, inner_id), nid);
                }
            }
            select_edges_by_heuristic(merged, max_degree, flatten_codes, allocator_, this->alpha_);
            Vector<InnerIdType> final_neighbors(allocator_);
            final_neighbors.reserve(merged->Size());
            while (not merged->Empty()) {
                final_neighbors.emplace_back(merged->Top().second);
                merged->Pop();
            }

            this->bottom_graph_->InsertNeighborsById(inner_id, final_neighbors);
        }

        // Other refinement workers can already reach inner_id and update its row.
        // Prune under each target's lock. The unpublished-node splice cannot be used here.
        // After refinement, connect_cache_misses checks entry reachability for missed IDs.
        Vector<InnerIdType> neighbors(allocator_);
        for (auto selected_neighbor : selected_neighbors) {
            if (selected_neighbor == inner_id) {
                continue;
            }

            LockGuard neighbor_lock(neighbors_mutex_, selected_neighbor);

            neighbors.clear();
            this->bottom_graph_->GetNeighbors(selected_neighbor, neighbors);

            uint64_t sz_link_list_other = neighbors.size();

            if (sz_link_list_other < max_degree) {
                // Simple case: neighbor has room, just append
                bool already_present = false;
                for (auto nid : neighbors) {
                    if (nid == inner_id) {
                        already_present = true;
                        break;
                    }
                }
                if (not already_present) {
                    neighbors.emplace_back(inner_id);
                    this->bottom_graph_->InsertNeighborsById(selected_neighbor, neighbors);
                }
            } else {
                // Neighbor is full: run heuristic pruning to decide whether
                // to include inner_id as a reverse edge
                bool already_present = false;
                for (auto nid : neighbors) {
                    if (nid == inner_id) {
                        already_present = true;
                        break;
                    }
                }
                if (not already_present) {
                    float d_new_edge =
                        flatten_codes->ComputePairVectors(inner_id, selected_neighbor);
                    auto edge_candidates =
                        std::make_shared<StandardHeap<true, false>>(allocator_, -1);
                    edge_candidates->Push(d_new_edge, inner_id);
                    for (uint64_t j = 0; j < sz_link_list_other; ++j) {
                        edge_candidates->Push(
                            flatten_codes->ComputePairVectors(neighbors[j], selected_neighbor),
                            neighbors[j]);
                    }
                    select_edges_by_heuristic(
                        edge_candidates, max_degree, flatten_codes, allocator_, this->alpha_);
                    Vector<InnerIdType> pruned_neighbors(allocator_);
                    while (not edge_candidates->Empty()) {
                        pruned_neighbors.emplace_back(edge_candidates->Top().second);
                        edge_candidates->Pop();
                    }
                    this->bottom_graph_->InsertNeighborsById(selected_neighbor, pruned_neighbors);
                }
            }
        }
    };

    for (uint32_t round = 0; round < rounds; ++round) {
        const auto round_begin = build_cache_now_us();

        if (not use_parallel) {
            for (const auto inner_id : ids_to_refine) {
                refine_one_node(inner_id);
            }
        } else {
            // Parallel execution: submit nodes to thread pool.
            // Each node independently searches and writes back edges.
            // neighbors_mutex_ ensures correctness of concurrent writes.
            std::vector<std::future<void>> futures;
            HGraphBuildTaskGuard future_guard(futures,
                                              (ids_to_refine.size() + block_size - 1) / block_size);
            for (size_t i = 0; i < ids_to_refine.size(); i += block_size) {
                const auto end = std::min<uint64_t>(i + block_size, ids_to_refine.size());
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(
                    [&refine_one_node, &ids_to_refine, i, end]() {
                        for (size_t idx = i; idx < end; ++idx) {
                            refine_one_node(ids_to_refine[idx]);
                        }
                    }));
            }
            wait_all_futures(futures);
        }

        const auto round_elapsed = build_cache_now_us() - round_begin;
        logger::info("[hgraph_build_cache] {} round {}/{} finished in {:.3f}s processed_nodes={}",
                     phase_name,
                     round + 1,
                     rounds,
                     static_cast<double>(round_elapsed) / 1000000.0,
                     ids_to_refine.size());
    }
    const auto total_elapsed = build_cache_now_us() - begin;
    logger::info("[hgraph_build_cache] {} finished in {:.3f}s",
                 phase_name,
                 static_cast<double>(total_elapsed) / 1000000.0);
}

std::vector<int64_t>
HGraph::build_with_cache(const DatasetPtr& data) {
    CHECK_ARGUMENT(GetNumElements() == 0, "index is not empty");
    CHECK_ARGUMENT(this->cache_ != nullptr, "build_with_cache requires an imported cache");
    CHECK_ARGUMENT(data->GetSourceID() != nullptr,
                   "build_with_cache requires Dataset::SourceID to be set");

    const auto build_begin = build_cache_now_us();
    this->Train(data);

    BuildCachePlan plan(allocator_);
    this->cache_collect_valid_indices(data, plan);
    this->cache_setup_metadata_serial(data, plan);
    this->cache_encode_codes_parallel(data, plan);
    this->cache_warm_start_and_classify(plan);
    this->cache_run_refine_two_phase(data, plan);
    this->cache_rebuild_route_graphs(plan);

    const auto build_total_elapsed = build_cache_now_us() - build_begin;
    logger::info("[hgraph_build_cache] build_with_cache total elapsed {:.3f}s",
                 static_cast<double>(build_total_elapsed) / 1000000.0);
    return std::move(plan.failed_ids);
}

// Step 1: scan dataset, dedup labels against existing index + intra-batch
// duplicates, allocate inner_ids for the surviving rows, grow capacity.
// Outputs (in plan): valid_indices, inner_ids, failed_ids.
void
HGraph::cache_collect_valid_indices(const DatasetPtr& data, BuildCachePlan& plan) {
    const auto* labels = data->GetIds();
    const int64_t total = data->GetNumElements();
    UnorderedSet<LabelType> seen_labels(allocator_);
    for (int64_t i = 0; i < total; ++i) {
        auto label = labels[i];
        if (this->label_table_->CheckLabel(label) || seen_labels.find(label) != seen_labels.end()) {
            plan.failed_ids.emplace_back(label);
            continue;
        }
        seen_labels.insert(label);
        plan.valid_indices.emplace_back(i);
    }
    plan.inner_ids =
        this->get_unique_inner_ids(static_cast<InnerIdType>(plan.valid_indices.size()));
    auto current_count = total_count_.load();
    uint64_t new_ids_count = 0;
    for (auto inner_id : plan.inner_ids) {
        if (inner_id >= current_count) {
            ++new_ids_count;
        }
    }
    this->resize(current_count + new_ids_count);
    this->total_count_ += new_ids_count;
    this->PublishThroughTotalCount();
    plan.inserted_inner_ids.reserve(static_cast<uint64_t>(plan.valid_indices.size()));
    plan.inner_id_to_input_idx.reserve(static_cast<uint64_t>(plan.valid_indices.size()));
    plan.source_id_to_new_inner.reserve(static_cast<uint64_t>(plan.valid_indices.size()));
}

// Step 1a: serial setup of label_table / source_id_table / route_graph_ids
// and bookkeeping containers. LabelTable::Insert and the route graph id
// buckets are NOT thread-safe (vector resize race), so this short prelude
// stays serial.
void
HGraph::cache_setup_metadata_serial(const DatasetPtr& data, BuildCachePlan& plan) {
    const auto* labels = data->GetIds();
    const auto* source_ids = data->GetSourceID();
    const auto prepare_meta_begin = build_cache_now_us();
    for (uint64_t cur = 0; cur < plan.valid_indices.size(); ++cur) {
        const auto i = plan.valid_indices[cur];
        const auto inner_id = plan.inner_ids.at(cur);
        const auto label = labels[i];
        this->label_table_->Insert(inner_id, label);
        if (source_ids != nullptr && not source_ids[i].empty()) {
            this->label_table_->InsertSourceId(inner_id, source_ids[i]);
            plan.source_id_to_new_inner.emplace(source_ids[i], inner_id);
        }
        plan.inserted_inner_ids.push_back(inner_id);
        plan.inner_id_to_input_idx.emplace(inner_id, static_cast<uint32_t>(i));

        const auto level = this->get_random_level() - 1;
        if (level >= 0) {
            if (level >= static_cast<int>(plan.route_graph_ids.size()) ||
                plan.route_graph_ids.empty()) {
                for (auto k = static_cast<int>(plan.route_graph_ids.size()); k <= level; ++k) {
                    plan.route_graph_ids.emplace_back(allocator_);
                }
                entry_point_id_ = inner_id;
            }
            for (int j = 0; j <= level; ++j) {
                plan.route_graph_ids[j].emplace_back(inner_id);
            }
        }
    }
    const auto prepare_meta_elapsed = build_cache_now_us() - prepare_meta_begin;
    logger::info("[hgraph_build_cache] prepare_meta finished in {:.3f}s nodes={}",
                 static_cast<double>(prepare_meta_elapsed) / 1000000.0,
                 static_cast<uint64_t>(plan.valid_indices.size()));
}

// Step 1b: parallel encode (RaBitQ + SQ8) + extra_info/attr_filter writes.
// Each task touches a unique inner_id, FlattenDataCell::InsertVector is
// per-cell-mutex-protected, ExtraInfo and AttrFilter writes are also
// per-inner_id and independent.
void
HGraph::cache_encode_codes_parallel(const DatasetPtr& data, BuildCachePlan& plan) {
    const auto* extra_infos = data->GetExtraInfos();
    const auto* attr_sets = data->GetAttributeSets();
    const auto prepare_encode_begin = build_cache_now_us();
    const bool use_parallel_prepare = this->thread_pool_ != nullptr &&
                                      not this->thread_pool_->IsCurrentThread() &&
                                      this->build_thread_count_ > 1;
    auto& valid_indices = plan.valid_indices;
    auto& inner_ids = plan.inner_ids;
    if (use_parallel_prepare) {
        const uint64_t num_threads = this->build_thread_count_;
        const uint64_t total_jobs = valid_indices.size();
        const uint64_t block_size =
            std::max<uint64_t>(1, (total_jobs + num_threads - 1) / num_threads);
        std::vector<std::future<void>> futures;
        HGraphBuildTaskGuard future_guard(futures, num_threads);
        for (uint64_t lo = 0; lo < total_jobs; lo += block_size) {
            const uint64_t hi = std::min<uint64_t>(lo + block_size, total_jobs);
            futures.emplace_back(this->thread_pool_->GeneralEnqueue(
                [this, lo, hi, &valid_indices, &inner_ids, data, extra_infos, attr_sets]() {
                    for (uint64_t cur = lo; cur < hi; ++cur) {
                        const auto i = valid_indices[cur];
                        const auto inner_id = inner_ids.at(cur);
                        this->insert_persistent_codes(get_data(data, static_cast<uint32_t>(i)),
                                                      inner_id);
                        if (this->extra_infos_ != nullptr && extra_infos != nullptr) {
                            this->extra_infos_->InsertExtraInfo(extra_infos + i * extra_info_size_,
                                                                inner_id);
                        }
                        if (attr_sets != nullptr && this->use_attribute_filter_) {
                            this->attr_filter_index_->Insert(attr_sets[i], inner_id);
                        }
                    }
                }));
        }
        // CRITICAL: drain ALL futures even if one throws. Background tasks
        // capture valid_indices/inner_ids by reference; early return on first
        // exception would leave tasks running against soon-destroyed stack
        // variables, causing use-after-free / UB. Mirror the warm_start
        // join-then-rethrow pattern below.
        std::exception_ptr prepare_ex = nullptr;
        for (auto& f : futures) {
            try {
                f.get();
            } catch (...) {
                if (not prepare_ex) {
                    prepare_ex = std::current_exception();
                }
            }
        }
        if (prepare_ex) {
            std::rethrow_exception(prepare_ex);
        }
    } else {
        for (uint64_t cur = 0; cur < valid_indices.size(); ++cur) {
            const auto i = valid_indices[cur];
            const auto inner_id = inner_ids.at(cur);
            this->insert_persistent_codes(get_data(data, static_cast<uint32_t>(i)), inner_id);
            if (this->extra_infos_ != nullptr && extra_infos != nullptr) {
                this->extra_infos_->InsertExtraInfo(extra_infos + i * extra_info_size_, inner_id);
            }
            if (attr_sets != nullptr && this->use_attribute_filter_) {
                this->attr_filter_index_->Insert(attr_sets[i], inner_id);
            }
        }
    }
    const auto prepare_encode_elapsed = build_cache_now_us() - prepare_encode_begin;
    logger::info("[hgraph_build_cache] prepare_encode finished in {:.3f}s nodes={} parallelism={}",
                 static_cast<double>(prepare_encode_elapsed) / 1000000.0,
                 static_cast<uint64_t>(valid_indices.size()),
                 use_parallel_prepare ? this->build_thread_count_ : 1);
    if (entry_point_id_ == INVALID_ENTRY_POINT && not plan.inserted_inner_ids.empty()) {
        entry_point_id_ = plan.inserted_inner_ids.front();
    }
}

// Step 2: warm_start - seed neighbours using the cache, classify nodes into
// hit_ids (have warm seed) / missed_ids (no warm seed, need full search).
//
// The cache encodes neighbours by source_id:
//   cache_->source_ids_[old_inner_id] -> source_id (string)
//   cache_->neighbors_[source_id]     -> [old_inner_id, neighbor_old_inner_id...]
// We translate the old neighbour list into the new inner_id space via
// (old neighbor inner_id) -> (old source_id) -> (new inner_id).
//
// Optimisations vs. the original O(N) serial implementation:
//   A. Replace the per-node std::unordered_set<InnerIdType> dedup
//      structure (which forced 30M+ malloc/free pairs) with a thread-local
//      Vector<InnerIdType> reused across nodes, deduped via std::sort +
//      std::unique on a tiny (<= max_degree+1) array.
//   B. Run the outer loop in parallel via thread_pool_->GeneralEnqueue,
//      using std::atomic<uint64_t> slots to claim positions in
//      hit_ids/missed_ids without locking.
//   C. Pre-build a flat Vector<InnerIdType> old_to_new_map indexed by
//      old_inner_id, eliminating the per-edge string hash lookup
//      (cache_source_ids[idx] -> source_id_to_new_inner.find(source_id))
//      on the hot path. This drops the inner-loop translation cost from
//      two string-keyed unordered_map probes to a single integer index.
void
HGraph::cache_warm_start_and_classify(BuildCachePlan& plan) {
    const auto warm_start_begin = build_cache_now_us();
    const auto& cache_source_ids = this->cache_->source_ids_;
    const auto& cache_map = this->cache_->neighbors_;
    const uint64_t max_degree = this->bottom_graph_->MaximumDegree();

    // Step 2.0 (optimisation C): build old_inner_id -> new_inner_id map.
    constexpr InnerIdType invalid_id = std::numeric_limits<InnerIdType>::max();
    Vector<InnerIdType> old_to_new_map(cache_source_ids.size(), invalid_id, allocator_);
    for (uint64_t old_inner = 0; old_inner < cache_source_ids.size(); ++old_inner) {
        const auto& sid = cache_source_ids[old_inner];
        if (sid.empty()) {
            continue;
        }
        auto fit = plan.source_id_to_new_inner.find(sid);
        if (fit != plan.source_id_to_new_inner.end()) {
            old_to_new_map[old_inner] = fit->second;
        }
    }

    const uint64_t total_nodes = plan.inserted_inner_ids.size();
    auto& hit_ids = plan.hit_ids;
    auto& missed_ids = plan.missed_ids;
    hit_ids.assign(total_nodes, invalid_id);
    missed_ids.assign(total_nodes, invalid_id);
    std::atomic<uint64_t> hit_idx{0};
    std::atomic<uint64_t> missed_idx{0};
    std::atomic<uint64_t> hit_empty_seed_atomic{0};
    std::atomic<uint64_t> hit_seed_neighbor_atomic{0};

    // Block size sized so that each task processes ~16 K nodes; with 32-thread
    // pool and 30 M nodes this yields ~1900 tasks, plenty to amortise enqueue
    // overhead while keeping per-task data small.
    constexpr uint64_t warm_start_block = 16384;
    const uint64_t num_blocks = (total_nodes + warm_start_block - 1) / warm_start_block;

    auto warm_start_worker = [&, this](uint64_t lo, uint64_t hi) {
        Vector<InnerIdType> mapped(allocator_);
        Vector<InnerIdType> empty_neighbours(allocator_);
        mapped.reserve(max_degree + 8);
        for (uint64_t k = lo; k < hi; ++k) {
            const auto inner_id = plan.inserted_inner_ids[k];
            const auto& source_id = this->label_table_->GetSourceId(inner_id);
            if (source_id.empty()) {
                this->bottom_graph_->InsertNeighborsById(inner_id, empty_neighbours);
                missed_ids[missed_idx.fetch_add(1, std::memory_order_relaxed)] = inner_id;
                continue;
            }
            auto it = cache_map.find(source_id);
            if (it == cache_map.end()) {
                this->bottom_graph_->InsertNeighborsById(inner_id, empty_neighbours);
                missed_ids[missed_idx.fetch_add(1, std::memory_order_relaxed)] = inner_id;
                continue;
            }
            const auto& cached_list = it->second;
            mapped.clear();
            for (uint64_t kk = 1; kk < cached_list.size(); ++kk) {
                const auto neighbor_old_inner = cached_list[kk];
                if (static_cast<uint64_t>(neighbor_old_inner) >= old_to_new_map.size()) {
                    continue;
                }
                const auto new_neighbor = old_to_new_map[neighbor_old_inner];
                if (new_neighbor == invalid_id || new_neighbor == inner_id) {
                    continue;
                }
                mapped.push_back(new_neighbor);
            }
            // Tiny array (<= ~64 elements typically): sort + unique is faster
            // than building+tearing down an unordered_set per node.
            std::sort(mapped.begin(), mapped.end());
            mapped.erase(std::unique(mapped.begin(), mapped.end()), mapped.end());
            if (mapped.size() > max_degree) {
                mapped.resize(max_degree);
            }
            this->bottom_graph_->InsertNeighborsById(inner_id, mapped);
            if (mapped.empty()) {
                // Nodes whose cached neighbours could not be translated into
                // the current index have no warm-start signal. Treat them as
                // cold-start nodes so they receive the full missed-refine
                // budget (global entry-point search + more rounds) instead of
                // the cheap hit-refine path.
                hit_empty_seed_atomic.fetch_add(1, std::memory_order_relaxed);
                missed_ids[missed_idx.fetch_add(1, std::memory_order_relaxed)] = inner_id;
            } else {
                hit_seed_neighbor_atomic.fetch_add(mapped.size(), std::memory_order_relaxed);
                hit_ids[hit_idx.fetch_add(1, std::memory_order_relaxed)] = inner_id;
            }
        }
    };

    if (this->thread_pool_ == nullptr || this->thread_pool_->IsCurrentThread() || num_blocks <= 1) {
        warm_start_worker(0, total_nodes);
    } else {
        std::vector<std::future<void>> warm_futures;
        HGraphBuildTaskGuard warm_guard(warm_futures, num_blocks);
        for (uint64_t b = 0; b < num_blocks; ++b) {
            const uint64_t lo = b * warm_start_block;
            const uint64_t hi = std::min(lo + warm_start_block, total_nodes);
            warm_futures.emplace_back(this->thread_pool_->GeneralEnqueue(
                [&warm_start_worker, lo, hi]() { warm_start_worker(lo, hi); }));
        }
        std::exception_ptr warm_ex = nullptr;
        for (auto& fut : warm_futures) {
            try {
                fut.get();
            } catch (...) {
                if (not warm_ex) {
                    warm_ex = std::current_exception();
                }
            }
        }
        if (warm_ex) {
            std::rethrow_exception(warm_ex);
        }
    }
    hit_ids.resize(hit_idx.load(std::memory_order_relaxed));
    missed_ids.resize(missed_idx.load(std::memory_order_relaxed));
    const uint64_t hit_empty_seed_nodes = hit_empty_seed_atomic.load(std::memory_order_relaxed);
    const uint64_t hit_seed_neighbor_total =
        hit_seed_neighbor_atomic.load(std::memory_order_relaxed);
    const auto warm_start_elapsed = build_cache_now_us() - warm_start_begin;
    const uint64_t total_classified = hit_ids.size() + missed_ids.size();
    const float hit_rate = total_classified > 0 ? static_cast<float>(hit_ids.size()) /
                                                      static_cast<float>(total_classified)
                                                : 0.0F;
    // Publish the classification result so GetStats() can report how well the
    // imported cache covered this build without having to scrape the log.
    this->build_cache_hit_nodes_ = hit_ids.size();
    this->build_cache_missed_nodes_ = missed_ids.size();
    this->build_cache_hit_rate_ = hit_rate;
    logger::info(
        "[hgraph_build_cache] warm_start finished in {:.3f}s hit_nodes={} missed_nodes={} "
        "hit_empty_seed_nodes={} hit_seed_neighbor_total={} hit_rate={:.4f}",
        static_cast<double>(warm_start_elapsed) / 1000000.0,
        hit_ids.size(),
        missed_ids.size(),
        hit_empty_seed_nodes,
        hit_seed_neighbor_total,
        hit_rate);
}

// A miss can select an empty entry before another worker fills its adjacency. The now-full
// entry may reject every stale reverse candidate, leaving that miss unreachable. Join such
// misses after refinement drains, protecting a spanning tree of the entry's component so
// installing a backlink cannot disconnect an existing reachable node or exceed its degree.
// Requires exclusive bulk-build access (no external queries or mutations), and all warm-start
// and refinement workers joined. Draining workers alone does not exclude external visitors.
template <typename CandidateCollector>
static void
connect_cache_misses(const GraphInterfacePtr& graph,
                     const std::vector<InnerIdType>& missed_ids,
                     InnerIdType entry,
                     uint64_t count,
                     const FlattenInterfacePtr& codes,
                     Allocator* allocator,
                     CandidateCollector collect_candidates) {
    if (count < 2 or missed_ids.empty() or entry >= count) {
        return;
    }
    constexpr auto unseen = std::numeric_limits<InnerIdType>::max();
    Vector<InnerIdType> parent(count, unseen, allocator);
    Vector<InnerIdType> queue(allocator);
    Vector<InnerIdType> neighbors(allocator);
    auto discover = [&](InnerIdType start) {
        queue.clear();
        queue.push_back(start);
        for (uint64_t cursor = 0; cursor < queue.size(); ++cursor) {
            const auto id = queue[cursor];
            neighbors.clear();
            graph->GetNeighbors(id, neighbors);
            for (auto neighbor : neighbors) {
                if (parent[neighbor] == unseen) {
                    parent[neighbor] = id;
                    queue.push_back(neighbor);
                }
            }
        }
    };
    parent[entry] = entry;
    discover(entry);
    for (auto missed : missed_ids) {
        if (parent[missed] != unseen) {
            continue;
        }
        // Fresh construction candidates include the completed entry component. Cached
        // forward neighbors may belong to an unreachable component; do not attach from it.
        auto candidates = collect_candidates(missed);
        Vector<InnerIdType> frontier(allocator);
        while (not candidates->Empty()) {
            const auto id = candidates->Top().second;
            if (parent[id] != unseen) {
                frontier.push_back(id);
            }
            candidates->Pop();
        }
        std::reverse(frontier.begin(), frontier.end());
        if (frontier.empty()) {
            frontier.push_back(entry);
        }
        UnorderedSet<InnerIdType> seen(allocator);
        for (uint64_t cursor = 0; cursor < frontier.size(); ++cursor) {
            const auto neighbor = frontier[cursor];
            if (not seen.insert(neighbor).second) {
                continue;
            }
            neighbors.clear();
            graph->GetNeighbors(neighbor, neighbors);
            if (neighbors.size() < graph->MaximumDegree()) {
                neighbors.push_back(missed);
            } else {
                uint64_t victim = neighbors.size();
                float farthest = -std::numeric_limits<float>::infinity();
                for (uint64_t i = 0; i < neighbors.size(); ++i) {
                    const auto id = neighbors[i];
                    // Keep tree edges and backlinks to the entry. A non-tree target
                    // retains its parent edge, including when it had only two in-edges.
                    if (id != entry and parent[id] != neighbor) {
                        const auto distance = codes->ComputePairVectors(neighbor, id);
                        if (victim == neighbors.size() or distance > farthest) {
                            victim = i;
                            farthest = distance;
                        }
                    }
                }
                if (victim == neighbors.size()) {
                    // All slots protect tree children or the entry: find capacity deeper
                    // in the reachable component instead of disconnecting one of them.
                    frontier.insert(frontier.end(), neighbors.begin(), neighbors.end());
                    continue;
                }
                neighbors[victim] = missed;
            }
            graph->InsertNeighborsById(neighbor, neighbors);
            parent[missed] = neighbor;
            discover(missed);
            break;
        }
    }
}

// Step 3: refine missed nodes (global entry) first, then hit nodes.
// Rationale: running missed_refine first lets cold-start nodes install
// both their own forward neighbours and their reverse-edge contributions
// back into hit-node adjacency lists before hit_refine kicks in. The
// subsequent hit_refine therefore sees a richer frontier. Self-entry is safe when every
// cached node is retained. Additions or removals can split the warm graph into components;
// those hits must also search from the global entry to join the reachable graph.
//
// Hit nodes whose neighbour list is empty when hit_refine starts
// (either because warm_start could not map any cached neighbour, or
// because every warm seed was evicted by the missed_refine reverse
// pruning) will automatically fall back to the global entry point via
// the existing guard inside collect_refine_candidates().
//
// Parallelism note: refine_nodes_two_phase fully drains its internal
// futures before returning, so swapping the two invocations does not
// introduce any cross-phase data races.
void
HGraph::cache_run_refine_two_phase(const DatasetPtr& data, BuildCachePlan& plan) {
    auto flatten_codes = this->basic_flatten_codes_;
    if (this->has_precise_reorder()) {
        flatten_codes = this->high_precise_codes_;
    }
    logger::debug(
        "[DIAG] refine flatten_codes quantizer = {} (basic={}, high_precise={})",
        flatten_codes->GetQuantizerName(),
        this->basic_flatten_codes_ ? this->basic_flatten_codes_->GetQuantizerName() : "null",
        this->high_precise_codes_ ? this->high_precise_codes_->GetQuantizerName() : "null");
    // The route entry point may itself be a cache miss. Give an empty entry point a
    // connection into the warm graph before refinement starts; otherwise misses can build
    // an isolated component while hit nodes only explore their own cached component.
    if (not plan.hit_ids.empty() and
        std::find(plan.missed_ids.begin(), plan.missed_ids.end(), this->entry_point_id_) !=
            plan.missed_ids.end()) {
        Vector<InnerIdType> entry_neighbors(allocator_);
        this->bottom_graph_->GetNeighbors(this->entry_point_id_, entry_neighbors);
        if (entry_neighbors.empty()) {
            entry_neighbors.push_back(plan.hit_ids.front());
            this->bottom_graph_->InsertNeighborsById(this->entry_point_id_, entry_neighbors);
        }
    }
    const bool unchanged_cache_membership =
        plan.missed_ids.empty() and plan.hit_ids.size() == this->cache_->source_ids_.size();
    this->refine_nodes_two_phase(data,
                                 plan.missed_ids,
                                 "missed_refine",
                                 1,
                                 0,  // 0 means use ef_construct_
                                 /*use_self_as_entry=*/false,
                                 flatten_codes,
                                 plan.inner_id_to_input_idx);
    this->refine_nodes_two_phase(data,
                                 plan.hit_ids,
                                 "hit_refine",
                                 1,
                                 this->ef_construct_ / 3,
                                 /*use_self_as_entry=*/unchanged_cache_membership,
                                 flatten_codes,
                                 plan.inner_id_to_input_idx);
    // Both refinement calls have joined all workers. As in PublishNode(), bulk Build
    // requires no concurrent external search; the helper relies on both preconditions.
    connect_cache_misses(
        this->bottom_graph_,
        plan.missed_ids,
        this->entry_point_id_,
        this->total_count_.load(),
        flatten_codes,
        allocator_,
        [&](InnerIdType id) {
            return this->collect_refine_candidates(
                data, id, plan.inner_id_to_input_idx.at(id), flatten_codes, 0, false);
        });
}

// Step 4: rebuild route graphs via ODescent.
void
HGraph::cache_rebuild_route_graphs(BuildCachePlan& plan) {
    this->route_graphs_.clear();
    if (plan.route_graph_ids.empty()) {
        return;
    }
    const auto route_graph_begin = build_cache_now_us();
    if (this->odescent_param_ == nullptr) {
        this->odescent_param_ = std::make_shared<ODescentParameter>();
    }
    auto build_data =
        this->has_precise_reorder() ? this->high_precise_codes_ : this->basic_flatten_codes_;
    for (auto& route_graph_id : plan.route_graph_ids) {
        odescent_param_->max_degree = bottom_graph_->MaximumDegree() / 2;
        ODescent sparse_odescent_builder(
            odescent_param_, build_data, allocator_, this->thread_pool_.get());
        auto graph = this->generate_one_route_graph();
        sparse_odescent_builder.Build(route_graph_id);
        sparse_odescent_builder.SaveGraph(graph);
        this->route_graphs_.emplace_back(graph);
    }
    const auto route_graph_elapsed = build_cache_now_us() - route_graph_begin;
    logger::info("[hgraph_build_cache] route_graph_build finished in {:.3f}s levels={}",
                 static_cast<double>(route_graph_elapsed) / 1000000.0,
                 this->route_graphs_.size());
}

}  // namespace vsag
