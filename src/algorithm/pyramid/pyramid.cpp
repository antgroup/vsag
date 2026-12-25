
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

#include "pyramid.h"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <unordered_set>

#include "algorithm/inner_index_interface.h"
#include "analyzer/analyzer.h"
#include "analyzer/pyramid_analyzer.h"
#include "datacell/compressed_graph_datacell_parameter.h"
#include "datacell/duplicate_group_resolver.h"
#include "datacell/flatten_build_utils.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/flatten_interface.h"
#include "datacell/graph_datacell_parameter.h"
#include "datacell/rabitq_split_datacell.h"
#include "dataset_impl.h"
#include "impl/distance_provider_for_graph.h"
#include "impl/graph_build_helper.h"
#include "impl/heap/standard_heap.h"
#include "impl/logger/logger.h"
#include "impl/odescent/odescent_graph_builder.h"
#include "impl/pipnn/pipnn_graph_builder.h"
#include "impl/pipnn/pipnn_incremental.h"
#include "impl/pruning_strategy.h"
#include "impl/reasoning/reasoning_context.h"
#include "io/common/io_parameter.h"
#include "io/memory_block_io/memory_block_io_parameter.h"
#include "pyramid_fast_build.h"
#include "quantization/transform_quantization/transform_quantizer_parameter.h"
#include "query_context.h"
#include "route_sq8_prepare.h"
#include "simd/bf16_simd.h"
#include "storage/empty_index_binary_set.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/tlv_section.h"
#include "utils/search_threshold.h"
#include "utils/slow_task_timer.h"
#include "utils/util_functions.h"
namespace vsag {

namespace {

bool
supports_parallel_encode(const FlattenInterfacePtr& codes) {
    const auto name = codes->GetQuantizerName();
    const auto terminal_name = GetBaseQuantizerName(name);
    return codes->InMemory() && (terminal_name == QUANTIZATION_TYPE_VALUE_FP32 ||
                                 terminal_name == QUANTIZATION_TYPE_VALUE_RABITQ ||
                                 terminal_name == QUANTIZATION_TYPE_VALUE_SQ8);
}

void
drain_futures(Vector<std::future<void>>& futures, std::exception_ptr first_exception = nullptr) {
    for (auto& future : futures) {
        try {
            future.get();
        } catch (...) {
            if (first_exception == nullptr) {
                first_exception = std::current_exception();
            }
        }
    }
    if (first_exception != nullptr) {
        std::rethrow_exception(first_exception);
    }
}

}  // namespace

const static float RADIUS_EPSILON = 1.1F;
static constexpr uint64_t SOURCE_ID_TABLE_MAGIC = 0x534F555243454944ULL;  // SOURCEID
FilterPtr
create_request_filter(const SearchRequest& request) {
    FilterPtr filter = nullptr;
    if (request.enable_filter_ && request.filter_ != nullptr) {
        filter = request.filter_;
    }
    if (request.enable_bitset_filter_ && request.bitset_filter_ != nullptr) {
        auto bitset_filter = std::make_shared<BlackListFilter>(request.bitset_filter_);
        if (filter == nullptr) {
            filter = bitset_filter;
        } else {
            auto combined = std::make_shared<CombinedFilter>();
            combined->AppendFilter(filter);
            combined->AppendFilter(bitset_filter);
            filter = combined;
        }
    }
    return filter;
}

std::vector<std::string>
split(const std::string& str, char delimiter) {
    auto vec = split_string(str, delimiter);
    vec.erase(
        std::remove_if(vec.begin(), vec.end(), [](const std::string& s) { return s.empty(); }),
        vec.end());
    return vec;
}

static inline uint64_t
get_suitable_ef_search(int64_t topk, int64_t data_num, uint64_t subindex_ef_search = 50) {
    auto topk_float = static_cast<float>(topk);
    if (data_num < 1'000) {
        return std::max(static_cast<uint64_t>(1.5F * topk_float), subindex_ef_search);
    }
    if (data_num < 100'000) {
        return std::max(static_cast<uint64_t>(2.0F * topk_float), subindex_ef_search * 2);
    }
    if (data_num < 1'000'000) {
        return std::max(static_cast<uint64_t>(3.0F * topk_float), subindex_ef_search * 4);
    }
    return std::max(static_cast<uint64_t>(4.0F * topk_float), subindex_ef_search * 8);
}

static inline std::optional<int64_t>
get_reorder_candidate_limit(bool use_reorder, float factor, int64_t topk, uint64_t ef_search) {
    if (not use_reorder or factor <= 1.0F) {
        return std::nullopt;
    }
    const auto amplified_topk = std::floor(static_cast<double>(topk) * factor);
    return amplified_topk >= static_cast<double>(ef_search) ? static_cast<int64_t>(ef_search)
                                                            : static_cast<int64_t>(amplified_topk);
}

InnerSearchParam
Pyramid::create_knn_search_param(const PyramidSearchParameters& parsed_param,
                                 int64_t k,
                                 const FilterPtr& filter,
                                 const std::optional<float>& threshold) const {
    CHECK_ARGUMENT(k > 0, fmt::format("k({}) must be greater than 0", k));
    CHECK_ARGUMENT(parsed_param.hierarchy_op == PyramidSearchParameters::HierarchyOp::SINGLE,
                   "multi-hierarchy search (union/intersection) is not yet implemented");
    auto ef_search_threshold =
        std::max<uint64_t>(AMPLIFICATION_FACTOR * k, static_cast<uint64_t>(1000));
    CHECK_ARGUMENT(  // NOLINT
        (1 <= parsed_param.ef_search) and (parsed_param.ef_search <= ef_search_threshold),
        fmt::format(
            "ef_search({}) must be in range [1, {}]", parsed_param.ef_search, ef_search_threshold));

    InnerSearchParam search_param;
    search_param.ef = std::max<uint64_t>(parsed_param.ef_search, static_cast<uint64_t>(k));
    search_param.radius = std::numeric_limits<float>::max();
    search_param.topk = threshold.has_value() ? static_cast<int64_t>(search_param.ef) : k;
    search_param.distance_threshold = threshold;
    search_param.enable_reorder = use_reorder_;
    search_param.search_mode = KNN_SEARCH;
    search_param.parallel_search_thread_count = parsed_param.parallel_search_thread_count;
    search_param.enable_rabitq_one_bit_search = parsed_param.has_rabitq_one_bit_search
                                                    ? parsed_param.rabitq_one_bit_search
                                                    : default_rabitq_one_bit_search_;

    // Keep the same contract as HGraph: a useful hop cap must exceed ef_search.
    if (static_cast<uint64_t>(parsed_param.hops_limit) <= parsed_param.ef_search) {
        search_param.hops_limit = std::numeric_limits<uint32_t>::max();
        if (parsed_param.hops_limit != std::numeric_limits<uint32_t>::max()) {
            logger::warn(
                fmt::format("hops_limit({}) is not greater than ef_search({}), ignoring hops_limit",
                            parsed_param.hops_limit,
                            parsed_param.ef_search));
        }
    } else {
        search_param.hops_limit = parsed_param.hops_limit;
    }
    if (this->support_duplicate_) {
        search_param.consider_duplicate = true;
    }

    if (parsed_param.enable_time_record) {
        search_param.time_cost = std::make_shared<Timer>();
        search_param.time_cost->SetThreshold(parsed_param.timeout_ms);
    }

    search_param.is_inner_id_allowed = this->create_search_filter(filter);
    return search_param;
}

GraphInterfaceParamPtr
Pyramid::make_route_graph_param(const GraphInterfaceParamPtr& bottom_graph_param) {
    auto bottom = std::static_pointer_cast<SparseGraphDatacellParameter>(bottom_graph_param);
    auto route = std::make_shared<SparseGraphDatacellParameter>();
    route->FromJson(bottom->ToJson());
    route->max_degree_ = bottom->max_degree_ / 2;
    return route;
}

GraphInterfaceParamPtr
Pyramid::make_root_graph_param(const GraphInterfaceParamPtr& child_graph_param,
                               GraphStorageTypes storage_type) {
    auto child = std::static_pointer_cast<SparseGraphDatacellParameter>(child_graph_param);
    if (storage_type == GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED) {
        CHECK_ARGUMENT(child->max_degree_ <= std::numeric_limits<uint8_t>::max(),
                       "Pyramid compressed root max_degree must not exceed 255");
        CHECK_ARGUMENT(not child->use_reverse_edges_,
                       "Pyramid compressed root does not support reverse edges");
        auto root = std::make_shared<CompressedGraphDatacellParameter>();
        root->max_degree_ = child->max_degree_;
        root->support_duplicate_ = child->support_duplicate_;
        return root;
    }
    auto root = std::make_shared<GraphDataCellParameter>();
    root->max_degree_ = child->max_degree_;
    root->support_remove_ = child->support_delete_;
    root->remove_flag_bit_ = child->remove_flag_bit_;
    root->support_duplicate_ = child->support_duplicate_;
    root->use_reverse_edges_ = child->use_reverse_edges_;
    root->io_parameter_ = std::make_shared<MemoryBlockIOParameter>();
    return root;
}

std::unique_ptr<IndexNode>
Pyramid::create_root_node(const GraphInterfaceParamPtr& child_graph_param,
                          uint32_t index_min_size,
                          const std::string& root_graph_type,
                          GraphStorageTypes root_graph_storage_type) {
    const bool multi_layer = root_graph_type == PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER;
    auto root_graph_param = multi_layer
                                ? make_root_graph_param(child_graph_param, root_graph_storage_type)
                                : child_graph_param;
    auto root = std::make_unique<IndexNode>(
        allocator_, root_graph_param, index_min_size, common_param_, child_graph_param);
    if (multi_layer) {
        root->enable_routing(make_route_graph_param(child_graph_param));
    }
    return root;
}

void
Pyramid::init_fused_root() {
    // A vector may belong to many paths. Store the shared codes once, alongside the
    // lexicographically first root. This selects the same owner even when a reader
    // lists named hierarchies in a different order.
    const auto owner = std::min_element(
        hierarchies_.begin(), hierarchies_.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.first < rhs.first;
        });
    auto& root = *owner->second->root;
    auto graph_param = std::dynamic_pointer_cast<GraphDataCellParameter>(make_root_graph_param(
        root.child_graph_param_, GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT));
    const bool supports_fused_metric = common_param_.metric_ == MetricType::METRIC_TYPE_L2SQR ||
                                       common_param_.metric_ == MetricType::METRIC_TYPE_IP;
    CHECK_ARGUMENT(supports_fused_metric, "Pyramid fused split requires L2 or IP");
    fused_codes_ = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(base_codes_);
    CHECK_ARGUMENT(fused_codes_ != nullptr, "Pyramid fused root requires RaBitQ split codes");
    fused_root_ = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param,
        fused_codes_->OneBitCodeSize(),
        fused_codes_->SupplementCodeSize(),
        common_param_,
        fused_codes_,
        fused_codes_->FusedFilterBits() == 3 and fused_codes_->FusedSupplementBits() == 5);
    fused_codes_->AttachFusedCodeStorage(fused_root_.get());
    root.graph_param_ = graph_param;
    root.graph_ = fused_root_;
    root.owns_shared_codes_ = true;
    fused_searcher_ = std::make_unique<HGraphRaBitQSearcher>(common_param_, points_mutex_);
}

void
Pyramid::restore_fused_model() {
    if (fused_root_ == nullptr) {
        return;
    }
    const auto code_count = base_codes_->TotalCount();
    CHECK_ARGUMENT(fused_root_->TotalCount() <= code_count, "fused Pyramid root is missing codes");
    CHECK_ARGUMENT(code_count <= fused_root_->Capacity(),
                   "fused Pyramid codes exceed root capacity");
    if (!fused_root_->CodecModel().empty()) {
        fused_codes_->ImportFusedCodec(fused_root_->CodecModel());
    } else {
        CHECK_ARGUMENT(code_count == 0, "missing fused Pyramid codec");
    }
}

int
Pyramid::draw_route_level(uint64_t max_degree) {
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    const auto sample =
        std::max(distribution(level_generator_), std::numeric_limits<double>::min());
    const double level_mult = 1.0 / std::log(static_cast<double>(max_degree));
    return static_cast<int>(-std::log(sample) * level_mult) - 1;
}

Vector<int>
Pyramid::sample_route_levels(const IndexNode& node, uint64_t count) {
    Vector<int> levels(allocator_);
    if (not node.has_routing()) {
        return levels;
    }
    levels.resize(count, -1);
    std::scoped_lock lock(random_generator_mutex_);
    for (uint64_t i = 0; i < count; ++i) {
        levels[i] = draw_route_level(node.graph_param_->max_degree_);
    }
    return levels;
}

void
Pyramid::insert_route_graph_point(const Hierarchy& hierarchy,
                                  const GraphInterfacePtr& graph,
                                  const FlattenInterfacePtr& codes,
                                  InnerIdType& entry_point,
                                  InnerIdType inner_id,
                                  const void* vector) {
    if (graph->CheckIdExists(inner_id)) {
        return;
    }
    LockGuard point_lock(points_mutex_, inner_id);
    if (graph->TotalCount() == 0) {
        graph->InsertNeighborsById(inner_id, Vector<InnerIdType>(allocator_));
        entry_point = inner_id;
        return;
    }
    InnerSearchParam param;
    param.ep = entry_point;
    param.ef = hierarchy.ef_construction;
    param.topk = static_cast<int64_t>(param.ef);
    param.search_mode = KNN_SEARCH;
    param.hops_limit = std::numeric_limits<uint32_t>::max();
    auto results = search_graph_for_add(graph, codes, inner_id, vector, param);
    mutually_connect_new_element(
        inner_id, results, graph, codes, points_mutex_, allocator_, hierarchy.alpha);
}

DistHeapPtr
Pyramid::search_graph_for_add(const GraphInterfacePtr& graph,
                              const FlattenInterfacePtr& codes,
                              InnerIdType inner_id,
                              const void* vector,
                              InnerSearchParam& search_param) {
    VisitedListGuard vl_guard(pool_.get());
    if (vector != nullptr and optimized_build_codes_ == nullptr) {
        return searcher_->Search(
            graph, codes, vl_guard.get(), vector, search_param, (LabelTablePtr) nullptr, nullptr);
    }

    DistHeapPtr results;
    if (optimized_build_codes_ != nullptr) {
        FlattenDistanceProvider distance_provider(
            codes, optimized_build_codes_->FactoryComputerForBuild(vector, inner_id));
        results = searcher_->Search(
            graph, distance_provider, vl_guard.get(), search_param, nullptr, nullptr);
    } else {
        FlattenIdDistanceProvider distance_provider(codes, inner_id);
        results = searcher_->Search(
            graph, distance_provider, vl_guard.get(), search_param, nullptr, nullptr);
    }
    if (not search_param.find_duplicate || results->Empty()) {
        return results;
    }

    const auto* data = results->GetData();
    auto min_distance = data[0].first;
    auto min_index = data[0].second;
    for (uint32_t i = 1; i < results->Size(); ++i) {
        if (data[i].first < min_distance) {
            min_distance = data[i].first;
            min_index = data[i].second;
        }
    }
    if (search_param.duplicate_distance_threshold > 0.0F) {
        if (min_distance <= search_param.duplicate_distance_threshold) {
            search_param.duplicate_id = min_index;
        }
    } else if (codes->CompareVectors(inner_id, min_index)) {
        search_param.duplicate_id = min_index;
    }
    return results;
}

void
Pyramid::connect_cached_graph_point(InnerIdType inner_id,
                                    const void* vector,
                                    const DistHeapPtr& candidates,
                                    const GraphInterfacePtr& graph,
                                    const FlattenInterfacePtr& codes,
                                    float alpha) {
    const auto max_degree = graph->MaximumDegree();

    // Cache rows are all visible before parallel refinement starts. Never hold the current-row
    // lock while acquiring a neighbor lock: two mutually selected rows would otherwise deadlock.
    Vector<InnerIdType> forward_neighbors(allocator_);
    {
        LockGuard current_lock(points_mutex_, inner_id);
        Vector<InnerIdType> existing_neighbors(allocator_);
        graph->GetNeighbors(inner_id, existing_neighbors);

        auto merged = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
        UnorderedSet<InnerIdType> seen(allocator_);
        seen.reserve(existing_neighbors.size() + (candidates == nullptr ? 0 : candidates->Size()));
        Vector<InnerIdType> filtered_neighbors(allocator_);
        filtered_neighbors.reserve(existing_neighbors.size());
        for (const auto neighbor : existing_neighbors) {
            if (neighbor != inner_id && seen.emplace(neighbor).second) {
                filtered_neighbors.push_back(neighbor);
            }
        }
        if (not filtered_neighbors.empty()) {
            auto computer = codes->FactoryComputer(vector);
            Vector<float> distances(filtered_neighbors.size(), allocator_);
            codes->Query(distances.data(),
                         computer,
                         filtered_neighbors.data(),
                         static_cast<InnerIdType>(filtered_neighbors.size()),
                         nullptr);
            for (uint64_t i = 0; i < filtered_neighbors.size(); ++i) {
                merged->Push(distances[i], filtered_neighbors[i]);
            }
        }
        if (candidates != nullptr) {
            while (not candidates->Empty()) {
                const auto candidate = candidates->Top();
                candidates->Pop();
                if (candidate.second != inner_id && seen.emplace(candidate.second).second) {
                    merged->Push(candidate.first, candidate.second);
                }
            }
        }
        if (not merged->Empty()) {
            select_edges_by_heuristic(merged, max_degree, codes, allocator_, alpha);
            forward_neighbors.reserve(merged->Size());
            while (not merged->Empty()) {
                forward_neighbors.push_back(merged->Top().second);
                merged->Pop();
            }
        }
        graph->InsertNeighborsById(inner_id, forward_neighbors);
    }

    Vector<InnerIdType> reverse_neighbors(allocator_);
    for (const auto neighbor : forward_neighbors) {
        LockGuard neighbor_lock(points_mutex_, neighbor);
        reverse_neighbors.clear();
        graph->GetNeighbors(neighbor, reverse_neighbors);
        if (std::find(reverse_neighbors.begin(), reverse_neighbors.end(), inner_id) !=
            reverse_neighbors.end()) {
            continue;
        }
        if (reverse_neighbors.size() < max_degree) {
            reverse_neighbors.push_back(inner_id);
            graph->InsertNeighborsById(neighbor, reverse_neighbors);
            continue;
        }

        auto reverse_candidates = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
        reverse_candidates->Push(codes->ComputePairVectors(neighbor, inner_id), inner_id);
        for (const auto existing_neighbor : reverse_neighbors) {
            reverse_candidates->Push(codes->ComputePairVectors(neighbor, existing_neighbor),
                                     existing_neighbor);
        }
        select_edges_by_heuristic(reverse_candidates, max_degree, codes, allocator_, alpha);
        reverse_neighbors.clear();
        reverse_neighbors.reserve(reverse_candidates->Size());
        while (not reverse_candidates->Empty()) {
            reverse_neighbors.push_back(reverse_candidates->Top().second);
            reverse_candidates->Pop();
        }
        graph->InsertNeighborsById(neighbor, reverse_neighbors);
    }
}

InnerIdType
Pyramid::add_routed_point(const Hierarchy& hierarchy,
                          IndexNode& node,
                          InnerIdType inner_id,
                          const void* vector,
                          uint64_t ef_construction,
                          bool use_self_as_entry,
                          int sampled_level) {
    const auto codes = construction_codes();

    const auto insert_locked = [&]() {
        const int current_top = static_cast<int>(node.routing_->graphs.size()) - 1;
        const bool bottom_was_empty = node.graph_->TotalCount() == 0;
        InnerIdType entry_point = node.entry_point_;

        InnerSearchParam route_param;
        route_param.ef = 1;
        route_param.topk = 1;
        route_param.search_mode = KNN_SEARCH;
        route_param.hops_limit = std::numeric_limits<uint32_t>::max();
        for (int route_level = current_top; route_level > sampled_level; --route_level) {
            route_param.ep = entry_point;
            auto result = search_graph_for_add(
                node.routing_->graphs[route_level], codes, inner_id, vector, route_param);
            if (not result->Empty()) {
                entry_point = result->Top().second;
            }
        }

        DistHeapPtr results = nullptr;
        InnerSearchParam bottom_param;
        bottom_param.ef = ef_construction == 0 ? hierarchy.ef_construction : ef_construction;
        bottom_param.topk = static_cast<int64_t>(bottom_param.ef);
        bottom_param.search_mode = KNN_SEARCH;
        bottom_param.hops_limit = 10000;
        if (support_duplicate_ && not use_self_as_entry) {
            bottom_param.find_duplicate = true;
            bottom_param.duplicate_query_id = inner_id;
        }

        bool has_cached_neighbors = false;
        if (use_self_as_entry) {
            SharedLock point_lock(points_mutex_, inner_id);
            has_cached_neighbors = node.graph_->GetNeighborSize(inner_id) > 0;
        }
        bottom_param.ep = use_self_as_entry && has_cached_neighbors ? inner_id : entry_point;
        if (not bottom_was_empty) {
            results = search_graph_for_add(node.graph_, codes, inner_id, vector, bottom_param);
        }

        if (support_duplicate_ && bottom_param.duplicate_id >= 0) {
            std::unique_lock label_lock(label_lookup_mutex_);
            node.graph_->SetDuplicateId(static_cast<InnerIdType>(bottom_param.duplicate_id),
                                        inner_id);
            return static_cast<InnerIdType>(bottom_param.duplicate_id);
        }

        if (use_self_as_entry) {
            connect_cached_graph_point(
                inner_id, vector, results, node.graph_, codes, hierarchy.alpha);
        } else {
            LockGuard point_lock(points_mutex_, inner_id);
            if (results == nullptr || results->Empty()) {
                node.graph_->InsertNeighborsById(inner_id, Vector<InnerIdType>(allocator_));
            } else {
                mutually_connect_new_element(inner_id,
                                             results,
                                             node.graph_,
                                             codes,
                                             points_mutex_,
                                             allocator_,
                                             hierarchy.alpha,
                                             &adaptive_pruning_);
            }
        }

        for (int route_level = current_top + 1; route_level <= sampled_level; ++route_level) {
            node.routing_->graphs.push_back(node.make_route_graph());
        }
        for (int route_level = 0; route_level <= sampled_level; ++route_level) {
            insert_route_graph_point(hierarchy,
                                     node.routing_->graphs[route_level],
                                     codes,
                                     entry_point,
                                     inner_id,
                                     vector);
        }
        if (bottom_was_empty || sampled_level > current_top) {
            node.entry_point_ = inner_id;
        }
        return inner_id;
    };

    std::shared_lock read_lock(node.mutex_);
    const int current_top = static_cast<int>(node.routing_->graphs.size()) - 1;
    const bool needs_structure_update =
        node.graph_->TotalCount() == 0 || sampled_level > current_top;
    if (not needs_structure_update) {
        return insert_locked();
    }
    read_lock.unlock();
    std::unique_lock write_lock(node.mutex_);
    const int updated_top = static_cast<int>(node.routing_->graphs.size()) - 1;
    const bool still_needs_structure_update =
        node.graph_->TotalCount() == 0 || sampled_level > updated_top;
    if (still_needs_structure_update) {
        return insert_locked();
    }
    write_lock.unlock();
    read_lock.lock();
    return insert_locked();
}

InnerIdType
Pyramid::resolve_entry_point(const IndexNode& node,
                             const VisitedListPtr& vl,
                             const void* query,
                             const FlattenInterfacePtr& codes,
                             const ComputerInterfacePtr& computer,
                             const InnerSearchParam& search_param,
                             QueryContext& ctx) const {
    InnerIdType entry_point = node.entry_point_;
    if (not node.has_routing()) {
        return entry_point;
    }

    InnerSearchParam route_param = search_param;
    route_param.ef = 1;
    route_param.topk = 1;
    route_param.search_mode = KNN_SEARCH;
    route_param.is_inner_id_allowed = nullptr;
    route_param.consider_duplicate = false;
    route_param.hops_limit = std::numeric_limits<uint32_t>::max();
    ScopedDistancePhase route_phase(ctx, DistanceEvaluationPhase::ROUTING);
    for (int64_t level = static_cast<int64_t>(node.routing_->graphs.size()) - 1; level >= 0;
         --level) {
        vl->Reset();
        route_param.ep = entry_point;
        auto result = searcher_->SearchWithPresetComputer(node.routing_->graphs[level],
                                                          codes,
                                                          vl,
                                                          query,
                                                          route_param,
                                                          nullptr,
                                                          &ctx,
                                                          nullptr,
                                                          computer);
        if (not result->Empty()) {
            entry_point = result->Top().second;
        }
    }
    vl->Reset();
    return entry_point;
}

void
Pyramid::run_parallel_insertions(
    const IndexNode& node,
    uint64_t count,
    const std::function<void(uint64_t index, int sampled_level)>& task) {
    const auto sampled_levels = sample_route_levels(node, count);
    const bool has_route_seed = not sampled_levels.empty();
    uint64_t seed_index = 0;
    if (has_route_seed) {
        seed_index = static_cast<uint64_t>(
            std::distance(sampled_levels.begin(),
                          std::max_element(sampled_levels.begin(), sampled_levels.end())));
        task(seed_index, sampled_levels[seed_index]);
    }

    const bool use_parallel = thread_pool_ != nullptr and not thread_pool_->IsCurrentThread();
    Vector<std::future<void>> futures(allocator_);
    if (use_parallel) {
        futures.reserve(has_route_seed ? count - 1 : count);
    }
    std::exception_ptr submit_exception = nullptr;
    try {
        for (uint64_t index = 0; index < count; ++index) {
            if (has_route_seed and index == seed_index) {
                continue;
            }
            const int sampled_level =
                has_route_seed ? sampled_levels[index] : std::numeric_limits<int>::min();
            if (use_parallel) {
                futures.push_back(thread_pool_->GeneralEnqueue(task, index, sampled_level));
            } else {
                task(index, sampled_level);
            }
        }
    } catch (...) {
        submit_exception = std::current_exception();
    }
    drain_futures(futures, submit_exception);
}

FlattenInterfacePtr
Pyramid::existing_route_build_codes() const {
    const bool use_precise = has_precise_reorder();
    auto codes = construction_codes();
    const auto& params = static_cast<const PyramidParameters&>(*create_param_ptr_);
    const auto& quantizer =
        (use_precise ? params.precise_codes_param : params.base_codes_param)->quantizer_parameter;
    const auto tq = std::dynamic_pointer_cast<TransformQuantizerParameter>(quantizer);
    // Plain base split follows HGraph's raw/SQ8 routing policy. Precise split and
    // transformed split stores can supply their own symmetric distances.
    if (codes->SupportSplitCodeStorage() and (use_precise or tq != nullptr)) {
        return codes;
    }
    const auto name = tq ? tq->GetBottomQuantizationName() : quantizer->GetTypeName();
    return name == QUANTIZATION_TYPE_VALUE_RABITQ ? raw_vector_ : codes;
}

bool
Pyramid::defer_pipnn_codes() const {
    // Plain split RaBitQ routes use a separate SQ8 store when raw vectors are absent.
    // Neither the bottom graphs nor those routes need the final codes.
    return graph_type_ == GRAPH_TYPE_VALUE_PIPNN &&
           pipnn_param_.build_quantization_type == QUANTIZATION_TYPE_VALUE_SQ8_LOCAL &&
           !pipnn_param_.incremental_add && fused_root_ == nullptr && raw_vector_ == nullptr &&
           base_codes_->SupportSplitCodeStorage() &&
           base_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_RABITQ &&
           !has_precise_reorder();
}

bool
Pyramid::needs_scalar_build_codes() const {
    if (defer_pipnn_codes()) {
        return false;
    }
    if (fused_root_ == nullptr || graph_type_ != GRAPH_TYPE_VALUE_PIPNN ||
        pipnn_param_.UsesRaBitQ()) {
        return true;
    }
    // Fused PiPNN builds the bottom graph from input rows. The remaining consumer
    // can only be an ODescent route using this same store; incremental routes use rows.
    return !pipnn_param_.incremental_add && existing_route_build_codes() == construction_codes() &&
           std::any_of(hierarchies_.begin(), hierarchies_.end(), [](const auto& item) {
               return item.second->root->has_routing();
           });
}

std::vector<int64_t>
Pyramid::build_by_batch_graph(const DatasetPtr& base) {
    const int64_t input_count = base->GetNumElements();
    const auto* data_vectors = get_data(base);
    const auto* data_ids = base->GetIds();
    const auto* source_ids = base->GetSourceID();
    Vector<int64_t> input_indices(allocator_);
    input_indices.reserve(static_cast<uint64_t>(input_count));
    std::vector<int64_t> failed_ids;
    if (graph_type_ == GRAPH_TYPE_VALUE_PIPNN) {
        UnorderedSet<LabelType> seen_labels(allocator_);
        for (int64_t input_index = 0; input_index < input_count; ++input_index) {
            if (seen_labels.emplace(data_ids[input_index]).second) {
                input_indices.emplace_back(input_index);
            } else {
                failed_ids.emplace_back(data_ids[input_index]);
            }
        }
        populate_hierarchy_trees(base, &input_indices);
    } else {
        for (int64_t input_index = 0; input_index < input_count; ++input_index) {
            input_indices.emplace_back(input_index);
        }
    }
    const auto data_num = static_cast<int64_t>(input_indices.size());
    {
        logger::info("[pyramid_build] phase=preprocess nodes={} deduped={} pipnn={}",
                     input_count,
                     data_num,
                     (graph_type_ == GRAPH_TYPE_VALUE_PIPNN));
    }

    const auto insert_codes = [&](const FlattenInterfacePtr& codes) {
        if (data_num == input_count) {
            ParallelBatchInsertVector(codes,
                                      static_cast<InnerIdType>(data_num),
                                      nullptr,
                                      this->thread_pool_.get(),
                                      this->build_thread_count_,
                                      [this, data_vectors](InnerIdType begin) {
                                          return element_ptr(data_vectors, begin);
                                      });
            return;
        }
        for (InnerIdType inner_id = 0; inner_id < data_num; ++inner_id) {
            codes->InsertVector(element_ptr(data_vectors, input_indices[inner_id]), inner_id);
        }
    };

    // A datacell's initial logical capacity may not have physical backing yet. As in
    // prepare_add_batch(), parallel writes are safe only after Resize actually grows each store.
    const bool storage_preallocated =
        data_num > static_cast<int64_t>(base_codes_->max_capacity_) and
        (not has_precise_reorder() or
         data_num > static_cast<int64_t>(precise_codes_->max_capacity_)) and
        (raw_vector_ == nullptr or data_num > static_cast<int64_t>(raw_vector_->max_capacity_)) and
        (extra_infos_ == nullptr or data_num > static_cast<int64_t>(extra_infos_->max_capacity_));
    const bool deferred_codes = defer_pipnn_codes();
    auto* centroid_codec = dynamic_cast<RaBitQSplitDataCellInterface*>(base_codes_.get());
    bool pending_centroid =
        deferred_codes and centroid_codec != nullptr and centroid_codec->CanTrainFromCentroidSum();
    const auto* scalar_rows = dynamic_cast<const RaBitQBuildRows*>(base_codes_.get());
    // Only budget the observation buffers against scalar storage the original build
    // actually allocated: direct fast-encode eight-bit split RaBitQ, no PCA.
    const bool observe_centroid = pending_centroid and data_num >= 16 and scalar_rows != nullptr and
                                  scalar_rows->SupportsRaBitQBuildRows(dim_) and
                                  data_num == input_count and hierarchies_.size() == 1 and
                                  not support_duplicate_ and not has_loaded_cache() and
                                  source_ids == nullptr and not pipnn_param_.add_use_codes and
                                  hierarchies_.begin()->second->root->children_.empty();
    if (pending_centroid and not observe_centroid) {
        train_for_build(base);
        pending_centroid = false;
    }
    resize(data_num, deferred_codes);
    for (InnerIdType inner_id = 0; inner_id < data_num; ++inner_id) {
        const auto input_index = input_indices[inner_id];
        label_table_->Insert(inner_id, data_ids[input_index]);
        if (source_ids != nullptr) {
            label_table_->InsertSourceId(inner_id, source_ids[input_index]);
        }
    }

    const auto encode_codes = [&] {
        if (optimized_build_codes_ != nullptr || fused_root_ != nullptr || deferred_codes) {
            AddBatch batch(allocator_);
            batch.storage_preallocated = storage_preallocated;
            batch.input_indices = input_indices;
            encode_add_batch(base, batch);
        } else {
            insert_codes(base_codes_);
            if (has_precise_reorder()) {
                insert_codes(precise_codes_);
            }
            if (raw_vector_ != nullptr) {
                insert_codes(raw_vector_);
            }
            const auto* extra_infos = base->GetExtraInfos();
            if (extra_infos_ != nullptr && extra_infos != nullptr) {
                CHECK_ARGUMENT(extra_infos_->max_capacity_ >= static_cast<uint64_t>(data_num),
                               "extra infos capacity is smaller than the data count");
                for (InnerIdType inner_id = 0; inner_id < data_num; ++inner_id) {
                    extra_infos_->InsertExtraInfo(
                        extra_infos + input_indices[inner_id] * extra_info_size_, inner_id);
                }
            }
        }
    };
    if (!deferred_codes) {
        encode_codes();
    }
    if (store_paths_) {
        for (const auto& [hierarchy_name, hierarchy] : hierarchies_) {
            uint64_t total_path_count = 0;
            bool has_paths = false;
            for (uint64_t offset = 0; offset < static_cast<uint64_t>(data_num); ++offset) {
                uint64_t path_count = 0;
                const auto input_index = static_cast<uint64_t>(input_indices[offset]);
                if (GetDatasetPaths(*base, hierarchy_name, input_index, path_count) != nullptr) {
                    has_paths = true;
                    total_path_count += path_count;
                }
            }
            if (has_paths) {
                auto writer = hierarchy->path_store->AcquireWriter();
                writer.Prepare(static_cast<uint64_t>(data_num), total_path_count);
                for (uint64_t offset = 0; offset < static_cast<uint64_t>(data_num); ++offset) {
                    uint64_t path_count = 0;
                    const auto input_index = static_cast<uint64_t>(input_indices[offset]);
                    const auto* paths =
                        GetDatasetPaths(*base, hierarchy_name, input_index, path_count);
                    if (paths != nullptr) {
                        writer.Insert(static_cast<InnerIdType>(offset), paths, path_count);
                    }
                }
            }
        }
    }
    if (not deferred_codes) {
        logger::info("[pyramid_build] phase=storage_encode nodes={}", data_num);
    }
    auto codes = construction_codes();
    // Scalar RaBitQ codes already provide symmetric SIMD distances; do not create SQ8 copies.
    const auto* build_vectors = optimized_build_codes_ == nullptr ? data_vectors : nullptr;

    // The parallel branch below requires a thread pool and more than one hierarchy; a
    // single-hierarchy or PiPNN build runs serially even when a thread pool is configured.
    const bool parallel_hierarchies =
        graph_type_ != GRAPH_TYPE_VALUE_PIPNN and thread_pool_ != nullptr and
        not thread_pool_->IsCurrentThread() and hierarchies_.size() > 1;
    {
        logger::info(
            "[pyramid_build] phase=graph_build builder={} nodes={} hierarchies={} parallel={}",
            (graph_type_ == GRAPH_TYPE_VALUE_PIPNN ? "pipnn" : "odescent"),
            data_num,
            hierarchies_.size(),
            parallel_hierarchies);
    }

    if (graph_type_ == GRAPH_TYPE_VALUE_PIPNN) {
        // Borrow input rows in their original dtype; no full FP32 expansion.
        const bool half_input = common_param_.data_type_ == DataTypes::DATA_TYPE_FP16 ||
                                common_param_.data_type_ == DataTypes::DATA_TYPE_BF16;
        // Reservoir caches are only supported for FP32 input; half input always builds cold.
        const bool cache_attempt = has_loaded_cache() and not half_input;
        std::vector<uint8_t> global_hits(static_cast<uint64_t>(data_num), 0);
        Vector<const float*> rows(allocator_);
        Vector<const uint16_t*> half_rows(allocator_);
        if (half_input) {
            half_rows.reserve(static_cast<uint64_t>(data_num));
        } else {
            rows.reserve(static_cast<uint64_t>(data_num));
        }
        for (const auto input_index : input_indices) {
            if (input_index < 0 or input_index >= input_count) {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    "PiPNN input index is outside the source dataset");
            }
            const auto* row = element_ptr(data_vectors, input_index);
            if (half_input) {
                half_rows.emplace_back(static_cast<const uint16_t*>(row));
            } else {
                rows.emplace_back(static_cast<const float*>(row));
            }
        }
        if (pipnn_param_.add_use_codes) {
            PiPNNGraphBuilder(pipnn_param_,
                              dim_,
                              common_param_.metric_,
                              allocator_,
                              thread_pool_.get(),
                              build_thread_count_)
                .AppendProjections(pipnn_projections_, rows);
        } else if (pipnn_param_.incremental_add && !pipnn_exact_codes()) {
            pipnn_exact_rows_.Resize(rows.size(), dim_, allocator_);
            for (size_t i = 0; i < rows.size(); ++i) {
                std::copy_n(rows[i], dim_, pipnn_exact_rows_.Row(i));
            }
        }
        FlattenInterfacePtr route_codes;
        if (pipnn_param_.UsesRaBitQ()) {
            route_codes = base_codes_;
        }
        uint64_t hierarchy_index = 0;
        for (const auto& [hname, hierarchy] : hierarchies_) {
            auto pipnn_phase_start = std::chrono::steady_clock::now();
            auto pipnn_parameter = pipnn_param_;
            pipnn_parameter.alpha = hierarchy->alpha;
            PiPNNGraphBuilder pipnn_builder(pipnn_parameter,
                                            static_cast<uint64_t>(dim_),
                                            common_param_.metric_,
                                            allocator_,
                                            this->thread_pool_.get(),
                                            this->build_thread_count_);
            if (pipnn_parameter.UsesRaBitQ()) {
                pipnn_builder.SetBuildCodes(*base_codes_);
            }
            // The policy, input rows and alpha are fixed within this hierarchy. Keep the
            // ordered IDs in the key because PiPNN partitions by local row position.
            using BuildKey = std::pair<uint32_t, Vector<InnerIdType>>;
            using Entry = std::pair<const BuildKey, GraphInterfacePtr>;
            std::map<BuildKey, GraphInterfacePtr, std::less<>, AllocatorWrapper<Entry>>
                built_graphs(allocator_);
            const bool reuse_graphs = !pipnn_parameter.incremental_add && !support_duplicate_ &&
                                      !cache_attempt && source_ids == nullptr;
            const bool compressed_root = hierarchy->root->graph_param_->graph_storage_type_ ==
                                         GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED;
            // Clang < 16 cannot capture structured bindings in lambdas, so alias `hname`.
            const auto& hierarchy_name = hname;
            Vector<int> prepared_route_levels(allocator_);
            std::unique_ptr<SQ8RoutePreparation> route_preparation;
            if (observe_centroid && hierarchy->root->has_routing() &&
                common_param_.metric_ == MetricType::METRIC_TYPE_L2SQR && !support_duplicate_ &&
                existing_route_build_codes() == nullptr &&
                SQ8RoutePreparation::FitsBuildBudget(data_num, dim_, 0)) {
                prepared_route_levels = sample_route_levels(*hierarchy->root, data_num);
                const auto selected = std::count_if(prepared_route_levels.begin(),
                                                    prepared_route_levels.end(),
                                                    [](int level) { return level >= 0; });
                if (selected > 0 &&
                    SQ8RoutePreparation::FitsBuildBudget(data_num, dim_, selected)) {
                    route_preparation = std::make_unique<SQ8RoutePreparation>(
                        data_num,
                        dim_,
                        std::span<const int>(prepared_route_levels),
                        ODescent::MakeSQ8BuildFlatten(common_param_));
                }
            }
            GraphBuildFunc build_graph = [&](GraphInterfacePtr& graph,
                                             const Vector<InnerIdType>& ids,
                                             uint32_t level,
                                             const std::string& node_path) {
                // `rows` is indexed by compacted inner id while `ids` is this node's own id
                // list, which is a strict subset as soon as an element is missing from the
                // node. Remap positionally for every level rather than assuming level 0 spans
                // the whole [0, data_num) range: the public path API currently requires at
                // least one path per element, but that caller-side invariant is not something
                // this builder should depend on.
                if (graph == fused_root_) {
                    // The fused slab and its external supplement grow together.
                    graph->Resize(static_cast<InnerIdType>(data_num));
                } else {
                    graph->SetMaxCapacity(static_cast<InnerIdType>(data_num));
                }
                // A compressed root sorts its neighbors. Only copy order-preserving graphs,
                // and keep each destination independent for subsequent inserts and deletes.
                if (reuse_graphs && (level != 0 || !compressed_root) &&
                    !graph->GetDuplicateTracker()) {
                    const auto [it, inserted] =
                        built_graphs.try_emplace(BuildKey{graph->MaximumDegree(), ids}, graph);
                    if (!inserted) {
                        Vector<InnerIdType> neighbors(allocator_);
                        for (const auto id : ids) {
                            neighbors.clear();
                            it->second->GetNeighbors(id, neighbors);
                            graph->InsertNeighborsById(id, neighbors);
                        }
                        return;
                    }
                }
                if (half_input) {
                    Vector<const uint16_t*> node_rows(allocator_);
                    node_rows.reserve(ids.size());
                    for (const auto id : ids) {
                        node_rows.emplace_back(half_rows[id]);
                    }
                    pipnn_builder.Build(graph, ids, node_rows, common_param_.data_type_);
                    return;
                }
                Vector<const float*> node_rows(allocator_);
                node_rows.reserve(ids.size());
                for (const auto id : ids) {
                    node_rows.emplace_back(rows[id]);
                }
                if (pipnn_parameter.incremental_add) {
                    auto state = std::make_shared<PiPNNIncrementalState>();
                    pipnn_builder.UpdateFromSharedRows(graph, ids, rows, *state);
                    pipnn_graph_states_[graph.get()] = std::move(state);
                    return;
                }
                std::vector<std::string> node_sources;
                if (source_ids != nullptr) {
                    node_sources.reserve(ids.size());
                    for (const auto id : ids) {
                        node_sources.emplace_back(source_ids[input_indices[id]]);
                    }
                }
                auto& graph_cache = cache_->CreateGraphCache(hierarchy_name, node_path);
                const auto imported_snapshot = graph_cache.pipnn;
                const uint64_t old_memory =
                    imported_snapshot == nullptr ? 0 : imported_snapshot->GetMemoryUsage();
                auto charge_snapshot = [&]() {
                    if (graph_cache.pipnn != nullptr) {
                        pipnn_cache_memory_.fetch_add(graph_cache.pipnn->GetMemoryUsage(),
                                                      std::memory_order_release);
                    }
                };
                pipnn_cache_memory_.fetch_sub(old_memory, std::memory_order_acq_rel);
                std::function<void(uint64_t, const float*)> observe_row;
                Vector<float> centroid_sum(allocator_);
                if (observe_centroid and pending_centroid and level == 0 and
                    ids.size() == static_cast<uint64_t>(data_num) and
                    std::is_sorted(ids.begin(), ids.end())) {
                    // Full root membership: IDs cover every original row in order.
                    centroid_sum.resize(dim_, 0.0F);
                    observe_row = [&](uint64_t local_id, const float* row) {
                        CHECK_ARGUMENT(ids[local_id] == local_id,
                                       "unexpected PiPNN centroid row order");
                        for (uint64_t d = 0; d < static_cast<uint64_t>(dim_); ++d) {
                            centroid_sum[d] += row[d];
                        }
                        if (route_preparation != nullptr) {
                            route_preparation->ObserveRow(local_id, row);
                        }
                        if (local_id + 1 == ids.size()) {
                            centroid_codec->TrainFromCentroidSum(centroid_sum.data(), ids.size());
                            pending_centroid = false;
                        }
                    };
                }
                try {
                    pipnn_builder.Build(graph,
                                        ids,
                                        node_rows,
                                        source_ids == nullptr ? nullptr : &node_sources,
                                        imported_snapshot.get(),
                                        &graph_cache.pipnn,
                                        observe_row);
                } catch (...) {
                    charge_snapshot();
                    throw;
                }
                charge_snapshot();
                if (cache_attempt) {
                    const auto hits =
                        graph_cache.pipnn == nullptr ? 0 : graph_cache.pipnn->reused_rows;
                    build_cache_hit_memberships_ += hits;
                    build_cache_missed_memberships_ += ids.size() - hits;
                    if (graph_cache.pipnn != nullptr) {
                        const auto& mask = graph_cache.pipnn->reuse_mask;
                        for (uint64_t row = 0; row < mask.size(); ++row) {
                            if (mask[row] != 0 and global_hits[ids[row]] == 0) {
                                global_hits[ids[row]] = 1;
                                ++build_cache_hit_nodes_;
                            }
                        }
                    }
                    build_cache_missed_nodes_ =
                        static_cast<uint64_t>(data_num) - build_cache_hit_nodes_;
                    build_cache_hit_rate_ = data_num == 0
                                                ? 0.0F
                                                : static_cast<float>(build_cache_hit_nodes_) /
                                                      static_cast<float>(data_num);
                }
            };
            hierarchy->root->Build(build_graph);

            auto& root = *hierarchy->root;
            if (root.has_routing()) {
                auto route_levels = prepared_route_levels.empty()
                                        ? sample_route_levels(root, static_cast<uint64_t>(data_num))
                                        : std::move(prepared_route_levels);
                if (route_preparation != nullptr && route_preparation->Ready()) {
                    route_codes = route_preparation->Codes();
                } else {
                    route_preparation.reset();
                }
                if (support_duplicate_) {
                    auto sampled_levels = route_levels;
                    std::fill(route_levels.begin(), route_levels.end(), -1);
                    DuplicateGroupResolver resolver(root.graph_.get(), allocator_);
                    for (InnerIdType id = 0; id < data_num; ++id) {
                        const auto representative = resolver.Resolve(id);
                        route_levels[representative] =
                            std::max(route_levels[representative], sampled_levels[id]);
                    }
                }
                const auto max_route = std::max_element(route_levels.begin(), route_levels.end());
                const int max_route_level = max_route == route_levels.end() ? -1 : *max_route;
                if (max_route != route_levels.end() and max_route_level >= 0) {
                    if (!pipnn_parameter.incremental_add && route_codes == nullptr) {
                        route_codes = existing_route_build_codes();
                        if (route_codes == nullptr) {
                            route_codes = ODescent::MakeSQ8BuildFlatten(common_param_);
                            route_codes->Train(data_vectors, input_count);
                            route_codes->Resize(data_num);
                            insert_codes(route_codes);
                        }
                    }
                    root.entry_point_ =
                        static_cast<InnerIdType>(std::distance(route_levels.begin(), max_route));
                    root.routing_->graphs.reserve(static_cast<uint64_t>(max_route_level) + 1);
                }
                for (int level = 0; level <= max_route_level; ++level) {
                    Vector<InnerIdType> route_ids(allocator_);
                    for (InnerIdType id = 0; id < data_num; ++id) {
                        if (route_levels[id] >= level) {
                            route_ids.emplace_back(id);
                        }
                    }
                    auto route_graph = root.make_route_graph();
                    route_graph->SetMaxCapacity(static_cast<InnerIdType>(data_num));
                    if (pipnn_parameter.incremental_add) {
                        auto state = std::make_shared<PiPNNIncrementalState>();
                        pipnn_builder.UpdateFromSharedRows(route_graph, route_ids, rows, *state);
                        pipnn_graph_states_[route_graph.get()] = std::move(state);
                    } else {
                        auto route_param = std::make_shared<ODescentParameter>(*odescent_param_);
                        route_param->max_degree = route_graph->MaximumDegree();
                        route_param->alpha = hierarchy->alpha;
                        ODescent builder(route_param, route_codes, allocator_, thread_pool_.get());
                        if (route_preparation != nullptr) {
                            Vector<InnerIdType> compact_ids(allocator_);
                            compact_ids.reserve(route_ids.size());
                            for (auto id : route_ids) {
                                compact_ids.emplace_back(route_preparation->CompactId(id));
                            }
                            builder.BuildRouteGraph(
                                compact_ids, route_graph, build_thread_count_, &route_ids);
                        } else {
                            builder.BuildRouteGraph(route_ids, route_graph, build_thread_count_);
                        }
                    }
                    root.routing_->graphs.emplace_back(std::move(route_graph));
                }
            }
            const auto hierarchy_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - pipnn_phase_start)
                                          .count();
            logger::info("[pyramid_build] phase=graph_build hierarchy={}/{} duration={}ms",
                         ++hierarchy_index,
                         hierarchies_.size(),
                         hierarchy_ms);
        }
    } else if (thread_pool_ != nullptr && not thread_pool_->IsCurrentThread() &&
               hierarchies_.size() > 1) {
        const auto parallel_start = std::chrono::steady_clock::now();
        auto build_flatten = ODescent::CreateBuildFlatten(codes, build_vectors, data_num);
        Vector<std::future<void>> futures(allocator_);
        futures.reserve(hierarchies_.size());
        std::exception_ptr submit_exception = nullptr;
        try {
            for (const auto& [hname, h_ptr] : hierarchies_) {
                auto* hierarchy = h_ptr.get();
                futures.push_back(
                    thread_pool_->GeneralEnqueue([&, codes, build_flatten, hierarchy]() {
                        // Each builder mutates its degree while traversing hierarchy nodes.
                        auto builder_param = std::make_shared<ODescentParameter>(*odescent_param_);
                        ODescent builder(builder_param,
                                         codes,
                                         allocator_,
                                         nullptr,
                                         true,
                                         build_vectors,
                                         data_num,
                                         build_flatten);
                        hierarchy->root->Build(builder);
                    }));
            }
        } catch (...) {
            submit_exception = std::current_exception();
        }
        drain_futures(futures, submit_exception);
        const auto parallel_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - parallel_start)
                                     .count();
        logger::info(
            "[pyramid_build] phase=graph_build builder=odescent "
            "parallel_hierarchies_completed={} duration={}ms",
            hierarchies_.size(),
            parallel_ms);
    } else {
        ODescent graph_builder(std::make_shared<ODescentParameter>(*odescent_param_),
                               codes,
                               allocator_,
                               this->thread_pool_.get(),
                               true,
                               build_vectors,
                               data_num);
        uint64_t hi = 0;
        for (const auto& [hname, h_ptr] : hierarchies_) {
            auto od_phase_start = std::chrono::steady_clock::now();
            h_ptr->root->Build(graph_builder);
            logger::info("[pyramid_build] phase=graph_build hierarchy={}/{} duration={}ms",
                         hi + 1,
                         hierarchies_.size(),
                         std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - od_phase_start)
                             .count());
            ++hi;
        }
    }
    {
        // The graph phase is over; with deferred split RaBitQ the code encoding below
        // runs after the PiPNN pipelines are released, so it is reported separately.
        logger::info("[pyramid_build] phase=graph_build_complete");
    }
    if (deferred_codes) {
        // All PiPNN pipelines and the optional SQ8 routing store have been destroyed.
        if (pending_centroid) {
            // A flat or incomplete root never ran the first-scan observer.
            train_for_build(base);
        }
        resize_code_storage(data_num);
        // Keep concurrent source accesses within one bounded, monotonically advancing window.
        const uint64_t rows_per_window = std::max<uint64_t>(
            1, (128ULL * 1024 * 1024) / (static_cast<uint64_t>(dim_) * sizeof(float)));
        for (uint64_t begin = 0; begin < input_indices.size(); begin += rows_per_window) {
            const auto end = std::min<uint64_t>(begin + rows_per_window, input_indices.size());
            AddBatch batch(allocator_);
            batch.first_inner_id = static_cast<InnerIdType>(begin);
            batch.storage_preallocated = storage_preallocated;
            batch.input_indices.assign(input_indices.data() + begin, input_indices.data() + end);
            encode_add_batch(base, batch);
        }
        logger::info("[pyramid_build] phase=storage_encode nodes={} deferred=true", data_num);
    }
    cur_element_count_ = data_num;
    return failed_ids;
}

DatasetPtr
Pyramid::KnnSearch(const DatasetPtr& query,
                   int64_t k,
                   const std::string& parameters,
                   const FilterPtr& filter) const {
    SearchStatistics stats;
    QueryContext ctx{.alloc = this->allocator_, .stats = &stats};

    const auto threshold = ParseSearchThreshold(parameters);
    auto parsed_param = PyramidSearchParameters::FromJson(parameters);
    ctx.rabitq_error_rate = parsed_param.rabitq_error_rate;
    auto search_param = this->create_knn_search_param(parsed_param, k, filter, threshold);
    const auto reorder_candidate_limit =
        get_reorder_candidate_limit(use_reorder_, parsed_param.topk_factor, k, search_param.ef);
    const bool collect_rabitq_lower_bounds = search_param.enable_rabitq_one_bit_search and
                                             use_reorder_ and
                                             base_codes_->SupportSplitCodeStorage();
    std::string hierarchy_name =
        parsed_param.hierarchies.empty() ? "" : parsed_param.hierarchies[0];
    DistanceRecordVector rabitq_lower_bound_candidates(allocator_);
    std::mutex rabitq_lower_bound_mutex;
    SearchFunc search_func = [&](const IndexNode* node, const VisitedListPtr& vl) {
        DistanceRecordVector local_candidates(allocator_);
        auto* candidates = collect_rabitq_lower_bounds ? &local_candidates : nullptr;
        auto result = this->search_node(node,
                                        vl,
                                        search_param,
                                        query,
                                        base_codes_,
                                        ctx,
                                        parsed_param.subindex_ef_search,
                                        candidates);
        if (candidates != nullptr and not candidates->empty()) {
            std::lock_guard lock(rabitq_lower_bound_mutex);
            rabitq_lower_bound_candidates.insert(
                rabitq_lower_bound_candidates.end(), candidates->begin(), candidates->end());
        }
        return result;
    };

    auto result =
        this->search_impl(query,
                          search_func,
                          search_param,
                          k,
                          reorder_candidate_limit,
                          ctx,
                          hierarchy_name,
                          collect_rabitq_lower_bounds ? &rabitq_lower_bound_candidates : nullptr);
    result->Statistics(stats.Dump());
    return FilterDatasetByThreshold(result, threshold, allocator_, k);
}

DatasetPtr
Pyramid::RangeSearch(const DatasetPtr& query,
                     float radius,
                     const std::string& parameters,
                     const FilterPtr& filter,
                     int64_t limited_size) const {
    CHECK_ARGUMENT(radius >= 0.0F, "radius must be non-negative");

    SearchStatistics stats;
    QueryContext ctx{.alloc = this->allocator_, .stats = &stats};

    auto parsed_param = PyramidSearchParameters::FromJson(parameters);
    ctx.rabitq_error_rate = parsed_param.rabitq_error_rate;
    CHECK_ARGUMENT(parsed_param.hierarchy_op == PyramidSearchParameters::HierarchyOp::SINGLE,
                   "multi-hierarchy search (union/intersection) is not yet implemented");
    InnerSearchParam search_param;
    search_param.ef = parsed_param.ef_search;
    search_param.radius = radius * RADIUS_EPSILON;
    search_param.search_mode = RANGE_SEARCH;
    search_param.parallel_search_thread_count = parsed_param.parallel_search_thread_count;
    search_param.enable_rabitq_one_bit_search = parsed_param.has_rabitq_one_bit_search
                                                    ? parsed_param.rabitq_one_bit_search
                                                    : default_rabitq_one_bit_search_;
    search_param.topk = limited_size == -1 ? std::numeric_limits<int64_t>::max() : limited_size;

    if (parsed_param.enable_time_record) {
        search_param.time_cost = std::make_shared<Timer>();
        search_param.time_cost->SetThreshold(parsed_param.timeout_ms);
    }

    if (this->support_duplicate_) {
        search_param.consider_duplicate = true;
    }

    search_param.is_inner_id_allowed = this->create_search_filter(filter);
    const bool collect_rabitq_lower_bounds = search_param.enable_rabitq_one_bit_search and
                                             use_reorder_ and
                                             base_codes_->SupportSplitCodeStorage();
    std::string hierarchy_name =
        parsed_param.hierarchies.empty() ? "" : parsed_param.hierarchies[0];
    DistanceRecordVector rabitq_lower_bound_candidates(allocator_);
    std::mutex rabitq_lower_bound_mutex;
    SearchFunc search_func = [&](const IndexNode* node, const VisitedListPtr& vl) {
        DistanceRecordVector local_candidates(allocator_);
        auto* candidates = collect_rabitq_lower_bounds ? &local_candidates : nullptr;
        auto result = this->search_node(node,
                                        vl,
                                        search_param,
                                        query,
                                        base_codes_,
                                        ctx,
                                        parsed_param.subindex_ef_search,
                                        candidates);
        if (candidates != nullptr and not candidates->empty()) {
            std::lock_guard lock(rabitq_lower_bound_mutex);
            rabitq_lower_bound_candidates.insert(
                rabitq_lower_bound_candidates.end(), candidates->begin(), candidates->end());
        }
        return result;
    };

    auto result =
        this->search_impl(query,
                          search_func,
                          search_param,
                          search_param.topk,
                          std::nullopt,
                          ctx,
                          hierarchy_name,
                          collect_rabitq_lower_bounds ? &rabitq_lower_bound_candidates : nullptr);
    auto filtered = FilterDatasetByThreshold(result, radius, allocator_);
    // Keep traversal slack internal, including after precise reorder.
    filtered->Statistics(stats.Dump());
    return filtered;
}

DatasetPtr
Pyramid::SearchWithRequest(const SearchRequest& request) const {
    ValidateSearchThreshold(request.threshold_);
    SearchStatistics stats;
    QueryContext ctx{.alloc = this->allocator_, .stats = &stats};
    if (request.search_allocator_ != nullptr) {
        ctx.alloc = request.search_allocator_;
    }

    const auto& query = request.query_;
    CHECK_ARGUMENT(query != nullptr, "query dataset is required");
    CHECK_ARGUMENT(get_data(query) != nullptr, "query vectors is required");

    const bool is_knn = request.mode_ == SearchMode::KNN_SEARCH;
    if (is_knn) {
        this->validate_knn_args(query, request.topk_);
    } else {
        CHECK_ARGUMENT(request.mode_ == SearchMode::RANGE_SEARCH, "unsupported search mode");
        this->validate_range_args(query, request.radius_, request.limited_size_);
        CHECK_ARGUMENT(request.expected_labels_.empty(),
                       "Pyramid reasoning only supports KNN search requests");
    }
    CHECK_ARGUMENT(not request.enable_attribute_filter_,
                   "Pyramid SearchWithRequest does not support attribute filters");

    auto parsed_param = PyramidSearchParameters::FromJson(request.params_str_);
    ctx.rabitq_error_rate = parsed_param.rabitq_error_rate;
    const auto request_filter = create_request_filter(request);
    InnerSearchParam search_param;
    if (is_knn) {
        search_param = this->create_knn_search_param(
            parsed_param, request.topk_, request_filter, request.threshold_);
    } else {
        CHECK_ARGUMENT(parsed_param.hierarchy_op == PyramidSearchParameters::HierarchyOp::SINGLE,
                       "multi-hierarchy search (union/intersection) is not yet implemented");
        search_param.ef = parsed_param.ef_search;
        search_param.radius = request.radius_ * RADIUS_EPSILON;
        search_param.search_mode = RANGE_SEARCH;
        search_param.enable_reorder = use_reorder_;
        search_param.parallel_search_thread_count = parsed_param.parallel_search_thread_count;
        search_param.enable_rabitq_one_bit_search = parsed_param.has_rabitq_one_bit_search
                                                        ? parsed_param.rabitq_one_bit_search
                                                        : default_rabitq_one_bit_search_;
        search_param.topk = request.limited_size_ == -1 ? std::numeric_limits<int64_t>::max()
                                                        : request.limited_size_;
        if (this->support_duplicate_) {
            search_param.consider_duplicate = true;
        }
        if (parsed_param.enable_time_record) {
            search_param.time_cost = std::make_shared<Timer>();
            search_param.time_cost->SetThreshold(parsed_param.timeout_ms);
        }
        search_param.is_inner_id_allowed = this->create_search_filter(request_filter);
    }
    // Setup reasoning context if expected labels are provided.
    std::shared_ptr<ReasoningContext> reasoning_ctx;
    if (is_knn && not request.expected_labels_.empty()) {
        reasoning_ctx = std::make_shared<ReasoningContext>(ctx.alloc);
        reasoning_ctx->SetSearchParams(
            request.topk_, "Pyramid", use_reorder_, request_filter != nullptr);

        UnorderedMap<int64_t, InnerIdType> label_to_inner_id(ctx.alloc);
        Vector<InnerIdType> expected_inner_ids(ctx.alloc);
        {
            std::lock_guard lock(cur_element_count_mutex_);
            for (const auto& label : request.expected_labels_) {
                // `true` = return_even_removed: include removed labels so reasoning can diagnose them.
                auto [success, inner_id] = label_table_->TryGetIdByLabel(label, true);
                if (success) {
                    label_to_inner_id[label] = inner_id;
                }
            }
            expected_inner_ids.reserve(label_to_inner_id.size());
            for (const auto& [label, inner_id] : label_to_inner_id) {
                expected_inner_ids.push_back(inner_id);
            }
        }

        Vector<int64_t> expected_labels_vec(
            request.expected_labels_.begin(), request.expected_labels_.end(), ctx.alloc);
        reasoning_ctx->InitializeExpectedTargets(expected_labels_vec,
                                                 label_to_inner_id);  // [reasoning]
        auto precise_flatten = raw_vector_ != nullptr ? raw_vector_ : precise_codes_;
        if (precise_flatten != nullptr && not expected_inner_ids.empty()) {
            auto computer = precise_flatten->FactoryComputer(get_data(query));
            Vector<float> true_dists(expected_inner_ids.size(), ctx.alloc);
            precise_flatten->Query(true_dists.data(),
                                   computer,
                                   expected_inner_ids.data(),
                                   static_cast<InnerIdType>(expected_inner_ids.size()),
                                   &ctx);
            for (uint64_t i = 0; i < expected_inner_ids.size(); ++i) {
                reasoning_ctx->SetTrueDistance(expected_inner_ids[i],
                                               true_dists[i]);  // [reasoning]
            }
        }
        ctx.reasoning_ctx = reasoning_ctx.get();
    }

    const bool collect_rabitq_lower_bounds = search_param.enable_rabitq_one_bit_search and
                                             use_reorder_ and
                                             base_codes_->SupportSplitCodeStorage();
    DistanceRecordVector rabitq_lower_bound_candidates(ctx.alloc);
    std::mutex rabitq_lower_bound_mutex;
    SearchFunc search_func = [&](const IndexNode* node, const VisitedListPtr& vl) {
        DistanceRecordVector local_candidates(ctx.alloc);
        auto* candidates = collect_rabitq_lower_bounds ? &local_candidates : nullptr;
        auto node_result = this->search_node(node,
                                             vl,
                                             search_param,
                                             query,
                                             base_codes_,
                                             ctx,
                                             parsed_param.subindex_ef_search,
                                             candidates);
        if (candidates != nullptr && not candidates->empty()) {
            std::lock_guard lock(rabitq_lower_bound_mutex);
            rabitq_lower_bound_candidates.insert(
                rabitq_lower_bound_candidates.end(), candidates->begin(), candidates->end());
        }
        return node_result;
    };

    std::string hierarchy_name =
        parsed_param.hierarchies.empty() ? "" : parsed_param.hierarchies[0];
    const auto final_topk = is_knn ? request.topk_ : search_param.topk;
    const auto reorder_candidate_limit =
        is_knn ? get_reorder_candidate_limit(
                     use_reorder_, parsed_param.topk_factor, request.topk_, search_param.ef)
               : std::optional<int64_t>{};
    auto result =
        this->search_impl(query,
                          search_func,
                          search_param,
                          final_topk,
                          reorder_candidate_limit,
                          ctx,
                          hierarchy_name,
                          collect_rabitq_lower_bounds ? &rabitq_lower_bound_candidates : nullptr);
    if (is_knn) {
        result = FilterDatasetByThreshold(result, request.threshold_, ctx.alloc, request.topk_);
    } else {
        result = FilterDatasetByThreshold(result, request.radius_, ctx.alloc);
    }
    if (reasoning_ctx) {
        Vector<InnerIdType> result_inner_ids(ctx.alloc);
        const auto* result_ids = result->GetIds();
        const auto num_results = result->GetDim();
        result_inner_ids.reserve(static_cast<size_t>(num_results));
        {
            std::lock_guard lock(cur_element_count_mutex_);
            for (int64_t i = 0; i < num_results && result_ids != nullptr; ++i) {
                // `true` = return_even_removed: match the same behavior used for expected_labels.
                auto [success, inner_id] = label_table_->TryGetIdByLabel(result_ids[i], true);
                if (success) {
                    result_inner_ids.push_back(inner_id);
                }
            }
        }
        reasoning_ctx->MarkResult(result_inner_ids);         // [reasoning]
        reasoning_ctx->DiagnoseExpectedTargets();            // [reasoning]
        result->Reasoning(reasoning_ctx->GenerateReport());  // [reasoning]
    }

    result->Statistics(stats.Dump());
    return result;
}

DistHeapPtr
Pyramid::search_fused_root(const IndexNode& root,
                           const VisitedListPtr& vl,
                           const DatasetPtr& query,
                           InnerSearchParam params,
                           int64_t final_topk,
                           QueryContext& ctx) const {
    std::shared_lock root_lock(root.mutex_);
    if (root.status_ != IndexNode::Status::GRAPH) {
        return nullptr;
    }
    bool fused_finalized = false;
    const auto* vector = get_data(query);
    params.rabitq_fused_computer = fused_codes_->FactoryFusedComputer(vector);
    params.ep = root.entry_point_;
    if (root.has_routing()) {
        ScopedDistancePhase route_phase(ctx, DistanceEvaluationPhase::ROUTING);
        const auto& routing_graphs = root.routing_->graphs;
        for (uint64_t i = routing_graphs.size(); i > 0; --i) {
            const auto& graph = routing_graphs[i - 1];
            params.ep = fused_searcher_->Route(
                graph, fused_root_, base_codes_, params.rabitq_fused_computer, params.ep, true);
        }
    }
    params.topk = final_topk;
    auto result = fused_searcher_->Search(
        fused_root_, base_codes_, vl, vector, params, &ctx, nullptr, &fused_finalized);
    return fused_finalized ? result : nullptr;
}

DatasetPtr
Pyramid::search_impl(const DatasetPtr& query,
                     const SearchFunc& search_func,
                     InnerSearchParam& search_param,
                     int64_t final_topk,
                     std::optional<int64_t> reorder_candidate_limit,
                     QueryContext& ctx,
                     const std::string& hierarchy_name,
                     const DistanceRecordVector* rabitq_lower_bound_candidates) const {
    auto h_iter = hierarchies_.find(hierarchy_name);
    CHECK_ARGUMENT(h_iter != hierarchies_.end(),
                   fmt::format("unknown hierarchy name: '{}'", hierarchy_name));
    const auto& h = *h_iter->second;

    std::vector<std::vector<std::string>> parsed_query_paths;
    const auto load_query_paths = [&](const std::string& name) {
        if (const auto* legacy_paths = query->GetPaths(name)) {
            parsed_query_paths = parse_path(legacy_paths[0]);
            return true;
        }

        uint64_t path_count = 0;
        const auto* paths = GetDatasetPaths(*query, name, 0, path_count);
        if (paths == nullptr) {
            return false;
        }
        parsed_query_paths.reserve(path_count);
        for (uint64_t i = 0; i < path_count; ++i) {
            parsed_query_paths.push_back(split(paths[i], PART_SLASH));
        }
        return true;
    };
    bool has_query_paths = load_query_paths(hierarchy_name);
    if (not has_query_paths && not hierarchy_name.empty()) {
        has_query_paths = load_query_paths("");
    }
    if (!has_query_paths) {
        std::shared_lock root_lock(h.root->mutex_);
        CHECK_ARGUMENT(h.root->status_ != IndexNode::Status::NO_INDEX,
                       "query_path is required when level0 is not built");
    }
    CHECK_ARGUMENT(get_data(query) != nullptr, "query vectors is required");

    DistHeapPtr search_result = std::make_shared<StandardHeap<true, false>>(ctx.alloc, -1);

    std::shared_lock<std::shared_mutex> lock(resize_mutex_);
    VisitedListGuard vl_guard(pool_.get());
    const VisitedListPtr& vl = vl_guard.get();
    bool fused_finalized = false;
    if (!has_query_paths && h.root->owns_shared_codes_ && search_param.search_mode == KNN_SEARCH &&
        search_param.enable_rabitq_one_bit_search && !reorder_candidate_limit.has_value() &&
        ctx.reasoning_ctx == nullptr) {
        auto result = search_fused_root(*h.root, vl, query, search_param, final_topk, ctx);
        if (result != nullptr) {
            search_result = std::move(result);
            fused_finalized = true;
        }
    }
    if (has_query_paths) {
        if (search_param.parallel_search_thread_count > 1 and this->thread_pool_ == nullptr) {
            std::call_once(parallel_without_pool_warned_, []() {
                logger::warn(
                    "pyramid: `parallelism` is ignored because this index has no thread pool; "
                    "create the index with a Resource that provides a ThreadPool, or build with "
                    "build_thread_count > 1, to search routed sub-graphs in parallel");
            });
        }
        search_hierarchy(
            h, search_func, vl, search_result, parsed_query_paths, search_param, ctx.reasoning_ctx);
    } else if (!fused_finalized) {
        h.root->Search(search_func, vl, search_result, search_param.ef, ctx.reasoning_ctx);
    }

    if (use_reorder_ && !fused_finalized) {
        if (reorder_candidate_limit.has_value()) {
            while (search_result->Size() > reorder_candidate_limit.value()) {
                search_result->Pop();
            }
        }
        search_result = this->reorder_->Reorder(
            search_result,
            get_data(query),
            reorder_candidate_limit.has_value() ? final_topk : search_param.topk,
            ctx,
            nullptr,
            rabitq_lower_bound_candidates);
    }

    if (search_result->Empty()) {
        return DatasetImpl::MakeEmptyDataset();
    }

    while (not search_result->Empty() && (search_result->Size() > final_topk ||
                                          search_result->Top().first > search_param.radius)) {
        search_result->Pop();
    }

    // return result
    auto result = Dataset::Make();
    auto target_size = static_cast<int64_t>(search_result->Size());
    if (target_size == 0) {
        result->Dim(0)->NumElements(1);
        return result;
    }
    result->Dim(target_size)->NumElements(1)->Owner(true, ctx.alloc);
    auto* ids = static_cast<int64_t*>(ctx.alloc->Allocate(sizeof(int64_t) * target_size));
    result->Ids(ids);
    auto* dists = static_cast<float*>(ctx.alloc->Allocate(sizeof(float) * target_size));
    result->Distances(dists);
    char* extra_infos = nullptr;
    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        extra_infos = static_cast<char*>(
            ctx.alloc->Allocate(static_cast<int64_t>(extra_info_size_ * target_size)));
        result->ExtraInfos(extra_infos)->ExtraInfoSize(static_cast<int64_t>(extra_info_size_));
    }
    for (int64_t j = target_size - 1; j >= 0; --j) {
        dists[j] = search_result->Top().first;
        auto inner_id = search_result->Top().second;
        ids[j] = label_table_->GetLabelById(inner_id);
        if (extra_infos != nullptr) {
            extra_infos_->GetExtraInfoById(inner_id, extra_infos + extra_info_size_ * j);
        }
        search_result->Pop();
    }
    return result;
}

int64_t
Pyramid::GetNumElements() const {
    auto total = static_cast<int64_t>(base_codes_->TotalCount());
    auto deleted = delete_count_.load();
    return total > deleted ? total - deleted : 0;
}

int64_t
Pyramid::GetNumberRemoved() const {
    return delete_count_.load();
}

uint64_t
Pyramid::GetMemoryUsage() const {
    auto detail = GetMemoryUsageDetail();
    uint64_t memory = sizeof(Pyramid);
    for (const auto& [name, usage] : detail) {
        (void)name;
        memory += usage;
    }
    return memory;
}

std::unordered_map<std::string, uint64_t>
Pyramid::GetMemoryUsageDetail() const {
    std::unique_lock add_lock(pipnn_add_mutex_, std::defer_lock);
    if (pipnn_param_.incremental_add) {
        add_lock.lock();
    }
    std::shared_lock resize_lock(resize_mutex_);
    std::unordered_map<std::string, uint64_t> memory_usage;
    memory_usage["pipnn_build_cache"] = pipnn_cache_memory_.load(std::memory_order_acquire);
    memory_usage["points_mutex"] = points_mutex_ == nullptr ? 0 : points_mutex_->GetMemoryUsage();
    memory_usage["pool"] = pool_ == nullptr ? 0 : pool_->GetMemoryUsage();
    memory_usage["label_table"] = label_table_ == nullptr ? 0 : label_table_->GetMemoryUsage();
    memory_usage["base_codes"] = base_codes_ == nullptr ? 0 : base_codes_->GetMemoryUsage();
    if (precise_codes_ != nullptr) {
        memory_usage["precise_codes"] = precise_codes_->GetMemoryUsage();
    }
    if (raw_vector_ != nullptr) {
        memory_usage["raw_vector"] = raw_vector_->GetMemoryUsage();
    }
    if (extra_infos_ != nullptr) {
        memory_usage["extra_infos"] = extra_infos_->GetMemoryUsage();
    }
    uint64_t hierarchy_memory = hierarchies_.bucket_count() *
                                (sizeof(decltype(hierarchies_)::value_type) + sizeof(uint32_t));
    uint64_t route_memory = 0;
    for (const auto& [name, hierarchy] : hierarchies_) {
        hierarchy_memory +=
            name.capacity() + 1 + sizeof(Hierarchy) + hierarchy->name.capacity() + 1;
        hierarchy_memory += hierarchy->no_build_levels.capacity() * sizeof(int32_t);
        const auto [node_memory, node_routing_memory] = hierarchy->root->get_memory_usage_detail();
        hierarchy_memory += node_memory - node_routing_memory;
        route_memory += node_routing_memory;
    }
    memory_usage["hierarchies"] = hierarchy_memory;
    memory_usage["root_route_graphs"] = route_memory;
    if (pipnn_projections_.projections.Size() != 0U) {
        memory_usage["pipnn_global_sketches"] =
            pipnn_projections_.planes.capacity() * sizeof(float) +
            pipnn_projections_.projections.MemoryUsage() + pipnn_projections_.norms.MemoryUsage();
    }
    if (!pipnn_row_view_.rows.empty()) {
        const auto& view = pipnn_row_view_;
        memory_usage["pipnn_exact_row_view"] = view.rows.capacity() * sizeof(const float*) +
                                               view.owned.capacity() * sizeof(FlattenCodesLease);
        if (!view.owned.empty()) {
            memory_usage["pipnn_exact_row_view"] +=
                view.owned.size() * pipnn_exact_codes()->GetQuantizerCodeSize();
        }
    }
    if (pipnn_exact_rows_.Size() != 0U) {
        memory_usage["pipnn_shared_fp32"] = pipnn_exact_rows_.MemoryUsage();
    }
    for (const auto& [graph, state] : pipnn_graph_states_) {
        memory_usage["pipnn_incremental"] += state->MemoryUsage();
    }
    return memory_usage;
}

bool
Pyramid::UpdateId(int64_t old_id, int64_t new_id) {
    if (fused_root_ == nullptr || old_id == new_id) {
        return InnerIndexInterface::UpdateId(old_id, new_id);
    }
    std::unique_lock storage_lock(resize_mutex_);
    std::scoped_lock label_lock(label_lookup_mutex_);
    label_table_->UpdateLabel(
        old_id, new_id, [&](InnerIdType id) { fused_root_->SetLabel(id, new_id); });
    return true;
}

uint32_t
Pyramid::Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
    if (mode != RemoveMode::MARK_REMOVE) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "Pyramid only supports MARK_REMOVE");
    }
    std::scoped_lock lock(this->label_lookup_mutex_, this->cur_element_count_mutex_);
    uint32_t delete_count = this->label_table_->MarkRemove(ids);
    delete_count_.fetch_add(delete_count, std::memory_order_relaxed);
    return delete_count;
}

void
Pyramid::Serialize(StreamWriter& writer) const {
    label_table_->Serialize(writer);
    serialize_source_id_table(writer);
    base_codes_->Serialize(writer);
    if (has_precise_reorder()) {
        precise_codes_->Serialize(writer);
    }
    if (raw_vector_ != nullptr) {
        raw_vector_->Serialize(writer);
    }

    auto pyramid_param = std::dynamic_pointer_cast<PyramidParameters>(create_param_ptr_);
    if (pyramid_param && pyramid_param->has_hierarchies) {
        uint64_t hierarchy_count = hierarchies_.size();
        StreamWriter::WriteObj(writer, hierarchy_count);
        for (const auto& [hname, h_ptr] : hierarchies_) {
            StreamWriter::WriteString(writer, hname);
            h_ptr->root->Serialize(writer);
        }
    } else {
        const auto& hierarchy = *hierarchies_.at("");
        hierarchy.root->Serialize(writer);
    }

    if (store_paths_) {
        serialize_paths(writer);
    }

    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        extra_infos_->Serialize(writer);
    }

    // serialize footer (introduced since v0.15)
    JsonType basic_info;
    if (pipnn_param_.incremental_add) {
        basic_info["pipnn_incremental_version"].SetInt(pipnn_param_.add_use_codes ? 3 : 2);
        if (pipnn_param_.add_use_codes) {
            if (cur_element_count_ != 0) {
                pipnn_projections_.WriteSketches(writer);
            }
        } else if (!pipnn_exact_codes()) {
            pipnn_exact_rows_.Write(writer);
        }
        for (auto& graph : pipnn_graphs_in_path_order()) {
            auto it = pipnn_graph_states_.find(graph.get());
            bool present = it != pipnn_graph_states_.end();
            StreamWriter::WriteObj(writer, present);
            if (present) {
                it->second->Serialize(writer, false);
            }
        }
    }
    basic_info["max_capacity"].SetInt(max_capacity_);
    // Persist the user-facing common fields so the index can be rebuilt from the footer alone
    // (older files do not contain them and still require the original build parameters).
    basic_info["dim"].SetInt(dim_);
    basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    basic_info["extra_info_size"].SetInt(static_cast<int64_t>(extra_info_size_));
    basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    write_index_footer(writer, basic_info);
}

void
Pyramid::serialize_source_id_table(StreamWriter& writer) const {
    if (not persist_source_id_) {
        return;
    }
    const auto& source_ids = label_table_->GetSourceIdTableRef();
    StreamWriter::WriteObj(writer, SOURCE_ID_TABLE_MAGIC);
    StreamWriter::WriteObj(writer, static_cast<uint64_t>(source_ids.size()));
    for (const auto& source_id : source_ids) {
        StreamWriter::WriteString(writer, source_id);
    }
}

void
Pyramid::deserialize_source_id_table(StreamReader& reader) {
    if (not persist_source_id_) {
        return;
    }
    uint64_t magic = 0;
    StreamReader::ReadObj(reader, magic);
    if (magic != SOURCE_ID_TABLE_MAGIC) {
        throw VsagException(ErrorType::READ_ERROR, "missing Pyramid source_id_table marker");
    }
    uint64_t count = 0;
    StreamReader::ReadObj(reader, count);
    if (count > label_table_->label_table_.size()) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "corrupted Pyramid source_id_table count");
    }
    Vector<std::string> source_ids(count, std::string{}, allocator_);
    for (uint64_t i = 0; i < count; ++i) {
        source_ids[i] = StreamReader::ReadString(reader);
    }
    label_table_->ReplaceSourceIdTable(std::move(source_ids));
}

MetadataPtr
Pyramid::collect_streaming_header() const {
    CHECK_ARGUMENT(!pipnn_param_.incremental_add,
                   "incremental PiPNN requires file or binary-set serialization");
    auto metadata = std::make_shared<Metadata>();
    metadata->Set("format", "vsag_stream_v1");
    metadata->Set("index_name", this->GetName());

    JsonType basic_info;
    basic_info["max_capacity"].SetInt(max_capacity_);
    basic_info["dim"].SetInt(dim_);
    basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    basic_info["extra_info_size"].SetInt(static_cast<int64_t>(extra_info_size_));
    basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    metadata->Set(BASIC_INFO, basic_info);

    JsonType manifest;
    auto label_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    auto base_tag = static_cast<uint32_t>(StreamSerializationTag::BASE_CODES);
    auto hierarchy_tag = static_cast<uint32_t>(StreamSerializationTag::PYRAMID_HIERARCHIES);
    AppendStreamingManifestBlock(manifest,
                                 label_tag,
                                 StreamSerializationBlockCurrentVersion(label_tag),
                                 StreamSerializationTagCritical(label_tag));
    AppendStreamingManifestBlock(manifest,
                                 base_tag,
                                 StreamSerializationBlockCurrentVersion(base_tag),
                                 StreamSerializationTagCritical(base_tag));
    if (this->has_precise_reorder()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::HIGH_PRECISION_CODES);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    if (this->raw_vector_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::RAW_VECTOR);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    AppendStreamingManifestBlock(manifest,
                                 hierarchy_tag,
                                 StreamSerializationBlockCurrentVersion(hierarchy_tag),
                                 StreamSerializationTagCritical(hierarchy_tag));
    if (store_paths_) {
        const auto path_tag = static_cast<uint32_t>(StreamSerializationTag::PYRAMID_PATHS);
        AppendStreamingManifestBlock(manifest,
                                     path_tag,
                                     StreamSerializationBlockCurrentVersion(path_tag),
                                     StreamSerializationTagCritical(path_tag));
    }
    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::EXTRA_INFO);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    metadata->Set("block_manifest", manifest);
    metadata->SetEmptyIndex(this->GetNumElements() == 0);
    return metadata;
}

void
Pyramid::serialize_hierarchies(StreamWriter& writer) const {
    auto pyramid_param = std::dynamic_pointer_cast<PyramidParameters>(create_param_ptr_);
    if (pyramid_param && pyramid_param->has_hierarchies) {
        uint64_t hierarchy_count = hierarchies_.size();
        StreamWriter::WriteObj(writer, hierarchy_count);
        for (const auto& [hname, h_ptr] : hierarchies_) {
            StreamWriter::WriteString(writer, hname);
            h_ptr->root->Serialize(writer);
        }
    } else {
        const auto& hierarchy = *hierarchies_.at("");
        hierarchy.root->Serialize(writer);
    }
}

void
Pyramid::serialize_streaming_body(StreamWriter& writer) const {
    auto label_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    auto base_tag = static_cast<uint32_t>(StreamSerializationTag::BASE_CODES);
    auto hierarchy_tag = static_cast<uint32_t>(StreamSerializationTag::PYRAMID_HIERARCHIES);

    WriteStreamingBlock(
        writer, label_tag, StreamSerializationTagCritical(label_tag), [this](StreamWriter& w) {
            this->label_table_->Serialize(w);
        });
    WriteStreamingBlock(
        writer, base_tag, StreamSerializationTagCritical(base_tag), [this](StreamWriter& w) {
            this->base_codes_->Serialize(w);
        });
    if (this->has_precise_reorder()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::HIGH_PRECISION_CODES);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& w) {
                this->precise_codes_->Serialize(w);
            });
    }
    if (this->raw_vector_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::RAW_VECTOR);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& w) {
                this->raw_vector_->Serialize(w);
            });
    }
    WriteStreamingBlock(writer,
                        hierarchy_tag,
                        StreamSerializationTagCritical(hierarchy_tag),
                        [this](StreamWriter& w) { this->serialize_hierarchies(w); });
    if (store_paths_) {
        const auto path_tag = static_cast<uint32_t>(StreamSerializationTag::PYRAMID_PATHS);
        WriteStreamingBlock(
            writer, path_tag, StreamSerializationTagCritical(path_tag), [this](StreamWriter& w) {
                this->serialize_paths(w);
            });
    }
    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::EXTRA_INFO);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& w) {
                this->extra_infos_->Serialize(w);
            });
    }
}

void
Pyramid::deserialize_hierarchies(StreamReader& reader, const JsonType& basic_info) {
    auto param_json = JsonType::Parse(basic_info[INDEX_PARAM].GetString());
    if (param_json.Contains(PYRAMID_HIERARCHIES)) {
        uint64_t hierarchy_count = 0;
        StreamReader::ReadObj(reader, hierarchy_count);
        CHECK_ARGUMENT(hierarchy_count == hierarchies_.size(),
                       fmt::format("serialized hierarchy count ({}) != config ({})",
                                   hierarchy_count,
                                   hierarchies_.size()));
        for (uint64_t i = 0; i < hierarchy_count; ++i) {
            std::string hname = StreamReader::ReadString(reader);
            auto h_iter = hierarchies_.find(hname);
            CHECK_ARGUMENT(h_iter != hierarchies_.end(),
                           fmt::format("deserialized hierarchy '{}' not in config", hname));
            h_iter->second->root->Deserialize(reader);
        }
    } else {
        auto h_iter = hierarchies_.find("");
        CHECK_ARGUMENT(
            h_iter != hierarchies_.end(),
            "deserialized single-hierarchy index but current config has named hierarchies");
        h_iter->second->root->Deserialize(reader);
    }
}

void
Pyramid::deserialize_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    this->read_streaming_body(reader, metadata);
}

void
Pyramid::load_streaming_body(StreamReader& reader,
                             const MetadataPtr& metadata,
                             const LoadParameters& parameters) {
    (void)parameters;
    this->read_streaming_body(reader, metadata);
}

void
Pyramid::read_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    pipnn_row_view_ = {};
    auto basic_info = metadata->Get(BASIC_INFO);
    auto max_capacity = basic_info["max_capacity"].GetInt();
    if (basic_info.Contains(INDEX_PARAM)) {
        auto index_param = std::make_shared<PyramidParameters>();
        index_param->FromString(basic_info[INDEX_PARAM].GetString());
        if (not this->create_param_ptr_->CheckCompatibility(index_param)) {
            auto message = fmt::format("Pyramid index parameter not match, current: {}, new: {}",
                                       this->create_param_ptr_->ToString(),
                                       index_param->ToString());
            logger::error(message);
            throw VsagException(ErrorType::INVALID_ARGUMENT, message);
        }
    }
    bool loaded_label_table = false;
    bool loaded_base_codes = false;
    bool loaded_precise_codes = false;
    bool loaded_raw_vector = false;
    bool loaded_hierarchies = false;
    bool loaded_paths = false;
    bool loaded_extra_info = false;

    while (true) {
        auto block_header = StreamBlockHeader::Read(reader);
        if (block_header.IsSectionEnd()) {
            break;
        }
        BoundedForwardReader block_reader(&reader, block_header.value_len);
        if (!StreamSerializationBlockVersionSupported(block_header.tag,
                                                      block_header.block_version)) {
            if (block_header.IsCritical()) {
                throw VsagException(
                    ErrorType::UNSUPPORTED_INDEX_OPERATION,
                    fmt::format("unsupported Pyramid streaming block version: tag={}, "
                                "name={}, version={}, flags={}, value_len={}",
                                block_header.tag,
                                StreamSerializationTagName(block_header.tag),
                                block_header.block_version,
                                block_header.flags,
                                block_header.value_len));
            }
            block_reader.SkipRemaining();
            continue;
        }

        switch (static_cast<StreamSerializationTag>(block_header.tag)) {
            case StreamSerializationTag::LABEL_TABLE:
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->label_table_->Deserialize(block);
                });
                this->delete_count_.store(
                    static_cast<int64_t>(this->label_table_->GetAllDeletedIds().size()),
                    std::memory_order_relaxed);
                loaded_label_table = true;
                break;
            case StreamSerializationTag::BASE_CODES:
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->base_codes_->Deserialize(block);
                });
                this->cur_element_count_ = this->base_codes_->TotalCount();
                loaded_base_codes = true;
                break;
            case StreamSerializationTag::HIGH_PRECISION_CODES:
                if (this->has_precise_reorder()) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            this->precise_codes_->Deserialize(block);
                        });
                    loaded_precise_codes = true;
                }
                break;
            case StreamSerializationTag::RAW_VECTOR:
                if (this->raw_vector_ != nullptr) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            this->raw_vector_->Deserialize(block);
                        });
                    loaded_raw_vector = true;
                }
                break;
            case StreamSerializationTag::PYRAMID_HIERARCHIES:
                ReadSeekableBlockPayload(
                    block_reader, block_header, [this, &basic_info](StreamReader& block) {
                        this->deserialize_hierarchies(block, basic_info);
                    });
                loaded_hierarchies = true;
                break;
            case StreamSerializationTag::PYRAMID_PATHS:
                if (loaded_paths) {
                    throw VsagException(ErrorType::READ_ERROR,
                                        "duplicate Pyramid streaming paths block");
                }
                if (not loaded_base_codes) {
                    throw VsagException(ErrorType::READ_ERROR,
                                        "Pyramid streaming paths block precedes base codes");
                }
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->deserialize_paths(block, static_cast<uint64_t>(this->cur_element_count_));
                });
                loaded_paths = true;
                break;
            case StreamSerializationTag::EXTRA_INFO:
                if (loaded_extra_info) {
                    throw VsagException(ErrorType::READ_ERROR,
                                        "duplicate Pyramid streaming extra_info block");
                }
                if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            this->extra_infos_->Deserialize(block);
                        });
                }
                loaded_extra_info = true;
                break;
            default:
                if (block_header.IsCritical()) {
                    throw VsagException(
                        ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        fmt::format("unknown Pyramid streaming serialization block: "
                                    "tag={}, name={}, version={}, flags={}, "
                                    "value_len={}",
                                    block_header.tag,
                                    StreamSerializationTagName(block_header.tag),
                                    block_header.block_version,
                                    block_header.flags,
                                    block_header.value_len));
                }
                break;
        }
        block_reader.SkipRemaining();
    }

    if (!loaded_label_table || !loaded_base_codes || !loaded_hierarchies) {
        throw VsagException(ErrorType::READ_ERROR,
                            "Pyramid streaming serialization required block is missing");
    }
    if (this->has_precise_reorder() && !loaded_precise_codes) {
        throw VsagException(ErrorType::READ_ERROR,
                            "Pyramid streaming serialization precise codes block is missing");
    }
    if (this->raw_vector_ != nullptr && !loaded_raw_vector) {
        throw VsagException(ErrorType::READ_ERROR,
                            "Pyramid streaming serialization raw vector block is missing");
    }
    if (store_paths_ && !loaded_paths) {
        throw VsagException(ErrorType::READ_ERROR,
                            "Pyramid streaming serialization paths block is missing");
    }
    if (extra_info_size_ > 0 && extra_infos_ != nullptr && !loaded_extra_info) {
        throw VsagException(ErrorType::READ_ERROR,
                            "Pyramid streaming serialization extra_info block is missing");
    }

    restore_fused_model();
    disable_pipnn_incremental_add();  // Streaming snapshots contain no PiPNN state.
    label_table_->TrimUnusedSlots(base_codes_->TotalCount());
    resize(max_capacity);
    this->current_memory_usage_ = static_cast<int64_t>(this->CalSerializeSize());
}

void
Pyramid::disable_pipnn_incremental_add() {
    if (!pipnn_param_.incremental_add) {
        return;
    }
    pipnn_param_.incremental_add = false;
    pipnn_param_.add_use_codes = false;
    auto parameters = std::make_shared<PyramidParameters>(
        *std::static_pointer_cast<PyramidParameters>(create_param_ptr_));
    parameters->pipnn_param = pipnn_param_;
    create_param_ptr_ = std::move(parameters);
}

void
Pyramid::Deserialize(StreamReader& reader) {
    pipnn_row_view_ = {};
    // try to deserialize footer (only in new version)
    JsonType basic_info;
    if (not read_index_footer(reader, basic_info)) {
        throw VsagException(ErrorType::READ_ERROR, "failed to read index footer");
    }
    auto max_capacity = basic_info["max_capacity"].GetInt();
    auto param_json = JsonType::Parse(basic_info[INDEX_PARAM].GetString());
    auto index_param = std::make_shared<PyramidParameters>();
    index_param->FromJson(param_json);
    if (not this->create_param_ptr_->CheckCompatibility(index_param)) {
        auto message = fmt::format("Pyramid index parameter not match, current: {}, new: {}",
                                   this->create_param_ptr_->ToString(),
                                   index_param->ToString());
        logger::error(message);
        throw VsagException(ErrorType::INVALID_ARGUMENT, message);
    }
    BufferStreamReader buffer_reader(
        &reader, std::numeric_limits<uint64_t>::max(), this->allocator_);

    label_table_->Deserialize(buffer_reader);
    deserialize_source_id_table(buffer_reader);
    delete_count_.store(static_cast<int64_t>(label_table_->GetAllDeletedIds().size()),
                        std::memory_order_relaxed);
    base_codes_->Deserialize(buffer_reader);
    if (has_precise_reorder()) {
        precise_codes_->Deserialize(buffer_reader);
    }
    if (raw_vector_ != nullptr) {
        raw_vector_->Deserialize(buffer_reader);
    }
    cur_element_count_ = base_codes_->TotalCount();

    label_table_->TrimUnusedSlots(base_codes_->TotalCount());

    if (param_json.Contains(PYRAMID_HIERARCHIES)) {
        uint64_t hierarchy_count = 0;
        StreamReader::ReadObj(buffer_reader, hierarchy_count);
        CHECK_ARGUMENT(hierarchy_count == hierarchies_.size(),
                       fmt::format("serialized hierarchy count ({}) != config ({})",
                                   hierarchy_count,
                                   hierarchies_.size()));
        for (uint64_t i = 0; i < hierarchy_count; ++i) {
            std::string hname = StreamReader::ReadString(buffer_reader);
            auto h_iter = hierarchies_.find(hname);
            CHECK_ARGUMENT(h_iter != hierarchies_.end(),
                           fmt::format("deserialized hierarchy '{}' not in config", hname));
            h_iter->second->root->Deserialize(buffer_reader);
        }
    } else {
        auto h_iter = hierarchies_.find("");
        CHECK_ARGUMENT(
            h_iter != hierarchies_.end(),
            "deserialized single-hierarchy index but current config has named hierarchies");
        h_iter->second->root->Deserialize(buffer_reader);
    }

    if (store_paths_) {
        deserialize_paths(buffer_reader, static_cast<uint64_t>(cur_element_count_));
    }

    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        extra_infos_->Deserialize(buffer_reader);
    }

    restore_fused_model();
    if (pipnn_param_.incremental_add && basic_info.Contains("pipnn_incremental_version")) {
        const auto version = basic_info["pipnn_incremental_version"].GetInt();
        CHECK_ARGUMENT(pipnn_param_.add_use_codes ? (version == 2 || version == 3)
                                                  : (version == 1 || version == 2),
                       "PiPNN snapshot distance mode does not match index configuration");
        std::vector<uint8_t> recovered;
        const bool migrate_exact = version == 2 && pipnn_param_.add_use_codes;
        std::optional<uint64_t> exact_offset;
        if (version == 3) {
            if (cur_element_count_ != 0) {
                pipnn_projections_.ReadSketches(buffer_reader,
                                                cur_element_count_,
                                                dim_,
                                                pipnn_param_.hash_plane_count,
                                                allocator_);
                CHECK_ARGUMENT(
                    pipnn_projections_.norms.Size() ==
                        (common_param_.metric_ == MetricType::METRIC_TYPE_IP ? 0
                                                                             : cur_element_count_),
                    "invalid PiPNN sketch norms");
            }
        } else if (migrate_exact) {
            // In v2 the shared FP32 rows precede each graph's saved projection planes.
            // Revisit these rows after recovering the planes used by the writer.
            if (!pipnn_exact_codes()) {
                uint64_t elements;
                StreamReader::ReadObj(buffer_reader, elements);
                const auto count = static_cast<uint64_t>(cur_element_count_);
                exact_offset = buffer_reader.GetCursor();
                const bool valid_vector_shape =
                    dim_ != 0 && count <= UINT64_MAX / dim_ && elements == count * dim_ &&
                    elements <= (UINT64_MAX - *exact_offset) / sizeof(float);
                CHECK_ARGUMENT(valid_vector_shape, "bad PiPNN shared FP32 snapshot");
                buffer_reader.Seek(*exact_offset + elements * sizeof(float));
            }
        } else if (!pipnn_exact_codes()) {
            if (version == 2) {
                pipnn_exact_rows_.Read(buffer_reader, cur_element_count_, dim_, false, allocator_);
            } else {
                pipnn_exact_rows_.Resize(cur_element_count_, dim_, allocator_);
                recovered.resize(cur_element_count_);
            }
        }
        for (auto& graph : pipnn_graphs_in_path_order()) {
            bool present = false;
            StreamReader::ReadObj(buffer_reader, present);
            if (present) {
                auto state = std::make_shared<PiPNNIncrementalState>();
                state->Deserialize(
                    buffer_reader,
                    cur_element_count_,
                    dim_,
                    pipnn_param_.hash_plane_count,
                    std::min<uint64_t>(graph->MaxCapacity(), cur_element_count_),
                    allocator_,
                    version == 1 ? PiPNNVectorPayload::Restore : PiPNNVectorPayload::Absent);
                if (pipnn_param_.add_use_codes) {
                    if (migrate_exact && pipnn_projections_.planes.empty()) {
                        pipnn_projections_.planes = state->planes;
                    }
                    CHECK_ARGUMENT(state->planes == pipnn_projections_.planes,
                                   "inconsistent PiPNN projection planes across Pyramid graphs");
                }
                if (version == 1) {
                    for (size_t i = 0; !recovered.empty() && i < state->ids.size(); ++i) {
                        const auto id = state->ids[i];
                        std::copy_n(state->GetVector(i), dim_, pipnn_exact_rows_.Row(id));
                        recovered[id] = 1;
                    }
                    state->DropOwnedRows();
                }
                pipnn_graph_states_[graph.get()] = std::move(state);
            }
        }
        if (migrate_exact) {
            if (exact_offset) {
                buffer_reader.PushSeek(*exact_offset);
            }
            restore_pipnn_projections_from_exact(buffer_reader);
            if (exact_offset) {
                buffer_reader.PopSeek();
            }
        }
        // A v1 cosine flat-only member may have only a normalized query code.
        if (std::find(recovered.begin(), recovered.end(), 0) != recovered.end()) {
            pipnn_graph_states_.clear();
            pipnn_exact_rows_ = {};
            disable_pipnn_incremental_add();
        }
    } else {
        disable_pipnn_incremental_add();
    }
    resize(max_capacity);
    this->current_memory_usage_ = this->CalSerializeSize();
}

InnerIndexPtr
Pyramid::ExportModel(const IndexCommonParam& param) const {
    auto index = std::make_shared<Pyramid>(this->create_param_ptr_, param);
    if (index->use_reorder_ != this->use_reorder_) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "Export model's pyramid reorder config mismatched");
    }
    this->base_codes_->ExportModel(index->base_codes_);
    if (fused_root_ != nullptr && !fused_root_->CodecModel().empty()) {
        index->fused_root_->SetCodecModel(fused_root_->CodecModel());
        index->restore_fused_model();
    }
    if (has_precise_reorder()) {
        if (index->precise_codes_ == nullptr) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "Export model's pyramid precise codes is empty");
        }
        this->precise_codes_->ExportModel(index->precise_codes_);
    }
    if (raw_vector_ != nullptr) {
        if (index->raw_vector_ == nullptr) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "Export model's pyramid raw vector is empty");
        }
        this->raw_vector_->ExportModel(index->raw_vector_);
    }
    index->current_memory_usage_ = index->CalSerializeSize();
    return index;
}

void
Pyramid::validate_input_vectors(const DatasetPtr& base) const {
    CHECK_ARGUMENT(base != nullptr, "Pyramid input dataset must not be null");
    CHECK_ARGUMENT(base->GetNumElements() >= 0, "Pyramid input count must be non-negative");
    if (base->GetNumElements() == 0) {
        return;
    }
    CHECK_ARGUMENT(base->GetDim() == dim_, "Pyramid input dimension mismatch");
    CHECK_ARGUMENT(get_data(base) != nullptr,
                   "Pyramid input representation must match index dtype");
    // Validate the last source-row offset before training or mutating index state.
    static_cast<void>(element_ptr(get_data(base), base->GetNumElements() - 1));
    if (fused_root_ != nullptr) {
        Vector<float> scratch(allocator_);
        for (int64_t i = 0; i < base->GetNumElements(); ++i) {
            const auto* row = fused_float_input(get_data(base, i), 1, scratch);
            for (int64_t d = 0; d < dim_; ++d) {
                CHECK_ARGUMENT(IsFiniteRaBitQValue(row[d]),
                               "fused Pyramid requires finite vectors");
            }
        }
    }
}

std::vector<int64_t>
Pyramid::Add(const DatasetPtr& base) {
    validate_input_vectors(base);
    return add_validated(base);
}

std::vector<int64_t>
Pyramid::add_validated(const DatasetPtr& base) {
    if (base->GetNumElements() == 0) {
        return {};
    }
    std::unique_lock lock(pipnn_add_mutex_, std::defer_lock);
    if (pipnn_param_.incremental_add) {
        lock.lock();
    }
    auto batch = prepare_add_batch(base);
    insert_add_batch(base, batch);
    return batch.failed_ids;
}

Pyramid::AddBatch
Pyramid::prepare_add_batch(const DatasetPtr& base) {
    const int64_t data_num = base->GetNumElements();
    const auto* data_ids = base->GetIds();
    const auto* source_ids = base->GetSourceID();
    AddBatch batch(allocator_);
    std::lock_guard lock(cur_element_count_mutex_);
    batch.first_inner_id = cur_element_count_;

    auto new_capacity = max_capacity_;
    if (max_capacity_ == 0) {
        new_capacity = std::max(INIT_CAPACITY, data_num);
    } else if (max_capacity_ < data_num + cur_element_count_) {
        new_capacity = std::min(MAX_CAPACITY_EXTEND, max_capacity_);
        new_capacity =
            std::max(data_num + cur_element_count_ - max_capacity_, new_capacity) + max_capacity_;
    }
    batch.storage_preallocated =
        batch.first_inner_id == 0 and
        new_capacity > static_cast<int64_t>(base_codes_->max_capacity_) and
        (not has_precise_reorder() or
         new_capacity > static_cast<int64_t>(precise_codes_->max_capacity_)) and
        (raw_vector_ == nullptr or
         new_capacity > static_cast<int64_t>(raw_vector_->max_capacity_)) and
        (extra_infos_ == nullptr or
         new_capacity > static_cast<int64_t>(extra_infos_->max_capacity_));
    if (new_capacity > max_capacity_) {
        resize(new_capacity);
    }

    batch.input_indices.reserve(data_num);
    {
        // Inserting into reserved storage changes the label vector's logical size.
        // Search readers hold resize_mutex_ while accessing that vector.
        std::unique_lock<std::shared_mutex> storage_lock(resize_mutex_);
        for (int64_t input_index = 0; input_index < data_num; ++input_index) {
            if (not label_table_->CheckLabel(data_ids[input_index])) {
                const auto inner_id =
                    static_cast<InnerIdType>(batch.first_inner_id + batch.input_indices.size());
                label_table_->Insert(inner_id, data_ids[input_index]);
                if (source_ids != nullptr) {
                    label_table_->InsertSourceId(inner_id, source_ids[input_index]);
                }
                batch.input_indices.push_back(input_index);
            } else {
                logger::warn("Label {} already exists, skip adding.", data_ids[input_index]);
                batch.failed_ids.push_back(data_ids[input_index]);
            }
        }
    }

    if (batch.first_inner_id == 0 and not batch.input_indices.empty()) {
        train_for_build(base);
    }
    encode_add_batch(base, batch);
    cur_element_count_ += static_cast<int64_t>(batch.input_indices.size());
    return batch;
}

void
Pyramid::encode_add_batch(const DatasetPtr& base, const AddBatch& batch) {
    std::shared_lock<std::shared_mutex> storage_lock(resize_mutex_);
    const auto required_capacity =
        static_cast<uint64_t>(batch.first_inner_id) + batch.input_indices.size();
    CHECK_ARGUMENT(base_codes_->max_capacity_ >= required_capacity,
                   "base codes capacity is smaller than the encoded id range");
    if (has_precise_reorder()) {
        CHECK_ARGUMENT(precise_codes_->max_capacity_ >= required_capacity,
                       "precise codes capacity is smaller than the encoded id range");
    }
    if (raw_vector_ != nullptr) {
        CHECK_ARGUMENT(raw_vector_->max_capacity_ >= required_capacity,
                       "raw vector capacity is smaller than the encoded id range");
    }
    if (extra_infos_ != nullptr) {
        CHECK_ARGUMENT(extra_infos_->max_capacity_ >= required_capacity,
                       "extra infos capacity is smaller than the encoded id range");
    }

    const auto* data_vectors = get_data(base);
    const auto* extra_infos = base->GetExtraInfos();
    const auto extra_info_size = extra_info_size_;
    const auto* labels = base->GetIds();
    const auto encode_range = [this, data_vectors, labels, extra_infos, extra_info_size, &batch](
                                  uint64_t begin, uint64_t end) {
        Vector<float> scratch(allocator_);
        Vector<uint8_t> code(allocator_);
        RaBitQEncodeWorkspace encode_workspace(allocator_);
        const bool deferred_fused =
            fused_root_ && optimized_build_codes_ && pipnn_param_.UsesRaBitQ();
        if (fused_root_ != nullptr && !deferred_fused) {
            code.resize(fused_codes_->OneBitCodeSize() + fused_codes_->SupplementCodeSize());
        }
        for (uint64_t offset = begin; offset < end; ++offset) {
            const auto input_index = batch.input_indices[offset];
            const auto* vector = element_ptr(data_vectors, static_cast<int64_t>(input_index));
            const auto inner_id = static_cast<InnerIdType>(batch.first_inner_id + offset);
            if (deferred_fused) {
                fused_root_->SetLabel(inner_id, labels[input_index]);
            } else if (fused_root_ != nullptr) {
                auto* supplement = code.data() + fused_codes_->OneBitCodeSize();
                uint32_t cluster = 0;
                CHECK_ARGUMENT(fused_codes_->EncodeFused(fused_float_input(vector, 1, scratch),
                                                         code.data(),
                                                         supplement,
                                                         &cluster,
                                                         &encode_workspace),
                               "failed to encode fused Pyramid row");
                fused_root_->SetNodeCodes(
                    inner_id, labels[input_index], cluster, code.data(), supplement);
            }
            base_codes_->InsertVector(vector, inner_id);
            if (has_precise_reorder()) {
                precise_codes_->InsertVector(vector, inner_id);
            }
            if (raw_vector_ != nullptr) {
                raw_vector_->InsertVector(vector, inner_id);
            }
            if (extra_infos_ != nullptr && extra_infos != nullptr) {
                extra_infos_->InsertExtraInfo(extra_infos + input_index * extra_info_size,
                                              inner_id);
            }
        }
    };
    const bool stores_support_parallel_encode =
        supports_parallel_encode(base_codes_) &&
        (not has_precise_reorder() || supports_parallel_encode(precise_codes_)) &&
        (raw_vector_ == nullptr || supports_parallel_encode(raw_vector_));
    if (batch.storage_preallocated and stores_support_parallel_encode and thread_pool_ != nullptr &&
        not thread_pool_->IsCurrentThread() && build_thread_count_ > 1 and
        batch.input_indices.size() > 1) {
        const uint64_t count = batch.input_indices.size();
        const uint64_t worker_count = std::min<uint64_t>(build_thread_count_, count);
        const uint64_t block_size = (count + worker_count - 1) / worker_count;
        Vector<std::future<void>> futures(allocator_);
        futures.reserve(worker_count);
        std::exception_ptr submit_exception = nullptr;
        try {
            for (uint64_t worker = 0; worker < worker_count; ++worker) {
                const uint64_t begin = worker * block_size;
                const uint64_t end = std::min<uint64_t>(begin + block_size, count);
                if (begin < end) {
                    futures.push_back(thread_pool_->GeneralEnqueue(encode_range, begin, end));
                }
            }
        } catch (...) {
            submit_exception = std::current_exception();
        }
        drain_futures(futures, submit_exception);
    } else {
        encode_range(0, batch.input_indices.size());
    }
}

FlattenInterfacePtr
Pyramid::pipnn_exact_codes() const {
    for (const auto& codes : {base_codes_, raw_vector_, precise_codes_}) {
        if (codes && codes->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32 &&
            (common_param_.metric_ != MetricType::METRIC_TYPE_COSINE ||
             codes->GetQuantizerCodeSize() == (dim_ + 1) * sizeof(float))) {
            return codes;
        }
    }
    return nullptr;
}

void
Pyramid::restore_pipnn_projections_from_exact(StreamReader& reader) {
    const uint64_t count = cur_element_count_;
    auto codes = pipnn_exact_codes();
    if (count == 0U) {
        return;
    }
    PiPNNGraphBuilder builder(pipnn_param_,
                              dim_,
                              common_param_.metric_,
                              allocator_,
                              thread_pool_.get(),
                              build_thread_count_);
    // Read roughly 1 MiB at a time. Keep leases only through projection of this block.
    const uint64_t block = std::min(count, std::max<uint64_t>(1, (1U << 18) / dim_));
    Vector<float> buffer(codes ? 0 : block * dim_, allocator_);
    PiPNNRowView view;
    view.rows.reserve(block);
    for (uint64_t first = 0; first < count; first += block) {
        const auto n = std::min(block, count - first);
        view.rows.clear();
        view.owned.clear();
        if (codes) {
            for (uint64_t i = 0; i < n; ++i) {
                auto lease = codes->AcquireCodesById(first + i);
                CHECK_ARGUMENT(lease, "missing exact PiPNN code");
                view.rows.push_back(reinterpret_cast<const float*>(lease.Data()));
                if (lease.NeedsRelease()) {
                    view.owned.emplace_back(std::move(lease));
                }
            }
        } else {
            reader.Read(reinterpret_cast<char*>(buffer.data()), n * dim_ * sizeof(float));
            for (uint64_t i = 0; i < n; ++i) {
                view.rows.push_back(buffer.data() + i * dim_);
            }
        }
        builder.AppendProjections(pipnn_projections_, view.rows);
    }
}

void
Pyramid::insert_add_batch(const DatasetPtr& base, const AddBatch& batch) {
    std::shared_lock<std::shared_mutex> storage_lock(resize_mutex_);
    const auto* data_vectors = get_data(base);
    if (batch.input_indices.empty()) {
        return;
    }
    PiPNNRowView temporary;
    std::span<const float* const> exact;
    if (pipnn_param_.incremental_add && pipnn_param_.add_use_codes) {
        std::vector<const float*> fresh;
        for (auto i : batch.input_indices) {
            fresh.push_back(base->GetFloat32Vectors() + i * dim_);
        }
        CHECK_ARGUMENT(pipnn_projections_.projections.Size() == batch.first_inner_id,
                       "PiPNN projection IDs out of sequence");
        PiPNNGraphBuilder(pipnn_param_,
                          dim_,
                          common_param_.metric_,
                          allocator_,
                          thread_pool_.get(),
                          build_thread_count_)
            .AppendProjections(pipnn_projections_, fresh);
    } else if (pipnn_param_.incremental_add) {
        const auto first = batch.first_inner_id;
        const auto total = first + batch.input_indices.size();
        auto codes = pipnn_exact_codes();
        if (!codes) {
            pipnn_exact_rows_.Resize(total, dim_, allocator_);
            for (size_t offset = 0; offset < batch.input_indices.size(); ++offset) {
                const auto* row = base->GetFloat32Vectors() + batch.input_indices[offset] * dim_;
                std::copy_n(row, dim_, pipnn_exact_rows_.Row(first + offset));
            }
        }
        // Only in-memory rows survive this call. File reads keep their leases for this
        // batch, and use the caller's FP32 input for the newly encoded IDs.
        const bool persistent = !codes || codes->InMemory();
        auto& view = persistent ? pipnn_row_view_ : temporary;
        if (view.rows.empty()) {
            view.rows.reserve(persistent ? max_capacity_ : total);
        }
        for (size_t id = view.rows.size(); id < total; ++id) {
            if (!codes) {
                view.rows.push_back(pipnn_exact_rows_.Row(id));
            } else if (!persistent && id >= static_cast<size_t>(first)) {
                const auto input = batch.input_indices[id - first];
                view.rows.push_back(base->GetFloat32Vectors() + input * dim_);
            } else {
                auto lease = codes->AcquireCodesById(id);
                CHECK_ARGUMENT(lease, "missing exact PiPNN code");
                const auto* row = reinterpret_cast<const float*>(lease.Data());
                if (lease.NeedsRelease()) {
                    view.owned.emplace_back(std::move(lease));
                }
                view.rows.push_back(row);
            }
        }
        exact = view.rows;
    }
    for (const auto& [hname, h_ptr] : hierarchies_) {
        if (store_paths_ and not batch.input_indices.empty()) {
            uint64_t total_path_count = 0;
            bool has_paths = false;
            for (const auto input_index : batch.input_indices) {
                uint64_t path_count = 0;
                if (GetDatasetPaths(*base, hname, static_cast<uint64_t>(input_index), path_count) !=
                    nullptr) {
                    has_paths = true;
                    total_path_count += path_count;
                }
            }

            if (has_paths) {
                auto writer = h_ptr->path_store->AcquireWriter();
                const auto required_capacity =
                    static_cast<uint64_t>(batch.first_inner_id) + batch.input_indices.size();
                writer.Prepare(required_capacity, total_path_count);
                for (uint64_t offset = 0; offset < batch.input_indices.size(); ++offset) {
                    uint64_t path_count = 0;
                    const auto* paths =
                        GetDatasetPaths(*base,
                                        hname,
                                        static_cast<uint64_t>(batch.input_indices[offset]),
                                        path_count);
                    if (paths != nullptr) {
                        const auto inner_id =
                            static_cast<InnerIdType>(batch.first_inner_id + offset);
                        writer.Insert(inner_id, paths, path_count);
                    }
                }
            }
        }
        if (pipnn_param_.incremental_add) {
            add_pipnn_to_hierarchy(*h_ptr, base, hname, batch, exact);
            continue;
        }
        add_to_hierarchy(
            *h_ptr, data_vectors, base, hname, batch.input_indices, batch.first_inner_id);
    }
}

void
Pyramid::add_pipnn_to_hierarchy(Hierarchy& hierarchy,
                                const DatasetPtr& dataset,
                                const std::string& name,
                                const AddBatch& batch,
                                std::span<const float* const> exact) {
    std::unordered_map<IndexNode*, Vector<InnerIdType>> groups;
    std::vector<IndexNode*> ordered_nodes;
    std::vector<int> levels;
    if (hierarchy.root->has_routing()) {
        auto sampled = sample_route_levels(*hierarchy.root, batch.input_indices.size());
        levels.assign(sampled.begin(), sampled.end());
    }
    for (uint64_t i = 0; i < batch.input_indices.size(); ++i) {
        uint64_t count = 0;
        const auto* paths = GetDatasetPaths(*dataset, name, batch.input_indices[i], count);
        for (auto* node : collect_path_nodes(hierarchy, paths, count)) {
            if (std::find(hierarchy.no_build_levels.begin(),
                          hierarchy.no_build_levels.end(),
                          node->level_) == hierarchy.no_build_levels.end()) {
                auto [group, inserted] = groups.try_emplace(node, allocator_);
                if (inserted) {
                    ordered_nodes.push_back(node);
                }
                group->second.push_back(batch.first_inner_id + i);
            }
        }
    }
    auto parameters = pipnn_param_;
    parameters.alpha = hierarchy.alpha;
    PiPNNGraphBuilder builder(parameters,
                              dim_,
                              common_param_.metric_,
                              allocator_,
                              thread_pool_.get(),
                              build_thread_count_);
    auto update = [&](GraphInterfacePtr& graph, const Vector<InnerIdType>& ids) {
        if (ids.empty()) {
            return;
        }
        graph->SetMaxCapacity(max_capacity_);
        auto& state = pipnn_graph_states_[graph.get()];
        if (!state) {
            state = std::make_shared<PiPNNIncrementalState>();
        }
        if (parameters.add_use_codes) {
            builder.UpdateWithCodes(graph,
                                    ids,
                                    Vector<const float*>(allocator_),
                                    *state,
                                    *construction_codes(),
                                    &pipnn_projections_);
        } else {
            builder.UpdateFromSharedRows(graph, ids, exact, *state);
        }
    };
    for (auto* node : ordered_nodes) {
        auto& ids = groups.at(node);
        std::unique_lock lock(node->mutex_);
        if (node->status_ != IndexNode::Status::GRAPH) {
            node->ids_.insert(node->ids_.end(), ids.begin(), ids.end());
            node->status_ = IndexNode::Status::NO_INDEX;
            node->Init();
            if (node->status_ != IndexNode::Status::GRAPH) {
                continue;
            }
            node->entry_point_ = node->ids_.front();
            update(node->graph_, node->ids_);
            node->ids_.clear();
        } else {
            update(node->graph_, ids);
        }
        if (!node->has_routing() || levels.empty()) {
            continue;
        }
        const auto old_top = static_cast<int>(node->routing_->graphs.size()) - 1;
        int top = old_top;
        for (auto id : ids) {
            const int level = levels.at(id - batch.first_inner_id);
            if (level > top) {
                top = level;
                node->entry_point_ = id;
            }
        }
        for (int j = 0; j <= top; ++j) {
            if (j > old_top) {
                node->routing_->graphs.push_back(node->make_route_graph());
            }
            Vector<InnerIdType> route_ids(allocator_);
            for (auto id : ids) {
                if (levels.at(id - batch.first_inner_id) >= j) {
                    route_ids.push_back(id);
                }
            }
            update(node->routing_->graphs[j], route_ids);
        }
    }
}

std::vector<GraphInterfacePtr>
Pyramid::pipnn_graphs_in_path_order() const {
    std::vector<GraphInterfacePtr> graphs;
    std::function<void(const IndexNode&)> visit = [&](const IndexNode& node) {
        if (node.graph_) {
            graphs.push_back(node.graph_);
        }
        if (node.has_routing()) {
            for (auto& graph : node.routing_->graphs) {
                graphs.push_back(graph);
            }
        }
        std::map<std::string, const IndexNode*> children;
        for (const auto& [name, child] : node.children_) {
            children.emplace(name, child.get());
        }
        for (auto& [name, child] : children) {
            visit(*child);
        }
    };
    std::map<std::string, const IndexNode*> roots;
    for (const auto& [name, h] : hierarchies_) {
        roots.emplace(name, h->root.get());
    }
    for (auto& [name, root] : roots) {
        visit(*root);
    }
    return graphs;
}

void
Pyramid::resize(int64_t new_max_capacity, bool defer_codes) {
    std::unique_lock<std::shared_mutex> lock(resize_mutex_);
    if (new_max_capacity <= max_capacity_) {
        return;
    }
    pipnn_row_view_ = {};
    pool_ = std::make_unique<VisitedListPool>(1, allocator_, new_max_capacity, allocator_);
    label_table_->Reserve(new_max_capacity);
    if (!defer_codes) {
        resize_code_storage(new_max_capacity);
    }
    points_mutex_->Resize(new_max_capacity);
    for (const auto& [name, hierarchy] : hierarchies_) {
        hierarchy->root->resize_graph(static_cast<InnerIdType>(new_max_capacity));
    }
    max_capacity_ = new_max_capacity;
}

void
Pyramid::resize_code_storage(int64_t new_max_capacity) {
    base_codes_->Resize(new_max_capacity);
    if (has_precise_reorder()) {
        precise_codes_->Resize(new_max_capacity);
    }
    if (raw_vector_ != nullptr) {
        raw_vector_->Resize(new_max_capacity);
    }
    if (extra_infos_ != nullptr) {
        extra_infos_->Resize(new_max_capacity);
    }
}

void
Pyramid::InitFeatures() {
    // add & build
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_BUILD,
        IndexFeature::SUPPORT_ADD_AFTER_BUILD,
        IndexFeature::SUPPORT_ADD_FROM_EMPTY,
    });

    // search
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_KNN_SEARCH,
        IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_RANGE_SEARCH,
        IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER,
    });

    // calculate distance by id

    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
        IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID,
    });

    // concurrency
    this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_SEARCH_CONCURRENT,
                                            IndexFeature::SUPPORT_ADD_CONCURRENT,
                                            IndexFeature::SUPPORT_ADD_SEARCH_CONCURRENT});

    // serialize
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_SERIALIZE_FILE,
        IndexFeature::SUPPORT_DESERIALIZE_FILE,
        IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
    });

    // other
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_CLONE,
        IndexFeature::SUPPORT_EXPORT_MODEL,
        IndexFeature::SUPPORT_GET_MEMORY_USAGE,
    });
    if (store_paths_) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_DATA_BY_IDS);
    }
    if (has_raw_vector_) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS);
    }
    if (extra_infos_ != nullptr) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_KNN_SEARCH_WITH_EX_FILTER);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT);
    }

    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_DELETE_BY_ID);
}

JsonType
build_default_pyramid_param(const JsonType& external_param) {
    const auto base_quantization_type =
        external_param.Contains(PYRAMID_BASE_QUANTIZATION_TYPE)
            ? external_param[PYRAMID_BASE_QUANTIZATION_TYPE].GetString()
            : std::string(QUANTIZATION_TYPE_VALUE_FP32);
    const auto precise_quantization_type =
        external_param.Contains(PYRAMID_PRECISE_QUANTIZATION_TYPE)
            ? external_param[PYRAMID_PRECISE_QUANTIZATION_TYPE].GetString()
            : std::string(QUANTIZATION_TYPE_VALUE_FP32);
    const auto base_io_type = external_param.Contains(PYRAMID_BASE_IO_TYPE)
                                  ? external_param[PYRAMID_BASE_IO_TYPE].GetString()
                                  : std::string(IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    const auto precise_io_type = external_param.Contains(PYRAMID_PRECISE_IO_TYPE)
                                     ? external_param[PYRAMID_PRECISE_IO_TYPE].GetString()
                                     : std::string(IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    const auto tq_chain = external_param.Contains(INDEX_TQ_CHAIN)
                              ? external_param[INDEX_TQ_CHAIN].GetString()
                              : std::string();
    auto build_flatten = [](const std::string& quantization_type,
                            const std::string& io_type,
                            const std::string& chain,
                            bool hold_molds) {
        auto parameter = FlattenDataCellParameter::CreateDefault(
            quantization_type == QUANTIZATION_TYPE_VALUE_TQ ? QUANTIZATION_TYPE_VALUE_FP32
                                                            : quantization_type,
            io_type,
            hold_molds);
        if (quantization_type == QUANTIZATION_TYPE_VALUE_TQ) {
            parameter->quantizer_parameter = TransformQuantizerParameter::CreateDefault(chain);
        }
        auto json = parameter->ToJson();
        json[QUANTIZATION_PARAMS_KEY].SetJson(
            ApplyHoldMoldsToQuantizer(json[QUANTIZATION_PARAMS_KEY], hold_molds));
        return json;
    };

    JsonType json;
    json[TYPE_KEY].SetString(INDEX_TYPE_PYRAMID);
    json[USE_REORDER_KEY].SetBool(false);
    json[GRAPH_KEY][IO_PARAMS_KEY].SetJson(
        IOParameter::CreateDefault(IO_TYPE_VALUE_BLOCK_MEMORY_IO)->ToJson());
    json[GRAPH_KEY][GRAPH_TYPE_KEY].SetString(GRAPH_TYPE_VALUE_NSW);
    json[GRAPH_KEY][GRAPH_STORAGE_TYPE_KEY].SetString(GRAPH_STORAGE_TYPE_VALUE_FLAT);
    json[GRAPH_KEY][ODESCENT_PARAMETER_BUILD_BLOCK_SIZE].SetInt(10000);
    json[GRAPH_KEY][ODESCENT_PARAMETER_MIN_IN_DEGREE].SetInt(1);
    json[GRAPH_KEY][ODESCENT_PARAMETER_ALPHA].SetFloat(1.2F);
    json[GRAPH_KEY][ODESCENT_PARAMETER_GRAPH_ITER_TURN].SetInt(30);
    json[GRAPH_KEY][ODESCENT_PARAMETER_NEIGHBOR_SAMPLE_RATE].SetFloat(0.2F);
    json[GRAPH_KEY][GRAPH_PARAM_MAX_DEGREE_KEY].SetInt(64);
    json[GRAPH_KEY][GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].SetInt(100);
    json[GRAPH_KEY][GRAPH_SUPPORT_REMOVE].SetBool(false);
    json[GRAPH_KEY][REMOVE_FLAG_BIT].SetInt(8);
    json[GRAPH_KEY][SUPPORT_DUPLICATE].SetBool(false);
    json[BASE_CODES_KEY].SetJson(
        build_flatten(base_quantization_type, base_io_type, tq_chain, false));
    json[PRECISE_CODES_KEY].SetJson(
        build_flatten(precise_quantization_type, precise_io_type, "", false));
    json[STORE_RAW_VECTOR_KEY].SetBool(false);
    json[RAW_VECTOR_KEY].SetJson(
        build_flatten(QUANTIZATION_TYPE_VALUE_FP32, IO_TYPE_VALUE_BLOCK_MEMORY_IO, "", true));
    json[BUILD_THREAD_COUNT_KEY].SetInt(1);
    json[EF_CONSTRUCTION_KEY].SetInt(400);
    json[NO_BUILD_LEVELS].SetJson(JsonType::Parse("[]"));
    json[INDEX_MIN_SIZE].SetInt(0);
    json[PYRAMID_ROOT_GRAPH_TYPE].SetString(PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER);
    json[SUPPORT_DUPLICATE].SetBool(false);
    json[PYRAMID_STORE_PATHS_KEY].SetBool(false);
    JsonType extra_info;
    extra_info[IO_PARAMS_KEY].SetJson(
        IOParameter::CreateDefault(IO_TYPE_VALUE_BLOCK_MEMORY_IO)->ToJson());
    json[EXTRA_INFO_KEY].SetJson(extra_info);
    return json;
}

ParamPtr
Pyramid::CheckAndMappingExternalParam(const JsonType& external_param,
                                      const IndexCommonParam& common_param) {
    const auto base_quantization_type =
        external_param.Contains(PYRAMID_BASE_QUANTIZATION_TYPE)
            ? external_param[PYRAMID_BASE_QUANTIZATION_TYPE].GetString()
            : std::string(QUANTIZATION_TYPE_VALUE_FP32);
    if (base_quantization_type != QUANTIZATION_TYPE_VALUE_TQ) {
        CHECK_ARGUMENT(not external_param.Contains(INDEX_TQ_CHAIN),
                       fmt::format("{} requires {}={}",
                                   INDEX_TQ_CHAIN,
                                   PYRAMID_BASE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_TQ));
        CHECK_ARGUMENT(not external_param.Contains(INDEX_MRLE_DIM),
                       fmt::format("{} requires {}={}",
                                   INDEX_MRLE_DIM,
                                   PYRAMID_BASE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_TQ));
    }
    auto inner_json = build_default_pyramid_param(external_param);
    for (const auto& [key, ignored] : external_param.GetInnerJson()->items()) {
        (void)ignored;
        auto value = external_param[key];
        if (key == PYRAMID_ADAPTIVE_PRUNING || key == "adaptive_pruning_adjust_step" ||
            key == "adaptive_pruning_apply_to_reverse" ||
            key == "adaptive_pruning_apply_to_upper" || key == "adaptive_pruning_fill_rejected" ||
            key == "fill_rejected" || key == HGRAPH_RABITQ_FUSED_LAYOUT_KEY ||
            key == PYRAMID_RABITQ_FUSED_TRAIN_TYPE) {
            inner_json[key].SetJson(value);
        } else if (key == HGRAPH_RABITQ_FUSED_DATACELL) {
            inner_json[HGRAPH_RABITQ_FUSED_DATACELL_KEY].SetJson(value);
        } else if (key == PYRAMID_EF_CONSTRUCTION) {
            inner_json[EF_CONSTRUCTION_KEY].SetJson(value);
        } else if (key == PYRAMID_USE_REORDER) {
            inner_json[USE_REORDER_KEY].SetJson(value);
        } else if (key == PYRAMID_BASE_QUANTIZATION_TYPE) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == INDEX_TQ_CHAIN) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TQ_CHAIN_KEY].SetJson(value);
        } else if (key == INDEX_MRLE_DIM) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][MRLE_DIM_KEY].SetJson(value);
        } else if (key == PYRAMID_RABITQ_BITS_PER_DIM_BASE) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_BASE_KEY]
                          .SetJson(value);
        } else if (key == PYRAMID_RABITQ_BITS_PER_DIM_QUERY) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_QUERY_KEY]
                          .SetJson(value);
        } else if (key == PYRAMID_RABITQ_BITS_PER_DIM_PRECISE) {
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_BASE_KEY]
                          .SetJson(value);
        } else if (key == PYRAMID_RABITQ_PCA_DIM) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][PCA_DIM_KEY].SetJson(value);
        } else if (key == PYRAMID_RABITQ_USE_FHT) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][USE_FHT_KEY].SetJson(value);
        } else if (key == RABITQ_ERROR_RATE) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][RABITQ_QUANTIZATION_ERROR_RATE_KEY]
                .SetJson(value);
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_ERROR_RATE_KEY]
                          .SetJson(value);
        } else if (key == PYRAMID_FAST_ENCODE_RABITQ) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_KEY].SetJson(
                value);
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_KEY].SetJson(
                value);
        } else if (key == PYRAMID_FAST_ENCODE_RABITQ_ROUNDS) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_ROUNDS_KEY]
                .SetJson(value);
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_ROUNDS_KEY]
                .SetJson(value);
        } else if (key == SAQ_AVG_BITS) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][SAQ_AVG_BITS_KEY].SetJson(value);
        } else if (key == SAQ_SEGMENT_COUNT) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][SAQ_SEGMENT_COUNT_KEY].SetJson(
                value);
        } else if (key == SAQ_RANDOM_ROTATION) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][SAQ_RANDOM_ROTATION_KEY].SetJson(
                value);
        } else if (key == PYRAMID_PRECISE_QUANTIZATION_TYPE) {
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == PYRAMID_GRAPH_MAX_DEGREE) {
            inner_json[GRAPH_KEY][GRAPH_PARAM_MAX_DEGREE_KEY].SetJson(value);
        } else if (key == PYRAMID_BASE_IO_TYPE) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == PYRAMID_BASE_SUPPLEMENT_IO_TYPE) {
            inner_json[BASE_CODES_KEY][SUPPLEMENT_IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == PYRAMID_BASE_SUPPLEMENT_FILE_PATH) {
            inner_json[BASE_CODES_KEY][SUPPLEMENT_IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == PYRAMID_BUILD_ALPHA) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_ALPHA].SetJson(value);
        } else if (key == PYRAMID_GRAPH_TYPE) {
            inner_json[GRAPH_KEY][GRAPH_TYPE_KEY].SetJson(value);
        } else if (key == PYRAMID_GRAPH_STORAGE_TYPE) {
            inner_json[GRAPH_KEY][GRAPH_STORAGE_TYPE_KEY].SetJson(value);
        } else if (key == PYRAMID_PRECISE_IO_TYPE) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == PYRAMID_BUILD_THREAD_COUNT) {
            inner_json[BUILD_THREAD_COUNT_KEY].SetJson(value);
        } else if (key == STORE_RAW_VECTOR) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY].SetJson(ApplyHoldMoldsToQuantizer(
                inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY], value.GetBool()));
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY].SetJson(
                ApplyHoldMoldsToQuantizer(inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY],
                                          value.GetBool()));
            inner_json[STORE_RAW_VECTOR_KEY].SetJson(value);
        } else if (key == PYRAMID_NO_BUILD_LEVELS) {
            inner_json[NO_BUILD_LEVELS].SetJson(value);
        } else if (key == PYRAMID_HIERARCHIES) {
            inner_json[PYRAMID_HIERARCHIES].SetJson(value);
        } else if (key == PYRAMID_PERSIST_SOURCE_ID) {
            inner_json[PYRAMID_PERSIST_SOURCE_ID_KEY].SetJson(value);
        } else if (key == PYRAMID_STORE_PATHS) {
            inner_json[PYRAMID_STORE_PATHS_KEY].SetJson(value);
        } else if (key == PYRAMID_BASE_PQ_DIM) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][PRODUCT_QUANTIZATION_DIM_KEY]
                .SetJson(value);
        } else if (key == PYRAMID_BASE_FILE_PATH) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == PYRAMID_PRECISE_FILE_PATH) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_BUILD_BLOCK_SIZE) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_BUILD_BLOCK_SIZE].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_MIN_IN_DEGREE) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_MIN_IN_DEGREE].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_GRAPH_ITER_TURN) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_GRAPH_ITER_TURN].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_NEIGHBOR_SAMPLE_RATE) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_NEIGHBOR_SAMPLE_RATE].SetJson(value);
        } else if (key == "pipnn_incremental_add" or key == "pipnn_add_use_codes" or
                   key == PIPNN_PARAMETER_MAX_LEAF_SIZE or key == PIPNN_PARAMETER_MIN_LEAF_SIZE or
                   key == PIPNN_PARAMETER_LEADER_SAMPLE_RATE or key == PIPNN_PARAMETER_FANOUT or
                   key == PIPNN_PARAMETER_LEAF_NEIGHBOR_COUNT or
                   key == PIPNN_PARAMETER_HASH_PLANE_COUNT or
                   key == PIPNN_PARAMETER_RESERVOIR_SIZE or
                   key == PIPNN_PARAMETER_ADAPTIVE_PRUNING or
                   key == PIPNN_PARAMETER_ADAPTIVE_PRUNING_ADJUST_STEP or
                   key == PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE) {
            inner_json[GRAPH_KEY][key].SetJson(value);
        } else if (key == PYRAMID_INDEX_MIN_SIZE) {
            inner_json[INDEX_MIN_SIZE].SetJson(value);
        } else if (key == PYRAMID_ROOT_GRAPH_TYPE) {
            inner_json[PYRAMID_ROOT_GRAPH_TYPE].SetJson(value);
        } else if (key == PYRAMID_SUPPORT_DUPLICATE) {
            inner_json[SUPPORT_DUPLICATE].SetJson(value);
            inner_json[GRAPH_KEY][SUPPORT_DUPLICATE].SetJson(value);
        } else if (key == EXTRA_INFO_KEY) {
            inner_json[EXTRA_INFO_KEY].SetJson(value);
        } else {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("invalid config param: {}", key));
        }
    }
    ApplyRaBitQSplitConfig(ParseRaBitQSplitConfig(external_param), inner_json);
    ValidateMRLEDim(external_param, common_param.dim_);
    if (RequiresRawVectorForTransformQuantizer(inner_json) and
        not RequiresRawVectorForMRLERaBitQSplit(inner_json)) {
        inner_json[STORE_RAW_VECTOR_KEY].SetBool(true);
    }
    auto pyramid_params = std::make_shared<PyramidParameters>();
    pyramid_params->FromJson(inner_json);
    validate_pyramid_external_root_graph_config(external_param, *pyramid_params);
    return pyramid_params;
}

void
Pyramid::Train(const DatasetPtr& base) {
    validate_input_vectors(base);
    train_validated(base);
}

void
Pyramid::train_for_build(const DatasetPtr& base) {
    if (fused_root_ != nullptr) {
        // Build/Add validated all fused rows before mutating the index.
        train_validated(base);
    } else {
        Train(base);
    }
}

void
Pyramid::train_validated(const DatasetPtr& base) {
    if (base->GetNumElements() == 0) {
        return;
    }
    if (fused_root_ != nullptr) {
        CHECK_ARGUMENT(base_codes_->TotalCount() == 0, "cannot retrain a populated fused Pyramid");
        if (!fused_root_->CodecModel().empty()) {
            return;
        }
        auto sample = sample_train_data(base,
                                        base->GetNumElements(),
                                        dim_,
                                        train_sample_count_,
                                        allocator_,
                                        0x52425131U,
                                        data_type_);
        const auto n = sample->GetNumElements();
        const auto* rows = get_data(sample);
        base_codes_->Train(rows, n);
        Vector<float> scratch(allocator_);
        fused_codes_->TrainFusedCodec(
            fused_float_input(rows, n, scratch), n, K_FUSED_CLUSTER_COUNT, fused_use_e_means_);
        fused_root_->SetCodecModel(fused_codes_->ExportFusedCodec());
    } else {
        this->base_codes_->Train(get_data(base), base->GetNumElements());
    }
    if (has_precise_reorder()) {
        this->precise_codes_->Train(get_data(base), base->GetNumElements());
    }
    if (raw_vector_ != nullptr) {
        this->raw_vector_->Train(get_data(base), base->GetNumElements());
    }
}
std::vector<int64_t>
Pyramid::Build(const DatasetPtr& base) {
    validate_input_vectors(base);
    if (base->GetNumElements() == 0) {
        return {};
    }
    CHECK_ARGUMENT(GetNumElements() == 0, "index is not empty");
    CHECK_ARGUMENT(not(adaptive_pruning_.enabled && has_loaded_cache() &&
                       graph_type_ != GRAPH_TYPE_VALUE_PIPNN),
                   "adaptive_pruning does not yet support building from imported cache; disable "
                   "adaptive_pruning or build without importing a cache");
    const auto data_num = base->GetNumElements();
    const auto build_begin = std::chrono::steady_clock::now();
    logger::info("[pyramid_build] build starting nodes={}", data_num);
    if (graph_type_ == GRAPH_TYPE_VALUE_NSW && has_loaded_cache() &&
        base->GetSourceID() != nullptr) {
        UnorderedSet<std::string> source_ids(allocator_);
        UnorderedSet<LabelType> labels(allocator_);
        source_ids.reserve(data_num);
        labels.reserve(data_num);
        bool unique = true;
        const auto* source_id_data = base->GetSourceID();
        const auto* data_ids = base->GetIds();
        for (int64_t i = 0; i < data_num; ++i) {
            unique =
                source_ids.emplace(source_id_data[i]).second && labels.emplace(data_ids[i]).second;
            if (not unique) {
                break;
            }
        }
        if (unique) {
            constexpr uint64_t minimum_cache_hit_percent = 80;
            const uint64_t matched =
                cache_->CountMatchedSourceIds(source_id_data, static_cast<uint64_t>(data_num));
            if (matched * 100 >= static_cast<uint64_t>(data_num) * minimum_cache_hit_percent) {
                auto cache_result = build_with_cache(base);
                const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - build_begin)
                                          .count();
                // The cache path rejects repeated labels during eligibility, so it has no
                // failed-id list to report; the cold path below logs one when it does.
                logger::info("[pyramid_build] build completed nodes={} duration={}ms (cached)",
                             data_num,
                             total_ms);
                return cache_result;
            }
            logger::info(
                "[pyramid_build_cache] source-id overlap below {}%; falling back to cold "
                "build",
                minimum_cache_hit_percent);
        } else {
            logger::warn(
                "[pyramid_build_cache] duplicate source_id or label; falling back to cold "
                "build");
        }
    }
    if (graph_type_ != GRAPH_TYPE_VALUE_PIPNN) {
        populate_hierarchy_trees(base);
    }
    PyramidOptimizedBuildSession optimized_build(*this);
    if (pipnn_param_.UsesRaBitQ()) {
        CHECK_ARGUMENT(optimized_build.Active(),
                       "PiPNN requires active RaBitQ scalar build storage");
    }
    std::vector<int64_t> result;
    if (graph_type_ == GRAPH_TYPE_VALUE_NSW) {
        auto failed = fused_root_ != nullptr ? add_validated(base) : this->Add(base);
        if (support_duplicate_ and failed.empty()) {
            for (const auto& [name, hierarchy] : hierarchies_) {
                std::vector<std::pair<std::string, IndexNode*>> nodes;
                collect_graph_nodes(hierarchy->root.get(), std::string{}, nodes);
                for (const auto& [path, node] : nodes) {
                    repair_duplicate_connectivity(*node);
                }
            }
        }
        result = failed;
    } else {
        auto* centroid_codec = dynamic_cast<RaBitQSplitDataCellInterface*>(base_codes_.get());
        if (not defer_pipnn_codes() or centroid_codec == nullptr or
            not centroid_codec->CanTrainFromCentroidSum()) {
            train_for_build(base);
        }
        result = this->build_by_batch_graph(base);
    }
    // All build workers must be drained before releasing their temporary scalar codes;
    // the session destructor aborts the build if this commit is not reached.
    optimized_build.Commit();
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - build_begin)
                              .count();
    logger::info("[pyramid_build] build completed nodes={} failed={} duration={}ms",
                 data_num,
                 result.size(),
                 total_ms);
    return result;
}

void
Pyramid::repair_duplicate_connectivity(IndexNode& node,
                                       const Vector<InnerIdType>* cached_representatives) {
    if (not support_duplicate_) {
        return;
    }
    std::unique_lock lock(node.mutex_);
    // Caller (Build or BuildWithCache) holds exclusive phase ownership so no
    // concurrent insertions can race on DuplicateAdmission stripe mutexes.
    if (node.graph_ == nullptr || node.status_ != IndexNode::Status::GRAPH) {
        return;
    }
    const auto graph = node.graph_;
    const auto codes = construction_codes();
    const uint64_t degree = graph->MaximumDegree();
    constexpr InnerIdType invalid = std::numeric_limits<InnerIdType>::max();
    Vector<InnerIdType> ids(allocator_);
    UnorderedMap<InnerIdType, uint64_t> offsets(allocator_);
    const auto add_member = [&](InnerIdType id) {
        if (offsets.emplace(id, ids.size()).second) {
            ids.push_back(id);
        }
    };
    // Cache hits are explicit physical owners, including zero-degree rows. Admission
    // supplies newly published owners. Never infer ownership from dense storage holes.
    if (cached_representatives != nullptr) {
        if (node.duplicate_admission_ == nullptr) {
            node.duplicate_admission_ = std::make_unique<IndexNode::DuplicateAdmission>(
                IndexNode::DuplicateAdmission::CodeLess{codes, fused_root_}, allocator_);
        }
        for (const auto id : *cached_representatives) {
            add_member(id);
            // Cache metadata names physical owners even when filtering erased their
            // last outgoing edge. Seed them explicitly before any miss admission.
            const auto hash = IndexNode::DuplicateAdmission::CodeLess{codes, fused_root_}.Hash(id);
            CHECK_ARGUMENT(hash.has_value(),
                           "Pyramid cached representative requires construction codes");
            auto& admission = *node.duplicate_admission_;
            if (admission.stripes[*hash % IndexNode::DuplicateAdmission::Stripe::kStripeCount]
                    ->representatives.emplace(IndexNode::DuplicateAdmission::Key{*hash, id}, id)
                    .second) {
                admission.representative_count.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (node.duplicate_admission_ != nullptr) {
        for (const auto& stripe : node.duplicate_admission_->stripes) {
            for (const auto& [key, owner] : stripe->representatives) {
                add_member(owner);
            }
        }
    }
    if (ids.size() < 2) {
        return;
    }
    CHECK_ARGUMENT(degree > 0, "Pyramid connectivity repair requires positive graph degree");
    const auto entry = offsets.find(node.entry_point_);
    CHECK_ARGUMENT(entry != offsets.end(), "Pyramid graph entry must be a representative");
    Vector<InnerIdType> parent(ids.size(), invalid, allocator_);
    Vector<uint64_t> children(ids.size(), 0, allocator_);
    Vector<uint8_t> reached(ids.size(), 0, allocator_);
    Vector<uint64_t> queue(allocator_);
    Vector<uint64_t> available(allocator_);
    constexpr uint64_t absent = std::numeric_limits<uint64_t>::max();
    Vector<uint64_t> available_offset(ids.size(), absent, allocator_);
    queue.reserve(ids.size());
    available.reserve(ids.size());
    const auto update_capacity = [&](uint64_t offset) {
        if (children[offset] < degree) {
            if (available_offset[offset] == absent) {
                available_offset[offset] = available.size();
                available.push_back(offset);
            }
        } else if (available_offset[offset] != absent) {
            const auto position = available_offset[offset];
            available[position] = available.back();
            available_offset[available.back()] = position;
            available.pop_back();
            available_offset[offset] = absent;
        }
    };
    uint64_t cursor = 0;
    Vector<InnerIdType> row(allocator_);
    const auto extend_tree = [&]() {
        while (cursor < queue.size()) {
            const auto offset = queue[cursor++];
            row.clear();
            graph->GetNeighbors(ids[offset], row);
            for (const auto neighbor : row) {
                const auto found = offsets.find(neighbor);
                if (found == offsets.end() || reached[found->second] != 0) {
                    continue;
                }
                const auto child = found->second;
                reached[child] = 1;
                parent[child] = ids[offset];
                ++children[offset];
                queue.push_back(child);
            }
            update_capacity(offset);
        }
    };
    reached[entry->second] = 1;
    queue.push_back(entry->second);
    extend_tree();
    uint64_t bridges = 0;
    // A monotonic cursor and incremental BFS visit each representative/edge once.
    for (uint64_t target = 0; target < ids.size(); ++target) {
        if (reached[target] != 0) {
            continue;
        }
        CHECK_ARGUMENT(not available.empty(), "Pyramid spanning tree has no bridge capacity");
        uint64_t anchor = available.front();
        float best = std::numeric_limits<float>::infinity();
        const auto consider = [&](uint64_t offset) {
            if (reached[offset] == 0 || available_offset[offset] == absent) {
                return;
            }
            const float distance = codes->ComputePairVectors(ids[target], ids[offset]);
            if (distance < best) {
                best = distance;
                anchor = offset;
            }
        };
        // Geometric neighbors are preferred. Fixed-size pool sampling guarantees an
        // eligible anchor even if all nearby vertices have protected, saturated rows.
        row.clear();
        graph->GetNeighbors(ids[target], row);
        for (const auto neighbor : row) {
            const auto found = offsets.find(neighbor);
            if (found != offsets.end()) {
                consider(found->second);
            }
        }
        constexpr uint64_t samples = 32;  // sufficient to find a geometrically close
                                          // anchor without scanning all O(R) candidates
        const auto count = std::min<uint64_t>(samples, available.size());
        for (uint64_t sample = 0; sample < count; ++sample) {
            consider(available[sample * available.size() / count]);
        }
        row.clear();
        graph->GetNeighbors(ids[anchor], row);
        if (row.size() >= degree) {
            uint64_t replace = absent;
            float farthest = -std::numeric_limits<float>::infinity();
            for (uint64_t edge = 0; edge < row.size(); ++edge) {
                const auto found = offsets.find(row[edge]);
                if (found != offsets.end() && parent[found->second] == ids[anchor]) {
                    continue;
                }
                const float distance = codes->ComputePairVectors(ids[anchor], row[edge]);
                if (replace == absent || distance > farthest) {
                    replace = edge;
                    farthest = distance;
                }
            }
            CHECK_ARGUMENT(replace != absent, "Pyramid bridge must not replace a tree edge");
            row[replace] = ids[target];
        } else {
            row.push_back(ids[target]);
        }
        graph->InsertNeighborsById(ids[anchor], row);
        parent[target] = ids[anchor];
        ++children[anchor];
        update_capacity(anchor);
        reached[target] = 1;
        queue.push_back(target);
        ++bridges;
        extend_tree();
    }
    // Routed descent can choose any physical bottom entry, not just node.entry_point_.
    // Preserve the forward tree above while ensuring every vertex can return to entry.
    // Reverse adjacency is built after forward repair. It need not be updated when a
    // bridge replaces an edge: that edge's source is immediately in the return set,
    // so a stale reverse edge cannot discover an unmarked source later.
    Vector<uint64_t> incoming_offsets(ids.size() + 1, 0, allocator_);
    for (const auto id : ids) {
        row.clear();
        graph->GetNeighbors(id, row);
        for (const auto neighbor : row) {
            const auto found = offsets.find(neighbor);
            if (found != offsets.end()) {
                ++incoming_offsets[found->second + 1];
            }
        }
    }
    for (uint64_t i = 1; i < incoming_offsets.size(); ++i) {
        incoming_offsets[i] += incoming_offsets[i - 1];
    }
    Vector<InnerIdType> incoming(incoming_offsets.back(), allocator_);
    Vector<uint64_t> incoming_cursor = incoming_offsets;
    for (uint64_t source = 0; source < ids.size(); ++source) {
        row.clear();
        graph->GetNeighbors(ids[source], row);
        for (const auto neighbor : row) {
            const auto found = offsets.find(neighbor);
            if (found != offsets.end()) {
                incoming[incoming_cursor[found->second]++] = static_cast<InnerIdType>(source);
            }
        }
    }
    Vector<uint64_t>(allocator_).swap(incoming_cursor);
    Vector<uint8_t> returns(ids.size(), 0, allocator_);
    Vector<uint64_t> return_queue(allocator_);
    return_queue.reserve(ids.size());
    uint64_t return_cursor = 0;
    const auto extend_returns = [&]() {
        while (return_cursor < return_queue.size()) {
            const auto target = return_queue[return_cursor++];
            for (uint64_t edge = incoming_offsets[target]; edge < incoming_offsets[target + 1];
                 ++edge) {
                const auto source = incoming[edge];
                if (returns[source] == 0) {
                    returns[source] = 1;
                    return_queue.push_back(source);
                }
            }
        }
    };
    returns[entry->second] = 1;
    return_queue.push_back(entry->second);
    extend_returns();
    uint64_t return_bridges = 0;
    // Scan capacity vertices once. Any nonempty set still unable to return induces
    // a forward-tree forest with a leaf, which has capacity and would be processed.
    for (const auto source : available) {
        if (returns[source] != 0) {
            continue;
        }
        uint64_t target = return_queue.front();
        float best = std::numeric_limits<float>::infinity();
        constexpr uint64_t samples = 32;  // sufficient to find a geometrically close
                                          // anchor without scanning all O(R) candidates
        const auto count = std::min<uint64_t>(samples, return_queue.size());
        for (uint64_t sample = 0; sample < count; ++sample) {
            const auto candidate = return_queue[sample * return_queue.size() / count];
            const auto distance = codes->ComputePairVectors(ids[source], ids[candidate]);
            if (distance < best) {
                target = candidate;
                best = distance;
            }
        }
        row.clear();
        graph->GetNeighbors(ids[source], row);
        if (row.size() >= degree) {
            uint64_t replace = absent;
            float farthest = -std::numeric_limits<float>::infinity();
            for (uint64_t edge = 0; edge < row.size(); ++edge) {
                const auto found = offsets.find(row[edge]);
                if (found != offsets.end() && parent[found->second] == ids[source]) {
                    continue;
                }
                const auto distance = codes->ComputePairVectors(ids[source], row[edge]);
                if (replace == absent || distance > farthest) {
                    replace = edge;
                    farthest = distance;
                }
            }
            CHECK_ARGUMENT(replace != absent,
                           "Pyramid return bridge cannot replace a tree edge: all " +
                               std::to_string(row.size()) +
                               " edges are forward-tree children; consider "
                               "increasing graph degree");
            row[replace] = ids[target];
        } else {
            row.push_back(ids[target]);
        }
        graph->InsertNeighborsById(ids[source], row);
        returns[source] = 1;
        return_queue.push_back(source);
        ++return_bridges;
        extend_returns();
    }
    CHECK_ARGUMENT(return_queue.size() == ids.size(),
                   "Pyramid representatives must be able to return to the graph entry");
    if (return_bridges != 0) {
        logger::info("[pyramid_duplicate_connectivity] repaired {} representative return bridges",
                     return_bridges);
    }
    if (bridges != 0) {
        logger::info(
            "[pyramid_duplicate_connectivity] repaired {} representative connectivity "
            "bridges",
            bridges);
    }
}

void
Pyramid::add_graph_point(const Hierarchy& hierarchy,
                         IndexNode& node,
                         InnerIdType inner_id,
                         const void* vector,
                         uint64_t ef_construction,
                         bool use_self_as_entry,
                         int sampled_route_level) {
    std::unique_lock<std::mutex> admission_lock;
    IndexNode::DuplicateAdmission::Stripe* admission_stripe = nullptr;
    IndexNode::DuplicateAdmission::Key key;
    if (support_duplicate_ && not use_self_as_entry) {
        const auto codes = construction_codes();
        const auto code_key = [&](InnerIdType id) {
            const auto hash = IndexNode::DuplicateAdmission::CodeLess{codes, fused_root_}.Hash(id);
            CHECK_ARGUMENT(hash.has_value(),
                           "Pyramid duplicate admission requires construction codes");
            return IndexNode::DuplicateAdmission::Key{*hash, id};
        };
        key = code_key(inner_id);
        {
            // The normal path must remain shared: routed insertion holds a shared
            // topology lock throughout construction, so an exclusive check here
            // would convoy every otherwise independent representative insertion.
            std::shared_lock lock(node.mutex_);
            if (node.duplicate_admission_ == nullptr) {
                lock.unlock();
                std::unique_lock init_lock(node.mutex_);
                if (node.duplicate_admission_ == nullptr) {
                    auto admission = std::make_unique<IndexNode::DuplicateAdmission>(
                        IndexNode::DuplicateAdmission::CodeLess{codes, fused_root_}, allocator_);
                    // Cache restore and deserialize do not persist this transient index.
                    for (const auto id : node.get_ids_unlocked()) {
                        // Sparse GetIds enumerates explicit physical rows, including
                        // empty owners; aliases have no row. Dense and compressed
                        // storage do not preserve that empty-row distinction.
                        if (node.graph_param_->graph_storage_type_ !=
                                GraphStorageTypes::GRAPH_STORAGE_TYPE_SPARSE &&
                            node.graph_->GetNeighborSize(id) == 0 && id != node.entry_point_) {
                            continue;
                        }
                        auto existing = code_key(id);
                        if (admission
                                ->stripes[existing.first %
                                          IndexNode::DuplicateAdmission::Stripe::kStripeCount]
                                ->representatives.emplace(existing, id)
                                .second) {
                            admission->representative_count.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (node.graph_param_->graph_storage_type_ !=
                        GraphStorageTypes::GRAPH_STORAGE_TYPE_SPARSE) {
                        // Dense/compressed legacy rows cannot identify an isolated
                        // empty owner. Only persisted nontrivial duplicate groups prove
                        // membership; never seed unused dense high-water slots.
                        const auto seed_observable = [&](InnerIdType id) {
                            auto existing = code_key(id);
                            if (admission
                                    ->stripes[existing.first %
                                              IndexNode::DuplicateAdmission::Stripe::kStripeCount]
                                    ->representatives.emplace(existing, id)
                                    .second) {
                                admission->representative_count.fetch_add(
                                    1, std::memory_order_relaxed);
                            }
                        };
                        Vector<InnerIdType> row(allocator_);
                        for (const auto id : node.get_ids_unlocked()) {
                            row.clear();
                            node.graph_->GetNeighbors(id, row);
                            for (const auto target : row) {
                                seed_observable(target);
                            }
                        }
                        if (node.routing_ != nullptr) {
                            for (const auto& route : node.routing_->graphs) {
                                for (const auto id : route->GetIds()) {
                                    seed_observable(id);
                                }
                            }
                        }
                        auto tracker = node.graph_->GetDuplicateTracker();
                        const auto total = node.graph_->TotalCount();
                        Vector<uint8_t> visited(total, 0, allocator_);
                        for (InnerIdType id = 0; id < total; ++id) {
                            if (visited[id] != 0) {
                                continue;
                            }
                            visited[id] = 1;
                            auto aliases = tracker->GetDuplicateIds(id);
                            if (aliases.empty()) {
                                continue;
                            }
                            for (const auto alias : aliases) {
                                if (alias < total) {
                                    visited[alias] = 1;
                                }
                            }
                            auto existing = code_key(id);
                            auto& representatives =
                                admission
                                    ->stripes[existing.first %
                                              IndexNode::DuplicateAdmission::Stripe::kStripeCount]
                                    ->representatives;
                            if (representatives.find(existing) != representatives.end()) {
                                continue;
                            }
                            // No row, incoming or routed owner was observable. Normalize one
                            // group member for future admission without claiming to
                            // recover its historical row owner. The persisted alias
                            // cycle is unchanged, so all old labels remain attached.
                            node.graph_->InsertNeighborsById(id, Vector<InnerIdType>(allocator_));
                            representatives.emplace(existing, id);
                            admission->representative_count.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    node.duplicate_admission_ = std::move(admission);
                }
            }
        }
        admission_stripe =
            node.duplicate_admission_
                ->stripes[key.first % IndexNode::DuplicateAdmission::Stripe::kStripeCount]
                .get();
        admission_lock = std::unique_lock<std::mutex>(admission_stripe->mutex);
        const auto existing = admission_stripe->representatives.find(key);
        if (existing != admission_stripe->representatives.end()) {
            node.graph_->SetDuplicateId(existing->second, inner_id);
            return;
        }
    }
    const auto publish_admission = [&](InnerIdType owner) {
        if (admission_stripe != nullptr) {
            if (admission_stripe->representatives.emplace(key, owner).second) {
                node.duplicate_admission_->representative_count.fetch_add(
                    1, std::memory_order_relaxed);
            }
        }
    };
    if (node.has_routing()) {
        const auto owner = add_routed_point(hierarchy,
                                            node,
                                            inner_id,
                                            vector,
                                            ef_construction,
                                            use_self_as_entry,
                                            sampled_route_level);
        publish_admission(owner);
        return;
    }

    const auto owner = add_bottom_graph_point(
        hierarchy, node, inner_id, vector, ef_construction, use_self_as_entry);
    publish_admission(owner);
}

struct Pyramid::BottomGraphBuildOperations {
    struct State {
        InnerIdType id;
        const void* vector;
        InnerSearchParam search_param;
        FlattenInterfacePtr codes;
        bool update_entry_point{false};

        State(InnerIdType id, const void* vector) : id(id), vector(vector) {
        }
    };
    Pyramid& owner;
    const Hierarchy& hierarchy;
    IndexNode& node;
    uint64_t ef_construction;
    bool use_self_as_entry;
    const void* vector;
    FlattenInterfacePtr decode_codes{nullptr};
    float* decoded_vector{nullptr};

    [[nodiscard]] State
    MakeState(InnerIdType id, uint64_t /*processed*/) const {
        return State{id, vector};
    }

    bool
    Prepare(State& state) {
        if (node.graph_->TotalCount() == 0) {
            node.graph_->InsertNeighborsById(state.id, Vector<InnerIdType>(owner.allocator_));
            node.entry_point_ = state.id;
            return true;
        }
        if (decode_codes != nullptr) {
            auto buffer = decode_codes->AcquireCodesById(state.id);
            if (!(buffer and decode_codes->Decode(buffer.Data(), decoded_vector))) {
                throw VsagException(ErrorType::INTERNAL_ERROR,
                                    "Pyramid graph promotion requires decodable vectors");
            }
            state.vector = decoded_vector;
        }
        const auto ef = ef_construction == 0 ? hierarchy.ef_construction : ef_construction;
        auto& param = state.search_param;
        param.ef = ef;
        param.topk = static_cast<int64_t>(ef);
        param.search_mode = KNN_SEARCH;
        param.hops_limit = 10000;
        if (owner.support_duplicate_ && not use_self_as_entry) {
            param.find_duplicate = true;
            param.duplicate_query_id = state.id;
        }
        state.codes = owner.construction_codes();
        {
            std::scoped_lock<std::mutex> random_lock(owner.random_generator_mutex_);
            state.update_entry_point = owner.is_update_entry_point(node.graph_->TotalCount());
        }
        bool has_cached_neighbors = false;
        if (use_self_as_entry) {
            SharedLock point_lock(owner.points_mutex_, state.id);
            has_cached_neighbors = node.graph_->GetNeighborSize(state.id) > 0;
        }
        param.ep = use_self_as_entry && has_cached_neighbors ? state.id : node.entry_point_;
        return false;
    }

    DistHeapPtr
    Search(State& state) {
        return owner.search_graph_for_add(
            node.graph_, state.codes, state.id, state.vector, state.search_param);
    }
    bool
    AcceptDuplicate(const State& state, const DistHeapPtr& /*candidates*/) {
        if (owner.support_duplicate_ && state.search_param.duplicate_id >= 0) {
            std::unique_lock lock(owner.label_lookup_mutex_);
            node.graph_->SetDuplicateId(static_cast<InnerIdType>(state.search_param.duplicate_id),
                                        state.id);
            return true;
        }
        return false;
    }
    void
    Connect(State& state, const DistHeapPtr& candidates) {
        if (use_self_as_entry) {
            owner.connect_cached_graph_point(
                state.id, state.vector, candidates, node.graph_, state.codes, hierarchy.alpha);
        } else {
            mutually_connect_new_element(state.id,
                                         candidates,
                                         node.graph_,
                                         state.codes,
                                         owner.points_mutex_,
                                         owner.allocator_,
                                         hierarchy.alpha,
                                         &owner.adaptive_pruning_);
        }
    }
    void
    Finish(State& state) {
        if (state.update_entry_point) {
            node.entry_point_ = state.id;
        }
    }
};

InnerIdType
Pyramid::add_bottom_graph_point(const Hierarchy& hierarchy,
                                IndexNode& node,
                                InnerIdType inner_id,
                                const void* vector,
                                uint64_t ef_construction,
                                bool use_self_as_entry) {
    std::unique_lock graph_lock(node.mutex_);
    BottomGraphBuildOperations ops{
        *this, hierarchy, node, ef_construction, use_self_as_entry, vector};
    auto state = ops.MakeState(inner_id, 0);
    if (not ops.Prepare(state)) {
        if (not state.update_entry_point) {
            graph_lock.unlock();
        }
        GraphBuildHelper::RunPrepared(ops, state);
        if (state.search_param.duplicate_id >= 0) {
            return static_cast<InnerIdType>(state.search_param.duplicate_id);
        }
    }
    return inner_id;
}

void
Pyramid::add_one_point(const Hierarchy& hierarchy,
                       IndexNode* node,
                       InnerIdType inner_id,
                       const void* vector,
                       uint64_t ef_construction,
                       bool use_self_as_entry,
                       int sampled_route_level) {
    {
        std::shared_lock graph_lock(node->mutex_);
        if (node->status_ == IndexNode::Status::GRAPH) {
            graph_lock.unlock();
            add_graph_point(hierarchy,
                            *node,
                            inner_id,
                            vector,
                            ef_construction,
                            use_self_as_entry,
                            sampled_route_level);
            return;
        }
    }

    std::unique_lock graph_lock(node->mutex_);
    if (node->status_ == IndexNode::Status::NO_INDEX) {
        node->Init();
        Vector<InnerIdType>(allocator_).swap(node->ids_);
    }

    if (node->status_ == IndexNode::Status::FLAT) {
        node->ids_.push_back(inner_id);
        if (node->ids_.size() < node->index_min_size_) {
            return;
        }

        // Keep the FLAT node intact until the replacement graph is complete.
        IndexNode graph_node(allocator_,
                             node->graph_param_,
                             node->index_min_size_,
                             node->common_param_,
                             node->child_graph_param_);
        graph_node.level_ = node->level_;
        graph_node.ids_ = node->ids_;
        graph_node.Init();

        // Replay through exact-code admission before the shared bottom-graph builder.
        // Approximate neighbor search alone can miss an existing identical owner.
        if (base_codes_->SupportSplitCodeStorage() and raw_vector_ == nullptr) {
            for (const auto id : node->ids_) {
                add_graph_point(hierarchy, graph_node, id, nullptr, 0, false, -1);
            }
        } else {
            auto codes = decodable_codes();
            Vector<float> decoded_vector(dim_, allocator_);
            for (const auto id : node->ids_) {
                auto buffer = codes->AcquireCodesById(id);
                if (not(buffer and codes->Decode(buffer.Data(), decoded_vector.data()))) {
                    throw VsagException(ErrorType::INTERNAL_ERROR,
                                        "Pyramid graph promotion requires decodable vectors");
                }
                add_graph_point(hierarchy, graph_node, id, decoded_vector.data(), 0, false, -1);
            }
        }

        node->graph_ = std::move(graph_node.graph_);
        node->graph_param_ = std::move(graph_node.graph_param_);
        if (graph_node.duplicate_admission_ != nullptr) {
            // Promotion builds a private graph while holding this node's topology
            // lock. Its admission locks must not migrate into the published node:
            // normal insertion takes admission before topology. Transfer only the
            // maps; the private graph has no concurrent users or escaping pointers.
            // The moved maps retain their original CodeLess comparators (which use the
            // same construction_codes pointer), so the new admission's constructor
            // argument is effective only for any new stripes added later.
            auto admission = std::make_unique<IndexNode::DuplicateAdmission>(
                IndexNode::DuplicateAdmission::CodeLess{construction_codes(), fused_root_},
                allocator_);
            for (uint64_t stripe = 0; stripe < admission->stripes.size(); ++stripe) {
                admission->stripes[stripe]->representatives =
                    std::move(graph_node.duplicate_admission_->stripes[stripe]->representatives);
            }
            admission->representative_count.store(
                graph_node.duplicate_admission_->representative_count.load(
                    std::memory_order_relaxed),
                std::memory_order_relaxed);
            node->duplicate_admission_ = std::move(admission);
        }
        node->entry_point_ = graph_node.entry_point_;
        node->status_ = IndexNode::Status::GRAPH;
        Vector<InnerIdType>(allocator_).swap(node->ids_);
        return;
    }

    graph_lock.unlock();
    add_graph_point(hierarchy,
                    *node,
                    inner_id,
                    vector,
                    ef_construction,
                    use_self_as_entry,
                    sampled_route_level);
}

std::vector<IndexNode*>
Pyramid::collect_path_nodes(Hierarchy& h, const std::string* paths, uint64_t path_count) {
    std::vector<IndexNode*> nodes;
    const bool needs_deduplication = path_count > 1;
    std::unordered_set<IndexNode*> seen_nodes;
    const auto add_node = [&](IndexNode* node) {
        if (not needs_deduplication || seen_nodes.insert(node).second) {
            nodes.push_back(node);
        }
    };
    for (uint64_t i = 0; i < path_count; ++i) {
        auto path_slices = split(paths[i], PART_SLASH);
        IndexNode* node = h.root.get();
        add_node(node);
        for (const auto& path_slice : path_slices) {
            node = node->GetChild(path_slice, true);
            add_node(node);
        }
    }
    return nodes;
}

void
Pyramid::populate_path_tree(Hierarchy& h,
                            const DatasetPtr& dataset,
                            const std::string& hierarchy_name,
                            int64_t count,
                            const Vector<int64_t>* input_indices) {
    const auto* legacy_paths = dataset->GetPaths(hierarchy_name);
    const auto valid_count =
        input_indices == nullptr ? count : static_cast<int64_t>(input_indices->size());
    for (InnerIdType inner_id = 0; inner_id < valid_count; ++inner_id) {
        const auto input_index = input_indices == nullptr ? inner_id : input_indices->at(inner_id);
        uint64_t path_count = legacy_paths == nullptr ? 0 : 1;
        const auto* paths =
            legacy_paths == nullptr
                ? GetDatasetPaths(
                      *dataset, hierarchy_name, static_cast<uint64_t>(input_index), path_count)
                : legacy_paths + input_index;
        for (auto* node : collect_path_nodes(h, paths, path_count)) {
            if (std::find(h.no_build_levels.begin(), h.no_build_levels.end(), node->level_) ==
                h.no_build_levels.end()) {
                node->ids_.push_back(inner_id);
            }
        }
    }
}

void
Pyramid::populate_hierarchy_trees(const DatasetPtr& base, const Vector<int64_t>* input_indices) {
    const auto data_num = base->GetNumElements();
    if (thread_pool_ != nullptr && not thread_pool_->IsCurrentThread() && hierarchies_.size() > 1) {
        Vector<std::future<void>> futures(allocator_);
        futures.reserve(hierarchies_.size());
        std::exception_ptr submit_exception = nullptr;
        try {
            for (const auto& [hname, hierarchy_ptr] : hierarchies_) {
                // Hierarchy keys stay alive until every future below has completed.
                const auto* hierarchy_name = &hname;
                futures.push_back(thread_pool_->GeneralEnqueue(
                    [&hierarchy = *hierarchy_ptr, base, hierarchy_name, data_num, input_indices]() {
                        populate_path_tree(
                            hierarchy, base, *hierarchy_name, data_num, input_indices);
                    }));
            }
        } catch (...) {
            submit_exception = std::current_exception();
        }
        drain_futures(futures, submit_exception);
        return;
    }

    for (const auto& [hname, hierarchy_ptr] : hierarchies_) {
        populate_path_tree(*hierarchy_ptr, base, hname, data_num, input_indices);
    }
}

void
Pyramid::add_to_hierarchy(Hierarchy& h,
                          const void* data_vectors,
                          const DatasetPtr& dataset,
                          const std::string& hierarchy_name,
                          const Vector<int64_t>& input_indices,
                          int64_t first_inner_id) {
    run_parallel_insertions(*h.root, input_indices.size(), [&](uint64_t offset, int sampled_level) {
        const auto input_index = input_indices[offset];
        const auto inner_id = static_cast<InnerIdType>(offset + first_inner_id);
        const auto* vector = base_codes_->SupportSplitCodeStorage() and raw_vector_ == nullptr
                                 ? nullptr
                                 : element_ptr(data_vectors, input_index);
        uint64_t path_count = 0;
        const auto* paths = GetDatasetPaths(
            *dataset, hierarchy_name, static_cast<uint64_t>(input_index), path_count);
        for (auto* node : collect_path_nodes(h, paths, path_count)) {
            if (std::find(h.no_build_levels.begin(), h.no_build_levels.end(), node->level_) !=
                h.no_build_levels.end()) {
                continue;
            }
            add_one_point(h,
                          node,
                          inner_id,
                          vector,
                          0,
                          false,
                          node == h.root.get() ? sampled_level : std::numeric_limits<int>::min());
        }
    });
}

void
Pyramid::search_hierarchy(const Hierarchy& h,
                          const SearchFunc& search_func,
                          const VisitedListPtr& vl,
                          DistHeapPtr& search_result,
                          const std::vector<std::vector<std::string>>& parsed_paths,
                          const InnerSearchParam& search_param,
                          ReasoningContext* reasoning_ctx) const {
    std::vector<IndexNode*> search_nodes;
    std::unordered_set<IndexNode*> seen_nodes;
    const std::function<void(IndexNode*)> collect_search_nodes = [&](IndexNode* node) {
        std::vector<IndexNode*> children;
        {
            std::shared_lock lock(node->mutex_);
            if (node->status_ != IndexNode::Status::NO_INDEX) {
                if (seen_nodes.insert(node).second) {
                    search_nodes.push_back(node);
                }
                return;
            }
            children.reserve(node->children_.size());
            for (const auto& [key, child] : node->children_) {
                children.push_back(child.get());
            }
        }
        for (auto* child : children) {
            collect_search_nodes(child);
        }
    };

    for (const auto& one_path : parsed_paths) {
        IndexNode* node = h.root.get();
        for (const auto& item : one_path) {
            node = node->GetChild(item, false);
            if (node == nullptr) {
                break;
            }
        }
        if (node != nullptr) {
            collect_search_nodes(node);
        }
    }

    Vector<DistHeapPtr> search_result_lists(search_nodes.size(), allocator_);
    for (auto& result : search_result_lists) {
        result = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
    }
    if (thread_pool_ != nullptr && not thread_pool_->IsCurrentThread() &&
        search_param.parallel_search_thread_count > 1) {
        const auto worker_count =
            std::min<uint64_t>(search_param.parallel_search_thread_count, search_nodes.size());
        std::atomic<uint64_t> next_node{0};
        Vector<std::future<void>> futures(allocator_);
        futures.reserve(worker_count);
        std::exception_ptr submit_exception = nullptr;
        try {
            for (uint64_t worker = 0; worker < worker_count; ++worker) {
                futures.push_back(thread_pool_->GeneralEnqueue([&] {
                    for (;;) {
                        const auto i = next_node.fetch_add(1, std::memory_order_relaxed);
                        if (i >= search_nodes.size()) {
                            break;
                        }
                        VisitedListGuard vl_guard(pool_.get());
                        search_nodes[i]->Search(search_func,
                                                vl_guard.get(),
                                                search_result_lists[i],
                                                search_param.ef,
                                                reasoning_ctx);
                    }
                }));
            }
        } catch (...) {
            submit_exception = std::current_exception();
        }
        drain_futures(futures, submit_exception);
    } else {
        for (uint64_t i = 0; i < search_nodes.size(); ++i) {
            if (search_nodes.size() > 1) {
                VisitedListGuard vl_guard(pool_.get());
                search_nodes[i]->Search(search_func,
                                        vl_guard.get(),
                                        search_result_lists[i],
                                        search_param.ef,
                                        reasoning_ctx);
            } else {
                search_nodes[i]->Search(
                    search_func, vl, search_result_lists[i], search_param.ef, reasoning_ctx);
            }
        }
    }

    if (search_result_lists.size() == 1) {
        search_result = search_result_lists[0];
        return;
    }

    auto merged_result = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
    UnorderedMap<InnerIdType, float> best_distances(allocator_);
    Vector<InnerIdType> result_ids(allocator_);
    for (const auto& result : search_result_lists) {
        const auto* records = result->GetData();
        for (uint64_t i = 0; i < result->Size(); ++i) {
            const auto& [distance, inner_id] = records[i];
            auto [iter, inserted] = best_distances.emplace(inner_id, distance);
            if (inserted) {
                result_ids.push_back(inner_id);
            } else {
                iter.value() = std::min(iter.value(), distance);
            }
        }
    }
    for (const auto inner_id : result_ids) {
        merged_result->Push(best_distances.at(inner_id), inner_id);
    }
    search_result = std::move(merged_result);
}

std::vector<std::vector<std::string>>
Pyramid::parse_path(const std::string& path) {
    auto multi_paths = split(path, PART_BAR);
    std::vector<std::vector<std::string>> parsed_paths;
    parsed_paths.reserve(multi_paths.size());
    for (const auto& single_path : multi_paths) {
        parsed_paths.push_back(parse_atomic_path(single_path));
    }
    return parsed_paths;
}

std::vector<std::string>
Pyramid::parse_atomic_path(const std::string& path) {
    return split(path, PART_SLASH);
}

DistHeapPtr
Pyramid::search_node(const IndexNode* node,
                     const VisitedListPtr& vl,
                     const InnerSearchParam& search_param,
                     const DatasetPtr& query,
                     const FlattenInterfacePtr& codes,
                     QueryContext& shared_ctx,
                     uint64_t subindex_ef_search,
                     DistanceRecordVector* rabitq_lower_bound_candidates) const {
    // Routing temporarily changes distance_phase, so each sub-graph needs its own context.
    auto ctx = shared_ctx;
    std::shared_lock lock(node->mutex_);
    DistHeapPtr results = nullptr;
    const auto* query_vector = get_data(query);
    const auto computer = codes->FactoryComputer(query_vector);

    if (node->status_ == IndexNode::Status::FLAT) {
        results = std::make_shared<StandardHeap<true, false>>(ctx.alloc, -1);
        if (search_param.time_cost != nullptr and search_param.time_cost->CheckOvertime() and
            ctx.stats != nullptr) {
            ctx.stats->is_timeout.store(true, std::memory_order_relaxed);
            return results;
        }
        const auto* ids_ptr = node->ids_.data();
        auto id_count = node->ids_.size();
        Vector<InnerIdType> valid_ids(ctx.alloc);

        if (search_param.is_inner_id_allowed != nullptr) {
            const auto& inner_filter = search_param.is_inner_id_allowed;
            valid_ids.reserve(node->ids_.size());
            for (uint64_t i = 0; i < id_count; ++i) {
                if (inner_filter->CheckValid(ids_ptr[i])) {
                    valid_ids.push_back(ids_ptr[i]);
                } else if (ctx.reasoning_ctx != nullptr) {
                    ctx.reasoning_ctx->RecordFilterReject(ids_ptr[i]);  // [reasoning]
                }
            }
            ids_ptr = valid_ids.data();
            id_count = valid_ids.size();
        }

        Vector<float> dists(id_count, ctx.alloc);
        codes->Query(dists.data(), computer, ids_ptr, id_count, &ctx);

        for (uint64_t i = 0; i < id_count; ++i) {
            if (ctx.reasoning_ctx != nullptr) {
                ctx.reasoning_ctx->RecordVisit(ids_ptr[i], dists[i], 0);  // [reasoning]
            }
            if (search_param.distance_threshold.has_value() and
                (not std::isfinite(dists[i]) ||
                 (not search_param.enable_reorder and
                  dists[i] > search_param.distance_threshold.value()))) {
                continue;
            }
            results->Push(dists[i], ids_ptr[i]);
            if (results->Size() > search_param.ef) {
                if (ctx.reasoning_ctx != nullptr) {
                    ctx.reasoning_ctx->RecordEviction(results->Top().second,
                                                      0);  // [reasoning]
                }
                results->Pop();
            }
        }
    } else if (node->status_ == IndexNode::Status::GRAPH) {
        InnerSearchParam modified_param = search_param;
        modified_param.ep =
            resolve_entry_point(*node, vl, query_vector, codes, computer, search_param, ctx);
        if (node->level_ != 0) {
            if (search_param.search_mode == KNN_SEARCH) {
                modified_param.ef = std::min(
                    modified_param.ef,
                    get_suitable_ef_search(
                        search_param.topk, node->graph_->TotalCount(), subindex_ef_search));
            }
        }
        modified_param.topk = static_cast<int64_t>(modified_param.ef);
        const auto search_bottom = [&](DistanceRecordVector* lower_bounds) {
            return searcher_->SearchWithPresetComputer(node->graph_,
                                                       codes,
                                                       vl,
                                                       query_vector,
                                                       modified_param,
                                                       label_table_,
                                                       &ctx,
                                                       lower_bounds,
                                                       computer);
        };
        results = search_bottom(rabitq_lower_bound_candidates);
        const auto required = static_cast<uint64_t>(search_param.topk);
        if (search_param.search_mode == KNN_SEARCH && results->Size() < required &&
            graph_type_ == GRAPH_TYPE_VALUE_PIPNN && node->has_routing() &&
            !node->routing_->graphs.empty() && !search_param.consider_duplicate &&
            search_param.is_inner_id_allowed == nullptr && search_param.executors.empty() &&
            !search_param.distance_threshold && search_param.time_cost == nullptr &&
            search_param.hops_limit == std::numeric_limits<uint32_t>::max()) {
            // A routed entry can land in a disconnected PiPNN component smaller than k.
            // Reuse the bottom visited list and query computer across alternate entries.
            Vector<InnerIdType> entries(ctx.alloc);
            {
                SharedLock point_lock(points_mutex_, modified_param.ep);
                node->routing_->graphs.front()->GetNeighbors(modified_param.ep, entries);
            }
            DistanceRecordVector extra_bounds(ctx.alloc);
            for (const auto entry : entries) {
                if (results->Size() >= required) {
                    break;
                }
                if (vl->Get(entry)) {
                    continue;
                }
                modified_param.ep = entry;
                results->Merge(*search_bottom(
                    rabitq_lower_bound_candidates != nullptr ? &extra_bounds : nullptr));
                if (rabitq_lower_bound_candidates != nullptr) {
                    rabitq_lower_bound_candidates->insert(rabitq_lower_bound_candidates->end(),
                                                          extra_bounds.begin(),
                                                          extra_bounds.end());
                }
            }
        }
    }

    return results;
}
void
Pyramid::SetImmutable() {
    if (this->immutable_.load(std::memory_order_acquire)) {
        return;
    }
    this->points_mutex_.reset();
    this->points_mutex_ = std::make_shared<EmptyMutex>();
    this->searcher_->SetMutexArray(this->points_mutex_);
    if (fused_searcher_ != nullptr) {
        fused_searcher_->SetMutexArray(points_mutex_);
    }
    this->immutable_.store(true, std::memory_order_release);
}

float
Pyramid::CalcDistanceById(const float* query, int64_t id, bool calculate_precise_distance) const {
    CHECK_ARGUMENT(data_type_ == DataTypes::DATA_TYPE_FLOAT,
                   "non-float32 Pyramid distance requires a native Dataset query");
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    return calc_native_distance_by_id(query, id, calculate_precise_distance);
}

float
Pyramid::CalcDistanceById(const DatasetPtr& query,
                          int64_t id,
                          bool calculate_precise_distance) const {
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    CHECK_ARGUMENT(query->GetNumElements() == 1, "single-ID distance requires one query");
    CHECK_ARGUMENT(query->GetDim() == dim_, "distance query dimension mismatch");
    const auto* native_query = get_data(query);
    CHECK_ARGUMENT(native_query != nullptr, "distance query representation must match index dtype");
    return calc_native_distance_by_id(native_query, id, calculate_precise_distance);
}

DatasetPtr
Pyramid::CalcDistancesById(const DatasetPtr& query,
                           const int64_t* ids,
                           int64_t count,
                           bool calculate_precise_distance,
                           int64_t topk) const {
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    CHECK_ARGUMENT(query->GetNumElements() > 0, "distance query count must be positive");
    CHECK_ARGUMENT(query->GetDim() == dim_, "distance query dimension mismatch");
    const auto* native_query = get_data(query);
    CHECK_ARGUMENT(native_query != nullptr, "distance query representation must match index dtype");
    static_cast<void>(element_ptr(native_query, query->GetNumElements() - 1));
    // The shared Dataset adapter preserves native half rows, per-query ID lists,
    // invalid-ID markers and top-k selection through the single-ID overload above.
    return InnerIndexInterface::CalcDistancesById(
        query, ids, count, calculate_precise_distance, topk);
}

float
Pyramid::calc_native_distance_by_id(const void* query,
                                    int64_t id,
                                    bool calculate_precise_distance) const {
    std::shared_lock<std::shared_mutex> lock(resize_mutex_);
    auto flat = this->base_codes_;
    if (has_precise_reorder() && calculate_precise_distance) {
        flat = this->precise_codes_;
    }
    if (raw_vector_ != nullptr && calculate_precise_distance) {
        flat = this->raw_vector_;
    }
    InnerIdType inner_id = 0;
    {
        std::shared_lock<std::shared_mutex> label_lock(label_lookup_mutex_);
        auto [found, found_id] = label_table_->TryGetIdByLabel(id);
        if (not found) {
            ThrowLabelNotFound(id);
        }
        inner_id = found_id;
    }
    auto computer = flat->FactoryComputer(query);
    float distance = 0.0F;
    flat->Query(&distance, computer, &inner_id, 1);
    return distance;
}

DatasetPtr
Pyramid::CalcDistancesById(const float* query,
                           const int64_t* ids,
                           int64_t count,
                           bool calculate_precise_distance,
                           int64_t topk) const {
    CHECK_ARGUMENT(data_type_ == DataTypes::DATA_TYPE_FLOAT,
                   "non-float32 Pyramid distance requires a native Dataset query");
    const bool valid_topk = topk == -1 || topk > 0;
    CHECK_ARGUMENT(valid_topk, "distance topk must be -1 or positive");
    std::shared_lock<std::shared_mutex> lock(resize_mutex_);
    auto flat = this->base_codes_;
    if (has_precise_reorder() && calculate_precise_distance) {
        flat = this->precise_codes_;
    }
    if (raw_vector_ != nullptr && calculate_precise_distance) {
        flat = this->raw_vector_;
    }
    std::vector<bool> validity;
    auto result = InnerIndexInterface::calc_distance_by_id(query, ids, count, flat, &validity);
    if (topk == -1) {
        return result;
    }
    return ApplyTopkWithValidity(result->GetDistances(), ids, count, 1, topk, validity, allocator_);
}

void
Pyramid::GetVectorByInnerId(InnerIdType inner_id, float* data) const {
    std::shared_lock<std::shared_mutex> lock(resize_mutex_);
    auto codes = decodable_codes();
    if (fused_root_ != nullptr && codes == base_codes_) {
        CHECK_ARGUMENT(fused_codes_->DecodeFusedById(inner_id, data),
                       "failed to decode fused Pyramid vector");
        return;
    }
    auto buffer = codes->AcquireCodesById(inner_id);
    const bool decoded = buffer and codes->Decode(buffer.Data(), data);
    if (not decoded) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "Pyramid vector source does not support decode");
    }
}

void
Pyramid::GetFloat32VectorByInnerId(InnerIdType inner_id, float* data) const {
    if (data_type_ != DataTypes::DATA_TYPE_FP16 and data_type_ != DataTypes::DATA_TYPE_BF16) {
        this->GetVectorByInnerId(inner_id, data);
        return;
    }
    std::shared_lock<std::shared_mutex> lock(resize_mutex_);
    auto codes = decodable_codes();
    if (fused_root_ != nullptr && codes == base_codes_) {
        CHECK_ARGUMENT(fused_codes_->DecodeFusedById(inner_id, data),
                       "failed to decode fused Pyramid vector");
        return;
    }
    auto buffer = codes->AcquireCodesById(inner_id);
    bool decoded = false;
    if (buffer) {
        // Split RaBitQ uses its own Float32 quantizer rather than the native adapter.
        if (codes->SupportSplitCodeStorage()) {
            decoded = codes->Decode(buffer.Data(), data);
        } else {
            Vector<float> native_row(dim_, allocator_);
            decoded = codes->Decode(buffer.Data(), native_row.data());
            if (decoded) {
                this->expand_native_half_row(native_row.data(), data);
            }
        }
    }
    if (not decoded) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "Pyramid vector source does not support decode");
    }
}

std::string
Pyramid::GetStats() const {
    if (GetNumElements() == 0) {
        JsonType stats;
        stats["total_count"].SetInt64(0);
        stats["live_count"].SetInt64(0);
        stats["deleted_count"].SetInt64(GetNumberRemoved());
        stats["_analysis"]["skipped"]["structure"].SetString("index is empty");
        AddAnalysisMetadata(stats, GetName(), "stats", "partial");
        return stats.Dump(4);
    }
    AnalyzerParam analyzer_param(allocator_);
    analyzer_param.topk = 10;
    analyzer_param.base_sample_size = std::min<uint64_t>(10, this->GetNumElements());
    analyzer_param.search_params = R"({"pyramid": {"ef_search": 500}})";
    auto analyzer = CreateAnalyzer(analyzer_param);
    JsonType stats = analyzer->GetStats();
    if (graph_type_ == GRAPH_TYPE_VALUE_PIPNN) {
        stats["pipnn_build"].SetJson(cache_->GetPiPNNBuildStats());
    }
    if (build_cache_hit_rate_ >= 0.0F) {
        stats["build_cache_hit_rate"].SetFloat(build_cache_hit_rate_);
        stats["build_cache_hit_nodes"].SetUint64(build_cache_hit_nodes_);
        stats["build_cache_missed_nodes"].SetUint64(build_cache_missed_nodes_);
        stats["build_cache_hit_memberships"].SetUint64(build_cache_hit_memberships_);
        stats["build_cache_missed_memberships"].SetUint64(build_cache_missed_memberships_);
        stats["build_cache_restored_edges"].SetUint64(build_cache_restored_edges_);
    } else {
        stats["build_cache_hit_rate"]["skipped_reason"].SetString(
            "index was not built from an imported cache");
    }
    uint64_t total_route_graph_size = 0;
    for (const auto& [name, hierarchy] : hierarchies_) {
        auto root_stats = hierarchy->root->get_graph_stats();
        if (fused_root_ != nullptr && hierarchy->root->owns_shared_codes_) {
            root_stats[HGRAPH_RABITQ_FUSED_LAYOUT_KEY].SetString("external_supplement");
        }
        stats["root_graphs"][name.empty() ? "default" : name].SetJson(root_stats);
        total_route_graph_size += root_stats["route_graph_size"].GetUint64();
    }
    stats["total_route_graph_size"].SetUint64(total_route_graph_size);
    AddAnalysisMetadata(stats, GetName(), "stats", "complete");
    return stats.Dump(4);
}

AnalyzerBasePtr
Pyramid::CreateAnalyzer(const AnalyzerParam& param) const {
    return std::make_shared<PyramidAnalyzer>(this, param);
}
void
Pyramid::collect_graph_nodes(IndexNode* node,
                             const std::string& node_path,

                             std::vector<std::pair<std::string, IndexNode*>>& out) {
    if (node == nullptr) {
        return;
    }
    if (node->status_ == IndexNode::Status::GRAPH) {
        out.emplace_back(node_path, node);
    }
    for (const auto& [key, child] : node->children_) {
        std::string child_path = node_path;
        if (child_path.empty()) {
            child_path = key;
        } else {
            child_path.push_back(PART_SLASH);
            child_path.append(key);
        }
        collect_graph_nodes(child.get(), child_path, out);
    }
}

void
Pyramid::init_index_nodes_with_ids(IndexNode* node) const {
    if (node == nullptr) {
        return;
    }
    if (not node->ids_.empty()) {
        node->Init();
    }
    for (const auto& [key, child] : node->children_) {
        init_index_nodes_with_ids(child.get());
    }
}

void
Pyramid::fulfill_cache(PyramidBuildCache& cache_snapshot) const {
    const auto& source_id_table = label_table_->GetSourceIdTableRef();
    if (source_id_table.empty()) {
        return;
    }

    UnorderedSet<std::string> seen_source_ids(allocator_);
    seen_source_ids.reserve(source_id_table.size());
    for (const auto& source_id : source_id_table) {
        if (source_id.empty()) {
            continue;
        }
        auto inserted = seen_source_ids.emplace(source_id);
        if (not inserted.second) {
            logger::warn(
                "[pyramid_build_cache] skip export because source_id "
                "is duplicated");
            return;
        }
    }

    for (const auto& [hname, h_ptr] : hierarchies_) {
        std::vector<std::pair<std::string, IndexNode*>> graph_nodes;
        collect_graph_nodes(h_ptr->root.get(), std::string{}, graph_nodes);
        for (const auto& [node_path, gnode] : graph_nodes) {
            std::shared_lock lock(gnode->mutex_);
            auto graph_ids = gnode->get_ids_unlocked();
            UnorderedMap<InnerIdType, InnerIdType> member_owners(allocator_);
            if (support_duplicate_) {
                // Dense enumeration includes holes; sparse enumeration omits aliases.
                // Only a populated adjacency row (or the entry point of an isolated
                // graph) identifies the actual representative, never GetGroupId().
                Vector<InnerIdType> members(allocator_);
                for (const auto owner : graph_ids) {
                    if (gnode->graph_->GetNeighborSize(owner) == 0 &&
                        owner != gnode->entry_point_) {
                        continue;
                    }
                    if (member_owners.find(owner) != member_owners.end()) {
                        continue;
                    }
                    member_owners.emplace(owner, owner);
                    members.push_back(owner);
                    for (const auto alias : gnode->graph_->GetDuplicateIds(owner)) {
                        if (member_owners.emplace(alias, owner).second) {
                            members.push_back(alias);
                        }
                    }
                }
                // Every retained member was inserted into member_owners above, so
                // subsequent member_owners.at(inner_id) is defined for all graph_ids.
                graph_ids = std::move(members);
            }
            if (graph_ids.empty()) {
                continue;
            }
            BuildCache graph_cache(allocator_);
            UnorderedMap<InnerIdType, InnerIdType> global_to_local(allocator_);
            global_to_local.reserve(graph_ids.size());
            for (auto inner_id : graph_ids) {
                if (static_cast<uint64_t>(inner_id) >= source_id_table.size()) {
                    continue;
                }
                const auto& source_id = source_id_table[inner_id];
                if (source_id.empty()) {
                    continue;
                }
                auto local_id = static_cast<InnerIdType>(graph_cache.source_ids_.size());
                global_to_local.emplace(inner_id, local_id);
                graph_cache.source_ids_.push_back(source_id);
            }
            for (auto inner_id : graph_ids) {
                auto source_iter = global_to_local.find(inner_id);
                if (source_iter == global_to_local.end()) {
                    continue;
                }
                Vector<InnerIdType> neighbors(allocator_);
                if (support_duplicate_ && member_owners.at(inner_id) != inner_id) {
                    continue;
                }
                gnode->graph_->GetNeighbors(inner_id, neighbors);
                if (neighbors.empty()) {
                    continue;
                }
                Vector<InnerIdType> entry(allocator_);
                entry.push_back(source_iter->second);
                for (auto n : neighbors) {
                    auto neighbor_iter = global_to_local.find(n);
                    if (neighbor_iter != global_to_local.end()) {
                        entry.push_back(neighbor_iter->second);
                    }
                }
                const auto& source_id = graph_cache.source_ids_[source_iter->second];
                graph_cache.neighbors_.insert_or_assign(source_id, std::move(entry));
            }
            if (not graph_cache.neighbors_.empty()) {
                auto& target_cache = cache_snapshot.CreateGraphCache(hname, node_path);
                const auto* retained_cache = cache_->GetGraphCache(hname, node_path);
                if (retained_cache != nullptr) {
                    target_cache.pipnn = retained_cache->pipnn;
                }
                target_cache.source_ids_ = std::move(graph_cache.source_ids_);
                if (support_duplicate_) {
                    PyramidBuildCache::GroupOwners owners(target_cache.source_ids_.size());
                    bool valid = true;
                    for (const auto& [member, local] : global_to_local) {
                        auto owner = global_to_local.find(member_owners.at(member));
                        if (owner == global_to_local.end()) {
                            valid = false;
                            break;
                        }
                        owners[local] = owner->second;
                    }
                    if (valid) {
                        cache_snapshot.SetGroupOwners(hname, node_path, std::move(owners));
                    }
                }
                target_cache.neighbors_ = std::move(graph_cache.neighbors_);
            }
        }
    }
}

void
Pyramid::ExportCache(std::ostream& out_stream) const {
    IOStreamWriter writer(out_stream);
    PyramidBuildCache cache_snapshot(allocator_);
    this->fulfill_cache(cache_snapshot);
    cache_snapshot.Serialize(writer);
}

void
Pyramid::ImportCache(std::istream& in_stream) {
    IOStreamReader reader(in_stream);
    this->cache_->Deserialize(reader);
    pipnn_cache_memory_.store(cache_->GetPiPNNMemoryUsage(), std::memory_order_release);
}

std::vector<int64_t>
Pyramid::build_with_cache(const DatasetPtr& base) {
    build_cache_hit_rate_ = -1.0F;
    build_cache_hit_nodes_ = 0;
    build_cache_missed_nodes_ = 0;
    build_cache_hit_memberships_ = 0;
    build_cache_missed_memberships_ = 0;
    build_cache_restored_edges_ = 0;

    auto start = std::chrono::steady_clock::now();
    int64_t data_num = base->GetNumElements();
    const auto* data_vectors = get_data(base);
    const auto* data_ids = base->GetIds();
    const auto* source_ids = base->GetSourceID();

    CHECK_ARGUMENT(source_ids != nullptr, "build_with_cache requires dataset with source_ids");

    // Reuse the same optimized RaBitQ build session as the plain build path. The session
    // must begin before resize() so the temporary scalar-code storage grows alongside the
    // persistent split storage; on any exception the session destructor aborts the build.
    PyramidOptimizedBuildSession optimized_build(*this);
    logger::debug("[pyramid_build_cache] optimized RaBitQ build session active: {}",
                  optimized_build.Active());

    train_for_build(base);
    resize(data_num);
    for (int64_t i = 0; i < data_num; ++i) {
        auto inner_id = static_cast<InnerIdType>(i);
        // Insert updates both the label remap and label-table total_count_.
        label_table_->Insert(inner_id, data_ids[i]);
        label_table_->InsertSourceId(inner_id, source_ids[i]);
    }
    if (fused_root_ != nullptr) {
        AddBatch batch(allocator_);
        batch.input_indices.resize(data_num);
        std::iota(batch.input_indices.begin(), batch.input_indices.end(), 0);
        batch.storage_preallocated = true;
        encode_add_batch(base, batch);
    } else {
        const auto insert_codes = [&](const FlattenInterfacePtr& codes) {
            // resize() preallocates the full ID range, but not every store supports disjoint writes.
            // Keep unsupported quantizers and non-memory IO on the serial path, as in cold Add.
            ParallelBatchInsertVector(
                codes,
                static_cast<InnerIdType>(data_num),
                nullptr,
                supports_parallel_encode(codes) ? this->thread_pool_.get() : nullptr,
                this->build_thread_count_,
                [this, data_vectors](InnerIdType begin) {
                    return element_ptr(data_vectors, begin);
                });
        };
        // ParallelBatchInsertVector joins all accepted tasks before propagating failures.
        insert_codes(base_codes_);
        if (has_precise_reorder()) {
            insert_codes(precise_codes_);
        }
        if (raw_vector_ != nullptr) {
            insert_codes(raw_vector_);
        }
    }
    cur_element_count_ = data_num;

    for (const auto& [hname, h_ptr] : hierarchies_) {
        if (store_paths_) {
            uint64_t total_path_count = 0;
            bool has_paths = false;
            for (uint64_t offset = 0; offset < static_cast<uint64_t>(data_num); ++offset) {
                uint64_t path_count = 0;
                if (GetDatasetPaths(*base, hname, offset, path_count) != nullptr) {
                    has_paths = true;
                    total_path_count += path_count;
                }
            }
            if (has_paths) {
                auto writer = h_ptr->path_store->AcquireWriter();
                writer.Prepare(static_cast<uint64_t>(data_num), total_path_count);
                for (uint64_t offset = 0; offset < static_cast<uint64_t>(data_num); ++offset) {
                    uint64_t path_count = 0;
                    const auto* paths = GetDatasetPaths(*base, hname, offset, path_count);
                    if (paths != nullptr) {
                        writer.Insert(static_cast<InnerIdType>(offset), paths, path_count);
                    }
                }
            }
        }
        populate_path_tree(*h_ptr, base, hname, data_num);
    }

    for (const auto& [hname, h_ptr] : hierarchies_) {
        init_index_nodes_with_ids(h_ptr->root.get());
    }

    auto codes = construction_codes();
    std::vector<bool> global_hits(static_cast<size_t>(data_num), false);

    for (const auto& [hname, h_ptr] : hierarchies_) {
        std::vector<std::pair<std::string, IndexNode*>> graph_nodes;
        collect_graph_nodes(h_ptr->root.get(), std::string{}, graph_nodes);
        std::vector<bool> hierarchy_hits(static_cast<size_t>(data_num), false);

        UnorderedMap<std::string, InnerIdType> source_id_to_inner(allocator_);
        source_id_to_inner.reserve(data_num);
        for (InnerIdType id = 0; id < static_cast<InnerIdType>(data_num); ++id) {
            source_id_to_inner[source_ids[id]] = id;
        }

        for (const auto& [node_path, gnode] : graph_nodes) {
            Vector<InnerIdType> node_member_ids(allocator_);
            {
                std::shared_lock lock(gnode->mutex_);
                node_member_ids = gnode->ids_;
            }

            Vector<InnerIdType> node_missed_ids(allocator_);
            Vector<InnerIdType> node_hit_ids(allocator_);
            auto* graph_cache = cache_->GetGraphCache(hname, node_path);
            uint64_t restored_aliases = 0;
            if (support_duplicate_) {
                const auto* owners = cache_->GetGroupOwners(hname, node_path);
                bool valid = graph_cache != nullptr && owners != nullptr &&
                             owners->size() == graph_cache->source_ids_.size();
                constexpr InnerIdType invalid_id = std::numeric_limits<InnerIdType>::max();
                UnorderedSet<InnerIdType> members(allocator_);
                for (const auto id : node_member_ids) {
                    members.emplace(id);
                }
                Vector<InnerIdType> remap(allocator_);
                Vector<uint8_t> reusable(allocator_);
                Vector<InnerIdType> representatives(allocator_);
                Vector<std::pair<InnerIdType, InnerIdType>> aliases(allocator_);
                UnorderedSet<InnerIdType> cached_members(allocator_);
                UnorderedSet<InnerIdType> representative_set(allocator_);
                uint64_t rejected_classes = 0;
                if (valid) {
                    remap.resize(owners->size(), invalid_id);
                    reusable.resize(owners->size(), 1);
                    for (uint64_t old = 0; old < remap.size(); ++old) {
                        const auto owner = (*owners)[old];
                        if (owner >= remap.size() || (*owners)[owner] != owner) {
                            valid = false;
                            break;
                        }
                        auto current = source_id_to_inner.find(graph_cache->source_ids_[old]);
                        if (current != source_id_to_inner.end() &&
                            members.find(current->second) != members.end()) {
                            remap[old] = current->second;
                        }
                    }
                    // A lost representative or changed equivalence invalidates its class,
                    // not every unrelated class in this graph. No tracker mutation yet.
                    for (uint64_t old = 0; valid && old < remap.size(); ++old) {
                        if (remap[old] == invalid_id) {
                            continue;
                        }
                        const auto owner = (*owners)[old];
                        if (remap[owner] == invalid_id ||
                            not codes->CompareVectors(remap[old], remap[owner])) {
                            reusable[owner] = 0;
                        }
                    }
                    // Retraining may merge classes. Demote both involved classes; keyed
                    // byte comparison bounds collision work without an all-pairs scan.
                    using Admission = IndexNode::DuplicateAdmission;
                    using Entry = std::pair<const Admission::Key, InnerIdType>;
                    std::map<Admission::Key,
                             InnerIdType,
                             Admission::CodeLess,
                             AllocatorWrapper<Entry>>
                        unique_codes(Admission::CodeLess{codes, fused_root_},
                                     AllocatorWrapper<Entry>(allocator_));
                    for (uint64_t old = 0; valid && old < remap.size(); ++old) {
                        if ((*owners)[old] != old || remap[old] == invalid_id ||
                            reusable[old] == 0) {
                            continue;
                        }
                        const auto hash = unique_codes.key_comp().Hash(remap[old]);
                        if (!hash.has_value()) {
                            reusable[old] = 0;
                            continue;
                        }
                        const auto [found, inserted] = unique_codes.emplace(
                            Admission::Key{*hash, remap[old]}, static_cast<InnerIdType>(old));
                        if (not inserted) {
                            reusable[old] = 0;
                            reusable[found->second] = 0;
                        }
                    }
                    // Validate row headers per class before collecting any restorable IDs.
                    for (uint64_t old = 0; valid && old < remap.size(); ++old) {
                        if ((*owners)[old] != old || remap[old] == invalid_id ||
                            reusable[old] == 0) {
                            continue;
                        }
                        const auto* row =
                            graph_cache->FindNeighborInnerIds(graph_cache->source_ids_[old]);
                        if (row == nullptr || row->empty() || row->front() != old) {
                            reusable[old] = 0;
                        }
                    }
                    for (uint64_t old = 0; valid && old < remap.size(); ++old) {
                        if ((*owners)[old] == old && reusable[old] == 0) {
                            ++rejected_classes;
                        }
                        if (remap[old] == invalid_id || reusable[(*owners)[old]] == 0) {
                            continue;
                        }
                        cached_members.emplace(remap[old]);
                        if ((*owners)[old] == old) {
                            representatives.push_back(remap[old]);
                            representative_set.emplace(remap[old]);
                        } else {
                            aliases.emplace_back(remap[(*owners)[old]], remap[old]);
                        }
                    }
                }
                Vector<Vector<InnerIdType>> rows(allocator_);
                rows.resize(representatives.size(), Vector<InnerIdType>(allocator_));
                for (uint64_t i = 0; valid && i < representatives.size(); ++i) {
                    const auto id = representatives[i];
                    const auto* cached = graph_cache->FindNeighborInnerIds(source_ids[id]);
                    auto& row = rows[i];
                    for (uint64_t edge = 1; edge < cached->size(); ++edge) {
                        const auto old = (*cached)[edge];
                        if (old < remap.size() && remap[old] != id &&
                            representative_set.find(remap[old]) != representative_set.end()) {
                            row.push_back(remap[old]);
                        }
                    }
                    std::sort(row.begin(), row.end());
                    row.erase(std::unique(row.begin(), row.end()), row.end());
                    if (row.size() > gnode->graph_->MaximumDegree()) {
                        Vector<std::pair<float, InnerIdType>> ranked(allocator_);
                        ranked.reserve(row.size());
                        for (const auto neighbor : row) {
                            ranked.emplace_back(codes->ComputePairVectors(id, neighbor), neighbor);
                        }
                        const auto degree = gnode->graph_->MaximumDegree();
                        std::partial_sort(ranked.begin(), ranked.begin() + degree, ranked.end());
                        row.clear();
                        for (uint64_t edge = 0; edge < degree; ++edge) {
                            row.push_back(ranked[edge].second);
                        }
                    }
                    // Empty rows remain explicit representatives; the pre-insertion
                    // reachability repair below connects them without discarding classes.
                }
                valid = valid && not representatives.empty() &&
                        cached_members.size() * 100 >= node_member_ids.size() * 80;
                if (rejected_classes != 0) {
                    logger::info(
                        "[pyramid_build_cache] hierarchy={} path={} rejected_classes={} "
                        "reusable_memberships={} total_memberships={} accepted={}",
                        hname,
                        node_path,
                        rejected_classes,
                        cached_members.size(),
                        node_member_ids.size(),
                        valid);
                }
                if (valid) {
                    std::unique_lock lock(gnode->mutex_);
                    for (uint64_t i = 0; i < representatives.size(); ++i) {
                        gnode->graph_->InsertNeighborsById(representatives[i], rows[i]);
                        build_cache_restored_edges_ += rows[i].size();
                    }
                    for (const auto& [owner, alias] : aliases) {
                        gnode->graph_->SetDuplicateId(owner, alias);
                    }
                    restored_aliases = aliases.size();
                    node_hit_ids = representatives;
                    gnode->entry_point_ = representatives.front();
                    for (const auto id : node_member_ids) {
                        if (cached_members.find(id) != cached_members.end()) {
                            hierarchy_hits[id] = true;
                        } else {
                            node_missed_ids.push_back(id);
                        }
                    }
                } else {
                    // No graph or duplicate tracker mutation has occurred yet.
                    node_missed_ids = node_member_ids;
                }
            } else if (graph_cache != nullptr) {
                std::unique_lock lock(gnode->mutex_);
                UnorderedSet<InnerIdType> node_ids(allocator_);
                node_ids.reserve(node_member_ids.size());
                for (auto inner_id : node_member_ids) {
                    node_ids.insert(inner_id);
                }

                constexpr InnerIdType invalid_id = std::numeric_limits<InnerIdType>::max();
                Vector<InnerIdType> old_to_new(
                    graph_cache->source_ids_.size(), invalid_id, allocator_);
                for (uint64_t old_inner = 0; old_inner < graph_cache->source_ids_.size();
                     ++old_inner) {
                    const auto& cached_source_id = graph_cache->source_ids_[old_inner];
                    auto current = source_id_to_inner.find(cached_source_id);
                    if (current != source_id_to_inner.end()) {
                        old_to_new[old_inner] = current->second;
                    }
                }

                Vector<Vector<InnerIdType>> restored_neighbors(
                    node_member_ids.size(), Vector<InnerIdType>(allocator_), allocator_);
                node_hit_ids.resize(node_member_ids.size());
                node_missed_ids.resize(node_member_ids.size());
                std::atomic<uint64_t> hit_count{0};
                std::atomic<uint64_t> miss_count{0};

                constexpr uint64_t restore_block_size = 4096;
                const uint64_t restore_blocks =
                    (node_member_ids.size() + restore_block_size - 1) / restore_block_size;
                Vector<std::future<void>> restore_futures(allocator_);
                auto* const graph = gnode->graph_.get();
                auto restore_block = [&, graph](uint64_t begin, uint64_t end) {
                    Vector<InnerIdType> new_neighbors(allocator_);
                    new_neighbors.reserve(graph->MaximumDegree());
                    for (uint64_t offset = begin; offset < end; ++offset) {
                        const auto inner_id = node_member_ids[offset];
                        if (inner_id >= static_cast<InnerIdType>(data_num)) {
                            continue;
                        }
                        const auto* cached =
                            graph_cache->FindNeighborInnerIds(source_ids[inner_id]);
                        if (cached == nullptr || cached->size() <= 1) {
                            node_missed_ids[miss_count.fetch_add(1, std::memory_order_relaxed)] =
                                inner_id;
                            continue;
                        }

                        new_neighbors.clear();
                        for (uint64_t cached_offset = 1; cached_offset < cached->size();
                             ++cached_offset) {
                            const auto old_neighbor = (*cached)[cached_offset];
                            if (static_cast<uint64_t>(old_neighbor) >= old_to_new.size()) {
                                continue;
                            }
                            const auto new_neighbor = old_to_new[old_neighbor];
                            if (new_neighbor != invalid_id && new_neighbor != inner_id &&
                                node_ids.find(new_neighbor) != node_ids.end()) {
                                new_neighbors.push_back(new_neighbor);
                            }
                        }
                        std::sort(new_neighbors.begin(), new_neighbors.end());
                        new_neighbors.erase(std::unique(new_neighbors.begin(), new_neighbors.end()),
                                            new_neighbors.end());
                        const auto max_degree = graph->MaximumDegree();
                        if (new_neighbors.size() > max_degree) {
                            const auto* vector = element_ptr(data_vectors, inner_id);
                            auto computer = codes->FactoryComputer(vector);
                            Vector<float> distances(new_neighbors.size(), allocator_);
                            codes->Query(distances.data(),
                                         computer,
                                         new_neighbors.data(),
                                         static_cast<InnerIdType>(new_neighbors.size()),
                                         nullptr);
                            Vector<std::pair<float, InnerIdType>> ranked(allocator_);
                            ranked.reserve(new_neighbors.size());
                            for (uint64_t index = 0; index < new_neighbors.size(); ++index) {
                                ranked.emplace_back(distances[index], new_neighbors[index]);
                            }
                            std::partial_sort(
                                ranked.begin(), ranked.begin() + max_degree, ranked.end());
                            new_neighbors.clear();
                            new_neighbors.reserve(max_degree);
                            for (uint64_t index = 0; index < max_degree; ++index) {
                                new_neighbors.push_back(ranked[index].second);
                            }
                        }

                        if (new_neighbors.empty()) {
                            node_missed_ids[miss_count.fetch_add(1, std::memory_order_relaxed)] =
                                inner_id;
                            continue;
                        }

                        restored_neighbors[offset] = new_neighbors;
                        node_hit_ids[hit_count.fetch_add(1, std::memory_order_relaxed)] = inner_id;
                    }
                };

                if (thread_pool_ != nullptr && not thread_pool_->IsCurrentThread() &&
                    restore_blocks > 1) {
                    restore_futures.reserve(restore_blocks);
                    std::exception_ptr submit_exception = nullptr;
                    try {
                        for (uint64_t block = 0; block < restore_blocks; ++block) {
                            const uint64_t begin = block * restore_block_size;
                            const uint64_t end = std::min<uint64_t>(begin + restore_block_size,
                                                                    node_member_ids.size());
                            restore_futures.push_back(
                                thread_pool_->GeneralEnqueue(restore_block, begin, end));
                        }
                    } catch (...) {
                        submit_exception = std::current_exception();
                    }
                    drain_futures(restore_futures, submit_exception);
                } else {
                    restore_block(0, node_member_ids.size());
                }
                node_hit_ids.resize(hit_count.load(std::memory_order_relaxed));
                node_missed_ids.resize(miss_count.load(std::memory_order_relaxed));
                constexpr uint64_t minimum_fast_path_hit_percent = 80;
                const bool use_fast_path =
                    not node_member_ids.empty() &&
                    node_hit_ids.size() * 100 >=
                        node_member_ids.size() * minimum_fast_path_hit_percent;
                if (use_fast_path) {
                    for (uint64_t offset = 0; offset < node_member_ids.size(); ++offset) {
                        if (not restored_neighbors[offset].empty()) {
                            build_cache_restored_edges_ += restored_neighbors[offset].size();
                            gnode->graph_->InsertNeighborsById(node_member_ids[offset],
                                                               restored_neighbors[offset]);
                        }
                    }
                    for (const auto inner_id : node_hit_ids) {
                        hierarchy_hits[static_cast<size_t>(inner_id)] = true;
                    }
                    gnode->entry_point_ =
                        *std::min_element(node_hit_ids.begin(), node_hit_ids.end());
                } else {
                    node_hit_ids.clear();
                    node_missed_ids = node_member_ids;
                }
            } else {
                node_missed_ids = node_member_ids;
            }

            IndexNode* const graph_node = gnode;
            auto refine_nodes = [this, &h = *h_ptr, graph_node, data_vectors](
                                    const Vector<InnerIdType>& ids,
                                    uint64_t ef_construction,
                                    bool use_self_as_entry) {
                run_parallel_insertions(
                    *graph_node, ids.size(), [&](uint64_t offset, int sampled_level) {
                        const auto inner_id = ids[offset];
                        add_one_point(h,
                                      graph_node,
                                      inner_id,
                                      element_ptr(data_vectors, inner_id),
                                      ef_construction,
                                      use_self_as_entry,
                                      sampled_level);
                    });
            };

            build_cache_hit_memberships_ += node_hit_ids.size() + restored_aliases;
            build_cache_missed_memberships_ += node_missed_ids.size();
            if (support_duplicate_ && not node_hit_ids.empty() && not node_missed_ids.empty()) {
                // Class filtering can remove every edge of a retained row. Restore
                // reachability before misses search or lazy admission enumerates owners.
                repair_duplicate_connectivity(*gnode, &node_hit_ids);
            }
            refine_nodes(node_missed_ids, h_ptr->ef_construction, false);
            if (gnode->has_routing()) {
                // Routing overlays are not part of the build cache. Reinsert cache hits to
                // rebuild route levels while using the restored bottom graph as their seed.
                refine_nodes(node_hit_ids, std::max<uint64_t>(h_ptr->ef_construction / 3, 1), true);
            } else if (node_path.empty() && not node_hit_ids.empty()) {
                // Repair single-layer root rows against a stable graph snapshot. Candidate
                // selection runs in parallel, then forward rows are committed after a barrier.
                // Miss insertion already installs reverse edges; rewriting reverse edges for
                // every cache hit would turn a high-hit warm build back into O(N * degree).
                constexpr uint64_t refine_block_size = 128;
                const uint64_t refine_ef =
                    std::min<uint64_t>(16, std::max<uint64_t>(h_ptr->ef_construction / 3, 1));
                Vector<Vector<InnerIdType>> refined_neighbors(
                    node_hit_ids.size(), Vector<InnerIdType>(allocator_), allocator_);
                const auto codes = construction_codes();
                auto refine_block = [this,
                                     graph_node,
                                     data_vectors,
                                     &node_hit_ids,
                                     &refined_neighbors,
                                     codes,
                                     refine_ef,
                                     alpha = h_ptr->alpha](uint64_t begin, uint64_t end) {
                    for (uint64_t offset = begin; offset < end; ++offset) {
                        const auto inner_id = node_hit_ids[offset];
                        const auto* vector = element_ptr(data_vectors, inner_id);
                        Vector<InnerIdType> existing(allocator_);
                        graph_node->graph_->GetNeighbors(inner_id, existing);

                        InnerSearchParam search_param;
                        search_param.ef = refine_ef;
                        search_param.topk = static_cast<int64_t>(refine_ef);
                        search_param.search_mode = KNN_SEARCH;
                        search_param.hops_limit = std::numeric_limits<uint32_t>::max();
                        search_param.ep = existing.empty() ? graph_node->entry_point_ : inner_id;
                        auto candidates = search_graph_for_add(
                            graph_node->graph_, codes, inner_id, vector, search_param);

                        auto merged = std::make_shared<StandardHeap<true, false>>(allocator_, -1);
                        UnorderedSet<InnerIdType> seen(allocator_);
                        seen.reserve(existing.size() + candidates->Size());
                        Vector<InnerIdType> filtered(allocator_);
                        filtered.reserve(existing.size());
                        for (const auto neighbor : existing) {
                            if (neighbor != inner_id && seen.emplace(neighbor).second) {
                                filtered.push_back(neighbor);
                            }
                        }
                        if (not filtered.empty()) {
                            auto computer = codes->FactoryComputer(vector);
                            Vector<float> distances(filtered.size(), allocator_);
                            codes->Query(distances.data(),
                                         computer,
                                         filtered.data(),
                                         static_cast<InnerIdType>(filtered.size()),
                                         nullptr);
                            for (uint64_t index = 0; index < filtered.size(); ++index) {
                                merged->Push(distances[index], filtered[index]);
                            }
                        }
                        while (not candidates->Empty()) {
                            const auto candidate = candidates->Top();
                            candidates->Pop();
                            if (candidate.second != inner_id &&
                                seen.emplace(candidate.second).second) {
                                merged->Push(candidate.first, candidate.second);
                            }
                        }
                        select_edges_by_heuristic(
                            merged, graph_node->graph_->MaximumDegree(), codes, allocator_, alpha);
                        auto& output = refined_neighbors[offset];
                        output.reserve(merged->Size());
                        while (not merged->Empty()) {
                            output.push_back(merged->Top().second);
                            merged->Pop();
                        }
                    }
                };
                const uint64_t refine_blocks =
                    (node_hit_ids.size() + refine_block_size - 1) / refine_block_size;
                Vector<std::future<void>> refine_futures(allocator_);
                if (thread_pool_ != nullptr && not thread_pool_->IsCurrentThread() &&
                    refine_blocks > 1) {
                    refine_futures.reserve(refine_blocks);
                    std::exception_ptr submit_exception = nullptr;
                    try {
                        for (uint64_t block = 0; block < refine_blocks; ++block) {
                            const uint64_t begin = block * refine_block_size;
                            const uint64_t end =
                                std::min<uint64_t>(begin + refine_block_size, node_hit_ids.size());
                            refine_futures.push_back(
                                thread_pool_->GeneralEnqueue(refine_block, begin, end));
                        }
                    } catch (...) {
                        submit_exception = std::current_exception();
                    }
                    drain_futures(refine_futures, submit_exception);
                } else {
                    refine_block(0, node_hit_ids.size());
                }
                for (uint64_t offset = 0; offset < node_hit_ids.size(); ++offset) {
                    graph_node->graph_->InsertNeighborsById(node_hit_ids[offset],
                                                            refined_neighbors[offset]);
                }
            }
            repair_duplicate_connectivity(*gnode, &node_hit_ids);
            Vector<InnerIdType>(allocator_).swap(gnode->ids_);
        }

        for (InnerIdType id = 0; id < static_cast<InnerIdType>(data_num); ++id) {
            if (hierarchy_hits[static_cast<size_t>(id)]) {
                global_hits[static_cast<size_t>(id)] = true;
            }
        }
    }

    for (bool is_hit : global_hits) {
        if (is_hit) {
            ++build_cache_hit_nodes_;
        }
    }
    build_cache_missed_nodes_ = static_cast<uint64_t>(data_num) - build_cache_hit_nodes_;

    uint64_t total = build_cache_hit_nodes_ + build_cache_missed_nodes_;
    if (total > 0) {
        build_cache_hit_rate_ =
            static_cast<float>(build_cache_hit_nodes_) / static_cast<float>(total);
    } else {
        build_cache_hit_rate_ = 0.0F;
    }

    auto end = std::chrono::steady_clock::now();
    auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    logger::info(
        "[pyramid_build_cache] completed in {} ms, hit_rate={:.4f}, "
        "hit={}, missed={}",
        elapsed_ms,
        build_cache_hit_rate_,
        build_cache_hit_nodes_,
        build_cache_missed_nodes_);

    // Imported-cache eligibility rejects repeated labels, so this matches the normal Build result
    // for the same valid dataset: no failed ids.
    optimized_build.Commit();
    return {};
}

std::string
Pyramid::AnalyzeIndexBySearch(const SearchRequest& request) {
    CHECK_ARGUMENT(request.mode_ == SearchMode::KNN_SEARCH,
                   "Pyramid AnalyzeIndexBySearch only supports KNN search");
    const bool is_supported_search =
        not request.enable_attribute_filter_ && not request.enable_iterator_search_;
    CHECK_ARGUMENT(is_supported_search,
                   "Pyramid AnalyzeIndexBySearch does not support "
                   "attribute or iterator search");
    CHECK_ARGUMENT(request.topk_ > 0,
                   fmt::format("topk({}) must be greater than 0", request.topk_));
    CHECK_ARGUMENT(request.topk_ <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                   fmt::format("topk({}) exceeds the supported maximum", request.topk_));
    CHECK_ARGUMENT(request.query_ != nullptr, "analysis query cannot be null");
    if (base_codes_->TotalCount() == 0) {
        JsonType stats;
        PyramidAnalyzer::ReportUnsupportedOptions(stats, request.params_str_);
        stats["_analysis"]["skipped"]["search"].SetString("index is empty");
        AddAnalysisMetadata(stats,
                            GetName(),
                            "search",
                            "not_applicable",
                            request.query_->GetNumElements(),
                            request.topk_);
        return stats.Dump(4);
    }
    AnalyzerParam analyzer_param(allocator_);
    analyzer_param.topk = request.topk_;
    auto analyzer = CreateAnalyzer(analyzer_param);
    auto stats = analyzer->AnalyzeIndexBySearch(request);
    AddAnalysisMetadata(
        stats, GetName(), "search", "complete", request.query_->GetNumElements(), request.topk_);
    return stats.Dump(4);
}

}  // namespace vsag
