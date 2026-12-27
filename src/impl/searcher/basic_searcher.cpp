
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

#include "basic_searcher.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>

#include "basic_searcher_traversal.h"
#include "datacell/flatten_interface.h"
#include "impl/filter/iterator_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/query_computer_pool.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/searcher/distance_early_stop.h"
#include "impl/searcher/searcher_utils.h"
#include "utils/filter_search_skip_strategy.h"
#include "vsag/allocator.h"

namespace vsag {

BasicSearcher::BasicSearcher(const IndexCommonParam& common_param, MutexArrayPtr mutex_array)
    : allocator_(common_param.allocator_.get()), mutex_array_(std::move(mutex_array)) {
}

BasicSearcher::BasicSearcher(Allocator* allocator, MutexArrayPtr mutex_array)
    : allocator_(allocator), mutex_array_(std::move(mutex_array)) {
}

DistHeapPtr
BasicSearcher::Search(const GraphInterfacePtr& graph,
                      const FlattenInterfacePtr& flatten,
                      const VisitedListPtr& vl,
                      const void* query,
                      const InnerSearchParam& inner_search_param,
                      const LabelTablePtr& label_table,
                      QueryContext* ctx,
                      DistanceRecordVector* rabitq_lower_bound_candidates) const {
    if (inner_search_param.search_mode == KNN_SEARCH) {
        return this->search_impl<KNN_SEARCH>(graph,
                                             flatten,
                                             vl,
                                             query,
                                             inner_search_param,
                                             label_table,
                                             ctx,
                                             rabitq_lower_bound_candidates,
                                             nullptr);
    }
    return this->search_impl<RANGE_SEARCH>(graph,
                                           flatten,
                                           vl,
                                           query,
                                           inner_search_param,
                                           label_table,
                                           ctx,
                                           rabitq_lower_bound_candidates,
                                           nullptr);
}

DistHeapPtr
BasicSearcher::SearchWithPresetComputer(const GraphInterfacePtr& graph,
                                        const FlattenInterfacePtr& flatten,
                                        const VisitedListPtr& vl,
                                        const void* query,
                                        const InnerSearchParam& inner_search_param,
                                        const LabelTablePtr& label_table,
                                        QueryContext* ctx,
                                        DistanceRecordVector* rabitq_lower_bound_candidates,
                                        const ComputerInterfacePtr& preset_computer) const {
    if (inner_search_param.search_mode == KNN_SEARCH) {
        return this->search_impl<KNN_SEARCH>(graph,
                                             flatten,
                                             vl,
                                             query,
                                             inner_search_param,
                                             label_table,
                                             ctx,
                                             rabitq_lower_bound_candidates,
                                             preset_computer);
    }
    return this->search_impl<RANGE_SEARCH>(graph,
                                           flatten,
                                           vl,
                                           query,
                                           inner_search_param,
                                           label_table,
                                           ctx,
                                           rabitq_lower_bound_candidates,
                                           preset_computer);
}

DistHeapPtr
BasicSearcher::Search(const GraphInterfacePtr& graph,
                      const FlattenInterfacePtr& flatten,
                      const VisitedListPtr& vl,
                      const void* query,
                      const InnerSearchParam& inner_search_param,
                      IteratorFilterContext* iter_ctx,
                      QueryContext* ctx,
                      DistanceRecordVector* rabitq_lower_bound_candidates) const {
    return this->search_impl<KNN_SEARCH>(graph,
                                         flatten,
                                         vl,
                                         query,
                                         inner_search_param,
                                         iter_ctx,
                                         ctx,
                                         rabitq_lower_bound_candidates);
}

DistHeapPtr
BasicSearcher::Search(const GraphInterfacePtr& graph,
                      const DistanceProviderForGraph& distance_provider,
                      const VisitedListPtr& vl,
                      const InnerSearchParam& inner_search_param,
                      Filter* attr_filter,
                      QueryContext* ctx) const {
    if (inner_search_param.search_mode == InnerSearchMode::RANGE_SEARCH) {
        return this->search_impl<InnerSearchMode::RANGE_SEARCH>(
            graph, distance_provider, vl, inner_search_param, attr_filter, ctx);
    }
    return this->search_impl<InnerSearchMode::KNN_SEARCH>(
        graph, distance_provider, vl, inner_search_param, attr_filter, ctx);
}

template <InnerSearchMode mode>
DistHeapPtr
BasicSearcher::search_impl(const GraphInterfacePtr& graph,
                           const DistanceProviderForGraph& distance_provider,
                           const VisitedListPtr& vl,
                           const InnerSearchParam& inner_search_param,
                           Filter* attr_filter,
                           QueryContext* ctx) const {
    Allocator* alloc = select_query_allocator(ctx, allocator_);
    auto top_candidates = std::make_shared<StandardHeap<true, false>>(alloc, -1);
    StandardHeap<true, false> candidate_set_storage(alloc, -1);
    auto* candidate_set = &candidate_set_storage;
    if (not graph or not vl) {
        return top_candidates;
    }
    const auto check_func = [&distance_provider, &inner_search_param, attr_filter](InnerIdType id) {
        const auto original_id = distance_provider.OriginalId(id);
        return distance_provider.IsValid(id) &&
               (inner_search_param.is_inner_id_allowed == nullptr ||
                inner_search_param.is_inner_id_allowed->CheckValid(original_id)) &&
               (attr_filter == nullptr || attr_filter->CheckValid(id));
    };
    const auto ep = inner_search_param.ep;
    const auto ef = inner_search_param.ef;
    auto* reasoning = ctx == nullptr ? nullptr : ctx->reasoning_ctx;
    float dist = distance_provider.QueryDistance(ep, ctx);
    uint32_t hops = 0;
    uint32_t dist_cmp = 1;
    if (reasoning != nullptr) {
        reasoning->RecordVisit(distance_provider.OriginalId(ep), dist, 0);  // [reasoning]
    }
    if (check_func(ep)) {
        if (is_result_distance_eligible<mode>(dist, inner_search_param)) {
            top_candidates->Push(dist, ep);
        }
    } else if (reasoning != nullptr) {
        reasoning->RecordFilterReject(distance_provider.OriginalId(ep));  // [reasoning]
    }
    if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
        if (dist > inner_search_param.radius + THRESHOLD_ERROR && not top_candidates->Empty()) {
            top_candidates->Pop();
        }
    }
    candidate_set->Push(traversal_priority(dist), ep);
    vl->Set(ep);
    auto lower_bound =
        top_candidates->Empty() ? std::numeric_limits<float>::max() : top_candidates->Top().first;
    Vector<InnerIdType> to_be_visited_id(graph->MaximumDegree(), alloc);
    Vector<InnerIdType> neighbors(graph->MaximumDegree(), alloc);
    Vector<float> line_dists(graph->MaximumDegree(), alloc);
    while (not candidate_set->Empty()) {
        ++hops;
        if (hops >= inner_search_param.hops_limit) {
            break;
        }
        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if (-candidate_set->Top().first > lower_bound && top_candidates->Size() >= ef) {
                break;
            }
        }
        const auto current_node_pair = candidate_set->Top();
        candidate_set->Pop();
        if (not candidate_set->Empty()) {
            graph->Prefetch(candidate_set->Top().second, 0);
        }
        const auto count_no_visited =
            visit(graph, vl, current_node_pair, nullptr, nullptr, to_be_visited_id, neighbors);
        distance_provider.BatchQueryDistance(
            line_dists.data(), to_be_visited_id.data(), count_no_visited, ctx);
        dist_cmp += count_no_visited;
        for (uint32_t i = 0; i < count_no_visited; ++i) {
            const auto id = to_be_visited_id[i];
            dist = line_dists[i];
            if (not distance_provider.IsValid(id)) {
                continue;
            }
            if (reasoning != nullptr) {
                reasoning->RecordVisit(
                    distance_provider.OriginalId(id), dist, hops);  // [reasoning]
            }
            if (not is_finite_distance(dist)) {
                candidate_set->Push(traversal_priority(dist), id);
                if (check_func(id) and
                    is_result_distance_eligible<mode>(dist, inner_search_param)) {
                    top_candidates->Push(dist, id);
                    if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
                        if (top_candidates->Size() > ef) {
                            if (reasoning != nullptr) {
                                reasoning->RecordEviction(
                                    distance_provider.OriginalId(top_candidates->Top().second),
                                    hops);
                            }
                            top_candidates->Pop();
                        }
                    } else if (dist > inner_search_param.radius) {
                        top_candidates->Pop();
                    }
                }
                if (not top_candidates->Empty()) {
                    lower_bound = top_candidates->Top().first;
                }
                continue;
            }
            if (top_candidates->Size() < ef || lower_bound > dist ||
                (mode == InnerSearchMode::RANGE_SEARCH &&
                 dist <= inner_search_param.radius + THRESHOLD_ERROR)) {
                candidate_set->Push(-dist, id);
                distance_provider.Prefetch(candidate_set->Top().second);
                if (check_func(id)) {
                    top_candidates->Push(dist, id);
                } else if (reasoning != nullptr) {
                    reasoning->RecordFilterReject(distance_provider.OriginalId(id));  // [reasoning]
                }
                if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
                    if (top_candidates->Size() > ef) {
                        if (reasoning != nullptr) {
                            reasoning->RecordEviction(
                                distance_provider.OriginalId(top_candidates->Top().second), hops);
                        }
                        top_candidates->Pop();
                    }
                }
                if (not top_candidates->Empty()) {
                    lower_bound = top_candidates->Top().first;
                }
            }
        }
    }
    if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
        while (top_candidates->Size() > inner_search_param.topk) {
            top_candidates->Pop();
        }
    } else {
        if (inner_search_param.range_search_limit_size > 0) {
            while (top_candidates->Size() > inner_search_param.range_search_limit_size) {
                top_candidates->Pop();
            }
        }
        while (not top_candidates->Empty() &&
               top_candidates->Top().first > inner_search_param.radius + THRESHOLD_ERROR) {
            top_candidates->Pop();
        }
    }
    if (ctx != nullptr && ctx->stats != nullptr) {
        ctx->stats->dist_cmp.fetch_add(dist_cmp, std::memory_order_relaxed);
        ctx->stats->hops.fetch_add(hops, std::memory_order_relaxed);
    }
    return top_candidates;
}

namespace {
// All references are borrowed for the synchronous search_impl call. Keep the lease alive
// until after the last computer reference held by the scorer has been released.
struct FlatScorer {
    const FlattenInterfacePtr& cell;
    const void* query;
    QueryContext* ctx;
    ComputerLease lease;
    ComputerInterfacePtr computer;

    FlatScorer(const FlattenInterfacePtr& flatten,
               const void* raw_query,
               QueryContext* context,
               ComputerInterfacePtr preset,
               bool custom)
        : cell(flatten), query(raw_query), ctx(context), computer(std::move(preset)) {
        if (not custom and computer == nullptr) {
            lease = AcquireQueryComputer(cell, query, ctx);
            computer = lease.computer;
        }
    }

    void
    Score(float* distances, const InnerIdType* ids, uint64_t count) const {
        cell->Query(distances, computer, ids, count, ctx);
    }

    void
    Prefetch(InnerIdType id) const {
        cell->Prefetch(id);
    }

    void
    Bounds(float* distances, float* bounds, const InnerIdType* ids, uint64_t count) const {
        cell->QueryWithDistanceLowerBound(distances, bounds, computer, ids, count, ctx);
    }

    [[nodiscard]] auto
    Matcher(InnerIdType query_id) const {
        const bool stored = query_id < cell->TotalCount();
        return [this, query_id, stored](InnerIdType id) {
            return stored ? cell->CompareVectors(query_id, id)
                          : cell->CompareRawVectorWithId(query, id);
        };
    }
};

struct FlatAccess {
    const FlattenInterfacePtr& cell;
    const void* query;
    QueryContext* ctx;
    const ComputerInterfacePtr& preset;

    [[nodiscard]] bool
    IsValid() const {
        return cell != nullptr;
    }

    [[nodiscard]] FlatScorer
    Prepare(bool custom) const {
        return {cell, query, ctx, preset, custom};
    }
};
}  // namespace

template <InnerSearchMode mode>
DistHeapPtr
BasicSearcher::search_impl(const GraphInterfacePtr& graph,
                           const FlattenInterfacePtr& flatten,
                           const VisitedListPtr& vl,
                           const void* query,
                           const InnerSearchParam& inner_search_param,
                           IteratorFilterContext* iter_ctx,
                           QueryContext* ctx,
                           DistanceRecordVector* rabitq_lower_bound_candidates) const {
    static_assert(mode == KNN_SEARCH);
    return BasicTraversal::SearchPage(*this,
                                      graph,
                                      vl,
                                      inner_search_param,
                                      *iter_ctx,
                                      ctx,
                                      rabitq_lower_bound_candidates,
                                      FlatAccess{flatten, query, ctx, nullptr});
}

template <InnerSearchMode mode>
DistHeapPtr
BasicSearcher::search_impl(const GraphInterfacePtr& graph,
                           const FlattenInterfacePtr& flatten,
                           const VisitedListPtr& vl,
                           const void* query,
                           const InnerSearchParam& inner_search_param,
                           const LabelTablePtr& label_table,
                           QueryContext* ctx,
                           DistanceRecordVector* rabitq_lower_bound_candidates,
                           const ComputerInterfacePtr& preset_computer) const {
    return BasicTraversal::Search<mode>(*this,
                                        graph,
                                        vl,
                                        inner_search_param,
                                        label_table,
                                        ctx,
                                        rabitq_lower_bound_candidates,
                                        FlatAccess{flatten, query, ctx, preset_computer});
}

bool
BasicSearcher::SetRuntimeParameters(const UnorderedMap<std::string, float>& new_params) {
    bool ret = false;
    auto iter = new_params.find(PREFETCH_STRIDE_VISIT);
    if (iter != new_params.end()) {
        prefetch_stride_visit_ = static_cast<uint32_t>(iter->second);
        ret = true;
    }

    ret |= this->mock_flatten_->SetRuntimeParameters(new_params);
    return ret;
}

void
BasicSearcher::SetMockParameters(const GraphInterfacePtr& graph,
                                 const FlattenInterfacePtr& flatten,
                                 const std::shared_ptr<VisitedListPool>& vl_pool,
                                 const InnerSearchParam& inner_search_param,
                                 const uint64_t dim,
                                 const uint32_t n_trials) {
    mock_graph_ = graph;
    mock_flatten_ = flatten;
    mock_vl_pool_ = vl_pool;
    mock_inner_search_param_ = inner_search_param;
    mock_dim_ = dim;
    mock_n_trials_ = n_trials;
}

double
BasicSearcher::MockRun(SearchStatistics& stats) const {
    uint64_t n_trials = std::min(mock_n_trials_, mock_flatten_->TotalCount());

    double time_cost = 0;
    for (uint32_t i = 0; i < n_trials; ++i) {
        // init param
        Vector<uint8_t> codes(mock_flatten_->code_size_, allocator_);
        mock_flatten_->GetCodesById(i, codes.data());

        Vector<float> raw_data(mock_dim_, allocator_);
        mock_flatten_->Decode(codes.data(), raw_data.data());
        auto vl = mock_vl_pool_->TakeOne();

        // mock run
        auto st = std::chrono::high_resolution_clock::now();
        Search(mock_graph_,
               mock_flatten_,
               vl,
               raw_data.data(),
               mock_inner_search_param_,
               (LabelTablePtr) nullptr,
               nullptr);
        auto ed = std::chrono::high_resolution_clock::now();
        time_cost += std::chrono::duration<double>(ed - st).count();

        mock_vl_pool_->ReturnOne(vl);
    }
    return time_cost;
}

void
BasicSearcher::SetMutexArray(MutexArrayPtr new_mutex_array) {
    mutex_array_.reset();
    mutex_array_ = std::move(new_mutex_array);
}

}  // namespace vsag
