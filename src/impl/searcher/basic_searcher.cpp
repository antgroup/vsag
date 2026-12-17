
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

#include "datacell/flatten_interface.h"
#include "impl/filter/iterator_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/query_computer_pool.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/searcher/distance_early_stop.h"
#include "impl/searcher/guide_distance_cache.h"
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

namespace {

inline void
read_neighbors(const GraphInterfacePtr& graph,
               const MutexArrayPtr& mutex_array,
               InnerIdType id,
               Vector<InnerIdType>& neighbors) {
    // The shared lock protects the storage behind GetNeighbors, not GetNeighbors itself: the
    // graph storages rewrite (and free) their own buffers on every update and the flat layout may
    // reallocate while growing, so a read without the lock can observe a freed or half rewritten
    // list. The neighbour list is also written payload-before-count with a release fence, which a
    // lock-free reader would need to pair with an acquire fence, but that path is not taken.
    if (mutex_array != nullptr) {
        SharedLock lock(mutex_array, id);
        graph->GetNeighbors(id, neighbors);
    } else {
        graph->GetNeighbors(id, neighbors);
    }
}

// Weaviate PathSeer uses the existing bottom graph. Copy each list under its own
// read lock, never retaining a node lock across another read or a user predicate.
template <typename Predicate>
uint32_t
visit_pathseer(const GraphInterfacePtr& graph,
               const MutexArrayPtr& mutex_array,
               const VisitedListPtr& visited,
               InnerIdType current,
               const Predicate& allowed,
               bool prefilter,
               bool expand,
               Vector<InnerIdType>& first,
               Vector<InnerIdType>& second,
               Vector<InnerIdType>& output) {
    read_neighbors(graph, mutex_array, current, first);
    const bool skip_nonmembers = prefilter and not allowed(current);
    uint32_t count = 0;
    for (const auto id : first) {
        // An unscored neighbor must remain reachable from a matching parent.
        if (visited->Get(id) or (skip_nonmembers and not allowed(id))) {
            continue;
        }
        visited->Set(id);
        output[count++] = id;
    }
    if (not expand) {
        return count;
    }

    // The budget counts raw two-hop positions, including repeats and rejects.
    uint64_t remaining = graph->MaximumDegree();
    for (const auto parent : first) {
        if (remaining == 0) {
            break;
        }
        read_neighbors(graph, mutex_array, parent, second);
        const auto limit = std::min<uint64_t>(remaining, second.size());
        remaining -= limit;
        for (uint64_t i = 0; i < limit; ++i) {
            const auto id = second[i];
            if (not visited->Get(id) and allowed(id)) {
                visited->Set(id);
                output[count++] = id;
            }
        }
    }
    return count;
}

}  // namespace

inline __attribute__((always_inline)) uint32_t
BasicSearcher::visit(const GraphInterfacePtr& graph,
                     const VisitedListPtr& vl,
                     const std::pair<float, uint64_t>& current_node_pair,
                     const FilterPtr& filter,
                     FilterSearchSkipStrategy* skip_strategy,
                     Vector<InnerIdType>& to_be_visited_id,
                     Vector<InnerIdType>& neighbors,
                     Vector<InnerIdType>* deferred_ids) const {
    uint32_t count_no_visited = 0;

    read_neighbors(graph, mutex_array_, current_node_pair.second, neighbors);

    if (not filter) {
        // Every neighbour is prefetched before the first test, so prefetch_stride_visit_ does not
        // apply here; it only tunes the filtered loop below.
        for (const auto id : neighbors) {
            vl->Prefetch(id);
        }
        // Branch-free compaction: visited state is data dependent and poorly predicted, so always
        // store the id and advance only for unvisited ones. Slots at or past the returned count
        // are either overwritten by later ids or never read.
        for (const auto id : neighbors) {
            to_be_visited_id[count_no_visited] = id;
            count_no_visited += static_cast<uint32_t>(not vl->TestAndSet(id));
        }
        return count_no_visited;
    }

    for (uint32_t i = 0; i < neighbors.size(); i++) {
        if (i + prefetch_stride_visit_ < neighbors.size()) {
            vl->Prefetch(neighbors[i + prefetch_stride_visit_]);
        }
        if (not vl->Get(neighbors[i])) {
            vl->Set(neighbors[i]);
            if (not filter || count_no_visited == 0 || skip_strategy == nullptr ||
                skip_strategy->ShouldVisit() || filter->CheckValid(neighbors[i])) {
                to_be_visited_id[count_no_visited] = neighbors[i];
                count_no_visited++;
            } else if (deferred_ids != nullptr) {
                deferred_ids->push_back(neighbors[i]);
            }
        }
    }
    return count_no_visited;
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
    // set customize query alloctor
    Allocator* alloc = select_query_allocator(ctx, allocator_);

    auto top_candidates = std::make_shared<StandardHeap<true, false>>(alloc, -1);
    StandardHeap<true, false> candidate_set_storage(alloc, -1);
    auto* candidate_set = &candidate_set_storage;

    if (not graph or not flatten) {
        return top_candidates;
    }

    auto computer_lease = AcquireQueryComputer(flatten, query, ctx);
    const auto& computer = computer_lease.computer;

    auto is_id_allowed = inner_search_param.is_inner_id_allowed;
    auto ep = inner_search_param.ep;
    auto ef = inner_search_param.ef;
    auto* reasoning = ctx == nullptr ? nullptr : ctx->reasoning_ctx;

    float dist = 0.0F;
    uint64_t ids_cnt = 1;
    auto lower_bound = std::numeric_limits<float>::max();

    uint32_t hops = 0;
    uint32_t dist_cmp = 0;
    uint32_t count_no_visited = 0;
    Vector<InnerIdType> to_be_visited_id(graph->MaximumDegree(), alloc);
    Vector<InnerIdType> neighbors(graph->MaximumDegree(), alloc);
    Vector<float> line_dists(graph->MaximumDegree(), alloc);
    Vector<float> lower_bound_dists(graph->MaximumDegree(), alloc);
    auto skip_strategy = create_filter_search_skip_strategy(
        inner_search_param.skip_strategy_type,
        inner_search_param.is_inner_id_allowed != nullptr
            ? inner_search_param.is_inner_id_allowed->ValidRatio()
            : 1.0F,
        inner_search_param.skip_ratio);
    if (rabitq_lower_bound_candidates != nullptr) {
        rabitq_lower_bound_candidates->clear();
    }

    if (!iter_ctx->IsFirstUsed()) {
        if (iter_ctx->Empty()) {
            return top_candidates;
        }
        while (!iter_ctx->Empty()) {
            uint32_t cur_inner_id = iter_ctx->GetTopID();
            float cur_dist = iter_ctx->GetTopDist();
            vl->Set(cur_inner_id);
            if (iter_ctx->CheckPoint(cur_inner_id)) {
                flatten->Query(&cur_dist, computer, &cur_inner_id, 1, ctx);
                // Sign convention: top_candidates stores positive distances (nearest = smallest);
                // candidate_set is a max-heap, so distances are negated (nearest = largest, popped first).
                if (is_result_distance_eligible<mode>(cur_dist, inner_search_param)) {
                    top_candidates->Push(cur_dist, cur_inner_id);
                }
                candidate_set->Push(traversal_priority(cur_dist), cur_inner_id);
                if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
                    if (cur_dist > inner_search_param.radius and not top_candidates->Empty()) {
                        top_candidates->Pop();
                    }
                }
            }
            iter_ctx->PopDiscard();
        }
        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            while (top_candidates->Size() > ef) {
                auto cur_node_pair = top_candidates->Top();
                if (iter_ctx->CheckPoint(cur_node_pair.second)) {
                    iter_ctx->AddDiscardNode(cur_node_pair.first, cur_node_pair.second);
                }
                top_candidates->Pop();
            }
        }
        if (not top_candidates->Empty()) {
            lower_bound = top_candidates->Top().first;
        }
    } else {
        if (inner_search_param.enable_rabitq_one_bit_search) {
            flatten->QueryWithDistanceLowerBound(&dist, nullptr, computer, &ep, 1, ctx);
        } else {
            flatten->Query(&dist, computer, &ep, 1, ctx);
        }
        if (not is_id_allowed || is_id_allowed->CheckValid(ep)) {
            if (is_result_distance_eligible<mode>(dist, inner_search_param)) {
                top_candidates->Push(dist, ep);
                lower_bound = top_candidates->Top().first;
            }
        }
        candidate_set->Push(traversal_priority(dist), ep);
        vl->Set(ep);
    }

    // Neighbors rejected by the filter are deferred rather than dropped: when the queue runs dry
    // before enough results are found, they are expanded as bridges toward the eligible region.
    Vector<InnerIdType> deferred_ids(alloc);
    uint64_t deferred_pos = 0;
    auto rescue_deferred = [&]() {
        if constexpr (mode != InnerSearchMode::KNN_SEARCH) {
            return false;
        } else {
            if (top_candidates->Size() >= inner_search_param.min_results ||
                deferred_pos >= deferred_ids.size()) {
                return false;
            }
            auto count = static_cast<uint32_t>(
                std::min<uint64_t>(deferred_ids.size() - deferred_pos, to_be_visited_id.size()));
            for (uint32_t i = 0; i < count; ++i) {
                to_be_visited_id[i] = deferred_ids[deferred_pos + i];
            }
            deferred_pos += count;
            flatten->Query(line_dists.data(), computer, to_be_visited_id.data(), count, ctx);
            dist_cmp += count;
            for (uint32_t i = 0; i < count; ++i) {
                candidate_set->Push(traversal_priority(line_dists[i]), to_be_visited_id[i]);
            }
            return true;
        }
    };

    while (true) {
        if (candidate_set->Empty() and not rescue_deferred()) {
            break;
        }
        hops++;
        if (hops >= inner_search_param.hops_limit) {
            break;
        }
        auto current_node_pair = candidate_set->Top();

        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if ((-current_node_pair.first) > lower_bound && top_candidates->Size() >= ef) {
                if (reasoning != nullptr) {
                    reasoning->SetTermination(
                        ReasoningTermination::kLowerBoundReached);  // [reasoning]
                }
                break;
            }
        }
        candidate_set->Pop();

        if (not candidate_set->Empty()) {
            graph->Prefetch(candidate_set->Top().second, 0);
        }

        count_no_visited = visit(
            graph,
            vl,
            current_node_pair,
            inner_search_param.is_inner_id_allowed,
            skip_strategy.get(),
            to_be_visited_id,
            neighbors,
            mode == KNN_SEARCH and inner_search_param.min_results > 0 ? &deferred_ids : nullptr);

        dist_cmp += count_no_visited;

        bool collect_rabitq_lower_bound = false;
        if (inner_search_param.enable_rabitq_one_bit_search and top_candidates->Size() == ef and
            rabitq_lower_bound_candidates != nullptr) {
            collect_rabitq_lower_bound = true;
            flatten->QueryWithDistanceLowerBound(line_dists.data(),
                                                 lower_bound_dists.data(),
                                                 computer,
                                                 to_be_visited_id.data(),
                                                 count_no_visited,
                                                 ctx);
        } else if (inner_search_param.enable_rabitq_one_bit_search) {
            flatten->QueryWithDistanceLowerBound(line_dists.data(),
                                                 nullptr,
                                                 computer,
                                                 to_be_visited_id.data(),
                                                 count_no_visited,
                                                 ctx);
        } else {
            flatten->Query(
                line_dists.data(), computer, to_be_visited_id.data(), count_no_visited, ctx);
        }
        for (uint32_t i = 0; i < count_no_visited; i++) {
            dist = line_dists[i];
            const auto cur_id = to_be_visited_id[i];
            if (not is_finite_distance(dist)) {
                if (is_result_distance_eligible<mode>(dist, inner_search_param) and
                    (not is_id_allowed || is_id_allowed->CheckValid(cur_id))) {
                    top_candidates->Push(dist, cur_id);
                    if constexpr (mode == KNN_SEARCH) {
                        if (top_candidates->Size() > ef) {
                            const auto evicted = top_candidates->Top();
                            if (iter_ctx->CheckPoint(evicted.second)) {
                                iter_ctx->AddDiscardNode(evicted.first, evicted.second);
                            }
                            top_candidates->Pop();
                        }
                    } else if (dist > inner_search_param.radius) {
                        top_candidates->Pop();
                    }
                }
                if (iter_ctx->CheckPoint(cur_id)) {
                    candidate_set->Push(traversal_priority(dist), cur_id);
                    flatten->Prefetch(cur_id);
                }
                if (not top_candidates->Empty()) {
                    lower_bound = top_candidates->Top().first;
                }
                continue;
            }
            const bool id_allowed = not is_id_allowed || is_id_allowed->CheckValid(cur_id);
            if constexpr (mode == KNN_SEARCH) {
                if (collect_rabitq_lower_bound and lower_bound_dists[i] < lower_bound and
                    id_allowed and iter_ctx->CheckPoint(cur_id)) {
                    rabitq_lower_bound_candidates->emplace_back(lower_bound_dists[i], cur_id);
                }
            }
            if (top_candidates->Size() < ef || lower_bound > dist ||
                (mode == RANGE_SEARCH && dist <= inner_search_param.radius)) {
                if (!iter_ctx->CheckPoint(cur_id)) {
                    continue;
                }
                candidate_set->Push(-dist, cur_id);
                flatten->Prefetch(candidate_set->Top().second);
                if (id_allowed) {
                    top_candidates->Push(dist, cur_id);
                }

                if constexpr (mode == KNN_SEARCH) {
                    if (top_candidates->Size() > ef) {
                        if (iter_ctx->CheckPoint(top_candidates->Top().second)) {
                            auto cur_node_pair = top_candidates->Top();
                            iter_ctx->AddDiscardNode(cur_node_pair.first, cur_node_pair.second);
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

    if constexpr (mode == KNN_SEARCH) {
        while (top_candidates->Size() > inner_search_param.topk) {
            auto cur_node_pair = top_candidates->Top();
            if (iter_ctx->CheckPoint(cur_node_pair.second)) {
                iter_ctx->AddDiscardNode(cur_node_pair.first, cur_node_pair.second);
            }
            top_candidates->Pop();
        }
    }

    return top_candidates;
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
    // set customize query alloctor
    Allocator* alloc = select_query_allocator(ctx, allocator_);

    auto top_candidates = std::make_shared<StandardHeap<true, false>>(alloc, -1);
    StandardHeap<true, false> candidate_set_storage(alloc, -1);
    auto* candidate_set = &candidate_set_storage;

    if (mode == KNN_SEARCH and inner_search_param.use_pathseer and
        inner_search_param.pathseer_valid_count == 0) {
        return top_candidates;
    }

    // Without an alpha from the caller the traversal is the plain fixed-ef search.
    std::optional<DistanceEarlyStop> early_stopper;
    if (ctx != nullptr and ctx->distance_early_stop_alpha > 0.0F) {
        if (ctx->stats != nullptr) {
            ctx->stats->early_stop_armed.store(true, std::memory_order_relaxed);
        }
        early_stopper.emplace(
            alloc, inner_search_param.rerank_topk, ctx->distance_early_stop_alpha);
    }

    const bool use_custom_distance = inner_search_param.distance_batch_func != nullptr;
    if (not graph or (not flatten and not use_custom_distance)) {
        return top_candidates;
    }

    // UHG validates that its forward vectors match this guide before enabling capture.
    auto* guide_distances =
        (use_custom_distance || preset_computer || inner_search_param.enable_rabitq_one_bit_search)
            ? nullptr
            : GuideDistanceCache::Capture::For(flatten.get(), query);
    const auto& scoring_cell =
        guide_distances && guide_distances->Forward() ? *guide_distances->Forward() : flatten;
    ComputerLease computer_lease;
    ComputerInterfacePtr computer = preset_computer;
    if (not use_custom_distance and computer == nullptr) {
        computer_lease = AcquireQueryComputer(scoring_cell, query, ctx);
        computer = computer_lease.computer;
    }

    auto is_id_allowed = inner_search_param.is_inner_id_allowed;
    auto ep = inner_search_param.ep;
    auto ef = inner_search_param.ef;

    float dist = 0.0F;
    auto lower_bound = std::numeric_limits<float>::max();

    uint32_t hops = 0;
    uint32_t dist_cmp = 0;
    uint32_t count_no_visited = 0;
    const bool pathseer = mode == KNN_SEARCH and inner_search_param.use_pathseer;
    // Only prefiltering and distance termination use the cardinality cap. The
    // two-hop burst, heap capacity and candidate admission still use the original ef.
    // HGraph sets ef >= k. Until min(k, eligible_count) matches are in the heap, PathSeer
    // queues every unvisited one-hop neighbor, including bridges rejected by the filter.
    const auto full_at = pathseer ? std::min(ef, inner_search_param.pathseer_valid_count) : ef;
    const uint64_t degree = graph->MaximumDegree();
    const auto capacity = pathseer ? 2 * degree : degree;
    Vector<InnerIdType> to_be_visited_id(capacity, alloc);
    Vector<InnerIdType> neighbors(degree, alloc);
    Vector<InnerIdType> second_neighbors(pathseer ? degree : 0, alloc);
    Vector<float> line_dists(capacity, alloc);
    Vector<float> lower_bound_dists(capacity, alloc);
    const uint64_t custom_batch_capacity =
        use_custom_distance
            ? std::max<uint64_t>(1,
                                 std::min<uint64_t>(inner_search_param.distance_batch_size,
                                                    graph->MaximumDegree()))
            : 0;
    Vector<int64_t> custom_labels(custom_batch_capacity, alloc);
    auto skip_strategy = pathseer ? nullptr
                                  : create_filter_search_skip_strategy(
                                        inner_search_param.skip_strategy_type,
                                        inner_search_param.is_inner_id_allowed != nullptr
                                            ? inner_search_param.is_inner_id_allowed->ValidRatio()
                                            : 1.0F,
                                        inner_search_param.skip_ratio);
    if (rabitq_lower_bound_candidates != nullptr) {
        rabitq_lower_bound_candidates->clear();
    }

    Filter* attr_ft = nullptr;
    if (not inner_search_param.executors.empty() and inner_search_param.executors[0] != nullptr) {
        inner_search_param.executors[0]->Clear();
        attr_ft = inner_search_param.executors[0]->Run();
    }

    auto check_func = [&is_id_allowed, &attr_ft](InnerIdType id) {
        return (is_id_allowed == nullptr or is_id_allowed->CheckValid(id)) and
               (attr_ft == nullptr or attr_ft->CheckValid(id));
    };
    uint64_t bitmap_size = 0;
    const auto* bitmap = pathseer and is_id_allowed != nullptr
                             ? is_id_allowed->GetValidBitmap(&bitmap_size)
                             : nullptr;
    auto pathseer_allowed = [&](InnerIdType id) {
        if (bitmap != nullptr and id < bitmap_size) {
            return bitmap[id] != 0 and (attr_ft == nullptr or attr_ft->CheckValid(id));
        }
        return check_func(id);
    };
    auto* reasoning = ctx == nullptr ? nullptr : ctx->reasoning_ctx;

    auto score_ids = [&](const InnerIdType* ids, uint64_t count, float* scores) {
        if (not use_custom_distance) {
            scoring_cell->Query(scores, computer, ids, count, ctx);
            return;
        }
        CHECK_ARGUMENT(label_table != nullptr, "custom distance requires a label table");
        CHECK_ARGUMENT(inner_search_param.distance_batch_size > 0,
                       "distance_batch_size must be greater than 0");
        for (uint64_t offset = 0; offset < count;
             offset += inner_search_param.distance_batch_size) {
            const uint64_t batch_count =
                std::min(inner_search_param.distance_batch_size, count - offset);
            for (uint64_t i = 0; i < batch_count; ++i) {
                custom_labels[i] = label_table->GetLabelById(ids[offset + i]);
            }
            inner_search_param.distance_batch_func(
                custom_labels.data(), batch_count, scores + offset);
            if (ctx != nullptr and ctx->stats != nullptr) {
                ctx->stats->AddDistance(
                    ctx->distance_phase, DistanceEvaluationBackend::UNKNOWN, batch_count);
            }
            for (uint64_t i = 0; i < batch_count; ++i) {
                CHECK_ARGUMENT(is_finite_distance(scores[offset + i]),
                               "distance callback must return finite scores");
            }
        }
    };
    auto score_duplicates = [&](const auto& duplicate_ids, uint32_t duplicate_hops) {
        if (not use_custom_distance) {
            return;
        }

        uint64_t duplicate_count = 0;
        auto submit_duplicates = [&]() {
            if (duplicate_count == 0) {
                return;
            }
            score_ids(neighbors.data(), duplicate_count, lower_bound_dists.data());
            dist_cmp += duplicate_count;
            for (uint64_t i = 0; i < duplicate_count; ++i) {
                if (reasoning != nullptr) {
                    reasoning->RecordVisit(
                        neighbors[i], lower_bound_dists[i], duplicate_hops);  // [reasoning]
                }
                top_candidates->Push(lower_bound_dists[i], neighbors[i]);
            }
            duplicate_count = 0;
        };

        for (const auto& item : duplicate_ids) {
            if (not check_func(item)) {
                continue;
            }
            neighbors[duplicate_count++] = item;
            if (duplicate_count == neighbors.size()) {
                submit_duplicates();
            }
        }
        submit_duplicates();

        if constexpr (mode == KNN_SEARCH) {
            while (top_candidates->Size() > ef) {
                if (reasoning != nullptr) {
                    reasoning->RecordEviction(top_candidates->Top().second,
                                              duplicate_hops);  // [reasoning]
                }
                top_candidates->Pop();
            }
        }
        if (not top_candidates->Empty()) {
            lower_bound = top_candidates->Top().first;
        }
    };

    if (use_custom_distance) {
        score_ids(&ep, 1, &dist);
    } else if (inner_search_param.enable_rabitq_one_bit_search) {
        flatten->QueryWithDistanceLowerBound(&dist, nullptr, computer, &ep, 1, ctx);
    } else {
        scoring_cell->Query(&dist, computer, &ep, 1, ctx);
    }
    ++dist_cmp;
    if (check_func(ep) and is_result_distance_eligible<mode>(dist, inner_search_param)) {
        top_candidates->Push(dist, ep);
        if (early_stopper) {
            early_stopper->Record(dist);
        }
    }
    // The entry point is marked visited before its neighbours are expanded, so its own duplicate
    // labels are never reached by the traversal loop. Expand them here whether the seed distance is
    // finite or not.
    if (inner_search_param.consider_duplicate and not use_custom_distance and
        is_result_distance_eligible<mode>(dist, inner_search_param)) {
        for (const auto duplicate_id : graph->GetDuplicateIds(ep)) {
            if (check_func(duplicate_id)) {
                top_candidates->Push(dist, duplicate_id);
                if (early_stopper) {
                    early_stopper->Record(dist);
                }
            }
        }
        if constexpr (mode == KNN_SEARCH) {
            while (top_candidates->Size() > ef) {
                top_candidates->Pop();
            }
        }
    }
    if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
        while (dist > inner_search_param.radius and not top_candidates->Empty()) {
            top_candidates->Pop();
        }
    }
    if (not top_candidates->Empty()) {
        lower_bound = top_candidates->Top().first;
    }
    if (use_custom_distance and inner_search_param.consider_duplicate) {
        const auto duplicate_ids = graph->GetDuplicateIds(ep);
        score_duplicates(duplicate_ids, hops);
    }
    candidate_set->Push(traversal_priority(dist), ep);
    vl->Set(ep);

    // Neighbors rejected by the filter are deferred rather than dropped: when the queue runs dry
    // before enough results are found, they are expanded as bridges toward the eligible region.
    Vector<InnerIdType> deferred_ids(alloc);
    uint64_t deferred_pos = 0;
    auto rescue_deferred = [&]() {
        if constexpr (mode != InnerSearchMode::KNN_SEARCH) {
            return false;
        } else {
            if (top_candidates->Size() >= inner_search_param.min_results ||
                deferred_pos >= deferred_ids.size()) {
                return false;
            }
            auto count = static_cast<uint32_t>(
                std::min<uint64_t>(deferred_ids.size() - deferred_pos, to_be_visited_id.size()));
            for (uint32_t i = 0; i < count; ++i) {
                to_be_visited_id[i] = deferred_ids[deferred_pos + i];
            }
            deferred_pos += count;
            score_ids(to_be_visited_id.data(), count, line_dists.data());
            dist_cmp += count;
            for (uint32_t i = 0; i < count; ++i) {
                candidate_set->Push(traversal_priority(line_dists[i]), to_be_visited_id[i]);
            }
            return true;
        }
    };

    while (true) {
        if (candidate_set->Empty() and not rescue_deferred()) {
            break;
        }
        ++hops;
        if (hops >= inner_search_param.hops_limit) {
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kHopsLimitReached);  // [reasoning]
            }
            break;
        }
        if (reasoning != nullptr) {
            reasoning->AddSearchHop();  // [reasoning]
        }
        auto current_node_pair = candidate_set->Top();

        if (inner_search_param.time_cost != nullptr and
            inner_search_param.time_cost->CheckOvertime()) {
            if (ctx != nullptr and ctx->stats != nullptr) {
                ctx->stats->is_timeout.store(true, std::memory_order_relaxed);
            }
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kTimeout);  // [reasoning]
            }
            break;
        }

        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if ((-current_node_pair.first) > lower_bound && top_candidates->Size() >= full_at) {
                if (reasoning != nullptr) {
                    reasoning->SetTermination(
                        ReasoningTermination::kLowerBoundReached);  // [reasoning]
                }
                break;
            }
        }
        if (early_stopper and early_stopper->ShouldStop(-current_node_pair.first)) {
            if (ctx->stats != nullptr) {
                ctx->stats->early_stop_count.fetch_add(1, std::memory_order_relaxed);
            }
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kDistanceEarlyStop);  // [reasoning]
            }
            break;
        }
        candidate_set->Pop();

        if (not candidate_set->Empty()) {
            graph->Prefetch(candidate_set->Top().second, 0);
        }

        if (pathseer) {
            count_no_visited = visit_pathseer(graph,
                                              mutex_array_,
                                              vl,
                                              current_node_pair.second,
                                              pathseer_allowed,
                                              top_candidates->Size() >= full_at,
                                              top_candidates->Size() < ef,
                                              neighbors,
                                              second_neighbors,
                                              to_be_visited_id);
        } else {
            count_no_visited =
                visit(graph,
                      vl,
                      current_node_pair,
                      inner_search_param.is_inner_id_allowed,
                      skip_strategy.get(),
                      to_be_visited_id,
                      neighbors,
                      mode == KNN_SEARCH and inner_search_param.min_results > 0 ? &deferred_ids
                                                                                : nullptr);
        }

        bool collect_rabitq_lower_bound = false;
        if (use_custom_distance) {
            score_ids(to_be_visited_id.data(), count_no_visited, line_dists.data());
        } else if (inner_search_param.enable_rabitq_one_bit_search and
                   top_candidates->Size() == ef and rabitq_lower_bound_candidates != nullptr) {
            collect_rabitq_lower_bound = true;
            flatten->QueryWithDistanceLowerBound(line_dists.data(),
                                                 lower_bound_dists.data(),
                                                 computer,
                                                 to_be_visited_id.data(),
                                                 count_no_visited,
                                                 ctx);
        } else if (inner_search_param.enable_rabitq_one_bit_search) {
            flatten->QueryWithDistanceLowerBound(line_dists.data(),
                                                 nullptr,
                                                 computer,
                                                 to_be_visited_id.data(),
                                                 count_no_visited,
                                                 ctx);
        } else {
            scoring_cell->Query(
                line_dists.data(), computer, to_be_visited_id.data(), count_no_visited, ctx);
            if (guide_distances != nullptr) {
                guide_distances->Record(
                    to_be_visited_id.data(), count_no_visited, line_dists.data());
            }
        }
        dist_cmp += count_no_visited;

        for (uint32_t i = 0; i < count_no_visited; i++) {
            dist = line_dists[i];
            const auto cur_id = to_be_visited_id[i];
            if (reasoning != nullptr) {
                reasoning->RecordVisit(cur_id, dist, hops);  // [reasoning]
            }
            if (use_custom_distance and inner_search_param.consider_duplicate) {
                const auto duplicate_ids = graph->GetDuplicateIds(cur_id);
                score_duplicates(duplicate_ids, hops);
            }
            if (not is_finite_distance(dist)) {
                candidate_set->Push(traversal_priority(dist), cur_id);
                auto push_result = [&](InnerIdType result_id) {
                    if (not is_result_distance_eligible<mode>(dist, inner_search_param) or
                        not check_func(result_id)) {
                        return;
                    }
                    top_candidates->Push(dist, result_id);
                    if constexpr (mode == KNN_SEARCH) {
                        while (top_candidates->Size() > ef) {
                            if (reasoning != nullptr) {
                                reasoning->RecordEviction(top_candidates->Top().second,
                                                          hops);  // [reasoning]
                            }
                            top_candidates->Pop();
                        }
                    } else if (dist > inner_search_param.radius) {
                        top_candidates->Pop();
                    }
                };
                push_result(cur_id);
                if (inner_search_param.consider_duplicate and not use_custom_distance) {
                    for (const auto duplicate_id : graph->GetDuplicateIds(cur_id)) {
                        push_result(duplicate_id);
                    }
                }
                if (not top_candidates->Empty()) {
                    lower_bound = top_candidates->Top().first;
                }
                continue;
            }
            if constexpr (mode == KNN_SEARCH) {
                if (collect_rabitq_lower_bound and lower_bound_dists[i] < lower_bound and
                    check_func(cur_id)) {
                    rabitq_lower_bound_candidates->emplace_back(lower_bound_dists[i], cur_id);
                }
            }
            if (top_candidates->Size() < ef || lower_bound > dist ||
                (mode == RANGE_SEARCH && dist <= inner_search_param.radius)) {
                candidate_set->Push(-dist, cur_id);
                //                flatten->Prefetch(candidate_set->Top().second);
                if (check_func(cur_id)) {
                    top_candidates->Push(dist, cur_id);
                    if (early_stopper) {
                        early_stopper->Record(dist);
                    }
                } else if (reasoning != nullptr) {
                    reasoning->RecordFilterReject(cur_id);  // [reasoning]
                }
                if (inner_search_param.consider_duplicate and not use_custom_distance) {
                    const auto duplicate_ids = graph->GetDuplicateIds(cur_id);
                    for (const auto& item : duplicate_ids) {
                        if (check_func(item)) {
                            top_candidates->Push(dist, item);
                            if (early_stopper) {
                                early_stopper->Record(dist);
                            }
                        }
                    }
                }

                if constexpr (mode == KNN_SEARCH) {
                    if (top_candidates->Size() > ef) {
                        if (reasoning != nullptr) {
                            reasoning->RecordEviction(top_candidates->Top().second,
                                                      hops);  // [reasoning]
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

    if constexpr (mode == KNN_SEARCH) {
        while (top_candidates->Size() > inner_search_param.topk) {
            top_candidates->Pop();
        }
    } else if constexpr (mode == RANGE_SEARCH) {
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

    // set duplicate id for query vector
    if (not use_custom_distance and inner_search_param.find_duplicate and
        not top_candidates->Empty()) {
        const auto* data = top_candidates->GetData();
        auto min_distance = data[0].first;
        auto min_index = data[0].second;
        for (uint32_t i = 1; i < top_candidates->Size(); ++i) {
            if (data[i].first < min_distance) {
                min_distance = data[i].first;
                min_index = data[i].second;
            }
        }
        if (inner_search_param.duplicate_distance_threshold > 0.0F) {
            if (min_distance <= inner_search_param.duplicate_distance_threshold) {
                inner_search_param.duplicate_id = min_index;
            }
        } else {
            const bool has_stored_query =
                inner_search_param.duplicate_query_id < flatten->TotalCount();
            auto matches_query = [&](InnerIdType id) {
                return has_stored_query
                           ? flatten->CompareVectors(inner_search_param.duplicate_query_id, id)
                           : flatten->CompareRawVectorWithId(query, id);
            };
            if (matches_query(min_index)) {
                inner_search_param.duplicate_id = min_index;
            } else {
                // Quantization can rank a different code ahead of an identical one.
                for (uint32_t i = 0; i < top_candidates->Size(); ++i) {
                    if (data[i].second != min_index && matches_query(data[i].second)) {
                        inner_search_param.duplicate_id = data[i].second;
                        break;
                    }
                }
            }
        }
    }

    if (ctx != nullptr and ctx->stats != nullptr) {
        auto& stats = *ctx->stats;
        stats.dist_cmp.fetch_add(dist_cmp, std::memory_order_relaxed);
        stats.hops.fetch_add(hops, std::memory_order_relaxed);
    }

    return top_candidates;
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
