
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

#include <algorithm>
#include <atomic>
#include <limits>
#include <optional>

#include "basic_searcher_frontier.h"
#include "distance_early_stop.h"
#include "impl/filter/iterator_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/reasoning/reasoning_context.h"
#include "searcher_utils.h"
#include "utils/filter_search_skip_strategy.h"

namespace vsag {
namespace basic_search_detail {
inline void
score_custom(const InnerSearchParam& inner_search_param,
             const LabelTablePtr& label_table,
             QueryContext* ctx,
             Vector<int64_t>& custom_labels,
             const InnerIdType* ids,
             uint64_t count,
             float* scores) {
    CHECK_ARGUMENT(label_table != nullptr, "custom distance requires a label table");
    CHECK_ARGUMENT(inner_search_param.distance_batch_size > 0,
                   "distance_batch_size must be greater than 0");
    for (uint64_t offset = 0; offset < count; offset += inner_search_param.distance_batch_size) {
        const uint64_t batch_count =
            std::min(inner_search_param.distance_batch_size, count - offset);
        for (uint64_t i = 0; i < batch_count; ++i) {
            custom_labels[i] = label_table->GetLabelById(ids[offset + i]);
        }
        inner_search_param.distance_batch_func(custom_labels.data(), batch_count, scores + offset);
        if (ctx != nullptr and ctx->stats != nullptr) {
            ctx->stats->AddDistance(
                ctx->distance_phase, DistanceEvaluationBackend::UNKNOWN, batch_count);
        }
        for (uint64_t i = 0; i < batch_count; ++i) {
            CHECK_ARGUMENT(is_finite_distance(scores[offset + i]),
                           "distance callback must return finite scores");
        }
    }
}

template <InnerSearchMode mode, typename Scorer>
inline void
finalize(const InnerSearchParam& inner_search_param,
         const Scorer& scorer,
         bool use_custom_distance,
         StandardHeap<true, false>* top_candidates) {
    graph_search_detail::trim_results<mode>(inner_search_param, top_candidates);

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
            auto matches_query = scorer.Matcher(inner_search_param.duplicate_query_id);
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
}
}  // namespace basic_search_detail

// Internal implementation shared by the production search and scoring-independent tests.
// Prepare only after early exits; its result owns any resources needed through duplicate checks.
struct BasicTraversal {
    template <InnerSearchMode mode, typename Access>
    static DistHeapPtr
    Search(const BasicSearcher& searcher,
           const GraphInterfacePtr& graph,
           const VisitedListPtr& vl,
           const InnerSearchParam& inner_search_param,
           const LabelTablePtr& label_table,
           QueryContext* ctx,
           DistanceRecordVector* rabitq_lower_bound_candidates,
           const Access& access);

    template <InnerSearchMode mode, typename Node>
    static uint32_t
    Expand(const BasicSearcher& searcher,
           const GraphInterfacePtr& graph,
           const VisitedListPtr& vl,
           const Node& current,
           const InnerSearchParam& params,
           FilterSearchSkipStrategy* skip,
           graph_search_detail::SearchWorkspace::Buffers& buffers) {
        return searcher.visit(
            graph,
            vl,
            current,
            params.is_inner_id_allowed,
            skip,
            buffers.visit_ids,
            buffers.neighbors,
            mode == KNN_SEARCH and params.min_results > 0 ? &buffers.deferred_ids : nullptr);
    }

    template <typename Access>
    static DistHeapPtr
    SearchPage(const BasicSearcher& searcher,
               const GraphInterfacePtr& graph,
               const VisitedListPtr& vl,
               const InnerSearchParam& inner_search_param,
               IteratorFilterContext& page,
               QueryContext* ctx,
               DistanceRecordVector* rabitq_lower_bound_candidates,
               const Access& access) {
        Allocator* alloc = select_query_allocator(ctx, searcher.allocator_);

        auto top_candidates = std::make_shared<StandardHeap<true, false>>(alloc, -1);
        graph_search_detail::SearchWorkspace workspace(alloc);
        auto* candidate_set = &workspace.candidates;

        if (not graph or not access.IsValid()) {
            return top_candidates;
        }
        auto scorer = access.Prepare(false);
        auto is_id_allowed = inner_search_param.is_inner_id_allowed;
        auto ep = inner_search_param.ep;
        auto ef = inner_search_param.ef;
        auto* reasoning = ctx == nullptr ? nullptr : ctx->reasoning_ctx;

        float dist = 0.0F;
        auto lower_bound = std::numeric_limits<float>::max();

        auto buffers = workspace.MakeBuffers(graph->MaximumDegree(), false, false, 0);
        auto skip_strategy = create_filter_search_skip_strategy(
            inner_search_param.skip_strategy_type,
            inner_search_param.is_inner_id_allowed != nullptr
                ? inner_search_param.is_inner_id_allowed->ValidRatio()
                : 1.0F,
            inner_search_param.skip_ratio);
        if (rabitq_lower_bound_candidates != nullptr) {
            rabitq_lower_bound_candidates->clear();
        }

        auto discard = [&]() {
            const auto evicted = top_candidates->Top();
            if (page.CheckPoint(evicted.second)) {
                page.AddDiscardNode(evicted.first, evicted.second);
            }
            top_candidates->Pop();
        };
        // Resume with ordinary scores, even when new neighbors use one-bit bounds.
        if (!page.IsFirstUsed()) {
            if (page.Empty()) {
                return top_candidates;
            }
            while (!page.Empty()) {
                uint32_t cur_inner_id = page.GetTopID();
                float cur_dist = page.GetTopDist();
                vl->Set(cur_inner_id);
                if (page.CheckPoint(cur_inner_id)) {
                    scorer.Score(&cur_dist, &cur_inner_id, 1);
                    // Sign convention: top_candidates stores positive distances (nearest = smallest);
                    // candidate_set is a max-heap, so distances are negated (nearest = largest, popped first).
                    if (is_result_distance_eligible<KNN_SEARCH>(cur_dist, inner_search_param)) {
                        top_candidates->Push(cur_dist, cur_inner_id);
                    }
                    candidate_set->Push(traversal_priority(cur_dist), cur_inner_id);
                }
                page.PopDiscard();
            }
            while (top_candidates->Size() > ef) {
                discard();
            }
            if (not top_candidates->Empty()) {
                lower_bound = top_candidates->Top().first;
            }
        } else {
            if (inner_search_param.enable_rabitq_one_bit_search) {
                scorer.Bounds(&dist, nullptr, &ep, 1);
            } else {
                scorer.Score(&dist, &ep, 1);
            }
            if (not is_id_allowed || is_id_allowed->CheckValid(ep)) {
                if (is_result_distance_eligible<KNN_SEARCH>(dist, inner_search_param)) {
                    top_candidates->Push(dist, ep);
                    lower_bound = top_candidates->Top().first;
                }
            }
            candidate_set->Push(traversal_priority(dist), ep);
            vl->Set(ep);
        }

        auto stop = [&](uint32_t hop, float distance) {
            if (hop >= inner_search_param.hops_limit) {
                return true;
            }
            if (distance > lower_bound and top_candidates->Size() >= ef) {
                if (reasoning != nullptr) {
                    reasoning->SetTermination(
                        ReasoningTermination::kLowerBoundReached);  // [reasoning]
                }
                return true;
            }
            return false;
        };
        auto expand = [&](const auto& current) {
            return Expand<KNN_SEARCH>(
                searcher, graph, vl, current, inner_search_param, skip_strategy.get(), buffers);
        };
        auto score_ids = [&](const InnerIdType* ids, uint64_t count, float* scores) {
            scorer.Score(scores, ids, count);
        };
        auto consume = [&](InnerIdType cur_id, float distance, uint32_t i, bool collect) {
            if (not is_finite_distance(distance)) {
                if (is_result_distance_eligible<KNN_SEARCH>(distance, inner_search_param) and
                    (not is_id_allowed || is_id_allowed->CheckValid(cur_id))) {
                    top_candidates->Push(distance, cur_id);
                    if (top_candidates->Size() > ef) {
                        discard();
                    }
                }
                if (page.CheckPoint(cur_id)) {
                    candidate_set->Push(traversal_priority(distance), cur_id);
                    scorer.Prefetch(cur_id);
                }
                if (not top_candidates->Empty()) {
                    lower_bound = top_candidates->Top().first;
                }
                return;
            }
            const bool id_allowed = not is_id_allowed || is_id_allowed->CheckValid(cur_id);
            if (collect and buffers.lower_bounds[i] < lower_bound and id_allowed and
                page.CheckPoint(cur_id)) {
                rabitq_lower_bound_candidates->emplace_back(buffers.lower_bounds[i], cur_id);
            }
            if (graph_search_detail::admit<KNN_SEARCH>(
                    distance, lower_bound, top_candidates->Size(), inner_search_param)) {
                if (!page.CheckPoint(cur_id)) {
                    return;
                }
                candidate_set->Push(-distance, cur_id);
                scorer.Prefetch(candidate_set->Top().second);
                if (id_allowed) {
                    top_candidates->Push(distance, cur_id);
                }

                if (top_candidates->Size() > ef) {
                    discard();
                }
                if (not top_candidates->Empty()) {
                    lower_bound = top_candidates->Top().first;
                }
            }
        };
        graph_search_detail::TraversalState state{graph,
                                                  inner_search_param,
                                                  workspace,
                                                  buffers,
                                                  *top_candidates,
                                                  rabitq_lower_bound_candidates,
                                                  false};
        graph_search_detail::traverse<KNN_SEARCH>(state, scorer, score_ids, stop, expand, consume);
        while (top_candidates->Size() > inner_search_param.topk) {
            discard();
        }
        return top_candidates;
    }
};

template <InnerSearchMode mode, typename Access>
inline __attribute__((always_inline)) DistHeapPtr
BasicTraversal::Search(const BasicSearcher& searcher,
                       const GraphInterfacePtr& graph,
                       const VisitedListPtr& vl,
                       const InnerSearchParam& inner_search_param,
                       const LabelTablePtr& label_table,
                       QueryContext* ctx,
                       DistanceRecordVector* rabitq_lower_bound_candidates,
                       const Access& access) {
    Allocator* alloc = select_query_allocator(ctx, searcher.allocator_);

    auto top_candidates = std::make_shared<StandardHeap<true, false>>(alloc, -1);
    graph_search_detail::SearchWorkspace workspace(alloc);
    auto* candidate_set = &workspace.candidates;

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
    if (not graph or (not access.IsValid() and not use_custom_distance)) {
        return top_candidates;
    }

    auto scorer = access.Prepare(use_custom_distance);
    auto is_id_allowed = inner_search_param.is_inner_id_allowed;
    auto ep = inner_search_param.ep;
    auto ef = inner_search_param.ef;

    auto lower_bound = std::numeric_limits<float>::max();

    const bool pathseer = mode == KNN_SEARCH and inner_search_param.use_pathseer;
    // Only prefiltering and distance termination use the cardinality cap. The
    // two-hop burst, heap capacity and candidate admission still use the original ef.
    // HGraph sets ef >= k. Until min(k, eligible_count) matches are in the heap, PathSeer
    // queues every unvisited one-hop neighbor, including bridges rejected by the filter.
    const auto full_at = pathseer ? std::min(ef, inner_search_param.pathseer_valid_count) : ef;
    auto buffers = workspace.MakeBuffers(graph->MaximumDegree(),
                                         pathseer,
                                         use_custom_distance,
                                         inner_search_param.distance_batch_size);
    graph_search_detail::TraversalState state{graph,
                                              inner_search_param,
                                              workspace,
                                              buffers,
                                              *top_candidates,
                                              rabitq_lower_bound_candidates,
                                              use_custom_distance};
    auto& hops = state.hops;
    auto& dist_cmp = state.dist_cmp;
    auto& to_be_visited_id = buffers.visit_ids;
    auto& neighbors = buffers.neighbors;
    auto& second_neighbors = buffers.second_neighbors;

    auto& lower_bound_dists = buffers.lower_bounds;
    auto& custom_labels = buffers.custom_labels;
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
            scorer.Score(scores, ids, count);
            return;
        }
        basic_search_detail::score_custom(
            inner_search_param, label_table, ctx, custom_labels, ids, count, scores);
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

    auto seed = [&]() {
        float dist = 0.0F;
        if (use_custom_distance) {
            score_ids(&ep, 1, &dist);
        } else if (inner_search_param.enable_rabitq_one_bit_search) {
            scorer.Bounds(&dist, nullptr, &ep, 1);
        } else {
            scorer.Score(&dist, &ep, 1);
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
    };
    auto stop = [&](uint32_t hop, float distance) {
        if (hop >= inner_search_param.hops_limit) {
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kHopsLimitReached);  // [reasoning]
            }
            return true;
        }
        if (reasoning != nullptr) {
            reasoning->AddSearchHop();  // [reasoning]
        }
        if (inner_search_param.time_cost != nullptr and
            inner_search_param.time_cost->CheckOvertime()) {
            if (ctx != nullptr and ctx->stats != nullptr) {
                ctx->stats->is_timeout.store(true, std::memory_order_relaxed);
            }
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kTimeout);  // [reasoning]
            }
            return true;
        }

        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if (distance > lower_bound && top_candidates->Size() >= full_at) {
                if (reasoning != nullptr) {
                    reasoning->SetTermination(
                        ReasoningTermination::kLowerBoundReached);  // [reasoning]
                }
                return true;
            }
        }
        if (early_stopper and early_stopper->ShouldStop(distance)) {
            if (ctx->stats != nullptr) {
                ctx->stats->early_stop_count.fetch_add(1, std::memory_order_relaxed);
            }
            if (reasoning != nullptr) {
                reasoning->SetTermination(ReasoningTermination::kDistanceEarlyStop);  // [reasoning]
            }
            return true;
        }
        return false;
    };
    auto expand = [&](const auto& current_node_pair) {
        if (pathseer) {
            return basic_search_detail::visit_pathseer(graph,
                                                       searcher.mutex_array_,
                                                       vl,
                                                       current_node_pair.second,
                                                       pathseer_allowed,
                                                       top_candidates->Size() >= full_at,
                                                       top_candidates->Size() < ef,
                                                       neighbors,
                                                       second_neighbors,
                                                       to_be_visited_id);
        }
        return Expand<mode>(searcher,
                            graph,
                            vl,
                            current_node_pair,
                            inner_search_param,
                            skip_strategy.get(),
                            buffers);
    };
    auto collect_nonfinite = [&](InnerIdType cur_id, float dist) {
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
    };
    auto consume =
        [&](InnerIdType cur_id, float dist, uint32_t i, bool collect_rabitq_lower_bound) {
            if (reasoning != nullptr) {
                reasoning->RecordVisit(cur_id, dist, hops);  // [reasoning]
            }
            if (use_custom_distance and inner_search_param.consider_duplicate) {
                const auto duplicate_ids = graph->GetDuplicateIds(cur_id);
                score_duplicates(duplicate_ids, hops);
            }
            if (not is_finite_distance(dist)) {
                collect_nonfinite(cur_id, dist);
                return;
            }
            if constexpr (mode == KNN_SEARCH) {
                if (collect_rabitq_lower_bound and lower_bound_dists[i] < lower_bound and
                    check_func(cur_id)) {
                    rabitq_lower_bound_candidates->emplace_back(lower_bound_dists[i], cur_id);
                }
            }
            if (graph_search_detail::admit<mode>(
                    dist, lower_bound, top_candidates->Size(), inner_search_param)) {
                candidate_set->Push(-dist, cur_id);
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
        };

    seed();
    graph_search_detail::traverse<mode>(state, scorer, score_ids, stop, expand, consume);
    basic_search_detail::finalize<mode>(
        inner_search_param, scorer, use_custom_distance, top_candidates.get());

    if (ctx != nullptr and ctx->stats != nullptr) {
        auto& stats = *ctx->stats;
        stats.dist_cmp.fetch_add(dist_cmp, std::memory_order_relaxed);
        stats.hops.fetch_add(hops, std::memory_order_relaxed);
    }

    return top_candidates;
}
}  // namespace vsag
