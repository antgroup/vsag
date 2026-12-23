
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

#include "graph_search_access.h"
#include "searcher_utils.h"

namespace vsag::graph_search_detail {
// All references are borrowed for one synchronous traversal, never across pages.
struct TraversalState {
    const GraphInterfacePtr& graph;
    const InnerSearchParam& params;
    graph_search_detail::SearchWorkspace& workspace;
    graph_search_detail::SearchWorkspace::Buffers& buffers;
    const StandardHeap<true, false>& results;
    DistanceRecordVector* bounds;
    bool custom;
    uint32_t hops{0};
    uint32_t dist_cmp{0};
};

// Serial and page searches use the native scorer directly. The parallel executor
// splits only neighbor batches; deferred bridges stay on the coordinator.
template <InnerSearchMode mode,
          bool parallel = false,
          typename Scorer,
          typename Score,
          typename Stop,
          typename Expand,
          typename Consume>
inline __attribute__((always_inline)) void
traverse(TraversalState& state,
         const Scorer& scorer,
         const Score& score_ids,
         const Stop& stop,
         const Expand& expand,
         const Consume& consume) {
    const auto& params = state.params;
    auto& buffers = state.buffers;
    auto* candidate_set = &state.workspace.candidates;
    auto& to_be_visited_id = buffers.visit_ids;
    auto& line_dists = buffers.distances;
    auto rescue_deferred = [&]() {
        return state.workspace.RescueDeferred<mode>(
            buffers, params, state.results, state.dist_cmp, score_ids);
    };

    while (not candidate_set->Empty() or rescue_deferred()) {
        const auto current = candidate_set->Top();
        if (stop(++state.hops, -current.first)) {
            break;
        }
        candidate_set->Pop();
        if constexpr (not parallel) {
            if (not candidate_set->Empty()) {
                state.graph->Prefetch(candidate_set->Top().second, 0);
            }
        }
        const auto count = expand(current);
        const bool one_bit = not state.custom and params.enable_rabitq_one_bit_search;
        const bool collect =
            one_bit and state.results.Size() == params.ef and state.bounds != nullptr;
        if constexpr (parallel) {
            scorer(count, one_bit, collect);
        } else if (one_bit) {
            scorer.Bounds(line_dists.data(),
                          collect ? buffers.lower_bounds.data() : nullptr,
                          to_be_visited_id.data(),
                          count);
        } else {
            score_ids(to_be_visited_id.data(), count, line_dists.data());
        }
        state.dist_cmp += count;
        for (uint32_t i = 0; i < count; ++i) {
            consume(to_be_visited_id[i], line_dists[i], i, collect);
        }
    }
}

template <InnerSearchMode mode>
inline bool
admit(float dist, float lower_bound, uint64_t size, const InnerSearchParam& params) {
    return size < params.ef or lower_bound > dist or
           (mode == RANGE_SEARCH and dist <= params.radius);
}

template <InnerSearchMode mode>
inline void
trim_results(const InnerSearchParam& inner_search_param,
             StandardHeap<true, false>* top_candidates) {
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
}
}  // namespace vsag::graph_search_detail
