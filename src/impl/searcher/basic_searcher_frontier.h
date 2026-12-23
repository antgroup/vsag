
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
#include <limits>

#include "basic_searcher.h"
#include "graph_search_access.h"
#include "graph_search_frontier.h"
#include "impl/heap/standard_heap.h"
#include "searcher_utils.h"
#include "utils/filter_search_skip_strategy.h"

namespace vsag {
namespace basic_search_detail {
// Weaviate PathSeer uses the existing bottom graph. Copy each list under its own
// read lock, never retaining a node lock across another read or a user predicate.
template <typename Predicate>
inline uint32_t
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
    graph_search_detail::read_neighbors(graph, mutex_array, current, first);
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
        graph_search_detail::read_neighbors(graph, mutex_array, parent, second);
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

}  // namespace basic_search_detail

inline __attribute__((always_inline)) uint32_t
BasicSearcher::visit(const GraphInterfacePtr& graph,
                     const VisitedListPtr& vl,
                     const std::pair<float, uint64_t>& current_node_pair,
                     const FilterPtr& filter,
                     FilterSearchSkipStrategy* skip_strategy,
                     Vector<InnerIdType>& to_be_visited_id,
                     Vector<InnerIdType>& neighbors,
                     Vector<InnerIdType>* deferred_ids) const {
    return graph_search_detail::expand_neighbors(graph,
                                                 mutex_array_,
                                                 current_node_pair.second,
                                                 vl,
                                                 filter,
                                                 skip_strategy,
                                                 prefetch_stride_visit_,
                                                 to_be_visited_id,
                                                 neighbors,
                                                 deferred_ids);
}

}  // namespace vsag
