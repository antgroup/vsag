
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

#include "datacell/graph_interface.h"
#include "impl/heap/standard_heap.h"
#include "impl/inner_search_param.h"
#include "searcher_utils.h"
#include "utils/filter_search_skip_strategy.h"
#include "utils/lock_strategy.h"
#include "utils/visited_list.h"

namespace vsag::graph_search_detail {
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

inline uint32_t
expand_neighbors(const GraphInterfacePtr& graph,
                 const MutexArrayPtr& mutex_array,
                 InnerIdType current,
                 const VisitedListPtr& vl,
                 const FilterPtr& filter,
                 FilterSearchSkipStrategy* skip_strategy,
                 uint32_t prefetch_stride_visit,
                 Vector<InnerIdType>& to_be_visited_id,
                 Vector<InnerIdType>& neighbors,
                 Vector<InnerIdType>* deferred_ids) {
    uint32_t count_no_visited = 0;

    read_neighbors(graph, mutex_array, current, neighbors);

    // GetNeighbors should respect MaximumDegree(). Bound a malformed list once before
    // prefetch or visitation, not per neighbor. The distance buffers have the same limit.
    if (neighbors.size() > to_be_visited_id.size()) [[unlikely]] {
        neighbors.resize(to_be_visited_id.size());
    }
    if (not filter) {
        // Every neighbour is prefetched before the first test, so prefetch_stride_visit does not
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
        if (i + prefetch_stride_visit < neighbors.size()) {
            vl->Prefetch(neighbors[i + prefetch_stride_visit]);
        }
        if (not vl->Get(neighbors[i])) {
            vl->Set(neighbors[i]);
            if (count_no_visited == 0 || skip_strategy == nullptr || skip_strategy->ShouldVisit() ||
                filter->CheckValid(neighbors[i])) {
                to_be_visited_id[count_no_visited] = neighbors[i];
                count_no_visited++;
            } else if (deferred_ids != nullptr) {
                deferred_ids->push_back(neighbors[i]);
            }
        }
    }
    return count_no_visited;
}

// One traversal owns the frontier. The result heap outlives it and stays separate.
struct SearchWorkspace {
    explicit SearchWorkspace(Allocator* alloc) : candidates(alloc, -1), allocator(alloc) {
    }

    struct Buffers {
        Vector<InnerIdType> visit_ids;
        Vector<InnerIdType> neighbors;
        Vector<InnerIdType> second_neighbors;
        Vector<float> distances;
        Vector<float> lower_bounds;
        Vector<int64_t> custom_labels;
        Vector<InnerIdType> deferred_ids;
        uint64_t deferred_pos{0};
    };

    // Delay degree-sized allocations until after early exits and scorer preparation.
    [[nodiscard]] Buffers
    MakeBuffers(uint64_t degree, bool pathseer, bool custom_distance, uint64_t batch_size) const {
        const auto capacity = pathseer ? 2 * degree : degree;
        const auto labels =
            custom_distance ? std::max<uint64_t>(1, std::min(batch_size, degree)) : 0;
        return {Vector<InnerIdType>(capacity, allocator),
                Vector<InnerIdType>(degree, allocator),
                Vector<InnerIdType>(pathseer ? degree : 0, allocator),
                Vector<float>(capacity, allocator),
                Vector<float>(capacity, allocator),
                Vector<int64_t>(labels, allocator),
                Vector<InnerIdType>(allocator)};
    }

    // Only the coordinator rescues navigation candidates, never a scoring worker.
    template <InnerSearchMode mode, typename Score>
    bool
    RescueDeferred(Buffers& buffers,
                   const InnerSearchParam& params,
                   const StandardHeap<true, false>& results,
                   uint32_t& dist_cmp,
                   const Score& score_ids) {
        auto& deferred_ids = buffers.deferred_ids;
        auto& deferred_pos = buffers.deferred_pos;
        auto& to_be_visited_id = buffers.visit_ids;
        auto& line_dists = buffers.distances;
        if constexpr (mode != InnerSearchMode::KNN_SEARCH) {
            return false;
        } else {
            if (results.Size() >= params.min_results || deferred_pos >= deferred_ids.size()) {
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
                candidates.Push(traversal_priority(line_dists[i]), to_be_visited_id[i]);
            }
            return true;
        }
    }

    StandardHeap<true, false> candidates;

private:
    Allocator* allocator;
};

}  // namespace vsag::graph_search_detail
