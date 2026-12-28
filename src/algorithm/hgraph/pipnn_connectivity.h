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
#include <cstdint>

#include "datacell/duplicate_group_resolver.h"

namespace vsag {

// Greedy routing can enter the bottom graph at different vertices for each query.
// Repair the published graph, not the candidate cache: bridge edges need not have
// existed in any leaf, and a warm build may have different components.
inline void
connect_pipnn_components(GraphInterface& graph,
                         const Vector<InnerIdType>& ids,
                         uint64_t id_limit,
                         Allocator* allocator) {
    if (ids.size() < 2) {
        return;
    }
    using Id = InnerIdType;
    struct vertex {
        uint32_t order{0};
        uint32_t low{0};
        uint32_t degree{0};
    };
    struct frame {
        Id id;
        uint32_t next;
    };
    struct component {
        Id source;
        Id entry;
        uint32_t spare;
    };
    Vector<vertex> state(id_limit, vertex{}, allocator);
    Vector<frame> dfs(allocator);
    Vector<Id> active(allocator);
    Vector<Id> neighbors(allocator);
    Vector<component> components(allocator);
    DuplicateGroupResolver resolver(&graph, allocator);
    const bool grouped = graph.GetDuplicateTracker() != nullptr;
    const uint32_t limit = graph.MaximumDegree();
    uint32_t clock = 0;
    auto discover = [&](Id id) {
        ++clock;
        state[id] = {clock, clock, 0};
        active.push_back(id);
        dfs.push_back({id, 0});
    };

    // Iterative Tarjan traversal. Keep only a cursor per frame, reloading a row
    // after a child returns. This avoids a second copy of all edges or recursion.
    for (auto root : ids) {
        if (state[root].order != 0 or (grouped and resolver.Resolve(root) != root)) {
            continue;
        }
        discover(root);
        while (not dfs.empty()) {
            const auto source = dfs.back().id;
            auto& current = state[source];
            graph.GetNeighbors(source, neighbors);
            current.degree = static_cast<uint32_t>(neighbors.size());
            auto& next = dfs.back().next;
            while (next < current.degree) {
                const auto target = neighbors[next++];
                const auto& child = state[target];
                if (child.order == 0) {
                    discover(target);
                    break;
                }
                if (child.low != 0) {
                    current.low = std::min(current.low, child.order);
                }
            }
            if (dfs.back().id != source) {
                continue;
            }
            dfs.pop_back();
            if (not dfs.empty()) {
                auto& parent = state[dfs.back().id];
                parent.low = std::min(parent.low, current.low);
            }
            if (current.low != current.order) {
                continue;
            }
            // A completed vertex has low == 0 and its order field now identifies
            // its component. Prefer a bridge endpoint with spare degree.
            Id best = source;
            for (;;) {
                const auto id = active.back();
                active.pop_back();
                state[id].low = 0;
                state[id].order = static_cast<uint32_t>(components.size() + 1);
                if (state[id].degree < state[best].degree) {
                    best = id;
                }
                if (id == source) {
                    break;
                }
            }
            components.push_back({best, best, limit - state[best].degree});
        }
    }

    const auto count = components.size();
    if (count < 2) {
        return;
    }
    auto link = [&](Id from, Id to) {
        graph.GetNeighbors(from, neighbors);
        if (std::find(neighbors.begin(), neighbors.end(), to) != neighbors.end()) {
            return;
        }
        if (neighbors.size() == limit) {
            neighbors.pop_back();
        }
        neighbors.push_back(to);
        graph.InsertNeighborsById(from, neighbors);
    };

    // Use a shallow bidirectional tree when degree permits. A long chain of
    // isolated clusters would otherwise require a large search budget.
    const auto parents = std::partition(
        components.begin(), components.end(), [](const component& c) { return c.spare >= 3; });
    if (static_cast<uint64_t>(parents - components.begin()) >= count / 2 and
        std::all_of(components.begin(), components.end(), [](const component& c) {
            return c.spare != 0;
        })) {
        for (uint64_t i = 1; i < count; ++i) {
            const auto parent = components[(i - 1) / 2].source;
            link(parent, components[i].source);
            link(components[i].source, parent);
        }
        return;
    }

    // A directed cycle needs just one outgoing slot per component. For a full
    // row u, if replacing an internal edge u->v, route the incoming bridge to v.
    // From v all members are still reachable and all members can still reach u:
    // neither simple path needs u->v. Dropping an external edge is always safe.
    for (auto& c : components) {
        if (c.spare == 0) {
            graph.GetNeighbors(c.source, neighbors);
            const auto target = neighbors.back();
            if (state[target].order == state[c.source].order) {
                c.entry = target;
            }
        }
    }
    for (uint64_t i = 0; i < count; ++i) {
        link(components[i].source, components[(i + 1) % count].entry);
    }
}

}  // namespace vsag
