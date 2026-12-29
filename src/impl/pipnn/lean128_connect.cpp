// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <utility>

#include "lean128.h"

namespace vsag::lean128 {
namespace {

// Kosaraju over the unreached subgraph. An entrance into each source SCC
// suffices. Use explicit stacks so a long directed chain cannot overflow.
std::vector<uint32_t>
roots(const Graph& graph, const Reverse& reverse, const std::vector<uint8_t>& live) {
    auto visited = live;
    std::vector<uint32_t> order;
    std::vector<std::pair<uint32_t, uint64_t>> stack;
    for (uint32_t seed = 0; seed < graph.Size(); ++seed) {
        if (visited[seed] != 0) {
            continue;
        }
        visited[seed] = 1;
        stack.emplace_back(seed, 0);
        while (!stack.empty()) {
            auto& top = stack.back();
            const auto row = graph.Row(top.first);
            if (top.second == row.size()) {
                order.push_back(top.first);
                stack.pop_back();
                continue;
            }
            const auto next = row[top.second++];
            if (visited[next] == 0) {
                visited[next] = 1;
                stack.emplace_back(next, 0);
            }
        }
    }
    std::vector<uint32_t> component(graph.Size(), INVALID_ID);
    std::vector<uint32_t> result;
    std::vector<uint32_t> todo;
    std::reverse(order.begin(), order.end());
    for (const auto seed : order) {
        if (component[seed] != INVALID_ID) {
            continue;
        }
        bool source = true;
        auto first = seed;
        component[seed] = seed;
        todo.push_back(seed);
        while (!todo.empty()) {
            const auto node = todo.back();
            todo.pop_back();
            first = std::min(first, node);
            for (const auto& arc : reverse.Row(node)) {
                const auto from = arc.from;
                if (component[from] == INVALID_ID) {
                    component[from] = seed;
                    todo.push_back(from);
                } else if (component[from] != seed) {
                    source = false;
                }
            }
        }
        if (source) {
            result.push_back(first);
        }
    }
    return result;
}

bool
has(const Graph& graph, uint32_t from, uint32_t to) {
    const auto row = graph.Row(from);
    return std::find(row.begin(), row.end(), to) != row.end();
}

// A removable leg must not be the last external entrance into its target
// or through that target into a second neighborhood. Test the current graph,
// since an earlier repair may already have consumed a witness.
bool
safe(const Context& ctx, const Graph& graph, const Reverse& reverse, uint32_t u, uint32_t v) {
    auto inside = [&](uint32_t t, uint32_t p) {
        const auto& row = ctx.near[t];
        return std::any_of(row.begin(), row.end(), [p](auto c) { return c.id == p; });
    };
    auto other = [&](uint32_t t) {
        const auto incoming = reverse.Row(v);
        return std::any_of(incoming.begin(), incoming.end(), [&](const Arc& arc) {
            const auto p = arc.from;
            return p != u && p != t && !inside(t, p) && has(graph, p, v);
        });
    };
    if (inside(v, u) || !other(v)) {
        return false;
    }
    for (auto t : graph.Row(v)) {
        if (t == u || !inside(t, v)) {
            continue;
        }
        if (!inside(t, u)) {
            if (!other(t)) {
                return false;
            }
            continue;
        }
        // Keep any strict local path u -> v -> t unless u can reach t by
        // another direct or strictly decreasing local path.
        const auto& near = ctx.near[t];
        auto rank = [&](uint32_t id) {
            for (uint32_t i = 0; i < 32; ++i) {
                if (near[i].id == id) {
                    return i;
                }
            }
            return 32U;
        };
        const auto a = rank(u);
        const auto b = rank(v);
        if (a == 32 || b >= a || near[b].distance >= near[a].distance || has(graph, u, t)) {
            continue;
        }
        bool alternative = false;
        for (uint32_t i = 0; i < a && near[i].distance < near[a].distance; ++i) {
            const auto w = near[i].id;
            if (w != v && has(graph, u, w) && has(graph, w, t)) {
                alternative = true;
                break;
            }
        }
        if (!alternative) {
            return false;
        }
    }
    return true;
}
}  // namespace

void
connect(const Context& ctx, const Graph& original, std::span<const uint16_t> costs, Graph& core) {
    const auto parent = parents(core, ctx.entry);
    std::vector<uint8_t> live(core.Size());
    for (uint32_t i = 0; i < core.Size(); ++i) {
        live[i] = static_cast<uint8_t>(i == ctx.entry || parent[i] != INVALID_ID);
    }
    if (std::find(live.begin(), live.end(), 0) == live.end()) {
        return;
    }
    const Reverse reverse(core);
    // Edit only rows of the original reachable set, retaining its entire BFS
    // tree. New edges and the rows inside unreachable SCCs are never donors.
    auto bridge = [&](uint32_t from, uint32_t target) {
        if (live[from] == 0 || has(original, from, target)) {
            return false;
        }
        const auto old = original.Row(from);
        auto row = core.Row(from);
        uint16_t best = LOCKED;
        auto victim = row.end();
        for (auto it = row.begin(); it != row.end(); ++it) {
            const auto to = *it;
            if (parent[to] == from) {
                continue;
            }
            const auto slot = std::find(old.begin(), old.end(), to);
            if (slot == old.end()) {
                continue;
            }
            const auto cost = costs[original.offsets[from] + (slot - old.begin())];
            if (cost < best && safe(ctx, core, reverse, from, to)) {
                best = cost;
                victim = it;
            }
        }
        if (victim == row.end()) {
            return false;
        }
        std::move(victim + 1, row.end(), victim);
        row.back() = target;
        return true;
    };

    uint32_t fallback = 0;
    for (const auto target : roots(core, reverse, live)) {
        const auto& nearest = ctx.near[target];
        if (std::any_of(nearest.begin(), nearest.end(), [&](auto item) {
                return bridge(item.id, target);
            })) {
            continue;
        }
        // A bounded scan avoids quadratic retries on sparse graphs. If every
        // candidate is protected, keep the existing component and edge budget.
        while (fallback < core.Size() && !bridge(fallback, target)) {
            ++fallback;
        }
    }
}
}  // namespace vsag::lean128
