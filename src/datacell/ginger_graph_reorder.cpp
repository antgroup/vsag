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

// Adapted from google/ginger a340425, reordering/recursive_graph_partitioning_impl.cc
// (Copyright 2026 Google LLC, Apache-2.0). Keep its symmetric multigraph and
// recursive partition layout. Use deterministic region growth and a bounded
// label-propagation pass in place of KaMinPar. The permutation can differ.

#include "ginger_graph_reorder.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>

#include "common.h"
#include "fused_csr_graph.h"

namespace vsag {
namespace {

constexpr uint32_t ROOT_PARTS = 512;
constexpr uint32_t CHILD_PARTS = 32;
constexpr uint32_t LEAF_SIZE = 128;
constexpr InnerIdType NO_VERTEX = std::numeric_limits<InnerIdType>::max();

// Temporary CSR. Only [start[u], end[u]) is live, so the children can discard
// cut edges in place. Offsets must also accommodate twice the directed edge count.
struct SymmetricGraph {
    explicit SymmetricGraph(Allocator* allocator)
        : start(allocator), end(allocator), edges(allocator) {
    }

    void
    Copy(const FusedCsrGraph& graph, uint32_t max_degree, Allocator* allocator) {
        const auto n = graph.RowCount();
        const bool valid_size = n <= NO_VERTEX and n <= start.max_size();
        CHECK_ARGUMENT(valid_size, "CSR vertex count overflow");
        end.resize(n);
        Vector<InnerIdType> scratch(allocator);
        for (uint64_t u = 0; u < n; ++u) {
            const auto degree = graph.Degree(u);
            CHECK_ARGUMENT(degree <= max_degree, "CSR degree exceeds reordering limit");
            if (scratch.size() < degree) {
                scratch.resize(degree);
            }
            if (degree == 0) {
                continue;
            }
            const auto count = graph.Read(u, scratch.data());
            for (uint32_t i = 0; i < count; ++i) {
                const auto v = scratch[i];
                CHECK_ARGUMENT(v < n, "invalid neighbor ID in CSR graph");
                if (u != v) {
                    ++end[u];
                    ++end[v];
                }
            }
        }

        start.resize(n);
        uint64_t total = 0;
        for (uint64_t u = 0; u < n; ++u) {
            CHECK_ARGUMENT(end[u] <= edges.max_size() - total, "CSR edge count overflow");
            start[u] = total;
            total += end[u];
            end[u] = start[u];
        }
        if (total == 0 or n <= LEAF_SIZE) {
            return;
        }
        edges.resize(total);
        // A reciprocal link contributes twice in each direction, as in Ginger.
        // Stage the scattered reverse writes for one row so the destination
        // cursors and edge slots can be prefetched without changing edge order.
        Vector<uint64_t> destinations(scratch.size(), allocator);
        for (uint64_t u = 0; u < n; ++u) {
            const auto degree = graph.Read(u, scratch.data());
            for (uint32_t i = 0; i < degree; ++i) {
                __builtin_prefetch(&end[scratch[i]], 1, 1);
            }
            uint32_t count = 0;
            for (uint32_t i = 0; i < degree; ++i) {
                const auto v = scratch[i];
                if (u != v) {
                    edges[end[u]++] = v;
                    const auto pos = end[v]++;
                    destinations[count++] = pos;
                    __builtin_prefetch(&edges[pos], 1, 1);
                }
            }
            for (uint32_t i = 0; i < count; ++i) {
                edges[destinations[i]] = u;
            }
        }
    }

    Vector<uint64_t> start;
    Vector<uint64_t> end;
    Vector<InnerIdType> edges;
};

// Bucket queue for one growing part. A vertex moves up a bucket for each
// incident edge from the part. Cap the priority for hubs. Membership tags
// let us drop an unfinished frontier in constant space without scanning it.
struct Vertex {
    InnerIdType prev;
    InnerIdType next;
    uint16_t part;
    uint8_t score;
};

class Frontier {
public:
    Frontier(Vertex* vertices, uint16_t part) : vertices_(vertices), tag_(ROOT_PARTS + part) {
        heads_.fill(NO_VERTEX);
    }

    void
    Add(InnerIdType id) {
        auto& v = vertices_[id];
        if (v.part < ROOT_PARTS) {
            return;
        }
        if (v.part != tag_) {
            v.part = tag_;
            v.score = 0;
        } else {
            if (v.score == std::numeric_limits<uint8_t>::max()) {
                return;
            }
            if (v.prev == NO_VERTEX) {
                heads_[v.score] = v.next;
            } else {
                vertices_[v.prev].next = v.next;
            }
            if (v.next != NO_VERTEX) {
                vertices_[v.next].prev = v.prev;
            }
        }
        ++v.score;
        best_ = std::max(best_, v.score);
        auto& head = heads_[v.score];
        v.prev = NO_VERTEX;
        v.next = head;
        if (head != NO_VERTEX) {
            vertices_[head].prev = id;
        }
        head = id;
    }

    InnerIdType
    Pop() {
        while (best_ > 0 and heads_[best_] == NO_VERTEX) {
            --best_;
        }
        if (best_ == 0) {
            return NO_VERTEX;
        }
        const auto id = heads_[best_];
        auto& head = heads_[best_];
        head = vertices_[id].next;
        if (head != NO_VERTEX) {
            vertices_[head].prev = NO_VERTEX;
        }
        return id;
    }

private:
    Vertex* vertices_;
    const uint16_t tag_;
    std::array<InnerIdType, 256> heads_;
    uint8_t best_{0};
};

using PartSizes = std::array<uint32_t, ROOT_PARTS>;

class Partitioner {
public:
    Partitioner(SymmetricGraph& graph, Allocator* allocator)
        : graph_(graph),
          vertices_(graph.start.size(), allocator),
          scratch_(graph.start.size(), allocator) {
    }

    void
    Partition(InnerIdType* ids, uint32_t n, uint32_t fanout) {
        if (n <= LEAF_SIZE) {
            return;
        }
        const auto parts = std::min(n, fanout);
        PartSizes sizes{};
        for (uint32_t i = 0; i < n; ++i) {
            vertices_[ids[i]].part = std::numeric_limits<uint16_t>::max();
        }
        uint32_t seed = 0;
        for (uint32_t p = 0; p < parts; ++p) {
            const auto part = static_cast<uint16_t>(p);
            sizes[p] = n / parts + static_cast<uint32_t>(p < n % parts);
            Frontier frontier(vertices_.data(), part);
            for (uint32_t j = 0; j < sizes[p]; ++j) {
                auto u = frontier.Pop();
                if (u == NO_VERTEX) {
                    // Also handles isolated vertices and disconnected components.
                    while (vertices_[ids[seed]].part < ROOT_PARTS) {
                        ++seed;
                    }
                    u = ids[seed++];
                }
                vertices_[u].part = part;
                for (auto e = graph_.start[u]; e < graph_.end[u]; ++e) {
                    frontier.Add(graph_.edges[e]);
                }
            }
        }

        refine(ids, n, parts, sizes);
        // Stable grouping retains the original order within each leaf.
        PartSizes next{};
        std::exclusive_scan(sizes.begin(), sizes.begin() + parts, next.begin(), 0U);
        for (uint32_t i = 0; i < n; ++i) {
            const auto u = ids[i];
            const auto p = vertices_[u].part;
            scratch_[next[p]++] = u;
            if (sizes[p] > LEAF_SIZE) {
                auto out = graph_.start[u];
                for (auto e = out; e < graph_.end[u]; ++e) {
                    const auto v = graph_.edges[e];
                    if (vertices_[v].part == p) {
                        graph_.edges[out++] = v;
                    }
                }
                graph_.end[u] = out;
            }
        }
        std::copy_n(scratch_.begin(), n, ids);
        for (uint32_t p = 0; p < parts; ++p) {
            Partition(ids + next[p] - sizes[p], sizes[p], CHILD_PARTS);
        }
    }

private:
    // A move must strictly decrease the cut and respect 3% imbalance.
    void
    refine(const InnerIdType* ids, uint32_t n, uint32_t parts, PartSizes& sizes) {
        const auto limit = ((uint64_t{n} + parts - 1) / parts) * 103 / 100;
        std::array<uint64_t, ROOT_PARTS> votes;
        for (uint32_t i = 0; i < n; ++i) {
            const auto u = ids[i];
            auto& current = vertices_[u].part;
            auto best = current;
            // Fetch the neighboring labels before the serial vote updates.
            for (auto e = graph_.start[u]; e < graph_.end[u]; ++e) {
                __builtin_prefetch(&vertices_[graph_.edges[e]].part, 0, 1);
            }
            std::fill_n(votes.begin(), parts, 0);
            for (auto e = graph_.start[u]; e < graph_.end[u]; ++e) {
                const auto p = vertices_[graph_.edges[e]].part;
                ++votes[p];
                if (sizes[p] < limit and votes[p] > votes[best]) {
                    best = p;
                }
            }
            if (votes[best] > votes[current]) {
                --sizes[current];
                ++sizes[best];
                current = best;
            }
        }
    }

    SymmetricGraph& graph_;
    Vector<Vertex> vertices_;
    Vector<InnerIdType> scratch_;
};

}  // namespace

Vector<InnerIdType>
ComputeGingerOrder(const FusedCsrGraph& graph, uint32_t max_degree, Allocator* allocator) {
    CHECK_ARGUMENT(allocator != nullptr, "missing CSR reorder allocator");
    CHECK_ARGUMENT(graph.BufferedRowCount() == 0, "flush CSR before reordering");
    SymmetricGraph copy(allocator);
    copy.Copy(graph, max_degree, allocator);
    Vector<InnerIdType> ids(copy.start.size(), allocator);
    std::iota(ids.begin(), ids.end(), 0U);
    if (copy.edges.empty()) {
        return ids;
    }
    Partitioner(copy, allocator)
        .Partition(ids.data(), static_cast<uint32_t>(ids.size()), ROOT_PARTS);
    Vector<InnerIdType> order(ids.size(), allocator);
    for (size_t i = 0; i < ids.size(); ++i) {
        order[ids[i]] = static_cast<InnerIdType>(i);
    }
    return order;
}

}  // namespace vsag
