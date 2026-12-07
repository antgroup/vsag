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
#include <roaring.hh>
#include <utility>
#include <vector>

#include "basic_types.h"
#include "metric_type.h"
#include "utils/float_utils.h"

namespace vsag::mci {

using CliqueBits = roaring::Roaring;

inline float
ExpandSeedRadius(float nearest_distance, float alpha, MetricType metric) {
    if (metric != MetricType::METRIC_TYPE_IP) {
        return nearest_distance * alpha;
    }
    const auto nearest_similarity = 1.0F - nearest_distance;
    const auto similarity_limit =
        nearest_similarity >= 0.0F ? nearest_similarity / alpha : nearest_similarity * alpha;
    return 1.0F - similarity_limit;
}

// Find a threshold-sized witness in the seed's induced neighborhood. Positions are
// in coverage priority order. A greedy coloring bounds the largest possible extension.
inline bool
FindCliqueWitness(const std::vector<CliqueBits>& adjacency,
                  CliqueBits possible,
                  CliqueBits excluded,
                  size_t threshold,
                  std::vector<size_t>& selected) {
    if (selected.size() == threshold) {
        return true;
    }
    const size_t needed = threshold - selected.size();
    if (possible.cardinality() < needed) {
        return false;
    }
    auto left = possible;
    for (size_t colors = 0; colors < needed; ++colors) {
        if (left.isEmpty()) {
            return false;
        }
        auto available = left;
        while (not available.isEmpty()) {
            const auto v = available.minimum();
            left.remove(v);
            available.remove(v);
            available -= adjacency[v];
        }
    }
    const auto pivots = possible | excluded;
    auto pivot = pivots.minimum();
    size_t best = 0;
    for (auto v : pivots) {
        const auto common = possible.and_cardinality(adjacency[v]);
        if (common > best) {
            pivot = v;
            best = common;
        }
    }
    const auto branches = possible - adjacency[pivot];
    for (auto v : branches) {
        selected.push_back(v);
        if (FindCliqueWitness(
                adjacency, possible & adjacency[v], excluded & adjacency[v], threshold, selected)) {
            return true;
        }
        selected.pop_back();
        possible.remove(v);
        excluded.add(v);
    }
    return false;
}

// A witness of k neighbors needs at least k-1 edges per vertex in its induced graph.
// Peel low-degree vertices before picking a pivot; their edges cannot support a witness.
inline CliqueBits
CliqueCore(const std::vector<CliqueBits>& adjacency, uint64_t minimum_degree) {
    CliqueBits active;
    active.addRange(0, adjacency.size());
    std::vector<uint64_t> degrees;
    std::vector<uint64_t> removed;
    for (uint64_t i = 0; i < adjacency.size(); ++i) {
        degrees.push_back(adjacency[i].cardinality());
        if (degrees[i] < minimum_degree) {
            active.remove(i);
            removed.push_back(i);
        }
    }
    for (uint64_t i = 0; i < removed.size(); ++i) {
        const auto affected = active & adjacency[removed[i]];
        for (auto v : affected) {
            if (--degrees[v] < minimum_degree) {
                active.remove(v);
                removed.push_back(v);
            }
        }
    }
    return active;
}

// Seek the first witness among uncovered neighbors. Every candidate in extension_order
// can extend it, including covered and highly subscribed vertices. A zero-size witness
// grows the seed alone at the final radius.
template <typename IdAllocator, typename DistanceAllocator, typename PairDistance>
std::vector<InnerIdType>
FindMaximalSeedNeighbors(const std::vector<InnerIdType, IdAllocator>& extension_order,
                         const std::vector<InnerIdType, IdAllocator>& witness_order,
                         const std::vector<float, DistanceAllocator>& seed_distances,
                         float radius,
                         uint64_t threshold,
                         PairDistance&& distance) {
    std::vector<InnerIdType> eligible;
    for (auto id : witness_order) {
        if (seed_distances[id] < radius) {
            eligible.push_back(id);
        }
    }
    if (eligible.size() < threshold) {
        return {};
    }
    std::vector<InnerIdType> chosen;
    auto connected = [&](InnerIdType a, InnerIdType b) {
        const auto value = distance(a, b);
        return IsFiniteFloatBits(value) and value <= radius;
    };
    auto fits = [&](InnerIdType id) {
        return std::all_of(
            chosen.begin(), chosen.end(), [&](InnerIdType other) { return connected(id, other); });
    };
    for (uint64_t i = 0; chosen.size() < threshold; ++i) {
        if (eligible.size() - i < threshold - chosen.size()) {
            break;
        }
        if (fits(eligible[i])) {
            chosen.push_back(eligible[i]);
        }
    }
    if (chosen.size() < threshold) {
        // A greedy miss does not imply that no witness exists at this radius.
        std::vector<CliqueBits> adjacency(eligible.size());
        for (uint64_t i = 0; i < eligible.size(); ++i) {
            for (uint64_t j = 0; j < i; ++j) {
                if (connected(eligible[i], eligible[j])) {
                    adjacency[i].add(j);
                    adjacency[j].add(i);
                }
            }
        }
        std::vector<size_t> positions;
        auto possible = CliqueCore(adjacency, threshold - 1);
        if (not FindCliqueWitness(
                adjacency, std::move(possible), CliqueBits{}, threshold, positions)) {
            return {};
        }
        chosen.clear();
        for (auto pos : positions) {
            chosen.push_back(eligible[pos]);
        }
    }
    std::vector<uint8_t> included(seed_distances.size(), 0);
    for (auto id : chosen) {
        included[id] = 1;
    }
    // A vertex rejected by one member remains incompatible as the clique grows.
    // One pass therefore certifies inclusion maximality over the full pool.
    for (auto id : extension_order) {
        if (not included[id] and seed_distances[id] < radius and fits(id)) {
            chosen.push_back(id);
        }
    }
    return chosen;
}

}  // namespace vsag::mci
