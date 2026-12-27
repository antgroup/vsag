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
#include <cmath>
#include <cstdint>
#include <vector>

#include "basic_types.h"
#include "metric_type.h"
#include "utils/float_utils.h"

namespace vsag::mci {

inline float
ExpandSeedRadius(float nearest_distance, float alpha, MetricType metric) {
    if (metric != MetricType::METRIC_TYPE_IP) {
        return nearest_distance * alpha;
    }
    // Zero similarity stays zero at every alpha. Open the strict seed bound by one
    // float so ties fit, but the next larger representable seed distance does not.
    if (nearest_distance == 1.0F) {
        return std::nextafter(1.0F, 2.0F);
    }
    const auto nearest_similarity = 1.0F - nearest_distance;
    const auto similarity_limit =
        nearest_similarity >= 0.0F ? nearest_similarity / alpha : nearest_similarity * alpha;
    return 1.0F - similarity_limit;
}

// The exact fallback works on a dense induced graph. Bit positions are witness
// priorities, not point IDs. Only real vertices are inserted, so padding in the
// final word stays clear even for candidate pools larger than mci_mcs.
class SeedCliqueWitness {
public:
    explicit SeedCliqueWitness(size_t count)
        : words_((count + 63) / 64), adjacency_(count * words_), degrees_(count) {
    }

    void
    Connect(size_t a, size_t b) {
        row(a)[b / 64] |= bit(b);
        row(b)[a / 64] |= bit(a);
        ++degrees_[a];
        ++degrees_[b];
    }

    // Peel the (threshold - 1)-core once, before choosing any pivot.
    bool
    Find(size_t threshold, std::vector<size_t>& selected) {
        if (threshold == 0 or threshold > degrees_.size()) {
            return threshold == 0;
        }
        std::vector<uint64_t> stack(2 * words_ * threshold);
        auto* active = stack.data();
        std::vector<size_t> removed;
        for (size_t i = 0; i < degrees_.size(); ++i) {
            if (degrees_[i] < threshold - 1) {
                removed.push_back(i);
            } else {
                active[i / 64] |= bit(i);
            }
        }
        for (size_t i = 0; i < removed.size(); ++i) {
            const auto* neighbors = row(removed[i]);
            for (size_t w = 0; w < words_; ++w) {
                for (auto mask = active[w] & neighbors[w]; mask; mask &= mask - 1) {
                    const auto v = w * 64 + __builtin_ctzll(mask);
                    if (--degrees_[v] < threshold - 1) {
                        active[w] &= ~bit(v);
                        removed.push_back(v);
                    }
                }
            }
        }
        selected.reserve(threshold);
        return search(active, degrees_.size() - removed.size(), threshold, selected);
    }

private:
    static uint64_t
    bit(size_t i) {
        return uint64_t{1} << (i % 64);
    }

    uint64_t*
    row(size_t i) {
        return adjacency_.data() + i * words_;
    }

    // Each pass removes a greedy independent set. While coloring we can borrow
    // the next depth's two masks, as no child is live. The last color only needs
    // one remaining vertex, so the bottom frame never accesses another frame.
    bool
    can_extend(const uint64_t* possible, size_t count, size_t needed, uint64_t* left) {
        if (needed == 1) {
            return true;
        }
        auto* available = left + words_;
        std::copy_n(possible, words_, left);
        while (--needed) {
            std::copy_n(left, words_, available);
            for (size_t w = 0; w < words_; ++w) {
                while (available[w]) {
                    const auto v = w * 64 + __builtin_ctzll(available[w]);
                    left[w] &= ~bit(v);
                    if (--count < needed) {
                        return false;
                    }
                    available[w] &= available[w] - 1;
                    const auto* neighbors = row(v);
                    for (size_t j = w; j < words_; ++j) {
                        available[j] &= ~neighbors[j];
                    }
                }
            }
        }
        return true;
    }

    // Scan P union X in increasing priority order. Strict improvement keeps
    // the first pivot on a tie, including the case where all scores are zero.
    size_t
    choose_pivot(const uint64_t* possible, const uint64_t* excluded) {
        size_t pivot = degrees_.size();
        size_t best = 0;
        for (size_t w = 0; w < words_; ++w) {
            for (auto mask = possible[w] | excluded[w]; mask; mask &= mask - 1) {
                const auto v = w * 64 + __builtin_ctzll(mask);
                const auto* neighbors = row(v);
                size_t common = 0;
                for (size_t j = 0; j < words_; ++j) {
                    common += __builtin_popcountll(possible[j] & neighbors[j]);
                }
                if (pivot == degrees_.size() or common > best) {
                    pivot = v;
                    best = common;
                }
            }
        }
        return pivot;
    }

    bool
    search(uint64_t* possible, size_t count, size_t needed, std::vector<size_t>& selected) {
        auto* excluded = possible + words_;
        auto* child = excluded + words_;
        if (count < needed or not can_extend(possible, count, needed, child)) {
            return false;
        }
        const auto* pivot = row(choose_pivot(possible, excluded));
        for (size_t w = 0; w < words_; ++w) {
            for (auto mask = possible[w] & ~pivot[w]; mask; mask &= mask - 1) {
                const auto v = w * 64 + __builtin_ctzll(mask);
                selected.push_back(v);
                if (needed == 1) {
                    return true;
                }
                const auto* neighbors = row(v);
                size_t common = 0;
                for (size_t j = 0; j < words_; ++j) {
                    child[j] = possible[j] & neighbors[j];
                    child[words_ + j] = excluded[j] & neighbors[j];
                    common += __builtin_popcountll(child[j]);
                }
                if (search(child, common, needed - 1, selected)) {
                    return true;
                }
                selected.pop_back();
                if (--count < needed) {
                    return false;
                }
                possible[w] &= ~bit(v);
                excluded[w] |= bit(v);
            }
        }
        return false;
    }

    const size_t words_;
    std::vector<uint64_t> adjacency_;
    std::vector<size_t> degrees_;
};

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
        SeedCliqueWitness witness(eligible.size());
        for (uint64_t i = 0; i < eligible.size(); ++i) {
            for (uint64_t j = 0; j < i; ++j) {
                if (connected(eligible[i], eligible[j])) {
                    witness.Connect(i, j);
                }
            }
        }
        std::vector<size_t> positions;
        if (not witness.Find(threshold, positions)) {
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
