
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
#include <functional>
#include <utility>
#include <vector>

namespace vsag {
struct SparseVector;
}

namespace vsag::uhg_detail {

enum class AlphaSampling : uint8_t {
    UNIFORM,
    LEGAL_INTERVAL,
    LEGAL_POSITIONS,
    LEGAL_WEIGHTED,
    EXACT_RNG,
    GRID_RNG,
    GRID_CNG
};

inline bool
UsesGridEdges(AlphaSampling sampling) {
    return sampling == AlphaSampling::GRID_RNG || sampling == AlphaSampling::GRID_CNG;
}

inline bool
UsesRngEdges(AlphaSampling sampling) {
    return sampling == AlphaSampling::EXACT_RNG || UsesGridEdges(sampling);
}

inline bool
UsesLegalVotes(AlphaSampling sampling) {
    return sampling == AlphaSampling::LEGAL_INTERVAL || sampling == AlphaSampling::LEGAL_WEIGHTED;
}

struct BuildCandidate {
    uint32_t node;
    int64_t label;
    double dense;
    double sparse;
};

template <typename Vote>
std::vector<uint32_t>
SelectPositiveNeighbors(const std::vector<BuildCandidate>& candidates,
                        const std::vector<Vote>& votes,
                        uint64_t max_degree) {
    std::vector<uint32_t> order;
    order.reserve(candidates.size());
    for (uint32_t i = 0; i < candidates.size(); ++i) {
        if (votes[i] > 0) {
            order.push_back(i);
        }
    }
    const auto keep = std::min<uint64_t>(max_degree, order.size());
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](auto a, auto b) {
        return votes[a] == votes[b] ? candidates[a].label < candidates[b].label
                                    : votes[a] > votes[b];
    });
    order.resize(keep);
    for (auto& i : order) {
        i = candidates[i].node;
    }
    return order;
}

struct AlphaInterval {
    double lo, hi;
    bool include_lo, include_hi;
};

using AlphaRanges = std::vector<AlphaInterval>;

// All indices in legal, witnesses and targets refer to the candidate array.
struct WitnessGraph {
    std::vector<AlphaRanges> legal;
    std::vector<uint32_t> witnesses;
};

struct AlphaSample {
    double alpha;
    std::vector<uint32_t> targets;
};

// The callback takes two internal node IDs and returns (dense distance, sparse distance).
using PairDistance = std::function<std::pair<double, double>(uint32_t, uint32_t)>;

// Search the frozen bootstrap graph; node IDs address graph rows, labels resolve score ties.
std::vector<BuildCandidate>
SearchParetoCandidates(uint32_t center,
                       const std::vector<std::vector<uint32_t>>& routing_graph,
                       const std::vector<int64_t>& labels,
                       uint64_t budget,
                       const PairDistance& distance);

WitnessGraph
BuildWitnessGraph(const std::vector<BuildCandidate>& candidates,
                  uint64_t max_degree,
                  const PairDistance& pair_distance);

std::vector<AlphaSample>
ChooseAlphas(const WitnessGraph& graph, uint64_t alpha_intervals);

std::vector<uint32_t>
SelectLegalNeighbors(const std::vector<BuildCandidate>& candidates,
                     const WitnessGraph& graph,
                     const std::vector<AlphaSample>& samples,
                     uint64_t per_alpha,
                     uint64_t max_degree,
                     AlphaSampling selection = AlphaSampling::LEGAL_INTERVAL);

std::pair<double, double>
RawBuildDistance(const float* dense_a,
                 const float* dense_b,
                 uint64_t dim,
                 const SparseVector& sparse_a,
                 const SparseVector& sparse_b);

// Both public Build and the parallel offline tool emit the same internal-node adjacency format.
std::vector<uint32_t>
SelectBuildNeighbors(const std::vector<BuildCandidate>& candidates,
                     AlphaSampling sampling,
                     uint64_t alpha_intervals,
                     uint64_t per_alpha,
                     uint64_t max_degree,
                     const PairDistance& pair_distance);

}  // namespace vsag::uhg_detail
