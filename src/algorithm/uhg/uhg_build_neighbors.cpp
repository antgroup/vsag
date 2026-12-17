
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

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "simd/fp32_simd.h"
#include "uhg_legal_alpha.h"
#include "utils/float_utils.h"
#include "vsag/dataset.h"

namespace vsag::uhg_detail {

std::pair<double, double>
RawBuildDistance(const float* dense_a,
                 const float* dense_b,
                 uint64_t dim,
                 const SparseVector& sparse_a,
                 const SparseVector& sparse_b) {
    const float fp32_dot = FP32ComputeIP(dense_a, dense_b, dim);
    double dense_dot = fp32_dot;
    if (!IsFiniteFloatBits(fp32_dot)) {
        // Finite FP32 inputs can overflow an FP32 reduction. Keep interval comparisons ordered.
        dense_dot = 0;
        for (uint64_t i = 0; i < dim; ++i) {
            dense_dot += static_cast<double>(dense_a[i]) * dense_b[i];
        }
    }
    double sparse_dot = 0;
    uint64_t a = 0, b = 0;
    while (a < sparse_a.len_ && b < sparse_b.len_) {
        if (sparse_a.ids_[a] < sparse_b.ids_[b]) {
            ++a;
        } else if (sparse_b.ids_[b] < sparse_a.ids_[a]) {
            ++b;
        } else {
            sparse_dot += static_cast<double>(sparse_a.vals_[a++]) * sparse_b.vals_[b++];
        }
    }
    return {1.0 - dense_dot, 1.0 - sparse_dot};
}

std::vector<uint32_t>
SelectBuildNeighbors(const std::vector<BuildCandidate>& candidates,
                     AlphaSampling sampling,
                     uint64_t alpha_intervals,
                     uint64_t per_alpha,
                     uint64_t max_degree,
                     const PairDistance& pair_distance) {
    if (UsesRngEdges(sampling)) {
        throw std::invalid_argument("RNG edges require their corresponding RNG row builder");
    }
    if (candidates.empty()) {
        return {};
    }
    std::vector<AlphaSample> samples;
    if (sampling != AlphaSampling::UNIFORM) {
        auto graph = BuildWitnessGraph(candidates, max_degree, pair_distance);
        samples = ChooseAlphas(graph, alpha_intervals);
        if (UsesLegalVotes(sampling)) {
            return SelectLegalNeighbors(
                candidates, graph, samples, per_alpha, max_degree, sampling);
        }
    }

    std::vector<uint32_t> order(candidates.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<uint32_t> votes(candidates.size(), 0);
    auto keep = std::min<uint64_t>(per_alpha, order.size());
    // Both frequency-voting modes rank the full pool, awarding one vote per Top-k appearance.
    const uint64_t count =
        sampling == AlphaSampling::UNIFORM ? alpha_intervals + 1 : samples.size();
    for (uint64_t a = 0; a < count; ++a) {
        const double alpha = sampling == AlphaSampling::UNIFORM
                                 ? static_cast<double>(a) / static_cast<double>(alpha_intervals)
                                 : samples[a].alpha;
        auto distance = [&](uint32_t j) {
            return alpha * candidates[j].dense + (1 - alpha) * candidates[j].sparse;
        };
        std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](auto x, auto y) {
            auto dx = distance(x), dy = distance(y);
            return dx == dy ? candidates[x].label < candidates[y].label : dx < dy;
        });
        for (uint64_t j = 0; j < keep; ++j) {
            ++votes[order[j]];
        }
    }
    return SelectPositiveNeighbors(candidates, votes, max_degree);
}

}  // namespace vsag::uhg_detail
