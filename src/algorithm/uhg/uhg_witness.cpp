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
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "uhg_legal_alpha.h"

namespace vsag::uhg_detail {
namespace {
constexpr AlphaInterval full{0, 1, true, true};
constexpr AlphaInterval empty{0, 0, false, false};

bool
has_points(const AlphaInterval& r) {
    return r.lo < r.hi || (r.lo == r.hi && r.include_lo && r.include_hi);
}

bool
before(const AlphaInterval& a, const AlphaInterval& b) {
    return a.hi < b.lo || (a.hi == b.lo && !(a.include_hi && b.include_lo));
}

AlphaInterval
intersect(const AlphaInterval& a, const AlphaInterval& b) {
    const double lo = std::max(a.lo, b.lo);
    const double hi = std::min(a.hi, b.hi);
    return {lo,
            hi,
            (lo != a.lo || a.include_lo) && (lo != b.lo || b.include_lo),
            (hi != a.hi || a.include_hi) && (hi != b.hi || b.include_hi)};
}

// Solve the strict inequality. Leave the rounded crossing available when the
// real root lies between two representable alpha values.
AlphaInterval
closer(double dense, double sparse, const BuildCandidate& target) {
    const long double at_zero = static_cast<long double>(sparse) - target.sparse;
    const long double at_one = static_cast<long double>(dense) - target.dense;
    const bool left = at_zero < 0;
    const bool right = at_one < 0;
    if (left == right) {
        return left ? full : empty;
    }
    const long double a = std::abs(at_zero);
    const long double b = std::abs(at_one);
    double root = static_cast<double>(a / (a + b));
    if constexpr (std::numeric_limits<long double>::digits == std::numeric_limits<double>::digits) {
        const double adjacent = std::nextafter(root, left ? 0.0 : 1.0);
        if (root > 0 && root < 1 && adjacent > 0 && adjacent < 1 &&
            std::fma(adjacent, at_one, (1.0L - adjacent) * at_zero) >= 0) {
            root = adjacent;
        }
    }
    if (left) {
        // A crossing rounded to 0 still allows strict occlusion at alpha = 0.
        return {0, root, true, root == 0};
    }
    return {root, 1, root == 1, true};
}

// Remove only the parts where this witness is itself available and both
// strict comparisons hold. Each candidate pair is scored at most once.
void
apply_witness(const BuildCandidate& witness,
              const AlphaRanges& witness_legal,
              const BuildCandidate& target,
              const PairDistance& pair_distance,
              AlphaRanges& legal,
              AlphaRanges& scratch) {
    AlphaInterval blocking = closer(witness.dense, witness.sparse, target);
    if (!has_points(blocking) || legal.empty()) {
        return;
    }
    bool scored = false;
    bool changed = false;
    uint64_t first = 0;
    scratch.clear();
    for (const auto& component : legal) {
        AlphaInterval remaining = component;
        while (first < witness_legal.size() && before(witness_legal[first], component)) {
            ++first;
        }
        for (uint64_t j = first; j < witness_legal.size(); ++j) {
            if (before(component, witness_legal[j])) {
                break;
            }
            const auto shared = intersect(remaining, witness_legal[j]);
            auto cut = intersect(shared, blocking);
            if (!has_points(cut)) {
                continue;
            }
            if (!scored) {
                const auto [dense, sparse] = pair_distance(witness.node, target.node);
                blocking = intersect(blocking, closer(dense, sparse, target));
                if (!has_points(blocking)) {
                    return;
                }
                scored = true;
                cut = intersect(shared, blocking);
                if (!has_points(cut)) {
                    continue;
                }
            }
            changed = true;
            AlphaInterval prefix{remaining.lo, cut.lo, remaining.include_lo, !cut.include_lo};
            if (has_points(prefix)) {
                scratch.push_back(prefix);
            }
            remaining = {cut.hi, remaining.hi, !cut.include_hi, remaining.include_hi};
            if (!has_points(remaining)) {
                break;
            }
        }
        if (has_points(remaining)) {
            scratch.push_back(remaining);
        }
    }
    if (changed) {
        legal.swap(scratch);
    }
}

std::vector<uint32_t>
marginal_ranks(const std::vector<BuildCandidate>& c,
               const std::vector<uint32_t>& order,
               double BuildCandidate::* distance) {
    std::vector<uint32_t> ranks(c.size());
    uint32_t rank = 0;
    for (uint64_t i = 0; i < order.size(); ++i) {
        if (i > 0 && c[order[i]].*distance != c[order[i - 1]].*distance) {
            rank = static_cast<uint32_t>(i);
        }
        ranks[order[i]] = rank;
    }
    return ranks;
}

bool
dense_first(const BuildCandidate& a, const BuildCandidate& b) {
    return std::tie(a.dense, a.sparse, a.label) < std::tie(b.dense, b.sparse, b.label);
}

bool
sparse_first(const BuildCandidate& a, const BuildCandidate& b) {
    return std::tie(a.sparse, a.dense, a.label) < std::tie(b.sparse, b.dense, b.label);
}

std::vector<uint32_t>
distance_order(const std::vector<BuildCandidate>& c,
               bool (*before)(const BuildCandidate&, const BuildCandidate&)) {
    std::vector<uint32_t> order(c.size());
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return before(c[a], c[b]); });
    return order;
}

// With (dense, sparse) in increasing order, the deepest dominating point is
// the maximum layer over the sparse-rank prefix. Equal distance pairs share a layer.
std::vector<uint32_t>
pareto_layers(const std::vector<BuildCandidate>& c,
              const std::vector<uint32_t>& order,
              const std::vector<uint32_t>& sparse_rank) {
    std::vector<uint32_t> layers(c.size());
    std::vector<uint32_t> tree(c.size() + 1, 0);
    for (uint64_t start = 0; start < order.size();) {
        const auto id = order[start];
        const uint64_t pos = uint64_t(sparse_rank[id]) + 1;
        uint32_t depth = 1;
        for (uint64_t t = pos; t > 0; t -= t & -t) {
            depth = std::max(depth, tree[t] + 1);
        }
        uint64_t end = start;
        do {
            layers[order[end++]] = depth;
        } while (end < order.size() && c[order[end]].dense == c[id].dense &&
                 c[order[end]].sparse == c[id].sparse);
        for (uint64_t t = pos; t < tree.size(); t += t & -t) {
            tree[t] = std::max(tree[t], depth);
        }
        start = end;
    }
    return layers;
}

uint64_t
rank_gap(uint32_t a, uint32_t b) {
    return std::max(a, b) - std::min(a, b);
}

// Keep whole fronts in increasing depth. Within each front, order by dense distance.
void
retain_frontiers(std::vector<BuildCandidate>& points, uint64_t budget, std::vector<size_t>& ends) {
    auto order = distance_order(points, dense_first);
    const auto sparse_order = distance_order(points, sparse_first);
    const auto layers =
        pareto_layers(points, order, marginal_ranks(points, sparse_order, &BuildCandidate::sparse));
    std::stable_sort(
        order.begin(), order.end(), [&](auto a, auto b) { return layers[a] < layers[b]; });
    std::vector<BuildCandidate> retained;
    retained.reserve(std::min<uint64_t>(points.size(), budget));
    ends.clear();
    for (size_t start = 0; start < order.size() && retained.size() < budget;) {
        size_t end = start + 1;
        while (end < order.size() && layers[order[end]] == layers[order[start]]) {
            ++end;
        }
        if (end - start > budget - retained.size()) {
            // A wide first front must still supply candidates. Space them along the trade-off
            // curve, including both extremes when at least two slots are available.
            if (retained.empty()) {
                for (uint64_t j = 0; j < budget; ++j) {
                    const auto rank = budget == 1 ? 0 : j * (end - 1) / (budget - 1);
                    retained.push_back(points[order[rank]]);
                }
                ends.push_back(retained.size());
            }
            break;
        }
        for (auto i = start; i < end; ++i) {
            retained.push_back(points[order[i]]);
        }
        ends.push_back(retained.size());
        start = end;
    }
    points.swap(retained);
}
}  // namespace

std::vector<BuildCandidate>
SearchParetoCandidates(uint32_t center,
                       const std::vector<std::vector<uint32_t>>& routing_graph,
                       const std::vector<int64_t>& labels,
                       uint64_t budget,
                       const PairDistance& distance) {
    if (budget == 0 || routing_graph.empty()) {
        return {};
    }
    struct SearchNode {
        BuildCandidate candidate;
        bool discovered = false;
        bool expanded = false;
    };
    std::unordered_map<uint32_t, SearchNode> cache;
    auto score = [&](uint32_t node) -> SearchNode& {
        auto [it, inserted] = cache.try_emplace(node);
        if (inserted) {
            const auto [dense, sparse] = distance(center, node);
            it->second.candidate = {node, labels[node], dense, sparse};
        }
        return it->second;
    };
    // Scoring a bootstrap neighbor to find the two seeds does not discover it for GPS.
    const BuildCandidate* dense_seed = nullptr;
    const BuildCandidate* sparse_seed = nullptr;
    for (auto node : routing_graph[center]) {
        if (node == center) {
            continue;
        }
        const auto& c = score(node).candidate;
        if (!dense_seed || dense_first(c, *dense_seed)) {
            dense_seed = &c;
        }
        if (!sparse_seed || sparse_first(c, *sparse_seed)) {
            sparse_seed = &c;
        }
    }
    if (!dense_seed) {
        return {};
    }
    std::vector<BuildCandidate> points;
    auto discover = [&](uint32_t node) {
        if (node != center) {
            auto& state = score(node);
            if (!state.discovered) {
                points.push_back(state.candidate);
                state.discovered = true;
            }
        }
    };
    discover(dense_seed->node);
    if (budget > 1) {
        discover(sparse_seed->node);
    }
    std::vector<size_t> ends;
    retain_frontiers(points, budget, ends);
    for (size_t layer = 0; layer < ends.size();) {
        const auto previous_size = points.size();
        const size_t start = layer == 0 ? 0 : ends[layer - 1];
        for (size_t i = start; i < ends[layer]; ++i) {
            const auto node = points[i].node;
            auto& state = cache.at(node);
            if (!state.expanded) {
                state.expanded = true;
                for (auto neighbor : routing_graph[node]) {
                    discover(neighbor);
                }
            }
        }
        if (points.size() == previous_size) {
            ++layer;
            continue;
        }
        retain_frontiers(points, budget, ends);
        if (points.size() == budget) {
            break;
        }
        layer = 0;
    }
    return points;
}

WitnessGraph
BuildWitnessGraph(const std::vector<BuildCandidate>& c,
                  uint64_t max_degree,
                  const PairDistance& pair_distance) {
    WitnessGraph graph;
    graph.legal.resize(c.size(), AlphaRanges{full});
    const uint64_t limit = std::min<uint64_t>({4, max_degree, c.size()});
    if (limit == 0) {
        return graph;
    }

    const auto dense_order = distance_order(c, dense_first);
    const auto sparse_order = distance_order(c, sparse_first);

    std::vector<bool> frozen(c.size(), false);
    AlphaRanges scratch;
    auto freeze = [&](uint32_t w) {
        graph.witnesses.push_back(w);
        frozen[w] = true;
        for (uint64_t i = 0; i < c.size(); ++i) {
            if (!frozen[i]) {
                apply_witness(c[w], graph.legal[w], c[i], pair_distance, graph.legal[i], scratch);
            }
        }
    };
    freeze(sparse_order.front());
    if (graph.witnesses.size() < limit && !frozen[dense_order.front()]) {
        freeze(dense_order.front());
    }
    if (graph.witnesses.size() == limit) {
        return graph;
    }

    const auto sparse_rank = marginal_ranks(c, sparse_order, &BuildCandidate::sparse);
    const auto dense_rank = marginal_ranks(c, dense_order, &BuildCandidate::dense);
    const auto layers = pareto_layers(c, dense_order, sparse_rank);
    while (graph.witnesses.size() < limit) {
        uint32_t best = 0;
        uint32_t best_layer = std::numeric_limits<uint32_t>::max();
        uint64_t best_separation = 0;
        for (uint64_t i = 0; i < c.size(); ++i) {
            if (frozen[i] || layers[i] > best_layer ||
                std::none_of(graph.legal[i].begin(), graph.legal[i].end(), [](const auto& r) {
                    return r.lo < r.hi;
                })) {
                continue;
            }
            uint64_t separation = std::numeric_limits<uint64_t>::max();
            for (auto w : graph.witnesses) {
                const auto gap = rank_gap(dense_rank[i], dense_rank[w]) +
                                 rank_gap(sparse_rank[i], sparse_rank[w]);
                separation = std::min(separation, gap);
            }
            if (layers[i] < best_layer || separation > best_separation ||
                (separation == best_separation && c[i].label < c[best].label)) {
                best = static_cast<uint32_t>(i);
                best_layer = layers[i];
                best_separation = separation;
            }
        }
        if (best_layer == std::numeric_limits<uint32_t>::max()) {
            break;
        }
        freeze(best);
    }
    return graph;
}
}  // namespace vsag::uhg_detail
