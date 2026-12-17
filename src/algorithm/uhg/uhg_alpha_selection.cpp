// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <queue>
#include <utility>
#include <vector>

#include "uhg_legal_alpha.h"

namespace vsag::uhg_detail {
namespace {
bool
contains(const AlphaInterval& r, double alpha) {
    return (r.lo < alpha || (r.include_lo && r.lo == alpha)) &&
           (alpha < r.hi || (r.include_hi && alpha == r.hi));
}

const AlphaInterval*
component_at(const AlphaRanges& ranges, double alpha) {
    const auto it =
        std::lower_bound(ranges.begin(), ranges.end(), alpha, [](const AlphaInterval& r, double a) {
            return r.hi < a || (r.hi == a && !r.include_hi);
        });
    return it != ranges.end() && contains(*it, alpha) ? &*it : nullptr;
}

double
midpoint(double lo, double hi) {
    return lo + (hi - lo) * 0.5;
}

struct NarrowComponent {
    uint32_t candidate;
    AlphaInterval range;
    size_t first = 0;
    size_t past = 0;
};

void
add_narrow_samples(const WitnessGraph& graph,
                   const std::vector<double>& bounds,
                   size_t limit,
                   std::vector<AlphaSample>& samples) {
    std::vector<bool> witness(graph.legal.size());
    for (auto id : graph.witnesses) {
        witness[id] = true;
    }
    std::vector<NarrowComponent> narrow;
    for (size_t id = 0; id < graph.legal.size(); ++id) {
        if (witness[id]) {
            continue;
        }
        for (const auto& r : graph.legal[id]) {
            const double width = r.hi - r.lo;
            if (width <= 0 || width >= 0.1) {
                continue;
            }
            // Only an interior sample covers a positive-width component, including at 0 or 1.
            // Component [bounds[first], bounds[past]] covers open cells [first, past).
            size_t first = std::lower_bound(bounds.begin(), bounds.end(), r.lo) - bounds.begin();
            size_t past = std::lower_bound(bounds.begin(), bounds.end(), r.hi) - bounds.begin();
            narrow.push_back({static_cast<uint32_t>(id), r, first, past});
        }
    }

    struct Change {
        int64_t count = 0;
        long double width = 0;
    };
    std::vector<Change> changes(bounds.size());
    while (samples.size() < limit && !narrow.empty()) {
        std::fill(changes.begin(), changes.end(), Change{});
        for (const auto& c : narrow) {
            ++changes[c.first].count;
            --changes[c.past].count;
            const long double width = static_cast<long double>(c.range.hi) - c.range.lo;
            changes[c.first].width += width;
            changes[c.past].width -= width;
        }
        size_t best = 0;
        Change active, best_score;
        for (size_t i = 0; i + 1 < bounds.size(); ++i) {
            active.count += changes[i].count;
            active.width += changes[i].width;
            const double mid = midpoint(bounds[i], bounds[i + 1]);
            if (active.count <= 0 || !(bounds[i] < mid && mid < bounds[i + 1])) {
                continue;
            }
            if (active.count > best_score.count ||
                (active.count == best_score.count && active.width < best_score.width)) {
                best = i;
                best_score = active;
            }
        }
        if (best_score.count == 0) {
            break;
        }
        AlphaSample sample{midpoint(bounds[best], bounds[best + 1]), {}};
        narrow.erase(std::remove_if(narrow.begin(),
                                    narrow.end(),
                                    [&](const NarrowComponent& c) {
                                        if (c.first <= best && best < c.past) {
                                            sample.targets.push_back(c.candidate);
                                            return true;
                                        }
                                        return false;
                                    }),
                     narrow.end());
        samples.push_back(std::move(sample));
    }
}

void
fill_gaps(const std::vector<double>& bounds, size_t budget, std::vector<AlphaSample>& samples) {
    struct Gap {
        double lo;
        double hi;
        bool
        operator<(const Gap& other) const {
            const auto length = hi - lo;
            const auto other_length = other.hi - other.lo;
            return length == other_length ? lo > other.lo : length < other_length;
        }
    };
    std::priority_queue<Gap> gaps;
    auto push = [&](double lo, double hi) {
        const double mid = midpoint(lo, hi);
        if (lo < mid && mid < hi) {
            gaps.push({lo, hi});
        }
    };
    // A gap never crosses a legal-component endpoint. Every interior point of the gap has
    // the same eligible candidates. At most six initial samples need to be considered here.
    for (size_t i = 1; i < bounds.size(); ++i) {
        double lo = bounds[i - 1];
        const double hi = bounds[i];
        for (const auto& sample : samples) {
            if (lo < sample.alpha && sample.alpha < hi) {
                push(lo, sample.alpha);
                lo = sample.alpha;
            }
        }
        push(lo, hi);
    }
    while (samples.size() < budget && !gaps.empty()) {
        auto g = gaps.top();
        gaps.pop();
        const double mid = midpoint(g.lo, g.hi);
        samples.push_back({mid, {}});
        push(g.lo, mid);
        push(mid, g.hi);
    }
}
}  // namespace

std::vector<AlphaSample>
ChooseAlphas(const WitnessGraph& graph, uint64_t alpha_intervals) {
    const size_t budget = alpha_intervals + 1;
    if (graph.legal.empty()) {
        return {};
    }
    // The first construction witness is legal throughout [0, 1], so every open cell is
    // usable. Retain all other component endpoints to partition it into constant memberships.
    std::vector<double> bounds{0, 1};
    for (const auto& ranges : graph.legal) {
        for (const auto& r : ranges) {
            bounds.push_back(r.lo);
            bounds.push_back(r.hi);
        }
    }
    std::sort(bounds.begin(), bounds.end());
    bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
    std::vector<AlphaSample> samples{{0, {}}};
    if (budget > 1) {
        samples.push_back({1, {}});
    }
    if (samples.size() < budget) {
        add_narrow_samples(graph, bounds, std::min(budget, samples.size() + 4), samples);
    }
    auto by_alpha = [](const AlphaSample& a, const AlphaSample& b) { return a.alpha < b.alpha; };
    std::sort(samples.begin(), samples.end(), by_alpha);
    if (samples.size() < budget) {
        fill_gaps(bounds, budget, samples);
        std::sort(samples.begin(), samples.end(), by_alpha);
    }
    return samples;
}

std::vector<uint32_t>
SelectLegalNeighbors(const std::vector<BuildCandidate>& candidates,
                     const WitnessGraph& graph,
                     const std::vector<AlphaSample>& samples,
                     uint64_t per_alpha,
                     uint64_t max_degree,
                     AlphaSampling selection) {
    struct Ranked {
        uint32_t id;
        double distance;
        double mass;
    };
    std::vector<double> votes(candidates.size());
    std::vector<std::vector<uint32_t>> winners(samples.size());
    std::vector<Ranked> pool;
    pool.reserve(candidates.size());
    for (size_t j = 0; j < samples.size(); ++j) {
        const double alpha = samples[j].alpha;
        const double lo = j == 0 ? 0 : midpoint(samples[j - 1].alpha, alpha);
        const double hi = j + 1 == samples.size() ? 1 : midpoint(alpha, samples[j + 1].alpha);
        pool.clear();
        for (size_t id = 0; id < candidates.size(); ++id) {
            const auto* r = component_at(graph.legal[id], alpha);
            if (!r) {
                continue;
            }
            const auto& c = candidates[id];
            const auto distance = alpha * c.dense + (1 - alpha) * c.sparse;
            const auto mass = std::max(0.0, std::min(hi, r->hi) - std::max(lo, r->lo));
            pool.push_back({static_cast<uint32_t>(id), distance, mass});
        }
        const size_t keep = std::min<uint64_t>(per_alpha, pool.size());
        auto closer = [&](const Ranked& a, const Ranked& b) {
            return a.distance == b.distance ? candidates[a.id].label < candidates[b.id].label
                                            : a.distance < b.distance;
        };
        std::partial_sort(pool.begin(), pool.begin() + keep, pool.end(), closer);
        for (size_t k = 0; k < keep; ++k) {
            const auto& row = pool[k];
            if (selection == AlphaSampling::LEGAL_INTERVAL) {
                winners[j].push_back(row.id);
            }
            votes[row.id] += row.mass;
        }
    }

    if (selection == AlphaSampling::LEGAL_WEIGHTED) {
        return SelectPositiveNeighbors(candidates, votes, max_degree);
    }

    std::vector<double> lengths(candidates.size());
    std::vector<bool> chosen(candidates.size());
    std::vector<uint32_t> neighbors;
    auto add = [&](uint32_t id) {
        if (neighbors.size() < max_degree && !chosen[id]) {
            chosen[id] = true;
            neighbors.push_back(candidates[id].node);
        }
    };
    for (auto id : graph.witnesses) {
        add(id);
    }
    // A broad witness can win many samples. Reserve a winning *target* at each narrow sample.
    std::vector<size_t> target_at(candidates.size(), samples.size());
    for (size_t j = 0; j < samples.size(); ++j) {
        for (auto id : samples[j].targets) {
            target_at[id] = j;
        }
        for (auto id : winners[j]) {
            if (target_at[id] == j) {
                add(id);
                break;
            }
        }
    }
    for (size_t rank = 0; rank < 4; ++rank) {
        for (const auto& top : winners) {
            if (rank < top.size()) {
                add(top[rank]);
            }
        }
    }
    std::vector<uint32_t> remaining;
    for (size_t id = 0; id < candidates.size(); ++id) {
        if (!chosen[id]) {
            for (const auto& r : graph.legal[id]) {
                lengths[id] += r.hi - r.lo;
            }
            if (lengths[id] > 0) {
                remaining.push_back(static_cast<uint32_t>(id));
            }
        }
    }
    std::sort(remaining.begin(), remaining.end(), [&](uint32_t a, uint32_t b) {
        if (votes[a] != votes[b]) {
            return votes[a] > votes[b];
        }
        if (lengths[a] != lengths[b]) {
            return lengths[a] > lengths[b];
        }
        return candidates[a].label < candidates[b].label;
    });
    for (auto id : remaining) {
        add(id);
        if (neighbors.size() >= max_degree) {
            break;
        }
    }
    return neighbors;
}
}  // namespace vsag::uhg_detail
