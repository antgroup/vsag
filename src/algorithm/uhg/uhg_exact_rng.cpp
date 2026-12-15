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

#include "uhg_exact_rng.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace vsag::uhg_detail {
namespace {
constexpr RngCut zero{0, 0, 1, 0};
constexpr RngCut one{1, 0, 0, 0};

uint64_t
bits(double x) {
    static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);
    uint64_t value;
    std::memcpy(&value, &x, sizeof(value));
    return value;
}

bool
finite(double x) {
    return ((bits(x) >> 52) & 2047) != 2047;
}

// An integer order key also orders subnormals in processes using DAZ/FTZ.
uint64_t
order_key(double x) {
    constexpr uint64_t sign = uint64_t{1} << 63;
    const uint64_t b = bits(x);
    if ((b & ~sign) == 0) {
        return sign;
    }
    return (b & sign) ? ~b : (b ^ sign);
}

int
compare_number(double x, double y) {
    const auto a = order_key(x), b = order_key(y);
    return (a > b) - (a < b);
}

bool
ordinary_operand(double x) {
    const auto b = bits(x);
    const auto exponent = (b >> 52) & 2047;
    return (b << 1) == 0 || (exponent >= 1023 - 400 && exponent <= 1023 + 400);
}

bool
ordinary_cut(const RngCut& c) {
    return ordinary_operand(c.left_hi) && ordinary_operand(c.left_lo) &&
           ordinary_operand(c.right_hi) && ordinary_operand(c.right_lo);
}

// A finite binary64 number is a signed integer significand * 2^(shift-1074).
// Cross products of two differences require at most eight signed products.
// Their magnitudes, in units of 2^-2148, fit in 4199 bits even at DBL_MAX.
using Magnitude = std::array<uint64_t, 66>;

void
add_word(Magnitude& sum, size_t word, uint64_t value) {
    while (value) {
        sum[word] += value;
        value = sum[word] < value;
        ++word;
    }
}

struct ProductSum {
    Magnitude positive{};
    Magnitude negative{};

    void
    add(double a, double b, bool subtract) {
        const uint64_t x = bits(a), y = bits(b);
        const auto ex = (x >> 52) & 2047, ey = (y >> 52) & 2047;
        constexpr uint64_t hidden = uint64_t{1} << 52;
        const uint64_t mx = (x & (hidden - 1)) | (ex ? hidden : 0);
        const uint64_t my = (y & (hidden - 1)) | (ey ? hidden : 0);
        if (!mx || !my) {
            return;
        }
        const auto shift = (ex ? ex - 1 : 0) + (ey ? ey - 1 : 0);
        const auto word = shift / 64, offset = shift % 64;
        // The upper halves are at most 21 bits, so the cross terms fit in 54 bits.
        constexpr uint64_t mask = 0xffffffff;
        const uint64_t low = (mx & mask) * (my & mask);
        const uint64_t cross = (mx >> 32) * (my & mask) + (mx & mask) * (my >> 32);
        const uint64_t middle = (low >> 32) + (cross & mask);
        const uint64_t lo = (low & mask) | (middle << 32);
        const uint64_t hi = (mx >> 32) * (my >> 32) + (cross >> 32) + (middle >> 32);
        auto& sum = (subtract != (((x ^ y) >> 63) != 0)) ? negative : positive;
        add_word(sum, word, lo << offset);
        if (offset == 0) {
            add_word(sum, word + 1, hi);
        } else {
            add_word(sum, word + 1, (hi << offset) | (lo >> (64 - offset)));
            add_word(sum, word + 2, hi >> (64 - offset));
        }
    }

    void
    difference_product(double a, double b, double c, double d, bool subtract) {
        add(a, c, subtract);
        add(a, d, !subtract);
        add(b, c, !subtract);
        add(b, d, subtract);
    }

    int
    sign() const {
        for (size_t i = positive.size(); i-- > 0;) {
            if (positive[i] != negative[i]) {
                return positive[i] > negative[i] ? 1 : -1;
            }
        }
        return 0;
    }
};

struct Line {
    double sparse, dense;
};

struct OpenRange {
    RngCut lo, hi;
    bool include_lo, include_hi;
};

// At an endpoint the sign is obtained directly from the two binary64 inputs.
// At a genuine crossing the exact root is |s1-s2|/(|s1-s2| + |d1-d2|).
RngCut
crossing(Line x, Line y) {
    const int at_zero = compare_number(x.sparse, y.sparse);
    const int at_one = compare_number(x.dense, y.dense);
    if (at_zero == 0) {
        return zero;
    }
    if (at_one == 0) {
        return one;
    }
    return {at_zero > 0 ? x.sparse : y.sparse,
            at_zero > 0 ? y.sparse : x.sparse,
            at_one > 0 ? x.dense : y.dense,
            at_one > 0 ? y.dense : x.dense};
}

std::optional<OpenRange>
strictly_closer(Line a, Line b) {
    const bool left = compare_number(a.sparse, b.sparse) < 0;
    const bool right = compare_number(a.dense, b.dense) < 0;
    if (!left && !right) {
        return std::nullopt;
    }
    if (left && right) {
        return OpenRange{zero, one, true, true};
    }
    const auto root = crossing(a, b);
    if (left) {
        return OpenRange{zero, root, true, false};
    }
    return OpenRange{root, one, false, true};
}

std::optional<OpenRange>
overlap(OpenRange a, const OpenRange& b) {
    const auto lo_cmp = CompareRngCuts(a.lo, b.lo);
    const auto hi_cmp = CompareRngCuts(a.hi, b.hi);
    if (lo_cmp < 0) {
        a.lo = b.lo;
        a.include_lo = b.include_lo;
    } else if (lo_cmp == 0) {
        a.include_lo &= b.include_lo;
    }
    if (hi_cmp > 0) {
        a.hi = b.hi;
        a.include_hi = b.include_hi;
    } else if (hi_cmp == 0) {
        a.include_hi &= b.include_hi;
    }
    // Strict affine predicates cannot hold only at an isolated alpha.
    if (CompareRngCuts(a.lo, a.hi) >= 0) {
        return std::nullopt;
    }
    return a;
}

struct Change {
    uint32_t atom;
    uint32_t from, to;
    bool added;
};

struct Constraint {
    uint32_t from, to;
    OpenRange interval;
};

struct DistanceOrder {
    int8_t left = 0, right = 0;
    uint32_t crossing_atom = 0;

    int
    at(uint32_t atom) const {
        if (left == right || atom < crossing_atom) {
            return left;
        }
        return atom > crossing_atom ? right : 0;
    }
};

uint32_t
cut_index(const std::vector<RngCut>& cuts, const RngCut& cut) {
    const auto it =
        std::lower_bound(cuts.begin(), cuts.end(), cut, [](const auto& a, const auto& b) {
            return CompareRngCuts(a, b) < 0;
        });
    return static_cast<uint32_t>(it - cuts.begin());
}

// Discard construction events which do not change the final neighbor set.
void
compress_cuts(RngRow& row) {
    std::vector<uint8_t> used(row.cuts.size());
    used.front() = used.back() = 1;
    for (const auto& edge : row.edges) {
        for (auto span : edge.spans) {
            used[span.first / 2] = 1;
            used[span.last / 2 + span.last % 2] = 1;
        }
    }
    std::vector<uint32_t> remap(row.cuts.size());
    size_t next = 0;
    for (size_t i = 0; i < used.size(); ++i) {
        if (used[i]) {
            remap[i] = static_cast<uint32_t>(next);
            row.cuts[next++] = row.cuts[i];
        }
    }
    row.cuts.resize(next);
    for (auto& edge : row.edges) {
        for (auto& span : edge.spans) {
            span.first = 2 * remap[span.first / 2] + span.first % 2;
            span.last = 2 * remap[span.last / 2 + span.last % 2] - span.last % 2;
        }
    }
}

std::vector<BuildCandidate>
canonical_candidates(const std::vector<BuildCandidate>& candidates) {
    auto pool = candidates;
    std::sort(
        pool.begin(), pool.end(), [](const auto& a, const auto& b) { return a.node < b.node; });
    for (size_t i = 0; i < pool.size(); ++i) {
        const auto& c = pool[i];
        if (!finite(c.dense) || !finite(c.sparse)) {
            throw std::invalid_argument("non-finite RNG center distance");
        }
        if (i && c.node == pool[i - 1].node &&
            (c.label != pool[i - 1].label || compare_number(c.dense, pool[i - 1].dense) != 0 ||
             compare_number(c.sparse, pool[i - 1].sparse) != 0)) {
            throw std::invalid_argument("inconsistent duplicate RNG candidate");
        }
    }
    pool.erase(std::unique(pool.begin(),
                           pool.end(),
                           [](const auto& a, const auto& b) { return a.node == b.node; }),
               pool.end());
    return pool;
}

// Compare two scores with integer weights. Even a grid such as 1/7 can put
// two binary64 distance lines exactly level. Resolve ambiguous signs without
// first rounding alpha or either weighted sum.
int
grid_order(Line a, Line b, uint32_t k, uint32_t steps) {
    if (k == 0) {
        return compare_number(a.sparse, b.sparse);
    }
    const auto dense = compare_number(a.dense, b.dense);
    if (k == steps) {
        return dense;
    }
    const auto sparse = compare_number(a.sparse, b.sparse);
    if (!dense || !sparse || dense == sparse) {
        return dense ? dense : sparse;
    }
    const double wd = k, ws = steps - k;
    if (ordinary_operand(a.dense) && ordinary_operand(b.dense) && ordinary_operand(a.sparse) &&
        ordinary_operand(b.sparse)) {
        // Both positive magnitudes are normal here. Each has at most two
        // roundings; near cancellation falls through to the exact predicate.
        const double d = dense > 0 ? (a.dense - b.dense) * wd : (b.dense - a.dense) * wd;
        const double s = sparse > 0 ? (a.sparse - b.sparse) * ws : (b.sparse - a.sparse) * ws;
        constexpr double margin = 1 + 8 * std::numeric_limits<double>::epsilon();
        if (d > margin * s) {
            return dense;
        }
        if (s > margin * d) {
            return sparse;
        }
    }
    ProductSum sum;
    sum.add(a.dense, wd, false);
    sum.add(b.dense, wd, true);
    sum.add(a.sparse, ws, false);
    sum.add(b.sparse, ws, true);
    return sum.sign();
}

// X = D_k(u,v), Y = D_k(w,v). Using |Y| keeps a larger r from making
// occlusion easier for negative 1-IP distances. A strict test preserves ties.
// Exact fallback: X > b*Y + (r+1)*tau for BOTH b=r and b=2-r.
// Integer coefficients include the grid and ppm denominators (all < 6e7).
bool
cng_blocks_exact(Line x, Line y, uint32_t k, uint32_t steps, uint32_t r, double tau) {
    const double wd = k, ws = steps - k;
    const auto exceeds = [&](uint32_t b) {
        ProductSum sum;
        sum.add(x.dense, wd * kCngScale, false);
        sum.add(x.sparse, ws * kCngScale, false);
        sum.add(y.dense, wd * b, true);
        sum.add(y.sparse, ws * b, true);
        sum.add(tau, steps * (r + kCngScale), true);
        return sum.sign() > 0;
    };
    return exceeds(r) && (r == kCngScale || exceeds(2 * kCngScale - r));
}

// For one fixed witness the blocked coefficients form a prefix, even though
// the FINAL greedy neighbor sets need not be nested as r increases.
uint32_t
cng_blockers(Line x, Line y, uint32_t k, const GridCngOptions& options) {
    const auto steps = options.alpha_slots - 1;
    if (grid_order(y, x, k, steps) >= 0) {
        return 0;
    }
    const auto& rates = options.alpha_r_ppm;
    const double tau = options.tau;
    const bool ordinary = ordinary_operand(x.dense) && ordinary_operand(x.sparse) &&
                          ordinary_operand(y.dense) && ordinary_operand(y.sparse) &&
                          ordinary_operand(tau);
    double gap = 0, scale = 0, error = 0;
    if (ordinary) {
        const double wd = k, ws = steps - k;
        const double xd = x.dense * wd, xs = x.sparse * ws;
        const double yd = y.dense * wd, ys = y.sparse * ws;
        const double t = tau * steps;
        gap = kCngScale * ((xd + xs) - (yd + ys) - 2 * t);
        scale = std::abs(yd + ys) + t;
        // Bound cancellation by the original operands, including both channels.
        constexpr double eps = 64 * std::numeric_limits<double>::epsilon();
        error =
            eps * kCngScale * (std::abs(xd) + std::abs(xs) + std::abs(yd) + std::abs(ys) + 3 * t);
    }
    const auto blocked = [&](uint32_t ppm) {
        const auto residual = gap - (ppm - kCngScale) * scale;
        if (ordinary && std::abs(residual) > error) {
            return residual > 0;
        }
        return cng_blocks_exact(x, y, k, steps, ppm, tau);
    };
    if (!options.by_slot_ppm.empty()) {
        // A fixed schedule uses only one temporary bit, independent of table size.
        return blocked(options.by_slot_ppm[k]) ? 1U : 0U;
    }
    const auto stop = std::partition_point(rates.begin(), rates.end(), blocked);
    const auto length = stop - rates.begin();
    return static_cast<uint32_t>((uint64_t{1} << length) - 1);
}

uint32_t
choose_cng_rate(const GridCngOptions& options, const std::array<uint32_t, 32>& degrees) {
    const auto& rates = options.alpha_r_ppm;
    uint32_t best = 0;
    for (uint32_t j = 0; j < rates.size(); ++j) {
        if (degrees[j] >= options.target_degree) {
            return j;
        }
        if (degrees[j] > degrees[best]) {
            best = j;
        }
    }
    return best;
}

// Match binary64 queries against the rounded midpoints. At a midpoint the
// higher slot wins, including non-dyadic boundaries such as 1/14 and 1/40.
template <uint32_t Steps>
uint32_t
nearest_grid_slot(double alpha) {
    static constexpr auto midpoints = [] {
        std::array<double, Steps> cuts{};
        for (uint32_t i = 0; i < Steps; ++i) {
            cuts[i] = (2 * i + 1) / (2.0 * Steps);
        }
        return cuts;
    }();
    return static_cast<uint32_t>(std::upper_bound(midpoints.begin(), midpoints.end(), alpha) -
                                 midpoints.begin());
}

}  // namespace

bool
GridCngOptions::IsValid() const {
    if (alpha_r_ppm.empty() || alpha_r_ppm.size() > 32 || target_degree == 0 || !finite(tau) ||
        compare_number(tau, 0) < 0 ||
        (alpha_slots != kGridCng8Slots && alpha_slots != kGridRngSteps + 1) ||
        (!by_slot_ppm.empty() && by_slot_ppm.size() != alpha_slots)) {
        return false;
    }
    uint32_t previous = 0;
    for (auto r : alpha_r_ppm) {
        if (r < kCngScale || r >= 2 * kCngScale || r <= previous) {
            return false;
        }
        previous = r;
    }
    return std::all_of(by_slot_ppm.begin(), by_slot_ppm.end(), [&](uint32_t r) {
        return std::binary_search(alpha_r_ppm.begin(), alpha_r_ppm.end(), r);
    });
}

bool
GridCngOptions::operator==(const GridCngOptions& other) const {
    return alpha_r_ppm == other.alpha_r_ppm && compare_number(tau, other.tau) == 0 &&
           target_degree == other.target_degree && by_slot_ppm == other.by_slot_ppm &&
           alpha_slots == other.alpha_slots;
}

bool
ValidRngCut(const RngCut& cut) {
    return finite(cut.left_hi) && finite(cut.left_lo) && finite(cut.right_hi) &&
           finite(cut.right_lo) && compare_number(cut.left_hi, cut.left_lo) >= 0 &&
           compare_number(cut.right_hi, cut.right_lo) >= 0 &&
           (compare_number(cut.left_hi, cut.left_lo) > 0 ||
            compare_number(cut.right_hi, cut.right_lo) > 0);
}

int
CompareRngCuts(const RngCut& a, const RngCut& b) {
    const bool a_zero = compare_number(a.left_hi, a.left_lo) == 0;
    const bool b_zero = compare_number(b.left_hi, b.left_lo) == 0;
    if (a_zero || b_zero) {
        return int(b_zero) - int(a_zero);
    }
    const bool a_one = compare_number(a.right_hi, a.right_lo) == 0;
    const bool b_one = compare_number(b.right_hi, b.right_lo) == 0;
    if (a_one || b_one) {
        return int(a_one) - int(b_one);
    }
    if (bits(a.left_hi) == bits(b.left_hi) && bits(a.left_lo) == bits(b.left_lo) &&
        bits(a.right_hi) == bits(b.right_hi) && bits(a.right_lo) == bits(b.right_lo)) {
        return 0;
    }
    if (ordinary_cut(a) && ordinary_cut(b)) {
        // In this exponent range every nonzero difference and product is normal.
        // Each nonnegative cross product has just three roundings. A difference
        // beyond eight epsilons decides its sign; close cases use exact limbs.
        constexpr double margin = 1 + 8 * std::numeric_limits<double>::epsilon();
        const double ab = (a.left_hi - a.left_lo) * (b.right_hi - b.right_lo);
        const double ba = (b.left_hi - b.left_lo) * (a.right_hi - a.right_lo);
        if (ab > margin * ba) {
            return 1;
        }
        if (ba > margin * ab) {
            return -1;
        }
    }
    ProductSum sum;
    sum.difference_product(a.left_hi, a.left_lo, b.right_hi, b.right_lo, false);
    sum.difference_product(b.left_hi, b.left_lo, a.right_hi, a.right_lo, true);
    return sum.sign();
}

uint32_t
LocateRngCell(const std::vector<RngCut>& cuts, const RngCut& alpha) {
    if (cuts.size() < 2 || !ValidRngCut(alpha)) {
        throw std::invalid_argument("invalid RNG cut table or query alpha");
    }
    const uint32_t next = cut_index(cuts, alpha);
    if (next >= cuts.size()) {
        throw std::invalid_argument("query alpha lies outside RNG cut table");
    }
    const bool between = CompareRngCuts(cuts[next], alpha) != 0;
    if (next == 0 && between) {
        throw std::invalid_argument("query alpha lies outside RNG cut table");
    }
    return 2 * next - between;
}

uint32_t
LocateRngCell(const std::vector<RngCut>& cuts, double alpha) {
    return LocateRngCell(cuts, RngCut{alpha, 0, 1, alpha});
}

bool
RngEdgeActive(const std::vector<RngSpan>& spans, uint32_t cell) {
    const auto it =
        std::lower_bound(spans.begin(), spans.end(), cell, [](RngSpan span, uint32_t key) {
            return span.last < key;
        });
    return it != spans.end() && it->first <= cell;
}

RngRow
BuildExactRngRow(const std::vector<BuildCandidate>& candidates, const PairDistance& distance) {
    auto pool = canonical_candidates(candidates);
    const size_t n = pool.size();
    if (n &&
        (n > std::numeric_limits<uint32_t>::max() || n > std::numeric_limits<size_t>::max() / n)) {
        throw std::length_error("RNG candidate pool is too large");
    }
    RngRow row{{zero, one}, {}};
    std::vector<Line> center;
    for (const auto& c : pool) {
        center.push_back({c.sparse, c.dense});
        row.edges.push_back({c.node, {}});
    }
    std::vector<Constraint> constraints;
    auto add_arc = [&](uint32_t w, uint32_t v, Line between) {
        const auto first = strictly_closer(center[w], center[v]);
        const auto second = strictly_closer(between, center[v]);
        if (first && second) {
            if (auto common = overlap(*first, *second)) {
                constraints.push_back({w, v, *common});
                row.cuts.push_back(common->lo);
                row.cuts.push_back(common->hi);
            }
        }
    };
    std::vector<DistanceOrder> order(n * n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const auto a = center[i], b = center[j];
            auto& cmp = order[i * n + j];
            cmp.left = compare_number(a.sparse, b.sparse);
            cmp.right = compare_number(a.dense, b.dense);
            if (cmp.left != cmp.right) {
                row.cuts.push_back(crossing(a, b));
            }
            if (!cmp.left && !cmp.right) {
                continue;  // neither direction can ever be strictly nearer
            }
            const auto [dense, sparse] = distance(pool[i].node, pool[j].node);
            if (!finite(dense) || !finite(sparse)) {
                throw std::invalid_argument("non-finite RNG pair distance");
            }
            add_arc(i, j, {sparse, dense});
            add_arc(j, i, {sparse, dense});
        }
    }
    std::sort(row.cuts.begin(), row.cuts.end(), [](const auto& a, const auto& b) {
        return CompareRngCuts(a, b) < 0;
    });
    row.cuts.erase(
        std::unique(row.cuts.begin(),
                    row.cuts.end(),
                    [](const auto& a, const auto& b) { return CompareRngCuts(a, b) == 0; }),
        row.cuts.end());
    if (row.cuts.size() > std::numeric_limits<uint32_t>::max() / 2 + size_t{1}) {
        throw std::length_error("too many RNG cut atoms");
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            auto& cmp = order[i * n + j];
            if (cmp.left != cmp.right) {
                cmp.crossing_atom = 2 * cut_index(row.cuts, crossing(center[i], center[j]));
            }
        }
    }
    std::vector<Change> events;
    for (const auto& arc : constraints) {
        const auto& r = arc.interval;
        const auto first = 2 * cut_index(row.cuts, r.lo) + !r.include_lo;
        const auto last = 2 * cut_index(row.cuts, r.hi) - !r.include_hi;
        events.push_back({first, arc.from, arc.to, true});
        const auto domain_end = 2 * (row.cuts.size() - 1);
        if (last < domain_end) {
            events.push_back({last + 1, arc.from, arc.to, false});
        }
    }
    std::sort(
        events.begin(), events.end(), [](const auto& a, const auto& b) { return a.atom < b.atom; });
    std::vector<uint8_t> present(n * n), kept(n, 1), queued(n);
    std::vector<uint32_t> blockers(n), run_start(n);
    // All candidates initially survive on the empty DAG. Each event batch
    // installs the new DAG, then propagates flips in its topological order.
    for (size_t i = 0; i < events.size();) {
        const auto atom = events[i].atom;
        auto farther = [&](uint32_t a, uint32_t b) {
            const int cmp = a <= b ? order[a * n + b].at(atom) : -order[b * n + a].at(atom);
            return cmp ? cmp > 0 : pool[a].label > pool[b].label;
        };
        std::priority_queue<uint32_t, std::vector<uint32_t>, decltype(farther)> dirty(farther);
        auto enqueue = [&](uint32_t v) {
            if (!queued[v]) {
                dirty.push(v);
                queued[v] = 1;
            }
        };
        while (i < events.size() && events[i].atom == atom) {
            const auto event = events[i++];
            present[size_t(event.from) * n + event.to] = event.added;
            if (kept[event.from]) {
                if (event.added) {
                    ++blockers[event.to];
                } else {
                    --blockers[event.to];
                }
                enqueue(event.to);
            }
        }
        while (!dirty.empty()) {
            const auto v = dirty.top();
            dirty.pop();
            queued[v] = 0;
            const bool keep = blockers[v] == 0;
            if (keep == bool(kept[v])) {
                continue;
            }
            kept[v] = keep;
            if (keep) {
                run_start[v] = atom;
            } else if (run_start[v] < atom) {
                row.edges[v].spans.push_back({run_start[v], atom - 1});
            }
            for (size_t w = 0; w < n; ++w) {
                if (present[size_t(v) * n + w]) {
                    if (keep) {
                        ++blockers[w];
                    } else {
                        --blockers[w];
                    }
                    enqueue(w);
                }
            }
        }
    }
    const auto last = static_cast<uint32_t>(2 * (row.cuts.size() - 1));
    for (size_t v = 0; v < n; ++v) {
        if (kept[v]) {
            row.edges[v].spans.push_back({run_start[v], last});
        }
    }
    row.edges.erase(
        std::remove_if(
            row.edges.begin(), row.edges.end(), [](const auto& e) { return e.spans.empty(); }),
        row.edges.end());
    compress_cuts(row);
    return row;
}

void
ExpandGridCandidates(std::vector<std::vector<uint32_t>>& rows, uint64_t budget) {
    if (rows.size() >= UINT32_MAX) {
        throw std::invalid_argument("too many grid RNG centers");
    }
    const size_t n = rows.size();
    std::vector<uint32_t> incoming(n), original_size(n), order(n);
    for (uint32_t u = 0; u < n; ++u) {
        auto& row = rows[u];
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
        for (auto v : row) {
            if (v >= n || v == u) {
                throw std::invalid_argument("invalid grid RNG candidate");
            }
            ++incoming[v];
        }
        original_size[u] = row.size();
    }
    // An oversubscribed hub gives priority to sources that are rarely nominated.
    // Freeze both counts and row prefixes so additions never propagate a second hop.
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](uint32_t u, uint32_t v) {
        return incoming[u] != incoming[v] ? incoming[u] < incoming[v] : u < v;
    });
    for (auto u : order) {
        for (uint32_t j = 0; j < original_size[u]; ++j) {
            const auto v = rows[u][j];
            auto& target = rows[v];
            if (target.size() - original_size[v] < budget &&
                !std::binary_search(target.begin(), target.begin() + original_size[v], u)) {
                target.push_back(u);
            }
        }
    }
}

uint32_t
GridRngSlot(double alpha, uint32_t slots) {
    if (!finite(alpha) || compare_number(alpha, 0) < 0 || compare_number(alpha, 1) > 0) {
        throw std::invalid_argument("invalid grid RNG query alpha");
    }
    if (slots == kGridRngSteps + 1) {
        return nearest_grid_slot<kGridRngSteps>(alpha);
    }
    if (slots == kGridCng8Slots) {
        return nearest_grid_slot<kGridCng8Slots - 1>(alpha);
    }
    throw std::invalid_argument("invalid grid RNG slot count");
}

GridRngRow
BuildGridRngRow(const std::vector<BuildCandidate>& candidates,
                const PairDistance& distance,
                uint32_t candidates_per_alpha,
                const GridCngOptions* cng,
                GridCngChoices* chosen) {
    if (cng && !cng->IsValid()) {
        throw std::invalid_argument("invalid grid CNG options");
    }
    if (chosen) {
        chosen->fill(kCngScale);
    }
    // Capture the denominator before simplifying the original RNG predicate.
    const auto steps = cng ? cng->alpha_slots - 1 : kGridRngSteps;
    if (cng && cng->alpha_r_ppm.size() == 1 && cng->alpha_r_ppm.front() == kCngScale &&
        compare_number(cng->tau, 0) == 0) {
        cng = nullptr;
    }
    const auto pool = canonical_candidates(candidates);
    const size_t n = pool.size();
    std::vector<Line> center;
    center.reserve(n);
    for (const auto& c : pool) {
        center.push_back({c.sparse, c.dense});
    }

    // Only pairs that actually witness a nearer retained candidate need a
    // vector distance. Reuse those distances in both directions and all slots.
    std::unordered_map<uint64_t, Line> pairs;
    auto pair = [&](size_t a, size_t b) {
        const auto lo = std::min(pool[a].node, pool[b].node);
        const auto hi = std::max(pool[a].node, pool[b].node);
        const auto key = (uint64_t{lo} << 32) | hi;
        auto [it, added] = pairs.try_emplace(key);
        if (added) {
            const auto [dense, sparse] = distance(lo, hi);
            if (!finite(dense) || !finite(sparse)) {
                throw std::invalid_argument("non-finite grid RNG pair distance");
            }
            it->second = {sparse, dense};
        }
        return it->second;
    };

    std::vector<size_t> order(n), kept;
    std::iota(order.begin(), order.end(), size_t{0});
    kept.reserve(n);
    std::vector<uint32_t> masks(n);
    // Each bit tracks one independent greedy run. Only the chosen column for
    // the current weight is folded into the existing per-neighbor on-disk mask.
    std::vector<uint32_t> membership(cng ? n : 0);
    const bool fixed = cng && !cng->by_slot_ppm.empty();
    const auto levels = cng && !fixed ? cng->alpha_r_ppm.size() : 0;
    const auto all = fixed ? 1U : static_cast<uint32_t>((uint64_t{1} << levels) - 1);
    for (uint32_t k = 0; k <= steps; ++k) {
        std::array<uint32_t, 32> degrees{};
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto cmp = grid_order(center[a], center[b], k, steps);
            return cmp != 0 ? cmp < 0 : pool[a].label < pool[b].label;
        });
        kept.clear();
        // Limit candidate rank, never the number of retained edges. Include every
        // tie at the cutoff. Later groups cannot occlude an earlier neighbor.
        const size_t limit =
            candidates_per_alpha == 0 ? n : std::min<size_t>(n, candidates_per_alpha);
        for (size_t first = 0; first < limit;) {
            // Members of the same score group must not occlude each other.
            const size_t nearer_count = kept.size();
            size_t end = first + 1;
            while (end < n && grid_order(center[order[first]], center[order[end]], k, steps) == 0) {
                ++end;
            }
            for (size_t i = first; i < end; ++i) {
                const auto v = order[i];
                if (cng) {
                    uint32_t alive = all;
                    for (uint64_t j = 0; j < nearer_count && alive != 0; ++j) {
                        const auto w = kept[j];
                        if ((alive & membership[w]) != 0) {
                            const auto blocked = cng_blockers(center[v], pair(w, v), k, *cng);
                            alive &= ~(membership[w] & blocked);
                        }
                    }
                    if (alive != 0) {
                        membership[v] = alive;
                        kept.push_back(v);
                        for (uint32_t j = 0; j < levels; ++j) {
                            degrees[j] += (alive >> j) & 1U;
                        }
                    }
                    continue;
                }
                const auto occludes = [&](size_t w) {
                    return grid_order(pair(w, v), center[v], k, steps) < 0;
                };
                if (std::none_of(kept.begin(), kept.begin() + nearer_count, occludes)) {
                    kept.push_back(v);
                    masks[v] |= uint32_t{1} << k;
                }
            }
            first = end;
        }
        if (cng) {
            const auto selected = fixed ? 0 : choose_cng_rate(*cng, degrees);
            if (chosen) {
                (*chosen)[k] = fixed ? cng->by_slot_ppm[k] : cng->alpha_r_ppm[selected];
            }
            for (const auto v : kept) {
                if (membership[v] & (uint32_t{1} << selected)) {
                    masks[v] |= uint32_t{1} << k;
                }
            }
        }
    }

    GridRngRow row;
    row.reserve(std::count_if(masks.begin(), masks.end(), [](uint32_t mask) { return mask != 0; }));
    for (size_t i = 0; i < n; ++i) {
        if (masks[i]) {
            row.push_back({pool[i].node, masks[i]});
        }
    }
    return row;
}

}  // namespace vsag::uhg_detail
