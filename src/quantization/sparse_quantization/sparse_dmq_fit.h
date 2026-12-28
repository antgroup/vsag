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

// The fixed-size inference representation is a single shared book plus two
// FP32 affine coefficients and one byte per explicit value. Fit-only helpers.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vsag::hard_dmq {
constexpr int Z = 24, F = 10, T = 8;
constexpr int NC = Z * F * T;
using Book = std::array<float, 256>;

inline int
zbin(double x) {
    return std::clamp(int(x * Z), 0, Z - 1);
}
inline int
fbin(double df) {
    return std::clamp(int(std::log2(1 + df * 16384.0)) - 1, 0, F - 1);
}
inline int
tbin(double v) {
    return std::clamp(int(v * T), 0, T - 1);
}
inline int
key(double z, double freq, double rel) {
    return (zbin(z) * F + fbin(freq)) * T + tbin(rel);
}
struct Model {
    Book u{};
    std::array<float, NC> weight{};
    std::array<float, 255> cuts{};
    std::array<uint8_t, 65536> lookup{};
    int starts{1}, refine{0}, tail{0};
    void
    setup() {
        for (int k = 0; k < 255; k++) cuts[k] = (u[k] + u[k + 1]) * 0.5f;
        int k = 0;
        for (int j = 0; j < 65536; j++) {
            while (k < 255 && j / 65535.0 > cuts[k]) ++k;
            lookup[j] = k;
        }
    }
    int
    nearest(float v) const {
        int k = lookup[std::clamp(int(std::clamp(v, 0.f, 1.f) * 65535.f + .5f), 0, 65535)];
        if (k && v <= cuts[k - 1])
            --k;
        else if (k < 255 && v > cuts[k])
            ++k;
        return k;
    }
};
struct Encoded {
    float b = 0, a = 0;
    std::vector<uint8_t> code;
};
// Jointly choose origin and span during construction. The search is in
// normalized units. A coarse sweep scores candidate grids before local refit.
inline Encoded
encode(const float* x, const float* w, int n, const Model& model) {
    Encoded out{0, 0, std::vector<uint8_t>(n)};
    if (n == 0)
        return out;
    auto [l, r] = std::minmax_element(x, x + n);
    float span = *r - *l;
    out.b = *l;
    out.a = span;
    if (!(span > 0))
        return out;
    std::vector<float> z(n);
    for (int i = 0; i < n; i++) z[i] = (x[i] - *l) / span;
    double best = 1e100;
    // The min-max fit is the fallback for search(). A normalized trial can
    // have low loss but overflow when converted to the stored FP32 scale.
    float bestb = 0, besta = 1;
    constexpr int keep = 4;
    struct Trial {
        double loss{1e90};
        float b{}, a{};
    };
    std::array<Trial, keep> pool;
    // Choose the most compressed body that still contains the runner up.
    float runner = 0;
    for (int i = 0; i < n; i++)
        if (x + i != r)
            runner = std::max(runner, z[i]);
    const int body = 255 - model.tail;
    int anchor = body;
    while (anchor < 255 && model.u[body] / model.u[anchor + 1] + .001f >= runner) ++anchor;
    for (int s = 0; s < model.starts; s++) {
        const int target = anchor > body && (s % 5 == 4) ? anchor - 1 : anchor;
        const float range =
            model.starts > 1 ? (model.tail ? 10.f : (model.starts <= 17 ? 8.f : 22.f)) : 0.f;
        const float extra = range * s / std::max(1, model.starts - 1);
        const float a = (1.f / model.u[target]) * (255.f / (255.f - extra));
        float b = 1.f - a * model.u[target] + (s % 3 - 1) * (s ? 0.00064f : 0.f);
        double loss = 0;
        float inv = 1.f / a;
        for (int i = 0; i < n; i++) {
            int k = model.nearest((z[i] - b) * inv);
            double e = z[i] - (b + a * model.u[k]);
            loss += w[i] * e * e;
        }
        if (loss < pool.back().loss) {
            int p = keep - 1;
            while (p > 0 && loss < pool[p - 1].loss) {
                pool[p] = pool[p - 1];
                --p;
            }
            pool[p] = {loss, b, a};
        }
    }
    for (const auto& seed : pool) {
        if (seed.loss > 1e80)
            break;
        float a = seed.a, b = seed.b;
        double last = 1e99;
        for (int it = 0; it <= model.refine; it++) {
            double loss = 0, sw = 0, su = 0, sx = 0, suu = 0, sux = 0;
            float inv = 1.f / a;
            for (int i = 0; i < n; i++) {
                const double t = model.u[model.nearest((z[i] - b) * inv)], v = z[i], weight = w[i];
                const double err = v - (b + a * t);
                loss += weight * err * err;
                sw += weight;
                su += weight * t;
                sx += weight * v;
                suu += weight * t * t;
                sux += weight * v * t;
            }
            if (loss < best && std::isfinite(span * a) && std::isfinite(*l + span * b)) {
                best = loss;
                bestb = b;
                besta = a;
            }
            if (it >= model.refine || loss >= last - 1e-17)
                break;
            last = loss;
            double det = sw * suu - su * su;
            if (det <= 1e-15)
                break;
            double next = (sw * sux - su * sx) / det;
            if (!(next > .8 && next < 2.5))
                break;
            a = next;
            b = (sx - next * su) / sw;
        }
    }
    out.b = *l + span * bestb;
    out.a = span * besta;
    for (int i = 0; i < n; i++) out.code[i] = model.nearest((z[i] - bestb) / besta);
    return out;
}
}  // namespace vsag::hard_dmq

#include <limits>
#include <utility>
namespace vsag::hard_dmq {
// A construction-time table only. A pair is evaluated by the unmodified
// scorer as two postings of exactly the same query weight.
struct PairTable {
    struct Pair {
        float sum;
        uint8_t i, j;
    };
    std::vector<Pair> grid;
    explicit PairTable(const Model& m) {
        std::vector<Pair> sorted;
        for (int i = 0; i < 256; i++)
            for (int j = i; j < 256; j++)
                sorted.push_back({m.u[i] + m.u[j], uint8_t(i), uint8_t(j)});
        std::sort(sorted.begin(), sorted.end(), [](const Pair& a, const Pair& b) {
            if (a.sum != b.sum)
                return a.sum < b.sum;
            return a.i < b.i;
        });
        int k = 0;
        grid.reserve(131073);
        for (int i = 0; i <= 131072; ++i) {
            float x = i / 65536.f;
            while (k + 1 < int(sorted.size()) && x >= (sorted[k].sum + sorted[k + 1].sum) * .5f)
                ++k;
            grid.push_back(sorted[k]);
        }
    }
    const Pair&
    nearest(float x) const {
        return grid[int(std::clamp(x, 0.f, 2.f) * 65536.f + .5f)];
    }
};
struct Config {
    int trials = 0;
    float penalty = 1.f;
    float cap = .04f;
    int strict = 0;
};
struct Next {
    float b = 0, a = 0;
    std::vector<int16_t> primary, extra;
    int swaps = 0;
    double loss = 1e100;
};
struct Slot {
    float cost;
    int id;
};
inline Next
search(const float* x,
       const float* w,
       int n,
       const Model& model,
       const PairTable& table,
       const Config& cfg) {
    auto init = encode(x, w, n, model);
    Next best{init.b,
              init.a,
              std::vector<int16_t>(init.code.begin(), init.code.end()),
              std::vector<int16_t>(n, -1)};
    if (n < 2 || !(init.a > 0))
        return best;
    const auto extrema = std::minmax_element(x, x + n);
    const float lo = *extrema.first, hi = *extrema.second, span = hi - lo;
    std::vector<float> sorted(x, x + n);
    std::sort(sorted.begin(), sorted.end());
    std::vector<Slot> give, take;
    give.reserve(n);
    take.reserve(n);
    std::vector<int16_t> first(n), second(n);
    auto less = [](const Slot& a, const Slot& b) {
        return a.cost == b.cost ? a.id < b.id : a.cost < b.cost;
    };
    auto test = [&](float b, float a) {
        if (!(a >= std::numeric_limits<float>::min()) || !std::isfinite(a) || !std::isfinite(b))
            return;
        const float inv = 1.f / a;
        give.clear();
        take.clear();
        double loss = 0;
        for (int i = 0; i < n; i++) {
            float t = (x[i] - b) * inv;
            int code = model.nearest(t);
            first[i] = code;
            second[i] = -1;
            double err = x[i] - (double(b) + double(a) * model.u[code]);
            float old = float(w[i] * err * err);
            loss += old;
            if (cfg.strict)
                continue;
            if (std::abs(x[i]) <= span * cfg.cap) {
                give.push_back({cfg.penalty * w[i] * x[i] * x[i] - old, i});
            } else {
                const auto& pair = table.nearest((x[i] - 2 * b) * inv);
                double e = x[i] - (2. * b + double(a) * pair.sum);
                float gain = old - float(w[i] * e * e);
                if (gain > 0)
                    take.push_back({-gain, i});
            }
        }
        int used = 0;
        int max_pairs = std::min({int(give.size()), int(take.size()), n / 6, 16});
        if (max_pairs > 0) {
            std::partial_sort(give.begin(), give.begin() + max_pairs, give.end(), less);
            std::partial_sort(take.begin(), take.begin() + max_pairs, take.end(), less);
            for (int j = 0; j < max_pairs; j++) {
                double cost = give[j].cost + take[j].cost;
                if (cost >= 0)
                    break;
                loss += cost;
                int r = take[j].id;
                const auto& pair = table.nearest((x[r] - 2 * b) * inv);
                first[give[j].id] = -1;
                first[r] = pair.i;
                second[r] = pair.j;
                ++used;
            }
        }
        if (loss < best.loss)
            best = {b, a, first, second, used, loss};
    };
    test(init.b, init.a);
    // Allow a large token to occupy two slots, then calibrate the grid
    // around a smaller order statistic. Retest every coordinate, not just the tail.
    const int body = 255 - model.tail;
    int groups = cfg.strict ? 1 : std::min(9, std::max(1, n / 14));
    for (int drop = 0; drop < groups && cfg.trials; ++drop) {
        const float max = sorted[n - 1 - drop], run = sorted[n - 2 - drop];
        const float min = sorted[drop];
        float scale = max - min;
        if (scale < .33f * span)
            break;
        int anchor = body;
        while (anchor < 255 &&
               model.u[body] * scale / model.u[anchor + 1] + .001f * scale >= run - min)
            ++anchor;
        for (int k = 0; k < cfg.trials; k++) {
            int target = anchor;
            if (k % 5 == 1 && anchor > body)
                --target;
            if (k % 5 == 2 && anchor < 255)
                ++target;
            if (k % 5 == 3)
                target = body;
            if (k % 5 == 4 && anchor > body + 1)
                target -= 2;
            const float width = cfg.strict ? 18.f : 7.f;
            float a = scale / model.u[target] *
                      (1.f + width * ((k * 37) % cfg.trials) / (cfg.trials * 255.f));
            float b = max - a * model.u[target] + scale * ((k % 7) - 3) * .00046f;
            test(b, a);
        }
    }
    // Alternating assignment and weighted least squares with the correct
    // multiplicity in the intercept column. Empty slots have constant loss.
    for (int iter = 0; iter < 4; iter++) {
        double cc = 0, cv = 0, cx = 0, vv = 0, vx = 0;
        for (int i = 0; i < n; i++)
            if (best.primary[i] >= 0) {
                double c = 1, v = model.u[best.primary[i]];
                if (best.extra[i] >= 0) {
                    c = 2;
                    v += model.u[best.extra[i]];
                }
                double weight = w[i];
                cc += weight * c * c;
                cv += weight * c * v;
                cx += weight * c * x[i];
                vv += weight * v * v;
                vx += weight * v * x[i];
            }
        double det = cc * vv - cv * cv;
        if (det < 1e-15)
            break;
        double a = (cc * vx - cv * cx) / det, b = (cx - a * cv) / cc;
        double prev = best.loss;
        test(float(b), float(a));
        if (best.loss >= prev - 1e-17)
            break;
    }
    return best;
}
}  // namespace vsag::hard_dmq
