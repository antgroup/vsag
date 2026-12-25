// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vsag::gdaq {

constexpr uint8_t kMaxBits = 12;
using GroupCost = std::array<double, kMaxBits + 1>;

// Eight coordinates share one width, so each extra bit costs one byte per vector.
// Ascending widths and strict improvement reproduce the reference argmin tie break.
inline std::vector<uint8_t>
AllocateBits(const std::vector<GroupCost>& costs,
             const std::vector<uint8_t>& lower,
             const std::vector<uint8_t>& upper,
             uint64_t bytes) {
    if (lower.size() != costs.size() || upper.size() != costs.size() ||
        bytes > kMaxBits * costs.size()) {
        throw std::invalid_argument("invalid GDAQ bit budget or group count");
    }
    constexpr auto inf = std::numeric_limits<double>::infinity();
    std::vector<double> prev(bytes + 1, inf);
    std::vector<double> next(bytes + 1);
    std::vector<std::vector<uint8_t>> choices;
    choices.reserve(costs.size());
    prev[0] = 0;
    for (uint64_t i = 0; i < costs.size(); ++i) {
        if (upper[i] > kMaxBits || lower[i] > upper[i]) {
            throw std::invalid_argument("invalid GDAQ group bounds");
        }
        std::fill(next.begin(), next.end(), inf);
        choices.emplace_back(bytes + 1);
        for (uint8_t width = lower[i]; width <= upper[i]; ++width) {
            const double loss = costs[i][width];
            if (!std::isfinite(loss)) {
                continue;
            }
            for (uint64_t j = width; j <= bytes; ++j) {
                const double candidate = prev[j - width] + loss;
                if (candidate < next[j]) {
                    next[j] = candidate;
                    choices.back()[j] = width;
                }
            }
        }
        prev.swap(next);
    }
    if (!std::isfinite(prev[bytes])) {
        throw std::invalid_argument("infeasible GDAQ bit budget");
    }
    std::vector<uint8_t> widths(costs.size());
    for (uint64_t i = costs.size(); i > 0; --i) {
        widths[i - 1] = choices[i - 1][bytes];
        bytes -= widths[i - 1];
    }
    return widths;
}

}  // namespace vsag::gdaq
