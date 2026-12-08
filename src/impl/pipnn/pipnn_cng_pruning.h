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

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include "typing.h"

namespace vsag {

// Alpha-CNG sync_prune and the full-row branch of InterInsert share the ordered greedy pass.
class PiPNNCNGPruner {
public:
    using Row = Vector<std::pair<float, uint32_t>>;

    explicit PiPNNCNGPruner(Allocator* allocator) : selected_(allocator), distances_(allocator) {
    }

    template <typename Distance>
    void
    Select(Row& pool, uint32_t limit, bool overflow, Distance distance) {
        constexpr float tau = 0.02F;
        constexpr uint32_t candidate_limit = 500;
        std::sort(pool.begin(), pool.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        const uint64_t count =
            overflow ? pool.size() : std::min<uint64_t>(pool.size(), candidate_limit);
        const uint32_t target = overflow ? limit : std::min(limit, uint32_t{35});
        // Bound per-worker memory for nonstandard large reverse degrees.
        const bool cache = count <= candidate_limit + 1;
        if (cache) {
            distances_.assign(count * (count > 0 ? count - 1 : 0) / 2,
                              std::numeric_limits<float>::quiet_NaN());
        }
        float alpha = 0.9F;
        for (;;) {
            selected_.clear();
            for (uint32_t i = 0; i < count && selected_.size() < limit; ++i) {
                const float source_distance = pool[i].first;
                const uint32_t candidate = pool[i].second;
                const float skip_below =
                    (alpha - 1) * source_distance / alpha + ((alpha + 1) / alpha) * tau;
                const bool occluded =
                    std::any_of(selected_.begin(), selected_.end(), [&](uint32_t j) {
                        const auto& [earlier_distance, earlier] = pool[j];
                        if (candidate == earlier) {
                            return true;
                        }
                        if (overflow && earlier_distance < skip_below) {
                            return false;
                        }
                        float pair;
                        if (cache) {
                            auto& stored = distances_[uint64_t{i} * (i - 1) / 2 + j];
                            if (std::isnan(stored)) {
                                stored = distance(earlier, candidate);
                            }
                            pair = stored;
                        } else {
                            pair = distance(earlier, candidate);
                        }
                        return source_distance > alpha * pair + (alpha + 1) * tau;
                    });
                if (not occluded) {
                    selected_.push_back(i);
                }
            }
            if (selected_.size() >= target || alpha >= 1.6F || selected_.size() == count) {
                return;
            }
            alpha += overflow ? 0.1F : 0.05F;
        }
    }

    [[nodiscard]] const Vector<uint32_t>&
    Selected() const {
        return selected_;
    }

    // InterInsert overwrites only the selected prefix. Slots after it remain live, including
    // repeated IDs if an old suffix entry moved into the prefix during repruning.
    void
    WritePrefix(const Row& pool, Row& destination) const {
        for (uint64_t i = 0; i < selected_.size(); ++i) {
            destination[i] = pool[selected_[i]];
        }
    }

private:
    Vector<uint32_t> selected_;
    Vector<float> distances_;
};

}  // namespace vsag
