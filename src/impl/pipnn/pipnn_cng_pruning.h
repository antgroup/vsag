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

    explicit PiPNNCNGPruner(Allocator* allocator)
        : selected_(allocator), distances_(allocator), pair_keys_(allocator) {
    }

    template <typename Distance>
    void
    Select(Row& pool, uint32_t limit, bool overflow, Distance distance) {
        constexpr float tau = 0.02F;
        // Forward pruning considers the nearest 500. A full reverse row must offer every
        // incumbent plus the new edge, even for larger configured degrees. Cache all pairs
        // through 501 entries, then use the same bounded storage with tagged replacements.
        constexpr uint64_t candidate_limit = 500;
        constexpr uint64_t cache_capacity = candidate_limit * (candidate_limit + 1) / 2;
        std::sort(pool.begin(), pool.end());  // Resolve equal distances by local ID.
        const uint64_t count =
            overflow ? pool.size() : std::min<uint64_t>(pool.size(), candidate_limit);
        // Leave room for reverse edges at small degrees and keep the original target
        // at large degrees. Each pass can still select up to limit neighbors.
        const uint32_t target = overflow ? limit : std::min(limit / 2, uint32_t{35});
        const uint64_t pairs = count > 0 ? count * (count - 1) / 2 : 0;
        const bool tagged = pairs > cache_capacity;
        distances_.assign(std::min(pairs, cache_capacity), std::numeric_limits<float>::quiet_NaN());
        if (tagged) {
            pair_keys_.assign(cache_capacity, std::numeric_limits<uint64_t>::max());
        }
        float alpha = 0.9F;
        for (;;) {
            selected_.clear();
            for (uint32_t i = 0; i < count && selected_.size() < limit; ++i) {
                const float source_distance = pool[i].first;
                const uint32_t candidate = pool[i].second;
                // Squared L2 is not a metric. Both passes check the same exact predicate.
                const bool occluded =
                    std::any_of(selected_.begin(), selected_.end(), [&](uint32_t j) {
                        const auto earlier = pool[j].second;
                        if (candidate == earlier) {
                            return true;
                        }
                        const uint64_t key = uint64_t{i} * (i - 1) / 2 + j;
                        const auto slot = tagged ? key % cache_capacity : key;
                        auto& pair = distances_[slot];
                        if (std::isnan(pair) || (tagged && pair_keys_[slot] != key)) {
                            pair = distance(earlier, candidate);
                            if (tagged) {
                                pair_keys_[slot] = key;
                            }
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

    // A successful re-prune can free slots for subsequent incoming edges.
    void
    WriteSelected(const Row& pool, Row& destination) const {
        destination.clear();
        destination.reserve(selected_.size());
        for (const auto position : selected_) {
            destination.push_back(pool[position]);
        }
    }

private:
    Vector<uint32_t> selected_;
    Vector<float> distances_;
    Vector<uint64_t> pair_keys_;
};

}  // namespace vsag
