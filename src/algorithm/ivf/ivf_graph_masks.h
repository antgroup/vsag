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

#include <atomic>
#include <cstdint>

#include "basic_types.h"
#include "common.h"
#include "container_types.h"
#include "vsag_exception.h"

namespace vsag {

class IVFGraphMasks {
public:
    IVFGraphMasks(uint64_t rows, uint64_t workers, Allocator* alloc)
        : rows_(rows),
          parallel_(workers > 1),
          allowed_((rows + 63) / 64, alloc),
          seen_(allowed_.size(), 0, alloc) {
        for (auto& word : allowed_) {
            word.store(0, std::memory_order_relaxed);
        }
    }

    void
    Allow(uint64_t id) {
        CHECK_ARGUMENT(id < rows_, "global graph ID out of bounds");
        auto& word = allowed_[id / 64];
        const auto bit = uint64_t{1} << (id % 64);
        // Distinct buckets can set different bits of one word or the same replica bit.
        // Future completion publishes the finished bitmap to the coordinator.
        if (parallel_) {
            word.fetch_or(bit, std::memory_order_relaxed);
        } else {
            word.store(word.load(std::memory_order_relaxed) | bit, std::memory_order_relaxed);
        }
    }

    uint64_t
    Count() const {
        uint64_t count = 0;
        for (const auto& word : allowed_) {
            count += __builtin_popcountll(word.load(std::memory_order_relaxed));
        }
        return count;
    }

    bool
    TryVisit(uint64_t id) {
        return Allowed(id) and Mark(seen_, id);
    }

    // Coordinator only, after Allow has finished. Skip whole words and preserve
    // ascending fallback order even when graph visits interleave with this scan.
    bool
    NextAllowed(uint64_t& cursor, InnerIdType& id) {
        while (cursor < rows_) {
            const auto index = cursor / 64;
            const auto suffix = ~uint64_t{0} << (cursor % 64);
            const auto candidates =
                allowed_[index].load(std::memory_order_relaxed) & ~seen_[index] & suffix;
            if (candidates != 0) {
                const auto bit = __builtin_ctzll(candidates);
                seen_[index] |= uint64_t{1} << bit;
                id = static_cast<InnerIdType>(index * 64 + bit);
                cursor = static_cast<uint64_t>(id) + 1;
                return true;
            }
            cursor = (index + 1) * 64;
        }
        cursor = rows_;
        return false;
    }

    bool
    TryBridge(uint64_t id) {
        // Eligibility is frozen before traversal, so bridges and scored IDs are
        // disjoint and can share the same visited bits.
        return !Allowed(id) and Mark(seen_, id);
    }

private:
    bool
    Allowed(uint64_t id) const {
        CHECK_ARGUMENT(id < rows_, "invalid global graph neighbor");
        return (allowed_[id / 64].load(std::memory_order_relaxed) >> (id % 64)) & 1;
    }

    static bool
    Mark(Vector<uint64_t>& words, uint64_t id) {
        auto& word = words[id / 64];
        const auto bit = uint64_t{1} << (id % 64);
        if (word & bit) {
            return false;
        }
        word |= bit;
        return true;
    }

    const uint64_t rows_;
    const bool parallel_;
    Vector<std::atomic<uint64_t>> allowed_;
    Vector<uint64_t> seen_;
};

}  // namespace vsag
