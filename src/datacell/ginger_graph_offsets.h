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

// Adapted from Google Ginger's graph/compressed_offsets.h (google/ginger
// a340425, Copyright 2026 Google LLC, Apache-2.0). Uses the VSAG allocator,
// unsigned offsets and alignment-safe loads. Only the in-memory layout changes.

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#include "common.h"
#include "container_types.h"

namespace vsag {

class GingerGraphOffsets {
public:
    explicit GingerGraphOffsets(Allocator* allocator) : storage_(allocator) {
        CHECK_ARGUMENT(allocator != nullptr, "missing graph offsets allocator");
    }

    // The alignment adjustment belongs to a specific allocation.
    GingerGraphOffsets(const GingerGraphOffsets&) = delete;
    GingerGraphOffsets&
    operator=(const GingerGraphOffsets&) = delete;

    // Input includes the final offset. Build into a fresh allocation so failures
    // cannot invalidate ranges from the previous assignment.
    void
    Assign(const Vector<uint64_t>& offsets) {
        CHECK_ARGUMENT(not offsets.empty() and std::is_sorted(offsets.begin(), offsets.end()),
                       "graph offsets must be nonempty and nondecreasing");
        const uint64_t count = offsets.size();
        const uint64_t blocks = (count - 1) / BLOCK_SIZE + 1;
        const bool narrow = offsets.back() <= std::numeric_limits<uint32_t>::max();
        const auto flat_bytes = count * (narrow ? sizeof(uint32_t) : sizeof(uint64_t));
        const auto block_bytes = blocks * CACHE_LINE;
        bool use_blocks = block_bytes < flat_bytes;
        for (uint64_t i = 0; use_blocks and i < count; i += BLOCK_SIZE) {
            const auto last = std::min(i + BLOCK_SIZE, count - 1);
            use_blocks = offsets[last] - offsets[i] <= std::numeric_limits<uint16_t>::max();
        }

        const auto bytes = use_blocks ? block_bytes + CACHE_LINE - 1 : flat_bytes;
        Vector<uint8_t> next(bytes, storage_.get_allocator());
        uint64_t padding = 0;
        if (use_blocks) {
            // AllocatorWrapper<uint8_t> need not give cache-line-aligned memory.
            const auto misalignment = reinterpret_cast<uintptr_t>(next.data()) % CACHE_LINE;
            padding = (CACHE_LINE - misalignment) % CACHE_LINE;
            for (uint64_t b = 0; b < blocks; ++b) {
                auto* block = next.data() + padding + b * CACHE_LINE;
                const auto first = b * BLOCK_SIZE;
                const auto base = offsets[first];
                std::memcpy(block, &base, sizeof(base));
                // Include the next block's base as the last displacement, so
                // even Range(27) needs only this cache line. Repeat the terminal
                // offset for any unused slots of the last block.
                for (uint64_t j = 0; j < BLOCK_SIZE; ++j) {
                    const auto index = std::min(first + j + 1, count - 1);
                    const auto delta = static_cast<uint16_t>(offsets[index] - base);
                    std::memcpy(block + sizeof(base) + j * sizeof(delta), &delta, sizeof(delta));
                }
            }
        } else if (narrow) {
            for (uint64_t i = 0; i < count; ++i) {
                const auto value = static_cast<uint32_t>(offsets[i]);
                std::memcpy(next.data() + i * sizeof(value), &value, sizeof(value));
            }
        } else {
            std::memcpy(next.data(), offsets.data(), flat_bytes);
        }
        storage_.swap(next);
        padding_ = padding;
        size_ = count;
        mode_ = use_blocks ? Mode::BLOCK16 : (narrow ? Mode::FLAT32 : Mode::FLAT64);
    }

    // A new or not-yet-compacted row may only exist in the update buffer.
    void
    Prefetch(uint64_t row) const {
        if (size_ == 0 or row >= size_ - 1) {
            return;
        }
        if (mode_ == Mode::BLOCK16) {
            __builtin_prefetch(Block(row), 0, 3);
        } else {
            const auto stride = mode_ == Mode::FLAT32 ? sizeof(uint32_t) : sizeof(uint64_t);
            __builtin_prefetch(storage_.data() + row * stride, 0, 3);
        }
    }

    [[nodiscard]] std::pair<uint64_t, uint64_t>
    Range(uint64_t row) const {
        CHECK_ARGUMENT(size_ > 0 and row < size_ - 1, "graph row out of range");
        if (mode_ == Mode::BLOCK16) {
            const auto* block = Block(row);
            const auto base = Load<uint64_t>(block);
            const auto k = row % BLOCK_SIZE;
            return {base + Displacement(block, k), base + Displacement(block, k + 1)};
        }
        if (mode_ == Mode::FLAT32) {
            const auto* ptr = storage_.data() + row * sizeof(uint32_t);
            return {Load<uint32_t>(ptr), Load<uint32_t>(ptr + sizeof(uint32_t))};
        }
        const auto* ptr = storage_.data() + row * sizeof(uint64_t);
        return {Load<uint64_t>(ptr), Load<uint64_t>(ptr + sizeof(uint64_t))};
    }

    [[nodiscard]] uint64_t
    At(uint64_t i) const {
        CHECK_ARGUMENT(i < size_, "graph offset out of range");
        if (mode_ == Mode::BLOCK16) {
            const auto* block = Block(i);
            return Load<uint64_t>(block) + Displacement(block, i % BLOCK_SIZE);
        }
        if (mode_ == Mode::FLAT32) {
            return Load<uint32_t>(storage_.data() + i * sizeof(uint32_t));
        }
        return Load<uint64_t>(storage_.data() + i * sizeof(uint64_t));
    }

    [[nodiscard]] uint64_t
    Size() const {
        return size_;
    }

    [[nodiscard]] uint64_t
    MemoryUsage() const {
        return storage_.capacity();
    }

    // Both instances must use the same VSAG allocator.
    void
    Swap(GingerGraphOffsets& other) noexcept {
        assert(storage_.get_allocator() == other.storage_.get_allocator());
        storage_.swap(other.storage_);
        std::swap(size_, other.size_);
        std::swap(mode_, other.mode_);
        std::swap(padding_, other.padding_);
    }

private:
    static constexpr uint64_t BLOCK_SIZE = 28;
    static constexpr uint64_t CACHE_LINE = 64;
    static_assert(sizeof(uint64_t) + BLOCK_SIZE * sizeof(uint16_t) == CACHE_LINE);
    enum class Mode : uint8_t { BLOCK16, FLAT32, FLAT64 };

    template <typename T>
    static T
    Load(const uint8_t* ptr) {
        T value;
        std::memcpy(&value, ptr, sizeof(value));
        return value;
    }

    [[nodiscard]] const uint8_t*
    Block(uint64_t i) const {
        return storage_.data() + padding_ + (i / BLOCK_SIZE) * CACHE_LINE;
    }

    static uint64_t
    Displacement(const uint8_t* block, uint64_t k) {
        return k == 0 ? 0 : Load<uint16_t>(block + sizeof(uint64_t) + (k - 1) * sizeof(uint16_t));
    }

    Vector<uint8_t> storage_;
    uint64_t size_{0};
    uint64_t padding_{0};
    Mode mode_{Mode::FLAT32};
};

}  // namespace vsag
