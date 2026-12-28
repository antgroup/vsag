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

#include "ginger_graph_offsets.h"

#include <algorithm>
#include <limits>
#include <new>

#include "impl/allocator/default_allocator.h"
#include "unittest.h"

namespace vsag {
namespace {

void
CheckOffsets(const GingerGraphOffsets& actual, const Vector<uint64_t>& offsets) {
    REQUIRE(actual.Size() == offsets.size());
    for (uint64_t i = 0; i < offsets.size(); ++i) {
        CAPTURE(i);
        actual.Prefetch(i);
        REQUIRE(actual.At(i) == offsets[i]);
        if (i + 1 < offsets.size()) {
            REQUIRE(actual.Range(i) == std::make_pair(offsets[i], offsets[i + 1]));
        }
    }
    REQUIRE_THROWS_AS(actual.At(offsets.size()), VsagException);
    REQUIRE_THROWS_AS(actual.Range(offsets.size() - 1), VsagException);
}

// Only used for byte storage. Return deliberately misaligned buffers and
// simulate a rejected allocation without affecting the source offset vector.
class OffsetByteAllocator final : public DefaultAllocator {
public:
    void*
    Allocate(uint64_t size) override {
        if (fail) {
            throw std::bad_alloc();
        }
        auto* raw = static_cast<uint8_t*>(DefaultAllocator::Allocate(size + 1));
        return raw == nullptr ? nullptr : raw + 1;
    }

    void
    Deallocate(void* p) override {
        if (p != nullptr) {
            DefaultAllocator::Deallocate(static_cast<uint8_t*>(p) - 1);
        }
    }

    void*
    Reallocate(void*, uint64_t) override {
        throw std::bad_alloc();
    }

    bool fail{false};
};

}  // namespace

TEST_CASE("Ginger offsets preserve ranges across aligned block boundaries",
          "[ut][datacell][ginger_graph_offsets]") {
    DefaultAllocator allocator;
    OffsetByteAllocator bytes;
    GingerGraphOffsets actual(&bytes);
    actual.Prefetch(0);
    actual.Prefetch(std::numeric_limits<uint64_t>::max());
    REQUIRE(actual.Size() == 0);
    REQUIRE(actual.MemoryUsage() == 0);
    REQUIRE_THROWS_AS(actual.At(0), VsagException);
    REQUIRE_THROWS_AS(actual.Range(0), VsagException);
    for (uint64_t count : {27U, 28U, 29U, 55U, 56U, 57U, 129U}) {
        CAPTURE(count);
        Vector<uint64_t> offsets(&allocator);
        const auto base = std::numeric_limits<uint64_t>::max() - count;
        for (uint64_t i = 0; i < count; ++i) {
            offsets.push_back(base + i / 2);
        }
        offsets.back() = std::numeric_limits<uint64_t>::max();
        actual.Assign(offsets);
        REQUIRE(actual.MemoryUsage() == ((count + 27) / 28) * 64 + 63);
        CheckOffsets(actual, offsets);
    }
}

TEST_CASE("Ginger offsets select compact storage including the next block's base",
          "[ut][datacell][ginger_graph_offsets]") {
    DefaultAllocator allocator;
    OffsetByteAllocator bytes;
    GingerGraphOffsets actual(&bytes);
    Vector<uint64_t> offsets(57, 0, &allocator);
    for (uint64_t i = 28; i < offsets.size(); ++i) {
        offsets[i] = 65535;
    }
    actual.Assign(offsets);
    REQUIRE(actual.MemoryUsage() == 3 * 64 + 63);
    CheckOffsets(actual, offsets);

    for (const uint64_t end : {65536ULL, 0xffffffffULL, 0x100000000ULL}) {
        CAPTURE(end);
        // The jump is in Range(27), between the first and second block.
        std::fill(offsets.begin() + 28, offsets.end(), end);
        actual.Assign(offsets);
        const auto width = end <= std::numeric_limits<uint32_t>::max() ? 4U : 8U;
        REQUIRE(actual.MemoryUsage() == offsets.size() * width);
        CheckOffsets(actual, offsets);
    }

    // One block and sixteen 32-bit offsets tie. As in Ginger, prefer flat storage.
    offsets.assign(16, 0);
    actual.Assign(offsets);
    REQUIRE(actual.MemoryUsage() == 64);
    CheckOffsets(actual, offsets);
    offsets.resize(1);
    actual.Assign(offsets);
    REQUIRE(actual.MemoryUsage() == 4);
    CheckOffsets(actual, offsets);
}

TEST_CASE("Ginger offsets swap storage and preserve prior data on failed assignment",
          "[ut][datacell][ginger_graph_offsets]") {
    DefaultAllocator allocator;
    OffsetByteAllocator bytes;
    GingerGraphOffsets left(&bytes);
    GingerGraphOffsets right(&bytes);
    const Vector<uint64_t> small({1, 1, 99}, &allocator);
    const Vector<uint64_t> large(90, 1234567890123ULL, &allocator);
    left.Assign(small);
    right.Assign(large);
    left.Swap(right);
    CheckOffsets(left, large);
    CheckOffsets(right, small);
    REQUIRE_THROWS_AS(left.Assign(Vector<uint64_t>(&allocator)), VsagException);
    REQUIRE_THROWS_AS(left.Assign(Vector<uint64_t>({0, 4, 3}, &allocator)), VsagException);
    CheckOffsets(left, large);
    bytes.fail = true;
    REQUIRE_THROWS_AS(left.Assign(small), std::bad_alloc);
    CheckOffsets(left, large);
}

}  // namespace vsag
