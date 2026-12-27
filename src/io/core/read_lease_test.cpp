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

#include "io/core/read_lease.h"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "unittest.h"

namespace vsag {
namespace {

class TrackingAllocator : public Allocator {
public:
    std::string
    Name() override {
        return "TrackingAllocator";
    }

    void*
    Allocate(uint64_t size) override {
        allocations_.fetch_add(1, std::memory_order_relaxed);
        return std::malloc(size);
    }

    void
    Deallocate(void* data) override {
        deallocations_.fetch_add(1, std::memory_order_relaxed);
        std::free(data);
    }

    void*
    Reallocate(void* data, uint64_t size) override {
        return std::realloc(data, size);
    }

    [[nodiscard]] uint64_t
    Allocations() const {
        return allocations_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t
    Deallocations() const {
        return deallocations_.load(std::memory_order_relaxed);
    }

private:
    std::atomic<uint64_t> allocations_{0};
    std::atomic<uint64_t> deallocations_{0};
};

}  // namespace

TEST_CASE("AllocatorOwner lifecycle, move semantics, and Release", "[ut][ReadLease]") {
    TrackingAllocator allocator;

    {
        AllocatorOwner empty;
        REQUIRE(empty.Data() == nullptr);
        REQUIRE(empty.Release() == nullptr);

        auto* first_buf = static_cast<uint8_t*>(allocator.Allocate(16));
        first_buf[0] = 0x11;
        AllocatorOwner first(&allocator, first_buf);
        REQUIRE(first.Data() == first_buf);

        AllocatorOwner moved(std::move(first));
        REQUIRE(first.Data() == nullptr);
        REQUIRE(moved.Data() == first_buf);

        // Self move-assignment must be a no-op and keep ownership intact.
        auto* moved_ptr = &moved;
        moved = std::move(*moved_ptr);
        REQUIRE(moved.Data() == first_buf);

        // Move-assigning over an active non-null owner must deallocate the previous buffer.
        auto* second_buf = static_cast<uint8_t*>(allocator.Allocate(32));
        second_buf[0] = 0x22;
        AllocatorOwner second(&allocator, second_buf);
        REQUIRE(allocator.Allocations() == 2);
        REQUIRE(allocator.Deallocations() == 0);

        moved = std::move(second);
        REQUIRE(second.Data() == nullptr);
        REQUIRE(moved.Data() == second_buf);
        REQUIRE(allocator.Deallocations() == 1);

        // Release transfers ownership back to the caller without deallocating.
        uint8_t* released = moved.Release();
        REQUIRE(released == second_buf);
        REQUIRE(moved.Data() == nullptr);
        REQUIRE(allocator.Deallocations() == 1);
        allocator.Deallocate(released);
        REQUIRE(allocator.Deallocations() == 2);
    }

    REQUIRE(allocator.Allocations() == allocator.Deallocations());
}

TEST_CASE("AlignedOwner lifecycle and move semantics", "[ut][ReadLease]") {
    AlignedOwner empty;

    auto* first_buf = static_cast<uint8_t*>(std::malloc(64));
    REQUIRE(first_buf != nullptr);
    AlignedOwner first(first_buf);

    AlignedOwner moved(std::move(first));

    // Self move-assignment must not free the buffer.
    auto* moved_ptr = &moved;
    moved = std::move(*moved_ptr);

    // Overwriting an active AlignedOwner frees the previous allocation.
    auto* second_buf = static_cast<uint8_t*>(std::malloc(128));
    REQUIRE(second_buf != nullptr);
    AlignedOwner second(second_buf);
    moved = std::move(second);

    // Overwriting with an empty owner resets the active buffer.
    moved = std::move(empty);
}

TEST_CASE("ConfigurableOwner supports AllocatorOwned and AlignedOwned modes", "[ut][ReadLease]") {
    TrackingAllocator allocator;

    {
        ConfigurableOwner empty;
        uint8_t stack_byte = 42;
        ConfigurableOwner null_alloc_owner =
            ConfigurableOwner::AllocatorOwned(nullptr, &stack_byte);

        auto* alloc_buf1 = static_cast<uint8_t*>(allocator.Allocate(24));
        auto alloc_owner = ConfigurableOwner::AllocatorOwned(&allocator, alloc_buf1);

        auto* aligned_buf1 = static_cast<uint8_t*>(std::malloc(64));
        REQUIRE(aligned_buf1 != nullptr);
        auto aligned_owner = ConfigurableOwner::AlignedOwned(aligned_buf1);

        ConfigurableOwner moved_alloc(std::move(alloc_owner));
        ConfigurableOwner moved_aligned(std::move(aligned_owner));

        // Self move-assignment preserves ownership.
        auto* moved_alloc_ptr = &moved_alloc;
        moved_alloc = std::move(*moved_alloc_ptr);
        REQUIRE(allocator.Deallocations() == 0);

        // Overwriting allocator-owned with aligned-owned frees the allocator buffer.
        moved_alloc = std::move(moved_aligned);
        REQUIRE(allocator.Deallocations() == 1);

        // Overwriting aligned-owned with allocator-owned frees the aligned buffer.
        auto* alloc_buf2 = static_cast<uint8_t*>(allocator.Allocate(48));
        auto alloc_owner2 = ConfigurableOwner::AllocatorOwned(&allocator, alloc_buf2);
        moved_alloc = std::move(alloc_owner2);

        // Overwriting with empty releases the allocator buffer immediately.
        moved_alloc = std::move(empty);
        REQUIRE(allocator.Deallocations() == 2);

        // Overwriting with null-allocator owner is safe.
        moved_alloc = std::move(null_alloc_owner);
    }

    REQUIRE(allocator.Allocations() == allocator.Deallocations());
}

TEST_CASE("BasicReadLease move construction and move assignment", "[ut][ReadLease]") {
    TrackingAllocator allocator;

    SECTION("BorrowedLease") {
        std::array<uint8_t, 4> buf{1, 2, 3, 4};
        BorrowedLease empty;
        REQUIRE_FALSE(empty);
        REQUIRE(empty.Data() == nullptr);
        REQUIRE(empty.Size() == 0);

        BorrowedLease lease(buf.data(), buf.size(), BorrowedOwner{});
        REQUIRE(lease);
        REQUIRE(lease.Data() == buf.data());
        REQUIRE(lease.Size() == buf.size());

        BorrowedLease moved(std::move(lease));
        REQUIRE_FALSE(lease);
        REQUIRE(lease.Data() == nullptr);
        REQUIRE(lease.Size() == 0);
        REQUIRE(moved);
        REQUIRE(moved.Data() == buf.data());
        REQUIRE(moved.Size() == buf.size());

        auto* moved_ptr = &moved;
        moved = std::move(*moved_ptr);
        REQUIRE(moved);
        REQUIRE(moved.Data() == buf.data());
        REQUIRE(moved.Size() == buf.size());

        BorrowedLease assigned;
        assigned = std::move(moved);
        REQUIRE_FALSE(moved);
        REQUIRE(moved.Size() == 0);
        REQUIRE(assigned);
        REQUIRE(assigned.Data() == buf.data());
        REQUIRE(assigned.Size() == buf.size());
    }

    SECTION("AllocatorLease") {
        {
            auto* buf1 = static_cast<uint8_t*>(allocator.Allocate(16));
            auto* buf2 = static_cast<uint8_t*>(allocator.Allocate(32));
            std::memset(buf1, 0xAA, 16);
            std::memset(buf2, 0xBB, 32);

            AllocatorLease first(buf1, 16, AllocatorOwner(&allocator, buf1));
            AllocatorLease second(buf2, 32, AllocatorOwner(&allocator, buf2));

            AllocatorLease moved(std::move(first));
            REQUIRE_FALSE(first);
            REQUIRE(moved);
            REQUIRE(moved.Data() == buf1);
            REQUIRE(moved.Size() == 16);

            auto* moved_ptr = &moved;
            moved = std::move(*moved_ptr);
            REQUIRE(moved);
            REQUIRE(moved.Data() == buf1);
            REQUIRE(allocator.Deallocations() == 0);

            // Overwrite active non-null lease with another active lease.
            moved = std::move(second);
            REQUIRE_FALSE(second);
            REQUIRE(moved);
            REQUIRE(moved.Data() == buf2);
            REQUIRE(moved.Size() == 32);
            REQUIRE(allocator.Deallocations() == 1);
        }
        REQUIRE(allocator.Allocations() == allocator.Deallocations());
    }

    SECTION("AlignedLease and ConfigurableLease") {
        {
            auto* raw1 = static_cast<uint8_t*>(std::malloc(64));
            auto* raw2 = static_cast<uint8_t*>(std::malloc(64));
            REQUIRE(raw1 != nullptr);
            REQUIRE(raw2 != nullptr);
            AlignedLease a1(raw1 + 8, 32, AlignedOwner(raw1));
            AlignedLease a2(raw2 + 16, 16, AlignedOwner(raw2));
            a1 = std::move(a2);
            REQUIRE_FALSE(a2);
            REQUIRE(a1);
            REQUIRE(a1.Data() == raw2 + 16);
            REQUIRE(a1.Size() == 16);

            auto* cbuf = static_cast<uint8_t*>(allocator.Allocate(20));
            auto* craw = static_cast<uint8_t*>(std::malloc(40));
            REQUIRE(craw != nullptr);
            ConfigurableLease c1(cbuf, 20, ConfigurableOwner::AllocatorOwned(&allocator, cbuf));
            ConfigurableLease c2(craw, 40, ConfigurableOwner::AlignedOwned(craw));
            c1 = std::move(c2);
            REQUIRE_FALSE(c2);
            REQUIRE(c1);
            REQUIRE(c1.Data() == craw);
            REQUIRE(c1.Size() == 40);
        }
        REQUIRE(allocator.Allocations() == allocator.Deallocations());
    }
}

}  // namespace vsag
