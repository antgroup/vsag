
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

#include "lock_strategy.h"

#include <mutex>
#include <thread>
#include <unordered_map>

#include "impl/allocator/default_allocator.h"
#include "unittest.h"
#include "utils/search_lock.h"

using namespace vsag;

namespace {
class CountingAllocator : public DefaultAllocator {
public:
    void*
    Allocate(uint64_t size) override {
        auto* ptr = DefaultAllocator::Allocate(size);
        std::lock_guard<std::mutex> lock(mutex_);
        allocations_[ptr] = size;
        live_bytes_ += size;
        ++allocation_count_;
        return ptr;
    }

    void
    Deallocate(void* p) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            live_bytes_ -= allocations_.at(p);
            allocations_.erase(p);
            ++deallocation_count_;
        }
        DefaultAllocator::Deallocate(p);
    }

    uint64_t
    LiveBytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return live_bytes_;
    }

    uint64_t allocation_count_{0};
    uint64_t deallocation_count_{0};

private:
    mutable std::mutex mutex_;
    std::unordered_map<void*, uint64_t> allocations_;
    uint64_t live_bytes_{0};
};
}  // namespace

TEST_CASE("LockStrategy Basic", "[ut][LockStrategy]") {
    auto allocator = std::make_shared<DefaultAllocator>();

    SECTION("points mutex lock and shared lock") {
        PointsMutex mutex_array(8, allocator.get());
        mutex_array.Lock(0);
        mutex_array.Unlock(0);
        mutex_array.SharedLock(0);
        mutex_array.SharedUnlock(0);
        REQUIRE(mutex_array.GetMemoryUsage() > 0);
    }

    SECTION("points mutex initializes empty and resizes") {
        PointsMutex mutex_array(0, allocator.get());
        REQUIRE(mutex_array.GetMemoryUsage() == 0);

        mutex_array.Resize(1);
        const auto resized_memory = mutex_array.GetMemoryUsage();
        REQUIRE(resized_memory > 0);

        mutex_array.Resize(0);
        REQUIRE(mutex_array.GetMemoryUsage() < resized_memory);
    }

    SECTION("restoring without a change flag allocates blocks before first use") {
        CountingAllocator counting;
        PointsMutex locks(0, &counting);
        MutexArray& array = locks;
        constexpr auto block = PointsMutex::kMutexesPerBlock;
        array.ResizeForLoad(block + 1, nullptr);
        const auto allocations = counting.allocation_count_;
        array.SharedLock(block);
        array.SharedUnlock(block);
        CHECK(counting.allocation_count_ == allocations);
        const auto before = counting.LiveBytes();
        array.Resize(1);
        CHECK(counting.LiveBytes() + block * sizeof(std::shared_mutex) == before);
    }

    SECTION("resize updates memory usage") {
        const auto block_size = PointsMutex::kMutexesPerBlock;
        PointsMutex mutex_array(block_size + 1, allocator.get());
        auto before = mutex_array.GetMemoryUsage();
        mutex_array.Resize(block_size * 2 + 1);
        auto after = mutex_array.GetMemoryUsage();
        REQUIRE(after > before);
        mutex_array.Resize(2);
        REQUIRE(mutex_array.GetMemoryUsage() < after);
    }

    SECTION("locks across block boundaries") {
        const auto block_size = PointsMutex::kMutexesPerBlock;
        PointsMutex mutex_array(block_size + 1, allocator.get());
        mutex_array.Lock(block_size - 1);
        mutex_array.Unlock(block_size - 1);
        mutex_array.SharedLock(block_size);
        mutex_array.SharedUnlock(block_size);
    }

    SECTION("block allocation reduces allocator overhead") {
        CountingAllocator counting_allocator;
        const auto element_count = PointsMutex::kMutexesPerBlock * 2;
        {
            PointsMutex mutex_array(element_count, &counting_allocator);
            REQUIRE(counting_allocator.allocation_count_ == 3);
            REQUIRE(counting_allocator.LiveBytes() == mutex_array.GetMemoryUsage());
            REQUIRE(mutex_array.GetMemoryUsage() <
                    element_count *
                        (sizeof(std::shared_ptr<std::shared_mutex>) + sizeof(std::shared_mutex)));
        }
        REQUIRE(counting_allocator.LiveBytes() == 0);
        REQUIRE(counting_allocator.deallocation_count_ == 3);
    }

    SECTION("lock guards protect concurrent increment") {
        auto mutex_impl = std::make_shared<PointsMutex>(1, allocator.get());
        int counter = 0;
        constexpr int thread_num = 8;
        constexpr int loops = 1000;
        std::vector<std::thread> threads;
        threads.reserve(thread_num);
        for (int i = 0; i < thread_num; ++i) {
            threads.emplace_back([&]() {
                for (int j = 0; j < loops; ++j) {
                    LockGuard guard(mutex_impl, 0);
                    ++counter;
                }
            });
        }
        for (auto& t : threads) {
            t.join();
        }
        REQUIRE(counter == thread_num * loops);
    }

    SECTION("empty mutex no-op") {
        EmptyMutex mutex_array;
        mutex_array.Lock(0);
        mutex_array.Unlock(0);
        mutex_array.SharedLock(0);
        mutex_array.SharedUnlock(0);
        mutex_array.Resize(100);
        REQUIRE(mutex_array.GetMemoryUsage() == 0);
    }
}

TEST_CASE("Deferred point locks materialize only touched blocks",
          "[ut][LockStrategy][deferred_locks]") {
    constexpr auto block = PointsMutex::kMutexesPerBlock;
    constexpr auto bytes = block * sizeof(std::shared_mutex);
    auto changed = std::make_shared<std::atomic<bool>>(false);
    CountingAllocator allocator;
    {
        PointsMutex locks(1, &allocator);
        locks.ResizeForLoad(8 * block, changed);
        const auto directory = locks.GetMemoryUsage();
        REQUIRE(directory < bytes);
        REQUIRE(allocator.LiveBytes() == directory);
        {
            SearchLockScope unlocked(true);
            locks.SharedLock(block);
            locks.SharedUnlock(block);
        }
        REQUIRE_FALSE(changed->load());
        locks.SharedLock(block);
        locks.SharedUnlock(block);
        REQUIRE(changed->exchange(false));
        locks.Lock(2 * block - 1);
        locks.Unlock(2 * block - 1);
        REQUIRE_FALSE(changed->load());
        REQUIRE(locks.GetMemoryUsage() == directory + bytes);
        locks.Resize(20 * block);
        locks.Lock(block);
        locks.Unlock(block);
        REQUIRE_FALSE(changed->load());
        locks.Lock(19 * block);
        locks.Unlock(19 * block);
        REQUIRE(changed->exchange(false));
        REQUIRE(locks.GetMemoryUsage() == allocator.LiveBytes());
        const auto before = allocator.LiveBytes();
        locks.Resize(block);
        REQUIRE(allocator.LiveBytes() == before - 2 * bytes);
        locks.Resize(2 * block);
        locks.Lock(block);
        locks.Unlock(block);
        REQUIRE(changed->load());
    }
    REQUIRE(allocator.LiveBytes() == 0);
}

TEST_CASE("Deferred point lock allocation retries after failure",
          "[ut][LockStrategy][deferred_locks]") {
    struct FailingAllocator : CountingAllocator {
        void*
        Allocate(uint64_t size) override {
            if (fail) {
                throw std::bad_alloc();
            }
            return CountingAllocator::Allocate(size);
        }
        bool fail{false};
    } allocator;
    auto changed = std::make_shared<std::atomic<bool>>(false);
    PointsMutex locks(0, &allocator);
    locks.ResizeForLoad(1, changed);
    const auto before = locks.GetMemoryUsage();
    allocator.fail = true;
    REQUIRE_THROWS_AS(locks.Lock(0), std::bad_alloc);
    REQUIRE_THROWS_AS(locks.ResizeForLoad(4096, changed), std::bad_alloc);
    REQUIRE_FALSE(changed->load());
    REQUIRE(allocator.LiveBytes() == before);
    allocator.fail = false;
    locks.SharedLock(0);
    locks.SharedUnlock(0);
    REQUIRE(changed->load());
    REQUIRE(locks.GetMemoryUsage() == allocator.LiveBytes());
}

TEST_CASE("Deferred point locks publish one block to competing readers and writers",
          "[ut][LockStrategy][deferred_locks]") {
    CountingAllocator allocator;
    PointsMutex locks(0, &allocator);
    auto changed = std::make_shared<std::atomic<bool>>(false);
    locks.ResizeForLoad(32, changed);
    const auto before = allocator.allocation_count_;
    std::atomic<int> ready{0};
    std::atomic<bool> valid{true};
    constexpr int workers = 8;
    int value = 0;
    std::vector<std::thread> threads;
    for (int i = 0; i < workers; ++i) {
        threads.emplace_back([&, i] {
            ++ready;
            while (ready.load() < workers) {
                std::this_thread::yield();
            }
            for (int j = 0; j < 200; ++j) {
                if (i % 2 == 0) {
                    locks.Lock(7);
                    ++value;
                    locks.Unlock(7);
                } else {
                    locks.SharedLock(7);
                    if (value < 0 or value > workers * 100) {
                        valid = false;
                    }
                    locks.SharedUnlock(7);
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    REQUIRE(valid.load());
    REQUIRE(value == workers * 100);
    REQUIRE(allocator.allocation_count_ == before + 1);
    REQUIRE(locks.GetMemoryUsage() == allocator.LiveBytes());
}
