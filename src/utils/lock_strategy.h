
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

#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <shared_mutex>

#include "typing.h"
#include "utils/pointer_define.h"

namespace vsag {
DEFINE_POINTER(MutexArray);

class MutexArray {
public:
    virtual ~MutexArray() = default;

    virtual void
    Lock(uint32_t i) = 0;

    virtual void
    Unlock(uint32_t i) = 0;

    virtual void
    SharedLock(uint32_t i) = 0;

    virtual void
    SharedUnlock(uint32_t i) = 0;

    // The owner must exclude all other access, including outstanding locks,
    // throughout Resize and ResizeForLoad. Growth can relocate directory entries
    // and shrinking can destroy the mutexes of removed blocks.
    virtual void
    Resize(uint32_t new_element_num) = 0;

    virtual void
    ResizeForLoad(uint32_t count, const std::shared_ptr<std::atomic<bool>>&) {
        Resize(count);
    }

    virtual uint64_t
    GetMemoryUsage() = 0;
};

class PointsMutex : public MutexArray {
public:
    static constexpr uint64_t kMutexesPerBlock = 1024;

    PointsMutex(uint32_t element_num, Allocator* allocator);

    // A non-null change flag opts in to allocating each block on first lock.
    void
    ResizeForLoad(uint32_t count,
                  const std::shared_ptr<std::atomic<bool>>& memory_changed) override;

    void
    SharedLock(uint32_t i) override;

    void
    SharedUnlock(uint32_t i) override;

    void
    Lock(uint32_t i) override;

    void
    Unlock(uint32_t i) override;

    void
    Resize(uint32_t new_element_num) override;

    uint64_t
    GetMemoryUsage() override;

private:
    struct MutexBlock {
        std::array<std::shared_mutex, kMutexesPerBlock> mutexes;
    };

    // Resize remains exclusive. Moving a directory entry transfers ownership
    // without moving any of the mutexes that protect existing nodes.
    struct Slot {
        Slot(Allocator* owner, MutexBlock* value) : allocator(owner), block(value) {
        }
        Slot(Slot&& other) noexcept
            : allocator(other.allocator),
              block(other.block.exchange(nullptr, std::memory_order_relaxed)) {
        }
        ~Slot() {
            allocator->Delete(block.load(std::memory_order_relaxed));
        }

        Allocator* allocator;
        std::atomic<MutexBlock*> block;
    };

    MutexBlock*
    allocate_block();

    MutexBlock*
    materialize(Slot& slot);

    std::shared_mutex&
    GetMutex(uint32_t i) {
        auto& slot = mutex_blocks_[i / kMutexesPerBlock];
        auto* block = slot.block.load(std::memory_order_acquire);
        if (block == nullptr) {
            block = materialize(slot);
        }
        return block->mutexes[i % kMutexesPerBlock];
    }

    Allocator* const allocator_{nullptr};
    Vector<Slot> mutex_blocks_;
    std::mutex allocation_mutex_;
    std::shared_ptr<std::atomic<bool>> memory_changed_;
};

class EmptyMutex : public MutexArray {
public:
    void
    SharedLock(uint32_t i) override {
    }

    void
    SharedUnlock(uint32_t i) override {
    }

    void
    Lock(uint32_t i) override {
    }

    void
    Unlock(uint32_t i) override {
    }

    void
    Resize(uint32_t new_element_num) override {
    }

    uint64_t
    GetMemoryUsage() override {
        return 0;
    }
};

// To reduce the overhead of the construction and destruction of share_ptr,
// the mutex_impl parameter is passed by reference rather than by value.
class SharedLock {
public:
    SharedLock(const MutexArrayPtr& mutex_impl, uint32_t locked_index)
        : mutex_impl_(mutex_impl), locked_index_(locked_index) {
        mutex_impl_->SharedLock(locked_index_);
    }
    ~SharedLock() {
        mutex_impl_->SharedUnlock(locked_index_);
    }

private:
    uint32_t locked_index_;
    const MutexArrayPtr& mutex_impl_;
};

class LockGuard {
public:
    LockGuard(MutexArrayPtr mutex_impl, uint32_t locked_index)
        : mutex_impl_(mutex_impl), locked_index_(locked_index) {
        mutex_impl_->Lock(locked_index_);
    }
    ~LockGuard() {
        mutex_impl_->Unlock(locked_index_);
    }

private:
    uint32_t locked_index_;
    MutexArrayPtr mutex_impl_;
};

}  // namespace vsag
