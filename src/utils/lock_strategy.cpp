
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

#include <algorithm>

#include "utils/search_lock.h"

namespace vsag {

PointsMutex::PointsMutex(uint32_t element_num, Allocator* allocator)
    : allocator_(allocator), mutex_blocks_(allocator) {
    PointsMutex::Resize(element_num);
}

void
PointsMutex::ResizeForLoad(uint32_t count,
                           const std::shared_ptr<std::atomic<bool>>& memory_changed) {
    if (not memory_changed) {
        Resize(count);
        return;
    }
    // The initial capacity may already own a block. Replace it only after
    // allocating the complete directory, before the restored graph is visible.
    const auto block_count =
        (static_cast<uint64_t>(count) + kMutexesPerBlock - 1) / kMutexesPerBlock;
    Vector<Slot> slots(allocator_);
    slots.reserve(block_count);
    while (slots.size() < block_count) {
        slots.emplace_back(allocator_, nullptr);
    }
    mutex_blocks_.swap(slots);
    memory_changed_ = memory_changed;
}

PointsMutex::MutexBlock*
PointsMutex::allocate_block() {
    AllocatorWrapper<MutexBlock> blocks(allocator_);
    auto* block = blocks.allocate(1);
    try {
        blocks.construct(block);
    } catch (...) {
        blocks.deallocate(block, 1);
        throw;
    }
    return block;
}

PointsMutex::MutexBlock*
PointsMutex::materialize(Slot& slot) {
    // Only first touches contend here. Never hold this mutex while taking a
    // point lock. An allocation failure leaves the slot empty for a later retry.
    std::lock_guard lock(allocation_mutex_);
    auto* block = slot.block.load(std::memory_order_relaxed);
    if (block == nullptr) {
        block = allocate_block();
        slot.block.store(block, std::memory_order_release);
        if (memory_changed_) {
            memory_changed_->store(true, std::memory_order_release);
        }
    }
    return block;
}

void
PointsMutex::SharedLock(uint32_t i) {
    if (not SearchLockScope::IsNoLock()) {
        GetMutex(i).lock_shared();
    }
}

void
PointsMutex::SharedUnlock(uint32_t i) {
    if (not SearchLockScope::IsNoLock()) {
        GetMutex(i).unlock_shared();
    }
}

void
PointsMutex::Lock(uint32_t i) {
    GetMutex(i).lock();
}

void
PointsMutex::Unlock(uint32_t i) {
    GetMutex(i).unlock();
}

void
PointsMutex::Resize(uint32_t new_element_num) {
    const auto required_blocks =
        (static_cast<uint64_t>(new_element_num) + kMutexesPerBlock - 1) / kMutexesPerBlock;
    if (required_blocks > mutex_blocks_.size()) {
        mutex_blocks_.reserve(required_blocks);
        while (mutex_blocks_.size() < required_blocks) {
            mutex_blocks_.emplace_back(allocator_, memory_changed_ ? nullptr : allocate_block());
        }
    }
    while (mutex_blocks_.size() > required_blocks) {
        mutex_blocks_.pop_back();
    }
}

uint64_t
PointsMutex::GetMemoryUsage() {
    auto count = mutex_blocks_.size();
    if (memory_changed_) {
        count = std::count_if(mutex_blocks_.begin(), mutex_blocks_.end(), [](const Slot& slot) {
            return slot.block.load(std::memory_order_acquire) != nullptr;
        });
    }
    return count * sizeof(MutexBlock) + mutex_blocks_.capacity() * sizeof(Slot);
}

}  // namespace vsag
