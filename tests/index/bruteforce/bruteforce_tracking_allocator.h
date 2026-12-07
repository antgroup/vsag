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

#include <cstdlib>
#include <limits>
#include <mutex>
#include <unordered_map>

#include "vsag/allocator.h"

namespace {

class TrackingAllocator : public vsag::Allocator {
public:
    std::string
    Name() override {
        return "TrackingAllocator";
    }

    void*
    Allocate(uint64_t size) override {
        std::scoped_lock lock(mutex_);
        if (size > allocation_limit_ - allocated_bytes_) {
            return nullptr;
        }
        auto* ptr = std::malloc(size);
        if (ptr != nullptr) {
            allocations_[ptr] = size;
            allocated_bytes_ += size;
            allocation_count_ += 1;
        }
        return ptr;
    }

    void
    Deallocate(void* ptr) override {
        if (ptr == nullptr) {
            return;
        }
        {
            std::scoped_lock lock(mutex_);
            auto it = allocations_.find(ptr);
            if (it == allocations_.end()) {
                std::abort();
            }
            allocated_bytes_ -= it->second;
            allocations_.erase(it);
        }
        std::free(ptr);
    }

    void*
    Reallocate(void* ptr, uint64_t size) override {
        if (ptr == nullptr) {
            return Allocate(size);
        }

        std::scoped_lock lock(mutex_);
        auto it = allocations_.find(ptr);
        if (it == allocations_.end()) {
            std::abort();
        }
        if (size > it->second && size - it->second > allocation_limit_ - allocated_bytes_) {
            return nullptr;
        }
        auto* new_ptr = std::realloc(ptr, size);
        if (new_ptr == nullptr) {
            return nullptr;
        }
        allocated_bytes_ -= it->second;
        allocations_.erase(it);
        allocations_[new_ptr] = size;
        allocated_bytes_ += size;
        return new_ptr;
    }

    uint64_t
    AllocatedBytes() const {
        std::scoped_lock lock(mutex_);
        return allocated_bytes_;
    }

    uint64_t
    AllocationCount() const {
        std::scoped_lock lock(mutex_);
        return allocation_count_;
    }

    void
    SetAllocationLimit(uint64_t limit) {
        std::scoped_lock lock(mutex_);
        allocation_limit_ = limit;
    }

private:
    mutable std::mutex mutex_;
    std::unordered_map<void*, uint64_t> allocations_;
    uint64_t allocated_bytes_{0};
    uint64_t allocation_count_{0};
    uint64_t allocation_limit_{std::numeric_limits<uint64_t>::max()};
};

}  // namespace
