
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

#include <algorithm>
#include <atomic>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>

#include "container_types.h"
#include "datacell/code_slot_map.h"
#include "hgraph.h"

namespace vsag {

// Private implementation shared only by HGraph translation units. Slot bindings keep their
// own shared ownership when flatten adapters outlive this state during destruction.
class HGraph::StorageState {
public:
    StorageState(bool enabled, Allocator* allocator)
        : code_slot_map_(enabled ? std::make_shared<CodeSlotMap>(allocator) : nullptr),
          deduplicate_storage_(enabled),
          pending_rows_(allocator) {
    }

    // Add batches can interleave and finish out of order. Keep their reservations
    // in ID order so a scan can skip holes without hiding a completed later batch.
    struct pending_range {
        uint64_t first;
        uint64_t end;
        uint64_t batch;
    };

    class AddGuard {
    public:
        explicit AddGuard(StorageState& state) : state_(state) {
            ++state_.active_adds_;
        }

        // Incremental Add holds add_mutex_ until total_count_ publishes this ID.
        // The first PiPNN Add reserves its entire build under the storage writer lock.
        void
        Reserve(uint64_t first, uint64_t count = 1) {
            std::scoped_lock lock(state_.pending_mutex_);
            batch_ = std::min(batch_, first);
            auto& rows = state_.pending_rows_;
            if (not rows.empty() and rows.back().batch == batch_ and rows.back().end == first) {
                rows.back().end += count;
            } else {
                rows.push_back({first, first + count, batch_});
            }
        }

        ~AddGuard() {
            std::scoped_lock lock(state_.pending_mutex_);
            auto& rows = state_.pending_rows_;
            rows.erase(
                std::remove_if(rows.begin(),
                               rows.end(),
                               [this](const pending_range& row) { return row.batch == batch_; }),
                rows.end());
            --state_.active_adds_;
        }

        AddGuard(const AddGuard&) = delete;
        AddGuard&
        operator=(const AddGuard&) = delete;

    private:
        StorageState& state_;
        uint64_t batch_{std::numeric_limits<uint64_t>::max()};
    };

    void
    GetPendingRows(Vector<pending_range>& rows) const {
        std::scoped_lock lock(pending_mutex_);
        rows.assign(pending_rows_.begin(), pending_rows_.end());
    }

    // Only MCI candidate callbacks enter this scope, after graph/code construction.
    // The bypass belongs to one index on one worker; external readers remain hidden.
    class InternalSearchScope {
    public:
        explicit InternalSearchScope(const StorageState& state)
            : previous_(internal_search_state_) {
            internal_search_state_ = &state;
        }

        ~InternalSearchScope() {
            internal_search_state_ = previous_;
        }

        InternalSearchScope(const InternalSearchScope&) = delete;
        InternalSearchScope&
        operator=(const InternalSearchScope&) = delete;

    private:
        const StorageState* previous_;
    };

    [[nodiscard]] bool
    IsInitialAddHidden() const {
        return pipnn_initial_add_pending_.load(std::memory_order_acquire) and
               internal_search_state_ != this;
    }

    [[nodiscard]] std::shared_lock<std::shared_mutex>
    AcquireReadLock(std::shared_mutex& global_mutex) const {
        if (not physical_code_resize_pending_.load(std::memory_order_acquire)) {
            return std::shared_lock<std::shared_mutex>(global_mutex);
        }
        std::scoped_lock resize_lock(physical_code_resize_mutex_);
        return std::shared_lock<std::shared_mutex>(global_mutex);
    }

    static void
    InsertCodes(HGraph& index, const void* data, CodeSlotIdType code_slot_id);

    void
    EnsurePhysicalCapacity(HGraph& index, CodeSlotIdType required_capacity);

    void
    EnsurePhysicalCapacityUnlocked(HGraph& index, CodeSlotIdType required_capacity);

    // A public writer may pass the initial immutable check before SetImmutable runs.
    // Recheck while holding the same mutex that publishes the frozen MCI.
    static std::unique_lock<std::mutex>
    LockMutableMCI(HGraph& index) {
        std::unique_lock<std::mutex> lock(index.mci_mutation_mutex_, std::defer_lock);
        if (index.mci_parameters_.enabled) {
            lock.lock();
            if (index.immutable_.load(std::memory_order_acquire)) {
                throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                    "cannot modify an immutable HGraph index");
            }
        }
        return lock;
    }

    // Guarded by HGraph::mci_mutation_mutex_. Only changes since the last CSR flush count
    // toward the next automatic compaction. A const Serialize may start a fresh interval.
    enum class MCIPendingChanges { NONE, BATCH_ONLY, HAS_SINGLE_ADD };
    MCIPendingChanges mci_pending_changes_{MCIPendingChanges::NONE};
    // Diagnostic for this instance only. It is independent of CSR compaction and snapshots.
    std::atomic<uint64_t> mci_add_candidate_reuse_count_{0};

    void
    RecordMCIMutation(HGraph& index, uint64_t changed_count, bool single_add);

    void
    FlushPendingMCISingleAdds(const HGraph& index);

    std::shared_ptr<CodeSlotMap> code_slot_map_;
    mutable std::shared_mutex storage_mutation_mutex_;
    mutable std::mutex physical_code_resize_mutex_;
    std::atomic<bool> physical_code_resize_pending_{false};
    std::atomic<bool> pipnn_initial_add_pending_{false};
    // Incremental Add reserves inner IDs before workers publish their vector codes.
    std::atomic<uint64_t> active_adds_{0};
    std::atomic<CodeSlotIdType> physical_code_capacity_{0};
    const bool deduplicate_storage_;

private:
    mutable std::mutex pending_mutex_;
    Vector<pending_range> pending_rows_;
    inline static thread_local const StorageState* internal_search_state_ = nullptr;
};

}  // namespace vsag
