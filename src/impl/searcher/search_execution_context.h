// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <mutex>
#include <optional>

#include "impl/thread_pool/safe_thread_pool.h"

namespace vsag {
// One explicitly shared query-resource group. No index types or query parameters.
struct SearchExecutionAdmission {
    bool valid{false};
    uint32_t slots{0};
    uint32_t limit{0};
    uint32_t callers{0};
    uint32_t busy{0};
    uint32_t available{0};
    uint32_t wanted{0};
    uint32_t granted{0};
};

// Internal prototype policy. Public SearchResource construction keeps PHASE.
enum class SearchExecutionRelease { PHASE, TASK };

// Process-group blocking-read domain. Pending and running helpers both own a
// permit, bounding accepted work independently of the CPU admission ledger.
class SearchReadResources {
private:
    uint32_t busy{0};
    uint64_t denied{0};
    std::mutex mutex;

public:
    explicit SearchReadResources(uint32_t count);
    uint32_t
    TryReserve(uint32_t wanted) {
        std::lock_guard<std::mutex> guard(mutex);
        const auto granted = std::min(wanted, workers - busy);
        busy += granted;
        denied += wanted - granted;
        return granted;
    }
    void
    Release(uint32_t count) {
        std::lock_guard<std::mutex> guard(mutex);
        assert(count <= busy);
        busy -= count;
    }
    struct Snapshot {
        uint32_t busy;
        uint64_t denied;
    };
    Snapshot
    GetSnapshot() {
        std::lock_guard<std::mutex> guard(mutex);
        return {busy, denied};
    }
    const uint32_t workers;
    std::atomic<uint32_t> running{0};
    std::atomic<uint64_t> failures{0};
    // Worker shutdown precedes destruction of the ledger and its mutex.
    SafeThreadPoolPtr pool;
};

uint32_t
DefaultSearchReadWorkers(uint32_t cpu_slots);

class SearchExecutionBroker;
class SearchExecutionContext {
public:
    explicit SearchExecutionContext(std::optional<uint32_t> maximum = {},
                                    SearchExecutionRelease release = SearchExecutionRelease::PHASE);
    uint32_t
    TryReserve(uint32_t wanted, SearchExecutionAdmission* snapshot = nullptr) {
        std::lock_guard<std::mutex> guard(mutex);
        const auto available = slots > callers + busy ? slots - callers - busy : 0;
        const auto count = std::min({wanted, limit - busy, available});
        if (snapshot != nullptr) {
            *snapshot = {true, slots, limit, callers, busy, available, wanted, count};
        }
        busy += count;
        return count;
    }
    void
    NotifyCapacity() noexcept;
    // Internal prototype control, fixed before queries start.
    bool fair_backfill{false};
    std::shared_ptr<SearchExecutionBroker> broker;
    uint32_t slots;
    uint32_t limit;
    const SearchExecutionRelease release;
    // Both counters are guarded by mutex, including reservation release.
    // Admission maintains busy <= limit; limit is fixed at construction.
    uint32_t callers{0};
    uint32_t busy{0};
    std::mutex mutex;
    SafeThreadPoolPtr pool;
    // Set only before publication; nullptr preserves the original shared pool.
    std::unique_ptr<SearchReadResources> reads;
};

// Counts the calling thread as well as its reserved background slots. Keep this
// reservation alive until every submitted task has joined, including on errors.
class SearchExecutionReservation {
public:
    explicit SearchExecutionReservation(SearchExecutionContext& resources) : owner(resources) {
        std::lock_guard<std::mutex> guard(owner.mutex);
        ++owner.callers;
    }
    ~SearchExecutionReservation() {
        {
            std::lock_guard<std::mutex> guard(owner.mutex);
            owner.busy -= extra;
            --owner.callers;
        }
        owner.NotifyCapacity();
    }
    SearchExecutionReservation(const SearchExecutionReservation&) = delete;
    SearchExecutionReservation&
    operator=(const SearchExecutionReservation&) = delete;

    // Called once by each successfully started background task, including errors.
    // Until all futures join, extra and completed are protected by owner.mutex.
    void
    CompleteExtra() {
        if (owner.release == SearchExecutionRelease::PHASE) {
            return;
        }
        {
            std::lock_guard<std::mutex> guard(owner.mutex);
            assert(extra > 0 && owner.busy > 0);
            --extra;
            --owner.busy;
            ++completed;
        }
        owner.NotifyCapacity();
    }
    SearchExecutionContext& owner;
    uint32_t extra{0};
    uint32_t completed{0};
};
// This guard belongs to the running task, never to its queued callable copy.
// Rejected/unstarted submissions remain owned by the enclosing reservation.
class SearchExecutionWorkerCompletion {
public:
    explicit SearchExecutionWorkerCompletion(SearchExecutionReservation* reservation)
        : reservation_(reservation) {
    }
    ~SearchExecutionWorkerCompletion() {
        if (reservation_ != nullptr) {
            reservation_->CompleteExtra();
        }
    }
    SearchExecutionWorkerCompletion(const SearchExecutionWorkerCompletion&) = delete;
    SearchExecutionWorkerCompletion&
    operator=(const SearchExecutionWorkerCompletion&) = delete;

private:
    SearchExecutionReservation* reservation_;
};
}  // namespace vsag
