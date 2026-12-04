// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sparse_read_execution.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <vector>

#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/sindi_cpu_timer.h"
#include "sparse_query_profile.h"
#if HAVE_LIBAIO
#include "io/async_io/aio_context.h"
#endif

namespace vsag {
namespace {
class ReadReservation {
public:
    ReadReservation(SearchReadResources& resources, uint32_t wanted)
        : owner(resources), remaining(resources.TryReserve(wanted)) {
    }
    ~ReadReservation() {
        owner.Release(remaining.load());
    }
    void
    Complete() {
        --remaining;
        owner.Release(1);
    }
    SearchReadResources& owner;
    std::atomic<uint32_t> remaining;
};
class ReadCompletion {
public:
    explicit ReadCompletion(ReadReservation* reservation) : reservation_(reservation) {
        if (reservation_ != nullptr) {
            ++reservation_->owner.running;
        }
    }
    ~ReadCompletion() {
        if (reservation_ != nullptr) {
            --reservation_->owner.running;
            reservation_->Complete();
        }
    }

private:
    ReadReservation* reservation_;
};
}  // namespace
bool
CanParallelizeSparseReads(const SparseReadExecution& execution, uint64_t count) {
    if (execution.requested <= 1 or count == 0) {
        return false;
    }
#if HAVE_LIBAIO
    if (count <= IOContext::DEFAULT_REQUEST_COUNT or execution.resources == nullptr) {
        return false;
    }
    const auto& pool =
        execution.resources->reads ? execution.resources->reads->pool : execution.resources->pool;
    return pool and not pool->RequiresInlineExecution();
#else
    return false;
#endif
}

void
ReadSparseRanges(SparseReadExecution& execution,
                 uint64_t count,
                 const std::function<void(uint64_t, uint64_t)>& read) {
    execution.granted = 1;
    if (execution.resources != nullptr and execution.resources->reads != nullptr) {
        execution.isolated = true;
        execution.io_workers = execution.resources->reads->workers;
    }
    if (not CanParallelizeSparseReads(execution, count)) {
        execution.tasks = count != 0 ? 1U : 0U;
        if (count != 0) {
            uint64_t read_ns = 0;
            try {
                QueryProfileTimer timer(execution.profile_search ? &read_ns : nullptr);
                read(0, count);
            } catch (...) {
                execution.read_sum_ns += read_ns;
                execution.read_max_ns = std::max(execution.read_max_ns, read_ns);
                if (execution.resources != nullptr and execution.resources->reads != nullptr) {
                    ++execution.resources->reads->failures;
                }
                throw;
            }
            execution.read_sum_ns += read_ns;
            execution.read_max_ns = std::max(execution.read_max_ns, read_ns);
        }
        return;
    }
    uint32_t maximum = 1;
#if HAVE_LIBAIO
    const auto batches = count / IOContext::DEFAULT_REQUEST_COUNT +
                         static_cast<uint64_t>(count % IOContext::DEFAULT_REQUEST_COUNT != 0);
    maximum = static_cast<uint32_t>(std::min<uint64_t>(execution.requested, batches));
#endif
    auto* resources = execution.resources;
    std::optional<SearchExecutionReservation> cpu_reservation;
    std::optional<ReadReservation> io_reservation;
    uint32_t extra = 0;
    {
        QueryProfileTimer timer(execution.profile_search ? &execution.admission_ns : nullptr);
        if (resources->reads != nullptr) {
            io_reservation.emplace(*resources->reads, maximum - 1);
            extra = io_reservation->remaining.load();
            execution.denied_helpers += maximum - 1 - extra;
        } else {
            cpu_reservation.emplace(*resources);
            cpu_reservation->extra = resources->TryReserve(maximum - 1);
            extra = cpu_reservation->extra;
        }
    }
    const auto slots = extra + 1;
    execution.granted = slots;
    execution.tasks = slots;
    std::vector<uint64_t> read_times(slots, 0);
    std::vector<uint64_t> queue_times(execution.profile_search ? slots : 0, 0);
    std::vector<std::chrono::steady_clock::time_point> submitted(execution.profile_search ? slots
                                                                                          : 0);
    std::vector<SindiCpuTime> cpu(slots);
    std::atomic<bool> failed{false};
    const auto run = [&](uint32_t slot) {
        SearchExecutionWorkerCompletion completion(slot != 0 and cpu_reservation ? &*cpu_reservation
                                                                                 : nullptr);
        ReadCompletion io_completion(slot != 0 and io_reservation ? &*io_reservation : nullptr);
        if (slot != 0 and execution.profile_search) {
            queue_times[slot] =
                static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now() - submitted[slot])
                                          .count());
        }
        SindiCpuTimer cpu_timer(execution.profile_cpu and slot != 0, cpu[slot]);
        try {
            if (failed.load(std::memory_order_relaxed)) {
                return;
            }
            const auto first = (count / slots) * slot + std::min<uint64_t>(count % slots, slot);
            const auto length = count / slots + static_cast<uint64_t>(slot < count % slots);
            QueryProfileTimer timer(execution.profile_search ? &read_times[slot] : nullptr);
            read(first, length);
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            throw;
        }
    };
    std::vector<std::future<void>> futures;
    futures.reserve(slots - 1);
    std::exception_ptr failure;
    try {
        for (uint32_t slot = 1; slot < slots; ++slot) {
            if (execution.profile_search) {
                submitted[slot] = std::chrono::steady_clock::now();
            }
            const auto& pool = resources->reads ? resources->reads->pool : resources->pool;
            futures.push_back(pool->GeneralEnqueue(run, slot));
        }
        run(0);
    } catch (...) {
        failure = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
    }
    {
        QueryProfileTimer timer(execution.profile_search ? &execution.wait_ns : nullptr);
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (failure == nullptr) {
                    failure = std::current_exception();
                }
            }
        }
    }
    for (uint32_t slot = 0; slot < slots; ++slot) {
        execution.read_sum_ns += read_times[slot];
        execution.read_max_ns = std::max(execution.read_max_ns, read_times[slot]);
        if (execution.profile_search) {
            execution.queue_sum_ns += queue_times[slot];
            execution.queue_max_ns = std::max(execution.queue_max_ns, queue_times[slot]);
        }
        if (execution.profile_cpu and slot != 0) {
            execution.worker_cpu_available &= cpu[slot].available;
            execution.worker_cpu_ns += cpu[slot].nanoseconds;
        }
    }
    io_reservation.reset();
    if (failure != nullptr and resources->reads != nullptr) {
        ++resources->reads->failures;
    }
    if (failure != nullptr) {
        std::rethrow_exception(failure);
    }
}
}  // namespace vsag
