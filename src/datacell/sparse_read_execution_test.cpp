// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "datacell/sparse_read_execution.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/search_execution_demand.h"
#include "unittest.h"
#include "vsag/engine.h"
#if HAVE_LIBAIO
#include "io/async_io/aio_context.h"
#endif

namespace vsag {
TEST_CASE("Sparse read execution preserves range coverage and releases admission",
          "[ut][SparseReadExecution]") {
    const uint32_t background_workers = GENERATE(0U, 3U);
    const auto release = GENERATE(SearchExecutionRelease::PHASE, SearchExecutionRelease::TASK);
    SearchExecutionContext resources(background_workers, release);
    SparseReadExecution execution;
    execution.resources = &resources;
    execution.requested = 4;
    std::array<std::atomic<uint32_t>, 301> visits{};
    ReadSparseRanges(execution, visits.size(), [&](uint64_t first, uint64_t count) {
        for (uint64_t i = first; i < first + count; ++i) {
            ++visits[i];
        }
    });
    for (const auto& visit : visits) {
        REQUIRE(visit.load() == 1);
    }
    REQUIRE(resources.busy == 0);
    REQUIRE(resources.callers == 0);
    REQUIRE(execution.read_sum_ns == 0);
    REQUIRE(execution.worker_cpu_ns == 0);
#if HAVE_LIBAIO
    REQUIRE(execution.granted == std::min({4U, resources.limit + 1, resources.slots}));
#else
    REQUIRE(execution.granted == 1);
#endif
    SECTION("already concurrent single batch remains intact") {
        SparseReadExecution single;
        single.resources = &resources;
        single.requested = 4;
        uint64_t calls = 0;
        ReadSparseRanges(single, 100, [&](uint64_t first, uint64_t count) {
            REQUIRE(first == 0);
            REQUIRE(count == 100);
            ++calls;
        });
        REQUIRE(calls == 1);
        REQUIRE(single.granted == 1);
    }
    SECTION("failure drains and resource group can be reused") {
        std::atomic<uint32_t> active{0};
        REQUIRE_THROWS_AS(ReadSparseRanges(execution,
                                           301,
                                           [&](uint64_t, uint64_t) {
                                               struct Guard {
                                                   std::atomic<uint32_t>& value;
                                                   explicit Guard(std::atomic<uint32_t>& value)
                                                       : value(value) {
                                                       ++value;
                                                   }
                                                   ~Guard() {
                                                       --value;
                                                   }
                                               } guard(active);
                                               throw std::runtime_error("read failure");
                                           }),
                          std::runtime_error);
        REQUIRE(active.load() == 0);
        REQUIRE(resources.busy == 0);
        REQUIRE(resources.callers == 0);
        REQUIRE_NOTHROW(ReadSparseRanges(execution, 301, [](uint64_t, uint64_t) {}));
    }
    SECTION("nested pool call executes inline") {
        if (not resources.pool) {
            REQUIRE(execution.granted == 1);
            return;
        }
        resources.pool
            ->GeneralEnqueue([&] {
                SparseReadExecution nested;
                nested.resources = &resources;
                nested.requested = 4;
                uint64_t covered = 0;
                ReadSparseRanges(nested, 301, [&](uint64_t first, uint64_t count) {
                    if (first != 0 || count != 301)
                        throw std::logic_error("nested read split");
                    covered += count;
                });
                if (covered != 301 || nested.granted != 1)
                    throw std::logic_error("nested admission");
            })
            .get();
        REQUIRE(resources.busy == 0);
        REQUIRE(resources.callers == 0);
    }
}

#if HAVE_LIBAIO
TEST_CASE("Read helper completion refills CPU demand before the read phase drains",
          "[ut][SparseReadExecution][SearchDemand]") {
    auto resources = std::make_shared<SearchExecutionContext>(0, SearchExecutionRelease::TASK);
    auto pool = Engine::CreateThreadPool(3);
    REQUIRE(pool.has_value());
    resources->pool = std::make_shared<SafeThreadPool>(pool.value());
    resources->slots = 4;
    resources->limit = 3;
    SparseReadExecution execution;
    execution.resources = resources.get();
    execution.requested = 4;
    std::promise<void> release_helpers, release_remainder, cpu_started;
    auto helpers_gate = release_helpers.get_future().share();
    auto remainder_gate = release_remainder.get_future().share();
    auto cpu_event = cpu_started.get_future();
    std::mutex mutex;
    std::condition_variable entered;
    uint32_t reads = 0;
    constexpr uint64_t batch = IOContext::DEFAULT_REQUEST_COUNT;
    auto read = std::async(std::launch::async, [&] {
        ReadSparseRanges(execution, batch * 4, [&](uint64_t first, uint64_t) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                ++reads;
            }
            entered.notify_all();
            const auto slot = first / batch;
            if (slot == 1 || slot == 2) {
                helpers_gate.wait();
            } else {
                remainder_gate.wait();
            }
        });
    });
    bool all_entered = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        all_entered = entered.wait_for(lock, std::chrono::seconds(2), [&] { return reads == 4; });
    }
    auto caller = std::make_unique<SearchExecutionReservation>(*resources);
    std::mutex futures_mutex;
    std::vector<std::future<void>> tasks;
    std::atomic<uint32_t> cpu_work{0};
    std::atomic<bool> failed{false};
    SearchExecutionDemand* active = nullptr;
    SearchExecutionDemand demand(
        resources,
        2,
        [&](uint32_t, auto permit) {
            std::lock_guard<std::mutex> lock(futures_mutex);
            tasks.emplace_back();
            try {
                tasks.back() = resources->pool->GeneralEnqueue([&, permit = std::move(permit)] {
                    active->SetReady(false);
                    ++cpu_work;
                    cpu_started.set_value();
                    permit->Release();
                });
            } catch (...) {
                tasks.pop_back();
                throw;
            }
            return true;
        },
        [&](auto) { failed = true; });
    active = &demand;
    demand.SetReady(all_entered);
    release_helpers.set_value();
    const auto cpu_status = cpu_event.wait_for(std::chrono::seconds(2));
    const auto read_status = read.wait_for(std::chrono::milliseconds(0));
    demand.Close();
    release_remainder.set_value();
    for (auto& task : tasks) {
        task.get();
    }
    read.get();
    caller.reset();
    REQUIRE(all_entered);
    REQUIRE(cpu_status == std::future_status::ready);
    REQUIRE(read_status == std::future_status::timeout);
    REQUIRE(cpu_work.load() == 1);
    REQUIRE_FALSE(failed.load());
    REQUIRE(execution.granted == 4);
    REQUIRE(resources->busy == 0);
    REQUIRE(resources->callers == 0);
}
#endif

#if HAVE_LIBAIO
TEST_CASE("Isolated reads preserve coverage and drain failures without CPU permits",
          "[ut][SparseReadExecution][IsolatedReads]") {
    const uint32_t workers = GENERATE(0U, 1U, 3U);
    SearchExecutionContext resources(0);
    resources.reads = std::make_unique<SearchReadResources>(workers);
    SparseReadExecution execution;
    execution.resources = &resources;
    execution.requested = 4;
    execution.profile_search = true;
    std::array<std::atomic<uint32_t>, 401> visits{};
    ReadSparseRanges(execution, visits.size(), [&](uint64_t first, uint64_t count) {
        for (auto i = first; i < first + count; ++i) {
            ++visits[i];
        }
    });
    for (const auto& visit : visits) {
        REQUIRE(visit.load() == 1);
    }
    REQUIRE(execution.isolated);
    REQUIRE(execution.io_workers == workers);
    REQUIRE(execution.granted == workers + 1);
    REQUIRE(resources.busy == 0);
    REQUIRE(resources.callers == 0);
    REQUIRE(resources.reads->GetSnapshot().busy == 0);
    REQUIRE(resources.reads->running.load() == 0);
    REQUIRE_THROWS_AS(
        ReadSparseRanges(
            execution, 401, [](uint64_t, uint64_t) { throw std::runtime_error("read failed"); }),
        std::runtime_error);
    REQUIRE(resources.reads->GetSnapshot().busy == 0);
    REQUIRE(resources.reads->running.load() == 0);
    REQUIRE_NOTHROW(ReadSparseRanges(execution, 401, [](uint64_t, uint64_t) {}));
    if (workers != 0) {
        auto nested = resources.reads->pool->GeneralEnqueue([&] {
            SparseReadExecution inner;
            inner.resources = &resources;
            inner.requested = 4;
            uint64_t calls = 0;
            ReadSparseRanges(inner, 401, [&](uint64_t first, uint64_t count) {
                if (first != 0 or count != 401) {
                    throw std::logic_error("nested read split");
                }
                ++calls;
            });
            return calls;
        });
        REQUIRE(nested.get() == 1);
    }
}

TEST_CASE("Isolated CPU and read helpers progress when the other domain is blocked",
          "[ut][SparseReadExecution][IsolatedReads]") {
    SearchExecutionContext resources(0);
    auto cpu_pool = Engine::CreateThreadPool(1);
    REQUIRE(cpu_pool.has_value());
    resources.pool = std::make_shared<SafeThreadPool>(cpu_pool.value());
    resources.slots = 2;
    resources.limit = 1;
    resources.reads = std::make_unique<SearchReadResources>(1);
    std::promise<void> cpu_release, cpu_entered, io_release;
    auto cpu_gate = cpu_release.get_future().share();
    auto io_gate = io_release.get_future().share();
    auto cpu_started = cpu_entered.get_future();
    SearchExecutionReservation blocker(resources);
    blocker.extra = resources.TryReserve(1);
    auto blocked_cpu = resources.pool->GeneralEnqueue([&] {
        cpu_entered.set_value();
        cpu_gate.wait();
    });
    const auto cpu_status = cpu_started.wait_for(std::chrono::seconds(2));
    std::mutex mutex;
    std::condition_variable cv;
    uint32_t entered = 0;
    SparseReadExecution execution;
    execution.resources = &resources;
    execution.requested = 2;
    auto reads = std::async(std::launch::async, [&] {
        ReadSparseRanges(execution, 201, [&](uint64_t, uint64_t) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                ++entered;
            }
            cv.notify_all();
            io_gate.wait();
        });
    });
    bool both_reads = false;
    {
        std::unique_lock<std::mutex> lock(mutex);
        both_reads = cv.wait_for(lock, std::chrono::seconds(2), [&] { return entered == 2; });
    }
    // This must complete on the caller even while all read helpers are busy.
    SparseReadExecution overflow;
    overflow.resources = &resources;
    overflow.requested = 2;
    std::atomic<uint64_t> covered{0};
    std::future<void> overflow_read;
    auto overflow_status = std::future_status::deferred;
    if (both_reads) {
        overflow_read = std::async(std::launch::async, [&] {
            ReadSparseRanges(overflow, 201, [&](uint64_t, uint64_t count) { covered += count; });
        });
        overflow_status = overflow_read.wait_for(std::chrono::seconds(2));
    }
    cpu_release.set_value();
    auto cpu_probe = resources.pool->GeneralEnqueue([] { return 42; });
    const auto probe_status = cpu_probe.wait_for(std::chrono::seconds(2));
    const auto read_status = reads.wait_for(std::chrono::milliseconds(0));
    io_release.set_value();
    reads.get();
    if (overflow_read.valid()) {
        overflow_read.get();
    }
    blocked_cpu.get();
    REQUIRE(overflow_status == std::future_status::ready);
    REQUIRE(cpu_status == std::future_status::ready);
    REQUIRE(both_reads);
    REQUIRE(probe_status == std::future_status::ready);
    REQUIRE(cpu_probe.get() == 42);
    REQUIRE(read_status == std::future_status::timeout);
    REQUIRE(execution.granted == 2);
    REQUIRE(overflow.granted == 1);
    REQUIRE(overflow.denied_helpers == 1);
    REQUIRE(covered.load() == 201);
    REQUIRE(resources.reads->GetSnapshot().busy == 0);
    REQUIRE(resources.reads->running.load() == 0);
    REQUIRE(resources.reads->GetSnapshot().denied == 1);
    REQUIRE(resources.busy == 1);
    REQUIRE(resources.callers == 1);
}

TEST_CASE("Isolated read submission failure drains accepted work and returns every permit",
          "[ut][SparseReadExecution][IsolatedReads]") {
    class RejectSecondRead final : public DefaultThreadPool {
    public:
        RejectSecondRead() : DefaultThreadPool(3) {
        }
        std::future<void>
        Enqueue(std::function<void()> task) override {
            if (submissions++ == 1) {
                throw std::runtime_error("controlled read submission failure");
            }
            return DefaultThreadPool::Enqueue(std::move(task));
        }
        uint32_t submissions{0};
    };
    SearchExecutionContext resources(0);
    resources.reads = std::make_unique<SearchReadResources>(3);
    resources.reads->pool = std::make_shared<SafeThreadPool>(std::make_shared<RejectSecondRead>());
    SparseReadExecution execution;
    execution.resources = &resources;
    execution.requested = 4;
    std::atomic<uint32_t> callbacks{0};
    REQUIRE_THROWS_AS(ReadSparseRanges(execution, 401, [&](uint64_t, uint64_t) { ++callbacks; }),
                      std::runtime_error);
    const auto completed = callbacks.load();
    REQUIRE(completed <= 1);
    REQUIRE(resources.reads->GetSnapshot().busy == 0);
    REQUIRE(resources.reads->running.load() == 0);
    REQUIRE(resources.reads->failures.load() == 1);
    REQUIRE(resources.busy == 0);
    REQUIRE(resources.callers == 0);
    auto pool = Engine::CreateThreadPool(3);
    REQUIRE(pool.has_value());
    resources.reads->pool = std::make_shared<SafeThreadPool>(pool.value());
    REQUIRE_NOTHROW(ReadSparseRanges(execution, 401, [](uint64_t, uint64_t) {}));
    REQUIRE(resources.reads->GetSnapshot().busy == 0);
}
#endif
}  // namespace vsag
