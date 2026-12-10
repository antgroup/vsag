// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "impl/searcher/search_execution_context.h"
#include "unittest.h"
#include "vsag/engine.h"

using namespace vsag;
namespace {
void
Configure(SearchExecutionContext& context, uint32_t slots) {
    context.slots = slots;
    context.limit = slots - 1;
    auto threads = Engine::CreateThreadPool(slots - 1);
    if (not threads.has_value()) {
        throw std::runtime_error("test worker startup failed");
    }
    context.pool = std::make_shared<SafeThreadPool>(threads.value());
}

class RejectSecondPool final : public ThreadPool {
public:
    explicit RejectSecondPool(std::shared_ptr<ThreadPool> pool) : pool_(std::move(pool)) {
    }
    std::future<void>
    Enqueue(std::function<void()> task) override {
        if (calls_++ != 0) {
            throw std::runtime_error("controlled submission failure");
        }
        return pool_->Enqueue(std::move(task));
    }
    void
    WaitUntilEmpty() override {
        pool_->WaitUntilEmpty();
    }
    void
    SetQueueSizeLimit(uint64_t value) override {
        pool_->SetQueueSizeLimit(value);
    }
    void
    SetPoolSize(uint64_t value) override {
        pool_->SetPoolSize(value);
    }

private:
    std::shared_ptr<ThreadPool> pool_;
    uint32_t calls_{0};
};

uint64_t
Work(uint64_t seed) {
    uint64_t value = seed + 1;
    for (uint64_t i = 0; i < 200000; ++i) {
        value = value * 6364136223846793005ULL + 1442695040888963407ULL;
        value ^= value >> 13;
    }
    return value;
}
}  // namespace

TEST_CASE("Admission snapshot identifies caller and background saturation",
          "[ut][SearchResource][AdmissionProbe]") {
    SearchExecutionContext context(0);
    context.slots = 8;
    context.limit = 7;
    SearchExecutionAdmission first, second, third;
    {
        SearchExecutionReservation a(context);
        a.extra = context.TryReserve(3, &first);
        SearchExecutionReservation b(context);
        b.extra = context.TryReserve(3, &second);
        SearchExecutionReservation c(context);
        c.extra = context.TryReserve(3, &third);
        REQUIRE(first.valid);
        REQUIRE(first.callers == 1);
        REQUIRE(first.busy == 0);
        REQUIRE(first.available == 7);
        REQUIRE(first.granted == 3);
        REQUIRE(second.callers == 2);
        REQUIRE(second.busy == 3);
        REQUIRE(second.granted == 3);
        REQUIRE(third.callers == 3);
        REQUIRE(third.busy == 6);
        REQUIRE(third.available == 0);
        REQUIRE(third.wanted == 3);
        REQUIRE(third.granted == 0);
    }
    REQUIRE(context.busy == 0);
    REQUIRE(context.callers == 0);
}

TEST_CASE("Completed helpers become available before a slow caller leaves",
          "[ut][SearchResource][AdmissionProbe]") {
    const auto policy = GENERATE(SearchExecutionRelease::PHASE, SearchExecutionRelease::TASK);
    SearchExecutionContext context(0, policy);
    Configure(context, 4);
    {
        SearchExecutionReservation first(context);
        first.extra = context.TryReserve(3);
        REQUIRE(first.extra == 3);
        std::vector<std::future<void>> helpers;
        for (uint32_t i = 0; i < 3; ++i) {
            helpers.push_back(context.pool->GeneralEnqueue(
                [&] { SearchExecutionWorkerCompletion done(&first); }));
        }
        for (auto& future : helpers) future.get();
        const bool task = policy == SearchExecutionRelease::TASK;
        REQUIRE(first.completed == (task ? 3 : 0));
        REQUIRE(context.busy == (task ? 0 : 3));
        SearchExecutionReservation next(context);
        SearchExecutionAdmission snapshot;
        next.extra = context.TryReserve(3, &snapshot);
        // The unfinished first caller still occupies one logical CPU slot.
        REQUIRE(next.extra == (task ? 2 : 0));
        REQUIRE(snapshot.callers == 2);
        REQUIRE(snapshot.available == (task ? 2 : 0));
    }
    REQUIRE(context.busy == 0);
    REQUIRE(context.callers == 0);
}

TEST_CASE("Throwing helper returns its task permit exactly once",
          "[ut][SearchResource][AdmissionProbe]") {
    SearchExecutionContext context(0, SearchExecutionRelease::TASK);
    Configure(context, 4);
    {
        SearchExecutionReservation reservation(context);
        reservation.extra = context.TryReserve(1);
        auto future = context.pool->GeneralEnqueue([&] {
            SearchExecutionWorkerCompletion done(&reservation);
            throw std::runtime_error("controlled worker error");
        });
        REQUIRE_THROWS_AS(future.get(), std::runtime_error);
        REQUIRE(reservation.completed == 1);
        REQUIRE(reservation.extra == 0);
        REQUIRE(context.busy == 0);
        REQUIRE(context.callers == 1);
    }
    REQUIRE(context.busy == 0);
    REQUIRE(context.callers == 0);
}

TEST_CASE("Unsubmitted permits stay owned by phase cleanup",
          "[ut][SearchResource][AdmissionProbe]") {
    SearchExecutionContext context(0, SearchExecutionRelease::TASK);
    Configure(context, 4);
    auto rejected = std::make_shared<RejectSecondPool>(context.pool);
    auto wrapper = std::make_shared<SafeThreadPool>(rejected);
    {
        SearchExecutionReservation reservation(context);
        reservation.extra = context.TryReserve(3);
        auto first =
            wrapper->GeneralEnqueue([&] { SearchExecutionWorkerCompletion done(&reservation); });
        REQUIRE_THROWS_AS(wrapper->GeneralEnqueue([] {}), std::runtime_error);
        first.get();
        REQUIRE(reservation.completed == 1);
        REQUIRE(reservation.extra == 2);
        REQUIRE(context.busy == 2);
    }
    REQUIRE(context.busy == 0);
    REQUIRE(context.callers == 0);
}

TEST_CASE("Concurrent releases and admission preserve the shared budget",
          "[ut][SearchResource][AdmissionProbe]") {
    SearchExecutionContext context(0, SearchExecutionRelease::TASK);
    Configure(context, 4);
    std::atomic<uint64_t> complete{0};
    std::atomic<bool> invalid{false};
    std::vector<std::future<void>> producers;
    for (uint32_t i = 0; i < 4; ++i) {
        producers.push_back(std::async(std::launch::async, [&] {
            for (uint32_t j = 0; j < 100; ++j) {
                SearchExecutionReservation reservation(context);
                reservation.extra = context.TryReserve(1);
                if (reservation.extra != 0) {
                    auto future = context.pool->GeneralEnqueue([&] {
                        SearchExecutionWorkerCompletion done(&reservation);
                        ++complete;
                    });
                    future.get();
                } else {
                    ++complete;
                }
                std::lock_guard<std::mutex> guard(context.mutex);
                if (context.busy > context.limit)
                    invalid = true;
            }
        }));
    }
    for (auto& future : producers) future.get();
    REQUIRE(complete.load() == 400);
    REQUIRE_FALSE(invalid.load());
    REQUIRE(context.busy == 0);
    REQUIRE(context.callers == 0);
}

TEST_CASE("Task release does not dynamically expand an already admitted group",
          "[ut][SearchResource][AdmissionProbe]") {
    SearchExecutionContext context(0, SearchExecutionRelease::TASK);
    Configure(context, 4);
    SearchExecutionReservation first(context);
    first.extra = context.TryReserve(3);
    SearchExecutionReservation second(context);
    second.extra = context.TryReserve(3);
    REQUIRE(second.extra == 0);
    std::vector<std::future<void>> helpers;
    for (uint32_t i = 0; i < 3; ++i)
        helpers.push_back(
            context.pool->GeneralEnqueue([&] { SearchExecutionWorkerCompletion done(&first); }));
    for (auto& future : helpers) future.get();
    REQUIRE(context.busy == 0);
    REQUIRE(second.extra == 0);
    // A new attempt can use reclaimed capacity; an existing group needs a
    // separate fair backfill mechanism, which this prototype does not invent.
    second.extra = context.TryReserve(3);
    REQUIRE(second.extra == 2);
}

TEST_CASE("Controlled permit reclamation performance screen", "[.AdmissionProbePerformance]") {
    std::vector<double> timings[2];
    uint64_t reference = 0;
    for (uint64_t i = 0; i < 24; ++i) reference += Work(i);
    for (uint32_t iteration = 0; iteration < 12; ++iteration) {
        for (uint32_t order = 0; order < 2; ++order) {
            const uint32_t variant = (iteration % 2) ? 1 - order : order;
            const auto policy =
                variant == 0 ? SearchExecutionRelease::PHASE : SearchExecutionRelease::TASK;
            SearchExecutionContext context(0, policy);
            Configure(context, 4);
            SearchExecutionReservation retained(context);
            retained.extra = context.TryReserve(3);
            std::vector<std::future<void>> finished;
            for (uint32_t i = 0; i < 3; ++i)
                finished.push_back(context.pool->GeneralEnqueue(
                    [&] { SearchExecutionWorkerCompletion done(&retained); }));
            for (auto& future : finished) future.get();
            auto start = std::chrono::steady_clock::now();
            SearchExecutionReservation contender(context);
            contender.extra = context.TryReserve(3);
            const auto width = contender.extra + 1;
            std::atomic<uint64_t> next{0}, checksum{0};
            auto run = [&](uint32_t slot) {
                SearchExecutionWorkerCompletion done(slot == 0 ? nullptr : &contender);
                uint64_t sum = 0;
                for (auto i = next.fetch_add(1); i < 24; i = next.fetch_add(1)) sum += Work(i);
                checksum.fetch_add(sum);
            };
            std::vector<std::future<void>> tasks;
            for (uint32_t i = 1; i < width; ++i)
                tasks.push_back(context.pool->GeneralEnqueue(run, i));
            run(0);
            for (auto& future : tasks) future.get();
            auto elapsed =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                    .count();
            REQUIRE(checksum.load() == reference);
            REQUIRE(width == (variant == 0 ? 1 : 3));
            if (iteration >= 2)
                timings[variant].push_back(elapsed);
        }
    }
    for (uint32_t variant = 0; variant < 2; ++variant) {
        std::sort(timings[variant].begin(), timings[variant].end());
        std::cout << "PERMIT_RECLAIM_SCREEN variant=" << variant
                  << " samples=" << timings[variant].size()
                  << " median_us=" << timings[variant][timings[variant].size() / 2]
                  << " max_us=" << timings[variant].back() << std::endl;
    }
}
