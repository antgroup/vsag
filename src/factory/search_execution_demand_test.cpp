// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#include "impl/searcher/search_execution_demand.h"

#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "impl/searcher/search_execution_context.h"
#include "unittest.h"
#include "vsag/engine.h"
using namespace vsag;
namespace {
std::shared_ptr<SearchExecutionContext>
DemandContext(uint32_t workers) {
    auto context = std::make_shared<SearchExecutionContext>(0, SearchExecutionRelease::TASK);
    context->slots = workers + 1;
    context->limit = workers;
    auto pool = Engine::CreateThreadPool(workers);
    if (!pool.has_value()) {
        throw std::runtime_error("test worker startup failed");
    }
    context->pool = std::make_shared<SafeThreadPool>(pool.value());
    return context;
}
}  // namespace

TEST_CASE("Cooperative demand refills after legacy reservation returns",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    context->slots = 4;
    SearchExecutionReservation caller(*context);
    std::vector<std::shared_ptr<SearchExecutionPermit>> tokens;
    bool failed = false;
    SearchExecutionDemand demand(
        context,
        4,
        [&](uint32_t, auto permit) {
            tokens.push_back(std::move(permit));
            return true;
        },
        [&](auto) { failed = true; });
    {
        SearchExecutionReservation blocker(*context);
        blocker.extra = context->TryReserve(3);
        REQUIRE(blocker.extra == 2);
        demand.SetReady(true);
        REQUIRE(tokens.empty());
    }
    REQUIRE(tokens.size() == 3);
    REQUIRE(context->busy == 3);
    demand.SetReady(false);
    demand.Close();
    tokens.clear();
    REQUIRE(context->busy == 0);
    REQUIRE_FALSE(failed);
}

TEST_CASE("Returning helper serves waiting groups before reclaiming its slot",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(2);
    context->slots = 3;
    SearchExecutionReservation caller(*context);
    std::vector<std::shared_ptr<SearchExecutionPermit>> a, b, c;
    std::atomic<uint32_t> failures{0};
    auto fail = [&](auto) { ++failures; };
    SearchExecutionDemand first(
        context,
        2,
        [&](uint32_t, auto p) {
            a.push_back(std::move(p));
            return true;
        },
        fail);
    SearchExecutionDemand second(
        context,
        2,
        [&](uint32_t, auto p) {
            b.push_back(std::move(p));
            return true;
        },
        fail);
    SearchExecutionDemand third(
        context,
        2,
        [&](uint32_t, auto p) {
            c.push_back(std::move(p));
            return true;
        },
        fail);
    first.SetReady(true);
    second.SetReady(true);
    third.SetReady(true);
    REQUIRE(a.size() == 1);
    REQUIRE(b.size() == 1);
    REQUIRE(c.empty());
    REQUIRE(first.ShouldYield());
    a.front()->Release();
    REQUIRE(c.size() == 1);
    REQUIRE(a.size() == 1);
    b.front()->Release();
    REQUIRE(a.size() == 2);
    first.Close();
    second.Close();
    third.Close();
    for (auto* tokens : {&a, &b, &c}) {
        for (auto& permit : *tokens) {
            permit->Release();
            permit->Release();
        }
    }
    REQUIRE(context->busy == 0);
    REQUIRE(failures.load() == 0);
}

TEST_CASE("Cooperative submission failure returns capacity and stops that demand",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    context->slots = 4;
    SearchExecutionReservation caller(*context);
    std::atomic<uint32_t> failures{0}, attempts{0};
    SearchExecutionDemand demand(
        context,
        4,
        [&](uint32_t, auto) -> bool {
            ++attempts;
            throw std::runtime_error("rejected");
        },
        [&](std::exception_ptr e) {
            REQUIRE(e != nullptr);
            ++failures;
        });
    demand.SetReady(true);
    REQUIRE(attempts.load() == 1);
    REQUIRE(failures.load() == 1);
    REQUIRE(context->busy == 0);
    demand.SetReady(true);
    REQUIRE(attempts.load() == 1);
    demand.Close();
}

TEST_CASE("Close waits for a submission outside the resource lock",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    context->slots = 4;
    SearchExecutionReservation caller(*context);
    std::promise<void> entered, release;
    auto gate = release.get_future().share();
    std::shared_ptr<SearchExecutionPermit> retained;
    SearchExecutionDemand demand(
        context,
        2,
        [&](uint32_t, auto permit) {
            entered.set_value();
            gate.wait();
            retained = std::move(permit);
            return true;
        },
        [&](auto) {});
    auto activate = std::async(std::launch::async, [&] { demand.SetReady(true); });
    const bool started =
        entered.get_future().wait_for(std::chrono::seconds(2)) == std::future_status::ready;
    if (!started) {
        release.set_value();
    }
    REQUIRE(started);
    // TryReserve can take the resource lock while the submit callback is blocked.
    SearchExecutionAdmission snapshot;
    auto extra = context->TryReserve(0, &snapshot);
    REQUIRE(extra == 0);
    REQUIRE(snapshot.busy == 1);
    auto close = std::async(std::launch::async, [&] { demand.Close(); });
    auto status = close.wait_for(std::chrono::milliseconds(10));
    release.set_value();
    REQUIRE(status == std::future_status::timeout);
    REQUIRE(close.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    close.get();
    activate.get();
    REQUIRE(retained != nullptr);
    retained->Release();
    REQUIRE(context->busy == 0);
}

TEST_CASE("Cooperative worker release refills a live single-slot group",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    context->slots = 4;
    SearchExecutionReservation caller(*context);
    std::mutex mutex;
    std::vector<std::future<void>> jobs;
    std::atomic<uint32_t> remaining{100}, completed{0}, invalid{0}, failures{0};
    SearchExecutionDemand* active = nullptr;
    SearchExecutionDemand demand(
        context,
        4,
        [&](uint32_t slot, auto permit) {
            auto future = context->pool->GeneralEnqueue([&, slot, permit = std::move(permit)] {
                if (slot < 1 || slot > 3) {
                    ++invalid;
                }
                auto before = remaining.load();
                while (before != 0 && !remaining.compare_exchange_weak(before, before - 1)) {
                }
                if (before <= 1) {
                    active->SetReady(false);
                }
                if (before != 0) {
                    ++completed;
                }
                permit->Release();
            });
            std::lock_guard<std::mutex> lock(mutex);
            jobs.push_back(std::move(future));
            return true;
        },
        [&](auto) {
            ++failures;
            remaining = 0;
        });
    active = &demand;
    demand.SetReady(true);
    // Poll completion only for this bounded test; production has an explicit work completion signal.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (remaining.load() != 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    demand.Close();
    for (auto& job : jobs) job.get();
    REQUIRE(completed.load() == 100);
    REQUIRE(invalid.load() == 0);
    REQUIRE(failures.load() == 0);
    REQUIRE(context->busy == 0);
}

TEST_CASE("Missing cooperative submission retention fails without leaking permits",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    context->slots = 4;
    SearchExecutionReservation caller(*context);
    uint32_t failures = 0;
    SearchExecutionDemand demand(
        context, 4, [](uint32_t, auto) { return true; }, [&](auto) { ++failures; });
    demand.SetReady(true);
    REQUIRE(failures == 1);
    REQUIRE(context->busy == 0);
    demand.Close();
    demand.Close();
    REQUIRE(context->callers == 1);
}

TEST_CASE("Cooperative failure survives a throwing failure callback",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    SearchExecutionReservation caller(*context);
    SearchExecutionDemand demand(
        context,
        4,
        [](uint32_t, auto) -> bool { throw std::runtime_error("submission rejected"); },
        [](auto) { throw std::runtime_error("failure callback rejected"); });
    demand.SetReady(true);
    demand.Close();
    auto failure = demand.GetFailure();
    REQUIRE(failure != nullptr);
    std::string message;
    try {
        std::rethrow_exception(failure);
    } catch (const std::runtime_error& error) {
        message = error.what();
    }
    REQUIRE(message == "submission rejected");
    REQUIRE(context->busy == 0);
}

TEST_CASE("Released permit copies do not retain the owning execution pool",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    std::weak_ptr<SearchExecutionContext> weak = context;
    std::shared_ptr<SearchExecutionPermit> retained;
    {
        SearchExecutionReservation caller(*context);
        SearchExecutionDemand demand(
            context,
            2,
            [&](uint32_t, auto permit) {
                retained = std::move(permit);
                return true;
            },
            [](auto) {});
        demand.SetReady(true);
        demand.Close();
        REQUIRE(retained != nullptr);
        retained->Release();
        REQUIRE(context->busy == 0);
    }
    context.reset();
    REQUIRE(weak.expired());
    retained->Release();
}

TEST_CASE("Cooperative demand rejects invalid or nested registrations",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    auto submit = [](uint32_t, auto) { return true; };
    auto failure = [](auto) {};
    REQUIRE_THROWS_AS(SearchExecutionDemand(nullptr, 2, submit, failure), std::invalid_argument);
    REQUIRE_THROWS_AS(SearchExecutionDemand(context, 0, submit, failure), std::invalid_argument);
    REQUIRE_THROWS_AS(SearchExecutionDemand(context, 513, submit, failure), std::invalid_argument);
    REQUIRE_THROWS_AS(SearchExecutionDemand(context, 2, {}, failure), std::invalid_argument);
    REQUIRE_THROWS_AS(SearchExecutionDemand(context, 2, submit, {}), std::invalid_argument);
    auto no_pool = std::make_shared<SearchExecutionContext>(0);
    REQUIRE_THROWS_AS(SearchExecutionDemand(no_pool, 2, submit, failure), std::invalid_argument);
    auto nested = context->pool->GeneralEnqueue([&] {
        try {
            SearchExecutionDemand demand(context, 2, submit, failure);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    });
    REQUIRE(nested.get());
    REQUIRE(context->busy == 0);
}

TEST_CASE("Deferred resources do not spin and retry on a later capacity event",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    SearchExecutionReservation caller(*context);
    uint32_t attempts = 0;
    uint32_t failures = 0;
    bool available = false;
    std::vector<std::shared_ptr<SearchExecutionPermit>> retained;
    SearchExecutionDemand demand(
        context,
        4,
        [&](uint32_t, auto token) {
            ++attempts;
            if (!available) {
                return false;
            }
            retained.push_back(std::move(token));
            return true;
        },
        [&](auto) { ++failures; });
    demand.SetReady(true);
    REQUIRE(attempts == 1);
    REQUIRE(context->busy == 0);
    REQUIRE(demand.DeferredCount() == 1);
    context->NotifyCapacity();
    REQUIRE(attempts == 2);
    REQUIRE(demand.DeferredCount() == 2);
    available = true;
    context->NotifyCapacity();
    REQUIRE(retained.size() == 3);
    REQUIRE(context->busy == 3);
    demand.Close();
    retained.clear();
    REQUIRE(failures == 0);
    REQUIRE(context->busy == 0);
}

TEST_CASE("Capacity arriving during a deferred submit is not lost",
          "[ut][SearchResource][SearchDemand]") {
    auto context = DemandContext(3);
    SearchExecutionReservation caller(*context);
    std::promise<void> entered, proceed;
    auto gate = proceed.get_future().share();
    uint32_t attempts = 0;
    std::shared_ptr<SearchExecutionPermit> retained;
    SearchExecutionDemand demand(
        context,
        2,
        [&](uint32_t, auto permit) {
            if (++attempts == 1) {
                entered.set_value();
                gate.wait();
                return false;
            }
            retained = std::move(permit);
            return true;
        },
        [](auto) {});
    auto activate = std::async(std::launch::async, [&] { demand.SetReady(true); });
    const auto status = entered.get_future().wait_for(std::chrono::seconds(2));
    context->NotifyCapacity();
    proceed.set_value();
    activate.get();
    REQUIRE(status == std::future_status::ready);
    REQUIRE(attempts == 2);
    REQUIRE(retained != nullptr);
    REQUIRE(demand.DeferredCount() == 1);
    demand.Close();
    retained->Release();
    REQUIRE(context->busy == 0);
}
