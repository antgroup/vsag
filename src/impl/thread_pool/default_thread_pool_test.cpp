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

#include "default_thread_pool.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "unittest.h"
#include "vsag/vsag.h"
using namespace vsag;

namespace {

struct ThreadExitProbe {
    std::atomic<uint64_t>* exited{nullptr};
    std::mutex* notify_mutex{nullptr};
    std::condition_variable* notify_cv{nullptr};

    ~ThreadExitProbe() {
        if (exited != nullptr) {
            // Delay thread TLS teardown slightly so a pool destructor that detaches
            // instead of joining returns before its worker threads finish exiting.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            exited->fetch_add(1, std::memory_order_acq_rel);
            if (notify_mutex != nullptr && notify_cv != nullptr) {
                std::lock_guard<std::mutex> lock(*notify_mutex);
                notify_cv->notify_all();
            }
        }
    }
};

void
arm_thread_exit_probe(std::atomic<uint64_t>& counter,
                      std::mutex* notify_mutex = nullptr,
                      std::condition_variable* notify_cv = nullptr) {
    thread_local ThreadExitProbe probe;
    probe.exited = &counter;
    probe.notify_mutex = notify_mutex;
    probe.notify_cv = notify_cv;
}

// Constructed during dynamic initialization before main() (and before DeferredWorkerReaper is
// initialized), in exact TU definition order:
//   1. g_early_static_exit_verifier  -> destroyed LAST, verifies late workers finished TLS exit
//   2. g_early_static_pool_holder    -> destroyed AFTER initial reaper atexit flush, triggers
//                                       worker-side ~DefaultThreadPool() during static teardown
struct EarlyStaticExitVerifier {
    std::atomic<bool> armed{false};
    std::atomic<uint64_t> expected_exits{0};
    std::atomic<uint64_t> tls_exited{0};

    EarlyStaticExitVerifier() noexcept {
        armed.store(false, std::memory_order_relaxed);
    }

    ~EarlyStaticExitVerifier() noexcept {
        if (armed.load(std::memory_order_acquire) &&
            tls_exited.load(std::memory_order_acquire) !=
                expected_exits.load(std::memory_order_acquire)) {
            std::_Exit(99);
        }
    }
};

struct EarlyStaticPoolHolder {
    struct ArmedPool {
        std::shared_ptr<DefaultThreadPool> pool;
        std::promise<void> allow_reset;
        std::future<void> owner_future;
    };

    std::unique_ptr<ArmedPool> armed_pool;

    EarlyStaticPoolHolder() noexcept : armed_pool(nullptr) {
    }

    ~EarlyStaticPoolHolder() noexcept {
        if (!armed_pool || !armed_pool->pool) {
            return;
        }
        // Force reaper thread startup to fail during late static teardown so the re-registered
        // atexit flush hook itself must drain and join the preserved worker handles before
        // ~EarlyStaticExitVerifier() runs.
        DefaultThreadPool::FailNextReaperThreadStartForTesting();
        armed_pool->pool.reset();
        armed_pool->allow_reset.set_value();
        if (armed_pool->owner_future.valid()) {
            armed_pool->owner_future.wait();
        }
        armed_pool.reset();
    }
};

EarlyStaticExitVerifier g_early_static_exit_verifier;
EarlyStaticPoolHolder g_early_static_pool_holder;

}  // namespace

TEST_CASE("DefaultThreadPool Basic Test", "[ut][DefaultThreadPool]") {
    DefaultThreadPool pool(4);
    REQUIRE_FALSE(pool.IsCurrentThread());

    SECTION("Enqueue and Execute") {
        std::atomic<int> counter{0};
        std::atomic<bool> saw_current_thread{false};

        for (int i = 0; i < 10; ++i) {
            pool.Enqueue([&pool, &counter, &saw_current_thread]() {
                if (pool.IsCurrentThread()) {
                    saw_current_thread.store(true, std::memory_order_relaxed);
                }
                counter++;
            });
        }

        pool.WaitUntilEmpty();
        REQUIRE(counter == 10);
        REQUIRE(saw_current_thread.load(std::memory_order_relaxed));
    }

    SECTION("Zero Thread Pool Clamps SetPoolSize To At Least One") {
        DefaultThreadPool empty_pool(0);
        empty_pool.SetPoolSize(0);
        std::atomic<uint64_t> ran{0};
        empty_pool.Enqueue([&ran]() { ran.fetch_add(1, std::memory_order_relaxed); }).get();
        REQUIRE(ran.load(std::memory_order_relaxed) == 1);
    }
}

TEST_CASE("DefaultThreadPool SetPoolSize Reaps Retired Workers And Survives Growth Failure",
          "[ut][DefaultThreadPool]") {
    std::atomic<uint64_t> tls_exited{0};
    std::mutex exit_mutex;
    std::condition_variable exit_cv;

    {
        DefaultThreadPool pool(4);

        // Arm TLS exit probes on all 4 workers simultaneously.
        std::promise<void> release;
        auto gate = release.get_future().share();
        std::mutex ready_mutex;
        std::condition_variable ready_cv;
        uint64_t ready_count = 0;
        std::vector<std::future<void>> futures;
        futures.reserve(4);
        for (uint64_t i = 0; i < 4; ++i) {
            futures.push_back(pool.Enqueue([&]() {
                arm_thread_exit_probe(tls_exited, &exit_mutex, &exit_cv);
                {
                    std::lock_guard<std::mutex> lock(ready_mutex);
                    ++ready_count;
                }
                ready_cv.notify_one();
                gate.wait();
            }));
        }
        {
            std::unique_lock<std::mutex> lock(ready_mutex);
            ready_cv.wait(lock, [&]() { return ready_count == 4; });
        }
        release.set_value();
        for (auto& fut : futures) {
            fut.get();
        }

        // Shrink to 1 worker and immediately enqueue a single task while retired workers are
        // still exiting to verify retiring workers never steal the only consumer wakeup.
        pool.SetPoolSize(1);
        auto single_after_shrink = pool.Enqueue([]() {});
        REQUIRE(single_after_shrink.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        single_after_shrink.get();

        {
            std::unique_lock<std::mutex> lock(exit_mutex);
            REQUIRE(exit_cv.wait_for(lock, std::chrono::seconds(5), [&]() {
                return tls_exited.load(std::memory_order_acquire) == 3;
            }));
        }

        // Regression test: an impossible growth request after shrinking must still join the
        // collected exited_retired handles cleanly during unwinding instead of terminating.
        REQUIRE_THROWS(pool.SetPoolSize(std::numeric_limits<uint64_t>::max()));

        // Pool remains healthy and supports subsequent growth, no-op resize, and shrink reaping.
        pool.SetPoolSize(3);
        pool.SetPoolSize(3);
        pool.SetPoolSize(2);
        std::atomic<uint64_t> completed{0};
        for (uint64_t i = 0; i < 10; ++i) {
            pool.Enqueue([&completed]() { completed.fetch_add(1, std::memory_order_relaxed); });
        }
        pool.WaitUntilEmpty();
        REQUIRE(completed.load(std::memory_order_relaxed) == 10);
    }

    // 4 initial workers + 2 workers added during SetPoolSize(3) must all have exited cleanly.
    REQUIRE(tls_exited.load(std::memory_order_acquire) >= 4);
}

TEST_CASE("DefaultThreadPool SetQueueSizeLimit Blocks External And Caps Nested Enqueue",
          "[ut][DefaultThreadPool]") {
    DefaultThreadPool pool(1);
    pool.SetQueueSizeLimit(0);  // Clamps to 1.

    std::promise<void> worker_started;
    std::promise<void> allow_nested_enqueue;
    std::promise<void> nested_enqueued;
    std::promise<void> release_worker;
    auto nested_gate = allow_nested_enqueue.get_future();
    auto release_gate = release_worker.get_future();
    std::atomic<uint64_t> completed{0};
    std::atomic<bool> second_nested_rejected{false};
    std::future<void> nested_future;

    // Occupy the sole worker; once the queue is full it gets a single nested slack slot,
    // while a second nested Enqueue on the saturated 1-worker pool is rejected rather than
    // growing without bound or self-deadlocking.
    auto running = pool.Enqueue([&]() {
        worker_started.set_value();
        nested_gate.wait();
        nested_future =
            pool.Enqueue([&completed]() { completed.fetch_add(1, std::memory_order_relaxed); });
        try {
            (void)pool.Enqueue([]() {});
        } catch (const std::runtime_error&) {
            second_nested_rejected.store(true, std::memory_order_release);
        }
        nested_enqueued.set_value();
        release_gate.wait();
    });
    worker_started.get_future().wait();

    // Fill the single queue slot while the worker is still occupied.
    auto queued_slot =
        pool.Enqueue([&completed]() { completed.fetch_add(1, std::memory_order_relaxed); });

    // Trigger nested Enqueue while tasks.size() == max_queue_size (1).
    allow_nested_enqueue.set_value();
    auto nested_ready = nested_enqueued.get_future();
    REQUIRE(nested_ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    REQUIRE(second_nested_rejected.load(std::memory_order_acquire));

    // Now tasks.size() == 2 while max_queue_size == 1; an external producer must stay blocked
    // until SetQueueSizeLimit raises the cap above 2.
    std::promise<void> producer_entering;
    std::promise<void> producer_enqueued;
    auto enqueued_ready = producer_enqueued.get_future().share();
    std::future<void> blocked_task_future;
    std::thread producer([&]() {
        producer_entering.set_value();
        blocked_task_future =
            pool.Enqueue([&completed]() { completed.fetch_add(1, std::memory_order_relaxed); });
        producer_enqueued.set_value();
    });
    producer_entering.get_future().wait();
    REQUIRE(enqueued_ready.wait_for(std::chrono::milliseconds(100)) != std::future_status::ready);

    // Raising the queue limit above 2 unblocks the parked external producer immediately.
    pool.SetQueueSizeLimit(3);
    REQUIRE(enqueued_ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    producer.join();

    // Shrinking the limit and releasing the worker drains all tasks cleanly.
    pool.SetQueueSizeLimit(1);
    release_worker.set_value();
    running.get();
    queued_slot.get();
    nested_future.get();
    blocked_task_future.get();
    pool.WaitUntilEmpty();
    REQUIRE(completed.load(std::memory_order_relaxed) == 3);
}

TEST_CASE("DefaultThreadPool Joins Active And Retired Workers Before Destruction Returns",
          "[ut][DefaultThreadPool]") {
    constexpr uint64_t expanded_workers = 16;
    std::atomic<uint64_t> tls_exited{0};
    std::atomic<uint64_t> drained_tasks{0};

    {
        DefaultThreadPool pool(4);
        pool.SetPoolSize(expanded_workers);

        // Occupy every worker simultaneously so each thread registers its TLS exit probe.
        std::promise<void> release;
        auto gate = release.get_future().share();
        std::mutex ready_mutex;
        std::condition_variable ready_cv;
        uint64_t ready_count = 0;
        std::vector<std::future<void>> barrier_futures;
        barrier_futures.reserve(expanded_workers);

        for (uint64_t i = 0; i < expanded_workers; ++i) {
            barrier_futures.push_back(
                pool.Enqueue([&tls_exited, &ready_mutex, &ready_cv, &ready_count, gate]() {
                    arm_thread_exit_probe(tls_exited);
                    {
                        std::lock_guard<std::mutex> lock(ready_mutex);
                        ++ready_count;
                    }
                    ready_cv.notify_one();
                    gate.wait();
                }));
        }
        {
            std::unique_lock<std::mutex> lock(ready_mutex);
            ready_cv.wait(lock, [&]() { return ready_count == expanded_workers; });
        }
        release.set_value();
        for (auto& fut : barrier_futures) {
            fut.get();
        }

        // Shrink the pool so retired workers and remaining active workers both must be joined.
        pool.SetPoolSize(2);
        for (uint64_t i = 0; i < 20; ++i) {
            pool.Enqueue(
                [&drained_tasks]() { drained_tasks.fetch_add(1, std::memory_order_relaxed); });
        }
    }

    REQUIRE(drained_tasks.load(std::memory_order_acquire) == 20);
    REQUIRE(tls_exited.load(std::memory_order_acquire) == expanded_workers);
}

TEST_CASE("DefaultThreadPool Worker Releasing Last Shared Owner Avoids Self-And-Peer Deadlock",
          "[ut][DefaultThreadPool]") {
    SECTION("Two-worker pool where peer worker waits on owner-releasing task future") {
        std::atomic<uint64_t> tls_exited{0};
        std::atomic<bool> peer_completed{false};
        auto pool = std::make_shared<DefaultThreadPool>(2);

        std::promise<void> task_a_started;
        std::promise<void> task_b_started;
        std::promise<void> allow_reset;
        auto reset_gate = allow_reset.get_future();
        std::promise<std::shared_future<void>> future_a_channel;
        auto future_a_ready = future_a_channel.get_future().share();

        auto task_a = pool->Enqueue([pool, &tls_exited, &task_a_started, &reset_gate]() mutable {
                              arm_thread_exit_probe(tls_exited);
                              task_a_started.set_value();
                              reset_gate.wait();
                              // Calling FlushDeferredWorkerJoins inside the worker does not self-deadlock and
                              // does not leave stale deferred-thread state after exit.
                              pool.reset();
                              DefaultThreadPool::FlushDeferredWorkerJoins();
                          })
                          .share();
        future_a_channel.set_value(task_a);

        auto task_b =
            pool->Enqueue([&tls_exited, &task_b_started, future_a_ready, &peer_completed]() {
                arm_thread_exit_probe(tls_exited);
                auto shared_task_a = future_a_ready.get();
                task_b_started.set_value();
                // Peer worker blocks until task A finishes packaged_task::operator(). If task
                // A's pool.reset() synchronously joined peer workers, A and B would deadlock.
                shared_task_a.wait();
                peer_completed.store(true, std::memory_order_release);
            });

        task_a_started.get_future().wait();
        task_b_started.get_future().wait();
        pool.reset();
        allow_reset.set_value();

        REQUIRE(task_a.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        REQUIRE(task_b.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        task_a.get();
        task_b.get();
        DefaultThreadPool::FlushDeferredWorkerJoins();
        REQUIRE(peer_completed.load(std::memory_order_acquire));
        REQUIRE(tls_exited.load(std::memory_order_acquire) == 2);
    }

    SECTION("Submitter notification stays valid when worker destroys pool immediately") {
        std::atomic<uint64_t> tls_exited{0};
        for (uint64_t iter = 0; iter < 16; ++iter) {
            auto pool = std::make_shared<DefaultThreadPool>(2);
            std::promise<void> armed;
            auto arm_future = armed.get_future();
            auto fut = pool->Enqueue([pool, &tls_exited, &arm_future]() mutable {
                arm_thread_exit_probe(tls_exited);
                arm_future.wait();
                pool.reset();
            });
            pool.reset();
            armed.set_value();
            fut.get();
        }
        DefaultThreadPool::FlushDeferredWorkerJoins();
        REQUIRE(tls_exited.load(std::memory_order_acquire) >= 1);
    }

    SECTION("Single-worker pool destroyed mid-task still drains trailing queued task") {
        std::atomic<uint64_t> tls_exited{0};
        std::atomic<bool> trailing_ran{false};
        auto pool = std::make_shared<DefaultThreadPool>(1);

        std::promise<void> started;
        std::promise<void> allow_reset;
        auto reset_gate = allow_reset.get_future();
        auto owner_future = pool->Enqueue([pool, &tls_exited, &started, &reset_gate]() mutable {
            arm_thread_exit_probe(tls_exited);
            started.set_value();
            reset_gate.wait();
            pool.reset();
        });
        started.get_future().wait();

        auto trailing_future = pool->Enqueue(
            [&trailing_ran]() { trailing_ran.store(true, std::memory_order_release); });
        pool.reset();
        allow_reset.set_value();

        owner_future.get();
        trailing_future.get();
        DefaultThreadPool::FlushDeferredWorkerJoins();
        REQUIRE(trailing_ran.load(std::memory_order_acquire));
        REQUIRE(tls_exited.load(std::memory_order_acquire) == 1);
    }

    SECTION("FlushDeferredWorkerJoins joins preserved handles when reaper thread cannot start") {
        // Ensure a clean starting reaper state, then test reaper startup failure both from an idle
        // unspawned state and after a prior reaper thread finished without being joined yet.
        DefaultThreadPool::FlushDeferredWorkerJoins();

        auto run_failed_reaper_case = []() {
            std::atomic<uint64_t> tls_exited{0};
            std::atomic<bool> trailing_ran{false};
            auto pool = std::make_shared<DefaultThreadPool>(1);

            std::promise<void> started;
            std::promise<void> allow_reset;
            auto reset_gate = allow_reset.get_future();
            auto owner_future = pool->Enqueue([pool, &tls_exited, &started, &reset_gate]() mutable {
                arm_thread_exit_probe(tls_exited);
                started.set_value();
                reset_gate.wait();
                pool.reset();
            });
            started.get_future().wait();

            auto trailing_future = pool->Enqueue([&trailing_ran]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                trailing_ran.store(true, std::memory_order_release);
            });
            DefaultThreadPool::FailNextReaperThreadStartForTesting();
            pool.reset();
            allow_reset.set_value();

            owner_future.get();
            // Do not wait on trailing_future directly: FlushDeferredWorkerJoins() itself must
            // drain preserved worker handles until queued tasks and TLS destructors finish.
            DefaultThreadPool::FlushDeferredWorkerJoins();
            REQUIRE(trailing_ran.load(std::memory_order_acquire));
            REQUIRE(tls_exited.load(std::memory_order_acquire) == 1);
            trailing_future.get();
        };

        run_failed_reaper_case();

        // Now trigger one normal worker-side destruction without flushing so reaper_thread_ stays
        // joinable, then inject a startup failure on the next worker-side destruction.
        std::atomic<uint64_t> warmup_exited{0};
        {
            auto warmup_pool = std::make_shared<DefaultThreadPool>(1);
            std::promise<void> warmup_started;
            std::promise<void> warmup_release;
            auto gate = warmup_release.get_future();
            auto fut = warmup_pool->Enqueue(
                [warmup_pool, &warmup_exited, &warmup_started, &gate]() mutable {
                    arm_thread_exit_probe(warmup_exited);
                    warmup_started.set_value();
                    gate.wait();
                    warmup_pool.reset();
                });
            warmup_started.get_future().wait();
            warmup_pool.reset();
            warmup_release.set_value();
            fut.get();
        }

        run_failed_reaper_case();
        REQUIRE(warmup_exited.load(std::memory_order_acquire) == 1);
    }

    SECTION("Late worker-side pool destruction after atexit flush re-arms and joins cleanly") {
        // Simulate the initial atexit flush running before an earlier-constructed static service
        // releases its pool's final shared_ptr on a worker thread.
        DefaultThreadPool::SimulateAtExitFlushForTesting();

        std::atomic<uint64_t> late_tls_exited{0};
        std::atomic<bool> late_trailing_ran{false};
        {
            auto pool = std::make_shared<DefaultThreadPool>(1);
            // Simulate initial atexit flush occurring after pool creation as well.
            DefaultThreadPool::SimulateAtExitFlushForTesting();

            std::promise<void> started;
            std::promise<void> allow_reset;
            auto reset_gate = allow_reset.get_future();
            auto owner_future =
                pool->Enqueue([pool, &late_tls_exited, &started, &reset_gate]() mutable {
                    arm_thread_exit_probe(late_tls_exited);
                    started.set_value();
                    reset_gate.wait();
                    pool.reset();
                });
            started.get_future().wait();

            auto trailing_future = pool->Enqueue([&late_trailing_ran]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                late_trailing_ran.store(true, std::memory_order_release);
            });

            DefaultThreadPool::FailNextReaperThreadStartForTesting();
            pool.reset();
            allow_reset.set_value();

            owner_future.get();
            DefaultThreadPool::SimulateAtExitFlushForTesting();
            REQUIRE(late_trailing_ran.load(std::memory_order_acquire));
            REQUIRE(late_tls_exited.load(std::memory_order_acquire) == 1);
            trailing_future.get();
        }

        // Also arm the real pre-main static service probe once so process exit exercises actual
        // __cxa_finalize reverse destruction ordering under ASan.
        if (!g_early_static_exit_verifier.armed.exchange(true, std::memory_order_acq_rel)) {
            auto entry = std::make_unique<EarlyStaticPoolHolder::ArmedPool>();
            entry->pool = std::make_shared<DefaultThreadPool>(2);

            std::promise<void> peer_ready;
            std::promise<void> hold_peer;
            auto hold_peer_gate = hold_peer.get_future();
            auto peer_future = entry->pool->Enqueue([&peer_ready, &hold_peer_gate]() {
                arm_thread_exit_probe(g_early_static_exit_verifier.tls_exited);
                peer_ready.set_value();
                hold_peer_gate.wait();
            });
            peer_ready.get_future().wait();

            std::promise<void> owner_started;
            auto reset_gate = entry->allow_reset.get_future().share();
            auto pool_copy = entry->pool;
            entry->owner_future =
                entry->pool->Enqueue([pool_copy, &owner_started, reset_gate]() mutable {
                    arm_thread_exit_probe(g_early_static_exit_verifier.tls_exited);
                    owner_started.set_value();
                    reset_gate.wait();
                    pool_copy.reset();
                });
            owner_started.get_future().wait();
            hold_peer.set_value();
            peer_future.get();

            g_early_static_exit_verifier.expected_exits.store(2, std::memory_order_release);
            g_early_static_pool_holder.armed_pool = std::move(entry);
        }
    }

    SECTION(
        "Three pools whose workers cyclically release each other's final owners do not deadlock") {
        std::atomic<uint64_t> cyclic_tls_exited{0};
        auto pool_a = std::make_shared<DefaultThreadPool>(1);
        auto pool_b = std::make_shared<DefaultThreadPool>(1);
        auto pool_c = std::make_shared<DefaultThreadPool>(1);

        std::promise<void> started_a;
        std::promise<void> started_b;
        std::promise<void> started_c;
        std::promise<void> common_release;
        auto common_gate = common_release.get_future().share();

        auto fut_a = pool_a->Enqueue(
            [owned_b = pool_b, &cyclic_tls_exited, &started_a, common_gate]() mutable {
                arm_thread_exit_probe(cyclic_tls_exited);
                started_a.set_value();
                common_gate.wait();
                owned_b.reset();
            });
        auto fut_b = pool_b->Enqueue(
            [owned_c = pool_c, &cyclic_tls_exited, &started_b, common_gate]() mutable {
                arm_thread_exit_probe(cyclic_tls_exited);
                started_b.set_value();
                common_gate.wait();
                owned_c.reset();
            });
        auto fut_c = pool_c->Enqueue(
            [owned_a = pool_a, &cyclic_tls_exited, &started_c, common_gate]() mutable {
                arm_thread_exit_probe(cyclic_tls_exited);
                started_c.set_value();
                common_gate.wait();
                owned_a.reset();
            });

        started_a.get_future().wait();
        started_b.get_future().wait();
        started_c.get_future().wait();

        pool_a.reset();
        pool_b.reset();
        pool_c.reset();
        common_release.set_value();

        REQUIRE(fut_a.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        REQUIRE(fut_b.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        REQUIRE(fut_c.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
        fut_a.get();
        fut_b.get();
        fut_c.get();

        DefaultThreadPool::FlushDeferredWorkerJoins();
        REQUIRE(cyclic_tls_exited.load(std::memory_order_acquire) == 3);
    }
}

namespace {
class RejectNthEnqueuePool final : public ThreadPool {
public:
    explicit RejectNthEnqueuePool(std::shared_ptr<ThreadPool> inner) : inner_(std::move(inner)) {
    }

    std::future<void>
    Enqueue(std::function<void()> task) override {
        const uint64_t limit = reject_on_submission.load(std::memory_order_acquire);
        if (limit > 0 && submissions.fetch_add(1, std::memory_order_acq_rel) + 1 == limit) {
            throw std::runtime_error("injected helper submission failure");
        }
        return inner_->Enqueue(std::move(task));
    }

    void
    WaitUntilEmpty() override {
        inner_->WaitUntilEmpty();
    }

    void
    SetQueueSizeLimit(uint64_t limit) override {
        inner_->SetQueueSizeLimit(limit);
    }

    void
    SetPoolSize(uint64_t limit) override {
        inner_->SetPoolSize(limit);
    }

    void
    ArmRejectOn(uint64_t ordinal) {
        submissions.store(0, std::memory_order_release);
        reject_on_submission.store(ordinal, std::memory_order_release);
    }

    void
    Disarm() {
        reject_on_submission.store(0, std::memory_order_release);
    }

    std::atomic<uint64_t> submissions{0};
    std::atomic<uint64_t> reject_on_submission{0};

private:
    std::shared_ptr<ThreadPool> inner_;
};
}  // namespace

TEST_CASE("Same-pool parallel operations run inline and partial submission failures drain helpers",
          "[ut][DefaultThreadPool]") {
    constexpr int64_t dim = 4;
    constexpr int64_t num_vectors = 32;
    std::vector<int64_t> ids(num_vectors);
    std::vector<float> vectors(num_vectors * dim);
    for (int64_t i = 0; i < num_vectors; ++i) {
        ids[i] = i;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i + 1) * dim + d) * 0.1F;
        }
    }
    auto make_base = [&]() {
        auto ds = Dataset::Make();
        ds->NumElements(num_vectors)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Owner(false);
        return ds;
    };
    auto make_queries = [&](int64_t rows) {
        auto q = Dataset::Make();
        q->NumElements(rows)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
        return q;
    };

    std::vector<std::string> sites(num_vectors, "tenant");
    std::vector<std::string> categories(num_vectors, "item");
    std::vector<std::string> regions(num_vectors, "ap");
    auto make_pyramid_base = [&]() {
        auto ds = Dataset::Make();
        ds->NumElements(num_vectors)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Paths("site", sites.data())
            ->Paths("category", categories.data())
            ->Paths("region", regions.data())
            ->Owner(false);
        return ds;
    };

    constexpr uint32_t tokens_per_doc = 4;
    std::vector<MultiVector> multivectors(4);
    for (uint64_t doc = 0; doc < multivectors.size(); ++doc) {
        multivectors[doc].len_ = tokens_per_doc;
        multivectors[doc].vectors_ = vectors.data() + doc * tokens_per_doc * dim;
    }
    std::vector<int64_t> simq_build_ids = {0};
    std::vector<int64_t> simq_add_ids = {1, 2, 3};
    auto make_simq_docs = [&](const MultiVector* mvs, const int64_t* doc_ids, int64_t count) {
        auto ds = Dataset::Make();
        ds->NumElements(count)
            ->Dim(dim)
            ->MultiVectorDim(dim)
            ->Ids(doc_ids)
            ->MultiVectors(mvs)
            ->Owner(false);
        return ds;
    };

    const char* ivf_build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 4,
        "index_param": {
            "buckets_count": 4,
            "base_quantization_type": "fp32",
            "ivf_train_type": "random"
        }
    })";
    const char* bf_build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 4,
        "index_param": {
            "base_quantization_type": "fp32"
        }
    })";
    const char* hgraph_build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 4,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 8,
            "ef_construction": 32
        }
    })";
    const char* simq_build_params = R"({
        "dtype": "float32",
        "metric_type": "ip",
        "dim": 4,
        "index_param": {
            "base_io_type": "memory_io",
            "init_cluster_ratio": 0.5,
            "max_cluster_size": 4,
            "split_start_idx": 2,
            "build_thread_count": 3
        }
    })";
    const char* pyramid_pipnn_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 4,
        "index_param": {
            "base_quantization_type": "fp32",
            "graph_type": "pipnn",
            "max_degree": 8,
            "index_min_size": 4,
            "build_thread_count": 3,
            "hierarchies": ["site", "category", "region"]
        }
    })";

    SECTION("One-worker Engine pool with queue limit 1 runs same-pool build/add/search inline") {
        auto pool_res = Engine::CreateThreadPool(1);
        REQUIRE(pool_res.has_value());
        auto pool = pool_res.value();
        pool->SetQueueSizeLimit(1);

        Resource resource(Engine::CreateDefaultAllocator(), pool);
        Engine engine(&resource);

        auto ivf = engine.CreateIndex("ivf", ivf_build_params);
        auto bf = engine.CreateIndex("brute_force", bf_build_params);
        auto hgraph = engine.CreateIndex("hgraph", hgraph_build_params);
        auto simq = engine.CreateIndex("simq", simq_build_params);
        auto pyramid = engine.CreateIndex("pyramid", pyramid_pipnn_params);
        REQUIRE(ivf.has_value());
        REQUIRE(bf.has_value());
        REQUIRE(hgraph.has_value());
        REQUIRE(simq.has_value());
        REQUIRE(pyramid.has_value());
        REQUIRE(simq.value()
                    ->Build(make_simq_docs(multivectors.data(), simq_build_ids.data(), 1))
                    .has_value());

        auto fut = pool->Enqueue([&]() {
            REQUIRE(ivf.value()->Build(make_base()).has_value());
            REQUIRE(bf.value()->Build(make_base()).has_value());
            REQUIRE(hgraph.value()->Build(make_base()).has_value());
            REQUIRE(pyramid.value()->Build(make_pyramid_base()).has_value());

            auto simq_added =
                simq.value()->Add(make_simq_docs(multivectors.data() + 1,
                                                 simq_add_ids.data(),
                                                 static_cast<int64_t>(simq_add_ids.size())));
            REQUIRE(simq_added.has_value());
            REQUIRE(simq_added.value().empty());
            REQUIRE(simq.value()->GetNumElements() == 4);

            auto ivf_batch = ivf.value()->KnnSearch(
                make_queries(3), 2, R"({"ivf":{"scan_buckets_count":4,"parallelism":2}})");
            REQUIRE(ivf_batch.has_value());
            REQUIRE(ivf_batch.value()->GetNumElements() == 3);

            auto ivf_single = ivf.value()->KnnSearch(
                make_queries(1), 2, R"({"ivf":{"scan_buckets_count":4,"parallelism":2}})");
            REQUIRE(ivf_single.has_value());

            auto bf_res =
                bf.value()->KnnSearch(make_queries(1), 2, R"({"brute_force":{"parallelism":2}})");
            REQUIRE(bf_res.has_value());

            auto hg_res = hgraph.value()->KnnSearch(
                make_queries(1), 2, R"({"hgraph":{"ef_search":16,"parallelism":3}})");
            REQUIRE(hg_res.has_value());
            REQUIRE(hg_res.value()->GetStatistics({"parallel_search_fallback_count"}) ==
                    std::vector<std::string>{"0"});
        });
        REQUIRE(fut.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
        fut.get();
    }

    SECTION("Partial helper submission failures drain accepted workers before unwinding") {
        auto inner_res = Engine::CreateThreadPool(4);
        REQUIRE(inner_res.has_value());
        auto rejecting_pool = std::make_shared<RejectNthEnqueuePool>(inner_res.value());

        Resource resource(Engine::CreateDefaultAllocator(), rejecting_pool);
        Engine engine(&resource);

        auto ivf = engine.CreateIndex("ivf", ivf_build_params);
        auto bf = engine.CreateIndex("brute_force", bf_build_params);
        auto hgraph = engine.CreateIndex("hgraph", hgraph_build_params);
        auto simq = engine.CreateIndex("simq", simq_build_params);
        auto pyramid = engine.CreateIndex("pyramid", pyramid_pipnn_params);
        REQUIRE(ivf.has_value());
        REQUIRE(bf.has_value());
        REQUIRE(hgraph.has_value());
        REQUIRE(simq.has_value());
        REQUIRE(pyramid.has_value());
        REQUIRE(ivf.value()->Build(make_base()).has_value());
        REQUIRE(bf.value()->Build(make_base()).has_value());
        REQUIRE(hgraph.value()->Build(make_base()).has_value());
        REQUIRE(simq.value()
                    ->Build(make_simq_docs(multivectors.data(), simq_build_ids.data(), 1))
                    .has_value());

        rejecting_pool->ArmRejectOn(2);
        auto simq_add_fail =
            simq.value()->Add(make_simq_docs(multivectors.data() + 1,
                                             simq_add_ids.data(),
                                             static_cast<int64_t>(simq_add_ids.size())));
        REQUIRE_FALSE(simq_add_fail.has_value());

        rejecting_pool->ArmRejectOn(2);
        auto pyramid_build_fail = pyramid.value()->Build(make_pyramid_base());
        REQUIRE_FALSE(pyramid_build_fail.has_value());

        rejecting_pool->ArmRejectOn(2);
        auto ivf_batch_fail = ivf.value()->KnnSearch(
            make_queries(3), 2, R"({"ivf":{"scan_buckets_count":4,"parallelism":2}})");
        REQUIRE_FALSE(ivf_batch_fail.has_value());

        rejecting_pool->ArmRejectOn(2);
        auto ivf_single_fail = ivf.value()->KnnSearch(
            make_queries(1), 2, R"({"ivf":{"scan_buckets_count":4,"parallelism":3}})");
        REQUIRE_FALSE(ivf_single_fail.has_value());

        rejecting_pool->ArmRejectOn(2);
        auto bf_fail =
            bf.value()->KnnSearch(make_queries(1), 2, R"({"brute_force":{"parallelism":3}})");
        REQUIRE_FALSE(bf_fail.has_value());

        rejecting_pool->ArmRejectOn(2);
        auto hg_fail = hgraph.value()->KnnSearch(
            make_queries(1), 2, R"({"hgraph":{"ef_search":16,"parallelism":3}})");
        REQUIRE_FALSE(hg_fail.has_value());

        rejecting_pool->Disarm();
        REQUIRE(ivf.value()
                    ->KnnSearch(
                        make_queries(3), 2, R"({"ivf":{"scan_buckets_count":4,"parallelism":2}})")
                    .has_value());
    }
}
