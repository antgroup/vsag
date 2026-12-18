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
#include <future>
#include <mutex>
#include <thread>
#include <vector>

#include "unittest.h"
using namespace vsag;

namespace {

struct ThreadExitProbe {
    std::atomic<uint64_t>* exited{nullptr};

    ~ThreadExitProbe() {
        if (exited != nullptr) {
            // Delay thread TLS teardown slightly so a pool destructor that detaches
            // instead of joining returns before its worker threads finish exiting.
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            exited->fetch_add(1, std::memory_order_acq_rel);
        }
    }
};

void
arm_thread_exit_probe(std::atomic<uint64_t>& counter) {
    thread_local ThreadExitProbe probe;
    probe.exited = &counter;
}

}  // namespace

TEST_CASE("DefaultThreadPool Basic Test", "[ut][DefaultThreadPool]") {
    DefaultThreadPool pool(4);

    SECTION("Enqueue and Execute") {
        std::atomic<int> counter{0};

        for (int i = 0; i < 10; ++i) {
            pool.Enqueue([&counter]() { counter++; });
        }

        pool.WaitUntilEmpty();
        REQUIRE(counter == 10);
    }
}

TEST_CASE("DefaultThreadPool SetPoolSize Test", "[ut][DefaultThreadPool]") {
    DefaultThreadPool pool(2);

    std::atomic<int> counter{0};
    for (int i = 0; i < 5; ++i) {
        pool.Enqueue([&counter]() { counter++; });
    }
    pool.WaitUntilEmpty();
    REQUIRE(counter == 5);

    pool.SetPoolSize(4);

    counter = 0;
    for (int i = 0; i < 10; ++i) {
        pool.Enqueue([&counter]() { counter++; });
    }
    pool.WaitUntilEmpty();
    REQUIRE(counter == 10);
}

TEST_CASE("DefaultThreadPool SetQueueSizeLimit Test", "[ut][DefaultThreadPool]") {
    DefaultThreadPool pool(2);
    pool.SetQueueSizeLimit(100);

    std::atomic<int> counter{0};
    for (int i = 0; i < 50; ++i) {
        pool.Enqueue([&counter]() { counter++; });
    }
    pool.WaitUntilEmpty();
    REQUIRE(counter == 50);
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
