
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

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include "vsag/thread_pool.h"

namespace vsag {

class DefaultThreadPool : public ThreadPool {
public:
    explicit DefaultThreadPool(std::uint64_t threads);

    ~DefaultThreadPool() override;

    DefaultThreadPool(const DefaultThreadPool&) = delete;
    DefaultThreadPool&
    operator=(const DefaultThreadPool&) = delete;
    DefaultThreadPool(DefaultThreadPool&&) = delete;
    DefaultThreadPool&
    operator=(DefaultThreadPool&&) = delete;

    std::future<void>
    Enqueue(std::function<void(void)> task) override;

    [[nodiscard]] bool
    IsCurrentThread() const;

    void
    WaitUntilEmpty() override;

    void
    SetQueueSizeLimit(std::uint64_t limit) override;

    void
    SetPoolSize(std::uint64_t limit) override;

private:
    struct WorkerHandle {
        std::thread thread;
        bool retired{false};
        bool exited{false};
    };

    void
    start_worker_locked();

    void
    worker_loop(WorkerHandle* state);

    void
    shutdown() noexcept;

    std::mutex mutex_;
    std::condition_variable condition_producers_;
    std::condition_variable condition_consumers_;
    std::condition_variable in_flight_condition_;
    std::vector<std::unique_ptr<WorkerHandle>> active_workers_;
    std::vector<std::unique_ptr<WorkerHandle>> retired_workers_;
    std::queue<std::packaged_task<void()>> tasks_;
    std::uint64_t pool_size_{0};
    std::uint64_t max_queue_size_{100000};
    std::uint64_t in_flight_{0};
    bool stop_{false};
};

}  // namespace vsag
