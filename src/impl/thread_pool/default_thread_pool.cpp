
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

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "thread_pool_startup.h"
#include "vsag/options.h"

namespace vsag {
namespace {
thread_local const DefaultThreadPool* current_pool = nullptr;

class PoolThreadScope {
public:
    explicit PoolThreadScope(const DefaultThreadPool* pool) : previous_(current_pool) {
        current_pool = pool;
    }

    ~PoolThreadScope() {
        current_pool = previous_;
    }

private:
    const DefaultThreadPool* previous_;
};
}  // namespace

DefaultThreadPool::DefaultThreadPool(std::uint64_t threads) : pool_size_(threads) {
    try {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            active_workers_.reserve(threads);
            for (std::uint64_t i = 0; i < threads; ++i) {
                start_worker_locked();
            }
        }
        ConfirmThreadPoolWorkers(*this, static_cast<uint32_t>(threads));
    } catch (...) {
        shutdown();
        throw;
    }
}

DefaultThreadPool::~DefaultThreadPool() {
    shutdown();
}

void
DefaultThreadPool::start_worker_locked() {
    auto handle = std::make_unique<WorkerHandle>();
    auto* raw_handle = handle.get();
    handle->thread = std::thread([this, raw_handle]() { this->worker_loop(raw_handle); });
    active_workers_.push_back(std::move(handle));
}

void
DefaultThreadPool::worker_loop(WorkerHandle* state) {
    for (;;) {
        std::packaged_task<void()> task;
        bool notify_producers = false;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_consumers_.wait(
                lock, [this, state]() { return stop_ || state->retired || !tasks_.empty(); });
            if (state->retired || (stop_ && tasks_.empty())) {
                state->exited = true;
                return;
            }
            task = std::move(tasks_.front());
            tasks_.pop();
            notify_producers = (tasks_.size() + 1 == max_queue_size_);
        }
        if (notify_producers) {
            condition_producers_.notify_all();
        }
        {
            PoolThreadScope scope(this);
            task();
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            --in_flight_;
            if (in_flight_ == 0) {
                in_flight_condition_.notify_all();
            }
        }
    }
}

void
DefaultThreadPool::shutdown() noexcept {
    try {
        std::vector<std::unique_ptr<WorkerHandle>> retired;
        std::vector<std::unique_ptr<WorkerHandle>> active;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stop_ && active_workers_.empty() && retired_workers_.empty()) {
                return;
            }
            stop_ = true;
            pool_size_ = 0;
            retired.swap(retired_workers_);
            active.swap(active_workers_);
        }
        condition_consumers_.notify_all();
        condition_producers_.notify_all();
        for (auto& worker : retired) {
            if (worker->thread.joinable()) {
                worker->thread.join();
            }
        }
        for (auto& worker : active) {
            if (worker->thread.joinable()) {
                worker->thread.join();
            }
        }
    } catch (...) {  // NOLINT(bugprone-empty-catch)
        // Destructors and constructor rollback must never allow exceptions to escape.
    }
}

std::future<void>
DefaultThreadPool::Enqueue(std::function<void(void)> task) {
    std::packaged_task<void()> packaged(std::move(task));
    std::future<void> res = packaged.get_future();
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (tasks_.size() >= max_queue_size_) {
            condition_producers_.wait(
                lock, [this]() { return tasks_.size() < max_queue_size_ || stop_; });
        }
        if (stop_) {
            throw std::runtime_error("enqueue on stopped ThreadPool");
        }
        tasks_.push(std::move(packaged));
        ++in_flight_;
    }
    condition_consumers_.notify_one();
    return res;
}

bool
DefaultThreadPool::IsCurrentThread() const {
    return current_pool == this;
}

void
DefaultThreadPool::WaitUntilEmpty() {
    std::unique_lock<std::mutex> lock(mutex_);
    in_flight_condition_.wait(lock, [this]() { return in_flight_ == 0; });
}

void
DefaultThreadPool::SetPoolSize(std::uint64_t limit) {
    if (limit < 1) {
        limit = 1;
    }
    std::vector<std::unique_ptr<WorkerHandle>> exited_retired;
    bool shrunk = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) {
            return;
        }
        auto it = retired_workers_.begin();
        while (it != retired_workers_.end()) {
            if ((*it)->exited && (*it)->thread.get_id() != std::this_thread::get_id()) {
                exited_retired.push_back(std::move(*it));
                it = retired_workers_.erase(it);
            } else {
                ++it;
            }
        }
        const std::uint64_t old_size = active_workers_.size();
        pool_size_ = limit;
        if (limit > old_size) {
            active_workers_.reserve(limit);
            for (std::uint64_t i = old_size; i < limit; ++i) {
                start_worker_locked();
            }
        } else if (limit < old_size) {
            for (std::uint64_t i = limit; i < old_size; ++i) {
                active_workers_[i]->retired = true;
                retired_workers_.push_back(std::move(active_workers_[i]));
            }
            active_workers_.resize(limit);
            shrunk = true;
        }
    }
    if (shrunk) {
        condition_consumers_.notify_all();
    }
    for (auto& worker : exited_retired) {
        if (worker->thread.joinable()) {
            worker->thread.join();
        }
    }
}

void
DefaultThreadPool::SetQueueSizeLimit(std::uint64_t limit) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) {
            return;
        }
        const std::uint64_t old_limit = max_queue_size_;
        max_queue_size_ = std::max<std::uint64_t>(limit, 1);
        notify = old_limit < max_queue_size_;
    }
    if (notify) {
        condition_producers_.notify_all();
    }
}

}  // namespace vsag
