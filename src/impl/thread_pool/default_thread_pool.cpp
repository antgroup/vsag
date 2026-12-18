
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
#include <atomic>
#include <stdexcept>
#include <utility>

#include "impl/logger/logger.h"
#include "thread_pool_startup.h"
#include "vsag/options.h"

namespace vsag {
namespace {
thread_local std::uint64_t current_pool_id = 0;
thread_local bool is_deferred_self_worker = false;

std::uint64_t
allocate_pool_id() noexcept {
    static std::atomic<std::uint64_t> next_id{1};
    return next_id.fetch_add(1, std::memory_order_relaxed);
}

class PoolThreadScope {
public:
    explicit PoolThreadScope(std::uint64_t pool_id) noexcept : previous_(current_pool_id) {
        current_pool_id = pool_id;
    }

    ~PoolThreadScope() {
        current_pool_id = previous_;
    }

private:
    std::uint64_t previous_;
};

struct WaitingProducerGuard {
    std::uint64_t& waiting_count;

    explicit WaitingProducerGuard(std::uint64_t& count) noexcept : waiting_count(count) {
        ++waiting_count;
    }

    ~WaitingProducerGuard() {
        --waiting_count;
    }
};
}  // namespace

struct DefaultThreadPool::WorkerHandle {
    std::thread thread;
    bool retired{false};
    bool exited{false};
};

struct DefaultThreadPool::SharedState {
    explicit SharedState(std::uint64_t id, std::uint64_t initial_pool_size)
        : pool_id(id), pool_size(initial_pool_size) {
    }

    const std::uint64_t pool_id{0};
    std::mutex mutex;
    std::condition_variable condition_producers;
    std::condition_variable condition_consumers;
    std::condition_variable in_flight_condition;
    std::vector<std::unique_ptr<WorkerHandle>> active_workers;
    std::vector<std::unique_ptr<WorkerHandle>> retired_workers;
    std::queue<std::packaged_task<void()>> tasks;
    std::uint64_t pool_size{0};
    std::uint64_t max_queue_size{100000};
    std::uint64_t waiting_producers{0};
    std::uint64_t in_flight{0};
    bool stop{false};
};

struct DefaultThreadPool::ScopedWorkerJoiner {
    std::vector<std::unique_ptr<WorkerHandle>> workers;

    ScopedWorkerJoiner() = default;
    ScopedWorkerJoiner(const ScopedWorkerJoiner&) = delete;
    ScopedWorkerJoiner&
    operator=(const ScopedWorkerJoiner&) = delete;
    ScopedWorkerJoiner(ScopedWorkerJoiner&&) = delete;
    ScopedWorkerJoiner&
    operator=(ScopedWorkerJoiner&&) = delete;

    ~ScopedWorkerJoiner() noexcept {
        JoinAll();
    }

    void
    JoinAll() noexcept {
        for (auto& worker : workers) {
            join_worker_noexcept(worker);
        }
        workers.clear();
    }
};

class DefaultThreadPool::DeferredWorkerReaper {
public:
    static DeferredWorkerReaper&
    Instance() {
        static DeferredWorkerReaper instance;
        return instance;
    }

    DeferredWorkerReaper(const DeferredWorkerReaper&) = delete;
    DeferredWorkerReaper&
    operator=(const DeferredWorkerReaper&) = delete;
    DeferredWorkerReaper(DeferredWorkerReaper&&) = delete;
    DeferredWorkerReaper&
    operator=(DeferredWorkerReaper&&) = delete;

    void
    Enqueue(std::unique_ptr<WorkerHandle> worker) noexcept {
        if (!worker || !worker->thread.joinable()) {
            return;
        }
        is_deferred_self_worker = true;
        bool start_reaper = false;
        try {
            std::thread previous_reaper;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                pending_.push_back(std::move(worker));
                if (!reaper_running_) {
                    reaper_running_ = true;
                    start_reaper = true;
                    if (reaper_thread_.joinable()) {
                        previous_reaper = std::move(reaper_thread_);
                    }
                }
            }
            if (previous_reaper.joinable()) {
                join_raw_thread_noexcept(previous_reaper, "deferred reaper");
            }
            if (start_reaper) {
                std::lock_guard<std::mutex> lock(mutex_);
                reaper_thread_ = std::thread([this]() { this->reap_loop(); });
            }
        } catch (const std::exception& e) {
            recover_enqueue_failure(worker, start_reaper, e.what());
        } catch (...) {
            recover_enqueue_failure(worker, start_reaper, "unknown exception");
        }
    }

    void
    Flush() noexcept {
        if (is_deferred_self_worker) {
            return;
        }
        try {
            std::thread finished_reaper;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (reaper_thread_.get_id() == std::this_thread::get_id()) {
                    return;
                }
                idle_cv_.wait(lock, [this]() { return !reaper_running_ && pending_.empty(); });
                if (reaper_thread_.joinable()) {
                    finished_reaper = std::move(reaper_thread_);
                }
            }
            if (finished_reaper.joinable()) {
                join_raw_thread_noexcept(finished_reaper, "deferred reaper");
            }
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
    }

private:
    DeferredWorkerReaper() = default;

    ~DeferredWorkerReaper() noexcept {
        Flush();
    }

    void
    reap_loop() noexcept {
        for (;;) {
            std::vector<std::unique_ptr<WorkerHandle>> batch;
            try {
                std::lock_guard<std::mutex> lock(mutex_);
                if (pending_.empty()) {
                    reaper_running_ = false;
                    idle_cv_.notify_all();
                    return;
                }
                batch.swap(pending_);
            } catch (...) {
                return;
            }
            for (auto& handle : batch) {
                join_worker_direct_noexcept(handle);
            }
        }
    }

    void
    recover_enqueue_failure(std::unique_ptr<WorkerHandle>& unqueued,
                            bool started_owner,
                            const char* reason) noexcept {
        try {
            logger::error("DefaultThreadPool failed to schedule deferred worker join: {}", reason);
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
        if (unqueued && unqueued->thread.joinable()) {
            try {
                unqueued->thread.detach();
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
        if (!started_owner) {
            return;
        }
        std::vector<std::unique_ptr<WorkerHandle>> orphaned;
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            orphaned.swap(pending_);
            reaper_running_ = false;
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
        idle_cv_.notify_all();
        const auto self_id = std::this_thread::get_id();
        for (auto& item : orphaned) {
            if (!item || !item->thread.joinable()) {
                continue;
            }
            if (item->thread.get_id() == self_id) {
                try {
                    item->thread.detach();
                } catch (...) {  // NOLINT(bugprone-empty-catch)
                }
            } else {
                join_worker_direct_noexcept(item);
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable idle_cv_;
    std::vector<std::unique_ptr<WorkerHandle>> pending_;
    std::thread reaper_thread_;
    bool reaper_running_{false};
};

DefaultThreadPool::DefaultThreadPool(std::uint64_t threads)
    : state_(std::make_shared<SharedState>(allocate_pool_id(), threads)) {
    try {
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->active_workers.reserve(threads);
            for (std::uint64_t i = 0; i < threads; ++i) {
                start_worker_locked(state_);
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
DefaultThreadPool::FlushDeferredWorkerJoins() noexcept {
    DeferredWorkerReaper::Instance().Flush();
}

void
DefaultThreadPool::start_worker_locked(const std::shared_ptr<SharedState>& state) {
    auto handle = std::make_unique<WorkerHandle>();
    auto* raw_handle = handle.get();
    handle->thread = std::thread([state, raw_handle]() { worker_loop(state, raw_handle); });
    state->active_workers.push_back(std::move(handle));
}

void
DefaultThreadPool::worker_loop(std::shared_ptr<SharedState> state, WorkerHandle* worker) {
    for (;;) {
        std::packaged_task<void()> task;
        bool notify_producers = false;
        {
            std::unique_lock<std::mutex> lock(state->mutex);
            state->condition_consumers.wait(lock, [&state, worker]() {
                return state->stop || worker->retired || !state->tasks.empty();
            });
            if (worker->retired || (state->stop && state->tasks.empty())) {
                worker->exited = true;
                return;
            }
            task = std::move(state->tasks.front());
            state->tasks.pop();
            notify_producers =
                (state->waiting_producers > 0 && state->tasks.size() < state->max_queue_size);
        }
        if (notify_producers) {
            state->condition_producers.notify_all();
        }
        {
            PoolThreadScope scope(state->pool_id);
            auto current_task = std::move(task);
            current_task();
        }
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            --state->in_flight;
            if (state->in_flight == 0) {
                state->in_flight_condition.notify_all();
            }
        }
    }
}

void
DefaultThreadPool::join_raw_thread_noexcept(std::thread& thread, const char* role) noexcept {
    if (!thread.joinable()) {
        return;
    }
    try {
        thread.join();
    } catch (const std::exception& e) {
        try {
            logger::error("DefaultThreadPool failed to join {} thread: {}", role, e.what());
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
        if (thread.joinable()) {
            try {
                thread.detach();
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
    } catch (...) {
        try {
            logger::error("DefaultThreadPool failed to join {} thread: unknown exception", role);
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
        if (thread.joinable()) {
            try {
                thread.detach();
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
    }
}

void
DefaultThreadPool::join_worker_direct_noexcept(std::unique_ptr<WorkerHandle>& worker) noexcept {
    if (!worker) {
        return;
    }
    join_raw_thread_noexcept(worker->thread, "worker");
}

void
DefaultThreadPool::join_worker_noexcept(std::unique_ptr<WorkerHandle>& worker) noexcept {
    if (!worker || !worker->thread.joinable()) {
        return;
    }
    if (worker->thread.get_id() == std::this_thread::get_id()) {
        DeferredWorkerReaper::Instance().Enqueue(std::move(worker));
        return;
    }
    join_worker_direct_noexcept(worker);
}

void
DefaultThreadPool::shutdown() noexcept {
    if (!state_) {
        return;
    }
    ScopedWorkerJoiner retired;
    ScopedWorkerJoiner active;
    try {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->stop && state_->active_workers.empty() && state_->retired_workers.empty()) {
            return;
        }
        state_->stop = true;
        state_->pool_size = 0;
        retired.workers.swap(state_->retired_workers);
        active.workers.swap(state_->active_workers);
    } catch (const std::exception& e) {
        try {
            logger::error("DefaultThreadPool failed to lock mutex during shutdown: {}", e.what());
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
        return;
    } catch (...) {
        try {
            logger::error("DefaultThreadPool failed to lock mutex during shutdown");
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
        return;
    }
    state_->condition_consumers.notify_all();
    state_->condition_producers.notify_all();
    retired.JoinAll();
    active.JoinAll();
}

std::future<void>
DefaultThreadPool::Enqueue(std::function<void(void)> task) {
    std::packaged_task<void()> packaged(std::move(task));
    std::future<void> res = packaged.get_future();
    {
        std::unique_lock<std::mutex> lock(state_->mutex);
        if (state_->tasks.size() >= state_->max_queue_size) {
            WaitingProducerGuard waiting_guard(state_->waiting_producers);
            state_->condition_producers.wait(lock, [this]() {
                return state_->tasks.size() < state_->max_queue_size || state_->stop;
            });
        }
        if (state_->stop) {
            throw std::runtime_error("enqueue on stopped ThreadPool");
        }
        state_->tasks.push(std::move(packaged));
        ++state_->in_flight;
    }
    state_->condition_consumers.notify_one();
    return res;
}

bool
DefaultThreadPool::IsCurrentThread() const {
    return state_ != nullptr && current_pool_id == state_->pool_id;
}

void
DefaultThreadPool::WaitUntilEmpty() {
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->in_flight_condition.wait(lock, [this]() { return state_->in_flight == 0; });
}

void
DefaultThreadPool::SetPoolSize(std::uint64_t limit) {
    if (limit < 1) {
        limit = 1;
    }
    ScopedWorkerJoiner exited_retired;
    bool shrunk = false;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->stop) {
            return;
        }
        if (!state_->retired_workers.empty()) {
            exited_retired.workers.reserve(state_->retired_workers.size());
            const auto self_id = std::this_thread::get_id();
            auto it = state_->retired_workers.begin();
            while (it != state_->retired_workers.end()) {
                if ((*it)->exited && (*it)->thread.get_id() != self_id) {
                    exited_retired.workers.push_back(std::move(*it));
                    it = state_->retired_workers.erase(it);
                } else {
                    ++it;
                }
            }
        }
        const std::uint64_t old_size = state_->active_workers.size();
        if (limit > old_size) {
            state_->active_workers.reserve(limit);
            for (std::uint64_t i = old_size; i < limit; ++i) {
                start_worker_locked(state_);
                state_->pool_size = state_->active_workers.size();
            }
        } else if (limit < old_size) {
            state_->retired_workers.reserve(state_->retired_workers.size() + (old_size - limit));
            for (std::uint64_t i = limit; i < old_size; ++i) {
                state_->active_workers[i]->retired = true;
                state_->retired_workers.push_back(std::move(state_->active_workers[i]));
            }
            state_->active_workers.resize(limit);
            state_->pool_size = limit;
            shrunk = true;
        } else {
            state_->pool_size = limit;
        }
    }
    if (shrunk) {
        state_->condition_consumers.notify_all();
    }
    exited_retired.JoinAll();
}

void
DefaultThreadPool::SetQueueSizeLimit(std::uint64_t limit) {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->stop) {
            return;
        }
        const std::uint64_t old_limit = state_->max_queue_size;
        state_->max_queue_size = std::max<std::uint64_t>(limit, 1);
        notify = (old_limit != state_->max_queue_size);
    }
    if (notify) {
        state_->condition_producers.notify_all();
    }
}

}  // namespace vsag
