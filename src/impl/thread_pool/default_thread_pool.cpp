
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
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include "impl/logger/logger.h"
#include "thread_pool_startup.h"
#include "vsag/options.h"

namespace vsag {
namespace {
thread_local std::uint64_t current_pool_id = 0;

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
    std::uint64_t* worker_waiting_count{nullptr};

    explicit WaitingProducerGuard(std::uint64_t& count,
                                  std::uint64_t* worker_count = nullptr) noexcept
        : waiting_count(count), worker_waiting_count(worker_count) {
        ++waiting_count;
        if (worker_waiting_count != nullptr) {
            ++(*worker_waiting_count);
        }
    }

    ~WaitingProducerGuard() {
        if (worker_waiting_count != nullptr) {
            --(*worker_waiting_count);
        }
        --waiting_count;
    }
};
}  // namespace

struct DefaultThreadPool::WorkerHandle {
    std::thread thread;
    std::shared_ptr<WorkerHandle> next_deferred;
    std::atomic<bool> deferred_to_reaper{false};
    bool nested_slack_used{false};
    bool retired{false};
    bool exited{false};
};

class DefaultThreadPool::WorkerThreadScope {
public:
    explicit WorkerThreadScope(WorkerHandle* worker) noexcept : previous_(current_worker_) {
        current_worker_ = worker;
    }

    ~WorkerThreadScope() {
        current_worker_ = previous_;
    }

private:
    WorkerHandle* previous_;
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
    std::vector<std::shared_ptr<WorkerHandle>> active_workers;
    std::vector<std::shared_ptr<WorkerHandle>> retired_workers;
    std::queue<std::packaged_task<void()>> tasks;
    std::uint64_t pool_size{0};
    std::uint64_t max_queue_size{100000};
    std::uint64_t waiting_producers{0};
    std::uint64_t waiting_worker_producers{0};
    std::uint64_t retiring_workers{0};
    std::uint64_t in_flight{0};
    bool stop{false};
};

struct DefaultThreadPool::ScopedWorkerJoiner {
    std::vector<std::shared_ptr<WorkerHandle>> workers;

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
        // Constructed in non-destroying static storage so late static destructors (for objects
        // initialized before DefaultThreadPool / DeferredWorkerReaper) never invoke Enqueue,
        // EnqueueBatch, or Flush on destroyed synchronization primitives.
        alignas(DeferredWorkerReaper) static unsigned char storage[sizeof(DeferredWorkerReaper)];
        static auto* const instance = new (storage) DeferredWorkerReaper();
        return *instance;
    }

    static bool
    IsStaticTeardownStarted() noexcept {
        return static_teardown_started.load(std::memory_order_acquire);
    }

    DeferredWorkerReaper(const DeferredWorkerReaper&) = delete;
    DeferredWorkerReaper&
    operator=(const DeferredWorkerReaper&) = delete;
    DeferredWorkerReaper(DeferredWorkerReaper&&) = delete;
    DeferredWorkerReaper&
    operator=(DeferredWorkerReaper&&) = delete;

    void
    EnsureExitFlushRegistered() noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            ensure_atexit_flush_registered_locked();
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
    }

    void
    FailNextStartForTesting() noexcept {
        fail_next_reaper_start_.store(true, std::memory_order_release);
    }

    void
    SimulateAtExitFlushForTesting() noexcept {
        flush_impl(true);
    }

    void
    Enqueue(std::shared_ptr<WorkerHandle>& worker) noexcept {
        if (!worker || !worker->thread.joinable()) {
            worker.reset();
            return;
        }
        std::thread previous_reaper;
        bool need_spawn_after_join = false;
        bool started = true;
        std::string error_message;
        try {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                append_one_locked(worker);
                if (pending_head_ != nullptr) {
                    ensure_atexit_flush_registered_locked();
                }
                prepare_reaper_start_locked(
                    previous_reaper, need_spawn_after_join, started, &error_message);
            }
            finish_reaper_start_noexcept(
                previous_reaper, need_spawn_after_join, started, error_message);
        } catch (const std::exception& e) {
            recover_unappended_failure_noexcept(&worker, nullptr, nullptr, e.what());
        } catch (...) {
            recover_unappended_failure_noexcept(&worker, nullptr, nullptr, "unknown exception");
        }
    }

    void
    EnqueueBatch(std::vector<std::shared_ptr<WorkerHandle>>& first,
                 std::vector<std::shared_ptr<WorkerHandle>>& second) noexcept {
        std::thread previous_reaper;
        bool need_spawn_after_join = false;
        bool started = true;
        std::string error_message;
        try {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                append_batch_locked(first);
                append_batch_locked(second);
                if (pending_head_ != nullptr) {
                    ensure_atexit_flush_registered_locked();
                }
                prepare_reaper_start_locked(
                    previous_reaper, need_spawn_after_join, started, &error_message);
            }
            finish_reaper_start_noexcept(
                previous_reaper, need_spawn_after_join, started, error_message);
        } catch (const std::exception& e) {
            recover_unappended_failure_noexcept(nullptr, &first, &second, e.what());
        } catch (...) {
            recover_unappended_failure_noexcept(nullptr, &first, &second, "unknown exception");
        }
    }

    void
    Flush() noexcept {
        flush_impl(false);
    }

private:
    DeferredWorkerReaper() {
        ensure_atexit_flush_registered_locked();
    }

    ~DeferredWorkerReaper() = default;

    static void
    on_atexit_flush() noexcept {
        static_teardown_started.store(true, std::memory_order_release);
        try {
            Instance().flush_impl(true);
        } catch (...) {  // NOLINT(bugprone-empty-catch)
        }
    }

    void
    ensure_atexit_flush_registered_locked() noexcept {
        if (atexit_flush_armed_) {
            return;
        }
        if (std::atexit(&DeferredWorkerReaper::on_atexit_flush) == 0) {
            atexit_flush_armed_ = true;
        }
    }

    void
    flush_impl(bool from_atexit) noexcept {
        if (!from_atexit && current_worker_ != nullptr &&
            current_worker_->deferred_to_reaper.load(std::memory_order_acquire)) {
            return;
        }
        try {
            const auto self_id = std::this_thread::get_id();
            std::thread finished_reaper;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (reaper_thread_.get_id() == self_id) {
                    if (from_atexit) {
                        atexit_flush_armed_ = false;
                    }
                    return;
                }
                for (;;) {
                    if (current_worker_ != nullptr &&
                        current_worker_->deferred_to_reaper.load(std::memory_order_acquire)) {
                        if (from_atexit) {
                            atexit_flush_armed_ = false;
                        }
                        (void)try_start_reaper_locked(nullptr);
                        return;
                    }
                    if (!reaper_thread_active_ && pending_head_ != nullptr) {
                        auto head = take_all_pending_locked();
                        ++active_drainers_;
                        lock.unlock();
                        drain_list_noexcept(head);
                        lock.lock();
                        --active_drainers_;
                        idle_cv_.notify_all();
                        continue;
                    }
                    if (pending_head_ == nullptr && active_drainers_ == 0) {
                        if (from_atexit) {
                            atexit_flush_armed_ = false;
                        }
                        break;
                    }
                    idle_cv_.wait(lock, [this]() {
                        if (current_worker_ != nullptr &&
                            current_worker_->deferred_to_reaper.load(std::memory_order_acquire)) {
                            return true;
                        }
                        return (!reaper_thread_active_ && pending_head_ != nullptr) ||
                               (pending_head_ == nullptr && active_drainers_ == 0);
                    });
                }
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

    void
    append_one_locked(std::shared_ptr<WorkerHandle>& worker) noexcept {
        if (!worker || !worker->thread.joinable()) {
            worker.reset();
            return;
        }
        worker->next_deferred.reset();
        worker->deferred_to_reaper.store(true, std::memory_order_release);
        if (!pending_head_) {
            pending_head_ = std::move(worker);
            pending_tail_ = pending_head_.get();
        } else {
            pending_tail_->next_deferred = std::move(worker);
            pending_tail_ = pending_tail_->next_deferred.get();
        }
    }

    void
    append_batch_locked(std::vector<std::shared_ptr<WorkerHandle>>& workers) noexcept {
        for (auto& worker : workers) {
            append_one_locked(worker);
        }
        workers.clear();
    }

    std::shared_ptr<WorkerHandle>
    take_all_pending_locked() noexcept {
        pending_tail_ = nullptr;
        return std::move(pending_head_);
    }

    bool
    try_start_reaper_locked(std::string* error_out) noexcept {
        if (reaper_thread_active_ || !pending_head_ || reaper_thread_.joinable()) {
            return true;
        }
        reaper_thread_active_ = true;
        ++active_drainers_;
        try {
            if (fail_next_reaper_start_.exchange(false, std::memory_order_acq_rel)) {
                throw std::system_error(
                    std::make_error_code(std::errc::resource_unavailable_try_again),
                    "injected deferred reaper thread creation failure");
            }
            reaper_thread_ = std::thread([this]() { this->reap_loop(); });
            return true;
        } catch (const std::exception& e) {
            reaper_thread_active_ = false;
            --active_drainers_;
            idle_cv_.notify_all();
            if (error_out != nullptr) {
                try {
                    *error_out = e.what();
                } catch (...) {  // NOLINT(bugprone-empty-catch)
                }
            }
            return false;
        } catch (...) {
            reaper_thread_active_ = false;
            --active_drainers_;
            idle_cv_.notify_all();
            return false;
        }
    }

    void
    prepare_reaper_start_locked(std::thread& previous_reaper,
                                bool& need_spawn_after_join,
                                bool& started,
                                std::string* error_out) noexcept {
        if (!pending_head_) {
            return;
        }
        idle_cv_.notify_all();
        if (reaper_thread_active_) {
            return;
        }
        if (reaper_thread_.joinable()) {
            reaper_thread_active_ = true;
            ++active_drainers_;
            previous_reaper = std::move(reaper_thread_);
            need_spawn_after_join = true;
            return;
        }
        started = try_start_reaper_locked(error_out);
    }

    void
    finish_reaper_start_noexcept(std::thread& previous_reaper,
                                 bool need_spawn_after_join,
                                 bool started,
                                 std::string& error_message) noexcept {
        if (previous_reaper.joinable()) {
            join_raw_thread_noexcept(previous_reaper, "deferred reaper");
        }
        if (need_spawn_after_join) {
            try {
                std::lock_guard<std::mutex> lock(mutex_);
                reaper_thread_active_ = false;
                --active_drainers_;
                if (pending_head_) {
                    started = try_start_reaper_locked(&error_message);
                } else {
                    idle_cv_.notify_all();
                }
            } catch (const std::exception& e) {
                started = false;
                try {
                    error_message = e.what();
                } catch (...) {  // NOLINT(bugprone-empty-catch)
                }
            } catch (...) {
                started = false;
            }
        }
        if (!started && !IsStaticTeardownStarted()) {
            try {
                logger::error(
                    "DefaultThreadPool failed to start deferred worker reaper thread ({}); "
                    "preserving deferred workers for FlushDeferredWorkerJoins",
                    error_message.empty() ? "unknown exception" : error_message.c_str());
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
    }

    static void
    drain_list_noexcept(std::shared_ptr<WorkerHandle>& head) noexcept {
        while (head) {
            std::shared_ptr<WorkerHandle> next = std::move(head->next_deferred);
            join_worker_direct_noexcept(head);
            head->deferred_to_reaper.store(false, std::memory_order_release);
            head.reset();
            head = std::move(next);
        }
    }

    static void
    detach_one_noexcept(std::shared_ptr<WorkerHandle>& item) noexcept {
        if (!item) {
            return;
        }
        if (item->thread.joinable()) {
            detach_raw_thread_noexcept(item->thread);
        }
        item->deferred_to_reaper.store(false, std::memory_order_release);
        item.reset();
    }

    static void
    detach_batch_noexcept(std::vector<std::shared_ptr<WorkerHandle>>& workers) noexcept {
        for (auto& item : workers) {
            detach_one_noexcept(item);
        }
        workers.clear();
    }

    void
    reap_loop() noexcept {
        for (;;) {
            std::shared_ptr<WorkerHandle> head;
            try {
                std::lock_guard<std::mutex> lock(mutex_);
                if (!pending_head_) {
                    reaper_thread_active_ = false;
                    --active_drainers_;
                    idle_cv_.notify_all();
                    return;
                }
                head = take_all_pending_locked();
            } catch (...) {
                return;
            }
            drain_list_noexcept(head);
        }
    }

    static void
    recover_unappended_failure_noexcept(std::shared_ptr<WorkerHandle>* single,
                                        std::vector<std::shared_ptr<WorkerHandle>>* first,
                                        std::vector<std::shared_ptr<WorkerHandle>>* second,
                                        const char* reason) noexcept {
        if (!IsStaticTeardownStarted()) {
            try {
                logger::error("DefaultThreadPool failed to lock deferred worker reaper mutex: {}",
                              reason);
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
        if (single != nullptr) {
            detach_one_noexcept(*single);
        }
        if (first != nullptr) {
            detach_batch_noexcept(*first);
        }
        if (second != nullptr) {
            detach_batch_noexcept(*second);
        }
    }

    inline static std::atomic<bool> static_teardown_started{false};

    std::mutex mutex_;
    std::condition_variable idle_cv_;
    std::shared_ptr<WorkerHandle> pending_head_;
    WorkerHandle* pending_tail_{nullptr};
    std::thread reaper_thread_;
    std::uint64_t active_drainers_{0};
    std::atomic<bool> fail_next_reaper_start_{false};
    bool reaper_thread_active_{false};
    bool atexit_flush_armed_{false};
};

DefaultThreadPool::DefaultThreadPool(std::uint64_t threads)
    : state_(std::make_shared<SharedState>(allocate_pool_id(), threads)) {
    DeferredWorkerReaper::Instance().EnsureExitFlushRegistered();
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
    try {
        DeferredWorkerReaper::Instance().Flush();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
}

void
DefaultThreadPool::FailNextReaperThreadStartForTesting() noexcept {
    try {
        DeferredWorkerReaper::Instance().FailNextStartForTesting();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
}

void
DefaultThreadPool::SimulateAtExitFlushForTesting() noexcept {
    try {
        DeferredWorkerReaper::Instance().SimulateAtExitFlushForTesting();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
}

void
DefaultThreadPool::start_worker_locked(const std::shared_ptr<SharedState>& state) {
    auto handle = std::make_shared<WorkerHandle>();
    // Workers intentionally co-own SharedState and their WorkerHandle so the task queue and
    // per-worker flags outlive DefaultThreadPool if destruction is deferred from a worker
    // thread (queued tasks keep draining until tasks.empty(), after which worker_loop exits).
    handle->thread = std::thread([state, handle]() { worker_loop(state, handle); });
    state->active_workers.push_back(std::move(handle));
}

void
DefaultThreadPool::worker_loop(std::shared_ptr<SharedState> state,
                               std::shared_ptr<WorkerHandle> worker) {
    WorkerThreadScope worker_scope(worker.get());
    for (;;) {
        std::packaged_task<void()> task;
        bool notify_producers = false;
        {
            std::unique_lock<std::mutex> lock(state->mutex);
            state->condition_consumers.wait(lock, [&state, &worker]() {
                return state->stop || worker->retired || !state->tasks.empty();
            });
            if (worker->retired || (state->stop && state->tasks.empty())) {
                const bool was_retired = worker->retired;
                if (was_retired && state->retiring_workers > 0) {
                    --state->retiring_workers;
                }
                const bool forward_wakeup = was_retired && !state->stop && !state->tasks.empty();
                worker->exited = true;
                lock.unlock();
                if (forward_wakeup) {
                    state->condition_consumers.notify_all();
                }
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
        worker->nested_slack_used = false;
        {
            PoolThreadScope scope(state->pool_id);
            auto current_task = std::move(task);
            current_task();
        }
        worker->nested_slack_used = false;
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
DefaultThreadPool::detach_raw_thread_noexcept(std::thread& thread) noexcept {
    if (!thread.joinable()) {
        return;
    }
    try {
        thread.detach();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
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
        if (!DeferredWorkerReaper::IsStaticTeardownStarted()) {
            try {
                logger::error("DefaultThreadPool failed to join {} thread: {}", role, e.what());
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
        detach_raw_thread_noexcept(thread);
    } catch (...) {
        if (!DeferredWorkerReaper::IsStaticTeardownStarted()) {
            try {
                logger::error("DefaultThreadPool failed to join {} thread: unknown exception",
                              role);
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
        detach_raw_thread_noexcept(thread);
    }
}

void
DefaultThreadPool::join_worker_direct_noexcept(
    const std::shared_ptr<WorkerHandle>& worker) noexcept {
    if (!worker) {
        return;
    }
    join_raw_thread_noexcept(worker->thread, "worker");
}

void
DefaultThreadPool::join_worker_noexcept(std::shared_ptr<WorkerHandle>& worker) noexcept {
    if (!worker || !worker->thread.joinable()) {
        worker.reset();
        return;
    }
    if (current_worker_ != nullptr || current_pool_id != 0 ||
        worker->thread.get_id() == std::this_thread::get_id()) {
        DeferredWorkerReaper::Instance().Enqueue(worker);
        return;
    }
    join_worker_direct_noexcept(worker);
    worker.reset();
}

void
DefaultThreadPool::shutdown() noexcept {
    auto state = state_;
    if (!state) {
        return;
    }
    ScopedWorkerJoiner retired;
    ScopedWorkerJoiner active;
    try {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->stop && state->active_workers.empty() && state->retired_workers.empty()) {
            return;
        }
        state->stop = true;
        state->pool_size = 0;
        retired.workers.swap(state->retired_workers);
        active.workers.swap(state->active_workers);
    } catch (const std::exception& e) {
        if (!DeferredWorkerReaper::IsStaticTeardownStarted()) {
            try {
                logger::error("DefaultThreadPool failed to lock mutex during shutdown: {}",
                              e.what());
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
        return;
    } catch (...) {
        if (!DeferredWorkerReaper::IsStaticTeardownStarted()) {
            try {
                logger::error("DefaultThreadPool failed to lock mutex during shutdown");
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }
        return;
    }
    state->condition_consumers.notify_all();
    state->condition_producers.notify_all();

    // When destruction originates on any DefaultThreadPool worker (whether of this pool or
    // another pool), hand off worker joins to the external reaper so running worker tasks never
    // block on self-joins, peer futures, or cyclic cross-pool destruction joins.
    const auto self_id = std::this_thread::get_id();
    bool initiated_on_pool_worker = (current_worker_ != nullptr || current_pool_id != 0);
    if (!initiated_on_pool_worker) {
        auto matches_self = [self_id](const std::shared_ptr<WorkerHandle>& worker) {
            return worker && worker->thread.get_id() == self_id;
        };
        initiated_on_pool_worker =
            std::any_of(retired.workers.begin(), retired.workers.end(), matches_self) ||
            std::any_of(active.workers.begin(), active.workers.end(), matches_self);
    }
    if (initiated_on_pool_worker) {
        DeferredWorkerReaper::Instance().EnqueueBatch(retired.workers, active.workers);
        return;
    }
    retired.JoinAll();
    active.JoinAll();
}

std::future<void>
DefaultThreadPool::Enqueue(std::function<void(void)> task) {
    auto state = state_;
    std::packaged_task<void()> packaged(std::move(task));
    std::future<void> res = packaged.get_future();
    bool notify_all_consumers = false;
    {
        std::unique_lock<std::mutex> lock(state->mutex);
        if (state->tasks.size() >= state->max_queue_size) {
            const bool on_this_pool =
                (current_pool_id == state->pool_id && current_worker_ != nullptr);
            if (on_this_pool && !current_worker_->nested_slack_used) {
                current_worker_->nested_slack_used = true;
            } else if (on_this_pool &&
                       state->waiting_worker_producers + 1 >= state->active_workers.size()) {
                throw std::runtime_error("ThreadPool queue size limit exceeded by nested enqueue");
            } else {
                WaitingProducerGuard waiting_guard(
                    state->waiting_producers,
                    on_this_pool ? &state->waiting_worker_producers : nullptr);
                state->condition_producers.wait(lock, [&state, on_this_pool]() {
                    return state->tasks.size() < state->max_queue_size || state->stop ||
                           (on_this_pool &&
                            state->waiting_worker_producers >= state->active_workers.size());
                });
                if (!state->stop && on_this_pool && state->tasks.size() >= state->max_queue_size) {
                    throw std::runtime_error(
                        "ThreadPool queue size limit exceeded by nested enqueue");
                }
            }
        }
        if (state->stop) {
            throw std::runtime_error("enqueue on stopped ThreadPool");
        }
        state->tasks.push(std::move(packaged));
        ++state->in_flight;
        notify_all_consumers = (state->retiring_workers > 0);
    }
    if (notify_all_consumers) {
        state->condition_consumers.notify_all();
    } else {
        state->condition_consumers.notify_one();
    }
    return res;
}

bool
DefaultThreadPool::IsCurrentThread() const {
    return state_ != nullptr && current_pool_id == state_->pool_id;
}

void
DefaultThreadPool::WaitUntilEmpty() {
    auto state = state_;
    std::unique_lock<std::mutex> lock(state->mutex);
    state->in_flight_condition.wait(lock, [&state]() { return state->in_flight == 0; });
}

void
DefaultThreadPool::SetPoolSize(std::uint64_t limit) {
    auto state = state_;
    if (limit < 1) {
        limit = 1;
    }
    ScopedWorkerJoiner exited_retired;
    bool shrunk = false;
    bool wake_worker_producers = false;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->stop) {
            return;
        }
        if (!state->retired_workers.empty() && current_worker_ == nullptr && current_pool_id == 0) {
            exited_retired.workers.reserve(state->retired_workers.size());
            const auto self_id = std::this_thread::get_id();
            auto it = state->retired_workers.begin();
            while (it != state->retired_workers.end()) {
                if ((*it)->exited && (*it)->thread.get_id() != self_id) {
                    exited_retired.workers.push_back(std::move(*it));
                    it = state->retired_workers.erase(it);
                } else {
                    ++it;
                }
            }
        }
        const std::uint64_t old_size = state->active_workers.size();
        if (limit > old_size) {
            state->active_workers.reserve(limit);
            for (std::uint64_t i = old_size; i < limit; ++i) {
                start_worker_locked(state);
                state->pool_size = state->active_workers.size();
            }
        } else if (limit < old_size) {
            const std::uint64_t retiring_delta = old_size - limit;
            state->retired_workers.reserve(state->retired_workers.size() + retiring_delta);
            for (std::uint64_t i = limit; i < old_size; ++i) {
                state->active_workers[i]->retired = true;
                ++state->retiring_workers;
                state->retired_workers.push_back(std::move(state->active_workers[i]));
            }
            state->active_workers.resize(limit);
            state->pool_size = limit;
            shrunk = true;
            wake_worker_producers = (state->waiting_worker_producers > 0);
        } else {
            state->pool_size = limit;
        }
    }
    if (shrunk) {
        state->condition_consumers.notify_all();
    }
    if (wake_worker_producers) {
        state->condition_producers.notify_all();
    }
    exited_retired.JoinAll();
}

void
DefaultThreadPool::SetQueueSizeLimit(std::uint64_t limit) {
    auto state = state_;
    bool notify = false;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->stop) {
            return;
        }
        const std::uint64_t old_limit = state->max_queue_size;
        state->max_queue_size = std::max<std::uint64_t>(limit, 1);
        notify = (old_limit != state->max_queue_size);
    }
    if (notify) {
        state->condition_producers.notify_all();
    }
}

}  // namespace vsag
