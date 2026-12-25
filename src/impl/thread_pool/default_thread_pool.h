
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

    // When destroyed from any thread outside this pool, drains queued tasks and joins all
    // active and retired worker threads synchronously before returning. If the final shared
    // owner is destroyed from inside one of this pool's own workers, joins are handed off to
    // an internal reaper (so the running task can finish without self- or peer-future
    // deadlock) while already-queued tasks finish draining on the shared worker state; call
    // FlushDeferredWorkerJoins() when a synchronous post-destruction barrier is required.
    ~DefaultThreadPool() override;

    DefaultThreadPool(const DefaultThreadPool&) = delete;
    DefaultThreadPool&
    operator=(const DefaultThreadPool&) = delete;
    DefaultThreadPool(DefaultThreadPool&&) = delete;
    DefaultThreadPool&
    operator=(DefaultThreadPool&&) = delete;

    // Blocks external producers while queued tasks reach SetQueueSizeLimit(). A worker of
    // this pool gets a one-task nested slack slot before waiting (and throws if waiting would
    // park the final active worker) so bounded queue limits hold without self-deadlock;
    // callers that await sub-task futures must still execute inline when IsCurrentThread()
    // is true.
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

    // Waits for any worker threads whose joins were deferred by worker-side pool destruction.
    // Also invoked automatically during static teardown before shared-library unload.
    static void
    FlushDeferredWorkerJoins() noexcept;

    // Test hook: forces the next on-demand deferred reaper thread creation to fail so tests can
    // deterministically verify that deferred worker handles remain preserved and joined by
    // FlushDeferredWorkerJoins() or a re-armed atexit flush hook.
    static void
    FailNextReaperThreadStartForTesting() noexcept;

    // Test hook: simulates an atexit flush pass (draining pending deferred joins and disarming the
    // current atexit registration) so unit tests can deterministically exercise late static pool
    // destruction occurring after the initial exit flush has already run.
    static void
    SimulateAtExitFlushForTesting() noexcept;

private:
    struct WorkerHandle;
    struct SharedState;
    struct ScopedWorkerJoiner;
    class WorkerThreadScope;
    class DeferredWorkerReaper;

    static void
    start_worker_locked(const std::shared_ptr<SharedState>& state);

    static void
    worker_loop(std::shared_ptr<SharedState> state, std::shared_ptr<WorkerHandle> worker);

    static void
    detach_raw_thread_noexcept(std::thread& thread) noexcept;

    static void
    join_raw_thread_noexcept(std::thread& thread, const char* role) noexcept;

    static void
    join_worker_direct_noexcept(const std::shared_ptr<WorkerHandle>& worker) noexcept;

    static void
    join_worker_noexcept(std::shared_ptr<WorkerHandle>& worker) noexcept;

    void
    shutdown() noexcept;

    inline static thread_local WorkerHandle* current_worker_{nullptr};

    std::shared_ptr<SharedState> state_;
};

}  // namespace vsag
