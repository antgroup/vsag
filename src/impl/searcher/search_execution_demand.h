// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <list>
#include <memory>
#include <vector>

namespace vsag {
class SearchExecutionContext;
class SearchExecutionBroker;
struct SearchExecutionDemandState;

// A single background permit. Release at the end of the running task; destruction
// also covers rejected/unstarted submissions. Callable copies cannot double-release.
class SearchExecutionPermit {
public:
    ~SearchExecutionPermit();
    void
    Release() noexcept;
    SearchExecutionPermit(const SearchExecutionPermit&) = delete;
    SearchExecutionPermit&
    operator=(const SearchExecutionPermit&) = delete;

private:
    friend class SearchExecutionBroker;
    SearchExecutionPermit(std::shared_ptr<SearchExecutionContext> context,
                          std::shared_ptr<SearchExecutionDemandState> state,
                          uint32_t slot);
    std::shared_ptr<SearchExecutionContext> context_;
    std::shared_ptr<SearchExecutionDemandState> state_;
    uint32_t slot_;
    std::atomic<bool> released_{true};
    bool resource_event_{true};
};

// Internal cooperative demand; does not own the caller's work or futures.
// Close stops submissions and waits for submit callbacks, never for worker jobs.
// The owner must then drain accepted jobs before destroying borrowed query state.
// Submit/failure callbacks run outside the resource mutex and must not call Close.
class SearchExecutionDemand {
public:
    // True accepts a job; false defers without retaining the token or accepting work.
    using Submit = std::function<bool(uint32_t, std::shared_ptr<SearchExecutionPermit>)>;
    using Failure = std::function<void(std::exception_ptr)>;
    SearchExecutionDemand(std::shared_ptr<SearchExecutionContext> context,
                          uint32_t width,
                          Submit submit,
                          Failure failure);
    ~SearchExecutionDemand();
    SearchExecutionDemand(const SearchExecutionDemand&) = delete;
    SearchExecutionDemand&
    operator=(const SearchExecutionDemand&) = delete;
    void
    SetReady(bool ready);
    // Update only under an owner work-queue lock; notify capacity after unlocking.
    void
    UpdateReady(bool ready);
    bool
    ShouldYield() const;
    void
    Close() noexcept;
    std::exception_ptr
    GetFailure() const;
    uint64_t
    DeferredCount() const;

private:
    std::shared_ptr<SearchExecutionContext> context_;
    std::shared_ptr<SearchExecutionDemandState> state_;
};

class SearchExecutionBroker {
public:
    explicit SearchExecutionBroker(SearchExecutionContext& context) : context_(context) {
    }
    void
    Notify(bool resource_event = true) noexcept;

private:
    friend class SearchExecutionDemand;
    friend class SearchExecutionPermit;
    SearchExecutionContext& context_;
    std::list<std::weak_ptr<SearchExecutionDemandState>> groups_;
    std::atomic<bool> registered_{false};
    bool dispatching_{false};
    uint64_t epoch_{0};
};
}  // namespace vsag
