// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#include "search_execution_demand.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <utility>

#include "search_execution_context.h"

namespace vsag {
struct SearchExecutionDemandState {
    std::weak_ptr<SearchExecutionContext> context;
    SearchExecutionDemand::Submit submit;
    SearchExecutionDemand::Failure failure;
    std::vector<bool> occupied;
    bool ready{false};
    bool closed{false};
    bool failed{false};
    std::exception_ptr error;
    std::exception_ptr callback_error;
    uint32_t submitting{0};
    uint64_t deferred_epoch{std::numeric_limits<uint64_t>::max()};
    uint64_t deferrals{0};
    std::condition_variable idle;
};

SearchExecutionPermit::SearchExecutionPermit(std::shared_ptr<SearchExecutionContext> context,
                                             std::shared_ptr<SearchExecutionDemandState> state,
                                             uint32_t slot)
    : context_(std::move(context)), state_(std::move(state)), slot_(slot) {
}
SearchExecutionPermit::~SearchExecutionPermit() {
    Release();
}
void
SearchExecutionPermit::Release() noexcept {
    if (released_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    // A completed pool callable may outlive its ready future. It must not keep
    // the last owning context (and hence destroy its own pool) on that worker.
    auto context = std::move(context_);
    auto state = std::move(state_);
    {
        std::lock_guard<std::mutex> lock(context->mutex);
        assert(state->occupied[slot_] && context->busy > 0);
        state->occupied[slot_] = false;
        --context->busy;
        // A returning group goes behind existing demand, rather than repeatedly
        // reclaiming its own permit ahead of a later arrival.
        auto& groups = context->broker->groups_;
        for (auto it = groups.begin(); it != groups.end(); ++it) {
            if (it->lock() == state) {
                groups.splice(groups.end(), groups, it);
                break;
            }
        }
    }
    if (resource_event_) {
        context->NotifyCapacity();
    } else {
        context->broker->Notify(false);
    }
}

SearchExecutionDemand::SearchExecutionDemand(std::shared_ptr<SearchExecutionContext> context,
                                             uint32_t width,
                                             Submit submit,
                                             Failure failure)
    : context_(std::move(context)), state_(std::make_shared<SearchExecutionDemandState>()) {
    if (!context_ || width < 1 || width > 512 || !submit || !failure) {
        throw std::invalid_argument("invalid cooperative execution demand");
    }
    if (!context_->pool || context_->pool->RequiresInlineExecution()) {
        throw std::invalid_argument("cooperative demand requires an independent execution pool");
    }
    state_->context = context_;
    state_->occupied.resize(width, false);
    state_->occupied[0] = true;  // The caller owns slot zero; its reservation is external.
    state_->submit = std::move(submit);
    state_->failure = std::move(failure);
    auto& broker = *context_->broker;
    std::lock_guard<std::mutex> lock(context_->mutex);
    broker.groups_.push_back(state_);
    broker.registered_.store(true, std::memory_order_release);
}
SearchExecutionDemand::~SearchExecutionDemand() {
    Close();
}
void
SearchExecutionDemand::UpdateReady(bool ready) {
    {
        std::lock_guard<std::mutex> lock(context_->mutex);
        if (state_->closed || state_->failed) {
            return;
        }
        state_->ready = ready;
        if (ready) {
            state_->deferred_epoch = std::numeric_limits<uint64_t>::max();
        }
    }
}
void
SearchExecutionDemand::SetReady(bool ready) {
    UpdateReady(ready);
    context_->NotifyCapacity();
}
bool
SearchExecutionDemand::ShouldYield() const {
    std::lock_guard<std::mutex> lock(context_->mutex);
    const auto& groups = context_->broker->groups_;
    return std::any_of(groups.begin(), groups.end(), [&](const auto& entry) {
        auto other = entry.lock();
        return other && other != state_ && !other->closed && !other->failed && other->ready &&
               other->deferred_epoch != context_->broker->epoch_ &&
               std::find(other->occupied.begin(), other->occupied.end(), false) !=
                   other->occupied.end();
    });
}
void
SearchExecutionDemand::Close() noexcept {
    {
        std::unique_lock<std::mutex> lock(context_->mutex);
        state_->closed = true;
        state_->ready = false;
        auto& broker = *context_->broker;
        for (auto it = broker.groups_.begin(); it != broker.groups_.end();) {
            auto group = it->lock();
            if (!group || group == state_) {
                it = broker.groups_.erase(it);
            } else {
                ++it;
            }
        }
        broker.registered_.store(!broker.groups_.empty(), std::memory_order_release);
        state_->idle.wait(lock, [&] { return state_->submitting == 0; });
    }
    context_->NotifyCapacity();
}

std::exception_ptr
SearchExecutionDemand::GetFailure() const {
    std::lock_guard<std::mutex> lock(context_->mutex);
    return state_->error ? state_->error : state_->callback_error;
}

uint64_t
SearchExecutionDemand::DeferredCount() const {
    std::lock_guard<std::mutex> lock(context_->mutex);
    return state_->deferrals;
}
void
SearchExecutionBroker::Notify(bool resource_event) noexcept {
    if (!registered_.load(std::memory_order_acquire)) {
        return;
    }
    std::unique_lock<std::mutex> lock(context_.mutex);
    if (resource_event) {
        ++epoch_;
    }
    if (dispatching_) {
        return;
    }
    dispatching_ = true;
    while (context_.busy < context_.limit && context_.callers + context_.busy < context_.slots) {
        std::shared_ptr<SearchExecutionDemandState> selected;
        uint32_t slot = 0;
        for (auto it = groups_.begin(); it != groups_.end();) {
            auto state = it->lock();
            if (!state) {
                it = groups_.erase(it);
                continue;
            }
            auto free = std::find(state->occupied.begin(), state->occupied.end(), false);
            if (state->ready && !state->closed && !state->failed &&
                state->deferred_epoch != epoch_ && free != state->occupied.end()) {
                selected = std::move(state);
                slot = static_cast<uint32_t>(free - selected->occupied.begin());
                groups_.splice(groups_.end(), groups_, it);
                break;
            }
            ++it;
        }
        if (!selected) {
            break;
        }
        std::shared_ptr<SearchExecutionPermit> permit;
        try {
            permit.reset(new SearchExecutionPermit(selected->context.lock(), selected, slot));
        } catch (...) {
            auto error = std::current_exception();
            selected->ready = false;
            selected->failed = true;
            selected->error = error;
            ++selected->submitting;
            lock.unlock();
            try {
                selected->failure(error);
            } catch (...) {
                std::lock_guard<std::mutex> failure_lock(context_.mutex);
                selected->callback_error = std::current_exception();
            }
            lock.lock();
            --selected->submitting;
            selected->idle.notify_all();
            continue;
        }
        selected->occupied[slot] = true;
        ++context_.busy;
        permit->released_.store(false, std::memory_order_relaxed);
        ++selected->submitting;
        const auto attempt_epoch = epoch_;
        lock.unlock();
        std::exception_ptr error;
        bool accepted = false;
        try {
            accepted = selected->submit(slot, permit);
            if (accepted && permit.use_count() == 1 &&
                !permit->released_.load(std::memory_order_acquire)) {
                throw std::logic_error("submit must retain or complete the background permit");
            }
        } catch (...) {
            error = std::current_exception();
        }
        if (!error && !accepted) {
            if (permit.use_count() != 1) {
                try {
                    throw std::logic_error("deferred submission retained its permit");
                } catch (...) {
                    error = std::current_exception();
                }
            } else {
                lock.lock();
                selected->deferred_epoch = attempt_epoch;
                ++selected->deferrals;
                lock.unlock();
                permit->resource_event_ = false;
            }
        }
        if (error) {
            lock.lock();
            selected->ready = false;
            selected->failed = true;
            selected->error = error;
            lock.unlock();
            try {
                selected->failure(error);
            } catch (...) {
                std::lock_guard<std::mutex> failure_lock(context_.mutex);
                selected->callback_error = std::current_exception();
            }
            permit->Release();
        }
        // A successful submit must retain the token until the task completes.
        // Dropping it here also safely releases a submit that accepted no job.
        permit.reset();
        lock.lock();
        --selected->submitting;
        selected->idle.notify_all();
    }
    dispatching_ = false;
}
void
SearchExecutionContext::NotifyCapacity() noexcept {
    if (broker) {
        broker->Notify();
    }
}
}  // namespace vsag
