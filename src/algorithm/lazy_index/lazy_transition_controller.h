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

#include <atomic>
#include <functional>
#include <mutex>
#include <shared_mutex>

#include "algorithm/bruteforce/bruteforce.h"

namespace vsag {

class LazyTransitionController {
public:
    enum class Phase : uint8_t { FLAT = 0, MATERIALIZED = 1, GRAPH = MATERIALIZED };
    using Factory = std::function<InnerIndexPtr()>;

    LazyTransitionController(uint64_t threshold, std::shared_ptr<BruteForce> flat, Factory factory)
        : threshold_(threshold), flat_(std::move(flat)), factory_(std::move(factory)) {
    }

    template <typename Lock>
    class Access {
    public:
        explicit Access(const LazyTransitionController& owner)
            : lock_(owner.mutex_), index_(owner.Active()) {
        }
        InnerIndexInterface&
        operator*() const {
            return *index_;
        }
        InnerIndexInterface*
        operator->() const {
            return index_;
        }

    private:
        Lock lock_;
        InnerIndexInterface* index_;
    };

    auto
    Read() const {
        return Access<std::shared_lock<std::shared_mutex>>(*this);
    }

    // Add and updates also hold shared access. Exclude them for the entire snapshot.
    auto
    Snapshot() const {
        return Access<std::unique_lock<std::shared_mutex>>(*this);
    }

    Phase
    GetPhase() const {
        return phase_.load(std::memory_order_acquire);
    }
    uint64_t
    Threshold() const {
        return threshold_;
    }

    using PrepareDataset = std::function<DatasetPtr(
        const DatasetPtr&, const InnerIndexInterface&, std::vector<int64_t>&)>;

    std::vector<int64_t>
    Build(const DatasetPtr& data) {
        std::unique_lock lock(mutex_);
        CHECK_ARGUMENT(Active()->GetNumElements() == 0, "index is not empty");
        return BuildLocked(data);
    }

    std::vector<int64_t>
    BuildPrepared(const DatasetPtr& data, const PrepareDataset& prepare) {
        std::unique_lock lock(mutex_);
        CHECK_ARGUMENT(Active()->GetNumElements() == 0, "index is not empty");
        std::vector<int64_t> failed;
        auto prepared = prepare(data, *Active(), failed);
        auto backend_failed = BuildLocked(prepared);
        failed.insert(failed.end(), backend_failed.begin(), backend_failed.end());
        return failed;
    }

    std::vector<int64_t>
    Add(const DatasetPtr& data) {
        std::vector<int64_t> failed;
        bool need_transition = false;
        {
            std::shared_lock lock(mutex_);
            if (GetPhase() == Phase::FLAT) {
                failed = flat_->Add(data);
                need_transition = static_cast<uint64_t>(flat_->GetNumElements()) >= threshold_;
            } else {
                failed = materialized_->Add(data);
            }
        }
        if (need_transition)
            Promote();
        return failed;
    }

    std::vector<int64_t>
    AddPrepared(const DatasetPtr& data, const PrepareDataset& prepare) {
        std::unique_lock lock(mutex_);
        std::vector<int64_t> failed;
        auto prepared = prepare(data, *Active(), failed);
        if (prepared->GetNumElements() != 0) {
            auto backend_failed = Active()->Add(prepared);
            failed.insert(failed.end(), backend_failed.begin(), backend_failed.end());
        }
        if (GetPhase() == Phase::FLAT &&
            static_cast<uint64_t>(flat_->GetNumElements()) >= threshold_) {
            PromoteLocked();
        }
        return failed;
    }

    uint32_t
    Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
        std::shared_lock lock(mutex_);
        return Active()->Remove(ids, GetPhase() == Phase::FLAT ? RemoveMode::FORCE_REMOVE : mode);
    }

    void
    Restore(Phase phase,
            StreamReader& reader,
            const std::function<std::shared_ptr<BruteForce>()>& make_flat) {
        std::unique_lock lock(mutex_);
        if (phase == Phase::FLAT) {
            auto candidate = make_flat();
            candidate->InitFeatures();
            candidate->Deserialize(reader);
            flat_ = std::move(candidate);
            materialized_.reset();
            phase_.store(Phase::FLAT, std::memory_order_release);
        } else {
            auto candidate = factory_();
            candidate->InitFeatures();
            candidate->Deserialize(reader);
            Publish(std::move(candidate));
        }
    }

private:
    std::vector<int64_t>
    BuildLocked(const DatasetPtr& data) {
        if (GetPhase() == Phase::FLAT &&
            static_cast<uint64_t>(data->GetNumElements()) < threshold_) {
            return flat_->Build(data);
        }
        auto candidate = factory_();
        candidate->InitFeatures();
        auto failed = candidate->Build(data);
        Publish(std::move(candidate));
        return failed;
    }
    InnerIndexInterface*
    Active() const {
        return GetPhase() == Phase::FLAT ? static_cast<InnerIndexInterface*>(flat_.get())
                                         : materialized_.get();
    }
    void
    Publish(InnerIndexPtr candidate) {
        materialized_ = std::move(candidate);
        flat_.reset();
        phase_.store(Phase::MATERIALIZED, std::memory_order_release);
    }
    void
    Promote();
    void
    PromoteLocked();
    std::atomic<Phase> phase_{Phase::FLAT};
    const uint64_t threshold_;
    std::shared_ptr<BruteForce> flat_;
    InnerIndexPtr materialized_;
    Factory factory_;
    mutable std::shared_mutex mutex_;
};

}  // namespace vsag
