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

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <future>
#include <limits>
#include <mutex>
#include <optional>
#include <queue>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <ctime>
#endif

#include "attr/executor/executor.h"
#include "impl/heap/standard_heap.h"
#include "impl/inner_search_param.h"
#include "impl/reasoning/reasoning_context.h"
#include "ivf.h"  // IWYU pragma: keep
#include "query_context.h"
#include "utils/util_functions.h"

namespace vsag {

static constexpr BucketIdType INVALID_BUCKET_ID = static_cast<BucketIdType>(-1);

namespace {
using ProfileClock = std::chrono::steady_clock;

// A null destination performs no clock reads, including in the destructor.
class ProfileTimer {
public:
    explicit ProfileTimer(uint64_t* destination) : destination_(destination) {
        if (destination_ != nullptr) {
            start_ = ProfileClock::now();
        }
    }

    ~ProfileTimer() {
        Stop();
    }

    [[nodiscard]] ProfileClock::time_point
    Start() const noexcept {
        return start_;
    }

    void
    Stop() noexcept {
        if (destination_ != nullptr) {
            *destination_ += static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(ProfileClock::now() - start_)
                    .count());
            destination_ = nullptr;
        }
    }

private:
    uint64_t* destination_;
    ProfileClock::time_point start_;
};

uint64_t
profile_nanoseconds(ProfileClock::duration duration) noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
}

bool
read_thread_cpu(uint64_t& value) noexcept {
#if defined(__linux__) && defined(CLOCK_THREAD_CPUTIME_ID)
    timespec time{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time) == 0) {
        value = static_cast<uint64_t>(time.tv_sec) * 1000000000ULL +
                static_cast<uint64_t>(time.tv_nsec);
        return true;
    }
#endif
    return false;
}

// Lives inside one worker, including on callback/allocator exceptions.
class ProfileWorkerGuard {
public:
    ProfileWorkerGuard(SearchProfile::Worker* worker, ProfileClock::time_point scan_start)
        : worker_(worker), scan_start_(scan_start) {
        if (worker_ != nullptr) {
            cpu_started_ = read_thread_cpu(cpu_start_);
            start_ = ProfileClock::now();
            worker_->start_ns = profile_nanoseconds(start_ - scan_start_);
        }
    }

    ~ProfileWorkerGuard() {
        if (worker_ != nullptr) {
            const auto end = ProfileClock::now();
            uint64_t cpu_end = 0;
            const bool cpu_ended = read_thread_cpu(cpu_end);
            worker_->end_ns = profile_nanoseconds(end - scan_start_);
            worker_->execution_ns = profile_nanoseconds(end - start_);
            worker_->cpu_available = cpu_started_ and cpu_ended and cpu_end >= cpu_start_;
            if (worker_->cpu_available) {
                worker_->cpu_ns = cpu_end - cpu_start_;
            }
        }
    }

private:
    SearchProfile::Worker* worker_;
    ProfileClock::time_point scan_start_;
    ProfileClock::time_point start_;
    uint64_t cpu_start_{0};
    bool cpu_started_{false};
};

// A claim is at most width - 1 ranks ahead of the first uncommitted rank.
// Cancellation competes with admission on the same counter, so a stale claim
// cannot reopen a stopped window. Already admitted callbacks still run.
class RankWindow {
public:
    RankWindow(uint64_t count, uint64_t width) : count_(count), width_(width) {
    }

    uint64_t
    Claim() {
        // Short callbacks normally finish before parking would pay off.
        constexpr uint64_t spin_limit = 256;
        uint64_t spins = 0;
        auto rank = next_.load();
        while (rank < count_) {
            if (rank < committed_.load() + width_) {
                if (next_.compare_exchange_weak(rank, rank + 1)) {
                    return rank;
                }
            } else {
                if (++spins == spin_limit) {
                    std::unique_lock<std::mutex> lock(mutex_);
                    ++waiters_;
                    ready_.wait(lock, [&]() {
                        return next_.load() == count_ or rank < committed_.load() + width_;
                    });
                    --waiters_;
                    spins = 0;
                }
                rank = next_.load();
            }
        }
        return count_;
    }

    void
    Advance(uint64_t rank) {
        committed_.store(rank);
        wake_waiters();
    }

    void
    Stop() {
        next_.store(count_);
        wake_waiters();
    }

private:
    void
    wake_waiters() {
        // Sequential consistency pairs publication + waiter check with waiter
        // registration + predicate check. Take the mutex only on the slow path
        // so notification cannot race between a false predicate and parking.
        if (waiters_.load() != 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            ready_.notify_all();
        }
    }

    const uint64_t count_;
    const uint64_t width_;
    // Keep immutable bounds off the frequently written claim and commit lines.
    std::array<char, 64 - 2 * sizeof(uint64_t)> padding_{};
    alignas(64) std::atomic<uint64_t> next_{0};
    alignas(64) std::atomic<uint64_t> committed_{0};
    std::atomic<uint64_t> waiters_{0};
    std::mutex mutex_;
    std::condition_variable ready_;
};

}  // namespace

DistHeapPtr
IVF::search_with_score_ordered_filter(const DatasetPtr& query,
                                      const SearchRequest& request,
                                      const InnerSearchParam& param,
                                      QueryContext& ctx,
                                      ReasoningContext* reasoning_ctx) const {
    // Keep the route selection identical to legacy custom distance search. This
    // small duplication isolates the existing hot worker's translation unit.
    const auto* query_data = query->GetFloat32Vectors();
    CHECK_ARGUMENT(param.time_cost == nullptr, "score-ordered IVF search requires no deadline");
    Vector<BucketIdType> candidate_buckets(allocator_);
    if (not param.bucket_ids.empty()) {
        candidate_buckets.reserve(param.bucket_ids.size());
        for (auto id : param.bucket_ids) {
            candidate_buckets.push_back(static_cast<BucketIdType>(id));
        }
    } else if (const auto* medoid_labels = partition_strategy_->MedoidLabels();
               medoid_labels != nullptr) {
        const auto& labels = *medoid_labels;
        const auto limit = static_cast<uint64_t>(std::max(0, param.scan_bucket_size));
        if (limit > 0) {
            using RouteKey = std::pair<float, BucketIdType>;
            auto* alloc = select_query_allocator(ctx.alloc, allocator_);
            Vector<RouteKey> storage(alloc);
            storage.reserve(limit);
            std::priority_queue<RouteKey, Vector<RouteKey>, std::less<>> best(std::less<>{},
                                                                              std::move(storage));
            const auto capacity = std::min<uint64_t>(request.distance_batch_size_, labels.size());
            Vector<float> scores(capacity, alloc);
            uint64_t first = 0;
            while (first < labels.size()) {
                const auto count = std::min<uint64_t>(capacity, labels.size() - first);
                request.distance_batch_func_(labels.data() + first, count, scores.data());
                if (ctx.stats != nullptr) {
                    ctx.stats->AddDistance(SearchStatistics::DistancePhase::ROUTING,
                                           DistanceEvaluationBackend::UNKNOWN,
                                           count);
                }
                for (uint64_t i = 0; i < count; ++i) {
                    CHECK_ARGUMENT(std::isfinite(scores[i]),
                                   "custom query distance callback must return finite scores");
                    RouteKey key{scores[i], static_cast<BucketIdType>(first + i)};
                    if (best.size() < limit) {
                        best.push(key);
                    } else if (key < best.top()) {
                        best.pop();
                        best.push(key);
                    }
                }
                first += count;
            }
            candidate_buckets.resize(best.size());
            for (auto& bucket : candidate_buckets) {
                bucket = best.top().second;
                best.pop();
            }
            std::reverse(candidate_buckets.begin(), candidate_buckets.end());
        }
    } else {
        candidate_buckets = partition_strategy_->ClassifyDatasForSearch(query_data, 1, param, &ctx);
    }
    if (reasoning_ctx != nullptr) {
        reasoning_ctx->RecordBucketSelection(candidate_buckets);  // [reasoning]
    }

    const int64_t requested_topk = request.topk_;
    if (buckets_per_data_ > 1) {
        CHECK_ARGUMENT(requested_topk <= std::numeric_limits<int64_t>::max() / buckets_per_data_,
                       "topk is too large for multi-bucket IVF search");
    }

    using Candidate = DistanceHeap::DistanceRecord;
    const auto topk = static_cast<uint64_t>(request.topk_);
    const auto batch_capacity = std::min<uint64_t>(request.distance_batch_size_,
                                                   std::max<uint64_t>(1, this->GetNumElements()));
    // Avoid blocking nested queries on the same pool or on unknown external pools.
    const auto worker_count =
        this->thread_pool_ == nullptr or this->thread_pool_->RequiresInlineExecution()
            ? int64_t{1}
            : param.parallel_search_thread_count;
    auto* profile = request.profile_.get();
    // Like the legacy worker heaps, these vectors use the index allocator. The
    // caller's request allocator is not required to service parallel allocations.
    auto* alloc = allocator_;
    SearchProfile::RankedStages* stages = nullptr;
    if (profile != nullptr) {
        profile->workers.resize(worker_count);
        profile->workers.front().ranked = true;
        stages = &profile->workers.front().stages;
    }

    // Both phases own their submitted tasks until all futures have been drained, even
    // on submission or callback failure. The filter phase also cancels further admission.
    auto run_workers = [&](auto& func, auto&& cancel) {
        if (worker_count == 1) {
            func(0);
            return;
        }
        // Move the exception out as a value. Otherwise the packaged task can still
        // own the exception while the caller handles it and the pool destroys the task.
        auto invoke = [&](int64_t worker) -> std::exception_ptr {
            try {
                func(worker);
                return nullptr;
            } catch (...) {
                return std::current_exception();
            }
        };
        std::vector<std::future<std::exception_ptr>> futures;
        futures.reserve(worker_count);
        std::exception_ptr error;
        try {
            for (int64_t worker = 0; worker < worker_count; ++worker) {
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(invoke, worker));
            }
        } catch (...) {
            error = std::current_exception();
            cancel();
        }
        for (auto& future : futures) {
            std::exception_ptr worker_error;
            try {
                worker_error = future.get();
            } catch (...) {
                worker_error = std::current_exception();
            }
            if (worker_error != nullptr) {
                if (error == nullptr) {
                    error = std::move(worker_error);
                }
                cancel();
            }
        }
        if (error != nullptr) {
            std::rethrow_exception(error);
        }
    };

    std::vector<Vector<Candidate>> runs;
    runs.reserve(worker_count);
    for (int64_t worker = 0; worker < worker_count; ++worker) {
        runs.emplace_back(alloc);
    }
    std::atomic<uint64_t> next_bucket{0};
    ProfileTimer scan_timer(profile == nullptr ? nullptr : &profile->wall.scan_ns);
    const auto scan_start = scan_timer.Start();
    auto score_worker = [&](int64_t worker_id) {
        auto* worker = profile == nullptr ? nullptr : &profile->workers[worker_id];
        ProfileWorkerGuard worker_guard(worker, scan_start);
        auto& run = runs[worker_id];
        const auto& executor = param.executors[worker_id];
        Vector<InnerIdType> ids(allocator_);
        Vector<int64_t> labels(allocator_);
        Vector<float> scores(batch_capacity, allocator_);
        ids.reserve(batch_capacity);
        labels.reserve(batch_capacity);
        auto submit_batch = [&]() {
            if (ids.empty()) {
                return;
            }
            {
                ProfileTimer timer(worker == nullptr ? nullptr : &worker->distance_callback_ns);
                if (worker != nullptr) {
                    ++worker->distance_batches;
                    worker->distance_candidates += ids.size();
                }
                request.distance_batch_func_(labels.data(), labels.size(), scores.data());
            }
            if (ctx.stats != nullptr) {
                ctx.stats->AddDistance(SearchStatistics::DistancePhase::APPROXIMATE,
                                       DistanceEvaluationBackend::UNKNOWN,
                                       ids.size());
            }
            for (uint64_t i = 0; i < ids.size(); ++i) {
                CHECK_ARGUMENT(std::isfinite(scores[i]),
                               "custom query distance callback must return finite scores");
                if (reasoning_ctx != nullptr) {
                    reasoning_ctx->RecordVisit(ids[i], scores[i], 0);
                }
                if (not request.threshold_.has_value() or scores[i] <= request.threshold_.value()) {
                    run.emplace_back(scores[i], ids[i]);
                }
            }
            ids.clear();
            labels.clear();
        };

        for (auto cursor = next_bucket.fetch_add(1); cursor < candidate_buckets.size();
             cursor = next_bucket.fetch_add(1)) {
            const auto bucket_id = candidate_buckets[cursor];
            if (bucket_id == INVALID_BUCKET_ID) {
                continue;
            }
            if (worker != nullptr) {
                ++worker->buckets;
            }
            Filter* attr_filter = nullptr;
            {
                ProfileTimer timer(worker == nullptr ? nullptr : &worker->attribute_exec_ns);
                executor->Clear();
                attr_filter = executor->Run(bucket_id);
            }
            const auto bucket_size = bucket_->GetBucketSize(bucket_id);
            const auto* bucket_ids = bucket_->GetInnerIds(bucket_id);
            for (InnerIdType offset = 0; offset < bucket_size; ++offset) {
                const auto inner_id = bucket_ids[offset];
                if (inner_id == std::numeric_limits<InnerIdType>::max()) {
                    continue;
                }
                const auto origin_id = inner_id / buckets_per_data_;
                if (attr_filter != nullptr and not attr_filter->CheckValid(offset)) {
                    if (worker != nullptr) {
                        ++worker->attr_rejected;
                    }
                    if (reasoning_ctx != nullptr) {
                        reasoning_ctx->RecordFilterReject(origin_id);
                    }
                    continue;
                }
                ids.push_back(origin_id);
                labels.push_back(label_table_->GetLabelById(origin_id));
                if (ids.size() == batch_capacity) {
                    submit_batch();
                }
            }
        }
        submit_batch();
        // Build in parallel before the scoring barrier. No filter can run
        // until every worker's best remaining score is known.
        std::make_heap(run.begin(), run.end(), std::greater<>());
    };
    {
        ProfileTimer timer(stages == nullptr ? nullptr : &stages->score_ns);
        run_workers(score_worker, []() {});
    }

    ProfileTimer merge_timer(stages == nullptr ? nullptr : &stages->merge_ns);
    using Head = std::pair<Candidate, uint64_t>;
    std::priority_queue<Head, Vector<Head>, std::greater<>> heads(std::greater<>{},
                                                                  Vector<Head>(alloc));
    for (uint64_t i = 0; i < runs.size(); ++i) {
        if (not runs[i].empty()) {
            heads.emplace(runs[i].front(), i);
            if (stages != nullptr) {
                stages->sort_candidates += runs[i].size();
            }
        }
    }
    merge_timer.Stop();

    auto result = DistanceHeap::MakeInstanceBySize<true, false>(allocator_, requested_topk);
    const auto& filter = param.is_inner_id_allowed;
    Vector<Candidate> candidates(alloc);
    std::optional<Candidate> last;
    // Submit only one team: a callback may bind a resource to its thread for
    // the entire query. Re-enqueuing on refill could exhaust those resources.
    uint64_t chunk = 4096;
    constexpr uint64_t stripe = 64;
    constexpr uint8_t turn = 4;
    uint64_t columns = 0;
    std::vector<std::atomic<uint8_t>> slots;
    std::optional<RankWindow> current;
    std::optional<ProfileTimer> filter_timer;
    auto refill = [&]() {
        filter_timer.reset();
        if (heads.empty() or result->Size() == topk) {
            return false;
        }
        ProfileTimer sort_timer(stages == nullptr ? nullptr : &stages->sort_ns);
        candidates.clear();
        while (not heads.empty() and candidates.size() < chunk) {
            const auto [item, i] = heads.top();
            heads.pop();
            // Stable (score, origin ID) keys keep replicas adjacent, including
            // rejected origins and replicas on opposite sides of a refill.
            if (not last.has_value() or item != *last) {
                candidates.push_back(item);
                last = item;
            }
            auto& run = runs[i];
            std::pop_heap(run.begin(), run.end(), std::greater<>());
            run.pop_back();
            if (not run.empty()) {
                heads.emplace(run.front(), i);
            }
        }
        sort_timer.Stop();
        if (candidates.empty()) {
            return false;
        }
        chunk *= 2;
        filter_timer.emplace(stages == nullptr ? nullptr : &stages->filter_ns);
        current.emplace(candidates.size(), worker_count);
        columns = (candidates.size() + stripe - 1) / stripe;
        slots = std::vector<std::atomic<uint8_t>>(columns * stripe);
        slots.front().store(turn);
        return true;
    };
    if (not refill()) {
        return result;
    }
    auto filter_batch = [&]() {
        auto& window = *current;
        // Each rank receives exactly two signals: its callback verdict and the
        // preceding commit. The second sender owns the commit. Acquire/release
        // hands off exclusive access to the result heap along this chain.
        constexpr uint8_t rejected = 1;
        constexpr uint8_t accepted = 2;
        // Stripe consecutive ranks across cache lines without padding each rank.
        // Each column stores up to 64 distinct ranks, never reusing a slot.
        auto state = [&](uint64_t rank) -> std::atomic<uint8_t>& {
            return slots[(rank % columns) * stripe + rank / columns];
        };
        for (;;) {
            auto rank = window.Claim();
            if (rank == candidates.size()) {
                return;
            }
            const auto id = candidates[rank].second;
            const bool valid = filter == nullptr or filter->CheckValid(id);
            if (not valid and reasoning_ctx != nullptr) {
                reasoning_ctx->RecordFilterReject(id);
            }
            uint8_t verdict = valid ? accepted : rejected;
            if (state(rank).fetch_or(verdict, std::memory_order_acq_rel) != turn) {
                continue;
            }
            do {
                if (verdict == accepted) {
                    result->Push(candidates[rank]);
                    if (result->Size() == topk) {
                        window.Stop();
                        return;
                    }
                }
                window.Advance(++rank);
                if (rank == candidates.size()) {
                    return;
                }
                verdict = state(rank).fetch_or(turn, std::memory_order_acq_rel);
            } while (verdict != 0);
        }
    };

    // Only workers actually accessing the batch count towards its lifetime.
    // Queued tasks may start late or not until the search is already done.
    std::mutex mutex;
    std::condition_variable changed;
    uint64_t generation = 0;
    int64_t active = 0;
    bool done = false;
    auto cancel = [&]() {
        std::lock_guard<std::mutex> guard(mutex);
        done = true;
        if (current) {
            current->Stop();
        }
        changed.notify_all();
    };
    auto filter_worker = [&](int64_t) {
        try {
            std::unique_lock<std::mutex> lock(mutex);
            while (not done) {
                ++active;
                lock.unlock();
                filter_batch();
                lock.lock();
                if (--active == 0) {
                    if (not done) {
                        done = true;  // Keep late arrivals out if refill throws.
                        done = not refill();
                    }
                    ++generation;
                    changed.notify_all();
                } else {
                    const auto observed = generation;
                    changed.wait(lock, [&]() { return done or generation != observed; });
                }
            }
        } catch (...) {
            cancel();
            throw;
        }
    };
    run_workers(filter_worker, cancel);
    return result;
}

}  // namespace vsag
