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
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <future>
#include <limits>
#include <mutex>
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
#include "ivf_nearest_partition.h"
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
    } else if (const auto* nearest =
                   dynamic_cast<const IVFNearestPartition*>(partition_strategy_.get());
               nearest != nullptr && not nearest->GetMedoidLabels().empty()) {
        const auto& labels = nearest->GetMedoidLabels();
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
        std::vector<std::future<void>> futures;
        futures.reserve(worker_count);
        std::exception_ptr error;
        try {
            for (int64_t worker = 0; worker < worker_count; ++worker) {
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(func, worker));
            }
        } catch (...) {
            error = std::current_exception();
            cancel();
        }
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (error == nullptr) {
                    error = std::current_exception();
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
    };
    {
        ProfileTimer timer(stages == nullptr ? nullptr : &stages->score_ns);
        run_workers(score_worker, []() {});
    }

    // Global lower-is-better order, with origin ID as the tie-break. Stable scores
    // guarantee that replicated entries of the same origin ID sort adjacently.
    // Deduplicate before admission, including rejected origins.
    ProfileTimer merge_timer(stages == nullptr ? nullptr : &stages->merge_ns);
    uint64_t count = 0;
    for (const auto& run : runs) {
        count += run.size();
    }
    Vector<Candidate> candidates(alloc);
    if (runs.size() == 1) {
        candidates.swap(runs.front());
    } else {
        candidates.reserve(count);
        for (auto& run : runs) {
            candidates.insert(candidates.end(), run.begin(), run.end());
            Vector<Candidate>(alloc).swap(run);
        }
    }
    merge_timer.Stop();
    if (stages != nullptr) {
        stages->sort_candidates = candidates.size();
    }
    {
        ProfileTimer timer(stages == nullptr ? nullptr : &stages->sort_ns);
        std::sort(candidates.begin(), candidates.end());
    }
    {
        ProfileTimer timer(stages == nullptr ? nullptr : &stages->dedup_ns);
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    }

    auto result = DistanceHeap::MakeInstanceBySize<true, false>(allocator_, requested_topk);
    if (candidates.empty()) {
        return result;
    }

    const auto& filter = param.is_inner_id_allowed;
    // One reusable task per worker, one rank window of width P. Completion alone
    // cannot open the window: its head must be committed first. Thus at most P-1
    // ranks past the Kth accepted candidate can have been admitted.
    constexpr uint8_t pending = 0;
    constexpr uint8_t rejected = 1;
    constexpr uint8_t accepted = 2;
    const auto window = static_cast<uint64_t>(worker_count);
    std::vector<uint8_t> slots(window, pending);
    uint64_t next_claim = 0;
    uint64_t next_commit = 0;
    bool stopped = false;
    std::mutex mutex;
    std::condition_variable ready;
    auto cancel = [&]() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopped = true;
        }
        ready.notify_all();
    };
    auto filter_worker = [&](int64_t) {
        try {
            for (;;) {
                uint64_t rank;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    if (not stopped and next_claim < candidates.size() and
                        next_claim - next_commit == window) {
                        ready.wait(lock, [&]() {
                            return stopped or next_claim == candidates.size() or
                                   next_claim - next_commit < window;
                        });
                    }
                    if (stopped or next_claim == candidates.size()) {
                        return;
                    }
                    rank = next_claim++;
                }
                const auto& [score, id] = candidates[rank];
                const bool valid = filter == nullptr or filter->CheckValid(id);
                if (not valid and reasoning_ctx != nullptr) {
                    reasoning_ctx->RecordFilterReject(id);
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (stopped) {
                        return;
                    }
                    slots[rank % window] = valid ? accepted : rejected;
                    while (next_commit < next_claim and slots[next_commit % window] != pending) {
                        auto& slot = slots[next_commit % window];
                        const auto& candidate = candidates[next_commit++];
                        if (slot == accepted) {
                            result->Push(candidate);
                        }
                        slot = pending;
                        if (result->Size() == topk) {
                            stopped = true;
                            break;
                        }
                    }
                }
                ready.notify_all();
            }
        } catch (...) {
            cancel();
            throw;
        }
    };
    // Ranked admission never evicts a heap entry. Unadmitted candidates are
    // visited, but are not reported as evicted or filter-rejected.
    ProfileTimer filter_timer(stages == nullptr ? nullptr : &stages->filter_ns);
    run_workers(filter_worker, cancel);
    return result;
}

}  // namespace vsag
