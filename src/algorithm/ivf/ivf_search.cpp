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

#include <fmt/format.h>

#if defined(__linux__)
#include <ctime>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "attr/argparse.h"
#include "attr/executor/executor.h"
#include "datacell/rabitq_split_bucket_datacell.h"
#include "dataset_impl.h"
#include "gpu/cuda_backend.h"
#include "impl/heap/standard_heap.h"
#include "impl/inner_search_param.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/reorder/bucket_reorder.h"
#include "impl/reorder/flatten_reorder.h"
#include "inner_string_params.h"
#include "ivf.h"  // IWYU pragma: keep
#include "ivf_input.h"
#include "query_context.h"
#include "simd/normalize.h"
#include "utils/search_threshold.h"
#include "utils/util_functions.h"

namespace vsag {

static constexpr BucketIdType INVALID_BUCKET_ID = static_cast<BucketIdType>(-1);

namespace {
using ProfileClock = std::chrono::steady_clock;

template <typename FutureContainer>
void
drain_submitted_futures(FutureContainer& futures, std::exception_ptr error) {
    for (auto& future : futures) {
        if (not future.valid()) {
            continue;
        }
        try {
            future.get();
        } catch (...) {
            if (error == nullptr) {
                error = std::current_exception();
            }
        }
    }
    if (error != nullptr) {
        std::rethrow_exception(error);
    }
}

struct BatchAllocationGuard {
    Allocator* alloc{nullptr};
    int64_t* ids{nullptr};
    float* distances{nullptr};

    BatchAllocationGuard(Allocator* allocator, int64_t* id_buf, float* dist_buf) noexcept
        : alloc(allocator), ids(id_buf), distances(dist_buf) {
    }
    BatchAllocationGuard(const BatchAllocationGuard&) = delete;
    BatchAllocationGuard&
    operator=(const BatchAllocationGuard&) = delete;

    void
    Release() noexcept {
        ids = nullptr;
        distances = nullptr;
    }

    ~BatchAllocationGuard() noexcept {
        if (alloc != nullptr) {
            if (ids != nullptr) {
                alloc->Deallocate(ids);
            }
            if (distances != nullptr) {
                alloc->Deallocate(distances);
            }
        }
    }
};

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

struct ProfileRequestGuard {
    SearchProfile* profile;
    ProfileTimer total;

    explicit ProfileRequestGuard(SearchProfile* profile)
        : profile(profile), total(profile == nullptr ? nullptr : &profile->wall.total_ns) {
    }

    ~ProfileRequestGuard() {
        total.Stop();
        if (profile != nullptr) {
            profile->Finish();
        }
    }
};
}  // namespace

DatasetPtr
IVF::KnnSearch(const DatasetPtr& query,
               int64_t k,
               const std::string& parameters,
               const FilterPtr& filter) const {
    SearchRequest req;
    req.mode_ = SearchMode::KNN_SEARCH;
    req.query_ = query;
    req.topk_ = k;
    req.params_str_ = parameters;
    req.threshold_ = ParseSearchThreshold(parameters);
    if (filter != nullptr) {
        req.enable_filter_ = true;
        req.filter_ = filter;
    }
    return this->SearchWithRequest(req);
}

DatasetPtr
IVF::RangeSearch(const DatasetPtr& query,
                 float radius,
                 const std::string& parameters,
                 const FilterPtr& filter,
                 int64_t limited_size) const {
    SearchRequest req;
    req.mode_ = SearchMode::RANGE_SEARCH;
    req.query_ = query;
    req.radius_ = radius;
    req.limited_size_ = limited_size;
    req.params_str_ = parameters;
    if (filter != nullptr) {
        req.enable_filter_ = true;
        req.filter_ = filter;
    }
    return this->SearchWithRequest(req);
}

InnerSearchParam
IVF::create_search_param(const std::string& parameters, const FilterPtr& filter) const {
    InnerSearchParam param;
    param.is_inner_id_allowed = this->create_search_filter(filter);
    auto search_param = IVFSearchParameters::FromJson(parameters);
    if (search_param.disable_bucket_scan) {
        param.scan_bucket_size = static_cast<BucketIdType>(search_param.scan_buckets_count);
    } else {
        param.scan_bucket_size = std::min(
            static_cast<BucketIdType>(search_param.scan_buckets_count), bucket_->bucket_count_);
    }
    param.disable_bucket_scan = search_param.disable_bucket_scan;
    param.factor = search_param.topk_factor;
    param.enable_reorder = search_param.enable_reorder;
    param.first_order_scan_ratio = search_param.first_order_scan_ratio;
    param.parallel_search_thread_count = search_param.parallel_search_thread_count;
    param.ef = static_cast<uint64_t>(search_param.ef_search);
    param.enable_gpu_search = search_param.enable_gpu_search;
    param.gpu_min_batch = search_param.gpu_min_batch;
    if (search_param.enable_time_record) {
        param.time_cost = std::make_shared<Timer>();
        param.time_cost->SetThreshold(search_param.timeout_ms);
    }
    return param;
}

DatasetPtr
IVF::route_buckets_only(const DatasetPtr& query,
                        const InnerSearchParam& param,
                        QueryContext& ctx,
                        DataTypes query_type) const {
    const auto num_queries = query->GetNumElements();
    const IVFInput input(query, query_type);
    const auto buckets_per_query = param.scan_bucket_size;
    Vector<BucketIdType> candidate_buckets(num_queries * buckets_per_query, allocator_);
    Vector<float> route_buffer(allocator_);
    if (query_type == DataTypes::DATA_TYPE_FLOAT) {
        candidate_buckets = partition_strategy_->ClassifyDatasForSearch(
            query->GetFloat32Vectors(), num_queries, param, &ctx);
    } else {
        // Typed queries are decoded in a bounded block and classified in one call, the
        // same shape IVF::add uses. The decode scratch is contiguous for the block rather
        // than resized per query, and the classification entry point that runs a loop per
        // row is entered once per block instead of once per query.
        constexpr int64_t route_block_queries = 256;
        for (int64_t first = 0; first < num_queries; first += route_block_queries) {
            const auto count = std::min(route_block_queries, num_queries - first);
            auto assigned = partition_strategy_->ClassifyDatasForSearch(
                input.Rows(first, count, route_buffer), count, param, &ctx);
            std::copy(assigned.begin(),
                      assigned.end(),
                      candidate_buckets.begin() + first * buckets_per_query);
        }
    }

    auto result = Dataset::Make();
    if (num_queries == 0 || buckets_per_query == 0) {
        return result->NumElements(0)->Dim(0);
    }

    auto* alloc = (ctx.alloc != nullptr) ? ctx.alloc : allocator_;
    const auto total_slots = num_queries * buckets_per_query;
    auto* ids = static_cast<int64_t*>(alloc->Allocate(sizeof(int64_t) * total_slots));
    auto* distances = static_cast<float*>(alloc->Allocate(sizeof(float) * total_slots));
    const auto dim = partition_strategy_->dim_;
    const auto metric = partition_strategy_->metric_type_;

    Vector<float> centroid(dim, allocator_);
    Vector<float> norm_query(dim, allocator_);
    Vector<float> norm_centroid(dim, allocator_);
    for (int64_t q = 0; q < num_queries; ++q) {
        const auto* query_vec = input.Rows(q, 1, route_buffer);
        if (metric == MetricType::METRIC_TYPE_COSINE) {
            Normalize(query_vec, norm_query.data(), dim);
        }
        for (int64_t b = 0; b < buckets_per_query; ++b) {
            const auto idx = q * buckets_per_query + b;
            const auto bucket_id = candidate_buckets[idx];
            if (bucket_id == INVALID_BUCKET_ID) {
                ids[idx] = -1;
                distances[idx] = std::numeric_limits<float>::infinity();
                continue;
            }
            partition_strategy_->GetCentroid(bucket_id, centroid);
            float dist = 0.0F;
            if (metric == MetricType::METRIC_TYPE_L2SQR) {
                for (int64_t d = 0; d < dim; ++d) {
                    auto diff = query_vec[d] - centroid[d];
                    dist += diff * diff;
                }
            } else if (metric == MetricType::METRIC_TYPE_COSINE) {
                Normalize(centroid.data(), norm_centroid.data(), dim);
                for (int64_t d = 0; d < dim; ++d) {
                    dist += norm_query[d] * norm_centroid[d];
                }
                dist = 1.0F - dist;
            } else {
                for (int64_t d = 0; d < dim; ++d) {
                    dist += query_vec[d] * centroid[d];
                }
                dist = 1.0F - dist;
            }
            ids[idx] = static_cast<int64_t>(bucket_id);
            distances[idx] = dist;
            if (ctx.stats != nullptr) {
                ctx.stats->AddDistance(SearchStatistics::DistancePhase::ROUTING,
                                       DistanceEvaluationBackend::FP32);
            }
        }
    }

    return result->NumElements(num_queries)
        ->Dim(buckets_per_query)
        ->Ids(ids)
        ->Distances(distances)
        ->Owner(true, alloc);
}

DatasetPtr
IVF::reorder(int64_t topk,
             DistHeapPtr& input,
             const float* query,
             const InnerSearchParam& param,
             QueryContext& ctx,
             ReasoningContext* reasoning_ctx,
             const std::optional<float>& distance_threshold,
             const ComputerInterfacePtr& bucket_computer) const {
    auto reorder_heap = reorder_->Reorder(
        input, query, topk, ctx, nullptr, nullptr, distance_threshold, bucket_computer);
    auto dataset_results = this->pack_knn_result(reorder_heap, ctx.alloc);

    return dataset_results;
}

template <InnerSearchMode mode>
DistHeapPtr
IVF::search(const DatasetPtr& query,
            const InnerSearchParam& param,
            QueryContext& ctx,
            ReasoningContext* reasoning_ctx,
            ComputerInterfacePtr* bucket_computer) const {
    const auto* query_data = query->GetFloat32Vectors();
    Vector<BucketIdType> candidate_buckets(allocator_);
    if (not param.bucket_ids.empty()) {
        candidate_buckets.reserve(param.bucket_ids.size());
        for (auto id : param.bucket_ids) {
            candidate_buckets.push_back(static_cast<BucketIdType>(id));
        }
    } else {
        candidate_buckets = partition_strategy_->ClassifyDatasForSearch(query_data, 1, param, &ctx);
    }
    if (reasoning_ctx != nullptr) {
        reasoning_ctx->RecordBucketSelection(candidate_buckets);  // [reasoning]
    }
    auto computer = bucket_->FactoryComputerForBuckets(
        query_data, candidate_buckets.data(), candidate_buckets.size());
    if (bucket_computer != nullptr) {
        *bucket_computer = computer;
    }

    int64_t topk = param.topk;
    if constexpr (mode == RANGE_SEARCH) {
        topk = param.range_search_limit_size;
        if (topk < 0) {
            topk = this->GetNumElements();
        }
    }
    // Scale topk to ensure sufficient candidates after deduplication when buckets_per_data_ > 1
    int64_t origin_topk = topk;
    if (buckets_per_data_ > 1) {
        if (topk <= std::numeric_limits<int64_t>::max() / buckets_per_data_) {
            topk *= buckets_per_data_;
        } else {
            topk = std::numeric_limits<int64_t>::max();
        }
    }

    DistHeapPtr search_result = nullptr;

    auto bucket_count = candidate_buckets.size();
    auto search_thread_count = param.parallel_search_thread_count;
    if (this->thread_pool_ == nullptr or this->thread_pool_->IsCurrentThread()) {
        search_thread_count = 1;
    }
    std::vector<DistHeapPtr> heaps(search_thread_count);
    std::atomic<uint64_t> cur_bucket_num(0);
    const bool collect_candidate_filter_inner_products =
        mode == KNN_SEARCH and use_reorder_ and param.enable_reorder and
        bucket_->SupportSplitCodeStorage() and buckets_per_data_ == 1;
    auto search_func = [&](int64_t thread_id) -> void {
        if (collect_candidate_filter_inner_products) {
            heaps[thread_id] =
                DistanceHeap::MakeInstanceBySizeWithAuxiliary<true, false>(this->allocator_, topk);
        } else {
            heaps[thread_id] =
                DistanceHeap::MakeInstanceBySize<true, false>(this->allocator_, topk);
        }
        auto& heap = heaps[thread_id];
        Vector<float> dist(allocator_);
        Vector<InnerIdType> scanned_inner_ids(allocator_);
        uint64_t i = cur_bucket_num.fetch_add(1);
        for (; i < bucket_count; i = cur_bucket_num.fetch_add(1)) {
            if (param.time_cost != nullptr and param.time_cost->CheckOvertime() and
                ctx.stats != nullptr) {
                ctx.stats->is_timeout.store(true, std::memory_order_relaxed);
                break;
            }
            auto bucket_id = candidate_buckets[i];
            if (bucket_id == INVALID_BUCKET_ID) {
                break;
            }
            bucket_searcher_->Search(bucket_id,
                                     bucket_,
                                     computer,
                                     param,
                                     thread_id,
                                     topk,
                                     buckets_per_data_,
                                     heap,
                                     dist,
                                     scanned_inner_ids,
                                     reasoning_ctx);
        }
    };
    std::vector<std::future<void>> futures;
    if (this->thread_pool_ != nullptr and search_thread_count > 1) {
        futures.reserve(search_thread_count);
        std::exception_ptr submit_error;
        try {
            for (int64_t thread_id = 0; thread_id < search_thread_count; ++thread_id) {
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(search_func, thread_id));
            }
        } catch (...) {
            submit_error = std::current_exception();
        }
        drain_submitted_futures(futures, submit_error);
        if (collect_candidate_filter_inner_products) {
            search_result =
                DistanceHeap::MakeInstanceBySizeWithAuxiliary<true, true>(this->allocator_, topk);
        } else {
            search_result = DistanceHeap::MakeInstanceBySize<true, true>(this->allocator_, topk);
        }
        for (auto& heap : heaps) {
            const auto size = heap->Size();
            const auto* auxiliary_data = heap->GetDataWithAuxiliary();
            const auto* data = auxiliary_data == nullptr ? heap->GetData() : nullptr;
            for (uint64_t i = 0; i < size; ++i) {
                const auto& record = auxiliary_data == nullptr ? data[i] : auxiliary_data[i].record;
                if (reasoning_ctx != nullptr and
                    search_result->Size() >= static_cast<uint64_t>(topk) and
                    record.first < search_result->Top().first) {
                    reasoning_ctx->RecordEviction(search_result->Top().second / buckets_per_data_,
                                                  1);
                }
                if (auxiliary_data == nullptr) {
                    search_result->Push(record);
                } else {
                    search_result->PushWithAuxiliary(record.first,
                                                     record.second,
                                                     auxiliary_data[i].auxiliary,
                                                     auxiliary_data[i].source_bucket_id,
                                                     auxiliary_data[i].source_offset_id,
                                                     auxiliary_data[i].source_version);
                }
            }
        }
    } else {
        search_func(0);
        search_result = heaps[0];
    }

    // Deduplicate ids when buckets_per_data_ > 1
    if (buckets_per_data_ > 1) {
        std::unordered_map<InnerIdType, float> id_to_min_dist;
        while (!search_result->Empty()) {
            const auto& [dist_val, id] = search_result->Top();
            auto origin_id = id / buckets_per_data_;
            // Keep the smallest distance for each id
            if (id_to_min_dist.find(origin_id) == id_to_min_dist.end() ||
                dist_val < id_to_min_dist[origin_id]) {
                id_to_min_dist[origin_id] = dist_val;
            }
            search_result->Pop();
        }

        auto cur_heap_top2 = std::numeric_limits<float>::max();
        for (const auto& [origin_id, dist_val] : id_to_min_dist) {
            if (dist_val < cur_heap_top2) {
                search_result->Push(dist_val, origin_id);
            }
            if (search_result->Size() > origin_topk) {
                search_result->Pop();
            }
            if (not search_result->Empty() and search_result->Size() == origin_topk) {
                cur_heap_top2 = search_result->Top().first;
            }
        }
    }

    return search_result;
}

DistHeapPtr
IVF::search_with_custom_distance(const DatasetPtr& query,
                                 const SearchRequest& request,
                                 const InnerSearchParam& param,
                                 QueryContext& ctx,
                                 ReasoningContext* reasoning_ctx) const {
    auto* profile = request.profile_.get();
    const auto* query_data = query->GetFloat32Vectors();
    auto is_timed_out = [&]() {
        if (param.time_cost == nullptr or not param.time_cost->CheckOvertime()) {
            return false;
        }
        if (ctx.stats != nullptr) {
            ctx.stats->is_timeout.store(true, std::memory_order_relaxed);
        }
        return true;
    };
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
            while (first < labels.size() && not is_timed_out()) {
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
            if (first == labels.size() && not is_timed_out()) {
                candidate_buckets.resize(best.size());
                for (auto& bucket : candidate_buckets) {
                    bucket = best.top().second;
                    best.pop();
                }
                std::reverse(candidate_buckets.begin(), candidate_buckets.end());
            }
        }
    } else {
        candidate_buckets = partition_strategy_->ClassifyDatasForSearch(query_data, 1, param, &ctx);
    }
    if (reasoning_ctx != nullptr) {
        reasoning_ctx->RecordBucketSelection(candidate_buckets);  // [reasoning]
    }

    int64_t topk = request.topk_;
    const int64_t origin_topk = topk;
    if (buckets_per_data_ > 1) {
        CHECK_ARGUMENT(topk <= std::numeric_limits<int64_t>::max() / buckets_per_data_,
                       "topk is too large for multi-bucket IVF search");
        topk *= buckets_per_data_;
    }

    const auto& filter = param.is_inner_id_allowed;
    const auto topk_u = static_cast<uint64_t>(topk);
    const uint64_t batch_capacity = std::min<uint64_t>(
        request.distance_batch_size_, std::max<uint64_t>(1, this->GetNumElements()));
    const auto search_thread_count =
        (this->thread_pool_ == nullptr or this->thread_pool_->IsCurrentThread())
            ? int64_t{1}
            : param.parallel_search_thread_count;
    std::vector<DistHeapPtr> heaps(search_thread_count);
    std::atomic<uint64_t> cur_bucket_num{0};
    if (profile != nullptr) {
        profile->workers.resize(search_thread_count);
    }
    ProfileTimer scan_timer(profile == nullptr ? nullptr : &profile->wall.scan_ns);
    const auto scan_start = scan_timer.Start();
    auto search_func = [&](int64_t thread_id) {
        auto* worker = profile == nullptr ? nullptr : &profile->workers[thread_id];
        ProfileWorkerGuard worker_guard(worker, scan_start);
        auto& search_result = heaps[thread_id];
        search_result = DistanceHeap::MakeInstanceBySize<true, false>(this->allocator_, topk);
        auto cur_heap_top = std::numeric_limits<float>::max();
        Filter* attr_filter = nullptr;
        Vector<InnerIdType> candidate_ids(this->allocator_);
        Vector<int64_t> candidate_labels(this->allocator_);
        Vector<float> scores(this->allocator_);
        candidate_ids.reserve(batch_capacity);
        candidate_labels.reserve(batch_capacity);
        scores.resize(batch_capacity);
        auto submit_batch = [&]() {
            if (candidate_ids.empty()) {
                return true;
            }
            if (is_timed_out()) {
                return false;
            }
            {
                ProfileTimer timer(worker == nullptr ? nullptr : &worker->distance_callback_ns);
                if (worker != nullptr) {
                    ++worker->distance_batches;
                    worker->distance_candidates += candidate_ids.size();
                }
                request.distance_batch_func_(
                    candidate_labels.data(), candidate_labels.size(), scores.data());
            }
            if (ctx.stats != nullptr) {
                ctx.stats->AddDistance(SearchStatistics::DistancePhase::APPROXIMATE,
                                       DistanceEvaluationBackend::UNKNOWN,
                                       candidate_ids.size());
            }
            for (uint64_t i = 0; i < candidate_ids.size(); ++i) {
                CHECK_ARGUMENT(std::isfinite(scores[i]),
                               "custom query distance callback must return finite scores");
                const auto origin_id = candidate_ids[i] / buckets_per_data_;
                // Scored candidates were visited even when the heap gate skips the filter.
                if (reasoning_ctx != nullptr) {
                    reasoning_ctx->RecordVisit(origin_id, scores[i], 0);
                }
                if (search_result->Size() == topk_u and scores[i] >= cur_heap_top) {
                    continue;
                }
                if (filter != nullptr and not filter->CheckValid(origin_id)) {
                    if (reasoning_ctx != nullptr) {
                        reasoning_ctx->RecordFilterReject(origin_id);  // [reasoning]
                    }
                    continue;
                }
                search_result->Push(scores[i], candidate_ids[i]);
                while (search_result->Size() > static_cast<uint64_t>(topk)) {
                    if (reasoning_ctx != nullptr) {
                        reasoning_ctx->RecordEviction(
                            search_result->Top().second / buckets_per_data_, 0);
                    }
                    search_result->Pop();
                }
                if (search_result->Size() == topk_u) {
                    cur_heap_top = search_result->Top().first;
                }
            }
            candidate_ids.clear();
            candidate_labels.clear();
            return true;
        };

        bool timed_out = false;
        for (auto cursor = cur_bucket_num.fetch_add(1); cursor < candidate_buckets.size();
             cursor = cur_bucket_num.fetch_add(1)) {
            const auto bucket_id = candidate_buckets[cursor];
            if (is_timed_out()) {
                timed_out = true;
                break;
            }
            if (bucket_id == INVALID_BUCKET_ID) {
                continue;
            }
            if (worker != nullptr) {
                ++worker->buckets;
            }
            if (not param.executors.empty()) {
                ProfileTimer timer(worker == nullptr ? nullptr : &worker->attribute_exec_ns);
                param.executors[thread_id]->Clear();
                attr_filter = param.executors[thread_id]->Run(bucket_id);
            }
            const auto bucket_size = bucket_->GetBucketSize(bucket_id);
            const auto* ids = bucket_->GetInnerIds(bucket_id);
            for (InnerIdType offset = 0; offset < bucket_size; ++offset) {
                const auto inner_id = ids[offset];
                if (inner_id == std::numeric_limits<InnerIdType>::max()) {
                    continue;
                }
                const auto origin_id = inner_id / buckets_per_data_;
                if (attr_filter != nullptr and not attr_filter->CheckValid(offset)) {
                    if (worker != nullptr) {
                        ++worker->attr_rejected;
                    }
                    if (reasoning_ctx != nullptr) {
                        reasoning_ctx->RecordFilterReject(origin_id);  // [reasoning]
                    }
                    continue;
                }
                candidate_ids.push_back(inner_id);
                candidate_labels.push_back(label_table_->GetLabelById(origin_id));
                if (candidate_ids.size() == batch_capacity and not submit_batch()) {
                    timed_out = true;
                    break;
                }
            }
            if (timed_out) {
                break;
            }
        }
        if (not timed_out) {
            submit_batch();
        }
    };

    if (search_thread_count == 1) {
        search_func(0);
    } else {
        std::vector<std::future<void>> futures;
        // Reserve before submitting: no allocation may lose a live task's future.
        futures.reserve(search_thread_count);
        std::exception_ptr error;
        try {
            for (int64_t thread_id = 0; thread_id < search_thread_count; ++thread_id) {
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(search_func, thread_id));
            }
        } catch (...) {
            error = std::current_exception();
        }
        // Every submitted task captures this scope. Drain all of them before unwinding,
        // including when submission or another worker has already failed.
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (error == nullptr) {
                    error = std::current_exception();
                }
            }
        }
        if (error != nullptr) {
            std::rethrow_exception(error);
        }
    }
    scan_timer.Stop();
    auto search_result = heaps[0];
    for (int64_t thread_id = 1; thread_id < search_thread_count; ++thread_id) {
        const auto& heap = heaps[thread_id];
        const auto* data = heap->GetData();
        for (uint64_t i = 0; i < heap->Size(); ++i) {
            search_result->Push(data[i]);
            if (search_result->Size() > topk_u) {
                if (reasoning_ctx != nullptr) {
                    reasoning_ctx->RecordEviction(search_result->Top().second / buckets_per_data_,
                                                  1);
                }
                search_result->Pop();
            }
        }
    }

    if (buckets_per_data_ == 1) {
        return search_result;
    }

    std::unordered_map<InnerIdType, float> id_to_min_score;
    while (not search_result->Empty()) {
        const auto& [score, inner_id] = search_result->Top();
        const auto origin_id = inner_id / buckets_per_data_;
        auto iter = id_to_min_score.find(origin_id);
        if (iter == id_to_min_score.end() or score < iter->second) {
            id_to_min_score[origin_id] = score;
        }
        search_result->Pop();
    }

    for (const auto& [origin_id, score] : id_to_min_score) {
        search_result->Push(score, origin_id);
        if (search_result->Size() > static_cast<uint64_t>(origin_topk)) {
            search_result->Pop();
        }
    }
    return search_result;
}

DatasetPtr
IVF::SearchWithRequest(const SearchRequest& request) const {
    auto* profile = request.profile_.get();
    if (profile != nullptr) {
        CHECK_ARGUMENT(profile->Begin(),
                       "a SearchProfile cannot be shared by simultaneous requests");
    }
    ProfileRequestGuard profile_guard(profile);
    auto execute = [&]() -> DatasetPtr {
        if (common_param_.data_type_ == DataTypes::DATA_TYPE_FLOAT or request.query_ == nullptr or
            request.query_->GetNumElements() != 1) {
            return search_float_request(request, common_param_.data_type_);
        }
        CHECK_ARGUMENT(request.query_->GetDim() == dim_,
                       "query dimension must match index dimension");
        const IVFInput input(request.query_, common_param_.data_type_);
        Vector<float> row(select_query_allocator(request.search_allocator_, allocator_));
        auto float_request = request;
        float_request.query_ = Dataset::Make()
                                   ->NumElements(1)
                                   ->Dim(request.query_->GetDim())
                                   ->Float32Vectors(input.Rows(0, 1, row))
                                   ->Owner(false);
        return search_float_request(float_request, DataTypes::DATA_TYPE_FLOAT);
    };
    auto result = execute();
    if (profile != nullptr) {
        profile->complete = true;
    }
    return result;
}

DatasetPtr
IVF::search_float_request(const SearchRequest& request, DataTypes query_type) const {
    SearchStatistics stats;
    auto result = this->search_with_request(request, stats, query_type);
    // Only the public boundary serializes statistics, including all early-return paths.
    result->Statistics(stats.Dump());
    return result;
}

DatasetPtr
IVF::search_with_request(const SearchRequest& request,
                         SearchStatistics& stats,
                         DataTypes query_type) const {
    auto* profile = request.profile_.get();
    if (profile != nullptr) {
        CHECK_ARGUMENT(request.distance_batch_func_ != nullptr,
                       "IVF profiling only supports single-query custom-distance KNN search");
        CHECK_ARGUMENT(not request.enable_iterator_search_,
                       "IVF profiling does not support iterator search");
    }
    ValidateSearchThreshold(request.threshold_);
    QueryContext ctx{.alloc = request.search_allocator_, .stats = &stats};

    bool is_range = (request.mode_ == SearchMode::RANGE_SEARCH);

    const auto filter = request.enable_filter_ ? request.filter_ : nullptr;
    auto param = this->create_search_param(request.params_str_, filter);
    const bool use_custom_distance = request.distance_batch_func_ != nullptr;
    if (use_custom_distance) {
        CHECK_ARGUMENT(request.distance_batch_size_ > 0,
                       "custom query distance batch size must be greater than 0");
        CHECK_ARGUMENT(not is_range, "IVF custom query distance only supports KNN search");
        CHECK_ARGUMENT(not param.disable_bucket_scan,
                       "IVF custom query distance does not support disable_bucket_scan");
        CHECK_ARGUMENT(request.topk_ > 0, "topk must be greater than 0");
        param.enable_reorder = false;
    }
    param.query_context = &ctx;

    if (not request.bucket_ids_.empty()) {
        auto query_check = request.query_;
        CHECK_ARGUMENT(query_check != nullptr, "query dataset cannot be null");
        CHECK_ARGUMENT(request.bucket_ids_.size() == query_check->GetNumElements(),
                       fmt::format("bucket_ids_ size must match the number of query vectors; "
                                   "got {} bucket lists for {} queries",
                                   request.bucket_ids_.size(),
                                   query_check->GetNumElements()));
        const IVFInput checked_input(query_check, query_type);
        CHECK_ARGUMENT(query_check->GetDim() == this->dim_,
                       "query dimension must match index dimension");
        CHECK_ARGUMENT(not param.disable_bucket_scan,
                       "bucket_ids_ is incompatible with disable_bucket_scan mode");
        for (uint64_t query_idx = 0; query_idx < request.bucket_ids_.size(); ++query_idx) {
            const auto& ids = request.bucket_ids_[query_idx];
            CHECK_ARGUMENT(not ids.empty(),
                           fmt::format("bucket_ids_[{}] must not be empty; "
                                       "use empty outer vector for default routing",
                                       query_idx));
            std::set<int64_t> seen_ids;
            for (auto id : ids) {
                CHECK_ARGUMENT(
                    id >= 0,
                    fmt::format(
                        "bucket_id {} out of range [0, {})", id, this->bucket_->bucket_count_));
                CHECK_ARGUMENT(
                    id < static_cast<int64_t>(this->bucket_->bucket_count_),
                    fmt::format(
                        "bucket_id {} out of range [0, {})", id, this->bucket_->bucket_count_));
                CHECK_ARGUMENT(seen_ids.insert(id).second,
                               fmt::format("duplicate bucket_id {}", id));
            }
        }
        if (query_check->GetNumElements() == 1) {
            param.bucket_ids.assign(request.bucket_ids_[0].begin(), request.bucket_ids_[0].end());
        }
    }

    auto query = request.query_;
    if (use_custom_distance) {
        CHECK_ARGUMENT(query != nullptr, "query dataset cannot be null");
        CHECK_ARGUMENT(query->GetNumElements() == 1,
                       "IVF custom search requires exactly one query");
        CHECK_ARGUMENT(query->GetFloat32Vectors() != nullptr,
                       "query float32 vectors cannot be null");
        CHECK_ARGUMENT(query->GetDim() == this->dim_, "query dimension must match index dimension");
    }
    if (param.disable_bucket_scan) {
        CHECK_ARGUMENT(query != nullptr, "query dataset cannot be null");
        CHECK_ARGUMENT(query->GetNumElements() >= 1,
                       "disable bucket scan requires at least one query");
        const IVFInput route_input(query, query_type);
        CHECK_ARGUMENT(query->GetDim() == this->dim_, "query dimension must match index dimension");
        CHECK_ARGUMENT(not request.threshold_.has_value(),
                       "threshold filtering is not supported with disable_bucket_scan");
        auto result = this->route_buckets_only(query, param, ctx, query_type);

        return result;
    }

    if (query != nullptr && query->GetNumElements() > 1) {
        CHECK_ARGUMENT(not is_range, "IVF batch search only supports KNN search");
        CHECK_ARGUMENT(not use_custom_distance,
                       "IVF batch search does not support custom query distance");
        CHECK_ARGUMENT(request.expected_labels_.empty(),
                       "IVF batch search does not support expected labels");
        CHECK_ARGUMENT(request.topk_ > 0, "topk must be greater than 0");
        CHECK_ARGUMENT(query->GetDim() == this->dim_, "query dimension must match index dimension");
        const IVFInput batch_input(query, query_type);

        const auto num_queries = query->GetNumElements();
        const auto total_slots = num_queries * request.topk_;
        auto* alloc = select_query_allocator(ctx.alloc, this->allocator_);
        auto* ids = static_cast<int64_t*>(alloc->Allocate(sizeof(int64_t) * total_slots));
        BatchAllocationGuard buffer_guard(alloc, ids, nullptr);
        auto* distances = static_cast<float*>(alloc->Allocate(sizeof(float) * total_slots));
        buffer_guard.distances = distances;
        std::fill_n(ids, total_slots, -1);
        std::fill_n(distances, total_slots, std::numeric_limits<float>::infinity());

        auto base_request = request;
        base_request.expected_labels_.clear();
        if (not request.bucket_ids_.empty()) {
            base_request.bucket_ids_.clear();
        }
        std::vector<std::vector<int64_t>> routed_bucket_ids;
        const auto* query_data =
            query_type == DataTypes::DATA_TYPE_FLOAT ? query->GetFloat32Vectors() : nullptr;
        if (query_data != nullptr && request.bucket_ids_.empty() && param.enable_gpu_search &&
            num_queries >= param.gpu_min_batch) {
            auto routed =
                partition_strategy_->ClassifyDatasForSearch(query_data, num_queries, param, &ctx);
            const auto buckets_per_query = static_cast<uint64_t>(param.scan_bucket_size);
            if (routed.size() == static_cast<uint64_t>(num_queries) * buckets_per_query) {
                routed_bucket_ids.resize(num_queries);
                for (int64_t query_idx = 0; query_idx < num_queries; ++query_idx) {
                    const auto offset = static_cast<uint64_t>(query_idx) * buckets_per_query;
                    routed_bucket_ids[query_idx].assign(routed.data() + offset,
                                                        routed.data() + offset + buckets_per_query);
                }
            }
        }
        auto* gpu_bucket = dynamic_cast<RaBitQSplitBucketDataCell*>(this->bucket_.get());
        const bool gpu_rabitq_eligible =
            gpu_bucket != nullptr and param.enable_gpu_search and
            num_queries >= param.gpu_min_batch and not routed_bucket_ids.empty() and
            filter == nullptr and not request.enable_attribute_filter_ and
            request.bucket_ids_.empty() and not request.threshold_.has_value() and use_reorder_ and
            param.enable_reorder and buckets_per_data_ == 1;
        if (gpu_rabitq_eligible && num_queries <= gpu::RABITQ_MAX_QUERIES &&
            request.topk_ <= gpu::RABITQ_MAX_CANDIDATES && param.factor >= 1.0F &&
            param.factor * static_cast<float>(request.topk_) <= gpu::RABITQ_MAX_CANDIDATES) {
            const auto nprobe = static_cast<uint32_t>(param.scan_bucket_size);
            const float requested_candidates = param.factor * static_cast<float>(request.topk_);
            const auto candidate_count = static_cast<uint32_t>(requested_candidates);
            std::vector<int32_t> flat_bucket_ids(static_cast<uint64_t>(num_queries) * nprobe);
            for (int64_t query_idx = 0; query_idx < num_queries; ++query_idx) {
                std::copy_n(routed_bucket_ids[query_idx].data(),
                            nprobe,
                            flat_bucket_ids.data() + static_cast<uint64_t>(query_idx) * nprobe);
            }
            std::vector<uint64_t> gpu_inner_ids(total_slots, std::numeric_limits<uint64_t>::max());
            if (gpu_bucket->GpuBatchSearch(query_data,
                                           static_cast<uint64_t>(num_queries),
                                           flat_bucket_ids.data(),
                                           nprobe,
                                           candidate_count,
                                           static_cast<uint32_t>(request.topk_),
                                           gpu_inner_ids.data(),
                                           distances,
                                           this->gpu_device_id_,
                                           this->gpu_memory_budget_)) {
                for (int64_t slot = 0; slot < total_slots; ++slot) {
                    if (gpu_inner_ids[slot] != std::numeric_limits<uint64_t>::max()) {
                        ids[slot] = label_table_->GetLabelById(
                            static_cast<InnerIdType>(gpu_inner_ids[slot]));
                    } else {
                        distances[slot] = std::numeric_limits<float>::infinity();
                    }
                }
                auto result = Dataset::Make()
                                  ->NumElements(num_queries)
                                  ->Dim(request.topk_)
                                  ->Ids(ids)
                                  ->Distances(distances)
                                  ->Owner(true, alloc);
                result->Statistics(stats.Dump());
                return result;
            }
            // A stale snapshot can be rejected after device results were copied.
            std::fill_n(distances, total_slots, std::numeric_limits<float>::infinity());
        }
        auto search_func = [&](int64_t query_idx) -> void {
            Vector<float> row(allocator_);
            auto one_query = Dataset::Make();
            one_query->NumElements(1)
                ->Dim(query->GetDim())
                ->Float32Vectors(batch_input.Rows(query_idx, 1, row))
                ->Owner(false);

            auto one_request = base_request;
            one_request.query_ = one_query;
            if (not request.bucket_ids_.empty()) {
                one_request.bucket_ids_ = {request.bucket_ids_[query_idx]};
            } else if (not routed_bucket_ids.empty()) {
                one_request.bucket_ids_ = {routed_bucket_ids[query_idx]};
            }
            JsonType json = JsonType::Parse(base_request.params_str_);
            if (json.Contains("ivf")) {
                json["ivf"]["parallelism"].SetInt64(1);
            }
            one_request.params_str_ = json.Dump();
            // Keep each child isolated until its workers finish, then reduce without JSON.
            SearchStatistics one_stats;
            auto one_result =
                this->search_with_request(one_request, one_stats, DataTypes::DATA_TYPE_FLOAT);
            // Relaxed reads are safe after child workers finish; atomic destination updates
            // allow sibling reductions to overlap. Preserve legacy wrapping and 64-bit saturation.
            auto add_legacy_counter = [&](const std::atomic<uint32_t>& child_counter,
                                          std::atomic<uint32_t>& counter) {
                counter.fetch_add(child_counter.load(std::memory_order_relaxed),
                                  std::memory_order_relaxed);
            };
            add_legacy_counter(one_stats.dist_cmp, stats.dist_cmp);
            add_legacy_counter(one_stats.hops, stats.hops);
            add_legacy_counter(one_stats.io_cnt, stats.io_cnt);
            add_legacy_counter(one_stats.io_time_ms, stats.io_time_ms);
            add_legacy_counter(one_stats.reorder_distance_count, stats.reorder_distance_count);
            add_legacy_counter(one_stats.reorder_candidate_count, stats.reorder_candidate_count);
            add_legacy_counter(one_stats.reorder_lower_bound_probe_count,
                               stats.reorder_lower_bound_probe_count);
            add_legacy_counter(one_stats.rabitq_filter_count, stats.rabitq_filter_count);
            add_legacy_counter(one_stats.rabitq_full_count, stats.rabitq_full_count);
            add_legacy_counter(one_stats.rabitq_filter_fallback_full_count,
                               stats.rabitq_filter_fallback_full_count);
            add_legacy_counter(one_stats.rabitq_reorder_hint_full_count,
                               stats.rabitq_reorder_hint_full_count);
            add_legacy_counter(one_stats.rabitq_reorder_fallback_full_count,
                               stats.rabitq_reorder_fallback_full_count);
            add_legacy_counter(one_stats.query_computer_count, stats.query_computer_count);
            add_legacy_counter(one_stats.parallel_search_fallback_count,
                               stats.parallel_search_fallback_count);

            auto add_distance_counter = [&](std::atomic<uint64_t>& counter, uint64_t count) {
                if (SearchStatistics::SaturatingAdd(counter, count)) {
                    stats.complete.store(false, std::memory_order_relaxed);
                }
            };
            add_distance_counter(stats.distance_evaluations,
                                 one_stats.distance_evaluations.load(std::memory_order_relaxed));
            for (uint64_t i = 0; i < stats.distance_evaluations_by_phase.size(); ++i) {
                add_distance_counter(
                    stats.distance_evaluations_by_phase[i],
                    one_stats.distance_evaluations_by_phase[i].load(std::memory_order_relaxed));
            }
            for (uint64_t i = 0; i < stats.distance_evaluations_by_backend.size(); ++i) {
                add_distance_counter(
                    stats.distance_evaluations_by_backend[i],
                    one_stats.distance_evaluations_by_backend[i].load(std::memory_order_relaxed));
            }
            if (one_stats.is_timeout.load(std::memory_order_relaxed)) {
                stats.is_timeout.store(true, std::memory_order_relaxed);
            }
            if (not one_stats.complete.load(std::memory_order_relaxed)) {
                stats.complete.store(false, std::memory_order_relaxed);
            }

            const auto count = std::min(request.topk_, one_result->GetDim());
            if (count > 0) {
                std::copy_n(one_result->GetIds(), count, ids + query_idx * request.topk_);
                std::copy_n(
                    one_result->GetDistances(), count, distances + query_idx * request.topk_);
            }
        };

        if (this->thread_pool_ != nullptr and not this->thread_pool_->IsCurrentThread() and
            param.parallel_search_thread_count > 1) {
            std::vector<std::future<void>> futures;
            futures.reserve(num_queries);
            std::exception_ptr submit_error;
            try {
                for (int64_t query_idx = 0; query_idx < num_queries; ++query_idx) {
                    futures.emplace_back(
                        this->thread_pool_->GeneralEnqueue(search_func, query_idx));
                }
            } catch (...) {
                submit_error = std::current_exception();
            }
            drain_submitted_futures(futures, submit_error);
        } else {
            for (int64_t query_idx = 0; query_idx < num_queries; ++query_idx) {
                search_func(query_idx);
            }
        }
        auto result = Dataset::Make()
                          ->Owner(false)
                          ->NumElements(num_queries)
                          ->Dim(request.topk_)
                          ->Ids(ids)
                          ->Distances(distances)
                          ->Owner(true, alloc);
        buffer_guard.Release();
        return result;
    }

    if (request.enable_attribute_filter_ and this->attr_filter_index_ != nullptr) {
        ExprPtr expression = request.expression_;
        if (expression == nullptr) {
            auto& schema = this->attr_filter_index_->field_type_map_;
            expression = AstParse(request.attribute_filter_str_, &schema);
        }
        for (int64_t i = 0; i < param.parallel_search_thread_count; ++i) {
            auto executor =
                Executor::MakeInstance(this->allocator_, expression, this->attr_filter_index_);
            executor->Init();
            param.executors.emplace_back(executor);
        }
    }
    std::shared_ptr<ReasoningContext> reasoning_ctx;
    if (not request.expected_labels_.empty()) {
        auto* reasoning_allocator = select_query_allocator(ctx.alloc, this->allocator_);
        reasoning_ctx = std::make_shared<ReasoningContext>(reasoning_allocator);
        reasoning_ctx->SetSearchParams(
            request.mode_ == SearchMode::RANGE_SEARCH ? -1 : request.topk_,
            "IVF",
            use_reorder_,
            filter != nullptr,
            request.mode_ == SearchMode::RANGE_SEARCH);

        UnorderedMap<int64_t, InnerIdType> label_to_inner_id(reasoning_allocator);
        Vector<std::tuple<InnerIdType, BucketIdType, InnerIdType>> locations(reasoning_allocator);
        {
            std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
            locations.reserve(request.expected_labels_.size());
            for (const auto& label : request.expected_labels_) {
                auto [success, inner_id] = this->label_table_->TryGetIdByLabel(label, true);
                if (success) {
                    label_to_inner_id[label] = inner_id;
                    auto [bucket_id, offset_id] = this->get_location(inner_id);
                    locations.emplace_back(inner_id, bucket_id, offset_id);
                }
            }
        }

        Vector<int64_t> expected_labels_vec(reasoning_allocator);
        expected_labels_vec.reserve(request.expected_labels_.size());
        for (const auto& label : request.expected_labels_) {
            expected_labels_vec.push_back(label);
        }
        reasoning_ctx->InitializeExpectedTargets(expected_labels_vec,
                                                 label_to_inner_id);  // [reasoning]

        const auto* query_data = query->GetFloat32Vectors();
        auto computer = this->bucket_->FactoryComputer(query_data);
        for (const auto& [inner_id, bucket_id, offset_id] : locations) {
            float dist = this->bucket_->QueryOneById(computer, bucket_id, offset_id);
            if (ctx.stats != nullptr) {
                ctx.stats->AddDistance(SearchStatistics::DistancePhase::APPROXIMATE,
                                       this->bucket_->backend_);
            }
            reasoning_ctx->SetTrueDistance(inner_id, dist);  // [reasoning]
        }
        ctx.reasoning_ctx = reasoning_ctx.get();
    }

    if (use_custom_distance) {
        param.search_mode = KNN_SEARCH;
        param.topk = request.topk_;
        // A deadline-bearing request keeps the streaming path: a full scoring barrier
        // could otherwise consume its entire budget before any result can be filtered.
        const bool score_ordered = request.enable_filter_ and request.filter_ != nullptr and
                                   not param.executors.empty() and param.time_cost == nullptr;
        auto search_result =
            score_ordered
                ? search_with_score_ordered_filter(query, request, param, ctx, reasoning_ctx.get())
                : search_with_custom_distance(query, request, param, ctx, reasoning_ctx.get());
        filter_search_result_by_threshold(
            search_result, request.threshold_, select_query_allocator(ctx.alloc, this->allocator_));
        if (search_result == nullptr || search_result->Empty()) {
            auto dataset_results = DatasetImpl::MakeEmptyDataset();
            this->AttachReasoningReport(dataset_results, reasoning_ctx.get());
            return dataset_results;
        }
        auto dataset_results = this->pack_knn_result(search_result, ctx.alloc);
        this->AttachReasoningReport(dataset_results, reasoning_ctx.get());
        return dataset_results;
    }

    if (is_range) {
        param.search_mode = RANGE_SEARCH;
        param.radius = request.radius_;
        param.range_search_limit_size = static_cast<int>(request.limited_size_);
        if (use_reorder_ and param.enable_reorder and request.limited_size_ > 0) {
            CHECK_ARGUMENT(param.factor > 0.0F,
                           fmt::format("factor must be positive when use_reorder is true, got {}",
                                       param.factor));
            param.range_search_limit_size =
                static_cast<int>(param.factor * static_cast<float>(request.limited_size_));
        }
        ComputerInterfacePtr bucket_computer = nullptr;
        auto search_result =
            this->search<RANGE_SEARCH>(query, param, ctx, reasoning_ctx.get(), &bucket_computer);
        if (use_reorder_ and param.enable_reorder) {
            int64_t k = (request.limited_size_ > 0) ? request.limited_size_
                                                    : static_cast<int64_t>(search_result->Size());
            auto result = reorder(k,
                                  search_result,
                                  query->GetFloat32Vectors(),
                                  param,
                                  ctx,
                                  reasoning_ctx.get(),
                                  std::nullopt,
                                  bucket_computer);
            this->AttachReasoningReport(result, reasoning_ctx.get());
            return result;
        }
        auto dataset_results = this->pack_knn_result(search_result, ctx.alloc);
        this->AttachReasoningReport(dataset_results, reasoning_ctx.get());
        return dataset_results;
    }

    // KNN mode
    param.search_mode = KNN_SEARCH;
    param.topk = request.topk_;
    if (use_reorder_ and param.enable_reorder) {
        CHECK_ARGUMENT(
            param.factor > 0.0F,
            fmt::format("factor must be positive when use_reorder is true, got {}", param.factor));
        param.topk = static_cast<int64_t>(param.factor * static_cast<float>(request.topk_));
        if (request.threshold_.has_value()) {
            param.topk = std::max(param.topk, request.topk_);
        }
    }
    const bool reorder_enabled = use_reorder_ and param.enable_reorder;
    // Reordered searches defer the finite bound to exact distances, but bucket selection still
    // needs threshold-mode state so non-finite approximations cannot consume the rerank pool.
    param.distance_threshold = request.threshold_;
    ComputerInterfacePtr bucket_computer = nullptr;
    auto search_result =
        this->search<KNN_SEARCH>(query, param, ctx, reasoning_ctx.get(), &bucket_computer);
    if (reorder_enabled) {
        auto result = reorder(request.threshold_.has_value() ? param.topk : request.topk_,
                              search_result,
                              query->GetFloat32Vectors(),
                              param,
                              ctx,
                              reasoning_ctx.get(),
                              request.threshold_,
                              bucket_computer);
        result = FilterDatasetByThreshold(result, request.threshold_, ctx.alloc, request.topk_);
        AttachReasoningReport(result, reasoning_ctx.get());
        return result;
    }
    filter_search_result_by_threshold(
        search_result, request.threshold_, select_query_allocator(ctx.alloc, this->allocator_));
    if (search_result == nullptr || search_result->Empty()) {
        auto dataset_results = DatasetImpl::MakeEmptyDataset();
        this->AttachReasoningReport(dataset_results, reasoning_ctx.get());
        return dataset_results;
    }

    auto dataset_results = this->pack_knn_result(search_result, ctx.alloc);

    this->AttachReasoningReport(dataset_results, reasoning_ctx.get());

    return dataset_results;
}

void
IVF::AttachReasoningReport(const DatasetPtr& dataset_results,
                           ReasoningContext* reasoning_ctx) const {
    if (reasoning_ctx == nullptr) {
        return;
    }
    auto count = dataset_results->GetDim();
    if (count > 0 and dataset_results->GetIds() != nullptr) {
        Vector<InnerIdType> result_inner_ids(static_cast<uint64_t>(count),
                                             reasoning_ctx->GetAllocator());
        {
            std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
            for (int64_t i = 0; i < count; ++i) {
                result_inner_ids[i] =
                    this->label_table_->GetIdByLabel(dataset_results->GetIds()[i]);
            }
        }
        reasoning_ctx->MarkResult(result_inner_ids);  // [reasoning]
    }
    reasoning_ctx->DiagnoseExpectedTargets();                     // [reasoning]
    dataset_results->Reasoning(reasoning_ctx->GenerateReport());  // [reasoning]
}
}  // namespace vsag
