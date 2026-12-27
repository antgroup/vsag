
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

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <future>
#include <limits>
#include <mutex>
#include <queue>

#include "centroid_assignment.h"
#include "centroid_model.h"
#include "ivf_partition_strategy.h"
#include "query_context.h"
#include "utils/util_functions.h"
#include "vsag_exception.h"

namespace vsag {

// Borrow routing state for one call; model storage remains owned by the partition.
struct CentroidRouterContext {
    Allocator* allocator_;
    const SafeThreadPoolPtr& thread_pool_;
    BucketIdType bucket_count_;
    int64_t dim_;
    MetricType metric_type_;
    bool is_trained_;
};

struct FlatCentroidRouter {
    static Vector<BucketIdType>
    Route(const CentroidRouterContext& state,
          const DenseCentroidModel& model_,
          const void* datas,
          int64_t count,
          BucketIdType buckets_per_data,
          QueryContext* ctx,
          uint64_t dots_buffer_size_bytes,
          Vector<RoutedBucket>* routed = nullptr) {
        const auto allocator_ = state.allocator_;
        const auto& thread_pool_ = state.thread_pool_;
        const auto bucket_count_ = state.bucket_count_;
        const auto dim_ = state.dim_;
        const auto metric_type_ = state.metric_type_;
        const auto is_trained_ = state.is_trained_;
        constexpr auto INVALID_BUCKET_ID = static_cast<BucketIdType>(-1);
        using ScanRouteHeap = std::priority_queue<std::pair<float, InnerIdType>,
                                                  Vector<std::pair<float, InnerIdType>>,
                                                  std::less<>>;
        Vector<BucketIdType> result(buckets_per_data * count, INVALID_BUCKET_ID, allocator_);
        if (routed != nullptr)
            routed->assign(result.size(), RoutedBucket{});
        // Centroids only exist after Train(). An untrained index must not route: leave every slot
        // at INVALID_BUCKET_ID (mirrors the untrained route-graph behavior).
        if (not is_trained_ or bucket_count_ == 0 or count == 0) {
            return result;
        }

        const auto k = std::min<BucketIdType>(buckets_per_data, bucket_count_);
        if (k == 0) {
            return result;
        }

        Vector<float> norm_vectors(allocator_);
        const auto* query_data = static_cast<const float*>(datas);
        if (metric_type_ == MetricType::METRIC_TYPE_COSINE) {
            norm_vectors.resize(count * dim_);
            for (int64_t i = 0; i < count; ++i) {
                Normalize(query_data + i * dim_, norm_vectors.data() + i * dim_, dim_);
            }
            query_data = norm_vectors.data();
        }

        const uint64_t bytes_per_row = static_cast<uint64_t>(bucket_count_) * sizeof(float);
        const uint64_t rows_per_batch =
            std::min<uint64_t>(static_cast<uint64_t>(count),
                               std::max<uint64_t>(1, dots_buffer_size_bytes / bytes_per_row));
        Vector<float> dots(rows_per_batch * static_cast<uint64_t>(bucket_count_), allocator_);

        auto task = [&](int64_t batch_row, int64_t result_row) {
            Vector<std::pair<float, InnerIdType>> heap_storage(allocator_);
            heap_storage.reserve(k);
            ScanRouteHeap heap(std::less<>{}, std::move(heap_storage));
            const auto* dots_i = dots.data() + batch_row * bucket_count_;
            for (BucketIdType b = 0; b < bucket_count_; ++b) {
                const std::pair<float, InnerIdType> candidate{model_.norms_[b] - dots_i[b],
                                                              static_cast<InnerIdType>(b)};
                if (heap.size() < k || candidate < heap.top()) {
                    heap.push(candidate);
                }
                if (heap.size() > k) {
                    heap.pop();
                }
            }
            for (BucketIdType j = k; j > 0; --j) {
                const auto offset = result_row * buckets_per_data + j - 1;
                result[offset] = static_cast<BucketIdType>(heap.top().second);
                if (routed != nullptr)
                    (*routed)[offset] = {result[offset],
                                         heap.top().first,
                                         RoutedBucket::ScoreKind::RankingKey,
                                         metric_type_,
                                         std::nullopt};
                heap.pop();
            }
        };

        for (int64_t batch_begin = 0; batch_begin < count;
             batch_begin += static_cast<int64_t>(rows_per_batch)) {
            const int64_t batch_count =
                std::min<int64_t>(count - batch_begin, static_cast<int64_t>(rows_per_batch));
            ComputeCentroidDots(query_data + batch_begin * dim_,
                                model_.centroids_.data(),
                                dots.data(),
                                batch_count,
                                bucket_count_,
                                dim_);
            if (thread_pool_ == nullptr or thread_pool_->IsCurrentThread() or batch_count == 1) {
                for (int64_t batch_row = 0; batch_row < batch_count; ++batch_row) {
                    task(batch_row, batch_begin + batch_row);
                }
            } else {
                Vector<std::future<void>> futures(allocator_);
                futures.reserve(batch_count);
                std::exception_ptr submit_error;
                try {
                    for (int64_t batch_row = 0; batch_row < batch_count; ++batch_row) {
                        futures.push_back(
                            thread_pool_->GeneralEnqueue(task, batch_row, batch_begin + batch_row));
                    }
                } catch (...) {
                    submit_error = std::current_exception();
                }
                for (auto& item : futures) {
                    if (not item.valid()) {
                        continue;
                    }
                    try {
                        item.get();
                    } catch (...) {
                        if (submit_error == nullptr) {
                            submit_error = std::current_exception();
                        }
                    }
                }
                if (submit_error != nullptr) {
                    std::rethrow_exception(submit_error);
                }
            }
        }

        if (ctx != nullptr and ctx->stats != nullptr) {
            const auto distance_evaluations =
                static_cast<uint64_t>(count) * static_cast<uint64_t>(bucket_count_);
            const auto dist_cmp_increment = static_cast<uint32_t>(
                std::min<uint64_t>(distance_evaluations, std::numeric_limits<uint32_t>::max()));
            ctx->stats->dist_cmp.fetch_add(dist_cmp_increment, std::memory_order_relaxed);
            ctx->stats->AddDistance(SearchStatistics::DistancePhase::ROUTING,
                                    DistanceEvaluationBackend::FP32,
                                    distance_evaluations);
        }
        return result;
    }
};

struct GraphCentroidRouter {
    static Vector<BucketIdType>
    Route(const CentroidRouterContext& state,
          const InnerIndexPtr& route_index_ptr_,
          const void* datas,
          int64_t count,
          BucketIdType buckets_per_data,
          QueryContext* ctx,
          Vector<RoutedBucket>* routed = nullptr) {
        const auto& allocator_ = state.allocator_;
        const auto& thread_pool_ = state.thread_pool_;
        const auto dim_ = state.dim_;
        constexpr auto INVALID_BUCKET_ID = static_cast<BucketIdType>(-1);
        static constexpr const char* SEARCH_PARAM_TEMPLATE_STR = R"(
{{
    "hgraph": {{
        "ef_search": {}
    }}
}}
)";
        std::mutex dist_cmp_reduce_mutex;
        uint32_t dist_cmp = 0;
        Vector<BucketIdType> result(buckets_per_data * count, INVALID_BUCKET_ID, allocator_);
        if (routed != nullptr)
            routed->assign(result.size(), RoutedBucket{});
        auto task = [&](int64_t i) {
            auto query = Dataset::Make();
            query->Dim(dim_)
                ->Float32Vectors(reinterpret_cast<const float*>(datas) + i * dim_)
                ->NumElements(1)
                ->Owner(false);
            auto search_param =
                fmt::format(SEARCH_PARAM_TEMPLATE_STR,
                            std::max<int64_t>(10, static_cast<int64_t>(buckets_per_data * 1.2)));
            FilterPtr filter = nullptr;
            auto search_result =
                route_index_ptr_->KnnSearch(query, buckets_per_data, search_param, filter);
            const auto* result_ids = search_result->GetIds();

            for (int64_t j = 0; j < search_result->GetDim(); ++j) {
                const auto offset = i * buckets_per_data + j;
                result[offset] = static_cast<BucketIdType>(result_ids[j]);
                if (routed != nullptr)
                    (*routed)[offset] = {result[offset],
                                         search_result->GetDistances()[j],
                                         RoutedBucket::ScoreKind::MetricDistance,
                                         state.metric_type_,
                                         std::nullopt};
            }

            if (ctx != nullptr and ctx->stats != nullptr) {
                // GetStatistics re-parses the routing statistics JSON and re-dumps it to strings,
                // which is allocation-heavy; it must not run inside the reduce lock. Only the two
                // integer accumulations below are serialized. The return value always has the same
                // length as the input keys, and atoi("") returns a `0`.
                auto route_stats =
                    search_result->GetStatistics({"dist_cmp", "distance_evaluations"});
                const uint32_t local_dist_cmp = std::atoi(route_stats[0].c_str());
                uint64_t eval_count = 0;
                if (route_stats.size() > 1) {
                    eval_count = std::strtoull(route_stats[1].c_str(), nullptr, 10);
                }
                {
                    std::scoped_lock lock(dist_cmp_reduce_mutex);
                    dist_cmp += local_dist_cmp;
                }
                ctx->stats->AddDistance(SearchStatistics::DistancePhase::ROUTING,
                                        DistanceEvaluationBackend::FP32,
                                        eval_count);
            }
        };
        if (thread_pool_ == nullptr or thread_pool_->IsCurrentThread() or count == 1) {
            for (int64_t i = 0; i < count; ++i) {
                task(i);
            }
        } else {
            Vector<std::future<void>> futures(allocator_);
            futures.reserve(count);
            std::exception_ptr submit_error;
            try {
                for (int64_t i = 0; i < count; ++i) {
                    futures.push_back(thread_pool_->GeneralEnqueue(task, i));
                }
            } catch (...) {
                submit_error = std::current_exception();
            }
            for (auto& item : futures) {
                if (not item.valid()) {
                    continue;
                }
                try {
                    item.get();
                } catch (...) {
                    if (submit_error == nullptr) {
                        submit_error = std::current_exception();
                    }
                }
            }
            if (submit_error != nullptr) {
                std::rethrow_exception(submit_error);
            }
        }

        if (ctx != nullptr and ctx->stats != nullptr) {
            ctx->stats->dist_cmp.fetch_add(dist_cmp, std::memory_order_relaxed);
        }

        return std::move(result);
    }
};

struct AdditiveCentroidRouter {
    static Vector<BucketIdType>
    RouteForSearch(const CentroidRouterContext& state,
                   const AdditiveCentroidModel& model_,
                   BucketIdType bucket_count_s_,
                   BucketIdType bucket_count_t_,
                   const void* datas,
                   int64_t count,
                   const InnerSearchParam& param,
                   QueryContext* ctx,
                   Vector<RoutedBucket>* routed = nullptr) {
        const auto allocator_ = state.allocator_;
        const auto dim_ = state.dim_;
        const auto metric_type_ = state.metric_type_;
        Vector<float> norm_vectors(allocator_);
        if (metric_type_ == MetricType::METRIC_TYPE_COSINE) {
            norm_vectors.resize(count * dim_);
            for (int64_t i = 0; i < count; ++i) {
                Normalize(static_cast<const float*>(datas) + i * dim_,
                          norm_vectors.data() + i * dim_,
                          dim_);
            }
            datas = norm_vectors.data();
        }
        auto buckets_per_data = param.scan_bucket_size;
        Vector<BucketIdType> result(buckets_per_data * count, allocator_);
        std::fill(result.begin(), result.end(), static_cast<BucketIdType>(-1));
        if (routed != nullptr)
            routed->assign(result.size(), RoutedBucket{});
        auto candidate_count_s = bucket_count_s_;
        Vector<BucketIdType> candidate_s_id(candidate_count_s, allocator_);
        Vector<float> candidate_s_dist(candidate_count_s, allocator_);
        Vector<float> dist_to_s(bucket_count_s_ * count, allocator_);
        Vector<float> dist_to_t(bucket_count_t_ * count, allocator_);
        auto* dist_to_s_data = dist_to_s.data();
        auto* dist_to_t_data = dist_to_t.data();
        auto* candidate_s_id_data = candidate_s_id.data();
        auto* candidate_s_dist_data = candidate_s_dist.data();
        uint64_t distance_evaluations = 0;

        ComputeCentroidDots(reinterpret_cast<const float*>(datas),
                            model_.data_centroids_s_.data(),
                            dist_to_s_data,
                            count,
                            bucket_count_s_,
                            dim_);
        ComputeCentroidDots(reinterpret_cast<const float*>(datas),
                            model_.data_centroids_t_.data(),
                            dist_to_t_data,
                            count,
                            bucket_count_t_,
                            dim_);

        for (uint64_t i = 0; i < count; i++) {
            auto qnorm = FP32ComputeIP(reinterpret_cast<const float*>(datas) + i * dim_,
                                       reinterpret_cast<const float*>(datas) + i * dim_,
                                       dim_) /
                         2;
            MaxHeap heap(allocator_);
            for (uint64_t j = 0; j < bucket_count_s_; ++j) {
                auto dist_term_s = model_.norms_s_[j] - dist_to_s_data[i * bucket_count_s_ + j];
                ++distance_evaluations;
                if (heap.size() < candidate_count_s || dist_term_s < heap.top().first) {
                    heap.emplace(dist_term_s, j);
                }
                if (heap.size() > candidate_count_s) {
                    heap.pop();
                }
            }
            for (auto j = static_cast<int64_t>(candidate_count_s - 1); j >= 0; --j) {
                candidate_s_id_data[j] = static_cast<BucketIdType>(heap.top().second);
                candidate_s_dist_data[j] = heap.top().first;
                heap.pop();
            }
            CHECK_ARGUMENT(heap.empty(),
                           fmt::format("Unexpected non-empty heap after pop candidates"));

            auto scan_bucket_count_s = static_cast<BucketIdType>(
                std::floor(static_cast<float>(bucket_count_s_) * param.first_order_scan_ratio));
            scan_bucket_count_s = std::max(scan_bucket_count_s, 1);
            for (uint64_t j = 0; j < scan_bucket_count_s; ++j) {
                for (uint64_t k = 0; k < bucket_count_t_; ++k) {
                    auto cur_bucket_id_s = candidate_s_id_data[j];
                    auto cur_bucket_id_t = k;
                    float dist_term_st =
                        candidate_s_dist_data[j] +
                        model_.precomputed_terms_st_[static_cast<unsigned long>(cur_bucket_id_s *
                                                                                bucket_count_t_) +
                                                     cur_bucket_id_t] -
                        dist_to_t_data[i * bucket_count_t_ + cur_bucket_id_t];

                    auto cur_bucket_id_global =
                        static_cast<long>(cur_bucket_id_s) * bucket_count_t_ + cur_bucket_id_t;
                    ++distance_evaluations;
                    if (heap.size() < buckets_per_data || dist_term_st < heap.top().first) {
                        heap.emplace(dist_term_st, cur_bucket_id_global);
                    }
                    if (heap.size() > buckets_per_data) {
                        heap.pop();
                    }
                }
            }
            BucketIdType size = std::min((BucketIdType)heap.size(), buckets_per_data);
            for (auto j = static_cast<int64_t>(size - 1); j >= 0 && !heap.empty(); --j) {
                const auto offset = i * buckets_per_data + j;
                result[offset] = static_cast<BucketIdType>(heap.top().second);
                if (routed != nullptr)
                    (*routed)[offset] = {result[offset],
                                         heap.top().first,
                                         RoutedBucket::ScoreKind::RankingKey,
                                         metric_type_,
                                         std::nullopt};
                heap.pop();
            }
        }
        if (ctx != nullptr and ctx->stats != nullptr) {
            ctx->stats->AddDistance(SearchStatistics::DistancePhase::ROUTING,
                                    DistanceEvaluationBackend::FP32,
                                    distance_evaluations);
        }
        return result;
    }

    static void
    Assign(const CentroidRouterContext& state,
           const AdditiveCentroidModel& model_,
           BucketIdType bucket_count_s_,
           BucketIdType bucket_count_t_,
           const float* datas,
           int64_t count,
           BucketIdType buckets_per_data,
           BucketIdType* result,
           QueryContext* ctx) {
        const auto allocator_ = state.allocator_;
        const auto dim_ = state.dim_;
        Vector<float> dist_to_s(bucket_count_s_ * count, allocator_);
        Vector<float> dist_to_t(bucket_count_t_ * count, allocator_);
        Vector<std::pair<float, BucketIdType>> precomputed_terms_s(bucket_count_s_, allocator_);

        ComputeCentroidDots(
            datas, model_.data_centroids_s_.data(), dist_to_s.data(), count, bucket_count_s_, dim_);
        ComputeCentroidDots(
            datas, model_.data_centroids_t_.data(), dist_to_t.data(), count, bucket_count_t_, dim_);
        // |x - s - t|^2 = |x|^2 + |s|^2 + |t|^2 - 2xs - 2xt + 2st
        // precomputed_terms_s: |x - s|^2 = |s|^2 - 2xs + |x|^2
        // precomputed_terms_st: |t|^2 + 2st
        float total_err = 0.0;
        uint32_t dist_cmp = 0;
        uint64_t distance_evaluations = 0;
        for (uint64_t i = 0; i < count; ++i) {
            auto data_norm = FP32ComputeIP(datas + i * dim_, datas + i * dim_, dim_);
            for (BucketIdType j = 0; j < bucket_count_s_; ++j) {
                precomputed_terms_s[j].first =
                    model_.norms_s_[j] - dist_to_s[i * bucket_count_s_ + j] + data_norm / 2;
                precomputed_terms_s[j].second = j;
                ++distance_evaluations;
            }
            std::sort(precomputed_terms_s.begin(), precomputed_terms_s.end());

            MaxHeap heap(allocator_);
            for (uint64_t j = 0; j < bucket_count_s_; ++j) {
                float cur_precomputed_term_s = precomputed_terms_s[j].first;
                BucketIdType cur_bucket_id_s = precomputed_terms_s[j].second;

                for (BucketIdType k = 0; k < bucket_count_t_; ++k) {
                    BucketIdType cur_bucket_id_t = k;
                    if (heap.size() >= buckets_per_data &&
                        std::sqrt(cur_precomputed_term_s) -
                                std::sqrt(model_.norms_t_[cur_bucket_id_t]) >
                            std::sqrt(heap.top().first)) {
                        break;
                    }

                    int cur_bucket_id_global = cur_bucket_id_s * bucket_count_t_ + cur_bucket_id_t;
                    float dist = cur_precomputed_term_s - dist_to_t[i * bucket_count_t_ + k] +
                                 model_.precomputed_terms_st_[cur_bucket_id_global];
                    ++dist_cmp;
                    ++distance_evaluations;

                    if (heap.size() < buckets_per_data || dist < heap.top().first) {
                        heap.emplace(dist, cur_bucket_id_global);
                    }
                    if (heap.size() > buckets_per_data) {
                        heap.pop();
                    }
                }
            }

            for (auto j = static_cast<int64_t>(buckets_per_data - 1); j >= 0; --j) {
                result[i * buckets_per_data + j] = static_cast<BucketIdType>(heap.top().second);
                if (j == 0) {
                    total_err += heap.top().first;
                }
                heap.pop();
            }
        }

        if (ctx != nullptr and ctx->stats != nullptr) {
            ctx->stats->dist_cmp.fetch_add(dist_cmp, std::memory_order_relaxed);
            ctx->stats->AddDistance(SearchStatistics::DistancePhase::ROUTING,
                                    DistanceEvaluationBackend::FP32,
                                    distance_evaluations);
        }
    }
};

}  // namespace vsag
