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

#include "balanced_kmeans_partition.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <limits>
#include <numeric>
#include <random>

#include "balanced_e_means.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/kmeans_cluster.h"
#include "simd/fp32_simd.h"
#include "simd/normalize.h"
#include "utils/float_utils.h"
#include "vsag/utils.h"
#include "vsag_exception.h"

namespace vsag {
namespace balanced_kmeans {

struct BucketMove {
    uint32_t row;
    int32_t target;
    float cost;
};

void
rebalance(const TrainingRows& rows,
          const float* centroids,
          uint64_t k,
          Allocator* allocator,
          Vector<int32_t>& labels,
          MetricType metric) {
    const uint64_t dim = rows.Dim();
    const uint64_t count = rows.Count();
    if (k == 0 || k > INT32_MAX || count > INT32_MAX || labels.size() != count ||
        centroids == nullptr || allocator == nullptr) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid balanced assignment");
    }
    auto quota = [=](uint64_t bucket) { return count / k + (bucket < count % k); };
    Vector<uint64_t> sizes(k, 0, allocator);
    for (const int32_t label : labels) {
        if (label < 0 || static_cast<uint64_t>(label) >= k) {
            throw VsagException(ErrorType::INTERNAL_ERROR, "invalid balanced KMeans label");
        }
        ++sizes[label];
    }

    Vector<int32_t> available(allocator);
    for (uint64_t bucket = 0; bucket < k; ++bucket) {
        if (sizes[bucket] < quota(bucket)) {
            available.push_back(static_cast<int32_t>(bucket));
        }
    }
    if (available.empty()) {
        return;
    }

    Vector<float> row(dim, allocator);
    const auto cheapest_move = [&](uint32_t row_id) {
        rows.Read(row_id, row.data());
        if (metric == MetricType::METRIC_TYPE_COSINE) {
            Normalize(row.data(), row.data(), dim);
        }
        auto cost_of = [&](int32_t label) {
            const float* center = centroids + label * dim;
            return metric == MetricType::METRIC_TYPE_L2SQR
                       ? FP32ComputeL2Sqr(row.data(), center, dim)
                       : 1.0F - FP32ComputeIP(row.data(), center, dim);
        };
        int32_t nearest = available.front();
        float distance = cost_of(nearest);
        for (uint64_t i = 1; i < available.size(); ++i) {
            const int32_t bucket = available[i];
            const float next = cost_of(bucket);
            if (next < distance) {
                nearest = bucket;
                distance = next;
            }
        }
        const float cost = distance - cost_of(labels[row_id]);
        if (not IsFiniteFloatBits(cost)) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "balanced KMeans requires finite centroid distance differences");
        }
        return BucketMove{row_id, nearest, cost};
    };

    Vector<BucketMove> moves(allocator);
    for (uint32_t i = 0; i < count; ++i) {
        const auto source = labels[i];
        if (sizes[source] > quota(source)) {
            moves.push_back(cheapest_move(i));
        }
    }
    const auto more_expensive = [](const BucketMove& left, const BucketMove& right) {
        return left.cost == right.cost ? left.row > right.row : left.cost > right.cost;
    };
    std::make_heap(moves.begin(), moves.end(), more_expensive);
    while (not available.empty()) {
        std::pop_heap(moves.begin(), moves.end(), more_expensive);
        const auto move = moves.back();
        moves.pop_back();
        const auto source = labels[move.row];
        if (sizes[source] == quota(source)) {
            continue;
        }
        const int32_t target = move.target;
        if (sizes[target] == quota(target)) {
            // With fixed centroids, removing a destination can only increase the cost.
            // Stale heap entries are lower bounds until they reach the top.
            moves.push_back(cheapest_move(move.row));
            std::push_heap(moves.begin(), moves.end(), more_expensive);
            continue;
        }
        labels[move.row] = target;
        --sizes[source];
        if (++sizes[target] == quota(target)) {
            std::erase(available, target);
        }
    }
}

Vector<int32_t>
train_lloyd(const TrainingRows& rows,
            int32_t iterations,
            uint32_t k,
            uint64_t seed,
            Allocator* allocator,
            float* centroids) {
    KMeansCluster model(rows.Dim(), allocator);
    std::mt19937_64 rng(seed);
    // Merge partial sums as workers finish. Retaining one k-by-d buffer
    // for every block of 1,024 rows would grow with the dataset.
    auto labels = model.Run(k,
                            rows,
                            iterations,
                            nullptr,
                            false,
                            1e-6F,
                            KMeansInitMethod::KMEANS_PLUS_PLUS,
                            static_cast<uint32_t>(rng()),
                            /*deterministic_reduction=*/false);
    std::copy_n(model.k_centroids_, static_cast<uint64_t>(k) * rows.Dim(), centroids);
    return labels;
}

Result
train(const TrainingRows& rows,
      uint64_t k,
      uint64_t seed,
      Allocator* allocator,
      int32_t epochs,
      int32_t iterations) {
    const uint64_t count = rows.Count();
    const uint64_t dim = rows.Dim();
    if (allocator == nullptr || epochs <= 0 || iterations <= 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "balanced KMeans requires an allocator and positive iterations");
    }
    if (k == 0 || k > count) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "balanced KMeans requires 1 <= k <= count");
    }
    constexpr auto max_int = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    constexpr auto max_values =
        static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(float);
    // Keep the supported FP32 input shape and KMeans' signed 32-bit row counts.
    if (count > max_int || dim == 0 || dim > max_int / 2 || count > max_values / dim) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            "balanced KMeans row count or dimension is outside the supported range");
    }
    // KMeans indexes reseeded centroids with signed 32-bit offsets.
    if (k > 1 && k < count && k > (max_int + 1) / dim) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "balanced KMeans centroid offsets are outside the supported range");
    }
    // Centroids are means of the input rows. Bound their norms along with the
    // input norms to leave room for squared distances in FP32 during training.
    constexpr float max_norm_squared = std::numeric_limits<float>::max() / 8.0F;
    Vector<float> scratch(dim, allocator);
    for (uint64_t i = 0; i < count; ++i) {
        rows.Read(i, scratch.data());
        const float* row = scratch.data();
        const float norm_squared = FP32ComputeIP(row, row, dim);
        if (not IsFiniteFloatBits(norm_squared) || norm_squared > max_norm_squared) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "balanced KMeans requires finite rows within the FP32 L2 range");
        }
    }
    Result result{Vector<int32_t>(count, 0, allocator), Vector<float>(k * dim, 0.0F, allocator)};
    auto& [labels, centroids] = result;
    if (k == count) {
        std::iota(labels.begin(), labels.end(), 0);
        rows.ReadRows(0, count, centroids.data());
        return result;
    }
    if (k > 1) {
        // Match the existing KMeans HGraph crossover.
        if (k < 10000) {
            labels = train_e_means(rows, epochs, k, seed, allocator, centroids.data());
        } else {
            labels = train_lloyd(rows, iterations, k, seed, allocator, centroids.data());
        }
        rebalance(rows, centroids.data(), k, allocator, labels);
    }
    // Recompute the means after moves, including the single-cluster case.
    std::fill(centroids.begin(), centroids.end(), 0.0F);
    for (uint64_t i = 0; i < count; ++i) {
        rows.Read(i, scratch.data());
        auto* center = centroids.data() + labels[i] * dim;
        for (uint64_t j = 0; j < dim; ++j) {
            center[j] += scratch[j];
        }
    }
    for (uint64_t c = 0; c < k; ++c) {
        const uint64_t quota = count / k + static_cast<uint64_t>(c < count % k);
        const auto size = static_cast<float>(quota);
        for (uint64_t j = 0; j < dim; ++j) {
            centroids[c * dim + j] /= size;
        }
    }
    return result;
}
}  // namespace balanced_kmeans

Vector<int32_t>
balanced_kmeans_partition(const float* data,
                          uint64_t count,
                          uint64_t dim,
                          uint64_t k,
                          uint64_t seed,
                          Allocator* allocator) {
    if (dim > INT32_MAX) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid balanced KMeans dimension");
    }
    const uint64_t stride = dim * sizeof(float);
    TrainingRows rows(
        data, count, static_cast<int32_t>(dim), DataTypes::DATA_TYPE_FLOAT, stride, count * stride);
    return balanced_kmeans::train(rows, k, seed, allocator).labels;
}

tl::expected<std::vector<std::vector<int64_t>>, Error>
balanced_kmeans_partition(uint64_t d,
                          uint64_t n,
                          const float* x,
                          const BalancedKMeansPartitionParams& params) {
    if (d == 0 || params.bucket_size == 0) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT, "dimension and bucket_size must be positive"));
    }
    if (n == 0) {
        return std::vector<std::vector<int64_t>>{};
    }

    try {
        const uint64_t k =
            n / params.bucket_size + static_cast<uint64_t>(n % params.bucket_size != 0);
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        const auto labels = balanced_kmeans_partition(x, n, d, k, params.seed, allocator.get());
        std::vector<std::vector<int64_t>> buckets(k);
        for (uint64_t j = 0; j < k; ++j) {
            buckets[j].reserve(n / k + static_cast<uint64_t>(j < n % k));
        }
        for (uint64_t row = 0; row < n; ++row) {
            buckets[static_cast<uint64_t>(labels[row])].push_back(static_cast<int64_t>(row));
        }
        return buckets;
    } catch (const VsagException& e) {
        return tl::unexpected(e.error_);
    } catch (const std::exception& e) {
        return tl::unexpected(Error(ErrorType::INTERNAL_ERROR, e.what()));
    }
}

}  // namespace vsag
