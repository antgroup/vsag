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
#include <utility>

#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/kmeans_cluster.h"
#include "simd/fp32_simd.h"
#include "utils/float_utils.h"
#include "vsag/utils.h"
#include "vsag_exception.h"

namespace vsag {
namespace balanced_kmeans {
namespace {

struct BucketMove {
    uint32_t row;
    int32_t target;
    float cost;
};

void
add_migration_pairs(Vector<BucketPair>& pairs,
                    const float* row,
                    const float* centroids,
                    uint64_t dim,
                    uint64_t k,
                    int32_t source,
                    int32_t target) {
    pairs.emplace_back(std::minmax(source, target));
    // Swapping the moved row with a member of a third bucket can turn a direct
    // source -> target move into source -> intermediate -> target.
    int32_t intermediate = -1;
    float best = std::numeric_limits<float>::max();
    for (int32_t bucket = 0; bucket < static_cast<int32_t>(k); ++bucket) {
        if (bucket == source || bucket == target) {
            continue;
        }
        const float distance = FP32ComputeL2Sqr(row, centroids + bucket * dim, dim);
        if (distance < best) {
            intermediate = bucket;
            best = distance;
        }
    }
    if (intermediate >= 0) {
        pairs.emplace_back(std::minmax(intermediate, target));
    }
}

}  // namespace

Vector<BucketPair>
rebalance(const float* data,
          uint64_t dim,
          const float* centroids,
          uint64_t k,
          Allocator* allocator,
          Vector<int32_t>& labels) {
    const uint64_t count = labels.size();
    const uint64_t base_quota = count / k;
    const uint64_t extra = count % k;
    const auto quota = [&](uint64_t bucket) { return base_quota + (bucket < extra); };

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
    Vector<BucketPair> pairs(allocator);
    if (available.empty()) {
        return pairs;
    }

    const auto cheapest_move = [&](uint32_t row_id) {
        const float* row = data + row_id * dim;
        int32_t nearest = available.front();
        float distance =
            FP32ComputeL2Sqr(row, centroids + static_cast<uint64_t>(nearest) * dim, dim);
        for (uint64_t i = 1; i < available.size(); ++i) {
            const int32_t bucket = available[i];
            const float next =
                FP32ComputeL2Sqr(row, centroids + static_cast<uint64_t>(bucket) * dim, dim);
            if (next < distance) {
                nearest = bucket;
                distance = next;
            }
        }
        const float cost = distance - FP32ComputeL2Sqr(row, centroids + labels[row_id] * dim, dim);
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
        add_migration_pairs(pairs, data + move.row * dim, centroids, dim, k, source, target);
        labels[move.row] = target;
        --sizes[source];
        if (++sizes[target] == quota(target)) {
            std::erase(available, target);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    return pairs;
}

namespace {

struct Bucket {
    Bucket(uint64_t dim, Allocator* allocator) : rows(allocator), centroid(dim, allocator) {
    }

    Vector<uint32_t> rows;
    Vector<float> centroid;
    double sse{0};
};

// Keep the mean in double precision for the SSE comparison, using FP32 for SIMD scoring.
void
recompute_centroid(const float* data, Bucket& bucket, Vector<double>& mean) {
    const uint64_t dim = mean.size();
    std::fill(mean.begin(), mean.end(), 0.0);
    for (const auto row : bucket.rows) {
        const float* point = data + row * dim;
        for (uint64_t j = 0; j < dim; ++j) {
            mean[j] += point[j];
        }
    }
    for (uint64_t j = 0; j < dim; ++j) {
        mean[j] /= static_cast<double>(bucket.rows.size());
        bucket.centroid[j] = static_cast<float>(mean[j]);
    }
    bucket.sse = 0;
    for (const auto row : bucket.rows) {
        const float* point = data + row * dim;
        for (uint64_t j = 0; j < dim; ++j) {
            const double delta = point[j] - mean[j];
            bucket.sse += delta * delta;
        }
    }
}

Vector<BucketPair>
build_candidate_pairs(const Vector<Bucket>& buckets,
                      const Vector<BucketPair>& migration_pairs,
                      Allocator* allocator) {
    constexpr uint64_t neighbor_count = 8;
    const auto k = static_cast<int32_t>(buckets.size());
    const uint64_t dim = buckets.front().centroid.size();
    Vector<BucketPair> pairs(migration_pairs, allocator);
    Vector<std::pair<float, int32_t>> distances(allocator);
    for (int32_t a = 0; a < k; ++a) {
        distances.clear();
        for (int32_t b = 0; b < k; ++b) {
            if (a != b) {
                const float distance =
                    FP32ComputeL2Sqr(buckets[a].centroid.data(), buckets[b].centroid.data(), dim);
                distances.emplace_back(distance, b);
            }
        }
        if (distances.size() > neighbor_count) {
            std::nth_element(
                distances.begin(), distances.begin() + neighbor_count, distances.end());
            distances.resize(neighbor_count);
        }
        for (const auto& neighbor : distances) {
            pairs.emplace_back(std::minmax(a, neighbor.second));
        }
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    return pairs;
}

// Reuse candidate storage across all pairs. The current buckets stay intact until
// the proposed split has been evaluated against its own means.
class PairRefiner {
public:
    PairRefiner(const float* data, uint64_t dim, Allocator* allocator)
        : data_(data),
          mean_(dim, allocator),
          scores_(allocator),
          left_(dim, allocator),
          right_(dim, allocator) {
    }

    void
    Recompute(Bucket& bucket) {
        recompute_centroid(data_, bucket, mean_);
    }

    bool
    Refine(Bucket& a, Bucket& b) {
        scores_.clear();
        const uint64_t dim = mean_.size();
        for (const auto* bucket : {&a, &b}) {
            for (const auto row : bucket->rows) {
                const float* point = data_ + row * dim;
                const float score = FP32ComputeL2Sqr(point, a.centroid.data(), dim) -
                                    FP32ComputeL2Sqr(point, b.centroid.data(), dim);
                scores_.emplace_back(score, row);
            }
        }
        // The lowest |a| distance differences minimize the fixed-centroid pair cost.
        const auto middle = scores_.begin() + static_cast<std::ptrdiff_t>(a.rows.size());
        if (*std::max_element(scores_.begin(), middle) <=
            *std::min_element(middle, scores_.end())) {
            return false;
        }
        std::nth_element(scores_.begin(), middle, scores_.end());
        left_.rows.clear();
        right_.rows.clear();
        for (auto it = scores_.begin(); it != scores_.end(); ++it) {
            (it < middle ? left_ : right_).rows.push_back(it->second);
        }
        Recompute(left_);
        Recompute(right_);
        if (left_.sse + right_.sse >= a.sse + b.sse) {
            return false;
        }
        std::swap(a, left_);
        std::swap(b, right_);
        return true;
    }

private:
    const float* data_;
    Vector<double> mean_;
    Vector<std::pair<float, uint32_t>> scores_;
    Bucket left_;
    Bucket right_;
};

}  // namespace

void
refine_partition(const float* data,
                 uint64_t dim,
                 uint64_t k,
                 Allocator* allocator,
                 const Vector<BucketPair>& migration_pairs,
                 Vector<int32_t>& labels,
                 uint64_t max_rounds) {
    Vector<Bucket> buckets(allocator);
    buckets.reserve(k);
    for (uint64_t i = 0; i < k; ++i) {
        buckets.emplace_back(dim, allocator);
    }
    for (uint32_t row = 0; row < labels.size(); ++row) {
        buckets[labels[row]].rows.push_back(row);
    }
    PairRefiner refiner(data, dim, allocator);
    double sse = 0;
    for (auto& bucket : buckets) {
        refiner.Recompute(bucket);
        sse += bucket.sse;
    }
    for (uint64_t round = 0; round < max_rounds && sse > 0; ++round) {
        const auto pairs = build_candidate_pairs(buckets, migration_pairs, allocator);
        bool changed = false;
        for (const auto& [a, b] : pairs) {
            changed |= refiner.Refine(buckets[a], buckets[b]);
        }
        const double previous = sse;
        sse = 0;
        for (const auto& bucket : buckets) {
            sse += bucket.sse;
        }
        if (not changed || previous - sse < 1e-5 * previous) {
            break;
        }
    }
    for (uint64_t i = 0; i < k; ++i) {
        for (const auto row : buckets[i].rows) {
            labels[row] = static_cast<int32_t>(i);
        }
    }
}

}  // namespace balanced_kmeans

Vector<int32_t>
balanced_kmeans_partition(const float* data,
                          uint64_t count,
                          uint64_t dim,
                          uint64_t k,
                          uint64_t seed,
                          Allocator* allocator) {
    if (data == nullptr || allocator == nullptr) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "balanced KMeans requires data and an allocator");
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
    for (uint64_t i = 0; i < count; ++i) {
        const float* row = data + i * dim;
        const float norm_squared = FP32ComputeIP(row, row, dim);
        if (not IsFiniteFloatBits(norm_squared) || norm_squared > max_norm_squared) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "balanced KMeans requires finite rows within the FP32 L2 range");
        }
    }

    if (k == 1) {
        return {count, 0, allocator};
    }
    if (k == count) {
        Vector<int32_t> labels(count, allocator);
        std::iota(labels.begin(), labels.end(), int32_t{0});
        return labels;
    }
    std::mt19937_64 rng(seed);
    KMeansCluster kmeans(static_cast<int32_t>(dim), allocator);
    auto labels = kmeans.Run(static_cast<uint32_t>(k),
                             data,
                             count,
                             /*iter=*/25,
                             /*err=*/nullptr,
                             /*use_mse_for_convergence=*/false,
                             /*threshold=*/1e-6F,
                             KMeansInitMethod::KMEANS_PLUS_PLUS,
                             static_cast<uint32_t>(rng()),
                             /*deterministic_reduction=*/true);
    const auto pairs =
        balanced_kmeans::rebalance(data, dim, kmeans.k_centroids_, k, allocator, labels);
    balanced_kmeans::refine_partition(data, dim, k, allocator, pairs, labels);
    return labels;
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
