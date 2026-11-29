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

#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/kmeans_cluster.h"
#include "simd/fp32_simd.h"
#include "utils/float_utils.h"
#include "vsag/utils.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

class BalancedPartitioner {
public:
    // Reuse the same KMeansCluster for training at each split.
    BalancedPartitioner(
        const float* data, uint64_t count, uint64_t dim, uint64_t seed, Allocator* allocator)
        : data_(data),
          dim_(dim),
          rng_(seed),
          kmeans_(static_cast<int32_t>(dim), allocator),
          ids_(count, allocator),
          scores_(count, allocator),
          training_(allocator) {
        std::iota(ids_.begin(), ids_.end(), uint32_t{0});
    }

    void
    Split(uint64_t begin, uint64_t end, uint64_t leaves, int32_t first_label, int32_t* labels) {
        if (leaves == 1) {
            for (uint64_t i = begin; i < end; ++i) {
                labels[ids_[i]] = first_label;
            }
            return;
        }

        const uint64_t count = end - begin;
        const uint64_t left_leaves = (leaves + 1) / 2;
        // Give the left child its share of the base quota and the first extra rows.
        const uint64_t left_count =
            count / leaves * left_leaves + std::min(count % leaves, left_leaves);
        const uint64_t mid = begin + left_count;

        const float* training_data = this->get_training_data(begin, end);
        // Train the two centroids used to score the split.
        kmeans_.Run(2,
                    training_data,
                    count,
                    /*iter=*/25,
                    /*err=*/nullptr,
                    /*use_mse_for_convergence=*/false,
                    /*threshold=*/1e-6F,
                    KMeansInitMethod::KMEANS_PLUS_PLUS,
                    static_cast<uint32_t>(rng_()),
                    /*deterministic_reduction=*/true);

        const float* left = kmeans_.k_centroids_;
        const float* right = left + dim_;
        for (uint64_t i = begin; i < end; ++i) {
            const uint32_t id = ids_[i];
            const float* row = training_data + (i - begin) * dim_;
            // Choose the rows for which assigning left instead of right costs the least.
            const float score =
                FP32ComputeL2Sqr(row, left, dim_) - FP32ComputeL2Sqr(row, right, dim_);
            if (not IsFiniteFloatBits(score)) {
                throw VsagException(
                    ErrorType::INVALID_ARGUMENT,
                    "balanced KMeans requires finite centroid distance differences");
            }
            scores_[id] = score;
        }

        using DifferenceType = Vector<uint32_t>::difference_type;
        std::nth_element(ids_.begin() + static_cast<DifferenceType>(begin),
                         ids_.begin() + static_cast<DifferenceType>(mid),
                         ids_.begin() + static_cast<DifferenceType>(end),
                         [this](uint32_t a, uint32_t b) {
                             if (scores_[a] == scores_[b]) {
                                 return a < b;
                             }
                             return scores_[a] < scores_[b];
                         });

        this->Split(begin, mid, left_leaves, first_label, labels);
        this->Split(mid,
                    end,
                    leaves - left_leaves,
                    first_label + static_cast<int32_t>(left_leaves),
                    labels);
    }

private:
    const float*
    get_training_data(uint64_t begin, uint64_t end) {
        if (end - begin == ids_.size()) {
            return data_;
        }
        const uint64_t values = (end - begin) * dim_;
        if (training_.size() < values) {
            training_.resize(values);
        }
        for (uint64_t i = begin; i < end; ++i) {
            std::copy_n(data_ + ids_[i] * dim_, dim_, training_.data() + (i - begin) * dim_);
        }
        return training_.data();
    }

    const float* const data_;
    const uint64_t dim_;
    std::mt19937_64 rng_;
    KMeansCluster kmeans_;
    Vector<uint32_t> ids_;
    Vector<float> scores_;
    Vector<float> training_;
};

}  // namespace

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
    // KMeans uses signed 32-bit counts and some signed 32-bit centroid offsets.
    if (count > max_int || dim == 0 || dim > max_int / 2 || count > max_values / dim) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            "balanced KMeans row count or dimension is outside the supported range");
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

    Vector<int32_t> labels(count, 0, allocator);
    if (k == 1) {
        return labels;
    }
    if (k == count) {
        std::iota(labels.begin(), labels.end(), int32_t{0});
        return labels;
    }
    BalancedPartitioner partitioner(data, count, dim, seed, allocator);
    partitioner.Split(0, count, k, 0, labels.data());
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
