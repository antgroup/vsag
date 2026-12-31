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

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "vsag/allocator.h"
#include "vsag/bitset.h"
#include "vsag/errors.h"
#include "vsag/expected.hpp"

namespace vsag {

/// One RPT partition whose storage is backed by a VSAG Allocator.
using RPTPartitionBucket = std::vector<int64_t, AllocatorWrapper<int64_t>>;
/// RPT partitions whose outer and inner storage are backed by the same VSAG Allocator.
using RPTPartitionResult = std::vector<RPTPartitionBucket, AllocatorWrapper<RPTPartitionBucket>>;

/**
 * @brief Performs k-means clustering on the given data.
 *
 * This function applies the k-means clustering algorithm to partition the input
 * data into `k` clusters. The algorithm iteratively assigns data points to clusters
 * and updates the cluster centroids.
 *
 * @param d The dimensionality of the data points.
 * @param n The number of data points.
 * @param k The number of clusters.
 * @param x Pointer to the input data array of size `n * d`.
 * @param centroids Pre-allocated output array to store the centroid of each cluster, of size `k * d`.
 * @param dis_type The type of distance metric to use, specified as a string ("l2", "cosine", "ip").
 * @return float The final quantization error (sum of squared distances to the nearest centroid).
 */
float
kmeans_clustering(uint64_t d,
                  uint64_t n,
                  uint64_t k,
                  const float* x,
                  float* centroids,
                  const std::string& dis_type);

/**
 * @brief Filters a set of vectors based on a distance threshold.
 *
 * This function calculates the L2 distance between entries in the base and query sets and
 * filters out those pairs for which the distance exceeds a given threshold.
 *
 * @param dim The dimensionality of the vectors.
 * @param nb The number of base vectors.
 * @param base Pointer to the array containing base vectors of size `nb * dim`.
 * @param query Pointer to the query vector of size `dim`.
 * @param threshold The distance threshold for filtering.
 * @return BitsetPtr A pointer to a bitset indicating which base vectors have not been filtered out.
 */
BitsetPtr
l2_and_filtering(int64_t dim, int64_t nb, const float* base, const float* query, float threshold);

/**
 * @brief Computes the recall of k-nearest neighbors (k-NN) search results.
 *
 * This function computes how many of the retrieved nearest neighbors in the result set
 * match the true nearest neighbors from the given ground truth mapping.
 *
 * @param base Pointer to the array containing base vectors.
 * @param id_map Pointer to the ground truth id mapping.
 * @param base_num The number of base vectors.
 * @param query Pointer to the query vector.
 * @param data_dim The dimensionality of the vectors.
 * @param result_ids Pointer to the result id array from the k-NN search.
 * @param result_size The size of the result set, equal to K.
 * @return float The recall value of the k-NN search results.
 */
float
knn_search_recall(const float* base,
                  const int64_t* id_map,
                  int64_t base_num,
                  const float* query,
                  int64_t data_dim,
                  const int64_t* result_ids,
                  int64_t result_size);

/**
 * @brief Computes the recall of a range search based on a given threshold.
 *
 * This function assesses how many of the base vectors are correctly included or excluded
 * from the result set by comparing to a given set of result ids.
 *
 * @param base Pointer to the array containing base vectors.
 * @param base_ids Pointer to the base vector ids.
 * @param num_base The number of base vectors.
 * @param query Pointer to the query vector.
 * @param dim The dimensionality of the vectors.
 * @param result_ids Pointer to the result id array from the range search.
 * @param result_size The size of the result set.
 * @param threshold The distance threshold used in the range search.
 * @return float The recall value of the range search results.
 */
float
range_search_recall(const float* base,
                    const int64_t* base_ids,
                    int64_t num_base,
                    const float* query,
                    int64_t dim,
                    const int64_t* result_ids,
                    int64_t result_size,
                    float threshold);

/**
 * @brief Configuration for random projection tree (RPT) partitioning.
 */
struct RPTPartitionParams {
    /// Target bucket size L: every partition holds at most L vectors.
    /// Must be positive; zero is rejected with INVALID_ARGUMENT.
    uint64_t bucket_size{1000};

    /// Upper bound on the tree depth. When zero, projection splits are disabled and the input
    /// IDs are returned in contiguous, size-balanced chunks; locality is not guaranteed. When
    /// reached at a positive depth, the remaining vectors are split into chunks of nearly equal
    /// size in the current permutation order, preserving the size guarantees.
    uint64_t max_depth{64};

    /// Random seed. The same input, parameters, and seed always produce the same partitions.
    /// Node directions are derived from the seed and node position, so changing only the
    /// input size or bucket size does not provide an independent random partition; use a
    /// different seed when an independent partition is required.
    uint64_t seed{0};
};

/**
 * @brief Partitions vectors into near-uniform buckets using a random projection tree.
 *
 * The vectors are recursively split along random projection directions. Each node is assigned
 * the number of leaves it must produce, and the cut rank is chosen to divide those target leaves
 * between its children. The cut is generally not the projection median, and no additional
 * random threshold offset is used. Given `n > 0` vectors and a target bucket size `L`, let
 * `K = ceil(n / L)`. The result satisfies:
 *   - the number of partitions equals `K`;
 *   - every partition holds either `floor(n / K)` or `ceil(n / K)` vectors;
 *   - consequently, every partition holds at most `L` vectors, and when `n >= L`, every
 *     partition holds at least `floor(L / 2)` vectors and the ratio between the largest and
 *     smallest partition never exceeds 2.
 *
 * The locality behavior assumes Euclidean geometry. For cosine similarity, L2-normalize
 * the input vectors before calling this function; unit-normalized vectors have equivalent
 * cosine and Euclidean neighborhood orderings.
 *
 * @param d The dimensionality of the vectors, must be positive.
 * @param n The number of vectors. `n == 0` yields an empty result.
 * @param x Pointer to the input array of size `n * d`. It is owned by the caller and is
 *          neither modified nor retained after the call returns.
 * @param params Partitioning configuration, see RPTPartitionParams.
 * @return The vector ids (indices into `x`) of each partition, or an error when the
 *         arguments are invalid (`d == 0`, `bucket_size == 0`, or `x == nullptr` with
 *         `n > 0`).
 */
tl::expected<std::vector<std::vector<int64_t>>, Error>
rpt_partition(uint64_t d, uint64_t n, const float* x, const RPTPartitionParams& params);

/**
 * @brief Allocator-aware overload of rpt_partition.
 *
 * Both the outer result and every partition use the supplied allocator. The allocator must
 * outlive the returned result.
 *
 * @param allocator Allocator used for the returned outer and inner vectors. Must not be null.
 */
tl::expected<RPTPartitionResult, Error>
rpt_partition(
    uint64_t d, uint64_t n, const float* x, const RPTPartitionParams& params, Allocator* allocator);

/**
 * @brief Configuration for balanced k-means partitioning.
 */
struct BalancedKMeansPartitionParams {
    /// Maximum number of vectors in a bucket. Must be positive.
    uint64_t bucket_size{1000};

    /// Seed for centroid initialization and E-Means batch shuffling.
    uint64_t seed{0};
};

/**
 * @brief Partitions dense FP32 vectors into near-uniform buckets.
 *
 * For `n > 0`, computes `K = ceil(n / params.bucket_size)` and returns K nonempty buckets.
 * For 1 < K < n, training uses three passes of capacity-biased E-Means below
 * 10,000 buckets and Lloyd otherwise. Quota repair moves rows in order of squared L2
 * migration cost until all quotas are met. Each input row occurs exactly once, and
 * each bucket contains either `floor(n / K)` or `ceil(n / K)` rows. When
 * `1 < K < n`, the maximum centroid offset `K * d - 1` must fit in an `int32_t`.
 *
 * @param d Dimensionality of the vectors. Must be positive.
 * @param n Number of vectors. Zero yields an empty result.
 * @param x Caller-owned pointer to `n * d` contiguous float values in row-major
 *          order. The input is read only during the call. May be null if `n == 0`.
 * @param params Bucket size limit and random seed.
 * @return Buckets of zero-based input row indices, or an error. Zero dimension,
 *         zero bucket size, a null pointer for nonempty input, and data outside
 *         the supported FP32 L2 training range yield INVALID_ARGUMENT.
 */
tl::expected<std::vector<std::vector<int64_t>>, Error>
balanced_kmeans_partition(uint64_t d,
                          uint64_t n,
                          const float* x,
                          const BalancedKMeansPartitionParams& params);

}  // namespace vsag
