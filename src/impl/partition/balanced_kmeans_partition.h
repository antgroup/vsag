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

#include <cstdint>
#include <utility>

#include "container_types.h"

namespace vsag {

namespace balanced_kmeans {

using BucketPair = std::pair<int32_t, int32_t>;

// Fill exact quotas and return additional bucket pairs suggested by the moves.
Vector<BucketPair>
rebalance(const float* data,
          uint64_t dim,
          const float* centroids,
          uint64_t k,
          Allocator* allocator,
          Vector<int32_t>& labels);

// Refine an already balanced assignment, preserving each bucket's size.
void
refine_partition(const float* data,
                 uint64_t dim,
                 uint64_t k,
                 Allocator* allocator,
                 const Vector<BucketPair>& migration_pairs,
                 Vector<int32_t>& labels,
                 uint64_t max_rounds = 5);

}  // namespace balanced_kmeans

/**
 * @brief Trains k centroids with squared L2 distance and balances their row assignments.
 *
 * @param data Caller-owned pointer to `count * dim` contiguous float values in row-major
 *             order. Read only during the call.
 * @param count Number of rows. Must be positive.
 * @param dim Number of dimensions. Must be positive.
 * @param k Number of partitions in `[1, count]`.
 * @param seed Random seed used to derive the centroid initialization seed.
 * @param allocator Allocator for the training buffers and labels. Must be non-null and
 *                  outlive the returned labels.
 * @return One label in `[0, k)` per input row. Every label occurs `floor(count / k)`
 *         or `ceil(count / k)` times.
 * @throws VsagException with INVALID_ARGUMENT for invalid sizes, null pointers,
 *         or data outside the supported FP32 L2 range.
 */
Vector<int32_t>
balanced_kmeans_partition(const float* data,
                          uint64_t count,
                          uint64_t dim,
                          uint64_t k,
                          uint64_t seed,
                          Allocator* allocator);

}  // namespace vsag
