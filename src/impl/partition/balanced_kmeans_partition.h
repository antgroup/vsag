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

#include "container_types.h"
#include "metric_type.h"
#include "utils/training_rows.h"

namespace vsag {

namespace balanced_kmeans {

struct Result {
    Vector<int32_t> labels;
    Vector<float> centroids;
};

// Labels use exact quotas. Centroids are the means of the final groups.
Result
train(const TrainingRows& rows,
      uint64_t k,
      uint64_t seed,
      Allocator* allocator,
      int32_t epochs = 3,
      int32_t iterations = 25);

// Lloyd training for 10,000 or more clusters, where KMeansCluster finds centroids
// through HGraph. Writes k * dim centroids and returns labels before quota repair.
Vector<int32_t>
train_lloyd(const TrainingRows& rows,
            int32_t iterations,
            uint32_t k,
            uint64_t seed,
            Allocator* allocator,
            float* centroids);

// Move excess rows to buckets with spare capacity until all quotas are met.
void
rebalance(const TrainingRows& rows,
          const float* centroids,
          uint64_t k,
          Allocator* allocator,
          Vector<int32_t>& labels,
          MetricType metric = MetricType::METRIC_TYPE_L2SQR);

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
