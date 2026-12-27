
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

#include "ivf_partition_strategy.h"

#include <cstring>

#include "residual_transform.h"

namespace vsag {

float
IVFPartitionStrategy::ComputeResidualCentroidIP(BucketIdType bucket_id,
                                                const float* query,
                                                Allocator* scratch_allocator) {
    Vector<float> centroid(dim_, scratch_allocator);
    GetCentroid(bucket_id, centroid);
    return FP32ComputeIP(query, centroid.data(), dim_);
}

void
IVFPartitionStrategy::GetResidual(
    uint64_t n, const float* x, float* residuals, float* centroids, BucketIdType* assign) {
    // TODO: Directly implement c = a - b.
    std::memcpy(residuals, x, sizeof(float) * n * dim_);
    for (uint64_t i = 0; i < n; ++i) {
        BucketIdType bucket_id = assign[i];
        CentroidResidualTransform::SubtractBLAS(
            residuals + i * dim_, centroids + bucket_id * dim_, static_cast<int32_t>(dim_));
    }
}

}  // namespace vsag
