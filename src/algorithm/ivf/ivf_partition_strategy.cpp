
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

#include <algorithm>
#include <cstring>
#include <random>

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

uint64_t
IVFPartitionStrategy::ResidualsForTrain(const float* datas,
                                        int64_t count,
                                        Vector<float>& residuals) {
    if (count <= 0) {
        residuals.clear();
        return 0;
    }
    const auto buckets = this->ClassifyDatasForTrain(datas, count);
    const auto vectors = static_cast<uint64_t>(count);
    const auto buckets_per_data = buckets.size() / vectors;
    const auto dim = static_cast<uint64_t>(dim_);
    Vector<float> centroid(dim, allocator_);
    // The further rows first, while the first ones cannot have overwritten `datas`.
    Vector<float> further(allocator_);
    for (uint64_t i = 0; i < vectors; ++i) {
        const auto* own = buckets.data() + i * buckets_per_data;
        for (uint64_t j = 1; j < buckets_per_data; ++j) {
            if (own[j] >= 0 and own[j] != own[0]) {
                this->GetCentroid(own[j], centroid);
                further.resize(further.size() + dim);
                CentroidResidualTransform::SubtractSIMD(
                    datas + i * dim, centroid.data(), further.data() + further.size() - dim, dim);
            }
        }
    }
    residuals.resize(vectors * dim);
    uint64_t rows = 0;
    for (uint64_t i = 0; i < vectors; ++i) {
        const auto bucket = buckets[i * buckets_per_data];
        if (bucket >= 0) {
            this->GetCentroid(bucket, centroid);
            CentroidResidualTransform::SubtractSIMD(
                datas + i * dim, centroid.data(), residuals.data() + rows * dim, dim);
            ++rows;
        }
    }
    residuals.resize(rows * dim);
    if (further.empty()) {
        return rows;
    }
    residuals.insert(residuals.end(), further.begin(), further.end());
    rows += further.size() / dim;
    std::mt19937 generator(47);
    for (uint64_t row = rows - 1; row > 0; --row) {
        const uint64_t other = generator() % (row + 1);
        if (other != row) {
            std::swap_ranges(residuals.data() + row * dim,
                             residuals.data() + (row + 1) * dim,
                             residuals.data() + other * dim);
        }
    }
    return rows;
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
