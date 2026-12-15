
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

#include "impl/blas/blas_function.h"
#include "metric_type.h"
#include "simd/simd.h"
#include "typing.h"

namespace vsag {

// Keep the original arithmetic backends and operation ordering for each path.
struct CentroidResidualTransform {
    static inline void
    Subtract(const float* input, const float* centroid, float* output, uint64_t dim) {
        for (uint64_t i = 0; i < dim; ++i) {
            output[i] = input[i] - centroid[i];
        }
    }

    static inline void
    SubtractSIMD(const float* input, const float* centroid, float* output, uint64_t dim) {
        FP32Sub(input, centroid, output, dim);
    }

    static inline void
    SubtractBLAS(float* input_output, const float* centroid, int32_t dim) {
        BlasFunction::Saxpy(dim, -1.0, centroid, 1, input_output, 1);
    }
};

struct ResidualBias {
    static inline float
    Query(const float* query, const float* centroid, uint64_t dim, MetricType metric) {
        return FromCentroidIP(FP32ComputeIP(query, centroid, dim), metric);
    }

    static inline float
    FromCentroidIP(float bias, MetricType metric) {
        if (metric == MetricType::METRIC_TYPE_L2SQR) {
            bias *= 2;
        }
        return bias;
    }

    // Preserve the negative persisted bias of decoded residuals.
    static inline float
    DecodedVector(const float* centroid, const float* decoded, uint64_t dim) {
        return -2 * FP32ComputeIP(centroid, decoded, dim) - FP32ComputeIP(centroid, centroid, dim);
    }

    // Split RaBitQ uses the original residual norm, not a decoded vector.
    static inline float
    OriginalVector(const float* input, const float* residual, uint64_t dim) {
        return FP32ComputeIP(residual, residual, dim) - FP32ComputeIP(input, input, dim);
    }

    static inline void
    SubtractQuery(float* distances, uint64_t count, float bias) {
        for (uint64_t i = 0; i < count; ++i) {
            distances[i] -= bias;
        }
    }
};

}  // namespace vsag
