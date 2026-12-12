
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

namespace vsag {

// C = A * B^T
static inline __attribute__((always_inline)) void
ComputeCentroidDots(const float* A, const float* B, float* C, int64_t M, int64_t N, int64_t K) {
    BlasFunction::Sgemm(BlasFunction::ColMajor,
                        BlasFunction::Trans,
                        BlasFunction::NoTrans,
                        static_cast<int32_t>(N),
                        static_cast<int32_t>(M),
                        static_cast<int32_t>(K),
                        1.0F,
                        B,
                        static_cast<int32_t>(K),
                        A,
                        static_cast<int32_t>(K),
                        0.0F,
                        C,
                        static_cast<int32_t>(N));
}

}  // namespace vsag
