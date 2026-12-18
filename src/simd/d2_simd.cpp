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

#include "d2_simd.h"

#include "simd_status.h"
#include "utils/half_input.h"
namespace vsag::d2 {
namespace {
void
Project(const uint16_t* packed, const float* centered, float* z, int d, int D) {
    for (int k = 0; k < D; k += 64) {
        float sums[2][64] = {};
        for (int j = 0; j < d; ++j) {
            const auto* row = packed + k * d + j * 64;
            for (int l = 0; l < 64; ++l)
                sums[j & 1][l] += centered[j] * half_input::FP16ToFloat(row[l]);
        }
        for (int l = 0; l < 64; ++l) z[k + l] = sums[0][l] + sums[1][l];
    }
}
int
Dot(const uint8_t* p, const int8_t* qc, int D) {
    int sum = 0;
    for (int k = 0; k < D; ++k) sum += p[k] * qc[k];
    return sum;
}
float
Rerank(const int8_t* p,
       const uint16_t* scales,
       const float* centered,
       const uint8_t* cp,
       const float* z,
       float scale,
       int d,
       int D) {
    float acc = 0;
    for (int k = 0; k < d; k += 64) {
        float block = 0;
        for (int l = k; l < k + 64; ++l) block += centered[l] * p[l];
        acc += block * half_input::FP16ToFloat(scales[k / 64]);
    }
    float dot = 0;
    for (int k = 0; k < D; ++k) dot += (int(cp[k]) - 128) * z[k];
    return acc + scale * dot;
}
}  // namespace
const Kernels&
ScalarKernels() {
    static const Kernels k{Project, Dot, Rerank};
    return k;
}
#ifdef ENABLE_PIPNN_AVX512_VNNI
const Kernels&
VnniKernels();
#endif
const Kernels&
GetKernels() {
#ifdef ENABLE_PIPNN_AVX512_VNNI
    static const auto& kernels = SimdStatus::SupportAVX512VNNI() ? VnniKernels() : ScalarKernels();
    return kernels;
#else
    return ScalarKernels();
#endif
}

}  // namespace vsag::d2
