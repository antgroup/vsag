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

namespace vsag::d2 {
namespace {
void
Project(const uint8_t* mat,
        const int8_t* yq,
        const float* steps,
        float ys,
        int offset,
        float* z,
        int d,
        int D) {
    for (int k = 0; k < D; k++) {
        int sum = -offset;
        for (int j = 0; j < d; j++)
            sum += yq[j] * mat[(k / 64) * 64 * d + (j / 4) * 256 + (k % 64) * 4 + j % 4];
        z[k] = sum * (ys * steps[k]);
    }
}
int
Dot4(const uint8_t* p, const int8_t* q, int bytes) {
    int sum = 0;
    for (int k = 0; k < bytes; k += 64)
        for (int i = 0; i < 64; i++)
            sum += (p[k + i] & 15) * q[2 * k + i] + (p[k + i] >> 4) * q[2 * k + 64 + i];
    return sum;
}
int
Dot(const uint8_t* p, const int8_t* qc, int D) {
    int sum = 0;
    for (int k = 0; k < D; ++k) sum += p[k] * qc[k];
    return sum;
}
}  // namespace
const Kernels&
ScalarKernels() {
    static const Kernels k{Project, Dot4, Dot};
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
