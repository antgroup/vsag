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

#include <immintrin.h>

#include "d2_simd.h"
#include "utils/half_input.h"
namespace vsag::d2 {
namespace {
void
Project(const uint16_t* packed, const float* centered, float* z, int d, int D) {
    for (int k = 0; k < D; k += 64) {
        __m512 a[2][4] = {};
        auto h = packed + k * d;
        for (int j = 0; j < d; j++) {
            auto yy = _mm512_set1_ps(centered[j]);
            for (int l = 0; l < 4; l++)
                a[j & 1][l] = _mm512_fmadd_ps(
                    yy,
                    _mm512_cvtph_ps(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h + 64 * j + 16 * l))),
                    a[j & 1][l]);
        }
        for (int l = 0; l < 4; l++)
            _mm512_storeu_ps(z + k + 16 * l, _mm512_add_ps(a[0][l], a[1][l]));
    }
}
int
Dot(const uint8_t* p, const int8_t* qc, int D) {
    auto sum = _mm512_setzero_si512();
    for (int k = 0; k < D; k += 64)
        sum = _mm512_dpbusd_epi32(sum, _mm512_loadu_si512(p + k), _mm512_loadu_si512(qc + k));
    return _mm512_reduce_add_epi32(sum);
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
    auto acc = _mm512_setzero_ps();
    for (int k = 0; k < d; k += 64) {
        auto tmp = _mm512_setzero_ps();
        for (int l = k; l < k + 64; l += 16) {
            auto h = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + l))));
            auto a = _mm512_loadu_ps(centered + l);
            tmp = _mm512_fmadd_ps(a, h, tmp);
        }
        acc = _mm512_fmadd_ps(tmp, _mm512_set1_ps(half_input::FP16ToFloat(scales[k / 64])), acc);
    }

    auto dot = _mm512_setzero_ps();
    for (int k = 0; k < D; k += 16) {
        auto h = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(cp + k))),
            _mm512_set1_epi32(128)));
        dot = _mm512_fmadd_ps(h, _mm512_loadu_ps(z + k), dot);
    }
    return _mm512_reduce_add_ps(_mm512_fmadd_ps(dot, _mm512_set1_ps(scale), acc));
}
}  // namespace
const Kernels&
VnniKernels() {
    static const Kernels k{Project, Dot, Rerank};
    return k;
}

}  // namespace vsag::d2
