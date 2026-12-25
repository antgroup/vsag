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

#include <cstring>

#include "d2_simd.h"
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
    auto load_word = [](const void* p) {
        int t;
        std::memcpy(&t, p, 4);
        return t;
    };
    for (int k = 0; k < D; k += 64) {
        __m512i a[4] = {};
        for (int j = 0; j < d; j += 4) {
            auto b = _mm512_set1_epi32(load_word(yq + j));
            for (int h = 0; h < 4; h++)
                a[h] =
                    _mm512_dpbusd_epi32(a[h], _mm512_loadu_si512(mat + k * d + j * 64 + h * 64), b);
        }
        for (int h = 0; h < 4; h++)
            _mm512_storeu_ps(
                z + k + h * 16,
                _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_sub_epi32(a[h], _mm512_set1_epi32(offset))),
                    _mm512_mul_ps(_mm512_set1_ps(ys), _mm512_loadu_ps(steps + k + h * 16))));
    }
}
int
Dot4(const uint8_t* p, const int8_t* q, int bytes) {
    auto sum = _mm512_setzero_si512();
    auto mask = _mm512_set1_epi8(15);
    for (int k = 0; k < bytes; k += 64) {
        auto b = _mm512_loadu_si512(p + k);
        sum = _mm512_dpbusd_epi32(sum, b & mask, _mm512_loadu_si512(q + 2 * k));
        sum = _mm512_dpbusd_epi32(
            sum, _mm512_srli_epi16(b, 4) & mask, _mm512_loadu_si512(q + 2 * k + 64));
    }
    return _mm512_reduce_add_epi32(sum);
}
int
Dot(const uint8_t* p, const int8_t* qc, int D) {
    auto sum = _mm512_setzero_si512();
    for (int k = 0; k < D; k += 64)
        sum = _mm512_dpbusd_epi32(sum, _mm512_loadu_si512(p + k), _mm512_loadu_si512(qc + k));
    return _mm512_reduce_add_epi32(sum);
}
}  // namespace
const Kernels&
VnniKernels() {
    static const Kernels k{Project, Dot4, Dot};
    return k;
}

}  // namespace vsag::d2
