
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

#include "rabitq_simd.h"

namespace vsag::avx512 {

// All 16 signed inner products for four coordinates, indexed by a code nibble.
// Keep the lookup in registers and the query in FP32.
static inline __m512
binary_ip_table(const float* query) {
    const auto sign = _mm512_set1_epi32(INT32_MIN);
    const auto signed_value = [sign](float value, __mmask16 negative) {
        const auto bits = _mm512_castps_si512(_mm512_set1_ps(value));
        return _mm512_castsi512_ps(_mm512_mask_xor_epi32(bits, negative, bits, sign));
    };
    const auto lo = _mm512_add_ps(signed_value(query[0], 0x5555), signed_value(query[1], 0x3333));
    const auto hi = _mm512_add_ps(signed_value(query[2], 0x0F0F), signed_value(query[3], 0x00FF));
    return _mm512_add_ps(lo, hi);
}

void
RaBitQFloatBinaryIPBatch32(
    const float* query, const uint8_t* block, uint64_t dim, float inv_sqrt_d, float* results) {
    __m512 lo[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    __m512 hi[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    for (uint64_t d = 0; d < dim; d += 8, block += 32) {
        const auto low_table = binary_ip_table(query + d);
        const auto high_table = binary_ip_table(query + d + 4);
        for (uint64_t i = 0; i < 2; ++i) {
            const auto* bytes = reinterpret_cast<const __m128i*>(block + i * 16);
            const auto indices = _mm512_cvtepu8_epi32(_mm_loadu_si128(bytes));
            // VPERMPS takes only the low four bits of each index.
            lo[i] = _mm512_add_ps(lo[i], _mm512_permutexvar_ps(indices, low_table));
            hi[i] = _mm512_add_ps(hi[i],
                                  _mm512_permutexvar_ps(_mm512_srli_epi32(indices, 4), high_table));
        }
    }
    const auto scale = _mm512_set1_ps(inv_sqrt_d);
    for (uint64_t i = 0; i < 2; ++i) {
        _mm512_storeu_ps(results + i * 16, _mm512_mul_ps(_mm512_add_ps(lo[i], hi[i]), scale));
    }
}

}  // namespace vsag::avx512
