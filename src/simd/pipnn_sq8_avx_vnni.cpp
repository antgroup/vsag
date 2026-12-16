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

#include <cstdint>

#include "pipnn_sq8_common.h"

namespace vsag::pipnn_simd::detail {

namespace {

__attribute__((always_inline)) inline int32_t
hsum256_i32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

int32_t
sq8_dot_1x1_avx_vnni(const uint8_t* a, const int8_t* b_i8, uint64_t dim_pad32) {
    __m256i acc = _mm256_setzero_si256();
    for (uint64_t k = 0; k < dim_pad32; k += 32) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_i8 + k));
        acc = _mm256_dpbusd_epi32(acc, va, vb);
    }
    return hsum256_i32(acc);
}

int32_t
sq8_dot_1x1_raw_b_avx_vnni(const uint8_t* a, const uint8_t* b_u8, uint64_t dim_pad32) {
    const __m256i flip = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256i acc = _mm256_setzero_si256();
    for (uint64_t k = 0; k < dim_pad32; k += 32) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k));
        const __m256i vb =
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_u8 + k)), flip);
        acc = _mm256_dpbusd_epi32(acc, va, vb);
    }
    return hsum256_i32(acc);
}

void
sq8_dot_4x2_avx_vnni(const uint8_t* const a[4],
                     const int8_t* const b_i8[2],
                     uint64_t dim_pad32,
                     int32_t out[4][2]) {
    __m256i c[4][2];
    for (auto& row : c) {
        row[0] = _mm256_setzero_si256();
        row[1] = _mm256_setzero_si256();
    }
    for (uint64_t k = 0; k < dim_pad32; k += 32) {
        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_i8[0] + k));
        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_i8[1] + k));
        for (uint32_t r = 0; r < 4; ++r) {
            const __m256i ar = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[r] + k));
            c[r][0] = _mm256_dpbusd_epi32(c[r][0], ar, b0);
            c[r][1] = _mm256_dpbusd_epi32(c[r][1], ar, b1);
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        out[r][0] = hsum256_i32(c[r][0]);
        out[r][1] = hsum256_i32(c[r][1]);
    }
}

struct avx_vnni_backend {
    static constexpr bool SIGNED_B = true;
    static constexpr uint64_t COL_TILE = 2;
    static constexpr uint64_t PAD_ALIGN = 32;
    using AccType = int32_t;
    using BPtr = const int8_t*;

    static int32_t
    Dot1x1(const uint8_t* a, const int8_t* b, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_avx_vnni(a, b, pad);
    }

    static int32_t
    Dot1x1RawB(const uint8_t* a, const uint8_t* b_u8, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_raw_b_avx_vnni(a, b_u8, pad);
    }

    static void
    Dot4xN(const uint8_t* const a[4],
           const int8_t* const b[2],
           uint64_t /*dim*/,
           uint64_t pad,
           int32_t out[4][2]) {
        sq8_dot_4x2_avx_vnni(a, b, pad, out);
    }
};

}  // namespace

namespace avx_vnni {

PIPNN_CONSTINIT const Sq8OverlayDispatch OVERLAY = make_generic_sq8_overlay<avx_vnni_backend>();

}  // namespace avx_vnni

}  // namespace vsag::pipnn_simd::detail
