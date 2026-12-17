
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
#include "simd/int8_simd.h"
#include "simd/kernels/rabitq_pack.h"
#include "simd/rabitq_lane.h"
#include "simd/rabitq_refine_simd.h"
#if defined(ENABLE_AVX512)
#include <immintrin.h>

#include "simd/kernels/kernels.h"
#include "simd/traits/simd_traits_avx512.h"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "kernels/local_sq_compute.h"
#include "pipnn_filter.h"
#include "pipnn_ip_tile.h"
#include "simd.h"
#include "simd/kernels/hamming_compute.h"
#include "sq4_local_simd.h"
#include "sq8_local_simd.h"

namespace vsag::avx512 {

namespace {

#if defined(ENABLE_AVX512)
// Expand one bit from each plane into the three low bits of each byte.
template <typename Mask>
inline __m256i
DecodeThreeBitIndices(const uint8_t* code, uint64_t plane_bytes) {
    Mask high, middle, low;
    std::memcpy(&high, code, sizeof(Mask));
    std::memcpy(&middle, code + plane_bytes, sizeof(Mask));
    std::memcpy(&low, code + 2 * plane_bytes, sizeof(Mask));
    return _mm256_ternarylogic_epi32(_mm256_maskz_set1_epi8(high, 4),
                                     _mm256_maskz_set1_epi8(middle, 2),
                                     _mm256_maskz_set1_epi8(low, 1),
                                     0xFE);  // high | middle | low
}

inline void
AccumulatePostingBlock(float* dists, __m512i ids, __m512 values, __m512 weight, __mmask16 active) {
    alignas(64) float deltas[16];
    alignas(64) uint32_t indices[16];
    _mm512_store_ps(deltas, _mm512_mul_ps(values, weight));
    _mm512_store_si512(indices, ids);
    const auto count = static_cast<uint32_t>(__builtin_popcount(active));
    for (uint32_t lane = 0; lane < count; ++lane) {
        dists[indices[lane]] += deltas[lane];
    }
}

constexpr std::array<uint64_t, 256>
MakeCompactSupplementBitExpandLut() {
    std::array<uint64_t, 256> result{};
    for (uint64_t value = 0; value < result.size(); ++value) {
        for (uint64_t lane = 0; lane < 8U; ++lane) {
            result[value] |= ((value >> lane) & 1ULL) << (lane * 8U);
        }
    }
    return result;
}

constexpr auto kCompactSupplementBitExpandLut = MakeCompactSupplementBitExpandLut();

inline __m128i
ExpandCompactSupplementTopBits(const uint8_t* plane, uint64_t group, uint32_t bit) {
    const uint64_t low = kCompactSupplementBitExpandLut[plane[group * 2U]] << bit;
    const uint64_t high = kCompactSupplementBitExpandLut[plane[group * 2U + 1U]] << bit;
    return _mm_set_epi64x(static_cast<int64_t>(high), static_cast<int64_t>(low));
}

inline void
DecodeCompactSupplementChunk(const uint8_t* packed, uint32_t bits, __m128i* values) {
    const auto low_four_mask = _mm_set1_epi8(0x0F);
    const auto low_six_mask = _mm_set1_epi8(0x3F);
    const auto part0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
    const auto part1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + 16U));
    if (bits == 5U) {
        values[0] = _mm_and_si128(part0, low_four_mask);
        values[1] = _mm_and_si128(_mm_srli_epi16(part0, 4), low_four_mask);
        values[2] = _mm_and_si128(part1, low_four_mask);
        values[3] = _mm_and_si128(_mm_srli_epi16(part1, 4), low_four_mask);
        for (uint64_t group = 0; group < 4U; ++group) {
            values[group] = _mm_or_si128(values[group],
                                         ExpandCompactSupplementTopBits(packed + 32U, group, 4U));
        }
        return;
    }

    const auto part2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + 32U));
    values[0] = _mm_and_si128(part0, low_six_mask);
    values[1] = _mm_and_si128(part1, low_six_mask);
    values[2] = _mm_and_si128(part2, low_six_mask);
    values[3] =
        _mm_or_si128(_mm_and_si128(_mm_srli_epi16(part0, 6), _mm_set1_epi8(0x03)),
                     _mm_or_si128(_mm_and_si128(_mm_srli_epi16(part1, 4), _mm_set1_epi8(0x0C)),
                                  _mm_and_si128(_mm_srli_epi16(part2, 2), _mm_set1_epi8(0x30))));
    if (bits == 7U) {
        for (uint64_t group = 0; group < 4U; ++group) {
            values[group] = _mm_or_si128(values[group],
                                         ExpandCompactSupplementTopBits(packed + 48U, group, 6U));
        }
    }
}

inline void
PackCompactSupplementChunk(const uint8_t* scalar_codes, uint8_t* packed, uint32_t bits) {
    __m128i values[4];
    for (uint64_t group = 0; group < 4U; ++group) {
        values[group] =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(scalar_codes + group * 16U));
    }

    if (bits == 5U) {
        const auto low_mask = _mm_set1_epi8(0x0F);
        const auto part0 = _mm_or_si128(_mm_and_si128(values[0], low_mask),
                                        _mm_slli_epi16(_mm_and_si128(values[1], low_mask), 4));
        const auto part1 = _mm_or_si128(_mm_and_si128(values[2], low_mask),
                                        _mm_slli_epi16(_mm_and_si128(values[3], low_mask), 4));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(packed), part0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(packed + 16U), part1);
    } else {
        const auto low_mask = _mm_set1_epi8(0x3F);
        const auto part0 =
            _mm_or_si128(_mm_and_si128(values[0], low_mask),
                         _mm_slli_epi16(_mm_and_si128(values[3], _mm_set1_epi8(0x03)), 6));
        const auto part1 =
            _mm_or_si128(_mm_and_si128(values[1], low_mask),
                         _mm_slli_epi16(_mm_and_si128(values[3], _mm_set1_epi8(0x0C)), 4));
        const auto part2 =
            _mm_or_si128(_mm_and_si128(values[2], low_mask),
                         _mm_slli_epi16(_mm_and_si128(values[3], _mm_set1_epi8(0x30)), 2));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(packed), part0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(packed + 16U), part1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(packed + 32U), part2);
    }

    if (bits == 5U or bits == 7U) {
        const uint32_t top_bit = bits - 1U;
        const auto values512 = _mm512_loadu_si512(reinterpret_cast<const void*>(scalar_codes));
        const auto bit_mask =
            _mm512_set1_epi8(static_cast<char>(static_cast<uint8_t>(1U << top_bit)));
        const uint64_t top_plane =
            static_cast<uint64_t>(_mm512_test_epi8_mask(values512, bit_mask));
        std::memcpy(packed + (bits == 5U ? 32U : 48U), &top_plane, sizeof(top_plane));
    }
}
#endif

}  // namespace

float
L2Sqr(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* float_vec1 = (float*)pVect1v;
    auto* float_vec2 = (float*)pVect2v;
    uint64_t dim = *((uint64_t*)qty_ptr);
    return avx512::FP32ComputeL2Sqr(float_vec1, float_vec2, dim);
}

float
InnerProduct(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* float_vec1 = (float*)pVect1v;
    auto* float_vec2 = (float*)pVect2v;
    uint64_t dim = *((uint64_t*)qty_ptr);
    return avx512::FP32ComputeIP(float_vec1, float_vec2, dim);
}

float
InnerProductDistance(const void* pVect1, const void* pVect2, const void* qty_ptr) {
    return 1.0f - avx512::InnerProduct(pVect1, pVect2, qty_ptr);
}

float
INT8L2Sqr(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* pVect1 = (int8_t*)pVect1v;
    auto* pVect2 = (int8_t*)pVect2v;
    auto qty = *((uint64_t*)qty_ptr);
    return avx512::INT8ComputeL2Sqr(pVect1, pVect2, qty);
}

float
INT8InnerProduct(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* pVect1 = (int8_t*)pVect1v;
    auto* pVect2 = (int8_t*)pVect2v;
    auto qty = *((uint64_t*)qty_ptr);
    return avx512::INT8ComputeIP(pVect1, pVect2, qty);
}

float
INT8InnerProductDistance(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    return -avx512::INT8InnerProduct(pVect1v, pVect2v, qty_ptr);
}

void
PQDistanceFloat256(const void* single_dim_centers, float single_dim_val, void* result) {
#if defined(ENABLE_AVX512)
    simd::PQDistanceFloat256Impl<simd::SimdTraits<simd::Avx512Tag>>(
        single_dim_centers, single_dim_val, result, &avx2::PQDistanceFloat256);
#else
    return avx2::PQDistanceFloat256(single_dim_centers, single_dim_val, result);
#endif
}

void
Prefetch(const void* data) {
    avx2::Prefetch(data);
}

#if defined(ENABLE_AVX512)
namespace {
void
ComputeFourByFour(const float* const* old_rows,
                  const float* const* new_rows,
                  float* out,
                  uint64_t stride) {
    __m512 sums[4][4]{};
    for (uint64_t d = 0; d < PIPNN_TILE_DIM; d += 16) {
        __m512 incoming[4];
        for (int j = 0; j < 4; ++j) {
            incoming[j] = _mm512_loadu_ps(new_rows[j] + d);
        }
        for (int i = 0; i < 4; ++i) {
            const auto old = _mm512_loadu_ps(old_rows[i] + d);
            for (int j = 0; j < 4; ++j) {
                sums[i][j] = _mm512_fmadd_ps(old, incoming[j], sums[i][j]);
            }
        }
    }
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            out[j * stride + i] = _mm512_reduce_add_ps(sums[i][j]);
        }
    }
}

// A leftover column previously used FP32ComputeIP, which sums four independent
// accumulators in dimension order. Preserve its rounding at the top-k boundary.
void
ComputeFourByOne(const float* const* old_rows, const float* incoming, float* out) {
    __m512 sums[4][4]{};
    for (uint64_t d = 0; d < PIPNN_TILE_DIM; d += 64) {
        for (int lane = 0; lane < 4; ++lane) {
            const auto query = _mm512_loadu_ps(incoming + d + lane * 16);
            for (int i = 0; i < 4; ++i) {
                const auto old = _mm512_loadu_ps(old_rows[i] + d + lane * 16);
                sums[i][lane] = _mm512_fmadd_ps(old, query, sums[i][lane]);
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        auto sum = sums[i][0];
        for (int lane = 1; lane < 4; ++lane) {
            sum = _mm512_add_ps(sum, sums[i][lane]);
        }
        out[i] = _mm512_reduce_add_ps(sum);
    }
}
}  // namespace

uint64_t
ComputePiPNNOldRowTiles960(const float* const* rows,
                           const uint32_t* members,
                           uint64_t old_count,
                           uint64_t new_count,
                           float* dots) {
    const auto stride = old_count + new_count;
    uint64_t first = 0;
    for (; first + 4 <= old_count; first += 4) {
        const float* old_rows[4];
        for (int i = 0; i < 4; ++i) {
            old_rows[i] = rows[members[first + i]];
        }
        uint64_t j = 0;
        for (; j + 4 <= new_count; j += 4) {
            const float* new_rows[4];
            for (int k = 0; k < 4; ++k) {
                new_rows[k] = rows[members[old_count + j + k]];
            }
            ComputeFourByFour(old_rows, new_rows, dots + j * stride + first, stride);
        }
        for (; j < new_count; ++j) {
            ComputeFourByOne(old_rows, rows[members[old_count + j]], dots + j * stride + first);
        }
    }
    return first;
}
#endif

float
FP32ComputeIP(const float* RESTRICT query, const float* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::ComputeIPImpl<simd::SimdTraits<simd::Avx512Tag>, /*Unroll=*/4>(
        query, codes, dim, &avx2::FP32ComputeIP);
#else
    return avx2::FP32ComputeIP(query, codes, dim);
#endif
}

float
FP32ComputeL2Sqr(const float* RESTRICT query, const float* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::ComputeL2SqrImpl<simd::SimdTraits<simd::Avx512Tag>, /*Unroll=*/4>(
        query, codes, dim, &avx2::FP32ComputeL2Sqr);
#else
    return avx2::FP32ComputeL2Sqr(query, codes, dim);
#endif
}

void
FP32SparseAccumulate(float* RESTRICT dists,
                     const uint16_t* RESTRICT ids,
                     const float* RESTRICT vals,
                     float query_val,
                     uint32_t num) {
#if defined(ENABLE_AVX512)
    constexpr uint32_t SIMD_WIDTH = 16;
    uint32_t j = 0;

    __m512 q_weight_vec = _mm512_set1_ps(query_val);

    for (; j + 2 * SIMD_WIDTH <= num; j += 2 * SIMD_WIDTH) {
        _mm_prefetch(reinterpret_cast<const char*>(&vals[j + 128]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&ids[j + 128]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&vals[j + 144]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&ids[j + 144]), _MM_HINT_T0);

        __m512 vals0 = _mm512_loadu_ps(&vals[j]);
        __m512i ids0 =
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j])));

        __m512 vals1 = _mm512_loadu_ps(&vals[j + SIMD_WIDTH]);
        __m512i ids1 = _mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j + SIMD_WIDTH])));

        AccumulatePostingBlock(dists, ids0, vals0, q_weight_vec, 0xffffU);

        AccumulatePostingBlock(dists, ids1, vals1, q_weight_vec, 0xffffU);
    }

    for (; j + SIMD_WIDTH <= num; j += SIMD_WIDTH) {
        __m512 vals_vec = _mm512_loadu_ps(&vals[j]);
        __m512i ids_vec =
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j])));
        AccumulatePostingBlock(dists, ids_vec, vals_vec, q_weight_vec, 0xffffU);
    }

    if (j < num) {
        __mmask16 mask = (1u << (num - j)) - 1;
        __m512 vals_vec = _mm512_maskz_loadu_ps(mask, &vals[j]);
        __m512i ids_vec = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, &ids[j]));
        AccumulatePostingBlock(dists, ids_vec, vals_vec, q_weight_vec, mask);
    }
#else
    return avx2::FP32SparseAccumulate(dists, ids, vals, query_val, num);
#endif
}

void
FP32ComputeIPBatch4(const float* RESTRICT query,
                    uint64_t dim,
                    const float* RESTRICT codes1,
                    const float* RESTRICT codes2,
                    const float* RESTRICT codes3,
                    const float* RESTRICT codes4,
                    float& result1,
                    float& result2,
                    float& result3,
                    float& result4) {
#if defined(ENABLE_AVX512)
    simd::ComputeBatch4Impl<simd::SimdTraits<simd::Avx512Tag>, simd::Batch4Kind::IP>(
        query,
        dim,
        codes1,
        codes2,
        codes3,
        codes4,
        result1,
        result2,
        result3,
        result4,
        &avx2::FP32ComputeIPBatch4);
#else
    return avx2::FP32ComputeIPBatch4(
        query, dim, codes1, codes2, codes3, codes4, result1, result2, result3, result4);
#endif
}

void
FP32ComputeL2SqrBatch4(const float* RESTRICT query,
                       uint64_t dim,
                       const float* RESTRICT codes1,
                       const float* RESTRICT codes2,
                       const float* RESTRICT codes3,
                       const float* RESTRICT codes4,
                       float& result1,
                       float& result2,
                       float& result3,
                       float& result4) {
#if defined(ENABLE_AVX512)
    simd::ComputeBatch4Impl<simd::SimdTraits<simd::Avx512Tag>, simd::Batch4Kind::L2>(
        query,
        dim,
        codes1,
        codes2,
        codes3,
        codes4,
        result1,
        result2,
        result3,
        result4,
        &avx2::FP32ComputeL2SqrBatch4);
#else
    return avx::FP32ComputeL2SqrBatch4(
        query, dim, codes1, codes2, codes3, codes4, result1, result2, result3, result4);
#endif
}

void
FP32Sub(const float* x, const float* y, float* z, uint64_t dim) {
#if defined(ENABLE_AVX512)
    simd::BinaryOpImpl<simd::SimdTraits<simd::Avx512Tag>, simd::BinaryOp::Sub>(
        x, y, z, dim, &avx2::FP32Sub);
#else
    return avx2::FP32Sub(x, y, z, dim);
#endif
}

void
FP32Add(const float* x, const float* y, float* z, uint64_t dim) {
#if defined(ENABLE_AVX512)
    simd::BinaryOpImpl<simd::SimdTraits<simd::Avx512Tag>, simd::BinaryOp::Add>(
        x, y, z, dim, &avx2::FP32Add);
#else
    return avx2::FP32Add(x, y, z, dim);
#endif
}

void
FP32Mul(const float* x, const float* y, float* z, uint64_t dim) {
#if defined(ENABLE_AVX512)
    simd::BinaryOpImpl<simd::SimdTraits<simd::Avx512Tag>, simd::BinaryOp::Mul>(
        x, y, z, dim, &avx2::FP32Mul);
#else
    return avx2::FP32Mul(x, y, z, dim);
#endif
}

void
FP32Div(const float* x, const float* y, float* z, uint64_t dim) {
#if defined(ENABLE_AVX512)
    simd::BinaryOpImpl<simd::SimdTraits<simd::Avx512Tag>, simd::BinaryOp::Div>(
        x, y, z, dim, &avx2::FP32Div);
#else
    return avx2::FP32Div(x, y, z, dim);
#endif
}

float
FP32ReduceAdd(const float* x, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::ReduceAddImpl<simd::SimdTraits<simd::Avx512Tag>>(x, dim, &avx2::FP32ReduceAdd);
#else
    return sse::FP32ReduceAdd(x, dim);
#endif
}

#if defined(ENABLE_AVX512)
__inline __m512i __attribute__((__always_inline__))
load_16_short(const uint16_t* data) {
    __m256i bf16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data));
    __m512i bf32 = _mm512_cvtepu16_epi32(bf16);
    return _mm512_slli_epi32(bf32, 16);
}
#endif

float
INT8ComputeIP(const int8_t* __restrict query, const int8_t* __restrict codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::Int8ComputeIPImpl<simd::Int8Traits<simd::Avx512Int8Tag>>(
        query, codes, dim, &avx2::INT8ComputeIP);
#else
    return avx2::INT8ComputeIP(query, codes, dim);
#endif
}

float
INT8ComputeL2Sqr(const int8_t* RESTRICT query, const int8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::Int8ComputeL2SqrImpl<simd::Int8Traits<simd::Avx512Int8Tag>>(
        query, codes, dim, &avx2::INT8ComputeL2Sqr);
#else
    return avx2::INT8ComputeL2Sqr(query, codes, dim);
#endif
}

float
BF16ComputeIP(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::HalfComputeIPImpl<simd::BF16Traits<simd::Avx512BF16Tag>>(
        query, codes, dim, &avx2::BF16ComputeIP);
#else
    return avx2::BF16ComputeIP(query, codes, dim);
#endif
}

float
BF16ComputeL2Sqr(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::HalfComputeL2SqrImpl<simd::BF16Traits<simd::Avx512BF16Tag>>(
        query, codes, dim, &avx2::BF16ComputeL2Sqr);
#else
    return avx2::BF16ComputeL2Sqr(query, codes, dim);
#endif
}

float
FP16ComputeIP(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::HalfComputeIPImpl<simd::FP16Traits<simd::Avx512FP16Tag>>(
        query, codes, dim, &avx2::FP16ComputeIP);
#else
    return avx2::FP16ComputeIP(query, codes, dim);
#endif
}

float
FP16ComputeL2Sqr(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::HalfComputeL2SqrImpl<simd::FP16Traits<simd::Avx512FP16Tag>>(
        query, codes, dim, &avx2::FP16ComputeL2Sqr);
#else
    return avx2::FP16ComputeL2Sqr(query, codes, dim);
#endif
}

void
FP16SparseAccumulate(float* RESTRICT dists,
                     const uint16_t* RESTRICT ids,
                     const uint16_t* RESTRICT vals,
                     float query_val,
                     uint32_t num) {
#if defined(ENABLE_AVX512)
    constexpr uint32_t SIMD_WIDTH = 16;
    uint32_t j = 0;

    __m512 q_weight_vec = _mm512_set1_ps(query_val);

    for (; j + 2 * SIMD_WIDTH <= num; j += 2 * SIMD_WIDTH) {
        _mm_prefetch(reinterpret_cast<const char*>(&vals[j + 128]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&ids[j + 128]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&vals[j + 144]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&ids[j + 144]), _MM_HINT_T0);

        __m512 vals0 =
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&vals[j])));
        __m512i ids0 =
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j])));

        __m512 vals1 = _mm512_cvtph_ps(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&vals[j + SIMD_WIDTH])));
        __m512i ids1 = _mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j + SIMD_WIDTH])));

        AccumulatePostingBlock(dists, ids0, vals0, q_weight_vec, 0xffffU);

        AccumulatePostingBlock(dists, ids1, vals1, q_weight_vec, 0xffffU);
    }

    for (; j + SIMD_WIDTH <= num; j += SIMD_WIDTH) {
        __m512 vals_vec =
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&vals[j])));
        __m512i ids_vec =
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j])));
        AccumulatePostingBlock(dists, ids_vec, vals_vec, q_weight_vec, 0xffffU);
    }

    if (j < num) {
        __mmask16 mask = (1u << (num - j)) - 1;
        __m512 vals_vec = _mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mask, &vals[j]));
        __m512i ids_vec = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, &ids[j]));
        AccumulatePostingBlock(dists, ids_vec, vals_vec, q_weight_vec, mask);
    }
#else
    return avx2::FP16SparseAccumulate(dists, ids, vals, query_val, num);
#endif
}

float
SQ8ComputeIP(const float* RESTRICT query,
             const uint8_t* RESTRICT codes,
             const float* RESTRICT lower_bound,
             const float* RESTRICT diff,
             uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ8ComputeIPImpl<simd::SQ8Traits<simd::Avx512SQ8Tag>>(
        query, codes, lower_bound, diff, dim, &avx2::SQ8ComputeIP);
#else
    return avx2::SQ8ComputeIP(query, codes, lower_bound, diff, dim);
#endif
}

float
SQ8ComputeL2Sqr(const float* RESTRICT query,
                const uint8_t* RESTRICT codes,
                const float* RESTRICT lower_bound,
                const float* RESTRICT diff,
                uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ8ComputeL2SqrImpl<simd::SQ8Traits<simd::Avx512SQ8Tag>>(
        query, codes, lower_bound, diff, dim, &avx2::SQ8ComputeL2Sqr);
#else
    return avx2::SQ8ComputeL2Sqr(query, codes, lower_bound, diff, dim);
#endif
}

void
SQ8ComputeL2SqrBatch4(const float* query,
                      const uint8_t* codes1,
                      const uint8_t* codes2,
                      const uint8_t* codes3,
                      const uint8_t* codes4,
                      const float* lower_bound,
                      const float* diff,
                      uint64_t dim,
                      float& dist1,
                      float& dist2,
                      float& dist3,
                      float& dist4) {
#if defined(ENABLE_AVX512)
    simd::SQ8ComputeL2SqrBatch4Impl<simd::SQ8Traits<simd::Avx512SQ8Tag>>(query,
                                                                         codes1,
                                                                         codes2,
                                                                         codes3,
                                                                         codes4,
                                                                         lower_bound,
                                                                         diff,
                                                                         dim,
                                                                         dist1,
                                                                         dist2,
                                                                         dist3,
                                                                         dist4,
                                                                         &avx2::SQ8ComputeL2Sqr);
#else
    dist1 = avx2::SQ8ComputeL2Sqr(query, codes1, lower_bound, diff, dim);
    dist2 = avx2::SQ8ComputeL2Sqr(query, codes2, lower_bound, diff, dim);
    dist3 = avx2::SQ8ComputeL2Sqr(query, codes3, lower_bound, diff, dim);
    dist4 = avx2::SQ8ComputeL2Sqr(query, codes4, lower_bound, diff, dim);
#endif
}

void
SQ8ComputeIPBatch4(const float* query,
                   const uint8_t* codes1,
                   const uint8_t* codes2,
                   const uint8_t* codes3,
                   const uint8_t* codes4,
                   const float* lower_bound,
                   const float* diff,
                   uint64_t dim,
                   float& dist1,
                   float& dist2,
                   float& dist3,
                   float& dist4) {
#if defined(ENABLE_AVX512)
    simd::SQ8ComputeIPBatch4Impl<simd::SQ8Traits<simd::Avx512SQ8Tag>>(query,
                                                                      codes1,
                                                                      codes2,
                                                                      codes3,
                                                                      codes4,
                                                                      lower_bound,
                                                                      diff,
                                                                      dim,
                                                                      dist1,
                                                                      dist2,
                                                                      dist3,
                                                                      dist4,
                                                                      &avx2::SQ8ComputeIP);
#else
    dist1 = avx2::SQ8ComputeIP(query, codes1, lower_bound, diff, dim);
    dist2 = avx2::SQ8ComputeIP(query, codes2, lower_bound, diff, dim);
    dist3 = avx2::SQ8ComputeIP(query, codes3, lower_bound, diff, dim);
    dist4 = avx2::SQ8ComputeIP(query, codes4, lower_bound, diff, dim);
#endif
}

float
SQ8ComputeCodesIP(const uint8_t* RESTRICT codes1,
                  const uint8_t* RESTRICT codes2,
                  const float* RESTRICT lower_bound,
                  const float* RESTRICT diff,
                  uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ8ComputeCodesIPImpl<simd::SQ8Traits<simd::Avx512SQ8Tag>>(
        codes1, codes2, lower_bound, diff, dim, &avx2::SQ8ComputeCodesIP);
#else
    return avx2::SQ8ComputeCodesIP(codes1, codes2, lower_bound, diff, dim);
#endif
}

void
SQ8ComputeCodesL2SqrBatch4(const uint8_t* source,
                           const uint8_t* const* targets,
                           const float* lower_bound,
                           const float* diff,
                           uint64_t dim,
                           float* distances) {
#if defined(ENABLE_AVX512)
    simd::SQ8ComputeL2SqrBatch4Impl<simd::SQ8Traits<simd::Avx512SQ8Tag>>(
        source,
        targets[0],
        targets[1],
        targets[2],
        targets[3],
        lower_bound,
        diff,
        dim,
        distances[0],
        distances[1],
        distances[2],
        distances[3],
        &avx2::SQ8ComputeCodesL2Sqr);
#else
    for (uint64_t i = 0; i < 4; ++i)
        distances[i] = avx2::SQ8ComputeCodesL2Sqr(source, targets[i], lower_bound, diff, dim);
#endif
}

float
SQ8ComputeCodesL2Sqr(const uint8_t* RESTRICT codes1,
                     const uint8_t* RESTRICT codes2,
                     const float* RESTRICT lower_bound,
                     const float* RESTRICT diff,
                     uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ8ComputeCodesL2SqrImpl<simd::SQ8Traits<simd::Avx512SQ8Tag>>(
        codes1, codes2, lower_bound, diff, dim, &avx2::SQ8ComputeCodesL2Sqr);
#else
    return avx2::SQ8ComputeCodesL2Sqr(codes1, codes2, lower_bound, diff, dim);
#endif
}

void
SQ8SparseAccumulate(float* RESTRICT dists,
                    const uint16_t* RESTRICT ids,
                    const uint8_t* RESTRICT vals,
                    float query_val,
                    uint32_t num) {
#if defined(ENABLE_AVX512)
    constexpr uint32_t SIMD_WIDTH = 16;
    uint32_t j = 0;

    __m512 q_weight_vec = _mm512_set1_ps(query_val);

    for (; j + 2 * SIMD_WIDTH <= num; j += 2 * SIMD_WIDTH) {
        _mm_prefetch(reinterpret_cast<const char*>(&vals[j + 128]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&ids[j + 128]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&vals[j + 144]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(&ids[j + 144]), _MM_HINT_T0);

        __m512 vals0 = _mm512_cvtepi32_ps(
            _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&vals[j]))));
        __m512i ids0 =
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j])));

        __m512 vals1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(&vals[j + SIMD_WIDTH]))));
        __m512i ids1 = _mm512_cvtepu16_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j + SIMD_WIDTH])));

        AccumulatePostingBlock(dists, ids0, vals0, q_weight_vec, 0xffffU);

        AccumulatePostingBlock(dists, ids1, vals1, q_weight_vec, 0xffffU);
    }

    for (; j + SIMD_WIDTH <= num; j += SIMD_WIDTH) {
        __m512 vals_vec = _mm512_cvtepi32_ps(
            _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(&vals[j]))));
        __m512i ids_vec =
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&ids[j])));
        AccumulatePostingBlock(dists, ids_vec, vals_vec, q_weight_vec, 0xffffU);
    }

    if (j < num) {
        __mmask16 mask = (1u << (num - j)) - 1;
        __m512 vals_vec =
            _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(mask, &vals[j])));
        __m512i ids_vec = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, &ids[j]));
        AccumulatePostingBlock(dists, ids_vec, vals_vec, q_weight_vec, mask);
    }
#else
    return avx2::SQ8SparseAccumulate(dists, ids, vals, query_val, num);
#endif
}

#if defined(ENABLE_AVX512)
// Helper: unpack 16 bytes (32 x 4-bit) into two __m512 scaled floats [0..1]
static inline void
unpack_4bit_to_m512(const uint8_t* codes,
                    __m512* out0,  // first 16 values (v0..v15)
                    __m512* out1   // next 16 values (v16..v31)
) {
    __m128i code_vec = _mm_loadu_si128((const __m128i*)codes);

    __m128i low_nibbles = _mm_and_si128(code_vec, _mm_set1_epi8(0x0F));
    __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(code_vec, 4), _mm_set1_epi8(0x0F));

    __m128i unpacked_lo = _mm_unpacklo_epi8(low_nibbles, high_nibbles);  // 16 bytes: v0..v15
    __m128i unpacked_hi = _mm_unpackhi_epi8(low_nibbles, high_nibbles);  // 16 bytes: v16..v31

    __m512i indices0 = _mm512_cvtepu8_epi32(unpacked_lo);
    __m512i indices1 = _mm512_cvtepu8_epi32(unpacked_hi);

    __m512 floats0 = _mm512_cvtepi32_ps(indices0);
    __m512 floats1 = _mm512_cvtepi32_ps(indices1);

    const __m512 scale = _mm512_set1_ps(1.0f / 15.0f);
    *out0 = _mm512_mul_ps(floats0, scale);
    *out1 = _mm512_mul_ps(floats1, scale);
}
#endif

float
SQ4ComputeIP(const float* RESTRICT query,
             const uint8_t* RESTRICT codes,
             const float* RESTRICT lower_bound,
             const float* RESTRICT diff,
             uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ4ComputeIPImpl<simd::SQ4Traits<simd::Avx512SQ4Tag>>(
        query, codes, lower_bound, diff, dim, &avx2::SQ4ComputeIP);
#else
    return avx2::SQ4ComputeIP(query, codes, lower_bound, diff, dim);
#endif
}

float
SQ4ComputeL2Sqr(const float* RESTRICT query,
                const uint8_t* RESTRICT codes,
                const float* RESTRICT lower_bound,
                const float* RESTRICT diff,
                uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ4ComputeL2SqrImpl<simd::SQ4Traits<simd::Avx512SQ4Tag>>(
        query, codes, lower_bound, diff, dim, &avx2::SQ4ComputeL2Sqr);
#else
    return avx2::SQ4ComputeL2Sqr(query, codes, lower_bound, diff, dim);
#endif
}

float
SQ4ComputeCodesIP(const uint8_t* RESTRICT codes1,
                  const uint8_t* RESTRICT codes2,
                  const float* RESTRICT lower_bound,
                  const float* RESTRICT diff,
                  uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ4ComputeCodesIPImpl<simd::SQ4Traits<simd::Avx512SQ4Tag>>(
        codes1, codes2, lower_bound, diff, dim, &avx2::SQ4ComputeCodesIP);
#else
    return avx2::SQ4ComputeCodesIP(codes1, codes2, lower_bound, diff, dim);
#endif
}

float
SQ4ComputeCodesL2Sqr(const uint8_t* RESTRICT codes1,
                     const uint8_t* RESTRICT codes2,
                     const float* RESTRICT lower_bound,
                     const float* RESTRICT diff,
                     uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ4ComputeCodesL2SqrImpl<simd::SQ4Traits<simd::Avx512SQ4Tag>>(
        codes1, codes2, lower_bound, diff, dim, &avx2::SQ4ComputeCodesL2Sqr);
#else
    return avx2::SQ4ComputeCodesL2Sqr(codes1, codes2, lower_bound, diff, dim);
#endif
}

float
SQ4UniformComputeCodesIP(const uint8_t* RESTRICT codes1,
                         const uint8_t* RESTRICT codes2,
                         uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ4UniformComputeCodesIPImpl<simd::UniformCodeTraits<simd::Avx512UniformTag>>(
        codes1, codes2, dim, &avx2::SQ4UniformComputeCodesIP);
#else
    return avx2::SQ4UniformComputeCodesIP(codes1, codes2, dim);
#endif
}

float
SQ8UniformComputeCodesIP(const uint8_t* RESTRICT codes1,
                         const uint8_t* RESTRICT codes2,
                         uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::SQ8UniformComputeCodesIPImpl<simd::UniformCodeTraits<simd::Avx512UniformTag>>(
        codes1, codes2, dim, &avx2::SQ8UniformComputeCodesIP);
#else
    return avx2::SQ8UniformComputeCodesIP(codes1, codes2, dim);
#endif
}

void
SQ8UniformComputeCodesIPBatch(const uint8_t* RESTRICT query,
                              const uint8_t* RESTRICT codes,
                              uint64_t dim,
                              uint64_t n_codes,
                              uint64_t code_stride,
                              float* RESTRICT out) {
    for (uint64_t i = 0; i < n_codes; ++i) {
        out[i] = avx512::SQ8UniformComputeCodesIP(query, codes + i * code_stride, dim);
    }
}

float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::RaBitQFloatScalarIPImpl<simd::SQ8Traits<simd::Avx512SQ8Tag>>(
        vector, codes, dim, &avx2::RaBitQFloatSQIP);
#else
    return avx2::RaBitQFloatSQIP(vector, codes, dim);
#endif
}

#if defined(ENABLE_AVX512)
uint64_t
RaBitQUnpackEightBitPlanes(const uint8_t* const* planes, uint64_t dim, uint8_t* output) {
    auto sums = _mm512_setzero_si512();
    for (uint64_t d = 0; d < dim; d += 64) {
        auto lanes = _mm512_setzero_si512();
        for (uint32_t bit = 0; bit < 8; ++bit) {
            uint64_t mask;
            memcpy(&mask, planes[bit] + d / 8, sizeof(mask));
            lanes =
                _mm512_or_si512(lanes, _mm512_maskz_set1_epi8(mask, static_cast<char>(1U << bit)));
        }
        _mm512_storeu_si512(output + d, lanes);
        sums = _mm512_add_epi64(sums, _mm512_sad_epu8(lanes, _mm512_setzero_si512()));
    }
    return static_cast<uint64_t>(_mm512_reduce_add_epi64(sums));
}
#endif

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::RaBitQScalarCodesIPImpl<simd::UniformCodeTraits<simd::Avx512UniformTag>>(
        codes1, codes2, dim, &avx2::RaBitQCodeCodeIP);
#else
    return avx2::RaBitQCodeCodeIP(codes1, codes2, dim);
#endif
}
void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits) {
#if defined(ENABLE_AVX512)
    const uint64_t plane_bytes = (dim + 7) / 8;
    uint64_t d = 0;
    for (; d + 64 <= dim; d += 64) {
        const __m512i values = _mm512_loadu_si512(reinterpret_cast<const void*>(scalar_codes + d));
        const uint64_t byte_index = d / 8;
        for (uint32_t bit = 0; bit < total_bits; ++bit) {
            const __m512i bit_mask =
                _mm512_set1_epi8(static_cast<char>(static_cast<uint8_t>(1U << bit)));
            const uint64_t packed = static_cast<uint64_t>(_mm512_test_epi8_mask(values, bit_mask));
            auto* plane = simd::RaBitQGetSplitPlane(
                filter_planes, supplement_planes, plane_bytes, total_bits, filter_bits, bit);
            for (uint32_t byte = 0; byte < 8; ++byte) {
                plane[byte_index + byte] = static_cast<uint8_t>(packed >> (byte * 8));
            }
        }
    }
    simd::RaBitQPackScalarToSplitPlanesTail(
        scalar_codes, filter_planes, supplement_planes, dim, total_bits, filter_bits, d);
#else
    avx2::RaBitQPackScalarToSplitPlanes(
        scalar_codes, filter_planes, supplement_planes, dim, total_bits, filter_bits);
#endif
}

void
RaBitQPackScalarToSplitCode(const uint8_t* scalar_codes,
                            uint8_t* filter_planes,
                            uint8_t* packed_supplement_code,
                            uint64_t dim,
                            uint32_t total_bits,
                            uint32_t filter_bits) {
#if defined(ENABLE_AVX512)
    const uint64_t plane_bytes = (dim + 7U) / 8U;
    if (plane_bytes != 0U and filter_bits != 0U) {
        std::memset(filter_planes, 0, plane_bytes * static_cast<uint64_t>(filter_bits));
    }
    uint64_t d = 0;
    for (; d + 64U <= dim; d += 64U) {
        const auto values = _mm512_loadu_si512(reinterpret_cast<const void*>(scalar_codes + d));
        for (uint32_t plane = 0; plane < filter_bits; ++plane) {
            const uint32_t logical_bit = total_bits - plane - 1U;
            const auto bit_mask =
                _mm512_set1_epi8(static_cast<char>(static_cast<uint8_t>(1U << logical_bit)));
            const uint64_t packed = static_cast<uint64_t>(_mm512_test_epi8_mask(values, bit_mask));
            std::memcpy(filter_planes + static_cast<uint64_t>(plane) * plane_bytes + d / 8U,
                        &packed,
                        sizeof(packed));
        }
    }
    simd::RaBitQPackScalarFilterPlanesTail(
        scalar_codes, filter_planes, dim, total_bits, filter_bits, d);
    const uint32_t supplement_bits = total_bits - filter_bits;
    const simd::RaBitQPackedSupplementLayout layout{dim, supplement_bits};
    if (layout.PackedSize() != 0U) {
        std::memset(packed_supplement_code, 0, layout.PackedSize());
        if (layout.UsesCompactChunks()) {
            for (uint64_t chunk = 0; chunk < layout.FullChunkCount(); ++chunk) {
                PackCompactSupplementChunk(
                    scalar_codes + chunk * simd::RaBitQPackedSupplementLayout::CHUNK_DIM,
                    packed_supplement_code + chunk * layout.ChunkBytes(),
                    supplement_bits);
            }
            simd::RaBitQPackScalarSupplementTail(scalar_codes, packed_supplement_code, layout);
        } else {
            simd::RaBitQPackScalarSupplementCode(
                scalar_codes, packed_supplement_code, dim, supplement_bits);
        }
    }
#else
    avx2::RaBitQPackScalarToSplitCode(
        scalar_codes, filter_planes, packed_supplement_code, dim, total_bits, filter_bits);
#endif
}

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d) {
#if defined(ENABLE_AVX512)
    return simd::RaBitQFloatBinaryIPImpl<simd::RaBitQTraits<simd::Avx512RaBitQTag>>(
        vector, bits, dim, inv_sqrt_d, &avx2::RaBitQFloatBinaryIP);
#else
    return avx2::RaBitQFloatBinaryIP(vector, bits, dim, inv_sqrt_d);
#endif
}

void
RaBitQFloatBinaryIPBatch4(const float* vector,
                          const uint8_t* bits1,
                          const uint8_t* bits2,
                          const uint8_t* bits3,
                          const uint8_t* bits4,
                          uint64_t dim,
                          float inv_sqrt_d,
                          float* results) {
#if defined(ENABLE_AVX512)
    simd::RaBitQFloatBinaryIPBatch4Impl<simd::RaBitQTraits<simd::Avx512RaBitQTag>>(
        vector,
        bits1,
        bits2,
        bits3,
        bits4,
        dim,
        inv_sqrt_d,
        results,
        &avx2::RaBitQFloatBinaryIPBatch4);
#else
    avx2::RaBitQFloatBinaryIPBatch4(vector, bits1, bits2, bits3, bits4, dim, inv_sqrt_d, results);
#endif
}

void
RaBitQFloatThreeBitIPBatch4(const float* vector,
                            const uint8_t* bits1,
                            const uint8_t* bits2,
                            const uint8_t* bits3,
                            const uint8_t* bits4,
                            uint64_t dim,
                            uint32_t reorder_bits,
                            float* results) {
    avx2::RaBitQFloatThreeBitIPBatch4(
        vector, bits1, bits2, bits3, bits4, dim, reorder_bits, results);
}

float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::RaBitQFloatTwoBitCenteredIPImpl<simd::RaBitQTraits<simd::Avx512RaBitQTag>>(
        vector, bits, dim, &generic::RaBitQFloatTwoBitCenteredIP);
#else
    return avx2::RaBitQFloatTwoBitCenteredIP(vector, bits, dim);
#endif
}

void
RaBitQFloatTwoBitCenteredIPBatch4(const float* vector,
                                  const uint8_t* bits1,
                                  const uint8_t* bits2,
                                  const uint8_t* bits3,
                                  const uint8_t* bits4,
                                  uint64_t dim,
                                  float* results) {
#if defined(ENABLE_AVX512)
    simd::RaBitQFloatTwoBitCenteredIPBatch4Impl<simd::RaBitQTraits<simd::Avx512RaBitQTag>>(
        vector,
        bits1,
        bits2,
        bits3,
        bits4,
        dim,
        results,
        &generic::RaBitQFloatTwoBitCenteredIPBatch4);
#else
    avx2::RaBitQFloatTwoBitCenteredIPBatch4(vector, bits1, bits2, bits3, bits4, dim, results);
#endif
}

#if defined(ENABLE_AVX512)
namespace {
// Load 16 little-endian words from three byte rows (or 12 bits per lane for a tail).
inline __m512i
LoadLaneWords(const uint8_t* p, bool full) {
    const auto lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    if (full) {
        const auto mid =
            _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)));
        const auto hi =
            _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)));
        return _mm512_ternarylogic_epi32(
            lo, _mm512_slli_epi32(mid, 8), _mm512_slli_epi32(hi, 16), 0xFE);
    } else {
        // Lanes 0..7 share the last eight bytes with lanes 8..15.
        const auto pairs = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 16));
        const auto hi = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(pairs, _mm_srli_epi16(pairs, 4)));
        return _mm512_or_si512(lo, _mm512_slli_epi32(hi, 8));
    }
}

// Each lane contains 8 consecutive 3-bit indices (4 for the 64-dimension tail).
// vpermps uses only four index bits; duplicating the LUT ignores the fourth.
template <uint32_t count, uint32_t groups>
inline void
AccumulateLaneBlock(const float* query,
                    const uint8_t* const* codes,
                    uint64_t offset,
                    __m512* sums,
                    __m512 weights) {
    __m512i indices[count];
    for (uint32_t i = 0; i < count; ++i) {
        const auto* p = codes[i] + offset;
        indices[i] = LoadLaneWords(p, groups == 8);
    }
    // Keep the bit-plane kernel's FMA order for each accumulator.
#pragma GCC unroll 8
    for (uint32_t group = 0; group < groups; ++group) {
        const auto q = _mm512_loadu_ps(query + 16 * group);
        for (uint32_t i = 0; i < count; ++i) {
            const auto index = _mm512_srli_epi32(indices[i], group * 3);
            sums[i] = _mm512_fmadd_ps(_mm512_permutexvar_ps(index, weights), q, sums[i]);
        }
    }
}

template <uint32_t count>
inline void
LaneIP(const float* query, const uint8_t* const* codes, uint64_t dim, float* results) {
    const auto weights =
        _mm512_broadcast_f32x8(_mm256_setr_ps(-3.5F, -2.5F, -1.5F, -0.5F, 0.5F, 1.5F, 2.5F, 3.5F));
    __m512 sums[count]{};
    uint64_t offset = 0;
    for (; dim >= 128; dim -= 128, query += 128, offset += 48) {
        AccumulateLaneBlock<count, 8>(query, codes, offset, sums, weights);
    }
    if (dim == 64) {
        AccumulateLaneBlock<count, 4>(query, codes, offset, sums, weights);
    }
    for (uint32_t i = 0; i < count; ++i) {
        results[i] = _mm512_reduce_add_ps(sums[i]);
    }
}
}  // namespace

// Each pair of plane bytes is a 16-lane mask. Assemble eight groups at once;
// the last half block stores the upper four bits as paired nibbles.
void
PackRaBitQLane(const uint8_t* src, uint8_t* dst, uint64_t dim) {
    const auto plane = dim / 8;
    for (uint64_t offset = 0; offset < plane; offset += 16) {
        const bool full = plane - offset >= 16;
        auto words = _mm512_setzero_si512();
        for (uint32_t g = 0; g < (full ? 8U : 4U); ++g) {
            for (uint32_t bit = 0; bit < 3; ++bit) {
                uint16_t mask;
                std::memcpy(&mask, src + offset + 2 * g + (2 - bit) * plane, sizeof(mask));
                words = _mm512_mask_or_epi32(
                    words, mask, words, _mm512_set1_epi32(1U << (3 * g + bit)));
            }
        }
        auto* block = dst + 3 * offset;
        _mm_storeu_si128(reinterpret_cast<__m128i*>(block), _mm512_cvtepi32_epi8(words));
        auto mid = _mm512_cvtepi32_epi8(_mm512_srli_epi32(words, 8));
        if (full) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(block + 16), mid);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(block + 32),
                             _mm512_cvtepi32_epi8(_mm512_srli_epi32(words, 16)));
        } else {
            _mm_storel_epi64(reinterpret_cast<__m128i*>(block + 16),
                             _mm_or_si128(mid, _mm_slli_epi16(_mm_srli_si128(mid, 8), 4)));
        }
    }
}

void
UnpackRaBitQLane(const uint8_t* src, uint8_t* dst, uint64_t dim) {
    const auto plane = dim / 8;
    for (uint64_t offset = 0; offset < plane; offset += 16) {
        const auto* p = src + 3 * offset;
        const bool full = plane - offset >= 16;
        const auto words = LoadLaneWords(p, full);
        for (uint32_t g = 0; g < (full ? 8U : 4U); ++g) {
            for (uint32_t bit = 0; bit < 3; ++bit) {
                const uint16_t mask =
                    _mm512_test_epi32_mask(words, _mm512_set1_epi32(1U << (3 * g + bit)));
                std::memcpy(dst + offset + 2 * g + (2 - bit) * plane, &mask, sizeof(mask));
            }
        }
    }
}

float
RaBitQLaneIP(const float* query, const uint8_t* code, uint64_t dim) {
    float result;
    LaneIP<1>(query, &code, dim, &result);
    return result;
}

void
RaBitQLaneIPBatch4(const float* query,
                   const uint8_t* a,
                   const uint8_t* b,
                   const uint8_t* c,
                   const uint8_t* d,
                   uint64_t dim,
                   float* results) {
    const uint8_t* codes[] = {a, b, c, d};
    LaneIP<4>(query, codes, dim, results);
}
#endif

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
#if defined(ENABLE_AVX512)
    const uint64_t plane_bytes = (dim + 7) / 8;
    auto sum = _mm512_setzero_ps();
    const auto center = _mm512_set1_ps(-3.5F);
    const auto four = _mm512_set1_ps(4.0F);
    const auto two = _mm512_set1_ps(2.0F);
    const auto one = _mm512_set1_ps(1.0F);
    uint64_t d = 0;
    for (; d + 16 <= dim; d += 16) {
        uint16_t high_bits;
        uint16_t middle_bits;
        uint16_t low_bits;
        std::memcpy(&high_bits, bits + (d >> 3), sizeof(high_bits));
        std::memcpy(&middle_bits, bits + plane_bytes + (d >> 3), sizeof(middle_bits));
        std::memcpy(&low_bits, bits + 2 * plane_bytes + (d >> 3), sizeof(low_bits));
        auto weight = _mm512_mask_add_ps(center, high_bits, center, four);
        weight = _mm512_mask_add_ps(weight, middle_bits, weight, two);
        weight = _mm512_mask_add_ps(weight, low_bits, weight, one);
        sum = _mm512_fmadd_ps(weight, _mm512_loadu_ps(vector + d), sum);
    }
    float result = _mm512_reduce_add_ps(sum);
    for (; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const auto mask = static_cast<uint8_t>(1U << (d & 7));
        float weight = (bits[byte_idx] & mask) != 0U ? 2.0F : -2.0F;
        weight += (bits[plane_bytes + byte_idx] & mask) != 0U ? 1.0F : -1.0F;
        weight += (bits[2 * plane_bytes + byte_idx] & mask) != 0U ? 0.5F : -0.5F;
        result += vector[d] * weight;
    }
    return result;
#else
    return avx2::RaBitQFloatThreeBitCenteredIP(vector, bits, dim);
#endif
}

void
RaBitQFloatThreeBitCenteredIPBatch4(const float* vector,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    float* results) {
#if defined(ENABLE_AVX512)
    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* codes[4] = {bits1, bits2, bits3, bits4};
    __m512 sums[4] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    const auto weights =
        _mm512_broadcast_f32x8(_mm256_setr_ps(-3.5F, -2.5F, -1.5F, -0.5F, 0.5F, 1.5F, 2.5F, 3.5F));
    const auto lookup_weights = [weights](__m128i indices) {
        return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(indices), weights);
    };

    uint64_t d = 0;
    for (; d + 32 <= dim; d += 32) {
        const auto query_low = _mm512_loadu_ps(vector + d);
        const auto query_high = _mm512_loadu_ps(vector + d + 16);
        for (uint64_t i = 0; i < 4; ++i) {
            const auto indices = DecodeThreeBitIndices<uint32_t>(codes[i] + (d >> 3), plane_bytes);
            const auto low = lookup_weights(_mm256_castsi256_si128(indices));
            const auto high = lookup_weights(_mm256_extracti128_si256(indices, 1));
            sums[i] = _mm512_fmadd_ps(low, query_low, sums[i]);
            sums[i] = _mm512_fmadd_ps(high, query_high, sums[i]);
        }
    }
    if (d + 16 <= dim) {
        const auto query = _mm512_loadu_ps(vector + d);
        for (uint64_t i = 0; i < 4; ++i) {
            const auto indices = DecodeThreeBitIndices<uint16_t>(codes[i] + (d >> 3), plane_bytes);
            sums[i] =
                _mm512_fmadd_ps(lookup_weights(_mm256_castsi256_si128(indices)), query, sums[i]);
        }
        d += 16;
    }
    for (uint64_t i = 0; i < 4; ++i) {
        results[i] = _mm512_reduce_add_ps(sums[i]);
    }
    for (; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const auto mask = static_cast<uint8_t>(1U << (d & 7));
        const float query = vector[d];
        for (uint64_t i = 0; i < 4; ++i) {
            float weight = (codes[i][byte_idx] & mask) != 0U ? 2.0F : -2.0F;
            weight += (codes[i][plane_bytes + byte_idx] & mask) != 0U ? 1.0F : -1.0F;
            weight += (codes[i][2 * plane_bytes + byte_idx] & mask) != 0U ? 0.5F : -0.5F;
            results[i] += query * weight;
        }
    }
#else
    avx2::RaBitQFloatThreeBitCenteredIPBatch4(vector, bits1, bits2, bits3, bits4, dim, results);
#endif
}

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::RaBitQFloatFourBitCenteredIPImpl<simd::RaBitQTraits<simd::Avx512RaBitQTag>>(
        vector, bits, dim, &generic::RaBitQFloatFourBitCenteredIP);
#else
    return avx2::RaBitQFloatFourBitCenteredIP(vector, bits, dim);
#endif
}

void
RaBitQFloatFourBitCenteredIPBatch4(const float* vector,
                                   const uint8_t* bits1,
                                   const uint8_t* bits2,
                                   const uint8_t* bits3,
                                   const uint8_t* bits4,
                                   uint64_t dim,
                                   float* results) {
#if defined(ENABLE_AVX512)
    simd::RaBitQFloatFourBitCenteredIPBatch4Impl<simd::RaBitQTraits<simd::Avx512RaBitQTag>>(
        vector,
        bits1,
        bits2,
        bits3,
        bits4,
        dim,
        results,
        &generic::RaBitQFloatFourBitCenteredIPBatch4);
#else
    avx2::RaBitQFloatFourBitCenteredIPBatch4(vector, bits1, bits2, bits3, bits4, dim, results);
#endif
}

float
RaBitQFloatThreeBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits) {
    return RaBitQFloatMultiBitIPByLookup(lookup, bits, dim, reorder_bits, 3);
}

float
RaBitQFloatMultiBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits,
                              uint32_t filter_bits) {
#if defined(ENABLE_AVX512)
    const uint64_t plane_bytes = (dim + 7) / 8;
    __m512 sum = _mm512_setzero_ps();
    uint64_t block = 0;
    for (; block + 16 <= plane_bytes; block += 16) {
        for (uint32_t bit = 0; bit < filter_bits; ++bit) {
            const auto* plane = bits + static_cast<uint64_t>(bit) * plane_bytes;
            alignas(64) int indices[16];
            for (uint32_t lane = 0; lane < 16; ++lane) {
                indices[lane] = static_cast<int>((block + lane) * 256 + plane[block + lane]);
            }
            const __m512i index = _mm512_load_si512(reinterpret_cast<const void*>(indices));
            const __m512 values = _mm512_i32gather_ps(index, lookup, 4);
            const __m512 weight =
                _mm512_set1_ps(static_cast<float>(1U << (reorder_bits + filter_bits - bit - 1)));
            sum = _mm512_fmadd_ps(values, weight, sum);
        }
    }

    float result = _mm512_reduce_add_ps(sum);
    for (; block < plane_bytes; ++block) {
        const auto* block_lookup = lookup + block * 256;
        for (uint32_t bit = 0; bit < filter_bits; ++bit) {
            const auto* plane = bits + static_cast<uint64_t>(bit) * plane_bytes;
            const uint32_t weight = 1U << (reorder_bits + filter_bits - bit - 1);
            result += block_lookup[plane[block]] * static_cast<float>(weight);
        }
    }
    return result;
#else
    return avx2::RaBitQFloatMultiBitIPByLookup(lookup, bits, dim, reorder_bits, filter_bits);
#endif
}

void
RaBitQFloatThreeBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    float* results) {
    RaBitQFloatMultiBitIPBatch4ByLookup(
        lookup, bits1, bits2, bits3, bits4, dim, reorder_bits, 3, results);
}

void
RaBitQFloatMultiBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    uint32_t filter_bits,
                                    float* results) {
#if defined(ENABLE_AVX512)
    results[0] = 0.0F;
    results[1] = 0.0F;
    results[2] = 0.0F;
    results[3] = 0.0F;

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* codes[4] = {bits1, bits2, bits3, bits4};
    __m512 sums[4] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};

    uint64_t block = 0;
    for (; block + 16 <= plane_bytes; block += 16) {
        for (uint32_t i = 0; i < 4; ++i) {
            for (uint32_t bit = 0; bit < filter_bits; ++bit) {
                const auto* plane = codes[i] + static_cast<uint64_t>(bit) * plane_bytes;
                alignas(64) int indices[16];
                for (uint32_t lane = 0; lane < 16; ++lane) {
                    indices[lane] = static_cast<int>((block + lane) * 256 + plane[block + lane]);
                }
                const __m512i index = _mm512_load_si512(reinterpret_cast<const void*>(indices));
                const __m512 values = _mm512_i32gather_ps(index, lookup, 4);
                const __m512 weight = _mm512_set1_ps(
                    static_cast<float>(1U << (reorder_bits + filter_bits - bit - 1)));
                sums[i] = _mm512_fmadd_ps(values, weight, sums[i]);
            }
        }
    }

    for (uint32_t i = 0; i < 4; ++i) {
        results[i] = _mm512_reduce_add_ps(sums[i]);
    }
    for (; block < plane_bytes; ++block) {
        const auto* block_lookup = lookup + block * 256;
        for (uint32_t i = 0; i < 4; ++i) {
            const auto* bits = codes[i];
            for (uint32_t bit = 0; bit < filter_bits; ++bit) {
                const auto* plane = bits + static_cast<uint64_t>(bit) * plane_bytes;
                const uint32_t weight = 1U << (reorder_bits + filter_bits - bit - 1);
                results[i] += block_lookup[plane[block]] * static_cast<float>(weight);
            }
        }
    }
#else
    avx2::RaBitQFloatMultiBitIPBatch4ByLookup(
        lookup, bits1, bits2, bits3, bits4, dim, reorder_bits, filter_bits, results);
#endif
}

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits) {
#if defined(ENABLE_AVX512)
    return simd::RaBitQFloatSplitCodeIPImpl<simd::RaBitQTraits<simd::Avx512RaBitQTag>>(
        vector, one_bit_code, supplement_code, dim, supplement_bits);
#else
    return avx2::RaBitQFloatSplitCodeIP(
        vector, one_bit_code, supplement_code, dim, supplement_bits);
#endif
}

uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim) {
    // require dim align with 512
#if defined(ENABLE_AVX512)
    if (dim == 0) {
        return 0;
    }

    // LUT has size of 2^8, lookup[i] = pop_count(i), where len(i) == 8
    const __m512i lookup = _mm512_setr_epi64(0x0302020102010100llu,
                                             0x0403030203020201llu,
                                             0x0302020102010100llu,
                                             0x0403030203020201llu,
                                             0x0302020102010100llu,
                                             0x0403030203020201llu,
                                             0x0302020102010100llu,
                                             0x0403030203020201llu);

    uint32_t result = 0;
    uint64_t num_bytes = (dim + 7) / 8;

    const __m512i low_mask = _mm512_set1_epi8(0x0F);

    for (uint64_t bit_pos = 0; bit_pos < 4; ++bit_pos) {
        uint64_t i = 0;

        __m512i acc = _mm512_setzero_si512();

        for (; i + 64 <= num_bytes; i += 64) {
            __m512i vec_codes = _mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(codes + bit_pos * num_bytes + i));
            __m512i vec_bits = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(bits + i));

            __m512i and_result = _mm512_and_si512(vec_codes, vec_bits);

            // 64 * 8
            __m512i lo = _mm512_and_si512(and_result, low_mask);
            __m512i hi = _mm512_and_si512(_mm512_srli_epi32(and_result, 4), low_mask);

            __m512i popcnt1 = _mm512_shuffle_epi8(lookup, lo);
            __m512i popcnt2 = _mm512_shuffle_epi8(lookup, hi);

            __m512i local = _mm512_add_epi8(popcnt1, popcnt2);

            // 8 * 64
            acc = _mm512_add_epi64(acc, _mm512_sad_epu8(local, _mm512_setzero_si512()));
        }

        __m256i t0 = _mm512_extracti64x4_epi64(acc, 0);
        __m256i t1 = _mm512_extracti64x4_epi64(acc, 1);

        uint64_t p0 = _mm256_extract_epi64(t0, 0) + _mm256_extract_epi64(t0, 1) +
                      _mm256_extract_epi64(t0, 2) + _mm256_extract_epi64(t0, 3);

        uint64_t p1 = _mm256_extract_epi64(t1, 0) + _mm256_extract_epi64(t1, 1) +
                      _mm256_extract_epi64(t1, 2) + _mm256_extract_epi64(t1, 3);

        uint64_t sum = p0 + p1;

        for (; i < num_bytes; ++i) {
            uint8_t bitwise_and = codes[bit_pos * num_bytes + i] & bits[i];
            sum += __builtin_popcount(bitwise_and);
        }

        result += sum << bit_pos;
    }

    return result;

#else
    return generic::RaBitQSQ4UBinaryIP(codes, bits, dim);
#endif
}

#if defined(ENABLE_AVX512)
namespace {
template <uint32_t count>
void
fused_three_plus_five_batch(const float* query,
                            const uint8_t* const* filter_codes,
                            const uint8_t* const* supplement_codes,
                            uint64_t dim,
                            float query_sum,
                            float* results) {
    const uint64_t plane_bytes = (dim + 7) / 8;
    const __m512i weights[8] = {_mm512_set1_epi8(static_cast<char>(128)),
                                _mm512_set1_epi8(64),
                                _mm512_set1_epi8(32),
                                _mm512_set1_epi8(1),
                                _mm512_set1_epi8(2),
                                _mm512_set1_epi8(4),
                                _mm512_set1_epi8(8),
                                _mm512_set1_epi8(16)};
    __m512 accumulators[4] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    uint64_t d = 0;
    for (; d + 64 <= dim; d += 64) {
        const auto query0 = _mm512_loadu_ps(query + d);
        const auto query1 = _mm512_loadu_ps(query + d + 16);
        const auto query2 = _mm512_loadu_ps(query + d + 32);
        const auto query3 = _mm512_loadu_ps(query + d + 48);
#pragma GCC unroll 4
        for (uint32_t i = 0; i < count; ++i) {
            uint64_t mask = 0;
            std::memcpy(&mask, filter_codes[i] + (d >> 3U), sizeof(mask));
            auto code = _mm512_maskz_mov_epi8(~mask, weights[0]);
#pragma GCC unroll 8
            for (uint32_t bit = 1; bit < 8; ++bit) {
                const auto* plane = bit < 3 ? filter_codes[i] + bit * plane_bytes
                                            : supplement_codes[i] + (bit - 3) * plane_bytes;
                std::memcpy(&mask, plane + (d >> 3U), sizeof(mask));
                code = _mm512_mask_add_epi8(code, mask, code, weights[bit]);
            }
            const auto code0 =
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(code)));
            const auto code1 =
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(code, 1)));
            const auto code2 =
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(code, 2)));
            const auto code3 =
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(code, 3)));
            auto sum = _mm512_fmadd_ps(code0, query0, accumulators[i]);
            sum = _mm512_fmadd_ps(code1, query1, sum);
            sum = _mm512_fmadd_ps(code2, query2, sum);
            accumulators[i] = _mm512_fmadd_ps(code3, query3, sum);
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        results[i] = _mm512_reduce_add_ps(accumulators[i]);
    }
    for (; d < dim; ++d) {
#pragma GCC unroll 4
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t code = 0;
            for (uint32_t bit = 0; bit < 3; ++bit) {
                code |= ((filter_codes[i][bit * plane_bytes + (d >> 3U)] >> (d & 7U)) & 1U)
                        << (7U - bit);
            }
            for (uint32_t bit = 0; bit < 5; ++bit) {
                code |= ((supplement_codes[i][bit * plane_bytes + (d >> 3U)] >> (d & 7U)) & 1U)
                        << bit;
            }
            results[i] += query[d] * (static_cast<float>(code) - 128.0F);
        }
    }
    // Inverting the high plane forms signed (code - 128) bytes. One correction
    // per result restores centering at 127.5, avoiding four vector subtractions per block.
    for (uint32_t i = 0; i < count; ++i) {
        results[i] += 0.5F * query_sum;
    }
}
}  // namespace
#endif

void
RaBitQFloatThreePlusFiveBitIPBatch4(const float* query,
                                    const uint8_t* const* filter_codes,
                                    const uint8_t* const* supplement_codes,
                                    uint64_t dim,
                                    uint32_t count,
                                    float query_sum,
                                    float* results) {
#if defined(ENABLE_AVX512)
    switch (count) {
        case 0:
            return;
        case 1:
            fused_three_plus_five_batch<1>(
                query, filter_codes, supplement_codes, dim, query_sum, results);
            return;
        case 2:
            fused_three_plus_five_batch<2>(
                query, filter_codes, supplement_codes, dim, query_sum, results);
            return;
        case 3:
            fused_three_plus_five_batch<3>(
                query, filter_codes, supplement_codes, dim, query_sum, results);
            return;
        case 4:
            fused_three_plus_five_batch<4>(
                query, filter_codes, supplement_codes, dim, query_sum, results);
            return;
        default:
            break;
    }
#endif
    generic::RaBitQFloatThreePlusFiveBitIPBatch4(
        query, filter_codes, supplement_codes, dim, count, query_sum, results);
}

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits) {
#if defined(ENABLE_AVX512)
    if (supplement_bits == 5) {
        // The common 3+5 split needs five fixed planes. Decode directly into the
        // running code vector instead of materializing and adding each selected bit.
        const uint64_t plane_bytes = (dim + 7) / 8;
        const auto one = _mm512_set1_ps(1.0F);
        const auto two = _mm512_set1_ps(2.0F);
        const auto four = _mm512_set1_ps(4.0F);
        const auto eight = _mm512_set1_ps(8.0F);
        const auto sixteen = _mm512_set1_ps(16.0F);
        auto sum = _mm512_setzero_ps();
        uint64_t d = 0;
        for (; d + 16 <= dim; d += 16) {
            uint16_t masks[5];
            for (uint64_t bit = 0; bit < 5; ++bit) {
                std::memcpy(
                    masks + bit, supplement_code + bit * plane_bytes + (d >> 3), sizeof(uint16_t));
            }
            auto code = _mm512_maskz_mov_ps(masks[0], one);
            code = _mm512_mask_add_ps(code, masks[1], code, two);
            code = _mm512_mask_add_ps(code, masks[2], code, four);
            code = _mm512_mask_add_ps(code, masks[3], code, eight);
            code = _mm512_mask_add_ps(code, masks[4], code, sixteen);
            sum = _mm512_fmadd_ps(code, _mm512_loadu_ps(vector + d), sum);
        }
        float result = _mm512_reduce_add_ps(sum);
        for (; d < dim; ++d) {
            uint32_t code = 0;
            for (uint32_t bit = 0; bit < 5; ++bit) {
                code |= ((supplement_code[bit * plane_bytes + (d >> 3)] >> (d & 7)) & 1U) << bit;
            }
            result += vector[d] * static_cast<float>(code);
        }
        return result;
    }
    return simd::RaBitQFloatSupplementCodeIPImpl<simd::RaBitQTraits<simd::Avx512RaBitQTag>>(
        vector, supplement_code, dim, supplement_bits);
#else
    return avx2::RaBitQFloatSupplementCodeIP(vector, supplement_code, dim, supplement_bits);
#endif
}

float
RaBitQFloatPackedSupplementCodeIP(const float* vector,
                                  const uint8_t* packed_supplement_code,
                                  uint64_t dim,
                                  uint32_t supplement_bits) {
#if defined(ENABLE_AVX512)
    const simd::RaBitQPackedSupplementLayout layout{dim, supplement_bits};
    if (not layout.UsesCompactChunks()) {
        return generic::RaBitQFloatPackedSupplementCodeIP(
            vector, packed_supplement_code, dim, supplement_bits);
    }

    __m512 sum = _mm512_setzero_ps();
    for (uint64_t chunk = 0; chunk < layout.FullChunkCount(); ++chunk) {
        __m128i values[4];
        DecodeCompactSupplementChunk(
            packed_supplement_code + chunk * layout.ChunkBytes(), supplement_bits, values);
        const uint64_t begin = chunk * simd::RaBitQPackedSupplementLayout::CHUNK_DIM;
        for (uint64_t group = 0; group < 4U; ++group) {
            const auto codes = _mm512_cvtepu8_epi32(values[group]);
            sum = _mm512_fmadd_ps(
                _mm512_cvtepi32_ps(codes), _mm512_loadu_ps(vector + begin + group * 16U), sum);
        }
    }

    float result = _mm512_reduce_add_ps(sum);
    if (layout.TailDimension() != 0U) {
        result += generic::RaBitQFloatPackedSupplementCodeIP(
            vector + layout.FullDimension(),
            packed_supplement_code + layout.FullChunksSize(),
            layout.TailDimension(),
            supplement_bits);
    }
    return result;
#else
    return avx2::RaBitQFloatPackedSupplementCodeIP(
        vector, packed_supplement_code, dim, supplement_bits);
#endif
}

void
DivScalar(const float* from, float* to, uint64_t dim, float scalar) {
#if defined(ENABLE_AVX512)
    simd::DivScalarImpl<simd::SimdTraits<simd::Avx512Tag>>(from, to, dim, scalar, &avx2::DivScalar);
#else
    avx2::DivScalar(from, to, dim, scalar);
#endif
}

float
Normalize(const float* from, float* to, uint64_t dim) {
    float norm = std::sqrt(FP32ComputeIP(from, from, dim));
    avx512::DivScalar(from, to, dim, norm);
    return norm;
}

void
PQFastScanLookUp32(const uint8_t* RESTRICT lookup_table,
                   const uint8_t* RESTRICT codes,
                   uint64_t pq_dim,
                   int32_t* RESTRICT result) {
#if defined(ENABLE_AVX512)
    constexpr uint64_t kSafeGroupCount = 256;
    const auto low_mask = _mm512_set1_epi8(0x0F);
    while (pq_dim >= 4) {
        const uint64_t group_count = std::min<uint64_t>(pq_dim, kSafeGroupCount) & ~3ULL;
        __m512i sums[4] = {_mm512_setzero_si512(),
                           _mm512_setzero_si512(),
                           _mm512_setzero_si512(),
                           _mm512_setzero_si512()};
        for (uint64_t group = 0; group < group_count; group += 4) {
            const auto dict = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(lookup_table));
            const auto code = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(codes));
            const auto low_codes = _mm512_and_si512(code, low_mask);
            const auto high_codes = _mm512_and_si512(_mm512_srli_epi16(code, 4), low_mask);
            const auto low_values = _mm512_shuffle_epi8(dict, low_codes);
            const auto high_values = _mm512_shuffle_epi8(dict, high_codes);
            sums[0] = _mm512_add_epi16(sums[0], low_values);
            sums[1] = _mm512_add_epi16(sums[1], _mm512_srli_epi16(low_values, 8));
            sums[2] = _mm512_add_epi16(sums[2], high_values);
            sums[3] = _mm512_add_epi16(sums[3], _mm512_srli_epi16(high_values, 8));
            lookup_table += 64;
            codes += 64;
        }

        sums[0] = _mm512_sub_epi16(sums[0], _mm512_slli_epi16(sums[1], 8));
        sums[2] = _mm512_sub_epi16(sums[2], _mm512_slli_epi16(sums[3], 8));
        const auto low_half = _mm512_add_epi16(_mm512_mask_blend_epi64(0xF0, sums[0], sums[1]),
                                               _mm512_shuffle_i64x2(sums[0], sums[1], 0x4E));
        const auto high_half = _mm512_add_epi16(_mm512_mask_blend_epi64(0xF0, sums[2], sums[3]),
                                                _mm512_shuffle_i64x2(sums[2], sums[3], 0x4E));
        auto packed_result = _mm512_setzero_si512();
        packed_result =
            _mm512_add_epi16(packed_result, _mm512_shuffle_i64x2(low_half, high_half, 0x88));
        packed_result =
            _mm512_add_epi16(packed_result, _mm512_shuffle_i64x2(low_half, high_half, 0xDD));

        const auto result_low = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(packed_result));
        const auto result_high = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(packed_result, 1));
        _mm512_storeu_si512(
            result,
            _mm512_add_epi32(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(result)),
                             result_low));
        _mm512_storeu_si512(
            result + 16,
            _mm512_add_epi32(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(result + 16)),
                             result_high));
        pq_dim -= group_count;
    }
    if (pq_dim != 0) {
        avx2::PQFastScanLookUp32(lookup_table, codes, pq_dim, result);
    }
#else
    avx2::PQFastScanLookUp32(lookup_table, codes, pq_dim, result);
#endif
}

void
PQFastScanLookUp32HighAcc(const uint8_t* RESTRICT low_lookup_table,
                          const uint8_t* RESTRICT high_lookup_table,
                          const uint8_t* RESTRICT codes,
                          uint64_t pq_dim,
                          int32_t* RESTRICT result) {
#if defined(ENABLE_AVX512)
    if (pq_dim == 0) {
        return;
    }
    constexpr uint64_t kSafeGroupCount = 256;
    const auto low_nibble_mask = _mm512_set1_epi8(0x0F);
    while (pq_dim >= 4) {
        const uint64_t group_count = std::min<uint64_t>(pq_dim, kSafeGroupCount) & ~3ULL;
        __m512i sums[2][4];
        for (uint64_t byte_plane = 0; byte_plane < 2; ++byte_plane) {
            for (uint64_t result_group = 0; result_group < 4; ++result_group) {
                sums[byte_plane][result_group] = _mm512_setzero_si512();
            }
        }

        for (uint64_t group = 0; group < group_count; group += 4) {
            const auto code = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(codes));
            const auto low_codes = _mm512_and_si512(code, low_nibble_mask);
            const auto high_codes = _mm512_and_si512(_mm512_srli_epi16(code, 4), low_nibble_mask);
            const auto low_dict =
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(low_lookup_table));
            const auto high_dict =
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(high_lookup_table));

            auto accumulate = [&](uint64_t byte_plane, const __m512i dict) {
                const auto low_values = _mm512_shuffle_epi8(dict, low_codes);
                const auto high_values = _mm512_shuffle_epi8(dict, high_codes);
                sums[byte_plane][0] = _mm512_add_epi16(sums[byte_plane][0], low_values);
                sums[byte_plane][1] =
                    _mm512_add_epi16(sums[byte_plane][1], _mm512_srli_epi16(low_values, 8));
                sums[byte_plane][2] = _mm512_add_epi16(sums[byte_plane][2], high_values);
                sums[byte_plane][3] =
                    _mm512_add_epi16(sums[byte_plane][3], _mm512_srli_epi16(high_values, 8));
            };
            accumulate(0, low_dict);
            accumulate(1, high_dict);
            low_lookup_table += 64;
            high_lookup_table += 64;
            codes += 64;
        }

        __m512i nibble_sums[2][2];
        auto fold_groups = [](__m512i even_words, const __m512i odd_words) {
            auto even_halves = _mm256_add_epi16(_mm512_castsi512_si256(even_words),
                                                _mm512_extracti64x4_epi64(even_words, 1));
            const auto odd_halves = _mm256_add_epi16(_mm512_castsi512_si256(odd_words),
                                                     _mm512_extracti64x4_epi64(odd_words, 1));
            even_halves = _mm256_sub_epi16(even_halves, _mm256_slli_epi16(odd_halves, 8));
            return _mm512_add_epi32(
                _mm512_cvtepu16_epi32(_mm256_permute2f128_si256(even_halves, odd_halves, 0x21)),
                _mm512_cvtepu16_epi32(_mm256_blend_epi32(even_halves, odd_halves, 0xF0)));
        };
        for (uint64_t byte_plane = 0; byte_plane < 2; ++byte_plane) {
            nibble_sums[byte_plane][0] = fold_groups(sums[byte_plane][0], sums[byte_plane][1]);
            nibble_sums[byte_plane][1] = fold_groups(sums[byte_plane][2], sums[byte_plane][3]);
        }

        for (uint64_t result_group = 0; result_group < 2; ++result_group) {
            const auto combined = _mm512_add_epi32(
                nibble_sums[0][result_group], _mm512_slli_epi32(nibble_sums[1][result_group], 8));
            auto* output = result + result_group * 16;
            _mm512_storeu_si512(
                reinterpret_cast<__m512i*>(output),
                _mm512_add_epi32(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(output)),
                                 combined));
        }
        pq_dim -= group_count;
    }
    if (pq_dim != 0) {
        avx2::PQFastScanLookUp32HighAcc(low_lookup_table, high_lookup_table, codes, pq_dim, result);
    }
#else
    avx2::PQFastScanLookUp32HighAcc(low_lookup_table, high_lookup_table, codes, pq_dim, result);
#endif
}
void
PQFastScanLookUp32HighAccOverwrite(const uint8_t* RESTRICT low_lookup_table,
                                   const uint8_t* RESTRICT high_lookup_table,
                                   const uint8_t* RESTRICT codes,
                                   uint64_t pq_dim,
                                   int32_t* RESTRICT result) {
#if defined(ENABLE_AVX512)
    constexpr uint64_t kSafeGroupCount = 256;
    const auto low_nibble_mask = _mm512_set1_epi8(0x0F);
    __m512i result_sums[2]{_mm512_setzero_si512(), _mm512_setzero_si512()};
    while (pq_dim >= 4) {
        const uint64_t group_count = std::min<uint64_t>(pq_dim, kSafeGroupCount) & ~3ULL;
        __m512i sums[2][4];
        for (uint64_t byte_plane = 0; byte_plane < 2; ++byte_plane) {
            for (uint64_t result_group = 0; result_group < 4; ++result_group) {
                sums[byte_plane][result_group] = _mm512_setzero_si512();
            }
        }

        for (uint64_t group = 0; group < group_count; group += 4) {
            const auto code = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(codes));
            const auto low_codes = _mm512_and_si512(code, low_nibble_mask);
            const auto high_codes = _mm512_and_si512(_mm512_srli_epi16(code, 4), low_nibble_mask);
            const auto low_dict =
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(low_lookup_table));
            const auto high_dict =
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(high_lookup_table));

            auto accumulate = [&](uint64_t byte_plane, const __m512i dict) {
                const auto low_values = _mm512_shuffle_epi8(dict, low_codes);
                const auto high_values = _mm512_shuffle_epi8(dict, high_codes);
                sums[byte_plane][0] = _mm512_add_epi16(sums[byte_plane][0], low_values);
                sums[byte_plane][1] =
                    _mm512_add_epi16(sums[byte_plane][1], _mm512_srli_epi16(low_values, 8));
                sums[byte_plane][2] = _mm512_add_epi16(sums[byte_plane][2], high_values);
                sums[byte_plane][3] =
                    _mm512_add_epi16(sums[byte_plane][3], _mm512_srli_epi16(high_values, 8));
            };
            accumulate(0, low_dict);
            accumulate(1, high_dict);
            low_lookup_table += 64;
            high_lookup_table += 64;
            codes += 64;
        }

        __m512i nibble_sums[2][2];
        auto fold_groups = [](__m512i even_words, const __m512i odd_words) {
            auto even_halves = _mm256_add_epi16(_mm512_castsi512_si256(even_words),
                                                _mm512_extracti64x4_epi64(even_words, 1));
            const auto odd_halves = _mm256_add_epi16(_mm512_castsi512_si256(odd_words),
                                                     _mm512_extracti64x4_epi64(odd_words, 1));
            even_halves = _mm256_sub_epi16(even_halves, _mm256_slli_epi16(odd_halves, 8));
            return _mm512_add_epi32(
                _mm512_cvtepu16_epi32(_mm256_permute2f128_si256(even_halves, odd_halves, 0x21)),
                _mm512_cvtepu16_epi32(_mm256_blend_epi32(even_halves, odd_halves, 0xF0)));
        };
        for (uint64_t byte_plane = 0; byte_plane < 2; ++byte_plane) {
            nibble_sums[byte_plane][0] = fold_groups(sums[byte_plane][0], sums[byte_plane][1]);
            nibble_sums[byte_plane][1] = fold_groups(sums[byte_plane][2], sums[byte_plane][3]);
        }

        for (uint64_t result_group = 0; result_group < 2; ++result_group) {
            const auto combined = _mm512_add_epi32(
                nibble_sums[0][result_group], _mm512_slli_epi32(nibble_sums[1][result_group], 8));
            result_sums[result_group] = _mm512_add_epi32(result_sums[result_group], combined);
        }
        pq_dim -= group_count;
    }
    if (pq_dim != 0) {
        alignas(64) int32_t tail_result[32];
        avx2::PQFastScanLookUp32HighAccOverwrite(
            low_lookup_table, high_lookup_table, codes, pq_dim, tail_result);
        result_sums[0] = _mm512_add_epi32(
            result_sums[0], _mm512_load_si512(reinterpret_cast<const __m512i*>(tail_result)));
        result_sums[1] = _mm512_add_epi32(
            result_sums[1], _mm512_load_si512(reinterpret_cast<const __m512i*>(tail_result + 16)));
    }
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(result), result_sums[0]);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(result + 16), result_sums[1]);
#else
    avx2::PQFastScanLookUp32HighAccOverwrite(
        low_lookup_table, high_lookup_table, codes, pq_dim, result);
#endif
}

uint32_t
FP32LessThan32Mask(const float* values, float limit) {
#if defined(ENABLE_AVX512)
    const auto limit_vec = _mm512_set1_ps(limit);
    const uint32_t low = _mm512_cmp_ps_mask(_mm512_loadu_ps(values), limit_vec, _CMP_LT_OQ);
    const uint32_t high = _mm512_cmp_ps_mask(_mm512_loadu_ps(values + 16), limit_vec, _CMP_LT_OQ);
    return low | (high << 16U);
#else
    return avx2::FP32LessThan32Mask(values, limit);
#endif
}

uint32_t
RaBitQFastScan32ResidualPostprocess(const int32_t* accumulators,
                                    uint32_t filter_bits,
                                    float delta,
                                    float sum_vl,
                                    float query_sum,
                                    float query_norm,
                                    float query_bucket_norm_sqr,
                                    float inv_sqrt_d,
                                    const float* f_add,
                                    const float* f_scale,
                                    const float* filter_norm_codes,
                                    uint32_t valid_size,
                                    float* dists,
                                    float* filter_inner_products) {
#if defined(ENABLE_AVX512)
    if (valid_size != 32) {
        return avx2::RaBitQFastScan32ResidualPostprocess(accumulators,
                                                         filter_bits,
                                                         delta,
                                                         sum_vl,
                                                         query_sum,
                                                         query_norm,
                                                         query_bucket_norm_sqr,
                                                         inv_sqrt_d,
                                                         f_add,
                                                         f_scale,
                                                         filter_norm_codes,
                                                         valid_size,
                                                         dists,
                                                         filter_inner_products);
    }
    const auto delta_v = _mm512_set1_ps(delta);
    const auto sum_vl_v = _mm512_set1_ps(sum_vl);
    const auto query_sum_v = _mm512_set1_ps(query_sum);
    const auto query_norm_v = _mm512_set1_ps(query_norm);
    const auto query_bucket_norm_v = _mm512_set1_ps(query_bucket_norm_sqr);
    const auto inv_sqrt_d_v = _mm512_set1_ps(inv_sqrt_d);
    const auto two_v = _mm512_set1_ps(2.0F);
    const auto max_v = _mm512_set1_ps(std::numeric_limits<float>::max());
    const auto epsilon_v = _mm512_set1_ps(std::numeric_limits<float>::epsilon());
    const auto nan_v = _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN());
    const auto abs_mask_v = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    uint32_t computed_mask = 0;
    if (filter_bits == 1) {
        for (uint32_t offset = 0; offset < 32; offset += 16) {
            auto lookup_sum_v = _mm512_cvtepi32_ps(
                _mm512_loadu_si512(reinterpret_cast<const __m512i*>(accumulators + offset)));
            lookup_sum_v = _mm512_add_ps(_mm512_mul_ps(lookup_sum_v, delta_v), sum_vl_v);
            const auto f_add_v = _mm512_loadu_ps(f_add + offset);
            const auto f_scale_v = _mm512_loadu_ps(f_scale + offset);
            const auto abs_f_add_v = _mm512_and_ps(f_add_v, abs_mask_v);
            const auto abs_f_scale_v = _mm512_and_ps(f_scale_v, abs_mask_v);
            __mmask16 valid_mask = _mm512_cmp_ps_mask(abs_f_add_v, max_v, _CMP_LE_OQ) &
                                   _mm512_cmp_ps_mask(abs_f_scale_v, max_v, _CMP_LE_OQ) &
                                   _mm512_cmp_ps_mask(abs_f_scale_v, epsilon_v, _CMP_GT_OQ);
            const auto filter_ip_v = _mm512_mul_ps(
                _mm512_sub_ps(_mm512_mul_ps(two_v, lookup_sum_v), query_sum_v), inv_sqrt_d_v);
            auto result_v =
                _mm512_add_ps(_mm512_add_ps(f_add_v, query_bucket_norm_v),
                              _mm512_mul_ps(_mm512_mul_ps(f_scale_v, query_norm_v), filter_ip_v));
            valid_mask &=
                _mm512_cmp_ps_mask(_mm512_and_ps(result_v, abs_mask_v), max_v, _CMP_LE_OQ);
            result_v = _mm512_mask_blend_ps(valid_mask, max_v, result_v);
            _mm512_storeu_ps(dists + offset, result_v);
            if (filter_inner_products != nullptr) {
                _mm512_storeu_ps(filter_inner_products + offset,
                                 _mm512_mask_blend_ps(valid_mask, nan_v, filter_ip_v));
            }
            computed_mask |= static_cast<uint32_t>(valid_mask) << offset;
        }
        return computed_mask;
    }

    const float filter_center = 0.5F * static_cast<float>((1U << filter_bits) - 1U);
    const auto center_query_sum_v = _mm512_set1_ps(filter_center * query_sum);
    for (uint32_t offset = 0; offset < 32; offset += 16) {
        auto lookup_sum_v = _mm512_setzero_ps();
        for (uint32_t plane = 0; plane < filter_bits; ++plane) {
            const float weight = static_cast<float>(1U << (filter_bits - plane - 1));
            auto accumulator_v = _mm512_cvtepi32_ps(_mm512_loadu_si512(
                reinterpret_cast<const __m512i*>(accumulators + plane * 32 + offset)));
            accumulator_v = _mm512_add_ps(_mm512_mul_ps(accumulator_v, delta_v), sum_vl_v);
            lookup_sum_v =
                _mm512_add_ps(lookup_sum_v, _mm512_mul_ps(accumulator_v, _mm512_set1_ps(weight)));
        }
        lookup_sum_v = _mm512_sub_ps(lookup_sum_v, center_query_sum_v);
        const auto f_add_v = _mm512_loadu_ps(f_add + offset);
        const auto f_scale_v = _mm512_loadu_ps(f_scale + offset);
        const auto abs_f_add_v = _mm512_and_ps(f_add_v, abs_mask_v);
        const auto abs_f_scale_v = _mm512_and_ps(f_scale_v, abs_mask_v);
        __mmask16 valid_mask = _mm512_cmp_ps_mask(abs_f_add_v, max_v, _CMP_LE_OQ) &
                               _mm512_cmp_ps_mask(abs_f_scale_v, max_v, _CMP_LE_OQ) &
                               _mm512_cmp_ps_mask(abs_f_scale_v, epsilon_v, _CMP_GT_OQ);
        const auto norm_code_v = _mm512_loadu_ps(filter_norm_codes + offset);
        valid_mask &= _mm512_cmp_ps_mask(norm_code_v, _mm512_setzero_ps(), _CMP_GT_OQ);
        const auto filter_ip_v = _mm512_div_ps(lookup_sum_v, norm_code_v);
        auto result_v =
            _mm512_add_ps(_mm512_add_ps(f_add_v, query_bucket_norm_v),
                          _mm512_mul_ps(_mm512_mul_ps(f_scale_v, query_norm_v), filter_ip_v));
        valid_mask &= _mm512_cmp_ps_mask(_mm512_and_ps(result_v, abs_mask_v), max_v, _CMP_LE_OQ);
        result_v = _mm512_mask_blend_ps(valid_mask, max_v, result_v);
        _mm512_storeu_ps(dists + offset, result_v);
        if (filter_inner_products != nullptr) {
            _mm512_storeu_ps(filter_inner_products + offset,
                             _mm512_mask_blend_ps(valid_mask, nan_v, filter_ip_v));
        }
        computed_mask |= static_cast<uint32_t>(valid_mask) << offset;
    }
    return computed_mask;
#else
    return avx2::RaBitQFastScan32ResidualPostprocess(accumulators,
                                                     filter_bits,
                                                     delta,
                                                     sum_vl,
                                                     query_sum,
                                                     query_norm,
                                                     query_bucket_norm_sqr,
                                                     inv_sqrt_d,
                                                     f_add,
                                                     f_scale,
                                                     filter_norm_codes,
                                                     valid_size,
                                                     dists,
                                                     filter_inner_products);
#endif
}

void
BitAnd(const uint8_t* x, const uint8_t* y, const uint64_t num_byte, uint8_t* result) {
#if defined(ENABLE_AVX512)
    simd::BitAndImpl<simd::BitTraits<simd::Avx512BitTag>>(x, y, num_byte, result, &avx2::BitAnd);
#else
    return avx2::BitAnd(x, y, num_byte, result);
#endif
}

void
BitOr(const uint8_t* x, const uint8_t* y, const uint64_t num_byte, uint8_t* result) {
#if defined(ENABLE_AVX512)
    simd::BitOrImpl<simd::BitTraits<simd::Avx512BitTag>>(x, y, num_byte, result, &avx2::BitOr);
#else
    return avx2::BitOr(x, y, num_byte, result);
#endif
}

void
BitXor(const uint8_t* x, const uint8_t* y, const uint64_t num_byte, uint8_t* result) {
#if defined(ENABLE_AVX512)
    simd::BitXorImpl<simd::BitTraits<simd::Avx512BitTag>>(x, y, num_byte, result, &avx2::BitXor);
#else
    return avx2::BitXor(x, y, num_byte, result);
#endif
}

void
BitNot(const uint8_t* x, const uint64_t num_byte, uint8_t* result) {
#if defined(ENABLE_AVX512)
    simd::BitNotImpl<simd::BitTraits<simd::Avx512BitTag>>(x, num_byte, result, &avx2::BitNot);
#else
    return avx2::BitNot(x, num_byte, result);
#endif
}

void
KacsWalk(float* data, uint64_t len) {
#if defined(ENABLE_AVX512)
    simd::KacsWalkImpl<simd::SimdTraits<simd::Avx512Tag>>(data, len, &avx2::KacsWalk);
#else
    avx2::KacsWalk(data, len);
#endif
}

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim) {
#if defined(ENABLE_AVX512)
    constexpr uint64_t kFloatsPerChunk = 64;
    uint64_t i = 0;
    for (; i + 64 <= dim; i += kFloatsPerChunk) {
        // Load 64 bits (8 bytes) from the bit sequence
        uint64_t mask_bits;
        std::memcpy(&mask_bits, &flip[i / 8], sizeof(mask_bits));

        // Split into four 16-bit mask segments
        const __mmask16 mask0 = _cvtu32_mask16(static_cast<uint32_t>(mask_bits & 0xFFFF));
        const __mmask16 mask1 = _cvtu32_mask16(static_cast<uint32_t>((mask_bits >> 16) & 0xFFFF));
        const __mmask16 mask2 = _cvtu32_mask16(static_cast<uint32_t>((mask_bits >> 32) & 0xFFFF));
        const __mmask16 mask3 = _cvtu32_mask16(static_cast<uint32_t>((mask_bits >> 48) & 0xFFFF));

        // Prepare sign-flip constant
        const __m512 sign_flip = _mm512_castsi512_ps(_mm512_set1_epi32(0x80000000));

        // Process 16 floats at a time with each mask segment
        __m512 vec0 = _mm512_loadu_ps(&data[i]);
        vec0 = _mm512_mask_xor_ps(vec0, mask0, vec0, sign_flip);
        _mm512_storeu_ps(&data[i], vec0);

        __m512 vec1 = _mm512_loadu_ps(&data[i + 16]);
        vec1 = _mm512_mask_xor_ps(vec1, mask1, vec1, sign_flip);
        _mm512_storeu_ps(&data[i + 16], vec1);

        __m512 vec2 = _mm512_loadu_ps(&data[i + 32]);
        vec2 = _mm512_mask_xor_ps(vec2, mask2, vec2, sign_flip);
        _mm512_storeu_ps(&data[i + 32], vec2);

        __m512 vec3 = _mm512_loadu_ps(&data[i + 48]);
        vec3 = _mm512_mask_xor_ps(vec3, mask3, vec3, sign_flip);
        _mm512_storeu_ps(&data[i + 48], vec3);
    }
    for (; i < dim; i++) {
        bool mask = (flip[i / 8] & (1 << (i % 8))) != 0;
        if (mask) {
            data[i] = -data[i];
        }
    }
#else
    return generic::FlipSign(flip, data, dim);
#endif
}

void
VecRescale(float* data, uint64_t dim, float val) {
#if defined(ENABLE_AVX512)
    simd::VecRescaleImpl<simd::SimdTraits<simd::Avx512Tag>>(data, dim, val, &avx2::VecRescale);
#else
    avx2::VecRescale(data, dim, val);
#endif
}

void
RotateOp(float* data, int idx, int dim_, int step) {
#if defined(ENABLE_AVX512)
    simd::RotateOpImpl<simd::SimdTraits<simd::Avx512Tag>>(data, idx, dim_, step);
#else
    avx2::RotateOp(data, idx, dim_, step);
#endif
}

#if defined(ENABLE_AVX512)
namespace {
inline __attribute__((always_inline)) __m512
fht_local16(__m512 value) {
    auto other = _mm512_permute_ps(value, 0xB1);
    value = _mm512_mask_sub_ps(_mm512_add_ps(value, other), 0xAAAA, other, value);
    other = _mm512_permute_ps(value, 0x4E);
    value = _mm512_mask_sub_ps(_mm512_add_ps(value, other), 0xCCCC, other, value);
    other = _mm512_shuffle_f32x4(value, value, 0xB1);
    value = _mm512_mask_sub_ps(_mm512_add_ps(value, other), 0xF0F0, other, value);
    other = _mm512_shuffle_f32x4(value, value, 0x4E);
    return _mm512_mask_sub_ps(_mm512_add_ps(value, other), 0xFF00, other, value);
}

template <uint32_t step>
inline __attribute__((always_inline)) void
fht_register_stage(__m512 (&values)[16]) {
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 16; i += 2 * step) {
#pragma GCC unroll 16
        for (uint32_t j = 0; j < step; ++j) {
            const auto left = values[i + j];
            const auto right = values[i + j + step];
            values[i + j] = _mm512_add_ps(left, right);
            values[i + j + step] = _mm512_sub_ps(left, right);
        }
    }
}

void
fht_register_block(float* data) {
    __m512 values[16];
#pragma GCC unroll 16
    for (uint64_t i = 0; i < 16; ++i) {
        values[i] = fht_local16(_mm512_loadu_ps(data + 16 * i));
    }
    fht_register_stage<1>(values);
    fht_register_stage<2>(values);
    fht_register_stage<4>(values);
    fht_register_stage<8>(values);
#pragma GCC unroll 16
    for (uint64_t i = 0; i < 16; ++i) {
        _mm512_storeu_ps(data + 16 * i, values[i]);
    }
}
}  // namespace
#endif

void
FHTRotate(float* data, uint64_t dim_) {
#if defined(ENABLE_AVX512)
    uint64_t n = dim_;
    uint64_t step = 1;
    if (n >= 256 and (n & 255U) == 0) {
        // Keep eight butterfly stages in registers without changing their arithmetic order.
        for (uint64_t i = 0; i < n; i += 256) {
            fht_register_block(data + i);
        }
        step = 256;
    } else if (n >= 16 and (n & 15U) == 0) {
        // Complete the four local butterfly stages in registers. The remaining
        // stages combine different 16-float blocks and retain the existing loop.
        for (uint64_t i = 0; i < n; i += 16) {
            auto value = _mm512_loadu_ps(data + i);
            auto other = _mm512_permute_ps(value, 0xB1);
            value = _mm512_mask_sub_ps(_mm512_add_ps(value, other), 0xAAAA, other, value);
            other = _mm512_permute_ps(value, 0x4E);
            value = _mm512_mask_sub_ps(_mm512_add_ps(value, other), 0xCCCC, other, value);
            other = _mm512_shuffle_f32x4(value, value, 0xB1);
            value = _mm512_mask_sub_ps(_mm512_add_ps(value, other), 0xF0F0, other, value);
            other = _mm512_shuffle_f32x4(value, value, 0x4E);
            value = _mm512_mask_sub_ps(_mm512_add_ps(value, other), 0xFF00, other, value);
            _mm512_storeu_ps(data + i, value);
        }
        step = 16;
    }
    while (step < n) {
        if (step >= 16) {  // step is the power of 2
            avx512::RotateOp(data, 0, dim_, step);
        } else if (step == 8) {
            avx2::RotateOp(data, 0, dim_, step);
        } else if (step == 4) {
            sse::RotateOp(data, 0, dim_, step);
        } else {
            generic::RotateOp(data, 0, dim_, step);
        }
        step *= 2;
    }
#else
    return generic::FHTRotate(data, dim_);
#endif
}

float
NormalizeWithCentroid(const float* from, const float* centroid, float* to, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::NormalizeWithCentroidImpl<simd::SimdTraits<simd::Avx512Tag>>(
        from, centroid, to, dim, &avx2::NormalizeWithCentroid);
#else
    return avx2::NormalizeWithCentroid(from, centroid, to, dim);
#endif
}

void
InverseNormalizeWithCentroid(
    const float* from, const float* centroid, float* to, uint64_t dim, float norm) {
#if defined(ENABLE_AVX512)
    simd::InverseNormalizeWithCentroidImpl<simd::SimdTraits<simd::Avx512Tag>>(
        from, centroid, to, dim, norm, &avx2::InverseNormalizeWithCentroid);
#else
    avx2::InverseNormalizeWithCentroid(from, centroid, to, dim, norm);
#endif
}

#if defined(ENABLE_AVX512)
namespace {
template <uint32_t bits, uint32_t count>
void
split_centered_batch4(const float* query,
                      const uint8_t* const* codes,
                      uint64_t dim,
                      float query_sum,
                      float* results) {
    const uint64_t stride = (dim + 7) / 8;
    __m512 sums[4][4];
    for (uint32_t i = 0; i < count; ++i) {
        for (auto& sum : sums[i]) {
            sum = _mm512_setzero_ps();
        }
    }
    uint64_t d = 0;
    for (; d + 64 <= dim; d += 64) {
        const auto q0 = _mm512_loadu_ps(query + d);
        const auto q1 = _mm512_loadu_ps(query + d + 16);
        const auto q2 = _mm512_loadu_ps(query + d + 32);
        const auto q3 = _mm512_loadu_ps(query + d + 48);
#pragma GCC unroll 4
        for (uint32_t i = 0; i < count; ++i) {
            auto packed = _mm512_set1_epi8(static_cast<int8_t>(-(1 << (bits - 1))));
            for (uint32_t bit = 0; bit < bits; ++bit) {
                uint64_t mask;
                std::memcpy(&mask, codes[i] + bit * stride + (d >> 3), sizeof(mask));
                const auto weight =
                    _mm512_set1_epi8(static_cast<int8_t>(1U << (bits == 3 ? bits - 1 - bit : bit)));
                packed = _mm512_mask_add_epi8(packed, mask, packed, weight);
            }
            const auto c0 =
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(packed)));
            const auto c1 =
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(packed, 1)));
            const auto c2 =
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(packed, 2)));
            const auto c3 =
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(packed, 3)));
            sums[i][0] = _mm512_fmadd_ps(c0, q0, sums[i][0]);
            sums[i][1] = _mm512_fmadd_ps(c1, q1, sums[i][1]);
            sums[i][2] = _mm512_fmadd_ps(c2, q2, sums[i][2]);
            sums[i][3] = _mm512_fmadd_ps(c3, q3, sums[i][3]);
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        results[i] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sums[i][0], sums[i][1]),
                                                        _mm512_add_ps(sums[i][2], sums[i][3])));
    }
    for (; d < dim; ++d) {
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t code = 0;
            for (uint32_t bit = 0; bit < bits; ++bit) {
                code |= ((codes[i][bit * stride + (d >> 3)] >> (d & 7)) & 1U)
                        << (bits == 3 ? bits - 1 - bit : bit);
            }
            results[i] +=
                query[d] * (static_cast<float>(code) - static_cast<float>(1U << (bits - 1)));
        }
    }
    // The signed bytes center at -4/-16; the shared query sum restores -3.5/-15.5.
    for (uint32_t i = 0; i < count; ++i) {
        results[i] += 0.5F * query_sum;
    }
}
}  // namespace
#endif

void
rabitq_three_bit_centered_batch4(const float* query,
                                 const uint8_t* const* codes,
                                 uint64_t dim,
                                 uint32_t count,
                                 float query_sum,
                                 float* results) {
#if defined(ENABLE_AVX512)
    switch (count) {
        case 0:
            return;
        case 1:
            split_centered_batch4<3, 1>(query, codes, dim, query_sum, results);
            return;
        case 2:
            split_centered_batch4<3, 2>(query, codes, dim, query_sum, results);
            return;
        case 3:
            split_centered_batch4<3, 3>(query, codes, dim, query_sum, results);
            return;
        case 4:
            split_centered_batch4<3, 4>(query, codes, dim, query_sum, results);
            return;
        default:
            break;
    }
#endif
    generic::rabitq_three_bit_centered_batch4(query, codes, dim, count, query_sum, results);
}

void
rabitq_five_bit_centered_batch4(const float* query,
                                const uint8_t* const* codes,
                                uint64_t dim,
                                uint32_t count,
                                float query_sum,
                                float* results) {
#if defined(ENABLE_AVX512)
    switch (count) {
        case 0:
            return;
        case 1:
            split_centered_batch4<5, 1>(query, codes, dim, query_sum, results);
            return;
        case 2:
            split_centered_batch4<5, 2>(query, codes, dim, query_sum, results);
            return;
        case 3:
            split_centered_batch4<5, 3>(query, codes, dim, query_sum, results);
            return;
        case 4:
            split_centered_batch4<5, 4>(query, codes, dim, query_sum, results);
            return;
        default:
            break;
    }
#endif
    generic::rabitq_five_bit_centered_batch4(query, codes, dim, count, query_sum, results);
}

}  // namespace vsag::avx512

namespace vsag::avx512 {
float
SQ8LocalComputeL2Sqr(const float* query, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::Avx512SQ8Tag>, true, 8, false, true>(
        query, nullptr, codes, dim);
#else
    return generic::SQ8LocalComputeL2Sqr(query, codes, dim);
#endif
}
float
SQ8LocalComputeCodesL2Sqr(const uint8_t* a, const uint8_t* b, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::Avx512SQ8Tag>, false, 8, false, true>(
        nullptr, a, b, dim);
#else
    return generic::SQ8LocalComputeCodesL2Sqr(a, b, dim);
#endif
}

float
SQ8LocalComputeIP(const float* query, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::Avx512SQ8Tag>, true, 8, true, true>(
        query, nullptr, codes, dim);
#else
    return generic::SQ8LocalComputeIP(query, codes, dim);
#endif
}
float
SQ8LocalComputeCodesIP(const uint8_t* a, const uint8_t* b, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::Avx512SQ8Tag>, false, 8, true, true>(
        nullptr, a, b, dim);
#else
    return generic::SQ8LocalComputeCodesIP(a, b, dim);
#endif
}

float
SQ4LocalComputeL2Sqr(const float* query, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::Avx512SQ8Tag>, true, 4, false, true>(
        query, nullptr, codes, dim);
#else
    return generic::SQ4LocalComputeL2Sqr(query, codes, dim);
#endif
}
float
SQ4LocalComputeCodesL2Sqr(const uint8_t* a, const uint8_t* b, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::Avx512SQ8Tag>, false, 4, false, true>(
        nullptr, a, b, dim);
#else
    return generic::SQ4LocalComputeCodesL2Sqr(a, b, dim);
#endif
}

float
SQ4LocalComputeIP(const float* query, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::Avx512SQ8Tag>, true, 4, true, true>(
        query, nullptr, codes, dim);
#else
    return generic::SQ4LocalComputeIP(query, codes, dim);
#endif
}
float
SQ4LocalComputeCodesIP(const uint8_t* a, const uint8_t* b, uint64_t dim) {
#if defined(ENABLE_AVX512)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::Avx512SQ8Tag>, false, 4, true, true>(
        nullptr, a, b, dim);
#else
    return generic::SQ4LocalComputeCodesIP(a, b, dim);
#endif
}

#if defined(ENABLE_AVX512)
namespace {
struct HammingAvx512Tag {};

// Per-byte population count with a 4-bit lookup table; requires AVX-512BW.
inline __m512i
hamming_popcount_epi8(__m512i v) {
    const __m512i lookup =
        _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const __m512i low_mask = _mm512_set1_epi8(0x0F);
    const __m512i low = _mm512_and_si512(v, low_mask);
    const __m512i high = _mm512_and_si512(_mm512_srli_epi16(v, 4), low_mask);
    return _mm512_add_epi8(_mm512_shuffle_epi8(lookup, low), _mm512_shuffle_epi8(lookup, high));
}

// Number of set bits of a 64-byte block, as eight 64-bit partial sums.
inline __m512i
hamming_count_bits(__m512i diff) {
    return _mm512_sad_epu8(hamming_popcount_epi8(diff), _mm512_setzero_si512());
}

// Selects the first `count` bytes of a 64-byte block (count <= 64).
inline __mmask64
hamming_byte_mask(uint64_t count) {
    return count >= 64 ? ~__mmask64{0} : static_cast<__mmask64>((uint64_t{1} << count) - 1U);
}

// Valid bits of a block that ends with the last `count` bytes of a vector: every byte is 0xFF
// except the partial last byte, which keeps only its high dim % 8 bits.
inline __m512i
hamming_tail_bits(uint64_t count, uint64_t dim) {
    const __m512i all = _mm512_set1_epi8(static_cast<char>(0xFF));
    if (dim % 8 == 0) {
        return all;
    }
    const auto last = static_cast<char>(simd::HammingTailMask(dim));
    return _mm512_mask_set1_epi8(all, __mmask64{1} << (count - 1), last);
}

// Horizontal sums of four accumulators: element k of the result is the sum of the eight 64-bit
// lanes of a<k>, which replaces four separate reductions.
inline __m256i
hamming_reduce4(__m512i a0, __m512i a1, __m512i a2, __m512i a3) {
    // Each 128-bit block b of p01 holds [a0[2b] + a0[2b + 1], a1[2b] + a1[2b + 1]].
    const __m512i p01 =
        _mm512_add_epi64(_mm512_unpacklo_epi64(a0, a1), _mm512_unpackhi_epi64(a0, a1));
    const __m512i p23 =
        _mm512_add_epi64(_mm512_unpacklo_epi64(a2, a3), _mm512_unpackhi_epi64(a2, a3));
    // The blocks of s hold [a0, a1] over lanes 0-3, [a0, a1] over lanes 4-7, then a2, a3 likewise.
    const __m512i s = _mm512_add_epi64(_mm512_shuffle_i64x2(p01, p23, _MM_SHUFFLE(2, 0, 2, 0)),
                                       _mm512_shuffle_i64x2(p01, p23, _MM_SHUFFLE(3, 1, 3, 1)));
    const __m512i halves = _mm512_shuffle_i64x2(s, s, _MM_SHUFFLE(3, 1, 2, 0));
    return _mm256_add_epi64(_mm512_castsi512_si256(halves), _mm512_extracti64x4_epi64(halves, 1));
}
}  // namespace
#endif

uint64_t
HammingDistance(const uint8_t* x, const uint8_t* y, uint64_t dim) {
#if defined(ENABLE_AVX512)
    const uint64_t full_bytes = simd::HammingFullBytes(dim);
    const uint64_t total_bytes = (dim + 7) / 8;
    if (total_bytes < 64) {
        // Vectors shorter than one block: POPCNT on 64-bit words beats a single masked block,
        // whose lookup-table count and horizontal reduction are latency-bound here.
        return simd::HammingScalarRange<HammingAvx512Tag>(x, y, 0, dim);
    }
    __m512i acc = _mm512_setzero_si512();
    uint64_t i = 0;
    for (; i + 64 <= full_bytes; i += 64) {
        const __m512i diff = _mm512_xor_si512(_mm512_loadu_si512(x + i), _mm512_loadu_si512(y + i));
        acc = _mm512_add_epi64(acc, hamming_count_bits(diff));
    }
    if (i < total_bytes) {
        // The remainder, including a partial last byte, is one masked block: masked-out bytes
        // load as zero and never fault, and the padding bits are cleared before counting.
        const uint64_t count = total_bytes - i;
        const __mmask64 mask = hamming_byte_mask(count);
        const __m512i diff =
            _mm512_and_si512(_mm512_xor_si512(_mm512_maskz_loadu_epi8(mask, x + i),
                                              _mm512_maskz_loadu_epi8(mask, y + i)),
                             hamming_tail_bits(count, dim));
        acc = _mm512_add_epi64(acc, hamming_count_bits(diff));
    }
    return static_cast<uint64_t>(_mm512_reduce_add_epi64(acc));
#else
    return avx2::HammingDistance(x, y, dim);
#endif
}

void
HammingDistanceBatch4(const uint8_t* query,
                      const uint8_t* codes1,
                      const uint8_t* codes2,
                      const uint8_t* codes3,
                      const uint8_t* codes4,
                      uint64_t dim,
                      uint64_t* results) {
#if defined(ENABLE_AVX512)
    const uint64_t full_bytes = simd::HammingFullBytes(dim);
    const uint64_t total_bytes = (dim + 7) / 8;
    if (dim % 64 == 0 and dim <= 128) {
        // One or two whole 64-bit words per code: scalar POPCNT avoids four vector reductions.
        results[0] = 0;
        results[1] = 0;
        results[2] = 0;
        results[3] = 0;
        simd::HammingScalarRangeBatch4<HammingAvx512Tag>(
            query, codes1, codes2, codes3, codes4, 0, dim, results);
        return;
    }
    __m512i acc1 = _mm512_setzero_si512();
    __m512i acc2 = _mm512_setzero_si512();
    __m512i acc3 = _mm512_setzero_si512();
    __m512i acc4 = _mm512_setzero_si512();
    uint64_t i = 0;
    for (; i + 64 <= full_bytes; i += 64) {
        const __m512i q = _mm512_loadu_si512(query + i);
        acc1 = _mm512_add_epi64(
            acc1, hamming_count_bits(_mm512_xor_si512(q, _mm512_loadu_si512(codes1 + i))));
        acc2 = _mm512_add_epi64(
            acc2, hamming_count_bits(_mm512_xor_si512(q, _mm512_loadu_si512(codes2 + i))));
        acc3 = _mm512_add_epi64(
            acc3, hamming_count_bits(_mm512_xor_si512(q, _mm512_loadu_si512(codes3 + i))));
        acc4 = _mm512_add_epi64(
            acc4, hamming_count_bits(_mm512_xor_si512(q, _mm512_loadu_si512(codes4 + i))));
    }
    if (i < total_bytes) {
        const uint64_t count = total_bytes - i;
        const __mmask64 mask = hamming_byte_mask(count);
        const __m512i q = _mm512_maskz_loadu_epi8(mask, query + i);
        const __m512i valid = hamming_tail_bits(count, dim);
        acc1 = _mm512_add_epi64(
            acc1,
            hamming_count_bits(_mm512_and_si512(
                _mm512_xor_si512(q, _mm512_maskz_loadu_epi8(mask, codes1 + i)), valid)));
        acc2 = _mm512_add_epi64(
            acc2,
            hamming_count_bits(_mm512_and_si512(
                _mm512_xor_si512(q, _mm512_maskz_loadu_epi8(mask, codes2 + i)), valid)));
        acc3 = _mm512_add_epi64(
            acc3,
            hamming_count_bits(_mm512_and_si512(
                _mm512_xor_si512(q, _mm512_maskz_loadu_epi8(mask, codes3 + i)), valid)));
        acc4 = _mm512_add_epi64(
            acc4,
            hamming_count_bits(_mm512_and_si512(
                _mm512_xor_si512(q, _mm512_maskz_loadu_epi8(mask, codes4 + i)), valid)));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(results),
                        hamming_reduce4(acc1, acc2, acc3, acc4));
#else
    avx2::HammingDistanceBatch4(query, codes1, codes2, codes3, codes4, dim, results);
#endif
}

void
HammingDistanceScan(
    const uint8_t* query, const uint8_t* codes, uint64_t dim, uint64_t count, float* dists) {
#if defined(ENABLE_AVX512)
    if (dim % 64 == 0 and dim <= 128) {
        // One or two whole words per code: the scalar POPCNT path of HammingDistanceBatch4,
        // inlined so that the four distances stay in registers until they are stored.
        const uint64_t code_size = dim / 8;
        uint64_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const uint8_t* block = codes + i * code_size;
            uint64_t results[4] = {0, 0, 0, 0};
            simd::HammingScalarRangeBatch4<HammingAvx512Tag>(query,
                                                             block,
                                                             block + code_size,
                                                             block + 2 * code_size,
                                                             block + 3 * code_size,
                                                             0,
                                                             dim,
                                                             results);
            dists[i] = simd::HammingToFloat(results[0]);
            dists[i + 1] = simd::HammingToFloat(results[1]);
            dists[i + 2] = simd::HammingToFloat(results[2]);
            dists[i + 3] = simd::HammingToFloat(results[3]);
        }
        for (; i < count; ++i) {
            dists[i] = simd::HammingToFloat(
                simd::HammingScalarRange<HammingAvx512Tag>(query, codes + i * code_size, 0, dim));
        }
        return;
    }
    simd::HammingScanByBatch4<HammingAvx512Tag>(
        query, codes, dim, count, dists, HammingDistanceBatch4, HammingDistance);
#else
    avx2::HammingDistanceScan(query, codes, dim, count, dists);
#endif
}
}  // namespace vsag::avx512

#if defined(ENABLE_AVX512)
namespace vsag::pipnn_filter::avx512 {
RelativeHashes
Hash(const float* source, const float* target, uint64_t planes) {
    const auto lanes = static_cast<__mmask16>((1U << planes) - 1);
    const auto lhs = _mm512_maskz_loadu_ps(lanes, source);
    const auto rhs = _mm512_maskz_loadu_ps(lanes, target);
    const auto forward = _mm512_mask_cmp_ps_mask(lanes, rhs, lhs, _CMP_GE_OQ);
    const auto reverse = _mm512_mask_cmp_ps_mask(lanes, lhs, rhs, _CMP_GE_OQ);
    const auto flag = (forward & reverse) == lanes ? COINCIDENT_HASH_FLAG : 0;
    return {static_cast<uint16_t>(forward | flag), static_cast<uint16_t>(reverse | flag)};
}

uint64_t
SelectKth(const float* distances, const float* thresholds, uint64_t count, uint32_t* selected) {
    uint64_t written = 0;
    auto indices = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (uint64_t i = 0; i < count; i += 16) {
        const auto remaining = count - i;
        const auto lanes =
            static_cast<__mmask16>(remaining >= 16 ? 0xffffU : (1U << remaining) - 1);
        const auto d = _mm512_maskz_loadu_ps(lanes, distances + i);
        const auto kth = _mm512_maskz_loadu_ps(lanes, thresholds + i);
        const auto keep = _mm512_mask_cmp_ps_mask(lanes, d, kth, _CMP_LE_OQ);
        if (keep != 0) {
            _mm512_mask_compressstoreu_epi32(selected + written, keep, indices);
            written += std::popcount(static_cast<unsigned>(keep));
        }
        indices = _mm512_add_epi32(indices, _mm512_set1_epi32(16));
    }
    return written;
}
}  // namespace vsag::pipnn_filter::avx512
#endif
