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
#if defined(ENABLE_NEON)
#include <arm_neon.h>

#include "simd/kernels/kernels.h"
#include "simd/kernels/rabitq_binary.h"
#include "simd/pipnn_half_scalar.h"
#include "simd/traits/simd_traits_neon.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "kernels/local_sq_compute.h"
#include "kernels/rabitq_residual4.h"
#include "kernels/rabitq_small_bitplanes.h"
#include "simd.h"
#include "simd/kernels/hamming_compute.h"
#include "sq4_local_simd.h"
#include "sq8_local_simd.h"

#if defined(ENABLE_NEON)
#include "simd/kernels/rabitq_pack_128.h"
#endif

namespace vsag::neon {

float
L2Sqr(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* pVect1 = (float*)pVect1v;
    auto* pVect2 = (float*)pVect2v;
    auto qty = *((uint64_t*)qty_ptr);
    return neon::FP32ComputeL2Sqr(pVect1, pVect2, qty);
}

float
InnerProduct(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* pVect1 = (float*)pVect1v;
    auto* pVect2 = (float*)pVect2v;
    auto qty = *((uint64_t*)qty_ptr);
    return neon::FP32ComputeIP(pVect1, pVect2, qty);
}

float
InnerProductDistance(const void* pVect1, const void* pVect2, const void* qty_ptr) {
    return 1.0f - neon::InnerProduct(pVect1, pVect2, qty_ptr);
}

float
INT8L2Sqr(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* pVect1 = (int8_t*)pVect1v;
    auto* pVect2 = (int8_t*)pVect2v;
    auto qty = *((uint64_t*)qty_ptr);

    return neon::INT8ComputeL2Sqr(pVect1, pVect2, qty);
}

float
INT8InnerProduct(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* pVect1 = (int8_t*)pVect1v;
    auto* pVect2 = (int8_t*)pVect2v;
    auto qty = *((uint64_t*)qty_ptr);
    return neon::INT8ComputeIP(pVect1, pVect2, qty);
}

float
INT8InnerProductDistance(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    return -neon::INT8InnerProduct(pVect1v, pVect2v, qty_ptr);
}

#if defined(ENABLE_NEON)
__inline float32x4x3_t __attribute__((__always_inline__))
vcvt3_f32_f16(const float16x4x3_t a) {
    float32x4x3_t c;
    c.val[0] = vcvt_f32_f16(a.val[0]);
    c.val[1] = vcvt_f32_f16(a.val[1]);
    c.val[2] = vcvt_f32_f16(a.val[2]);
    return c;
}

__inline float32x4x2_t __attribute__((__always_inline__))
vcvt2_f32_f16(const float16x4x2_t a) {
    float32x4x2_t c;
    c.val[0] = vcvt_f32_f16(a.val[0]);
    c.val[1] = vcvt_f32_f16(a.val[1]);
    return c;
}

__inline float32x4x3_t __attribute__((__always_inline__))
vcvt3_f32_half(const uint16x4x3_t x) {
    float32x4x3_t c;
    c.val[0] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(x.val[0]), 16));
    c.val[1] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(x.val[1]), 16));
    c.val[2] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(x.val[2]), 16));
    return c;
}

__inline float32x4x2_t __attribute__((__always_inline__))
vcvt2_f32_half(const uint16x4x2_t x) {
    float32x4x2_t c;
    c.val[0] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(x.val[0]), 16));
    c.val[1] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(x.val[1]), 16));
    return c;
}
__inline float32x4_t __attribute__((__always_inline__))
vcvt_f32_half(const uint16x4_t x) {
    return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(x), 16));
}

#endif

// calculate the dist between each pq kmeans centers and corresponding pq query dim value.
void
PQDistanceFloat256(const void* single_dim_centers, float single_dim_val, void* result) {
#if defined(ENABLE_NEON)
    simd::PQDistanceFloat256Impl<simd::SimdTraits<simd::NeonTag>>(
        single_dim_centers, single_dim_val, result, &generic::PQDistanceFloat256);
#else
    return generic::PQDistanceFloat256(single_dim_centers, single_dim_val, result);
#endif
}

float
FP32ComputeIP(const float* query, const float* codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::ComputeIPImpl<simd::SimdTraits<simd::NeonTag>>(
        query, codes, dim, &generic::FP32ComputeIP);
#else
    return generic::FP32ComputeIP(query, codes, dim);
#endif
}

float
FP32ComputeL2Sqr(const float* query, const float* codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::ComputeL2SqrImpl<simd::SimdTraits<simd::NeonTag>>(
        query, codes, dim, &generic::FP32ComputeL2Sqr);
#else
    return vsag::generic::FP32ComputeL2Sqr(query, codes, dim);
#endif
}

void
FP32SparseAccumulate(float* RESTRICT dists,
                     const uint16_t* RESTRICT ids,
                     const float* RESTRICT vals,
                     float query_val,
                     uint32_t num) {
#if defined(ENABLE_NEON)
    constexpr uint32_t kWidth = 4;
    const float32x4_t query = vdupq_n_f32(query_val);
    uint32_t i = 0;
    for (; num - i >= kWidth; i += kWidth) {
        const float32x4_t values = vld1q_f32(vals + i);
        float deltas[4];
        vst1q_f32(deltas, vmulq_f32(values, query));
        // Ordered updates preserve repeated IDs within and across blocks.
        for (uint32_t lane = 0; lane < kWidth; ++lane) {
            dists[ids[i + lane]] += deltas[lane];
        }
    }
    if (i < num) {
        generic::FP32SparseAccumulate(dists, ids + i, vals + i, query_val, num - i);
    }
#else
    generic::FP32SparseAccumulate(dists, ids, vals, query_val, num);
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
#if defined(ENABLE_NEON)
    simd::ComputeBatch4Impl<simd::SimdTraits<simd::NeonTag>, simd::Batch4Kind::IP>(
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
        &generic::FP32ComputeIPBatch4);
#else
    return generic::FP32ComputeIPBatch4(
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
#if defined(ENABLE_NEON)
    simd::ComputeBatch4Impl<simd::SimdTraits<simd::NeonTag>, simd::Batch4Kind::L2>(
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
        &generic::FP32ComputeL2SqrBatch4);
#else
    return generic::FP32ComputeL2SqrBatch4(
        query, dim, codes1, codes2, codes3, codes4, result1, result2, result3, result4);
#endif
}

void
FP32Sub(const float* x, const float* y, float* z, uint64_t dim) {
#if defined(ENABLE_NEON)
    simd::BinaryOpImpl<simd::SimdTraits<simd::NeonTag>, simd::BinaryOp::Sub>(
        x, y, z, dim, &generic::FP32Sub);
#else
    return generic::FP32Sub(x, y, z, dim);
#endif
}

void
FP32Add(const float* x, const float* y, float* z, uint64_t dim) {
#if defined(ENABLE_NEON)
    simd::BinaryOpImpl<simd::SimdTraits<simd::NeonTag>, simd::BinaryOp::Add>(
        x, y, z, dim, &generic::FP32Add);
#else
    return generic::FP32Add(x, y, z, dim);
#endif
}

void
FP32Mul(const float* x, const float* y, float* z, uint64_t dim) {
#if defined(ENABLE_NEON)
    simd::BinaryOpImpl<simd::SimdTraits<simd::NeonTag>, simd::BinaryOp::Mul>(
        x, y, z, dim, &generic::FP32Mul);
#else
    return generic::FP32Mul(x, y, z, dim);
#endif
}

void
FP32Div(const float* x, const float* y, float* z, uint64_t dim) {
#if defined(ENABLE_NEON)
    simd::BinaryOpImpl<simd::SimdTraits<simd::NeonTag>, simd::BinaryOp::Div>(
        x, y, z, dim, &generic::FP32Div);
#else
    return generic::FP32Div(x, y, z, dim);
#endif
}

float
FP32ReduceAdd(const float* x, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::ReduceAddImpl<simd::SimdTraits<simd::NeonTag>>(x, dim, &generic::FP32ReduceAdd);
#else
    return generic::FP32ReduceAdd(x, dim);
#endif
}

#if defined(ENABLE_NEON)
__inline uint16x8_t __attribute__((__always_inline__))
load_4_short(const uint16_t* data) {
    uint16_t tmp[] = {data[3], 0, data[2], 0, data[1], 0, data[0], 0};
    return vld1q_u16(tmp);
}
#endif

float
BF16ComputeIP(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::HalfComputeIPImpl<simd::BF16Traits<simd::NeonBF16Tag>>(
        query, codes, dim, &generic::BF16ComputeIP);
#else
    return generic::BF16ComputeIP(query, codes, dim);
#endif
}

float
BF16ComputeL2Sqr(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::HalfComputeL2SqrImpl<simd::BF16Traits<simd::NeonBF16Tag>>(
        query, codes, dim, &generic::BF16ComputeL2Sqr);
#else
    return generic::BF16ComputeL2Sqr(query, codes, dim);
#endif
}

float
FP16ComputeIP(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::HalfComputeIPImpl<simd::FP16Traits<simd::NeonFP16Tag>>(
        query, codes, dim, &generic::FP16ComputeIP);
#else
    return generic::FP16ComputeIP(query, codes, dim);
#endif
}

float
FP16ComputeL2Sqr(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::HalfComputeL2SqrImpl<simd::FP16Traits<simd::NeonFP16Tag>>(
        query, codes, dim, &generic::FP16ComputeL2Sqr);
#else
    return generic::FP16ComputeL2Sqr(query, codes, dim);
#endif
}

void
FP16SparseAccumulate(float* RESTRICT dists,
                     const uint16_t* RESTRICT ids,
                     const uint16_t* RESTRICT vals,
                     float query_val,
                     uint32_t num) {
#if defined(ENABLE_NEON)
    constexpr uint32_t kWidth = 4;
    const float32x4_t query = vdupq_n_f32(query_val);
    uint32_t i = 0;
    for (; num - i >= kWidth; i += kWidth) {
        const uint32x4_t half = vmovl_u16(vld1_u16(vals + i));
        // Match the sparse codec's historical bit expansion, including
        // exponent 0 and 31, rather than IEEE half conversion.
        const uint32x4_t sign = vshlq_n_u32(vandq_u32(half, vdupq_n_u32(0x8000)), 16);
        const uint32x4_t magnitude = vaddq_u32(
            vshlq_n_u32(vandq_u32(half, vdupq_n_u32(0x7fff)), 13), vdupq_n_u32(112U << 23));
        const float32x4_t values = vreinterpretq_f32_u32(vorrq_u32(sign, magnitude));
        float deltas[4];
        vst1q_f32(deltas, vmulq_f32(values, query));
        // Ordered updates preserve repeated IDs within and across blocks.
        for (uint32_t lane = 0; lane < kWidth; ++lane) {
            dists[ids[i + lane]] += deltas[lane];
        }
    }
    if (i < num) {
        generic::FP16SparseAccumulate(dists, ids + i, vals + i, query_val, num - i);
    }
#else
    generic::FP16SparseAccumulate(dists, ids, vals, query_val, num);
#endif
}

#if defined(ENABLE_NEON)
__inline float32x4_t __attribute__((__always_inline__))
load_4_uint8_to_float(const uint8_t* data) {
    uint32x4_t code_values = {data[0], data[1], data[2], data[3]};
    return vcvtq_f32_u32(code_values);
}

__inline void __attribute__((__always_inline__))
load_8_uint8_to_float(const uint8_t* data, float32x4_t& low, float32x4_t& high) {
    uint8x8_t code_vec = vld1_u8(data);
    uint16x8_t code_16 = vmovl_u8(code_vec);
    uint32x4_t code_32_low = vmovl_u16(vget_low_u16(code_16));
    uint32x4_t code_32_high = vmovl_u16(vget_high_u16(code_16));
    low = vcvtq_f32_u32(code_32_low);
    high = vcvtq_f32_u32(code_32_high);
}

__inline void __attribute__((__always_inline__))
load_16_uint8_to_float(
    const uint8_t* data, float32x4_t& f0, float32x4_t& f1, float32x4_t& f2, float32x4_t& f3) {
    uint8x16_t code_vec = vld1q_u8(data);
    uint16x8_t code_16_low = vmovl_u8(vget_low_u8(code_vec));
    uint16x8_t code_16_high = vmovl_u8(vget_high_u8(code_vec));

    uint32x4_t code_32_0 = vmovl_u16(vget_low_u16(code_16_low));
    uint32x4_t code_32_1 = vmovl_u16(vget_high_u16(code_16_low));
    uint32x4_t code_32_2 = vmovl_u16(vget_low_u16(code_16_high));
    uint32x4_t code_32_3 = vmovl_u16(vget_high_u16(code_16_high));

    f0 = vcvtq_f32_u32(code_32_0);
    f1 = vcvtq_f32_u32(code_32_1);
    f2 = vcvtq_f32_u32(code_32_2);
    f3 = vcvtq_f32_u32(code_32_3);
}

__inline void __attribute__((__always_inline__))
load_12_uint8_to_float(const uint8_t* data, float32x4_t& f0, float32x4_t& f1, float32x4_t& f2) {
    // Load 12 bytes
    uint8x8_t code_low = vld1_u8(data);                             // Load first 8 bytes
    uint32x4_t code_last = {data[8], data[9], data[10], data[11]};  // Load last 4 bytes

    uint16x8_t code_16 = vmovl_u8(code_low);
    uint32x4_t code_32_0 = vmovl_u16(vget_low_u16(code_16));
    uint32x4_t code_32_1 = vmovl_u16(vget_high_u16(code_16));

    f0 = vcvtq_f32_u32(code_32_0);
    f1 = vcvtq_f32_u32(code_32_1);
    f2 = vcvtq_f32_u32(code_last);
}
#endif

float
INT8ComputeL2Sqr(const int8_t* RESTRICT query, const int8_t* RESTRICT codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::Int8ComputeL2SqrImpl<simd::Int8Traits<simd::NeonInt8Tag>>(
        query, codes, dim, &generic::INT8ComputeL2Sqr);
#else
    return generic::INT8ComputeL2Sqr(query, codes, dim);
#endif
}

float
INT8ComputeIP(const int8_t* __restrict query, const int8_t* __restrict codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::Int8ComputeIPImpl<simd::Int8Traits<simd::NeonInt8Tag>>(
        query, codes, dim, &generic::INT8ComputeIP);
#else
    return generic::INT8ComputeIP(query, codes, dim);
#endif
}

float
SQ8ComputeIP(const float* RESTRICT query,
             const uint8_t* RESTRICT codes,
             const float* RESTRICT lower_bound,
             const float* RESTRICT diff,
             uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::SQ8ComputeIPImpl<simd::SQ8Traits<simd::NeonSQ8Tag>>(
        query, codes, lower_bound, diff, dim, &generic::SQ8ComputeIP);
#else
    return generic::SQ8ComputeIP(query, codes, lower_bound, diff, dim);
#endif
}

float
SQ8ComputeL2Sqr(const float* RESTRICT query,
                const uint8_t* RESTRICT codes,
                const float* RESTRICT lower_bound,
                const float* RESTRICT diff,
                uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::SQ8ComputeL2SqrImpl<simd::SQ8Traits<simd::NeonSQ8Tag>>(
        query, codes, lower_bound, diff, dim, &generic::SQ8ComputeL2Sqr);
#else
    return generic::SQ8ComputeL2Sqr(query, codes, lower_bound, diff, dim);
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
#if defined(ENABLE_NEON)
    simd::SQ8ComputeL2SqrBatch4Impl<simd::SQ8Traits<simd::NeonSQ8Tag>>(query,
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
                                                                       &generic::SQ8ComputeL2Sqr);
#else
    vsag::SQ8ComputeL2SqrBatch4Fallback(
        query, codes1, codes2, codes3, codes4, lower_bound, diff, dim, dist1, dist2, dist3, dist4);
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
#if defined(ENABLE_NEON)
    simd::SQ8ComputeIPBatch4Impl<simd::SQ8Traits<simd::NeonSQ8Tag>>(query,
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
                                                                    &generic::SQ8ComputeIP);
#else
    vsag::SQ8ComputeIPBatch4Fallback(
        query, codes1, codes2, codes3, codes4, lower_bound, diff, dim, dist1, dist2, dist3, dist4);
#endif
}

float
SQ8ComputeCodesIP(const uint8_t* RESTRICT codes1,
                  const uint8_t* RESTRICT codes2,
                  const float* RESTRICT lower_bound,
                  const float* RESTRICT diff,
                  uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::SQ8ComputeCodesIPImpl<simd::SQ8Traits<simd::NeonSQ8Tag>>(
        codes1, codes2, lower_bound, diff, dim, &generic::SQ8ComputeCodesIP);
#else
    return generic::SQ8ComputeCodesIP(codes1, codes2, lower_bound, diff, dim);
#endif
}

float
SQ8ComputeCodesL2Sqr(const uint8_t* RESTRICT codes1,
                     const uint8_t* RESTRICT codes2,
                     const float* RESTRICT lower_bound,
                     const float* RESTRICT diff,
                     uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::SQ8ComputeCodesL2SqrImpl<simd::SQ8Traits<simd::NeonSQ8Tag>>(
        codes1, codes2, lower_bound, diff, dim, &generic::SQ8ComputeCodesL2Sqr);
#else
    return generic::SQ8ComputeCodesL2Sqr(codes1, codes2, lower_bound, diff, dim);
#endif
}

void
SQ8SparseAccumulate(float* RESTRICT dists,
                    const uint16_t* RESTRICT ids,
                    const uint8_t* RESTRICT vals,
                    float query_val,
                    uint32_t num) {
#if defined(ENABLE_NEON)
    constexpr uint32_t kWidth = 8;
    const float32x4_t query = vdupq_n_f32(query_val);
    uint32_t i = 0;
    for (; num - i >= kWidth; i += kWidth) {
        const uint8x8_t bytes = vld1_u8(vals + i);
        const uint16x8_t halfwords = vmovl_u8(bytes);
        const float32x4_t values = vcvtq_f32_u32(vmovl_u16(vget_low_u16(halfwords)));
        float deltas[8];
        vst1q_f32(deltas, vmulq_f32(values, query));
        const float32x4_t upper = vcvtq_f32_u32(vmovl_u16(vget_high_u16(halfwords)));
        vst1q_f32(deltas + 4, vmulq_f32(upper, query));
        // Ordered updates preserve repeated IDs within and across blocks.
        for (uint32_t lane = 0; lane < kWidth; ++lane) {
            dists[ids[i + lane]] += deltas[lane];
        }
    }
    if (i < num) {
        generic::SQ8SparseAccumulate(dists, ids + i, vals + i, query_val, num - i);
    }
#else
    generic::SQ8SparseAccumulate(dists, ids, vals, query_val, num);
#endif
}

float
SQ4ComputeIP(const float* RESTRICT query,
             const uint8_t* RESTRICT codes,
             const float* RESTRICT lower_bound,
             const float* RESTRICT diff,
             uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::SQ4ComputeIPImpl<simd::SQ4Traits<simd::NeonSQ4Tag>>(
        query, codes, lower_bound, diff, dim, &generic::SQ4ComputeIP);
#else
    return generic::SQ4ComputeIP(query, codes, lower_bound, diff, dim);
#endif
}

float
SQ4ComputeL2Sqr(const float* RESTRICT query,
                const uint8_t* RESTRICT codes,
                const float* RESTRICT lower_bound,
                const float* RESTRICT diff,
                uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::SQ4ComputeL2SqrImpl<simd::SQ4Traits<simd::NeonSQ4Tag>>(
        query, codes, lower_bound, diff, dim, &generic::SQ4ComputeL2Sqr);
#else
    return generic::SQ4ComputeL2Sqr(query, codes, lower_bound, diff, dim);
#endif
}

float
SQ4ComputeCodesIP(const uint8_t* RESTRICT codes1,
                  const uint8_t* RESTRICT codes2,
                  const float* RESTRICT lower_bound,
                  const float* RESTRICT diff,
                  uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::SQ4ComputeCodesIPImpl<simd::SQ4Traits<simd::NeonSQ4Tag>>(
        codes1, codes2, lower_bound, diff, dim, &generic::SQ4ComputeCodesIP);
#else
    return generic::SQ4ComputeCodesIP(codes1, codes2, lower_bound, diff, dim);
#endif
}

float
SQ4ComputeCodesL2Sqr(const uint8_t* RESTRICT codes1,
                     const uint8_t* RESTRICT codes2,
                     const float* RESTRICT lower_bound,
                     const float* RESTRICT diff,
                     uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::SQ4ComputeCodesL2SqrImpl<simd::SQ4Traits<simd::NeonSQ4Tag>>(
        codes1, codes2, lower_bound, diff, dim, &generic::SQ4ComputeCodesL2Sqr);
#else
    return generic::SQ4ComputeCodesL2Sqr(codes1, codes2, lower_bound, diff, dim);
#endif
}

#if defined(ENABLE_NEON)
__inline void __attribute__((__always_inline__))
compute_part(const uint8x16_t& a_vec, const uint8x16_t& b_vec, uint32x4_t& sum) {
    uint8x8_t a_lo = vget_low_u8(a_vec);
    uint8x8_t a_hi = vget_high_u8(a_vec);
    uint8x8_t b_lo = vget_low_u8(b_vec);
    uint8x8_t b_hi = vget_high_u8(b_vec);

    uint16x8_t prod_lo = vmull_u8(a_lo, b_lo);
    uint16x8_t prod_hi = vmull_u8(a_hi, b_hi);

    uint32x4_t sum_lo = vaddl_u16(vget_low_u16(prod_lo), vget_high_u16(prod_lo));
    uint32x4_t sum_hi = vaddl_u16(vget_low_u16(prod_hi), vget_high_u16(prod_hi));

    sum = vaddq_u32(sum, sum_lo);
    sum = vaddq_u32(sum, sum_hi);
}
#endif

float
SQ4UniformComputeCodesIP(const uint8_t* RESTRICT codes1,
                         const uint8_t* RESTRICT codes2,
                         uint64_t dim) {
#if defined(ENABLE_NEON)
    if (dim == 0) {
        return 0.0f;
    }

    uint32x4_t sum = vdupq_n_u32(0);
    uint64_t d = 0;

    for (; d + 31 < dim; d += 32) {
        uint8x16_t a = vld1q_u8(codes1 + (d >> 1));
        uint8x16_t b = vld1q_u8(codes2 + (d >> 1));
        uint8x16_t mask = vdupq_n_u8(0x0f);

        uint8x16_t a_low = vandq_u8(a, mask);
        uint8x16_t a_high = vandq_u8(vshrq_n_u8(a, 4), mask);
        uint8x16_t b_low = vandq_u8(b, mask);
        uint8x16_t b_high = vandq_u8(vshrq_n_u8(b, 4), mask);

        compute_part(a_low, b_low, sum);
        compute_part(a_high, b_high, sum);
    }
    int scalar_sum =
        generic::SQ4UniformComputeCodesIP(codes1 + (d >> 1), codes2 + (d >> 1), dim - d);

    return static_cast<float>(vaddvq_u32(sum) + scalar_sum);
#else
    return generic::SQ4UniformComputeCodesIP(codes1, codes2, dim);
#endif
}

float
SQ8UniformComputeCodesIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t d) {
#if defined(ENABLE_NEON)
    uint32x4_t sum_ = vdupq_n_u32(0);
    while (d >= 16) {
        uint8x16_t a = vld1q_u8(codes1);
        uint8x16_t b = vld1q_u8(codes2);

        uint16x8_t a_low = vmovl_u8(vget_low_u8(a));
        uint16x8_t a_high = vmovl_u8(vget_high_u8(a));
        uint16x8_t b_low = vmovl_u8(vget_low_u8(b));
        uint16x8_t b_high = vmovl_u8(vget_high_u8(b));

        uint32x4_t a_low_low = vmovl_u16(vget_low_u16(a_low));
        uint32x4_t a_low_high = vmovl_u16(vget_high_u16(a_low));
        uint32x4_t a_high_low = vmovl_u16(vget_low_u16(a_high));
        uint32x4_t a_high_high = vmovl_u16(vget_high_u16(a_high));

        uint32x4_t b_low_low = vmovl_u16(vget_low_u16(b_low));
        uint32x4_t b_low_high = vmovl_u16(vget_high_u16(b_low));
        uint32x4_t b_high_low = vmovl_u16(vget_low_u16(b_high));
        uint32x4_t b_high_high = vmovl_u16(vget_high_u16(b_high));

        sum_ = vaddq_u32(sum_, vmulq_u32(a_low_low, b_low_low));
        sum_ = vaddq_u32(sum_, vmulq_u32(a_low_high, b_low_high));
        sum_ = vaddq_u32(sum_, vmulq_u32(a_high_low, b_high_low));
        sum_ = vaddq_u32(sum_, vmulq_u32(a_high_high, b_high_high));

        codes1 += 16;
        codes2 += 16;
        d -= 16;
    }

    if (d >= 8) {
        uint8x8_t a = vld1_u8(codes1);
        uint8x8_t b = vld1_u8(codes2);

        uint16x8_t a_ext = vmovl_u8(a);
        uint16x8_t b_ext = vmovl_u8(b);

        uint32x4_t a_low = vmovl_u16(vget_low_u16(a_ext));
        uint32x4_t a_high = vmovl_u16(vget_high_u16(a_ext));
        uint32x4_t b_low = vmovl_u16(vget_low_u16(b_ext));
        uint32x4_t b_high = vmovl_u16(vget_high_u16(b_ext));

        sum_ = vaddq_u32(sum_, vmulq_u32(a_low, b_low));
        sum_ = vaddq_u32(sum_, vmulq_u32(a_high, b_high));

        codes1 += 8;
        codes2 += 8;
        d -= 8;
    }

    int32_t rem_sum = 0;
    for (uint64_t i = 0; i < d; ++i) {
        rem_sum += static_cast<int32_t>(codes1[i]) * static_cast<int32_t>(codes2[i]);
    }

    // accumulate the total sum
    return static_cast<float>(vaddvq_u32(sum_) + rem_sum);
#else
    return generic::SQ8UniformComputeCodesIP(codes1, codes2, d);
#endif
}

#if defined(ENABLE_NEON)
namespace {

struct NeonSQ8UniformBatchOps {
    using Acc = uint32x4_t;
    static constexpr uint64_t Width = 16;

    static inline Acc
    zero() {
        return vdupq_n_u32(0);
    }

    static inline uint8x16_t
    load_query(const uint8_t* query) {
        return vld1q_u8(query);
    }

    static inline Acc
    accumulate(Acc sum, uint8x16_t query, const uint8_t* codes) {
        const auto c = vld1q_u8(codes);
        sum = vpadalq_u16(sum, vmull_u8(vget_low_u8(query), vget_low_u8(c)));
        return vpadalq_u16(sum, vmull_high_u8(query, c));
    }

    static inline uint32_t
    reduce(Acc sum) {
        return vaddvq_u32(sum);
    }
};

}  // namespace
#endif

void
SQ8UniformComputeCodesIPBatch(const uint8_t* RESTRICT query,
                              const uint8_t* RESTRICT codes,
                              uint64_t dim,
                              uint64_t n_codes,
                              uint64_t code_stride,
                              float* RESTRICT out) {
#if defined(ENABLE_NEON)
    simd::SQ8UniformComputeCodesIPBatchImpl<NeonSQ8UniformBatchOps>(
        query, codes, dim, n_codes, code_stride, out, &neon::SQ8UniformComputeCodesIP);
#else
    generic::SQ8UniformComputeCodesIPBatch(query, codes, dim, n_codes, code_stride, out);
#endif
}

#if defined(ENABLE_NEON)
__inline void __attribute__((__always_inline__))
extract_12_bits_to_mask(const uint8_t* bits,
                        uint64_t bit_offset,
                        uint32x4_t& mask0,
                        uint32x4_t& mask1,
                        uint32x4_t& mask2) {
    uint64_t byte_idx = bit_offset / 8;
    uint64_t bit_start = bit_offset % 8;

    uint32_t mask_bits;
    if (bit_start <= 4) {
        // 12 bits span at most 2 bytes
        mask_bits =
            (bits[byte_idx] >> bit_start) | ((uint32_t)bits[byte_idx + 1] << (8 - bit_start));
    } else {
        // 12 bits span 3 bytes
        mask_bits = (bits[byte_idx] >> bit_start) |
                    ((uint32_t)bits[byte_idx + 1] << (8 - bit_start)) |
                    ((uint32_t)bits[byte_idx + 2] << (16 - bit_start));
    }
    mask_bits &= 0xFFF;  // Keep only 12 bits

    // Create mask vectors for 12 elements (4+4+4)
    mask0 = (uint32x4_t){(mask_bits & 0x001) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x002) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x004) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x008) ? 0xFFFFFFFF : 0};
    mask1 = (uint32x4_t){(mask_bits & 0x010) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x020) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x040) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x080) ? 0xFFFFFFFF : 0};
    mask2 = (uint32x4_t){(mask_bits & 0x100) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x200) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x400) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x800) ? 0xFFFFFFFF : 0};
}

__inline void __attribute__((__always_inline__))
extract_8_bits_to_mask(const uint8_t* bits,
                       uint64_t bit_offset,
                       uint32x4_t& mask0,
                       uint32x4_t& mask1) {
    uint64_t byte_idx = bit_offset / 8;
    uint64_t bit_start = bit_offset % 8;

    uint16_t mask_bits;
    if (bit_start == 0) {
        mask_bits = bits[byte_idx];
    } else {
        mask_bits =
            (bits[byte_idx] >> bit_start) | ((uint16_t)bits[byte_idx + 1] << (8 - bit_start));
    }
    mask_bits &= 0xFF;  // Keep only 8 bits

    // Create mask vectors for 8 elements (4+4)
    mask0 = (uint32x4_t){(mask_bits & 0x01) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x02) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x04) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x08) ? 0xFFFFFFFF : 0};
    mask1 = (uint32x4_t){(mask_bits & 0x10) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x20) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x40) ? 0xFFFFFFFF : 0,
                         (mask_bits & 0x80) ? 0xFFFFFFFF : 0};
}

__inline uint32x4_t __attribute__((__always_inline__))
extract_4_bits_to_mask(const uint8_t* bits, uint64_t bit_offset) {
    uint64_t byte_idx = bit_offset / 8;
    uint64_t bit_start = bit_offset % 8;

    uint8_t mask_bits;
    if (bit_start <= 4) {
        mask_bits = (bits[byte_idx] >> bit_start) & 0xF;
    } else {
        mask_bits = ((bits[byte_idx] >> bit_start) | (bits[byte_idx + 1] << (8 - bit_start))) & 0xF;
    }

    return (uint32x4_t){(mask_bits & 0x1) ? 0xFFFFFFFF : 0,
                        (mask_bits & 0x2) ? 0xFFFFFFFF : 0,
                        (mask_bits & 0x4) ? 0xFFFFFFFF : 0,
                        (mask_bits & 0x8) ? 0xFFFFFFFF : 0};
}
#endif
float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::RaBitQFloatScalarIPImpl<simd::SQ8Traits<simd::NeonSQ8Tag>>(
        vector, codes, dim, &generic::RaBitQFloatSQIP);
#else
    return generic::RaBitQFloatSQIP(vector, codes, dim);
#endif
}

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim) {
#if defined(ENABLE_NEON)
    constexpr uint64_t kBytesPerIteration = 16;
    constexpr uint64_t kIterationsPerBlock = 128;
    uint64_t result = 0;
    uint64_t i = 0;
    while (i + kBytesPerIteration <= dim) {
        uint32x4_t sum = vdupq_n_u32(0);
        uint64_t iterations = 0;
        for (; iterations < kIterationsPerBlock and i + kBytesPerIteration <= dim;
             ++iterations, i += kBytesPerIteration) {
            const uint8x16_t code1 = vld1q_u8(codes1 + i);
            const uint8x16_t code2 = vld1q_u8(codes2 + i);
            sum = vpadalq_u16(sum, vmull_u8(vget_low_u8(code1), vget_low_u8(code2)));
            sum = vpadalq_u16(sum, vmull_high_u8(code1, code2));
        }
        result += static_cast<uint64_t>(vaddvq_u32(sum));
    }
    return result + generic::RaBitQCodeCodeIP(codes1 + i, codes2 + i, dim - i);
#else
    return generic::RaBitQCodeCodeIP(codes1, codes2, dim);
#endif
}
void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits) {
#if defined(ENABLE_NEON)
    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t weights_data[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x8_t weights = vld1_u8(weights_data);
    const uint8x8_t one = vdup_n_u8(1);
    uint64_t d = 0;
    for (; d + 8 <= dim; d += 8) {
        const uint8x8_t values = vld1_u8(scalar_codes + d);
        const uint64_t byte_index = d / 8;
        for (uint32_t bit = 0; bit < total_bits; ++bit) {
            const int8x8_t shift = vdup_n_s8(-static_cast<int8_t>(bit));
            const uint8x8_t bits = vand_u8(vshl_u8(values, shift), one);
            const uint16x4_t sum16 = vpaddl_u8(vmul_u8(bits, weights));
            const uint32x2_t sum32 = vpaddl_u16(sum16);
            const uint64x1_t sum64 = vpaddl_u32(sum32);
            auto* plane = simd::RaBitQGetSplitPlane(
                filter_planes, supplement_planes, plane_bytes, total_bits, filter_bits, bit);
            plane[byte_index] = static_cast<uint8_t>(vget_lane_u64(sum64, 0));
        }
    }
    simd::RaBitQPackScalarToSplitPlanesTail(
        scalar_codes, filter_planes, supplement_planes, dim, total_bits, filter_bits, d);
#else
    generic::RaBitQPackScalarToSplitPlanes(
        scalar_codes, filter_planes, supplement_planes, dim, total_bits, filter_bits);
#endif
}

uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim) {
#if defined(ENABLE_NEON)
    if (dim == 0)
        return 0;

    uint32_t result = 0;
    uint64_t num_bytes = (dim + 7) / 8;

    for (uint64_t bit_pos = 0; bit_pos < 4; ++bit_pos) {
        const uint8_t* codes_ptr = codes + bit_pos * num_bytes;
        uint32x4_t popcnt_sum = vdupq_n_u32(0);

        uint64_t i = 0;
        for (; i + 15 < num_bytes; i += 16) {
            uint8x16_t code_vec = vld1q_u8(codes_ptr + i);
            uint8x16_t bits_vec = vld1q_u8(bits + i);
            uint8x16_t and_vec = vandq_u8(code_vec, bits_vec);
            uint8x16_t cnt_vec = vcntq_u8(and_vec);
            uint16x8_t sum_low = vpaddlq_u8(cnt_vec);
            uint32x4_t sum_32 = vpaddlq_u16(sum_low);
            popcnt_sum = vaddq_u32(popcnt_sum, sum_32);
        }

        uint32_t bit_count = vaddvq_u32(popcnt_sum);

        for (; i < num_bytes; i++) {
            uint8_t bitwise_and = codes_ptr[i] & bits[i];
            bit_count += __builtin_popcount(bitwise_and);
        }

        result += bit_count << bit_pos;
    }

    return result;
#else
    return generic::RaBitQSQ4UBinaryIP(codes, bits, dim);
#endif
}
#if defined(ENABLE_NEON)
namespace {
struct NeonBinaryTraits : simd::SimdTraits<simd::NeonTag> {
    static FloatVec
    select_nibble(uint8_t byte, FloatVec pos, FloatVec neg) {
        const uint32x4_t bits = {1, 2, 4, 8};
        return vbslq_f32(vtstq_u32(vdupq_n_u32(byte), bits), pos, neg);
    }

    using ByteVec = uint8x16_t;
    using CountVec = uint32x4_t;
    static constexpr uint64_t ByteWidth = 16;

    static CountVec
    zero_counts() {
        return vdupq_n_u32(0);
    }
    static ByteVec
    load_bytes(const uint8_t* p) {
        return vld1q_u8(p);
    }
    static ByteVec
    bit_and(ByteVec a, ByteVec b) {
        return vandq_u8(a, b);
    }
    static CountVec
    accumulate(CountVec sum, ByteVec value) {
        return vpadalq_u16(sum, vpaddlq_u8(vcntq_u8(value)));
    }
    static uint32_t
    reduce_counts(CountVec sum) {
        return vaddvq_u32(sum);
    }
};
}  // namespace
#endif

uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim) {
#if defined(ENABLE_NEON)
    uint64_t result;
    simd::RaBitQSQ4UBinary<NeonBinaryTraits, 1, true>(codes, {bits}, dim, &result);
    return result;
#else
    return generic::RaBitQSQ4UBinaryIPWithBaseSum(codes, bits, dim);
#endif
}

void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results) {
#if defined(ENABLE_NEON)
    simd::RaBitQSQ4UBinary<NeonBinaryTraits, 4, true>(
        codes, {bits1, bits2, bits3, bits4}, dim, results);
#else
    generic::RaBitQSQ4UBinaryIPWithBaseSumBatch4(codes, bits1, bits2, bits3, bits4, dim, results);
#endif
}

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d) {
#if defined(ENABLE_NEON)
    if (dim == 0) {
        return 0.0f;
    }

    if (dim < 4) {
        return generic::RaBitQFloatBinaryIP(vector, bits, dim, inv_sqrt_d);
    }

    uint64_t d = 0;
    float32x4_t sum = vdupq_n_f32(0.0f);
    // A small scale selects the raw 0/1 dot product. Use the same weights
    // for vectorized blocks and tail lanes (not +/-0 when the scale is zero).
    const float positive = inv_sqrt_d > 1e-3 ? inv_sqrt_d : 1.0F;
    const float negative = inv_sqrt_d > 1e-3 ? -inv_sqrt_d : 0.0F;
    const float32x4_t inv_sqrt_d_vec = vdupq_n_f32(positive);
    const float32x4_t neg_inv_sqrt_d_vec = vdupq_n_f32(negative);

    for (; d + 11 < dim; d += 12) {
        __builtin_prefetch(vector + d + 24, 0, 1);

        float32x4x3_t vec_values = vld1q_f32_x3(vector + d);

        // Extract 12 bits and create mask vectors
        uint32x4_t bit_mask0, bit_mask1, bit_mask2;
        extract_12_bits_to_mask(bits, d, bit_mask0, bit_mask1, bit_mask2);

        // Create conditional selection vectors for all 12 elements
        float32x4x3_t b_vec;
        b_vec.val[0] = vbslq_f32(bit_mask0, inv_sqrt_d_vec, neg_inv_sqrt_d_vec);
        b_vec.val[1] = vbslq_f32(bit_mask1, inv_sqrt_d_vec, neg_inv_sqrt_d_vec);
        b_vec.val[2] = vbslq_f32(bit_mask2, inv_sqrt_d_vec, neg_inv_sqrt_d_vec);

        // Fused multiply-accumulate for all 12 elements
        sum = vfmaq_f32(sum, b_vec.val[0], vec_values.val[0]);
        sum = vfmaq_f32(sum, b_vec.val[1], vec_values.val[1]);
        sum = vfmaq_f32(sum, b_vec.val[2], vec_values.val[2]);
    }

    uint64_t remaining = dim - d;

    if (remaining >= 8) {
        float32x4x2_t vec_values = vld1q_f32_x2(vector + d);

        uint32x4_t bit_mask0, bit_mask1;
        extract_8_bits_to_mask(bits, d, bit_mask0, bit_mask1);

        float32x4x2_t b_vec;
        b_vec.val[0] = vbslq_f32(bit_mask0, inv_sqrt_d_vec, neg_inv_sqrt_d_vec);
        b_vec.val[1] = vbslq_f32(bit_mask1, inv_sqrt_d_vec, neg_inv_sqrt_d_vec);

        sum = vfmaq_f32(sum, b_vec.val[0], vec_values.val[0]);
        sum = vfmaq_f32(sum, b_vec.val[1], vec_values.val[1]);
        d += 8;
        remaining -= 8;
    }

    if (remaining >= 4) {
        float32x4_t vec_values = vld1q_f32(vector + d);
        uint32x4_t bit_mask = extract_4_bits_to_mask(bits, d);
        float32x4_t b_vec = vbslq_f32(bit_mask, inv_sqrt_d_vec, neg_inv_sqrt_d_vec);
        sum = vfmaq_f32(sum, b_vec, vec_values);
        d += 4;
        remaining -= 4;
    }

    float32x4_t res_vec = vdupq_n_f32(0.0f);
    float32x4_t res_b = vdupq_n_f32(0.0f);

    if (remaining >= 3) {
        res_vec = vld1q_lane_f32(vector + d, res_vec, 2);
        uint64_t byte_idx = d / 8;
        uint64_t bit_idx = d % 8;
        bool bit_set = (bits[byte_idx] & (1 << bit_idx)) != 0;
        res_b = vsetq_lane_f32(bit_set ? positive : negative, res_b, 2);
        d++;
        remaining--;
    }

    if (remaining >= 2) {
        res_vec = vld1q_lane_f32(vector + d, res_vec, 1);
        uint64_t byte_idx = d / 8;
        uint64_t bit_idx = d % 8;
        bool bit_set = (bits[byte_idx] & (1 << bit_idx)) != 0;
        res_b = vsetq_lane_f32(bit_set ? positive : negative, res_b, 1);
        d++;
        remaining--;
    }

    if (remaining >= 1) {
        res_vec = vld1q_lane_f32(vector + d, res_vec, 0);
        uint64_t byte_idx = d / 8;
        uint64_t bit_idx = d % 8;
        bool bit_set = (bits[byte_idx] & (1 << bit_idx)) != 0;
        res_b = vsetq_lane_f32(bit_set ? positive : negative, res_b, 0);
    }

    if (dim > d) {
        sum = vfmaq_f32(sum, res_b, res_vec);
    }

    return vaddvq_f32(sum);
#else
    return generic::RaBitQFloatBinaryIP(vector, bits, dim, inv_sqrt_d);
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
#if defined(ENABLE_NEON)
    simd::RaBitQBinaryIP4Lane<NeonBinaryTraits>(
        vector, {bits1, bits2, bits3, bits4}, dim, inv_sqrt_d, results);
#else
    generic::RaBitQFloatBinaryIPBatch4(
        vector, bits1, bits2, bits3, bits4, dim, inv_sqrt_d, results);
#endif
}

#if defined(ENABLE_NEON)
namespace {
struct SmallBitplaneTraits : simd::SimdTraits<simd::NeonTag> {
    static FloatVec
    SelectBits(uint8_t bits, FloatVec value) {
        const uint32x4_t masks = {1, 2, 4, 8};
        return vreinterpretq_f32_u32(
            vandq_u32(vtstq_u32(vdupq_n_u32(bits), masks), vreinterpretq_u32_f32(value)));
    }
};
}  // namespace
#endif

float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
#if defined(ENABLE_NEON)
    float results[1];
    const uint8_t* codes[] = {bits};
    simd::ComputeSmallBitplaneIP<SmallBitplaneTraits, 2, true>(vector, codes, dim, 0, results);
    return results[0];
#else
    return generic::RaBitQFloatTwoBitCenteredIP(vector, bits, dim);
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
#if defined(ENABLE_NEON)

    const uint8_t* codes[] = {bits1, bits2, bits3, bits4};
    simd::ComputeSmallBitplaneIP<SmallBitplaneTraits, 2, true>(vector, codes, dim, 0, results);

#else
    generic::RaBitQFloatTwoBitCenteredIPBatch4(vector, bits1, bits2, bits3, bits4, dim, results);
#endif
}

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
#if defined(ENABLE_NEON)
    float results[1];
    const uint8_t* codes[] = {bits};
    simd::ComputeSmallBitplaneIP<SmallBitplaneTraits, 3, true>(vector, codes, dim, 0, results);
    return results[0];
#else
    return generic::RaBitQFloatThreeBitCenteredIP(vector, bits, dim);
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
#if defined(ENABLE_NEON)

    const uint8_t* codes[] = {bits1, bits2, bits3, bits4};
    simd::ComputeSmallBitplaneIP<SmallBitplaneTraits, 3, true>(vector, codes, dim, 0, results);

#else
    generic::RaBitQFloatThreeBitCenteredIPBatch4(vector, bits1, bits2, bits3, bits4, dim, results);
#endif
}

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
#if defined(ENABLE_NEON)
    float results[1];
    const uint8_t* codes[] = {bits};
    simd::ComputeSmallBitplaneIP<SmallBitplaneTraits, 4, true>(vector, codes, dim, 0, results);
    return results[0];
#else
    return generic::RaBitQFloatFourBitCenteredIP(vector, bits, dim);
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
#if defined(ENABLE_NEON)

    const uint8_t* codes[] = {bits1, bits2, bits3, bits4};
    simd::ComputeSmallBitplaneIP<SmallBitplaneTraits, 4, true>(vector, codes, dim, 0, results);

#else
    generic::RaBitQFloatFourBitCenteredIPBatch4(vector, bits1, bits2, bits3, bits4, dim, results);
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
#if defined(ENABLE_NEON)

    const uint8_t* codes[] = {bits1, bits2, bits3, bits4};
    simd::ComputeSmallBitplaneIP<SmallBitplaneTraits, 3, false>(
        vector, codes, dim, reorder_bits, results);

#else
    generic::RaBitQFloatThreeBitIPBatch4(
        vector, bits1, bits2, bits3, bits4, dim, reorder_bits, results);
#endif
}

float
RaBitQFloatThreeBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits) {
    return RaBitQFloatMultiBitIPByLookup(lookup, bits, dim, reorder_bits, 3);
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

float
RaBitQFloatMultiBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits,
                              uint32_t filter_bits) {
#if defined(ENABLE_NEON)
    const uint8_t* codes[] = {bits};
    float results[1];
    simd::ComputeSmallLookupIP<simd::SimdTraits<simd::NeonTag>>(
        lookup, codes, dim, reorder_bits, filter_bits, results);
    return results[0];
#else
    return generic::RaBitQFloatMultiBitIPByLookup(lookup, bits, dim, reorder_bits, filter_bits);
#endif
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
#if defined(ENABLE_NEON)
    const uint8_t* codes[] = {bits1, bits2, bits3, bits4};

    simd::ComputeSmallLookupIP<simd::SimdTraits<simd::NeonTag>>(
        lookup, codes, dim, reorder_bits, filter_bits, results);

#else
    generic::RaBitQFloatMultiBitIPBatch4ByLookup(
        lookup, bits1, bits2, bits3, bits4, dim, reorder_bits, filter_bits, results);
#endif
}

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits) {
#if defined(ENABLE_NEON)
    return simd::ComputeSmallPlanarIP<SmallBitplaneTraits>(
        vector, one_bit_code, supplement_code, dim, supplement_bits);
#else
    return generic::RaBitQFloatSplitCodeIP(
        vector, one_bit_code, supplement_code, dim, supplement_bits);
#endif
}

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits) {
#if defined(ENABLE_NEON)
    if (supplement_bits == 0) {
        return 0.0F;
    }
    return simd::ComputeSmallPlanarIP<SmallBitplaneTraits>(
        vector, nullptr, supplement_code, dim, supplement_bits);
#else
    return generic::RaBitQFloatSupplementCodeIP(vector, supplement_code, dim, supplement_bits);
#endif
}

void
DivScalar(const float* from, float* to, uint64_t dim, float scalar) {
#if defined(ENABLE_NEON)
    simd::DivScalarImpl<simd::SimdTraits<simd::NeonTag>>(
        from, to, dim, scalar, &generic::DivScalar);
#else
    generic::DivScalar(from, to, dim, scalar);
#endif
}

float
Normalize(const float* from, float* to, uint64_t dim) {
    float norm = std::sqrt(neon::FP32ComputeIP(from, from, dim));
    neon::DivScalar(from, to, dim, norm);
    return norm;
}

#if defined(ENABLE_NEON)
__inline uint16x8_t __attribute__((__always_inline__))
shuffle_16_char(const uint8x16_t* a, const uint8x16_t* b) {
    int8x16_t tbl = vreinterpretq_s8_u8(*a);
    uint8x16_t idx = *b;
    uint8x16_t idx_masked = vandq_u8(idx, vdupq_n_u8(0x8F));  // avoid using meaningless bits

    return vreinterpretq_u16_s8(vqtbl1q_s8(tbl, idx_masked));
}
#endif

void
Prefetch(const void* data) {
#if defined(ENABLE_NEON)
    __builtin_prefetch(data, 0, 3);
#endif
};

void
PQFastScanLookUp32(const uint8_t* RESTRICT lookup_table,
                   const uint8_t* RESTRICT codes,
                   uint64_t pq_dim,
                   int32_t* RESTRICT result) {
#if defined(ENABLE_NEON)
    uint32x4_t sum[4];
    for (uint64_t i = 0; i < 4; ++i) {
        sum[i] = vdupq_n_u32(0);
    }
    // Each 16-bit lane accumulates one lookup byte (<= 255) per iteration and
    // would overflow after ~258 of them, so periodically drain the int16
    // partials into the int32 result and reset the accumulators.
    constexpr uint64_t kFlushInterval = 32;
    uint64_t since_flush = 0;
    auto flush = [&]() {
        alignas(16) uint16_t temp[8];
        for (int64_t k = 0; k < 4; ++k) {
            vst1q_u16(temp, vreinterpretq_u16_u32(sum[k]));
            for (int64_t j = 0; j < 8; j++) {
                result[k * 8 + j] += temp[j];
            }
            sum[k] = vdupq_n_u32(0);
        }
    };
    const auto sign4 = vdupq_n_u8(0x0F);
    const auto sign8 = vdupq_n_u16(0xFF);

    for (uint64_t i = 0; i < pq_dim; ++i) {
        auto dict = vld1q_u8(lookup_table);
        auto code = vld1q_u8(codes);
        lookup_table += 16;
        codes += 16;

        auto code1 = vandq_u8(code, sign4);
        auto code2 = vandq_u8(vshrq_n_u8(code, 4), sign4);
        auto res1 = shuffle_16_char(&dict, &code1);
        auto res2 = shuffle_16_char(&dict, &code2);
        sum[0] = vaddq_u32(sum[0], vreinterpretq_u32_u16(vandq_u16(res1, sign8)));
        sum[1] = vaddq_u32(sum[1], vreinterpretq_u32_u16(vshrq_n_u16(res1, 8)));
        sum[2] = vaddq_u32(sum[2], vreinterpretq_u32_u16(vandq_u16(res2, sign8)));
        sum[3] = vaddq_u32(sum[3], vreinterpretq_u32_u16(vshrq_n_u16(res2, 8)));
        if (++since_flush == kFlushInterval) {
            flush();
            since_flush = 0;
        }
    }
    flush();
#else
    generic::PQFastScanLookUp32(lookup_table, codes, pq_dim, result);
#endif
}

void
PQFastScanLookUp32HighAcc(const uint8_t* RESTRICT low_lookup_table,
                          const uint8_t* RESTRICT high_lookup_table,
                          const uint8_t* RESTRICT codes,
                          uint64_t pq_dim,
                          int32_t* RESTRICT result) {
#if defined(ENABLE_NEON) && defined(__aarch64__)
    const auto nibble = vdupq_n_u8(15);
    uint32x4_t sums[8];
    for (int i = 0; i < 8; ++i) {
        sums[i] = vreinterpretq_u32_s32(vld1q_s32(result + 4 * i));
    }
    for (uint64_t j = 0; j < pq_dim; ++j) {
        const auto lo = vld1q_u8(low_lookup_table + 16 * j);
        const auto hi = vld1q_u8(high_lookup_table + 16 * j);
        const auto code = vld1q_u8(codes + 16 * j);
        const uint8x16_t indices[] = {vandq_u8(code, nibble), vshrq_n_u8(code, 4)};
        for (int half = 0; half < 2; ++half) {
            const auto lows = vqtbl1q_u8(lo, indices[half]);
            const auto highs = vqtbl1q_u8(hi, indices[half]);
            const uint8x16_t low_bytes[] = {vuzp1q_u8(lows, lows), vuzp2q_u8(lows, lows)};
            const uint8x16_t high_bytes[] = {vuzp1q_u8(highs, highs), vuzp2q_u8(highs, highs)};
            for (int p = 0; p < 2; ++p) {
                const auto values = vorrq_u16(vmovl_u8(vget_low_u8(low_bytes[p])),
                                              vshll_n_u8(vget_low_u8(high_bytes[p]), 8));
                const int slot = 4 * half + 2 * p;
                sums[slot] = vaddw_u16(sums[slot], vget_low_u16(values));
                sums[slot + 1] = vaddw_high_u16(sums[slot + 1], values);
            }
        }
    }
    for (int i = 0; i < 8; ++i) {
        vst1q_s32(result + 4 * i, vreinterpretq_s32_u32(sums[i]));
    }
#else
    generic::PQFastScanLookUp32HighAcc(low_lookup_table, high_lookup_table, codes, pq_dim, result);
#endif
}

void
PQFastScanLookUp32HighAccOverwrite(const uint8_t* RESTRICT low_lookup_table,
                                   const uint8_t* RESTRICT high_lookup_table,
                                   const uint8_t* RESTRICT codes,
                                   uint64_t pq_dim,
                                   int32_t* RESTRICT result) {
    for (uint64_t lane = 0; lane < 32; ++lane) {
        result[lane] = 0;
    }
    PQFastScanLookUp32HighAcc(low_lookup_table, high_lookup_table, codes, pq_dim, result);
}

uint32_t
FP32LessThan32Mask(const float* values, float limit) {
#if defined(ENABLE_NEON) && defined(__aarch64__)
    const uint32x4_t weights = {1, 2, 4, 8};
    const auto cutoff = vdupq_n_f32(limit);
    uint32_t result = 0;
    for (unsigned i = 0; i < 32; i += 4) {
        const auto lanes = vcltq_f32(vld1q_f32(values + i), cutoff);
        result |= vaddvq_u32(vandq_u32(lanes, weights)) << i;
    }
    return result;
#else
    return generic::FP32LessThan32Mask(values, limit);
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
#if defined(ENABLE_NEON)
    return simd::RaBitQResidual4<simd::SimdTraits<simd::NeonTag>>(
        accumulators,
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
        filter_inner_products,
        [](const int32_t* p) { return vcvtq_f32_s32(vld1q_s32(p)); });
#else
    return generic::RaBitQFastScan32ResidualPostprocess(accumulators,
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
#if defined(ENABLE_NEON)
    simd::BitAndImpl<simd::BitTraits<simd::NeonBitTag>>(x, y, num_byte, result, &generic::BitAnd);
#else
    return generic::BitAnd(x, y, num_byte, result);
#endif
}

void
BitOr(const uint8_t* x, const uint8_t* y, const uint64_t num_byte, uint8_t* result) {
#if defined(ENABLE_NEON)
    simd::BitOrImpl<simd::BitTraits<simd::NeonBitTag>>(x, y, num_byte, result, &generic::BitOr);
#else
    return generic::BitOr(x, y, num_byte, result);
#endif
}

void
BitXor(const uint8_t* x, const uint8_t* y, const uint64_t num_byte, uint8_t* result) {
#if defined(ENABLE_NEON)
    simd::BitXorImpl<simd::BitTraits<simd::NeonBitTag>>(x, y, num_byte, result, &generic::BitXor);
#else
    return generic::BitXor(x, y, num_byte, result);
#endif
}

void
BitNot(const uint8_t* x, const uint64_t num_byte, uint8_t* result) {
#if defined(ENABLE_NEON)
    simd::BitNotImpl<simd::BitTraits<simd::NeonBitTag>>(x, num_byte, result, &generic::BitNot);
#else
    return generic::BitNot(x, num_byte, result);
#endif
}
void
KacsWalk(float* data, uint64_t len) {
#if defined(ENABLE_NEON)
    simd::KacsWalkImpl<simd::SimdTraits<simd::NeonTag>>(data, len, &generic::KacsWalk);
#else
    generic::KacsWalk(data, len);
#endif
}

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim) {
#if defined(ENABLE_NEON)
    uint64_t i = 0;

    for (; i + 3 < dim; i += 4) {
        uint8_t byte_val = flip[i / 8];
        uint8_t bit_offset = i % 8;

        uint8_t four_bits = byte_val >> bit_offset;
        if (bit_offset > 4 && (i / 8 + 1) < (dim + 7) / 8) {
            four_bits |= flip[i / 8 + 1] << (8 - bit_offset);
        }

        float32x4_t vec = vld1q_f32(data + i);

        uint32x4_t sign_mask = {(four_bits & 1) ? 0x80000000 : 0,
                                (four_bits & 2) ? 0x80000000 : 0,
                                (four_bits & 4) ? 0x80000000 : 0,
                                (four_bits & 8) ? 0x80000000 : 0};

        vec = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vec), sign_mask));
        vst1q_f32(data + i, vec);
    }

    for (; i < dim; i++) {
        bool mask = (flip[i / 8] & (1 << (i % 8))) != 0;
        if (mask) {
            data[i] = -data[i];
        }
    }
#else
    generic::FlipSign(flip, data, dim);
#endif
}

void
VecRescale(float* data, uint64_t dim, float val) {
#if defined(ENABLE_NEON)
    simd::VecRescaleImpl<simd::SimdTraits<simd::NeonTag>>(data, dim, val, &generic::VecRescale);
#else
    generic::VecRescale(data, dim, val);
#endif
}

void
RotateOp(float* data, int idx, int dim_, int step) {
#if defined(ENABLE_NEON)
    simd::RotateOpImpl<simd::SimdTraits<simd::NeonTag>>(data, idx, dim_, step);
#else
    generic::RotateOp(data, idx, dim_, step);
#endif
}

void
FHTRotate(float* data, uint64_t dim_) {
#if defined(ENABLE_NEON)
    uint64_t n = dim_;
    uint64_t step = 1;
    while (step < n) {
        if (step >= 4) {
            neon::RotateOp(data, 0, dim_, step);
        } else {
            generic::RotateOp(data, 0, dim_, step);
        }
        step *= 2;
    }
#else
    generic::FHTRotate(data, dim_);
#endif
}

float
NormalizeWithCentroid(const float* from, const float* centroid, float* to, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::NormalizeWithCentroidImpl<simd::SimdTraits<simd::NeonTag>>(
        from, centroid, to, dim, &generic::NormalizeWithCentroid);
#else
    return generic::NormalizeWithCentroid(from, centroid, to, dim);
#endif
}

void
InverseNormalizeWithCentroid(
    const float* from, const float* centroid, float* to, uint64_t dim, float norm) {
#if defined(ENABLE_NEON)
    simd::InverseNormalizeWithCentroidImpl<simd::SimdTraits<simd::NeonTag>>(
        from, centroid, to, dim, norm, &generic::InverseNormalizeWithCentroid);
#else
    generic::InverseNormalizeWithCentroid(from, centroid, to, dim, norm);
#endif
}

}  // namespace vsag::neon

namespace vsag::neon {
float
SQ8LocalComputeL2Sqr(const float* query, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::NeonSQ8Tag>, true, 8, false, true>(
        query, nullptr, codes, dim);
#else
    return generic::SQ8LocalComputeL2Sqr(query, codes, dim);
#endif
}
float
SQ8LocalComputeCodesL2Sqr(const uint8_t* a, const uint8_t* b, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::NeonSQ8Tag>, false, 8, false, true>(
        nullptr, a, b, dim);
#else
    return generic::SQ8LocalComputeCodesL2Sqr(a, b, dim);
#endif
}

float
SQ8LocalComputeIP(const float* query, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::NeonSQ8Tag>, true, 8, true, true>(
        query, nullptr, codes, dim);
#else
    return generic::SQ8LocalComputeIP(query, codes, dim);
#endif
}
float
SQ8LocalComputeCodesIP(const uint8_t* a, const uint8_t* b, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::NeonSQ8Tag>, false, 8, true, true>(
        nullptr, a, b, dim);
#else
    return generic::SQ8LocalComputeCodesIP(a, b, dim);
#endif
}

float
SQ4LocalComputeL2Sqr(const float* query, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::NeonSQ8Tag>, true, 4, false, true>(
        query, nullptr, codes, dim);
#else
    return generic::SQ4LocalComputeL2Sqr(query, codes, dim);
#endif
}
float
SQ4LocalComputeCodesL2Sqr(const uint8_t* a, const uint8_t* b, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::NeonSQ8Tag>, false, 4, false, true>(
        nullptr, a, b, dim);
#else
    return generic::SQ4LocalComputeCodesL2Sqr(a, b, dim);
#endif
}

float
SQ4LocalComputeIP(const float* query, const uint8_t* codes, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::NeonSQ8Tag>, true, 4, true, true>(
        query, nullptr, codes, dim);
#else
    return generic::SQ4LocalComputeIP(query, codes, dim);
#endif
}
float
SQ4LocalComputeCodesIP(const uint8_t* a, const uint8_t* b, uint64_t dim) {
#if defined(ENABLE_NEON)
    return simd::LocalSQCompute<simd::SQ8Traits<simd::NeonSQ8Tag>, false, 4, true, true>(
        nullptr, a, b, dim);
#else
    return generic::SQ4LocalComputeCodesIP(a, b, dim);
#endif
}

#if defined(ENABLE_NEON)
namespace {
struct HammingNeonTag {};

// vcntq_u8 yields at most 8 per byte and vpadalq_u8 folds two bytes into each uint16 lane, so a
// lane grows by at most 16 per 16-byte block; flushing every 2048 blocks keeps it below 65536.
constexpr uint64_t K_HAMMING_NEON_BLOCK = 16;
constexpr uint64_t K_HAMMING_NEON_BLOCKS_PER_FLUSH = 2048;

inline uint16x8_t
hamming_accumulate(uint16x8_t acc, uint8x16_t a, const uint8_t* b) {
    return vpadalq_u8(acc, vcntq_u8(veorq_u8(a, vld1q_u8(b))));
}
}  // namespace
#endif

uint64_t
HammingDistance(const uint8_t* x, const uint8_t* y, uint64_t dim) {
#if defined(ENABLE_NEON)
    const uint64_t full_bytes = simd::HammingFullBytes(dim);
    uint64x2_t total = vdupq_n_u64(0);
    uint64_t i = 0;
    while (i + K_HAMMING_NEON_BLOCK <= full_bytes) {
        const uint64_t blocks =
            std::min((full_bytes - i) / K_HAMMING_NEON_BLOCK, K_HAMMING_NEON_BLOCKS_PER_FLUSH);
        const uint64_t end = i + blocks * K_HAMMING_NEON_BLOCK;
        uint16x8_t acc = vdupq_n_u16(0);
        for (; i < end; i += K_HAMMING_NEON_BLOCK) {
            acc = hamming_accumulate(acc, vld1q_u8(x + i), y + i);
        }
        total = vpadalq_u32(total, vpaddlq_u16(acc));
    }
    return vaddvq_u64(total) + simd::HammingScalarRange<HammingNeonTag>(x, y, i, dim);
#else
    return generic::HammingDistance(x, y, dim);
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
#if defined(ENABLE_NEON)
    const uint64_t full_bytes = simd::HammingFullBytes(dim);
    uint64x2_t total1 = vdupq_n_u64(0);
    uint64x2_t total2 = vdupq_n_u64(0);
    uint64x2_t total3 = vdupq_n_u64(0);
    uint64x2_t total4 = vdupq_n_u64(0);
    uint64_t i = 0;
    while (i + K_HAMMING_NEON_BLOCK <= full_bytes) {
        const uint64_t blocks =
            std::min((full_bytes - i) / K_HAMMING_NEON_BLOCK, K_HAMMING_NEON_BLOCKS_PER_FLUSH);
        const uint64_t end = i + blocks * K_HAMMING_NEON_BLOCK;
        uint16x8_t acc1 = vdupq_n_u16(0);
        uint16x8_t acc2 = vdupq_n_u16(0);
        uint16x8_t acc3 = vdupq_n_u16(0);
        uint16x8_t acc4 = vdupq_n_u16(0);
        for (; i < end; i += K_HAMMING_NEON_BLOCK) {
            const uint8x16_t q = vld1q_u8(query + i);
            acc1 = hamming_accumulate(acc1, q, codes1 + i);
            acc2 = hamming_accumulate(acc2, q, codes2 + i);
            acc3 = hamming_accumulate(acc3, q, codes3 + i);
            acc4 = hamming_accumulate(acc4, q, codes4 + i);
        }
        total1 = vpadalq_u32(total1, vpaddlq_u16(acc1));
        total2 = vpadalq_u32(total2, vpaddlq_u16(acc2));
        total3 = vpadalq_u32(total3, vpaddlq_u16(acc3));
        total4 = vpadalq_u32(total4, vpaddlq_u16(acc4));
    }
    results[0] = vaddvq_u64(total1);
    results[1] = vaddvq_u64(total2);
    results[2] = vaddvq_u64(total3);
    results[3] = vaddvq_u64(total4);
    simd::HammingScalarRangeBatch4<HammingNeonTag>(
        query, codes1, codes2, codes3, codes4, i, dim, results);
#else
    generic::HammingDistanceBatch4(query, codes1, codes2, codes3, codes4, dim, results);
#endif
}

void
HammingDistanceScan(
    const uint8_t* query, const uint8_t* codes, uint64_t dim, uint64_t count, float* dists) {
#if defined(ENABLE_NEON)
    simd::HammingScanByBatch4<HammingNeonTag>(
        query, codes, dim, count, dists, HammingDistanceBatch4, HammingDistance);
#else
    generic::HammingDistanceScan(query, codes, dim, count, dists);
#endif
}
}  // namespace vsag::neon

#if defined(ENABLE_NEON)
// PiPNN half preparation uses separate multiply and add with a fixed reduction order.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#endif
namespace vsag::pipnn_half::detail {
namespace {
template <Format format>
float32x4_t
DecodeFour(const uint16_t* in) {
    const auto wide = vmovl_u16(vld1_u16(in));
    if constexpr (format == Format::BF16) {
        return vreinterpretq_f32_u32(vshlq_n_u32(wide, 16));
    } else {
        const auto sign = vshlq_n_u32(vandq_u32(wide, vdupq_n_u32(0x8000)), 16);
        const auto exponent = vandq_u32(vshrq_n_u32(wide, 10), vdupq_n_u32(31));
        const auto fraction = vandq_u32(wide, vdupq_n_u32(1023));
        const auto norm = vorrq_u32(vshlq_n_u32(vaddq_u32(exponent, vdupq_n_u32(112)), 23),
                                    vshlq_n_u32(fraction, 13));
        const auto special = vorrq_u32(vdupq_n_u32(0x7f800000), vshlq_n_u32(fraction, 13));
        const auto scaled = vmulq_n_f32(vcvtq_f32_u32(fraction), 0x1p-24F);
        const auto bits = vbslq_u32(vceqq_u32(exponent, vdupq_n_u32(0)),
                                    vreinterpretq_u32_f32(scaled),
                                    vbslq_u32(vceqq_u32(exponent, vdupq_n_u32(31)), special, norm));
        return vreinterpretq_f32_u32(vorrq_u32(sign, bits));
    }
}

template <Format format>
void
DecodeRowNEON(const uint16_t* src, float* dst, uint64_t dim) {
    uint64_t i = 0;
    for (; dim - i >= 4; i += 4) {
        vst1q_f32(dst + i, DecodeFour<format>(src + i));
    }
    if (i != dim) {
        DecodeRowScalar<format>(src + i, dst + i, dim - i);
    }
}

template <Format format, bool square>
float
PreparationNEON(const uint16_t* a, const float* b, uint64_t dim) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
    auto sum = vdupq_n_f32(0);
    uint64_t i = 0;
    for (; dim - i >= 4; i += 4) {
        const auto left = DecodeFour<format>(a + i);
        const auto right = square ? left : vld1q_f32(b + i);
        sum = vaddq_f32(sum, vmulq_f32(left, right));
    }
    const auto pairs = vadd_f32(vget_low_f32(sum), vget_high_f32(sum));
    float result = vget_lane_f32(pairs, 0) + vget_lane_f32(pairs, 1);
    for (; i < dim; ++i) {
        const auto left = Decode(a[i], format);
        result += left * (square ? left : b[i]);
    }
    return result;
}
}  // namespace

Dispatch
ResolveNEONDispatch() {
    return {DecodeRowNEON<Format::FP16>,
            DecodeRowNEON<Format::BF16>,
            [](const uint16_t* a, const float* b, uint64_t dim, Format format) {
                if (format == Format::FP16) {
                    return b ? PreparationNEON<Format::FP16, false>(a, b, dim)
                             : PreparationNEON<Format::FP16, true>(a, b, dim);
                }
                return b ? PreparationNEON<Format::BF16, false>(a, b, dim)
                         : PreparationNEON<Format::BF16, true>(a, b, dim);
            }};
}
}  // namespace vsag::pipnn_half::detail
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif
