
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

#include <cstring>

#include "kernels/local_sq_compute.h"
#include "simd.h"
#include "simd/int8_simd.h"
#include "simd/kernels/hamming_compute.h"
#include "simd/kernels/kernels.h"
#include "simd/kernels/rabitq_compute.h"
#include "simd/kernels/rabitq_pack.h"
#include "simd/rabitq_refine_simd.h"
#include "simd/traits/simd_traits_generic.h"
#include "sq4_local_simd.h"
#include "sq8_local_simd.h"
#include "utils/float_utils.h"

namespace vsag::generic {

float
L2Sqr(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* pVect1 = (float*)pVect1v;
    auto* pVect2 = (float*)pVect2v;
    uint64_t qty = *((uint64_t*)qty_ptr);

    float res = 0.0f;
    for (uint64_t i = 0; i < qty; i++) {
        float t = *pVect1 - *pVect2;
        pVect1++;
        pVect2++;
        res += t * t;
    }
    return res;
}

float
InnerProduct(const void* pVect1, const void* pVect2, const void* qty_ptr) {
    uint64_t qty = *((uint64_t*)qty_ptr);
    float res = 0;
    for (unsigned i = 0; i < qty; i++) {
        res += ((float*)pVect1)[i] * ((float*)pVect2)[i];
    }
    return res;
}

float
InnerProductDistance(const void* pVect1, const void* pVect2, const void* qty_ptr) {
    return 1.0f - InnerProduct(pVect1, pVect2, qty_ptr);
}

float
INT8L2Sqr(const void* pVect1v, const void* pVect2v, const void* qty_ptr) {
    auto* pVect1 = (int8_t*)pVect1v;
    auto* pVect2 = (int8_t*)pVect2v;
    uint64_t qty = *((uint64_t*)qty_ptr);

    float res = 0.0f;
    for (uint64_t i = 0; i < qty; ++i) {
        float t = static_cast<float>(*pVect1 - *pVect2);
        pVect1++;
        pVect2++;
        res += t * t;
    }

    return res;
}

float
INT8InnerProduct(const void* pVect1, const void* pVect2, const void* qty_ptr) {
    uint64_t qty = *((uint64_t*)qty_ptr);
    auto* vec1 = (int8_t*)pVect1;
    auto* vec2 = (int8_t*)pVect2;
    double res = 0;
    for (uint64_t i = 0; i < qty; i++) {
        res += vec1[i] * vec2[i];
    }
    return static_cast<float>(res);
}

float
INT8InnerProductDistance(const void* pVect1, const void* pVect2, const void* qty_ptr) {
    return -INT8InnerProduct(pVect1, pVect2, qty_ptr);
}

void
PQDistanceFloat256(const void* single_dim_centers, float single_dim_val, void* result) {
    const auto* float_centers = (const float*)single_dim_centers;
    auto* float_result = (float*)result;
    for (uint64_t idx = 0; idx < 256; idx++) {
        double diff = float_centers[idx] - single_dim_val;
        float_result[idx] += (float)(diff * diff);
    }
}

float
FP32ComputeIP(const float* RESTRICT query, const float* RESTRICT codes, uint64_t dim) {
    return simd::ComputeIPImpl<simd::SimdTraits<simd::GenericTag>>(query, codes, dim);
}

float
FP32ComputeL2Sqr(const float* RESTRICT query, const float* RESTRICT codes, uint64_t dim) {
    return simd::ComputeL2SqrImpl<simd::SimdTraits<simd::GenericTag>>(query, codes, dim);
}

void
FP32SparseAccumulate(float* RESTRICT dists,
                     const uint16_t* RESTRICT ids,
                     const float* RESTRICT vals,
                     float query_val,
                     uint32_t num) {
    for (uint32_t i = 0; i < num; ++i) {
        dists[ids[i]] += vals[i] * query_val;
    }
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
    simd::ComputeBatch4Impl<simd::SimdTraits<simd::GenericTag>, simd::Batch4Kind::IP>(
        query, dim, codes1, codes2, codes3, codes4, result1, result2, result3, result4);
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
    simd::ComputeBatch4Impl<simd::SimdTraits<simd::GenericTag>, simd::Batch4Kind::L2>(
        query, dim, codes1, codes2, codes3, codes4, result1, result2, result3, result4);
}

void
FP32Sub(const float* x, const float* y, float* z, uint64_t dim) {
    simd::BinaryOpImpl<simd::SimdTraits<simd::GenericTag>, simd::BinaryOp::Sub>(x, y, z, dim);
}

void
FP32Add(const float* x, const float* y, float* z, uint64_t dim) {
    simd::BinaryOpImpl<simd::SimdTraits<simd::GenericTag>, simd::BinaryOp::Add>(x, y, z, dim);
}

void
FP32Mul(const float* x, const float* y, float* z, uint64_t dim) {
    simd::BinaryOpImpl<simd::SimdTraits<simd::GenericTag>, simd::BinaryOp::Mul>(x, y, z, dim);
}

void
FP32Div(const float* x, const float* y, float* z, uint64_t dim) {
    simd::BinaryOpImpl<simd::SimdTraits<simd::GenericTag>, simd::BinaryOp::Div>(x, y, z, dim);
}

float
FP32ReduceAdd(const float* x, uint64_t dim) {
    return simd::ReduceAddImpl<simd::SimdTraits<simd::GenericTag>>(x, dim);
}

union FP32Struct {
    uint32_t int_value;
    float float_value;
};

float
INT8ComputeL2Sqr(const int8_t* query, const int8_t* codes, uint64_t dim) {
    return simd::Int8ComputeL2SqrImpl<simd::Int8Traits<simd::GenericInt8Tag>>(query, codes, dim);
}

float
INT8ComputeIP(const int8_t* query, const int8_t* codes, uint64_t dim) {
    return simd::Int8ComputeIPImpl<simd::Int8Traits<simd::GenericInt8Tag>>(query, codes, dim);
}

float
BF16ToFloat(const uint16_t bf16_value) {
    FP32Struct fp32;
    fp32.int_value = (static_cast<uint32_t>(bf16_value) << 16);
    return fp32.float_value;
}

uint16_t
FloatToBF16(const float fp32_value) {
    FP32Struct fp32;
    fp32.float_value = fp32_value;
    return static_cast<uint16_t>((fp32.int_value + 0x8000) >> 16);
}

float
FP16ToFloat(const uint16_t fp16_value) {
    uint32_t sign = (fp16_value >> 15) & 0x1;
    int32_t exp = ((fp16_value >> 10) & 0x1F) - 15;
    uint32_t mantissa = (fp16_value & 0x3FF) << 13;
    FP32Struct fp32;
    fp32.int_value = (sign << 31) | ((exp + 127) << 23) | mantissa;
    return fp32.float_value;
}

uint16_t
FloatToFP16(const float fp32_value) {
    FP32Struct fp32;
    fp32.float_value = fp32_value;
    uint16_t sign = (fp32.int_value >> 31) & 0x1;
    int32_t exp = ((fp32.int_value >> 23) & 0xFF) - 127;
    uint32_t mantissa = fp32.int_value & 0x007FFFFF;

    if (exp > 15) {
        exp = 15;
    } else if (exp < -14) {
        exp = -14;
    }
    return (sign << 15) | ((exp + 15) << 10) | (mantissa >> 13);
}

float
BF16ComputeIP(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
    return simd::HalfComputeIPImpl<simd::BF16Traits<simd::GenericBF16Tag>>(
        query, codes, dim, nullptr);
}

float
BF16ComputeL2Sqr(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
    return simd::HalfComputeL2SqrImpl<simd::BF16Traits<simd::GenericBF16Tag>>(
        query, codes, dim, nullptr);
}

float
FP16ComputeIP(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
    return simd::HalfComputeIPImpl<simd::FP16Traits<simd::GenericFP16Tag>>(
        query, codes, dim, nullptr);
}

float
FP16ComputeL2Sqr(const uint8_t* RESTRICT query, const uint8_t* RESTRICT codes, uint64_t dim) {
    return simd::HalfComputeL2SqrImpl<simd::FP16Traits<simd::GenericFP16Tag>>(
        query, codes, dim, nullptr);
}

void
FP16SparseAccumulate(float* RESTRICT dists,
                     const uint16_t* RESTRICT ids,
                     const uint16_t* RESTRICT vals,
                     float query_val,
                     uint32_t num) {
    for (uint32_t i = 0; i < num; ++i) {
        dists[ids[i]] += generic::FP16ToFloat(vals[i]) * query_val;
    }
}

float
SQ8ComputeIP(const float* RESTRICT query,
             const uint8_t* RESTRICT codes,
             const float* RESTRICT lower_bound,
             const float* RESTRICT diff,
             uint64_t dim) {
    return simd::SQ8ComputeIPImpl<simd::SQ8Traits<simd::GenericSQ8Tag>>(
        query, codes, lower_bound, diff, dim);
}

float
SQ8ComputeL2Sqr(const float* RESTRICT query,
                const uint8_t* RESTRICT codes,
                const float* RESTRICT lower_bound,
                const float* RESTRICT diff,
                uint64_t dim) {
    return simd::SQ8ComputeL2SqrImpl<simd::SQ8Traits<simd::GenericSQ8Tag>>(
        query, codes, lower_bound, diff, dim);
}

float
SQ8ComputeCodesIP(const uint8_t* RESTRICT codes1,
                  const uint8_t* RESTRICT codes2,
                  const float* RESTRICT lower_bound,
                  const float* RESTRICT diff,
                  uint64_t dim) {
    return simd::SQ8ComputeCodesIPImpl<simd::SQ8Traits<simd::GenericSQ8Tag>>(
        codes1, codes2, lower_bound, diff, dim);
}

float
SQ8ComputeCodesL2Sqr(const uint8_t* RESTRICT codes1,
                     const uint8_t* RESTRICT codes2,
                     const float* RESTRICT lower_bound,
                     const float* RESTRICT diff,
                     uint64_t dim) {
    return simd::SQ8ComputeCodesL2SqrImpl<simd::SQ8Traits<simd::GenericSQ8Tag>>(
        codes1, codes2, lower_bound, diff, dim);
}

void
SQ8SparseAccumulate(float* RESTRICT dists,
                    const uint16_t* RESTRICT ids,
                    const uint8_t* RESTRICT vals,
                    float query_val,
                    uint32_t num) {
    for (uint32_t i = 0; i < num; ++i) {
        dists[ids[i]] += static_cast<float>(vals[i]) * query_val;
    }
}

namespace {
float
SQ4ScalarIP(const float* q, const uint8_t* c, const float* lb, const float* d, uint64_t dim) {
    float result = 0;
    for (uint64_t i = 0; i < dim; ++i) {
        uint8_t nibble = (i & 1) ? (c[i >> 1] >> 4) : (c[i >> 1] & 0x0f);
        result += q[i] * (nibble * (1.0f / 15.0f) * d[i] + lb[i]);
    }
    return result;
}
float
SQ4ScalarL2(const float* q, const uint8_t* c, const float* lb, const float* d, uint64_t dim) {
    float result = 0;
    for (uint64_t i = 0; i < dim; ++i) {
        uint8_t nibble = (i & 1) ? (c[i >> 1] >> 4) : (c[i >> 1] & 0x0f);
        float v = nibble * (1.0f / 15.0f) * d[i] + lb[i];
        float diff = q[i] - v;
        result += diff * diff;
    }
    return result;
}
float
SQ4ScalarCodesIP(
    const uint8_t* c1, const uint8_t* c2, const float* lb, const float* d, uint64_t dim) {
    float result = 0;
    for (uint64_t i = 0; i < dim; ++i) {
        uint8_t n1 = (i & 1) ? (c1[i >> 1] >> 4) : (c1[i >> 1] & 0x0f);
        uint8_t n2 = (i & 1) ? (c2[i >> 1] >> 4) : (c2[i >> 1] & 0x0f);
        float v1 = n1 * (1.0f / 15.0f) * d[i] + lb[i];
        float v2 = n2 * (1.0f / 15.0f) * d[i] + lb[i];
        result += v1 * v2;
    }
    return result;
}
float
SQ4ScalarCodesL2(
    const uint8_t* c1, const uint8_t* c2, const float* lb, const float* d, uint64_t dim) {
    float result = 0;
    for (uint64_t i = 0; i < dim; ++i) {
        uint8_t n1 = (i & 1) ? (c1[i >> 1] >> 4) : (c1[i >> 1] & 0x0f);
        uint8_t n2 = (i & 1) ? (c2[i >> 1] >> 4) : (c2[i >> 1] & 0x0f);
        float v1 = n1 * (1.0f / 15.0f) * d[i] + lb[i];
        float v2 = n2 * (1.0f / 15.0f) * d[i] + lb[i];
        float diff = v1 - v2;
        result += diff * diff;
    }
    return result;
}
}  // namespace

float
SQ4ComputeIP(const float* RESTRICT query,
             const uint8_t* RESTRICT codes,
             const float* RESTRICT lower_bound,
             const float* RESTRICT diff,
             uint64_t dim) {
    return simd::SQ4ComputeIPImpl<simd::SQ4Traits<simd::GenericSQ4Tag>>(
        query, codes, lower_bound, diff, dim, &SQ4ScalarIP);
}

float
SQ4ComputeL2Sqr(const float* RESTRICT query,
                const uint8_t* RESTRICT codes,
                const float* RESTRICT lower_bound,
                const float* RESTRICT diff,
                uint64_t dim) {
    return simd::SQ4ComputeL2SqrImpl<simd::SQ4Traits<simd::GenericSQ4Tag>>(
        query, codes, lower_bound, diff, dim, &SQ4ScalarL2);
}

float
SQ4ComputeCodesIP(const uint8_t* RESTRICT codes1,
                  const uint8_t* RESTRICT codes2,
                  const float* RESTRICT lower_bound,
                  const float* RESTRICT diff,
                  uint64_t dim) {
    return simd::SQ4ComputeCodesIPImpl<simd::SQ4Traits<simd::GenericSQ4Tag>>(
        codes1, codes2, lower_bound, diff, dim, &SQ4ScalarCodesIP);
}

float
SQ4ComputeCodesL2Sqr(const uint8_t* RESTRICT codes1,
                     const uint8_t* RESTRICT codes2,
                     const float* RESTRICT lower_bound,
                     const float* RESTRICT diff,
                     uint64_t dim) {
    return simd::SQ4ComputeCodesL2SqrImpl<simd::SQ4Traits<simd::GenericSQ4Tag>>(
        codes1, codes2, lower_bound, diff, dim, &SQ4ScalarCodesL2);
}

float
SQ4UniformComputeCodesIP(const uint8_t* RESTRICT codes1,
                         const uint8_t* RESTRICT codes2,
                         uint64_t dim) {
    int32_t result = 0;

    for (uint64_t d = 0; d < dim; d += 2) {
        float x_lo = codes1[d >> 1] & 0x0f;
        float x_hi = (codes1[d >> 1] & 0xf0) >> 4;
        float y_lo = codes2[d >> 1] & 0x0f;
        float y_hi = (codes2[d >> 1] & 0xf0) >> 4;

        result += (x_lo * y_lo + x_hi * y_hi);
    }

    return result;
}

float
SQ8UniformComputeCodesIP(const uint8_t* RESTRICT codes1,
                         const uint8_t* RESTRICT codes2,
                         uint64_t dim) {
    int32_t result = 0;
    for (uint64_t d = 0; d < dim; d++) {
        result += codes1[d] * codes2[d];
    }
    return static_cast<float>(result);
}

void
SQ8UniformComputeCodesIPBatch(const uint8_t* RESTRICT query,
                              const uint8_t* RESTRICT codes,
                              uint64_t dim,
                              uint64_t n_codes,
                              uint64_t code_stride,
                              float* RESTRICT out) {
    for (uint64_t i = 0; i < n_codes; ++i) {
        out[i] = generic::SQ8UniformComputeCodesIP(query, codes + i * code_stride, dim);
    }
}

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d) {
    if (dim == 0) {
        return 0.0f;
    }

    float result = 0.0f;

    float neg = 0, pos = 0;
    // Persisted one-bit errors were computed with this legacy scale cutoff.
    if (inv_sqrt_d > 1e-3) {
        pos = inv_sqrt_d;
        neg = -inv_sqrt_d;
    } else {
        pos = 1.0f;
        neg = 0;
    }

    for (uint64_t d = 0; d < dim; ++d) {
        bool bit = ((bits[d / 8] >> (d % 8)) & 1) != 0;
        float b_i = bit ? pos : neg;
        result += b_i * vector[d];
    }

    return result;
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
    results[0] = 0.0F;
    results[1] = 0.0F;
    results[2] = 0.0F;
    results[3] = 0.0F;
    if (dim == 0) {
        return;
    }

    const float pos = inv_sqrt_d > 1e-3 ? inv_sqrt_d : 1.0F;
    const float neg = inv_sqrt_d > 1e-3 ? -inv_sqrt_d : 0.0F;
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_id = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        const float value = vector[d];
        results[0] += ((bits1[byte_id] & bit_mask) != 0U ? pos : neg) * value;
        results[1] += ((bits2[byte_id] & bit_mask) != 0U ? pos : neg) * value;
        results[2] += ((bits3[byte_id] & bit_mask) != 0U ? pos : neg) * value;
        results[3] += ((bits4[byte_id] & bit_mask) != 0U ? pos : neg) * value;
    }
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
    results[0] = 0.0F;
    results[1] = 0.0F;
    results[2] = 0.0F;
    results[3] = 0.0F;
    if (dim == 0) {
        return;
    }

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* codes[4] = {bits1, bits2, bits3, bits4};
    const uint32_t weights[3] = {
        1U << (reorder_bits + 2), 1U << (reorder_bits + 1), 1U << reorder_bits};
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        const float value = vector[d];
        for (uint32_t i = 0; i < 4; ++i) {
            uint32_t code = 0;
            for (uint32_t bit = 0; bit < 3; ++bit) {
                const auto* plane = codes[i] + static_cast<uint64_t>(bit) * plane_bytes;
                if ((plane[byte_idx] & bit_mask) != 0U) {
                    code += weights[bit];
                }
            }
            results[i] += value * static_cast<float>(code);
        }
    }
}

float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
    if (dim == 0) {
        return 0.0F;
    }

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* plane0 = bits;
    const uint8_t* plane1 = bits + plane_bytes;
    float result = 0.0F;
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        float weight = (plane0[byte_idx] & bit_mask) != 0U ? 1.0F : -1.0F;
        weight += (plane1[byte_idx] & bit_mask) != 0U ? 0.5F : -0.5F;
        result += vector[d] * weight;
    }
    return result;
}

void
RaBitQFloatTwoBitCenteredIPBatch4(const float* vector,
                                  const uint8_t* bits1,
                                  const uint8_t* bits2,
                                  const uint8_t* bits3,
                                  const uint8_t* bits4,
                                  uint64_t dim,
                                  float* results) {
    results[0] = 0.0F;
    results[1] = 0.0F;
    results[2] = 0.0F;
    results[3] = 0.0F;
    if (dim == 0) {
        return;
    }

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* plane0[4] = {bits1, bits2, bits3, bits4};
    const uint8_t* plane1[4] = {
        bits1 + plane_bytes, bits2 + plane_bytes, bits3 + plane_bytes, bits4 + plane_bytes};
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        const float value = vector[d];
        for (uint32_t i = 0; i < 4; ++i) {
            float weight = (plane0[i][byte_idx] & bit_mask) != 0U ? 1.0F : -1.0F;
            weight += (plane1[i][byte_idx] & bit_mask) != 0U ? 0.5F : -0.5F;
            results[i] += value * weight;
        }
    }
}

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
    if (dim == 0) {
        return 0.0F;
    }

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* plane0 = bits;
    const uint8_t* plane1 = bits + plane_bytes;
    const uint8_t* plane2 = bits + 2 * plane_bytes;
    float result = 0.0F;
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        float weight = (plane0[byte_idx] & bit_mask) != 0U ? 2.0F : -2.0F;
        weight += (plane1[byte_idx] & bit_mask) != 0U ? 1.0F : -1.0F;
        weight += (plane2[byte_idx] & bit_mask) != 0U ? 0.5F : -0.5F;
        result += vector[d] * weight;
    }
    return result;
}

void
RaBitQFloatThreeBitCenteredIPBatch4(const float* vector,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    float* results) {
    results[0] = 0.0F;
    results[1] = 0.0F;
    results[2] = 0.0F;
    results[3] = 0.0F;
    if (dim == 0) {
        return;
    }

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* plane0[4] = {bits1, bits2, bits3, bits4};
    const uint8_t* plane1[4] = {
        bits1 + plane_bytes, bits2 + plane_bytes, bits3 + plane_bytes, bits4 + plane_bytes};
    const uint8_t* plane2[4] = {bits1 + 2 * plane_bytes,
                                bits2 + 2 * plane_bytes,
                                bits3 + 2 * plane_bytes,
                                bits4 + 2 * plane_bytes};
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        const float value = vector[d];
        for (uint32_t i = 0; i < 4; ++i) {
            float weight = (plane0[i][byte_idx] & bit_mask) != 0U ? 2.0F : -2.0F;
            weight += (plane1[i][byte_idx] & bit_mask) != 0U ? 1.0F : -1.0F;
            weight += (plane2[i][byte_idx] & bit_mask) != 0U ? 0.5F : -0.5F;
            results[i] += value * weight;
        }
    }
}

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim) {
    if (dim == 0) {
        return 0.0F;
    }

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* plane0 = bits;
    const uint8_t* plane1 = bits + plane_bytes;
    const uint8_t* plane2 = bits + 2 * plane_bytes;
    const uint8_t* plane3 = bits + 3 * plane_bytes;
    float result = 0.0F;
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        float weight = (plane0[byte_idx] & bit_mask) != 0U ? 4.0F : -4.0F;
        weight += (plane1[byte_idx] & bit_mask) != 0U ? 2.0F : -2.0F;
        weight += (plane2[byte_idx] & bit_mask) != 0U ? 1.0F : -1.0F;
        weight += (plane3[byte_idx] & bit_mask) != 0U ? 0.5F : -0.5F;
        result += vector[d] * weight;
    }
    return result;
}

void
RaBitQFloatFourBitCenteredIPBatch4(const float* vector,
                                   const uint8_t* bits1,
                                   const uint8_t* bits2,
                                   const uint8_t* bits3,
                                   const uint8_t* bits4,
                                   uint64_t dim,
                                   float* results) {
    results[0] = 0.0F;
    results[1] = 0.0F;
    results[2] = 0.0F;
    results[3] = 0.0F;
    if (dim == 0) {
        return;
    }

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* plane0[4] = {bits1, bits2, bits3, bits4};
    const uint8_t* plane1[4] = {
        bits1 + plane_bytes, bits2 + plane_bytes, bits3 + plane_bytes, bits4 + plane_bytes};
    const uint8_t* plane2[4] = {bits1 + 2 * plane_bytes,
                                bits2 + 2 * plane_bytes,
                                bits3 + 2 * plane_bytes,
                                bits4 + 2 * plane_bytes};
    const uint8_t* plane3[4] = {bits1 + 3 * plane_bytes,
                                bits2 + 3 * plane_bytes,
                                bits3 + 3 * plane_bytes,
                                bits4 + 3 * plane_bytes};
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        const float value = vector[d];
        for (uint32_t i = 0; i < 4; ++i) {
            float weight = (plane0[i][byte_idx] & bit_mask) != 0U ? 4.0F : -4.0F;
            weight += (plane1[i][byte_idx] & bit_mask) != 0U ? 2.0F : -2.0F;
            weight += (plane2[i][byte_idx] & bit_mask) != 0U ? 1.0F : -1.0F;
            weight += (plane3[i][byte_idx] & bit_mask) != 0U ? 0.5F : -0.5F;
            results[i] += value * weight;
        }
    }
}

void
RaBitQFloatBuildByteIPLookupTable(const float* vector, uint64_t dim, float* lookup) {
    const uint64_t block_count = (dim + 7) / 8;
    for (uint64_t block = 0; block < block_count; ++block) {
        float lane_values[8] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        for (uint64_t lane = 0; lane < 8; ++lane) {
            const uint64_t dim_id = block * 8 + lane;
            if (dim_id < dim) {
                lane_values[lane] = vector[dim_id];
            }
        }

        auto* block_lookup = lookup + block * 256;
        block_lookup[0] = 0.0F;
        for (uint32_t mask = 1; mask < 256; ++mask) {
            const uint32_t low_bit = mask & (~mask + 1U);
            const auto lane = static_cast<uint32_t>(__builtin_ctz(low_bit));
            block_lookup[mask] = block_lookup[mask ^ low_bit] + lane_values[lane];
        }
    }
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
    const uint64_t plane_bytes = (dim + 7) / 8;
    float result = 0.0F;
    for (uint64_t block = 0; block < plane_bytes; ++block) {
        const auto* block_lookup = lookup + block * 256;
        for (uint32_t bit = 0; bit < filter_bits; ++bit) {
            const auto* plane = bits + static_cast<uint64_t>(bit) * plane_bytes;
            const uint32_t weight = 1U << (reorder_bits + filter_bits - bit - 1);
            result += block_lookup[plane[block]] * static_cast<float>(weight);
        }
    }
    return result;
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
    results[0] = 0.0F;
    results[1] = 0.0F;
    results[2] = 0.0F;
    results[3] = 0.0F;

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint8_t* codes[4] = {bits1, bits2, bits3, bits4};
    for (uint64_t block = 0; block < plane_bytes; ++block) {
        const auto* block_lookup = lookup + block * 256;
        for (uint32_t i = 0; i < 4; ++i) {
            for (uint32_t bit = 0; bit < filter_bits; ++bit) {
                const auto* plane = codes[i] + static_cast<uint64_t>(bit) * plane_bytes;
                const uint32_t weight = 1U << (reorder_bits + filter_bits - bit - 1);
                results[i] += block_lookup[plane[block]] * static_cast<float>(weight);
            }
        }
    }
}

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits) {
    if (dim == 0) {
        return 0.0f;
    }

    const uint64_t plane_bytes = (dim + 7) / 8;
    const uint32_t one_bit_weight = 1U << supplement_bits;
    float result = 0.0f;

    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3;
        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
        uint32_t code = (one_bit_code[byte_idx] & bit_mask) != 0 ? one_bit_weight : 0U;
        for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
            const auto* plane = supplement_code + static_cast<uint64_t>(bit) * plane_bytes;
            if ((plane[byte_idx] & bit_mask) != 0) {
                code += 1U << bit;
            }
        }
        result += vector[d] * static_cast<float>(code);
    }

    return result;
}

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits) {
    return simd::RaBitQFloatSupplementCodeIPScalarImpl(
        vector, supplement_code, dim, supplement_bits);
}

float
RaBitQFloatPackedSupplementCodeIP(const float* vector,
                                  const uint8_t* packed_supplement_code,
                                  uint64_t dim,
                                  uint32_t supplement_bits) {
    const simd::RaBitQPackedSupplementLayout layout{dim, supplement_bits};
    if (layout.PackedSize() == 0U) {
        return 0.0F;
    }
    float result = 0.0F;
    for (uint64_t chunk = 0; chunk < layout.FullChunkCount(); ++chunk) {
        uint8_t values[simd::RaBitQPackedSupplementLayout::CHUNK_DIM];
        simd::RaBitQUnpackCompactSupplementChunk(
            packed_supplement_code + chunk * layout.ChunkBytes(), values, supplement_bits);
        const uint64_t begin = chunk * simd::RaBitQPackedSupplementLayout::CHUNK_DIM;
        for (uint64_t lane = 0; lane < simd::RaBitQPackedSupplementLayout::CHUNK_DIM; ++lane) {
            result += vector[begin + lane] * static_cast<float>(values[lane]);
        }
    }

    const auto* tail = packed_supplement_code + layout.FullChunksSize();
    for (uint64_t lane = 0; lane < layout.TailDimension(); ++lane) {
        uint32_t value = 0;
        for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
            const auto* plane = tail + static_cast<uint64_t>(bit) * layout.TailPlaneBytes();
            value |= static_cast<uint32_t>((plane[lane / 8U] >> (lane % 8U)) & 1U) << bit;
        }
        result += vector[layout.FullDimension() + lane] * static_cast<float>(value);
    }
    return result;
}

float
RaBitQFloatExCode7IP(const float* vector, const uint8_t* compact_code, uint64_t dim) {
    if ((dim & 63U) != 0U) {
        return 0.0F;
    }
    float result = 0.0F;
    for (uint64_t block = 0; block < dim; block += 64) {
        const uint8_t* low_codes = compact_code;
        for (uint64_t lane = 0; lane < 48; ++lane) {
            const uint32_t top = (compact_code[48 + (lane & 7U)] >> (lane >> 3U)) & 1U;
            const uint32_t code = (low_codes[lane] & 0x3FU) | (top << 6U);
            result += vector[block + lane] * static_cast<float>(code);
        }
        for (uint64_t lane = 48; lane < 64; ++lane) {
            const uint64_t packed_lane = lane - 48;
            const uint32_t low = ((low_codes[packed_lane] >> 6U) & 0x3U) |
                                 (((low_codes[16 + packed_lane] >> 6U) & 0x3U) << 2U) |
                                 (((low_codes[32 + packed_lane] >> 6U) & 0x3U) << 4U);
            const uint32_t top = (compact_code[48 + (lane & 7U)] >> (lane >> 3U)) & 1U;
            const uint32_t code = low | (top << 6U);
            result += vector[block + lane] * static_cast<float>(code);
        }
        compact_code += 56;
    }
    return result;
}

float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim) {
    if (dim == 0) {
        return 0.0f;
    }

    float result = 0.0f;
    for (uint64_t d = 0; d < dim; ++d) {
        result += float(codes[d]) * vector[d];
    }

    return result;
}

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim) {
    uint64_t result = 0;
    for (uint64_t d = 0; d < dim; ++d) {
        result += static_cast<uint64_t>(codes1[d]) * codes2[d];
    }
    return result;
}
void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits) {
    simd::RaBitQPackScalarToSplitPlanesTail(
        scalar_codes, filter_planes, supplement_planes, dim, total_bits, filter_bits, 0);
}

bool
RaBitQExCode7ToBytes(const uint8_t* one_bit_code,
                     const uint8_t* supplement_code,
                     uint64_t dim,
                     uint8_t* out,
                     uint64_t* code_sum,
                     uint64_t* code_sq_sum) {
    if (one_bit_code == nullptr or supplement_code == nullptr or out == nullptr or
        code_sum == nullptr or not RaBitQExCode7SupportedDim(dim)) {
        return false;
    }
    constexpr uint64_t kLegacyBlockSize = 56;
    constexpr uint64_t kLegacyLowDimensionCount = 48;
    uint64_t sum = 0;
    uint64_t sum_sq = 0;
    const bool want_sq_sum = code_sq_sum != nullptr;
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3U;
        const auto bit_mask = static_cast<uint8_t>(1U << (d & 7U));
        const uint32_t filter_code = ((one_bit_code[byte_idx] & bit_mask) != 0U) ? 1U : 0U;
        const uint64_t lane = d & 63U;
        const auto* block = supplement_code + (d >> 6U) * kLegacyBlockSize;
        const uint32_t top = (block[48U + (lane & 7U)] >> (lane >> 3U)) & 1U;
        uint32_t low = 0;
        if (lane < kLegacyLowDimensionCount) {
            low = block[lane] & 0x3FU;
        } else {
            const uint64_t packed_lane = lane - kLegacyLowDimensionCount;
            low = ((block[packed_lane] >> 6U) & 0x3U) |
                  (((block[16U + packed_lane] >> 6U) & 0x3U) << 2U) |
                  (((block[32U + packed_lane] >> 6U) & 0x3U) << 4U);
        }
        const auto code = static_cast<uint8_t>((filter_code << 7U) | (top << 6U) | low);
        out[d] = code;
        sum += code;
        if (want_sq_sum) {
            sum_sq += static_cast<uint64_t>(code) * code;
        }
    }
    *code_sum = sum;
    if (code_sq_sum != nullptr) {
        *code_sq_sum = sum_sq;
    }
    return true;
}

bool
RaBitQExCode7ToVector(const uint8_t* one_bit_code,
                      const uint8_t* supplement_code,
                      const float* centroid,
                      float residual_scale,
                      float full_center,
                      uint64_t dim,
                      float* out) {
    if (one_bit_code == nullptr or supplement_code == nullptr or centroid == nullptr or
        out == nullptr or not RaBitQExCode7SupportedDim(dim)) {
        return false;
    }
    // HNSW-compatible codec: one filter bit plane plus a 7-bit supplement packed in 56-byte
    // blocks, one block per 64 dimensions.
    constexpr uint64_t kLegacyBlockSize = 56;
    constexpr uint64_t kLegacyLowDimensionCount = 48;
    constexpr uint32_t kSupplementBits = 7;
    for (uint64_t d = 0; d < dim; ++d) {
        const uint64_t byte_idx = d >> 3U;
        const auto bit_mask = static_cast<uint8_t>(1U << (d & 7U));
        const uint32_t filter_code = ((one_bit_code[byte_idx] & bit_mask) != 0U) ? 1U : 0U;

        const uint64_t lane = d & 63U;
        const auto* block = supplement_code + (d >> 6U) * kLegacyBlockSize;
        const uint32_t top = (block[48U + (lane & 7U)] >> (lane >> 3U)) & 1U;
        uint32_t low = 0;
        if (lane < kLegacyLowDimensionCount) {
            low = block[lane] & 0x3FU;
        } else {
            const uint64_t packed_lane = lane - kLegacyLowDimensionCount;
            low = ((block[packed_lane] >> 6U) & 0x3U) |
                  (((block[16U + packed_lane] >> 6U) & 0x3U) << 2U) |
                  (((block[32U + packed_lane] >> 6U) & 0x3U) << 4U);
        }
        const uint32_t supplement = low | (top << 6U);
        const uint32_t full_code = (filter_code << kSupplementBits) | supplement;

        const float value =
            centroid[d] + residual_scale * (static_cast<float>(full_code) - full_center);
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        if ((bits & 0x7F800000U) == 0x7F800000U) {
            return false;
        }
        out[d] = value;
    }
    return true;
}

void
RaBitQPackScalarToSplitCode(const uint8_t* scalar_codes,
                            uint8_t* filter_planes,
                            uint8_t* packed_supplement_code,
                            uint64_t dim,
                            uint32_t total_bits,
                            uint32_t filter_bits) {
    const uint64_t plane_bytes = (dim + 7U) / 8U;
    if (plane_bytes != 0U and filter_bits != 0U) {
        std::memset(filter_planes, 0, plane_bytes * static_cast<uint64_t>(filter_bits));
    }
    simd::RaBitQPackScalarFilterPlanesTail(
        scalar_codes, filter_planes, dim, total_bits, filter_bits, 0);
    simd::RaBitQPackScalarSupplementCode(
        scalar_codes, packed_supplement_code, dim, total_bits - filter_bits);
}

void
RaBitQPackSupplementPlanes(const uint8_t* supplement_planes,
                           uint8_t* packed_supplement_code,
                           uint64_t dim,
                           uint32_t supplement_bits) {
    const simd::RaBitQPackedSupplementLayout layout{dim, supplement_bits};
    if (layout.PackedSize() == 0U) {
        return;
    }
    std::memset(packed_supplement_code, 0, layout.PackedSize());

    for (uint64_t chunk = 0; chunk < layout.FullChunkCount(); ++chunk) {
        uint8_t values[simd::RaBitQPackedSupplementLayout::CHUNK_DIM];
        const uint64_t begin = chunk * simd::RaBitQPackedSupplementLayout::CHUNK_DIM;
        for (uint64_t lane = 0; lane < simd::RaBitQPackedSupplementLayout::CHUNK_DIM; ++lane) {
            const uint64_t d = begin + lane;
            uint8_t value = 0;
            for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
                const auto* plane =
                    supplement_planes + static_cast<uint64_t>(bit) * layout.PlaneBytes();
                value |= static_cast<uint8_t>(((plane[d / 8U] >> (d % 8U)) & 1U) << bit);
            }
            values[lane] = value;
        }
        simd::RaBitQPackCompactSupplementChunk(
            values, packed_supplement_code + chunk * layout.ChunkBytes(), supplement_bits);
    }

    auto* tail = packed_supplement_code + layout.FullChunksSize();
    for (uint64_t lane = 0; lane < layout.TailDimension(); ++lane) {
        const uint64_t d = layout.FullDimension() + lane;
        for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
            const auto* source_plane =
                supplement_planes + static_cast<uint64_t>(bit) * layout.PlaneBytes();
            tail[static_cast<uint64_t>(bit) * layout.TailPlaneBytes() + lane / 8U] |=
                static_cast<uint8_t>(((source_plane[d / 8U] >> (d % 8U)) & 1U) << (lane % 8U));
        }
    }
}

void
RaBitQUnpackSupplementPlanes(const uint8_t* packed_supplement_code,
                             uint8_t* supplement_planes,
                             uint64_t dim,
                             uint32_t supplement_bits) {
    const simd::RaBitQPackedSupplementLayout layout{dim, supplement_bits};
    if (layout.PackedSize() == 0U) {
        return;
    }
    std::memset(supplement_planes, 0, layout.PackedSize());

    for (uint64_t chunk = 0; chunk < layout.FullChunkCount(); ++chunk) {
        uint8_t values[simd::RaBitQPackedSupplementLayout::CHUNK_DIM];
        simd::RaBitQUnpackCompactSupplementChunk(
            packed_supplement_code + chunk * layout.ChunkBytes(), values, supplement_bits);
        const uint64_t begin = chunk * simd::RaBitQPackedSupplementLayout::CHUNK_DIM;
        for (uint64_t lane = 0; lane < simd::RaBitQPackedSupplementLayout::CHUNK_DIM; ++lane) {
            const uint64_t d = begin + lane;
            for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
                supplement_planes[static_cast<uint64_t>(bit) * layout.PlaneBytes() + d / 8U] |=
                    static_cast<uint8_t>(((values[lane] >> bit) & 1U) << (d % 8U));
            }
        }
    }

    const auto* tail = packed_supplement_code + layout.FullChunksSize();
    for (uint64_t lane = 0; lane < layout.TailDimension(); ++lane) {
        const uint64_t d = layout.FullDimension() + lane;
        for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
            const auto* source_plane = tail + static_cast<uint64_t>(bit) * layout.TailPlaneBytes();
            supplement_planes[static_cast<uint64_t>(bit) * layout.PlaneBytes() + d / 8U] |=
                static_cast<uint8_t>(((source_plane[lane / 8U] >> (lane % 8U)) & 1U) << (d % 8U));
        }
    }
}

uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim) {
    // note that this func requiere the redident part in codes and bits is 0
    // e.g., suppose dim = 10, then the value of bit pos = 11 to 15 should be 0
    if (dim == 0) {
        return 0.0f;
    }

    uint32_t result = 0;
    uint64_t num_bytes = (dim + 7) / 8;
    uint64_t num_blocks = num_bytes / 8;
    uint64_t remainder = num_bytes % 8;

    for (uint64_t bit_pos = 0; bit_pos < 4; ++bit_pos) {
        const uint64_t* codes_block =
            reinterpret_cast<const uint64_t*>(codes + bit_pos * num_bytes);
        const uint64_t* bits_block = reinterpret_cast<const uint64_t*>(bits);

        for (uint64_t i = 0; i < num_blocks; ++i) {
            uint64_t bitwise_and = codes_block[i] & bits_block[i];
            result += __builtin_popcountll(bitwise_and) << bit_pos;
        }

        if (remainder > 0) {
            uint64_t leftover_code = 0;
            uint64_t leftover_bits = 0;

            for (uint64_t i = 0; i < remainder; ++i) {
                leftover_code |=
                    static_cast<uint64_t>(codes[bit_pos * num_bytes + num_blocks * 8 + i])
                    << (i * 8);
                leftover_bits |= static_cast<uint64_t>(bits[num_blocks * 8 + i]) << (i * 8);
            }

            uint64_t bitwise_and = leftover_code & leftover_bits;
            result += __builtin_popcountll(bitwise_and) << bit_pos;
        }
    }

    return result;
}

uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim) {
    uint32_t inner_product = 0;
    uint32_t base_sum = 0;
    const uint64_t num_bytes = (dim + 7) / 8;
    for (uint64_t i = 0; i < num_bytes; ++i) {
        const auto base = bits[i];
        base_sum += static_cast<uint32_t>(__builtin_popcount(base));
        for (uint32_t bit = 0; bit < 4; ++bit) {
            inner_product +=
                static_cast<uint32_t>(__builtin_popcount(codes[bit * num_bytes + i] & base)) << bit;
        }
    }
    return static_cast<uint64_t>(inner_product) | (static_cast<uint64_t>(base_sum) << 32U);
}

void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results) {
    uint32_t inner_products[4] = {0, 0, 0, 0};
    uint32_t base_sums[4] = {0, 0, 0, 0};
    const uint8_t* bases[4] = {bits1, bits2, bits3, bits4};
    const uint64_t num_bytes = (dim + 7) / 8;
    for (uint64_t i = 0; i < num_bytes; ++i) {
        for (uint32_t base_id = 0; base_id < 4; ++base_id) {
            const auto base = bases[base_id][i];
            base_sums[base_id] += static_cast<uint32_t>(__builtin_popcount(base));
            for (uint32_t bit = 0; bit < 4; ++bit) {
                inner_products[base_id] +=
                    static_cast<uint32_t>(__builtin_popcount(codes[bit * num_bytes + i] & base))
                    << bit;
            }
        }
    }
    for (uint32_t i = 0; i < 4; ++i) {
        results[i] =
            static_cast<uint64_t>(inner_products[i]) | (static_cast<uint64_t>(base_sums[i]) << 32U);
    }
}

float
Normalize(const float* from, float* to, uint64_t dim) {
    float norm = std::sqrt(FP32ComputeIP(from, from, dim));
    generic::DivScalar(from, to, dim, norm);
    return norm;
}

float
NormalizeWithCentroid(const float* from, const float* centroid, float* to, uint64_t dim) {
    return simd::NormalizeWithCentroidImpl<simd::SimdTraits<simd::GenericTag>>(
        from, centroid, to, dim);
}

void
InverseNormalizeWithCentroid(
    const float* from, const float* centroid, float* to, uint64_t dim, float norm) {
    simd::InverseNormalizeWithCentroidImpl<simd::SimdTraits<simd::GenericTag>>(
        from, centroid, to, dim, norm);
}

void
DivScalar(const float* from, float* to, uint64_t dim, float scalar) {
    simd::DivScalarImpl<simd::SimdTraits<simd::GenericTag>>(from, to, dim, scalar);
}

void
Prefetch(const void* data) {};

void
PQFastScanLookUp32(const uint8_t* RESTRICT lookup_table,
                   const uint8_t* RESTRICT codes,
                   uint64_t pq_dim,
                   int32_t* RESTRICT result) {
    for (uint64_t i = 0; i < pq_dim; i++) {
        const auto* dict = lookup_table;
        lookup_table += 16;
        const auto* code = codes;
        codes += 16;
        for (uint64_t j = 0; j < 16; j++) {
            if (j % 2 == 0) {
                result[j / 2] += static_cast<uint32_t>(dict[code[j] & 0x0F]);
                result[16 + j / 2] += static_cast<uint32_t>(dict[(code[j] >> 4)]);
            } else {
                result[8 + j / 2] += static_cast<uint32_t>(dict[code[j] & 0x0F]);
                result[24 + j / 2] += static_cast<uint32_t>(dict[(code[j] >> 4)]);
            }
        }
    }
}

void
PQFastScanLookUp32HighAcc(const uint8_t* RESTRICT low_lookup_table,
                          const uint8_t* RESTRICT high_lookup_table,
                          const uint8_t* RESTRICT codes,
                          uint64_t pq_dim,
                          int32_t* RESTRICT result) {
    for (uint64_t i = 0; i < pq_dim; ++i) {
        const auto* low_dict = low_lookup_table;
        const auto* high_dict = high_lookup_table;
        low_lookup_table += 16;
        high_lookup_table += 16;
        const auto* code = codes;
        codes += 16;
        for (uint64_t j = 0; j < 16; ++j) {
            const uint8_t low_code = code[j] & 0x0FU;
            const uint8_t high_code = code[j] >> 4U;
            const int32_t low_value = static_cast<int32_t>(low_dict[low_code]) |
                                      (static_cast<int32_t>(high_dict[low_code]) << 8U);
            const int32_t high_value = static_cast<int32_t>(low_dict[high_code]) |
                                       (static_cast<int32_t>(high_dict[high_code]) << 8U);
            if (j % 2 == 0) {
                result[j / 2] += low_value;
                result[16 + j / 2] += high_value;
            } else {
                result[8 + j / 2] += low_value;
                result[24 + j / 2] += high_value;
            }
        }
    }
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
    uint32_t mask = 0;
    for (uint64_t i = 0; i < 32; ++i) {
        if (values[i] < limit) {
            mask |= 1U << i;
        }
    }
    return mask;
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
    uint32_t computed_mask = 0;
    if (filter_bits == 1) {
        for (uint32_t i = 0; i < valid_size; ++i) {
            if (filter_inner_products != nullptr) {
                filter_inner_products[i] = std::numeric_limits<float>::quiet_NaN();
            }
            if (!IsFiniteFloatBits(f_add[i]) || !IsFiniteFloatBits(f_scale[i]) ||
                std::abs(f_scale[i]) <= std::numeric_limits<float>::epsilon()) {
                dists[i] = std::numeric_limits<float>::max();
                continue;
            }
            const float lookup_sum = delta * static_cast<float>(accumulators[i]) + sum_vl;
            const float filter_ip = (2.0F * lookup_sum - query_sum) * inv_sqrt_d;
            const float result =
                f_add[i] + query_bucket_norm_sqr + f_scale[i] * query_norm * filter_ip;
            if (IsFiniteFloatBits(result)) {
                dists[i] = result;
                computed_mask |= 1U << i;
                if (filter_inner_products != nullptr) {
                    filter_inner_products[i] = filter_ip;
                }
            } else {
                dists[i] = std::numeric_limits<float>::max();
            }
        }
        return computed_mask;
    }

    const float filter_center = 0.5F * static_cast<float>((1U << filter_bits) - 1U);
    for (uint32_t i = 0; i < valid_size; ++i) {
        if (filter_inner_products != nullptr) {
            filter_inner_products[i] = std::numeric_limits<float>::quiet_NaN();
        }
        if (!IsFiniteFloatBits(f_add[i]) || !IsFiniteFloatBits(f_scale[i]) ||
            std::abs(f_scale[i]) <= std::numeric_limits<float>::epsilon()) {
            dists[i] = std::numeric_limits<float>::max();
            continue;
        }
        float lookup_sum = 0.0F;
        for (uint32_t plane = 0; plane < filter_bits; ++plane) {
            const float weight = static_cast<float>(1U << (filter_bits - plane - 1));
            lookup_sum +=
                weight * (delta * static_cast<float>(accumulators[plane * 32 + i]) + sum_vl);
        }
        lookup_sum -= filter_center * query_sum;
        if (filter_norm_codes[i] <= 0.0F) {
            dists[i] = std::numeric_limits<float>::max();
            continue;
        }
        const float filter_ip = lookup_sum / filter_norm_codes[i];
        const float result = f_add[i] + query_bucket_norm_sqr + f_scale[i] * query_norm * filter_ip;
        if (IsFiniteFloatBits(result)) {
            dists[i] = result;
            computed_mask |= 1U << i;
            if (filter_inner_products != nullptr) {
                filter_inner_products[i] = filter_ip;
            }
        } else {
            dists[i] = std::numeric_limits<float>::max();
        }
    }
    return computed_mask;
}

void
BitAnd(const uint8_t* x, const uint8_t* y, const uint64_t num_byte, uint8_t* result) {
    for (uint64_t i = 0; i < num_byte; i++) {
        result[i] = x[i] & y[i];
    }
}

void
BitOr(const uint8_t* x, const uint8_t* y, const uint64_t num_byte, uint8_t* result) {
    for (uint64_t i = 0; i < num_byte; i++) {
        result[i] = x[i] | y[i];
    }
}

void
BitXor(const uint8_t* x, const uint8_t* y, const uint64_t num_byte, uint8_t* result) {
    for (uint64_t i = 0; i < num_byte; i++) {
        result[i] = x[i] ^ y[i];
    }
}

void
BitNot(const uint8_t* x, const uint64_t num_byte, uint8_t* result) {
    for (uint64_t i = 0; i < num_byte; i++) {
        result[i] = ~x[i];
    }
}

void
KacsWalk(float* data, uint64_t len) {
    simd::KacsWalkImpl<simd::SimdTraits<simd::GenericTag>>(data, len);
}

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim) {
    for (uint64_t i = 0; i < dim; i++) {
        bool mask = (flip[i / 8] & (1 << (i % 8))) != 0;
        if (mask) {
            data[i] = -data[i];
        }
    }
}

void
VecRescale(float* data, uint64_t dim, float val) {
    simd::VecRescaleImpl<simd::SimdTraits<simd::GenericTag>>(data, dim, val);
}

void
RotateOp(float* data, int idx, int dim_, int step) {
    simd::RotateOpImpl<simd::SimdTraits<simd::GenericTag>>(data, idx, dim_, step);
}

void
FHTRotate(float* data, uint64_t dim_) {
    uint64_t n = dim_;
    uint64_t step = 1;
    while (step < n) {
        generic::RotateOp(data, 0, dim_, step);
        step *= 2;
    }
}

void
rabitq_three_bit_centered_batch4(const float* query,
                                 const uint8_t* const* codes,
                                 uint64_t dim,
                                 uint32_t count,
                                 float /*query_sum*/,
                                 float* results) {
    for (uint32_t i = 0; i < count; ++i) {
        results[i] = RaBitQFloatThreeBitCenteredIP(query, codes[i], dim);
    }
}

void
rabitq_five_bit_centered_batch4(const float* query,
                                const uint8_t* const* codes,
                                uint64_t dim,
                                uint32_t count,
                                float /*query_sum*/,
                                float* results) {
    const uint64_t plane_bytes = (dim + 7) / 8;
    for (uint32_t i = 0; i < count; ++i) {
        float sum = 0.0F;
        for (uint64_t d = 0; d < dim; ++d) {
            uint32_t code = 0;
            for (uint32_t bit = 0; bit < 5; ++bit) {
                code |= ((codes[i][bit * plane_bytes + (d >> 3)] >> (d & 7)) & 1U) << bit;
            }
            sum += query[d] * (static_cast<float>(code) - 15.5F);
        }
        results[i] = sum;
    }
}

}  // namespace vsag::generic

namespace vsag::generic {
float
SQ8LocalComputeL2Sqr(const float* query, const uint8_t* codes, uint64_t dim) {
    return simd::LocalSQCompute<simd::SQ8Traits<simd::GenericSQ8Tag>, true, 8, false>(
        query, nullptr, codes, dim);
}
float
SQ8LocalComputeCodesL2Sqr(const uint8_t* a, const uint8_t* b, uint64_t dim) {
    return simd::LocalSQCompute<simd::SQ8Traits<simd::GenericSQ8Tag>, false, 8, false>(
        nullptr, a, b, dim);
}

float
SQ8LocalComputeIP(const float* query, const uint8_t* codes, uint64_t dim) {
    return simd::LocalSQCompute<simd::SQ8Traits<simd::GenericSQ8Tag>, true, 8, true>(
        query, nullptr, codes, dim);
}
float
SQ8LocalComputeCodesIP(const uint8_t* a, const uint8_t* b, uint64_t dim) {
    return simd::LocalSQCompute<simd::SQ8Traits<simd::GenericSQ8Tag>, false, 8, true>(
        nullptr, a, b, dim);
}

float
SQ4LocalComputeL2Sqr(const float* query, const uint8_t* codes, uint64_t dim) {
    return simd::LocalSQCompute<simd::SQ8Traits<simd::GenericSQ8Tag>, true, 4, false>(
        query, nullptr, codes, dim);
}
float
SQ4LocalComputeCodesL2Sqr(const uint8_t* a, const uint8_t* b, uint64_t dim) {
    return simd::LocalSQCompute<simd::SQ8Traits<simd::GenericSQ8Tag>, false, 4, false>(
        nullptr, a, b, dim);
}

float
SQ4LocalComputeIP(const float* query, const uint8_t* codes, uint64_t dim) {
    return simd::LocalSQCompute<simd::SQ8Traits<simd::GenericSQ8Tag>, true, 4, true>(
        query, nullptr, codes, dim);
}
float
SQ4LocalComputeCodesIP(const uint8_t* a, const uint8_t* b, uint64_t dim) {
    return simd::LocalSQCompute<simd::SQ8Traits<simd::GenericSQ8Tag>, false, 4, true>(
        nullptr, a, b, dim);
}
void
RaBitQFloatThreePlusFiveBitIPBatch4(const float* query,
                                    const uint8_t* const* filter_codes,
                                    const uint8_t* const* supplement_codes,
                                    uint64_t dim,
                                    uint32_t count,
                                    float query_sum,
                                    float* results) {
    for (uint32_t i = 0; i < count; ++i) {
        const float filter_ip = RaBitQFloatThreeBitCenteredIP(query, filter_codes[i], dim);
        const float supplement_ip = RaBitQFloatSupplementCodeIP(query, supplement_codes[i], dim, 5);
        results[i] = 32.0F * filter_ip + supplement_ip - 15.5F * query_sum;
    }
}

namespace {
struct HammingGenericTag {};
}  // namespace

uint64_t
HammingDistance(const uint8_t* x, const uint8_t* y, uint64_t dim) {
    return simd::HammingScalarRange<HammingGenericTag>(x, y, 0, dim);
}

void
HammingDistanceBatch4(const uint8_t* query,
                      const uint8_t* codes1,
                      const uint8_t* codes2,
                      const uint8_t* codes3,
                      const uint8_t* codes4,
                      uint64_t dim,
                      uint64_t* results) {
    results[0] = 0;
    results[1] = 0;
    results[2] = 0;
    results[3] = 0;
    simd::HammingScalarRangeBatch4<HammingGenericTag>(
        query, codes1, codes2, codes3, codes4, 0, dim, results);
}

void
HammingDistanceScan(
    const uint8_t* query, const uint8_t* codes, uint64_t dim, uint64_t count, float* dists) {
    simd::HammingScanByBatch4<HammingGenericTag>(
        query, codes, dim, count, dists, HammingDistanceBatch4, HammingDistance);
}

}  // namespace vsag::generic
