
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

#include "fp16_simd.h"

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_all.hpp>
#include <cstring>
#include <limits>

#include "simd_status.h"
#include "unittest.h"

using namespace vsag;

std::vector<uint8_t>
encode_fp16(const std::vector<float>& data, const int64_t count) {
    std::vector<uint8_t> result(count * 2);
    auto* fp16 = reinterpret_cast<uint16_t*>(result.data());
    for (int64_t i = 0; i < count; ++i) {
        fp16[i] = generic::FloatToFP16(data[i]);
    }
    return result;
}

TEST_CASE("Encode & Decode FP16", "[ut][simd]") {
    auto vec_fp32 = fixtures::generate_vectors(10, 100);
    for (float item : vec_fp32) {
        uint16_t fp16 = generic::FloatToFP16(item);
        float decode_fp32 = generic::FP16ToFloat(fp16);
        REQUIRE(std::abs(decode_fp32 - item) < 3e-4);
    }
    for (float item = -512.0F; item <= 512.0F; item += 1.0F) {
        uint16_t fp16 = generic::FloatToFP16(item);
        float decode_fp32 = generic::FP16ToFloat(fp16);
        REQUIRE(std::abs(decode_fp32 - item) < 1);
    }
}

TEST_CASE("Encode FP16 Special Values", "[ut][simd]") {
    auto is_nan_bits = [](float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return ((bits & 0x7F800000U) == 0x7F800000U) && ((bits & 0x007FFFFFU) != 0U);
    };

    const uint16_t qnan_fp16 = generic::FloatToFP16(std::numeric_limits<float>::quiet_NaN());
    const uint16_t neg_qnan_fp16 = generic::FloatToFP16(-std::numeric_limits<float>::quiet_NaN());
    float snan_low_payload = 0.0F;
    const uint32_t snan_bits = 0x7F800001U;
    std::memcpy(&snan_low_payload, &snan_bits, sizeof(snan_low_payload));
    const uint16_t snan_fp16 = generic::FloatToFP16(snan_low_payload);
    const uint16_t pos_inf_fp16 = generic::FloatToFP16(std::numeric_limits<float>::infinity());
    const uint16_t neg_inf_fp16 = generic::FloatToFP16(-std::numeric_limits<float>::infinity());

    REQUIRE((qnan_fp16 & 0x7C00U) == 0x7C00U);
    REQUIRE((qnan_fp16 & 0x03FFU) != 0U);
    REQUIRE((neg_qnan_fp16 & 0x7C00U) == 0x7C00U);
    REQUIRE((neg_qnan_fp16 & 0x03FFU) != 0U);
    REQUIRE((snan_fp16 & 0x7C00U) == 0x7C00U);
    REQUIRE((snan_fp16 & 0x03FFU) != 0U);
    REQUIRE(pos_inf_fp16 == 0x7C00U);
    REQUIRE(neg_inf_fp16 == 0xFC00U);

    constexpr uint64_t dim = 64;
    std::vector<float> valid_fp32(dim, 0.25F);
    std::vector<float> nan_fp32(dim, std::numeric_limits<float>::quiet_NaN());
    auto valid_codes = encode_fp16(valid_fp32, dim);
    auto nan_codes = encode_fp16(nan_fp32, dim);

    REQUIRE(is_nan_bits(generic::FP16ComputeIP(valid_codes.data(), nan_codes.data(), dim)));
    REQUIRE(is_nan_bits(generic::FP16ComputeL2Sqr(valid_codes.data(), nan_codes.data(), dim)));
    if (SimdStatus::SupportSSE()) {
        REQUIRE(is_nan_bits(sse::FP16ComputeIP(valid_codes.data(), nan_codes.data(), dim)));
        REQUIRE(is_nan_bits(sse::FP16ComputeL2Sqr(valid_codes.data(), nan_codes.data(), dim)));
    }
    if (SimdStatus::SupportAVXF16C()) {
        REQUIRE(is_nan_bits(avx::FP16ComputeIP(valid_codes.data(), nan_codes.data(), dim)));
        REQUIRE(is_nan_bits(avx::FP16ComputeL2Sqr(valid_codes.data(), nan_codes.data(), dim)));
    }
    if (SimdStatus::SupportAVX2F16C()) {
        REQUIRE(is_nan_bits(avx2::FP16ComputeIP(valid_codes.data(), nan_codes.data(), dim)));
        REQUIRE(is_nan_bits(avx2::FP16ComputeL2Sqr(valid_codes.data(), nan_codes.data(), dim)));
    }
    if (SimdStatus::SupportAVX512F16C()) {
        REQUIRE(is_nan_bits(avx512::FP16ComputeIP(valid_codes.data(), nan_codes.data(), dim)));
        REQUIRE(is_nan_bits(avx512::FP16ComputeL2Sqr(valid_codes.data(), nan_codes.data(), dim)));
    }
    if (SimdStatus::SupportNEON()) {
        REQUIRE(is_nan_bits(neon::FP16ComputeIP(valid_codes.data(), nan_codes.data(), dim)));
        REQUIRE(is_nan_bits(neon::FP16ComputeL2Sqr(valid_codes.data(), nan_codes.data(), dim)));
    }
    if (SimdStatus::SupportSVE()) {
        REQUIRE(is_nan_bits(sve::FP16ComputeIP(valid_codes.data(), nan_codes.data(), dim)));
        REQUIRE(is_nan_bits(sve::FP16ComputeL2Sqr(valid_codes.data(), nan_codes.data(), dim)));
    }
}

#define TEST_ACCURACY(Func)                                                           \
    {                                                                                 \
        float gt, sse, avx, avx2, avx512, neon, sve;                                  \
        gt = generic::Func(vec1.data() + i * dim, vec2.data() + i * dim, dim);        \
        if (SimdStatus::SupportSSE()) {                                               \
            sse = sse::Func(vec1.data() + i * dim, vec2.data() + i * dim, dim);       \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(sse));                   \
        }                                                                             \
        if (SimdStatus::SupportAVXF16C()) {                                           \
            avx = avx::Func(vec1.data() + i * dim, vec2.data() + i * dim, dim);       \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(avx));                   \
        }                                                                             \
        if (SimdStatus::SupportAVX2F16C()) {                                          \
            avx2 = avx2::Func(vec1.data() + i * dim, vec2.data() + i * dim, dim);     \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(avx2));                  \
        }                                                                             \
        if (SimdStatus::SupportAVX512F16C()) {                                        \
            avx512 = avx512::Func(vec1.data() + i * dim, vec2.data() + i * dim, dim); \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(avx512));                \
        }                                                                             \
        if (SimdStatus::SupportNEON()) {                                              \
            neon = neon::Func(vec1.data() + i * dim, vec2.data() + i * dim, dim);     \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(neon));                  \
        }                                                                             \
        if (SimdStatus::SupportSVE()) {                                               \
            sve = sve::Func(vec1.data() + i * dim, vec2.data() + i * dim, dim);       \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(sve));                   \
        }                                                                             \
    };

TEST_CASE("FP16 SIMD Compute", "[ut][simd]") {
    int64_t dim = GENERATE(1, 8, 16, 32, 256);
    int64_t count = 100;

    auto vec1_fp32 = fixtures::generate_vectors(count, dim, false, 39);
    auto vec1 = encode_fp16(vec1_fp32, count * dim);
    auto vec2_fp32 = fixtures::generate_vectors(count, dim, false, 87);
    auto vec2 = encode_fp16(vec2_fp32, count * dim);
    for (uint64_t j = 0; j < count; ++j) {
        auto i = j * 2;
        TEST_ACCURACY(FP16ComputeIP);
        TEST_ACCURACY(FP16ComputeL2Sqr);
        REQUIRE(
            fixtures::dist_t(FP16ComputeIP(vec1.data() + i * dim, vec2.data() + i * dim, dim)) ==
            fixtures::dist_t(
                generic::FP16ComputeIP(vec1.data() + i * dim, vec2.data() + i * dim, dim)));
        REQUIRE(
            fixtures::dist_t(FP16ComputeL2Sqr(vec1.data() + i * dim, vec2.data() + i * dim, dim)) ==
            fixtures::dist_t(
                generic::FP16ComputeL2Sqr(vec1.data() + i * dim, vec2.data() + i * dim, dim)));
    }
}

TEST_CASE("SVE FP16 covers every lane at arbitrary vector lengths", "[ut][simd]") {
    if (!SimdStatus::SupportSVE()) {
        return;
    }
    // IEEE half encodings of 1 and 2; expected reductions are exact.
    const std::vector<uint16_t> one(257, 0x3c00U);
    const std::vector<uint16_t> two(257, 0x4000U);
    const auto* x = reinterpret_cast<const uint8_t*>(one.data());
    const auto* y = reinterpret_cast<const uint8_t*>(two.data());
    for (uint64_t dim = 0; dim <= one.size(); ++dim) {
        CAPTURE(dim);
        REQUIRE(sve::FP16ComputeIP(x, y, dim) == static_cast<float>(2 * dim));
        REQUIRE(sve::FP16ComputeL2Sqr(x, y, dim) == static_cast<float>(dim));
    }
}

#define BENCHMARK_SIMD_COMPUTE(Simd, Comp)                                         \
    BENCHMARK_ADVANCED(#Simd #Comp) {                                              \
        for (int i = 0; i < count; ++i) {                                          \
            Simd::Comp(vec1.data() + i * 2 * dim, vec2.data() + i * 2 * dim, dim); \
        }                                                                          \
        return;                                                                    \
    }

TEST_CASE("FP16 Benchmark", "[ut][simd][!benchmark]") {
    int64_t count = 500;
    int64_t dim = 128;
    auto vec1_fp32 = fixtures::generate_vectors(count, dim, false, 37);
    auto vec1 = encode_fp16(vec1_fp32, count * dim);
    auto vec2_fp32 = fixtures::generate_vectors(count, dim, false, 86);
    auto vec2 = encode_fp16(vec2_fp32, count * dim);
    BENCHMARK_SIMD_COMPUTE(generic, FP16ComputeIP);
    if (SimdStatus::SupportSSE()) {
        BENCHMARK_SIMD_COMPUTE(sse, FP16ComputeIP);
    }
    if (SimdStatus::SupportAVX2F16C()) {
        BENCHMARK_SIMD_COMPUTE(avx2, FP16ComputeIP);
    }
    if (SimdStatus::SupportAVX512F16C()) {
        BENCHMARK_SIMD_COMPUTE(avx512, FP16ComputeIP);
    }
    if (SimdStatus::SupportNEON()) {
        BENCHMARK_SIMD_COMPUTE(neon, FP16ComputeIP);
    }
    if (SimdStatus::SupportSVE()) {
        BENCHMARK_SIMD_COMPUTE(sve, FP16ComputeIP);
    }

    BENCHMARK_SIMD_COMPUTE(generic, FP16ComputeL2Sqr);
    if (SimdStatus::SupportSSE()) {
        BENCHMARK_SIMD_COMPUTE(sse, FP16ComputeL2Sqr);
    }
    if (SimdStatus::SupportAVX2F16C()) {
        BENCHMARK_SIMD_COMPUTE(avx2, FP16ComputeL2Sqr);
    }
    if (SimdStatus::SupportAVX512F16C()) {
        BENCHMARK_SIMD_COMPUTE(avx512, FP16ComputeL2Sqr);
    }
    if (SimdStatus::SupportNEON()) {
        BENCHMARK_SIMD_COMPUTE(neon, FP16ComputeL2Sqr);
    }
    if (SimdStatus::SupportSVE()) {
        BENCHMARK_SIMD_COMPUTE(sve, FP16ComputeL2Sqr);
    }
}
