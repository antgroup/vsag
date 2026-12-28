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

#include "rabitq_simd.h"

#include <algorithm>
#include <array>
#include <catch2/benchmark/catch_benchmark.hpp>
#include <cstring>
#include <limits>
#include <random>

#include "fp32_simd.h"
#include "kernels/rabitq_compute.h"
#include "simd/maxsim.h"
#include "simd/rabitq_lane.h"
#include "simd/rabitq_refine_simd.h"
#include "simd_status.h"
#include "unittest.h"

using namespace vsag;

#define TEST_ACCURACY_FP32(Func)                                 \
    {                                                            \
        float generic, sse, avx, avx2, avx512, neon;             \
        generic = generic::Func(query, base, dim, inv_sqrt_d);   \
        REQUIRE(std::abs(gt - generic) < 1e-4);                  \
        if (SimdStatus::SupportSSE()) {                          \
            sse = sse::Func(query, base, dim, inv_sqrt_d);       \
            REQUIRE(std::abs(gt - sse) < 1e-4);                  \
        }                                                        \
        if (SimdStatus::SupportAVX()) {                          \
            avx = avx::Func(query, base, dim, inv_sqrt_d);       \
            REQUIRE(std::abs(gt - avx) < 1e-4);                  \
        }                                                        \
        if (SimdStatus::SupportAVX2()) {                         \
            avx2 = avx2::Func(query, base, dim, inv_sqrt_d);     \
            REQUIRE(std::abs(gt - avx2) < 1e-4);                 \
        }                                                        \
        if (SimdStatus::SupportAVX512()) {                       \
            avx512 = avx512::Func(query, base, dim, inv_sqrt_d); \
            REQUIRE(std::abs(gt - avx512) < 1e-4);               \
        }                                                        \
        if (SimdStatus::SupportNEON()) {                         \
            neon = neon::Func(query, base, dim, inv_sqrt_d);     \
            REQUIRE(std::abs(gt - neon) < 1e-4);                 \
        }                                                        \
        if (SimdStatus::SupportSVE()) {                          \
            auto sve = sve::Func(query, base, dim, inv_sqrt_d);  \
            REQUIRE(std::abs(gt - sve) < 1e-4);                  \
        }                                                        \
    }

#define TEST_ACCURACY_SQ4(Func)                                                \
    {                                                                          \
        float gt, avx512;                                                      \
        gt = generic::Func(codes.data(), bits.data(), dim);                    \
        if (SimdStatus::SupportAVX512()) {                                     \
            avx512 = avx512::Func(codes.data(), bits.data(), dim);             \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(avx512));         \
        }                                                                      \
        if (SimdStatus::SupportAVX512VPOPCNTDQ()) {                            \
            float res = avx512vpopcntdq::Func(codes.data(), bits.data(), dim); \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(res));            \
        }                                                                      \
        if (SimdStatus::SupportSVE()) {                                        \
            float sve = sve::Func(codes.data(), bits.data(), dim);             \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(sve));            \
        }                                                                      \
        if (SimdStatus::SupportNEON()) {                                       \
            float neon = neon::Func(codes.data(), bits.data(), dim);           \
            REQUIRE(fixtures::dist_t(gt) == fixtures::dist_t(neon));           \
        }                                                                      \
    }

#define BENCHMARK_SIMD_COMPUTE_SQ4(Simd, Comp)          \
    BENCHMARK_ADVANCED(#Simd #Comp) {                   \
        for (int i = 0; i < count; ++i) {               \
            Simd::Comp(codes.data(), bits.data(), dim); \
        }                                               \
        return;                                         \
    }

TEST_CASE("RaBitQ Lane packing preserves three-bit codes and centered inner products",
          "[ut][rabitq][simd][lane]") {
    for (uint64_t dim : {0, 1, 63, 65, 127, 129, 959}) {
        REQUIRE_FALSE(CanUseRaBitQLane(dim));
    }
    std::mt19937 rng(7163);
    std::uniform_real_distribution<float> sample(-1.0F, 1.0F);
    for (uint64_t dim : {64, 128, 192, 256, 384, 768, 960, 1024, 1536}) {
        CAPTURE(dim);
        REQUIRE(CanUseRaBitQLane(dim) == SimdStatus::SupportAVX512());
        std::vector<float> query(dim);
        for (auto& value : query) {
            value = sample(rng);
        }
        const uint64_t bytes = 3 * dim / 8;
        std::array<std::vector<uint8_t>, 4> original, packed;
        const uint8_t* lanes[4];
        for (uint32_t i = 0; i < 4; ++i) {
            original[i].resize(bytes);
            for (auto& byte : original[i]) {
                byte = i == 0 ? 0 : i == 1 ? 0xff : static_cast<uint8_t>(rng());
            }
            packed[i].resize(bytes + 2, 0x5a);
            PackRaBitQLane(original[i].data(), packed[i].data() + 1, dim);
            lanes[i] = packed[i].data() + 1;
            REQUIRE(packed[i].front() == 0x5a);
            REQUIRE(packed[i].back() == 0x5a);
            std::vector<uint8_t> restored(bytes + 2, 0xa5);
            UnpackRaBitQLane(lanes[i], restored.data() + 1, dim);
            REQUIRE(restored.front() == 0xa5);
            REQUIRE(restored.back() == 0xa5);
            REQUIRE(std::memcmp(original[i].data(), restored.data() + 1, bytes) == 0);

            // Compare both directions independently: a round trip alone can mask matching bugs.
            auto scalar_packed = std::vector<uint8_t>(bytes + 2, 0x5a);
            auto scalar_restored = std::vector<uint8_t>(bytes + 2, 0xa5);
            {
                // Catch2 runs these cases serially. Disable only the dispatch gate, and
                // restore it before any assertions or calls to the packed IP kernels.
                struct ScopedFallback {
                    RaBitQLaneIPType saved = RaBitQLaneIP;
                    ScopedFallback() {
                        RaBitQLaneIP = nullptr;
                    }
                    ~ScopedFallback() {
                        RaBitQLaneIP = saved;
                    }
                } fallback;
                PackRaBitQLane(original[i].data(), scalar_packed.data() + 1, dim);
                UnpackRaBitQLane(lanes[i], scalar_restored.data() + 1, dim);
            }
            REQUIRE(scalar_packed == packed[i]);
            REQUIRE(scalar_restored == restored);
        }
        if (!CanUseRaBitQLane(dim)) {
            continue;
        }
        float actual[4], expected[4];
        RaBitQFloatThreeBitCenteredIPBatch4(query.data(),
                                            original[0].data(),
                                            original[1].data(),
                                            original[2].data(),
                                            original[3].data(),
                                            dim,
                                            expected);
        RaBitQLaneIPBatch4(query.data(), lanes[0], lanes[1], lanes[2], lanes[3], dim, actual);
        REQUIRE(std::memcmp(actual, expected, sizeof(actual)) == 0);
        for (uint32_t i = 0; i < 4; ++i) {
            const float single = RaBitQLaneIP(query.data(), lanes[i], dim);
            const float reference =
                RaBitQFloatThreeBitCenteredIP(query.data(), original[i].data(), dim);
            REQUIRE(std::memcmp(&single, &reference, sizeof(float)) == 0);
        }
    }
}

TEST_CASE("RaBitQ SQ4U-BQ Compute Benchmark", "[ut][simd][!benchmark]") {
    std::vector<uint8_t> codes = {0xFF,
                                  0xFF,  // [1111 1111, 1111 1111]
                                  0x0F,
                                  0x0F,  // [0000 1111, 0000 1111]
                                  0xF0,
                                  0xF0,  // [1111 0000, 1111 0000]
                                  0x00,
                                  0x00};  // [0000 0000, 0000 0000]
    codes.resize(64);
    std::vector<uint8_t> bits = {0xAA, 0x55};  // [1010 1010, 0101 0101]
    bits.resize(64);

    int count = 10000;
    int dim = 32;

    BENCHMARK_SIMD_COMPUTE_SQ4(generic, RaBitQSQ4UBinaryIP);
    if (SimdStatus::SupportAVX512()) {
        BENCHMARK_SIMD_COMPUTE_SQ4(avx512, RaBitQSQ4UBinaryIP);
    }
    if (SimdStatus::SupportAVX512VPOPCNTDQ()) {
        BENCHMARK_SIMD_COMPUTE_SQ4(avx512vpopcntdq, RaBitQSQ4UBinaryIP);
    }
    if (SimdStatus::SupportSVE()) {
        BENCHMARK_SIMD_COMPUTE_SQ4(sve, RaBitQSQ4UBinaryIP);
    }
    if (SimdStatus::SupportNEON()) {
        BENCHMARK_SIMD_COMPUTE_SQ4(neon, RaBitQSQ4UBinaryIP);
    }
}

TEST_CASE("RaBitQ SQ4U-BQ Compute Codes", "[ut][simd]") {
    std::vector<uint8_t> codes = {0xFF,
                                  0xFF,  // [1111 1111, 1111 1111]
                                  0x0F,
                                  0x0F,  // [0000 1111, 0000 1111]
                                  0xF0,
                                  0xF0,  // [1111 0000, 1111 0000]
                                  0x00,
                                  0x00};  // [0000 0000, 0000 0000]
    codes.resize(64);
    std::vector<uint8_t> bits = {0xAA, 0x55};  // [1010 1010, 0101 0101]
    bits.resize(64);

    for (auto dim = 0; dim < 17; dim++) {
        uint32_t result = generic::RaBitQSQ4UBinaryIP(codes.data(), bits.data(), dim);
        const auto packed = generic::RaBitQSQ4UBinaryIPWithBaseSum(codes.data(), bits.data(), dim);
        REQUIRE(static_cast<uint32_t>(packed) == result);
        uint32_t expected_base_sum = 0;
        for (uint64_t i = 0; i < (static_cast<uint64_t>(dim) + 7) / 8; ++i) {
            expected_base_sum += static_cast<uint32_t>(__builtin_popcount(bits[i]));
        }
        REQUIRE(static_cast<uint32_t>(packed >> 32U) == expected_base_sum);
        if (SimdStatus::SupportAVX2()) {
            REQUIRE(avx2::RaBitQSQ4UBinaryIPWithBaseSum(codes.data(), bits.data(), dim) == packed);
        }
        TEST_ACCURACY_SQ4(RaBitQSQ4UBinaryIP);
        if (dim == 0) {
            REQUIRE(result == 0);
        } else if (dim <= 8) {
            // 4 * 1 + 4 * 2 + 2 * 4 + 2 * 8
            REQUIRE(result == 36);
        } else {
            // 8 * 1 + 4 * 2 + 4 * 4 + 0 * 8
            REQUIRE(result == 32);
        }
    }
}

TEST_CASE("RaBitQ SQ4U-BQ with base sum Batch4", "[ut][simd]") {
    const std::vector<uint64_t> dims = {
        0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 511, 512, 513, 959, 960, 961};

    for (const auto dim : dims) {
        const uint64_t num_bytes = (dim + 7) / 8;
        std::vector<uint8_t> query_codes(std::max<uint64_t>(1, 4 * num_bytes));
        std::vector<uint8_t> base_codes(std::max<uint64_t>(1, 4 * num_bytes));
        for (uint64_t i = 0; i < query_codes.size(); ++i) {
            query_codes[i] = static_cast<uint8_t>(53U * i + 17U);
        }
        for (uint64_t i = 0; i < base_codes.size(); ++i) {
            base_codes[i] = static_cast<uint8_t>(71U * i + 29U);
        }

        if ((dim & 7U) != 0U) {
            const auto valid_mask = static_cast<uint8_t>((1U << (dim & 7U)) - 1U);
            for (uint32_t bit = 0; bit < 4; ++bit) {
                query_codes[bit * num_bytes + num_bytes - 1] &= valid_mask;
                base_codes[bit * num_bytes + num_bytes - 1] &= valid_mask;
            }
        }

        const uint8_t* bits1 = base_codes.data();
        const uint8_t* bits2 = bits1 + num_bytes;
        const uint8_t* bits3 = bits2 + num_bytes;
        const uint8_t* bits4 = bits3 + num_bytes;
        const uint8_t* bases[4] = {bits1, bits2, bits3, bits4};
        uint32_t expected_ip[4] = {0, 0, 0, 0};
        uint32_t expected_base_sum[4] = {0, 0, 0, 0};
        for (uint64_t d = 0; d < dim; ++d) {
            const uint64_t byte_idx = d >> 3;
            const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
            uint32_t query_code = 0;
            for (uint32_t bit = 0; bit < 4; ++bit) {
                if ((query_codes[bit * num_bytes + byte_idx] & bit_mask) != 0U) {
                    query_code += 1U << bit;
                }
            }
            for (uint32_t i = 0; i < 4; ++i) {
                if ((bases[i][byte_idx] & bit_mask) != 0U) {
                    expected_ip[i] += query_code;
                    ++expected_base_sum[i];
                }
            }
        }

        uint64_t expected[4];
        for (uint32_t i = 0; i < 4; ++i) {
            expected[i] = static_cast<uint64_t>(expected_ip[i]) |
                          (static_cast<uint64_t>(expected_base_sum[i]) << 32U);
            REQUIRE(generic::RaBitQSQ4UBinaryIPWithBaseSum(query_codes.data(), bases[i], dim) ==
                    expected[i]);
            REQUIRE(RaBitQSQ4UBinaryIPWithBaseSum(query_codes.data(), bases[i], dim) ==
                    expected[i]);
            if (SimdStatus::SupportAVX2()) {
                REQUIRE(avx2::RaBitQSQ4UBinaryIPWithBaseSum(query_codes.data(), bases[i], dim) ==
                        expected[i]);
            }
            if (SimdStatus::SupportAVX512VPOPCNTDQ()) {
                REQUIRE(avx512vpopcntdq::RaBitQSQ4UBinaryIPWithBaseSum(
                            query_codes.data(), bases[i], dim) == expected[i]);
            }
        }

        auto check_batch = [&expected](auto func,
                                       const uint8_t* query,
                                       const uint8_t* base1,
                                       const uint8_t* base2,
                                       const uint8_t* base3,
                                       const uint8_t* base4,
                                       uint64_t test_dim) {
            uint64_t results[4] = {0, 0, 0, 0};
            func(query, base1, base2, base3, base4, test_dim, results);
            for (uint32_t i = 0; i < 4; ++i) {
                REQUIRE(results[i] == expected[i]);
            }
        };
        check_batch(generic::RaBitQSQ4UBinaryIPWithBaseSumBatch4,
                    query_codes.data(),
                    bits1,
                    bits2,
                    bits3,
                    bits4,
                    dim);
        check_batch(RaBitQSQ4UBinaryIPWithBaseSumBatch4,
                    query_codes.data(),
                    bits1,
                    bits2,
                    bits3,
                    bits4,
                    dim);
        if (SimdStatus::SupportAVX2()) {
            check_batch(avx2::RaBitQSQ4UBinaryIPWithBaseSumBatch4,
                        query_codes.data(),
                        bits1,
                        bits2,
                        bits3,
                        bits4,
                        dim);
        }
        if (SimdStatus::SupportAVX512VPOPCNTDQ()) {
            check_batch(avx512vpopcntdq::RaBitQSQ4UBinaryIPWithBaseSumBatch4,
                        query_codes.data(),
                        bits1,
                        bits2,
                        bits3,
                        bits4,
                        dim);
        }
    }
}

TEST_CASE("RaBitQ scalar-code inner products", "[ut][simd]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 128, 960, 4097};

    for (const auto dim : dims) {
        for (uint32_t code_bits = 2; code_bits <= 8; ++code_bits) {
            const uint32_t code_mask = (1U << code_bits) - 1U;
            std::vector<uint8_t> codes1(dim);
            std::vector<uint8_t> codes2(dim);
            std::vector<float> query(dim);
            uint64_t expected_code_ip = 0;
            float expected_query_ip = 0.0F;
            for (uint64_t d = 0; d < dim; ++d) {
                codes1[d] = static_cast<uint8_t>((17U * d + 3U) & code_mask);
                codes2[d] = static_cast<uint8_t>((29U * d + 5U) & code_mask);
                query[d] = static_cast<float>(static_cast<int64_t>(d % 23U) - 11) * 0.03125F;
                expected_code_ip += static_cast<uint64_t>(codes1[d]) * codes2[d];
                expected_query_ip += query[d] * codes1[d];
            }

            REQUIRE(generic::RaBitQCodeCodeIP(codes1.data(), codes2.data(), dim) ==
                    expected_code_ip);
            REQUIRE(RaBitQCodeCodeIP(codes1.data(), codes2.data(), dim) == expected_code_ip);
            REQUIRE(std::abs(generic::RaBitQFloatSQIP(query.data(), codes1.data(), dim) -
                             expected_query_ip) < 1e-4F);
            REQUIRE(std::abs(RaBitQFloatSQIP(query.data(), codes1.data(), dim) -
                             expected_query_ip) < 1e-3F);
            if (SimdStatus::SupportSSE()) {
                REQUIRE(sse::RaBitQCodeCodeIP(codes1.data(), codes2.data(), dim) ==
                        expected_code_ip);
                REQUIRE(std::abs(sse::RaBitQFloatSQIP(query.data(), codes1.data(), dim) -
                                 expected_query_ip) < 1e-3F);
            }
            if (SimdStatus::SupportAVX2()) {
                REQUIRE(avx2::RaBitQCodeCodeIP(codes1.data(), codes2.data(), dim) ==
                        expected_code_ip);
                REQUIRE(std::abs(avx2::RaBitQFloatSQIP(query.data(), codes1.data(), dim) -
                                 expected_query_ip) < 1e-3F);
            }
            if (SimdStatus::SupportAVX512()) {
                REQUIRE(avx512::RaBitQCodeCodeIP(codes1.data(), codes2.data(), dim) ==
                        expected_code_ip);
                REQUIRE(std::abs(avx512::RaBitQFloatSQIP(query.data(), codes1.data(), dim) -
                                 expected_query_ip) < 1e-3F);
            }
            if (SimdStatus::SupportNEON()) {
                REQUIRE(neon::RaBitQCodeCodeIP(codes1.data(), codes2.data(), dim) ==
                        expected_code_ip);
                REQUIRE(std::abs(neon::RaBitQFloatSQIP(query.data(), codes1.data(), dim) -
                                 expected_query_ip) < 1e-3F);
            }
            if (SimdStatus::SupportSVE()) {
                REQUIRE(sve::RaBitQCodeCodeIP(codes1.data(), codes2.data(), dim) ==
                        expected_code_ip);
                REQUIRE(std::abs(sve::RaBitQFloatSQIP(query.data(), codes1.data(), dim) -
                                 expected_query_ip) < 1e-3F);
            }
        }
    }
}

TEST_CASE("RaBitQ FP32-BQ SIMD Compute Codes", "[ut][simd]") {
    auto dims = fixtures::get_common_used_dims();
    int64_t count = 100;

    for (const auto& dim : dims) {
        uint32_t code_size = (dim + 7) / 8;
        float inv_sqrt_d = 1.0f / sqrt(dim);
        std::vector<float> queries;
        std::vector<uint8_t> bases;
        std::tie(queries, bases) = fixtures::GenerateBinaryVectorsAndCodes(count, dim);

        for (uint64_t i = 0; i < count; ++i) {
            auto* query = queries.data() + i * dim;
            auto* base = bases.data() + i * code_size;

            auto gt = FP32ComputeIP(query, query, dim);
            TEST_ACCURACY_FP32(RaBitQFloatBinaryIP);
        }
    }
}

TEST_CASE("RaBitQ FP32-BQ SIMD preserves raw and signed tail products", "[ut][simd]") {
    // Cover every remainder of the NEON 12/8/4-element loops, including dim=70
    // used by the residual original-query full-factor regression.
    for (uint64_t dim = 0; dim <= 80; ++dim) {
        for (const uint8_t pattern : {0x00, 0xFF, 0x55, 0xAA}) {
            std::vector<uint8_t> bits((dim + 7) / 8, pattern);
            std::vector<float> values(dim);
            for (uint64_t d = 0; d < dim; ++d) {
                values[d] = static_cast<float>(static_cast<int>(d % 7) - 3) * 0.25F;
            }
            for (const float inv_sqrt_d : {0.0F, 0.0005F, 0.125F}) {
                CAPTURE(dim, pattern, inv_sqrt_d);
                // Small scales select the raw 0/1 dot product; otherwise bits
                // represent signed +/-inv_sqrt_d coordinates.
                const float positive = inv_sqrt_d > 1e-3 ? inv_sqrt_d : 1.0F;
                const float negative = inv_sqrt_d > 1e-3 ? -inv_sqrt_d : 0.0F;
                float gt = 0.0F;
                for (uint64_t d = 0; d < dim; ++d) {
                    const bool bit = ((bits[d / 8] >> (d % 8)) & 1U) != 0U;
                    gt += values[d] * (bit ? positive : negative);
                }
                const auto* query = values.data();
                const auto* base = bits.data();
                TEST_ACCURACY_FP32(RaBitQFloatBinaryIP);
            }
        }
    }
}

TEST_CASE("RaBitQ FP32-BQ SIMD Batch4 Compute Codes", "[ut][simd]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 960};

    for (const auto dim : dims) {
        const uint64_t code_size = (dim + 7) / 8;
        const float inv_sqrt_d = dim == 0 ? 1.0F : 1.0F / std::sqrt(static_cast<float>(dim));
        std::vector<float> query(dim);
        std::vector<uint8_t> bases(std::max<uint64_t>(1, code_size * 4));
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 23) - 11) * 0.03125F;
        }
        for (uint64_t i = 0; i < bases.size(); ++i) {
            bases[i] = static_cast<uint8_t>(31U * i + 17U);
        }

        const auto* bits1 = bases.data();
        const auto* bits2 = bits1 + code_size;
        const auto* bits3 = bits2 + code_size;
        const auto* bits4 = bits3 + code_size;
        float expected[4] = {
            generic::RaBitQFloatBinaryIP(query.data(), bits1, dim, inv_sqrt_d),
            generic::RaBitQFloatBinaryIP(query.data(), bits2, dim, inv_sqrt_d),
            generic::RaBitQFloatBinaryIP(query.data(), bits3, dim, inv_sqrt_d),
            generic::RaBitQFloatBinaryIP(query.data(), bits4, dim, inv_sqrt_d),
        };

        auto check_result = [&expected](const float* result) {
            for (uint32_t i = 0; i < 4; ++i) {
                REQUIRE(std::abs(expected[i] - result[i]) < 1e-4F);
            }
        };

        float result[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        generic::RaBitQFloatBinaryIPBatch4(
            query.data(), bits1, bits2, bits3, bits4, dim, inv_sqrt_d, result);
        check_result(result);
        if (SimdStatus::SupportSSE()) {
            sse::RaBitQFloatBinaryIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, inv_sqrt_d, result);
            check_result(result);
        }
        if (SimdStatus::SupportAVX()) {
            avx::RaBitQFloatBinaryIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, inv_sqrt_d, result);
            check_result(result);
        }
        if (SimdStatus::SupportAVX2()) {
            avx2::RaBitQFloatBinaryIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, inv_sqrt_d, result);
            check_result(result);
        }
        if (SimdStatus::SupportAVX512()) {
            avx512::RaBitQFloatBinaryIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, inv_sqrt_d, result);
            check_result(result);
        }
        if (SimdStatus::SupportNEON()) {
            neon::RaBitQFloatBinaryIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, inv_sqrt_d, result);
            check_result(result);
        }
        if (SimdStatus::SupportSVE()) {
            sve::RaBitQFloatBinaryIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, inv_sqrt_d, result);
            check_result(result);
        }
    }
}

TEST_CASE("RaBitQ FP32-BQ Batch4 preserves legacy high-dimensional coding", "[ut][simd]") {
    const uint64_t dim = GENERATE(1000000ULL, 1000001ULL, 1000002ULL, 1000003ULL, 1048576ULL);
    const uint64_t code_size = (dim + 7) / 8;
    const float inv_sqrt_d = 1.0F / std::sqrt(static_cast<float>(dim));
    if (dim == 1000000) {
        REQUIRE(inv_sqrt_d > 1e-3);
        REQUIRE(inv_sqrt_d == 1e-3F);
    } else {
        REQUIRE(inv_sqrt_d < 1e-3F);
    }

    std::vector<float> query(dim, 0.0F);
    query[0] = 1.0F;
    std::vector<uint8_t> codes(code_size * 4, 0);
    codes[0] = 1;
    codes[code_size * 2] = 1;
    if (dim == 1048576) {
        query[0] = 0.5F;
        query[1] = -0.5F;
        query[2] = 0.5F;
        query[3] = -0.5F;
        codes[0] = 0b0101;
        codes[code_size * 2] = 0b0101;
    }
    const uint64_t tail = dim % 4;
    for (uint64_t d = dim - tail; d < dim; ++d) {
        query[d] = 1.0F;
        const auto bit_mask = static_cast<uint8_t>(1U << (d % 8));
        codes[d / 8] |= bit_mask;
        codes[code_size * 2 + d / 8] |= bit_mask;
    }
    const uint8_t* bits[4] = {codes.data(),
                              codes.data() + code_size,
                              codes.data() + code_size * 2,
                              codes.data() + code_size * 3};

    auto check = [&](RaBitQFloatBinaryType single, RaBitQFloatBinaryBatch4Type batch) {
        float results[4];
        batch(query.data(), bits[0], bits[1], bits[2], bits[3], dim, inv_sqrt_d, results);
        for (uint32_t i = 0; i < 4; ++i) {
            const float expected =
                generic::RaBitQFloatBinaryIP(query.data(), bits[i], dim, inv_sqrt_d);
            REQUIRE(std::abs(results[i] - expected) < 1e-6F);
            REQUIRE(std::abs(single(query.data(), bits[i], dim, inv_sqrt_d) - expected) < 1e-6F);
            if (dim > 1000000) {
                REQUIRE(results[i] == (i % 2 == 0 ? 1.0F + static_cast<float>(tail) : 0.0F));
            }
        }
    };

    check(generic::RaBitQFloatBinaryIP, generic::RaBitQFloatBinaryIPBatch4);
    if (SimdStatus::SupportSSE()) {
        check(sse::RaBitQFloatBinaryIP, sse::RaBitQFloatBinaryIPBatch4);
    }
    if (SimdStatus::SupportAVX()) {
        check(avx::RaBitQFloatBinaryIP, avx::RaBitQFloatBinaryIPBatch4);
    }
    if (SimdStatus::SupportAVX2()) {
        check(avx2::RaBitQFloatBinaryIP, avx2::RaBitQFloatBinaryIPBatch4);
    }
    if (SimdStatus::SupportAVX512()) {
        check(avx512::RaBitQFloatBinaryIP, avx512::RaBitQFloatBinaryIPBatch4);
    }
    if (SimdStatus::SupportNEON()) {
        check(neon::RaBitQFloatBinaryIP, neon::RaBitQFloatBinaryIPBatch4);
    }
    if (SimdStatus::SupportSVE()) {
        check(sve::RaBitQFloatBinaryIP, sve::RaBitQFloatBinaryIPBatch4);
    }
}

TEST_CASE("RaBitQ NEON single and Batch4 preserve binary tail", "[ut][simd]") {
    const float query[7] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F};
    const uint8_t bits = 0b01010101;
    const uint64_t dim = GENERATE(5ULL, 6ULL, 7ULL);
    const float inv_sqrt_d = GENERATE(0.0F, 0.0005F, 1e-3F);
    const float expected = generic::RaBitQFloatBinaryIP(query, &bits, dim, inv_sqrt_d);
    REQUIRE(std::abs(neon::RaBitQFloatBinaryIP(query, &bits, dim, inv_sqrt_d) - expected) < 1e-6F);
    float results[4];
    neon::RaBitQFloatBinaryIPBatch4(query, &bits, &bits, &bits, &bits, dim, inv_sqrt_d, results);
    for (float result : results) {
        REQUIRE(std::abs(result - expected) < 1e-6F);
    }
}

TEST_CASE("RaBitQ SVE single and Batch4 packed-bit tails and scale boundary", "[ut][simd]") {
    if (not SimdStatus::SupportSVE()) {
        return;
    }
    const uint64_t dim = GENERATE(0ULL,
                                  1ULL,
                                  5ULL,
                                  6ULL,
                                  7ULL,
                                  8ULL,
                                  9ULL,
                                  15ULL,
                                  17ULL,
                                  31ULL,
                                  33ULL,
                                  63ULL,
                                  65ULL,
                                  95ULL,
                                  97ULL,
                                  127ULL,
                                  129ULL);
    const float scale =
        GENERATE(0.0F, 0.0005F, 1e-3F, 0.25F, std::numeric_limits<float>::quiet_NaN());
    const uint64_t code_size = std::max<uint64_t>(1, (dim + 7) / 8);
    std::vector<float> query(dim);
    std::vector<uint8_t> codes(code_size * 4);
    for (uint64_t d = 0; d < dim; ++d) {
        query[d] = static_cast<float>(static_cast<int>(d % 11) - 5) * 0.125F;
    }
    for (uint64_t i = 0; i < codes.size(); ++i) {
        codes[i] = static_cast<uint8_t>(31U * i + 17U);
    }
    for (uint64_t row = 0; row < 4; ++row) {
        const auto* code = codes.data() + row * code_size;
        const float expected = generic::RaBitQFloatBinaryIP(query.data(), code, dim, scale);
        const float actual = sve::RaBitQFloatBinaryIP(query.data(), code, dim, scale);
        REQUIRE(std::abs(actual - expected) < 1e-5F);
    }
    float results[4];
    sve::RaBitQFloatBinaryIPBatch4(query.data(),
                                   codes.data(),
                                   codes.data() + code_size,
                                   codes.data() + 2 * code_size,
                                   codes.data() + 3 * code_size,
                                   dim,
                                   scale,
                                   results);
    for (uint64_t i = 0; i < 4; ++i) {
        const auto* bits = codes.data() + i * code_size;
        const float expected = generic::RaBitQFloatBinaryIP(query.data(), bits, dim, scale);
        REQUIRE(std::abs(results[i] - expected) < 1e-5F);
        REQUIRE(results[i] == sve::RaBitQFloatBinaryIP(query.data(), bits, dim, scale));
    }
}

TEST_CASE("RaBitQ FP32 three-bit SIMD Batch4 Compute Codes", "[ut][simd]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 960};

    for (const auto dim : dims) {
        const uint64_t plane_bytes = (dim + 7) / 8;
        std::vector<float> query(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 29) - 14) * 0.03125F;
        }

        for (uint32_t reorder_bits : {0U, 1U, 5U}) {
            std::vector<uint8_t> codes(std::max<uint64_t>(1, plane_bytes * 3 * 4));
            for (uint64_t i = 0; i < codes.size(); ++i) {
                codes[i] = static_cast<uint8_t>(43U * i + 13U * reorder_bits + 5U);
            }

            const auto* bits1 = codes.data();
            const auto* bits2 = bits1 + plane_bytes * 3;
            const auto* bits3 = bits2 + plane_bytes * 3;
            const auto* bits4 = bits3 + plane_bytes * 3;
            float expected[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            generic::RaBitQFloatThreeBitIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, expected);

            auto check_result = [&expected](const float* result) {
                for (uint32_t i = 0; i < 4; ++i) {
                    REQUIRE(std::abs(expected[i] - result[i]) < 1e-4F);
                }
            };

            float result[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            generic::RaBitQFloatThreeBitIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
            check_result(result);

            std::vector<float> lookup(std::max<uint64_t>(1, plane_bytes * 256));
            generic::RaBitQFloatBuildByteIPLookupTable(query.data(), dim, lookup.data());
            generic::RaBitQFloatThreeBitIPBatch4ByLookup(
                lookup.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
            check_result(result);
            REQUIRE(std::abs(expected[0] - generic::RaBitQFloatThreeBitIPByLookup(
                                               lookup.data(), bits1, dim, reorder_bits)) < 1e-4F);
            REQUIRE(std::abs(expected[1] - generic::RaBitQFloatThreeBitIPByLookup(
                                               lookup.data(), bits2, dim, reorder_bits)) < 1e-4F);
            REQUIRE(std::abs(expected[2] - generic::RaBitQFloatThreeBitIPByLookup(
                                               lookup.data(), bits3, dim, reorder_bits)) < 1e-4F);
            REQUIRE(std::abs(expected[3] - generic::RaBitQFloatThreeBitIPByLookup(
                                               lookup.data(), bits4, dim, reorder_bits)) < 1e-4F);
            RaBitQFloatThreeBitIPBatch4ByLookup(
                lookup.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
            check_result(result);
            REQUIRE(std::abs(expected[0] - RaBitQFloatThreeBitIPByLookup(
                                               lookup.data(), bits1, dim, reorder_bits)) < 1e-4F);
            REQUIRE(std::abs(expected[1] - RaBitQFloatThreeBitIPByLookup(
                                               lookup.data(), bits2, dim, reorder_bits)) < 1e-4F);
            REQUIRE(std::abs(expected[2] - RaBitQFloatThreeBitIPByLookup(
                                               lookup.data(), bits3, dim, reorder_bits)) < 1e-4F);
            REQUIRE(std::abs(expected[3] - RaBitQFloatThreeBitIPByLookup(
                                               lookup.data(), bits4, dim, reorder_bits)) < 1e-4F);
            if (SimdStatus::SupportSSE()) {
                sse::RaBitQFloatThreeBitIPBatch4(
                    query.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                sse::RaBitQFloatThreeBitIPBatch4ByLookup(
                    lookup.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                const uint8_t* rows[] = {bits1, bits2, bits3, bits4};
                for (size_t i = 0; i < 4; ++i) {
                    REQUIRE(std::abs(expected[i] - sse::RaBitQFloatThreeBitIPByLookup(
                                                       lookup.data(), rows[i], dim, reorder_bits)) <
                            1e-4F);
                }
            }
            if (SimdStatus::SupportAVX()) {
                avx::RaBitQFloatThreeBitIPBatch4(
                    query.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
            }
            if (SimdStatus::SupportAVX2()) {
                avx2::RaBitQFloatThreeBitIPBatch4(
                    query.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                avx2::RaBitQFloatThreeBitIPBatch4ByLookup(
                    lookup.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                REQUIRE(std::abs(expected[0] - avx2::RaBitQFloatThreeBitIPByLookup(
                                                   lookup.data(), bits1, dim, reorder_bits)) <
                        1e-4F);
                REQUIRE(std::abs(expected[1] - avx2::RaBitQFloatThreeBitIPByLookup(
                                                   lookup.data(), bits2, dim, reorder_bits)) <
                        1e-4F);
                REQUIRE(std::abs(expected[2] - avx2::RaBitQFloatThreeBitIPByLookup(
                                                   lookup.data(), bits3, dim, reorder_bits)) <
                        1e-4F);
                REQUIRE(std::abs(expected[3] - avx2::RaBitQFloatThreeBitIPByLookup(
                                                   lookup.data(), bits4, dim, reorder_bits)) <
                        1e-4F);
            }
            if (SimdStatus::SupportAVX512()) {
                avx512::RaBitQFloatThreeBitIPBatch4(
                    query.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                avx512::RaBitQFloatThreeBitIPBatch4ByLookup(
                    lookup.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                REQUIRE(std::abs(expected[0] - avx512::RaBitQFloatThreeBitIPByLookup(
                                                   lookup.data(), bits1, dim, reorder_bits)) <
                        1e-4F);
                REQUIRE(std::abs(expected[1] - avx512::RaBitQFloatThreeBitIPByLookup(
                                                   lookup.data(), bits2, dim, reorder_bits)) <
                        1e-4F);
                REQUIRE(std::abs(expected[2] - avx512::RaBitQFloatThreeBitIPByLookup(
                                                   lookup.data(), bits3, dim, reorder_bits)) <
                        1e-4F);
                REQUIRE(std::abs(expected[3] - avx512::RaBitQFloatThreeBitIPByLookup(
                                                   lookup.data(), bits4, dim, reorder_bits)) <
                        1e-4F);
            }
            if (SimdStatus::SupportNEON()) {
                neon::RaBitQFloatThreeBitIPBatch4(
                    query.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                neon::RaBitQFloatThreeBitIPBatch4ByLookup(
                    lookup.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                const uint8_t* rows[] = {bits1, bits2, bits3, bits4};
                for (size_t i = 0; i < 4; ++i) {
                    REQUIRE(std::abs(expected[i] - neon::RaBitQFloatThreeBitIPByLookup(
                                                       lookup.data(), rows[i], dim, reorder_bits)) <
                            1e-4F);
                }
            }
            if (SimdStatus::SupportSVE()) {
                sve::RaBitQFloatThreeBitIPBatch4(
                    query.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                sve::RaBitQFloatThreeBitIPBatch4ByLookup(
                    lookup.data(), bits1, bits2, bits3, bits4, dim, reorder_bits, result);
                check_result(result);
                const uint8_t* rows[] = {bits1, bits2, bits3, bits4};
                for (size_t i = 0; i < 4; ++i) {
                    REQUIRE(std::abs(expected[i] - sve::RaBitQFloatThreeBitIPByLookup(
                                                       lookup.data(), rows[i], dim, reorder_bits)) <
                            1e-4F);
                }
            }
        }
    }
}

TEST_CASE("RaBitQ FP32 two-bit centered SIMD Batch4 Compute Codes", "[ut][simd]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 960};

    for (const auto dim : dims) {
        const uint64_t plane_bytes = (dim + 7) / 8;
        std::vector<float> query(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 29) - 14) * 0.03125F;
        }

        std::vector<uint8_t> codes(std::max<uint64_t>(1, plane_bytes * 2 * 4));
        for (uint64_t i = 0; i < codes.size(); ++i) {
            codes[i] = static_cast<uint8_t>(43U * i + 5U);
        }

        const auto* bits1 = codes.data();
        const auto* bits2 = bits1 + plane_bytes * 2;
        const auto* bits3 = bits2 + plane_bytes * 2;
        const auto* bits4 = bits3 + plane_bytes * 2;
        const uint8_t* all_bits[4] = {bits1, bits2, bits3, bits4};

        float expected[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (uint64_t d = 0; d < dim; ++d) {
            const uint64_t byte_idx = d >> 3;
            const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
            for (uint32_t i = 0; i < 4; ++i) {
                const uint8_t* plane0 = all_bits[i];
                const uint8_t* plane1 = all_bits[i] + plane_bytes;
                float weight = (plane0[byte_idx] & bit_mask) != 0U ? 1.0F : -1.0F;
                weight += (plane1[byte_idx] & bit_mask) != 0U ? 0.5F : -0.5F;
                expected[i] += query[d] * weight;
            }
        }

        auto check_result = [&expected](const float* result) {
            for (uint32_t i = 0; i < 4; ++i) {
                REQUIRE(std::abs(expected[i] - result[i]) < 1e-4F);
            }
        };
        auto check_one = [&](auto func, const uint8_t* bits, float expected_value) {
            REQUIRE(std::abs(expected_value - func(query.data(), bits, dim)) < 1e-4F);
        };

        float result[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        generic::RaBitQFloatTwoBitCenteredIPBatch4(
            query.data(), bits1, bits2, bits3, bits4, dim, result);
        check_result(result);
        check_one(generic::RaBitQFloatTwoBitCenteredIP, bits1, expected[0]);
        check_one(generic::RaBitQFloatTwoBitCenteredIP, bits2, expected[1]);
        check_one(generic::RaBitQFloatTwoBitCenteredIP, bits3, expected[2]);
        check_one(generic::RaBitQFloatTwoBitCenteredIP, bits4, expected[3]);

        RaBitQFloatTwoBitCenteredIPBatch4(query.data(), bits1, bits2, bits3, bits4, dim, result);
        check_result(result);
        check_one(RaBitQFloatTwoBitCenteredIP, bits1, expected[0]);
        check_one(RaBitQFloatTwoBitCenteredIP, bits2, expected[1]);
        check_one(RaBitQFloatTwoBitCenteredIP, bits3, expected[2]);
        check_one(RaBitQFloatTwoBitCenteredIP, bits4, expected[3]);

        if (SimdStatus::SupportSSE()) {
            sse::RaBitQFloatTwoBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(sse::RaBitQFloatTwoBitCenteredIP, bits1, expected[0]);
            check_one(sse::RaBitQFloatTwoBitCenteredIP, bits2, expected[1]);
            check_one(sse::RaBitQFloatTwoBitCenteredIP, bits3, expected[2]);
            check_one(sse::RaBitQFloatTwoBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportNEON()) {
            neon::RaBitQFloatTwoBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(neon::RaBitQFloatTwoBitCenteredIP, bits1, expected[0]);
            check_one(neon::RaBitQFloatTwoBitCenteredIP, bits2, expected[1]);
            check_one(neon::RaBitQFloatTwoBitCenteredIP, bits3, expected[2]);
            check_one(neon::RaBitQFloatTwoBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportSVE()) {
            sve::RaBitQFloatTwoBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(sve::RaBitQFloatTwoBitCenteredIP, bits1, expected[0]);
            check_one(sve::RaBitQFloatTwoBitCenteredIP, bits2, expected[1]);
            check_one(sve::RaBitQFloatTwoBitCenteredIP, bits3, expected[2]);
            check_one(sve::RaBitQFloatTwoBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportAVX2()) {
            avx2::RaBitQFloatTwoBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(avx2::RaBitQFloatTwoBitCenteredIP, bits1, expected[0]);
            check_one(avx2::RaBitQFloatTwoBitCenteredIP, bits2, expected[1]);
            check_one(avx2::RaBitQFloatTwoBitCenteredIP, bits3, expected[2]);
            check_one(avx2::RaBitQFloatTwoBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportAVX512()) {
            avx512::RaBitQFloatTwoBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(avx512::RaBitQFloatTwoBitCenteredIP, bits1, expected[0]);
            check_one(avx512::RaBitQFloatTwoBitCenteredIP, bits2, expected[1]);
            check_one(avx512::RaBitQFloatTwoBitCenteredIP, bits3, expected[2]);
            check_one(avx512::RaBitQFloatTwoBitCenteredIP, bits4, expected[3]);
        }
    }
}

TEST_CASE("RaBitQ FP32 three-bit centered SIMD Batch4 Compute Codes", "[ut][simd]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 960};

    for (const auto dim : dims) {
        const uint64_t plane_bytes = (dim + 7) / 8;
        std::vector<float> query(dim);
        float query_sum = 0.0F;
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 29) - 14) * 0.03125F;
            query_sum += query[d];
        }

        std::vector<uint8_t> codes(std::max<uint64_t>(1, plane_bytes * 3 * 4));
        for (uint64_t i = 0; i < codes.size(); ++i) {
            codes[i] = static_cast<uint8_t>(43U * i + 5U);
        }

        const auto* bits1 = codes.data();
        const auto* bits2 = bits1 + plane_bytes * 3;
        const auto* bits3 = bits2 + plane_bytes * 3;
        const auto* bits4 = bits3 + plane_bytes * 3;

        float unsigned_ip[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        generic::RaBitQFloatThreeBitIPBatch4(
            query.data(), bits1, bits2, bits3, bits4, dim, 0, unsigned_ip);
        float expected[4] = {unsigned_ip[0] - 3.5F * query_sum,
                             unsigned_ip[1] - 3.5F * query_sum,
                             unsigned_ip[2] - 3.5F * query_sum,
                             unsigned_ip[3] - 3.5F * query_sum};

        auto check_result = [&expected](const float* result) {
            for (uint32_t i = 0; i < 4; ++i) {
                REQUIRE(std::abs(expected[i] - result[i]) < 1e-4F);
            }
        };
        auto check_one = [&](auto func, const uint8_t* bits, float expected_value) {
            REQUIRE(std::abs(expected_value - func(query.data(), bits, dim)) < 1e-4F);
        };

        float result[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        generic::RaBitQFloatThreeBitCenteredIPBatch4(
            query.data(), bits1, bits2, bits3, bits4, dim, result);
        check_result(result);
        check_one(generic::RaBitQFloatThreeBitCenteredIP, bits1, expected[0]);
        check_one(generic::RaBitQFloatThreeBitCenteredIP, bits2, expected[1]);
        check_one(generic::RaBitQFloatThreeBitCenteredIP, bits3, expected[2]);
        check_one(generic::RaBitQFloatThreeBitCenteredIP, bits4, expected[3]);

        RaBitQFloatThreeBitCenteredIPBatch4(query.data(), bits1, bits2, bits3, bits4, dim, result);
        check_result(result);
        check_one(RaBitQFloatThreeBitCenteredIP, bits1, expected[0]);
        check_one(RaBitQFloatThreeBitCenteredIP, bits2, expected[1]);
        check_one(RaBitQFloatThreeBitCenteredIP, bits3, expected[2]);
        check_one(RaBitQFloatThreeBitCenteredIP, bits4, expected[3]);

        if (SimdStatus::SupportSSE()) {
            sse::RaBitQFloatThreeBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(sse::RaBitQFloatThreeBitCenteredIP, bits1, expected[0]);
            check_one(sse::RaBitQFloatThreeBitCenteredIP, bits2, expected[1]);
            check_one(sse::RaBitQFloatThreeBitCenteredIP, bits3, expected[2]);
            check_one(sse::RaBitQFloatThreeBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportNEON()) {
            neon::RaBitQFloatThreeBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(neon::RaBitQFloatThreeBitCenteredIP, bits1, expected[0]);
            check_one(neon::RaBitQFloatThreeBitCenteredIP, bits2, expected[1]);
            check_one(neon::RaBitQFloatThreeBitCenteredIP, bits3, expected[2]);
            check_one(neon::RaBitQFloatThreeBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportSVE()) {
            sve::RaBitQFloatThreeBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(sve::RaBitQFloatThreeBitCenteredIP, bits1, expected[0]);
            check_one(sve::RaBitQFloatThreeBitCenteredIP, bits2, expected[1]);
            check_one(sve::RaBitQFloatThreeBitCenteredIP, bits3, expected[2]);
            check_one(sve::RaBitQFloatThreeBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportAVX2()) {
            avx2::RaBitQFloatThreeBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(avx2::RaBitQFloatThreeBitCenteredIP, bits1, expected[0]);
            check_one(avx2::RaBitQFloatThreeBitCenteredIP, bits2, expected[1]);
            check_one(avx2::RaBitQFloatThreeBitCenteredIP, bits3, expected[2]);
            check_one(avx2::RaBitQFloatThreeBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportAVX512()) {
            avx512::RaBitQFloatThreeBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(avx512::RaBitQFloatThreeBitCenteredIP, bits1, expected[0]);
            check_one(avx512::RaBitQFloatThreeBitCenteredIP, bits2, expected[1]);
            check_one(avx512::RaBitQFloatThreeBitCenteredIP, bits3, expected[2]);
            check_one(avx512::RaBitQFloatThreeBitCenteredIP, bits4, expected[3]);
        }
    }
}

TEST_CASE("RaBitQ AVX512 three-bit Batch4 covers all weights and unaligned tails",
          "[ut][simd][rabitq_three_bit_batch4]") {
    if (not SimdStatus::SupportAVX512()) {
        return;
    }
    const std::vector<uint64_t> dims = {
        0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 959, 960, 961, 1024, 1025};
    for (uint64_t dim : dims) {
        const uint64_t plane_bytes = (dim + 7) / 8;
        const uint64_t code_size = 3 * plane_bytes;
        std::vector<float> query(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 31) - 15) * 0.0625F;
        }
        for (uint64_t pattern = 0; pattern < 8; ++pattern) {
            std::vector<uint8_t> storage(4 * (code_size + 1) + 1, 0xFF);
            const uint8_t* codes[4];
            for (uint64_t lane = 0; lane < 4; ++lane) {
                auto* code = storage.data() + 1 + lane * (code_size + 1);
                codes[lane] = code;
                for (uint64_t d = 0; d < dim; ++d) {
                    const uint64_t value = (d + 3 * lane + pattern) & 7U;
                    const auto mask = static_cast<uint8_t>(1U << (d & 7));
                    for (uint64_t plane = 0; plane < 3; ++plane) {
                        auto& byte = code[plane * plane_bytes + (d >> 3)];
                        byte = static_cast<uint8_t>(
                            (byte & ~mask) | (((value >> (2 - plane)) & 1U) != 0U ? mask : 0U));
                    }
                }
            }
            float expected[4];
            generic::RaBitQFloatThreeBitCenteredIPBatch4(
                query.data(), codes[0], codes[1], codes[2], codes[3], dim, expected);
            float guarded[6] = {12345.0F, 0.0F, 0.0F, 0.0F, 0.0F, -12345.0F};
            avx512::RaBitQFloatThreeBitCenteredIPBatch4(
                query.data(), codes[0], codes[1], codes[2], codes[3], dim, guarded + 1);
            REQUIRE(guarded[0] == 12345.0F);
            REQUIRE(guarded[5] == -12345.0F);
            for (uint64_t lane = 0; lane < 4; ++lane) {
                REQUIRE(guarded[lane + 1] == expected[lane]);
            }
        }
    }
}

TEST_CASE("RaBitQ FP32 four-bit centered SIMD Batch4 Compute Codes", "[ut][simd]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 959, 960, 961};

    for (const auto dim : dims) {
        const uint64_t plane_bytes = (dim + 7) / 8;
        std::vector<float> query(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 29) - 14) * 0.03125F;
        }

        std::vector<uint8_t> codes(std::max<uint64_t>(1, plane_bytes * 4 * 4));
        for (uint64_t i = 0; i < codes.size(); ++i) {
            codes[i] = static_cast<uint8_t>(43U * i + 5U);
        }

        const auto* bits1 = codes.data();
        const auto* bits2 = bits1 + plane_bytes * 4;
        const auto* bits3 = bits2 + plane_bytes * 4;
        const auto* bits4 = bits3 + plane_bytes * 4;
        const uint8_t* all_bits[4] = {bits1, bits2, bits3, bits4};

        float expected[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        for (uint64_t d = 0; d < dim; ++d) {
            const uint64_t byte_idx = d >> 3;
            const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
            for (uint32_t i = 0; i < 4; ++i) {
                const uint8_t* plane0 = all_bits[i];
                const uint8_t* plane1 = all_bits[i] + plane_bytes;
                const uint8_t* plane2 = all_bits[i] + 2 * plane_bytes;
                const uint8_t* plane3 = all_bits[i] + 3 * plane_bytes;
                float weight = (plane0[byte_idx] & bit_mask) != 0U ? 4.0F : -4.0F;
                weight += (plane1[byte_idx] & bit_mask) != 0U ? 2.0F : -2.0F;
                weight += (plane2[byte_idx] & bit_mask) != 0U ? 1.0F : -1.0F;
                weight += (plane3[byte_idx] & bit_mask) != 0U ? 0.5F : -0.5F;
                expected[i] += query[d] * weight;
            }
        }

        auto check_result = [&expected](const float* result) {
            for (uint32_t i = 0; i < 4; ++i) {
                REQUIRE(std::abs(expected[i] - result[i]) < 1e-4F);
            }
        };
        auto check_one = [&](auto func, const uint8_t* bits, float expected_value) {
            REQUIRE(std::abs(expected_value - func(query.data(), bits, dim)) < 1e-4F);
        };

        float result[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        generic::RaBitQFloatFourBitCenteredIPBatch4(
            query.data(), bits1, bits2, bits3, bits4, dim, result);
        check_result(result);
        check_one(generic::RaBitQFloatFourBitCenteredIP, bits1, expected[0]);
        check_one(generic::RaBitQFloatFourBitCenteredIP, bits2, expected[1]);
        check_one(generic::RaBitQFloatFourBitCenteredIP, bits3, expected[2]);
        check_one(generic::RaBitQFloatFourBitCenteredIP, bits4, expected[3]);

        RaBitQFloatFourBitCenteredIPBatch4(query.data(), bits1, bits2, bits3, bits4, dim, result);
        check_result(result);
        check_one(RaBitQFloatFourBitCenteredIP, bits1, expected[0]);
        check_one(RaBitQFloatFourBitCenteredIP, bits2, expected[1]);
        check_one(RaBitQFloatFourBitCenteredIP, bits3, expected[2]);
        check_one(RaBitQFloatFourBitCenteredIP, bits4, expected[3]);

        if (SimdStatus::SupportSSE()) {
            sse::RaBitQFloatFourBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(sse::RaBitQFloatFourBitCenteredIP, bits1, expected[0]);
            check_one(sse::RaBitQFloatFourBitCenteredIP, bits2, expected[1]);
            check_one(sse::RaBitQFloatFourBitCenteredIP, bits3, expected[2]);
            check_one(sse::RaBitQFloatFourBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportNEON()) {
            neon::RaBitQFloatFourBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(neon::RaBitQFloatFourBitCenteredIP, bits1, expected[0]);
            check_one(neon::RaBitQFloatFourBitCenteredIP, bits2, expected[1]);
            check_one(neon::RaBitQFloatFourBitCenteredIP, bits3, expected[2]);
            check_one(neon::RaBitQFloatFourBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportSVE()) {
            sve::RaBitQFloatFourBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(sve::RaBitQFloatFourBitCenteredIP, bits1, expected[0]);
            check_one(sve::RaBitQFloatFourBitCenteredIP, bits2, expected[1]);
            check_one(sve::RaBitQFloatFourBitCenteredIP, bits3, expected[2]);
            check_one(sve::RaBitQFloatFourBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportAVX2()) {
            avx2::RaBitQFloatFourBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(avx2::RaBitQFloatFourBitCenteredIP, bits1, expected[0]);
            check_one(avx2::RaBitQFloatFourBitCenteredIP, bits2, expected[1]);
            check_one(avx2::RaBitQFloatFourBitCenteredIP, bits3, expected[2]);
            check_one(avx2::RaBitQFloatFourBitCenteredIP, bits4, expected[3]);
        }
        if (SimdStatus::SupportAVX512()) {
            avx512::RaBitQFloatFourBitCenteredIPBatch4(
                query.data(), bits1, bits2, bits3, bits4, dim, result);
            check_result(result);
            check_one(avx512::RaBitQFloatFourBitCenteredIP, bits1, expected[0]);
            check_one(avx512::RaBitQFloatFourBitCenteredIP, bits2, expected[1]);
            check_one(avx512::RaBitQFloatFourBitCenteredIP, bits3, expected[2]);
            check_one(avx512::RaBitQFloatFourBitCenteredIP, bits4, expected[3]);
        }
    }
}

TEST_CASE("RaBitQ FP32 multi-bit lookup SIMD Batch4 Compute Codes", "[ut][simd]") {
    constexpr float kLookupTolerance = 1e-3F;
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 960};

    for (const auto dim : dims) {
        const uint64_t plane_bytes = (dim + 7) / 8;
        std::vector<float> query(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 31) - 15) * 0.02625F;
        }

        for (uint32_t filter_bits : {2U, 3U}) {
            for (uint32_t reorder_bits : {0U, 1U, 5U}) {
                std::vector<uint8_t> codes(std::max<uint64_t>(1, plane_bytes * filter_bits * 4));
                for (uint64_t i = 0; i < codes.size(); ++i) {
                    codes[i] =
                        static_cast<uint8_t>(41U * i + 17U * reorder_bits + 7U * filter_bits);
                }

                const auto record_bytes = plane_bytes * filter_bits;
                const auto* bits1 = codes.data();
                const auto* bits2 = bits1 + record_bytes;
                const auto* bits3 = bits2 + record_bytes;
                const auto* bits4 = bits3 + record_bytes;

                auto compute_expected = [&](const uint8_t* bits) {
                    float result = 0.0F;
                    for (uint64_t d = 0; d < dim; ++d) {
                        const uint64_t byte_idx = d >> 3;
                        const uint8_t bit_mask = static_cast<uint8_t>(1U << (d & 7));
                        uint32_t code = 0;
                        for (uint32_t bit = 0; bit < filter_bits; ++bit) {
                            const auto* plane = bits + static_cast<uint64_t>(bit) * plane_bytes;
                            if ((plane[byte_idx] & bit_mask) != 0U) {
                                code += 1U << (reorder_bits + filter_bits - bit - 1);
                            }
                        }
                        result += query[d] * static_cast<float>(code);
                    }
                    return result;
                };

                float expected[4] = {compute_expected(bits1),
                                     compute_expected(bits2),
                                     compute_expected(bits3),
                                     compute_expected(bits4)};
                auto check_result = [&expected](const float* result) {
                    for (uint32_t i = 0; i < 4; ++i) {
                        REQUIRE(std::abs(expected[i] - result[i]) < kLookupTolerance);
                    }
                };

                std::vector<float> lookup(std::max<uint64_t>(1, plane_bytes * 256));
                generic::RaBitQFloatBuildByteIPLookupTable(query.data(), dim, lookup.data());
                auto check_one = [&](auto func, const uint8_t* bits, float expected_value) {
                    REQUIRE(std::abs(expected_value -
                                     func(lookup.data(), bits, dim, reorder_bits, filter_bits)) <
                            kLookupTolerance);
                };

                auto check_backend = [&](auto single, auto batch) {
                    float result[4] = {1.0F, 2.0F, 3.0F, 4.0F};
                    batch(lookup.data(),
                          bits1,
                          bits2,
                          bits3,
                          bits4,
                          dim,
                          reorder_bits,
                          filter_bits,
                          result);
                    check_result(result);
                    check_one(single, bits1, expected[0]);
                    check_one(single, bits2, expected[1]);
                    check_one(single, bits3, expected[2]);
                    check_one(single, bits4, expected[3]);
                };
                check_backend(generic::RaBitQFloatMultiBitIPByLookup,
                              generic::RaBitQFloatMultiBitIPBatch4ByLookup);
                check_backend(RaBitQFloatMultiBitIPByLookup, RaBitQFloatMultiBitIPBatch4ByLookup);
                if (SimdStatus::SupportSSE()) {
                    check_backend(sse::RaBitQFloatMultiBitIPByLookup,
                                  sse::RaBitQFloatMultiBitIPBatch4ByLookup);
                }
                if (SimdStatus::SupportNEON()) {
                    check_backend(neon::RaBitQFloatMultiBitIPByLookup,
                                  neon::RaBitQFloatMultiBitIPBatch4ByLookup);
                }
                if (SimdStatus::SupportSVE()) {
                    check_backend(sve::RaBitQFloatMultiBitIPByLookup,
                                  sve::RaBitQFloatMultiBitIPBatch4ByLookup);
                }
                if (SimdStatus::SupportAVX2()) {
                    check_backend(avx2::RaBitQFloatMultiBitIPByLookup,
                                  avx2::RaBitQFloatMultiBitIPBatch4ByLookup);
                }
                if (SimdStatus::SupportAVX512()) {
                    check_backend(avx512::RaBitQFloatMultiBitIPByLookup,
                                  avx512::RaBitQFloatMultiBitIPBatch4ByLookup);
                }
            }
        }
    }
}

TEST_CASE("RaBitQ FP32 split-code SIMD Compute Codes", "[ut][simd]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 960};

    for (auto dim : dims) {
        const auto plane_bytes = (dim + 7) / 8;
        std::vector<float> query(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 17) - 8) * 0.03125F;
        }

        for (uint32_t supplement_bits = 0; supplement_bits <= 7; ++supplement_bits) {
            std::vector<uint8_t> one_bit_code(plane_bytes);
            std::vector<uint8_t> supplement_code(
                std::max<uint64_t>(1, plane_bytes * supplement_bits));
            for (uint64_t i = 0; i < one_bit_code.size(); ++i) {
                one_bit_code[i] = static_cast<uint8_t>(37U * i + 11U * supplement_bits + 3U);
            }
            for (uint64_t i = 0; i < supplement_code.size(); ++i) {
                supplement_code[i] = static_cast<uint8_t>(53U * i + 7U * supplement_bits + 19U);
            }

            float expected = 0.0F;
            const uint32_t one_bit_weight = 1U << supplement_bits;
            for (uint64_t d = 0; d < dim; ++d) {
                const auto byte_idx = d >> 3;
                const auto bit_mask = static_cast<uint8_t>(1U << (d & 7));
                uint32_t code = (one_bit_code[byte_idx] & bit_mask) != 0 ? one_bit_weight : 0U;
                for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
                    const auto* plane = supplement_code.data() + uint64_t(bit) * plane_bytes;
                    if ((plane[byte_idx] & bit_mask) != 0) {
                        code += 1U << bit;
                    }
                }
                expected += query[d] * static_cast<float>(code);
            }

            const auto* supplement = supplement_bits == 0 ? nullptr : supplement_code.data();
            auto generic_result = generic::RaBitQFloatSplitCodeIP(
                query.data(), one_bit_code.data(), supplement, dim, supplement_bits);
            REQUIRE(std::abs(expected - generic_result) < 1e-4F);
            if (SimdStatus::SupportSSE()) {
                auto sse_result = sse::RaBitQFloatSplitCodeIP(
                    query.data(), one_bit_code.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - sse_result) < 1e-4F);
            }
            if (SimdStatus::SupportAVX()) {
                auto avx_result = avx::RaBitQFloatSplitCodeIP(
                    query.data(), one_bit_code.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - avx_result) < 1e-4F);
            }
            if (SimdStatus::SupportAVX2()) {
                auto avx2_result = avx2::RaBitQFloatSplitCodeIP(
                    query.data(), one_bit_code.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - avx2_result) < 1e-4F);
            }
            if (SimdStatus::SupportAVX512()) {
                auto avx512_result = avx512::RaBitQFloatSplitCodeIP(
                    query.data(), one_bit_code.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - avx512_result) < 1e-4F);
            }
            if (SimdStatus::SupportNEON()) {
                auto neon_result = neon::RaBitQFloatSplitCodeIP(
                    query.data(), one_bit_code.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - neon_result) < 1e-4F);
            }
            if (SimdStatus::SupportSVE()) {
                auto sve_result = sve::RaBitQFloatSplitCodeIP(
                    query.data(), one_bit_code.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - sve_result) < 1e-4F);
            }
        }
    }
}

TEST_CASE("MaxSim selects only matching SIMD registrations", "[ut][simd]") {
    using namespace maxsim_detail;
    REQUIRE(SelectMaxSim(generic::FP32ComputeIP) == nullptr);
    REQUIRE(SelectSplit(generic::RaBitQFloatThreeBitCenteredIP,
                        generic::RaBitQFloatSupplementCodeIP) == nullptr);
#if defined(ENABLE_AVX512)
    // Compare addresses only: the runner may not implement the compiled ISA.
    REQUIRE(SelectMaxSim(avx512::FP32ComputeIP) == avx512::MaxSim128);
    REQUIRE(SelectSplit(avx512::RaBitQFloatThreeBitCenteredIP,
                        avx512::RaBitQFloatSupplementCodeIP) == avx512::SplitIPQuery4);
    REQUIRE(SelectSplit(generic::RaBitQFloatThreeBitCenteredIP,
                        avx512::RaBitQFloatSupplementCodeIP) == nullptr);
    REQUIRE(SelectSplit(avx512::RaBitQFloatThreeBitCenteredIP,
                        generic::RaBitQFloatSupplementCodeIP) == nullptr);
#endif
}

TEST_CASE("MaxSim block dispatch handles document tails and leaves query tails", "[ut][simd]") {
    constexpr uint32_t dim = 128;
    std::array<float, 9 * dim> queries{};
    std::array<float, 7 * dim> docs{};
    for (uint32_t i = 0; i < 9; ++i) {
        queries[i * dim + i % 7] = static_cast<float>(i + 1);
    }
    for (uint32_t i = 0; i < 7; ++i) {
        docs[i * dim + i] = 0.5F;
    }
    float total = 2.0F;
    const auto run = [&](uint32_t rows, uint32_t count, uint32_t stride) {
        return ComputeMaxSimBlocks(queries.data(), rows, docs.data(), count, stride, total);
    };
    REQUIRE(run(3, 7, dim) == 0);
    REQUIRE(run(9, 3, dim) == 0);
    REQUIRE(run(9, 7, 64) == 0);
    REQUIRE(total == 2.0F);
    // Exercise the same tiling contract with a portable reference on every CPU.
    const auto reference =
        [](const float* q, uint32_t rows, const float* d, uint32_t count, float& sum) {
            for (uint32_t i = 0; i < rows; ++i) {
                float best = std::numeric_limits<float>::max();
                for (uint32_t j = 0; j < count; ++j) {
                    best = std::min(best,
                                    1.0F - generic::FP32ComputeIP(q + i * dim, d + j * dim, dim));
                }
                sum += best;
            }
        };
    float expected = total;
    REQUIRE(maxsim_detail::RunBlocks(reference, queries.data(), 9, docs.data(), 7, dim, expected) ==
            8);
    REQUIRE(expected == 2.0F + 8.0F - 0.5F * 36.0F);
    const auto processed = run(9, 7, dim);
    if (FP32ComputeIP == avx512::FP32ComputeIP && SimdStatus::SupportAVX512()) {
        REQUIRE(processed == 8);
        // All eight rows match one document, including matches in the three-document tail.
        REQUIRE(total == expected);
    } else {
        REQUIRE(processed == 0);
        REQUIRE(total == 2.0F);
    }
}

TEST_CASE("RaBitQ split query block matches independent scalar reductions", "[ut][simd]") {
    const auto block = GetSplitQueryBlock();
    if (!SimdStatus::SupportAVX512()) {
        REQUIRE(block == nullptr);
        return;
    }
    REQUIRE(block != nullptr);
    constexpr uint64_t dim = 128;
    std::array<float, 4 * dim> data{};
    std::array<const float*, 4> rows{};
    std::array<uint8_t, 3 * dim / 8> filter{};
    std::array<uint8_t, 5 * dim / 8> supplement{};
    std::mt19937 rng(42);
    for (auto& value : data) {
        value = static_cast<float>(static_cast<int>(rng() % 31) - 15) / 32.0F;
    }
    for (auto& byte : filter) {
        byte = static_cast<uint8_t>(rng());
    }
    for (auto& byte : supplement) {
        byte = static_cast<uint8_t>(rng());
    }
    for (uint64_t i = 0; i < rows.size(); ++i) {
        rows[i] = data.data() + i * dim;
    }
    std::array<float, 4> high{};
    std::array<float, 4> low{};
    block(rows.data(), filter.data(), supplement.data(), dim, high.data(), low.data());
    for (uint64_t i = 0; i < rows.size(); ++i) {
        CAPTURE(i);
        REQUIRE(high[i] == generic::RaBitQFloatThreeBitCenteredIP(rows[i], filter.data(), dim));
        REQUIRE(low[i] == generic::RaBitQFloatSupplementCodeIP(rows[i], supplement.data(), dim, 5));
    }
}

TEST_CASE("RaBitQ FP32 supplement-code SIMD Compute Codes", "[ut][simd]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 960};

    for (auto dim : dims) {
        const auto plane_bytes = (dim + 7) / 8;
        std::vector<float> query(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            query[d] = static_cast<float>(static_cast<int>(d % 19) - 9) * 0.03125F;
        }

        for (uint32_t supplement_bits = 0; supplement_bits <= 7; ++supplement_bits) {
            std::vector<uint8_t> supplement_code(
                std::max<uint64_t>(1, plane_bytes * supplement_bits));
            for (uint64_t i = 0; i < supplement_code.size(); ++i) {
                supplement_code[i] = static_cast<uint8_t>(59U * i + 3U * supplement_bits + 23U);
            }

            float expected = 0.0F;
            for (uint64_t d = 0; d < dim; ++d) {
                const auto byte_idx = d >> 3;
                const auto bit_mask = static_cast<uint8_t>(1U << (d & 7));
                uint32_t code = 0;
                for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
                    const auto* plane = supplement_code.data() + uint64_t(bit) * plane_bytes;
                    if ((plane[byte_idx] & bit_mask) != 0) {
                        code += 1U << bit;
                    }
                }
                expected += query[d] * static_cast<float>(code);
            }

            const auto* supplement = supplement_bits == 0 ? nullptr : supplement_code.data();
            // Standalone Lite shares this scalar kernel even without AVX512 support.
            const auto shared_scalar_result = simd::RaBitQFloatSupplementCodeIPScalarImpl(
                query.data(), supplement, dim, supplement_bits);
            REQUIRE(std::abs(expected - shared_scalar_result) < 1e-4F);

            auto generic_result = generic::RaBitQFloatSupplementCodeIP(
                query.data(), supplement, dim, supplement_bits);
            REQUIRE(std::abs(expected - generic_result) < 1e-4F);
            if (SimdStatus::SupportSSE()) {
                auto sse_result = sse::RaBitQFloatSupplementCodeIP(
                    query.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - sse_result) < 1e-4F);
            }
            if (SimdStatus::SupportAVX()) {
                auto avx_result = avx::RaBitQFloatSupplementCodeIP(
                    query.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - avx_result) < 1e-4F);
            }
            if (SimdStatus::SupportAVX2()) {
                auto avx2_result = avx2::RaBitQFloatSupplementCodeIP(
                    query.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - avx2_result) < 1e-4F);
                REQUIRE(std::abs(generic_result - avx2_result) < 1e-4F);
            }
            if (SimdStatus::SupportAVX512()) {
                auto avx512_result = avx512::RaBitQFloatSupplementCodeIP(
                    query.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - avx512_result) < 1e-4F);
            }
            if (SimdStatus::SupportNEON()) {
                auto neon_result = neon::RaBitQFloatSupplementCodeIP(
                    query.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - neon_result) < 1e-4F);
            }
            if (SimdStatus::SupportSVE()) {
                auto sve_result = sve::RaBitQFloatSupplementCodeIP(
                    query.data(), supplement, dim, supplement_bits);
                REQUIRE(std::abs(expected - sve_result) < 1e-4F);
            }
        }
    }
}

TEST_CASE("RaBitQ packed supplement layout and SIMD parity", "[ut][simd][rabitq]") {
    const std::vector<uint64_t> dims = {0, 1, 7, 8, 15, 16, 17, 63, 64, 65, 79, 80, 81, 960};
    for (const uint64_t dim : dims) {
        const uint64_t plane_bytes = (dim + 7U) / 8U;
        std::vector<uint8_t> scalar_codes(dim);
        std::vector<float> query(dim);
        for (uint64_t d = 0; d < dim; ++d) {
            scalar_codes[d] = static_cast<uint8_t>(37U * d + 19U);
            query[d] = static_cast<float>(static_cast<int64_t>(d % 31U) - 15) * 0.03125F;
        }

        for (const uint32_t supplement_bits : {5U, 6U, 7U}) {
            const uint32_t filter_bits = 8U - supplement_bits;
            const uint8_t supplement_mask = static_cast<uint8_t>((1U << supplement_bits) - 1U);
            const simd::RaBitQPackedSupplementLayout layout{dim, supplement_bits};
            REQUIRE(layout.PackedSize() == plane_bytes * supplement_bits);
            REQUIRE(layout.PackedSize() ==
                    layout.FullChunksSize() + layout.TailPlaneBytes() * supplement_bits);

            std::vector<uint8_t> expected_filter(plane_bytes * filter_bits, 0);
            std::vector<uint8_t> expected_supplement_planes(plane_bytes * supplement_bits, 0);
            float expected_ip = 0.0F;
            for (uint64_t d = 0; d < dim; ++d) {
                const uint8_t lane_mask = static_cast<uint8_t>(1U << (d % 8U));
                for (uint32_t bit = 0; bit < supplement_bits; ++bit) {
                    if ((scalar_codes[d] & (1U << bit)) != 0U) {
                        expected_supplement_planes[static_cast<uint64_t>(bit) * plane_bytes +
                                                   d / 8U] |= lane_mask;
                    }
                }
                for (uint32_t plane = 0; plane < filter_bits; ++plane) {
                    const uint32_t logical_bit = 7U - plane;
                    if ((scalar_codes[d] & (1U << logical_bit)) != 0U) {
                        expected_filter[static_cast<uint64_t>(plane) * plane_bytes + d / 8U] |=
                            lane_mask;
                    }
                }
                expected_ip += query[d] * static_cast<float>(scalar_codes[d] & supplement_mask);
            }

            std::vector<uint8_t> expected_packed(layout.PackedSize(), 0);
            generic::RaBitQPackSupplementPlanes(
                expected_supplement_planes.data(), expected_packed.data(), dim, supplement_bits);
            for (uint64_t chunk = 0; chunk < layout.FullChunkCount(); ++chunk) {
                const uint64_t code_begin = chunk * simd::RaBitQPackedSupplementLayout::CHUNK_DIM;
                const uint64_t packed_begin = chunk * layout.ChunkBytes();
                for (uint64_t lane = 0; lane < 16U; ++lane) {
                    if (supplement_bits == 5U) {
                        REQUIRE(expected_packed[packed_begin + lane] ==
                                static_cast<uint8_t>(
                                    (scalar_codes[code_begin + lane] & 0x0FU) |
                                    ((scalar_codes[code_begin + 16U + lane] & 0x0FU) << 4U)));
                        REQUIRE(expected_packed[packed_begin + 16U + lane] ==
                                static_cast<uint8_t>(
                                    (scalar_codes[code_begin + 32U + lane] & 0x0FU) |
                                    ((scalar_codes[code_begin + 48U + lane] & 0x0FU) << 4U)));
                    } else {
                        const uint8_t last = scalar_codes[code_begin + 48U + lane];
                        REQUIRE(expected_packed[packed_begin + lane] ==
                                static_cast<uint8_t>((scalar_codes[code_begin + lane] & 0x3FU) |
                                                     ((last & 0x03U) << 6U)));
                        REQUIRE(
                            expected_packed[packed_begin + 16U + lane] ==
                            static_cast<uint8_t>((scalar_codes[code_begin + 16U + lane] & 0x3FU) |
                                                 (((last >> 2U) & 0x03U) << 6U)));
                        REQUIRE(
                            expected_packed[packed_begin + 32U + lane] ==
                            static_cast<uint8_t>((scalar_codes[code_begin + 32U + lane] & 0x3FU) |
                                                 (((last >> 4U) & 0x03U) << 6U)));
                    }
                }
                if (supplement_bits == 5U or supplement_bits == 7U) {
                    const uint64_t top_plane_offset = supplement_bits == 5U ? 32U : 48U;
                    for (uint64_t lane = 0; lane < simd::RaBitQPackedSupplementLayout::CHUNK_DIM;
                         ++lane) {
                        const uint8_t actual =
                            (expected_packed[packed_begin + top_plane_offset + lane / 8U] >>
                             (lane % 8U)) &
                            1U;
                        REQUIRE(actual ==
                                ((scalar_codes[code_begin + lane] >> (supplement_bits - 1U)) & 1U));
                    }
                }
            }
            std::vector<uint8_t> unpacked_planes(expected_supplement_planes.size(), 0xA5);
            generic::RaBitQUnpackSupplementPlanes(
                expected_packed.data(), unpacked_planes.data(), dim, supplement_bits);
            REQUIRE(unpacked_planes == expected_supplement_planes);

            auto check_pack = [&](auto pack) {
                std::vector<uint8_t> filter(expected_filter.size(), 0xA5);
                std::vector<uint8_t> packed(layout.PackedSize(), 0xA5);
                pack(scalar_codes.data(), filter.data(), packed.data(), dim, 8, filter_bits);
                REQUIRE(filter == expected_filter);
                REQUIRE(packed == expected_packed);
            };
            check_pack(generic::RaBitQPackScalarToSplitCode);
            check_pack(RaBitQPackScalarToSplitCode);
#if defined(ENABLE_SSE)
            if (SimdStatus::SupportSSE()) {
                check_pack(sse::RaBitQPackScalarToSplitCode);
            }
#endif
#if defined(ENABLE_NEON)
            if (SimdStatus::SupportNEON()) {
                check_pack(neon::RaBitQPackScalarToSplitCode);
            }
#endif
#if defined(ENABLE_SVE)
            if (SimdStatus::SupportSVE()) {
                check_pack(sve::RaBitQPackScalarToSplitCode);
            }
#endif
            if (SimdStatus::SupportAVX2()) {
                check_pack(avx2::RaBitQPackScalarToSplitCode);
            }
            if (SimdStatus::SupportAVX512()) {
                check_pack(avx512::RaBitQPackScalarToSplitCode);
            }

            auto check_ip = [&](auto compute) {
                const float actual =
                    compute(query.data(), expected_packed.data(), dim, supplement_bits);
                REQUIRE(std::abs(actual - expected_ip) <= 1e-4F);
            };
            check_ip(generic::RaBitQFloatPackedSupplementCodeIP);
            check_ip(RaBitQFloatPackedSupplementCodeIP);
#if defined(ENABLE_SSE)
            if (SimdStatus::SupportSSE()) {
                check_ip(sse::RaBitQFloatPackedSupplementCodeIP);
            }
#endif
#if defined(ENABLE_NEON)
            if (SimdStatus::SupportNEON()) {
                check_ip(neon::RaBitQFloatPackedSupplementCodeIP);
            }
#endif
#if defined(ENABLE_SVE)
            if (SimdStatus::SupportSVE()) {
                check_ip(sve::RaBitQFloatPackedSupplementCodeIP);
            }
#endif
            if (SimdStatus::SupportAVX2()) {
                check_ip(avx2::RaBitQFloatPackedSupplementCodeIP);
            }
            if (SimdStatus::SupportAVX512()) {
                check_ip(avx512::RaBitQFloatPackedSupplementCodeIP);
            }
        }
    }
}

TEST_CASE("RaBitQ HNSW 7-bit ExData SIMD", "[ut][simd]") {
    constexpr uint64_t dim = 960;
    std::vector<float> query(dim);
    std::vector<uint8_t> codes(dim);
    std::vector<uint8_t> packed(dim * 7 / 8, 0);
    float expected = 0.0F;
    for (uint64_t d = 0; d < dim; ++d) {
        query[d] = static_cast<float>(static_cast<int>(d % 31) - 15) / 31.0F;
        codes[d] = static_cast<uint8_t>((d * 73U + 19U) & 127U);
        expected += query[d] * static_cast<float>(codes[d]);
    }
    auto* output = packed.data();
    for (uint64_t block = 0; block < dim; block += 64) {
        const auto* input = codes.data() + block;
        for (uint64_t lane = 0; lane < 16; ++lane) {
            output[lane] =
                static_cast<uint8_t>((input[lane] & 0x3FU) | ((input[48 + lane] & 0x03U) << 6U));
            output[16 + lane] = static_cast<uint8_t>((input[16 + lane] & 0x3FU) |
                                                     ((input[48 + lane] & 0x0CU) << 4U));
            output[32 + lane] = static_cast<uint8_t>((input[32 + lane] & 0x3FU) |
                                                     ((input[48 + lane] & 0x30U) << 2U));
        }
        uint64_t top_bits = 0;
        constexpr uint64_t k_top_mask = 0x0101010101010101ULL;
        for (uint64_t lane = 0; lane < 64; lane += 8) {
            uint64_t source = 0;
            std::memcpy(&source, input + lane, sizeof(source));
            top_bits |= ((source >> 6U) & k_top_mask) << (lane / 8U);
        }
        std::memcpy(output + 48, &top_bits, sizeof(top_bits));
        output += 56;
    }

    REQUIRE(std::abs(expected - generic::RaBitQFloatExCode7IP(query.data(), packed.data(), dim)) <
            1e-3F);
    REQUIRE(std::abs(expected - RaBitQFloatExCode7IP(query.data(), packed.data(), dim)) < 1e-3F);
#if defined(ENABLE_SSE)
    if (SimdStatus::SupportSSE()) {
        REQUIRE(std::abs(expected - sse::RaBitQFloatExCode7IP(query.data(), packed.data(), dim)) <
                1e-3F);
    }
#endif
#if defined(ENABLE_NEON)
    if (SimdStatus::SupportNEON()) {
        REQUIRE(std::abs(expected - neon::RaBitQFloatExCode7IP(query.data(), packed.data(), dim)) <
                1e-3F);
    }
#endif
#if defined(ENABLE_SVE)
    if (SimdStatus::SupportSVE()) {
        REQUIRE(std::abs(expected - sve::RaBitQFloatExCode7IP(query.data(), packed.data(), dim)) <
                1e-3F);
    }
#endif
    if (SimdStatus::SupportAVX2()) {
        REQUIRE(std::abs(expected - avx2::RaBitQFloatExCode7IP(query.data(), packed.data(), dim)) <
                1e-3F);
    }
}

#define BENCHMARK_SIMD_COMPUTE(Simd, Comp)                                                      \
    BENCHMARK_ADVANCED(#Simd #Comp) {                                                           \
        for (int i = 0; i < count; ++i) {                                                       \
            Simd::Comp(                                                                         \
                queries.data() + i * dim, bases.data() + i * code_size, dim, 1.0f / sqrt(dim)); \
        }                                                                                       \
        return;                                                                                 \
    }

TEST_CASE("RaBitQ HNSW ExData reconstruction SIMD", "[ut][simd]") {
    constexpr uint64_t dim = 960;
    constexpr float residual_scale = 0.037F;
    constexpr float full_center = 127.5F;
    std::vector<float> centroid(dim);
    std::vector<uint8_t> codes(dim);
    std::vector<uint8_t> filter(dim / 8, 0);
    std::vector<uint8_t> packed(dim * 7 / 8, 0);
    for (uint64_t d = 0; d < dim; ++d) {
        centroid[d] = static_cast<float>(static_cast<int>(d % 23) - 11) / 23.0F;
        codes[d] = static_cast<uint8_t>((d * 73U + 19U) & 127U);
        if (((d * 29U + 7U) & 3U) == 0U) {
            filter[d / 8] |= static_cast<uint8_t>(1U << (d % 8));
            codes[d] = static_cast<uint8_t>(codes[d] | 128U);
        }
    }
    auto* output = packed.data();
    for (uint64_t block = 0; block < dim; block += 64) {
        const auto* input = codes.data() + block;
        for (uint64_t lane = 0; lane < 16; ++lane) {
            output[lane] =
                static_cast<uint8_t>((input[lane] & 0x3FU) | ((input[48 + lane] & 0x03U) << 6U));
            output[16 + lane] = static_cast<uint8_t>((input[16 + lane] & 0x3FU) |
                                                     ((input[48 + lane] & 0x0CU) << 4U));
            output[32 + lane] = static_cast<uint8_t>((input[32 + lane] & 0x3FU) |
                                                     ((input[48 + lane] & 0x30U) << 2U));
        }
        uint64_t top_bits = 0;
        constexpr uint64_t k_top_mask = 0x0101010101010101ULL;
        for (uint64_t lane = 0; lane < 64; lane += 8) {
            uint64_t source = 0;
            std::memcpy(&source, input + lane, sizeof(source));
            top_bits |= ((source >> 6U) & k_top_mask) << (lane / 8U);
        }
        std::memcpy(output + 48, &top_bits, sizeof(top_bits));
        output += 56;
    }

    std::vector<float> expected(dim);
    for (uint64_t d = 0; d < dim; ++d) {
        expected[d] = centroid[d] + residual_scale * (static_cast<float>(codes[d]) - full_center);
    }

    std::vector<float> result(dim, 0.0F);
    REQUIRE(generic::RaBitQExCode7ToVector(filter.data(),
                                           packed.data(),
                                           centroid.data(),
                                           residual_scale,
                                           full_center,
                                           dim,
                                           result.data()));
    for (uint64_t d = 0; d < dim; ++d) {
        REQUIRE(std::abs(expected[d] - result[d]) < 1e-4F);
    }
    if (SimdStatus::SupportAVX2()) {
        std::fill(result.begin(), result.end(), 0.0F);
        REQUIRE(avx2::RaBitQExCode7ToVector(filter.data(),
                                            packed.data(),
                                            centroid.data(),
                                            residual_scale,
                                            full_center,
                                            dim,
                                            result.data()));
        for (uint64_t d = 0; d < dim; ++d) {
            REQUIRE(std::abs(expected[d] - result[d]) < 1e-4F);
        }
    }

    std::fill(result.begin(), result.end(), 0.0F);
    REQUIRE(RaBitQExCode7ToVector(filter.data(),
                                  packed.data(),
                                  centroid.data(),
                                  residual_scale,
                                  full_center,
                                  dim,
                                  result.data()));
    for (uint64_t d = 0; d < dim; ++d) {
        REQUIRE(std::abs(expected[d] - result[d]) < 1e-4F);
    }

    auto check_backend = [&](auto compute_bytes, auto compute_vector) {
        std::vector<uint8_t> bytes(dim, 0xa5);
        uint64_t sum = 0;
        uint64_t squares = 0;
        REQUIRE(compute_bytes(filter.data(), packed.data(), dim, bytes.data(), &sum, &squares));
        REQUIRE(bytes == codes);
        uint64_t expected_sum = 0;
        uint64_t expected_squares = 0;
        for (const uint8_t code : codes) {
            expected_sum += code;
            expected_squares += static_cast<uint64_t>(code) * code;
        }
        REQUIRE(sum == expected_sum);
        REQUIRE(squares == expected_squares);
        REQUIRE(compute_bytes(filter.data(), packed.data(), dim, bytes.data(), &sum, nullptr));
        REQUIRE(sum == expected_sum);
        REQUIRE_FALSE(
            compute_bytes(filter.data(), packed.data(), dim - 1, bytes.data(), &sum, nullptr));
        REQUIRE(compute_vector(filter.data(),
                               packed.data(),
                               centroid.data(),
                               residual_scale,
                               full_center,
                               dim,
                               result.data()));
        for (uint64_t d = 0; d < dim; ++d) {
            REQUIRE(std::abs(result[d] - expected[d]) < 1e-4F);
        }
        REQUIRE_FALSE(compute_vector(filter.data(),
                                     packed.data(),
                                     centroid.data(),
                                     residual_scale,
                                     full_center,
                                     dim - 1,
                                     result.data()));
    };
#if defined(ENABLE_SSE)
    if (SimdStatus::SupportSSE()) {
        check_backend(sse::RaBitQExCode7ToBytes, sse::RaBitQExCode7ToVector);
    }
#endif
#if defined(ENABLE_NEON)
    if (SimdStatus::SupportNEON()) {
        check_backend(neon::RaBitQExCode7ToBytes, neon::RaBitQExCode7ToVector);
    }
#endif
#if defined(ENABLE_SVE)
    if (SimdStatus::SupportSVE()) {
        check_backend(sve::RaBitQExCode7ToBytes, sve::RaBitQExCode7ToVector);
    }
#endif
    check_backend(RaBitQExCode7ToBytes, RaBitQExCode7ToVector);

    // The byte-output twin used by the code-domain pairwise inner product is bit exact.
    for (int which = 0; which < 2; ++which) {
        if (which == 1 and not SimdStatus::SupportAVX2()) {
            // avx2:: only contains AVX2 instructions when the build enables them; call it only
            // when the running CPU actually has them.
            continue;
        }
        std::vector<uint8_t> bytes(dim, 0);
        uint64_t code_sum = 0;
        uint64_t code_sq_sum = 0;
        const bool ok =
            which == 0
                ? generic::RaBitQExCode7ToBytes(
                      filter.data(), packed.data(), dim, bytes.data(), &code_sum, &code_sq_sum)
                : avx2::RaBitQExCode7ToBytes(
                      filter.data(), packed.data(), dim, bytes.data(), &code_sum, &code_sq_sum);
        REQUIRE(ok);
        uint64_t expected_sum = 0;
        uint64_t expected_sq_sum = 0;
        for (uint64_t d = 0; d < dim; ++d) {
            REQUIRE(bytes[d] == codes[d]);
            expected_sum += codes[d];
            expected_sq_sum += static_cast<uint64_t>(codes[d]) * codes[d];
        }
        REQUIRE(code_sum == expected_sum);
        REQUIRE(code_sq_sum == expected_sq_sum);
    }

    // A malformed request is rejected rather than silently reconstructed.
    REQUIRE_FALSE(generic::RaBitQExCode7ToVector(filter.data(),
                                                 packed.data(),
                                                 centroid.data(),
                                                 residual_scale,
                                                 full_center,
                                                 dim - 1,
                                                 result.data()));
    if (SimdStatus::SupportAVX2()) {
        REQUIRE_FALSE(avx2::RaBitQExCode7ToVector(filter.data(),
                                                  packed.data(),
                                                  centroid.data(),
                                                  residual_scale,
                                                  full_center,
                                                  0,
                                                  result.data()));
    }
}

TEST_CASE("RaBitQ FP32-BQ SIMD Compute Benchmark", "[ut][simd][!benchmark]") {
    int64_t count = 100;
    int64_t dim = 256;

    uint32_t code_size = (dim + 7) / 8;
    std::vector<float> queries;
    std::vector<uint8_t> bases;
    std::tie(queries, bases) = fixtures::GenerateBinaryVectorsAndCodes(count, dim);

    BENCHMARK_SIMD_COMPUTE(generic, RaBitQFloatBinaryIP);
    if (SimdStatus::SupportSSE()) {
        BENCHMARK_SIMD_COMPUTE(sse, RaBitQFloatBinaryIP);
    }
    if (SimdStatus::SupportAVX()) {
        BENCHMARK_SIMD_COMPUTE(avx, RaBitQFloatBinaryIP);
    }
    if (SimdStatus::SupportAVX2()) {
        BENCHMARK_SIMD_COMPUTE(avx2, RaBitQFloatBinaryIP);
    }
    if (SimdStatus::SupportAVX512()) {
        BENCHMARK_SIMD_COMPUTE(avx512, RaBitQFloatBinaryIP);
    }
    if (SimdStatus::SupportNEON()) {
        BENCHMARK_SIMD_COMPUTE(neon, RaBitQFloatBinaryIP);
    }
    if (SimdStatus::SupportSVE()) {
        BENCHMARK_SIMD_COMPUTE(sve, RaBitQFloatBinaryIP);
    }
}

TEST_CASE("SIMD test for rescale", "[ut][simd]") {
    auto dims = fixtures::get_common_used_dims();
    int64_t count = 100;

    for (const auto& dim : dims) {
        std::vector<float> gt = fixtures::GenerateVectors<float>(count, dim);

        std::vector<float> avx512_datas(gt.size());
        avx512_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx2_datas(gt.size());
        avx2_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx_datas(gt.size());
        avx_datas.assign(gt.begin(), gt.end());
        std::vector<float> sse_datas(gt.size());
        sse_datas.assign(gt.begin(), gt.end());

        std::vector<float> neon_datas(gt.size());
        neon_datas.assign(gt.begin(), gt.end());
        std::vector<float> sve_datas(gt.size());
        sve_datas.assign(gt.begin(), gt.end());

        for (int i = 0; i < count; i++) {
            auto* gt_data = gt.data() + i * dim;
            auto* avx512_data = avx512_datas.data() + i * dim;
            auto* avx2_data = avx2_datas.data() + i * dim;
            auto* avx_data = avx_datas.data() + i * dim;
            auto* sse_data = sse_datas.data() + i * dim;
            auto* neon_data = neon_datas.data() + i * dim;
            auto* sve_data = sve_datas.data() + i * dim;

            const float delta = 1e-5;
            generic::VecRescale(gt_data, dim, 0.5);

            if (SimdStatus::SupportAVX512()) {
                avx512::VecRescale(avx512_data, dim, 0.5);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx512_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportAVX2()) {
                avx2::VecRescale(avx2_data, dim, 0.5);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx2_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportAVX()) {
                avx::VecRescale(avx_data, dim, 0.5);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportSSE()) {
                sse::VecRescale(sse_data, dim, 0.5);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - sse_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportNEON()) {
                neon::VecRescale(neon_data, dim, 0.5);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - neon_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportSVE()) {
                sve::VecRescale(sve_data, dim, 0.5);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - sve_data[j]) < delta);
                }
            }
        }
    }
}

TEST_CASE("SIMD test for kacs_walk", "[ut][simd]") {
    auto dims = fixtures::get_common_used_dims();
    int64_t count = 100;

    for (const auto& dim : dims) {
        std::vector<float> gt = fixtures::GenerateVectors<float>(count, dim);

        std::vector<float> avx512_datas(gt.size());
        avx512_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx2_datas(gt.size());
        avx2_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx_datas(gt.size());
        avx_datas.assign(gt.begin(), gt.end());
        std::vector<float> sse_datas(gt.size());
        sse_datas.assign(gt.begin(), gt.end());

        std::vector<float> neon_datas(gt.size());
        neon_datas.assign(gt.begin(), gt.end());
        std::vector<float> sve_datas(gt.size());
        sve_datas.assign(gt.begin(), gt.end());

        const float delta = 1e-5;
        for (int i = 0; i < count; i++) {
            auto* gt_data = gt.data() + i * dim;
            generic::KacsWalk(gt_data, dim);

            if (SimdStatus::SupportAVX512()) {
                auto* avx512_data = avx512_datas.data() + i * dim;
                avx512::KacsWalk(avx512_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx512_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportAVX2()) {
                auto* avx2_data = avx2_datas.data() + i * dim;
                avx2::KacsWalk(avx2_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx2_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportAVX()) {
                auto* avx_data = avx_datas.data() + i * dim;
                avx::KacsWalk(avx_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportSSE()) {
                auto* sse_data = sse_datas.data() + i * dim;
                sse::KacsWalk(sse_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - sse_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportNEON()) {
                auto* neon_data = neon_datas.data() + i * dim;
                neon::KacsWalk(neon_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - neon_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportSVE()) {
                auto* sve_data = sve_datas.data() + i * dim;
                sve::KacsWalk(sve_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - sve_data[j]) < delta);
                }
            }
        }
    }
}

TEST_CASE("SIMD test for rotate", "[ut][simd]") {
    auto dims = fixtures::get_common_used_dims();
    int64_t count = 100;

    for (const auto& dim : dims) {
        std::vector<float> gt = fixtures::GenerateVectors<float>(count, dim);

        std::vector<float> avx512_datas(gt.size());
        avx512_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx2_datas(gt.size());
        avx2_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx_datas(gt.size());
        avx_datas.assign(gt.begin(), gt.end());
        std::vector<float> sse_datas(gt.size());
        sse_datas.assign(gt.begin(), gt.end());

        std::vector<float> neon_datas(gt.size());
        neon_datas.assign(gt.begin(), gt.end());
        std::vector<float> sve_datas(gt.size());
        sve_datas.assign(gt.begin(), gt.end());

        const float delta = 1e-5;
        for (int i = 0; i < count; i++) {
            auto* gt_data = gt.data() + i * dim;
            uint64_t tmp_dim = dim;
            uint64_t ret = 0;
            while (tmp_dim > 1) {
                ret++;
                tmp_dim >>= 1;
            }
            uint64_t trunc_dim = 1 << ret;
            int start = dim - trunc_dim;
            generic::FHTRotate(gt_data, trunc_dim);
            generic::FHTRotate(gt_data + start, trunc_dim);

            if (SimdStatus::SupportAVX512()) {
                auto* avx512_data = avx512_datas.data() + i * dim;
                avx512::FHTRotate(avx512_data, trunc_dim);
                avx512::FHTRotate(avx512_data + start, trunc_dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx512_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportAVX2()) {
                auto* avx2_data = avx2_datas.data() + i * dim;
                avx2::FHTRotate(avx2_data, trunc_dim);
                avx2::FHTRotate(avx2_data + start, trunc_dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx2_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportAVX()) {
                auto* avx_data = avx_datas.data() + i * dim;
                avx::FHTRotate(avx_data, trunc_dim);
                avx::FHTRotate(avx_data + start, trunc_dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportSSE()) {
                auto* sse_data = sse_datas.data() + i * dim;
                sse::FHTRotate(sse_data, trunc_dim);
                sse::FHTRotate(sse_data + start, trunc_dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - sse_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportNEON()) {
                auto* neon_data = neon_datas.data() + i * dim;
                neon::FHTRotate(neon_data, trunc_dim);
                neon::FHTRotate(neon_data + start, trunc_dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - neon_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportSVE()) {
                auto* sve_data = sve_datas.data() + i * dim;
                sve::FHTRotate(sve_data, trunc_dim);
                sve::FHTRotate(sve_data + start, trunc_dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - sve_data[j]) < delta);
                }
            }
        }
    }
}

TEST_CASE("SIMD test for flip_sign", "[ut][simd]") {
    auto dims = fixtures::get_common_used_dims();
    int64_t count = 100;

    for (const auto& dim : dims) {
        uint32_t flip_size = (dim + 7) / 8;
        std::vector<float> gt = fixtures::GenerateVectors<float>(count, dim);
        std::vector<uint8_t> flips = fixtures::GenerateVectors<uint8_t>(count, flip_size);

        std::vector<float> sse_datas(gt.size());
        sse_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx_datas(gt.size());
        avx_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx2_datas(gt.size());
        avx2_datas.assign(gt.begin(), gt.end());
        std::vector<float> avx512_datas(gt.size());
        avx512_datas.assign(gt.begin(), gt.end());
        std::vector<float> neon_datas(gt.size());
        neon_datas.assign(gt.begin(), gt.end());
        std::vector<float> sve_datas(gt.size());
        sve_datas.assign(gt.begin(), gt.end());

        const float delta = 1e-5;
        for (int i = 0; i < count; i++) {
            auto* gt_data = gt.data() + i * dim;
            auto* flip = flips.data() + i * flip_size;

            generic::FlipSign(flip, gt_data, dim);

            if (SimdStatus::SupportAVX512()) {
                auto* avx512_data = avx512_datas.data() + i * dim;
                avx512::FlipSign(flip, avx512_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - avx512_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportNEON()) {
                auto* neon_data = neon_datas.data() + i * dim;
                neon::FlipSign(flip, neon_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - neon_data[j]) < delta);
                }
            }
            if (SimdStatus::SupportSVE()) {
                auto* sve_data = sve_datas.data() + i * dim;
                sve::FlipSign(flip, sve_data, dim);
                for (int j = 0; j < dim; j++) {
                    REQUIRE(std::abs(gt_data[j] - sve_data[j]) < delta);
                }
            }
        }
    }
}

#define BENCHMARK_SIMD_FLIP_SIGN(Simd, Func)                                       \
    BENCHMARK_ADVANCED(#Simd #Func) {                                              \
        for (int i = 0; i < count; ++i) {                                          \
            Simd::Func(flips.data() + i * flip_size, datas.data() + i * dim, dim); \
        }                                                                          \
        return;                                                                    \
    }

TEST_CASE("SIMD FlipSign Benchmark", "[ut][simd][!benchmark]") {
    int64_t count = 100;
    int64_t dim = 256;
    uint32_t flip_size = (dim + 7) / 8;

    std::vector<float> datas = fixtures::GenerateVectors<float>(count, dim);
    std::vector<uint8_t> flips = fixtures::GenerateVectors<uint8_t>(count, flip_size);

    BENCHMARK_SIMD_FLIP_SIGN(generic, FlipSign);
    if (SimdStatus::SupportAVX512()) {
        BENCHMARK_SIMD_FLIP_SIGN(avx512, FlipSign);
    }
    if (SimdStatus::SupportNEON()) {
        BENCHMARK_SIMD_FLIP_SIGN(neon, FlipSign);
    }
    if (SimdStatus::SupportSVE()) {
        BENCHMARK_SIMD_FLIP_SIGN(sve, FlipSign);
    }
}

TEST_CASE("SIMD FlipSign Correctness with Patterns", "[ut][simd]") {
    struct TestCase {
        std::vector<uint8_t> flip_pattern;
        std::string description;
    };

    std::vector<TestCase> test_cases = {{{0xFF, 0xFF, 0xFF, 0xFF}, "All bits set - flip all signs"},
                                        {{0x00, 0x00, 0x00, 0x00}, "No bits set - no flips"},
                                        {{0xAA, 0xAA, 0xAA, 0xAA}, "Alternating pattern 10101010"},
                                        {{0x55, 0x55, 0x55, 0x55}, "Alternating pattern 01010101"},
                                        {{0x0F, 0x0F, 0x0F, 0x0F}, "Lower nibble set"},
                                        {{0xF0, 0xF0, 0xF0, 0xF0}, "Upper nibble set"}};

    int64_t dim = 32;
    const float delta = 1e-6;

    for (const auto& test : test_cases) {
        SECTION(test.description) {
            std::vector<float> original_data(dim);
            for (int i = 0; i < dim; i++) {
                original_data[i] = static_cast<float>(i + 1);
            }

            std::vector<float> gt_data(original_data);
            std::vector<float> sse_data(original_data);
            std::vector<float> avx_data(original_data);
            std::vector<float> avx2_data(original_data);
            std::vector<float> avx512_data(original_data);
            std::vector<float> neon_data(original_data);
            std::vector<float> sve_data(original_data);

            generic::FlipSign(test.flip_pattern.data(), gt_data.data(), dim);

            auto check_x86 = [&](bool supported, FlipSignType fn, std::vector<float>& data) {
                if (supported) {
                    fn(test.flip_pattern.data(), data.data(), dim);
                    REQUIRE(data == gt_data);
                }
            };
            check_x86(SimdStatus::SupportSSE(), sse::FlipSign, sse_data);
            check_x86(SimdStatus::SupportAVX(), avx::FlipSign, avx_data);
            check_x86(SimdStatus::SupportAVX2(), avx2::FlipSign, avx2_data);

            if (SimdStatus::SupportAVX512()) {
                avx512::FlipSign(test.flip_pattern.data(), avx512_data.data(), dim);
                for (int i = 0; i < dim; i++) {
                    REQUIRE(std::abs(gt_data[i] - avx512_data[i]) < delta);
                }
            }
            if (SimdStatus::SupportNEON()) {
                neon::FlipSign(test.flip_pattern.data(), neon_data.data(), dim);
                for (int i = 0; i < dim; i++) {
                    REQUIRE(std::abs(gt_data[i] - neon_data[i]) < delta);
                }
            }
            if (SimdStatus::SupportSVE()) {
                sve::FlipSign(test.flip_pattern.data(), sve_data.data(), dim);
                for (int i = 0; i < dim; i++) {
                    REQUIRE(std::abs(gt_data[i] - sve_data[i]) < delta);
                }
            }

            if (test.flip_pattern[0] == 0xFF) {
                for (int i = 0; i < dim; i++) {
                    REQUIRE(gt_data[i] == -original_data[i]);
                }
            } else if (test.flip_pattern[0] == 0x00) {
                for (int i = 0; i < dim; i++) {
                    REQUIRE(gt_data[i] == original_data[i]);
                }
            }
        }
    }
}

TEST_CASE("RaBitQ scalar code to split planes SIMD", "[ut][simd][rabitq]") {
    const std::vector<uint64_t> test_dims = {1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 128, 960};
    for (const uint64_t dim : test_dims) {
        const uint64_t plane_bytes = (dim + 7) / 8;
        for (uint32_t total_bits = 2; total_bits <= 8; ++total_bits) {
            const uint8_t code_mask = static_cast<uint8_t>((1U << total_bits) - 1U);
            std::vector<uint8_t> scalar_codes(dim);
            for (uint64_t d = 0; d < dim; ++d) {
                scalar_codes[d] = static_cast<uint8_t>((d * 37 + total_bits * 13) & code_mask);
            }
            for (uint32_t filter_bits = 1; filter_bits <= total_bits; ++filter_bits) {
                const uint32_t supplement_bits = total_bits - filter_bits;
                std::vector<uint8_t> expected_filter(plane_bytes * filter_bits, 0);
                std::vector<uint8_t> expected_supplement(plane_bytes * supplement_bits, 0);
                for (uint64_t d = 0; d < dim; ++d) {
                    const uint64_t byte_index = d / 8;
                    const uint8_t lane_mask = static_cast<uint8_t>(1U << (d % 8));
                    for (uint32_t bit = 0; bit < total_bits; ++bit) {
                        if ((scalar_codes[d] & (1U << bit)) == 0U) {
                            continue;
                        }
                        if (bit < supplement_bits) {
                            expected_supplement[static_cast<uint64_t>(bit) * plane_bytes +
                                                byte_index] |= lane_mask;
                        } else {
                            const uint32_t filter_plane = total_bits - 1 - bit;
                            expected_filter[static_cast<uint64_t>(filter_plane) * plane_bytes +
                                            byte_index] |= lane_mask;
                        }
                    }
                }

                auto check = [&](auto pack) {
                    std::vector<uint8_t> filter(expected_filter.size(), 0xA5);
                    std::vector<uint8_t> supplement(expected_supplement.size(), 0xA5);
                    pack(scalar_codes.data(),
                         filter.data(),
                         supplement.data(),
                         dim,
                         total_bits,
                         filter_bits);
                    REQUIRE(filter == expected_filter);
                    REQUIRE(supplement == expected_supplement);
                };

                check(generic::RaBitQPackScalarToSplitPlanes);
                check(RaBitQPackScalarToSplitPlanes);
#if defined(ENABLE_SSE)
                if (SimdStatus::SupportSSE()) {
                    check(sse::RaBitQPackScalarToSplitPlanes);
                }
#endif
                if (SimdStatus::SupportAVX2()) {
                    check(avx2::RaBitQPackScalarToSplitPlanes);
                }
                if (SimdStatus::SupportAVX512()) {
                    check(avx512::RaBitQPackScalarToSplitPlanes);
                }
                if (SimdStatus::SupportNEON()) {
                    check(neon::RaBitQPackScalarToSplitPlanes);
                }
                if (SimdStatus::SupportSVE()) {
                    check(sve::RaBitQPackScalarToSplitPlanes);
                }
            }
        }
    }
}

TEST_CASE("Fused 3+5 full IP batches preserve all code bits and tails",
          "[ut][simd][rabitq_fused_full_batch]") {
    // Five records exercise the scalar fallback beyond the four specialized lanes.
    constexpr uint32_t kFallbackCount = 5;
    std::mt19937 random(45261);
    std::uniform_real_distribution<float> values(-0.05F, 0.05F);
    for (const uint64_t dim :
         {1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 959, 960, 961, 1024}) {
        for (const uint64_t offset : {0, 1, 5}) {
            const uint64_t plane_bytes = (dim + 7) / 8;
            std::vector<float> query(dim + offset);
            double query_sum = 0.0;
            for (uint64_t d = 0; d < dim; ++d) {
                query[d + offset] = values(random);
                query_sum += query[d + offset];
            }
            std::array<std::vector<uint8_t>, kFallbackCount> filters;
            std::array<std::vector<uint8_t>, kFallbackCount> supplements;
            const uint8_t* filter_codes[kFallbackCount]{};
            const uint8_t* supplement_codes[kFallbackCount]{};
            double expected[kFallbackCount]{};
            double absolute_sum[kFallbackCount]{};
            for (uint32_t i = 0; i < kFallbackCount; ++i) {
                filters[i].resize(3 * plane_bytes + offset);
                supplements[i].resize(5 * plane_bytes + offset);
                for (auto& byte : filters[i]) {
                    byte = static_cast<uint8_t>(random());
                }
                for (auto& byte : supplements[i]) {
                    byte = static_cast<uint8_t>(random());
                }
                filter_codes[i] = filters[i].data() + offset;
                supplement_codes[i] = supplements[i].data() + offset;
                for (uint64_t d = 0; d < dim; ++d) {
                    uint32_t code = 0;
                    for (uint32_t bit = 0; bit < 3; ++bit) {
                        code |= ((filter_codes[i][bit * plane_bytes + d / 8] >> (d % 8)) & 1U)
                                << (7 - bit);
                    }
                    for (uint32_t bit = 0; bit < 5; ++bit) {
                        code |= ((supplement_codes[i][bit * plane_bytes + d / 8] >> (d % 8)) & 1U)
                                << bit;
                    }
                    const double product = static_cast<double>(query[d + offset]) *
                                           (static_cast<double>(code) - 127.5);
                    expected[i] += product;
                    absolute_sum[i] += std::abs(product);
                }
            }
            for (uint32_t count = 0; count <= kFallbackCount; ++count) {
                CAPTURE(dim, offset, count);
                const auto check = [&](RaBitQFloatThreePlusFiveBitBatch4Type kernel) {
                    std::array<float, kFallbackCount + 1> actual;
                    actual.fill(-777.0F);
                    kernel(query.data() + offset,
                           filter_codes,
                           supplement_codes,
                           dim,
                           count,
                           static_cast<float>(query_sum),
                           actual.data());
                    for (uint32_t i = 0; i < count; ++i) {
                        CHECK(std::abs(actual[i] - expected[i]) <= 1e-5 + 3e-6 * absolute_sum[i]);
                    }
                    for (uint32_t i = count; i < actual.size(); ++i) {
                        CHECK(actual[i] == -777);
                    }
                };
                check(generic::RaBitQFloatThreePlusFiveBitIPBatch4);
                if (count < kFallbackCount) {
                    check(RaBitQFloatThreePlusFiveBitIPBatch4);
                }
                if (SimdStatus::SupportAVX512()) {
                    check(avx512::RaBitQFloatThreePlusFiveBitIPBatch4);
                }
            }
        }
    }
}

TEST_CASE("FHT register blocks preserve butterfly results", "[ut][simd][fused_fht_register]") {
    for (const uint64_t dim : {16, 32, 64, 128, 256, 512, 1024, 2048, 4096}) {
        for (const uint64_t offset : {0, 1, 3}) {
            CAPTURE(dim, offset);
            std::vector<float> expected(dim + offset);
            for (uint64_t i = 0; i < dim; ++i) {
                expected[i + offset] = std::sin(static_cast<float>(i) * 0.019F);
            }
            auto actual = expected;
            generic::FHTRotate(expected.data() + offset, dim);
            FHTRotate(actual.data() + offset, dim);
            for (uint64_t i = 0; i < dim; ++i) {
                CHECK(actual[i + offset] == expected[i + offset]);
            }
        }
    }
}

TEST_CASE("FlipSign handles its final full AVX-512 block", "[ut][simd][fused_fht_register]") {
    for (const uint64_t dim : {63, 64, 65, 128, 960}) {
        std::vector<float> expected(dim);
        std::vector<float> actual(dim);
        std::vector<uint8_t> signs((dim + 7) / 8, 0xA5);
        for (uint64_t d = 0; d < dim; ++d) {
            expected[d] = static_cast<float>(d) - 31.0F;
        }
        actual = expected;
        generic::FlipSign(signs.data(), expected.data(), dim);
        FlipSign(signs.data(), actual.data(), dim);
        CHECK(std::memcmp(actual.data(), expected.data(), dim * sizeof(float)) == 0);
    }
}

TEST_CASE("MCI split Batch4 decodes plane orders and short unaligned tails",
          "[ut][simd][mci_fused_refinement]") {
    const uint32_t bits = GENERATE(3U, 5U);
    // Five records exercise the scalar fallback beyond the four specialized lanes.
    constexpr uint32_t kFallbackCount = 5;
    std::mt19937 random(11423);
    for (uint64_t dim : {1, 7, 8, 15, 16, 17, 63, 64, 65, 959, 960, 961, 1024}) {
        for (uint64_t offset : {0, 1, 3}) {
            std::vector<float> query(dim + offset);
            std::array<std::vector<uint8_t>, kFallbackCount> storage;
            const uint8_t* codes[kFallbackCount];
            double expected[kFallbackCount]{};
            double magnitudes[kFallbackCount]{};
            for (uint64_t d = 0; d < dim; ++d) {
                query[d + offset] =
                    static_cast<float>(static_cast<int32_t>(random() % 2001) - 1000) / 1000;
            }
            const uint64_t stride = (dim + 7) / 8;
            for (uint32_t i = 0; i < kFallbackCount; ++i) {
                storage[i].resize(bits * stride + offset);
                for (auto& byte : storage[i]) {
                    byte = static_cast<uint8_t>(random());
                }
                codes[i] = storage[i].data() + offset;
                for (uint64_t d = 0; d < dim; ++d) {
                    uint32_t code = 0;
                    for (uint32_t b = 0; b < bits; ++b) {
                        code |= ((codes[i][b * stride + d / 8] >> (d % 8)) & 1U)
                                << (bits == 3 ? bits - 1 - b : b);
                    }
                    const double term =
                        static_cast<double>(query[d + offset]) * (code - 0.5 * ((1U << bits) - 1));
                    expected[i] += term;
                    magnitudes[i] += std::abs(term);
                }
            }
            for (uint32_t count = 0; count <= kFallbackCount; ++count) {
                CAPTURE(dim, offset, count);
                const auto check = [&](RaBitQRefineBatch4 kernel) {
                    std::array<float, kFallbackCount + 1> actual;
                    actual.fill(-777.0F);
                    double sum = 0;
                    for (uint64_t d = 0; d < dim; ++d) {
                        sum += query[d + offset];
                    }
                    kernel(query.data() + offset,
                           codes,
                           dim,
                           count,
                           static_cast<float>(sum),
                           actual.data());
                    for (uint32_t i = 0; i < count; ++i) {
                        CHECK(std::abs(actual[i] - expected[i]) <= 1e-5 + 3e-6 * magnitudes[i]);
                    }
                    for (uint32_t i = count; i < actual.size(); ++i) {
                        CHECK(actual[i] == -777);
                    }
                };
                check(bits == 3 ? generic::rabitq_three_bit_centered_batch4
                                : generic::rabitq_five_bit_centered_batch4);
                if (count < kFallbackCount) {
                    check(bits == 3 ? rabitq_three_bit_centered_batch4
                                    : rabitq_five_bit_centered_batch4);
                }
                if (SimdStatus::SupportAVX512()) {
                    check(bits == 3 ? avx512::rabitq_three_bit_centered_batch4
                                    : avx512::rabitq_five_bit_centered_batch4);
                }
            }
        }
    }
}

TEST_CASE("RaBitQ unpacks eight bit planes into exact bytes and their sum",
          "[ut][simd][scalar_unpack]") {
    const auto unpack = vsag::RaBitQUnpackEightBitPlanes;
    if (unpack == nullptr) {
        SKIP("No eight-plane unpack kernel for this architecture");
    }
    const uint64_t dim = GENERATE(64U, 128U, 192U);
    const auto stride = dim / 8 + 1;
    std::vector<uint8_t> packed(8 * stride, 0);
    std::vector<uint8_t> expected(dim);
    uint64_t sum = 0;
    for (uint64_t i = 0; i < dim; ++i) {
        expected[i] = static_cast<uint8_t>((73U * i + 255U) % 256U);
        sum += expected[i];
        for (uint32_t bit = 0; bit < 8; ++bit) {
            packed[bit * stride + 1 + i / 8] |= ((expected[i] >> bit) & 1U) << (i % 8);
        }
    }
    std::array<const uint8_t*, 8> planes{};
    for (size_t bit = 0; bit < planes.size(); ++bit) {
        planes[bit] = packed.data() + bit * stride + 1;
    }
    std::vector<uint8_t> output(dim + 2, 0xA5);
    REQUIRE(unpack(planes.data(), dim, output.data() + 1) == sum);
    REQUIRE(std::equal(expected.begin(), expected.end(), output.begin() + 1));
    REQUIRE(output.front() == 0xA5);
    REQUIRE(output.back() == 0xA5);
}
