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

#include <array>
#include <catch2/catch_test_macros.hpp>

#include "simd_status.h"

TEST_CASE("D2Graph runtime dispatch agrees with scalar kernels", "[ut][simd][d2graph]") {
    const auto& chosen = vsag::d2::GetKernels();
    const auto& scalar = vsag::d2::ScalarKernels();
#ifdef ENABLE_PIPNN_AVX512_VNNI
    REQUIRE((&chosen != &scalar) == vsag::SimdStatus::SupportAVX512VNNI());
#else
    REQUIRE(&chosen == &scalar);
#endif
    constexpr int dim = 192;
    constexpr int nav = 128;
    std::array<uint8_t, dim * nav> packed{};
    packed.fill(128);
    std::array<float, nav> steps{};
    steps.fill(1);
    int offset = 0;
    std::array<int8_t, dim> centered{};
    std::array<uint8_t, nav> code{};
    std::array<int8_t, nav> query{};
    int expected_dot = 0;
    for (int i = 0; i < dim; ++i) {
        centered[i] = i % 7 - 3;
        offset += 128 * centered[i];
    }
    for (int i = 0; i < nav; ++i) {
        packed[(i / 64) * 64 * dim + (i / 4) * 256 + (i % 64) * 4 + i % 4] =
            129;  // identity projection
        code[i] = 255 - i;
        query[i] = i - 90;
        expected_dot += code[i] * query[i];
    }
    for (const auto* kernel : {&scalar, &chosen}) {
        std::array<float, nav> projected{};
        kernel->project(
            packed.data(), centered.data(), steps.data(), 1, offset, projected.data(), dim, nav);
        for (int i = 0; i < nav; ++i) REQUIRE(projected[i] == centered[i]);
        int expected = 0;
        for (int i = 0; i < 64; i++)
            expected += (code[i] & 15) * query[i] + (code[i] >> 4) * query[i + 64];
        REQUIRE(kernel->dot4(code.data(), query.data(), 64) == expected);
        REQUIRE(kernel->dot(code.data(), query.data(), nav) == expected_dot);
    }
}

TEST_CASE("D2Graph kernels handle unaligned multiblock codes", "[ut][simd][d2graph]") {
    constexpr int dim = 64;
    constexpr int nav = 256;
    std::array<uint8_t, dim * nav + 1> matrix{};
    std::array<int8_t, dim + 1> input{};
    std::array<float, nav> steps{};
    std::array<float, nav> reference{};
    std::array<int8_t, nav + 1> query{};
    std::array<uint8_t, nav + 1> code{};
    int offset = 0;
    for (int j = 0; j < dim; ++j) {
        input[j + 1] = (j * 37) % 255 - 127;
        offset += 128 * input[j + 1];
    }
    int dot = 0;
    int dot4 = 0;
    for (int i = 0; i < nav; ++i) {
        int sum = 0;
        for (int j = 0; j < dim; ++j) {
            const int weight = (i * 13 + j * 7) % 255 - 127;
            matrix[1 + (i / 64) * 64 * dim + (j / 4) * 256 + (i % 64) * 4 + j % 4] = weight + 128;
            sum += weight * input[j + 1];
        }
        steps[i] = (i % 11 + 1) * 0.125F;
        reference[i] = sum * (0.5F * steps[i]);
        query[i + 1] = (i * 19) % 255 - 127;
        code[i + 1] = (i * 23) % 256;
        dot += code[i + 1] * query[i + 1];
    }
    for (int i = 0; i < nav; ++i) {
        const int byte = code[1 + (i / 128) * 64 + i % 64];
        dot4 += ((i % 128 < 64) ? (byte & 15) : (byte >> 4)) * query[i + 1];
    }
    for (const auto* kernel : {&vsag::d2::ScalarKernels(), &vsag::d2::GetKernels()}) {
        std::array<float, nav> projected{};
        kernel->project(matrix.data() + 1,
                        input.data() + 1,
                        steps.data(),
                        0.5F,
                        offset,
                        projected.data(),
                        dim,
                        nav);
        REQUIRE(projected == reference);
        REQUIRE(kernel->dot(code.data() + 1, query.data() + 1, nav) == dot);
        REQUIRE(kernel->dot4(code.data() + 1, query.data() + 1, nav / 2) == dot4);
    }
}
