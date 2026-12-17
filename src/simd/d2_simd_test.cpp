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
    std::array<uint16_t, dim * nav> packed{};
    std::array<float, dim> centered{};
    std::array<int8_t, dim> residual{};
    std::array<uint16_t, 3> scales{0x3800, 0x3400, 0x3000};
    std::array<uint8_t, nav> code{};
    std::array<int8_t, nav> query{};
    int expected_dot = 0;
    for (int i = 0; i < dim; ++i) {
        centered[i] = i % 7 - 3;
        residual[i] = i % 11 - 5;
    }
    for (int i = 0; i < nav; ++i) {
        packed[(i / 64) * 64 * dim + i * 64 + i % 64] = 0x3c00;  // identity projection
        code[i] = 255 - i;
        query[i] = i - 90;
        expected_dot += code[i] * query[i];
    }
    for (const auto* kernel : {&scalar, &chosen}) {
        std::array<float, nav> projected{};
        kernel->project(packed.data(), centered.data(), projected.data(), dim, nav);
        for (int i = 0; i < nav; ++i) REQUIRE(projected[i] == centered[i]);
        REQUIRE(kernel->dot(code.data(), query.data(), nav) == expected_dot);
        float expected = 0;
        for (int i = 0; i < dim; ++i) expected += centered[i] * residual[i] / (2 << (i / 64));
        for (int i = 0; i < nav; ++i) expected += centered[i] * (code[i] - 128) * 0.25F;
        REQUIRE(kernel->rerank(residual.data(),
                               scales.data(),
                               centered.data(),
                               code.data(),
                               projected.data(),
                               0.25F,
                               dim,
                               nav) == expected);
    }
}
