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

#include <array>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "rabitq_simd.h"
#include "unittest.h"

namespace vsag {
namespace {

TEST_CASE("RaBitQ transposed batch of 32 matches individual binary dot products",
          "[ut][simd][rabitq][batch32]") {
    const auto kernel = RaBitQFloatBinaryIPBatch32 != nullptr ? RaBitQFloatBinaryIPBatch32
                                                              : generic::RaBitQFloatBinaryIPBatch32;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> sample(-1.0F, 1.0F);
    for (uint64_t dim : {8, 16, 24, 64, 72, 256, 960, 1024, 1536}) {
        CAPTURE(dim);
        const uint64_t bytes = dim / 8;
        const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
        std::vector<float> query(dim + 1);
        for (auto& value : query) {
            value = sample(rng);
        }
        // Build lane-major codes first. Include both constant signs as well as random codes.
        std::vector<uint8_t> codes(32 * bytes);
        std::vector<uint8_t> block(1 + 32 * bytes);
        for (uint64_t lane = 0; lane < 32; ++lane) {
            for (uint64_t b = 0; b < bytes; ++b) {
                const auto byte = lane == 0 ? 0 : lane == 1 ? 0xff : static_cast<uint8_t>(rng());
                codes[lane * bytes + b] = byte;
                block[1 + 32 * b + lane] = byte;
            }
        }
        // None of the entry points requires vector alignment.
        std::array<float, 34> results{};
        results.fill(-1234.0F);
        kernel(query.data() + 1, block.data() + 1, dim, scale, results.data() + 1);
        std::array<float, 32> reference{};
        generic::RaBitQFloatBinaryIPBatch32(
            query.data() + 1, block.data() + 1, dim, scale, reference.data());
        CHECK(std::memcmp(reference.data(), results.data() + 1, sizeof(reference)) == 0);
        CHECK(results.front() == -1234.0F);
        CHECK(results.back() == -1234.0F);
        for (uint64_t lane = 0; lane < 32; ++lane) {
            CAPTURE(lane);
            const auto expected = generic::RaBitQFloatBinaryIP(
                query.data() + 1, codes.data() + lane * bytes, dim, scale);
            CHECK(std::abs(results[1 + lane] - expected) < 1.0e-4F);
        }
    }
}

}  // namespace
}  // namespace vsag
