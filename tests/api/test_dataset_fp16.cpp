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

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "json_types.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "vsag/vsag.h"

namespace vsag {

TEST_CASE("FP16 Dataset API Test", "[ut][dataset][fp16]") {
    int64_t dim = 128;
    int64_t count = 100;

    std::vector<uint16_t> data(dim * count, 0x3C00);
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
    }

    auto dataset = Dataset::Make();
    dataset->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float16Vectors(data.data())
        ->Owner(false);

    REQUIRE(dataset->GetNumElements() == count);
    REQUIRE(dataset->GetDim() == dim);
    REQUIRE(dataset->GetFloat16Vectors() != nullptr);
    REQUIRE(dataset->GetFloat16Vectors()[0] == 0x3C00);
}

}  // namespace vsag
