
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
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <iostream>
#include <string>

#include "vsag/utils.h"
#include "vsag/vsag.h"

using namespace vsag;

TEST_CASE("Test Utils: l2_and_filtering()", "[ft][utils]") {
    constexpr int64_t dim = 4;
    constexpr int64_t nb = 10;
    std::array<float, nb * dim> base{};
    for (int64_t i = 0; i < nb; ++i) {
        for (int64_t d = 0; d < dim; ++d) {
            base[i * dim + d] = i;
        }
    }

    constexpr std::array<float, dim> query{5, 5, 5, 5};
    constexpr float kSquaredRadius = 20.0F;
    auto res = l2_and_filtering(dim, nb, base.data(), query.data(), kSquaredRadius);
    REQUIRE(res != nullptr);
    CHECK(res->Count() == 5);
    CHECK_FALSE(res->Test(0));
    CHECK_FALSE(res->Test(1));
    CHECK_FALSE(res->Test(2));
    CHECK(res->Test(3));
    CHECK(res->Test(4));
    CHECK(res->Test(5));
    CHECK(res->Test(6));
    CHECK(res->Test(7));
    CHECK_FALSE(res->Test(8));
    CHECK_FALSE(res->Test(9));
}

TEST_CASE("Test Version", "[ft][version]") {
    const auto version = vsag::version();
    CHECK_FALSE(version.empty());
    std::cout << "version: " << version << std::endl;
}
