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

#include "balanced_kmeans.h"

#include <limits>

#include "unittest.h"

TEST_CASE("Balanced k-means respects capacities even on identical rows", "[ut][balanced_kmeans]") {
    constexpr uint64_t count = 37;
    const std::vector<float> data(count * 3, 1.0F);
    for (uint32_t k = 1; k <= count; ++k) {
        CAPTURE(k);
        const auto labels = vsag::balanced_kmeans(data.data(), count, 3, k, 4);
        REQUIRE(labels.size() == count);
        REQUIRE(labels == vsag::balanced_kmeans(data.data(), count, 3, k, 4));
        std::vector<uint64_t> sizes(k);
        for (const auto label : labels) {
            REQUIRE(label < k);
            ++sizes[label];
        }
        for (uint32_t i = 0; i < k; ++i) {
            REQUIRE(sizes[i] == count / k + (i < count % k ? 1 : 0));
        }
    }
}

TEST_CASE("Balanced k-means separates interleaved far-apart clusters", "[ut][balanced_kmeans]") {
    constexpr float large = std::numeric_limits<float>::max();
    const std::vector<float> data = {0, large, -large, -large, 0, large, large, 0, -large};
    const auto labels = vsag::balanced_kmeans(data.data(), data.size(), 1, 3, 4);
    for (uint64_t i = 0; i < data.size(); ++i) {
        for (uint64_t j = 0; j < i; ++j) {
            REQUIRE((labels[i] == labels[j]) == (data[i] == data[j]));
        }
    }
}

TEST_CASE("Balanced k-means refines its initial assignment", "[ut][balanced_kmeans]") {
    const std::vector<float> data = {-10, 3, 5, 1, 3, -10, 5, 4, -4, 5, 8, 3, -10, -6, 6, 7};
    const auto initial = vsag::balanced_kmeans(data.data(), 8, 2, 2, 1);
    const auto refined = vsag::balanced_kmeans(data.data(), 8, 2, 2, 8);
    REQUIRE(initial != refined);
    // The four points in the upper right form a tight cluster after refinement.
    for (uint64_t i = 0; i < refined.size(); ++i) {
        REQUIRE((refined[i] == refined[1]) == (i % 2 == 1));
    }
}
