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

#include <vsag/vsag.h>

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>

int
main() try {
    vsag::init();

    constexpr uint64_t dim = 2;
    constexpr uint64_t count = 7;
    constexpr uint64_t value_count = count * dim;
    const std::array<float, value_count> vectors = {
        0.0F, 0.0F, 10.0F, 0.0F, 1.0F, 0.0F, 20.0F, 1.0F, 2.0F, 0.0F, 11.0F, 1.0F, 21.0F, 0.0F};

    vsag::BalancedKMeansPartitionParams params;
    params.bucket_size = 3;
    params.seed = 42;

    const auto result = vsag::balanced_kmeans_partition(dim, count, vectors.data(), params);
    if (not result.has_value()) {
        std::cerr << "balanced_kmeans_partition failed: " << result.error().message << '\n';
        return 1;
    }

    const auto& buckets = result.value();
    std::cout << "number of buckets: " << buckets.size() << '\n';
    for (uint64_t i = 0; i < buckets.size(); ++i) {
        std::cout << "bucket " << i << " (" << buckets[i].size() << " rows):";
        for (const auto row : buckets[i]) {
            std::cout << ' ' << row;
        }
        std::cout << '\n';
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "example failed: " << e.what() << '\n';
    return 1;
}
