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

#include "balanced_kmeans_partition.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "vsag/utils.h"
#include "vsag_exception.h"

namespace vsag {

TEST_CASE("Balanced KMeans gives odd partition counts exact quotas", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t count = 23;
    constexpr uint64_t dim = 2;
    constexpr uint64_t k = 5;
    constexpr uint64_t seed = 0x123456789ULL;
    std::array<float, count * dim> data{};
    for (uint64_t i = 0; i < count; ++i) {
        data[i * dim] = static_cast<float>((i * 17) % count);
        data[i * dim + 1] = static_cast<float>(i % 3);
    }

    auto labels = balanced_kmeans_partition(data.data(), count, dim, k, seed, allocator.get());
    REQUIRE(labels.size() == count);
    std::array<uint64_t, k> sizes{};
    for (const auto label : labels) {
        REQUIRE(label >= 0);
        REQUIRE(static_cast<uint64_t>(label) < k);
        ++sizes[static_cast<uint64_t>(label)];
    }
    CHECK(sizes == std::array<uint64_t, k>{5, 5, 5, 4, 4});
    CHECK(labels == balanced_kmeans_partition(data.data(), count, dim, k, seed, allocator.get()));
}

TEST_CASE("Balanced KMeans handles tied distances and trivial counts", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const std::array<float, 7> data = {2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F, 2.0F};
    auto run = [&](uint64_t k) {
        return balanced_kmeans_partition(data.data(), data.size(), 1, k, 0, allocator.get());
    };

    auto labels = run(3);
    REQUIRE(labels.size() == data.size());
    CHECK(std::equal(labels.begin(), labels.end(), std::array{0, 0, 0, 1, 1, 2, 2}.begin()));
    labels = run(1);
    CHECK(labels == Vector<int32_t>(data.size(), 0, allocator.get()));
    labels = run(data.size());
    REQUIRE(labels.size() == data.size());
    CHECK(std::equal(labels.begin(), labels.end(), std::array{0, 1, 2, 3, 4, 5, 6}.begin()));
}

TEST_CASE("Balanced KMeans keeps nearby rows together", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const std::array<float, 6> data = {-12.0F, 11.0F, -11.0F, 12.0F, -10.0F, 13.0F};
    auto labels = balanced_kmeans_partition(data.data(), data.size(), 1, 2, 42, allocator.get());
    REQUIRE(labels.size() == data.size());
    CHECK(labels[0] != labels[1]);
    CHECK(labels[0] == labels[2]);
    CHECK(labels[0] == labels[4]);
    CHECK(labels[1] == labels[3]);
    CHECK(labels[1] == labels[5]);
}

TEST_CASE("Balanced KMeans rejects invalid input", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const float data = 0.0F;
    const uint64_t unsupported = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1;
    CHECK_THROWS_AS(balanced_kmeans_partition(nullptr, 1, 1, 1, 0, allocator.get()), VsagException);
    CHECK_THROWS_AS(balanced_kmeans_partition(&data, 1, 1, 1, 0, nullptr), VsagException);
    CHECK_THROWS_AS(balanced_kmeans_partition(&data, 0, 1, 1, 0, allocator.get()), VsagException);
    CHECK_THROWS_AS(balanced_kmeans_partition(&data, 1, 0, 1, 0, allocator.get()), VsagException);
    CHECK_THROWS_AS(balanced_kmeans_partition(&data, 1, 1, 0, 0, allocator.get()), VsagException);
    CHECK_THROWS_AS(balanced_kmeans_partition(&data, 1, 1, 2, 0, allocator.get()), VsagException);
    CHECK_THROWS_AS(balanced_kmeans_partition(&data, unsupported, 1, 1, 0, allocator.get()),
                    VsagException);
    CHECK_THROWS_AS(balanced_kmeans_partition(&data, 1, unsupported, 1, 0, allocator.get()),
                    VsagException);

    for (const float value : {std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::max()}) {
        const std::array<float, 3> rows = {0.0F, value, 1.0F};
        CHECK_THROWS_AS(
            balanced_kmeans_partition(rows.data(), rows.size(), 1, 2, 0, allocator.get()),
            VsagException);
    }
}

TEST_CASE("Balanced KMeans public API returns bounded buckets of row IDs", "[ut][BalancedKMeans]") {
    const std::array<float, 7> rows = {0.0F, 10.0F, 1.0F, 20.0F, 2.0F, 11.0F, 21.0F};
    BalancedKMeansPartitionParams params;
    params.bucket_size = 3;
    params.seed = 42;
    const auto result = balanced_kmeans_partition(1, rows.size(), rows.data(), params);
    REQUIRE(result.has_value());
    REQUIRE(result->size() == 3);

    std::array<uint64_t, 3> sizes{};
    std::vector<int64_t> ids;
    for (uint64_t i = 0; i < result->size(); ++i) {
        sizes[i] = (*result)[i].size();
        ids.insert(ids.end(), (*result)[i].begin(), (*result)[i].end());
    }
    std::sort(sizes.begin(), sizes.end());
    std::sort(ids.begin(), ids.end());
    CHECK(sizes == std::array<uint64_t, 3>{2, 2, 3});
    CHECK(ids == std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6});

    params.bucket_size = std::numeric_limits<uint64_t>::max();
    const auto single = balanced_kmeans_partition(1, rows.size(), rows.data(), params);
    REQUIRE(single.has_value());
    REQUIRE(single->size() == 1);
    CHECK(single->front() == ids);
}

TEST_CASE("Balanced KMeans public API handles empty and invalid input", "[ut][BalancedKMeans]") {
    const float invalid_row = std::numeric_limits<float>::quiet_NaN();
    BalancedKMeansPartitionParams params;

    const auto empty = balanced_kmeans_partition(2, 0, nullptr, params);
    REQUIRE(empty.has_value());
    CHECK(empty->empty());

    const auto zero_dim = balanced_kmeans_partition(0, 0, nullptr, params);
    REQUIRE_FALSE(zero_dim.has_value());
    CHECK(zero_dim.error().type == ErrorType::INVALID_ARGUMENT);

    const auto null_data = balanced_kmeans_partition(1, 1, nullptr, params);
    REQUIRE_FALSE(null_data.has_value());
    CHECK(null_data.error().type == ErrorType::INVALID_ARGUMENT);

    const auto nonfinite = balanced_kmeans_partition(1, 1, &invalid_row, params);
    REQUIRE_FALSE(nonfinite.has_value());
    CHECK(nonfinite.error().type == ErrorType::INVALID_ARGUMENT);

    params.bucket_size = 0;
    const auto zero_capacity = balanced_kmeans_partition(1, 0, nullptr, params);
    REQUIRE_FALSE(zero_capacity.has_value());
    CHECK(zero_capacity.error().type == ErrorType::INVALID_ARGUMENT);
}

}  // namespace vsag
