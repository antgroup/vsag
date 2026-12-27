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

#include "balanced_e_means.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/nearest_centroid_assign.h"
#include "vsag/utils.h"
#include "vsag_exception.h"

namespace vsag {

TEST_CASE("Centroid bias changes assignment costs without changing centroids",
          "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto pool = SafeThreadPool::FactoryDefaultThreadPool();
    const float centers[] = {0, 4};
    const float queries[] = {0, 1, 4};
    const float bias[] = {6, -6};
    std::array<int32_t, 3> labels{};
    auto assign = [&](const float* costs) {
        return NearestCentroidAssign(
            centers, 2, queries, 3, 1, pool, allocator.get(), labels.data(), costs);
    };
    CHECK(assign(bias) == 1.0);
    CHECK(labels == std::array<int32_t, 3>{0, 1, 1});
    CHECK(assign(nullptr) == 1.0 / 3.0);
    CHECK(labels == std::array<int32_t, 3>{0, 0, 1});
}

TEST_CASE("Balanced E-Means applies capacity bias before exact repair", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t count = 4099;
    constexpr uint32_t k = 17;
    std::array<float, count> rows{};
    for (uint64_t i = 0; i < count; ++i) {
        rows[i] = static_cast<float>((i * 37) % count) / count;
    }
    std::array<float, k> centers{};
    TrainingRows input(
        rows.data(), count, 1, DataTypes::DATA_TYPE_FLOAT, sizeof(float), sizeof(rows));
    auto labels = balanced_kmeans::train_e_means(input, 3, k, 42, allocator.get(), centers.data());
    Vector<int32_t> nearest(count, -1, allocator.get());
    NearestCentroidAssign(centers.data(),
                          k,
                          rows.data(),
                          count,
                          1,
                          SafeThreadPool::FactoryDefaultThreadPool(),
                          allocator.get(),
                          nearest.data());
    CHECK(labels != nearest);
    balanced_kmeans::rebalance(input, centers.data(), k, allocator.get(), labels);
    CHECK(labels == balanced_kmeans_partition(rows.data(), count, 1, k, 42, allocator.get()));
}

TEST_CASE("Balanced E-Means revives empty clusters on repeated batches", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t count = 4099;
    constexpr uint32_t k = 17;
    std::array<float, count * 2> rows{};
    rows.fill(1.0F);
    const auto run = [&] {
        return balanced_kmeans_partition(rows.data(), count, 2, k, 42, allocator.get());
    };
    const auto labels = run();
    CHECK(labels == run());
    std::array<uint64_t, k> sizes{};
    for (const auto label : labels) {
        ++sizes.at(label);
    }
    for (uint64_t j = 0; j < k; ++j) {
        CHECK(sizes[j] == count / k + (j < count % k));
    }
}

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
    CHECK(std::equal(labels.begin(), labels.end(), std::array{1, 1, 2, 2, 0, 0, 0}.begin()));
    CHECK(labels == run(3));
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

TEST_CASE("Balanced KMeans stops after filling the quotas", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const std::array<float, 30> data = {
        0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  100, 101, 102,
        103, 104, 105, 106, 107, 108, 200, 201, 202, 203, 204, 205, 206, 207, 208,
    };
    const auto labels =
        balanced_kmeans_partition(data.data(), data.size(), 1, 3, 42, allocator.get());
    REQUIRE(labels.size() == data.size());
    for (int32_t bucket = 0; bucket < 3; ++bucket) {
        CHECK(std::count(labels.begin(), labels.end(), bucket) == 10);
    }
    // The two excess rows move directly into the two underfilled buckets.
    // Exchanging rows again would move row 10 to the middle bucket.
    CHECK(labels[11] == labels[12]);
    CHECK(labels[10] == labels[21]);
    CHECK(labels[20] == labels[12]);
}

TEST_CASE("Balanced KMeans reprioritizes moves when a destination fills", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const std::array<float, 6> data = {-4, -3, 3, 4, 10, -12};
    const std::array<float, 3> centroids = {0, 10, -12};
    Vector<int32_t> labels({0, 0, 0, 0, 1, 2}, allocator.get());
    balanced_kmeans::rebalance(
        TrainingRows(
            data.data(), data.size(), 1, DataTypes::DATA_TYPE_FLOAT, sizeof(float), sizeof(data)),
        centroids.data(),
        3,
        allocator.get(),
        labels);

    // After 4 moves to 10, moving 3 now costs 216. Moving -4 to -12 costs only 48.
    CHECK(labels == Vector<int32_t>({2, 0, 0, 1, 1, 2}, allocator.get()));
    double cost = 0;
    for (uint64_t row = 0; row < 4; ++row) {
        const double delta = data[row] - centroids[labels[row]];
        cost += delta * delta - data[row] * data[row];
    }
    CHECK(cost == 68);
}

TEST_CASE("Balanced KMeans leaves buckets at quota untouched", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const std::array<float, 4> data = {0, 8, 1, 10};
    const std::array<float, 2> centroids = {4, 5.5F};
    Vector<int32_t> labels({0, 0, 1, 1}, allocator.get());
    const auto original = labels;
    balanced_kmeans::rebalance(
        TrainingRows(
            data.data(), data.size(), 1, DataTypes::DATA_TYPE_FLOAT, sizeof(float), sizeof(data)),
        centroids.data(),
        2,
        allocator.get(),
        labels);
    CHECK(labels == original);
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
    REQUIRE(not zero_dim.has_value());
    CHECK(zero_dim.error().type == ErrorType::INVALID_ARGUMENT);

    const auto null_data = balanced_kmeans_partition(1, 1, nullptr, params);
    REQUIRE(not null_data.has_value());
    CHECK(null_data.error().type == ErrorType::INVALID_ARGUMENT);

    const auto nonfinite = balanced_kmeans_partition(1, 1, &invalid_row, params);
    REQUIRE(not nonfinite.has_value());
    CHECK(nonfinite.error().type == ErrorType::INVALID_ARGUMENT);

    params.bucket_size = 0;
    const auto zero_capacity = balanced_kmeans_partition(1, 0, nullptr, params);
    REQUIRE(not zero_capacity.has_value());
    CHECK(zero_capacity.error().type == ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("Balanced KMeans rejects shapes that overflow centroid offsets", "[ut][BalancedKMeans]") {
    const float row = 0.0F;
    constexpr uint64_t dim = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / 2;
    BalancedKMeansPartitionParams params;
    params.bucket_size = 2;
    const auto result = balanced_kmeans_partition(dim, 5, &row, params);
    REQUIRE(not result.has_value());
    CHECK(result.error().type == ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("Balanced trainer returns the means after quota repair", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::array<float, 24> data{};
    data.back() = 96;
    TrainingRows rows(
        data.data(), data.size(), 1, DataTypes::DATA_TYPE_FLOAT, sizeof(float), sizeof(data));
    for (uint64_t k : {1, 4, 5, 24}) {
        auto result = balanced_kmeans::train(rows, k, 42, allocator.get());
        REQUIRE(result.labels.size() == data.size());
        REQUIRE(result.centroids.size() == k);
        for (uint64_t j = 0; j < k; ++j) {
            auto n = std::count(result.labels.begin(), result.labels.end(), j);
            REQUIRE(n == data.size() / k + (j < data.size() % k));
            CHECK(result.centroids[j] == (result.labels.back() == j ? 96.0F / n : 0.0F));
        }
    }
    CHECK_THROWS_AS(balanced_kmeans::train(rows, 2, 42, allocator.get(), 0), VsagException);
    CHECK_THROWS_AS(balanced_kmeans::train(rows, 2, 42, allocator.get(), 3, -1), VsagException);
}

TEST_CASE("Lloyd training separates groups before quota repair", "[ut][BalancedKMeans]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const std::array<float, 7> data = {0, 1, 2, 3, 100, 101, 102};
    const TrainingRows rows(
        data.data(), data.size(), 1, DataTypes::DATA_TYPE_FLOAT, sizeof(float), sizeof(data));
    std::array<float, 2> centroids{};
    auto labels = balanced_kmeans::train_lloyd(rows, 25, 2, 42, allocator.get(), centroids.data());
    REQUIRE(labels.size() == data.size());
    for (uint64_t i = 0; i < data.size(); ++i) {
        CHECK(labels[i] == labels[i < 4 ? 0 : 4]);
        CHECK(centroids[labels[i]] == (i < 4 ? 1.5F : 101.0F));
    }
    balanced_kmeans::rebalance(rows, centroids.data(), 2, allocator.get(), labels);
    CHECK(std::count(labels.begin(), labels.end(), 0) == 4);
    CHECK(std::count(labels.begin(), labels.end(), 1) == 3);
}

// Seeding alone takes 10^8 distance evaluations. Run it explicitly by its tag.
TEST_CASE("Balanced trainer keeps exact quotas on the graph-assisted path",
          "[.][balanced-kmeans-graph]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    // At 10,000 clusters training switches from E-Means to Lloyd with HGraph lookup.
    constexpr uint64_t k = 10000;
    constexpr uint64_t count = 10007;
    constexpr uint64_t dim = 2;
    std::vector<float> data(count * dim);
    for (uint64_t i = 0; i < count; ++i) {
        data[i * dim] = static_cast<float>(i % 101);
        data[i * dim + 1] = static_cast<float>(i / 101);
    }
    const TrainingRows rows(data.data(),
                            count,
                            dim,
                            DataTypes::DATA_TYPE_FLOAT,
                            dim * sizeof(float),
                            data.size() * sizeof(float));
    const auto result = balanced_kmeans::train(rows, k, 42, allocator.get(), 1, 1);
    REQUIRE(result.labels.size() == count);
    std::vector<uint64_t> sizes(k);
    std::vector<float> sums(k * dim);
    for (uint64_t i = 0; i < count; ++i) {
        const auto label = static_cast<uint64_t>(result.labels[i]);
        REQUIRE(label < k);
        ++sizes[label];
        sums[label * dim] += data[i * dim];
        sums[label * dim + 1] += data[i * dim + 1];
    }
    uint64_t mismatches = 0;
    for (uint64_t j = 0; j < k; ++j) {
        const uint64_t quota = count / k + static_cast<uint64_t>(j < count % k);
        const auto size = static_cast<float>(quota);
        if (sizes[j] != quota || result.centroids[j * dim] != sums[j * dim] / size ||
            result.centroids[j * dim + 1] != sums[j * dim + 1] / size) {
            ++mismatches;
        }
    }
    CHECK(mismatches == 0);
}
}  // namespace vsag
