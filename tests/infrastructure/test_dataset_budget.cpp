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
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <stdexcept>

#include "framework/test_dataset_pool.h"
#include "simd/fp32_simd.h"
#include "simd/normalize.h"
#include "test_index/test_index_common.h"

namespace {

constexpr uint64_t kDim = 8;
constexpr uint64_t kBaseRows = 32;
constexpr uint64_t kSmallQueryCount = 4;
constexpr uint64_t kLargeQueryCount = 12;
constexpr auto kMetric = "l2";
constexpr bool kWithPath = false;
constexpr float kValidRatio = 0.8F;
constexpr uint64_t kExtraInfoSize = 0;
constexpr uint64_t kGroundTruthTopK = 16;
constexpr auto kRepresentation = "dense";

}  // namespace

TEST_CASE("Test dataset budget query count is part of the cache key", "[ft][test_budget]") {
    fixtures::TestDatasetPool pool;
    const auto get_dataset = [&](uint64_t query_count) {
        return pool.GetDatasetAndCreate(kDim,
                                        kBaseRows,
                                        kMetric,
                                        kWithPath,
                                        kValidRatio,
                                        kExtraInfoSize,
                                        kGroundTruthTopK,
                                        kRepresentation,
                                        query_count);
    };
    const auto small = get_dataset(kSmallQueryCount);
    const auto large = get_dataset(kLargeQueryCount);
    REQUIRE(small != nullptr);
    REQUIRE(large != nullptr);
    CHECK(small != large);
    CHECK(small->query_->GetNumElements() == kSmallQueryCount);
    CHECK(small->ground_truth_->GetNumElements() == kSmallQueryCount);
    CHECK(large->query_->GetNumElements() == kLargeQueryCount);
    CHECK(large->ground_truth_->GetNumElements() == kLargeQueryCount);
    CHECK(get_dataset(kSmallQueryCount) == small);
    CHECK(get_dataset(kLargeQueryCount) == large);
    CHECK(pool.GetDatasetAndCreate(kDim, kBaseRows)->query_->GetNumElements() == 100);
}

TEST_CASE("Duplicate dataset budget query counts remain independent", "[ft][test_budget]") {
    fixtures::TestDatasetPool pool;
    const auto get_duplicate = [&](uint64_t query_count) {
        return pool.GetDuplicateDataset(
            kDim, kBaseRows, kMetric, kWithPath, kValidRatio, kExtraInfoSize, query_count);
    };
    const auto small = get_duplicate(kSmallQueryCount);
    const auto large = get_duplicate(kLargeQueryCount);
    REQUIRE(small != nullptr);
    REQUIRE(large != nullptr);
    CHECK(small != large);
    CHECK(small->query_->GetNumElements() == kSmallQueryCount);
    CHECK(large->query_->GetNumElements() == kLargeQueryCount);
    CHECK(get_duplicate(kSmallQueryCount) == small);
    CHECK(get_duplicate(kLargeQueryCount) == large);
    REQUIRE_THROWS_AS(fixtures::TestDataset::CreateTestDataset(kDim,
                                                               kBaseRows,
                                                               kMetric,
                                                               kWithPath,
                                                               kValidRatio,
                                                               kRepresentation,
                                                               kExtraInfoSize,
                                                               false,
                                                               kGroundTruthTopK,
                                                               true,
                                                               0),
                      std::invalid_argument);
}

TEST_CASE("Dataset pool distinguishes adjacent filter ratios", "[ft][test_budget]") {
    fixtures::TestDatasetPool pool;
    const float first = 0.5F;
    const float second = std::nextafter(first, 0.0F);
    const auto get = [&](float ratio) {
        return pool.GetDatasetAndCreate(kDim, kBaseRows, kMetric, false, ratio);
    };
    const auto a = get(first);
    const auto b = get(second);
    REQUIRE(a != b);
    CHECK_FALSE(a->filter_function_(16LL << a->id_shift));
    CHECK(b->filter_function_(16LL << b->id_shift));
    CHECK(get(first) == a);
    CHECK(get(second) == b);
}

TEST_CASE("Dense cosine dataset oracle matches pairwise normalization", "[ft][test_budget]") {
    constexpr uint64_t dim = 33;
    constexpr uint64_t rows = 64;
    auto dataset = fixtures::TestDataset::CreateTestDataset(
        dim, rows, "cosine", false, 0.8F, "dense", 0, false, 16, true, 4);
    for (uint64_t i = 0; i < 4; ++i) {
        std::vector<std::pair<float, int64_t>> distances;
        for (uint64_t j = 0; j < rows; ++j) {
            std::vector<float> q(dim), b(dim);
            vsag::Normalize(dataset->query_->GetFloat32Vectors() + i * dim, q.data(), dim);
            vsag::Normalize(dataset->base_->GetFloat32Vectors() + j * dim, b.data(), dim);
            distances.emplace_back(1 - vsag::FP32ComputeIP(q.data(), b.data(), dim),
                                   dataset->base_->GetIds()[j]);
        }
        std::sort(distances.begin(), distances.end());
        for (int64_t j = 0; j < dataset->top_k; ++j) {
            const auto offset = i * dataset->top_k + j;
            CHECK(dataset->ground_truth_->GetIds()[offset] == distances[j].second);
            CHECK(dataset->ground_truth_->GetDistances()[offset] == distances[j].first);
        }
    }
}

TEST_CASE("Recall intersection counts each label once", "[ft][test_budget]") {
    const int64_t truth[] = {1, 2, 3};
    const int64_t repeated[] = {1, 1, 1};
    CHECK(fixtures::Intersection(truth, 3, repeated, 3) == 1);
    CHECK(fixtures::Intersection(truth, 3, nullptr, 0) == 0);
    CHECK(fixtures::Intersection(nullptr, 0, repeated, 3) == 0);
}

TEST_CASE("Filtered dataset oracle initializes missing neighbors", "[ft][test_budget]") {
    auto dataset = fixtures::TestDataset::CreateTestDataset(
        8, 32, "l2", false, 0.0F, "dense", 0, false, 16, true, 2);
    auto gt = dataset->filter_ground_truth_;
    REQUIRE(gt->GetDim() == dataset->top_k);
    for (int64_t i = 0; i < gt->GetNumElements(); ++i) {
        CHECK(gt->GetIds()[i * gt->GetDim()] == 0);
        for (int64_t j = 1; j < gt->GetDim(); ++j) {
            CHECK(gt->GetIds()[i * gt->GetDim() + j] == -1);
            CHECK(std::isinf(gt->GetDistances()[i * gt->GetDim() + j]));
        }
    }
}

TEST_CASE("Range radius excludes padded neighbors", "[ft][test_budget]") {
    const auto count = GENERATE(1, 3);
    auto dataset = fixtures::TestDataset::CreateTestDataset(
        8, count, "l2", false, 0.0F, "dense", 0, false, 16, true, 2);
    for (uint64_t i = 0; i < dataset->range_radius_.size(); ++i) {
        const auto* row = dataset->ground_truth_->GetDistances() + i * dataset->top_k;
        REQUIRE(std::isinf(row[count]));
        REQUIRE(std::isfinite(dataset->range_radius_[i]));
        CHECK(dataset->range_radius_[i] == (count == 1 ? row[0] : 0.5F * (row[1] + row[2])));
    }
}
