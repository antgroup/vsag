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

#include <catch2/catch_test_macros.hpp>
#include <stdexcept>

#include "framework/test_dataset_pool.h"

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
