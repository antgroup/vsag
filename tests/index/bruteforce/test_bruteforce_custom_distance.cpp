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
#include <limits>

#include "bruteforce_filters.h"
#include "bruteforce_test_fixture.h"
#include "vsag/search_request.h"

namespace {

struct BruteForceCustomDistanceInput {
    explicit BruteForceCustomDistanceInput(int64_t base_count) {
        using namespace fixtures;
        constexpr int64_t dim = 16;
        constexpr auto metric = "l2";
        const auto params =
            BruteForceTestIndex::GenerateBruteForceBuildParametersString(metric, dim, "fp32");
        index = TestIndex::TestFactory(BruteForceTestIndex::name, params, true);
        dataset = BruteForceTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
        TestIndex::TestBuildIndex(index, dataset, true);
    }

    vsag::IndexPtr index;
    fixtures::TestDatasetPtr dataset;
};

}  // namespace

TEST_CASE("(PR) BruteForce Custom Batch Distance", "[ft][bruteforce][custom_distance][pr]") {
    using namespace fixtures;

    const BruteForceCustomDistanceInput input(256);
    const auto& index = input.index;
    const auto& dataset = input.dataset;

    constexpr int64_t topk = 3;
    constexpr uint64_t callback_batch_size = 3;
    std::vector<int64_t> scored_ids;
    uint64_t max_batch_size = 0;
    vsag::SearchRequest request;
    request.topk_ = topk;
    request.distance_batch_size_ = callback_batch_size;
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<EvenIdFilter>();
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t count, float* distances) {
        max_batch_size = std::max(max_batch_size, count);
        for (uint64_t i = 0; i < count; ++i) {
            scored_ids.push_back(ids[i]);
            distances[i] = static_cast<float>(ids[i]);
        }
    };

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(max_batch_size == callback_batch_size);
    REQUIRE(result.value()->GetDim() == topk);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() == scored_ids.size());
    REQUIRE(statistics["distance_evaluations_by_backend"]["unknown"].GetUint64() ==
            scored_ids.size());
    REQUIRE_FALSE(statistics["complete"].GetBool());
    for (const auto id : scored_ids) {
        REQUIRE(id % 2 == 0);
    }

    std::vector<int64_t> expected_ids;
    for (int64_t i = 0; i < dataset->base_->GetNumElements(); ++i) {
        const auto id = dataset->base_->GetIds()[i];
        if (id % 2 == 0) {
            expected_ids.push_back(id);
        }
    }
    std::sort(expected_ids.begin(), expected_ids.end());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == expected_ids[i]);
        REQUIRE(result.value()->GetDistances()[i] == static_cast<float>(expected_ids[i]));
    }

    scored_ids.clear();
    request.filter_ = std::make_shared<RejectAllFilter>();
    auto rejected_result = index->SearchWithRequest(request);
    REQUIRE(rejected_result.has_value());
    REQUIRE(rejected_result.value()->GetDim() == 0);
    REQUIRE(scored_ids.empty());
    statistics = vsag::JsonType::Parse(rejected_result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() == 0);
    REQUIRE(statistics["distance_evaluations_by_backend"]["unknown"].GetUint64() == 0);
    REQUIRE(statistics["complete"].GetBool());
}

TEST_CASE("(PR) BruteForce Custom Batch Distance Validation",
          "[ft][bruteforce][custom_distance][pr]") {
    using namespace fixtures;

    const BruteForceCustomDistanceInput input(32);
    const auto& index = input.index;

    vsag::SearchRequest valid;
    valid.topk_ = 1;
    valid.distance_batch_size_ = 1;
    valid.distance_batch_func_ = [](const int64_t*, uint64_t count, float* distances) {
        std::fill(distances, distances + count, 0.0F);
    };

    auto request = valid;
    request.distance_batch_size_ = 0;
    auto invalid_batch_size = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_batch_size.has_value());
    REQUIRE(invalid_batch_size.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request = valid;
    request.distance_batch_func_ = [](const int64_t*, uint64_t, float* distances) {
        distances[0] = std::numeric_limits<float>::quiet_NaN();
    };
    auto non_finite_score = index->SearchWithRequest(request);
    REQUIRE_FALSE(non_finite_score.has_value());
    REQUIRE(non_finite_score.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request = valid;
    request.topk_ = 0;
    auto invalid_topk = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_topk.has_value());
    REQUIRE(invalid_topk.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request = valid;
    request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    request.radius_ = -1.0F;
    request.limited_size_ = -1;
    auto invalid_radius = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_radius.has_value());
    REQUIRE(invalid_radius.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.radius_ = 1.0F;
    request.limited_size_ = 0;
    auto invalid_limit = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_limit.has_value());
    REQUIRE(invalid_limit.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}
