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

#include "bruteforce_filters.h"
#include "bruteforce_test_fixture.h"

namespace fixtures {

static void
CheckSameRangeSearchResults(const vsag::DatasetPtr& lhs, const vsag::DatasetPtr& rhs) {
    REQUIRE(lhs->GetDim() == rhs->GetDim());
    for (int64_t i = 0; i < lhs->GetDim(); ++i) {
        REQUIRE(lhs->GetIds()[i] == rhs->GetIds()[i]);
        REQUIRE(lhs->GetDistances()[i] == rhs->GetDistances()[i]);
    }
}

}  // namespace fixtures

TEST_CASE("BruteForce empty search exposes zero statistics", "[ut][bruteforce][statistics]") {
    constexpr const char* params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 4,
        "index_param": {"base_quantization_type": "fp32"}
    })";
    auto index = fixtures::TestIndex::TestFactory("brute_force", params, true);
    auto query = vsag::Dataset::Make();
    const float vector[] = {0.0F, 0.0F, 0.0F, 0.0F};
    query->NumElements(1)->Dim(4)->Float32Vectors(vector)->Owner(false);
    auto result = index->KnnSearch(query, 1, "");
    REQUIRE(result.has_value());
    auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(stats["distance_evaluations"].GetUint64() == 0);
    REQUIRE(stats["complete"].GetBool());

    const float vectors[] = {
        0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 2.0F, 0.0F, 0.0F, 0.0F};
    const int64_t ids[] = {10, 11, 12};
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Dim(4)->Float32Vectors(vectors)->Ids(ids)->Owner(false);
    REQUIRE(index->Build(base).has_value());

    result = index->KnnSearch(query, 1, R"({"parallelism": 2})");
    REQUIRE(result.has_value());
    stats = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(stats["distance_evaluations"].GetUint64() == 3);
    REQUIRE(stats["distance_evaluations_by_phase"]["approximate"].GetUint64() == 3);
    REQUIRE(stats["distance_evaluations_by_backend"]["fp32"].GetUint64() == 3);
}

TEST_CASE("(PR) BruteForce Parallel RangeSearch Test", "[ft][range_search][bruteforce][pr]") {
    constexpr int64_t dim = 2;
    constexpr int64_t base_count = 8;
    std::vector<int64_t> ids{0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> vectors{0.0F,
                               0.0F,
                               1.0F,
                               0.0F,
                               2.0F,
                               0.0F,
                               3.0F,
                               0.0F,
                               4.0F,
                               0.0F,
                               5.0F,
                               0.0F,
                               6.0F,
                               0.0F,
                               7.0F,
                               0.0F};
    std::vector<float> query_vector{0.0F, 0.0F};

    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);

    auto param =
        fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString("l2", dim, "fp32");
    auto index = fixtures::TestIndex::TestFactory(fixtures::BruteForceTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());

    constexpr float radius = 16.0F;
    constexpr int64_t limit = 4;
    constexpr auto parallel = R"({"parallelism": 4})";
    constexpr auto excessive_parallel = R"({"parallelism": 32})";
    const auto serial_result = index->RangeSearch(query, radius, "{}", limit).value();
    const auto parallel_result = index->RangeSearch(query, radius, parallel, limit).value();
    fixtures::CheckSameRangeSearchResults(serial_result, parallel_result);

    REQUIRE_FALSE(index->RangeSearch(query, radius, parallel, 0).has_value());

    const auto excessive_result =
        index->RangeSearch(query, radius, excessive_parallel, limit).value();
    fixtures::CheckSameRangeSearchResults(serial_result, excessive_result);

    constexpr float filtered_radius = 64.0F;
    constexpr int64_t filtered_limit = 3;
    const auto filter = std::make_shared<fixtures::EvenIdFilter>();
    const auto filtered_serial =
        index->RangeSearch(query, filtered_radius, "{}", filter, filtered_limit).value();
    const auto filtered_parallel =
        index->RangeSearch(query, filtered_radius, parallel, filter, filtered_limit).value();
    fixtures::CheckSameRangeSearchResults(filtered_serial, filtered_parallel);
}
