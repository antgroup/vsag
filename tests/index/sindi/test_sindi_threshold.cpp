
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
#include <limits>
#include <numeric>

#include "framework/daily_test_plan.h"
#include "sindi_test_fixture.h"

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI threshold backfills after non-finite candidates",
                             "[ft][search][sindi][threshold][nonfinite][pr]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = DAILY_GENERATE(false, true);
    param.sparse_value_quant_type = "fp32";
    auto index = TestFactory(param.Name(), GenerateBuildParameter(param), true);

    std::vector<uint32_t> term_ids = {1};
    std::vector<float> overflow_value = {std::numeric_limits<float>::max()};
    std::vector<float> finite_value = {0.25F};
    vsag::SparseVector base_vectors[2];
    base_vectors[0] = {1, term_ids.data(), overflow_value.data()};
    base_vectors[1] = {1, term_ids.data(), finite_value.data()};
    int64_t ids[] = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Ids(ids)->SparseVectors(base_vectors)->Owner(false);
    REQUIRE(index->Build(base).has_value());
    if (DAILY_GENERATE(false, true)) {
        REQUIRE(index->SetImmutable().has_value());
    }

    std::vector<float> query_value = {2.0F};
    vsag::SparseVector query_vector{1, term_ids.data(), query_value.data()};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    const std::string search_params = R"({"sindi":{"n_candidate":1,"query_prune_ratio":0.0,
        "term_prune_ratio":0.0},"threshold":1.0})";
    auto result = index->KnnSearch(query, 1, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 0.5F);
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI clears threshold-rejected scores between windows",
                             "[ft][search][sindi][threshold][window][pr]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = false;
    param.sparse_value_quant_type = "fp32";
    auto index = TestFactory(param.Name(), GenerateBuildParameter(param), true);

    constexpr int64_t count = 10001;
    uint32_t query_term = 1;
    uint32_t other_term = 2;
    float first_window_value = 0.1F;
    float second_window_value = 0.4F;
    float other_value = 0.1F;
    std::vector<vsag::SparseVector> base_vectors(count,
                                                 vsag::SparseVector{1, &other_term, &other_value});
    base_vectors[0] = {1, &query_term, &first_window_value};
    base_vectors[count - 1] = {1, &query_term, &second_window_value};
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(count)->Ids(ids.data())->SparseVectors(base_vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    float query_value = 1.0F;
    vsag::SparseVector query_vector{1, &query_term, &query_value};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    const std::string search_params = R"({"sindi":{"n_candidate":1,"query_prune_ratio":0.0,
        "term_prune_ratio":0.0},"threshold":0.5})";
    auto result = index->KnnSearch(query, 1, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI threshold retains safe term-list insertion",
                             "[ft][search][sindi][threshold][term-list][pr]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = false;
    param.doc_prune_ratio = 0.2F;
    param.sparse_value_quant_type = "fp32";
    auto index = TestFactory(param.Name(), GenerateBuildParameter(param), true);

    uint32_t query_term = 1;
    uint32_t other_term = 2;
    float matching_value = 0.5F;
    float other_value = 1.0F;
    vsag::SparseVector base_vectors[] = {{1, &query_term, &matching_value},
                                         {1, &other_term, &other_value}};
    int64_t ids[] = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Ids(ids)->SparseVectors(base_vectors)->Owner(false);
    REQUIRE(index->Build(base).has_value());
    if (DAILY_GENERATE(false, true)) {
        REQUIRE(index->SetImmutable().has_value());
    }

    float query_value = 1.0F;
    vsag::SparseVector query_vector{1, &query_term, &query_value};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    const std::string search_params = R"({"sindi":{"n_candidate":2,"query_prune_ratio":0.0,
        "term_prune_ratio":0.0},"threshold":0.5})";
    auto result = index->KnnSearch(query, 2, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 10);
    REQUIRE(result.value()->GetDistances()[0] == 0.5F);
}
