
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

#include "framework/daily_test_plan.h"
#include "sindi_test_fixture.h"

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Build and Search",
                             "[ft][build][search][sindi]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory(param.Name(), build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == param.Type());
    TestContinueAdd(index, dataset, true);
    TestGetRawVectorByIds(index, dataset, true);
    constexpr float expected_recall = 0.99F;
    TestKnnSearch(index, dataset, search_param, expected_recall, true);
    TestSearchAllocator(index, dataset, search_param, expected_recall, true);
    TestRangeSearch(index, dataset, search_param, expected_recall, 10, true);
    TestRangeSearch(index, dataset, search_param, 0.49, 5, true);
    TestFilterSearch(index, dataset, search_param, expected_recall, true);
    TestConcurrentKnnSearch(index, dataset, search_param, expected_recall, true);
    TestGetMinAndMaxId(index, dataset, true);
    TestCalcDistanceById(index, dataset, 1e-4, true, true);
    TestBatchCalcDistanceById(index, dataset, 1e-4, true, true);
    TestMultiQueryBatchCalcDistanceById(index, dataset, 1e-4, true, true);
    TestUpdateVectorSparse(index, dataset, true);
    TestUpdateId(index, dataset, search_param, true);
    TestEstimateMemory(param.Name(), build_param, dataset);
    TestIndexStatus(index);
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "Sindi Duplicate ID Test",
                             "[ft][build][duplicate][sindi]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = DAILY_GENERATE(true, false);
    param.remap_term_ids = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory(param.Name(), build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestDuplicateAdd(index, dataset);
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Remap Build and Search",
                             "[ft][build][search][sindi]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = DAILY_GENERATE(true, false);
    param.remap_term_ids = true;
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory(param.Name(), build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == param.Type());
    TestBuildIndex(index, dataset, true);
    TestKnnSearch(index, dataset, search_param, 0.99, true);
    TestRangeSearch(index, dataset, search_param, 0.99, 10, true);
    TestFilterSearch(index, dataset, search_param, 0.99, true);

    uint32_t unknown_term = 1'000'000;
    float value = 1.0F;
    vsag::SparseVector sparse_query{
        .len_ = 1, .ids_ = &unknown_term, .vals_ = &value, .token_seq_len_ = 0};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(16)->SparseVectors(&sparse_query)->Owner(false);
    auto result = index->KnnSearch(query, 1, search_param);
    REQUIRE(result.has_value());
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() == 0);
    REQUIRE(statistics["complete"].GetBool());

    auto range_result = index->RangeSearch(query, 1.0F, search_param, 10);
    REQUIRE(range_result.has_value());
    statistics = vsag::JsonType::Parse(range_result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() == 0);
    REQUIRE(statistics["complete"].GetBool());
}
