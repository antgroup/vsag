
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
#include <unordered_set>

#include "framework/daily_test_plan.h"
#include "sindi_test_fixture.h"

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex, "SINDI Mark Remove", "[ft][remove][sindi]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory(param.Name(), build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == param.Type());
    TestBuildIndex(index, dataset, true);

    auto base_num = dataset->base_->GetNumElements();
    const auto* ids = dataset->base_->GetIds();
    REQUIRE(index->GetNumElements() == base_num);
    REQUIRE(index->GetNumberRemoved() == 0);

    // FORCE_REMOVE is not supported by SINDI
    auto force_result = index->Remove(ids[0], vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE_FALSE(force_result.has_value());

    // mark remove half of the base data
    int64_t remove_count = base_num / 2;
    std::vector<int64_t> remove_ids(ids, ids + remove_count);
    const std::unordered_set<int64_t> removed_labels(remove_ids.begin(), remove_ids.end());
    auto remove_result = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == remove_count);
    REQUIRE(index->GetNumElements() == base_num - remove_count);
    REQUIRE(index->GetNumberRemoved() == remove_count);

    // removing the same ids again should remove nothing
    auto duplicate_remove = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(duplicate_remove.has_value());
    REQUIRE(duplicate_remove.value() == 0);

    // removed ids must not appear in search results
    for (int64_t i = 0; i < remove_count; ++i) {
        auto query = fixtures::get_one_query(dataset->base_, static_cast<int>(i));
        auto search_result = index->KnnSearch(query, 10, search_param);
        REQUIRE(search_result.has_value());
        for (int64_t j = 0; j < search_result.value()->GetDim(); ++j) {
            REQUIRE(removed_labels.count(search_result.value()->GetIds()[j]) == 0);
        }
    }
}
