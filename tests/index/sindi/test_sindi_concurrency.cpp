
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
                             "SINDI Concurrent",
                             "[ft][concurrent][sindi]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = DAILY_GENERATE(true, false);
    param.remap_term_ids = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory(param.Name(), build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == param.Type());
    TestConcurrentAddSearch(index, dataset, search_param, 0.99, true);
}
