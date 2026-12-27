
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

#pragma once

#include "hgraph_test_fixture.h"

namespace fixtures::hgraph_persistence {

inline void
RequireHGraphSearchMatches(const fixtures::TestIndex::IndexPtr& expected,
                           const fixtures::TestIndex::IndexPtr& actual,
                           const fixtures::TestDatasetPtr& dataset) {
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    auto expected_result = expected->KnnSearch(query, 10, search_param);
    auto actual_result = actual->KnnSearch(query, 10, search_param);
    REQUIRE(expected_result.has_value());
    REQUIRE(actual_result.has_value());
    REQUIRE(expected_result.value()->GetDim() == actual_result.value()->GetDim());
    for (int64_t i = 0; i < expected_result.value()->GetDim(); ++i) {
        REQUIRE(expected_result.value()->GetIds()[i] == actual_result.value()->GetIds()[i]);
        REQUIRE(expected_result.value()->GetDistances()[i] ==
                actual_result.value()->GetDistances()[i]);
    }
}

}  // namespace fixtures::hgraph_persistence
