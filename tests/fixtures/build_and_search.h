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

#include <cstdint>
#include <string>

#include "test_index.h"

namespace fixtures {

struct BuildAndSearchCase {
    std::string index_name;
    std::string build_params;
    std::string search_params;
    uint64_t dim;
    uint64_t count;
    std::string metric;
    float min_recall;
};

// The caller supplies an unbuilt index and owns the dataset/configuration.
inline float
TestBuildAndSearch(const TestIndex::IndexPtr& index,
                   const TestDatasetPtr& dataset,
                   const std::string& search_params,
                   float expected_recall) {
    TestIndex::TestBuildIndex(index, dataset, true);
    return TestIndex::TestKnnSearch(index, dataset, search_params, expected_recall, true);
}

// Positive dense-index smoke check. Index-specific scenarios stay in their TEST_CASEs.
inline void
TestBuildAndSearch(const BuildAndSearchCase& config) {
    CAPTURE(config.index_name, config.dim, config.count, config.metric, config.build_params);
    auto index = TestIndex::TestFactory(config.index_name, config.build_params, true);
    REQUIRE(index->CheckFeature(vsag::SUPPORT_KNN_SEARCH));
    auto dataset = TestDataset::CreateTestDataset(config.dim, config.count, config.metric);
    REQUIRE(TestBuildAndSearch(index, dataset, config.search_params, config.min_recall) >=
            config.min_recall);
}

}  // namespace fixtures
