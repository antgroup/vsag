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

#include "block_size_limit_guard.h"
#include "bruteforce_test_fixture.h"

namespace {

using fixtures::BlockSizeLimitGuard;

constexpr uint64_t build_matrix_block_size = 2 * 1024 * 1024;

struct BruteForceBuildConfig {
    const std::string& metric;
    int dim;
    const std::string& quantizer;
    float recall;

    vsag::IndexPtr
    CreateIndex(bool with_attributes = false) const {
        using namespace fixtures;
        auto params = BruteForceTestIndex::GenerateBruteForceBuildParametersString(
            metric, dim, quantizer, with_attributes);
        return TestIndex::TestFactory(BruteForceTestIndex::name, params, true);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        using namespace fixtures;
        return BruteForceTestIndex::pool.GetDatasetAndCreate(
            dim, BruteForceTestIndex::base_count, metric);
    }
};

template <typename Run>
void
ForEachBruteForceBuildConfig(const fixtures::BruteForceResourcePtr& resource, Run&& run) {
    for (const auto& metric : resource->metric_types) {
        for (const auto dim : resource->dims) {
            for (const auto& [quantizer, recall] : resource->test_cases) {
                run(BruteForceBuildConfig{metric, dim, quantizer, recall});
            }
        }
    }
}

}  // namespace
