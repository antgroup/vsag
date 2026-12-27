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

#include "bruteforce_case_matrix.h"

static void
TestBruteForceEstimateMemory(const fixtures::BruteForceResourcePtr& resource) {
    constexpr uint64_t estimate_count = 1000;
    constexpr int dim = 1536;
    for (const auto& metric : resource->metric_types) {
        for (const auto& [quantizer, recall] : resource->test_cases) {
            CAPTURE(metric, quantizer);
            const BlockSizeLimitGuard block_size(build_matrix_block_size);
            const BruteForceBuildConfig config{metric, dim, quantizer, recall};
            auto index = config.CreateIndex();
            // Nonempty estimates must be positive and increase for a larger index.
            const auto estimate = index->EstimateMemory(estimate_count);
            REQUIRE(estimate > 0);
            REQUIRE(index->EstimateMemory(estimate_count * 2) > estimate);
        }
    }
}

TEST_CASE("(PR) BruteForce BruteForce Estimate Memory Test", "[ft][memory][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceEstimateMemory(resource);
}

TEST_CASE("(Daily) BruteForce BruteForce Estimate Memory Test", "[ft][memory][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceEstimateMemory(resource);
}
