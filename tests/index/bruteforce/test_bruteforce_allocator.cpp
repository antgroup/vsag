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
#include "bruteforce_tracking_allocator.h"

static void
TestBruteForceRandomAllocator(const fixtures::BruteForceResourcePtr& resource) {
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        CAPTURE(config.metric, config.dim, config.quantizer);
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        const auto params = fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString(
            config.metric, config.dim, config.quantizer);
        const auto dataset = config.MakeDataset();
        const auto& base = dataset->base_;
        const auto first_count = base->GetNumElements() / 2;
        const auto second_count = base->GetNumElements() - first_count;
        const auto rows = [&](int64_t first, int64_t count) {
            return vsag::Dataset::Make()
                ->Dim(config.dim)
                ->NumElements(count)
                ->Ids(base->GetIds() + first)
                ->Float32Vectors(base->GetFloat32Vectors() + first * config.dim)
                ->Owner(false);
        };

        // Fail growth deterministically instead of depending on random allocation order.
        TrackingAllocator limited;
        auto probe = vsag::Factory::CreateIndex("brute_force", params, &limited);
        REQUIRE(probe.has_value());
        limited.SetAllocationLimit(limited.AllocatedBytes());
        const auto rejected = probe.value()->Build(rows(0, first_count));
        REQUIRE_FALSE(rejected.has_value());
        REQUIRE(rejected.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);

        TrackingAllocator allocator;
        {
            auto index = vsag::Factory::CreateIndex("brute_force", params, &allocator);
            REQUIRE(index.has_value());
            REQUIRE(index.value()->Build(rows(0, first_count)).has_value());
            REQUIRE(index.value()->GetNumElements() == first_count);
            const auto added = index.value()->Add(rows(first_count, second_count));
            REQUIRE(added.has_value());
            REQUIRE(added.value().empty());
            REQUIRE(index.value()->GetNumElements() == base->GetNumElements());
            REQUIRE(index.value()->CheckIdExist(base->GetIds()[first_count]));
            REQUIRE(allocator.AllocationCount() > 0);
        }
        REQUIRE(allocator.AllocatedBytes() == 0);
    });
}

TEST_CASE("(PR) BruteForce Build & ContinueAdd Test With Random Allocator",
          "[ft][build][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceRandomAllocator(resource);
}

TEST_CASE("(Daily) BruteForce Build & ContinueAdd Test With Random Allocator",
          "[ft][build][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceRandomAllocator(resource);
}
