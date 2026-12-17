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
#include <catch2/generators/catch_generators.hpp>

#include "bruteforce_case_matrix.h"
#include "build_and_search.h"

static void
TestBruteForceBuildAndContinueAdd(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    const BlockSizeLimitGuard block_size(build_matrix_block_size);
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestContinueAdd(index, dataset, true);
        BruteForceTestIndex::TestGeneral(
            index, dataset, bruteforce_search_param_tmp, config.recall);
    });
}

TEST_CASE("(PR) BruteForce Build & ContinueAdd Test", "[ft][build][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceBuildAndContinueAdd(resource);
}

TEST_CASE("(Daily) BruteForce Build & ContinueAdd Test", "[ft][build][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceBuildAndContinueAdd(resource);
}

static void
TestBruteForceBuild(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestBuildIndex(index, dataset, true);
        for (const auto search_threads : {1, 3}) {
            const auto search_params = fmt::format(R"({{"parallelism": {}}})", search_threads);
            BruteForceTestIndex::TestGeneral(index, dataset, search_params, config.recall);
        }
    });
}

TEST_CASE("(PR) BruteForce Build Test", "[ft][build][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceBuild(resource);
}

TEST_CASE("BruteForce builds and searches dense configurations",
          "[ft][bruteforce][pr][build_search]") {
    using namespace fixtures;
    const auto metric = GENERATE(std::string("l2"), std::string("ip"));
    constexpr uint64_t dim = 24;
    TestBuildAndSearch(
        {BruteForceTestIndex::name,
         BruteForceTestIndex::GenerateBruteForceBuildParametersString(metric, dim, "fp32"),
         "{}",
         dim,
         240,
         metric,
         0.99F});
}

TEST_CASE("(Daily) BruteForce Build Test", "[ft][build][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceBuild(resource);
}

static void
TestBruteForceAdd(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestAddIndex(index, dataset, true);
        if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
            BruteForceTestIndex::TestGeneral(
                index, dataset, bruteforce_search_param_tmp, config.recall);
        }
    });
}

TEST_CASE("(PR) BruteForce Add Test", "[ft][build][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceAdd(resource);
}

TEST_CASE("(Daily) BruteForce Add Test", "[ft][build][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceAdd(resource);
}

static void
TestBruteForceConcurrentAdd(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestConcurrentAdd(index, dataset, true);
        if (index->CheckFeature(vsag::SUPPORT_ADD_CONCURRENT)) {
            BruteForceTestIndex::TestGeneral(
                index, dataset, bruteforce_search_param_tmp, config.recall);
        }
    });
}

TEST_CASE("(PR) BruteForce Concurrent Add Test", "[ft][build][bruteforce][concurrent][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceConcurrentAdd(resource);
}

TEST_CASE("(Daily) BruteForce Concurrent Add Test", "[ft][build][bruteforce][concurrent][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceConcurrentAdd(resource);
}

static void
TestBruteForceDuplicateBuild(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestDuplicateAdd(index, dataset);
        BruteForceTestIndex::TestGeneral(
            index, dataset, bruteforce_search_param_tmp, config.recall);
    });
}

TEST_CASE("(PR) BruteForce Duplicate Build Test", "[ft][build][duplicate][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceDuplicateBuild(resource);
}

TEST_CASE("(Daily) BruteForce Duplicate Build Test", "[ft][build][duplicate][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceDuplicateBuild(resource);
}
