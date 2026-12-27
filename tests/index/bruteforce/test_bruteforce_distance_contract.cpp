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

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <iterator>
#include <thread>

#include "bruteforce_case_matrix.h"

static void
TestBruteForceCalcDistanceById(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    const std::string quantizer = "fp32";
    for (const auto& metric : resource->metric_types) {
        for (const auto dim : resource->dims) {
            const BlockSizeLimitGuard block_size(build_matrix_block_size);
            const BruteForceBuildConfig config{metric, dim, quantizer, 0.0F};
            auto dataset = config.MakeDataset();
            auto index = config.CreateIndex();
            TestIndex::TestBuildIndex(index, dataset, true);
            TestIndex::TestCalcDistanceById(index, dataset);
            TestIndex::TestMultiQueryBatchCalcDistanceById(index, dataset, 1e-5, true);
            TestIndex::TestCalcDistanceByIdAfterRemove(index, dataset);
        }
    }
}

TEST_CASE("(PR) BruteForce GetDistance By ID Test", "[ft][distance][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceCalcDistanceById(resource);
}

TEST_CASE("(Daily) BruteForce GetDistance By ID Test", "[ft][distance][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceCalcDistanceById(resource);
}

TEST_CASE("BruteForce dense native distance contract", "[distance_contract]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 64;
    constexpr int64_t query_count = 2;
    constexpr int64_t candidates_per_query = 3;
    constexpr int64_t topk = 2;
    constexpr int64_t missing_label = -999;
    for (const auto* quantizer : {"fp32", "sq8"}) {
        auto param =
            BruteForceTestIndex::GenerateBruteForceBuildParametersString("l2", dim, quantizer);
        auto created = vsag::Factory::CreateIndex("brute_force", param);
        REQUIRE(created.has_value());
        auto index = created.value();
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID));
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));
        std::vector<float> values(base_count * dim);
        std::vector<int64_t> labels(base_count);
        std::vector<std::string> paths(base_count, "a/b");
        for (int64_t i = 0; i < base_count; ++i) {
            labels[i] = 100 + i;
            for (int64_t j = 0; j < dim; ++j) {
                values[i * dim + j] = static_cast<float>((i + j) % 23) / 23.0F;
            }
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(base_count)
                        ->Dim(dim)
                        ->Ids(labels.data())
                        ->Float32Vectors(values.data())
                        ->Paths(paths.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).has_value());
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(values.data())
                         ->Owner(false);
        auto batch_query = vsag::Dataset::Make()
                               ->NumElements(query_count)
                               ->Dim(dim)
                               ->Float32Vectors(values.data())
                               ->Owner(false);
        int64_t candidates[] = {
            labels[1], missing_label, labels[0], labels[1], labels[0], missing_label};
        static_assert(std::size(candidates) == query_count * candidates_per_query);
        for (bool precise : {false, true}) {
            auto raw = index->CalcDistanceById(values.data(), labels[1], precise);
            auto native = index->CalcDistanceById(query, labels[1], precise);
            REQUIRE(raw.has_value());
            REQUIRE(native.has_value());
            REQUIRE(std::abs(raw.value() - native.value()) < 1e-5F);
            auto batch =
                index->CalcDistancesById(batch_query, candidates, candidates_per_query, precise);
            REQUIRE(batch.has_value());
            REQUIRE(batch.value()->GetNumElements() == query_count);
            REQUIRE(batch.value()->GetDim() == candidates_per_query);
            REQUIRE(std::abs(batch.value()->GetDistances()[0] - raw.value()) < 1e-5F);
            REQUIRE(std::isnan(batch.value()->GetDistances()[1]));
            REQUIRE(batch.value()->GetValids() != nullptr);
            REQUIRE_FALSE(batch.value()->GetValids()[1]);
            REQUIRE(batch.value()->GetValids()[0]);
            auto top = index->CalcDistancesById(
                batch_query, candidates, candidates_per_query, precise, topk);
            REQUIRE(top.has_value());
            REQUIRE(top.value()->GetDim() == topk);
            for (int64_t i = 0; i < query_count * topk; ++i) {
                REQUIRE(top.value()->GetIds()[i] != missing_label);
            }
        }
    }
}

TEST_CASE("BruteForce valid minus-one distance sorts before missing IDs", "[distance_contract]") {
    auto param =
        fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString("ip", 1, "fp32");
    auto created = vsag::Factory::CreateIndex("brute_force", param);
    REQUIRE(created.has_value());
    auto index = created.value();
    float vector = 2.0F;
    int64_t label = 42;
    auto data =
        vsag::Dataset::Make()->NumElements(1)->Dim(1)->Float32Vectors(&vector)->Ids(&label)->Owner(
            false);
    REQUIRE(index->Build(data).has_value());
    float query_value = 1.0F;
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(1)->Float32Vectors(&query_value)->Owner(false);
    auto single = index->CalcDistanceById(query, label);
    REQUIRE(single.has_value());
    REQUIRE(single.value() == -1.0F);
    int64_t candidates[] = {-999, label};
    auto top = index->CalcDistancesById(query, candidates, 2, true, 1);
    REQUIRE(top.has_value());
    REQUIRE(top.value()->GetIds()[0] == label);
    REQUIRE(top.value()->GetDistances()[0] == -1.0F);
    REQUIRE(top.value()->GetValids() != nullptr);
    REQUIRE(top.value()->GetValids()[0]);
}

TEST_CASE("BruteForce distance stays consistent during force removal",
          "[distance_contract][concurrent][brute_force]") {
    constexpr int64_t dim = 16;
    auto param =
        fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString("l2", dim, "fp32");
    auto made = vsag::Factory::CreateIndex("brute_force", param);
    REQUIRE(made.has_value());
    auto index = made.value();
    constexpr int64_t count = 512;
    std::vector<float> values(count * dim);
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i;
        for (int64_t j = 0; j < dim; ++j) values[i * dim + j] = static_cast<float>(i);
    }
    auto base = vsag::Dataset::Make()
                    ->Owner(false)
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(labels.data())
                    ->Float32Vectors(values.data());
    REQUIRE(index->Build(base).has_value());
    std::atomic<bool> start{false};
    std::atomic<bool> failed{false};
    std::thread reader([&] {
        while (!start.load()) std::this_thread::yield();
        for (int64_t pass = 0; pass < 8; ++pass) {
            for (int64_t i = 0; i < count; ++i) {
                auto distance = index->CalcDistanceById(values.data() + i * dim, labels[i]);
                // A label removed concurrently is reported as INVALID_ARGUMENT.
                if (!distance.has_value()) {
                    if (distance.error().type != vsag::ErrorType::INVALID_ARGUMENT) {
                        failed.store(true);
                    }
                } else if (distance.value() != 0.0F) {
                    failed.store(true);
                }
            }
        }
    });
    start.store(true);
    bool removed = true;
    for (int64_t i = 0; i < count; ++i) {
        auto result = index->Remove(labels[i], vsag::RemoveMode::FORCE_REMOVE);
        if (!result.has_value())
            removed = false;
    }
    reader.join();
    REQUIRE(removed);
    REQUIRE_FALSE(failed.load());
    REQUIRE(index->GetNumElements() == 0);
}
