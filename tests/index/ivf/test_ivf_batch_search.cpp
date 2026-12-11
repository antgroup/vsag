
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

#include <fmt/format.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <vector>

#include "index/ivf/ivf_test_fixture.h"
#include "vsag/vsag.h"

namespace {

// Keep setup shared only between these two tests; their comparison contracts differ.
struct IVFBatchSearchScenario {
    static constexpr int64_t dim = 32;
    static constexpr int64_t base_count = 200;
    static constexpr int64_t topk = 10;
    static constexpr int buckets_count = 10;
    static constexpr int scan_buckets_count = 5;
    static constexpr int build_threads = 2;
    static constexpr auto metric = "l2";

    fixtures::TestDatasetPtr dataset =
        fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);

    vsag::IndexPtr
    BuildIndex() const {
        const auto params =
            fixtures::IVFTestIndex::GenerateIVFBuildParametersString(metric,
                                                                     dim,
                                                                     "fp32",
                                                                     buckets_count,
                                                                     "kmeans",
                                                                     /*use_residual=*/false,
                                                                     /*buckets_per_data=*/1,
                                                                     /*use_attr_filter=*/false,
                                                                     build_threads);
        INFO(params);
        auto created = vsag::Factory::CreateIndex("ivf", params);
        REQUIRE(created.has_value());
        auto index = created.value();
        REQUIRE(index->Build(dataset->base_).has_value());
        return index;
    }

    // Borrow contiguous rows from the scenario dataset, which outlives each request.
    vsag::SearchRequest
    Request(int64_t first_row, int64_t num_queries, int parallelism) const {
        REQUIRE(first_row >= 0);
        REQUIRE(num_queries > 0);
        REQUIRE(num_queries <= dataset->base_->GetNumElements() - first_row);
        const auto* vectors = dataset->base_->GetFloat32Vectors() + first_row * dim;
        vsag::SearchRequest request;
        request.query_ = vsag::Dataset::Make()
                             ->NumElements(num_queries)
                             ->Dim(dim)
                             ->Float32Vectors(vectors)
                             ->Owner(false);
        request.topk_ = topk;
        request.params_str_ =
            fmt::format(R"({{"ivf":{{"scan_buckets_count":{},"parallelism":{}}}}})",
                        scan_buckets_count,
                        parallelism);
        return request;
    }
};

void
AccumulateSingleQueryStatistics(nlohmann::json& expected, const nlohmann::json& statistics) {
    for (const auto& field : statistics.items()) {
        if (field.key() == "is_timeout") {
            expected[field.key()] = expected[field.key()].get<bool>() or field.value().get<bool>();
        } else if (field.key() == "complete") {
            expected[field.key()] = expected[field.key()].get<bool>() and field.value().get<bool>();
        } else if (field.value().is_object()) {
            for (const auto& counter : field.value().items()) {
                auto& sum = expected[field.key()][counter.key()];
                sum = (sum.is_null() ? 0 : sum.get<uint64_t>()) + counter.value().get<uint64_t>();
            }
        } else {
            auto& sum = expected[field.key()];
            sum = (sum.is_null() ? 0 : sum.get<uint64_t>()) + field.value().get<uint64_t>();
        }
    }
}

}  // namespace

TEST_CASE("IVF Batch Search Statistics", "[ft][ivf][search_statistics][pr]") {
    const IVFBatchSearchScenario scenario;
    const auto index = scenario.BuildIndex();
    constexpr auto topk = IVFBatchSearchScenario::topk;

    // The build parameters do not depend on either query axis. Keep one index
    // local to this test; each of the four query combinations has a fresh oracle.
    for (const int64_t num_queries : {int64_t{1}, int64_t{2}}) {
        for (const int parallelism : {1, 2}) {
            CAPTURE(num_queries, parallelism);
            // Single searches are the oracle for both ranked results and aggregate statistics.
            std::vector<vsag::DatasetPtr> single_results;
            nlohmann::json expected = {{"is_timeout", false}, {"complete", true}};
            for (int64_t i = 0; i < num_queries; ++i) {
                const auto request = scenario.Request(i, 1, 1);
                auto result = index->SearchWithRequest(request);
                REQUIRE(result.has_value());
                single_results.push_back(result.value());
                auto statistics = nlohmann::json::parse(result.value()->GetStatistics());
                REQUIRE(statistics["distance_evaluations"].get<uint64_t>() > 0);
                AccumulateSingleQueryStatistics(expected, statistics);
            }

            const auto request = scenario.Request(0, num_queries, parallelism);
            auto batch = index->SearchWithRequest(request);
            REQUIRE(batch.has_value());
            REQUIRE(batch.value()->GetNumElements() == num_queries);
            REQUIRE(batch.value()->GetDim() == topk);
            for (int64_t i = 0; i < num_queries; ++i) {
                REQUIRE(single_results[i]->GetDim() == topk);
                for (int64_t j = 0; j < topk; ++j) {
                    CHECK(batch.value()->GetIds()[i * topk + j] == single_results[i]->GetIds()[j]);
                    CHECK(batch.value()->GetDistances()[i * topk + j] ==
                          single_results[i]->GetDistances()[j]);
                }
            }
            auto actual = nlohmann::json::parse(batch.value()->GetStatistics());
            for (const auto& field : expected.items()) {
                CAPTURE(field.key());
                CHECK(actual.at(field.key()) == field.value());
            }
        }
    }
}

TEST_CASE("IVF Batch Search Parallel", "[ft][ivf][pr]") {
    constexpr int64_t num_queries = 4;
    constexpr auto topk = IVFBatchSearchScenario::topk;
    const IVFBatchSearchScenario scenario;
    const auto index = scenario.BuildIndex();

    // Batched queries are a public capability and must be discoverable by callers.
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_SEARCH));

    const auto serial_request = scenario.Request(0, num_queries, 1);
    auto serial_result = index->SearchWithRequest(serial_request);
    REQUIRE(serial_result.has_value());

    const auto parallel_request = scenario.Request(0, num_queries, 2);
    auto parallel_result = index->SearchWithRequest(parallel_request);
    REQUIRE(parallel_result.has_value());

    REQUIRE(serial_result.value()->GetNumElements() == num_queries);
    REQUIRE(parallel_result.value()->GetNumElements() == num_queries);
    REQUIRE(serial_result.value()->GetDim() == topk);
    REQUIRE(parallel_result.value()->GetDim() == topk);

    const auto* serial_ids = serial_result.value()->GetIds();
    const auto* serial_dists = serial_result.value()->GetDistances();
    const auto* parallel_ids = parallel_result.value()->GetIds();
    const auto* parallel_dists = parallel_result.value()->GetDistances();

    for (int64_t i = 0; i < num_queries * topk; ++i) {
        REQUIRE(serial_ids[i] == parallel_ids[i]);
        REQUIRE(serial_dists[i] == parallel_dists[i]);
    }
}
