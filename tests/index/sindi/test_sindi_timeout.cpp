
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
#include <nlohmann/json.hpp>

#include "framework/daily_test_plan.h"
#include "sindi_test_fixture.h"
#include "vsag/engine.h"
#include "vsag/search_resource.h"

using fixtures::BorrowFirstSparseQuery;

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Timeout Search",
                             "[ft][sindi][timeout][pr]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
    param.use_reorder = false;
    auto build_param =
        nlohmann::json::parse(fixtures::SINDITestIndex::GenerateBuildParameter(param));
    build_param["index_param"]["immutable"] = true;
    vsag::Resource common(vsag::Engine::CreateDefaultAllocator(), nullptr);
    vsag::SearchResourceOptions queryOptions;
    queryOptions.max_background_workers = 15;
    vsag::SearchResource resources(common, queryOptions);
    vsag::Engine engine(&resources);
    auto created = engine.CreateIndex(param.Name(), build_param.dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);

    auto query = BorrowFirstSparseQuery(dataset->base_);

    constexpr int64_t topk = 5;
    constexpr float radius = 100.0F;
    constexpr int64_t immediate_deadline_ms = 0;
    constexpr int64_t generous_deadline_ms = 60000;
    const auto deadline_params = [](int64_t timeout_ms, bool parallel) {
        auto params = nlohmann::json::parse(search_param);
        auto& sindi = params["sindi"];
        sindi["timeout_ms"] = timeout_ms;
        if (parallel) {
            sindi["window_parallelism"] = 2;
        }
        return params.dump();
    };
    const auto timeout_param = deadline_params(immediate_deadline_ms, false);
    auto result = index->KnnSearch(query, topk, timeout_param);
    REQUIRE(result.has_value());
    auto stats = result.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "true");

    // Test without timeout — should complete normally
    result = index->KnnSearch(query, topk, fixtures::SINDITestIndex::search_param);
    REQUIRE(result.has_value());
    stats = result.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");

    const auto parallel_timeout_param = deadline_params(immediate_deadline_ms, true);
    const auto generous_parallel = deadline_params(generous_deadline_ms, true);
    const auto strategy_key = param.v2 ? "sindi_v2_strategy" : "sindi_strategy";
    const auto strategy = param.v2 ? "partition_search" : "accel_v1";
    auto parallel = index->KnnSearch(query, topk, generous_parallel);
    REQUIRE(parallel.has_value());
    REQUIRE(parallel.value()->GetDim() == topk);
    REQUIRE(nlohmann::json::parse(parallel.value()->GetStatistics())[strategy_key] == strategy);
    parallel = index->KnnSearch(query, topk, parallel_timeout_param);
    REQUIRE_FALSE(parallel.has_value());
    REQUIRE(parallel.error().type == vsag::ErrorType::INTERNAL_ERROR);
    REQUIRE(parallel.error().message.find("deadline") != std::string::npos);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = topk;
    request.params_str_ = generous_parallel;
    auto parallel_request = index->SearchWithRequest(request);
    REQUIRE(parallel_request.has_value());
    REQUIRE(parallel_request.value()->GetDim() == topk);
    REQUIRE(nlohmann::json::parse(parallel_request.value()->GetStatistics())[strategy_key] ==
            strategy);
    request.params_str_ = parallel_timeout_param;
    parallel_request = index->SearchWithRequest(request);
    REQUIRE_FALSE(parallel_request.has_value());
    REQUIRE(parallel_request.error().type == vsag::ErrorType::INTERNAL_ERROR);
    REQUIRE(parallel_request.error().message.find("deadline") != std::string::npos);

    auto range = index->RangeSearch(query, radius, timeout_param, topk);
    REQUIRE(range.has_value());
    stats = range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "true");
    // Cooperative timeout may retain results from the current window.
    REQUIRE(range.value()->GetDim() <= topk);

    auto parallel_range = index->RangeSearch(query, radius, parallel_timeout_param, topk);
    REQUIRE_FALSE(parallel_range.has_value());

    auto normal_range =
        index->RangeSearch(query, radius, fixtures::SINDITestIndex::search_param, topk);
    REQUIRE(normal_range.has_value());
    stats = normal_range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");
    REQUIRE(normal_range.value()->GetDim() > 0);

    const auto generous_param = deadline_params(generous_deadline_ms, false);
    range = index->RangeSearch(query, radius, generous_param, topk);
    REQUIRE(range.has_value());
    stats = range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");
    REQUIRE(range.value()->GetDim() == normal_range.value()->GetDim());
    for (int64_t i = 0; i < normal_range.value()->GetDim(); ++i) {
        REQUIRE(range.value()->GetIds()[i] == normal_range.value()->GetIds()[i]);
        REQUIRE(range.value()->GetDistances()[i] == normal_range.value()->GetDistances()[i]);
    }
}
