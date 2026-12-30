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

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "build_and_search.h"
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "impl/filter/iterator_filter.h"
#include "index/hgraph/hgraph_test_fixture.h"
#include "inner_string_params.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "typing.h"
#include "vsag/deserialize_reader.h"
#include "vsag/engine.h"
#include "vsag/filter.h"
#include "vsag/options.h"
#include "vsag/resource.h"
#include "vsag/search_request.h"
#include "vsag/serialize_writer.h"

TEST_CASE("(PR) HGraph reasoning query computer count follows raw cell identity",
          "[ft][hgraph][query_computer][reasoning][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t kDim = 16;
    constexpr uint64_t kBaseCount = 200;
    constexpr int64_t kResultSize = 10;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    constexpr const char* kSearchParam = R"({
        "hgraph": {
            "ef_search": 32,
            "parallelism": 1,
            "enable_reorder": true,
            "brute_force_threshold": 0.0
        }
    })";

    struct TestCase {
        const char* quantization;
        const char* reorder_source;
        uint64_t expected_count;
    };
    const TestCase test_cases[] = {
        {"sq8", "base", 2},
        {"sq8,sq8,memory_io", "precise", 3},
        {"sq8,fp32,memory_io", "precise", 2},
    };

    for (const auto& test_case : test_cases) {
        DYNAMIC_SECTION("quantization=" << test_case.quantization
                                        << ", reorder_source=" << test_case.reorder_source) {
            auto param = fixtures::MakeHGraphQueryComputerCountParam(
                test_case.quantization, test_case.reorder_source, true, 4, graph_type);
            auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
            auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(kDim, kBaseCount, "l2");
            TestIndex::TestBuildIndex(index, dataset, true);
            auto query = fixtures::get_one_query(dataset->query_, 0);

            vsag::SearchRequest request;
            request.topk_ = kResultSize;
            request.params_str_ = kSearchParam;
            request.query_ = query;
            request.expected_labels_ = {dataset->base_->GetIds()[0]};

            auto result = index->SearchWithRequest(request);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() > 0);
            REQUIRE_FALSE(result.value()->GetReasoning().empty());
            auto values = result.value()->GetStatistics({"query_computer_count"});
            REQUIRE(values.size() == 1);
            REQUIRE(std::stoull(values.front()) == test_case.expected_count);
        }
    }
}

namespace {

// The returned dataset keeps the borrowed first base row alive for the query.
auto
BuildReasoningScenario(int64_t dim = 16, uint64_t count = 256) {
    using namespace fixtures;
    constexpr auto metric = "l2";
    fixtures::HGraphTestIndex::HGraphBuildParam build_param(metric, dim, "fp32");
    const auto param = fixtures::HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(fixtures::HGraphTestIndex::name, param, true);
    auto dataset = fixtures::HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    return std::make_tuple(index, dataset, query);
}

}  // namespace

TEST_CASE("(PR) HGraph SearchWithRequest Reasoning", "[ft][hgraph][pr]") {
    using namespace fixtures;

    auto [index, dataset, query] = BuildReasoningScenario();

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 32, false);
    req.query_ = query;
    req.expected_labels_ = {dataset->base_->GetIds()[0]};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["routing"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations"].GetUint64() ==
            statistics["distance_evaluations_by_phase"]["routing"].GetUint64() +
                statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() +
                statistics["distance_evaluations_by_phase"]["rerank"].GetUint64());

    const auto reject_all = std::make_shared<RejectAllFilter>();
    vsag::IteratorContext* iter_ctx = nullptr;
    auto iterator_result =
        index->KnnSearch(req.query_, req.topk_, req.params_str_, reject_all, iter_ctx, false);
    std::unique_ptr<vsag::IteratorContext> iterator_context(iter_ctx);
    REQUIRE(iterator_result.has_value());
    REQUIRE(iterator_result.value()->GetDim() == 0);
    auto iterator_statistics = vsag::JsonType::Parse(iterator_result.value()->GetStatistics());
    REQUIRE(iterator_statistics["distance_evaluations"].GetUint64() > 0);
    REQUIRE(iterator_statistics["distance_evaluations"].GetUint64() ==
            iterator_statistics["distance_evaluations_by_phase"]["routing"].GetUint64() +
                iterator_statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() +
                iterator_statistics["distance_evaluations_by_phase"]["rerank"].GetUint64());
    REQUIRE(iterator_statistics["complete"].GetBool());
    iterator_context.reset();

    auto filtered_request = req;
    filtered_request.enable_filter_ = true;
    filtered_request.filter_ = reject_all;

    auto empty_result = index->SearchWithRequest(filtered_request);
    REQUIRE(empty_result.has_value());
    REQUIRE(empty_result.value()->GetDim() == 0);
    REQUIRE_FALSE(empty_result.value()->GetReasoning().empty());
    REQUIRE(empty_result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(empty_result.value()->GetReasoning().find("diagnosis") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Found Verification", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    auto [index, dataset, query] = BuildReasoningScenario();

    vsag::SearchRequest req;
    req.topk_ = 10;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req.query_ = query;

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    int64_t found_label = ids[0];

    req.expected_labels_ = {found_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("1/1") != std::string::npos);
    REQUIRE(reasoning.find("0 missed") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Multiple Labels Mixed", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    auto [index, dataset, query] = BuildReasoningScenario();

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req.query_ = query;

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    int64_t found_label = ids[0];
    int64_t unlikely_label = dataset->base_->GetNumElements() + 99999;

    req.expected_labels_ = {found_label, unlikely_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("expected_analysis") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Does Not Affect Results", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    auto [index, dataset, query] = BuildReasoningScenario();

    vsag::SearchRequest req_without;
    req_without.topk_ = 10;
    req_without.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req_without.query_ = query;

    auto result_without = index->SearchWithRequest(req_without);
    REQUIRE(result_without.has_value());
    REQUIRE(result_without.value()->GetDim() > 0);

    auto req_with = req_without;
    req_with.expected_labels_ = {result_without.value()->GetIds()[0]};

    auto result_with = index->SearchWithRequest(req_with);
    REQUIRE(result_with.has_value());
    REQUIRE(result_with.value()->GetDim() == result_without.value()->GetDim());

    auto dim_without = result_without.value()->GetDim();
    for (int64_t i = 0; i < dim_without; ++i) {
        REQUIRE(result_with.value()->GetIds()[i] == result_without.value()->GetIds()[i]);
        REQUIRE(result_with.value()->GetDistances()[i] ==
                result_without.value()->GetDistances()[i]);
    }
}

TEST_CASE("(PR) HGraph Reasoning Empty Expected Labels", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    auto [index, dataset, query] = BuildReasoningScenario();

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 32, false);
    req.query_ = query;
    req.expected_labels_ = {};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Zero Overhead When Disabled", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    const auto scenario = BuildReasoningScenario(64, 1000);
    const auto& index = std::get<0>(scenario);
    const auto& query = std::get<2>(scenario);

    constexpr uint64_t warmup_rounds = 20;
    constexpr uint64_t measure_rounds = 20;
    constexpr uint64_t measure_samples = 7;
    // CI runs this test beside six other functional-test processes. Alternating the order and
    // taking the median prevents one scheduler interruption from looking like request overhead.

    constexpr int64_t topk = 10;
    const auto search_params = fmt::format(fixtures::search_param_tmp, 100, false);

    vsag::SearchRequest req_no_reasoning;
    req_no_reasoning.topk_ = topk;
    req_no_reasoning.params_str_ = search_params;
    req_no_reasoning.query_ = query;
    req_no_reasoning.expected_labels_ = {};

    for (uint64_t i = 0; i < warmup_rounds; ++i) {
        REQUIRE(index->KnnSearch(query, topk, search_params, vsag::BitsetPtr(nullptr)).has_value());
        REQUIRE(index->SearchWithRequest(req_no_reasoning).has_value());
    }

    auto measure = [&](const auto& search) {
        auto start = std::chrono::steady_clock::now();
        for (uint64_t i = 0; i < measure_rounds; ++i) {
            auto result = search();
            REQUIRE(result.has_value());
        }
        return std::chrono::steady_clock::now() - start;
    };
    auto baseline_search = [&] {
        return index->KnnSearch(query, topk, search_params, vsag::BitsetPtr(nullptr));
    };
    auto no_reasoning_search = [&] { return index->SearchWithRequest(req_no_reasoning); };

    std::vector<double> ratios;
    ratios.reserve(measure_samples);
    for (uint64_t sample = 0; sample < measure_samples; ++sample) {
        std::chrono::steady_clock::duration baseline_duration;
        std::chrono::steady_clock::duration no_reasoning_duration;
        if (sample % 2 == 0) {
            baseline_duration = measure(baseline_search);
            no_reasoning_duration = measure(no_reasoning_search);
        } else {
            no_reasoning_duration = measure(no_reasoning_search);
            baseline_duration = measure(baseline_search);
        }
        ratios.push_back(static_cast<double>(no_reasoning_duration.count()) /
                         static_cast<double>(std::max(baseline_duration.count(),
                                                      decltype(baseline_duration.count()){1})));
    }

    std::sort(ratios.begin(), ratios.end());
    REQUIRE(ratios[measure_samples / 2] < 1.5);
}
