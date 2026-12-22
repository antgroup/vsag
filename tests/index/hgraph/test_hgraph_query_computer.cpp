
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
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "allocator/memory_record_allocator.h"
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

namespace {

struct HGraphQueryComputerInput {
    static constexpr int64_t dim = 16;
    // The fixed level RNG samples route-layer nodes within this prefix.
    static constexpr uint64_t base_count = 200;
    static constexpr int64_t result_size = 10;

    std::string
    BuildParameters(bool precise_reorder, int build_threads, const std::string& graph_type) const {
        return fixtures::MakeHGraphQueryComputerCountParam(
            precise_reorder ? "fp32,fp32,memory_io" : "fp32",
            precise_reorder ? "precise" : "base",
            false,
            build_threads,
            graph_type);
    }

    static std::string
    SearchParameters(int parallelism, float brute_force_threshold = 0.0F) {
        return nlohmann::json{{"hgraph",
                               {{"ef_search", 32},
                                {"parallelism", parallelism},
                                {"enable_reorder", true},
                                {"brute_force_threshold", brute_force_threshold}}}}
            .dump();
    }

    const fixtures::TestDatasetPtr dataset =
        fixtures::HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
};

}  // namespace

TEST_CASE("(PR) HGraph query computer count follows cell identity",
          "[ft][hgraph][query_computer][pipnn][pr]") {
    using namespace fixtures;
    const HGraphQueryComputerInput input;
    constexpr auto kResultSize = HGraphQueryComputerInput::result_size;
    const bool precise_reorder = GENERATE(false, true);
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    INFO(fmt::format("reorder_source={}", precise_reorder ? "precise" : "base"));

    CAPTURE(graph_type, precise_reorder);
    const auto param = input.BuildParameters(precise_reorder, /*build_threads=*/4, graph_type);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    const auto& dataset = input.dataset;
    TestIndex::TestBuildIndex(index, dataset, true);
    auto query = fixtures::get_one_query(dataset->query_, 0);

    const auto kSearchParam = input.SearchParameters(1);
    const auto kParallelSearchParam = input.SearchParameters(4);
    const auto kBruteForceSearchParam = input.SearchParameters(1, /*brute_force_threshold=*/1.0F);
    const uint64_t expected_count = precise_reorder ? 2 : 1;
    auto require_count = [](const auto& result, uint64_t expected) {
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() > 0);
        auto values = result.value()->GetStatistics({"query_computer_count"});
        REQUIRE(values.size() == 1);
        REQUIRE(std::stoull(values.front()) == expected);
    };

    auto knn_result = index->KnnSearch(query, kResultSize, kSearchParam);
    require_count(knn_result, expected_count);

    auto range_result =
        index->RangeSearch(query, std::numeric_limits<float>::max(), kSearchParam, kResultSize);
    require_count(range_result, expected_count);

    auto parallel_knn_result = index->KnnSearch(query, kResultSize, kParallelSearchParam);
    require_count(parallel_knn_result, precise_reorder ? 5 : 4);
    auto parallel_stats = vsag::JsonType::Parse(parallel_knn_result.value()->GetStatistics());
    REQUIRE(parallel_stats["parallel_search_fallback_count"].GetInt() == 0);

    auto brute_force_result = index->KnnSearch(query, kResultSize, kBruteForceSearchParam);
    require_count(brute_force_result, expected_count);

    vsag::SearchRequest reasoning_request;
    reasoning_request.topk_ = kResultSize;
    reasoning_request.params_str_ = kSearchParam;
    reasoning_request.query_ = query;
    reasoning_request.expected_labels_.assign(1, dataset->base_->GetIds()[0]);
    auto reasoning_result = index->SearchWithRequest(reasoning_request);
    require_count(reasoning_result, expected_count);
    REQUIRE_FALSE(reasoning_result.value()->GetReasoning().empty());

    vsag::FilterPtr filter = nullptr;
    vsag::IteratorContext* iter_ctx = nullptr;
    auto first_page = index->KnnSearch(query, kResultSize, kSearchParam, filter, iter_ctx, false);
    require_count(first_page, expected_count);
    auto second_page = index->KnnSearch(query, kResultSize, kSearchParam, filter, iter_ctx, false);
    require_count(second_page, expected_count);
    delete iter_ctx;

    auto reject_all_filter = std::make_shared<RejectAllFilter>();
    vsag::IteratorContext* empty_iter_ctx = nullptr;
    auto empty_page = index->KnnSearch(
        query, kResultSize, kSearchParam, reject_all_filter, empty_iter_ctx, false);
    REQUIRE(empty_page.has_value());
    REQUIRE(empty_page.value()->GetDim() == 0);
    auto empty_page_stats = vsag::JsonType::Parse(empty_page.value()->GetStatistics());
    REQUIRE(empty_page_stats.Contains("query_computer_count"));
    REQUIRE(empty_page_stats["query_computer_count"].GetInt() ==
            static_cast<int64_t>(expected_count));
    delete empty_iter_ctx;
}

TEST_CASE("(PR) HGraph parallel search falls back without an executor",
          "[ft][hgraph][parallel_fallback][pipnn][pr]") {
    using namespace fixtures;
    const HGraphQueryComputerInput input;
    constexpr auto kResultSize = HGraphQueryComputerInput::result_size;
    const bool precise_reorder = GENERATE(false, true);
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    INFO(fmt::format("reorder_source={}", precise_reorder ? "precise" : "base"));

    CAPTURE(graph_type, precise_reorder);
    const auto param = input.BuildParameters(precise_reorder, /*build_threads=*/1, graph_type);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    const auto& dataset = input.dataset;
    TestIndex::TestBuildIndex(index, dataset, true);
    auto query = fixtures::get_one_query(dataset->query_, 0);

    const auto kSerialSearchParam = input.SearchParameters(1);
    const auto kParallelSearchParam = input.SearchParameters(4);
    const uint64_t expected_computer_count = precise_reorder ? 2 : 1;
    auto require_fallback = [expected_computer_count](const auto& result) {
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() > 0);
        auto values = result.value()->GetStatistics(
            {"parallel_search_fallback_count", "query_computer_count"});
        REQUIRE(values.size() == 2);
        REQUIRE(std::stoull(values[0]) == 1);
        REQUIRE(std::stoull(values[1]) == expected_computer_count);
    };

    auto serial_result = index->KnnSearch(query, kResultSize, kSerialSearchParam);
    auto fallback_result = index->KnnSearch(query, kResultSize, kParallelSearchParam);
    require_fallback(fallback_result);
    REQUIRE(serial_result.has_value());
    REQUIRE(serial_result.value()->GetDim() == fallback_result.value()->GetDim());
    for (int64_t i = 0; i < serial_result.value()->GetDim(); ++i) {
        REQUIRE(serial_result.value()->GetIds()[i] == fallback_result.value()->GetIds()[i]);
        REQUIRE(serial_result.value()->GetDistances()[i] ==
                fallback_result.value()->GetDistances()[i]);
    }

    auto range_result = index->RangeSearch(
        query, std::numeric_limits<float>::max(), kParallelSearchParam, kResultSize);
    require_fallback(range_result);

    vsag::FilterPtr filter = nullptr;
    vsag::IteratorContext* iter_ctx = nullptr;
    auto iterator_result =
        index->KnnSearch(query, kResultSize, kParallelSearchParam, filter, iter_ctx, false);
    require_fallback(iterator_result);
    delete iter_ctx;

    auto binary_set = index->Serialize();
    REQUIRE(binary_set.has_value());
    auto reloaded = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto deserialize_result = reloaded->Deserialize(binary_set.value());
    REQUIRE(deserialize_result.has_value());
    auto reloaded_result = reloaded->KnnSearch(query, kResultSize, kParallelSearchParam);
    require_fallback(reloaded_result);
}
