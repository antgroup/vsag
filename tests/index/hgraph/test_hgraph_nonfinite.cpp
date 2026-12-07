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

namespace {

std::string
NonFiniteBuildParams(const char* metric, int64_t dim) {
    return fmt::format(R"({{
        "dtype":"float32", "metric_type":"{}", "dim":{},
        "index_param":{{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false}}
    }})",
                       metric,
                       dim);
}

}  // namespace

TEST_CASE("(PR) HGraph ignores non-finite entry distances",
          "[ft][hgraph][threshold][nonfinite][pipnn][pr]") {
    constexpr int64_t dim = 1;
    const auto params = NonFiniteBuildParams("l2", dim);
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", fixtures::WithHGraphGraphType(params, graph_type))
            .value();
    std::vector<float> vectors = {0.0F, std::numeric_limits<float>::max()};
    std::vector<int64_t> ids = {0, 1};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(dim)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const auto search_params = R"({"hgraph":{"ef_search":8}})";
    float overflow_query_value = std::numeric_limits<float>::max();
    auto overflow_query = vsag::Dataset::Make();
    overflow_query->NumElements(1)->Dim(dim)->Float32Vectors(&overflow_query_value)->Owner(false);
    auto overflow_result = index->KnnSearch(overflow_query, 1, search_params);
    REQUIRE(overflow_result.has_value());
    REQUIRE(overflow_result.value()->GetDim() == 1);
    REQUIRE(overflow_result.value()->GetIds()[0] == 1);
    REQUIRE(overflow_result.value()->GetDistances()[0] == 0.0F);

    float nan_query_value = std::numeric_limits<float>::quiet_NaN();
    auto nan_query = vsag::Dataset::Make();
    nan_query->NumElements(1)->Dim(dim)->Float32Vectors(&nan_query_value)->Owner(false);
    auto nan_result = index->KnnSearch(nan_query, 1, search_params);
    REQUIRE(nan_result.has_value());
    for (int64_t i = 0; i < nan_result.value()->GetDim(); ++i) {
        REQUIRE(std::isfinite(nan_result.value()->GetDistances()[i]));
    }
}

TEST_CASE("(PR) HGraph filters non-finite candidates before threshold selection",
          "[ft][hgraph][threshold][nonfinite][pr]") {
    constexpr int64_t dim = 1;
    const auto params = NonFiniteBuildParams("ip", dim);
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(dim)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    float query_value = std::numeric_limits<float>::max();
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(&query_value)->Owner(false);
    const auto graph_search = R"({"threshold":1.0,"hgraph":{"ef_search":1}})";
    auto brute_force_search = vsag::JsonType::Parse(graph_search);
    brute_force_search["hgraph"]["brute_force_threshold"].SetDouble(1.0);
    auto result = index->KnnSearch(query, 1, graph_search);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);

    auto brute_result = index->KnnSearch(query, 1, brute_force_search.Dump());
    REQUIRE(brute_result.has_value());
    REQUIRE(brute_result.value()->GetDim() == 1);
    REQUIRE(brute_result.value()->GetIds()[0] == 20);
    REQUIRE(brute_result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE("(PR) HGraph continues below an unrankable route seed",
          "[ft][hgraph][threshold][nonfinite][route][pr]") {
    constexpr int64_t dim = 2;
    const auto params = NonFiniteBuildParams("ip", dim);
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    const auto max = std::numeric_limits<float>::max();
    const auto min = std::numeric_limits<float>::min();
    std::vector<float> vectors = {max, -max, 0.0F, min};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(dim)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> query_vector = {max, max};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);
    const auto search_params = R"({"hgraph":{"ef_search":2},"threshold":0.0})";

    auto result = index->KnnSearch(query, 1, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(std::isfinite(result.value()->GetDistances()[0]));

    vsag::IteratorContext* iter_ctx = nullptr;
    auto iterator_result =
        index->KnnSearch(query, 1, search_params, vsag::FilterPtr(nullptr), iter_ctx, false);
    const std::unique_ptr<vsag::IteratorContext> context_owner(iter_ctx);
    REQUIRE(iterator_result.has_value());
    REQUIRE(iterator_result.value()->GetDim() == 1);
    REQUIRE(iterator_result.value()->GetIds()[0] == 20);
    REQUIRE(std::isfinite(iterator_result.value()->GetDistances()[0]));
}

TEST_CASE("(PR) HGraph iterator preserves infinity without threshold",
          "[ft][hgraph][threshold][iterator][nonfinite][pr]") {
    constexpr int64_t dim = 1;
    const auto params = NonFiniteBuildParams("ip", dim);
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {42, 43};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(dim)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    const auto search_params = R"({"hgraph":{"ef_search":8}})";

    vsag::IteratorContext* iter_ctx = nullptr;
    auto ordinary =
        index->KnnSearch(query, 1, search_params, vsag::FilterPtr(nullptr), iter_ctx, false);
    std::unique_ptr<vsag::IteratorContext> ordinary_context(iter_ctx);
    REQUIRE(ordinary.has_value());
    REQUIRE(ordinary.value()->GetDim() == 1);
    REQUIRE(ordinary.value()->GetIds()[0] == ids[0]);
    REQUIRE(std::isinf(ordinary.value()->GetDistances()[0]));
    REQUIRE(ordinary.value()->GetDistances()[0] < 0.0F);
    ordinary_context.reset();

    for (const int64_t thread_count : {1, 2}) {
        const auto params_with_threads = fmt::format(
            R"({{"hgraph":{{"ef_search":8,"parallel_search_thread_count":{}}}}})", thread_count);
        auto range = index->RangeSearch(query, 1.0F, params_with_threads);
        REQUIRE(range.has_value());
        REQUIRE(range.value()->GetDim() == 2);
        REQUIRE(range.value()->GetIds()[0] == ids[0]);
        REQUIRE(std::isinf(range.value()->GetDistances()[0]));
        REQUIRE(range.value()->GetDistances()[0] < 0.0F);
    }

    iter_ctx = nullptr;
    auto threshold = index->KnnSearch(query,
                                      1,
                                      R"({"hgraph":{"ef_search":1},"threshold":1.0})",
                                      vsag::FilterPtr(nullptr),
                                      iter_ctx,
                                      false);
    const std::unique_ptr<vsag::IteratorContext> threshold_context(iter_ctx);
    REQUIRE(threshold.has_value());
    REQUIRE(threshold.value()->GetDim() == 1);
    REQUIRE(threshold.value()->GetIds()[0] == ids[1]);
    REQUIRE(threshold.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE("HGraph build tolerates empty non-finite graph probes",
          "[ft][hgraph][build][nonfinite][pipnn]") {
    constexpr int64_t dim = 64;
    const auto params = NonFiniteBuildParams("l2", dim);
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", fixtures::WithHGraphGraphType(params, graph_type))
            .value();
    constexpr int64_t count = 128;
    std::vector<float> vectors(count * dim, std::numeric_limits<float>::quiet_NaN());
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    std::iota(ids.begin(), ids.end(), count);
    REQUIRE(index->Add(base).has_value());

    std::vector<float> query_vector(dim, 0.0F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);
    for (uint64_t i = 0; i < 4; ++i) {
        auto result = index->KnnSearch(query, 1, R"({"hgraph":{"ef_search":8}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 0);
    }
}

TEST_CASE("HGraph range reorder ignores KNN threshold",
          "[ft][hgraph][range][reorder][threshold][pipnn]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"sq8","precise_quantization_type":"fp32",
        "max_degree":16,"ef_construction":32,"use_reorder":true}
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", fixtures::WithHGraphGraphType(params, graph_type))
            .value();
    std::vector<float> vectors = {0.0F, 1.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = 0.0F;
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&query_vector)->Owner(false);
    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    request.query_ = query;
    request.radius_ = 1.0F;
    request.limited_size_ = 2;
    request.threshold_ = 0.0F;
    request.params_str_ = R"({"hgraph":{"ef_search":8,"enable_reorder":true}})";

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 2);
}

namespace {

// Identical max-valued vectors create duplicate labels with infinite IP distance.
// The caller chooses whether the graph also contains a distinct finite route.
void
CheckNonFiniteDuplicateLabels(std::vector<float> vectors,
                              std::vector<int64_t> labels,
                              const std::set<int64_t>& expected_labels) {
    const auto params = R"({
        "dtype":"float32", "metric_type":"ip", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false,"support_duplicate":true,
        "deduplicate_storage":true}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    auto base = vsag::Dataset::Make()
                    ->NumElements(labels.size())
                    ->Dim(1)
                    ->Ids(labels.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = std::numeric_limits<float>::max();
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&query_vector)->Owner(false);
    constexpr int64_t ef_and_topk = 2;
    for (const int64_t thread_count : {1, 2}) {
        const auto search_params =
            fmt::format(R"({{"hgraph":{{"ef_search":{},"parallel_search_thread_count":{}}}}})",
                        ef_and_topk,
                        thread_count);
        auto result = index->KnnSearch(query, ef_and_topk, search_params);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == ef_and_topk);
        std::set<int64_t> result_ids(result.value()->GetIds(),
                                     result.value()->GetIds() + result.value()->GetDim());
        REQUIRE(result_ids == expected_labels);
        REQUIRE(std::isinf(result.value()->GetDistances()[0]));
        REQUIRE(std::isinf(result.value()->GetDistances()[1]));
    }
}

}  // namespace

TEST_CASE("HGraph returns non-finite duplicate labels within ef",
          "[ft][hgraph][duplicate][nonfinite]") {
    const auto max = std::numeric_limits<float>::max();
    CheckNonFiniteDuplicateLabels({0.0F, max, max}, {10, 20, 30}, {20, 30});
}

TEST_CASE("HGraph returns non-finite duplicate labels at the entry point within ef",
          "[ft][hgraph][duplicate][nonfinite]") {
    // With only the duplicate vector, the expectation is independent of which
    // label owns the entry point (level sampling is platform dependent).
    const auto max = std::numeric_limits<float>::max();
    CheckNonFiniteDuplicateLabels({max, max}, {10, 20}, {10, 20});
}
