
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
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <utility>

#include "algorithm/pyramid/pyramid_build_cache.h"
#include "framework/daily_test_plan.h"
#include "functest.h"
#include "impl/allocator/safe_allocator.h"
#include "index/pyramid/pyramid_scenario_helpers.h"
#include "index/pyramid/pyramid_test_fixture.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/vsag.h"

using pyramid_test::CollectIds;
using pyramid_test::MakeDenseDataset;
using pyramid_test::MakeSingleQuery;
using pyramid_test::PyramidPathBuildInput;

namespace {

uint32_t
SearchAndGetHops(const vsag::IndexPtr& index,
                 const vsag::DatasetPtr& query,
                 int64_t topk,
                 const std::string& search_param) {
    auto result = index->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    const auto hops = result.value()->GetStatistics({"hops"});
    REQUIRE(hops.size() == 1);
    return static_cast<uint32_t>(std::stoul(hops.front()));
}

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid RangeSearch Returns Empty Result",
                             "[ft][pyramid][pipnn]") {
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    PyramidParam pyramid_param;
    pyramid_param.graph_type = graph_type;
    const auto param = GeneratePyramidBuildParametersString("l2", 4, pyramid_param);
    auto index = TestFactory("pyramid", param, true);

    auto base = MakeDenseDataset(
        {{{1.0F, 0.0F, 0.0F, 0.0F}}, {{2.0F, 0.0F, 0.0F, 0.0F}}}, {1, 2}, {"a/d/f", "a/d/f"});
    REQUIRE(index->Build(base).has_value());

    auto query = MakeSingleQuery({10.0F, 0.0F, 0.0F, 0.0F}, "a/d/f");
    auto result = index->RangeSearch(query, 0.0F, GeneratePyramidSearchParametersString(20));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid RangeSearch Preserves Caller Radius",
                             "[ft][search][pyramid][range_radius]") {
    const auto use_reorder = DAILY_GENERATE(true, false);
    CAPTURE(use_reorder);
    PyramidParam pyramid_param;
    pyramid_param.use_reorder = use_reorder;
    // Both code stores are fp32; three points are below index_min_size, so no graph is built.
    const auto param = GeneratePyramidBuildParametersString("l2", 4, pyramid_param);
    auto index = TestFactory("pyramid", param, true);
    auto base = MakeDenseDataset({{{std::sqrt(1.05F), 0.0F, 0.0F, 0.0F}},
                                  {{0.5F, 0.5F, 0.0F, 0.0F}},
                                  {{1.0F, 0.0F, 0.0F, 0.0F}}},
                                 {105, 50, 100},
                                 {"a/d/f", "a/d/f", "a/d/f"});
    REQUIRE(index->Build(base).has_value());
    auto query = MakeSingleQuery({0.0F, 0.0F, 0.0F, 0.0F}, "a/d/f");
    constexpr float radius = 1.0F;
    const auto use_request = DAILY_GENERATE(true, false);
    CAPTURE(use_request);
    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    request.query_ = query;
    request.radius_ = radius;
    request.params_str_ = GeneratePyramidSearchParametersString(20);
    auto result = use_request ? index->SearchWithRequest(request)
                              : index->RangeSearch(query, radius, request.params_str_);
    REQUIRE(result.has_value());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        CAPTURE(result.value()->GetIds()[i]);
        CHECK(result.value()->GetDistances()[i] <= radius);
    }
    REQUIRE(result.value()->GetDim() == 2);
    REQUIRE(CollectIds(result.value()) == std::set<int64_t>{50, 100});
    REQUIRE(result.value()->GetDistances()[0] == 0.5F);
    REQUIRE(result.value()->GetDistances()[1] == radius);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid KnnSearch Expands Ef Search To Topk",
                             "[ft][build][pyramid][pipnn]") {
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {};

    const auto param = GeneratePyramidBuildParametersString("l2", 4, pyramid_param);
    auto index = TestFactory("pyramid", param, true);

    constexpr int64_t data_count = 24;
    constexpr int64_t topk = 20;
    constexpr int64_t ef_search = 5;
    std::vector<std::array<float, 4>> vectors;
    std::vector<int64_t> ids;
    std::vector<std::string> paths;
    vectors.reserve(data_count);
    ids.reserve(data_count);
    paths.reserve(data_count);
    for (int64_t i = 0; i < data_count; ++i) {
        auto value = static_cast<float>(i);
        vectors.push_back({value, value + 1.0F, value + 2.0F, value + 3.0F});
        ids.push_back(1000 + i);
        paths.emplace_back("all");
    }

    auto base = MakeDenseDataset(vectors, ids, paths);
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());

    auto query = MakeSingleQuery(vectors.front(), "all");
    auto search_result =
        index->KnnSearch(query, topk, GeneratePyramidSearchParametersString(ef_search));
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() == topk);

    const auto threshold_params =
        fmt::format(R"({{"threshold": 0.0, "pyramid": {{"ef_search": {}}}}})", ef_search);
    auto threshold_result = index->KnnSearch(query, topk, threshold_params);
    REQUIRE(threshold_result.has_value());
    REQUIRE(threshold_result.value()->GetDim() == 1);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid threshold filters before flat-node pruning",
                             "[ft][search][pyramid][threshold][nonfinite]") {
    PyramidParam pyramid_param;
    pyramid_param.no_build_levels = {};
    const auto param = GeneratePyramidBuildParametersString("ip", 4, pyramid_param);
    auto index = TestFactory("pyramid", param, true);

    std::vector<std::array<float, 4>> vectors = {
        {std::numeric_limits<float>::max(), 0.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F, 0.0F}};
    std::vector<int64_t> ids = {10, 20};
    std::vector<std::string> paths = {"all", "all"};
    REQUIRE(index->Build(MakeDenseDataset(vectors, ids, paths)).has_value());

    std::array<float, 4> query_vector = {std::numeric_limits<float>::max(), 0.0F, 0.0F, 0.0F};
    auto query = MakeSingleQuery(query_vector, "all");
    auto ordinary = index->KnnSearch(query, 2, R"({"pyramid":{"ef_search":2}})");
    REQUIRE(ordinary.has_value());
    REQUIRE(ordinary.value()->GetDim() == 2);
    CAPTURE(ordinary.value()->GetDistances()[0], ordinary.value()->GetDistances()[1]);
    auto result = index->KnnSearch(query, 1, R"({"threshold":1.0,"pyramid":{"ef_search":1}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid No Path Test",
                             "[ft][build][pyramid][pipnn]") {
    auto metric_type = DAILY_GENERATE("l2");
    std::string base_quantization_str = DAILY_GENERATE("fp32");
    const std::string name = "pyramid";
    constexpr int search_ef = 100;
    constexpr int statistics_ef = 1;
    constexpr int statistics_hops_limit = 2;
    const auto search_param = GeneratePyramidSearchParametersString(search_ef);
    const auto with_hops_limit = [](int ef, int limit) {
        return fmt::format(R"({{"pyramid":{{"ef_search":{},"hops_limit":{}}}}})", ef, limit);
    };
    const auto search_param_with_hops_limit = with_hops_limit(search_ef, 200);
    const auto search_param_invalid_hops_limit = with_hops_limit(search_ef, 50);
    const auto search_param_for_hops_statistics =
        with_hops_limit(statistics_ef, statistics_hops_limit);
    const auto search_param_without_hops_limit_for_statistics =
        fmt::format(R"({{"pyramid":{{"ef_search":{}}}}})", statistics_ef);
    const auto search_param_ignored_hops_limit_for_statistics = with_hops_limit(statistics_ef, 1);
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    std::vector<std::vector<int>> tmp_levels = {{1, 2}, {0, 1, 2}};
    for (auto& dim : dims) {
        for (const auto& level : tmp_levels) {
            INFO(fmt::format("metric_type={}, dim={}, no_build_levels={}",
                             metric_type,
                             dim,
                             fmt::join(level, ",")));
            pyramid_param.no_build_levels = level;
            auto param = GeneratePyramidBuildParametersString(metric_type, dim, pyramid_param);
            auto index = TestFactory(name, param, true);
            const auto pooled =
                pool.GetDatasetAndCreate(dim, base_count, metric_type, /*with_path=*/false);
            // The pool shares one query descriptor across all three search modes.
            // Borrow its data but omit paths without mutating the pooled descriptor.
            auto dataset = std::make_shared<fixtures::TestDataset>(*pooled);
            const auto& source = pooled->query_;
            auto pathless_query = vsag::Dataset::Make()
                                      ->NumElements(source->GetNumElements())
                                      ->Dim(source->GetDim())
                                      ->Ids(source->GetIds())
                                      ->Float32Vectors(source->GetFloat32Vectors())
                                      ->AttributeSets(source->GetAttributeSets())
                                      ->Owner(false);
            REQUIRE(pathless_query->GetPaths() == nullptr);
            dataset->query_ = pathless_query;
            dataset->filter_query_ = pathless_query;
            dataset->range_query_ = pathless_query;
            TestContinueAdd(index, dataset, true);
            auto has_root = level[0] != 0;
            TestKnnSearch(index, dataset, search_param, 0.94, has_root);
            if (has_root) {
                TestKnnSearch(index, dataset, search_param_with_hops_limit, 0.9, true);
                TestKnnSearch(index, dataset, search_param_invalid_hops_limit, 0.94, true);

                auto query = fixtures::get_one_query(dataset->query_, 0);
                const auto unlimited_hops = SearchAndGetHops(
                    index, query, dataset->top_k, search_param_without_hops_limit_for_statistics);
                const auto limited_hops = SearchAndGetHops(
                    index, query, dataset->top_k, search_param_for_hops_statistics);
                const auto ignored_hops = SearchAndGetHops(
                    index, query, dataset->top_k, search_param_ignored_hops_limit_for_statistics);
                REQUIRE(unlimited_hops > limited_hops);
                REQUIRE(limited_hops <= statistics_hops_limit);
                REQUIRE(ignored_hops == unlimited_hops);
            }
            TestFilterSearch(index, dataset, search_param, 0.94, has_root);
            TestRangeSearch(index, dataset, search_param, 0.94, 10, has_root);
            pyramid_test::CheckSingleAndMultiQueryDistances(index, dataset, 1e-5);
        }
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid OverTime Test",
                             "[ft][search][pyramid][pipnn]") {
    auto metric_type = DAILY_GENERATE("l2");
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1};
    constexpr int ef_search = 100;
    constexpr float timeout_ms = 20.0F;
    const auto search_param = GeneratePyramidSearchParametersString(ef_search, timeout_ms);
    const auto immediate_timeout_params = GeneratePyramidSearchParametersString(ef_search, 0.0F);
    for (auto& dim : dims) {
        INFO(fmt::format("metric_type={}, dim={}", metric_type, dim));
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        auto dataset = input.MakeDataset();
        TestContinueAdd(index, dataset, true);
        TestSearchOvertime(index, dataset, search_param);

        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(dataset->query_->GetFloat32Vectors())
            ->Paths(dataset->query_->GetPaths())
            ->Owner(false);
        auto res = index->KnnSearch(query, 10, immediate_timeout_params);
        REQUIRE(res.has_value());
        auto result = res.value();
        REQUIRE(result->GetStatistics() != "{}");
        auto stats = result->GetStatistics({"is_timeout"});
        REQUIRE(stats.size() == 1);
        bool is_timeout = stats[0] == "true";
        REQUIRE(is_timeout);
    }
}

TEST_CASE("Pyramid dense native distance contract", "[distance_contract]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 64;
    constexpr int64_t query_count = 2;
    constexpr int64_t candidates_per_query = 3;
    constexpr int64_t topk = 2;
    constexpr int64_t missing_label = -999;
    for (const auto* quantizer : {"fp32", "sq8"}) {
        PyramidParam build_param;
        build_param.base_quantization_type = quantizer;
        auto param = PyramidTestIndex::GeneratePyramidBuildParametersString("l2", dim, build_param);
        auto created = vsag::Factory::CreateIndex("pyramid", param);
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
        const auto batch_query = vsag::Dataset::Make()
                                     ->NumElements(query_count)
                                     ->Dim(dim)
                                     ->Float32Vectors(values.data())
                                     ->Owner(false);
        const int64_t candidates[] = {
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
