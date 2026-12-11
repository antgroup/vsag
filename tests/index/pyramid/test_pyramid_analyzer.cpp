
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
#include "index/pyramid/pyramid_multi_hierarchy_fixture.h"
#include "index/pyramid/pyramid_scenario_helpers.h"
#include "index/pyramid/pyramid_test_fixture.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/vsag.h"

using pyramid_test::MakeDenseDataset;
using pyramid_test::MultiHierarchyFixture;
using pyramid_test::PyramidPathBuildInput;

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Analyzer Test",
                             "[ft][pyramid][analyzer][build][pipnn]") {
    auto metric_type = DAILY_GENERATE("l2");
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};
    for (auto& dim : dims) {
        INFO(fmt::format("metric_type={}, dim={}", metric_type, dim));
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        const auto dataset = input.MakeDataset();
        TestBuildIndex(index, dataset, true);

        auto stats_str = index->GetStats();
        REQUIRE(!stats_str.empty());

        auto stats = nlohmann::json::parse(stats_str);
        REQUIRE(stats.contains("total_count"));
        REQUIRE(stats["total_count"].get<int64_t>() == base_count);

        REQUIRE(stats.contains("index_node_structure"));
        REQUIRE(stats.contains("leaf_node_size_distribution"));
        REQUIRE(stats.contains("subindex_quality"));
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid AnalyzeIndexBySearch honors paths and removals",
                             "[ft][pyramid][analyzer][pipnn]") {
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};

    auto index =
        TestFactory("pyramid", GeneratePyramidBuildParametersString("l2", 4, pyramid_param), true);
    auto base = MakeDenseDataset({{{10.0F, 0.0F, 0.0F, 0.0F}},
                                  {{1.0F, 0.0F, 0.0F, 0.0F}},
                                  {{0.0F, 0.0F, 0.0F, 0.0F}},
                                  {{100.0F, 0.0F, 0.0F, 0.0F}}},
                                 {101, 102, 201, 202},
                                 {"root/a/leaf", "root/a/leaf", "root/b/leaf", "root/b/leaf"});
    REQUIRE(index->Build(base).has_value());

    // The first query has an exact match in the other path. A global ground truth would therefore
    // report only 50% recall for this batch, while path-scoped ground truth reports 100%.
    auto query = MakeDenseDataset({{{0.0F, 0.0F, 0.0F, 0.0F}}, {{100.0F, 0.0F, 0.0F, 0.0F}}},
                                  {0, 1},
                                  {"root/a/leaf", "root/b/leaf"});
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = GeneratePyramidSearchParametersString(20);

    const auto analyze = [&]() {
        const auto stats_string = index->AnalyzeIndexBySearch(request);
        REQUIRE_FALSE(stats_string.empty());
        auto stats = nlohmann::json::parse(stats_string);
        REQUIRE(stats.contains("avg_distance_query"));
        REQUIRE(stats.contains("recall_query"));
        REQUIRE(stats.contains("time_cost_query"));
        return stats;
    };

    const auto stats_before_remove = analyze();
    REQUIRE(std::abs(stats_before_remove["recall_query"].get<float>() - 1.0F) <= 1e-6F);
    REQUIRE(std::abs(stats_before_remove["avg_distance_query"].get<float>() - 0.5F) <= 1e-6F);

    auto remove_result = index->Remove(std::vector<int64_t>{102}, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == 1);

    // The removed vector was the nearest live candidate in root/a/leaf before removal. Ground
    // truth must now use id 101, just as the actual path-scoped search does.
    const auto stats_after_remove = analyze();
    REQUIRE(std::abs(stats_after_remove["recall_query"].get<float>() - 1.0F) <= 1e-6F);
    REQUIRE(std::abs(stats_after_remove["avg_distance_query"].get<float>() - 50.0F) <= 1e-6F);
}

// ============================================================================
// Multi-Hierarchy Tests
// ============================================================================

namespace {

vsag::SearchRequest
MakeHierarchyAnalysisRequest(const vsag::DatasetPtr& query,
                             const std::string& hierarchy,
                             int64_t topk) {
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = topk;
    constexpr int search_ef = 20;
    const nlohmann::json params = {
        {"pyramid",
         {{"ef_search", search_ef}, {"hierarchies", nlohmann::json::array({hierarchy})}}}};
    request.params_str_ = params.dump();
    return request;
}

}  // namespace

TEST_CASE("Multi-Hierarchy: AnalyzeIndexBySearch honors named query paths",
          "[ft][pyramid][multi_hierarchy][analyzer]") {
    MultiHierarchyFixture f;
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param("odescent"));
    REQUIRE(index.has_value());

    constexpr auto dim = MultiHierarchyFixture::DIM;
    constexpr auto base_count = MultiHierarchyFixture::NUM;
    constexpr int64_t query_count = 2;
    constexpr auto hierarchy = "cat";
    auto* base_vectors = new float[base_count * dim]{0.0F,
                                                     0.0F,
                                                     0.0F,
                                                     0.0F,
                                                     10.0F,
                                                     0.0F,
                                                     0.0F,
                                                     0.0F,
                                                     20.0F,
                                                     0.0F,
                                                     0.0F,
                                                     0.0F,
                                                     100.0F,
                                                     0.0F,
                                                     0.0F,
                                                     0.0F};
    auto* base_ids = new int64_t[base_count]{100, 101, 102, 103};
    auto* site_paths = new std::string[base_count]{"z", "x", "y", "z"};
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Float32Vectors(base_vectors)
        ->Ids(base_ids)
        ->Paths("site", site_paths)
        ->Paths(hierarchy,
                std::vector<std::vector<std::string>>{
                    {"z/zero"}, {"y/leaf"}, {"x/leaf", "y/leaf"}, {"z/hundred"}})
        ->Owner(true);
    REQUIRE(index.value()->Build(base).has_value());

    auto* query_vectors =
        new float[query_count * dim]{0.0F, 0.0F, 0.0F, 0.0F, 100.0F, 0.0F, 0.0F, 0.0F};
    auto query = vsag::Dataset::Make();
    query->NumElements(query_count)
        ->Dim(dim)
        ->Float32Vectors(query_vectors)
        ->Paths(hierarchy, std::vector<std::vector<std::string>>{{"x", "y"}, {"x", "y"}})
        ->Owner(true);

    const auto request = MakeHierarchyAnalysisRequest(query, hierarchy, /*topk=*/2);

    // Both query rows select x union y. The selected cat scope is ids 101/102 even though id 102
    // belongs to both paths, so it must be counted only once in search and ground truth. The two
    // queries have exact squared L2 distances {100, 400} and {6400, 8100} in that scope.
    const auto stats = nlohmann::json::parse(index.value()->AnalyzeIndexBySearch(request));
    REQUIRE(std::abs(stats["recall_query"].get<float>() - 1.0F) <= 1e-6F);
    REQUIRE(std::abs(stats["avg_distance_query"].get<float>() - 3750.0F) <= 1e-6F);
}

TEST_CASE("Multi-Hierarchy: AnalyzeIndexBySearch topk one has finite quantization metrics",
          "[ft][pyramid][multi_hierarchy][analyzer][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type, true));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    constexpr auto hierarchy = "cat";
    const auto request =
        MakeHierarchyAnalysisRequest(f.make_query(hierarchy, "tech/ai"), hierarchy, /*topk=*/1);

    const auto stats = nlohmann::json::parse(index.value()->AnalyzeIndexBySearch(request));
    REQUIRE(std::isfinite(stats["quantization_error_query"].get<float>()));
    REQUIRE(std::isfinite(stats["quantization_inversion_ratio_query"].get<float>()));
    REQUIRE(stats["quantization_inversion_ratio_query"].get<float>() == 0.0F);
}

TEST_CASE("Multi-Hierarchy: Analyzer output format - multi hierarchy",
          "[ft][pyramid][multi_hierarchy][analyzer][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    auto stats_str = index.value()->GetStats();
    REQUIRE(!stats_str.empty());
    auto stats = nlohmann::json::parse(stats_str);

    REQUIRE(stats.contains("total_count"));
    REQUIRE(stats["total_count"].get<int64_t>() == 4);
    REQUIRE(stats.contains("hierarchy_count"));
    REQUIRE(stats["hierarchy_count"].get<int64_t>() == 2);
    REQUIRE(stats.contains("hierarchies"));
    REQUIRE(stats["hierarchies"].contains("site"));
    REQUIRE(stats["hierarchies"].contains("cat"));
    REQUIRE(stats["hierarchies"]["site"].contains("index_node_structure"));
    REQUIRE(stats["hierarchies"]["site"].contains("leaf_node_size_distribution"));
    REQUIRE(stats["hierarchies"]["site"].contains("subindex_quality"));
    REQUIRE(stats["hierarchies"]["cat"].contains("index_node_structure"));
}

TEST_CASE("Multi-Hierarchy: Analyzer output format - single hierarchy compat",
          "[ft][pyramid][multi_hierarchy][analyzer][pipnn]") {
    std::string param = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 4,
        "index_param": {
            "max_degree": 32, "alpha": 1.2, "graph_type": "nsw",
            "base_quantization_type": "fp32", "use_reorder": false,
            "index_min_size": 0, "support_duplicate": false,
            "no_build_levels": [0, 1, 2]
        }
    })";
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto param_json = nlohmann::json::parse(param);
    param_json["index_param"]["graph_type"] = graph_type;
    param = param_json.dump();
    auto index = vsag::Factory::CreateIndex("pyramid", param);
    REQUIRE(index.has_value());

    auto* rv = new float[8]{1, 0, 0, 0, 0, 1, 0, 0};
    auto* ri = new int64_t[2]{1, 2};
    auto* rp = new std::string[2]{"a/b/c", "a/b/d"};
    auto ds = vsag::Dataset::Make();
    ds->NumElements(2)->Dim(4)->Float32Vectors(rv)->Ids(ri)->Paths(rp)->Owner(true);
    REQUIRE(index.value()->Build(ds).has_value());

    auto stats_str = index.value()->GetStats();
    auto stats = nlohmann::json::parse(stats_str);

    REQUIRE(stats.contains("total_count"));
    REQUIRE(stats.contains("index_node_structure"));
    REQUIRE(stats.contains("leaf_node_size_distribution"));
    REQUIRE(stats.contains("subindex_quality"));
    REQUIRE_FALSE(stats.contains("hierarchies"));
    REQUIRE_FALSE(stats.contains("hierarchy_count"));
}
