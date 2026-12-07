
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

using pyramid_test::BlockSizeLimitGuard;
using pyramid_test::CollectIds;
using pyramid_test::MakeDenseDataset;
using pyramid_test::MakeSingleQuery;
using pyramid_test::PyramidPathBuildInput;

namespace {

void
RequireDistancesNearZero(const vsag::DatasetPtr& result, const std::set<int64_t>& expected_ids) {
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        if (expected_ids.count(result->GetIds()[i]) != 0) {
            REQUIRE(std::abs(result->GetDistances()[i]) <= 1e-6F);
        }
    }
}

}  // namespace

namespace {

constexpr int duplicate_path_search_ef = 20;
constexpr std::array<float, 4> duplicate_path_vector{1.0F, 2.0F, 3.0F, 4.0F};
constexpr std::array<float, 4> distinct_path_vector{4.0F, 3.0F, 2.0F, 1.0F};

vsag::IndexPtr
CreateDuplicatePathIndex(const std::string& graph_type) {
    PyramidParam build;
    build.no_build_levels = {0, 1, 2};
    build.support_duplicate = true;
    build.graph_type = graph_type;
    const auto params = fixtures::PyramidTestIndex::GeneratePyramidBuildParametersString(
        "l2", duplicate_path_vector.size(), build);
    return fixtures::TestIndex::TestFactory("pyramid", params, true);
}

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Duplicate Path Semantics Same Path",
                             "[ft][build][pyramid][pipnn]") {
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto index = CreateDuplicatePathIndex(graph_type);
    const auto search_params = GeneratePyramidSearchParametersString(duplicate_path_search_ef);

    auto base =
        MakeDenseDataset({duplicate_path_vector, duplicate_path_vector, distinct_path_vector},
                         {101, 102, 103},
                         {"a/d/f", "a/d/f", "b/e/g"});
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());

    auto query = MakeSingleQuery(duplicate_path_vector, "a/d/f");
    auto search_result = index->KnnSearch(query, 3, search_params);
    REQUIRE(search_result.has_value());

    auto result = search_result.value();
    auto ids = CollectIds(result);
    REQUIRE(ids.count(101) == 1);
    REQUIRE(ids.count(102) == 1);
    REQUIRE(ids.count(103) == 0);
    RequireDistancesNearZero(result, {101, 102});
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Duplicate Path Semantics Prefix Descendant",
                             "[ft][build][pyramid][pipnn]") {
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto index = CreateDuplicatePathIndex(graph_type);
    const auto search_params = GeneratePyramidSearchParametersString(duplicate_path_search_ef);

    auto base =
        MakeDenseDataset({duplicate_path_vector, duplicate_path_vector, distinct_path_vector},
                         {201, 202, 203},
                         {"a", "a/d/f", "b/e/g"});
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());

    auto leaf_query = MakeSingleQuery(duplicate_path_vector, "a/d/f");
    auto leaf_result = index->KnnSearch(leaf_query, 3, search_params);
    REQUIRE(leaf_result.has_value());
    auto leaf_ids = CollectIds(leaf_result.value());
    REQUIRE(leaf_ids.count(202) == 1);
    REQUIRE(leaf_ids.count(201) == 0);
    REQUIRE(leaf_ids.count(203) == 0);
    RequireDistancesNearZero(leaf_result.value(), {202});

    auto prefix_query = MakeSingleQuery(duplicate_path_vector, "a");
    auto prefix_result = index->KnnSearch(prefix_query, 3, search_params);
    REQUIRE(prefix_result.has_value());
    auto prefix_ids = CollectIds(prefix_result.value());
    // Query path `a` only searches node `a`; descendants are visible only if they were folded into
    // node `a`'s duplicate group during insertion.
    REQUIRE(prefix_ids.count(202) == 1);
    REQUIRE(prefix_ids.count(201) == 0);
    REQUIRE(prefix_ids.count(203) == 0);
    RequireDistancesNearZero(prefix_result.value(), {202});
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Duplicate Path Semantics Shared Prefix Visibility",
                             "[ft][build][pyramid][pipnn]") {
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto index = CreateDuplicatePathIndex(graph_type);
    const auto search_params = GeneratePyramidSearchParametersString(duplicate_path_search_ef);

    auto base =
        MakeDenseDataset({duplicate_path_vector, duplicate_path_vector, distinct_path_vector},
                         {301, 302, 303},
                         {"a/d/f", "a/d/g", "b/e/g"});
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());

    auto query_adf = MakeSingleQuery(duplicate_path_vector, "a/d/f");
    auto result_adf = index->KnnSearch(query_adf, 3, search_params);
    REQUIRE(result_adf.has_value());
    auto ids_adf = CollectIds(result_adf.value());
    REQUIRE(ids_adf.count(301) == 1);
    REQUIRE(ids_adf.count(302) == 0);
    REQUIRE(ids_adf.count(303) == 0);
    RequireDistancesNearZero(result_adf.value(), {301});

    auto query_adg = MakeSingleQuery(duplicate_path_vector, "a/d/g");
    auto result_adg = index->KnnSearch(query_adg, 3, search_params);
    REQUIRE(result_adg.has_value());
    auto ids_adg = CollectIds(result_adg.value());
    REQUIRE(ids_adg.count(301) == 0);
    REQUIRE(ids_adg.count(302) == 1);
    REQUIRE(ids_adg.count(303) == 0);
    RequireDistancesNearZero(result_adg.value(), {302});

    auto query_ad = MakeSingleQuery(duplicate_path_vector, "a/d");
    auto result_ad = index->KnnSearch(query_ad, 3, search_params);
    REQUIRE(result_ad.has_value());
    auto ids_ad = CollectIds(result_ad.value());
    REQUIRE(ids_ad.count(301) == 1);
    REQUIRE(ids_ad.count(302) == 1);
    REQUIRE(ids_ad.count(303) == 0);
    RequireDistancesNearZero(result_ad.value(), {301, 302});
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Duplicate Path Semantics Negative Control",
                             "[ft][build][pyramid][pipnn]") {
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto index = CreateDuplicatePathIndex(graph_type);
    const auto search_params = GeneratePyramidSearchParametersString(duplicate_path_search_ef);

    auto base = MakeDenseDataset(
        {duplicate_path_vector, duplicate_path_vector}, {401, 402}, {"a/d/f", "b/e/g"});
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());

    auto query_adf = MakeSingleQuery(duplicate_path_vector, "a/d/f");
    auto result_adf = index->KnnSearch(query_adf, 2, search_params);
    REQUIRE(result_adf.has_value());
    auto ids_adf = CollectIds(result_adf.value());
    REQUIRE(ids_adf.count(401) == 1);
    REQUIRE(ids_adf.count(402) == 0);

    auto query_a = MakeSingleQuery(duplicate_path_vector, "a");
    auto result_a = index->KnnSearch(query_a, 2, search_params);
    REQUIRE(result_a.has_value());
    auto ids_a = CollectIds(result_a.value());
    REQUIRE(ids_a.count(402) == 0);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Duplicate Test",
                             "[ft][concurrent][pyramid][build][duplicate][pipnn]") {
    using namespace fixtures;
    const auto build_case =
        DAILY_GENERATE(std::make_pair(std::string("l2"), std::string("nsw")),
                       std::make_pair(std::string("cosine"), std::string("nsw")),
                       std::make_pair(std::string("l2"), std::string("pipnn")));
    const auto& [metric_type, graph_type] = build_case;
    auto size = DAILY_GENERATE(1024 * 1024 * 2);
    auto duplicate_pos = DAILY_GENERATE("prefix", "suffix", "middle");
    CAPTURE(metric_type, graph_type, duplicate_pos);
    auto search_param = GeneratePyramidSearchParametersString(100);
    auto recall = 0.98F;
    PyramidParam pyramid_param;
    pyramid_param.graph_type = graph_type;
    pyramid_param.support_duplicate = true;
    for (auto& dim : dims) {
        const BlockSizeLimitGuard block_limit(size);
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        const auto dataset = input.MakeDataset();
        TestIndex::TestBuildDuplicateIndex(index, dataset, duplicate_pos, true);
        TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
        TestIndex::TestConcurrentKnnSearch(index, dataset, search_param, recall, true);
        TestIndex::TestRangeSearch(index, dataset, search_param, recall, 10, true);
        TestIndex::TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, true);
        TestIndex::TestFilterSearch(index, dataset, search_param, recall, true, true);
        auto index2 = input.Create();
        TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);

        // query duplicate data
        if (duplicate_pos != std::string("middle")) {
            auto duplicate_data = vsag::Dataset::Make();
            duplicate_data->NumElements(1)
                ->Dim(dataset->base_->GetDim())
                ->SparseVectors(dataset->base_->GetSparseVectors())
                ->Paths(dataset->base_->GetPaths())
                ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                ->Owner(false);
            constexpr int64_t duplicate_topk = 10;
            auto search = index->KnnSearch(duplicate_data, duplicate_topk, search_param);
            REQUIRE(search.has_value());
            auto result = search.value();
            REQUIRE(result->GetDim() == duplicate_topk);
            for (size_t i = 0; i < result->GetDim(); ++i) {
                auto distance = result->GetDistances()[i];
                CAPTURE(i, result->GetIds()[i], distance);
                REQUIRE(std::abs(distance) <= 2e-6);
            }
        }
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Duplicate ID Test",
                             "[ft][build][pyramid][duplicate][pipnn]") {
    auto metric_type = DAILY_GENERATE("l2");
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(pyramid_param.graph_type);
    pyramid_param.no_build_levels = {0, 1};
    for (auto& dim : dims) {
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        const auto dataset = input.MakeDataset();
        TestDuplicateAdd(index, dataset);
    }
}

TEST_CASE("Pyramid root KNN returns all duplicate IDs for identical vectors",
          "[ft][pyramid][duplicate][root_knn]") {
    const auto mode = DAILY_GENERATE(std::string("build"), std::string("add"));
    CAPTURE(mode);
    constexpr int64_t dim = 32;
    constexpr auto hierarchy = "host";
    // index_min_size > 3 keeps data at root level to test root KNN duplicate behavior (#3036).
    auto params = nlohmann::json::parse(R"({
        "dtype":"float32", "metric_type":"ip",
        "index_param":{
            "base_quantization_type":"fp32", "use_reorder":false,
            "max_degree":16, "ef_construction":100, "support_duplicate":true,
            "index_min_size":500,
            "hierarchies":[{"root_graph_type":"multi_layer", "no_build_levels":[]}]
        }
    })");
    params["dim"] = dim;
    params["index_param"]["hierarchies"][0]["name"] = hierarchy;
    auto created = vsag::Factory::CreateIndex("pyramid", params.dump());
    REQUIRE(created.has_value());
    auto index = created.value();

    std::vector<int64_t> ids{101, 102, 103};
    const auto count = static_cast<int64_t>(ids.size());
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<std::string> paths(count, "host_a");
    for (int64_t row = 0; row < count; ++row) {
        vectors[row * dim] = 1.0F;
    }

    auto make_dataset = [&](int64_t offset, int64_t rows) {
        auto data = vsag::Dataset::Make()
                        ->Owner(false)
                        ->Dim(dim)
                        ->NumElements(rows)
                        ->Ids(ids.data() + offset)
                        ->Float32Vectors(vectors.data() + offset * dim);
        data->Paths(hierarchy, paths.data() + offset);
        return data;
    };

    if (mode == "build") {
        auto built = index->Build(make_dataset(0, count));
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
    } else {
        for (int64_t i = 0; i < count; ++i) {
            auto added = index->Add(make_dataset(i, 1));
            REQUIRE(added.has_value());
            REQUIRE(added.value().empty());
        }
    }

    REQUIRE(index->GetNumElements() == count);

    auto query = vsag::Dataset::Make()->Owner(false)->Dim(dim)->NumElements(1)->Float32Vectors(
        vectors.data());
    const auto search_params =
        fmt::format(R"({{"pyramid":{{"ef_search":200,"hierarchies":["{}"]}}}})", hierarchy);
    auto result = index->KnnSearch(query, 10, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == count);

    std::set<int64_t> returned_ids(result.value()->GetIds(),
                                   result.value()->GetIds() + result.value()->GetDim());
    REQUIRE(returned_ids == std::set<int64_t>{101, 102, 103});
}
