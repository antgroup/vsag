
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
using pyramid_test::PyramidPathBuildInput;

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Build & ContinueAdd Test",
                             "[ft][build][pyramid][pipnn]") {
    const auto build_case =
        DAILY_GENERATE(std::make_pair(std::string("l2"), std::string("nsw")),
                       std::make_pair(std::string("ip"), std::string("nsw")),
                       std::make_pair(std::string("cosine"), std::string("nsw")),
                       std::make_pair(std::string("l2"), std::string("odescent")),
                       std::make_pair(std::string("ip"), std::string("odescent")),
                       std::make_pair(std::string("cosine"), std::string("odescent")),
                       std::make_pair(std::string("l2"), std::string("pipnn")),
                       std::make_pair(std::string("ip"), std::string("pipnn")),
                       std::make_pair(std::string("cosine"), std::string("pipnn")));
    const auto& [metric_type, graph_type] = build_case;
    auto use_reorder = DAILY_GENERATE(true, false);
    auto immutable = DAILY_GENERATE(true, false);
    PyramidParam pyramid_param;
    pyramid_param.graph_type = graph_type;
    pyramid_param.no_build_levels = {0, 1, 2};
    pyramid_test::ConfigureReorderedBuild(pyramid_param, use_reorder);
    auto search_param = GeneratePyramidSearchParametersString(100);
    for (auto& dim : dims) {
        INFO(fmt::format("metric_type={}, dim={}, graph_type={}, use_reorder={}, immutable={}",
                         metric_type,
                         dim,
                         pyramid_param.graph_type,
                         use_reorder,
                         immutable));
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        REQUIRE(index->GetIndexType() == vsag::IndexType::PYRAMID);
        auto dataset = input.MakeDataset();
        TestContinueAdd(index, dataset, true);
        if (immutable) {
            index->SetImmutable();
        }
        pyramid_test::CheckKnnFilterAndTwoRanges(index, dataset, search_param, 0.94, 0.49);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid PiPNN shares the supported NSW root contract",
                             "[ft][build][pyramid][pipnn][pr][nightly_matrix]") {
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    const auto root_graph_type =
        DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto metric_type =
        DAILY_GENERATE(std::string("l2"), std::string("ip"), std::string("cosine"));
    CAPTURE(graph_type, root_graph_type, metric_type);
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 1000;
    constexpr uint64_t build_threads = 4;
    PyramidParam pyramid_param;
    pyramid_param.graph_type = graph_type;
    pyramid_param.root_graph_type = root_graph_type;
    pyramid_param.no_build_levels = {1, 2};
    const PyramidPathBuildInput input(metric_type, dim, count, pyramid_param);
    auto param_json = vsag::JsonType::Parse(input.build_params);
    param_json["index_param"]["build_thread_count"].SetUint64(build_threads);
    const auto param = param_json.Dump();
    auto index = TestFactory("pyramid", param, true);
    auto dataset = input.MakeDataset();
    const auto search_param = GeneratePyramidSearchParametersString(200);

    TestContinueAdd(index, dataset, true);
    pyramid_test::CheckKnnFilterAndTwoRanges(index, dataset, search_param, 0.94F, 0.49F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Set Immutable",
                             "[ft][immutable][pyramid][pipnn]") {
    const auto metric_type = "l2";
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(pyramid_param.graph_type);
    const PyramidPathBuildInput input(metric_type, dims.front(), base_count, pyramid_param);
    auto index = input.Create();
    const auto dataset = input.MakeDataset();
    TestBuildIndex(index, dataset, true);

    REQUIRE(index->SetImmutable().has_value());
    REQUIRE(index->SetImmutable().has_value());

    auto add_result = index->Add(dataset->base_);
    REQUIRE_FALSE(add_result.has_value());
    REQUIRE(add_result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);

    auto build_result = index->Build(dataset->base_);
    REQUIRE_FALSE(build_result.has_value());
    REQUIRE(build_result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);

    std::vector<int64_t> ids{dataset->base_->GetIds()[0]};
    auto remove_result = index->Remove(ids);
    REQUIRE_FALSE(remove_result.has_value());
    REQUIRE(remove_result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);

    TestKnnSearch(index, dataset, GeneratePyramidSearchParametersString(100), 0.94, true);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Add Test",
                             "[ft][build][pyramid]") {
    auto metric_type = DAILY_GENERATE("l2");
    std::string base_quantization_str = DAILY_GENERATE("fp32");
    PyramidParam pyramid_param;
    pyramid_param.no_build_levels = {0, 1, 2};
    auto search_param = GeneratePyramidSearchParametersString(100);
    for (auto& dim : dims) {
        INFO(fmt::format("metric_type={}, dim={}", metric_type, dim));
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        auto dataset = input.MakeDataset();
        TestAddIndex(index, dataset, true);
        pyramid_test::CheckKnnFilterAndTwoRanges(index, dataset, search_param, 0.94, 0.49);
        pyramid_test::CheckSingleAndMultiQueryDistances(index, dataset, 1e-5);
        TestIndex::TestCalcDistanceByIdAfterRemove(index, dataset);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Multi-Levels Test",
                             "[ft][build][pyramid][pipnn]") {
    auto metric_type = DAILY_GENERATE("l2");
    std::string base_quantization_str = DAILY_GENERATE("fp32");
    auto search_param = GeneratePyramidSearchParametersString(100);
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    for (auto& dim : dims) {
        for (const auto& level : levels) {
            INFO(fmt::format("metric_type={}, dim={}, no_build_levels={}",
                             metric_type,
                             dim,
                             fmt::join(level, ",")));
            pyramid_param.no_build_levels = level;
            const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
            auto index = input.Create();
            auto dataset = input.MakeDataset();
            TestContinueAdd(index, dataset, true);
            pyramid_test::CheckKnnFilterAndRange(index, dataset, search_param, 0.94);
            pyramid_test::CheckSingleAndMultiQueryDistances(index, dataset, 1e-5);
        }
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Build Test With Random Allocator",
                             "[ft][build][pyramid][pipnn]") {
    auto allocator = std::make_shared<fixtures::RandomAllocator>();
    auto size = DAILY_GENERATE(1024 * 1024 * 2);
    const auto build_case =
        DAILY_GENERATE(std::make_pair(std::string("l2"), std::string("nsw")),
                       std::make_pair(std::string("ip"), std::string("nsw")),
                       std::make_pair(std::string("cosine"), std::string("nsw")),
                       std::make_pair(std::string("l2"), std::string("pipnn")),
                       std::make_pair(std::string("ip"), std::string("pipnn")),
                       std::make_pair(std::string("cosine"), std::string("pipnn")));
    const auto& [metric_type, graph_type] = build_case;
    PyramidParam pyramid_param;
    pyramid_param.graph_type = graph_type;
    pyramid_param.no_build_levels = {0, 1, 2};
    for (const auto dim : dims) {
        CAPTURE(metric_type, graph_type, dim, size);
        const BlockSizeLimitGuard block_limit(size);
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = vsag::Factory::CreateIndex(input.name, input.build_params, allocator.get());
        // Injected allocation failure is allowed; the guard restores global options either way.
        if (not index.has_value()) {
            continue;
        }
        auto dataset = input.MakeDataset();
        TestContinueAddIgnoreRequire(index.value(), dataset, 1);
    }
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Concurrent Test",
                             "[ft][concurrent][pyramid][build]") {
    auto metric_type = DAILY_GENERATE("l2");
    PyramidParam pyramid_param;
    pyramid_param.no_build_levels = {0, 1};
    const auto search_param = GeneratePyramidSearchParametersString(100);
    constexpr double min_recall = 0.94;
    constexpr double distance_tolerance = 1e-5;
    for (auto& dim : dims) {
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        auto dataset = input.MakeDataset();
        TestConcurrentAdd(index, dataset, true);
        TestConcurrentKnnSearch(index, dataset, search_param, min_recall, true);
        pyramid_test::CheckSingleAndMultiQueryDistances(index, dataset, distance_tolerance);
    }
    for (auto& dim : dims) {
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        auto dataset = input.MakeDataset();
        TestConcurrentAddSearch(index, dataset, search_param, min_recall, true);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Mark Remove",
                             "[ft][remove][pyramid][pipnn]") {
    auto metric_type = DAILY_GENERATE("l2");
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};
    constexpr int64_t topk = 10;
    const auto search_param = GeneratePyramidSearchParametersString(200);
    for (const auto dim : dims) {
        CAPTURE(metric_type, pyramid_param.graph_type, dim);
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        auto dataset = input.MakeDataset();
        TestBuildIndex(index, dataset, true);

        auto base_num = dataset->base_->GetNumElements();
        const auto* ids = dataset->base_->GetIds();
        REQUIRE(index->GetNumElements() == base_num);
        REQUIRE(index->GetNumberRemoved() == 0);

        // FORCE_REMOVE is not supported by Pyramid
        auto force_result = index->Remove(ids[0], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE_FALSE(force_result.has_value());

        // mark remove half of the base data
        int64_t remove_count = base_num / 2;
        std::vector<int64_t> remove_ids(ids, ids + remove_count);
        auto remove_result = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() == remove_count);
        REQUIRE(index->GetNumElements() == base_num - remove_count);
        REQUIRE(index->GetNumberRemoved() == remove_count);

        // removing the same ids again should remove nothing
        auto duplicate_remove = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(duplicate_remove.has_value());
        REQUIRE(duplicate_remove.value() == 0);

        // Queries originate from removed rows; none of the removed labels may be returned.
        const std::set<int64_t> removed_labels(remove_ids.begin(), remove_ids.end());
        for (int64_t i = 0; i < remove_count; ++i) {
            auto query = fixtures::get_one_query(dataset->base_, static_cast<int>(i));
            auto search_result = index->KnnSearch(query, topk, search_param);
            REQUIRE(search_result.has_value());
            for (int64_t j = 0; j < search_result.value()->GetDim(); ++j) {
                const auto found_label = search_result.value()->GetIds()[j];
                INFO("query label=" << ids[i] << ", returned label=" << found_label);
                REQUIRE(removed_labels.count(found_label) == 0);
            }
        }
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid adaptive PiPNN build search Add and restore",
                             "[ft][pyramid][pipnn][pyramid_pipnn_adaptive]") {
    const auto root_type = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto threads = DAILY_GENERATE(1, 4);
    const auto mode = DAILY_GENERATE(0, 1, 2);
    CAPTURE(root_type, threads, mode);
    PyramidParam pyramid_param;
    pyramid_param.graph_type = "pipnn";
    pyramid_param.root_graph_type = root_type;
    pyramid_param.no_build_levels = {};
    constexpr int64_t dim = 32;
    constexpr uint64_t count = 1000;
    constexpr auto metric = "l2";
    constexpr float min_recall = 0.94F;
    const PyramidPathBuildInput input(metric, dim, count, pyramid_param);
    auto json = vsag::JsonType::Parse(input.build_params);
    json["index_param"]["build_thread_count"].SetInt(threads);
    json["index_param"]["index_min_size"].SetInt(0);
    json["index_param"]["pipnn_adaptive_pruning"].SetBool(mode != 0);
    json["index_param"]["pipnn_adaptive_pruning_adjust_step"].SetFloat(mode == 1 ? 0.0F : 0.06F);
    const auto param = json.Dump();
    auto index = TestFactory("pyramid", param, true);
    const auto dataset = input.MakeDataset();
    const auto search = GeneratePyramidSearchParametersString(200);
    TestContinueAdd(index, dataset, true);
    pyramid_test::CheckKnnFilterAndRange(index, dataset, search, min_recall);
    auto restored = TestFactory("pyramid", param, true);
    TestSerializeBinarySet(index, restored, dataset, search, true);
    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto loaded = vsag::Index::Load(stream, "{}");
    REQUIRE(loaded.has_value());
    TestKnnSearch(loaded.value(), dataset, search, min_recall, true);
    if (mode != 0) {
        json["index_param"]["pipnn_adaptive_pruning"].SetBool(false);
        auto wrong = TestFactory("pyramid", json.Dump(), true);
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        REQUIRE_FALSE(wrong->Deserialize(bytes.value()).has_value());
    }
}
