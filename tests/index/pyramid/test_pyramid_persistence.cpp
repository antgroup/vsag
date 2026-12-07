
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

using vsag::test::EraseStreamingBlock;
using vsag::test::InsertUnknownStreamingBlock;

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Serialize File",
                             "[ft][pyramid][serialization][serialize][pipnn]") {
    auto size = DAILY_GENERATE(1024 * 1024 * 2);
    auto metric_type = DAILY_GENERATE("l2");
    auto use_reorder = DAILY_GENERATE(true, false);
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};
    pyramid_test::ConfigureReorderedBuild(pyramid_param, use_reorder);
    auto search_param = GeneratePyramidSearchParametersString(100);
    for (auto& dim : dims) {
        INFO(fmt::format("metric_type={}, dim={}, use_reorder={}", metric_type, dim, use_reorder));
        const BlockSizeLimitGuard block_size(size);
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        SECTION("serialize empty index") {
            auto index2 = input.Create();
            auto serialize_binary = index->Serialize();
            REQUIRE(serialize_binary.has_value());
            auto deserialize_index = index2->Deserialize(serialize_binary.value());
            REQUIRE(deserialize_index.has_value());
        }
        auto dataset = input.MakeDataset();
        TestBuildIndex(index, dataset, true);
        SECTION("serialize/deserialize by binary") {
            auto index2 = input.Create();
            TestSerializeBinarySet(index, index2, dataset, search_param, true);
        }
        SECTION("serialize/deserialize by readerset") {
            auto index2 = input.Create();
            TestSerializeReaderSet(
                index, index2, dataset, search_param, PyramidPathBuildInput::name, true);
        }
        SECTION("serialize/deserialize by file") {
            auto index2 = input.Create();
            TestSerializeFile(index, index2, dataset, search_param, true);
        }
        SECTION("streaming serialize/deserialize/load") {
            auto index2 = input.Create();
            std::stringstream stream;
            REQUIRE(index->SerializeStreaming(stream).has_value());
            const auto bytes = stream.str();

            std::stringstream deserialize_stream(bytes);
            REQUIRE(index2->DeserializeStreaming(deserialize_stream).has_value());
            TestKnnSearch(index2, dataset, search_param, 0.94, true);

            std::stringstream load_stream(bytes);
            auto loaded = vsag::Index::Load(load_stream, "{}");
            REQUIRE(loaded.has_value());
            TestKnnSearch(loaded.value(), dataset, search_param, 0.94, true);
        }
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid multi-layer root streaming serialization",
                             "[ft][pyramid][root_graph][streaming][pipnn]") {
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    const auto graph_storage_type = DAILY_GENERATE(std::string("flat"), std::string("compressed"));
    CAPTURE(graph_type, graph_storage_type);
    PyramidParam pyramid_param;
    pyramid_param.no_build_levels = {1, 2};
    pyramid_param.root_graph_type = "multi_layer";
    pyramid_param.graph_storage_type = graph_storage_type;
    pyramid_param.graph_type = graph_type;
    const PyramidPathBuildInput input("l2", 16, 1000, pyramid_param);
    auto index = input.Create();
    const auto dataset = input.MakeDataset();
    TestBuildIndex(index, dataset, true);
    const auto search_param = GeneratePyramidSearchParametersString(100);

    SECTION("binary set serialization") {
        auto binary_set = index->Serialize();
        REQUIRE(binary_set.has_value());
        auto restored = input.Create();
        REQUIRE(restored->Deserialize(binary_set.value()).has_value());
        TestKnnSearch(restored, dataset, search_param, 0.94, true);
    }

    SECTION("streaming serialization and load") {
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        const auto bytes = stream.str();
        auto restored = input.Create();
        std::stringstream deserialize_stream(bytes);
        REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
        TestKnnSearch(restored, dataset, search_param, 0.94, true);

        std::stringstream load_stream(bytes);
        auto loaded = vsag::Index::Load(load_stream, "{}");
        REQUIRE(loaded.has_value());
        TestKnnSearch(loaded.value(), dataset, search_param, 0.94, true);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid streaming compatibility",
                             "[ft][pyramid][serialization][streaming][compatibility][pipnn]") {
    BlockSizeLimitGuard block_size_limit_guard(1024 * 1024 * 2);
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};
    const PyramidPathBuildInput input("l2", 16, 200, pyramid_param);
    auto index = input.Create();
    const auto dataset = input.MakeDataset();
    TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();
    const auto expected_count = dataset->base_->GetNumElements();

    SECTION("skips unknown non-critical block") {
        auto mutated = InsertUnknownStreamingBlock(bytes, false);
        auto restored = input.Create();
        std::stringstream deserialize_stream(mutated);
        REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
        REQUIRE(restored->GetNumElements() == expected_count);

        std::stringstream load_stream(mutated);
        auto loaded = vsag::Index::Load(load_stream, "{}");
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == expected_count);
    }

    SECTION("rejects unknown critical block") {
        auto mutated = InsertUnknownStreamingBlock(bytes, true);
        auto restored = input.Create();
        std::stringstream deserialize_stream(mutated);
        REQUIRE_FALSE(restored->DeserializeStreaming(deserialize_stream).has_value());

        std::stringstream load_stream(mutated);
        REQUIRE_FALSE(vsag::Index::Load(load_stream, "{}").has_value());
    }

    SECTION("rejects missing required block") {
        auto mutated = EraseStreamingBlock(bytes, vsag::StreamSerializationTag::BASE_CODES);
        auto restored = input.Create();
        std::stringstream deserialize_stream(mutated);
        REQUIRE_FALSE(restored->DeserializeStreaming(deserialize_stream).has_value());

        std::stringstream load_stream(mutated);
        REQUIRE_FALSE(vsag::Index::Load(load_stream, "{}").has_value());
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Clone",
                             "[ft][clone][pyramid][pipnn]") {
    auto size = DAILY_GENERATE(1024 * 1024 * 2);
    auto metric_type = DAILY_GENERATE("l2");
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};
    auto search_param = GeneratePyramidSearchParametersString(100);
    for (auto& dim : dims) {
        INFO(fmt::format("metric_type={}, dim={}", metric_type, dim));
        const BlockSizeLimitGuard block_size(size);
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        auto dataset = input.MakeDataset();
        TestBuildIndex(index, dataset, true);
        TestClone(index, dataset, search_param);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid Export Model",
                             "[ft][export][pyramid][pipnn]") {
    auto size = DAILY_GENERATE(1024 * 1024 * 2);
    BlockSizeLimitGuard block_size_limit_guard(size);
    auto metric_type = DAILY_GENERATE("l2");
    auto use_reorder = DAILY_GENERATE(true, false);
    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};
    pyramid_test::ConfigureReorderedBuild(pyramid_param, use_reorder);
    auto search_param = GeneratePyramidSearchParametersString(100);
    for (auto& dim : dims) {
        INFO(fmt::format("metric_type={}, dim={}, use_reorder={}", metric_type, dim, use_reorder));
        const PyramidPathBuildInput input(metric_type, dim, base_count, pyramid_param);
        auto index = input.Create();
        auto index2 = input.Create();
        auto dataset = input.MakeDataset();
        TestBuildIndex(index, dataset, true);
        TestExportModel(index, index2, dataset, search_param);
    }
}
