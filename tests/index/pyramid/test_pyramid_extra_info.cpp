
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
#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>

#include "index/pyramid/pyramid_test_fixture.h"
#include "vsag/vsag.h"

namespace {

using fixtures::PyramidTestIndex;
using fixtures::TestIndex;

// The same settings feed the build, the dataset payloads, and clean restore targets.
struct ExtraInfoScenario {
    static constexpr int64_t dim = 16;
    static constexpr int64_t base_count = 200;
    static constexpr int64_t payload_size = 64;
    static constexpr auto metric = "l2";
    static constexpr bool with_path = true;
    static constexpr float valid_ratio = 0.8F;

    const std::string build_params = BuildParameters();

    vsag::IndexPtr
    CreateEmptyIndex() const {
        auto created = vsag::Factory::CreateIndex("pyramid", build_params);
        REQUIRE(created.has_value());
        return created.value();
    }

    static fixtures::TestDatasetPtr
    MakeDataset() {
        return PyramidTestIndex::pool.GetDatasetAndCreate(
            dim, base_count, metric, with_path, valid_ratio, payload_size);
    }

private:
    static std::string
    BuildParameters() {
        PyramidParam build;
        build.no_build_levels.clear();  // Exercise payloads on built levels.
        auto params = nlohmann::json::parse(
            PyramidTestIndex::GeneratePyramidBuildParametersString(metric, dim, build));
        params["extra_info_size"] = payload_size;
        params["index_param"]["extra_info"]["io_params"]["type"] = "block_memory_io";
        return params.dump();
    }
};

}  // namespace

TEST_CASE("Pyramid with extra_info: build, search, get_extra_info", "[ft][pyramid][extra_info]") {
    const ExtraInfoScenario scenario;
    auto index = scenario.CreateEmptyIndex();

    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_KNN_SEARCH_WITH_EX_FILTER));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT));

    const auto dataset = scenario.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);
    TestIndex::TestGetExtraInfoById(index, dataset, scenario.payload_size);
}

TEST_CASE("Pyramid with extra_info: serialize roundtrip", "[ft][pyramid][extra_info]") {
    const ExtraInfoScenario scenario;
    auto index = scenario.CreateEmptyIndex();
    const auto dataset = scenario.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    constexpr int64_t ef_search = 100;
    const auto search_params = PyramidTestIndex::GeneratePyramidSearchParametersString(ef_search);

    // These roundtrips are mandatory here, unlike in the multi-index helpers.
    {
        INFO("File roundtrip: preserve search distances and payloads");
        auto restored = scenario.CreateEmptyIndex();
        REQUIRE(index->CheckFeature(vsag::SUPPORT_SERIALIZE_FILE));
        REQUIRE(restored->CheckFeature(vsag::SUPPORT_DESERIALIZE_FILE));
        TestIndex::TestSerializeFile(index, restored, dataset, search_params, true);
        REQUIRE(restored->GetNumElements() == dataset->count_);
        REQUIRE(restored->CheckFeature(vsag::SUPPORT_GET_EXTRA_INFO_BY_ID));
        TestIndex::TestGetExtraInfoById(restored, dataset, scenario.payload_size);
    }

    {
        INFO("BinarySet roundtrip: preserve ranked IDs and payloads");
        auto restored = scenario.CreateEmptyIndex();
        REQUIRE(index->CheckFeature(vsag::SUPPORT_SERIALIZE_BINARY_SET));
        REQUIRE(restored->CheckFeature(vsag::SUPPORT_DESERIALIZE_BINARY_SET));
        TestIndex::TestSerializeBinarySet(index, restored, dataset, search_params, true);
        REQUIRE(restored->GetNumElements() == dataset->count_);
        REQUIRE(restored->CheckFeature(vsag::SUPPORT_GET_EXTRA_INFO_BY_ID));
        TestIndex::TestGetExtraInfoById(restored, dataset, scenario.payload_size);
    }
}

TEST_CASE("Pyramid with extra_info: PIPNN dedup path", "[ft][pyramid][extra_info]") {
    constexpr uint64_t dim = 16;
    constexpr uint64_t base_count = 50;
    constexpr int64_t payload_size = 64;
    constexpr auto metric = "l2";
    constexpr bool with_path = true;
    constexpr double valid_ratio = 0.8;

    // Keep PiPNN's default construction settings; only select the graph and payload IO.
    const nlohmann::json params = {
        {"dtype", "float32"},
        {"metric_type", metric},
        {"dim", dim},
        {"extra_info_size", payload_size},
        {"index_param",
         {{"graph_type", "pipnn"}, {"extra_info", {{"io_params", {{"type", "block_memory_io"}}}}}}},
    };
    auto created = vsag::Factory::CreateIndex("pyramid", params.dump());
    REQUIRE(created.has_value());
    auto index = created.value();

    const auto dataset = PyramidTestIndex::pool.GetDuplicateDataset(
        dim, base_count, metric, with_path, valid_ratio, payload_size);
    TestIndex::TestBuildIndex(index, dataset, true);
    // The generic helper otherwise returns without checking any payloads.
    REQUIRE(index->CheckFeature(vsag::SUPPORT_GET_EXTRA_INFO_BY_ID));
    TestIndex::TestGetExtraInfoById(index, dataset, payload_size);
}
