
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

using pyramid_test::PyramidPathBuildInput;

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid multi-bit RaBitQ fast encoding",
                             "[ft][pyramid][rabitq][pipnn]") {
    constexpr int64_t dim = 64;
    constexpr auto metric = "l2";
    constexpr uint64_t count = 256;
    const bool fast_encode = DAILY_GENERATE(false, true);

    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};
    pyramid_param.base_quantization_type = "rabitq";
    pyramid_param.precise_quantization_type = "fp32";
    pyramid_param.use_reorder = true;
    pyramid_param.rabitq_bits_per_dim_base = 8;
    pyramid_param.fast_encode_rabitq = fast_encode;

    CAPTURE(fast_encode, pyramid_param.graph_type);
    auto param = GeneratePyramidBuildParametersString(metric, dim, pyramid_param);
    auto index = TestFactory("pyramid", param, true);
    auto dataset = pool.GetDatasetAndCreate(dim, count, metric, /*with_path=*/true);
    TestBuildIndex(index, dataset, true);
    constexpr int64_t topk = 5;
    const auto search_params = GeneratePyramidSearchParametersString(100);
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetDim() <= topk);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid split RaBitQ builds with ODescent",
                             "[ft][pyramid][rabitq]") {
    constexpr int64_t dim = 64;
    constexpr auto metric = "l2";
    constexpr uint64_t count = 256;
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "max_degree": 32,
            "ef_construction": 100,
            "alpha": 1.2,
            "graph_type": "odescent",
            "graph_iter_turn": 3,
            "neighbor_sample_rate": 0.2,
            "no_build_levels": [0],
            "base_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 3,
            "precise_quantization_type": "rabitq",
            "rabitq_bits_per_dim_precise": 5,
            "use_reorder": true,
            "index_min_size": 28
        }}
    }})";

    auto index = TestFactory("pyramid", fmt::format(parameter_temp, metric, dim), true);
    auto dataset = pool.GetDatasetAndCreate(dim, count, metric, /*with_path=*/true);
    TestBuildIndex(index, dataset, true);

    constexpr int64_t topk = 5;
    const auto search_params = GeneratePyramidSearchParametersString(100);
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetDim() <= topk);
    REQUIRE_NOTHROW(index->GetStats());
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid split RaBitQ promotes without raw vectors",
                             "[ft][pyramid][rabitq][add][pipnn]") {
    constexpr int64_t dim = 64;
    constexpr auto metric = "l2";
    constexpr uint64_t count = 128;
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "max_degree": 16,
            "ef_construction": 50,
            "alpha": 1.2,
            "graph_type": "nsw",
            "no_build_levels": [0],
            "base_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 3,
            "precise_quantization_type": "rabitq",
            "rabitq_bits_per_dim_precise": 5,
            "use_reorder": true,
            "index_min_size": 8
        }}
    }})";

    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto param_json = vsag::JsonType::Parse(fmt::format(parameter_temp, metric, dim));
    param_json[vsag::INDEX_PARAM]["graph_type"].SetString(graph_type);
    auto param = param_json.Dump();
    auto index = TestFactory("pyramid", param, true);
    auto dataset = pool.GetDatasetAndCreate(dim, count, metric, /*with_path=*/true);
    TestBuildIndex(index, dataset, true);

    constexpr int64_t topk = 5;
    const auto search_params = GeneratePyramidSearchParametersString(100);
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE_NOTHROW(index->GetStats());

    auto restored = TestFactory("pyramid", param, true);
    TestSerializeBinarySet(index, restored, dataset, search_params, true);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::PyramidTestIndex,
                             "Pyramid MRLE RaBitQ Split",
                             "[ft][pyramid][rabitq_split][MRLE][pipnn]") {
    constexpr int64_t dim = 64;
    constexpr uint64_t count = 256;
    constexpr auto metric = "l2";
    constexpr int64_t topk = 5;

    PyramidParam pyramid_param;
    pyramid_param.graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    pyramid_param.no_build_levels = {0, 1, 2};
    pyramid_param.base_quantization_type = "tq";
    pyramid_param.precise_quantization_type = "rabitq";
    pyramid_param.use_reorder = true;
    pyramid_param.rabitq_bits_per_dim_base = 3;

    CAPTURE(pyramid_param.graph_type);
    const PyramidPathBuildInput input(metric, dim, count, pyramid_param);
    auto param_json = vsag::JsonType::Parse(input.build_params);
    param_json["index_param"]["tq_chain"].SetString("mrle, rabitq");
    param_json["index_param"]["mrle_dim"].SetInt(32);
    param_json["index_param"]["rabitq_bits_per_dim_precise"].SetInt(5);

    const auto build_params = param_json.Dump();
    const auto search_params = GeneratePyramidSearchParametersString(100);
    auto index = TestFactory("pyramid", build_params, true);
    auto dataset = input.MakeDataset();
    TestBuildIndex(index, dataset, true);
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetDim() <= topk);
    REQUIRE_NOTHROW(index->GetStats());

    auto restored = TestFactory("pyramid", build_params, true);
    TestSerializeBinarySet(index, restored, dataset, search_params, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto streamed = TestFactory("pyramid", build_params, true);
    REQUIRE(streamed->DeserializeStreaming(stream).has_value());
    REQUIRE_NOTHROW(streamed->GetStats());
}
