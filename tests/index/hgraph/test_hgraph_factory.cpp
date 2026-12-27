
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

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Factory Test With Exceptions",
                             "[ft][hgraph]") {
    const auto require_invalid_parameters = [&](const std::string& param) {
        // A syntax error must not stand in for the parameter validation under test.
        REQUIRE(nlohmann::json::accept(param));
        INFO(param);
        const auto result = vsag::Factory::CreateIndex(name, param);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    };

    SECTION("Empty parameters") {
        auto param = "{}";
        require_invalid_parameters(param);
    }

    SECTION("No dim param") {
        auto param = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "index_param": {
                "base_quantization_type": "sq8"
            }
        })";
        require_invalid_parameters(param);
    }

    SECTION("Invalid param") {
        auto metric = GENERATE("", "l4", "inner_product", "cosin", "hamming");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, metric);
        require_invalid_parameters(param);
    }

    SECTION("Invalid datatype param") {
        auto datatype = GENERATE("fp32", "uint8_t", "binary", "", "float", "int8");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "{}",
            "metric_type": "l2",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, datatype);
        require_invalid_parameters(param);
    }

    SECTION("Invalid dim param") {
        int dim = GENERATE(-12, -1, 0);
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, dim);
        require_invalid_parameters(param);
        auto float_param = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 3.51,
            "index_param": {
                "base_quantization_type": "sq8"
            }
        })";
        require_invalid_parameters(float_param);
    }

    SECTION("Miss hgraph param") {
        auto param = GENERATE(
            R"({
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {
                }
            })",
            R"({
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35
            })");
        // Both an empty object and an omitted object use the HGraph defaults.
        REQUIRE(nlohmann::json::accept(param));
        INFO(param);
        REQUIRE(vsag::Factory::CreateIndex(name, param).has_value());
    }

    SECTION(
        "Invalid hgraph param "
        "base_quantization_type") {
        auto base_quantization_types = GENERATE("fsa");
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "base_quantization_type": "{}"
                }}
            }})";
        auto param = fmt::format(param_temp, base_quantization_types);
        require_invalid_parameters(param);
    }

    SECTION("Invalid hgraph param key") {
        auto param_keys = GENERATE("base_quantization_types", "base_quantization");
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "{}": "sq8"
                }}
            }})";
        auto param = fmt::format(param_temp, param_keys);
        require_invalid_parameters(param);
    }

    SECTION(
        "Invalid hgraph param "
        "graph_storage_type") {
        auto graph_storage_type = "fsa";
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "graph_storage_type": "{}"
                }}
            }})";
        auto param = fmt::format(param_temp, graph_storage_type);
        require_invalid_parameters(param);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Factory Test With Correct Parameters",
                             "[ft][hgraph]") {
    // bug issue #883
    SECTION("Empty index_param") {
        auto param = R"(
        {
            "dtype": "float32",
            "dim": 128,
            "metric_type": "l2",
            "index_param": {
            }
        })";
        REQUIRE(TestFactory(name, param, true));
    }
    SECTION("pq index_param") {
        auto param = R"(
        {
            "dtype": "float32",
            "dim": 128,
            "metric_type": "l2",
            "index_param": {
                "base_quantization_type": "pq"
            }
        })";
        REQUIRE(TestFactory(name, param, true));
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph parallel build drains worker exceptions",
                             "[ft][hgraph][concurrent][pr]") {
    auto param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 3,
            "use_reorder": true,
            "precise_quantization_type": "fp32",
            "build_by_base": true,
            "max_degree": 26,
            "ef_construction": 100,
            "build_thread_count": 8
        }
    }
    )";
    auto index_result = vsag::Factory::CreateIndex(name, param);
    REQUIRE(index_result.has_value());

    auto dataset = pool.GetDatasetAndCreate(128, 1000, "l2");
    auto build_result = index_result.value()->Build(dataset->base_);
    REQUIRE_FALSE(build_result.has_value());
    REQUIRE(build_result.error().type == vsag::ErrorType::INTERNAL_ERROR);
    REQUIRE(build_result.error().message.find("building the index is not supported using RabbitQ "
                                              "alone") != std::string::npos);
}
