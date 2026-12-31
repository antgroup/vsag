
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

#include "hgraph_parameter.h"

#include <fmt/format.h>

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cmath>
#include <functional>
#include <future>
#include <limits>
#include <numeric>
#include <random>

#include "d2_graph.h"
#include "datacell/graph_datacell_parameter.h"
#include "dataset_impl.h"
#include "hgraph.h"
#include "hgraph_fused_test_utils.h"
#include "index_common_param.h"
#include "inner_string_params.h"
#include "io/memory_io/memory_io_parameter.h"
#include "parameter_test.h"
#include "unittest.h"
#include "vsag/vsag.h"

#define TEST_COMPATIBILITY_CASE(section_name, param_member, val1, val2, expect_compatible) \
    SECTION(section_name) {                                                                \
        HGraphDefaultParam param1;                                                         \
        HGraphDefaultParam param2;                                                         \
        param1.param_member = val1;                                                        \
        param2.param_member = val2;                                                        \
        auto param_str1 = generate_hgraph_param(param1);                                   \
        auto param_str2 = generate_hgraph_param(param2);                                   \
        auto hgraph_param1 = std::make_shared<vsag::HGraphParameter>();                    \
        auto hgraph_param2 = std::make_shared<vsag::HGraphParameter>();                    \
        hgraph_param1->FromString(param_str1);                                             \
        hgraph_param2->FromString(param_str2);                                             \
        if (expect_compatible) {                                                           \
            REQUIRE(hgraph_param1->CheckCompatibility(hgraph_param2));                     \
        } else {                                                                           \
            REQUIRE_FALSE(hgraph_param1->CheckCompatibility(hgraph_param2));               \
        }                                                                                  \
    }

struct HGraphDefaultParam {
    std::string base_codes_io_type = "block_memory_io";
    std::string base_codes_quantization_type = "pq";
    int base_codes_pq_dim = 8;
    std::string precise_codes_io_type = "block_memory_io";
    std::string graph_io_type = "block_memory_io";
    std::string graph_storage_type = "flat";
    std::string precise_codes_quantization_type = "fp32";
    int max_degree = 26;
    bool support_remove = true;
    int remove_flag_bit = 8;
    bool use_attribute_filter = false;
    bool support_duplicate = false;
    bool deduplicate_storage = false;
    float duplicate_distance_threshold = 0.0F;
    bool support_force_remove = false;
    bool use_reorder = true;
};

std::string
generate_hgraph_param(const HGraphDefaultParam& param) {
    static constexpr auto param_str = R"({{
        "base_codes": {{
            "codes_type": "flatten_codes",
            "io_params": {{
                "file_path": "./default_file_path",
                "type": "{}"
            }},
            "quantization_params": {{
                "pca_dim": 0,
                "pq_dim": {},
                "sq4_uniform_trunc_rate": 0.05,
                "type": "{}"
            }}
        }},
        "build_by_base": false,
        "extra_info": {{
            "io_params": {{
                "file_path": "./default_file_path",
                "type": "block_memory_io"
            }}
        }},
        "graph": {{
            "graph_storage_type": "{}",
            "init_capacity": 100,
            "io_params": {{
                "file_path": "./default_file_path",
                "type": "block_memory_io"
            }},
            "max_degree": {},
            "support_remove": {},
            "remove_flag_bit": {}
        }},
        "ignore_reorder": false,
        "precise_codes": {{
            "codes_type": "flatten_codes",
            "io_params": {{
                "file_path": "./default_file_path",
                "type": "{}"
            }},
            "quantization_params": {{
                "pca_dim": 0,
                "pq_dim": 1,
                "sq4_uniform_trunc_rate": 0.05,
                "type": "{}"
            }}
        }},
        "type": "hgraph",
        "use_attribute_filter": {},
        "use_reorder": {},
        "support_duplicate": {},
        "deduplicate_storage": {},
        "duplicate_distance_threshold": {},
        "support_force_remove": {}
    }})";

    return fmt::format(param_str,
                       param.base_codes_io_type,
                       param.base_codes_pq_dim,
                       param.base_codes_quantization_type,
                       param.graph_storage_type,
                       param.max_degree,
                       param.support_remove,
                       param.remove_flag_bit,
                       param.precise_codes_io_type,
                       param.precise_codes_quantization_type,
                       param.use_attribute_filter,
                       param.use_reorder,
                       param.support_duplicate,
                       param.deduplicate_storage,
                       param.duplicate_distance_threshold,
                       param.support_force_remove);
}

// clang-format off
TEST_CASE("HGraph Parameters CheckCompatibility", "[ut][HGraphParameter][CheckCompatibility]") {
    SECTION("wrong parameter type") {
        HGraphDefaultParam default_param;
        auto param_str = generate_hgraph_param(default_param);
        auto param = std::make_shared<vsag::HGraphParameter>();
        param->FromString(param_str);
        REQUIRE(param->CheckCompatibility(param));
        REQUIRE_FALSE(param->CheckCompatibility(std::make_shared<vsag::EmptyParameter>()));
    }

    TEST_COMPATIBILITY_CASE(
        "different base codes io type", base_codes_io_type, "memory_io", "block_memory_io", true)
    TEST_COMPATIBILITY_CASE("different pq dim", base_codes_pq_dim, 8, 16, false)
    TEST_COMPATIBILITY_CASE("different base codes quantization type",
                            base_codes_quantization_type,
                            "sq4",
                            "sq8",
                            false)
    TEST_COMPATIBILITY_CASE("different graph type", graph_storage_type, "flat", "compressed", false)
    TEST_COMPATIBILITY_CASE("different max degree", max_degree, 26, 30, false)
    TEST_COMPATIBILITY_CASE("different support remove", support_remove, true, false, false)
    TEST_COMPATIBILITY_CASE("different remove flag bit", remove_flag_bit, 8, 16, false)
    TEST_COMPATIBILITY_CASE("different use reorder", use_reorder, true, false, false)
    TEST_COMPATIBILITY_CASE("different precise codes io type",
                            precise_codes_io_type,
                            "memory_io",
                            "block_memory_io",
                            true)
    TEST_COMPATIBILITY_CASE("different precise codes quantization type",
                            precise_codes_quantization_type,
                            "fp32",
                            "sq8",
                            false)
    TEST_COMPATIBILITY_CASE(
        "different use attribute filter", use_attribute_filter, true, false, false)
    TEST_COMPATIBILITY_CASE("different support duplicate", support_duplicate, true, false, false)
    SECTION("different deduplicate storage") {
        HGraphDefaultParam param1;
        HGraphDefaultParam param2;
        param1.support_duplicate = true;
        param2.support_duplicate = true;
        param1.deduplicate_storage = true;
        param2.deduplicate_storage = false;
        auto hgraph_param1 = std::make_shared<vsag::HGraphParameter>();
        auto hgraph_param2 = std::make_shared<vsag::HGraphParameter>();
        hgraph_param1->FromString(generate_hgraph_param(param1));
        hgraph_param2->FromString(generate_hgraph_param(param2));
        REQUIRE_FALSE(hgraph_param1->CheckCompatibility(hgraph_param2));
    }
    TEST_COMPATIBILITY_CASE("different duplicate distance threshold",
                            duplicate_distance_threshold,
                            0.0F,
                            0.1F,
                            false)
    TEST_COMPATIBILITY_CASE(
        "different support force remove", support_force_remove, true, false, false)
    SECTION("conjugate graph is backward compatible") {
        HGraphDefaultParam default_param;
        auto param_str = generate_hgraph_param(default_param);
        auto enabled = std::make_shared<vsag::HGraphParameter>();
        auto disabled = std::make_shared<vsag::HGraphParameter>();
        enabled->FromString(param_str);
        disabled->FromString(param_str);
        enabled->use_conjugate_graph = true;

        REQUIRE(enabled->CheckCompatibility(disabled));
        REQUIRE_FALSE(disabled->CheckCompatibility(enabled));
    }
}
// clang-format on

TEST_CASE("HGraph maps support_duplicate to graph parameter", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "base_io_type": "block_memory_io",
        "precise_quantization_type": "fp32",
        "precise_io_type": "block_memory_io",
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "support_duplicate": true,
        "deduplicate_storage": true,
        "duplicate_distance_threshold": 0.25,
        "use_reorder": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto hgraph_param = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(hgraph_param);

    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->support_duplicate);
    REQUIRE(typed_param->deduplicate_storage);
    REQUIRE(typed_param->duplicate_distance_threshold == 0.25F);
    REQUIRE(typed_param->bottom_graph_param->support_duplicate_);
}

TEST_CASE("HGraph maps conjugate graph parameters", "[ut][HGraphParameter]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto external = vsag::JsonType::Parse(R"({"use_conjugate_graph": true})");
    auto mapped = std::dynamic_pointer_cast<vsag::HGraphParameter>(
        vsag::HGraph::CheckAndMappingExternalParam(external, common_param));
    REQUIRE(mapped != nullptr);
    REQUIRE(mapped->use_conjugate_graph);
    REQUIRE(mapped->ToJson()[vsag::PARAMETER_USE_CONJUGATE_GRAPH].GetBool());

    auto enabled = vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph":{"ef_search":10,"use_conjugate_graph_search":true}})");
    REQUIRE(enabled.use_conjugate_graph_search);
    auto disabled = vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph":{"ef_search":10,"use_conjugate_graph_search":false}})");
    REQUIRE_FALSE(disabled.use_conjugate_graph_search);
}

TEST_CASE("HGraph maps resize increase count bit", "[ut][HGraphParameter]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto default_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(
        vsag::HGraph::CheckAndMappingExternalParam(vsag::JsonType::Parse("{}"), common_param));
    REQUIRE(default_param != nullptr);
    REQUIRE(default_param->resize_increase_count_bit == vsag::DEFAULT_RESIZE_INCREASE_COUNT_BIT);

    auto configured_param =
        std::dynamic_pointer_cast<vsag::HGraphParameter>(vsag::HGraph::CheckAndMappingExternalParam(
            vsag::JsonType::Parse(R"({"resize_increase_count_bit": 1})"), common_param));
    REQUIRE(configured_param != nullptr);
    REQUIRE(configured_param->resize_increase_count_bit == 1);
    REQUIRE(configured_param->ToJson()[vsag::RESIZE_INCREASE_COUNT_BIT].GetUint64() == 1);

    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(
        vsag::JsonType::Parse(R"({"resize_increase_count_bit": 0})"), common_param));
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(
        vsag::JsonType::Parse(R"({"resize_increase_count_bit": 32})"), common_param));
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(
        vsag::JsonType::Parse(R"({"resize_increase_count_bit": 1.5})"), common_param));
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(
        vsag::JsonType::Parse(R"({"resize_increase_count_bit": -1})"), common_param));
}

TEST_CASE("HGraph maps train sample count", "[ut][HGraphParameter][train_sample_count]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto default_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(
        vsag::HGraph::CheckAndMappingExternalParam(vsag::JsonType::Parse("{}"), common_param));
    REQUIRE(default_param != nullptr);
    REQUIRE(default_param->train_sample_count == 65536L);
    REQUIRE(std::string(vsag::HGRAPH_TRAIN_SAMPLE_COUNT) == "train_sample_count");

    auto configured_param =
        std::dynamic_pointer_cast<vsag::HGraphParameter>(vsag::HGraph::CheckAndMappingExternalParam(
            vsag::JsonType::Parse(R"({"train_sample_count": 500000})"), common_param));
    REQUIRE(configured_param != nullptr);
    REQUIRE(configured_param->train_sample_count == 500000L);
    REQUIRE(configured_param->ToJson()[vsag::TRAIN_SAMPLE_COUNT_KEY].GetInt() == 500000L);

    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(
        vsag::JsonType::Parse(R"({"train_sample_count": 511})"), common_param));
}

TEST_CASE("HGraph rejects deduplicate_storage without support_duplicate", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "base_io_type": "block_memory_io",
        "precise_quantization_type": "fp32",
        "precise_io_type": "block_memory_io",
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "support_duplicate": false,
        "deduplicate_storage": true,
        "use_reorder": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
}

TEST_CASE("HGraph rejects deduplicate_storage with force remove", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "base_io_type": "block_memory_io",
        "precise_quantization_type": "fp32",
        "precise_io_type": "block_memory_io",
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "support_duplicate": true,
        "deduplicate_storage": true,
        "support_force_remove": true,
        "use_reorder": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
}

TEST_CASE("HGraph maps flat MCI parameters", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "base_io_type": "block_memory_io",
        "precise_quantization_type": "fp32",
        "precise_io_type": "block_memory_io",
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "use_reorder": true,
        "use_mci": false,
        "mci_mcs": 8,
        "mci_clique_max": 4,
        "mci_alpha": 1.2,
        "mci_knng_source": "odescent",
        "mci_incremental_join_ratio_threshold": 0.7,
        "mci_incremental_degree_min": 70,
        "mci_incremental_clique_max": 4,
        "mci_delete_clique_size_threshold": 5,
        "mci_delete_node_mct_threshold": 2
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto hgraph_param = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(hgraph_param);

    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->mci_parameters.enabled);
    REQUIRE(typed_param->mci_parameters.mcs == 8);
    REQUIRE(typed_param->mci_parameters.clique_max == 4);
    REQUIRE(typed_param->mci_parameters.alpha == 1.2F);
    REQUIRE(typed_param->mci_parameters.knng_source == "odescent");
    REQUIRE(typed_param->mci_parameters.incremental_join_ratio_threshold == 0.7F);
    REQUIRE(typed_param->mci_parameters.incremental_degree_min == 70);
    REQUIRE(typed_param->mci_parameters.incremental_clique_max == 4);
    REQUIRE(typed_param->mci_parameters.delete_clique_size_threshold == 5);
    REQUIRE(typed_param->mci_parameters.delete_node_mct_threshold == 2);

    auto json = typed_param->ToJson();
    REQUIRE_FALSE(json.Contains("mci"));
    REQUIRE(json["use_mci"].GetBool());
    REQUIRE(json["mci_mcs"].GetInt() == 8);
    REQUIRE(json["mci_clique_max"].GetInt() == 4);
    REQUIRE(json["mci_alpha"].GetFloat() == 1.2F);
    REQUIRE(json["mci_knng_source"].GetString() == "odescent");
    REQUIRE(json["mci_delete_clique_size_threshold"].GetInt() == 5);
    REQUIRE(json["mci_delete_node_mct_threshold"].GetInt() == 2);
}

TEST_CASE("HGraph MCI deletion threshold defaults and overrides round-trip",
          "[ut][HGraphParameter][mci]") {
    const vsag::HGraphMCIParameters defaults;
    REQUIRE(defaults.delete_clique_size_threshold == 30);
    REQUIRE(defaults.delete_node_mct_threshold == 3);
    const bool explicit_threshold = GENERATE(false, true);
    auto json = vsag::JsonType::Parse(R"({"base_quantization_type":"fp32",
        "graph_type":"nsw","max_degree":32,"ef_construction":100,"use_mci":true})");
    if (explicit_threshold) {
        // Preserve explicitly configured historical thresholds rather than replacing them.
        json["mci_delete_clique_size_threshold"].SetInt(3);
    }
    vsag::IndexCommonParam common;
    common.dim_ = 16;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    const auto mapped = vsag::HGraph::CheckAndMappingExternalParam(json, common);
    const auto param = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);
    REQUIRE(param != nullptr);
    const uint64_t expected = explicit_threshold ? 3 : 30;
    REQUIRE(param->mci_parameters.delete_clique_size_threshold == expected);
    REQUIRE(param->mci_parameters.delete_node_mct_threshold == 3);
    REQUIRE(param->ToJson()["mci_delete_clique_size_threshold"].GetInt() == expected);
    auto restored = std::make_shared<vsag::HGraphParameter>(param->ToJson());
    REQUIRE(restored->mci_parameters.delete_clique_size_threshold == expected);
    REQUIRE(restored->CheckCompatibility(param));
}

TEST_CASE("HGraph MCI incremental degree targets round-trip and validate",
          "[ut][HGraphParameter][mci][degree_add]") {
    vsag::HGraphMCIParameters defaults;
    REQUIRE(defaults.IncrementalDegreeTarget(0) == 0);
    REQUIRE(defaults.IncrementalDegreeTarget(1) == 0);
    REQUIRE(defaults.IncrementalDegreeTarget(2) == 1);
    REQUIRE(defaults.incremental_degree_min == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(50) == 49);
    REQUIRE(defaults.IncrementalDegreeTarget(51) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(70) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(71) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(100) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(101) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(6000) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(9999) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(10000) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(19999) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(20000) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(509999) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(510000) == 51);
    REQUIRE(defaults.IncrementalDegreeTarget(800000) == 80);
    REQUIRE(defaults.IncrementalDegreeTarget(3241378) == 100);
    defaults.mcs = 32;
    REQUIRE(defaults.IncrementalDegreeTarget(32) == 31);
    REQUIRE(defaults.IncrementalDegreeTarget(10000) == 50);
    REQUIRE(defaults.IncrementalDegreeTarget(3241378) == 50);
    defaults.mcs = 200;
    defaults.incremental_degree_min = 40;
    REQUIRE(defaults.IncrementalDegreeTarget(10000) == 40);
    defaults.incremental_degree_min = 100;
    REQUIRE(defaults.IncrementalDegreeTarget(100) == 99);
    REQUIRE(defaults.IncrementalDegreeTarget(10000) == 100);
    defaults.incremental_degree_min = 70;
    REQUIRE(defaults.IncrementalDegreeTarget(10000) == 70);
    defaults.mcs = 400;
    REQUIRE(defaults.IncrementalDegreeTarget(1500000) == 150);
    REQUIRE(defaults.IncrementalDegreeTarget(3241378) == 200);
    defaults.mcs = 1;
    REQUIRE(defaults.IncrementalDegreeTarget(3241378) == 70);
    defaults.mcs = 200;
    defaults.incremental_degree_n_divisor = 1;
    defaults.incremental_degree_mcs_divisor = 1;
    REQUIRE(defaults.IncrementalDegreeTarget(3) == 2);

    const std::string key = GENERATE("mci_incremental_degree_min",
                                     "mci_incremental_degree_n_divisor",
                                     "mci_incremental_degree_mcs_divisor");
    CAPTURE(key);
    auto json = vsag::JsonType::Parse(R"({"base_quantization_type":"fp32",
        "graph_type":"nsw","max_degree":32,"ef_construction":100})");
    json[key].SetInt(4);
    vsag::IndexCommonParam common;
    common.dim_ = 16;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    const auto mapped = vsag::HGraph::CheckAndMappingExternalParam(json, common);
    const auto param = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);
    REQUIRE(param->mci_parameters.enabled);
    REQUIRE(param->mci_parameters.incremental_degree_min ==
            (key == "mci_incremental_degree_min" ? 4 : 50));
    REQUIRE(param->ToJson()["mci_incremental_degree_min"].GetInt() ==
            (key == "mci_incremental_degree_min" ? 4 : 50));
    REQUIRE(param->ToJson()[key].GetInt() == 4);
    auto restored = std::make_shared<vsag::HGraphParameter>(param->ToJson());
    REQUIRE(restored->CheckCompatibility(param));
    auto changed = param->ToJson();
    changed[key].SetInt(5);
    auto incompatible = std::make_shared<vsag::HGraphParameter>(changed);
    REQUIRE_FALSE(incompatible->CheckCompatibility(param));
    for (int invalid : {0, -1}) {
        json[key].SetInt(invalid);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(json, common));
    }
}

TEST_CASE("HGraph configures whole-clique retirement as an optional maintenance policy",
          "[ut][HGraphParameter][mci][clique_retirement]") {
    auto json = vsag::JsonType::Parse(R"({"base_quantization_type":"fp32","graph_type":"nsw",
        "max_degree":32,"ef_construction":100})");
    vsag::IndexCommonParam common;
    common.dim_ = 16;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto parse = [&]() {
        return std::dynamic_pointer_cast<vsag::HGraphParameter>(
            vsag::HGraph::CheckAndMappingExternalParam(json, common));
    };
    constexpr auto key = "mci_clique_retirement_interval";
    const auto defaults = parse();
    REQUIRE(defaults->mci_parameters.clique_retirement_interval == 0);
    REQUIRE_FALSE(defaults->mci_parameters.enabled);
    REQUIRE_FALSE(defaults->ToJson().Contains(key));
    json[key].SetInt(0);
    REQUIRE(parse()->mci_parameters.clique_retirement_interval == 0);
    REQUIRE_FALSE(parse()->mci_parameters.enabled);
    json[key].SetInt(10000);
    const auto enabled = parse();
    const vsag::HGraphParameter restored(enabled->ToJson());
    REQUIRE(restored.mci_parameters.clique_retirement_interval == 10000);
    REQUIRE(restored.mci_parameters.enabled);
    constexpr auto max_interval = std::numeric_limits<uint64_t>::max();
    json[key].SetUint64(max_interval);
    REQUIRE(parse()->ToJson()[key].GetUint64() == max_interval);
    json[key].SetInt(0);
    json["use_mci"].SetBool(true);
    REQUIRE(restored.CheckCompatibility(parse()));
    json[key].SetInt(-1);
    REQUIRE_THROWS(parse());
    json[key].SetFloat(1.5F);
    REQUIRE_THROWS(parse());
}

TEST_CASE("HGraph enables MCI from any public trigger", "[ut][HGraphParameter]") {
    auto make_param = []() {
        return vsag::JsonType::Parse(R"({
            "base_quantization_type": "fp32",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 100
        })");
    };
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto is_mci_enabled = [&](const vsag::JsonType& param) {
        auto mapped = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
        auto typed = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);
        REQUIRE(typed != nullptr);
        return typed->mci_parameters.enabled;
    };

    SECTION("disabled without a trigger") {
        auto param = make_param();
        param["use_mci"].SetBool(false);
        REQUIRE_FALSE(is_mci_enabled(param));
    }
    SECTION("use_mci true") {
        auto param = make_param();
        param["use_mci"].SetBool(true);
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("nested parameters are rejected") {
        auto param = make_param();
        param["mci"].SetJson(vsag::JsonType::Parse(R"({"mcs": 8})"));
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("mci_mcs") {
        auto param = make_param();
        param["mci_mcs"].SetInt(8);
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("mci_clique_max") {
        auto param = make_param();
        param["mci_clique_max"].SetInt(4);
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("mci_alpha") {
        auto param = make_param();
        param["mci_alpha"].SetFloat(1.2F);
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("mci_knng_source") {
        auto param = make_param();
        param["mci_knng_source"].SetString("odescent");
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("mci_incremental_join_ratio_threshold") {
        auto param = make_param();
        param["mci_incremental_join_ratio_threshold"].SetFloat(0.7F);
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("mci_incremental_degree_min") {
        auto param = make_param();
        param["mci_incremental_degree_min"].SetInt(70);
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("mci_incremental_clique_max") {
        auto param = make_param();
        param["mci_incremental_clique_max"].SetInt(4);
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("mci_delete_clique_size_threshold") {
        auto param = make_param();
        param["mci_delete_clique_size_threshold"].SetInt(3);
        REQUIRE(is_mci_enabled(param));
    }
    SECTION("mci_delete_node_mct_threshold") {
        auto param = make_param();
        param["mci_delete_node_mct_threshold"].SetInt(3);
        REQUIRE(is_mci_enabled(param));
    }

    SECTION("internal knng path is rejected") {
        auto param = make_param();
        param["mci_knng_path"].SetString("/build-host/graph.bin");
        REQUIRE_THROWS(is_mci_enabled(param));
    }
}

TEST_CASE("HGraph accepts MCI with force remove", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "support_force_remove": true,
        "use_mci": true
    })");
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    REQUIRE_NOTHROW(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    param["support_duplicate"].SetBool(true);
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
}

TEST_CASE("HGraph rejects invalid flat MCI parameters", "[ut][HGraphParameter]") {
    auto make_param = []() {
        return vsag::JsonType::Parse(R"({
            "base_quantization_type": "fp32",
            "base_io_type": "block_memory_io",
            "precise_quantization_type": "fp32",
            "precise_io_type": "block_memory_io",
            "graph_io_type": "block_memory_io",
            "graph_storage_type": "flat",
            "graph_type": "odescent",
            "max_degree": 32,
            "ef_construction": 100,
            "use_reorder": true,
            "mci_mcs": 8,
            "mci_clique_max": 4,
            "mci_incremental_degree_min": 70,
            "mci_incremental_clique_max": 4,
            "mci_delete_clique_size_threshold": 3,
            "mci_delete_node_mct_threshold": 3
        })");
    };
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    SECTION("mci_mcs") {
        auto param = make_param();
        param["mci_mcs"].SetInt(-1);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("mci_clique_max") {
        auto param = make_param();
        param["mci_clique_max"].SetInt(-1);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("mci_incremental_degree_min") {
        auto param = make_param();
        param["mci_incremental_degree_min"].SetInt(-1);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("mci_incremental_clique_max") {
        auto param = make_param();
        param["mci_incremental_clique_max"].SetInt(-1);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("mci_delete_clique_size_threshold") {
        auto param = make_param();
        param["mci_delete_clique_size_threshold"].SetInt(0);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("mci_delete_node_mct_threshold") {
        auto param = make_param();
        param["mci_delete_node_mct_threshold"].SetInt(0);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("mci_knng_source") {
        auto param = make_param();
        param["mci_knng_source"].SetString("unknown");
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }
}

TEST_CASE("HGraph Search Parameters parse MCI seed ratio", "[ut][HGraphParameter]") {
    auto params = vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "use_mci": true,
            "mci_seed_ratio": 0.25
        }
    })");

    REQUIRE(params.use_mci);
    REQUIRE(std::abs(params.mci_seed_ratio - 0.25F) < 1e-5F);

    auto defaults = vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200
        }
    })");
    REQUIRE(defaults.mci_seed_ratio == 0.1F);
    REQUIRE(defaults.mci_hgraph_valid_ratio_threshold == 0.05F);

    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "mci_seed_count": 64
        }
    })"));
    auto unbounded = vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "mci_seed_ratio": 100.0
        }
    })");
    REQUIRE(unbounded.mci_seed_ratio == 100.0F);

    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "mci_seed_ratio": -0.1
        }
    })"));
}

TEST_CASE("HGraph PathSeer traversal is opt-in", "[ut][HGraphSearchParameters][pathseer]") {
    using Params = vsag::HGraphSearchParameters;
    const auto defaults = Params::FromJson(R"({"hgraph":{"ef_search":64}})");
    REQUIRE_FALSE(defaults.use_pathseer);

    const auto enabled = Params::FromJson(R"({"hgraph":{"ef_search":64,"use_pathseer":true}})");
    REQUIRE(enabled.use_pathseer);
    REQUIRE(enabled.use_mci == defaults.use_mci);
    REQUIRE_FALSE(enabled.use_hybrid_traversal);

    const auto disabled = Params::FromJson(R"({"hgraph":{"ef_search":64,"use_pathseer":false}})");
    REQUIRE_FALSE(disabled.use_pathseer);
    REQUIRE_THROWS(Params::FromJson(R"({"hgraph":{"ef_search":64,"use_pathseer":1}})"));
}

TEST_CASE("HGraph Search Parameters parse hybrid traversal and seed coverage",
          "[ut][HGraphParameter]") {
    auto defaults = vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200
        }
    })");
    REQUIRE_FALSE(defaults.use_hybrid_traversal);
    REQUIRE(defaults.hybrid_vob == 0.0);
    REQUIRE(defaults.hybrid_filter_cost_ratio == 1.0);
    REQUIRE(defaults.mci_seed_coverage == 1.0F);
    REQUIRE(defaults.mci_seed_max_count == 32768);

    auto params = vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "use_hybrid_traversal": true,
            "hybrid_vob": 32.0,
            "hybrid_filter_cost_ratio": 2.5,
            "mci_seed_coverage": 0.1,
            "mci_seed_max_count": 4096
        }
    })");
    REQUIRE(params.use_hybrid_traversal);
    REQUIRE(params.hybrid_vob == 32.0);
    REQUIRE(params.hybrid_filter_cost_ratio == 2.5);
    REQUIRE(params.mci_seed_coverage == 0.1F);
    REQUIRE(params.mci_seed_max_count == 4096);

    // hybrid_vob <= 0 is the documented way to disable the early stop, not an error.
    auto unbounded = vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "use_hybrid_traversal": true,
            "hybrid_vob": 0.0
        }
    })");
    REQUIRE(unbounded.hybrid_vob == 0.0);

    // mci_seed_max_count == 0 means "unlimited" and must be accepted.
    auto unlimited = vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "mci_seed_max_count": 0
        }
    })");
    REQUIRE(unlimited.mci_seed_max_count == 0);

    for (const auto* bad : {R"({"hgraph":{"ef_search":200,"hybrid_vob":-1.0}})",
                            R"({"hgraph":{"ef_search":200,"hybrid_filter_cost_ratio":-0.5}})",
                            R"({"hgraph":{"ef_search":200,"mci_seed_coverage":-0.1}})",
                            R"({"hgraph":{"ef_search":200,"mci_seed_max_count":-1}})"}) {
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(bad));
    }
}

TEST_CASE("HGraph Search Parameters parse RaBitQ error rate", "[ut][HGraphParameter]") {
    auto params = vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "rabitq_one_bit_search": true,
            "rabitq_error_rate": 2.5
        }
    })");

    REQUIRE(params.ef_search == 200);
    REQUIRE(params.rabitq_one_bit_search);
    REQUIRE(std::abs(params.rabitq_error_rate - 2.5F) < 1e-5F);

    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(R"({
        "hgraph": {
            "ef_search": 200,
            "rabitq_error_rate": 0.0
        }
    })"));
}

TEST_CASE("HGraph Search Parameters reject ef_search integer overflow",
          "[ut][HGraphSearchParameters][ef_search]") {
    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph": {"ef_search": 9223372036854775808}})"));
}

TEST_CASE("HGraph Search Parameters reject wrong types for optional fields",
          "[ut][HGraphSearchParameters][type_guard]") {
    // hops_limit: now guarded by read_optional_uint32 — rejecting oversized, float, bool.
    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph": {"ef_search": 40, "hops_limit": 4294967296}})"));
    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph": {"ef_search": 40, "hops_limit": 3.5}})"));
    // The four original bare GetBool() keys now reject non-bool values.
    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph": {"ef_search": 40, "use_extra_info_filter": 1}})"));
    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph": {"ef_search": 40, "rabitq_one_bit_search": 1}})"));
    REQUIRE_THROWS(
        vsag::HGraphSearchParameters::FromJson(R"({"hgraph": {"ef_search": 40, "use_mci": 1}})"));
    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph": {"ef_search": 40, "use_hybrid_traversal": 1}})"));
    // Additional keys that the read_optional_* helpers now type-guard.
    // bool fields
    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph": {"ef_search": 40, "use_conjugate_graph_search": 1}})"));
    // int64_t field
    REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
        R"({"hgraph": {"ef_search": 40, "mci_seed_max_count": "not_a_number"}})"));
    // float fields (read_optional_float)
    for (const auto& key : {"mci_seed_ratio",
                            "mci_seed_coverage",
                            "hgraph_valid_ratio_threshold",
                            "brute_force_threshold",
                            "rabitq_error_rate",
                            "skip_ratio"}) {
        auto json = fmt::format(R"({{"hgraph":{{"ef_search":40,"{}":"not_a_number"}}}})", key);
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(json));
    }
    // double fields (read_optional_hybrid_cost)
    for (const auto& key : {"hybrid_vob", "hybrid_filter_cost_ratio"}) {
        auto json = fmt::format(R"({{"hgraph":{{"ef_search":40,"{}":"not_a_number"}}}})", key);
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(json));
    }
}

TEST_CASE("HGraph maps label_remap_type to inner index parameter", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "base_io_type": "block_memory_io",
        "precise_quantization_type": "fp32",
        "precise_io_type": "block_memory_io",
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "label_remap_type": "robin",
        "use_reorder": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto hgraph_param = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(hgraph_param);

    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->bottom_graph_param != nullptr);
    REQUIRE(typed_param->label_remap_type == vsag::LabelRemapType::ROBIN);
}

TEST_CASE("HGraphSearchParameters rejects invalid distance early stop settings",
          "[ut][HGraphSearchParameters][distance_early_stop]") {
    // A misspelt key must fail rather than fall back to the default.
    for (const auto& value : {"null",
                              "[]",
                              "true",
                              "{}",
                              R"({"type":"other","alpha":1.1})",
                              R"({"type":"distance","alpha":0.9})",
                              R"({"type":"distance","alpha":-1})",
                              R"({"type":"distance","alpha":"1.1"})",
                              R"({"type":"distance","alpha":1e100})",
                              R"({"type":"distance","alfa":1.1})",
                              R"({"type":"distance","alpha":1.1,"extra":true})"}) {
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
            std::string(R"({"hgraph":{"ef_search":64,"early_stop":)") + value + "}}"));
    }
}

TEST_CASE("HGraphSearchParameters picks the early-stop alpha for a search",
          "[ut][HGraphSearchParameters][distance_early_stop]") {
    using vsag::HGraphSearchParameters;
    // The documented defaults, written as literals so that a change to the constants fails here.
    REQUIRE(HGraphSearchParameters::DefaultDistanceEarlyStopAlpha(0) == Catch::Approx(1.85));
    REQUIRE(HGraphSearchParameters::DefaultDistanceEarlyStopAlpha(1) == Catch::Approx(1.85));
    REQUIRE(HGraphSearchParameters::DefaultDistanceEarlyStopAlpha(10) == 1.5F);
    REQUIRE(HGraphSearchParameters::DefaultDistanceEarlyStopAlpha(30) ==
            Catch::Approx(1.5 - 0.35 * std::log10(3.0)));
    REQUIRE(HGraphSearchParameters::DefaultDistanceEarlyStopAlpha(100) == 1.15F);
    REQUIRE(HGraphSearchParameters::DefaultDistanceEarlyStopAlpha(1000) == 1.15F);

    const auto off = HGraphSearchParameters::FromJson(R"({"hgraph":{"ef_search":64}})");
    const auto given = HGraphSearchParameters::FromJson(
        R"({"hgraph":{"ef_search":64,"early_stop":{"type":"distance","alpha":1.25}}})");
    const auto omitted = HGraphSearchParameters::FromJson(
        R"({"hgraph":{"ef_search":64,"early_stop":{"type":"distance"}}})");
    const auto disabled =
        HGraphSearchParameters::FromJson(R"({"hgraph":{"ef_search":64,"early_stop":false}})");
    REQUIRE_FALSE(off.has_early_stop);
    REQUIRE(disabled.has_early_stop);
    REQUIRE_FALSE(disabled.early_stop);
    REQUIRE(disabled.DistanceEarlyStopAlpha(126, 100) == 0.0F);
    REQUIRE(given.has_early_stop);
    REQUIRE(off.DistanceEarlyStopAlpha(126, 100) == 0.0F);
    REQUIRE(given.DistanceEarlyStopAlpha(126, 100) == 1.25F);
    REQUIRE(omitted.DistanceEarlyStopAlpha(126, 100) == 1.15F);
    // A search width of at most 1.25 k skips the rule.
    for (const auto& [ef, k] :
         std::vector<std::pair<uint64_t, int64_t>>{{125, 100}, {10, 8}, {1, 1}}) {
        REQUIRE(given.DistanceEarlyStopAlpha(ef, k) == 0.0F);
        REQUIRE(given.DistanceEarlyStopAlpha(ef + 1, k) == 1.25F);
    }
}

TEST_CASE("HGraphSearchParameters parses brute_force_threshold",
          "[ut][HGraphSearchParameters][brute_force_threshold]") {
    SECTION("default is 0") {
        auto params = vsag::HGraphSearchParameters::FromJson(R"({"hgraph": {"ef_search": 32}})");
        REQUIRE(params.brute_force_threshold == 0.0F);
        REQUIRE_FALSE(params.has_brute_force_threshold);
    }

    SECTION("accepts values in [0, 1]") {
        auto params = vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "brute_force_threshold": 0.25}})");
        REQUIRE(params.brute_force_threshold == 0.25F);
        REQUIRE(params.has_brute_force_threshold);

        params = vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "brute_force_threshold": 1.0}})");
        REQUIRE(params.brute_force_threshold == 1.0F);

        params = vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "brute_force_threshold": 0.0}})");
        REQUIRE(params.brute_force_threshold == 0.0F);
        REQUIRE(params.has_brute_force_threshold);
    }

    SECTION("rejects out-of-range values") {
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "brute_force_threshold": -0.1}})"));
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "brute_force_threshold": 1.5}})"));
    }
}

TEST_CASE("HGraphSearchParameters parses skip_ratio and skip_strategy",
          "[ut][HGraphSearchParameters][skip_ratio]") {
    SECTION("default values") {
        auto params = vsag::HGraphSearchParameters::FromJson(R"({"hgraph": {"ef_search": 32}})");
        REQUIRE(params.skip_ratio == 0.2F);
        REQUIRE(params.skip_strategy_type ==
                vsag::FilterSearchSkipStrategyType::DETERMINISTIC_ACCUMULATIVE);
    }

    SECTION("custom skip_ratio") {
        auto params = vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "skip_ratio": 0.5}})");
        REQUIRE(params.skip_ratio == 0.5F);
    }

    SECTION("custom skip_strategy") {
        auto params = vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "skip_strategy": "deterministic_accumulative"}})");
        REQUIRE(params.skip_strategy_type ==
                vsag::FilterSearchSkipStrategyType::DETERMINISTIC_ACCUMULATIVE);
    }

    SECTION("both skip_ratio and skip_strategy") {
        auto params = vsag::HGraphSearchParameters::FromJson(
            R"(
                {
                    "hgraph": {
                        "ef_search": 32,
                        "skip_ratio": 0.3,
                        "skip_strategy": "deterministic_accumulative"
                    }
                })");
        REQUIRE(params.skip_ratio == 0.3F);
        REQUIRE(params.skip_strategy_type ==
                vsag::FilterSearchSkipStrategyType::DETERMINISTIC_ACCUMULATIVE);
    }

    SECTION("random skip_strategy") {
        auto params = vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "skip_strategy": "random"}})");
        REQUIRE(params.skip_strategy_type == vsag::FilterSearchSkipStrategyType::RANDOM);
    }

    SECTION("skip_ratio out of range - too high") {
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "skip_ratio": 1.5}})"));
    }

    SECTION("skip_ratio out of range - negative") {
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "skip_ratio": -0.1}})"));
    }

    SECTION("skip_strategy rejects unknown values") {
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "skip_strategy": "unknown"}})"));
    }

    SECTION("skip_strategy rejects non-string values") {
        REQUIRE_THROWS(vsag::HGraphSearchParameters::FromJson(
            R"({"hgraph": {"ef_search": 32, "skip_strategy": 123}})"));
    }
}

TEST_CASE("HGraph maps support_force_remove to inner parameter", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "base_io_type": "block_memory_io",
        "precise_quantization_type": "fp32",
        "precise_io_type": "block_memory_io",
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "support_force_remove": true,
        "use_reorder": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto hgraph_param = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(hgraph_param);

    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->support_force_remove);
}

TEST_CASE("HGraph maps RaBitQ x+y split params", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "base_io_type": "block_memory_io",
        "base_file_path": "/tmp/vsag_rabitq_split_base",
        "base_supplement_io_type": "async_io",
        "base_supplement_file_path": "/tmp/vsag_rabitq_split_supplement",
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "use_reorder": true,
        "reorder_source": "base"
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto hgraph_param = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(hgraph_param);

    REQUIRE(typed_param != nullptr);
    REQUIRE_FALSE(typed_param->store_raw_vector);
    REQUIRE(typed_param->raw_vector_param == nullptr);
    auto base_json = typed_param->base_codes_param->ToJson();
    REQUIRE(base_json["codes_type"].GetString() == std::string("rabitq_split"));
    REQUIRE(base_json["io_params"]["type"].GetString() == std::string("block_memory_io"));
    REQUIRE(typed_param->base_codes_param->supplement_io_parameter != nullptr);
    REQUIRE(typed_param->base_codes_param->supplement_io_parameter->GetTypeName() ==
            std::string("async_io"));
    REQUIRE(base_json["supplement_io_params"]["type"].GetString() == std::string("async_io"));
    REQUIRE(base_json["supplement_io_params"]["file_path"].GetString() ==
            std::string("/tmp/vsag_rabitq_split_supplement"));
    REQUIRE(base_json["quantization_params"]["rabitq_version"].GetString() == std::string("split"));
    REQUIRE(base_json["quantization_params"]["rabitq_bits_per_dim_base"].GetInt() == 8);
    REQUIRE(base_json["quantization_params"]["rabitq_bits_per_dim_filter"].GetInt() == 3);
    REQUIRE(typed_param->reorder_source == std::string("base"));
}

TEST_CASE("HGraph maps and validates fused RaBitQ split datacell", "[ut][HGraphParameter]") {
    auto make_param = []() {
        return vsag::JsonType::Parse(R"({
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "memory_io",
            "base_supplement_io_type": "memory_io",
            "rabitq_bits_per_dim_base": 1,
            "rabitq_bits_per_dim_precise": 7,
            "graph_io_type": "memory_io",
            "graph_storage_type": "flat",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 200,
            "use_reorder": true,
            "reorder_source": "base",
            "rabitq_fused_datacell": true
        })");
    };

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 960;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto mapped = vsag::HGraph::CheckAndMappingExternalParam(make_param(), common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);
    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->rabitq_fused_datacell);
    REQUIRE_FALSE(typed_param->mci_parameters.enabled);
    REQUIRE(typed_param->base_codes_param->name == std::string(vsag::RABITQ_SPLIT_DATA_CELL));

    auto require_invalid_argument = [&](const vsag::JsonType& param,
                                        const std::string& message,
                                        bool stored = false) {
        bool rejected = false;
        try {
            if (stored) {
                static_cast<void>(vsag::test::parse_stored_fused_param(param, common_param));
            } else {
                static_cast<void>(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
            }
        } catch (const vsag::VsagException& exception) {
            rejected = true;
            REQUIRE(exception.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(std::string(exception.what()) == message);
        }
        REQUIRE(rejected);
    };

    const auto require_invalid_stored = [&](const vsag::JsonType& param,
                                            const std::string& message) {
        require_invalid_argument(param, message, true);
    };

    SECTION("Ginger CSR round-trips and only the graph layout affects compatibility") {
        auto param = make_param();
        const auto map = [&]() {
            return vsag::test::parse_stored_fused_param(param, common_param);
        };
        const auto original = typed_param->ToJson();
        CHECK_FALSE(original.Contains("rabitq_fused_graph_storage"));
        CHECK_FALSE(original.Contains("rabitq_fused_csr_buffer_size"));
        param["rabitq_fused_graph_storage"].SetString("inline");
        CHECK(typed_param->CheckCompatibility(map()));

        param["rabitq_fused_graph_storage"].SetString("ginger_csr");
        const auto csr = map();
        REQUIRE(csr->fused_ginger_csr);
        CHECK(csr->fused_csr_buffer_size == 4096);
        CHECK_FALSE(csr->CheckCompatibility(typed_param));
        CHECK_FALSE(typed_param->CheckCompatibility(csr));
        param["rabitq_fused_csr_buffer_size"].SetInt(1);
        const auto eager = map();
        CHECK(eager->fused_csr_buffer_size == 1);
        CHECK(csr->CheckCompatibility(eager));
        CHECK(eager->CheckCompatibility(csr));

        auto restored = std::make_shared<vsag::HGraphParameter>();
        restored->FromJson(eager->ToJson());
        CHECK(restored->fused_ginger_csr);
        CHECK(restored->fused_csr_buffer_size == 1);
        CHECK(restored->CheckCompatibility(eager));
        restored->FromJson(original);
        CHECK_FALSE(restored->fused_ginger_csr);
        CHECK(restored->fused_csr_buffer_size == 4096);
        CHECK(restored->CheckCompatibility(typed_param));
    }

    SECTION("Ginger CSR supports external supplements with or without PCA") {
        auto param = make_param();
        param["rabitq_fused_graph_storage"].SetString("ginger_csr");
        param["rabitq_fused_layout"].SetString("external_supplement");
        param["rabitq_bits_per_dim_base"].SetInt(4);
        param["rabitq_bits_per_dim_precise"].SetInt(4);
        param["graph_type"].SetString("pipnn");
        param["pipnn_cng_reverse"].SetBool(true);
        for (const uint64_t dim : {0, 240}) {
            param["rabitq_fused_pca_dim"].SetUint64(dim);
            const auto csr = vsag::test::parse_stored_fused_param(param, common_param);
            REQUIRE(csr->fused_ginger_csr);
            CHECK(csr->external_fused_supplement);
            CHECK(csr->rabitq_fused_pca_dim == dim);
        }
    }

    SECTION("fused PCA distinguishes Ginger auto, Ginger fixed and legacy SQ8 Local") {
        auto param = make_param();
        param["rabitq_fused_layout"].SetString("external_supplement");
        param["rabitq_bits_per_dim_base"].SetInt(4);
        param["rabitq_bits_per_dim_precise"].SetInt(4);
        param["graph_type"].SetString("pipnn");
        param["pipnn_cng_reverse"].SetBool(true);
        const auto map = [&]() {
            return vsag::test::parse_stored_fused_param(param, common_param);
        };
        const auto disabled = map();
        CHECK_FALSE(disabled->UsesFusedPca());
        CHECK_FALSE(disabled->ToJson().Contains("rabitq_fused_pca_type"));

        param["rabitq_fused_pca_type"].SetString("ginger");
        const auto automatic = map();
        REQUIRE(automatic->fused_pca_ginger);
        CHECK(automatic->UsesFusedPca());
        CHECK(automatic->rabitq_fused_pca_dim == 0);
        CHECK_FALSE(automatic->CheckCompatibility(disabled));
        param["rabitq_fused_pca_dim"].SetInt(0);
        CHECK(automatic->CheckCompatibility(map()));

        param["rabitq_fused_pca_dim"].SetInt(240);
        const auto fixed = map();
        CHECK(fixed->fused_pca_ginger);
        CHECK(fixed->rabitq_fused_pca_dim == 240);
        CHECK_FALSE(fixed->CheckCompatibility(automatic));
        param["rabitq_fused_pca_type"].SetString("sq8_local");
        const auto legacy = map();
        CHECK_FALSE(legacy->fused_pca_ginger);
        CHECK(legacy->UsesFusedPca());
        CHECK_FALSE(legacy->CheckCompatibility(fixed));
        CHECK_FALSE(fixed->CheckCompatibility(legacy));
        param["rabitq_fused_pca_dim"].SetInt(0);
        CHECK(disabled->CheckCompatibility(map()));

        auto restored = std::make_shared<vsag::HGraphParameter>();
        restored->data_type = common_param.data_type_;
        for (const auto& original : {fixed, automatic, legacy, disabled}) {
            restored->FromJson(original->ToJson());
            CHECK(restored->CheckCompatibility(original));
            CHECK(restored->UsesFusedPca() == original->UsesFusedPca());
        }
    }

    SECTION("validate the fused PCA type and apply all PCA rules to automatic Ginger") {
        auto param = make_param();
        param["rabitq_fused_pca_type"].SetBool(true);
        require_invalid_stored(param, "rabitq_fused_pca_type must be a string");
        param["rabitq_fused_pca_type"].SetString("other");
        require_invalid_stored(param, "rabitq_fused_pca_type must be sq8_local or ginger");
        param["rabitq_fused_pca_type"].SetString("ginger");
        param["rabitq_fused_datacell"].SetBool(false);
        require_invalid_stored(param, "rabitq_fused_pca_type requires rabitq_fused_datacell");
        param["rabitq_fused_datacell"].SetBool(true);
        require_invalid_stored(param, "fused PCA requires rabitq_fused_layout=external_supplement");
        param["rabitq_fused_layout"].SetString("external_supplement");
        require_invalid_stored(param, "fused PCA requires PiPNN with pipnn_cng_reverse=true");
        param = vsag::JsonType::Parse(R"({"rabitq_fused_datacell":true,"use_ginger":true})");
        const auto map = [&]() {
            return vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
        };
        REQUIRE_NOTHROW(map());
        common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FP16;
        CHECK_THROWS_AS(map(), vsag::VsagException);
        common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
        common_param.metric_ = vsag::MetricType::METRIC_TYPE_IP;
        CHECK_THROWS_AS(map(), vsag::VsagException);
        common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
        param["reorder_source"].SetString("precise");
        CHECK_THROWS_AS(map(), vsag::VsagException);
        param["reorder_source"].SetString("base");
        param["pipnn_build_quantization_type"].SetString("rabitq");
        CHECK_THROWS_AS(map(), vsag::VsagException);
    }

    SECTION("reject invalid fused graph storage") {
        auto param = make_param();
        param["rabitq_fused_graph_storage"].SetBool(true);
        require_invalid_stored(param, "rabitq_fused_graph_storage must be a string");
        param["rabitq_fused_graph_storage"].SetString("csr");
        require_invalid_stored(param, "rabitq_fused_graph_storage must be inline or ginger_csr");
        param["rabitq_fused_datacell"].SetBool(false);
        param["rabitq_fused_graph_storage"].SetString("ginger_csr");
        require_invalid_stored(param, "rabitq_fused_graph_storage requires rabitq_fused_datacell");
    }

    SECTION("CSR buffer size requires a positive row count and Ginger CSR") {
        auto param = make_param();
        param["rabitq_fused_csr_buffer_size"].SetUint64(4096);
        require_invalid_stored(
            param, "rabitq_fused_csr_buffer_size requires rabitq_fused_graph_storage=ginger_csr");
        param["rabitq_fused_graph_storage"].SetString("ginger_csr");
        for (const auto* value : {"0", "-1", "1.5", "true", R"("2")", "null"}) {
            CAPTURE(value);
            param["rabitq_fused_csr_buffer_size"].SetJson(vsag::JsonType::Parse(value));
            require_invalid_stored(param,
                                   "rabitq_fused_csr_buffer_size must be a positive integer");
        }
    }

    SECTION("accept filter widths one through four") {
        for (int32_t filter_bits = 1; filter_bits <= 4; ++filter_bits) {
            auto param = make_param();
            param["rabitq_bits_per_dim_base"].SetInt(filter_bits);
            param["rabitq_bits_per_dim_precise"].SetInt(8 - filter_bits);
            CAPTURE(filter_bits);
            REQUIRE_NOTHROW(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
        }
    }

    SECTION("reject filter widths above four") {
        auto param = make_param();
        param["rabitq_bits_per_dim_base"].SetInt(5);
        param["rabitq_bits_per_dim_precise"].SetInt(3);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }

    SECTION("accept MCI companion") {
        auto param = make_param();
        param["use_mci"].SetBool(true);
        auto with_mci = std::dynamic_pointer_cast<vsag::HGraphParameter>(
            vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
        REQUIRE(with_mci != nullptr);
        CHECK(with_mci->rabitq_fused_datacell);
        CHECK(with_mci->mci_parameters.enabled);
    }

    SECTION("reject non-memory supplement") {
        auto param = make_param();
        param["base_supplement_io_type"].SetString("mmap_io");
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }

    SECTION("reject non-memory graph IO") {
        auto param = make_param();
        param[vsag::HGRAPH_GRAPH_IO_TYPE].SetString("mmap_io");
        param[vsag::HGRAPH_GRAPH_FILE_PATH].SetString("/tmp/vsag_fused_graph");
        require_invalid_argument(param, "rabitq_fused_datacell only supports an in-memory graph");
    }

    SECTION("reject non-memory base IO") {
        auto param = make_param();
        param[vsag::HGRAPH_BASE_IO_TYPE].SetString("mmap_io");
        param[vsag::HGRAPH_BASE_FILE_PATH].SetString("/tmp/vsag_fused_base");
        require_invalid_argument(param, "rabitq_fused_datacell only supports memory IO");
    }

    SECTION("reject compressed graph") {
        auto param = make_param();
        param[vsag::HGRAPH_GRAPH_STORAGE_TYPE].SetString("compressed");
        require_invalid_argument(param, "rabitq_fused_datacell requires flat graph storage");
    }

    SECTION("reject deduplicate storage") {
        auto param = make_param();
        param[vsag::HGRAPH_SUPPORT_DUPLICATE].SetBool(true);
        param[vsag::HGRAPH_DEDUPLICATE_STORAGE].SetBool(true);
        require_invalid_argument(param,
                                 "rabitq_fused_datacell does not support deduplicate_storage");
    }

    SECTION("reject force remove") {
        auto param = make_param();
        param[vsag::HGRAPH_SUPPORT_FORCE_REMOVE].SetBool(true);
        require_invalid_argument(param, "rabitq_fused_datacell does not support force remove");
    }

    SECTION("reject cosine") {
        common_param.metric_ = vsag::MetricType::METRIC_TYPE_COSINE;
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(make_param(), common_param));
    }

    SECTION("reject PCA with INVALID_ARGUMENT") {
        auto param = make_param();
        param[vsag::RABITQ_PCA_DIM].SetInt(480);
        bool rejected = false;
        try {
            static_cast<void>(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
        } catch (const vsag::VsagException& exception) {
            rejected = true;
            REQUIRE(exception.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(std::string(exception.what()).find("does not support PCA") !=
                    std::string::npos);
        }
        REQUIRE(rejected);
    }
}

TEST_CASE("HGraph maps RaBitQ without y bits to standard RaBitQ", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "sq8",
        "base_io_type": "block_memory_io",
        "precise_io_type": "block_memory_io",
        "rabitq_bits_per_dim_base": 3,
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "use_reorder": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto hgraph_param = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(hgraph_param);

    REQUIRE(typed_param != nullptr);
    auto base_json = typed_param->base_codes_param->ToJson();
    REQUIRE(base_json["codes_type"].GetString() == std::string("flatten"));
    REQUIRE(base_json["quantization_params"]["rabitq_version"].GetString() ==
            std::string("standard"));
    REQUIRE(base_json["quantization_params"]["rabitq_bits_per_dim_base"].GetInt() == 3);
}

TEST_CASE("HGraph maps mrle_dim external parameter", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "tq",
        "tq_chain": "mrle, fp32",
        "base_io_type": "block_memory_io",
        "precise_quantization_type": "fp32",
        "precise_io_type": "block_memory_io",
        "mrle_dim": 127,
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "nsw",
        "max_degree": 32,
        "ef_construction": 100,
        "use_reorder": false
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto hgraph_param = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(hgraph_param);

    REQUIRE(typed_param != nullptr);
    REQUIRE_FALSE(typed_param->store_raw_vector);
    REQUIRE(typed_param->raw_vector_param == nullptr);
    auto base_json = typed_param->base_codes_param->ToJson();
    REQUIRE(base_json["quantization_params"][vsag::MRLE_DIM_KEY].GetInt() == 127);
}

TEST_CASE("HGraph mrle_dim validation rejects out-of-range values", "[ut][HGraphParameter]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    SECTION("mrle_dim exceeds dim") {
        auto param = vsag::JsonType::Parse(R"({
            "base_quantization_type": "tq",
            "tq_chain": "mrle, fp32",
            "base_io_type": "block_memory_io",
            "precise_quantization_type": "fp32",
            "precise_io_type": "block_memory_io",
            "graph_io_type": "block_memory_io",
            "graph_storage_type": "flat",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 100,
            "use_reorder": false,
            "mrle_dim": 200
        })");
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }

    SECTION("mrle_dim is negative") {
        auto param = vsag::JsonType::Parse(R"({
            "base_quantization_type": "tq",
            "tq_chain": "mrle, fp32",
            "base_io_type": "block_memory_io",
            "precise_quantization_type": "fp32",
            "precise_io_type": "block_memory_io",
            "graph_io_type": "block_memory_io",
            "graph_storage_type": "flat",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 100,
            "use_reorder": false,
            "mrle_dim": -1
        })");
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
    }

    SECTION("mrle_dim default is 0 when omitted") {
        auto param = vsag::JsonType::Parse(R"({
            "base_quantization_type": "tq",
            "tq_chain": "mrle, fp32",
            "base_io_type": "block_memory_io",
            "precise_quantization_type": "fp32",
            "precise_io_type": "block_memory_io",
            "graph_io_type": "block_memory_io",
            "graph_storage_type": "flat",
            "graph_type": "nsw",
            "max_degree": 32,
            "ef_construction": 100,
            "use_reorder": false
        })");
        auto hgraph_param = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
        auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(hgraph_param);
        REQUIRE(typed_param != nullptr);
        auto base_json = typed_param->base_codes_param->ToJson();
        REQUIRE(base_json.Contains("quantization_params"));
        auto qp = base_json["quantization_params"];
        REQUIRE(qp.Contains(vsag::MRLE_DIM_KEY));
        REQUIRE(qp[vsag::MRLE_DIM_KEY].GetInt() == 0);
    }
}

TEST_CASE("HGraph maps fast RaBitQ to base and precise quantizers", "[ut][HGraphParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 4,
        "fast_encode_rabitq": false,
        "fast_encode_rabitq_rounds": 9,
        "use_reorder": true,
        "reorder_source": "precise"
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto mapped = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);

    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->base_codes_param != nullptr);
    REQUIRE(typed_param->precise_codes_param != nullptr);
    const auto base_json = typed_param->base_codes_param->ToJson();
    const auto precise_json = typed_param->precise_codes_param->ToJson();
    REQUIRE_FALSE(base_json["quantization_params"]["fast_encode_rabitq"].GetBool());
    REQUIRE(base_json["quantization_params"]["fast_encode_rabitq_rounds"].GetInt() == 9);
    REQUIRE_FALSE(precise_json["quantization_params"]["fast_encode_rabitq"].GetBool());
    REQUIRE(precise_json["quantization_params"]["fast_encode_rabitq_rounds"].GetInt() == 9);
}

TEST_CASE("HGraph maps MRLE RaBitQ split to base reorder", "[ut][HGraphParameter][MRLE]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "tq",
        "tq_chain": "mrle, rabitq",
        "mrle_dim": 64,
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "use_reorder": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto mapped = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);

    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->reorder_source == std::string("base"));
    REQUIRE(typed_param->precise_codes_param == nullptr);
    REQUIRE(typed_param->store_raw_vector);
    REQUIRE(typed_param->raw_vector_param != nullptr);
    const auto base_json = typed_param->base_codes_param->ToJson();
    REQUIRE(base_json["codes_type"].GetString() == std::string("rabitq_split"));
    REQUIRE(base_json["quantization_params"]["type"].GetString() == std::string("tq"));
    REQUIRE(base_json["quantization_params"]["tq_chain"].GetString() == std::string("mrle,rabitq"));
    REQUIRE(base_json["quantization_params"]["mrle_dim"].GetInt() == 64);
    REQUIRE(base_json["quantization_params"]["rabitq_bits_per_dim_filter"].GetInt() == 3);
    REQUIRE(base_json["quantization_params"]["rabitq_bits_per_dim_base"].GetInt() == 8);

    param["tq_chain"].SetString("pca, rabitq");
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(param, common_param));
}

TEST_CASE("HGraph rejects TQ-only fields for non-TQ quantizers", "[ut][HGraphParameter]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto tq_chain = vsag::JsonType::Parse(R"({"base_quantization_type":"fp32",
                                               "tq_chain":"mrle,fp32"})");
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(tq_chain, common_param));

    auto mrle_dim = vsag::JsonType::Parse(R"({"base_quantization_type":"int8",
                                               "mrle_dim":64})");
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(mrle_dim, common_param));
}

TEST_CASE("HGraph adaptive pruning accepts legacy parameters",
          "[ut][HGraphParameter][adaptive_pruning]") {
    auto old_json = vsag::JsonType::Parse(generate_hgraph_param(HGraphDefaultParam{}));
    old_json.Erase("adaptive_pruning");
    auto old_parameter = std::make_shared<vsag::HGraphParameter>(old_json);
    CHECK_FALSE(old_parameter->adaptive_pruning.enabled);
    auto roundtrip = std::make_shared<vsag::HGraphParameter>(old_parameter->ToJson());
    CHECK(roundtrip->CheckCompatibility(old_parameter));
    CHECK(old_parameter->CheckCompatibility(roundtrip));
    roundtrip->alpha = 1.5F;
    roundtrip->adaptive_pruning.adjust_step = 0.03F;
    CHECK(old_parameter->CheckCompatibility(roundtrip));
    roundtrip->adaptive_pruning.enabled = true;
    CHECK_FALSE(old_parameter->CheckCompatibility(roundtrip));
}

TEST_CASE("HGraph flat adaptive parameters map and reject obsolete options",
          "[ut][HGraphParameter][adaptive_pruning]") {
    vsag::IndexCommonParam common;
    common.dim_ = 8;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto json = vsag::JsonType::Parse(R"({"adaptive_pruning":true,
        "adaptive_pruning_adjust_step":0.03,"adaptive_pruning_apply_to_reverse":true})");
    auto parameter = std::dynamic_pointer_cast<vsag::HGraphParameter>(
        vsag::HGraph::CheckAndMappingExternalParam(json, common));
    REQUIRE(parameter != nullptr);
    CHECK(parameter->adaptive_pruning.enabled);
    CHECK(parameter->adaptive_pruning.apply_to_reverse);
    CHECK(parameter->adaptive_pruning.adjust_step == Catch::Approx(0.03F));
    CHECK(parameter->ToJson()["adaptive_pruning"].GetBool());
    CHECK_FALSE(parameter->ToJson().Contains("fill_rejected"));
    for (const auto* field : {"fill_rejected", "adaptive_pruning_fill_rejected"}) {
        auto obsolete = vsag::JsonType::Parse(json.Dump());
        obsolete[field].SetBool(false);
        CHECK_THROWS(vsag::HGraph::CheckAndMappingExternalParam(obsolete, common));
    }
    json["adaptive_pruning"].SetJson(vsag::JsonType::Parse(R"({"enabled":true})"));
    CHECK_THROWS(vsag::HGraph::CheckAndMappingExternalParam(json, common));
}

TEST_CASE("HGraph maps SAQ parameters", "[ut][HGraphParameter][SAQ]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "saq",
        "saq_avg_bits": 3.5,
        "saq_segment_count": 2,
        "saq_random_rotation": false
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto mapped = vsag::HGraph::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);

    REQUIRE(typed_param != nullptr);
    const auto base_json = typed_param->base_codes_param->ToJson();
    const auto quantization = base_json["quantization_params"];
    REQUIRE(quantization["type"].GetString() == std::string("saq"));
    REQUIRE(quantization["saq_avg_bits"].GetFloat() == 3.5F);
    REQUIRE(quantization["saq_segment_count"].GetUint64() == 2);
    REQUIRE_FALSE(quantization["saq_random_rotation"].GetBool());
}

TEST_CASE("D2Graph search requires explicit reranking", "[hgraph][d2graph]") {
    auto parse = [](const std::string& extra) {
        return vsag::HGraphSearchParameters::FromJson(R"({"hgraph":{"ef_search":128)" + extra +
                                                      "}}");
    };
    REQUIRE(parse("").d2_rerank == 0);
    REQUIRE(parse(R"(,"d2_rerank":48,"use_conjugate_graph_search":false)").d2_rerank == 48);
    for (const auto* option : {R"("early_stop":{"type":"distance","alpha":1.2})",
                               R"("enable_reorder":false)",
                               R"("rabitq_one_bit_search":true)",
                               R"("rabitq_rerank_candidates":64)",
                               R"("parallel_search_thread_count":2)",
                               R"("brute_force_threshold":0.1)",
                               R"("use_conjugate_graph_search":true)",
                               R"("unknown":1)"}) {
        CAPTURE(option);
        REQUIRE_THROWS(parse(std::string(R"(,"d2_rerank":48,)") + option));
    }
    REQUIRE(parse(R"(,"d2_rerank":48)").d2_rerank == 48);
    REQUIRE_THROWS(parse(R"(,"d2_rerank":0)"));
    REQUIRE_THROWS(parse(R"(,"d2_rerank":4294967344)"));
}

TEST_CASE("D2Graph build is opt-in", "[ut][hgraph][d2graph]") {
    auto parse = [](const std::string& extra) {
        HGraphDefaultParam defaults;
        auto json = generate_hgraph_param(defaults);
        json.insert(json.find("\"graph_storage_type\""), extra);
        vsag::HGraphParameter param;
        param.FromString(json);
        vsag::HGraphParameter restored(param.ToJson());
        return std::make_pair(restored.use_d2graph, restored.d2_dim);
    };
    REQUIRE_THROWS(parse(R"("d2_dim":0,)"));
    REQUIRE_THROWS(parse(R"("d2_dim":65,)"));
    REQUIRE_THROWS(parse(R"("d2_dim":4294967360,)"));
    REQUIRE(parse("") == std::make_pair(false, 0));
    REQUIRE(parse(R"("use_d2graph":false,)") == std::make_pair(false, 0));
    REQUIRE(parse(R"("use_d2graph":true,)") == std::make_pair(true, 0));
    REQUIRE(parse(R"("d2_dim":128,)") == std::make_pair(true, 128));
    REQUIRE_THROWS(parse(R"("use_d2graph":1,)"));
    REQUIRE_THROWS(parse(R"("use_d2graph":false,"d2_dim":128,)"));
}

TEST_CASE("D2Graph automatically selects a prefix for low rank samples", "[ut][hgraph][d2graph]") {
    constexpr int dim = 128;
    std::vector<int> rows(1024);
    std::iota(rows.begin(), rows.end(), 0);
    std::vector<float> data(rows.size() * dim, 0.0F);
    for (int row : rows) data[row * dim] = static_cast<float>(row);
    vsag::D2Graph graph;
    graph.Train(data.data(), rows, dim, 0);
    REQUIRE(graph.D == 64);
    rows.resize(64);
    graph.Train(data.data(), rows, dim, 0);
    REQUIRE(graph.D == dim);
}

TEST_CASE("D2Graph rejects overflowing projections before requantization",
          "[ut][hgraph][d2graph]") {
    vsag::IndexCommonParam common;
    common.dim_ = 64;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto param = std::make_shared<vsag::GraphDataCellParameter>();
    param->io_parameter_ = std::make_shared<vsag::MemoryIOParameter>();
    param->max_degree_ = 8;
    auto graph = vsag::GraphInterface::MakeInstance(param, common);
    graph->Resize(1);
    vsag::D2Graph nav;
    std::array<float, 64> row{};
    nav.Train(row.data(), {0}, 64, 64);
    // Force overflow inside the projection kernel with finite inputs and a finite step.
    nav.steps[0] = std::numeric_limits<float>::max();
    nav.packed[0] = 255;
    row[0] = 256;
    REQUIRE_THROWS_WITH(nav.Candidates(row.data(), 1, 1, 1, *graph, common.allocator_.get()),
                        Catch::Matchers::ContainsSubstring("non-finite D2 input or projection"));
}

TEST_CASE("D2Graph rejects invalid labels and duplicate grouping before publishing rows",
          "[ut][hgraph][d2graph]") {
    constexpr int n = 129, dim = 64;
    std::vector<float> x(n * dim, 0);
    for (int i = 1; i < n - 1; ++i) x[i * dim] = static_cast<float>(i);
    std::vector<int64_t> labels(n);
    std::iota(labels.begin(), labels.end(), 0);
    auto data =
        vsag::Dataset::Make()->NumElements(n)->Dim(dim)->Float32Vectors(x.data())->Owner(false);
    const bool grouped = GENERATE(false, true);
    const bool use_add = GENERATE(false, true);
    CAPTURE(grouped, use_add);
    auto result = vsag::Factory::CreateIndex(
        "hgraph",
        std::string(R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{
        "graph_type":"pipnn","graph_storage_type":"flat","max_degree":16,"ef_construction":100,
        "base_quantization_type":"fp32","use_reorder":false,"use_d2graph":true,"support_duplicate":)") +
            (grouped ? "true" : "false") + "}}");
    REQUIRE(result.has_value());
    auto idx = result.value();
    auto build = [&] { return use_add ? idx->Add(data) : idx->Build(data); };
    if (grouped) {
        data->Ids(labels.data());
        auto bad = build();
        REQUIRE_FALSE(bad.has_value());
        REQUIRE(bad.error().message.find("support_duplicate=false") != std::string::npos);
        REQUIRE(idx->GetNumElements() == 0);
        return;
    }
    REQUIRE_FALSE(build().has_value());
    REQUIRE(idx->GetNumElements() == 0);
    data->Ids(labels.data());
    labels.back() = labels.front();
    auto bad = build();
    REQUIRE_FALSE(bad.has_value());
    REQUIRE(bad.error().message.find("unique labels") != std::string::npos);
    REQUIRE(idx->GetNumElements() == 0);
    labels.back() = n - 1;
    REQUIRE(build().has_value());
    REQUIRE(idx->GetNumElements() == n);
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(x.data())->Owner(false);
    auto hits = idx->KnnSearch(query, 2, R"({"hgraph":{"ef_search":129,"d2_rerank":129}})");
    REQUIRE(hits.has_value());
    REQUIRE(hits.value()->GetDim() == 2);
}

namespace {

// Only legacy CSR layouts need the stored-parameter path. Exercise the factory
// for all public D2Graph configurations.
vsag::IndexPtr
make_navigation_test_index(vsag::JsonType config) {
    const auto& options = config["index_param"];
    if (options.Contains(vsag::HGRAPH_RABITQ_FUSED_GRAPH_STORAGE_KEY)) {
        auto resource =
            std::make_shared<vsag::Resource>(vsag::Engine::CreateDefaultAllocator(), nullptr);
        const auto common = vsag::IndexCommonParam::CheckAndCreate(config, resource);
        return vsag::test::make_stored_fused_index(options, common);
    }
    auto created = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(created.has_value());
    return created.value();
}

}  // namespace

TEST_CASE("D2Graph static KNN handles small expansion budgets", "[ut][hgraph][d2graph]") {
    constexpr int n = 1024, d = 128, k = 700;
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 31);
    std::vector<float> x(n * d);
    std::mt19937 gen(17);
    std::uniform_real_distribution<float> sample(-1, 1);
    for (auto& value : x) value = sample(gen);
    auto data = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(d)
                    ->Ids(ids.data())
                    ->Float32Vectors(x.data())
                    ->Owner(false);
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(d)->Float32Vectors(x.data())->Owner(false);
    std::vector<char> payload(n * 2);
    for (int i = 0; i < n; i++) {
        payload[2 * i] = static_cast<char>(i % 127);
        payload[2 * i + 1] = static_cast<char>(i / 127);
    }
    data->ExtraInfos(payload.data())->ExtraInfoSize(2);
    std::string codes;
    SECTION("FP32") {
        codes = R"("base_quantization_type":"fp32","use_reorder":false)";
    }
    SECTION("fused RaBitQ split 3+5") {
        codes = R"("base_quantization_type":"rabitq","precise_quantization_type":"rabitq",
                   "rabitq_bits_per_dim_base":3,"rabitq_bits_per_dim_precise":5,
                   "rabitq_fused_datacell":true,"rabitq_use_fht":true,"fast_encode_rabitq":true,
                   "support_duplicate":false,"store_raw_vector":false,"use_reorder":true)";
        const bool compressed = GENERATE(false, true);
        CAPTURE(compressed);
        if (compressed) {
            codes += R"(,"rabitq_fused_graph_storage":"ginger_csr")";
        }
    }
    auto idx = make_navigation_test_index(vsag::JsonType::Parse(
        R"({"dtype":"float32","metric_type":"l2","dim":128,"extra_info_size":2,"index_param":{
            "graph_type":"pipnn","graph_storage_type":"flat","max_degree":32,
            "ef_construction":160,"build_thread_count":2,"use_d2graph":true,)" +
        codes + "}}"));
    const std::array<float, 5> invalid = {std::numeric_limits<float>::quiet_NaN(),
                                          std::numeric_limits<float>::infinity(),
                                          -std::numeric_limits<float>::infinity(),
                                          std::numeric_limits<float>::max(),
                                          std::numeric_limits<float>::lowest()};
    const float last = x.back();
    for (float value : invalid) {
        x.back() = value;
        auto bad = idx->Build(data);
        REQUIRE_FALSE(bad.has_value());
        REQUIRE(bad.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(bad.error().message.find(std::isfinite(value) ? "excessive D2 training norm"
                                                              : "non-finite D2 training vector") !=
                std::string::npos);
        REQUIRE(idx->GetNumElements() == 0);
    }
    x.back() = last;
    if (codes.find("fp32") != std::string::npos) {
        const std::string cfg = R"({"hgraph":{"ef_search":32,"d2_rerank":32}})";
        // PiPNN publishes the rows before D2 validates the input and reads it again
        // for training. Pause that second read, after the label mapping is complete.
        struct PausedInput : vsag::DatasetImpl {
            vsag::IndexPtr index;
            mutable std::atomic<int> visible_reads{0};
            mutable std::promise<void> reached;
            std::shared_future<void> resume;
            const float*
            GetFloat32Vectors() const override {
                if (index->GetNumElements() > 0 && ++visible_reads == 2) {
                    reached.set_value();
                    resume.wait_for(std::chrono::seconds(30));
                }
                return DatasetImpl::GetFloat32Vectors();
            }
        };
        auto input = std::make_shared<PausedInput>();
        input->index = idx;
        vsag::DatasetPtr batch = input;
        batch->Owner(false)->NumElements(n)->Dim(d)->Ids(ids.data())->Float32Vectors(x.data());
        input->ExtraInfos(payload.data())->ExtraInfoSize(2);
        std::promise<void> resume;
        input->resume = resume.get_future().share();
        auto reached = input->reached.get_future();
        auto initial = std::async(std::launch::async, [&] { return idx->Add(input); });
        const auto state = reached.wait_for(std::chrono::seconds(30));
        auto partial = idx->KnnSearch(query, 10, cfg);
        auto removed = idx->Remove(ids[0], vsag::RemoveMode::MARK_REMOVE);
        resume.set_value();
        REQUIRE(state == std::future_status::ready);
        REQUIRE_FALSE(partial.has_value());
        REQUIRE(partial.error().message.find("D2Graph build in progress") != std::string::npos);
        REQUIRE_FALSE(removed.has_value());
        REQUIRE(removed.error().message.find("in progress") != std::string::npos);
        REQUIRE(initial.get().has_value());
        REQUIRE(idx->KnnSearch(query, 10, cfg).has_value());
    } else {
        REQUIRE(idx->Build(data).has_value());
    }
    const std::string search = R"({"hgraph":{"ef_search":64,"d2_rerank":64}})";
    auto expected = idx->KnnSearch(query, 10, search);
    REQUIRE(expected.has_value());
    const float original = x[d - 1];
    for (float value : invalid) {
        x[d - 1] = value;
        auto bad = idx->KnnSearch(query, 10, search);
        x[d - 1] = original;
        REQUIRE_FALSE(bad.has_value());
        REQUIRE(bad.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(bad.error().message.find(std::isfinite(value)
                                             ? "excessive D2 query norm"
                                             : "non-finite D2 input or projection") !=
                std::string::npos);
        auto retry = idx->KnnSearch(query, 10, search);
        REQUIRE(retry.has_value());
        REQUIRE(retry.value()->GetDim() == 10);
        REQUIRE(std::equal(
            expected.value()->GetIds(), expected.value()->GetIds() + 10, retry.value()->GetIds()));
    }
    vsag::SearchRequest callback;
    callback.topk_ = 10;
    callback.params_str_ = R"({"hgraph":{"ef_search":32,"d2_rerank":32}})";
    callback.distance_batch_size_ = 2;
    callback.distance_batch_func_ = [](const int64_t*, uint64_t count, float* scores) {
        std::fill_n(scores, count, 0.0F);
    };
    REQUIRE_FALSE(idx->SearchWithRequest(callback).has_value());
    auto ordinary = idx->KnnSearch(query, 10, R"({"hgraph":{"ef_search":128}})");
    REQUIRE(ordinary.has_value());
    REQUIRE(ordinary.value()->GetIds()[0] == ids[0]);
    REQUIRE_FALSE(
        idx->KnnSearch(query, 10, R"({"hgraph":{"ef_search":8,"d2_rerank":9}})").has_value());
    auto hits = idx->KnnSearch(query, k, R"({"hgraph":{"ef_search":1,"d2_rerank":1024}})");
    REQUIRE(hits.has_value());
    REQUIRE(hits.value()->GetDim() == k);
    REQUIRE(hits.value()->GetExtraInfoSize() == 2);
    REQUIRE(hits.value()->GetExtraInfos() != nullptr);
    for (int i = 0; i < k; i++) {
        const auto row = hits.value()->GetIds()[i] - 31;
        REQUIRE(row >= 0);
        REQUIRE(row < n);
        REQUIRE(std::equal(payload.begin() + row * 2,
                           payload.begin() + row * 2 + 2,
                           hits.value()->GetExtraInfos() + i * 2));
    }
    auto best = idx->KnnSearch(query, 10, R"({"hgraph":{"ef_search":128,"d2_rerank":1024}})");
    REQUIRE(best.has_value());
    REQUIRE(best.value()->GetDim() == 10);
    REQUIRE(best.value()->GetIds()[0] == ids[0]);
    for (int i = 0; i < 10; ++i) {
        auto row = best.value()->GetIds()[i] - 31;
        REQUIRE(row >= 0);
        REQUIRE(row < n);
        float exact = 0;
        for (int j = 0; j < d; ++j) {
            float delta = x[j] - x[row * d + j];
            exact += delta * delta;
        }
        REQUIRE(std::abs(best.value()->GetDistances()[i] - exact) <= 0.02F * std::max(1.0F, exact));
    }
    REQUIRE_FALSE(idx->Add(data).has_value());
    REQUIRE_FALSE(idx->Remove(ids[0]).has_value());
    REQUIRE(idx->GetNumElements() == n);
}

TEST_CASE("Fused TQ4 CSR stops on a distance gap", "[ut][hgraph][distance_early_stop]") {
    constexpr int n = 512, d = 256, k = 10;
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 7000);
    std::mt19937 rng(439);
    std::vector<float> vectors(n * d);
    std::generate(vectors.begin(), vectors.end(), [&] {
        return static_cast<float>(static_cast<int>(rng() % 2048) - 1024) / 1024.0F;
    });
    auto data = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(d)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(d)->Float32Vectors(vectors.data())->Owner(false);
    const auto index = make_navigation_test_index(vsag::JsonType::Parse(R"({
        "dtype":"float32","metric_type":"l2","dim":256,"index_param":{
            "graph_type":"pipnn","graph_storage_type":"flat","max_degree":16,
            "ef_construction":100,"build_thread_count":1,"pipnn_cng_reverse":true,
            "use_mci":false,"use_reorder":true,"reorder_source":"base",
            "base_io_type":"memory_io","base_supplement_io_type":"memory_io",
            "base_quantization_type":"rabitq","precise_quantization_type":"rabitq",
            "rabitq_use_fht":true,"fast_encode_rabitq":true,"rabitq_fused_datacell":true,
            "rabitq_fused_layout":"external_supplement","rabitq_fused_graph_storage":"ginger_csr",
            "rabitq_bits_per_dim_base":4,"rabitq_bits_per_dim_precise":4,
            "rabitq_fused_pca_type":"ginger","rabitq_fused_pca_dim":240,
            "support_duplicate":false,"store_raw_vector":false
        }})"));
    REQUIRE(index->Build(data).has_value());
    const auto params = [](const std::string& extra) {
        return std::string(R"({"hgraph":{"ef_search":40,"search_no_lock":true)") + extra + "}}";
    };
    const auto early = params(R"(,"early_stop":{"type":"distance","alpha":1})");
    const auto defaults = R"({"hgraph":{"ef_search":40}})";
    const auto before = index->KnnSearch(query, k, defaults);
    REQUIRE(before.has_value());
    CHECK_FALSE(
        vsag::JsonType::Parse(before.value()->GetStatistics()).Contains("early_stop_count"));
    REQUIRE_FALSE(index->KnnSearch(query, k, early).has_value());
    REQUIRE(index->SetImmutable().has_value());
    const std::function<bool(int64_t)> exclude = [&](int64_t id) { return id == ids.front(); };
    const auto filtered = index->KnnSearch(query, k, defaults, exclude);
    REQUIRE(filtered.has_value());
    CHECK_FALSE(
        vsag::JsonType::Parse(filtered.value()->GetStatistics()).Contains("early_stop_count"));
    REQUIRE_FALSE(index->KnnSearch(query, k, early, exclude).has_value());

    const auto search = [&](const std::string& options) {
        auto result = index->KnnSearch(query, k, options);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        for (int i = 0; i < k; ++i) {
            const auto score = index->CalcDistanceById(query, result.value()->GetIds()[i], true);
            REQUIRE(score.has_value());
            CHECK(result.value()->GetDistances()[i] == Catch::Approx(score.value()).margin(1e-5F));
        }
        return vsag::JsonType::Parse(result.value()->GetStatistics());
    };
    const auto automatic = search(defaults);
    CHECK(automatic.Contains("early_stop_count"));
    const auto unguarded = search(params(""));
    const auto repeated = search(params(""));
    const auto explicit_default =
        search(params(R"(,"early_stop":{"type":"distance","alpha":1.5})"));
    const auto fixed = search(params(R"(,"early_stop":{"type":"distance"})"));
    for (const auto* key : {"early_stop_count", "hops", "dist_cmp"}) {
        CHECK(unguarded[key].GetUint64() == repeated[key].GetUint64());
        CHECK(fixed[key].GetUint64() == explicit_default[key].GetUint64());
    }
    const auto narrow = search(R"({"hgraph":{"ef_search":12}})");
    CHECK_FALSE(narrow.Contains("early_stop_count"));
    const auto baseline = search(params(R"(,"early_stop":false)"));
    CHECK_FALSE(baseline.Contains("early_stop_count"));
    CHECK(baseline["distance_evaluations_by_phase"]["approximate"].GetUint64() ==
          baseline["dist_cmp"].GetUint64());
    const auto stopped = search(early);
    CHECK(stopped["distance_evaluations_by_phase"]["approximate"].GetUint64() ==
          stopped["dist_cmp"].GetUint64());
    CHECK(stopped["early_stop_count"].GetUint64() == 1);
    const auto wide = search(params(R"(,"early_stop":{"type":"distance","alpha":1e30})"));
    CHECK(wide["early_stop_count"].GetUint64() == 0);
    CHECK(wide["hops"].GetUint64() == baseline["hops"].GetUint64());
    CHECK(wide["dist_cmp"].GetUint64() == baseline["dist_cmp"].GetUint64());
    CHECK(stopped["hops"].GetUint64() >= 12);
    CHECK(stopped["hops"].GetUint64() < baseline["hops"].GetUint64());
}

TEST_CASE("D2Graph reranks external in-memory 4+4 codes by label",
          "[ut][hgraph][d2graph][external_supplement]") {
    constexpr int n = 256, d = 128;
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 41000);
    std::mt19937 rng(439);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<float> vectors(n * d);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::generate(vectors.begin(), vectors.end(), [&] { return sample(rng); });
    auto data = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(d)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(d)->Float32Vectors(vectors.data())->Owner(false);
    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float32","metric_type":"l2","dim":128,"index_param":{
            "graph_type":"pipnn","graph_storage_type":"flat","max_degree":32,
            "ef_construction":160,"build_thread_count":2,"use_d2graph":true,
            "pipnn_cng_reverse":true,"use_mci":false,"base_io_type":"memory_io",
            "base_supplement_io_type":"memory_io","base_quantization_type":"rabitq",
            "precise_quantization_type":"rabitq","rabitq_use_fht":true,"fast_encode_rabitq":true,
            "use_reorder":true,"reorder_source":"base","rabitq_fused_datacell":true,
            "rabitq_fused_layout":"external_supplement","rabitq_bits_per_dim_base":4,
            "rabitq_bits_per_dim_precise":4,"support_duplicate":false,"store_raw_vector":false
        }})");
    auto options = config["index_param"];
    fixtures::TempDir dir("d2_external");
    std::string rejection;
    SECTION("compressed graph with independent Ginger PCA") {
        options["rabitq_fused_graph_storage"].SetString("ginger_csr");
        options["rabitq_fused_pca_type"].SetString("ginger");
        options["rabitq_fused_pca_dim"].SetInt(48);
    }
    SECTION("flat graph without additional PCA") {
    }
    SECTION("external 3+5 remains unsupported") {
        options["rabitq_bits_per_dim_base"].SetInt(3);
        options["rabitq_bits_per_dim_precise"].SetInt(5);
        rejection = "fused 4+4";
    }
    SECTION("disk supplement remains unsupported") {
        options["base_io_type"].SetString("block_memory_io");
        options["base_supplement_io_type"].SetString("async_io");
        options["base_supplement_file_path"].SetString(dir.GenerateRandomFile(false));
        rejection = "in-memory external";
    }
    const auto index = make_navigation_test_index(config);
    REQUIRE(index->Build(data).has_value());
    const std::string search = R"({"hgraph":{"ef_search":128,"d2_rerank":192}})";
    auto hits = index->KnnSearch(query, 10, search);
    if (!rejection.empty()) {
        REQUIRE_FALSE(hits.has_value());
        CHECK(hits.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        CHECK(hits.error().message.find(rejection) != std::string::npos);
        return;
    }
    REQUIRE(hits.has_value());
    REQUIRE(hits.value()->GetDim() == 10);
    CHECK(hits.value()->GetIds()[0] == ids.front());
    for (int j = 0; j < 10; ++j) {
        auto score = index->CalcDistanceById(query, hits.value()->GetIds()[j], true);
        REQUIRE(score.has_value());
        CHECK(hits.value()->GetDistances()[j] == Catch::Approx(score.value()).margin(1e-5F));
    }
    const std::function<bool(int64_t)> exclude = [&](int64_t id) { return id == ids.front(); };
    CHECK_FALSE(index->KnnSearch(query, 10, search, exclude).has_value());
    auto ordinary = index->KnnSearch(query, 10, R"({"hgraph":{"ef_search":128}})", exclude);
    REQUIRE(ordinary.has_value());
    REQUIRE(ordinary.value()->GetDim() == 10);
    const auto* labels = ordinary.value()->GetIds();
    CHECK(std::find(labels, labels + 10, ids.front()) == labels + 10);
    CHECK_FALSE(index->Remove(ids.front()).has_value());
}

TEST_CASE("D2Graph compact navigation supports short and long prefixes", "[ut][hgraph][d2graph]") {
    constexpr int n = 1024, dim = 384;
    std::vector<float> data(n * dim);
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 11);
    std::mt19937 rng(47);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 32; j++) data[i * dim + j] = (rng() & 1) ? 1.0F : -1.0F;
    std::vector<int> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    vsag::D2Graph nav;
    nav.Train(data.data(), rows, dim, 0);
    REQUIRE(nav.compact);
    REQUIRE(nav.narrow);
    REQUIRE(nav.code.size() == n * 192 + 63);
    nav.Train(data.data(), rows, dim, 128);
    REQUIRE_FALSE(nav.compact);
    REQUIRE(nav.D == 128);
    auto values = vsag::Dataset::Make()
                      ->NumElements(n)
                      ->Dim(dim)
                      ->Ids(ids.data())
                      ->Float32Vectors(data.data())
                      ->Owner(false);
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(data.data())->Owner(false);
    auto idx = vsag::Factory::CreateIndex(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":384,"index_param":{"graph_type":"pipnn","max_degree":32,"ef_construction":160,"use_d2graph":true,"graph_storage_type":"flat","build_thread_count":2,"base_quantization_type":"fp32","use_reorder":false}})");
    REQUIRE(idx.has_value());
    REQUIRE(idx.value()->Build(values).has_value());
    std::array<std::vector<int64_t>, 2> reference;
    for (int i = 0; i < 260; i++) {
        auto result =
            idx.value()->KnnSearch(query,
                                   10,
                                   i % 2 ? R"({"hgraph":{"ef_search":96,"d2_rerank":48}})"
                                         : R"({"hgraph":{"ef_search":36,"d2_rerank":32}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 10);
        auto* labels = result.value()->GetIds();
        REQUIRE(labels[0] == ids[0]);
        if (i < 2)
            reference[i] = std::vector<int64_t>(labels, labels + 10);
        else
            REQUIRE(std::equal(labels, labels + 10, reference[i % 2].begin()));
    }

    std::vector<std::future<bool>> workers;
    for (int t = 0; t < 4; t++) {
        workers.emplace_back(std::async(std::launch::async, [&]() {
            for (int i = 0; i < 64; i++) {
                auto r = idx.value()->KnnSearch(
                    query, 10, R"({"hgraph":{"ef_search":36,"d2_rerank":32}})");
                if (!r.has_value() || r.value()->GetDim() != 10 ||
                    !std::equal(reference[0].begin(), reference[0].end(), r.value()->GetIds()))
                    return false;
            }
            return true;
        }));
    }
    for (auto& worker : workers) REQUIRE(worker.get());
}
