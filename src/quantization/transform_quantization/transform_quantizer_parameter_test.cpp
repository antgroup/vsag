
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

#include "transform_quantizer_parameter.h"

#include <fmt/format.h>

#include "inner_string_params.h"
#include "parameter_test.h"
#include "unittest.h"
using namespace vsag;

#define TEST_COMPATIBILITY_CASE(section_name, param_str1, param_str2, expect_compatible) \
    SECTION(section_name) {                                                              \
        auto tq_param1 = std::make_shared<vsag::TransformQuantizerParameter>();          \
        auto tq_param2 = std::make_shared<vsag::TransformQuantizerParameter>();          \
        tq_param1->FromString(param_str1);                                               \
        tq_param2->FromString(param_str2);                                               \
        if (expect_compatible) {                                                         \
            REQUIRE(tq_param1->CheckCompatibility(tq_param2));                           \
        } else {                                                                         \
            REQUIRE_FALSE(tq_param1->CheckCompatibility(tq_param2));                     \
        }                                                                                \
    }

TEST_CASE("Transform Quantizer Parameter CheckCompatibility", "[ut][TransformQuantizerParameter]") {
    static constexpr const char* param_template = R"(
        {{
            "tq_chain": "{}",
            "rabitq_use_fht": true,
            "pca_dim": 960
        }}
    )";
    auto param_pca_rom_rabitq = fmt::format(param_template, "pca, rom, rabitq");
    auto param_pca_rom_fp32 = fmt::format(param_template, "pca, rom, fp32");
    auto param_pca_fht_fp32 = fmt::format(param_template, "pca, fht, fp32");
    auto param_pca_fp32 = fmt::format(param_template, "pca, fp32");
    auto param_pca_fht_fp32_no_space = fmt::format(param_template, "pca,fht,fp32");

    SECTION("wrong parameter type") {
        auto param = std::make_shared<vsag::TransformQuantizerParameter>();
        param->FromString(param_pca_rom_rabitq);
        REQUIRE(param->CheckCompatibility(param));
        REQUIRE_FALSE(param->CheckCompatibility(std::make_shared<vsag::EmptyParameter>()));
    }

    TEST_COMPATIBILITY_CASE(
        "different base quantization", param_pca_rom_rabitq, param_pca_rom_fp32, false);
    TEST_COMPATIBILITY_CASE("different pre-process", param_pca_rom_fp32, param_pca_fht_fp32, false);
    TEST_COMPATIBILITY_CASE("different length", param_pca_fp32, param_pca_fht_fp32, false);
    TEST_COMPATIBILITY_CASE(
        "different space", param_pca_fht_fp32_no_space, param_pca_fht_fp32, true);
    TEST_COMPATIBILITY_CASE("different transform parameter",
                            R"({"tq_chain":"mrle,rabitq","mrle_dim":64})",
                            R"({"tq_chain":"mrle,rabitq","mrle_dim":32})",
                            false);
    TEST_COMPATIBILITY_CASE(
        "different bottom parameter",
        R"({"tq_chain":"mrle,rabitq","mrle_dim":64,"rabitq_bits_per_dim_base":3})",
        R"({"tq_chain":"mrle,rabitq","mrle_dim":64,"rabitq_bits_per_dim_base":5})",
        false);
}

TEST_CASE("TQ Parameter ToJson Test", "[ut][TransformQuantizerParameter]") {
    std::string param_str = R"(
        {
            "tq_chain": "pca, rom, rabitq",
            "rabitq_use_fht": true,
            "pca_dim": 960
        }
    )";
    auto param = std::make_shared<TransformQuantizerParameter>();
    param->FromJson(JsonType::Parse(param_str));
    REQUIRE(param->base_quantizer_json_[TYPE_KEY].GetString() == "rabitq");
    REQUIRE(param->tq_chain_.size() == 2);
    ParameterTest::TestToJson(param);
}

TEST_CASE("TQ parameter Split Merge String Test", "[ut][TransformQuantizerParameter]") {
    std::string str = "pca,rom,rabitq";
    auto chain_str = TransformQuantizerParameter::SplitString(str);
    auto recover_str = TransformQuantizerParameter::MergeStrings(chain_str);
    REQUIRE(str == recover_str);
}

TEST_CASE("Generic quantizer CreateDefault rejects TQ without a chain",
          "[ut][TransformQuantizerParameter]") {
    REQUIRE_THROWS(QuantizerParameter::CreateDefault(QUANTIZATION_TYPE_VALUE_TQ));
}

TEST_CASE("TQ CreateDefault normalizes chain whitespace", "[ut][TransformQuantizerParameter]") {
    const auto compact = TransformQuantizerParameter::CreateDefault("mrle,rabitq")->ToJson();
    const auto spaced = TransformQuantizerParameter::CreateDefault(" mrle, rabitq ")->ToJson();
    REQUIRE(spaced[TQ_CHAIN_KEY].GetString() == "mrle,rabitq");
    REQUIRE(spaced[TYPE_KEY].GetString() == QUANTIZATION_TYPE_VALUE_TQ);
    REQUIRE(spaced.Dump() == compact.Dump());
}

TEST_CASE("Invalid Cases Test", "[ut][TransformQuantizerParameter]") {
    static constexpr const char* param_template = R"(
        {{
            "tq_chain": "{}"
        }}
    )";
    auto invalid_chain1 = fmt::format(param_template, "pca");
    auto invalid_chain2 = fmt::format(param_template, "fp32");
    auto invalid_chain3 = fmt::format(param_template, "pca,pf32");
    auto invalid_chain4 = fmt::format(param_template, "fp32,pca");

    auto param = std::make_shared<TransformQuantizerParameter>();

    REQUIRE_THROWS(param->FromString(invalid_chain1));
    REQUIRE_THROWS(param->FromString(invalid_chain2));
    REQUIRE_THROWS(param->FromString(invalid_chain3));
    REQUIRE_THROWS(param->FromString(invalid_chain4));
}

TEST_CASE("Transform quantizer preserves PQ and transform settings through JSON",
          "[ut][TransformQuantizerParameter]") {
    const auto input =
        JsonType::Parse(R"({"type":"tq","tq_chain":"pca,pq","pca_dim":32,"pq_dim":8})");
    const auto original = QuantizerParameter::GetQuantizerParameterByJson(input);
    const auto json = original->ToJson();
    REQUIRE(json[PCA_DIM_KEY].GetInt() == 32);
    REQUIRE(json[PRODUCT_QUANTIZATION_DIM_KEY].GetInt() == 8);
    const auto restored = QuantizerParameter::GetQuantizerParameterByJson(json);
    REQUIRE(original->CheckCompatibility(restored));
}

TEST_CASE("TQ preserves the shared PCA dimension for its RaBitQ child",
          "[ut][TransformQuantizerParameter]") {
    TransformQuantizerParameter param;
    param.FromString(R"({"tq_chain":"pca,rabitq","pca_dim":32,"input_dim":64})");
    const auto child_config = param.BottomQuantizerConfig();
    REQUIRE_FALSE(child_config.Contains(TQ_CHAIN_KEY));
    REQUIRE_FALSE(child_config.Contains(INPUT_DIM_KEY));
    const auto child = QuantizerParameter::GetQuantizerParameterByJson(child_config);
    REQUIRE(child->ToJson()[PCA_DIM_KEY].GetUint64() == 32);
}

TEST_CASE("TQ projection isolates transformer dimensions from PQ",
          "[ut][TransformQuantizerParameter]") {
    TransformQuantizerParameter param;
    param.FromString(R"({"tq_chain":"pca,pq","pca_dim":32,"input_dim":64,"pq_dim":8})");
    const auto before = param.ToJson().Dump();
    const auto child = param.BottomQuantizerConfig();
    REQUIRE(child[TYPE_KEY].GetString() == "pq");
    REQUIRE_FALSE(child.Contains(PCA_DIM_KEY));
    REQUIRE_FALSE(child.Contains(INPUT_DIM_KEY));
    REQUIRE(child[PRODUCT_QUANTIZATION_DIM_KEY].GetInt() == 8);
    REQUIRE(param.ToJson().Dump() == before);
}
