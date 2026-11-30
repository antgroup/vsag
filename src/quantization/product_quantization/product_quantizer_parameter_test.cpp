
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

#include "product_quantizer_parameter.h"

#include "parameter_test.h"
#include "unittest.h"
using namespace vsag;

TEST_CASE("Product Quantizer Parameter ToJson Test", "[ut][ProductQuantizerParameter]") {
    std::string param_str = R"(
        {
            "pq_dim": 64,
            "pq_bits": 8
        }
    )";
    auto param = std::make_shared<ProductQuantizerParameter>();
    param->FromJson(JsonType::Parse(param_str));
    ParameterTest::TestToJson(param);
    REQUIRE(param->pq_bits_ == 8);
    REQUIRE(param->pq_dim_ == 64);

    TestParamCheckCompatibility<ProductQuantizerParameter>(param_str);
}

TEST_CASE("PQ dimension round-trips through the quantizer factory",
          "[ut][ProductQuantizerParameter]") {
    for (const auto* type : {"pq", "pqfs"}) {
        CAPTURE(type);
        auto input = JsonType::Parse(R"({"pq_dim":13})");
        input["type"].SetString(type);
        const auto original = QuantizerParameter::GetQuantizerParameterByJson(input);
        const auto restored = QuantizerParameter::GetQuantizerParameterByJson(original->ToJson());
        REQUIRE(restored->GetTypeName() == type);
        REQUIRE(restored->ToJson()["pq_dim"].GetInt() == 13);
        REQUIRE(original->CheckCompatibility(restored));
    }
}

TEST_CASE("Product quantizers preserve legacy value handling", "[ut][ProductQuantizerParameter]") {
    for (const auto* type : {"pq", "pqfs"}) {
        CAPTURE(type);
        auto input = JsonType::Parse(R"({"pq_dim":13,"pca_dim":16,"sq4_uniform_trunc_rate":0.1})");
        input["type"].SetString(type);
        const bool has_pq_bits = std::string_view(type) == "pq";
        if (has_pq_bits) {
            input["pq_bits"].SetInt(5);
        }
        const auto param = QuantizerParameter::GetQuantizerParameterByJson(input);
        const auto restored = QuantizerParameter::GetQuantizerParameterByJson(param->ToJson());
        auto non_integer = JsonType::Parse(R"({"pq_dim":1.5})");
        if (has_pq_bits) {
            non_integer["pq_bits"].SetString("4");
        }
        restored->FromJson(non_integer);
        const auto json = restored->ToJson();
        REQUIRE(json["pq_dim"].GetInt() == 13);
        REQUIRE_FALSE(json.Contains("pca_dim"));
        REQUIRE_FALSE(json.Contains("sq4_uniform_trunc_rate"));
        if (has_pq_bits) {
            REQUIRE(json["pq_bits"].GetInt() == 5);
        } else {
            REQUIRE_FALSE(json.Contains("pq_bits"));
        }
    }
}

TEST_CASE("Product quantizers reject misspelled keys", "[ut][ProductQuantizerParameter]") {
    ProductQuantizerParameter pq;
    REQUIRE_THROWS(pq.FromJson(JsonType::Parse(R"({"pq_dmi":13})")));
    REQUIRE_THROWS(QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(R"({"type":"pqfs","pq_dmi":13})")));
}
