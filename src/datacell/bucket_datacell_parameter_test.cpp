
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

#include "bucket_datacell_parameter.h"

#include "flatten_datacell_parameter.h"
#include "multi_vector_datacell_parameter.h"
#include "parameter_test.h"
#include "quantization/int8_quantizer_parameter.h"
#include "quantization/rabitq_quantization/rabitq_quantizer_parameter.h"
#include "quantization/transform_quantization/transform_quantizer_parameter.h"
#include "unittest.h"

using namespace vsag;

TEST_CASE("DataCell default factories", "[ut][DataCellParameter][CreateDefault]") {
    SECTION("bucket owns IO and quantizer defaults") {
        auto parameter = BucketDataCellParameter::CreateDefault(QUANTIZATION_TYPE_VALUE_RABITQ,
                                                                IO_TYPE_VALUE_BLOCK_MEMORY_IO);
        auto json = parameter->ToJson();
        REQUIRE(json[IO_PARAMS_KEY][TYPE_KEY].GetString() == IO_TYPE_VALUE_BLOCK_MEMORY_IO);
        REQUIRE(json[QUANTIZATION_PARAMS_KEY][TYPE_KEY].GetString() ==
                QUANTIZATION_TYPE_VALUE_RABITQ);
        REQUIRE(json[QUANTIZATION_PARAMS_KEY][RABITQ_ERROR_RATE].GetFloat() ==
                RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE);
    }

    SECTION("flatten owns hold molds") {
        auto fp32_parameter = FlattenDataCellParameter::CreateDefault(
            QUANTIZATION_TYPE_VALUE_FP32, IO_TYPE_VALUE_BLOCK_MEMORY_IO, true);
        REQUIRE(fp32_parameter->ToJson()[QUANTIZATION_PARAMS_KEY][HOLD_MOLDS].GetBool());

        auto int8_parameter = FlattenDataCellParameter::CreateDefault(
            QUANTIZATION_TYPE_VALUE_INT8, IO_TYPE_VALUE_BLOCK_MEMORY_IO, true);
        REQUIRE(int8_parameter->quantizer_parameter->GetTypeName() == QUANTIZATION_TYPE_VALUE_INT8);
        auto int8 =
            std::dynamic_pointer_cast<INT8QuantizerParameter>(int8_parameter->quantizer_parameter);
        REQUIRE(int8 != nullptr);
        REQUIRE(int8->hold_molds);
    }

    SECTION("multi-vector owns IO defaults") {
        auto parameter = MultiVectorDataCellParameter::CreateDefault(IO_TYPE_VALUE_BLOCK_MEMORY_IO);
        auto json = parameter->ToJson();
        REQUIRE(json[CODES_TYPE_KEY].GetString() == MULTI_VECTOR_CODES);
        REQUIRE(json[IO_PARAMS_KEY][TYPE_KEY].GetString() == IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    }

    SECTION("transform quantizer owns transformer and bottom defaults") {
        auto json = TransformQuantizerParameter::CreateDefault(" mrle, rabitq ")->ToJson();
        REQUIRE(json[TQ_CHAIN_KEY].GetString() == "mrle,rabitq");
        REQUIRE(json[MRLE_DIM_KEY].GetInt() == 0);
        REQUIRE(json[TYPE_KEY].GetString() == QUANTIZATION_TYPE_VALUE_TQ);
        REQUIRE(json[RABITQ_ERROR_RATE].GetFloat() ==
                RaBitQuantizerParameter::DEFAULT_RABITQ_ERROR_RATE);
    }
}

TEST_CASE("BucketDataCellParameter ToJson Test", "[ut][BucketDataCellParameter]") {
    std::string param_str = R"(
    {
        "io_params": {
            "type": "memory_io"
        },
        "quantization_params": {
            "type": "sq8"
        },
        "buckets_count": 10
    })";
    auto param = std::make_shared<BucketDataCellParameter>();
    auto json = JsonType::Parse(param_str);
    param->FromJson(json);
    REQUIRE(param->buckets_count == 10);
    ParameterTest::TestToJson(param);
}

TEST_CASE("BucketDataCellParameter Parse Exception", "[ut][BucketDataCellParameter]") {
    auto check_param = [](const std::string& str) -> BucketDataCellParamPtr {
        auto param = std::make_shared<BucketDataCellParameter>();
        auto json = JsonType::Parse(str);
        param->FromJson(json);
        return param;
    };

    SECTION("miss io param") {
        std::string param_str = R"(
        {
            "quantization_params": {
                "type": "sq8",
            },
            "buckets_count": 10
        })";
        REQUIRE_THROWS(check_param(param_str));
    }

    SECTION("miss quantization param") {
        std::string param_str = R"(
        {
            "io_params": {
                "type": "memory_io"
            },
            "buckets_count": 10
        })";
        REQUIRE_THROWS(check_param(param_str));
    }

    SECTION("wrong io param type") {
        std::string param_str = R"(
        {
            "io_params": {
                "type": "wrong_io"
            },
            "buckets_count": 10
        })";
        REQUIRE_THROWS(check_param(param_str));
    }

    SECTION("wrong quantization param type") {
        std::string param_str = R"(
        {
            "quantization_params": {
                "type": "wrong_quantization",
            },
            "buckets_count": 10
        })";
        REQUIRE_THROWS(check_param(param_str));
    }

    SECTION("valid on missing buckets_count") {
        std::string param_str = R"(
        {
            "io_params": {
                "type": "memory_io"
            },
            "quantization_params": {
                "type": "sq8"
            }
        })";
        auto param = check_param(param_str);
    }
}

TEST_CASE("BucketDataCellParameter rejects misspelled fields", "[ut][BucketDataCellParameter]") {
    auto json = JsonType::Parse(R"({"io_params":{"type":"memory_io"},
                                   "quantization_params":{"type":"sq8"},
                                   "buckets_count":7,"use_residual":true})");
    BucketDataCellParameter original;
    REQUIRE_NOTHROW(original.FromJson(json));
    BucketDataCellParameter restored;
    const auto saved = original.ToJson();
    REQUIRE_NOTHROW(restored.FromJson(saved));
    REQUIRE(restored.ToJson()["buckets_count"].GetInt() == 7);
    REQUIRE(restored.ToJson()["use_residual"].GetBool());
    json["bucket_count"].SetInt(9);
    REQUIRE_THROWS(original.FromJson(json));
}

TEST_CASE("bucket CheckCompatibility", "[ut][BucketDataCellParameter]") {
    std::string param_str = R"(
    {
        "io_params": {
            "type": "memory_io"
        },
        "quantization_params": {
            "type": "sq8"
        },
        "buckets_count": 10
    })";
    auto param = std::make_shared<BucketDataCellParameter>();
    param->FromString(param_str);
    REQUIRE(param->CheckCompatibility(param));
    auto other_type_param = std::make_shared<vsag::EmptyParameter>();
    REQUIRE_FALSE(param->CheckCompatibility(other_type_param));
}

TEST_CASE("Dense flatten rejects unknown envelope keys", "[ut][DataCellParameter]") {
    const auto original = FlattenDataCellParameter::CreateDefault(QUANTIZATION_TYPE_VALUE_FP32,
                                                                  IO_TYPE_VALUE_MEMORY_IO);
    const auto output = original->ToJson();
    const auto restored = CreateFlattenParam(output);
    REQUIRE(original->CheckCompatibility(restored));
    auto typo = output;
    typo["code_type"].SetString("flatten");
    REQUIRE_THROWS_AS(CreateFlattenParam(typo), VsagException);
}
