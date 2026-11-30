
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

#include "quantizer_parameter.h"

#include <fmt/format.h>

#include <unordered_map>

#include "fp32_quantizer_parameter.h"
#include "inner_string_params.h"
#include "product_quantization/pq_fastscan_quantizer_parameter.h"
#include "product_quantization/product_quantizer_parameter.h"
#include "quantization/int8_quantizer_parameter.h"
#include "rabitq_quantization/rabitq_quantizer_parameter.h"
#include "saq_quantization/saq_quantizer_parameter.h"
#include "scalar_quantization/sq_parameter_headers.h"
#include "sparse_quantization/sparse_quantizer_parameter.h"
#include "transform_quantization/transform_quantizer_parameter.h"

namespace vsag {
namespace {

using QuantizerParameterFactory = QuantizerParamPtr (*)();

template <typename ParameterType>
QuantizerParamPtr
CreateQuantizerParameter() {
    return std::make_shared<ParameterType>();
}

const std::unordered_map<std::string, QuantizerParameterFactory>&
QuantizerParameterFactories() {
    static const std::unordered_map<std::string, QuantizerParameterFactory> factories{
        {QUANTIZATION_TYPE_VALUE_FP32, CreateQuantizerParameter<FP32QuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_SQ4_LOCAL, CreateQuantizerParameter<SQ4LocalQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_SQ8_LOCAL, CreateQuantizerParameter<SQ8LocalQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_SQ8, CreateQuantizerParameter<ScalarQuantizerParameter<8>>},
        {QUANTIZATION_TYPE_VALUE_SQ8_UNIFORM,
         CreateQuantizerParameter<SQ8UniformQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_PQ, CreateQuantizerParameter<ProductQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_SQ4, CreateQuantizerParameter<ScalarQuantizerParameter<4>>},
        {QUANTIZATION_TYPE_VALUE_SQ4_UNIFORM,
         CreateQuantizerParameter<SQ4UniformQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_BF16, CreateQuantizerParameter<BF16QuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_FP16, CreateQuantizerParameter<FP16QuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_RABITQ, CreateQuantizerParameter<RaBitQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_SAQ, CreateQuantizerParameter<SAQQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_SPARSE, CreateQuantizerParameter<SparseQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_PQFS, CreateQuantizerParameter<PQFastScanQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_TQ, CreateQuantizerParameter<TransformQuantizerParameter>},
        {QUANTIZATION_TYPE_VALUE_INT8, CreateQuantizerParameter<INT8QuantizerParameter>},
    };
    return factories;
}

}  // namespace

QuantizerParamPtr
QuantizerParameter::CreateDefault(const std::string& type_name) {
    CHECK_ARGUMENT(type_name != QUANTIZATION_TYPE_VALUE_TQ,
                   "tq requires a transform chain; use "
                   "TransformQuantizerParameter::CreateDefault(chain)");
    JsonType json;
    json[TYPE_KEY].SetString(type_name);
    return GetQuantizerParameterByJson(json);
}

QuantizerParamPtr
QuantizerParameter::GetQuantizerParameterByJson(const JsonType& json) {
    const auto type_name = Parameter::TryToParseType(json);
    const auto& factories = QuantizerParameterFactories();
    const auto found = factories.find(type_name);
    CHECK_ARGUMENT(found != factories.end(), fmt::format("invalid quantizer name {}", type_name));
    auto parameter = found->second();
    parameter->FromJson(json);
    return parameter;
}

bool
QuantizerParameter::IsValidQuantizationType(const std::string& type_name) {
    const auto& factories = QuantizerParameterFactories();
    return factories.find(type_name) != factories.end();
}

QuantizerParameter::QuantizerParameter(std::string name) : name_(std::move(name)) {
}

void
QuantizerParameter::WriteType(JsonType& json) const {
    json[TYPE_KEY].SetString(name_);
}

void
QuantizerParameter::ValidateWithLegacyEnvelope(
    const JsonType& json, std::initializer_list<const char*> allowed_keys) const {
    RejectUnknownParameterKeys(json, allowed_keys, name_, [](std::string_view key) {
        return key == TQ_CHAIN_KEY || key == INPUT_DIM_KEY || key == MRLE_DIM_KEY ||
               key == RABITQ_USE_FHT || key == PRODUCT_QUANTIZATION_DIM_KEY ||
               SAQQuantizerParameter::IsOptionKey(key);
    });
}

void
TypeOnlyQuantizerParameter::FromJson(const JsonType&) {
}

JsonType
TypeOnlyQuantizerParameter::ToJson() const {
    JsonType json;
    WriteType(json);
    return json;
}

void
MoldQuantizerParameter::FromJson(const JsonType& json) {
    if (json.Contains(HOLD_MOLDS)) {
        hold_molds = json[HOLD_MOLDS].GetBool();
    }
}

JsonType
MoldQuantizerParameter::ToJson() const {
    JsonType json;
    WriteType(json);
    WriteHoldMolds(json, hold_molds);
    return json;
}

void
MoldQuantizerParameter::WriteHoldMolds(JsonType& json, bool hold_molds) {
    json[HOLD_MOLDS].SetBool(hold_molds);
}

}  // namespace vsag
