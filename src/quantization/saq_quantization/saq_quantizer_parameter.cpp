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

#include "saq_quantizer_parameter.h"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>

#include "inner_string_params.h"
#include "utils/param_compat_macros.h"
#include "vsag_exception.h"

namespace vsag {
namespace {
struct SAQField {
    const char* key;
    void (*read)(SAQQuantizerParameter&, const JsonType&, const char*);
    void (*write)(const SAQQuantizerParameter&, JsonType&, const char*);
};

const std::array<SAQField, 3> kSAQFields{{
    {SAQ_AVG_BITS,
     [](SAQQuantizerParameter& p, const JsonType& json, const char* key) {
         if (json.Contains(key)) {
             const auto value = json[key];
             CHECK_ARGUMENT(value.IsNumber(), "saq_avg_bits must be a number");
             p.avg_bits_ = value.GetFloat();
         }
         const bool valid =
             std::isfinite(p.avg_bits_) and p.avg_bits_ >= 1.0F and p.avg_bits_ <= 8.0F;
         CHECK_ARGUMENT(
             valid, fmt::format("saq_avg_bits must be finite and in [1, 8], got {}", p.avg_bits_));
     },
     [](const SAQQuantizerParameter& p, JsonType& json, const char* key) {
         json[key].SetFloat(p.avg_bits_);
     }},
    {SAQ_SEGMENT_COUNT,
     [](SAQQuantizerParameter& p, const JsonType& json, const char* key) {
         if (json.Contains(key)) {
             const auto value = json[key];
             CHECK_ARGUMENT(value.IsNumberInteger(), "saq_segment_count must be an integer");
             CHECK_ARGUMENT(value.IsNumberUnsigned(), "saq_segment_count must not be negative");
             p.segment_count_ = value.GetUint64();
         }
     },
     [](const SAQQuantizerParameter& p, JsonType& json, const char* key) {
         json[key].SetUint64(p.segment_count_);
     }},
    {SAQ_RANDOM_ROTATION,
     [](SAQQuantizerParameter& p, const JsonType& json, const char* key) {
         if (json.Contains(key)) {
             const auto value = json[key];
             CHECK_ARGUMENT(value.IsBool(), "saq_random_rotation must be a boolean");
             p.random_rotation_ = value.GetBool();
         }
     },
     [](const SAQQuantizerParameter& p, JsonType& json, const char* key) {
         json[key].SetBool(p.random_rotation_);
     }},
}};

}  // namespace

bool
SAQQuantizerParameter::IsOptionKey(std::string_view key) {
    return std::any_of(kSAQFields.begin(), kSAQFields.end(), [key](const auto& field) {
        return key == field.key;
    });
}

SAQQuantizerParameter::SAQQuantizerParameter() : QuantizerParameter(QUANTIZATION_TYPE_VALUE_SAQ) {
}

void
SAQQuantizerParameter::FromJson(const JsonType& json) {
    RejectUnknownParameterKeys(
        json,
        [](std::string_view key) { return key == TYPE_KEY || IsOptionKey(key); },
        GetTypeName());
    for (const auto& field : kSAQFields) {
        field.read(*this, json, field.key);
    }
}

JsonType
SAQQuantizerParameter::ToJson() const {
    JsonType json;
    WriteType(json);
    for (const auto& field : kSAQFields) {
        field.write(*this, json, field.key);
    }
    return json;
}

bool
SAQQuantizerParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(SAQQuantizerParameter, p, other);
    CHECK_FIELD_EQ(*this, *p, avg_bits_);
    CHECK_FIELD_EQ(*this, *p, segment_count_);
    CHECK_FIELD_EQ(*this, *p, random_rotation_);
    return true;
}

}  // namespace vsag
