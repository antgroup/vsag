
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

#include "vector_transformer_parameter.h"

#include "inner_string_params.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

namespace vsag {
namespace {

struct DimensionField {
    const char* key;
    uint32_t VectorTransformerParameter::* member;
    const char* external_key{nullptr};
};

const DimensionField kDimensions[] = {
    {INPUT_DIM_KEY, &VectorTransformerParameter::input_dim_},
    {PCA_DIM_KEY, &VectorTransformerParameter::pca_dim_},
    {MRLE_DIM_KEY, &VectorTransformerParameter::mrle_dim_, INDEX_MRLE_DIM},
};

}  // namespace

bool
VectorTransformerParameter::MapExternalDimension(std::string_view key,
                                                 const JsonType& value,
                                                 JsonType& transformer_json) {
    for (const auto& field : kDimensions) {
        if (field.external_key != nullptr && key == field.external_key) {
            transformer_json[field.key].SetJson(value);
            return true;
        }
    }
    return false;
}

void
VectorTransformerParameter::FromJson(const JsonType& json) {
    for (const auto& [key, field, external_key] : kDimensions) {
        if (json.Contains(key)) {
            this->*field = json[key].GetInt();
        }
    }
}

JsonType
VectorTransformerParameter::ToJson() const {
    JsonType json;
    WriteDimensions(json);
    return json;
}

void
VectorTransformerParameter::WriteDimensions(JsonType& json) const {
    for (const auto& [key, field, external_key] : kDimensions) {
        json[key].SetInt(this->*field);
    }
}

void
VectorTransformerParameter::EraseDimensions(JsonType& json, bool preserve_pca_dim) {
    for (const auto& [key, field, external_key] : kDimensions) {
        if (not preserve_pca_dim || field != &VectorTransformerParameter::pca_dim_) {
            json.Erase(key);
        }
    }
}

bool
VectorTransformerParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(VectorTransformerParameter, p, other);
    for (const auto& [key, field, external_key] : kDimensions) {
        if (this->*field != p.get()->*field) {
            logger::error("Vector transformer parameter mismatch: {}", key);
            return false;
        }
    }
    return true;
}

}  // namespace vsag
