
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

#pragma once

#include <string_view>

#include "index_common_param.h"
#include "quantization/quantizer_parameter.h"

namespace vsag {
class VectorTransformerParameter : public Parameter {
public:
    VectorTransformerParameter() = default;

    static bool
    MapExternalDimension(std::string_view key, const JsonType& value, JsonType& transformer_json);

    ~VectorTransformerParameter() override = default;

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override;

public:
    // The legacy TQ envelope places transformer and quantizer fields in one object.
    void
    WriteDimensions(JsonType& json) const;

    static void
    EraseDimensions(JsonType& json, bool preserve_pca_dim);

    uint32_t input_dim_{0};
    uint32_t pca_dim_{0};
    uint32_t mrle_dim_{0};
};

}  // namespace vsag
