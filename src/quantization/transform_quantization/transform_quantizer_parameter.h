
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

#include "inner_string_params.h"
#include "quantization/quantizer_parameter.h"
#include "utils/pointer_define.h"

namespace vsag {
DEFINE_POINTER2(TransformQuantizerParam, TransformQuantizerParameter)
class TransformQuantizerParameter : public QuantizerParameter {
public:
    static TransformQuantizerParamPtr
    CreateDefault(const std::string& chain);

    static bool
    MapExternalChain(std::string_view key, const JsonType& value, JsonType& parameters);

    TransformQuantizerParameter();

    ~TransformQuantizerParameter() override = default;

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override;

    static std::vector<std::string>
    SplitString(const std::string& input, char delimiter = ',');

    static std::string
    MergeStrings(const std::vector<std::string>& vec, char delimiter = ',');

    std::string
    GetBottomQuantizationName() const {
        return base_quantizer_json_[TYPE_KEY].GetString();
    }

    JsonType
    BottomQuantizerConfig() const;

public:
    std::vector<std::string> tq_chain_;
    JsonType base_quantizer_json_;  // store param of base quantizer
};
}  // namespace vsag
