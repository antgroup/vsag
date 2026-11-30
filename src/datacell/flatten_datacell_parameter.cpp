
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

#include "flatten_datacell_parameter.h"

#include "inner_string_params.h"
#include "quantization/rabitq_quantization/rabitq_quantizer_parameter.h"
#include "utils/param_compat_macros.h"

namespace vsag {
FlattenDataCellParamPtr
FlattenDataCellParameter::CreateDefault(const std::string& quantization_type,
                                        const std::string& io_type,
                                        bool hold_molds) {
    auto parameter = std::make_shared<FlattenDataCellParameter>();
    parameter->SetDefaultStorage(quantization_type, io_type);
    if (auto molds =
            std::dynamic_pointer_cast<MoldQuantizerParameter>(parameter->quantizer_parameter);
        molds != nullptr) {
        molds->hold_molds = hold_molds;
    }
    return parameter;
}

FlattenDataCellParameter::FlattenDataCellParameter()
    : FlattenInterfaceParameter(FLATTEN_DATA_CELL) {
}

void
FlattenDataCellParameter::FromJson(const JsonType& json) {
    ValidateVectorConfigKeys(json, "flatten");
    ReadStorageIO(json, "flatten");

    const auto quantizer_config = RequireStorageQuantizerConfig(json, "flatten");

    const bool is_split_codes =
        json.Contains(CODES_TYPE_KEY) && json[CODES_TYPE_KEY].GetString() == RABITQ_SPLIT_CODES;
    ReadStorageQuantizer(quantizer_config);
    if (is_split_codes) {
        const auto canonical_quantizer_json = this->quantizer_parameter->ToJson();
        CHECK_ARGUMENT(canonical_quantizer_json.Contains(RABITQ_VERSION) &&
                           RaBitQuantizerParameter::IsSplitVersion(
                               canonical_quantizer_json[RABITQ_VERSION].GetString()),
                       "codes_type=rabitq_split requires a split RaBitQ quantizer");
    }
    this->name = FLATTEN_DATA_CELL;
    if (is_split_codes) {
        this->name = RABITQ_SPLIT_DATA_CELL;
    }
}

JsonType
FlattenDataCellParameter::ToJson() const {
    JsonType json;
    json[CODES_TYPE_KEY].SetString(this->name == RABITQ_SPLIT_DATA_CELL ? RABITQ_SPLIT_CODES
                                                                        : FLATTEN_CODES);
    WriteStorageParameters(json);
    return json;
}
bool
FlattenDataCellParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(FlattenDataCellParameter, p, other);
    CHECK_FIELD_EQ(*this, *p, name);
    CHECK_SUB_PARAM(*this, *p, quantizer_parameter);
    return true;
}
}  // namespace vsag
