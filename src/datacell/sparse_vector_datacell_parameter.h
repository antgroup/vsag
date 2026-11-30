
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

#include <fmt/format.h>

#include "flatten_interface.h"
#include "inner_string_params.h"
#include "utils/param_compat_macros.h"
#include "utils/pointer_define.h"

namespace vsag {
DEFINE_POINTER2(SparseVectorDataCellParam, SparseVectorDataCellParameter);
class SparseVectorDataCellParameter : public FlattenInterfaceParameter {
public:
    explicit SparseVectorDataCellParameter() : FlattenInterfaceParameter(SPARSE_VECTOR_DATA_CELL) {
    }

    void
    FromJson(const JsonType& json) override {
        ValidateVectorConfigKeys(json, "sparse datacell");
        const auto error =
            fmt::format("sparse datacell parameters must contains {}", IO_PARAMS_KEY);
        ReadPrimaryIO(json, error.c_str());
        CHECK_ARGUMENT(
            json.Contains(QUANTIZATION_PARAMS_KEY),
            fmt::format("sparse datacell parameters must contains {}", QUANTIZATION_PARAMS_KEY));
        ReadStorageQuantizer(json[QUANTIZATION_PARAMS_KEY]);
        CHECK_ARGUMENT(
            this->quantizer_parameter->GetTypeName() == QUANTIZATION_TYPE_VALUE_SPARSE,
            fmt::format("sparse datacell only support {}", QUANTIZATION_TYPE_VALUE_SPARSE));
    }

    JsonType
    ToJson() const override {
        JsonType json;
        WriteStorageParameters(json, /*include_supplement=*/false);
        json[CODES_TYPE_KEY].SetString(SPARSE_CODES);

        return json;
    }

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override {
        PARAM_CAST_OR_RETURN(SparseVectorDataCellParameter, p, other);
        CHECK_SUB_PARAM(*this, *p, quantizer_parameter);
        return true;
    }
};
}  // namespace vsag
