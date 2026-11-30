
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

#include "inner_string_params.h"
#include "quantization/quantizer_parameter.h"

namespace vsag {

class ProductQuantizerCommonParameter : public QuantizerParameter {
public:
    int64_t pq_dim_{1};

protected:
    using QuantizerParameter::QuantizerParameter;

    void
    ValidateProductKeys(const JsonType& json, const char* extra_key = nullptr) const {
        // Legacy graph code-cell configurations reuse one envelope across quantizers.
        RejectUnknownParameterKeys(json,
                                   {TYPE_KEY,
                                    PRODUCT_QUANTIZATION_DIM_KEY,
                                    PCA_DIM_KEY,
                                    SQ4_UNIFORM_TRUNC_RATE,
                                    extra_key},
                                   GetTypeName());
    }

    void
    ReadProductDimension(const JsonType& json) {
        if (json.Contains(PRODUCT_QUANTIZATION_DIM_KEY) &&
            json[PRODUCT_QUANTIZATION_DIM_KEY].IsNumberInteger()) {
            pq_dim_ = json[PRODUCT_QUANTIZATION_DIM_KEY].GetInt();
        }
    }

    void
    WriteProductDimension(JsonType& json) const {
        json[PRODUCT_QUANTIZATION_DIM_KEY].SetInt(pq_dim_);
    }
};

}  // namespace vsag
