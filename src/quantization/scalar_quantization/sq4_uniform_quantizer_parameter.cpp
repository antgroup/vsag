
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

#include "sq4_uniform_quantizer_parameter.h"

#include <cmath>

#include "inner_string_params.h"
#include "utils/param_compat_macros.h"

namespace vsag {
SQ4UniformQuantizerParameter::SQ4UniformQuantizerParameter()
    : QuantizerParameter(QUANTIZATION_TYPE_VALUE_SQ4_UNIFORM) {
}

void
SQ4UniformQuantizerParameter::FromJson(const JsonType& json) {
    // Index mappers can forward recognized options for an inactive codec.
    ValidateWithLegacyEnvelope(json,
                               {TYPE_KEY,
                                SQ4_UNIFORM_TRUNC_RATE,
                                PCA_DIM_KEY,
                                RABITQ_BITS_PER_DIM_BASE,
                                RABITQ_BITS_PER_DIM_QUERY,
                                RABITQ_BITS_PER_DIM_FILTER,
                                RABITQ_VERSION,
                                USE_FHT_KEY,
                                RABITQ_ERROR_RATE,
                                FAST_ENCODE_RABITQ,
                                FAST_ENCODE_RABITQ_ROUNDS});
    if (json.Contains(SQ4_UNIFORM_TRUNC_RATE)) {
        this->trunc_rate_ = json[SQ4_UNIFORM_TRUNC_RATE].GetFloat();
    }
    ValidateTruncRate(this->trunc_rate_);
}

void
SQ4UniformQuantizerParameter::ValidateTruncRate(float trunc_rate) {
    if (!std::isfinite(trunc_rate) || trunc_rate < 0.0F || trunc_rate > 0.5F) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            fmt::format("sq4_uniform_trunc_rate must be finite and in [0, 0.5], but got {}",
                        trunc_rate));
    }
}

JsonType
SQ4UniformQuantizerParameter::ToJson() const {
    JsonType json;
    WriteType(json);
    json[SQ4_UNIFORM_TRUNC_RATE].SetFloat(this->trunc_rate_);
    return json;
}
bool
SQ4UniformQuantizerParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(SQ4UniformQuantizerParameter, p, other);
    CHECK_FIELD_EQ(*this, *p, trunc_rate_);
    return true;
}
}  // namespace vsag
