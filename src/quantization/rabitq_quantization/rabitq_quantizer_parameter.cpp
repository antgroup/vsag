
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

#include "rabitq_quantizer_parameter.h"

#include <cmath>
#include <type_traits>

#include "inner_string_params.h"
#include "utils/param_compat_macros.h"

namespace vsag {

namespace {
template <typename T>
struct Field {
    const char* key;
    T RaBitQuantizerParameter::* member;
    T (JsonType::*get)() const;

    template <typename Validate = void (*)(const JsonType&)>
    void
    Read(const JsonType& json,
         RaBitQuantizerParameter& parameter,
         Validate validate = nullptr) const {
        if (json.Contains(key)) {
            const auto value = json[key];
            parameter.*member = (value.*get)();
            if (validate != nullptr) {
                validate(value);
            }
        }
    }

    void
    Write(JsonType& json, const RaBitQuantizerParameter& parameter) const {
        if constexpr (std::is_same_v<T, uint64_t>) {
            json[key].SetUint64(parameter.*member);
        } else if constexpr (std::is_same_v<T, float>) {
            json[key].SetFloat(parameter.*member);
        } else if constexpr (std::is_same_v<T, bool>) {
            json[key].SetBool(parameter.*member);
        } else {
            static_assert(std::is_same_v<T, std::string>);
            json[key].SetString(parameter.*member);
        }
    }
};

const Field kPCADim{PCA_DIM_KEY, &RaBitQuantizerParameter::pca_dim_, &JsonType::GetUint64};
const Field kQueryBits{RABITQ_BITS_PER_DIM_QUERY,
                       &RaBitQuantizerParameter::num_bits_per_dim_query_,
                       &JsonType::GetUint64};
const Field kBaseBits{RABITQ_BITS_PER_DIM_BASE,
                      &RaBitQuantizerParameter::num_bits_per_dim_base_,
                      &JsonType::GetUint64};
const Field kFilterBits{RABITQ_BITS_PER_DIM_FILTER,
                        &RaBitQuantizerParameter::num_bits_per_dim_filter_,
                        &JsonType::GetUint64};
const Field kVersion{
    RABITQ_VERSION, &RaBitQuantizerParameter::rabitq_version_, &JsonType::GetString};
const Field kErrorRate{
    RABITQ_ERROR_RATE, &RaBitQuantizerParameter::rabitq_error_rate_, &JsonType::GetFloat};
const Field kUseFht{USE_FHT_KEY, &RaBitQuantizerParameter::use_fht_, &JsonType::GetBool};
const Field kFastEncode{
    FAST_ENCODE_RABITQ, &RaBitQuantizerParameter::fast_encode_rabitq_, &JsonType::GetBool};
const Field kFastEncodeRounds{FAST_ENCODE_RABITQ_ROUNDS,
                              &RaBitQuantizerParameter::fast_encode_rabitq_rounds_,
                              &JsonType::GetUint64};
}  // namespace

RaBitQuantizerParameter::RaBitQuantizerParameter()
    : QuantizerParameter(QUANTIZATION_TYPE_VALUE_RABITQ) {
}

void
RaBitQuantizerParameter::FromJson(const JsonType& json) {
    ValidateWithLegacyEnvelope(json,
                               {TYPE_KEY,
                                kPCADim.key,
                                kQueryBits.key,
                                kBaseBits.key,
                                kFilterBits.key,
                                kVersion.key,
                                kErrorRate.key,
                                kUseFht.key,
                                kFastEncode.key,
                                kFastEncodeRounds.key,
                                SQ4_UNIFORM_TRUNC_RATE});
    kPCADim.Read(json, *this);
    kQueryBits.Read(json, *this);

    if (num_bits_per_dim_query_ != 4 and num_bits_per_dim_query_ != 32) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            fmt::format("currently, only support rabitq_bits_per_dim_query = 4 or 32, but got {}",
                        num_bits_per_dim_query_));
    }

    kBaseBits.Read(json, *this);

    if (num_bits_per_dim_base_ > 8 or num_bits_per_dim_base_ < 1) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            fmt::format("currently, only support rabitq_bits_per_dim_base in [1, 8], but got {}",
                        num_bits_per_dim_base_));
    }
    kFilterBits.Read(json, *this);
    if (num_bits_per_dim_filter_ < 1 or num_bits_per_dim_filter_ > num_bits_per_dim_base_) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            fmt::format("rabitq_bits_per_dim_filter must be in [1, rabitq_bits_per_dim_base], "
                        "but got {} with rabitq_bits_per_dim_base={}",
                        num_bits_per_dim_filter_,
                        num_bits_per_dim_base_));
    }
    kVersion.Read(json, *this);
    if (this->rabitq_version_ != DEFAULT_RABITQ_VERSION and
        not IsSplitVersion(this->rabitq_version_)) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            fmt::format("unsupported rabitq_version: {}. Supported values are standard, split",
                        rabitq_version_));
    }
    if (IsSplitVersion(this->rabitq_version_)) {
        this->rabitq_version_ = RABITQ_VERSION_SPLIT;
    }
    if (this->rabitq_version_ == RABITQ_VERSION_SPLIT and this->num_bits_per_dim_query_ != 32) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "rabitq_version=split requires rabitq_bits_per_dim_query=32");
    }
    kErrorRate.Read(json, *this);
    if (not std::isfinite(this->rabitq_error_rate_) || this->rabitq_error_rate_ <= 0.0F) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            fmt::format("rabitq_error_rate must be finite and positive, got {}",
                                        rabitq_error_rate_));
    }
    kUseFht.Read(json, *this);
    kFastEncode.Read(json, *this);
    kFastEncodeRounds.Read(
        json, *this, +[](const JsonType& value) {
            if (not value.IsNumberInteger()) {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    "fast_encode_rabitq_rounds must be an integer");
            }
        });
    if (this->fast_encode_rabitq_rounds_ < MIN_FAST_ENCODE_RABITQ_ROUNDS or
        this->fast_encode_rabitq_rounds_ > MAX_FAST_ENCODE_RABITQ_ROUNDS) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            fmt::format("fast_encode_rabitq_rounds must be in [{}, {}], but got {}",
                                        MIN_FAST_ENCODE_RABITQ_ROUNDS,
                                        MAX_FAST_ENCODE_RABITQ_ROUNDS,
                                        fast_encode_rabitq_rounds_));
    }
}

JsonType
RaBitQuantizerParameter::ToJson() const {
    JsonType json;
    WriteType(json);
    kPCADim.Write(json, *this);
    kVersion.Write(json, *this);
    kQueryBits.Write(json, *this);
    kBaseBits.Write(json, *this);
    kFilterBits.Write(json, *this);
    kErrorRate.Write(json, *this);
    kUseFht.Write(json, *this);
    kFastEncode.Write(json, *this);
    kFastEncodeRounds.Write(json, *this);
    return json;
}

bool
RaBitQuantizerParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(RaBitQuantizerParameter, p, other);
    CHECK_FIELD_EQ(*this, *p, pca_dim_);
    CHECK_FIELD_EQ(*this, *p, num_bits_per_dim_query_);
    CHECK_FIELD_EQ(*this, *p, num_bits_per_dim_base_);
    CHECK_FIELD_EQ(*this, *p, num_bits_per_dim_filter_);
    CHECK_FIELD_EQ(*this, *p, rabitq_version_);
    CHECK_FIELD_EQ(*this, *p, use_fht_);
    return true;
}
}  // namespace vsag
