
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

#include "bucket_datacell_parameter.h"

#include "inner_string_params.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

namespace vsag {
namespace {
const char* const kBucketCountKey = BUCKETS_COUNT_KEY;
const char* const kUseResidualKey = BUCKET_USE_RESIDUAL_KEY;
}  // namespace

BucketDataCellParameter::BucketDataCellParameter() = default;

std::shared_ptr<BucketDataCellParameter>
BucketDataCellParameter::CreateDefault(const std::string& quantization_type,
                                       const std::string& io_type) {
    auto parameter = std::make_shared<BucketDataCellParameter>();
    parameter->SetDefaultStorage(quantization_type, io_type);
    return parameter;
}

bool
BucketDataCellParameter::MapExternalIVFOption(std::string_view key,
                                              const JsonType& value,
                                              JsonType& parameters) {
    const char* field = nullptr;
    if (key == IVF_BUCKETS_COUNT) {
        field = kBucketCountKey;
    } else if (key == IVF_USE_RESIDUAL) {
        field = kUseResidualKey;
    } else {
        return false;
    }
    parameters[BUCKET_PARAMS_KEY][field].SetJson(value);
    return true;
}

void
BucketDataCellParameter::FromJson(const JsonType& json) {
    RejectUnknownParameterKeys(
        json,
        [](std::string_view key) {
            return IsStorageConfigKey(key) || key == kBucketCountKey || key == kUseResidualKey;
        },
        "bucket");
    ReadStorageIO(json, "bucket");

    ReadStorageQuantizer(RequireStorageQuantizerConfig(json, "bucket"));

    if (json.Contains(kBucketCountKey)) {
        this->buckets_count = json[kBucketCountKey].GetInt();
    }

    if (json.Contains(kUseResidualKey)) {
        this->use_residual_ = json[kUseResidualKey].GetBool();
    }
}

JsonType
BucketDataCellParameter::ToJson() const {
    JsonType json;
    WriteStorageParameters(json);
    json[kUseResidualKey].SetBool(this->use_residual_);
    json[kBucketCountKey].SetInt(this->buckets_count);
    return json;
}
bool
BucketDataCellParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(BucketDataCellParameter, p, other);
    CHECK_SUB_PARAM(*this, *p, quantizer_parameter);
    CHECK_FIELD_EQ(*this, *p, buckets_count);
    CHECK_FIELD_EQ(*this, *p, use_residual_);
    return true;
}
}  // namespace vsag
