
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

#include "gno_imi_parameter.h"

#include <fmt/format.h>

#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

namespace vsag {

namespace {
struct BucketCountField {
    const char* key;
    int32_t GNOIMIParameter::* member;
};

const BucketCountField kFirstOrder{GNO_IMI_FIRST_ORDER_BUCKETS_COUNT,
                                   &GNOIMIParameter::first_order_buckets_count};
const BucketCountField kSecondOrder{GNO_IMI_SECOND_ORDER_BUCKETS_COUNT,
                                    &GNOIMIParameter::second_order_buckets_count};
}  // namespace

GNOIMIParameter::GNOIMIParameter() = default;

const char*
GNOIMIParameter::FindBucketCountKey(std::string_view key) {
    for (const auto& field : {kFirstOrder, kSecondOrder}) {
        if (key == field.key) {
            return field.key;
        }
    }
    return nullptr;
}

void
GNOIMIParameter::FromJson(const JsonType& json) {
    RejectUnknownParameterKeys(json, {kFirstOrder.key, kSecondOrder.key}, "gno_imi");
    CHECK_ARGUMENT(json.Contains(kFirstOrder.key),
                   fmt::format("ivf parameters must contains {}", kFirstOrder.key));
    this->*kFirstOrder.member = static_cast<int32_t>(json[kFirstOrder.key].GetInt());
    this->*kSecondOrder.member = json.Contains(kSecondOrder.key)
                                     ? static_cast<int32_t>(json[kSecondOrder.key].GetInt())
                                     : this->*kFirstOrder.member;
}

JsonType
GNOIMIParameter::ToJson() const {
    JsonType json;
    for (const auto& field : {kFirstOrder, kSecondOrder}) {
        json[field.key].SetInt(this->*field.member);
    }
    return json;
}
bool
GNOIMIParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(GNOIMIParameter, p, other);
    CHECK_FIELD_EQ(*this, *p, first_order_buckets_count);
    CHECK_FIELD_EQ(*this, *p, second_order_buckets_count);
    return true;
}
}  // namespace vsag
