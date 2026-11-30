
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

#include "odescent_graph_parameter.h"

#include <fmt/format.h>

#include <utility>

#include "vsag/constants.h"

namespace vsag {
namespace {

const std::pair<const char*, int64_t ODescentParameter::*> kOptionalIntegers[] = {
    {ODESCENT_PARAMETER_GRAPH_ITER_TURN, &ODescentParameter::turn},
    {ODESCENT_PARAMETER_MIN_IN_DEGREE, &ODescentParameter::min_in_degree},
    {ODESCENT_PARAMETER_BUILD_BLOCK_SIZE, &ODescentParameter::block_size},
};
const std::pair<const char*, float ODescentParameter::*> kOptionalFloats[] = {
    {ODESCENT_PARAMETER_ALPHA, &ODescentParameter::alpha},
    {ODESCENT_PARAMETER_NEIGHBOR_SAMPLE_RATE, &ODescentParameter::sample_rate},
};

}  // namespace

bool
ODescentParameter::IsOptionalGraphKey(std::string_view key) {
    const auto contains = [key](const auto& fields) {
        for (const auto& [field_key, member] : fields) {
            if (key == field_key) {
                return true;
            }
        }
        return false;
    };
    return contains(kOptionalIntegers) || contains(kOptionalFloats);
}

void
ODescentParameter::FromJson(const JsonType& json) {
    CHECK_ARGUMENT(json.Contains(HGRAPH_GRAPH_MAX_DEGREE),
                   fmt::format("odescent parameters must contains {}", HGRAPH_GRAPH_MAX_DEGREE));
    max_degree = json[HGRAPH_GRAPH_MAX_DEGREE].GetInt();
    for (const auto& [key, field] : kOptionalFloats) {
        if (json.Contains(key)) {
            this->*field = json[key].GetFloat();
        }
    }
    for (const auto& [key, field] : kOptionalIntegers) {
        if (json.Contains(key)) {
            this->*field = json[key].GetInt();
        }
    }
}

JsonType
ODescentParameter::ToJson() const {
    JsonType json;
    json[HGRAPH_GRAPH_MAX_DEGREE].SetInt(max_degree);
    WriteOptionalFields(json);
    return json;
}

void
ODescentParameter::WriteOptionalFields(JsonType& json) const {
    for (const auto& [key, field] : kOptionalFloats) {
        json[key].SetFloat(this->*field);
    }
    for (const auto& [key, field] : kOptionalIntegers) {
        json[key].SetInt(this->*field);
    }
}

void
ODescentParameter::WriteIndexGraphDefaults(JsonType& graph_json) {
    ODescentParameter defaults;
    // Index-created graphs have historically used a different tuning profile.
    defaults.alpha = 1.2F;
    defaults.sample_rate = 0.2F;
    defaults.WriteOptionalFields(graph_json);
}

}  // namespace vsag
