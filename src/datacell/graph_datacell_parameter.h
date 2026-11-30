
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

#include "graph_interface_parameter.h"
#include "io/common/io_parameter.h"
#include "utils/pointer_define.h"

namespace vsag {
DEFINE_POINTER2(GraphDataCellParam, GraphDataCellParameter);
class GraphDataCellParameter : public RemovableGraphParameter {
public:
    GraphDataCellParameter()
        : RemovableGraphParameter(GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT) {
    }

    static void
    WriteDefaultCapacityAndRemoval(JsonType& json);

    static bool
    MapExternalCapacity(std::string_view key, const JsonType& value, JsonType& graph_json);

    void
    FromJson(const JsonType& json) override;

    JsonType
    ToJson() const override;

    bool
    CheckCompatibility(const vsag::ParamPtr& other) const override;

public:
    IOParamPtr io_parameter_{nullptr};

    uint64_t init_max_capacity_{100};
};
}  // namespace vsag
