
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

#include "graph_datacell_parameter.h"

#include <fmt/format.h>

#include "inner_string_params.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"
namespace vsag {

void
GraphDataCellParameter::WriteDefaultCapacityAndRemoval(JsonType& json) {
    const GraphDataCellParameter defaults;
    json[GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].SetInt64(defaults.init_max_capacity_);
    defaults.WriteRemovalFields(json);
}

bool
GraphDataCellParameter::MapExternalCapacity(std::string_view key,
                                            const JsonType& value,
                                            JsonType& graph_json) {
    if (key != HGRAPH_INIT_CAPACITY) {
        return false;
    }
    graph_json[GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].SetJson(value);
    return true;
}

void
GraphDataCellParameter::FromJson(const JsonType& json) {
    CHECK_ARGUMENT(json.Contains(IO_PARAMS_KEY),
                   fmt::format("graph interface parameters must contains {}", IO_PARAMS_KEY));
    this->io_parameter_ = IOParameter::GetIOParameterByJson(json[IO_PARAMS_KEY]);
    ReadGraphFields(json);
    if (json.Contains(GRAPH_PARAM_INIT_MAX_CAPACITY_KEY)) {
        this->init_max_capacity_ = json[GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].GetUint64();
    }
    ReadRemovalFields(json);
}

JsonType
GraphDataCellParameter::ToJson() const {
    JsonType json;
    json[IO_PARAMS_KEY].SetJson(this->io_parameter_->ToJson());
    WriteGraphFields(json);
    json[GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].SetUint64(this->init_max_capacity_);
    WriteRemovalFields(json);
    return json;
}
bool
GraphDataCellParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(GraphDataCellParameter, p, other);
    return CheckRemovableGraphFields(*p, /*reverse_edges_first=*/true);
}

}  // namespace vsag
