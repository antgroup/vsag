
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

#include "sparse_graph_datacell_parameter.h"

#include "utils/param_compat_macros.h"

namespace vsag {
SparseGraphDatacellParameter::SparseGraphDatacellParameter()
    : RemovableGraphParameter(GraphStorageTypes::GRAPH_STORAGE_TYPE_SPARSE) {
}

void
SparseGraphDatacellParameter::FromJson(const JsonType& json) {
    ReadGraphFields(json);
    ReadRemovalFields(json);
}

JsonType
SparseGraphDatacellParameter::ToJson() const {
    JsonType json;
    WriteGraphFields(json);
    WriteRemovalFields(json);
    return json;
}

bool
SparseGraphDatacellParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(SparseGraphDatacellParameter, p, other);
    return CheckRemovableGraphFields(*p, /*reverse_edges_first=*/false);
}
}  // namespace vsag
