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

#include <string>

#include "algorithm/graph_build_budget_parameter.h"
#include "algorithm/inner_index_parameter.h"
#include "algorithm/quantizer_parameter_mapping.h"
#include "datacell/datacell_storage_parameters.h"
#include "datacell/graph_interface_parameter.h"
#include "impl/adaptive_pruning.h"
#include "impl/odescent/odescent_graph_parameter.h"
#include "impl/pipnn/pipnn_graph_builder.h"
#include "impl/transform/vector_transformer_parameter.h"
#include "inner_string_params.h"
#include "json_types.h"
#include "quantization/transform_quantization/transform_quantizer_parameter.h"
#include "vsag/constants.h"

namespace vsag {

// These external keys have exactly the same destinations in HGraph and Pyramid.
inline bool
MapCommonGraphParameter(const std::string& key, const JsonType& value, JsonType& parameters) {
    if (GraphInterfaceParameter::MapExternalGraphOption(key, value, parameters) ||
        MapExternalGraphStorageType(key, value, parameters) ||
        MapExternalGraphBuildType(key, value, parameters) ||
        TransformQuantizerParameter::MapExternalChain(key, value, parameters) ||
        GraphBuildBudgetParameter::MapExternalConstructionBudget(key, value, parameters) ||
        InnerIndexParameter::MapExternalGraphBuildOption(key, value, parameters)) {
        return true;
    }
    if (DataCellStorageParameters::MapExternalStorageOption(
            key, value, parameters, BASE_CODES_KEY) ||
        DataCellStorageParameters::MapExternalSupplementOption(
            key, value, parameters, BASE_CODES_KEY) ||
        MapProductQuantizerDimension(key, value, parameters, BASE_CODES_KEY) ||
        MapRaBitQQuantizerOption(key, value, parameters, BASE_CODES_KEY) ||
        MapSAQQuantizerOption(key, value, parameters, BASE_CODES_KEY)) {
        return true;
    }
    if (AdaptivePruningParameter::IsConfigKey(key)) {
        parameters[key].SetJson(value);
        return true;
    }
    if (ODescentParameter::IsOptionalGraphKey(key) ||
        PiPNNGraphBuilderParameter::IsGraphConfigKey(key)) {
        parameters[GRAPH_KEY][key].SetJson(value);
        return true;
    }
    auto transformer_config = parameters[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY];
    if (VectorTransformerParameter::MapExternalDimension(key, value, transformer_config)) {
        return true;
    }
    return GraphSourceIdParameter::MapExternalSourceId(key, value, parameters);
}

}  // namespace vsag
