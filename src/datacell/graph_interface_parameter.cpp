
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

#include "graph_interface_parameter.h"

#include <fmt/format.h>

#include <utility>

#include "compressed_graph_datacell_parameter.h"
#include "graph_datacell_parameter.h"
#include "inner_string_params.h"
#include "sparse_graph_datacell_parameter.h"
#include "utils/param_compat_macros.h"

namespace vsag {
namespace {

const std::pair<GraphStorageTypes, const char*> kSelectableStorageTypes[] = {
    {GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT, GRAPH_STORAGE_TYPE_VALUE_FLAT},
    {GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED, GRAPH_STORAGE_TYPE_VALUE_COMPRESSED},
};

const auto* const kStorageTypeKey = GRAPH_STORAGE_TYPE_KEY;
const auto* const kDegreeKey = GRAPH_PARAM_MAX_DEGREE_KEY;
const auto* const kSupportRemoveKey = HGRAPH_SUPPORT_REMOVE;
const auto* const kRemoveFlagBitKey = HGRAPH_REMOVE_FLAG_BIT;
const auto* const kReverseEdgesKey = HGRAPH_USE_REVERSE_EDGES_KEY;
const auto* const kSupportDuplicateKey = SUPPORT_DUPLICATE;
const std::pair<const char*, bool GraphInterfaceParameter::*> kGraphFlags[] = {
    {kReverseEdgesKey, &GraphInterfaceParameter::use_reverse_edges_},
    {kSupportDuplicateKey, &GraphInterfaceParameter::support_duplicate_},
};

}  // namespace

bool
MapExternalGraphStorageType(std::string_view key, const JsonType& value, JsonType& parameters) {
    if (key != HGRAPH_GRAPH_STORAGE_TYPE) {
        return false;
    }
    parameters[GRAPH_KEY][kStorageTypeKey].SetJson(value);
    return true;
}

GraphStorageTypes
ReadGraphStorageType(const JsonType& graph_json, GraphStorageStringValidation validation) {
    if (not graph_json.Contains(kStorageTypeKey)) {
        return kDefaultGraphStorageType;
    }
    const auto value = graph_json[kStorageTypeKey];
    if (validation == GraphStorageStringValidation::RequireString) {
        CHECK_ARGUMENT(value.IsString(), "graph_storage_type must be a string");
    }
    const auto name = value.GetString();
    for (const auto& [type, type_name] : kSelectableStorageTypes) {
        if (name == type_name) {
            return type;
        }
    }
    throw VsagException(ErrorType::INVALID_ARGUMENT,
                        fmt::format("invalid graph_storage_type: {}", name));
}

static const char*
GraphStorageTypeToString(GraphStorageTypes storage_type) {
    for (const auto& [type, type_name] : kSelectableStorageTypes) {
        if (storage_type == type) {
            return type_name;
        }
    }
    return GRAPH_STORAGE_TYPE_VALUE_FLAT;
}

void
WriteGraphStorageType(JsonType& graph_json, GraphStorageTypes storage_type) {
    graph_json[kStorageTypeKey].SetString(GraphStorageTypeToString(storage_type));
}

bool
HasExplicitGraphStorageType(const JsonType& graph_json, GraphStorageTypes storage_type) {
    return graph_json.Contains(kStorageTypeKey) &&
           graph_json[kStorageTypeKey].GetString() == GraphStorageTypeToString(storage_type);
}

void
GraphInterfaceParameter::WriteExternalGraphDefaults(JsonType& graph_json,
                                                    bool include_degree_and_reverse_edges) {
    if (include_degree_and_reverse_edges) {
        graph_json[kDegreeKey].SetInt(kDefaultMaxDegree);
        graph_json[kReverseEdgesKey].SetBool(kDefaultUseReverseEdges);
    }
    graph_json[kSupportDuplicateKey].SetBool(kDefaultSupportDuplicate);
}

bool
GraphInterfaceParameter::MapExternalGraphOption(const std::string& key,
                                                const JsonType& value,
                                                JsonType& parameters) {
    if (key == HGRAPH_GRAPH_MAX_DEGREE) {
        parameters[GRAPH_KEY][kDegreeKey].SetJson(value);
        return true;
    }
    if (key == HGRAPH_SUPPORT_DUPLICATE) {
        // The index and its graph both consume this external option.
        parameters[kSupportDuplicateKey].SetJson(value);
        parameters[GRAPH_KEY][kSupportDuplicateKey].SetJson(value);
        return true;
    }
    return false;
}

bool
GraphInterfaceParameter::MapExternalReverseEdges(const std::string& key,
                                                 const JsonType& value,
                                                 JsonType& graph_json) {
    if (key != HGRAPH_USE_REVERSE_EDGES) {
        return false;
    }
    graph_json[kReverseEdgesKey].SetJson(value);
    return true;
}

void
GraphInterfaceParameter::ReadGraphFields(const JsonType& json) {
    if (json.Contains(kDegreeKey)) {
        max_degree_ = json[kDegreeKey].GetUint64();
    }
    for (const auto& [key, member] : kGraphFlags) {
        if (json.Contains(key)) {
            this->*member = json[key].GetBool();
        }
    }
}

void
GraphInterfaceParameter::WriteGraphFields(JsonType& json) const {
    json[kDegreeKey].SetUint64(max_degree_);
    for (const auto& [key, member] : kGraphFlags) {
        json[key].SetBool(this->*member);
    }
}

bool
GraphInterfaceParameter::CheckMaxDegree(const GraphInterfaceParameter& other) const {
    CHECK_FIELD_EQ(*this, other, max_degree_);
    return true;
}

bool
GraphInterfaceParameter::CheckGraphFlags(const GraphInterfaceParameter& other,
                                         bool reverse_edges_first) const {
    if (reverse_edges_first) {
        CHECK_FIELD_EQ(*this, other, use_reverse_edges_);
    }
    CHECK_FIELD_EQ(*this, other, support_duplicate_);
    if (!reverse_edges_first) {
        CHECK_FIELD_EQ(*this, other, use_reverse_edges_);
    }
    return true;
}

bool
GraphInterfaceParameter::CheckGraphFields(const GraphInterfaceParameter& other,
                                          bool reverse_edges_first) const {
    return CheckMaxDegree(other) && CheckGraphFlags(other, reverse_edges_first);
}

GraphInterfaceParamPtr
GraphInterfaceParameter::GetGraphParameterByJson(GraphStorageTypes graph_type,
                                                 const JsonType& json) {
    GraphInterfaceParamPtr param{nullptr};
    switch (graph_type) {
        case GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT:
            param = std::make_shared<GraphDataCellParameter>();
            break;
        case GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED:
            param = std::make_shared<CompressedGraphDatacellParameter>();
            break;
        case GraphStorageTypes::GRAPH_STORAGE_TYPE_SPARSE:
            param = std::make_shared<SparseGraphDatacellParameter>();
            break;
    }
    param->FromJson(json);
    return param;
}
bool
RemovableGraphParameter::MapExternalRemovalOption(const std::string& key,
                                                  const JsonType& value,
                                                  JsonType& graph_json) {
    if (key != kSupportRemoveKey && key != kRemoveFlagBitKey) {
        return false;
    }
    graph_json[key].SetJson(value);
    return true;
}

void
RemovableGraphParameter::ReadRemovalFields(const JsonType& json) {
    if (json.Contains(kSupportRemoveKey)) {
        support_remove_ = json[kSupportRemoveKey].GetBool();
    }
    if (json.Contains(kRemoveFlagBitKey)) {
        remove_flag_bit_ = static_cast<uint32_t>(json[kRemoveFlagBitKey].GetInt());
    }
}

void
RemovableGraphParameter::WriteRemovalFields(JsonType& json) const {
    json[kSupportRemoveKey].SetBool(support_remove_);
    json[kRemoveFlagBitKey].SetInt(remove_flag_bit_);
}

bool
RemovableGraphParameter::CheckRemovableGraphFields(const RemovableGraphParameter& other,
                                                   bool reverse_edges_first) const {
    if (!CheckMaxDegree(other)) {
        return false;
    }
    CHECK_FIELD_EQ(*this, other, support_remove_);
    CHECK_FIELD_EQ(*this, other, remove_flag_bit_);
    return CheckGraphFlags(other, reverse_edges_first);
}

}  // namespace vsag
