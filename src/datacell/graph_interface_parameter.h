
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

#include "parameter.h"
#include "utils/pointer_define.h"
namespace vsag {
DEFINE_POINTER2(GraphInterfaceParam, GraphInterfaceParameter);

enum class GraphStorageTypes {
    GRAPH_STORAGE_TYPE_VALUE_FLAT = 0,
    GRAPH_STORAGE_TYPE_VALUE_COMPRESSED = 1,
    GRAPH_STORAGE_TYPE_SPARSE = 2
};

// User-selectable storage is flat or compressed; sparse storage is selected internally.
enum class GraphStorageStringValidation { Legacy, RequireString };

bool
MapExternalGraphStorageType(std::string_view key, const JsonType& value, JsonType& parameters);

GraphStorageTypes
ReadGraphStorageType(const JsonType& graph_json, GraphStorageStringValidation validation);

inline constexpr auto kDefaultGraphStorageType = GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT;

void
WriteGraphStorageType(JsonType& graph_json,
                      GraphStorageTypes storage_type = kDefaultGraphStorageType);

bool
HasExplicitGraphStorageType(const JsonType& graph_json, GraphStorageTypes storage_type);

class GraphInterfaceParameter : public Parameter {
public:
    static constexpr int64_t kDefaultMaxDegree = 64;
    static constexpr bool kDefaultUseReverseEdges = false;
    static constexpr bool kDefaultSupportDuplicate = false;

    // The index mapper writes signed intermediate degree values and may omit reverse edges.
    static void
    WriteExternalGraphDefaults(JsonType& graph_json, bool include_degree_and_reverse_edges);

    static bool
    MapExternalGraphOption(const std::string& key, const JsonType& value, JsonType& parameters);

    static bool
    MapExternalReverseEdges(const std::string& key, const JsonType& value, JsonType& graph_json);

    static GraphInterfaceParamPtr
    GetGraphParameterByJson(GraphStorageTypes graph_type, const JsonType& json);

public:
    GraphStorageTypes graph_storage_type_{GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT};

    uint64_t max_degree_{kDefaultMaxDegree};

    bool use_reverse_edges_{kDefaultUseReverseEdges};
    bool support_duplicate_{kDefaultSupportDuplicate};

protected:
    void
    ReadGraphFields(const JsonType& json);

    void
    WriteGraphFields(JsonType& json) const;

    bool
    CheckGraphFields(const GraphInterfaceParameter& other, bool reverse_edges_first = true) const;

    bool
    CheckMaxDegree(const GraphInterfaceParameter& other) const;

    bool
    CheckGraphFlags(const GraphInterfaceParameter& other, bool reverse_edges_first) const;

    explicit GraphInterfaceParameter(GraphStorageTypes graph_type)
        : graph_storage_type_(graph_type) {};
};

// Only graph storage backends that track removed IDs use these settings.
class RemovableGraphParameter : public GraphInterfaceParameter {
public:
    bool support_remove_{false};
    uint32_t remove_flag_bit_{8};

    static bool
    MapExternalRemovalOption(const std::string& key, const JsonType& value, JsonType& graph_json);

protected:
    using GraphInterfaceParameter::GraphInterfaceParameter;

    void
    ReadRemovalFields(const JsonType& json);

    void
    WriteRemovalFields(JsonType& json) const;

    bool
    CheckRemovableGraphFields(const RemovableGraphParameter& other, bool reverse_edges_first) const;
};

}  // namespace vsag
