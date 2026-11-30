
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

#include "pyramid_zparameters.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <unordered_set>
#include <utility>

#include "common.h"
#include "impl/logger/logger.h"
#include "io/memory_io/memory_io_parameter.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

// NOLINTBEGIN(readability-simplify-boolean-expr)

namespace vsag {
namespace {

constexpr const char* kHierarchyNameKey = "name";
const auto* const kHierarchyLevelsKey = NO_BUILD_LEVELS;
const auto* const kHierarchyMinSizeKey = INDEX_MIN_SIZE;
const auto* const kHierarchyRootTypeKey = PYRAMID_ROOT_GRAPH_TYPE;
const auto* const kHierarchyDegreeKey = GRAPH_PARAM_MAX_DEGREE_KEY;

void
validate_root_graph_type(const std::string& root_graph_type, const std::string& context) {
    CHECK_ARGUMENT(root_graph_type == PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER ||
                       root_graph_type == PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                   fmt::format("{} root_graph_type must be '{}' or '{}', got '{}'",
                               context,
                               PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER,
                               PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                               root_graph_type));
}

bool
has_multi_layer_root(const PyramidParameters& params) {
    if (not params.has_hierarchies) {
        return params.root_graph_type == PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER;
    }
    return std::any_of(
        params.hierarchies.begin(), params.hierarchies.end(), [](const auto& hierarchy) {
            return hierarchy.root_graph_type == PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER;
        });
}

void
validate_root_graph_config(const std::string& root_graph_type,
                           const std::vector<int32_t>& no_build_levels,
                           int64_t max_degree,
                           const std::string& context) {
    validate_root_graph_type(root_graph_type, context);
    CHECK_ARGUMENT(
        root_graph_type != PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER ||
            std::find(no_build_levels.begin(), no_build_levels.end(), 0) == no_build_levels.end(),
        fmt::format("{} multi-layer root graph requires level 0 to be built", context));
    CHECK_ARGUMENT(
        root_graph_type != PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER || max_degree > 1,
        fmt::format("{} multi-layer root graph requires max_degree greater than 1", context));
}

void
validate_root_graph_algorithm(const std::string& root_graph_type,
                              const std::string& graph_type,
                              const std::string& context) {
    CHECK_ARGUMENT(
        root_graph_type != PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER || graph_type != GRAPH_TYPE_ODESCENT,
        fmt::format("{} multi-layer root graph does not support odescent", context));
}

PyramidSearchParameters::HierarchyOp
parse_hierarchy_op(const std::string& op) {
    if (op == "union") {
        return PyramidSearchParameters::HierarchyOp::UNION;
    }
    if (op == "intersection") {
        return PyramidSearchParameters::HierarchyOp::INTERSECTION;
    }
    CHECK_ARGUMENT(false, fmt::format("unsupported pyramid hierarchy_op {}", op));
    return PyramidSearchParameters::HierarchyOp::SINGLE;
}

void
append_hierarchy_selector(PyramidSearchParameters& params,
                          std::unordered_set<std::string>& seen_names,
                          const std::string& hierarchy_name) {
    CHECK_ARGUMENT(not hierarchy_name.empty(), "pyramid hierarchy name must not be empty");
    CHECK_ARGUMENT(seen_names.insert(hierarchy_name).second,
                   fmt::format("duplicate hierarchy name {}", hierarchy_name));
    params.hierarchies.emplace_back(hierarchy_name);
}

}  // namespace

void
validate_pyramid_external_root_graph_config(const JsonType& external_param,
                                            const PyramidParameters& params) {
    const bool root_graph_type_is_explicit = external_param.Contains(kHierarchyRootTypeKey);
    const auto validate_explicit_root_graph_type = [](bool is_explicit,
                                                      const std::vector<int32_t>& no_build_levels,
                                                      const std::string& context) {
        CHECK_ARGUMENT(
            not is_explicit || std::find(no_build_levels.begin(), no_build_levels.end(), 0) ==
                                   no_build_levels.end(),
            fmt::format("{} root_graph_type cannot be specified when level 0 is not built",
                        context));
    };

    if (not params.has_hierarchies) {
        validate_explicit_root_graph_type(
            root_graph_type_is_explicit, params.no_build_levels, "Pyramid");
        return;
    }

    const auto& hierarchy_values = *external_param[PYRAMID_HIERARCHIES].GetInnerJson();
    for (uint64_t i = 0; i < params.hierarchies.size(); ++i) {
        JsonType hierarchy_json;
        *hierarchy_json.GetInnerJson() = hierarchy_values[i];
        const bool hierarchy_root_graph_type_is_explicit =
            root_graph_type_is_explicit ||
            (hierarchy_json.IsObject() && hierarchy_json.Contains(kHierarchyRootTypeKey));
        validate_explicit_root_graph_type(hierarchy_root_graph_type_is_explicit,
                                          params.hierarchies[i].no_build_levels,
                                          fmt::format("hierarchy {}", params.hierarchies[i].name));
    }
}

void
PyramidHierarchyBuildOptions::ReadNoBuildLevels(const JsonType& json, const std::string& error) {
    if (json.Contains(kHierarchyLevelsKey)) {
        const auto value = json[kHierarchyLevelsKey];
        CHECK_ARGUMENT(value.IsArray(), error);
        no_build_levels = value.GetVector();
        std::sort(no_build_levels.begin(), no_build_levels.end());
    }
}

void
PyramidHierarchyBuildOptions::ReadRootGraphType(const JsonType& json, const std::string& error) {
    if (json.Contains(kHierarchyRootTypeKey)) {
        const auto value = json[kHierarchyRootTypeKey];
        CHECK_ARGUMENT(value.IsString(), error);
        root_graph_type = value.GetString();
    }
}

void
PyramidHierarchyBuildOptions::ReadIndexMinSize(const JsonType& json,
                                               const std::string* hierarchy_name) {
    if (not json.Contains(kHierarchyMinSizeKey)) {
        return;
    }
    const auto value = json[kHierarchyMinSizeKey].GetInt();
    if (hierarchy_name != nullptr) {
        CHECK_ARGUMENT(
            value >= 0,
            fmt::format("hierarchy {} index_min_size must be non-negative", *hierarchy_name));
        CHECK_ARGUMENT(
            value <= std::numeric_limits<uint32_t>::max(),
            fmt::format("hierarchy {} index_min_size exceeds uint32_t", *hierarchy_name));
    }
    index_min_size = static_cast<uint32_t>(value);
}

void
PyramidHierarchyBuildOptions::WriteDefaultHierarchyOptions(JsonType& json) {
    const PyramidHierarchyBuildOptions options;
    options.WriteHierarchyOptions(json);
    options.WriteConstructionBudget(json);
    json[GRAPH_KEY][kHierarchyDegreeKey].SetInt(options.max_degree);
}

bool
PyramidHierarchyBuildOptions::MapExternalHierarchyOption(std::string_view key,
                                                         const JsonType& value,
                                                         JsonType& json) {
    const char* internal_key = nullptr;
    if (key == PYRAMID_NO_BUILD_LEVELS) {
        internal_key = kHierarchyLevelsKey;
    } else if (key == PYRAMID_INDEX_MIN_SIZE) {
        internal_key = kHierarchyMinSizeKey;
    } else if (key == kHierarchyRootTypeKey) {
        internal_key = kHierarchyRootTypeKey;
    }
    if (internal_key == nullptr) {
        return false;
    }
    json[internal_key].SetJson(value);
    return true;
}

void
PyramidHierarchyBuildOptions::WriteHierarchyOptions(JsonType& json) const {
    json[kHierarchyLevelsKey].SetVector(no_build_levels);
    json[kHierarchyMinSizeKey].SetInt(index_min_size);
    json[kHierarchyRootTypeKey].SetString(root_graph_type);
}

void
PyramidHierarchyParameters::FromJson(const JsonType& json) {
    if (json.IsString()) {
        name = json.GetString();
        CHECK_ARGUMENT(not name.empty(), "hierarchy name must not be empty");
        validate_root_graph_config(
            root_graph_type, no_build_levels, max_degree, fmt::format("hierarchy {}", name));
        return;
    }

    CHECK_ARGUMENT(json.IsObject(), "hierarchy definition must be a string or an object");
    CHECK_ARGUMENT(json.Contains(kHierarchyNameKey), "hierarchy must contain name");
    CHECK_ARGUMENT(json[kHierarchyNameKey].IsString(), "hierarchy name must be a string");
    name = json[kHierarchyNameKey].GetString();
    CHECK_ARGUMENT(not name.empty(), "hierarchy name must not be empty");
    RejectUnknownParameterKeys(json,
                               {kHierarchyNameKey,
                                kHierarchyLevelsKey,
                                kHierarchyDegreeKey,
                                EF_CONSTRUCTION_KEY,
                                PruningAlphaKey(),
                                kHierarchyMinSizeKey,
                                kHierarchyRootTypeKey},
                               "Pyramid hierarchy");

    ReadNoBuildLevels(json, fmt::format("hierarchy {} no_build_levels must be an array", name));
    if (json.Contains(kHierarchyDegreeKey)) {
        max_degree = json[kHierarchyDegreeKey].GetInt();
        CHECK_ARGUMENT(max_degree > 0,
                       fmt::format("hierarchy {} max_degree must be positive", name));
    }
    ReadConstructionBudget(json,
                           fmt::format("hierarchy {} ef_construction must be positive", name));
    if (ReadPruningAlpha(json)) {
        CHECK_ARGUMENT(alpha > 0.0F, fmt::format("hierarchy {} alpha must be positive", name));
    }
    ReadIndexMinSize(json, &name);
    ReadRootGraphType(json, fmt::format("hierarchy {} root_graph_type must be a string", name));
    for (auto level : no_build_levels) {
        CHECK_ARGUMENT(
            level >= 0,
            fmt::format("hierarchy {} no_build_levels values must be non-negative", name));
    }
    validate_root_graph_config(
        root_graph_type, no_build_levels, max_degree, fmt::format("hierarchy {}", name));
}

JsonType
PyramidHierarchyParameters::ToJson() const {
    JsonType json;
    json[kHierarchyNameKey].SetString(name);
    WriteHierarchyOptions(json);
    json[kHierarchyDegreeKey].SetInt(max_degree);
    WriteConstructionBudget(json);
    WritePruningAlpha(json);
    return json;
}

bool
PyramidHierarchyParameters::CheckCompatibility(const PyramidHierarchyParameters& other) const {
    if (name != other.name) {
        logger::error("PyramidHierarchyParameters::CheckCompatibility: names are not compatible");
        return false;
    }
    if (no_build_levels.size() != other.no_build_levels.size() ||
        not std::is_permutation(
            no_build_levels.begin(), no_build_levels.end(), other.no_build_levels.begin())) {
        logger::error(
            "PyramidHierarchyParameters::CheckCompatibility: no_build_levels are not compatible");
        return false;
    }
    if (max_degree != other.max_degree || ef_construction != other.ef_construction ||
        alpha != other.alpha || index_min_size != other.index_min_size ||
        root_graph_type != other.root_graph_type) {
        logger::error(
            "PyramidHierarchyParameters::CheckCompatibility: build params are not compatible");
        return false;
    }
    return true;
}

void
PyramidParameters::FromJson(const JsonType& json) {
    InnerIndexParameter::FromJson(json);
    // FromJson replaces the whole sub-struct; keep this ahead of any later field parsing on
    // AdaptivePruningParameter. Pyramid alpha is validated per hierarchy after construction.
    adaptive_pruning.FromJson(json);
    // init graph param
    const auto& graph_json = json[GRAPH_KEY];

    graph_param = GraphInterfaceParameter::GetGraphParameterByJson(
        GraphStorageTypes::GRAPH_STORAGE_TYPE_SPARSE, graph_json);
    this->root_graph_storage_type =
        ReadGraphStorageType(graph_json, GraphStorageStringValidation::RequireString);
    ReadPruningAlpha(graph_json, /*required=*/true);
    this->max_degree = graph_json[kHierarchyDegreeKey].GetInt();

    this->pipnn_param = PiPNNGraphBuilderParameter{};
    this->graph_type = ReadGraphBuildType(graph_json);
    PiPNNGraphBuilderParameter::ValidateAdaptivePruningGraphType(graph_json, this->graph_type);
    ValidateGraphBuildType(this->graph_type);
    if (UsesODescentBuildParameters(this->graph_type)) {
        this->odescent_param = std::make_shared<ODescentParameter>();
        this->odescent_param->FromJson(graph_json);
        if (this->graph_type == GRAPH_TYPE_VALUE_PIPNN) {
            this->pipnn_param.FromJson(graph_json);
            this->pipnn_param.alpha = this->alpha;
        }
    } else {
        ReadConstructionBudget(json);
    }

    this->base_codes_param = CreateFlattenParam(json[BASE_CODES_KEY]);
    const bool use_split_codes = this->base_codes_param->name == RABITQ_SPLIT_DATA_CELL;
    const bool parsed_precise_codes =
        this->use_reorder && this->reorder_source != HGRAPH_REORDER_SOURCE_BASE;
    this->reorder_source =
        use_split_codes ? HGRAPH_REORDER_SOURCE_BASE : HGRAPH_REORDER_SOURCE_PRECISE;

    ReadNoBuildLevels(json, "build_without_levels must be a list of integers");

    ReadUseReorder(json, /*required=*/true);
    if (this->use_reorder && not use_split_codes) {
        // Pyramid derives the reorder source from the code layout. The common parser may
        // have skipped precise codes if the incoming configuration specified base reorder.
        if (not parsed_precise_codes) {
            this->precise_codes_param = CreateFlattenParam(json[PRECISE_CODES_KEY]);
        }
    } else {
        this->precise_codes_param = nullptr;
    }

    ReadIndexMinSize(json);
    ReadRootGraphType(json, "root_graph_type must be a string");
    validate_root_graph_config(
        this->root_graph_type, this->no_build_levels, this->max_degree, "Pyramid");
    validate_root_graph_algorithm(this->root_graph_type, this->graph_type, "Pyramid");

    ReadSourceId(json);

    if (json.Contains(PYRAMID_STORE_PATHS_KEY)) {
        this->store_paths = json[PYRAMID_STORE_PATHS_KEY].GetBool();
    }

    if (json.Contains(SUPPORT_DUPLICATE)) {
        this->support_duplicate = json[SUPPORT_DUPLICATE].GetBool();
    }

    this->has_hierarchies = false;
    this->hierarchies.clear();
    if (json.Contains(PYRAMID_HIERARCHIES)) {
        const auto& hierarchies_json = json[PYRAMID_HIERARCHIES];
        CHECK_ARGUMENT(hierarchies_json.IsArray(), "hierarchies must be an array");
        CHECK_ARGUMENT(not hierarchies_json.GetInnerJson()->empty(),
                       "hierarchies must not be empty");
        this->has_hierarchies = true;

        std::unordered_set<std::string> seen_names;
        for (const auto& hierarchy_raw_json : *hierarchies_json.GetInnerJson()) {
            JsonType hierarchy_json;
            *hierarchy_json.GetInnerJson() = hierarchy_raw_json;

            PyramidHierarchyParameters hierarchy;
            static_cast<PyramidHierarchyBuildOptions&>(hierarchy) = *this;
            hierarchy.FromJson(hierarchy_json);
            validate_root_graph_algorithm(hierarchy.root_graph_type,
                                          this->graph_type,
                                          fmt::format("hierarchy {}", hierarchy.name));
            CHECK_ARGUMENT(seen_names.insert(hierarchy.name).second,
                           fmt::format("duplicate hierarchy name {}", hierarchy.name));
            this->hierarchies.emplace_back(std::move(hierarchy));
        }
    }
    if (this->graph_type == GRAPH_TYPE_VALUE_PIPNN) {
        this->pipnn_param.Validate(static_cast<uint64_t>(this->max_degree));
        for (const auto& hierarchy : this->hierarchies) {
            auto hierarchy_param = this->pipnn_param;
            hierarchy_param.alpha = hierarchy.alpha;
            hierarchy_param.Validate(static_cast<uint64_t>(hierarchy.max_degree));
        }
    }
}
JsonType
PyramidParameters::ToJson() const {
    JsonType json = InnerIndexParameter::ToJson();
    WriteHierarchyOptions(json);
    json.UpdateJson(adaptive_pruning.ToJson());
    json[BASE_CODES_KEY].SetJson(base_codes_param->ToJson());

    auto graph_json = graph_param->ToJson();
    WriteGraphStorageType(graph_json, this->root_graph_storage_type);
    WritePruningAlpha(graph_json);
    WriteGraphBuildType(graph_json, this->graph_type);
    if (UsesODescentBuildParameters(this->graph_type)) {
        graph_json.UpdateJson(odescent_param->ToJson());
        if (this->graph_type == GRAPH_TYPE_VALUE_PIPNN) {
            graph_json.UpdateJson(pipnn_param.ToJson());
        }
    } else {
        WriteConstructionBudget(json);
    }
    json[GRAPH_KEY].SetJson(graph_json);
    json[SUPPORT_DUPLICATE].SetBool(support_duplicate);
    WriteSourceId(json);
    json[PYRAMID_STORE_PATHS_KEY].SetBool(store_paths);
    if (this->has_hierarchies) {
        auto* hierarchies_json = json[PYRAMID_HIERARCHIES].GetInnerJson();
        *hierarchies_json = nlohmann::json::array();
        for (const auto& hierarchy : this->hierarchies) {
            auto hierarchy_json = hierarchy.ToJson();
            hierarchies_json->push_back(*hierarchy_json.GetInnerJson());
        }
    }
    return json;
}

bool
PyramidParameters::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(PyramidParameters, p, other);
    CHECK_FIELD_EQ(*this, *p, adaptive_pruning.enabled);
    if (adaptive_pruning.enabled) {
        CHECK_FIELD_NEAR(*this, *p, alpha, 1e-6F);
        CHECK_FIELD_NEAR(*this, *p, adaptive_pruning.adjust_step, 1e-6F);
        CHECK_FIELD_EQ(*this, *p, adaptive_pruning.apply_to_reverse);
        CHECK_FIELD_EQ(*this, *p, adaptive_pruning.apply_to_upper);
    }

    CHECK_SUB_PARAM(*this, *p, graph_param);
    CHECK_FIELD_EQ(*this, *p, pipnn_param.adaptive_pruning);
    if (pipnn_param.adaptive_pruning) {
        CHECK_FIELD_EQ(*this, *p, graph_type);
        CHECK_FIELD_EQ(*this, *p, alpha);
        CHECK_FIELD_EQ(*this, *p, pipnn_param.adaptive_pruning_adjust_step);
    }
    CHECK_SUB_PARAM(*this, *p, base_codes_param);
    if (this->has_hierarchies != p->has_hierarchies) {
        logger::error(
            "PyramidParameters::CheckCompatibility: hierarchies mode settings are not compatible");
        return false;
    }
    if (this->has_hierarchies) {
        if (this->hierarchies.size() != p->hierarchies.size()) {
            logger::error(
                "PyramidParameters::CheckCompatibility: hierarchy counts are not compatible");
            return false;
        }
        for (const auto& hierarchy : this->hierarchies) {
            bool found = false;
            for (const auto& other_hierarchy : p->hierarchies) {
                if (hierarchy.name != other_hierarchy.name) {
                    continue;
                }
                if (not hierarchy.CheckCompatibility(other_hierarchy)) {
                    logger::error(
                        "PyramidParameters::CheckCompatibility: hierarchies are not compatible");
                    return false;
                }
                found = true;
                break;
            }
            if (not found) {
                logger::error("PyramidParameters::CheckCompatibility: hierarchy {} is missing",
                              hierarchy.name);
                return false;
            }
        }
    }
    if (not this->has_hierarchies &&
        (no_build_levels.size() != p->no_build_levels.size() ||
         not std::is_permutation(
             no_build_levels.begin(), no_build_levels.end(), p->no_build_levels.begin()))) {
        logger::error("PyramidParameters::CheckCompatibility: no_build_levels are not compatible");
        return false;
    }
    CHECK_FIELD_EQ(*this, *p, use_reorder);
    CHECK_FIELD_EQ(*this, *p, reorder_source);
    if (this->use_reorder && this->reorder_source != HGRAPH_REORDER_SOURCE_BASE) {
        CHECK_SUB_PARAM(*this, *p, precise_codes_param);
    }
    CHECK_FIELD_EQ(*this, *p, store_raw_vector);
    if (this->store_raw_vector) {
        CHECK_SUB_PARAM(*this, *p, raw_vector_param);
    }
    CHECK_FIELD_EQ(*this, *p, index_min_size);
    CHECK_FIELD_EQ(*this, *p, root_graph_type);
    if (has_multi_layer_root(*this)) {
        CHECK_FIELD_EQ(*this, *p, root_graph_storage_type);
    }
    CHECK_FIELD_EQ(*this, *p, support_duplicate);
    CHECK_FIELD_EQ(*this, *p, store_paths);
    return true;
}

PyramidSearchParameters
PyramidSearchParameters::FromJson(const std::string& json_string) {
    return FromParsedJson(JsonType::Parse(json_string));
}

namespace {
struct PyramidSearchField {
    const char* key;
    void (*read)(const PyramidSearchField&, const JsonType&, PyramidSearchParameters&);

    void
    Read(const JsonType& json, PyramidSearchParameters& param) const {
        read(*this, json, param);
    }
};

const PyramidSearchField kSubindexEfSearch{
    PYRAMID_PARAMETER_SUBINDEX_EF_SEARCH,
    [](const PyramidSearchField& field, const JsonType& pyramid, PyramidSearchParameters& obj) {
        if (pyramid.Contains(field.key)) {
            obj.subindex_ef_search = pyramid[field.key].GetInt();
        }
    }};

const PyramidSearchField kHierarchySelection{
    PYRAMID_PARAMETER_HIERARCHIES,
    [](const PyramidSearchField& field, const JsonType& pyramid, PyramidSearchParameters& obj) {
        std::unordered_set<std::string> seen_names;
        if (pyramid.Contains(field.key)) {
            const auto& hierarchies_json = pyramid[field.key];
            CHECK_ARGUMENT(hierarchies_json.IsArray(), "pyramid hierarchies must be an array");
            CHECK_ARGUMENT(not hierarchies_json.GetInnerJson()->empty(),
                           "pyramid hierarchies must not be empty");

            for (const auto& hierarchy_raw_json : *hierarchies_json.GetInnerJson()) {
                JsonType hierarchy_json;
                *hierarchy_json.GetInnerJson() = hierarchy_raw_json;
                CHECK_ARGUMENT(hierarchy_json.IsString(),
                               "pyramid hierarchy name must be a string");
                append_hierarchy_selector(obj, seen_names, hierarchy_json.GetString());
            }
        }
    }};

const PyramidSearchField kHierarchyOperation{
    PYRAMID_PARAMETER_HIERARCHY_OP,
    [](const PyramidSearchField& field, const JsonType& pyramid, PyramidSearchParameters& obj) {
        if (pyramid.Contains(field.key)) {
            CHECK_ARGUMENT(obj.hierarchies.size() >= 2,
                           "pyramid hierarchy_op requires at least two hierarchies");
            CHECK_ARGUMENT(pyramid[field.key].IsString(), "pyramid hierarchy_op must be a string");
            obj.hierarchy_op = parse_hierarchy_op(pyramid[field.key].GetString());
        }
    }};
}  // namespace

PyramidSearchParameters
PyramidSearchParameters::FromParsedJson(const JsonType& params) {
    PyramidSearchParameters obj;

    // set obj.ef_search
    CHECK_ARGUMENT(params.Contains(INDEX_PYRAMID),
                   fmt::format("parameters must contains {}", INDEX_PYRAMID));
    const auto pyramid = params[INDEX_PYRAMID];
    RejectUnknownParameterKeys(
        pyramid,
        [](std::string_view key) {
            return IsTraversalSearchKey(key) || key == kSubindexEfSearch.key ||
                   key == kHierarchySelection.key || key == kHierarchyOperation.key;
        },
        INDEX_PYRAMID);
    obj.IndexSearchParameter::FromJson(pyramid);
    if (pyramid.Contains(SEARCH_PARAM_FACTOR)) {
        CHECK_ARGUMENT(std::isfinite(obj.topk_factor) && obj.topk_factor > 0.0F,
                       fmt::format("factor({}) must be finite and positive", obj.topk_factor));
    }

    obj.ReadEfSearch(pyramid, INDEX_PYRAMID, EfSearchPolicy::RequiredLegacy);
    kSubindexEfSearch.Read(pyramid, obj);
    obj.ReadTraversalHopLimit(pyramid, false);
    obj.has_rabitq_one_bit_search = obj.ReadOneBitSearch(pyramid, false);
    obj.ReadRaBitQErrorRate(pyramid, false);
    kHierarchySelection.Read(pyramid, obj);
    kHierarchyOperation.Read(pyramid, obj);
    CHECK_ARGUMENT(obj.hierarchies.size() <= 1 || obj.hierarchy_op != HierarchyOp::SINGLE,
                   "pyramid hierarchy_op is required for multiple hierarchies");
    return obj;
}

bool
PyramidSearchParameters::HasHierarchySelector() const {
    return not hierarchies.empty();
}
}  // namespace vsag

// NOLINTEND(readability-simplify-boolean-expr)
