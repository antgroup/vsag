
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
#include "quantization/rabitq_quantization/rabitq_quantizer_parameter.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

// NOLINTBEGIN(readability-simplify-boolean-expr)

namespace vsag {
namespace {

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

GraphStorageTypes
parse_root_graph_storage_type(const JsonType& graph_json) {
    if (not graph_json.Contains(GRAPH_STORAGE_TYPE_KEY)) {
        return GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT;
    }
    CHECK_ARGUMENT(graph_json[GRAPH_STORAGE_TYPE_KEY].IsString(),
                   "graph_storage_type must be a string");
    const auto storage_type = graph_json[GRAPH_STORAGE_TYPE_KEY].GetString();
    CHECK_ARGUMENT(storage_type == GRAPH_STORAGE_TYPE_VALUE_FLAT ||
                       storage_type == GRAPH_STORAGE_TYPE_VALUE_COMPRESSED,
                   fmt::format("invalid graph_storage_type: {}", storage_type));
    return storage_type == GRAPH_STORAGE_TYPE_VALUE_COMPRESSED
               ? GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED
               : GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT;
}

const char*
root_graph_storage_type_to_string(GraphStorageTypes storage_type) {
    if (storage_type == GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED) {
        return GRAPH_STORAGE_TYPE_VALUE_COMPRESSED;
    }
    return GRAPH_STORAGE_TYPE_VALUE_FLAT;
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
    const bool root_graph_type_is_explicit = external_param.Contains(PYRAMID_ROOT_GRAPH_TYPE);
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
            (hierarchy_json.IsObject() && hierarchy_json.Contains(PYRAMID_ROOT_GRAPH_TYPE));
        validate_explicit_root_graph_type(hierarchy_root_graph_type_is_explicit,
                                          params.hierarchies[i].no_build_levels,
                                          fmt::format("hierarchy {}", params.hierarchies[i].name));
    }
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
    CHECK_ARGUMENT(json.Contains("name"), "hierarchy must contain name");
    CHECK_ARGUMENT(json["name"].IsString(), "hierarchy name must be a string");
    name = json["name"].GetString();
    CHECK_ARGUMENT(not name.empty(), "hierarchy name must not be empty");

    if (json.Contains(NO_BUILD_LEVELS)) {
        const auto& no_build_levels_json = json[NO_BUILD_LEVELS];
        CHECK_ARGUMENT(no_build_levels_json.IsArray(),
                       fmt::format("hierarchy {} no_build_levels must be an array", name));
        no_build_levels = no_build_levels_json.GetVector();
        std::sort(no_build_levels.begin(), no_build_levels.end());
    }
    if (json.Contains(GRAPH_PARAM_MAX_DEGREE_KEY)) {
        max_degree = json[GRAPH_PARAM_MAX_DEGREE_KEY].GetInt();
        CHECK_ARGUMENT(max_degree > 0,
                       fmt::format("hierarchy {} max_degree must be positive", name));
    }
    if (json.Contains(EF_CONSTRUCTION_KEY)) {
        const auto ef_construction_value = json[EF_CONSTRUCTION_KEY].GetUint64();
        CHECK_ARGUMENT(ef_construction_value > 0,
                       fmt::format("hierarchy {} ef_construction must be positive", name));
        ef_construction = ef_construction_value;
    }
    if (json.Contains(ALPHA_KEY)) {
        alpha = json[ALPHA_KEY].GetFloat();
        CHECK_ARGUMENT(alpha > 0.0F, fmt::format("hierarchy {} alpha must be positive", name));
    }
    if (json.Contains(INDEX_MIN_SIZE)) {
        const auto index_min_size_value = json[INDEX_MIN_SIZE].GetInt();
        CHECK_ARGUMENT(index_min_size_value >= 0,
                       fmt::format("hierarchy {} index_min_size must be non-negative", name));
        CHECK_ARGUMENT(index_min_size_value <= std::numeric_limits<uint32_t>::max(),
                       fmt::format("hierarchy {} index_min_size exceeds uint32_t", name));
        index_min_size = static_cast<uint32_t>(index_min_size_value);
    }
    if (json.Contains(PYRAMID_ROOT_GRAPH_TYPE)) {
        CHECK_ARGUMENT(json[PYRAMID_ROOT_GRAPH_TYPE].IsString(),
                       fmt::format("hierarchy {} root_graph_type must be a string", name));
        root_graph_type = json[PYRAMID_ROOT_GRAPH_TYPE].GetString();
    }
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
    json["name"].SetString(name);
    json[NO_BUILD_LEVELS].SetVector(no_build_levels);
    json[GRAPH_PARAM_MAX_DEGREE_KEY].SetInt(max_degree);
    json[EF_CONSTRUCTION_KEY].SetUint64(ef_construction);
    json[ALPHA_KEY].SetFloat(alpha);
    json[INDEX_MIN_SIZE].SetInt(index_min_size);
    json[PYRAMID_ROOT_GRAPH_TYPE].SetString(root_graph_type);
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
    this->root_graph_storage_type = parse_root_graph_storage_type(graph_json);
    this->alpha = graph_json[ALPHA_KEY].GetFloat();
    this->max_degree = graph_json[GRAPH_PARAM_MAX_DEGREE_KEY].GetInt();

    this->pipnn_param = PiPNNGraphBuilderParameter{};
    this->graph_type = graph_json[GRAPH_TYPE_KEY].GetString();
    if (graph_json.Contains(PIPNN_PARAMETER_CNG_REVERSE)) {
        const auto enabled = graph_json[PIPNN_PARAMETER_CNG_REVERSE];
        CHECK_ARGUMENT(enabled.IsBool(), "pipnn_cng_reverse must be a boolean");
        if (enabled.GetBool()) {
            CHECK_ARGUMENT(this->graph_type == GRAPH_TYPE_VALUE_PIPNN,
                           "pipnn_cng_reverse requires graph_type=pipnn");
        }
    }
    if (graph_json.Contains(PIPNN_PARAMETER_ADAPTIVE_PRUNING) and
        graph_json[PIPNN_PARAMETER_ADAPTIVE_PRUNING].GetBool()) {
        CHECK_ARGUMENT(this->graph_type == GRAPH_TYPE_VALUE_PIPNN,
                       "pipnn_adaptive_pruning requires graph_type=pipnn");
    }
    if (graph_json.Contains(PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE)) {
        CHECK_ARGUMENT(graph_json[PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].IsString(),
                       "PiPNN pipnn_build_quantization_type must be a string");
        if (graph_json[PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].GetString() !=
            QUANTIZATION_TYPE_VALUE_FP32) {
            CHECK_ARGUMENT(this->graph_type == GRAPH_TYPE_VALUE_PIPNN,
                           "pipnn_build_quantization_type requires graph_type=pipnn");
        }
    }
    CHECK_ARGUMENT(this->graph_type == GRAPH_TYPE_VALUE_NSW or
                       this->graph_type == GRAPH_TYPE_VALUE_ODESCENT or
                       this->graph_type == GRAPH_TYPE_VALUE_PIPNN,
                   fmt::format("invalid graph_type: {}", this->graph_type));
    if (this->graph_type == GRAPH_TYPE_VALUE_ODESCENT or
        this->graph_type == GRAPH_TYPE_VALUE_PIPNN) {
        this->odescent_param = std::make_shared<ODescentParameter>();
        this->odescent_param->FromJson(graph_json);
        if (this->graph_type == GRAPH_TYPE_VALUE_PIPNN) {
            this->pipnn_param.FromJson(graph_json);
            this->pipnn_param.alpha = this->alpha;
        }
    } else if (json.Contains(EF_CONSTRUCTION_KEY)) {
        this->ef_construction = json[EF_CONSTRUCTION_KEY].GetUint64();
        CHECK_ARGUMENT(this->ef_construction > 0, "ef_construction must be positive");
    }

    this->base_codes_param = CreateFlattenParam(json[BASE_CODES_KEY]);
    const bool use_split_codes = this->base_codes_param->name == RABITQ_SPLIT_DATA_CELL;
    this->reorder_source =
        use_split_codes ? HGRAPH_REORDER_SOURCE_BASE : HGRAPH_REORDER_SOURCE_PRECISE;

    if (json.Contains(NO_BUILD_LEVELS)) {
        const auto& no_build_levels_json = json[NO_BUILD_LEVELS];
        CHECK_ARGUMENT(no_build_levels_json.IsArray(),
                       fmt::format("build_without_levels must be a list of integers"));
        this->no_build_levels = no_build_levels_json.GetVector();
        std::sort(this->no_build_levels.begin(), this->no_build_levels.end());
    }

    this->use_reorder = json[USE_REORDER_KEY].GetBool();
    if (this->use_reorder && not use_split_codes) {
        this->precise_codes_param = CreateFlattenParam(json[PRECISE_CODES_KEY]);
    } else {
        this->precise_codes_param = nullptr;
    }

    if (json.Contains(INDEX_MIN_SIZE)) {
        this->index_min_size = json[INDEX_MIN_SIZE].GetInt();
    }
    if (json.Contains(PYRAMID_ROOT_GRAPH_TYPE)) {
        CHECK_ARGUMENT(json[PYRAMID_ROOT_GRAPH_TYPE].IsString(),
                       "root_graph_type must be a string");
        this->root_graph_type = json[PYRAMID_ROOT_GRAPH_TYPE].GetString();
    }
    validate_root_graph_config(
        this->root_graph_type, this->no_build_levels, this->max_degree, "Pyramid");
    validate_root_graph_algorithm(this->root_graph_type, this->graph_type, "Pyramid");

    if (json.Contains(PYRAMID_PERSIST_SOURCE_ID_KEY)) {
        this->persist_source_id = json[PYRAMID_PERSIST_SOURCE_ID_KEY].GetBool();
    }

    if (json.Contains(PYRAMID_STORE_PATHS_KEY)) {
        this->store_paths = json[PYRAMID_STORE_PATHS_KEY].GetBool();
    }

    if (json.Contains(SUPPORT_DUPLICATE)) {
        this->support_duplicate = json[SUPPORT_DUPLICATE].GetBool();
    }

    const bool fused = json.Contains(HGRAPH_RABITQ_FUSED_DATACELL_KEY) &&
                       json[HGRAPH_RABITQ_FUSED_DATACELL_KEY].GetBool();
    const auto layout = json.Contains(HGRAPH_RABITQ_FUSED_LAYOUT_KEY)
                            ? json[HGRAPH_RABITQ_FUSED_LAYOUT_KEY].GetString()
                            : std::string{};
    CHECK_ARGUMENT(layout.empty() || layout == "external_supplement",
                   "unknown Pyramid fused layout");
    CHECK_ARGUMENT(fused || layout.empty(), "external_supplement requires rabitq_fused_datacell");
    this->fused_split = fused;
    this->fused_use_e_means = false;
    if (json.Contains(PYRAMID_RABITQ_FUSED_TRAIN_TYPE)) {
        CHECK_ARGUMENT(fused, "rabitq_fused_train_type requires rabitq_fused_datacell");
        const auto& option = json[PYRAMID_RABITQ_FUSED_TRAIN_TYPE];
        CHECK_ARGUMENT(option.IsString(), "rabitq_fused_train_type must be a string");
        const auto type = option.GetString();
        CHECK_ARGUMENT(type == "kmeans" || type == "e_means",
                       "rabitq_fused_train_type must be kmeans or e_means");
        this->fused_use_e_means = type == "e_means";
    }
    if (fused) {
        CHECK_ARGUMENT(use_split_codes && use_reorder,
                       "Pyramid fused split requires RaBitQ split and reorder");
        CHECK_ARGUMENT(root_graph_storage_type == GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT,
                       "Pyramid fused split requires flat root storage");
        const auto rq = std::dynamic_pointer_cast<RaBitQuantizerParameter>(
            base_codes_param->quantizer_parameter);
        CHECK_ARGUMENT(
            rq && rq->pca_dim_ == 0 && rq->num_bits_per_dim_filter_ >= 1 &&
                rq->num_bits_per_dim_filter_ <= 4 &&
                rq->num_bits_per_dim_filter_ < rq->num_bits_per_dim_base_ &&
                rq->num_bits_per_dim_base_ <= 8,
            "Pyramid fused split requires untransformed RaBitQ x+y with 1 <= x <= 4 and x+y <= 8");
        const auto io = base_codes_param->io_parameter->GetTypeName();
        CHECK_ARGUMENT(io == IO_TYPE_VALUE_MEMORY_IO || io == IO_TYPE_VALUE_BLOCK_MEMORY_IO,
                       "Pyramid fused split requires in-memory filter codes");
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
            hierarchy.no_build_levels = this->no_build_levels;
            hierarchy.max_degree = this->max_degree;
            hierarchy.ef_construction = this->ef_construction;
            hierarchy.alpha = this->alpha;
            hierarchy.index_min_size = this->index_min_size;
            hierarchy.root_graph_type = this->root_graph_type;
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
    json[NO_BUILD_LEVELS].SetVector(no_build_levels);
    json.UpdateJson(adaptive_pruning.ToJson());
    json[BASE_CODES_KEY].SetJson(base_codes_param->ToJson());

    auto graph_json = graph_param->ToJson();
    graph_json[GRAPH_STORAGE_TYPE_KEY].SetString(
        root_graph_storage_type_to_string(this->root_graph_storage_type));
    graph_json[ALPHA_KEY].SetFloat(this->alpha);
    graph_json[GRAPH_TYPE_KEY].SetString(this->graph_type);
    if (this->graph_type == GRAPH_TYPE_VALUE_ODESCENT or
        this->graph_type == GRAPH_TYPE_VALUE_PIPNN) {
        graph_json.UpdateJson(odescent_param->ToJson());
        if (this->graph_type == GRAPH_TYPE_VALUE_PIPNN) {
            graph_json.UpdateJson(pipnn_param.ToJson());
        }
    } else {
        json[EF_CONSTRUCTION_KEY].SetUint64(this->ef_construction);
    }
    json[GRAPH_KEY].SetJson(graph_json);
    json[USE_REORDER_KEY].SetBool(this->use_reorder);
    json[INDEX_MIN_SIZE].SetInt(index_min_size);
    json[PYRAMID_ROOT_GRAPH_TYPE].SetString(root_graph_type);
    if (fused_split) {
        json[HGRAPH_RABITQ_FUSED_DATACELL_KEY].SetBool(true);
        json[HGRAPH_RABITQ_FUSED_LAYOUT_KEY].SetString("external_supplement");
        if (fused_use_e_means) {
            json[PYRAMID_RABITQ_FUSED_TRAIN_TYPE].SetString("e_means");
        }
    }
    json[SUPPORT_DUPLICATE].SetBool(support_duplicate);
    json[PYRAMID_PERSIST_SOURCE_ID_KEY].SetBool(persist_source_id);
    json[PYRAMID_STORE_PATHS_KEY].SetBool(store_paths);
    if (this->use_reorder && this->reorder_source != HGRAPH_REORDER_SOURCE_BASE) {
        json[PRECISE_CODES_KEY].SetJson(precise_codes_param->ToJson());
    }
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
    if (!pipnn_param.CanLoadIncremental(p->pipnn_param)) {
        return false;
    }
    CHECK_FIELD_EQ(*this, *p, pipnn_param.cng_reverse);
    CHECK_FIELD_EQ(*this, *p, pipnn_param.adaptive_pruning);
    if (pipnn_param.adaptive_pruning) {
        CHECK_FIELD_EQ(*this, *p, graph_type);
        CHECK_FIELD_EQ(*this, *p, alpha);
        CHECK_FIELD_EQ(*this, *p, pipnn_param.adaptive_pruning_adjust_step);
    }
    CHECK_FIELD_EQ(*this, *p, fused_split);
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
    JsonType params = JsonType::Parse(json_string);

    PyramidSearchParameters obj;

    // set obj.ef_search
    CHECK_ARGUMENT(params.Contains(INDEX_PYRAMID),
                   fmt::format("parameters must contains {}", INDEX_PYRAMID));
    obj.IndexSearchParameter::FromJson(params[INDEX_PYRAMID]);
    if (params[INDEX_PYRAMID].Contains(SEARCH_PARAM_FACTOR)) {
        CHECK_ARGUMENT(std::isfinite(obj.topk_factor) && obj.topk_factor > 0.0F,
                       fmt::format("factor({}) must be finite and positive", obj.topk_factor));
    }

    CHECK_ARGUMENT(
        params[INDEX_PYRAMID].Contains(PYRAMID_PARAMETER_EF_SEARCH),
        fmt::format("parameters[{}] must contains {}", INDEX_PYRAMID, PYRAMID_PARAMETER_EF_SEARCH));
    obj.ef_search = params[INDEX_PYRAMID][PYRAMID_PARAMETER_EF_SEARCH].GetInt();
    if (params[INDEX_PYRAMID].Contains(PYRAMID_PARAMETER_SUBINDEX_EF_SEARCH)) {
        obj.subindex_ef_search =
            params[INDEX_PYRAMID][PYRAMID_PARAMETER_SUBINDEX_EF_SEARCH].GetInt();
    }
    if (params[INDEX_PYRAMID].Contains(PYRAMID_PARAMETER_HOPS_LIMIT)) {
        const auto hops_limit = params[INDEX_PYRAMID][PYRAMID_PARAMETER_HOPS_LIMIT].GetInt();
        CHECK_ARGUMENT(hops_limit >= 0 && static_cast<uint64_t>(hops_limit) <=
                                              std::numeric_limits<uint32_t>::max(),
                       fmt::format("hops_limit({}) must be in range[0, {}]",
                                   hops_limit,
                                   std::numeric_limits<uint32_t>::max()));
        obj.hops_limit = static_cast<uint32_t>(hops_limit);
    }
    if (params[INDEX_PYRAMID].Contains(PYRAMID_PARAMETER_RABITQ_ONE_BIT_SEARCH)) {
        obj.has_rabitq_one_bit_search = true;
        obj.rabitq_one_bit_search =
            params[INDEX_PYRAMID][PYRAMID_PARAMETER_RABITQ_ONE_BIT_SEARCH].GetBool();
    }
    if (params[INDEX_PYRAMID].Contains(RABITQ_ERROR_RATE)) {
        obj.rabitq_error_rate = params[INDEX_PYRAMID][RABITQ_ERROR_RATE].GetFloat();
        CHECK_ARGUMENT(std::isfinite(obj.rabitq_error_rate),
                       fmt::format("rabitq_error_rate must be finite and positive, got {}",
                                   obj.rabitq_error_rate));
        CHECK_ARGUMENT(obj.rabitq_error_rate > 0.0F,
                       fmt::format("rabitq_error_rate must be finite and positive, got {}",
                                   obj.rabitq_error_rate));
    }
    std::unordered_set<std::string> seen_names;
    if (params[INDEX_PYRAMID].Contains(PYRAMID_PARAMETER_HIERARCHIES)) {
        const auto& hierarchies_json = params[INDEX_PYRAMID][PYRAMID_PARAMETER_HIERARCHIES];
        CHECK_ARGUMENT(hierarchies_json.IsArray(), "pyramid hierarchies must be an array");
        CHECK_ARGUMENT(not hierarchies_json.GetInnerJson()->empty(),
                       "pyramid hierarchies must not be empty");

        for (const auto& hierarchy_raw_json : *hierarchies_json.GetInnerJson()) {
            JsonType hierarchy_json;
            *hierarchy_json.GetInnerJson() = hierarchy_raw_json;
            CHECK_ARGUMENT(hierarchy_json.IsString(), "pyramid hierarchy name must be a string");
            append_hierarchy_selector(obj, seen_names, hierarchy_json.GetString());
        }
    }
    if (params[INDEX_PYRAMID].Contains(PYRAMID_PARAMETER_HIERARCHY_OP)) {
        CHECK_ARGUMENT(obj.hierarchies.size() >= 2,
                       "pyramid hierarchy_op requires at least two hierarchies");
        CHECK_ARGUMENT(params[INDEX_PYRAMID][PYRAMID_PARAMETER_HIERARCHY_OP].IsString(),
                       "pyramid hierarchy_op must be a string");
        obj.hierarchy_op =
            parse_hierarchy_op(params[INDEX_PYRAMID][PYRAMID_PARAMETER_HIERARCHY_OP].GetString());
    }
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
