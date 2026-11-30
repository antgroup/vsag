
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

#include "hgraph_parameter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>

#include "datacell/extra_info_datacell_parameter.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/graph_datacell_parameter.h"
#include "datacell/graph_interface_parameter.h"
#include "datacell/sparse_graph_datacell_parameter.h"
#include "datacell/sparse_vector_datacell_parameter.h"
#include "hgraph_mci_parameter_table.h"
#include "impl/logger/logger.h"
#include "impl/odescent/odescent_graph_parameter.h"
#include "inner_string_params.h"
#include "quantization/rabitq_quantization/rabitq_quantizer_parameter.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

namespace vsag {
namespace {
struct BuildFlag {
    const char* external_key;
    const char* key;
    bool HGraphParameter::* member;
    bool omit_false;
};

const BuildFlag kBuildFlags[] = {
    {HGRAPH_USE_ELP_OPTIMIZER,
     HGRAPH_USE_ELP_OPTIMIZER_KEY,
     &HGraphParameter::use_elp_optimizer,
     false},
    {HGRAPH_IGNORE_REORDER, HGRAPH_IGNORE_REORDER, &HGraphParameter::ignore_reorder, false},
    {HGRAPH_BUILD_BY_BASE_QUANTIZATION,
     HGRAPH_BUILD_BY_BASE_QUANTIZATION,
     &HGraphParameter::build_by_base,
     true},
    {HGRAPH_RABITQ_FUSED_DATACELL,
     HGRAPH_RABITQ_FUSED_DATACELL,
     &HGraphParameter::rabitq_fused_datacell,
     false},
};

void
WriteBuildFlags(const HGraphParameter& parameter, JsonType& json, bool write_defaults) {
    for (const auto& flag : kBuildFlags) {
        const bool value = parameter.*flag.member;
        if (write_defaults || !flag.omit_false || value) {
            json[flag.key].SetBool(value);
        }
    }
}
}  // namespace

bool
HGraphParameter::MapExternalBuildFlag(std::string_view key, const JsonType& value, JsonType& json) {
    for (const auto& flag : kBuildFlags) {
        if (key == flag.external_key) {
            json[flag.key].SetJson(value);
            return true;
        }
    }
    return false;
}

HGraphParameter::HGraphParameter(const JsonType& json) : HGraphParameter() {
    this->FromJson(json);
}

HGraphParameter::HGraphParameter() : name(INDEX_TYPE_HGRAPH) {
    alpha = 1.0F;
}

bool
HGraphParameter::MapExternalStoragePolicy(const std::string& key,
                                          const JsonType& value,
                                          JsonType& json) {
    if (key != HGRAPH_SUPPORT_FORCE_REMOVE && key != HGRAPH_DEDUPLICATE_STORAGE &&
        key != HGRAPH_DUPLICATE_DISTANCE_THRESHOLD && key != PARAMETER_USE_CONJUGATE_GRAPH) {
        return false;
    }
    json[key].SetJson(value);
    return true;
}

void
HGraphParameter::WriteExternalBuildDefaults(JsonType& json) {
    const HGraphParameter defaults;
    defaults.WriteResizeParameter(json);
    WriteBuildFlags(defaults, json, /*write_defaults=*/true);
    json[SUPPORT_DUPLICATE].SetBool(defaults.support_duplicate);
    json[HGRAPH_DEDUPLICATE_STORAGE].SetBool(defaults.deduplicate_storage);
    json[HGRAPH_SUPPORT_FORCE_REMOVE].SetBool(defaults.support_force_remove);
    defaults.WriteSourceId(json);
    json[EF_CONSTRUCTION_KEY].SetInt64(defaults.ef_construction);
}

void
HGraphParameter::FromJson(const JsonType& json) {
    InnerIndexParameter::FromJson(json);
    if (json.Contains(kMergeStrategyKey)) {
        CHECK_ARGUMENT(json[kMergeStrategyKey].IsString(), "merge_strategy must be a string");
        merge_strategy = json[kMergeStrategyKey].GetString();
    }
    static constexpr std::array<std::string_view, 2> merge_strategies{"odescent", "fgim"};
    CHECK_ARGUMENT(std::find(merge_strategies.begin(), merge_strategies.end(), merge_strategy) !=
                       merge_strategies.end(),
                   "merge_strategy must be odescent or fgim");
    if (json.Contains(kFgimRefinementIterationsKey)) {
        CHECK_ARGUMENT(json[kFgimRefinementIterationsKey].IsNumberUnsigned(),
                       "fgim_refinement_iterations must be a non-negative integer");
        fgim_refinement_iterations = json[kFgimRefinementIterationsKey].GetUint64();
    }

    ReadResizeParameter(json);

    for (const auto& flag : kBuildFlags) {
        if (json.Contains(flag.key)) {
            this->*flag.member = json[flag.key].GetBool();
        }
    }

    CHECK_ARGUMENT(json.Contains(BASE_CODES_KEY),
                   fmt::format("hgraph parameters must contains {}", BASE_CODES_KEY));
    const auto& base_codes_json = json[BASE_CODES_KEY];
    this->base_codes_param = CreateFlattenParam(base_codes_json);

    CHECK_ARGUMENT(json.Contains(GRAPH_KEY),
                   fmt::format("hgraph parameters must contains {}", GRAPH_KEY));
    const auto& graph_json = json[GRAPH_KEY];

    const auto graph_storage_type =
        ReadGraphStorageType(graph_json, GraphStorageStringValidation::Legacy);
    this->bottom_graph_param =
        GraphInterfaceParameter::GetGraphParameterByJson(graph_storage_type, graph_json);

    hierarchical_graph_param = std::make_shared<SparseGraphDatacellParameter>();
    hierarchical_graph_param->max_degree_ = this->bottom_graph_param->max_degree_ / 2;
    if (graph_storage_type == GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT) {
        auto graph_param =
            std::dynamic_pointer_cast<GraphDataCellParameter>(this->bottom_graph_param);
        if (graph_param != nullptr) {
            hierarchical_graph_param->remove_flag_bit_ = graph_param->remove_flag_bit_;
            hierarchical_graph_param->support_remove_ = graph_param->support_remove_;
            hierarchical_graph_param->use_reverse_edges_ = graph_param->use_reverse_edges_;
        } else {
            hierarchical_graph_param->support_remove_ = false;
        }
    } else {
        hierarchical_graph_param->support_remove_ = false;
    }

    ReadConstructionBudget(json);

    // FromJson replaces the whole sub-struct, so it must run before any field that lives on
    // AdaptivePruningParameter is parsed. alpha stays on HGraphParameter and is unaffected.
    adaptive_pruning.FromJson(json);
    ReadPruningAlpha(json);

    if (graph_json.Contains(GraphBuildTypeKey())) {
        graph_type = ReadGraphBuildType(graph_json);
        ValidateGraphBuildType(graph_type);
        if (UsesODescentBuildParameters(graph_type)) {
            odescent_param = std::make_shared<ODescentParameter>();
            odescent_param->FromJson(graph_json);
        }
        if (graph_type == GRAPH_TYPE_VALUE_PIPNN) {
            pipnn_param.FromJson(graph_json);
            pipnn_param.alpha = this->alpha;
            pipnn_param.Validate(this->bottom_graph_param->max_degree_);
        }
    }

    PiPNNGraphBuilderParameter::ValidateAdaptivePruningGraphType(graph_json, graph_type);

    if (json.Contains(SUPPORT_DUPLICATE)) {
        this->support_duplicate = json[SUPPORT_DUPLICATE].GetBool();
        if (this->bottom_graph_param != nullptr) {
            this->bottom_graph_param->support_duplicate_ = this->support_duplicate;
        }
    }
    if (json.Contains(HGRAPH_DEDUPLICATE_STORAGE)) {
        this->deduplicate_storage = json[HGRAPH_DEDUPLICATE_STORAGE].GetBool();
    }
    if (this->deduplicate_storage && not this->support_duplicate) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "deduplicate_storage requires support_duplicate to be true");
    }
    if (json.Contains(HGRAPH_DUPLICATE_DISTANCE_THRESHOLD)) {
        this->duplicate_distance_threshold = json[HGRAPH_DUPLICATE_DISTANCE_THRESHOLD].GetFloat();
    }
    if (json.Contains(HGRAPH_SUPPORT_FORCE_REMOVE)) {
        this->support_force_remove = json[HGRAPH_SUPPORT_FORCE_REMOVE].GetBool();
    }
    if (this->deduplicate_storage && this->support_force_remove) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            "deduplicate_storage does not support force remove because duplicate groups share "
            "physical vector slots");
    }
    ReadSourceId(json);
    if (json.Contains(PARAMETER_USE_CONJUGATE_GRAPH)) {
        this->use_conjugate_graph = json[PARAMETER_USE_CONJUGATE_GRAPH].GetBool();
    }
    // MCI opt-in: any MCI key present is enough, plus the legacy explicit use_mci flag.
    this->mci_parameters.enabled =
        HGraphMCIFieldsPresent(json) or
        (json.Contains(HGRAPH_USE_MCI) and json[HGRAPH_USE_MCI].GetBool());
    if (this->mci_parameters.enabled) {
        for (const auto& field : kHGraphMCIFields) {
            ReadHGraphMCIField(this->mci_parameters, json, field);
        }
        ValidateHGraphMCIParameters(this->mci_parameters);
    }
    if (this->mci_parameters.enabled and this->support_force_remove) {
        CHECK_ARGUMENT(not this->use_attribute_filter,
                       "MCI force remove does not support attribute storage remapping");
        CHECK_ARGUMENT(not this->support_duplicate,
                       "MCI force remove does not support duplicate groups");
        auto graph_param = std::dynamic_pointer_cast<GraphDataCellParameter>(bottom_graph_param);
        CHECK_ARGUMENT(graph_param != nullptr, "MCI force remove requires a flat graph");
        if (not graph_param->use_reverse_edges_ or
            not hierarchical_graph_param->use_reverse_edges_) {
            logger::warn("MCI force remove enables reverse edges for safe physical ID compaction");
        }
        graph_param->use_reverse_edges_ = true;
        hierarchical_graph_param->use_reverse_edges_ = true;
    }
    if (this->rabitq_fused_datacell) {
        CHECK_ARGUMENT(not this->mci_parameters.enabled,
                       "rabitq_fused_datacell does not support MCI");
        CHECK_ARGUMENT(not this->deduplicate_storage,
                       "rabitq_fused_datacell does not support deduplicate_storage");
        CHECK_ARGUMENT(not this->support_force_remove,
                       "rabitq_fused_datacell does not support force remove");
        CHECK_ARGUMENT(this->base_codes_param->name == RABITQ_SPLIT_DATA_CELL,
                       "rabitq_fused_datacell requires RaBitQ split codes");
        const auto rabitq_param = std::dynamic_pointer_cast<RaBitQuantizerParameter>(
            this->base_codes_param->quantizer_parameter);
        CHECK_ARGUMENT(rabitq_param != nullptr,
                       "rabitq_fused_datacell requires RaBitQ quantization");
        CHECK_ARGUMENT(rabitq_param->pca_dim_ == 0,
                       "rabitq_fused_datacell v1 does not support PCA; "
                       "rabitq_pca_dim must be omitted or set to 0");
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            rabitq_param->num_bits_per_dim_filter_ >= 1 and
                rabitq_param->num_bits_per_dim_filter_ <= 4 and
                rabitq_param->num_bits_per_dim_base_ > rabitq_param->num_bits_per_dim_filter_ and
                rabitq_param->num_bits_per_dim_base_ <= 8,
            "rabitq_fused_datacell requires split x+y with x in [1, 4], y >= 1, "
            "and x+y <= 8");
        const auto io_type = this->base_codes_param->io_parameter->GetTypeName();
        CHECK_ARGUMENT(
            io_type == IO_TYPE_VALUE_BLOCK_MEMORY_IO or io_type == IO_TYPE_VALUE_MEMORY_IO,
            "rabitq_fused_datacell only supports memory IO");
        const auto supplement_io = this->base_codes_param->supplement_io_parameter;
        const auto supplement_io_type =
            supplement_io == nullptr ? io_type : supplement_io->GetTypeName();
        CHECK_ARGUMENT(supplement_io_type == IO_TYPE_VALUE_BLOCK_MEMORY_IO or
                           supplement_io_type == IO_TYPE_VALUE_MEMORY_IO,
                       "rabitq_fused_datacell only supports in-memory supplement IO");
    }
}

JsonType
HGraphParameter::ToJson() const {
    JsonType json = InnerIndexParameter::ToJson();
    json[kMergeStrategyKey].SetString(merge_strategy);
    json[kFgimRefinementIterationsKey].SetUint64(fgim_refinement_iterations);
    json[TYPE_KEY].SetString(INDEX_TYPE_HGRAPH);

    WriteBuildFlags(*this, json, /*write_defaults=*/false);
    json[BASE_CODES_KEY].SetJson(this->base_codes_param->ToJson());
    auto graph_json = this->bottom_graph_param->ToJson();
    if (this->graph_type == GRAPH_TYPE_VALUE_PIPNN) {
        WriteGraphBuildType(graph_json, this->graph_type);
        graph_json.UpdateJson(this->pipnn_param.ToJson());
    }
    json[GRAPH_KEY].SetJson(graph_json);
    WriteConstructionBudget(json);
    WriteResizeParameter(json);
    WritePruningAlpha(json);
    json.UpdateJson(adaptive_pruning.ToJson());
    json[SUPPORT_DUPLICATE].SetBool(this->support_duplicate);
    json[HGRAPH_DEDUPLICATE_STORAGE].SetBool(this->deduplicate_storage);
    json[HGRAPH_DUPLICATE_DISTANCE_THRESHOLD].SetFloat(this->duplicate_distance_threshold);
    json[HGRAPH_SUPPORT_FORCE_REMOVE].SetBool(this->support_force_remove);
    WriteSourceId(json);
    json[PARAMETER_USE_CONJUGATE_GRAPH].SetBool(this->use_conjugate_graph);
    if (this->mci_parameters.enabled) {
        json[HGRAPH_USE_MCI].SetBool(true);
        for (const auto& field : kHGraphMCIFields) {
            WriteHGraphMCIField(this->mci_parameters, json, field);
        }
    }
    return json;
}

bool
HGraphParameter::CheckCompatibility(const ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(HGraphParameter, p, other);
    CHECK_FIELD_EQ(*this, *p, adaptive_pruning.enabled);
    if (adaptive_pruning.enabled) {
        CHECK_FIELD_NEAR(*this, *p, alpha, 1e-6F);
        CHECK_FIELD_NEAR(*this, *p, adaptive_pruning.adjust_step, 1e-6F);
        CHECK_FIELD_EQ(*this, *p, adaptive_pruning.apply_to_reverse);
        CHECK_FIELD_EQ(*this, *p, adaptive_pruning.apply_to_upper);
    }
    auto have_reorder = this->use_reorder && not this->ignore_reorder;
    auto have_reorder_other = p->use_reorder && not p->ignore_reorder;
    if (have_reorder != have_reorder_other) {
        logger::error(
            "HGraphParameter::CheckCompatibility: use_reorder and ignore_reorder must be the same");
        return false;
    }
    CHECK_SUB_PARAM(*this, *p, base_codes_param);
    if (have_reorder) {
        CHECK_FIELD_EQ(*this, *p, reorder_source);
        if (this->reorder_source != HGRAPH_REORDER_SOURCE_BASE) {
            if (not this->precise_codes_param ||
                not this->precise_codes_param->CheckCompatibility(p->precise_codes_param)) {
                logger::error(
                    "HGraphParameter::CheckCompatibility: precise_codes_param is not compatible");
                return false;
            }
        }
    }
    CHECK_SUB_PARAM(*this, *p, bottom_graph_param);
    CHECK_FIELD_EQ(*this, *p, use_attribute_filter);
    CHECK_FIELD_EQ(*this, *p, support_duplicate);
    CHECK_FIELD_EQ(*this, *p, deduplicate_storage);
    CHECK_FIELD_EQ(*this, *p, duplicate_distance_threshold);
    CHECK_FIELD_EQ(*this, *p, support_force_remove);
    CHECK_FIELD_EQ(*this, *p, rabitq_fused_datacell);
    CHECK_FIELD_EQ(*this, *p, pipnn_param.adaptive_pruning);
    if (this->pipnn_param.adaptive_pruning) {
        CHECK_FIELD_EQ(*this, *p, graph_type);
        CHECK_FIELD_EQ(*this, *p, alpha);
        CHECK_FIELD_EQ(*this, *p, pipnn_param.adaptive_pruning_adjust_step);
    }
    // A conjugate-enabled reader can load an older index without the optional graph and start
    // with an empty one. The reverse direction would discard serialized enhancement data.
    if (not this->use_conjugate_graph and p->use_conjugate_graph) {
        logger::error(
            "HGraphParameter::CheckCompatibility: serialized conjugate graph is not supported");
        return false;
    }
    if (not HGraphMCIParametersCompatible(this->mci_parameters, p->mci_parameters)) {
        return false;
    }
    return true;
}

HGraphSearchParameters
HGraphSearchParameters::FromJson(const std::string& json_string) {
    return FromParsedJson(JsonType::Parse(json_string));
}

namespace {

// Presence-guarded readers for optional search parameters.
//
// Every optional hgraph search parameter follows the same three steps: skip when the key is
// absent, reject a JSON value of the wrong type, then apply the field-specific range rule. These
// helpers own the first two steps so that the range rule is the only thing left at each call site.
// They return true when the key was present and `value` was written.
bool
read_optional_bool(const JsonType& json, const char* key, bool& value) {
    if (not json.Contains(key)) {
        return false;
    }
    CHECK_ARGUMENT(json[key].IsBool(), fmt::format("{} must be boolean", key));
    value = json[key].GetBool();
    return true;
}

// Unsigned budgets are range-checked here rather than at the call site: a JSON value that does not
// fit the field is a rejection, never a truncation.
bool
read_optional_uint32(const JsonType& json, const char* key, uint32_t& value) {
    if (not json.Contains(key)) {
        return false;
    }
    CHECK_ARGUMENT(json[key].IsNumberInteger(), fmt::format("{} must be integer", key));
    if (json[key].IsNumberUnsigned()) {
        CHECK_ARGUMENT(json[key].GetUint64() <= UINT32_MAX,
                       fmt::format("{} exceeds uint32 range", key));
        value = static_cast<uint32_t>(json[key].GetUint64());
    } else {
        const auto parsed = json[key].GetInt();
        const bool valid_budget = parsed >= 0 and static_cast<uint64_t>(parsed) <= UINT32_MAX;
        CHECK_ARGUMENT(valid_budget, fmt::format("{} exceeds uint32 range", key));
        value = static_cast<uint32_t>(parsed);
    }
    return true;
}

bool
read_optional_int64(const JsonType& json, const char* key, int64_t& value) {
    if (not json.Contains(key)) {
        return false;
    }
    CHECK_ARGUMENT(json[key].IsNumberInteger(), fmt::format("{} must be integer", key));
    if (json[key].IsNumberUnsigned()) {
        CHECK_ARGUMENT(
            json[key].GetUint64() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
            fmt::format("{} exceeds int64 range", key));
        value = json[key].GetInt();
    } else {
        value = json[key].GetInt();
    }
    return true;
}

bool
read_optional_float(const JsonType& json, const char* key, float& value) {
    if (not json.Contains(key)) {
        return false;
    }
    CHECK_ARGUMENT(json[key].IsNumber(), fmt::format("{} must be number", key));
    value = json[key].GetFloat();
    return true;
}

// The hybrid traversal costs are stored as double but the JSON layer exposes float only, so the
// value widens exactly once, here.
bool
read_optional_hybrid_cost(const JsonType& json, const char* key, const char* name, double& target) {
    if (not json.Contains(key)) {
        return false;
    }
    CHECK_ARGUMENT(json[key].IsNumber(), fmt::format("{} must be number", key));
    const auto value = json[key].GetFloat();
    CHECK_ARGUMENT(std::isfinite(value), fmt::format("hgraph {} must be finite", name));
    CHECK_ARGUMENT(value >= 0.0, fmt::format("hgraph {} must be non-negative", name));
    target = value;
    return true;
}

}  // namespace

HGraphSearchParameters
HGraphSearchParameters::FromParsedJson(const JsonType& params) {
    HGraphSearchParameters obj;

    // Validate structure before indexing: malformed requests remain recoverable.
    CHECK_ARGUMENT(params.IsObject(), "search parameters must be an object");
    CHECK_ARGUMENT(params.Contains(INDEX_TYPE_HGRAPH),
                   fmt::format("parameters must contains {}", INDEX_TYPE_HGRAPH));

    CHECK_ARGUMENT(params[INDEX_TYPE_HGRAPH].IsObject(), "hgraph parameters must be an object");
    obj.IndexSearchParameter::FromJson(params[INDEX_TYPE_HGRAPH]);

    obj.ReadEfSearch(params[INDEX_TYPE_HGRAPH], INDEX_TYPE_HGRAPH, EfSearchPolicy::RequiredInteger);

    // From here on every parameter is optional and goes through the same presence-guarded reader,
    // so the only per-key code left is the range rule that applies to that one field.
    const auto& hgraph = params[INDEX_TYPE_HGRAPH];
    RejectUnknownParameterKeys(
        hgraph,
        [](std::string_view key) {
            return IsTraversalSearchKey(key) || key == HGRAPH_USE_EXTRA_INFO_FILTER ||
                   key == HGRAPH_USE_MCI || key == HGRAPH_USE_HYBRID_TRAVERSAL ||
                   key == SEARCH_NO_LOCK_KEY || key == MCI_PACKED_FILTER_KEY ||
                   key == MCI_BATCH_DISTANCE_KEY || key == MCI_ACTIVATION_CAP_KEY ||
                   key == MCI_HOPS_LIMIT_KEY || key == MCI_EXPANSION_IDLE_WINDOW_KEY ||
                   key == HGRAPH_HYBRID_VOB || key == HGRAPH_HYBRID_FILTER_COST_RATIO ||
                   key == PARAMETER_USE_CONJUGATE_GRAPH_SEARCH ||
                   key == HGRAPH_MCI_SEED_COUNT_KEY || key == HGRAPH_MCI_SEED_RATIO ||
                   key == HGRAPH_MCI_SEED_COVERAGE || key == HGRAPH_MCI_SEED_MAX_COUNT ||
                   key == HGRAPH_MCI_HGRAPH_VALID_RATIO_THRESHOLD ||
                   key == HGRAPH_PARAMETER_BRUTE_FORCE_THRESHOLD ||
                   key == HGRAPH_PARAMETER_SKIP_RATIO || key == HGRAPH_PARAMETER_SKIP_STRATEGY;
        },
        "hgraph search");

    obj.ReadTraversalHopLimit(hgraph, true);
    read_optional_bool(hgraph, HGRAPH_USE_EXTRA_INFO_FILTER, obj.use_extra_info_filter);
    obj.ReadOneBitSearch(hgraph, true);
    read_optional_bool(hgraph, HGRAPH_USE_MCI, obj.use_mci);
    read_optional_bool(hgraph, HGRAPH_USE_HYBRID_TRAVERSAL, obj.use_hybrid_traversal);

    read_optional_bool(hgraph, SEARCH_NO_LOCK_KEY, obj.search_no_lock);
    read_optional_bool(hgraph, MCI_PACKED_FILTER_KEY, obj.mci_packed_filter);
    read_optional_bool(hgraph, MCI_BATCH_DISTANCE_KEY, obj.mci_batch_distance);
    read_optional_uint32(hgraph, MCI_ACTIVATION_CAP_KEY, obj.mci_activation_cap);
    read_optional_uint32(hgraph, MCI_HOPS_LIMIT_KEY, obj.mci_hops_limit);
    // Stored as uint64_t but deliberately limited to 32 bits: that is far more than any useful
    // window, and it keeps the accepted range identical to the other budget parameters.
    uint32_t expansion_idle_window = 0;
    if (read_optional_uint32(hgraph, MCI_EXPANSION_IDLE_WINDOW_KEY, expansion_idle_window)) {
        obj.mci_expansion_idle_window = expansion_idle_window;
    }
    if (obj.search_no_lock) {
        CHECK_ARGUMENT(obj.parallel_search_thread_count == 1,
                       "search_no_lock requires parallelism=1 (concurrent queries are supported)");
    }

    read_optional_hybrid_cost(hgraph, HGRAPH_HYBRID_VOB, HGRAPH_HYBRID_VOB, obj.hybrid_vob);
    read_optional_hybrid_cost(hgraph,
                              HGRAPH_HYBRID_FILTER_COST_RATIO,
                              HGRAPH_HYBRID_FILTER_COST_RATIO,
                              obj.hybrid_filter_cost_ratio);
    read_optional_bool(
        hgraph, PARAMETER_USE_CONJUGATE_GRAPH_SEARCH, obj.use_conjugate_graph_search);

    CHECK_ARGUMENT(not hgraph.Contains(HGRAPH_MCI_SEED_COUNT_KEY),
                   "hgraph mci_seed_count is not supported; use mci_seed_ratio");
    if (read_optional_float(hgraph, HGRAPH_MCI_SEED_RATIO, obj.mci_seed_ratio)) {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            std::isfinite(obj.mci_seed_ratio) and obj.mci_seed_ratio >= 0.0F,
            "hgraph mci_seed_ratio must be finite and non-negative");
    }
    if (read_optional_float(hgraph, HGRAPH_MCI_SEED_COVERAGE, obj.mci_seed_coverage)) {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            std::isfinite(obj.mci_seed_coverage) and obj.mci_seed_coverage >= 0.0F,
            "hgraph mci_seed_coverage must be finite and non-negative");
    }
    if (read_optional_int64(hgraph, HGRAPH_MCI_SEED_MAX_COUNT, obj.mci_seed_max_count)) {
        CHECK_ARGUMENT(obj.mci_seed_max_count >= 0,
                       "hgraph mci_seed_max_count must be non-negative");
    }
    if (read_optional_float(hgraph,
                            HGRAPH_MCI_HGRAPH_VALID_RATIO_THRESHOLD,
                            obj.mci_hgraph_valid_ratio_threshold)) {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            obj.mci_hgraph_valid_ratio_threshold >= 0.0F and
                obj.mci_hgraph_valid_ratio_threshold <= 1.0F,
            "hgraph mci hgraph_valid_ratio_threshold must be in range [0, 1]");
    }
    if (read_optional_float(
            hgraph, HGRAPH_PARAMETER_BRUTE_FORCE_THRESHOLD, obj.brute_force_threshold)) {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            0.0F <= obj.brute_force_threshold and obj.brute_force_threshold <= 1.0F,
            fmt::format("brute_force_threshold({}) must in range[0.0, 1.0]",
                        obj.brute_force_threshold));
    }
    obj.ReadRaBitQErrorRate(hgraph, true);
    if (read_optional_float(hgraph, HGRAPH_PARAMETER_SKIP_RATIO, obj.skip_ratio)) {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            0.0F <= obj.skip_ratio and obj.skip_ratio <= 1.0F,
            fmt::format("skip_ratio({}) must be in range [0.0, 1.0]", obj.skip_ratio));
    }
    if (hgraph.Contains(HGRAPH_PARAMETER_SKIP_STRATEGY)) {
        CHECK_ARGUMENT(
            hgraph[HGRAPH_PARAMETER_SKIP_STRATEGY].IsString(),
            fmt::format("parameters[{}] must be string type", HGRAPH_PARAMETER_SKIP_STRATEGY));
        obj.skip_strategy_type = parse_filter_search_skip_strategy_type(
            hgraph[HGRAPH_PARAMETER_SKIP_STRATEGY].GetString());
    }

    return obj;
}
}  // namespace vsag
