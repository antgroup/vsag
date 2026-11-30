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

#include <fmt/format.h>

#include <nlohmann/json.hpp>

#include "algorithm/graph_parameter_mapping.h"
#include "algorithm/quantizer_parameter_mapping.h"
#include "common.h"
#include "datacell/graph_datacell_parameter.h"
#include "hgraph.h"  // IWYU pragma: keep
#include "hgraph_mci_parameter_table.h"
#include "hgraph_parameter.h"
#include "impl/logger/logger.h"
#include "impl/odescent/odescent_graph_parameter.h"
#include "io/common/io_parameter.h"
#include "io/user_defined_io/user_defined_io_parameter.h"
#include "quantization/transform_quantization/transform_quantizer_parameter.h"

namespace vsag {

namespace {

bool
MapHGraphIOOption(const std::string& key, const JsonType& value, JsonType& parameters) {
    struct Route {
        const char* external_key;
        const char* section;
        const char* field;
    };
    static const Route routes[] = {
        {HGRAPH_PRECISE_USER_DEFINED_IO, PRECISE_CODES_KEY, IO_USER_DEFINED_IO_KEY},
        {HGRAPH_BASE_DIRECT_READ, BASE_CODES_KEY, IO_DIRECT_READ_KEY},
        {HGRAPH_BASE_CACHE_TOTAL_SIZE, BASE_CODES_KEY, READ_CACHE_TOTAL_CACHE_SIZE_KEY},
        {HGRAPH_PRECISE_DIRECT_READ, PRECISE_CODES_KEY, IO_DIRECT_READ_KEY},
        {HGRAPH_PRECISE_CACHE_TOTAL_SIZE, PRECISE_CODES_KEY, READ_CACHE_TOTAL_CACHE_SIZE_KEY},
        {HGRAPH_GRAPH_IO_TYPE, GRAPH_KEY, TYPE_KEY},
        {HGRAPH_GRAPH_FILE_PATH, GRAPH_KEY, IO_FILE_PATH_KEY},
        {HGRAPH_GRAPH_CACHE_TOTAL_SIZE, GRAPH_KEY, READ_CACHE_TOTAL_CACHE_SIZE_KEY},
        {RAW_VECTOR_IO_TYPE, RAW_VECTOR_KEY, TYPE_KEY},
        {RAW_VECTOR_FILE_PATH, RAW_VECTOR_KEY, IO_FILE_PATH_KEY},
        {HGRAPH_BASE_ENABLE_READ_CACHE, BASE_CODES_KEY, READ_CACHE_ENABLED_KEY},
        {HGRAPH_PRECISE_ENABLE_READ_CACHE, PRECISE_CODES_KEY, READ_CACHE_ENABLED_KEY},
        {HGRAPH_GRAPH_ENABLE_READ_CACHE, GRAPH_KEY, READ_CACHE_ENABLED_KEY},
        {HGRAPH_RAW_VECTOR_ENABLE_READ_CACHE, RAW_VECTOR_KEY, READ_CACHE_ENABLED_KEY},
        {HGRAPH_RAW_VECTOR_CACHE_TOTAL_SIZE, RAW_VECTOR_KEY, READ_CACHE_TOTAL_CACHE_SIZE_KEY},
    };
    for (const auto& route : routes) {
        if (key == route.external_key) {
            parameters[route.section][IO_PARAMS_KEY][route.field].SetJson(value);
            return true;
        }
    }
    return false;
}

JsonType
build_default_io_param(const std::string& io_type = IO_TYPE_VALUE_BLOCK_MEMORY_IO) {
    return IOParameter::CreateDefault(io_type)->ToJson();
}

JsonType
build_default_hgraph_inner_param(const JsonType& external_json) {
    const auto base_quantization_type =
        external_json.Contains(HGRAPH_BASE_QUANTIZATION_TYPE)
            ? external_json[HGRAPH_BASE_QUANTIZATION_TYPE].GetString()
            : std::string(QUANTIZATION_TYPE_VALUE_FP32);
    const auto precise_quantization_type =
        external_json.Contains(HGRAPH_PRECISE_QUANTIZATION_TYPE)
            ? external_json[HGRAPH_PRECISE_QUANTIZATION_TYPE].GetString()
            : std::string(QUANTIZATION_TYPE_VALUE_FP32);
    const auto base_io_type = external_json.Contains(HGRAPH_BASE_IO_TYPE)
                                  ? external_json[HGRAPH_BASE_IO_TYPE].GetString()
                                  : std::string(IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    const auto precise_io_type = external_json.Contains(HGRAPH_PRECISE_IO_TYPE)
                                     ? external_json[HGRAPH_PRECISE_IO_TYPE].GetString()
                                     : std::string(IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    const auto graph_io_type = external_json.Contains(HGRAPH_GRAPH_IO_TYPE)
                                   ? external_json[HGRAPH_GRAPH_IO_TYPE].GetString()
                                   : std::string(IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    const bool uses_user_defined_io = precise_io_type == IO_TYPE_VALUE_USER_DEFINED_IO;
    // Only require the name when user-defined IO is actually selected. A config that merely
    // pre-populates precise_user_defined_io without selecting the io type is ignored rather than
    // rejected, matching the JSON convention of tolerating unused keys.
    if (uses_user_defined_io) {
        CHECK_ARGUMENT(
            external_json.Contains(HGRAPH_PRECISE_USER_DEFINED_IO),
            "precise_user_defined_io is required when precise_io_type is user_defined_io");
        std::string storage_name;
        UserDefinedIOParameter::ReadStorageName(external_json[HGRAPH_PRECISE_USER_DEFINED_IO],
                                                storage_name,
                                                "precise_user_defined_io must be a string",
                                                "precise_user_defined_io must be non-empty");
        CHECK_ARGUMENT(external_json.Contains(HGRAPH_USE_REORDER) &&
                           external_json[HGRAPH_USE_REORDER].IsBool() &&
                           external_json[HGRAPH_USE_REORDER].GetBool(),
                       "user_defined_io requires use_reorder=true");
        // Current scope limits: user defined IO initially targets HGraph FP32 precise codes with
        // in-memory SQ8 base and graph storage. Relax these once the other datacell paths are
        // validated and covered by tests.
        CHECK_ARGUMENT(precise_quantization_type == QUANTIZATION_TYPE_VALUE_FP32,
                       "user_defined_io only supports precise fp32 codes");
        CHECK_ARGUMENT(base_quantization_type == QUANTIZATION_TYPE_VALUE_SQ8,
                       "user_defined_io requires base sq8 codes");
        CHECK_ARGUMENT(base_io_type == IO_TYPE_VALUE_BLOCK_MEMORY_IO &&
                           graph_io_type == IO_TYPE_VALUE_BLOCK_MEMORY_IO,
                       "user_defined_io requires in-memory base and graph storage");
    }
    const auto tq_chain = external_json.Contains(INDEX_TQ_CHAIN)
                              ? external_json[INDEX_TQ_CHAIN].GetString()
                              : std::string();
    JsonType json;
    json[TYPE_KEY].SetString(INDEX_TYPE_HGRAPH);
    InnerIndexParameter::WriteDefaultReorderOption(json);
    HGraphParameter::WriteExternalBuildDefaults(json);
    InnerIndexParameter::WriteDefaultAttributeFilterOption(json);

    JsonType graph;
    graph[IO_PARAMS_KEY].SetJson(build_default_io_param(graph_io_type));
    WriteGraphBuildType(graph, GRAPH_TYPE_VALUE_NSW);
    WriteGraphStorageType(graph);
    ODescentParameter::WriteIndexGraphDefaults(graph);
    GraphDataCellParameter::WriteDefaultCapacityAndRemoval(graph);
    GraphInterfaceParameter::WriteExternalGraphDefaults(graph, true);
    json[GRAPH_KEY].SetJson(graph);

    json[BASE_CODES_KEY].SetJson(
        BuildDefaultGraphFlattenConfig(base_quantization_type, base_io_type, tq_chain));
    json[PRECISE_CODES_KEY].SetJson(
        BuildDefaultGraphFlattenConfig(precise_quantization_type, precise_io_type));
    if (uses_user_defined_io) {
        json[PRECISE_CODES_KEY][IO_PARAMS_KEY][IO_USER_DEFINED_IO_KEY].SetJson(
            external_json[HGRAPH_PRECISE_USER_DEFINED_IO]);
    }
    json[RAW_VECTOR_KEY].SetJson(BuildDefaultGraphFlattenConfig(
        QUANTIZATION_TYPE_VALUE_FP32, IO_TYPE_VALUE_BLOCK_MEMORY_IO, "", true));
    InnerIndexParameter::WriteDefaultRawVectorOption(json);
    HGraphParameter{}.WriteLabelRemapType(json);
    InnerIndexParameter::WriteDefaultBuildThreads(json, /*count=*/100);

    JsonType extra_info;
    extra_info[IO_PARAMS_KEY].SetJson(build_default_io_param());
    json[EXTRA_INFO_KEY].SetJson(extra_info);
    JsonType attr;
    attr[ATTR_HAS_BUCKETS_KEY].SetBool(false);
    json[ATTR_PARAMS_KEY].SetJson(attr);

    return json;
}

}  // namespace

JsonType
HGraph::map_hgraph_param(const JsonType& hgraph_json) {
    CHECK_ARGUMENT(not hgraph_json.Contains(HGRAPH_MCI_KEY),
                   "nested hgraph mci parameters are not supported; use flat mci_* parameters");
    const auto base_quantization_type = hgraph_json.Contains(HGRAPH_BASE_QUANTIZATION_TYPE)
                                            ? hgraph_json[HGRAPH_BASE_QUANTIZATION_TYPE].GetString()
                                            : std::string(QUANTIZATION_TYPE_VALUE_FP32);
    if (base_quantization_type != QUANTIZATION_TYPE_VALUE_TQ) {
        CHECK_ARGUMENT(not hgraph_json.Contains(INDEX_TQ_CHAIN),
                       fmt::format("{} requires {}={}",
                                   INDEX_TQ_CHAIN,
                                   HGRAPH_BASE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_TQ));
        CHECK_ARGUMENT(not hgraph_json.Contains(INDEX_MRLE_DIM),
                       fmt::format("{} requires {}={}",
                                   INDEX_MRLE_DIM,
                                   HGRAPH_BASE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_TQ));
    }
    auto inner_json = build_default_hgraph_inner_param(hgraph_json);
    for (const auto& [key, ignored] : hgraph_json.GetInnerJson()->items()) {
        (void)ignored;
        auto value = hgraph_json[key];
        if (MapCommonGraphParameter(key, value, inner_json)) {
            continue;
        }
        if (HGraphParameter::MapExternalBuildFlag(key, value, inner_json)) {
            continue;
        } else if (auto graph = inner_json[GRAPH_KEY];
                   GraphInterfaceParameter::MapExternalReverseEdges(key, value, graph)) {
            continue;
        } else if (InnerIndexParameter::MapExternalBuildOption(
                       InnerIndexParameter::BuildOptionProfile::HGraph, key, value, inner_json)) {
            continue;
        } else if (MapHGraphIOOption(key, value, inner_json)) {
            continue;
        } else if (GraphBuildBudgetParameter::MapExternalPruningAlpha(key, value, inner_json)) {
            continue;
        } else if (auto graph = inner_json[GRAPH_KEY];
                   GraphDataCellParameter::MapExternalCapacity(key, value, graph)) {
            continue;
        } else if (IndexResizeParameter::MapExternalResizeOption(key, value, inner_json)) {
            continue;
        } else if (key == SQ4_UNIFORM_TRUNC_RATE) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][key].SetJson(value);
        } else if (MapRaBitQIndexOption(key, value, inner_json, RaBitQIndexConfig::HGraph)) {
            continue;
        } else if (auto graph = inner_json[GRAPH_KEY];
                   RemovableGraphParameter::MapExternalRemovalOption(key, value, graph)) {
            continue;
        } else if (HGraphParameter::MapExternalStoragePolicy(key, value, inner_json)) {
            continue;
        } else if (key == HGraphParameter::kMergeStrategyKey ||
                   key == HGraphParameter::kFgimRefinementIterationsKey || key == HGRAPH_USE_MCI ||
                   IsUserFacingHGraphMCIKey(key)) {
            // The MCI key set is defined once in kHGraphMCIFields; iterate it instead of listing
            // every key here so this branch cannot drift from HGraphParameter::FromJson.
            inner_json[key].SetJson(value);
        } else {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("invalid config param: {}", key));
        }
    }
    ApplyRaBitQSplitConfig(ParseRaBitQSplitConfig(hgraph_json), inner_json);
    return inner_json;
}

ParamPtr
HGraph::CheckAndMappingExternalParam(const JsonType& external_param,
                                     const IndexCommonParam& common_param) {
    auto inner_json = map_hgraph_param(external_param);
    if (common_param.data_type_ == DataTypes::DATA_TYPE_SPARSE) {
        inner_json[BASE_CODES_KEY][CODES_TYPE_KEY].SetString(SPARSE_CODES);
        inner_json[PRECISE_CODES_KEY][CODES_TYPE_KEY].SetString(SPARSE_CODES);
        inner_json[RAW_VECTOR_KEY][CODES_TYPE_KEY].SetString(SPARSE_CODES);
    }

    ValidateMRLEDim(external_param, common_param.dim_);
    if (RequiresRawVectorForMRLERaBitQSplit(inner_json)) {
        inner_json[STORE_RAW_VECTOR_KEY].SetBool(true);
    }

    auto hgraph_parameter = std::make_shared<HGraphParameter>();
    hgraph_parameter->data_type = common_param.data_type_;
    hgraph_parameter->FromJson(inner_json);
    if (hgraph_parameter->rabitq_fused_datacell) {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            common_param.metric_ == MetricType::METRIC_TYPE_L2SQR or
                common_param.metric_ == MetricType::METRIC_TYPE_IP,
            "rabitq_fused_datacell only supports L2 and inner product");
        const auto graph_param =
            std::dynamic_pointer_cast<GraphDataCellParameter>(hgraph_parameter->bottom_graph_param);
        CHECK_ARGUMENT(graph_param != nullptr, "rabitq_fused_datacell requires flat graph storage");
        const auto graph_io_type = graph_param->io_parameter_->GetTypeName();
        CHECK_ARGUMENT(graph_io_type == IO_TYPE_VALUE_BLOCK_MEMORY_IO or
                           graph_io_type == IO_TYPE_VALUE_MEMORY_IO,
                       "rabitq_fused_datacell only supports an in-memory graph");
    }
    uint64_t max_degree = hgraph_parameter->bottom_graph_param->max_degree_;

    auto max_degree_threshold = std::max<int64_t>(common_param.dim_, 128);
    CHECK_ARGUMENT(  // NOLINT
        (4 <= max_degree) and (max_degree <= max_degree_threshold),
        fmt::format("max_degree({}) must in range[4, {}]", max_degree, max_degree_threshold));

    auto construction_threshold = std::max<uint64_t>(1000UL, AMPLIFICATION_FACTOR * max_degree);
    CHECK_ARGUMENT((max_degree <= hgraph_parameter->ef_construction) and  // NOLINT
                       (hgraph_parameter->ef_construction <= construction_threshold),
                   fmt::format("ef_construction({}) must in range[$max_degree({}), {}]",
                               hgraph_parameter->ef_construction,
                               max_degree,
                               construction_threshold));

    // Warn only for explicit external settings, not internal ToJson/FromJson roundtrips.
    if (external_param.Contains(HGraphParameter::kFgimRefinementIterationsKey) &&
        hgraph_parameter->merge_strategy != "fgim") {
        logger::warn("fgim_refinement_iterations takes effect only with merge_strategy=fgim");
    }
    return hgraph_parameter;
}

}  // namespace vsag
