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
#include <optional>

#include "common.h"
#include "datacell/graph_datacell_parameter.h"
#include "hgraph.h"  // IWYU pragma: keep
#include "hgraph_mci_parameter_table.h"
#include "hgraph_parameter.h"
#include "impl/logger/logger.h"
#include "io/common/io_parameter.h"
#include "quantization/transform_quantization/transform_quantizer_parameter.h"

namespace vsag {

namespace {

// Expand once, before choosing the quantizers and IO. Snapshots and searches use
// exactly the same parameters as an explicitly configured fused index.
void
apply_ginger_preset(JsonType& config) {
    auto& options = *config.GetInnerJson();
    const auto require = [&options](const char* key, const nlohmann::json& value) {
        const auto [it, inserted] = options.emplace(key, value);
        CHECK_ARGUMENT(inserted or *it == value,
                       fmt::format("use_ginger requires {}={}", key, value.dump()));
    };
    require(HGRAPH_GRAPH_TYPE, GRAPH_TYPE_VALUE_PIPNN);
    require(HGRAPH_GRAPH_STORAGE_TYPE, GRAPH_STORAGE_TYPE_VALUE_FLAT);
    require(PIPNN_PARAMETER_CNG_REVERSE, true);
    require(HGRAPH_BASE_QUANTIZATION_TYPE, QUANTIZATION_TYPE_VALUE_RABITQ);
    require(HGRAPH_PRECISE_QUANTIZATION_TYPE, QUANTIZATION_TYPE_VALUE_RABITQ);
    require(RABITQ_BITS_PER_DIM_BASE, 4);
    require(RABITQ_BITS_PER_DIM_PRECISE, 4);
    require(HGRAPH_USE_REORDER, true);
    require(HGRAPH_RABITQ_FUSED_LAYOUT_KEY, "external_supplement");
    require(HGRAPH_BASE_SUPPLEMENT_IO_TYPE, IO_TYPE_VALUE_MEMORY_IO);
    require(STORE_RAW_VECTOR, false);
    require(PARAMETER_USE_CONJUGATE_GRAPH, false);
    require(HGRAPH_USE_REVERSE_EDGES, false);
    require("use_d2graph", false);

    // Keep workload-specific tuning independent of the storage layout.
    options.emplace(PIPNN_PARAMETER_FANOUT, nlohmann::json::array({10, 3}));
    options.emplace(HGRAPH_BUILD_THREAD_COUNT, 32);
    options.emplace(RABITQ_USE_FHT, true);
    options.emplace(HGRAPH_BASE_IO_TYPE, IO_TYPE_VALUE_MEMORY_IO);
    options.emplace(HGRAPH_GRAPH_IO_TYPE, IO_TYPE_VALUE_MEMORY_IO);
}

JsonType
build_default_io_param(const std::string& io_type = IO_TYPE_VALUE_BLOCK_MEMORY_IO) {
    return IOParameter::CreateDefault(io_type)->ToJson();
}

JsonType
build_default_flatten_param(const std::string& quantization_type,
                            const std::string& io_type,
                            const std::string& tq_chain = "",
                            bool hold_molds = false) {
    auto parameter = FlattenDataCellParameter::CreateDefault(
        quantization_type == QUANTIZATION_TYPE_VALUE_TQ ? QUANTIZATION_TYPE_VALUE_FP32
                                                        : quantization_type,
        io_type,
        hold_molds);
    if (quantization_type == QUANTIZATION_TYPE_VALUE_TQ) {
        parameter->quantizer_parameter = TransformQuantizerParameter::CreateDefault(tq_chain);
    }
    auto json = parameter->ToJson();
    json[QUANTIZATION_PARAMS_KEY].SetJson(
        ApplyHoldMoldsToQuantizer(json[QUANTIZATION_PARAMS_KEY], hold_molds));
    return json;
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
        CHECK_ARGUMENT(external_json[HGRAPH_PRECISE_USER_DEFINED_IO].IsString(),
                       "precise_user_defined_io must be a string");
        CHECK_ARGUMENT(not external_json[HGRAPH_PRECISE_USER_DEFINED_IO].GetString().empty(),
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
    json[USE_REORDER_KEY].SetBool(false);
    json[HGRAPH_USE_ELP_OPTIMIZER_KEY].SetBool(false);
    json[HGRAPH_IGNORE_REORDER_KEY].SetBool(false);
    json[HGRAPH_BUILD_BY_BASE_QUANTIZATION_KEY].SetBool(false);
    json[HGRAPH_RABITQ_FUSED_DATACELL_KEY].SetBool(false);
    json[RESIZE_INCREASE_COUNT_BIT].SetUint64(DEFAULT_RESIZE_INCREASE_COUNT_BIT);
    json[USE_ATTRIBUTE_FILTER_KEY].SetBool(false);

    JsonType graph;
    graph[IO_PARAMS_KEY].SetJson(build_default_io_param(graph_io_type));
    graph[HGRAPH_USE_REVERSE_EDGES_KEY].SetBool(false);
    graph[GRAPH_TYPE_KEY].SetString(GRAPH_TYPE_VALUE_NSW);
    graph[GRAPH_STORAGE_TYPE_KEY].SetString(GRAPH_STORAGE_TYPE_VALUE_FLAT);
    graph[ODESCENT_PARAMETER_BUILD_BLOCK_SIZE].SetInt(10000);
    graph[ODESCENT_PARAMETER_MIN_IN_DEGREE].SetInt(1);
    graph[ODESCENT_PARAMETER_ALPHA].SetFloat(1.2F);
    graph[ODESCENT_PARAMETER_GRAPH_ITER_TURN].SetInt(30);
    graph[ODESCENT_PARAMETER_NEIGHBOR_SAMPLE_RATE].SetFloat(0.2F);
    graph[GRAPH_PARAM_MAX_DEGREE_KEY].SetInt(64);
    graph[GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].SetInt(100);
    graph[GRAPH_SUPPORT_REMOVE].SetBool(false);
    graph[REMOVE_FLAG_BIT].SetInt(8);
    graph[SUPPORT_DUPLICATE].SetBool(false);
    json[GRAPH_KEY].SetJson(graph);

    json[BASE_CODES_KEY].SetJson(
        build_default_flatten_param(base_quantization_type, base_io_type, tq_chain));
    json[PRECISE_CODES_KEY].SetJson(
        build_default_flatten_param(precise_quantization_type, precise_io_type));
    if (uses_user_defined_io) {
        json[PRECISE_CODES_KEY][IO_PARAMS_KEY][IO_USER_DEFINED_IO_KEY].SetJson(
            external_json[HGRAPH_PRECISE_USER_DEFINED_IO]);
    }
    json[RAW_VECTOR_KEY].SetJson(build_default_flatten_param(
        QUANTIZATION_TYPE_VALUE_FP32, IO_TYPE_VALUE_BLOCK_MEMORY_IO, "", true));
    json[STORE_RAW_VECTOR_KEY].SetBool(false);
    json[LABEL_REMAP_TYPE_KEY].SetString(LABEL_REMAP_TYPE_VALUE_PG);
    json[BUILD_THREAD_COUNT_KEY].SetInt(100);

    JsonType extra_info;
    extra_info[IO_PARAMS_KEY].SetJson(build_default_io_param());
    json[EXTRA_INFO_KEY].SetJson(extra_info);
    JsonType attr;
    attr[ATTR_HAS_BUCKETS_KEY].SetBool(false);
    json[ATTR_PARAMS_KEY].SetJson(attr);

    json[SUPPORT_DUPLICATE].SetBool(false);
    json[DEDUPLICATE_STORAGE].SetBool(false);
    json[SUPPORT_FORCE_REMOVE].SetBool(false);
    json[HGRAPH_PERSIST_SOURCE_ID_KEY].SetBool(false);
    json[EF_CONSTRUCTION_KEY].SetInt(400);
    return json;
}

}  // namespace

JsonType
HGraph::map_hgraph_param(const JsonType& hgraph_json) {
    const auto enabled = [&hgraph_json](const char* key) {
        if (not hgraph_json.Contains(key)) {
            return false;
        }
        const auto value = hgraph_json[key];
        CHECK_ARGUMENT(value.IsBool(), fmt::format("{} must be a boolean", key));
        return value.GetBool();
    };
    // Ginger augments fused split only. Never change the layout of an ordinary index.
    const bool fused = enabled(HGRAPH_RABITQ_FUSED_DATACELL);
    const bool use_ginger = enabled("use_ginger") and fused;
    std::optional<JsonType> expanded;
    if (use_ginger) {
        apply_ginger_preset(expanded.emplace(hgraph_json));
    }
    const auto& options = expanded ? *expanded : hgraph_json;
    CHECK_ARGUMENT(not options.Contains(HGRAPH_MCI_KEY),
                   "nested hgraph mci parameters are not supported; use flat mci_* parameters");
    const auto base_quantization_type = options.Contains(HGRAPH_BASE_QUANTIZATION_TYPE)
                                            ? options[HGRAPH_BASE_QUANTIZATION_TYPE].GetString()
                                            : std::string(QUANTIZATION_TYPE_VALUE_FP32);
    if (base_quantization_type != QUANTIZATION_TYPE_VALUE_TQ) {
        CHECK_ARGUMENT(not options.Contains(INDEX_TQ_CHAIN),
                       fmt::format("{} requires {}={}",
                                   INDEX_TQ_CHAIN,
                                   HGRAPH_BASE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_TQ));
        CHECK_ARGUMENT(not options.Contains(INDEX_MRLE_DIM),
                       fmt::format("{} requires {}={}",
                                   INDEX_MRLE_DIM,
                                   HGRAPH_BASE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_TQ));
    }
    auto inner_json = build_default_hgraph_inner_param(options);
    for (const auto& [key, ignored] : options.GetInnerJson()->items()) {
        (void)ignored;
        if (key == "use_ginger") {
            // These fields describe the stored layout. Keep them out of the public key set.
            if (use_ginger) {
                inner_json[HGRAPH_RABITQ_FUSED_PCA_TYPE_KEY].SetString("ginger");
                inner_json[HGRAPH_RABITQ_FUSED_GRAPH_STORAGE_KEY].SetString("ginger_csr");
                inner_json[HGRAPH_RABITQ_FUSED_GRAPH_REORDER_KEY].SetBool(true);
            }
            continue;
        }
        auto value = options[key];
        if (key == HGRAPH_USE_REORDER) {
            inner_json[USE_REORDER_KEY].SetJson(value);
        } else if (key == HGRAPH_REORDER_SOURCE) {
            inner_json[REORDER_SOURCE_KEY].SetJson(value);
        } else if (key == HGRAPH_USE_ELP_OPTIMIZER) {
            inner_json[HGRAPH_USE_ELP_OPTIMIZER_KEY].SetJson(value);
        } else if (key == HGRAPH_USE_REVERSE_EDGES) {
            inner_json[GRAPH_KEY][HGRAPH_USE_REVERSE_EDGES_KEY].SetJson(value);
        } else if (key == HGRAPH_IGNORE_REORDER) {
            inner_json[HGRAPH_IGNORE_REORDER_KEY].SetJson(value);
        } else if (key == HGRAPH_BUILD_BY_BASE_QUANTIZATION) {
            inner_json[HGRAPH_BUILD_BY_BASE_QUANTIZATION_KEY].SetJson(value);
        } else if (key == HGRAPH_RABITQ_FUSED_DATACELL) {
            inner_json[HGRAPH_RABITQ_FUSED_DATACELL_KEY].SetJson(value);
        } else if (key == USE_ATTRIBUTE_FILTER) {
            inner_json[USE_ATTRIBUTE_FILTER_KEY].SetJson(value);
        } else if (key == HGRAPH_BASE_QUANTIZATION_TYPE) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == STORE_RAW_VECTOR) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY].SetJson(ApplyHoldMoldsToQuantizer(
                inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY], value.GetBool()));
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY].SetJson(
                ApplyHoldMoldsToQuantizer(inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY],
                                          value.GetBool()));
            inner_json[STORE_RAW_VECTOR_KEY].SetJson(value);
        } else if (key == HGRAPH_BASE_IO_TYPE) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == HGRAPH_BASE_SUPPLEMENT_IO_TYPE) {
            inner_json[BASE_CODES_KEY][SUPPLEMENT_IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == HGRAPH_BASE_SUPPLEMENT_FILE_PATH) {
            inner_json[BASE_CODES_KEY][SUPPLEMENT_IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == HGRAPH_PRECISE_IO_TYPE) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == HGRAPH_PRECISE_USER_DEFINED_IO) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][IO_USER_DEFINED_IO_KEY].SetJson(value);
        } else if (key == HGRAPH_BASE_FILE_PATH) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == HGRAPH_BASE_DIRECT_READ) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][IO_DIRECT_READ_KEY].SetJson(value);
        } else if (key == HGRAPH_BASE_CACHE_TOTAL_SIZE) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][READ_CACHE_TOTAL_CACHE_SIZE_KEY].SetJson(
                value);
        } else if (key == HGRAPH_PRECISE_FILE_PATH) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == HGRAPH_PRECISE_DIRECT_READ) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][IO_DIRECT_READ_KEY].SetJson(value);
        } else if (key == HGRAPH_PRECISE_CACHE_TOTAL_SIZE) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][READ_CACHE_TOTAL_CACHE_SIZE_KEY].SetJson(
                value);
        } else if (key == HGRAPH_PRECISE_QUANTIZATION_TYPE) {
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == HGRAPH_GRAPH_IO_TYPE) {
            inner_json[GRAPH_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == HGRAPH_GRAPH_FILE_PATH) {
            inner_json[GRAPH_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == HGRAPH_GRAPH_CACHE_TOTAL_SIZE) {
            inner_json[GRAPH_KEY][IO_PARAMS_KEY][READ_CACHE_TOTAL_CACHE_SIZE_KEY].SetJson(value);
        } else if (key == RAW_VECTOR_IO_TYPE) {
            inner_json[RAW_VECTOR_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == RAW_VECTOR_FILE_PATH) {
            inner_json[RAW_VECTOR_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == HGRAPH_GRAPH_MAX_DEGREE) {
            inner_json[GRAPH_KEY][GRAPH_PARAM_MAX_DEGREE_KEY].SetJson(value);
        } else if (key == HGRAPH_BUILD_EF_CONSTRUCTION) {
            inner_json[EF_CONSTRUCTION_KEY].SetJson(value);
        } else if (key == HGRAPH_BUILD_ALPHA) {
            inner_json[ALPHA_KEY].SetJson(value);
        } else if (key == HGRAPH_INIT_CAPACITY) {
            inner_json[GRAPH_KEY][GRAPH_PARAM_INIT_MAX_CAPACITY_KEY].SetJson(value);
        } else if (key == RESIZE_INCREASE_COUNT_BIT) {
            inner_json[RESIZE_INCREASE_COUNT_BIT].SetJson(value);
        } else if (key == HGRAPH_GRAPH_TYPE) {
            inner_json[GRAPH_KEY][GRAPH_TYPE_KEY].SetJson(value);
        } else if (key == HGRAPH_GRAPH_STORAGE_TYPE) {
            inner_json[GRAPH_KEY][GRAPH_STORAGE_TYPE_KEY].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_ALPHA) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_ALPHA].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_GRAPH_ITER_TURN) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_GRAPH_ITER_TURN].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_NEIGHBOR_SAMPLE_RATE) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_NEIGHBOR_SAMPLE_RATE].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_MIN_IN_DEGREE) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_MIN_IN_DEGREE].SetJson(value);
        } else if (key == ODESCENT_PARAMETER_BUILD_BLOCK_SIZE) {
            inner_json[GRAPH_KEY][ODESCENT_PARAMETER_BUILD_BLOCK_SIZE].SetJson(value);
        } else if (key == "d2_dim" or key == "use_d2graph" or key == "pipnn_incremental_add" or
                   key == "pipnn_add_use_codes" or key == PIPNN_PARAMETER_MAX_LEAF_SIZE or
                   key == PIPNN_PARAMETER_MIN_LEAF_SIZE or
                   key == PIPNN_PARAMETER_LEADER_SAMPLE_RATE or key == PIPNN_PARAMETER_FANOUT or
                   key == PIPNN_PARAMETER_LEAF_NEIGHBOR_COUNT or
                   key == PIPNN_PARAMETER_HASH_PLANE_COUNT or
                   key == PIPNN_PARAMETER_RESERVOIR_SIZE or key == PIPNN_PARAMETER_CNG_REVERSE or
                   key == PIPNN_PARAMETER_ADAPTIVE_PRUNING or
                   key == PIPNN_PARAMETER_ADAPTIVE_PRUNING_ADJUST_STEP or
                   key == PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE) {
            inner_json[GRAPH_KEY][key].SetJson(value);
        } else if (key == HGRAPH_BUILD_THREAD_COUNT) {
            inner_json[BUILD_THREAD_COUNT_KEY].SetJson(value);
        } else if (key == HGRAPH_TRAIN_SAMPLE_COUNT) {
            inner_json[TRAIN_SAMPLE_COUNT_KEY].SetJson(value);
        } else if (key == SQ4_UNIFORM_TRUNC_RATE) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [SQ4_UNIFORM_QUANTIZATION_TRUNC_RATE_KEY]
                          .SetJson(value);
        } else if (key == RABITQ_PCA_DIM) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][PCA_DIM_KEY].SetJson(value);
        } else if (key == INDEX_TQ_CHAIN) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TQ_CHAIN_KEY].SetJson(value);
        } else if (key == INDEX_MRLE_DIM) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][MRLE_DIM_KEY].SetJson(value);
        } else if (key == RABITQ_BITS_PER_DIM_QUERY) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_QUERY_KEY]
                          .SetJson(value);
        } else if (key == RABITQ_BITS_PER_DIM_BASE) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_BASE_KEY]
                          .SetJson(value);
        } else if (key == RABITQ_BITS_PER_DIM_PRECISE) {
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_BASE_KEY]
                          .SetJson(value);
        } else if (key == RABITQ_ERROR_RATE) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][RABITQ_QUANTIZATION_ERROR_RATE_KEY]
                .SetJson(value);
        } else if (key == HGRAPH_BASE_PQ_DIM) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][PRODUCT_QUANTIZATION_DIM_KEY]
                .SetJson(value);
        } else if (key == RABITQ_USE_FHT) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][USE_FHT_KEY].SetJson(value);
        } else if (key == FAST_ENCODE_RABITQ) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_KEY].SetJson(
                value);
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_KEY].SetJson(
                value);
        } else if (key == FAST_ENCODE_RABITQ_ROUNDS) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_ROUNDS_KEY]
                .SetJson(value);
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_ROUNDS_KEY]
                .SetJson(value);
        } else if (key == SAQ_AVG_BITS) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][SAQ_AVG_BITS_KEY].SetJson(value);
        } else if (key == SAQ_SEGMENT_COUNT) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][SAQ_SEGMENT_COUNT_KEY].SetJson(
                value);
        } else if (key == SAQ_RANDOM_ROTATION) {
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][SAQ_RANDOM_ROTATION_KEY].SetJson(
                value);
        } else if (key == HGRAPH_SUPPORT_REMOVE) {
            inner_json[GRAPH_KEY][GRAPH_SUPPORT_REMOVE].SetJson(value);
        } else if (key == HGRAPH_SUPPORT_FORCE_REMOVE) {
            inner_json[SUPPORT_FORCE_REMOVE].SetJson(value);
        } else if (key == HGRAPH_REMOVE_FLAG_BIT) {
            inner_json[GRAPH_KEY][REMOVE_FLAG_BIT].SetJson(value);
        } else if (key == HGRAPH_SUPPORT_DUPLICATE) {
            inner_json[SUPPORT_DUPLICATE].SetJson(value);
            inner_json[GRAPH_KEY][SUPPORT_DUPLICATE].SetJson(value);
        } else if (key == HGRAPH_DEDUPLICATE_STORAGE) {
            inner_json[DEDUPLICATE_STORAGE].SetJson(value);
        } else if (key == HGRAPH_DUPLICATE_DISTANCE_THRESHOLD) {
            inner_json[DUPLICATE_DISTANCE_THRESHOLD].SetJson(value);
        } else if (key == HGRAPH_PERSIST_SOURCE_ID) {
            inner_json[HGRAPH_PERSIST_SOURCE_ID_KEY].SetJson(value);
        } else if (key == PARAMETER_USE_CONJUGATE_GRAPH) {
            inner_json[PARAMETER_USE_CONJUGATE_GRAPH].SetJson(value);
        } else if (key == HGRAPH_LABEL_REMAP_TYPE) {
            inner_json[LABEL_REMAP_TYPE_KEY].SetJson(value);
        } else if (key == HGRAPH_RABITQ_FUSED_LAYOUT_KEY ||
                   key == HGRAPH_RABITQ_FUSED_TRAIN_TYPE_KEY || key == "merge_strategy" ||
                   key == "fgim_refinement_iterations" || key == HGRAPH_ADAPTIVE_PRUNING ||
                   key == "adaptive_pruning_adjust_step" ||
                   key == "adaptive_pruning_apply_to_reverse" ||
                   key == "adaptive_pruning_apply_to_upper" ||
                   key == "adaptive_pruning_fill_rejected" || key == "fill_rejected" ||
                   key == HGRAPH_USE_MCI || IsUserFacingHGraphMCIKey(key)) {
            // The MCI key set is defined once in kHGraphMCIFields; iterate it instead of listing
            // every key here so this branch cannot drift from HGraphParameter::FromJson.
            inner_json[key].SetJson(value);
        } else if (key == HGRAPH_BASE_ENABLE_READ_CACHE) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][READ_CACHE_ENABLED_KEY].SetJson(value);
        } else if (key == HGRAPH_PRECISE_ENABLE_READ_CACHE) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][READ_CACHE_ENABLED_KEY].SetJson(value);
        } else if (key == HGRAPH_GRAPH_ENABLE_READ_CACHE) {
            inner_json[GRAPH_KEY][IO_PARAMS_KEY][READ_CACHE_ENABLED_KEY].SetJson(value);
        } else if (key == HGRAPH_RAW_VECTOR_ENABLE_READ_CACHE) {
            inner_json[RAW_VECTOR_KEY][IO_PARAMS_KEY][READ_CACHE_ENABLED_KEY].SetJson(value);
        } else if (key == HGRAPH_RAW_VECTOR_CACHE_TOTAL_SIZE) {
            inner_json[RAW_VECTOR_KEY][IO_PARAMS_KEY][READ_CACHE_TOTAL_CACHE_SIZE_KEY].SetJson(
                value);
        } else {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("invalid config param: {}", key));
        }
    }
    ApplyRaBitQSplitConfig(ParseRaBitQSplitConfig(options), inner_json);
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
    if (hgraph_parameter->fused_graph_reorder) {
        CHECK_ARGUMENT(common_param.extra_info_size_ == 0,
                       "CSR reordering does not support extra information");
    }
    if (hgraph_parameter->UsesFusedPca()) {
        CHECK_ARGUMENT(common_param.metric_ == MetricType::METRIC_TYPE_L2SQR,
                       "use_ginger requires L2");
        CHECK_ARGUMENT(common_param.dim_ > 1, "use_ginger requires dim >= 2");
        // Split storage normalizes reorder_source to base. Reject conflicting user input.
        if (external_param.Contains(HGRAPH_REORDER_SOURCE)) {
            const auto& source = external_param[HGRAPH_REORDER_SOURCE];
            CHECK_ARGUMENT(source.IsString() and source.GetString() == HGRAPH_REORDER_SOURCE_BASE,
                           "fused PCA requires reorder_source=base");
        }
    }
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
    if (external_param.Contains("fgim_refinement_iterations") &&
        hgraph_parameter->merge_strategy != "fgim") {
        logger::warn("fgim_refinement_iterations takes effect only with merge_strategy=fgim");
    }
    return hgraph_parameter;
}

}  // namespace vsag
