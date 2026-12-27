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

#include "simq_parameter.h"

#include <fmt/format.h>

#include "inner_string_params.h"
#include "utils/param_compat_macros.h"
#include "vsag/constants.h"

namespace vsag {

static constexpr const char* SIMQ_INIT_CLUSTER_RATIO = "init_cluster_ratio";
static constexpr const char* SIMQ_MAX_CLUSTER_SIZE = "max_cluster_size";
static constexpr const char* SIMQ_SPLIT_START_IDX = "split_start_idx";
static constexpr const char* SIMQ_RANDOM_SEED = "random_seed";
static constexpr const char* SIMQ_COARSE_K = "coarse_k";
static constexpr const char* SIMQ_RERANK_K = "rerank_k";
static constexpr const char* SIMQ_SPLIT_DELAY_SECONDS = "split_delay_seconds";
static constexpr const char* SIMQ_QUANTIZATION_TYPE = "quantization_type";
static constexpr const char* SIMQ_ENABLE_BUILD_CENTROID_UPDATES = "enable_build_centroid_updates";
static constexpr const char* SIMQ_SUPPORT_DUPLICATE = "support_duplicate";
static constexpr const char* SIMQ_DEDUPLICATE_STORAGE = "deduplicate_storage";

void
SIMQParameter::FromJson(const JsonType& json) {
    InnerIndexParameter::FromJson(json);

    if (json.Contains(SIMQ_INIT_CLUSTER_RATIO)) {
        init_cluster_ratio = json[SIMQ_INIT_CLUSTER_RATIO].GetFloat();
    }
    if (json.Contains(SIMQ_MAX_CLUSTER_SIZE)) {
        max_cluster_size = json[SIMQ_MAX_CLUSTER_SIZE].GetInt();
    }
    if (json.Contains(SIMQ_SPLIT_START_IDX)) {
        split_start_idx = json[SIMQ_SPLIT_START_IDX].GetInt();
    }
    if (json.Contains(SIMQ_RANDOM_SEED)) {
        random_seed = json[SIMQ_RANDOM_SEED].GetInt();
    }
    if (json.Contains(SIMQ_COARSE_K)) {
        coarse_k = json[SIMQ_COARSE_K].GetInt();
    }
    if (json.Contains(SIMQ_RERANK_K)) {
        rerank_k = json[SIMQ_RERANK_K].GetInt();
    }
    if (json.Contains(SIMQ_SPLIT_DELAY_SECONDS)) {
        split_delay_seconds = json[SIMQ_SPLIT_DELAY_SECONDS].GetFloat();
    }
    if (json.Contains(SIMQ_QUANTIZATION_TYPE)) {
        quantization_type = json[SIMQ_QUANTIZATION_TYPE].GetString();
    }
    if (json.Contains("rerank_quantization_type")) {
        rerank_quantization_type = json["rerank_quantization_type"].GetString();
    }
    const bool has_split_bits = json.Contains(RABITQ_BITS_PER_DIM_BASE) or
                                json.Contains(RABITQ_BITS_PER_DIM_PRECISE) or
                                json.Contains(RABITQ_BITS_PER_DIM_QUERY);
    rabitq_split = {};
    if (rerank_quantization_type == "rabitq_split_3_5") {
        // Old version-3 indexes store only the legacy mode name in the footer.
        CHECK_ARGUMENT(not has_split_bits, "legacy SIMQ split mode uses fixed 3+5 bits");
        rabitq_split = {true, 3, 5};
    } else if (rerank_quantization_type == "rabitq_split") {
        rabitq_split = ParseRaBitQSplitBits(json);
    } else {
        CHECK_ARGUMENT(rerank_quantization_type == "fp32", "invalid SIMQ rerank_quantization_type");
        CHECK_ARGUMENT(not has_split_bits, "SIMQ split bits require rabitq_split rerank mode");
    }
    const bool valid_coarse_quantization = not rabitq_split.enabled or quantization_type == "fp32";
    CHECK_ARGUMENT(valid_coarse_quantization, "SIMQ split requires fp32 coarse quantization");
    enable_build_centroid_updates = json.Contains(SIMQ_ENABLE_BUILD_CENTROID_UPDATES) and
                                    json[SIMQ_ENABLE_BUILD_CENTROID_UPDATES].GetBool();
    if (json.Contains(SIMQ_SUPPORT_DUPLICATE)) {
        support_duplicate = json[SIMQ_SUPPORT_DUPLICATE].GetBool();
    }
    if (json.Contains(SIMQ_DEDUPLICATE_STORAGE)) {
        deduplicate_storage = json[SIMQ_DEDUPLICATE_STORAGE].GetBool();
    }

    // NOLINTNEXTLINE(readability-simplify-boolean-expr)
    CHECK_ARGUMENT(not deduplicate_storage or support_duplicate,
                   "simq: deduplicate_storage requires support_duplicate=true");

    bool valid_init_cluster_ratio = init_cluster_ratio > 0.0F and init_cluster_ratio <= 1.0F;
    CHECK_ARGUMENT(valid_init_cluster_ratio, "simq: init_cluster_ratio must be in (0, 1]");
    CHECK_ARGUMENT(max_cluster_size > 1, "simq: max_cluster_size must be > 1");
    bool valid_split_start_idx = split_start_idx > 1 and split_start_idx < max_cluster_size;
    CHECK_ARGUMENT(valid_split_start_idx, "simq: split_start_idx must be in (1, max_cluster_size)");
    CHECK_ARGUMENT(coarse_k > 0, "simq: coarse_k must be > 0");
    CHECK_ARGUMENT(rerank_k > 0, "simq: rerank_k must be > 0");
    CHECK_ARGUMENT(split_delay_seconds >= 0.0, "simq: split_delay_seconds must be >= 0");

    CHECK_ARGUMENT(json.Contains(BASE_CODES_KEY),
                   fmt::format("simq parameters must contain {}", BASE_CODES_KEY));

    // Inject quantization_type into base_codes JSON so MultiVectorDataCell
    // picks up the right quantizer (defaults to fp32 if not specified).
    auto base_json = json[BASE_CODES_KEY];
    if (quantization_type != "fp32") {
        JsonType quant_json;
        quant_json[TYPE_KEY].SetString(quantization_type);
        base_json[QUANTIZATION_PARAMS_KEY].SetJson(quant_json);
    }
    base_codes_param = CreateFlattenParam(base_json);
}

JsonType
SIMQParameter::ToJson() const {
    CHECK_ARGUMENT(base_codes_param != nullptr, "simq: base_codes_param is not initialized");
    JsonType json = InnerIndexParameter::ToJson();
    json[TYPE_KEY].SetString(INDEX_SIMQ);
    json[SIMQ_INIT_CLUSTER_RATIO].SetFloat(init_cluster_ratio);
    json[SIMQ_MAX_CLUSTER_SIZE].SetInt(max_cluster_size);
    json[SIMQ_SPLIT_START_IDX].SetInt(split_start_idx);
    json[SIMQ_RANDOM_SEED].SetInt(random_seed);
    json[SIMQ_COARSE_K].SetInt(coarse_k);
    json[SIMQ_RERANK_K].SetInt(rerank_k);
    json[SIMQ_SPLIT_DELAY_SECONDS].SetDouble(split_delay_seconds);
    json[SIMQ_QUANTIZATION_TYPE].SetString(quantization_type);
    json[SIMQ_ENABLE_BUILD_CENTROID_UPDATES].SetBool(enable_build_centroid_updates);
    json[SIMQ_SUPPORT_DUPLICATE].SetBool(support_duplicate);
    json[SIMQ_DEDUPLICATE_STORAGE].SetBool(deduplicate_storage);
    if (rabitq_split.enabled) {
        json["rerank_quantization_type"].SetString(rerank_quantization_type);
        if (rerank_quantization_type == "rabitq_split") {
            json[RABITQ_BITS_PER_DIM_BASE].SetInt(rabitq_split.filter_bits);
            json[RABITQ_BITS_PER_DIM_PRECISE].SetInt(rabitq_split.supplement_bits);
            json[RABITQ_BITS_PER_DIM_QUERY].SetInt(32);
        }
    }
    json[BASE_CODES_KEY].SetJson(base_codes_param->ToJson());
    return json;
}

bool
SIMQParameter::CheckCompatibility(const vsag::ParamPtr& other) const {
    if (not InnerIndexParameter::CheckCompatibility(other)) {
        return false;
    }
    PARAM_CAST_OR_RETURN(SIMQParameter, p, other);
    CHECK_SUB_PARAM(*this, *p, base_codes_param);
    return rabitq_split == p->rabitq_split;
}

SIMQSearchParameters
SIMQSearchParameters::FromJson(const std::string& json_string) {
    SIMQSearchParameters obj;
    if (json_string.empty()) {
        return obj;
    }
    auto params = JsonType::Parse(json_string);
    if (!params.Contains(INDEX_SIMQ)) {
        return obj;
    }
    const auto& simq_params = params[INDEX_SIMQ];
    obj.IndexSearchParameter::FromJson(simq_params);
    if (simq_params.Contains(SIMQ_COARSE_K)) {
        obj.coarse_k = simq_params[SIMQ_COARSE_K].GetInt();
    }
    if (simq_params.Contains(SIMQ_RERANK_K)) {
        obj.rerank_k = simq_params[SIMQ_RERANK_K].GetInt();
    }
    if (simq_params.Contains("rabitq_pruning")) {
        obj.rabitq_pruning = simq_params["rabitq_pruning"].GetBool();
    }
    if (simq_params.Contains("adaptive_rerank")) {
        CHECK_ARGUMENT(simq_params["adaptive_rerank"].IsBool(),
                       "simq: adaptive_rerank must be a boolean");
        obj.adaptive_rerank = simq_params["adaptive_rerank"].GetBool();
    }
    return obj;
}

}  // namespace vsag
