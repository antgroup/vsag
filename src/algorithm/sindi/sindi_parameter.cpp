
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

#include "sindi_parameter.h"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>

#include "impl/logger/logger.h"
#include "inner_string_params.h"
#include "utils/param_compat_macros.h"

namespace vsag {
namespace {
uint32_t
parse_positive_worker_count(const JsonType& value, uint32_t maximum, const std::string& name) {
    CHECK_ARGUMENT(value.IsNumberInteger(), name + " must be an integer");
    uint64_t count = 0;
    if (value.IsNumberUnsigned()) {
        count = value.GetUint64();
    } else {
        const auto signed_count = value.GetInt();
        CHECK_ARGUMENT(signed_count > 0, name + " must be positive");
        count = static_cast<uint64_t>(signed_count);
    }
    CHECK_ARGUMENT(count > 0, name + " must be positive");
    CHECK_ARGUMENT(count <= maximum, fmt::format("{} must be in [1, {}]", name, maximum));
    return static_cast<uint32_t>(count);
}
}  // namespace

std::string
SparseValueQuantizationTypeToString(SparseValueQuantizationType type) {
    switch (type) {
        case SparseValueQuantizationType::FP32:
            return QUANTIZATION_TYPE_VALUE_FP32;
        case SparseValueQuantizationType::SQ8:
            return QUANTIZATION_TYPE_VALUE_SQ8;
        case SparseValueQuantizationType::FP16:
            return QUANTIZATION_TYPE_VALUE_FP16;
        default:
            CHECK_ARGUMENT(false, "unknown sparse value quantization type");
    }
    return QUANTIZATION_TYPE_VALUE_FP32;
}

namespace {

constexpr auto kWindowParallelismKey = "window_parallelism";
constexpr auto kParallelCandidateRatioKey = "parallel_n_candidate_ratio";
constexpr auto kProfileCpuKey = "profile_cpu";
constexpr auto kRemovedWorkerCandidateKey = "worker_n_candidate";
constexpr auto kRemovedFilterLimitWeightKey = "filter_callback_limit_weight";
constexpr auto kRemovedWindowSchedulerKey = "window_scheduler";

struct LegacyLoadFlag {
    const char* key;
    bool SINDIParameter::* member;
};

const LegacyLoadFlag kLegacyLoadFlags[] = {
    {SPARSE_DESERIALIZE_WITHOUT_FOOTER, &SINDIParameter::deserialize_without_footer},
    {SPARSE_DESERIALIZE_WITHOUT_BUFFER, &SINDIParameter::deserialize_without_buffer},
};

}  // namespace

bool
SINDIParameter::IsExternalBuildKey(std::string_view key) {
    if (IsCommonSparseBuildKey(key)) {
        return true;
    }
    for (const auto& flag : kLegacyLoadFlags) {
        if (key == flag.key) {
            return true;
        }
    }
    return false;
}

void
SINDIParameter::FromJson(const JsonType& json) {
    ReadTermIdLimit(json);

    ReadDocumentPruning(json);

    SparseBuildParameters::FromJson(json);

    // Sparse indexes reset to their own default before applying an optional override.
    use_reorder = DEFAULT_USE_REORDER;
    ReadUseReorder(json);

    ReadValueQuantization(json, true);

    ReadWindowOptions(json);

    for (const auto& flag : kLegacyLoadFlags) {
        if (json.Contains(flag.key)) {
            this->*flag.member = json[flag.key].GetBool();
        }
    }

    ReadTermRemapping(json);

    ReadRerankType(json, use_reorder);

    ReadDmqThreshold(json, true);

    ReadImmutable(json);
}

JsonType
SINDIParameter::ToJson() const {
    JsonType json;
    SparseBuildParameters::ToJson(json);
    WriteBuildOptions(json);
    WriteUseReorder(json);
    // Preserve opt-in legacy load settings without changing the default serialized config.
    for (const auto& flag : kLegacyLoadFlags) {
        if (this->*flag.member) {
            json[flag.key].SetBool(true);
        }
    }
    return json;
}

bool
SINDIParameter::CheckCompatibility(const vsag::ParamPtr& other) const {
    PARAM_CAST_OR_RETURN(SINDIParameter, p, other);
    return CheckBuildCompatibility(*p, use_reorder, p->use_reorder, true);
}

void
SINDISearchParameter::FromJson(const JsonType& json) {
    CHECK_ARGUMENT(json.Contains(INDEX_SINDI),
                   fmt::format("parameters must contains {}", INDEX_SINDI));
    const auto search_json = json[INDEX_SINDI];
    RejectUnknownParameterKeys(
        search_json,
        [](std::string_view key) {
            return IsCommonSearchKey(key) || IsSparseSearchKey(key) ||
                   key == kWindowParallelismKey || key == kParallelCandidateRatioKey ||
                   key == kProfileCpuKey || key == kRemovedWorkerCandidateKey ||
                   key == kRemovedFilterLimitWeightKey || key == kRemovedWindowSchedulerKey;
        },
        "sindi search");

    // Parse common search parameters (timeout_ms, factor, etc.)
    IndexSearchParameter::FromJson(search_json);

    SparseSearchParameters::FromJson(search_json);
    window_parallelism = 1;
    if (search_json.Contains(kWindowParallelismKey)) {
        window_parallelism = parse_positive_worker_count(
            search_json[kWindowParallelismKey], 16, kWindowParallelismKey);
    }
    parallel_n_candidate_ratio = DEFAULT_PARALLEL_N_CANDIDATE_RATIO;
    profile_cpu = search_json.Contains(kProfileCpuKey) and search_json[kProfileCpuKey].GetBool();
    if (search_json.Contains(kParallelCandidateRatioKey)) {
        parallel_n_candidate_ratio =
            search_json[kParallelCandidateRatioKey].GetInnerJson()->get<double>();
        const bool valid_ratio =
            std::isfinite(parallel_n_candidate_ratio) and parallel_n_candidate_ratio >= 1.0;
        CHECK_ARGUMENT(valid_ratio, "parallel_n_candidate_ratio must be finite and >= 1");
    }
    const bool supported_execution_parameters =
        not search_json.Contains(kRemovedWorkerCandidateKey) and
        not search_json.Contains(kRemovedFilterLimitWeightKey) and
        not search_json.Contains(kRemovedWindowSchedulerKey);
    CHECK_ARGUMENT(supported_execution_parameters,
                   "unsupported SINDI execution parameter; use window_parallelism and "
                   "parallel_n_candidate_ratio");

    WarnOnIgnoredHeapInsert(search_json, "SINDI");
}
JsonType
SINDISearchParameter::ToJson() const {
    JsonType json;
    json[INDEX_SINDI].SetJson(JsonType());
    auto sindi_json = json[INDEX_SINDI];
    SparseSearchParameters::ToJson(sindi_json);
    WriteCommonOptions(sindi_json);
    sindi_json[kWindowParallelismKey].SetInt(window_parallelism);
    sindi_json[kParallelCandidateRatioKey].SetDouble(parallel_n_candidate_ratio);
    sindi_json[kProfileCpuKey].SetBool(profile_cpu);
    return json;
}

}  // namespace vsag
