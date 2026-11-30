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

namespace {
struct BuildField {
    const char* key;
    void (*read)(SIMQParameter&, const JsonType&, const char*);
    void (*write)(const SIMQParameter&, JsonType&, const char*);
};

template <auto Member, auto Getter, auto Setter, bool ResetWhenMissing = false>
constexpr BuildField
BuildOption(const char* key) {
    return {key,
            [](SIMQParameter& param, const JsonType& json, const char* field) {
                if (json.Contains(field)) {
                    param.*Member = (json[field].*Getter)();
                } else if constexpr (ResetWhenMissing) {
                    param.*Member = false;
                }
            },
            [](const SIMQParameter& param, JsonType& json, const char* field) {
                auto value = json[field];
                (value.*Setter)(param.*Member);
            }};
}

constexpr BuildField kClusteringFields[] = {
    BuildOption<&SIMQParameter::init_cluster_ratio, &JsonType::GetFloat, &JsonType::SetFloat>(
        "init_cluster_ratio"),
    BuildOption<&SIMQParameter::max_cluster_size, &JsonType::GetInt, &JsonType::SetInt64>(
        "max_cluster_size"),
    BuildOption<&SIMQParameter::split_start_idx, &JsonType::GetInt, &JsonType::SetInt64>(
        "split_start_idx"),
    BuildOption<&SIMQParameter::random_seed, &JsonType::GetInt, &JsonType::SetInt64>("random_seed"),
};

constexpr BuildField kStorageFields[] = {
    BuildOption<&SIMQParameter::split_delay_seconds, &JsonType::GetFloat, &JsonType::SetDouble>(
        "split_delay_seconds"),
    BuildOption<&SIMQParameter::quantization_type, &JsonType::GetString, &JsonType::SetString>(
        "quantization_type"),
    BuildOption<&SIMQParameter::enable_build_centroid_updates,
                &JsonType::GetBool,
                &JsonType::SetBool,
                true>("enable_build_centroid_updates"),
    BuildOption<&SIMQParameter::support_duplicate, &JsonType::GetBool, &JsonType::SetBool>(
        "support_duplicate"),
    BuildOption<&SIMQParameter::deduplicate_storage, &JsonType::GetBool, &JsonType::SetBool>(
        "deduplicate_storage"),
};

struct BudgetField {
    const char* key;
    int64_t SIMQSearchBudget::* member;
};

constexpr BudgetField kBudgetFields[] = {
    {"coarse_k", &SIMQSearchBudget::coarse_k},
    {"rerank_k", &SIMQSearchBudget::rerank_k},
};

bool
IsSearchBudgetKey(std::string_view key) {
    for (const auto& field : kBudgetFields) {
        if (key == field.key) {
            return true;
        }
    }
    return false;
}
}  // namespace

bool
SIMQParameter::IsFlatBuildOption(std::string_view key) {
    const auto contains = [key](const auto& fields) {
        for (const auto& field : fields) {
            if (key == field.key) {
                return true;
            }
        }
        return false;
    };
    return key == BUILD_THREAD_COUNT_KEY || IsSearchBudgetKey(key) || contains(kClusteringFields) ||
           contains(kStorageFields);
}

void
SIMQSearchBudget::ReadSearchBudget(const JsonType& json) {
    for (const auto& field : kBudgetFields) {
        if (json.Contains(field.key)) {
            this->*field.member = json[field.key].GetInt();
        }
    }
}

void
SIMQSearchBudget::WriteSearchBudget(JsonType& json) const {
    for (const auto& field : kBudgetFields) {
        json[field.key].SetInt(this->*field.member);
    }
}

void
SIMQParameter::FromJson(const JsonType& json) {
    InnerIndexParameter::FromJson(json);

    for (const auto& field : kClusteringFields) {
        field.read(*this, json, field.key);
    }
    ReadSearchBudget(json);
    for (const auto& field : kStorageFields) {
        field.read(*this, json, field.key);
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
    for (const auto& field : kClusteringFields) {
        field.write(*this, json, field.key);
    }
    WriteSearchBudget(json);
    for (const auto& field : kStorageFields) {
        field.write(*this, json, field.key);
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
    return true;
}

SIMQSearchParameters
SIMQSearchParameters::FromJson(const std::string& json_string) {
    return json_string.empty() ? SIMQSearchParameters{}
                               : FromParsedJson(JsonType::Parse(json_string));
}

SIMQSearchParameters
SIMQSearchParameters::FromParsedJson(const JsonType& params) {
    SIMQSearchParameters obj;
    if (!params.Contains(INDEX_SIMQ)) {
        return obj;
    }
    const auto& simq_params = params[INDEX_SIMQ];
    RejectUnknownParameterKeys(
        simq_params,
        [](std::string_view key) { return IsCommonSearchKey(key) || IsSearchBudgetKey(key); },
        "simq search");
    obj.IndexSearchParameter::FromJson(simq_params);
    obj.ReadSearchBudget(simq_params);
    return obj;
}

}  // namespace vsag