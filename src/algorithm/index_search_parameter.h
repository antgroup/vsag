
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

#include <fmt/format.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>

#include "inner_string_params.h"
#include "parameter.h"

namespace vsag {
class IndexSearchParameter {
public:
    IndexSearchParameter() = default;
    ~IndexSearchParameter() = default;

    static bool
    IsCommonSearchKey(std::string_view key) {
        for (const auto& field : kCommonOptions) {
            if (key == field.key) {
                return true;
            }
        }
        return false;
    }

    void
    FromJson(const JsonType& json) {
        for (const auto& field : kCommonOptions) {
            if (json.Contains(field.key)) {
                field.read(*this, json[field.key]);
            }
        }
    }

protected:
    void
    WriteCommonOptions(JsonType& json) const {
        for (const auto& field : kCommonOptions) {
            field.write(*this, json, field.key);
        }
    }

private:
    int64_t timeout_ms_config_{0};

public:
    int64_t parallel_search_thread_count{1};  // for parallel search

    // for timeout
    double timeout_ms{std::numeric_limits<double>::max()};
    bool enable_time_record{false};

    // for reorder, controls the number of candidates to reorder
    float topk_factor{0.0F};
    bool enable_reorder{true};

private:
    struct CommonOption {
        const char* key;
        void (*read)(IndexSearchParameter&, const JsonType&);
        void (*write)(const IndexSearchParameter&, JsonType&, const char*);
    };

    inline static const CommonOption kCommonOptions[] = {
        {SEARCH_PARALLELISM,
         [](IndexSearchParameter& p, const JsonType& value) {
             const auto count = value.GetInt();
             p.parallel_search_thread_count = count > 0 ? count : 1;
         },
         [](const IndexSearchParameter& p, JsonType& json, const char* key) {
             if (p.parallel_search_thread_count != 1) {
                 json[key].SetInt(p.parallel_search_thread_count);
             }
         }},
        {SEARCH_MAX_TIME_COST_MS,
         [](IndexSearchParameter& p, const JsonType& value) {
             p.timeout_ms_config_ = value.GetInt();
             p.timeout_ms = static_cast<double>(p.timeout_ms_config_);
             p.enable_time_record = true;
         },
         [](const IndexSearchParameter& p, JsonType& json, const char* key) {
             if (p.enable_time_record) {
                 json[key].SetInt(p.timeout_ms_config_);
             }
         }},
        {SEARCH_PARAM_FACTOR,
         [](IndexSearchParameter& p, const JsonType& value) { p.topk_factor = value.GetFloat(); },
         [](const IndexSearchParameter& p, JsonType& json, const char* key) {
             if (p.topk_factor != 0.0F) {
                 json[key].SetFloat(p.topk_factor);
             }
         }},
        {SEARCH_PARAM_ENABLE_REORDER,
         [](IndexSearchParameter& p, const JsonType& value) { p.enable_reorder = value.GetBool(); },
         [](const IndexSearchParameter& p, JsonType& json, const char* key) {
             if (not p.enable_reorder) {
                 json[key].SetBool(p.enable_reorder);
             }
         }},
    };
};

// Only indexes that implement an ef_search budget opt into this parameter.
class GraphBudgetSearchParameter : public IndexSearchParameter {
protected:
    static bool
    IsGraphBudgetSearchKey(std::string_view key) {
        return IsCommonSearchKey(key) || key == HGRAPH_PARAMETER_EF_RUNTIME;
    }

    enum class EfSearchPolicy { RequiredInteger, RequiredLegacy, OptionalPositiveLegacy };

    void
    ReadEfSearch(const JsonType& json, const char* index_key, EfSearchPolicy policy) {
        const auto* key = HGRAPH_PARAMETER_EF_RUNTIME;
        if (policy == EfSearchPolicy::OptionalPositiveLegacy && !json.Contains(key)) {
            return;
        }
        CHECK_ARGUMENT(json.Contains(key),
                       fmt::format("parameters[{}] must contains {}", index_key, key));
        const auto value = json[key];
        if (policy == EfSearchPolicy::RequiredInteger) {
            CHECK_ARGUMENT(value.IsNumberInteger(), "ef_search must be an integer");
            CHECK_ARGUMENT(
                !value.IsNumberUnsigned() ||
                    value.GetUint64() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                "ef_search exceeds int64_t range");
        }
        const auto parsed = value.GetInt();
        if (policy != EfSearchPolicy::OptionalPositiveLegacy || parsed > 0) {
            ef_search = parsed;
        }
    }

public:
    int64_t ef_search{100};
};
// Traversal options are shared by HGraph and Pyramid, not by every ef_search consumer.
class GraphTraversalSearchParameter : public GraphBudgetSearchParameter {
public:
    uint32_t hops_limit{std::numeric_limits<uint32_t>::max()};
    bool rabitq_one_bit_search{false};
    float rabitq_error_rate{std::numeric_limits<float>::quiet_NaN()};

protected:
    static bool
    IsTraversalSearchKey(std::string_view key) {
        return IsGraphBudgetSearchKey(key) || key == HGRAPH_PARAMETER_HOPS_LIMIT ||
               key == HGRAPH_PARAMETER_RABITQ_ONE_BIT_SEARCH || key == RABITQ_ERROR_RATE;
    }

    void
    ReadTraversalHopLimit(const JsonType& json, bool strict) {
        const auto* key = HGRAPH_PARAMETER_HOPS_LIMIT;
        if (not json.Contains(key)) {
            return;
        }
        const auto value = json[key];
        constexpr auto maximum = std::numeric_limits<uint32_t>::max();
        if (strict) {
            CHECK_ARGUMENT(value.IsNumberInteger(), fmt::format("{} must be integer", key));
            if (value.IsNumberUnsigned()) {
                const auto parsed = value.GetUint64();
                CHECK_ARGUMENT(parsed <= maximum, fmt::format("{} exceeds uint32 range", key));
                hops_limit = static_cast<uint32_t>(parsed);
                return;
            }
        }
        const auto parsed = value.GetInt();
        const bool valid = parsed >= 0 && static_cast<uint64_t>(parsed) <= maximum;
        if (strict) {
            CHECK_ARGUMENT(valid, fmt::format("{} exceeds uint32 range", key));
        } else {
            CHECK_ARGUMENT(valid,
                           fmt::format("hops_limit({}) must be in range[0, {}]", parsed, maximum));
        }
        hops_limit = static_cast<uint32_t>(parsed);
    }

    bool
    ReadOneBitSearch(const JsonType& json, bool strict) {
        const auto* key = HGRAPH_PARAMETER_RABITQ_ONE_BIT_SEARCH;
        if (not json.Contains(key)) {
            return false;
        }
        const auto value = json[key];
        if (strict) {
            CHECK_ARGUMENT(value.IsBool(), fmt::format("{} must be boolean", key));
        }
        rabitq_one_bit_search = value.GetBool();
        return true;
    }

    void
    ReadRaBitQErrorRate(const JsonType& json, bool strict) {
        const auto* key = RABITQ_ERROR_RATE;
        if (not json.Contains(key)) {
            return;
        }
        const auto value = json[key];
        if (strict) {
            CHECK_ARGUMENT(value.IsNumber(), fmt::format("{} must be number", key));
        }
        rabitq_error_rate = value.GetFloat();
        CHECK_ARGUMENT(std::isfinite(rabitq_error_rate) && rabitq_error_rate > 0.0F,
                       fmt::format("rabitq_error_rate must be finite and positive, got {}",
                                   rabitq_error_rate));
    }
};
}  // namespace vsag
