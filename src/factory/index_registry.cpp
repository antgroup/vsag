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

#include "index_registry.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <mutex>
#include <string>

#include "algorithm/lazy_index/generic.h"
#include "common.h"
#include "index/index_impl.h"

namespace vsag {
namespace {

auto&
index_registry() {
    static std::map<std::string, IndexCreator> registry;
    return registry;
}

std::mutex&
index_registry_mutex() {
    static std::mutex registry_mutex;
    return registry_mutex;
}

std::string
normalize_index_name(std::string index_name) {
    std::transform(index_name.begin(), index_name.end(), index_name.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return index_name;
}

}  // namespace

void
register_index_creator(const std::string& index_name, IndexCreator creator) {
    auto normalized_name = normalize_index_name(index_name);
    std::lock_guard<std::mutex> lock(index_registry_mutex());
    index_registry().insert_or_assign(normalized_name, creator);
}

tl::expected<std::shared_ptr<Index>, Error>
create_registered_index(const std::string& index_name,
                        JsonType& parsed_params,
                        const IndexCommonParam& index_common_params) {
    auto normalized_name = normalize_index_name(index_name);
    if (parsed_params.Contains("lazy")) {
        const auto lazy = parsed_params["lazy"];
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            lazy.IsObject() && lazy.Contains("enabled") && lazy["enabled"].IsBool(),
            "lazy.enabled must be boolean");
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            normalized_name != INDEX_LAZY_HGRAPH && !parsed_params.Contains(INDEX_LAZY_HGRAPH),
            "conflicting lazy configurations");
        uint64_t threshold = 1000;
        for (const auto& [key, value] : lazy.GetInnerJson()->items()) {
            CHECK_ARGUMENT(key == "enabled" || key == "transition_threshold",
                           "unknown lazy configuration key");
            if (key == "transition_threshold") {
                CHECK_ARGUMENT(value.is_number_integer() &&
                                   (value.is_number_unsigned() ? value.get<uint64_t>() > 0
                                                               : value.get<int64_t>() > 0),
                               "lazy transition_threshold must be a positive integer");
                threshold = value.get<uint64_t>();
            }
        }
        if (lazy["enabled"].GetBool()) {
            CHECK_ARGUMENT(normalized_name == INDEX_HGRAPH || normalized_name == INDEX_IVF,
                           "unsupported lazy target");
            JsonType param;
            param["target_name"].SetString(normalized_name);
            param["transition_threshold"].SetUint64(threshold);
            JsonType target = JsonType::Parse("{}");
            if (parsed_params.Contains(INDEX_PARAM)) {
                target = parsed_params[INDEX_PARAM];
            }
            param["target"].SetJson(target);
            return std::make_shared<IndexImpl<GenericLazyIndex>>(
                GenericLazyIndex::Make(
                    GenericLazyIndex::CheckAndMappingExternalParam(param, index_common_params),
                    index_common_params),
                index_common_params);
        }
    }
    IndexCreator creator = nullptr;
    {
        std::lock_guard<std::mutex> lock(index_registry_mutex());
        auto& registry = index_registry();
        auto iterator = registry.find(normalized_name);
        if (iterator == registry.end()) {
            LOG_ERROR_AND_RETURNS(ErrorType::UNSUPPORTED_INDEX,
                                  "failed to create index(unsupported): ",
                                  normalized_name);
        }
        creator = iterator->second;
    }
    if (creator == nullptr) {
        LOG_ERROR_AND_RETURNS(ErrorType::INTERNAL_ERROR,
                              "failed to create index(internal): null creator for ",
                              normalized_name);
    }
    // Binary vectors need exact bit-packed storage and the Hamming kernels, which only the
    // brute_force and hgraph indexes provide. Every other index rejects them up front.
    const bool supports_binary =
        normalized_name == INDEX_BRUTE_FORCE or normalized_name == INDEX_HGRAPH;
    if (index_common_params.data_type_ == DataTypes::DATA_TYPE_BINARY and not supports_binary) {
        LOG_ERROR_AND_RETURNS(ErrorType::INVALID_ARGUMENT,
                              "failed to create index(invalid argument): dtype ",
                              DATATYPE_BINARY,
                              " is supported only by ",
                              INDEX_BRUTE_FORCE,
                              " and ",
                              INDEX_HGRAPH,
                              ", got ",
                              normalized_name);
    }
    return creator(parsed_params, index_common_params);
}

}  // namespace vsag
