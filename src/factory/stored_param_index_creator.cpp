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

#include "stored_param_index_creator.h"

#include <fmt/format.h>

#include <memory>
#include <nlohmann/json.hpp>
#include <string>

#include "algorithm/bruteforce/bruteforce.h"
#include "algorithm/bruteforce/bruteforce_parameter.h"
#include "algorithm/hgraph/hgraph.h"
#include "algorithm/hgraph/hgraph_parameter.h"
#include "algorithm/ivf/ivf.h"
#include "algorithm/ivf/ivf_parameter.h"
#include "algorithm/pyramid/pyramid.h"
#include "algorithm/pyramid/pyramid_zparameters.h"
#include "algorithm/sindi/sindi.h"
#include "algorithm/sindi/sindi_parameter.h"
#include "algorithm/sindi_v2/sindi_v2.h"
#include "algorithm/sindi_v2/sindi_v2_parameter.h"
#include "common.h"
#include "data_type.h"
#include "index/index_impl.h"
#include "index_common_param.h"
#include "inner_string_params.h"
#include "metric_type.h"
#include "vsag/constants.h"
#include "vsag/engine.h"
#include "vsag/resource.h"

namespace vsag {

namespace {

constexpr int64_t MIN_DATA_TYPE_VALUE = static_cast<int64_t>(DataTypes::DATA_TYPE_FLOAT);
constexpr int64_t MAX_DATA_TYPE_VALUE = static_cast<int64_t>(DataTypes::DATA_TYPE_SPARSE);
constexpr int64_t MIN_METRIC_TYPE_VALUE = static_cast<int64_t>(MetricType::METRIC_TYPE_L2SQR);
constexpr int64_t MAX_METRIC_TYPE_VALUE = static_cast<int64_t>(MetricType::METRIC_TYPE_COSINE);

bool
is_supported_index_name(const std::string& index_name) {
    return index_name == INDEX_HGRAPH or index_name == INDEX_IVF or index_name == INDEX_PYRAMID or
           index_name == INDEX_SINDI or index_name == INDEX_SINDI_V2 or
           index_name == INDEX_BRUTE_FORCE or index_name == INDEX_WARP;
}

[[noreturn]] void
throw_missing_field(const std::string& field) {
    throw VsagException(ErrorType::INVALID_BINARY,
                        fmt::format("serialized basic_info does not contain `{}`; the original "
                                    "build_parameter is required to load this index",
                                    field));
}

int64_t
get_required_integer(const JsonType& basic_info, const char* field) {
    if (not basic_info.Contains(field) or not basic_info[field].IsNumberInteger()) {
        throw_missing_field(field);
    }
    return basic_info[field].GetInt();
}

DataTypes
read_data_type(const JsonType& basic_info) {
    const auto value = get_required_integer(basic_info, "data_type");
    if (value < MIN_DATA_TYPE_VALUE or value > MAX_DATA_TYPE_VALUE) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            fmt::format("serialized basic_info has invalid data_type: {}", value));
    }
    return static_cast<DataTypes>(value);
}

MetricType
read_metric_type(const JsonType& basic_info) {
    const auto value = get_required_integer(basic_info, "metric");
    if (value < MIN_METRIC_TYPE_VALUE or value > MAX_METRIC_TYPE_VALUE) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            fmt::format("serialized basic_info has invalid metric: {}", value));
    }
    return static_cast<MetricType>(value);
}

const char*
metric_type_to_string(MetricType metric_type) {
    switch (metric_type) {
        case MetricType::METRIC_TYPE_L2SQR:
            return METRIC_L2;
        case MetricType::METRIC_TYPE_IP:
            return METRIC_IP;
        case MetricType::METRIC_TYPE_COSINE:
            return METRIC_COSINE;
    }
    return METRIC_L2;
}

std::shared_ptr<Resource>
make_resource(Resource* resource) {
    if (resource != nullptr) {
        // Non-owning alias: the caller keeps the ownership of the resource.
        return {resource, [](Resource*) {}};
    }
    return std::make_shared<Resource>(Engine::CreateDefaultAllocator(), nullptr);
}

IndexCommonParam
make_common_param(const JsonType& basic_info, Resource* resource) {
    const auto data_type = read_data_type(basic_info);
    const auto metric_type = read_metric_type(basic_info);
    const auto dim = get_required_integer(basic_info, DIM);
    if (dim <= 0) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            fmt::format("serialized basic_info has invalid dim: {}", dim));
    }

    JsonType params;
    params[PARAMETER_DTYPE].SetString(ToString(data_type));
    params[PARAMETER_METRIC_TYPE].SetString(metric_type_to_string(metric_type));
    params[PARAMETER_DIM].SetInt64(dim);
    if (basic_info.Contains(EXTRA_INFO_SIZE) and basic_info[EXTRA_INFO_SIZE].IsNumberInteger()) {
        const auto extra_info_size = basic_info[EXTRA_INFO_SIZE].GetInt();
        if (extra_info_size > 0) {
            params[EXTRA_INFO_SIZE].SetInt64(extra_info_size);
        }
    }

    auto common_param = IndexCommonParam::CheckAndCreate(params, make_resource(resource));
    return common_param;
}

bool
is_in_memory_io_type(const nlohmann::json& io_params) {
    if (not io_params.is_object() or not io_params.contains(TYPE_KEY) or
        not io_params[TYPE_KEY].is_string()) {
        return false;
    }
    const auto& type = io_params[TYPE_KEY].get_ref<const std::string&>();
    return type == IO_TYPE_VALUE_MEMORY_IO or type == IO_TYPE_VALUE_BLOCK_MEMORY_IO;
}

bool
is_file_backed_io_type(const nlohmann::json& io_params) {
    if (not io_params.is_object() or not io_params.contains(TYPE_KEY) or
        not io_params[TYPE_KEY].is_string()) {
        return false;
    }
    const auto& type = io_params[TYPE_KEY].get_ref<const std::string&>();
    return type == IO_TYPE_VALUE_MMAP_IO or type == IO_TYPE_VALUE_BUFFER_IO or
           type == IO_TYPE_VALUE_ASYNC_IO;
}

// SINDI_V2 keeps its storages under these keys. Its term storage accepts memory_io but not
// block_memory_io, and reader_io only reads from the source stream, so it is kept.
constexpr const char* SINDI_V2_TERM_IO_KEY = "term_io";
constexpr const char* SINDI_V2_RERANK_IO_KEY = "rerank_io";

void
replace_external_io_params(nlohmann::json& json) {
    if (json.is_array()) {
        for (auto& item : json) {
            replace_external_io_params(item);
        }
        return;
    }
    if (not json.is_object()) {
        return;
    }
    for (auto it = json.begin(); it != json.end(); ++it) {
        const auto& key = it.key();
        auto& value = it.value();
        if ((key == IO_PARAMS_KEY or key == SUPPLEMENT_IO_PARAMS_KEY or
             key == SINDI_V2_RERANK_IO_KEY) and
            value.is_object()) {
            if (not is_in_memory_io_type(value)) {
                value = nlohmann::json{{TYPE_KEY, IO_TYPE_VALUE_BLOCK_MEMORY_IO}};
            }
            continue;
        }
        if (key == SINDI_V2_TERM_IO_KEY and value.is_object()) {
            if (is_file_backed_io_type(value)) {
                value = nlohmann::json{{TYPE_KEY, IO_TYPE_VALUE_MEMORY_IO}};
            }
            continue;
        }
        replace_external_io_params(value);
    }
}

// The stored parameters keep the producer's IO settings, including the paths of file-backed
// storage. Reopening with them would open, and deserialization would overwrite, the producer's
// backing files, so every storage that is not already in memory is restored in memory instead.
std::string
reopen_in_memory(const std::string& index_param_string) {
    auto json = nlohmann::json::parse(index_param_string);
    replace_external_io_params(json);
    return json.dump();
}

template <typename IndexT, typename ParamT>
IndexPtr
make_index_with_stored_param(const std::shared_ptr<ParamT>& param,
                             const IndexCommonParam& common_param) {
    auto inner_index = std::make_shared<IndexT>(param, common_param);
    // This constructor performs the same feature initialization as the JSON based one; only the
    // external to internal parameter mapping is skipped.
    return std::make_shared<IndexImpl<IndexT>>(inner_index, common_param);
}

IndexPtr
create_index_from_inner_param(const std::string& index_name,
                              const std::string& index_param_string,
                              const IndexCommonParam& common_param) {
    if (index_name == INDEX_HGRAPH) {
        auto param = std::make_shared<HGraphParameter>();
        // Mirrors HGraph::deserialize_basic_info: the stored parameter does not carry the data
        // type, it is taken from the serialized common fields.
        param->data_type = common_param.data_type_;
        param->FromString(index_param_string);
        return make_index_with_stored_param<HGraph>(param, common_param);
    }
    if (index_name == INDEX_IVF) {
        auto param = std::make_shared<IVFParameter>();
        param->FromString(index_param_string);
        return make_index_with_stored_param<IVF>(param, common_param);
    }
    if (index_name == INDEX_PYRAMID) {
        auto param = std::make_shared<PyramidParameters>();
        param->FromString(index_param_string);
        return make_index_with_stored_param<Pyramid>(param, common_param);
    }
    if (index_name == INDEX_SINDI) {
        auto param = std::make_shared<SINDIParameter>();
        param->FromString(index_param_string);
        return make_index_with_stored_param<SINDI>(param, common_param);
    }
    if (index_name == INDEX_SINDI_V2) {
        auto param = std::make_shared<SINDIV2Parameter>();
        param->FromString(index_param_string);
        // The stored SINDI_V2 parameters do not carry the extra-info block; apply the same
        // default as the factory and the streaming load path.
        SINDIV2::ApplyDefaultExtraInfoParam(param, common_param);
        return make_index_with_stored_param<SINDIV2>(param, common_param);
    }
    if (index_name == INDEX_BRUTE_FORCE or index_name == INDEX_WARP) {
        // WARP is BruteForce with a multi-vector data cell; the stored parameter keeps the
        // multi-vector codec, so the index type is restored from it.
        auto param = std::make_shared<BruteForceParameter>();
        param->FromString(index_param_string);
        return make_index_with_stored_param<BruteForce>(param, common_param);
    }
    throw VsagException(
        ErrorType::UNSUPPORTED_INDEX,
        fmt::format("failed to create index from stored parameters: unsupported index type `{}`",
                    index_name));
}

}  // namespace

tl::expected<IndexPtr, Error>
CreateIndexFromStoredParameters(const std::string& index_name,
                                const JsonType& basic_info,
                                Resource* resource) {
    try {
        if (not is_supported_index_name(index_name)) {
            return tl::unexpected(
                Error(ErrorType::UNSUPPORTED_INDEX,
                      fmt::format("failed to create index from stored parameters: unsupported "
                                  "index type `{}`",
                                  index_name)));
        }
        if (not basic_info.IsObject()) {
            return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                        "failed to create index from stored parameters: "
                                        "basic_info must be a JSON object"));
        }
        if (not basic_info.Contains(INDEX_PARAM)) {
            throw_missing_field(INDEX_PARAM);
        }
        const auto& index_param_json = basic_info[INDEX_PARAM];
        if (not index_param_json.IsString()) {
            return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                        "failed to create index from stored parameters: "
                                        "basic_info.index_param must be a JSON string"));
        }
        const std::string index_param_string = index_param_json.GetString();
        const auto common_param = make_common_param(basic_info, resource);
        return create_index_from_inner_param(
            index_name, reopen_in_memory(index_param_string), common_param);
    } catch (const VsagException& e) {
        return tl::unexpected(Error(e.error_.type, e.error_.message));
    } catch (const std::bad_alloc& e) {
        return tl::unexpected(
            Error(ErrorType::NO_ENOUGH_MEMORY,
                  fmt::format("failed to create index from stored parameters: {}", e.what())));
    } catch (const std::exception& e) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  fmt::format("failed to create index from stored parameters: {}", e.what())));
    }
}

}  // namespace vsag
