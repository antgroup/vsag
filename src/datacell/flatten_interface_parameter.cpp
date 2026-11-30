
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

#include "flatten_interface_parameter.h"

#include <fmt/format.h>

#include "flatten_datacell_parameter.h"
#include "inner_string_params.h"
#include "multi_vector_datacell_parameter.h"
#include "sparse_vector_datacell_parameter.h"

namespace vsag {

bool
DataCellStorageParameters::MapExternalStorageOption(std::string_view key,
                                                    const JsonType& value,
                                                    JsonType& parameters,
                                                    const char* base_section,
                                                    StorageRoutes enabled) {
    struct Route {
        const char* base_key;
        const char* precise_key;
        const char* section;
        const char* field;
    };
    static const Route routes[] = {
        {HGRAPH_BASE_QUANTIZATION_TYPE,
         HGRAPH_PRECISE_QUANTIZATION_TYPE,
         QUANTIZATION_PARAMS_KEY,
         TYPE_KEY},
        {HGRAPH_BASE_IO_TYPE, HGRAPH_PRECISE_IO_TYPE, IO_PARAMS_KEY, TYPE_KEY},
        {HGRAPH_BASE_FILE_PATH, HGRAPH_PRECISE_FILE_PATH, IO_PARAMS_KEY, IO_FILE_PATH_KEY},
    };
    for (const auto& route : routes) {
        if (key == route.base_key) {
            parameters[base_section][route.section][route.field].SetJson(value);
            return true;
        }
        if (enabled == StorageRoutes::BaseAndPrecise && key == route.precise_key) {
            parameters[PRECISE_CODES_KEY][route.section][route.field].SetJson(value);
            return true;
        }
    }
    return false;
}

bool
DataCellStorageParameters::MapExternalSupplementOption(std::string_view key,
                                                       const JsonType& value,
                                                       JsonType& parameters,
                                                       const char* base_section) {
    const char* field = nullptr;
    if (key == HGRAPH_BASE_SUPPLEMENT_IO_TYPE) {
        field = TYPE_KEY;
    } else if (key == HGRAPH_BASE_SUPPLEMENT_FILE_PATH) {
        field = IO_FILE_PATH_KEY;
    } else {
        return false;
    }
    parameters[base_section][SUPPLEMENT_IO_PARAMS_KEY][field].SetJson(value);
    return true;
}

bool
DataCellStorageParameters::IsStorageConfigKey(std::string_view key) {
    return key == IO_PARAMS_KEY || key == SUPPLEMENT_IO_PARAMS_KEY ||
           key == QUANTIZATION_PARAMS_KEY;
}

void
DataCellStorageParameters::SetDefaultStorage(const std::string& quantization_type,
                                             const std::string& io_type) {
    io_parameter = IOParameter::CreateDefault(io_type);
    quantizer_parameter = QuantizerParameter::CreateDefault(quantization_type);
}

void
DataCellStorageParameters::ReadPrimaryIO(const JsonType& json, const char* missing_message) {
    CHECK_ARGUMENT(json.Contains(IO_PARAMS_KEY), missing_message);
    this->io_parameter = IOParameter::GetIOParameterByJson(json[IO_PARAMS_KEY]);
}

void
DataCellStorageParameters::ReadStorageIO(const JsonType& json, const char* context) {
    const auto error =
        fmt::format("{} interface parameters must contains {}", context, IO_PARAMS_KEY);
    ReadPrimaryIO(json, error.c_str());

    if (json.Contains(SUPPLEMENT_IO_PARAMS_KEY)) {
        auto supplement_json = json[SUPPLEMENT_IO_PARAMS_KEY];
        if (not supplement_json.Contains(IO_FILE_PATH_KEY)) {
            const auto& base_io_json = json[IO_PARAMS_KEY];
            std::string base_path = base_io_json.Contains(IO_FILE_PATH_KEY)
                                        ? base_io_json[IO_FILE_PATH_KEY].GetString()
                                        : std::string(DEFAULT_FILE_PATH_VALUE);
            supplement_json[IO_FILE_PATH_KEY].SetString(base_path + "_supplement");
        }
        this->supplement_io_parameter = IOParameter::GetIOParameterByJson(supplement_json);
    }
}

JsonType
DataCellStorageParameters::RequireStorageQuantizerConfig(const JsonType& json,
                                                         const char* context) {
    CHECK_ARGUMENT(
        json.Contains(QUANTIZATION_PARAMS_KEY),
        fmt::format("{} interface parameters must contains {}", context, QUANTIZATION_PARAMS_KEY));
    return json[QUANTIZATION_PARAMS_KEY];
}

void
DataCellStorageParameters::ReadStorageQuantizer(const JsonType& config) {
    this->quantizer_parameter = QuantizerParameter::GetQuantizerParameterByJson(config);
}

void
DataCellStorageParameters::WriteStorageParameters(JsonType& json, bool include_supplement) const {
    json[IO_PARAMS_KEY].SetJson(this->io_parameter->ToJson());
    if (include_supplement && this->supplement_io_parameter != nullptr) {
        json[SUPPLEMENT_IO_PARAMS_KEY].SetJson(this->supplement_io_parameter->ToJson());
    }
    json[QUANTIZATION_PARAMS_KEY].SetJson(this->quantizer_parameter->ToJson());
}

void
FlattenInterfaceParameter::ValidateVectorConfigKeys(const JsonType& json, const char* context) {
    RejectUnknownParameterKeys(
        json,
        [](std::string_view key) { return IsStorageConfigKey(key) || key == CODES_TYPE_KEY; },
        context);
}

FlattenInterfaceParamPtr
CreateFlattenParam(const JsonType& json) {
    FlattenInterfaceParamPtr param = nullptr;
    if (json.Contains(CODES_TYPE_KEY) && json[CODES_TYPE_KEY].GetString() == SPARSE_CODES) {
        param = std::make_shared<SparseVectorDataCellParameter>();
    } else if (json.Contains(CODES_TYPE_KEY) &&
               json[CODES_TYPE_KEY].GetString() == MULTI_VECTOR_CODES) {
        param = std::make_shared<MultiVectorDataCellParameter>();
    } else {
        param = std::make_shared<FlattenDataCellParameter>();
    }
    param->FromJson(json);
    return param;
}

}  // namespace vsag
