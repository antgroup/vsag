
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

#include <string_view>

#include "io/common/io_parameter.h"
#include "quantization/quantizer_parameter.h"

namespace vsag {

class DataCellStorageParameters {
public:
    // WARP uses only the base storage routes.
    enum class StorageRoutes { BaseAndPrecise, BaseOnly };

    static bool
    MapExternalStorageOption(std::string_view key,
                             const JsonType& value,
                             JsonType& parameters,
                             const char* base_section,
                             StorageRoutes enabled = StorageRoutes::BaseAndPrecise);

    static bool
    MapExternalSupplementOption(std::string_view key,
                                const JsonType& value,
                                JsonType& parameters,
                                const char* base_section);

    QuantizerParamPtr quantizer_parameter{nullptr};

    IOParamPtr io_parameter{nullptr};

    // Optional supplement IO parameter for RaBitQSplitDataCell. When nullptr,
    // the supplement storage falls back to `io_parameter`. Allows e.g. keeping
    // the one-bit codes in memory while spilling supplement codes to disk.
    IOParamPtr supplement_io_parameter{nullptr};

protected:
    static bool
    IsStorageConfigKey(std::string_view key);

    void
    SetDefaultStorage(const std::string& quantization_type, const std::string& io_type);

    void
    ReadPrimaryIO(const JsonType& json, const char* missing_message);

    void
    ReadStorageIO(const JsonType& json, const char* context);

    [[nodiscard]] static JsonType
    RequireStorageQuantizerConfig(const JsonType& json, const char* context);

    void
    ReadStorageQuantizer(const JsonType& config);

    void
    WriteStorageParameters(JsonType& json, bool include_supplement = true) const;
};

}  // namespace vsag
