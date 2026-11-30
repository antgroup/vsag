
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

#include "extra_info_datacell_parameter.h"

#include <fmt/format.h>

#include "inner_string_params.h"

namespace vsag {
ExtraInfoDataCellParameter::ExtraInfoDataCellParameter() = default;

void
ExtraInfoDataCellParameter::FromJson(const JsonType& json) {
    RejectUnknownParameterKeys(json, {IO_PARAMS_KEY}, "extra_info");
    CHECK_ARGUMENT(json.Contains(IO_PARAMS_KEY),
                   fmt::format("extra info interface parameters must contains {}", IO_PARAMS_KEY));
    this->io_parameter = IOParameter::GetIOParameterByJson(json[IO_PARAMS_KEY]);
}

JsonType
ExtraInfoDataCellParameter::ToJson() const {
    JsonType json;
    json[IO_PARAMS_KEY].SetJson(this->io_parameter->ToJson());
    return json;
}
bool
ExtraInfoDataCellParameter::CheckCompatibility(const ParamPtr& other) const {
    return true;
}
}  // namespace vsag
