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

#include "io/uring_io/uring_io_parameter.h"

#include <fmt/format.h>

#include "common.h"
#include "inner_string_params.h"

namespace vsag {

UringIOParameter::UringIOParameter() : FileIOParameter(IO_TYPE_VALUE_URING_IO) {
}

UringIOParameter::UringIOParameter(const vsag::JsonType& json)
    : FileIOParameter(IO_TYPE_VALUE_URING_IO) {
    this->FromJson(json);  // NOLINT(clang-analyzer-optin.cplusplus.VirtualCall)
}

void
UringIOParameter::FromJson(const vsag::JsonType& json) {
    this->direct_read_ = false;
    ReadFilePath(json, "missing file_path parameter for uring_io", true);
    this->direct_read_ = ReadDirectReadOption(json);
}

bool
UringIOParameter::ReadDirectReadOption(const JsonType& json) {
    if (not json.Contains(IO_DIRECT_READ_KEY)) {
        return false;
    }
    const auto value = json[IO_DIRECT_READ_KEY];
    CHECK_ARGUMENT(value.IsBool(), "direct_read must be a boolean");
    return value.GetBool();
}

JsonType
UringIOParameter::ToJson() const {
    auto json = FileConfigToJson();
    json[IO_DIRECT_READ_KEY].SetBool(this->direct_read_);
    return json;
}
}  // namespace vsag
