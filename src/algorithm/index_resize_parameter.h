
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

#include <cstdint>
#include <string_view>

#include "inner_string_params.h"
#include "parameter.h"

namespace vsag {

class IndexResizeParameter {
public:
    uint64_t resize_increase_count_bit{DEFAULT_RESIZE_INCREASE_COUNT_BIT};

    static bool
    MapExternalResizeOption(std::string_view key, const JsonType& value, JsonType& json) {
        if (key != ResizeKey()) {
            return false;
        }
        json[ResizeKey()].SetJson(value);
        return true;
    }

protected:
    void
    ReadResizeParameter(const JsonType& json) {
        if (json.Contains(ResizeKey())) {
            CHECK_ARGUMENT(json[ResizeKey()].IsNumberInteger(),
                           "resize_increase_count_bit must be an integer (log2 of slot count)");
            CHECK_ARGUMENT(
                json[ResizeKey()].IsNumberUnsigned(),
                "resize_increase_count_bit must be in range [1, 31] (log2 of slot count)");
            this->resize_increase_count_bit = json[ResizeKey()].GetUint64();
            CHECK_ARGUMENT(
                this->resize_increase_count_bit >= MIN_RESIZE_INCREASE_COUNT_BIT,
                fmt::format(
                    "resize_increase_count_bit must be in range [{}, {}] (log2 of slot count)",
                    MIN_RESIZE_INCREASE_COUNT_BIT,
                    MAX_RESIZE_INCREASE_COUNT_BIT));
            CHECK_ARGUMENT(
                this->resize_increase_count_bit <= MAX_RESIZE_INCREASE_COUNT_BIT,
                fmt::format(
                    "resize_increase_count_bit must be in range [{}, {}] (log2 of slot count)",
                    MIN_RESIZE_INCREASE_COUNT_BIT,
                    MAX_RESIZE_INCREASE_COUNT_BIT));
        }
    }

    void
    WriteResizeParameter(JsonType& json) const {
        json[ResizeKey()].SetUint64(resize_increase_count_bit);
    }

private:
    static const char*
    ResizeKey() {
        return RESIZE_INCREASE_COUNT_BIT;
    }
};

}  // namespace vsag
