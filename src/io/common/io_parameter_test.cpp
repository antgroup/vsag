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

#include "io/common/io_parameter.h"

#include <catch2/matchers/catch_matchers.hpp>

#include "inner_string_params.h"
#include "unittest.h"

using namespace vsag;

TEST_CASE("IOParameter maps profile names to stable kinds", "[ut][IOParameter]") {
    REQUIRE(IOParameter::KindFromName(IO_TYPE_VALUE_MEMORY_IO) == IOKind::MEMORY);
    REQUIRE(IOParameter::KindFromName(IO_TYPE_VALUE_BLOCK_MEMORY_IO) == IOKind::BLOCK_MEMORY);
    REQUIRE(IOParameter::KindFromName(IO_TYPE_VALUE_MMAP_IO) == IOKind::MMAP);
    REQUIRE(IOParameter::KindFromName(IO_TYPE_VALUE_BUFFER_IO) == IOKind::BUFFER);
    REQUIRE(IOParameter::KindFromName(IO_TYPE_VALUE_ASYNC_IO) == IOKind::ASYNC);
    REQUIRE(IOParameter::KindFromName(IO_TYPE_VALUE_URING_IO) == IOKind::URING);
    REQUIRE(IOParameter::KindFromName(IO_TYPE_VALUE_READER_IO) == IOKind::READER);
    REQUIRE(IOParameter::KindFromName("unknown_io") == IOKind::UNKNOWN);
}

TEST_CASE("IOParameter parses prefetch hint configuration", "[ut][IOParameter]") {
    JsonType json;
    json[TYPE_KEY].SetString(IO_TYPE_VALUE_BUFFER_IO);
    json[IO_FILE_PATH_KEY].SetString("./test");
    json[IO_PREFETCH_HINT_KEY].SetBool(true);

    auto parameter = IOParameter::GetIOParameterByJson(json);
    REQUIRE(parameter != nullptr);
    REQUIRE(parameter->enable_prefetch_hint_);
    REQUIRE(parameter->ToJson()[IO_PREFETCH_HINT_KEY].GetBool());
}

TEST_CASE("IOParameter rejects non-boolean prefetch hint configuration", "[ut][IOParameter]") {
    JsonType json;
    json[TYPE_KEY].SetString(IO_TYPE_VALUE_BUFFER_IO);
    json[IO_FILE_PATH_KEY].SetString("./test");
    json[IO_PREFETCH_HINT_KEY].SetString("true");

    REQUIRE_THROWS(IOParameter::GetIOParameterByJson(json));
}

TEST_CASE("IOParameter rejects misspelled configuration keys", "[ut][IOParameter]") {
    auto json = JsonType::Parse(R"({"type":"buffer_io","file_path":"./test"})");
    REQUIRE(IOParameter::GetIOParameterByJson(json) != nullptr);
    json["enable_prefech_hint"].SetBool(true);
    REQUIRE_THROWS_WITH(IOParameter::GetIOParameterByJson(json),
                        "unknown parameter for IO configuration: enable_prefech_hint");
}

TEST_CASE("IO common options survive a factory round trip", "[ut][IOParameter]") {
    for (const auto* type : {IO_TYPE_VALUE_MEMORY_IO, IO_TYPE_VALUE_BUFFER_IO}) {
        CAPTURE(type);
        for (bool cache_enabled : {false, true}) {
            CAPTURE(cache_enabled);
            constexpr uint64_t cache_size = 8192;
            JsonType input;
            input[TYPE_KEY].SetString(type);
            input[IO_FILE_PATH_KEY].SetString("./test");
            input[READ_CACHE_ENABLED_KEY].SetBool(cache_enabled);
            input[READ_CACHE_TOTAL_CACHE_SIZE_KEY].SetUint64(cache_size);
            input[IO_PREFETCH_HINT_KEY].SetBool(true);

            const auto original = IOParameter::GetIOParameterByJson(input);
            REQUIRE(original != nullptr);
            REQUIRE(original->read_cache_total_size_ == cache_size);
            const auto output = original->ToJson();
            REQUIRE(output.Contains(READ_CACHE_ENABLED_KEY) == cache_enabled);
            REQUIRE(output.Contains(READ_CACHE_TOTAL_CACHE_SIZE_KEY) == cache_enabled);

            const auto restored = IOParameter::GetIOParameterByJson(output);
            REQUIRE(restored != nullptr);
            REQUIRE(restored->Kind() == original->Kind());
            REQUIRE(restored->enable_prefetch_hint_);
            REQUIRE(restored->enable_read_cache_ == cache_enabled);
            if (cache_enabled) {
                REQUIRE(restored->read_cache_total_size_ == cache_size);
            }
            REQUIRE(restored->ToJson().Dump() == output.Dump());
        }
    }
}
