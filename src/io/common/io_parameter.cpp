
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

#include <mutex>

#include "impl/logger/logger.h"
#include "inner_string_params.h"
#include "io/async_io/async_io_parameter.h"
#include "io/buffer_io/buffer_io_parameter.h"
#include "io/memory_block_io/memory_block_io_parameter.h"
#include "io/memory_io/memory_io_parameter.h"
#include "io/mmap_io/mmap_io_parameter.h"
#include "io/reader_io/reader_io_parameter.h"
#include "io/uring_io/uring_io_parameter.h"
#include "io/user_defined_io/user_defined_io_parameter.h"

namespace vsag {

namespace {

// Keep the recognized keys and their read/write policies together. Preserve the
// wire rule that a cache size is emitted only when the read cache is enabled.
struct IOCommonField {
    const char* key;
    const char* type_error;
    bool IOParameter::* flag{nullptr};
    uint64_t IOParameter::* size{nullptr};
};

const IOCommonField kIOCommonFields[] = {
    {READ_CACHE_ENABLED_KEY,
     "enable_read_cache must be a boolean",
     &IOParameter::enable_read_cache_},
    {READ_CACHE_TOTAL_CACHE_SIZE_KEY,
     "total_cache_size must be a non-negative integer",
     nullptr,
     &IOParameter::read_cache_total_size_},
    {IO_PREFETCH_HINT_KEY,
     "enable_prefetch_hint must be a boolean",
     &IOParameter::enable_prefetch_hint_},
};

bool
IsIOConfigKey(std::string_view key) {
    if (key == TYPE_KEY || key == IO_FILE_PATH_KEY || key == IO_DIRECT_READ_KEY ||
        key == IO_USER_DEFINED_IO_KEY) {
        return true;
    }
    for (const auto& field : kIOCommonFields) {
        if (key == field.key) {
            return true;
        }
    }
    return false;
}

struct IORegistration {
    std::string_view name;
    IOKind kind;
    IOParamPtr (*create)();
};

template <typename T>
IOParamPtr
CreateIOParameter() {
    return std::make_shared<T>();
}

const IORegistration*
FindIORegistration(std::string_view name) {
    static const IORegistration registrations[] = {
        {IO_TYPE_VALUE_MEMORY_IO, IOKind::MEMORY, CreateIOParameter<MemoryIOParameter>},
        {IO_TYPE_VALUE_BLOCK_MEMORY_IO,
         IOKind::BLOCK_MEMORY,
         CreateIOParameter<MemoryBlockIOParameter>},
        {IO_TYPE_VALUE_BUFFER_IO, IOKind::BUFFER, CreateIOParameter<BufferIOParameter>},
        {IO_TYPE_VALUE_ASYNC_IO, IOKind::ASYNC, CreateIOParameter<AsyncIOParameter>},
        {IO_TYPE_VALUE_URING_IO, IOKind::URING, CreateIOParameter<UringIOParameter>},
        {IO_TYPE_VALUE_MMAP_IO, IOKind::MMAP, CreateIOParameter<MMapIOParameter>},
        {IO_TYPE_VALUE_READER_IO, IOKind::READER, CreateIOParameter<ReaderIOParameter>},
        {IO_TYPE_VALUE_USER_DEFINED_IO,
         IOKind::USER_DEFINED,
         CreateIOParameter<UserDefinedIOParameter>},
    };
    for (const auto& registration : registrations) {
        if (registration.name == name) {
            return &registration;
        }
    }
    return nullptr;
}

}  // namespace

IOParamPtr
IOParameter::CreateDefault(const std::string& type_name) {
    JsonType json;
    json[TYPE_KEY].SetString(type_name);
    json[IO_FILE_PATH_KEY].SetString(DEFAULT_FILE_PATH_VALUE);
    auto io_parameter = GetIOParameterByJson(json);
    CHECK_ARGUMENT(io_parameter != nullptr, "unsupported io type: " + type_name);
    return io_parameter;
}

IOParamPtr
IOParameter::GetIOParameterByJson(const JsonType& json) {
    IOParamPtr io_ptr = nullptr;
    try {
        const auto* registration = FindIORegistration(Parameter::TryToParseType(json));
        if (registration == nullptr) {
            return nullptr;
        }
        // Mappers can set a recognized IO key before the backing implementation is selected.
        RejectUnknownParameterKeys(json, IsIOConfigKey, "IO configuration");
        if (registration->kind == IOKind::URING) {
            // Validate uring_io-specific keys even in fallback builds.
            // Preserve factory validation before the fallback warning and file-path parsing.
            UringIOParameter::ReadDirectReadOption(json);
#if !HAVE_LIBURING
            static std::once_flag warn_once;
            std::call_once(warn_once, []() {
                logger::warn(
                    "liburing is unavailable, uring_io is using its buffered fallback backend");
            });
#endif
        }
        io_ptr = registration->create();
        io_ptr->FromJson(json);
    } catch (std::invalid_argument& error) {
        return nullptr;
    }
    if (io_ptr != nullptr) {
        io_ptr->LoadCommonConfig(json);
    }
    return io_ptr;
}

void
IOParameter::LoadCommonConfig(const JsonType& json) {
    for (const auto& field : kIOCommonFields) {
        if (not json.Contains(field.key)) {
            continue;
        }
        const auto value = json[field.key];
        if (field.flag != nullptr) {
            CHECK_ARGUMENT(value.IsBool(), field.type_error);
            this->*field.flag = value.GetBool();
        } else {
            CHECK_ARGUMENT(value.IsNumberUnsigned(), field.type_error);
            this->*field.size = value.GetUint64();
        }
    }
}

void
IOParameter::AppendCommonConfig(JsonType& json) const {
    for (const auto& field : kIOCommonFields) {
        if (field.flag != nullptr) {
            if (this->*field.flag) {
                json[field.key].SetBool(true);
            }
        } else if (enable_read_cache_) {
            json[field.key].SetUint64(this->*field.size);
        }
    }
}

IOKind
IOParameter::KindFromName(std::string_view name) {
    const auto* registration = FindIORegistration(name);
    return registration == nullptr ? IOKind::UNKNOWN : registration->kind;
}

IOKind
IOParameter::Kind() const {
    return KindFromName(name_);
}

IOParameter::IOParameter(std::string name) : name_(std::move(name)) {
}

JsonType
IOParameter::CommonConfigToJson() const {
    JsonType json;
    json[TYPE_KEY].SetString(GetTypeName());
    AppendCommonConfig(json);
    return json;
}

void
FileIOParameter::ReadFilePath(const JsonType& json,
                              const char* missing_message,
                              bool strict_string) {
    CHECK_ARGUMENT(json.Contains(IO_FILE_PATH_KEY), missing_message);
    const auto value = json[IO_FILE_PATH_KEY];
    if (strict_string) {
        CHECK_ARGUMENT(value.IsString(), "file_path must be a string");
    }
    path_ = value.GetString();
}

JsonType
FileIOParameter::FileConfigToJson() const {
    auto json = CommonConfigToJson();
    json[IO_FILE_PATH_KEY].SetString(path_);
    return json;
}
}  // namespace vsag
