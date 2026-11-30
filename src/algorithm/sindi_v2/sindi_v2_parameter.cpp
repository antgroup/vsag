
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

#include "sindi_v2_parameter.h"

#include <fmt/format.h>

#include <limits>

#include "impl/logger/logger.h"
#include "inner_string_params.h"
#include "io/memory_block_io/memory_block_io_parameter.h"
#include "io/reader_io/reader_io_parameter.h"

namespace {

constexpr const char* SINDI_V2_TERM_IO_KEY = "term_io";
constexpr const char* SINDI_V2_RERANK_IO_KEY = "rerank_io";
constexpr const char* SINDI_V2_RERANK_LAYOUT_KEY = "rerank_layout";
constexpr const char* SINDI_V2_POSTING_CACHE_CAPACITY_KEY = "posting_cache_capacity_bytes";

}  // namespace

namespace vsag {

namespace {

const char* const kPostingCacheCapacityKey = SINDI_V2_POSTING_CACHE_CAPACITY_KEY;
const char* const kRerankLayoutKey = SINDI_V2_RERANK_LAYOUT_KEY;
const char* const kTermIOKey = SINDI_V2_TERM_IO_KEY;
const char* const kRerankIOKey = SINDI_V2_RERANK_IO_KEY;

bool
is_file_backed_io(const std::string& io_type_name) {
    return io_type_name == IO_TYPE_VALUE_MMAP_IO || io_type_name == IO_TYPE_VALUE_BUFFER_IO ||
           io_type_name == IO_TYPE_VALUE_ASYNC_IO;
}

uint32_t
parse_uint32(const JsonType& value, const char* name) {
    CHECK_ARGUMENT(value.IsNumberInteger(), fmt::format("{} must be an integer", name));
    uint64_t parsed = 0;
    if (value.IsNumberUnsigned()) {
        parsed = value.GetUint64();
    } else {
        const auto signed_value = value.GetInt();
        CHECK_ARGUMENT(signed_value >= 0, fmt::format("{} must be non-negative", name));
        parsed = static_cast<uint64_t>(signed_value);
    }
    CHECK_ARGUMENT(parsed <= std::numeric_limits<uint32_t>::max(),
                   fmt::format("{} exceeds uint32 range", name));
    return static_cast<uint32_t>(parsed);
}

bool
is_supported_term_io(const std::string& io_type_name) {
    return io_type_name == IO_TYPE_VALUE_MEMORY_IO || io_type_name == IO_TYPE_VALUE_READER_IO ||
           is_file_backed_io(io_type_name);
}

JsonType
get_rerank_io_json(const JsonType& json) {
    auto rerank_io_json = json[kRerankIOKey];
    auto rerank_io_type = Parameter::TryToParseType(rerank_io_json);
    if (is_file_backed_io(rerank_io_type) && not rerank_io_json.Contains(IO_FILE_PATH_KEY)) {
        CHECK_ARGUMENT(
            json.Contains(kTermIOKey) && json[kTermIOKey].Contains(IO_FILE_PATH_KEY),
            fmt::format("rerank_io type {} requires file_path when term_io.file_path is absent",
                        rerank_io_type));
        rerank_io_json[IO_FILE_PATH_KEY].SetString(json[kTermIOKey][IO_FILE_PATH_KEY].GetString() +
                                                   ".rerank");
    }
    return rerank_io_json;
}

}  // namespace

bool
SINDIV2Parameter::IsExternalBuildKey(std::string_view key) {
    return IsCommonSparseBuildKey(key) || key == kPostingCacheCapacityKey ||
           key == kRerankLayoutKey || key == kTermIOKey || key == kRerankIOKey;
}

void
SINDIV2Parameter::FromJson(const JsonType& json) {
    ReadTermIdLimit(json, parse_uint32);

    ReadDocumentPruning(json);

    SparseBuildParameters::FromJson(json);

    // Sparse indexes reset to their own default before applying an optional override.
    use_reorder = DEFAULT_USE_REORDER;
    ReadUseReorder(json);

    ReadValueQuantization(json, false);
    use_quantization = sparse_value_quant_type != SparseValueQuantizationType::FP32;

    ReadWindowOptions(json, parse_uint32);

    ReadTermRemapping(json);

    ReadRerankType(json, use_reorder);

    ReadDmqThreshold(json, false);

    ReadImmutable(json);

    if (json.Contains(kRerankLayoutKey)) {
        const auto layout_json = json[kRerankLayoutKey];
        CHECK_ARGUMENT(layout_json.IsNumberInteger(),
                       "SINDIV2 rerank_layout must be a non-negative integer");
        if (layout_json.IsNumberUnsigned()) {
            const auto layout = layout_json.GetUint64();
            CHECK_ARGUMENT(layout <= std::numeric_limits<uint32_t>::max(),
                           "SINDIV2 rerank_layout exceeds uint32 range");
            rerank_layout = static_cast<uint32_t>(layout);
        } else {
            const auto layout = layout_json.GetInt();
            CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
                layout >= 0 &&
                    static_cast<uint64_t>(layout) <= std::numeric_limits<uint32_t>::max(),
                "SINDIV2 rerank_layout must be in uint32 range");
            rerank_layout = static_cast<uint32_t>(layout);
        }
    } else {
        rerank_layout = 0;
    }

    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        use_reorder || rerank_layout == 0,
        "SINDIV2 rerank_layout requires use_reorder=true");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        rerank_type != SPARSE_RERANK_TYPE_DMQ8 || rerank_layout == 0,
        "SINDIV2 rerank_type=dmq8 requires rerank_layout=0");

    posting_cache_capacity_bytes = 0;
    if (json.Contains(kPostingCacheCapacityKey)) {
        const auto value = json[kPostingCacheCapacityKey];
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            value.IsNumberInteger() && (value.IsNumberUnsigned() || value.GetInt() >= 0),
            "posting_cache_capacity_bytes must be a non-negative integer");
        posting_cache_capacity_bytes = value.GetUint64();
    }

    if (json.Contains(kTermIOKey)) {
        term_io_parameter = IOParameter::GetIOParameterByJson(json[kTermIOKey]);
        CHECK_ARGUMENT(term_io_parameter != nullptr, "invalid term_io parameter");
    } else {
        term_io_parameter = std::make_shared<ReaderIOParameter>();
    }
    CHECK_ARGUMENT(
        is_supported_term_io(term_io_parameter->GetTypeName()),
        fmt::format("unsupported SINDIV2 term_io type: {}", term_io_parameter->GetTypeName()));

    if (json.Contains(kRerankIOKey)) {
        rerank_io_parameter = IOParameter::GetIOParameterByJson(get_rerank_io_json(json));
        CHECK_ARGUMENT(rerank_io_parameter != nullptr, "invalid rerank_io parameter");
        if (rerank_io_parameter->GetTypeName() == IO_TYPE_VALUE_MEMORY_IO) {
            rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
        }
    } else {
        rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    }
    if (is_file_backed_io(term_io_parameter->GetTypeName()) &&
        is_file_backed_io(rerank_io_parameter->GetTypeName())) {
        const auto term_io_json = term_io_parameter->ToJson();
        const auto rerank_io_json = rerank_io_parameter->ToJson();
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            not term_io_json.Contains(IO_FILE_PATH_KEY) ||
                not rerank_io_json.Contains(IO_FILE_PATH_KEY) ||
                term_io_json[IO_FILE_PATH_KEY].GetString() !=
                    rerank_io_json[IO_FILE_PATH_KEY].GetString(),
            "SINDIV2 term_io and rerank_io must use different file_path values");
    }
    CHECK_ARGUMENT(rerank_type != SPARSE_RERANK_TYPE_DMQ8 ||
                       rerank_io_parameter->GetTypeName() == IO_TYPE_VALUE_BLOCK_MEMORY_IO,
                   "SINDIV2 rerank_type=dmq8 only supports block_memory_io");
}

JsonType
SINDIV2Parameter::ToJson() const {
    JsonType json;
    SparseBuildParameters::ToJson(json);
    WriteBuildOptions(json);
    WriteUseReorder(json);
    json[kPostingCacheCapacityKey].SetUint64(posting_cache_capacity_bytes);
    json[kRerankLayoutKey].SetInt(rerank_layout);
    if (term_io_parameter != nullptr) {
        json[kTermIOKey].SetJson(term_io_parameter->ToJson());
    }
    if (rerank_io_parameter != nullptr) {
        json[kRerankIOKey].SetJson(rerank_io_parameter->ToJson());
    }
    return json;
}

bool
SINDIV2Parameter::CheckCompatibility(const vsag::ParamPtr& other) const {
    auto sindi_v2_param = std::dynamic_pointer_cast<SINDIV2Parameter>(other);
    if (sindi_v2_param == nullptr) {
        return false;
    }
    return CheckBuildCompatibility(
               *sindi_v2_param, use_reorder, sindi_v2_param->use_reorder, false) and
           rerank_layout == sindi_v2_param->rerank_layout;
}

void
SINDIV2SearchParameter::FromJson(const JsonType& json) {
    CHECK_ARGUMENT(json.Contains(INDEX_SINDI_V2),
                   fmt::format("parameters must contain {}", INDEX_SINDI_V2));
    const auto search_json = json[INDEX_SINDI_V2];
    RejectUnknownParameterKeys(
        search_json,
        [](std::string_view key) { return IsCommonSearchKey(key) || IsSparseSearchKey(key); },
        "sindi_v2 search");

    // Parse common search parameters (timeout_ms, factor, etc.)
    IndexSearchParameter::FromJson(search_json);

    SparseSearchParameters::FromJson(search_json, parse_uint32);

    WarnOnIgnoredHeapInsert(search_json, "SINDI_V2");
}
JsonType
SINDIV2SearchParameter::ToJson() const {
    JsonType json;
    json[INDEX_SINDI_V2].SetJson(JsonType());
    auto sv2_json = json[INDEX_SINDI_V2];
    SparseSearchParameters::ToJson(sv2_json);
    WriteCommonOptions(sv2_json);
    return json;
}

}  // namespace vsag
