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

#include "index_inspector.h"

#include <exception>
#include <fstream>
#include <optional>
#include <string>
#include <utility>

#include "factory/stored_param_index_creator.h"
#include "impl/logger/logger.h"
#include "inner_string_params.h"
#include "storage/serialization.h"
#include "storage/stream_reader.h"
#include "vsag/engine.h"
#include "vsag/factory.h"
#include "vsag/resource.h"
#include "vsag_exception.h"

namespace vsag {

namespace {

/// Footer metadata key marking a multi-vector (WARP) file, which is stored as BruteForce.
constexpr const char* MULTI_VECTOR_KEY = "is_multi_vector";

/// Build parameter keys read by the inspector.
constexpr const char* DTYPE_KEY = "dtype";
constexpr const char* METRIC_TYPE_KEY = "metric_type";
constexpr const char* METRIC_KEY = "metric";
constexpr const char* SPARSE_DIM_KEY = "sparse_dim";

/// Result of looking at one JSON field without reading it.
enum class FieldState {
    /// The key is not present in the object.
    ABSENT,
    /// The key is present with the expected type.
    VALID,
    /// The key is present with an unexpected type; reading it would throw.
    INVALID_TYPE,
};

FieldState
string_field_state(const JsonType& object, const std::string& key) {
    if (not object.Contains(key)) {
        return FieldState::ABSENT;
    }
    return object[key].IsString() ? FieldState::VALID : FieldState::INVALID_TYPE;
}

FieldState
integer_field_state(const JsonType& object, const std::string& key) {
    if (not object.Contains(key)) {
        return FieldState::ABSENT;
    }
    return object[key].IsNumberInteger() ? FieldState::VALID : FieldState::INVALID_TYPE;
}

bool
is_sparse_build_param(const JsonType& params) {
    return string_field_state(params, DTYPE_KEY) == FieldState::VALID and
           params[DTYPE_KEY].GetString() == DATATYPE_SPARSE;
}

bool
is_sindi_inner_param(const JsonType& params) {
    return params.Contains(SPARSE_TERM_ID_LIMIT) || params.Contains(SPARSE_DOC_PRUNE_RATIO) ||
           params.Contains(USE_QUANTIZATION) || params.Contains(SPARSE_REMAP_TERM_IDS);
}

bool
is_sindi_v2_inner_param(const JsonType& params) {
    return params.Contains("term_io") || params.Contains("rerank_layout");
}

std::string
metric_type_to_string(MetricType type) {
    switch (type) {
        case MetricType::METRIC_TYPE_L2SQR:
            return METRIC_L2;
        case MetricType::METRIC_TYPE_IP:
            return METRIC_IP;
        case MetricType::METRIC_TYPE_COSINE:
            return METRIC_COSINE;
        case MetricType::METRIC_TYPE_HAMMING:
            return METRIC_HAMMING;
        default:
            return "unknown";
    }
}

bool
data_type_from_string(const std::string& value, DataTypes& data_type) {
    if (value == DATATYPE_FLOAT32 || value == "fp32" || value == "float") {
        data_type = DataTypes::DATA_TYPE_FLOAT;
    } else if (value == DATATYPE_FLOAT16 || value == "fp16") {
        data_type = DataTypes::DATA_TYPE_FP16;
    } else if (value == DATATYPE_BFLOAT16 || value == "bf16") {
        data_type = DataTypes::DATA_TYPE_BF16;
    } else if (value == DATATYPE_INT8) {
        data_type = DataTypes::DATA_TYPE_INT8;
    } else if (value == DATATYPE_SPARSE) {
        data_type = DataTypes::DATA_TYPE_SPARSE;
    } else if (value == DATATYPE_BINARY) {
        data_type = DataTypes::DATA_TYPE_BINARY;
    } else {
        return false;
    }
    return true;
}

bool
metric_type_from_string(const std::string& value, MetricType& metric_type) {
    if (value == METRIC_L2) {
        metric_type = MetricType::METRIC_TYPE_L2SQR;
    } else if (value == METRIC_IP) {
        metric_type = MetricType::METRIC_TYPE_IP;
    } else if (value == METRIC_COSINE) {
        metric_type = MetricType::METRIC_TYPE_COSINE;
    } else if (value == METRIC_HAMMING) {
        metric_type = MetricType::METRIC_TYPE_HAMMING;
    } else {
        return false;
    }
    return true;
}

bool
is_data_type_valid(int64_t value) {
    return value >= static_cast<int64_t>(DataTypes::DATA_TYPE_FLOAT) and
           value <= static_cast<int64_t>(DataTypes::DATA_TYPE_BINARY);
}

bool
is_metric_type_valid(int64_t value) {
    return value >= static_cast<int64_t>(MetricType::METRIC_TYPE_L2SQR) and
           value <= static_cast<int64_t>(MetricType::METRIC_TYPE_HAMMING);
}

/// Sparse indexes only store sparse vectors and are always searched with the inner product, so
/// their data type and metric follow from the index definition instead of the file metadata.
/// The factory needs a positive dim for every non-sparse dtype, including float32, float16 or
/// bfloat16 values in a sparse index.
bool
has_factory_dim(const IndexFileInfo& info) {
    return info.data_type == DataTypes::DATA_TYPE_SPARSE or (info.has_dim and info.dim > 0);
}

bool
is_sparse_index(const std::string& index_name) {
    return index_name == INDEX_SINDI or index_name == INDEX_SINDI_V2;
}

/// Reads an optional string build parameter, reporting a type mismatch instead of throwing.
/// An empty string means the key is absent.
tl::expected<std::string, Error>
read_string_param(const JsonType& params, const std::string& key) {
    auto state = string_field_state(params, key);
    if (state == FieldState::INVALID_TYPE) {
        return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                    "\"" + key + "\" in the build parameters must be a string"));
    }
    if (state == FieldState::ABSENT) {
        return std::string{};
    }
    return params[key].GetString();
}

/// Reads an optional integer build parameter, reporting a type mismatch instead of throwing.
/// An empty optional means the key is absent.
tl::expected<std::optional<int64_t>, Error>
read_integer_param(const JsonType& params, const std::string& key) {
    auto state = integer_field_state(params, key);
    if (state == FieldState::INVALID_TYPE) {
        return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                    "\"" + key + "\" in the build parameters must be an integer"));
    }
    if (state == FieldState::ABSENT) {
        return std::optional<int64_t>{};
    }
    return std::optional<int64_t>{params[key].GetInt()};
}

std::string
infer_index_name_impl(const JsonType& params) {
    if (string_field_state(params, TYPE_KEY) == FieldState::VALID) {
        return params[TYPE_KEY].GetString();
    }
    if (is_sparse_build_param(params)) {
        if (params.Contains(INDEX_PARAM) && is_sindi_v2_inner_param(params[INDEX_PARAM])) {
            return INDEX_SINDI_V2;
        }
        return INDEX_SINDI;
    }
    if (params.Contains(INDEX_PARAM)) {
        auto index_param = params[INDEX_PARAM];
        if (string_field_state(index_param, TYPE_KEY) == FieldState::VALID) {
            return index_param[TYPE_KEY].GetString();
        }
        if (index_param.Contains("base_quantization_type") ||
            index_param.Contains("index_min_size")) {
            return INDEX_PYRAMID;
        }
        if (is_sindi_v2_inner_param(index_param)) {
            return INDEX_SINDI_V2;
        }
        if (is_sindi_inner_param(index_param)) {
            return INDEX_SINDI;
        }
    }
    return "";
}

tl::expected<void, Error>
inspect_with_override(IndexFileInfo& info,
                      const JsonType& basic_info,
                      const std::string& build_param_override);

tl::expected<void, Error>
inspect_footer_metadata(IndexFileInfo& info, const JsonType& basic_info);

/// Body of IndexInspector::Inspect(); the caller turns escaping exceptions into error values.
/// `owning_basic_info` receives a deep copy of the footer basic_info while the footer is still
/// alive, because Metadata::Get() hands out a non-owning view into the footer.
tl::expected<IndexFileInfo, Error>
inspect_impl(std::istream& in,
             const std::string& build_param_override,
             JsonType& owning_basic_info);

/// One inspection: the public description plus the footer metadata needed to rebuild the index.
struct Inspection {
    IndexFileInfo info;
    JsonType basic_info;
};

ErrorType
inspect_error_type(const std::string& build_param_override) {
    return build_param_override.empty() ? ErrorType::INVALID_BINARY : ErrorType::INVALID_ARGUMENT;
}

/// Reads the footer of `in` into `inspection`. On failure `inspection.basic_info` still reports
/// whether an owning copy of the footer metadata could be recovered. Never throws.
tl::expected<void, Error>
inspect_stream(std::istream& in, const std::string& build_param_override, Inspection& inspection) {
    try {
        auto info = inspect_impl(in, build_param_override, inspection.basic_info);
        if (not info.has_value()) {
            return tl::unexpected(info.error());
        }
        inspection.info = std::move(info.value());
        return {};
    } catch (const std::exception& e) {
        return tl::unexpected(Error(inspect_error_type(build_param_override),
                                    std::string("failed to inspect the index file: ") + e.what()));
    } catch (...) {
        return tl::unexpected(Error(inspect_error_type(build_param_override),
                                    "failed to inspect the index file: unknown error"));
    }
}

}  // namespace

std::string
IndexInspector::InferIndexName(const JsonType& params) {
    // Public entry point: a malformed object reports an empty name instead of throwing.
    try {
        return infer_index_name_impl(params);
    } catch (...) {
        return "";
    }
}

std::string
IndexFileInfo::ToJson() const {
    JsonType json;
    json["index_name"].SetString(index_name);
    json["build_params"].SetString(build_params);
    json["inner_params"].SetString(inner_params);
    if (has_dim) {
        json["dim"].SetInt64(dim);
    } else {
        json["dim"].SetJson(JsonType());
    }
    if (has_extra_info_size) {
        json["extra_info_size"].SetInt64(extra_info_size);
    } else {
        json["extra_info_size"].SetJson(JsonType());
    }
    if (has_data_type) {
        json["data_type"].SetString(ToString(data_type));
    } else {
        json["data_type"].SetJson(JsonType());
    }
    if (has_metric_type) {
        json["metric_type"].SetString(metric_type_to_string(metric_type));
    } else {
        json["metric_type"].SetJson(JsonType());
    }
    if (vsag_version.empty()) {
        json["vsag_version"].SetJson(JsonType());
    } else {
        json["vsag_version"].SetString(vsag_version);
    }
    json["has_footer"].SetBool(has_footer);
    json["from_override"].SetBool(from_override);
    json["metadata_complete"].SetBool(metadata_complete);
    return json.Dump();
}

tl::expected<IndexFileInfo, Error>
IndexInspector::Inspect(std::istream& in, const std::string& build_param_override) {
    // The implementation reads the footer and the build parameters with explicit type checks, but
    // this is a public entry point: keep a safety net so no exception reaches the caller.
    Inspection inspection;
    auto status = inspect_stream(in, build_param_override, inspection);
    if (not status.has_value()) {
        return tl::unexpected(status.error());
    }
    return std::move(inspection.info);
}

namespace {

/// Stream reader that treats the caller's initial stream position as offset 0, so the footer can
/// be located in a stream that is positioned past the beginning (for example an index embedded in
/// a larger container). IOStreamReader cannot be used for that: it reports Length() relative to
/// the initial position but resolves Seek() offsets from the beginning of the stream.
class OffsetStreamReader : public StreamReader {
public:
    explicit OffsetStreamReader(std::istream& stream) : stream_(stream) {
        const auto start = stream_.tellg();
        stream_.seekg(0, std::ios::end);
        const auto end = stream_.tellg();
        stream_.clear();
        // A failed tellg() reports -1, and a stream can be positioned past its end; either way
        // there is no index to read from the initial position.
        if (start == std::streampos(-1) or end == std::streampos(-1) or end < start) {
            throw VsagException(ErrorType::INVALID_BINARY,
                                "the stream position is not inside the stream");
        }
        start_offset_ = static_cast<int64_t>(start);
        length_ = static_cast<uint64_t>(static_cast<int64_t>(end) - start_offset_);
        stream_.seekg(start, std::ios::beg);
    }

    void
    Read(char* data, uint64_t size) override {
        stream_.read(data, static_cast<std::streamsize>(size));
        if (stream_.fail()) {
            throw VsagException(ErrorType::READ_ERROR,
                                fmt::format("Attempted to read: {} bytes. Remaining content size: "
                                            "{} bytes.",
                                            size,
                                            stream_.gcount()));
        }
        io_count_++;
    }

    void
    Seek(uint64_t cursor) override {
        stream_.clear();
        stream_.seekg(start_offset_ + static_cast<int64_t>(cursor), std::ios::beg);
    }

    [[nodiscard]] uint64_t
    GetCursor() const override {
        const auto cursor = static_cast<int64_t>(stream_.tellg());
        return cursor <= start_offset_ ? 0 : static_cast<uint64_t>(cursor - start_offset_);
    }

private:
    std::istream& stream_;
    int64_t start_offset_{0};
};

/// Moves the caller's stream back to where it was when Inspect() was called, on success and on
/// failure, and leaves the stream in a readable state.
class StreamPositionGuard {
public:
    explicit StreamPositionGuard(std::istream& stream)
        : stream_(stream), position_(stream.tellg()) {
    }

    ~StreamPositionGuard() {
        // A stream with exceptions enabled may throw here; the destructor must not, or the
        // never-throwing Inspect() would terminate the process.
        try {
            stream_.clear();
            if (position_ != std::streampos(-1)) {
                stream_.seekg(position_, std::ios::beg);
            }
            stream_.clear();
        } catch (...) {
            logger::warn("failed to restore the stream position after inspecting the index");
        }
    }

    StreamPositionGuard(const StreamPositionGuard&) = delete;
    StreamPositionGuard&
    operator=(const StreamPositionGuard&) = delete;

private:
    std::istream& stream_;
    std::streampos position_;
};

tl::expected<IndexFileInfo, Error>
inspect_impl(std::istream& in,
             const std::string& build_param_override,
             JsonType& owning_basic_info) {
    IndexFileInfo info;
    FooterPtr footer{nullptr};
    StreamPositionGuard position_guard(in);
    try {
        OffsetStreamReader reader(in);
        footer = Footer::Parse(reader);
    } catch (const std::exception&) {
        // A damaged tail must be treated as "no footer" instead of an exception.
        footer = nullptr;
    }
    info.has_footer = footer != nullptr;

    JsonType basic_info;
    if (footer != nullptr) {
        auto metadata = footer->GetMetadata();
        if (metadata != nullptr) {
            basic_info = metadata->Get(BASIC_INFO);
            JsonType version = metadata->Get(FOOTER_VERSION_KEY);
            if (version.IsString()) {
                info.vsag_version = version.GetString();
            }
        }
    }
    // Copy the footer metadata out before the footer goes away: Metadata::Get() returns a
    // non-owning view of the footer JSON, so LoadFile() could not use it after this returns.
    if (basic_info.IsObject()) {
        owning_basic_info = basic_info;
    }

    if (not build_param_override.empty()) {
        auto status = inspect_with_override(info, basic_info, build_param_override);
        if (not status.has_value()) {
            return tl::unexpected(status.error());
        }
        return info;
    }
    auto status = inspect_footer_metadata(info, basic_info);
    if (not status.has_value()) {
        return tl::unexpected(status.error());
    }
    return info;
}

/// Reads an optional integer from the file metadata. A present but mistyped value means the file
/// is damaged, so it maps to INVALID_BINARY rather than to a caller error.
tl::expected<std::optional<int64_t>, Error>
read_footer_integer(const JsonType& metadata, const std::string& key) {
    auto state = integer_field_state(metadata, key);
    if (state == FieldState::INVALID_TYPE) {
        return tl::unexpected(Error(ErrorType::INVALID_BINARY,
                                    "\"" + key + "\" in the file metadata must be an integer"));
    }
    if (state == FieldState::ABSENT) {
        return std::optional<int64_t>{};
    }
    return std::optional<int64_t>{metadata[key].GetInt()};
}

/// True when the footer stores the common fields CreateIndexFromStoredParameters() rebuilds an
/// index from. Footers written before those fields were persisted leave them out, even though the
/// inspector can still resolve the data type and the metric from the index type.
bool
has_stored_common_fields(const JsonType& basic_info) {
    return basic_info.Contains("data_type") and basic_info.Contains(METRIC_KEY) and
           basic_info.Contains(DIM);
}

/// Logs dimension, data type and metric, spelling out the fields the file metadata (or the
/// override) did not provide instead of printing a placeholder value as if it were real.
void
log_resolved_fields(const IndexFileInfo& info) {
    logger::info("index dim: {}", info.has_dim ? std::to_string(info.dim) : std::string("unknown"));
    logger::info("index data type: {}",
                 info.has_data_type ? ToString(info.data_type) : std::string("unknown"));
    logger::info(
        "index metric: {}",
        info.has_metric_type ? metric_type_to_string(info.metric_type) : std::string("unknown"));
}

/// Index name implied by the footer metadata, where `inner_params` is the parsed footer
/// index_param (nullptr when the file records no usable inner parameters). Both the footer-only
/// inspection and the override path use this one rule:
///  - the inner parameters carry the real "type" (for example "hgraph");
///  - the multi-vector flag marks a WARP file, which is stored as BruteForce and cannot be told
///    apart from it otherwise, so it wins over the inner type;
///  - metadata written without a nested type is recognized by the metadata itself, then by the
///    inner parameter markers.
/// A mistyped "is_multi_vector" means the file is damaged, so it maps to INVALID_BINARY like the
/// other footer fields. Never throws.
tl::expected<std::string, Error>
footer_index_name(const JsonType& basic_info, const JsonType* inner_params) {
    auto index_name =
        inner_params == nullptr ? std::string{} : IndexInspector::InferIndexName(*inner_params);
    if (basic_info.Contains(MULTI_VECTOR_KEY)) {
        if (not basic_info[MULTI_VECTOR_KEY].IsBool()) {
            return tl::unexpected(Error(ErrorType::INVALID_BINARY,
                                        "\"is_multi_vector\" in the file metadata must be a "
                                        "boolean"));
        }
        if (basic_info[MULTI_VECTOR_KEY].GetBool()) {
            index_name = INDEX_WARP;
        }
    }
    if (index_name.empty()) {
        index_name = IndexInspector::InferIndexName(basic_info);
    }
    if (index_name.empty() and inner_params != nullptr) {
        // Sparse and Pyramid footers only carry the raw inner parameters, so the markers that
        // normally sit inside a nested "index_param" object live at the top level here.
        if (inner_params->Contains("base_quantization_type") or
            inner_params->Contains("index_min_size")) {
            index_name = INDEX_PYRAMID;
        } else if (is_sindi_v2_inner_param(*inner_params)) {
            index_name = INDEX_SINDI_V2;
        } else if (is_sindi_inner_param(*inner_params)) {
            index_name = INDEX_SINDI;
        }
    }
    return index_name;
}

/// Index name the caller spelled out in the override: the top-level "type" or index_param.type.
/// An empty string means the override does not name the index itself. A value that is present but
/// not a string is a caller error rather than a value to ignore, because the footer would
/// otherwise silently decide the type.
tl::expected<std::string, Error>
explicit_index_name(const JsonType& params) {
    const auto type_state = string_field_state(params, TYPE_KEY);
    if (type_state == FieldState::INVALID_TYPE) {
        return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                    "\"type\" in the build parameters must be a string"));
    }
    if (type_state == FieldState::VALID) {
        return params[TYPE_KEY].GetString();
    }
    if (not params.Contains(INDEX_PARAM)) {
        return std::string{};
    }
    auto index_param = params[INDEX_PARAM];
    if (not index_param.IsObject()) {
        return std::string{};
    }
    const auto inner_type_state = string_field_state(index_param, TYPE_KEY);
    if (inner_type_state == FieldState::INVALID_TYPE) {
        return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                    "\"index_param.type\" in the build parameters must be a "
                                    "string"));
    }
    if (inner_type_state == FieldState::VALID) {
        return index_param[TYPE_KEY].GetString();
    }
    return std::string{};
}

/// Index name recorded by the footer, resolved by footer_index_name() so an override that omits
/// the type reopens the same index the footer describes (including a WARP file). An empty string
/// means the footer does not record a usable index type.
tl::expected<std::string, Error>
footer_recorded_index_name(const JsonType& basic_info) {
    if (not basic_info.IsObject()) {
        return std::string{};
    }
    JsonType inner_params;
    const JsonType* parsed_inner_params = nullptr;
    if (string_field_state(basic_info, INDEX_PARAM) == FieldState::VALID) {
        inner_params = JsonType::Parse(basic_info[INDEX_PARAM].GetString(), false);
        if (not inner_params.IsDiscarded() and inner_params.IsObject()) {
            parsed_inner_params = &inner_params;
        }
    }
    return footer_index_name(basic_info, parsed_inner_params);
}

/// The type of the index the file was written by, in decreasing order of confidence: what the
/// override spells out, what the footer recorded, then what the override's parameters imply. A
/// caller can therefore pass the same build parameter it used for Factory::CreateIndex(), which
/// does not repeat the type, and still reopen a file that has a footer.
tl::expected<std::string, Error>
resolve_index_name(const JsonType& params, const JsonType& basic_info) {
    auto explicit_name = explicit_index_name(params);
    if (not explicit_name.has_value()) {
        return tl::unexpected(explicit_name.error());
    }
    if (not explicit_name.value().empty()) {
        return explicit_name.value();
    }
    auto footer_name = footer_recorded_index_name(basic_info);
    if (not footer_name.has_value()) {
        return tl::unexpected(footer_name.error());
    }
    if (not footer_name.value().empty()) {
        return footer_name.value();
    }
    return IndexInspector::InferIndexName(params);
}

tl::expected<void, Error>
inspect_with_override(IndexFileInfo& info,
                      const JsonType& basic_info,
                      const std::string& build_param_override) {
    auto parsed = JsonType::Parse(build_param_override, false);
    if (parsed.IsDiscarded() or not parsed.IsObject()) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  "failed to parse the given build parameters: " + build_param_override));
    }
    auto index_name_result = resolve_index_name(parsed, basic_info);
    if (not index_name_result.has_value()) {
        return tl::unexpected(index_name_result.error());
    }
    info.index_name = std::move(index_name_result.value());
    if (info.index_name.empty()) {
        return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                    "cannot infer the index type from the given build "
                                    "parameters"));
    }
    info.build_params = parsed.Dump();
    info.from_override = true;

    // The override replaces the footer, so every field is read with an explicit type check: a
    // mistyped value returns an error instead of throwing out of Inspect().
    auto dtype_result = read_string_param(parsed, DTYPE_KEY);
    if (not dtype_result.has_value()) {
        return tl::unexpected(dtype_result.error());
    }
    if (not dtype_result.value().empty()) {
        DataTypes parsed_type = info.data_type;
        if (not data_type_from_string(dtype_result.value(), parsed_type)) {
            return tl::unexpected(
                Error(ErrorType::INVALID_ARGUMENT,
                      "unsupported data type in the build parameters: " + dtype_result.value()));
        }
        info.data_type = parsed_type;
        info.has_data_type = true;
    }

    auto dim_result = read_integer_param(parsed, DIM);
    if (not dim_result.has_value()) {
        return tl::unexpected(dim_result.error());
    }
    const auto dim_value = dim_result.value();
    if (dim_value.has_value() and *dim_value < 0) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT, "dim in the build parameters must be non-negative"));
    }
    auto extra_info_result = read_integer_param(parsed, EXTRA_INFO_SIZE);
    if (not extra_info_result.has_value()) {
        return tl::unexpected(extra_info_result.error());
    }
    const auto maybe_extra_info_size = extra_info_result.value();
    if (maybe_extra_info_size.has_value() and *maybe_extra_info_size < 0) {
        return tl::unexpected(
            Error(ErrorType::INVALID_ARGUMENT,
                  "extra_info_size in the build parameters must be non-negative"));
    }

    if (is_sparse_index(info.index_name) or info.data_type == DataTypes::DATA_TYPE_SPARSE) {
        // Sparse indexes are inner-product only and store sparse vectors exclusively, so a
        // dense data type or a non-inner-product metric contradicts the index itself instead of
        // refining it. SINDI and SINDI_V2 also accept a value type (float32, float16 or bfloat16)
        // as dtype for their sparse vectors; that dtype is kept, and the factory then requires dim
        // as for dense data.
        const bool typed_values = info.has_data_type and is_sparse_index(info.index_name) and
                                  (info.data_type == DataTypes::DATA_TYPE_FLOAT or
                                   info.data_type == DataTypes::DATA_TYPE_FP16 or
                                   info.data_type == DataTypes::DATA_TYPE_BF16);
        if (info.has_data_type and info.data_type != DataTypes::DATA_TYPE_SPARSE and
            not typed_values) {
            return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                        "sparse indexes require dtype sparse, float32, "
                                        "float16 or bfloat16, but the build parameters say " +
                                            dtype_result.value()));
        }
        std::string metric_key;
        if (string_field_state(parsed, METRIC_TYPE_KEY) != FieldState::ABSENT) {
            metric_key = METRIC_TYPE_KEY;
        } else if (string_field_state(parsed, METRIC_KEY) != FieldState::ABSENT) {
            metric_key = METRIC_KEY;
        }
        if (not metric_key.empty()) {
            auto metric_result = read_string_param(parsed, metric_key);
            if (not metric_result.has_value()) {
                return tl::unexpected(metric_result.error());
            }
            MetricType parsed_metric = MetricType::METRIC_TYPE_IP;
            if (not metric_type_from_string(metric_result.value(), parsed_metric)) {
                return tl::unexpected(Error(
                    ErrorType::INVALID_ARGUMENT,
                    "unsupported metric type in the build parameters: " + metric_result.value()));
            }
            if (parsed_metric != MetricType::METRIC_TYPE_IP) {
                return tl::unexpected(
                    Error(ErrorType::INVALID_ARGUMENT,
                          "sparse indexes require the ip metric, but the build parameters say " +
                              metric_result.value()));
            }
        }
        // Sparse indexes are searched by term and have no dense dimension, so dim is reported only
        // when the caller spelled one out (as "dim" or as "sparse_dim").
        if (not typed_values) {
            info.data_type = DataTypes::DATA_TYPE_SPARSE;
        }
        info.metric_type = MetricType::METRIC_TYPE_IP;
        if (maybe_extra_info_size.has_value()) {
            info.extra_info_size = *maybe_extra_info_size;
        }
        info.has_data_type = true;
        info.has_metric_type = true;
        auto sparse_dim_result = read_integer_param(parsed, SPARSE_DIM_KEY);
        if (not sparse_dim_result.has_value()) {
            return tl::unexpected(sparse_dim_result.error());
        }
        const auto sparse_dim_value = sparse_dim_result.value();
        if (sparse_dim_value.has_value() and *sparse_dim_value < 0) {
            return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                        "sparse_dim in the build parameters must be non-negative"));
        }
        if (dim_value.has_value()) {
            info.dim = *dim_value;
            info.has_dim = true;
        } else if (sparse_dim_value.has_value()) {
            info.dim = *sparse_dim_value;
            info.has_dim = true;
        }
    } else {
        info.metric_type = MetricType::METRIC_TYPE_L2SQR;
        std::string metric_key;
        if (string_field_state(parsed, METRIC_TYPE_KEY) != FieldState::ABSENT) {
            metric_key = METRIC_TYPE_KEY;
        } else if (string_field_state(parsed, METRIC_KEY) != FieldState::ABSENT) {
            metric_key = METRIC_KEY;
        }
        if (not metric_key.empty()) {
            auto metric_result = read_string_param(parsed, metric_key);
            if (not metric_result.has_value()) {
                return tl::unexpected(metric_result.error());
            }
            MetricType parsed_metric = info.metric_type;
            if (not metric_type_from_string(metric_result.value(), parsed_metric)) {
                return tl::unexpected(Error(
                    ErrorType::INVALID_ARGUMENT,
                    "unsupported metric type in the build parameters: " + metric_result.value()));
            }
            info.metric_type = parsed_metric;
            info.has_metric_type = true;
        }
        if (dim_value.has_value()) {
            info.dim = *dim_value;
            info.has_dim = true;
        }
        if (maybe_extra_info_size.has_value()) {
            info.extra_info_size = *maybe_extra_info_size;
        }
    }

    if (info.has_footer) {
        if (string_field_state(basic_info, INDEX_PARAM) == FieldState::INVALID_TYPE) {
            return tl::unexpected(Error(ErrorType::INVALID_BINARY,
                                        "\"index_param\" in the file metadata must be a "
                                        "string"));
        }
        if (string_field_state(basic_info, INDEX_PARAM) == FieldState::VALID) {
            info.inner_params = basic_info[INDEX_PARAM].GetString();
        }
    }

    // The caller's build parameters define the index completely, and the factory treats a missing
    // extra_info_size as 0.
    info.has_extra_info_size = true;
    info.metadata_complete = info.has_data_type and info.has_metric_type and has_factory_dim(info);

    // Write the resolved values back in the form Factory::CreateIndex accepts: dtype aliases such
    // as "fp32" become canonical, a metric given under the legacy "metric" key is also written as
    // "metric_type", and the implied sparse dtype and ip metric are spelled out.
    if (info.has_data_type) {
        parsed[DTYPE_KEY].SetString(ToString(info.data_type));
    }
    if (info.has_metric_type) {
        parsed[METRIC_TYPE_KEY].SetString(metric_type_to_string(info.metric_type));
    }
    // The factory requires dim for every non-sparse dtype, including typed values in a
    // sparse index whose dimension was given only as sparse_dim.
    if (info.has_dim and info.data_type != DataTypes::DATA_TYPE_SPARSE) {
        parsed[DIM].SetInt64(info.dim);
    }
    info.build_params = parsed.Dump();

    logger::info("index name (from explicit build_param): {}", info.index_name);
    log_resolved_fields(info);
    logger::info("metadata complete: {}", info.metadata_complete);
    logger::info("footer present: {}", info.has_footer);
    return {};
}

tl::expected<void, Error>
inspect_footer_metadata(IndexFileInfo& info, const JsonType& basic_info) {
    if (not info.has_footer) {
        return tl::unexpected(Error(ErrorType::INVALID_BINARY,
                                    "index file has no footer; pass explicit build parameters"));
    }
    if (not basic_info.Contains(INDEX_PARAM)) {
        return tl::unexpected(Error(ErrorType::INVALID_BINARY,
                                    "index parameters are missing from the file metadata"));
    }
    if (string_field_state(basic_info, INDEX_PARAM) != FieldState::VALID) {
        return tl::unexpected(Error(ErrorType::INVALID_BINARY,
                                    "\"index_param\" in the file metadata must be a string"));
    }
    info.inner_params = basic_info[INDEX_PARAM].GetString();

    JsonType index_param = JsonType::Parse(info.inner_params, false);
    if (index_param.IsDiscarded() or not index_param.IsObject()) {
        return tl::unexpected(Error(
            ErrorType::INVALID_BINARY,
            "failed to parse the index parameters from the file metadata: " + info.inner_params));
    }

    auto index_name_result = footer_index_name(basic_info, &index_param);
    if (not index_name_result.has_value()) {
        return tl::unexpected(index_name_result.error());
    }
    info.index_name = std::move(index_name_result.value());
    if (info.index_name.empty()) {
        return tl::unexpected(
            Error(ErrorType::INVALID_BINARY, "cannot infer the index type from the file metadata"));
    }

    // Nothing is defaulted here: a footer that does not record the dimension, the data type or
    // the metric leaves the corresponding field unknown instead of inventing a value.
    auto dim_result = read_footer_integer(basic_info, DIM);
    if (not dim_result.has_value()) {
        return tl::unexpected(dim_result.error());
    }
    const auto maybe_dim = dim_result.value();
    if (maybe_dim.has_value() and *maybe_dim < 0) {
        return tl::unexpected(
            Error(ErrorType::INVALID_BINARY, "negative dim in the file metadata"));
    }
    if (maybe_dim.has_value()) {
        info.dim = *maybe_dim;
        info.has_dim = true;
    }

    // A footer that does not record the extra-info width leaves the payload layout unknown, so
    // the width is tracked separately from its (placeholder) value.
    auto extra_info_result = read_footer_integer(basic_info, EXTRA_INFO_SIZE);
    if (not extra_info_result.has_value()) {
        return tl::unexpected(extra_info_result.error());
    }
    const auto maybe_extra_info_size = extra_info_result.value();
    if (maybe_extra_info_size.has_value()) {
        if (*maybe_extra_info_size < 0) {
            return tl::unexpected(
                Error(ErrorType::INVALID_BINARY, "negative extra_info_size in the file metadata"));
        }
        info.extra_info_size = *maybe_extra_info_size;
        info.has_extra_info_size = true;
    }

    auto data_type_result = read_footer_integer(basic_info, "data_type");
    if (not data_type_result.has_value()) {
        return tl::unexpected(data_type_result.error());
    }
    const auto maybe_data_type = data_type_result.value();
    if (maybe_data_type.has_value()) {
        const auto raw_data_type = *maybe_data_type;
        if (not is_data_type_valid(raw_data_type)) {
            return tl::unexpected(
                Error(ErrorType::INVALID_BINARY,
                      "unknown data type in the file metadata: " + std::to_string(raw_data_type)));
        }
        info.data_type = static_cast<DataTypes>(raw_data_type);
        info.has_data_type = true;
    }

    auto metric_result = read_footer_integer(basic_info, METRIC_KEY);
    if (not metric_result.has_value()) {
        return tl::unexpected(metric_result.error());
    }
    const auto maybe_metric = metric_result.value();
    if (maybe_metric.has_value()) {
        const auto raw_metric = *maybe_metric;
        if (not is_metric_type_valid(raw_metric)) {
            return tl::unexpected(
                Error(ErrorType::INVALID_BINARY,
                      "unknown metric in the file metadata: " + std::to_string(raw_metric)));
        }
        info.metric_type = static_cast<MetricType>(raw_metric);
        info.has_metric_type = true;
    }

    // Older SINDI/SINDI_V2 footers do not record the data type. Their vectors are sparse, but the
    // values may be float16/bfloat16, which changes how a reopened index reads its inputs, so
    // such a footer cannot be reopened as is.
    bool ambiguous_data_type = false;
    if (is_sparse_index(info.index_name)) {
        // The inner-product metric follows from the index definition, not from a guess.
        if (not info.has_data_type) {
            info.data_type = DataTypes::DATA_TYPE_SPARSE;
            info.has_data_type = true;
            ambiguous_data_type = true;
        }
        if (not info.has_metric_type) {
            info.metric_type = MetricType::METRIC_TYPE_IP;
            info.has_metric_type = true;
        }
    }

    // A missing extra-info width is unknown rather than zero: reopening a file that carries
    // extra-info records without the width would misread its payload.
    info.metadata_complete = info.has_data_type and not ambiguous_data_type and
                             info.has_metric_type and info.has_extra_info_size and
                             has_factory_dim(info);
    if (info.index_name == INDEX_SINDI and info.extra_info_size > 0) {
        // SINDI (v1) does not serialize its extra-info block (SINDI_V2 does), so a reopened v1
        // index would answer extra-info lookups with the wrong bytes. The file is therefore not
        // self-describing even when every field is recorded.
        info.metadata_complete = false;
    }

    // Only the fields the footer actually recorded are synthesized here, so a caller that ignores
    // metadata_complete cannot pick up a fabricated dimension, data type or metric.
    JsonType build_params;
    if (info.has_data_type) {
        build_params[DTYPE_KEY].SetString(ToString(info.data_type));
    }
    if (info.has_metric_type) {
        build_params[METRIC_TYPE_KEY].SetString(metric_type_to_string(info.metric_type));
    }
    if (info.has_dim and info.data_type != DataTypes::DATA_TYPE_SPARSE) {
        build_params[DIM].SetInt64(info.dim);
    }
    if (info.extra_info_size > 0) {
        build_params[EXTRA_INFO_SIZE].SetInt64(info.extra_info_size);
    }
    build_params[INDEX_PARAM].SetJson(index_param);
    info.build_params = build_params.Dump();

    if (not info.metadata_complete) {
        logger::warn(
            "index metadata is incomplete: the file does not record the dimension, the metric, "
            "the data type or the extra-info size; pass an explicit build parameter to reopen "
            "it");
    }

    logger::info("index name: {}", info.index_name);
    log_resolved_fields(info);
    logger::info("metadata complete: {}", info.metadata_complete);
    logger::info("index param: {}", index_param.Dump(4));
    logger::info("footer present: {}", info.has_footer);
    return {};
}

}  // namespace

tl::expected<IndexFileInfo, Error>
IndexInspector::InspectFile(const std::string& path, const std::string& build_param_override) {
    // Inspect() already turns every failure into an error value; the guard here covers the file
    // handling around it so this entry point never throws either.
    try {
        std::ifstream in_stream(path, std::ios::binary | std::ios::in);
        if (not in_stream.is_open()) {
            return tl::unexpected(
                Error(ErrorType::MISSING_FILE, "failed to open index file: " + path));
        }
        return Inspect(in_stream, build_param_override);
    } catch (const std::exception& e) {
        return tl::unexpected(
            Error(ErrorType::MISSING_FILE, "failed to open index file: " + path + ": " + e.what()));
    } catch (...) {
        return tl::unexpected(Error(ErrorType::MISSING_FILE,
                                    "failed to open index file: " + path + ": unknown error"));
    }
}

tl::expected<IndexPtr, Error>
IndexInspector::LoadFile(const std::string& path,
                         const std::string& build_param_override,
                         Resource* resource) {
    try {
        std::ifstream in_stream(path, std::ios::binary | std::ios::in);
        if (not in_stream.is_open()) {
            return tl::unexpected(
                Error(ErrorType::MISSING_FILE, "failed to open index file: " + path));
        }
        Inspection inspection;
        auto status = inspect_stream(in_stream, build_param_override, inspection);
        if (not status.has_value()) {
            if (build_param_override.empty() and not inspection.basic_info.IsObject()) {
                // No usable footer: nothing records the parameters the file was built with, so
                // only the caller can supply them.
                return tl::unexpected(Error(
                    ErrorType::INVALID_ARGUMENT,
                    "index file " + path +
                        " has no usable footer, so its build parameters cannot be recovered; pass "
                        "the build_parameter used to create the index"));
            }
            return tl::unexpected(status.error());
        }
        const auto& info = inspection.info;
        if (build_param_override.empty() and not info.metadata_complete) {
            // Reopening with guessed values could silently misread the file (for example the
            // value type of a legacy sparse footer, or the extra-info block of SINDI), so only
            // the caller can supply the missing parameters.
            return tl::unexpected(Error(
                ErrorType::INVALID_ARGUMENT,
                "index file " + path +
                    " does not record the dimension, the metric, the data type or the extra-info "
                    "size, so it cannot be reopened safely; pass the build_parameter used to "
                    "create the index"));
        }

        // The regular creation path applies when the caller supplied a complete build parameter
        // or when the inspection synthesized a complete one from a footer that does not store
        // the common fields itself. Footers that store them go through the stored-parameter path.
        const bool use_factory =
            not build_param_override.empty() or not has_stored_common_fields(inspection.basic_info);

        tl::expected<IndexPtr, Error> created{nullptr};
        if (use_factory) {
            // The build parameter may name file-backed storage, such as a live producer's
            // backing files, which Deserialize would overwrite; the loaded copy stays in memory.
            const auto build_params =
                ReopenBuildParameterInMemory(info.index_name, info.build_params);
            if (resource != nullptr) {
                // An engine bound to the caller's resource keeps its thread pool as well as its
                // allocator, the same resource the stored-parameter path uses.
                Engine engine(resource);
                created = engine.CreateIndex(info.index_name, build_params);
            } else {
                created = Factory::CreateIndex(info.index_name, build_params);
            }
        } else {
            created =
                CreateIndexFromStoredParameters(info.index_name, inspection.basic_info, resource);
        }
        if (not created.has_value()) {
            if (build_param_override.empty()) {
                return tl::unexpected(
                    Error(created.error().type,
                          "the file metadata of " + path + " cannot recreate the index (" +
                              created.error().message +
                              "); pass the build_parameter used to create the index"));
            }
            return tl::unexpected(created.error());
        }
        auto index = created.value();

        in_stream.clear();
        in_stream.seekg(0, std::ios::beg);
        auto deserialize_result = index->Deserialize(in_stream);
        if (not deserialize_result.has_value()) {
            return tl::unexpected(Error(deserialize_result.error().type,
                                        "failed to deserialize the index file " + path + ": " +
                                            deserialize_result.error().message));
        }
        return index;
    } catch (const std::exception& e) {
        return tl::unexpected(Error(inspect_error_type(build_param_override),
                                    "failed to load the index file " + path + ": " + e.what()));
    } catch (...) {
        return tl::unexpected(Error(inspect_error_type(build_param_override),
                                    "failed to load the index file " + path + ": unknown error"));
    }
}

}  // namespace vsag
