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
#include "vsag/factory.h"
#include "vsag/resource.h"

namespace vsag {

namespace {

/// Footer metadata key recording the VSAG version that wrote the file.
constexpr const char* FOOTER_VERSION_KEY = "_version";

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
    } else {
        return false;
    }
    return true;
}

bool
is_data_type_valid(int64_t value) {
    return value >= static_cast<int64_t>(DataTypes::DATA_TYPE_FLOAT) and
           value <= static_cast<int64_t>(DataTypes::DATA_TYPE_SPARSE);
}

bool
is_metric_type_valid(int64_t value) {
    return value >= static_cast<int64_t>(MetricType::METRIC_TYPE_L2SQR) and
           value <= static_cast<int64_t>(MetricType::METRIC_TYPE_COSINE);
}

/// Sparse indexes only store sparse vectors and are always searched with the inner product, so
/// their data type and metric follow from the index definition instead of the file metadata.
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
    // Public entry point: a malformed object reports "unknown" instead of throwing.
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
    json["extra_info_size"].SetInt64(extra_info_size);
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

tl::expected<IndexFileInfo, Error>
inspect_impl(std::istream& in,
             const std::string& build_param_override,
             JsonType& owning_basic_info) {
    IndexFileInfo info;
    FooterPtr footer{nullptr};
    try {
        IOStreamReader reader(in);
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
    auto extra_info_result = read_integer_param(parsed, EXTRA_INFO_SIZE);
    if (not extra_info_result.has_value()) {
        return tl::unexpected(extra_info_result.error());
    }

    if (is_sparse_index(info.index_name) or info.data_type == DataTypes::DATA_TYPE_SPARSE) {
        // Sparse indexes are inner-product only, so a sparse data type (spelled out or implied by
        // the index type) also fixes the metric. They are searched by term and have no dense
        // dimension, hence dim is reported only when the caller spelled one out.
        info.data_type = DataTypes::DATA_TYPE_SPARSE;
        info.metric_type = MetricType::METRIC_TYPE_IP;
        info.extra_info_size = 0;
        info.has_data_type = true;
        info.has_metric_type = true;
        auto sparse_dim_result = read_integer_param(parsed, SPARSE_DIM_KEY);
        if (not sparse_dim_result.has_value()) {
            return tl::unexpected(sparse_dim_result.error());
        }
        const auto dim_value = dim_result.value();
        const auto sparse_dim_value = sparse_dim_result.value();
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
        const auto dim_value = dim_result.value();
        if (dim_value.has_value()) {
            info.dim = *dim_value;
            info.has_dim = true;
        }
        if (extra_info_result.value().has_value()) {
            info.extra_info_size = *extra_info_result.value();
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

    info.metadata_complete = info.has_data_type and info.has_metric_type and
                             (info.has_dim or info.data_type == DataTypes::DATA_TYPE_SPARSE);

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
        return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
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
        return tl::unexpected(Error(ErrorType::INVALID_ARGUMENT,
                                    "cannot infer the index type from the file metadata"));
    }

    // Nothing is defaulted here: a footer that does not record the dimension, the data type or
    // the metric leaves the corresponding field unknown instead of inventing a value.
    auto dim_result = read_footer_integer(basic_info, DIM);
    if (not dim_result.has_value()) {
        return tl::unexpected(dim_result.error());
    }
    const auto maybe_dim = dim_result.value();
    if (maybe_dim.has_value()) {
        info.dim = *maybe_dim;
        info.has_dim = true;
    }

    auto extra_info_result = read_footer_integer(basic_info, EXTRA_INFO_SIZE);
    if (not extra_info_result.has_value()) {
        return tl::unexpected(extra_info_result.error());
    }
    const auto maybe_extra_info_size = extra_info_result.value();
    if (maybe_extra_info_size.has_value()) {
        info.extra_info_size = *maybe_extra_info_size;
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

    if (is_sparse_index(info.index_name)) {
        // SINDI/SINDI_V2 footers store only the inner parameters: their sparse data type and
        // inner-product metric follow from the index definition, not from a guess.
        if (not info.has_data_type) {
            info.data_type = DataTypes::DATA_TYPE_SPARSE;
            info.has_data_type = true;
        }
        if (not info.has_metric_type) {
            info.metric_type = MetricType::METRIC_TYPE_IP;
            info.has_metric_type = true;
        }
    }

    info.metadata_complete = info.has_data_type and info.has_metric_type and
                             (info.has_dim or info.data_type == DataTypes::DATA_TYPE_SPARSE);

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
            "index metadata is incomplete: the file does not record the dimension, the metric "
            "or the data type; pass an explicit build parameter to reopen it");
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

        // The regular creation path applies when the caller supplied a complete build parameter
        // or when the inspection already synthesized one: a legacy footer of a sparse index does
        // not record the data type and the metric, but those follow from its index type. Only
        // footers that store the common fields themselves go through the stored-parameter path;
        // when the footer records neither, that path reports the missing field and asks for the
        // build parameter.
        const bool use_factory =
            not build_param_override.empty() or
            (info.metadata_complete and not has_stored_common_fields(inspection.basic_info));

        tl::expected<IndexPtr, Error> created{nullptr};
        if (use_factory) {
            created = Factory::CreateIndex(
                info.index_name,
                info.build_params,
                resource == nullptr ? nullptr : resource->GetAllocator().get());
        } else {
            created =
                CreateIndexFromStoredParameters(info.index_name, inspection.basic_info, resource);
        }
        if (not created.has_value()) {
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
