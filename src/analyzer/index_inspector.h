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

#include <cstdint>
#include <istream>
#include <string>

#include "data_type.h"
#include "metric_type.h"
#include "typing.h"
#include "vsag/errors.h"
#include "vsag/index.h"

namespace vsag {

class Resource;

/// Everything a caller needs to reopen a serialized index file.
struct IndexFileInfo {
    std::string index_name;
    /// JSON string accepted by Factory::CreateIndex.
    std::string build_params;
    /// Raw INDEX_PARAM JSON string from the footer ("" when it is unknown).
    std::string inner_params;
    int64_t dim{0};
    int64_t extra_info_size{0};
    DataTypes data_type{DataTypes::DATA_TYPE_FLOAT};
    MetricType metric_type{MetricType::METRIC_TYPE_L2SQR};
    /// Footer metadata "_version"; "" when the footer does not record it.
    std::string vsag_version;
    bool has_footer{false};
    /// True when build_params came from the caller-supplied override.
    bool from_override{false};
    /// Whether `dim`, `data_type` and `metric_type` were read from the file metadata (or from the
    /// caller override) instead of holding a placeholder. A false flag means the value is
    /// unknown: ToJson() renders the field as null and the member value must not be used. Dense
    /// indexes always record `dim`; sparse files written by older releases do not, and their data
    /// type and metric follow from the index type.
    bool has_dim{false};
    bool has_data_type{false};
    bool has_metric_type{false};
    /// True only when every field needed to reopen the index (dim for dense indexes, metric_type
    /// and data_type) is known. A false value means at least one of them is missing: callers
    /// should pass a complete build parameter instead of loading the index with guessed values.
    bool metadata_complete{false};

    /// Stable JSON rendering used by the C API and the CLI.
    [[nodiscard]] std::string
    ToJson() const;
};

class IndexInspector {
public:
    /// Reads the footer of `in` (without consuming the data before it) and describes the
    /// index it holds. When `build_param_override` is a non-empty JSON string it takes
    /// precedence over footer metadata and works for files that have no footer.
    /// Never throws: a corrupt or truncated file is reported as an Error value.
    static tl::expected<IndexFileInfo, Error>
    Inspect(std::istream& in, const std::string& build_param_override = "");

    /// Opens `path` and delegates to Inspect(). A missing file is
    /// Error(ErrorType::MISSING_FILE, ...). Never throws.
    static tl::expected<IndexFileInfo, Error>
    InspectFile(const std::string& path, const std::string& build_param_override = "");

    /// Loads and deserializes the index stored in `path` without requiring the original build
    /// parameters.
    ///
    /// - With a non-empty `build_param_override` the index is created through
    ///   `Factory::CreateIndex()` from the override, which also works for files written before
    ///   footers recorded the rebuild metadata. The index type is taken from the override when it
    ///   names one (top-level "type" or index_param.type), otherwise from the footer's recorded
    ///   inner parameters, and otherwise inferred from the override's parameters.
    /// - Without an override the index is rebuilt from the parameters and common fields stored in
    ///   the footer. Legacy footers of sparse indexes do not record the data type and the metric;
    ///   those follow from the index type, so such files reopen through the build parameter
    ///   synthesized by the inspection. Footers that do not record enough to reopen the index
    ///   yield `ErrorType::INVALID_BINARY`.
    /// - A file without a footer cannot be rebuilt without an override and yields
    ///   `ErrorType::INVALID_ARGUMENT`.
    ///
    /// `resource` optionally supplies the allocator and thread pool; it must outlive the returned
    /// index. Never throws.
    static tl::expected<IndexPtr, Error>
    LoadFile(const std::string& path,
             const std::string& build_param_override = "",
             Resource* resource = nullptr);

    /// Index name implied by a build parameter object ("" when it cannot be inferred). Never
    /// throws.
    static std::string
    InferIndexName(const JsonType& build_params);
};

}  // namespace vsag
