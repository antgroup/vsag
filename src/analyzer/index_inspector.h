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

namespace vsag {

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
    /// unknown: ToJson() renders the field as null and the member value must not be used. Sparse
    /// indexes have no dense dimension, so `has_dim` stays false for them.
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

    /// Index name implied by a build parameter object ("" when it cannot be inferred). Never
    /// throws.
    static std::string
    InferIndexName(const JsonType& build_params);
};

}  // namespace vsag
