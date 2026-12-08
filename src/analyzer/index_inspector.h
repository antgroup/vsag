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
    /// Width of one extra-info record; only meaningful when has_extra_info_size is true.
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
    /// unknown: ToJson() renders the field as null and the member value must not be used. A
    /// SINDI/SINDI_V2 footer without a recorded data type is reported as sparse, but such a file
    /// is not metadata_complete because its values may be float16/bfloat16.
    bool has_dim{false};
    bool has_data_type{false};
    bool has_metric_type{false};
    /// Whether extra_info_size is known. An older footer may not record it; ToJson() then renders
    /// it as null. A build parameter override always defines it (absent means 0).
    bool has_extra_info_size{false};
    /// True only when every field needed to reopen the index (a positive dim for every non-sparse
    /// dtype, metric_type, data_type and extra_info_size) is known. A false value means at least one of them is
    /// missing: callers should pass a complete build parameter instead of loading the index with
    /// guessed values. A true value does not mean build_params can recreate the index: HGraph and
    /// IVF footers store the internal index_param form, which Factory::CreateIndex rejects, so
    /// those files still need the original build parameters.
    bool metadata_complete{false};

    /// Stable JSON rendering used by the C API and the CLI.
    [[nodiscard]] std::string
    ToJson() const;
};

class IndexInspector {
public:
    /// Reads the footer of `in` and describes the index it holds. `in` may be positioned anywhere
    /// in the stream: the bytes from the initial position to the end of the stream are treated as
    /// the index, and the caller's position is restored on both success and failure. When
    /// `build_param_override` is a non-empty JSON string it takes precedence over footer metadata
    /// and works for files that have no footer.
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
