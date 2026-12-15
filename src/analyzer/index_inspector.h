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
    /// Build parameter JSON synthesized from the file (or the caller override). It may hold the
    /// internal index_param form, so it is not always accepted by Factory::CreateIndex; see
    /// metadata_complete.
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
    /// guessed values. A true value does not mean build_params can be passed to
    /// Factory::CreateIndex: HGraph and IVF footers store the internal index_param form, which the
    /// factory rejects. LoadFile() rebuilds such files from the stored parameters instead.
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

    /// Loads and deserializes the index stored in `path` without requiring the original build
    /// parameters.
    ///
    /// - With a non-empty `build_param_override` the index is created through
    ///   `Factory::CreateIndex()` from the override, which also works for files written before
    ///   footers recorded the rebuild metadata. The index type is taken from the override when it
    ///   names one (top-level "type" or index_param.type), otherwise from the footer's recorded
    ///   inner parameters, and otherwise inferred from the override's parameters.
    /// - Without an override the index is rebuilt from the parameters and common fields stored in
    ///   the footer. A file whose metadata is not complete (see `IndexFileInfo::metadata_complete`,
    ///   e.g. a legacy footer without the dimension or the data type) is not reopened with guessed
    ///   values and yields `ErrorType::INVALID_ARGUMENT` asking for the build parameter.
    ///   Storage the producer kept outside memory (for example `buffer_io` or `mmap_io` with a
    ///   file path) is reopened in memory, so loading never opens or overwrites the producer's
    ///   backing files.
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
