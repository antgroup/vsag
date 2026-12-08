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

#include <string>

#include "typing.h"

namespace vsag {

/// The `analyze` object of a search/analysis parameter string.
struct AnalyzeOptions {
    std::string base_path;
    std::string groundtruth_path;
    std::string save_groundtruth_path;

    /// Tolerant parser: a missing/empty/invalid `params_str`, a missing `analyze` object or a
    /// non-object `analyze` value yields empty paths without throwing. A present `analyze.<path>`
    /// whose value is not a string throws VsagException(INVALID_ARGUMENT).
    static AnalyzeOptions
    Parse(const std::string& params_str);

    [[nodiscard]] bool
    HasAnyPath() const;
};

/// Which of the analyze options an index can honour.
struct AnalyzeOptionSupport {
    bool base_path{true};
    bool groundtruth_path{true};
    bool save_groundtruth_path{true};
    /// Reason recorded for every option that is not supported.
    std::string reason;
    /// Optional per-option overrides; when empty the matching `reason` is used instead.
    std::string base_path_reason;
    std::string groundtruth_path_reason;
    std::string save_groundtruth_path_reason;
};

/// Records `_analysis.skipped.<option>` for each option that was requested in
/// `options` but is not supported. Does nothing when nothing was requested or
/// everything is supported.
void
ReportUnsupportedAnalyzeOptions(JsonType& stats,
                                const AnalyzeOptions& options,
                                const AnalyzeOptionSupport& support);

}  // namespace vsag
