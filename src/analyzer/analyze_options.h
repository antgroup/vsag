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

/// Recorded as `_analysis.skipped.missed_recall` by the indexes that cannot attribute a missed
/// recall.
constexpr const char* MISSED_RECALL_UNSUPPORTED_REASON =
    "missed-recall attribution is only implemented for HGraph";

/// The `analyze.missed_recall` object: per-query attribution of the reference neighbors that a
/// search failed to return.
struct MissedRecallOptions {
    /// When false the option is inert and no `missed_recall` key is emitted.
    bool enable{false};
    /// Number of sampled queries (in query sample order) that are attributed.
    uint64_t max_queries{100};
    /// Total cap on the `samples` entries of the analysis.
    uint64_t max_details{20};
};

/// The `analyze` object of a search/analysis parameter string.
struct AnalyzeOptions {
    std::string base_path;
    std::string groundtruth_path;
    std::string save_groundtruth_path;
    MissedRecallOptions missed_recall;

    /// Tolerant parser: a missing/empty/invalid `params_str`, a missing `analyze` object or a
    /// non-object `analyze` value yields empty paths without throwing. A present `analyze.<path>`
    /// whose value is not a string throws VsagException(INVALID_ARGUMENT). The same holds for a
    /// malformed `analyze.missed_recall` object.
    static AnalyzeOptions
    Parse(const std::string& params_str);

    [[nodiscard]] bool
    HasAnyPath() const;

    /// True when the caller asked for missed-recall attribution.
    [[nodiscard]] bool
    HasMissedRecall() const;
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
    /// Missed-recall attribution; defaults to unsupported so every analyzer has to opt in.
    bool missed_recall{false};
    /// Overrides MISSED_RECALL_UNSUPPORTED_REASON when non-empty.
    std::string missed_recall_reason;
};

/// Records `_analysis.skipped.<option>` for each option that was requested in
/// `options` but is not supported. Does nothing when nothing was requested or
/// everything is supported.
void
ReportUnsupportedAnalyzeOptions(JsonType& stats,
                                const AnalyzeOptions& options,
                                const AnalyzeOptionSupport& support);

}  // namespace vsag
