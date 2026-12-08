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

#include "analyze_options.h"

#include <fmt/format.h>

#include <exception>

#include "vsag/errors.h"
#include "vsag_exception.h"

namespace vsag {

AnalyzeOptions
AnalyzeOptions::Parse(const std::string& params_str) {
    AnalyzeOptions options;
    if (params_str.empty()) {
        return options;
    }
    JsonType json;
    try {
        json = JsonType::Parse(params_str);
    } catch (const std::exception&) {
        return options;
    }
    if (not json.IsObject() or not json.Contains("analyze")) {
        return options;
    }
    auto analyze = json["analyze"];
    if (not analyze.IsObject()) {
        return options;
    }
    const auto read_path = [&analyze](const std::string& key) -> std::string {
        if (not analyze.Contains(key)) {
            return {};
        }
        auto value = analyze[key];
        if (not value.IsString()) {
            // A requested option with the wrong type is a caller error, not an absent option.
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("analyze.{} must be a string", key));
        }
        return value.GetString();
    };
    options.base_path = read_path("base_path");
    options.groundtruth_path = read_path("groundtruth_path");
    options.save_groundtruth_path = read_path("save_groundtruth_path");
    return options;
}

bool
AnalyzeOptions::HasAnyPath() const {
    return not base_path.empty() or not groundtruth_path.empty() or
           not save_groundtruth_path.empty();
}

void
ReportUnsupportedAnalyzeOptions(JsonType& stats,
                                const AnalyzeOptions& options,
                                const AnalyzeOptionSupport& support) {
    if (not options.HasAnyPath()) {
        return;
    }
    const auto record = [&](const std::string& name,
                            bool requested,
                            bool supported,
                            const std::string& specific_reason) {
        if (not requested or supported) {
            return;
        }
        const auto& reason = specific_reason.empty() ? support.reason : specific_reason;
        stats["_analysis"]["skipped"][name].SetString(reason);
    };
    record("base_path", not options.base_path.empty(), support.base_path, support.base_path_reason);
    record("groundtruth_path",
           not options.groundtruth_path.empty(),
           support.groundtruth_path,
           support.groundtruth_path_reason);
    record("save_groundtruth_path",
           not options.save_groundtruth_path.empty(),
           support.save_groundtruth_path,
           support.save_groundtruth_path_reason);
}

}  // namespace vsag
