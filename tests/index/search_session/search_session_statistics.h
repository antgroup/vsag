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

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <string>

#include "json_types.h"
#include "vsag/dataset.h"

namespace search_session_test {
inline std::string
SessionSearchParameters(uint64_t ef, vsag::JsonType options = vsag::JsonType::Parse("{}")) {
    options["hgraph"]["ef_search"].SetUint64(ef);
    return options.Dump();
}

inline std::string
SessionThresholdParameters(uint64_t ef, float threshold) {
    auto options = vsag::JsonType::Parse("{}");
    options["threshold"].SetFloat(threshold);
    return SessionSearchParameters(ef, options);
}

inline uint64_t
SessionCounter(const vsag::DatasetPtr& page, const std::string& name) {
    const auto stats = vsag::JsonType::Parse(page->GetStatistics());
    REQUIRE(stats.IsObject());
    const auto key = "session_" + name;
    REQUIRE(stats.Contains(key));
    REQUIRE(stats[key].IsNumberUnsigned());
    REQUIRE(stats["session_traversal_exhausted"].IsBool());
    return stats[key].GetUint64();
}
}  // namespace search_session_test
