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
#include <nlohmann/json.hpp>
#include <string>

namespace vsag {

// Shared parsing for IVF "bucket routing" search parameters. Two independent
// call sites (IndexImpl::ShouldSkipEmptyCheck and the C ABI result sizing) used
// to parse the same JSON keys with hand-rolled lookups; keeping them in one
// place prevents the two layers from silently disagreeing about which
// parameter spellings enable routing.

inline constexpr const char* IVF_PARAM_KEY = "ivf";
inline constexpr const char* IVF_DISABLE_BUCKET_SCAN_KEY = "disable_bucket_scan";
inline constexpr const char* IVF_SCAN_BUCKETS_COUNT_KEY = "scan_buckets_count";

// True when `parameters` explicitly sets ivf.disable_bucket_scan to true. Returns
// false on invalid JSON instead of throwing, so callers keep their native
// error contract (parameter errors surface through the search path).
inline bool
IvfDisableBucketScan(const std::string& parameters) {
    if (parameters.empty()) {
        return false;
    }
    try {
        const auto params_json = nlohmann::json::parse(parameters);
        return params_json.contains(IVF_PARAM_KEY) &&
               params_json[IVF_PARAM_KEY].contains(IVF_DISABLE_BUCKET_SCAN_KEY) &&
               params_json[IVF_PARAM_KEY][IVF_DISABLE_BUCKET_SCAN_KEY].get<bool>();
    } catch (const nlohmann::json::exception&) {
        return false;
    }
}

// The result-size bound while routing: bucket routing reports scan_buckets_count
// bucket IDs instead of k neighbors, so callers that size or validate results
// must read the bound from the parameters. A negative return means "not routing",
// so callers keep the native contract bound.
inline int64_t
IvfRoutingMaximum(const std::string& parameters) {
    if (parameters.empty()) {
        return -1;
    }
    try {
        const auto params_json = nlohmann::json::parse(parameters);
        if (params_json.contains(IVF_PARAM_KEY) &&
            params_json[IVF_PARAM_KEY].contains(IVF_DISABLE_BUCKET_SCAN_KEY) &&
            params_json[IVF_PARAM_KEY][IVF_DISABLE_BUCKET_SCAN_KEY].get<bool>() &&
            params_json[IVF_PARAM_KEY].contains(IVF_SCAN_BUCKETS_COUNT_KEY)) {
            return params_json[IVF_PARAM_KEY][IVF_SCAN_BUCKETS_COUNT_KEY].get<int64_t>();
        }
    } catch (const nlohmann::json::exception&) {
        // Not valid JSON or missing fields; callers keep the native contract bound.
    }
    return -1;
}

}  // namespace vsag
