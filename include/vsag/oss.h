// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

namespace vsag {

/** OSS credentials are read from OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET and
 * optionally OSS_SESSION_TOKEN. Leave endpoint empty for the regional endpoint. */
struct OSSConfig {
    std::string bucket;
    std::string region;
    std::string prefix{"vsag-person-agent"};
    std::string endpoint;
};

}  // namespace vsag
