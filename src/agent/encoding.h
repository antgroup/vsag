// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>

namespace vsag::agent {

std::string
sha256(std::string_view data);

#ifdef __APPLE__
std::string
oss_md5(std::string_view data);
#endif

inline std::string
hex_encode(std::string_view data) {
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(2 * data.size());
    for (unsigned char byte : data) {
        result.push_back(digits[byte >> 4]);
        result.push_back(digits[byte & 15]);
    }
    return result;
}

}  // namespace vsag::agent
