// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <openssl/evp.h>

#include <stdexcept>
#include <string>
#include <string_view>

namespace vsag::agent {

inline std::string
Sha256(std::string_view data) {
    std::string digest(32, '\0');
    if (EVP_Digest(data.data(),
                   data.size(),
                   reinterpret_cast<unsigned char*>(digest.data()),
                   nullptr,
                   EVP_sha256(),
                   nullptr) != 1) {
        throw std::runtime_error("SHA-256 failed");
    }
    return digest;
}

inline std::string
Hex(std::string_view data) {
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
