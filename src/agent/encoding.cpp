// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "encoding.h"

#include <stdexcept>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <limits>
#elif defined(VSAG_AGENT_PORTABLE_SHA256)
#define LONESHA256_STATIC
#include <lonesha256.h>
#else
#include <openssl/sha.h>
#endif

namespace vsag::agent {

std::string
sha256(std::string_view data) {
    std::string digest(32, '\0');
    auto* result = reinterpret_cast<unsigned char*>(digest.data());
#ifdef __APPLE__
    // CommonCrypto is part of libSystem, and accepts only 32-bit input lengths.
    CC_SHA256_CTX context;
    if (CC_SHA256_Init(&context) != 1) {
        throw std::runtime_error("SHA-256 failed");
    }
    while (!data.empty()) {
        const auto size = std::min<uint64_t>(data.size(), std::numeric_limits<CC_LONG>::max());
        if (CC_SHA256_Update(&context, data.data(), static_cast<CC_LONG>(size)) != 1) {
            throw std::runtime_error("SHA-256 failed");
        }
        data.remove_prefix(size);
    }
    if (CC_SHA256_Final(result, &context) != 1) {
        throw std::runtime_error("SHA-256 failed");
    }
#elif defined(VSAG_AGENT_PORTABLE_SHA256)
    const auto* bytes = reinterpret_cast<const unsigned char*>(data.empty() ? "" : data.data());
    if (lonesha256(result, bytes, data.size()) != 0) {
        throw std::runtime_error("SHA-256 failed");
    }
#else
    if (SHA256(reinterpret_cast<const unsigned char*>(data.data()), data.size(), result) ==
        nullptr) {
        throw std::runtime_error("SHA-256 failed");
    }
#endif
    return digest;
}

}  // namespace vsag::agent
