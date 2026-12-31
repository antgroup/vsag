// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "encoding.h"

#include <stdexcept>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>

#include <limits>
#elif defined(VSAG_AGENT_PORTABLE_SHA256)
#define LONESHA256_STATIC
#include <lonesha256.h>
#else
#include <openssl/sha.h>
#endif

namespace vsag::agent {

#ifdef __APPLE__
namespace {
template <typename Context, typename Init, typename Update, typename Final>
std::string
common_digest(std::string_view data, uint64_t length, Init init, Update update, Final finish) {
    // CommonCrypto is part of libSystem, and accepts only 32-bit input lengths.
    Context context;
    if (init(&context) != 1) {
        throw std::runtime_error("Cannot initialize checksum");
    }
    while (!data.empty()) {
        const auto chunk = data.substr(0, std::numeric_limits<CC_LONG>::max());
        if (update(&context, chunk.data(), static_cast<CC_LONG>(chunk.size())) != 1) {
            throw std::runtime_error("Cannot update checksum");
        }
        data.remove_prefix(chunk.size());
    }
    std::string digest(length, '\0');
    if (finish(reinterpret_cast<unsigned char*>(digest.data()), &context) != 1) {
        throw std::runtime_error("Cannot finalize checksum");
    }
    return digest;
}
}  // namespace

std::string
oss_md5(std::string_view data) {
    // OSS checks the signed Content-MD5 header for uploads. Authentication uses HMAC-SHA256.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    return common_digest<CC_MD5_CTX>(
        data, CC_MD5_DIGEST_LENGTH, CC_MD5_Init, CC_MD5_Update, CC_MD5_Final);
#pragma clang diagnostic pop
}
#endif

std::string
sha256(std::string_view data) {
#ifdef __APPLE__
    return common_digest<CC_SHA256_CTX>(
        data, CC_SHA256_DIGEST_LENGTH, CC_SHA256_Init, CC_SHA256_Update, CC_SHA256_Final);
#else
    std::string digest(32, '\0');
    auto* result = reinterpret_cast<unsigned char*>(digest.data());
#ifdef VSAG_AGENT_PORTABLE_SHA256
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
#endif
}

}  // namespace vsag::agent
