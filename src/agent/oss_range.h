// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace vsag {
struct OSSConfig;

namespace agent {
class OSSStore;

/** An open shard is pinned to its size and ETag. Copies share the transport only. */
class OSSRangeReader {
public:
    explicit OSSRangeReader(const OSSConfig& config);

    /** Select a key relative to the configured prefix and return its size in bytes. */
    uint64_t
    Open(const std::string& key);

    /** Read exactly length bytes. A short response or changed object fails the read. */
    [[nodiscard]] std::string
    Read(uint64_t offset, uint64_t length) const;

    /** Publish under a fresh relative key without replacing an existing result. */
    void
    Put(const std::string& key, const std::string& data) const;

private:
    std::shared_ptr<const OSSStore> store_;
    std::string key_;
    std::string etag_;
    uint64_t size_{0};
};
}  // namespace agent
}  // namespace vsag
