// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <mutex>

#include "journal.h"
#include "vsag/index.h"

namespace vsag::agent {

// Each instance owns the immutable mapping from native numeric labels to memory IDs.
// The worker may extend a detached index only if it has no readers.
class MemoryIndex {
public:
    MemoryIndex(std::string hash, View rows);
    bool
    Load(AgentStore& store, const std::string& key);
    void
    Build(const std::shared_ptr<MemoryIndex>& prefix = nullptr);
    void
    Save(AgentStore& store, const std::string& key);
    std::vector<AgentHit>
    Search(const std::vector<float>& query, uint64_t k, const std::string& where);

    const std::string digest;

private:
    const View rows_;
    const std::string params_;
    const std::string tag_;
    IndexPtr index_;
    std::mutex mutex_;
};

}  // namespace vsag::agent
