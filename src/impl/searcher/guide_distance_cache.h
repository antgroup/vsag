// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace vsag {
class FlattenInterface;

// A query-local, bounded cache for exact FP32 distances. Scalar and Batch4 use
// different reductions. They occupy distinct slots even for the same node.
class GuideDistanceCache {
public:
    explicit GuideDistanceCache(size_t guide_width,
                                const std::shared_ptr<FlattenInterface>* forward = nullptr)
        : forward_(forward) {
        size_t size = 1024;
        while (size < 65536 && size < guide_width * 32) size *= 2;
        entries_.resize(size);
    }

    const std::shared_ptr<FlattenInterface>*
    Forward() const {
        return forward_;
    }
    void
    Record(const uint32_t* ids, size_t count, const float* distances) {
        const size_t prefix = count / 4 * 4;
        for (size_t i = 0; i < count; ++i) {
            slot(ids[i], i < prefix) = {ids[i] + 1, distances[i]};
        }
    }

    bool
    Lookup(uint32_t id, bool batch4, float& distance) const {
        const auto& entry = entries_[index(id, batch4)];
        if (entry.key != id + 1)
            return false;
        distance = entry.distance;
        return true;
    }

    // Only the current thread and the verified FP32 guide cell can publish
    // scores. A nested search restores its caller's binding on scope exit.
    class Capture {
    public:
        Capture(GuideDistanceCache* cache, const FlattenInterface* cell, const void* query)
            : cache_(cache), cell_(cell), query_(query), previous_(active_) {
            active_ = this;
        }
        ~Capture() {
            active_ = previous_;
        }
        Capture(const Capture&) = delete;
        Capture&
        operator=(const Capture&) = delete;
        static GuideDistanceCache*
        For(const FlattenInterface* cell, const void* query) {
            return active_ && active_->cell_ == cell && active_->query_ == query ? active_->cache_
                                                                                 : nullptr;
        }

    private:
        GuideDistanceCache* cache_;
        const FlattenInterface* cell_;
        const void* query_;
        Capture* previous_;
        inline static thread_local Capture* active_ = nullptr;
    };

private:
    struct Entry {
        uint32_t key{0};
        float distance{0};
    };
    size_t
    index(uint32_t id, bool batch4) const {
        return (id ^ (batch4 ? 0u : 0x9e3779b9u)) & (entries_.size() - 1);
    }
    Entry&
    slot(uint32_t id, bool batch4) {
        return entries_[index(id, batch4)];
    }
    const std::shared_ptr<FlattenInterface>* forward_;
    std::vector<Entry> entries_;
};
}  // namespace vsag
