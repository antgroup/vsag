// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "simd/mci_packed_filter_simd.h"
#include "typing.h"

namespace vsag {

// Thread-private scratch owns its memory independently of index/query allocators.
// Filter preserves CSR order; all source slots are still examined once.
class MCIPackedFilter {
public:
    struct Members {
        const InnerIdType* data;
        uint64_t count;
        [[nodiscard]] const InnerIdType*
        // NOLINTNEXTLINE(readability-identifier-naming): range-for protocol
        begin() const {
            return data;
        }
        [[nodiscard]] const InnerIdType*
        // NOLINTNEXTLINE(readability-identifier-naming): range-for protocol
        end() const {
            // An empty vector may have null data; avoid arithmetic on that pointer.
            return count == 0 ? data : data + count;
        }
    };

    void
    Build(uint64_t total, const uint8_t* bitmap, const InnerIdType* ids, uint64_t count) {
        total_ = total;
        words_.assign((total + 31) / 32, 0);
        if (ids != nullptr) {
            for (uint64_t i = 0; i < count; ++i) {
                if (ids[i] < total) {
                    words_[ids[i] / 32] |= uint32_t{1} << (ids[i] % 32);
                }
            }
        } else {
            for (uint64_t i = 0; i < total; ++i) {
                if (bitmap[i] != 0) {
                    words_[i / 32] |= uint32_t{1} << (i % 32);
                }
            }
        }
    }

    [[nodiscard]] bool
    IsValid(InnerIdType id) const {
        return id < total_ and (words_[id / 32] & (uint32_t{1} << (id % 32))) != 0;
    }

    Members
    Filter(const InnerIdType* members, uint64_t count, uint64_t total, bool simd = true) {
        total = std::min(total, total_);
        if (selected_.size() < count) {
            selected_.resize(count);
        }
        uint64_t selected = 0;
        uint64_t offset = 0;
        if (simd) {
            offset = FilterPackedKernel(words_.data(),
                                     selected_.data(),
                                     members,
                                     count,
                                     total,
                                     selected);
        }
        for (; offset < count; ++offset) {
            const auto id = members[offset];
            if (id < total and this->IsValid(id)) {
                selected_[selected++] = id;
            }
        }
        return {selected_.data(), selected};
    }

private:
    uint64_t total_{0};
    std::vector<uint32_t> words_;
    std::vector<InnerIdType> selected_;
};

}  // namespace vsag
