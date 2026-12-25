// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstdint>
#include <shared_mutex>

#include "container_types.h"
#include "ginger_graph_offsets.h"
#include "hash_types.h"
#include "utils/search_lock.h"

namespace vsag {

class StreamReader;
class StreamWriter;

// CSR byte offsets plus Ginger-encoded rows. A pending row replaces its entire base
// row, including when empty. Readers copy or decode under a short shared lock; no
// pointer into either store survives a callback or a concurrent flush.
class FusedCsrGraph {
public:
    explicit FusedCsrGraph(Allocator* allocator, uint32_t max_degree);

    void
    Replace(InnerIdType id, const Vector<InnerIdType>& neighbors);

    [[nodiscard]] uint32_t
    Read(InnerIdType id, InnerIdType* dest) const;

    [[nodiscard]] uint32_t
    Degree(InnerIdType id) const;

    // Unlocked searches exclude compaction for the duration of the query.
    // Locked readers use Prefetch() instead, resolving the buffer under the lock.
    [[nodiscard]] const GingerGraphOffsets*
    SearchOffsets() const {
        return SearchLockScope::IsNoLock() ? &offsets_ : nullptr;
    }

    void
    Prefetch(InnerIdType id) const;

    void
    Flush(uint64_t rows);

    // Both row IDs and the endpoints in every compressed row change together.
    void
    Reorder(const Vector<InnerIdType>& order, const Vector<InnerIdType>& inverse);

    void
    Serialize(StreamWriter& writer, uint64_t rows) const;

    void
    Deserialize(StreamReader& reader, uint64_t rows);

    [[nodiscard]] uint64_t
    RowCount() const;
    [[nodiscard]] uint64_t
    BufferedRowCount() const;
    [[nodiscard]] uint64_t
    GetMemoryUsage() const;

private:
    struct Row {
        const uint8_t* data;
        uint64_t size;
    };
    struct Storage {
        explicit Storage(Allocator* allocator) : offsets(allocator), bytes(allocator) {
        }
        Vector<uint64_t> offsets;
        Vector<uint8_t> bytes;
    };

    [[nodiscard]] Row
    lookup(InnerIdType id) const;

    [[nodiscard]] Storage
    merge(uint64_t rows) const;

    using Buffer = UnorderedMap<InnerIdType, Vector<uint8_t>>;
    Allocator* const allocator_;
    const uint32_t max_degree_;
    mutable std::shared_mutex mutex_;
    GingerGraphOffsets offsets_;
    Vector<uint8_t> bytes_;
    Buffer buffer_;
    uint64_t buffered_extent_{0};
};

}  // namespace vsag
