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

#include "fused_csr_graph.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>

#include "common.h"
#include "ginger_graph_codec.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "utils/search_lock.h"

namespace vsag {

FusedCsrGraph::FusedCsrGraph(Allocator* allocator, uint32_t max_degree)
    : allocator_(allocator),
      max_degree_(max_degree),
      offsets_(allocator),
      bytes_(allocator),
      buffer_(allocator) {
    offsets_.Assign(Vector<uint64_t>(1, 0, allocator_));
}

void
FusedCsrGraph::Replace(InnerIdType id, const Vector<InnerIdType>& neighbors) {
    CHECK_ARGUMENT(id < std::numeric_limits<InnerIdType>::max(), "invalid CSR row id");
    CHECK_ARGUMENT(neighbors.size() <= max_degree_, "too many neighbors in CSR row");
    // Keep the same traversal order before and after compaction. Do not sort the
    // caller's array: construction can still need its distance order.
    Vector<InnerIdType> sorted(neighbors.begin(), neighbors.end(), allocator_);
    std::sort(sorted.begin(), sorted.end());
    Vector<uint8_t> encoded(allocator_);
    ginger_graph::EncodeRow(sorted.data(), static_cast<uint32_t>(sorted.size()), encoded);

    std::unique_lock lock(mutex_);
    auto it = buffer_.find(id);
    if (it == buffer_.end()) {
        buffer_.emplace(id, std::move(encoded));
    } else {
        it.value().swap(encoded);
    }
    buffered_extent_ = std::max(buffered_extent_, static_cast<uint64_t>(id) + 1);
}

FusedCsrGraph::Row
FusedCsrGraph::lookup(InnerIdType id) const {
    if (not buffer_.empty()) {
        const auto it = buffer_.find(id);
        if (it != buffer_.end()) {
            return {it->second.data(), it->second.size()};
        }
    }
    if (id < offsets_.Size() - 1) {
        const auto [start, end] = offsets_.Range(id);
        return {bytes_.data() + start, end - start};
    }
    // New slots and duplicate aliases can be present before an adjacency write.
    static constexpr uint8_t empty_row = 0;
    return {&empty_row, 1};
}

uint32_t
FusedCsrGraph::Read(InnerIdType id, InnerIdType* dest) const {
    auto lock = make_search_read_lock(mutex_);
    const auto row = lookup(id);
    uint32_t degree = 0;
    CHECK_ARGUMENT(ginger_graph::DecodeValidatedRow(row.data, row.size, dest, max_degree_, degree),
                   "invalid compressed fused graph row");
    return degree;
}

uint32_t
FusedCsrGraph::Degree(InnerIdType id) const {
    auto lock = make_search_read_lock(mutex_);
    const auto row = lookup(id);
    uint32_t degree = 0;
    const bool valid_degree =
        ginger_graph::ReadDegree(row.data, row.size, degree) and degree <= max_degree_;
    CHECK_ARGUMENT(valid_degree, "invalid compressed fused graph degree");
    return degree;
}

void
FusedCsrGraph::Prefetch(InnerIdType id) const {
    auto lock = make_search_read_lock(mutex_);
    const auto row = lookup(id);
    // CSR rows are not cache-line aligned. Include the line containing the
    // final byte even when the row length is an exact multiple of 64.
    constexpr uint64_t line = 64;
    __builtin_prefetch(row.data, 0, 3);
    for (uint64_t offset = line; offset < row.size; offset += line) {
        __builtin_prefetch(row.data + offset, 0, 3);
    }
    __builtin_prefetch(row.data + row.size - 1, 0, 3);
}

FusedCsrGraph::Storage
FusedCsrGraph::merge(uint64_t rows) const {
    CHECK_ARGUMENT(rows <= std::numeric_limits<InnerIdType>::max(), "CSR row count overflow");
    Storage next(allocator_);
    next.offsets.resize(rows + 1);
    // Encoded rows have identical on-disk and in-memory representations. No
    // decoding or recompression of the untouched graph is needed.
    for (uint64_t i = 0; i < rows; ++i) {
        const auto row = lookup(static_cast<InnerIdType>(i));
        CHECK_ARGUMENT(row.size <= std::numeric_limits<uint64_t>::max() - next.offsets[i],
                       "compressed fused graph size overflow");
        next.offsets[i + 1] = next.offsets[i] + row.size;
    }
    next.bytes.resize(next.offsets.back());
    for (uint64_t i = 0; i < rows; ++i) {
        const auto row = lookup(static_cast<InnerIdType>(i));
        std::memcpy(next.bytes.data() + next.offsets[i], row.data, row.size);
    }
    return next;
}

void
FusedCsrGraph::Flush(uint64_t rows) {
    std::unique_lock lock(mutex_);
    // Another Add can publish a row between sampling TotalCount and taking this lock.
    rows = std::max({rows, buffered_extent_, static_cast<uint64_t>(offsets_.Size() - 1)});
    if (buffer_.empty() and offsets_.Size() == rows + 1) {
        return;
    }
    Buffer empty(allocator_);
    auto next = merge(rows);
    // Allocate the complete replacement before retiring either live store.
    offsets_.Assign(next.offsets);
    bytes_.swap(next.bytes);
    buffer_.swap(empty);
    buffered_extent_ = 0;
    lock.unlock();
}

void
FusedCsrGraph::Reorder(const Vector<InnerIdType>& order, const Vector<InnerIdType>& inverse) {
    std::unique_lock lock(mutex_);
    const auto n = order.size();
    const bool complete_graph =
        buffer_.empty() and offsets_.Size() == n + 1 and inverse.size() == n;
    CHECK_ARGUMENT(complete_graph, "CSR permutation needs one entry per flushed row");

    Storage next(allocator_);
    next.offsets.resize(n + 1);
    next.bytes.reserve(bytes_.size());
    Vector<InnerIdType> ids(max_degree_, allocator_);
    Vector<uint8_t> encoded(allocator_);
    for (size_t id = 0; id < n; ++id) {
        const auto old = inverse[id];
        const bool valid_mapping = old < n and order[old] == id;
        CHECK_ARGUMENT(valid_mapping, "invalid CSR permutation");
        const auto row = lookup(old);
        uint32_t degree = 0;
        CHECK_ARGUMENT(
            ginger_graph::DecodeValidatedRow(row.data, row.size, ids.data(), max_degree_, degree),
            "invalid compressed CSR row");
        for (uint32_t j = 0; j < degree; ++j) {
            const bool valid_neighbor = ids[j] < n and order[ids[j]] < n;
            CHECK_ARGUMENT(valid_neighbor, "invalid CSR neighbor");
            ids[j] = order[ids[j]];
        }
        std::sort(ids.begin(), ids.begin() + degree);
        encoded.clear();
        ginger_graph::EncodeRow(ids.data(), degree, encoded);
        next.bytes.insert(next.bytes.end(), encoded.begin(), encoded.end());
        next.offsets[id + 1] = next.bytes.size();
    }
    next.bytes.shrink_to_fit();
    // Assign prepares the packed offsets before publishing them. From here on
    // no allocation is allowed until all payloads have been permuted.
    offsets_.Assign(next.offsets);
    bytes_.swap(next.bytes);
}

void
FusedCsrGraph::Serialize(StreamWriter& writer, uint64_t rows) const {
    std::shared_lock lock(mutex_);
    const bool fits_snapshot = buffered_extent_ <= rows and offsets_.Size() <= rows + 1;
    CHECK_ARGUMENT(fits_snapshot, "compressed fused graph exceeds row count");
    // A snapshot includes pending changes but never mutates the live update buffer.
    if (not buffer_.empty() or offsets_.Size() != rows + 1) {
        const auto merged = merge(rows);
        StreamWriter::WriteVector(writer, merged.offsets);
        StreamWriter::WriteVector(writer, merged.bytes);
        return;
    }
    // Keep the wire format independent of the in-memory offset representation.
    StreamWriter::WriteObj(writer, offsets_.Size());
    constexpr uint64_t chunk_size = 512;
    uint64_t chunk[chunk_size];
    for (uint64_t i = 0; i < offsets_.Size(); i += chunk_size) {
        const auto count = std::min(chunk_size, offsets_.Size() - i);
        for (uint64_t j = 0; j < count; ++j) {
            chunk[j] = offsets_.At(i + j);
        }
        writer.Write(reinterpret_cast<const char*>(chunk), count * sizeof(uint64_t));
    }
    StreamWriter::WriteVector(writer, bytes_);
}

void
FusedCsrGraph::Deserialize(StreamReader& reader, uint64_t rows) {
    const auto remaining = [&]() {
        CHECK_ARGUMENT(reader.GetCursor() <= reader.Length(), "invalid fused CSR cursor");
        return reader.Length() - reader.GetCursor();
    };
    uint64_t count = 0;
    StreamReader::ReadObj(reader, count);
    const bool valid_count = rows <= std::numeric_limits<InnerIdType>::max() and
                             count == rows + 1 and count <= remaining() / sizeof(uint64_t);
    CHECK_ARGUMENT(valid_count, "invalid fused CSR offset count");
    Storage loaded(allocator_);
    loaded.offsets.resize(count);
    reader.Read(reinterpret_cast<char*>(loaded.offsets.data()), count * sizeof(uint64_t));
    uint64_t length = 0;
    StreamReader::ReadObj(reader, length);
    const bool valid_length = loaded.offsets.front() == 0 and loaded.offsets.back() == length and
                              length <= remaining() and length >= rows;
    CHECK_ARGUMENT(valid_length, "invalid fused CSR byte count");
    loaded.bytes.resize(length);
    if (length != 0) {
        reader.Read(reinterpret_cast<char*>(loaded.bytes.data()), length);
    }
    Vector<InnerIdType> scratch(allocator_);
    for (uint64_t i = 0; i < rows; ++i) {
        const auto start = loaded.offsets[i];
        const auto end = loaded.offsets[i + 1];
        const bool valid_offsets = start < end and end <= length;
        CHECK_ARGUMENT(valid_offsets, "invalid fused CSR offsets");
        const auto* data = loaded.bytes.data() + start;
        uint32_t degree = 0;
        const bool valid_degree = ginger_graph::ReadDegree(data, end - start, degree) and
                                  degree <= max_degree_ and degree / 8 <= end - start;
        CHECK_ARGUMENT(valid_degree, "invalid fused CSR row degree");
        scratch.resize(degree);
        const bool valid_row = ginger_graph::DecodeRow(data,
                                                       end - start,
                                                       scratch.data(),
                                                       static_cast<uint32_t>(scratch.size()),
                                                       degree) and
                               (scratch.empty() or scratch.back() < rows);
        CHECK_ARGUMENT(valid_row, "invalid fused CSR row or neighbor id");
    }
    std::unique_lock lock(mutex_);
    Buffer empty(allocator_);
    offsets_.Assign(loaded.offsets);
    bytes_.swap(loaded.bytes);
    buffer_.swap(empty);
    buffered_extent_ = 0;
}

uint64_t
FusedCsrGraph::RowCount() const {
    std::shared_lock lock(mutex_);
    return offsets_.Size() - 1;
}

uint64_t
FusedCsrGraph::BufferedRowCount() const {
    std::shared_lock lock(mutex_);
    return buffer_.size();
}

uint64_t
FusedCsrGraph::GetMemoryUsage() const {
    std::shared_lock lock(mutex_);
    uint64_t bytes = sizeof(*this) + offsets_.MemoryUsage() + bytes_.capacity() +
                     buffer_.bucket_count() * sizeof(Buffer::value_type);
    for (const auto& entry : buffer_) {
        bytes += entry.second.capacity();
    }
    return bytes;
}

}  // namespace vsag
