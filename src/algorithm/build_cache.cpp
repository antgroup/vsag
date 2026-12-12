// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "build_cache.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <string_view>
#include <type_traits>

#include "impl/allocator/default_allocator.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

constexpr uint64_t MAX_ROUTE_DEPTH = 64;

uint64_t
remaining_bytes(StreamReader& reader) {
    const auto cursor = reader.GetCursor();
    const auto length = reader.Length();
    if (cursor > length) {
        throw VsagException(ErrorType::INVALID_BINARY, "corrupted build cache cursor");
    }
    return length - cursor;
}

void
require_remaining(StreamReader& reader, uint64_t size, const char* field) {
    if (size > remaining_bytes(reader)) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            fmt::format("corrupted build cache {} length", field));
    }
}

std::string
read_string(StreamReader& reader) {
    uint64_t size = 0;
    StreamReader::ReadObj(reader, size);
    require_remaining(reader, size, "string");
    std::vector<char> buffer(size);
    reader.Read(buffer.data(), size);
    return {buffer.data(), size};
}

void
read_neighbors(StreamReader& reader, Vector<InnerIdType>& neighbors) {
    uint64_t size = 0;
    StreamReader::ReadObj(reader, size);
    if (size > remaining_bytes(reader) / sizeof(InnerIdType)) {
        throw VsagException(ErrorType::INVALID_BINARY, "corrupted build cache neighbor count");
    }
    neighbors.resize(size);
    reader.Read(reinterpret_cast<char*>(neighbors.data()), size * sizeof(InnerIdType));
}

void
write_compact_offsets_u16(StreamWriter& writer,
                          const Vector<uint64_t>& offsets,
                          Allocator* allocator,
                          const char* field) {
    const uint64_t count = offsets.empty() ? 0 : offsets.size() - 1;
    Vector<uint16_t> degrees(count, 0, allocator);
    for (uint64_t i = 0; i < count; ++i) {
        if (offsets[i + 1] < offsets[i]) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("non-monotonic PiPNN {} offsets", field));
        }
        const uint64_t diff = offsets[i + 1] - offsets[i];
        if (diff > std::numeric_limits<uint16_t>::max()) {
            throw VsagException(
                ErrorType::INVALID_ARGUMENT,
                fmt::format("PiPNN {} row degree {} exceeds uint16_t limit", field, diff));
        }
        degrees[i] = static_cast<uint16_t>(diff);
    }
    StreamWriter::WriteVector(writer, degrees);
}

void
read_compact_offsets_u16(StreamReader& reader,
                         Vector<uint64_t>& offsets,
                         uint64_t expected_count,
                         Allocator* allocator,
                         const char* field) {
    uint64_t size = 0;
    StreamReader::ReadObj(reader, size);
    if (size != expected_count or size > remaining_bytes(reader) / sizeof(uint16_t)) {
        throw VsagException(ErrorType::INVALID_BINARY,
                            fmt::format("corrupted PiPNN {} count", field));
    }
    Vector<uint16_t> degrees(size, 0, allocator);
    if (size > 0) {
        reader.Read(reinterpret_cast<char*>(degrees.data()), size * sizeof(uint16_t));
    }
    offsets.resize(size + 1);
    offsets[0] = 0;
    for (uint64_t i = 0; i < size; ++i) {
        offsets[i + 1] = offsets[i] + degrees[i];
    }
}

void
write_route(StreamWriter& writer, const PiPNNRoute& node) {
    StreamWriter::WriteObj(writer, node.fanout);
    StreamWriter::WriteObj(writer, node.leaf);
    const auto leader_count = static_cast<uint32_t>(node.leaders.size());
    StreamWriter::WriteObj(writer, leader_count);
    if (leader_count > 0) {
        writer.Write(reinterpret_cast<const char*>(node.leaders.data()),
                     static_cast<uint64_t>(leader_count) * sizeof(uint32_t));
    }
    const auto child_count = static_cast<uint32_t>(node.children.size());
    StreamWriter::WriteObj(writer, child_count);
    for (const auto& child : node.children) {
        write_route(writer, child);
    }
}

void
read_route(StreamReader& reader,
           PiPNNRoute& node,
           uint64_t point_count,
           uint64_t leaf_count,
           uint64_t depth) {
    if (depth > MAX_ROUTE_DEPTH) {
        throw VsagException(ErrorType::INVALID_BINARY, "PiPNN route exceeds maximum depth");
    }
    StreamReader::ReadObj(reader, node.fanout);
    StreamReader::ReadObj(reader, node.leaf);
    uint32_t leader_count = 0;
    StreamReader::ReadObj(reader, leader_count);
    if (static_cast<uint64_t>(leader_count) > remaining_bytes(reader) / sizeof(uint32_t)) {
        throw VsagException(ErrorType::INVALID_BINARY, "corrupted PiPNN route leader count");
    }
    node.leaders.resize(leader_count);
    if (leader_count > 0) {
        reader.Read(reinterpret_cast<char*>(node.leaders.data()),
                    static_cast<uint64_t>(leader_count) * sizeof(uint32_t));
        for (const auto leader : node.leaders) {
            if (leader >= point_count) {
                throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN route leader");
            }
        }
    }
    uint32_t child_count = 0;
    StreamReader::ReadObj(reader, child_count);
    if (child_count == 0) {
        if (node.leaf != UINT32_MAX and node.leaf >= leaf_count) {
            throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN route leaf index");
        }
        node.children.clear();
        return;
    }
    if (child_count != leader_count or node.fanout == 0 or node.fanout > leader_count) {
        throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN route fanout");
    }
    node.children.resize(child_count);
    for (uint32_t i = 0; i < child_count; ++i) {
        read_route(reader, node.children[i], point_count, leaf_count, depth + 1);
    }
}

void
validate_unique_source_ids(const PiPNNBuildCache& snapshot, Allocator* allocator) {
    const uint64_t count = snapshot.SourceIdCount();
    UnorderedSet<std::string_view> seen(allocator);
    seen.reserve(count);
    for (uint64_t i = 0; i < count; ++i) {
        const auto id = snapshot.SourceId(i);
        if (id.empty() or not seen.emplace(id).second) {
            throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN source ID");
        }
    }
}

}  // namespace

BuildCache::BuildCache(Allocator* allocator)
    : allocator_(allocator), source_ids_(allocator_), neighbors_(allocator_) {
}

void
BuildCache::Serialize(StreamWriter& writer) const {
    if (pipnn != nullptr) {
        StreamWriter::WriteObj(writer, std::numeric_limits<uint64_t>::max());
        StreamWriter::WriteObj(writer, uint64_t{3});
    }
    uint64_t source_ids_size = source_ids_.size();
    StreamWriter::WriteObj(writer, source_ids_size);
    Vector<InnerIdType> empty(allocator_);
    for (uint64_t i = 0; i < source_ids_size; ++i) {
        const auto& source_id = source_ids_[i];
        StreamWriter::WriteString(writer, source_id);
        auto it = neighbors_.find(source_id);
        if (it != neighbors_.end()) {
            StreamWriter::WriteVector(writer, it->second);
        } else {
            StreamWriter::WriteVector(writer, empty);
        }
    }
    if (pipnn != nullptr) {
        StreamWriter::WriteString(writer, pipnn->policy);
        const uint64_t count = pipnn->SourceIdCount();
        StreamWriter::WriteObj(writer, count);
        Vector<uint32_t> source_lengths(count, 0, allocator_);
        for (uint64_t i = 0; i < count; ++i) {
            source_lengths[i] = static_cast<uint32_t>(pipnn->SourceId(i).size());
        }
        StreamWriter::WriteVector(writer, source_lengths);
        StreamWriter::WriteVector(writer, pipnn->source_id_bytes);
        StreamWriter::WriteVector(writer, pipnn->fingerprints);
        write_compact_offsets_u16(writer, pipnn->offsets, allocator_, "candidate");
        StreamWriter::WriteVector(writer, pipnn->targets);
        StreamWriter::WriteVector(writer, pipnn->distances);
        StreamWriter::WriteVector(writer, pipnn->hashes);
        StreamWriter::WriteVector(writer, pipnn->inner_ids);
        write_compact_offsets_u16(writer, pipnn->graph_offsets, allocator_, "graph");
        StreamWriter::WriteVector(writer, pipnn->graph_targets);
        StreamWriter::WriteVector(writer, pipnn->graph_distances);

        const uint8_t route_flag = pipnn->has_route ? 1 : 0;
        StreamWriter::WriteObj(writer, route_flag);
        if (pipnn->has_route) {
            const uint64_t leaf_count =
                pipnn->leaf_offsets.empty() ? 0 : pipnn->leaf_offsets.size() - 1;
            StreamWriter::WriteObj(writer, leaf_count);
            Vector<uint32_t> leaf_sizes(leaf_count, 0, allocator_);
            for (uint64_t i = 0; i < leaf_count; ++i) {
                if (pipnn->leaf_offsets[i + 1] < pipnn->leaf_offsets[i]) {
                    throw VsagException(ErrorType::INVALID_ARGUMENT,
                                        "non-monotonic PiPNN leaf offsets");
                }
                const uint64_t leaf_size = pipnn->leaf_offsets[i + 1] - pipnn->leaf_offsets[i];
                if (leaf_size > std::numeric_limits<uint32_t>::max()) {
                    throw VsagException(ErrorType::INVALID_ARGUMENT,
                                        "PiPNN leaf size exceeds uint32_t limit");
                }
                leaf_sizes[i] = static_cast<uint32_t>(leaf_size);
            }
            StreamWriter::WriteVector(writer, leaf_sizes);
            StreamWriter::WriteVector(writer, pipnn->leaf_members);
            StreamWriter::WriteVector(writer, pipnn->leaf_reuse_age);
            write_route(writer, pipnn->route);
        }

        const uint8_t cng_flag = pipnn->has_cng_final ? 1 : 0;
        StreamWriter::WriteObj(writer, cng_flag);
        if (pipnn->has_cng_final) {
            write_compact_offsets_u16(writer, pipnn->cng_final_offsets, allocator_, "CNG final");
            StreamWriter::WriteVector(writer, pipnn->cng_final_targets);
        }
    }
}

void
BuildCache::Deserialize(StreamReader& reader) {
    BuildCache result(allocator_);
    uint64_t source_ids_size = 0;
    StreamReader::ReadObj(reader, source_ids_size);
    uint64_t version = 0;
    const bool versioned = source_ids_size == std::numeric_limits<uint64_t>::max();
    if (versioned) {
        StreamReader::ReadObj(reader, version);
        if (version != 1 and version != 2 and version != 3) {
            throw VsagException(ErrorType::INVALID_BINARY, "unsupported PiPNN cache version");
        }
        StreamReader::ReadObj(reader, source_ids_size);
    }
    if (source_ids_size > remaining_bytes(reader) / (sizeof(uint64_t) * 2)) {
        throw VsagException(ErrorType::INVALID_BINARY, "corrupted build cache source-id count");
    }
    result.source_ids_.reserve(source_ids_size);
    for (uint64_t i = 0; i < source_ids_size; ++i) {
        auto source_id = read_string(reader);
        result.source_ids_.push_back(source_id);
        Vector<InnerIdType> neighbors(allocator_);
        read_neighbors(reader, neighbors);
        if (!neighbors.empty()) {
            result.neighbors_.emplace(std::move(source_id), std::move(neighbors));
        }
    }
    if (versioned) {
        auto snapshot = std::make_shared<PiPNNBuildCache>(allocator_);
        snapshot->policy = read_string(reader);
        uint64_t count = 0;
        StreamReader::ReadObj(reader, count);
        auto read_vector = [&](auto& values) {
            using Value = typename std::decay_t<decltype(values)>::value_type;
            uint64_t size = 0;
            StreamReader::ReadObj(reader, size);
            if (size > remaining_bytes(reader) / sizeof(Value)) {
                throw VsagException(ErrorType::INVALID_BINARY, "corrupted PiPNN vector length");
            }
            values.resize(size);
            if (size > 0) {
                reader.Read(reinterpret_cast<char*>(values.data()), size * sizeof(Value));
            }
        };
        if (version == 3) {
            Vector<uint32_t> source_lengths(allocator_);
            read_vector(source_lengths);
            if (source_lengths.size() != count) {
                throw VsagException(ErrorType::INVALID_BINARY, "corrupted PiPNN source lengths");
            }
            read_vector(snapshot->source_id_bytes);
            snapshot->source_id_offsets.resize(count + 1);
            snapshot->source_id_offsets[0] = 0;
            for (uint64_t i = 0; i < count; ++i) {
                snapshot->source_id_offsets[i + 1] =
                    snapshot->source_id_offsets[i] + source_lengths[i];
            }
            if (snapshot->source_id_offsets.back() != snapshot->source_id_bytes.size()) {
                throw VsagException(ErrorType::INVALID_BINARY,
                                    "corrupted PiPNN source byte length");
            }
        } else {
            if (count > remaining_bytes(reader) / sizeof(uint64_t)) {
                throw VsagException(ErrorType::INVALID_BINARY, "corrupted PiPNN source count");
            }
            snapshot->source_id_offsets.reserve(count + 1);
            snapshot->source_id_offsets.push_back(0);
            for (uint64_t i = 0; i < count; ++i) {
                uint64_t len = 0;
                StreamReader::ReadObj(reader, len);
                require_remaining(reader, len, "string");
                const uint64_t prev = snapshot->source_id_bytes.size();
                snapshot->source_id_bytes.resize(prev + len);
                if (len > 0) {
                    reader.Read(snapshot->source_id_bytes.data() + prev, len);
                }
                snapshot->source_id_offsets.push_back(snapshot->source_id_bytes.size());
            }
        }
        validate_unique_source_ids(*snapshot, allocator_);
        read_vector(snapshot->fingerprints);
        if (version == 3) {
            read_compact_offsets_u16(reader, snapshot->offsets, count, allocator_, "offsets");
        } else {
            read_vector(snapshot->offsets);
        }
        read_vector(snapshot->targets);
        read_vector(snapshot->distances);
        if (snapshot->fingerprints.size() != count or snapshot->offsets.size() != count + 1 or
            snapshot->offsets.front() != 0 or
            snapshot->offsets.back() != snapshot->targets.size() or
            snapshot->targets.size() != snapshot->distances.size() or
            not std::is_sorted(snapshot->offsets.begin(), snapshot->offsets.end())) {
            throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN cache offsets");
        }
        for (const auto target : snapshot->targets) {
            if (target >= count) {
                throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN cache target");
            }
        }
        if (version >= 2) {
            read_vector(snapshot->hashes);
            read_vector(snapshot->inner_ids);
            if (version == 3) {
                read_compact_offsets_u16(
                    reader, snapshot->graph_offsets, count, allocator_, "graph offsets");
            } else {
                read_vector(snapshot->graph_offsets);
            }
            read_vector(snapshot->graph_targets);
            read_vector(snapshot->graph_distances);
            if (snapshot->hashes.size() != snapshot->targets.size() or
                snapshot->inner_ids.size() != count or
                snapshot->graph_offsets.size() != count + 1 or
                snapshot->graph_offsets.front() != 0 or
                snapshot->graph_offsets.back() != snapshot->graph_targets.size() or
                snapshot->graph_distances.size() != snapshot->graph_targets.size() or
                not std::is_sorted(snapshot->graph_offsets.begin(),
                                   snapshot->graph_offsets.end())) {
                throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN graph cache offsets");
            }
            for (const auto target : snapshot->graph_targets) {
                if (target >= count) {
                    throw VsagException(ErrorType::INVALID_BINARY,
                                        "invalid PiPNN graph cache target");
                }
            }
            Vector<uint64_t> graph_seen(count, std::numeric_limits<uint64_t>::max(), allocator_);
            for (uint64_t row = 0; row < count; ++row) {
                const auto begin =
                    snapshot->targets.begin() + static_cast<int64_t>(snapshot->offsets[row]);
                const auto end =
                    snapshot->targets.begin() + static_cast<int64_t>(snapshot->offsets[row + 1]);
                if (std::adjacent_find(begin, end, std::greater_equal<InnerIdType>{}) != end) {
                    throw VsagException(ErrorType::INVALID_BINARY, "unsorted PiPNN candidate row");
                }
                if (std::find(begin, end, row) != end) {
                    throw VsagException(ErrorType::INVALID_BINARY, "PiPNN candidate self-edge");
                }
                for (uint64_t edge = snapshot->graph_offsets[row];
                     edge < snapshot->graph_offsets[row + 1];
                     ++edge) {
                    const auto target = snapshot->graph_targets[edge];
                    if (target == row or graph_seen[target] == row) {
                        throw VsagException(ErrorType::INVALID_BINARY,
                                            "PiPNN graph self-edge or duplicate target");
                    }
                    graph_seen[target] = row;
                    const auto candidate = std::lower_bound(begin, end, target);
                    if (candidate == end or *candidate != target or
                        snapshot->graph_distances[edge] !=
                            snapshot->distances[static_cast<uint64_t>(candidate -
                                                                      snapshot->targets.begin())]) {
                        throw VsagException(ErrorType::INVALID_BINARY,
                                            "PiPNN graph edge does not match its candidate row");
                    }
                }
            }
        }
        if (version == 3) {
            uint8_t route_flag = 0;
            StreamReader::ReadObj(reader, route_flag);
            if (route_flag > 1) {
                throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN route flag");
            }
            if (route_flag == 1) {
                snapshot->has_route = true;
                uint64_t leaf_count = 0;
                StreamReader::ReadObj(reader, leaf_count);
                Vector<uint32_t> leaf_sizes(allocator_);
                read_vector(leaf_sizes);
                if (leaf_sizes.size() != leaf_count) {
                    throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN leaf sizes");
                }
                read_vector(snapshot->leaf_members);
                read_vector(snapshot->leaf_reuse_age);
                if (snapshot->leaf_reuse_age.size() != leaf_count) {
                    throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN leaf ages");
                }
                snapshot->leaf_offsets.resize(leaf_count + 1);
                snapshot->leaf_offsets[0] = 0;
                for (uint64_t i = 0; i < leaf_count; ++i) {
                    snapshot->leaf_offsets[i + 1] = snapshot->leaf_offsets[i] + leaf_sizes[i];
                }
                if (snapshot->leaf_offsets.back() != snapshot->leaf_members.size()) {
                    throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN leaf offsets");
                }
                for (const auto member : snapshot->leaf_members) {
                    if (member >= count) {
                        throw VsagException(ErrorType::INVALID_BINARY,
                                            "invalid PiPNN leaf member");
                    }
                }
                read_route(reader, snapshot->route, count, leaf_count, 0);
            }

            uint8_t cng_flag = 0;
            StreamReader::ReadObj(reader, cng_flag);
            if (cng_flag > 1) {
                throw VsagException(ErrorType::INVALID_BINARY, "invalid PiPNN CNG flag");
            }
            if (cng_flag == 1) {
                snapshot->has_cng_final = true;
                read_compact_offsets_u16(
                    reader, snapshot->cng_final_offsets, count, allocator_, "CNG final offsets");
                read_vector(snapshot->cng_final_targets);
                if (snapshot->cng_final_offsets.back() != snapshot->cng_final_targets.size()) {
                    throw VsagException(ErrorType::INVALID_BINARY,
                                        "invalid PiPNN CNG final offsets");
                }
                Vector<uint64_t> cng_seen(count, std::numeric_limits<uint64_t>::max(), allocator_);
                for (uint64_t row = 0; row < count; ++row) {
                    for (uint64_t edge = snapshot->cng_final_offsets[row];
                         edge < snapshot->cng_final_offsets[row + 1];
                         ++edge) {
                        const auto target = snapshot->cng_final_targets[edge];
                        if (target >= count or target == row or cng_seen[target] == row) {
                            throw VsagException(ErrorType::INVALID_BINARY,
                                                "invalid PiPNN CNG final target");
                        }
                        cng_seen[target] = row;
                    }
                }
            }
        }
        result.pipnn = std::move(snapshot);
    }
    source_ids_.swap(result.source_ids_);
    neighbors_.swap(result.neighbors_);
    pipnn = std::move(result.pipnn);
}

const Vector<InnerIdType>*
BuildCache::FindNeighborInnerIds(const std::string& source_id) const {
    auto it = neighbors_.find(source_id);
    if (it == neighbors_.end()) {
        return nullptr;
    }
    return &it->second;
}

std::vector<std::string>
BuildCache::GetNeighbors(const std::string& source_id) const {
    std::vector<std::string> result;
    auto it = neighbors_.find(source_id);
    if (it == neighbors_.end()) {
        return result;
    }
    const auto& inner_ids = it->second;
    result.reserve(inner_ids.empty() ? 0 : inner_ids.size() - 1);
    for (uint64_t i = 1; i < inner_ids.size(); ++i) {
        const auto& inner_id = inner_ids[i];
        if (static_cast<uint64_t>(inner_id) < source_ids_.size()) {
            result.push_back(source_ids_[inner_id]);
        }
    }
    return result;
}

}  // namespace vsag
