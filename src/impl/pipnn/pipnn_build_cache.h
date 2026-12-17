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

#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <type_traits>

#include "json_wrapper.h"
#include "pipnn_incremental.h"
#include "typing.h"

namespace vsag {

// Self-contained PiPNN snapshot. Candidate and adjacency IDs are local indices.
// Original graph IDs are retained for optional strict tie-ordering validation.
// Source fingerprints refer to the original raw input, independent of index quantization.
struct PiPNNBuildCache {
    explicit PiPNNBuildCache(Allocator* allocator)
        : source_id_bytes(allocator),
          source_id_offsets(allocator),
          fingerprints(allocator),
          offsets(allocator),
          targets(allocator),
          distances(allocator),
          hashes(allocator),
          inner_ids(allocator),
          graph_offsets(allocator),
          graph_targets(allocator),
          graph_distances(allocator),
          leaf_offsets(allocator),
          leaf_members(allocator),
          leaf_reuse_age(allocator),
          cng_final_offsets(allocator),
          cng_final_targets(allocator),
          reuse_mask(allocator) {
    }

    std::string policy;
    Vector<char> source_id_bytes;
    Vector<uint64_t> source_id_offsets;
    Vector<uint64_t> fingerprints;
    Vector<uint64_t> offsets;
    Vector<InnerIdType> targets;
    Vector<uint16_t> distances;
    Vector<uint16_t> hashes;
    Vector<InnerIdType> inner_ids;
    Vector<uint64_t> graph_offsets;
    Vector<InnerIdType> graph_targets;
    Vector<uint16_t> graph_distances;
    bool has_route{false};
    PiPNNRoute route;
    Vector<uint64_t> leaf_offsets;
    Vector<uint32_t> leaf_members;
    Vector<uint16_t> leaf_reuse_age;
    bool has_cng_final{false};
    Vector<uint64_t> cng_final_offsets;
    Vector<InnerIdType> cng_final_targets;
    // Internal comparison switches; never serialized or exposed as index parameters.
    bool reuse_final_graph{true};
    bool strict_tie_order{false};
    uint64_t reused_graph_rows{0};
    uint64_t certificate_rows{0};
    uint64_t reused_rows{0};  // Diagnostics for the last build, not serialized.
    Vector<uint8_t> reuse_mask;
    using PhaseTimes = std::array<double, 8>;
    PhaseTimes phase_seconds{};

    [[nodiscard]] uint64_t
    SourceIdCount() const {
        return source_id_offsets.empty() ? 0 : source_id_offsets.size() - 1;
    }

    [[nodiscard]] std::string_view
    SourceId(uint64_t index) const {
        const uint64_t begin = source_id_offsets[index];
        const uint64_t end = source_id_offsets[index + 1];
        return {source_id_bytes.data() + begin, static_cast<size_t>(end - begin)};
    }

    void
    ClearSourceIds() {
        source_id_bytes.clear();
        source_id_offsets.clear();
    }

    void
    ReserveSourceIds(uint64_t count, uint64_t total_bytes) {
        source_id_offsets.reserve(count + 1);
        source_id_bytes.reserve(total_bytes);
    }

    void
    AppendSourceId(std::string_view id) {
        if (source_id_offsets.empty()) {
            source_id_offsets.push_back(0);
        }
        source_id_bytes.insert(source_id_bytes.end(), id.begin(), id.end());
        source_id_offsets.push_back(source_id_bytes.size());
    }

    void
    SetSourceIds(std::initializer_list<std::string_view> ids) {
        ClearSourceIds();
        uint64_t total_bytes = 0;
        for (const auto id : ids) {
            total_bytes += id.size();
        }
        ReserveSourceIds(ids.size(), total_bytes);
        source_id_offsets.push_back(0);
        for (const auto id : ids) {
            source_id_bytes.insert(source_id_bytes.end(), id.begin(), id.end());
            source_id_offsets.push_back(source_id_bytes.size());
        }
    }

    [[nodiscard]] static uint64_t
    RouteMemoryBytes(const PiPNNRoute& node) {
        uint64_t bytes = static_cast<uint64_t>(node.leaders.capacity()) * sizeof(uint32_t) +
                         static_cast<uint64_t>(node.children.capacity()) * sizeof(PiPNNRoute);
        for (const auto& child : node.children) {
            bytes += RouteMemoryBytes(child);
        }
        return bytes;
    }

    [[nodiscard]] uint64_t
    GetMemoryUsage() const {
        auto buffer_bytes = [](const auto& values) {
            using Value = typename std::decay_t<decltype(values)>::value_type;
            return static_cast<uint64_t>(values.capacity()) * sizeof(Value);
        };
        auto string_bytes = [](const std::string& value) -> uint64_t {
            const auto data = reinterpret_cast<std::uintptr_t>(value.data());
            const auto object = reinterpret_cast<std::uintptr_t>(&value);
            // Small strings already occupy space inside the string object/vector slot.
            return data >= object and data - object < sizeof(value) ? 0 : value.capacity() + 1;
        };
        uint64_t bytes = sizeof(*this) + string_bytes(policy);
        bytes += buffer_bytes(source_id_bytes) + buffer_bytes(source_id_offsets);
        bytes += buffer_bytes(fingerprints) + buffer_bytes(offsets);
        bytes += buffer_bytes(targets) + buffer_bytes(distances) + buffer_bytes(hashes);
        bytes += buffer_bytes(inner_ids) + buffer_bytes(graph_offsets);
        bytes += buffer_bytes(graph_targets) + buffer_bytes(graph_distances);
        bytes += buffer_bytes(leaf_offsets) + buffer_bytes(leaf_members);
        bytes += buffer_bytes(leaf_reuse_age);
        bytes += buffer_bytes(cng_final_offsets) + buffer_bytes(cng_final_targets);
        bytes += buffer_bytes(reuse_mask);
        if (has_route) {
            bytes += RouteMemoryBytes(route);
        }
        return bytes;
    }

    [[nodiscard]] JsonType
    GetBuildStats() const {
        constexpr std::array<const char*, std::tuple_size_v<PhaseTimes>> phases = {"prepare",
                                                                                   "cache_match",
                                                                                   "partition",
                                                                                   "leaf_and_merge",
                                                                                   "graph",
                                                                                   "capture",
                                                                                   "cng_forward",
                                                                                   "cng_reverse"};
        JsonType result;
        for (uint64_t i = 0; i < phases.size(); ++i) {
            result["phase_seconds"][phases[i]].SetFloat(static_cast<float>(phase_seconds[i]));
        }
        result["reused_rows"].SetUint64(reused_rows);
        result["reused_graph_rows"].SetUint64(reused_graph_rows);
        result["certificate_rows"].SetUint64(certificate_rows);
        return result;
    }
};

}  // namespace vsag
