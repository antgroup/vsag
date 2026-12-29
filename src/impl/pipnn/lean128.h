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

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace vsag {
class Allocator;
class GraphInterface;
class MutexArray;
class SafeThreadPool;
namespace lean128 {

constexpr uint32_t INVALID_ID = UINT32_MAX;
constexpr uint16_t LOCKED = UINT16_MAX;

struct Candidate {
    uint32_t id;
    float distance;
};

using Neighbors = std::span<const std::array<Candidate, 128>>;

// Dense IDs within one batch. Stable edge offsets let each stage refer to the
// original graph even when a full row has exchanged several of its neighbors.
struct Graph {
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> edges;

    uint32_t
    Size() const {
        return offsets.empty() ? 0 : static_cast<uint32_t>(offsets.size() - 1);
    }

    std::span<const uint32_t>
    Row(uint32_t id) const {
        return std::span(edges).subspan(offsets[id], offsets[id + 1] - offsets[id]);
    }

    std::span<uint32_t>
    Row(uint32_t id) {
        return std::span(edges).subspan(offsets[id], offsets[id + 1] - offsets[id]);
    }
};

struct Context {
    uint32_t entry;
    Neighbors near;
    SafeThreadPool* pool{nullptr};
    uint64_t threads{1};

    void
    For(uint32_t count, const std::function<void(uint32_t, uint32_t)>& fn) const;
};

struct Arc {
    uint32_t from;
    uint64_t edge;
};

// Incoming rows, ordered by source. IDs for proposed edges follow all base edges.
class Reverse {
public:
    explicit Reverse(const Graph& graph, const Graph& extra = {});

    std::span<const Arc>
    Row(uint32_t id) const {
        return std::span(arcs_).subspan(offsets_[id], offsets_[id + 1] - offsets_[id]);
    }

private:
    std::vector<uint64_t> offsets_;
    std::vector<Arc> arcs_;
};

std::vector<uint32_t>
parents(const Graph& graph, uint32_t entry);

std::vector<uint16_t>
refine_local(const Context& ctx, const Graph& original, Graph& core);

void
refine_cross(const Context& ctx,
             const Graph& original,
             std::span<const uint16_t> costs,
             Graph& core);

void
connect(const Context& ctx, const Graph& original, std::span<const uint16_t> costs, Graph& core);

// Build-only refinement. All storage and IDs are borrowed from the current batch.
void
refine(GraphInterface& storage,
       const std::shared_ptr<MutexArray>& locks,
       std::span<const uint32_t> ids,
       std::span<const float* const> rows,
       uint64_t dim,
       uint32_t entry,
       Allocator* allocator,
       SafeThreadPool* pool,
       uint64_t threads);

}  // namespace lean128
}  // namespace vsag
