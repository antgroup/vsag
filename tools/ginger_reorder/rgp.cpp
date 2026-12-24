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

#include "rgp.h"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#include "ginger/graph/csr_graph.h"
#include "ginger/reordering/recursive_graph_partitioning.h"

extern "C" __attribute__((visibility("default"))) int
vsag_ginger_rgp(
    void* ctx, vsag_read_row read_row, uint32_t n, uint32_t max_degree, uint32_t* old_to_new) try {
    if (n == 0) {
        return 0;
    }
    if (read_row == nullptr or old_to_new == nullptr or n > INT32_MAX) {
        return -1;
    }

    // Reuse the degree table as offsets. Allocate the complete edge array
    // once, then discard self-links and repeated IDs while copying each row.
    std::vector<int64_t> offsets(static_cast<size_t>(n) + 1);
    std::vector<ginger::GingerNodeId> targets;
    size_t total = 0;
    uint32_t max_seen = 0;
    for (uint32_t u = 0; u < n; ++u) {
        const int64_t degree = read_row(ctx, u, nullptr, 0);
        if (degree < 0 or degree > max_degree or
            static_cast<uint64_t>(degree) > targets.max_size() - total) {
            return -2;
        }
        offsets[u] = degree;
        total += degree;
        max_seen = std::max(max_seen, static_cast<uint32_t>(degree));
    }
    targets.resize(total);
    std::vector<uint32_t> scratch(max_seen);
    int64_t cursor = 0;
    for (uint32_t u = 0; u < n; ++u) {
        const auto degree = offsets[u];
        offsets[u] = cursor;
        if (degree == 0) {
            continue;
        }
        if (read_row(ctx, u, scratch.data(), max_seen) != degree) {
            return -2;
        }
        for (int64_t j = 0; j < degree; ++j) {
            const uint32_t v = scratch[j];
            if (v >= n or (j > 0 and v < scratch[j - 1])) {
                return -3;
            }
            if (v != u and (j == 0 or v != scratch[j - 1])) {
                targets[cursor++] = static_cast<ginger::GingerNodeId>(v);
            }
        }
    }
    if (cursor == 0) {
        std::iota(old_to_new, old_to_new + n, 0U);
        return 0;
    }
    offsets[n] = cursor;
    targets.resize(cursor);
    ginger::CSRGraph graph(std::move(offsets), std::move(targets));
    const auto ids = ginger::ComputeRecursiveGraphPartitioningReordering(graph);
    if (ids.size() != n) {
        return -4;
    }
    std::vector<uint8_t> seen(n);
    for (const auto v : ids) {
        if (v < 0 or static_cast<uint32_t>(v) >= n or seen[v]) {
            return -4;
        }
        seen[v] = 1;
    }
    std::copy(ids.begin(), ids.end(), old_to_new);
    return 0;
} catch (...) {
    return -5;
}
