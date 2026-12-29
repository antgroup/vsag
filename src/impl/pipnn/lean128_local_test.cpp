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

#include <algorithm>
#include <array>
#include <vector>

#include "impl/thread_pool/safe_thread_pool.h"
#include "lean128.h"
#include "unittest.h"

namespace vsag::lean128 {
namespace {

std::vector<std::array<Candidate, 128>>
cyclic_neighbors(uint32_t n) {
    std::vector<std::array<Candidate, 128>> near(n);
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t i = 0; i < 128; ++i) {
            near[t][i] = {(t + i + 1) % n, static_cast<float>(i + 1)};
        }
    }
    return near;
}

Graph
make_graph(const std::vector<std::vector<uint32_t>>& rows) {
    Graph graph;
    graph.offsets.push_back(0);
    for (const auto& row : rows) {
        graph.edges.insert(graph.edges.end(), row.begin(), row.end());
        graph.offsets.push_back(graph.edges.size());
    }
    return graph;
}

TEST_CASE("Lean128 local requires strict progress and reserves an old predecessor",
          "[ut][lean128]") {
    // 1 -> 3 is the only possible donation. The path 1 -> 2 -> 3 is its only alternative.
    constexpr uint32_t count = 129;
    std::vector<std::vector<uint32_t>> rows(count);
    rows[0] = {1, 3};
    rows[1] = {2, 3, 4, 5};
    rows[2] = {3};
    rows[7] = {3};
    auto near = cyclic_neighbors(count);
    std::swap(near[3][0].id, near[3][127].id);  // relay 2
    std::swap(near[3][1].id, near[3][126].id);  // source 1
    std::swap(near[6][0].id, near[6][123].id);  // uncovered target 6 wants source 1
    const auto run = [&]() {
        const auto original = make_graph(rows);
        auto core = original;
        const auto prices = refine_local({0, near}, original, core);
        CHECK(core.offsets == original.offsets);
        for (auto t : {2, 4, 5}) {
            const auto row = core.Row(1);
            CHECK(std::find(row.begin(), row.end(), t) != row.end());
        }
        return std::make_pair(prices[original.offsets[1] + 1], core.edges);
    };
    SECTION("strictly closer relay allows the swap and gives the uncovered target an entrance") {
        const auto result = run();
        CHECK(result.first != LOCKED);
        rows[1] = {2, 4, 5, 6};
        CHECK(result.second == make_graph(rows).edges);
    }
    SECTION("an equally distant relay cannot replace the direct edge") {
        near[3][1].distance = near[3][0].distance;
        const auto result = run();
        CHECK(result.first == LOCKED);
        CHECK(result.second == make_graph(rows).edges);
    }
    SECTION("the first incoming edge of a disconnected target survives even with alternatives") {
        rows[0].clear();
        const auto result = run();
        CHECK(result.first != LOCKED);
        CHECK(result.second == make_graph(rows).edges);
    }
}

TEST_CASE("Lean128 full rows keep the entry tree and external witnesses", "[ut][lean128]") {
    constexpr uint32_t count = 1024;
    const auto near = cyclic_neighbors(count);
    std::vector<std::vector<uint32_t>> rows(count);
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = 1; j < 32; ++j) {
            rows[i].push_back((i + j) % count);
        }
        rows[i].push_back((i + count - 1) % count);
    }
    const auto original = make_graph(rows);
    auto core = original;
    const auto prices = refine_local({0, near}, original, core);
    REQUIRE(core.edges != original.edges);
    REQUIRE(core.offsets == original.offsets);
    const auto parent = parents(original, 0);
    const auto present = [&](uint32_t source, uint32_t t) {
        const auto row = core.Row(source);
        return std::find(row.begin(), row.end(), t) != row.end();
    };
    for (uint32_t t = 0; t < count; ++t) {
        if (t != 0) {
            REQUIRE(parent[t] != INVALID_ID);
            CHECK(present(parent[t], t));
        }
        auto row = core.Row(t);
        CHECK(row.front() == original.Row(t).front());
        std::array<uint32_t, 32> sorted;
        std::partial_sort_copy(row.begin(), row.end(), sorted.begin(), sorted.end());
        CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
        CHECK(!present(t, t));
        // For each external entrance retained on the original graph, both legs must
        // survive, even when every source that funds an addition is initially full.
        const auto before = (t + count - 1) % count;
        const auto relay = (t + 1) % count;
        CHECK(present(before, t));
        CHECK(present(relay, t));
        if (t > 31 && t + 31 < count) {
            // The first predecessor of the sole local relay is 31 steps behind it.
            const auto witness = relay - 31;
            CHECK(prices[original.offsets[witness] + 30] == LOCKED);
            CHECK(present(witness, relay));
        }
    }
    auto pool = SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(4);
    auto parallel = original;
    const auto parallel_prices = refine_local({0, near, pool.get(), 4}, original, parallel);
    CHECK(parallel.edges == core.edges);
    CHECK(parallel_prices == prices);
}

}  // namespace
}  // namespace vsag::lean128
