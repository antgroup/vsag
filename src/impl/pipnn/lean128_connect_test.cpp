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
#include <stdexcept>

#include "impl/thread_pool/safe_thread_pool.h"
#include "lean128.h"
#include "unittest.h"

namespace vsag::lean128 {

TEST_CASE("Lean128 bridges source components without spending the entry tree", "[ut][lean128]") {
    constexpr uint32_t count = 260;
    std::vector<std::array<Candidate, 128>> near(count);
    Graph original;
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = 0; j < 128; ++j) {
            near[i][j] = {(i + j + 1) % count, static_cast<float>(j)};
        }
        original.offsets.push_back(original.edges.size());
        if (i != 255 && i != 259) {
            original.edges.push_back(i + 1);
        }
        if (i == 257) {
            original.edges.push_back(256);
        }
        if (i == 2 || i == 3) {
            original.edges.push_back(20);
        }
    }
    original.offsets.push_back(original.edges.size());
    std::vector<uint16_t> costs(original.edges.size(), LOCKED);
    costs[original.offsets[2] + 1] = 0;  // Tree edge, never a valid donor.
    costs[original.offsets[3] + 1] = 1;
    bool possible = true;
    SECTION("use a nearby source") {
    }
    SECTION("fallback when all nearby sources are locked") {
        for (uint32_t i = 0; i < 128; ++i) {
            near[256][i].id = i + 50;
        }
    }
    SECTION("protect the last external entrance") {
        near[20][0].id = 2;
        near[20][1].id = 19;
        possible = false;
    }
    SECTION("a strict local path may be unique even on a non-tree edge") {
        near[21][0].id = 20;
        near[21][1].id = 3;
        possible = false;
    }
    SECTION("an alternate local relay makes a first leg replaceable") {
        near[21][0].id = 20;
        near[21][1].id = 4;
        near[21][2].id = 3;
        original.edges.insert(original.edges.begin() + original.offsets[5], 21);
        for (uint32_t i = 5; i <= count; ++i) {
            ++original.offsets[i];
        }
        costs.push_back(LOCKED);
    }
    SECTION("the last external two-hop witness must survive") {
        near[21][0].id = 20;
        near[21][1].id = 2;
        near[21][2].id = 19;
        possible = false;
    }
    auto core = original;
    connect({0, near}, original, costs, core);
    CHECK(core.offsets == original.offsets);
    CHECK(core.Row(2).back() == 20);
    const auto parent = parents(core, 0);
    if (possible) {
        CHECK(core.Row(3).back() == 256);
        CHECK(std::count(parent.begin(), parent.end(), INVALID_ID) == 1);
        const auto edges = core.edges;
        connect({0, near}, original, costs, core);
        CHECK(core.edges == edges);
    } else {
        CHECK(core.edges == original.edges);
        CHECK(parent[256] == INVALID_ID);
    }
}

TEST_CASE("Lean128 propagates worker errors and permits nested use", "[ut][lean128]") {
    auto pool = SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(2);
    Context ctx{0, {}, pool.get(), 2};
    REQUIRE_THROWS_AS(ctx.For(1024, [](uint32_t, uint32_t) { throw std::runtime_error("test"); }),
                      std::runtime_error);
    auto job = pool->GeneralEnqueue([&]() {
        uint32_t visited = 0;
        ctx.For(1024, [&](uint32_t begin, uint32_t end) { visited += end - begin; });
        return visited;
    });
    REQUIRE(job.get() == 1024);
}

}  // namespace vsag::lean128
