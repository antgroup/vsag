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

#include "lean128.h"
#include "unittest.h"

namespace vsag::lean128 {
namespace {

// Sources 129..159 lie outside 0's neighborhood. Only relays 60 and 61 have
// removable edges, and neither is a candidate for any target other than 0 or 1.
struct CrossCase {
    std::vector<std::array<Candidate, 128>> near;
    std::vector<std::vector<uint32_t>> rows;

    CrossCase() : near(160), rows(160) {
        rows[0] = {1};
        rows[60] = {1};
        rows[61] = {1};
        for (uint32_t t = 0; t < rows.size(); ++t) {
            uint32_t n = 0;
            for (uint32_t v = 0; n < 128; ++v) {
                if (v == t || (t > 1 && (v == 60 || v == 61)) || (t == 1 && v > 97 && v < 129)) {
                    continue;
                }
                near[t][n] = {v, static_cast<float>(n + 1)};
                ++n;
            }
        }
    }

    void
    Link(uint32_t first, uint32_t count, uint32_t relay) {
        for (uint32_t i = first; i < first + count; ++i) {
            rows[i].push_back(relay);
        }
    }

    [[nodiscard]] Graph
    Run(uint16_t cost = 32000) const {
        Graph original;
        original.offsets.push_back(0);
        for (const auto& row : rows) {
            original.edges.insert(original.edges.end(), row.begin(), row.end());
            original.offsets.push_back(original.edges.size());
        }
        std::vector<uint16_t> costs(original.edges.size(), LOCKED);
        costs[original.offsets[60]] = cost;
        costs[original.offsets[61]] = cost;
        Graph result = original;
        refine_cross(Context{0, near}, original, costs, result);
        REQUIRE(result.offsets == original.offsets);
        CHECK(result.Row(0).front() == 1);
        return result;
    }
};

TEST_CASE("Lean128 counts distinct external pairs and keeps the shortest optimal prefix",
          "[ut][pipnn][lean128]") {
    CrossCase test;
    test.Link(129, 15, 60);
    // Second path reaches 15 sources but three of them already use the
    // first relay. Exactly 12 new pairs only tie the per-swap penalty.
    test.Link(141, 15, 61);
    const auto one = test.Run();
    CHECK(one.Row(60).front() == 0);
    CHECK(one.Row(61).front() == 1);
    // Shift the second group by one. The second swap now adds 13 new pairs.
    test.rows[141].pop_back();
    test.Link(156, 1, 61);
    const auto both = test.Run();
    CHECK(both.Row(60).front() == 0);
    CHECK(both.Row(61).front() == 0);
}

TEST_CASE("Lean128 protects existing entrances and respects same-row donor locks",
          "[ut][pipnn][lean128]") {
    CrossCase test;
    test.Link(129, 15, 60);
    SECTION("a sufficiently profitable same-row swap is committed") {
        CHECK(test.Run().Row(60).front() == 0);
    }
    SECTION("a local lock rules out the swap") {
        CHECK(test.Run(LOCKED).Row(60).front() == 1);
    }
    SECTION("do not remove the only direct external entrance to 1") {
        test.near[1][59].id = 123;
        CHECK(test.Run().Row(60).front() == 1);
    }
    SECTION("do not remove the only complete external path to 1") {
        test.near[1][97].id = 123;
        CHECK(test.Run().Row(60).front() == 1);
    }
}

}  // namespace
}  // namespace vsag::lean128
