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

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "algorithm/hgraph/hgraph_continue_session.h"
#include "algorithm/hgraph/hgraph_continue_session_routing.h"
#include "impl/searcher/searcher_utils.h"

TEST_CASE("HGraph native routing crosses cyclic unrankable bridges",
          "[ut][hgraph][search_session]") {
    std::vector<std::vector<vsag::InnerIdType>> graph{{1}, {0, 2}, {1, 3}, {2}};
    std::vector<float> scores{std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN(),
                              0.25F};
    std::vector<uint64_t> calls(4);
    auto entry = vsag::FindFiniteSessionRoute(
        0,
        [&](vsag::InnerIdType id) {
            ++calls[id];
            return scores[id];
        },
        [&](vsag::InnerIdType id) { return graph[id]; });
    REQUIRE(entry == 3);
    for (auto count : calls) {
        REQUIRE(count == 1);
    }
    scores[3] = std::numeric_limits<float>::infinity();
    REQUIRE(vsag::FindFiniteSessionRoute(
                0,
                [&](vsag::InnerIdType id) { return scores[id]; },
                [&](vsag::InnerIdType id) { return graph[id]; }) == 0);
}

TEST_CASE("HGraph native nonfinite priorities match legacy bridge and result eligibility",
          "[ut][hgraph][search_session]") {
    vsag::InnerSearchParam params;
    for (float distance :
         {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        REQUIRE(vsag::is_result_distance_eligible<vsag::KNN_SEARCH>(distance, params));
        REQUIRE(-vsag::traversal_priority(distance) < -vsag::traversal_priority(0.25F));
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    REQUIRE_FALSE(vsag::is_result_distance_eligible<vsag::KNN_SEARCH>(nan, params));
    REQUIRE(-vsag::traversal_priority(nan) < -vsag::traversal_priority(0.25F));
    params.distance_threshold = 1.0F;
    REQUIRE_FALSE(vsag::is_result_distance_eligible<vsag::KNN_SEARCH>(
        std::numeric_limits<float>::infinity(), params));
    REQUIRE_FALSE(vsag::is_result_distance_eligible<vsag::KNN_SEARCH>(
        -std::numeric_limits<float>::infinity(), params));
}

static_assert(not std::is_constructible_v<vsag::HGraphContinueSession,
                                          const vsag::HGraph&,
                                          std::shared_ptr<const vsag::InnerIndexInterface>,
                                          vsag::DatasetPtr,
                                          std::string,
                                          vsag::FilterPtr,
                                          vsag::Allocator*>);

TEST_CASE("HGraph session safety guards reject unrepresentable bytes and invalid ids",
          "[ut][hgraph][search_session]") {
    const uint64_t limit = std::numeric_limits<std::size_t>::max();
    REQUIRE(vsag::CheckedSessionBytes(0, limit) == 0);
    REQUIRE(vsag::CheckedSessionBytes(limit, 0) == 0);
    REQUIRE(vsag::CheckedSessionBytes(limit / 8, 8) == (limit / 8) * 8);
    REQUIRE_THROWS_AS(vsag::CheckedSessionBytes(limit / 8 + 1, 8), vsag::VsagException);
    REQUIRE_THROWS_AS(vsag::CheckedSessionBytes(2, limit), vsag::VsagException);
    REQUIRE_NOTHROW(vsag::ValidateSessionId(3, 4));
    REQUIRE_THROWS_AS(vsag::ValidateSessionId(4, 4), vsag::VsagException);
    REQUIRE_THROWS_AS(vsag::ValidateSessionId(0, 0), vsag::VsagException);
    REQUIRE_THROWS_AS(vsag::ValidateSessionId(std::numeric_limits<vsag::InnerIdType>::max(), 4),
                      vsag::VsagException);
}

TEST_CASE("Search session payload statistics saturate without overflow",
          "[ut][ft][search_session]") {
    const auto limit = std::numeric_limits<uint64_t>::max();
    REQUIRE(vsag::SaturatingSessionPayload(2, 3, 4) == 14);
    REQUIRE(vsag::SaturatingSessionPayload(0, limit, 1) == limit);
    REQUIRE(vsag::SaturatingSessionPayload(0, limit, 2) == limit);
    REQUIRE(vsag::SaturatingSessionPayload(limit - 1, 2, 1) == limit);
    REQUIRE(vsag::SaturatingSessionPayload(limit - 4, 1, 4) == limit);
    REQUIRE(vsag::SaturatingSessionPayload(limit, 0, limit) == limit);
    REQUIRE(vsag::SaturatingSessionPayload(7, limit, 0) == 7);
}

TEST_CASE("Search session nonfinite routing has a bounded visited registry",
          "[ut][ft][search_session]") {
    constexpr uint64_t visit_limit = 4;
    constexpr auto first_node = vsag::InnerIdType{0};
    constexpr auto last_allowed_node = static_cast<vsag::InnerIdType>(visit_limit - 1);
    auto nan_score = [](vsag::InnerIdType) { return std::numeric_limits<float>::quiet_NaN(); };
    uint64_t expanded = 0;
    auto neighbors = [&](vsag::InnerIdType id) {
        ++expanded;
        return std::vector<vsag::InnerIdType>{static_cast<vsag::InnerIdType>(id + 1)};
    };
    REQUIRE_THROWS_AS(vsag::FindFiniteSessionRoute(first_node, nan_score, neighbors, visit_limit),
                      vsag::VsagException);
    REQUIRE(expanded == visit_limit);
    auto finite_exit = [](vsag::InnerIdType id) {
        return id == last_allowed_node ? 1.0F : std::numeric_limits<float>::quiet_NaN();
    };
    REQUIRE(vsag::FindFiniteSessionRoute(first_node, finite_exit, neighbors, visit_limit) ==
            last_allowed_node);
}
