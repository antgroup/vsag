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
#include <set>
#include <utility>

#include "search_session_fixture.h"
#include "search_session_statistics.h"
#include "vsag/search_session.h"

using namespace search_session_test;

TEST_CASE("HGraph dynamic session changes ef and demand without resetting work",
          "[ut][ft][hgraph][search_session]") {
    auto index = make_session_index();
    float value = kBeforeFirstVector;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value));
    REQUIRE(opened.has_value());
    std::set<int64_t> seen;
    uint64_t total = 0;
    struct Round {
        uint64_t ef;
        uint64_t demand;
        uint64_t expected_initializations;
    };
    const Round rounds[] = {{4, 2, 1}, {9, 2, 0}, {3, 6, 0}};
    for (const auto& [ef, demand, expected_initializations] : rounds) {
        CAPTURE(ef, demand);
        const vsag::SearchSessionNextOptions options{demand, SessionSearchParameters(ef)};
        auto page = opened.value()->Next(options);
        REQUIRE(page.has_value());
        const auto effort = std::max(ef, options.max_candidates);
        total += effort;
        REQUIRE(SessionCounter(page.value(), "round_expanded") == effort);
        REQUIRE(SessionCounter(page.value(), "expanded") == total);
        REQUIRE(SessionCounter(page.value(), "routing_runs") == 1);
        REQUIRE(SessionCounter(page.value(), "round_routing_runs") == expected_initializations);
        REQUIRE(SessionCounter(page.value(), "round_computer_creations") ==
                expected_initializations);
        REQUIRE(SessionCounter(page.value(), "scored") <= kCount);
        for (int64_t i = 0; i < page.value()->GetDim(); ++i) {
            REQUIRE(seen.insert(page.value()->GetIds()[i]).second);
        }
    }
}

TEST_CASE("HGraph native session resumes expansion and reuses scores and computers",
          "[ut][hgraph][search_session]") {
    auto index = make_session_index();
    float value = kBeforeFirstVector;
    constexpr uint64_t ef = 8;
    constexpr int64_t page_size = 4;
    const auto params =
        SessionSearchParameters(ef, vsag::JsonType::Parse(R"({"hgraph":{"parallelism":1}})"));
    auto opened = index->OpenSearchSession(MakeSessionQuery(value), page_size, params);
    REQUIRE(opened.has_value());
    auto session = std::move(opened.value());
    auto first = session->Next(page_size);
    REQUIRE(first.has_value());
    const auto first_expanded = SessionCounter(first.value(), "expanded");
    REQUIRE(first_expanded == ef);
    REQUIRE(first_expanded < kCount);
    REQUIRE(SessionCounter(first.value(), "routing_runs") == 1);
    REQUIRE(SessionCounter(first.value(), "computers") == 1);
    auto second = session->Next(page_size);
    REQUIRE(second.has_value());
    REQUIRE(SessionCounter(second.value(), "expanded") == first_expanded + ef);
    REQUIRE(SessionCounter(second.value(), "routing_runs") == 1);
    REQUIRE(SessionCounter(second.value(), "computers") == 1);
    REQUIRE(SessionCounter(second.value(), "scored") >= SessionCounter(first.value(), "scored"));
    std::set<int64_t> ids;
    for (auto page : {first.value(), second.value()}) {
        for (int64_t i = 0; i < page->GetDim(); ++i) {
            REQUIRE(ids.insert(page->GetIds()[i]).second);
        }
    }
    uint64_t calls = 2;
    uint64_t scored = 0;
    uint64_t expanded_total = 0;
    while (session->HasMore()) {
        CAPTURE(calls);
        REQUIRE(++calls <= kCount);
        auto page = session->Next(page_size);
        REQUIRE(page.has_value());
        scored = SessionCounter(page.value(), "scored");
        expanded_total = SessionCounter(page.value(), "expanded");
        REQUIRE(scored <= kCount);  // Each internal id is scored at most once, including routing.
        REQUIRE(SessionCounter(page.value(), "routing_runs") == 1);
        REQUIRE(SessionCounter(page.value(), "computers") == 1);
        for (int64_t i = 0; i < page.value()->GetDim(); ++i) {
            REQUIRE(ids.insert(page.value()->GetIds()[i]).second);
        }
    }
    // HGraph can contain vertices outside the routed entry's directed component.
    // Every discovered bottom vertex must be expanded and emitted exactly once;
    // routing may additionally score vertices outside that component.
    REQUIRE(ids.size() > 16);
    REQUIRE(expanded_total == ids.size());
    REQUIRE(scored >= ids.size());
    auto terminal = session->Next(page_size);
    REQUIRE(terminal.has_value());
    REQUIRE(terminal.value()->GetDim() == 0);
}
