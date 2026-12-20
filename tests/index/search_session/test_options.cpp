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

#include "search_session_fixture.h"
#include "search_session_statistics.h"
#include "vsag/search_session.h"

using namespace search_session_test;

TEST_CASE("HGraph native session threshold and invalid options", "[ut][hgraph][search_session]") {
    auto index = make_session_index();
    float value = kBeforeFirstVector;
    constexpr float threshold = 2.0F;
    constexpr int64_t page_size = 4;
    auto query = MakeSessionQuery(value);
    for (const auto* params : {R"({"hgraph":{"ef_search":8,"parallelism":2}})",
                               R"({"hgraph":{"ef_search":8,"brute_force_threshold":0.5}})",
                               R"({"hgraph":{"ef_search":8,"rabitq_one_bit_search":true}})"}) {
        CAPTURE(params);
        REQUIRE_FALSE(index->OpenSearchSession(query, page_size, params).has_value());
    }
    auto opened =
        index->OpenSearchSession(query, page_size, SessionThresholdParameters(8, threshold));
    REQUIRE(opened.has_value());
    auto first = opened.value()->Next(page_size);
    REQUIRE(first.has_value());
    REQUIRE(first.value()->GetDim() == 2);
    for (int64_t i = 0; i < first.value()->GetDim(); ++i) {
        REQUIRE(first.value()->GetDistances()[i] <= threshold);
    }
    REQUIRE(opened.value()->HasMore());
}

TEST_CASE("HGraph native session invalid demand is retryable and skip keys are parsed",
          "[ut][hgraph][search_session]") {
    auto index = make_session_index();
    constexpr int64_t page_size = 4;
    constexpr int64_t invalid_demand = 0;
    float value = kBeforeFirstVector;
    auto query = MakeSessionQuery(value);
    // An escaped key must still be rejected; the same text in a string value is allowed.
    constexpr auto escaped_skip_key = R"({"hgraph":{"ef_search":8,"skip_\u0072atio":0.2}})";
    constexpr auto skip_in_note = R"({"hgraph":{"ef_search":8},"note":"skip_ratio"})";
    REQUIRE_FALSE(index->OpenSearchSession(query, page_size, escaped_skip_key).has_value());
    auto opened = index->OpenSearchSession(query, page_size, skip_in_note);
    REQUIRE(opened.has_value());
    auto invalid = opened.value()->Next(invalid_demand);
    REQUIRE_FALSE(invalid.has_value());
    REQUIRE(opened.value()->HasMore());
    auto first = opened.value()->Next(page_size);
    REQUIRE(first.has_value());
    REQUIRE(first.value()->GetDim() == page_size);
    REQUIRE(SessionCounter(first.value(), "round_computer_creations") == 1);
    REQUIRE(SessionCounter(first.value(), "round_routing_runs") == 1);
    REQUIRE_FALSE(opened.value()->Next(invalid_demand).has_value());
    auto second = opened.value()->Next(page_size);
    REQUIRE(second.has_value());
    REQUIRE(SessionCounter(second.value(), "round_computer_creations") == 0);
    REQUIRE(SessionCounter(second.value(), "round_routing_runs") == 0);
}

TEST_CASE("Search session rejects invalid demand before parsing but ignores terminal options",
          "[ut][ft][search_session]") {
    auto index = make_session_index();
    float value = 0;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value));
    REQUIRE(opened.has_value());
    vsag::SearchSessionNextOptions invalid{0, "not-json", nullptr};
    auto failed = opened.value()->Next(invalid);
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(failed.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(failed.error().message == "max_candidates must be a positive int64");
    REQUIRE(opened.value()->HasMore());
    auto retry = opened.value()->Next(1);
    REQUIRE(retry.has_value());
    REQUIRE(retry.value()->GetDim() == 1);
    opened.value()->Close();
    auto terminal = opened.value()->Next(invalid);
    REQUIRE(terminal.has_value());
    REQUIRE(terminal.value()->GetDim() == 0);
}
