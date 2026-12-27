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
#include <limits>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "search_session_fixture.h"
#include "search_session_statistics.h"
#include "vsag/search_session.h"

using namespace search_session_test;

TEST_CASE("HGraph search session reject-all filter retains undelivered candidates",
          "[ut][hgraph][search_session]") {
    auto index = make_session_index();
    float value = kBeforeFirstVector;
    auto opened = index->OpenSearchSession(
        MakeSessionQuery(value), kBatch, kSearch, std::make_shared<SessionFilter>(false));
    REQUIRE(opened.has_value());
    for (int repeat = 0; repeat < 2; ++repeat) {
        auto empty = opened.value()->Next(kBatch);
        REQUIRE(empty.has_value());
        RequireEmptyPage(*opened.value(), empty.value(), /*has_more=*/true);
    }
}

TEST_CASE("HGraph dynamic session rechecks mutable filters and thresholds without traversal",
          "[ut][ft][hgraph][search_session]") {
    auto index = make_session_index();
    float value = kBeforeFirstVector;
    constexpr float threshold = 2.0F;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value));
    REQUIRE(opened.has_value());
    auto& session = opened.value();
    auto filter = std::make_shared<SessionFilter>(false);
    vsag::SearchSessionNextOptions options{kBatch, kSearch, filter};
    auto rejected = session->Next(options);
    REQUIRE(rejected.has_value());
    REQUIRE(rejected.value()->GetDim() == 0);
    REQUIRE(session->HasMore());
    REQUIRE(SessionCounter(rejected.value(), "frontier_nodes") == 0);
    const auto discovered = SessionCounter(rejected.value(), "undelivered_nodes");
    REQUIRE(discovered > 16);
    REQUIRE(SessionCounter(rejected.value(), "routing_runs") == 1);
    // Same pointer, changed contents: no identity-based eligibility cache.
    filter->SetAccept(true);
    options.search_parameters = SessionThresholdParameters(3, threshold);
    auto tight = session->Next(options);
    REQUIRE(tight.has_value());
    REQUIRE(tight.value()->GetDim() == 2);
    std::set<int64_t> seen;
    for (int64_t i = 0; i < tight.value()->GetDim(); ++i) {
        REQUIRE(seen.insert(tight.value()->GetIds()[i]).second);
        REQUIRE(tight.value()->GetDistances()[i] <= threshold);
    }
    for (const auto* invalid : {"null",
                                "[]",
                                "{}",
                                R"({"hgraph":null})",
                                R"({"hgraph":[]})",
                                R"({"hgraph":3})",
                                R"({"hgraph":{"ef_search":3},"threshold":"bad"})",
                                R"({"hgraph":{"ef_search":3},"threshold":1e100})"}) {
        CAPTURE(invalid);
        options.search_parameters = invalid;
        auto failed = session->Next(options);
        REQUIRE_FALSE(failed.has_value());
        REQUIRE(failed.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(session->HasMore());
    }
    options.search_parameters = "not-json";
    REQUIRE_FALSE(session->Next(options).has_value());
    options.search_parameters = R"({"hgraph":{"ef_search":3,"parallelism":2}})";
    REQUIRE_FALSE(session->Next(options).has_value());
    REQUIRE(session->HasMore());
    options.search_parameters = kSearch;
    auto wide = session->Next(options);
    REQUIRE(wide.has_value());
    REQUIRE(wide.value()->GetDim() == kBatch);
    for (int64_t i = 0; i < wide.value()->GetDim(); ++i) {
        REQUIRE(seen.insert(wide.value()->GetIds()[i]).second);
        REQUIRE(wide.value()->GetDistances()[i] > threshold);
    }
    // Tightening must discard ready eligibility, not the candidate registry.
    options.search_parameters = SessionThresholdParameters(1, threshold);
    auto stricter = session->Next(options);
    REQUIRE(stricter.has_value());
    REQUIRE(stricter.value()->GetDim() == 0);
    REQUIRE(session->HasMore());
    options.search_parameters = kSearch;
    options.filter = std::make_shared<SessionFilter>(false);
    auto changed = session->Next(options);
    REQUIRE(changed.has_value());
    REQUIRE(changed.value()->GetDim() == 0);
    options.filter = nullptr;
    options.max_candidates = kCount;
    auto rest = session->Next(options);
    REQUIRE(rest.has_value());
    for (int64_t i = 0; i < rest.value()->GetDim(); ++i) {
        REQUIRE(seen.insert(rest.value()->GetIds()[i]).second);
    }
    REQUIRE(seen.size() == discovered);
    REQUIRE_FALSE(session->HasMore());
    const auto initial_scores = SessionCounter(rejected.value(), "scored");
    const std::pair<const char*, vsag::DatasetPtr> eligibility_rounds[] = {
        {"enable original filter with threshold", tight.value()},
        {"remove threshold", wide.value()},
        {"restore threshold", stricter.value()},
        {"replace filter with reject-all", changed.value()},
        {"clear filter and drain", rest.value()},
    };
    for (const auto& [stage, page] : eligibility_rounds) {
        CAPTURE(stage);
        REQUIRE(SessionCounter(page, "round_routing_runs") == 0);
        REQUIRE(SessionCounter(page, "round_computer_creations") == 0);
        REQUIRE(SessionCounter(page, "round_scored") == 0);
        REQUIRE(SessionCounter(page, "round_expanded") == 0);
        REQUIRE(SessionCounter(page, "scored") == initial_scores);
    }
}

TEST_CASE("HGraph session retires permanent NaN candidates but traverses bridges",
          "[ut][ft][hgraph][search_session]") {
    auto index = make_session_index();
    float value = std::numeric_limits<float>::quiet_NaN();
    auto opened = index->OpenSearchSession(MakeSessionQuery(value));
    REQUIRE(opened.has_value());
    auto page = opened.value()->Next(vsag::SearchSessionNextOptions{});
    REQUIRE(page.has_value());
    REQUIRE(page.value()->GetDim() == 0);
    REQUIRE(SessionCounter(page.value(), "expanded") > 0);
    REQUIRE(SessionCounter(page.value(), "undelivered_nodes") == 0);
    REQUIRE_FALSE(opened.value()->HasMore());
}

TEST_CASE("HGraph native reject-all empty page retains traversal statistics",
          "[ut][hgraph][search_session]") {
    constexpr int64_t page_size = 4;
    constexpr uint64_t ef = 8;
    auto index = make_session_index();
    float value = 0;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value),
                                           page_size,
                                           SessionSearchParameters(ef),
                                           std::make_shared<SessionFilter>(false));
    REQUIRE(opened.has_value());
    auto page = opened.value()->Next(page_size);
    REQUIRE(page.has_value());
    REQUIRE(page.value()->GetDim() == 0);
    REQUIRE(SessionCounter(page.value(), "expanded") > 0);
    REQUIRE(SessionCounter(page.value(), "scored") > 0);
    REQUIRE(SessionCounter(page.value(), "round_computer_creations") == 1);
    REQUIRE(opened.value()->HasMore());
    // An empty filtered page does not by itself mean traversal is terminal.
    auto next_filtered_page = opened.value()->Next(page_size);
    REQUIRE(next_filtered_page.has_value());
    REQUIRE(next_filtered_page.value()->GetDim() == 0);
}

TEST_CASE("HGraph session retires marked removals but preserves traversal and reversible filters",
          "[ut][ft][hgraph][search_session]") {
    constexpr int64_t count = 32;
    constexpr int64_t first_label = 1000;
    const std::set<int64_t> removed_labels{first_label, first_label + 3, first_label + 6};
    const auto survivor_count = count - removed_labels.size();
    for (bool duplicates : {false, true}) {
        CAPTURE(duplicates);
        auto build = vsag::JsonType::Parse(R"({
            "dtype":"float32","metric_type":"l2","dim":1,
            "index_param":{"base_quantization_type":"fp32","use_reorder":false,
            "max_degree":16,"ef_construction":128}})");
        if (duplicates) {
            build["index_param"]["support_duplicate"].SetBool(true);
        }
        auto made = vsag::Factory::CreateIndex("hgraph", build.Dump());
        REQUIRE(made.has_value());
        auto index = made.value();
        std::vector<float> vectors(count);
        std::vector<int64_t> labels(count);
        for (int64_t i = 0; i < count; ++i) {
            vectors[i] = duplicates ? 1.0F : static_cast<float>(i);
            labels[i] = first_label + i;
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(count)
                        ->Dim(1)
                        ->Ids(labels.data())
                        ->Float32Vectors(vectors.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).has_value());
        // First record covers a duplicate representative; later records cover aliases.
        for (auto label : removed_labels) {
            CAPTURE(label);
            auto removed = index->Remove(label);
            REQUIRE(removed.has_value());
            REQUIRE(removed.value() == 1);
        }
        float value = 0;
        auto opened = index->OpenSearchSession(MakeSessionQuery(value));
        REQUIRE(opened.has_value());
        auto& session = opened.value();
        auto rejected = session->Next(
            vsag::SearchSessionNextOptions{count, kSearch, std::make_shared<SessionFilter>(false)});
        REQUIRE(rejected.has_value());
        REQUIRE(rejected.value()->GetDim() == 0);
        REQUIRE(session->HasMore());
        REQUIRE(SessionCounter(rejected.value(), "expanded") > 0);
        REQUIRE(SessionCounter(rejected.value(), "frontier_nodes") == 0);
        const auto expected = SessionCounter(rejected.value(), "undelivered_nodes");
        REQUIRE(expected > 0);
        REQUIRE(expected <= survivor_count);
        if (duplicates) {
            REQUIRE(expected == survivor_count);
        }
        // INT64_MAX is a valid upper bound; only the small actual result is allocated.
        auto page = session->Next(vsag::SearchSessionNextOptions{
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), kSearch, nullptr});
        REQUIRE(page.has_value());
        REQUIRE(static_cast<uint64_t>(page.value()->GetDim()) == expected);
        std::set<int64_t> seen;
        for (int64_t i = 0; i < page.value()->GetDim(); ++i) {
            const auto label = page.value()->GetIds()[i];
            CAPTURE(i, label);
            REQUIRE(removed_labels.count(label) == 0);
            REQUIRE(seen.insert(label).second);
        }
        REQUIRE(SessionCounter(page.value(), "undelivered_nodes") == 0);
        REQUIRE_FALSE(session->HasMore());
    }
}
