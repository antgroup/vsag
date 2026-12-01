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

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "algorithm/hgraph/hgraph_continue_session.h"
#include "algorithm/hgraph/hgraph_continue_session_routing.h"
#include "impl/searcher/searcher_utils.h"
#include "json_types.h"
#include "vsag/dataset.h"
#include "vsag/factory.h"
#include "vsag/filter.h"
#include "vsag/index.h"
#include "vsag/index_features.h"
#include "vsag/iterator_context.h"
#include "vsag/search_session.h"

namespace {
constexpr int64_t kCount = 128;
constexpr int64_t kBatch = 8;
constexpr float kBeforeFirstVector = -0.25F;

constexpr int64_t
SessionLabelForRow(int64_t row) {
    return 1000 + 3 * row;
}
constexpr const char* kSearch =
    R"({"hgraph":{"ef_search":128,"parallelism":1,"brute_force_threshold":0.0}})";

vsag::IndexPtr
make_session_index(bool populate = true, int64_t count = kCount) {
    // These lifecycle tests require full pages from the one-dimensional fixture.
    // Parallel insertion can leave a smaller reachable component in the bottom graph.
    auto created = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":128,"use_reorder":false,"build_thread_count":1}
    })");
    REQUIRE(created.has_value());
    auto index = created.value();
    if (populate) {
        std::vector<float> vectors(count);
        std::vector<int64_t> ids(count);
        for (int64_t i = 0; i < count; ++i) {
            vectors[i] = static_cast<float>(i);
            // Exercise external labels rather than internal graph offsets.
            ids[i] = SessionLabelForRow(i);
        }
        auto base = vsag::Dataset::Make();
        base->NumElements(count)
            ->Dim(1)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Owner(false);
        auto built = index->Build(base);
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CONTINUE_SEARCH_SESSION));
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_KNN_ITERATOR_FILTER_SEARCH));
    }
    return index;
}

vsag::DatasetPtr
MakeSessionQuery(float& value) {
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&value)->Owner(false);
    return query;
}

void
RequireSamePage(const vsag::DatasetPtr& actual, const vsag::DatasetPtr& expected) {
    REQUIRE(actual != nullptr);
    REQUIRE(expected != nullptr);
    REQUIRE(actual->GetDim() == expected->GetDim());
    for (int64_t i = 0; i < actual->GetDim(); ++i) {
        REQUIRE(actual->GetIds()[i] == expected->GetIds()[i]);
        REQUIRE(std::abs(actual->GetDistances()[i] - expected->GetDistances()[i]) <=
                1e-5F * std::max(1.0F, std::abs(expected->GetDistances()[i])));
    }
}

class SessionFilter : public vsag::Filter {
public:
    explicit SessionFilter(bool accept) : accept_(accept) {
    }
    bool
    CheckValid(int64_t) const override {
        return accept_;
    }
    bool
    CheckValid(const char*) const override {
        return accept_;
    }
    float
    ValidRatio() const override {
        return accept_ ? 1.0F : 0.0F;
    }

    void
    SetAccept(bool accept) {
        accept_ = accept;
    }

private:
    bool accept_;
};

// Own even an updated legacy context if a REQUIRE unwinds the test.
struct LegacyContext {
    vsag::IteratorContext* value{nullptr};
    ~LegacyContext() {
        delete value;
    }
};

void
RequireEmptyPage(const vsag::SearchSession& session, const vsag::DatasetPtr& page, bool has_more) {
    REQUIRE(page != nullptr);
    REQUIRE(page->GetDim() == 0);
    REQUIRE(session.HasMore() == has_more);
}

struct OwnedLegacyPage {
    std::vector<int64_t> labels;
    std::vector<float> distances;
};

void
RequireExactLegacyPage(const vsag::DatasetPtr& page, const OwnedLegacyPage& expected) {
    REQUIRE(page->GetDim() == expected.labels.size());
    for (int64_t row = 0; row < page->GetDim(); ++row) {
        INFO("row=" << row);
        REQUIRE(page->GetIds()[row] == expected.labels[row]);
        REQUIRE(page->GetDistances()[row] == expected.distances[row]);
    }
}
}  // namespace

TEST_CASE("HGraph search session three batches compare legacy recall",
          "[ft][hgraph][search_session]") {
    auto index = make_session_index();
    float value = kBeforeFirstVector;
    auto query = MakeSessionQuery(value);
    auto opened = index->OpenSearchSession(query, kBatch, kSearch);
    REQUIRE(opened.has_value());
    auto session = std::move(opened.value());
    REQUIRE(session != nullptr);
    constexpr int64_t page_count = 3;
    constexpr int64_t exact_neighbor_count = page_count * kBatch;
    LegacyContext legacy;
    std::set<int64_t> session_labels;
    std::set<int64_t> legacy_labels;
    for (int batch = 0; batch < page_count; ++batch) {
        INFO("batch=" << batch);
        REQUIRE(session->HasMore());
        auto actual = session->Next(kBatch);
        auto expected =
            index->KnnSearch(query, kBatch, kSearch, vsag::FilterPtr(nullptr), legacy.value, false);
        REQUIRE(actual.has_value());
        REQUIRE(expected.has_value());
        REQUIRE(actual.value()->GetDim() == kBatch);
        REQUIRE(expected.value()->GetDim() == kBatch);
        // Compare measured recall below, not an algorithm-specific sequence.
        for (int64_t i = 0; i < kBatch; ++i) {
            REQUIRE(session_labels.insert(actual.value()->GetIds()[i]).second);
            REQUIRE(legacy_labels.insert(expected.value()->GetIds()[i]).second);
        }
    }
    // The query lies before row zero, so the first rows are the exact nearest neighbors.
    int session_hits = 0;
    int legacy_hits = 0;
    for (int64_t i = 0; i < exact_neighbor_count; ++i) {
        session_hits += session_labels.count(SessionLabelForRow(i));
        legacy_hits += legacy_labels.count(SessionLabelForRow(i));
    }
    const double session_recall = session_hits / static_cast<double>(exact_neighbor_count);
    const double legacy_recall = legacy_hits / static_cast<double>(exact_neighbor_count);
    REQUIRE(session_recall >= legacy_recall);
}

TEST_CASE("HGraph search session splits pending batch without skipping or duplicate labels",
          "[ut][hgraph][search_session]") {
    auto index = make_session_index();
    float value = kBeforeFirstVector;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value), kBatch, kSearch);
    REQUIRE(opened.has_value());
    auto session = std::move(opened.value());
    std::vector<int64_t> expected_ids;
    std::vector<float> expected_distances;
    {
        LegacyContext legacy;
        for (int batch = 0; batch < 2; ++batch) {
            auto expected = index->KnnSearch(MakeSessionQuery(value),
                                             kBatch,
                                             kSearch,
                                             vsag::FilterPtr(nullptr),
                                             legacy.value,
                                             false);
            REQUIRE(expected.has_value());
            REQUIRE(expected.value()->GetDim() == kBatch);
            for (int64_t i = 0; i < kBatch; ++i) {
                expected_ids.push_back(expected.value()->GetIds()[i]);
                expected_distances.push_back(expected.value()->GetDistances()[i]);
            }
        }
    }
    std::set<int64_t> labels;
    int64_t offset = 0;
    constexpr int64_t first_slice = 3;
    constexpr int64_t remaining_pending = kBatch - first_slice;
    // Drain the initially pending batch in two slices, then resume search for a full batch.
    for (int64_t requested : {first_slice, remaining_pending, kBatch}) {
        INFO("requested=" << requested << ", offset=" << offset);
        REQUIRE(session->HasMore());
        auto page = session->Next(requested);
        REQUIRE(page.has_value());
        REQUIRE(page.value() != nullptr);
        REQUIRE(page.value()->GetDim() == requested);
        for (int64_t i = 0; i < requested; ++i) {
            REQUIRE(page.value()->GetIds()[i] == expected_ids[offset + i]);
            REQUIRE(std::abs(page.value()->GetDistances()[i] - expected_distances[offset + i]) <=
                    1e-5F * std::max(1.0F, std::abs(expected_distances[offset + i])));
            REQUIRE(labels.insert(page.value()->GetIds()[i]).second);
        }
        offset += requested;
    }
    REQUIRE(offset == expected_ids.size());
    REQUIRE(labels.size() == expected_ids.size());
}

TEST_CASE("HGraph search session Close is idempotent and Next is empty",
          "[ut][hgraph][search_session]") {
    auto index = make_session_index();
    float value = kBeforeFirstVector;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value), kBatch, kSearch);
    REQUIRE(opened.has_value());
    auto session = std::move(opened.value());
    auto first = session->Next(kBatch);
    REQUIRE(first.has_value());
    REQUIRE(first.value()->GetDim() == kBatch);
    const auto saved_id = first.value()->GetIds()[0];
    const auto saved_distance = first.value()->GetDistances()[0];
    for (int repeat = 0; repeat < 2; ++repeat) {
        session->Close();
        REQUIRE_FALSE(session->HasMore());
        auto empty = session->Next(kBatch);
        REQUIRE(empty.has_value());
        RequireEmptyPage(*session, empty.value(), /*has_more=*/false);
    }
    session.reset();
    REQUIRE(first.value()->GetIds()[0] == saved_id);
    REQUIRE(first.value()->GetDistances()[0] == saved_distance);
}

TEST_CASE("HGraph search session empty index is terminal", "[ut][hgraph][search_session]") {
    auto index = make_session_index(false);
    float value = kBeforeFirstVector;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value), kBatch, kSearch);
    REQUIRE(opened.has_value());
    for (int repeat = 0; repeat < 2; ++repeat) {
        auto empty = opened.value()->Next(kBatch);
        REQUIRE(empty.has_value());
        RequireEmptyPage(*opened.value(), empty.value(), /*has_more=*/false);
    }
}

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

TEST_CASE("HGraph search session deeply copies query before first Next",
          "[ut][hgraph][search_session]") {
    auto index = make_session_index();
    float original = kBeforeFirstVector;
    auto control = index->OpenSearchSession(MakeSessionQuery(original), kBatch, kSearch);
    constexpr float overwritten_query_value = 127.25F;
    constexpr int64_t page_count = 3;
    REQUIRE(control.has_value());
    std::unique_ptr<vsag::SearchSession> session;
    {
        float mutable_value = original;
        auto query = MakeSessionQuery(mutable_value);
        auto opened = index->OpenSearchSession(query, kBatch, kSearch);
        REQUIRE(opened.has_value());
        session = std::move(opened.value());
        // Mutate both borrowed vector storage and Dataset metadata before Next.
        mutable_value = overwritten_query_value;
        query->Dim(0)->NumElements(0);
        auto actual = session->Next(kBatch);
        auto expected = control.value()->Next(kBatch);
        REQUIRE(actual.has_value());
        REQUIRE(expected.has_value());
        REQUIRE(actual.value()->GetDim() == kBatch);
        RequireSamePage(actual.value(), expected.value());
    }
    // The caller's Dataset and vector storage no longer exist for later pages.
    for (int batch = 1; batch < page_count; ++batch) {
        auto actual = session->Next(kBatch);
        auto expected = control.value()->Next(kBatch);
        REQUIRE(actual.has_value());
        REQUIRE(expected.has_value());
        INFO("batch=" << batch << ", control page size=" << expected.value()->GetDim()
                      << ", session has more=" << session->HasMore());
        REQUIRE(actual.value()->GetDim() == kBatch);
        RequireSamePage(actual.value(), expected.value());
    }
}

TEST_CASE("HGraph search session retains index and destructor releases ownership",
          "[ut][hgraph][search_session]") {
    // Cover destruction of both an unopened search and a partially consumed one.
    // The final approximate page may be short; exercise that case deterministically.
    const auto count = GENERATE(kCount, 2 * kBatch + 1);
    for (bool consume : {false, true}) {
        INFO("consume=" << consume);
        INFO("count=" << count);
        auto index = make_session_index(true, count);
        auto filter = std::make_shared<SessionFilter>(true);
        std::weak_ptr<SessionFilter> weak_filter = filter;
        float value = kBeforeFirstVector;
        auto opened = index->OpenSearchSession(MakeSessionQuery(value), kBatch, kSearch, filter);
        REQUIRE(opened.has_value());
        auto session = std::move(opened.value());
        std::vector<OwnedLegacyPage> expected_pages;
        if (consume) {
            // Collect the baseline before dropping the public index and destroy
            // its iterator so it cannot accidentally keep session state alive.
            LegacyContext legacy;
            for (int batch = 0; batch < 3; ++batch) {
                auto expected = index->KnnSearch(
                    MakeSessionQuery(value), kBatch, kSearch, filter, legacy.value, false);
                REQUIRE(expected.has_value());
                const auto expected_count = expected.value()->GetDim();
                REQUIRE(expected_count >= 0);
                REQUIRE(expected_count <= kBatch);
                if (expected_count == 0) {
                    break;
                }
                // Copy into standard-library storage: legacy Dataset buffers
                // may use the index allocator and must die before index.reset().
                const auto* labels = expected.value()->GetIds();
                const auto* distances = expected.value()->GetDistances();
                expected_pages.push_back(
                    {{labels, labels + expected_count}, {distances, distances + expected_count}});
            }
            REQUIRE_FALSE(expected_pages.empty());
        }
        index.reset();
        filter.reset();
        // The public wrapper may die; the underlying index must remain usable.
        REQUIRE_FALSE(weak_filter.expired());
        vsag::DatasetPtr retained_page;
        if (consume) {
            for (size_t batch = 0; batch < expected_pages.size(); ++batch) {
                auto page = session->Next(kBatch);
                REQUIRE(page.has_value());
                INFO("batch=" << batch);
                RequireExactLegacyPage(page.value(), expected_pages[batch]);
                if (batch == 0) {
                    retained_page = page.value();
                }
            }
        }
        // Deliberately omit Close: the destructor must own all cleanup.
        session.reset();
        REQUIRE(weak_filter.expired());
        if (retained_page) {
            INFO("first result retained after session destruction");
            RequireExactLegacyPage(retained_page, expected_pages.front());
        }
    }
}

namespace {
std::string
SessionSearchParameters(uint64_t ef, vsag::JsonType options = vsag::JsonType::Parse("{}")) {
    options["hgraph"]["ef_search"].SetUint64(ef);
    return options.Dump();
}

std::string
SessionThresholdParameters(uint64_t ef, float threshold) {
    auto options = vsag::JsonType::Parse("{}");
    options["threshold"].SetFloat(threshold);
    return SessionSearchParameters(ef, options);
}

uint64_t
SessionCounter(const vsag::DatasetPtr& page, const std::string& name) {
    const auto stats = vsag::JsonType::Parse(page->GetStatistics());
    REQUIRE(stats.IsObject());
    const auto key = "session_" + name;
    REQUIRE(stats.Contains(key));
    REQUIRE(stats[key].IsNumberUnsigned());
    REQUIRE(stats["session_traversal_exhausted"].IsBool());
    return stats[key].GetUint64();
}
}  // namespace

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

namespace {
float
SquaredL2(const float* base, const float* query, int64_t dim) {
    float distance = 0;
    for (int64_t j = 0; j < dim; ++j) {
        const float delta = base[j] - query[j];
        distance += delta * delta;
    }
    return distance;
}
}  // namespace

TEST_CASE("HGraph native session retains precise reorder computers and result storage",
          "[ut][hgraph][search_session]") {
    constexpr int64_t dim = 8;
    constexpr int64_t page_size = 4;
    constexpr int64_t first_label = 2000;
    constexpr float precise_tolerance = 0.001F;
    auto build = vsag::JsonType::Parse(R"({
        "dtype":"float32","metric_type":"l2",
        "index_param":{"base_quantization_type":"sq8","use_reorder":true,
        "precise_quantization_type":"fp32","max_degree":16,"ef_construction":128}
    })");
    build["dim"].SetUint64(dim);
    auto made = vsag::Factory::CreateIndex("hgraph", build.Dump());
    REQUIRE(made.has_value());
    auto index = made.value();
    made.value().reset();
    std::vector<float> data(kCount * dim);
    std::vector<int64_t> ids(kCount);
    for (int64_t i = 0; i < kCount; ++i) {
        ids[i] = first_label + i;
        for (int64_t j = 0; j < dim; ++j) {
            data[i * dim + j] = static_cast<float>(i) * 0.1F + static_cast<float>(j) * 0.03F;
        }
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(kCount)
                    ->Dim(dim)
                    ->Float32Vectors(data.data())
                    ->Ids(ids.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    std::vector<float> query_data(dim, -0.1F);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(query_data.data())
                     ->Owner(false);
    auto dynamic = index->OpenSearchSession(query);
    REQUIRE(dynamic.has_value());
    vsag::SearchSessionNextOptions options{
        page_size,
        R"({"hgraph":{"ef_search":128,"enable_reorder":false},"threshold":-1})",
        nullptr};
    auto coarse = dynamic.value()->Next(options);
    REQUIRE(coarse.has_value());
    REQUIRE(coarse.value()->GetDim() == 0);
    REQUIRE(SessionCounter(coarse.value(), "computers") == 1);
    options.search_parameters =
        R"({"hgraph":{"ef_search":2,"enable_reorder":true},"threshold":-1})";
    auto precise = dynamic.value()->Next(options);
    REQUIRE(precise.has_value());
    REQUIRE(precise.value()->GetDim() == 0);
    REQUIRE(SessionCounter(precise.value(), "round_computer_creations") == 1);
    REQUIRE(SessionCounter(precise.value(), "round_reordered") > 0);
    // Independent ordinary KNN oracle uses the base cell, not session caches.
    auto coarse_oracle =
        index->KnnSearch(query, kCount, R"({"hgraph":{"ef_search":128,"enable_reorder":false}})");
    REQUIRE(coarse_oracle.has_value());
    bool witnessed_coarse_difference = false;
    for (bool reorder : {false, true}) {
        CAPTURE(reorder);
        options.search_parameters = reorder
                                        ? R"({"hgraph":{"ef_search":1,"enable_reorder":true}})"
                                        : R"({"hgraph":{"ef_search":1,"enable_reorder":false}})";
        auto page = dynamic.value()->Next(options);
        REQUIRE(page.has_value());
        REQUIRE(page.value()->GetDim() == page_size);
        REQUIRE(SessionCounter(page.value(), "round_reordered") == 0);
        REQUIRE(SessionCounter(page.value(), "round_scored") == 0);
        REQUIRE(SessionCounter(page.value(), "round_expanded") == 0);
        REQUIRE(SessionCounter(page.value(), "round_routing_runs") == 0);
        REQUIRE(SessionCounter(page.value(), "round_computer_creations") == 0);
        for (int64_t i = 0; i < page.value()->GetDim(); ++i) {
            const auto label = page.value()->GetIds()[i];
            const auto id = label - first_label;
            REQUIRE(id >= 0);
            REQUIRE(id < kCount);
            const auto exact = SquaredL2(data.data() + id * dim, query_data.data(), dim);
            if (reorder) {
                REQUIRE(std::abs(page.value()->GetDistances()[i] - exact) < precise_tolerance);
            } else {
                const auto* begin = coarse_oracle.value()->GetIds();
                const auto* end = begin + coarse_oracle.value()->GetDim();
                const auto* found = std::find(begin, end, label);
                REQUIRE(found != end);
                const auto expected = coarse_oracle.value()->GetDistances()[found - begin];
                REQUIRE(std::abs(page.value()->GetDistances()[i] - expected) <= 1e-5F);
                witnessed_coarse_difference |= std::abs(expected - exact) > precise_tolerance;
            }
        }
    }
    REQUIRE(witnessed_coarse_difference);  // An always-precise implementation must fail.
    coarse_oracle.value().reset();         // Ordinary KNN buffers use the index allocator.
    auto opened = index->OpenSearchSession(query, page_size, R"({"hgraph":{"ef_search":8}})");
    REQUIRE(opened.has_value());
    auto session = std::move(opened.value());
    dynamic.value().reset();
    index.reset();
    vsag::DatasetPtr retained;
    uint64_t previous = 0;
    for (int call = 0; call < 3; ++call) {
        CAPTURE(call);
        auto page = session->Next(page_size);
        REQUIRE(page.has_value());
        REQUIRE(page.value()->GetDim() == page_size);
        REQUIRE(SessionCounter(page.value(), "computers") == 2);
        REQUIRE(SessionCounter(page.value(), "routing_runs") == 1);
        REQUIRE(SessionCounter(page.value(), "expanded") > previous);
        previous = SessionCounter(page.value(), "expanded");
        REQUIRE(SessionCounter(page.value(), "reordered") <= kCount);
        for (int64_t i = 0; i < page_size; ++i) {
            const auto id = page.value()->GetIds()[i] - first_label;
            REQUIRE(id >= 0);
            REQUIRE(id < kCount);
            const auto exact = SquaredL2(data.data() + id * dim, query_data.data(), dim);
            REQUIRE(std::abs(page.value()->GetDistances()[i] - exact) < precise_tolerance);
        }
        retained = page.value();
    }
    const auto saved = retained->GetDistances()[0];
    session->Close();
    session.reset();
    REQUIRE(retained->GetDistances()[0] == saved);
}

TEST_CASE("HGraph native session measured multidimensional recall versus legacy",
          "[ft][hgraph][search_session]") {
    const bool perf_log = std::getenv("VSAG_SESSION_PERF_LOG") != nullptr;
    constexpr int64_t count = 1024;
    constexpr int64_t dim = 16;
    constexpr int64_t page_size = 10;
    constexpr uint64_t page_count = 3;
    constexpr uint64_t ef = 64;
    constexpr int64_t truth_count = page_count * page_size;
    auto build = vsag::JsonType::Parse(R"({
        "dtype":"float32","metric_type":"l2",
        "index_param":{"base_quantization_type":"fp32","use_reorder":false,
        "max_degree":24,"ef_construction":160}})");
    build["dim"].SetUint64(dim);
    auto made = vsag::Factory::CreateIndex("hgraph", build.Dump());
    REQUIRE(made.has_value());
    auto index = made.value();
    std::mt19937 random(424242);
    std::uniform_real_distribution<float> uniform(-1, 1);
    std::vector<float> data(count * dim);
    std::vector<int64_t> labels(count);
    for (auto& component : data) {
        component = uniform(random);
    }
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i;
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(labels.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    uint64_t native_hits = 0;
    uint64_t legacy_hits = 0;
    constexpr uint64_t queries = 8;
    const auto params =
        SessionSearchParameters(ef, vsag::JsonType::Parse(R"({"hgraph":{"parallelism":1}})"));
    for (uint64_t q = 0; q < queries; ++q) {
        CAPTURE(q);
        std::vector<float> vector(dim);
        for (auto& component : vector) {
            component = uniform(random);
        }
        std::vector<std::pair<float, int64_t>> exact;
        for (int64_t id = 0; id < count; ++id) {
            const auto distance = SquaredL2(data.data() + id * dim, vector.data(), dim);
            exact.emplace_back(distance, id);
        }
        std::sort(exact.begin(), exact.end());
        std::set<int64_t> truth;
        for (int64_t i = 0; i < truth_count; ++i) {
            truth.insert(exact[i].second);
        }
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(vector.data())
                         ->Owner(false);
        using Clock = std::chrono::steady_clock;
        const auto open_start = Clock::now();
        auto opened = index->OpenSearchSession(query, page_size, params);
        const double open_us =
            std::chrono::duration<double, std::micro>(Clock::now() - open_start).count();
        if (perf_log) {
            std::cout << "PERF_OPEN q=" << q << " us=" << open_us << '\n';
        }
        REQUIRE(opened.has_value());
        LegacyContext legacy;
        std::set<int64_t> native_seen;
        for (uint64_t call = 0; call < page_count; ++call) {
            CAPTURE(call);
            tl::expected<vsag::DatasetPtr, vsag::Error> page;
            tl::expected<vsag::DatasetPtr, vsag::Error> old;
            double native_us = 0;
            double legacy_us = 0;
            auto run_native = [&]() {
                const auto start = Clock::now();
                page = opened.value()->Next(page_size);
                native_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            };
            auto run_legacy = [&]() {
                const auto start = Clock::now();
                old = index->KnnSearch(
                    query, page_size, params, vsag::FilterPtr(nullptr), legacy.value, false);
                legacy_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
            };
            if (q % 2 == 0) {
                run_native();
                run_legacy();
            } else {
                run_legacy();
                run_native();
            }
            REQUIRE(page.has_value());
            REQUIRE(old.has_value());
            REQUIRE(page.value()->GetDim() == page_size);
            REQUIRE(old.value()->GetDim() == page_size);
            if (perf_log) {
                std::cout << "PERF_ROUND q=" << q << " round=" << call << " native_us=" << native_us
                          << " legacy_us=" << legacy_us
                          << " native_stats=" << page.value()->GetStatistics()
                          << " legacy_stats=" << old.value()->GetStatistics() << '\n';
            }
            REQUIRE(SessionCounter(page.value(), "expanded") == (call + 1) * ef);
            REQUIRE(SessionCounter(page.value(), "round_expanded") == ef);
            REQUIRE(SessionCounter(page.value(), "round_routing_runs") == (call == 0 ? 1 : 0));
            REQUIRE(SessionCounter(page.value(), "round_computer_creations") ==
                    (call == 0 ? 1 : 0));

            REQUIRE(SessionCounter(page.value(), "routing_runs") == 1);
            REQUIRE(SessionCounter(page.value(), "computers") == 1);
            for (int64_t i = 0; i < page_size; ++i) {
                REQUIRE(native_seen.insert(page.value()->GetIds()[i]).second);
                native_hits += truth.count(page.value()->GetIds()[i]);
                legacy_hits += truth.count(old.value()->GetIds()[i]);
            }
        }
    }
    const double denominator = queries * truth_count;
    if (perf_log) {
        std::cout << "Native session recall@30=" << native_hits / denominator
                  << " legacy=" << legacy_hits / denominator << '\n';
    }
    REQUIRE(native_hits / denominator >= 0.90);
    REQUIRE(native_hits + 5 >= legacy_hits);
}

namespace {
class NativeEvenFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t label) const override {
        return label % 2 == 0;
    }
    bool
    CheckValid(const char* extra) const override {
        return static_cast<uint8_t>(extra[0]) % 2 == 0;
    }
    float
    ValidRatio() const override {
        return 0.5F;
    }
};
}  // namespace

namespace {
constexpr int64_t kPayloadBytes = 1;
constexpr int64_t kPayloadFirstLabel = 1000;
constexpr uint64_t kPayloadSearchEf = 8;

std::string
PayloadSearchParameters(bool filter_by_payload) {
    return SessionSearchParameters(
        kPayloadSearchEf,
        vsag::JsonType::Parse(filter_by_payload ? R"({"hgraph":{"use_extra_info_filter":true}})"
                                                : "{}"));
}

vsag::DatasetPtr
MakePayloadBase(const std::vector<float>& vectors,
                const std::vector<int64_t>& labels,
                const char* payload) {
    return vsag::Dataset::Make()
        ->NumElements(labels.size())
        ->Dim(1)
        ->Ids(labels.data())
        ->Float32Vectors(vectors.data())
        ->ExtraInfos(payload)
        ->ExtraInfoSize(kPayloadBytes)
        ->Owner(false);
}

vsag::IndexPtr
MakePayloadIndex(bool support_duplicate) {
    auto build = vsag::JsonType::Parse(R"({
        "dtype":"float32","metric_type":"l2","dim":1,
        "index_param":{"base_quantization_type":"fp32","use_reorder":false,
        "max_degree":16,"ef_construction":128}})");
    build["extra_info_size"].SetUint64(kPayloadBytes);
    if (support_duplicate) {
        build["index_param"]["support_duplicate"].SetBool(true);
    }
    auto made = vsag::Factory::CreateIndex("hgraph", build.Dump());
    REQUIRE(made.has_value());
    return made.value();
}

int64_t
RequirePayloadRow(int64_t label, int64_t row_count) {
    REQUIRE(label >= kPayloadFirstLabel);
    const auto row = label - kPayloadFirstLabel;
    REQUIRE(row < row_count);
    return row;
}
}  // namespace

TEST_CASE("HGraph native session preserves label and extra-info filtering and bytes",
          "[ut][hgraph][search_session]") {
    NativeEvenFilter byte_filter;
    for (uint64_t byte = 0; byte < 256; ++byte) {
        const auto extra = static_cast<uint8_t>(byte);
        REQUIRE(byte_filter.CheckValid(reinterpret_cast<const char*>(&extra)) == (byte % 2 == 0));
    }
    constexpr int64_t page_size = 4;
    auto index = MakePayloadIndex(/*support_duplicate=*/false);
    std::vector<float> data(kCount);
    std::vector<int64_t> labels(kCount);
    std::vector<uint8_t> extra(kCount);
    for (int64_t i = 0; i < kCount; ++i) {
        data[i] = static_cast<float>(i);
        labels[i] = kPayloadFirstLabel + i;
        extra[i] = static_cast<uint8_t>(128 + i % 100);
    }
    auto base = MakePayloadBase(data, labels, reinterpret_cast<const char*>(extra.data()));
    REQUIRE(index->Build(base).has_value());
    float value = kBeforeFirstVector;
    auto query = MakeSessionQuery(value);
    auto filter = std::make_shared<NativeEvenFilter>();
    auto label_session = index->OpenSearchSession(
        query, page_size, PayloadSearchParameters(/*filter_by_payload=*/false), filter);
    auto extra_session = index->OpenSearchSession(
        query, page_size, PayloadSearchParameters(/*filter_by_payload=*/true), filter);
    REQUIRE(label_session.has_value());
    REQUIRE(extra_session.has_value());
    index.reset();
    vsag::DatasetPtr retained;
    for (uint64_t call = 0; call < 3; ++call) {
        CAPTURE(call);
        auto a = label_session.value()->Next(page_size);
        auto b = extra_session.value()->Next(page_size);
        REQUIRE(a.has_value());
        REQUIRE(b.has_value());
        REQUIRE(a.value()->GetDim() <= page_size);
        REQUIRE(a.value()->GetDim() > 0);
        RequireSamePage(a.value(), b.value());
        REQUIRE(b.value()->GetExtraInfoSize() == kPayloadBytes);
        for (int64_t i = 0; i < b.value()->GetDim(); ++i) {
            const auto label = b.value()->GetIds()[i];
            CAPTURE(i, label);
            REQUIRE(label % 2 == 0);
            const auto row = RequirePayloadRow(label, kCount);
            REQUIRE(static_cast<uint8_t>(b.value()->GetExtraInfos()[i]) == extra[row]);
        }
        retained = b.value();
    }
    const char saved = retained->GetExtraInfos()[0];
    label_session.value().reset();
    extra_session.value().reset();
    REQUIRE(retained->GetExtraInfos()[0] == saved);
}

TEST_CASE("HGraph native session ordinary duplicate labels preserve extra info",
          "[ut][hgraph][search_session]") {
    constexpr int64_t count = 32;
    constexpr int64_t filtered_count = count / 2;
    constexpr int64_t page_size = 3;
    constexpr float duplicate_coordinate = 1.0F;
    auto index = MakePayloadIndex(/*support_duplicate=*/true);
    std::vector<float> data(count, duplicate_coordinate);
    std::vector<int64_t> labels(count);
    std::vector<char> extra(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = kPayloadFirstLabel + i;
        extra[i] = static_cast<char>(i);
    }
    auto base = MakePayloadBase(data, labels, extra.data());
    REQUIRE(index->Build(base).has_value());
    float value = 0;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value),
                                           page_size,
                                           PayloadSearchParameters(/*filter_by_payload=*/true),
                                           std::make_shared<NativeEvenFilter>());
    REQUIRE(opened.has_value());
    std::set<int64_t> seen;
    while (opened.value()->HasMore()) {
        auto page = opened.value()->Next(page_size);
        REQUIRE(page.has_value());
        if (page.value()->GetDim() == 0) {
            break;  // Current filter is exhausted, but rejected aliases remain available.
        }
        for (int64_t i = 0; i < page.value()->GetDim(); ++i) {
            const auto label = page.value()->GetIds()[i];
            REQUIRE(seen.insert(label).second);
            REQUIRE(label % 2 == 0);
            const auto row = RequirePayloadRow(label, count);
            REQUIRE(page.value()->GetExtraInfos()[i] == extra[row]);
            REQUIRE(page.value()->GetDistances()[i] == 1.0F);
        }
    }
    REQUIRE(seen.size() == filtered_count);
    REQUIRE(opened.value()->HasMore());
    auto remaining = opened.value()->Next(vsag::SearchSessionNextOptions{count, kSearch, nullptr});
    REQUIRE(remaining.has_value());
    REQUIRE(remaining.value()->GetDim() == count - filtered_count);
    REQUIRE(SessionCounter(remaining.value(), "round_scored") == 0);
    REQUIRE(SessionCounter(remaining.value(), "round_expanded") == 0);
    for (int64_t i = 0; i < remaining.value()->GetDim(); ++i) {
        const auto label = remaining.value()->GetIds()[i];
        REQUIRE(seen.insert(label).second);
        REQUIRE(label % 2 == 1);
        const auto row = RequirePayloadRow(label, count);
        REQUIRE(remaining.value()->GetExtraInfos()[i] == extra[row]);
    }
    REQUIRE_FALSE(opened.value()->HasMore());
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

namespace {
class SessionCountingAllocator : public vsag::Allocator {
public:
    uint64_t live{0};
    uint64_t allocations{0};
    std::string
    Name() override {
        return "session-test-counting";
    }
    void*
    Allocate(uint64_t size) override {
        void* p = std::malloc(size == 0 ? 1 : size);
        if (p == nullptr) {
            throw std::bad_alloc();
        }
        ++live;
        ++allocations;
        return p;
    }
    void
    Deallocate(void* p) override {
        if (p != nullptr) {
            --live;
            std::free(p);
        }
    }
    void*
    Reallocate(void* p, uint64_t size) override {
        if (p == nullptr) {
            return Allocate(size);
        }
        void* result = std::realloc(p, size == 0 ? 1 : size);
        if (result == nullptr) {
            throw std::bad_alloc();
        }
        return result;
    }
};
}  // namespace

TEST_CASE("HGraph native session external allocator releases before results die",
          "[ut][hgraph][search_session]") {
    constexpr int64_t page_size = 4;
    constexpr uint64_t ef = 8;
    vsag::DatasetPtr retained;
    std::vector<int64_t> saved_ids;
    std::vector<float> saved_distances;
    {
        SessionCountingAllocator allocator;
        auto index = make_session_index();
        float value = kBeforeFirstVector;
        auto opened = index->OpenSearchSession(
            MakeSessionQuery(value), page_size, SessionSearchParameters(ef), nullptr, &allocator);
        REQUIRE(opened.has_value());
        REQUIRE(allocator.allocations > 0);
        REQUIRE(allocator.live > 0);  // Deep query copy stays alive until Close.
        index.reset();
        auto page = opened.value()->Next(page_size);
        REQUIRE(page.has_value());
        REQUIRE(page.value()->GetDim() == page_size);
        retained = page.value();
        saved_ids.assign(retained->GetIds(), retained->GetIds() + page_size);
        saved_distances.assign(retained->GetDistances(), retained->GetDistances() + page_size);
        opened.value()->Close();
        REQUIRE(allocator.live == 0);
        REQUIRE_FALSE(opened.value()->HasMore());
        auto terminal = opened.value()->Next(0);
        REQUIRE(terminal.has_value());
        REQUIRE(terminal.value()->GetDim() == 0);
        opened.value().reset();
        REQUIRE(allocator.live == 0);
    }
    // The caller allocator object itself no longer exists.
    for (int64_t rank = 0; rank < page_size; ++rank) {
        CAPTURE(rank);
        REQUIRE(retained->GetIds()[rank] == saved_ids[rank]);
        REQUIRE(retained->GetDistances()[rank] == saved_distances[rank]);
    }
    retained.reset();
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

namespace {
void
RequireIdleStatistics(const vsag::DatasetPtr& idle, const vsag::DatasetPtr& previous) {
    REQUIRE(idle->GetDim() == 0);
    for (const auto* key : {"routing_runs", "computers", "scored", "reordered", "expanded"}) {
        CAPTURE(key);
        REQUIRE(SessionCounter(idle, key) == SessionCounter(previous, key));
    }
    for (const auto* key : {"round_routing_runs",
                            "round_computer_creations",
                            "round_scored",
                            "round_reordered",
                            "round_expanded"}) {
        CAPTURE(key);
        REQUIRE(SessionCounter(idle, key) == 0);
    }
}

class NonstandardThrowFilter : public SessionFilter {
public:
    NonstandardThrowFilter() : SessionFilter(true) {
    }
    bool
    CheckValid(int64_t) const override {
        throw 7;
    }
};
}  // namespace

TEST_CASE("HGraph session terminal and closed pages preserve cumulative statistics",
          "[ut][hgraph][search_session]") {
    constexpr int64_t page_size = 4;
    constexpr int64_t idle_demand = 0;
    for (bool populate : {false, true}) {
        CAPTURE(populate);
        auto index = make_session_index(populate);
        float value = 0;
        auto opened = index->OpenSearchSession(MakeSessionQuery(value), page_size, kSearch);
        REQUIRE(opened.has_value());
        auto& session = opened.value();
        auto page = session->Next(kCount);
        REQUIRE(page.has_value());
        REQUIRE(page.value()->GetDim() == (populate ? kCount : 0));
        REQUIRE_FALSE(session->HasMore());
        for (int repeat = 0; repeat < 2; ++repeat) {
            CAPTURE(repeat);
            auto terminal = session->Next(idle_demand);
            REQUIRE(terminal.has_value());
            RequireIdleStatistics(terminal.value(), page.value());
        }
        session->Close();
        session->Close();
        auto closed = session->Next(idle_demand);
        REQUIRE(closed.has_value());
        RequireIdleStatistics(closed.value(), page.value());
        REQUIRE(SessionCounter(closed.value(), "state_payload_bytes") == 0);
        REQUIRE(SessionCounter(closed.value(), "frontier_nodes") == 0);
        REQUIRE(SessionCounter(closed.value(), "pending_nodes") == 0);
    }
    INFO("Closing a populated session before its first page does no search work");
    auto index = make_session_index();
    float value = 0;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value), page_size, kSearch);
    REQUIRE(opened.has_value());
    opened.value()->Close();
    auto closed = opened.value()->Next(idle_demand);
    REQUIRE(closed.has_value());
    REQUIRE(SessionCounter(closed.value(), "scored") == 0);
    REQUIRE(SessionCounter(closed.value(), "computers") == 0);
    RequireIdleStatistics(closed.value(), closed.value());
}

TEST_CASE("HGraph session nonstandard traversal exception closes and retains work counts",
          "[ut][hgraph][search_session]") {
    auto index = make_session_index();
    float value = 0;
    auto opened = index->OpenSearchSession(
        MakeSessionQuery(value), 4, kSearch, std::make_shared<NonstandardThrowFilter>());
    REQUIRE(opened.has_value());
    auto failed = opened.value()->Next(4);
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(failed.error().type == vsag::ErrorType::INTERNAL_ERROR);
    REQUIRE_FALSE(opened.value()->HasMore());
    auto closed = opened.value()->Next(0);
    REQUIRE(closed.has_value());
    REQUIRE(SessionCounter(closed.value(), "scored") > 0);
    REQUIRE(SessionCounter(closed.value(), "computers") == 1);
    REQUIRE(SessionCounter(closed.value(), "state_payload_bytes") == 0);
    RequireIdleStatistics(closed.value(), closed.value());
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

namespace {
// Simulates an external implementation compiled without the internal provider interface.
class ExternalSessionIndex final : public vsag::Index {
public:
    tl::expected<std::vector<int64_t>, vsag::Error>
    Build(const vsag::DatasetPtr&) override {
        return std::vector<int64_t>{};
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    KnnSearch(const vsag::DatasetPtr&,
              int64_t,
              const std::string&,
              vsag::BitsetPtr) const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    KnnSearch(const vsag::DatasetPtr&,
              int64_t,
              const std::string&,
              const std::function<bool(int64_t)>&) const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    RangeSearch(const vsag::DatasetPtr&, float, const std::string&, int64_t) const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    RangeSearch(const vsag::DatasetPtr&, float, const std::string&, vsag::BitsetPtr, int64_t)
        const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    RangeSearch(const vsag::DatasetPtr&,
                float,
                const std::string&,
                const std::function<bool(int64_t)>&,
                int64_t) const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::BinarySet, vsag::Error>
    Serialize() const override {
        return vsag::BinarySet{};
    }
    tl::expected<void, vsag::Error>
    Deserialize(const vsag::BinarySet&) override {
        return {};
    }
    tl::expected<void, vsag::Error>
    Deserialize(const vsag::ReaderSet&) override {
        return {};
    }
    int64_t
    GetNumElements() const override {
        return 0;
    }
    uint64_t
    GetMemoryUsage() const override {
        return 0;
    }
};
}  // namespace

TEST_CASE("Search session nonvirtual dispatch rejects external indexes without provider",
          "[ut][ft][search_session]") {
    ExternalSessionIndex implementation;
    const vsag::Index& index = implementation;
    float value = 0;
    auto query = MakeSessionQuery(value);
    auto require_unsupported = [](const auto& opened) {
        REQUIRE_FALSE(opened.has_value());
        REQUIRE(opened.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    };
    {
        INFO("OpenSearchSession(query)");
        require_unsupported(index.OpenSearchSession(query));
    }
    {
        INFO("OpenSearchSession(query, page_size, params)");
        require_unsupported(index.OpenSearchSession(query, 4, kSearch));
    }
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
