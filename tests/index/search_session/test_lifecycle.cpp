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
#include <catch2/generators/catch_generators.hpp>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "search_session_fixture.h"
#include "search_session_statistics.h"
#include "vsag/search_session.h"

using namespace search_session_test;

namespace {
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
