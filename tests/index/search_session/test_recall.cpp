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
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "search_session_distance.h"
#include "search_session_fixture.h"
#include "search_session_statistics.h"
#include "vsag/search_session.h"

using namespace search_session_test;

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
