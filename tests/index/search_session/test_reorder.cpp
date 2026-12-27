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
#include <cmath>
#include <utility>
#include <vector>

#include "search_session_distance.h"
#include "search_session_fixture.h"
#include "search_session_statistics.h"
#include "vsag/search_session.h"

using namespace search_session_test;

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
