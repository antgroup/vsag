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
#include <set>
#include <utility>
#include <vector>

#include "search_session_fixture.h"
#include "vsag/search_session.h"

using namespace search_session_test;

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
