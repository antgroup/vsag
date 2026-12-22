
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

#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>

#include "simq_test_fixture.h"
#include "vsag/vsag.h"

using namespace vsag;
using namespace fixtures::simq;

TEST_CASE("SIMQ distance-by-ID native query contract", "[simq][distance_contract]") {
    TempFile tmp;
    std::array<float, SIMQ_DIM> values{};
    values[0] = 2.0F;
    MultiVector mv{1, values.data()};
    int64_t label = 7;
    auto base = borrow_multivector_rows(SIMQ_DIM, &mv, 1, &label);
    constexpr int64_t missing_label = 999;
    constexpr int64_t query_count = 2;
    constexpr int64_t candidates_per_query = 2;
    MultiVector queries[] = {mv, mv};
    auto query = borrow_multivector_rows(SIMQ_DIM, queries, query_count);
    // Two query rows: the known ID is second on the first row and first on the second.
    int64_t ids[] = {missing_label, label, label, missing_label};
    auto created = Factory::CreateIndex("simq", make_build_param(tmp.path, 1.0F, 4, 2, 1, 1));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID));
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));
    auto empty_distance = index->CalcDistanceById(base, label);
    REQUIRE_FALSE(empty_distance.has_value());
    REQUIRE(empty_distance.error().type == ErrorType::INVALID_ARGUMENT);
    REQUIRE(index->Build(base).has_value());
    auto search = index->KnnSearch(base, 1, make_search_param(1, 1), FilterPtr{});
    REQUIRE(search.has_value());
    REQUIRE(search.value()->GetDim() == 1);
    const auto expected = search.value()->GetDistances()[0];
    REQUIRE(expected < 0.0F);
    for (const auto precise : {false, true}) {
        CAPTURE(precise);
        auto single = index->CalcDistanceById(base, label, precise);
        REQUIRE(single.has_value());
        REQUIRE(single.value() == expected);
        auto batch = index->CalcDistancesById(query, ids, candidates_per_query, precise);
        REQUIRE(batch.has_value());
        REQUIRE(batch.value()->GetNumElements() == query_count);
        REQUIRE(batch.value()->GetDim() == candidates_per_query);
        REQUIRE(std::isnan(batch.value()->GetDistances()[0]));
        REQUIRE(batch.value()->GetDistances()[1] == expected);
        REQUIRE(batch.value()->GetDistances()[2] == expected);
        REQUIRE(std::isnan(batch.value()->GetDistances()[3]));
        REQUIRE(batch.value()->GetValids() != nullptr);
        REQUIRE_FALSE(batch.value()->GetValids()[0]);
        REQUIRE(batch.value()->GetValids()[1]);
        REQUIRE(batch.value()->GetValids()[2]);
        REQUIRE_FALSE(batch.value()->GetValids()[3]);
        auto top = index->CalcDistancesById(query, ids, candidates_per_query, precise, 1);
        REQUIRE(top.has_value());
        REQUIRE(top.value()->GetNumElements() == query_count);
        REQUIRE(top.value()->GetDim() == 1);
        REQUIRE(top.value()->GetIds()[0] == label);
        REQUIRE(top.value()->GetIds()[1] == label);
        REQUIRE(top.value()->GetDistances()[0] == expected);
        REQUIRE(top.value()->GetDistances()[1] == expected);
        REQUIRE(top.value()->GetValids() != nullptr);
        REQUIRE(top.value()->GetValids()[0]);
        REQUIRE(top.value()->GetValids()[1]);
    }
    REQUIRE_FALSE(index->CalcDistanceById(DatasetPtr{}, label).has_value());
}
