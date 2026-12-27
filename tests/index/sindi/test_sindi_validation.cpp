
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

#include "sindi_test_fixture.h"

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "Invalid Build and Search Parameter",
                             "[ft][build][search][sindi]") {
    const fixtures::SINDIParam baseline;
    const auto require_invalid_build = [](const fixtures::SINDIParam& params) {
        const auto result = vsag::Factory::CreateIndex("sindi", GenerateBuildParameter(params));
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    };

    SECTION("invalid doc_prune_ratio") {
        auto params = baseline;
        params.doc_prune_ratio = 0.99;
        REQUIRE_NOTHROW(TestFactory("sindi", GenerateBuildParameter(params), true));
        for (const float ratio : {1.0F, -0.1F}) {
            CAPTURE(ratio);
            params.doc_prune_ratio = ratio;
            require_invalid_build(params);
        }
    }

    SECTION("invalid window_size") {
        for (const int window_size : {5000, 1100000}) {
            CAPTURE(window_size);
            auto params = baseline;
            params.window_size = window_size;
            require_invalid_build(params);
        }
    }

    auto index = TestFactory("sindi", GenerateBuildParameter(baseline), true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == vsag::IndexType::SINDI);
    TestBuildIndex(index, dataset, true);

    for (const auto* invalid_search :
         {R"({"sindi":{"n_candidate":-1,"query_prune_ratio":0.0,"term_prune_ratio":0.0}})",
          R"({"sindi":{"n_candidate":10,"query_prune_ratio":1.0,"term_prune_ratio":0.0}})",
          R"({"sindi":{"n_candidate":10,"query_prune_ratio":0.0,"term_prune_ratio":-0.1}})"}) {
        CAPTURE(invalid_search);
        TestKnnSearch(index, dataset, invalid_search, 0.99, false);
    }

    // invalid multi data
    constexpr int64_t good_id = 114;
    constexpr int64_t bad_id = 514;
    int64_t ids[2] = {good_id, bad_id};
    vsag::SparseVector invalid_sv_array[2];
    std::vector<uint32_t> sv_ids = {100};
    std::vector<float> sv_vals = {0.5};
    invalid_sv_array[0].len_ = 1;
    invalid_sv_array[0].ids_ = sv_ids.data();
    invalid_sv_array[0].vals_ = sv_vals.data();
    invalid_sv_array[1].len_ = 0;

    auto invalid_data = vsag::Dataset::Make();
    invalid_data->NumElements(2)->SparseVectors(invalid_sv_array)->Ids(ids)->Owner(false);
    auto insert_result = index->Add(invalid_data);
    REQUIRE(insert_result.has_value());
    auto failed_ids = insert_result.value();
    REQUIRE(failed_ids.size() == 1);
    REQUIRE(failed_ids[0] == bad_id);

    // invalid single data
    constexpr int64_t invalid_id = 7777;
    vsag::SparseVector sparse_vector;
    sparse_vector.len_ = 0;
    auto data = vsag::Dataset::Make();
    data->NumElements(1)->Owner(false)->SparseVectors(&sparse_vector)->Ids(&invalid_id);
    insert_result = index->Add(data);
    REQUIRE(insert_result.has_value());
    failed_ids = insert_result.value();
    REQUIRE(failed_ids.size() == 1);
    REQUIRE(failed_ids[0] == invalid_id);
    auto search_result = index->KnnSearch(data, 1, search_param);
    REQUIRE_FALSE(search_result.has_value());
}
