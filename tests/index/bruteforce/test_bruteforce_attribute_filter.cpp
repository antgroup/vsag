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

#include "bruteforce_case_matrix.h"
#include "bruteforce_streaming_input.h"
#include "vsag/search_request.h"

TEST_CASE("BruteForce pre-parsed attribute expression precedence",
          "[ft][bruteforce][attribute_expression]") {
    using namespace fixtures;
    const BruteForceStreamingInput input(/*with_attributes=*/true);
    auto index = input.Create();
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);
    REQUIRE(index->GetAttrTypeSchema() != nullptr);

    constexpr int64_t topk = 10;
    vsag::SearchRequest request;
    request.query_ = get_one_query(dataset->query_, 0);
    request.topk_ = topk;
    request.params_str_ = bruteforce_search_param_tmp;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(term_0, "0", "|"))";
    auto expected = index->SearchWithRequest(request);
    REQUIRE(expected.has_value());
    request.expression_ = vsag::AstParse(request.attribute_filter_str_, index->GetAttrTypeSchema());
    request.attribute_filter_str_ = "not a valid predicate (((";
    auto actual = index->SearchWithRequest(request);
    REQUIRE(actual.has_value());
    REQUIRE(actual.value()->GetDim() == expected.value()->GetDim());
    for (int64_t i = 0; i < actual.value()->GetDim(); ++i) {
        REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
        REQUIRE(actual.value()->GetDistances()[i] == expected.value()->GetDistances()[i]);
    }
    request.expression_.reset();
    REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
    request.enable_attribute_filter_ = false;
    REQUIRE(index->SearchWithRequest(request).has_value());

    auto plain = BruteForceStreamingInput(/*with_attributes=*/false).Create();
    REQUIRE(plain->GetAttrTypeSchema() == nullptr);
}

static void
TestBruteForceWithAttrFilter(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex(/*with_attributes=*/true);
        auto dataset = config.MakeDataset();
        TestIndex::TestBuildIndex(index, dataset, true);
        TestIndex::TestWithAttr(index, dataset, bruteforce_search_param_tmp, false);
        auto restored = config.CreateIndex(/*with_attributes=*/true);
        REQUIRE_NOTHROW(test_serializion_file(*index, *restored, "serialize_bruteforce"));
        TestIndex::TestWithAttr(restored, dataset, bruteforce_search_param_tmp, true);
    });
}

TEST_CASE("(PR) BruteForce With Attribute Filter Test", "[ft][filter_search][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceWithAttrFilter(resource);
}

TEST_CASE("(Daily) BruteForce With Attribute Filter Test",
          "[ft][filter_search][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceWithAttrFilter(resource);
}
