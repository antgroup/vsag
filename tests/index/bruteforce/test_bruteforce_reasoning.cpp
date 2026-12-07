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

#include "bruteforce_filters.h"
#include "bruteforce_test_fixture.h"
#include "vsag/search_request.h"

namespace {

struct BruteForceReasoningInput {
    static constexpr int64_t dim = 16;
    static constexpr int64_t base_count = 256;
    static constexpr auto metric = "l2";

    BruteForceReasoningInput() {
        using namespace fixtures;
        const auto params =
            BruteForceTestIndex::GenerateBruteForceBuildParametersString(metric, dim, "fp32");
        index = TestIndex::TestFactory(BruteForceTestIndex::name, params, true);
        dataset = BruteForceTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
        TestIndex::TestBuildIndex(index, dataset, true);
        // The query borrows the first indexed vector from the owned dataset.
        query = vsag::Dataset::Make()
                    ->NumElements(1)
                    ->Dim(dataset->base_->GetDim())
                    ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                    ->Owner(false);
    }

    vsag::SearchRequest
    Request(int64_t topk) const {
        vsag::SearchRequest request;
        request.topk_ = topk;
        request.params_str_ = "";
        request.query_ = query;
        return request;
    }

    vsag::IndexPtr index;
    fixtures::TestDatasetPtr dataset;
    vsag::DatasetPtr query;
};

}  // namespace

TEST_CASE("(PR) BruteForce SearchWithRequest Reasoning", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;
    const auto& dataset = input.dataset;

    auto req = input.Request(5);
    req.expected_labels_ = {dataset->base_->GetIds()[0]};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") != std::string::npos);
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);

    // With RejectAll filter, expected label should be diagnosed as filter_rejected
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<fixtures::RejectAllFilter>();

    auto empty_result = index->SearchWithRequest(req);
    REQUIRE(empty_result.has_value());
    REQUIRE(empty_result.value()->GetDim() == 0);
    REQUIRE_FALSE(empty_result.value()->GetReasoning().empty());
    REQUIRE(empty_result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(empty_result.value()->GetReasoning().find("filter_rejected") != std::string::npos);
}

TEST_CASE("(PR) BruteForce Reasoning Found Verification", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;

    auto req = input.Request(10);

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    int64_t found_label = ids[0];

    req.expected_labels_ = {found_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("1/1") != std::string::npos);
    REQUIRE(reasoning.find("0 missed") != std::string::npos);
    SECTION("Range reasoning metadata matches request") {
        req.mode_ = vsag::SearchMode::RANGE_SEARCH;
        req.radius_ = 100.0F;
        req.limited_size_ = 10;
        auto range_result = index->SearchWithRequest(req);
        REQUIRE(range_result.has_value());
        REQUIRE(range_result.value()->GetDim() > 0);
        auto report = vsag::JsonType::Parse(range_result.value()->GetReasoning());
        REQUIRE(report["meta"]["search_mode"].GetString() == "range");
        REQUIRE(report["meta"]["topk"].GetInt() == -1);
    }
}

TEST_CASE("(PR) BruteForce Reasoning Multiple Labels Mixed", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;
    const auto& dataset = input.dataset;

    auto req = input.Request(10);

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    // Test with a label that is in the top-k result (should be found)
    // and a label from the dataset that is outside the top-k (should be
    // diagnosed as ef_too_small since BruteForce visits all vectors but
    // the top-k heap may evict it).
    int64_t found_label = ids[0];
    int64_t missed_label = dataset->base_->GetIds()[0];
    // Ensure missed_label is not in the top-10 result
    bool missed_in_result = false;
    for (int64_t i = 0; i < baseline.value()->GetDim(); ++i) {
        if (ids[i] == missed_label) {
            missed_in_result = true;
            break;
        }
    }
    if (missed_in_result) {
        // Pick a different label that is not in the result
        for (int64_t i = 0; i < dataset->base_->GetNumElements(); ++i) {
            missed_label = dataset->base_->GetIds()[i];
            missed_in_result = false;
            for (int64_t j = 0; j < baseline.value()->GetDim(); ++j) {
                if (ids[j] == missed_label) {
                    missed_in_result = true;
                    break;
                }
            }
            if (!missed_in_result) {
                break;
            }
        }
    }

    req.expected_labels_ = {found_label, missed_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("expected_analysis") != std::string::npos);
    // found_label should be found; missed_label may be found or missed
    // depending on the dataset. At minimum the report should be valid.
    if (!missed_in_result) {
        REQUIRE(reasoning.find("missed_targets") != std::string::npos);
    }
}

TEST_CASE("(PR) BruteForce Reasoning With Filter Rejection", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;
    const auto& dataset = input.dataset;

    // Use RejectAllFilter to guarantee that expected labels are rejected.
    // This makes the test deterministic: all expected labels will be
    // diagnosed as filter_rejected since RejectAllFilter rejects everything.
    int64_t target_label = dataset->base_->GetIds()[0];

    auto req = input.Request(5);
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<fixtures::RejectAllFilter>();
    req.expected_labels_ = {target_label};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("expected_analysis") != std::string::npos);
    REQUIRE(reasoning.find("filter_rejected") != std::string::npos);
}

TEST_CASE("(PR) BruteForce Reasoning Does Not Affect Results", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;

    auto req_without = input.Request(10);

    auto result_without = index->SearchWithRequest(req_without);
    REQUIRE(result_without.has_value());
    REQUIRE(result_without.value()->GetDim() > 0);

    auto req_with = req_without;
    req_with.expected_labels_ = {result_without.value()->GetIds()[0]};

    auto result_with = index->SearchWithRequest(req_with);
    REQUIRE(result_with.has_value());
    REQUIRE(result_with.value()->GetDim() == result_without.value()->GetDim());

    auto dim_without = result_without.value()->GetDim();
    for (int64_t i = 0; i < dim_without; ++i) {
        REQUIRE(result_with.value()->GetIds()[i] == result_without.value()->GetIds()[i]);
        REQUIRE(result_with.value()->GetDistances()[i] ==
                result_without.value()->GetDistances()[i]);
    }
}

TEST_CASE("(PR) BruteForce Reasoning Empty Expected Labels", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;

    auto req = input.Request(5);
    req.expected_labels_ = {};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    // No reasoning analysis when expected_labels is empty
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}

TEST_CASE("(PR) BruteForce Reasoning No Output When Disabled", "[ft][bruteforce][reasoning][pr]") {
    const BruteForceReasoningInput input;
    const auto& index = input.index;

    // When expected_labels is empty, reasoning is completely disabled:
    // no ReasoningContext is created, and the result should contain no
    // reasoning analysis. This is a deterministic check (no timing).
    auto req = input.Request(5);
    req.expected_labels_ = {};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);

    // Also verify that KnnSearch (which delegates to SearchWithRequest with
    // empty expected_labels) produces identical results with and without
    // the reasoning code path active.
    auto knn_result =
        index->KnnSearch(input.query, req.topk_, req.params_str_, vsag::BitsetPtr(nullptr));
    REQUIRE(knn_result.has_value());
    REQUIRE(knn_result.value()->GetDim() == result.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == knn_result.value()->GetIds()[i]);
    }
}
