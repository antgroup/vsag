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
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <new>

#include "bruteforce_test_fixture.h"
#include "bruteforce_tracking_allocator.h"
#include "utils/search_threshold.h"
#include "vsag/search_request.h"

TEST_CASE("(PR) BruteForce KnnSearch threshold filtering", "[ft][bruteforce][threshold][pr]") {
    using namespace fixtures;

    // Every scenario uses scalar vectors; keep the storage alive for the borrowed datasets.
    constexpr int64_t dim = 1;
    int64_t ids[] = {10, 11, 12, 13};
    const auto create_empty = [&](const char* metric) {
        auto param =
            BruteForceTestIndex::GenerateBruteForceBuildParametersString(metric, dim, "fp32");
        return TestIndex::TestFactory(BruteForceTestIndex::name, param, true);
    };
    const auto query_at = [&](const float* value) {
        return vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(value)->Owner(false);
    };
    const auto base_for = [&](const auto& values) {
        return vsag::Dataset::Make()
            ->NumElements(std::size(values))
            ->Dim(dim)
            ->Ids(ids)
            ->Float32Vectors(values)
            ->Owner(false);
    };
    auto index = create_empty("l2");
    float vectors[] = {0.0F, 1.0F, 2.0F, 3.0F};
    auto base = base_for(vectors);
    REQUIRE(index->Build(base).has_value());
    const float origin = 0.0F;
    auto query = query_at(&origin);

    auto baseline = index->KnnSearch(query, 4, "{}").value();
    auto no_threshold = index->KnnSearch(query, 4, R"({"threshold": 100.0})").value();
    REQUIRE(no_threshold->GetDim() == baseline->GetDim());
    for (int64_t i = 0; i < baseline->GetDim(); ++i) {
        REQUIRE(no_threshold->GetIds()[i] == baseline->GetIds()[i]);
        REQUIRE(no_threshold->GetDistances()[i] == baseline->GetDistances()[i]);
    }

    auto filtered = index->KnnSearch(query, 3, R"({"threshold": 4.0})").value();
    REQUIRE(filtered->GetDim() == 3);
    REQUIRE(filtered->GetIds()[0] == 10);
    REQUIRE(filtered->GetIds()[1] == 11);
    REQUIRE(filtered->GetIds()[2] == 12);
    REQUIRE(filtered->GetDistances()[2] == 4.0F);

    auto empty = index->KnnSearch(query, 3, R"({"threshold": -0.1})").value();
    REQUIRE(empty->GetDim() == 0);

    auto overflow_index = create_empty("l2");
    float overflow_vector[] = {-std::numeric_limits<float>::max()};
    auto overflow_base = base_for(overflow_vector);
    REQUIRE(overflow_index->Build(overflow_base).has_value());
    float overflow_query_value = std::numeric_limits<float>::max();
    auto overflow_query = query_at(&overflow_query_value);
    auto overflow_result = overflow_index->KnnSearch(overflow_query, 1, "{}").value();
    REQUIRE(overflow_result->GetDim() == 1);
    REQUIRE(std::isinf(overflow_result->GetDistances()[0]));
    auto overflow_filtered =
        overflow_index->KnnSearch(overflow_query, 1, R"({"threshold": 0.0})").value();
    REQUIRE(overflow_filtered->GetDim() == 0);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 4;
    request.threshold_ = 1.0F;
    TrackingAllocator request_allocator;
    request.search_allocator_ = &request_allocator;
    auto request_result = index->SearchWithRequest(request).value();
    REQUIRE(request_result->GetDim() == 2);
    REQUIRE(request_result->GetDistances()[0] <= request_result->GetDistances()[1]);
    REQUIRE(request_result->GetDistances()[1] == 1.0F);
    REQUIRE(request_allocator.AllocationCount() > 0);
    REQUIRE(request_allocator.AllocatedBytes() == 0);

    for (const auto threshold : {std::numeric_limits<float>::quiet_NaN(),
                                 std::numeric_limits<float>::infinity(),
                                 -std::numeric_limits<float>::infinity()}) {
        request.threshold_ = threshold;
        REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
    }
    REQUIRE_FALSE(index->KnnSearch(query, 1, R"({"threshold":"bad"})").has_value());

    auto nan_index = create_empty("l2");
    float nan_vectors[] = {std::numeric_limits<float>::quiet_NaN(), 0.0F};
    auto nan_base = base_for(nan_vectors);
    REQUIRE(nan_index->Build(nan_base).has_value());
    auto nan_filtered = nan_index->KnnSearch(query, 1, R"({"threshold": 0.0})").value();
    REQUIRE(nan_filtered->GetDim() == 1);
    REQUIRE(nan_filtered->GetIds()[0] == 11);
    REQUIRE(nan_filtered->GetDistances()[0] == 0.0F);

    auto ip_index = create_empty("ip");
    float ip_vectors[] = {1.0F, 0.5F, 0.0F};
    auto ip_base = base_for(ip_vectors);
    REQUIRE(ip_index->Build(ip_base).has_value());
    const float ip_query_value = 1.0F;
    auto ip_query = query_at(&ip_query_value);
    auto ip_filtered = ip_index->KnnSearch(ip_query, 3, R"({"threshold": 0.5})").value();
    REQUIRE(ip_filtered->GetDim() == 2);
    REQUIRE(ip_filtered->GetDistances()[0] == 0.0F);
    REQUIRE(ip_filtered->GetDistances()[1] == 0.5F);

    auto ip_overflow_index = create_empty("ip");
    float ip_overflow_vector[] = {std::numeric_limits<float>::max()};
    auto ip_overflow_base = base_for(ip_overflow_vector);
    REQUIRE(ip_overflow_index->Build(ip_overflow_base).has_value());
    auto ip_overflow_query = query_at(ip_overflow_vector);
    vsag::SearchRequest range_request;
    range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    range_request.query_ = ip_overflow_query;
    range_request.radius_ = 0.0F;
    range_request.threshold_ = 0.0F;
    auto range_result = ip_overflow_index->SearchWithRequest(range_request).value();
    REQUIRE(range_result->GetDim() == 1);
    REQUIRE(std::isinf(range_result->GetDistances()[0]));
    REQUIRE(range_result->GetDistances()[0] < 0.0F);

    auto empty_index = create_empty("l2");
    auto malformed_empty = empty_index->KnnSearch(query, 1, R"({"threshold":"bad"})");
    REQUIRE_FALSE(malformed_empty.has_value());
    auto nonfinite_empty = empty_index->KnnSearch(query, 1, R"({"threshold":1e100})");
    REQUIRE_FALSE(nonfinite_empty.has_value());
}

TEST_CASE("(PR) SearchRequest preserves legacy aggregate initialization",
          "[ut][search_request][compatibility][pr]") {
    vsag::SearchRequest request{nullptr,
                                vsag::SearchMode::RANGE_SEARCH,
                                7,
                                1.5F,
                                3,
                                "{}",
                                nullptr,
                                1,
                                true,
                                "attr",
                                true,
                                nullptr,
                                true,
                                nullptr,
                                nullptr,
                                true,
                                nullptr,
                                false,
                                {42}};

    REQUIRE(request.mode_ == vsag::SearchMode::RANGE_SEARCH);
    REQUIRE(request.topk_ == 7);
    REQUIRE(request.radius_ == 1.5F);
    REQUIRE(request.limited_size_ == 3);
    REQUIRE(request.params_str_ == "{}");
    REQUIRE_FALSE(request.distance_batch_func_);
    REQUIRE(request.distance_batch_size_ == 1);
    REQUIRE(request.enable_attribute_filter_);
    REQUIRE(request.attribute_filter_str_ == "attr");
    REQUIRE(request.enable_filter_);
    REQUIRE(request.enable_bitset_filter_);
    REQUIRE(request.enable_iterator_search_);
    REQUIRE_FALSE(request.is_last_search_);
    REQUIRE(request.expected_labels_ == std::vector<int64_t>{42});
    REQUIRE_FALSE(request.threshold_.has_value());
}

TEST_CASE("(PR) Threshold filtering preserves allocator ownership", "[ft][threshold][pr]") {
    int64_t ids[] = {1, 2, 3};
    float distances[] = {0.0F, 1.0F, 2.0F};
    const char extra_info[] = "aabbcc";
    auto input = vsag::Dataset::Make();
    input->NumElements(1)
        ->Dim(3)
        ->Ids(ids)
        ->Distances(distances)
        ->ExtraInfoSize(2)
        ->ExtraInfos(extra_info)
        ->Owner(false);

    TrackingAllocator allocator;
    {
        auto result = vsag::FilterDatasetByThreshold(input, 1.0F, &allocator);
        REQUIRE(result->GetDim() == 2);
        REQUIRE(result->GetIds()[0] == 1);
        REQUIRE(result->GetIds()[1] == 2);
        REQUIRE(std::memcmp(result->GetExtraInfos(), "aabb", 4) == 0);
        REQUIRE(allocator.AllocatedBytes() > 0);
    }
    REQUIRE(allocator.AllocatedBytes() == 0);

    auto empty = vsag::FilterDatasetByThreshold(input, -1.0F, &allocator);
    REQUIRE(empty->GetDim() == 0);
    REQUIRE(empty->GetExtraInfoSize() == 0);
    REQUIRE(empty->GetExtraInfos() == nullptr);

    int64_t non_finite_ids[] = {7, 8, 9};
    float non_finite_distances[] = {-std::numeric_limits<float>::infinity(), 0.0F, 1.0F};
    auto non_finite_input = vsag::Dataset::Make();
    non_finite_input->NumElements(1)
        ->Dim(3)
        ->Ids(non_finite_ids)
        ->Distances(non_finite_distances)
        ->Owner(false);
    auto finite_only = vsag::FilterDatasetByThreshold(non_finite_input, 1.0F, &allocator, 1);
    REQUIRE(finite_only->GetDim() == 1);
    REQUIRE(finite_only->GetIds()[0] == 8);
    REQUIRE(finite_only->GetDistances()[0] == 0.0F);
    finite_only.reset();
    REQUIRE(allocator.AllocatedBytes() == 0);

    allocator.SetAllocationLimit(sizeof(int64_t) * 2);
    REQUIRE_THROWS_AS(vsag::FilterDatasetByThreshold(input, 1.0F, &allocator), std::bad_alloc);
    REQUIRE(allocator.AllocatedBytes() == 0);
}
