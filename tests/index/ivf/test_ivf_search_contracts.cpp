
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

#include <optional>

#include "ivf_case_matrix.h"

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Search Disable Bucket Scan",
                             "[ft][search][ivf][pr]") {
    constexpr auto dim = 32;
    constexpr auto buckets_count = 10;
    constexpr auto scan_buckets_count = 3;
    constexpr int64_t topk = 1;
    const auto routing_parameters = [](int count, bool disable_bucket_scan) {
        nlohmann::json params{{"ivf", {{"scan_buckets_count", count}}}};
        if (disable_bucket_scan) {
            params["ivf"]["disable_bucket_scan"] = true;
        }
        return params.dump();
    };
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, "l2");
    std::vector<float> query_vector(dataset->base_->GetFloat32Vectors(),
                                    dataset->base_->GetFloat32Vectors() + dim);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);

    auto check_bucket_result = [](const vsag::DatasetPtr& result,
                                  int64_t num_queries,
                                  int64_t buckets_per_query,
                                  int64_t max_bucket_id) {
        REQUIRE(result->GetNumElements() == num_queries);
        REQUIRE(result->GetDim() == buckets_per_query);
        REQUIRE(result->GetDistances() != nullptr);
        for (int64_t q = 0; q < num_queries; ++q) {
            int valid = 0;
            for (int64_t b = 0; b < buckets_per_query; ++b) {
                auto idx = q * buckets_per_query + b;
                auto id = result->GetIds()[idx];
                if (id >= 0) {
                    REQUIRE(id < max_bucket_id);
                    REQUIRE(std::isfinite(result->GetDistances()[idx]));
                    ++valid;
                }
            }
            REQUIRE(valid > 0);
        }
    };

    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", buckets_count);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto normal_result =
        index->KnnSearch(query, topk, routing_parameters(scan_buckets_count, false));
    REQUIRE(normal_result.has_value());
    REQUIRE(normal_result.value()->GetDistances() != nullptr);

    const auto route_params = routing_parameters(scan_buckets_count, true);
    auto knn_result = index->KnnSearch(query, topk, route_params);
    REQUIRE(knn_result.has_value());
    check_bucket_result(knn_result.value(), 1, scan_buckets_count, buckets_count);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = topk;
    request.params_str_ = route_params;
    auto request_result = index->SearchWithRequest(request);
    REQUIRE(request_result.has_value());
    check_bucket_result(request_result.value(), 1, scan_buckets_count, buckets_count);

    constexpr auto gno_imi_first_order_bucket_count = 4;
    constexpr auto gno_imi_second_order_bucket_count = 4;
    auto gno_imi_param = IVFTestIndex::GenerateGNOIMIBuildParametersString(
        "l2", dim, "fp32", gno_imi_first_order_bucket_count, gno_imi_second_order_bucket_count);
    auto gno_imi_index = TestIndex::TestFactory(IVFTestIndex::name, gno_imi_param, true);
    TestIndex::TestBuildIndex(gno_imi_index, dataset, true);

    constexpr auto gno_scan = 20;
    auto gno_request = request;
    gno_request.params_str_ = routing_parameters(gno_scan, true);
    auto gno_imi_result = gno_imi_index->SearchWithRequest(gno_request);
    REQUIRE(gno_imi_result.has_value());
    check_bucket_result(gno_imi_result.value(),
                        1,
                        gno_scan,
                        gno_imi_first_order_bucket_count * gno_imi_second_order_bucket_count);

    SECTION("batch queries") {
        constexpr int64_t query_count = 3;
        std::vector<float> batch(dim * query_count);
        for (int64_t row = 0; row < query_count; ++row) {
            std::copy(query_vector.begin(), query_vector.end(), batch.data() + row * dim);
        }
        auto batch_query = vsag::Dataset::Make();
        batch_query->NumElements(query_count)->Dim(dim)->Float32Vectors(batch.data())->Owner(false);
        auto batch_req = request;
        batch_req.query_ = batch_query;
        auto batch_result = index->SearchWithRequest(batch_req);
        REQUIRE(batch_result.has_value());
        check_bucket_result(batch_result.value(), query_count, scan_buckets_count, buckets_count);
    }

    SECTION("reject zero queries") {
        auto zero_query = vsag::Dataset::Make();
        zero_query->NumElements(0)->Dim(dim)->Owner(false);
        auto bad_request = request;
        bad_request.query_ = zero_query;
        auto bad_result = index->SearchWithRequest(bad_request);
        REQUIRE_FALSE(bad_result.has_value());
    }

    SECTION("reject null float32 vectors") {
        auto null_query = vsag::Dataset::Make();
        null_query->NumElements(1)->Dim(dim)->Owner(false);
        auto null_request = request;
        null_request.query_ = null_query;
        auto null_result = index->SearchWithRequest(null_request);
        REQUIRE_FALSE(null_result.has_value());
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Custom Batch Distance",
                             "[ft][search][ivf][pr]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 200;
    constexpr uint64_t batch_size = 7;
    constexpr int bucket_count = 4;
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", bucket_count);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    TestIndex::TestBuildIndex(index, dataset, true);

    std::atomic<uint64_t> largest_batch{0};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    const auto all_buckets = nlohmann::json{{"ivf", {{"scan_buckets_count", bucket_count}}}};
    request.params_str_ = all_buckets.dump();
    request.distance_batch_size_ = batch_size;
    request.distance_batch_func_ = [&largest_batch](
                                       const int64_t* ids, uint64_t size, float* distances) {
        auto previous = largest_batch.load();
        while (previous < size and not largest_batch.compare_exchange_weak(previous, size)) {
        }
        for (uint64_t i = 0; i < size; ++i) {
            distances[i] = static_cast<float>(ids[i]);
        }
    };

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == 1);
    REQUIRE(result.value()->GetDim() == request.topk_);
    REQUIRE(largest_batch.load() > 0);
    REQUIRE(largest_batch.load() <= batch_size);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["routing"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_backend"]["unknown"].GetUint64() > 0);
    REQUIRE_FALSE(statistics["complete"].GetBool());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetDistances()[i] ==
                static_cast<float>(result.value()->GetIds()[i]));
    }

    auto threshold_request = request;
    threshold_request.threshold_ = -1.0F;
    auto threshold_result = index->SearchWithRequest(threshold_request);
    REQUIRE(threshold_result.has_value());
    REQUIRE(threshold_result.value()->GetDim() == 0);

    auto range_request = request;
    range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    auto range_result = index->SearchWithRequest(range_request);
    REQUIRE_FALSE(range_result.has_value());
    REQUIRE(range_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto invalid_batch_request = request;
    invalid_batch_request.distance_batch_size_ = 0;
    auto invalid_batch_result = index->SearchWithRequest(invalid_batch_request);
    REQUIRE_FALSE(invalid_batch_result.has_value());
    REQUIRE(invalid_batch_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto route_params = all_buckets;
    route_params["ivf"]["disable_bucket_scan"] = true;
    auto route_only_request = request;
    route_only_request.params_str_ = route_params.dump();
    auto route_only_result = index->SearchWithRequest(route_only_request);
    REQUIRE_FALSE(route_only_result.has_value());
    REQUIRE(route_only_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto parallel_params = all_buckets;
    parallel_params["ivf"]["parallelism"] = 2;
    auto parallel_request = request;
    parallel_request.params_str_ = parallel_params.dump();
    auto parallel_result = index->SearchWithRequest(parallel_request);
    REQUIRE(parallel_result.has_value());
    REQUIRE(parallel_result.value()->GetDim() == result.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(parallel_result.value()->GetIds()[i] == result.value()->GetIds()[i]);
        REQUIRE(parallel_result.value()->GetDistances()[i] == result.value()->GetDistances()[i]);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF reorder applies threshold to exact distances",
                             "[ft][search][ivf][threshold][pr]") {
    constexpr int64_t dim = 16;
    constexpr int bucket_count = 10;
    constexpr int64_t topk = 2;
    constexpr float exact_threshold = 0.0F;
    constexpr float permissive_threshold = 1e9F;
    auto param =
        IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "sq8,fp32", bucket_count);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    const auto search_params =
        nlohmann::json{{"ivf", {{"scan_buckets_count", bucket_count}, {"factor", 4.0}}}};
    const auto with_threshold = [&](float threshold) {
        auto params = search_params;
        params["threshold"] = threshold;
        return params.dump();
    };
    auto result = index->KnnSearch(query, topk, with_threshold(exact_threshold));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() >= 1);
    REQUIRE(result.value()->GetDim() <= topk);
    REQUIRE(result.value()->GetIds()[0] == dataset->base_->GetIds()[0]);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetDistances()[i] <= exact_threshold);
        if (i > 0) {
            REQUIRE(result.value()->GetDistances()[i - 1] <= result.value()->GetDistances()[i]);
        }
    }

    vsag::SearchRequest reasoning_request;
    reasoning_request.query_ = query;
    reasoning_request.topk_ = topk;
    reasoning_request.params_str_ = search_params.dump();
    reasoning_request.threshold_ = -1.0F;
    reasoning_request.expected_labels_ = {dataset->base_->GetIds()[0]};
    auto reasoning_result = index->SearchWithRequest(reasoning_request);
    REQUIRE(reasoning_result.has_value());
    REQUIRE(reasoning_result.value()->GetDim() == 0);
    REQUIRE(reasoning_result.value()->GetReasoning().find("0/1 expected labels found") !=
            std::string::npos);

    auto post_filter_baseline = index->KnnSearch(query, topk, with_threshold(permissive_threshold));
    REQUIRE(post_filter_baseline.has_value());
    REQUIRE(post_filter_baseline.value()->GetDim() == topk);
    reasoning_request.threshold_ = permissive_threshold;
    reasoning_request.expected_labels_ = {post_filter_baseline.value()->GetIds()[1]};
    auto post_filter_reasoning = index->SearchWithRequest(reasoning_request);
    REQUIRE(post_filter_reasoning.has_value());
    REQUIRE(post_filter_reasoning.value()->GetReasoning().find("1/1 expected labels found") !=
            std::string::npos);
}

namespace {

struct IVFNonFiniteThresholdInput {
    static constexpr int64_t dim = 1;
    static constexpr int bucket_count = 1;

    vsag::IndexPtr
    Build(const std::string& quantizer) const {
        const auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
            "ip", dim, quantizer, bucket_count, "random");
        auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
        auto base = vsag::Dataset::Make()
                        ->NumElements(ids.size())
                        ->Dim(dim)
                        ->Ids(ids.data())
                        ->Float32Vectors(vectors.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).has_value());
        return index;
    }

    vsag::DatasetPtr
    Query() const {
        return vsag::Dataset::Make()
            ->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(vectors.data())
            ->Owner(false);
    }

    std::string
    SearchParameters(std::optional<float> factor = std::nullopt) const {
        nlohmann::json params{{"ivf", {{"scan_buckets_count", bucket_count}}}, {"threshold", 1.0F}};
        if (factor.has_value()) {
            params["ivf"]["factor"] = *factor;
        }
        return params.dump();
    }

    const std::array<float, 2> vectors{std::numeric_limits<float>::max(), 0.0F};
    const std::array<int64_t, 2> ids{10, 20};
};

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF threshold filters before top-k selection",
                             "[ft][search][ivf][threshold][nonfinite][pr]") {
    const IVFNonFiniteThresholdInput input;
    auto index = input.Build("fp32");
    auto result = index->KnnSearch(input.Query(), 1, input.SearchParameters());
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF reorder filters non-finite exact distances before selection",
                             "[ft][search][ivf][reorder][threshold][nonfinite][pr]") {
    const IVFNonFiniteThresholdInput input;
    auto index = input.Build("sq8,fp32");
    auto result = index->KnnSearch(input.Query(), 1, input.SearchParameters(2.0F));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF reorder filters non-finite approximate distances before capping",
                             "[ft][search][ivf][reorder][threshold][nonfinite][pr]") {
    const IVFNonFiniteThresholdInput input;
    auto index = input.Build("fp32,fp32");
    auto result = index->KnnSearch(input.Query(), 1, input.SearchParameters(1.0F));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}
