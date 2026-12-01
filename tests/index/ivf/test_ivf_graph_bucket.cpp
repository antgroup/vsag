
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
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "framework/test_budget_context.h"
#include "functest.h"
#include "index/ivf/ivf_test_fixture.h"
#include "simd/fp32_simd.h"
#include "storage/serialization_tags.h"
#include "storage/serialization_template_test.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/engine.h"

// ============ Graph Bucket Searcher Tests ============

namespace {

std::string
GenerateIVFGraphBuildParametersString(const std::string& metric_type,
                                      int64_t dim,
                                      int buckets_count,
                                      int64_t graph_build_threshold) {
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "fp32",
            "ivf_train_type": "random",
            "graph_build_threshold": {}
        }}
    }}
    )";
    return fmt::format(parameter_temp, metric_type, dim, buckets_count, graph_build_threshold);
}

std::string
GenerateIVFGraphSearchParametersString(int scan_buckets_count, int ef_search) {
    constexpr auto search_param_template = R"(
    {{
        "ivf": {{
            "scan_buckets_count": {},
            "factor": 4.0,
            "first_order_scan_ratio": 1.0,
            "ef_search": {}
        }}
    }})";
    return fmt::format(search_param_template, scan_buckets_count, ef_search);
}

struct GraphBucketInput {
    static constexpr int64_t dim = 32;
    static constexpr auto metric = "l2";
    int64_t base_count;
    int buckets_count;
    int64_t graph_build_threshold;

    auto
    Create() const {
        return vsag::Factory::CreateIndex("ivf",
                                          GenerateIVFGraphBuildParametersString(
                                              metric, dim, buckets_count, graph_build_threshold));
    }

    fixtures::TestDatasetPtr
    MakeDataset(int64_t count) const {
        return fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, count, metric);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        return MakeDataset(base_count);
    }

    std::string
    ScanAllBuckets(int ef_search) const {
        return GenerateIVFGraphSearchParametersString(buckets_count, ef_search);
    }
};

}  // namespace

TEST_CASE("IVF GraphBucketSearcher Basic", "[ft][ivf][graph]") {
    const GraphBucketInput input{
        /*base_count=*/2000, /*buckets_count=*/10, /*graph_build_threshold=*/50};

    auto index = input.Create();
    REQUIRE(index.has_value());

    auto dataset = input.MakeDataset();
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    constexpr int64_t topk = 10;
    auto search_param = input.ScanAllBuckets(/*ef_search=*/100);
    auto result = index.value()->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_backend"]["fp32"].GetUint64() >=
            statistics["distance_evaluations_by_phase"]["approximate"].GetUint64());
}

TEST_CASE("IVF GraphBucketSearcher excludes non-finite threshold results",
          "[ft][ivf][graph][threshold][nonfinite]") {
    auto build_param = GenerateIVFGraphBuildParametersString("ip", 1, 1, 1);
    auto index = vsag::Factory::CreateIndex("ivf", build_param).value();
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, 1, R"({"ivf":{"scan_buckets_count":1,"ef_search":2},"threshold":1.0})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE("IVF GraphBucketSearcher Flat Fallback", "[ft][ivf][graph]") {
    const GraphBucketInput input{
        /*base_count=*/500,
        /*buckets_count=*/20,
        /*graph_build_threshold=*/10000};  // higher than any bucket -> all flat fallback

    auto index = input.Create();
    REQUIRE(index.has_value());

    auto dataset = input.MakeDataset();
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    constexpr int64_t topk = 10;
    auto search_param = input.ScanAllBuckets(/*ef_search=*/100);
    auto result = index.value()->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
}

TEST_CASE("IVF GraphBucketSearcher Add After Build Falls Back To Flat", "[ft][ivf][graph]") {
    const GraphBucketInput input{
        /*base_count=*/100, /*buckets_count=*/1, /*graph_build_threshold=*/30};

    auto index = input.Create();
    REQUIRE(index.has_value());

    auto dataset = input.MakeDataset();
    auto initial = vsag::Dataset::Make();
    initial->Dim(input.dim)
        ->Ids(dataset->base_->GetIds())
        ->NumElements(input.base_count - 1)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    REQUIRE(index.value()->Build(initial).has_value());

    auto added = vsag::Dataset::Make();
    added->Dim(input.dim)
        ->Ids(dataset->base_->GetIds() + input.base_count - 1)
        ->NumElements(1)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors() + (input.base_count - 1) * input.dim)
        ->Owner(false);
    REQUIRE(index.value()->Add(added).has_value());

    auto query = vsag::Dataset::Make();
    query->Dim(input.dim)
        ->NumElements(1)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors() + (input.base_count - 1) * input.dim)
        ->Owner(false);
    auto search_param = input.ScanAllBuckets(/*ef_search=*/100);
    auto result = index.value()->KnnSearch(query, 1, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == dataset->base_->GetIds()[input.base_count - 1]);
}

TEST_CASE("IVF RebuildBucketGraphs Restores Graph After Add", "[ft][ivf][graph]") {
    const GraphBucketInput input{
        /*base_count=*/1000, /*buckets_count=*/10, /*graph_build_threshold=*/30};
    auto dataset = input.MakeDataset();

    auto index = input.Create();
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(dataset->base_).has_value());

    auto add_count = 100;
    auto added_dataset = input.MakeDataset(add_count);
    REQUIRE(index.value()->Add(added_dataset->base_).has_value());

    auto rebuild_result = index.value()->RebuildIVFBucketGraphs();
    REQUIRE(rebuild_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    constexpr int64_t topk = 10;
    auto search_param = input.ScanAllBuckets(/*ef_search=*/100);
    auto result = index.value()->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);

    // Verify graph search was actually used (check statistics)
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
}

TEST_CASE("IVF RebuildBucketGraphs Disabled Threshold Rejected", "[ft][ivf][graph]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 100;
    auto buckets_count = 10;
    auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        metric, dim, "fp32", buckets_count);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);

    auto index = vsag::Factory::CreateIndex("ivf", param);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(dataset->base_).has_value());

    auto rebuild_result = index.value()->RebuildIVFBucketGraphs();
    REQUIRE_FALSE(rebuild_result.has_value());
    REQUIRE(rebuild_result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
}

TEST_CASE("IVF GraphBucketSearcher Serialization", "[ft][ivf][graph][serialize]") {
    const GraphBucketInput input{
        /*base_count=*/1000, /*buckets_count=*/10, /*graph_build_threshold=*/30};

    auto index = input.Create();
    REQUIRE(index.has_value());

    auto dataset = input.MakeDataset();
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    constexpr int64_t topk = 10;
    auto search_param = input.ScanAllBuckets(/*ef_search=*/100);
    auto before = index.value()->KnnSearch(query, topk, search_param);
    REQUIRE(before.has_value());

    // Serialize
    auto serial_result = index.value()->Serialize();
    REQUIRE(serial_result.has_value());

    // Deserialize
    auto restored = input.Create();
    REQUIRE(restored.has_value());
    auto load_result = restored.value()->Deserialize(serial_result.value());
    REQUIRE(load_result.has_value());

    auto after = restored.value()->KnnSearch(query, topk, search_param);
    REQUIRE(after.has_value());
    REQUIRE(after.value()->GetDim() == before.value()->GetDim());
    for (int64_t i = 0; i < before.value()->GetDim(); ++i) {
        REQUIRE(before.value()->GetIds()[i] == after.value()->GetIds()[i]);
    }
}

TEST_CASE("IVF GraphBucketSearcher Streaming Serialization", "[ft][ivf][graph][streaming]") {
    struct BlockSizeLimitRestore {
        uint64_t origin_size;
        ~BlockSizeLimitRestore() {
            vsag::Options::Instance().set_block_size_limit(origin_size);
        }
    };
    BlockSizeLimitRestore block_size_limit_restore{vsag::Options::Instance().block_size_limit()};
    vsag::Options::Instance().set_block_size_limit(1024 * 1024 * 2);

    const GraphBucketInput input{
        /*base_count=*/1000, /*buckets_count=*/10, /*graph_build_threshold=*/30};

    auto index = input.Create();
    REQUIRE(index.has_value());

    auto dataset = input.MakeDataset();
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    constexpr int64_t topk = 10;
    auto search_param = input.ScanAllBuckets(/*ef_search=*/100);
    auto before = index.value()->KnnSearch(query, topk, search_param);
    REQUIRE(before.has_value());

    // Streaming serialize
    std::stringstream stream;
    REQUIRE(index.value()->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();

    // Streaming deserialize
    auto restored = input.Create();
    REQUIRE(restored.has_value());
    std::stringstream load_stream(bytes);
    REQUIRE(restored.value()->DeserializeStreaming(load_stream).has_value());

    auto after = restored.value()->KnnSearch(query, topk, search_param);
    REQUIRE(after.has_value());
    REQUIRE(after.value()->GetDim() == before.value()->GetDim());
}

TEST_CASE("IVF GraphBucketSearcher Range Search", "[ft][ivf][graph][range]") {
    const GraphBucketInput input{
        /*base_count=*/1000, /*buckets_count=*/10, /*graph_build_threshold=*/30};

    auto index = input.Create();
    REQUIRE(index.has_value());

    auto dataset = input.MakeDataset();
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = input.ScanAllBuckets(/*ef_search=*/100);
    auto result = index.value()->RangeSearch(query, 100.0f, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
}

TEST_CASE("IVF GraphBucketSearcher Memory Usage", "[ft][ivf][graph][memory]") {
    const GraphBucketInput input{
        /*base_count=*/1000, /*buckets_count=*/10, /*graph_build_threshold=*/30};

    auto index = input.Create();
    REQUIRE(index.has_value());

    auto dataset = input.MakeDataset();
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto memory_usage = index.value()->GetMemoryUsage();
    REQUIRE(memory_usage > 0);
}

TEST_CASE("IVF GraphBucketSearcher Without Graph", "[ft][ivf][graph]") {
    const GraphBucketInput input{
        /*base_count=*/500, /*buckets_count=*/10, /*graph_build_threshold=*/0};  // disabled

    auto index = input.Create();
    REQUIRE(index.has_value());

    auto dataset = input.MakeDataset();
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    constexpr int64_t topk = 10;
    auto search_param = input.ScanAllBuckets(/*ef_search=*/100);
    auto result = index.value()->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF SearchWithRequest Bucket IDs Bypass",
                             "[ft][ivf][pr]") {
    constexpr auto dim = 32;
    constexpr auto buckets_count = 10;
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, "l2");
    constexpr int64_t query_count = 2;
    constexpr int64_t topk = 10;
    // The dataset owns both contiguous query rows for the lifetime of each request.
    const auto query_rows = [&](int64_t first, int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Float32Vectors(dataset->base_->GetFloat32Vectors() + first * dim)
            ->Owner(false);
    };
    const auto query = query_rows(0, 1);
    const auto batch_query = query_rows(0, query_count);
    const auto second_query = query_rows(1, 1);
    const auto make_request = [&](const vsag::DatasetPtr& rows, const std::string& params) {
        vsag::SearchRequest request;
        request.query_ = rows;
        request.topk_ = topk;
        request.params_str_ = params;
        return request;
    };

    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", buckets_count);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto search_param = fmt::format(R"({{"ivf":{{"scan_buckets_count":3}}}})");
    auto search_param_all = fmt::format(R"({{"ivf":{{"scan_buckets_count":{}}}}})", buckets_count);

    SECTION("bucket_ids bypass returns results from specified buckets") {
        // Verify bypass with ALL buckets produces identical results to default
        // routing scanning all buckets, proving the bypass path actually works
        std::vector<int64_t> all_bucket_ids;
        for (int64_t i = 0; i < buckets_count; ++i) {
            all_bucket_ids.push_back(i);
        }
        auto request_bypass_all = make_request(query, search_param_all);
        request_bypass_all.bucket_ids_ = {all_bucket_ids};
        auto result_bypass_all = index->SearchWithRequest(request_bypass_all);
        REQUIRE(result_bypass_all.has_value());

        auto request_default_all = make_request(query, search_param_all);
        auto result_default_all = index->SearchWithRequest(request_default_all);
        REQUIRE(result_default_all.has_value());

        REQUIRE(result_bypass_all.value()->GetDim() == result_default_all.value()->GetDim());
        const auto* bypass_ids = result_bypass_all.value()->GetIds();
        const auto* default_ids = result_default_all.value()->GetIds();
        const auto* bypass_dists = result_bypass_all.value()->GetDistances();
        const auto* default_dists = result_default_all.value()->GetDistances();
        for (int64_t i = 0; i < result_bypass_all.value()->GetDim(); ++i) {
            REQUIRE(bypass_ids[i] == default_ids[i]);
            REQUIRE(bypass_dists[i] == default_dists[i]);
        }
    }

    SECTION("empty bucket_ids behaves as default routing") {
        auto request = make_request(query, search_param);
        auto result_default = index->SearchWithRequest(request);
        REQUIRE(result_default.has_value());

        request.bucket_ids_ = {};
        auto result_empty = index->SearchWithRequest(request);
        REQUIRE(result_empty.has_value());
        REQUIRE(result_default.value()->GetDim() == result_empty.value()->GetDim());
        const auto* default_ids = result_default.value()->GetIds();
        const auto* empty_ids = result_empty.value()->GetIds();
        const auto* default_dists = result_default.value()->GetDistances();
        const auto* empty_dists = result_empty.value()->GetDistances();
        for (int64_t i = 0; i < result_default.value()->GetDim(); ++i) {
            REQUIRE(default_ids[i] == empty_ids[i]);
            REQUIRE(default_dists[i] == empty_dists[i]);
        }
    }

    SECTION("single bucket returns subset of results") {
        auto request_all = make_request(query, search_param_all);
        auto result_all = index->SearchWithRequest(request_all);
        REQUIRE(result_all.has_value());

        auto request_one = make_request(query, search_param);
        request_one.bucket_ids_ = {{0}};
        auto result_one = index->SearchWithRequest(request_one);
        REQUIRE(result_one.has_value());
        REQUIRE(result_one.value()->GetDim() <= result_all.value()->GetDim());
    }

    SECTION("reject invalid bucket id") {
        auto request = make_request(query, search_param);
        request.bucket_ids_ = {{static_cast<int64_t>(buckets_count + 100)}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }

    SECTION("reject negative bucket id") {
        auto request = make_request(query, search_param);
        request.bucket_ids_ = {{-1}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }

    SECTION("reject empty inner vector") {
        auto request = make_request(query, search_param);
        request.bucket_ids_ = {{}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }

    SECTION("batch queries use corresponding bucket ID lists") {
        std::vector<int64_t> all_bucket_ids;
        for (int64_t i = 0; i < buckets_count; ++i) {
            all_bucket_ids.push_back(i);
        }
        auto request = make_request(batch_query, search_param_all);
        request.bucket_ids_ = {all_bucket_ids, all_bucket_ids};
        auto batch_result = index->SearchWithRequest(request);
        REQUIRE(batch_result.has_value());
        REQUIRE(batch_result.value()->GetNumElements() == query_count);
        REQUIRE(batch_result.value()->GetDim() == request.topk_);

        vsag::SearchRequest first_request = request;
        first_request.query_ = query;
        first_request.bucket_ids_ = {all_bucket_ids};
        auto first_result = index->SearchWithRequest(first_request);
        REQUIRE(first_result.has_value());

        vsag::SearchRequest second_request = first_request;
        second_request.query_ = second_query;
        auto second_result = index->SearchWithRequest(second_request);
        REQUIRE(second_result.has_value());

        const auto* batch_ids = batch_result.value()->GetIds();
        const auto* batch_dists = batch_result.value()->GetDistances();
        for (int64_t i = 0; i < request.topk_; ++i) {
            REQUIRE(batch_ids[i] == first_result.value()->GetIds()[i]);
            REQUIRE(batch_dists[i] == first_result.value()->GetDistances()[i]);
            REQUIRE(batch_ids[request.topk_ + i] == second_result.value()->GetIds()[i]);
            REQUIRE(batch_dists[request.topk_ + i] == second_result.value()->GetDistances()[i]);
        }
    }

    SECTION("batch queries with default routing (no bucket_ids)") {
        auto request = make_request(batch_query, search_param_all);
        auto batch_result = index->SearchWithRequest(request);
        REQUIRE(batch_result.has_value());
        REQUIRE(batch_result.value()->GetNumElements() == query_count);
        REQUIRE(batch_result.value()->GetDim() == request.topk_);

        auto single_req = make_request(query, search_param_all);
        auto first_result = index->SearchWithRequest(single_req);
        REQUIRE(first_result.has_value());

        auto second_req = make_request(second_query, search_param_all);
        auto second_result = index->SearchWithRequest(second_req);
        REQUIRE(second_result.has_value());

        const auto* batch_ids = batch_result.value()->GetIds();
        const auto* batch_dists = batch_result.value()->GetDistances();
        for (int64_t i = 0; i < request.topk_; ++i) {
            REQUIRE(batch_ids[i] == first_result.value()->GetIds()[i]);
            REQUIRE(batch_dists[i] == first_result.value()->GetDistances()[i]);
            REQUIRE(batch_ids[request.topk_ + i] == second_result.value()->GetIds()[i]);
            REQUIRE(batch_dists[request.topk_ + i] == second_result.value()->GetDistances()[i]);
        }
    }

    SECTION("reject bucket ID lists that do not match query count") {
        auto request = make_request(batch_query, search_param);
        request.bucket_ids_ = {{0}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }

    SECTION("reject duplicate bucket ids") {
        auto request = make_request(query, search_param);
        request.bucket_ids_ = {{0, 0}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }
    SECTION("reject bucket_ids with disable_bucket_scan") {
        auto request =
            make_request(query, R"({"ivf":{"scan_buckets_count":3,"disable_bucket_scan":true}})");
        request.bucket_ids_ = {{0}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }
}
