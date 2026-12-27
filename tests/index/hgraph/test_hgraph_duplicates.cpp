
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
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "hgraph_scenario_helpers.h"
#include "impl/filter/iterator_filter.h"
#include "index/hgraph/hgraph_test_fixture.h"
#include "inner_string_params.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "typing.h"
#include "vsag/deserialize_reader.h"
#include "vsag/engine.h"
#include "vsag/filter.h"
#include "vsag/options.h"
#include "vsag/resource.h"
#include "vsag/search_request.h"
#include "vsag/serialize_writer.h"

using namespace fixtures::hgraph_scenario;
using namespace fixtures::hgraph_test_matrix;

TEST_CASE("HGraph PiPNN preserves duplicate-vector search quality",
          "[ft][build][hgraph][duplicate][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 1000;
    const auto graph_storage = GENERATE(std::string("flat"), std::string("compressed"));
    const auto quantization = GENERATE(
        std::string("fp32"), std::string("sq8"), std::string("rabitq,sq8,block_memory_io,32,1"));
    CAPTURE(graph_storage, quantization);

    HGraphBuildInput input{{"l2", dim, quantization}, count};
    input.build.graph_type = "pipnn";
    input.build.graph_storage = graph_storage;
    input.build.support_duplicate = true;
    input.build.thread_count = 4;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = HGraphTestIndex::pool.GetDuplicateDataset(
        input.build.dim, input.base_count, input.build.metric_type);
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    TestIndex::TestBuildDuplicateIndex(index, dataset, "prefix", true);
    constexpr int64_t duplicate_topk = 10;
    auto duplicate_query = vsag::Dataset::Make();
    duplicate_query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    for (const int64_t search_thread_count : {1, 2}) {
        const auto duplicate_search_param =
            fmt::format(R"({{"hgraph":{{"ef_search":200,"parallel_search_thread_count":{}}}}})",
                        search_thread_count);
        auto duplicate_result =
            index->KnnSearch(duplicate_query, duplicate_topk, duplicate_search_param);
        REQUIRE(duplicate_result.has_value());
        REQUIRE(duplicate_result.value()->GetDim() == duplicate_topk);
        const auto duplicate_distance = duplicate_result.value()->GetDistances()[0];
        for (int64_t i = 0; i < duplicate_result.value()->GetDim(); ++i) {
            REQUIRE(std::abs(duplicate_result.value()->GetDistances()[i] - duplicate_distance) <=
                    2e-6F);
        }
    }
    const float recall = quantization == "fp32" ? 0.99F : quantization == "sq8" ? 0.95F : 0.3F;
    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
    auto restored = input.Create(HGraphTestIndex::name);
    TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

// See #3504 for the Nightly failure caused by omitting added labels from the oracle.
TEST_CASE("HGraph Duplicate filtered recall preserves slots for nearer labels",
          "[ft][hgraph][duplicate][pr][regression]") {
    using namespace fixtures;
    auto dataset = TestDataset::CreateTestDataset(4, 16, "l2");
    const int64_t ids[] = {0, 1, 2};
    const float vectors[] = {1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0};
    const float query[] = {0, 0, 0, 0};
    const float top_k_distances[] = {0, 1};
    dataset->base_ =
        vsag::Dataset::Make()->Dim(4)->NumElements(3)->Ids(ids)->Float32Vectors(vectors)->Owner(
            false);
    dataset->filter_query_ =
        vsag::Dataset::Make()->Dim(4)->NumElements(1)->Float32Vectors(query)->Owner(false);
    dataset->filter_ground_truth_ =
        vsag::Dataset::Make()->Dim(2)->NumElements(1)->Distances(top_k_distances)->Owner(false);
    dataset->filter_function_ = [](int64_t) { return false; };
    dataset->top_k = 2;

    const std::vector<int64_t> aliases = {3, 4};
    const int64_t base_and_alias[] = {1, 3};
    const int64_t both_tied[] = {3, 4};
    auto result = vsag::Dataset::Make()->Dim(2)->Ids(base_and_alias)->Owner(false);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 2);
    result->Ids(both_tied);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 1);

    // Adding multiple labels of the nearest row can tighten the exact top-k cutoff.
    const float nearest_first[] = {0, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0};
    dataset->base_->Float32Vectors(nearest_first);
    result->Ids(base_and_alias);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 1);

    dataset->query_ = dataset->filter_query_;
    dataset->ground_truth_ = dataset->filter_ground_truth_;
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, false) == 1);

    // A strict filter can leave unused slots in the base-only oracle.
    const float partial_top_k[] = {1, -1};
    dataset->filter_ground_truth_->Distances(partial_top_k);
    dataset->filter_function_ = [](int64_t id) { return id != 1; };
    result->Dim(1);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 1);

    dataset->filter_function_ = [](int64_t id) { return id != 1 && id != 3; };
    result->Dim(2);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 2);

    dataset->filter_function_ = [](int64_t) { return true; };
    result->Dim(0);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 0);
}

static void
RunHGraphDuplicateChecks(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource,
                         const std::string& graph_storage,
                         bool run_full_search_checks,
                         bool run_serialize_check) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    for (const auto* duplicate_pos : {"prefix", "suffix", "middle"}) {
        for (auto metric_type : resource->metric_types) {
            for (auto raw_dim : resource->dims) {
                for (auto& [base_quantization_str, recall] : resource->test_cases) {
                    auto dim = raw_dim;
                    if (!SupportsHGraphDuplicateQuantizer(base_quantization_str)) {
                        continue;
                    }
                    INFO(fmt::format(
                        "metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}, "
                        "duplicate_pos: {}",
                        metric_type,
                        dim,
                        base_quantization_str,
                        recall,
                        duplicate_pos));
                    if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                        dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                        dim = fixtures::RABITQ_MIN_RACALL_DIM;
                    }
                    const HGraphBuildBlockLimit block_size;
                    HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                           resource->base_count};
                    input.build.graph_type = resource->graph_type;
                    input.build.support_duplicate = true;
                    input.build.graph_storage = graph_storage;
                    auto index = input.Create(test_index->name);
                    auto dataset = HGraphTestIndex::pool.GetDuplicateDataset(
                        input.build.dim, input.base_count, input.build.metric_type);
                    const auto first_row_aliases =
                        TestIndex::TestBuildDuplicateIndex(index, dataset, duplicate_pos, true);
                    if (run_full_search_checks) {
                        const auto count_knn_hits = [&](uint64_t query,
                                                        const vsag::DatasetPtr& result) {
                            return dataset->CountDenseKnnHits(
                                query, result, metric_type, first_row_aliases, false);
                        };
                        TestIndex::TestKnnSearch(
                            index, dataset, search_param, recall, true, count_knn_hits);
                        // TODO(inabao): Fix knn search iter test
                        // TestIndex::TestKnnSearchIter(index, dataset, search_param, recall, true);
                        TestIndex::TestConcurrentKnnSearch(
                            index, dataset, search_param, recall, true, count_knn_hits);
                        // Range checks use base-only radius ground truth. They can undercount
                        // eligible appended aliases and need a separate radius-based oracle.
                        TestIndex::TestRangeSearch(index, dataset, search_param, recall, 10, true);
                        TestIndex::TestRangeSearch(
                            index, dataset, search_param, recall / 2.0, 5, true);
                        TestIndex::TestFilterSearch(
                            index,
                            dataset,
                            search_param,
                            recall,
                            true,
                            true,
                            [&](uint64_t query, const vsag::DatasetPtr& result) {
                                return dataset->CountDenseKnnHits(
                                    query, result, metric_type, first_row_aliases, true);
                            });
                        TestIndex::TestCheckIdExist(index, dataset);
                        // Duplicate indexes can retain lossy codes without FP32 originals.
                        // Check stored-distance consistency for every configuration, while
                        // retaining exact-oracle coverage when FP32 storage is available.
                        TestIndex::TestStoredDistanceConsistency(index, dataset);
                        if (base_quantization_str.find("fp32") != std::string::npos) {
                            TestIndex::TestCalcDistanceById(index, dataset);
                            TestIndex::TestBatchCalcDistanceById(index, dataset);
                        }
                        TestIndex::TestGetRawVectorByIds(index, dataset);
                        TestIndex::TestMultiQueryBatchCalcDistanceById(index, dataset);
                        TestIndex::TestSearchAllocator(
                            index, dataset, search_param, recall, true, count_knn_hits);
                    }
                    if (run_serialize_check) {
                        auto index2 = input.Create(test_index->name);
                        TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                    }
                }
            }
        }
    }
}

static void
TestHGraphDuplicate(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    RunHGraphDuplicateChecks(test_index, resource, "flat", true, true);
}

static void
TestHGraphDuplicateSerializeCompressed(const fixtures::HGraphTestIndexPtr& test_index,
                                       const fixtures::HGraphResourcePtr& resource) {
    RunHGraphDuplicateChecks(test_index, resource, "compressed", false, true);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Duplicate",
                                "[ft][build][hgraph][duplicate]",
                                TestHGraphDuplicate)

TEST_CASE("(PR) HGraph Duplicate Serialize Compressed",
          "[ft][build][duplicate][serialize][hgraph][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphDuplicateSerializeCompressed(test_index, resource);
}

TEST_CASE("(PR) HGraph Duplicate Serialize Compressed PiPNN",
          "[ft][build][duplicate][serialize][hgraph][pipnn][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetPiPNNResource(fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphDuplicateSerializeCompressed(test_index, resource);
}

static void
TestHGraphDuplicateBuild(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (const auto* graph_storage : {"flat", "compressed"}) {
        for (auto metric_type : resource->metric_types) {
            for (auto raw_dim : resource->dims) {
                for (auto& [base_quantization_str, recall] : resource->test_cases) {
                    auto dim = raw_dim;
                    INFO(fmt::format(
                        "metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                        metric_type,
                        dim,
                        base_quantization_str,
                        recall));
                    if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                        dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                        dim = fixtures::RABITQ_MIN_RACALL_DIM;
                    }
                    const HGraphBuildBlockLimit block_size;

                    HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                           resource->base_count};
                    input.build.support_duplicate = true;
                    input.build.graph_storage = graph_storage;
                    input.build.graph_type = resource->graph_type;
                    auto index = input.Create(test_index->name);
                    auto dataset = input.MakeDataset();
                    TestIndex::TestDuplicateAdd(index, dataset);
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Duplicate Build",
                                "[ft][build][duplicate][hgraph]",
                                TestHGraphDuplicateBuild)

TEST_CASE("HGraph returns finite duplicate labels at the entry point within ef",
          "[ft][hgraph][duplicate]") {
    // Mirror of the non-finite case: the entry point's duplicate labels must be expanded when its
    // own distance is finite as well.
    const auto params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false,"support_duplicate":true,
        "deduplicate_storage":true}
    })";
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    constexpr int64_t dim = 1;
    constexpr float shared_value = 0.5F;
    const std::vector<int64_t> ids = {10, 20};
    const auto label_count = static_cast<int64_t>(ids.size());
    const std::vector<float> vectors(label_count * dim, shared_value);
    auto base = vsag::Dataset::Make();
    base->NumElements(label_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = shared_value;
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(&query_vector)->Owner(false);
    for (const int64_t thread_count : {1, 2}) {
        const auto search_params =
            fmt::format(R"({{"hgraph":{{"ef_search":{},"parallel_search_thread_count":{}}}}})",
                        label_count,
                        thread_count);
        auto result = index->KnnSearch(query, label_count, search_params);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == label_count);
        std::set<int64_t> result_ids(result.value()->GetIds(),
                                     result.value()->GetIds() + result.value()->GetDim());
        REQUIRE(result_ids == std::set<int64_t>{10, 20});
        REQUIRE(result.value()->GetDistances()[0] <= 1e-6F);
        REQUIRE(result.value()->GetDistances()[1] <= 1e-6F);
    }
}
