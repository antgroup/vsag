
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

static void
RequireRangeSearchDisableReorderChangesResult(const fixtures::TestIndex::IndexPtr& index,
                                              const fixtures::TestDatasetPtr& dataset,
                                              const std::string& search_param_with_reorder,
                                              const std::string& search_param_without_reorder,
                                              int64_t limited_size = 10) {
    const auto queries = dataset->query_;
    const auto query_count = queries->GetNumElements();
    const auto dim = queries->GetDim();
    bool found_difference = false;
    for (int64_t i = 0; i < query_count; ++i) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(queries->GetFloat32Vectors() + i * dim)
            ->Owner(false);
        auto with_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_with_reorder, limited_size);
        auto without_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_without_reorder, limited_size);
        REQUIRE(with_reorder.has_value());
        REQUIRE(without_reorder.has_value());
        if (with_reorder.value()->GetDim() != without_reorder.value()->GetDim()) {
            found_difference = true;
            break;
        }
        const auto result_dim = with_reorder.value()->GetDim();
        for (int64_t j = 0; j < result_dim; ++j) {
            if (with_reorder.value()->GetIds()[j] != without_reorder.value()->GetIds()[j] ||
                std::abs(with_reorder.value()->GetDistances()[j] -
                         without_reorder.value()->GetDistances()[j]) > 1e-6F) {
                found_difference = true;
                break;
            }
        }
        if (found_difference) {
            break;
        }
    }
    REQUIRE(found_difference);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Search with Sparse Vector",
                             "[ft][concurrent][hgraph]") {
    constexpr int64_t dim = 128;
    constexpr auto metric = "ip";
    constexpr auto sparse_encoding = "sparse";
    constexpr auto min_recall = 1.0F;
    INFO(fmt::format("metric_type: {}", metric));
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, dim, 0.8);
    const auto search_param = fmt::format(fixtures::search_param_tmp, 100, false);
    const HGraphBuildBlockLimit block_size;
    HGraphBuildInput input{{metric, dim, sparse_encoding}, base_count};
    input.build.data_type = sparse_encoding;
    auto index = input.Create(name);
    TestConcurrentAdd(index, dataset, true);
    TestGeneral(index, dataset, search_param, min_recall);
    auto index2 = input.Create(name);
    TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
}

static void
TestHGraphIgnoreReorder(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr auto parameter_temp_reorder = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "base_quantization_type": "sq8",
            "max_degree": 96,
            "ef_construction": 400,
            "precise_quantization_type": "fp32",
            "graph_type": "{}",
            "ignore_reorder": true
        }}
    }}
    )";
    float recall = 0.95;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            INFO(fmt::format("metric_type: {}, dim: {}, recall: {}", metric_type, dim, recall));
            const HGraphBuildBlockLimit block_size;
            auto dataset =
                HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
            std::string param =
                fmt::format(parameter_temp_reorder, metric_type, dim, resource->graph_type);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            TestIndex::TestBuildIndex(index, dataset);
            HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Ignore Reorder",
                                "[ft][search][hgraph]",
                                TestHGraphIgnoreReorder)

static void
TestHGraphSearchDisableReorder(const fixtures::HGraphTestIndexPtr& test_index,
                               const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr const char* search_param_tmp_disable_reorder = R"({{
            "hgraph": {{
                "ef_search": 200,
                "enable_reorder": {}
            }}
        }})";

    const auto search_param_with_reorder = fmt::format(search_param_tmp_disable_reorder, true);
    const auto search_param_without_reorder = fmt::format(search_param_tmp_disable_reorder, false);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            auto base_quantization_str = "sq4_uniform,fp32";
            float recall_with_reorder = 0.95F;
            float recall_without_reorder = 0.75F;
            INFO(
                fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                            "recall_with_reorder: {}, recall_without_reorder: {}",
                            metric_type,
                            dim,
                            base_quantization_str,
                            recall_with_reorder,
                            recall_without_reorder));
            const HGraphBuildBlockLimit block_size;
            HGraphBuildInput input{{metric_type, dim, base_quantization_str}, resource->base_count};
            input.build.graph_type = resource->graph_type;
            auto index = input.Create(test_index->name);
            auto dataset = input.MakeDataset();
            TestIndex::TestBuildIndex(index, dataset, true);
            auto recall_result_with_reorder = TestIndex::TestKnnSearch(
                index, dataset, search_param_with_reorder, recall_with_reorder, true);
            auto recall_result_without_reorder = TestIndex::TestKnnSearch(
                index, dataset, search_param_without_reorder, recall_without_reorder, true);
            auto iter_recall_result_with_reorder = TestIndex::TestKnnSearchIter(
                index, dataset, search_param_with_reorder, recall_with_reorder, true);
            auto iter_recall_result_without_reorder = TestIndex::TestKnnSearchIter(
                index, dataset, search_param_without_reorder, recall_without_reorder, true);
            REQUIRE(recall_result_with_reorder > recall_result_without_reorder);
            REQUIRE(iter_recall_result_with_reorder > iter_recall_result_without_reorder);
            RequireRangeSearchDisableReorderChangesResult(
                index, dataset, search_param_with_reorder, search_param_without_reorder);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search Disable Reorder",
                                "[ft][search][hgraph]",
                                TestHGraphSearchDisableReorder)

static void
TestHGraphSearchOverTime(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr const char* search_param = R"({
            "hgraph": {
                "ef_search": 200,
                "timeout_ms": 5.0
            }
        })";
    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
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
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestSearchOvertime(index, dataset, search_param);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search Over Time",
                                "[ft][search][hgraph]",
                                TestHGraphSearchOverTime)

// Tests for hops_limit search parameter
static void
TestHGraphHopsLimit(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;

    // Test with valid hops_limit (> ef_search)
    constexpr static const char* search_param_with_hops_limit = R"({
        "hgraph": {
            "ef_search": 30,
            "hops_limit": 100
        }
    })";

    // Test with invalid hops_limit (<= ef_search) - should warn and ignore
    constexpr static const char* search_param_invalid_hops_limit = R"({
        "hgraph": {
            "ef_search": 100,
            "hops_limit": 50
        }
    })";

    // Test without hops_limit (default behavior)
    constexpr static const char* search_param_without_hops_limit = R"({
        "hgraph": {
            "ef_search": 30
        }
    })";

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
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
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestBuildIndex(index, dataset, true);

                // Test with valid hops_limit - should work normally
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_with_hops_limit, recall * 0.9, true);

                // Test without hops_limit - should work normally
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_without_hops_limit, recall, true);

                // Test with invalid hops_limit - should warn but still work
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_invalid_hops_limit, recall, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Hops Limit", "[ft][search][hgraph]", TestHGraphHopsLimit)
