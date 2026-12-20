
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

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Search Empty Index",
                             "[ft][hgraph]") {
    constexpr int64_t query_count = 2;
    constexpr int64_t topk = 10;
    constexpr float batch_range_radius = 10.0F;
    constexpr int64_t batch_range_limit = 1;
    auto resource =
        HGraphTestIndex::GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    for (const auto& metric_type : resource->metric_types) {
        auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
        auto ex_search_param = fmt::format(fixtures::search_param_tmp, 200, true);
        auto dim = resource->dims.front();
        auto& [base_quantization_str, recall] = all_test_cases[0];
        const HGraphBuildBlockLimit block_size;
        const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                     resource->base_count};
        auto index = input.Create(name);
        auto dataset = input.MakeDataset();
        auto batch_query = vsag::Dataset::Make();
        batch_query->NumElements(query_count)
            ->Dim(dataset->query_->GetDim())
            ->Float32Vectors(dataset->query_->GetFloat32Vectors())
            ->Owner(false);
        // Both an unbuilt and a fully deleted index must return rectangular padding.
        const auto check_padding = [&](const vsag::IndexPtr& target) {
            auto result = target->KnnSearch(batch_query, topk, search_param);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetNumElements() == batch_query->GetNumElements());
            REQUIRE(result.value()->GetDim() == topk);
            for (int64_t i = 0; i < query_count * topk; ++i) {
                REQUIRE(result.value()->GetIds()[i] == -1);
                REQUIRE(result.value()->GetDistances()[i] ==
                        std::numeric_limits<float>::infinity());
            }
        };
        check_padding(index);

        auto removed_index = input.Create(name);
        TestIndex::TestBuildIndex(removed_index, dataset, true);
        std::vector<int64_t> removed_ids(
            dataset->base_->GetIds(), dataset->base_->GetIds() + dataset->base_->GetNumElements());
        auto remove_result = removed_index->Remove(removed_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() == removed_ids.size());
        check_padding(removed_index);

        vsag::SearchRequest batch_range_request;
        batch_range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
        batch_range_request.query_ = batch_query;
        batch_range_request.radius_ = batch_range_radius;
        batch_range_request.limited_size_ = batch_range_limit;
        batch_range_request.params_str_ = search_param;
        auto batch_range_result = index->SearchWithRequest(batch_range_request);
        REQUIRE_FALSE(batch_range_result.has_value());
        auto direct_batch_range_result =
            index->RangeSearch(batch_query, batch_range_radius, search_param, batch_range_limit);
        REQUIRE_FALSE(direct_batch_range_result.has_value());
        TestGetMinAndMaxId(index, dataset, false);
        TestKnnSearch(index, dataset, search_param, recall, false);
        TestKnnSearchIter(index, dataset, search_param, recall, false);
        TestConcurrentKnnSearch(index, dataset, search_param, recall, false);
        TestRangeSearch(index, dataset, search_param, recall, 10, false);
        TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, false);
        TestFilterSearch(index, dataset, search_param, recall, false, true);
        TestCheckIdExist(index, dataset, false);
        TestCalcDistanceById(index, dataset, 2e-6, false);
        TestBatchCalcDistanceById(index, dataset, 2e-6, false);
        TestMultiQueryBatchCalcDistanceById(index, dataset, 2e-6, false, false, true);
        TestKnnSearchExFilter(index, dataset, ex_search_param, recall, false);
        TestKnnSearchIter(index, dataset, ex_search_param, recall, false, true);
        auto extra_info_input = input;
        extra_info_input.build.extra_info_size = 256;
        auto ex_index = extra_info_input.Create(name);
        REQUIRE(ex_index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID));
        auto ex_dataset = extra_info_input.MakeDataset();
        TestKnnSearchExFilter(ex_index, ex_dataset, ex_search_param, recall, false);
        TestKnnSearchIter(ex_index, ex_dataset, ex_search_param, recall, false, true);
        TestIndex::TestPersistenceRoundTrips(
            index, dataset, search_param, name, [&] { return input.Create(name); }, true);
    }
}
