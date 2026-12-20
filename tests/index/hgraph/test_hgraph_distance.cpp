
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

TEST_CASE("HGraph CalcDistancesById default topk returns shaped result", "[ft][hgraph][pr]") {
    using namespace fixtures;

    const HGraphBuildInput input{{"l2", 16, "fp32"}, 256};
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    const auto count = dataset->top_k;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    auto result = index->CalcDistancesById(
        dataset->query_->GetFloat32Vectors(), dataset->ground_truth_->GetIds(), count, true, -1);
#pragma GCC diagnostic pop

    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDistances() != nullptr);
    REQUIRE(result.value()->GetNumElements() == 1);
    REQUIRE(result.value()->GetDim() == count);
}

TEST_CASE("(PR) HGraph Custom Batch Distance", "[ft][hgraph][custom_distance][pr]") {
    using namespace fixtures;

    const HGraphBuildInput input{{"l2", 16, "fp32"}, 256};
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    uint64_t max_batch_size = 0;
    vsag::SearchRequest request;
    request.topk_ = 5;
    request.params_str_ = fmt::format(fixtures::search_param_tmp, 256, false);
    request.distance_batch_size_ = 2;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t count, float* distances) {
        max_batch_size = std::max(max_batch_size, count);
        for (uint64_t i = 0; i < count; ++i) {
            distances[i] = static_cast<float>(ids[i]);
        }
    };

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(max_batch_size <= request.distance_batch_size_);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_backend"]["unknown"].GetUint64() ==
            statistics["distance_evaluations"].GetUint64());
    REQUIRE_FALSE(statistics["complete"].GetBool());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetDistances()[i] ==
                static_cast<float>(result.value()->GetIds()[i]));
    }

    auto invalid_batch_request = request;
    invalid_batch_request.distance_batch_size_ = 0;
    auto invalid_batch_size = index->SearchWithRequest(invalid_batch_request);
    REQUIRE_FALSE(invalid_batch_size.has_value());
    REQUIRE(invalid_batch_size.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto non_finite_request = request;
    non_finite_request.distance_batch_size_ = 1;
    non_finite_request.distance_batch_func_ = [](const int64_t*, uint64_t, float* distances) {
        distances[0] = std::numeric_limits<float>::quiet_NaN();
    };
    auto non_finite_score = index->SearchWithRequest(non_finite_request);
    REQUIRE_FALSE(non_finite_score.has_value());
    REQUIRE(non_finite_score.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto validation_request = request;
    validation_request.distance_batch_size_ = 1;
    validation_request.distance_batch_func_ = [](const int64_t*, uint64_t count, float* distances) {
        std::fill(distances, distances + count, 0.0F);
    };
    auto range_request = validation_request;
    range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    auto unsupported_range = index->SearchWithRequest(range_request);
    REQUIRE_FALSE(unsupported_range.has_value());
    REQUIRE(unsupported_range.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto parallel_request = validation_request;
    parallel_request.params_str_ = R"({"hgraph":{"ef_search":256,"parallelism":2}})";
    auto unsupported_parallel = index->SearchWithRequest(parallel_request);
    REQUIRE_FALSE(unsupported_parallel.has_value());
    REQUIRE(unsupported_parallel.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto brute_force_request = validation_request;
    brute_force_request.params_str_ = R"({"hgraph":{"ef_search":256,"brute_force_threshold":0.1}})";
    auto unsupported_brute_force = index->SearchWithRequest(brute_force_request);
    REQUIRE_FALSE(unsupported_brute_force.has_value());
    REQUIRE(unsupported_brute_force.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("HGraph dense Dataset single-ID distance contract", "[hgraph][distance_contract]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    const HGraphBuildInput input{{"l2", dim, "fp32"}, 256};
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);
    const auto query_view = [&](int64_t rows, int64_t query_dim) {
        return vsag::Dataset::Make()
            ->NumElements(rows)
            ->Dim(query_dim)
            ->Float32Vectors(dataset->base_->GetFloat32Vectors())
            ->Owner(false);
    };
    const auto query = query_view(1, dim);
    const auto id = dataset->base_->GetIds()[0];
    auto raw = index->CalcDistanceById(query->GetFloat32Vectors(), id);
    auto wrapped = index->CalcDistanceById(query, id);
    REQUIRE(raw.has_value());
    REQUIRE(wrapped.has_value());
    REQUIRE(raw.value() == wrapped.value());
    const auto wrong_dim = query_view(1, dim - 1);
    REQUIRE_FALSE(index->CalcDistanceById(wrong_dim, id).has_value());
    const auto multiple_rows = query_view(2, dim);
    REQUIRE_FALSE(index->CalcDistanceById(multiple_rows, id).has_value());
    REQUIRE_FALSE(index->CalcDistanceById(vsag::DatasetPtr{}, id).has_value());
}

TEST_CASE("HGraph empty index distance validation", "[hgraph][distance_contract]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    float query[dim] = {};
    int64_t ids[] = {100, 200};
    constexpr int64_t id_count = std::size(ids);
    auto single = index->CalcDistanceById(query, ids[0]);
    REQUIRE_FALSE(single.has_value());
    REQUIRE(single.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    auto batch = index->CalcDistancesById(query, ids, id_count);
    REQUIRE(batch.has_value());
    REQUIRE(batch.value()->GetDim() == id_count);
    REQUIRE(std::isnan(batch.value()->GetDistances()[0]));
    REQUIRE(std::isnan(batch.value()->GetDistances()[1]));
    REQUIRE_FALSE(batch.value()->GetValids()[0]);
    REQUIRE_FALSE(batch.value()->GetValids()[1]);
    auto empty = index->CalcDistancesById(static_cast<const float*>(nullptr), nullptr, 0);
    REQUIRE(empty.has_value());
    REQUIRE(empty.value()->GetDim() == 0);
    REQUIRE_FALSE(index->CalcDistancesById(query, ids, -1).has_value());
    REQUIRE_FALSE(index->CalcDistancesById(query, ids, id_count, true, 0).has_value());
    REQUIRE_FALSE(index->CalcDistancesById(query, nullptr, id_count).has_value());
    REQUIRE_FALSE(index->CalcDistanceById(static_cast<const float*>(nullptr), ids[0]).has_value());
}
