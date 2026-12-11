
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

TEST_CASE("(PR) HGraph threshold iterator consumes rejected pages",
          "[ft][hgraph][threshold][iterator][pipnn][pr]") {
    constexpr int64_t dim = 1;
    constexpr int64_t base_count = 32;
    std::string params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":64,"use_reorder":false}
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto created =
        vsag::Factory::CreateIndex("hgraph", fixtures::WithHGraphGraphType(params, graph_type));
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors(base_count);
    std::vector<int64_t> ids(base_count);
    for (int64_t i = 0; i < base_count; ++i) {
        vectors[i] = static_cast<float>(i);
        ids[i] = i;
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    float query_value = 0.0F;
    query->NumElements(1)->Dim(dim)->Float32Vectors(&query_value)->Owner(false);

    vsag::IteratorContext* iter_ctx = nullptr;
    const auto search_params = R"({"hgraph":{"ef_search":8},"threshold":-1.0})";
    auto first =
        index->KnnSearch(query, 1, search_params, vsag::FilterPtr(nullptr), iter_ctx, false);
    const std::unique_ptr<vsag::IteratorContext> context(iter_ctx);
    REQUIRE(first.has_value());
    REQUIRE(first.value()->GetDim() == 0);
    auto* filter_ctx = dynamic_cast<vsag::IteratorFilterContext*>(context.get());
    REQUIRE(filter_ctx != nullptr);
    REQUIRE(filter_ctx->GetDiscardElementNum() == 0);
}

TEST_CASE("(PR) HGraph iterator search via SearchWithRequest with k>1 paging",
          "[ft][hgraph][iterator][search_with_request][pr]") {
    using namespace fixtures;
    constexpr int64_t kDim = 16;
    constexpr uint64_t kBaseCount = 200;
    constexpr int64_t kTopK = 10;
    constexpr int64_t kPageK = 3;
    const std::string kSearchParam = R"({
        "hgraph": {
            "ef_search": 80,
            "parallelism": 1,
            "enable_reorder": false,
            "brute_force_threshold": 0.0
        }
    })";

    const HGraphBuildInput input{{"l2", kDim, "fp32"}, kBaseCount};
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(kDim)
        ->Float32Vectors(dataset->query_->GetFloat32Vectors())
        ->Owner(false);

    // Baseline: standard KnnSearch via SearchWithRequest.
    vsag::SearchRequest baseline_req;
    baseline_req.topk_ = kTopK;
    baseline_req.params_str_ = kSearchParam;
    baseline_req.query_ = query;
    auto baseline_result = index->SearchWithRequest(baseline_req);
    REQUIRE(baseline_result.has_value());
    REQUIRE(baseline_result.value()->GetDim() == kTopK);
    std::vector<int64_t> baseline_ids(baseline_result.value()->GetIds(),
                                      baseline_result.value()->GetIds() + kTopK);

    const auto page_request =
        [&](int64_t page_size, vsag::IteratorContext*& context, bool is_last) {
            auto request = baseline_req;
            request.topk_ = page_size;
            request.enable_iterator_search_ = true;
            request.p_iter_ctx_ = &context;
            request.is_last_search_ = is_last;
            return request;
        };

    // Iterator search via SearchWithRequest with kPageK > 1.
    vsag::IteratorContext* iter_ctx = nullptr;
    std::vector<int64_t> pages_ids;

    while (pages_ids.size() < static_cast<size_t>(kTopK)) {
        bool is_last = false;
        if (pages_ids.size() + kPageK >= static_cast<size_t>(kTopK)) {
            is_last = true;
        }

        const auto req = page_request(kPageK, iter_ctx, is_last);

        auto page = index->SearchWithRequest(req);
        REQUIRE(page.has_value());

        int64_t dim = page.value()->GetDim();
        if (is_last) {
            REQUIRE(page.value()->GetDim() > 0);
        }
        REQUIRE(dim > 0);

        auto* ids = page.value()->GetIds();
        for (int64_t i = 0; i < dim; ++i) {
            pages_ids.push_back(ids[i]);
        }

        if (pages_ids.size() >= static_cast<size_t>(kTopK)) {
            break;
        }
    }

    if (pages_ids.size() > static_cast<size_t>(kTopK)) {
        pages_ids.resize(kTopK);
    }

    // Verify: no duplicate IDs across pages.
    std::set<int64_t> unique_ids(pages_ids.begin(), pages_ids.end());
    REQUIRE(unique_ids.size() == pages_ids.size());

    // Verify: each returned ID is also in the baseline full KNN result.
    std::set<int64_t> baseline_set(baseline_ids.begin(), baseline_ids.end());
    for (auto id : pages_ids) {
        REQUIRE(baseline_set.count(id) > 0);
    }

    // is_last_search=true drain test: first accumulate discard heap via regular
    // iterator searches, then drain with is_last.
    delete iter_ctx;
    iter_ctx = nullptr;
    {
        // Do a few regular page fetches to fill the discard heap.
        for (int i = 0; i < 3; ++i) {
            const auto fill_req = page_request(1, iter_ctx, /*is_last=*/false);

            auto page = index->SearchWithRequest(fill_req);
            REQUIRE(page.has_value());
            REQUIRE(page.value()->GetDim() > 0);
        }

        // Now drain with is_last=true — should return accumulated discard heap.
        const auto drain_req = page_request(100, iter_ctx, /*is_last=*/true);

        auto drain_result = index->SearchWithRequest(drain_req);
        REQUIRE(drain_result.has_value());
        // After a few regular searches with ef_search=80 and kBaseCount=200,
        // the discard heap should have accumulated many candidates.
        REQUIRE(drain_result.value()->GetDim() > 0);
    }

    // is_last_search=true with no prior discard: should return empty.
    {
        vsag::IteratorContext* fresh_ctx = nullptr;
        const auto direct_drain_req = page_request(1, fresh_ctx, /*is_last=*/true);

        auto result = index->SearchWithRequest(direct_drain_req);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 0);
        delete fresh_ctx;
    }

    delete iter_ctx;
}
