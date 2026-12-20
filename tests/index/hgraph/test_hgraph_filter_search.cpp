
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
TestHGraphWithAttr(const fixtures::HGraphTestIndexPtr& test_index,
                   const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.75},
    };
    HGraphCaseBuildConfig config;
    config.graph_type = resource->graph_type;
    config.use_attr_filter = true;
    ForEachHGraphCase(resource, tmp_test_cases, config, [&](const HGraphBuildInput& input, float) {
        const HGraphBuildBlockLimit block_size;

        auto index = input.Create(test_index->name);
        auto dataset = input.MakeDataset();

        if (not index->CheckFeature(vsag::SUPPORT_BUILD)) {
            return;
        }
        auto build_result = index->Build(dataset->base_);
        REQUIRE(build_result.has_value());
        TestIndex::TestWithAttr(index, dataset, search_param, false);
        auto index2 = input.Create(HGraphTestIndex::name);

        REQUIRE_NOTHROW(test_serializion_file(*index, *index2, "serialize_hgraph"));
        TestIndex::TestWithAttr(index2, dataset, search_param, true);
    });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph With Attr",
                                "[ft][filter_search][hgraph]",
                                TestHGraphWithAttr)

static void
TestHGraphWithExtraInfo(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 256;
    auto search_ex_filter_param = fmt::format(fixtures::search_param_tmp, 500, true);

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
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestBuildAndSearch(index, dataset, search_param, recall);
                TestIndex::TestKnnSearchIter(index, dataset, search_param, recall, true);
                TestIndex::TestRangeSearch(index, dataset, search_param, recall, 10, true);
                TestIndex::TestGetExtraInfoById(index, dataset, extra_info_size);
                TestIndex::TestKnnSearchExFilter(
                    index, dataset, search_ex_filter_param, recall, true);
                TestIndex::TestUpdateExtraInfo(index, dataset, extra_info_size);
                TestIndex::TestKnnSearchExFilter(
                    index, dataset, search_ex_filter_param, recall, true);
                TestIndex::TestKnnSearchIter(
                    index, dataset, search_ex_filter_param, recall, true, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph With Extra Info",
                                "[ft][search][hgraph]",
                                TestHGraphWithExtraInfo)

namespace {
class IdSetFilter3290 : public vsag::Filter {
public:
    explicit IdSetFilter3290(std::set<int64_t> valid_ids, uint64_t total)
        : valid_ids_(std::move(valid_ids)), total_(total) {
    }

    bool
    CheckValid(int64_t id) const override {
        return valid_ids_.count(id) > 0;
    }

    float
    ValidRatio() const override {
        return static_cast<float>(valid_ids_.size()) / static_cast<float>(total_);
    }

private:
    std::set<int64_t> valid_ids_;
    uint64_t total_;
};
}  // namespace

TEST_CASE("HGraph filtered search keeps bridges between filter-rejected nodes",
          "[ft][hgraph][filter]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 400;
    constexpr int64_t first_valid = 360;
    constexpr uint64_t k = 5;
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
    }

    // The eligible vectors sit at the far end of a chain of rejected vectors, so a search that
    // discards rejected neighbors can never reach them from the query side.
    const auto build_param = fmt::format(R"({{"dtype":"float32","metric_type":"l2","dim":{},
        "index_param":{{"base_quantization_type":"fp32","max_degree":16,"ef_construction":100}}}})",
                                         dim);
    constexpr int64_t search_ef = 50;
    const auto search_parameters = [](int64_t ef_search, int parallelism = 0) {
        nlohmann::json params{{"hgraph", {{"ef_search", ef_search}, {"skip_ratio", 1.0}}}};
        if (parallelism > 0) {
            params["hgraph"]["parallelism"] = parallelism;
        }
        return params.dump();
    };
    const auto search_param = search_parameters(search_ef);
    const auto wide_search_param = search_parameters(count);

    std::vector<float> query_vector(dim, 0.0F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);

    // Approximate graphs can leave vectors unreachable even without a filter, so only vectors an
    // unfiltered search can reach are eligible. Try a few datasets until enough of the tail is
    // reachable.
    auto thread_pool = vsag::Engine::CreateThreadPool(4);
    REQUIRE(thread_pool.has_value());
    auto allocator = vsag::Engine::CreateDefaultAllocator();
    vsag::Resource resource(allocator, thread_pool.value());
    vsag::Engine engine(&resource);
    vsag::IndexPtr index;
    std::set<int64_t> eligible;
    for (uint32_t seed = 3290; seed < 3390 && index == nullptr; ++seed) {
        std::vector<float> vectors(count * dim, 0.0F);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> noise(0.0F, 0.3F);
        for (int64_t i = 0; i < count; ++i) {
            vectors[i * dim] = static_cast<float>(i);
            for (int64_t d = 1; d < dim; ++d) {
                vectors[i * dim + d] = noise(rng);
            }
        }
        auto created = engine.CreateIndex("hgraph", build_param);
        REQUIRE(created.has_value());
        auto candidate = created.value();
        auto base = vsag::Dataset::Make();
        base->NumElements(count)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Owner(false);
        REQUIRE(candidate->Build(base).has_value());
        auto all_valid = std::make_shared<IdSetFilter3290>(
            std::set<int64_t>(ids.begin(), ids.end()), static_cast<uint64_t>(count));
        auto result = candidate->KnnSearch(query, count, wide_search_param, all_valid);
        REQUIRE(result.has_value());
        std::set<int64_t> tail;
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            if (result.value()->GetIds()[i] >= first_valid) {
                tail.insert(result.value()->GetIds()[i]);
            }
        }
        if (tail.size() >= 2 * k) {
            index = candidate;
            eligible = tail;
        }
    }
    REQUIRE(index != nullptr);

    SECTION("enough eligible vectors") {
        auto filter = std::make_shared<IdSetFilter3290>(eligible, static_cast<uint64_t>(count));
        auto result = index->KnnSearch(query, k, search_param, filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(eligible.count(result.value()->GetIds()[i]) == 1);
        }
    }

    SECTION("fewer eligible vectors than k") {
        std::set<int64_t> few(std::prev(eligible.end(), 2), eligible.end());
        auto filter = std::make_shared<IdSetFilter3290>(few, static_cast<uint64_t>(count));
        auto result = index->KnnSearch(query, k, search_param, filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 2);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(few.count(result.value()->GetIds()[i]) == 1);
        }
    }
    SECTION("parallel search") {
        auto filter = std::make_shared<IdSetFilter3290>(eligible, static_cast<uint64_t>(count));
        auto result =
            index->KnnSearch(query, k, search_parameters(search_ef, /*parallelism=*/2), filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(eligible.count(result.value()->GetIds()[i]) == 1);
        }
    }

    SECTION("custom distance callback") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = static_cast<int64_t>(k);
        request.params_str_ = search_param;
        request.enable_filter_ = true;
        request.filter_ = std::make_shared<IdSetFilter3290>(eligible, static_cast<uint64_t>(count));
        request.distance_batch_size_ = 4;
        request.distance_batch_func_ = [](const int64_t* ids, uint64_t n, float* distances) {
            for (uint64_t i = 0; i < n; ++i) {
                distances[i] = static_cast<float>(ids[i]);
            }
        };
        auto result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(eligible.count(result.value()->GetIds()[i]) == 1);
            REQUIRE(result.value()->GetDistances()[i] ==
                    static_cast<float>(result.value()->GetIds()[i]));
        }
    }
}
