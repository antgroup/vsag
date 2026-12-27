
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

TEST_CASE("HGraph PiPNN supports remove after build", "[ft][hgraph][remove][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 200;
    HGraphBuildInput input{{"l2", dim, "fp32"}, count};
    input.build.graph_type = "pipnn";
    input.build.support_remove = true;
    input.build.thread_count = 4;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    REQUIRE(index->Build(dataset->base_).has_value());
    const auto removed_label = dataset->base_->GetIds()[0];
    auto remove_result = index->Remove(removed_label, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == 1);
    REQUIRE_FALSE(index->CheckIdExist(removed_label));
}

TEST_CASE("(PR) HGraph CalcDistanceById reports removed labels", "[ft][hgraph][remove][pr]") {
    using namespace fixtures;
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    build_param.support_remove = true;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    TestIndex::TestCalcDistanceByIdAfterRemove(index, dataset);
}

TEST_CASE("HGraph UpdateVector skips mark-removed neighbors",
          "[ft][hgraph][remove][update_vector][pr]") {
    // Regression: a MARK_REMOVE'd node stays linked in the graph while its label can no longer
    // be addressed. UpdateVector's neighbor-distance loop only caught std::runtime_error, so the
    // VsagException(INVALID_ARGUMENT) raised for such a neighbor escaped and failed the update.
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    build_param.support_remove = true;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    // The generated parameters use a large max_degree, so a 32-point graph links every node to
    // nearly every other one and the removed label is certainly some node's neighbor.
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 32, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    const int64_t dim = dataset->base_->GetDim();
    const int64_t count = static_cast<int64_t>(dataset->base_->GetNumElements());
    const auto* base_vectors = dataset->base_->GetFloat32Vectors();
    const auto* base_ids = dataset->base_->GetIds();
    REQUIRE(count > 1);

    const int64_t removed_id = base_ids[0];
    auto remove_result = index->Remove(removed_id, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == 1);
    REQUIRE_FALSE(index->CheckIdExist(removed_id));
    // MARK_REMOVE only drops the logical count and the label lookup; the node stays in the graph.
    REQUIRE(index->GetNumElements() == static_cast<uint64_t>(count - 1));

    // Perturb every surviving vector enough that the self-distance shortcut does not return
    // early, so the neighbor-distance loop really runs for each update.
    std::vector<float> updated(dim);
    int64_t accepted_id = -1;
    for (int64_t i = 1; i < count; ++i) {
        for (int64_t d = 0; d < dim; ++d) {
            updated[d] = base_vectors[i * dim + d] * 1.125F;
        }
        auto update = vsag::Dataset::Make();
        update->NumElements(1)->Dim(dim)->Float32Vectors(updated.data())->Owner(false);
        auto result = index->UpdateVector(base_ids[i], update);
        REQUIRE(result.has_value());
        if (result.value() and accepted_id == -1) {
            accepted_id = base_ids[i];
            // The stored vector must actually be replaced by the new one.
            auto after = index->CalcDistanceById(update, accepted_id);
            REQUIRE(after.has_value());
            REQUIRE(after.value() < 1e-4F);
        }
    }
    REQUIRE(accepted_id != -1);
}

static void
TestHGraphMarkRemove(const fixtures::HGraphTestIndexPtr& test_index,
                     const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    HGraphCaseBuildConfig config;
    config.support_remove = true;
    ForEachHGraphCase(
        resource, resource->test_cases, config, [&](const HGraphBuildInput& input, float recall) {
            const HGraphBuildBlockLimit block_size;
            auto index = input.Create(test_index->name);
            auto dataset = input.MakeDataset();
            TestIndex::TestMarkRemoveIndex(index, dataset, search_param, true);
            HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Mark Remove", "[ft][remove][hgraph]", TestHGraphMarkRemove)

static void
TestHGraphMerge(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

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
                auto model = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                constexpr uint64_t partition_count = 5;
                auto ret = model->Train(dataset->base_);
                REQUIRE(ret.has_value() == true);
                auto merge_index =
                    TestIndex::TestMergeIndexWithSameModel(model, dataset, partition_count, true);
                HGraphTestIndex::TestGeneral(merge_index, dataset, search_param, recall);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Merge", "[ft][merge][hgraph]", TestHGraphMerge)

static void
TestHGraphAdd(const fixtures::HGraphTestIndexPtr& test_index,
              const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource, resource->test_cases, {}, [&](const HGraphBuildInput& input, float recall) {
            const HGraphBuildBlockLimit block_size;
            auto index = input.Create(test_index->name);
            auto dataset = input.MakeDataset();
            TestIndex::TestAddIndex(index, dataset, true);
            if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            }
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Add", "[ft][build][hgraph]", TestHGraphAdd)
