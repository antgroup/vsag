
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
TestHGraphRandomAllocator(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr uint32_t allocator_seed = 1544291908U;
    RandomAllocator allocator(allocator_seed);
    CAPTURE(allocator_seed, resource->graph_type);
    const auto rows = [](const vsag::DatasetPtr& base, int64_t first, int64_t count) {
        const auto dim = base->GetDim();
        return vsag::Dataset::Make()
            ->Dim(dim)
            ->NumElements(count)
            ->Ids(base->GetIds() + first)
            ->Paths(base->GetPaths() + first)
            ->Float32Vectors(base->GetFloat32Vectors() + first * dim)
            ->Owner(false);
    };
    const auto create = [&](const HGraphBuildInput& input, vsag::Allocator& alloc) {
        return vsag::Factory::CreateIndex(
            test_index->name,
            HGraphTestIndex::GenerateHGraphBuildParametersString(input.build),
            &alloc);
    };
    HGraphCaseBuildConfig config;
    config.thread_count = 1;
    config.graph_type = resource->graph_type;
    ForEachHGraphCase(
        resource, resource->test_cases, config, [&](const HGraphBuildInput& input, float) {
            const HGraphBuildBlockLimit block_size;
            const auto created = create(input, allocator);
            if (not created.has_value()) {
                REQUIRE(created.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                return;
            }
            const auto dataset = input.MakeDataset();
            const auto& base = dataset->base_;
            const auto count = base->GetNumElements();
            const auto halfway = count / 2;
            const auto& index = created.value();
            const auto built = index->Build(rows(base, 0, halfway));
            if (not built.has_value()) {
                REQUIRE(built.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                return;
            }
            REQUIRE(index->GetNumElements() == halfway);
            for (int64_t row = halfway; row < count; ++row) {
                const auto added = index->Add(rows(base, row, 1));
                if (not added.has_value()) {
                    REQUIRE(added.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                    break;
                }
                REQUIRE(added.value().empty());
                REQUIRE(index->GetNumElements() == row + 1);
            }
        });

    // The fault run can stop before Add, so verify continuation independently.
    const HGraphBuildBlockLimit block_size;
    HGraphBuildInput control{{"l2", 16, "fp32"}, 64};
    config.Apply(control.build);
    const auto dataset = control.MakeDataset();
    const auto& base = dataset->base_;
    const auto count = base->GetNumElements();
    const auto halfway = count / 2;
    MemoryRecordAllocator recording;
    {
        auto created = create(control, recording);
        REQUIRE(created.has_value());
        const auto& index = created.value();
        REQUIRE(index->Build(rows(base, 0, halfway)).has_value());
        REQUIRE(index->GetNumElements() == halfway);
        const auto added = index->Add(rows(base, halfway, count - halfway));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        REQUIRE(index->GetNumElements() == count);
        REQUIRE(index->CheckIdExist(base->GetIds()[count - 1]));
        REQUIRE(recording.GetCurrentMemory() > 0);
    }
    REQUIRE(recording.GetCurrentMemory() == 0);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build & ContinueAdd Test With Random Allocator",
                                "[ft][build][hgraph]",
                                TestHGraphRandomAllocator)

static void
TestHGraphEstimateMemoryAndGetMemoryUsage(const fixtures::HGraphTestIndexPtr& test_index,
                                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr uint64_t extra_info_size = 64;
    const auto estimate_count = resource->base_count;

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
                HGraphBuildInput input{{metric_type, dim, base_quantization_str}, estimate_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                const auto params =
                    HGraphTestIndex::GenerateHGraphBuildParametersString(input.build);
                auto dataset = input.MakeDataset();
                TestIndex::TestEstimateMemory(test_index->name, params, dataset);
                TestIndex::TestGetMemoryUsage(test_index->name, params, dataset);
            }
        }
    }
}

HGRAPH_TIERED_PR_DAILY_CASE_WITH_PIPNN("HGraph Estimate Memory And Get Memory Usage",
                                       "[ft][memory][hgraph]",
                                       TestHGraphEstimateMemoryAndGetMemoryUsage)
