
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
TestHGraphBuildAndContinueAdd(const fixtures::HGraphTestIndexPtr& test_index,
                              const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    HGraphCaseBuildConfig config;
    config.graph_type = resource->graph_type;
    ForEachHGraphCase(
        resource, resource->test_cases, config, [&](const HGraphBuildInput& input, float recall) {
            const HGraphBuildBlockLimit block_size;
            auto index = input.Create(test_index->name);
            auto dataset = input.MakeDataset();
            TestIndex::TestContinueAdd(index, dataset, true);
            HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            TestIndex::TestIndexDetailData(index);
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build & ContinueAdd Test",
                                "[ft][build][hgraph]",
                                TestHGraphBuildAndContinueAdd)

static void
TestHGraphFactor(const fixtures::HGraphTestIndexPtr& test_index,
                 const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr std::array<float, 4> factors{4.0F, 0.5F, -2.0F, 100.0F};

    constexpr static const char* search_param_template = R"(
        {{
            "hgraph": {{
                "ef_search": 200,
                "factor": {}
            }}
        }})";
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
                for (const auto factor : factors) {
                    CAPTURE(factor);
                    auto search_param = fmt::format(search_param_template, factor);
                    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
                }
            }
        }
    }
}

TEST_CASE("HGraph Factor Test", "[ft][factory][hgraph][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphFactor(test_index, resource);
}

TEST_CASE("HGraph Factor Test PiPNN", "[ft][factory][hgraph][pipnn][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetPiPNNResource(fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphFactor(test_index, resource);
}

void
TestHGraphTrainAndAddTest(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource, resource->test_cases, {}, [&](const HGraphBuildInput& input, float recall) {
            const HGraphBuildBlockLimit block_size;
            auto index = input.Create(test_index->name);
            auto dataset = input.MakeDataset();
            TestIndex::TestTrainAndAdd(index, dataset, true);
            HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Train & Add Test", "[ft][build][hgraph]", TestHGraphTrainAndAddTest)

static void
TestHGraphBuild(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    HGraphCaseBuildConfig config;
    config.graph_type = resource->graph_type;
    TestHGraphBuildAndGeneral(test_index, resource, config, /*export_ids=*/true);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build Test", "[ft][build][hgraph]", TestHGraphBuild)

TEST_CASE("HGraph PiPNN reuses core HGraph build checks", "[ft][build][hgraph][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 600;
    const auto quantization = GENERATE(
        std::string("fp32"), std::string("sq8"), std::string("rabitq,sq8,block_memory_io,32,1"));
    const auto graph_storage = GENERATE(std::string("flat"), std::string("compressed"));
    const auto metric_type = GENERATE(std::string("l2"), std::string("ip"), std::string("cosine"));
    CAPTURE(quantization, graph_storage, metric_type);

    HGraphBuildInput input{{metric_type, dim, quantization}, count};
    input.build.graph_type = "pipnn";
    input.build.graph_storage = graph_storage;
    input.build.thread_count = 4;
    input.build.store_raw_vector = true;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    TestIndex::TestBuildIndex(index, dataset, true);
    TestIndex::TestExportIDs(index, dataset);
    const float recall = quantization == "fp32" ? 0.99F : quantization == "sq8" ? 0.95F : 0.3F;
    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);

    auto restored = input.Create(HGraphTestIndex::name);
    TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

TEST_CASE("HGraph builds and searches dense configurations", "[ft][hgraph][pr][build_search]") {
    using namespace fixtures;
    const auto quantization = GENERATE(std::string("fp32"), std::string("sq8"));
    constexpr uint64_t dim = 64;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, quantization);
    TestBuildAndSearch({HGraphTestIndex::name,
                        HGraphTestIndex::GenerateHGraphBuildParametersString(build_param),
                        fmt::format(fixtures::search_param_tmp, 200, false),
                        dim,
                        500,
                        "l2",
                        0.95F});
}

static void
TestHGraphODescentBuild(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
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
                input.build.graph_type = "odescent";
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph ODescent Build", "[ft][build][hgraph]", TestHGraphODescentBuild)

static void
TestHGraphCompressedBuild(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    HGraphCaseBuildConfig config;
    config.graph_type = resource->graph_type;
    config.graph_storage = "compressed";
    TestHGraphBuildAndGeneral(test_index, resource, config);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Compressed Graph Build",
                                "[ft][build][hgraph]",
                                TestHGraphCompressedBuild)

static void
TestHGraphNonstandardID(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr int64_t label_shift = 48;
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
                const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                             resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(input.build.dim,
                                                                         input.base_count,
                                                                         input.build.metric_type,
                                                                         /*with_path=*/false,
                                                                         /*valid_ratio=*/0.8,
                                                                         /*extra_info_size=*/0,
                                                                         label_shift);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    TestIndex::TestAddIndex(index, dataset, true);
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                } else {
                    REQUIRE(index->CheckFeature(vsag::SUPPORT_BUILD));
                    TestIndex::TestBuildIndex(index, dataset, true);
                }
                // The test must store a label that cannot fit in a 32-bit ID.
                REQUIRE(dataset->base_->GetNumElements() > 1);
                const auto high_label = dataset->base_->GetIds()[1];
                REQUIRE(high_label == (int64_t{1} << label_shift));
                REQUIRE(index->CheckIdExist(high_label));
            }
        }
    }
}

TEST_CASE("HGraph Test NonstandardID", "[ft][build][hgraph][pr][test_tier]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    // A small graph still exercises labels that exceed 32 bits.
    resource->base_count = std::min<uint64_t>(resource->base_count, 600);
    TestHGraphNonstandardID(test_index, resource);
}

TEST_CASE("HGraph NonstandardID large graph", "[ft][build][hgraph][test_tier][nightly_matrix]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto identity = fixtures::budget::CurrentCaseIdentity(__FILE__);
    identity.name = "HGraph Test NonstandardID";
    auto resource = test_index->GetResource(true, identity);
    TestHGraphNonstandardID(test_index, resource);
}

static void
TestHGraphReverseEdges(const fixtures::HGraphTestIndexPtr& test_index,
                       const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(search_param_tmp, 100, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& test_case : resource->test_cases) {
                auto dim = raw_dim;
                const auto& base_quantization_str = test_case.first;
                const auto& recall = test_case.second;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.thread_count = 1;
                input.build.graph_type = resource->graph_type;
                auto param_json = vsag::JsonType::Parse(
                    HGraphTestIndex::GenerateHGraphBuildParametersString(input.build));
                auto index_param = param_json["index_param"];
                index_param[vsag::HGRAPH_USE_REVERSE_EDGES].SetBool(true);
                const auto mapped = vsag::HGraph::map_hgraph_param(index_param);
                REQUIRE(mapped[vsag::GRAPH_KEY][vsag::HGRAPH_USE_REVERSE_EDGES_KEY].GetBool());
                const auto param = param_json.Dump();
                REQUIRE(vsag::JsonType::Parse(param)["index_param"][vsag::HGRAPH_USE_REVERSE_EDGES]
                            .GetBool());

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = input.MakeDataset();
                // #3435: Serialize the same graph after checking its pre-round-trip recall.
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);

                fixtures::TempDir dir("hgraph_reverse_edge");
                const auto path = dir.GenerateRandomFile();
                {
                    fixtures::daily::Phase serialize_phase("Serialize");
                    std::ofstream out_file(path, std::ios::binary);
                    REQUIRE(out_file.is_open());
                    REQUIRE(index->Serialize(out_file).has_value());
                }

                auto deserialized_index = TestIndex::TestFactory(test_index->name, param, true);
                {
                    fixtures::daily::Phase deserialize_phase("Deserialize");
                    std::ifstream in_file(path, std::ios::binary);
                    REQUIRE(in_file.is_open());
                    REQUIRE(deserialized_index->Deserialize(in_file).has_value());
                }
                TestIndex::TestKnnSearch(deserialized_index, dataset, search_param, recall, true);
            }
        }
    }
}

HGRAPH_TIERED_PR_DAILY_CASE_WITH_PIPNN("HGraph Reverse Edges",
                                       "[ft][build][hgraph]",
                                       TestHGraphReverseEdges)
