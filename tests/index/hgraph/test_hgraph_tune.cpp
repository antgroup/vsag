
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
TestHGraphTune(const fixtures::HGraphTestIndexPtr& test_index,
               const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    const auto& test_cases = resource->tune_cases;

    bool is_tested_disable_future_tuning = false;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str1, base_quantization_str2] : test_cases) {
                fixtures::daily::Phase configuration_phase("Tune transition",
                                                           {{"metric", metric_type},
                                                            {"dim", dim},
                                                            {"from", base_quantization_str1},
                                                            {"to", base_quantization_str2}});
                INFO(
                    fmt::format("metric_type: {}, dim: {}, base_quantization_str1: {}, "
                                "base_quantization_str2: {}",
                                metric_type,
                                dim,
                                base_quantization_str1,
                                base_quantization_str2));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str1) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    continue;  // Skip invalid RaBitQ configurations
                }

                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput source{{metric_type, dim, base_quantization_str1},
                                        resource->base_count};
                source.build.graph_type = resource->graph_type;
                source.build.store_raw_vector = true;
                auto target = source;
                target.build.quantization_str = base_quantization_str2;
                const auto target_params =
                    HGraphTestIndex::GenerateHGraphBuildParametersString(target.build);

                auto index1 = source.Create(test_index->name);
                auto index2 = target.Create(test_index->name);
                auto dataset =
                    HGraphTestIndex::pool.GetDatasetAndCreate(source.build.dim,
                                                              source.base_count,
                                                              source.build.metric_type,
                                                              /*with_path=*/false,
                                                              /*valid_ratio=*/0.8,
                                                              source.build.extra_info_size,
                                                              /*id_shift=*/16,
                                                              "dense",
                                                              resource->query_count);
                TestIndex::TestBuildIndex(index1, dataset, true);

                if (not is_tested_disable_future_tuning) {
                    auto index3 = source.Create(test_index->name);
                    if (resource->sample) {
                        TestIndex::TestBuildIndex(index3, dataset, true);
                    } else {
                        // Daily already built these exact vectors. Restore an independent copy
                        // for the tuning flag contract instead of repeating the expensive build.
                        fixtures::daily::Phase phase("Tune snapshot restore");
                        auto snapshot = index1->Serialize();
                        REQUIRE(snapshot.has_value());
                        REQUIRE(index3->Deserialize(snapshot.value()).has_value());
                        REQUIRE(index3->GetNumElements() == index1->GetNumElements());
                        TestIndex::TestKnnSearch(index3, dataset, search_param, 0.7, true);
                    }
                    // set disable_future_tuning
                    auto set_result = index3->Tune(target_params, true);
                    REQUIRE(set_result.has_value());
                    REQUIRE(set_result.value());

                    set_result = index3->Tune(target_params, false);
                    REQUIRE(set_result.has_value());
                    REQUIRE_FALSE(set_result.value());
                    is_tested_disable_future_tuning = true;
                }

                // set index param
                auto set_result = index1->Tune(target_params);
                REQUIRE(set_result.has_value());
                REQUIRE(set_result.value());

                // serialize test
                TestIndex::TestSerializeFile(index1, index2, dataset, search_param, true);

                // PR tuning covers the transition and its restored searchable result. The
                // independent core suites already run the full general contract matrix.
                if (resource->sample) {
                    TestIndex::TestKnnSearch(index1, dataset, search_param, 0.7, true);
                    TestIndex::TestKnnSearch(index2, dataset, search_param, 0.7, true);
                } else {
                    HGraphTestIndex::TestGeneral(index1, dataset, search_param, 0.7);
                    HGraphTestIndex::TestGeneral(index2, dataset, search_param, 0.7);
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Tune", "[ft][search][hgraph]", TestHGraphTune)

TEST_CASE("HGraph Tune uses available codes", "[ft][search][hgraph][tune_codes]") {
    using namespace fixtures;

    constexpr int64_t dim = 32;
    constexpr int64_t base_count = 256;
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, "cosine");

    auto make_parameters = [&](const std::string& quantization, bool store_raw = false) {
        HGraphTestIndex::HGraphBuildParam build_param("cosine", dim, quantization);
        build_param.thread_count = 1;
        build_param.store_raw_vector = store_raw;
        return HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    };
    auto make_index = [&](const std::string& quantization, bool store_raw = false) {
        auto index =
            TestIndex::TestFactory("hgraph", make_parameters(quantization, store_raw), true);
        TestIndex::TestBuildIndex(index, dataset, true);
        return index;
    };
    auto require_fp32_accuracy = [&](const TestIndex::IndexPtr& index) {
        constexpr float tolerance = 2e-6F;
        const auto* queries = dataset->query_->GetFloat32Vectors();
        const auto* gt_ids = dataset->ground_truth_->GetIds();
        const auto* gt_distances = dataset->ground_truth_->GetDistances();
        for (int64_t i = 0; i < dataset->query_->GetNumElements(); ++i) {
            for (int64_t j = 0; j < dataset->top_k; ++j) {
                auto pos = i * dataset->top_k + j;
                auto result = index->CalcDistanceById(queries + i * dim, gt_ids[pos]);
                REQUIRE(result.has_value());
                REQUIRE(std::abs(result.value() - gt_distances[pos]) < tolerance);
            }
        }
    };

    SECTION("separate raw codes") {
        auto index = make_index("sq8,bf16", true);
        auto result = index->Tune(make_parameters("fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("precise fp32 codes") {
        auto index = make_index("bf16,fp32");
        auto result = index->Tune(make_parameters("fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("base fp32 codes") {
        auto index = make_index("fp32,bf16");
        auto result = index->Tune(make_parameters("fp32,fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("unloaded precise codes") {
        auto parsed = vsag::JsonType::Parse(make_parameters("fp32,fp32"));
        parsed[vsag::INDEX_PARAM]["ignore_reorder"].SetBool(true);
        auto parameters = parsed.Dump();

        auto index = TestIndex::TestFactory("hgraph", parameters, true);
        TestIndex::TestBuildIndex(index, dataset, true);
        auto binary_set = index->Serialize();
        REQUIRE(binary_set.has_value());

        auto reloaded = TestIndex::TestFactory("hgraph", parameters, true);
        auto deserialize_result = reloaded->Deserialize(binary_set.value());
        REQUIRE(deserialize_result.has_value());

        auto tune_result = reloaded->Tune(make_parameters("fp32,fp32"), true);
        REQUIRE(tune_result.has_value());
        REQUIRE(tune_result.value());
        require_fp32_accuracy(reloaded);
    }

    SECTION("force-removed codes still cover active ids") {
        auto parsed = vsag::JsonType::Parse(make_parameters("fp32"));
        parsed[vsag::INDEX_PARAM]["support_force_remove"].SetBool(true);
        auto parameters = parsed.Dump();

        auto index = TestIndex::TestFactory("hgraph", parameters, true);
        TestIndex::TestBuildIndex(index, dataset, true);

        auto remove_result =
            index->Remove(dataset->base_->GetIds()[0], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() == 1);

        auto tune_result = index->Tune(make_parameters("bf16"), true);
        REQUIRE(tune_result.has_value());
        REQUIRE(tune_result.value());
    }

    SECTION("no usable codes") {
        auto index = make_index("sq8,bf16");
        auto result = index->Tune(make_parameters("bf16,bf16"));
        REQUIRE(result.has_value());
        REQUIRE_FALSE(result.value());
    }

    SECTION("no rebuild") {
        auto index = make_index("sq8,bf16");
        auto result = index->Tune(make_parameters("sq8"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
    }
}

TEST_CASE("(PR) HGraph Tune with ignore_reorder", "[ft][search][hgraph][pipnn][pr]") {
    using namespace fixtures;
    const HGraphBuildBlockLimit block_size;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 200;
    constexpr auto metric = "l2";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);

    const nlohmann::json common = {
        {"dtype", "float32"},
        {"metric_type", metric},
        {"dim", dim},
        {"index_param",
         {{"base_quantization_type", "fp32"},
          {"max_degree", 32},
          {"ef_construction", 100},
          {"build_thread_count", 0}}},
    };
    auto source = common;
    source["index_param"]["store_raw_vector"] = true;
    auto index =
        TestIndex::TestFactory("hgraph", WithHGraphGraphType(source.dump(), graph_type), true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto target = common;
    auto& reorder = target["index_param"];
    reorder["use_reorder"] = true;
    reorder["ignore_reorder"] = true;
    reorder["precise_quantization_type"] = "fp32";
    reorder["precise_io_type"] = "block_memory_io";
    const auto param2 = target.dump();

    auto tune_result = index->Tune(param2, true);
    REQUIRE(tune_result.has_value());
    REQUIRE(tune_result.value());

    auto base_range = index->GetMinAndMaxId();
    REQUIRE(base_range.has_value());

    int64_t query_id = dataset->base_->GetIds()[0];
    auto query_dataset = vsag::Dataset::Make();
    query_dataset->Dim(dim)
        ->NumElements(1)
        ->Ids(&query_id)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    std::string search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    vsag::SearchParam search_param_obj(false, search_param, nullptr, nullptr);
    auto search_result = index->KnnSearch(query_dataset, 5, search_param_obj);
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() > 0);
}
