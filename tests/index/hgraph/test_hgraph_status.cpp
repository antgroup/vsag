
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

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex, "HGraph GetStatus", "[ft][hgraph]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.support_duplicate = true;
                build_param.support_remove = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                const auto stats = vsag::JsonType::Parse(index->GetStats());
                REQUIRE(stats["total_count"].GetInt() == dataset->base_->GetNumElements());

                constexpr int64_t sample_count = 10;
                constexpr int64_t topk = 100;
                REQUIRE(dataset->query_->GetNumElements() >= sample_count);
                // Borrow ten rows without changing the metadata of the pooled dataset.
                auto sample = vsag::Dataset::Make()
                                  ->NumElements(sample_count)
                                  ->Dim(dim)
                                  ->Float32Vectors(dataset->query_->GetFloat32Vectors())
                                  ->Owner(false);
                vsag::SearchRequest request;
                request.topk_ = topk;
                request.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
                request.query_ = sample;
                const auto analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
                REQUIRE(analysis["_analysis"]["analysis_type"].GetString() == "search");
                REQUIRE(analysis["_analysis"]["sample_count"].GetUint64() == sample_count);
                REQUIRE(analysis["_analysis"]["topk"].GetInt() == topk);
                const auto recall_query = analysis["recall_query"].GetFloat();
                REQUIRE(recall_query >= 0.0F);
                REQUIRE(recall_query <= 1.0F);
            }
        }
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph ELP Optimizer",
                             "[ft][build][hgraph]") {
    fixtures::logger::LoggerReplacer _;
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);

    auto metric_type = fixtures::RandomSelect<std::string>({"l2", "ip", "cosine"})[0];
    INFO(fmt::format("metric_type: {}", metric_type));

    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "use_elp_optimizer": {},
            "base_quantization_type": "sq4_uniform",
            "max_degree": 64,
            "ef_construction": 200,
            "precise_quantization_type": "fp32",
            "ignore_reorder": true
        }}
    }}
    )";

    constexpr int64_t dim = 128;
    constexpr int64_t base_count = 100;
    const HGraphBuildBlockLimit block_size;
    auto base = pool.GetDatasetAndCreate(dim, base_count, metric_type);
    for (const bool use_elp_optimizer : {false, true}) {
        CAPTURE(use_elp_optimizer);
        const auto params = fmt::format(parameter_temp, metric_type, dim, use_elp_optimizer);
        auto index = TestFactory(name, params, true);
        REQUIRE(index->CheckFeature(vsag::SUPPORT_BUILD));
        TestBuildIndex(index, base);
    }
}
