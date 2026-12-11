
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
using namespace fixtures::hgraph_test_matrix;

static void
TestHGraphReaderIO(const fixtures::HGraphTestIndexPtr& test_index,
                   const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (!SupportsHGraphReaderQuantizer(metric_type, dim, base_quantization_str)) {
                    continue;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                auto reader_input = input;
                if (base_quantization_str.find(',') != std::string::npos) {
                    reader_input.build.quantization_str += ",reader_io";
                }
                auto index2 = reader_input.Create(test_index->name);
                TestIndex::TestSerializeReaderSet(
                    index, index2, dataset, search_param, test_index->name, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Reader IO", "[ft][serialize][hgraph]", TestHGraphReaderIO)

static void
TestHGraphDiskIOType(const fixtures::HGraphTestIndexPtr& test_index,
                     const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    float recall = 0.98;
    ForEachHGraphDiskIOCase(
        resource,
        [&](const auto& metric_type,
            int dim,
            const auto& memory_io_str,
            const auto& disk_io_str,
            const auto& graph_io_type) {
            fixtures::daily::Phase configuration_phase("Disk tuple",
                                                       {{"metric", metric_type},
                                                        {"dim", dim},
                                                        {"memory", memory_io_str},
                                                        {"disk", disk_io_str},
                                                        {"graph_io", graph_io_type}});
            INFO(fmt::format(
                "metric_type: {}, dim: {}, memory_io_str: {}, disk_io_str: {}, graph_io_type: {}",
                metric_type,
                dim,
                memory_io_str,
                disk_io_str,
                graph_io_type));
            const HGraphBuildBlockLimit block_size;
            HGraphBuildInput source{{metric_type, dim, memory_io_str}, resource->base_count};
            source.build.graph_type = resource->graph_type;
            auto index = source.Create(test_index->name);
            auto dataset = source.MakeDataset();
            TestIndex::TestBuildIndex(index, dataset, true);
            auto restored = source;
            restored.build.quantization_str = disk_io_str;
            restored.build.graph_io_type = graph_io_type;
            auto disk_index = restored.Create(test_index->name);
            TestIndex::TestSerializeFile(index, disk_index, dataset, search_param, true);
            HGraphTestIndex::TestGeneral(disk_index, dataset, search_param, recall);
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Disk IO Type Index",
                                "[ft][serialize][hgraph]",
                                TestHGraphDiskIOType)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph ReadCache With Async Backend",
                             "[ft][hgraph][cacheio][pr]") {
    auto resource =
        HGraphTestIndex::GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    constexpr int64_t dim = 128;
    constexpr auto metric = "l2";
    constexpr uint64_t precise_cache_bytes = 256ULL * 1024 * 1024;
    constexpr float expected_recall = 0.98F;
    const std::string search_param = R"({"hgraph": {"ef_search": 200}})";

    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric);

    auto precise_file_path = HGraphTestIndex::dir.GenerateRandomFile(false);
    std::string read_cache_param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "base_quantization_type": "sq8",
            "precise_quantization_type": "fp32",
            "max_degree": 96,
            "ef_construction": 500,
            "base_pq_dim": {},
            "base_io_type": "memory_io",
             "precise_io_type": "async_io",
             "precise_enable_read_cache": true,
            "precise_file_path": "{}",
            "precise_cache_total_size": {},
            "graph_io_type": "block_memory_io"
        }}
    }}
    )",
                                               metric,
                                               dim,
                                               dim,
                                               precise_file_path,
                                               precise_cache_bytes);

    auto cache_index = TestIndex::TestFactory(name, read_cache_param, true);
    TestIndex::TestBuildIndex(cache_index, dataset, true);
    HGraphTestIndex::TestGeneral(cache_index, dataset, search_param, expected_recall);
}
