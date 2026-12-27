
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

#pragma once

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "build_and_search.h"
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "impl/filter/iterator_filter.h"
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

namespace fixtures {

class HGraphTestResource {
public:
    std::vector<int> dims;
    std::vector<std::pair<std::string, float>> test_cases;
    std::vector<std::string> metric_types;
    uint64_t base_count;
    std::string graph_type{"nsw"};
    bool sample{true};
    uint64_t query_count{100};
    uint64_t disk_graph_io_start{0};
    int64_t disk_case_index{-1};
    fixtures::budget::CaseIdentity identity;
    std::vector<std::pair<std::string, std::string>> tune_cases;
    std::shared_ptr<const budget::CasePlan> budget_plan;
    bool report_budget{true};
};

using HGraphResourcePtr = std::shared_ptr<HGraphTestResource>;
class HGraphTestIndex : public fixtures::TestIndex {
public:
    struct HGraphBuildParam {
        std::string metric_type;
        int64_t dim;
        std::string quantization_str = "sq8";
        uint32_t rabitq_num_bit_base = 1;
        uint32_t rabitq_num_bit_query = 32;
        int thread_count = 5;
        int extra_info_size = 0;
        std::string data_type = "float32";
        std::string graph_type = "nsw";
        std::string graph_storage = "flat";
        bool support_remove = false;
        bool use_attr_filter = false;
        bool store_raw_vector = false;
        bool support_duplicate = false;
        std::string graph_io_type = "block_memory_io";
        std::string graph_file_path = "./graph_storage";
        HGraphBuildParam(const std::string& metric_type,
                         int64_t dim,
                         const std::string& quantization_str)
            : metric_type(metric_type), dim(dim), quantization_str(quantization_str) {
        }
    };

    static std::string
    GenerateHGraphBuildParametersString(const HGraphBuildParam& param);

    static HGraphResourcePtr
    GetResource(bool sample, const budget::CaseIdentity& identity, bool report_budget = true);

    static HGraphResourcePtr
    GetPiPNNResource(const budget::CaseIdentity& identity, bool report_budget = true);

    static bool
    IsRaBitQ(const std::string& quantization_str);

    static void
    TestGeneral(const IndexPtr& index,
                const TestDatasetPtr& dataset,
                const std::string& search_param,
                float recall,
                bool expect_success = true);

    static void
    TestMemoryUsageDetail(const IndexPtr& index);

    static TestDatasetPool pool;

    static fixtures::TempDir dir;

    static uint64_t base_count;

    static const std::string name;

    static const std::vector<std::pair<std::string, float>> all_test_cases;
};
using HGraphTestIndexPtr = std::shared_ptr<HGraphTestIndex>;

class RejectAllFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t) const override {
        return false;
    }

    bool
    CheckValid(const char*) const override {
        return false;
    }

    float
    ValidRatio() const override {
        return 0.0F;
    }
};

inline constexpr const char* search_param_tmp = R"(
        {{
            "hgraph": {{
                "ef_search": {},
                "use_extra_info_filter": {}
            }}
        }})";

inline std::string
WithHGraphGraphType(const std::string& parameters, const std::string& graph_type) {
    auto parsed = vsag::JsonType::Parse(parameters);
    parsed[vsag::INDEX_PARAM]["graph_type"].SetString(graph_type);
    return parsed.Dump();
}

inline std::string
MakeHGraphQueryComputerCountParam(const std::string& quantization,
                                  const std::string& reorder_source,
                                  bool store_raw_vector = false,
                                  int build_thread_count = 4,
                                  const std::string& graph_type = "nsw") {
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, quantization);
    build_param.thread_count = build_thread_count;
    build_param.graph_io_type = "memory_io";
    build_param.store_raw_vector = store_raw_vector;
    build_param.graph_type = graph_type;

    auto param =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    param["index_param"]["use_reorder"].SetBool(true);
    param["index_param"]["reorder_source"].SetString(reorder_source);
    return param.Dump();
}

}  // namespace fixtures
