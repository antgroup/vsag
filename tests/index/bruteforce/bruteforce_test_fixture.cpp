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

#include "bruteforce_test_fixture.h"

#include <algorithm>
#include <iostream>

#include "framework/test_budget_context.h"

namespace fixtures {

TestDatasetPool BruteForceTestIndex::pool{};
fixtures::TempDir BruteForceTestIndex::dir{"BruteForce_test"};
const std::string BruteForceTestIndex::name = "brute_force";
const std::vector<std::pair<std::string, float>> BruteForceTestIndex::all_test_cases = {
    {"sq8", 0.90},
    {"fp32", 0.99},
    {"sq8_uniform", 0.90},
    {"bf16", 0.92},
    {"fp16", 0.92},
};

BruteForceResourcePtr
BruteForceTestIndex::GetResource(bool sample, const std::string& source_file) {
    const auto identity = budget::CurrentCaseIdentity(source_file);
    auto policy = budget::CurrentPolicy(!sample);
    const auto seed = budget::CaseSeed(identity.name, policy.seed);
    auto resource = std::make_shared<BruteForceTestResource>();
    const auto selected = budget::ShuffledIndices(all_test_cases.size(), seed);
    for (uint64_t i = 0; i < (sample ? 3 : all_test_cases.size()); ++i) {
        resource->test_cases.push_back(all_test_cases[selected[i]]);
    }
    const std::vector<std::string> metrics{"ip", "l2", "cosine"};
    const auto selected_metrics = budget::ShuffledIndices(metrics.size(), seed + 1);
    for (uint64_t i = 0; i < (sample ? 1 : 2); ++i) {
        resource->metric_types.push_back(metrics[selected_metrics[i]]);
    }
    // Every helper below passes the class's fixed 1000-row dataset size, including Daily.
    resource->base_count = base_count;
    auto quantizers = resource->test_cases;
    auto actual_metrics = resource->metric_types;
    const auto& name = identity.name;
    if (name.find("GetDistance By ID") != std::string::npos ||
        name.find("Remove By ID") != std::string::npos) {
        quantizers = {{"fp32", 0.99F}};
    }
    if (name.find("Remove By ID") != std::string::npos) {
        actual_metrics = {"l2"};
    }
    const bool estimate_memory = name.find("Estimate Memory") != std::string::npos;
    const bool allocator_case = name.find("Random Allocator") != std::string::npos;
    const auto desired_dims = estimate_memory ? std::vector<int>{1536}
                              : sample
                                  ? fixtures::get_common_used_dims(1, static_cast<int>(seed % 1000))
                                  : fixtures::get_index_test_dims(3, static_cast<int>(seed % 1000));
    std::vector<std::vector<budget::RunSpec>> candidates;
    for (const uint64_t dimension_limit : {8, 32, 64, 128, 256, 1536}) {
        std::vector<budget::RunSpec> runs;
        for (const auto& metric : actual_metrics) {
            for (uint64_t d = 0; d < desired_dims.size(); ++d) {
                for (const auto& [quantizer, recall] : quantizers) {
                    budget::Workload work;
                    work.dim = estimate_memory
                                   ? 1536
                                   : std::min<uint64_t>(desired_dims[d], dimension_limit);
                    work.num = base_count;
                    work.min_num = base_count;
                    work.query_num = 100;
                    work.metric = metric;
                    work.quantizer = quantizer;
                    work.oracle_runs = 1;
                    if (allocator_case) {
                        work.train_num = base_count;
                        work.train_runs = 1;
                        work.build_runs = 2;  // Failure probe plus successful build.
                        work.update_num = base_count;
                    } else if (!estimate_memory) {
                        // Complete-helper upper bounds include both Build search-parallelism
                        // variants, TestGeneral, copied indexes and attribute-filter searches.
                        work.train_num = base_count;
                        work.train_runs = 2;
                        work.build_runs = 2;
                        work.search_runs = 48;
                        work.search_candidates = base_count;
                        work.serialize_runs = 6;
                        work.update_num = base_count;
                    }
                    runs.push_back({metric + "/" + std::to_string(d) + "/" + quantizer, work});
                }
            }
        }
        candidates.push_back(std::move(runs));
    }
    policy.cap_points = sample ? 2000000000ULL : 400000000000ULL;
    const auto plan = budget::PlanCase(identity, policy, candidates);
    plan.Log(std::cout);
    for (uint64_t d = 0; d < desired_dims.size(); ++d) {
        resource->dims.push_back(static_cast<int>(plan.Runs()[d * quantizers.size()].workload.dim));
    }
    return resource;
}

std::string
BruteForceTestIndex::GenerateBruteForceBuildParametersString(const std::string& metric_type,
                                                             int64_t dim,
                                                             const std::string& quantization_str,
                                                             bool use_attr_filter) {
    std::string build_parameters_str;

    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "{}",
            "store_raw_vector": true,
            "use_attribute_filter": {}
        }}
    }}
    )";

    build_parameters_str =
        fmt::format(parameter_temp, metric_type, dim, quantization_str, use_attr_filter);

    return build_parameters_str;
}

void
BruteForceTestIndex::TestGeneral(const IndexPtr& index,
                                 const TestDatasetPtr& dataset,
                                 const std::string& search_param,
                                 float recall) {
    REQUIRE(index->GetIndexType() == vsag::IndexType::BRUTEFORCE);
    TestKnnSearch(index, dataset, search_param, recall, true);
    TestConcurrentKnnRangeAndFilter(index, dataset, search_param, recall);
    TestGetRawVectorByIds(index, dataset, true);
    TestCheckIdExist(index, dataset);
}

}  // namespace fixtures
