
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

#include "ivf_test_fixture.h"

namespace fixtures {

TestDatasetPool IVFTestIndex::pool{};
fixtures::TempDir IVFTestIndex::dir{"ivf_test"};
const std::string IVFTestIndex::name = "ivf";

// DON'T WORRY! IVF just can't achieve high recall on random datasets. so we set
// the expected recall with a small number in test cases
const std::vector<std::pair<std::string, float>> IVFTestIndex::all_test_cases = {
    {"fp32", 0.90},
    {"bf16", 0.88},
    {"fp16", 0.88},
    {"sq8", 0.84},
    {"sq8_uniform,fp32", 0.89},
    {"pq,fp32", 0.82},
    {"pqfs,fp16", 0.82},
};

uint64_t
IVFBudgetTrainingIterations(const std::string& name,
                            const std::string& train_type,
                            const std::string& quantizer) {
    // GNO-IMI always trains four 20-centroid partitions with 30 iterations, even
    // when the sampled train_type is random. The caller's 300-centroid envelope
    // bounds their combined 80 centroids. Single-level IVF defaults to 25.
    uint64_t iterations = name.find("GNO-IMI") != std::string::npos ? 30
                          : train_type == "kmeans"                  ? 25
                                                                    : 1;
    // PQ and PQFS independently train their codebooks with the default 25
    // iterations, including when the IVF partition uses random training.
    if (quantizer.rfind("pq", 0) == 0) {
        iterations += 25;
    }
    return iterations;
}

IVFResourcePtr
IVFTestIndex::GetResource(bool sample, const std::string& source_file) {
    const auto identity = budget::CurrentCaseIdentity(source_file);
    auto policy = budget::CurrentPolicy(!sample);
    const auto seed = budget::CaseSeed(identity.name, policy.seed);
    auto resource = std::make_shared<IVFTestResource>();
    const auto selected = budget::ShuffledIndices(all_test_cases.size(), seed);
    for (uint64_t i = 0; i < (sample ? 3 : all_test_cases.size()); ++i) {
        resource->test_cases.push_back(all_test_cases[selected[i]]);
    }
    const std::vector<std::string> metrics{"ip", "l2", "cosine"};
    const auto selected_metrics = budget::ShuffledIndices(metrics.size(), seed + 1);
    for (uint64_t i = 0; i < (sample ? 1 : 2); ++i) {
        resource->metric_types.push_back(metrics[selected_metrics[i]]);
    }
    resource->train_types = {budget::SampleInclusive(seed + 2, 0, 1) ? "kmeans" : "random"};
    resource->base_count = base_count * (sample ? 1 : 3);

    // Select coverage before choosing its legal scale. These helpers override the common
    // quantizer matrix; budget the matrix they actually execute, rather than unused draws.
    auto quantizers = resource->test_cases;
    const auto& name = identity.name;
    if (name == "IVF GetStatus") {
        resource->train_types = {"kmeans"};
    }
    if (name.find("IVF Build with Residual") != std::string::npos) {
        quantizers = {{"fp32", 0.90F},
                      {"bf16", 0.88F},
                      {"fp16", 0.88F},
                      {"sq8", 0.84F},
                      {"pq,fp32", 0.82F},
                      {"pqfs,fp32", 0.82F}};
    } else if (name.find("Search Disable Reorder") != std::string::npos) {
        quantizers = {{"sq4_uniform,fp32", 0.89F}};
    } else if (name.find("Large K") != std::string::npos ||
               name.find("With Attribute") != std::string::npos) {
        quantizers = {{"fp32", 0.75F}};
    }
    if (name.find("GNO-IMI Build with Residual") != std::string::npos) {
        quantizers.erase(
            std::remove_if(quantizers.begin(),
                           quantizers.end(),
                           [](const auto& item) { return item.first == "sq8_uniform,fp32"; }),
            quantizers.end());
    }
    const uint64_t num = name.find("Large K") != std::string::npos           ? 3000
                         : name.find("Estimate Memory") != std::string::npos ? 1000
                                                                             : resource->base_count;
    const auto desired_dims =
        sample ? fixtures::get_common_used_dims(1, static_cast<int>(seed % 1000), 257)
               : fixtures::get_index_test_dims(3, static_cast<int>(seed % 1000));
    std::vector<std::vector<budget::RunSpec>> candidates;
    for (const uint64_t dimension_limit : {8, 32, 64, 128, 256, 1536}) {
        std::vector<budget::RunSpec> runs;
        for (const auto& metric : resource->metric_types) {
            for (uint64_t d = 0; d < desired_dims.size(); ++d) {
                for (const auto& [quantizer, recall] : quantizers) {
                    budget::Workload work;
                    work.dim = std::min<uint64_t>(desired_dims[d], dimension_limit);
                    work.num = num;
                    work.query_num = 100;
                    work.train_num = num;
                    work.metric = metric;
                    work.quantizer = quantizer;
                    work.min_num = num;  // Keep cluster/training and large-k boundary sizes.
                    work.train_runs = name.find("Estimate Memory") != std::string::npos ? 2 : 1;
                    work.train_iterations =
                        IVFBudgetTrainingIterations(name, resource->train_types.front(), quantizer);
                    work.train_centroids = name.find("Large K") != std::string::npos ? 1000 : 300;
                    work.build_runs = 2;
                    work.build_candidates = work.train_centroids;
                    // A conservative complete-helper envelope, including TestGeneral,
                    // serialized copies, search parallelism and generator re-entry.
                    work.search_runs = 48;
                    work.search_candidates = num;
                    work.oracle_runs = 1;
                    work.serialize_runs = 6;
                    work.update_num = num;
                    work.repetitions = name.find("With Attribute") != std::string::npos ||
                                               name.find("Search Overtime") != std::string::npos
                                           ? 2
                                           : 1;
                    runs.push_back({metric + "/" + std::to_string(d) + "/" + quantizer, work});
                }
            }
        }
        candidates.push_back(std::move(runs));
    }
    // Fixed whole-matrix ceilings also fit the smallest legal dimension for every
    // required quantizer/metric combination, including independent PQ training.
    if (!sample) {
        policy.cap_points = 400000000000ULL;
    } else if (name.find("Search Overtime") != std::string::npos) {
        policy.cap_points = 8400000000ULL;
    } else if (name.find("Estimate Memory") != std::string::npos) {
        policy.cap_points = 7600000000ULL;
    } else if (name.find("IVF Build with Residual") != std::string::npos) {
        policy.cap_points = 4500000000ULL;
    } else if (name.find("GNO-IMI") != std::string::npos) {
        policy.cap_points = 4400000000ULL;
    } else if (name.find("Search Disable Reorder") != std::string::npos ||
               name.find("Large K") != std::string::npos ||
               name.find("With Attribute") != std::string::npos) {
        policy.cap_points = 4000000000ULL;
    } else {
        policy.cap_points = 4200000000ULL;
    }
    const auto plan = budget::PlanCase(identity, policy, candidates);
    plan.Log(std::cout);
    for (uint64_t d = 0; d < desired_dims.size(); ++d) {
        resource->dims.push_back(static_cast<int>(plan.Runs()[d * quantizers.size()].workload.dim));
    }
    return resource;
}

std::string
IVFTestIndex::GenerateIVFBuildParametersString(const std::string& metric_type,
                                               int64_t dim,
                                               const std::string& quantization_str,
                                               int buckets_count,
                                               const std::string& train_type,
                                               bool use_residual,
                                               int buckets_per_data,
                                               bool use_attr_filter,
                                               int thread_count,
                                               int64_t sample_count) {
    std::string build_parameters_str;
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "{}",
            "ivf_train_type": "{}",
            "use_reorder": {},
            "base_pq_dim": {},
            "precise_quantization_type": "{}",
            "use_residual": {},
            "buckets_per_data": {},
            "use_attribute_filter": {},
            "thread_count": {},
            "train_sample_count": {}
        }}
    }}
    )";

    auto strs = fixtures::SplitString(quantization_str, ',');
    std::string basic_quantizer_str = strs[0];
    bool use_reorder = false;
    std::string precise_quantizer_str = "fp32";
    auto pq_dim = dim;
    if (dim % 2 == 0 && basic_quantizer_str == "pq") {
        pq_dim = dim / 2;
    }
    if (strs.size() == 2) {
        use_reorder = true;
        precise_quantizer_str = strs[1];
    }
    build_parameters_str = fmt::format(parameter_temp,
                                       metric_type,
                                       dim,
                                       buckets_count,
                                       basic_quantizer_str,
                                       train_type,
                                       use_reorder,
                                       pq_dim,
                                       precise_quantizer_str,
                                       use_residual,
                                       buckets_per_data,
                                       use_attr_filter,
                                       thread_count,
                                       sample_count);
    INFO(build_parameters_str);
    return build_parameters_str;
}

std::string
IVFTestIndex::GenerateGNOIMIBuildParametersString(const std::string& metric_type,
                                                  int64_t dim,
                                                  const std::string& quantization_str,
                                                  int first_order_buckets_count,
                                                  int second_order_buckets_count,
                                                  const std::string& train_type,
                                                  bool use_residual,
                                                  int buckets_per_data,
                                                  int thread_count) {
    std::string build_parameters_str;

    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "first_order_buckets_count": {},
            "second_order_buckets_count": {},
            "base_quantization_type": "{}",
            "ivf_train_type": "{}",
            "use_reorder": {},
            "base_pq_dim": {},
            "precise_quantization_type": "{}",
            "use_residual": {},
            "buckets_per_data": {},
            "thread_count": {},
            "partition_strategy_type": "gno_imi"
        }}
    }}
    )";

    auto strs = fixtures::SplitString(quantization_str, ',');
    std::string basic_quantizer_str = strs[0];
    bool use_reorder = false;
    std::string precise_quantizer_str = "fp32";
    auto pq_dim = dim;
    if (dim % 2 == 0 && basic_quantizer_str == "pq") {
        pq_dim = dim / 2;
    }
    if (strs.size() == 2) {
        use_reorder = true;
        precise_quantizer_str = strs[1];
    }
    build_parameters_str = fmt::format(parameter_temp,
                                       metric_type,
                                       dim,
                                       first_order_buckets_count,
                                       second_order_buckets_count,
                                       basic_quantizer_str,
                                       train_type,
                                       use_reorder,
                                       pq_dim,
                                       precise_quantizer_str,
                                       use_residual,
                                       buckets_per_data,
                                       thread_count);

    INFO(build_parameters_str);
    return build_parameters_str;
}

void
IVFTestIndex::TestGeneral(const TestIndex::IndexPtr& index,
                          const TestDatasetPtr& dataset,
                          const std::string& search_param,
                          float recall) {
    REQUIRE(index->GetIndexType() == vsag::IndexType::IVF);
    TestKnnSearch(index, dataset, search_param, recall, true);
    TestConcurrentKnnRangeAndFilter(index, dataset, search_param, recall);
    TestStoredDistanceConsistency(index, dataset);
    TestMultiQueryBatchCalcDistanceById(
        index, dataset, 2e-6, index->CheckFeature(vsag::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));
    TestCheckIdExist(index, dataset);
}

}  // namespace fixtures
