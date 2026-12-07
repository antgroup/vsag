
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

#include "ivf_case_matrix.h"

static void
RunIVFContinueAdd(const fixtures::IVFResourcePtr& resource,
                  const std::vector<std::pair<std::string, float>>& cases,
                  bool residual,
                  bool check_export_ids) {
    using namespace fixtures;
    ForEachIVFCase(resource, cases, [&](const IVFDenseBuildInput& input, float recall) {
        RunWithGeneratedBlockSizeLimit([&] {
            const auto search_param =
                fmt::format(fixtures::ivf_search_param_tmp, input.ScanBuckets(250));
            auto index = input.Create(residual);
            auto dataset = input.MakeDataset();
            TestIndex::TestContinueAdd(index, dataset, true);
            if (index->CheckFeature(vsag::SUPPORT_ADD_AFTER_BUILD)) {
                IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                if (check_export_ids) {
                    TestIndex::TestExportIDs(index, dataset);
                }
            }
        });
    });
}

static void
TestIVFBuildAndContinueAdd(const fixtures::IVFResourcePtr& resource) {
    RunIVFContinueAdd(resource, resource->test_cases, false, true);
}

IVF_PR_DAILY_CASE("IVF Build & ContinueAdd Test",
                  "[ft][build][concurrent][ivf]",
                  TestIVFBuildAndContinueAdd)

static void
TestIVFBuildWithResidual(const fixtures::IVFResourcePtr& resource) {
    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.90},
        {"bf16", 0.88},
        {"fp16", 0.88},
        {"sq8", 0.84},
        {"pq,fp32", 0.82},
        {"pqfs,fp32", 0.82},
    };
    RunIVFContinueAdd(resource, tmp_test_cases, true, false);
}

IVF_PR_DAILY_CASE("IVF Build with Residual", "[ft][build][ivf]", TestIVFBuildWithResidual)

static void
TestIVFBuild(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    std::vector<int32_t> search_threads_counts{1, 3};
    constexpr static const char* search_param_tmp2 = R"(
        {{
            "ivf": {{
                "scan_buckets_count": {},
                "factor": 4.0,
                "first_order_scan_ratio": 1.0,
                "parallelism": {}
            }}
        }})";
    ForEachIVFCase(
        resource, resource->test_cases, [&](const IVFDenseBuildInput& input, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                auto index = input.Create(/*residual=*/false, /*build_threads=*/3);
                auto dataset = input.MakeDataset();
                IVFTestIndex::TestBuildIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    for (auto search_thread_count : search_threads_counts) {
                        auto search_param = fmt::format(
                            search_param_tmp2, input.ScanBuckets(200), search_thread_count);
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Build", "[ft][build][ivf]", TestIVFBuild)

static void
TestIVFBuildWithLargeK(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.75},
    };
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : tmp_test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    const IVFDenseBuildInput input{metric_type,
                                                   dim,
                                                   train_type,
                                                   base_quantization_str,
                                                   /*base_count=*/3000,
                                                   /*bucket_count=*/1000};
                    auto search_param = fmt::format(fixtures::ivf_search_param_tmp, 400);
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));

                    const BlockSizeLimitGuard block_size(size);
                    auto index = input.Create();
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build With Large K", "[ft][build][ivf]", TestIVFBuildWithLargeK)

static void
TestIVFBuildMultiBucketsPerData(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, resource->base_count};
                    auto search_param =
                        fmt::format(fixtures::ivf_search_param_tmp, input.ScanBuckets(200));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    auto index = input.Create(
                        /*residual=*/false, /*build_threads=*/1, /*buckets_per_data=*/2);
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build Multi Buckets Per Data",
                  "[ft][build][ivf]",
                  TestIVFBuildMultiBucketsPerData)

namespace fixtures {

TEST_CASE("IVF builds and searches dense configurations", "[ft][ivf][pr][build_search]") {
    const uint64_t dim = GENERATE(32, 64);
    fixtures::TestBuildAndSearch(
        {IVFTestIndex::name,
         IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", 8),
         R"({"ivf":{"scan_buckets_count":8}})",
         dim,
         320,
         "l2",
         0.99F});
}

}  // namespace fixtures
