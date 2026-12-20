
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
RequireRangeSearchDisableReorderChangesResult(const fixtures::TestIndex::IndexPtr& index,
                                              const fixtures::TestDatasetPtr& dataset,
                                              const std::string& search_param_with_reorder,
                                              const std::string& search_param_without_reorder,
                                              int64_t limited_size = 10) {
    const auto queries = dataset->query_;
    const auto query_count = queries->GetNumElements();
    const auto dim = queries->GetDim();
    bool found_difference = false;
    for (int64_t i = 0; i < query_count; ++i) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(queries->GetFloat32Vectors() + i * dim)
            ->Owner(false);
        auto with_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_with_reorder, limited_size);
        auto without_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_without_reorder, limited_size);
        REQUIRE(with_reorder.has_value());
        REQUIRE(without_reorder.has_value());
        if (with_reorder.value()->GetDim() != without_reorder.value()->GetDim()) {
            found_difference = true;
            break;
        }
        const auto result_dim = with_reorder.value()->GetDim();
        for (int64_t j = 0; j < result_dim; ++j) {
            if (with_reorder.value()->GetIds()[j] != without_reorder.value()->GetIds()[j] ||
                std::abs(with_reorder.value()->GetDistances()[j] -
                         without_reorder.value()->GetDistances()[j]) > 1e-6F) {
                found_difference = true;
                break;
            }
        }
        if (found_difference) {
            break;
        }
    }
    REQUIRE(found_difference);
}

static void
TestIVFCalcDistanceByIdMissingId(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    const auto base_count = resource->base_count;
    ForEachIVFCase(
        resource, resource->test_cases, [base_count](IVFDenseBuildInput input, float recall) {
            input.base_count = base_count;
            input.bucket_count = 210;
            auto index = input.Create();
            auto dataset = input.MakeDataset();
            TestIndex::TestBuildIndex(index, dataset, true);

            auto query = get_one_query(dataset->query_, 0);
            const auto missing_id = fixtures::get_missing_id(dataset->base_);
            auto distance = index->CalcDistanceById(query->GetFloat32Vectors(), missing_id);

            REQUIRE_FALSE(distance.has_value());
            REQUIRE(distance.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        });
}
IVF_PR_DAILY_CASE("IVF CalcDistanceById missing id fails",
                  "[ft][distance][ivf]",
                  TestIVFCalcDistanceByIdMissingId)

static void
TestIVFSearchOvertime(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    constexpr static const char* search_param_tmp2 = R"(
        {{
            "ivf": {{
                "scan_buckets_count": {},
                "factor": 4.0,
                "first_order_scan_ratio": 1.0,
                "parallelism": {},
                "timeout_ms": 20.0
            }}
        }})";
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, resource->base_count};
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    auto search_thread_count = GENERATE(1, 3);
                    auto search_param =
                        fmt::format(search_param_tmp2, input.ScanBuckets(200), search_thread_count);
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    auto index = input.Create(/*residual=*/false, /*build_threads=*/3);
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    IVFTestIndex::TestSearchOvertime(index, dataset, search_param);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Search Overtime", "[ft][search][ivf]", TestIVFSearchOvertime)

static void
TestIVFSearchDisableReorder(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    constexpr static const char* search_param_tmp_disable_reorder = R"(
        {{
            "ivf": {{
                "scan_buckets_count": {},
                "factor": 4.0,
                "enable_reorder": {}
            }}
        }})";
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                const std::string base_quantization_str = "sq4_uniform,fp32";
                float recall_with_reorder = 0.89F;
                float recall_without_reorder = 0.55F;
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                if (train_type == "kmeans") {
                    recall_with_reorder *= 0.8F;
                    recall_without_reorder *= 0.8F;
                }
                INFO(
                    fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                "train_type: {}, recall_with_reorder: {}, "
                                "recall_without_reorder: {}",
                                metric_type,
                                dim,
                                base_quantization_str,
                                train_type,
                                recall_with_reorder,
                                recall_without_reorder));
                const BlockSizeLimitGuard block_size(size);
                auto index = input.Create(/*residual=*/false, /*build_threads=*/3);
                auto dataset = input.MakeDataset();
                IVFTestIndex::TestBuildIndex(index, dataset, true);
                auto search_param_with_reorder =
                    fmt::format(search_param_tmp_disable_reorder, input.ScanBuckets(200), true);
                auto search_param_without_reorder =
                    fmt::format(search_param_tmp_disable_reorder, input.ScanBuckets(200), false);
                auto recall_result_with_reorder = TestIndex::TestKnnSearch(
                    index, dataset, search_param_with_reorder, recall_with_reorder, true);
                auto recall_result_without_reorder = TestIndex::TestKnnSearch(
                    index, dataset, search_param_without_reorder, recall_without_reorder, true);
                REQUIRE(recall_result_with_reorder > recall_result_without_reorder);
                RequireRangeSearchDisableReorderChangesResult(
                    index, dataset, search_param_with_reorder, search_param_without_reorder);
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Search Disable Reorder", "[ft][search][ivf]", TestIVFSearchDisableReorder)

static void
TestIVFWithAttr(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    constexpr bool use_attribute_filter = true;
    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.75},
    };
    auto thread_count = GENERATE(1, 3);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : tmp_test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, resource->base_count};
                    const auto search_param =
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
                    const auto param =
                        IVFTestIndex::GenerateIVFBuildParametersString(input.metric,
                                                                       input.dim,
                                                                       input.quantizer,
                                                                       input.bucket_count,
                                                                       input.training,
                                                                       /*use_residual=*/false,
                                                                       /*buckets_per_data=*/1,
                                                                       use_attribute_filter,
                                                                       thread_count);
                    auto index1 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = input.MakeDataset();
                    if (not index1->CheckFeature(vsag::SUPPORT_BUILD)) {
                        continue;
                    }
                    auto build_result = index1->Build(dataset->base_);
                    REQUIRE(build_result.has_value());
                    IVFTestIndex::TestWithAttr(index1, dataset, search_param, false);
                    TestIndex::TestGetDataById(index1, dataset);
                    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);

                    REQUIRE_NOTHROW(test_serializion_file(*index1, *index, "serialize"));

                    IVFTestIndex::TestWithAttr(index, dataset, search_param);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build With Attribute", "[ft][filter_search][ivf][build]", TestIVFWithAttr)
