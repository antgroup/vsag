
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

#include <optional>

#include "ivf_case_matrix.h"

static void
TestIVFRandomAllocator(const fixtures::IVFResourcePtr& resource) {
    constexpr uint32_t allocator_seed = 1544291908U;
    constexpr int bucket_count = 1;
    constexpr uint64_t block_size_bytes = 2ULL * 1024 * 1024;
    fixtures::RandomAllocator allocator(allocator_seed);
    CAPTURE(allocator_seed);
    for (const auto& metric : resource->metric_types) {
        for (const auto dim : resource->dims) {
            // Keep one attempt per original matrix lane; this case uses the default trainer.
            for (const auto& training_lane : resource->train_types) {
                for (const auto& [quantizer, recall] : resource->test_cases) {
                    CAPTURE(metric, dim, training_lane, quantizer);
                    const fixtures::BlockSizeLimitGuard block_size(block_size_bytes);
                    const auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
                        metric, dim, quantizer, bucket_count);
                    auto created = vsag::Factory::CreateIndex(
                        fixtures::IVFTestIndex::name, params, &allocator);
                    if (not created.has_value()) {
                        REQUIRE(created.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                        continue;
                    }
                    const auto& index = created.value();
                    const auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric);
                    const auto& base = dataset->base_;
                    const auto rows = [&](int64_t first, int64_t count) {
                        return vsag::Dataset::Make()
                            ->Dim(dim)
                            ->NumElements(count)
                            ->Ids(base->GetIds() + first)
                            ->Paths(base->GetPaths() + first)
                            ->Float32Vectors(base->GetFloat32Vectors() + first * dim)
                            ->Owner(false);
                    };
                    const auto count = base->GetNumElements();
                    const auto halfway = count / 2;
                    const auto built = index->Build(rows(0, halfway));
                    if (not built.has_value()) {
                        REQUIRE(built.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                        continue;
                    }
                    REQUIRE(index->GetNumElements() == halfway);
                    for (int64_t row = halfway; row < count; ++row) {
                        const auto added = index->Add(rows(row, 1));
                        if (not added.has_value()) {
                            REQUIRE(added.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                            break;
                        }
                        REQUIRE(added.value().empty());
                        REQUIRE(index->GetNumElements() == row + 1);
                    }
                }
            }
        }
    }

    // The seeded fault run may never reach Add. Exercise it with a recording
    // allocator that does not inject failures, independently of that sequence.
    constexpr int64_t dim = 16;
    constexpr int64_t count = 64;
    constexpr int64_t halfway = count / 2;
    constexpr auto metric = "l2";
    const fixtures::BlockSizeLimitGuard block_size(block_size_bytes);
    fixtures::MemoryRecordAllocator recording;
    const auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, count, metric);
    const auto& base = dataset->base_;
    const auto rows = [&](int64_t first, int64_t size) {
        return vsag::Dataset::Make()
            ->Dim(dim)
            ->NumElements(size)
            ->Ids(base->GetIds() + first)
            ->Paths(base->GetPaths() + first)
            ->Float32Vectors(base->GetFloat32Vectors() + first * dim)
            ->Owner(false);
    };
    {
        const auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
            metric, dim, "fp32", bucket_count);
        auto control = vsag::Factory::CreateIndex(fixtures::IVFTestIndex::name, params, &recording);
        REQUIRE(control.has_value());
        REQUIRE(control.value()->Build(rows(0, halfway)).has_value());
        REQUIRE(control.value()->GetNumElements() == halfway);
        const auto added = control.value()->Add(rows(halfway, count - halfway));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        REQUIRE(control.value()->GetNumElements() == count);
        REQUIRE(control.value()->CheckIdExist(base->GetIds()[count - 1]));
        REQUIRE(recording.GetCurrentMemory() > 0);
    }
    REQUIRE(recording.GetCurrentMemory() == 0);
}

IVF_PR_DAILY_CASE("IVF Build & ContinueAdd Test With Random Allocator",
                  "[ft][build][concurrent][ivf]",
                  TestIVFRandomAllocator)

static void
TestIVFEstimateMemoryAndGetMemoryUsage(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    constexpr uint64_t estimate_count = 1000;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, estimate_count};
                    const auto param = input.BuildParameters();
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestEstimateMemory(IVFTestIndex::name, param, dataset);
                    IVFTestIndex::TestGetMemoryUsage(IVFTestIndex::name, param, dataset);
                }
            }
        }
    }
}

TEST_CASE("(PR) IVF Estimate Memory And Get Memory Usage", "[ft][memory][ivf][pr]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(true, __FILE__);
    TestIVFEstimateMemoryAndGetMemoryUsage(resource);
}

TEST_CASE("(Daily) IVF Estimate Memory", "[ft][memory][ivf][daily]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(false, __FILE__);
    TestIVFEstimateMemoryAndGetMemoryUsage(resource);
}
