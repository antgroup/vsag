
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
TestIVFExportModel(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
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
                    auto index = input.Create();
                    auto index2 = input.Create();
                    auto dataset = input.MakeDataset();

                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    IVFTestIndex::TestExportModel(index, index2, dataset, search_param);
                }
            }
        }
    }
}

TEST_CASE("(PR) IVF Export Model", "[ft][export][ivf][pr]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(true, __FILE__);
    TestIVFExportModel(resource);
}

TEST_CASE("(Daily) IVF IVF Export Model", "[ft][export][ivf][daily]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(false, __FILE__);
    TestIVFExportModel(resource);
}

static void
TestIVFSerialize(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    auto adjust_serialize_recall =
        [](float recall, const std::string& train_type, const std::string&, int64_t) {
            if (train_type == "kmeans") {
                recall *= 0.8F;
            }
            return recall;
        };
    ForEachIVFCase(
        resource,
        resource->test_cases,
        adjust_serialize_recall,
        [&](const IVFDenseBuildInput& input, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const auto search_param =
                    fmt::format(fixtures::ivf_search_param_tmp, input.ScanBuckets(200));
                auto index = input.Create();

                if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_FILE) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_FILE)) {
                        auto index2 = input.Create();
                        IVFTestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_BINARY_SET) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_BINARY_SET)) {
                        auto index2 = input.Create();
                        IVFTestIndex::TestSerializeBinarySet(
                            index, index2, dataset, search_param, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_FILE) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_READER_SET)) {
                        auto index2 = input.Create();
                        IVFTestIndex::TestSerializeReaderSet(
                            index, index2, dataset, search_param, IVFTestIndex::name, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_WRITE_FUNC)) {
                        auto index2 = input.Create();
                        IVFTestIndex::TestSerializeWriteFunc(
                            index, index2, dataset, search_param, true);
                    }
                    {
                        auto index2 = input.Create();
                        std::stringstream stream;
                        REQUIRE(index->SerializeStreaming(stream).has_value());
                        const auto bytes = stream.str();

                        std::stringstream deserialize_stream(bytes);
                        REQUIRE(index2->DeserializeStreaming(deserialize_stream).has_value());
                        IVFTestIndex::TestGeneral(index2, dataset, search_param, recall);

                        std::stringstream load_stream(bytes);
                        auto loaded = vsag::Index::Load(load_stream, "{}");
                        REQUIRE(loaded.has_value());
                        IVFTestIndex::TestGeneral(loaded.value(), dataset, search_param, recall);
                    }
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Serialize File", "[ft][serialize][ivf]", TestIVFSerialize)

static void
TestIVFClone(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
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
                    auto index = input.Create();

                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    IVFTestIndex::TestClone(index, dataset, search_param);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Clone", "[ft][clone][ivf]", TestIVFClone)
