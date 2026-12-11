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

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "index/hgraph/rabitq_test_fixture.h"

TEST_CASE("HGraph RaBitQ Split ODescent optimized build", "[ft][rabitq_split][hgraph][odescent]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 600;
    const std::string metric = GENERATE("l2", "ip", "cosine");
    CAPTURE(metric);

    auto param = HGraphRaBitQSplitTestIndex::GenerateBuildParam(
        metric, dim, "block_memory_io", "", 3, 5, true);
    auto param_json = vsag::JsonType::Parse(param);
    param_json["index_param"]["graph_type"].SetString("odescent");
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param_json.Dump(), true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);

    TestIndex::TestBuildIndex(index, dataset, true);
    REQUIRE_NOTHROW(index->GetStats());
    TestIndex::TestKnnSearch(index, dataset, kSplitSearchParam, 0.1F, true);
}

TEST_CASE("HGraph PiPNN publishes fused RaBitQ codes during batch build",
          "[ft][rabitq_split][hgraph][fused][pipnn]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 64;

    constexpr auto metric = "l2";
    const auto param = FusedSplitBuildConfig(metric, dim, 3, 5, 4, "pipnn").Dump();

    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    REQUIRE(index->Build(dataset->base_).has_value());

    const auto* vectors = dataset->base_->GetFloat32Vectors();
    const auto* labels = dataset->base_->GetIds();
    const auto self_distance = index->CalcDistanceById(vectors, labels[0]);
    const auto other_distance = index->CalcDistanceById(vectors, labels[1]);
    REQUIRE(self_distance.has_value());
    REQUIRE(other_distance.has_value());
    REQUIRE(self_distance.value() < other_distance.value());

    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(vectors)->Owner(false);
    const auto result = index->KnnSearch(
        query,
        1,
        R"({"hgraph":{"ef_search":32,"rabitq_one_bit_search":true,"enable_reorder":false}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == labels[0]);
}

TEST_CASE("HGraph fused RaBitQ rejects ExportModel",
          "[ft][rabitq_split][hgraph][fused][export_model]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 64;
    const std::string graph_type = GENERATE("odescent", "nsw");
    CAPTURE(graph_type);

    constexpr auto metric = "l2";
    const auto param = FusedSplitBuildConfig(metric, dim, 1, 7, 1, graph_type).Dump();

    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto source = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto source_build = source->Build(dataset->base_);
    REQUIRE(source_build.has_value());

    auto model_result = source->ExportModel();
    REQUIRE_FALSE(model_result.has_value());
    REQUIRE(model_result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
}
