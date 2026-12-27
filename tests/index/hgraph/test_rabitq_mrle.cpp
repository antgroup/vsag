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

#include <fmt/format.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "index/hgraph/rabitq_test_fixture.h"

namespace {
std::string
MrleSplitBuildParameters(const std::string& metric, int64_t input_dim, int64_t projected_dim) {
    auto params = vsag::JsonType::Parse(fixtures::HGraphRaBitQSplitTestIndex::GenerateBuildParam(
        metric, input_dim, "memory_io", ""));
    params["index_param"]["base_quantization_type"].SetString("tq");
    params["index_param"]["tq_chain"].SetString("mrle, rabitq");
    params["index_param"]["mrle_dim"].SetInt(projected_dim);
    return params.Dump();
}
}  // namespace

TEST_CASE("HGraph MRLE RaBitQ Split", "[ft][rabitq_split][hgraph][MRLE]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 600;

    constexpr int64_t projected_dim = 64;
    constexpr auto metric = "l2";
    const auto params = MrleSplitBuildParameters(metric, dim, projected_dim);
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, params, true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);
    REQUIRE_NOTHROW(index->GetStats());
    TestIndex::TestKnnSearch(index, dataset, kSplitSearchParam, 0.05F, true);
}

TEST_CASE("HGraph tunes FP32 to MRLE RaBitQ Split", "[ft][rabitq_split][hgraph][MRLE][tune]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 600;

    constexpr int64_t projected_dim = 64;
    constexpr auto metric = "l2";
    auto source_param = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "fp32",
            "use_reorder": false,
            "max_degree": 32,
            "ef_construction": 200,
            "graph_storage_type": "compressed"
        }}
    }})",
                                    metric,
                                    dim);
    const auto target_param = MrleSplitBuildParameters(metric, dim, projected_dim);

    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, source_param, true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto tune_result = index->Tune(target_param, true);
    REQUIRE(tune_result.has_value());
    REQUIRE(tune_result.value());
    REQUIRE_NOTHROW(index->GetStats());
    TestIndex::TestKnnSearch(index, dataset, kSplitSearchParam, 0.05F, true);

    auto reloaded = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, target_param, true);
    TestIndex::TestSerializeFile(index, reloaded, dataset, kSplitSearchParam, true);
}
