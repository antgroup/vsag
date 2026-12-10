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
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "unittest.h"
#include "vsag/dataset.h"
#include "vsag/factory.h"
#include "vsag/filter.h"

namespace {

vsag::DatasetPtr
MakeBuildDataset(std::vector<int64_t>& ids,
                 std::vector<float>& vectors,
                 int64_t count,
                 int64_t dim) {
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    return dataset;
}

}  // namespace

TEST_CASE("HGraph preserves separate SQ8 reranking across reload after build and Tune",
          "[ut][hgraph][sq8_reorder]") {
    const bool tune = GENERATE(false, true);
    constexpr int64_t count = 80;
    constexpr int64_t dim = 64;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 100);
    std::mt19937 engine(735);
    std::uniform_real_distribution<float> sample(-1.0F, 1.0F);
    std::vector<float> rows(count * dim);
    std::generate(rows.begin(), rows.end(), [&]() { return sample(engine); });
    auto data = MakeBuildDataset(ids, rows, count, dim);
    const std::string start = R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{)";
    const std::string graph = R"("graph_type":"nsw","max_degree":12,)";
    const std::string codes =
        R"("base_quantization_type":"rabitq","use_reorder":true,"rabitq_bits_per_dim_base":3,)"
        R"("precise_quantization_type":"sq8")";
    const std::string quantized = start + graph + codes + "}}";
    const auto original = tune ? start + graph + R"("base_quantization_type":"fp32"}})" : quantized;
    auto index = vsag::Factory::CreateIndex("hgraph", original).value();
    REQUIRE(index->Build(data).has_value());
    if (tune) {
        auto result = index->Tune(quantized, true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
    }
    const auto query = MakeBuildDataset(ids, rows, 1, dim);
    const std::string search = R"({"hgraph":{"ef_search":80}})";
    const auto before = index->KnnSearch(query, 10, search).value();
    REQUIRE(before->GetDim() == 10);
    REQUIRE(before->GetIds()[0] == ids.front());
    std::stringstream storage;
    REQUIRE(index->Serialize(storage).has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", quantized).value();
    REQUIRE(restored->Deserialize(storage).has_value());
    const auto after = restored->KnnSearch(query, 10, search).value();
    REQUIRE(after->GetDim() == before->GetDim());
    REQUIRE(std::equal(before->GetIds(), before->GetIds() + 10, after->GetIds()));
    REQUIRE(std::equal(before->GetDistances(), before->GetDistances() + 10, after->GetDistances()));
}

TEST_CASE("HGraph batch build stays searchable without an upper level",
          "[ut][hgraph][build][odescent]") {
    // Upper levels drive the entry point of a batch-built HGraph. The level sampler draws from a
    // fixed-seed engine, but mapping those draws to uniforms is implementation defined: on libc++
    // six points can all fall on level zero. The entry point then stayed INVALID_ENTRY_POINT, so
    // Build succeeded while every search returned an empty result set.
    constexpr int64_t dim = 2;
    constexpr int64_t total = 6;
    constexpr const char* params = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 2,
            "index_param": {
                "base_quantization_type": "fp32",
                "graph_type": "odescent",
                "max_degree": 6,
                "alpha": 1.2,
                "graph_iter_turn": 6,
                "neighbor_sample_rate": 0.3
            }
        })";
    std::vector<int64_t> ids{10, 20, 30, 40, 50, 60};
    std::vector<float> vectors{0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6};

    auto index = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(index.has_value());
    auto built = index.value()->Build(MakeBuildDataset(ids, vectors, total, dim));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    REQUIRE(index.value()->GetNumElements() == total);

    // 1.0 can skip neighbors probabilistically; this regression needs all six results.
    auto result =
        index.value()->KnnSearch(MakeBuildDataset(ids, vectors, 1, dim),
                                 total,
                                 R"({"hgraph":{"ef_search":100,"skip_ratio":0,"use_mci":false}})",
                                 vsag::FilterPtr{});
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == total);
    for (int64_t i = 0; i < total; ++i) {
        REQUIRE(result.value()->GetIds()[i] == ids[i]);
    }
}
