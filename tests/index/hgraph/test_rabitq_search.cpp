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
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "index/hgraph/rabitq_test_fixture.h"

namespace {

std::string
FusedSplitSearchParameters(uint32_t ef_search, bool enable_reorder, uint32_t parallelism) {
    return fmt::format(R"({{"hgraph":{{"ef_search":{},"rabitq_one_bit_search":true,
                                      "enable_reorder":{},"parallelism":{}}}}})",
                       ef_search,
                       enable_reorder,
                       parallelism);
}

}  // namespace

TEST_CASE("HGraph RaBitQ reorder work uses the rerank statistics phase",
          "[ft][rabitq_split][hgraph][statistics]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 200;

    constexpr auto metric = "l2";
    auto param = HGraphRaBitQSplitTestIndex::GenerateBuildParam(metric, dim, "memory_io", "");
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    constexpr int64_t query_row = 0;
    constexpr int64_t topk = 10;
    auto query = get_one_query(dataset->query_, query_row);
    auto result = index->KnnSearch(query, topk, kSplitSearchParam);
    REQUIRE(result.has_value());
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    const auto lower_bound_probes = statistics["reorder_lower_bound_probe_count"].GetUint64();
    const auto reorder_distances = statistics["reorder_distance_count"].GetUint64();
    const auto rerank = statistics["distance_evaluations_by_phase"]["rerank"].GetUint64();

    // Direct fused traversal can supply lower-bound hints for every candidate, so a search may
    // legitimately need no additional lower-bound probes. It must still perform rerank work, and
    // every distance evaluated by either reorder path must be attributed to the rerank phase.
    CAPTURE(lower_bound_probes, reorder_distances, rerank);
    REQUIRE(lower_bound_probes + reorder_distances > 0);
    REQUIRE(rerank == lower_bound_probes + reorder_distances);
}

TEST_CASE("HGraph fused RaBitQ split honors disabled reorder",
          "[ft][rabitq_split][hgraph][fused][search][optimized_build]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 128;
    constexpr int64_t topk = 10;
    const uint32_t filter_bits = GENERATE(1U, 2U, 3U, 4U);
    const bool support_duplicate = GENERATE(false, true);
    const bool store_raw_vector = GENERATE(false, true);

    auto param_json = FusedSplitBuildConfig("l2", dim, filter_bits, 8U - filter_bits, 4);
    param_json["index_param"]["store_raw_vector"].SetBool(store_raw_vector);
    param_json["index_param"]["support_duplicate"].SetBool(support_duplicate);

    auto source = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param_json.Dump(), true);
    auto build_result = index->Build(source->base_);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    auto query = get_one_query(source->query_, 0);

    for (const uint32_t ef_search : {20U, 80U}) {
        for (const uint32_t parallelism : {1U, 2U}) {
            CAPTURE(filter_bits, support_duplicate, store_raw_vector, ef_search, parallelism);
            const auto search_param = FusedSplitSearchParameters(ef_search, false, parallelism);
            auto result = index->KnnSearch(query, topk, search_param);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == topk);
            for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
                REQUIRE(std::isfinite(result.value()->GetDistances()[i]));
                REQUIRE(result.value()->GetDistances()[i] < std::numeric_limits<float>::max());
            }
            const auto stats = result.value()->GetStatistics({"rabitq_filter_count",
                                                              "rabitq_full_count",
                                                              "rabitq_filter_fallback_full_count",
                                                              "rabitq_reorder_hint_full_count",
                                                              "rabitq_reorder_fallback_full_count",
                                                              "reorder_distance_count"});
            REQUIRE(stats.size() == 6);
            REQUIRE(std::stoull(stats[0]) > 0);
            REQUIRE(std::stoull(stats[1]) == 0);
            REQUIRE(std::stoull(stats[2]) == 0);
            REQUIRE(std::stoull(stats[3]) == 0);
            REQUIRE(std::stoull(stats[4]) == 0);
            REQUIRE(std::stoull(stats[5]) == 0);
        }
    }
}

TEST_CASE("HGraph fused RaBitQ split reuses full distances across deferred finalize",
          "[ft][rabitq_split][hgraph][fused][search][full_hint]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 512;
    constexpr int64_t topk = 10;
    constexpr uint64_t query_count = 8;
    const uint32_t filter_bits = GENERATE(1U, 3U);
    const std::string metric_type = GENERATE("l2", "ip");
    const uint32_t supplement_bits = filter_bits == 1U ? 3U : 5U;

    auto param_json = FusedSplitBuildConfig(metric_type, dim, filter_bits, supplement_bits, 1);
    param_json["index_param"]["support_duplicate"].SetBool(false);

    auto source =
        HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric_type);
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param_json.Dump(), true);
    auto build_result = index->Build(source->base_);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());

    for (const uint32_t ef_search : {20U, 40U, 80U}) {
        uint64_t full_count = 0;
        uint64_t hint_full_count = 0;
        uint64_t fallback_full_count = 0;
        uint64_t reorder_distance_count = 0;
        for (uint64_t query_index = 0; query_index < query_count; ++query_index) {
            CAPTURE(filter_bits, supplement_bits, metric_type, ef_search, query_index);
            const auto search_param = FusedSplitSearchParameters(ef_search, true, 1);
            auto query = get_one_query(source->query_, query_index);
            auto result = index->KnnSearch(query, topk, search_param);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == topk);
            const auto stats = result.value()->GetStatistics({"rabitq_full_count",
                                                              "rabitq_reorder_hint_full_count",
                                                              "rabitq_reorder_fallback_full_count",
                                                              "reorder_distance_count"});
            REQUIRE(stats.size() == 4);
            full_count += std::stoull(stats[0]);
            hint_full_count += std::stoull(stats[1]);
            fallback_full_count += std::stoull(stats[2]);
            reorder_distance_count += std::stoull(stats[3]);
        }

        REQUIRE(full_count > 0);
        REQUIRE(hint_full_count + fallback_full_count == full_count);
        if (filter_bits == 1U) {
            REQUIRE(hint_full_count == 0);
            REQUIRE(fallback_full_count == full_count);
        } else {
            REQUIRE(hint_full_count == full_count);
            REQUIRE(fallback_full_count == 0);
        }
        if (ef_search <= 40U) {
            REQUIRE(reorder_distance_count < full_count);
        } else {
            REQUIRE(reorder_distance_count == 0);
        }
    }
}

TEST_CASE("HGraph fused RaBitQ split keeps zero-residual nodes without reorder",
          "[ft][rabitq_split][hgraph][fused][fused_zero_residual]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 64;
    constexpr int64_t topk = 10;
    const uint32_t filter_bits = GENERATE(1U, 2U, 3U, 4U);

    auto param_json = FusedSplitBuildConfig("l2", dim, filter_bits, 3U, 1);
    param_json["index_param"]["support_duplicate"].SetBool(false);

    std::vector<float> vectors(base_count * static_cast<uint64_t>(dim));
    for (int64_t d = 0; d < dim; ++d) {
        const float value = static_cast<float>((d % 17) - 8) * 0.125F;
        for (uint64_t row = 0; row < base_count; ++row) {
            vectors[row * static_cast<uint64_t>(dim) + static_cast<uint64_t>(d)] = value;
        }
    }
    std::vector<int64_t> labels(base_count);
    std::iota(labels.begin(), labels.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(labels.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);

    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param_json.Dump(), true);
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());

    const auto search_param = FusedSplitSearchParameters(20, false, 1);
    auto result = index->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(std::isfinite(result.value()->GetDistances()[i]));
        REQUIRE(result.value()->GetDistances()[i] < std::numeric_limits<float>::max());
    }
    const auto stats = result.value()->GetStatistics({"rabitq_filter_count",
                                                      "rabitq_full_count",
                                                      "rabitq_filter_fallback_full_count",
                                                      "reorder_distance_count"});
    REQUIRE(stats.size() == 4);
    REQUIRE(std::stoull(stats[0]) > 0);
    REQUIRE(std::stoull(stats[1]) == 0);
    REQUIRE(std::stoull(stats[2]) == 0);
    REQUIRE(std::stoull(stats[3]) == 0);
}
