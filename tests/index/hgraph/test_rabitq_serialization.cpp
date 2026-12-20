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

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <memory>
#include <sstream>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "index/hgraph/rabitq_test_fixture.h"
#include "index/index_impl.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "typing.h"

TEST_CASE("HGraph fused RaBitQ remains mutable until explicitly immutable",
          "[ft][rabitq_split][hgraph][fused][immutable][serialize]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 64;
    constexpr int64_t topk = 10;

    constexpr auto metric = "l2";
    const auto param = FusedSplitBuildConfig(metric, dim, 1, 7, 1).Dump();

    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto query = get_one_query(dataset->query_, 0);
    auto get_hgraph = [](const TestIndex::IndexPtr& index) {
        auto index_impl = std::dynamic_pointer_cast<vsag::IndexImpl<vsag::HGraph>>(index);
        REQUIRE(index_impl != nullptr);
        auto hgraph = std::dynamic_pointer_cast<vsag::HGraph>(index_impl->GetInnerIndex());
        REQUIRE(hgraph != nullptr);
        return hgraph;
    };
    auto require_mutable = [&](const TestIndex::IndexPtr& index) {
        REQUIRE_FALSE(get_hgraph(index)->immutable_.load(std::memory_order_acquire));
        REQUIRE(index->GetMemoryUsageDetail().at("neighbors_mutex") > 0);

        auto result = index->KnnSearch(query, topk, kSplitSearchParam);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == topk);
    };
    auto require_explicit_immutable = [&](const TestIndex::IndexPtr& index) {
        REQUIRE(index->SetImmutable().has_value());
        REQUIRE(get_hgraph(index)->immutable_.load(std::memory_order_acquire));
        REQUIRE(index->GetMemoryUsageDetail().at("neighbors_mutex") == 0);
    };

    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    REQUIRE(index->Build(dataset->base_).has_value());
    {
        INFO("original built index");
        require_mutable(index);
    }

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto binary_restored = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    REQUIRE(binary_restored->Deserialize(binary.value()).has_value());
    {
        INFO("binary-set restoration");
        require_mutable(binary_restored);
    }

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto streaming_restored = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    REQUIRE(streaming_restored->DeserializeStreaming(stream).has_value());
    {
        INFO("streaming restoration");
        require_mutable(streaming_restored);
    }

    {
        INFO("original built index");
        require_explicit_immutable(index);
    }
    {
        INFO("binary-set restoration");
        require_explicit_immutable(binary_restored);
    }
    {
        INFO("streaming restoration");
        require_explicit_immutable(streaming_restored);
    }
}

TEST_CASE("HGraph fused RaBitQ split compact round trip",
          "[ft][rabitq_split][hgraph][fused][serialize]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 1024;
    constexpr int64_t topk = 10;
    constexpr uint64_t max_degree = 32;
    const uint32_t filter_bits = GENERATE(1U, 2U, 3U, 4U);
    const uint32_t supplement_bits = 8U - filter_bits;
    INFO(fmt::format("fused split {}+{}", filter_bits, supplement_bits));

    const auto param =
        FusedSplitBuildConfig("l2", dim, filter_bits, supplement_bits, 4, "odescent").Dump();

    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);
    REQUIRE(index->GetNumElements() == base_count);

    const auto* base_ids = dataset->base_->GetIds();
    const int64_t old_label = base_ids[base_count - 1];
    const int64_t new_label =
        *std::max_element(base_ids, base_ids + base_count) + static_cast<int64_t>(base_count) + 1;
    auto update = index->UpdateId(old_label, new_label);
    REQUIRE(update.has_value());
    REQUIRE(update.value());
    REQUIRE_FALSE(index->CheckIdExist(old_label));
    REQUIRE(index->CheckIdExist(new_label));

    const float recall = TestIndex::TestKnnSearch(index, dataset, kSplitSearchParam, 0.5F, true);
    REQUIRE(recall > 0.5F);

    auto query = get_one_query(dataset->query_, 0);
    auto expected = index->KnnSearch(query, topk, kSplitSearchParam);
    REQUIRE(expected.has_value());
    REQUIRE(expected.value()->GetDim() == topk);
    if (filter_bits == 1) {
        const auto stats = expected.value()->GetStatistics({"rabitq_full_count",
                                                            "rabitq_reorder_hint_full_count",
                                                            "rabitq_reorder_fallback_full_count"});
        REQUIRE(stats.size() == 3);
        REQUIRE(std::stoull(stats[0]) > 0);
        REQUIRE(std::stoull(stats[1]) == 0);
        // Legacy 1+7 traversal uses an approximate 4-bit query projection, so exact rerank must
        // recompute the full distance instead of treating that estimate as an exact hint.
        REQUIRE(std::stoull(stats[2]) > 0);
    }
    const std::vector<int64_t> expected_ids(expected.value()->GetIds(),
                                            expected.value()->GetIds() + topk);
    const std::vector<float> expected_distances(expected.value()->GetDistances(),
                                                expected.value()->GetDistances() + topk);

    auto require_same_result = [&](const TestIndex::IndexPtr& restored) {
        REQUIRE(restored->GetNumElements() == base_count);
        REQUIRE_FALSE(restored->CheckIdExist(old_label));
        REQUIRE(restored->CheckIdExist(new_label));
        auto actual = restored->KnnSearch(query, topk, kSplitSearchParam);
        REQUIRE(actual.has_value());
        REQUIRE(actual.value()->GetDim() == topk);
        for (int64_t i = 0; i < topk; ++i) {
            REQUIRE(actual.value()->GetIds()[i] == expected_ids[static_cast<uint64_t>(i)]);
            REQUIRE(std::abs(actual.value()->GetDistances()[i] -
                             expected_distances[static_cast<uint64_t>(i)]) <= 2e-6F);
        }
    };

    auto ordinary_result = index->Serialize();
    REQUIRE(ordinary_result.has_value());
    uint64_t ordinary_size = 0;
    for (const auto& key : ordinary_result.value().GetKeys()) {
        ordinary_size += ordinary_result.value().Get(key).size;
    }
    auto ordinary_restored = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    REQUIRE(ordinary_restored->Deserialize(ordinary_result.value()).has_value());
    require_same_result(ordinary_restored);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();
    const auto base_codes =
        vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::BASE_CODES);
    const auto bottom_graph =
        vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::BOTTOM_GRAPH);

    // Fused BASE_CODES contains only the codec model. A second per-node split-code copy would
    // require at least dim * (x + y) / 8 bytes per vector and violate this bound.
    const uint64_t duplicated_split_bytes = base_count * static_cast<uint64_t>(dim);
    REQUIRE(base_codes.payload_size < duplicated_split_bytes);

    // For dim=128 and M=32, a fused node record is at most 384 bytes: links, metadata, one
    // byte/dimension of split codes, and cache-line padding. Allow 64 KiB for graph headers and
    // the shared codec model, but no second count-scaled code array.
    constexpr uint64_t fused_record_upper_bound =
        max_degree * sizeof(vsag::InnerIdType) + static_cast<uint64_t>(dim) + 2 * 64;
    constexpr uint64_t model_and_header_allowance = 64 * 1024;
    constexpr uint64_t container_allowance = 256 * 1024;
    REQUIRE(bottom_graph.payload_size <=
            base_count * fused_record_upper_bound + model_and_header_allowance);
    REQUIRE(ordinary_size <= base_count * fused_record_upper_bound + container_allowance);
    REQUIRE(bytes.size() <= base_count * fused_record_upper_bound + container_allowance);

    auto streaming_restored = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    std::stringstream deserialize_stream(bytes);
    REQUIRE(streaming_restored->DeserializeStreaming(deserialize_stream).has_value());
    require_same_result(streaming_restored);
}
