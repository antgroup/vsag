// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "flatten_reorder.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "datacell/flatten_datacell_parameter.h"
#include "datacell/graph_datacell_parameter.h"
#include "datacell/hgraph_rabitq_fused_datacell.h"
#include "datacell/rabitq_split_datacell.h"
#include "impl/filter/iterator_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/reasoning/reasoning_context.h"
#include "index_common_param.h"
#include "io/memory_io/memory_io_parameter.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "query_context.h"
#include "unittest.h"
#include "vsag/engine.h"

namespace vsag {

TEST_CASE("FlattenReorder filters non-finite exact distances before top-k",
          "[ut][reorder][threshold][nonfinite]") {
    auto allocator = Engine::CreateDefaultAllocator();
    auto flatten_param = std::make_shared<FlattenDataCellParameter>();
    flatten_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flatten_param->io_parameter = std::make_shared<MemoryIOParameter>();

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.dim_ = 1;
    auto flatten = FlattenInterface::MakeInstance(flatten_param, common_param);

    float vectors[] = {std::numeric_limits<float>::quiet_NaN(), 1.0F, 0.0F};
    flatten->Train(vectors, 3);
    flatten->BatchInsertVector(vectors, 3);

    auto candidates = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
    candidates->Push(100.0F, 0);
    candidates->Push(1.0F, 1);
    candidates->Push(2.0F, 2);

    float query = 1.0F;
    QueryContext ctx{.alloc = allocator.get()};
    IteratorFilterContext iter_ctx;
    REQUIRE(iter_ctx.init(3, 3, allocator.get()).has_value());
    FlattenReorder reorder(flatten, allocator.get());
    auto result =
        reorder.Reorder(candidates, &query, 1, ctx, &iter_ctx, nullptr, std::optional<float>{0.0F});

    REQUIRE(result->Size() == 1);
    REQUIRE(result->Top().second == 1);
    REQUIRE(result->Top().first == 0.0F);
    REQUIRE_FALSE(iter_ctx.CheckPoint(0));
}

TEST_CASE("FlattenReorder lower-bound candidate paths cover reasoning, threshold, and iterators",
          "[ut][reorder][coverage]") {
    auto allocator = Engine::CreateDefaultAllocator();
    auto flatten_param = std::make_shared<FlattenDataCellParameter>();
    flatten_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flatten_param->io_parameter = std::make_shared<MemoryIOParameter>();

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.dim_ = 1;
    auto flatten = FlattenInterface::MakeInstance(flatten_param, common_param);

    float vectors[] = {0.0F, 1.0F, 2.0F, 100.0F};
    flatten->Train(vectors, 4);
    flatten->BatchInsertVector(vectors, 4);

    FlattenReorder reorder(flatten, allocator.get());
    float query = 0.0F;

    SECTION("empty and non-positive topk edge cases with lower bound vector") {
        QueryContext ctx{.alloc = allocator.get()};
        DistanceRecordVector empty_lb(allocator.get());
        auto empty_res = reorder.Reorder(nullptr, &query, 0, ctx, nullptr, &empty_lb);
        REQUIRE(empty_res->Empty());

        DistanceRecordVector one_lb(allocator.get());
        one_lb.emplace_back(0.5F, 1);
        auto non_pos_topk = reorder.Reorder(nullptr, &query, 0, ctx, nullptr, &one_lb);
        REQUIRE(non_pos_topk->Size() == 1);
        REQUIRE(non_pos_topk->Top().second == 1);
    }

    SECTION("fallback when lower bounds unavailable records reasoning, threshold, and discards") {
        auto candidates = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        candidates->Push(2.0F, 2);
        candidates->Push(1.0F, 1);
        candidates->Push(0.0F, 0);

        DistanceRecordVector lb_cands(allocator.get());
        lb_cands.emplace_back(std::numeric_limits<float>::quiet_NaN(), 3);

        ReasoningContext reasoning_ctx(allocator.get());
        QueryContext ctx{.alloc = allocator.get()};
        ctx.reasoning_ctx = &reasoning_ctx;
        IteratorFilterContext iter_ctx;
        REQUIRE(iter_ctx.init(4, 4, allocator.get()).has_value());

        auto result = reorder.Reorder(
            candidates, &query, 1, ctx, &iter_ctx, &lb_cands, std::optional<float>{5.0F});
        REQUIRE(result->Size() == 1);
        REQUIRE(result->Top().second == 0);
        REQUIRE_FALSE(iter_ctx.CheckPoint(3));
    }

    SECTION("valid lower bounds path records reasoning, threshold, and discards") {
        DistanceRecordVector lb_cands(allocator.get());
        lb_cands.emplace_back(0.1F, 2);
        lb_cands.emplace_back(0.2F, 1);
        lb_cands.emplace_back(0.3F, 0);
        lb_cands.emplace_back(0.4F, 3);

        ReasoningContext reasoning_ctx(allocator.get());
        QueryContext ctx{.alloc = allocator.get()};
        ctx.reasoning_ctx = &reasoning_ctx;
        IteratorFilterContext iter_ctx;
        REQUIRE(iter_ctx.init(4, 4, allocator.get()).has_value());

        auto result = reorder.Reorder(
            nullptr, &query, 1, ctx, &iter_ctx, &lb_cands, std::optional<float>{5.0F});
        REQUIRE(result->Size() == 1);
        REQUIRE(result->Top().second == 0);
        REQUIRE_FALSE(iter_ctx.CheckPoint(3));
    }
}

TEST_CASE("FlattenReorder ReorderFused covers fallback, threshold, reasoning, and iterator drain",
          "[ut][reorder][fused][coverage]") {
    auto allocator = Engine::CreateDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 256;
    constexpr uint32_t cluster_count = 16;
    auto vectors = fixtures::generate_vectors(count, dim, false, 97);

    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 2,
            "use_fht": true
        }
    })");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->Train(vectors.data(), count);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    REQUIRE(split != nullptr);
    split->TrainFusedCodec(vectors.data(), count, cluster_count);
    auto computer = split->FactoryFusedComputer(vectors.data());
    REQUIRE(computer != nullptr);

    constexpr InnerIdType node_count = 6;
    struct EncodedNode {
        std::vector<uint8_t> filter;
        std::vector<uint8_t> supplement;
        uint32_t cluster_id{0};
        float full_distance{0.0F};
    };
    std::vector<EncodedNode> encoded(node_count);
    for (InnerIdType id = 0; id < node_count; ++id) {
        encoded[id].filter.resize(split->OneBitCodeSize());
        encoded[id].supplement.resize(split->SupplementCodeSize());
        REQUIRE(split->EncodeFused(vectors.data() + static_cast<uint64_t>(id) * dim,
                                   encoded[id].filter.data(),
                                   encoded[id].supplement.data(),
                                   &encoded[id].cluster_id));
        REQUIRE(split->ComputeFusedFull(computer,
                                        encoded[id].cluster_id,
                                        encoded[id].filter.data(),
                                        encoded[id].supplement.data(),
                                        &encoded[id].full_distance,
                                        nullptr));
    }

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 4;
    graph_param->init_max_capacity_ = node_count;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
    for (InnerIdType id = 0; id < node_count - 1; ++id) {
        graph->SetNodeCodes(id,
                            id,
                            encoded[id].cluster_id,
                            encoded[id].filter.data(),
                            encoded[id].supplement.data());
    }
    // Node 5 has an invalid cluster_id so both ComputeFusedOneBitWithFilterIP and ComputeFusedFull
    // fail cleanly and trigger fallback paths.
    graph->SetNodeCodes(5, 5, 999999U, encoded[5].filter.data(), encoded[5].supplement.data());

    FlattenReorder reorder(flatten, allocator.get(), graph);

    // Order nodes 0..4 by full_distance so threshold and eviction ordering are deterministic.
    std::vector<InnerIdType> sorted_ids{0, 1, 2, 3, 4};
    std::sort(sorted_ids.begin(), sorted_ids.end(), [&](InnerIdType a, InnerIdType b) {
        return encoded[a].full_distance < encoded[b].full_distance;
    });
    const InnerIdType best_id = sorted_ids[0];
    const InnerIdType mid_id = sorted_ids[1];
    const InnerIdType worse_id = sorted_ids[2];
    const InnerIdType worst_id = sorted_ids[4];
    const float mid_threshold =
        0.5F * (encoded[worse_id].full_distance + encoded[worst_id].full_distance);

    SECTION("null lower-bound candidates cover invalid code, threshold, reasoning, and discard") {
        auto input = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        input->Push(1.0F, 5);
        input->Push(2.0F, mid_id);
        input->Push(3.0F, best_id);
        input->Push(4.0F, worse_id);
        input->Push(5.0F, worst_id);

        ReasoningContext reasoning_ctx(allocator.get());
        SearchStatistics stats;
        QueryContext ctx{.alloc = allocator.get(), .stats = &stats};
        ctx.reasoning_ctx = &reasoning_ctx;
        IteratorFilterContext iter_ctx;
        REQUIRE(iter_ctx.init(node_count, node_count, allocator.get()).has_value());

        auto res = reorder.ReorderFused(
            input, vectors.data(), 1, ctx, &iter_ctx, nullptr, std::optional<float>{mid_threshold});
        REQUIRE(res->Size() == 1);
        REQUIRE(res->Top().second == best_id);
        REQUIRE_FALSE(iter_ctx.CheckPoint(worst_id));
    }

    SECTION("non-null lower-bound candidates cover empty, topk<=0, duplicate merge, and fallback") {
        QueryContext ctx{.alloc = allocator.get()};
        RaBitQCandidateVector empty_cands(allocator.get());
        auto empty_res =
            reorder.ReorderFused(nullptr, vectors.data(), 0, ctx, nullptr, &empty_cands);
        REQUIRE(empty_res->Empty());

        // Duplicate entry merges finite filter_inner_product; invalid node 5 triggers
        // QueryFusedLowerBound fallback and lower_bounds_available == false path.
        RaBitQCandidateVector dup_cands(allocator.get());
        dup_cands.push_back({0.1F,
                             std::numeric_limits<float>::quiet_NaN(),
                             best_id,
                             encoded[best_id].full_distance});
        dup_cands.push_back({0.2F, 1.5F, best_id, std::numeric_limits<float>::quiet_NaN()});
        dup_cands.push_back({std::numeric_limits<float>::quiet_NaN(),
                             std::numeric_limits<float>::quiet_NaN(),
                             mid_id,
                             std::numeric_limits<float>::quiet_NaN()});

        auto unhinted = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        unhinted->Push(1.0F, 5);

        ReasoningContext reasoning_ctx(allocator.get());
        SearchStatistics stats;
        QueryContext fb_ctx{.alloc = allocator.get(), .stats = &stats};
        fb_ctx.reasoning_ctx = &reasoning_ctx;
        auto fb_res =
            reorder.ReorderFused(unhinted, vectors.data(), 0, fb_ctx, nullptr, &dup_cands);
        REQUIRE(fb_res->Size() == 2);
        REQUIRE(stats.rabitq_filter_fallback_full_count.load() == 1);

        // Trigger compute_missing_full_distances early return when missing_count == 0
        // (evaluation_limit == 1 and candidate 0 already has a valid full_distance, while
        // candidate 1 has NaN full_distance and NaN lower_bound).
        RaBitQCandidateVector no_missing_cands(allocator.get());
        no_missing_cands.push_back({std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::quiet_NaN(),
                                    best_id,
                                    encoded[best_id].full_distance});
        no_missing_cands.push_back({std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::quiet_NaN(),
                                    mid_id,
                                    std::numeric_limits<float>::quiet_NaN()});
        QueryContext zero_miss_ctx{.alloc = allocator.get()};
        auto zero_miss_res = reorder.ReorderFused(
            nullptr, vectors.data(), 1, zero_miss_ctx, nullptr, &no_missing_cands, std::nullopt, 1);
        REQUIRE(zero_miss_res->Size() == 1);
    }

    SECTION("iterator drain records reasoning for unscored tail candidates and eviction") {
        RaBitQCandidateVector cands(allocator.get());
        cands.push_back({0.01F, std::numeric_limits<float>::quiet_NaN(), mid_id});
        cands.push_back({0.02F, std::numeric_limits<float>::quiet_NaN(), best_id});
        cands.push_back({0.03F, std::numeric_limits<float>::quiet_NaN(), worse_id});
        cands.push_back({0.04F, std::numeric_limits<float>::quiet_NaN(), worst_id});

        ReasoningContext reasoning_ctx(allocator.get());
        QueryContext ctx{.alloc = allocator.get()};
        ctx.reasoning_ctx = &reasoning_ctx;
        IteratorFilterContext iter_ctx;
        REQUIRE(iter_ctx.init(node_count, node_count, allocator.get()).has_value());

        // max_evaluations=2 scores first 2 candidates (triggering eviction for topk=1), then
        // iterator drain evaluates remaining tail candidates and records reasoning.
        auto res = reorder.ReorderFused(
            nullptr, vectors.data(), 1, ctx, &iter_ctx, &cands, std::nullopt, 2);
        REQUIRE(res->Size() == 1);
        REQUIRE(res->Top().second == best_id);
    }
}

}  // namespace vsag
