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

#include "hgraph_rabitq_searcher.h"

#include <algorithm>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <sstream>
#include <thread>
#include <vector>

#include "attr/argparse.h"
#include "attr/executor/executor.h"
#include "datacell/attribute_inverted_interface.h"
#include "datacell/flatten_datacell.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/ginger_pca_codec.h"
#include "datacell/hgraph_rabitq_fused_datacell.h"
#include "datacell/rabitq_split_datacell.h"
#include "datacell/sparse_graph_datacell_parameter.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/filter/white_list_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/reorder/flatten_reorder.h"
#include "index_common_param.h"
#include "io/memory_io/memory_io_parameter.h"
#include "quantization/quantizer_parameter.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"
#include "utils/lock_strategy.h"
#include "utils/timer.h"

namespace vsag {

TEST_CASE("HGraph RaBitQ route honors one-bit search switch", "[ut][HGraphRaBitQSearcher][route]") {
    const auto filter_bits = GENERATE(2, 3, 4);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 64;
    constexpr uint32_t cluster_count = 16;
    auto vectors = fixtures::generate_vectors(count, dim, false, 73);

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
    param_json["quantization_params"]["rabitq_bits_per_dim_filter"].SetUint64(filter_bits);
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

    struct EncodedNode {
        std::vector<uint8_t> filter;
        std::vector<uint8_t> supplement;
        uint32_t cluster_id{0};
        float full_distance{0.0F};
    };
    std::vector<EncodedNode> encoded;
    encoded.reserve(count);
    for (InnerIdType id = 0; id < count; ++id) {
        EncodedNode node;
        node.filter.resize(split->OneBitCodeSize());
        node.supplement.resize(split->SupplementCodeSize());
        REQUIRE(split->EncodeFused(vectors.data() + static_cast<uint64_t>(id) * dim,
                                   node.filter.data(),
                                   node.supplement.data(),
                                   &node.cluster_id));
        REQUIRE(split->ComputeFusedFull(computer,
                                        node.cluster_id,
                                        node.filter.data(),
                                        node.supplement.data(),
                                        &node.full_distance,
                                        nullptr));
        encoded.push_back(std::move(node));
    }
    const auto [best, worst] =
        std::minmax_element(encoded.begin(), encoded.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.full_distance < rhs.full_distance;
        });
    REQUIRE(best != encoded.end());
    REQUIRE(worst != encoded.end());
    REQUIRE(worst->full_distance > best->full_distance + 1e-4F);

    EncodedNode coarse_best_full_worst = *worst;
    EncodedNode coarse_worst_full_best = *best;
    RaBitQFusedTraversalQuery traversal_query;
    REQUIRE(split->GetFusedTraversalQuery(computer, &traversal_query));
    const auto set_coarse_score = [&](EncodedNode& node, float score) {
        const float filter_add = score - traversal_query.cluster_g_add[node.cluster_id];
        constexpr float filter_rescale = 0.0F;
        constexpr float filter_error = 0.0F;
        auto* metadata = node.filter.data() + traversal_query.one_bit_metadata_offset;
        std::memcpy(metadata, &filter_add, sizeof(filter_add));
        std::memcpy(metadata + sizeof(float), &filter_rescale, sizeof(filter_rescale));
        std::memcpy(metadata + 2U * sizeof(float), &filter_error, sizeof(filter_error));
    };
    set_coarse_score(coarse_best_full_worst, -1000.0F);
    set_coarse_score(coarse_worst_full_best, 1000.0F);

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 4;
    graph_param->init_max_capacity_ = 2;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
    graph->SetNodeCodes(0,
                        0,
                        coarse_best_full_worst.cluster_id,
                        coarse_best_full_worst.filter.data(),
                        coarse_best_full_worst.supplement.data());
    graph->SetNodeCodes(1,
                        1,
                        coarse_worst_full_best.cluster_id,
                        coarse_worst_full_best.filter.data(),
                        coarse_worst_full_best.supplement.data());
    Vector<InnerIdType> neighbor({1}, allocator.get());
    Vector<InnerIdType> no_neighbors(allocator.get());
    graph->InsertNeighborsById(0, neighbor);
    graph->InsertNeighborsById(1, no_neighbors);

    HGraphRaBitQSearcher searcher(common_param, nullptr);
    REQUIRE(searcher.Route(graph, graph, flatten, computer, 0, true) == 0);
    REQUIRE(searcher.Route(graph, graph, flatten, computer, 0, false) == 1);

    const float invalid_metadata = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(coarse_best_full_worst.filter.data() + traversal_query.one_bit_metadata_offset,
                &invalid_metadata,
                sizeof(invalid_metadata));
    std::memcpy(coarse_worst_full_best.filter.data() + traversal_query.one_bit_metadata_offset,
                &invalid_metadata,
                sizeof(invalid_metadata));
    graph->SetNodeCodes(0,
                        0,
                        coarse_best_full_worst.cluster_id,
                        coarse_best_full_worst.filter.data(),
                        coarse_best_full_worst.supplement.data());
    graph->SetNodeCodes(1,
                        1,
                        coarse_worst_full_best.cluster_id,
                        coarse_worst_full_best.filter.data(),
                        coarse_worst_full_best.supplement.data());
    REQUIRE(searcher.Route(graph, graph, flatten, computer, 0, true) == 1);

    SECTION("Fused route preserves neighbor order and invalid-metadata fallback") {
        auto route_param = std::make_shared<GraphDataCellParameter>();
        route_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        route_param->max_degree_ = 8;
        route_param->init_max_capacity_ = 8;
        const float scores[8] = {1000.0F, -1000.0F, 3.0F, 4.0F, 5.0F, 6.0F, -1000.0F, 2.0F};
        for (const bool invalid_first : {false, true}) {
            auto route = std::make_shared<HGraphRaBitQFusedDataCell>(
                route_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
            for (InnerIdType id = 0; id < 8; ++id) {
                auto node = encoded[0];
                set_coarse_score(node, scores[id]);
                if (invalid_first and id == 1) {
                    std::memcpy(node.filter.data() + traversal_query.one_bit_metadata_offset,
                                &invalid_metadata,
                                sizeof(invalid_metadata));
                }
                route->SetNodeCodes(
                    id, id, node.cluster_id, node.filter.data(), node.supplement.data());
                route->InsertNeighborsById(id, no_neighbors);
            }
            Vector<InnerIdType> route_neighbors({1, 2, 3, 4, 5, 6, 7}, allocator.get());
            route->InsertNeighborsById(0, route_neighbors);
            CHECK(searcher.Route(route, route, flatten, computer, 0, true) ==
                  (invalid_first ? 6 : 1));
        }
    }

    const auto make_search_graph = [&](bool invalidate_filter_add) {
        auto search_graph_param = std::make_shared<GraphDataCellParameter>();
        search_graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        search_graph_param->max_degree_ = 4;
        search_graph_param->init_max_capacity_ = 5;
        auto search_graph = std::make_shared<HGraphRaBitQFusedDataCell>(
            search_graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
        for (InnerIdType id = 0; id < 5; ++id) {
            auto filter = encoded[id].filter;
            auto* metadata = filter.data() + traversal_query.one_bit_metadata_offset;
            if (invalidate_filter_add) {
                std::memcpy(metadata, &invalid_metadata, sizeof(invalid_metadata));
            } else {
                const float overflowing_error = std::numeric_limits<float>::max();
                std::memcpy(
                    metadata + 2U * sizeof(float), &overflowing_error, sizeof(overflowing_error));
            }
            search_graph->SetNodeCodes(
                id, id, encoded[id].cluster_id, filter.data(), encoded[id].supplement.data());
        }
        Vector<InnerIdType> four_neighbors({1, 2, 3, 4}, allocator.get());
        search_graph->InsertNeighborsById(0, four_neighbors);
        for (InnerIdType id = 1; id < 5; ++id) {
            search_graph->InsertNeighborsById(id, no_neighbors);
        }
        return search_graph;
    };
    const auto run_search = [&](const HGraphRaBitQFusedDataCellPtr& search_graph,
                                uint32_t expected_full_count) {
        InnerSearchParam search_param;
        search_param.ep = 0;
        search_param.ef = 5;
        search_param.topk = 5;
        search_param.rerank_topk = 5;
        search_param.enable_rabitq_one_bit_search = true;
        search_param.enable_reorder = false;
        search_param.rabitq_fused_computer = computer;
        auto visited = std::make_shared<VisitedList>(5, allocator.get());
        SearchStatistics statistics;
        QueryContext context;
        context.stats = &statistics;
        auto result = searcher.Search(
            search_graph, flatten, visited, vectors.data(), search_param, &context, nullptr);
        REQUIRE(result != nullptr);
        REQUIRE(result->Size() == 5);
        REQUIRE(statistics.rabitq_filter_count.load() == 5);
        REQUIRE(statistics.rabitq_full_count.load() == expected_full_count);
        REQUIRE(statistics.rabitq_filter_fallback_full_count.load() == expected_full_count);
    };
    run_search(make_search_graph(true), 5);
    run_search(make_search_graph(false), 0);

    SECTION("unfiltered specialization matches an all-pass filter") {
        struct AllPassFilter final : Filter {
            bool
            CheckValid(int64_t) const override {
                ++checks;
                return true;
            }
            float
            ValidRatio() const override {
                return 1.0F;
            }
            mutable uint64_t checks{0};
        };
        auto search_graph = make_search_graph(false);
        for (const bool one_bit : {false, true}) {
            for (const bool reorder : {false, true}) {
                for (const uint64_t ef : {5U, 41U}) {
                    CAPTURE(one_bit, reorder, ef);
                    std::vector<std::pair<float, InnerIdType>> expected;
                    for (const bool filtered : {false, true}) {
                        auto all_pass = std::make_shared<AllPassFilter>();
                        InnerSearchParam search_param;
                        search_param.ep = 0;
                        search_param.ef = ef;
                        search_param.topk = 5;
                        search_param.rerank_topk = 5;
                        search_param.skip_ratio = 1.0F;
                        search_param.enable_rabitq_one_bit_search = one_bit;
                        search_param.enable_reorder = reorder;
                        search_param.rabitq_fused_computer = computer;
                        if (filtered) {
                            search_param.is_inner_id_allowed = all_pass;
                        }
                        auto visited = std::make_shared<VisitedList>(5, allocator.get());
                        SearchStatistics stats;
                        QueryContext ctx;
                        ctx.stats = &stats;
                        auto found = searcher.Search(search_graph,
                                                     flatten,
                                                     visited,
                                                     vectors.data(),
                                                     search_param,
                                                     &ctx,
                                                     nullptr);
                        REQUIRE(found != nullptr);
                        REQUIRE(found->Size() == 5);
                        CHECK(stats.dist_cmp.load() == 5);
                        std::vector<std::pair<float, InnerIdType>> actual(
                            found->GetData(), found->GetData() + found->Size());
                        std::sort(actual.begin(), actual.end());
                        if (filtered) {
                            CHECK(actual == expected);
                            CHECK(all_pass->checks >= 5);
                        } else {
                            expected = std::move(actual);
                            CHECK(all_pass->checks == 0);
                        }
                    }
                }
            }
        }
    }

    SECTION("equal accepted distances obey the ef frontier bound") {
        struct AllPass final : Filter {
            [[nodiscard]] bool
            CheckValid(int64_t /*id*/) const override {
                return true;
            }
        };
        constexpr InnerIdType tree_size = 127;
        auto tree_param = std::make_shared<GraphDataCellParameter>();
        tree_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        tree_param->max_degree_ = 2;
        tree_param->init_max_capacity_ = tree_size;
        auto tree = std::make_shared<HGraphRaBitQFusedDataCell>(
            tree_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
        for (InnerIdType id = 0; id < tree_size; ++id) {
            const auto& node = encoded[0];
            tree->SetNodeCodes(id, id, node.cluster_id, node.filter.data(), node.supplement.data());
            Vector<InnerIdType> children(allocator.get());
            for (InnerIdType child = 2 * id + 1; child <= 2 * id + 2 and child < tree_size;
                 ++child) {
                children.push_back(child);
            }
            tree->InsertNeighborsById(id, children);
        }
        InnerSearchParam params;
        params.ep = 0;
        params.ef = 1;
        params.topk = 1;
        params.rerank_topk = 1;
        params.skip_ratio = 0;
        params.enable_rabitq_one_bit_search = true;
        params.enable_reorder = false;
        params.rabitq_fused_computer = computer;
        params.is_inner_id_allowed = std::make_shared<AllPass>();
        auto visited = std::make_shared<VisitedList>(tree_size, allocator.get());
        SearchStatistics stats;
        QueryContext ctx;
        ctx.stats = &stats;
        auto result =
            searcher.Search(tree, flatten, visited, vectors.data(), params, &ctx, nullptr);
        REQUIRE(result->Size() == 1);
        CHECK(stats.rabitq_filter_count.load() <= 3);
    }

    SECTION("accepted aliases bound the traversal without expanding their records") {
        constexpr InnerIdType groups = 16;
        auto params = std::make_shared<GraphDataCellParameter>();
        params->io_parameter_ = std::make_shared<MemoryIOParameter>();
        params->max_degree_ = 2;
        params->init_max_capacity_ = 2ULL * groups;
        auto chain = std::make_shared<HGraphRaBitQFusedDataCell>(
            params, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
        chain->InitDuplicateTracker();
        for (InnerIdType rep = 0; rep < groups; ++rep) {
            const auto& node = rep < 2 ? *best : *worst;
            for (const auto id : {rep, rep + groups}) {
                chain->SetNodeCodes(
                    id, id, node.cluster_id, node.filter.data(), node.supplement.data());
            }
            Vector<InnerIdType> neighbors(allocator.get());
            if (rep + 1 < groups) {
                neighbors.push_back(rep + 1);
            }
            chain->InsertNeighborsById(rep, neighbors);
            chain->SetDuplicateId(rep, rep + groups);
        }
        InnerSearchParam query;
        query.ep = 0;
        query.ef = 2;
        query.topk = 2;
        query.rerank_topk = 2;
        query.consider_duplicate = true;
        query.skip_ratio = 0;
        query.enable_rabitq_one_bit_search = false;
        query.enable_reorder = false;
        query.rabitq_fused_computer = computer;
        query.is_inner_id_allowed =
            std::make_shared<WhiteListFilter>([](int64_t id) { return id >= groups; });
        SearchStatistics stats;
        QueryContext ctx;
        ctx.stats = &stats;
        auto visited = std::make_shared<VisitedList>(2 * groups, allocator.get());
        auto result =
            searcher.Search(chain, flatten, visited, vectors.data(), query, &ctx, nullptr);
        REQUIRE(result->Size() == 2);
        const auto first = result->Top().second;
        result->Pop();
        const auto second = result->Top().second;
        CHECK(std::min(first, second) == groups);
        CHECK(std::max(first, second) == groups + 1);
        CHECK(stats.hops.load() == 2);
    }

    SECTION("filtered traversal crosses rejected bridges beyond ef") {
        const auto skip_strategy =
            GENERATE(FilterSearchSkipStrategyType::RANDOM,
                     FilterSearchSkipStrategyType::DETERMINISTIC_ACCUMULATIVE);
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 2;
        graph_param->init_max_capacity_ = count;
        auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
            graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
        auto ordered = encoded;
        std::sort(ordered.begin(), ordered.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.full_distance < rhs.full_distance;
        });
        for (InnerIdType id = 0; id < count; ++id) {
            auto node = id == 1 ? ordered.back() : id == count - 1 ? ordered[1] : ordered[id];
            set_coarse_score(node, node.full_distance);
            graph->SetNodeCodes(
                id, id, node.cluster_id, node.filter.data(), node.supplement.data());
            Vector<InnerIdType> neighbors(allocator.get());
            if (id == 0) {
                neighbors.push_back(1);
                neighbors.push_back(2);
            } else if (id > 1 and id + 1 < count) {
                neighbors.push_back(id + 1);
            }
            graph->InsertNeighborsById(id, neighbors);
        }
        // The first accepted neighbor fills the result budget but is farther than the accepted
        // node behind the second, rejected bridge. Even maximal skip must recover that bridge.
        class BridgeFilter final : public Filter {
        public:
            bool
            CheckValid(int64_t id) const override {
                return id == 1 or id == count - 1;
            }
            float
            ValidRatio() const override {
                return 0.0F;
            }
        };
        auto filter = std::make_shared<BridgeFilter>();
        auto attr_index = AttributeInvertedInterface::MakeInstance(allocator.get());
        for (InnerIdType id = 0; id < count; ++id) {
            AttributeValue<int32_t> value;
            value.name_ = "allowed";
            value.GetValue().push_back(id == count - 1 ? 1 : 0);
            AttributeSet attrs;
            attrs.attrs_.push_back(&value);
            attr_index->Insert(attrs, id);
        }
        auto expression = AstParse("allowed = 1", &attr_index->field_type_map_);
        auto executor = Executor::MakeInstance(allocator.get(), expression, attr_index);
        executor->Init();
        const auto check_filtered_search = [&](const InnerSearchParam& search_param) {
            auto visited = std::make_shared<VisitedList>(count, allocator.get());
            RaBitQCandidateVector candidates(allocator.get());
            auto result = searcher.Search(
                graph, flatten, visited, vectors.data(), search_param, nullptr, &candidates);
            REQUIRE(result != nullptr);
            REQUIRE(result->Size() == 1);
            CHECK(result->Top().second == count - 1);
        };
        for (const auto ef : {1U, 2U, 41U}) {
            for (const bool one_bit : {false, true}) {
                for (const bool reorder : {false, true}) {
                    CAPTURE(ef, one_bit, reorder);
                    InnerSearchParam search_param;
                    search_param.ep = 0;
                    search_param.ef = ef;
                    search_param.topk = 1;
                    search_param.rerank_topk = 1;
                    search_param.enable_rabitq_one_bit_search = one_bit;
                    search_param.enable_reorder = reorder;
                    search_param.skip_ratio = 1.0F;
                    search_param.skip_strategy_type = skip_strategy;
                    search_param.is_inner_id_allowed = filter;
                    check_filtered_search(search_param);
                    // Attribute-only requests have no ID filter to activate filtered traversal.
                    search_param.is_inner_id_allowed.reset();
                    search_param.executors.push_back(executor);
                    check_filtered_search(search_param);
                }
            }
        }
    }

    SECTION("rejected bridge lower bound survives a full accepted frontier") {
        constexpr InnerIdType bridge_id = 42;
        constexpr InnerIdType target_id = 43;
        auto params = std::make_shared<GraphDataCellParameter>();
        params->io_parameter_ = std::make_shared<MemoryIOParameter>();
        params->max_degree_ = 64;
        params->init_max_capacity_ = 44;
        auto bridge_graph = std::make_shared<HGraphRaBitQFusedDataCell>(
            params, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
        auto bridge = *best;
        REQUIRE(traversal_query.cluster_g_error[bridge.cluster_id] > 0.0F);
        set_coarse_score(bridge, worst->full_distance + 1000.0F);
        const float error =
            (worst->full_distance + 2000.0F) / traversal_query.cluster_g_error[bridge.cluster_id];
        std::memcpy(
            bridge.filter.data() + traversal_query.one_bit_metadata_offset + 2U * sizeof(float),
            &error,
            sizeof(error));
        for (InnerIdType id = 0; id <= target_id; ++id) {
            auto node = id == bridge_id ? bridge : id == target_id ? *best : *worst;
            if (id != bridge_id) {
                set_coarse_score(node, node.full_distance);
            }
            bridge_graph->SetNodeCodes(
                id, id, node.cluster_id, node.filter.data(), node.supplement.data());
            Vector<InnerIdType> neighbors(allocator.get());
            if (id == 0) {
                for (InnerIdType neighbor = 1; neighbor <= bridge_id; ++neighbor) {
                    neighbors.push_back(neighbor);
                }
            } else if (id == bridge_id) {
                neighbors.push_back(target_id);
            }
            bridge_graph->InsertNeighborsById(id, neighbors);
        }
        class RejectBridge final : public Filter {
        public:
            bool
            CheckValid(int64_t id) const override {
                return id != bridge_id;
            }
            float
            ValidRatio() const override {
                return 0.0F;
            }
        };
        for (const auto ef : {40U, 41U, 42U}) {
            for (const float skip : {0.0F, 1.0F}) {
                CAPTURE(filter_bits, ef, skip);
                InnerSearchParam params;
                params.ep = 0;
                params.ef = ef;
                params.topk = 1;
                params.rerank_topk = 1;
                params.enable_rabitq_one_bit_search = true;
                params.enable_reorder = true;
                params.skip_ratio = skip;
                params.is_inner_id_allowed = std::make_shared<RejectBridge>();
                auto visited = std::make_shared<VisitedList>(44, allocator.get());
                QueryContext context;
                context.rabitq_error_rate = 1.0F;
                context.alloc = allocator.get();
                auto found = searcher.Search(
                    bridge_graph, flatten, visited, vectors.data(), params, &context, nullptr);
                REQUIRE(found != nullptr);
                REQUIRE(found->Size() == 1);
                CHECK(found->Top().second == target_id);
            }
        }
    }

    auto full_hint_graph = make_search_graph(false);
    InnerSearchParam full_hint_param;
    full_hint_param.ep = 0;
    full_hint_param.ef = 41;
    full_hint_param.topk = 5;
    full_hint_param.rerank_topk = 5;
    full_hint_param.enable_rabitq_one_bit_search = true;
    full_hint_param.enable_reorder = true;
    full_hint_param.rabitq_fused_computer = computer;
    auto full_hint_visited = std::make_shared<VisitedList>(5, allocator.get());
    RaBitQCandidateVector full_hint_candidates(allocator.get());
    SearchStatistics full_hint_search_statistics;
    QueryContext full_hint_search_context;
    full_hint_search_context.alloc = allocator.get();
    full_hint_search_context.stats = &full_hint_search_statistics;
    bool full_hint_search_finalized = false;
    auto full_hint_result = searcher.Search(full_hint_graph,
                                            flatten,
                                            full_hint_visited,
                                            vectors.data(),
                                            full_hint_param,
                                            &full_hint_search_context,
                                            &full_hint_candidates,
                                            &full_hint_search_finalized);
    REQUIRE(full_hint_result != nullptr);
    REQUIRE(full_hint_search_finalized);
    REQUIRE(full_hint_result->Size() == 5);
    REQUIRE(full_hint_search_statistics.rabitq_full_count.load() == 5);
    REQUIRE(full_hint_candidates.size() == 5);
    REQUIRE(std::all_of(
        full_hint_candidates.begin(), full_hint_candidates.end(), [](const auto& candidate) {
            return IsFiniteRaBitQValue(candidate.full_distance);
        }));
    const auto heap_values_by_id = [](const DistHeapPtr& heap) {
        std::vector<std::pair<InnerIdType, float>> values;
        values.reserve(heap->Size());
        const auto* data = heap->GetData();
        for (uint64_t i = 0; i < heap->Size(); ++i) {
            values.emplace_back(data[i].second, data[i].first);
        }
        std::sort(values.begin(), values.end());
        return values;
    };
    const auto full_hint_values = heap_values_by_id(full_hint_result);

    auto deferred_param = full_hint_param;
    deferred_param.ef = 5;
    auto deferred_visited = std::make_shared<VisitedList>(5, allocator.get());
    RaBitQCandidateVector deferred_candidates(allocator.get());
    SearchStatistics deferred_search_statistics;
    QueryContext deferred_search_context;
    deferred_search_context.alloc = allocator.get();
    deferred_search_context.stats = &deferred_search_statistics;
    bool deferred_search_finalized = false;
    auto deferred_result = searcher.Search(full_hint_graph,
                                           flatten,
                                           deferred_visited,
                                           vectors.data(),
                                           deferred_param,
                                           &deferred_search_context,
                                           &deferred_candidates,
                                           &deferred_search_finalized);
    REQUIRE(deferred_result != nullptr);
    REQUIRE(deferred_search_finalized);
    REQUIRE(deferred_result->Size() == 5);
    REQUIRE(deferred_search_statistics.rabitq_full_count.load() == 5);
    SearchStatistics deferred_reorder_statistics;
    QueryContext deferred_reorder_context;
    deferred_reorder_context.alloc = allocator.get();
    deferred_reorder_context.stats = &deferred_reorder_statistics;
    FlattenReorder deferred_reorder(flatten, allocator.get(), full_hint_graph);
    auto deferred_reordered = deferred_reorder.ReorderFused(deferred_result,
                                                            vectors.data(),
                                                            5,
                                                            deferred_reorder_context,
                                                            nullptr,
                                                            &deferred_candidates);
    REQUIRE(deferred_reordered != nullptr);
    REQUIRE(heap_values_by_id(deferred_reordered) == full_hint_values);
    REQUIRE(deferred_reorder_statistics.reorder_distance_count.load() == 0);
    REQUIRE(deferred_reorder_statistics.rabitq_full_count.load() == 0);
    SECTION("deferred finalize preserves reasoning reorder events") {
        ReasoningContext reasoning(allocator.get());
        Vector<int64_t> labels(allocator.get());
        UnorderedMap<int64_t, InnerIdType> label_to_inner_id(allocator.get());
        for (InnerIdType id = 0; id < 5; ++id) {
            labels.push_back(id);
            label_to_inner_id[id] = id;
        }
        reasoning.InitializeExpectedTargets(labels, label_to_inner_id);

        auto reasoning_param = deferred_param;
        reasoning_param.topk = 2;
        reasoning_param.rerank_topk = 2;
        auto reasoning_visited = std::make_shared<VisitedList>(5, allocator.get());
        RaBitQCandidateVector reasoning_candidates(allocator.get());
        QueryContext reasoning_context;
        reasoning_context.alloc = allocator.get();
        reasoning_context.reasoning_ctx = &reasoning;
        bool reasoning_finalized = false;
        auto reasoning_result = searcher.Search(full_hint_graph,
                                                flatten,
                                                reasoning_visited,
                                                vectors.data(),
                                                reasoning_param,
                                                &reasoning_context,
                                                &reasoning_candidates,
                                                &reasoning_finalized);
        REQUIRE(reasoning_result != nullptr);
        REQUIRE(reasoning_finalized);
        REQUIRE(reasoning.reorder_changes_.size() == 5);

        std::vector<std::pair<float, InnerIdType>> exact_topk;
        std::vector<InnerIdType> evicted_ids;
        for (const auto& record : reasoning.reorder_changes_) {
            REQUIRE(reasoning.expected_traces_.at(record.id).true_distance == record.dist_after);
            if (exact_topk.size() == 2 and record.dist_after > exact_topk.back().first) {
                continue;
            }
            if (exact_topk.size() == 2) {
                evicted_ids.push_back(exact_topk.back().second);
            }
            const auto position = std::lower_bound(
                exact_topk.begin(),
                exact_topk.end(),
                std::pair<float, InnerIdType>{record.dist_after, 0},
                [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
            exact_topk.insert(position, {record.dist_after, record.id});
            if (exact_topk.size() > 2) {
                exact_topk.pop_back();
            }
        }
        for (InnerIdType id = 0; id < 5; ++id) {
            const bool expected_evicted =
                std::find(evicted_ids.begin(), evicted_ids.end(), id) != evicted_ids.end();
            REQUIRE(reasoning.expected_traces_.at(id).reorder_evicted == expected_evicted);
        }
    }
    SECTION("deferred search leaves precise reorder unfinalized without base candidates") {
        auto precise_gate_visited = std::make_shared<VisitedList>(5, allocator.get());
        bool precise_gate_finalized = true;
        auto precise_gate_result = searcher.Search(full_hint_graph,
                                                   flatten,
                                                   precise_gate_visited,
                                                   vectors.data(),
                                                   deferred_param,
                                                   nullptr,
                                                   nullptr,
                                                   &precise_gate_finalized);
        REQUIRE(precise_gate_result != nullptr);
        REQUIRE_FALSE(precise_gate_finalized);
        REQUIRE(heap_values_by_id(precise_gate_result) == full_hint_values);
    }

    SECTION("deferred finalize handles fully and partially rejected candidates") {
        auto reject_all = std::make_shared<WhiteListFilter>([](LabelType) { return false; });
        auto all_rejected_param = deferred_param;
        all_rejected_param.is_inner_id_allowed = reject_all;
        auto all_rejected_visited = std::make_shared<VisitedList>(5, allocator.get());
        RaBitQCandidateVector all_rejected_candidates(allocator.get());
        SearchStatistics all_rejected_statistics;
        QueryContext all_rejected_context;
        all_rejected_context.alloc = allocator.get();
        all_rejected_context.stats = &all_rejected_statistics;
        bool all_rejected_finalized = false;
        auto all_rejected_result = searcher.Search(full_hint_graph,
                                                   flatten,
                                                   all_rejected_visited,
                                                   vectors.data(),
                                                   all_rejected_param,
                                                   &all_rejected_context,
                                                   &all_rejected_candidates,
                                                   &all_rejected_finalized);
        REQUIRE(all_rejected_result != nullptr);
        REQUIRE(all_rejected_finalized);
        REQUIRE(all_rejected_result->Empty());
        REQUIRE(all_rejected_candidates.empty());
        REQUIRE(all_rejected_statistics.reorder_distance_count.load() == 0);

        auto allow_even =
            std::make_shared<WhiteListFilter>([](LabelType id) { return id % 2 == 0; });
        auto partially_rejected_param = deferred_param;
        partially_rejected_param.is_inner_id_allowed = allow_even;
        auto partially_rejected_visited = std::make_shared<VisitedList>(5, allocator.get());
        RaBitQCandidateVector partially_rejected_candidates(allocator.get());
        bool partially_rejected_finalized = false;
        auto partially_rejected_result = searcher.Search(full_hint_graph,
                                                         flatten,
                                                         partially_rejected_visited,
                                                         vectors.data(),
                                                         partially_rejected_param,
                                                         nullptr,
                                                         &partially_rejected_candidates,
                                                         &partially_rejected_finalized);
        REQUIRE(partially_rejected_result != nullptr);
        REQUIRE(partially_rejected_finalized);
        REQUIRE(partially_rejected_result->Size() == 3);
        REQUIRE(partially_rejected_candidates.size() == 3);
        const auto partially_rejected_values = heap_values_by_id(partially_rejected_result);
        REQUIRE(std::all_of(partially_rejected_values.begin(),
                            partially_rejected_values.end(),
                            [](const auto& value) { return value.first % 2 == 0; }));
        REQUIRE(std::all_of(partially_rejected_candidates.begin(),
                            partially_rejected_candidates.end(),
                            [](const auto& candidate) {
                                return candidate.id % 2 == 0 and
                                       IsFiniteRaBitQValue(candidate.full_distance);
                            }));
    }

    SECTION("generic fused fallback does not claim finalized results") {
        auto untrained_flatten = FlattenInterface::MakeInstance(param, common_param);
        auto untrained_split =
            std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(untrained_flatten);
        REQUIRE(untrained_split != nullptr);
        for (const bool filtered : {false, true}) {
            auto generic_param = deferred_param;
            if (filtered) {
                generic_param.is_inner_id_allowed =
                    std::make_shared<WhiteListFilter>([](int64_t) { return true; });
            }
            auto generic_fallback_visited = std::make_shared<VisitedList>(5, allocator.get());
            RaBitQCandidateVector generic_fallback_candidates(allocator.get());
            bool generic_fallback_finalized = true;
            auto generic_fallback_result = searcher.Search(full_hint_graph,
                                                           untrained_flatten,
                                                           generic_fallback_visited,
                                                           vectors.data(),
                                                           generic_param,
                                                           nullptr,
                                                           &generic_fallback_candidates,
                                                           &generic_fallback_finalized);
            REQUIRE(generic_fallback_result != nullptr);
            REQUIRE(generic_fallback_result->Empty());
            REQUIRE(generic_fallback_candidates.empty());
            REQUIRE_FALSE(generic_fallback_finalized);
        }
    }

    for (InnerIdType id = 0; id < 5; ++id) {
        auto filter = encoded[id].filter;
        const float overflowing_error = std::numeric_limits<float>::max();
        std::memcpy(filter.data() + traversal_query.one_bit_metadata_offset + 2U * sizeof(float),
                    &overflowing_error,
                    sizeof(overflowing_error));
        auto invalid_full_hint_supplement = encoded[id].supplement;
        std::memcpy(
            invalid_full_hint_supplement.data() + traversal_query.supplement_metadata_offset,
            &invalid_metadata,
            sizeof(invalid_metadata));
        full_hint_graph->SetNodeCodes(
            id, id, encoded[id].cluster_id, filter.data(), invalid_full_hint_supplement.data());
    }

    SearchStatistics full_hint_statistics;
    QueryContext full_hint_context;
    full_hint_context.alloc = allocator.get();
    full_hint_context.stats = &full_hint_statistics;
    FlattenReorder full_hint_reorder(flatten, allocator.get(), full_hint_graph);
    auto full_hint_reordered = full_hint_reorder.ReorderFused(
        full_hint_result, vectors.data(), 5, full_hint_context, nullptr, &full_hint_candidates);
    REQUIRE(full_hint_reordered != nullptr);
    REQUIRE(full_hint_reordered->Size() == 5);
    REQUIRE(heap_values_by_id(full_hint_reordered) == full_hint_values);
    REQUIRE(full_hint_statistics.reorder_distance_count.load() == 0);
    REQUIRE(full_hint_statistics.rabitq_full_count.load() == 0);

    graph->SetNodeCodes(
        0, 0, encoded[0].cluster_id, encoded[0].filter.data(), encoded[0].supplement.data());
    RaBitQCandidateVector candidates(allocator.get());
    candidates.push_back({0.0F, std::numeric_limits<float>::max(), static_cast<InnerIdType>(0)});
    SearchStatistics reorder_statistics;
    QueryContext reorder_context;
    reorder_context.alloc = allocator.get();
    reorder_context.stats = &reorder_statistics;
    FlattenReorder reorder(flatten, allocator.get(), graph);
    auto reordered =
        reorder.ReorderFused(nullptr, vectors.data(), 1, reorder_context, nullptr, &candidates);
    REQUIRE(reordered != nullptr);
    REQUIRE(reordered->Size() == 1);
    REQUIRE(reorder_statistics.reorder_distance_count.load() == 1);
    REQUIRE(reorder_statistics.rabitq_full_count.load() == 1);
    REQUIRE(reorder_statistics.rabitq_reorder_hint_full_count.load() == 0);
    REQUIRE(reorder_statistics.rabitq_reorder_fallback_full_count.load() == 1);

    auto invalid_supplement = encoded[0].supplement;
    std::memcpy(invalid_supplement.data() + traversal_query.supplement_metadata_offset,
                &invalid_metadata,
                sizeof(invalid_metadata));
    graph->SetNodeCodes(
        0, 0, encoded[0].cluster_id, encoded[0].filter.data(), invalid_supplement.data());

    RaBitQCandidateVector reused_candidates(allocator.get());
    reused_candidates.push_back(candidates.front());
    reused_candidates.push_back({encoded[0].full_distance,
                                 std::numeric_limits<float>::quiet_NaN(),
                                 static_cast<InnerIdType>(0),
                                 encoded[0].full_distance});
    SearchStatistics reused_statistics;
    QueryContext reused_context;
    reused_context.alloc = allocator.get();
    reused_context.stats = &reused_statistics;
    auto reused = reorder.ReorderFused(
        nullptr, vectors.data(), 1, reused_context, nullptr, &reused_candidates);
    REQUIRE(reused != nullptr);
    REQUIRE(reused->Size() == 1);
    REQUIRE(reused->Top().first == encoded[0].full_distance);
    REQUIRE(reused_statistics.reorder_distance_count.load() == 0);
    REQUIRE(reused_statistics.rabitq_full_count.load() == 0);

    graph->SetNodeCodes(
        1, 1, encoded[1].cluster_id, encoded[1].filter.data(), encoded[1].supplement.data());
    RaBitQCandidateVector mixed_candidates(reused_candidates, allocator.get());
    mixed_candidates.push_back({encoded[1].full_distance,
                                std::numeric_limits<float>::quiet_NaN(),
                                static_cast<InnerIdType>(1)});
    SearchStatistics mixed_statistics;
    QueryContext mixed_context;
    mixed_context.alloc = allocator.get();
    mixed_context.stats = &mixed_statistics;
    auto mixed =
        reorder.ReorderFused(nullptr, vectors.data(), 2, mixed_context, nullptr, &mixed_candidates);
    REQUIRE(mixed != nullptr);
    REQUIRE(mixed->Size() == 2);
    const auto mixed_values = heap_values_by_id(mixed);
    const std::vector<std::pair<InnerIdType, float>> expected_mixed_values{
        {static_cast<InnerIdType>(0), encoded[0].full_distance},
        {static_cast<InnerIdType>(1), encoded[1].full_distance}};
    REQUIRE(mixed_values == expected_mixed_values);
    REQUIRE(mixed_statistics.reorder_distance_count.load() == 1);
    REQUIRE(mixed_statistics.rabitq_full_count.load() == 1);
    REQUIRE(mixed_statistics.rabitq_reorder_hint_full_count.load() == 0);
    REQUIRE(mixed_statistics.rabitq_reorder_fallback_full_count.load() == 1);
    auto failed =
        reorder.ReorderFused(nullptr, vectors.data(), 1, reorder_context, nullptr, &candidates);
    REQUIRE(failed != nullptr);
    REQUIRE(failed->Empty());

    SECTION("deferred finalize drops a candidate whose full distance fails") {
        graph->SetNodeCodes(
            0, 0, encoded[0].cluster_id, encoded[0].filter.data(), encoded[0].supplement.data());
        auto invalid_neighbor_supplement = encoded[1].supplement;
        std::memcpy(invalid_neighbor_supplement.data() + traversal_query.supplement_metadata_offset,
                    &invalid_metadata,
                    sizeof(invalid_metadata));
        graph->SetNodeCodes(1,
                            1,
                            encoded[1].cluster_id,
                            encoded[1].filter.data(),
                            invalid_neighbor_supplement.data());

        auto failed_full_param = deferred_param;
        failed_full_param.ef = 2;
        failed_full_param.topk = 2;
        failed_full_param.rerank_topk = 2;
        auto failed_full_visited = std::make_shared<VisitedList>(2, allocator.get());
        RaBitQCandidateVector failed_full_candidates(allocator.get());
        SearchStatistics failed_full_statistics;
        QueryContext failed_full_context;
        failed_full_context.alloc = allocator.get();
        failed_full_context.stats = &failed_full_statistics;
        bool failed_full_finalized = false;
        auto failed_full_result = searcher.Search(graph,
                                                  flatten,
                                                  failed_full_visited,
                                                  vectors.data(),
                                                  failed_full_param,
                                                  &failed_full_context,
                                                  &failed_full_candidates,
                                                  &failed_full_finalized);
        REQUIRE(failed_full_result != nullptr);
        REQUIRE(failed_full_finalized);
        REQUIRE(failed_full_result->Size() == 1);
        REQUIRE(failed_full_result->Top().second == 0);
        REQUIRE(failed_full_candidates.size() == 2);
        const auto failed_candidate =
            std::find_if(failed_full_candidates.begin(),
                         failed_full_candidates.end(),
                         [](const auto& candidate) { return candidate.id == 1; });
        REQUIRE(failed_candidate != failed_full_candidates.end());
        REQUIRE(failed_candidate->full_distance == std::numeric_limits<float>::max());
        REQUIRE(failed_full_statistics.rabitq_full_count.load() == 2);
    }
}

namespace {

class TestAttrExecutor final : public Executor {
public:
    TestAttrExecutor(Allocator* allocator,
                     const AttrInvertedInterfacePtr& attr_index,
                     std::function<bool(LabelType)> predicate)
        : Executor(allocator, nullptr, attr_index) {
        this->filter_ = new WhiteListFilter(std::move(predicate));
    }

    Filter*
    Run(BucketIdType /*bucket_id*/) override {
        return this->filter_;
    }
};

class FallbackTraversalSplitDataCell final
    : public RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, MemoryIO> {
public:
    using Base = RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, MemoryIO>;
    using Base::Base;

    bool
    GetFusedTraversalQuery(const ComputerInterfacePtr& /*computer*/,
                           RaBitQFusedTraversalQuery* /*query*/) const override {
        return false;
    }
};

class CountingSupplementCodes final
    : public RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, MemoryIO> {
public:
    using Base = RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, MemoryIO>;
    using Base::Base;

    void
    ReadSupplements(const InnerIdType* ids, uint64_t count, uint8_t* codes) const override {
        rows_read += count;
        if (not in_memory) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        Base::ReadSupplements(ids, count, codes);
    }

    bool
    SupplementInMemory() const override {
        return in_memory;
    }

    bool in_memory{true};
    mutable uint64_t rows_read{0};
};

struct FusedGraphFixture {
    FlattenInterfacePtr flatten;
    std::shared_ptr<RaBitQSplitDataCellInterface> split;
    HGraphRaBitQFusedDataCellPtr graph;
    std::vector<float> vectors;
    std::vector<std::vector<uint8_t>> filters;
    std::vector<std::vector<uint8_t>> supplements;
    std::vector<uint32_t> clusters;
};

FusedGraphFixture
make_fused_fixture(const std::shared_ptr<Allocator>& allocator,
                   uint64_t dim,
                   uint64_t base_bits,
                   uint64_t filter_bits,
                   InnerIdType node_count,
                   bool support_duplicate,
                   bool external_supplement,
                   bool force_fallback_traversal,
                   uint64_t pca_dim = 0,
                   bool ginger_pca = false) {
    constexpr InnerIdType train_count = 256;
    constexpr uint32_t cluster_count = 16;
    FusedGraphFixture fixture;
    fixture.vectors = fixtures::generate_vectors(train_count, dim, false, 101);

    auto quant_json = JsonType::Parse(R"({
        "type": "rabitq",
        "rabitq_version": "split",
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 8,
        "rabitq_bits_per_dim_filter": 2,
        "use_fht": true
    })");
    quant_json["rabitq_bits_per_dim_base"].SetUint64(base_bits);
    quant_json["rabitq_bits_per_dim_filter"].SetUint64(filter_bits);

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = static_cast<int64_t>(dim);
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    if (force_fallback_traversal) {
        auto quant_param = QuantizerParameter::GetQuantizerParameterByJson(quant_json);
        auto io_param = std::make_shared<MemoryIOParameter>();
        fixture.flatten =
            std::make_shared<FallbackTraversalSplitDataCell>(quant_param, io_param, common_param);
    } else if (external_supplement) {
        auto quant_param = QuantizerParameter::GetQuantizerParameterByJson(quant_json);
        fixture.flatten = std::make_shared<CountingSupplementCodes>(
            quant_param, std::make_shared<MemoryIOParameter>(), common_param);
    } else {
        auto param_json = JsonType::Parse(R"({
            "codes_type": "rabitq_split",
            "io_params": {"type": "memory_io"},
            "quantization_params": {}
        })");
        param_json["quantization_params"].SetJson(quant_json);
        auto param = std::make_shared<FlattenDataCellParameter>();
        param->FromJson(param_json);
        fixture.flatten = FlattenInterface::MakeInstance(param, common_param);
    }
    fixture.flatten->Train(fixture.vectors.data(), train_count);
    fixture.split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(fixture.flatten);
    REQUIRE(fixture.split != nullptr);
    fixture.split->TrainFusedCodec(fixture.vectors.data(), train_count, cluster_count);

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 8;
    graph_param->init_max_capacity_ = node_count;
    graph_param->support_duplicate_ = support_duplicate;
    std::shared_ptr<FusedSupplementStorage> ext_storage =
        external_supplement ? std::static_pointer_cast<FusedSupplementStorage>(fixture.split)
                            : nullptr;
    fixture.graph = std::make_shared<HGraphRaBitQFusedDataCell>(graph_param,
                                                                fixture.split->OneBitCodeSize(),
                                                                fixture.split->SupplementCodeSize(),
                                                                common_param,
                                                                ext_storage,
                                                                false,
                                                                pca_dim,
                                                                0,
                                                                ginger_pca);
    fixture.graph->TrainPca(fixture.vectors.data(), train_count);
    fixture.filters.resize(node_count);
    fixture.supplements.resize(node_count);
    fixture.clusters.resize(node_count);
    for (InnerIdType id = 0; id < node_count; ++id) {
        fixture.filters[id].resize(fixture.split->OneBitCodeSize());
        fixture.supplements[id].resize(fixture.split->SupplementCodeSize());
        REQUIRE(fixture.split->EncodeFused(fixture.vectors.data() + static_cast<uint64_t>(id) * dim,
                                           fixture.filters[id].data(),
                                           fixture.supplements[id].data(),
                                           &fixture.clusters[id]));
        fixture.graph->SetNodeCodes(id,
                                    static_cast<LabelType>(id),
                                    fixture.clusters[id],
                                    fixture.filters[id].data(),
                                    fixture.supplements[id].data(),
                                    false,
                                    fixture.vectors.data() + id * dim);
    }

    // Build a 2-hop graph with >5 neighbors from node 0 so both Batch4 and tail loops execute.
    Vector<InnerIdType> neighbors0(allocator.get());
    for (InnerIdType id = 1; id < std::min<InnerIdType>(node_count, 7); ++id) {
        neighbors0.push_back(id);
    }
    fixture.graph->InsertNeighborsById(0, neighbors0);
    Vector<InnerIdType> neighbors1(allocator.get());
    for (InnerIdType id = 7; id < node_count; ++id) {
        neighbors1.push_back(id);
    }
    fixture.graph->InsertNeighborsById(1, neighbors1);
    Vector<InnerIdType> empty_neighbors(allocator.get());
    for (InnerIdType id = 2; id < node_count; ++id) {
        fixture.graph->InsertNeighborsById(id, empty_neighbors);
    }
    if (support_duplicate and node_count >= 12) {
        fixture.graph->SetDuplicateId(0, node_count - 1);
        fixture.graph->SetDuplicateId(2, node_count - 2);
    }
    return fixture;
}

void
init_reasoning_targets(ReasoningContext& reasoning, InnerIdType node_count, Allocator* allocator) {
    Vector<int64_t> labels(allocator);
    UnorderedMap<int64_t, InnerIdType> map(allocator);
    for (InnerIdType id = 0; id < node_count; ++id) {
        labels.push_back(static_cast<int64_t>(id));
        map[static_cast<int64_t>(id)] = id;
    }
    reasoning.InitializeExpectedTargets(labels, map);
}

}  // namespace

TEST_CASE("Fused TQ4 calibrates from the graph without self matches or supplement reads",
          "[ut][HGraphRaBitQSearcher][distance_early_stop]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 512;
    const auto fx = make_fused_fixture(allocator, dim, 8, 4, 12, false, true, false, 16, true);
    auto codes = std::dynamic_pointer_cast<CountingSupplementCodes>(fx.flatten);
    REQUIRE(codes != nullptr);
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto param = std::make_shared<GraphDataCellParameter>();
    param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    param->max_degree_ = count;
    param->init_max_capacity_ = count;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(param,
                                                             fx.split->OneBitCodeSize(),
                                                             fx.split->SupplementCodeSize(),
                                                             common,
                                                             codes,
                                                             false,
                                                             16,
                                                             32,
                                                             true);
    auto data = fixtures::generate_vectors(count, dim, false, 1024);
    graph->TrainPca(data.data(), count);
    Vector<InnerIdType> row(allocator.get());
    // Every pseudo-query source is reachable from the first row. For k=1
    // including that source would give a nonpositive k-th score on every probe.
    for (InnerIdType id = 1; id < count; ++id) {
        row.push_back(id);
    }
    std::vector<uint8_t> filter(fx.split->OneBitCodeSize());
    std::vector<uint8_t> supplement(fx.split->SupplementCodeSize());
    for (InnerIdType id = 0; id < count; ++id) {
        const auto* vector = data.data() + id * dim;
        uint32_t cluster = 0;
        REQUIRE(fx.split->EncodeFused(vector, filter.data(), supplement.data(), &cluster));
        graph->SetNodeCodes(id, id, cluster, filter.data(), supplement.data(), false, vector);
        graph->InsertNeighborsById(id, row);
        row.clear();
    }
    graph->FlushCsr();
    REQUIRE(graph->CsrRowCount() == count);
    codes->rows_read = 0;
    HGraphRaBitQSearcher searcher(common, nullptr);
    InnerSearchParam search;
    search.ep = 0;
    search.ef = 32;
    search.rerank_topk = 1;
    const auto compute = [&] {
        VisitedList visited(count, allocator.get());
        return searcher.CalibrateEarlyStop(graph, search, visited);
    };
    auto concurrent = std::async(std::launch::async, compute);
    const float narrow = compute();
    REQUIRE(narrow > 1.0F);
    CHECK(narrow == concurrent.get());
    search.ef = 64;
    CHECK(compute() > narrow);
    search.rerank_topk = 10;
    CHECK(compute() > 1.0F);
    search.rerank_topk = 1;
    search.ef = 32;
    CHECK(compute() == narrow);
    search.ef = count;
    CHECK(compute() == 0.0F);
    CHECK(codes->rows_read == 0);

    // Stay near the entry point but keep its TQ4 distance positive. The star
    // exposes the same rerank candidates even if traversal stops early.
    float query[dim];
    for (uint64_t i = 0; i < dim; ++i) {
        query[i] = 0.8F * data[i] + 0.2F * data[dim + i];
    }
    search.ef = 32;
    search.topk = 1;
    search.enable_rabitq_one_bit_search = true;
    const auto run = [&](float ratio, SearchStatistics& stats) {
        search.rabitq_stop_ratio = ratio;
        auto visited = std::make_shared<VisitedList>(count, allocator.get());
        visited->Reset();
        QueryContext ctx{.alloc = allocator.get(), .stats = &stats};
        // A positive alpha arms stopping, but this large value prevents the
        // fixed rule from triggering if the calibrated ratio is ignored.
        ctx.distance_early_stop_alpha = 1.0e6F;
        const auto result =
            searcher.Search(graph, fx.flatten, visited, query, search, &ctx, nullptr);
        REQUIRE(result != nullptr);
        REQUIRE(result->Size() == 1);
        CHECK(result->Top().second == 0);
        CHECK(stats.early_stop_armed.load());
    };
    SearchStatistics baseline;
    run(0.0F, baseline);
    CHECK(baseline.early_stop_count.load() == 0);
    CHECK(baseline.hops.load() == search.ef);
    SearchStatistics calibrated;
    run(narrow, calibrated);
    CHECK(calibrated.early_stop_count.load() == 1);
    CHECK(calibrated.hops.load() >= 12);
    CHECK(calibrated.hops.load() < baseline.hops.load());
}

TEST_CASE("Fused TQ4 fixed early stop waits for a full frontier",
          "[ut][HGraphRaBitQSearcher][distance_early_stop][fused_pca]") {
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 15;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto fx = make_fused_fixture(allocator, dim, 8, 4, count, false, true, false, 16, true);
    // The query matches the entry point, so the next row already has a large
    // distance gap at hop 12. A directed chain discovers one row per hop.
    for (InnerIdType id = 0; id + 1 < count; ++id) {
        fx.graph->InsertNeighborsById(id, Vector<InnerIdType>({id + 1}, allocator.get()));
    }
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    HGraphRaBitQSearcher searcher(common, nullptr);
    InnerSearchParam param;
    param.ef = GENERATE(13U, 15U, 16U);
    CAPTURE(param.ef);
    param.topk = 1;
    param.rerank_topk = 1;
    param.enable_rabitq_one_bit_search = true;
    auto visited = std::make_shared<VisitedList>(count, allocator.get());
    visited->Reset();
    SearchStatistics stats;
    QueryContext ctx{.alloc = allocator.get(), .stats = &stats};
    ctx.distance_early_stop_alpha = 1.1F;
    const auto result =
        searcher.Search(fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
    REQUIRE(result != nullptr);
    REQUIRE(result->Size() == 1);
    CHECK(result->Top().second == 0);
    CHECK(stats.early_stop_armed.load());
    CHECK(stats.early_stop_count.load() == (param.ef <= count ? 1U : 0U));
    CHECK(stats.hops.load() == (param.ef <= count ? param.ef - 1 : count));
    CHECK(visited->Get(count - 1) == (param.ef >= count));
}

TEST_CASE("External 4+4 route preserves full-dimensional scoring and first ties with Ginger PCA",
          "[ut][HGraphRaBitQSearcher][route][fused_pca][external_supplement]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 12;
    const bool ginger_pca = GENERATE(false, true);
    CAPTURE(ginger_pca);
    auto fx = make_fused_fixture(
        allocator, dim, 8, 4, count, false, true, false, ginger_pca ? 16 : 0, ginger_pca);
    REQUIRE((fx.graph->PcaCodec() != nullptr) == ginger_pca);
    auto codes = std::dynamic_pointer_cast<CountingSupplementCodes>(fx.flatten);
    REQUIRE(codes != nullptr);
    codes->rows_read = 0;
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto mutexes = std::make_shared<PointsMutex>(count, allocator.get());
    HGraphRaBitQSearcher searcher(common, mutexes);

    // Use the same route graph and filter codes for both layouts. Inline routing
    // still calls the single-vector kernel for every neighbor.
    auto param = std::make_shared<GraphDataCellParameter>();
    param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    param->max_degree_ = 8;
    param->init_max_capacity_ = count;
    auto route = std::make_shared<HGraphRaBitQFusedDataCell>(
        param, fx.split->OneBitCodeSize(), fx.split->SupplementCodeSize(), common);
    Vector<InnerIdType> empty(allocator.get());
    for (InnerIdType id = 0; id < count; ++id) {
        route->SetNodeCodes(
            id, id, fx.clusters[id], fx.filters[id].data(), fx.supplements[id].data());
        route->InsertNeighborsById(id, empty);
    }
    Vector<InnerIdType> row({8, 3, 1, 6, 5, 2, 7, 4}, allocator.get());
    for (uint64_t degree = row.size(); degree != 0; --degree) {
        CAPTURE(degree);
        row.resize(degree);
        route->InsertNeighborsById(0, row);
        for (InnerIdType q = 0; q < count; ++q) {
            CAPTURE(q);
            auto computer = fx.split->FactoryFusedComputer(fx.vectors.data() + q * dim);
            CHECK(searcher.Route(route, fx.graph, fx.flatten, computer, 0, true) ==
                  searcher.Route(route, route, fx.flatten, computer, 0, true));
        }
    }

    // A finite distance with an invalid bound must win even when a later
    // neighbor in the scalar tail has the same distance and a smaller ID.
    auto computer = fx.split->FactoryFusedComputer(fx.vectors.data());
    RaBitQFusedTraversalQuery query;
    REQUIRE(fx.split->GetFusedTraversalQuery(computer, &query));
    REQUIRE(query.affine);
    REQUIRE(fx.graph->HasExternalSupplement());
    REQUIRE(query.filter_bits == 4);
    REQUIRE(query.supplement_bits == 4);
    auto supplement = fx.supplements[0];
    const float full_metadata[] = {-500.0F, 0.0F};
    std::memcpy(
        supplement.data() + query.supplement_metadata_offset, full_metadata, sizeof(full_metadata));
    const auto set_score = [&](InnerIdType id, float distance, float error) {
        auto filter = fx.filters[0];
        const float metadata[] = {distance, 0.0F, error};
        std::memcpy(filter.data() + query.one_bit_metadata_offset, metadata, sizeof(metadata));
        fx.graph->SetFusedCodes(id, fx.clusters[0], filter.data(), supplement.data());
        route->SetFusedCodes(id, fx.clusters[0], filter.data(), supplement.data());
    };
    const auto check_route = [&](InnerIdType expected, InnerIdType expected_inline) {
        CAPTURE(expected, expected_inline);
        row = {8, 3, 1, 6, 5, 2, 7};
        route->InsertNeighborsById(0, row);
        const auto batch = searcher.Route(route, fx.graph, fx.flatten, computer, 0, true);
        CHECK(batch == expected);
        CHECK(searcher.Route(route, route, fx.flatten, computer, 0, true) == expected_inline);

        // Move 8 to the scalar tail, then score both contenders entirely in the scalar loop.
        // Preserve their relative order so an equal score must still favor 8.
        row = {3, 1, 6, 5, 8, 2, 7};
        route->InsertNeighborsById(0, row);
        CHECK(searcher.Route(route, fx.graph, fx.flatten, computer, 0, true) == batch);
        row = {8, 7};
        route->InsertNeighborsById(0, row);
        CHECK(searcher.Route(route, fx.graph, fx.flatten, computer, 0, true) == batch);
    };
    const auto invalid = std::numeric_limits<float>::quiet_NaN();
    for (InnerIdType id = 0; id <= 6; ++id) {
        set_score(id, 1000.0F, 0.0F);
    }
    set_score(8, -1000.0F, invalid);
    set_score(7, -1000.0F, 0.0F);
    check_route(8, 8);
    set_score(8, invalid, 0.0F);
    check_route(7, 7);

    // Only an inline view can rescue 8 with its full score of -500 plus the common cluster term.
    REQUIRE(fx.graph->GetCodeView(8).supplement_code == nullptr);
    REQUIRE(route->GetCodeView(8).supplement_code != nullptr);
    set_score(7, -100.0F, 0.0F);
    check_route(7, 8);
    CHECK(codes->rows_read == 0);
}

TEST_CASE("Fused TQ4 descends sparse layers before visiting the bottom graph",
          "[ut][HGraphRaBitQSearcher][route][fused_pca][external_supplement]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr uint64_t pca_dim = 16;
    constexpr InnerIdType count = 12;
    auto fx = make_fused_fixture(allocator, dim, 8, 4, count, false, true, false, pca_dim, true);
    const auto* codec = fx.graph->PcaCodec();
    REQUIRE(codec != nullptr);
    const auto* query = fx.vectors.data();
    float projection[pca_dim];
    uint8_t packed[GingerPcaCodec::QuerySize(pca_dim)];
    fx.graph->Project(query, projection);
    codec->EncodeQuery(projection, packed);

    // Give the bottom graph no edges, so its only candidate must be the
    // winner of the upper descent. Rank the rows independently with scalar TQ4.
    // An upper row may refer to a reserved bottom ID that is not published yet.
    fx.graph->Resize(count + 1);
    REQUIRE_FALSE(fx.graph->CheckIdExists(count));
    Vector<InnerIdType> ids(allocator.get());
    for (InnerIdType id = 0; id < count; ++id) {
        fx.graph->InsertNeighborsById(id, Vector<InnerIdType>(allocator.get()));
        ids.push_back(id);
    }
    const auto score = [&](InnerIdType id) {
        return codec->Distance(packed, fx.graph->PcaCode(id));
    };
    std::sort(
        ids.begin(), ids.end(), [&](InnerIdType a, InnerIdType b) { return score(a) > score(b); });
    REQUIRE(score(ids[0]) > score(ids[4]));
    REQUIRE(score(ids[4]) > score(ids[9]));
    REQUIRE(score(ids[9]) > score(ids[11]));

    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
    graph_param->max_degree_ = 8;
    graph_param->support_delete_ = false;
    Vector<GraphInterfacePtr> layers(allocator.get());
    layers.push_back(GraphInterface::MakeInstance(graph_param, common));
    layers.push_back(GraphInterface::MakeInstance(graph_param, common));
    // The first winner is in a group of four, the next is in the scalar tail.
    // Both layers omit the final row and the lower one requires a second hop.
    layers[1]->InsertNeighborsById(
        ids[0], Vector<InnerIdType>({ids[2], count, ids[4], ids[3], ids[1]}, allocator.get()));
    layers[0]->InsertNeighborsById(
        ids[4], Vector<InnerIdType>({ids[6], ids[7], ids[5], ids[8], ids[9]}, allocator.get()));
    layers[0]->InsertNeighborsById(ids[9], Vector<InnerIdType>({ids[11]}, allocator.get()));

    auto codes = std::dynamic_pointer_cast<CountingSupplementCodes>(fx.flatten);
    REQUIRE(codes != nullptr);
    codes->rows_read = 0;
    HGraphRaBitQSearcher searcher(common, std::make_shared<PointsMutex>(count, allocator.get()));
    InnerSearchParam param;
    param.ep = ids[0];
    param.ef = 1;
    param.topk = 1;
    param.rerank_topk = 1;
    param.enable_rabitq_one_bit_search = true;
    param.rabitq_pca_routes = &layers;
    auto visited = std::make_shared<VisitedList>(count, allocator.get());
    visited->Reset();
    SearchStatistics stats;
    QueryContext ctx{.alloc = allocator.get(), .stats = &stats};
    const auto result = searcher.Search(fx.graph, fx.flatten, visited, query, param, &ctx, nullptr);
    REQUIRE(result != nullptr);
    REQUIRE(result->Size() == 1);
    CHECK(result->Top().second == ids[11]);
    CHECK(codes->rows_read == 1);
    for (const auto id : ids) {
        CHECK(visited->Get(id) == (id == ids[11]));
    }
}

TEST_CASE("Fused PCA bounds read supplements only for full reranking",
          "[ut][HGraphRaBitQSearcher][fused_pca][external_supplement]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr InnerIdType count = 12;
    constexpr uint64_t dim = 64;
    const auto bits = GENERATE(1U, 3U, 4U);
    auto fx = make_fused_fixture(allocator, dim, 8, bits, count, false, true, false, 16);
    REQUIRE(fx.split->UsesLegacyHnswFusedCodec() == (bits == 1));
    auto codes = std::dynamic_pointer_cast<CountingSupplementCodes>(fx.flatten);
    REQUIRE(codes != nullptr);
    codes->in_memory = GENERATE(false, true);
    codes->rows_read = 0;
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    HGraphRaBitQSearcher searcher(common, nullptr);
    InnerSearchParam param;
    param.ep = 0;
    param.ef = count;
    param.topk = 3;
    param.rerank_topk = 3;
    param.rabitq_rerank_candidates = 3;
    param.enable_rabitq_one_bit_search = true;
    param.enable_reorder = true;
    auto visited = std::make_shared<VisitedList>(count, allocator.get());
    SearchStatistics stats;
    QueryContext ctx{.alloc = allocator.get(), .stats = &stats};
    const auto result =
        searcher.Search(fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
    REQUIRE(result != nullptr);
    REQUIRE(result->Size() == 3);
    CHECK(stats.reorder_lower_bound_probe_count.load() == count);
    CHECK(stats.reorder_distance_count.load() == 3);
    CHECK(codes->rows_read == 3);
    CHECK(stats.io_cnt.load() == (codes->in_memory ? 0 : codes->rows_read));
    if (codes->in_memory) {
        CHECK(stats.io_time_ms.load() == 0);
    } else {
        CHECK(stats.io_time_ms.load() >= 1);
    }

    // A cached finite scorer query must not mask a non-finite original PCA input.
    param.rabitq_fused_computer = fx.split->FactoryFusedComputer(fx.vectors.data());
    std::vector<float> invalid(dim, 0.0F);
    invalid.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK(searcher.Search(fx.graph, fx.flatten, visited, invalid.data(), param, &ctx, nullptr) ==
          nullptr);
    CHECK(codes->rows_read == 3);
    CHECK(stats.io_cnt.load() == (codes->in_memory ? 0 : codes->rows_read));

    // The heap-only rerank path has no lower-bound hints and must count its own reads too.
    FlattenReorder reorder(fx.flatten, allocator.get(), fx.graph);
    const auto reranked = reorder.ReorderFused(result, fx.vectors.data(), 3, ctx);
    REQUIRE(reranked != nullptr);
    CHECK(reranked->Size() == 3);
    CHECK(codes->rows_read == 6);
    CHECK(stats.io_cnt.load() == (codes->in_memory ? 0 : codes->rows_read));
}

TEST_CASE("HGraph RaBitQ searcher AffineScorer<1> and LegacyOneBitScorer",
          "[ut][HGraphRaBitQSearcher]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr InnerIdType node_count = 12;

    SECTION("filter_bits=1 reorder_bits=3 uses AffineScorer<1> in Search and Route") {
        constexpr uint64_t dim = 64;
        auto fx = make_fused_fixture(allocator, dim, 4, 1, node_count, false, false, false);
        REQUIRE_FALSE(fx.split->UsesLegacyHnswFusedCodec());
        REQUIRE(fx.split->FusedFilterBits() == 1);
        REQUIRE(fx.split->FusedSupplementBits() == 3);

        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.dim_ = dim;
        common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
        HGraphRaBitQSearcher searcher(common_param, nullptr);

        auto computer = fx.split->FactoryFusedComputer(fx.vectors.data());
        REQUIRE(computer != nullptr);
        const auto routed_fast = searcher.Route(fx.graph, fx.graph, fx.flatten, computer, 0, true);
        const auto routed_full = searcher.Route(fx.graph, fx.graph, fx.flatten, computer, 0, false);
        REQUIRE(routed_fast < node_count);
        REQUIRE(routed_full < node_count);

        for (const uint64_t ef : {uint64_t{8}, uint64_t{50}}) {
            InnerSearchParam param;
            param.ep = 0;
            param.ef = ef;
            param.topk = 4;
            param.rerank_topk = 4;
            param.enable_rabitq_one_bit_search = true;
            param.enable_reorder = true;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            RaBitQCandidateVector candidates(allocator.get());
            SearchStatistics stats;
            QueryContext ctx;
            ctx.alloc = allocator.get();
            ctx.stats = &stats;
            ctx.rabitq_error_rate = 1.5F;
            bool finalized = false;
            auto res = searcher.Search(fx.graph,
                                       fx.flatten,
                                       visited,
                                       fx.vectors.data(),
                                       param,
                                       &ctx,
                                       &candidates,
                                       &finalized);
            REQUIRE(res != nullptr);
            REQUIRE(finalized);
            REQUIRE(res->Size() == 4);
            REQUIRE(stats.rabitq_filter_count.load() > 0);
            REQUIRE(stats.rabitq_full_count.load() > 0);
        }

        // Corrupt filter metadata on node 1 to cover invalid-estimate fallback in AffineScorer<1>.
        RaBitQFusedTraversalQuery tq;
        REQUIRE(fx.split->GetFusedTraversalQuery(computer, &tq));
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        auto broken_filter = fx.filters[1];
        std::memcpy(broken_filter.data() + tq.one_bit_metadata_offset, &nan_val, sizeof(nan_val));
        fx.graph->SetNodeCodes(
            1, 1, fx.clusters[1], broken_filter.data(), fx.supplements[1].data());
        REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, computer, 0, true) < node_count);

        InnerSearchParam no_reorder_param;
        no_reorder_param.ep = 0;
        no_reorder_param.ef = 10;
        no_reorder_param.topk = 4;
        no_reorder_param.enable_rabitq_one_bit_search = true;
        no_reorder_param.enable_reorder = false;
        auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
        auto res = searcher.Search(
            fx.graph, fx.flatten, visited, fx.vectors.data(), no_reorder_param, nullptr, nullptr);
        REQUIRE(res != nullptr);
        REQUIRE(res->Size() == 4);
    }

    SECTION("filter_bits=1 reorder_bits=7 uses LegacyOneBitScorer on dim=64 and dim=70") {
        for (const uint64_t dim : {uint64_t{64}, uint64_t{70}}) {
            CAPTURE(dim);
            auto fx = make_fused_fixture(allocator, dim, 8, 1, node_count, false, false, false);
            REQUIRE(fx.split->UsesLegacyHnswFusedCodec());

            IndexCommonParam common_param;
            common_param.allocator_ = allocator;
            common_param.dim_ = static_cast<int64_t>(dim);
            common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
            HGraphRaBitQSearcher searcher(common_param, nullptr);

            auto computer = fx.split->FactoryFusedComputer(fx.vectors.data());
            REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, computer, 0, true) < node_count);
            REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, computer, 0, false) <
                    node_count);

            for (const uint64_t ef : {uint64_t{8}, uint64_t{50}}) {
                InnerSearchParam param;
                param.ep = 0;
                param.ef = ef;
                param.topk = 4;
                param.rerank_topk = 4;
                param.enable_rabitq_one_bit_search = true;
                param.enable_reorder = true;
                auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
                RaBitQCandidateVector candidates(allocator.get());
                SearchStatistics stats;
                QueryContext ctx;
                ctx.alloc = allocator.get();
                ctx.stats = &stats;
                ctx.rabitq_error_rate = 2.0F;
                auto res = searcher.Search(
                    fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, &candidates);
                REQUIRE(res != nullptr);
                REQUIRE(res->Size() == 4);
                REQUIRE(stats.rabitq_full_count.load() > 0);
            }

            // Full-direct mode (enable_rabitq_one_bit_search = false).
            InnerSearchParam full_only;
            full_only.ep = 0;
            full_only.ef = 10;
            full_only.topk = 4;
            full_only.enable_rabitq_one_bit_search = false;
            full_only.enable_reorder = false;
            auto visited_full = std::make_shared<VisitedList>(node_count, allocator.get());
            auto res_full = searcher.Search(
                fx.graph, fx.flatten, visited_full, fx.vectors.data(), full_only, nullptr, nullptr);
            REQUIRE(res_full != nullptr);
            REQUIRE(res_full->Size() == 4);

            // Corrupt filter metadata on node 1 to cover LegacyOneBitScorer fallback paths.
            RaBitQFusedTraversalQuery tq;
            REQUIRE(fx.split->GetFusedTraversalQuery(computer, &tq));
            const float nan_val = std::numeric_limits<float>::quiet_NaN();
            auto broken_filter = fx.filters[1];
            std::memcpy(
                broken_filter.data() + tq.one_bit_metadata_offset, &nan_val, sizeof(nan_val));
            fx.graph->SetNodeCodes(
                1, 1, fx.clusters[1], broken_filter.data(), fx.supplements[1].data());
            REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, computer, 0, true) < node_count);
            auto visited_broken = std::make_shared<VisitedList>(node_count, allocator.get());
            InnerSearchParam broken_param;
            broken_param.ep = 0;
            broken_param.ef = 8;
            broken_param.topk = 4;
            broken_param.enable_rabitq_one_bit_search = true;
            broken_param.enable_reorder = true;
            auto res_broken = searcher.Search(fx.graph,
                                              fx.flatten,
                                              visited_broken,
                                              fx.vectors.data(),
                                              broken_param,
                                              nullptr,
                                              nullptr);
            REQUIRE(res_broken != nullptr);
            REQUIRE(res_broken->Size() == 4);
        }
    }
}

TEST_CASE("HGraph RaBitQ searcher direct fused feature matrix", "[ut][HGraphRaBitQSearcher]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType node_count = 12;
    auto fx = make_fused_fixture(allocator, dim, 8, 2, node_count, true, false, false);

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto mutexes = std::make_shared<PointsMutex>(node_count, allocator.get());
    HGraphRaBitQSearcher searcher(common_param, nullptr);
    searcher.SetMutexArray(mutexes);

    SECTION("input guards for Search and Route") {
        auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 8;
        param.topk = 4;
        param.enable_rabitq_one_bit_search = true;

        REQUIRE(searcher.Search(
                    nullptr, fx.flatten, visited, fx.vectors.data(), param, nullptr, nullptr) ==
                nullptr);
        REQUIRE(searcher.Search(
                    fx.graph, nullptr, visited, fx.vectors.data(), param, nullptr, nullptr) ==
                nullptr);
        REQUIRE(searcher.Search(fx.graph, fx.flatten, visited, nullptr, param, nullptr, nullptr) ==
                nullptr);

        auto dup_param = param;
        dup_param.find_duplicate = true;
        auto dup_res = searcher.Search(
            fx.graph, fx.flatten, visited, fx.vectors.data(), dup_param, nullptr, nullptr);
        REQUIRE(dup_res == nullptr);

        auto zero_ef = param;
        zero_ef.ef = 0;
        auto empty_ef = searcher.Search(
            fx.graph, fx.flatten, visited, fx.vectors.data(), zero_ef, nullptr, nullptr);
        REQUIRE(empty_ef != nullptr);
        REQUIRE(empty_ef->Empty());

        auto bad_ep = param;
        bad_ep.ep = node_count + 5;
        auto empty_ep = searcher.Search(
            fx.graph, fx.flatten, visited, fx.vectors.data(), bad_ep, nullptr, nullptr);
        REQUIRE(empty_ep != nullptr);
        REQUIRE(empty_ep->Empty());

        // Non-finite transformed query is rejected cleanly.
        auto fused_comp = fx.split->FactoryFusedComputer(fx.vectors.data());
        using SplitL2Mem = RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, MemoryIO>;
        auto* raw_comp = static_cast<SplitL2Mem::FusedComputer*>(fused_comp.get());
        raw_comp->transformed_query_[0] = std::numeric_limits<float>::quiet_NaN();
        auto nan_param = param;
        nan_param.rabitq_fused_computer = fused_comp;
        auto nan_res = searcher.Search(
            fx.graph, fx.flatten, visited, fx.vectors.data(), nan_param, nullptr, nullptr);
        REQUIRE(nan_res == nullptr);

        // Route input guards.
        auto valid_comp = fx.split->FactoryFusedComputer(fx.vectors.data());
        REQUIRE(searcher.Route(nullptr, fx.graph, fx.flatten, valid_comp, 0, true) == 0);
        REQUIRE(searcher.Route(fx.graph, nullptr, fx.flatten, valid_comp, 0, true) == 0);
        REQUIRE(searcher.Route(fx.graph, fx.graph, nullptr, valid_comp, 0, true) == 0);
        REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, nullptr, 0, true) == 0);
        REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, valid_comp, node_count + 3, true) ==
                node_count + 3);
    }

    SECTION("RANGE_SEARCH, consider_duplicate, executors, hops_limit, timeout, and ef > 40") {
        auto attr_index = AttributeInvertedInterface::MakeInstance(allocator.get(), false);
        auto even_executor = std::make_shared<TestAttrExecutor>(
            allocator.get(), attr_index, [](LabelType id) { return id % 2 == 0; });

        // RANGE_SEARCH with limit and without limit.
        for (const int range_limit : {-1, 3}) {
            InnerSearchParam range_param;
            range_param.ep = 0;
            range_param.ef = 10;
            range_param.topk = 4;
            range_param.search_mode = RANGE_SEARCH;
            range_param.radius = 1e6F;
            range_param.range_search_limit_size = range_limit;
            range_param.enable_rabitq_one_bit_search = true;
            range_param.enable_reorder = true;
            range_param.consider_duplicate = true;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            auto res = searcher.Search(
                fx.graph, fx.flatten, visited, fx.vectors.data(), range_param, nullptr, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE_FALSE(res->Empty());
            if (range_limit > 0) {
                REQUIRE(res->Size() <= static_cast<uint64_t>(range_limit));
            }
        }

        // ef = 50 (> K_DEFERRED_RERANK_MAX_EF) with >5 neighbors, duplicates, executor filter,
        // and reasoning context.
        {
            ReasoningContext reasoning(allocator.get());
            init_reasoning_targets(reasoning, node_count, allocator.get());
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 50;
            param.topk = 4;
            param.rerank_topk = 4;
            param.enable_rabitq_one_bit_search = true;
            param.enable_reorder = true;
            param.consider_duplicate = true;
            param.executors.push_back(even_executor);
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            RaBitQCandidateVector candidates(allocator.get());
            SearchStatistics stats;
            QueryContext ctx;
            ctx.alloc = allocator.get();
            ctx.stats = &stats;
            ctx.reasoning_ctx = &reasoning;
            ctx.track_distance_evaluations = true;
            bool finalized = false;
            auto res = searcher.Search(fx.graph,
                                       fx.flatten,
                                       visited,
                                       fx.vectors.data(),
                                       param,
                                       &ctx,
                                       &candidates,
                                       &finalized);
            REQUIRE(res != nullptr);
            REQUIRE(finalized);
            REQUIRE_FALSE(res->Empty());
            const auto* data = res->GetData();
            for (uint64_t i = 0; i < res->Size(); ++i) {
                REQUIRE(data[i].second % 2 == 0);
            }
            REQUIRE(reasoning.total_hops_ > 0);
        }

        // hops_limit = 1 with reasoning context.
        {
            ReasoningContext reasoning(allocator.get());
            init_reasoning_targets(reasoning, node_count, allocator.get());
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 10;
            param.topk = 4;
            param.hops_limit = 1;
            param.enable_rabitq_one_bit_search = true;
            param.enable_reorder = true;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            QueryContext ctx;
            ctx.alloc = allocator.get();
            ctx.reasoning_ctx = &reasoning;
            auto res = searcher.Search(
                fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE(reasoning.termination_ == ReasoningTermination::kHopsLimitReached);
        }

        // time_cost timeout with QueryContext stats + reasoning.
        {
            ReasoningContext reasoning(allocator.get());
            init_reasoning_targets(reasoning, node_count, allocator.get());
            auto timer = std::make_shared<Timer>();
            timer->SetThreshold(-1.0);
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 10;
            param.topk = 4;
            param.time_cost = timer;
            param.enable_rabitq_one_bit_search = true;
            param.enable_reorder = true;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            SearchStatistics stats;
            QueryContext ctx;
            ctx.alloc = allocator.get();
            ctx.stats = &stats;
            ctx.reasoning_ctx = &reasoning;
            auto res = searcher.Search(
                fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE(stats.is_timeout.load());
            REQUIRE(reasoning.termination_ == ReasoningTermination::kTimeout);
        }

        // enable_rabitq_one_bit_search = false in direct fused search.
        {
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 10;
            param.topk = 4;
            param.enable_rabitq_one_bit_search = false;
            param.enable_reorder = false;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            SearchStatistics stats;
            QueryContext ctx;
            ctx.stats = &stats;
            auto res = searcher.Search(
                fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE(res->Size() == 4);
            REQUIRE(stats.rabitq_filter_count.load() == 0);
            REQUIRE(stats.rabitq_full_count.load() > 0);
        }
    }

    SECTION("external supplement valid KNN, filters, duplicates, and validation throws") {
        auto ext = make_fused_fixture(allocator, dim, 8, 2, node_count, true, true, false);
        REQUIRE(ext.graph->HasExternalSupplement());

        // Plain external KNN (share_candidates == true) with ef < node_count to trigger
        // skip_bound and probe_survivor.
        {
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 4;
            param.topk = 3;
            param.rerank_topk = 3;
            param.enable_rabitq_one_bit_search = true;
            param.enable_reorder = true;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            bool finalized = false;
            auto res = searcher.Search(ext.graph,
                                       ext.flatten,
                                       visited,
                                       ext.vectors.data(),
                                       param,
                                       nullptr,
                                       nullptr,
                                       &finalized);
            REQUIRE(res != nullptr);
            REQUIRE(finalized);
            REQUIRE(res->Size() == 3);
        }

        // External KNN with filter + duplicates (share_candidates == false).
        {
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 5;
            param.topk = 3;
            param.rerank_topk = 3;
            param.enable_rabitq_one_bit_search = true;
            param.enable_reorder = true;
            param.consider_duplicate = true;
            param.is_inner_id_allowed =
                std::make_shared<WhiteListFilter>([](LabelType id) { return id % 2 == 0; });
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            SearchStatistics stats;
            QueryContext ctx;
            ctx.alloc = allocator.get();
            ctx.stats = &stats;
            auto res = searcher.Search(
                ext.graph, ext.flatten, visited, ext.vectors.data(), param, &ctx, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE_FALSE(res->Empty());
        }

        // External KNN with invalid filter metadata on a neighbor hits external fallback branch.
        {
            auto comp = ext.split->FactoryFusedComputer(ext.vectors.data());
            RaBitQFusedTraversalQuery tq;
            REQUIRE(ext.split->GetFusedTraversalQuery(comp, &tq));
            const float nan_val = std::numeric_limits<float>::quiet_NaN();
            auto bad_filter = ext.filters[1];
            std::memcpy(bad_filter.data() + tq.one_bit_metadata_offset, &nan_val, sizeof(nan_val));
            ext.graph->SetNodeCodes(
                1, 1, ext.clusters[1], bad_filter.data(), ext.supplements[1].data());
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 6;
            param.topk = 3;
            param.enable_rabitq_one_bit_search = true;
            param.enable_reorder = true;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            auto res = searcher.Search(
                ext.graph, ext.flatten, visited, ext.vectors.data(), param, nullptr, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE_FALSE(res->Empty());
        }

        // External supplement Search guards return nullptr for unsupported modes.
        {
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            InnerSearchParam bad_one_bit;
            bad_one_bit.ep = 0;
            bad_one_bit.ef = 4;
            bad_one_bit.topk = 2;
            bad_one_bit.enable_rabitq_one_bit_search = false;
            bad_one_bit.enable_reorder = true;
            REQUIRE(searcher.Search(ext.graph,
                                    ext.flatten,
                                    visited,
                                    ext.vectors.data(),
                                    bad_one_bit,
                                    nullptr,
                                    nullptr) == nullptr);

            InnerSearchParam bad_reorder = bad_one_bit;
            bad_reorder.enable_rabitq_one_bit_search = true;
            bad_reorder.enable_reorder = false;
            REQUIRE(searcher.Search(ext.graph,
                                    ext.flatten,
                                    visited,
                                    ext.vectors.data(),
                                    bad_reorder,
                                    nullptr,
                                    nullptr) == nullptr);

            InnerSearchParam bad_mode = bad_one_bit;
            bad_mode.enable_rabitq_one_bit_search = true;
            bad_mode.enable_reorder = true;
            bad_mode.search_mode = RANGE_SEARCH;
            REQUIRE(searcher.Search(ext.graph,
                                    ext.flatten,
                                    visited,
                                    ext.vectors.data(),
                                    bad_mode,
                                    nullptr,
                                    nullptr) == nullptr);
        }

        // Route with enable_one_bit_search = false on external supplement throws.
        auto comp = ext.split->FactoryFusedComputer(ext.vectors.data());
        REQUIRE_THROWS_AS(searcher.Route(ext.graph, ext.graph, ext.flatten, comp, 0, false),
                          VsagException);

        // Search on external supplement without direct traversal codec throws.
        auto ext_fallback = make_fused_fixture(allocator, dim, 8, 2, node_count, false, true, true);
        InnerSearchParam ext_fb_param;
        ext_fb_param.ep = 0;
        ext_fb_param.ef = 4;
        ext_fb_param.topk = 2;
        ext_fb_param.enable_rabitq_one_bit_search = true;
        ext_fb_param.enable_reorder = true;
        auto ext_visited = std::make_shared<VisitedList>(node_count, allocator.get());
        REQUIRE_THROWS_AS(searcher.Search(ext_fallback.graph,
                                          ext_fallback.flatten,
                                          ext_visited,
                                          ext_fallback.vectors.data(),
                                          ext_fb_param,
                                          nullptr,
                                          nullptr),
                          VsagException);
    }
}

TEST_CASE("HGraph RaBitQ searcher fallback traversal path", "[ut][HGraphRaBitQSearcher]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType node_count = 12;

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    HGraphRaBitQSearcher searcher(common_param, nullptr);

    SECTION("filter_bits=4 with fallback wrapper hits fallback Route and full-scoring Search") {
        auto fx = make_fused_fixture(allocator, dim, 8, 4, node_count, false, false, true);
        REQUIRE(fx.split->FusedFilterBits() == 4);
        auto comp = fx.split->FactoryFusedComputer(fx.vectors.data());
        REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, comp, 0, true) < node_count);
        REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, comp, 0, false) < node_count);

        InnerSearchParam param;
        param.ep = 0;
        param.ef = 10;
        param.topk = 4;
        param.enable_rabitq_one_bit_search = false;
        param.enable_reorder = false;
        auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
        SearchStatistics stats;
        QueryContext ctx;
        ctx.stats = &stats;
        auto res =
            searcher.Search(fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
        REQUIRE(res != nullptr);
        REQUIRE(res->Size() == 4);
        REQUIRE(stats.rabitq_full_count.load() > 0);
    }

    SECTION("fallback Search and Route cover score_node, deferred_rerank, refine, and controls") {
        auto attr_index = AttributeInvertedInterface::MakeInstance(allocator.get(), false);
        auto even_executor = std::make_shared<TestAttrExecutor>(
            allocator.get(), attr_index, [](LabelType id) { return id % 2 == 0; });

        for (const uint64_t filter_bits : {uint64_t{1}, uint64_t{2}, uint64_t{3}, uint64_t{4}}) {
            CAPTURE(filter_bits);
            auto fx =
                make_fused_fixture(allocator, dim, 8, filter_bits, node_count, true, false, true);
            auto comp = fx.split->FactoryFusedComputer(fx.vectors.data());
            REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, comp, 0, true) < node_count);
            REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, comp, 0, false) < node_count);

            // Deferred rerank (ef <= 40) with executor filter + reasoning.
            {
                ReasoningContext reasoning(allocator.get());
                init_reasoning_targets(reasoning, node_count, allocator.get());
                InnerSearchParam param;
                param.ep = 0;
                param.ef = 8;
                param.topk = 3;
                param.rerank_topk = 3;
                param.enable_rabitq_one_bit_search = true;
                param.enable_reorder = true;
                param.executors.push_back(even_executor);
                auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
                SearchStatistics stats;
                QueryContext ctx;
                ctx.alloc = allocator.get();
                ctx.stats = &stats;
                ctx.reasoning_ctx = &reasoning;
                auto res = searcher.Search(
                    fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
                REQUIRE(res != nullptr);
                REQUIRE_FALSE(res->Empty());
                REQUIRE(stats.rabitq_filter_count.load() > 0);
                REQUIRE(stats.rabitq_full_count.load() > 0);
            }

            // Immediate rerank (ef = 50 > 40) with duplicates + executor filter + reasoning.
            {
                ReasoningContext reasoning(allocator.get());
                init_reasoning_targets(reasoning, node_count, allocator.get());
                InnerSearchParam param;
                param.ep = 0;
                param.ef = 50;
                param.topk = 4;
                param.rerank_topk = 4;
                param.enable_rabitq_one_bit_search = true;
                param.enable_reorder = true;
                param.consider_duplicate = true;
                param.executors.push_back(even_executor);
                auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
                SearchStatistics stats;
                QueryContext ctx;
                ctx.alloc = allocator.get();
                ctx.stats = &stats;
                ctx.reasoning_ctx = &reasoning;
                auto res = searcher.Search(
                    fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
                REQUIRE(res != nullptr);
                REQUIRE_FALSE(res->Empty());
                REQUIRE(reasoning.total_hops_ > 0);
            }
        }

        // Additional fallback control paths on filter_bits = 4:
        // RANGE_SEARCH, hops_limit, timeout, enable_rabitq_one_bit_search = false,
        // and invalid filter metadata fallback.
        auto fx = make_fused_fixture(allocator, dim, 8, 4, node_count, true, false, true);
        {
            InnerSearchParam range_param;
            range_param.ep = 0;
            range_param.ef = 10;
            range_param.topk = 4;
            range_param.search_mode = RANGE_SEARCH;
            range_param.radius = 1e6F;
            range_param.range_search_limit_size = 3;
            range_param.enable_rabitq_one_bit_search = true;
            range_param.enable_reorder = true;
            range_param.consider_duplicate = true;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            auto res = searcher.Search(
                fx.graph, fx.flatten, visited, fx.vectors.data(), range_param, nullptr, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE(res->Size() <= 3);
        }
        {
            ReasoningContext reasoning(allocator.get());
            init_reasoning_targets(reasoning, node_count, allocator.get());
            InnerSearchParam hops_param;
            hops_param.ep = 0;
            hops_param.ef = 10;
            hops_param.topk = 4;
            hops_param.hops_limit = 1;
            hops_param.enable_rabitq_one_bit_search = true;
            hops_param.enable_reorder = false;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            QueryContext ctx;
            ctx.alloc = allocator.get();
            ctx.reasoning_ctx = &reasoning;
            auto res = searcher.Search(
                fx.graph, fx.flatten, visited, fx.vectors.data(), hops_param, &ctx, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE(reasoning.termination_ == ReasoningTermination::kHopsLimitReached);
        }
        {
            ReasoningContext reasoning(allocator.get());
            init_reasoning_targets(reasoning, node_count, allocator.get());
            auto timer = std::make_shared<Timer>();
            timer->SetThreshold(-1.0);
            InnerSearchParam timeout_param;
            timeout_param.ep = 0;
            timeout_param.ef = 10;
            timeout_param.topk = 4;
            timeout_param.time_cost = timer;
            timeout_param.enable_rabitq_one_bit_search = false;
            timeout_param.enable_reorder = false;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            SearchStatistics stats;
            QueryContext ctx;
            ctx.alloc = allocator.get();
            ctx.stats = &stats;
            ctx.reasoning_ctx = &reasoning;
            auto res = searcher.Search(
                fx.graph, fx.flatten, visited, fx.vectors.data(), timeout_param, &ctx, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE(stats.is_timeout.load());
            REQUIRE(reasoning.termination_ == ReasoningTermination::kTimeout);
        }
        {
            // Invalid filter metadata forces fallback full scoring inside score_node & Route.
            auto comp = fx.split->FactoryFusedComputer(fx.vectors.data());
            auto bad_filter = fx.filters[1];
            std::fill(bad_filter.begin(), bad_filter.end(), static_cast<uint8_t>(0xFF));
            fx.graph->SetNodeCodes(
                1, 1, fx.clusters[1], bad_filter.data(), fx.supplements[1].data());
            REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, comp, 0, true) < node_count);
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 10;
            param.topk = 4;
            param.enable_rabitq_one_bit_search = true;
            param.enable_reorder = true;
            auto visited = std::make_shared<VisitedList>(node_count, allocator.get());
            SearchStatistics stats;
            QueryContext ctx;
            ctx.stats = &stats;
            auto res = searcher.Search(
                fx.graph, fx.flatten, visited, fx.vectors.data(), param, &ctx, nullptr);
            REQUIRE(res != nullptr);
            REQUIRE(stats.rabitq_filter_fallback_full_count.load() > 0);
        }
    }
}

TEST_CASE("Lane and plane traversal return identical routes, IDs and distances",
          "[ut][HGraphRaBitQSearcher][lane]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr InnerIdType count = 12;
    constexpr uint64_t dim = 192;
    const bool fallback = GENERATE(false, true);
    auto fx = make_fused_fixture(allocator, dim, 8, 3, count, false, false, fallback);
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto gp = std::make_shared<GraphDataCellParameter>();
    gp->io_parameter_ = std::make_shared<MemoryIOParameter>();
    gp->max_degree_ = 8;
    gp->init_max_capacity_ = count;
    auto lanes = std::make_shared<HGraphRaBitQFusedDataCell>(
        gp, fx.split->OneBitCodeSize(), fx.split->SupplementCodeSize(), common, nullptr, true);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    fx.graph->Serialize(writer);
    IOStreamReader reader(stream);
    lanes->Deserialize(reader);
    HGraphRaBitQSearcher searcher(common, nullptr);
    for (bool filter : {false, true}) {
        for (InnerIdType q = 0; q < count; ++q) {
            const auto* query = fx.vectors.data() + q * dim;
            auto computer = fx.split->FactoryFusedComputer(query);
            REQUIRE(searcher.Route(fx.graph, fx.graph, fx.flatten, computer, 0, filter) ==
                    searcher.Route(lanes, lanes, fx.flatten, computer, 0, filter));
            auto run = [&](const auto& graph) {
                InnerSearchParam param;
                param.ep = 0;
                param.ef = 12;
                param.topk = 4;
                param.rerank_topk = 4;
                param.enable_rabitq_one_bit_search = filter;
                param.enable_reorder = true;
                auto visited = std::make_shared<VisitedList>(count, allocator.get());
                QueryContext ctx;
                ctx.alloc = allocator.get();
                return searcher.Search(
                    graph, fx.flatten, visited, query, param, &ctx, nullptr, nullptr);
            };
            auto a = run(fx.graph);
            auto b = run(lanes);
            REQUIRE(a != nullptr);
            REQUIRE(b != nullptr);
            REQUIRE(a->Size() > 0);
            REQUIRE(a->Size() == b->Size());
            while (a->Size()) {
                REQUIRE(a->Top().second == b->Top().second);
                REQUIRE(a->Top().first == b->Top().first);
                a->Pop();
                b->Pop();
            }
        }
    }
}
}  // namespace vsag
