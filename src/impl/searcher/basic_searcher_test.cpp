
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

#include "basic_searcher.h"

#include <cmath>
#include <limits>
#include <set>
#include <vector>

#include "attr/executor/executor.h"
#include "basic_searcher_traversal.h"
#include "datacell/attribute_inverted_interface.h"
#include "datacell/dense_duplicate_tracker.h"
#include "datacell/flatten_interface.h"
#include "datacell/graph_datacell_parameter.h"
#include "impl/filter/black_list_filter.h"
#include "impl/filter/iterator_filter.h"
#include "impl/reasoning/reasoning_context.h"
#include "quantization/scalar_quantization/scalar_quantizer.h"
#include "searcher_test.h"
#include "unittest.h"
#include "utils/lock_strategy.h"
#include "utils/timer.h"
#include "utils/visited_list.h"
using namespace vsag;

namespace {
struct CountingAccess {
    InnerIdType target;
    mutable uint64_t preparations{0};
    mutable uint64_t scores{0};
    mutable uint64_t bounds{0};
    bool expect_custom{false};

    bool
    IsValid() const {
        return true;
    }

    struct Scorer {
        const CountingAccess& counts;

        void
        Score(float* out, const InnerIdType* ids, uint64_t count) const {
            counts.scores += count;
            for (uint64_t i = 0; i < count; ++i) {
                out[i] = std::abs(static_cast<float>(ids[i]) - counts.target);
            }
        }

        void
        Bounds(float* out, float* lower, const InnerIdType* ids, uint64_t count) const {
            counts.bounds += count;
            Score(out, ids, count);
            if (lower != nullptr) {
                std::copy_n(out, count, lower);
            }
        }

        void
        Prefetch(InnerIdType) const {
        }

        auto
        Matcher(InnerIdType) const {
            return [this](InnerIdType id) { return id == counts.target; };
        }
    };

    Scorer
    Prepare(bool custom) const {
        REQUIRE(custom == expect_custom);
        ++preparations;
        return {*this};
    }
};
}  // namespace

TEST_CASE("BasicSearcher workspace sizes query buffers", "[ut][BasicSearcher]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    graph_search_detail::SearchWorkspace workspace(allocator.get());
    REQUIRE(workspace.candidates.Empty());
    auto plain = workspace.MakeBuffers(8, false, false, 16);
    REQUIRE(plain.visit_ids.size() == 8);
    REQUIRE(plain.neighbors.size() == 8);
    REQUIRE(plain.second_neighbors.empty());
    REQUIRE(plain.distances.size() == 8);
    REQUIRE(plain.lower_bounds.size() == 8);
    REQUIRE(plain.custom_labels.empty());
    REQUIRE(plain.deferred_ids.empty());

    auto two_hop = workspace.MakeBuffers(8, true, true, 16);
    REQUIRE(two_hop.visit_ids.size() == 16);
    REQUIRE(two_hop.neighbors.size() == 8);
    REQUIRE(two_hop.second_neighbors.size() == 8);
    REQUIRE(two_hop.distances.size() == 16);
    REQUIRE(two_hop.lower_bounds.size() == 16);
    REQUIRE(two_hop.custom_labels.size() == 8);
    REQUIRE(workspace.MakeBuffers(8, false, true, 3).custom_labels.size() == 3);
    REQUIRE(workspace.MakeBuffers(8, false, true, 0).custom_labels.size() == 1);
}

TEST_CASE("Graph expansion bounds oversized lists before marking visited", "[ut][BasicSearcher]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2, 3}, {}, {}, {}});
    graph_search_detail::SearchWorkspace workspace(allocator.get());
    auto visited = std::make_shared<VisitedList>(4, allocator.get());
    FilterPtr filter;
    SECTION("unfiltered compaction") {
    }
    SECTION("filtered expansion") {
        filter = std::make_shared<BlackListFilter>([](LabelType) { return false; });
    }
    for (uint32_t capacity : {0U, 2U, 3U}) {
        CAPTURE(capacity);
        visited->Reset();
        auto buffers = workspace.MakeBuffers(capacity, false, false, 0);
        auto count = graph_search_detail::expand_neighbors(graph,
                                                           nullptr,
                                                           0,
                                                           visited,
                                                           filter,
                                                           nullptr,
                                                           1,
                                                           buffers.visit_ids,
                                                           buffers.neighbors,
                                                           nullptr);
        REQUIRE(count == capacity);
        for (uint32_t i = 0; i < count; ++i) {
            REQUIRE(buffers.visit_ids[i] == i + 1);
        }
        REQUIRE(visited->Get(3) == (capacity == 3));
    }
}

TEST_CASE("BasicSearcher scores two hops before the next expansion",
          "[ut][BasicSearcher][pathseer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    BasicSearcher searcher(allocator.get());
    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2}, {3, 4}, {}, {}, {}});
    auto visited = std::make_shared<VisitedList>(5, allocator.get());
    visited->Reset();
    InnerSearchParam params;
    params.ep = 0;
    params.ef = 5;
    params.topk = 1;
    params.hops_limit = 2;  // Only expand the entry point.
    params.use_pathseer = true;
    params.pathseer_valid_count = 5;
    CountingAccess access{4};
    auto labels = std::make_shared<LabelTable>(allocator.get());
    std::vector<uint64_t> batches;
    SECTION("two-hop batch") {
    }
    SECTION("custom scoring splits the expanded batch and maps labels") {
        access.expect_custom = true;
        for (InnerIdType i = 0; i < 5; ++i) {
            labels->Insert(i, 100 + i);
        }
        params.distance_batch_size = 2;
        params.distance_batch_func = [&](const int64_t* ids, uint64_t n, float* scores) {
            batches.push_back(n);
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = static_cast<float>(104 - ids[i]);
            }
        };
    }
    auto result = BasicTraversal::Search<KNN_SEARCH>(
        searcher, graph, visited, params, labels, nullptr, nullptr, access);
    REQUIRE(result->Size() == 1);
    REQUIRE(result->Top().second == 4);
    REQUIRE(result->Top().first == 0.0F);
    REQUIRE(access.scores == (access.expect_custom ? 0 : 5));
    if (access.expect_custom) {
        const std::vector<uint64_t> expected{1, 2, 2};
        REQUIRE(batches == expected);
    }
}

TEST_CASE("BasicSearcher page resumes discarded ids without repeating one-bit scoring",
          "[ut][BasicSearcher][iterator]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    BasicSearcher searcher(allocator.get());
    auto graph =
        std::make_shared<MockGraphDataCell>(std::vector<std::vector<InnerIdType>>{{1, 2}, {}, {}});
    auto visited = std::make_shared<VisitedList>(3, allocator.get());
    InnerSearchParam params;
    params.ep = 0;
    params.ef = 2;
    params.topk = 1;
    params.enable_rabitq_one_bit_search = true;
    IteratorFilterContext page;
    page.init(3, 2, allocator.get());
    CountingAccess access{2};
    for (InnerIdType expected : {2U, 1U, 0U}) {
        visited->Reset();
        auto result = BasicTraversal::SearchPage(
            searcher, graph, visited, params, page, nullptr, nullptr, access);
        REQUIRE(result->Size() == 1);
        REQUIRE(result->Top().second == expected);
        REQUIRE(page.GetDiscardElementNum() == expected);
        page.SetPoint(expected);
        page.SetOFFFirstUsed();
        params.hops_limit = 1;  // Isolate rescoring from new expansions on subsequent pages.
    }
    REQUIRE(access.preparations == 3);
    REQUIRE(access.scores == 6);
    REQUIRE(access.bounds == 3);
}

TEST_CASE("BasicSearcher traversal accepts independent scoring", "[ut][BasicSearcher]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    BasicSearcher searcher(allocator.get());
    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2}, {2, 3}, {0, 3}, {0, 1}});
    auto visited = std::make_shared<VisitedList>(4, allocator.get());
    visited->Reset();
    InnerSearchParam params;
    params.ep = 0;
    params.ef = 4;
    params.topk = 4;
    params.radius = 1.5F;
    params.find_duplicate = true;
    params.search_mode = KNN_SEARCH;
    CountingAccess access{2};
    SECTION("ordinary distances") {
    }
    SECTION("lower bound scoring") {
        params.enable_rabitq_one_bit_search = true;
    }
    SECTION("range excludes the distant entry point") {
        params.search_mode = RANGE_SEARCH;
    }
    SECTION("empty PathSeer filter avoids scorer preparation") {
        params.use_pathseer = true;
        params.pathseer_valid_count = 0;
    }
    auto result = params.search_mode == KNN_SEARCH
                      ? BasicTraversal::Search<KNN_SEARCH>(
                            searcher, graph, visited, params, nullptr, nullptr, nullptr, access)
                      : BasicTraversal::Search<RANGE_SEARCH>(
                            searcher, graph, visited, params, nullptr, nullptr, nullptr, access);
    if (params.use_pathseer) {
        REQUIRE(result->Empty());
        REQUIRE(access.preparations == 0);
        return;
    }
    REQUIRE(access.preparations == 1);
    REQUIRE(access.scores == 4);
    REQUIRE(access.bounds == (params.enable_rabitq_one_bit_search ? 4 : 0));
    REQUIRE(params.duplicate_id == access.target);
    std::set<InnerIdType> expected{1, 2, 3};
    if (params.search_mode == KNN_SEARCH) {
        expected.insert(0);
    }
    while (not result->Empty()) {
        const auto [distance, id] = result->Top();
        REQUIRE(expected.erase(id) == 1);
        REQUIRE(distance == std::abs(static_cast<float>(id) - access.target));
        result->Pop();
    }
    REQUIRE(expected.empty());
}

TEST_CASE("BasicSearcher finds duplicate codes beyond the nearest SQ cosine candidate",
          "[ut][BasicSearcher][duplicate]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 2;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_COSINE;

    auto quantizer_param =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"sq8"})"));
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<SQ8Quantizer<MetricType::METRIC_TYPE_COSINE>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);

    // Fix both SQ intervals to [-1, 1] without depending on random training data.
    const std::vector<float> training = {1.0F, 0.0F, -1.0F, 0.0F, 0.0F, 1.0F, 0.0F, -1.0F};
    flatten->Train(training.data(), 4);
    // IDs 0 and 2 are identical A vectors. ID 2 is stored but not yet in the graph.
    // Only IDs 0 and 1 (a different B vector) are graph candidates.
    const std::vector<float> vectors = {0.65F, 0.8F, 0.69F, 0.8F, 0.65F, 0.8F};
    flatten->BatchInsertVector(vectors.data(), 3, nullptr);
    REQUIRE(flatten->CompareVectors(2, 0));
    REQUIRE_FALSE(flatten->CompareVectors(2, 1));

    const auto* query = vectors.data() + 4;
    auto computer = flatten->FactoryComputer(query);
    const InnerIdType candidate_ids[] = {0, 1};
    float distances[2];
    flatten->Query(distances, computer, candidate_ids, 2);
    // Quantization makes B closer to the raw A query than A's own code.
    REQUIRE(distances[1] < distances[0]);

    auto graph =
        std::make_shared<MockGraphDataCell>(std::vector<std::vector<InnerIdType>>{{1}, {0}});
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), 3, allocator.get());
    BasicSearcher searcher(common);
    InnerSearchParam param;
    param.ep = 0;
    param.ef = 2;
    param.topk = 2;
    param.find_duplicate = true;
    param.duplicate_query_id = GENERATE(InnerIdType{2}, std::numeric_limits<InnerIdType>::max());
    param.duplicate_distance_threshold = 0.0F;

    auto visited = pool->TakeOne();
    auto result = searcher.Search(graph, flatten, visited, query, param, LabelTablePtr{}, nullptr);
    pool->ReturnOne(visited);
    REQUIRE(result->Size() == 2);
    REQUIRE(param.duplicate_id == 0);
}

TEST_CASE("BasicSearcher supports KNN, range, filters, and empty data cells",
          "[ut][BasicSearcher]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    constexpr const char* param_temp = R"({{"type": "{}"}})";
    auto quantizer_param = QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(fmt::format(param_temp, "fp32")));
    auto io_param =
        IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(param_temp, "memory_io")));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);
    flatten->SetQuantizer(
        std::make_shared<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>>(1, allocator.get()));
    flatten->SetIO(std::make_unique<MemoryIO>(allocator.get()));
    std::vector<float> vectors = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F};
    std::vector<InnerIdType> ids = {0, 1, 2, 3, 4, 5};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());

    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2, 3, 4, 5}, {}, {}, {}, {}, {}});
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), ids.size(), allocator.get());
    BasicSearcher searcher(common);
    float query = 0.0F;

    auto search = [&](InnerSearchMode mode, const FilterPtr& filter) {
        InnerSearchParam param;
        param.ep = 0;
        param.ef = ids.size();
        param.topk = 3;
        param.radius = 4.0F;
        param.search_mode = mode;
        param.is_inner_id_allowed = filter;
        auto vl = pool->TakeOne();
        QueryContext* ctx = nullptr;
        auto result = searcher.Search(graph, flatten, vl, &query, param, LabelTablePtr{}, ctx);
        pool->ReturnOne(vl);
        std::set<InnerIdType> result_ids;
        while (not result->Empty()) {
            result_ids.insert(result->Top().second);
            result->Pop();
        }
        return result_ids;
    };

    REQUIRE(search(KNN_SEARCH, nullptr) == std::set<InnerIdType>{0, 1, 2});
    REQUIRE(search(RANGE_SEARCH, nullptr) == std::set<InnerIdType>{0, 1, 2});

    auto filter =
        std::make_shared<BlackListFilter>([](LabelType id) -> bool { return id % 2 == 0; });
    REQUIRE(search(KNN_SEARCH, filter) == std::set<InnerIdType>{1, 3, 5});
    REQUIRE(search(RANGE_SEARCH, filter) == std::set<InnerIdType>{1});

    InnerSearchParam param;
    auto vl = pool->TakeOne();
    QueryContext* ctx = nullptr;
    REQUIRE(searcher.Search(graph, nullptr, vl, &query, param, LabelTablePtr{}, ctx)->Empty());
    REQUIRE(searcher.Search(nullptr, flatten, vl, &query, param, LabelTablePtr{}, ctx)->Empty());
    pool->ReturnOne(vl);
}

TEST_CASE("BasicSearcher distance early stop on a chain of points",
          "[ut][BasicSearcher][distance_early_stop]") {
    // The points 0, 1, ..., 7 on a line, each linked to the one before and the one after it. The
    // query sits on point 0, which is also the entry point.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto quantizer =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer, io, common);
    std::vector<float> vectors{0, 1, 2, 3, 4, 5, 6, 7};
    flatten->SetQuantizer(
        std::make_shared<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>>(1, allocator.get()));
    flatten->SetIO(std::make_unique<MemoryIO>(allocator.get()));
    std::vector<InnerIdType> ids{0, 1, 2, 3, 4, 5, 6, 7};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());
    auto graph = std::make_shared<MockGraphDataCell>(std::vector<std::vector<InnerIdType>>{
        {1}, {0, 2}, {1, 3}, {2, 4}, {3, 5}, {4, 6}, {5, 7}, {6}});
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), ids.size(), allocator.get());
    BasicSearcher searcher(common);
    float query = 0;
    struct Result {
        std::set<InnerIdType> ids;
        uint32_t distances;
        uint32_t hops;
        uint32_t early_stops;
    };
    // alpha 0 runs the plain search; early_stop_count is published only when the rule ran.
    auto search = [&](int64_t k, float alpha, const FilterPtr& filter = nullptr) {
        InnerSearchParam params;
        params.ef = ids.size();
        params.topk = k;
        params.rerank_topk = k;
        params.is_inner_id_allowed = filter;
        SearchStatistics stats;
        QueryContext context{.alloc = allocator.get(), .stats = &stats};
        context.distance_early_stop_alpha = alpha;
        auto visited = pool->TakeOne();
        auto found =
            searcher.Search(graph, flatten, visited, &query, params, LabelTablePtr{}, &context);
        pool->ReturnOne(visited);
        Result result{{}, stats.dist_cmp.load(), stats.hops.load(), stats.early_stop_count.load()};
        while (not found->Empty()) {
            result.ids.insert(found->Top().second);
            found->Pop();
        }
        REQUIRE(stats.ToJson().Contains("early_stop_count") == (alpha > 0.0F));
        return result;
    };

    SECTION("alpha 1 stops once k results are held; an alpha never reached changes nothing") {
        const int64_t k = GENERATE(2, 4);
        const auto fixed = search(k, 0);
        const auto early = search(k, 1);
        REQUIRE(early.ids == fixed.ids);
        REQUIRE(early.early_stops == 1);
        REQUIRE(early.distances < fixed.distances);
        REQUIRE(early.hops < fixed.hops);
        const auto loose = search(k, 1000000);
        REQUIRE(loose.ids == fixed.ids);
        REQUIRE(loose.distances == fixed.distances);
        REQUIRE(loose.hops == fixed.hops);
        REQUIRE(loose.early_stops == 0);
    }
    SECTION("only results that pass the filter count towards k") {
        auto odd_only = std::make_shared<BlackListFilter>([](LabelType id) { return id % 2 == 0; });
        const auto filtered = search(2, 1, odd_only);
        REQUIRE(filtered.ids == std::set<InnerIdType>{1, 3});
        REQUIRE(filtered.early_stops == 1);
        // Four points pass the filter, so five results are never held and the rule cannot fire.
        const auto insufficient = search(5, 1, odd_only);
        REQUIRE(insufficient.ids == std::set<InnerIdType>{1, 3, 5, 7});
        REQUIRE(insufficient.early_stops == 0);
    }
}

TEST_CASE("BasicSearcher distance early stop counts eligible duplicates of the entry point",
          "[ut][BasicSearcher][distance_early_stop]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto quantizer =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer, io, common);
    flatten->SetQuantizer(
        std::make_shared<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>>(1, allocator.get()));
    flatten->SetIO(std::make_unique<MemoryIO>(allocator.get()));
    std::vector<float> vectors{0.0F, 0.0F, 2.0F};
    std::vector<InnerIdType> ids{0, 1, 2};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());
    auto graph =
        std::make_shared<MockGraphDataCell>(std::vector<std::vector<InnerIdType>>{{2}, {}, {0}});
    auto duplicates = std::make_shared<DenseDuplicateTracker>(allocator.get());
    duplicates->Resize(ids.size());
    graph->SetDuplicateTracker(duplicates);
    graph->SetDuplicateId(0, 1);
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), ids.size(), allocator.get());
    const bool exclude_entry = GENERATE(false, true);
    InnerSearchParam params;
    params.ef = ids.size();
    params.topk = exclude_entry ? 1 : 2;
    params.rerank_topk = params.topk;
    params.consider_duplicate = true;
    if (exclude_entry) {
        params.is_inner_id_allowed =
            std::make_shared<BlackListFilter>([](LabelType id) { return id == 0; });
    }
    SearchStatistics stats;
    QueryContext context{.alloc = allocator.get(), .stats = &stats};
    context.distance_early_stop_alpha = std::numeric_limits<float>::max();
    float query = 0.0F;
    auto visited = pool->TakeOne();
    auto found = BasicSearcher(common).Search(
        graph, flatten, visited, &query, params, LabelTablePtr{}, &context);
    pool->ReturnOne(visited);
    std::set<InnerIdType> result_ids;
    while (not found->Empty()) {
        result_ids.insert(found->Top().second);
        found->Pop();
    }
    REQUIRE(result_ids == (exclude_entry ? std::set<InnerIdType>{1} : std::set<InnerIdType>{0, 1}));
    REQUIRE(stats.early_stop_count.load() == 1);
    REQUIRE(stats.dist_cmp.load() == 1);
}

TEST_CASE("Search with stored vector ID", "[ut][BasicSearcher][DistanceProvider]") {
    constexpr uint64_t dim = 8;
    constexpr InnerIdType count = 4;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = dim;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    constexpr const char* param_temp = R"({{"type": "{}"}})";
    auto fp32_param = QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(fmt::format(param_temp, "fp32")));
    auto io_param =
        IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(param_temp, "memory_io")));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        fp32_param, io_param, common);

    const std::vector<float> vectors = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
        2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0,
    };
    flatten->Train(vectors.data(), count);
    flatten->Resize(count);
    InnerIdType insert_ids[count] = {0, 1, 2, 3};
    flatten->BatchInsertVector(vectors.data(), count, insert_ids);

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = count - 1;
    auto graph = GraphInterface::MakeInstance(graph_param, common);
    graph->Resize(count);
    graph->InsertNeighborsById(0, Vector<InnerIdType>({1}, allocator.get()));
    graph->InsertNeighborsById(1, Vector<InnerIdType>({0, 2}, allocator.get()));
    graph->InsertNeighborsById(2, Vector<InnerIdType>({1, 3}, allocator.get()));
    graph->InsertNeighborsById(3, Vector<InnerIdType>({2}, allocator.get()));

    FlattenIdDistanceProvider provider(flatten, 0);
    REQUIRE(provider.QueryDistance(1) == 1.0F);
    REQUIRE(provider.PairwiseDistance(1, 3) == 4.0F);
    REQUIRE_THROWS(provider.FactoryComputerById(0));
    provider.Prefetch(1);

    std::vector<InnerIdType> ids = {0, 1, 2, 3};
    std::vector<float> distances(count);
    provider.BatchQueryDistance(distances.data(), ids.data(), count);
    REQUIRE(distances == std::vector<float>{0.0F, 1.0F, 4.0F, 9.0F});

    InnerSearchParam search_param;
    search_param.ep = 0;
    search_param.ef = count;
    search_param.topk = count;
    search_param.search_mode = KNN_SEARCH;
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), count, allocator.get());
    auto vl = pool->TakeOne();
    BasicSearcher searcher(common);
    auto result = searcher.Search(graph, provider, vl, search_param, nullptr, nullptr);
    pool->ReturnOne(vl);
    REQUIRE(result->Size() == count);
}

TEST_CASE("Optimize SQ4", "[ut][BasicOptimizer]") {
    // avoid too much slow task logs
    fixtures::logger::LoggerReplacer _;
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);

    // data attr
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    uint32_t base_size = 1000;
    uint64_t dim = 128;
    auto quantizer_type = GENERATE("fp32", "sq4_uniform");

    // build and search attr
    uint32_t ef_search = 300;
    uint32_t k = ef_search;
    InnerIdType fixed_entry_point_id = 0;

    // data preparation
    auto base_vectors = fixtures::generate_vectors(base_size, dim, true);
    std::vector<InnerIdType> ids(base_size);
    std::iota(ids.begin(), ids.end(), 0);

    // vector data cell
    constexpr const char* param_temp = R"({{"type": "{}"}})";
    auto quantizer_param = QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(fmt::format(param_temp, quantizer_type)));
    auto io_param =
        IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(param_temp, "memory_io")));
    IndexCommonParam common;
    common.dim_ = dim;
    common.allocator_ = allocator;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;

    FlattenInterfacePtr vector_data_cell;
    if (quantizer_type == std::string("sq4_uniform")) {
        vector_data_cell = std::make_shared<
            FlattenDataCell<SQ4UniformQuantizer<vsag::MetricType::METRIC_TYPE_L2SQR>,
                            FixedLayout<MemoryIO>>>(quantizer_param, io_param, common);
    } else {
        vector_data_cell =
            std::make_shared<FlattenDataCell<FP32Quantizer<vsag::MetricType::METRIC_TYPE_L2SQR>,
                                             FixedLayout<MemoryIO>>>(
                quantizer_param, io_param, common);
    }

    vector_data_cell->Train(base_vectors.data(), base_size);
    vector_data_cell->BatchInsertVector(base_vectors.data(), base_size, ids.data());

    auto graph_data_cell = MakeRingGraph(base_size, 8);

    // pool
    auto init_size = 10;
    auto pool = std::make_shared<VisitedListPool>(
        init_size, allocator.get(), vector_data_cell->TotalCount(), allocator.get());

    // search param
    InnerSearchParam search_param;
    search_param.ep = fixed_entry_point_id;
    search_param.ef = ef_search;
    search_param.topk = k;

    // init searcher
    auto searcher = std::make_shared<BasicSearcher>(common);

    // searcher-optimizer
    searcher->SetMockParameters(graph_data_cell, vector_data_cell, pool, search_param, dim, 1000);
    SearchStatistics stats;
    auto loss_before = searcher->MockRun(stats);
    auto optimizer_searcher = std::make_shared<Optimizer<BasicSearcher>>(common);
    optimizer_searcher->RegisterParameter(RuntimeParameter(PREFETCH_DEPTH_CODE, 1, 3, 1));
    optimizer_searcher->RegisterParameter(RuntimeParameter(PREFETCH_STRIDE_CODE, 1, 3, 1));
    optimizer_searcher->RegisterParameter(RuntimeParameter(PREFETCH_STRIDE_VISIT, 1, 3, 1));
    float end2end_improvement = optimizer_searcher->Optimize(searcher);
    auto loss_after = searcher->MockRun(stats);
}

TEST_CASE("Descending RuntimeParameter restores its initial value", "[ut][BasicOptimizer]") {
    RuntimeParameter param(PREFETCH_STRIDE_CODE, 16, 1, -1);
    for (int value = 16; value >= 1; --value) {
        REQUIRE_FALSE(param.IsEnd());
        REQUIRE(param.Cur() == static_cast<float>(value));
        REQUIRE(param.Next() == static_cast<float>(value));
    }
    REQUIRE(param.IsEnd());
    REQUIRE(param.Cur() == 16.0F);
}

TEST_CASE("RuntimeParameter rejects a range against its step", "[ut][BasicOptimizer]") {
    REQUIRE_THROWS_AS(RuntimeParameter(PREFETCH_STRIDE_CODE, 1, 10, -1), VsagException);
    REQUIRE_THROWS_AS(RuntimeParameter(PREFETCH_STRIDE_CODE, 10, 1, 1), VsagException);
    REQUIRE_NOTHROW(RuntimeParameter(PREFETCH_STRIDE_CODE, 1, 10, 1));
    REQUIRE_NOTHROW(RuntimeParameter(PREFETCH_STRIDE_CODE, 10, 1, -1));
    REQUIRE_NOTHROW(RuntimeParameter(PREFETCH_STRIDE_CODE, 5, 5, -1));
}

TEST_CASE("BasicSearcher duplicate threshold keeps nearest owner",
          "[ut][BasicSearcher][duplicate]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 2;
    common.allocator_ = allocator;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;

    constexpr const char* param_temp = R"({{"type": "{}"}})";
    auto quantizer_param = QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(fmt::format(param_temp, "fp32")));
    auto io_param =
        IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(param_temp, "memory_io")));

    auto vector_data_cell = std::make_shared<
        FlattenDataCell<FP32Quantizer<vsag::MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);
    vector_data_cell->SetQuantizer(
        std::make_shared<FP32Quantizer<vsag::MetricType::METRIC_TYPE_L2SQR>>(2, allocator.get()));
    vector_data_cell->SetIO(std::make_unique<MemoryIO>(allocator.get()));

    std::vector<float> base_vectors = {0.0F, 0.0F, 0.3F, 0.0F};
    std::vector<InnerIdType> ids = {0, 1};
    vector_data_cell->Train(base_vectors.data(), ids.size());
    vector_data_cell->BatchInsertVector(base_vectors.data(), ids.size(), ids.data());

    auto graph_data_cell =
        std::make_shared<MockGraphDataCell>(std::vector<std::vector<InnerIdType>>{{1}, {0}});
    auto pool = std::make_shared<VisitedListPool>(
        1, allocator.get(), vector_data_cell->TotalCount(), allocator.get());
    auto searcher = std::make_shared<BasicSearcher>(common);

    auto run_search = [&](const std::vector<float>& query,
                          float threshold,
                          InnerIdType duplicate_query_id =
                              std::numeric_limits<InnerIdType>::max()) {
        InnerSearchParam search_param;
        search_param.ep = 0;
        search_param.ef = 2;
        search_param.topk = 2;
        search_param.find_duplicate = true;
        search_param.duplicate_query_id = duplicate_query_id;
        search_param.duplicate_distance_threshold = threshold;
        auto vl = pool->TakeOne();
        QueryContext* ctx = nullptr;
        auto result = searcher->Search(graph_data_cell,
                                       vector_data_cell,
                                       vl,
                                       query.data(),
                                       search_param,
                                       LabelTablePtr{},
                                       ctx);
        REQUIRE(result->Size() == 2);
        pool->ReturnOne(vl);
        return search_param.duplicate_id;
    };

    REQUIRE(run_search({0.12F, 0.0F}, 0.01F) == -1);
    REQUIRE(run_search({0.12F, 0.0F}, 0.02F) == 0);
    REQUIRE(run_search({0.3F, 0.0F}, 0.0F) == 1);
    // The stored query code remains authoritative when checking other candidates.
    REQUIRE(run_search({0.3F, 0.0F}, 0.0F, 0) == 0);
    REQUIRE(run_search({0.3F, 0.0F}, 0.0F, 1) == 1);
}

TEST_CASE("BasicSearcher iterator drain path handles sign and lower_bound correctly",
          "[ut][BasicSearcher][iterator]") {
    // Regression test for the iterator drain path fix:
    //   1. candidate_set Push must use -cur_dist (negative) in drain path.
    //   2. lower_bound must be initialized from top_candidates->Top() after
    //      the drain loop, not left at float::max.
    //   3. top_candidates must be trimmed to ef after drain, with discarded
    //      nodes preserved in iter_ctx for future calls.
    //
    // This test verifies the drain path runs without crash, that returned
    // distances are non-negative (the sign convention invariant), and that
    // multiple iterator calls produce a non-empty accumulated result set.

    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    uint64_t dim = 32;
    uint32_t base_size = 200;
    InnerIdType fixed_entry_point_id = 0;

    auto base_vectors = fixtures::generate_vectors(base_size, dim, true);
    std::vector<InnerIdType> ids(base_size);
    std::iota(ids.begin(), ids.end(), 0);

    auto graph_data_cell = MakeRingGraph(base_size, 8);

    constexpr const char* param_temp = R"({{"type": "{}"}})";
    auto fp32_param = QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(fmt::format(param_temp, "fp32")));
    auto io_param =
        IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(param_temp, "memory_io")));
    IndexCommonParam common;
    common.dim_ = dim;
    common.allocator_ = allocator;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;

    auto vector_data_cell = std::make_shared<
        FlattenDataCell<FP32Quantizer<vsag::MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        fp32_param, io_param, common);
    vector_data_cell->SetQuantizer(
        std::make_shared<FP32Quantizer<vsag::MetricType::METRIC_TYPE_L2SQR>>(dim, allocator.get()));
    vector_data_cell->SetIO(std::make_unique<MemoryIO>(allocator.get()));
    vector_data_cell->Train(base_vectors.data(), base_size);
    vector_data_cell->BatchInsertVector(base_vectors.data(), base_size, ids.data());

    auto pool = std::make_shared<VisitedListPool>(
        1, allocator.get(), vector_data_cell->TotalCount(), allocator.get());

    auto searcher = std::make_shared<BasicSearcher>(common);

    const uint32_t ef = 8;
    const uint32_t topk = 3;
    auto query = base_vectors.data();

    auto* iter_ctx = new IteratorFilterContext();
    iter_ctx->init(vector_data_cell->TotalCount(), ef, allocator.get());

    // First call: exercises the normal entry path
    {
        InnerSearchParam param;
        param.ep = fixed_entry_point_id;
        param.ef = ef;
        param.topk = topk;

        auto vl = pool->TakeOne();
        QueryContext* ctx = nullptr;
        auto result =
            searcher->Search(graph_data_cell, vector_data_cell, vl, query, param, iter_ctx, ctx);
        pool->ReturnOne(vl);

        REQUIRE(result != nullptr);
        // Verify distance sign invariant: top_candidates stores positive distances.
        while (result->Size() > 0) {
            auto [dist, id] = result->Top();
            REQUIRE(dist >= 0.0F);
            REQUIRE(id < base_size);
            result->Pop();
        }
    }

    iter_ctx->SetOFFFirstUsed();

    // Second call: exercises the drain path (the code path fixed by this PR).
    // Must not crash, must return valid results with positive distances.
    {
        InnerSearchParam param;
        param.ep = fixed_entry_point_id;
        param.ef = ef;
        param.topk = topk;

        auto vl = pool->TakeOne();
        QueryContext* ctx = nullptr;
        auto result =
            searcher->Search(graph_data_cell, vector_data_cell, vl, query, param, iter_ctx, ctx);
        pool->ReturnOne(vl);

        REQUIRE(result != nullptr);
        uint32_t count = 0;
        while (result->Size() > 0) {
            auto [dist, id] = result->Top();
            REQUIRE(dist >= 0.0F);  // sign invariant
            REQUIRE(id < base_size);
            count++;
            result->Pop();
        }
        // The drain path must produce at least one candidate (otherwise the
        // fix was not exercised — iter_ctx should have stored some nodes).
        REQUIRE(count > 0);
    }

    delete iter_ctx;
}

TEST_CASE("BasicSearcher traverses through a non-finite-distance bridge",
          "[ut][BasicSearcher][nonfinite][distance_early_stop]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    constexpr const char* param_temp = R"({{"type": "{}"}})";
    auto quantizer_param = QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(fmt::format(param_temp, "fp32")));
    auto io_param =
        IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(param_temp, "memory_io")));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);
    flatten->SetQuantizer(
        std::make_shared<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>>(1, allocator.get()));
    flatten->SetIO(std::make_unique<MemoryIO>(allocator.get()));
    const auto bridge_distance =
        GENERATE(std::numeric_limits<float>::max(), std::numeric_limits<float>::quiet_NaN());
    std::vector<float> vectors = {
        10.0F, bridge_distance, bridge_distance, bridge_distance, bridge_distance, 1.0F};
    std::vector<InnerIdType> ids = {0, 1, 2, 3, 4, 5};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());

    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1}, {2}, {3}, {4}, {5}, {}});
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), ids.size(), allocator.get());
    InnerSearchParam param;
    param.ep = 0;
    param.ef = 2;
    param.topk = 2;
    param.rerank_topk = 2;
    const bool early_stop = GENERATE(false, true);
    float query = 0.0F;
    auto vl = pool->TakeOne();
    QueryContext early_stop_ctx;
    early_stop_ctx.distance_early_stop_alpha = 1.0F;
    auto result = BasicSearcher(common).Search(
        graph, flatten, vl, &query, param, LabelTablePtr{}, early_stop ? &early_stop_ctx : nullptr);
    pool->ReturnOne(vl);

    REQUIRE(result->Size() <= param.ef);
    bool found_target = false;
    while (not result->Empty()) {
        found_target = found_target or result->Top().second == 5;
        result->Pop();
    }
    REQUIRE(found_target);
}

TEST_CASE("BasicSearcher expands finite entrypoint aliases without graph edges",
          "[ut][BasicSearcher][duplicate_entrypoint]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto quantizer =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer, io, common);
    flatten->SetQuantizer(
        std::make_shared<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>>(1, allocator.get()));
    flatten->SetIO(std::make_unique<MemoryIO>(allocator.get()));
    std::vector<float> vectors = {2.0F, 2.0F, 2.0F};
    std::vector<InnerIdType> ids = {0, 1, 2};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());
    auto graph =
        std::make_shared<MockGraphDataCell>(std::vector<std::vector<InnerIdType>>{{}, {}, {}});
    auto tracker = std::make_shared<DenseDuplicateTracker>(allocator.get());
    tracker->Resize(ids.size());
    graph->SetDuplicateTracker(tracker);
    graph->SetDuplicateId(0, 1);
    graph->SetDuplicateId(0, 2);
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), ids.size(), allocator.get());
    const auto mode = GENERATE(KNN_SEARCH, RANGE_SEARCH);
    const auto consider_duplicate = GENERATE(false, true);
    const auto filtered = GENERATE(false, true);
    const auto radius = GENERATE(3.0F, 4.0F);
    CAPTURE(mode, consider_duplicate, filtered, radius);
    InnerSearchParam param;
    param.ep = 0;
    param.ef = ids.size();
    param.topk = ids.size();
    param.radius = radius;
    param.search_mode = mode;
    param.consider_duplicate = consider_duplicate;
    if (filtered) {
        // Excluding the representative must not exclude its eligible aliases.
        param.is_inner_id_allowed =
            std::make_shared<BlackListFilter>([](LabelType id) { return id == 0; });
    }
    float query = 0.0F;
    auto vl = pool->TakeOne();
    QueryContext* ctx = nullptr;
    auto result =
        BasicSearcher(common).Search(graph, flatten, vl, &query, param, LabelTablePtr{}, ctx);
    pool->ReturnOne(vl);
    std::set<InnerIdType> expected;
    if (mode == KNN_SEARCH || radius >= 4.0F) {
        if (!filtered) {
            expected.insert(0);
        }
        if (consider_duplicate) {
            expected.insert(1);
            expected.insert(2);
        }
    }
    REQUIRE(result->Size() == expected.size());
    std::set<InnerIdType> actual;
    while (!result->Empty()) {
        REQUIRE(result->Top().first == 4.0F);
        actual.insert(result->Top().second);
        result->Pop();
    }
    REQUIRE(actual == expected);
}

namespace {

FlattenInterfacePtr
make_tiny_1d_flatten(const std::shared_ptr<Allocator>& allocator,
                     const std::vector<float>& vectors) {
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto quantizer =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer, io, common);
    flatten->SetQuantizer(
        std::make_shared<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>>(1, allocator.get()));
    flatten->SetIO(std::make_unique<MemoryIO>(allocator.get()));
    std::vector<InnerIdType> ids(vectors.size());
    std::iota(ids.begin(), ids.end(), 0);
    flatten->Train(vectors.data(), static_cast<int64_t>(vectors.size()));
    flatten->BatchInsertVector(vectors.data(), static_cast<int64_t>(vectors.size()), ids.data());
    return flatten;
}

class StubAttrExecutor final : public Executor {
public:
    StubAttrExecutor(Allocator* allocator,
                     const AttrInvertedInterfacePtr& attr_index,
                     Filter* filter)
        : Executor(allocator, nullptr, attr_index), raw_filter_(filter) {
    }

    Filter*
    Run(BucketIdType /*bucket_id*/) override {
        return raw_filter_;
    }

private:
    Filter* raw_filter_{nullptr};
};

class CustomGraphDistanceProvider final : public DistanceProviderForGraph {
public:
    explicit CustomGraphDistanceProvider(std::vector<float> dists, std::vector<bool> valid = {})
        : dists_(std::move(dists)), valid_(std::move(valid)) {
    }

    [[nodiscard]] float
    QueryDistance(InnerIdType id, QueryContext* /*ctx*/) const override {
        return dists_[id];
    }

    [[nodiscard]] float
    PairwiseDistance(InnerIdType /*id1*/,
                     InnerIdType /*id2*/,
                     const ComputerInterfacePtr& /*computer*/) const override {
        return 0.0F;
    }

    [[nodiscard]] ComputerInterfacePtr
    FactoryComputerById(InnerIdType /*id*/) const override {
        return nullptr;
    }

    [[nodiscard]] bool
    IsValid(InnerIdType id) const override {
        return valid_.empty() ? true : valid_[id];
    }

private:
    std::vector<float> dists_;
    std::vector<bool> valid_;
};

}  // namespace

TEST_CASE("BasicSearcher LabelTable overload covers custom distance, duplicates, and errors",
          "[ut][BasicSearcher][custom_distance]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto label_table = std::make_shared<LabelTable>(allocator.get());
    for (InnerIdType i = 0; i < 8; ++i) {
        label_table->Insert(i, static_cast<LabelType>(100 + i));
    }

    // Graph nodes 0..3 form a small graph; nodes 4..7 are duplicates of 0 and 1.
    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2}, {0, 2, 3}, {1, 3}, {2}, {}, {}, {}, {}});
    auto tracker = std::make_shared<DenseDuplicateTracker>(allocator.get());
    tracker->Resize(8);
    graph->SetDuplicateTracker(tracker);
    graph->SetDuplicateId(0, 4);
    graph->SetDuplicateId(0, 5);
    graph->SetDuplicateId(1, 6);
    graph->SetDuplicateId(1, 7);

    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), 8, allocator.get());
    BasicSearcher searcher(allocator.get());

    const std::vector<float> label_scores = {5.0F, 1.0F, 3.0F, 2.0F, 0.5F, 6.0F, 0.25F, 4.0F};
    auto make_dist_func = [&](bool inject_nan = false) -> SearchDistanceBatchFunc {
        return [&, inject_nan](const int64_t* labels, uint64_t count, float* scores) {
            for (uint64_t i = 0; i < count; ++i) {
                if (inject_nan) {
                    scores[i] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    scores[i] = label_scores[static_cast<uint64_t>(labels[i] - 100)];
                }
            }
        };
    };

    SECTION("Custom distance works with null flatten, duplicates, reasoning, and stats") {
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 3;
        param.topk = 3;
        param.consider_duplicate = true;
        param.distance_batch_size = 1;
        param.distance_batch_func = make_dist_func(false);

        SearchStatistics stats;
        ReasoningContext reasoning(allocator.get());
        Vector<int64_t> expected_labels({100, 101, 104, 106}, allocator.get());
        UnorderedMap<int64_t, InnerIdType> map(allocator.get());
        for (InnerIdType i = 0; i < 8; ++i) {
            map[100 + i] = i;
        }
        reasoning.InitializeExpectedTargets(expected_labels, map);
        QueryContext ctx{.alloc = allocator.get(), .stats = &stats, .reasoning_ctx = &reasoning};

        auto vl = pool->TakeOne();
        auto res = searcher.Search(graph, nullptr, vl, nullptr, param, label_table, &ctx);
        pool->ReturnOne(vl);
        REQUIRE(res->Size() == 3);
        REQUIRE(stats.dist_cmp.load() > 0);
        std::set<InnerIdType> top_ids;
        while (!res->Empty()) {
            top_ids.insert(res->Top().second);
            res->Pop();
        }
        REQUIRE(top_ids == std::set<InnerIdType>{1, 4, 6});
    }

    SECTION("Custom distance rejects null label_table, zero batch size, and non-finite scores") {
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 2;
        param.topk = 2;
        param.distance_batch_func = make_dist_func(false);
        param.distance_batch_size = 2;

        auto vl = pool->TakeOne();
        REQUIRE_THROWS_AS(
            searcher.Search(graph, nullptr, vl, nullptr, param, LabelTablePtr{}, nullptr),
            VsagException);
        pool->ReturnOne(vl);

        param.distance_batch_size = 0;
        vl = pool->TakeOne();
        REQUIRE_THROWS_AS(searcher.Search(graph, nullptr, vl, nullptr, param, label_table, nullptr),
                          VsagException);
        pool->ReturnOne(vl);

        param.distance_batch_size = 2;
        param.distance_batch_func = make_dist_func(true);
        vl = pool->TakeOne();
        REQUIRE_THROWS_AS(searcher.Search(graph, nullptr, vl, nullptr, param, label_table, nullptr),
                          VsagException);
        pool->ReturnOne(vl);
    }
}

TEST_CASE("BasicSearcher covers executors, timeout, hops_limit, range limit, rescue, and mutex",
          "[ut][BasicSearcher][controls]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    const std::vector<float> vectors = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F};
    auto flatten = make_tiny_1d_flatten(allocator, vectors);
    auto graph = std::make_shared<MockGraphDataCell>(std::vector<std::vector<InnerIdType>>{
        {1, 2, 3}, {2, 4}, {3, 5}, {4, 6}, {5, 7}, {6}, {7}, {}});
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), 8, allocator.get());
    BasicSearcher searcher(common);
    float query = 0.0F;

    SECTION("SearchWithPresetComputer supports KNN and RANGE_SEARCH with range_search_limit_size") {
        auto computer = flatten->FactoryComputer(&query);

        InnerSearchParam knn_param;
        knn_param.ep = 0;
        knn_param.ef = 8;
        knn_param.topk = 3;
        knn_param.search_mode = KNN_SEARCH;
        auto vl = pool->TakeOne();
        auto knn_res = searcher.SearchWithPresetComputer(
            graph, flatten, vl, &query, knn_param, LabelTablePtr{}, nullptr, nullptr, computer);
        pool->ReturnOne(vl);
        REQUIRE(knn_res->Size() == 3);

        InnerSearchParam range_param;
        range_param.ep = 0;
        range_param.ef = 8;
        range_param.radius = 25.0F;
        range_param.range_search_limit_size = 2;
        range_param.search_mode = RANGE_SEARCH;
        vl = pool->TakeOne();
        auto range_res = searcher.SearchWithPresetComputer(
            graph, flatten, vl, &query, range_param, LabelTablePtr{}, nullptr, nullptr, computer);
        pool->ReturnOne(vl);
        REQUIRE(range_res->Size() == 2);
    }

    SECTION("Executor attribute filter rejects matching nodes and logs reasoning events") {
        auto attr_index = AttributeInvertedInterface::MakeInstance(allocator.get(), false);
        BlackListFilter attr_filter([](LabelType id) -> bool { return id % 2 == 1; });
        auto exec = std::make_shared<StubAttrExecutor>(allocator.get(), attr_index, &attr_filter);

        InnerSearchParam param;
        param.ep = 0;
        param.ef = 8;
        param.topk = 8;
        param.executors.push_back(exec);

        ReasoningContext reasoning(allocator.get());
        Vector<int64_t> expected({0, 1, 2}, allocator.get());
        UnorderedMap<int64_t, InnerIdType> map(allocator.get());
        map[0] = 0;
        map[1] = 1;
        map[2] = 2;
        reasoning.InitializeExpectedTargets(expected, map);
        QueryContext ctx{.alloc = allocator.get(), .reasoning_ctx = &reasoning};

        auto vl = pool->TakeOne();
        auto res = searcher.Search(graph, flatten, vl, &query, param, LabelTablePtr{}, &ctx);
        pool->ReturnOne(vl);
        std::set<InnerIdType> ids;
        while (!res->Empty()) {
            ids.insert(res->Top().second);
            res->Pop();
        }
        REQUIRE(ids == std::set<InnerIdType>{0, 2, 4, 6});
    }

    SECTION("Timeout and hops_limit set stats and reasoning termination") {
        // Timeout
        {
            double elapsed = 0.0;
            auto timer = std::make_shared<Timer>(&elapsed);
            timer->SetThreshold(-1.0);
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 8;
            param.topk = 4;
            param.time_cost = timer;
            SearchStatistics stats;
            ReasoningContext reasoning(allocator.get());
            QueryContext ctx{
                .alloc = allocator.get(), .stats = &stats, .reasoning_ctx = &reasoning};

            auto vl = pool->TakeOne();
            auto res = searcher.Search(graph, flatten, vl, &query, param, LabelTablePtr{}, &ctx);
            pool->ReturnOne(vl);
            REQUIRE(stats.is_timeout.load());
            REQUIRE(reasoning.termination_ == ReasoningTermination::kTimeout);
            REQUIRE(res->Size() >= 1);
        }

        // Hops limit
        {
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 8;
            param.topk = 4;
            param.hops_limit = 1;
            ReasoningContext reasoning(allocator.get());
            QueryContext ctx{.alloc = allocator.get(), .reasoning_ctx = &reasoning};

            auto vl = pool->TakeOne();
            auto res = searcher.Search(graph, flatten, vl, &query, param, LabelTablePtr{}, &ctx);
            pool->ReturnOne(vl);
            REQUIRE(reasoning.termination_ == ReasoningTermination::kHopsLimitReached);
            REQUIRE(res->Size() == 1);
        }
    }

    SECTION("rescue_deferred expands deferred bridge nodes to reach eligible targets") {
        // Chain: 0 -> {1, 2}, 1 -> {}, 2 -> {3}, 3 -> {}
        // Valid only: node 3. With skip_ratio=0 and valid_ratio=0, node 1 is visited (first
        // neighbor), node 2 is deferred, then rescued when candidate_set runs dry, reaching 3.
        auto bridge_graph = std::make_shared<MockGraphDataCell>(
            std::vector<std::vector<InnerIdType>>{{1, 2}, {}, {3}, {}});
        auto bridge_flatten = make_tiny_1d_flatten(allocator, {0.0F, 1.0F, 2.0F, 3.0F});
        auto bridge_pool =
            std::make_shared<VisitedListPool>(1, allocator.get(), 4, allocator.get());

        class ZeroRatioFilter final : public Filter {
        public:
            [[nodiscard]] bool
            CheckValid(int64_t id) const override {
                return id == 3;
            }
            [[nodiscard]] float
            ValidRatio() const override {
                return 0.0F;
            }
        };

        InnerSearchParam param;
        param.ep = 0;
        param.ef = 4;
        param.topk = 2;
        param.min_results = 1;
        param.skip_ratio = 0.0F;
        param.skip_strategy_type = FilterSearchSkipStrategyType::DETERMINISTIC_ACCUMULATIVE;
        param.is_inner_id_allowed = std::make_shared<ZeroRatioFilter>();

        auto vl = bridge_pool->TakeOne();
        auto res = searcher.Search(
            bridge_graph, bridge_flatten, vl, &query, param, LabelTablePtr{}, nullptr);
        bridge_pool->ReturnOne(vl);
        REQUIRE(res->Size() == 1);
        REQUIRE(res->Top().second == 3);
    }

    SECTION("SetMutexArray and SetRuntimeParameters(PREFETCH_STRIDE_VISIT) work") {
        auto mutexes = std::make_shared<PointsMutex>(8, allocator.get());
        searcher.SetMutexArray(mutexes);

        InnerSearchParam param;
        param.ep = 0;
        param.ef = 8;
        param.topk = 3;
        searcher.SetMockParameters(graph, flatten, pool, param, 1, 2);

        UnorderedMap<std::string, float> runtime_params(allocator.get());
        runtime_params[PREFETCH_STRIDE_VISIT] = 2.0F;
        REQUIRE(searcher.SetRuntimeParameters(runtime_params));

        auto vl = pool->TakeOne();
        auto res = searcher.Search(graph, flatten, vl, &query, param, LabelTablePtr{}, nullptr);
        pool->ReturnOne(vl);
        REQUIRE(res->Size() == 3);
        searcher.SetMutexArray(nullptr);
    }
}

TEST_CASE("BasicSearcher DistanceProviderForGraph overload covers filters, non-finite, and range",
          "[ut][BasicSearcher][DistanceProvider]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    BasicSearcher searcher(allocator.get());
    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2, 3}, {2, 4}, {3, 5}, {4, 5}, {5}, {}});
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), 6, allocator.get());

    SECTION("Null graph or null vl returns empty heap") {
        CustomGraphDistanceProvider provider({0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F});
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 4;
        param.topk = 2;
        auto vl = pool->TakeOne();
        REQUIRE(searcher.Search(nullptr, provider, vl, param, nullptr, nullptr)->Empty());
        REQUIRE(searcher.Search(graph, provider, nullptr, param, nullptr, nullptr)->Empty());
        pool->ReturnOne(vl);
    }

    SECTION("KNN with attr_filter, invalid nodes, non-finite distance, hops_limit, and reasoning") {
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        CustomGraphDistanceProvider provider({10.0F, nan_val, 2.0F, 1.0F, 3.0F, 0.5F},
                                             {true, true, true, false, true, true});
        BlackListFilter attr_filter([](LabelType id) -> bool { return id == 0 || id == 4; });

        ReasoningContext reasoning(allocator.get());
        Vector<int64_t> expected({0, 1, 2, 4, 5}, allocator.get());
        UnorderedMap<int64_t, InnerIdType> map(allocator.get());
        for (InnerIdType i = 0; i < 6; ++i) {
            map[i] = i;
        }
        reasoning.InitializeExpectedTargets(expected, map);
        SearchStatistics stats;
        QueryContext ctx{.alloc = allocator.get(), .stats = &stats, .reasoning_ctx = &reasoning};

        InnerSearchParam param;
        param.ep = 0;
        param.ef = 2;
        param.topk = 2;
        param.search_mode = KNN_SEARCH;

        auto vl = pool->TakeOne();
        auto res = searcher.Search(graph, provider, vl, param, &attr_filter, &ctx);
        pool->ReturnOne(vl);
        REQUIRE(res->Size() <= 2);
        REQUIRE(stats.dist_cmp.load() > 0);
        REQUIRE(stats.hops.load() > 0);

        // hops_limit stops traversal early
        param.hops_limit = 1;
        vl = pool->TakeOne();
        auto limited = searcher.Search(graph, provider, vl, param, nullptr, &ctx);
        pool->ReturnOne(vl);
        REQUIRE(limited->Size() == 1);
    }

    SECTION("RANGE_SEARCH with ep outside radius, non-finite distance, and limit size") {
        const float inf_val = std::numeric_limits<float>::infinity();
        CustomGraphDistanceProvider provider({10.0F, inf_val, 1.0F, 2.0F, 3.0F, 4.0F});
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 6;
        param.radius = 3.5F;
        param.range_search_limit_size = 2;
        param.search_mode = RANGE_SEARCH;

        auto vl = pool->TakeOne();
        auto res = searcher.Search(graph, provider, vl, param, nullptr, nullptr);
        pool->ReturnOne(vl);
        REQUIRE(res->Size() == 2);
        while (!res->Empty()) {
            REQUIRE(res->Top().first <= param.radius + THRESHOLD_ERROR);
            res->Pop();
        }
    }
}

TEST_CASE("BasicSearcher IteratorFilterContext overload covers empty, rescue, hops, and non-finite",
          "[ut][BasicSearcher][iterator]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    BasicSearcher searcher(allocator.get());
    float query = 0.0F;

    SECTION("Null graph/flatten and empty non-first iterator return empty heap") {
        auto flatten = make_tiny_1d_flatten(allocator, {0.0F, 1.0F, 2.0F});
        auto graph = std::make_shared<MockGraphDataCell>(
            std::vector<std::vector<InnerIdType>>{{1, 2}, {2}, {}});
        auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), 3, allocator.get());

        IteratorFilterContext iter_ctx;
        iter_ctx.init(3, 2, allocator.get());
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 2;
        param.topk = 2;

        auto vl = pool->TakeOne();
        REQUIRE(searcher.Search(nullptr, flatten, vl, &query, param, &iter_ctx, nullptr)->Empty());
        REQUIRE(searcher.Search(graph, nullptr, vl, &query, param, &iter_ctx, nullptr)->Empty());

        iter_ctx.SetOFFFirstUsed();
        REQUIRE(iter_ctx.Empty());
        REQUIRE(searcher.Search(graph, flatten, vl, &query, param, &iter_ctx, nullptr)->Empty());
        pool->ReturnOne(vl);
    }

    SECTION("rescue_deferred, hops_limit, and non-finite bridge work with IteratorFilterContext") {
        const float nan_val = std::numeric_limits<float>::quiet_NaN();
        auto flatten = make_tiny_1d_flatten(allocator, {0.0F, nan_val, 2.0F, 3.0F, 4.0F});
        auto graph = std::make_shared<MockGraphDataCell>(
            std::vector<std::vector<InnerIdType>>{{1, 2}, {3}, {4}, {4}, {}});
        auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), 5, allocator.get());

        // Non-finite bridge + hops_limit
        {
            IteratorFilterContext iter_ctx;
            iter_ctx.init(5, 2, allocator.get());
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 2;
            param.topk = 2;
            param.hops_limit = 3;
            ReasoningContext reasoning(allocator.get());
            QueryContext ctx{.alloc = allocator.get(), .reasoning_ctx = &reasoning};

            auto vl = pool->TakeOne();
            auto res = searcher.Search(graph, flatten, vl, &query, param, &iter_ctx, &ctx);
            pool->ReturnOne(vl);
            REQUIRE(res->Size() <= 2);
        }

        // rescue_deferred on iterator overload
        {
            auto bridge_flatten = make_tiny_1d_flatten(allocator, {0.0F, 1.0F, 2.0F, 3.0F});
            auto bridge_graph = std::make_shared<MockGraphDataCell>(
                std::vector<std::vector<InnerIdType>>{{1, 2}, {}, {3}, {}});
            auto bridge_pool =
                std::make_shared<VisitedListPool>(1, allocator.get(), 4, allocator.get());

            class Target3Filter final : public Filter {
            public:
                [[nodiscard]] bool
                CheckValid(int64_t id) const override {
                    return id == 3;
                }
                [[nodiscard]] float
                ValidRatio() const override {
                    return 0.0F;
                }
            };

            IteratorFilterContext iter_ctx;
            iter_ctx.init(4, 4, allocator.get());
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 4;
            param.topk = 2;
            param.min_results = 1;
            param.skip_ratio = 0.0F;
            param.skip_strategy_type = FilterSearchSkipStrategyType::DETERMINISTIC_ACCUMULATIVE;
            param.is_inner_id_allowed = std::make_shared<Target3Filter>();

            auto vl = bridge_pool->TakeOne();
            auto res = searcher.Search(
                bridge_graph, bridge_flatten, vl, &query, param, &iter_ctx, nullptr);
            bridge_pool->ReturnOne(vl);
            REQUIRE(res->Size() == 1);
            REQUIRE(res->Top().second == 3);
        }
    }
}

TEST_CASE("BasicSearcher PathSeer filters layer-zero neighbors", "[ut][BasicSearcher][pathseer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    BasicSearcher searcher(allocator.get());
    InnerSearchParam param;
    param.use_pathseer = true;
    param.ep = 0;
    SearchStatistics stats;
    ReasoningContext reasoning(allocator.get());
    QueryContext ctx{.alloc = allocator.get(), .stats = &stats, .reasoning_ctx = &reasoning};
    auto search = [&](const std::vector<float>& points,
                      const std::vector<std::vector<InnerIdType>>& neighbors,
                      const std::set<LabelType>& allowed) {
        auto graph = std::make_shared<MockGraphDataCell>(neighbors);
        auto flatten = make_tiny_1d_flatten(allocator, points);
        auto visited = std::make_shared<VisitedList>(points.size(), allocator.get());
        param.is_inner_id_allowed = std::make_shared<BlackListFilter>(
            [allowed](LabelType id) { return allowed.count(id) == 0; });
        const float query = 0.0F;
        auto result =
            searcher.Search(graph, flatten, visited, &query, param, LabelTablePtr{}, &ctx);
        std::set<InnerIdType> ids;
        while (not result->Empty()) {
            REQUIRE(ids.insert(result->Top().second).second);
            result->Pop();
        }
        return ids;
    };

    SECTION("a skipped non-member remains reachable from a matching parent") {
        // With the result heap already full, 1 -> 3 must be skipped. Visiting 3 through
        // 2 -> 3 on the next hop is the only way to reach the nearest matching node 4.
        param.ef = 1;
        param.topk = 1;
        Vector<int64_t> labels(allocator.get());
        labels.push_back(3);
        UnorderedMap<int64_t, InnerIdType> mapping(allocator.get());
        mapping[3] = 3;
        reasoning.InitializeExpectedTargets(labels, mapping);
        const auto ids = search({5, 3, 4, 2, 1}, {{1, 2}, {3}, {3}, {4}, {}}, {0, 2, 4});
        REQUIRE(ids == std::set<InnerIdType>{4});
        REQUIRE(reasoning.expected_traces_.at(3).visited_at_hop == 3);
    }

    SECTION("the second-hop budget counts inspected slots including visited IDs") {
        // Only expand 0. The first neighbor's list exhausts the two-slot budget with
        // the already visited entry point and member 3. Closer member 4 must wait.
        param.ef = 2;
        param.topk = 2;
        param.hops_limit = 2;
        const auto ids = search({5, 3, 4, 2, 1}, {{1, 2}, {0, 3}, {4}, {}, {}}, {3, 4});
        REQUIRE(ids == std::set<InnerIdType>{3});
        REQUIRE(stats.dist_cmp.load() == 4);
    }

    SECTION("second-hop candidates are filtered and scored at most once") {
        param.ef = 3;
        param.topk = 3;
        param.hops_limit = 2;
        const auto ids = search({6, 5, 4, 3, 2, 1}, {{1, 2, 3}, {4}, {4}, {5}, {}, {}}, {4});
        REQUIRE(ids == std::set<InnerIdType>{4});
        REQUIRE(stats.dist_cmp.load() == 5);
    }

    SECTION("one-hop traversal crosses rejected bridges when fewer than k nodes match") {
        param.ef = 8;
        param.min_results = 4;
        param.topk = 4;
        const bool known_count = GENERATE(false, true);
        CAPTURE(known_count);
        if (known_count) {
            param.pathseer_valid_count = 2;
        }
        // At 0 and 3, the list of node 1 spends the entire two-hop budget on visited
        // nodes. Finding the other match requires following the rejected chain 2 -> 3 -> 4.
        const auto ids = search({0, 1, 2, 3, 4, 5}, {{1, 2}, {0, 2}, {3}, {1, 4}, {5}, {}}, {0, 5});
        REQUIRE(ids == std::set<InnerIdType>{0, 5});
    }

    SECTION("a known eligible count below ef allows distance termination") {
        param.ef = 8;
        param.topk = 2;
        param.pathseer_valid_count = 2;
        const auto ids =
            search({0, 1, 2, 3, 4, 5, 6, 7}, {{1}, {2}, {3}, {4}, {5}, {6}, {7}, {}}, {0, 1});
        REQUIRE(ids == std::set<InnerIdType>{0, 1});
        REQUIRE(reasoning.termination_ == ReasoningTermination::kLowerBoundReached);
        REQUIRE(stats.dist_cmp.load() == 3);
    }
}
