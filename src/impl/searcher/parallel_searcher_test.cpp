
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

#include "parallel_searcher.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

#include "attr/executor/executor.h"
#include "datacell/duplicate_interface.h"
#include "impl/reasoning/reasoning_context.h"
#include "searcher_test.h"
#include "unittest.h"
#include "utils/float_utils.h"
#include "utils/lock_strategy.h"

using namespace vsag;

namespace {

// Serial and thread-chunked searches evaluate distances through different kernels, so release
// builds (-ffast-math, AVX512) can differ by one ULP. Compare per ID with a relative tolerance;
// ordered sets are not walked directly because near-equal distances may swap order.
void
RequireSameResults(const std::set<std::pair<float, InnerIdType>>& actual,
                   const std::set<std::pair<float, InnerIdType>>& expected) {
    REQUIRE(actual.size() == expected.size());
    std::map<InnerIdType, float> actual_by_id;
    std::map<InnerIdType, float> expected_by_id;
    for (const auto& [distance, id] : actual) {
        actual_by_id[id] = distance;
    }
    for (const auto& [distance, id] : expected) {
        expected_by_id[id] = distance;
    }
    REQUIRE(actual_by_id.size() == expected_by_id.size());
    auto actual_it = actual_by_id.begin();
    for (const auto& [id, expected_distance] : expected_by_id) {
        CAPTURE(id);
        REQUIRE(actual_it != actual_by_id.end());
        REQUIRE(actual_it->first == id);
        const float actual_distance = actual_it->second;
        CAPTURE(actual_distance, expected_distance);
        // Exact matches (including equal infinities) pass first. Otherwise both values must be
        // finite (bit check, since std::isfinite folds under -ffast-math) and within tolerance.
        if (actual_distance != expected_distance) {
            REQUIRE(IsFiniteFloatBits(actual_distance));
            REQUIRE(IsFiniteFloatBits(expected_distance));
            const float scale =
                std::max({1.0F, std::abs(actual_distance), std::abs(expected_distance)});
            REQUIRE(std::abs(actual_distance - expected_distance) <= 1e-5F * scale);
        }
        ++actual_it;
    }
}

}  // namespace

TEST_CASE("ParallelSearcher matches BasicSearcher on a generic graph",
          "[ut][ParallelSearcher][regression]") {
    constexpr uint32_t base_size = 200;
    constexpr uint64_t dim = 32;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto base_vectors = fixtures::generate_vectors(base_size, dim, true);
    std::vector<InnerIdType> ids(base_size);
    std::iota(ids.begin(), ids.end(), 0);

    IndexCommonParam common;
    common.dim_ = dim;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    constexpr const char* param_template = R"({{"type": "{}"}})";
    auto quantizer_param = QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(fmt::format(param_template, "fp32")));
    auto io_param = IOParameter::GetIOParameterByJson(
        JsonType::Parse(fmt::format(param_template, "memory_io")));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);
    flatten->Train(base_vectors.data(), base_size);
    flatten->BatchInsertVector(base_vectors.data(), base_size, ids.data());

    auto pool = std::make_shared<VisitedListPool>(
        2, allocator.get(), flatten->TotalCount(), allocator.get());
    // Reserve enough workers for every requested parallelism in this regression.
    auto executor = std::make_shared<SafeThreadPool>(std::make_shared<DefaultThreadPool>(8));
    auto parallel = std::make_shared<ParallelSearcher>(common, executor);
    auto basic = std::make_shared<BasicSearcher>(common);

    InnerSearchParam search_param;
    search_param.ep = 0;
    search_param.ef = 40;
    search_param.topk = 20;
    search_param.parallel_search_thread_count = 4;

    auto run_search = [&](const auto& searcher, const GraphInterfacePtr& graph) {
        auto visited_list = pool->TakeOne();
        QueryContext* context = nullptr;
        auto result = searcher->Search(graph,
                                       flatten,
                                       visited_list,
                                       base_vectors.data(),
                                       search_param,
                                       LabelTablePtr{},
                                       context);
        pool->ReturnOne(visited_list);
        std::set<std::pair<float, InnerIdType>> values;
        while (not result->Empty()) {
            values.insert(result->Top());
            result->Pop();
        }
        return values;
    };

    // Repeated batches exercise reuse of the worker completion counter (#3225).
    // Compare each component explicitly so ARM failures retain the differing ID/distance.
    for (const auto& graph : {MakeRingGraph(base_size, 8), MakeIrregularGraph(base_size)}) {
        const auto expected = run_search(basic, graph);
        for (const int64_t threads : {1, 2, 4, 8}) {
            search_param.parallel_search_thread_count = threads;
            for (uint64_t repeat = 0; repeat < 16; ++repeat) {
                CAPTURE(threads, repeat, graph->MaximumDegree());
                const auto actual = run_search(parallel, graph);
                RequireSameResults(actual, expected);
            }
        }
    }
    search_param.parallel_search_thread_count = 4;

    SECTION("a missing executor is valid only for serial search") {
        const auto graph = MakeRingGraph(base_size, 8);
        auto no_executor = std::make_shared<ParallelSearcher>(common, nullptr);
        auto serial_param = search_param;
        serial_param.parallel_search_thread_count = 1;

        auto visited_list = pool->TakeOne();
        auto serial_result =
            no_executor->Search(graph, flatten, visited_list, base_vectors.data(), serial_param);
        pool->ReturnOne(visited_list);
        REQUIRE(not serial_result->Empty());

        for (const int64_t invalid_parallelism : {0, -1}) {
            auto invalid_param = search_param;
            invalid_param.parallel_search_thread_count = invalid_parallelism;
            visited_list = pool->TakeOne();
            REQUIRE_THROWS_AS(no_executor->Search(
                                  graph, flatten, visited_list, base_vectors.data(), invalid_param),
                              VsagException);
            pool->ReturnOne(visited_list);
        }

        visited_list = pool->TakeOne();
        auto missing_flatten =
            no_executor->Search(graph, nullptr, visited_list, base_vectors.data(), search_param);
        pool->ReturnOne(visited_list);
        REQUIRE(missing_flatten->Empty());

        visited_list = pool->TakeOne();
        auto missing_graph =
            no_executor->Search(nullptr, flatten, visited_list, base_vectors.data(), search_param);
        pool->ReturnOne(visited_list);
        REQUIRE(missing_graph->Empty());

        visited_list = pool->TakeOne();
        REQUIRE_THROWS_AS(
            no_executor->Search(graph, flatten, visited_list, base_vectors.data(), search_param),
            VsagException);
        pool->ReturnOne(visited_list);
    }

    auto visited_list = pool->TakeOne();
    auto empty_result =
        parallel->Search(nullptr, flatten, visited_list, base_vectors.data(), search_param);
    pool->ReturnOne(visited_list);
    REQUIRE(empty_result->Empty());
}

TEST_CASE("ParallelSearcher traverses through a non-finite-distance bridge",
          "[ut][ParallelSearcher][nonfinite]") {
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
    param.parallel_search_thread_count = 2;
    float query = 0.0F;
    auto vl = pool->TakeOne();
    auto result = ParallelSearcher(common, SafeThreadPool::FactoryDefaultThreadPool())
                      .Search(graph, flatten, vl, &query, param);
    pool->ReturnOne(vl);

    REQUIRE(result->Size() <= param.ef);
    bool found_target = false;
    while (not result->Empty()) {
        found_target = found_target or result->Top().second == 5;
        result->Pop();
    }
    REQUIRE(found_target);
}

TEST_CASE("ParallelSearcher publishes legacy statistics", "[ut][ParallelSearcher][statistics]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto quantizer_param =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);
    const std::vector<float> vectors{1.0F, 2.0F};
    std::vector<InnerIdType> ids{0, 1};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());
    auto graph =
        std::make_shared<MockGraphDataCell>(std::vector<std::vector<InnerIdType>>{{1}, {0}});
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), ids.size(), allocator.get());
    InnerSearchParam param;
    param.ep = 0;
    param.ef = 2;
    param.topk = 2;
    param.parallel_search_thread_count = GENERATE(1, 2);
    SearchStatistics stats;
    QueryContext context;
    context.stats = &stats;
    float query = 0.0F;
    auto visited = pool->TakeOne();
    auto result = ParallelSearcher(common, SafeThreadPool::FactoryDefaultThreadPool())
                      .Search(graph, flatten, visited, &query, param, LabelTablePtr{}, &context);
    pool->ReturnOne(visited);
    REQUIRE(result->Size() == 2);
    CHECK(stats.dist_cmp.load() == 1);
    CHECK(stats.hops.load() == 2);
    CHECK(stats.distance_evaluations.load() == 2);
    CHECK(stats
              .distance_evaluations_by_phase[static_cast<uint64_t>(
                  DistanceEvaluationPhase::APPROXIMATE)]
              .load() == 2);
}

TEST_CASE("ParallelSearcher distance early stop matches BasicSearcher",
          "[ut][ParallelSearcher][distance_early_stop]") {
    constexpr uint32_t base_size = 200;
    constexpr uint64_t dim = 32;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto base_vectors = fixtures::generate_vectors(base_size, dim, true);
    std::vector<InnerIdType> ids(base_size);
    std::iota(ids.begin(), ids.end(), 0);

    IndexCommonParam common;
    common.dim_ = dim;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto quantizer_param =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);
    flatten->Train(base_vectors.data(), base_size);
    flatten->BatchInsertVector(base_vectors.data(), base_size, ids.data());

    auto pool = std::make_shared<VisitedListPool>(
        2, allocator.get(), flatten->TotalCount(), allocator.get());
    auto parallel =
        std::make_shared<ParallelSearcher>(common, SafeThreadPool::FactoryDefaultThreadPool());
    auto basic = std::make_shared<BasicSearcher>(common);

    struct Outcome {
        std::set<std::pair<float, InnerIdType>> values;
        uint32_t early_stops;
    };
    auto run_search =
        [&](const auto& searcher, const GraphInterfacePtr& graph, float alpha, int64_t threads) {
            InnerSearchParam search_param;
            search_param.ep = 0;
            search_param.ef = 40;
            search_param.topk = 20;
            search_param.rerank_topk = 10;
            search_param.parallel_search_thread_count = threads;
            SearchStatistics stats;
            QueryContext context{.alloc = allocator.get(), .stats = &stats};
            context.distance_early_stop_alpha = alpha;
            auto visited_list = pool->TakeOne();
            const auto* query = base_vectors.data() + dim;
            auto result = searcher->Search(
                graph, flatten, visited_list, query, search_param, LabelTablePtr{}, &context);
            pool->ReturnOne(visited_list);
            Outcome outcome{{}, stats.early_stop_count.load()};
            while (not result->Empty()) {
                outcome.values.insert(result->Top());
                result->Pop();
            }
            return outcome;
        };

    uint32_t total_stops = 0;
    for (const auto& graph : {MakeRingGraph(base_size, 8), MakeIrregularGraph(base_size)}) {
        for (const float alpha : {1.0F, 1.05F, 1.5F, 1e30F}) {
            CAPTURE(alpha);
            const auto expected = run_search(basic, graph, alpha, 1);
            const auto actual = run_search(parallel, graph, alpha, 4);
            RequireSameResults(actual.values, expected.values);
            REQUIRE(actual.early_stops == expected.early_stops);
            total_stops += actual.early_stops;
        }
        RequireSameResults(run_search(parallel, graph, 1e30F, 4).values,
                           run_search(parallel, graph, 0.0F, 4).values);
    }
    REQUIRE(total_stops > 0);
}

namespace {
// Accepts the IDs from first_valid on and reports no valid vectors, so a search with skip_ratio 1
// never scores a rejected neighbour while expanding and defers it instead.
class AcceptFromFilter : public Filter {
public:
    explicit AcceptFromFilter(int64_t first_valid) : first_valid_(first_valid) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return id >= first_valid_;
    }

    [[nodiscard]] float
    ValidRatio() const override {
        return 0.0F;
    }

private:
    int64_t first_valid_;
};
}  // namespace

TEST_CASE("Distance early stop does not count rescued filter bridges as results",
          "[ut][BasicSearcher][ParallelSearcher][distance_early_stop]") {
    // Only 4 and 5 pass the filter, and they lie far from the query. Expanding a node always
    // scores its first unvisited neighbour, so the entry point's first neighbour 1 is a rejected
    // dead end; its other neighbours 2 and 3 are rejected bridges to 4 and 5. The traversal defers
    // the bridges, runs dry without a result and then rescues them as navigation-only candidates.
    // If a bridge were recorded as a result, alpha = 1 with k = 1 would end the search at the
    // first bridge, before any eligible point is reached.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto quantizer_param =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);
    const std::vector<float> vectors{0.5F, 0.7F, 1.0F, 1.5F, 10.0F, 11.0F};
    std::vector<InnerIdType> ids{0, 1, 2, 3, 4, 5};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());
    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2, 3}, {}, {4}, {5}, {}, {}});
    auto pool = std::make_shared<VisitedListPool>(1, allocator.get(), ids.size(), allocator.get());
    auto filter = std::make_shared<AcceptFromFilter>(4);
    auto basic = std::make_shared<BasicSearcher>(common);
    auto parallel =
        std::make_shared<ParallelSearcher>(common, SafeThreadPool::FactoryDefaultThreadPool());

    auto run_search =
        [&](const auto& searcher, int64_t threads, uint64_t k, uint64_t min_results, float alpha) {
            InnerSearchParam search_param;
            search_param.ep = 0;
            search_param.ef = 4;
            search_param.topk = 4;
            search_param.rerank_topk = static_cast<int64_t>(k);
            search_param.min_results = min_results;
            search_param.skip_ratio = 1.0F;
            search_param.is_inner_id_allowed = filter;
            search_param.parallel_search_thread_count = threads;
            SearchStatistics stats;
            QueryContext context{.alloc = allocator.get(), .stats = &stats};
            context.distance_early_stop_alpha = alpha;
            auto visited_list = pool->TakeOne();
            const float query = 0.0F;
            auto result = searcher->Search(
                graph, flatten, visited_list, &query, search_param, LabelTablePtr{}, &context);
            pool->ReturnOne(visited_list);
            std::set<InnerIdType> found;
            while (not result->Empty()) {
                found.insert(result->Top().second);
                result->Pop();
            }
            return found;
        };

    SECTION("rescue can append a new bridge after the first batch is consumed") {
        // 1 is a dead end. Rescuing 2 discovers 4 and defers 3, the only route to 5.
        // Repeated edges must not enqueue the same bridge twice.
        graph = std::make_shared<MockGraphDataCell>(
            std::vector<std::vector<InnerIdType>>{{1, 2, 2}, {}, {4, 3, 3}, {5}, {}, {}});
        const std::set<InnerIdType> first{4};
        const std::set<InnerIdType> both{4, 5};
        REQUIRE(run_search(basic, 1, 2, 1, 0.0F) == first);
        REQUIRE(run_search(parallel, 3, 2, 1, 0.0F) == first);
        REQUIRE(run_search(basic, 1, 2, 2, 0.0F) == both);
        REQUIRE(run_search(parallel, 3, 2, 2, 0.0F) == both);
        return;
    }
    SECTION("both bridges are rescued together") {
        const std::set<InnerIdType> eligible{4, 5};
        for (const uint64_t k : {1, 2}) {
            CAPTURE(k);
            // Without the rescue no eligible point is reachable.
            REQUIRE(run_search(basic, 1, k, 0, 0.0F).empty());
            REQUIRE(run_search(parallel, 2, k, 0, 0.0F).empty());
            REQUIRE(run_search(basic, 1, k, k, 0.0F) == eligible);
            REQUIRE(run_search(parallel, 2, k, k, 0.0F) == eligible);
            REQUIRE(run_search(basic, 1, k, k, 1.0F) == eligible);
            REQUIRE(run_search(parallel, 2, k, k, 1.0F) == eligible);
        }
    }
}

namespace {

class PredicateFilter final : public Filter {
public:
    explicit PredicateFilter(std::function<bool(int64_t)> pred) : pred_(std::move(pred)) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return pred_(id);
    }

private:
    std::function<bool(int64_t)> pred_;
};

class PredicateExecutor final : public Executor {
public:
    PredicateExecutor(Allocator* allocator, std::function<bool(int64_t)> pred)
        : PredicateExecutor(allocator,
                            AttributeInvertedInterface::MakeInstance(allocator, false),
                            std::move(pred)) {
    }

    Filter*
    Run(BucketIdType /*bucket_id*/) override {
        return &owned_filter_;
    }

private:
    PredicateExecutor(Allocator* allocator,
                      AttrInvertedInterfacePtr attr_index,
                      std::function<bool(int64_t)> pred)
        : Executor(allocator, nullptr, attr_index),
          owned_attr_index_(std::move(attr_index)),
          owned_filter_(std::move(pred)) {
    }

    AttrInvertedInterfacePtr owned_attr_index_;
    PredicateFilter owned_filter_;
};

class MapDuplicateTracker final : public DuplicateInterface {
public:
    void
    SetDuplicateId(InnerIdType group_id, InnerIdType duplicate_id) override {
        groups_[group_id].push_back(duplicate_id);
        member_to_group_[duplicate_id] = group_id;
    }

    [[nodiscard]] std::vector<InnerIdType>
    GetDuplicateIds(InnerIdType id) const override {
        auto it = groups_.find(id);
        if (it == groups_.end()) {
            return {};
        }
        return it->second;
    }

    [[nodiscard]] InnerIdType
    GetGroupId(InnerIdType id) const override {
        auto it = member_to_group_.find(id);
        return it == member_to_group_.end() ? id : it->second;
    }

    void
    Serialize(StreamWriter& /*writer*/) const override {
    }

    void
    Deserialize(StreamReader& /*reader*/) override {
    }

    void
    DeserializeFromLegacyFormat(StreamReader& /*reader*/, size_t /*total_size*/) override {
    }

    void
    Resize(InnerIdType /*new_size*/) override {
    }

private:
    std::unordered_map<InnerIdType, std::vector<InnerIdType>> groups_;
    std::unordered_map<InnerIdType, InnerIdType> member_to_group_;
};

class LowerBoundFlattenCell final
    : public FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>> {
public:
    using Base =
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>;
    using Base::Base;

    void
    QueryWithDistanceLowerBound(float* result_dists,
                                float* lower_bounds,
                                const ComputerInterfacePtr& computer,
                                const InnerIdType* idx,
                                InnerIdType id_count,
                                QueryContext* ctx = nullptr) override {
        this->Query(result_dists, computer, idx, id_count, ctx);
        if (lower_bounds != nullptr) {
            for (InnerIdType i = 0; i < id_count; ++i) {
                lower_bounds[i] = 0.01F;
            }
        }
    }
};

}  // namespace

TEST_CASE("ParallelSearcher range search, executors, mutexes, and non-finite bridge",
          "[ut][ParallelSearcher][coverage]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto quantizer_param =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);

    // Node 0 (ep) is outside radius; node 3 is non-finite bridge; nodes 1,2,4,5 are inside radius;
    // node 6 is outside radius so it exercises post-loop radius trimming.
    const std::vector<float> vectors = {
        10.0F, 0.5F, 1.0F, std::numeric_limits<float>::max(), 1.5F, 2.0F, 8.0F};
    std::vector<InnerIdType> ids = {0, 1, 2, 3, 4, 5, 6};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());

    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2, 3, 6}, {4}, {5}, {4}, {}, {}, {}});
    auto pool = std::make_shared<VisitedListPool>(2, allocator.get(), ids.size(), allocator.get());
    auto executor_pool = std::make_shared<SafeThreadPool>(std::make_shared<DefaultThreadPool>(4));
    ParallelSearcher searcher(common, executor_pool);
    searcher.SetMutexArray(std::make_shared<PointsMutex>(ids.size(), allocator.get()));

    // Executor accepts all IDs except 5.
    auto attr_exec =
        std::make_shared<PredicateExecutor>(allocator.get(), [](int64_t id) { return id != 5; });

    InnerSearchParam param;
    param.search_mode = RANGE_SEARCH;
    param.ep = 0;
    param.ef = 6;
    param.radius = 5.0F;
    param.range_search_limit_size = 2;
    param.parallel_search_thread_count = 2;
    param.executors.push_back(attr_exec);

    const float query = 0.0F;
    auto vl = pool->TakeOne();
    auto result = searcher.Search(graph, flatten, vl, &query, param);
    pool->ReturnOne(vl);
    REQUIRE(result->Size() == 2);
    while (not result->Empty()) {
        REQUIRE(result->Top().first <= param.radius + THRESHOLD_ERROR);
        REQUIRE(result->Top().second != 5);
        result->Pop();
    }

    // Second pass without limit to cover radius-trim loop with out-of-radius candidates.
    param.range_search_limit_size = -1;
    vl = pool->TakeOne();
    auto unlimited = searcher.Search(graph, flatten, vl, &query, param);
    pool->ReturnOne(vl);
    REQUIRE(unlimited->Size() == 3);
    while (not unlimited->Empty()) {
        REQUIRE(unlimited->Top().first <= param.radius + THRESHOLD_ERROR);
        unlimited->Pop();
    }
}

TEST_CASE("ParallelSearcher duplicates, early stop reasoning, and RaBitQ lower bounds",
          "[ut][ParallelSearcher][coverage]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto quantizer_param =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<LowerBoundFlattenCell>(quantizer_param, io_param, common);

    const std::vector<float> vectors = {
        2.0F, 1.0F, std::numeric_limits<float>::max(), 0.5F, 3.0F, 4.0F};
    std::vector<InnerIdType> ids = {0, 1, 2, 3, 4, 5};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());

    auto graph = std::make_shared<MockGraphDataCell>(
        std::vector<std::vector<InnerIdType>>{{1, 2}, {3, 4}, {5}, {4}, {5}, {}});
    auto tracker = std::make_shared<MapDuplicateTracker>();
    // Entry point 0 has 3 duplicates so top_candidates exceeds ef=2 and trims.
    tracker->SetDuplicateId(0, 10);
    tracker->SetDuplicateId(0, 11);
    tracker->SetDuplicateId(0, 12);
    // Finite neighbor 1 has duplicates.
    tracker->SetDuplicateId(1, 13);
    // Non-finite bridge node 2 has duplicates (one allowed, one rejected by filter).
    tracker->SetDuplicateId(2, 14);
    tracker->SetDuplicateId(2, 15);
    graph->SetDuplicateTracker(tracker);

    auto pool = std::make_shared<VisitedListPool>(2, allocator.get(), ids.size(), allocator.get());
    auto executor_pool = std::make_shared<SafeThreadPool>(std::make_shared<DefaultThreadPool>(4));
    ParallelSearcher searcher(common, executor_pool);

    SECTION("duplicates with early stop and non-finite duplicate expansion") {
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 2;
        param.topk = 2;
        param.rerank_topk = 1;
        param.consider_duplicate = true;
        param.parallel_search_thread_count = 2;
        param.is_inner_id_allowed =
            std::make_shared<PredicateFilter>([](int64_t id) { return id != 15; });

        SearchStatistics stats;
        ReasoningContext reasoning_ctx(allocator.get());
        QueryContext ctx{.alloc = allocator.get(), .stats = &stats};
        ctx.distance_early_stop_alpha = 1.01F;
        ctx.reasoning_ctx = &reasoning_ctx;

        const float query = 0.0F;
        auto vl = pool->TakeOne();
        auto result = searcher.Search(graph, flatten, vl, &query, param, LabelTablePtr{}, &ctx);
        pool->ReturnOne(vl);
        REQUIRE(result->Size() <= 2);
    }

    SECTION("a filtered exact match still identifies its allowed duplicate across batch splits") {
        for (const auto threads : {1, 2, 4}) {
            CAPTURE(threads);
            InnerSearchParam param;
            param.ep = 0;
            param.ef = 8;
            param.topk = 1;
            param.consider_duplicate = true;
            param.parallel_search_thread_count = threads;
            param.is_inner_id_allowed =
                std::make_shared<PredicateFilter>([](int64_t id) { return id != 1; });
            param.skip_ratio = 0.0F;
            const float query = 1.0F;
            auto vl = pool->TakeOne();
            auto result =
                searcher.Search(graph, flatten, vl, &query, param, LabelTablePtr{}, nullptr);
            pool->ReturnOne(vl);
            REQUIRE(param.duplicate_id == 1);
            REQUIRE(result->Size() == 1);
            REQUIRE(result->Top().second == 13);
            REQUIRE(result->Top().first == 0.0F);
        }
    }

    SECTION("RaBitQ one-bit search collects lower bound candidates across workers") {
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 2;
        param.topk = 2;
        param.enable_rabitq_one_bit_search = true;
        param.parallel_search_thread_count = 2;

        DistanceRecordVector lower_bounds(allocator.get());
        lower_bounds.emplace_back(999.0F, 99);

        const float query = 0.0F;
        auto vl = pool->TakeOne();
        auto result = searcher.Search(
            graph, flatten, vl, &query, param, LabelTablePtr{}, nullptr, &lower_bounds);
        pool->ReturnOne(vl);
        REQUIRE(result->Size() == 2);
        REQUIRE(not lower_bounds.empty());
        for (const auto& entry : lower_bounds) {
            REQUIRE(entry.second != 99);
        }
    }
}

namespace {
class ThrowNthFactoryComputerFlattenCell final
    : public FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>> {
public:
    using Base =
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>;
    using Base::Base;

    ComputerInterfacePtr
    FactoryComputer(const void* query) override {
        const uint64_t limit = fail_on_call.load(std::memory_order_acquire);
        if (limit > 0 and calls.fetch_add(1, std::memory_order_acq_rel) + 1 == limit) {
            throw std::runtime_error("injected helper FactoryComputer failure");
        }
        return Base::FactoryComputer(query);
    }

    void
    ArmFailOnCall(uint64_t ordinal) {
        calls.store(0, std::memory_order_release);
        fail_on_call.store(ordinal, std::memory_order_release);
    }

    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> fail_on_call{0};
};
}  // namespace

TEST_CASE("ParallelSearcher surfaces early helper FactoryComputer failures without hanging",
          "[ut][ParallelSearcher][regression]") {
    constexpr uint32_t node_count = 1100;
    constexpr uint64_t dim = 4;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<float> vectors(node_count * dim, 0.0F);
    std::vector<InnerIdType> ids(node_count);
    for (uint32_t i = 0; i < node_count; ++i) {
        ids[i] = static_cast<InnerIdType>(i);
        vectors[static_cast<uint64_t>(i) * dim] = static_cast<float>(i) * 0.01F;
    }

    IndexCommonParam common;
    common.dim_ = dim;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto quantizer_param =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io_param = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten =
        std::make_shared<ThrowNthFactoryComputerFlattenCell>(quantizer_param, io_param, common);
    flatten->Train(vectors.data(), node_count);
    flatten->BatchInsertVector(vectors.data(), node_count, ids.data());

    auto vl_pool =
        std::make_shared<VisitedListPool>(2, allocator.get(), node_count, allocator.get());
    auto executor = std::make_shared<SafeThreadPool>(std::make_shared<DefaultThreadPool>(4));
    ParallelSearcher searcher(common, executor);

    SECTION("Degree-one graph with >1023 expansions skips zero-count tasks and surfaces failure") {
        // Call 1 = coordinator, Call 2 = helper 0, Call 3 = helper 1 (receives 0 points/hop).
        auto chain_graph = MakeRingGraph(node_count, 1);
        InnerSearchParam param;
        param.ep = 0;
        param.ef = node_count;
        param.topk = 10;
        param.parallel_search_thread_count = 3;

        flatten->ArmFailOnCall(3);
        auto vl = vl_pool->TakeOne();
        REQUIRE_THROWS_AS(searcher.Search(chain_graph, flatten, vl, vectors.data(), param),
                          std::runtime_error);
        vl_pool->ReturnOne(vl);
    }

    SECTION("Multi-neighbor graph aborts hop wait and surfaces helper failure") {
        auto wide_graph = MakeRingGraph(128, 8);
        InnerSearchParam param;
        param.ep = 0;
        param.ef = 64;
        param.topk = 10;
        param.parallel_search_thread_count = 3;

        flatten->ArmFailOnCall(3);
        auto vl = vl_pool->TakeOne();
        REQUIRE_THROWS_AS(searcher.Search(wide_graph, flatten, vl, vectors.data(), param),
                          std::runtime_error);
        vl_pool->ReturnOne(vl);
    }
}
