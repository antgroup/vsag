// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "impl/searcher/sindi_parallel_search.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <mutex>

#ifdef __linux__
#include <spawn.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/sindi_cpu_timer.h"
#include "sindi.h"
#include "unittest.h"
#include "vsag/engine.h"
#include "vsag_exception.h"

using namespace vsag;

TEST_CASE("SINDI fixed partitions conserve capacity independently of slots",
          "[ut][SINDIParallel]") {
    const auto plan = SindiParallelPlan::Make(37, 500, 2.0, 20);
    REQUIRE(plan.boundaries.front() == 0);
    REQUIRE(plan.boundaries.back() == 37);
    REQUIRE(plan.quotas.size() == 16);
    REQUIRE(std::accumulate(plan.quotas.begin(), plan.quotas.end(), uint64_t{0}) == 1000);
    REQUIRE(plan.quotas[0] == 63);
    REQUIRE(plan.quotas[15] == 62);
    REQUIRE(SindiParallelPlan::Make(0, 500, 1, 100).quotas.empty());
    REQUIRE(SindiParallelPlan::Make(1, 500, 1, 100).quotas[0] == 500);
    REQUIRE_THROWS(SindiParallelPlan::Make(1, 500, std::numeric_limits<double>::infinity(), 100));
    REQUIRE_THROWS(SindiParallelPlan::Make(1, 500, std::numeric_limits<double>::quiet_NaN(), 100));
    REQUIRE_THROWS(SindiParallelPlan::Make(1, 500, 1e100, 100));
    REQUIRE_THROWS(SindiParallelPlan::Make(1, 500, 0.9, 100));
    REQUIRE_THROWS(SindiParallelPlan::Make(4, 8, 2, 0));
    REQUIRE_THROWS(SindiParallelPlan::Make(4, 8, 2, 9));
    REQUIRE(SindiParallelPlan::Make(37, 10, 2, 10).quotas.size() == 2);
    REQUIRE(SindiParallelPlan::Make(37, 500, 2, 100).quotas.size() == 10);
}

namespace {
struct ConcurrencyProbe {
    std::atomic<uint32_t> active{0};
    std::atomic<uint32_t> peak{0};
    std::atomic<uint32_t> live{0};
    std::atomic<uint32_t> calls{0};
    std::atomic<bool> fail{false};
};
class SlotFilter final : public Filter {
public:
    explicit SlotFilter(std::shared_ptr<ConcurrencyProbe> probe = nullptr)
        : probe(std::move(probe)) {
        if (this->probe)
            ++this->probe->live;
    }
    ~SlotFilter() override {
        if (probe)
            --probe->live;
    }
    bool
    CheckValid(int64_t label) const override {
        if (probe && probe->fail)
            throw std::runtime_error("injected evaluator failure");
        if (busy.exchange(true)) {
            throw std::runtime_error("one evaluator entered concurrently");
        }
        if (probe) {
            ++probe->calls;
            const auto current = probe->active.fetch_add(1) + 1;
            auto peak = probe->peak.load();
            while (peak < current && !probe->peak.compare_exchange_weak(peak, current)) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            --probe->active;
        }
        const bool result = label % 2 == 0;
        busy.store(false);
        return result;
    }
    mutable std::atomic<bool> busy{false};
    std::shared_ptr<ConcurrencyProbe> probe;
};

class IndependentFilters final : public Filter, public ConcurrentFilterProvider {
public:
    bool
    CheckValid(int64_t) const override {
        throw std::runtime_error("shared filter must not run");
    }
    std::unique_ptr<ConcurrentFilterLease>
    TryLease(uint32_t count) const override {
        auto lease = std::make_unique<ConcurrentFilterLease>();
        for (uint32_t i = 0; i < count; ++i) {
            lease->evaluators.emplace_back(std::make_shared<SlotFilter>(probe));
        }
        return lease;
    }
    std::shared_ptr<ConcurrencyProbe> probe = std::make_shared<ConcurrencyProbe>();
};

// Keep both stages exact here: any observed difference must come from candidate
// selection, rather than build pruning, quantization, filtering or a deadline.
struct CandidateDiagnosisData {
    explicit CandidateDiagnosisData(uint32_t dimensions)
        : query_vector{dimensions, terms.data(), query_values.data()} {
        for (uint64_t i = 0; i < vectors.size(); ++i) {
            labels[i] = static_cast<int64_t>(100 + i);
            vectors[i] = SparseVector{dimensions, terms.data(), values[i].data()};
        }
    }

    std::unique_ptr<SINDI>
    Build(uint32_t workers, bool remap = false) {
        IndexCommonParam common;
        common.allocator_ = allocator;
        common.metric_ = MetricType::METRIC_TYPE_IP;
        common.search_resources_ = std::make_shared<SearchExecutionContext>(workers);
        auto params = std::make_shared<SINDIParameter>();
        params->immutable = true;
        params->remap_term_ids = remap;
        params->term_id_limit = 4;
        params->window_size = 4;
        params->doc_prune_ratio = 0;
        params->term_prune_ratio = 0;
        params->sparse_value_quant_type = SparseValueQuantizationType::FP32;
        params->use_reorder = true;
        params->rerank_type = SPARSE_RERANK_TYPE_FP32;
        auto index = std::make_unique<SINDI>(params, common);
        auto data = Dataset::Make()
                        ->NumElements(vectors.size())
                        ->SparseVectors(vectors.data())
                        ->Ids(labels.data())
                        ->Owner(false);
        REQUIRE(index->Build(data).empty());
        return index;
    }

    DatasetPtr
    Search(const SINDI& index,
           uint32_t parallelism,
           uint32_t candidates,
           double ratio,
           float prune,
           uint32_t topk) {
        const auto parameters = nlohmann::json{{"sindi",
                                                {{"window_parallelism", parallelism},
                                                 {"n_candidate", candidates},
                                                 {"parallel_n_candidate_ratio", ratio},
                                                 {"query_prune_ratio", prune},
                                                 {"timeout_ms", 10000}}}};
        auto query = Dataset::Make()->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
        return index.KnnSearch(query, topk, parameters.dump(), nullptr);
    }

    // SINDI borrows its allocator; keep it alive through every index/result.
    std::shared_ptr<Allocator> allocator = SafeAllocator::FactoryDefaultAllocator();
    std::array<uint32_t, 2> terms{1, 2};
    std::array<float, 2> query_values{2, 1};
    std::array<std::array<float, 2>, 16> values{};
    std::array<int64_t, 16> labels{};
    std::array<SparseVector, 16> vectors{};
    SparseVector query_vector;
};

std::vector<std::pair<int64_t, float>>
candidate_results(const DatasetPtr& result) {
    std::vector<std::pair<int64_t, float>> rows;
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        rows.emplace_back(result->GetIds()[i], result->GetDistances()[i]);
    }
    return rows;
}

void
require_partition_diagnosis(const DatasetPtr& result,
                            uint64_t capacity,
                            uint32_t workers,
                            uint64_t partitions = 4) {
    const auto stats = nlohmann::json::parse(result->GetStatistics());
    REQUIRE(stats["sindi_candidate_capacity"] == capacity);
    REQUIRE(stats["sindi_partitions"] == partitions);
    REQUIRE(stats["sindi_windows_processed"] == 4);
    REQUIRE(stats["sindi_execution_complete"] == true);
    const auto granted = stats["sindi_granted_slots"].get<uint32_t>();
    REQUIRE(granted >= 1);
    REQUIRE(granted <= workers + 1);
    if (workers == 0) {
        // Prepared resources with no background workers still exercise partitions.
        // Explicit P1 would instead exercise the original serial algorithm.
        REQUIRE(granted == 1);
    } else if (partitions > 1 and stats["sindi_cpu_slots"].get<uint32_t>() > 1) {
        REQUIRE(granted > 1);
    }
}
}  // namespace

TEST_CASE("SINDI unpruned candidate concentration explains quota differences",
          "[ut][SINDIParallel][SindiCandidateDiagnosis]") {
    CandidateDiagnosisData data(1);
    data.query_values[0] = 1;
    for (uint64_t i = 0; i < data.values.size(); ++i) {
        data.values[i][0] = static_cast<float>(16 - i);
    }
    // Four windows and N=4 produce four partitions. All four exact winners are
    // in the first partition. These expectations follow directly from 1-dot.
    const std::vector<std::pair<int64_t, float>> exact{
        {100, -15}, {101, -14}, {102, -13}, {103, -12}};
    for (uint32_t workers : {0U, 3U}) {
        CAPTURE(workers);
        auto index = data.Build(workers);
        auto serial = data.Search(*index, 1, 4, 1, 0, 4);
        REQUIRE(candidate_results(serial) == exact);
        REQUIRE(candidate_results(data.Search(*index, 1, 4, 4, 0, 4)) == exact);

        // Small total budgets reduce partitions so every local heap retains TopK.
        auto limited_one = data.Search(*index, 4, 4, 1, 0, 4);
        auto limited_two = data.Search(*index, 4, 4, 2, 0, 4);
        REQUIRE(candidate_results(limited_one) == exact);
        REQUIRE(candidate_results(limited_two) == exact);
        require_partition_diagnosis(limited_one, 4, workers, 1);
        require_partition_diagnosis(limited_two, 8, workers, 2);
        REQUIRE(candidate_results(data.Search(*index, 8, 4, 2, 0, 4)) == exact);

        // A larger budget permits more partitions while retaining these winners.
        auto larger_ratio = data.Search(*index, 4, 4, 4, 0, 4);
        auto more_candidates = data.Search(*index, 4, 8, 2, 0, 4);
        REQUIRE(candidate_results(larger_ratio) == exact);
        REQUIRE(candidate_results(more_candidates) == exact);
        require_partition_diagnosis(larger_ratio, 16, workers);
        require_partition_diagnosis(more_candidates, 16, workers);
    }
}

TEST_CASE("SINDI pruned proxy ties remain stable and expose candidate tuning limits",
          "[ut][SINDIParallel][SindiCandidateDiagnosis]") {
    CandidateDiagnosisData data(2);
    for (uint64_t i = 0; i < data.values.size(); ++i) {
        data.values[i] = {1, static_cast<float>(i + 1)};
    }
    // q=(2,1). Dropping its second term makes every proxy score 2, although
    // exact dot products range from 3 to 18. Global tie ordering retains IDs
    // 100..103 at N=4, whose best reranked document is 103, rather than 115.
    const std::vector<std::pair<int64_t, float>> exact{{115, -17}};
    const std::vector<std::pair<int64_t, float>> pruned{{103, -5}};
    for (uint32_t workers : {0U, 3U}) {
        CAPTURE(workers);
        auto index = data.Build(workers);
        REQUIRE(candidate_results(data.Search(*index, 1, 4, 4, 0, 1)) == exact);
        REQUIRE(candidate_results(data.Search(*index, 4, 4, 4, 0, 1)) == exact);

        // Serial distance-only ties have no ID-order contract. Check the exact
        // rerank value of whichever candidate survives, not an incidental heap order.
        auto serial_pruned = data.Search(*index, 1, 4, 4, 0.5F, 1);
        REQUIRE(serial_pruned->GetDim() == 1);
        const auto label = serial_pruned->GetIds()[0];
        REQUIRE(label >= 100);
        REQUIRE(label <= 115);
        REQUIRE(serial_pruned->GetDistances()[0] == 98.0F - static_cast<float>(label));

        for (uint32_t repeat = 0; repeat < 3; ++repeat) {
            for (uint32_t parallelism : {4U, 8U}) {
                auto result = data.Search(*index, parallelism, 4, 4, 0.5F, 1);
                REQUIRE(candidate_results(result) == pruned);
                require_partition_diagnosis(result, 16, workers);
            }
        }
        // More local capacity does not change the global N=4 proxy tie cutoff.
        REQUIRE(candidate_results(data.Search(*index, 4, 4, 16, 0.5F, 1)) == pruned);
        // Raising N includes all documents before reranking and recovers the
        // exact winner while retaining query pruning in this controlled case.
        auto more_candidates = data.Search(*index, 4, 16, 2, 0.5F, 1);
        REQUIRE(candidate_results(more_candidates) == exact);
        require_partition_diagnosis(more_candidates, 32, workers);
    }
}

TEST_CASE("SINDI window and posting stop checks retain the same pruned candidates",
          "[ut][SINDIParallel]") {
    CandidateDiagnosisData data(2);
    for (uint64_t i = 0; i < data.values.size(); ++i) {
        // Each four-document window fills its two-entry heap, then sees a better
        // score and a tie. The pruned term distinguishes tied IDs at rerank.
        data.values[i] = {static_cast<float>(1 + std::min<uint64_t>(i % 4, 2)),
                          static_cast<float>(i + 1)};
    }
    auto index = data.Build(1, GENERATE(false, true));
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(&data.query_vector)->Owner(false);
    const auto result = index->KnnSearch(
        query,
        2,
        R"({"sindi":{"window_parallelism":2,"n_candidate":4,"query_prune_ratio":0.5}})",
        nullptr);
    require_partition_diagnosis(result, 8, 1);
    const auto with_deadline = data.Search(*index, 2, 4, 2, 0.5F, 2);
    REQUIRE(result->GetDim() == 2);
    REQUIRE(candidate_results(result) == candidate_results(with_deadline));
}

TEST_CASE("SINDI rerank preserves candidate pairing across batch boundaries",
          "[ut][SINDIParallel]") {
    const auto rerank_type = GENERATE(SPARSE_RERANK_TYPE_FP32, SPARSE_RERANK_TYPE_FP16);
    constexpr uint64_t count = 129;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.search_resources_ = std::make_shared<SearchExecutionContext>(
        3, GENERATE(SearchExecutionRelease::PHASE, SearchExecutionRelease::TASK));
    common.search_resources_->fair_backfill = GENERATE(false, true);
    auto params = std::make_shared<SINDIParameter>();
    params->immutable = true;
    params->term_id_limit = 4;
    params->window_size = 4;
    params->doc_prune_ratio = 0;
    params->term_prune_ratio = 0;
    params->sparse_value_quant_type = SparseValueQuantizationType::FP32;
    params->use_reorder = true;
    params->rerank_type = rerank_type;
    SINDI index(params, common);
    uint32_t term = 1;
    std::vector<float> values(count);
    std::vector<int64_t> labels(count);
    std::vector<SparseVector> vectors(count);
    for (uint64_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(i + 1);
        labels[i] = static_cast<int64_t>(1000 + i);
        vectors[i] = SparseVector{1, &term, &values[i]};
    }
    auto data = Dataset::Make()
                    ->NumElements(count)
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->Owner(false);
    REQUIRE(index.Build(data).empty());
    float query_value = 1;
    SparseVector query_vector{1, &term, &query_value};
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    for (uint32_t parallelism : {1U, 4U}) {
        const auto search = nlohmann::json{{"sindi",
                                            {{"window_parallelism", parallelism},
                                             {"n_candidate", 256},
                                             {"parallel_n_candidate_ratio", 1},
                                             {"query_prune_ratio", 0}}}};
        const auto result = index.KnnSearch(query, count, search.dump(), nullptr);
        REQUIRE(result->GetDim() == static_cast<int64_t>(count));
        for (uint64_t i = 0; i < count; ++i) {
            const auto expected = count - i - 1;
            REQUIRE(result->GetIds()[i] == labels[expected]);
            REQUIRE(result->GetDistances()[i] == 1.0F - values[expected]);
        }
    }
}

TEST_CASE("SINDI parallel search preserves filtering and deterministic ties",
          "[ut][SINDIParallel]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.search_resources_ = std::make_shared<SearchExecutionContext>(
        15, GENERATE(SearchExecutionRelease::PHASE, SearchExecutionRelease::TASK));
    common.search_resources_->fair_backfill = GENERATE(false, true);
    auto params = std::make_shared<SINDIParameter>();
    params->immutable = true;
    params->term_id_limit = 4;
    params->window_size = 4;
    SINDI index(params, common);
    uint32_t term = 1;
    float value = 1;
    std::vector<SparseVector> vectors(80, SparseVector{1, &term, &value});
    std::vector<int64_t> labels(80);
    std::iota(labels.begin(), labels.end(), int64_t{100});
    auto data = Dataset::Make()
                    ->NumElements(80)
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->Owner(false);
    REQUIRE(index.Build(data).empty());
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(vectors.data())->Owner(false);
    auto filter = std::make_shared<IndependentFilters>();
    const std::vector<int64_t> expected{100, 102, 104, 106, 108, 110, 112, 114};
    for (auto slots : {2, 4, 8, 16}) {
        auto json = nlohmann::json{{"sindi",
                                    {{"window_parallelism", slots},
                                     {"parallel_n_candidate_ratio", 4},
                                     {"n_candidate", 16},
                                     {"query_prune_ratio", 0},
                                     {"timeout_ms", 10000}}}};
        auto result = index.KnnSearch(query, 8, json.dump(), filter);
        REQUIRE(result->GetDim() == 8);
        std::vector<int64_t> ids(result->GetIds(), result->GetIds() + result->GetDim());
        for (auto id : ids) {
            REQUIRE(id >= 100);
            REQUIRE(id % 2 == 0);
        }
        REQUIRE(ids == expected);
        auto stats = nlohmann::json::parse(result->GetStatistics());
        REQUIRE(stats["sindi_candidate_capacity"] == 64);
        REQUIRE(stats["sindi_partitions"] == 8);
        REQUIRE(stats["sindi_granted_slots"].get<uint32_t>() <= slots);
        REQUIRE(stats["sindi_execution_complete"] == true);
        REQUIRE(stats["sindi_windows_processed"] == 20);
        REQUIRE(stats["complete"] == false);
        REQUIRE(stats["sindi_cpu_time_enabled"] == false);
        REQUIRE_FALSE(stats.contains("sindi_search_cpu_us"));
        if (stats["sindi_granted_slots"].get<uint32_t>() > 1) {
            REQUIRE(filter->probe->peak.load() > 1);
        }
        REQUIRE(filter->probe->live == 0);
    }
    // Omitted capacity uses the same plan and result as an explicit ratio of two.
    auto defaults = nlohmann::json{
        {"sindi", {{"window_parallelism", 4}, {"n_candidate", 16}, {"query_prune_ratio", 0}}}};
    auto implicit = index.KnnSearch(query, 8, defaults.dump(), filter);
    auto implicit_stats = nlohmann::json::parse(implicit->GetStatistics());
    REQUIRE(implicit_stats["sindi_candidate_capacity"] == 32);
    defaults["sindi"]["parallel_n_candidate_ratio"] = 2;
    auto explicit_ratio = index.KnnSearch(query, 8, defaults.dump(), filter);
    REQUIRE(implicit->GetDim() == explicit_ratio->GetDim());
    for (int64_t i = 0; i < implicit->GetDim(); ++i) {
        REQUIRE(implicit->GetIds()[i] == explicit_ratio->GetIds()[i]);
        REQUIRE(implicit->GetDistances()[i] == explicit_ratio->GetDistances()[i]);
    }
    const auto normal = R"({"sindi":{"window_parallelism":4,
        "parallel_n_candidate_ratio":4,"n_candidate":16,"timeout_ms":10000}})";
    filter->probe->fail = true;
    REQUIRE_THROWS(index.KnnSearch(query, 8, normal, filter));
    REQUIRE(filter->probe->live == 0);
    filter->probe->fail = false;
    auto profiled = index.KnnSearch(query,
                                    8,
                                    R"({"sindi":{"window_parallelism":4,
        "parallel_n_candidate_ratio":4,"n_candidate":16,"profile_cpu":true}})",
                                    filter);
    auto cpu_stats = nlohmann::json::parse(profiled->GetStatistics());
    REQUIRE(cpu_stats["sindi_cpu_time_enabled"] == true);
#ifdef __linux__
    REQUIRE(cpu_stats["sindi_cpu_time_complete"] == true);
    REQUIRE(cpu_stats["sindi_search_cpu_us"].get<double>() > 0);
    REQUIRE(cpu_stats["sindi_search_cpu_us"].get<double>() >=
            cpu_stats["sindi_worker_cpu_us"].get<double>());
#endif
    auto serial =
        index.KnnSearch(query, 8, R"({"sindi":{"n_candidate":16,"profile_cpu":true}})", nullptr);
    REQUIRE(serial->GetDim() == 8);
    auto serial_cpu = nlohmann::json::parse(serial->GetStatistics());
    REQUIRE(serial_cpu["sindi_strategy"] == "serial");
    REQUIRE(serial_cpu["sindi_cpu_time_enabled"] == true);
#ifdef __linux__
    REQUIRE(serial_cpu["sindi_cpu_time_complete"] == true);
    REQUIRE(serial_cpu["sindi_search_cpu_us"].get<double>() > 0);
    REQUIRE(serial_cpu["sindi_worker_cpu_us"] == 0);
#endif
    REQUIRE(index.KnnSearch(query, 8, normal, filter)->GetDim() == 8);
    REQUIRE(filter->probe->live == 0);
    filter->probe->calls = 0;
    auto limited = index.KnnSearch(query,
                                   8,
                                   R"({"sindi":{"window_parallelism":4,
        "parallel_n_candidate_ratio":4,"n_candidate":16,"filter_callback_limit":3}})",
                                   filter);
    REQUIRE(filter->probe->calls <= 3);
    REQUIRE(limited->GetDim() <= 3);
    REQUIRE(nlohmann::json::parse(limited->GetStatistics())["sindi_stop_reason"] ==
            "callback_limit");
    REQUIRE(filter->probe->live == 0);
    REQUIRE_THROWS(index.KnnSearch(query,
                                   8,
                                   R"({"sindi":{"window_parallelism":4,
        "parallel_n_candidate_ratio":4,"n_candidate":16,"timeout_ms":1}})",
                                   filter));
    REQUIRE(filter->probe->live == 0);
    auto generous = index.KnnSearch(query,
                                    8,
                                    R"({"sindi":{"window_parallelism":2,
        "parallel_n_candidate_ratio":4,"n_candidate":16,"timeout_ms":9223372036854775807}})",
                                    nullptr);
    REQUIRE(generous->GetDim() == 8);
    REQUIRE_THROWS(index.KnnSearch(query,
                                   8,
                                   R"({"sindi":{"window_parallelism":2,
        "parallel_n_candidate_ratio":4,"n_candidate":16,"timeout_ms":-1}})",
                                   nullptr));
    REQUIRE_THROWS(
        index.KnnSearch(query,
                        8,
                        R"({"sindi":{"window_parallelism":2,"parallel_n_candidate_ratio":1}})",
                        std::make_shared<SlotFilter>()));
    REQUIRE_THROWS(index.RangeSearch(
        query, 1, R"({"sindi":{"window_parallelism":2,"parallel_n_candidate_ratio":1}})", nullptr));
}

TEST_CASE("SINDI empty search retains injected resource readiness",
          "[ut][SINDIParallel][SINDIEmptyResources]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.search_resources_ = std::make_shared<SearchExecutionContext>(0);
    auto params = std::make_shared<SINDIParameter>();
    params->immutable = true;
    params->term_id_limit = 4;
    params->window_size = 10000;
    SINDI index(params, common);
    uint32_t term = 1;
    float value = 1;
    SparseVector sparse{1, &term, &value};
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(&sparse)->Owner(false);
    auto result = index.KnnSearch(
        query, 8, R"({"sindi":{"window_parallelism":4,"n_candidate":16}})", nullptr);
    REQUIRE(result->GetDim() == 0);
    auto stats = nlohmann::json::parse(result->GetStatistics());
    REQUIRE(stats["sindi_resources_ready"] == true);
    REQUIRE(stats["sindi_requested_slots"] == 4);
    REQUIRE(stats["sindi_windows_processed"] == 0);
}

TEST_CASE("SINDI callback permits never exceed the invocation budget", "[ut][SINDIParallel]") {
    SindiParallelState state;
    state.callback_limit = 7;
    std::atomic<uint64_t> accepted{0};
    std::vector<std::thread> threads;
    for (uint32_t i = 0; i < 4; ++i) {
        threads.emplace_back([&] {
            for (uint32_t j = 0; j < 20; ++j) {
                if (state.ReserveCallback()) {
                    ++accepted;
                }
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    REQUIRE(accepted == 7);
    REQUIRE(state.stop.load() == SindiParallelState::Stop::CALLBACK_LIMIT);
    SindiParallelState expired;
    expired.deadline = SindiParallelState::Clock::now();
    REQUIRE(expired.Stopped());
    REQUIRE(expired.stop.load() == SindiParallelState::Stop::DEADLINE);
}

TEST_CASE("SINDI final callback stops before another callback is needed", "[ut][SINDIParallel]") {
    const float prune = GENERATE(0.0F, 0.2F);
    CandidateDiagnosisData data(2);
    for (uint64_t i = 0; i < data.values.size(); ++i) {
        data.values[i] = {static_cast<float>(16 - i), 1.0F};
    }
    // A ready, single-slot executor makes callback consumption deterministic.
    auto index = data.Build(0);
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(&data.query_vector)->Owner(false);
    auto filter = std::make_shared<IndependentFilters>();
    const auto result = index->KnnSearch(query,
                                         1,
                                         nlohmann::json{{"sindi",
                                                         {{"window_parallelism", 4},
                                                          {"parallel_n_candidate_ratio", 1},
                                                          {"n_candidate", 1},
                                                          {"query_prune_ratio", prune},
                                                          {"filter_callback_limit", 1}}}}
                                             .dump(),
                                         filter);
    REQUIRE(result->GetDim() == 1);
    REQUIRE(result->GetIds()[0] == 100);
    REQUIRE(filter->probe->calls == 1);
    REQUIRE(filter->probe->live == 0);
    const auto stats = nlohmann::json::parse(result->GetStatistics());
    REQUIRE(stats["sindi_stop_reason"] == "callback_limit");
    REQUIRE(stats["sindi_execution_complete"] == false);
    REQUIRE(stats["sindi_windows_processed"] == 1);
}

TEST_CASE("SINDI CPU statistics cover request and empty remapped queries", "[ut][SINDIParallel]") {
    CandidateDiagnosisData data(2);
    for (uint64_t i = 0; i < data.values.size(); ++i) {
        data.values[i] = {static_cast<float>(16 - i), 1.0F};
    }
    auto index = data.Build(0, true);
    uint32_t unknown_term = 3;
    float unknown_value = 1;
    SparseVector unknown{1, &unknown_term, &unknown_value};
    auto normal = Dataset::Make()->NumElements(1)->SparseVectors(&data.query_vector)->Owner(false);
    auto empty = Dataset::Make()->NumElements(1)->SparseVectors(&unknown)->Owner(false);
    for (uint32_t slots : {1U, 4U}) {
        auto parameters = nlohmann::json{{"sindi",
                                          {{"window_parallelism", slots},
                                           {"n_candidate", 8},
                                           {"query_prune_ratio", 0},
                                           {"profile_cpu", true}}}};
        for (const auto& query : {normal, empty}) {
            SearchRequest request;
            request.query_ = query;
            request.topk_ = 4;
            request.params_str_ = parameters.dump();
            const auto direct = index->KnnSearch(query, 4, request.params_str_, nullptr);
            const auto via_request = index->SearchWithRequest(request);
            REQUIRE(candidate_results(via_request) == candidate_results(direct));
            REQUIRE(via_request->GetDim() == (query == empty ? 0 : 4));
            for (const auto& result : {direct, via_request}) {
                const auto stats = nlohmann::json::parse(result->GetStatistics());
                REQUIRE(stats["sindi_cpu_time_enabled"] == true);
                REQUIRE(stats["sindi_strategy"] == (slots == 1 ? "serial" : "accel_v1"));
#ifdef __linux__
                REQUIRE(stats["sindi_cpu_time_complete"] == true);
                REQUIRE(stats["sindi_search_cpu_us"].get<double>() >= 0);
                REQUIRE(stats["sindi_worker_cpu_us"] == 0);
#endif
                if (slots > 1) {
                    REQUIRE(stats["sindi_resources_ready"] == true);
                    REQUIRE(stats["sindi_candidate_capacity"] == 16);
                }
            }
        }
    }
    SearchRequest serial;
    serial.query_ = normal;
    serial.topk_ = 4;
    serial.params_str_ = R"({"sindi":{"n_candidate":8}})";
    const auto original = index->SearchWithRequest(serial);
    REQUIRE(original->GetDim() == 4);
    REQUIRE_FALSE(
        nlohmann::json::parse(original->GetStatistics()).contains("sindi_cpu_time_enabled"));
}

TEST_CASE("SINDI empty statistics retain prepared resource capacity",
          "[ut][SINDIParallel][SINDIEmptyResourceCapacity]") {
    CandidateDiagnosisData data(2);
    for (uint64_t i = 0; i < data.values.size(); ++i) {
        data.values[i] = {static_cast<float>(16 - i), 1.0F};
    }
    auto index = data.Build(3, true);
    auto normal = Dataset::Make()->NumElements(1)->SparseVectors(&data.query_vector)->Owner(false);
    const std::string parameters =
        R"({"sindi":{"window_parallelism":4,"n_candidate":8,"query_prune_ratio":0}})";
    const auto reference =
        nlohmann::json::parse(index->KnnSearch(normal, 4, parameters, nullptr)->GetStatistics());
    REQUIRE(reference["sindi_cpu_slots"].get<uint32_t>() > 0);
    REQUIRE(reference["sindi_worker_limit"].get<uint32_t>() ==
            std::min(3U, reference["sindi_cpu_slots"].get<uint32_t>() - 1));
    uint32_t unknown_term = 3;
    float value = 1;
    SparseVector unknown{1, &unknown_term, &value};
    auto empty = Dataset::Make()->NumElements(1)->SparseVectors(&unknown)->Owner(false);
    SearchRequest request;
    request.query_ = empty;
    request.topk_ = 4;
    request.params_str_ = parameters;
    const auto direct = index->KnnSearch(empty, 4, parameters, nullptr);
    const auto via_request = index->SearchWithRequest(request);
    for (const auto& result : {direct, via_request}) {
        REQUIRE(result->GetDim() == 0);
        const auto stats = nlohmann::json::parse(result->GetStatistics());
        REQUIRE(stats["sindi_resources_ready"] == true);
        REQUIRE(stats["sindi_cpu_slots"] == reference["sindi_cpu_slots"]);
        REQUIRE(stats["sindi_worker_limit"] == reference["sindi_worker_limit"]);
        REQUIRE(stats["sindi_granted_slots"] == 0);
        REQUIRE(stats["sindi_windows_processed"] == 0);
    }
}

TEST_CASE("SINDI CPU timers are opt in and stop once", "[ut][SINDIParallel]") {
    SindiCpuTime disabled;
    {
        SindiCpuTimer timer(false, disabled);
    }
    REQUIRE_FALSE(disabled.available);
    REQUIRE(disabled.nanoseconds == 0);
    SindiCpuTime cpu;
    SindiCpuTimer timer(true, cpu);
    volatile uint64_t work = 0;
    for (uint64_t i = 0; i < 10000; ++i) {
        work = work + i;
    }
    timer.Stop();
    const auto measured = cpu.nanoseconds;
    timer.Stop();
    REQUIRE(work == 49995000);
    REQUIRE(cpu.nanoseconds == measured);
#ifdef __linux__
    REQUIRE(cpu.available);
    REQUIRE(cpu.nanoseconds > 0);
#endif
}

TEST_CASE("SINDI global candidate merge uses one complete ordering", "[ut][SINDIParallel]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    using Candidate = vsag::SindiCandidate;
    const std::array<Candidate, 6> candidates{Candidate{1.0F, 7},
                                              Candidate{1.0F, 2},
                                              Candidate{1.0F, 5},
                                              Candidate{0.0F, 9},
                                              Candidate{1.0F, 1},
                                              Candidate{2.0F, 0}};
    std::vector<Candidate> sorted(candidates.begin(), candidates.end());
    std::sort(sorted.begin(), sorted.end());
    for (uint64_t capacity : {0U, 1U, 3U, 6U}) {
        auto order = sorted;
        auto expected = sorted;
        expected.resize(capacity);
        do {
            vsag::SindiCandidateHeap heap(CompareByFirst{true},
                                          vsag::Vector<Candidate>(allocator.get()));
            for (const auto& candidate : order) {
                vsag::SindiMergeCandidate(heap, candidate, capacity);
            }
            // Exercise the same transfer type as the production partition merge.
            MaxHeap output(CompareByFirst{true}, vsag::Vector<Candidate>(allocator.get()));
            output = std::move(heap);
            std::vector<Candidate> actual;
            while (not output.empty()) {
                actual.push_back(output.top());
                output.pop();
            }
            std::sort(actual.begin(), actual.end());
            REQUIRE(actual == expected);
        } while (std::next_permutation(order.begin(), order.end()));
    }
}

#ifdef __linux__
TEST_CASE("SINDI cold resource contract child", "[.][SindiResourceCold]") {
    const auto* mode = std::getenv("VSAG_TEST_SINDI_RESOURCE_MODE");
    REQUIRE(mode != nullptr);
    const bool zero = std::string(mode) == "zero";
    REQUIRE(setenv("VSAG_SINDI_MAX_CANDIDATES", "1024", 1) == 0);
    if (std::string(mode) == "limits") {
        // This child owns its environment; failures cannot contaminate other cases.
        for (const auto* value :
             {"", "abc", "-1", "+1", " 1", "1x", "0", "4294967296", "18446744073709551616"}) {
            CAPTURE(value);
            REQUIRE(setenv("VSAG_SINDI_MAX_CANDIDATES", value, 1) == 0);
            try {
                (void)SindiParallelPlan::Make(4, 1, 1, 1);
                FAIL("invalid deployment capacity was accepted");
            } catch (const VsagException& error) {
                REQUIRE(error.error_.type == ErrorType::INVALID_ARGUMENT);
                REQUIRE(std::string(error.what()).find("VSAG_SINDI_MAX_CANDIDATES") !=
                        std::string::npos);
            }
        }
        REQUIRE(setenv("VSAG_SINDI_MAX_CANDIDATES", "1024", 1) == 0);
        REQUIRE(SindiParallelPlan::Make(4, 8, 2, 2).capacity == 16);
        REQUIRE(unsetenv("VSAG_SINDI_MAX_CANDIDATES") == 0);
        REQUIRE(SindiParallelPlan::Make(4, 8, 2, 2).capacity == 16);
        return;
    }
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    auto params = std::make_shared<SINDIParameter>();
    params->immutable = true;
    params->term_id_limit = 4;
    params->window_size = 4;
    auto index = std::make_unique<SINDI>(params, common);
    uint32_t term = 1;
    float value = 1;
    std::vector<SparseVector> vectors(80, SparseVector{1, &term, &value});
    std::vector<int64_t> labels(80);
    std::iota(labels.begin(), labels.end(), int64_t{100});
    auto data = Dataset::Make()
                    ->NumElements(80)
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->Owner(false);
    REQUIRE(index->Build(data).empty());
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(vectors.data())->Owner(false);
    const std::string parameters =
        R"({"sindi":{"window_parallelism":4,"n_candidate":16,"query_prune_ratio":0}})";
    const auto thread_count = [] {
        uint64_t count = 0;
        for (const auto& entry : std::filesystem::directory_iterator("/proc/self/task")) {
            (void)entry;
            ++count;
        }
        return count;
    };
    const auto wait_until = [](const auto& ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!ready()) {
            if (std::chrono::steady_clock::now() >= deadline)
                return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    };
    const auto wait_for_thread_count = [&](uint64_t expected) {
        return wait_until([&] { return thread_count() == expected; });
    };
    // Initialize generic threading separately: TSan can retain a housekeeping
    // thread after the first std::async. This does not warm any VSAG search or
    // query resource, whose exact thread-count deltas remain checked below.
    const auto warmup_tid =
        std::async(std::launch::async, [] { return syscall(SYS_gettid); }).get();
    REQUIRE(warmup_tid > 0);
    // Linux can still list a joined thread in /proc. Exclude only the warm-up
    // task before sampling, keeping any persistent runtime threads in the baseline.
    const auto warmup_task = "/proc/self/task/" + std::to_string(warmup_tid);
    CAPTURE(warmup_tid);
    REQUIRE(wait_until([&] { return !std::filesystem::exists(warmup_task); }));
    const auto before = thread_count();
    const auto require_same_result = [](const DatasetPtr& actual, const DatasetPtr& expected) {
        REQUIRE(actual->GetDim() == expected->GetDim());
        for (int64_t i = 0; i < expected->GetDim(); ++i) {
            REQUIRE(actual->GetIds()[i] == expected->GetIds()[i]);
            REQUIRE(actual->GetDistances()[i] == expected->GetDistances()[i]);
        }
    };
    const auto serial_parameters = [&](const std::string& text) {
        auto json = nlohmann::json::parse(text);
        json["sindi"]["window_parallelism"] = 1;
        return json.dump();
    };
    const auto baseline = index->KnnSearch(query, 8, serial_parameters(parameters), nullptr);
    const auto require_serial_fallback = [&] {
        auto result = index->KnnSearch(query, 8, parameters, nullptr);
        require_same_result(result, baseline);
        REQUIRE(result->GetStatistics({"sindi_strategy"}).at(0) == "\"serial\"");
        REQUIRE(result->GetStatistics({"sindi_resources_ready"}).at(0) == "false");
        REQUIRE(result->GetStatistics({"sindi_granted_slots"}).at(0) == "1");
        REQUIRE(result->GetStatistics({"sindi_worker_limit"}).at(0) == "0");
        REQUIRE(thread_count() == before);
    };
    require_serial_fallback();
    // A huge ratio would fail the partition capacity limit. Original serial
    // search ignores it, so this detects accidentally using a one-slot plan.
    auto large_ratio = nlohmann::json::parse(parameters);
    large_ratio["sindi"]["parallel_n_candidate_ratio"] = 1000000;
    require_same_result(index->KnnSearch(query, 8, large_ratio.dump(), nullptr), baseline);
    auto ordinary_filter = std::make_shared<SlotFilter>();
    const auto filtered_baseline =
        index->KnnSearch(query, 8, serial_parameters(parameters), ordinary_filter);
    auto filtered = index->KnnSearch(query, 8, parameters, ordinary_filter);
    require_same_result(filtered, filtered_baseline);
    REQUIRE(thread_count() == before);
    auto provider = std::make_shared<IndependentFilters>();
    auto leased = index->KnnSearch(query, 8, parameters, provider);
    require_same_result(leased, filtered_baseline);
    REQUIRE(provider->probe->live == 0);
    auto budget = nlohmann::json::parse(parameters);
    budget["sindi"]["filter_callback_limit"] = 3;
    require_same_result(
        index->KnnSearch(query, 8, budget.dump(), ordinary_filter),
        index->KnnSearch(query, 8, serial_parameters(budget.dump()), ordinary_filter));
    auto timeout = nlohmann::json::parse(parameters);
    timeout["sindi"]["timeout_ms"] = 0;
    auto timed_fallback = index->KnnSearch(query, 8, timeout.dump(), nullptr);
    auto timed_baseline = index->KnnSearch(query, 8, serial_parameters(timeout.dump()), nullptr);
    require_same_result(timed_fallback, timed_baseline);
    REQUIRE(timed_fallback->GetStatistics({"is_timeout"}) ==
            timed_baseline->GetStatistics({"is_timeout"}));
    SearchRequest request;
    request.query_ = query;
    request.topk_ = 8;
    request.params_str_ = parameters;
    require_same_result(index->SearchWithRequest(request), baseline);
    auto failed = std::make_shared<ConcurrencyProbe>();
    failed->fail = true;
    REQUIRE_THROWS(index->KnnSearch(query, 8, parameters, std::make_shared<SlotFilter>(failed)));
    REQUIRE_THROWS(index->KnnSearch(query, 8, R"({"sindi":{"window_parallelism":0}})", nullptr));
    REQUIRE_THROWS(std::make_shared<SearchExecutionContext>(513));
    require_serial_fallback();
    common.search_resources_ = std::make_shared<SearchExecutionContext>(zero ? 0 : 3);
    // Bind the already-created resource while constructing an index, never in a query.
    auto old_index = std::move(index);
    index = std::make_unique<SINDI>(params, common);
    REQUIRE(index->Build(data).empty());
    const auto prepared_threads = thread_count();
    auto result = index->KnnSearch(query, 8, parameters, nullptr);
    REQUIRE(result->GetDim() == 8);
    REQUIRE(result->GetStatistics({"sindi_resources_ready"}).at(0) == "true");
    REQUIRE(result->GetStatistics({"sindi_candidate_capacity"}).at(0) == "32");
    for (double ratio : {1., 2., 4., 1000000.}) {
        auto explicit_serial = nlohmann::json::parse(serial_parameters(parameters));
        explicit_serial["sindi"]["parallel_n_candidate_ratio"] = ratio;
        auto serial_result = index->KnnSearch(query, 8, explicit_serial.dump(), nullptr);
        require_same_result(serial_result, baseline);
        REQUIRE(serial_result->GetStatistics({"dist_cmp", "distance_evaluations"}) ==
                baseline->GetStatistics({"dist_cmp", "distance_evaluations"}));
    }
    const auto limit = std::stoull(result->GetStatistics({"sindi_worker_limit"}).at(0));
    REQUIRE(limit <= 3);
    if (zero)
        REQUIRE(limit == 0);
    REQUIRE(prepared_threads == before + limit);
    REQUIRE(thread_count() == prepared_threads);
    std::vector<std::future<DatasetPtr>> queries;
    for (uint32_t i = 0; i < 8; ++i) {
        queries.push_back(std::async(
            std::launch::async, [&] { return index->KnnSearch(query, 8, parameters, nullptr); }));
    }
    for (auto& future : queries) REQUIRE(future.get()->GetDim() == 8);
    queries.clear();
    const bool queries_restored = wait_for_thread_count(prepared_threads);
    CAPTURE(prepared_threads, thread_count());
    REQUIRE(queries_restored);
    // An unrelated index without the capability keeps serial behavior even now.
    require_same_result(old_index->KnnSearch(query, 8, parameters, nullptr), baseline);
    index.reset();
    const bool index_restored = wait_for_thread_count(prepared_threads);
    CAPTURE(prepared_threads, thread_count());
    REQUIRE(index_restored);
}

TEST_CASE("SINDI resource contract is checked in fresh processes", "[ut][SINDIParallel]") {
    for (const std::string mode : {"zero", "workers", "limits"}) {
        std::vector<std::string> environment;
        for (char** entry = environ; *entry != nullptr; ++entry) {
            const std::string value(*entry);
            if (value.find("VSAG_TEST_SINDI_RESOURCE_MODE=") != 0)
                environment.push_back(value);
        }
        environment.push_back("VSAG_TEST_SINDI_RESOURCE_MODE=" + mode);
        std::vector<char*> env;
        for (auto& value : environment) env.push_back(value.data());
        env.push_back(nullptr);
        char executable[] = "/proc/self/exe";
        char filter[] = "[SindiResourceCold]";
        char* arguments[]{executable, filter, nullptr};
        pid_t child = 0;
        REQUIRE(posix_spawn(&child, executable, nullptr, nullptr, arguments, env.data()) == 0);
        int status = 0;
        REQUIRE(waitpid(child, &status, 0) == child);
        REQUIRE(WIFEXITED(status));
        REQUIRE(WEXITSTATUS(status) == 0);
    }
}
#endif

TEST_CASE("SINDI concentrated matches retain TopK with omitted candidate count",
          "[ut][SINDIParallel][SINDIConcentratedTopK]") {
    CandidateDiagnosisData data(1);
    data.query_values[0] = 1;
    for (uint32_t i = 12; i < 16; ++i) {
        data.values[i][0] = static_cast<float>(i);
    }
    for (uint32_t workers : {0U, 3U}) {
        auto index = data.Build(workers);
        auto query =
            Dataset::Make()->NumElements(1)->SparseVectors(&data.query_vector)->Owner(false);
        const auto serial =
            index->KnnSearch(query, 4, R"({"sindi":{"query_prune_ratio":0}})", nullptr);
        for (uint32_t slots : {2U, 4U, 8U}) {
            const auto params = nlohmann::json{
                {"sindi", {{"window_parallelism", slots}, {"query_prune_ratio", 0}}}};
            const auto parallel = index->KnnSearch(query, 4, params.dump(), nullptr);
            REQUIRE(parallel->GetDim() == 4);
            REQUIRE(candidate_results(parallel) == candidate_results(serial));
            const auto stats = nlohmann::json::parse(parallel->GetStatistics());
            REQUIRE(stats["sindi_execution_complete"] == true);
            REQUIRE(stats["sindi_stop_reason"] == "none");
            REQUIRE(stats["sindi_candidate_capacity"] == 8);
            REQUIRE(stats["sindi_partitions"] == 2);
        }
    }
}

TEST_CASE("SINDI range entry points omit KNN CPU diagnostics", "[ut][SINDIParallel]") {
    CandidateDiagnosisData data(1);
    for (auto& value : data.values) value[0] = 1;
    auto index = data.Build(0);
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(&data.query_vector)->Owner(false);
    SearchRequest request;
    request.query_ = query;
    request.mode_ = SearchMode::RANGE_SEARCH;
    request.radius_ = 1;
    request.params_str_ = R"({"sindi":{"profile_cpu":true}})";
    const auto direct = index->RangeSearch(query, request.radius_, request.params_str_, nullptr);
    const auto via_request = index->SearchWithRequest(request);
    REQUIRE(direct->GetDim() > 0);
    REQUIRE(candidate_results(via_request) == candidate_results(direct));
    for (const auto& result : {direct, via_request}) {
        const auto stats = nlohmann::json::parse(result->GetStatistics());
        REQUIRE_FALSE(stats.contains("sindi_cpu_time_enabled"));
        REQUIRE_FALSE(stats.contains("sindi_strategy"));
    }
}
