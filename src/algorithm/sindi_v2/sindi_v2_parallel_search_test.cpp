// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "algorithm/sindi_v2/sindi_v2.h"
#include "datacell/immutable_sindi_term_datacell.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/searcher/search_execution_context.h"
#include "impl/searcher/sindi_parallel_search.h"
#include "io/async_io/async_io_parameter.h"
#include "io/memory_block_io/memory_block_io_parameter.h"
#include "io/memory_io/memory_io_parameter.h"
#include "unittest.h"
#include "vsag/engine.h"
#include "vsag_exception.h"

using namespace vsag;

namespace {
struct FilterCounters {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint32_t> leases{0};
    std::atomic<uint32_t> acquired{0};
};

class PredicateFilter final : public Filter {
public:
    PredicateFilter(std::shared_ptr<FilterCounters> counters,
                    bool fail = false,
                    std::function<bool(int64_t)> predicate = {})
        : counters_(std::move(counters)), fail_(fail), predicate_(std::move(predicate)) {
    }
    bool
    CheckValid(int64_t id) const override {
        if (entered_.exchange(true)) {
            throw std::logic_error("one evaluator entered concurrently");
        }
        struct Reset {
            std::atomic<bool>& entered;
            ~Reset() {
                entered.store(false);
            }
        } reset{entered_};
        ++counters_->calls;
        if (fail_)
            throw std::runtime_error("injected filter failure");
        return predicate_ ? predicate_(id) : id % 3 != 0;
    }

private:
    std::shared_ptr<FilterCounters> counters_;
    bool fail_;
    std::function<bool(int64_t)> predicate_;
    mutable std::atomic<bool> entered_{false};
};

class IndependentFilter final : public Filter, public ConcurrentFilterProvider {
public:
    explicit IndependentFilter(bool fail = false) : fail_(fail) {
    }
    bool
    CheckValid(int64_t) const override {
        throw std::logic_error("provider must lease an evaluator");
    }
    std::unique_ptr<ConcurrentFilterLease>
    TryLease(uint32_t maximum) const override {
        struct Lease final : ConcurrentFilterLease {
            explicit Lease(std::shared_ptr<FilterCounters> counters)
                : counters(std::move(counters)) {
                ++this->counters->leases;
                ++this->counters->acquired;
            }
            ~Lease() override {
                --counters->leases;
            }
            std::shared_ptr<FilterCounters> counters;
        };
        auto lease = std::make_unique<Lease>(counters);
        for (uint32_t i = 0; i < maximum; ++i) {
            lease->evaluators.push_back(
                std::make_shared<PredicateFilter>(counters, fail_, predicate));
        }
        return lease;
    }
    std::shared_ptr<FilterCounters> counters{std::make_shared<FilterCounters>()};
    std::function<bool(int64_t)> predicate;

private:
    bool fail_;
};

class BoundedFilter final : public Filter, public ConcurrentFilterProvider {
    struct Budget {
        std::mutex mutex;
        uint32_t available{4};
    };
    struct Lease final : ConcurrentFilterLease {
        Lease(std::shared_ptr<Budget> budget, std::shared_ptr<FilterCounters> counters)
            : budget(std::move(budget)), counters(std::move(counters)) {
            ++this->counters->leases;
        }
        ~Lease() override {
            std::lock_guard<std::mutex> lock(budget->mutex);
            budget->available += count;
            --counters->leases;
        }
        std::shared_ptr<Budget> budget;
        std::shared_ptr<FilterCounters> counters;
        uint32_t count{0};
    };

public:
    explicit BoundedFilter(uint32_t capacity = 4) {
        budget_->available = capacity;
    }
    bool
    CheckValid(int64_t) const override {
        throw std::logic_error("lease required");
    }
    std::unique_ptr<ConcurrentFilterLease>
    TryLease(uint32_t maximum) const override {
        auto lease = std::make_unique<Lease>(budget_, counters);
        {
            std::lock_guard<std::mutex> lock(budget_->mutex);
            lease->count = std::min(maximum, budget_->available);
            budget_->available -= lease->count;
        }
        if (lease->count == 0) {
            return nullptr;
        }
        for (uint32_t i = 0; i < lease->count; ++i) {
            lease->evaluators.push_back(std::make_shared<PredicateFilter>(
                counters, false, predicate_factory ? predicate_factory() : predicate));
        }
        return lease;
    }
    uint32_t
    Available() const {
        std::lock_guard<std::mutex> lock(budget_->mutex);
        return budget_->available;
    }
    std::shared_ptr<FilterCounters> counters{std::make_shared<FilterCounters>()};
    std::function<bool(int64_t)> predicate;
    std::function<std::function<bool(int64_t)>()> predicate_factory;

private:
    std::shared_ptr<Budget> budget_{std::make_shared<Budget>()};
};

void
SetSlotBudget(SearchExecutionContext& context, uint32_t slots) {
    auto pool = Engine::CreateThreadPool(slots - 1);
    if (!pool.has_value()) {
        throw std::runtime_error("test worker startup failed");
    }
    context.pool = std::make_shared<SafeThreadPool>(pool.value());
    context.slots = slots;
    context.limit = slots - 1;
}

void
SameResults(const DatasetPtr& actual, const DatasetPtr& expected) {
    REQUIRE(actual->GetDim() == expected->GetDim());
    for (int64_t i = 0; i < actual->GetDim(); ++i) {
        REQUIRE(actual->GetIds()[i] == expected->GetIds()[i]);
        REQUIRE(actual->GetDistances()[i] == expected->GetDistances()[i]);
    }
}
}  // namespace

namespace {
void
CheckPartitionScores(bool extension) {
    const auto quantization = GENERATE(SparseValueQuantizationType::FP32,
                                       SparseValueQuantizationType::FP16,
                                       SparseValueQuantizationType::SQ8);
    const bool reorder = GENERATE(false, true);
    const uint32_t workers = GENERATE(0U, 3U);
    const auto release = GENERATE(SearchExecutionRelease::PHASE, SearchExecutionRelease::TASK);
    const bool fair = GENERATE(false, true);
    const bool remap = GENERATE(false, true);

    // Keep both release policies under contention, plus the FP16 fallback and SQ8 worker paths.
    const bool representative =
        (quantization == SparseValueQuantizationType::FP32 && !reorder && workers == 3 && fair &&
         !remap) ||
        (quantization == SparseValueQuantizationType::FP16 && reorder && workers == 0 &&
         release == SearchExecutionRelease::PHASE && !fair && remap) ||
        (quantization == SparseValueQuantizationType::SQ8 && reorder && workers == 3 &&
         release == SearchExecutionRelease::TASK && !fair && remap);
    if (representative == extension) {
        return;
    }
    CAPTURE(quantization, reorder, workers, release, fair, remap);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = 3;
    common.search_resources_ = std::make_shared<SearchExecutionContext>(workers, release);
    common.search_resources_->fair_backfill = fair;
    auto parameters = std::make_shared<SINDIV2Parameter>();
    parameters->term_id_limit = 8;
    parameters->window_size = 5;
    parameters->immutable = true;
    parameters->doc_prune_ratio = 0.0F;
    parameters->use_reorder = reorder;
    parameters->remap_term_ids = remap;
    parameters->rerank_type = "fp16";
    parameters->use_quantization = quantization != SparseValueQuantizationType::FP32;
    parameters->sparse_value_quant_type = quantization;
    parameters->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameters->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    SINDIV2 index(parameters, common);

    // Unique scores, overlapping terms, and a partial final window provide
    // an exact reference without local candidate truncation.
    constexpr uint64_t count = 37;
    std::array<uint32_t, 3> terms{1, 2, 3};
    std::vector<std::array<float, 3>> weights(count);
    std::vector<SparseVector> vectors(count);
    std::vector<int64_t> labels(count);
    for (uint64_t i = 0; i < count; ++i) {
        weights[i] = {1.0F + static_cast<float>(i), 0.2F, 0.1F};
        vectors[i] = SparseVector{3, terms.data(), weights[i].data()};
        labels[i] = static_cast<int64_t>(100 + i);
    }
    auto base = Dataset::Make();
    base->NumElements(count)->Ids(labels.data())->SparseVectors(vectors.data())->Owner(false);
    REQUIRE(index.Build(base).empty());
    std::array<uint32_t, 2> query_terms{1, 3};
    std::array<float, 2> query_weights{1.0F, 0.5F};
    SparseVector sparse{2, query_terms.data(), query_weights.data()};
    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(&sparse)->Owner(false);
    const auto request = [](uint32_t p, uint64_t budget) {
        auto text = fmt::format(R"({{"sindi_v2":{{"window_parallelism":{},"n_candidate":37,
            "query_prune_ratio":0,"term_prune_ratio":0,"term_retain_threshold":0,
            "filter_callback_limit":{},"profile_search":true,"diagnose_search":true}}}})",
                                p,
                                budget);
        return text;
    };
    // Each local quota exceeds its window's document count, so this fixture
    // has no local truncation. Exact comparisons here do not assert that pruned
    // or quota-limited approximate searches must reproduce serial IDs.
    auto serial_filter = std::make_shared<PredicateFilter>(std::make_shared<FilterCounters>());
    const auto serial = index.KnnSearch(query, 5, request(1, 0), serial_filter);
    for (const auto p : {2U, 4U}) {
        auto filter = std::make_shared<IndependentFilter>();
        const auto parallel = index.KnnSearch(query, 5, request(p, 0), filter);
        SameResults(parallel, serial);
        REQUIRE(parallel->GetStatistics({"sindi_v2_strategy"})[0] == "\"partition_search\"");
        REQUIRE(parallel->GetStatistics({"sindi_v2_execution_complete"})[0] == "true");
        const auto plan_stats = parallel->GetStatistics({"sindi_v2_partitions",
                                                         "sindi_v2_candidate_capacity",
                                                         "sindi_v2_n_candidate",
                                                         "sindi_v2_routed_windows",
                                                         "sindi_v2_windows_consumed"});
        REQUIRE(std::stoull(plan_stats[0]) == 8);
        REQUIRE(std::stoull(plan_stats[1]) == 74);
        REQUIRE(std::stoull(plan_stats[2]) == 37);
        REQUIRE(plan_stats[3] == plan_stats[4]);
        const auto admission = parallel->GetStatistics({"sindi_v2_admission_callers",
                                                        "sindi_v2_admission_busy",
                                                        "sindi_v2_completed_extra_released",
                                                        "sindi_v2_granted_slots",
                                                        "sindi_v2_pool_missing",
                                                        "sindi_v2_cpu_limited"});
        REQUIRE(admission[0] == "1");
        REQUIRE(admission[1] == "0");
        if (fair && workers != 0) {
            REQUIRE(std::stoull(admission[2]) >= std::stoull(admission[3]) - 1);
        } else {
            REQUIRE(std::stoull(admission[2]) ==
                    (release == SearchExecutionRelease::TASK ? std::stoull(admission[3]) - 1 : 0));
        }
        // Without a pool the executor requests only the caller, even on a one-slot host.
        const auto helpers = std::min(workers, common.search_resources_->slots - 1);
        REQUIRE(admission[4] == (helpers == 0 ? "true" : "false"));
        const bool cpu_limited = helpers != 0 && p - 1 > helpers;
        REQUIRE(admission[5] == (cpu_limited ? "true" : "false"));
        REQUIRE(filter->counters->leases.load() == 0);
        REQUIRE(common.search_resources_->busy == 0);
        REQUIRE(common.search_resources_->callers == 0);
    }
    SECTION("three CPU slots limit a four-way request without changing scores") {
        if (workers != 0) {
            SetSlotBudget(*common.search_resources_, 3);
            auto filter = std::make_shared<IndependentFilter>();
            const auto result = index.KnnSearch(query, 5, request(4, 0), filter);
            SameResults(result, serial);
            REQUIRE(result->GetStatistics({"sindi_v2_cpu_limited"})[0] == "true");
        }
    }
    SECTION("initially single-slot query acquires helpers after resources return") {
        if (fair && workers != 0) {
            SetSlotBudget(*common.search_resources_, 4);
            auto blocker = std::make_unique<SearchExecutionReservation>(*common.search_resources_);
            blocker->extra = common.search_resources_->TryReserve(3);
            REQUIRE(blocker->extra == 3);
            std::promise<void> entered, release_gate;
            auto gate = release_gate.get_future().share();
            std::atomic<bool> once{false};
            auto filter = std::make_shared<IndependentFilter>();
            filter->predicate = [&](int64_t id) {
                if (!once.exchange(true)) {
                    entered.set_value();
                    gate.wait();
                }
                return id % 3 != 0;
            };
            auto search = std::async(std::launch::async, [&] {
                return index.KnnSearch(query, 5, request(4, 0), filter);
            });
            const bool started =
                entered.get_future().wait_for(std::chrono::seconds(2)) == std::future_status::ready;
            // Always unblock the borrowed-state task before asserting a failed rendezvous.
            blocker.reset();
            release_gate.set_value();
            auto result = search.get();
            REQUIRE(started);
            SameResults(result, serial);
            REQUIRE(std::stoull(result->GetStatistics({"sindi_v2_granted_slots"})[0]) > 1);
            REQUIRE(std::stoull(result->GetStatistics({"sindi_v2_completed_extra_released"})[0]) >
                    0);
            REQUIRE(common.search_resources_->busy == 0);
            REQUIRE(common.search_resources_->callers == 0);
            REQUIRE(filter->counters->leases == 0);
        }
    }
    SECTION("bounded filters remain available to another CPU-starved caller") {
        if (fair && workers != 0) {
            SetSlotBudget(*common.search_resources_, 4);
            auto blocker = std::make_unique<SearchExecutionReservation>(*common.search_resources_);
            blocker->extra = common.search_resources_->TryReserve(3);
            REQUIRE(blocker->extra == 3);
            std::promise<void> entered, release_gate;
            auto gate = release_gate.get_future().share();
            std::atomic<bool> once{false};
            auto filter = std::make_shared<BoundedFilter>();
            filter->predicate = [&](int64_t id) {
                if (!once.exchange(true)) {
                    entered.set_value();
                    gate.wait();
                }
                return id % 3 != 0;
            };
            auto first = std::async(std::launch::async, [&] {
                return index.KnnSearch(query, 5, request(4, 0), filter);
            });
            const auto entered_status = entered.get_future().wait_for(std::chrono::seconds(2));
            DatasetPtr second;
            std::exception_ptr failure;
            if (entered_status == std::future_status::ready) {
                try {
                    second = index.KnnSearch(query, 5, request(4, 0), filter);
                } catch (...) {
                    failure = std::current_exception();
                }
            }
            blocker.reset();
            release_gate.set_value();
            auto result = first.get();
            REQUIRE(entered_status == std::future_status::ready);
            REQUIRE(failure == nullptr);
            REQUIRE(second != nullptr);
            SameResults(second, serial);
            SameResults(result, serial);
            REQUIRE(std::stoull(second->GetStatistics({"sindi_v2_granted_slots"})[0]) == 1);
            REQUIRE(std::stoull(result->GetStatistics({"sindi_v2_granted_slots"})[0]) > 1);
            REQUIRE(filter->Available() == 4);
            REQUIRE(filter->counters->leases == 0);
            REQUIRE(common.search_resources_->busy == 0);
            REQUIRE(common.search_resources_->callers == 0);
        }
    }
    SECTION("filter lease return refills a caller without another CPU event") {
        if (fair && workers != 0) {
            const bool nested = GENERATE(false, true);
            SetSlotBudget(*common.search_resources_, 4);
            auto blocker = std::make_unique<SearchExecutionReservation>(*common.search_resources_);
            blocker->extra = common.search_resources_->TryReserve(3);
            REQUIRE(blocker->extra == 3);
            std::promise<void> entered_first, entered_second, entered_helper, free_first,
                free_second;
            auto first_gate = free_first.get_future().share();
            auto second_gate = free_second.get_future().share();
            std::atomic<uint32_t> sequence{0};
            auto filter = std::make_shared<BoundedFilter>(2);
            filter->predicate_factory = [&] {
                // Identify evaluator instances, not worker threads: a helper can reuse
                // the same thread that just finished the nested query.
                return [&, first = true](int64_t id) mutable {
                    const auto position = first ? sequence.fetch_add(1) : 3;
                    first = false;
                    if (position == 0) {
                        entered_first.set_value();
                        first_gate.wait();
                    }
                    if (position == 1) {
                        entered_second.set_value();
                        second_gate.wait();
                    }
                    if (position == 2) {
                        entered_helper.set_value();
                    }
                    return id % 3 != 0;
                };
            };
            auto first = std::async(std::launch::async, [&] {
                return index.KnnSearch(query, 5, request(4, 0), filter);
            });
            const auto first_status = entered_first.get_future().wait_for(std::chrono::seconds(2));
            const auto second_search = [&] {
                return index.KnnSearch(query, 5, request(nested ? 4 : 1, 0), filter);
            };
            auto second = nested ? common.search_resources_->pool->GeneralEnqueue(second_search)
                                 : std::async(std::launch::async, second_search);
            const auto second_status =
                entered_second.get_future().wait_for(std::chrono::seconds(2));
            const bool both_entered = first_status == std::future_status::ready &&
                                      second_status == std::future_status::ready;
            blocker.reset();
            free_second.set_value();
            if (!both_entered) {
                free_first.set_value();
            }
            DatasetPtr second_result;
            std::exception_ptr second_error;
            try {
                second_result = second.get();
            } catch (...) {
                second_error = std::current_exception();
            }
            const auto helper_status =
                entered_helper.get_future().wait_for(std::chrono::seconds(2));
            if (both_entered) {
                free_first.set_value();
            }
            auto result = first.get();
            REQUIRE(first_status == std::future_status::ready);
            REQUIRE(second_status == std::future_status::ready);
            REQUIRE(second_error == nullptr);
            REQUIRE(helper_status == std::future_status::ready);
            REQUIRE(second_result != nullptr);
            SameResults(second_result, serial);
            SameResults(result, serial);
            REQUIRE(std::stoull(result->GetStatistics({"sindi_v2_helper_deferrals"})[0]) > 0);
            REQUIRE(std::stoull(result->GetStatistics({"sindi_v2_helper_launches"})[0]) > 0);
            REQUIRE(filter->Available() == 2);
            REQUIRE(filter->counters->leases == 0);
            REQUIRE(common.search_resources_->busy == 0);
            REQUIRE(common.search_resources_->callers == 0);
        }
    }
    SECTION("basic execution counters remain available without timed profiling") {
        auto options = JsonType::Parse(request(4, 0));
        options["sindi_v2"]["profile_search"].SetBool(false);
        options["sindi_v2"]["diagnose_search"].SetBool(false);
        const auto result = index.KnnSearch(query, 5, options.Dump(), nullptr);
        SameResults(result, index.KnnSearch(query, 5, request(1, 0), nullptr));
        const auto stats = result->GetStatistics(
            {"sindi_v2_profile_enabled", "sindi_v2_windows_computed", "sindi_v2_windows_consumed"});
        REQUIRE(stats[0] == "false");
        REQUIRE(stats[1] == "8");
        REQUIRE(stats[2] == "8");
        REQUIRE(common.search_resources_->busy == 0);
    }
    SECTION("ordinary filters cannot silently stand in for independent evaluators") {
        REQUIRE_THROWS(
            index.KnnSearch(query,
                            5,
                            request(4, 0),
                            std::make_shared<PredicateFilter>(std::make_shared<FilterCounters>())));
        REQUIRE(common.search_resources_->busy == 0);
        REQUIRE(common.search_resources_->callers == 0);
    }
    SECTION("one callback budget spans all partitions") {
        auto filter = std::make_shared<IndependentFilter>();
        const auto result = index.KnnSearch(query, 5, request(4, 3), filter);
        REQUIRE(filter->counters->calls.load() <= 3);
        REQUIRE(result->GetStatistics({"sindi_v2_execution_complete"})[0] == "false");
        REQUIRE(filter->counters->leases.load() == 0);
    }
    SECTION("signed residuals cannot contaminate the next window") {
        if (quantization == SparseValueQuantizationType::FP32) {
            for (uint64_t i = 0; i < count; ++i) {
                weights[i] = {i < 5 ? -100.0F : i < 10 ? 100.0F : 1.0F, 0.0F, 0.0F};
            }
            SINDIV2 signed_index(parameters, common);
            REQUIRE(signed_index.Build(base).empty());
            const auto result = signed_index.KnnSearch(query, 5, request(4, 0), nullptr);
            REQUIRE(result->GetDim() == 5);
            for (int64_t i = 0; i < result->GetDim(); ++i) {
                REQUIRE(result->GetIds()[i] >= 105);
                REQUIRE(result->GetIds()[i] < 110);
                // Floating point accumulation may differ by a few ULPs; residual
                // contamination would instead change the winning IDs or score materially.
                REQUIRE(std::abs(result->GetDistances()[i] + 99.0F) < 0.0001F);
            }
        }
    }
    SECTION("deadline and filter failure drain resources and leave the index usable") {
        REQUIRE_THROWS(index.KnnSearch(
            query, 5, R"({"sindi_v2":{"window_parallelism":4,"timeout_ms":0}})", nullptr));
        const uint32_t attempts = fair && workers != 0 ? 10 : 1;
        for (uint32_t i = 0; i < attempts; ++i) {
            auto failing = std::make_shared<IndependentFilter>(true);
            REQUIRE_THROWS(index.KnnSearch(query, 5, request(4, 0), failing));
            if (fair && workers != 0) {
                REQUIRE(failing->counters->acquired.load() <= 4);
            }
            REQUIRE(failing->counters->leases.load() == 0);
        }
        REQUIRE(common.search_resources_->busy == 0);
        REQUIRE(common.search_resources_->callers == 0);
        SameResults(index.KnnSearch(query, 5, request(4, 0), nullptr),
                    index.KnnSearch(query, 5, request(1, 0), nullptr));
    }
    SECTION("SearchWithRequest shares candidate and threshold semantics") {
        SearchRequest search;
        search.query_ = query;
        search.topk_ = 5;
        search.params_str_ = request(4, 0);
        search.threshold_ = 0.0F;
        auto json = JsonType::Parse(request(1, 0));
        json["threshold"].SetFloat(0.0F);
        SameResults(index.SearchWithRequest(search),
                    index.KnnSearch(query, 5, json.Dump(), nullptr));
    }
    SECTION("missing resources lease a serial evaluator from a provider") {
        IndexCommonParam serial_common = common;
        serial_common.search_resources_.reset();
        SINDIV2 serial_index(parameters, serial_common);
        REQUIRE(serial_index.Build(base).empty());
        auto provider = std::make_shared<IndependentFilter>();
        const auto actual = serial_index.KnnSearch(query, 5, request(4, 0), provider);
        SameResults(actual,
                    serial_index.KnnSearch(
                        query,
                        5,
                        request(1, 0),
                        std::make_shared<PredicateFilter>(std::make_shared<FilterCounters>())));
        REQUIRE(provider->counters->leases.load() == 0);
        REQUIRE(actual->GetStatistics({"sindi_v2_fallback"})[0] == "\"no_resources\"");
    }
    SECTION("one window retains the parallel deadline with just the caller slot") {
        auto one_window = Dataset::Make()
                              ->NumElements(4)
                              ->Ids(labels.data())
                              ->SparseVectors(vectors.data())
                              ->Owner(false);
        SINDIV2 small_index(parameters, common);
        REQUIRE(small_index.Build(one_window).empty());
        const auto actual = small_index.KnnSearch(query, 5, request(4, 0), nullptr);
        SameResults(actual, small_index.KnnSearch(query, 5, request(1, 0), nullptr));
        REQUIRE(actual->GetStatistics({"sindi_v2_strategy"})[0] == "\"partition_search\"");
        REQUIRE(actual->GetStatistics({"sindi_v2_granted_slots"})[0] == "1");
        REQUIRE_THROWS(small_index.KnnSearch(
            query, 5, R"({"sindi_v2":{"window_parallelism":4,"timeout_ms":0}})", nullptr));
        REQUIRE(common.search_resources_->busy == 0);
        REQUIRE(common.search_resources_->callers == 0);
    }
    SECTION("logical deletion composes with leased filters and parallel requests") {
        REQUIRE(index.Remove({labels.back(), labels[30]}, RemoveMode::MARK_REMOVE) == 2);
        auto filter = std::make_shared<IndependentFilter>();
        filter->predicate = [](int64_t id) { return id % 2 == 0; };
        const auto expected = index.KnnSearch(query, 5, request(1, 0), filter);
        REQUIRE(expected->GetDim() == 5);
        REQUIRE(expected->GetIds()[0] == 134);
        for (int i = 0; i < expected->GetDim(); ++i) {
            REQUIRE(expected->GetIds()[i] != 130);
        }
        SearchRequest req;
        req.query_ = query;
        req.params_str_ = request(4, 0);
        req.topk_ = 5;
        req.filter_ = filter;
        req.enable_filter_ = true;
        auto result = index.SearchWithRequest(req);
        SameResults(result, expected);
        REQUIRE(result->GetStatistics({"sindi_v2_strategy"})[0] == "\"partition_search\"");
        REQUIRE(filter->counters->leases == 0);
    }
    SECTION("range remains serial when parallelism is requested") {
        const auto actual = index.RangeSearch(query, 2.0F, request(4, 0), nullptr, 10);
        SameResults(actual, index.RangeSearch(query, 2.0F, request(1, 0), nullptr, 10));
        REQUIRE(actual->GetStatistics({"sindi_v2_fallback"})[0] == "\"unsupported_mode\"");
    }
    SECTION("metadata routing keeps the same window order and boundary pruning") {
        std::vector<std::string> hosts(count);
        std::vector<int64_t> timestamps(count);
        for (uint64_t i = 0; i < count; ++i) {
            hosts[i] = i % 2 == 0 ? "host-a" : "host-b";
            timestamps[i] = (10 + i % 3) * SINDI_SECONDS_PER_DAY + i;
        }
        base->StringMetadata(SINDI_HOST_METADATA_NAME, hosts.data())
            ->Int64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME, timestamps.data());
        SINDIV2 metadata_index(parameters, common);
        REQUIRE(metadata_index.Build(base).empty());
        std::string host = "host-a";
        int64_t begin = 10 * SINDI_SECONDS_PER_DAY;
        int64_t end = 11 * SINDI_SECONDS_PER_DAY + 100;
        query->StringMetadata(SINDI_HOST_METADATA_NAME, &host)
            ->Int64Metadata(SINDI_PUBLISH_TIME_BEGIN_METADATA_NAME, &begin)
            ->Int64Metadata(SINDI_PUBLISH_TIME_END_METADATA_NAME, &end);
        auto serial_filter = std::make_shared<PredicateFilter>(std::make_shared<FilterCounters>());
        auto parallel_filter = std::make_shared<IndependentFilter>();
        const auto expected = metadata_index.KnnSearch(query, 5, request(1, 0), serial_filter);
        const auto actual = metadata_index.KnnSearch(query, 5, request(4, 0), parallel_filter);
        SameResults(actual, expected);
    }
    SECTION("concurrent callers share admission without sharing mutable window state") {
        const auto expected = index.KnnSearch(query, 5, request(1, 0), nullptr);
        std::vector<std::future<DatasetPtr>> futures;
        for (uint32_t i = 0; i < 4; ++i) {
            futures.emplace_back(std::async(std::launch::async, [&] {
                return index.KnnSearch(query, 5, request(4, 0), nullptr);
            }));
        }
        for (auto& future : futures) {
            SameResults(future.get(), expected);
        }
        REQUIRE(common.search_resources_->busy == 0);
        REQUIRE(common.search_resources_->callers == 0);
    }
    SECTION("queries already on the shared pool compute inline without nested joins") {
        if (common.search_resources_->pool) {
            const auto expected = index.KnnSearch(query, 5, request(1, 0), nullptr);
            auto nested = common.search_resources_->pool->GeneralEnqueue(
                [&] { return index.KnnSearch(query, 5, request(4, 0), nullptr); });
            const auto actual = nested.get();
            SameResults(actual, expected);
            REQUIRE(actual->GetStatistics({"sindi_v2_granted_slots"})[0] == "1");
        }
    }
}

}  // namespace

TEST_CASE("SINDIV2 partitions preserve scores when every local candidate fits",
          "[ut][SINDIV2][SINDIV2Parallel][test_tier]") {
    CheckPartitionScores(false);
}

TEST_CASE("SINDIV2 partition score configuration extension",
          "[ut][SINDIV2][SINDIV2Parallel][test_tier][nightly_matrix]") {
    CheckPartitionScores(true);
}

TEST_CASE("SINDIV2 partition options validate ratio and width",
          "[ut][SINDIV2][SINDIV2Parameter][SINDIV2Parallel]") {
    SINDIV2SearchParameter parameter;
    parameter.FromJson(JsonType::Parse(R"({"sindi_v2":{"window_parallelism":4,
        "profile_search":true,"diagnose_search":true}})"));
    REQUIRE(parameter.window_parallelism == 4);
    REQUIRE(parameter.profile_search);
    REQUIRE(parameter.diagnose_search);
    SINDIV2SearchParameter roundtrip;
    roundtrip.FromJson(parameter.ToJson());
    REQUIRE(roundtrip.window_parallelism == 4);
    REQUIRE(roundtrip.profile_search);
    REQUIRE_FALSE(roundtrip.parallel_rerank_reads);
    parameter.FromJson(JsonType::Parse(R"({"sindi_v2":{
        "parallel_rerank_reads":true}})"));
    SINDIV2SearchParameter read_options;
    read_options.FromJson(parameter.ToJson());
    REQUIRE(read_options.parallel_rerank_reads);
    parameter.FromJson(JsonType::Parse(R"({"sindi_v2":{}})"));
    REQUIRE_FALSE(parameter.parallel_rerank_reads);
    REQUIRE(roundtrip.parallel_n_candidate_ratio == 2.0);
    parameter.FromJson(JsonType::Parse(R"({"sindi_v2":{
        "parallel_n_candidate_ratio":4}})"));
    REQUIRE(parameter.parallel_n_candidate_ratio == 4.0);
    parameter.FromJson(JsonType::Parse(R"({"sindi_v2":{
        "parallel_n_candidate_ratio":1.0000000000000002}})"));
    REQUIRE(parameter.parallel_n_candidate_ratio == 1.0000000000000002);
    roundtrip.FromJson(parameter.ToJson());
    REQUIRE(roundtrip.parallel_n_candidate_ratio == parameter.parallel_n_candidate_ratio);
    for (const char* json : {R"({"sindi_v2":{"parallel_n_candidate_ratio":"2"}})",
                             R"({"sindi_v2":{"parallel_n_candidate_ratio":true}})",
                             R"({"sindi_v2":{"parallel_n_candidate_ratio":false}})",
                             R"({"sindi_v2":{"parallel_n_candidate_ratio":null}})",
                             R"({"sindi_v2":{"parallel_n_candidate_ratio":[]}})",
                             R"({"sindi_v2":{"parallel_n_candidate_ratio":{}}})"}) {
        CAPTURE(json);
        try {
            parameter.FromJson(JsonType::Parse(json));
            FAIL("non-numeric parallel_n_candidate_ratio was accepted");
        } catch (const VsagException& error) {
            REQUIRE(error.error_.type == ErrorType::INVALID_ARGUMENT);
            REQUIRE(std::string(error.what()).find("parallel_n_candidate_ratio must be a number") !=
                    std::string::npos);
        }
    }
    for (const char* json : {R"({"sindi_v2":{"window_parallelism":0}})",
                             R"({"sindi_v2":{"window_parallelism":17}})",
                             R"({"sindi_v2":{"window_parallelism":2.5}})",
                             R"({"sindi_v2":{"parallel_n_candidate_ratio":0.5}})",
                             R"({"sindi_v2":{"parallel_rerank_reads":1}})",
                             R"({"sindi_v2":{"parallel_rerank_reads":"true"}})",
                             R"({"sindi_v2":{"profile_search":"true"}})"}) {
        REQUIRE_THROWS(parameter.FromJson(JsonType::Parse(json)));
    }
}

TEST_CASE("SINDI partition planners bound quotas independently of granted workers",
          "[ut][SINDI][SINDIV2][SINDIV2Parallel]") {
    const auto normal = SindiParallelPlan::Make(658, 300, 2, 100);
    REQUIRE(normal.quotas.size() == 6);
    REQUIRE(std::accumulate(normal.quotas.begin(), normal.quotas.end(), uint64_t{0}) == 600);
    for (auto quota : normal.quotas) REQUIRE(quota == 100);
    const auto threshold = SindiParallelPlan::Make(658, 300, 2, 300);
    REQUIRE(threshold.quotas.size() == 2);
    REQUIRE(SindiParallelPlan::Make(658, 3000, 2, 100).quotas.size() == 16);
    REQUIRE(SindiParallelPlan::Make(3, 300, 2, 100).quotas.size() == 3);
}

TEST_CASE("SINDIV2 pruned partitions keep known high scores across repeated queue handoffs",
          "[ut][SINDIV2][SINDIV2Parallel][SINDIV2PrunedPartitions]") {
    const auto quantization = GENERATE(SparseValueQuantizationType::FP32,
                                       SparseValueQuantizationType::FP16,
                                       SparseValueQuantizationType::SQ8);
    const bool reorder = GENERATE(false, true);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = 4;
    common.search_resources_ = std::make_shared<SearchExecutionContext>(3);
    auto parameters = std::make_shared<SINDIV2Parameter>();
    parameters->term_id_limit = 8;
    parameters->window_size = 4;
    parameters->doc_prune_ratio = GENERATE(0.0F, 0.3F);
    parameters->immutable = true;
    parameters->use_reorder = reorder;
    parameters->remap_term_ids = GENERATE(false, true);
    parameters->rerank_type = "fp32";
    parameters->sparse_value_quant_type = quantization;
    parameters->use_quantization = quantization != SparseValueQuantizationType::FP32;
    parameters->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameters->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    constexpr uint32_t count = 320;
    std::array<uint32_t, 4> terms{1, 2, 3, 4};
    std::vector<std::array<float, 4>> weights(count);
    std::vector<SparseVector> vectors(count);
    std::vector<int64_t> labels(count);
    for (uint32_t i = 0; i < count; ++i) {
        const float value = static_cast<float>(i + 1);
        weights[i] = {value, value, value, value};
        vectors[i] = SparseVector{4, terms.data(), weights[i].data()};
        labels[i] = 1000 + i;
    }
    auto base = Dataset::Make()
                    ->NumElements(count)
                    ->Ids(labels.data())
                    ->SparseVectors(vectors.data())
                    ->Owner(false);
    std::array<float, 4> query_weights{4, 2, 1, 0.25F};
    SparseVector sparse{4, terms.data(), query_weights.data()};
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(&sparse)->Owner(false);
    SINDIV2 index(parameters, common);
    REQUIRE(index.Build(base).empty());
    const auto request = [](uint32_t width, uint64_t budget = 0) {
        auto text = fmt::format(R"({{"sindi_v2":{{"window_parallelism":{},
            "n_candidate":12,"query_prune_ratio":0.3,
            "term_prune_ratio":0.25,"term_retain_threshold":240,
            "filter_callback_limit":{},"profile_search":true,"diagnose_search":true}}}})",
                                width,
                                budget);
        return text;
    };
    // Optional build pruning drops term 4, leaving the two dominant terms intact.
    // Query pruning retains weights 4 and 2. Each term retains three of four
    // postings. The strong filter accepts only local position 2 in each window.
    // Both query terms touch that same ID, exercising duplicate posting visits.
    const std::array<int64_t, 4> expected{1318, 1314, 1310, 1306};
    for (const uint32_t width : {2U, 4U}) {
        for (uint32_t repeat = 0; repeat < 3; ++repeat) {
            auto filter = std::make_shared<IndependentFilter>();
            filter->predicate = [](int64_t id) { return id % 4 == 2; };
            const auto result = index.KnnSearch(query, 4, request(width), filter);
            REQUIRE(result->GetDim() == 4);
            std::set<int64_t> unique;
            for (uint32_t i = 0; i < expected.size(); ++i) {
                REQUIRE(result->GetIds()[i] == expected[i]);
                unique.insert(result->GetIds()[i]);
                const float value = static_cast<float>(expected[i] - 999);
                // SQ8 coarse accumulation uses byte codes, without dequantizing.
                // Rerank uses the original values; the code-space score is exact.
                const float coarse_value =
                    quantization == SparseValueQuantizationType::SQ8
                        ? static_cast<float>(static_cast<uint8_t>((value - 1.0F) / 319.0F * 255.0F))
                        : value;
                const float expected_distance =
                    1.0F - (reorder ? 7.25F * value : 6.0F * coarse_value);
                REQUIRE(result->GetDistances()[i] == expected_distance);
            }
            REQUIRE(unique.size() == 4);
            const auto stats = result->GetStatistics({"sindi_v2_partitions",
                                                      "sindi_v2_windows_computed",
                                                      "sindi_v2_windows_consumed",
                                                      "sindi_v2_scanned_postings",
                                                      "sindi_v2_granted_slots",
                                                      "sindi_v2_execution_complete",
                                                      "sindi_v2_candidates"});
            const uint32_t groups = 6;
            REQUIRE(std::stoull(stats[0]) == groups);
            REQUIRE(std::stoull(stats[1]) == 80);
            REQUIRE(stats[1] == stats[2]);
            REQUIRE(std::stoull(stats[3]) == 480);
            REQUIRE(stats[5] == "true");
            REQUIRE(std::stoull(stats[6]) == 12);
            if (common.search_resources_->slots > 1 and common.search_resources_->limit > 0) {
                REQUIRE(std::stoull(stats[4]) > 1);
            }
            for (uint32_t group = 0; group < groups; ++group) {
                auto prefix = std::string{"sindi_v2_partition_"};
                prefix += std::to_string(group);
                const auto local = result->GetStatistics({prefix + "_windows",
                                                          prefix + "_candidates",
                                                          prefix + "_quota",
                                                          prefix + "_work_us"});
                REQUIRE(std::stoull(local[0]) > 4);
                REQUIRE(local[1] == local[2]);
                REQUIRE(std::stod(local[3]) > 0);
            }
            REQUIRE(filter->counters->leases.load() == 0);
            REQUIRE(common.search_resources_->busy == 0);
            REQUIRE(common.search_resources_->callers == 0);
        }
    }
    SECTION("pruned candidate consumption shares one callback budget") {
        auto filter = std::make_shared<IndependentFilter>();
        filter->predicate = [](int64_t id) { return id % 4 == 2; };
        const auto result = index.KnnSearch(query, 4, request(4, 3), filter);
        REQUIRE(filter->counters->calls.load() <= 3);
        REQUIRE(result->GetStatistics({"sindi_v2_stop_reason"})[0] == "\"callback_limit\"");
        REQUIRE(result->GetStatistics({"sindi_v2_execution_complete"})[0] == "false");
        REQUIRE(filter->counters->leases.load() == 0);
    }
    SECTION("a partial metadata window disables posting pruning") {
        std::vector<std::string> hosts(count, "other");
        // Use a low posting with a positive SQ8 code. The global minimum
        // encodes as zero and is not a candidate even on the serial full scan.
        hosts[4] = "target";
        base->StringMetadata(SINDI_HOST_METADATA_NAME, hosts.data());
        SINDIV2 metadata_index(parameters, common);
        REQUIRE(metadata_index.Build(base).empty());
        std::string host = "target";
        query->StringMetadata(SINDI_HOST_METADATA_NAME, &host);
        auto filter = std::make_shared<IndependentFilter>();
        filter->predicate = [](int64_t id) { return id == 1004; };
        const auto result = metadata_index.KnnSearch(query, 4, request(4), filter);
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == 1004);
        REQUIRE(result->GetStatistics({"sindi_v2_scanned_postings"})[0] == "8");
        REQUIRE(filter->counters->leases.load() == 0);
    }
}

TEST_CASE("SINDIV2 final failure classification outranks callback stop after drain",
          "[ut][SINDI][SINDIV2][SINDIV2Parallel]") {
    const bool original_error = GENERATE(false, true);
    const bool terms = GENERATE(false, true);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell staging(
        4, 4, allocator.get(), SparseValueQuantizationType::FP32, quantization);
    uint32_t term = 1;
    float weight = 1;
    SparseVector query{1, &term, &weight};
    staging.InsertVector(query, 0);
    SindiSearchTermDataCellPtr cell = std::make_shared<ImmutableSindiTermDataCell>(
        4, 4, false, SparseValueQuantizationType::FP32, quantization, allocator.get());
    std::static_pointer_cast<ImmutableSindiTermDataCell>(cell)->AppendWindow(staging.GetWindow(0));
    SINDIV2SearchParameter search;
    search.query_prune_ratio = 0;
    auto computer = std::make_shared<SparseTermComputer>(query, search, allocator.get());
    const bool collect_diagnostics = GENERATE(false, true);
    SindiParallelStatistics diagnostics;
    diagnostics.profile_search = collect_diagnostics;
    SindiParallelState state;
    if (collect_diagnostics)
        state.diagnostics = &diagnostics;
    state.resources = std::make_shared<SearchExecutionContext>(0);
    state.requested = 2;
    state.callback_limit = 1;
    state.clear_window_scratch = true;
    state.map_filter = [](const FilterPtr& evaluator) { return evaluator; };
    auto filter = std::make_shared<IndependentFilter>();
    filter->predicate = [&](int64_t) {
        // A zero-worker resource runs this on the caller only: no clock-field race.
        // Model the final admitted callback crossing a deadline after a budget stop.
        state.RequestStop(SindiParallelState::Stop::CALLBACK_LIMIT);
        state.deadline = SindiParallelState::Clock::time_point::min();
        if (original_error)
            throw std::runtime_error("original evaluator failure");
        return true;
    };
    state.user_filter = filter;
    const std::vector<uint32_t> windows{0};
    InnerSearchParam param;
    param.ef = param.topk = 1;
    SearchStatistics statistics;
    SindiPartitionSearchRequest request{
        windows, cell, computer, param, {}, allocator.get(), 4, 1, terms, &statistics};
    MaxHeap heap(allocator.get());
    bool threw = false;
    try {
        SearchSindiPartitions(request, state, heap);
    } catch (const std::exception& error) {
        threw = true;
        const std::string message = error.what();
        REQUIRE(message.find(original_error ? "original evaluator failure" : "deadline exceeded") !=
                std::string::npos);
    }
    REQUIRE(threw);
    REQUIRE(filter->counters->calls.load() == 1);
    REQUIRE(state.stop.load() == (original_error ? SindiParallelState::Stop::ERROR
                                                 : SindiParallelState::Stop::DEADLINE));
    REQUIRE(statistics.is_timeout.load() == not original_error);
    SindiV2SearchProfile profile;
    profile.CapturePartitions(state);
    REQUIRE(std::string(profile.stop) == (original_error ? "error" : "deadline"));
    if (collect_diagnostics) {
        REQUIRE(diagnostics.slots.size() == 1);
        REQUIRE(diagnostics.partitions.size() == 1);
        REQUIRE(diagnostics.slots[0].computed == 1);
        REQUIRE(diagnostics.slots[0].attempted == 1);
        REQUIRE(diagnostics.slots[0].consumed == 0);
    } else {
        REQUIRE(state.diagnostics == nullptr);
        REQUIRE(diagnostics.slots.empty());
        REQUIRE(diagnostics.partitions.empty());
    }
    REQUIRE(state.resources->busy == 0);
    REQUIRE(state.resources->callers == 0);
    state.lease.reset();
    REQUIRE(filter->counters->leases.load() == 0);
}

TEST_CASE("SINDIV2 partition scratch stays isolated across signed windows",
          "[ut][SINDI][SINDIV2][SINDIV2Parallel]") {
    const uint32_t workers = GENERATE(0U, 3U);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = 8;
    common.search_resources_ = std::make_shared<SearchExecutionContext>(workers);
    auto parameters = std::make_shared<SINDIV2Parameter>();
    parameters->window_size = 512;
    parameters->term_id_limit = 8;
    parameters->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameters->use_reorder = false;
    parameters->immutable = true;
    constexpr uint32_t count = 1536;
    std::vector<uint32_t> terms(count, 1);
    std::vector<float> weights(count, 1);
    std::vector<int64_t> ids(count);
    std::vector<SparseVector> vectors(count);
    for (uint32_t window = 0; window < 3; ++window) {
        const auto offset = window * 512;
        for (const uint32_t local : {3U, 9U, 15U}) terms[offset + local] = 3;
        weights[offset + 3] = 1;
        weights[offset + 9] = window == 0 ? -2.0F : static_cast<float>(2 + window * 2);
        weights[offset + 15] = 2;
    }
    for (uint32_t i = 0; i < count; ++i) {
        ids[i] = i;
        vectors[i] = {1, &terms[i], &weights[i]};
    }
    auto base = Dataset::Make()
                    ->NumElements(count)
                    ->Dim(8)
                    ->Ids(ids.data())
                    ->SparseVectors(vectors.data())
                    ->Owner(false);
    SINDIV2 index(parameters, common);
    REQUIRE(index.Build(base).empty());
    uint32_t term = 3;
    float weight = 1;
    SparseVector sparse{1, &term, &weight};
    auto query = Dataset::Make()->NumElements(1)->Dim(8)->SparseVectors(&sparse)->Owner(false);
    const auto serial = index.KnnSearch(
        query,
        5,
        R"({"sindi_v2":{"window_parallelism":1,"n_candidate":20,"query_prune_ratio":0}})",
        nullptr);
    // Every positive match fits in the local quotas. Derive the five best IDs
    // directly from the signed input, without using another search path as truth.
    const std::set<int64_t> expected_ids{15, 521, 527, 1033, 1039};
    for (uint32_t repeat = 0; repeat < 3; ++repeat) {
        const auto parallel =
            index.KnnSearch(query,
                            5,
                            R"({"sindi_v2":{"window_parallelism":4,"n_candidate":20,
                "query_prune_ratio":0,"profile_search":true}})",
                            nullptr);
        REQUIRE(parallel->GetDim() == 5);
        std::set<int64_t> actual_ids;
        for (int64_t i = 0; i < parallel->GetDim(); ++i) {
            const auto id = parallel->GetIds()[i];
            REQUIRE(expected_ids.count(id) == 1);
            actual_ids.insert(id);
            REQUIRE(parallel->GetDistances()[i] == 1.0F - weights[id]);
        }
        REQUIRE(actual_ids == expected_ids);
        REQUIRE(parallel->GetIds()[0] == 1033);
        REQUIRE(parallel->GetDistances()[0] == -5.0F);
        REQUIRE(parallel->GetStatistics({"sindi_v2_execution_complete"})[0] == "true");
    }
    const auto serial_reads = index.KnnSearch(
        query,
        5,
        R"({"sindi_v2":{"window_parallelism":1,"n_candidate":20,"query_prune_ratio":0,
            "parallel_rerank_reads":true}})",
        nullptr);
    SameResults(serial_reads, serial);
    REQUIRE(serial_reads->GetStatistics({"sindi_v2_parallel_rerank_reads"})[0] == "false");
    REQUIRE(common.search_resources_->busy == 0);
    REQUIRE(common.search_resources_->callers == 0);
}

TEST_CASE("SINDIV2 parallel file rerank reads preserve results",
          "[ut][SINDI][SINDIV2][SINDIV2Parallel][SparseReadExecution]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = 1024;
    common.search_resources_ = std::make_shared<SearchExecutionContext>(3);
    const uint32_t io_mode = GENERATE(0U, 1U, 2U);
    if (io_mode != 0) {
        common.search_resources_->reads =
            std::make_unique<SearchReadResources>(io_mode == 1 ? 0 : 2);
        const auto reserved = common.search_resources_->reads->TryReserve(3);
        REQUIRE(reserved == (io_mode == 1 ? 0U : 2U));
        common.search_resources_->reads->Release(reserved);
    }
    fixtures::TempDir dir("sindiv2_rerank_controls");
    auto parameters = std::make_shared<SINDIV2Parameter>();
    parameters->window_size = 1024;
    parameters->term_id_limit = 1024;
    parameters->immutable = true;
    parameters->use_reorder = true;
    parameters->rerank_type = "fp16";
    parameters->term_io_parameter = std::make_shared<MemoryIOParameter>();
    auto io = std::make_shared<AsyncIOParameter>();
    io->path_ = dir.GenerateRandomFile(false);
    parameters->rerank_io_parameter = io;
    constexpr uint32_t count = 640;
    std::vector<uint32_t> terms(1024);
    std::iota(terms.begin(), terms.end(), 0);
    std::vector<std::vector<float>> weights(count, std::vector<float>(1024, 0.125F));
    std::vector<SparseVector> vectors(count);
    std::vector<int64_t> labels(count);
    for (uint32_t i = 0; i < count; ++i) {
        weights[i][0] = i % 2 == 0 ? static_cast<float>(1000 + i) : 1.0F;
        vectors[i] = {1024, terms.data(), weights[i].data()};
        labels[i] = i;
    }
    auto base = Dataset::Make()
                    ->NumElements(count)
                    ->Dim(1024)
                    ->Ids(labels.data())
                    ->SparseVectors(vectors.data())
                    ->Owner(false);
    SINDIV2 index(parameters, common);
    REQUIRE(index.Build(base).empty());
    uint32_t term = 0;
    float value = 1;
    SparseVector sparse{1, &term, &value};
    auto query = Dataset::Make()->NumElements(1)->Dim(1024)->SparseVectors(&sparse)->Owner(false);
    const auto make_request = [](bool reads) {
        auto json = JsonType::Parse(R"({"sindi_v2":{"window_parallelism":4,
            "n_candidate":300,"query_prune_ratio":0,"profile_search":true}})");
        json["sindi_v2"]["parallel_rerank_reads"].SetBool(reads);
        return json.Dump();
    };
    const auto expected = index.KnnSearch(query, 100, make_request(false), nullptr);
    REQUIRE(expected->GetDim() == 100);
    REQUIRE(expected->GetIds()[0] == 638);
    REQUIRE(expected->GetDistances()[0] == -1637.0F);
    for (const bool reads : {false, true}) {
        const auto actual = index.KnnSearch(query, 100, make_request(reads), nullptr);
        SameResults(actual, expected);
        REQUIRE(actual->GetStatistics({"sindi_v2_parallel_rerank_reads"})[0] ==
                (reads ? "true" : "false"));
        REQUIRE(actual->GetStatistics({"sindi_v2_rerank_read_ranges"})[0] == "300");
#if HAVE_LIBAIO
        const auto capacity = io_mode == 0 ? std::min(common.search_resources_->limit + 1,
                                                      common.search_resources_->slots)
                                           : (io_mode == 1 ? 1U : 3U);
        const auto expected_slots = reads ? std::min(3U, capacity) : 1U;
        REQUIRE(actual->GetStatistics({"sindi_v2_rerank_read_slots"})[0] ==
                std::to_string(expected_slots));
#endif
        REQUIRE(actual->GetStatistics({"sindi_v2_rerank_io_isolated"})[0] ==
                (reads and io_mode != 0 ? "true" : "false"));
        REQUIRE(actual->GetStatistics({"sindi_v2_rerank_io_workers"})[0] ==
                (reads and io_mode == 2 ? "2" : "0"));
        if (reads and io_mode != 0) {
            REQUIRE(actual->GetStatistics({"sindi_v2_rerank_io_denied_total"})[0] ==
                    (io_mode == 1 ? "3" : "1"));
        }
        if (common.search_resources_->reads) {
            REQUIRE(common.search_resources_->reads->GetSnapshot().busy == 0);
            REQUIRE(common.search_resources_->reads->running.load() == 0);
        }
        REQUIRE(common.search_resources_->busy == 0);
        REQUIRE(common.search_resources_->callers == 0);
    }
}

TEST_CASE("SINDIV2 sparse scratch survives signed and empty windows across partitions",
          "[ut][SINDIV2][SINDIV2Parallel][SindiScratchClear]") {
    const uint32_t workers = GENERATE(0U, 3U);
    constexpr uint32_t window_size = 64;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell staging(
        3, window_size, allocator.get(), SparseValueQuantizationType::FP32, quantization);
    std::array<uint32_t, 4> terms{1, 1, 2, 1};
    std::array<float, 4> weights{-100, 100, 7, 5};
    for (uint32_t window = 0; window < 4; ++window) {
        SparseVector value{1, terms.data() + window, weights.data() + window};
        staging.InsertVector(value, window * window_size + 5);
    }
    SindiSearchTermDataCellPtr cell = std::make_shared<ImmutableSindiTermDataCell>(
        3, window_size, false, SparseValueQuantizationType::FP32, quantization, allocator.get());
    auto immutable = std::static_pointer_cast<ImmutableSindiTermDataCell>(cell);
    for (uint32_t window = 0; window < 4; ++window) {
        immutable->AppendWindow(staging.GetWindow(window));
    }
    uint32_t term = 1;
    float weight = 1;
    SparseVector query{1, &term, &weight};
    SINDIV2SearchParameter search;
    search.query_prune_ratio = 0;
    auto computer = std::make_shared<SparseTermComputer>(query, search, allocator.get());
    InnerSearchParam param;
    param.ef = 4;
    param.topk = 2;
    std::vector<uint32_t> windows{0, 1, 2, 3};
    SindiPartitionSearchRequest request{windows,
                                        cell,
                                        computer,
                                        param,
                                        {},
                                        allocator.get(),
                                        window_size,
                                        4 * window_size,
                                        true,
                                        nullptr};
    SindiParallelState state;
    state.resources = std::make_shared<SearchExecutionContext>(workers);
    state.requested = 4;
    state.planning_topk = 2;
    state.clear_window_scratch = true;
    state.map_filter = [](const FilterPtr& filter) { return filter; };
    MaxHeap heap(allocator.get());
    SearchSindiPartitions(request, state, heap);
    REQUIRE(heap.size() == 2);
    REQUIRE(heap.top().second == 197);
    REQUIRE(heap.top().first == -5.0F);
    heap.pop();
    REQUIRE(heap.top().second == 69);
    REQUIRE(heap.top().first == -100.0F);
    REQUIRE(state.resources->busy == 0);
}

// Manual, non-negative-input screening: omitting extra clearing is a valid
// control here only. It is not a production policy and does not cover signed
// residuals.
TEST_CASE("SINDIV2 scratch clearing performance screening", "[.][SINDIV2ScratchBenchmark]") {
    constexpr uint32_t window_size = 65536;
    constexpr uint32_t window_count = 256;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization = std::make_shared<QuantizationParams>();
    const auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    const std::array<std::pair<uint32_t, uint32_t>, 8> cases{
        {{1, 0}, {1, 1}, {1, 128}, {1, 4096}, {1, 16384}, {1, 65536}, {32, 128}, {32, 4096}}};
    for (const auto& test_case : cases) {
        const auto term_count = test_case.first;
        const auto postings = test_case.second;
        MutableSindiTermDataCell staging(term_count + 2,
                                         window_size,
                                         allocator.get(),
                                         SparseValueQuantizationType::FP32,
                                         quantization);
        std::vector<uint32_t> terms(term_count);
        std::iota(terms.begin(), terms.end(), postings == 0 ? 2U : 1U);
        std::vector<float> weights(term_count);
        for (uint32_t i = 0; i < std::max(postings, 1U); ++i) {
            std::fill(weights.begin(), weights.end(), 1.0F + static_cast<float>(i % 37) * 0.001F);
            SparseVector value{term_count, terms.data(), weights.data()};
            staging.InsertVector(value, i);
        }
        SindiSearchTermDataCellPtr cell =
            std::make_shared<ImmutableSindiTermDataCell>(term_count + 2,
                                                         window_size,
                                                         false,
                                                         SparseValueQuantizationType::FP32,
                                                         quantization,
                                                         allocator.get());
        auto immutable = std::static_pointer_cast<ImmutableSindiTermDataCell>(cell);
        immutable->Reserve(window_count);
        for (uint32_t i = 0; i < window_count; ++i) {
            immutable->AppendWindow(staging.GetWindow(0));
        }
        std::vector<uint32_t> query_terms(term_count);
        std::iota(query_terms.begin(), query_terms.end(), 1U);
        std::vector<float> query_weights(term_count, 1.0F);
        SparseVector query{term_count, query_terms.data(), query_weights.data()};
        SINDIV2SearchParameter search;
        search.query_prune_ratio = 0;
        search.term_retain_threshold = 0;
        auto computer = std::make_shared<SparseTermComputer>(query, search, allocator.get());
        auto resources = std::make_shared<SearchExecutionContext>(0);
        InnerSearchParam param;
        param.ef = param.topk = 32;
        std::vector<uint32_t> windows(window_count);
        std::iota(windows.begin(), windows.end(), 0);
        SindiPartitionSearchRequest request{windows,
                                            cell,
                                            computer,
                                            param,
                                            {},
                                            allocator.get(),
                                            window_size,
                                            uint64_t{window_size} * window_count,
                                            true,
                                            nullptr};
        std::vector<SindiCandidate> expected;
        const auto run = [&](bool clear) {
            SindiParallelStatistics diagnostics;
            diagnostics.profile_search = true;
            SindiParallelState state;
            state.resources = resources;
            state.requested = 4;
            state.planning_topk = 32;
            state.clear_window_scratch = clear;
            state.diagnostics = &diagnostics;
            state.map_filter = [](const FilterPtr& filter) { return filter; };
            MaxHeap heap(allocator.get());
            const auto start = std::chrono::steady_clock::now();
            SearchSindiPartitions(request, state, heap);
            const auto elapsed =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                    .count();
            std::vector<SindiCandidate> output;
            while (not heap.empty()) {
                output.push_back(heap.top());
                heap.pop();
            }
            if (expected.empty() and postings != 0) {
                expected = output;
            }
            REQUIRE(output == expected);
            REQUIRE(state.granted == 1);
            REQUIRE(resources->busy == 0);
            uint64_t clear_ns = 0;
            for (const auto& slot : diagnostics.slots) {
                clear_ns += slot.clear_ns;
            }
            return std::pair<double, double>{elapsed, static_cast<double>(clear_ns) / 1000};
        };
        run(false);
        run(true);
        std::vector<double> control, enabled, clearing;
        for (uint32_t pair = 0; pair < 9; ++pair) {
            const bool enabled_first = pair % 2 == 0;
            const auto first = run(enabled_first);
            const auto second = run(not enabled_first);
            control.push_back(enabled_first ? second.first : first.first);
            enabled.push_back(enabled_first ? first.first : second.first);
            clearing.push_back(enabled_first ? first.second : second.second);
        }
        fmt::print(
            "SCRATCH_SCREEN terms={} postings={} windows={} width={} granted=1 "
            "control_us={:.3f} "
            "enabled_us={:.3f} clear_us={:.3f} pairs=9\n",
            term_count,
            postings,
            window_count,
            window_size,
            median(control),
            median(enabled),
            median(clearing));
    }
}
