// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_parallel_search.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <mutex>

#include "impl/allocator/safe_allocator.h"
#include "impl/searcher/search_execution_context.h"
#include "search_execution_demand.h"
#include "sindi_cpu_timer.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

uint64_t
resource_limit(const char* name, uint64_t fallback) {
    const auto* value = std::getenv(name);
    if (value == nullptr) {
        return fallback;
    }
    uint64_t parsed = 0;
    const auto* end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, parsed);
    const bool valid_limit = result.ec == std::errc{} and result.ptr == end;
    CHECK_ARGUMENT(valid_limit,
                   std::string("invalid ") + name + ": expected unsigned decimal digits");
    return parsed;
}

class BudgetedFilter final : public Filter {
public:
    BudgetedFilter(FilterPtr delegate,
                   SindiParallelState& state,
                   SindiSlotStatistics* stats,
                   bool profile_search)
        : delegate_(std::move(delegate)),
          state_(state),
          stats_(stats),
          profile_search_(profile_search) {
    }
    bool
    CheckValid(int64_t id) const override {
        // Each evaluator is slot-exclusive. Poll the clock at most once per 32 callbacks;
        // stop propagation and callback permits remain exact on every callback.
        const bool stopped = (++checks_ % 32 == 0) ? state_.Stopped()
                                                   : state_.stop.load(std::memory_order_relaxed) !=
                                                         SindiParallelState::Stop::NONE;
        if (stopped or not state_.ReserveCallback()) {
            return false;
        }
        if (stats_ != nullptr) {
            ++stats_->filter_calls;
        }
        const auto allowed = [&] {
            QueryProfileTimer timer(profile_search_ ? &stats_->filter_ns : nullptr);
            return delegate_->CheckValid(id);
        }();
        // Keep the last permitted result, then stop even if no later score
        // would cause another filter callback to be attempted.
        if (state_.callback_limit != 0 and
            state_.callbacks.load(std::memory_order_relaxed) >= state_.callback_limit) {
            state_.RequestStop(SindiParallelState::Stop::CALLBACK_LIMIT);
        }
        return allowed;
    }

private:
    FilterPtr delegate_;
    SindiParallelState& state_;
    SindiSlotStatistics* stats_;
    bool profile_search_;
    mutable uint32_t checks_{0};
};

// Caller leases can outlive the partition phase (for example during rerank).
// Returning that filter must wake demands even if no CPU token returns with it.
class NotifyingFilterLease final : public ConcurrentFilterLease {
public:
    NotifyingFilterLease(std::unique_ptr<ConcurrentFilterLease> lease,
                         std::weak_ptr<SearchExecutionContext> resources)
        : lease_(std::move(lease)), resources_(std::move(resources)) {
        evaluators = lease_->evaluators;
    }
    ~NotifyingFilterLease() override {
        evaluators.clear();
        lease_.reset();
        if (auto resources = resources_.lock()) {
            resources->NotifyCapacity();
        }
    }

private:
    std::unique_ptr<ConcurrentFilterLease> lease_;
    std::weak_ptr<SearchExecutionContext> resources_;
};

struct Partition {
    Partition(uint64_t begin, uint64_t end, uint64_t capacity, Allocator* allocator)
        : cursor(begin),
          end(end),
          capacity(capacity),
          heap(CompareByFirst{true}, Vector<std::pair<float, InnerIdType>>(allocator)) {
    }
    uint64_t cursor;
    uint64_t end;
    uint64_t capacity;
    MaxHeap heap;
};

struct Slot {
    explicit Slot(const SindiPartitionSearchRequest& request, FilterPtr filter)
        : allocator(SafeAllocator::FactoryDefaultAllocator()),
          computer(std::make_shared<SparseTermComputer>(*request.computer, allocator.get())),
          dists(request.window_size, 0.0F, allocator.get()),
          context(allocator.get()),
          filter(std::move(filter)) {
    }
    std::shared_ptr<Allocator> allocator;
    SparseTermComputerPtr computer;
    Vector<float> dists;
    SindiQueryContext context;
    FilterPtr filter;
};

}  // namespace

std::unique_ptr<ConcurrentFilterLease>
ObserveSindiFilterLease(std::unique_ptr<ConcurrentFilterLease> lease,
                        const std::shared_ptr<SearchExecutionContext>& resources) {
    if (!lease || !resources || !resources->fair_backfill) {
        return lease;
    }
    return std::make_unique<NotifyingFilterLease>(std::move(lease), resources);
}

std::string
SindiExecutionStatistics(JsonType&& json,
                         const SindiParallelState* parallel,
                         const SindiCpuTime& caller_cpu,
                         bool profile_cpu,
                         uint32_t requested_slots) {
    if (parallel == nullptr and not profile_cpu and requested_slots <= 1) {
        return json.Dump();
    }
    if (parallel != nullptr) {
        json["sindi_strategy"].SetString("accel_v1");
        json["sindi_requested_slots"].SetUint64(parallel->requested);
        json["sindi_resources_ready"].SetBool(parallel->resources != nullptr);
        json["sindi_granted_slots"].SetUint64(parallel->granted);
        if (parallel->fair_execution) {
            json["sindi_fair_backfill"].SetBool(true);
            json["sindi_helper_launches"].SetUint64(parallel->helper_launches);
            json["sindi_helper_yields"].SetUint64(parallel->helper_yields.load());
            json["sindi_helper_deferrals"].SetUint64(parallel->helper_deferrals);
        }
        json["sindi_filter_slots"].SetUint64(parallel->filter_slots);
        json["sindi_cpu_slots"].SetUint64(
            parallel->resources != nullptr ? parallel->resources->slots : 0);
        json["sindi_worker_limit"].SetUint64(
            parallel->resources != nullptr ? parallel->resources->limit : 0);
        json["sindi_partitions"].SetUint64(parallel->plan.quotas.size());
        json["sindi_candidate_capacity"].SetUint64(parallel->plan.capacity);
        json["sindi_n_candidate"].SetUint64(parallel->plan.candidates);
        json["sindi_windows_processed"].SetUint64(parallel->completed_windows.load());
        json["sindi_execution_complete"].SetBool(parallel->stop.load() ==
                                                 SindiParallelState::Stop::NONE);
        switch (parallel->stop.load()) {
            case SindiParallelState::Stop::NONE:
                json["sindi_stop_reason"].SetString("none");
                break;
            case SindiParallelState::Stop::CALLBACK_LIMIT:
                json["sindi_stop_reason"].SetString("callback_limit");
                break;
            case SindiParallelState::Stop::DEADLINE:
                json["sindi_stop_reason"].SetString("deadline");
                break;
            case SindiParallelState::Stop::ERROR:
                json["sindi_stop_reason"].SetString("error");
                break;
        }
    } else {
        json["sindi_strategy"].SetString("serial");
        if (requested_slots > 1) {
            json["sindi_requested_slots"].SetUint64(requested_slots);
            json["sindi_granted_slots"].SetUint64(1);
            json["sindi_resources_ready"].SetBool(false);
            json["sindi_worker_limit"].SetUint64(0);
        }
    }
    const bool cpu_complete = profile_cpu and caller_cpu.available and
                              (parallel == nullptr or parallel->worker_cpu_available);
    json["sindi_cpu_time_enabled"].SetBool(profile_cpu);
    json["sindi_cpu_time_complete"].SetBool(cpu_complete);
    if (cpu_complete) {
        const auto worker_ns = parallel != nullptr ? parallel->worker_cpu_ns : 0;
        json["sindi_search_cpu_us"].SetDouble(double(caller_cpu.nanoseconds + worker_ns) / 1000);
        json["sindi_worker_cpu_us"].SetDouble(double(worker_ns) / 1000);
    }
    return json.Dump();
}

SindiParallelPlan
SindiParallelPlan::Make(uint64_t windows, uint64_t candidates, double ratio, uint64_t topk) {
    uint64_t ratio_bits = 0;
    std::memcpy(&ratio_bits, &ratio, sizeof(ratio_bits));
    const bool valid_candidate_budget =
        topk > 0 and candidates >= topk and ratio >= 1.0 and
        (ratio_bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
    CHECK_ARGUMENT(valid_candidate_budget, "invalid parallel candidate capacity");
    const auto maximum = resource_limit("VSAG_SINDI_MAX_CANDIDATES", 1048576);
    const bool valid_maximum = maximum > 0 and maximum <= std::numeric_limits<uint32_t>::max();
    CHECK_ARGUMENT(valid_maximum, "VSAG_SINDI_MAX_CANDIDATES must fit a positive uint32");
    const bool capacity_within_limit =
        candidates <= maximum and ratio <= double(maximum) / double(candidates);
    CHECK_ARGUMENT(capacity_within_limit, "parallel candidate capacity exceeds deployment limit");
    SindiParallelPlan plan;
    plan.candidates = candidates;
    plan.capacity = static_cast<uint64_t>(std::ceil(ratio * double(candidates)));
    CHECK_ARGUMENT(plan.capacity <= maximum, "parallel candidate capacity exceeds limit");
    // Keep each local heap large enough for TopK without exceeding the total budget.
    // Otherwise concentrated matches can underfill even a completed search.
    const auto groups = std::min({uint64_t{16}, windows, plan.capacity / topk});
    plan.boundaries.push_back(0);
    for (uint64_t i = 0; i < groups; ++i) {
        plan.boundaries.push_back(windows / groups * (i + 1) +
                                  (windows % groups) * (i + 1) / groups);
        plan.quotas.push_back(plan.capacity / groups +
                              static_cast<uint64_t>(i < plan.capacity % groups));
    }
    return plan;
}

void
SindiParallelState::RequestStop(Stop reason) {
    auto expected = Stop::NONE;
    stop.compare_exchange_strong(expected, reason, std::memory_order_relaxed);
}

bool
SindiParallelState::Stopped() {
    if (deadline != Clock::time_point::max() and Clock::now() >= deadline) {
        RequestStop(Stop::DEADLINE);
        // A deadline must remain visible even after callback budget exhaustion.
        return true;
    }
    return stop.load(std::memory_order_relaxed) != Stop::NONE;
}

bool
SindiParallelState::ReserveCallback() {
    if (callback_limit == 0) {
        return true;
    }
    auto used = callbacks.load(std::memory_order_relaxed);
    while (used < callback_limit) {
        if (callbacks.compare_exchange_weak(used, used + 1, std::memory_order_relaxed)) {
            return true;
        }
    }
    RequestStop(Stop::CALLBACK_LIMIT);
    return false;
}

void
SearchSindiPartitions(const SindiPartitionSearchRequest& request,
                      SindiParallelState& state,
                      MaxHeap& output) {
    auto* diagnostics = state.diagnostics;
    const bool profile_search = diagnostics != nullptr and diagnostics->profile_search;
    state.plan = SindiParallelPlan::Make(
        request.windows.size(),
        request.search.ef,
        state.ratio,
        state.planning_topk != 0 ? state.planning_topk : request.search.topk);
    const uint64_t groups = state.plan.quotas.size();
    if (groups == 0) {
        return;
    }
    CHECK_ARGUMENT(state.resources != nullptr,
                   "SINDI partition executor requires prepared resources");
    auto& shared = *state.resources;
    SearchExecutionReservation reservation(shared);
    auto maximum = static_cast<uint32_t>(
        std::min({uint64_t(state.requested), groups, uint64_t(state.execution_limit)}));
    const bool pool_missing = not shared.pool;
    const bool pool_inline = not pool_missing and shared.pool->RequiresInlineExecution();
    if (diagnostics != nullptr) {
        diagnostics->admission_maximum = maximum;
        diagnostics->pool_missing = pool_missing;
        diagnostics->pool_inline = pool_inline;
    }
    if (pool_missing or pool_inline) {
        maximum = 1;
    }
    const bool fair = shared.fair_backfill && !pool_missing && !pool_inline;
    state.fair_execution = fair;
    auto& lease = state.lease;
    const auto* provider =
        state.user_filter ? dynamic_cast<const ConcurrentFilterProvider*>(state.user_filter.get())
                          : nullptr;
    const bool independent_filters = not state.user_filter or provider != nullptr;
    CHECK_ARGUMENT(independent_filters, "SINDI parallel search requires independent filters");
    {
        QueryProfileTimer admission_timer(profile_search ? &diagnostics->admission_ns : nullptr);
        bool first_admission = true;
        for (;;) {
            if (state.user_filter) {
                lease = provider->TryLease(fair ? 1 : maximum);
                const bool valid_filter_lease = lease != nullptr and
                                                not lease->evaluators.empty() and
                                                lease->evaluators.size() <= (fair ? 1 : maximum);
                CHECK_ARGUMENT(valid_filter_lease, "SINDI parallel filter resources unavailable");
                const auto filter_slots = static_cast<uint32_t>(lease->evaluators.size());
                if (first_admission and diagnostics != nullptr) {
                    diagnostics->first_filter_slots = filter_slots;
                    diagnostics->filter_limited = !fair && filter_slots < maximum;
                }
                if (!fair) {
                    maximum = filter_slots;
                }
                if (state.filter_slots == 0) {
                    state.filter_slots = filter_slots;
                }
                lease = ObserveSindiFilterLease(std::move(lease), state.resources);
            }
            if (fair) {
                state.granted = maximum;
                if (diagnostics != nullptr) {
                    std::lock_guard<std::mutex> lock(shared.mutex);
                    const auto available = shared.slots > shared.callers + shared.busy
                                               ? shared.slots - shared.callers - shared.busy
                                               : 0;
                    diagnostics->first_cpu = {
                        true,
                        shared.slots,
                        shared.limit,
                        shared.callers,
                        shared.busy,
                        available,
                        maximum - 1,
                        std::min({maximum - 1, shared.limit - shared.busy, available})};
                }
                break;  // Helpers acquire their own filter only after CPU admission.
            }
            reservation.extra = shared.TryReserve(
                maximum - 1,
                first_admission and diagnostics != nullptr ? &diagnostics->first_cpu : nullptr);
            first_admission = false;
            state.granted = reservation.extra + 1;
            if (state.granted == maximum or not lease) {
                break;
            }
            maximum = state.granted;
            {
                std::lock_guard<std::mutex> guard(shared.mutex);
                shared.busy -= reservation.extra;
                reservation.extra = 0;
            }
            lease.reset();
        }
    }
    if (diagnostics != nullptr) {
        diagnostics->slots.resize(state.granted);
        diagnostics->partitions.resize(groups);
    }
    std::vector<std::unique_ptr<Slot>> slots(state.granted);
    {
        QueryProfileTimer prepare_timer(profile_search ? &diagnostics->slot_prepare_ns : nullptr);
        for (uint32_t i = 0; i < state.granted; ++i) {
            if (fair && i != 0) {
                continue;
            }
            FilterPtr filter;
            if (lease) {
                CHECK_ARGUMENT(lease->evaluators[i] != nullptr, "null parallel evaluator");
                filter = std::make_shared<BudgetedFilter>(
                    lease->evaluators[i],
                    state,
                    diagnostics != nullptr ? &diagnostics->slots[i] : nullptr,
                    profile_search);
            }
            slots[i] = std::make_unique<Slot>(request, state.map_filter(filter));
            slots[i]->context.profile_work = profile_search;
        }
    }
    auto heap_allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<Partition> partitions;
    std::deque<uint32_t> ready;
    for (uint32_t i = 0; i < groups; ++i) {
        partitions.emplace_back(state.plan.boundaries[i],
                                state.plan.boundaries[i + 1],
                                state.plan.quotas[i],
                                heap_allocator.get());
        ready.push_back(i);
    }
    std::mutex queue_mutex;
    std::condition_variable work_changed;
    uint32_t active_parts = 0;
    std::unique_ptr<SearchExecutionDemand> demand;
    std::vector<SindiCpuTime> slot_cpu(state.profile_cpu ? state.granted : 0);
    std::vector<uint8_t> cpu_seen(slot_cpu.size(), 0);
    auto run = [&](uint32_t id, const FilterPtr& evaluator = {}) {
        SearchExecutionWorkerCompletion completion(id != 0 && !fair ? &reservation : nullptr);
        // Slot zero is already included in the calling thread's CPU timer.
        SindiCpuTime sample;
        struct AccumulateCpu {
            SindiCpuTime* total;
            uint8_t* seen;
            SindiCpuTime& sample;
            ~AccumulateCpu() {
                if (!total) {
                    return;
                }
                if (!*seen) {
                    *total = sample;
                    *seen = 1;
                } else {
                    total->available = total->available && sample.available;
                    total->nanoseconds += sample.nanoseconds;
                }
            }
        } accumulate{state.profile_cpu && id != 0 ? &slot_cpu[id] : nullptr,
                     state.profile_cpu && id != 0 ? &cpu_seen[id] : nullptr,
                     sample};
        SindiCpuTimer cpu_timer(state.profile_cpu && id != 0, sample);
        struct StopDemand {
            SindiParallelState& state;
            std::unique_ptr<SearchExecutionDemand>& demand;
            std::mutex& mutex;
            std::condition_variable& changed;
            ~StopDemand() {
                if (demand &&
                    state.stop.load(std::memory_order_relaxed) != SindiParallelState::Stop::NONE) {
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        demand->UpdateReady(false);
                    }
                    changed.notify_all();
                }
            }
        } stop_demand{state, demand, queue_mutex, work_changed};
        try {
            if (fair && id != 0) {
                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    if (ready.empty() || state.Stopped()) {
                        return;
                    }
                }
                QueryProfileTimer prepare(profile_search ? &diagnostics->slots[id].prepare_ns
                                                         : nullptr);
                FilterPtr filter;
                if (evaluator) {
                    filter = std::make_shared<BudgetedFilter>(
                        evaluator,
                        state,
                        diagnostics != nullptr ? &diagnostics->slots[id] : nullptr,
                        profile_search);
                }
                auto mapped = state.map_filter(filter);
                if (!slots[id]) {
                    slots[id] = std::make_unique<Slot>(request, std::move(mapped));
                } else {
                    slots[id]->filter = std::move(mapped);
                }
                slots[id]->context.profile_work = profile_search;
            }
            auto& slot = *slots[id];
            while (not state.Stopped()) {
                uint32_t shard;
                {
                    std::unique_lock<std::mutex> lock(queue_mutex);
                    if (fair && id == 0 && ready.empty() && active_parts != 0) {
                        QueryProfileTimer caller_wait(profile_search ? &state.caller_wait_ns
                                                                     : nullptr);
                        const auto ready_or_stopped = [&] {
                            return !ready.empty() || active_parts == 0 || state.Stopped();
                        };
                        // Converting an unbounded steady deadline to system_clock can
                        // overflow in older standard libraries and spin with the lock held.
                        if (state.deadline == SindiParallelState::Clock::time_point::max()) {
                            work_changed.wait(lock, ready_or_stopped);
                        } else {
                            work_changed.wait_until(lock, state.deadline, ready_or_stopped);
                        }
                    }
                    if (ready.empty() || (fair && state.Stopped())) {
                        if (demand) {
                            demand->UpdateReady(false);
                        }
                        break;
                    }
                    shard = ready.front();
                    ready.pop_front();
                    if (fair) {
                        ++active_parts;
                    }
                    if (demand) {
                        demand->UpdateReady(!ready.empty());
                    }
                }
                auto& part = partitions[shard];
                {
                    // Finish all writes, including the timer destructor, before
                    // publishing this partition to another execution slot.
                    auto* part_stats =
                        diagnostics != nullptr ? &diagnostics->partitions[shard] : nullptr;
                    auto* slot_stats = diagnostics != nullptr ? &diagnostics->slots[id] : nullptr;
                    QueryProfileTimer part_timer(profile_search ? &part_stats->wall_ns : nullptr);
                    auto param = request.search;
                    param.ef = part.capacity;
                    // Without callbacks or a deadline only a peer error can stop the
                    // scan. Observe it at the next window boundary before draining.
                    const bool uninterrupted =
                        !request.use_term_lists && !state.user_filter && !slot.filter &&
                        !param.scan_cancelled && !param.distance_threshold &&
                        !param.reasoning_ctx &&
                        state.deadline == SindiParallelState::Clock::time_point::max();
                    if (!uninterrupted) {
                        param.scan_cancelled = [&state, checks = uint32_t{0}]() mutable {
                            // Callback stop is exact; amortize deadline clock reads.
                            return (++checks % 32 == 0)
                                       ? state.Stopped()
                                       : state.stop.load(std::memory_order_relaxed) !=
                                             SindiParallelState::Stop::NONE;
                        };
                    }
                    param.is_inner_id_allowed = slot.filter;
                    const auto end = std::min(part.end, part.cursor + 4);
                    while (part.cursor < end and not state.Stopped()) {
                        const auto window = request.windows[part.cursor];
                        const auto offset = window * request.window_size;
                        slot.computer->SetTermPruneEnabled(not request.term_prune_enabled or
                                                           request.term_prune_enabled(window));
                        // A heap already full on entry consumes and zeros every
                        // score. The initial fill may leave signed scores behind.
                        const bool full = part.capacity != 0 && part.heap.size() == part.capacity;
                        const bool clear_scratch =
                            state.clear_window_scratch && !(uninterrupted && full);
                        if (clear_scratch) {
                            slot.context.BeginScratchWindow();
                        } else {
                            slot.context.record_scratch_ranges = false;
                        }
                        if (profile_search) {
                            slot.context.scanned_postings = 0;
                        }
                        const auto compute_before = profile_search ? slot_stats->compute_ns : 0;
                        {
                            QueryProfileTimer compute_timer(profile_search ? &slot_stats->compute_ns
                                                                           : nullptr);
                            request.datacell->QueryWindow(slot.dists.data(),
                                                          window,
                                                          slot.computer,
                                                          request.use_term_lists,
                                                          slot.context);
                        }
                        if (profile_search) {
                            const auto elapsed = slot_stats->compute_ns - compute_before;
                            slot_stats->postings += slot.context.scanned_postings;
                            const std::array<uint64_t, 5> limits{
                                50000, 200000, 1000000, 5000000, 20000000};
                            uint64_t bucket = 0;
                            while (bucket < limits.size() and elapsed >= limits[bucket]) {
                                ++bucket;
                            }
                            ++slot_stats->histogram[bucket];
                            if (elapsed >= slot_stats->compute_max_ns) {
                                slot_stats->compute_max_ns = elapsed;
                                slot_stats->slowest_window = window;
                                slot_stats->slowest_postings = slot.context.scanned_postings;
                            }
                        }
                        if (slot_stats != nullptr) {
                            ++slot_stats->computed;
                            ++slot_stats->attempted;
                        }
                        bool stopped;
                        {
                            QueryProfileTimer consume_timer(profile_search ? &slot_stats->consume_ns
                                                                           : nullptr);
                            if (request.use_term_lists) {
                                stopped =
                                    request.datacell->InsertHeapByWindow(slot.dists.data(),
                                                                         window,
                                                                         slot.computer,
                                                                         part.heap,
                                                                         param,
                                                                         offset,
                                                                         KNN_SEARCH,
                                                                         slot.filter != nullptr,
                                                                         slot.context);
                            } else {
                                const auto docs = static_cast<uint32_t>(
                                    std::min(request.window_size, request.element_count - offset));
                                stopped =
                                    request.datacell->InsertHeapByDists(slot.dists.data(),
                                                                        docs,
                                                                        part.heap,
                                                                        param,
                                                                        offset,
                                                                        KNN_SEARCH,
                                                                        slot.filter != nullptr);
                            }
                        }
                        if (clear_scratch) {
                            QueryProfileTimer clear_timer(profile_search ? &slot_stats->clear_ns
                                                                         : nullptr);
                            slot.context.ClearWindowScratch(slot.dists.data(), request.window_size);
                        }
                        if (part_stats != nullptr) {
                            part_stats->candidates = part.heap.size();
                        }
                        // Preserve the original SINDI processed-window counter,
                        // which includes a window stopped during candidate consumption.
                        // Optional diagnostics separately count fully consumed windows.
                        state.completed_windows.fetch_add(1, std::memory_order_relaxed);
                        if (stopped) {
                            break;
                        }
                        if (slot_stats != nullptr) {
                            ++slot_stats->consumed;
                            ++part_stats->windows;
                        }
                        ++part.cursor;
                    }
                }
                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    if (part.cursor < part.end and not state.Stopped()) {
                        ready.push_back(shard);
                    }
                    if (fair) {
                        --active_parts;
                    }
                    if (demand) {
                        demand->UpdateReady(!ready.empty() && !state.Stopped());
                    }
                }
                if (fair) {
                    work_changed.notify_all();
                    shared.NotifyCapacity();
                    if (id != 0 && demand->ShouldYield()) {
                        ++state.helper_yields;
                        break;
                    }
                }
            }
        } catch (...) {
            state.RequestStop(SindiParallelState::Stop::ERROR);
            throw;
        }
    };
    std::vector<std::future<void>> futures;
    futures.reserve(state.granted - 1);
    std::exception_ptr failure;
    std::exception_ptr submit_failure;
    std::mutex futures_mutex;
    std::mutex failure_mutex;
    std::atomic<uint32_t> helpers{0};
    std::atomic<uint32_t> peak{1};
    std::atomic<uint32_t> completed_helpers{0};
    std::atomic<uint32_t> active_filters{state.user_filter ? 1U : 0U};
    std::atomic<uint32_t> peak_filters{active_filters.load()};
    try {
        if (fair) {
            demand = std::make_unique<SearchExecutionDemand>(
                state.resources,
                state.granted,
                [&](uint32_t id, std::shared_ptr<SearchExecutionPermit> permit) {
                    std::unique_ptr<ConcurrentFilterLease> helper_lease;
                    if (provider) {
                        helper_lease = provider->TryLease(1);
                        if (!helper_lease) {
                            return false;
                        }
                        const bool valid_helper_lease = helper_lease->evaluators.size() == 1 &&
                                                        helper_lease->evaluators[0] != nullptr;
                        CHECK_ARGUMENT(valid_helper_lease, "invalid helper filter lease");
                    }
                    std::lock_guard<std::mutex> lock(futures_mutex);
                    // Allocate the future slot before accepting a borrowed-state task.
                    futures.emplace_back();
                    auto active = helpers.fetch_add(1) + 2;
                    auto previous = peak.load();
                    while (active > previous && !peak.compare_exchange_weak(previous, active)) {
                    }
                    const bool has_filter = helper_lease != nullptr;
                    if (has_filter) {
                        auto filters = active_filters.fetch_add(1) + 1;
                        auto high = peak_filters.load();
                        while (filters > high &&
                               !peak_filters.compare_exchange_weak(high, filters)) {
                        }
                    }
                    try {
                        futures.back() = shared.pool->GeneralEnqueue(
                            [&,
                             id,
                             permit = std::move(permit),
                             lease = std::move(helper_lease)]() mutable {
                                struct Done {
                                    std::shared_ptr<SearchExecutionPermit> permit;
                                    std::unique_ptr<ConcurrentFilterLease> lease;
                                    std::unique_ptr<Slot>& slot;
                                    std::atomic<uint32_t>& filters;
                                    std::atomic<uint32_t>& helpers;
                                    std::atomic<uint32_t>& completed;
                                    ~Done() {
                                        if (slot) {
                                            slot->filter.reset();
                                        }
                                        if (lease) {
                                            lease.reset();
                                            --filters;
                                        }
                                        --helpers;
                                        ++completed;
                                        permit->Release();
                                    }
                                } done{permit,
                                       std::move(lease),
                                       slots[id],
                                       active_filters,
                                       helpers,
                                       completed_helpers};
                                run(id, done.lease ? done.lease->evaluators[0] : FilterPtr{});
                            });
                    } catch (...) {
                        if (has_filter) {
                            --active_filters;
                        }
                        --helpers;
                        futures.pop_back();
                        throw;
                    }
                    return true;
                },
                [&](std::exception_ptr error) {
                    {
                        std::lock_guard<std::mutex> lock(failure_mutex);
                        if (!submit_failure) {
                            submit_failure = std::move(error);
                        }
                    }
                    state.RequestStop(SindiParallelState::Stop::ERROR);
                    {
                        std::lock_guard<std::mutex> lock(queue_mutex);
                    }
                    work_changed.notify_all();
                });
            demand->SetReady(!ready.empty());
        } else {
            for (uint32_t i = 1; i < state.granted; ++i) {
                futures.push_back(shared.pool->GeneralEnqueue(run, i));
            }
        }
        run(0);
    } catch (...) {
        state.RequestStop(SindiParallelState::Stop::ERROR);
        failure = std::current_exception();
    }
    if (demand) {
        demand->Close();  // No more submit callbacks can mutate futures.
    }
    if (!failure && demand) {
        failure = demand->GetFailure();
    }
    if (!failure) {
        std::lock_guard<std::mutex> lock(failure_mutex);
        failure = submit_failure;
    }
    const auto wait_start =
        profile_search ? SindiParallelState::Clock::now() : SindiParallelState::Clock::time_point{};
    for (auto& future : futures) {
        try {
            future.get();
        } catch (...) {
            if (failure == nullptr) {
                failure = std::current_exception();
            }
        }
    }
    if (profile_search) {
        diagnostics->wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   SindiParallelState::Clock::now() - wait_start)
                                   .count();
    }
    if (fair) {
        state.granted = peak.load();
        state.helper_launches = completed_helpers.load();
        state.filter_slots = peak_filters.load();
        state.helper_deferrals = demand ? demand->DeferredCount() : 0;
    }
    if (diagnostics != nullptr) {
        diagnostics->completed_extra = fair ? completed_helpers.load() : reservation.completed;
        if (fair) {
            diagnostics->filter_limited = state.helper_deferrals != 0;
        }
    }
    for (const auto& slot : slots) {
        if (!slot) {
            continue;
        }
        if (request.statistics != nullptr and slot->context.has_untracked_approximate_evaluations) {
            request.statistics->complete.store(false, std::memory_order_relaxed);
        }
    }
    for (uint64_t i = 1; i < slot_cpu.size(); ++i) {
        if (cpu_seen[i] != 0) {
            state.worker_cpu_available = state.worker_cpu_available && slot_cpu[i].available;
            state.worker_cpu_ns += slot_cpu[i].nanoseconds;
        }
    }
    if (diagnostics != nullptr) {
        for (uint64_t i = 0; i < groups; ++i) {
            diagnostics->partitions[i].candidates = partitions[i].heap.size();
        }
    }
    if (failure) {
        state.stop.store(SindiParallelState::Stop::ERROR, std::memory_order_relaxed);
        std::rethrow_exception(failure);
    }
    if (SindiParallelState::Clock::now() >= state.deadline) {
        // Workers have drained and original exceptions were handled above.
        // The final timeout classification takes precedence over callback stop.
        state.stop.store(SindiParallelState::Stop::DEADLINE, std::memory_order_relaxed);
        if (request.statistics != nullptr) {
            request.statistics->is_timeout.store(true, std::memory_order_relaxed);
        }
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "SINDI parallel search deadline exceeded after drain");
    }
    QueryProfileTimer merge_timer(profile_search ? &diagnostics->merge_ns : nullptr);
    SindiCandidateHeap merged(CompareByFirst{true}, Vector<SindiCandidate>(request.allocator));
    for (auto& part : partitions) {
        while (not part.heap.empty()) {
            const auto candidate = part.heap.top();
            SindiMergeCandidate(merged, candidate, request.search.ef);
            part.heap.pop();
        }
    }
    output = std::move(merged);
}

}  // namespace vsag
