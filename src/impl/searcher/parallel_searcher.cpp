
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

#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "datacell/flatten_interface.h"
#include "impl/heap/standard_heap.h"
#include "impl/query_computer_pool.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/searcher/distance_early_stop.h"
#include "impl/searcher/searcher_utils.h"
#include "utils/cpu_relax.h"
#include "utils/filter_search_skip_strategy.h"
#include "utils/spsc_queue.h"
#include "vsag_exception.h"

namespace vsag {

ParallelSearcher::ParallelSearcher(const IndexCommonParam& common_param,
                                   std::shared_ptr<SafeThreadPool> search_pool,
                                   MutexArrayPtr mutex_array)
    : allocator_(common_param.allocator_.get()),
      pool(std::move(search_pool)),
      mutex_array_(std::move(mutex_array)) {
}

uint32_t
ParallelSearcher::visit(const GraphInterfacePtr& graph,
                        const VisitedListPtr& vl,
                        const Vector<std::pair<float, uint64_t>>& node_pair,
                        const FilterPtr& filter,
                        FilterSearchSkipStrategy* skip_strategy,
                        Vector<InnerIdType>& to_be_visited_id,
                        std::vector<Vector<InnerIdType>>& neighbors,
                        uint64_t point_visited_num,
                        Vector<InnerIdType>* deferred_ids) const {
    uint32_t count_no_visited = 0;

    if (this->mutex_array_ != nullptr) {
        for (uint64_t i = 0; i < point_visited_num; i++) {
            SharedLock lock(this->mutex_array_, node_pair[i].second);
            graph->GetNeighbors(node_pair[i].second, neighbors[i]);
        }
    } else {
        for (uint64_t i = 0; i < point_visited_num; i++) {
            graph->GetNeighbors(node_pair[i].second, neighbors[i]);
        }
    }

    for (uint64_t i = 0; i < point_visited_num; i++) {
        for (uint32_t j = 0; j < neighbors[i].size(); j++) {
            if (j + prefetch_stride_visit_ < neighbors[i].size()) {
                vl->Prefetch(neighbors[i][j + prefetch_stride_visit_]);
            }
            if (not vl->Get(neighbors[i][j])) {
                vl->Set(neighbors[i][j]);
                if (not filter || count_no_visited == 0 || skip_strategy == nullptr ||
                    skip_strategy->ShouldVisit() || filter->CheckValid(neighbors[i][j])) {
                    to_be_visited_id[count_no_visited] = neighbors[i][j];
                    count_no_visited++;
                } else if (deferred_ids != nullptr) {
                    deferred_ids->push_back(neighbors[i][j]);
                }
            }
        }
    }
    return count_no_visited;
}

DistHeapPtr
ParallelSearcher::Search(const GraphInterfacePtr& graph,
                         const FlattenInterfacePtr& flatten,
                         const VisitedListPtr& vl,
                         const void* query,
                         const InnerSearchParam& inner_search_param,
                         const LabelTablePtr& label_table,
                         QueryContext* ctx,
                         DistanceRecordVector* rabitq_lower_bound_candidates) const {
    if (inner_search_param.search_mode == KNN_SEARCH) {
        return this->search_impl<KNN_SEARCH>(graph,
                                             flatten,
                                             vl,
                                             query,
                                             inner_search_param,
                                             label_table,
                                             ctx,
                                             rabitq_lower_bound_candidates);
    }
    return this->search_impl<RANGE_SEARCH>(graph,
                                           flatten,
                                           vl,
                                           query,
                                           inner_search_param,
                                           label_table,
                                           ctx,
                                           rabitq_lower_bound_candidates);
}

template <InnerSearchMode mode>
DistHeapPtr
ParallelSearcher::search_impl(const GraphInterfacePtr& graph,
                              const FlattenInterfacePtr& flatten,
                              const VisitedListPtr& vl,
                              const void* query,
                              const InnerSearchParam& inner_search_param,
                              const LabelTablePtr& label_table,
                              QueryContext* ctx,
                              DistanceRecordVector* rabitq_lower_bound_candidates) const {
    // set customize query alloctor
    Allocator* alloc = select_query_allocator(ctx, allocator_);

    auto top_candidates = std::make_shared<StandardHeap<true, false>>(alloc, -1);
    auto candidate_set = std::make_shared<StandardHeap<true, false>>(alloc, -1);

    // Without an alpha from the caller the traversal is the plain fixed-ef search.
    std::optional<DistanceEarlyStop> early_stopper;
    if (ctx != nullptr and ctx->distance_early_stop_alpha > 0.0F) {
        if (ctx->stats != nullptr) {
            ctx->stats->early_stop_armed.store(true, std::memory_order_relaxed);
        }
        early_stopper.emplace(
            alloc, inner_search_param.rerank_topk, ctx->distance_early_stop_alpha);
    }

    if (not graph or not flatten) {
        return top_candidates;
    }
    if (inner_search_param.parallel_search_thread_count <= 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "parallel search thread count must be positive");
    }
    if (inner_search_param.parallel_search_thread_count > 1 and this->pool == nullptr) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "parallel search requires a non-null thread pool");
    }

    auto computer_lease = AcquireQueryComputer(flatten, query, ctx);
    const auto& computer = computer_lease.computer;

    auto is_id_allowed = inner_search_param.is_inner_id_allowed;
    auto ep = inner_search_param.ep;
    auto ef = inner_search_param.ef;

    float dist = 0.0F;
    auto lower_bound = std::numeric_limits<float>::max();

    uint32_t hops = 0;
    uint32_t dist_cmp = 0;
    uint32_t count_no_visited = 0;
    uint64_t beam = 1;
    uint32_t vector_size = graph->MaximumDegree() * beam;
    uint32_t current_start = 0;
    Vector<InnerIdType> to_be_visited_id(vector_size, alloc);
    std::vector<Vector<InnerIdType>> neighbors(beam,
                                               Vector<InnerIdType>(graph->MaximumDegree(), alloc));
    Vector<float> line_dists(vector_size, alloc);
    Vector<float> lower_bound_dists(vector_size, alloc);
    Vector<std::pair<float, uint64_t>> node_pair(beam, alloc);
    auto skip_strategy = create_filter_search_skip_strategy(
        inner_search_param.skip_strategy_type,
        inner_search_param.is_inner_id_allowed != nullptr
            ? inner_search_param.is_inner_id_allowed->ValidRatio()
            : 1.0F,
        inner_search_param.skip_ratio);
    if (rabitq_lower_bound_candidates != nullptr) {
        rabitq_lower_bound_candidates->clear();
    }

    Filter* attr_ft = nullptr;
    if (not inner_search_param.executors.empty() and inner_search_param.executors[0] != nullptr) {
        inner_search_param.executors[0]->Clear();
        attr_ft = inner_search_param.executors[0]->Run();
    }

    auto check_func = [&is_id_allowed, &attr_ft](InnerIdType id) {
        return (is_id_allowed == nullptr or is_id_allowed->CheckValid(id)) and
               (attr_ft == nullptr or attr_ft->CheckValid(id));
    };

    if (inner_search_param.enable_rabitq_one_bit_search) {
        flatten->QueryWithDistanceLowerBound(&dist, nullptr, computer, &ep, 1, ctx);
    } else {
        flatten->Query(&dist, computer, &ep, 1, ctx);
    }
    if (check_func(ep) and is_result_distance_eligible<mode>(dist, inner_search_param)) {
        top_candidates->Push(dist, ep);
        if (early_stopper) {
            early_stopper->Record(dist);
        }
    }
    // See BasicSearcher: the entry point's duplicate labels are only expanded from this seed block.
    if (inner_search_param.consider_duplicate and
        is_result_distance_eligible<mode>(dist, inner_search_param)) {
        for (const auto duplicate_id : graph->GetDuplicateIds(ep)) {
            if (check_func(duplicate_id)) {
                top_candidates->Push(dist, duplicate_id);
                if (early_stopper) {
                    early_stopper->Record(dist);
                }
            }
        }
        if constexpr (mode == KNN_SEARCH) {
            while (top_candidates->Size() > ef) {
                top_candidates->Pop();
            }
        }
    }
    if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
        while (dist > inner_search_param.radius and not top_candidates->Empty()) {
            top_candidates->Pop();
        }
    }
    if (not top_candidates->Empty()) {
        lower_bound = top_candidates->Top().first;
    }
    if (dist < THRESHOLD_ERROR) {
        inner_search_param.duplicate_id = ep;
    }
    candidate_set->Push(traversal_priority(dist), ep);
    vl->Set(ep);

    const uint64_t num_threads =
        (this->pool == nullptr or this->pool->IsCurrentThread())
            ? uint64_t{0}
            : static_cast<uint64_t>(inner_search_param.parallel_search_thread_count - 1);

    using SearchTask = std::tuple<float*, float*, InnerIdType*, uint64_t>;
    std::vector<SPSCQueue<SearchTask, 1024>> queues(num_threads);
    auto worker_exited = std::make_unique<std::atomic<bool>[]>(num_threads);
    for (uint64_t i = 0; i < num_threads; ++i) {
        worker_exited[i].store(false, std::memory_order_relaxed);
    }
    std::atomic<bool> worker_failed{false};
    std::atomic<bool> stop_workers{false};

    std::atomic<uint32_t> num_points{0};

    auto task = [&](uint64_t thread_id) {
        struct WorkerExitScope {
            std::atomic<bool>& exited;
            std::atomic<bool>& failed;
            bool completed_cleanly{false};

            ~WorkerExitScope() noexcept {
                if (not completed_cleanly) {
                    failed.store(true, std::memory_order_release);
                }
                exited.store(true, std::memory_order_release);
            }
        } exit_scope{worker_exited[thread_id], worker_failed};

        auto worker_computer = flatten->FactoryComputer(query);
        RecordQueryComputerCreation(ctx == nullptr ? nullptr : ctx->stats);
        SearchTask item;
        while (not stop_workers.load(std::memory_order_acquire)) {
            if (queues[thread_id].Pop(item)) {
                auto [distances, lower_bounds, ids, count] = item;
                if (distances == nullptr) {
                    exit_scope.completed_cleanly = true;
                    break;
                }
                if (inner_search_param.enable_rabitq_one_bit_search) {
                    flatten->QueryWithDistanceLowerBound(
                        distances, lower_bounds, worker_computer, ids, count, ctx);
                } else {
                    flatten->Query(distances, worker_computer, ids, count, ctx);
                }
                num_points.fetch_add(count, std::memory_order_release);
            } else {
                CpuRelax();
            }
        }
        exit_scope.completed_cleanly = true;
    };

    std::vector<std::future<void>> futures;
    futures.reserve(num_threads);
    struct WorkerDrainGuard {
        std::vector<SPSCQueue<SearchTask, 1024>>& worker_queues;
        std::vector<std::future<void>>& worker_futures;
        std::atomic<bool>* exited_flags;
        std::atomic<bool>& stop_flag;

        WorkerDrainGuard(std::vector<SPSCQueue<SearchTask, 1024>>& qs,
                         std::vector<std::future<void>>& fs,
                         std::atomic<bool>* exited,
                         std::atomic<bool>& stop) noexcept
            : worker_queues(qs), worker_futures(fs), exited_flags(exited), stop_flag(stop) {
        }
        WorkerDrainGuard(const WorkerDrainGuard&) = delete;
        WorkerDrainGuard&
        operator=(const WorkerDrainGuard&) = delete;

        void
        Finish() {
            drain_impl(true, false);
        }

        void
        AbortAndRethrow() {
            drain_impl(true, true);
        }

        ~WorkerDrainGuard() noexcept {
            try {
                drain_impl(false, true);
            } catch (...) {  // NOLINT(bugprone-empty-catch)
            }
        }

    private:
        void
        drain_impl(bool rethrow_first, bool abort_workers) {
            if (abort_workers or not rethrow_first) {
                stop_flag.store(true, std::memory_order_release);
            }
            const bool aborting = abort_workers or not rethrow_first;
            const uint64_t submitted = worker_futures.size();
            for (uint64_t i = 0; i < submitted; ++i) {
                while (not exited_flags[i].load(std::memory_order_acquire) and
                       not worker_queues[i].Push({nullptr, nullptr, nullptr, 0}) and not aborting) {
                    if (worker_futures[i].valid() and
                        worker_futures[i].wait_for(std::chrono::seconds(0)) ==
                            std::future_status::ready) {
                        break;
                    }
                    CpuRelax();
                }
            }
            std::exception_ptr first_error;
            for (auto& future : worker_futures) {
                if (not future.valid()) {
                    continue;
                }
                try {
                    future.get();
                } catch (...) {
                    if (first_error == nullptr) {
                        first_error = std::current_exception();
                    }
                }
            }
            worker_futures.clear();
            if (rethrow_first and first_error != nullptr) {
                std::rethrow_exception(first_error);
            }
        }
    } worker_drain_guard(queues, futures, worker_exited.get(), stop_workers);

    for (uint64_t i = 0; i < num_threads; i++) {
        futures.emplace_back(pool->GeneralEnqueue(task, i));
    }

    // Neighbors rejected by the filter are deferred rather than dropped: when the queue runs dry
    // before enough results are found, they are expanded as bridges toward the eligible region.
    Vector<InnerIdType> deferred_ids(alloc);
    uint64_t deferred_pos = 0;
    auto rescue_deferred = [&]() {
        if constexpr (mode != InnerSearchMode::KNN_SEARCH) {
            return false;
        } else {
            if (top_candidates->Size() >= inner_search_param.min_results ||
                deferred_pos >= deferred_ids.size()) {
                return false;
            }
            auto count = static_cast<uint32_t>(
                std::min<uint64_t>(deferred_ids.size() - deferred_pos, to_be_visited_id.size()));
            for (uint32_t i = 0; i < count; ++i) {
                to_be_visited_id[i] = deferred_ids[deferred_pos + i];
            }
            deferred_pos += count;
            flatten->Query(line_dists.data(), computer, to_be_visited_id.data(), count, ctx);
            dist_cmp += count;
            for (uint32_t i = 0; i < count; ++i) {
                candidate_set->Push(traversal_priority(line_dists[i]), to_be_visited_id[i]);
            }
            return true;
        }
    };

    while (true) {
        if (candidate_set->Empty() and not rescue_deferred()) {
            break;
        }
        hops++;
        auto num_explore_nodes = candidate_set->Size() < beam ? candidate_set->Size() : beam;

        auto current_first_node_pair = candidate_set->Top();
        node_pair[0] = current_first_node_pair;

        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if ((-current_first_node_pair.first) > lower_bound && top_candidates->Size() == ef) {
                break;
            }
        }
        // Checked against the first node of each popped beam, on this thread.
        if (early_stopper and early_stopper->ShouldStop(-current_first_node_pair.first)) {
            if (ctx->stats != nullptr) {
                ctx->stats->early_stop_count.fetch_add(1, std::memory_order_relaxed);
            }
            if (ctx->reasoning_ctx != nullptr) {
                ctx->reasoning_ctx->SetTermination(
                    ReasoningTermination::kDistanceEarlyStop);  // [reasoning]
            }
            break;
        }
        candidate_set->Pop();

        for (uint64_t i = 1; i < num_explore_nodes; i++) {
            node_pair[i] = candidate_set->Top();
            candidate_set->Pop();
        }

        count_no_visited = visit(
            graph,
            vl,
            node_pair,
            inner_search_param.is_inner_id_allowed,
            skip_strategy.get(),
            to_be_visited_id,
            neighbors,
            num_explore_nodes,
            mode == KNN_SEARCH and inner_search_param.min_results > 0 ? &deferred_ids : nullptr);

        bool collect_rabitq_lower_bound = false;
        if (inner_search_param.enable_rabitq_one_bit_search and top_candidates->Size() == ef and
            rabitq_lower_bound_candidates != nullptr) {
            collect_rabitq_lower_bound = true;
        }

        dist_cmp += count_no_visited;
        num_points.store(0, std::memory_order_relaxed);
        const auto task_count = num_threads + 1;
        auto point_per_thread = count_no_visited / task_count;
        auto hard_task_count = count_no_visited % task_count;

        uint64_t offset = 0;
        for (uint64_t i = 0; i < num_threads; ++i) {
            const uint64_t assigned = point_per_thread + (i < hard_task_count ? 1 : 0);
            if (assigned == 0) {
                continue;
            }
            auto* lower_bounds =
                collect_rabitq_lower_bound ? lower_bound_dists.data() + offset : nullptr;
            // At most one task is enqueued per helper per hop, and the barrier below either
            // observes its completion (emptying queues[i]) or aborts on worker_failed before
            // the next hop can enqueue another item.
            if (not queues[i].Push({line_dists.data() + offset,
                                    lower_bounds,
                                    to_be_visited_id.data() + offset,
                                    assigned})) {
                worker_drain_guard.AbortAndRethrow();
                throw std::runtime_error("ParallelSearcher task queue overflow");
            }
            offset += assigned;
        }

        // Pair with every worker completion release before consuming its distance writes.
        // A relaxed observation of the count does not publish those buffers on ARM.
        while (num_points.load(std::memory_order_acquire) < count_no_visited) {
            if (offset >= count_no_visited) {
                if (worker_failed.load(std::memory_order_acquire)) {
                    worker_drain_guard.AbortAndRethrow();
                    throw std::runtime_error("ParallelSearcher helper exited unexpectedly");
                }
                CpuRelax();
                continue;
            }
            const auto remaining_work = count_no_visited - offset;
            if (inner_search_param.enable_rabitq_one_bit_search) {
                auto* lower_bounds =
                    collect_rabitq_lower_bound ? lower_bound_dists.data() + offset : nullptr;
                flatten->QueryWithDistanceLowerBound(line_dists.data() + offset,
                                                     lower_bounds,
                                                     computer,
                                                     to_be_visited_id.data() + offset,
                                                     remaining_work,
                                                     ctx);
            } else {
                flatten->Query(line_dists.data() + offset,
                               computer,
                               to_be_visited_id.data() + offset,
                               remaining_work,
                               ctx);
            }
            num_points.fetch_add(remaining_work, std::memory_order_release);
            offset += remaining_work;
        };

        for (uint64_t i = 0; i < count_no_visited; i++) {
            dist = line_dists[i];
            const auto cur_id = to_be_visited_id[i];
            if (not is_finite_distance(dist)) {
                auto push_result = [&](InnerIdType result_id) {
                    if (not is_result_distance_eligible<mode>(dist, inner_search_param) or
                        not check_func(result_id)) {
                        return;
                    }
                    top_candidates->Push(dist, result_id);
                    if constexpr (mode == KNN_SEARCH) {
                        while (top_candidates->Size() > ef) {
                            top_candidates->Pop();
                        }
                    } else if (dist > inner_search_param.radius) {
                        top_candidates->Pop();
                    }
                };
                push_result(cur_id);
                if (inner_search_param.consider_duplicate) {
                    for (const auto duplicate_id : graph->GetDuplicateIds(cur_id)) {
                        push_result(duplicate_id);
                    }
                }
                candidate_set->Push(traversal_priority(dist), cur_id);
                if (not top_candidates->Empty()) {
                    lower_bound = top_candidates->Top().first;
                }
                continue;
            }
            if constexpr (mode == KNN_SEARCH) {
                if (collect_rabitq_lower_bound and lower_bound_dists[i] < lower_bound and
                    check_func(cur_id)) {
                    rabitq_lower_bound_candidates->emplace_back(lower_bound_dists[i], cur_id);
                }
            }
            if (dist < THRESHOLD_ERROR) {
                inner_search_param.duplicate_id = cur_id;
            }
            if (top_candidates->Size() < ef || lower_bound > dist ||
                (mode == RANGE_SEARCH && dist <= inner_search_param.radius)) {
                candidate_set->Push(-dist, cur_id);
                if (check_func(cur_id)) {
                    top_candidates->Push(dist, cur_id);
                    if (early_stopper) {
                        early_stopper->Record(dist);
                    }
                }
                if (inner_search_param.consider_duplicate) {
                    const auto duplicate_ids = graph->GetDuplicateIds(cur_id);
                    for (const auto& item : duplicate_ids) {
                        if (check_func(item)) {
                            top_candidates->Push(dist, item);
                            if (early_stopper) {
                                early_stopper->Record(dist);
                            }
                        }
                    }
                }

                if constexpr (mode == KNN_SEARCH) {
                    if (top_candidates->Size() > ef) {
                        top_candidates->Pop();
                    }
                }

                if (not top_candidates->Empty()) {
                    lower_bound = top_candidates->Top().first;
                }
            }
        }
    }

    if constexpr (mode == KNN_SEARCH) {
        while (top_candidates->Size() > inner_search_param.topk) {
            top_candidates->Pop();
        }
    } else if constexpr (mode == RANGE_SEARCH) {
        if (inner_search_param.range_search_limit_size > 0) {
            while (top_candidates->Size() > inner_search_param.range_search_limit_size) {
                top_candidates->Pop();
            }
        }
        while (not top_candidates->Empty() &&
               top_candidates->Top().first > inner_search_param.radius + THRESHOLD_ERROR) {
            top_candidates->Pop();
        }
    }

    worker_drain_guard.Finish();

    if (ctx != nullptr and ctx->stats != nullptr) {
        ctx->stats->dist_cmp.fetch_add(dist_cmp, std::memory_order_relaxed);
        ctx->stats->hops.fetch_add(hops, std::memory_order_relaxed);
    }

    return top_candidates;
}

void
ParallelSearcher::SetMutexArray(MutexArrayPtr new_mutex_array) {
    mutex_array_.reset();
    mutex_array_ = std::move(new_mutex_array);
}

}  // namespace vsag
