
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
#include "graph_search_access.h"
#include "graph_search_frontier.h"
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
    graph_search_detail::SearchWorkspace workspace(alloc);
    auto* candidate_set = &workspace.candidates;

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

    // Expand one node at a time; only the distance batch is split across workers.
    auto buffers = workspace.MakeBuffers(graph->MaximumDegree(), false, false, 0);
    auto& to_be_visited_id = buffers.visit_ids;
    auto& line_dists = buffers.distances;
    auto& lower_bound_dists = buffers.lower_bounds;
    graph_search_detail::TraversalState state{graph,
                                              inner_search_param,
                                              workspace,
                                              buffers,
                                              *top_candidates,
                                              rabitq_lower_bound_candidates,
                                              false};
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

    auto score_bridges = [&](InnerIdType* ids, uint32_t count, float* distances) {
        flatten->Query(distances, computer, ids, count, ctx);
    };
    auto stop = [&](uint32_t, float distance) {
        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if (distance > lower_bound && top_candidates->Size() == ef) {
                return true;
            }
        }
        if (early_stopper and early_stopper->ShouldStop(distance)) {
            if (ctx->stats != nullptr) {
                ctx->stats->early_stop_count.fetch_add(1, std::memory_order_relaxed);
            }
            if (ctx->reasoning_ctx != nullptr) {
                ctx->reasoning_ctx->SetTermination(
                    ReasoningTermination::kDistanceEarlyStop);  // [reasoning]
            }
            return true;
        }
        return false;
    };
    auto expand = [&](const auto& current) {
        return graph_search_detail::expand_neighbors(
            graph,
            mutex_array_,
            current.second,
            vl,
            inner_search_param.is_inner_id_allowed,
            skip_strategy.get(),
            prefetch_stride_visit_,
            to_be_visited_id,
            buffers.neighbors,
            mode == KNN_SEARCH and inner_search_param.min_results > 0 ? &buffers.deferred_ids
                                                                      : nullptr);
    };
    auto execute = [&](uint32_t count_no_visited, bool one_bit, bool collect_rabitq_lower_bound) {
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
            if (one_bit) {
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
        }
    };
    auto consume =
        [&](InnerIdType cur_id, float dist, uint32_t i, bool collect_rabitq_lower_bound)
            __attribute__((always_inline)) {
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
                    return;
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
                if (graph_search_detail::admit<mode>(
                        dist, lower_bound, top_candidates->Size(), inner_search_param)) {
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
            };
    graph_search_detail::traverse<mode, true>(state, execute, score_bridges, stop, expand, consume);
    graph_search_detail::trim_results<mode>(inner_search_param, top_candidates.get());

    worker_drain_guard.Finish();

    if (ctx != nullptr and ctx->stats != nullptr) {
        ctx->stats->dist_cmp.fetch_add(state.dist_cmp, std::memory_order_relaxed);
        ctx->stats->hops.fetch_add(state.hops, std::memory_order_relaxed);
    }

    return top_candidates;
}

void
ParallelSearcher::SetMutexArray(MutexArrayPtr new_mutex_array) {
    mutex_array_.reset();
    mutex_array_ = std::move(new_mutex_array);
}

}  // namespace vsag
