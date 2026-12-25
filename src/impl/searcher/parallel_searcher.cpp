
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
#include <cmath>
#include <future>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "datacell/flatten_interface.h"
#include "graph_search_access.h"
#include "graph_search_frontier.h"
#include "impl/heap/standard_heap.h"
#include "impl/logger/logger.h"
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

    auto num_threads = inner_search_param.parallel_search_thread_count - 1;

    using SearchTask = std::tuple<float*, float*, InnerIdType*, uint64_t>;
    std::vector<SPSCQueue<SearchTask, 1024>> queues(num_threads);

    std::atomic<uint32_t> num_points{0};
    std::atomic<bool> worker_failed{false};

    auto task = [&](uint64_t thread_id) {
        auto worker_computer = flatten->FactoryComputer(query);
        RecordQueryComputerCreation(ctx == nullptr ? nullptr : ctx->stats);
        SearchTask item;
        while (true) {
            if (queues[thread_id].Pop(item)) {
                auto [distances, lower_bounds, ids, count] = item;
                if (distances == nullptr) {
                    break;
                }
                try {
                    if (inner_search_param.enable_rabitq_one_bit_search) {
                        flatten->QueryWithDistanceLowerBound(
                            distances, lower_bounds, worker_computer, ids, count, ctx);
                    } else {
                        flatten->Query(distances, worker_computer, ids, count, ctx);
                    }
                } catch (...) {
                    // The coordinator waiting below must stop waiting for this num_points
                    // update. The exception remains stored in the packaged task.
                    worker_failed.store(true, std::memory_order_release);
                    throw;
                }
                num_points.fetch_add(count, std::memory_order_release);
            } else {
                CpuRelax();
            }
        }
    };

    std::vector<std::future<void>> futures;
    futures.reserve(num_threads);

    // A queued fdatasync inside Query can throw after the workers are polling this stack
    // frame's queues. Drain every worker and join its future before unwinding: destroying
    // a future does not join it, and these workers reference the arrays above. Capture the
    // first worker error while still joining every sibling, then rethrow it only after the
    // last join. During unwind the guard drops that error in favor of the one in flight.
    auto shutdown_workers = [&queues, &futures, num_threads]() {
        for (uint64_t i = 0; i < num_threads; i++) {
            queues[i].Push({nullptr, nullptr, nullptr, 0});
        }
        std::exception_ptr first_worker_error;
        std::string first_worker_message;
        for (auto& future : futures) {
            try {
                future.get();
            } catch (const std::exception& e) {
                if (first_worker_error == nullptr) {
                    first_worker_error = std::current_exception();
                    try {
                        first_worker_message = e.what();
                    } catch (...) {
                        first_worker_message.clear();
                    }
                }
            } catch (...) {
                if (first_worker_error == nullptr) {
                    first_worker_error = std::current_exception();
                }
            }
        }
        if (first_worker_error != nullptr) {
            try {
                if (not first_worker_message.empty()) {
                    logger::error("parallel search worker failed: " + first_worker_message);
                }
            } catch (...) {
            }
            std::rethrow_exception(first_worker_error);
        }
    };
    struct WorkerJoinGuard {
        decltype(shutdown_workers)& drain;
        bool released = false;
        ~WorkerJoinGuard() noexcept {
            if (not released) {
                try {
                    drain();
                } catch (...) {
                }
            }
        }
    } worker_join_guard{shutdown_workers};

    // If submission throws partway through, the still-armed guard stops the workers
    // already polling the queues exactly once.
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
            auto* lower_bounds =
                collect_rabitq_lower_bound ? lower_bound_dists.data() + offset : nullptr;
            if (i < hard_task_count) {
                queues[i].Push({line_dists.data() + offset,
                                lower_bounds,
                                to_be_visited_id.data() + offset,
                                point_per_thread + 1});
                offset += point_per_thread + 1;
            } else {
                queues[i].Push({line_dists.data() + offset,
                                lower_bounds,
                                to_be_visited_id.data() + offset,
                                point_per_thread});
                offset += point_per_thread;
            }
        }

        // Pair with every worker completion release before consuming its distance writes.
        // A relaxed observation of the count does not publish those buffers on ARM.
        while (num_points.load(std::memory_order_acquire) < count_no_visited) {
            if (worker_failed.load(std::memory_order_acquire)) {
                // A failed worker never publishes its chunk. Join all workers through the
                // normal error path rather than consume those partial distance buffers.
                worker_join_guard.released = true;
                shutdown_workers();
                // A worker sets this flag only immediately before rethrowing into its
                // packaged task. If no error reached us, stop rather than consume the
                // incomplete distance buffers left by that worker.
                throw VsagException(ErrorType::INTERNAL_ERROR,
                                    "parallel search worker failed without an error");
            }
            if (offset >= count_no_visited) {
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

    // Release the guard before draining: shutdown_workers() rethrows the first worker
    // error here, and the destructor must not get the futures a second time.
    worker_join_guard.released = true;
    shutdown_workers();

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
