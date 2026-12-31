// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <exception>
#include <future>
#include <vector>

#include "datacell/flatten_interface.h"
#include "impl/allocator/safe_allocator.h"
#include "sindi_cpu_timer.h"
#include "sindi_parallel_search.h"

namespace vsag {

// Only used for in-memory sparse FP32. The encoded query is read-only in
// SparseQuantizer::ComputeDistImpl. Each worker writes a disjoint result slice.
// False means no work started. After submission, drain the workers and propagate
// failures as in SearchSindiPartitions. Retrying would repeat reads and counters.
inline bool
try_parallel_sindi_rerank(SindiParallelState& state,
                          FlattenInterface& cell,
                          const ComputerInterfacePtr& computer,
                          const InnerIdType* ids,
                          float* distances,
                          uint64_t count,
                          const QueryContext& rerank_context) {
    constexpr uint64_t min_candidates = 48;
    const auto maximum = std::min<uint64_t>(state.granted, count / min_candidates);
    if (maximum < 2 || !cell.InMemory() || state.fair_execution || !state.resources ||
        !state.resources->pool || state.resources->pool->RequiresInlineExecution()) {
        return false;
    }

    // The window phase has returned its slots. Reacquire against current load.
    auto& shared = *state.resources;
    SearchExecutionReservation reservation(shared);
    reservation.extra = shared.TryReserve(static_cast<uint32_t>(maximum - 1));
    const auto width = reservation.extra + 1;
    if (width < 2) {
        return false;
    }

    std::vector<SindiCpuTime> cpu(state.profile_cpu ? width : 0);
    auto* profile = rerank_context.sparse_profile;
    std::vector<SparseQueryProfile> profiles(profile != nullptr ? width : 0);
    auto run = [&](uint32_t slot) {
        SearchExecutionWorkerCompletion completion(slot != 0 ? &reservation : nullptr);
        SindiCpuTime sample;
        SindiCpuTimer timer(state.profile_cpu && slot != 0, sample);
        // Only the caller may use its query allocator. Background slots own their scratch.
        auto scratch = slot == 0 ? nullptr : SafeAllocator::FactoryDefaultAllocator();
        QueryContext context = rerank_context;
        if (scratch) {
            context.alloc = scratch.get();
        }
        context.sparse_profile = profile != nullptr ? &profiles[slot] : nullptr;
        const uint64_t end = count * (slot + 1) / width;
        constexpr uint64_t batch = 64;
        for (uint64_t start = count * slot / width; start < end; start += batch) {
            // Caller checks the deadline again after joining. A filter budget
            // stop still permits reranking the candidates already collected.
            if (state.deadline != SindiParallelState::Clock::time_point::max() &&
                SindiParallelState::Clock::now() >= state.deadline) {
                break;
            }
            cell.Query(distances + start,
                       computer,
                       ids + start,
                       static_cast<InnerIdType>(std::min(batch, end - start)),
                       &context);
        }
        if (state.profile_cpu && slot != 0) {
            timer.Stop();
            cpu[slot] = sample;
        }
    };

    std::vector<std::future<void>> futures;
    futures.reserve(width - 1);
    std::exception_ptr error;
    try {
        for (uint32_t i = 1; i < width; ++i) {
            futures.emplace_back(shared.pool->GeneralEnqueue(run, i));
        }
        run(0);
    } catch (...) {
        error = std::current_exception();
    }
    for (auto& future : futures) {
        try {
            future.get();
        } catch (...) {
            if (!error) {
                error = std::current_exception();
            }
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }
    for (uint64_t i = 1; i < cpu.size(); ++i) {
        state.worker_cpu_ns += cpu[i].nanoseconds;
        state.worker_cpu_available = state.worker_cpu_available && cpu[i].available;
    }
    for (const auto& p : profiles) {
        profile->read_ns += p.read_ns;
        profile->compute_ns += p.compute_ns;
        profile->read_bytes += p.read_bytes;
        profile->read_ranges += p.read_ranges;
        profile->io_strategy = p.io_strategy;
    }
    return true;
}

}  // namespace vsag
