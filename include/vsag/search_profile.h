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

#pragma once

#include <atomic>
#include <cstdint>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <vector>

namespace vsag {

/**
 * @brief Minimal request-owned profiling for single-query IVF custom-distance KNN.
 * All stored durations are nanoseconds. Worker start/end are relative to scan start.
 * scan includes worker submission, execution and drain; total includes the public IVF call.
 * For score-ordered filtering, scan additionally includes ordering and filtering, while
 * worker timing and CPU fields describe the scoring phase only.
 * In graph search, a worker slot spans eligibility scanning, scoring slices and heap
 * construction. start_ns and end_ns bracket all tasks, including idle gaps. Use
 * execution_ns (wall_ms) for accumulated task time, not end_ns - start_ns.
 * cpu_ns sums each task's CPU time on its executing thread, which may differ between
 * tasks. CPU time on threads created by callbacks is excluded.
 * Attribute and callback timings are wall durations and may include blocking.
 * Medoid routing callbacks are included in total wall time, but not in scan or worker
 * timings, candidate counts, or batch counts. SearchStatistics counts the center
 * evaluations in the ROUTING phase.
 * Worker times overlap: never add them and interpret the sum as wall latency.
 * Read/serialize only after search returns or throws. Do not mutate fields during search.
 */
class SearchProfile {
public:
    struct Wall {
        uint64_t total_ns{0};
        uint64_t scan_ns{0};
    };

    // Non-overlapping elapsed times within scan_ns, including worker dispatch and drain.
    struct RankedStages {
        // Includes worker-local heap construction.
        uint64_t score_ns{0};
        // Initializes the merge queue with worker heads.
        uint64_t merge_ns{0};
        // Accumulates selection and deduplication across refills.
        uint64_t sort_ns{0};
        // Compatibility field; always zero since deduplication is part of sort_ns.
        uint64_t dedup_ns{0};
        uint64_t filter_ns{0};
        // All post-threshold entries before deduplication, not just the consumed prefix.
        uint64_t sort_candidates{0};
    };

    struct alignas(64) Worker {
        uint64_t start_ns{0};
        uint64_t end_ns{0};
        uint64_t execution_ns{0};
        uint64_t cpu_ns{0};
        uint64_t attribute_exec_ns{0};
        uint64_t distance_callback_ns{0};
        uint64_t buckets{0};
        uint64_t distance_candidates{0};
        uint64_t distance_batches{0};
        bool cpu_available{false};
        // Use the existing alignment padding; only the caller writes this in worker 0.
        bool ranked{false};
        // Valid physical entries rejected before scoring, including replicas. IVF uses
        // 32-bit inner IDs. Keep this counter in the padding before the ranked stages.
        uint32_t attr_rejected{0};
        RankedStages stages{};
    };
    static_assert(sizeof(Worker) == 128, "Keep the existing profiling worker stride");

    [[nodiscard]] const RankedStages*
    GetRankedStages() const noexcept {
        return workers.empty() or not workers.front().ranked ? nullptr : &workers.front().stages;
    }

    Wall wall;
    std::vector<Worker> workers;
    // Normal return, including a partial timeout result; false when search throws.
    bool complete{false};

    /** @brief Internal lifecycle API: reject concurrent reuse before resetting output. */
    bool
    Begin() noexcept {
        bool expected = false;
        if (not active_.compare_exchange_strong(expected, true)) {
            return false;
        }
        wall = Wall{};
        workers.clear();
        complete = false;
        graph_eligible_postings = 0;
        return true;
    }

    void
    Finish() noexcept {
        active_.store(false);
    }

    /**
     * @brief Caller-thread report: one summary line followed by one line per worker.
     * scan_avg_cores = sum(worker CPU) / scan wall; unavailable CPU is printed as NA,
     * never as zero cores. CPU validity is explicit for each worker and the summary.
     * Counts describe submitted callback candidates (including a batch that throws),
     * not distinct IDs; replicated bucket entries can be counted multiple times.
     */
    std::string
    ToString(uint64_t query_id = 0) const {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::fixed << std::setprecision(3);
        uint64_t cpu_ns = 0;
        bool cpu_available = not workers.empty();
        for (const auto& worker : workers) {
            cpu_available = cpu_available and worker.cpu_available;
            cpu_ns += worker.cpu_ns;
        }
        out << "[IVF_PROFILE] query=" << query_id << " parallelism=" << workers.size()
            << " complete=" << (complete ? "true" : "false")
            << " total_wall_ms=" << wall.total_ns / 1e6 << " scan_wall_ms=" << wall.scan_ns / 1e6
            << " cpu_available=" << (cpu_available ? "true" : "false") << " worker_cpu_ms=";
        if (cpu_available) {
            out << cpu_ns / 1e6;
        } else {
            out << "NA";
        }
        out << " scan_avg_cores=";
        if (cpu_available and wall.scan_ns > 0) {
            out << static_cast<double>(cpu_ns) / wall.scan_ns;
        } else {
            out << "NA";
        }
        out << " graph_eligible_postings=" << graph_eligible_postings;
        if (const auto* stages = GetRankedStages(); stages != nullptr) {
            out << " score_wall_ms=" << stages->score_ns / 1e6
                << " merge_wall_ms=" << stages->merge_ns / 1e6
                << " sort_wall_ms=" << stages->sort_ns / 1e6
                << " dedup_wall_ms=" << stages->dedup_ns / 1e6
                << " filter_wall_ms=" << stages->filter_ns / 1e6
                << " sort_candidates=" << stages->sort_candidates;
        }
        out << '\n';
        uint64_t id = 0;
        for (const auto& worker : workers) {
            out << "[IVF_WORKER] query=" << query_id << " worker=" << id++
                << " start_ms=" << worker.start_ns / 1e6 << " end_ms=" << worker.end_ns / 1e6
                << " wall_ms=" << worker.execution_ns / 1e6
                << " cpu_available=" << (worker.cpu_available ? "true" : "false") << " cpu_ms=";
            if (worker.cpu_available) {
                out << worker.cpu_ns / 1e6;
            } else {
                out << "NA";
            }
            out << " buckets=" << worker.buckets << " candidates=" << worker.distance_candidates
                << " batches=" << worker.distance_batches
                << " attr_ms=" << worker.attribute_exec_ns / 1e6
                << " dist_ms=" << worker.distance_callback_ns / 1e6
                << " attr_rejected=" << worker.attr_rejected << '\n';
        }
        return out.str();
    }

private:
    std::atomic<bool> active_{false};

public:
    // Keep active_ at its original offset for clients built against the old header.
    // This counter uses the remaining tail padding on the supported 64-bit ABI.
    // Do not append or reorder members without reviewing binary compatibility.
    // Physical graph postings before replica deduplication and scoring budget.
    uint32_t graph_eligible_postings{0};
};

}  // namespace vsag
