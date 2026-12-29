// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "lean128.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <future>
#include <iterator>
#include <limits>
#include <numeric>

#include "common.h"
#include "datacell/graph_interface.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "simd/fp32_simd.h"
#include "utils/lock_strategy.h"

namespace vsag::lean128 {

void
Context::For(uint32_t count, const std::function<void(uint32_t, uint32_t)>& fn) const {
    constexpr uint64_t block = 256;
    if (pool == nullptr || threads <= 1 || count <= block || pool->RequiresInlineExecution()) {
        fn(0, count);
        return;
    }

    std::atomic<uint64_t> next{0};
    const auto workers = std::min(threads, (count + block - 1) / block);
    std::vector<std::future<void>> jobs;
    jobs.reserve(workers);
    std::exception_ptr error;
    try {
        for (uint64_t i = 0; i < workers; ++i) {
            jobs.emplace_back(pool->GeneralEnqueue([&]() {
                for (;;) {
                    const auto begin = next.fetch_add(block, std::memory_order_relaxed);
                    if (begin >= count) {
                        return;
                    }
                    fn(static_cast<uint32_t>(begin),
                       static_cast<uint32_t>(std::min<uint64_t>(count, begin + block)));
                }
            }));
        }
    } catch (...) {
        error = std::current_exception();
    }
    // Every worker borrows the current graph. Drain it even on submission failure.
    for (auto& job : jobs) {
        try {
            job.get();
        } catch (...) {
            if (error == nullptr) {
                error = std::current_exception();
            }
        }
    }
    if (error != nullptr) {
        std::rethrow_exception(error);
    }
}

Reverse::Reverse(const Graph& graph, const Graph& extra)
    : offsets_(graph.offsets.size()), arcs_(graph.edges.size() + extra.edges.size()) {
    for (const auto* layer : {&graph, &extra}) {
        for (const auto to : layer->edges) {
            ++offsets_[to + 1];
        }
    }
    std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());
    auto cursor = offsets_;
    for (uint32_t from = 0; from < graph.Size(); ++from) {
        auto append = [&](const Graph& layer, uint64_t base) {
            auto edge = base + layer.offsets[from];
            for (const auto to : layer.Row(from)) {
                arcs_[cursor[to]++] = {from, edge++};
            }
        };
        append(graph, 0);
        if (!extra.edges.empty()) {
            append(extra, graph.edges.size());
        }
    }
}

std::vector<uint32_t>
parents(const Graph& graph, uint32_t entry) {
    std::vector<uint32_t> parent(graph.Size(), INVALID_ID);
    std::vector<uint32_t> queue{entry};
    for (uint64_t i = 0; i < queue.size(); ++i) {
        const auto from = queue[i];
        for (const auto to : graph.Row(from)) {
            if (to != entry && parent[to] == INVALID_ID) {
                parent[to] = from;
                queue.push_back(to);
            }
        }
    }
    return parent;
}

namespace {

using Top = std::array<Candidate, 128>;

// Bound expansion even at hubs. An open-addressed table avoids one allocation
// per candidate and keeps duplicate filtering independent of the dataset size.
class Candidates {
public:
    void
    Reset(uint32_t self) {
        occupied_.fill(0);
        items_.clear();
        Add(self);
    }

    [[nodiscard]] bool
    Full() const {
        return items_.size() == LIMIT;
    }

    void
    Add(uint32_t id) {
        if (Full()) {
            return;
        }
        uint32_t slot = (id * 2654435761U) >> 18;
        while (occupied_[slot] != 0) {
            if (items_[occupied_[slot] - 1].id == id) {
                return;
            }
            slot = (slot + 1) & (2 * LIMIT - 1);
        }
        items_.push_back({id, 0});
        occupied_[slot] = static_cast<uint16_t>(items_.size());
    }

    void
    Seed(const Graph& graph, const Reverse& reverse) {
        auto expand = [&](uint32_t id) {
            for (const auto to : graph.Row(id)) {
                Add(to);
            }
            for (const auto& arc : reverse.Row(id)) {
                if (Full()) {
                    break;
                }
                Add(arc.from);
            }
        };
        expand(items_.front().id);
        const auto end = items_.size();
        for (uint64_t i = 1; i < end && !Full(); ++i) {
            expand(items_[i].id);
        }
    }

    void
    Expand(const Graph& graph, Neighbors previous, uint32_t self) {
        for (auto id : graph.Row(self)) {
            Add(id);
        }
        // Expand the closest 16 fully, then the local neighborhoods of the rest.
        for (uint32_t i = 0; i < 128; ++i) {
            const auto id = previous[self][i].id;
            Add(id);
            for (uint32_t j = 0; j < (i < 16 ? 128U : 32U); ++j) {
                Add(previous[id][j].id);
            }
        }
    }

    void
    Select(Top& out, std::span<const float* const> rows, uint64_t dim, uint32_t self) {
        // Give small or disconnected components deterministic outside seeds.
        for (uint64_t i = 1; items_.size() <= out.size(); ++i) {
            Add(static_cast<uint32_t>((self + i) % rows.size()));
        }
        auto first = items_.begin() + 1;  // slot zero holds self
        for (auto it = first; it != items_.end(); ++it) {
            const auto distance = FP32ComputeL2Sqr(rows[self], rows[it->id], dim);
            it->distance =
                std::isfinite(distance) ? distance : std::numeric_limits<float>::infinity();
        }
        auto less = [](const Candidate& a, const Candidate& b) {
            return a.distance == b.distance ? a.id < b.id : a.distance < b.distance;
        };
        const auto end = first + std::ssize(out);
        std::nth_element(first, end - 1, items_.end(), less);
        std::sort(first, end, less);
        std::copy_n(first, out.size(), out.begin());
    }

private:
    static constexpr uint32_t LIMIT = 8192;
    std::array<uint16_t, 2ULL * LIMIT> occupied_{};
    std::vector<Candidate> items_;
};

std::vector<Top>
neighborhoods(const Graph& graph,
              const Context& ctx,
              std::span<const float* const> rows,
              uint64_t dim) {
    std::vector<Top> seed(graph.Size());
    {
        const Reverse reverse(graph);
        ctx.For(graph.Size(), [&](uint32_t begin, uint32_t end) {
            Candidates candidates;
            for (uint32_t i = begin; i < end; ++i) {
                candidates.Reset(i);
                candidates.Seed(graph, reverse);
                candidates.Select(seed[i], rows, dim, i);
            }
        });
    }
    std::vector<Top> result(graph.Size());
    ctx.For(graph.Size(), [&](uint32_t begin, uint32_t end) {
        Candidates candidates;
        for (uint32_t i = begin; i < end; ++i) {
            candidates.Reset(i);
            candidates.Expand(graph, seed, i);
            candidates.Select(result[i], rows, dim, i);
        }
    });
    return result;
}
}  // namespace

void
refine(GraphInterface& storage,
       const std::shared_ptr<MutexArray>& locks,
       std::span<const uint32_t> ids,
       std::span<const float* const> rows,
       uint64_t dim,
       uint32_t entry,
       Allocator* allocator,
       SafeThreadPool* pool,
       uint64_t threads) {
    if (ids.size() <= 128) {
        return;
    }
    // Accepted input positions are not necessarily the graph's internal IDs.
    const auto last = *std::max_element(ids.begin(), ids.end());
    std::vector<uint32_t> local(static_cast<uint64_t>(last) + 1, INVALID_ID);
    for (uint32_t i = 0; i < ids.size(); ++i) {
        local[ids[i]] = i;
    }
    const auto valid = [&](uint32_t id) { return id <= last && local[id] != INVALID_ID; };
    CHECK_ARGUMENT(valid(entry), "missing PiPNN entry");
    Graph original;
    original.offsets.reserve(ids.size() + 1);
    original.edges.reserve(ids.size() * storage.MaximumDegree());
    Vector<uint32_t> row(allocator);
    for (auto id : ids) {
        original.offsets.push_back(original.edges.size());
        row.clear();
        storage.GetNeighbors(id, row);
        for (auto next : row) {
            CHECK_ARGUMENT(valid(next), "unknown PiPNN neighbor");
            original.edges.push_back(local[next]);
        }
    }
    original.offsets.push_back(original.edges.size());
    Context ctx{local[entry], {}, pool, threads};
    const auto near = neighborhoods(original, ctx, rows, dim);
    ctx.near = near;
    auto core = original;
    const auto cost = refine_local(ctx, original, core);
    refine_cross(ctx, original, cost, core);
    connect(ctx, original, cost, core);

    // Only publish completed rows through the storage abstraction. The fused
    // layout owns codes, labels and neighbor counts alongside the graph.
    for (uint32_t i = 0; i < ids.size(); ++i) {
        const auto updated = core.Row(i);
        if (!std::equal(updated.begin(), updated.end(), original.Row(i).begin())) {
            row.clear();
            for (auto next : updated) {
                row.push_back(ids[next]);
            }
            LockGuard guard(locks, ids[i]);
            storage.InsertNeighborsById(ids[i], row);
        }
    }
}
}  // namespace vsag::lean128
