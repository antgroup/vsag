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

#include "pipnn_inreach_builder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <utility>

#include "utils/cpu_relax.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

constexpr uint32_t WIDTH = 128;
constexpr uint32_t EXPAND_ROWS = 8;
constexpr uint32_t EXPAND_PREFIX = 32;
constexpr uint32_t MAX_RESERVED = 8;

struct Neighbor {
    uint32_t id;
    float distance;

    bool
    operator<(const Neighbor& rhs) const {
        return distance < rhs.distance || (distance == rhs.distance && id < rhs.id);
    }
};

using Neighborhood = std::array<Neighbor, WIDTH>;
using ParallelFor = PiPNNInReachBuilder::ParallelFor;
using Distance = PiPNNInReachBuilder::Distance;
using Seeds = PiPNNInReachBuilder::Seeds;

// A row can admit at most WIDTH seeds and EXPAND_ROWS * EXPAND_PREFIX extra
// candidates. Stamp buckets by row so probing needs no per-point reset.
class CandidateSet {
public:
    CandidateSet() {
        stamps_.fill(UINT32_MAX);
    }

    bool
    Insert(uint32_t row, uint32_t id) {
        if (row == id) {
            return false;
        }
        uint32_t slot = (id * 2654435761U) >> 22U;
        while (stamps_[slot] == row) {
            if (ids_[slot] == id) {
                return false;
            }
            slot = (slot + 1) % ids_.size();
        }
        ids_[slot] = id;
        stamps_[slot] = row;
        return true;
    }

private:
    std::array<uint32_t, 1024> ids_{};
    std::array<uint32_t, 1024> stamps_{};
};

// Reuse seed distances. Other workers read only the sorted ID snapshot,
// never the row of scores currently being expanded.
void
expand_row(uint32_t t,
           Neighborhood& row,
           std::span<const uint64_t> offsets,
           std::span<const uint32_t> ids,
           const Distance& distance,
           CandidateSet& visited) {
    const auto seeds = [&](uint32_t id) {
        return ids.subspan(offsets[id], std::min<uint64_t>(WIDTH, offsets[id + 1] - offsets[id]));
    };
    std::array<Neighbor, WIDTH + EXPAND_ROWS * EXPAND_PREFIX> pool;
    uint32_t size = 0;
    const auto source = seeds(t);
    for (uint32_t i = 0; i < source.size(); ++i) {
        if (visited.Insert(t, source[i])) {
            pool[size++] = row[i];
        }
    }
    const auto add = [&](uint32_t id) {
        if (visited.Insert(t, id)) {
            pool[size++] = {id, distance(t, id)};
        }
    };
    for (uint32_t j = 0; j < std::min<uint64_t>(source.size(), EXPAND_ROWS); ++j) {
        const auto next = seeds(source[j]);
        for (uint32_t k = 0; k < std::min<uint64_t>(next.size(), EXPAND_PREFIX); ++k) {
            add(next[k]);
        }
    }
    for (uint32_t j = 0; j < source.size() && size < WIDTH; ++j) {
        const auto next = seeds(source[j]);
        const auto start = j < EXPAND_ROWS ? EXPAND_PREFIX : 0U;
        for (uint32_t k = start; k < next.size() && size < WIDTH; ++k) {
            add(next[k]);
        }
    }
    // Sparse or empty leaves may have fewer than WIDTH distinct two-hop IDs.
    for (uint64_t i = 1; size < WIDTH; ++i) {
        add((t + i) % (offsets.size() - 1));
    }
    if (size > WIDTH) {
        std::nth_element(pool.begin(), pool.begin() + WIDTH, pool.begin() + size);
    }
    std::sort(pool.begin(), pool.begin() + WIDTH);
    std::copy_n(pool.begin(), WIDTH, row.begin());
}

Vector<Neighborhood>
build_neighborhoods(uint32_t count,
                    Allocator* allocator,
                    const ParallelFor& parallel_for,
                    const Distance& distance,
                    const Seeds& seeds,
                    const std::function<void()>& release) {
    if (count <= WIDTH + 1) {
        release();
        Vector<Neighborhood> near(count, allocator);
        parallel_for(count, 64, [&](uint64_t begin, uint64_t end) {
            for (uint32_t t = begin; t < end; ++t) {
                auto& row = near[t];
                uint32_t size = 0;
                for (uint32_t id = 0; id < count; ++id) {
                    if (id != t) {
                        row[size++] = {id, distance(t, id)};
                    }
                }
                std::sort(row.begin(), row.begin() + size);
            }
        });
        return near;
    }

    Vector<uint64_t> offsets(static_cast<uint64_t>(count) + 1, 0, allocator);
    for (uint32_t t = 0; t < count; ++t) {
        offsets[t + 1] = offsets[t] + seeds(t).size();
    }
    Vector<uint32_t> ids(offsets.back(), allocator);
    parallel_for(count, 256, [&](uint64_t begin, uint64_t end) {
        for (uint32_t t = begin; t < end; ++t) {
            const auto source = seeds(t);
            std::copy(source.begin(), source.end(), ids.data() + offsets[t]);
        }
    });
    release();

    Vector<Neighborhood> near(count, allocator);
    parallel_for(count, 256, [&](uint64_t begin, uint64_t end) {
        Vector<Neighbor> scratch(allocator);
        for (uint32_t t = begin; t < end; ++t) {
            const auto size = offsets[t + 1] - offsets[t];
            auto& row = near[t];
            if (size > WIDTH) {
                scratch.resize(size);
            }
            auto* ranked = size > WIDTH ? scratch.data() : row.data();
            for (uint64_t i = 0; i < size; ++i) {
                const auto id = ids[offsets[t] + i];
                ranked[i] = {id, distance(t, id)};
            }
            if (size > WIDTH) {
                std::nth_element(ranked, ranked + WIDTH, ranked + size);
                std::copy_n(ranked, WIDTH, row.begin());
            }
            const auto kept = std::min<uint64_t>(WIDTH, size);
            std::sort(row.begin(), row.begin() + kept);
            for (uint32_t i = 0; i < kept; ++i) {
                ids[offsets[t] + i] = row[i].id;
            }
        }
    });
    parallel_for(count, 64, [&](uint64_t begin, uint64_t end) {
        CandidateSet visited;
        for (uint32_t t = begin; t < end; ++t) {
            expand_row(t, near[t], offsets, ids, distance, visited);
        }
    });
    return near;
}

// Rank zero is the most significant bit. Comparing masks lexicographically
// gives priority to covering the nearest missing origin, with no weights.
struct Ranks {
    std::array<uint64_t, 2> words{};

    void
    Set(uint32_t rank) {
        words[rank / 64] |= uint64_t{1} << (63 - rank % 64);
    }

    [[nodiscard]] bool
    Test(uint32_t rank) const {
        return (words[rank / 64] & (uint64_t{1} << (63 - rank % 64))) != 0;
    }

    [[nodiscard]] uint32_t
    First() const {
        return words[0] != 0 ? std::countl_zero(words[0]) : 64 + std::countl_zero(words[1]);
    }

    [[nodiscard]] Ranks
    Without(const Ranks& rhs) const {
        return {{words[0] & ~rhs.words[0], words[1] & ~rhs.words[1]}};
    }

    [[nodiscard]] Ranks
    Intersect(const Ranks& rhs) const {
        return {{words[0] & rhs.words[0], words[1] & rhs.words[1]}};
    }

    uint32_t
    Pop() {
        const auto first = First();
        if (first < WIDTH) {
            words[first / 64] ^= uint64_t{1} << (63 - first % 64);
        }
        return first;
    }
};

// IDs with the same low bits share a chain. Lookup always checks the full ID.
class RankIndex {
public:
    RankIndex() {
        head_.fill(UINT8_MAX);
    }

    void
    Reset(std::span<const Neighbor> row) {
        for (auto item : row_) {
            head_[item.id % head_.size()] = UINT8_MAX;
        }
        row_ = row;
        for (uint32_t i = 0; i < row.size(); ++i) {
            auto& slot = head_[row[i].id % head_.size()];
            previous_[i] = slot;
            slot = static_cast<uint8_t>(i);
        }
    }

    [[nodiscard]] uint32_t
    Find(uint32_t id) const {
        auto rank = head_[id % head_.size()];
        while (rank < WIDTH && row_[rank].id != id) {
            rank = previous_[rank];
        }
        return rank;
    }

private:
    std::span<const Neighbor> row_;
    std::array<uint8_t, 4096> head_{};
    std::array<uint8_t, WIDTH> previous_{};
};

// A row first holds its diverse prefix and the ordered fallback tail.
// Nominations read only the frozen prefix. The last position is reserved
// for an entry-reachability bridge until construction finishes.
struct Graph {
    std::span<const Neighborhood> near;
    std::span<uint32_t> edges;
    uint32_t width;
    uint32_t degree;
    uint32_t reserved;

    [[nodiscard]] std::span<uint32_t>
    Row(uint32_t id) const {
        return edges.subspan(static_cast<uint64_t>(id) * degree, degree);
    }

    [[nodiscard]] std::span<const Neighbor>
    Neighbors(uint32_t id) const {
        return std::span(near[id]).first(width);
    }

    void
    Order(uint32_t origin, RankIndex& rank) const {
        const auto candidates = Neighbors(origin);
        rank.Reset(candidates);
        auto out = Row(origin);
        uint32_t size = 0;
        Ranks blocked;
        for (uint32_t i = 0; i < width; ++i) {
            if (blocked.Test(i)) {
                continue;
            }
            const auto pivot = candidates[i].id;
            out[size++] = pivot;
            if (size == degree) {
                return;
            }
            // Reuse the distances from the pivot's sorted neighborhood.
            // Once even the farthest candidate cannot improve, stop.
            for (const auto& item : Neighbors(pivot)) {
                if (item.distance >= candidates.back().distance) {
                    break;
                }
                const auto j = rank.Find(item.id);
                if (j > i && j < width && item.distance < candidates[j].distance) {
                    blocked.Set(j);
                }
            }
        }
        while (size < degree) {
            out[size++] = candidates[blocked.Pop()].id;
        }
    }
};

// Keep a bounded, deterministic list per source. Identical gains are
// resolved by target ID, independently of the order workers finish.
struct Nominations {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    uint32_t size{0};
    std::array<uint32_t, MAX_RESERVED - 1> targets{};
    std::array<Ranks, MAX_RESERVED - 1> gains{};

    void
    Offer(uint32_t target, const Ranks& gain, uint32_t limit) {
        while (busy.test_and_set(std::memory_order_acquire)) {
            CpuRelax();
        }
        uint32_t i = size;
        while (i > 0 && (gain.words > gains[i - 1].words ||
                         (gain.words == gains[i - 1].words && target < targets[i - 1]))) {
            if (i < limit) {
                targets[i] = targets[i - 1];
                gains[i] = gains[i - 1];
            }
            --i;
        }
        if (i < limit) {
            targets[i] = target;
            gains[i] = gain;
            size = std::min(size + 1, limit);
        }
        busy.clear(std::memory_order_release);
    }

    void
    Commit(std::span<uint32_t> tail) const {
        if (size == 0) {
            return;
        }
        std::array<uint32_t, MAX_RESERVED> fallback;
        std::copy(tail.begin(), tail.end(), fallback.begin());
        std::copy_n(targets.begin(), size, tail.begin());
        auto end = size;
        for (uint32_t i = 0; end < tail.size(); ++i) {
            const auto id = fallback[i];
            if (std::find(targets.begin(), targets.begin() + size, id) == targets.begin() + size) {
                tail[end++] = id;
            }
        }
    }
};

void
nominate(const Graph& graph, uint32_t target, RankIndex& rank, std::span<Nominations> bins) {
    const auto candidates = graph.Neighbors(target);
    rank.Reset(candidates);
    std::array<Ranks, WIDTH> via;
    std::array<Ranks, WIDTH> clients;
    Ranks linked;
    Ranks missing;
    for (uint32_t i = 0; i < graph.width; ++i) {
        // A direct edge can cover the origin itself. A two-hop path must
        // strictly decrease its distance to target at the intermediate step.
        auto& options = via[i];
        options.Set(i);
        bool covered = false;
        const auto prefix = graph.Row(candidates[i].id).first(graph.degree - graph.reserved);
        for (const auto id : prefix) {
            if (id == target) {
                linked.Set(i);
                covered = true;
                break;
            }
            if (covered) {
                // A direct link still matters to later, more distant origins.
                continue;
            }
            const auto j = rank.Find(id);
            if (j < i && candidates[j].distance < candidates[i].distance) {
                options.Set(j);
                covered = linked.Test(j);
            }
        }
        if (!covered) {
            missing.Set(i);
            auto relays = options;
            for (auto j = relays.Pop(); j < WIDTH; j = relays.Pop()) {
                clients[j].Set(i);
            }
        }
    }
    for (uint32_t k = 0; k < graph.reserved - 1; ++k) {
        const auto i = missing.First();
        if (i == WIDTH) {
            return;
        }
        // Only a relay serving the nearest missing origin can win. Resolve
        // equal masks in favor of the nearer relay (ascending rank).
        auto& options = via[i];
        uint32_t best = options.Pop();
        auto gain = clients[best].Intersect(missing);
        for (uint32_t j = options.Pop(); j < WIDTH; j = options.Pop()) {
            const auto extra = clients[j].Intersect(missing);
            if (extra.words > gain.words) {
                best = j;
                gain = extra;
            }
        }
        bins[candidates[best].id].Offer(target, gain, graph.reserved - 1);
        missing = missing.Without(gain);
    }
}

void
connect_from_entry(const Graph& graph, uint32_t entry, Allocator* allocator) {
    const auto count = graph.near.size();
    Vector<uint8_t> live(count, 0, allocator);
    Vector<uint32_t> queue(allocator);
    queue.reserve(count);
    const auto reach = [&](uint32_t start) {
        auto cursor = queue.size();
        live[start] = 1;
        queue.push_back(start);
        while (cursor < queue.size()) {
            const auto id = queue[cursor++];
            for (const auto next : graph.Row(id).first(graph.degree - 1)) {
                if (live[next] == 0) {
                    live[next] = 1;
                    queue.push_back(next);
                }
            }
        }
    };
    reach(entry);
    if (queue.size() == count) {
        return;
    }
    // An unreached vertex cannot have a prefix edge from a live source.
    // Handle vertices with no incoming prefix first, then remaining cycles.
    Vector<uint8_t> incoming(count, 0, allocator);
    for (uint32_t id = 0; id < count; ++id) {
        if (live[id] == 0) {
            for (const auto next : graph.Row(id).first(graph.degree - 1)) {
                incoming[next] = 1;
            }
        }
    }
    Vector<uint8_t> used(count, 0, allocator);
    uint32_t cursor = 0;
    for (uint32_t phase = 0; phase < 2 && queue.size() < count; ++phase) {
        for (uint32_t t = 0; t < count; ++t) {
            if (live[t] != 0 || (phase == 0 && incoming[t] != 0)) {
                continue;
            }
            uint32_t source = UINT32_MAX;
            for (const auto& p : graph.Neighbors(t)) {
                if (live[p.id] != 0 && used[p.id] == 0) {
                    source = p.id;
                    break;
                }
            }
            if (source == UINT32_MAX) {
                // Each bridge consumes one slot and reaches at least one
                // new source with an unused slot, so one is always available.
                while (used[queue[cursor]] != 0) {
                    ++cursor;
                }
                source = queue[cursor++];
            }
            graph.Row(source).back() = t;
            used[source] = 1;
            reach(t);
        }
    }
}
}  // namespace

PiPNNInReachBuilder::PiPNNInReachBuilder(uint32_t count,
                                         uint32_t degree,
                                         uint32_t entry,
                                         Allocator* allocator,
                                         ParallelFor parallel_for,
                                         Distance distance)
    : count_(count),
      degree_(degree),
      entry_(entry),
      allocator_(allocator),
      parallel_for_(std::move(parallel_for)),
      distance_(std::move(distance)) {
    if (degree == 0 || degree > 64 || (count > 0 && entry >= count)) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid PiPNN InReach degree or entry");
    }
}

Vector<uint32_t>
PiPNNInReachBuilder::Build(const Seeds& seeds, const std::function<void()>& release) const {
    if (count_ <= degree_ + 1) {
        release();
        Vector<uint32_t> edges(allocator_);
        for (uint32_t i = 0; i < count_; ++i) {
            for (uint32_t j = 0; j < count_; ++j) {
                if (i != j) {
                    edges.push_back(j);
                }
            }
        }
        return edges;
    }

    const auto near =
        build_neighborhoods(count_, allocator_, parallel_for_, distance_, seeds, release);
    Vector<uint32_t> edges(static_cast<uint64_t>(count_) * degree_, allocator_);
    const auto reserved = std::min(degree_, std::clamp(degree_ / 4, 2U, MAX_RESERVED));
    const Graph graph{near, edges, std::min(WIDTH, count_ - 1), degree_, reserved};
    parallel_for_(count_, 128, [&](uint64_t begin, uint64_t end) {
        RankIndex rank;
        for (uint32_t id = begin; id < end; ++id) {
            graph.Order(id, rank);
        }
    });
    if (reserved > 1) {
        Vector<Nominations> bins(count_, allocator_);
        parallel_for_(count_, 128, [&](uint64_t begin, uint64_t end) {
            RankIndex rank;
            for (uint32_t id = begin; id < end; ++id) {
                nominate(graph, id, rank, bins);
            }
        });
        parallel_for_(count_, 256, [&](uint64_t begin, uint64_t end) {
            for (uint32_t id = begin; id < end; ++id) {
                bins[id].Commit(graph.Row(id).last(reserved));
            }
        });
    }
    connect_from_entry(graph, entry_, allocator_);
    return edges;
}

}  // namespace vsag
