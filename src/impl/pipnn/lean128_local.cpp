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

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <utility>

#include "lean128.h"

namespace vsag::lean128 {
namespace {

constexpr uint32_t LOCAL = 32;
constexpr uint32_t DONORS = 6;
constexpr uint32_t BATCH = 3;
constexpr uint32_t ROUNDS = 18;
// An arc is a final leg for at most 32 local sources and a first leg for at most
// 64 outgoing neighbors of its relay.
using Loss = std::vector<std::atomic<uint8_t>>;

template <typename F>
void
for_vertices(const Context& ctx, const F& fn) {
    ctx.For(static_cast<uint32_t>(ctx.near.size()), [&](uint32_t begin, uint32_t end) {
        for (uint32_t i = begin; i < end; ++i) {
            fn(i);
        }
    });
}

// Store rank + 1 in a small open-addressed table. Zero denotes a free slot.
template <uint32_t count>
class Ranks {
public:
    explicit Ranks(const std::array<Candidate, 128>& row) : row_(row) {
        for (uint32_t i = 0; i < count; ++i) {
            ranks_[slot(row[i].id)] = static_cast<uint8_t>(i + 1);
        }
    }

    [[nodiscard]] uint32_t
    Find(uint32_t id) const {
        const auto rank = ranks_[slot(id)];
        return rank == 0 ? count : rank - 1U;
    }

private:
    [[nodiscard]] uint32_t
    slot(uint32_t id) const {
        constexpr uint32_t slots = 4 * count;
        auto pos = (id * 2654435761U) >> (32 - std::countr_zero(slots));
        while (ranks_[pos] != 0 && row_[ranks_[pos] - 1].id != id) {
            pos = (pos + 1) & (slots - 1);
        }
        return pos;
    }

    const std::array<Candidate, 128>& row_;
    std::array<uint8_t, 4ULL * count> ranks_{};
};

uint64_t
position(const Graph& graph, uint32_t from, uint32_t to) {
    auto row = graph.Row(from);
    return static_cast<uint64_t>(std::find(row.begin(), row.end(), to) - row.begin());
}

bool
contains(const Graph& graph, uint32_t from, uint32_t to) {
    return position(graph, from, to) < graph.Row(from).size();
}

uint32_t
bit(uint32_t rank) {
    return uint32_t{1} << rank;
}

// clients[j] contains the sources that would reach t via the final edge near[j] -> t.
// A relay must be strictly closer to t. Equal distances never count as progress.
struct Coverage {
    std::array<uint32_t, LOCAL> clients{};
    uint32_t linked{0};
    uint32_t seen{0};

    Coverage(const Graph& graph, const std::array<Candidate, 128>& near, uint32_t t) {
        const Ranks<LOCAL> ranks(near);
        for (uint32_t i = 0; i < LOCAL; ++i) {
            clients[i] = bit(i);
            for (auto to : graph.Row(near[i].id)) {
                if (to == t) {
                    linked |= bit(i);
                } else {
                    const auto j = ranks.Find(to);
                    if (j < i && near[j].distance < near[i].distance) {
                        clients[j] |= bit(i);
                    }
                }
            }
        }
        for (auto mask = linked; mask != 0; mask &= mask - 1) {
            seen |= clients[std::countr_zero(mask)];
        }
    }

    // A pair with a single route protects both its legs. Count per edge on the frozen
    // original graph so each target can be processed independently.
    void
    Protect(const Graph& graph,
            const std::array<Candidate, 128>& near,
            uint32_t t,
            Loss& loss) const {
        uint32_t reached = 0;
        uint32_t multiple = 0;
        for (auto mask = linked; mask != 0; mask &= mask - 1) {
            const auto sources = clients[std::countr_zero(mask)];
            multiple |= reached & sources;
            reached |= sources;
        }
        for (auto mask = linked; mask != 0; mask &= mask - 1) {
            const auto j = std::countr_zero(mask);
            auto sole = clients[j] & ~multiple;
            if (sole == 0) {
                continue;
            }
            const auto relay = near[j].id;
            loss[graph.offsets[relay] + position(graph, relay, t)].fetch_add(
                static_cast<uint8_t>(std::popcount(sole)), std::memory_order_relaxed);
            for (sole &= ~bit(j); sole != 0; sole &= sole - 1) {
                const auto from = near[std::countr_zero(sole)].id;
                loss[graph.offsets[from] + position(graph, from, relay)].fetch_add(
                    1, std::memory_order_relaxed);
            }
        }
    }
};

struct State {
    std::atomic<uint32_t> incoming{0};
    std::atomic<uint32_t> popularity{0};
    uint32_t tried{0};
    bool live{false};
    bool bridged{false};
};

struct Pool {
    std::array<uint8_t, DONORS> slots{};
    uint8_t used{0};
    uint8_t count{0};
};

// Lower prices are easier to replace. Rank, reciprocity, alternate paths and local popularity
// distinguish redundant edges from likely entrances. Never remove the first neighbor, BFS tree
// edges, or incoming edges of vertices with indegree at most two.
void
price_row(const Graph& graph,
          const Context& ctx,
          uint32_t p,
          const std::vector<State>& state,
          const std::vector<uint32_t>& parent,
          const Loss& loss,
          std::vector<uint16_t>& price) {
    auto row = graph.Row(p);
    const Ranks<LOCAL> ranks(ctx.near[p]);
    const auto degree = static_cast<float>(row.size());
    const float pop = std::log2((static_cast<float>(state[p].popularity.load()) + 5.0F) / 37.0F);
    const float in = std::log2((static_cast<float>(state[p].incoming.load()) + 2.0F) / 12.0F);
    const float out = std::log2((degree + 1.0F) / 11.0F);
    std::array<std::pair<float, uint32_t>, 64> order;
    uint32_t count = 0;
    for (uint32_t j = 1; j < row.size(); ++j) {
        const auto t = row[j];
        const auto incoming = state[t].incoming.load();
        if (parent[t] == p || incoming <= 2) {
            continue;
        }
        const bool alt =
            std::any_of(row.begin(), row.end(), [&](auto v) { return contains(graph, v, t); });
        const float local = 1.0F / (1.0F + 0.25F * static_cast<float>(ranks.Find(t)));
        const float rank = 1.0F / static_cast<float>(j + 1);
        const float geom =
            2 * local + 4 * rank + (contains(graph, t, p) ? 0.6F : 0.0F) - (alt ? 0.9F : 0.0F);
        const float damage =
            std::log2(1.0F + static_cast<float>(loss[graph.offsets[p] + j].load()));
        const float dest = std::log2(static_cast<float>(incoming + 1U) / 11.0F);
        const float cost = geom + 1.25F * damage - 0.90F * dest;
        order[count++] = {cost + (0.85F * pop + 0.8F * in - 0.45F * out), j};
    }
    std::sort(order.begin(), order.begin() + count);
    for (uint32_t i = 0; i < count && i + 2 < row.size(); ++i) {
        const auto score = order[i].first + 3.0F * static_cast<float>(i) / degree;
        price[graph.offsets[p] + order[i].second] =
            static_cast<uint16_t>(std::clamp(static_cast<int>(32000 + 512 * score), 0, 65534));
    }
}

// Reserve one external direct entrance and one complete external two-hop entrance when
// available. Select from immutable prices, resolving ties in source order.
void
protect_entrances(const Reverse& reverse,
                  const Context& ctx,
                  uint32_t t,
                  const std::vector<uint16_t>& price,
                  Loss& loss) {
    const Ranks<128> ranks(ctx.near[t]);
    const auto none = price.size();
    uint64_t direct = none;
    uint64_t first = none;
    uint64_t last = none;
    uint16_t best = 0;
    for (const auto& tail : reverse.Row(t)) {
        if (ranks.Find(tail.from) == 128) {
            if (direct == none || price[tail.edge] > price[direct]) {
                direct = tail.edge;
            }
        } else if (best < LOCKED) {
            for (const auto& head : reverse.Row(tail.from)) {
                if (head.from == t || ranks.Find(head.from) != 128) {
                    continue;
                }
                const auto cost = std::min(price[head.edge], price[tail.edge]);
                if (first == none || cost > best) {
                    first = head.edge;
                    last = tail.edge;
                    best = cost;
                }
                break;
            }
        }
    }
    if (direct != none) {
        loss[direct].store(1, std::memory_order_relaxed);
    }
    if (first != none) {
        loss[first].store(1, std::memory_order_relaxed);
        loss[last].store(1, std::memory_order_relaxed);
    }
}

std::vector<uint16_t>
prepare(const Graph& graph,
        const Context& ctx,
        std::vector<State>& state,
        std::vector<Pool>& pools) {
    const auto parent = parents(graph, ctx.entry);
    const Reverse reverse(graph);
    Loss loss(graph.edges.size());
    for_vertices(ctx, [&](uint32_t t) {
        state[t].live = t == ctx.entry || parent[t] != INVALID_ID;
        state[t].incoming.store(static_cast<uint32_t>(reverse.Row(t).size()));
        for (uint32_t i = 0; i < LOCAL; ++i) {
            state[ctx.near[t][i].id].popularity.fetch_add(1, std::memory_order_relaxed);
        }
        Coverage(graph, ctx.near[t], t).Protect(graph, ctx.near[t], t, loss);
    });
    std::vector<uint16_t> price(graph.edges.size(), LOCKED);
    for_vertices(ctx, [&](uint32_t p) { price_row(graph, ctx, p, state, parent, loss, price); });
    for_vertices(ctx, [&](uint32_t t) { protect_entrances(reverse, ctx, t, price, loss); });
    for_vertices(ctx, [&](uint32_t p) {
        auto row = graph.Row(p);
        std::array<std::pair<uint16_t, uint32_t>, 64> choices;
        uint32_t count = 0;
        for (uint32_t j = 0; j < row.size(); ++j) {
            const auto edge = graph.offsets[p] + j;
            if (loss[edge].load() != 0) {
                price[edge] = LOCKED;
            }
            // Outside the entry tree, keep the first original predecessor through this pass.
            if (price[edge] != LOCKED &&
                (parent[row[j]] != INVALID_ID || reverse.Row(row[j]).front().edge != edge)) {
                choices[count++] = {price[edge], j};
            }
        }
        auto& pool = pools[p];
        pool.count =
            static_cast<uint8_t>(std::min({DONORS, count, static_cast<uint32_t>(row.size() / 4)}));
        std::partial_sort(choices.begin(), choices.begin() + pool.count, choices.begin() + count);
        for (uint32_t j = 0; j < pool.count; ++j) {
            pool.slots[j] = static_cast<uint8_t>(choices[j].second);
        }
    });
    return price;
}

struct Offers {
    std::array<std::atomic<uint64_t>, BATCH> keys{};

    // Keep the highest priorities regardless of scheduling. Cascade the smaller of the
    // incoming and displaced keys to the next slot. Each target makes one offer per round.
    void
    Push(uint64_t key, uint32_t capacity) {
        for (uint32_t j = 0; j < capacity && key != 0; ++j) {
            auto old = keys[j].load(std::memory_order_relaxed);
            while (old < key &&
                   !keys[j].compare_exchange_weak(old, key, std::memory_order_relaxed)) {
            }
            key = std::min(key, old);
        }
    }
};

bool
propose(const Context& ctx,
        const Graph& original,
        const Graph& core,
        uint32_t t,
        std::vector<State>& state,
        const std::vector<Pool>& pools,
        std::vector<Offers>& offers) {
    auto& target = state[t];
    if (target.tried == UINT32_MAX) {
        return false;
    }
    const auto& near = ctx.near[t];
    const Coverage routes(core, near, t);
    const int covered = std::popcount(routes.seen);
    const auto incoming = target.incoming.load();
    const bool weak = covered < 16 || incoming < 5;
    const bool disconnected = !target.live && !target.bridged;
    int best = -1;
    int gain = 0;
    uint32_t rank = LOCAL;
    for (auto mask = ~(routes.linked | target.tried); mask != 0 && (weak || disconnected);
         mask &= mask - 1) {
        const int i = std::countr_zero(mask);
        const auto p = near[i].id;
        const bool bridge = disconnected && state[p].live;
        const int extra = std::popcount(routes.clients[i] & ~routes.seen);
        if ((!bridge && (!weak || extra == 0)) || pools[p].used == pools[p].count ||
            contains(original, p, t)) {
            continue;
        }
        const int score =
            64 * extra + ((routes.seen & bit(i)) == 0 ? 32 : 0) - i + (bridge ? 128 : 0);
        if (score > best) {
            best = score;
            rank = i;
            gain = extra;
        }
    }
    if (rank == LOCAL) {
        target.tried = UINT32_MAX;
        return false;
    }
    target.tried |= bit(rank);
    const auto p = near[rank].id;
    const auto& pool = pools[p];
    // Prioritize zero indegree, then bridges, then marginal coverage and neighborhood rank.
    // The low word breaks ties deterministically in favor of smaller target IDs.
    const uint64_t priority = 8 * gain + 2 * (32 - covered) + 96 - 4 * std::min(16U, incoming);
    const auto key = (uint64_t{incoming == 0} << 60) |
                     (uint64_t{disconnected && state[p].live} << 56) | (priority << 40) |
                     (uint64_t{LOCAL - rank} << 32) | (core.Size() - t);
    offers[p].Push(key, std::min<uint32_t>(BATCH, pool.count - pool.used));
    return true;
}

}  // namespace

std::vector<uint16_t>
refine_local(const Context& ctx, const Graph& original, Graph& core) {
    std::vector<State> state(core.Size());
    std::vector<Pool> pools(core.Size());
    auto price = prepare(original, ctx, state, pools);
    std::vector<Offers> offers(core.Size());
    for (uint32_t round = 0; round < ROUNDS; ++round) {
        std::atomic<bool> active{false};
        for_vertices(ctx, [&](uint32_t t) {
            if (propose(ctx, original, core, t, state, pools, offers)) {
                active.store(true, std::memory_order_relaxed);
            }
        });
        if (!active.load()) {
            break;
        }
        // The proposal barrier ensures a single writer per source row. A successful
        // target has only one proposer, but its indegree can also lose multiple edges.
        for_vertices(ctx, [&](uint32_t p) {
            auto& pool = pools[p];
            auto row = core.Row(p);
            for (auto& slot : offers[p].keys) {
                const auto key = slot.exchange(0, std::memory_order_relaxed);
                if (key == 0) {
                    break;
                }
                const auto t = core.Size() - static_cast<uint32_t>(key);
                const auto drop = original.Row(p)[pool.slots[pool.used++]];
                const auto old = std::find(row.begin(), row.end(), drop);
                std::move(old + 1, row.end(), old);
                row.back() = t;
                state[drop].incoming.fetch_sub(1, std::memory_order_relaxed);
                state[t].incoming.fetch_add(1, std::memory_order_relaxed);
                if (state[p].live) {
                    state[t].bridged = true;
                }
            }
        });
    }
    return price;
}

}  // namespace vsag::lean128
