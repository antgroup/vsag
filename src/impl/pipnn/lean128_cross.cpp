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

#include <tsl/robin_map.h>

#include <algorithm>
#include <atomic>
#include <bitset>
#include <iterator>
#include <utility>

#include "lean128.h"

namespace vsag::lean128 {
namespace {

constexpr uint32_t LOCAL = 32;
constexpr uint32_t WIDTH = 128;
constexpr uint32_t OUTER = WIDTH - LOCAL;
constexpr uint32_t PER_PASS = 4;
constexpr uint32_t ATTEMPTS = 12;
constexpr int64_t PENALTY = 12;
constexpr uint64_t NONE = UINT64_MAX;

// Two passes each admit at most four proposals per source and one per target.
// These provisional donors affect the next pass only. Reprice all swaps against
// the unmodified local graph before committing any of them.
struct Plan {
    std::array<uint8_t, 2ULL * PER_PASS> drops{};
    std::array<uint32_t, 2ULL * PER_PASS> targets{};
    uint32_t capacity{0};
    uint32_t used{0};
    uint32_t limit{0};
};

struct Choice {
    uint16_t rank;
    uint16_t priority;
};

struct Choices {
    std::array<Choice, ATTEMPTS> options{};
    uint32_t next{0};
    uint32_t count{0};
};

bool
contains(std::span<const uint32_t> row, uint32_t id) {
    return std::find(row.begin(), row.end(), id) != row.end();
}

void
select_choices(const Context& ctx,
               const Graph& original,
               const Graph& core,
               const Reverse& reverse,
               const std::vector<Plan>& plans,
               std::vector<Choices>& choices) {
    ctx.For(core.Size(), [&](uint32_t begin, uint32_t end) {
        // Values [0,128) are local ranks. WIDTH marks an external predecessor
        // already served by a local relay, so each source is counted once.
        tsl::robin_map<uint32_t, uint32_t> rank;
        for (uint32_t t = begin; t < end; ++t) {
            const auto& near = ctx.near[t];
            rank.clear();
            for (uint32_t i = 0; i < WIDTH; ++i) {
                rank.emplace(near[i].id, i);
            }
            std::bitset<WIDTH> linked;
            std::bitset<WIDTH> seen;
            for (const auto& relay : reverse.Row(t)) {
                const auto it = rank.find(relay.from);
                if (it == rank.end() || it->second == WIDTH) {
                    continue;
                }
                const auto j = it->second;
                linked.set(j);
                seen.set(j);
                for (const auto& pred : reverse.Row(relay.from)) {
                    if (pred.from == t) {
                        continue;
                    }
                    const auto k = rank.emplace(pred.from, WIDTH).first->second;
                    if (k < WIDTH && near[j].distance < near[k].distance) {
                        seen.set(k);
                    }
                }
            }

            const auto covered = (seen >> LOCAL).count();
            const auto external = std::min<uint64_t>(OUTER, rank.size() - WIDTH);
            std::array<std::pair<uint32_t, Choice>, OUTER> candidates;
            uint32_t count = 0;
            for (uint32_t j = LOCAL; j < WIDTH; ++j) {
                const auto p = near[j].id;
                if (linked[j] || plans[p].used == plans[p].capacity) {
                    continue;
                }
                uint32_t gain = !seen[j];
                uint32_t outside = 0;
                for (const auto& pred : reverse.Row(p)) {
                    if (pred.from == t) {
                        continue;
                    }
                    const auto it = rank.find(pred.from);
                    if (it == rank.end()) {
                        ++outside;
                    } else if (const auto k = it->second;
                               k < WIDTH && !seen[k] && near[j].distance < near[k].distance) {
                        ++gain;
                    }
                }
                if (outside == 0 || contains(original.Row(p), t) || contains(core.Row(p), t)) {
                    continue;
                }
                uint32_t novel = 0;
                for (uint32_t i = 0; i < LOCAL; ++i) {
                    const auto x = ctx.near[p][i].id;
                    const auto it = rank.find(x);
                    novel += x != t && (it == rank.end() || it->second == WIDTH);
                }
                // Saturate the gain from popular relays. Ranks choose among
                // relays, while competing targets favor weak existing access.
                const auto value = 10 * std::min(gain, 12U) + 3 * std::min(outside, 16U) + novel;
                const auto quality = 4 * value + (WIDTH - j) + 16 * (!seen[j]);
                const auto priority =
                    2ULL * value + 2 * (OUTER - covered) + 2 * (OUTER - external) + (WIDTH - j);
                candidates[count++] = {quality * WIDTH + (WIDTH - j),
                                       {static_cast<uint16_t>(j), static_cast<uint16_t>(priority)}};
            }
            auto& result = choices[t];
            result.count = std::min(ATTEMPTS, count);
            std::partial_sort(candidates.begin(),
                              candidates.begin() + result.count,
                              candidates.begin() + count,
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (uint32_t i = 0; i < result.count; ++i) {
                result.options[i] = candidates[i].second;
            }
        }
    });
}

bool
match(const Context& ctx, std::vector<Plan>& plans, std::vector<Choices>& choices) {
    std::vector<std::array<uint64_t, PER_PASS>> offers(plans.size());
    for (auto& plan : plans) {
        plan.limit = std::min(plan.capacity, plan.used + PER_PASS);
    }
    // Resolve all first choices together, then let rejected targets retry.
    // Each source takes the highest priorities, breaking ties by target ID.
    for (uint32_t round = 0; round < ATTEMPTS; ++round) {
        bool offered = false;
        for (uint32_t t = 0; t < choices.size(); ++t) {
            auto& row = choices[t];
            while (row.next < row.count) {
                const auto option = row.options[row.next++];
                const auto source = ctx.near[t][option.rank].id;
                const auto& plan = plans[source];
                if (plan.used == plan.limit) {
                    continue;
                }
                uint64_t key = (static_cast<uint64_t>(option.priority) << 32) | (INVALID_ID - t);
                for (uint32_t i = 0; i < plan.limit - plan.used; ++i) {
                    auto& slot = offers[source][i];
                    if (key > slot) {
                        std::swap(key, slot);
                    }
                }
                offered = true;
                break;
            }
        }
        if (!offered) {
            return round != 0;
        }
        for (uint32_t p = 0; p < plans.size(); ++p) {
            auto& plan = plans[p];
            for (auto& key : offers[p]) {
                if (key == 0) {
                    break;
                }
                const auto t = INVALID_ID - static_cast<uint32_t>(key);
                plan.targets[plan.used++] = t;
                choices[t].count = 0;
                key = 0;
            }
        }
    }
    return true;
}

Graph
propose(const Context& ctx,
        const Graph& original,
        const Graph& core,
        std::span<const uint16_t> prior) {
    std::vector<Plan> plans(core.Size());
    ctx.For(core.Size(), [&](uint32_t begin, uint32_t end) {
        std::vector<std::pair<uint16_t, uint8_t>> donors;
        for (uint32_t p = begin; p < end; ++p) {
            donors.clear();
            for (auto i = core.offsets[p]; i < core.offsets[p + 1]; ++i) {
                if (prior[i] != LOCKED) {
                    donors.emplace_back(prior[i], static_cast<uint8_t>(i - core.offsets[p]));
                }
            }
            auto& plan = plans[p];
            plan.capacity = std::min<uint64_t>(plan.drops.size(), donors.size());
            std::partial_sort(donors.begin(), donors.begin() + plan.capacity, donors.end());
            for (uint32_t i = 0; i < plan.capacity; ++i) {
                plan.drops[i] = donors[i].second;
            }
        }
    });
    Graph provisional;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        std::vector<Choices> choices(core.Size());
        select_choices(
            ctx, original, core, Reverse(pass == 0 ? core : provisional), plans, choices);
        if (!match(ctx, plans, choices)) {
            break;
        }
        if (pass == 0) {
            provisional = core;
            for (uint32_t p = 0; p < core.Size(); ++p) {
                for (uint32_t i = 0; i < plans[p].used; ++i) {
                    provisional.Row(p)[plans[p].drops[i]] = plans[p].targets[i];
                }
            }
        }
    }
    Graph extra;
    extra.offsets.push_back(0);
    for (const auto& plan : plans) {
        extra.offsets.push_back(extra.offsets.back() + plan.used);
    }
    extra.edges.reserve(extra.offsets.back());
    for (const auto& plan : plans) {
        extra.edges.insert(
            extra.edges.end(), plan.targets.begin(), plan.targets.begin() + plan.used);
    }
    return extra;
}

// Each pair (external source, target) may have several paths via local relays.
// Keep all witnesses together so neither the heuristic nor the exact objective
// counts a source twice. Scratch space is reused across each worker's targets.
struct Path {
    uint64_t first;
    uint64_t last;
    uint64_t next;
};

struct Paths {
    tsl::robin_map<uint32_t, uint64_t> index;
    std::vector<uint64_t> heads;
    std::vector<Path> paths;

    template <typename OnExternal>
    void
    Scan(const Context& ctx, uint32_t t, const Reverse& reverse, OnExternal on_external) {
        heads.clear();
        paths.clear();
        index.clear();
        index.emplace(t, NONE);
        for (const auto& neighbor : ctx.near[t]) {
            index.emplace(neighbor.id, NONE);
        }
        for (const auto& relay : reverse.Row(t)) {
            const auto it = index.find(relay.from);
            if (it == index.end() || it->second != NONE) {
                on_external(relay.edge);
                continue;
            }
            for (const auto& pred : reverse.Row(relay.from)) {
                auto slot = index.emplace(pred.from, heads.size());
                if (slot.first->second == NONE) {
                    continue;
                }
                if (slot.second) {
                    heads.push_back(NONE);
                }
                auto& head = heads[slot.first->second];
                paths.push_back({pred.edge, relay.edge, head});
                head = paths.size() - 1;
            }
        }
    }

    template <typename Fn>
    void
    Each(uint64_t head, Fn fn) const {
        for (auto i = head; i != NONE; i = paths[i].next) {
            fn(paths[i]);
        }
    }
};

struct Scores {
    explicit Scores(uint64_t base, uint64_t proposed) : locked(base), values(base + proposed) {
    }
    std::vector<std::atomic<bool>> locked;
    std::vector<std::atomic<int64_t>> values;
};

void
score(const Context& ctx, const Reverse& reverse, std::span<const uint16_t> prior, Scores& scores) {
    const auto base = prior.size();
    auto rank = [&](uint64_t edge) { return std::pair{prior[edge], NONE - edge}; };
    auto strength = [&](const Path& path) { return std::min(rank(path.first), rank(path.last)); };
    ctx.For(ctx.near.size(), [&](uint32_t begin, uint32_t end) {
        Paths routes;
        for (uint32_t t = begin; t < end; ++t) {
            // Reserve one existing direct entrance and both legs of one
            // complete two-hop entrance, preferring edges expensive to remove.
            uint64_t direct = NONE;
            routes.Scan(ctx, t, reverse, [&](uint64_t edge) {
                if (edge < base && (direct == NONE || rank(edge) > rank(direct))) {
                    direct = edge;
                }
            });
            if (direct != NONE) {
                scores.locked[direct].store(true, std::memory_order_relaxed);
            }
            int64_t external = 0;
            const Path* anchor = nullptr;
            for (const auto head : routes.heads) {
                bool exists = false;
                routes.Each(head, [&](const Path& path) {
                    if (path.first < base && path.last < base) {
                        exists = true;
                        if (anchor == nullptr || strength(path) > strength(*anchor)) {
                            anchor = &path;
                        }
                    }
                });
                external += exists;
            }
            if (anchor != nullptr) {
                scores.locked[anchor->first].store(true, std::memory_order_relaxed);
                scores.locked[anchor->last].store(true, std::memory_order_relaxed);
            }
            // Charge both legs of a unique old path. Share new coverage among
            // single-edge additions. The exact sweep also counts joint additions.
            const int64_t weight = 256 + 8192 / (external + 16);
            for (const auto head : routes.heads) {
                const Path* witness = nullptr;
                uint32_t old = 0;
                int64_t single = 0;
                routes.Each(head, [&](const Path& path) {
                    if (path.first < base && path.last < base) {
                        ++old;
                        witness = &path;
                    } else if (path.first < base || path.last < base) {
                        ++single;
                    }
                });
                if (old == 1) {
                    scores.values[witness->first].fetch_sub(weight, std::memory_order_relaxed);
                    scores.values[witness->last].fetch_sub(weight, std::memory_order_relaxed);
                } else if (old == 0 && single != 0) {
                    routes.Each(head, [&](const Path& path) {
                        if ((path.first < base) != (path.last < base)) {
                            scores.values[std::max(path.first, path.last)].fetch_add(
                                weight / single, std::memory_order_relaxed);
                        }
                    });
                }
            }
        }
    });
}

struct Swap {
    int64_t value;
    uint64_t add;
    uint64_t drop;
};

// Number same-row swaps in descending estimated gain. Old edges live until
// their swap, new edges from their swap onward. The order is only a heuristic.
struct Order {
    std::vector<uint64_t> step;
    uint64_t stop;
};

Order
schedule(const Context& ctx,
         const Graph& core,
         const Graph& extra,
         const Reverse& reverse,
         std::span<const uint16_t> prior,
         std::span<const uint32_t> parent) {
    const auto base = core.edges.size();
    Scores scores(base, extra.edges.size());
    score(ctx, reverse, prior, scores);
    // For vertices outside the BFS tree preserve an original incoming edge.
    for (uint32_t t = 0; t < core.Size(); ++t) {
        if (parent[t] == INVALID_ID) {
            for (const auto& arc : reverse.Row(t)) {
                if (arc.edge < base) {
                    scores.locked[arc.edge].store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }
    }
    std::vector<Swap> swaps;
    swaps.reserve(extra.edges.size());
    using Ranked = std::pair<int64_t, uint64_t>;
    std::vector<Ranked> donors;
    std::vector<Ranked> additions;
    for (uint32_t p = 0; p < core.Size(); ++p) {
        if (extra.Row(p).empty()) {
            continue;
        }
        donors.clear();
        additions.clear();
        for (auto i = core.offsets[p]; i < core.offsets[p + 1]; ++i) {
            if (prior[i] != LOCKED && !scores.locked[i].load(std::memory_order_relaxed)) {
                const auto damage = -scores.values[i].load(std::memory_order_relaxed);
                donors.emplace_back(damage + prior[i] - 32000, i);
            }
        }
        for (auto i = extra.offsets[p] + base; i < extra.offsets[p + 1] + base; ++i) {
            additions.emplace_back(-scores.values[i].load(std::memory_order_relaxed), i);
        }
        const auto count = std::min(donors.size(), additions.size());
        std::partial_sort(
            donors.begin(), std::next(donors.begin(), static_cast<int64_t>(count)), donors.end());
        std::sort(additions.begin(), additions.end());
        for (uint64_t i = 0; i < count; ++i) {
            swaps.push_back(
                {-additions[i].first - donors[i].first, additions[i].second, donors[i].second});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) {
        return a.value != b.value ? a.value > b.value : a.add < b.add;
    });
    std::vector<uint64_t> step(base + extra.edges.size(), swaps.size() + 1);
    for (uint64_t i = 0; i < swaps.size(); ++i) {
        step[swaps[i].add] = i + 1;
        step[swaps[i].drop] = i + 1;
    }
    return {std::move(step), swaps.size() + 1};
}

// Intersect the two legs' half-open lifetimes and union intervals for the
// same pair. A difference array gives the exact net change at every prefix.
uint64_t
best_prefix(const Context& ctx, const Reverse& reverse, uint64_t base, const Order& order) {
    const auto stop = order.stop;
    const auto& step = order.step;
    std::vector<std::atomic<int64_t>> changes(stop);
    ctx.For(ctx.near.size(), [&](uint32_t begin, uint32_t end) {
        Paths routes;
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        auto change = [&](uint64_t i, int64_t amount) {
            if (i > 0 && i < stop) {
                changes[i].fetch_add(amount, std::memory_order_relaxed);
            }
        };
        for (uint32_t t = begin; t < end; ++t) {
            routes.Scan(ctx, t, reverse, [](uint64_t) {});
            for (const auto head : routes.heads) {
                spans.clear();
                routes.Each(head, [&](const Path& path) {
                    uint64_t lo = 0;
                    uint64_t hi = stop;
                    for (const auto edge : {path.first, path.last}) {
                        if (edge < base) {
                            hi = std::min(hi, step[edge]);
                        } else {
                            lo = std::max(lo, step[edge]);
                        }
                    }
                    if (lo < hi) {
                        spans.emplace_back(lo, hi);
                    }
                });
                std::sort(spans.begin(), spans.end());
                uint64_t until = 0;
                for (const auto& span : spans) {
                    if (span.first > until) {
                        change(until, -1);
                        change(span.first, 1);
                    }
                    until = std::max(until, span.second);
                }
                change(until, -1);
            }
        }
    });
    int64_t net = 0;
    int64_t best = 0;
    uint64_t chosen = 0;
    for (uint64_t i = 1; i < stop; ++i) {
        net += changes[i].load(std::memory_order_relaxed) - PENALTY;
        if (net > best) {
            best = net;
            chosen = i;
        }
    }
    return chosen;
}
}  // namespace

void
refine_cross(const Context& ctx,
             const Graph& original,
             std::span<const uint16_t> costs,
             Graph& core) {
    const auto parent = parents(core, ctx.entry);
    std::vector<uint16_t> prior(core.edges.size(), LOCKED);
    ctx.For(core.Size(), [&](uint32_t begin, uint32_t end) {
        for (uint32_t p = begin; p < end; ++p) {
            const auto row = original.Row(p);
            for (auto i = core.offsets[p]; i < core.offsets[p + 1]; ++i) {
                const auto t = core.edges[i];
                const auto it = std::find(row.begin(), row.end(), t);
                if (it != row.end() && parent[t] != p) {
                    prior[i] = costs[original.offsets[p] + (it - row.begin())];
                }
            }
        }
    });
    const auto extra = propose(ctx, original, core, prior);
    if (extra.edges.empty()) {
        return;
    }
    const auto base = core.edges.size();
    const Reverse reverse(core, extra);
    const auto order = schedule(ctx, core, extra, reverse, prior, parent);
    const auto chosen = best_prefix(ctx, reverse, base, order);
    const auto& step = order.step;
    for (uint32_t p = 0; p < core.Size(); ++p) {
        auto out = core.offsets[p];
        for (auto i = out; i < core.offsets[p + 1]; ++i) {
            if (step[i] > chosen) {
                core.edges[out++] = core.edges[i];
            }
        }
        for (auto i = extra.offsets[p]; i < extra.offsets[p + 1]; ++i) {
            if (step[base + i] <= chosen) {
                core.edges[out++] = extra.edges[i];
            }
        }
    }
}
}  // namespace vsag::lean128
