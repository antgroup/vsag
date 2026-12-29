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
#include <numeric>
#include <stdexcept>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "unittest.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

const PiPNNInReachBuilder::ParallelFor serial = [](uint64_t n, uint64_t, const auto& task) {
    task(0, n);
};

void
check_graph(const Vector<uint32_t>& edges, uint32_t count, uint32_t degree, uint32_t entry) {
    REQUIRE(edges.size() == static_cast<uint64_t>(count) * degree);
    std::vector<uint32_t> queue{entry};
    std::vector<bool> live(count);
    live[entry] = true;
    for (uint32_t i = 0; i < queue.size(); ++i) {
        const auto row = std::span(edges).subspan(queue[i] * degree, degree);
        for (const auto id : row) {
            REQUIRE(id < count);
            REQUIRE(id != queue[i]);
            REQUIRE(std::count(row.begin(), row.end(), id) == 1);
            if (!live[id]) {
                live[id] = true;
                queue.push_back(id);
            }
        }
    }
    REQUIRE(queue.size() == count);
}

TEST_CASE("PiPNN InReach validates the entry and handles complete batches", "[ut][pipnn_inreach]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    REQUIRE_THROWS_AS(PiPNNInReachBuilder(10, 0, 0, allocator.get(), serial, {}), VsagException);
    REQUIRE_THROWS_AS(PiPNNInReachBuilder(10, 65, 0, allocator.get(), serial, {}), VsagException);
    REQUIRE_THROWS_AS(PiPNNInReachBuilder(10, 5, 10, allocator.get(), serial, {}), VsagException);
    for (const uint32_t n : {0, 1, 2, 33}) {
        const PiPNNInReachBuilder builder(n, 32, 0, allocator.get(), serial, {});
        uint32_t calls = 0;
        const auto edges = builder.Build({}, [&] { ++calls; });
        REQUIRE(calls == 1);
        if (n == 0) {
            REQUIRE(edges.empty());
        } else {
            check_graph(edges, n, n - 1, 0);
        }
    }
}

TEST_CASE("PiPNN InReach expands distinct candidates once and bridges isolated groups",
          "[ut][pipnn_inreach]") {
    constexpr uint32_t count = 390;
    constexpr uint32_t entry = 285;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<std::vector<uint32_t>> seeds(count);
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t i = 1; i <= 64; ++i) {
            seeds[t].push_back((t / 130) * 130 + (t + i) % 130);
        }
    }
    bool released = false;
    std::vector<uint8_t> evaluated(count * count);
    const auto distance = [&](uint32_t t, uint32_t id) {
        if (!released || t == id || evaluated[t * count + id]++ != 0) {
            throw std::logic_error("invalid seed lifetime or redundant scoring");
        }
        return static_cast<float>(id / 130 != t / 130);
    };
    const auto rows = [&](uint32_t t) { return std::span<const uint32_t>(seeds.at(t)); };
    const auto release = [&] { released = true; };
    PiPNNInReachBuilder builder(count, 32, entry, allocator.get(), serial, distance);
    const auto edges = builder.Build(rows, release);
    REQUIRE(std::accumulate(evaluated.begin(), evaluated.end(), 0U) == count * 128);
    check_graph(edges, count, 32, entry);
    // Reverse scheduling exercises order-independent competition for a full source.
    const auto reverse = [](uint64_t n, uint64_t, const auto& task) {
        for (auto i = n; i > 0; --i) {
            task(i - 1, i);
        }
    };
    std::fill(evaluated.begin(), evaluated.end(), 0);
    released = false;
    REQUIRE(PiPNNInReachBuilder(count, 32, entry, allocator.get(), reverse, distance)
                .Build(rows, release) == edges);
}

TEST_CASE("PiPNN InReach handles empty, oversized and overlapping seed rows",
          "[ut][pipnn_inreach]") {
    constexpr uint32_t count = 260;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    std::vector<std::vector<uint32_t>> seeds(count);
    for (uint32_t t = 1; t < count; ++t) {
        const auto length = t % 2 == 0 ? 161U : 64U;
        for (uint32_t i = 1; i <= length; ++i) {
            seeds[t].push_back((t + i * 29) % count);
        }
    }
    const auto rows = [&](uint32_t t) { return std::span<const uint32_t>(seeds[t]); };
    const auto distance = [](uint32_t x, uint32_t y) {
        const auto delta = static_cast<float>(x) - static_cast<float>(y);
        return delta * delta;
    };
    for (const uint32_t degree : {1, 8, 64}) {
        PiPNNInReachBuilder builder(count, degree, 173, allocator.get(), serial, distance);
        check_graph(builder.Build(rows, [] {}), count, degree, 173);
    }
}

// Exhaustively enumerate paths and score every relay with a vector of bits.
// This reference shares no rank index, pruning shortcuts or mask code with the builder.
TEST_CASE("PiPNN InReach matches exhaustive strict two-hop coverage", "[ut][pipnn_inreach]") {
    constexpr uint32_t count = 97;
    constexpr uint32_t degree = 16;
    constexpr uint32_t prefix = 12;
    constexpr uint32_t slots = degree - prefix - 1;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const auto distance = [](uint32_t a, uint32_t b) {
        uint32_t d = 0;
        for (auto factor : {7, 11, 19, 31, 53, 59, 83}) {
            const int delta = static_cast<int>(a * factor % 37) - static_cast<int>(b * factor % 37);
            d += delta * delta;
        }
        return static_cast<float>(d);
    };
    PiPNNInReachBuilder builder(count, degree, 85, allocator.get(), serial, distance);
    const auto graph = builder.Build({}, [] {});
    check_graph(graph, count, degree, 85);
    std::vector<std::vector<uint32_t>> neighbors(count);
    std::vector<std::vector<bool>> direct(count, std::vector<bool>(count));
    for (uint32_t x = 0; x < count; ++x) {
        auto& row = neighbors[x];
        for (uint32_t id = 0; id < count; ++id) {
            if (id != x) {
                row.push_back(id);
            }
        }
        std::sort(row.begin(), row.end(), [&](auto a, auto b) {
            return std::pair{distance(x, a), a} < std::pair{distance(x, b), b};
        });
        std::vector<uint32_t> selected;
        std::vector<uint32_t> deferred;
        for (const auto id : row) {
            const auto blocked = std::any_of(selected.begin(), selected.end(), [&](uint32_t p) {
                return distance(p, id) < distance(x, id);
            });
            (blocked ? deferred : selected).push_back(id);
        }
        selected.insert(selected.end(), deferred.begin(), deferred.end());
        for (uint32_t i = 0; i < prefix; ++i) {
            REQUIRE(graph[x * degree + i] == selected[i]);
            direct[x][selected[i]] = true;
        }
    }
    using Gain = std::vector<uint8_t>;
    using Offer = std::pair<Gain, uint32_t>;
    std::vector<std::vector<Offer>> offers(count);
    for (uint32_t t = 0; t < count; ++t) {
        std::vector<Gain> clients(count, Gain(count - 1));
        const auto& row = neighbors[t];
        Gain covered(count - 1);
        for (uint32_t i = 0; i < row.size(); ++i) {
            const auto x = row[i];
            for (const auto p : row) {
                if (x == p || (direct[x][p] && distance(p, t) < distance(x, t))) {
                    clients[p][i] = 1;
                    if (direct[p][t]) {
                        covered[i] = 1;
                    }
                }
            }
        }
        for (uint32_t k = 0; k < slots; ++k) {
            Gain best(count - 1);
            uint32_t winner = count;
            for (const auto p : row) {
                auto gain = clients[p];
                for (uint32_t i = 0; i < gain.size(); ++i) {
                    gain[i] &= 1 - covered[i];
                }
                if (gain > best) {
                    winner = p;
                    best = gain;
                }
            }
            if (winner == count) {
                break;
            }
            offers[winner].emplace_back(best, t);
            for (uint32_t i = 0; i < best.size(); ++i) {
                covered[i] |= best[i];
            }
        }
    }
    uint32_t contested = 0;
    for (uint32_t x = 0; x < count; ++x) {
        auto& choices = offers[x];
        std::sort(choices.begin(), choices.end(), [](const Offer& a, const Offer& b) {
            return a.first == b.first ? a.second < b.second : a.first > b.first;
        });
        contested += choices.size() > slots;
        for (uint32_t i = 0; i < std::min<uint64_t>(choices.size(), slots); ++i) {
            REQUIRE(graph[x * degree + prefix + i] == choices[i].second);
        }
    }
    REQUIRE(contested > 0);
}
}  // namespace
}  // namespace vsag
