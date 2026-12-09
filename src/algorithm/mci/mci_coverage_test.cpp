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

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "mci_clique_activation.h"
#include "mci_runner.h"
#include "unittest.h"

namespace {

struct CoverageEdge {
    uint32_t u{0};
    uint32_t v{0};
};

void
fill_atomics(std::vector<std::atomic<int>>& counts, int value) {
    for (auto& count : counts) {
        count.store(value, std::memory_order_relaxed);
    }
}

std::vector<std::vector<bool>>
build_adj_matrix(uint32_t n, const std::vector<CoverageEdge>& edges) {
    std::vector<std::vector<bool>> adj(n, std::vector<bool>(n, false));
    for (const auto& edge : edges) {
        if (edge.u < n and edge.v < n and edge.u != edge.v) {
            adj[edge.u][edge.v] = true;
            adj[edge.v][edge.u] = true;
        }
    }
    return adj;
}

void
verify_unconstrained_cliques(uint32_t n,
                             const std::vector<CoverageEdge>& edges,
                             const std::vector<std::vector<uint32_t>>& cliques,
                             uint32_t count,
                             uint32_t threshold) {
    const auto adj = build_adj_matrix(n, edges);
    std::set<std::vector<uint32_t>> seen;
    for (uint32_t cid = 0; cid < count; ++cid) {
        auto clique = cliques[cid];
        REQUIRE(clique.size() >= threshold);
        std::sort(clique.begin(), clique.end());
        REQUIRE(std::unique(clique.begin(), clique.end()) == clique.end());
        for (uint64_t i = 0; i < clique.size(); ++i) {
            REQUIRE(clique[i] < n);
            for (uint64_t j = i + 1; j < clique.size(); ++j) {
                REQUIRE(adj[clique[i]][clique[j]]);
            }
        }
        // Maximality check: no external vertex connects to every vertex in the clique.
        for (uint32_t w = 0; w < n; ++w) {
            if (std::binary_search(clique.begin(), clique.end(), w)) {
                continue;
            }
            bool extends = true;
            for (uint32_t u : clique) {
                if (not adj[w][u]) {
                    extends = false;
                    break;
                }
            }
            REQUIRE_FALSE(extends);
        }
        REQUIRE(seen.insert(clique).second);
    }
}

void
verify_must_cliques(uint32_t n,
                    const std::vector<std::vector<uint32_t>>& cliques,
                    uint32_t count,
                    uint32_t threshold) {
    for (uint32_t cid = 0; cid < count; ++cid) {
        auto clique = cliques[cid];
        REQUIRE(clique.size() >= threshold);
        std::sort(clique.begin(), clique.end());
        REQUIRE(std::unique(clique.begin(), clique.end()) == clique.end());
        for (uint32_t u : clique) {
            REQUIRE(u < n);
        }
    }
}

std::vector<CoverageEdge>
make_complete_graph(uint32_t offset, uint32_t count) {
    std::vector<CoverageEdge> edges;
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = i + 1; j < count; ++j) {
            edges.push_back({offset + i, offset + j});
        }
    }
    return edges;
}

std::vector<CoverageEdge>
make_cocktail_party_graph(uint32_t pairs) {
    const uint32_t n = pairs * 2;
    std::vector<CoverageEdge> edges;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            if (i / 2 == j / 2) {
                continue;
            }
            edges.push_back({i, j});
        }
    }
    return edges;
}

std::vector<CoverageEdge>
make_er_graph(uint32_t n, double density, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::vector<CoverageEdge> edges;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            if (dist(rng) < density) {
                edges.push_back({i, j});
            }
        }
    }
    return edges;
}

}  // namespace

TEST_CASE("MCE unconstrained and must-contain runners handle empty, small, and core-peeled graphs",
          "[ut][mci][mce]") {
    vsag::mci::ccrmce_runner<CoverageEdge, uint32_t> runner;
    runner.reserve(32);
    runner.mce_.set_output_file();

    std::vector<std::vector<uint32_t>> cliques;
    std::vector<CoverageEdge> empty_edges;
    std::vector<std::atomic<int>> counts(32);
    fill_atomics(counts, 0);

    REQUIRE(runner.run(empty_edges, cliques, 3) == 0);
    REQUIRE(runner.run(empty_edges, cliques, 3, counts) == 0);
    REQUIRE(runner.run(empty_edges, cliques, 3, counts, 8) == 0);

    SECTION("below-threshold edges and empty clique buffer auto-resize") {
        std::vector<CoverageEdge> single_edge{{0, 1}};
        REQUIRE(runner.run(single_edge, cliques, 3) == 0);
        REQUIRE(runner.run(single_edge, cliques, 3, counts) == 0);

        cliques.clear();
        const auto saved = runner.run(single_edge, cliques, 2);
        REQUIRE(saved == 1);
        verify_unconstrained_cliques(2, single_edge, cliques, saved, 2);
    }

    SECTION("disconnected components with non-contiguous raw IDs and duplicate edges") {
        std::vector<CoverageEdge> edges;
        auto k4 = make_complete_graph(0, 4);
        auto k3 = make_complete_graph(10, 3);
        edges.insert(edges.end(), k4.begin(), k4.end());
        edges.insert(edges.end(), k3.begin(), k3.end());
        edges.push_back({20, 21});
        // Add reversed and duplicate edges to exercise deduplication in re_id_and_build_csr_graph.
        edges.push_back({3, 0});
        edges.push_back({12, 10});
        edges.push_back({21, 20});

        cliques.clear();
        REQUIRE(runner.run(edges, cliques, 4) == 1);
        verify_unconstrained_cliques(22, edges, cliques, 1, 4);

        cliques.clear();
        REQUIRE(runner.run(edges, cliques, 3) == 2);
        verify_unconstrained_cliques(22, edges, cliques, 2, 3);

        cliques.clear();
        REQUIRE(runner.run(edges, cliques, 2) == 3);
        verify_unconstrained_cliques(22, edges, cliques, 3, 2);

        cliques.clear();
        fill_atomics(counts, 0);
        const auto must_saved = runner.run(edges, cliques, 3, counts);
        REQUIRE(must_saved == 2);
        verify_must_cliques(22, cliques, must_saved, 3);
    }

    SECTION("core peeling leaves new_size == 0 on bipartite K3,3 and cascading peel graph") {
        // K_{3,3}: every vertex has degree 3, so core-ordered roots pass out-degree check for
        // threshold=3, yet their out-neighborhood has zero edges -> new_size == 0.
        std::vector<CoverageEdge> k33;
        for (uint32_t i = 0; i < 3; ++i) {
            for (uint32_t j = 3; j < 6; ++j) {
                k33.push_back({i, j});
            }
        }
        cliques.clear();
        REQUIRE(runner.run(k33, cliques, 3) == 0);
        fill_atomics(counts, 0);
        REQUIRE(runner.run(k33, cliques, 3, counts) == 0);

        // Cascading core peel: vertex 0 connects to {1,2,3} where {1,2,3} induces path 1-2-3.
        // Vertices {1..5} form K5 minus edge (1,3), so 0 is peeled first in core order with
        // out-neighbors {1,2,3}. At threshold=4, peeling 1 and 3 cascades to peel 2 -> new_size=0.
        std::vector<CoverageEdge> cascade{{0, 1}, {0, 2}, {0, 3}};
        for (uint32_t i = 1; i <= 5; ++i) {
            for (uint32_t j = i + 1; j <= 5; ++j) {
                if (i == 1 and j == 3) {
                    continue;
                }
                cascade.push_back({i, j});
            }
        }
        cliques.clear();
        const auto unconstrained_saved = runner.run(cascade, cliques, 4);
        REQUIRE(unconstrained_saved == 2);
        verify_unconstrained_cliques(6, cascade, cliques, unconstrained_saved, 4);

        cliques.clear();
        fill_atomics(counts, 0);
        const auto must_saved = runner.run(cascade, cliques, 4, counts);
        REQUIRE(must_saved == 2);
        verify_must_cliques(6, cliques, must_saved, 4);
    }
}

TEST_CASE("MCE crafted topologies exercise EP==1, promotions, X shortcut, and deep branching",
          "[ut][mci][mce]") {
    vsag::mci::ccrmce_runner<CoverageEdge, uint32_t> runner;
    std::vector<std::vector<uint32_t>> cliques;

    SECTION("EP == 1 fast path on K5 minus an edge") {
        std::vector<CoverageEdge> edges;
        for (uint32_t i = 0; i < 5; ++i) {
            for (uint32_t j = i + 1; j < 5; ++j) {
                if (i == 3 and j == 4) {
                    continue;
                }
                edges.push_back({i, j});
            }
        }
        cliques.clear();
        const auto saved = runner.run(edges, cliques, 4);
        REQUIRE(saved == 2);
        verify_unconstrained_cliques(5, edges, cliques, saved, 4);

        std::vector<std::atomic<int>> counts(5);
        fill_atomics(counts, 0);
        cliques.clear();
        const auto must_saved = runner.run(edges, cliques, 4, counts);
        REQUIRE(must_saved >= 1);
        verify_must_cliques(5, cliques, must_saved, 4);
    }

    SECTION("C-promotion and P-promotion with non-empty X") {
        // Root 1 has out-neighbors C={2,3,4} (triangle) and P={5,6} (non-adjacent).
        // Vertex 2 connects to both 5 and 6 (ed[2] == EP -> C-promotion).
        // Vertex 0 is earlier in core order (in X for root 1), connected to 1,2,3,5.
        // Backing K6 on {7..12} connected to {2..6} keeps {2..6} after root 1 in core order.
        std::vector<CoverageEdge> edges{{0, 1},
                                        {0, 2},
                                        {0, 3},
                                        {0, 5},
                                        {1, 2},
                                        {1, 3},
                                        {1, 4},
                                        {1, 5},
                                        {1, 6},
                                        {2, 3},
                                        {2, 4},
                                        {3, 4},
                                        {2, 5},
                                        {2, 6},
                                        {3, 5},
                                        {4, 6}};
        auto backing = make_complete_graph(7, 6);
        edges.insert(edges.end(), backing.begin(), backing.end());
        for (uint32_t v = 2; v <= 6; ++v) {
            for (uint32_t b = 7; b <= 12; ++b) {
                edges.push_back({v, b});
            }
        }

        cliques.clear();
        const auto saved = runner.run(edges, cliques, 3);
        REQUIRE(saved > 0);
        verify_unconstrained_cliques(13, edges, cliques, saved, 3);

        std::vector<std::atomic<int>> counts(13);
        fill_atomics(counts, 0);
        cliques.clear();
        const auto must_saved = runner.run(edges, cliques, 3, counts);
        REQUIRE(must_saved > 0);
        verify_must_cliques(13, cliques, must_saved, 3);
    }

    SECTION("X one-non-neighbor shortcut and P-promotion on K7 minus two edges") {
        // Vertex 0 (deg 4) precedes root 1 (deg 5) in core order.
        // For root 1: out-neighbors {2,3,4,5} split into C={2,3} and P={4,5} with edges
        // (2,3), (2,4), (3,5). Vertex 0 in X connects to all of C ({2,3}) and all-but-one
        // of P ({4}), hitting ed[v] == EP - 1 && nei_in_c == EC.
        std::vector<CoverageEdge> edges{
            {0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {2, 3}, {2, 4}, {3, 5}};
        auto backing = make_complete_graph(6, 6);
        edges.insert(edges.end(), backing.begin(), backing.end());
        for (uint32_t v = 2; v <= 5; ++v) {
            for (uint32_t b = 6; b <= 11; ++b) {
                edges.push_back({v, b});
            }
        }

        cliques.clear();
        const auto saved = runner.run(edges, cliques, 3);
        REQUIRE(saved > 0);
        verify_unconstrained_cliques(12, edges, cliques, saved, 3);

        std::vector<std::atomic<int>> counts(12);
        fill_atomics(counts, 0);
        cliques.clear();
        const auto must_saved = runner.run(edges, cliques, 3, counts);
        REQUIRE(must_saved > 0);
        verify_must_cliques(12, cliques, must_saved, 3);

        // K7 minus a 2-edge path {(0,1), (1,2)}: exercises P-promotion after pivoting.
        std::vector<CoverageEdge> k7_minus_path;
        for (uint32_t i = 0; i < 7; ++i) {
            for (uint32_t j = i + 1; j < 7; ++j) {
                if ((i == 0 and j == 1) or (i == 1 and j == 2)) {
                    continue;
                }
                k7_minus_path.push_back({i, j});
            }
        }
        cliques.clear();
        const auto k7_saved = runner.run(k7_minus_path, cliques, 4);
        REQUIRE(k7_saved == 2);
        verify_unconstrained_cliques(7, k7_minus_path, cliques, k7_saved, 4);
    }

    SECTION("cocktail-party graphs drive C-branching, X removal, and deep recursion") {
        // K_{2,2,2,2} (8 vertices) has 2^4 = 16 maximal cliques of size 4.
        auto cp4 = make_cocktail_party_graph(4);
        cliques.clear();
        const auto cp4_saved = runner.run(cp4, cliques, 4);
        REQUIRE(cp4_saved == 16);
        verify_unconstrained_cliques(8, cp4, cliques, cp4_saved, 4);

        // K_{2,2,2,2,2} (10 vertices) has 2^5 = 32 maximal cliques of size 5.
        auto cp5 = make_cocktail_party_graph(5);
        cliques.clear();
        const auto cp5_saved = runner.run(cp5, cliques, 5);
        REQUIRE(cp5_saved == 32);
        verify_unconstrained_cliques(10, cp5, cliques, cp5_saved, 5);

        std::vector<std::atomic<int>> counts(10);
        fill_atomics(counts, 0);
        cliques.clear();
        const auto cp5_must = runner.run(cp5, cliques, 5, counts);
        REQUIRE(cp5_must > 0);
        verify_must_cliques(10, cliques, cp5_must, 5);
    }
}

TEST_CASE("MCE seeded random graphs cover unconstrained and must-contain recursion branches",
          "[ut][mci][mce]") {
    vsag::mci::ccrmce_runner<CoverageEdge, uint32_t> runner;
    std::vector<std::vector<uint32_t>> cliques;

    const std::vector<uint32_t> sizes{14, 16, 18};
    const std::vector<double> densities{0.55, 0.70, 0.85};
    const std::vector<uint32_t> thresholds{2, 3, 4};

    uint32_t seed = 202601;
    for (uint32_t n : sizes) {
        for (double density : densities) {
            auto edges = make_er_graph(n, density, seed++);
            REQUIRE_FALSE(edges.empty());
            for (uint32_t threshold : thresholds) {
                cliques.clear();
                const auto unconstrained_saved = runner.run(edges, cliques, threshold);
                verify_unconstrained_cliques(n, edges, cliques, unconstrained_saved, threshold);

                std::vector<std::atomic<int>> all_must(n);
                fill_atomics(all_must, 0);
                cliques.clear();
                const auto must_all_saved = runner.run(edges, cliques, threshold, all_must);
                REQUIRE(runner.last_stats.roots_seen > 0);
                REQUIRE(runner.last_stats.saved_cliques == must_all_saved);
                verify_must_cliques(n, cliques, must_all_saved, threshold);

                // Partial coverage: half of the vertices already covered, with quota cap.
                std::vector<std::atomic<int>> half_must(n);
                for (uint32_t i = 0; i < n; ++i) {
                    half_must[i].store(static_cast<int>(i % 2), std::memory_order_relaxed);
                }
                cliques.clear();
                const auto capped_saved = runner.run(edges, cliques, threshold, half_must, 4);
                REQUIRE(capped_saved <= 4);
                verify_must_cliques(n, cliques, capped_saved, threshold);
            }
        }
    }

    // Exercise direct mce(graph_mce&&, cliques*) constructor as well.
    vsag::mci::graph_mce direct_graph;
    direct_graph.n = 4;
    direct_graph.edges = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    direct_graph.m = static_cast<uint32_t>(direct_graph.edges.size());
    direct_graph.build_csr();
    direct_graph.change_to_core_order();
    std::vector<std::vector<uint32_t>> direct_cliques;
    vsag::mci::mce direct_mce(std::move(direct_graph), &direct_cliques);
    direct_mce.threshold = 4;
    direct_mce.set_output_file();
    REQUIRE(direct_mce.run() == 1);
    REQUIRE(direct_mce.max_clique_cnt_save == 1);
    REQUIRE(direct_cliques[0].size() == 4);
}

TEST_CASE("MCE must-contain stopping paths and MceStats aggregation", "[ut][mci][mce]") {
    vsag::mci::ccrmce_runner<CoverageEdge, uint32_t> runner;
    std::vector<std::vector<uint32_t>> cliques;

    SECTION("quota_stop triggers when max_saved_cliques is reached") {
        auto cp4 = make_cocktail_party_graph(4);
        std::vector<std::atomic<int>> counts(8);
        fill_atomics(counts, 0);
        const auto saved = runner.run(cp4, cliques, 4, counts, 1);
        REQUIRE(saved == 1);
        REQUIRE(runner.last_stats.saved_cliques == 1);
        REQUIRE(runner.last_stats.quota_stop >= 1);
    }

    SECTION("remaining_must_stop, roots_skipped_no_must, and prune_no_must") {
        // Two disconnected cliques with different coreness: K4 {0..3} (core 3, all covered)
        // is processed before K5 {4..8} (core 4, node 8 uncovered), triggering both
        // roots_skipped_no_must and remaining_must_stop.
        auto edges = make_complete_graph(0, 4);
        auto second = make_complete_graph(4, 5);
        edges.insert(edges.end(), second.begin(), second.end());

        std::vector<std::atomic<int>> counts(9);
        fill_atomics(counts, 1);
        counts[8].store(0, std::memory_order_relaxed);
        const auto saved = runner.run(edges, cliques, 4, counts, 16);
        REQUIRE(saved == 1);
        REQUIRE(runner.last_stats.remaining_must_stop == 1);
        REQUIRE(runner.last_stats.roots_skipped_no_must >= 1);

        // Zero uncovered nodes stops immediately before visiting any root.
        fill_atomics(counts, 1);
        REQUIRE(runner.run(edges, cliques, 4, counts, 16) == 0);
        REQUIRE(runner.last_stats.roots_seen == 0);

        // Two uncovered nodes on cocktail-party K_{2,2,2,2} trigger prune_no_must inside BK.
        auto cp4 = make_cocktail_party_graph(4);
        fill_atomics(counts, 1);
        counts[0].store(0, std::memory_order_relaxed);
        counts[1].store(0, std::memory_order_relaxed);
        const auto cp4_saved = runner.run(cp4, cliques, 4, counts, 64);
        REQUIRE(cp4_saved >= 2);
        REQUIRE(runner.last_stats.prune_no_must >= 1);
        REQUIRE(runner.last_stats.remaining_must_stop == 1);
    }

    SECTION("roots_skipped_by_degree and prune_size_bound") {
        // K4 on {0..3} with pendant path 3-4-5; threshold=4 skips low-degree roots 4 and 5.
        auto edges = make_complete_graph(0, 4);
        edges.push_back({3, 4});
        edges.push_back({4, 5});
        std::vector<std::atomic<int>> counts(6);
        fill_atomics(counts, 0);
        const auto saved = runner.run(edges, cliques, 4, counts, 16);
        REQUIRE(saved == 1);
        REQUIRE(runner.last_stats.roots_skipped_by_degree >= 2);

        // Threshold=5 on cocktail-party K_{2,2,2,2} (max clique 4) hits prune_size_bound.
        auto cp4 = make_cocktail_party_graph(4);
        std::vector<std::atomic<int>> cp_counts(8);
        fill_atomics(cp_counts, 0);
        REQUIRE(runner.run(cp4, cliques, 5, cp_counts, 16) == 0);
        REQUIRE(runner.last_stats.prune_size_bound >= 1);
    }

    SECTION("MceStats::add sums all counters and reset zeroes them") {
        vsag::mci::MceStats lhs;
        lhs.roots_seen = 1;
        lhs.roots_skipped_by_degree = 2;
        lhs.roots_skipped_no_must = 3;
        lhs.recursion_calls = 4;
        lhs.prune_size_bound = 5;
        lhs.prune_no_must = 6;
        lhs.saved_cliques = 7;
        lhs.quota_stop = 8;
        lhs.remaining_must_stop = 9;

        vsag::mci::MceStats rhs;
        rhs.roots_seen = 10;
        rhs.roots_skipped_by_degree = 20;
        rhs.roots_skipped_no_must = 30;
        rhs.recursion_calls = 40;
        rhs.prune_size_bound = 50;
        rhs.prune_no_must = 60;
        rhs.saved_cliques = 70;
        rhs.quota_stop = 80;
        rhs.remaining_must_stop = 90;

        lhs.add(rhs);
        REQUIRE(lhs.roots_seen == 11);
        REQUIRE(lhs.roots_skipped_by_degree == 22);
        REQUIRE(lhs.roots_skipped_no_must == 33);
        REQUIRE(lhs.recursion_calls == 44);
        REQUIRE(lhs.prune_size_bound == 55);
        REQUIRE(lhs.prune_no_must == 66);
        REQUIRE(lhs.saved_cliques == 77);
        REQUIRE(lhs.quota_stop == 88);
        REQUIRE(lhs.remaining_must_stop == 99);

        lhs.reset();
        REQUIRE(lhs.roots_seen == 0);
        REQUIRE(lhs.roots_skipped_by_degree == 0);
        REQUIRE(lhs.roots_skipped_no_must == 0);
        REQUIRE(lhs.recursion_calls == 0);
        REQUIRE(lhs.prune_size_bound == 0);
        REQUIRE(lhs.prune_no_must == 0);
        REQUIRE(lhs.saved_cliques == 0);
        REQUIRE(lhs.quota_stop == 0);
        REQUIRE(lhs.remaining_must_stop == 0);
    }
}

TEST_CASE("MCI clique activation ranking covers guards, multi-word masks, and tie-breaks",
          "[ut][mci][activation]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    SECTION("guard paths leave rows untouched") {
        constexpr uint64_t total = 4;
        vsag::Vector<vsag::Vector<vsag::InnerIdType>> cliques(
            1, vsag::Vector<vsag::InnerIdType>({0, 1}, allocator.get()), allocator.get());
        vsag::Vector<vsag::InnerIdType> single_row(1, 0, allocator.get());
        vsag::Vector<vsag::Vector<vsag::InnerIdType>> rows(total, single_row, allocator.get());
        const auto original = rows;
        std::vector<vsag::InnerIdType> neighbors(total * 2, 1);

        vsag::MCIGraphView null_neighbors{nullptr, nullptr, total, 2, 2};
        vsag::rank_mci_clique_activation(null_neighbors, cliques, rows, 2);
        REQUIRE(rows == original);

        vsag::MCIGraphView zero_total{neighbors.data(), nullptr, 0, 2, 2};
        vsag::rank_mci_clique_activation(zero_total, cliques, rows, 2);
        REQUIRE(rows == original);

        vsag::MCIGraphView zero_stride{neighbors.data(), nullptr, total, 0, 0};
        vsag::rank_mci_clique_activation(zero_stride, cliques, rows, 2);
        REQUIRE(rows == original);
    }

    SECTION("multi-word greedy coverage, size tie-break, ratio tail, and counts modes") {
        const uint64_t thread_count = GENERATE(0, 1, 4);
        const bool use_counts = GENERATE(false, true);
        CAPTURE(thread_count, use_counts);

        constexpr uint64_t total = 80;
        constexpr uint64_t row_stride = 72;
        constexpr uint64_t clique_count = 45;

        vsag::Vector<vsag::Vector<vsag::InnerIdType>> cliques(
            clique_count, vsag::Vector<vsag::InnerIdType>(allocator.get()), allocator.get());
        // Node 0's KNN targets are 1..70 (70 targets -> words == 2 > 1).
        // Clique 0: 3 targets {1,2,3}, size 6.
        cliques[0] = {0, 1, 2, 3, 75, 76};
        // Clique 1: same 3 targets {1,2,3}, size 4 (wins size tie-break over clique 0).
        cliques[1] = {0, 1, 2, 3};
        // Clique 2: 4 targets in word 1 {65,66,67,68}, size 5 (highest initial gain).
        cliques[2] = {0, 65, 66, 67, 68};
        // Clique 3: 2 targets {4,5} plus out-of-range member 999.
        cliques[3] = {0, 4, 5, 999};
        // Clique 4: covered by clique 1; local=2, size=4 (ratio 0.5, ID 4 > ID 0).
        cliques[4] = {0, 1, 2, 75};
        // Clique 5: covered by clique 1; local=2, size=6 (ratio 1/3 < 0.5).
        cliques[5] = {0, 1, 2, 75, 76, 77};
        // Cliques 6..44: zero-overlap tail cliques sorted by ascending clique ID.
        for (uint64_t cid = 6; cid < clique_count; ++cid) {
            cliques[cid] = {0, 72, 73};
        }

        vsag::Vector<vsag::Vector<vsag::InnerIdType>> rows(
            total, vsag::Vector<vsag::InnerIdType>(allocator.get()), allocator.get());
        // Node 0 (> 32 cliques): place clique 0 before clique 1 so the size tie-break triggers,
        // and scramble tail cliques to verify sorting.
        rows[0] = {0, 1, 2, 3, 5, 4};
        for (uint64_t cid = clique_count; cid > 6; --cid) {
            rows[0].push_back(static_cast<vsag::InnerIdType>(cid - 1));
        }
        // Node 1 (== 32 cliques) and Node 2 (10 cliques): must remain untouched.
        for (uint64_t cid = 32; cid > 0; --cid) {
            rows[1].push_back(static_cast<vsag::InnerIdType>(cid - 1));
        }
        for (uint64_t cid = 10; cid > 0; --cid) {
            rows[2].push_back(static_cast<vsag::InnerIdType>(cid - 1));
        }
        // Node 3 (> 32 cliques) and Node 4 (> 32 cliques): test zero count and clamped count.
        for (uint64_t cid = 35; cid > 0; --cid) {
            rows[3].push_back(static_cast<vsag::InnerIdType>(cid - 1));
            rows[4].push_back(static_cast<vsag::InnerIdType>(cid - 1));
        }

        const auto untouched_row1 = rows[1];
        const auto untouched_row2 = rows[2];

        std::vector<vsag::InnerIdType> neighbors(total * row_stride, 79);
        // Row 0: self-loop (0), duplicate (1), and targets 1..70 (70 distinct targets).
        neighbors[0] = 0;
        neighbors[1] = 1;
        for (uint64_t i = 0; i < 70; ++i) {
            neighbors[2 + i] = static_cast<vsag::InnerIdType>(i + 1);
        }
        // Row 4: valid neighbors 1..70 plus out-of-range entries.
        neighbors[4 * row_stride] = 999;
        for (uint64_t i = 1; i < row_stride; ++i) {
            neighbors[4 * row_stride + i] = static_cast<vsag::InnerIdType>(i);
        }

        std::vector<uint32_t> counts(total, static_cast<uint32_t>(row_stride));
        counts[3] = 0;
        counts[4] = static_cast<uint32_t>(row_stride + 25);

        vsag::MCIGraphView graph{
            neighbors.data(), use_counts ? counts.data() : nullptr, total, row_stride, row_stride};
        vsag::rank_mci_clique_activation(graph, cliques, rows, thread_count);

        REQUIRE(rows[1] == untouched_row1);
        REQUIRE(rows[2] == untouched_row2);

        std::vector<vsag::InnerIdType> expected_row0{2, 1, 3, 0, 4, 5};
        for (uint64_t cid = 6; cid < clique_count; ++cid) {
            expected_row0.push_back(static_cast<vsag::InnerIdType>(cid));
        }
        REQUIRE(rows[0].size() == expected_row0.size());
        for (uint64_t i = 0; i < expected_row0.size(); ++i) {
            REQUIRE(rows[0][i] == expected_row0[i]);
        }

        if (use_counts) {
            // Node 3 has count 0 -> targets == 0, tail sorted by ascending clique ID.
            for (uint64_t i = 0; i < 35; ++i) {
                REQUIRE(rows[3][i] == static_cast<vsag::InnerIdType>(i));
            }
        }
        // Node 4 retains the exact same multiset of 35 cliques after clamping counts[4].
        auto sorted_row4 = rows[4];
        std::sort(sorted_row4.begin(), sorted_row4.end());
        for (uint64_t i = 0; i < 35; ++i) {
            REQUIRE(sorted_row4[i] == static_cast<vsag::InnerIdType>(i));
        }
    }
}
