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

#include "ginger_graph_reorder.h"

#include <algorithm>
#include <numeric>

#include "fused_csr_graph.h"
#include "impl/allocator/default_allocator.h"
#include "unittest.h"
#include "vsag_exception.h"

namespace vsag {

TEST_CASE("Ginger reorder preserves empty graphs and small leaves", "[ut][ginger_graph_reorder]") {
    DefaultAllocator allocator;
    FusedCsrGraph graph(&allocator, 2);
    REQUIRE(ComputeGingerOrder(graph, 0, &allocator).empty());
    graph.Flush(1024);
    Vector<InnerIdType> identity(1024, &allocator);
    std::iota(identity.begin(), identity.end(), 0U);
    REQUIRE(ComputeGingerOrder(graph, 0, &allocator) == identity);
    graph.Replace(38, {{38}, &allocator});
    graph.Flush(1024);
    REQUIRE(ComputeGingerOrder(graph, 1, &allocator) == identity);

    FusedCsrGraph leaf(&allocator, 1);
    leaf.Replace(1, {{127}, &allocator});
    leaf.Flush(128);
    identity.resize(128);
    REQUIRE(ComputeGingerOrder(leaf, 1, &allocator) == identity);
}

TEST_CASE("Ginger reorder rejects invalid graph inputs before partitioning",
          "[ut][ginger_graph_reorder]") {
    DefaultAllocator allocator;
    FusedCsrGraph graph(&allocator, 2);
    REQUIRE_THROWS_AS(ComputeGingerOrder(graph, 2, nullptr), VsagException);
    graph.Replace(0, {{0, 2}, &allocator});
    REQUIRE_THROWS_AS(ComputeGingerOrder(graph, 2, &allocator), VsagException);
    graph.Flush(2);
    REQUIRE_THROWS_AS(ComputeGingerOrder(graph, 2, &allocator), VsagException);
    graph.Flush(3);
    REQUIRE_THROWS_AS(ComputeGingerOrder(graph, 1, &allocator), VsagException);
    REQUIRE(ComputeGingerOrder(graph, 2, &allocator).size() == 3);
}

TEST_CASE("Ginger reorder groups disconnected one-way pairs and returns old to new IDs",
          "[ut][ginger_graph_reorder]") {
    DefaultAllocator allocator;
    FusedCsrGraph graph(&allocator, 2);
    // The first half is sinks. Only incoming edges connect them to the second half.
    constexpr uint32_t pairs = 512;
    for (uint32_t i = 0; i < pairs; ++i) {
        graph.Replace(i + pairs, {{i, i + pairs}, &allocator});
    }
    graph.Flush(2 * pairs);
    const auto order = ComputeGingerOrder(graph, 2, &allocator);
    REQUIRE(order.size() == 2 * pairs);
    for (uint32_t i = 0; i < pairs; ++i) {
        REQUIRE(order[i] == 2 * i);
        REQUIRE(order[i + pairs] == 2 * i + 1);
        InnerIdType row[2]{};
        REQUIRE(graph.Read(i + pairs, row) == 2);
        REQUIRE(row[0] == i);
        REQUIRE(row[1] == i + pairs);
    }
}

TEST_CASE("Ginger reorder recursively partitions a sparse graph deterministically",
          "[ut][ginger_graph_reorder]") {
    DefaultAllocator allocator;
    FusedCsrGraph graph(&allocator, 4);
    constexpr uint32_t n = 512 * 130 + 1;
    for (uint32_t i = 1; i < 4096; ++i) {
        graph.Replace(i, {{0, i - 1, i + 1, n - i}, &allocator});
    }
    graph.Flush(n);
    auto order = ComputeGingerOrder(graph, 4, &allocator);
    REQUIRE(order == ComputeGingerOrder(graph, 4, &allocator));
    REQUIRE(order.size() == n);
    std::sort(order.begin(), order.end());
    Vector<InnerIdType> identity(n, &allocator);
    std::iota(identity.begin(), identity.end(), 0U);
    REQUIRE(order == identity);
}

}  // namespace vsag
