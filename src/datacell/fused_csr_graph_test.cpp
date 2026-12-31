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

#include "fused_csr_graph.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <future>
#include <limits>
#include <new>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "impl/allocator/default_allocator.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"
#include "utils/search_lock.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

void
CheckCsrRow(const FusedCsrGraph& graph, InnerIdType id, const std::vector<InnerIdType>& expected) {
    CAPTURE(id);
    graph.Prefetch(id);
    REQUIRE(graph.Degree(id) == expected.size());
    std::array<InnerIdType, 128> row{};
    REQUIRE(graph.Read(id, row.data()) == expected.size());
    REQUIRE(std::equal(expected.begin(), expected.end(), row.begin()));
}

std::string
SaveCsr(const FusedCsrGraph& graph, uint64_t rows) {
    std::ostringstream output;
    IOStreamWriter writer(output);
    graph.Serialize(writer, rows);
    return output.str();
}

void
LoadCsr(FusedCsrGraph& graph, const std::string& bytes, uint64_t rows) {
    std::istringstream input(bytes);
    IOStreamReader reader(input);
    graph.Deserialize(reader, rows);
}

class CsrFailureAllocator final : public DefaultAllocator {
public:
    void*
    Allocate(uint64_t bytes) override {
        if (remaining == 0) {
            throw std::bad_alloc();
        }
        if (remaining > 0) {
            --remaining;
        }
        return DefaultAllocator::Allocate(bytes);
    }

    int64_t remaining{-1};
};

}  // namespace

TEST_CASE("Fused CSR replaces complete rows including empty lists and preserves sparse IDs",
          "[ut][fused_csr_graph]") {
    DefaultAllocator allocator;
    FusedCsrGraph graph(&allocator, 4);
    const auto empty_bytes = graph.GetMemoryUsage();
    CHECK(graph.RowCount() == 0);
    CheckCsrRow(graph, 0, {});
    const Vector<InnerIdType> input({5, 0, 5, 2}, &allocator);
    const auto original = input;
    graph.Replace(7, input);
    REQUIRE(input == original);
    CheckCsrRow(graph, 7, {0, 2, 5, 5});
    graph.Replace(7, {{2, 1}, &allocator});
    CHECK(graph.BufferedRowCount() == 1);
    CheckCsrRow(graph, 7, {1, 2});
    graph.Replace(1, {{3}, &allocator});
    CHECK(graph.BufferedRowCount() == 2);
    CHECK(graph.GetMemoryUsage() > empty_bytes);
    REQUIRE_THROWS_AS(graph.Replace(std::numeric_limits<InnerIdType>::max(), input), VsagException);
    REQUIRE_THROWS_AS(graph.Flush(std::numeric_limits<uint64_t>::max()), VsagException);
    REQUIRE_THROWS_AS(SaveCsr(graph, std::numeric_limits<uint64_t>::max()), VsagException);
    REQUIRE_THROWS_AS(graph.Replace(7, {{0, 1, 2, 3, 4}, &allocator}), VsagException);
    CheckCsrRow(graph, 7, {1, 2});

    // The caller can sample a stale row count before a concurrent insertion.
    graph.Flush(2);
    CHECK(graph.RowCount() == 8);
    CHECK(graph.BufferedRowCount() == 0);
    for (InnerIdType id : {0, 2, 3, 4, 5, 6, 8}) {
        CheckCsrRow(graph, id, {});
    }
    CheckCsrRow(graph, 7, {1, 2});
    graph.Replace(7, Vector<InnerIdType>(&allocator));
    CheckCsrRow(graph, 7, {});
    CheckCsrRow(graph, 1, {3});
    graph.Flush(1);
    graph.Flush(0);
    CHECK(graph.RowCount() == 8);
    CHECK(graph.BufferedRowCount() == 0);
    CheckCsrRow(graph, 7, {});
    CheckCsrRow(graph, 1, {3});
}

TEST_CASE("Fused CSR snapshots include pending rows without modifying the live graph",
          "[ut][fused_csr_graph]") {
    DefaultAllocator allocator;
    FusedCsrGraph graph(&allocator, 128);
    const auto empty = SaveCsr(graph, 0);
    graph.Replace(0, {{2, 1}, &allocator});
    graph.Replace(1, Vector<InnerIdType>(1, 0, &allocator));
    graph.Flush(3);
    graph.Replace(0, Vector<InnerIdType>(&allocator));
    Vector<InnerIdType> neighbors(&allocator);
    for (InnerIdType i = 128; i > 0; --i) {
        neighbors.push_back(i * 8);
    }
    const std::vector<InnerIdType> sorted(neighbors.rbegin(), neighbors.rend());
    graph.Replace(1025, neighbors);
    CheckCsrRow(graph, 1025, sorted);
    REQUIRE_THROWS_AS(SaveCsr(graph, 1025), VsagException);
    const auto pending = SaveCsr(graph, 1027);
    CHECK(graph.RowCount() == 3);
    CHECK(graph.BufferedRowCount() == 2);
    graph.Flush(1027);
    CHECK(graph.BufferedRowCount() == 0);
    REQUIRE_THROWS_AS(SaveCsr(graph, 1026), VsagException);
    const auto compacted = SaveCsr(graph, 1027);
    REQUIRE(compacted == pending);

    FusedCsrGraph restored(&allocator, 128);
    for (const auto* payload : {&pending, &compacted}) {
        restored.Replace(1028, {{1}, &allocator});
        LoadCsr(restored, *payload, 1027);
        CHECK(restored.RowCount() == 1027);
        CHECK(restored.BufferedRowCount() == 0);
        CheckCsrRow(restored, 0, {});
        CheckCsrRow(restored, 1, {0});
        CheckCsrRow(restored, 1025, sorted);
        CheckCsrRow(restored, 1026, {});
        CheckCsrRow(restored, 1028, {});
        CHECK(SaveCsr(restored, 1027) == pending);
    }
    LoadCsr(restored, empty, 0);
    restored.Flush(0);
    CHECK(restored.RowCount() == 0);
    CHECK(SaveCsr(restored, 0) == empty);
}

TEST_CASE("Invalid fused CSR snapshots leave base and pending records readable",
          "[ut][fused_csr_graph]") {
    DefaultAllocator allocator;
    FusedCsrGraph graph(&allocator, 2);
    graph.Replace(0, {{1}, &allocator});
    graph.Flush(2);
    graph.Replace(2, {{1, 0}, &allocator});
    const auto original = SaveCsr(graph, 3);
    const auto payload = [](const std::vector<uint64_t>& offsets,
                            const std::vector<uint8_t>& data) {
        std::ostringstream output;
        IOStreamWriter writer(output);
        StreamWriter::WriteVector(writer, offsets);
        StreamWriter::WriteVector(writer, data);
        return output.str();
    };
    const auto reject = [&](const std::string& bytes, uint64_t rows = 2) {
        REQUIRE_THROWS_AS(LoadCsr(graph, bytes, rows), VsagException);
        CHECK(graph.RowCount() == 2);
        CHECK(graph.BufferedRowCount() == 1);
        CheckCsrRow(graph, 0, {1});
        CheckCsrRow(graph, 2, {0, 1});
        CHECK(SaveCsr(graph, 3) == original);
    };
    const auto valid = payload({0, 1, 2}, {0, 0});
    reject(valid, std::numeric_limits<uint64_t>::max());
    reject(valid, 3);
    reject(valid.substr(0, sizeof(uint64_t)));
    reject(valid.substr(0, valid.size() - 1));
    reject(payload({1, 1, 2}, {0, 0}));
    reject(payload({0, 0, 2}, {0, 0}));
    reject(payload({0, 3, 2}, {0, 0}));
    reject(payload({0, 1, 3}, {0, 0}));
    reject(payload({0, 1, 2}, {0, 0xff}));        // Incomplete degree.
    reject(payload({0, 1, 2}, {0, 3}));           // Degree exceeds the configured maximum.
    reject(payload({0, 1, 2}, {0, 1}));           // Missing gap stream.
    reject(payload({0, 1, 5}, {0, 1, 0, 0, 2}));  // Neighbor 2 is outside a two-row graph.
}

TEST_CASE("Fused CSR compaction can retry each failed allocation without losing replacements",
          "[ut][fused_csr_graph]") {
    CsrFailureAllocator allocator;
    FusedCsrGraph graph(&allocator, 3);
    graph.Replace(0, {{1}, &allocator});
    graph.Replace(1, Vector<InnerIdType>(1, 0, &allocator));
    graph.Flush(2);
    graph.Replace(1, {{2}, &allocator});
    graph.Replace(2, {{1, 0}, &allocator});
    const auto original = SaveCsr(graph, 3);
    const Vector<InnerIdType> replacement({0, 2}, &allocator);
    allocator.remaining = 0;
    REQUIRE_THROWS_AS(graph.Replace(1, replacement), std::bad_alloc);
    allocator.remaining = 1;
    REQUIRE_THROWS_AS(LoadCsr(graph, original, 3), std::bad_alloc);
    allocator.remaining = -1;
    CHECK(graph.RowCount() == 2);
    CHECK(graph.BufferedRowCount() == 2);
    CHECK(SaveCsr(graph, 3) == original);

    int64_t failures = 0;
    for (; failures < 16; ++failures) {
        allocator.remaining = failures;
        try {
            graph.Flush(2);
            allocator.remaining = -1;
            break;
        } catch (const std::bad_alloc&) {
            allocator.remaining = -1;
            REQUIRE(graph.RowCount() == 2);
            REQUIRE(graph.BufferedRowCount() == 2);
            REQUIRE(SaveCsr(graph, 3) == original);
        }
    }
    REQUIRE(failures > 0);
    REQUIRE(failures < 16);
    CHECK(graph.RowCount() == 3);
    CHECK(graph.BufferedRowCount() == 0);
    CHECK(SaveCsr(graph, 3) == original);
}

TEST_CASE("Fused CSR readers see whole rows during replacement and compaction",
          "[ut][fused_csr_graph]") {
    DefaultAllocator allocator;
    FusedCsrGraph graph(&allocator, 4);
    const Vector<InnerIdType> first({0, 2, 4, 6}, &allocator);
    const Vector<InnerIdType> second({1, 3}, &allocator);
    graph.Replace(7, first);
    graph.Flush(8);
    std::atomic<bool> ready{false};
    auto reader = std::async(std::launch::async, [&]() {
        ready.store(true);
        std::array<InnerIdType, 4> row{};
        for (uint32_t i = 0; i < 2000; ++i) {
            graph.Prefetch(7);
            // Degree and Read use separate read locks and can see different versions.
            const auto degree = graph.Degree(7);
            if (degree != first.size() and degree != second.size()) {
                return false;
            }
            const auto count = graph.Read(7, row.data());
            const auto matches = [&](const auto& expected) {
                return count == expected.size() and
                       std::equal(expected.begin(), expected.end(), row.begin());
            };
            if (not matches(first) and not matches(second)) {
                return false;
            }
        }
        return true;
    });
    while (not ready.load()) {
        std::this_thread::yield();
    }
    for (uint32_t i = 0; i < 256; ++i) {
        graph.Replace(7, i % 2 == 0 ? second : first);
        if (i % 3 == 0) {
            graph.Flush(8);
        }
    }
    REQUIRE(reader.get());
    graph.Flush(8);
    SearchLockScope no_lock(true);
    CheckCsrRow(graph, 7, {0, 2, 4, 6});
}

TEST_CASE("CSR permutations validate both directions before replacing any row",
          "[ut][fused_csr_graph][csr_order]") {
    CsrFailureAllocator allocator;
    FusedCsrGraph graph(&allocator, 4);
    graph.Replace(0, {{1, 2, 2}, &allocator});
    graph.Replace(1, Vector<InnerIdType>(1, 0, &allocator));
    Vector<InnerIdType> order({2, 0, 1}, &allocator);
    Vector<InnerIdType> inverse({1, 2, 0}, &allocator);
    REQUIRE_THROWS(graph.Reorder(order, inverse));
    graph.Flush(3);
    REQUIRE_THROWS(graph.Reorder(order, order));
    CheckCsrRow(graph, 0, {1, 2, 2});
    CheckCsrRow(graph, 1, {0});
    const auto original = SaveCsr(graph, 3);
    // Fail each allocation in turn, then retry the same permutation on the live graph.
    int64_t failures = 0;
    for (; failures < 32; ++failures) {
        allocator.remaining = failures;
        try {
            graph.Reorder(order, inverse);
            allocator.remaining = -1;
            break;
        } catch (const std::bad_alloc&) {
            allocator.remaining = -1;
            REQUIRE(SaveCsr(graph, 3) == original);
        }
    }
    REQUIRE(failures > 0);
    REQUIRE(failures < 32);
    CheckCsrRow(graph, 0, {2});
    CheckCsrRow(graph, 1, {});
    CheckCsrRow(graph, 2, {0, 1, 1});
    graph.Replace(0, {{1}, &allocator});
    graph.Flush(3);
    CheckCsrRow(graph, 0, {1});
}

}  // namespace vsag
