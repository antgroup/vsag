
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

#include "sparse_graph_datacell.h"

#include <fmt/format.h>

#include <sstream>

#include "graph_interface_test.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "sparse_graph_datacell_parameter.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"
using namespace vsag;

void
TestSparseGraphDataCell(const GraphInterfaceParamPtr& param,
                        const IndexCommonParam& common_param,
                        bool test_delete) {
    auto count = GENERATE(1000, 2000);
    auto max_id = 10000;

    auto graph = GraphInterface::MakeInstance(param, common_param);
    GraphInterfaceTest test(graph);
    auto other = GraphInterface::MakeInstance(param, common_param);
    test.BasicTest(max_id, count, other, test_delete);
}

TEST_CASE("SparseGraphDataCell Basic Test", "[ut][SparseGraphDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dim = GENERATE(32, 64);
    auto max_degree = GENERATE(5, 32, 64);
    auto is_support_delete = GENERATE(true, false);

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
    graph_param->max_degree_ = max_degree;
    graph_param->support_delete_ = is_support_delete;
    TestSparseGraphDataCell(graph_param, common_param, is_support_delete);
}

TEST_CASE("SparseGraphDataCell Remove Test", "[ut][SparseGraphDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dim = GENERATE(32, 64);
    auto max_degree = GENERATE(5, 32);
    auto is_support_delete = GENERATE(true);
    auto remove_flag_bit = GENERATE(4, 8);

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
    graph_param->max_degree_ = max_degree;
    graph_param->support_delete_ = is_support_delete;
    graph_param->remove_flag_bit_ = remove_flag_bit;
    TestSparseGraphDataCell(graph_param, common_param, is_support_delete);
}

TEST_CASE("SparseGraphDataCell Merge Test", "[ut][SparseGraphDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dim = GENERATE(32, 64);
    auto max_degree = GENERATE(5, 32, 64);
    auto is_support_delete = GENERATE(true, false);
    int count = 1000;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
    graph_param->max_degree_ = max_degree;
    graph_param->support_delete_ = is_support_delete;

    auto graph = GraphInterface::MakeInstance(graph_param, common_param);
    GraphInterfaceTest test(graph);
    auto other = GraphInterface::MakeInstance(graph_param, common_param);
    test.MergeTest(other, count);
}

TEST_CASE("SparseGraphDataCell Reverse Edges", "[ut][SparseGraphDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dim = 32;
    auto max_degree = 32;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
    graph_param->max_degree_ = max_degree;
    graph_param->use_reverse_edges_ = true;

    auto graph = GraphInterface::MakeInstance(graph_param, common_param);
    GraphInterfaceTest test(graph);
    test.ReverseEdgeTest(100);
}

TEST_CASE("SparseGraphDataCell Move", "[ut][SparseGraphDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dim = 32;
    auto max_degree = 32;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
    graph_param->max_degree_ = max_degree;
    graph_param->use_reverse_edges_ = true;

    auto graph = GraphInterface::MakeInstance(graph_param, common_param);
    GraphInterfaceTest test(graph);
    test.MoveTest(100);
}

TEST_CASE("SparseGraphDataCell Move same id keeps neighbors", "[ut][SparseGraphDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    IndexCommonParam common_param;
    common_param.dim_ = 32;
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
    graph_param->max_degree_ = 8;
    graph_param->use_reverse_edges_ = true;

    auto graph = GraphInterface::MakeInstance(graph_param, common_param);

    Vector<InnerIdType> empty(allocator.get());
    Vector<InnerIdType> neighbors(allocator.get());
    neighbors.emplace_back(1);
    neighbors.emplace_back(2);

    graph->InsertNeighborsById(0, neighbors);
    graph->InsertNeighborsById(1, empty);
    graph->InsertNeighborsById(2, empty);

    graph->Move(0, 0);

    Vector<InnerIdType> moved_neighbors(allocator.get());
    graph->GetNeighbors(0, moved_neighbors);
    REQUIRE(moved_neighbors.size() == 2);
    REQUIRE(moved_neighbors[0] == 1);
    REQUIRE(moved_neighbors[1] == 2);

    Vector<InnerIdType> incoming(allocator.get());
    graph->GetIncomingNeighbors(1, incoming);
    REQUIRE(incoming.size() == 1);
    REQUIRE(incoming[0] == 0);
}

TEST_CASE("SparseGraphDataCell decodes stored neighbors for reverse-edge updates",
          "[ut][SparseGraphDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    IndexCommonParam common_param;
    common_param.dim_ = 32;
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
    graph_param->max_degree_ = 8;
    graph_param->support_delete_ = true;
    graph_param->remove_flag_bit_ = 4;
    graph_param->use_reverse_edges_ = true;

    auto graph = GraphInterface::MakeInstance(graph_param, common_param);

    Vector<InnerIdType> empty(allocator.get());
    Vector<InnerIdType> to_two(allocator.get());
    Vector<InnerIdType> to_three(allocator.get());
    to_two.emplace_back(2);
    to_three.emplace_back(3);

    graph->InsertNeighborsById(2, empty);
    graph->InsertNeighborsById(3, empty);
    graph->DeleteNeighborsById(2);
    graph->InsertNeighborsById(1, to_two);

    Vector<InnerIdType> incoming(allocator.get());
    graph->GetIncomingNeighbors(2, incoming);
    REQUIRE(incoming.size() == 1);
    REQUIRE(incoming[0] == 1);

    graph->InsertNeighborsById(1, to_three);

    graph->GetIncomingNeighbors(2, incoming);
    REQUIRE(incoming.empty());

    graph->GetIncomingNeighbors(3, incoming);
    REQUIRE(incoming.size() == 1);
    REQUIRE(incoming[0] == 1);
}

TEST_CASE("SparseGraphDataCell writes one version per row after a tail move",
          "[ut][SparseGraphDataCell][sparse_move_versions]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto param = std::make_shared<SparseGraphDatacellParameter>();
    param->max_degree_ = 8;
    param->support_delete_ = true;
    param->remove_flag_bit_ = 4;
    param->use_reverse_edges_ = true;
    SparseGraphDataCell graph(param, allocator.get());
    const bool existing_destination = GENERATE(false, true);
    const bool reload_before_move = GENERATE(false, true);
    const bool stale_edge = GENERATE(false, true);
    CAPTURE(existing_destination, reload_before_move, stale_edge);

    constexpr InnerIdType from = 97;
    constexpr InnerIdType to = 11;
    Vector<InnerIdType> empty(allocator.get());
    Vector<InnerIdType> edge(allocator.get());
    if (existing_destination) {
        graph.InsertNeighborsById(to, empty);
        graph.DeleteNeighborsById(to);
        graph.DeleteNeighborsById(to);
    }
    graph.InsertNeighborsById(from, empty);
    edge.push_back(from);
    graph.InsertNeighborsById(23, stale_edge ? edge : empty);
    if (stale_edge) {
        graph.DeleteNeighborsById(from);
    }
    graph.InsertNeighborsById(41, edge);
    edge[0] = 41;
    graph.InsertNeighborsById(from, edge);
    if (reload_before_move) {
        std::stringstream before;
        IOStreamWriter out(before);
        graph.Serialize(out);
        IOStreamReader in(before);
        graph.Deserialize(in);
    }
    if (stale_edge) {
        // A reload must preserve both generations. Changing only the target
        // version switches the visible incoming edge without rewriting either row.
        Vector<InnerIdType> incoming(allocator.get());
        graph.GetIncomingNeighbors(from, incoming);
        REQUIRE(incoming == edge);
        graph.RecoverDeleteNeighborsById(from);
        graph.GetIncomingNeighbors(from, incoming);
        REQUIRE(incoming.size() == 1);
        REQUIRE(incoming[0] == 23);
        graph.DeleteNeighborsById(from);
        graph.GetIncomingNeighbors(from, incoming);
        REQUIRE(incoming == edge);
    }
    graph.Move(from, to);

    // The next serialized layer must start at the exact byte the reader expects.
    std::stringstream stream;
    IOStreamWriter writer(stream);
    graph.Serialize(writer);
    const auto boundary = writer.GetCursor();
    constexpr uint64_t marker = 0x123456789abcdef0ULL;
    StreamWriter::WriteObj(writer, marker);
    SparseGraphDataCell loaded(param, allocator.get());
    IOStreamReader reader(stream);
    loaded.Deserialize(reader);
    REQUIRE(reader.GetCursor() == boundary);
    uint64_t next = 0;
    StreamReader::ReadObj(reader, next);
    REQUIRE(next == marker);

    for (auto* cell : {&graph, &loaded}) {
        REQUIRE(cell->TotalCount() == 3);
        REQUIRE_FALSE(cell->CheckIdExists(from));
        cell->DeleteNeighborsById(from);
        REQUIRE_THROWS(cell->RecoverDeleteNeighborsById(from));
        cell->InsertNeighborsById(from, empty);
        Vector<InnerIdType> result(allocator.get());
        cell->GetIncomingNeighbors(from, result);
        REQUIRE(result.empty());
        cell->GetNeighbors(to, result);
        REQUIRE(result == edge);
        cell->GetIncomingNeighbors(to, result);
        REQUIRE(result == edge);
        cell->GetNeighbors(23, result);
        REQUIRE(result.empty());
        cell->GetNeighbors(41, result);
        REQUIRE(result.size() == 1);
        REQUIRE(result[0] == to);
        cell->DeleteNeighborsById(to);
        cell->GetNeighbors(41, result);
        REQUIRE(result.empty());
        cell->RecoverDeleteNeighborsById(to);
        cell->GetNeighbors(41, result);
        REQUIRE(result.size() == 1);
        REQUIRE(result[0] == to);
    }
}

TEST_CASE("SparseGraphDataCell forward references do not serialize extra versions",
          "[ut][SparseGraphDataCell][sparse_move_versions]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto param = std::make_shared<SparseGraphDatacellParameter>();
    param->max_degree_ = 8;
    param->support_delete_ = true;
    SparseGraphDataCell graph(param, allocator.get());
    Vector<InnerIdType> edge(allocator.get());
    edge.emplace_back(97);
    graph.InsertNeighborsById(11, edge);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    graph.Serialize(writer);
    SparseGraphDataCell loaded(param, allocator.get());
    IOStreamReader reader(stream);
    loaded.Deserialize(reader);
    REQUIRE(reader.GetCursor() == writer.GetCursor());
    REQUIRE(loaded.TotalCount() == 1);
    REQUIRE_FALSE(loaded.CheckIdExists(97));
    Vector<InnerIdType> result(allocator.get());
    loaded.InsertNeighborsById(97, result);
    loaded.GetNeighbors(11, result);
    REQUIRE(result == edge);
}
