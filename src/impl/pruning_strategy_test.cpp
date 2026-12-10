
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

#include "pruning_strategy.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#ifdef __linux__
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include "datacell/flatten_datacell.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/graph_datacell_parameter.h"
#include "datacell/graph_interface.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/heap/standard_heap.h"
#include "index_common_param.h"
#include "io/memory_io/memory_io_parameter.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "typing.h"
#include "unittest.h"
#include "utils/lock_strategy.h"
#include "vsag/engine.h"

namespace vsag {

TEST_CASE("Pruning Strategy Select Edges With Heuristic", "[ut][pruning_strategy]") {
    // Initialize memory allocator for safe memory management
    auto allocator = Engine::CreateDefaultAllocator();

    // Configure flatten data cell parameters with FP32 quantization and memory I/O
    auto flatten_param = std::make_shared<FlattenDataCellParameter>();
    flatten_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flatten_param->io_parameter = std::make_shared<MemoryIOParameter>();

    // Set common index parameters: allocator, L2 squared metric, and 128-dimensional vectors
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.dim_ = 128;

    // Create flatten interface instance with configured parameters
    auto flatten = FlattenInterface::MakeInstance(flatten_param, common_param);
    REQUIRE(flatten != nullptr);

    float vectors[5][128] = {0};
    vectors[0][0] = 5.0F;
    vectors[1][0] = 4.0F;
    vectors[2][1] = 3.0F;
    vectors[3][2] = 2.0F;
    vectors[4][3] = 1.0F;

    flatten->Train(vectors, 5);
    flatten->BatchInsertVector(vectors, 5);

    // Pre-calculated L2 squared distances from base vector (ID 0) to other vectors
    const float d01 = 1.0F;
    const float d02 = 34.0F;
    const float d03 = 29.0F;
    const float d04 = 26.0F;

    SECTION("Vector overload preserves fixed-alpha geometry") {
        const float alpha = GENERATE(1.0F, 2.0F);
        Vector<InnerIdType> neighbors(allocator.get());
        neighbors = {2, 4, 1, 3};
        select_edges_by_heuristic(neighbors, 0, 2, flatten, allocator.get(), alpha);
        std::sort(neighbors.begin(), neighbors.end());
        REQUIRE(neighbors.size() == (alpha == 1.0F ? 1 : 2));
        CHECK(neighbors[0] == 1);
        if (alpha == 2.0F) {
            CHECK(neighbors[1] == 4);
        }
    }

    SECTION("Alpha=1.0 baseline behavior") {
        // Initial candidates in heap (distance from base: ID1 < ID4 < ID3 < ID2)
        // Candidates: [ID1(1.0), ID4(26.0), ID3(29.0), ID2(34.0)]
        auto edges = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        edges->Push(d01, 1);
        edges->Push(d02, 2);
        edges->Push(d03, 3);
        edges->Push(d04, 4);

        // Pruning process with alpha=1.0 (max_size=3)
        // Step 1: Process closest node (ID1, distance=1.0)
        //         - No existing nodes in return_list, so keep ID1
        //         - return_list = [ID1]
        // Step 2: Process next node (ID4, distance=26.0)
        //         - Compare with ID1: 1.0 * 17.0 (ID1-ID4 distance) = 17.0 < 26.0 -> PRUNE ID4
        //         - return_list remains [ID1]
        // Step 3: Process next node (ID3, distance=29.0)
        //         - Compare with ID1: 1.0 * 20.0 (ID1-ID3 distance) = 20.0 < 29.0 -> PRUNE ID3
        //         - return_list remains [ID1]
        // Step 4: Process next node (ID2, distance=34.0)
        //         - Compare with ID1: 1.0 * 25.0 (ID1-ID2 distance) = 25.0 < 34.0 -> PRUNE ID2
        //         - return_list remains [ID1]
        // Final return_list size: 1
        select_edges_by_heuristic(edges, 3, flatten, allocator.get(), 1.0F);

        REQUIRE(edges->Size() == 1);
        std::vector<InnerIdType> kept;
        while (!edges->Empty()) {
            kept.push_back(edges->Top().second);
            edges->Pop();
        }
        std::sort(kept.begin(), kept.end());
        REQUIRE(kept == std::vector<InnerIdType>{1});
    }

    SECTION("Alpha=1.5 filters some neighbors") {
        auto edges = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        edges->Push(d01, 1);
        edges->Push(d02, 2);
        edges->Push(d03, 3);
        edges->Push(d04, 4);

        // Pruning process with alpha=1.5 (max_size=3)
        // Step 1: Keep ID1,so return_list = [ID1]
        // Step 2: Process ID4: 1.5 * 17.0 = 25.5 < 26.0-> PRUNE ID4
        // Step 3: Process ID3: 1.5 * 20.0 = 30.0 < 29.0-> NO, keep ID3
        //         - return_list = [ID1, ID3]
        // Step 4: Process ID2: 1.5 * 25.0 = 37.5 < 34.0-> NO, but check ID3
        //         - 1.5 * 13.0 (ID2-ID3 distance) = 19.5 < 34.0-> PRUNE ID2
        // Final return_list size: 2
        select_edges_by_heuristic(edges, 3, flatten, allocator.get(), 1.5F);

        REQUIRE(edges->Size() == 2);
        std::vector<InnerIdType> kept;
        while (!edges->Empty()) {
            kept.push_back(edges->Top().second);
            edges->Pop();
        }
        std::sort(kept.begin(), kept.end());
        REQUIRE(kept == std::vector<InnerIdType>{1, 3});
    }

    SECTION("Alpha=2.0 enforces strict filtering") {
        auto edges = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        edges->Push(d01, 1);
        edges->Push(d02, 2);
        edges->Push(d03, 3);
        edges->Push(d04, 4);

        //similar process
        select_edges_by_heuristic(edges, 3, flatten, allocator.get(), 2.0F);

        REQUIRE(edges->Size() == 2);
        std::vector<InnerIdType> kept;
        while (!edges->Empty()) {
            kept.push_back(edges->Top().second);
            edges->Pop();
        }
        std::sort(kept.begin(), kept.end());
        REQUIRE(kept == std::vector<InnerIdType>{1, 4});
    }

    SECTION("Alpha=3.5") {
        auto edges = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        edges->Push(d01, 1);
        edges->Push(d02, 2);
        edges->Push(d03, 3);
        edges->Push(d04, 4);

        select_edges_by_heuristic(edges, 3, flatten, allocator.get(), 3.5F);

        REQUIRE(edges->Size() == 3);
        std::vector<InnerIdType> kept;
        while (!edges->Empty()) {
            kept.push_back(edges->Top().second);
            edges->Pop();
        }
        std::sort(kept.begin(), kept.end());
        REQUIRE(kept == std::vector<InnerIdType>{1, 2, 4});
    }

    SECTION("Disabled adaptive policy preserves legacy forward and reverse edges") {
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 3;
        auto legacy = GraphInterface::MakeInstance(graph_param, common_param);
        auto disabled = GraphInterface::MakeInstance(graph_param, common_param);
        AdaptivePruningParameter policy;
        policy.adjust_step = 99;  // Inactive tuning must not affect the legacy path.
        auto mutexes = std::make_shared<EmptyMutex>();
        auto connect = [&](const GraphInterfacePtr& graph, const AdaptivePruningParameter* p) {
            for (InnerIdType node = 0; node < 5; ++node) {
                auto heap = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
                for (InnerIdType other = 0; other < node; ++other) {
                    heap->Push(FlattenDistanceProvider(flatten, nullptr)
                                   .PairwiseDistance(node, other, nullptr),
                               other);
                }
                mutually_connect_new_element(
                    node, heap, graph, flatten, mutexes, allocator.get(), 1.5F, p);
            }
        };
        connect(legacy, nullptr);
        connect(disabled, &policy);
        for (InnerIdType node = 0; node < 5; ++node) {
            Vector<InnerIdType> old_neighbors(allocator.get()), new_neighbors(allocator.get());
            legacy->GetNeighbors(node, old_neighbors);
            disabled->GetNeighbors(node, new_neighbors);
            CHECK(old_neighbors == new_neighbors);
        }
    }

    SECTION("Adaptive forward pruning handles short lists and removes self edges") {
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 4;
        auto graph = GraphInterface::MakeInstance(graph_param, common_param);
        auto heap = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        heap->Push(0, 0);
        heap->Push(d01, 1);
        heap->Push(d02, 2);
        AdaptivePruningParameter policy;
        policy.enabled = true;
        auto mutexes = std::make_shared<EmptyMutex>();
        CHECK(mutually_connect_new_element(
                  0, heap, graph, flatten, mutexes, allocator.get(), 1.06F, &policy) == 1);
        Vector<InnerIdType> neighbors(allocator.get());
        graph->GetNeighbors(0, neighbors);
        REQUIRE(neighbors.size() == 1);
        CHECK(neighbors.front() == 1);
        graph->GetNeighbors(1, neighbors);
        REQUIRE(neighbors.size() == 1);
        CHECK(neighbors.front() == 0);
    }

    SECTION("Mutual connection returns farthest candidate") {
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 4;
        auto graph = GraphInterface::MakeInstance(graph_param, common_param);

        auto candidates = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        candidates->Push(d01, 1);
        candidates->Push(d02, 2);
        candidates->Push(d03, 3);
        candidates->Push(d04, 4);

        auto mutexes = std::make_shared<EmptyMutex>();
        MutexArrayPtr mutex_array = std::make_shared<EmptyMutex>();
        auto entry_point = mutually_connect_new_element(
            0, candidates, graph, flatten, mutexes, allocator.get(), 1.0F);

        REQUIRE(entry_point == 1);

        Vector<InnerIdType> neighbors_0(allocator.get());
        graph->GetNeighbors(0, neighbors_0);
        REQUIRE(neighbors_0.size() == 1);
    }
}

TEST_CASE("Reverse edge linking applies edges and respects the degree bound",
          "[ut][pruning_strategy]") {
    auto allocator = Engine::CreateDefaultAllocator();

    auto flatten_param = std::make_shared<FlattenDataCellParameter>();
    flatten_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flatten_param->io_parameter = std::make_shared<MemoryIOParameter>();

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.dim_ = 128;

    auto flatten = FlattenInterface::MakeInstance(flatten_param, common_param);
    REQUIRE(flatten != nullptr);

    // Points live far apart on distinct coordinates so pruning decisions are unambiguous.
    std::vector<std::array<float, 128>> vectors(8);
    for (auto& v : vectors) {
        v.fill(0.0F);
    }
    for (size_t i = 0; i < vectors.size(); ++i) {
        vectors[i][i] = static_cast<float>(i + 1);
    }
    std::vector<const float*> vector_ptrs;
    for (const auto& v : vectors) {
        vector_ptrs.push_back(v.data());
    }
    flatten->Train(vector_ptrs[0], 1);
    for (size_t i = 0; i < vectors.size(); ++i) {
        flatten->InsertVector(vectors[i].data(), static_cast<InnerIdType>(i));
    }

    SECTION("cheap append path adds the reverse edge") {
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 4;
        auto graph = GraphInterface::MakeInstance(graph_param, common_param);

        auto mutexes = std::make_shared<PointsMutex>(8, allocator.get());
        Vector<InnerIdType> forward(allocator.get());
        forward.emplace_back(1);
        forward.emplace_back(2);
        graph->InsertNeighborsById(0, forward);

        // Link 0 back from 2 and 3; both target lists have room, so this takes the cheap
        // append branch in both the locked and the optimistic implementation.
        Vector<InnerIdType> targets(allocator.get());
        targets.emplace_back(2);
        targets.emplace_back(3);
        const FlattenDistanceProvider provider(flatten, nullptr);
        link_back_edges(0, targets, graph, provider, mutexes, allocator.get(), 1.0F);

        Vector<InnerIdType> neighbors_2(allocator.get());
        Vector<InnerIdType> neighbors_3(allocator.get());
        graph->GetNeighbors(2, neighbors_2);
        graph->GetNeighbors(3, neighbors_3);
        REQUIRE(neighbors_2.size() == 1);
        REQUIRE(neighbors_2[0] == 0);
        REQUIRE(neighbors_3.size() == 1);
        REQUIRE(neighbors_3[0] == 0);

        // A node that was not a target must be untouched.
        Vector<InnerIdType> neighbors_4(allocator.get());
        graph->GetNeighbors(4, neighbors_4);
        REQUIRE(neighbors_4.empty());
    }

    SECTION("a full neighbour list is pruned to the degree bound") {
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 2;
        auto graph = GraphInterface::MakeInstance(graph_param, common_param);

        auto mutexes = std::make_shared<PointsMutex>(8, allocator.get());

        // Node 1 is already full, so linking 0 -> 1 must take the expensive pruning branch
        // and still leave the list within the bound.
        Vector<InnerIdType> full(allocator.get());
        full.emplace_back(2);
        full.emplace_back(3);
        graph->InsertNeighborsById(1, full);

        Vector<InnerIdType> forward(allocator.get());
        forward.emplace_back(1);
        graph->InsertNeighborsById(0, forward);

        Vector<InnerIdType> targets(allocator.get());
        targets.emplace_back(1);
        const FlattenDistanceProvider provider(flatten, nullptr);
        link_back_edges(0, targets, graph, provider, mutexes, allocator.get(), 1.0F);

        Vector<InnerIdType> neighbors_1(allocator.get());
        graph->GetNeighbors(1, neighbors_1);
        REQUIRE(neighbors_1.size() <= 2);
        // The newly linked node must have been considered, i.e. the list is still valid and
        // non-empty after pruning.
        REQUIRE(not neighbors_1.empty());
    }
}

}  // namespace vsag

namespace vsag {

TEST_CASE("Adaptive reverse pruning relaxes around the existing neighbor",
          "[ut][pruning_strategy][adaptive_pruning][reverse]") {
    auto allocator = Engine::CreateDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.dim_ = 1;
    auto flatten_param = std::make_shared<FlattenDataCellParameter>();
    flatten_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flatten_param->io_parameter = std::make_shared<MemoryIOParameter>();
    auto flatten = FlattenInterface::MakeInstance(flatten_param, common);
    // Center 0 has a close neighbor at 1 and a distant neighbor at 20/21.
    // Baseline 1.06 rejects both distant candidates; relaxation to 1.18 admits the nearer one.
    const bool incoming_is_nearer = GENERATE(false, true);
    float vectors[] = {
        0, 1, incoming_is_nearer ? 21.0F : 20.0F, incoming_is_nearer ? 20.0F : 21.0F};
    flatten->Train(vectors, 4);
    flatten->BatchInsertVector(vectors, 4);
    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 2;
    auto graph = GraphInterface::MakeInstance(graph_param, common);
    Vector<InnerIdType> old_neighbors(allocator.get());
    old_neighbors = {1, 2};
    graph->InsertNeighborsById(0, old_neighbors);
    auto candidates = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
    candidates->Push(vectors[3] * vectors[3], 0);
    AdaptivePruningParameter policy;
    policy.enabled = GENERATE(false, true);
    policy.apply_to_reverse = GENERATE(false, true);
    auto mutexes = std::make_shared<EmptyMutex>();
    CHECK(mutually_connect_new_element(
              3, candidates, graph, flatten, mutexes, allocator.get(), 1.06F, &policy) == 0);
    Vector<InnerIdType> actual(allocator.get());
    graph->GetNeighbors(0, actual);
    std::sort(actual.begin(), actual.end());
    if (policy.enabled && policy.apply_to_reverse) {
        REQUIRE(actual.size() == 2);
        CHECK(actual[0] == 1);
        CHECK(actual[1] == (incoming_is_nearer ? 3 : 2));
    } else {
        REQUIRE(actual.size() == 1);
        CHECK(actual.front() == 1);
    }
    graph->GetNeighbors(3, actual);
    REQUIRE(actual.size() == 1);
    CHECK(actual.front() == 0);
}

TEST_CASE("Adaptive reverse pruning preserves append and prunes full lists",
          "[ut][pruning_strategy][adaptive_pruning][reverse]") {
    auto allocator = Engine::CreateDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.dim_ = 1;
    auto flatten_param = std::make_shared<FlattenDataCellParameter>();
    flatten_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flatten_param->io_parameter = std::make_shared<MemoryIOParameter>();
    auto flatten = FlattenInterface::MakeInstance(flatten_param, common);
    float vectors[] = {0, 1, 2, 3};
    flatten->Train(vectors, 4);
    flatten->BatchInsertVector(vectors, 4);
    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 2;
    auto graph = GraphInterface::MakeInstance(graph_param, common);
    const bool full = GENERATE(false, true);
    AdaptivePruningParameter policy;
    policy.enabled = true;
    policy.apply_to_reverse = true;
    Vector<InnerIdType> neighbors(allocator.get());
    neighbors.push_back(1);
    if (full) {
        neighbors.push_back(2);
    }
    graph->InsertNeighborsById(0, neighbors);
    auto candidates = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
    candidates->Push(9, 0);
    auto mutexes = std::make_shared<EmptyMutex>();
    mutually_connect_new_element(
        3, candidates, graph, flatten, mutexes, allocator.get(), 1.06F, &policy);
    graph->GetNeighbors(0, neighbors);
    std::sort(neighbors.begin(), neighbors.end());
    if (not full) {
        // Running the selector here would incorrectly drop the new edge.
        REQUIRE(neighbors.size() == 2);
        CHECK(neighbors[0] == 1);
        CHECK(neighbors[1] == 3);
    } else {
        REQUIRE(neighbors.size() == 1);
        CHECK(neighbors[0] == 1);
    }
}

namespace {

class ComputerByIdDistanceProvider final : public DistanceProviderForGraph {
public:
    ComputerByIdDistanceProvider(FlattenInterfacePtr flatten,
                                 const std::vector<std::vector<float>>& vectors)
        : flatten_(std::move(flatten)), vectors_(vectors) {
    }

    [[nodiscard]] float
    QueryDistance(InnerIdType id, QueryContext* ctx = nullptr) const override {
        auto computer = flatten_->FactoryComputer(vectors_[0].data());
        float distance = 0.0F;
        flatten_->Query(&distance, computer, &id, 1, ctx);
        return distance;
    }

    [[nodiscard]] float
    PairwiseDistance(InnerIdType id1,
                     InnerIdType id2,
                     const ComputerInterfacePtr& computer = nullptr) const override {
        auto active = computer != nullptr ? computer : FactoryComputerById(id1);
        float distance = 0.0F;
        flatten_->Query(&distance, active, &id2, 1, nullptr);
        return distance;
    }

    [[nodiscard]] ComputerInterfacePtr
    FactoryComputerById(InnerIdType id) const override {
        return flatten_->FactoryComputer(vectors_[static_cast<uint64_t>(id)].data());
    }

    [[nodiscard]] bool
    SupportsComputerById() const override {
        return true;
    }

private:
    FlattenInterfacePtr flatten_;
    const std::vector<std::vector<float>>& vectors_;
};

class MutatingTestGraph final : public GraphInterface {
public:
    MutatingTestGraph(uint32_t max_degree, std::vector<std::vector<InnerIdType>> neighbors)
        : neighbors_(std::move(neighbors)) {
        maximum_degree_ = max_degree;
        total_count_ = static_cast<InnerIdType>(neighbors_.size());
        max_capacity_ = static_cast<InnerIdType>(neighbors_.size());
    }

    void
    SetNextReadMutation(InnerIdType target, std::vector<InnerIdType> next_neighbors) {
        mutate_target_ = target;
        mutate_neighbors_ = std::move(next_neighbors);
        mutate_armed_ = true;
    }

    void
    InsertNeighborsById(InnerIdType id, const Vector<InnerIdType>& neighbor_ids) override {
        neighbors_[static_cast<uint64_t>(id)].assign(neighbor_ids.begin(), neighbor_ids.end());
    }

    uint32_t
    GetNeighborSize(InnerIdType id) const override {
        return static_cast<uint32_t>(neighbors_[static_cast<uint64_t>(id)].size());
    }

    void
    GetNeighbors(InnerIdType id, Vector<InnerIdType>& neighbor_ids) const override {
        const auto idx = static_cast<uint64_t>(id);
        neighbor_ids.assign(neighbors_[idx].begin(), neighbors_[idx].end());
        if (mutate_armed_ and id == mutate_target_) {
            neighbors_[idx] = mutate_neighbors_;
            mutate_armed_ = false;
        }
    }

    [[nodiscard]] bool
    CheckIdExists(InnerIdType id) const override {
        return id < static_cast<InnerIdType>(neighbors_.size());
    }

    void
    Resize(InnerIdType new_size) override {
        neighbors_.resize(static_cast<uint64_t>(new_size));
        total_count_ = new_size;
        max_capacity_ = new_size;
    }

    void
    Prefetch(InnerIdType /*id*/, uint32_t /*neighbor_i*/) override {
    }

private:
    mutable std::vector<std::vector<InnerIdType>> neighbors_;
    mutable bool mutate_armed_{false};
    InnerIdType mutate_target_{0};
    std::vector<InnerIdType> mutate_neighbors_;
};

}  // namespace

TEST_CASE("Pruning strategy computer-by-id provider and error guards",
          "[ut][pruning_strategy][coverage]") {
    auto allocator = Engine::CreateDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.dim_ = 4;

    auto flatten_param = std::make_shared<FlattenDataCellParameter>();
    flatten_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flatten_param->io_parameter = std::make_shared<MemoryIOParameter>();
    auto flatten = FlattenInterface::MakeInstance(flatten_param, common);

    std::vector<std::vector<float>> vecs = {
        {0.0F, 0.0F, 0.0F, 0.0F},
        {1.0F, 0.0F, 0.0F, 0.0F},
        {0.0F, 2.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 3.0F, 0.0F},
        {0.0F, 0.0F, 0.0F, 4.0F},
    };
    std::vector<float> flat_data;
    for (const auto& v : vecs) {
        flat_data.insert(flat_data.end(), v.begin(), v.end());
    }
    flatten->Train(flat_data.data(), vecs.size());
    flatten->BatchInsertVector(flat_data.data(), vecs.size());

    ComputerByIdDistanceProvider provider(flatten, vecs);

    SECTION("PairwiseDistanceComputer caches computers by ID for heuristic and adaptive pruning") {
        auto edges = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        edges->Push(1.0F, 1);
        edges->Push(4.0F, 2);
        edges->Push(9.0F, 3);
        edges->Push(16.0F, 4);
        select_edges_by_heuristic(edges, 3, provider, allocator.get(), 1.5F);
        REQUIRE(edges->Size() >= 1);
        REQUIRE(edges->Size() <= 3);

        auto graph = std::make_shared<MutatingTestGraph>(
            3, std::vector<std::vector<InnerIdType>>(vecs.size()));
        auto adaptive_edges = std::make_shared<StandardHeap<true, false>>(allocator.get(), -1);
        adaptive_edges->Push(1.0F, 1);
        adaptive_edges->Push(4.0F, 2);
        adaptive_edges->Push(9.0F, 3);
        adaptive_edges->Push(16.0F, 4);
        AdaptivePruningParameter policy;
        policy.enabled = true;
        Vector<InnerIdType> selected(allocator.get());
        auto ep = build_forward_links(
            0, adaptive_edges, graph, provider, allocator.get(), 1.06F, selected, &policy);
        REQUIRE(ep < vecs.size());
        REQUIRE(not selected.empty());
    }

    SECTION("The last reverse edge preserves the path to the displaced neighbor") {
        auto mutexes = std::make_shared<PointsMutex>(5, allocator.get());
        // Center 0 keeps 1 and 2 ahead of 4. Center 3 either accepts 4 directly
        // or rejects it, leaving 0 as the last opportunity to link back.
        const bool accepted_earlier = GENERATE(false, true);
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{1, 2}, {}, {}, {1, 2}, {3, 0}});
        Vector<InnerIdType> forward(allocator.get());
        forward = {3, 0};
        if (accepted_earlier) {
            graph->InsertNeighborsById(3, Vector<InnerIdType>(allocator.get()));
        }
        link_back_edges(4, forward, graph, provider, mutexes, allocator.get(), 1.0F, nullptr, true);
        Vector<InnerIdType> row(allocator.get());
        graph->GetNeighbors(0, row);
        REQUIRE(row.size() == 2);
        CHECK(row[0] == (accepted_earlier ? 2 : 4));
        CHECK(row[1] == 1);
        graph->GetNeighbors(4, row);
        REQUIRE(row.size() == 2);
        CHECK(row[0] == (accepted_earlier ? 3 : 2));
        CHECK(row[1] == 0);
    }

    SECTION("Use a slot freed by pruning before replacing an edge") {
        auto mutexes = std::make_shared<PointsMutex>(5, allocator.get());
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{}, {}, {}, {1, 2}, {3}});
        Vector<InnerIdType> forward(allocator.get());
        forward = {3};
        // From center 3, both 2 and 4 are occluded by 1.
        link_back_edges(4, forward, graph, provider, mutexes, allocator.get(), 1.0F, nullptr, true);
        Vector<InnerIdType> row(allocator.get());
        graph->GetNeighbors(3, row);
        REQUIRE(row.size() == 2);
        CHECK(row[0] == 1);
        CHECK(row[1] == 4);
        graph->GetNeighbors(4, row);
        CHECK(row == forward);
    }

    SECTION("link_back_edges rejects self-connection and oversized neighbor lists") {
        auto mutexes = std::make_shared<EmptyMutex>();
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{}, {2, 3, 4}, {}, {}, {}});

        Vector<InnerIdType> self_target(allocator.get());
        self_target.push_back(0);
        REQUIRE_THROWS_AS(
            link_back_edges(0, self_target, graph, provider, mutexes, allocator.get(), 1.0F),
            VsagException);

        Vector<InnerIdType> oversized_target(allocator.get());
        oversized_target.push_back(1);
        REQUIRE_THROWS_AS(
            link_back_edges(0, oversized_target, graph, provider, mutexes, allocator.get(), 1.0F),
            VsagException);
    }
}

TEST_CASE("Optimistic reverse edge linking via VSAG_OPTIMISTIC_EDGE",
          "[ut][pruning_strategy][optimistic_edge_child]") {
    const char* env = std::getenv("VSAG_OPTIMISTIC_EDGE");
    if (env == nullptr || env[0] != '1') {
#ifdef __linux__
        std::vector<std::string> env_storage;
        bool replaced = false;
        if (environ != nullptr) {
            for (char** cur = environ; *cur != nullptr; ++cur) {
                std::string entry(*cur);
                if (entry.rfind("VSAG_OPTIMISTIC_EDGE=", 0) == 0) {
                    env_storage.emplace_back("VSAG_OPTIMISTIC_EDGE=1");
                    replaced = true;
                } else {
                    env_storage.emplace_back(std::move(entry));
                }
            }
        }
        if (not replaced) {
            env_storage.emplace_back("VSAG_OPTIMISTIC_EDGE=1");
        }
        std::vector<char*> envp;
        envp.reserve(env_storage.size() + 1);
        for (auto& entry : env_storage) {
            envp.push_back(entry.data());
        }
        envp.push_back(nullptr);

        std::string exe_arg = "/proc/self/exe";
        std::string filter_arg = "[optimistic_edge_child]";
        char* argv[] = {exe_arg.data(), filter_arg.data(), nullptr};
        pid_t pid = -1;
        const int spawn_rc =
            posix_spawn(&pid, exe_arg.c_str(), nullptr, nullptr, argv, envp.data());
        REQUIRE(spawn_rc == 0);
        int status = 0;
        pid_t wait_rc = -1;
        do {
            wait_rc = waitpid(pid, &status, 0);
        } while (wait_rc == -1 && errno == EINTR);
        REQUIRE(wait_rc == pid);
        REQUIRE(WIFEXITED(status));
        REQUIRE(WEXITSTATUS(status) == 0);
#else
        SKIP("requires Linux /proc/self/exe");
#endif
        return;
    }

    auto allocator = Engine::CreateDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.dim_ = 4;

    auto flatten_param = std::make_shared<FlattenDataCellParameter>();
    flatten_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flatten_param->io_parameter = std::make_shared<MemoryIOParameter>();
    auto flatten = FlattenInterface::MakeInstance(flatten_param, common);

    std::vector<std::vector<float>> vecs = {
        {0.0F, 0.0F, 0.0F, 0.0F},
        {1.0F, 0.0F, 0.0F, 0.0F},
        {0.0F, 2.0F, 0.0F, 0.0F},
        {0.0F, 0.0F, 3.0F, 0.0F},
        {0.0F, 0.0F, 0.0F, 4.0F},
    };
    std::vector<float> flat_data;
    for (const auto& v : vecs) {
        flat_data.insert(flat_data.end(), v.begin(), v.end());
    }
    flatten->Train(flat_data.data(), vecs.size());
    flatten->BatchInsertVector(flat_data.data(), vecs.size());
    const FlattenDistanceProvider provider(flatten, nullptr);
    auto mutexes = std::make_shared<PointsMutex>(vecs.size(), allocator.get());

    // 1. Oversized snapshot throws.
    {
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{}, {2, 3, 4}, {}, {}, {}});
        Vector<InnerIdType> targets(allocator.get());
        targets.push_back(1);
        REQUIRE_THROWS_AS(
            link_back_edges(0, targets, graph, provider, mutexes, allocator.get(), 1.0F),
            VsagException);
    }

    // 2. Cheap append happy path.
    {
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{}, {2}, {}, {}, {}});
        Vector<InnerIdType> targets(allocator.get());
        targets.push_back(1);
        link_back_edges(0, targets, graph, provider, mutexes, allocator.get(), 1.0F);
        Vector<InnerIdType> out(allocator.get());
        graph->GetNeighbors(1, out);
        REQUIRE(out.size() == 2);
    }

    // 3. Cheap append stale-snapshot fallback to locked_update().
    {
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{}, {2}, {}, {}, {}});
        graph->SetNextReadMutation(1, {2, 3});
        Vector<InnerIdType> targets(allocator.get());
        targets.push_back(1);
        link_back_edges(0, targets, graph, provider, mutexes, allocator.get(), 1.0F);
        Vector<InnerIdType> out(allocator.get());
        graph->GetNeighbors(1, out);
        REQUIRE(out.size() <= 2);
        REQUIRE(not out.empty());
    }

    // 4. Full-list prune happy path (phase 2 + phase 3 commit).
    {
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{}, {2, 3}, {}, {}, {}});
        Vector<InnerIdType> targets(allocator.get());
        targets.push_back(1);
        link_back_edges(0, targets, graph, provider, mutexes, allocator.get(), 1.0F);
        Vector<InnerIdType> out(allocator.get());
        graph->GetNeighbors(1, out);
        REQUIRE(out.size() <= 2);
        REQUIRE(not out.empty());
    }

    // 5. Full-list prune stale-snapshot fallback to locked_update().
    {
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{}, {2, 3}, {}, {}, {}});
        graph->SetNextReadMutation(1, {2, 4});
        Vector<InnerIdType> targets(allocator.get());
        targets.push_back(1);
        link_back_edges(0, targets, graph, provider, mutexes, allocator.get(), 1.0F);
        Vector<InnerIdType> out(allocator.get());
        graph->GetNeighbors(1, out);
        REQUIRE(out.size() <= 2);
        REQUIRE(not out.empty());
    }

    // A validated full row rejects 4. Commit the splice and preserve 0 -> 2 via 4.
    {
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{1, 2}, {}, {}, {}, {0}});
        Vector<InnerIdType> forward(allocator.get());
        forward = {0};
        link_back_edges(4, forward, graph, provider, mutexes, allocator.get(), 1.0F, nullptr, true);
        Vector<InnerIdType> row(allocator.get());
        graph->GetNeighbors(0, row);
        REQUIRE(row == Vector<InnerIdType>({4, 1}, allocator.get()));
        graph->GetNeighbors(4, row);
        REQUIRE(row == Vector<InnerIdType>({0, 2}, allocator.get()));
    }

    // The snapshot at 1 accepts 3, but its replacement keeps only 0 after pruning.
    // Counting the stale acceptance would leave 3 without an incoming edge.
    {
        auto graph = std::make_shared<MutatingTestGraph>(
            2, std::vector<std::vector<InnerIdType>>{{}, {2, 4}, {}, {1}, {}});
        graph->SetNextReadMutation(1, {0, 2});
        Vector<InnerIdType> forward(allocator.get());
        forward = {1};
        link_back_edges(3, forward, graph, provider, mutexes, allocator.get(), 1.0F, nullptr, true);
        Vector<InnerIdType> row(allocator.get());
        graph->GetNeighbors(1, row);
        REQUIRE(row == Vector<InnerIdType>({0, 3}, allocator.get()));
        graph->GetNeighbors(3, row);
        REQUIRE(row == forward);
    }
}

}  // namespace vsag
