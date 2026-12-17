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

#include "pipnn_graph_builder.h"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "algorithm/build_cache.h"
#include "datacell/flatten_interface.h"
#include "datacell/graph_interface.h"
#include "datacell/graph_interface_parameter.h"
#include "half_vector.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index_common_param.h"
#include "pipnn_build_cache.h"
#include "pipnn_cng_pruning.h"
#include "pipnn_incremental.h"
#include "simd/bf16_simd.h"
#include "simd/fp32_simd.h"
#include "unittest.h"
#include "utils/float_utils.h"
#include "utils/half_input.h"
#include "vsag_exception.h"

namespace {

class RejectSecondSubmissionPool : public vsag::ThreadPool {
public:
    std::promise<void> rejected;
    std::shared_ptr<std::packaged_task<void()>> pending;

    std::future<void>
    Enqueue(std::function<void()> task) override {
        if (pending != nullptr) {
            rejected.set_value();
            throw std::runtime_error("injected PiPNN submission failure");
        }
        pending = std::make_shared<std::packaged_task<void()>>(std::move(task));
        return pending->get_future();
    }

    void
    WaitUntilEmpty() override {
    }

    void
    SetQueueSizeLimit(uint64_t) override {
    }

    void
    SetPoolSize(uint64_t) override {
    }
};

vsag::IndexCommonParam
MakeCommonParam(uint64_t dimensions,
                vsag::MetricType metric = vsag::MetricType::METRIC_TYPE_L2SQR) {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = static_cast<int64_t>(dimensions);
    common_param.metric_ = metric;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    return common_param;
}

std::vector<float>
MakeVectors(uint64_t count, uint64_t dimensions) {
    std::vector<float> vectors(count * dimensions);
    for (uint64_t point = 0; point < count; ++point) {
        for (uint64_t dim = 0; dim < dimensions; ++dim) {
            vectors[point * dimensions + dim] = std::sin(static_cast<float>(point * 17 + dim * 3)) +
                                                static_cast<float>(point) * 0.01F;
        }
    }
    return vectors;
}

vsag::Vector<const float*>
MakeRows(const std::vector<float>& vectors,
         const vsag::Vector<vsag::InnerIdType>& ids,
         uint64_t dimensions,
         vsag::Allocator* allocator) {
    vsag::Vector<const float*> rows(allocator);
    rows.reserve(ids.size());
    for (const auto id : ids) {
        rows.emplace_back(vectors.data() + static_cast<uint64_t>(id) * dimensions);
    }
    return rows;
}

vsag::GraphInterfacePtr
MakeGraph(const vsag::IndexCommonParam& common_param,
          uint64_t count,
          uint64_t max_degree,
          bool support_duplicate = false) {
    const auto graph_json = vsag::JsonType::Parse(fmt::format(
        R"({{"io_params": {{"type": "block_memory_io"}}, "max_degree": {}, "init_capacity": {}, "support_duplicate": {}}})",
        max_degree,
        std::max<uint64_t>(count, 1),
        support_duplicate));
    const auto graph_param = vsag::GraphInterfaceParameter::GetGraphParameterByJson(
        vsag::GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT, graph_json);
    auto graph = vsag::GraphInterface::MakeInstance(graph_param, common_param);
    graph->Resize(static_cast<vsag::InnerIdType>(std::max<uint64_t>(count, 1)));
    return graph;
}

void
RequireGraphInvariants(const vsag::GraphInterfacePtr& graph,
                       const vsag::Vector<vsag::InnerIdType>& ids,
                       uint64_t max_degree,
                       vsag::Allocator* allocator,
                       bool require_neighbors = true) {
    std::set<vsag::InnerIdType> valid(ids.begin(), ids.end());
    for (const auto id : ids) {
        vsag::Vector<vsag::InnerIdType> neighbors(allocator);
        graph->GetNeighbors(id, neighbors);
        REQUIRE(neighbors.size() <= max_degree);
        REQUIRE(std::set<vsag::InnerIdType>(neighbors.begin(), neighbors.end()).size() ==
                neighbors.size());
        for (const auto neighbor : neighbors) {
            REQUIRE(neighbor != id);
            REQUIRE(valid.find(neighbor) != valid.end());
        }
        if (require_neighbors && ids.size() > 1) {
            REQUIRE_FALSE(neighbors.empty());
        }
    }
}

}  // namespace

TEST_CASE("PiPNN drains accepted workers when task submission fails",
          "[ut][pipnn][submission_failure]") {
    auto common = MakeCommonParam(4);
    auto graph = MakeGraph(common, 512, 16);
    auto vectors = MakeVectors(512, 4);
    vsag::Vector<vsag::InnerIdType> ids(common.allocator_.get());
    for (vsag::InnerIdType id = 0; id < 512; ++id) {
        ids.emplace_back(id);
    }
    auto rows = MakeRows(vectors, ids, 4, common.allocator_.get());
    auto pool = std::make_shared<RejectSecondSubmissionPool>();
    auto rejected = pool->rejected.get_future();
    vsag::SafeThreadPool safe_pool(pool);
    vsag::PiPNNGraphBuilder builder({}, 4, common.metric_, common.allocator_.get(), &safe_pool, 2);
    auto build = std::async(std::launch::async, [&]() {
        try {
            builder.Build(graph, ids, rows);
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string{};
    });
    rejected.wait();
    // Keep the accepted task pending: Build must not unwind its captured state yet.
    const bool returned_early =
        build.wait_for(std::chrono::milliseconds(100)) == std::future_status::ready;
    if (not returned_early) {
        (*pool->pending)();
    }
    // On the buggy path, discard the callback instead of executing dangling references.
    CHECK(build.get() == "injected PiPNN submission failure");
    CHECK_FALSE(returned_early);
}

TEST_CASE("PiPNN graph builder preserves adjacency invariants and determinism", "[ut][pipnn]") {
    constexpr uint64_t dimensions = 8;
    constexpr uint64_t count = 40;
    constexpr uint64_t max_degree = 8;
    auto common_param = MakeCommonParam(dimensions);
    auto vectors = MakeVectors(count, dimensions);

    vsag::Vector<vsag::InnerIdType> ids(common_param.allocator_.get());
    for (uint64_t id = 0; id < count; id += 2) {
        ids.emplace_back(static_cast<vsag::InnerIdType>(id));
    }
    auto rows = MakeRows(vectors, ids, dimensions, common_param.allocator_.get());

    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = 6;
    parameter.min_leaf_size = 2;
    parameter.leader_sample_rate = 0.25F;
    parameter.fanout = {2, 1};
    parameter.reservoir_size = 16;

    auto first = MakeGraph(common_param, count, max_degree);
    auto second = MakeGraph(common_param, count, max_degree);
    vsag::PiPNNGraphBuilder builder(
        parameter, dimensions, common_param.metric_, common_param.allocator_.get());
    builder.Build(first, ids, rows);
    builder.Build(second, ids, rows);

    RequireGraphInvariants(first, ids, max_degree, common_param.allocator_.get());
    for (const auto id : ids) {
        vsag::Vector<vsag::InnerIdType> first_neighbors(common_param.allocator_.get());
        vsag::Vector<vsag::InnerIdType> second_neighbors(common_param.allocator_.get());
        first->GetNeighbors(id, first_neighbors);
        second->GetNeighbors(id, second_neighbors);
        REQUIRE(first_neighbors == second_neighbors);
    }
}

TEST_CASE("PiPNN graph builder writes an empty row for one point", "[ut][pipnn]") {
    constexpr uint64_t dimensions = 4;
    auto common_param = MakeCommonParam(dimensions);
    auto vectors = MakeVectors(1, dimensions);
    auto graph = MakeGraph(common_param, 1, 4);
    vsag::Vector<vsag::InnerIdType> ids(common_param.allocator_.get());
    ids.emplace_back(0);
    auto rows = MakeRows(vectors, ids, dimensions, common_param.allocator_.get());

    vsag::PiPNNGraphBuilder({}, dimensions, common_param.metric_, common_param.allocator_.get())
        .Build(graph, ids, rows);

    vsag::Vector<vsag::InnerIdType> neighbors(common_param.allocator_.get());
    graph->GetNeighbors(0, neighbors);
    REQUIRE(neighbors.empty());
}

TEST_CASE("PiPNN adaptive zero step preserves original adjacency", "[ut][pipnn][pipnn_adaptive]") {
    const uint64_t dimensions = GENERATE(8, 960);
    constexpr uint64_t count = 80;
    auto common = MakeCommonParam(dimensions);
    auto vectors = MakeVectors(count, dimensions);
    vsag::Vector<vsag::InnerIdType> ids(common.allocator_.get());
    for (uint32_t id = 0; id < count; ++id) {
        ids.emplace_back(id);
    }
    const auto rows = MakeRows(vectors, ids, dimensions, common.allocator_.get());
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.alpha = 1.2F;
    parameter.max_leaf_size = 12;
    parameter.min_leaf_size = 4;
    auto baseline = MakeGraph(common, count, 8);
    auto zero_step = MakeGraph(common, count, 8);
    auto adaptive = MakeGraph(common, count, 8);
    vsag::PiPNNGraphBuilder(parameter, dimensions, common.metric_, common.allocator_.get())
        .Build(baseline, ids, rows);
    parameter.adaptive_pruning = true;
    parameter.adaptive_pruning_adjust_step = 0;
    vsag::PiPNNGraphBuilder(parameter, dimensions, common.metric_, common.allocator_.get())
        .Build(zero_step, ids, rows);
    parameter.adaptive_pruning_adjust_step = 0.06F;
    vsag::PiPNNGraphBuilder(parameter, dimensions, common.metric_, common.allocator_.get())
        .Build(adaptive, ids, rows);
    RequireGraphInvariants(adaptive, ids, 8, common.allocator_.get());
    for (const auto id : ids) {
        vsag::Vector<vsag::InnerIdType> first(common.allocator_.get()),
            second(common.allocator_.get());
        baseline->GetNeighbors(id, first);
        zero_step->GetNeighbors(id, second);
        REQUIRE(first == second);
    }
    REQUIRE_THROWS(vsag::PiPNNGraphBuilder(
        parameter, dimensions, vsag::MetricType::METRIC_TYPE_IP, common.allocator_.get()));
}

TEST_CASE("PiPNN graph builder runs overlapping leaves in parallel",
          "[ut][pipnn][pipnn_adaptive]") {
    const bool adaptive_pruning = GENERATE(false, true);
    constexpr uint64_t dimensions = 8;
    constexpr uint64_t count = 96;
    constexpr uint64_t max_degree = 8;
    auto common_param = MakeCommonParam(dimensions);
    auto vectors = MakeVectors(count, dimensions);
    vsag::Vector<vsag::InnerIdType> ids(common_param.allocator_.get());
    for (uint64_t id = 0; id < count; ++id) {
        ids.emplace_back(static_cast<vsag::InnerIdType>(id));
    }
    auto rows = MakeRows(vectors, ids, dimensions, common_param.allocator_.get());
    auto serial = MakeGraph(common_param, count, max_degree);
    auto first = MakeGraph(common_param, count, max_degree);
    auto second = MakeGraph(common_param, count, max_degree);

    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = 12;
    parameter.min_leaf_size = 3;
    parameter.leader_sample_rate = 0.25F;
    parameter.fanout = {3, 2};
    parameter.reservoir_size = 16;
    parameter.alpha = 1.2F;
    parameter.adaptive_pruning = adaptive_pruning;
    vsag::PiPNNGraphBuilder(
        parameter, dimensions, common_param.metric_, common_param.allocator_.get())
        .Build(serial, ids, rows);
    auto thread_pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    thread_pool->SetPoolSize(4);
    vsag::PiPNNGraphBuilder builder(parameter,
                                    dimensions,
                                    common_param.metric_,
                                    common_param.allocator_.get(),
                                    thread_pool.get(),
                                    4);
    builder.Build(first, ids, rows);
    builder.Build(second, ids, rows);

    RequireGraphInvariants(first, ids, max_degree, common_param.allocator_.get());
    for (const auto id : ids) {
        vsag::Vector<vsag::InnerIdType> serial_neighbors(common_param.allocator_.get());
        vsag::Vector<vsag::InnerIdType> first_neighbors(common_param.allocator_.get());
        vsag::Vector<vsag::InnerIdType> second_neighbors(common_param.allocator_.get());
        serial->GetNeighbors(id, serial_neighbors);
        first->GetNeighbors(id, first_neighbors);
        second->GetNeighbors(id, second_neighbors);
        REQUIRE(serial_neighbors == first_neighbors);
        REQUIRE(first_neighbors == second_neighbors);
    }
}

TEST_CASE("PiPNN keeps identical vectors reachable across fallback leaves", "[ut][pipnn]") {
    constexpr uint64_t dimensions = 4;
    constexpr uint64_t max_leaf_size = 8;
    constexpr uint64_t count = max_leaf_size + 1;
    constexpr uint64_t max_degree = 4;
    auto common_param = MakeCommonParam(dimensions);
    std::vector<float> vectors(count * dimensions, 1.0F);
    vsag::Vector<vsag::InnerIdType> ids(common_param.allocator_.get());
    for (uint64_t id = 0; id < count; ++id) {
        ids.emplace_back(static_cast<vsag::InnerIdType>(id));
    }
    auto rows = MakeRows(vectors, ids, dimensions, common_param.allocator_.get());
    auto graph = MakeGraph(common_param, count, max_degree);

    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = max_leaf_size;
    parameter.min_leaf_size = 2;
    parameter.leader_sample_rate = 0.25F;
    parameter.fanout = {2, 1};
    parameter.hash_plane_count = 3;
    parameter.reservoir_size = 8;
    vsag::PiPNNGraphBuilder(
        parameter, dimensions, common_param.metric_, common_param.allocator_.get())
        .Build(graph, ids, rows);

    RequireGraphInvariants(graph, ids, max_degree, common_param.allocator_.get());
    std::set<vsag::InnerIdType> visited{ids.front()};
    std::vector<vsag::InnerIdType> pending{ids.front()};
    for (uint64_t cursor = 0; cursor < pending.size(); ++cursor) {
        vsag::Vector<vsag::InnerIdType> neighbors(common_param.allocator_.get());
        graph->GetNeighbors(pending[cursor], neighbors);
        for (const auto neighbor : neighbors) {
            if (visited.emplace(neighbor).second) {
                pending.emplace_back(neighbor);
            }
        }
    }
    REQUIRE(visited.size() == count);
}

TEST_CASE("PiPNN terminates partitioning for a dominant near-duplicate cluster", "[ut][pipnn]") {
    constexpr uint64_t dimensions = 4;
    constexpr uint64_t count = 2049;
    constexpr uint64_t max_degree = 8;
    auto common_param = MakeCommonParam(dimensions);
    std::vector<float> vectors(count * dimensions, 1.0F);
    for (uint64_t point = 0; point < count; ++point) {
        const float perturbation = static_cast<float>(point % 97) * 1e-7F;
        vectors[point * dimensions + point % dimensions] += perturbation;
    }
    for (uint64_t point = count * 9 / 10; point < count; ++point) {
        vectors[point * dimensions] += static_cast<float>(point) * 0.01F;
    }

    vsag::Vector<vsag::InnerIdType> ids(common_param.allocator_.get());
    for (uint64_t id = 0; id < count; ++id) {
        ids.emplace_back(static_cast<vsag::InnerIdType>(id));
    }
    auto rows = MakeRows(vectors, ids, dimensions, common_param.allocator_.get());
    auto graph = MakeGraph(common_param, count, max_degree);

    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = 32;
    parameter.min_leaf_size = 2;
    parameter.leader_sample_rate = 0.001F;
    parameter.fanout = {2, 1};
    parameter.reservoir_size = 16;
    vsag::PiPNNGraphBuilder(
        parameter, dimensions, common_param.metric_, common_param.allocator_.get())
        .Build(graph, ids, rows);

    RequireGraphInvariants(graph, ids, max_degree, common_param.allocator_.get());
}

TEST_CASE("PiPNN registers exact duplicate rows instead of building duplicate vertices",
          "[ut][pipnn][duplicate]") {
    constexpr uint64_t dimensions = 4;
    constexpr uint64_t count = 6;
    auto common_param = MakeCommonParam(dimensions);
    auto vectors = MakeVectors(count, dimensions);
    std::copy(vectors.begin() + dimensions,
              vectors.begin() + 2 * dimensions,
              vectors.begin() + 4 * dimensions);
    std::copy(vectors.begin() + dimensions,
              vectors.begin() + 2 * dimensions,
              vectors.begin() + 5 * dimensions);
    vsag::Vector<vsag::InnerIdType> ids(common_param.allocator_.get());
    for (uint64_t id = 0; id < count; ++id) {
        ids.emplace_back(static_cast<vsag::InnerIdType>(id));
    }
    auto rows = MakeRows(vectors, ids, dimensions, common_param.allocator_.get());
    auto graph = MakeGraph(common_param, count, 4, true);

    vsag::PiPNNGraphBuilder({}, dimensions, common_param.metric_, common_param.allocator_.get())
        .Build(graph, ids, rows);

    REQUIRE(graph->GetGroupId(4) == 1);
    REQUIRE(graph->GetGroupId(5) == 1);
    auto duplicates = graph->GetDuplicateIds(1);
    std::sort(duplicates.begin(), duplicates.end());
    REQUIRE(duplicates == std::vector<vsag::InnerIdType>{4, 5});
    REQUIRE(graph->TotalCount() == 4);
}

TEST_CASE("PiPNN L2 threshold groups against final representatives before building edges",
          "[ut][pipnn][duplicate]") {
    constexpr uint64_t dimensions = 2;
    const bool enabled = GENERATE(false, true);
    const float threshold = GENERATE(0.0F, 0.25F);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    const bool near =
        enabled and threshold > 0.0F and metric == vsag::MetricType::METRIC_TYPE_L2SQR;
    auto common = MakeCommonParam(dimensions);
    auto* allocator = common.allocator_.get();
    // Keep the first coordinate constant and large to exercise cancellation in the
    // norm-dot formula. IDs 2 and 3 are exact copies; 1--2--4 is a threshold chain.
    std::vector<float> vectors{10000, 8, 10000, 0, 10000, 0.5, 10000, 0.5, 10000, 1};
    vsag::Vector<vsag::InnerIdType> ids({3, 4, 1, 2, 0}, allocator);
    auto rows = MakeRows(vectors, ids, dimensions, allocator);
    auto graph = MakeGraph(common, vectors.size() / dimensions, 4, enabled);
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.duplicate_distance_threshold = threshold;
    if (near) {
        parameter.cng_reverse = GENERATE(false, true);
    }
    vsag::PiPNNGraphBuilder(parameter, dimensions, metric, allocator).Build(graph, ids, rows);

    // TotalCount is the high-water mark, not the number of populated rows.
    REQUIRE(graph->GetDuplicateIds(1).size() == (near ? 2 : 0));
    REQUIRE(graph->GetGroupId(4) == 4);
    if (enabled) {
        REQUIRE(graph->GetGroupId(2) == (near ? 1 : 2));
        REQUIRE(graph->GetGroupId(3) == (near ? 1 : 2));
    }
    if (near) {
        vsag::Vector<vsag::InnerIdType> neighbors(allocator);
        graph->GetNeighbors(4, neighbors);
        REQUIRE(std::find(neighbors.begin(), neighbors.end(), 1) != neighbors.end());
        REQUIRE(std::find(neighbors.begin(), neighbors.end(), 2) == neighbors.end());
        REQUIRE(std::find(neighbors.begin(), neighbors.end(), 3) == neighbors.end());
    }
}

TEST_CASE("PiPNN graph builder validates structural parameters", "[ut][pipnn]") {
    vsag::PiPNNGraphBuilderParameter parameter;
    REQUIRE_NOTHROW(parameter.Validate(32));

    SECTION("leaf size below two") {
        parameter.max_leaf_size = 1;
        parameter.min_leaf_size = 1;
        REQUIRE_THROWS(parameter.Validate(32));
    }
    SECTION("zero min leaf size") {
        parameter.min_leaf_size = 0;
        REQUIRE_THROWS(parameter.Validate(32));
    }
    SECTION("min leaf size exceeds max") {
        parameter.min_leaf_size = parameter.max_leaf_size + 1;
        REQUIRE_THROWS(parameter.Validate(32));
    }
    SECTION("empty fanout") {
        parameter.fanout.clear();
        REQUIRE_THROWS(parameter.Validate(32));
    }
    SECTION("zero leaf neighbor count") {
        parameter.leaf_neighbor_count = 0;
        REQUIRE_THROWS(parameter.Validate(32));
    }
    SECTION("hash count uses the coincident marker bit") {
        parameter.hash_plane_count = 16;
        REQUIRE_THROWS(parameter.Validate(32));
    }
    SECTION("zero graph degree") {
        REQUIRE_THROWS(parameter.Validate(0));
    }
}

TEST_CASE("PiPNN graph builder applies all supported metrics", "[ut][pipnn][metric]") {
    constexpr uint64_t dimensions = 2;
    constexpr uint64_t count = 3;
    const std::vector<float> vectors = {1.0F, 0.0F, 2.0F, 0.0F, 0.8F, 0.6F};

    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    auto common_param = MakeCommonParam(dimensions, metric);
    vsag::Vector<vsag::InnerIdType> ids(common_param.allocator_.get());
    ids = {0, 1, 2};
    auto rows = MakeRows(vectors, ids, dimensions, common_param.allocator_.get());
    auto graph = MakeGraph(common_param, count, 1);

    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.leaf_neighbor_count = count - 1;
    vsag::PiPNNGraphBuilder(parameter, dimensions, metric, common_param.allocator_.get())
        .Build(graph, ids, rows);

    vsag::Vector<vsag::InnerIdType> neighbors(common_param.allocator_.get());
    graph->GetNeighbors(0, neighbors);
    REQUIRE(neighbors.size() == 1);
    const auto expected = metric == vsag::MetricType::METRIC_TYPE_L2SQR ? 2 : 1;
    REQUIRE(neighbors.front() == expected);
}

TEST_CASE("PiPNN builds a connected L2 graph with a sane average degree", "[ut][pipnn][l2]") {
    // Guards the squared-L2 branch of `distance_from_dot`, which converts a dot product with
    // `norms[lhs] + norms[rhs] - 2 * dot`. If that term is lost (observed with optimized builds
    // on some toolchains, where the `2.0F` constant did not survive the BLAS calls it was live
    // across), every pair distance collapses to `norms[lhs] + norms[rhs]`, leaf candidates
    // degenerate to id-adjacent ties, and the graph shatters into tiny components with an
    // average degree of exactly one. Keep this check structural so it also fails in optimized
    // builds, not only in debug.
    constexpr uint64_t dimensions = 128;
    constexpr uint64_t count = 600;
    constexpr uint64_t max_degree = 32;
    auto common_param = MakeCommonParam(dimensions);
    auto vectors = MakeVectors(count, dimensions);
    vsag::Vector<vsag::InnerIdType> ids(common_param.allocator_.get());
    ids.reserve(count);
    for (uint64_t id = 0; id < count; ++id) {
        ids.emplace_back(static_cast<vsag::InnerIdType>(id));
    }
    auto rows = MakeRows(vectors, ids, dimensions, common_param.allocator_.get());
    auto graph = MakeGraph(common_param, count, max_degree);
    vsag::PiPNNGraphBuilder({}, dimensions, common_param.metric_, common_param.allocator_.get())
        .Build(graph, ids, rows);

    uint64_t degree_sum = 0;
    uint64_t isolated = 0;
    for (const auto id : ids) {
        const auto size = graph->GetNeighborSize(id);
        degree_sum += size;
        isolated += size == 0 ? 1 : 0;
    }
    REQUIRE(isolated == 0);
    REQUIRE(degree_sum >= 2 * count);

    std::vector<char> visited(count, 0);
    std::vector<vsag::InnerIdType> stack{ids.front()};
    visited[ids.front()] = 1;
    uint64_t reached = 0;
    while (not stack.empty()) {
        const auto current = stack.back();
        stack.pop_back();
        ++reached;
        vsag::Vector<vsag::InnerIdType> neighbors(common_param.allocator_.get());
        graph->GetNeighbors(current, neighbors);
        for (const auto neighbor : neighbors) {
            if (visited[neighbor] == 0) {
                visited[neighbor] = 1;
                stack.emplace_back(neighbor);
            }
        }
    }
    REQUIRE(reached == count);
}

TEST_CASE("PiPNN pruning scratch does not retain neighbors from another source",
          "[ut][pipnn][pipnn_adaptive]") {
    const uint64_t count = GENERATE(1, 2, 65, 129);
    const bool adaptive = GENERATE(false, true);
    const uint64_t threads = GENERATE(1, 4);
    CAPTURE(count, adaptive, threads);
    auto common = MakeCommonParam(4);
    std::vector<float> vectors(count * 4, 1.0F);
    vsag::Vector<vsag::InnerIdType> ids(common.allocator_.get());
    vsag::Vector<const float*> rows(common.allocator_.get());
    for (uint64_t point = 0; point < count; ++point) {
        ids.emplace_back(static_cast<vsag::InnerIdType>((count - point) * 3));
        rows.emplace_back(vectors.data() + point * 4);
    }
    auto graph = MakeGraph(common, count * 3 + 1, 8);
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = 256;
    parameter.leaf_neighbor_count = 255;
    parameter.reservoir_size = 256;
    parameter.adaptive_pruning = adaptive;
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(threads);
    vsag::PiPNNGraphBuilder(
        parameter, 4, common.metric_, common.allocator_.get(), pool.get(), threads)
        .Build(graph, ids, rows);
    for (const auto source : ids) {
        vsag::Vector<vsag::InnerIdType> expected(common.allocator_.get());
        for (const auto target : ids) {
            if (target != source) {
                expected.emplace_back(target);
            }
        }
        // Coincident points have zero distance, so robust pruning retains the first
        // max_degree candidates in distance / ID-gap / ID order.
        std::sort(expected.begin(), expected.end(), [source](auto lhs, auto rhs) {
            const auto gap = [source](auto target) {
                return source > target ? source - target : target - source;
            };
            return gap(lhs) != gap(rhs) ? gap(lhs) < gap(rhs) : lhs < rhs;
        });
        expected.resize(std::min<uint64_t>(8, expected.size()));
        vsag::Vector<vsag::InnerIdType> actual(common.allocator_.get());
        graph->GetNeighbors(source, actual);
        REQUIRE(actual == expected);
    }
}

TEST_CASE("PiPNN small leaf candidates match exhaustive directed selection", "[ut][pipnn]") {
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    // Exercise partial/full 32-candidate prefilter blocks, including the K=5 seed offset.
    const uint64_t count =
        GENERATE(2, 6, 7, 17, 18, 31, 32, 33, 36, 37, 38, 63, 64, 65, 96, 127, 128, 129);
    const uint64_t requested = GENERATE(1, 2, 3, 4, 5, 10, 15, 16, 17);
    const bool coincident = GENERATE(false, true);
    CAPTURE(metric, count, requested, coincident);
    auto common = MakeCommonParam(1, metric);
    auto* allocator = common.allocator_.get();
    std::vector<float> values(count);
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    vsag::Vector<const float*> rows(allocator);
    for (uint64_t i = 0; i < count; ++i) {
        values[i] = coincident ? 1.0F : static_cast<float>(static_cast<int>(i * 7 % 23) - 11);
        ids.emplace_back(static_cast<vsag::InnerIdType>((count - i) * 3));
        rows.emplace_back(&values[i]);
    }
    const auto distance = [&](uint64_t lhs, uint64_t rhs) {
        const float delta = values[lhs] - values[rhs];
        return metric == vsag::MetricType::METRIC_TYPE_L2SQR ? delta * delta
                                                             : 1.0F - values[lhs] * values[rhs];
    };
    const auto gap = [&](uint64_t source, uint64_t target) {
        return ids[source] > ids[target] ? ids[source] - ids[target] : ids[target] - ids[source];
    };
    // Exhaustive directed full sorting is independent of the symmetric TopK scan.
    std::vector<std::vector<bool>> proposed(count, std::vector<bool>(count));
    for (uint64_t source = 0; source < count; ++source) {
        std::vector<uint64_t> targets;
        for (uint64_t target = 0; target < count; ++target) {
            if (source != target) {
                targets.emplace_back(target);
            }
        }
        std::sort(targets.begin(), targets.end(), [&](auto lhs, auto rhs) {
            return std::make_tuple(distance(source, lhs), gap(source, lhs), ids[lhs]) <
                   std::make_tuple(distance(source, rhs), gap(source, rhs), ids[rhs]);
        });
        for (uint64_t selected = 0; selected < std::min(requested, count - 1); ++selected) {
            const auto target = targets[selected];
            proposed[source][target] = proposed[target][source] = true;
        }
    }
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = 256;
    parameter.min_leaf_size = 1;
    parameter.leaf_neighbor_count = requested;
    parameter.reservoir_size = count;
    parameter.alpha = 1.2F;
    auto graph = MakeGraph(common, count * 3 + 1, 8);
    vsag::PiPNNGraphBuilder(parameter, 1, metric, allocator).Build(graph, ids, rows);
    for (uint64_t source = 0; source < count; ++source) {
        const auto quantized = [&](uint64_t target) {
            return vsag::generic::BF16ToFloat(vsag::generic::FloatToBF16(distance(source, target)));
        };
        // In one dimension, all non-coincident relative projections form exactly
        // two hash buckets (left/right), independent of hyperplane signs. Equal
        // coordinates carry the coincident flag and are retained individually.
        std::vector<uint64_t> candidates;
        for (const int direction : {-1, 0, 1}) {
            std::vector<uint64_t> bucket;
            for (uint64_t target = 0; target < count; ++target) {
                const int side =
                    (values[target] > values[source]) - (values[target] < values[source]);
                if (proposed[source][target] && side == direction) {
                    bucket.emplace_back(target);
                }
            }
            if (direction != 0 && !bucket.empty()) {
                const auto best =
                    *std::min_element(bucket.begin(), bucket.end(), [&](auto a, auto b) {
                        return std::make_pair(quantized(a), ids[a]) <
                               std::make_pair(quantized(b), ids[b]);
                    });
                bucket = {best};
            }
            candidates.insert(candidates.end(), bucket.begin(), bucket.end());
        }
        std::sort(candidates.begin(), candidates.end(), [&](auto lhs, auto rhs) {
            return std::make_tuple(quantized(lhs), gap(source, lhs), ids[lhs]) <
                   std::make_tuple(quantized(rhs), gap(source, rhs), ids[rhs]);
        });
        std::vector<uint64_t> selected;
        vsag::Vector<vsag::InnerIdType> expected(allocator), actual(allocator);
        for (const auto candidate : candidates) {
            if (std::none_of(selected.begin(), selected.end(), [&](auto neighbor) {
                    return parameter.alpha * distance(neighbor, candidate) < quantized(candidate);
                })) {
                selected.emplace_back(candidate);
                expected.emplace_back(ids[candidate]);
                if (expected.size() == 8) {
                    break;
                }
            }
        }
        graph->GetNeighbors(ids[source], actual);
        REQUIRE(actual == expected);
    }
}

TEST_CASE("PiPNN partition TopK preserves serial and parallel graphs", "[ut][pipnn]") {
    const uint64_t count = GENERATE(512, 4096);
    const uint64_t fanout = GENERATE(1, 2, 10, 17);
    CAPTURE(count, fanout);
    constexpr uint64_t dimensions = 8;
    auto common = MakeCommonParam(dimensions);
    auto* allocator = common.allocator_.get();
    std::vector<float> vectors((count * 2 + 1) * dimensions);
    std::mt19937 random(123);
    for (auto& value : vectors) {
        value = static_cast<float>(static_cast<int>(random() % 64) - 32);
    }
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    for (uint64_t point = 0; point < count; ++point) {
        ids.emplace_back(static_cast<vsag::InnerIdType>((count - point) * 2));
    }
    auto rows = MakeRows(vectors, ids, dimensions, allocator);
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = 256;
    parameter.min_leaf_size = 1;
    parameter.leader_sample_rate = 0.125F;
    parameter.fanout = {fanout, 1};
    parameter.reservoir_size = 16;
    auto serial = MakeGraph(common, count * 2 + 1, 8);
    auto parallel = MakeGraph(common, count * 2 + 1, 8);
    vsag::PiPNNGraphBuilder(parameter, dimensions, common.metric_, allocator)
        .Build(serial, ids, rows);
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(12);
    vsag::PiPNNGraphBuilder(parameter, dimensions, common.metric_, allocator, pool.get(), 12)
        .Build(parallel, ids, rows);
    // min_leaf_size=1 intentionally permits singleton leaves with empty rows.
    RequireGraphInvariants(parallel, ids, 8, allocator, false);
    for (const auto id : ids) {
        vsag::Vector<vsag::InnerIdType> expected(allocator), actual(allocator);
        serial->GetNeighbors(id, expected);
        parallel->GetNeighbors(id, actual);
        REQUIRE(actual == expected);
    }
}

namespace {
uint16_t
EncodeHalf(float value, vsag::pipnn_half::Format format) {
    return format == vsag::pipnn_half::Format::FP16 ? vsag::generic::FloatToFP16(value)
                                                    : vsag::generic::FloatToBF16(value);
}

// Independent reference: generic::FP16ToFloat does not decode IEEE subnormals.
double
ReferenceHalf(uint16_t value, vsag::pipnn_half::Format format) {
    if (format == vsag::pipnn_half::Format::FP16) {
        return vsag::half_input::FP16ToFloat(value);
    }
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float decoded;
    std::memcpy(&decoded, &bits, sizeof(decoded));
    return decoded;
}

uint32_t
FloatBits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void
RequireHalfDot(float actual,
               const uint16_t* a,
               const uint16_t* b,
               uint64_t dim,
               vsag::pipnn_half::Format format) {
    double expected = 0.0, magnitude = 0.0;
    for (uint64_t k = 0; k < dim; ++k) {
        const double product = ReferenceHalf(a[k], format) * ReferenceHalf(b[k], format);
        expected += product;
        magnitude += std::abs(product);
    }
    // SIMD/FMA reduction order need not match double scalar accumulation.
    REQUIRE(std::abs(static_cast<double>(actual) - expected) <= 2e-5 * std::max(1.0, magnitude));
}
}  // namespace

TEST_CASE("PiPNN half decode preserves IEEE bits including exceptional values",
          "[ut][pipnn][half]") {
    using vsag::pipnn_half::Format;
    const std::vector<std::pair<uint16_t, uint32_t>> fp16 = {{0x0000, 0x00000000},
                                                             {0x8000, 0x80000000},
                                                             {0x0001, 0x33800000},
                                                             {0x8001, 0xb3800000},
                                                             {0x03ff, 0x387fc000},
                                                             {0x0400, 0x38800000},
                                                             {0x3c00, 0x3f800000},
                                                             {0x7bff, 0x477fe000},
                                                             {0x7c00, 0x7f800000},
                                                             {0xfc00, 0xff800000},
                                                             {0x7e01, 0x7fc02000},
                                                             {0xfe01, 0xffc02000},
                                                             {0x7c01, 0x7f802000}};
    for (const auto& [input, expected] : fp16) {
        CAPTURE(input);
        REQUIRE(FloatBits(vsag::pipnn_half::Decode(input, Format::FP16)) == expected);
    }
    for (const uint16_t input : {0x0000,
                                 0x8000,
                                 0x0001,
                                 0x8001,
                                 0x007f,
                                 0x0080,
                                 0x3f80,
                                 0x7f7f,
                                 0x7f80,
                                 0xff80,
                                 0x7fc1,
                                 0xffc1,
                                 0x7f81}) {
        CAPTURE(input);
        REQUIRE(FloatBits(vsag::pipnn_half::Decode(input, Format::BF16)) ==
                (static_cast<uint32_t>(input) << 16));
    }
}

TEST_CASE("PiPNN bulk half decode matches scalar bits for every raw pattern",
          "[ut][pipnn][half][decode_row]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    constexpr uint64_t count = 65536;
    std::vector<uint16_t> input(count + 1);
    std::vector<float> actual(count + 2, -123.0F);
    std::vector<float> scalar(count + 2, -123.0F);
    // Offset by one element to exercise non-SIMD-aligned input and output.
    for (uint64_t k = 0; k < count; ++k) {
        input[k + 1] = static_cast<uint16_t>(k);
    }
    vsag::pipnn_half::DecodeRow(input.data() + 1, actual.data() + 1, count, format);
    if (format == Format::FP16) {
        vsag::pipnn_half::detail::DecodeRowScalar<Format::FP16>(
            input.data() + 1, scalar.data() + 1, count);
    } else {
        vsag::pipnn_half::detail::DecodeRowScalar<Format::BF16>(
            input.data() + 1, scalar.data() + 1, count);
    }
    for (uint64_t k = 0; k < count; ++k) {
        CAPTURE(k, static_cast<int>(format));
        const auto expected = FloatBits(vsag::pipnn_half::Decode(input[k + 1], format));
        REQUIRE(FloatBits(actual[k + 1]) == expected);
        REQUIRE(FloatBits(scalar[k + 1]) == expected);
    }
    REQUIRE(actual.front() == -123.0F);
    REQUIRE(actual.back() == -123.0F);
    REQUIRE(scalar.front() == -123.0F);
    REQUIRE(scalar.back() == -123.0F);
}

TEST_CASE("PiPNN bulk half decode respects unaligned row bounds and every SIMD tail",
          "[ut][pipnn][half][decode_row]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    const uint64_t offset = GENERATE(1, 3, 7);
    // Sizes straddle multiple vector boundaries, with every possible tail length.
    for (uint64_t dim = 0; dim <= 33; ++dim) {
        CAPTURE(dim, offset, static_cast<int>(format));
        // Input ends exactly at the row end: ASan can detect tail overreads.
        std::vector<uint16_t> input(offset + dim);
        std::vector<float> output(offset + dim + 1, -123.0F);
        const uint16_t patterns[] = {0x0000,
                                     0x8000,
                                     0x0001,
                                     0x8001,
                                     0x03ff,
                                     0x0400,
                                     0x7bff,
                                     0x7c00,
                                     0xfc00,
                                     0x7c01,
                                     0xfc01,
                                     0x7e01,
                                     0x7f80,
                                     0xff80,
                                     0x7f81,
                                     0xff81,
                                     0x007f,
                                     0x0080};
        // Rotate exceptional values through each vector and scalar-tail position.
        for (uint64_t rotation = 0; rotation < 18; ++rotation) {
            CAPTURE(rotation);
            for (uint64_t k = 0; k < dim; ++k) {
                input[offset + k] = patterns[(k + rotation) % 18];
            }
            vsag::pipnn_half::DecodeRow(input.data() + offset, output.data() + offset, dim, format);
            for (uint64_t k = 0; k < dim; ++k) {
                REQUIRE(FloatBits(output[offset + k]) ==
                        FloatBits(vsag::pipnn_half::Decode(input[offset + k], format)));
            }
            for (uint64_t k = 0; k < offset; ++k) {
                REQUIRE(output[k] == -123.0F);
            }
            REQUIRE(output.back() == -123.0F);
        }
    }
    vsag::pipnn_half::DecodeRow(nullptr, nullptr, 0, format);
}

TEST_CASE("PiPNN half decode preserves sNaN bits without raising invalid",
          "[ut][pipnn][half][decode_row]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    const uint64_t dim = GENERATE(1, 7, 8, 9, 15, 16, 17);
    const uint16_t snan = format == Format::FP16 ? 0x7c01 : 0x7f81;
    const uint16_t negative_snan = format == Format::FP16 ? 0xfc01 : 0xff81;
    for (uint64_t position = 0; position < dim; ++position) {
        CAPTURE(dim, position, static_cast<int>(format));
        std::vector<uint16_t> input(dim + 1, 0);
        std::vector<float> scalar(dim + 2, -123.0F);
        std::vector<float> dispatched(dim + 2, -123.0F);
        input[position + 1] = position % 2 == 0 ? snan : negative_snan;
        std::fenv_t saved;
        const int held = std::feholdexcept(&saved);
        REQUIRE(held == 0);
        if (format == Format::FP16) {
            vsag::pipnn_half::detail::DecodeRowScalar<Format::FP16>(
                input.data() + 1, scalar.data() + 1, dim);
        } else {
            vsag::pipnn_half::detail::DecodeRowScalar<Format::BF16>(
                input.data() + 1, scalar.data() + 1, dim);
        }
        const int scalar_invalid = std::fetestexcept(FE_INVALID);
        std::feclearexcept(FE_ALL_EXCEPT);
        vsag::pipnn_half::DecodeRow(input.data() + 1, dispatched.data() + 1, dim, format);
        const int dispatch_invalid = std::fetestexcept(FE_INVALID);
        const int restored = std::fesetenv(&saved);
        REQUIRE(restored == 0);
        REQUIRE(scalar_invalid == 0);
        REQUIRE(dispatch_invalid == 0);
        for (uint64_t k = 0; k < dim; ++k) {
            REQUIRE(FloatBits(dispatched[k + 1]) == FloatBits(scalar[k + 1]));
        }
        REQUIRE(FloatBits(dispatched[position + 1]) ==
                (format == Format::FP16
                     ? (static_cast<uint32_t>(input[position + 1] & 0x8000U) << 16) | 0x7f802000U
                     : static_cast<uint32_t>(input[position + 1]) << 16));
        REQUIRE(dispatched.front() == -123.0F);
        REQUIRE(dispatched.back() == -123.0F);
    }
}

TEST_CASE("PiPNN half preparation scalar and dispatch agree at vector boundaries",
          "[ut][pipnn][half]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    const uint64_t dim = GENERATE(0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33);
    CAPTURE(dim, static_cast<int>(format));
    std::vector<uint16_t> input(dim + 1);
    std::vector<float> plane(dim + 1);
    for (uint64_t k = 0; k < dim; ++k) {
        input[k + 1] = EncodeHalf(static_cast<float>(static_cast<int>(k % 9) - 4) / 4.0F, format);
        plane[k + 1] = static_cast<float>(static_cast<int>(k % 7) - 3) / 8.0F;
    }
    for (const bool square : {false, true}) {
        CAPTURE(square);
        const float* b = square ? nullptr : plane.data() + 1;
        const float scalar =
            vsag::pipnn_half::detail::PreparationScalar(input.data() + 1, b, dim, format);
        const float dispatched = vsag::pipnn_half::Preparation(input.data() + 1, b, dim, format);
        REQUIRE(FloatBits(dispatched) == FloatBits(scalar));
    }
}

TEST_CASE("PiPNN preparation matches reference for varied finite inputs",
          "[ut][pipnn][half][preparation]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    std::mt19937 rng(0x19ac723u);
    // Non-power-of-two FP32 planes and mixed signs exercise rounding and cancellation.
    std::uniform_real_distribution<float> half_values(-32.0F, 32.0F);
    std::uniform_real_distribution<float> plane_values(-8.0F, 8.0F);
    for (uint64_t dim = 0; dim <= 127; ++dim) {
        std::vector<uint16_t> input(dim + 1);
        std::vector<float> plane(dim + 1);
        for (uint64_t i = 0; i < dim; ++i) {
            input[i + 1] = EncodeHalf(half_values(rng), format);
            plane[i + 1] = plane_values(rng);
        }
        for (const bool square : {false, true}) {
            CAPTURE(dim, square, static_cast<int>(format));
            const float* b = square ? nullptr : plane.data() + 1;
            double reference = 0.0;
            double magnitude = 0.0;
            for (uint64_t i = 0; i < dim; ++i) {
                const double value = ReferenceHalf(input[i + 1], format);
                const double product = value * (square ? value : static_cast<double>(b[i]));
                reference += product;
                magnitude += std::abs(product);
            }
            // Absolute products give a useful bound even when projections cancel.
            // Allow for rounded products and up to dim additions in either reduction.
            const double tolerance = (dim + 2) * std::numeric_limits<float>::epsilon() * magnitude;
            const float scalar =
                vsag::pipnn_half::detail::PreparationScalar(input.data() + 1, b, dim, format);
            const float dispatched =
                vsag::pipnn_half::Preparation(input.data() + 1, b, dim, format);
            CAPTURE(reference, magnitude, tolerance, scalar, dispatched);
            REQUIRE(std::abs(static_cast<double>(scalar) - reference) <= tolerance);
            REQUIRE(std::abs(static_cast<double>(dispatched) - reference) <= tolerance);
        }
    }
}

TEST_CASE("PiPNN half vector arithmetic handles unaligned rows and SIMD tails",
          "[ut][pipnn][half]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    const uint64_t dim = GENERATE(0, 1, 3, 4, 5, 7, 8, 9, 17, 127, 512);
    const uint64_t m = GENERATE(1, 3, 5);
    const uint64_t n = GENERATE(1, 3, 5);
    CAPTURE(format, dim, m, n);
    const uint64_t as = dim + 3, bs = dim + 5;
    // One-element offsets exercise unaligned loads; nonzero padding poisons overreads.
    std::vector<uint16_t> a(1 + m * as, EncodeHalf(13.0F, format));
    std::vector<uint16_t> b(1 + n * bs, EncodeHalf(-11.0F, format));
    for (uint64_t i = 0; i < m; ++i) {
        for (uint64_t k = 0; k < dim; ++k) {
            a[1 + i * as + k] = EncodeHalf(
                static_cast<float>(static_cast<int>((i * 13 + k * 7) % 41) - 20) / 13.0F, format);
        }
    }
    for (uint64_t j = 0; j < n; ++j) {
        for (uint64_t k = 0; k < dim; ++k) {
            b[1 + j * bs + k] = EncodeHalf(
                static_cast<float>(static_cast<int>((j * 17 + k * 11) % 47) - 23) / 17.0F, format);
        }
    }
    const auto original_a = a, original_b = b;
    for (uint64_t i = 0; i < m; ++i) {
        for (uint64_t j = 0; j < n; ++j) {
            const auto* ar = a.data() + 1 + i * as;
            const auto* br = b.data() + 1 + j * bs;
            RequireHalfDot(vsag::pipnn_half::Dot(ar, br, dim, format), ar, br, dim, format);
        }
        const auto* ar = a.data() + 1 + i * as;
        RequireHalfDot(
            vsag::pipnn_half::Preparation(ar, nullptr, dim, format), ar, ar, dim, format);
    }
    REQUIRE(a == original_a);
    REQUIRE(b == original_b);
    REQUIRE(vsag::pipnn_half::Dot(nullptr, nullptr, 0, format) == 0.0F);
    REQUIRE(vsag::pipnn_half::Preparation(nullptr, nullptr, 0, format) == 0.0F);
}

TEST_CASE("PiPNN mixed preparation retains unquantized FP32 projection planes",
          "[ut][pipnn][half]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    const uint64_t dim = GENERATE(0, 1, 3, 4, 5, 7, 8, 9, 17, 127, 512);
    CAPTURE(format, dim);
    std::vector<uint16_t> input(dim + 1, EncodeHalf(1.0F, format));
    std::vector<float> plane(dim + 1, 1.00313F);
    double expected = 0.0, quantized = 0.0;
    for (uint64_t k = 0; k < dim; ++k) {
        expected += ReferenceHalf(input[k], format) * static_cast<double>(plane[k]);
        quantized +=
            ReferenceHalf(input[k], format) * ReferenceHalf(EncodeHalf(plane[k], format), format);
    }
    const float actual = vsag::pipnn_half::Preparation(input.data(), plane.data(), dim, format);
    REQUIRE(std::abs(static_cast<double>(actual) - expected) <= 2e-6 * std::max(1.0, expected));
    if (dim != 0) {
        REQUIRE(std::abs(expected - quantized) > 1e-4 * dim);
        REQUIRE(std::abs(static_cast<double>(actual) - expected) <
                std::abs(static_cast<double>(actual) - quantized));
    }
}

TEST_CASE("PiPNN borrowed half builder preserves metric nearest neighbors",
          "[ut][pipnn][half][metric]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    auto common = MakeCommonParam(2, metric);
    common.data_type_ =
        format == Format::FP16 ? vsag::DataTypes::DATA_TYPE_FP16 : vsag::DataTypes::DATA_TYPE_BF16;
    vsag::Vector<vsag::InnerIdType> ids(common.allocator_.get());
    ids = {11, 3, 19};
    // Row positions match the subset sequence, not these sparse nonmonotonic IDs.
    const std::vector<float> values = {1.0F, 0.0F, 2.0F, 0.0F, 0.8F, 0.6F};
    std::vector<uint16_t> codes;
    for (const auto value : values) {
        codes.emplace_back(EncodeHalf(value, format));
    }
    vsag::Vector<const uint16_t*> rows(common.allocator_.get());
    for (uint64_t i = 0; i < ids.size(); ++i) {
        rows.emplace_back(codes.data() + i * 2);
    }
    auto graph = MakeGraph(common, 20, 1);
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.leaf_neighbor_count = 2;
    vsag::PiPNNGraphBuilder(parameter, 2, metric, common.allocator_.get())
        .Build(graph, ids, rows, common.data_type_);
    RequireGraphInvariants(graph, ids, 1, common.allocator_.get());
    vsag::Vector<vsag::InnerIdType> neighbors(common.allocator_.get());
    graph->GetNeighbors(ids.front(), neighbors);
    REQUIRE(neighbors.front() == (metric == vsag::MetricType::METRIC_TYPE_L2SQR ? ids[2] : ids[1]));
}

TEST_CASE("PiPNN borrowed half builder covers small and normal leaves with subset rows",
          "[ut][pipnn][half]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    const uint64_t requested = GENERATE(5, 17);
    const bool partition = GENERATE(false, true);
    CAPTURE(format, metric, requested, partition);
    constexpr uint64_t dim = 17, count = 65, max_degree = 12;
    auto common = MakeCommonParam(dim, metric);
    auto* allocator = common.allocator_.get();
    common.data_type_ =
        format == Format::FP16 ? vsag::DataTypes::DATA_TYPE_FP16 : vsag::DataTypes::DATA_TYPE_BF16;
    const auto input = MakeVectors(count + 7, dim);
    std::vector<uint16_t> codes((count + 7) * (dim + 3), EncodeHalf(23.0F, format));
    std::vector<float> decoded(count * dim);
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    vsag::Vector<const uint16_t*> half_rows(allocator);
    vsag::Vector<const float*> float_rows(allocator);
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t storage_row = (i * 23 + 5) % (count + 7);
        ids.emplace_back(static_cast<vsag::InnerIdType>((count - i) * 3));
        auto* row = codes.data() + storage_row * (dim + 3) + 1;
        for (uint64_t k = 0; k < dim; ++k) {
            row[k] = EncodeHalf(input[storage_row * dim + k], format);
            decoded[i * dim + k] = static_cast<float>(ReferenceHalf(row[k], format));
        }
        half_rows.emplace_back(row);
        float_rows.emplace_back(decoded.data() + i * dim);
    }
    const auto original_codes = codes;
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = partition ? 24 : 128;
    parameter.min_leaf_size = 4;
    parameter.leader_sample_rate = 0.25F;
    parameter.fanout = {2, 1};
    parameter.leaf_neighbor_count = requested;
    parameter.reservoir_size = 64;
    parameter.alpha = 1.2F;
    auto native = MakeGraph(common, count * 3 + 1, max_degree);
    auto reference = MakeGraph(common, count * 3 + 1, max_degree);
    vsag::PiPNNGraphBuilder builder(parameter, dim, metric, allocator);
    builder.Build(native, ids, half_rows, common.data_type_);
    builder.Build(reference, ids, float_rows);
    RequireGraphInvariants(native, ids, max_degree, allocator);
    REQUIRE(codes == original_codes);
    const auto distance = [&](uint64_t lhs, uint64_t rhs) {
        double dot = 0.0, l2 = 0.0, an = 0.0, bn = 0.0;
        for (uint64_t k = 0; k < dim; ++k) {
            const double a = decoded[lhs * dim + k], b = decoded[rhs * dim + k];
            dot += a * b;
            l2 += (a - b) * (a - b);
            an += a * a;
            bn += b * b;
        }
        if (metric == vsag::MetricType::METRIC_TYPE_L2SQR) {
            return l2;
        }
        return metric == vsag::MetricType::METRIC_TYPE_COSINE ? 1.0 - dot / std::sqrt(an * bn)
                                                              : 1.0 - dot;
    };
    const auto quality = [&](const vsag::GraphInterfacePtr& graph) {
        double total = 0.0;
        for (uint64_t i = 0; i < count; ++i) {
            vsag::Vector<vsag::InnerIdType> neighbors(allocator);
            graph->GetNeighbors(ids[i], neighbors);
            REQUIRE_FALSE(neighbors.empty());
            double best = std::numeric_limits<double>::max();
            for (const auto neighbor : neighbors) {
                const auto position = std::find(ids.begin(), ids.end(), neighbor);
                REQUIRE(position != ids.end());
                best = std::min(best, distance(i, static_cast<uint64_t>(position - ids.begin())));
            }
            total += best;
        }
        return total / count;
    };
    // BLAS and native SIMD reducers can choose different near-tied candidates.
    // Compare geometric quality rather than exact floating-point adjacency.
    const double expected = quality(reference);
    REQUIRE(quality(native) <= expected + 0.1 * (1.0 + std::abs(expected)));
}

TEST_CASE("PiPNN borrowed half duplicate mapping uses first bitwise representative",
          "[ut][pipnn][half][duplicate]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    constexpr uint64_t dim = 9;
    auto common = MakeCommonParam(dim);
    common.data_type_ =
        format == Format::FP16 ? vsag::DataTypes::DATA_TYPE_FP16 : vsag::DataTypes::DATA_TYPE_BF16;
    vsag::Vector<vsag::InnerIdType> ids(common.allocator_.get());
    ids = {17, 3, 29, 8, 23, 11};
    const auto input = MakeVectors(ids.size(), dim);
    std::vector<uint16_t> codes(ids.size() * dim);
    for (uint64_t i = 0; i < codes.size(); ++i) {
        codes[i] = EncodeHalf(input[i], format);
    }
    std::copy_n(codes.data() + dim, dim, codes.data() + 4 * dim);
    std::copy_n(codes.data() + dim, dim, codes.data() + 5 * dim);
    // Numerically identical rows with opposite signed-zero bits are NOT exact
    // code duplicates. Deduplication must compare original half bytes.
    codes[2 * dim] = 0x0000;
    std::copy_n(codes.data() + 2 * dim, dim, codes.data() + 3 * dim);
    codes[3 * dim] = 0x8000;
    vsag::Vector<const uint16_t*> rows(common.allocator_.get());
    for (uint64_t i = 0; i < ids.size(); ++i) {
        rows.emplace_back(codes.data() + i * dim);
    }
    auto graph = MakeGraph(common, 30, 4, true);
    vsag::PiPNNGraphBuilder({}, dim, common.metric_, common.allocator_.get())
        .Build(graph, ids, rows, common.data_type_);
    REQUIRE(graph->GetGroupId(ids[4]) == ids[1]);
    REQUIRE(graph->GetGroupId(ids[5]) == ids[1]);
    auto duplicates = graph->GetDuplicateIds(ids[1]);
    std::sort(duplicates.begin(), duplicates.end());
    REQUIRE(duplicates == std::vector<vsag::InnerIdType>{11, 23});
    // TotalCount is the highest populated internal ID plus one, not a live-node count.
    REQUIRE(graph->TotalCount() == 30);
    REQUIRE(graph->GetGroupId(ids[2]) != graph->GetGroupId(ids[3]));
    vsag::Vector<vsag::InnerIdType> representatives(common.allocator_.get());
    representatives = {17, 3, 29, 8};
    RequireGraphInvariants(graph, representatives, 4, common.allocator_.get());
}

TEST_CASE("PiPNN half arithmetic decodes finite subnormal operands in vector and tail lanes",
          "[ut][pipnn][half]") {
    using vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    const uint64_t dim = GENERATE(1, 7, 8, 9, 17);
    CAPTURE(format, dim);
    // Scaling by the largest finite code makes a lost subnormal observable with
    // an absolute tolerance, without overflowing any FP32 product or reduction.
    std::vector<uint16_t> a(dim, 0x0001);
    std::vector<uint16_t> b(dim, format == Format::FP16 ? 0x7bff : 0x7f7f);
    const double expected = dim * ReferenceHalf(a[0], format) * ReferenceHalf(b[0], format);
    const auto require_close = [&](float actual) {
        REQUIRE(std::abs(static_cast<double>(actual) - expected) <= expected * 2e-5);
    };
    require_close(vsag::pipnn_half::Dot(a.data(), b.data(), dim, format));
    // The projection plane stays FP32, including large values outside half range.
    std::vector<float> plane(dim, static_cast<float>(ReferenceHalf(b[0], format)));
    require_close(vsag::pipnn_half::Preparation(a.data(), plane.data(), dim, format));
}

TEST_CASE("PiPNN L2 threshold groups native FP16 and BF16 rows", "[ut][pipnn][duplicate]") {
    using Format = vsag::pipnn_half::Format;
    const auto format = GENERATE(Format::FP16, Format::BF16);
    CAPTURE(format);
    constexpr uint64_t dim = 2;
    auto common = MakeCommonParam(dim);
    common.data_type_ =
        format == Format::FP16 ? vsag::DataTypes::DATA_TYPE_FP16 : vsag::DataTypes::DATA_TYPE_BF16;
    auto* allocator = common.allocator_.get();
    vsag::Vector<vsag::InnerIdType> ids({2, 0, 1, 3}, allocator);
    // ID 1 is exactly at the squared threshold from ID 0. ID 2 is only within
    // the threshold of ID 1, and ID 3 falls outside the first-coordinate window.
    const std::array<float, 8> values{8, -1, 8, -2, 8, -1.5F, 9, -2};
    std::array<uint16_t, values.size()> codes{};
    std::transform(values.begin(), values.end(), codes.begin(), [&](float value) {
        return EncodeHalf(value, format);
    });
    vsag::Vector<const uint16_t*> rows(allocator);
    for (size_t i = 0; i < ids.size(); ++i) {
        rows.push_back(codes.data() + i * dim);
    }
    auto graph = MakeGraph(common, ids.size(), 3, true);
    vsag::PiPNNGraphBuilderParameter param;
    param.duplicate_distance_threshold = 0.25F;
    vsag::PiPNNGraphBuilder(param, dim, common.metric_, allocator)
        .Build(graph, ids, rows, common.data_type_);
    REQUIRE(graph->GetDuplicateIds(0).size() == 1);
    REQUIRE(graph->GetGroupId(1) == 0);
    REQUIRE(graph->GetGroupId(2) == 2);
    REQUIRE(graph->GetGroupId(3) == 3);
}

TEST_CASE("PiPNN typed Build validation parity", "[ut][pipnn][typed_build]") {
    const auto dtype = GENERATE(vsag::DataTypes::DATA_TYPE_FLOAT,
                                vsag::DataTypes::DATA_TYPE_FP16,
                                vsag::DataTypes::DATA_TYPE_BF16);
    const bool support_duplicate = GENERATE(false, true);
    const bool ordered_ids = GENERATE(false, true);
    CAPTURE(dtype, support_duplicate, ordered_ids);
    constexpr uint64_t dim = 4;
    auto common = MakeCommonParam(dim);
    common.data_type_ = dtype;
    auto* allocator = common.allocator_.get();
    vsag::PiPNNGraphBuilder builder({}, dim, common.metric_, allocator);
    // Exact integer values make the same rows representable in all three dtypes.
    const std::vector<float> values{1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4};
    std::vector<uint16_t> codes(values.size());
    if (dtype != vsag::DataTypes::DATA_TYPE_FLOAT) {
        const auto format = dtype == vsag::DataTypes::DATA_TYPE_FP16
                                ? vsag::pipnn_half::Format::FP16
                                : vsag::pipnn_half::Format::BF16;
        for (uint64_t i = 0; i < values.size(); ++i) {
            codes[i] = EncodeHalf(values[i], format);
        }
    }
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    if (ordered_ids) {
        ids = {3, 11, 17};
    } else {
        ids = {17, 3, 11};
    }
    vsag::Vector<const float*> float_rows(allocator);
    vsag::Vector<const uint16_t*> half_rows(allocator);
    for (uint64_t i = 0; i < ids.size(); ++i) {
        float_rows.emplace_back(values.data() + i * dim);
        half_rows.emplace_back(codes.data() + i * dim);
    }
    const auto build = [&](const vsag::GraphInterfacePtr& graph) {
        if (dtype == vsag::DataTypes::DATA_TYPE_FLOAT) {
            builder.Build(graph, ids, float_rows);
        } else {
            builder.Build(graph, ids, half_rows, dtype);
        }
    };
    const auto require_error = [&](const vsag::GraphInterfacePtr& graph,
                                   const std::string& message) {
        bool threw = false;
        try {
            build(graph);
        } catch (const vsag::VsagException& error) {
            threw = true;
            REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(std::string(error.what()).find(message) != std::string::npos);
        }
        REQUIRE(threw);
    };
    auto graph = MakeGraph(common, 18, 4, support_duplicate);
    SECTION("null graph") {
        require_error(nullptr, "PiPNN graph must not be null");
    }
    SECTION("row count mismatch") {
        float_rows.pop_back();
        half_rows.pop_back();
        require_error(graph, "PiPNN IDs and rows must have equal sizes");
    }
    SECTION("duplicate IDs") {
        ids[1] = ids[0];
        require_error(graph, "PiPNN input IDs must be unique");
    }
    SECTION("null row") {
        float_rows[1] = nullptr;
        half_rows[1] = nullptr;
        require_error(graph, "PiPNN input rows must not be null");
    }
    SECTION("ID outside capacity") {
        ids[1] = graph->MaxCapacity();
        require_error(graph, "PiPNN input ID is outside the graph capacity");
    }
    SECTION("noncontiguous positional rows and exact duplicates") {
        build(graph);
        if (support_duplicate) {
            // The tracker canonicalizes a duplicate cycle to its minimum ID,
            // independently of the first positional row used to build the graph.
            const auto group_id = std::min(ids[0], ids[2]);
            REQUIRE(graph->GetGroupId(ids[0]) == group_id);
            REQUIRE(graph->GetGroupId(ids[2]) == group_id);
            REQUIRE(graph->GetGroupId(ids[1]) == ids[1]);
            REQUIRE(graph->GetDuplicateIds(ids[0]) == std::vector<vsag::InnerIdType>{ids[2]});
            REQUIRE(graph->GetDuplicateIds(ids[2]) == std::vector<vsag::InnerIdType>{ids[0]});
            vsag::Vector<vsag::InnerIdType> representatives(allocator);
            representatives = {ids[0], ids[1]};
            RequireGraphInvariants(graph, representatives, 4, allocator);
        } else {
            RequireGraphInvariants(graph, ids, 4, allocator);
        }
    }
    SECTION("empty input") {
        ids.clear();
        float_rows.clear();
        half_rows.clear();
        REQUIRE_NOTHROW(build(graph));
    }
}

TEST_CASE("PiPNN half Build rejects unsupported dtype before graph validation",
          "[ut][pipnn][typed_build]") {
    auto common = MakeCommonParam(4);
    vsag::Vector<vsag::InnerIdType> ids(common.allocator_.get());
    vsag::Vector<const uint16_t*> rows(common.allocator_.get());
    vsag::PiPNNGraphBuilder builder({}, 4, common.metric_, common.allocator_.get());
    const auto dtype = GENERATE(vsag::DataTypes::DATA_TYPE_FLOAT,
                                vsag::DataTypes::DATA_TYPE_INT8,
                                vsag::DataTypes::DATA_TYPE_SPARSE);
    bool threw = false;
    try {
        builder.Build(nullptr, ids, rows, dtype);
    } catch (const vsag::VsagException& error) {
        threw = true;
        REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(std::string(error.what()).find("PiPNN native half rows require FP16 or BF16") !=
                std::string::npos);
    }
    REQUIRE(threw);
}

TEST_CASE("PiPNN final graph reuse matches full pruning with stable graph IDs",
          "[ut][pipnn_cache]") {
    const auto mode = GENERATE(0, 1, 2, 3);
    const auto metric = mode == 1   ? vsag::MetricType::METRIC_TYPE_IP
                        : mode == 2 ? vsag::MetricType::METRIC_TYPE_COSINE
                                    : vsag::MetricType::METRIC_TYPE_L2SQR;
    auto common = MakeCommonParam(8, metric);
    auto* allocator = common.allocator_.get();
    auto vectors = MakeVectors(160, 8);
    std::mt19937 generator(42);
    std::normal_distribution<float> distribution;
    for (auto& value : vectors) {
        value = distribution(generator);
    }
    vsag::Vector<vsag::InnerIdType> original_ids(allocator);
    std::vector<std::string> original_sources;
    for (uint32_t id = 0; id < 128; ++id) {
        original_ids.push_back(id);
        original_sources.push_back("source-" + std::to_string(id));
    }
    auto original_rows = MakeRows(vectors, original_ids, 8, allocator);
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.adaptive_pruning = mode == 3;
    parameter.reservoir_size = 32;
    parameter.leaf_neighbor_count = 16;
    parameter.min_leaf_size = 1;
    vsag::PiPNNGraphBuilder builder(parameter, 8, metric, allocator);
    auto original = MakeGraph(common, 160, 8);
    std::shared_ptr<vsag::PiPNNBuildCache> snapshot;
    builder.Build(original, original_ids, original_rows, &original_sources, nullptr, &snapshot);
    REQUIRE(snapshot != nullptr);
    REQUIRE(snapshot->targets.get_allocator().allocator_ == allocator);
    REQUIRE(snapshot->distances.get_allocator().allocator_ == allocator);
    REQUIRE(snapshot->fingerprints.get_allocator().allocator_ == allocator);
    REQUIRE(snapshot->source_id_bytes.get_allocator().allocator_ == allocator);
    REQUIRE(snapshot->source_id_offsets.get_allocator().allocator_ == allocator);
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    std::vector<std::string> sources;
    for (uint32_t id = 0; id < 128; ++id) {
        if (id % 20 != 0) {
            ids.push_back(id);
        }
    }
    for (uint32_t id = 128; ids.size() < 128; ++id) {
        ids.push_back(id);
    }
    for (const auto id : ids) {
        sources.push_back("source-" + std::to_string(id));
    }
    auto rows = MakeRows(vectors, ids, 8, allocator);
    auto reused = MakeGraph(common, 160, 8);
    auto reference = MakeGraph(common, 160, 8);
    std::shared_ptr<vsag::PiPNNBuildCache> result;
    snapshot->strict_tie_order = true;
    builder.Build(reused, ids, rows, &sources, snapshot.get(), &result);
    if (parameter.adaptive_pruning) {
        REQUIRE(result->reused_graph_rows == 0);
    } else {
        REQUIRE(result->reused_graph_rows > 0);
    }
    snapshot->reuse_final_graph = false;
    builder.Build(reference, ids, rows, &sources, snapshot.get());
    for (const auto id : ids) {
        vsag::Vector<vsag::InnerIdType> actual(allocator), expected(allocator);
        reused->GetNeighbors(id, actual);
        reference->GetNeighbors(id, expected);
        REQUIRE(actual == expected);
    }
    vsag::Vector<vsag::InnerIdType> remapped(allocator);
    for (uint32_t i = 0; i < ids.size(); ++i) {
        remapped.push_back(static_cast<uint32_t>(ids.size()) - i - 1);
    }
    auto remapped_graph = MakeGraph(common, 160, 8);
    auto remapped_reference = MakeGraph(common, 160, 8);
    std::shared_ptr<vsag::PiPNNBuildCache> third;
    result->strict_tie_order = true;
    builder.Build(remapped_graph, remapped, rows, &sources, result.get(), &third);
    result->reuse_final_graph = false;
    builder.Build(remapped_reference, remapped, rows, &sources, result.get());
    for (const auto id : remapped) {
        vsag::Vector<vsag::InnerIdType> actual(allocator), expected(allocator);
        remapped_graph->GetNeighbors(id, actual);
        remapped_reference->GetNeighbors(id, expected);
        REQUIRE(actual == expected);
    }
}

TEST_CASE("PiPNN Add matches brute force on its persisted overlapping leaves", "[ut][pipnn][add]") {
    constexpr uint64_t dim = 8, total = 220;
    auto common = MakeCommonParam(dim);
    auto* alloc = common.allocator_.get();
    const bool sparse = GENERATE(false, true);
    const auto physical = [sparse](uint32_t i) -> uint32_t {
        return sparse ? 2 * (total - 1 - i) + 1 : i;
    };
    auto graph = MakeGraph(common, 2 * total, 8);
    bool appended = false, replaced = false, rejected = false, filtered = false;
    vsag::PiPNNGraphBuilderParameter p;
    p.max_leaf_size = 40;
    p.min_leaf_size = 10;
    p.fanout = {2, 2};
    p.leader_sample_rate = 0.12F;
    p.reservoir_size = GENERATE(8U, 16U);
    p.hash_plane_count = 8;
    p.alpha = 1.2F;
    auto values = MakeVectors(total, dim);
    std::mt19937 generator(291);
    for (auto& x : values) x = static_cast<float>(generator() % 6);
    auto distance = [&](uint32_t a, uint32_t b) {
        float d = 0;
        for (uint64_t j = 0; j < dim; ++j) {
            const auto diff = values[a * dim + j] - values[b * dim + j];
            d += diff * diff;
        }
        return d;
    };
    vsag::PiPNNIncrementalState state;
    // Parallel leaf replay can deliver both ends of the same pair from different leaves.
    // Compare every graph row with the exhaustive oracle for both schedules.
    const auto workers = GENERATE(1U, 4U);
    CAPTURE(workers);
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(workers);
    vsag::PiPNNGraphBuilder builder(p, dim, common.metric_, alloc, pool.get(), workers);
    auto hash = [&](uint32_t u, uint32_t v) {
        unsigned bits = 0;
        for (uint64_t j = 0; j < p.hash_plane_count; ++j) {
            bits |= (state.projections.Row(v)[j] >= state.projections.Row(u)[j]) << j;
        }
        return bits;
    };
    std::vector<std::vector<uint32_t>> prior(total);
    for (auto end : {139U, 140U, 179U, 220U}) {
        auto start = static_cast<uint32_t>(state.ids.size());
        vsag::Vector<vsag::InnerIdType> ids(end - start, 0, alloc);
        vsag::Vector<const float*> rows(alloc);
        for (auto i = start; i < end; ++i) {
            ids[i - start] = physical(i);
            rows.push_back(values.data() + i * dim);
        }
        builder.Update(graph, ids, rows, state);
        std::vector<std::set<uint32_t>> candidates(end);
        auto order = [&](uint32_t u, uint32_t v) {
            return std::make_tuple(
                distance(u, v),
                std::abs(static_cast<int>(physical(u)) - static_cast<int>(physical(v))),
                physical(v));
        };
        for (const auto& leaf : state.leaves) {
            REQUIRE(leaf.points.size() <= p.max_leaf_size);
            for (auto u : leaf.points) {
                auto neighbors = leaf.points;
                neighbors.erase(std::find(neighbors.begin(), neighbors.end(), u));
                std::sort(neighbors.begin(), neighbors.end(), [&](auto a, auto b) {
                    return order(u, a) < order(u, b);
                });
                neighbors.resize(std::min<uint64_t>(p.leaf_neighbor_count, neighbors.size()));
                for (auto v : neighbors) {
                    candidates[u].insert(v);
                    candidates[v].insert(u);
                }
            }
        }
        for (uint32_t u = 0; u < end; ++u) {
            if (u < start) {
                auto& eligible = candidates[u];
                eligible.erase(eligible.begin(), eligible.lower_bound(start));
                eligible.insert(prior[u].begin(), prior[u].end());
            }
            std::map<unsigned, uint32_t> best;
            for (auto v : candidates[u]) {
                auto key = hash(u, v);
                auto it = best.find(key);
                if (it == best.end() ||
                    std::make_pair(distance(u, v), physical(v)) <
                        std::make_pair(distance(u, it->second), physical(it->second)))
                    best[key] = v;
            }
            std::vector<uint32_t> pool;
            for (auto [h, v] : best) pool.push_back(v);
            std::sort(pool.begin(), pool.end(), [&](auto a, auto b) {
                return std::make_pair(distance(u, a), physical(a)) <
                       std::make_pair(distance(u, b), physical(b));
            });
            pool.resize(std::min<uint64_t>(pool.size(), p.reservoir_size));
            std::vector<uint32_t> expected;
            if (u < start) {
                expected = prior[u];
                for (auto v : candidates[u]) {
                    filtered |= v >= start && std::find(pool.begin(), pool.end(), v) == pool.end();
                }
                for (auto v : pool) {
                    if (v < start)
                        continue;
                    if (expected.size() < 8) {
                        expected.push_back(v);
                        appended = true;
                        continue;
                    }
                    auto priority = [&](uint32_t w) {
                        return std::make_tuple(std::popcount(hash(u, w) ^ hash(u, v)),
                                               -distance(u, w),
                                               -static_cast<int>(physical(w)));
                    };
                    auto rival =
                        std::min_element(expected.begin(), expected.end(), [&](auto a, auto b) {
                            return priority(a) < priority(b);
                        });
                    if (distance(u, v) < distance(u, *rival)) {
                        *rival = v;
                        replaced = true;
                    } else {
                        rejected = true;
                    }
                }
            } else {
                std::sort(pool.begin(), pool.end(), [&](auto a, auto b) {
                    return order(u, a) < order(u, b);
                });
                for (auto v : pool) {
                    if (std::none_of(expected.begin(), expected.end(), [&](auto w) {
                            return p.alpha * distance(w, v) < distance(u, v);
                        }))
                        expected.push_back(v);
                    if (expected.size() == 8)
                        break;
                }
            }
            prior[u] = expected;
            vsag::Vector<vsag::InnerIdType> actual(alloc), expected_ids(alloc);
            graph->GetNeighbors(physical(u), actual);
            for (auto v : expected) expected_ids.push_back(physical(v));
            CAPTURE(start, end, u, sparse);
            REQUIRE(actual == expected_ids);
        }
    }
    REQUIRE(appended);
    REQUIRE(replaced);
    REQUIRE(rejected);
    REQUIRE(filtered);
}

TEST_CASE("PiPNN old-point HashPrune uses only current edges and new candidates",
          "[ut][pipnn][add]") {
    auto common = MakeCommonParam(1);
    auto* alloc = common.allocator_.get();
    auto graph = MakeGraph(common, 5, 3);
    vsag::PiPNNGraphBuilder builder({}, 1, common.metric_, alloc);
    vsag::PiPNNIncrementalState state;
    const float x[] = {0, 1, -3, 2, 4};
    vsag::Vector<vsag::InnerIdType> ids(alloc), neighbors(alloc);
    vsag::Vector<const float*> rows(alloc);
    ids = {0, 1, 2};
    rows = {x, x + 1, x + 2};
    builder.Update(graph, ids, rows, state);

    // Point 1 stays in the leaf cache and is closer than 3 in the same
    // relative-hash bucket. Only point 2 is currently an outgoing neighbor.
    neighbors = {2};
    graph->InsertNeighborsById(0, neighbors);
    ids = {3};
    rows = {x + 3};
    builder.Update(graph, ids, rows, state);
    graph->GetNeighbors(0, neighbors);
    vsag::Vector<vsag::InnerIdType> expected(alloc);
    expected = {2, 3};
    REQUIRE(neighbors == expected);

    // Point 3 now occupies that bucket and blocks the farther point 4,
    // even though there is still a free outgoing slot.
    ids = {4};
    rows = {x + 4};
    builder.Update(graph, ids, rows, state);
    graph->GetNeighbors(0, neighbors);
    REQUIRE(neighbors == expected);
}

TEST_CASE("PiPNN old edge survives a tie in the reservoir distance key", "[ut][pipnn][add]") {
    auto common = MakeCommonParam(1);
    auto* alloc = common.allocator_.get();
    auto graph = MakeGraph(common, 20, 1);
    vsag::PiPNNGraphBuilder builder({}, 1, common.metric_, alloc);
    vsag::PiPNNIncrementalState state;
    const float points[] = {0.0F, 1.0004F, 1.0F, 0.5F};
    vsag::Vector<vsag::InnerIdType> ids(alloc), neighbors(alloc);
    vsag::Vector<const float*> rows(alloc);
    ids = {17, 9};
    rows = {points, points + 1};
    builder.Update(graph, ids, rows, state);
    // ID 3 beats 9 in HashPrune's same-bucket distance tie. The incumbent edge to 9
    // still wins the separate one-to-one competition on the equal BF16 keys.
    ids = {3};
    rows = {points + 2};
    builder.Update(graph, ids, rows, state);
    graph->GetNeighbors(17, neighbors);
    REQUIRE(neighbors.size() == 1);
    REQUIRE(neighbors.front() == 9);
    ids = {14};
    rows = {points + 3};
    builder.Update(graph, ids, rows, state);
    graph->GetNeighbors(17, neighbors);
    REQUIRE(neighbors.size() == 1);
    REQUIRE(neighbors.front() == 14);
}

TEST_CASE("PiPNN old-edge competition follows the index metric", "[ut][pipnn][add]") {
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_COSINE,
                                 vsag::MetricType::METRIC_TYPE_IP);
    auto common = MakeCommonParam(2, metric);
    auto* alloc = common.allocator_.get();
    auto graph = MakeGraph(common, 20, 1);
    vsag::PiPNNGraphBuilder builder({}, 2, metric, alloc);
    vsag::PiPNNIncrementalState state;
    const float points[][2] = {{1, 0}, {0, 1}, {1, 0.125F}};
    vsag::Vector<vsag::InnerIdType> ids(alloc), neighbors(alloc);
    vsag::Vector<const float*> rows(alloc);
    ids = {17, 9};
    rows = {points[0], points[1]};
    builder.Update(graph, ids, rows, state);
    ids = {3};
    rows = {points[2]};
    builder.Update(graph, ids, rows, state);
    graph->GetNeighbors(17, neighbors);
    REQUIRE(neighbors.size() == 1);
    REQUIRE(neighbors.front() == 3);
}

TEST_CASE("PiPNN Add keeps old FP32 rows in place and writes the version 1 payload",
          "[ut][pipnn][add]") {
    constexpr uint32_t dim = 33, total = 83;
    auto common = MakeCommonParam(dim);
    auto* alloc = common.allocator_.get();
    auto graph = MakeGraph(common, total, 8);
    vsag::PiPNNIncrementalState state;
    vsag::PiPNNGraphBuilderParameter parameter;
    vsag::PiPNNGraphBuilder builder(parameter, dim, common.metric_, alloc);
    std::mt19937 generator(54);
    std::vector<float> values(total * dim);
    for (auto& v : values) v = static_cast<float>(generator() % 8);
    std::vector<const float*> prior;
    for (uint32_t end : {7U, 8U, 39U, total}) {
        vsag::Vector<vsag::InnerIdType> ids(alloc);
        vsag::Vector<const float*> input(alloc);
        for (uint32_t i = prior.size(); i < end; ++i) {
            ids.push_back(i);
            input.push_back(values.data() + i * dim);
        }
        builder.Update(graph, ids, input, state);
        for (uint32_t i = 0; i < prior.size(); ++i) REQUIRE(state.GetVector(i) == prior[i]);
        for (uint32_t i = prior.size(); i < end; ++i) prior.push_back(state.GetVector(i));

        REQUIRE(state.leaves.size() == 1);
        const auto& leaf = state.leaves.front();
        const auto k = leaf.nearest.Width();
        for (uint32_t u = 0; u < end; ++u) {
            std::vector<std::tuple<float, uint32_t, uint32_t>> expected;
            for (uint32_t v = 0; v < end; ++v) {
                if (u == v)
                    continue;
                float distance = 0;
                for (uint32_t d = 0; d < dim; ++d) {
                    const auto delta = values[u * dim + d] - values[v * dim + d];
                    distance += delta * delta;
                }
                expected.emplace_back(distance, std::max(u, v) - std::min(u, v), v);
            }
            std::sort(expected.begin(), expected.end());
            for (uint32_t j = 0; j < k; ++j) {
                const auto& actual = leaf.Neighbor(u, j);
                REQUIRE(actual.target == std::get<2>(expected[j]));
                REQUIRE(actual.distance == std::get<0>(expected[j]));
            }
        }
    }

    std::stringstream wire;
    vsag::IOStreamWriter writer(wire);
    state.Serialize(writer);
    vsag::IOStreamReader reader(wire);
    std::vector<uint32_t> legacy_ids;
    std::vector<float> legacy_rows;
    vsag::StreamReader::ReadVector(reader, legacy_ids);
    vsag::StreamReader::ReadVector(reader, legacy_rows);
    REQUIRE(legacy_ids == state.ids);
    REQUIRE(legacy_rows == values);

    wire.seekg(0);
    vsag::IOStreamReader input(wire);
    vsag::PiPNNIncrementalState restored;
    restored.Deserialize(
        input, total, dim, parameter.hash_plane_count, graph->MaxCapacity(), alloc);
    const auto* first = restored.GetVector(0);
    restored.ReserveVectors(total * 3, dim, alloc);
    REQUIRE(first == restored.GetVector(0));
    for (uint32_t i = 0; i < total; ++i) {
        REQUIRE(std::memcmp(values.data() + i * dim, restored.GetVector(i), dim * sizeof(float)) ==
                0);
    }
    std::stringstream output;
    vsag::IOStreamWriter restored_writer(output);
    restored.Serialize(restored_writer);
    REQUIRE(output.str() == wire.str());
}

TEST_CASE("PiPNN appends sketches in place and validates sparse IDs after reload",
          "[ut][pipnn][add]") {
    constexpr uint32_t dim = 7, total = 97, capacity = 223;
    auto common = MakeCommonParam(dim);
    auto* alloc = common.allocator_.get();
    auto graph = MakeGraph(common, capacity, 8);
    vsag::PiPNNGraphBuilderParameter p;
    vsag::PiPNNGraphBuilder builder(p, dim, common.metric_, alloc);
    vsag::PiPNNIncrementalState initial, restored;
    auto vectors = MakeVectors(total, dim);
    auto append = [&](auto& state, uint32_t end) {
        vsag::Vector<uint32_t> ids(alloc);
        vsag::Vector<const float*> rows(alloc);
        for (uint32_t i = state.ids.size(); i < end; ++i) {
            ids.push_back((i * 31) % capacity);
            rows.push_back(vectors.data() + i * dim);
        }
        builder.Update(graph, ids, rows, state);
    };
    auto serialize = [](const auto& state) {
        std::stringstream stream;
        vsag::IOStreamWriter writer(stream);
        state.Serialize(writer);
        return stream.str();
    };
    auto load = [&](const std::string& wire, auto& state) {
        std::stringstream stream(wire);
        vsag::IOStreamReader reader(stream);
        state.Deserialize(reader, total, dim, p.hash_plane_count, capacity, alloc);
    };
    append(initial, 17);
    const auto snapshot = serialize(initial);
    load(snapshot, restored);
    REQUIRE(serialize(restored) == snapshot);
    const auto planes = restored.planes;
    const auto* old_vector = restored.Rows()[3];
    const auto* old_projection = restored.projections.Row(3);
    const auto* old_norm = restored.norms.Row(3);
    const auto expected_norm = *old_norm;
    std::vector<float> expected_projection(old_projection, old_projection + p.hash_plane_count);
    for (uint32_t end : {18U, 34U, total}) {
        append(restored, end);
        REQUIRE(restored.Rows()[3] == old_vector);
        REQUIRE(restored.projections.Row(3) == old_projection);
        REQUIRE(restored.norms.Row(3) == old_norm);
        REQUIRE(*old_norm == expected_norm);
        REQUIRE(std::equal(expected_projection.begin(), expected_projection.end(), old_projection));
        REQUIRE(restored.planes == planes);
        for (uint32_t i = 0; i < end; ++i) REQUIRE(restored.LocalId(restored.ids[i]) == i);
    }
    const auto before = serialize(restored);
    auto reject = [&](std::initializer_list<uint32_t> values, bool null_row = false) {
        vsag::Vector<uint32_t> ids(values, alloc);
        vsag::Vector<const float*> rows(ids.size(), null_row ? nullptr : vectors.data(), alloc);
        REQUIRE_THROWS(builder.Update(graph, ids, rows, restored));
        REQUIRE(serialize(restored) == before);
    };
    reject({31});  // A historical sparse ID.
    reject({222, 222});
    reject({capacity});
    reject({222}, true);
    for (const auto invalid : {uint32_t{0}, capacity}) {
        auto damaged = snapshot;
        std::memcpy(
            damaged.data() + sizeof(uint64_t) + sizeof(uint32_t), &invalid, sizeof(invalid));
        vsag::PiPNNIncrementalState state;
        REQUIRE_THROWS(load(damaged, state));
    }
}

TEST_CASE("PiPNN old and new leaf rows retain exact ranks across vector filter batches",
          "[ut][pipnn][add]") {
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    auto common = MakeCommonParam(1, metric);
    auto* alloc = common.allocator_.get();
    auto graph = MakeGraph(common, 64, 8);
    vsag::PiPNNGraphBuilderParameter p;
    p.min_leaf_size = 5;
    p.leaf_neighbor_count = 3;
    vsag::PiPNNGraphBuilder builder(p, 1, metric, alloc);
    vsag::PiPNNIncrementalState state;
    std::array<float, 41> values{};
    for (uint32_t i = 0; i < values.size(); ++i) values[i] = static_cast<int>(i * 7 % 5) - 2;
    for (const uint32_t end : {15U, 16U, 33U, 41U}) {
        vsag::Vector<vsag::InnerIdType> ids(alloc);
        vsag::Vector<const float*> rows(alloc);
        for (uint32_t i = state.ids.size(); i < end; ++i) {
            ids.push_back(2 + i * 17 % 59);
            rows.push_back(&values[i]);
        }
        builder.Update(graph, ids, rows, state);
        REQUIRE(state.leaves.size() == 1);
        const auto& leaf = state.leaves.front();
        for (uint32_t i = 0; i < end; ++i) {
            const auto u = leaf.points[i];
            std::vector<std::tuple<float, uint32_t, uint32_t>> expected;
            for (uint32_t v = 0; v < end; ++v) {
                if (v == u)
                    continue;
                const float dot = values[u] * values[v];
                float d = 1 - dot;
                if (metric == vsag::MetricType::METRIC_TYPE_L2SQR) {
                    const float delta = values[u] - values[v];
                    d = delta * delta;
                } else if (metric == vsag::MetricType::METRIC_TYPE_COSINE) {
                    d = 1 - ((dot > 0) - (dot < 0));
                }
                const auto gap =
                    std::max(state.ids[u], state.ids[v]) - std::min(state.ids[u], state.ids[v]);
                expected.emplace_back(d, gap, state.ids[v]);
            }
            std::sort(expected.begin(), expected.end());
            for (uint32_t j = 0; j < p.leaf_neighbor_count; ++j) {
                const auto& actual = leaf.Neighbor(i, j);
                REQUIRE(actual.distance == std::get<0>(expected[j]));
                REQUIRE(state.ids[actual.target] == std::get<2>(expected[j]));
            }
        }
    }
}

TEST_CASE("PiPNN ordinary leaf Add keeps ranked rows across ties and width changes",
          "[ut][pipnn][add]") {
    constexpr uint32_t total = 12;
    const std::array<uint32_t, total> physical{40, 80, 90, 56, 60, 62, 70, 41, 39, 10, 38, 42};
    const std::array<float, total> values{0, 1, 1, 1, -1, 1, 1, 1, -1, 10, -1, 0};
    auto common = MakeCommonParam(1);
    auto* alloc = common.allocator_.get();
    auto graph = MakeGraph(common, 96, 8);
    vsag::PiPNNGraphBuilderParameter p;
    p.min_leaf_size = 7;
    p.leaf_neighbor_count = GENERATE(1U, 2U);
    vsag::PiPNNGraphBuilder builder(p, 1, common.metric_, alloc);
    vsag::PiPNNIncrementalState state;
    for (const uint32_t end : {2U, 5U, 7U, 9U, total}) {
        vsag::Vector<vsag::InnerIdType> ids(alloc);
        vsag::Vector<const float*> rows(alloc);
        for (uint32_t i = state.ids.size(); i < end; ++i) {
            ids.push_back(physical[i]);
            rows.push_back(&values[i]);
        }
        builder.Update(graph, ids, rows, state);
        REQUIRE(state.leaves.size() == 1);
        const auto& leaf = state.leaves.front();
        const auto k = std::min<uint64_t>(end - 1, end < 7 ? 4 : p.leaf_neighbor_count);
        REQUIRE(leaf.nearest.Width() == k);
        for (uint32_t i = 0; i < end; ++i) {
            auto u = leaf.points[i];
            std::vector<std::tuple<float, uint32_t, uint32_t>> expected;
            for (uint32_t v = 0; v < end; ++v) {
                if (u == v) {
                    continue;
                }
                const auto delta = values[u] - values[v];
                const auto gap =
                    std::max(physical[u], physical[v]) - std::min(physical[u], physical[v]);
                expected.emplace_back(delta * delta, gap, physical[v]);
            }
            std::sort(expected.begin(), expected.end());
            for (uint32_t j = 0; j < k; ++j) {
                const auto& actual = leaf.Neighbor(i, j);
                REQUIRE(actual.distance == std::get<0>(expected[j]));
                REQUIRE(physical.at(actual.target) == std::get<2>(expected[j]));
            }
        }
    }
}

TEST_CASE("PiPNN parallel Add preserves routes across overlapping and replaced leaves",
          "[ut][pipnn][add]") {
    constexpr uint32_t dim = 9, total = 701;
    auto common = MakeCommonParam(dim);
    auto* alloc = common.allocator_.get();
    vsag::PiPNNGraphBuilderParameter p;
    p.max_leaf_size = 32;
    p.min_leaf_size = 12;
    p.leader_sample_rate = 0.12F;
    p.fanout = {2, 2};
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(4);
    vsag::PiPNNGraphBuilder serial(p, dim, common.metric_, alloc);
    vsag::PiPNNGraphBuilder parallel(p, dim, common.metric_, alloc, pool.get(), 4);
    vsag::PiPNNIncrementalState reference, actual;
    auto reference_graph = MakeGraph(common, total, 8);
    auto actual_graph = MakeGraph(common, total, 8);
    std::mt19937 random(49);
    std::vector<float> values(total * dim);
    for (auto& x : values) x = static_cast<float>(random() % 16);
    // Start with a terminal root. Subsequent Adds traverse its replacement
    // and deeper replacements, with singleton and uneven four-way batches.
    const auto memberships = [](const vsag::PiPNNIncrementalState& state) {
        std::vector<std::vector<uint32_t>> result(state.ids.size());
        for (uint32_t leaf = 0; leaf < state.leaves.size(); ++leaf) {
            for (auto id : state.leaves[leaf].points) result[id].push_back(leaf);
        }
        return result;
    };
    bool saw_overlapping_split_parents = false;
    const float* cached_root = nullptr;
    for (const auto end : {20U, 139U, 140U, 663U, total}) {
        vsag::Vector<vsag::InnerIdType> ids(alloc);
        vsag::Vector<const float*> rows(alloc);
        for (uint32_t i = reference.ids.size(); i < end; ++i) {
            ids.push_back(i);
            rows.push_back(values.data() + i * dim);
        }
        const auto old_memberships = memberships(reference);
        serial.Update(reference_graph, ids, rows, reference);
        parallel.Update(actual_graph, ids, rows, actual);
        if (cached_root)
            REQUIRE(actual.root_leader_vectors.data() == cached_root);
        if (!actual.root_leader_vectors.empty())
            cached_root = actual.root_leader_vectors.data();
        for (const auto& hits : old_memberships) {
            const auto replaced = std::count_if(hits.begin(), hits.end(), [&](uint32_t leaf) {
                return !actual.leaves.at(leaf).replacement.children.empty();
            });
            saw_overlapping_split_parents |= replaced >= 2;
        }
        std::stringstream a, b;
        vsag::IOStreamWriter wa(a), wb(b);
        actual.Serialize(wa);
        reference.Serialize(wb);
        REQUIRE(a.str() == b.str());
        if (end == 663) {
            REQUIRE(cached_root != nullptr);
            vsag::IOStreamReader reader(a);
            actual.Deserialize(
                reader, end, dim, p.hash_plane_count, actual_graph->MaxCapacity(), alloc);
            REQUIRE(actual.root_leader_vectors.empty());
            cached_root = nullptr;
            for (uint64_t leaf = 0; leaf < actual.leaves.size(); ++leaf) {
                REQUIRE(actual.leaves[leaf].depth == reference.leaves[leaf].depth);
            }
        }
        vsag::Vector<vsag::InnerIdType> x(alloc), y(alloc);
        for (uint32_t i = 0; i < end; ++i) {
            actual_graph->GetNeighbors(i, x);
            reference_graph->GetNeighbors(i, y);
            REQUIRE(x == y);
        }
    }
    REQUIRE(actual.leaves.at(actual.root.leaf).replacement.children.size() > 1);
    REQUIRE(saw_overlapping_split_parents);
    const auto final_memberships = memberships(actual);
    REQUIRE(std::any_of(final_memberships.begin(), final_memberships.end(), [](const auto& hits) {
        return hits.size() > 1;
    }));
}

TEST_CASE("PiPNN split row tasks match serial ranked distances and ordered graph edges",
          "[ut][pipnn][add][split_rows]") {
    constexpr uint32_t base = 257, dim = 65, count = base + 1;
    const bool coded = GENERATE(false, true);
    const auto common = MakeCommonParam(dim);
    auto* alloc = common.allocator_.get();
    auto param = vsag::PiPNNGraphBuilderParameter();
    param.max_leaf_size = base;
    param.min_leaf_size = 2;
    param.leader_sample_rate = 0.005F;
    param.fanout = {1};
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(4);
    auto values = MakeVectors(count, dim);
    auto code_params = std::make_shared<vsag::FlattenDataCellParameter>();
    code_params->FromJson(vsag::JsonType::Parse(R"({"io_params":{"type":"memory_io"},
                                            "quantization_params":{"type":"sq8"}})"));
    auto codes = vsag::FlattenInterface::MakeInstance(code_params, common);
    codes->Train(values.data(), count);
    codes->BatchInsertVector(values.data(), count);

    auto run = [&](uint64_t threads) {
        vsag::PiPNNGraphBuilder builder(param, dim, common.metric_, alloc, pool.get(), threads);
        vsag::PiPNNIncrementalState state;
        auto graph = MakeGraph(common, count, 8);
        for (const auto end : {base, count}) {
            vsag::Vector<vsag::InnerIdType> ids(alloc);
            for (uint32_t i = state.ids.size(); i < end; ++i) ids.push_back(i);
            const auto rows = MakeRows(values, ids, dim, alloc);
            if (coded)
                builder.UpdateWithCodes(graph, ids, rows, state, *codes);
            else
                builder.Update(graph, ids, rows, state);
        }
        REQUIRE(state.leaves.size() == 3);
        REQUIRE(std::max(state.leaves[1].points.size(), state.leaves[2].points.size()) > 64);
        std::stringstream bytes;
        vsag::IOStreamWriter writer(bytes);
        state.Serialize(writer);
        return std::make_pair(bytes.str(), graph);
    };
    const auto serial = run(1);
    const auto parallel = run(4);
    REQUIRE(serial.first == parallel.first);
    vsag::Vector<vsag::InnerIdType> a(alloc), b(alloc);
    for (uint32_t id = 0; id < count; ++id) {
        serial.second->GetNeighbors(id, a);
        parallel.second->GetNeighbors(id, b);
        REQUIRE(a == b);
    }
}

TEST_CASE("PiPNN Add groups both directions by local ID for singleton and bulk batches",
          "[ut][pipnn][add]") {
    constexpr uint32_t base = 1024, additions = 256, total = base + additions;
    const auto physical = [](uint32_t local) { return 2 * (total - local) - 1; };
    auto common = MakeCommonParam(2);
    auto* alloc = common.allocator_.get();
    auto graph = MakeGraph(common, 2 * total, 8);
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(4);
    vsag::PiPNNGraphBuilderParameter p;
    p.max_leaf_size = total;
    p.min_leaf_size = 1;
    p.leaf_neighbor_count = 1;
    vsag::PiPNNGraphBuilder builder(p, 2, common.metric_, alloc, pool.get(), 4);
    vsag::PiPNNIncrementalState state;
    std::vector<std::array<float, 2>> values(total);
    for (uint32_t i = 0; i < total; ++i) {
        const auto group = i < base ? i / 2 : i - base;
        const float x = 8 * (group % 32);
        const float y = 8 * (group / 32);
        values[i] = {x + (i >= base ? 0.25F : 2.0F * (i % 2)), y};
    }
    // Old points form isolated pairs. Each insertion lies strictly between the two
    // members of a distinct pair, so no other old row should receive a candidate.
    for (const uint32_t end : {base, base + 1, total}) {
        vsag::Vector<vsag::InnerIdType> ids(alloc);
        vsag::Vector<const float*> rows(alloc);
        for (uint32_t i = state.ids.size(); i < end; ++i) {
            ids.push_back(physical(i));
            rows.push_back(values[i].data());
        }
        builder.Update(graph, ids, rows, state);
        vsag::Vector<vsag::InnerIdType> neighbors(alloc);
        for (uint32_t old = 0; old < base; ++old) {
            graph->GetNeighbors(physical(old), neighbors);
            const auto newcomer = base + old / 2;
            if (newcomer < end) {
                REQUIRE(std::find(neighbors.begin(), neighbors.end(), physical(newcomer)) !=
                        neighbors.end());
            } else {
                REQUIRE(neighbors.size() == 1);
                REQUIRE(neighbors.front() == physical(old ^ 1U));
            }
        }
        for (uint32_t i = base; i < end; ++i) {
            graph->GetNeighbors(physical(i), neighbors);
            REQUIRE(std::find(neighbors.begin(), neighbors.end(), physical(2 * (i - base))) !=
                    neighbors.end());
        }
    }
}

TEST_CASE("PiPNN empty leaf top-k has no addressable neighbors", "[ut][pipnn][add]") {
    vsag::PiPNNLeafTopK empty(1, 0);
    empty.AppendRows(3);
    REQUIRE_THROWS(empty.Row(0));
    const auto& readonly = empty;
    REQUIRE_THROWS(readonly.Row(3));
    const std::array<uint32_t, 4> points{0, 1, 2, 3};
    std::ostringstream snapshot;
    vsag::IOStreamWriter writer(snapshot);
    empty.Write(writer, points);
    REQUIRE(snapshot.str() == std::string(sizeof(uint64_t), '\0'));
}

TEST_CASE("PiPNN leaf top-k append keeps existing rows in place and writes packed snapshots",
          "[ut][pipnn][add]") {
    constexpr uint32_t width = 3;
    vsag::PiPNNLeafTopK cache(5, width);
    std::vector<uint32_t> points;
    std::vector<vsag::PiPNNLocalNeighbor> flat;
    std::vector<const uint8_t*> addresses;
    auto fill = [&](uint32_t first, uint32_t end) {
        for (uint32_t i = first; i < end; ++i) {
            points.push_back(80001 + 17 * i);
        }
        for (uint32_t i = first; i < end; ++i) {
            const auto row = cache.Row(i);
            addresses.push_back(row.data);
            for (uint32_t j = 0; j < width; ++j) {
                const auto target = (i + j + 1) % end;
                const auto distance = static_cast<float>(i * width + j);
                row.Set(j, {target, distance});
                flat.push_back({points[target], distance});
            }
        }
    };
    fill(0, 5);
    for (const uint32_t batch : {1U, 2U, 11U, 1U}) {
        const auto old = addresses.size();
        cache.AppendRows(batch);
        for (uint32_t i = 0; i < old; ++i) {
            REQUIRE(cache.Row(i).data == addresses[i]);
        }
        fill(old, old + batch);
        for (uint32_t i : {1U, 5U}) {
            auto row = cache.Row(i);
            auto neighbor = row.Get(1);
            neighbor.distance += 0.5F;
            row.Set(1, neighbor);
            flat[i * width + 1].distance += 0.5F;
        }
        std::stringstream actual, expected;
        vsag::IOStreamWriter actual_writer(actual), expected_writer(expected);
        cache.Write(actual_writer, points);
        vsag::StreamWriter::WriteVector(expected_writer, flat);
        REQUIRE(actual.str() == expected.str());
    }
}

TEST_CASE("PiPNN cached target positions widen across leaf size boundaries", "[ut][pipnn][add]") {
    const auto limit = GENERATE(256U, 65536U);
    vsag::PiPNNLeafTopK cache(limit, 1);
    REQUIRE(cache.MemoryUsage() == limit * (limit == 256 ? 5 : 6));
    for (uint32_t i = 0; i < limit; ++i) {
        cache.Row(i).Set(0, {limit - 1 - i, -0.0F});
    }
    cache.AppendRows(1);
    REQUIRE(cache.MemoryUsage() == (limit + 1) * (limit == 256 ? 6 : 8));
    auto incumbent = cache.Row(0).Get(0);
    REQUIRE(incumbent.target == limit - 1);
    REQUIRE(vsag::BitCast<uint32_t>(incumbent.distance) == 0x80000000U);
    cache.Row(0).Set(0, {limit, 2.5F});
    REQUIRE(cache.Row(0).Get(0).target == limit);
    REQUIRE(cache.Row(0).Distance(0) == 2.5F);
}

TEST_CASE("PiPNN validates build_quantization_type parameter", "[ut][pipnn]") {
    vsag::PiPNNGraphBuilderParameter param;
    REQUIRE(param.build_quantization_type == vsag::QUANTIZATION_TYPE_VALUE_FP32);
    REQUIRE_NOTHROW(param.Validate(16));

    // Legacy JSON without pipnn_build_quantization_type defaults to fp32.
    auto legacy = param.ToJson();
    legacy.Erase(vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE);
    param.build_quantization_type = vsag::QUANTIZATION_TYPE_VALUE_SQ8_LOCAL;
    param.FromJson(legacy);
    REQUIRE(param.build_quantization_type == vsag::QUANTIZATION_TYPE_VALUE_FP32);

    // Explicit sq8_local round-trips cleanly.
    vsag::JsonType json;
    json[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetString("sq8_local");
    param.FromJson(json);
    REQUIRE(param.build_quantization_type == vsag::QUANTIZATION_TYPE_VALUE_SQ8_LOCAL);
    REQUIRE(param.ToJson()[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].GetString() ==
            "sq8_local");
    REQUIRE_NOTHROW(param.Validate(16));

    // Unsupported string values fail validation.
    json[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetString("sq8");
    param.FromJson(json);
    REQUIRE_THROWS(param.Validate(16));

    // Non-string values fail parsing.
    json[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetInt(8);
    REQUIRE_THROWS(param.FromJson(json));

    // Dimensions > 65535 are rejected for sq8_local to prevent integer dot overflow.
    param.build_quantization_type = vsag::QUANTIZATION_TYPE_VALUE_SQ8_LOCAL;
    auto common = MakeCommonParam(8);
    REQUIRE_THROWS(vsag::PiPNNGraphBuilder(param, 65536, common.metric_, common.allocator_.get()));

    // sq8_local is rejected when incremental Add is enabled or when calling Update directly.
    param.incremental_add = true;
    REQUIRE_THROWS(param.Validate(16));
    param.incremental_add = false;
    {
        auto* allocator = common.allocator_.get();
        auto graph = MakeGraph(common, 8, 8);
        auto vectors = MakeVectors(4, 8);
        vsag::Vector<vsag::InnerIdType> ids(allocator);
        for (uint32_t i = 0; i < 4; ++i) {
            ids.emplace_back(i);
        }
        auto rows = MakeRows(vectors, ids, 8, allocator);
        vsag::PiPNNGraphBuilder sq8_builder(param, 8, common.metric_, allocator);
        vsag::PiPNNIncrementalState state;
        REQUIRE_THROWS(sq8_builder.Update(graph, ids, rows, state));
    }

    param.build_quantization_type = vsag::QUANTIZATION_TYPE_VALUE_FP32;
    REQUIRE_NOTHROW(vsag::PiPNNGraphBuilder(param, 65536, common.metric_, common.allocator_.get()));
}

TEST_CASE("PiPNN sq8_local preserves invariants and serial-parallel determinism across metrics",
          "[ut][pipnn]") {
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    constexpr uint64_t count = 320;
    constexpr uint64_t dimensions = 64;
    auto common = MakeCommonParam(dimensions, metric);
    auto* allocator = common.allocator_.get();
    auto vectors = MakeVectors(count, dimensions);
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    for (uint64_t i = 0; i < count; ++i) {
        ids.emplace_back(static_cast<vsag::InnerIdType>(i));
    }
    auto rows = MakeRows(vectors, ids, dimensions, allocator);

    vsag::PiPNNGraphBuilderParameter param;
    param.max_leaf_size = 64;
    param.min_leaf_size = 16;
    param.leader_sample_rate = 0.05F;
    param.fanout = {4, 2};
    param.leaf_neighbor_count = 5;
    param.reservoir_size = 32;
    param.alpha = 1.2F;
    param.build_quantization_type = vsag::QUANTIZATION_TYPE_VALUE_SQ8_LOCAL;

    auto serial = MakeGraph(common, count, 16);
    auto parallel = MakeGraph(common, count, 16);
    vsag::PiPNNGraphBuilder(param, dimensions, metric, allocator).Build(serial, ids, rows);
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(4);
    vsag::PiPNNGraphBuilder(param, dimensions, metric, allocator, pool.get(), 4)
        .Build(parallel, ids, rows);

    RequireGraphInvariants(serial, ids, 16, allocator);
    RequireGraphInvariants(parallel, ids, 16, allocator);
    for (const auto id : ids) {
        vsag::Vector<vsag::InnerIdType> expected(allocator), actual(allocator);
        serial->GetNeighbors(id, expected);
        parallel->GetNeighbors(id, actual);
        REQUIRE(actual == expected);
    }
}

TEST_CASE("PiPNN sq8_local supports native FP16 and BF16 rows", "[ut][pipnn]") {
    const auto dtype = GENERATE(vsag::DataTypes::DATA_TYPE_FP16, vsag::DataTypes::DATA_TYPE_BF16);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_COSINE);
    constexpr uint64_t count = 160;
    constexpr uint64_t dimensions = 32;
    auto common = MakeCommonParam(dimensions, metric);
    auto* allocator = common.allocator_.get();
    auto fp32_vectors = MakeVectors(count, dimensions);
    std::vector<uint16_t> half_storage(count * dimensions);
    for (uint64_t i = 0; i < count * dimensions; ++i) {
        half_storage[i] = dtype == vsag::DataTypes::DATA_TYPE_FP16
                              ? vsag::generic::FloatToFP16(fp32_vectors[i])
                              : vsag::generic::FloatToBF16(fp32_vectors[i]);
    }
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    vsag::Vector<const uint16_t*> rows(allocator);
    for (uint64_t i = 0; i < count; ++i) {
        ids.emplace_back(static_cast<vsag::InnerIdType>(i));
        rows.emplace_back(half_storage.data() + i * dimensions);
    }

    vsag::PiPNNGraphBuilderParameter param;
    param.max_leaf_size = 48;
    param.min_leaf_size = 16;
    param.reservoir_size = 24;
    param.alpha = 1.2F;
    param.build_quantization_type = vsag::QUANTIZATION_TYPE_VALUE_SQ8_LOCAL;

    auto graph = MakeGraph(common, count, 12);
    vsag::PiPNNGraphBuilder(param, dimensions, metric, allocator).Build(graph, ids, rows, dtype);
    RequireGraphInvariants(graph, ids, 12, allocator);
}

TEST_CASE("PiPNN sq8_local integrates with adaptive pruning and build cache",
          "[ut][pipnn][pipnn_cache]") {
    constexpr uint64_t count = 128;
    constexpr uint64_t dimensions = 16;
    auto common = MakeCommonParam(dimensions, vsag::MetricType::METRIC_TYPE_L2SQR);
    auto* allocator = common.allocator_.get();
    auto vectors = MakeVectors(count + 32, dimensions);
    std::mt19937 generator(42);
    std::normal_distribution<float> distribution;
    for (auto& value : vectors) {
        value = distribution(generator);
    }
    vsag::Vector<vsag::InnerIdType> original_ids(allocator);
    std::vector<std::string> original_sources;
    for (uint32_t id = 0; id < count; ++id) {
        original_ids.push_back(id);
        original_sources.push_back("sq8-src-" + std::to_string(id));
    }
    auto original_rows = MakeRows(vectors, original_ids, dimensions, allocator);

    vsag::PiPNNGraphBuilderParameter param;
    param.reservoir_size = 32;
    param.leaf_neighbor_count = 16;
    param.min_leaf_size = 1;
    param.alpha = 1.2F;
    param.build_quantization_type = vsag::QUANTIZATION_TYPE_VALUE_SQ8_LOCAL;

    // Adaptive pruning (step == 0 and step > 0) works cleanly with sq8_local.
    {
        auto g_base = MakeGraph(common, count, 8);
        vsag::PiPNNGraphBuilder(param, dimensions, common.metric_, allocator)
            .Build(g_base, original_ids, original_rows);
        auto adaptive_param = param;
        adaptive_param.adaptive_pruning = true;
        adaptive_param.adaptive_pruning_adjust_step = 0.0F;
        auto g_zero = MakeGraph(common, count, 8);
        vsag::PiPNNGraphBuilder(adaptive_param, dimensions, common.metric_, allocator)
            .Build(g_zero, original_ids, original_rows);
        for (const auto id : original_ids) {
            vsag::Vector<vsag::InnerIdType> a(allocator), b(allocator);
            g_base->GetNeighbors(id, a);
            g_zero->GetNeighbors(id, b);
            REQUIRE(a == b);
        }
        adaptive_param.adaptive_pruning_adjust_step = 0.06F;
        auto g_step = MakeGraph(common, count, 8);
        vsag::PiPNNGraphBuilder(adaptive_param, dimensions, common.metric_, allocator)
            .Build(g_step, original_ids, original_rows);
        RequireGraphInvariants(g_step, original_ids, 8, allocator);
    }

    // Build cache policy isolates sq8_local from fp32 and reuses sq8_local snapshots cleanly.
    std::shared_ptr<vsag::PiPNNBuildCache> sq8_snapshot;
    auto g_cold = MakeGraph(common, count + 32, 8);
    vsag::PiPNNGraphBuilder(param, dimensions, common.metric_, allocator)
        .Build(g_cold, original_ids, original_rows, &original_sources, nullptr, &sq8_snapshot);
    REQUIRE(sq8_snapshot != nullptr);

    vsag::Vector<vsag::InnerIdType> ids(allocator);
    std::vector<std::string> sources;
    for (uint32_t id = 0; id < count; ++id) {
        if (id % 20 != 0) {
            ids.push_back(id);
        }
    }
    for (uint32_t id = count; ids.size() < count; ++id) {
        ids.push_back(id);
    }
    for (const auto id : ids) {
        sources.push_back("sq8-src-" + std::to_string(id));
    }
    auto rows = MakeRows(vectors, ids, dimensions, allocator);

    // FP32 build must NOT reuse an sq8_local cache snapshot.
    auto fp32_param = param;
    fp32_param.build_quantization_type = vsag::QUANTIZATION_TYPE_VALUE_FP32;
    std::shared_ptr<vsag::PiPNNBuildCache> fp32_result;
    auto g_fp32 = MakeGraph(common, count + 32, 8);
    vsag::PiPNNGraphBuilder(fp32_param, dimensions, common.metric_, allocator)
        .Build(g_fp32, ids, rows, &sources, sq8_snapshot.get(), &fp32_result);
    REQUIRE(fp32_result != nullptr);
    REQUIRE(fp32_result->reused_rows == 0);

    // Matching sq8_local build reuses graph rows and matches reference pruning.
    std::shared_ptr<vsag::PiPNNBuildCache> sq8_warm_result;
    auto g_reused = MakeGraph(common, count + 32, 8);
    auto g_ref = MakeGraph(common, count + 32, 8);
    vsag::PiPNNGraphBuilder(param, dimensions, common.metric_, allocator)
        .Build(g_reused, ids, rows, &sources, sq8_snapshot.get(), &sq8_warm_result);
    REQUIRE(sq8_warm_result != nullptr);
    REQUIRE(sq8_warm_result->reused_graph_rows > 0);
    sq8_snapshot->reuse_final_graph = false;
    vsag::PiPNNGraphBuilder(param, dimensions, common.metric_, allocator)
        .Build(g_ref, ids, rows, &sources, sq8_snapshot.get());
    for (const auto id : ids) {
        vsag::Vector<vsag::InnerIdType> actual(allocator), expected(allocator);
        g_reused->GetNeighbors(id, actual);
        g_ref->GetNeighbors(id, expected);
        REQUIRE(actual == expected);
    }
}

TEST_CASE("PiPNN inserts reverse edges after forward pruning", "[ut][pipnn][pipnn_reverse]") {
    const uint32_t degree = GENERATE(4U, 64U);
    constexpr uint32_t count = 128, dimensions = 8;
    auto common = MakeCommonParam(dimensions);
    auto* allocator = common.allocator_.get();
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    for (uint32_t i = 0; i < count; ++i) {
        ids.push_back(2 * (count - i) - 1);
    }
    auto vectors = MakeVectors(2 * count, dimensions);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    for (auto& v : vectors) {
        v = normal(rng);
    }
    auto rows = MakeRows(vectors, ids, dimensions, allocator);
    auto reversed = MakeGraph(common, 2 * count, degree);
    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.cng_reverse = true;
    parameter.build_quantization_type = "sq8_local";
    parameter.leaf_neighbor_count = 16;
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    std::vector<std::string> sources;
    for (auto id : ids) {
        sources.push_back(std::to_string(id));
    }
    std::shared_ptr<vsag::PiPNNBuildCache> forward;
    vsag::PiPNNGraphBuilder(parameter, dimensions, common.metric_, allocator, pool.get(), 4)
        .Build(reversed, ids, rows, &sources, nullptr, &forward);
    REQUIRE(forward != nullptr);
    RequireGraphInvariants(reversed, ids, degree, allocator);

    // CNG caches forward edges in graph_targets and post-reverse edges in cng_final_targets.
    REQUIRE_FALSE(forward->graph_targets.empty());
    REQUIRE(forward->graph_distances.size() == forward->graph_targets.size());
    REQUIRE(forward->graph_offsets.size() == count + 1);
    REQUIRE(forward->has_cng_final);
    REQUIRE(forward->cng_final_offsets.size() == count + 1);
    REQUIRE_FALSE(forward->cng_final_targets.empty());
    const auto stats = forward->GetBuildStats();
    const auto phases = stats["phase_seconds"];
    REQUIRE(phases["cng_forward"].GetFloat() > 0.0F);
    REQUIRE(phases["cng_reverse"].GetFloat() > 0.0F);
    REQUIRE(phases["graph"].GetFloat() > 0.0F);
    vsag::BuildCache exported(allocator);
    exported.pipnn = forward;
    std::stringstream wire;
    vsag::IOStreamWriter writer(wire);
    exported.Serialize(writer);
    vsag::IOStreamReader reader(wire);
    vsag::BuildCache imported(allocator);
    imported.Deserialize(reader);
    REQUIRE(imported.pipnn != nullptr);
    REQUIRE(imported.pipnn->has_cng_final);
    auto warm = MakeGraph(common, 2 * count, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> refreshed;
    vsag::PiPNNGraphBuilder(parameter, dimensions, common.metric_, allocator)
        .Build(warm, ids, rows, &sources, imported.pipnn.get(), &refreshed);
    REQUIRE(refreshed != nullptr);
    REQUIRE(refreshed->reused_rows == count);
    REQUIRE(refreshed->reused_graph_rows == count);
    REQUIRE(refreshed->has_cng_final);
    RequireGraphInvariants(warm, ids, degree, allocator);

    // Reconstruct the forward choices from the saved reservoirs. The only legal proposals
    // are the original edges and their reversals, regardless of insertion order.
    std::vector<std::set<uint32_t>> candidates(2 * count);
    vsag::Vector<vsag::InnerIdType> neighbors(allocator), warm_neighbors(allocator);
    vsag::PiPNNCNGPruner pruner(allocator);
    vsag::PiPNNCNGPruner::Row pool_row(allocator);
    const auto distance = [&](uint32_t a, uint32_t b) {
        return vsag::FP32ComputeL2Sqr(rows[a], rows[b], dimensions);
    };
    uint64_t forward_edges = 0;
    for (uint32_t i = 0; i < count; ++i) {
        pool_row.clear();
        for (auto j = forward->offsets[i]; j < forward->offsets[i + 1]; ++j) {
            const auto target = forward->targets[j];
            pool_row.emplace_back(distance(i, target), target);
        }
        pruner.Select(pool_row, degree, false, distance);
        forward_edges += pruner.Selected().size();
        for (const auto position : pruner.Selected()) {
            const auto target = ids[pool_row[position].second];
            candidates[ids[i]].insert(target);
            candidates[target].insert(ids[i]);
        }
    }
    uint32_t overflow = 0;
    uint64_t final_edges = 0;
    for (auto source : ids) {
        reversed->GetNeighbors(source, neighbors);
        warm->GetNeighbors(source, warm_neighbors);
        REQUIRE(neighbors == warm_neighbors);
        final_edges += neighbors.size();
        const std::set<uint32_t> actual(neighbors.begin(), neighbors.end());
        REQUIRE(actual.count(source) == 0);
        REQUIRE(neighbors.size() <= degree);
        const auto& offered = candidates[source];
        REQUIRE_FALSE(actual.empty());
        REQUIRE(std::includes(offered.begin(), offered.end(), actual.begin(), actual.end()));
        if (degree == 64) {
            REQUIRE(actual == offered);
        }
        overflow += offered.size() > degree;
    }
    if (degree == 4) {
        REQUIRE(overflow > 0);
    } else {
        REQUIRE(overflow == 0);
        REQUIRE(final_edges > forward_edges);
    }
}

TEST_CASE("PiPNN Alpha-CNG applies exact squared L2 and replaces overflow rows",
          "[ut][pipnn][pipnn_reverse]") {
    auto common = MakeCommonParam(1);
    auto* allocator = common.allocator_.get();
    using Row = vsag::PiPNNCNGPruner::Row;
    vsag::PiPNNCNGPruner pruner(allocator);
    SECTION("forward retries a rejected neighbor at larger alpha and uses squared L2") {
        Row pool({{0.1F, 3}, {1.0F, 9}, {1.1F, 4}}, allocator);
        auto distance = [](auto a, auto b) { return (a == 3 && b == 9) ? 0.8F : 0.01F; };
        pruner.Select(pool, 3, false, distance);
        REQUIRE(pruner.Selected().size() == 2);
        CHECK(pool[pruner.Selected()[0]].second == 3);
        CHECK(pool[pruner.Selected()[1]].second == 9);
    }
    SECTION("overflow removes stale suffix entries and releases capacity") {
        Row destination({{1.2F, 4}, {1.3F, 5}, {1.0F, 6}}, allocator);
        Row pool(destination);
        pool.emplace_back(1.4F, 7);
        pruner.Select(pool, 3, true, [](auto, auto) { return 0.0F; });
        pruner.WriteSelected(pool, destination);
        REQUIRE(destination.size() == 1);
        CHECK(destination.front().second == 6);
    }
    SECTION("nearer points can occlude even below the former linear bound") {
        const auto x = GENERATE((std::array<float, 3>{0.3F, 1.0F, 2.0F}),
                                (std::array<float, 3>{0.1F, 0.25F, -0.26F}));
        Row pool(allocator);
        for (const auto id : {0U, 2U, 1U}) {
            pool.emplace_back(x[id] * x[id], id);
        }
        pruner.Select(pool, 2, true, [&](auto a, auto b) {
            const auto diff = x[a] - x[b];
            return diff * diff;
        });
        Row dest(allocator);
        pruner.WriteSelected(pool, dest);
        REQUIRE(dest.size() == 2);
        CHECK(dest[0].second == 0);
        CHECK(dest[1].second == 2);
    }
    SECTION("large overflow pools retain the last proposal and verify colliding cache keys") {
        Row pool(allocator);
        for (uint32_t i = 0; i < 502; ++i) {
            pool.emplace_back(static_cast<float>(i + 1), i);
        }
        uint64_t calls = 0;
        pruner.Select(pool, 501, true, [&](auto, auto b) {
            ++calls;
            return b == 501 ? 1000.0F : 0.0F;
        });
        REQUIRE(pruner.Selected().size() == 2);
        CHECK(pruner.Selected().back() == 501);
        // Pairs (1,0) and (501,0) share a cache slot. Other pairs survive alpha retries.
        CHECK(calls < 530);
    }
}

TEST_CASE("PiPNN warm build bridges a tight new micro-cluster within a shared leaf",
          "[ut][pipnn_cache]") {
    constexpr uint64_t dimensions = 8;
    constexpr uint64_t cached_count = 120;
    constexpr uint64_t new_count = 12;
    constexpr uint64_t total_count = cached_count + new_count;
    constexpr uint64_t max_degree = 8;
    auto common = MakeCommonParam(dimensions);
    auto* allocator = common.allocator_.get();

    std::vector<float> vectors(total_count * dimensions);
    std::mt19937 generator(77);
    std::uniform_real_distribution<float> base_dist(0.0F, 1.0F);
    std::uniform_real_distribution<float> cluster_dist(100.0F, 100.01F);
    for (uint64_t i = 0; i < cached_count; ++i) {
        for (uint64_t d = 0; d < dimensions; ++d) {
            vectors[i * dimensions + d] = base_dist(generator);
        }
    }
    for (uint64_t i = cached_count; i < total_count; ++i) {
        for (uint64_t d = 0; d < dimensions; ++d) {
            vectors[i * dimensions + d] = cluster_dist(generator);
        }
    }

    vsag::Vector<vsag::InnerIdType> base_ids(allocator);
    std::vector<std::string> base_sources;
    for (uint32_t i = 0; i < cached_count; ++i) {
        base_ids.push_back(i);
        base_sources.push_back("source-" + std::to_string(i));
    }
    auto base_rows = MakeRows(vectors, base_ids, dimensions, allocator);

    vsag::PiPNNGraphBuilderParameter parameter;
    parameter.max_leaf_size = 256;
    parameter.min_leaf_size = 4;
    parameter.leaf_neighbor_count = 5;
    parameter.reservoir_size = 32;
    vsag::PiPNNGraphBuilder builder(parameter, dimensions, common.metric_, allocator);

    auto original = MakeGraph(common, total_count, max_degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snapshot;
    builder.Build(original, base_ids, base_rows, &base_sources, nullptr, &snapshot);
    REQUIRE(snapshot != nullptr);

    vsag::Vector<vsag::InnerIdType> warm_ids(allocator);
    std::vector<std::string> warm_sources;
    for (uint32_t i = 0; i < total_count; ++i) {
        warm_ids.push_back(i);
        warm_sources.push_back("source-" + std::to_string(i));
    }
    auto warm_rows = MakeRows(vectors, warm_ids, dimensions, allocator);
    auto reused = MakeGraph(common, total_count, max_degree);
    auto reference = MakeGraph(common, total_count, max_degree);
    std::shared_ptr<vsag::PiPNNBuildCache> warm_snapshot;
    builder.Build(reused, warm_ids, warm_rows, &warm_sources, snapshot.get(), &warm_snapshot);
    snapshot->reuse_final_graph = false;
    builder.Build(reference, warm_ids, warm_rows, &warm_sources, snapshot.get());

    RequireGraphInvariants(reused, warm_ids, max_degree, allocator);
    for (const auto id : warm_ids) {
        vsag::Vector<vsag::InnerIdType> actual(allocator), expected(allocator);
        reused->GetNeighbors(id, actual);
        reference->GetNeighbors(id, expected);
        REQUIRE(actual == expected);
    }

    std::set<vsag::InnerIdType> visited{warm_ids.front()};
    std::vector<vsag::InnerIdType> pending{warm_ids.front()};
    for (uint64_t cursor = 0; cursor < pending.size(); ++cursor) {
        vsag::Vector<vsag::InnerIdType> neighbors(allocator);
        reused->GetNeighbors(pending[cursor], neighbors);
        for (const auto neighbor : neighbors) {
            if (visited.emplace(neighbor).second) {
                pending.push_back(neighbor);
            }
        }
    }
    REQUIRE(visited.size() == total_count);
}

TEST_CASE("PiPNN paged reservoir arena and parallel cache round trip free all memory",
          "[ut][pipnn_cache]") {
    class TrackingAllocator : public vsag::Allocator {
    public:
        ~TrackingAllocator() override = default;

        std::string
        Name() override {
            return "TrackingAllocator";
        }

        void*
        Allocate(uint64_t size) override {
            if (size == 0) {
                return nullptr;
            }
            void* ptr = std::malloc(size + sizeof(uint64_t));
            if (ptr == nullptr) {
                return nullptr;
            }
            *static_cast<uint64_t*>(ptr) = size;
            current_bytes_.fetch_add(size, std::memory_order_relaxed);
            return static_cast<char*>(ptr) + sizeof(uint64_t);
        }

        void
        Deallocate(void* ptr) override {
            if (ptr == nullptr) {
                return;
            }
            void* base = static_cast<char*>(ptr) - sizeof(uint64_t);
            const uint64_t size = *static_cast<uint64_t*>(base);
            current_bytes_.fetch_sub(size, std::memory_order_relaxed);
            std::free(base);
        }

        void*
        Reallocate(void* ptr, uint64_t size) override {
            if (ptr == nullptr) {
                return Allocate(size);
            }
            void* next = Allocate(size);
            if (next != nullptr) {
                const uint64_t old_size =
                    *reinterpret_cast<uint64_t*>(static_cast<char*>(ptr) - sizeof(uint64_t));
                std::memcpy(next, ptr, std::min(old_size, size));
                Deallocate(ptr);
            }
            return next;
        }

        [[nodiscard]] uint64_t
        CurrentBytes() const {
            return current_bytes_.load(std::memory_order_acquire);
        }

    private:
        std::atomic<uint64_t> current_bytes_{0};
    };

    auto tracking = std::make_shared<TrackingAllocator>();
    {
        auto common = MakeCommonParam(16);
        common.allocator_ = tracking;
        auto* allocator = tracking.get();
        auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
        pool->SetPoolSize(4);

        constexpr uint64_t count = 200;
        constexpr uint64_t total_vectors = 240;
        constexpr uint64_t max_degree = 8;
        auto vectors = MakeVectors(total_vectors, 16);
        std::mt19937 rng(99);
        std::normal_distribution<float> dist;
        for (auto& val : vectors) {
            val = dist(rng);
        }

        vsag::Vector<vsag::InnerIdType> ids(allocator);
        std::vector<std::string> sources;
        for (uint32_t i = 0; i < count; ++i) {
            ids.push_back(i);
            sources.push_back("src-" + std::to_string(i));
        }
        auto rows = MakeRows(vectors, ids, 16, allocator);

        vsag::PiPNNGraphBuilderParameter param;
        param.max_leaf_size = 64;
        param.min_leaf_size = 8;
        param.leaf_neighbor_count = 12;
        param.reservoir_size = 32;
        vsag::PiPNNGraphBuilder builder(param, 16, common.metric_, allocator, pool.get(), 4);

        auto cold = MakeGraph(common, total_vectors, max_degree);
        std::shared_ptr<vsag::PiPNNBuildCache> snap1;
        builder.Build(cold, ids, rows, &sources, nullptr, &snap1);
        REQUIRE(snap1 != nullptr);

        auto clean_warm = MakeGraph(common, total_vectors, max_degree);
        auto clean_ref = MakeGraph(common, total_vectors, max_degree);
        std::shared_ptr<vsag::PiPNNBuildCache> snap2;
        builder.Build(clean_warm, ids, rows, &sources, snap1.get(), &snap2);
        REQUIRE(snap2 != nullptr);
        REQUIRE(snap2->reused_rows == count);
        REQUIRE(snap2->reused_graph_rows == count);
        snap1->reuse_final_graph = false;
        builder.Build(clean_ref, ids, rows, &sources, snap1.get());
        for (const auto id : ids) {
            vsag::Vector<vsag::InnerIdType> a(allocator), b(allocator);
            clean_warm->GetNeighbors(id, a);
            clean_ref->GetNeighbors(id, b);
            REQUIRE(a == b);
        }

        vsag::Vector<vsag::InnerIdType> partial_ids(allocator);
        std::vector<std::string> partial_sources;
        for (uint32_t i = 0; i < 180; ++i) {
            partial_ids.push_back(i);
            partial_sources.push_back("src-" + std::to_string(i));
        }
        for (uint32_t i = 200; i < 220; ++i) {
            partial_ids.push_back(i);
            partial_sources.push_back("src-" + std::to_string(i));
        }
        auto partial_rows = MakeRows(vectors, partial_ids, 16, allocator);
        auto partial_warm = MakeGraph(common, total_vectors, max_degree);
        auto partial_ref = MakeGraph(common, total_vectors, max_degree);
        std::shared_ptr<vsag::PiPNNBuildCache> snap3;
        snap2->strict_tie_order = true;
        builder.Build(
            partial_warm, partial_ids, partial_rows, &partial_sources, snap2.get(), &snap3);
        REQUIRE(snap3 != nullptr);
        REQUIRE(snap3->reused_rows >= 160);
        REQUIRE(snap3->reused_rows <= 180);
        snap2->reuse_final_graph = false;
        builder.Build(partial_ref, partial_ids, partial_rows, &partial_sources, snap2.get());
        for (const auto id : partial_ids) {
            vsag::Vector<vsag::InnerIdType> a(allocator), b(allocator);
            partial_warm->GetNeighbors(id, a);
            partial_ref->GetNeighbors(id, b);
            REQUIRE(a == b);
        }
    }
    REQUIRE(tracking->CurrentBytes() == 0);
}

TEST_CASE("PiPNN warm splits preserve depth and stagger leaf refresh", "[ut][pipnn_cache]") {
    constexpr uint64_t dim = 16;
    constexpr uint64_t count = 200;
    constexpr uint64_t degree = 8;
    auto common = MakeCommonParam(dim);
    auto* allocator = common.allocator_.get();
    vsag::PiPNNGraphBuilderParameter param;
    param.max_leaf_size = 40;
    param.min_leaf_size = 4;
    param.leader_sample_rate = 0.12F;
    param.fanout = {2};
    vsag::PiPNNGraphBuilder builder(param, dim, common.metric_, allocator);
    std::vector<float> vectors((count + 20) * dim);
    std::mt19937 rng(3493);
    std::normal_distribution<float> dist;
    for (auto& value : vectors) {
        value = dist(rng);
    }
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    std::vector<std::string> sources;
    for (uint32_t i = 0; i < count; ++i) {
        ids.push_back(i);
        sources.push_back(std::to_string(i));
    }
    auto graph = MakeGraph(common, count + 20, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> cache;
    builder.Build(graph, ids, MakeRows(vectors, ids, dim, allocator), &sources, nullptr, &cache);
    REQUIRE(cache->has_route);
    REQUIRE(cache->leaf_reuse_age.size() >= 8);
    std::set<uint16_t> ages(cache->leaf_reuse_age.begin(), cache->leaf_reuse_age.end());
    REQUIRE(ages.size() == 8);

    // Force full, disjoint children. New points visit two root children, then use fanout one.
    cache->route = {};
    cache->route.fanout = 2;
    cache->route.leaders = {0, 40, 80, 120, 160};
    cache->route.children.resize(5);
    cache->leaf_offsets.clear();
    for (uint32_t i = 0; i < 5; ++i) {
        cache->route.children[i].leaf = i;
        cache->leaf_offsets.push_back(i * 40);
    }
    cache->leaf_offsets.push_back(count);
    cache->leaf_members.assign(ids.begin(), ids.end());
    cache->leaf_reuse_age.assign(5, 0);
    for (uint32_t i = count; i < count + 20; ++i) {
        ids.push_back(i);
        sources.push_back(std::to_string(i));
    }
    std::shared_ptr<vsag::PiPNNBuildCache> next;
    builder.Build(graph, ids, MakeRows(vectors, ids, dim, allocator), &sources, cache.get(), &next);
    REQUIRE(next->has_route);
    REQUIRE(next->reused_rows == count);
    REQUIRE(next->leaf_members.size() == count + 2 * 20);
    bool split = false;
    for (const auto& child : next->route.children) {
        if (not child.children.empty()) {
            split = true;
            CHECK(child.fanout == 1);
        }
    }
    REQUIRE(split);
    RequireGraphInvariants(graph, ids, degree, allocator);
}

TEST_CASE("PiPNN repairs a disconnected warm subset with a surviving reservoir edge",
          "[ut][pipnn_cache]") {
    constexpr uint64_t dim = 8;
    constexpr uint32_t count = 64;
    constexpr uint32_t degree = 12;
    auto common = MakeCommonParam(dim);
    auto* allocator = common.allocator_.get();
    auto vectors = MakeVectors(count + 1, dim);
    vsag::Vector<vsag::InnerIdType> ids(allocator);
    std::vector<std::string> sources;
    for (uint32_t i = 0; i <= count; ++i) {
        ids.push_back(count - i);
        sources.push_back(std::to_string(i));
    }
    vsag::PiPNNGraphBuilderParameter param;
    vsag::PiPNNGraphBuilder builder(param, dim, common.metric_, allocator);
    auto graph = MakeGraph(common, ids.size(), degree);
    std::shared_ptr<vsag::PiPNNBuildCache> cache;
    builder.Build(graph, ids, MakeRows(vectors, ids, dim, allocator), &sources, nullptr, &cache);
    // Two cycles with three incoming links per row. Only row zero can reach the
    // second cycle through a spare candidate. Losing one shared candidate on 16 rows
    // leaves only 75% eligible until the guarded rows are counted.
    cache->offsets.assign(1, 0);
    cache->graph_offsets.assign(1, 0);
    cache->targets.clear();
    cache->graph_targets.clear();
    for (uint32_t i = 0; i <= count; ++i) {
        std::set<uint32_t> candidates;
        const uint32_t base = i < 32 ? 0 : 32;
        for (uint32_t j = 1; j <= degree; ++j) {
            const auto target = base + (i + j) % 32;
            candidates.insert(target);
            if (j <= 3) {
                cache->graph_targets.push_back(target);
            }
        }
        if (i < 16) {
            candidates.erase(i + degree);
            candidates.insert(count);
        }
        if (i == 0) {
            candidates.erase(11);
            candidates.insert(32);
        }
        cache->targets.insert(cache->targets.end(), candidates.begin(), candidates.end());
        cache->offsets.push_back(cache->targets.size());
        cache->graph_offsets.push_back(cache->graph_targets.size());
    }
    cache->distances.assign(cache->targets.size(), 1);
    cache->hashes.assign(cache->targets.size(), 0);
    cache->graph_distances.assign(cache->graph_targets.size(), 1);
    ids.pop_back();
    sources.pop_back();
    auto rows = MakeRows(vectors, ids, dim, allocator);
    vsag::BuildCache output(allocator);
    builder.Build(graph, ids, rows, &sources, cache.get(), &output.pipnn);
    REQUIRE(output.pipnn->reused_rows == count);
    REQUIRE(output.pipnn->reused_graph_rows == count - 1);
    vsag::Vector<vsag::InnerIdType> neighbors(allocator);
    graph->GetNeighbors(ids[0], neighbors);
    REQUIRE(neighbors.size() == 4);
    CHECK(neighbors.back() == ids[32]);
    RequireGraphInvariants(graph, ids, degree, allocator);

    std::stringstream wire;
    vsag::IOStreamWriter writer(wire);
    output.Serialize(writer);
    vsag::IOStreamReader reader(wire);
    vsag::BuildCache restored(allocator);
    restored.Deserialize(reader);
    REQUIRE(restored.pipnn->graph_offsets[1] == 4);
    CHECK(restored.pipnn->graph_targets[3] == 32);
    builder.Build(graph, ids, rows, &sources, cache.get());
    vsag::Vector<vsag::InnerIdType> actual(allocator);
    graph->GetNeighbors(ids[0], actual);
    CHECK(actual == neighbors);

    // Without the guarded relaxation, the same snapshot must fall back to a cold build.
    cache->strict_tie_order = true;
    builder.Build(graph, ids, rows, &sources, cache.get(), &output.pipnn);
    REQUIRE(output.pipnn->reused_rows == 0);
}

TEST_CASE("PiPNN warm build reuses route tree, lazy sketches, and relaxed tie order",
          "[ut][pipnn_cache]") {
    constexpr uint64_t dim = 16;
    constexpr uint64_t total = 240;
    constexpr uint64_t degree = 8;
    auto common = MakeCommonParam(dim);
    auto* allocator = common.allocator_.get();
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();

    std::vector<float> vectors(total * dim);
    std::mt19937 rng(314159);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& value : vectors) {
        value = dist(rng);
    }

    vsag::PiPNNGraphBuilderParameter param;
    param.max_leaf_size = 48;
    param.min_leaf_size = 8;
    param.leaf_neighbor_count = 6;
    param.reservoir_size = 32;
    param.leader_sample_rate = 0.05F;
    param.fanout = {2, 2};
    vsag::PiPNNGraphBuilder builder(param, dim, common.metric_, allocator, pool.get(), 4);

    vsag::Vector<vsag::InnerIdType> ids1(allocator);
    std::vector<std::string> sources1;
    for (uint32_t i = 0; i < 200; ++i) {
        ids1.push_back(i);
        sources1.push_back("doc-" + std::to_string(i));
    }
    auto rows1 = MakeRows(vectors, ids1, dim, allocator);
    auto g1 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap1;
    builder.Build(g1, ids1, rows1, &sources1, nullptr, &snap1);
    REQUIRE(snap1 != nullptr);
    REQUIRE(snap1->has_route);
    REQUIRE(snap1->leaf_offsets.size() >= 2);
    REQUIRE(snap1->leaf_reuse_age.size() == snap1->leaf_offsets.size() - 1);

    // Shuffled/reversed inner IDs with default strict_tie_order=false still reuse all clean rows.
    vsag::Vector<vsag::InnerIdType> rev_ids(allocator);
    for (uint32_t i = 0; i < 200; ++i) {
        rev_ids.push_back(199 - i);
    }
    auto g_rev = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap_rev;
    builder.Build(g_rev, rev_ids, rows1, &sources1, snap1.get(), &snap_rev);
    REQUIRE(snap_rev != nullptr);
    REQUIRE(snap_rev->reused_rows == 200);
    REQUIRE(snap_rev->reused_graph_rows == 200);
    REQUIRE(snap_rev->has_route);

    // Partial overlap with growth triggers incremental route reuse, splits, and lazy sketches.
    vsag::Vector<vsag::InnerIdType> ids2(allocator);
    std::vector<std::string> sources2;
    for (uint32_t i = 0; i < 194; ++i) {
        ids2.push_back(i);
        sources2.push_back("doc-" + std::to_string(i));
    }
    for (uint32_t i = 200; i < 224; ++i) {
        ids2.push_back(i);
        sources2.push_back("doc-" + std::to_string(i));
    }
    auto rows2 = MakeRows(vectors, ids2, dim, allocator);
    auto g2 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap2;
    builder.Build(g2, ids2, rows2, &sources2, snap1.get(), &snap2);
    REQUIRE(snap2 != nullptr);
    REQUIRE(snap2->reused_rows >= 180);
    REQUIRE(snap2->reused_graph_rows > 0);
    REQUIRE(snap2->has_route);
    RequireGraphInvariants(g2, ids2, degree, allocator);
}

TEST_CASE("PiPNN CNG partial warm build reuses unaffected final rows", "[ut][pipnn_cache][cng]") {
    constexpr uint64_t dim = 16;
    constexpr uint64_t total = 160;
    constexpr uint64_t degree = 8;
    auto common = MakeCommonParam(dim);
    auto* allocator = common.allocator_.get();

    std::vector<float> vectors(total * dim);
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& value : vectors) {
        value = dist(rng);
    }

    vsag::PiPNNGraphBuilderParameter param;
    param.max_leaf_size = 48;
    param.min_leaf_size = 8;
    param.leaf_neighbor_count = 8;
    param.reservoir_size = 32;
    param.cng_reverse = true;
    vsag::PiPNNGraphBuilder builder(param, dim, common.metric_, allocator);

    vsag::Vector<vsag::InnerIdType> ids1(allocator);
    std::vector<std::string> sources1;
    for (uint32_t i = 0; i < 140; ++i) {
        ids1.push_back(i);
        sources1.push_back("cng-" + std::to_string(i));
    }
    auto rows1 = MakeRows(vectors, ids1, dim, allocator);
    auto g1 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap1;
    builder.Build(g1, ids1, rows1, &sources1, nullptr, &snap1);
    REQUIRE(snap1 != nullptr);
    REQUIRE(snap1->has_cng_final);

    vsag::Vector<vsag::InnerIdType> ids2(allocator);
    std::vector<std::string> sources2;
    for (uint32_t i = 0; i < 135; ++i) {
        ids2.push_back(i);
        sources2.push_back("cng-" + std::to_string(i));
    }
    for (uint32_t i = 140; i < 145; ++i) {
        ids2.push_back(i);
        sources2.push_back("cng-" + std::to_string(i));
    }
    auto rows2 = MakeRows(vectors, ids2, dim, allocator);
    auto g2_warm = MakeGraph(common, total, degree);
    auto g2_ref = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap2;
    builder.Build(g2_warm, ids2, rows2, &sources2, snap1.get(), &snap2);
    REQUIRE(snap2 != nullptr);
    REQUIRE(snap2->reused_rows >= 120);
    REQUIRE(snap2->reused_graph_rows > 0);
    REQUIRE(snap2->has_cng_final);
    RequireGraphInvariants(g2_warm, ids2, degree, allocator);

    snap1->reuse_final_graph = false;
    builder.Build(g2_ref, ids2, rows2, &sources2, snap1.get());
    for (const auto id : ids2) {
        vsag::Vector<vsag::InnerIdType> a(allocator), b(allocator);
        g2_warm->GetNeighbors(id, a);
        g2_ref->GetNeighbors(id, b);
        REQUIRE(a == b);
    }
}

TEST_CASE("PiPNN native FP16 and BF16 warm build reuses snapshots", "[ut][pipnn_cache]") {
    const auto dtype = GENERATE(vsag::DataTypes::DATA_TYPE_FP16, vsag::DataTypes::DATA_TYPE_BF16);
    constexpr uint64_t dim = 16;
    constexpr uint64_t total = 140;
    constexpr uint64_t degree = 8;
    auto common = MakeCommonParam(dim);
    auto* allocator = common.allocator_.get();

    std::vector<uint16_t> raw(total * dim);
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& value : raw) {
        const float sample = dist(rng);
        value = dtype == vsag::DataTypes::DATA_TYPE_FP16 ? vsag::generic::FloatToFP16(sample)
                                                         : vsag::generic::FloatToBF16(sample);
    }

    vsag::PiPNNGraphBuilderParameter param;
    param.max_leaf_size = 48;
    param.min_leaf_size = 8;
    param.leaf_neighbor_count = 8;
    param.reservoir_size = 32;
    param.leader_sample_rate = 0.05F;
    param.fanout = {2, 2};
    vsag::PiPNNGraphBuilder builder(param, dim, common.metric_, allocator);

    vsag::Vector<vsag::InnerIdType> ids1(allocator);
    vsag::Vector<const uint16_t*> rows1(allocator);
    std::vector<std::string> sources1;
    for (uint32_t i = 0; i < 120; ++i) {
        ids1.push_back(i);
        rows1.push_back(raw.data() + static_cast<uint64_t>(i) * dim);
        sources1.push_back("h-" + std::to_string(i));
    }
    auto g1 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap1;
    builder.Build(g1, ids1, rows1, dtype, sources1.data(), sources1.size(), nullptr, &snap1);
    REQUIRE(snap1 != nullptr);
    REQUIRE(snap1->SourceIdCount() == 120);

    vsag::Vector<vsag::InnerIdType> ids2(allocator);
    vsag::Vector<const uint16_t*> rows2(allocator);
    std::vector<std::string> sources2;
    for (uint32_t i = 0; i < 116; ++i) {
        ids2.push_back(i);
        rows2.push_back(raw.data() + static_cast<uint64_t>(i) * dim);
        sources2.push_back("h-" + std::to_string(i));
    }
    for (uint32_t i = 120; i < 126; ++i) {
        ids2.push_back(i);
        rows2.push_back(raw.data() + static_cast<uint64_t>(i) * dim);
        sources2.push_back("h-" + std::to_string(i));
    }
    auto g2 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap2;
    builder.Build(g2, ids2, rows2, dtype, sources2.data(), sources2.size(), snap1.get(), &snap2);
    REQUIRE(snap2 != nullptr);
    REQUIRE(snap2->reused_rows >= 105);
    REQUIRE(snap2->reused_graph_rows > 0);
    RequireGraphInvariants(g2, ids2, degree, allocator);
}

TEST_CASE("PiPNN route cache handles deleted leaders on partial and subset warm builds",
          "[ut][pipnn_cache]") {
    constexpr uint64_t dim = 16;
    constexpr uint64_t base_count = 240;
    constexpr uint64_t total = 260;
    constexpr uint64_t degree = 8;
    auto common = MakeCommonParam(dim);
    auto* allocator = common.allocator_.get();

    std::vector<float> vectors(total * dim);
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    for (auto& value : vectors) {
        value = dist(rng);
    }

    vsag::PiPNNGraphBuilderParameter param;
    param.max_leaf_size = 48;
    param.min_leaf_size = 8;
    param.leaf_neighbor_count = 6;
    param.reservoir_size = 32;
    param.leader_sample_rate = 0.05F;
    param.fanout = {2, 2};
    vsag::PiPNNGraphBuilder builder(param, dim, common.metric_, allocator);

    vsag::Vector<vsag::InnerIdType> ids1(allocator);
    std::vector<std::string> sources1;
    for (uint32_t i = 0; i < base_count; ++i) {
        ids1.push_back(i);
        sources1.push_back("rt-" + std::to_string(i));
    }
    auto rows1 = MakeRows(vectors, ids1, dim, allocator);
    auto g1 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap1;
    builder.Build(g1, ids1, rows1, &sources1, nullptr, &snap1);
    REQUIRE(snap1 != nullptr);
    REQUIRE(snap1->has_route);
    REQUIRE(snap1->route.leaders.size() >= 6);
    const uint64_t orig_leaders = snap1->route.leaders.size();

    // Case 1: partial overlap with 1 root leader deleted (>=70% survive) prunes and reuses route.
    const uint32_t drop_one = snap1->route.leaders.front();
    vsag::Vector<vsag::InnerIdType> ids2(allocator);
    std::vector<std::string> sources2;
    for (uint32_t i = 0; i < base_count; ++i) {
        if (i == drop_one) {
            continue;
        }
        ids2.push_back(i);
        sources2.push_back("rt-" + std::to_string(i));
    }
    for (uint32_t i = base_count; i < base_count + 10; ++i) {
        ids2.push_back(i);
        sources2.push_back("rt-" + std::to_string(i));
    }
    auto rows2 = MakeRows(vectors, ids2, dim, allocator);
    auto g2 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap2;
    builder.Build(g2, ids2, rows2, &sources2, snap1.get(), &snap2);
    REQUIRE(snap2 != nullptr);
    REQUIRE(snap2->has_route);
    REQUIRE(snap2->reused_rows >= 220);
    REQUIRE(snap2->route.leaders.size() == orig_leaders - 1);
    RequireGraphInvariants(g2, ids2, degree, allocator);

    // Case 2: partial overlap with >30% root leaders deleted falls back to full partition cleanly.
    std::set<uint32_t> drop_many;
    const uint64_t to_drop = (orig_leaders * 40 + 99) / 100;
    for (uint64_t k = 0; k < to_drop; ++k) {
        drop_many.insert(snap1->route.leaders[k]);
    }
    vsag::Vector<vsag::InnerIdType> ids3(allocator);
    std::vector<std::string> sources3;
    for (uint32_t i = 0; i < base_count; ++i) {
        if (drop_many.count(i) > 0) {
            continue;
        }
        ids3.push_back(i);
        sources3.push_back("rt-" + std::to_string(i));
    }
    for (uint32_t i = base_count; i < base_count + 6; ++i) {
        ids3.push_back(i);
        sources3.push_back("rt-" + std::to_string(i));
    }
    auto rows3 = MakeRows(vectors, ids3, dim, allocator);
    auto g3 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap3;
    builder.Build(g3, ids3, rows3, &sources3, snap1.get(), &snap3);
    REQUIRE(snap3 != nullptr);
    REQUIRE(snap3->has_route);
    REQUIRE(snap3->reused_rows >= 200);
    RequireGraphInvariants(g3, ids3, degree, allocator);

    // Case 3: 100%-hit shrinking subset with 1 root leader deleted still preserves pruned route.
    vsag::Vector<vsag::InnerIdType> ids4(allocator);
    std::vector<std::string> sources4;
    for (uint32_t i = 0; i < base_count; ++i) {
        if (i == drop_one) {
            continue;
        }
        ids4.push_back(i);
        sources4.push_back("rt-" + std::to_string(i));
    }
    auto rows4 = MakeRows(vectors, ids4, dim, allocator);
    auto g4 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap4;
    builder.Build(g4, ids4, rows4, &sources4, snap1.get(), &snap4);
    REQUIRE(snap4 != nullptr);
    REQUIRE(snap4->reused_rows == ids4.size());
    REQUIRE(snap4->has_route);
    REQUIRE(snap4->route.leaders.size() == orig_leaders - 1);
    RequireGraphInvariants(g4, ids4, degree, allocator);
}

TEST_CASE("PiPNN relaxed tie order preserves neighbor quality under shuffled IDs",
          "[ut][pipnn_cache]") {
    constexpr uint64_t dim = 16;
    constexpr uint64_t total = 220;
    constexpr uint64_t degree = 12;
    auto common = MakeCommonParam(dim);
    auto* allocator = common.allocator_.get();

    // Quantized integer coordinates create genuine BF16 distance ties.
    std::vector<float> vectors(total * dim);
    std::mt19937 rng(98765);
    std::uniform_int_distribution<int> coord(-2, 2);
    for (auto& value : vectors) {
        value = static_cast<float>(coord(rng));
    }

    vsag::PiPNNGraphBuilderParameter param;
    param.max_leaf_size = 64;
    param.min_leaf_size = 8;
    param.leaf_neighbor_count = 8;
    param.reservoir_size = 32;
    param.leader_sample_rate = 0.05F;
    param.fanout = {2, 2};
    vsag::PiPNNGraphBuilder builder(param, dim, common.metric_, allocator);

    vsag::Vector<vsag::InnerIdType> ids1(allocator);
    std::vector<std::string> sources1;
    for (uint32_t i = 0; i < 200; ++i) {
        ids1.push_back(i);
        sources1.push_back("tie-" + std::to_string(i));
    }
    auto rows1 = MakeRows(vectors, ids1, dim, allocator);
    auto g1 = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap1;
    builder.Build(g1, ids1, rows1, &sources1, nullptr, &snap1);
    REQUIRE(snap1 != nullptr);

    // Reverse IDs with 95% overlap to stress equal-distance tie-break remapping.
    std::vector<uint32_t> order;
    for (uint32_t i = 0; i < 190; ++i) {
        order.push_back(i);
    }
    for (uint32_t i = 200; i < 210; ++i) {
        order.push_back(i);
    }
    std::reverse(order.begin(), order.end());
    vsag::Vector<vsag::InnerIdType> ids2(allocator);
    vsag::Vector<const float*> rows2(allocator);
    std::vector<std::string> sources2;
    for (uint32_t idx = 0; idx < order.size(); ++idx) {
        ids2.push_back(idx);
        rows2.push_back(vectors.data() + static_cast<uint64_t>(order[idx]) * dim);
        sources2.push_back("tie-" + std::to_string(order[idx]));
    }

    auto g_relaxed = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap_relaxed;
    snap1->strict_tie_order = false;
    builder.Build(g_relaxed, ids2, rows2, &sources2, snap1.get(), &snap_relaxed);

    auto g_strict = MakeGraph(common, total, degree);
    std::shared_ptr<vsag::PiPNNBuildCache> snap_strict;
    snap1->strict_tie_order = true;
    builder.Build(g_strict, ids2, rows2, &sources2, snap1.get(), &snap_strict);

    auto g_cold = MakeGraph(common, total, degree);
    builder.Build(g_cold, ids2, rows2, &sources2, nullptr, nullptr);

    REQUIRE(snap_relaxed != nullptr);
    REQUIRE(snap_strict != nullptr);
    REQUIRE(snap_relaxed->reused_graph_rows >= snap_strict->reused_graph_rows);
    RequireGraphInvariants(g_relaxed, ids2, degree, allocator);

    auto avg_nearest_dist = [&](const vsag::GraphInterfacePtr& graph) {
        double sum = 0.0;
        uint64_t count = 0;
        vsag::Vector<vsag::InnerIdType> nb(allocator);
        for (uint32_t u = 0; u < ids2.size(); ++u) {
            nb.clear();
            graph->GetNeighbors(ids2[u], nb);
            REQUIRE_FALSE(nb.empty());
            float best = std::numeric_limits<float>::infinity();
            for (const auto v : nb) {
                float d = 0.0F;
                for (uint64_t j = 0; j < dim; ++j) {
                    const float diff = rows2[u][j] - rows2[v][j];
                    d += diff * diff;
                }
                best = std::min(best, d);
            }
            sum += static_cast<double>(best);
            ++count;
        }
        return sum / static_cast<double>(count);
    };
    const double cold_dist = avg_nearest_dist(g_cold);
    const double relaxed_dist = avg_nearest_dist(g_relaxed);
    REQUIRE(relaxed_dist <= cold_dist * 1.15 + 1e-3);
}
