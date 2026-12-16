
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

#include "pyramid.h"

#include <algorithm>
#include <array>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <future>
#include <numeric>
#include <sstream>

#include "datacell/sparse_graph_datacell.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index/index_impl.h"
#include "unittest.h"

namespace {

constexpr int64_t PYRAMID_RAW_VECTOR_TEST_DIM = 4;

std::shared_ptr<vsag::Index>
MakePyramidRawVectorTestIndex(const std::string& graph_type,
                              bool use_reorder,
                              vsag::MetricType metric,
                              const std::string& base_quantization_type = "fp32",
                              const std::string& precise_quantization_type = "fp32",
                              bool store_raw_vector = false) {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = PYRAMID_RAW_VECTOR_TEST_DIM;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = metric;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();

    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "precise_quantization_type": "fp32",
        "use_reorder": false,
        "max_degree": 4,
        "ef_construction": 8,
        "graph_type": "nsw",
        "no_build_levels": [0, 1],
        "index_min_size": 0,
        "store_raw_vector": false
    })");
    external_param[vsag::PYRAMID_GRAPH_TYPE].SetString(graph_type);
    external_param[vsag::PYRAMID_USE_REORDER].SetBool(use_reorder);
    external_param[vsag::PYRAMID_BASE_QUANTIZATION_TYPE].SetString(base_quantization_type);
    external_param[vsag::PYRAMID_PRECISE_QUANTIZATION_TYPE].SetString(precise_quantization_type);
    external_param[vsag::STORE_RAW_VECTOR].SetBool(store_raw_vector);
    return std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(external_param, common_param);
}

vsag::DatasetPtr
MakePyramidRawVectorTestDataset(const float* vectors,
                                const int64_t* ids,
                                const std::string* paths,
                                int64_t count) {
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(PYRAMID_RAW_VECTOR_TEST_DIM)
        ->Float32Vectors(vectors)
        ->Ids(ids)
        ->Paths(paths)
        ->Owner(false);
}

void
RequireRawVectors(const vsag::IndexPtr& index,
                  const int64_t* ids,
                  int64_t count,
                  const float* expected) {
    auto result = index->GetRawVectorByIds(ids, count);
    REQUIRE(result.has_value());
    REQUIRE(std::equal(result.value()->GetFloat32Vectors(),
                       result.value()->GetFloat32Vectors() + count * PYRAMID_RAW_VECTOR_TEST_DIM,
                       expected));
}

void
RequireStoredRawVectors(const vsag::IndexPtr& index,
                        const int64_t* ids,
                        int64_t count,
                        const float* expected) {
    auto data_result = index->GetDataByIds(ids, count);
    REQUIRE(data_result.has_value());
    REQUIRE(std::equal(data_result.value()->GetIds(), data_result.value()->GetIds() + count, ids));
    REQUIRE(
        std::equal(data_result.value()->GetFloat32Vectors(),
                   data_result.value()->GetFloat32Vectors() + count * PYRAMID_RAW_VECTOR_TEST_DIM,
                   expected));

    auto flagged_result =
        index->GetDataByIdsWithFlag(ids, count, DATA_FLAG_ID | DATA_FLAG_FLOAT32_VECTOR);
    REQUIRE(flagged_result.has_value());
    REQUIRE(std::equal(
        flagged_result.value()->GetFloat32Vectors(),
        flagged_result.value()->GetFloat32Vectors() + count * PYRAMID_RAW_VECTOR_TEST_DIM,
        expected));
}

}  // namespace

TEST_CASE("Split function tests", "[ut][pyramid]") {
    SECTION("Empty input string") {
        auto result = vsag::split("", ',');
        REQUIRE(result.empty());
    }

    SECTION("No delimiters in string") {
        auto result = vsag::split("hello", ',');
        REQUIRE(result == std::vector<std::string>{"hello"});
    }

    SECTION("Delimiter at start") {
        auto result = vsag::split(",hello,world", ',');
        REQUIRE(result == std::vector<std::string>{"hello", "world"});
    }

    SECTION("Delimiter at end") {
        auto result = vsag::split("hello,world,", ',');
        REQUIRE(result == std::vector<std::string>{"hello", "world"});
    }

    SECTION("Multiple consecutive delimiters") {
        auto result = vsag::split("a,,b,,,c", ',');
        REQUIRE(result == std::vector<std::string>{"a", "b", "c"});
    }

    SECTION("Normal split with multiple tokens") {
        auto result = vsag::split("one,two,three", ',');
        REQUIRE(result == std::vector<std::string>{"one", "two", "three"});
    }

    SECTION("All delimiters") {
        auto result = vsag::split(",,,", ',');
        REQUIRE(result.empty());
    }

    SECTION("Mixed delimiters and spaces") {
        auto result = vsag::split("  , hello,  world  ", ',');
        REQUIRE(result == std::vector<std::string>{"  ", " hello", "  world  "});
    }
}

TEST_CASE("Pyramid raw-vector capability does not imply stored raw data",
          "[ut][pyramid][raw_vector][pipnn]") {
    const auto graph_type =
        GENERATE(std::string("nsw"), std::string("odescent"), std::string("pipnn"));
    const auto use_reorder = GENERATE(false, true);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    CAPTURE(graph_type, use_reorder, metric);

    const auto base_quantization_type = use_reorder ? "sq8" : "fp32";
    auto index =
        MakePyramidRawVectorTestIndex(graph_type, use_reorder, metric, base_quantization_type);
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS));

    constexpr int64_t count = 3;
    std::array<float, count* PYRAMID_RAW_VECTOR_TEST_DIM> vectors = {
        0.125F, 0.25F, 0.5F, 1.0F, 1.0F, 2.0F, 3.0F, 4.0F, 4.0F, 3.0F, 2.0F, 1.0F};
    std::array<int64_t, count> ids = {10, 42, 1001};
    std::array<std::string, count> paths = {"tenant/a", "tenant/b", "tenant/c"};
    auto dataset = MakePyramidRawVectorTestDataset(vectors.data(), ids.data(), paths.data(), count);
    auto build_result = index->Build(dataset);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());

    std::array<int64_t, 2> requested_ids = {1001, 10};
    std::array<float, 2 * PYRAMID_RAW_VECTOR_TEST_DIM> requested_vectors = {
        4.0F, 3.0F, 2.0F, 1.0F, 0.125F, 0.25F, 0.5F, 1.0F};
    RequireRawVectors(index, requested_ids.data(), requested_ids.size(), requested_vectors.data());

    auto data_result = index->GetDataByIds(requested_ids.data(), requested_ids.size());
    REQUIRE(data_result.has_value());
    REQUIRE(data_result.value()->GetFloat32Vectors() == nullptr);
    REQUIRE_FALSE(index
                      ->GetDataByIdsWithFlag(requested_ids.data(),
                                             requested_ids.size(),
                                             DATA_FLAG_ID | DATA_FLAG_FLOAT32_VECTOR)
                      .has_value());

    std::array<float, PYRAMID_RAW_VECTOR_TEST_DIM> added_vector = {8.0F, 6.0F, 4.0F, 2.0F};
    std::array<int64_t, 1> added_id = {77};
    std::array<std::string, 1> added_path = {"tenant/d"};
    auto add_result = index->Add(MakePyramidRawVectorTestDataset(
        added_vector.data(), added_id.data(), added_path.data(), added_id.size()));
    REQUIRE(add_result.has_value());
    REQUIRE(add_result.value().empty());
    RequireRawVectors(index, added_id.data(), added_id.size(), added_vector.data());

    auto binary_set = index->Serialize();
    REQUIRE(binary_set.has_value());
    auto restored =
        MakePyramidRawVectorTestIndex(graph_type, use_reorder, metric, base_quantization_type);
    REQUIRE(restored->Deserialize(binary_set.value()).has_value());
    RequireRawVectors(restored, added_id.data(), added_id.size(), added_vector.data());
    auto restored_data = restored->GetDataByIds(added_id.data(), added_id.size());
    REQUIRE(restored_data.has_value());
    REQUIRE(restored_data.value()->GetFloat32Vectors() == nullptr);
}

TEST_CASE("Pyramid stores exact raw vectors when requested", "[ut][pyramid][raw_vector][pipnn]") {
    const auto graph_type =
        GENERATE(std::string("nsw"), std::string("odescent"), std::string("pipnn"));
    const auto use_reorder = GENERATE(false, true);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_COSINE);
    const auto base_quantization_type = GENERATE(std::string("fp32"), std::string("sq8"));
    CAPTURE(graph_type, use_reorder, metric, base_quantization_type);

    auto index = MakePyramidRawVectorTestIndex(
        graph_type, use_reorder, metric, base_quantization_type, "fp32", true);
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS));

    constexpr int64_t count = 3;
    std::array<float, count* PYRAMID_RAW_VECTOR_TEST_DIM> vectors = {
        0.125F, 0.25F, 0.5F, 1.0F, 1.0F, 2.0F, 3.0F, 4.0F, 4.0F, 3.0F, 2.0F, 1.0F};
    std::array<int64_t, count> ids = {10, 42, 1001};
    std::array<std::string, count> paths = {"tenant/a", "tenant/b", "tenant/c"};
    auto dataset = MakePyramidRawVectorTestDataset(vectors.data(), ids.data(), paths.data(), count);
    auto build_result = index->Build(dataset);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());

    std::array<int64_t, 2> requested_ids = {1001, 10};
    std::array<float, 2 * PYRAMID_RAW_VECTOR_TEST_DIM> requested_vectors = {
        4.0F, 3.0F, 2.0F, 1.0F, 0.125F, 0.25F, 0.5F, 1.0F};
    RequireRawVectors(index, requested_ids.data(), requested_ids.size(), requested_vectors.data());
    RequireStoredRawVectors(
        index, requested_ids.data(), requested_ids.size(), requested_vectors.data());

    std::array<float, PYRAMID_RAW_VECTOR_TEST_DIM> added_vector = {8.0F, 6.0F, 4.0F, 2.0F};
    std::array<int64_t, 1> added_id = {77};
    std::array<std::string, 1> added_path = {"tenant/d"};
    auto add_result = index->Add(MakePyramidRawVectorTestDataset(
        added_vector.data(), added_id.data(), added_path.data(), added_id.size()));
    REQUIRE(add_result.has_value());
    REQUIRE(add_result.value().empty());
    RequireRawVectors(index, added_id.data(), added_id.size(), added_vector.data());

    auto binary_set = index->Serialize();
    REQUIRE(binary_set.has_value());
    auto restored = MakePyramidRawVectorTestIndex(
        graph_type, use_reorder, metric, base_quantization_type, "fp32", true);
    REQUIRE(restored->Deserialize(binary_set.value()).has_value());
    RequireRawVectors(
        restored, requested_ids.data(), requested_ids.size(), requested_vectors.data());
    RequireStoredRawVectors(
        restored, requested_ids.data(), requested_ids.size(), requested_vectors.data());

    const int64_t missing_id = -1;
    REQUIRE_FALSE(index->GetRawVectorByIds(&missing_id, 1).has_value());
}

TEST_CASE("Pyramid does not advertise unavailable raw vectors", "[ut][pyramid][raw_vector]") {
    const auto unsupported_index = GENERATE_COPY(
        MakePyramidRawVectorTestIndex("nsw", false, vsag::MetricType::METRIC_TYPE_L2SQR, "sq8"),
        MakePyramidRawVectorTestIndex("nsw", false, vsag::MetricType::METRIC_TYPE_COSINE, "fp32"));

    REQUIRE_FALSE(
        unsupported_index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS));
    const int64_t id = 1;
    REQUIRE_FALSE(unsupported_index->GetRawVectorByIds(&id, 1).has_value());
}

TEST_CASE("Pyramid ODescent build registers non-contiguous external ids",
          "[ut][pyramid][raw_vector]") {
    auto index = MakePyramidRawVectorTestIndex(
        "odescent", false, vsag::MetricType::METRIC_TYPE_L2SQR, "sq8", "fp32", true);
    std::array<float, 2 * PYRAMID_RAW_VECTOR_TEST_DIM> vectors = {
        0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F};
    std::array<int64_t, 2> ids = {42, 1001};
    std::array<std::string, 2> paths = {"tenant/a", "tenant/b"};

    auto build_result = index->Build(
        MakePyramidRawVectorTestDataset(vectors.data(), ids.data(), paths.data(), ids.size()));
    REQUIRE(build_result.has_value());
    RequireRawVectors(index, ids.data(), ids.size(), vectors.data());
}

TEST_CASE("Pyramid IndexNode allows concurrent existing-child lookup",
          "[ut][pyramid][index_node]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto graph_param = std::make_shared<vsag::SparseGraphDatacellParameter>();
    vsag::IndexNode node(allocator.get(), graph_param, 1);
    auto* expected = node.GetChild("existing", true);
    const bool need_init = GENERATE(false, true);

    std::shared_lock node_lock(node.mutex_);
    std::promise<void> started;
    auto started_future = started.get_future();
    auto lookup = std::async(std::launch::async, [&]() {
        started.set_value();
        return node.GetChild("existing", need_init);
    });
    started_future.wait();
    const bool completed_while_shared =
        lookup.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    node_lock.unlock();

    REQUIRE(lookup.get() == expected);
    REQUIRE(completed_while_shared);
}

TEST_CASE("Pyramid IndexNode preserves child creation semantics", "[ut][pyramid][index_node]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto graph_param = std::make_shared<vsag::SparseGraphDatacellParameter>();
    vsag::IndexNode node(allocator.get(), graph_param, 1);
    REQUIRE(node.GetChild("missing", false) == nullptr);

    std::promise<void> start;
    auto ready = start.get_future().share();
    std::array<std::future<vsag::IndexNode*>, 8> children;
    for (auto& child : children) {
        child = std::async(std::launch::async, [&]() {
            ready.wait();
            return node.GetChild("shared", true);
        });
    }
    start.set_value();
    auto* expected = children[0].get();
    REQUIRE(expected != nullptr);
    for (uint64_t i = 1; i < children.size(); ++i) {
        REQUIRE(children[i].get() == expected);
    }
    REQUIRE(node.GetChild("shared", false) == expected);
    REQUIRE(node.GetChild("missing", false) == nullptr);
}

namespace vsag {

class PyramidPiPNNTestPeer {
public:
    static void
    CheckPiPNNGraphs(Pyramid& index,
                     const float* vectors,
                     uint64_t count,
                     uint64_t dim,
                     const std::unordered_map<std::string, uint64_t>& expected_root_degrees) {
        uint64_t checked_graphs = 0;
        const auto check_graph = [&](const GraphInterfacePtr& graph, float alpha) {
            Vector<InnerIdType> ids(index.allocator_);
            for (InnerIdType id = 0; id < static_cast<InnerIdType>(count); ++id) {
                if (graph->CheckIdExists(id)) {
                    ids.emplace_back(id);
                }
            }
            REQUIRE_FALSE(ids.empty());
            REQUIRE(ids.size() == graph->TotalCount());
            auto policy = index.pipnn_param_;
            policy.alpha = alpha;
            auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
            graph_param->max_degree_ = graph->MaximumDegree();
            auto expected = std::make_shared<SparseGraphDataCell>(graph_param, index.allocator_);
            expected->SetMaxCapacity(static_cast<InnerIdType>(count));
            Vector<const float*> rows(index.allocator_);
            for (auto id : ids) {
                rows.emplace_back(vectors + static_cast<uint64_t>(id) * dim);
            }
            PiPNNGraphBuilder builder(policy, dim, MetricType::METRIC_TYPE_L2SQR, index.allocator_);
            builder.Build(expected, ids, rows);
            Vector<InnerIdType> actual_neighbors(index.allocator_);
            Vector<InnerIdType> expected_neighbors(index.allocator_);
            for (auto id : ids) {
                graph->GetNeighbors(id, actual_neighbors);
                expected->GetNeighbors(id, expected_neighbors);
                std::sort(actual_neighbors.begin(), actual_neighbors.end());
                std::sort(expected_neighbors.begin(), expected_neighbors.end());
                REQUIRE(actual_neighbors == expected_neighbors);
            }
            ++checked_graphs;
        };
        for (const auto& entry : index.hierarchies_) {
            const auto& name = entry.first;
            const auto& hierarchy = entry.second;
            const auto deg_it = expected_root_degrees.find(name);
            REQUIRE(deg_it != expected_root_degrees.end());
            REQUIRE(hierarchy->root->status_ == IndexNode::Status::GRAPH);
            REQUIRE(hierarchy->root->graph_->MaximumDegree() == deg_it->second);
            const auto walk = [&](const auto& self, IndexNode& node) -> void {
                if (node.status_ == IndexNode::Status::GRAPH) {
                    check_graph(node.graph_, hierarchy->alpha);
                }
                for (const auto& [key, child] : node.children_) {
                    self(self, *child);
                }
            };
            walk(walk, *hierarchy->root);
        }
        REQUIRE(checked_graphs > 0);
    }
};

}  // namespace vsag

TEST_CASE("Pyramid PiPNN preserves vectors after duplicate label filtering",
          "[ut][pyramid][pipnn][duplicate_label_mapping]") {
    constexpr int64_t dim = 32;
    constexpr int64_t count = 96;
    const uint64_t threads = GENERATE(1, 4);
    CAPTURE(threads);
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    auto external = vsag::JsonType::Parse(R"({
        "graph_type": "pipnn",
        "base_quantization_type": "sq8",
        "precise_quantization_type": "fp32",
        "use_reorder": true,
        "store_raw_vector": true,
        "max_degree": 16,
        "index_min_size": 8,
        "hierarchies": ["site"]
    })");
    external["build_thread_count"].SetUint64(threads);
    auto index = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(external, common);
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> site_paths(count);
    for (int64_t row = 0; row < count; ++row) {
        site_paths[row] = row % 2 == 0 ? "tenant/a" : "tenant/b";
        for (int64_t d = 0; d < dim; ++d) {
            vectors[row * dim + d] = static_cast<float>(row) + 0.01F * static_cast<float>(d);
        }
    }
    ids[1] = ids[0];
    ids[48] = ids[47];
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths("site", site_paths.data())
                    ->Owner(false);
    auto built = index->Build(data);
    REQUIRE(built.has_value());
    REQUIRE(built.value() == std::vector<int64_t>{0, 47});
    REQUIRE(index->GetNumElements() == count - 2);

    const auto check_vectors = [&](const auto& target) {
        for (int64_t row = 0; row < count; ++row) {
            if (row == 1 or row == 48) {
                continue;
            }
            CAPTURE(row);
            auto result = target->GetRawVectorByIds(&ids[row], 1, nullptr);
            REQUIRE(result.has_value());
            const auto* actual = result.value()->GetFloat32Vectors();
            REQUIRE(
                std::equal(vectors.data() + row * dim, vectors.data() + (row + 1) * dim, actual));
        }
    };
    check_vectors(index);
    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto restored = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(external, common);
    REQUIRE(restored->DeserializeStreaming(stream).has_value());
    check_vectors(restored);
}

TEST_CASE("Pyramid adaptive PiPNN reuses the shared builder for every graph",
          "[ut][pyramid][pipnn][pyramid_pipnn_adaptive]") {
    constexpr uint64_t dim = 16;
    constexpr uint64_t count = 256;
    const auto threads = GENERATE(1, 4);
    const auto step = GENERATE(0.0F, 0.06F);
    const auto quant = GENERATE(std::string("fp32"), std::string("sq8_local"));
    CAPTURE(threads, step, quant);
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    auto config = vsag::JsonType::Parse(R"({
        "base_quantization_type":"fp32", "graph_type":"pipnn", "max_degree":8,
        "alpha":1.2, "pipnn_adaptive_pruning":true,
        "hierarchies":[{"name":"site", "alpha":1.3},
                       {"name":"category", "alpha":1.1, "max_degree":12}]
    })");
    config["build_thread_count"].SetInt(threads);
    config["pipnn_adaptive_pruning_adjust_step"].SetFloat(step);
    config["pipnn_build_quantization_type"].SetString(quant);
    auto index = std::make_shared<vsag::Pyramid>(
        vsag::Pyramid::CheckAndMappingExternalParam(config, common), common);
    std::vector<float> vectors(count * dim);
    for (uint64_t i = 0; i < count; ++i) {
        for (uint64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>(((i + 1) * (d + 3) + d * 17) % 997) / 997.0F;
        }
    }
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> site(count), category(count);
    for (uint64_t i = 0; i < count; ++i) {
        site[i] = i % 2 == 0 ? "a/x" : "b/y";
        category[i] = i % 3 == 0 ? "tech" : "news";
    }
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths("site", site.data())
                    ->Paths("category", category.data())
                    ->Owner(false);
    REQUIRE(index->Build(data).empty());
    vsag::PyramidPiPNNTestPeer::CheckPiPNNGraphs(
        *index, vectors.data(), count, dim, {{"site", 8}, {"category", 12}});
}

TEST_CASE("Pyramid PiPNN supports duplicate vectors in graph nodes",
          "[ut][pyramid][pipnn][duplicate]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 64;
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    auto external = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "graph_type": "pipnn",
        "max_degree": 16,
        "index_min_size": 0,
        "support_duplicate": true,
        "build_thread_count": 4
    })");
    auto index = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(external, common);
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "tenant/leaf");
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = 1000 + i;
        const int64_t rep = i / 2;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((rep * (d + 3) + d * 17) % 997) / 997.0F;
        }
    }
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    auto built = index->Build(data);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());

    std::string qpath = "tenant/leaf";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data() + 10 * dim)
                     ->Paths(&qpath)
                     ->Owner(false);
    auto result =
        index->KnnSearch(query, 4, R"({"pyramid":{"ef_search":64,"subindex_ef_search":64}})");
    REQUIRE(result.has_value());
    const auto* rids = result.value()->GetIds();
    const auto rdim = result.value()->GetDim();
    REQUIRE(std::find(rids, rids + rdim, ids[10]) != rids + rdim);
    REQUIRE(std::find(rids, rids + rdim, ids[11]) != rids + rdim);
}

TEST_CASE("Pyramid Build validates input dataset and rejects rebuild after mark remove",
          "[ut][pyramid][pipnn]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 16;
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();

    auto external = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "graph_type": "pipnn",
        "max_degree": 8,
        "index_min_size": 0,
        "build_thread_count": 2
    })");

    std::vector<float> vectors(count * dim, 0.25F);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "tenant/a");
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i + 1;
        vectors[i * dim] = static_cast<float>(i);
    }

    auto index = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(external, common);

    // Missing IDs
    auto no_ids = vsag::Dataset::Make()
                      ->NumElements(count)
                      ->Dim(dim)
                      ->Float32Vectors(vectors.data())
                      ->Paths(paths.data())
                      ->Owner(false);
    REQUIRE_FALSE(index->Build(no_ids).has_value());

    // Dimension mismatch
    auto wrong_dim = vsag::Dataset::Make()
                         ->NumElements(count)
                         ->Dim(dim / 2)
                         ->Ids(ids.data())
                         ->Float32Vectors(vectors.data())
                         ->Paths(paths.data())
                         ->Owner(false);
    REQUIRE_FALSE(index->Build(wrong_dim).has_value());

    // Valid build succeeds, then marking all rows removed still rejects a second Build.
    auto valid = vsag::Dataset::Make()
                     ->NumElements(count)
                     ->Dim(dim)
                     ->Ids(ids.data())
                     ->Float32Vectors(vectors.data())
                     ->Paths(paths.data())
                     ->Owner(false);
    auto built = index->Build(valid);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());

    auto removed = index->Remove(ids, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(removed.has_value());
    REQUIRE(index->GetNumElements() == 0);
    REQUIRE_FALSE(index->Build(valid).has_value());
}

TEST_CASE("Pyramid Deserialize accepts legacy ODescent max_degree footer drift",
          "[ut][pyramid][serialization]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 32;
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();

    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "tenant/a");
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i + 1;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i * 7 + d * 3) % 97) / 97.0F;
        }
    }
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths(paths.data())
                    ->Owner(false);

    // Simulate a legacy 1.0 ODescent binary whose footer recorded max_degree=24 while the
    // caller re-opens with max_degree=64.
    auto legacy_src_cfg = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "graph_type": "odescent",
        "max_degree": 24,
        "index_min_size": 8
    })");
    auto target_cfg = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "graph_type": "odescent",
        "max_degree": 64,
        "index_min_size": 8
    })");
    auto bad_codes_cfg = vsag::JsonType::Parse(R"({
        "base_quantization_type": "sq8",
        "graph_type": "odescent",
        "max_degree": 64,
        "index_min_size": 8
    })");

    auto src_index = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(legacy_src_cfg, common);
    REQUIRE(src_index->Build(data).has_value());
    std::stringstream ss;
    REQUIRE(src_index->Serialize(ss).has_value());
    const auto payload = ss.str();

    std::stringstream ok_stream(payload);
    auto ok_restored = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(target_cfg, common);
    REQUIRE(ok_restored->Deserialize(ok_stream).has_value());
    REQUIRE(ok_restored->GetNumElements() == count);

    std::stringstream bad_stream(payload);
    auto bad_restored = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(bad_codes_cfg, common);
    REQUIRE_FALSE(bad_restored->Deserialize(bad_stream).has_value());
}
