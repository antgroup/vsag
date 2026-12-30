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
#include <cmath>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <random>
#include <vector>

#include "framework/hgraph_storage.h"
#include "hgraph.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/odescent/odescent_graph_parameter.h"
#include "index/index_impl.h"
#include "index_common_param.h"
#include "pipnn_connectivity.h"
#include "unittest.h"

namespace {

vsag::IndexCommonParam
MakePiPNNCommonParam(int64_t dimensions,
                     vsag::MetricType metric = vsag::MetricType::METRIC_TYPE_L2SQR) {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = dimensions;
    common_param.metric_ = metric;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    return common_param;
}

vsag::JsonType
MakePiPNNHGraphParam() {
    return vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "base_io_type": "block_memory_io",
        "graph_io_type": "block_memory_io",
        "graph_storage_type": "flat",
        "graph_type": "pipnn",
        "max_degree": 8,
        "ef_construction": 32,
        "build_thread_count": 1
    })");
}

std::shared_ptr<vsag::IndexImpl<vsag::HGraph>>
MakePiPNNIndex(const vsag::JsonType& parameter, const vsag::IndexCommonParam& common_param) {
    return std::make_shared<vsag::IndexImpl<vsag::HGraph>>(parameter, common_param);
}

vsag::DatasetPtr
MakeDataset(std::vector<float>& vectors,
            std::vector<int64_t>& labels,
            int64_t dimensions,
            int64_t count) {
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(dimensions)
        ->Ids(labels.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
}

}  // namespace

TEST_CASE("HGraph PiPNN builds and searches with all supported metrics",
          "[ut][pipnn][hgraph][metric]") {
    constexpr int64_t dimensions = 8;
    constexpr int64_t count = 48;
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    auto common_param = MakePiPNNCommonParam(dimensions, metric);
    auto index = MakePiPNNIndex(MakePiPNNHGraphParam(), common_param);

    std::vector<float> vectors(static_cast<uint64_t>(count * dimensions));
    std::vector<int64_t> labels(static_cast<uint64_t>(count));
    for (int64_t point = 0; point < count; ++point) {
        labels[point] = 1000 + point * 7;
        for (int64_t dim = 0; dim < dimensions; ++dim) {
            vectors[point * dimensions + dim] =
                std::sin(static_cast<float>(point * 13 + dim * 5)) + point * 0.001F;
        }
        if (metric != vsag::MetricType::METRIC_TYPE_L2SQR) {
            float norm = 0.0F;
            for (int64_t dim = 0; dim < dimensions; ++dim) {
                const float value = vectors[point * dimensions + dim];
                norm += value * value;
            }
            norm = std::sqrt(norm);
            for (int64_t dim = 0; dim < dimensions; ++dim) {
                vectors[point * dimensions + dim] /= norm;
            }
        }
    }
    auto base = MakeDataset(vectors, labels, dimensions, count);
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    REQUIRE(index->GetNumElements() == count);

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dimensions)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto search_result = index->KnnSearch(query, 3, R"({"hgraph": {"ef_search": 64}})");
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() == 3);
    REQUIRE(search_result.value()->GetIds()[0] == labels[0]);
}

TEST_CASE("HGraph PiPNN reaches every isolated cluster from the routing layer",
          "[ut][pipnn][hgraph][connectivity]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 128;
    const bool split = GENERATE(false, true);
    auto param = MakePiPNNHGraphParam();
    param["max_degree"].SetInt(16);
    param["ef_construction"].SetInt(80);
    if (split) {
        param["base_quantization_type"].SetString("rabitq");
        param["precise_quantization_type"].SetString("rabitq");
        param["rabitq_bits_per_dim_base"].SetInt(3);
        param["rabitq_bits_per_dim_precise"].SetInt(5);
        param["rabitq_split_cluster_count"].SetInt(16);
        param["rabitq_use_fht"].SetBool(true);
        param["use_reorder"].SetBool(true);
        param["reorder_source"].SetString("base");
    }
    auto index = MakePiPNNIndex(param, MakePiPNNCommonParam(dim));
    // One leaf, sixteen well-separated groups of eight. The five nearest
    // neighbors of each row are all in its own group.
    std::mt19937 rng(997);
    std::normal_distribution<float> noise;
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = 1000 + i;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = noise(rng) * 0.15F;
        }
        vectors[i * dim + i % 16] += 2.0F;
    }
    REQUIRE(index->Build(MakeDataset(vectors, labels, dim, count)).has_value());
    const auto search =
        split ? R"({"hgraph":{"ef_search":128,"rabitq_one_bit_search":true,"enable_reorder":true}})"
              : R"({"hgraph":{"ef_search":128}})";
    for (int64_t i = 0; i < count; ++i) {
        CAPTURE(i);
        auto query = vsag::Dataset::Make()->Owner(false)->NumElements(1)->Dim(dim)->Float32Vectors(
            vectors.data() + i * dim);
        auto knn = index->KnnSearch(query, 10, search);
        REQUIRE(knn.has_value());
        REQUIRE(knn.value()->GetDim() == 10);
        REQUIRE(knn.value()->GetIds()[0] == labels[i]);
        auto range = index->RangeSearch(query, 0.05F, search);
        REQUIRE(range.has_value());
        REQUIRE(range.value()->GetDim() == 1);
        REQUIRE(range.value()->GetIds()[0] == labels[i]);
    }
}

TEST_CASE("HGraph PiPNN preserves reachability through a full component",
          "[ut][pipnn][hgraph][connectivity]") {
    using namespace vsag;
    auto common = MakePiPNNCommonParam(4);
    auto* allocator = common.allocator_.get();
    // 0->4 and 4->0 are the only edges between the two halves of this SCC.
    // Two isolated vertices have room to be tree parents. At degree 3 the SCC
    // has no free slot even as a leaf, so a cycle must compensate for the cut.
    constexpr std::array<std::array<InnerIdType, 3>, 8> original{{
        {1, 2, 4},
        {0, 2, 3},
        {0, 1, 3},
        {0, 1, 2},
        {5, 6, 0},
        {4, 6, 7},
        {4, 5, 7},
        {4, 5, 6},
    }};
    constexpr uint32_t count = original.size() + 2;
    const uint32_t degree = GENERATE(3, 4);
    auto config = JsonType::Parse(R"({"io_params":{"type":"memory_io"}})");
    config["init_capacity"].SetInt(count);
    config["max_degree"].SetInt(degree);
    auto params = GraphInterfaceParameter::GetGraphParameterByJson(
        GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT, config);
    auto graph = GraphInterface::MakeInstance(params, common);
    graph->Resize(count);
    Vector<InnerIdType> ids(allocator);
    Vector<InnerIdType> row(allocator);
    for (InnerIdType i = 0; i < count; ++i) {
        ids.push_back(i);
        row.clear();
        if (i < original.size()) {
            row.assign(original[i].begin(), original[i].end());
        }
        graph->InsertNeighborsById(i, row);
    }
    connect_pipnn_components(*graph, ids, count, allocator);
    std::array<uint32_t, count> reach{};
    for (auto i : ids) {
        graph->GetNeighbors(i, row);
        REQUIRE(row.size() <= degree);
        reach[i] = 1U << i;
        for (auto j : row) {
            REQUIRE(j < count);
            reach[i] |= 1U << j;
        }
        if (degree == 4 and i < original.size()) {
            // With one spare slot, the SCC can be a leaf without losing any edge.
            for (auto j : original[i]) {
                REQUIRE((reach[i] & (1U << j)) != 0);
            }
        }
    }
    for (auto through : ids) {
        for (auto& seen : reach) {
            if ((seen & (1U << through)) != 0) {
                seen |= reach[through];
            }
        }
    }
    for (auto seen : reach) {
        REQUIRE(seen == (1U << count) - 1);
    }
}

TEST_CASE("HGraph PiPNN bridges directed components within the degree bound",
          "[ut][pipnn][hgraph][connectivity]") {
    using namespace vsag;
    auto common = MakePiPNNCommonParam(4);
    auto* allocator = common.allocator_.get();
    const uint32_t degree = GENERATE(1, 2, 3, 6);
    auto config = JsonType::Parse(R"({"io_params":{"type":"memory_io"},"init_capacity":4})");
    config["max_degree"].SetInt(degree);
    auto params = GraphInterfaceParameter::GetGraphParameterByJson(
        GraphStorageTypes::GRAPH_STORAGE_TYPE_VALUE_FLAT, config);
    auto graph = GraphInterface::MakeInstance(params, common);
    graph->Resize(4);
    Vector<InnerIdType> ids(allocator);
    for (InnerIdType i = 0; i < 4; ++i) {
        ids.push_back(i);
    }
    Vector<InnerIdType> row(allocator);
    // Enumerate every loop-free directed graph on four vertices within the
    // degree cap, including full rows, one-way edges and isolated vertices.
    for (uint32_t mask = 0; mask < (1U << 12); ++mask) {
        bool valid = true;
        uint32_t bit = 1;
        for (auto i : ids) {
            row.clear();
            for (auto j : ids) {
                if (i != j) {
                    if ((mask & bit) != 0) {
                        row.push_back(j);
                    }
                    bit <<= 1;
                }
            }
            if (row.size() > degree) {
                valid = false;
                break;
            }
            graph->InsertNeighborsById(i, row);
        }
        if (not valid) {
            continue;
        }
        CAPTURE(mask, degree);
        connect_pipnn_components(*graph, ids, ids.size(), allocator);
        std::array<uint32_t, 4> reach{};
        for (auto i : ids) {
            graph->GetNeighbors(i, row);
            REQUIRE(row.size() <= degree);
            reach[i] = 1U << i;
            for (auto j : row) {
                REQUIRE(j < 4);
                REQUIRE((reach[i] & (1U << j)) == 0);
                reach[i] |= 1U << j;
            }
        }
        for (auto through : ids) {
            for (auto& seen : reach) {
                if ((seen & (1U << through)) != 0) {
                    seen |= reach[through];
                }
            }
        }
        for (auto seen : reach) {
            REQUIRE(seen == 15);
        }
    }
}

TEST_CASE("HGraph PiPNN keeps configured ODescent routing parameters", "[ut][pipnn][hgraph]") {
    constexpr int64_t dimensions = 4;
    constexpr int64_t count = 32;
    auto common_param = MakePiPNNCommonParam(dimensions);
    auto parameter = MakePiPNNHGraphParam();
    parameter["max_degree"].SetInt(4);
    parameter["build_thread_count"].SetInt(4);
    auto mapped = vsag::HGraph::CheckAndMappingExternalParam(parameter, common_param);
    auto typed = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);
    REQUIRE(typed != nullptr);
    REQUIRE(typed->odescent_param != nullptr);

    auto inner = std::make_shared<vsag::HGraph>(mapped, common_param);
    auto index = std::make_shared<vsag::IndexImpl<vsag::HGraph>>(inner, common_param);
    std::vector<float> vectors(static_cast<uint64_t>(count * dimensions));
    std::vector<int64_t> labels(static_cast<uint64_t>(count));
    for (int64_t point = 0; point < count; ++point) {
        labels[point] = point;
        for (int64_t dim = 0; dim < dimensions; ++dim) {
            vectors[point * dimensions + dim] = static_cast<float>(point + dim);
        }
    }

    REQUIRE(index->Build(MakeDataset(vectors, labels, dimensions, count)).has_value());
    REQUIRE(typed->odescent_param->max_degree == 4);
}

TEST_CASE("HGraph exposes PiPNN build parameters", "[ut][pipnn][hgraph][parameter]") {
    auto parameter = MakePiPNNHGraphParam();
    parameter[vsag::PIPNN_PARAMETER_MAX_LEAF_SIZE].SetUint64(256);
    parameter[vsag::PIPNN_PARAMETER_MIN_LEAF_SIZE].SetUint64(32);
    parameter[vsag::PIPNN_PARAMETER_LEADER_SAMPLE_RATE].SetFloat(0.02F);
    *parameter[vsag::PIPNN_PARAMETER_FANOUT].GetInnerJson() = {5, 3, 1};
    parameter[vsag::PIPNN_PARAMETER_LEAF_NEIGHBOR_COUNT].SetUint64(6);
    parameter[vsag::PIPNN_PARAMETER_HASH_PLANE_COUNT].SetUint64(4);
    parameter[vsag::PIPNN_PARAMETER_RESERVOIR_SIZE].SetUint64(12);

    auto mapped = vsag::HGraph::CheckAndMappingExternalParam(parameter, MakePiPNNCommonParam(8));
    auto typed = std::dynamic_pointer_cast<vsag::HGraphParameter>(mapped);
    REQUIRE(typed != nullptr);
    REQUIRE(typed->pipnn_param.max_leaf_size == 256);
    REQUIRE(typed->pipnn_param.min_leaf_size == 32);
    REQUIRE(typed->pipnn_param.leader_sample_rate == 0.02F);
    REQUIRE(typed->pipnn_param.fanout == std::vector<uint64_t>{5, 3, 1});
    REQUIRE(typed->pipnn_param.leaf_neighbor_count == 6);
    REQUIRE(typed->pipnn_param.hash_plane_count == 4);
    REQUIRE(typed->pipnn_param.reservoir_size == 12);

    const auto serialized = typed->ToJson();
    // GRAPH_KEY lives in inner_string_params.h, which is internal-only in 1.0 and is
    // not pulled in through the public include chain; use its literal value.
    const auto graph_json = serialized["graph"];
    REQUIRE(graph_json[vsag::PIPNN_PARAMETER_LEAF_NEIGHBOR_COUNT].GetUint64() == 6);
    REQUIRE(graph_json[vsag::PIPNN_PARAMETER_HASH_PLANE_COUNT].GetUint64() == 4);

    parameter[vsag::PIPNN_PARAMETER_LEAF_NEIGHBOR_COUNT].SetUint64(0);
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(parameter, MakePiPNNCommonParam(8)));
    parameter[vsag::PIPNN_PARAMETER_LEAF_NEIGHBOR_COUNT].SetInt(-1);
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(parameter, MakePiPNNCommonParam(8)));
}

TEST_CASE("HGraph PiPNN adaptive policy validates and persists", "[ut][pipnn_adaptive][hgraph]") {
    const auto common = MakePiPNNCommonParam(8);
    auto parameter = MakePiPNNHGraphParam();
    parameter["alpha"].SetFloat(1.2F);
    parameter["pipnn_adaptive_pruning"].SetBool(true);
    parameter["pipnn_adaptive_pruning_adjust_step"].SetFloat(0.04F);
    auto mapped = std::dynamic_pointer_cast<vsag::HGraphParameter>(
        vsag::HGraph::CheckAndMappingExternalParam(parameter, common));
    REQUIRE(mapped->pipnn_param.adaptive_pruning);
    CHECK(mapped->pipnn_param.alpha == 1.2F);
    CHECK(mapped->pipnn_param.adaptive_pruning_adjust_step == 0.04F);
    CHECK(mapped->odescent_param->alpha == 1.2F);
    auto restored = std::make_shared<vsag::HGraphParameter>();
    restored->FromJson(mapped->ToJson());
    REQUIRE(mapped->CheckCompatibility(restored));
    restored->pipnn_param.adaptive_pruning_adjust_step = 0.06F;
    CHECK_FALSE(mapped->CheckCompatibility(restored));
    restored->FromJson(mapped->ToJson());
    restored->alpha = 1.1F;
    CHECK_FALSE(mapped->CheckCompatibility(restored));
    restored->FromJson(mapped->ToJson());
    restored->pipnn_param.adaptive_pruning = false;
    CHECK_FALSE(mapped->CheckCompatibility(restored));

    auto legacy_json = mapped->ToJson();
    legacy_json[vsag::GRAPH_KEY].GetInnerJson()->erase("pipnn_adaptive_pruning");
    legacy_json[vsag::GRAPH_KEY].GetInnerJson()->erase("pipnn_adaptive_pruning_adjust_step");
    restored->FromJson(legacy_json);
    CHECK_FALSE(restored->pipnn_param.adaptive_pruning);
    CHECK(restored->pipnn_param.adaptive_pruning_adjust_step == 0.06F);

    for (const auto metric :
         {vsag::MetricType::METRIC_TYPE_IP, vsag::MetricType::METRIC_TYPE_COSINE}) {
        CHECK_THROWS(MakePiPNNIndex(parameter, MakePiPNNCommonParam(8, metric)));
    }
    for (const auto* graph_type : {"nsw", "odescent"}) {
        auto wrong_graph = vsag::JsonType::Parse(parameter.Dump());
        wrong_graph["graph_type"].SetString(graph_type);
        CHECK_THROWS(vsag::HGraph::CheckAndMappingExternalParam(wrong_graph, common));
    }
    parameter["pipnn_adaptive_pruning_adjust_step"].SetFloat(0.6F);
    CHECK_THROWS(vsag::HGraph::CheckAndMappingExternalParam(parameter, common));
}

TEST_CASE("HGraph PiPNN adaptive build reload and search", "[ut][pipnn_adaptive][hgraph]") {
    const int threads = GENERATE(1, 4);
    const auto common = MakePiPNNCommonParam(8);
    auto parameter = MakePiPNNHGraphParam();
    parameter["build_thread_count"].SetInt(threads);
    parameter["alpha"].SetFloat(1.2F);
    parameter["pipnn_adaptive_pruning"].SetBool(true);
    parameter["pipnn_max_leaf_size"].SetUint64(24);
    parameter["pipnn_min_leaf_size"].SetUint64(8);
    auto index = MakePiPNNIndex(parameter, common);
    std::vector<float> vectors(128 * 8);
    std::vector<int64_t> labels(128);
    for (int64_t point = 0; point < 128; ++point) {
        labels[point] = 1000 + point;
        for (int64_t dim = 0; dim < 8; ++dim) {
            vectors[point * 8 + dim] =
                std::sin(static_cast<float>(point * 13 + dim * 5)) + point * 0.001F;
        }
    }
    REQUIRE(index->Build(MakeDataset(vectors, labels, 8, 128)).has_value());
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakePiPNNIndex(parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == 128);
    for (int64_t point : {0, 31, 95}) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(8)
                         ->Float32Vectors(vectors.data() + point * 8)
                         ->Owner(false);
        auto before = index->KnnSearch(query, 10, R"({"hgraph":{"ef_search":128}})");
        auto after = restored->KnnSearch(query, 10, R"({"hgraph":{"ef_search":128}})");
        REQUIRE(before.has_value());
        REQUIRE(after.has_value());
        REQUIRE(before.value()->GetDim() == 10);
        REQUIRE(after.value()->GetDim() == 10);
        // Approximate search may miss a self neighbor; persistence must preserve every result.
        for (int64_t k = 0; k < 10; ++k) {
            REQUIRE(before.value()->GetIds()[k] == after.value()->GetIds()[k]);
            CHECK(before.value()->GetDistances()[k] == after.value()->GetDistances()[k]);
        }
    }
    SECTION("disabled policy cannot load an adaptive index") {
        parameter["pipnn_adaptive_pruning"].SetBool(false);
    }
    SECTION("different base alpha cannot load an adaptive index") {
        parameter["alpha"].SetFloat(1.3F);
    }
    SECTION("different adjustment step cannot load an adaptive index") {
        parameter["pipnn_adaptive_pruning_adjust_step"].SetFloat(0.04F);
    }
    auto incompatible = MakePiPNNIndex(parameter, common);
    CHECK_FALSE(incompatible->Deserialize(binary.value()).has_value());
}

TEST_CASE("HGraph PiPNN keeps duplicate-label and entry-point semantics", "[ut][pipnn][hgraph]") {
    constexpr int64_t dimensions = 4;
    auto index = MakePiPNNIndex(MakePiPNNHGraphParam(), MakePiPNNCommonParam(dimensions));
    std::vector<float> vectors = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2};
    std::vector<int64_t> labels = {10, 10, 30};
    auto base = MakeDataset(vectors, labels, dimensions, 3);

    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value() == std::vector<int64_t>{10});
    REQUIRE(index->GetNumElements() == 2);

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dimensions)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto search_result = index->KnnSearch(query, 1, R"({"hgraph": {"ef_search": 16}})");
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() == 1);
}

TEST_CASE("HGraph validates PiPNN graph type and data boundary", "[ut][pipnn][hgraph]") {
    constexpr int64_t dimensions = 4;
    auto common_param = MakePiPNNCommonParam(dimensions);

    SECTION("unknown graph type") {
        auto parameter = MakePiPNNHGraphParam();
        parameter["graph_type"].SetString("unknown");
        REQUIRE_THROWS(MakePiPNNIndex(parameter, common_param));
    }
    SECTION("inner product metric") {
        common_param.metric_ = vsag::MetricType::METRIC_TYPE_IP;
        REQUIRE_NOTHROW(MakePiPNNIndex(MakePiPNNHGraphParam(), common_param));
    }
    SECTION("cosine metric") {
        common_param.metric_ = vsag::MetricType::METRIC_TYPE_COSINE;
        REQUIRE_NOTHROW(MakePiPNNIndex(MakePiPNNHGraphParam(), common_param));
    }
    SECTION("non-fp32 base codes") {
        auto parameter = MakePiPNNHGraphParam();
        parameter["base_quantization_type"].SetString("sq8");
        REQUIRE_NOTHROW(MakePiPNNIndex(parameter, common_param));
    }
    SECTION("reorder") {
        auto parameter = MakePiPNNHGraphParam();
        parameter["use_reorder"].SetBool(true);
        parameter["precise_quantization_type"].SetString("fp32");
        REQUIRE_NOTHROW(MakePiPNNIndex(parameter, common_param));
    }
    SECTION("extra info configuration") {
        common_param.extra_info_size_ = 4;
        REQUIRE_NOTHROW(MakePiPNNIndex(MakePiPNNHGraphParam(), common_param));
    }
    SECTION("missing extra info payload") {
        constexpr int64_t count = 4;
        common_param.extra_info_size_ = 4;
        auto index = MakePiPNNIndex(MakePiPNNHGraphParam(), common_param);
        std::vector<float> vectors(static_cast<uint64_t>(count * dimensions), 1.0F);
        std::vector<int64_t> labels = {10, 20, 30, 40};

        auto result = index->Build(MakeDataset(vectors, labels, dimensions, count));
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(index->GetNumElements() == 0);
    }
    SECTION("mismatched extra info size") {
        constexpr int64_t count = 4;
        common_param.extra_info_size_ = 4;
        auto index = MakePiPNNIndex(MakePiPNNHGraphParam(), common_param);
        std::vector<float> vectors(static_cast<uint64_t>(count * dimensions), 1.0F);
        std::vector<int64_t> labels = {10, 20, 30, 40};
        std::vector<char> extra_infos(static_cast<uint64_t>(count * 2), 'x');
        auto base = MakeDataset(vectors, labels, dimensions, count)
                        ->ExtraInfoSize(2)
                        ->ExtraInfos(extra_infos.data());

        auto result = index->Build(base);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(index->GetNumElements() == 0);
    }
    SECTION("attribute filtering") {
        auto parameter = MakePiPNNHGraphParam();
        parameter["use_attribute_filter"].SetBool(true);
        REQUIRE_NOTHROW(MakePiPNNIndex(parameter, common_param));
    }
}

TEST_CASE("HGraph PiPNN supports RaBitQ with SQ8 reorder, add, and serialization",
          "[ut][pipnn][hgraph]") {
    constexpr int64_t dimensions = 8;
    constexpr int64_t count = 32;
    auto common_param = MakePiPNNCommonParam(dimensions);
    auto parameter = MakePiPNNHGraphParam();
    parameter["base_quantization_type"].SetString("rabitq");
    parameter["use_reorder"].SetBool(true);
    parameter["precise_quantization_type"].SetString("sq8");
    parameter["rabitq_bits_per_dim_base"].SetUint64(1);
    auto index = MakePiPNNIndex(parameter, common_param);

    std::vector<float> vectors(static_cast<uint64_t>((count + 1) * dimensions));
    std::vector<int64_t> labels(static_cast<uint64_t>(count + 1));
    for (int64_t point = 0; point <= count; ++point) {
        labels[point] = 1000 + point;
        for (int64_t dim = 0; dim < dimensions; ++dim) {
            vectors[point * dimensions + dim] =
                static_cast<float>((point * 13 + dim * 5) % 71) + point * 0.001F;
        }
    }

    REQUIRE(index->Build(MakeDataset(vectors, labels, dimensions, count)).has_value());
    auto added = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dimensions)
                     ->Ids(labels.data() + count)
                     ->Float32Vectors(vectors.data() + count * dimensions)
                     ->Owner(false);
    REQUIRE(index->Add(added).has_value());
    REQUIRE(index->GetNumElements() == count + 1);

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakePiPNNIndex(parameter, common_param);
    REQUIRE(restored->Deserialize(binary.value()).has_value());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dimensions)
                     ->Float32Vectors(vectors.data() + count * dimensions)
                     ->Owner(false);
    auto result = restored->KnnSearch(query, 1, R"({"hgraph": {"ef_search": 64}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == labels[count]);
}

TEST_CASE("HGraph PiPNN threshold groups survive serialization", "[ut][pipnn][hgraph][duplicate]") {
    constexpr int64_t dimensions = 4;
    const bool share_storage = GENERATE(false, true);
    auto parameter = MakePiPNNHGraphParam();
    parameter["support_duplicate"].SetBool(true);
    parameter["deduplicate_storage"].SetBool(share_storage);
    parameter["duplicate_distance_threshold"].SetFloat(0.25F);
    auto common = MakePiPNNCommonParam(dimensions);
    auto index = MakePiPNNIndex(parameter, common);
    std::vector<float> vectors{0, 0, 0, 0, 0.5F, 0, 0, 0, 5, 0, 0, 0};
    std::vector<int64_t> labels{10, 20, 30};
    const auto built = index->Build(MakeDataset(vectors, labels, dimensions, labels.size()));
    REQUIRE(built.has_value());
    REQUIRE(built->empty());
    const auto check_search = [&](const auto& candidate) {
        REQUIRE(candidate->GetNumElements() == 3);
        if (share_storage) {
            fixtures::require_code_storage_counts(candidate, 3, 2);
        }
        const auto query = vsag::Dataset::Make()
                               ->NumElements(1)
                               ->Dim(dimensions)
                               ->Float32Vectors(vectors.data())
                               ->Owner(false);
        const auto result = candidate->KnnSearch(query, 3, R"({"hgraph": {"ef_search": 16}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        auto ids = result.value()->GetIds();
        REQUIRE(std::min(ids[0], ids[1]) == 10);
        REQUIRE(std::max(ids[0], ids[1]) == 20);
        REQUIRE(ids[2] == 30);
        if (share_storage) {
            REQUIRE(result.value()->GetDistances()[0] == 0.0F);
            REQUIRE(result.value()->GetDistances()[1] == 0.0F);
        }
    };
    check_search(index);
    const auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = MakePiPNNIndex(parameter, common);
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    check_search(restored);
}

TEST_CASE("HGraph PiPNN preserves extra info during batch build", "[ut][pipnn][hgraph]") {
    constexpr int64_t dimensions = 4;
    constexpr int64_t count = 12;
    constexpr int64_t extra_info_size = 2;
    auto common_param = MakePiPNNCommonParam(dimensions);
    common_param.extra_info_size_ = extra_info_size;
    auto index = MakePiPNNIndex(MakePiPNNHGraphParam(), common_param);

    std::vector<float> vectors(static_cast<uint64_t>(count * dimensions));
    std::vector<int64_t> labels(static_cast<uint64_t>(count));
    std::vector<char> extra_infos(static_cast<uint64_t>(count * extra_info_size));
    for (int64_t point = 0; point < count; ++point) {
        labels[point] = 2000 + point;
        extra_infos[point * extra_info_size] = static_cast<char>('a' + point);
        extra_infos[point * extra_info_size + 1] = static_cast<char>('A' + point);
        for (int64_t dim = 0; dim < dimensions; ++dim) {
            vectors[point * dimensions + dim] = static_cast<float>(point * dimensions + dim);
        }
    }
    auto base = MakeDataset(vectors, labels, dimensions, count)
                    ->ExtraInfoSize(extra_info_size)
                    ->ExtraInfos(extra_infos.data());
    REQUIRE(index->Build(base).has_value());

    std::array<char, extra_info_size> fetched{};
    REQUIRE(index->GetExtraInfoByIds(labels.data() + 5, 1, fetched.data()).has_value());
    REQUIRE(std::equal(fetched.begin(), fetched.end(), extra_infos.begin() + 5 * extra_info_size));
}

TEST_CASE("HGraph exposes and validates PiPNN build_quantization_type",
          "[ut][pipnn][hgraph][parameter]") {
    const auto common = MakePiPNNCommonParam(16);
    auto parameter = MakePiPNNHGraphParam();
    parameter[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetString("sq8_local");

    auto mapped = std::dynamic_pointer_cast<vsag::HGraphParameter>(
        vsag::HGraph::CheckAndMappingExternalParam(parameter, common));
    REQUIRE(mapped != nullptr);
    REQUIRE(mapped->pipnn_param.build_quantization_type == vsag::QUANTIZATION_TYPE_VALUE_SQ8_LOCAL);
    REQUIRE(mapped->ToJson()[vsag::GRAPH_KEY][vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE]
                .GetString() == "sq8_local");

    // Legacy JSON without the key defaults to fp32.
    auto legacy = mapped->ToJson();
    legacy[vsag::GRAPH_KEY].GetInnerJson()->erase(vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE);
    auto restored = std::make_shared<vsag::HGraphParameter>();
    restored->FromJson(legacy);
    REQUIRE(restored->pipnn_param.build_quantization_type == vsag::QUANTIZATION_TYPE_VALUE_FP32);

    // Invalid values and non-PiPNN graph types are rejected.
    parameter[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetString("invalid_q");
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(parameter, common));

    parameter[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetInt(8);
    REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(parameter, common));

    parameter[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetString("sq8_local");
    for (const auto* graph_type : {"nsw", "odescent"}) {
        auto wrong_graph = vsag::JsonType::Parse(parameter.Dump());
        wrong_graph["graph_type"].SetString(graph_type);
        REQUIRE_THROWS(vsag::HGraph::CheckAndMappingExternalParam(wrong_graph, common));
    }

    // Dimensions > 65535 fail fast at index creation for sq8_local.
    REQUIRE_THROWS(MakePiPNNIndex(parameter, MakePiPNNCommonParam(65536)));
}

TEST_CASE("HGraph Alpha-CNG config selects the SQ8 PiPNN pipeline", "[ut][pipnn][hgraph]") {
    auto parameter = MakePiPNNHGraphParam();
    const auto common = MakePiPNNCommonParam(32);
    const auto map = [&]() {
        return std::dynamic_pointer_cast<vsag::HGraphParameter>(
            vsag::HGraph::CheckAndMappingExternalParam(parameter, common));
    };
    const auto original = map();
    REQUIRE_FALSE(original->pipnn_param.cng_reverse);
    parameter[vsag::PIPNN_PARAMETER_CNG_REVERSE].SetBool(true);
    const auto mapped = map();
    REQUIRE(mapped->pipnn_param.cng_reverse);
    REQUIRE(mapped->pipnn_param.fanout == std::vector<uint64_t>{10, 3});
    REQUIRE(mapped->pipnn_param.leaf_neighbor_count == 5);
    REQUIRE(mapped->pipnn_param.hash_plane_count == 12);
    REQUIRE(mapped->pipnn_param.build_quantization_type == "sq8_local");
    auto restored = std::make_shared<vsag::HGraphParameter>();
    restored->FromJson(mapped->ToJson());
    REQUIRE(restored->pipnn_param.cng_reverse);
    CHECK(mapped->CheckCompatibility(restored));
    CHECK_FALSE(original->CheckCompatibility(restored));
    REQUIRE_THROWS(
        MakePiPNNIndex(parameter, MakePiPNNCommonParam(32, vsag::MetricType::METRIC_TYPE_IP)));

    SECTION("explicit partition and scoring options override the preset") {
        *parameter[vsag::PIPNN_PARAMETER_FANOUT].GetInnerJson() = {5, 2};
        parameter[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetString("fp32");
        const auto custom = map();
        REQUIRE(custom->pipnn_param.fanout == std::vector<uint64_t>{5, 2});
        REQUIRE(custom->pipnn_param.build_quantization_type == "fp32");
    }
    SECTION("reject competing build policies") {
        parameter[vsag::PIPNN_PARAMETER_ADAPTIVE_PRUNING].SetBool(true);
        REQUIRE_THROWS(map());
    }
    SECTION("reject wrong flag type or graph type") {
        parameter[vsag::PIPNN_PARAMETER_CNG_REVERSE].SetInt(1);
        REQUIRE_THROWS(map());
        parameter[vsag::PIPNN_PARAMETER_CNG_REVERSE].SetBool(true);
        parameter["graph_type"].SetString("nsw");
        REQUIRE_THROWS(map());
    }
}

TEST_CASE("HGraph PiPNN sq8_local builds searches and round-trips", "[ut][pipnn][hgraph]") {
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_COSINE);
    constexpr int64_t count = 160;
    constexpr int64_t dim = 32;
    const auto common = MakePiPNNCommonParam(dim, metric);
    auto parameter = MakePiPNNHGraphParam();
    parameter["max_degree"].SetInt(16);
    parameter["build_thread_count"].SetInt(4);
    parameter["alpha"].SetFloat(1.2F);
    parameter[vsag::PIPNN_PARAMETER_MAX_LEAF_SIZE].SetUint64(32);
    parameter[vsag::PIPNN_PARAMETER_MIN_LEAF_SIZE].SetUint64(8);
    parameter[vsag::PIPNN_PARAMETER_LEADER_SAMPLE_RATE].SetFloat(0.1F);
    *parameter[vsag::PIPNN_PARAMETER_FANOUT].GetInnerJson() = {4, 2};
    parameter[vsag::PIPNN_PARAMETER_BUILD_QUANTIZATION_TYPE].SetString("sq8_local");

    if (metric == vsag::MetricType::METRIC_TYPE_L2SQR) {
        parameter[vsag::PIPNN_PARAMETER_CNG_REVERSE].SetBool(GENERATE(false, true));
    }
    auto index = MakePiPNNIndex(parameter, common);
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = 2000 + i;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] =
                std::sin(static_cast<float>(i * 11 + d * 7)) + static_cast<float>(i) * 0.002F;
        }
    }
    REQUIRE(index->Build(MakeDataset(vectors, labels, dim, count)).has_value());

    auto query = MakeDataset(vectors, labels, dim, 1);
    auto res = index->KnnSearch(query, 5, R"({"hgraph":{"ef_search":64}})");
    REQUIRE(res.has_value());
    REQUIRE(res.value()->GetDim() == 5);
    REQUIRE(res.value()->GetIds()[0] == labels[0]);

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakePiPNNIndex(parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    auto res2 = restored->KnnSearch(query, 5, R"({"hgraph":{"ef_search":64}})");
    REQUIRE(res2.has_value());
    REQUIRE(res2.value()->GetIds()[0] == labels[0]);
}
