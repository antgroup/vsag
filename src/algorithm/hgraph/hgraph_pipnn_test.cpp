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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "datacell/ginger_pca_codec.h"
#include "datacell/hgraph_rabitq_fused_datacell.h"
#include "hgraph.h"
#include "hgraph_fused_test_utils.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/odescent/odescent_graph_parameter.h"
#include "impl/searcher/hgraph_rabitq_searcher.h"
#include "index/index_impl.h"
#include "index_common_param.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "unittest.h"
#include "vsag_exception.h"

namespace vsag {

// Test-only access, following the existing HGraphCodeWriteTestAccess convention.
class HGraphFusedInputTestAccess {
public:
    static bool
    HasCalibration(const HGraph& graph) {
        const auto& searcher = *graph.rabitq_fused_searcher_;
        std::lock_guard lock(searcher.calibration_mutex_);
        return std::any_of(searcher.calibrations_.begin(),
                           searcher.calibrations_.end(),
                           [](const auto& entry) { return entry != nullptr; });
    }

    static bool
    WriterPending(const HGraph& graph) {
        return graph.global_writer_pending_.load(std::memory_order_acquire);
    }

    static void
    GrowVisitedPool(const HGraph& graph) {
        // A freshly restored pool has one list. Hold both leases at once so
        // growth is deterministic regardless of the calling thread's shard.
        auto first = graph.pool_->TakeOne();
        auto second = graph.pool_->TakeOne();
        graph.pool_->ReturnOne(first);
        graph.pool_->ReturnOne(second);
    }

    static const HGraphRaBitQFusedDataCell&
    FusedCell(const HGraph& graph) {
        return *graph.rabitq_fused_datacell_;
    }

    static InnerIdType
    Lookup(const HGraph& graph, int64_t label) {
        return graph.label_table_->GetIdByLabel(label);
    }

    static bool
    Reordered(const HGraph& graph) {
        return graph.fused_csr_reordered_;
    }

    static uint64_t
    PcaDim(const HGraph& graph) {
        return graph.rabitq_fused_datacell_->PcaDim();
    }

    static FlattenInterfacePtr
    BaseCodes(const HGraph& graph) {
        return graph.basic_flatten_codes_;
    }

    static const float*
    Convert(const HGraph& graph, const void* data, uint64_t count, Vector<float>& scratch) {
        return graph.fused_float_input(data, count, scratch);
    }

    static std::vector<int64_t>
    NeighborLabels(const HGraph& graph, InnerIdType id) {
        Vector<InnerIdType> neighbors(graph.allocator_);
        graph.bottom_graph_->GetNeighbors(id, neighbors);
        std::vector<int64_t> labels;
        for (const auto neighbor : neighbors) {
            if (neighbor != id) {
                labels.push_back(graph.label_table_->GetLabelById(neighbor));
            }
        }
        return labels;
    }
};

}  // namespace vsag

namespace {

// Test input encoding must match IEEE binary16 round-to-nearest, ties-to-even.
// The legacy generic encoder truncates normal values and mishandles tiny values.
uint16_t
EncodeFP16Input(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
    const uint32_t exponent = (bits >> 23) & 0xFFU;
    const uint32_t mantissa = bits & 0x7FFFFFU;
    if (exponent == 255) {
        return static_cast<uint16_t>(sign | 0x7C00U |
                                     (mantissa == 0 ? 0U : ((mantissa >> 13) | 0x0200U)));
    }
    if (exponent >= 143) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exponent < 102) {
        return sign;
    }
    const uint32_t significand = mantissa | 0x800000U;
    const uint32_t shift = exponent < 113 ? 126 - exponent : 13;
    uint32_t rounded = significand >> shift;
    const uint32_t remainder = significand & ((uint32_t{1} << shift) - 1);
    const uint32_t halfway = uint32_t{1} << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (rounded & 1U) != 0)) {
        ++rounded;
    }
    const uint32_t magnitude = exponent < 113 ? rounded : ((exponent - 113) << 10) + rounded;
    return static_cast<uint16_t>(sign | magnitude);
}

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

TEST_CASE("HGraph test input FP16 encoding preserves IEEE boundaries", "[ut][hgraph][half_input]") {
    CHECK(EncodeFP16Input(0.0F) == 0x0000);
    CHECK(EncodeFP16Input(-0.0F) == 0x8000);
    CHECK(EncodeFP16Input(0x1p-24F) == 0x0001);
    CHECK(EncodeFP16Input(-0x1p-24F) == 0x8001);
    CHECK(EncodeFP16Input(0x1p-25F) == 0x0000);
    CHECK(EncodeFP16Input(-0x1p-25F) == 0x8000);
    CHECK(EncodeFP16Input(0x1.8p-24F) == 0x0002);
    CHECK(EncodeFP16Input(0x1.ffcp-15F) == 0x0400);
    CHECK(EncodeFP16Input(1.0F) == 0x3C00);
    CHECK(EncodeFP16Input(0x1.002p0F) == 0x3C00);
    CHECK(EncodeFP16Input(0x1.006p0F) == 0x3C02);
    CHECK(EncodeFP16Input(65504.0F) == 0x7BFF);
}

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

TEST_CASE("HGraph PiPNN keeps configured ODescent routing parameters", "[ut][pipnn][hgraph]") {
    constexpr int64_t dimensions = 4;
    constexpr int64_t count = 32;
    auto common_param = MakePiPNNCommonParam(dimensions);
    auto parameter = MakePiPNNHGraphParam();
    parameter["max_degree"].SetInt(4);
    parameter["build_thread_count"].SetInt(4);
    parameter["build_block_size"].SetInt(73);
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
    REQUIRE(typed->odescent_param->block_size == 73);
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
    const auto graph_json = serialized[vsag::GRAPH_KEY];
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
            const auto graph = std::static_pointer_cast<vsag::HGraph>(candidate->GetInnerIndex());
            REQUIRE(graph->GetCodeStorageCounts().second == 2);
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
    SECTION("deduplicated storage") {
        auto parameter = MakePiPNNHGraphParam();
        parameter["support_duplicate"].SetBool(true);
        parameter["deduplicate_storage"].SetBool(true);
        REQUIRE_NOTHROW(MakePiPNNIndex(parameter, common_param));
    }
    SECTION("incremental L2 duplicate detection requires exact rows") {
        auto parameter = MakePiPNNHGraphParam();
        parameter["pipnn_incremental_add"].SetBool(true);
        parameter["support_duplicate"].SetBool(true);
        REQUIRE_NOTHROW(MakePiPNNIndex(parameter, common_param));

        parameter["duplicate_distance_threshold"].SetFloat(0.25F);
        REQUIRE_THROWS_AS(MakePiPNNIndex(parameter, common_param), vsag::VsagException);

        parameter["pipnn_incremental_add"].SetBool(false);
        REQUIRE_NOTHROW(MakePiPNNIndex(parameter, common_param));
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

namespace {

void
CheckHalfPiPNNQuantizer(bool bf16, vsag::MetricType metric, const std::string& configuration) {
    CAPTURE(bf16, metric, configuration);
    constexpr int64_t count = 544;
    constexpr int64_t dim = 32;
    std::vector<float> decoded(count * dim);
    std::vector<uint16_t> halves(count * dim);
    std::vector<int64_t> ids(count);
    std::mt19937 rng(20261104);
    for (int64_t row = 0; row < count; ++row) {
        ids[row] = 1000 + row * 7;
        float norm = 0;
        for (int64_t d = 0; d < dim; ++d) {
            // Independent unit directions have a large nearest-neighbor margin.
            // Avoid zero/subnormal inputs to the legacy generic FP16 converter.
            const auto sample = static_cast<int>(rng() % 2000) - 1000;
            const float value = (sample < 0 ? sample : sample + 1) / 1001.0F;
            decoded[row * dim + d] = value;
            norm += value * value;
        }
        norm = std::sqrt(norm);
        for (int64_t d = 0; d < dim; ++d) {
            const float value = decoded[row * dim + d] / norm;
            auto& bits = halves[row * dim + d];
            bits = bf16 ? vsag::generic::FloatToBF16(value) : vsag::generic::FloatToFP16(value);
            decoded[row * dim + d] =
                bf16 ? vsag::generic::BF16ToFloat(bits) : vsag::generic::FP16ToFloat(bits);
        }
    }
    const auto dataset = [&](int64_t row, int64_t size, bool half) {
        auto data =
            vsag::Dataset::Make()->NumElements(size)->Dim(dim)->Ids(ids.data() + row)->Owner(false);
        return half ? data->Float16Vectors(halves.data() + row * dim)
                    : data->Float32Vectors(decoded.data() + row * dim);
    };
    const auto common = [&](bool half) {
        auto result = MakePiPNNCommonParam(dim, metric);
        if (half) {
            result.data_type_ =
                bf16 ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
        }
        return result;
    };
    auto parameter = MakePiPNNHGraphParam();
    parameter["max_degree"].SetInt(16);
    parameter["ef_construction"].SetInt(64);
    parameter["train_sample_count"].SetInt(512);
    parameter["base_pq_dim"].SetInt(8);
    parameter["use_reorder"].SetBool(true);
    parameter["precise_quantization_type"].SetString("fp32");
    const bool split = configuration.find("split3+5") != std::string::npos;
    const bool fused = configuration.find("fused") != std::string::npos;
    if (configuration == "build fused split3+5") {
        parameter["rabitq_fused_train_type"].SetString("e_means");
    }
    if (configuration == "build split3+5" || configuration == "build fused split3+5") {
        parameter["pipnn_build_quantization_type"].SetString("rabitq");
        parameter["fast_encode_rabitq"].SetBool(true);
    }
    const bool transform = configuration.find(',') != std::string::npos;
    parameter["base_quantization_type"].SetString(transform ? "tq"
                                                            : (split ? "rabitq" : configuration));
    if (transform) {
        parameter["tq_chain"].SetString(split ? "mrle, rabitq" : configuration);
        parameter["rabitq_pca_dim"].SetInt(configuration.find("pca") != std::string::npos ? 16 : 0);
        parameter["mrle_dim"].SetInt(dim);
    }
    if (split) {
        parameter["precise_quantization_type"].SetString("rabitq");
        parameter["rabitq_bits_per_dim_base"].SetInt(3);
        parameter["rabitq_bits_per_dim_precise"].SetInt(5);
        parameter["rabitq_bits_per_dim_query"].SetInt(32);
    }
    if (fused) {
        // Existing FP32 fused configuration; cosine is deliberately unsupported.
        parameter["base_io_type"].SetString("memory_io");
        parameter["base_supplement_io_type"].SetString("memory_io");
        parameter["graph_io_type"].SetString("memory_io");
        parameter["reorder_source"].SetString("base");
        parameter["rabitq_use_fht"].SetBool(true);
        parameter["use_mci"].SetBool(false);
        parameter["store_raw_vector"].SetBool(false);
        parameter["rabitq_fused_datacell"].SetBool(true);
    }
    auto half_index = MakePiPNNIndex(parameter, common(true));
    auto control = MakePiPNNIndex(parameter, common(false));
    for (const bool half : {true, false}) {
        auto target = half ? half_index : control;
        auto built = target->Build(dataset(0, count, half));
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
        REQUIRE(target->GetNumElements() == count);
    }
    const auto check = [&](const auto& target, bool half) {
        for (const int64_t row : {int64_t{0}, int64_t{257}, count - 1}) {
            CAPTURE(row, half);
            // A tightly sized query catches accidental FP32 reads of half input.
            auto query = dataset(row, 1, half);
            std::vector<uint16_t> tight_half;
            if (half) {
                tight_half.assign(halves.begin() + row * dim, halves.begin() + (row + 1) * dim);
                query->Float16Vectors(tight_half.data());
            }
            auto result = target->KnnSearch(query, 1, R"({"hgraph":{"ef_search":1024}})");
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == 1);
            REQUIRE(std::isfinite(result.value()->GetDistances()[0]));
            // Lossy distances need not be exact or nonnegative (IP).
            REQUIRE(result.value()->GetIds()[0] == ids[row]);
        }
    };
    check(half_index, true);
    check(control, false);  // Same quantizer and identical decoded coordinates.
    for (const bool half : {true, false}) {
        auto binary = (half ? half_index : control)->Serialize();
        REQUIRE(binary.has_value());
        auto restored = MakePiPNNIndex(parameter, common(half));
        REQUIRE(restored->Deserialize(binary.value()).has_value());
        REQUIRE(restored->GetNumElements() == count);
        check(restored, half);
    }
}

void
CheckHalfPiPNNRepresentative(vsag::MetricType metric) {
    const bool bf16 = GENERATE(false, true);
    const std::string configuration = GENERATE("fp32", "sq8", "pq", "rom, sq8_uniform", "split3+5");
    CheckHalfPiPNNQuantizer(bf16, metric, configuration);
}

}  // namespace

TEST_CASE("HGraph PiPNN sampled half input representative quantizers l2",
          "[ut][pipnn][hgraph][half_input][quantizer_matrix]") {
    CheckHalfPiPNNRepresentative(vsag::MetricType::METRIC_TYPE_L2SQR);
}

TEST_CASE("HGraph PiPNN sampled half input representative quantizers ip",
          "[ut][pipnn][hgraph][half_input][quantizer_matrix]") {
    CheckHalfPiPNNRepresentative(vsag::MetricType::METRIC_TYPE_IP);
}

TEST_CASE("HGraph PiPNN sampled half input representative quantizers cosine",
          "[ut][pipnn][hgraph][half_input][quantizer_matrix]") {
    CheckHalfPiPNNRepresentative(vsag::MetricType::METRIC_TYPE_COSINE);
}

TEST_CASE("HGraph PiPNN sampled half input extended quantizer matrix",
          "[ut][pipnn][hgraph][half_input][quantizer_matrix][nightly_matrix]") {
    const bool bf16 = GENERATE(false, true);
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    const std::string configuration = GENERATE("fp16",
                                               "bf16",
                                               "sq4",
                                               "sq8_uniform",
                                               "sq4_uniform",
                                               "sq8_local",
                                               "sq4_local",
                                               "pqfs",
                                               "rabitq",
                                               "rom, fp32",
                                               "rom, fp16",
                                               "rom, bf16",
                                               "rom, sq8",
                                               "rom, sq4",
                                               "rom, sq4_uniform",
                                               "rom, pq",
                                               "rom, pqfs",
                                               "rom, rabitq",
                                               "pca, rom, sq8_uniform",
                                               "fht, sq8_uniform",
                                               "mrle, fp32",
                                               "mrle, split3+5");
    CheckHalfPiPNNQuantizer(bf16, metric, configuration);
}

TEST_CASE("HGraph PiPNN RaBitQ scalar construction accepts native half inputs",
          "[ut][pipnn][hgraph][half_input][pipnn_rabitq]") {
    const bool bf16 = GENERATE(false, true);
    const bool fused = GENERATE(false, true);
    CheckHalfPiPNNQuantizer(bf16,
                            vsag::MetricType::METRIC_TYPE_L2SQR,
                            fused ? "build fused split3+5" : "build split3+5");
}

TEST_CASE("HGraph PiPNN fused split3+5 half input build search and reload",
          "[ut][pipnn][hgraph][half_input][rabitq_split][fused][quantizer_matrix]") {
    const bool bf16 = GENERATE(false, true);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    CheckHalfPiPNNQuantizer(bf16, metric, "fused split3+5");
}

// HalfFusedSafety: independent non-power-of-two and non-finite coverage.
namespace {

vsag::JsonType
MakeHalfFusedSafetyParam(int base_bits) {
    auto parameter = MakePiPNNHGraphParam();
    parameter["base_quantization_type"].SetString("rabitq");
    parameter["precise_quantization_type"].SetString("rabitq");
    parameter["rabitq_bits_per_dim_base"].SetInt(base_bits);
    parameter["rabitq_bits_per_dim_precise"].SetInt(8 - base_bits);
    parameter["rabitq_bits_per_dim_query"].SetInt(32);
    parameter["use_reorder"].SetBool(true);
    parameter["base_io_type"].SetString("memory_io");
    parameter["base_supplement_io_type"].SetString("memory_io");
    parameter["graph_io_type"].SetString("memory_io");
    parameter["reorder_source"].SetString("base");
    parameter["rabitq_use_fht"].SetBool(true);
    parameter["use_mci"].SetBool(false);
    parameter["store_raw_vector"].SetBool(false);
    parameter["rabitq_fused_datacell"].SetBool(true);
    return parameter;
}

std::vector<uint16_t>
MakeHalfFusedSafetyVectors(bool bf16, int64_t dim, int64_t count) {
    std::vector<uint16_t> halves(count * dim);
    std::mt19937 rng(20261105);
    std::vector<float> row(dim);
    for (int64_t point = 0; point < count; ++point) {
        float norm = 0.0F;
        for (int64_t d = 0; d < dim; ++d) {
            const auto sample = static_cast<int>(rng() % 2000) - 1000;
            row[d] = (sample < 0 ? sample : sample + 1) / 1001.0F;
            norm += row[d] * row[d];
        }
        norm = std::sqrt(norm);
        for (int64_t d = 0; d < dim; ++d) {
            const float value = row[d] / norm;
            halves[point * dim + d] =
                bf16 ? vsag::generic::FloatToBF16(value) : vsag::generic::FloatToFP16(value);
        }
    }
    return halves;
}

}  // namespace

TEST_CASE("HGraph PiPNN fused half input handles non-power-of-two dimensions",
          "[ut][pipnn][hgraph][half_input][quantizer_matrix][HalfFusedSafety][fused]") {
    // Exercise a non-power-of-two dimension without padding either source buffer.
    // A direct half-to-float reinterpretation is not safe.
    constexpr int64_t dim = 33;
    constexpr int64_t count = 64;
    const bool bf16 = GENERATE(false, true);
    const int base_bits = GENERATE(1, 3);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    CAPTURE(bf16, base_bits, metric);
    auto common = MakePiPNNCommonParam(dim, metric);
    common.data_type_ = bf16 ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
    auto parameter = MakeHalfFusedSafetyParam(base_bits);
    auto index = MakePiPNNIndex(parameter, common);
    auto halves = MakeHalfFusedSafetyVectors(bf16, dim, count);
    std::vector<int64_t> ids(count);
    for (int64_t row = 0; row < count; ++row) {
        ids[row] = 5000 + row * 7;
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float16Vectors(halves.data())
                    ->Owner(false);
    auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    REQUIRE(index->GetNumElements() == count);
    const auto check = [&](const auto& target) {
        for (const int64_t row : {int64_t{0}, count - 1}) {
            CAPTURE(row);
            // A separately allocated exact-size query exercises the public boundary.
            std::vector<uint16_t> query_halves(halves.begin() + row * dim,
                                               halves.begin() + (row + 1) * dim);
            auto query = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(dim)
                             ->Float16Vectors(query_halves.data())
                             ->Owner(false);
            auto result = target->KnnSearch(query, 1, R"({"hgraph":{"ef_search":128}})");
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == 1);
            REQUIRE(std::isfinite(result.value()->GetDistances()[0]));
            REQUIRE(result.value()->GetIds()[0] == ids[row]);
        }
    };
    check(index);
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakePiPNNIndex(parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == count);
    check(restored);
}

TEST_CASE("HGraph split-codes half input default UpdateVector stays in bounds",
          "[ut][pipnn][hgraph][half_input][rabitq_split][update_vector]") {
    // Regression: UpdateVector's non-force self-distance check used to size its decode
    // scratch from get_vectors()' native stride (dim*sizeof(uint16_t) for half). A RaBitQ
    // split cell decodes through a float* ABI and writes dim FP32 words, so a split-codes
    // index with a half dtype overran that scratch. The public FP32 row must be read
    // instead. The fused variant is covered above; this keeps store_raw_vector=false and
    // rabitq_fused_datacell=false so basic_flatten_codes_ is the RaBitQSplitDataCell.
    constexpr int64_t dim = 33;
    constexpr int64_t count = 64;
    const bool bf16 = GENERATE(false, true);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    CAPTURE(bf16, metric);
    auto common = MakePiPNNCommonParam(dim, metric);
    common.data_type_ = bf16 ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
    auto parameter = MakePiPNNHGraphParam();
    parameter["base_quantization_type"].SetString("rabitq");
    parameter["precise_quantization_type"].SetString("rabitq");
    parameter["rabitq_bits_per_dim_base"].SetInt(3);
    parameter["rabitq_bits_per_dim_precise"].SetInt(5);
    parameter["rabitq_bits_per_dim_query"].SetInt(32);
    parameter["use_reorder"].SetBool(true);
    parameter["use_mci"].SetBool(false);
    parameter["store_raw_vector"].SetBool(false);
    // Leave the fused datacell unset so basic_flatten_codes_ stays a RaBitQSplitDataCell.
    REQUIRE_FALSE(parameter.Contains("rabitq_fused_datacell"));
    auto index = MakePiPNNIndex(parameter, common);
    auto halves = MakeHalfFusedSafetyVectors(bf16, dim, count);
    std::vector<int64_t> ids(count);
    for (int64_t row = 0; row < count; ++row) {
        ids[row] = 4000 + row * 3;
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float16Vectors(halves.data())
                    ->Owner(false);
    auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    REQUIRE(index->GetNumElements() == count);
    std::vector<uint16_t> updated(dim);
    for (int64_t d = 0; d < dim; ++d) {
        const auto value =
            bf16 ? vsag::generic::BF16ToFloat(halves[d]) : vsag::generic::FP16ToFloat(halves[d]);
        updated[d] = bf16 ? vsag::generic::FloatToBF16(value * 1.125F)
                          : vsag::generic::FloatToFP16(value * 1.125F);
    }
    auto update = vsag::Dataset::Make()
                      ->NumElements(1)
                      ->Dim(dim)
                      ->Float16Vectors(updated.data())
                      ->Owner(false);
    const auto before = index->CalcDistanceById(update, ids.front());
    REQUIRE(before.has_value());
    // Omit force_update so the self-distance comparison decodes the stored row.
    auto accepted = index->UpdateVector(ids.front(), update);
    REQUIRE(accepted.has_value());
    REQUIRE(accepted.value());
    const auto after = index->CalcDistanceById(update, ids.front());
    REQUIRE(after.has_value());
    REQUIRE(after.value() < before.value());
    auto result = index->KnnSearch(update, 1, R"({"hgraph":{"ef_search":128}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == ids.front());
    REQUIRE(std::isfinite(result.value()->GetDistances()[0]));
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakePiPNNIndex(parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == count);
    const auto persisted = restored->CalcDistanceById(update, ids.front());
    REQUIRE(persisted.has_value());
    REQUIRE(std::abs(persisted.value() - after.value()) < 1e-5F);
    auto accepted_after_reload = restored->UpdateVector(ids.front(), update);
    REQUIRE(accepted_after_reload.has_value());
}

TEST_CASE("HGraph fused half input default UpdateVector preserves connectivity and reload",
          "[ut][pipnn][hgraph][half_input][rabitq_split][fused][update_vector]") {
    constexpr int64_t dim = 33;
    constexpr int64_t count = 64;
    const bool bf16 = GENERATE(false, true);
    const int base_bits = GENERATE(1, 3);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    CAPTURE(bf16, base_bits, metric);
    auto common = MakePiPNNCommonParam(dim, metric);
    common.data_type_ = bf16 ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
    const auto parameter = MakeHalfFusedSafetyParam(base_bits);
    auto index = MakePiPNNIndex(parameter, common);
    auto halves = MakeHalfFusedSafetyVectors(bf16, dim, count);
    std::vector<int64_t> ids(count);
    for (int64_t row = 0; row < count; ++row) {
        ids[row] = 9000 + row * 7;
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float16Vectors(halves.data())
                    ->Owner(false);
    auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    const auto graph = std::static_pointer_cast<vsag::HGraph>(index->GetInnerIndex());
    const auto checksum = graph->GraphChecksum();
    const auto neighbors = vsag::HGraphFusedInputTestAccess::NeighborLabels(*graph, 0);
    REQUIRE_FALSE(neighbors.empty());
    const auto neighbor_row = (neighbors.front() - ids.front()) / 7;
    REQUIRE(neighbor_row > 0);
    REQUIRE(neighbor_row < count);
    std::vector<uint16_t> updated(dim);
    for (int64_t d = 0; d < dim; ++d) {
        const auto value =
            bf16 ? vsag::generic::BF16ToFloat(halves[d]) : vsag::generic::FP16ToFloat(halves[d]);
        updated[d] =
            bf16 ? vsag::generic::FloatToBF16(value * 1.125F) : EncodeFP16Input(value * 1.125F);
    }
    auto update = vsag::Dataset::Make()
                      ->NumElements(1)
                      ->Dim(dim)
                      ->Float16Vectors(updated.data())
                      ->Owner(false);
    auto neighbor_query = vsag::Dataset::Make()
                              ->NumElements(1)
                              ->Dim(dim)
                              ->Float16Vectors(halves.data() + neighbor_row * dim)
                              ->Owner(false);
    const auto before = index->CalcDistanceById(update, ids.front());
    REQUIRE(before.has_value());
    // Omit force_update: both native self-distance and neighbor-distance checks must run.
    auto accepted = index->UpdateVector(ids.front(), update);
    REQUIRE(accepted.has_value());
    REQUIRE(accepted.value());
    auto after = index->CalcDistanceById(update, ids.front());
    REQUIRE(after.has_value());
    REQUIRE(after.value() < before.value());
    const auto check = [&](const auto& target) {
        auto inner = std::static_pointer_cast<vsag::HGraph>(target->GetInnerIndex());
        REQUIRE(inner->GraphChecksum() == checksum);
        REQUIRE(target->GetNumElements() == count);
        auto persisted_distance = target->CalcDistanceById(update, ids.front());
        REQUIRE(persisted_distance.has_value());
        REQUIRE(std::abs(persisted_distance.value() - after.value()) < 1e-5F);
        // Moving a node onto an actual connected neighbor must be rejected, not forced.
        auto self_distance = target->CalcDistanceById(neighbor_query, ids.front());
        auto neighbor_distance = target->CalcDistanceById(neighbor_query, neighbors.front());
        REQUIRE(self_distance.has_value());
        REQUIRE(neighbor_distance.has_value());
        REQUIRE(neighbor_distance.value() < self_distance.value());
        auto rejected = target->UpdateVector(ids.front(), neighbor_query);
        REQUIRE(rejected.has_value());
        REQUIRE_FALSE(rejected.value());
        auto unchanged = target->CalcDistanceById(update, ids.front());
        REQUIRE(unchanged.has_value());
        REQUIRE(std::abs(unchanged.value() - after.value()) < 1e-5F);
        REQUIRE(inner->GraphChecksum() == checksum);
        auto result = target->KnnSearch(update, 1, R"({"hgraph":{"ef_search":128}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == ids.front());
        REQUIRE(std::isfinite(result.value()->GetDistances()[0]));
    };
    check(index);
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakePiPNNIndex(parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    check(restored);
    auto accepted_after_reload = restored->UpdateVector(ids.front(), update);
    REQUIRE(accepted_after_reload.has_value());
    REQUIRE(accepted_after_reload.value());
    check(restored);
}

TEST_CASE("HGraph PiPNN fused half input rejects non-finite build and tight queries",
          "[ut][pipnn][hgraph][half_input][quantizer_matrix][HalfFusedSafety][fused]") {
    constexpr int64_t dim = 33;
    constexpr int64_t count = 64;
    const bool bf16 = GENERATE(false, true);
    const int base_bits = GENERATE(1, 3);
    const auto metric =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    CAPTURE(bf16, base_bits, metric);
    auto common = MakePiPNNCommonParam(dim, metric);
    common.data_type_ = bf16 ? vsag::DataTypes::DATA_TYPE_BF16 : vsag::DataTypes::DATA_TYPE_FP16;
    auto parameter = MakeHalfFusedSafetyParam(base_bits);
    auto halves = MakeHalfFusedSafetyVectors(bf16, dim, count);
    std::vector<int64_t> ids(count);
    for (int64_t row = 0; row < count; ++row) {
        ids[row] = 7000 + row;
    }
    const auto base_dataset = [&](std::vector<uint16_t>& values) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float16Vectors(values.data())
            ->Owner(false);
    };
    auto index = MakePiPNNIndex(parameter, common);
    auto built = index->Build(base_dataset(halves));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    // Encode IEEE quiet NaN, +Inf, -Inf directly: the conversion helpers are
    // intended for finite input and must not mask the actual boundary payload.
    const std::array<uint16_t, 3> invalid_bits =
        bf16 ? std::array<uint16_t, 3>{0x7FC0, 0x7F80, 0xFF80}
             : std::array<uint16_t, 3>{0x7E00, 0x7C00, 0xFC00};
    for (const uint16_t bits : invalid_bits) {
        CAPTURE(bits);
        auto invalid_base = halves;
        invalid_base.back() = bits;  // Last real coordinate, not an FHT padding slot.
        auto rejected_index = MakePiPNNIndex(parameter, common);
        auto rejected_build = rejected_index->Build(base_dataset(invalid_base));
        REQUIRE_FALSE(rejected_build.has_value());
        REQUIRE(rejected_build.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(rejected_index->GetNumElements() == 0);
        for (const int64_t coordinate : {int64_t{0}, dim - 1}) {
            CAPTURE(coordinate);
            std::vector<uint16_t> query_halves(halves.begin(), halves.begin() + dim);
            query_halves[coordinate] = bits;
            auto query = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(dim)
                             ->Float16Vectors(query_halves.data())
                             ->Owner(false);
            auto result = index->KnnSearch(
                query, 1, R"({"hgraph":{"ef_search":128,"rabitq_one_bit_search":true}})");
            REQUIRE_FALSE(result.has_value());
            REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(index->GetNumElements() == count);
        }
    }
}

// OrdinaryRaBitQTypedFallback: cover the non-fused, no-reorder SQ8 fallback.
// Half-input adapters report QUANTIZATION_ADAPTER_rabitq rather than rabitq.

TEST_CASE("HGraph ordinary RaBitQ typed input build add and reload",
          "[ut][hgraph][rabitq][half_input][OrdinaryRaBitQTypedFallback]") {
    constexpr int64_t dim = 64;
    constexpr int64_t build_count = 64;
    constexpr int64_t add_count = 8;
    constexpr int64_t total_count = build_count + add_count;
    constexpr int64_t k = 3;
    const auto input_type = GENERATE(vsag::DataTypes::DATA_TYPE_FLOAT,
                                     vsag::DataTypes::DATA_TYPE_FP16,
                                     vsag::DataTypes::DATA_TYPE_BF16);
    const std::string graph_type = GENERATE("odescent", "nsw");
    CAPTURE(input_type, graph_type);

    // Keep the shared safe allocator alive until both indexes/results are gone.
    auto common = MakePiPNNCommonParam(dim);
    common.data_type_ = input_type;
    auto parameter = MakePiPNNHGraphParam();
    parameter["graph_type"].SetString(graph_type);
    parameter["base_quantization_type"].SetString("rabitq");
    parameter["rabitq_bits_per_dim_base"].SetInt(1);
    parameter["rabitq_bits_per_dim_query"].SetInt(32);
    parameter["use_reorder"].SetBool(false);
    // Existing FP32 contract: incremental temporary-SQ8 rebuild needs raw vectors.
    parameter["store_raw_vector"].SetBool(true);
    parameter["rabitq_fused_datacell"].SetBool(false);
    parameter["use_mci"].SetBool(false);
    auto index = MakePiPNNIndex(parameter, common);

    // Stable, distinct, nonzero coordinates; no legacy FP16 zero encoder.
    std::vector<float> floats(total_count * dim);
    std::vector<uint16_t> halves(total_count * dim);
    std::vector<int64_t> ids(total_count);
    std::mt19937 rng(20261105);
    for (int64_t row = 0; row < total_count; ++row) {
        ids[row] = 9000 + row * 7;
        for (int64_t d = 0; d < dim; ++d) {
            const int sample = static_cast<int>(rng() % 2000) - 1000;
            const float value = (sample < 0 ? sample : sample + 1) / 1001.0F;
            floats[row * dim + d] = value;
            if (input_type == vsag::DataTypes::DATA_TYPE_BF16) {
                halves[row * dim + d] = vsag::generic::FloatToBF16(value);
            } else if (input_type == vsag::DataTypes::DATA_TYPE_FP16) {
                halves[row * dim + d] = EncodeFP16Input(value);
            }
        }
    }
    const auto dataset = [&](int64_t start, int64_t count) {
        auto result = vsag::Dataset::Make()
                          ->NumElements(count)
                          ->Dim(dim)
                          ->Ids(ids.data() + start)
                          ->Owner(false);
        if (input_type == vsag::DataTypes::DATA_TYPE_FLOAT) {
            result->Float32Vectors(floats.data() + start * dim);
        } else {
            result->Float16Vectors(halves.data() + start * dim);
        }
        return result;
    };

    const auto built = index->Build(dataset(0, build_count));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    REQUIRE(index->GetNumElements() == build_count);
    // More than one row is essential: Add also has a temporary-build-data predicate.
    const auto added = index->Add(dataset(build_count, add_count));
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    REQUIRE(index->GetNumElements() == total_count);

    const auto check_search = [&](const auto& target) {
        for (const int64_t row : {int64_t{0}, build_count - 1, build_count, total_count - 1}) {
            CAPTURE(row);
            // Exact-size typed buffers make accidental FP32 half-input reads visible
            // to sanitizers, without depending on the surrounding base allocation.
            std::vector<float> query_float;
            std::vector<uint16_t> query_half;
            auto query = vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Owner(false);
            if (input_type == vsag::DataTypes::DATA_TYPE_FLOAT) {
                query_float.assign(floats.begin() + row * dim, floats.begin() + (row + 1) * dim);
                query->Float32Vectors(query_float.data());
            } else {
                query_half.assign(halves.begin() + row * dim, halves.begin() + (row + 1) * dim);
                query->Float16Vectors(query_half.data());
            }
            const auto found = target->KnnSearch(query, k, R"({"hgraph":{"ef_search":128}})");
            REQUIRE(found.has_value());
            REQUIRE(found.value() != nullptr);
            REQUIRE(found.value()->GetNumElements() == 1);
            REQUIRE(found.value()->GetDim() == k);
            REQUIRE(found.value()->GetIds() != nullptr);
            REQUIRE(found.value()->GetDistances() != nullptr);
            for (int64_t rank = 0; rank < k; ++rank) {
                const auto label = found.value()->GetIds()[rank];
                REQUIRE(std::find(ids.begin(), ids.end(), label) != ids.end());
                REQUIRE(std::isfinite(found.value()->GetDistances()[rank]));
                for (int64_t previous = 0; previous < rank; ++previous) {
                    REQUIRE(found.value()->GetIds()[previous] != label);
                }
            }
            // RaBitQ 1-bit is approximate: deliberately do not assert self top-1.
        }
    };
    check_search(index);
    const auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakePiPNNIndex(parameter, common);
    const auto loaded = restored->Deserialize(binary.value());
    REQUIRE(loaded.has_value());
    REQUIRE(restored->GetNumElements() == total_count);
    check_search(restored);
}

TEST_CASE("HGraph typed no-train terminal feature and range parity",
          "[ut][pipnn][hgraph][TypedNoTrainFeatureParity]") {
    constexpr int64_t dim = 8;
    constexpr int64_t count = 16;
    constexpr float radius = 1024.0F;
    const auto input_type = GENERATE(vsag::DataTypes::DATA_TYPE_FLOAT,
                                     vsag::DataTypes::DATA_TYPE_FP16,
                                     vsag::DataTypes::DATA_TYPE_BF16);
    const std::string codec = GENERATE("fp32", "fp16", "bf16", "sq8_local", "sq4_local");
    CAPTURE(input_type, codec);
    auto common = MakePiPNNCommonParam(dim);
    common.data_type_ = input_type;
    auto native_common = common;
    native_common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto parameter = MakePiPNNHGraphParam();
    parameter["base_quantization_type"].SetString(codec);
    parameter["use_reorder"].SetBool(false);
    auto typed = MakePiPNNIndex(parameter, common);
    auto native = MakePiPNNIndex(parameter, native_common);
    const auto check_features = [&]() {
        for (const auto feature : {vsag::IndexFeature::NEED_TRAIN,
                                   vsag::IndexFeature::SUPPORT_RANGE_SEARCH,
                                   vsag::IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER}) {
            CAPTURE(feature);
            CHECK(typed->CheckFeature(feature) == native->CheckFeature(feature));
        }
        REQUIRE_FALSE(native->CheckFeature(vsag::IndexFeature::NEED_TRAIN));
        REQUIRE(native->CheckFeature(vsag::IndexFeature::SUPPORT_RANGE_SEARCH));
        REQUIRE(native->CheckFeature(vsag::IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER));
        REQUIRE_FALSE(typed->CheckFeature(vsag::IndexFeature::NEED_TRAIN));
        REQUIRE(typed->CheckFeature(vsag::IndexFeature::SUPPORT_RANGE_SEARCH));
        REQUIRE(typed->CheckFeature(vsag::IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER));
    };
    check_features();

    // Nonzero binary-exact input avoids legacy FP16 zero/subnormal conversion.
    // FLOAT control receives identical decoded coordinates.
    std::vector<float> decoded(count * dim);
    std::vector<uint16_t> halves(count * dim);
    std::vector<int64_t> ids(count);
    for (int64_t row = 0; row < count; ++row) {
        ids[row] = 6000 + row * 7;
        for (int64_t d = 0; d < dim; ++d) {
            const auto offset = row * dim + d;
            const float value = 1.0F + static_cast<float>(offset) / 64.0F;
            decoded[offset] = value;
            if (input_type == vsag::DataTypes::DATA_TYPE_FP16) {
                halves[offset] = vsag::generic::FloatToFP16(value);
                decoded[offset] = vsag::generic::FP16ToFloat(halves[offset]);
            } else if (input_type == vsag::DataTypes::DATA_TYPE_BF16) {
                halves[offset] = vsag::generic::FloatToBF16(value);
                decoded[offset] = vsag::generic::BF16ToFloat(halves[offset]);
            }
        }
    }
    const bool half_input = input_type != vsag::DataTypes::DATA_TYPE_FLOAT;
    const auto dataset = [&](bool half) {
        auto data =
            vsag::Dataset::Make()->NumElements(count)->Dim(dim)->Ids(ids.data())->Owner(false);
        return half ? data->Float16Vectors(halves.data()) : data->Float32Vectors(decoded.data());
    };
    auto built = typed->Build(dataset(half_input));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    auto native_built = native->Build(dataset(false));
    REQUIRE(native_built.has_value());
    REQUIRE(native_built.value().empty());
    REQUIRE(typed->GetNumElements() == count);
    REQUIRE(native->GetNumElements() == count);
    check_features();

    // Radius contains every point; unlimited results and ef_search > count.
    const std::string search_parameters = R"({"hgraph":{"ef_search":64}})";
    for (const bool use_typed : {false, true}) {
        CAPTURE(use_typed);
        auto target = use_typed ? typed : native;
        // Exact-size typed query buffers catch accidental FP32 reads under ASan.
        std::vector<float> query_float(decoded.begin(), decoded.begin() + dim);
        std::vector<uint16_t> query_half(halves.begin(), halves.begin() + dim);
        auto query = vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Owner(false);
        if (use_typed and half_input) {
            query->Float16Vectors(query_half.data());
        } else {
            query->Float32Vectors(query_float.data());
        }
        const auto check_result = [&](const auto& result, bool filtered) {
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetNumElements() == 1);
            REQUIRE(result.value()->GetDim() == (filtered ? count / 2 : count));
            std::vector<int64_t> found;
            for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
                const auto id = result.value()->GetIds()[i];
                const float distance = result.value()->GetDistances()[i];
                REQUIRE(std::find(ids.begin(), ids.end(), id) != ids.end());
                REQUIRE(std::isfinite(distance));
                REQUIRE(distance >= 0.0F);
                REQUIRE(distance <= radius);
                if (filtered) {
                    REQUIRE((id - ids[0]) % 14 == 0);
                }
                found.push_back(id);
            }
            std::sort(found.begin(), found.end());
            REQUIRE(std::adjacent_find(found.begin(), found.end()) == found.end());
        };
        check_result(target->RangeSearch(query, radius, search_parameters), false);
        // The std::function overload is a blacklist: true means exclude.
        const std::function<bool(int64_t)> exclude_odd_rows = [&](int64_t id) {
            return ((id - ids[0]) / 7) % 2 != 0;
        };
        check_result(target->RangeSearch(query, radius, search_parameters, exclude_odd_rows), true);
    }
}

TEST_CASE("HGraph fused input converts finite half values without changing float input",
          "[ut][pipnn][hgraph][half_input][fused_bounds]") {
    constexpr int64_t dim = 3;
    const auto type = GENERATE(vsag::DataTypes::DATA_TYPE_FP16,
                               vsag::DataTypes::DATA_TYPE_BF16,
                               vsag::DataTypes::DATA_TYPE_FLOAT);
    CAPTURE(type);
    auto common = MakePiPNNCommonParam(dim);
    common.data_type_ = type;
    vsag::HGraph graph(vsag::HGraph::CheckAndMappingExternalParam(MakePiPNNHGraphParam(), common),
                       common);
    vsag::Vector<float> scratch(common.allocator_.get());
    scratch.assign(4, 42.0F);
    // Literal encodings/expected values avoid testing a converter against itself.
    // Includes signed zero and the minimum positive half subnormal.
    const std::array<uint16_t, 6> fp16{0x0000, 0x8000, 0x3c00, 0xc000, 0x3800, 0x0001};
    const std::array<uint16_t, 6> bf16{0x0000, 0x8000, 0x3f80, 0xc000, 0x3f00, 0x0001};
    const float minimum = type == vsag::DataTypes::DATA_TYPE_BF16 ? 0x1p-133F : 0x1p-24F;
    const std::array<float, 6> expected{0.0F, -0.0F, 1.0F, -2.0F, 0.5F, minimum};
    const bool passthrough = type == vsag::DataTypes::DATA_TYPE_FLOAT;
    const void* input =
        passthrough ? static_cast<const void*>(expected.data())
                    : static_cast<const void*>(
                          type == vsag::DataTypes::DATA_TYPE_FP16 ? fp16.data() : bf16.data());
    const auto* result = vsag::HGraphFusedInputTestAccess::Convert(graph, input, 2, scratch);
    REQUIRE(result != nullptr);
    if (passthrough) {
        REQUIRE(result == expected.data());
        REQUIRE(scratch.size() == 4);
        REQUIRE(std::all_of(scratch.begin(), scratch.end(), [](float v) { return v == 42.0F; }));
    } else {
        REQUIRE(result == scratch.data());
        REQUIRE(scratch.size() == expected.size());
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        CAPTURE(i);
        REQUIRE(std::isfinite(result[i]));
        REQUIRE(result[i] == expected[i]);
        REQUIRE(std::signbit(result[i]) == std::signbit(expected[i]));
    }

    // count==0 permits nullptr: never dereference or form nullptr+0 in the test.
    // A vector's data() after resize(0) need not be nullptr.
    result = vsag::HGraphFusedInputTestAccess::Convert(graph, nullptr, 0, scratch);
    if (passthrough) {
        REQUIRE(result == nullptr);
        REQUIRE(scratch.size() == 4);
    } else {
        REQUIRE(scratch.empty());
        REQUIRE(result == scratch.data());
    }
}

TEST_CASE("HGraph fused half input rejects invalid spans before resizing or reading",
          "[ut][pipnn][hgraph][half_input][fused_bounds]") {
    constexpr int64_t dim = 3;
    const auto type = GENERATE(vsag::DataTypes::DATA_TYPE_FP16, vsag::DataTypes::DATA_TYPE_BF16);
    CAPTURE(type);
    auto common = MakePiPNNCommonParam(dim);
    common.data_type_ = type;
    vsag::HGraph graph(vsag::HGraph::CheckAndMappingExternalParam(MakePiPNNHGraphParam(), common),
                       common);
    vsag::Vector<float> scratch(common.allocator_.get());
    scratch.assign(3, 42.0F);
    const auto* previous_data = scratch.data();
    const auto previous_capacity = scratch.capacity();
    // Only one valid source element: accepted huge counts must never reach a read.
    const uint16_t dummy = 0x3c00;
    const auto reject = [&](const void* data, uint64_t count, const std::string& message) {
        CAPTURE(count, message);
        bool caught = false;
        try {
            (void)vsag::HGraphFusedInputTestAccess::Convert(graph, data, count, scratch);
        } catch (const vsag::VsagException& error) {
            caught = true;
            REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(std::string(error.what()).find(message) != std::string::npos);
        }
        // bad_alloc/length_error must not masquerade as an argument guard.
        REQUIRE(caught);
        REQUIRE(scratch.data() == previous_data);
        REQUIRE(scratch.capacity() == previous_capacity);
        REQUIRE(scratch.size() == 3);
        REQUIRE(std::all_of(scratch.begin(), scratch.end(), [](float v) { return v == 42.0F; }));
    };
    SECTION("nonnull count requires a source") {
        reject(nullptr, 1, "fused HGraph half input must not be null");
    }
    SECTION("count times dimension overflow") {
        const auto count = std::numeric_limits<uint64_t>::max() / uint64_t{dim} + 1;
        reject(&dummy, count, "fused HGraph input element count overflows");
    }
    SECTION("converted float byte span overflow without element overflow") {
        const auto count =
            static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float) / dim) + 1;
        REQUIRE(count <= std::numeric_limits<uint64_t>::max() / uint64_t{dim});
        REQUIRE(count * uint64_t{dim} > std::numeric_limits<size_t>::max() / sizeof(float));
        reject(&dummy, count, "fused HGraph converted input size overflows");
    }
}

TEST_CASE("HGraph Tune trains transforms on packed native rows",
          "[ut][pipnn][hgraph][half_input][tune_packing]") {
    const auto type = GENERATE(vsag::DataTypes::DATA_TYPE_FLOAT,
                               vsag::DataTypes::DATA_TYPE_FP16,
                               vsag::DataTypes::DATA_TYPE_BF16);
    const int64_t dim = GENERATE(7, 8);
    const std::string chain = GENERATE("pca,fp32", "mrle,pca,fp32");
    constexpr int64_t count = 40;
    CAPTURE(type, dim, chain);
    auto common = MakePiPNNCommonParam(dim);
    common.data_type_ = type;
    auto parameter = MakePiPNNHGraphParam();
    parameter["store_raw_vector"].SetBool(true);
    std::vector<float> decoded(count * dim);
    std::vector<uint16_t> halves(count * dim);
    std::vector<int64_t> ids(count);
    for (int64_t row = 0; row < count; ++row) {
        ids[row] = 7000 + row;
        for (int64_t d = 0; d < dim; ++d) {
            const auto offset = row * dim + d;
            const float value =
                1.0F + static_cast<float>((row * 17 + d * 11 + row * d * 3) % 127) / 32.0F;
            halves[offset] = type == vsag::DataTypes::DATA_TYPE_BF16
                                 ? vsag::generic::FloatToBF16(value)
                                 : EncodeFP16Input(value);
            decoded[offset] = type == vsag::DataTypes::DATA_TYPE_BF16
                                  ? vsag::generic::BF16ToFloat(halves[offset])
                                  : vsag::generic::FP16ToFloat(halves[offset]);
        }
    }
    const bool half = type != vsag::DataTypes::DATA_TYPE_FLOAT;
    auto data = vsag::Dataset::Make()->NumElements(count)->Dim(dim)->Ids(ids.data())->Owner(false);
    if (half) {
        data->Float16Vectors(halves.data());
    } else {
        data->Float32Vectors(decoded.data());
    }
    auto index = MakePiPNNIndex(parameter, common);
    auto built = index->Build(data);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    auto tuned_parameter = parameter;
    tuned_parameter["base_quantization_type"].SetString("tq");
    tuned_parameter["tq_chain"].SetString(chain);
    tuned_parameter["mrle_dim"].SetInt(dim);
    vsag::JsonType tune;
    tune["index_param"].SetJson(tuned_parameter);
    auto tuned = index->Tune(tune.Dump());
    REQUIRE(tuned.has_value());
    REQUIRE(tuned.value());

    // Independent Train gets contiguous native input, never Tune's reconstruction buffer.
    // Compare encoded vectors, not just distances: full-dimensional PCA preserves distances
    // even when trained on the wrong samples, hiding this packing regression in recall tests.
    auto mapped = std::dynamic_pointer_cast<vsag::HGraphParameter>(
        vsag::HGraph::CheckAndMappingExternalParam(tuned_parameter, common));
    auto reference = vsag::FlattenInterface::MakeInstance(mapped->base_codes_param, common);
    const void* training =
        half ? static_cast<const void*>(halves.data()) : static_cast<const void*>(decoded.data());
    reference->Train(training, count);
    for (int64_t row = 0; row < count; ++row) {
        reference->InsertVector(half ? static_cast<const void*>(halves.data() + row * dim)
                                     : static_cast<const void*>(decoded.data() + row * dim),
                                row);
    }
    const auto check = [&](const auto& target) {
        auto graph = std::dynamic_pointer_cast<vsag::HGraph>(target->GetInnerIndex());
        auto actual = vsag::HGraphFusedInputTestAccess::BaseCodes(*graph);
        REQUIRE(actual->GetQuantizerCodeSize() == reference->GetQuantizerCodeSize());
        for (int64_t row = 0; row < count; ++row) {
            CAPTURE(row);
            auto expected_code = reference->AcquireCodesById(row);
            auto actual_code = actual->AcquireCodesById(row);
            REQUIRE(expected_code);
            REQUIRE(actual_code);
            CHECK(std::memcmp(expected_code.Data(), actual_code.Data(), dim * sizeof(float)) == 0);
        }
        auto query = vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Owner(false);
        if (half) {
            query->Float16Vectors(halves.data());
        } else {
            query->Float32Vectors(decoded.data());
        }
        auto result = target->KnnSearch(query, 1, R"({"hgraph":{"ef_search":64}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        CHECK(result.value()->GetIds()[0] == ids[0]);
        CHECK(std::isfinite(result.value()->GetDistances()[0]));
    };
    check(index);
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakePiPNNIndex(tuned_parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    check(restored);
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

TEST_CASE("HGraph PiPNN builds from RaBitQ scalar rows before split",
          "[ut][pipnn][hgraph][pipnn_rabitq]") {
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    const int bits = GENERATE(1, 3);
    const bool fused = GENERATE(false, true);
    if (fused && metric == vsag::MetricType::METRIC_TYPE_COSINE) {
        return;
    }
    CAPTURE(metric, bits, fused);
    constexpr int64_t dim = 64;
    constexpr int64_t count = 257;
    auto common = MakePiPNNCommonParam(dim, metric);
    auto p = MakePiPNNHGraphParam();
    p["pipnn_build_quantization_type"].SetString("rabitq");
    REQUIRE_THROWS(MakePiPNNIndex(p, common));
    p["use_reorder"].SetBool(true);
    p["base_quantization_type"].SetString("rabitq");
    p["precise_quantization_type"].SetString("rabitq");
    p["rabitq_bits_per_dim_query"].SetInt(32);
    p["rabitq_bits_per_dim_base"].SetInt(bits);
    p["rabitq_bits_per_dim_precise"].SetInt(7 - bits);
    REQUIRE_THROWS(MakePiPNNIndex(p, common));
    p["rabitq_bits_per_dim_precise"].SetInt(8 - bits);
    p["fast_encode_rabitq"].SetBool(false);
    REQUIRE_THROWS(MakePiPNNIndex(p, common));
    p["fast_encode_rabitq"].SetBool(true);
    p["pipnn_incremental_add"].SetBool(true);
    REQUIRE_THROWS(MakePiPNNIndex(p, common));
    p["pipnn_incremental_add"].SetBool(false);
    if (fused) {
        p["rabitq_fused_train_type"].SetString("e_means");
        REQUIRE_THROWS(MakePiPNNIndex(p, common));
        p["rabitq_fused_datacell"].SetBool(true);
        p["use_mci"].SetBool(false);
        p["base_io_type"].SetString("memory_io");
        p["base_supplement_io_type"].SetString("memory_io");
        p["graph_io_type"].SetString("memory_io");
        p["reorder_source"].SetString("base");
        p["rabitq_use_fht"].SetBool(true);
        p["store_raw_vector"].SetBool(false);
        p["rabitq_fused_train_type"].SetString("unknown");
        REQUIRE_THROWS(MakePiPNNIndex(p, common));
        p["rabitq_fused_train_type"].SetString("e_means");
    }
    if (fused && bits == 3 && metric == vsag::MetricType::METRIC_TYPE_L2SQR) {
        // An explicit RaBitQ build must override the Alpha-CNG preset's SQ8 default.
        const bool cng = GENERATE(false, true);
        CAPTURE(cng);
        p[vsag::PIPNN_PARAMETER_CNG_REVERSE].SetBool(cng);
        auto mapped = std::dynamic_pointer_cast<vsag::HGraphParameter>(
            vsag::HGraph::CheckAndMappingExternalParam(p, common));
        REQUIRE(mapped->pipnn_param.UsesRaBitQ());
        REQUIRE(mapped->pipnn_param.cng_reverse == cng);
    }
    p["pipnn_max_leaf_size"].SetUint64(48);
    p["pipnn_min_leaf_size"].SetUint64(8);
    p["pipnn_leader_sample_rate"].SetFloat(0.1F);
    p["build_thread_count"].SetInt(4);
    auto index = MakePiPNNIndex(p, common);
    std::vector<int64_t> labels(count);
    std::vector<float> data(count * dim);
    std::mt19937 rng(3479);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i + 200;
        for (int64_t j = 0; j < dim; ++j) data[i * dim + j] = (rng() & 1U) ? 1.F : -1.F;
    }
    // A repeated label selects the non-batched writer and compacts subsequent rows.
    std::vector<int64_t> failed;
    if (fused && bits == 1) {
        labels[2] = labels[1];
        failed.push_back(labels[1]);
    }
    REQUIRE(index->Build(MakeDataset(data, labels, dim, count)).value() == failed);
    auto snapshot = index->Serialize();
    REQUIRE(snapshot.has_value());
    auto restored = MakePiPNNIndex(p, common);
    REQUIRE(restored->Deserialize(snapshot.value()).has_value());
    auto query = MakeDataset(data, labels, dim, 1);
    for (const auto& target : {index, restored}) {
        auto result = target->KnnSearch(query, 5, R"({"hgraph":{"ef_search":128}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 5);
        REQUIRE(result.value()->GetIds()[0] == labels.front());
    }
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
        parameter[vsag::PIPNN_PARAMETER_ADAPTIVE_PRUNING].SetBool(false);
        parameter["pipnn_incremental_add"].SetBool(true);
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

namespace {

vsag::JsonType
MakeFusedCngParam() {
    auto parameter = MakeHalfFusedSafetyParam(3);
    parameter["max_degree"].SetInt(64);
    parameter["ef_construction"].SetInt(200);
    parameter["pipnn_cng_reverse"].SetBool(true);
    parameter["rabitq_fused_layout"].SetString("external_supplement");
    return parameter;
}

}  // namespace

TEST_CASE("HGraph use_ginger has no effect outside fused split", "[ut][hgraph][use_ginger]") {
    auto common = MakePiPNNCommonParam(128);
    const auto mapped = [&](const vsag::JsonType& config) {
        return vsag::HGraph::CheckAndMappingExternalParam(config, common)->ToJson().Dump();
    };
    SECTION("ordinary HGraph retains its metric, quantizer and graph") {
        common.metric_ = vsag::MetricType::METRIC_TYPE_IP;
        for (const auto* input : {R"({})",
                                  R"({"base_quantization_type":"sq8"})",
                                  R"({"rabitq_fused_datacell":false})"}) {
            CAPTURE(input);
            auto config = vsag::JsonType::Parse(input);
            const auto expected = mapped(config);
            config["use_ginger"].SetBool(true);
            CHECK(mapped(config) == expected);
        }
    }
    SECTION("split codes alone do not enable fusion or change the bit split") {
        auto config = MakeFusedCngParam();
        config.Erase("rabitq_fused_layout");
        config["rabitq_fused_datacell"].SetBool(false);
        const auto expected = mapped(config);
        config["use_ginger"].SetBool(true);
        CHECK(mapped(config) == expected);
    }
    SECTION("ordinary fused split keeps its existing defaults") {
        auto config = MakeFusedCngParam();
        const auto expected = mapped(config);
        config["use_ginger"].SetBool(false);
        CHECK(mapped(config) == expected);
    }
    SECTION("inactive flags still require booleans") {
        CHECK_THROWS_AS(mapped(vsag::JsonType::Parse(R"({"use_ginger":1})")), vsag::VsagException);
        CHECK_THROWS_AS(mapped(vsag::JsonType::Parse(R"({"rabitq_fused_datacell":1})")),
                        vsag::VsagException);
    }
}

TEST_CASE("HGraph use_ginger matches the stored 4+4 layout",
          "[ut][hgraph][use_ginger][ginger_csr]") {
    auto common = MakePiPNNCommonParam(1024);
    const auto map = [&](const vsag::JsonType& config) {
        return std::static_pointer_cast<vsag::HGraphParameter>(
            vsag::HGraph::CheckAndMappingExternalParam(config, common));
    };
    auto preset = vsag::JsonType::Parse(R"({"rabitq_fused_datacell":true,"use_ginger":true})");
    auto full = MakeFusedCngParam();
    full.Erase("ef_construction");
    full["build_thread_count"].SetInt(32);
    full["pipnn_fanout"].SetJson(vsag::JsonType::Parse("[10,3]"));
    full["pipnn_build_quantization_type"].SetString("sq8_local");
    full["rabitq_bits_per_dim_base"].SetInt(4);
    full["rabitq_bits_per_dim_precise"].SetInt(4);
    full["rabitq_fused_pca_type"].SetString("ginger");
    full["rabitq_fused_graph_storage"].SetString("ginger_csr");
    full["rabitq_fused_graph_reorder"].SetBool(true);
    const auto expected = vsag::test::parse_stored_fused_param(full, common)->ToJson().Dump();
    CHECK(map(preset)->ToJson().Dump() == expected);
    CHECK(preset.Dump() == R"({"rabitq_fused_datacell":true,"use_ginger":true})");
    CHECK_THROWS_AS(map(full), vsag::VsagException);
    CHECK(map(vsag::JsonType::Parse(R"({"use_ginger":false})"))->ToJson().Dump() ==
          map(vsag::JsonType::Parse("{}"))->ToJson().Dump());

    SECTION("the preset owns all five internal layout fields") {
        for (const auto* option : {R"({"rabitq_fused_pca_type":"ginger"})",
                                   R"({"rabitq_fused_pca_dim":0})",
                                   R"({"rabitq_fused_graph_storage":"ginger_csr"})",
                                   R"({"rabitq_fused_graph_reorder":true})",
                                   R"({"rabitq_fused_csr_buffer_size":4096})"}) {
            CAPTURE(option);
            for (const auto* config : {R"({})",
                                       R"({"use_ginger":false})",
                                       R"({"use_ginger":true})",
                                       R"({"rabitq_fused_datacell":true,"use_ginger":true})"}) {
                CAPTURE(config);
                auto invalid = vsag::JsonType::Parse(config);
                invalid.UpdateJson(vsag::JsonType::Parse(option));
                CHECK_THROWS_AS(map(invalid), vsag::VsagException);
            }
        }
    }
    SECTION("degree and build concurrency remain tunable") {
        preset["max_degree"].SetInt(32);
        preset["build_thread_count"].SetInt(8);
        const auto configured = map(preset);
        CHECK(configured->bottom_graph_param->max_degree_ == 32);
        CHECK(configured->build_thread_count == 8);
        CHECK(configured->rabitq_fused_pca_dim == 0);
        CHECK(configured->fused_csr_buffer_size == 4096);
    }
    SECTION("Tune cannot change a live index to the Ginger layout") {
        auto index = MakePiPNNIndex(MakePiPNNHGraphParam(), common);
        const auto ignored = index->Tune(R"({"index_param":{"use_ginger":true}})");
        REQUIRE(ignored.has_value());
        const auto tuned =
            index->Tune(R"({"index_param":{"rabitq_fused_datacell":true,"use_ginger":true}})");
        REQUIRE_FALSE(tuned.has_value());
        CHECK(tuned.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
    SECTION("incompatible settings are rejected before building") {
        for (const auto* option : {R"({"use_ginger":1})",
                                   R"({"graph_type":"nsw"})",
                                   R"({"rabitq_bits_per_dim_base":3})",
                                   R"({"base_supplement_io_type":"async_io"})",
                                   R"({"use_d2graph":true})",
                                   R"({"d2_dim":112})",
                                   R"({"use_mci":true})",
                                   R"({"store_raw_vector":true})"}) {
            CAPTURE(option);
            auto invalid = preset;
            invalid.UpdateJson(vsag::JsonType::Parse(option));
            CHECK_THROWS_AS(map(invalid), vsag::VsagException);
        }
        preset["reorder_source"].SetString("precise");
        CHECK_THROWS_AS(map(preset), vsag::VsagException);
        preset.Erase("reorder_source");
        common.dim_ = 1;
        CHECK_THROWS_AS(map(preset), vsag::VsagException);
        common.dim_ = 1024;
        common.extra_info_size_ = 8;
        CHECK_THROWS_AS(map(preset), vsag::VsagException);
        common = MakePiPNNCommonParam(1024, vsag::MetricType::METRIC_TYPE_IP);
        CHECK_THROWS_AS(map(preset), vsag::VsagException);
    }
}

TEST_CASE("HGraph use_ginger builds and calibrates with only ef_search",
          "[ut][hgraph][use_ginger][ginger_csr][distance_early_stop]") {
    using Access = vsag::HGraphFusedInputTestAccess;
    constexpr int64_t dim = 512;
    constexpr int64_t count = 512;
    const auto common = MakePiPNNCommonParam(dim);
    const auto config =
        vsag::JsonType::Parse(R"({"rabitq_fused_datacell":true,"use_ginger":true})");
    auto index = MakePiPNNIndex(config, common);
    // Repeated coordinates keep the variance within the first aligned PCA width.
    std::vector<float> rows(count * dim);
    std::mt19937 rng(3778);
    std::uniform_real_distribution<float> sample(-0.5F, 0.5F);
    for (int64_t i = 0; i < count; ++i) {
        auto* row = rows.data() + i * dim;
        std::generate_n(row, 64, [&]() { return sample(rng); });
        for (int64_t d = 64; d < dim; ++d) {
            row[d] = row[d % 64];
        }
    }
    std::vector<int64_t> labels(count);
    std::iota(labels.begin(), labels.end(), 1000);
    REQUIRE(index->Build(MakeDataset(rows, labels, dim, count)).has_value());
    const auto query = MakeDataset(rows, labels, dim, 1);
    const std::string search = R"({"hgraph":{"ef_search":64}})";
    const auto graph = std::static_pointer_cast<vsag::HGraph>(index->GetInnerIndex());
    CHECK(Access::Reordered(*graph));
    CHECK(Access::FusedCell(*graph).UsesGingerCsr());
    CHECK(Access::FusedCell(*graph).UsesGingerPca());
    CHECK(Access::PcaDim(*graph) == 112);
    REQUIRE(index->KnnSearch(query, 10, search).has_value());
    CHECK_FALSE(Access::HasCalibration(*graph));

    const auto snapshot = index->Serialize();
    REQUIRE(snapshot.has_value());
    auto restored = MakePiPNNIndex(config, common);
    REQUIRE(restored->Deserialize(snapshot.value()).has_value());
    REQUIRE(restored->SetImmutable().has_value());
    const auto result = restored->KnnSearch(query, 10, search);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 10);
    CHECK(result.value()->GetIds()[0] == labels.front());
    const auto reloaded = std::static_pointer_cast<vsag::HGraph>(restored->GetInnerIndex());
    CHECK(Access::Reordered(*reloaded));
    CHECK(Access::HasCalibration(*reloaded));
}

TEST_CASE("HGraph Alpha-CNG validates independent fused PCA navigation",
          "[ut][pipnn][hgraph][rabitq_split][fused][fused_pca]") {
    auto parameter = MakeFusedCngParam();
    auto common = MakePiPNNCommonParam(128);
    const auto map = [&]() { return vsag::test::parse_stored_fused_param(parameter, common); };
    const auto original = map();
    REQUIRE(original->rabitq_fused_pca_dim == 0);
    parameter["rabitq_fused_pca_dim"].SetInt(0);
    CHECK(original->CheckCompatibility(map()));

    parameter["rabitq_fused_pca_dim"].SetInt(32);
    const auto projected = map();
    REQUIRE(projected->rabitq_fused_pca_dim == 32);
    CHECK_FALSE(original->CheckCompatibility(projected));
    auto restored = std::make_shared<vsag::HGraphParameter>();
    restored->data_type = common.data_type_;
    restored->FromJson(projected->ToJson());
    CHECK(projected->CheckCompatibility(restored));
    restored->FromJson(original->ToJson());
    CHECK(restored->rabitq_fused_pca_dim == 0);

    SECTION("dimension must be integral and smaller than the input") {
        for (const int dim : {-1, 128, 129}) {
            CAPTURE(dim);
            parameter["rabitq_fused_pca_dim"].SetInt(dim);
            CHECK_THROWS(vsag::test::make_stored_fused_index(parameter, common));
        }
        parameter["rabitq_fused_pca_dim"].SetFloat(32.5F);
        CHECK_THROWS(map());
    }
    SECTION("the original split codec must retain its full dimension") {
        parameter["rabitq_pca_dim"].SetInt(32);
        CHECK_THROWS(map());
    }
    SECTION("require external split and Alpha-CNG") {
        parameter["rabitq_fused_layout"].SetString("inline");
        CHECK_THROWS(map());
        parameter["rabitq_fused_layout"].SetString("external_supplement");
        parameter["pipnn_cng_reverse"].SetBool(false);
        CHECK_THROWS(map());
    }
    SECTION("a codes-only build cannot populate PCA navigation rows") {
        parameter["pipnn_build_quantization_type"].SetString("rabitq");
        CHECK_THROWS(map());
    }
    SECTION("require FP32 and squared L2") {
        common.data_type_ = vsag::DataTypes::DATA_TYPE_FP16;
        CHECK_THROWS(map());
        common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
        common.metric_ = vsag::MetricType::METRIC_TYPE_IP;
        CHECK_THROWS(vsag::test::make_stored_fused_index(parameter, common));
    }
    SECTION("require reranking from base codes") {
        parameter["use_reorder"].SetBool(false);
        CHECK_THROWS(map());
    }
}

TEST_CASE("HGraph Alpha-CNG fused PCA preserves full split distances after reload",
          "[ut][pipnn][hgraph][rabitq_split][fused][fused_pca]") {
    constexpr int64_t dim = 128;
    constexpr int64_t count = 192;
    constexpr int64_t nq = 3;
    constexpr int64_t k = 7;
    constexpr int64_t nav_dim = 31;
    auto parameter = MakeFusedCngParam();
    parameter["rabitq_fused_pca_dim"].SetInt(nav_dim);
    const auto common = MakePiPNNCommonParam(dim);
    auto index = vsag::test::make_stored_fused_index(parameter, common);
    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> sample(-0.5F, 0.5F);
    std::vector<float> vectors((count + nq) * dim);
    std::generate(vectors.begin(), vectors.end(), [&]() { return sample(rng); });
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = 1000 + 3 * i;
    }
    auto build = index->Build(MakeDataset(vectors, labels, dim, count));
    REQUIRE(build.has_value());
    REQUIRE(build.value().empty());
    const auto graph = std::static_pointer_cast<vsag::HGraph>(index->GetInnerIndex());
    REQUIRE(vsag::HGraphFusedInputTestAccess::PcaDim(*graph) == nav_dim);

    // Held-out queries exercise the discarded coordinates and per-query projection state.
    auto* queries = vectors.data() + count * dim;
    auto batch =
        vsag::Dataset::Make()->NumElements(nq)->Dim(dim)->Float32Vectors(queries)->Owner(false);
    const auto params = R"({"hgraph":{"ef_search":64,"rabitq_rerank_candidates":24}})";
    auto before = index->KnnSearch(batch, k, params);
    REQUIRE(before.has_value());
    REQUIRE(before.value()->GetNumElements() == nq);
    REQUIRE(before.value()->GetDim() == k);
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = vsag::test::make_stored_fused_index(parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == count);
    const auto loaded = std::static_pointer_cast<vsag::HGraph>(restored->GetInnerIndex());
    REQUIRE(vsag::HGraphFusedInputTestAccess::PcaDim(*loaded) == nav_dim);

    for (int64_t i = 0; i < nq; ++i) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(queries + i * dim)
                         ->Owner(false);
        const auto after = restored->KnnSearch(query, k, params);
        REQUIRE(after.has_value());
        REQUIRE(after.value()->GetDim() == k);
        const auto stats = vsag::JsonType::Parse(after.value()->GetStatistics());
        CHECK(stats["reorder_lower_bound_probe_count"].GetUint64() > 0);
        CHECK(stats["reorder_distance_count"].GetUint64() <= 24);
        for (int64_t j = 0; j < k; ++j) {
            CAPTURE(i, j);
            const auto id = after.value()->GetIds()[j];
            const auto distance = after.value()->GetDistances()[j];
            CHECK(id == before.value()->GetIds()[i * k + j]);
            CHECK(distance == before.value()->GetDistances()[i * k + j]);
            // Direct scoring reads the full 3+5 code without any PCA traversal hints.
            const auto full = index->CalcDistanceById(query, id);
            REQUIRE(full.has_value());
            CHECK(std::fabs(distance - full.value()) <= 1e-4F * std::max(1.0F, full.value()));
        }
        const auto rejected = after.value()->GetIds()[0];
        const auto filtered = restored->KnnSearch(
            query, k, params, [rejected](int64_t id) { return id == rejected; });
        REQUIRE(filtered.has_value());
        REQUIRE(filtered.value()->GetDim() == k);
        for (int64_t j = 0; j < k; ++j) {
            CHECK(filtered.value()->GetIds()[j] != rejected);
        }
    }
    parameter["rabitq_fused_pca_dim"].SetInt(64);
    auto incompatible = vsag::test::make_stored_fused_index(parameter, common);
    CHECK_FALSE(incompatible->Deserialize(binary.value()).has_value());
}

TEST_CASE("Fused TQ4 calibration follows the effective deletion filter",
          "[ut][pipnn][hgraph][ginger_csr][distance_early_stop]") {
    constexpr int64_t dim = 128;
    constexpr int64_t count = 1024;
    constexpr int64_t k = 10;
    const bool mark_removed = GENERATE(false, true);
    CAPTURE(mark_removed);
    auto parameter = MakeFusedCngParam();
    parameter["max_degree"].SetInt(16);
    parameter["rabitq_bits_per_dim_base"].SetInt(4);
    parameter["rabitq_bits_per_dim_precise"].SetInt(4);
    parameter["rabitq_fused_graph_storage"].SetString("ginger_csr");
    parameter["rabitq_fused_pca_type"].SetString("ginger");
    parameter["rabitq_fused_pca_dim"].SetInt(48);
    parameter["support_duplicate"].SetBool(false);
    const auto common = MakePiPNNCommonParam(dim);
    auto index = vsag::test::make_stored_fused_index(parameter, common);
    std::mt19937 rng(3778);
    std::uniform_real_distribution<float> sample(-0.5F, 0.5F);
    std::vector<float> vectors(count * dim);
    std::generate(vectors.begin(), vectors.end(), [&]() { return sample(rng); });
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = 1000 + i;
    }
    REQUIRE(index->Build(MakeDataset(vectors, labels, dim, count)).has_value());
    if (mark_removed) {
        const auto removed = index->Remove({labels.front()});
        REQUIRE(removed.has_value());
        REQUIRE(removed.value() == 1);
    }
    REQUIRE(index->SetImmutable().has_value());
    const auto graph = std::static_pointer_cast<vsag::HGraph>(index->GetInnerIndex());
    REQUIRE_FALSE(vsag::HGraphFusedInputTestAccess::HasCalibration(*graph));
    // Use the same default search with no caller filter in both cases.
    const auto query = MakeDataset(vectors, labels, dim, 1);
    const auto result = index->KnnSearch(query, k, R"({"hgraph":{"ef_search":64}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == k);
    CHECK(vsag::HGraphFusedInputTestAccess::HasCalibration(*graph) == (not mark_removed));
    const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
    CHECK(stats.Contains("early_stop_count") == (not mark_removed));
    if (mark_removed) {
        const auto* ids = result.value()->GetIds();
        CHECK(std::count(ids, ids + k, labels.front()) == 0);
    }
}

TEST_CASE("HGraph Alpha-CNG Ginger PCA updates and reloads 4+4 CSR navigation codes",
          "[ut][pipnn][hgraph][rabitq_split][fused][fused_pca][ginger_pca][ginger_csr]") {
    // Omit the dimension for automatic selection, then exercise explicit zero and
    // both the scalar tail and the four-at-a-time projection paths.
    const int64_t requested = GENERATE(-1, 0, 31, 48, 240);
    const int64_t dim = requested == 240 ? 1024 : (requested < 0 ? 512 : 128);
    const uint64_t expected_dim = requested < 0 ? 112 : static_cast<uint64_t>(requested);
    constexpr int64_t count = 96;
    constexpr int64_t k = 7;
    CAPTURE(dim, requested, expected_dim);
    auto parameter = MakeFusedCngParam();
    parameter["rabitq_bits_per_dim_base"].SetInt(4);
    parameter["rabitq_bits_per_dim_precise"].SetInt(4);
    parameter["rabitq_fused_graph_storage"].SetString("ginger_csr");
    parameter["rabitq_fused_pca_type"].SetString("ginger");
    if (requested >= 0) {
        parameter["rabitq_fused_pca_dim"].SetInt(requested);
    }
    const auto common = MakePiPNNCommonParam(dim);
    auto index = vsag::test::make_stored_fused_index(parameter, common);

    // Centering 96 points leaves at most 95 nonzero axes. The first aligned
    // dimension, 112, therefore always covers 90% of the variance at dim 512.
    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> sample(-0.5F, 0.5F);
    std::vector<float> vectors(count * dim);
    std::generate(vectors.begin(), vectors.end(), [&]() { return sample(rng); });
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = 1000 + 3 * i;
    }
    const auto built = index->Build(MakeDataset(vectors, labels, dim, count));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());

    // Verify the stored navigation row against an independent projection and
    // encoding. Full-dimensional reranking alone can hide stale navigation codes.
    const auto check_navigation = [&](const auto& target, const float* vector) {
        const auto graph = std::static_pointer_cast<vsag::HGraph>(target->GetInnerIndex());
        const auto& cell = vsag::HGraphFusedInputTestAccess::FusedCell(*graph);
        REQUIRE(cell.UsesGingerCsr());
        REQUIRE(cell.UsesGingerPca());
        REQUIRE(cell.PcaDim() == expected_dim);
        REQUIRE(cell.GetLabel(cell.GetNodeRecord(0)) == labels.front());
        std::vector<uint8_t> code;
        if (expected_dim == 0) {
            CHECK(cell.PcaCodec() == nullptr);
        } else {
            REQUIRE(cell.PcaCodec() != nullptr);
            std::vector<float> projected(expected_dim);
            cell.Project(vector, projected.data());
            code.resize(vsag::GingerPcaCodec::CodeSize(expected_dim));
            cell.PcaCodec()->Encode(projected.data(), code.data());
            CHECK(std::equal(code.begin(), code.end(), cell.PcaCode(0)));
        }
        return code;
    };
    const auto initial = check_navigation(index, vectors.data());
    std::vector<float> updated(dim);
    for (int64_t i = 0; i < dim; ++i) {
        updated[i] = vectors[i] + 0.25F * vectors[dim + i];
    }
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(updated.data())
                     ->Owner(false);
    const auto before = index->CalcDistanceById(query, labels.front());
    REQUIRE(before.has_value());
    const auto changed = index->UpdateVector(labels.front(), query, true);
    REQUIRE(changed.has_value());
    REQUIRE(changed.value());
    const auto after = index->CalcDistanceById(query, labels.front());
    REQUIRE(after.has_value());
    CHECK(after.value() < before.value());
    const auto replacement = check_navigation(index, updated.data());
    if (expected_dim > 0) {
        CHECK(replacement != initial);
    }

    const auto search = [&](const auto& target) {
        const auto params = R"({"hgraph":{"ef_search":80,"rabitq_rerank_candidates":32}})";
        const auto found = target->KnnSearch(query, k, params);
        REQUIRE(found.has_value());
        const auto result = found.value();
        REQUIRE(result->GetDim() == k);
        CHECK(result->GetIds()[0] == labels.front());
        if (expected_dim > 0) {
            const auto stats = vsag::JsonType::Parse(result->GetStatistics());
            CHECK(stats["reorder_lower_bound_probe_count"].GetUint64() > 0);
        }
        const auto filtered =
            target->KnnSearch(query, k, params, [&](int64_t id) { return id == labels.front(); });
        REQUIRE(filtered.has_value());
        REQUIRE(filtered.value()->GetDim() == k);
        for (int64_t i = 0; i < k; ++i) {
            CHECK(filtered.value()->GetIds()[i] != labels.front());
            const auto full = target->CalcDistanceById(query, result->GetIds()[i]);
            REQUIRE(full.has_value());
            CHECK(std::abs(result->GetDistances()[i] - full.value()) <=
                  1e-4F * std::max(1.0F, full.value()));
        }
        return result;
    };
    const auto expected = search(index);
    const auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto wrong_type = parameter;
    wrong_type["rabitq_fused_pca_type"].SetString("sq8_local");
    CHECK_FALSE(vsag::test::make_stored_fused_index(wrong_type, common)
                    ->Deserialize(binary.value())
                    .has_value());
    auto wrong_dim = parameter;
    wrong_dim["rabitq_fused_pca_dim"].SetInt(64);
    CHECK_FALSE(vsag::test::make_stored_fused_index(wrong_dim, common)
                    ->Deserialize(binary.value())
                    .has_value());

    // An omitted target and an explicit zero both request automatic selection.
    if (requested < 0) {
        parameter["rabitq_fused_pca_dim"].SetInt(0);
    }
    auto restored = vsag::test::make_stored_fused_index(parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == count);
    const auto restored_code = check_navigation(restored, updated.data());
    CHECK(restored_code == replacement);
    const auto actual = search(restored);
    REQUIRE(restored->SetImmutable().has_value());
    const auto frozen = restored->KnnSearch(
        query,
        k,
        R"({"hgraph":{"ef_search":80,"rabitq_rerank_candidates":32,"search_no_lock":true}})");
    REQUIRE(frozen.has_value());
    REQUIRE(frozen.value()->GetDim() == k);
    for (int64_t i = 0; i < k; ++i) {
        CHECK(frozen.value()->GetIds()[i] == expected->GetIds()[i]);
        CHECK(frozen.value()->GetDistances()[i] == expected->GetDistances()[i]);
        CHECK(actual->GetIds()[i] == expected->GetIds()[i]);
        CHECK(actual->GetDistances()[i] == expected->GetDistances()[i]);
    }

    if (expected_dim == 240) {
        // After update and reload, the two routing stages may share a packed query
        // within a row, but neither may reuse it for the next row in A/B/A.
        std::vector<float> rows;
        rows.reserve(3 * dim);
        rows.insert(rows.end(), updated.begin(), updated.end());
        rows.insert(rows.end(), vectors.begin() + dim, vectors.begin() + 2 * dim);
        rows.insert(rows.end(), updated.begin(), updated.end());
        const auto params = R"({"hgraph":{"ef_search":16,"search_no_lock":true}})";
        for (const bool filtered : {false, true}) {
            const auto run = [&](int64_t row, int64_t n) {
                const auto input = vsag::Dataset::Make()
                                       ->NumElements(n)
                                       ->Dim(dim)
                                       ->Float32Vectors(rows.data() + row * dim)
                                       ->Owner(false);
                if (filtered) {
                    return restored->KnnSearch(
                        input, k, params, [&](int64_t id) { return id == labels.front(); });
                }
                return restored->KnnSearch(input, k, params);
            };
            const auto result = run(0, 3);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetNumElements() == 3);
            REQUIRE(result.value()->GetDim() == k);
            for (int64_t row = 0; row < 3; ++row) {
                CAPTURE(filtered, row);
                const auto single = run(row, 1);
                REQUIRE(single.has_value());
                REQUIRE(single.value()->GetDim() == k);
                for (int64_t j = 0; j < k; ++j) {
                    const auto offset = row * k + j;
                    CHECK(result.value()->GetIds()[offset] == single.value()->GetIds()[j]);
                    CHECK(result.value()->GetDistances()[offset] ==
                          single.value()->GetDistances()[j]);
                    if (filtered) {
                        CHECK(result.value()->GetIds()[offset] != labels.front());
                    }
                }
            }
        }
    }
}

TEST_CASE("HGraph fused split admits a queued writer before new readers",
          "[ut][pipnn][hgraph][rabitq_split][fused][ginger_csr][fused_writer]") {
    constexpr int64_t dim = 128;
    constexpr int64_t count = 128;
    constexpr int64_t renamed = 9001;
    constexpr int64_t k = 10;
    const std::string operation = GENERATE("update_id", "update_vector", "remove");
    CAPTURE(operation);
    auto parameter = MakeFusedCngParam();
    parameter["rabitq_bits_per_dim_base"].SetInt(4);
    parameter["rabitq_bits_per_dim_precise"].SetInt(4);
    parameter["rabitq_fused_graph_storage"].SetString("ginger_csr");
    const auto common = MakePiPNNCommonParam(dim);
    auto index = vsag::test::make_stored_fused_index(parameter, common);
    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> sample(-0.5F, 0.5F);
    std::vector<float> vectors(count * dim);
    std::generate(vectors.begin(), vectors.end(), [&]() { return sample(rng); });
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = 1000 + i;
    }
    REQUIRE(index->Build(MakeDataset(vectors, labels, dim, count)).has_value());
    const auto graph = std::static_pointer_cast<vsag::HGraph>(index->GetInnerIndex());
    const auto query = MakeDataset(vectors, labels, dim, 1);
    const auto params = R"({"hgraph":{"ef_search":64}})";
    const auto search = [&]() { return index->KnnSearch(query, k, params); };

    const auto mutate = [&](bool expect_rejection) {
        const auto check = [expect_rejection](const auto& changed) {
            if (expect_rejection) {
                return not changed.has_value() and
                       changed.error().type == vsag::ErrorType::INVALID_ARGUMENT;
            }
            return changed.has_value() and changed.value();
        };
        if (operation == "remove") {
            return check(index->Remove({labels.front()}));
        }
        if (operation == "update_vector") {
            return check(index->UpdateVector(labels.front(), query, true));
        }
        return check(index->UpdateId(labels.front(), renamed));
    };

    // Hold an actual search open until the writer has requested the global lock.
    // New queries must wait, but a nested query must finish under the outer lock.
    std::promise<void> reader_started;
    std::future<bool> writer;
    std::future<decltype(search())> reader;
    bool rejected = false;
    bool pending = false;
    bool blocked = false;
    int64_t nested = -1;
    const auto filter = [&](int64_t) {
        if (writer.valid()) {
            return false;
        }
        rejected = mutate(true);
        writer = std::async(std::launch::async, mutate, false);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            if (vsag::HGraphFusedInputTestAccess::WriterPending(*graph)) {
                pending = true;
                break;
            }
            std::this_thread::yield();
        }
        const auto inner = search();
        if (inner.has_value() and inner.value()->GetDim() == k) {
            nested = inner.value()->GetIds()[0];
        }
        reader = std::async(std::launch::async, [&]() {
            reader_started.set_value();
            return search();
        });
        reader_started.get_future().wait();
        blocked = reader.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout;
        return false;
    };
    const auto result = index->KnnSearch(query, k, params, filter);
    REQUIRE(writer.valid());
    REQUIRE(writer.get());
    REQUIRE(reader.valid());
    const auto after = reader.get();
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == k);
    CHECK(result.value()->GetIds()[0] == labels.front());
    CHECK(rejected);
    CHECK(pending);
    CHECK(blocked);
    CHECK(nested == labels.front());
    REQUIRE(after.has_value());
    REQUIRE(after.value()->GetDim() == k);
    const auto* ids = after.value()->GetIds();
    if (operation != "update_vector") {
        CHECK(std::count(ids, ids + k, labels.front()) == 0);
    }
    if (operation != "remove") {
        CHECK(ids[0] == (operation == "update_vector" ? labels.front() : renamed));
    }
    CHECK_FALSE(vsag::HGraphFusedInputTestAccess::WriterPending(*graph));
}

TEST_CASE("HGraph Alpha-CNG fused split searches updated Ginger CSR rows across reload and freeze",
          "[ut][pipnn][hgraph][rabitq_split][fused][fused_pca][ginger_csr]") {
    constexpr int64_t dim = 128;
    constexpr int64_t count = 192;
    constexpr int64_t k = 7;
    constexpr int64_t renamed = 9001;
    const bool flush_each_row = GENERATE(false, true);
    const std::string layout = GENERATE("inline", "external_supplement", "pca");
    CAPTURE(flush_each_row, layout);
    auto parameter = MakeFusedCngParam();
    if (layout == "inline") {
        parameter["rabitq_fused_layout"].SetString("inline");
    } else {
        parameter["rabitq_bits_per_dim_base"].SetInt(4);
        parameter["rabitq_bits_per_dim_precise"].SetInt(4);
    }
    if (layout == "pca") {
        parameter["rabitq_fused_pca_dim"].SetInt(48);
    }
    parameter["rabitq_fused_graph_storage"].SetString("ginger_csr");
    if (flush_each_row) {
        parameter["rabitq_fused_csr_buffer_size"].SetInt(1);
    }
    const auto common = MakePiPNNCommonParam(dim);
    auto index = vsag::test::make_stored_fused_index(parameter, common);
    std::mt19937 rng(20261221);
    std::uniform_real_distribution<float> sample(-0.5F, 0.5F);
    std::vector<float> vectors((count + 1) * dim);
    std::generate(vectors.begin(), vectors.end(), [&]() { return sample(rng); });
    std::vector<int64_t> labels(count + 1);
    for (int64_t i = 0; i <= count; ++i) {
        labels[i] = 1000 + 3 * i;
    }
    const auto built = index->Build(MakeDataset(vectors, labels, dim, count));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    const auto graph = std::static_pointer_cast<vsag::HGraph>(index->GetInnerIndex());
    const auto& cell = vsag::HGraphFusedInputTestAccess::FusedCell(*graph);
    REQUIRE(cell.UsesGingerCsr());
    REQUIRE(cell.CsrRowCount() == count);
    REQUIRE(cell.BufferedRowCount() == 0);

    auto added = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Ids(labels.data() + count)
                     ->Float32Vectors(vectors.data() + count * dim)
                     ->Owner(false);
    const auto inserted = index->Add(added);
    REQUIRE(inserted.has_value());
    REQUIRE(inserted.value().empty());
    REQUIRE(index->GetNumElements() == count + 1);
    // Query and snapshot paths must expose the same sorted physical edges.
    const auto read_row = [&](const auto& storage, vsag::InnerIdType id) {
        vsag::Vector<vsag::InnerIdType> row(common.allocator_.get());
        storage.GetNeighbors(id, row);
        REQUIRE(std::is_sorted(row.begin(), row.end()));
        return row;
    };
    std::vector<vsag::Vector<vsag::InnerIdType>> rows;
    for (vsag::InnerIdType i = 0; i <= count; ++i) {
        rows.push_back(read_row(cell, i));
    }
    REQUIRE_FALSE(rows.back().empty());
    const auto pending = cell.BufferedRowCount();
    if (flush_each_row) {
        REQUIRE(pending == 0);
        REQUIRE(cell.CsrRowCount() == count + 1);
    } else {
        REQUIRE(pending > 0);
        REQUIRE(cell.CsrRowCount() == count);
    }

    // Vector and label writes must leave the pending adjacency lists intact.
    std::vector<float> updated(vectors.end() - dim, vectors.end());
    for (auto& value : updated) {
        value *= 1.125F;
    }
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(updated.data())
                     ->Owner(false);
    const auto old_distance = index->CalcDistanceById(query, labels.back());
    REQUIRE(old_distance.has_value());
    const auto changed = index->UpdateVector(labels.back(), query);
    REQUIRE(changed.has_value());
    REQUIRE(changed.value());
    const auto relabeled = index->UpdateId(labels.back(), renamed);
    REQUIRE(relabeled.has_value());
    REQUIRE(relabeled.value());
    const auto new_distance = index->CalcDistanceById(query, renamed);
    REQUIRE(new_distance.has_value());
    REQUIRE(new_distance.value() < old_distance.value());
    const auto params = R"({"hgraph":{"ef_search":128,"rabitq_rerank_candidates":32}})";
    const auto unfiltered = index->KnnSearch(query, k, params);
    REQUIRE(unfiltered.has_value());
    REQUIRE(unfiltered.value()->GetDim() == k);
    REQUIRE(unfiltered.value()->GetIds()[0] == renamed);
    if (layout == "pca") {
        // The unlocked, unfiltered path reuses the decoded CSR row as scratch.
        // Check the ordered result against normal locked traversal before any deletion.
        auto frozen = vsag::test::make_stored_fused_index(parameter, common);
        const auto snapshot = index->Serialize();
        REQUIRE(snapshot.has_value());
        REQUIRE(frozen->Deserialize(snapshot.value()).has_value());
        REQUIRE(frozen->SetImmutable().has_value());
        const auto unlocked =
            R"({"hgraph":{"ef_search":128,"rabitq_rerank_candidates":32,"search_no_lock":true}})";
        const auto fast_result = frozen->KnnSearch(query, k, unlocked);
        REQUIRE(fast_result.has_value());
        REQUIRE(fast_result.value()->GetDim() == k);
        for (int64_t i = 0; i < k; ++i) {
            CHECK(fast_result.value()->GetIds()[i] == unfiltered.value()->GetIds()[i]);
            CHECK(fast_result.value()->GetDistances()[i] == unfiltered.value()->GetDistances()[i]);
        }
    }
    const auto removed = unfiltered.value()->GetIds()[1];
    const auto deleted = index->Remove({removed});
    REQUIRE(deleted.has_value());
    REQUIRE(deleted.value() == 1);
    REQUIRE(cell.BufferedRowCount() == pending);

    const auto check_export = [&](const auto& target, bool reused_label) {
        const auto exported = target->ExportIDs();
        REQUIRE(exported.has_value());
        const auto n = exported.value()->GetNumElements();
        REQUIRE(n == target->GetNumElements());
        const auto* ids = exported.value()->GetIds();
        REQUIRE(ids != nullptr);
        CHECK(std::count(ids, ids + n, removed) == (reused_label ? 1 : 0));
        CHECK(std::count(ids, ids + n, renamed) == 1);
        CHECK(std::count(ids, ids + n, labels.back()) == 0);
    };
    const auto check = [&](const auto& target) {
        const auto inner = std::static_pointer_cast<vsag::HGraph>(target->GetInnerIndex());
        const auto& storage = vsag::HGraphFusedInputTestAccess::FusedCell(*inner);
        for (vsag::InnerIdType i = 0; i <= count; ++i) {
            CAPTURE(i);
            REQUIRE(read_row(storage, i) == rows[i]);
        }
        REQUIRE(target->GetNumElements() == count);
        REQUIRE(target->CheckIdExist(renamed));
        CHECK_FALSE(target->CheckIdExist(labels.back()));
        CHECK_FALSE(target->CheckIdExist(removed));
        check_export(target, false);
        const auto result = target->KnnSearch(query, k, params);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        REQUIRE(result.value()->GetIds()[0] == renamed);
        const auto filtered =
            target->KnnSearch(query, k, params, [renamed](int64_t id) { return id == renamed; });
        REQUIRE(filtered.has_value());
        REQUIRE(filtered.value()->GetDim() == k);
        for (int64_t i = 0; i < k; ++i) {
            CHECK(result.value()->GetIds()[i] != removed);
            CHECK(filtered.value()->GetIds()[i] != removed);
            CHECK(filtered.value()->GetIds()[i] != renamed);
        }
        return result.value();
    };
    const auto expected = check(index);
    REQUIRE(cell.BufferedRowCount() == pending);
    const auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto mismatch = parameter;
    mismatch["rabitq_fused_layout"].SetString("external_supplement");
    mismatch["rabitq_fused_pca_dim"].SetInt(64);
    auto incompatible = vsag::test::make_stored_fused_index(mismatch, common);
    CHECK_FALSE(incompatible->Deserialize(binary.value()).has_value());
    CHECK(incompatible->GetNumElements() == 0);

    parameter["rabitq_fused_csr_buffer_size"].SetInt(flush_each_row ? 4096 : 1);
    auto restored = vsag::test::make_stored_fused_index(parameter, common);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(index->SetImmutable().has_value());
    CHECK_FALSE(index->UpdateVector(renamed, query).has_value());
    for (const auto& target : {index, restored}) {
        const auto inner = std::static_pointer_cast<vsag::HGraph>(target->GetInnerIndex());
        const auto& compacted = vsag::HGraphFusedInputTestAccess::FusedCell(*inner);
        REQUIRE(compacted.UsesGingerCsr());
        REQUIRE(compacted.BufferedRowCount() == 0);
        // A soft deletion removes the label from results but keeps its physical row.
        REQUIRE(compacted.CsrRowCount() == count + 1);
        const auto actual = check(target);
        for (int64_t i = 0; i < k; ++i) {
            CHECK(actual->GetIds()[i] == expected->GetIds()[i]);
            CHECK(actual->GetDistances()[i] == expected->GetDistances()[i]);
        }
    }

    // Reusing a deleted label must keep the old physical node hidden even after
    // a second snapshot. The restored instance uses the opposite flush policy.
    added->Ids(&removed);
    const auto reused = restored->Add(added);
    REQUIRE(reused.has_value());
    REQUIRE(reused.value().empty());
    REQUIRE(restored->CheckIdExist(removed));
    REQUIRE(restored->GetNumElements() == count + 1);
    check_export(restored, true);
    const auto saved_again = restored->Serialize();
    REQUIRE(saved_again.has_value());
    auto again = vsag::test::make_stored_fused_index(parameter, common);
    REQUIRE(again->Deserialize(saved_again.value()).has_value());
    REQUIRE(again->CheckIdExist(removed));
    REQUIRE(again->GetNumElements() == count + 1);
    REQUIRE(again->SetImmutable().has_value());
    check_export(again, true);
    const auto no_lock =
        R"({"hgraph":{"ef_search":128,"search_no_lock":true,"rabitq_rerank_candidates":32}})";
    const auto final_result = again->KnnSearch(added, k, no_lock);
    REQUIRE(final_result.has_value());
    REQUIRE(final_result.value()->GetDim() == k);
    const auto* hits = final_result.value()->GetIds();
    CHECK(std::count(hits, hits + k, removed) == 1);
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
    for (int64_t i = 0; i < 5; ++i) {
        REQUIRE(res2.value()->GetIds()[i] == res.value()->GetIds()[i]);
        REQUIRE(res2.value()->GetDistances()[i] == res.value()->GetDistances()[i]);
    }
}

TEST_CASE("HGraph defers point locks only for restored Ginger CSR snapshots",
          "[ut][pipnn][hgraph][ginger_csr][deferred_locks]") {
    constexpr int64_t dim = 128;
    constexpr int64_t count = 96;
    constexpr auto block_bytes = vsag::PointsMutex::kMutexesPerBlock * sizeof(std::shared_mutex);
    const bool csr = GENERATE(false, true);
    auto parameter = MakeFusedCngParam();
    if (csr) {
        parameter["rabitq_fused_graph_storage"].SetString("ginger_csr");
    }
    const auto common = MakePiPNNCommonParam(dim);
    auto index = vsag::test::make_stored_fused_index(parameter, common);
    std::mt19937 rng(752);
    std::uniform_real_distribution<float> sample(-1.0F, 1.0F);
    std::vector<float> vectors(count * dim);
    std::generate(vectors.begin(), vectors.end(), [&]() { return sample(rng); });
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = 1000 + 3 * i;
    }
    REQUIRE(index->Build(MakeDataset(vectors, labels, dim, count)).has_value());
    REQUIRE(index->GetMemoryUsageDetail().at("neighbors_mutex") >= block_bytes);
    const auto snapshot = index->Serialize();
    REQUIRE(snapshot.has_value());
    auto restored = vsag::test::make_stored_fused_index(parameter, common);
    REQUIRE(restored->Deserialize(snapshot.value()).has_value());
    auto graph = std::static_pointer_cast<vsag::HGraph>(restored->GetInnerIndex());
    const auto cold = graph->GetMemoryUsage();
    const auto locks = graph->GetNeighborsMutexArray();
    REQUIRE((locks->GetMemoryUsage() < block_bytes) == csr);
    locks->SharedLock(0);
    locks->SharedUnlock(0);
    CHECK(graph->GetMemoryUsage() == cold + (csr ? block_bytes : 0));
    auto frozen = vsag::test::make_stored_fused_index(parameter, common);
    REQUIRE(frozen->Deserialize(snapshot.value()).has_value());
    const auto mutable_bytes = frozen->GetMemoryUsage();
    const auto lock_bytes = frozen->GetMemoryUsageDetail().at("neighbors_mutex");
    REQUIRE(frozen->SetImmutable().has_value());
    CHECK(frozen->GetMemoryUsageDetail().at("neighbors_mutex") == 0);
    CHECK(frozen->GetMemoryUsage() == mutable_bytes - lock_bytes);

    for (const auto& target : {restored, frozen}) {
        const auto inner = std::static_pointer_cast<vsag::HGraph>(target->GetInnerIndex());
        const auto before = target->GetMemoryUsage();
        const auto pool = target->GetMemoryUsageDetail().at("pool");
        vsag::HGraphFusedInputTestAccess::GrowVisitedPool(*inner);
        const auto grown = target->GetMemoryUsageDetail().at("pool");
        REQUIRE(grown > pool);
        CHECK(target->GetMemoryUsage() == before + (grown - pool));
        vsag::HGraphFusedInputTestAccess::GrowVisitedPool(*inner);
        CHECK(target->GetMemoryUsage() == before + (grown - pool));
    }
}

TEST_CASE("Fused snapshots require their footer before loading any rows",
          "[ut][hgraph][ginger_csr][footer]") {
    constexpr int64_t dim = 128;
    constexpr int64_t count = 96;
    auto parameter = MakeFusedCngParam();
    parameter["rabitq_fused_graph_storage"].SetString("ginger_csr");
    const auto common = MakePiPNNCommonParam(dim);
    auto index = vsag::test::make_stored_fused_index(parameter, common);
    std::mt19937 rng(576);
    std::uniform_real_distribution<float> sample(-1.0F, 1.0F);
    std::vector<float> vectors(count * dim);
    std::generate(vectors.begin(), vectors.end(), [&]() { return sample(rng); });
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = 2000 + i;
    }
    REQUIRE(index->Build(MakeDataset(vectors, labels, dim, count)).has_value());
    std::stringstream snapshot;
    REQUIRE(index->Serialize(snapshot).has_value());
    auto bytes = snapshot.str();
    REQUIRE_FALSE(bytes.empty());
    bytes.pop_back();
    std::istringstream incomplete(bytes);
    auto restored = vsag::test::make_stored_fused_index(parameter, common);
    const auto result = restored->Deserialize(incomplete);
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().type == vsag::ErrorType::INVALID_BINARY);
    CHECK(restored->GetNumElements() == 0);
    snapshot.seekg(0);
    REQUIRE(restored->Deserialize(snapshot).has_value());
    CHECK(restored->GetNumElements() == count);
}

TEST_CASE("Fused CSR preserves edges, labels and all three codes across physical reordering",
          "[ut][hgraph][ginger_csr][csr_order]") {
    using Access = vsag::HGraphFusedInputTestAccess;
    constexpr int64_t dim = 128;
    constexpr int64_t n = 600;
    const bool dense = GENERATE(true, false);
    auto param = MakeFusedCngParam();
    param["rabitq_bits_per_dim_base"].SetInt(4);
    param["rabitq_bits_per_dim_precise"].SetInt(4);
    param["rabitq_fused_graph_storage"].SetString("ginger_csr");
    param["rabitq_fused_pca_type"].SetString("ginger");
    param["rabitq_fused_pca_dim"].SetInt(48);
    const auto common = MakePiPNNCommonParam(dim);
    auto initial = vsag::test::make_stored_fused_index(param, common);
    std::mt19937 gen(43);
    std::uniform_real_distribution<float> sample(-1.0F, 1.0F);
    std::vector<float> rows(n * dim);
    std::generate(rows.begin(), rows.end(), [&]() { return sample(gen); });
    std::vector<int64_t> labels(n);
    for (int64_t i = 0; i < n; ++i) {
        labels[i] = dense ? i : (i % 2 == 0 ? -10000 - 7 * i : 12345 + 13 * i);
    }
    REQUIRE(initial->Build(MakeDataset(rows, labels, dim, n)).has_value());
    const auto old = std::static_pointer_cast<vsag::HGraph>(initial->GetInnerIndex());
    const auto& base = Access::FusedCell(*old);
    const auto snapshot = initial->Serialize();
    REQUIRE(snapshot.has_value());
    param["rabitq_fused_graph_reorder"].SetBool(true);
    auto target = vsag::test::make_stored_fused_index(param, common);
    REQUIRE(target->Deserialize(snapshot.value()).has_value());
    const auto graph = std::static_pointer_cast<vsag::HGraph>(target->GetInnerIndex());
    REQUIRE(Access::Reordered(*graph));
    auto frozen = target->SetImmutable();
    if (!frozen.has_value()) {
        FAIL(frozen.error().message);
    }
    REQUIRE(Access::Reordered(*graph));
    const auto& reordered = Access::FusedCell(*graph);
    std::vector<uint8_t> a(base.FusedSupplementCodeSize()), b(a.size());
    size_t moved = 0;
    for (auto label : labels) {
        const auto before = Access::Lookup(*old, label);
        const auto after = Access::Lookup(*graph, label);
        moved += before != after;
        auto expected = Access::NeighborLabels(*old, before);
        auto actual = Access::NeighborLabels(*graph, after);
        std::sort(expected.begin(), expected.end());
        std::sort(actual.begin(), actual.end());
        REQUIRE(expected == actual);
        CHECK(reordered.GetLabel(reordered.GetNodeRecord(after)) == label);
        CHECK(std::memcmp(base.GetNodeRecord(before),
                          reordered.GetNodeRecord(after),
                          base.PrimaryRecordSize()) == 0);
        CHECK(std::memcmp(base.PcaCode(before),
                          reordered.PcaCode(after),
                          vsag::GingerPcaCodec::CodeSize(48)) == 0);
        base.ReadSupplements(&before, 1, a.data());
        reordered.ReadSupplements(&after, 1, b.data());
        CHECK(a == b);
    }
    REQUIRE(moved > 0);
    const auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(rows.data())->Owner(false);
    const auto params = R"({"hgraph":{"ef_search":120,"rabitq_rerank_candidates":60}})";
    const auto found = target->KnnSearch(query, 10, params);
    REQUIRE(found.has_value());
    REQUIRE(found.value()->GetIds()[0] == labels.front());
    const auto filtered = target->KnnSearch(
        query, 10, params, [&](int64_t label) { return label == labels.front(); });
    REQUIRE(filtered.has_value());
    REQUIRE(filtered.value()->GetDim() == 10);
    for (int64_t i = 0; i < 10; ++i) {
        CHECK(filtered.value()->GetIds()[i] != labels.front());
    }
    auto packed = target->Serialize();
    REQUIRE(packed.has_value());
    auto again = vsag::test::make_stored_fused_index(param, common);
    REQUIRE(again->Deserialize(packed.value()).has_value());
    const auto reloaded = std::static_pointer_cast<vsag::HGraph>(again->GetInnerIndex());
    REQUIRE(Access::Reordered(*reloaded));
    const auto id = Access::Lookup(*reloaded, labels[1]);
    CHECK(id == Access::Lookup(*graph, labels[1]));
    const auto updated = again->UpdateVector(labels[1], query, true);
    REQUIRE(updated.has_value());
    REQUIRE(updated.value());
    const auto dist = again->CalcDistanceById(query, labels[1]);
    REQUIRE(dist.has_value());
    CHECK(dist.value() == again->CalcDistanceById(query, labels[0]).value());
    const auto renamed = again->UpdateId(labels[2], 777777);
    REQUIRE(renamed.has_value());
    REQUIRE(renamed.value());
    REQUIRE(again->CheckIdExist(777777));
    REQUIRE_FALSE(again->CheckIdExist(labels[2]));
    const auto removed = again->Remove({labels[3]});
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 1);
    auto added = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Ids(labels.data() + 3)
                     ->Float32Vectors(rows.data() + dim * 3)
                     ->Owner(false);
    const auto insert = again->Add(added);
    REQUIRE(insert.has_value());
    REQUIRE(insert.value().empty());
    REQUIRE(again->CheckIdExist(labels[3]));
    REQUIRE(Access::FusedCell(*reloaded).BufferedRowCount() > 0);
    REQUIRE(again->SetImmutable().has_value());
    REQUIRE(Access::FusedCell(*reloaded).BufferedRowCount() == 0);
    CHECK(id == Access::Lookup(*reloaded, labels[1]));
}

TEST_CASE("Fused CSR ordering accepts old snapshots with deleted rows and validates parameters",
          "[ut][hgraph][ginger_csr][csr_order]") {
    using Access = vsag::HGraphFusedInputTestAccess;
    constexpr int64_t dim = 128;
    constexpr int64_t n = 352;
    const auto common = MakePiPNNCommonParam(dim);
    auto param = MakeFusedCngParam();
    param["rabitq_bits_per_dim_base"].SetInt(4);
    param["rabitq_bits_per_dim_precise"].SetInt(4);
    param["rabitq_fused_pca_type"].SetString("ginger");
    param["rabitq_fused_pca_dim"].SetInt(48);
    param["rabitq_fused_graph_reorder"].SetBool(true);
    const auto map = [&]() { return vsag::test::parse_stored_fused_param(param, common); };
    REQUIRE_THROWS(map());
    param["rabitq_fused_graph_storage"].SetString("ginger_csr");
    param["rabitq_fused_graph_reorder"].SetString("enabled");
    REQUIRE_THROWS(map());
    param["rabitq_fused_graph_reorder"].SetBool(true);
    auto configured = map();
    REQUIRE(configured->fused_graph_reorder);
    auto parsed = std::make_shared<vsag::HGraphParameter>();
    parsed->FromJson(configured->ToJson());
    REQUIRE(parsed->fused_graph_reorder);
    param["rabitq_fused_graph_reorder"].SetBool(false);
    REQUIRE(configured->CheckCompatibility(map()));
    std::mt19937 gen(29);
    std::uniform_real_distribution<float> sample(-2.0F, 2.0F);
    std::vector<float> rows(n * dim);
    std::generate(rows.begin(), rows.end(), [&]() { return sample(gen); });
    std::vector<int64_t> labels(n);
    std::iota(labels.begin(), labels.end(), 0);
    const bool convert = GENERATE(false, true);
    param["rabitq_fused_graph_reorder"].SetBool(not convert);
    auto index = vsag::test::make_stored_fused_index(param, common);
    REQUIRE(index->Build(MakeDataset(rows, labels, dim, n)).has_value());
    REQUIRE(Access::Reordered(*std::static_pointer_cast<vsag::HGraph>(index->GetInnerIndex())) ==
            (not convert));
    const auto deleted = index->Remove({4, 11});
    REQUIRE(deleted.has_value());
    REQUIRE(deleted.value() == 2);
    auto added = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Ids(labels.data() + 4)
                     ->Float32Vectors(rows.data() + 4 * dim)
                     ->Owner(false);
    const auto replacement = index->Add(added);
    REQUIRE(replacement.has_value());
    REQUIRE(replacement.value().empty());
    auto snapshot = index->Serialize();
    REQUIRE(snapshot.has_value());
    param["rabitq_fused_graph_reorder"].SetBool(true);
    auto after = vsag::test::make_stored_fused_index(param, common);
    REQUIRE(after->Deserialize(snapshot.value()).has_value());
    const auto graph = std::static_pointer_cast<vsag::HGraph>(after->GetInnerIndex());
    REQUIRE(Access::Reordered(*graph));
    CHECK(after->GetNumElements() == n - 1);
    CHECK_FALSE(after->CheckIdExist(11));
    CHECK(after->CheckIdExist(4));
    REQUIRE(after->SetImmutable().has_value());
    const auto exported = after->ExportIDs();
    REQUIRE(exported.has_value());
    REQUIRE(exported.value()->GetNumElements() == n - 1);
    const auto* ids = exported.value()->GetIds();
    REQUIRE(ids != nullptr);
    CHECK(std::count(ids, ids + n - 1, 4) == 1);
    CHECK(std::count(ids, ids + n - 1, 11) == 0);
}
