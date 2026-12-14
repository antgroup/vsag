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

#include "rabitq_split_datacell.h"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <thread>
#include <tuple>

#include "allocator/memory_record_allocator.h"
#include "flatten_datacell_parameter.h"
#include "flatten_interface.h"
#include "hgraph_rabitq_fused_datacell.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/distance_provider_for_graph.h"
#include "impl/pipnn/pipnn_build_cache.h"
#include "impl/pipnn/pipnn_graph_builder.h"
#include "impl/searcher/mci_searcher.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index_common_param.h"
#include "io/buffer_io/buffer_io.h"
#include "io/buffer_io/buffer_io_parameter.h"
#include "io/memory_io/memory_io_parameter.h"
#include "io/mmap_io/mmap_io.h"
#include "io/mmap_io/mmap_io_parameter.h"
#include "io/reader_io/reader_io_parameter.h"
#include "quantization/quantizer_parameter.h"
#include "rabitq_split_datacell_factory.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "unittest.h"

namespace vsag {

TEST_CASE("Fused RaBitQ block offsets reach the end of a uint32 batch",
          "[ut][RaBitQSplitDataCell]") {
    constexpr auto limit = std::numeric_limits<InnerIdType>::max();
    constexpr auto block = detail::kFusedCodeBlockSize;
    constexpr auto last_aligned = limit - (limit % block);
    constexpr auto begin = last_aligned - block;
    for (const InnerIdType end : {begin, begin + 1U, last_aligned, last_aligned + 1U, limit}) {
        CAPTURE(end);
        auto pos = begin;
        uint32_t blocks = 0;
        while (pos < end) {
            const auto next = detail::FusedCodeBlockEnd(pos, end);
            REQUIRE(next > pos);
            REQUIRE(next <= end);
            CHECK(next - pos == std::min(block, end - pos));
            pos = next;
            REQUIRE(++blocks <= 2);
        }
        CHECK(pos == end);
    }
}

TEST_CASE("RaBitQ split interface queries with filter IP hints", "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr InnerIdType train_count = 64;
    constexpr InnerIdType query_count = 3;
    constexpr uint64_t dim = 64;
    constexpr uint32_t cluster_count = 16;

    auto param_json = JsonType::Parse(R"(
        {
            "codes_type": "rabitq_split",
            "io_params": {
                "type": "memory_io"
            },
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 8,
                "rabitq_bits_per_dim_filter": 2,
                "use_fht": true
            }
        }
    )");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto vectors = fixtures::generate_vectors(train_count, dim, false, 31);
    auto query = fixtures::generate_vectors(1, dim, false, 71);
    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->Train(vectors.data(), train_count);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    REQUIRE(split != nullptr);
    split->TrainFusedCodec(vectors.data(), train_count, cluster_count);

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 8;
    graph_param->init_max_capacity_ = query_count;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
    split->AttachFusedCodeStorage(graph.get());
    auto pairwise_interface = std::dynamic_pointer_cast<FlattenPairwiseDistanceInterface>(flatten);
    REQUIRE(pairwise_interface != nullptr);
    REQUIRE(pairwise_interface->FactoryPairwiseDistanceComputer() == nullptr);
    flatten->Resize(query_count);

    Vector<uint8_t> filter_code(split->OneBitCodeSize(), allocator.get());
    Vector<uint8_t> supplement_code(split->SupplementCodeSize(), allocator.get());
    std::array<InnerIdType, query_count> ids{};
    for (InnerIdType id = 0; id < query_count; ++id) {
        ids[id] = id;
        const auto* vector = vectors.data() + static_cast<uint64_t>(id) * dim;
        flatten->InsertVector(vector, id);
        uint32_t cluster_id = cluster_count;
        REQUIRE(
            split->EncodeFused(vector, filter_code.data(), supplement_code.data(), &cluster_id));
        graph->SetNodeCodes(
            id, static_cast<LabelType>(id), cluster_id, filter_code.data(), supplement_code.data());
    }

    auto computer = split->FactoryFusedComputer(query.data());
    REQUIRE(computer != nullptr);
    Vector<float> coarse_distances(query_count, 0.0F, allocator.get());
    Vector<float> lower_bounds(query_count, 0.0F, allocator.get());
    Vector<float> filter_inner_products(query_count, 0.0F, allocator.get());
    SearchStatistics filter_statistics;
    QueryContext filter_context;
    filter_context.stats = &filter_statistics;
    split->QueryWithDistanceLowerBoundAndFilterIP(coarse_distances.data(),
                                                  lower_bounds.data(),
                                                  filter_inner_products.data(),
                                                  computer,
                                                  ids.data(),
                                                  query_count,
                                                  &filter_context);
    for (InnerIdType i = 0; i < query_count; ++i) {
        REQUIRE(std::isfinite(coarse_distances[i]));
        REQUIRE(std::isfinite(lower_bounds[i]));
        REQUIRE(std::isfinite(filter_inner_products[i]));
    }
    REQUIRE(filter_statistics.rabitq_filter_count.load() == query_count);

    Vector<float> expected_distances(query_count, 0.0F, allocator.get());
    flatten->Query(expected_distances.data(), computer, ids.data(), query_count, nullptr);

    Vector<float> hinted_distances(query_count, 0.0F, allocator.get());
    SearchStatistics hint_statistics;
    QueryContext hint_context;
    hint_context.stats = &hint_statistics;
    split->QueryWithFilterIPHint(hinted_distances.data(),
                                 filter_inner_products.data(),
                                 computer,
                                 ids.data(),
                                 query_count,
                                 &hint_context);
    for (InnerIdType i = 0; i < query_count; ++i) {
        const float tolerance =
            2e-4F *
            std::max({1.0F, std::abs(expected_distances[i]), std::abs(hinted_distances[i])});
        REQUIRE(std::abs(expected_distances[i] - hinted_distances[i]) <= tolerance);
    }
    REQUIRE(hint_statistics.rabitq_full_count.load() == query_count);
    REQUIRE(hint_statistics.rabitq_reorder_hint_full_count.load() == query_count);

    filter_inner_products[1] = std::numeric_limits<float>::quiet_NaN();
    Vector<float> fallback_distances(query_count, 0.0F, allocator.get());
    SearchStatistics fallback_statistics;
    QueryContext fallback_context;
    fallback_context.stats = &fallback_statistics;
    split->QueryWithFilterIPHint(fallback_distances.data(),
                                 filter_inner_products.data(),
                                 computer,
                                 ids.data(),
                                 query_count,
                                 &fallback_context);
    for (InnerIdType i = 0; i < query_count; ++i) {
        const float tolerance =
            2e-4F *
            std::max({1.0F, std::abs(expected_distances[i]), std::abs(fallback_distances[i])});
        REQUIRE(std::abs(expected_distances[i] - fallback_distances[i]) <= tolerance);
    }
    REQUIRE(fallback_statistics.rabitq_full_count.load() == query_count);
    REQUIRE(fallback_statistics.rabitq_reorder_hint_full_count.load() == query_count - 1);
}

// Replay the unpruned reservoir through the original greedy rule. Use non-identity
// IDs to check both the tie breaker and the local-to-graph ID conversion.
static void
CheckFusedGraphPruning(const IndexCommonParam& common,
                       const GraphInterfacePtr& graph,
                       const FlattenInterfacePtr& flatten,
                       const float* vectors,
                       uint32_t count) {
    auto* allocator = common.allocator_.get();
    Vector<InnerIdType> ids(allocator);
    Vector<const float*> input(allocator);
    std::vector<std::string> sources;
    for (InnerIdType i = 0; i < count; ++i) {
        const auto id = count - i - 1;
        ids.push_back(id);
        input.push_back(vectors + id * common.dim_);
        sources.push_back(std::to_string(id));
    }
    PiPNNGraphBuilderParameter p;
    p.build_quantization_type = "rabitq";
    p.alpha = 1.2F;
    p.leaf_neighbor_count = 16;
    PiPNNGraphBuilder builder(p, common.dim_, common.metric_, allocator);
    builder.SetBuildCodes(*flatten);
    std::shared_ptr<PiPNNBuildCache> cache;
    builder.Build(graph, ids, input, &sources, nullptr, &cache);
    REQUIRE(cache != nullptr);
    Vector<InnerIdType> expected(allocator), actual(allocator);
    for (uint32_t i = 0; i < count; ++i) {
        const auto source = ids[i];
        CAPTURE(source);
        std::vector<std::tuple<uint16_t, uint32_t, InnerIdType>> ordered;
        for (auto j = cache->offsets[i]; j < cache->offsets[i + 1]; ++j) {
            const auto id = ids[cache->targets[j]];
            ordered.emplace_back(cache->distances[j], source < id ? id - source : source - id, id);
        }
        std::sort(ordered.begin(), ordered.end());
        expected.clear();
        for (const auto& entry : ordered) {
            const auto key = std::get<0>(entry);
            const auto id = std::get<2>(entry);
            const auto distance = generic::BF16ToFloat(key & 0x8000U ? key ^ 0x8000U : ~key);
            if (std::none_of(expected.begin(), expected.end(), [&](InnerIdType neighbor) {
                    return p.alpha * flatten->ComputePairVectors(neighbor, id) < distance;
                })) {
                expected.push_back(id);
                if (expected.size() == graph->MaximumDegree()) {
                    break;
                }
            }
        }
        graph->GetNeighbors(source, actual);
        REQUIRE_FALSE(expected.empty());
        REQUIRE(actual == expected);
    }
}

TEST_CASE("PiPNN fused scalar distances and deferred split match E-means records",
          "[ut][RaBitQSplitDataCell][pipnn_rabitq]") {
    const auto metric = GENERATE(
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE);
    const int bits = GENERATE(1, 2, 3, 4);
    const uint64_t dim = GENERATE(64, 96);
    CAPTURE(metric, bits, dim);
    constexpr InnerIdType count = 64;
    auto json = JsonType::Parse(R"({
        "codes_type":"rabitq_split", "io_params":{"type":"memory_io"},
        "quantization_params":{"type":"rabitq", "rabitq_version":"split",
            "rabitq_bits_per_dim_query":32, "rabitq_bits_per_dim_base":8,
            "rabitq_bits_per_dim_filter":3, "fast_encode_rabitq":true, "use_fht":true}
    })");
    json["quantization_params"]["rabitq_bits_per_dim_filter"].SetInt(bits);
    json["quantization_params"]["use_fht"].SetBool(dim == 64);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = dim;
    common.metric_ = metric;
    auto vectors = fixtures::generate_vectors(count, dim, false, 31);
    if (metric == MetricType::METRIC_TYPE_L2SQR) {
        // Duplicate a large vector to expose cancellation between residual norms and dot products.
        for (auto& value : vectors) {
            value *= 16384.F;
        }
        std::copy_n(vectors.data(), dim, vectors.data() + (count - 1) * dim);
    }
    auto flatten = FlattenInterface::MakeInstance(param, common);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    auto build = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(flatten);
    auto rows = std::dynamic_pointer_cast<RaBitQBuildRows>(flatten);
    auto gp = std::make_shared<GraphDataCellParameter>();
    gp->io_parameter_ = std::make_shared<MemoryIOParameter>();
    gp->max_degree_ = 8;
    gp->init_max_capacity_ = count;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        gp, split->OneBitCodeSize(), split->SupplementCodeSize(), common);
    REQUIRE(rows->SupportsRaBitQBuildRows(dim));
    split->AttachFusedCodeStorage(graph.get());
    if (metric == MetricType::METRIC_TYPE_COSINE) {
        REQUIRE_FALSE(rows->SupportsRaBitQBuildRows(dim));
        REQUIRE_THROWS_AS(PiPNNGraphBuilderParameter::ValidateBuildCodes(*flatten, dim),
                          VsagException);
        REQUIRE_FALSE(build->BeginOptimizedBuild({nullptr, 1, true}));
        REQUIRE_FALSE(build->IsOptimizedBuildActive());
        try {
            flatten->ComputePairVectors(0, 1);
            FAIL("fused cosine must be rejected before accessing either row");
        } catch (const VsagException& error) {
            REQUIRE(error.error_.type == ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }
        return;
    }
    REQUIRE(build->BeginOptimizedBuild({nullptr, 1, true}));
    flatten->Train(vectors.data(), count);
    split->TrainFusedCodec(vectors.data(), count, K_FUSED_CLUSTER_COUNT, true);
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count);
    std::vector<float> distances(count * count);
    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::array<uint32_t, count> clusters{};
    for (InnerIdType i = 0; i < count; ++i) {
        const auto row = rows->GetRaBitQBuildRow(i);
        REQUIRE(row.fused != nullptr);
        clusters[i] = row.fused->cluster;
        flatten->QueryById(distances.data() + i * count, i, ids.data(), count);
    }
    if (metric == MetricType::METRIC_TYPE_L2SQR) {
        for (InnerIdType i = 0; i < count; ++i) {
            REQUIRE(distances[i * count + i] == 0.F);
        }
        REQUIRE(distances[count - 1] == 0.F);
    }
    CheckFusedGraphPruning(common, graph, flatten, vectors.data(), count);
    build->FinalizeOptimizedBuild();
    REQUIRE_FALSE(build->IsOptimizedBuildActive());
    REQUIRE_THROWS(rows->GetRaBitQBuildRow(0));
    std::vector<float> decoded(count * dim);
    std::vector<uint8_t> filter(split->OneBitCodeSize()), supplement(split->SupplementCodeSize());
    RaBitQEncodeWorkspace workspace(common.allocator_.get());
    bool same = false;
    bool cross = false;
    for (InnerIdType i = 0; i < count; ++i) {
        CAPTURE(i);
        uint32_t cluster = 0;
        REQUIRE(split->EncodeFused(
            vectors.data() + i * dim, filter.data(), supplement.data(), &cluster, &workspace));
        RaBitQFusedCodeView view;
        REQUIRE(graph->GetFusedCodeView(i, view));
        REQUIRE(view.cluster_id == cluster);
        REQUIRE(clusters[i] == cluster);
        REQUIRE(std::memcmp(filter.data(), view.one_bit_code, filter.size()) == 0);
        REQUIRE(std::memcmp(supplement.data(), view.supplement_code, supplement.size()) == 0);
        REQUIRE(split->EncodeFused(
            vectors.data() + i * dim, filter.data(), supplement.data(), &cluster));
        REQUIRE(cluster == view.cluster_id);
        REQUIRE(std::memcmp(filter.data(), view.one_bit_code, filter.size()) == 0);
        REQUIRE(std::memcmp(supplement.data(), view.supplement_code, supplement.size()) == 0);
        REQUIRE(split->DecodeFusedById(i, decoded.data() + i * dim, false));
        for (InnerIdType j = 0; j <= i; ++j) {
            CAPTURE(j, cluster, clusters[j]);
            same |= i != j && cluster == clusters[j];
            cross |= cluster != clusters[j];
            double expected = metric == MetricType::METRIC_TYPE_IP ? 1.0 : 0.0;
            for (uint64_t d = 0; d < dim; ++d) {
                const double x = decoded[i * dim + d], y = decoded[j * dim + d];
                expected += metric == MetricType::METRIC_TYPE_IP ? -x * y : (x - y) * (x - y);
            }
            const double tol = 2e-4 * std::max(1.0, std::abs(expected));
            REQUIRE(std::abs(distances[i * count + j] - expected) <= tol);
            REQUIRE(std::abs(distances[j * count + i] - expected) <= tol);
        }
    }
    REQUIRE(same);
    REQUIRE(cross);
}

TEST_CASE("RaBitQ fused pair distances match reconstructed vectors",
          "[ut][RaBitQSplitDataCell][FusedPairDistance]") {
    const auto metric = GENERATE(MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP);
    const auto use_fht = GENERATE(true, false);
    // 64/960 exercise code-domain kernels; 96 also checks the reconstruction fallback.
    const uint64_t dim = GENERATE(64, 96, 960);
    CAPTURE(metric, use_fht, dim);
    constexpr InnerIdType count = 64;
    constexpr uint32_t cluster_count = 16;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto param_json = JsonType::Parse(R"(
        {
            "codes_type": "rabitq_split",
            "io_params": {"type": "memory_io"},
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 8,
                "rabitq_bits_per_dim_filter": 1,
                "use_fht": true
            }
        }
    )");
    param_json["quantization_params"]["use_fht"].SetBool(use_fht);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = metric;
    auto vectors = fixtures::generate_vectors(count, dim, false, 31);
    auto other_vectors = fixtures::generate_vectors(count, dim, false, 71);
    for (uint64_t i = 0; i < other_vectors.size(); ++i) {
        other_vectors[i] += 0.25F;
    }
    std::vector<std::shared_ptr<HGraphRaBitQFusedDataCell>> storage;
    auto check_pairs = [&](const FlattenInterfacePtr& flatten, const float* data) {
        auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
        REQUIRE(split != nullptr);
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 8;
        graph_param->init_max_capacity_ = count;
        auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
            graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
        storage.push_back(graph);
        split->AttachFusedCodeStorage(graph.get());
        flatten->Resize(count);
        Vector<uint8_t> filter_code(split->OneBitCodeSize(), allocator.get());
        Vector<uint8_t> supplement_code(split->SupplementCodeSize(), allocator.get());
        Vector<float> decoded(count * dim, 0.0F, allocator.get());
        std::array<uint32_t, count> clusters{};
        for (InnerIdType id = 0; id < count; ++id) {
            const auto* vector = data + static_cast<uint64_t>(id) * dim;
            flatten->InsertVector(vector, id);
            REQUIRE(split->EncodeFused(
                vector, filter_code.data(), supplement_code.data(), &clusters[id]));
            graph->SetNodeCodes(id, id, clusters[id], filter_code.data(), supplement_code.data());
            REQUIRE(split->DecodeFusedById(id, decoded.data() + static_cast<uint64_t>(id) * dim));
        }
        std::array<InnerIdType, count> pair_ids;
        for (InnerIdType id = 0; id < count; ++id) {
            pair_ids[id] = id;
        }
        uint64_t same_cluster_pairs = 0;
        uint64_t cross_cluster_pairs = 0;
        for (InnerIdType i = 0; i < count; ++i) {
            std::array<float, count> pair_distances;
            flatten->QueryById(pair_distances.data(), i, pair_ids.data(), count);
            for (InnerIdType j = i; j < count; ++j) {
                CAPTURE(i, j, clusters[i], clusters[j]);
                double expected = metric == MetricType::METRIC_TYPE_IP ? 1.0 : 0.0;
                for (uint64_t d = 0; d < dim; ++d) {
                    const double x = decoded[static_cast<uint64_t>(i) * dim + d];
                    const double y = decoded[static_cast<uint64_t>(j) * dim + d];
                    expected += metric == MetricType::METRIC_TYPE_IP ? -x * y : (x - y) * (x - y);
                }
                const double tolerance = 2e-4 * std::max(1.0, std::abs(expected));
                REQUIRE(std::abs(pair_distances[j] - expected) <= tolerance);
                REQUIRE(std::abs(flatten->ComputePairVectors(i, j) - expected) <= tolerance);
                REQUIRE(std::abs(flatten->ComputePairVectors(j, i) - expected) <= tolerance);
                if (i != j) {
                    same_cluster_pairs += clusters[i] == clusters[j];
                    cross_cluster_pairs += clusters[i] != clusters[j];
                }
            }
        }
        REQUIRE(same_cluster_pairs > 0);
        REQUIRE(cross_cluster_pairs > 0);
    };

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->Train(vectors.data(), count);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    REQUIRE(split != nullptr);
    split->TrainFusedCodec(vectors.data(), count, cluster_count);
    check_pairs(flatten, vectors.data());
    const auto codec = split->ExportFusedCodec();

    // Restore over a different codec, so a stale derived centroid cache cannot pass.
    auto restored = FlattenInterface::MakeInstance(param, common_param);
    flatten->ExportModel(restored);
    auto restored_split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(restored);
    REQUIRE(restored_split != nullptr);
    restored_split->TrainFusedCodec(other_vectors.data(), count, cluster_count);
    REQUIRE(restored_split->ExportFusedCodec() != codec);
    restored_split->ImportFusedCodec(codec);
    REQUIRE(restored_split->ExportFusedCodec() == codec);
    check_pairs(restored, vectors.data());

    // Retraining must refresh the same cache too.
    split->TrainFusedCodec(other_vectors.data(), count, cluster_count);
    check_pairs(flatten, other_vectors.data());
}

TEST_CASE("Fused full batches and deferred traversal preparation match scalar scoring",
          "[ut][RaBitQSplitDataCell][fused_full_batch]") {
    const auto metric = GENERATE(MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP);
    const uint64_t dim = GENERATE(65, 128, 960);
    CAPTURE(metric, dim);
    constexpr InnerIdType count = 96;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto json = JsonType::Parse(R"({"codes_type":"rabitq_split",
        "io_params":{"type":"memory_io"},"quantization_params":{"type":"rabitq",
        "rabitq_version":"split","rabitq_bits_per_dim_query":32,
        "rabitq_bits_per_dim_base":8,"rabitq_bits_per_dim_filter":3,"use_fht":true}})");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = static_cast<int64_t>(dim);
    common.metric_ = metric;
    auto vectors = fixtures::generate_vectors(count, dim, false, 91);
    auto flatten = FlattenInterface::MakeInstance(param, common);
    flatten->Train(vectors.data(), count);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    REQUIRE(split != nullptr);
    split->TrainFusedCodec(vectors.data(), count, 16);
    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 8;
    graph_param->init_max_capacity_ = count;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common);
    split->AttachFusedCodeStorage(graph.get());
    flatten->Resize(count);
    Vector<uint8_t> filter(split->OneBitCodeSize(), allocator.get());
    Vector<uint8_t> supplement(split->SupplementCodeSize(), allocator.get());
    std::array<RaBitQFusedCodeView, count> views;
    std::array<InnerIdType, count> ids;
    for (InnerIdType id = 0; id < count; ++id) {
        flatten->InsertVector(vectors.data() + static_cast<uint64_t>(id) * dim, id);
        uint32_t cluster = 0;
        REQUIRE(split->EncodeFused(vectors.data() + static_cast<uint64_t>(id) * dim,
                                   filter.data(),
                                   supplement.data(),
                                   &cluster));
        graph->SetNodeCodes(id, id, cluster, filter.data(), supplement.data());
        REQUIRE(graph->GetFusedCodeView(id, views[id]));
        ids[id] = id;
    }
    const auto reference_computer = split->FactoryFusedComputer(vectors.data());
    std::array<float, count> expected;
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(split->ComputeFusedFull(reference_computer,
                                        views[id].cluster_id,
                                        views[id].one_bit_code,
                                        views[id].supplement_code,
                                        expected.data() + id,
                                        nullptr));
    }
    const auto check = [&](const ComputerInterfacePtr& computer) {
        for (const InnerIdType n : {0, 1, 2, 3, 4, 5, 7, 16, 32, 63, 64, 65, 96}) {
            std::array<float, count> actual{};
            SearchStatistics stats;
            QueryContext ctx;
            ctx.stats = &stats;
            flatten->Query(actual.data(), computer, ids.data(), n, &ctx);
            CHECK(stats.rabitq_full_count.load() == n);
            for (InnerIdType id = 0; id < n; ++id) {
                CHECK(std::abs(actual[id] - expected[id]) <=
                      2e-4F * std::max(1.0F, std::abs(expected[id])));
            }
        }
    };
    // Refine must prepare its own computer even when the coarse hints came from another one.
    std::array<float, count> coarse;
    std::array<float, count> bounds;
    std::array<float, count> hints;
    std::array<float, count> refined;
    split->QueryFusedMCICoarse(
        coarse.data(), bounds.data(), hints.data(), reference_computer, ids.data(), count, nullptr);
    auto refine_only = flatten->FactoryComputer(vectors.data());
    split->QueryFusedMCIRefine(
        refined.data(), hints.data(), refine_only, ids.data(), count, nullptr);
    for (InnerIdType id = 0; id < count; ++id) {
        CHECK(std::abs(refined[id] - expected[id]) <=
              2e-4F * std::max(1.0F, std::abs(expected[id])));
    }
    const auto computer = flatten->FactoryComputer(vectors.data());
    check(computer);
    RaBitQFusedTraversalQuery traversal;
    RaBitQFusedTraversalQuery reference;
    REQUIRE(split->GetFusedTraversalQuery(computer, &traversal));
    REQUIRE(split->GetFusedTraversalQuery(reference_computer, &reference));
    CHECK(traversal.query_sum == reference.query_sum);
    for (uint32_t i = 0; i < traversal.cluster_count; ++i) {
        CHECK(std::abs(traversal.cluster_g_add[i] - reference.cluster_g_add[i]) <=
              2e-4F * std::max(1.0F, std::abs(reference.cluster_g_add[i])));
        CHECK(std::abs(traversal.cluster_g_error[i] - reference.cluster_g_error[i]) <=
              2e-4F * std::max(1.0F, std::abs(reference.cluster_g_error[i])));
    }
    check(computer);

    const auto partial = flatten->FactoryComputer(vectors.data());
    float first_distance = 0.0F;
    flatten->Query(&first_distance, partial, ids.data(), 1, nullptr);
    RaBitQFusedTraversalQuery late;
    REQUIRE(split->GetFusedTraversalQuery(partial, &late));
    for (uint32_t i = 0; i < late.cluster_count; ++i) {
        CHECK(std::abs(late.cluster_g_add[i] - reference.cluster_g_add[i]) <=
              2e-4F * std::max(1.0F, std::abs(reference.cluster_g_add[i])));
    }
    check(partial);

    // BasicSearcher workers may share a computer. Full scoring must not race with the
    // one-time creation of traversal-only fields on that same computer.
    const auto shared = flatten->FactoryComputer(vectors.data());
    std::array<bool, 4> ok{};
    std::vector<std::thread> workers;
    workers.reserve(4);
    for (uint32_t i = 0; i < 4; ++i) {
        workers.emplace_back([&, i]() {
            bool valid = true;
            for (uint32_t repeat = 0; repeat < 16; ++repeat) {
                if (i % 2 == 0) {
                    std::array<float, count> actual{};
                    flatten->Query(actual.data(), shared, ids.data(), count, nullptr);
                    for (InnerIdType id = 0; id < count; ++id) {
                        valid = valid and std::isfinite(actual[id]) and
                                std::abs(actual[id] - expected[id]) <=
                                    2e-4F * std::max(1.0F, std::abs(expected[id]));
                    }
                } else {
                    RaBitQFusedTraversalQuery prepared;
                    valid = valid and split->GetFusedTraversalQuery(shared, &prepared) and
                            prepared.query_sum == reference.query_sum;
                }
            }
            ok[i] = valid;
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    for (const bool valid : ok) {
        CHECK(valid);
    }
}

}  // namespace vsag

namespace vsag {

template <MetricType metric>
class FusedMCIStageTestCell : public RaBitQSplitDataCell<metric, MemoryIO> {
public:
    using RaBitQSplitDataCell<metric, MemoryIO>::RaBitQSplitDataCell;
    // Run the staged MCI algorithm with generic kernels on ARM test hosts too.
    [[nodiscard]] bool
    SupportsFusedMCIRefinement() const override {
        return true;
    }
};

TEST_CASE("MCI fused refinement preserves full-code results and rebuilds legacy bounds",
          "[ut][RaBitQSplitDataCell][MCISearcher][mci_fused_refinement]") {
    const auto metric = GENERATE(MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP);
    const uint64_t dim = GENERATE(65, 128, 960);
    CAPTURE(metric, dim);
    constexpr InnerIdType count = 96;
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto json = JsonType::Parse(R"({"codes_type":"rabitq_split",
        "io_params":{"type":"memory_io"},"quantization_params":{"type":"rabitq",
        "rabitq_version":"split","rabitq_bits_per_dim_query":32,
        "rabitq_bits_per_dim_base":8,"rabitq_bits_per_dim_filter":3,"use_fht":true}})");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = static_cast<int64_t>(dim);
    common.metric_ = metric;
    auto vectors = fixtures::generate_vectors(count, dim, false, 91);
    FlattenInterfacePtr flatten;
    if (metric == MetricType::METRIC_TYPE_L2SQR) {
        flatten = std::make_shared<FusedMCIStageTestCell<MetricType::METRIC_TYPE_L2SQR>>(
            param->quantizer_parameter, param->io_parameter, common);
    } else {
        flatten = std::make_shared<FusedMCIStageTestCell<MetricType::METRIC_TYPE_IP>>(
            param->quantizer_parameter, param->io_parameter, common);
    }
    flatten->Train(vectors.data(), count);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    REQUIRE(split != nullptr);
    split->TrainFusedCodec(vectors.data(), count, 16);
    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 8;
    graph_param->init_max_capacity_ = count;
    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common);
    split->AttachFusedCodeStorage(graph.get());
    flatten->Resize(count);
    Vector<uint8_t> filter(split->OneBitCodeSize(), allocator.get());
    Vector<uint8_t> supplement(split->SupplementCodeSize(), allocator.get());
    std::array<RaBitQFusedCodeView, count> views;
    std::array<InnerIdType, count> ids;
    for (InnerIdType id = 0; id < count; ++id) {
        flatten->InsertVector(vectors.data() + static_cast<uint64_t>(id) * dim, id);
        uint32_t cluster = 0;
        REQUIRE(split->EncodeFused(vectors.data() + static_cast<uint64_t>(id) * dim,
                                   filter.data(),
                                   supplement.data(),
                                   &cluster));
        graph->SetNodeCodes(id, id, cluster, filter.data(), supplement.data());
        REQUIRE(graph->GetFusedCodeView(id, views[id]));
        ids[id] = id;
    }

    auto cliques = std::make_shared<CliqueDataCell>(allocator.get());
    Vector<InnerIdType> offsets({0, count}, allocator.get());
    Vector<InnerIdType> members(allocator.get());
    Vector<InnerIdType> inverse_offsets(allocator.get());
    Vector<InnerIdType> inverse(allocator.get());
    for (InnerIdType id = 0; id < count; ++id) {
        members.push_back(id);
        inverse_offsets.push_back(id);
        inverse.push_back(0);
    }
    inverse_offsets.push_back(count);
    cliques->Assign(std::move(offsets),
                    std::move(members),
                    std::move(inverse_offsets),
                    std::move(inverse),
                    count);
    cliques->MarkAvailable(count);
    MCISearcher searcher(common);
    Vector<InnerIdType> seeds(allocator.get());
    for (InnerIdType id = 0; id < count; ++id) {
        seeds.push_back(id);
    }
    std::array<uint8_t, count> bitmap;
    bitmap.fill(1);
    const auto queries = fixtures::generate_vectors(8, dim, false, 635);
    {
        // Exercise a lookahead crossing Batch4 and 64-record boundaries with a tightly
        // sized ID buffer. The output guards also cover the empty and partial batches.
        auto computer = flatten->FactoryComputer(queries.data());
        std::array<float, count> reference_coarse;
        std::array<float, count> reference_bounds;
        std::array<float, count> reference_ips;
        split->QueryFusedMCICoarse(reference_coarse.data(),
                                   reference_bounds.data(),
                                   reference_ips.data(),
                                   computer,
                                   ids.data(),
                                   count,
                                   nullptr);
        for (float stride : {0.0F, 1.0F, 16.0F}) {
            UnorderedMap<std::string, float> runtime(allocator.get());
            runtime[PREFETCH_STRIDE_CODE] = stride;
            REQUIRE(flatten->SetRuntimeParameters(runtime));
            for (InnerIdType batch_count :
                 {0U, 1U, 2U, 3U, 4U, 5U, 7U, 8U, 9U, 63U, 64U, 65U, 95U, 96U}) {
                CAPTURE(stride, batch_count);
                Vector<InnerIdType> batch_ids(allocator.get());
                for (InnerIdType i = 0; i < batch_count; ++i) {
                    batch_ids.push_back((i * 37) % count);
                }
                batch_ids.shrink_to_fit();
                constexpr float guard = 123456.0F;
                std::array<float, count + 1> coarse;
                std::array<float, count + 1> bounds;
                std::array<float, count + 1> ips;
                coarse.fill(guard);
                bounds.fill(guard);
                ips.fill(guard);
                split->QueryFusedMCICoarse(coarse.data(),
                                           bounds.data(),
                                           ips.data(),
                                           computer,
                                           batch_ids.data(),
                                           batch_count,
                                           nullptr);
                for (InnerIdType i = 0; i < batch_count; ++i) {
                    const auto id = batch_ids[i];
                    CHECK(coarse[i] == Catch::Approx(reference_coarse[id]).margin(2e-5F));
                    CHECK(bounds[i] == Catch::Approx(reference_bounds[id]).margin(2e-5F));
                    CHECK(ips[i] == Catch::Approx(reference_ips[id]).margin(2e-5F));
                }
                CHECK(coarse[batch_count] == guard);
                CHECK(bounds[batch_count] == guard);
                CHECK(ips[batch_count] == guard);
            }
        }
    }
    class SeedPredicate final : public Filter {
    public:
        bool reject{false};
        mutable std::array<uint32_t, count> checks{};
        bool
        CheckValid(int64_t id) const override {
            ++checks[id];
            return not reject or id % 7 != 0;
        }
    };
    const auto check = [&]() {
        for (int predicate : {0, 1, 2}) {
            for (bool complete : {true, false}) {
                for (uint64_t topk : {1, 3, 4, 5, 10, 95, 96}) {
                    for (uint64_t ef : {10, 100}) {
                        MCISearcherParam params;
                        params.revalidate_predicate = predicate != 0;
                        params.valid_bitmap = bitmap.data();
                        params.valid_bitmap_size = count;
                        params.seed_inner_ids = &seeds;
                        params.seed_count = complete ? count : 1;
                        params.enumerated_valid_count = complete ? count : 0;
                        for (uint64_t q = 0; q < 8; ++q) {
                            CAPTURE(metric, dim, complete, topk, ef, q, predicate);
                            InnerSearchParam search;
                            search.topk = static_cast<int64_t>(std::max(topk, ef));
                            params.fused_refinement_topk = static_cast<int64_t>(topk);
                            search.ef = ef;
                            if (q == 0) {
                                // No seed can fill the result heap. Bound checks must retain
                                // every tail candidate until a finite full-score cutoff exists.
                                search.distance_threshold = -std::numeric_limits<float>::max();
                            }
                            auto filter = std::make_shared<SeedPredicate>();
                            filter->reject = predicate == 2;
                            if (predicate != 0) {
                                search.is_inner_id_allowed = filter;
                            }
                            params.fused_refinement = nullptr;
                            auto baseline = searcher.Search(cliques,
                                                            flatten,
                                                            queries.data() + q * dim,
                                                            search,
                                                            params,
                                                            nullptr);
                            while (baseline->Size() > topk) {
                                baseline->Pop();
                            }
                            const auto baseline_checks = filter->checks;
                            filter->checks.fill(0);
                            params.fused_refinement = split.get();
                            SearchStatistics stats;
                            QueryContext ctx;
                            ctx.stats = &stats;
                            auto actual = searcher.Search(
                                cliques, flatten, queries.data() + q * dim, search, params, &ctx);
                            CHECK(filter->checks == baseline_checks);
                            for (const auto checks : filter->checks) {
                                CHECK(checks <= 1);
                            }
                            while (actual->Size() > topk) {
                                actual->Pop();
                            }
                            REQUIRE(actual->Size() == baseline->Size());
                            // The heaps compare only distances, so equal scores can pop in
                            // different ID orders after coarse-score seeding.
                            std::array<float, count> baseline_distances{};
                            std::array<bool, count> remaining_baseline_ids{};
                            while (not baseline->Empty()) {
                                const auto [distance, id] = baseline->Top();
                                CAPTURE(id);
                                REQUIRE(id < count);
                                REQUIRE_FALSE(remaining_baseline_ids[id]);
                                baseline_distances[id] = distance;
                                remaining_baseline_ids[id] = true;
                                baseline->Pop();
                            }
                            while (not actual->Empty()) {
                                const auto [distance, id] = actual->Top();
                                CAPTURE(id);
                                REQUIRE(id < count);
                                REQUIRE(remaining_baseline_ids[id]);
                                remaining_baseline_ids[id] = false;
                                const auto expected_distance = baseline_distances[id];
                                CHECK(std::abs(distance - expected_distance) <=
                                      2e-4F * std::max(1.0F, std::abs(expected_distance)));
                                actual->Pop();
                            }
                            if (topk >= count) {
                                CHECK(stats.rabitq_filter_count.load() == 0);
                            }
                            if (complete and predicate != 2 and topk < count and
                                split->SupportsFusedMCIRefinement()) {
                                CHECK(stats.rabitq_filter_count.load() == count);
                                CHECK(stats.rabitq_reorder_hint_full_count.load() > 0);
                                CHECK(stats.dist_cmp.load() == stats.rabitq_full_count.load());
                            }
                        }
                    }
                }
            }
        }
    };
    check();
    // Old affine records contain native metadata in these unused words, not MCI projections.
    // Import must regenerate it before MCI can prune using the restored codec.
    auto codec = split->ExportFusedCodec();
    uint32_t codec_version = 0;
    std::memcpy(&codec_version, codec.data(), sizeof(codec_version));
    REQUIRE(codec_version == 2);
    // A current payload must not rewrite already valid record bytes during import.
    REQUIRE(split->CopySplitCodes(0, filter.data(), supplement.data()));
    const auto original_filter = filter;
    const auto original_supplement = supplement;
    split->ImportFusedCodec(codec);
    REQUIRE(split->CopySplitCodes(0, filter.data(), supplement.data()));
    CHECK(filter == original_filter);
    CHECK(supplement == original_supplement);
    const uint32_t legacy_version = 1;
    std::memcpy(codec.data(), &legacy_version, sizeof(legacy_version));
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(split->CopySplitCodes(id, filter.data(), supplement.data()));
        const auto aligned =
            split->OneBitCodeSize() - (metric == MetricType::METRIC_TYPE_IP ? 20 : 16);
        const float legacy = 0.5F;
        std::memcpy(filter.data() + aligned + 12, &legacy, sizeof(legacy));
        graph->SetNodeCodes(id, id, views[id].cluster_id, filter.data(), supplement.data());
    }
    split->ImportFusedCodec(codec);
    check();
    // Bounds must enclose canonical full scoring across query scales and centroids.
    for (float scale : {0.0F, 1e-4F, 1.0F, 10000.0F}) {
        auto query = queries;
        for (auto& value : query) {
            value *= scale;
        }
        auto computer = flatten->FactoryComputer(query.data());
        std::array<float, count> coarse;
        std::array<float, count> bounds;
        std::array<float, count> ips;
        std::array<float, count> full;
        std::array<float, count> refined;
        split->QueryFusedMCICoarse(
            coarse.data(), bounds.data(), ips.data(), computer, ids.data(), count, nullptr);
        flatten->Query(full.data(), computer, ids.data(), count, nullptr);
        split->QueryFusedMCIRefine(
            refined.data(), ips.data(), computer, ids.data(), count, nullptr);
        for (InnerIdType id = 0; id < count; ++id) {
            CAPTURE(metric, dim, scale, id, bounds[id], full[id]);
            CHECK(bounds[id] <= full[id]);
            CHECK(std::abs(refined[id] - full[id]) <= 2e-4F * std::max(1.0F, std::abs(full[id])));
        }
    }
    const auto shared = flatten->FactoryComputer(queries.data());
    std::array<bool, 4> ok{};
    std::vector<std::thread> workers;
    workers.reserve(4);
    workers.reserve(4);
    for (uint32_t worker = 0; worker < 4; ++worker) {
        workers.emplace_back([&, worker]() {
            bool valid = true;
            for (uint32_t repeat = 0; repeat < 8; ++repeat) {
                std::array<float, count> coarse;
                std::array<float, count> bounds;
                std::array<float, count> ips;
                std::array<float, count> full;
                std::array<float, count> refined;
                split->QueryFusedMCICoarse(
                    coarse.data(), bounds.data(), ips.data(), shared, ids.data(), count, nullptr);
                flatten->Query(full.data(), shared, ids.data(), count, nullptr);
                split->QueryFusedMCIRefine(
                    refined.data(), ips.data(), shared, ids.data(), count, nullptr);
                for (InnerIdType id = 0; id < count; ++id) {
                    valid = valid and bounds[id] <= full[id] and
                            std::abs(refined[id] - full[id]) <=
                                2e-4F * std::max(1.0F, std::abs(full[id]));
                }
            }
            ok[worker] = valid;
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    for (const bool valid : ok) {
        CHECK(valid);
    }
    const auto other = fixtures::generate_vectors(count, dim, false, 747);
    split->TrainFusedCodec(other.data(), count, 16);
    check();
    REQUIRE(split->CopySplitCodes(0, filter.data(), supplement.data()));
    graph->SetNodeCodes(0, 0, 16, filter.data(), supplement.data());
    const auto invalid_computer = flatten->FactoryComputer(queries.data());
    float distance = 0;
    float bound = 0;
    float hint = 0;
    CHECK_THROWS_AS(split->QueryFusedMCICoarse(
                        &distance, &bound, &hint, invalid_computer, ids.data(), 1, nullptr),
                    VsagException);
    CHECK_THROWS_AS(
        split->QueryFusedMCIRefine(&distance, &hint, invalid_computer, ids.data(), 1, nullptr),
        VsagException);
}

TEST_CASE("Split filter lanes preserve plane exports and snapshot scores",
          "[ut][RaBitQSplitDataCell][lane]") {
    const uint64_t dim = GENERATE(64, 96, 192, 960);
    const auto metric = GENERATE(MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP);
    constexpr InnerIdType count = 13;
    auto json = JsonType::Parse(R"({
        "codes_type":"rabitq_split", "io_params":{"type":"memory_io"},
        "quantization_params":{"type":"rabitq", "rabitq_version":"split",
            "rabitq_bits_per_dim_query":32, "rabitq_bits_per_dim_base":8,
            "rabitq_bits_per_dim_filter":3, "fast_encode_rabitq":true}
    })");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = dim;
    common.metric_ = metric;
    auto vectors = fixtures::generate_vectors(count, dim, true, 42);
    auto flatten = FlattenInterface::MakeInstance(param, common);
    flatten->Train(vectors.data(), count);
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count);

    auto query = fixtures::generate_vectors(1, dim, true, 123);
    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::stringstream ss;
    IOStreamWriter writer(ss);
    flatten->Serialize(writer);
    REQUIRE(flatten->CalcSerializeSize() == ss.str().size());
    auto restored = FlattenInterface::MakeInstance(param, common);
    IOStreamReader reader(ss);
    restored->Deserialize(reader);
    std::stringstream second;
    IOStreamWriter out(second);
    restored->Serialize(out);
    REQUIRE(second.str() == ss.str());
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    std::vector<uint8_t> filter(split->OneBitCodeSize()), supp(split->SupplementCodeSize());
    auto comp = restored->FactoryComputer(query.data());
    auto ref = flatten->FactoryComputer(query.data());
    std::vector<float> coarse(count), bounds(count), full(count);
    QueryContext ctx;
    restored->QueryWithDistanceLowerBound(
        coarse.data(), bounds.data(), comp, ids.data(), count, &ctx);
    restored->Query(full.data(), comp, ids.data(), count, &ctx);
    // Invalid hints must fall back to full split scoring on physical filter bytes.
    std::vector<float> invalid(count, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> by_distance(count), by_ip(count);
    flatten->QueryWithDistanceHint(
        by_distance.data(), invalid.data(), ref, ids.data(), count, &ctx);
    split->QueryWithFilterIPHint(by_ip.data(), invalid.data(), ref, ids.data(), count, &ctx);
    for (InnerIdType id = 0; id < count; ++id) {
        CAPTURE(dim, id, metric);
        REQUIRE(split->CopySplitCodes(id, filter.data(), supp.data()));
        float expected, lb, ip;
        REQUIRE(split->ComputeFull(ref, filter.data(), supp.data(), &expected, &ctx));
        REQUIRE(full[id] == expected);
        REQUIRE(by_distance[id] == expected);
        REQUIRE(by_ip[id] == expected);
        REQUIRE(split->ComputeOneBitWithFilterIP(ref, filter.data(), &expected, &lb, &ip, &ctx));
        REQUIRE(coarse[id] == expected);
        REQUIRE(bounds[id] == lb);
    }
}

TEST_CASE("RaBitQ split cached pair distances preserve persisted distances",
          "[ut][RaBitQSplitDataCell][pairwise_cache]") {
    auto metric = GENERATE(
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE);
    const auto bits = GENERATE(std::make_pair(8, 3), std::make_pair(7, 2), std::make_pair(5, 4));
    const bool fast = GENERATE(true, false);
    const uint64_t dim = GENERATE(64, 96);
    CAPTURE(metric, bits.first, bits.second, fast, dim);
    constexpr InnerIdType count = 24;
    auto json = JsonType::Parse(R"({
        "codes_type":"rabitq_split", "io_params":{"type":"memory_io"},
        "quantization_params":{"type":"rabitq", "rabitq_version":"split",
            "rabitq_bits_per_dim_query":32, "rabitq_bits_per_dim_base":8,
            "rabitq_bits_per_dim_filter":3, "fast_encode_rabitq":true}
    })");
    json["quantization_params"]["rabitq_bits_per_dim_base"].SetInt(bits.first);
    json["quantization_params"]["rabitq_bits_per_dim_filter"].SetInt(bits.second);
    json["quantization_params"]["fast_encode_rabitq"].SetBool(fast);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = dim;
    common.metric_ = metric;
    auto vectors = fixtures::generate_vectors(count, dim, true, 42);
    auto flatten = FlattenInterface::MakeInstance(param, common);
    flatten->Train(vectors.data(), count);
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count);
    FlattenDistanceProvider pairwise(flatten, nullptr);
    FlattenIdDistanceProvider by_id(flatten, 0);
    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> distances(count);
    SearchStatistics stats;
    QueryContext ctx{.stats = &stats};
    by_id.BatchQueryDistance(distances.data(), ids.data(), count, &ctx);
    for (InnerIdType id = 0; id < count; ++id) {
        const auto expected = flatten->ComputePairVectors(0, id);
        REQUIRE(distances[id] == expected);
        REQUIRE(by_id.QueryDistance(id, &ctx) == expected);
        REQUIRE(by_id.PairwiseDistance(0, id) == expected);
        REQUIRE(pairwise.PairwiseDistance(0, id, nullptr) == expected);
        REQUIRE(pairwise.PairwiseDistance(id, 0, nullptr) == flatten->ComputePairVectors(id, 0));
    }
    ctx.track_distance_evaluations = false;
    by_id.BatchQueryDistance(distances.data(), ids.data(), count, &ctx);
    auto statistics = JsonType::Parse(stats.Dump());
    REQUIRE(statistics["distance_evaluations_by_backend"]["rabitq"].GetUint64() == 2 * count);

    // A new operation must observe modified records rather than a previous operation's cache.
    flatten->Move(1, 0);
    FlattenIdDistanceProvider fresh(flatten, 0);
    REQUIRE(fresh.QueryDistance(2) == flatten->ComputePairVectors(0, 2));
}

TEST_CASE("RaBitQ split pairwise cache reuses reads and bounds its lifetime",
          "[ut][RaBitQSplitDataCell][pairwise_cache]") {
    struct ReadCounts {
        uint64_t reads{0};
        InnerIdType fail_id{std::numeric_limits<InnerIdType>::max()};
    };
    class CountingFilterIO : public MemoryIO {
    public:
        using MemoryIO::MemoryIO;
        static ReadCounts&
        Counters() {
            static thread_local ReadCounts counts;
            return counts;
        }
        Lease
        Acquire(uint64_t offset, uint64_t size) const {
            auto& counts = Counters();
            ++counts.reads;
            if (offset / size == counts.fail_id)
                return {};
            return MemoryIO::Acquire(offset, size);
        }
    };
    // One filter lease per unpacked point; supplement reads use normal MemoryIO.
    using Split = RaBitQSplitDataCell<MetricType::METRIC_TYPE_IP, CountingFilterIO, MemoryIO>;
    auto& counts = CountingFilterIO::Counters();
    counts = {};
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 600;
    auto recorded = std::make_shared<fixtures::MemoryRecordAllocator>();
    auto allocator = std::make_shared<SafeAllocator>(recorded);
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    auto quantizer = QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({
        "type":"rabitq", "rabitq_version":"split", "rabitq_bits_per_dim_query":32,
        "rabitq_bits_per_dim_base":8, "rabitq_bits_per_dim_filter":3
    })"));
    auto flatten =
        std::make_shared<Split>(quantizer, std::make_shared<MemoryIOParameter>(), common);
    auto vectors = fixtures::generate_vectors(count, dim, true, 42);
    flatten->Train(vectors.data(), 64);
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count, nullptr);
    const float expected = flatten->ComputePairVectors(0, 1);
    const float eviction_expected = flatten->ComputePairVectors(0, 512);
    counts.reads = 0;
    const auto memory_before = recorded->GetCurrentMemory();
    {
        FlattenDistanceProvider provider(flatten, nullptr);
        for (int i = 0; i < 100; ++i) {
            REQUIRE(provider.PairwiseDistance(0, 1, nullptr) == expected);
            // The swapped pair runs the kernel with the operands reversed, which may round
            // differently in release builds.
            REQUIRE(std::abs(provider.PairwiseDistance(1, 0, nullptr) - expected) <=
                    1e-5F * std::max(1.0F, std::abs(expected)));
        }
        REQUIRE(counts.reads == 2);
        for (InnerIdType id = 2; id < 512; ++id) {
            REQUIRE(std::isfinite(provider.PairwiseDistance(id, id, nullptr)));
        }
        REQUIRE(counts.reads == 512);
        // Fetching 512 evicts 0 while its scalar code is still used by this distance.
        REQUIRE(provider.PairwiseDistance(0, 512, nullptr) == eviction_expected);
        REQUIRE(counts.reads == 513);
        REQUIRE(provider.PairwiseDistance(0, 1, nullptr) == expected);
        REQUIRE(counts.reads == 515);
        const auto full_cache_memory = recorded->GetCurrentMemory();
        for (InnerIdType id = 2; id < count; ++id) {
            REQUIRE(std::isfinite(provider.PairwiseDistance(id, id, nullptr)));
        }
        REQUIRE(recorded->GetCurrentMemory() == full_cache_memory);
    }
    REQUIRE(recorded->GetCurrentMemory() == memory_before);
    counts.reads = 0;
    {
        FlattenIdDistanceProvider provider(flatten, 0);
        for (int i = 0; i < 100; ++i) {
            REQUIRE(provider.QueryDistance(1) == expected);
        }
        REQUIRE(counts.reads == 2);
    }
    REQUIRE(recorded->GetCurrentMemory() == memory_before);

    {
        FlattenIdDistanceProvider provider(flatten, 0);
        counts.fail_id = 1;
        REQUIRE_THROWS(provider.QueryDistance(1));
        counts.fail_id = std::numeric_limits<InnerIdType>::max();
        REQUIRE(provider.QueryDistance(1) == expected);
    }
    REQUIRE(recorded->GetCurrentMemory() == memory_before);

    // Concurrent callers own independent caches while reading the same persisted records.
    auto worker = [&] {
        FlattenIdDistanceProvider provider(flatten, 0);
        for (int i = 0; i < 100; ++i) {
            if (provider.QueryDistance(1) != expected) {
                return false;
            }
        }
        return true;
    };
    auto first = std::async(std::launch::async, worker);
    auto second = std::async(std::launch::async, worker);
    REQUIRE(first.get());
    REQUIRE(second.get());
    REQUIRE(recorded->GetCurrentMemory() == memory_before);
}

TEST_CASE("RaBitQ split non-memory IO query paths across metrics", "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    fixtures::TempDir temp_dir("vsag_rabitq_split_nonmem_io");
    const std::string io_type = GENERATE(std::string("buffer_io"), std::string("mmap_io"));
    const auto metric = GENERATE(
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE);
    CAPTURE(io_type, metric);

    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 20;
    constexpr InnerIdType id_count = 11;
    auto vectors = fixtures::generate_vectors(count, dim, true, 137);
    auto query = fixtures::generate_vectors(1, dim, true, 251);

    const std::string file_path = temp_dir.GenerateRandomFile(false);
    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "buffer_io", "file_path": ""},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 2,
            "use_fht": true
        }
    })");
    param_json["io_params"]["type"].SetString(io_type);
    param_json["io_params"]["file_path"].SetString(file_path);

    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = metric;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(flatten != nullptr);
    REQUIRE_FALSE(flatten->InMemory());
    REQUIRE(flatten->SupportSplitCodeStorage());
    REQUIRE(flatten->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_RABITQ);
    (void)flatten->GetMetricType();
    REQUIRE(flatten->ExportCommonParam().metric_ == metric);
    REQUIRE(flatten->ExportCommonParam().dim_ == static_cast<int64_t>(dim));
    REQUIRE_FALSE(flatten->HoldMolds());
    REQUIRE(flatten->GetMemoryUsage() > 0);

    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    REQUIRE(split != nullptr);
    REQUIRE_FALSE(split->SupplementInMemory());

    flatten->Train(vectors.data(), count);
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count);
    REQUIRE(flatten->TotalCount() == count);
    REQUIRE(flatten->HasFilterCodes());

    UnorderedMap<std::string, float> rt_params(allocator.get());
    rt_params[PREFETCH_DEPTH_CODE] = 2.0F;
    rt_params[PREFETCH_STRIDE_CODE] = 2.0F;
    REQUIRE(flatten->SetRuntimeParameters(rt_params));
    flatten->Prefetch(0);
    flatten->PrefetchSupplement(0);

    std::array<InnerIdType, id_count> ids{};
    std::iota(ids.begin(), ids.end(), 0);
    auto computer = flatten->FactoryComputer(query.data());
    REQUIRE(computer != nullptr);

    SearchStatistics stats;
    QueryContext ctx;
    ctx.alloc = allocator.get();
    ctx.stats = &stats;
    ctx.track_distance_evaluations = true;

    // Query (multiread for id_count=11 + single-id path for id_count=1).
    std::array<float, id_count> full_dists{};
    flatten->Query(full_dists.data(), computer, ids.data(), id_count, &ctx);
    float single_dist = 0.0F;
    flatten->Query(&single_dist, computer, ids.data(), 1, &ctx);
    REQUIRE(std::abs(full_dists[0] - single_dist) < 1e-5F);
    REQUIRE(stats.io_cnt.load() > 0);

    // QueryWithDistanceLowerBound (Batch4 + tail via multiread, non-null and null bounds).
    std::array<float, id_count> coarse_dists{};
    std::array<float, id_count> lower_bounds{};
    flatten->QueryWithDistanceLowerBound(
        coarse_dists.data(), lower_bounds.data(), computer, ids.data(), id_count, &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(std::isfinite(coarse_dists[i]));
        REQUIRE(std::isfinite(lower_bounds[i]));
    }
    flatten->QueryWithDistanceLowerBound(
        coarse_dists.data(), nullptr, computer, ids.data(), 1, &ctx);

    // QueryWithDistanceHint (with hints and nullptr hints, multiread + single-id).
    std::array<float, id_count> hint_dists{};
    flatten->QueryWithDistanceHint(
        hint_dists.data(), coarse_dists.data(), computer, ids.data(), id_count, &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(std::isfinite(hint_dists[i]));
    }
    flatten->QueryWithDistanceHint(&single_dist, nullptr, computer, ids.data(), 1, &ctx);
    REQUIRE(std::isfinite(single_dist));

    // QueryWithDistanceFilter: tight threshold pruning + loose threshold with reorder true/false.
    const float min_lb = *std::min_element(lower_bounds.begin(), lower_bounds.end());
    const float tight_threshold = min_lb - 10.0F;
    const float loose_threshold = 1e6F;
    std::array<float, id_count> filtered_tight{};
    flatten->QueryWithDistanceFilter(
        filtered_tight.data(), computer, ids.data(), id_count, tight_threshold, &ctx);
    for (const float d : filtered_tight) {
        REQUIRE(d == tight_threshold);
    }
    std::array<float, id_count> filtered_loose{};
    ctx.enable_rabitq_reorder = true;
    flatten->QueryWithDistanceFilter(
        filtered_loose.data(), computer, ids.data(), id_count, loose_threshold, &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(std::abs(filtered_loose[i] - full_dists[i]) < 1e-4F);
    }
    ctx.enable_rabitq_reorder = false;
    flatten->QueryWithDistanceFilter(
        filtered_loose.data(), computer, ids.data(), id_count, loose_threshold, &ctx);
    ctx.enable_rabitq_reorder = true;

    // QueryWithDistanceLowerBoundAndFilterIP, QueryWithFilterIPHint, QueryWithFilterInnerProduct.
    std::array<float, id_count> filter_ips{};
    split->QueryWithDistanceLowerBoundAndFilterIP(coarse_dists.data(),
                                                  lower_bounds.data(),
                                                  filter_ips.data(),
                                                  computer,
                                                  ids.data(),
                                                  id_count,
                                                  &ctx);
    std::array<float, id_count> ip_hint_dists{};
    split->QueryWithFilterIPHint(
        ip_hint_dists.data(), filter_ips.data(), computer, ids.data(), id_count, &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(std::isfinite(ip_hint_dists[i]));
    }
    auto mixed_ips = filter_ips;
    mixed_ips[1] = std::numeric_limits<float>::quiet_NaN();
    std::array<float, id_count> filter_ip_dists{};
    flatten->QueryWithFilterInnerProduct(
        filter_ip_dists.data(), mixed_ips.data(), computer, ids.data(), id_count, &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(std::isfinite(filter_ip_dists[i]));
    }

    // QueryWithFilterCodes, ComputeOneBitWithFilterIP, ComputeFullWithFilterIP, ComputeFull.
    std::vector<uint8_t> packed_filters(id_count * split->OneBitCodeSize());
    std::vector<uint8_t> one_bit_buf(split->OneBitCodeSize());
    std::vector<uint8_t> supp_buf(split->SupplementCodeSize());
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(split->CopySplitCodes(
            ids[i], packed_filters.data() + i * split->OneBitCodeSize(), supp_buf.data()));
    }
    std::array<float, id_count> ext_filter_dists{};
    flatten->QueryWithFilterCodes(ext_filter_dists.data(),
                                  coarse_dists.data(),
                                  mixed_ips.data(),
                                  computer,
                                  ids.data(),
                                  packed_filters.data(),
                                  id_count,
                                  &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(std::isfinite(ext_filter_dists[i]));
    }
    REQUIRE(split->CopySplitCodes(0, one_bit_buf.data(), supp_buf.data()));
    float one_bit_dist = 0.0F;
    float one_bit_lb = 0.0F;
    float one_bit_fip = 0.0F;
    REQUIRE(split->ComputeOneBitWithFilterIP(
        computer, one_bit_buf.data(), &one_bit_dist, &one_bit_lb, &one_bit_fip, &ctx));
    float full_with_fip = 0.0F;
    const bool computed_with_fip = split->ComputeFullWithFilterIP(
        computer, one_bit_buf.data(), supp_buf.data(), one_bit_fip, &full_with_fip, &ctx);
    float full_direct = 0.0F;
    REQUIRE(split->ComputeFull(computer, one_bit_buf.data(), supp_buf.data(), &full_direct, &ctx));
    if (metric == MetricType::METRIC_TYPE_COSINE) {
        REQUIRE_FALSE(computed_with_fip);
    } else {
        REQUIRE(computed_with_fip);
        REQUIRE(std::abs(full_with_fip - full_direct) < 1e-4F);
    }

    // CompareRawVectorWithId (non-fused).
    REQUIRE_FALSE(flatten->CompareRawVectorWithId(nullptr, 0));
    REQUIRE(flatten->CompareRawVectorWithId(vectors.data(), 0));
    REQUIRE_FALSE(flatten->CompareRawVectorWithId(vectors.data() + dim, 0));

    // QueryById (valid + error paths).
    std::array<float, id_count> by_id_dists{};
    flatten->QueryById(by_id_dists.data(), 0, ids.data(), id_count, &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(by_id_dists[i] == flatten->ComputePairVectors(0, ids[i]));
    }
    InnerIdType invalid_id = count + 100;
    REQUIRE_THROWS_AS(flatten->QueryById(&single_dist, invalid_id, ids.data(), 1), VsagException);
    REQUIRE_THROWS_AS(flatten->QueryById(&single_dist, 0, &invalid_id, 1), VsagException);
}

TEST_CASE("RaBitQ split non-memory Flush commits both split layouts", "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    fixtures::TempDir temp_dir("vsag_rabitq_split_flush_commit");
    const std::string io_type = GENERATE(std::string("buffer_io"), std::string("mmap_io"));
    CAPTURE(io_type);

    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 8;
    auto vectors = fixtures::generate_vectors(count, dim, true, 419);
    auto query = fixtures::generate_vectors(1, dim, true, 523);

    const std::string file_path = temp_dir.GenerateRandomFile(false);
    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "buffer_io", "file_path": ""},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 2,
            "use_fht": true
        }
    })");
    param_json["io_params"]["type"].SetString(io_type);
    param_json["io_params"]["file_path"].SetString(file_path);

    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(flatten != nullptr);
    REQUIRE_FALSE(flatten->InMemory());

    flatten->Train(vectors.data(), count);
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count);

    // Whole-store commit boundary (IVF merge / Tune preflight call): must
    // drain BOTH split layouts' deferred writes without throwing and stay
    // idempotent. FlushSupplement alone covers only the supplement layout;
    // Flush must also commit the x-bit layout. Hard-failure latching of the
    // underlying drain is covered by the io durability policies; here we
    // pin the split store's forwarding and post-commit read stability.
    flatten->Flush();
    flatten->Flush();  // idempotent on an already-committed store.

    auto computer = flatten->FactoryComputer(query.data());
    std::array<InnerIdType, count> ids{};
    std::iota(ids.begin(), ids.end(), 0);
    std::array<float, count> dists_before{};
    flatten->Query(dists_before.data(), computer, ids.data(), count, nullptr);

    // Post-flush reads must observe the committed state unchanged.
    std::array<float, count> dists_after{};
    flatten->Query(dists_after.data(), computer, ids.data(), count, nullptr);
    for (InnerIdType i = 0; i < count; ++i) {
        REQUIRE(std::abs(dists_before[i] - dists_after[i]) < 1e-6F);
    }
}

TEST_CASE("RaBitQ split dim=70 QueryById and hybrid supplement multiread",
          "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    fixtures::TempDir temp_dir("vsag_rabitq_split_hybrid_io");
    constexpr uint64_t dim = 70;
    constexpr InnerIdType count = 16;
    constexpr InnerIdType id_count = 11;
    auto vectors = fixtures::generate_vectors(count, dim, false, 311);
    auto query = fixtures::generate_vectors(1, dim, false, 317);

    auto quant_param = QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({
        "type": "rabitq",
        "rabitq_version": "split",
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 8,
        "rabitq_bits_per_dim_filter": 2,
        "use_fht": true
    })"));
    auto one_bit_io = std::make_shared<MemoryIOParameter>();
    auto supp_io = IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(
        R"({{"type": "buffer_io", "file_path": "{}"}})", temp_dir.GenerateRandomFile(false))));
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    using HybridSplit = RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR,
                                            MemoryIO,
                                            BufferIO,
                                            RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>>;
    auto cell = std::make_shared<HybridSplit>(quant_param, one_bit_io, supp_io, common_param);
    REQUIRE_FALSE(cell->InMemory());
    cell->Train(vectors.data(), count);
    cell->Resize(count);
    cell->BatchInsertVector(vectors.data(), count, nullptr);

    std::array<InnerIdType, id_count> ids{};
    std::iota(ids.begin(), ids.end(), 0);
    auto computer = cell->FactoryComputer(query.data());
    SearchStatistics stats;
    QueryContext ctx;
    ctx.alloc = allocator.get();
    ctx.stats = &stats;
    ctx.track_distance_evaluations = true;

    // Hits query_full_dist_by_supplement_multiread (OneBit in memory, Supplement on disk).
    std::array<float, id_count> dists{};
    cell->Query(dists.data(), computer, ids.data(), id_count, &ctx);
    std::array<float, id_count> hinted{};
    cell->QueryWithDistanceHint(hinted.data(), dists.data(), computer, ids.data(), id_count, &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(std::isfinite(dists[i]));
        REQUIRE(std::isfinite(hinted[i]));
    }
    REQUIRE(stats.io_cnt.load() >= 2 * id_count);

    std::array<float, id_count> by_id{};
    cell->QueryById(by_id.data(), 0, ids.data(), id_count, &ctx);
    for (InnerIdType i = 0; i < id_count; ++i) {
        REQUIRE(by_id[i] == cell->ComputePairVectors(0, ids[i]));
    }

    // InitIO(one_bit, supplement) and InitIO(single) with recorded supplement_io_type_.
    auto new_supp_io = IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(
        R"({{"type": "buffer_io", "file_path": "{}"}})", temp_dir.GenerateRandomFile(false))));
    cell->InitIO(one_bit_io, new_supp_io);
    REQUIRE(cell->GetOneBitPrefetchBytes() > 0);
    REQUIRE(cell->GetSupplementPrefetchBytes() > 0);
    REQUIRE_THROWS_AS(cell->InitIO(one_bit_io), VsagException);
    auto combined_buffer_io = IOParameter::GetIOParameterByJson(JsonType::Parse(fmt::format(
        R"({{"type": "buffer_io", "file_path": "{}"}})", temp_dir.GenerateRandomFile(false))));
    cell->InitIO(combined_buffer_io);
}

TEST_CASE("RaBitQ split FP16 and BF16 input paths", "[ut][RaBitQSplitDataCell][half]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const auto data_type = GENERATE(DataTypes::DATA_TYPE_FP16, DataTypes::DATA_TYPE_BF16);
    const uint64_t pca_dim = GENERATE(uint64_t{0}, uint64_t{32});
    CAPTURE(data_type, pca_dim);

    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    auto float_vectors = fixtures::generate_vectors(count, dim, false, 401);
    auto float_query = fixtures::generate_vectors(1, dim, false, 409);

    auto to_half = [&](const std::vector<float>& src) {
        std::vector<uint16_t> out(src.size());
        for (uint64_t i = 0; i < src.size(); ++i) {
            out[i] = data_type == DataTypes::DATA_TYPE_FP16 ? generic::FloatToFP16(src[i])
                                                            : generic::FloatToBF16(src[i]);
        }
        return out;
    };
    const auto half_vectors = to_half(float_vectors);
    const auto half_query = to_half(float_query);

    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 2,
            "pca_dim": 0,
            "use_fht": true
        }
    })");
    param_json["quantization_params"]["pca_dim"].SetUint64(pca_dim);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.data_type_ = data_type;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(flatten != nullptr);
    flatten->Train(half_vectors.data(), count);
    flatten->Resize(count);
    flatten->InsertVector(half_vectors.data(), 0);
    flatten->BatchInsertVector(half_vectors.data() + dim, count - 1);
    REQUIRE(flatten->TotalCount() == count);

    REQUIRE(flatten->UpdateVector(half_vectors.data() + 2 * dim, 1));
    REQUIRE_FALSE(flatten->UpdateVector(half_vectors.data(), count + 10));
    REQUIRE(flatten->CompareRawVectorWithId(half_vectors.data(), 0));
    REQUIRE_FALSE(flatten->CompareRawVectorWithId(half_vectors.data() + dim, 0));
    REQUIRE_THROWS_AS(flatten->InsertVector(nullptr, 0), VsagException);

    auto computer = flatten->FactoryComputer(half_query.data());
    REQUIRE(computer != nullptr);
    std::array<InnerIdType, 5> ids{0, 1, 2, 3, 4};
    std::array<float, 5> dists{};
    flatten->Query(dists.data(), computer, ids.data(), static_cast<InnerIdType>(ids.size()));
    for (const float d : dists) {
        REQUIRE(std::isfinite(d));
    }

    if (pca_dim == 0) {
        auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
        REQUIRE(split != nullptr);
        split->TrainFusedCodec(float_vectors.data(), count, 16);
        auto fused_comp = split->FactoryFusedComputer(half_query.data());
        REQUIRE(fused_comp != nullptr);
    }
}

TEST_CASE("RaBitQ split TransformQuantizer mrle and invalid factory throws",
          "[ut][RaBitQSplitDataCell][mrle]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    auto vectors = fixtures::generate_vectors(count, dim, false, 503);
    auto query = fixtures::generate_vectors(1, dim, false, 509);

    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "tq",
            "tq_chain": "mrle, rabitq",
            "mrle_dim": 32,
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 2
        }
    })");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(flatten != nullptr);
    flatten->Train(vectors.data(), count);
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count);

    REQUIRE_FALSE(flatten->SupportResidualQueryTransform());
    REQUIRE(flatten->GetResidualQueryTransformSize() == 0);
    std::vector<float> transformed(dim, 0.0F);
    REQUIRE_THROWS_AS(flatten->TransformResidualQuery(query.data(), transformed.data()),
                      VsagException);
    REQUIRE_THROWS_AS(flatten->FactoryComputerFromResidualQuery(transformed.data()), VsagException);
    ComputerInterfacePtr comp;
    REQUIRE_THROWS_AS(flatten->ResetComputerFromResidualQuery(transformed.data(), comp),
                      VsagException);
    REQUIRE_THROWS_AS(flatten->ComputeTransformedResidualQueryNormSqr(transformed.data()),
                      VsagException);

    auto regular_comp = flatten->FactoryComputer(query.data());
    std::array<InnerIdType, 4> ids{0, 1, 2, 3};
    std::array<float, 4> dists{};
    flatten->Query(dists.data(), regular_comp, ids.data(), 4);
    for (const float d : dists) {
        REQUIRE(std::isfinite(d));
    }

    // Invalid factory configurations.
    SECTION("rejects non-mrle transform chain, unsupported hybrid IO, and non-split quantizer") {
        auto bad_tq_json = param_json;
        bad_tq_json["quantization_params"]["tq_chain"].SetString("rom, rabitq");
        auto bad_tq_param = std::make_shared<FlattenDataCellParameter>();
        bad_tq_param->FromJson(bad_tq_json);
        REQUIRE_THROWS_AS(FlattenInterface::MakeInstance(bad_tq_param, common_param),
                          VsagException);

        fixtures::TempDir temp_dir("vsag_rabitq_split_invalid_hybrid");
        auto bad_hybrid_json = JsonType::Parse(R"({
            "codes_type": "rabitq_split",
            "io_params": {"type": "memory_io"},
            "supplement_io_params": {"type": "buffer_io", "file_path": ""},
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 8,
                "rabitq_bits_per_dim_filter": 2
            }
        })");
        bad_hybrid_json["supplement_io_params"]["file_path"].SetString(
            temp_dir.GenerateRandomFile(false));
        auto bad_hybrid_param = std::make_shared<FlattenDataCellParameter>();
        bad_hybrid_param->FromJson(bad_hybrid_json);
        REQUIRE_THROWS_AS(FlattenInterface::MakeInstance(bad_hybrid_param, common_param),
                          VsagException);

        auto standard_quant = QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({
            "type": "rabitq",
            "rabitq_version": "standard",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 1
        })"));
        REQUIRE_THROWS_AS((RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, MemoryIO>(
                              standard_quant, std::make_shared<MemoryIOParameter>(), common_param)),
                          VsagException);

        auto valid_json = JsonType::Parse(R"({
            "codes_type": "rabitq_split",
            "io_params": {"type": "memory_io"},
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 8,
                "rabitq_bits_per_dim_filter": 2
            }
        })");
        auto valid_param = std::make_shared<FlattenDataCellParameter>();
        valid_param->FromJson(valid_json);
        IndexCommonParam bad_metric = common_param;
        bad_metric.metric_ = static_cast<MetricType>(99);
        REQUIRE(MakeRaBitQSplitDataCell(valid_param, bad_metric, false) == nullptr);
    }
}

TEST_CASE("RaBitQ split external supplement, legacy fused codec, and error guards",
          "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    auto vectors = fixtures::generate_vectors(count, dim, true, 601);
    auto query = fixtures::generate_vectors(1, dim, true, 607);

    auto make_split = [&](MetricType metric, uint64_t filter_bits) {
        auto json = JsonType::Parse(R"({
            "codes_type": "rabitq_split",
            "io_params": {"type": "memory_io"},
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 8,
                "rabitq_bits_per_dim_filter": 1,
                "use_fht": true
            }
        })");
        json["quantization_params"]["rabitq_bits_per_dim_filter"].SetUint64(filter_bits);
        auto param = std::make_shared<FlattenDataCellParameter>();
        param->FromJson(json);
        IndexCommonParam common;
        common.allocator_ = allocator;
        common.dim_ = dim;
        common.metric_ = metric;
        return std::make_pair(FlattenInterface::MakeInstance(param, common), common);
    };

    SECTION("external supplement storage roundtrip and ReaderIO InitIO guard") {
        auto [flatten, common] = make_split(MetricType::METRIC_TYPE_L2SQR, 2);
        auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
        REQUIRE(split != nullptr);
        flatten->Train(vectors.data(), count);
        split->TrainFusedCodec(vectors.data(), count, 16);
        REQUIRE(split->SupplementInMemory());

        const uint64_t supp_size = split->SupplementCodeSize();
        split->ResizeSupplement(4);
        std::vector<uint8_t> written(4 * supp_size);
        for (InnerIdType id = 0; id < 4; ++id) {
            std::fill_n(written.data() + id * supp_size, supp_size, static_cast<uint8_t>(id + 11));
            split->WriteSupplement(id, written.data() + id * supp_size);
        }
        std::array<InnerIdType, 4> ids{0, 1, 2, 3};
        std::vector<uint8_t> read_back(4 * supp_size, 0);
        split->ReadSupplements(ids.data(), ids.size(), read_back.data());
        REQUIRE(read_back == written);

        InnerIdType bad_id = 999;
        std::vector<uint8_t> one_supp(supp_size, 0);
        REQUIRE_THROWS_AS(split->ReadSupplements(&bad_id, 1, one_supp.data()), VsagException);

        std::stringstream ss;
        IOStreamWriter writer(ss);
        split->SerializeSupplement(writer);
        const std::string payload = ss.str();

        auto [restored_flatten, restored_common] = make_split(MetricType::METRIC_TYPE_L2SQR, 2);
        auto restored_split =
            std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(restored_flatten);
        restored_flatten->Train(vectors.data(), count);
        {
            std::stringstream bad_in(payload);
            IOStreamReader bad_reader(bad_in);
            REQUIRE_THROWS_AS(restored_split->DeserializeSupplement(bad_reader, 1), VsagException);
        }
        {
            std::stringstream in(payload);
            IOStreamReader reader(in);
            restored_split->DeserializeSupplement(reader, 4 * supp_size);
            std::vector<uint8_t> restored_back(4 * supp_size, 0);
            restored_split->ReadSupplements(ids.data(), ids.size(), restored_back.data());
            REQUIRE(restored_back == written);
        }

        // Attach external-supplement fused graph and verify InitIO(reader_io) is a no-op.
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 4;
        graph_param->init_max_capacity_ = 4;
        auto ext_graph = std::make_shared<HGraphRaBitQFusedDataCell>(
            graph_param,
            split->OneBitCodeSize(),
            split->SupplementCodeSize(),
            common,
            std::static_pointer_cast<FusedSupplementStorage>(split));
        split->AttachFusedCodeStorage(ext_graph.get());
        auto reader_io = std::make_shared<ReaderIOParameter>();
        REQUIRE_NOTHROW(flatten->InitIO(reader_io));
    }

    SECTION("legacy 1+7 codec ComputeFusedFull on IP and L2SQR plus fused error guards") {
        for (const auto metric : {MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP}) {
            CAPTURE(metric);
            auto [flatten, common] = make_split(metric, 1);
            auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
            REQUIRE(split != nullptr);
            REQUIRE(split->UsesLegacyHnswFusedCodec());
            REQUIRE(split->ExportFusedCodec().empty());
            flatten->Train(vectors.data(), count);
            split->TrainFusedCodec(vectors.data(), count, 16);

            auto graph_param = std::make_shared<GraphDataCellParameter>();
            graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
            graph_param->max_degree_ = 4;
            graph_param->init_max_capacity_ = 4;
            auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
                graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common);
            split->AttachFusedCodeStorage(graph.get());
            REQUIRE(split->UsesExternalFusedCodeStorage());
            flatten->Resize(4);

            std::vector<uint8_t> one_bit(split->OneBitCodeSize());
            std::vector<uint8_t> supp(split->SupplementCodeSize());
            uint32_t cluster_id = 0;
            REQUIRE(split->EncodeFused(vectors.data(), one_bit.data(), supp.data(), &cluster_id));
            flatten->InsertVector(vectors.data(), 0);
            graph->SetNodeCodes(0, 0, cluster_id, one_bit.data(), supp.data());

            auto comp = split->FactoryFusedComputer(query.data());
            float dist = 0.0F;
            float lb = 0.0F;
            float fip = 0.0F;
            REQUIRE(split->ComputeFusedOneBitWithFilterIP(
                comp, cluster_id, one_bit.data(), supp.data(), &dist, &lb, &fip, nullptr));
            REQUIRE(std::isfinite(dist));
            REQUIRE_FALSE(split->ComputeFusedFullWithFilterIP(
                comp, cluster_id, one_bit.data(), supp.data(), fip, &dist, nullptr));
            REQUIRE(split->ComputeFusedFull(
                comp, cluster_id, one_bit.data(), supp.data(), &dist, nullptr));
            REQUIRE(std::isfinite(dist));

            // Fused QueryWithDistanceFilter and QueryWithDistanceLowerBound (reorder true/false).
            InnerIdType zero_id = 0;
            float fused_dist = 0.0F;
            float fused_lb = 0.0F;
            QueryContext fused_ctx;
            fused_ctx.enable_rabitq_reorder = true;
            flatten->QueryWithDistanceFilter(&fused_dist, comp, &zero_id, 1, -1e6F, &fused_ctx);
            flatten->QueryWithDistanceFilter(&fused_dist, comp, &zero_id, 1, 1e6F, &fused_ctx);
            fused_ctx.enable_rabitq_reorder = false;
            flatten->QueryWithDistanceFilter(&fused_dist, comp, &zero_id, 1, -1e6F, &fused_ctx);
            flatten->QueryWithDistanceLowerBound(
                &fused_dist, &fused_lb, comp, &zero_id, 1, &fused_ctx);
            REQUIRE(std::isfinite(fused_dist));

            // Fused CompareRawVectorWithId & Prefetch & UpdateVector & unsupported mutations.
            REQUIRE(flatten->CompareRawVectorWithId(vectors.data(), 0));
            REQUIRE_FALSE(flatten->CompareRawVectorWithId(vectors.data() + dim, 0));
            REQUIRE_FALSE(flatten->CompareRawVectorWithId(vectors.data(), 999));
            flatten->Prefetch(0);
            REQUIRE(flatten->UpdateVector(vectors.data(), 0));
            REQUIRE_FALSE(flatten->UpdateVector(vectors.data(), 999));
            REQUIRE_THROWS_AS(flatten->MergeOther(flatten, 0), VsagException);
            REQUIRE_THROWS_AS(flatten->Move(0, 1), VsagException);
            REQUIRE_THROWS_AS(flatten->ShrinkToFit(2), VsagException);

            // ComputeFullWithFilterIP returns false for filter_bits == 1.
            auto non_fused_pair = make_split(metric, 1);
            auto nf_flatten = non_fused_pair.first;
            auto nf_split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(nf_flatten);
            nf_flatten->Train(vectors.data(), count);
            auto nf_comp = nf_flatten->FactoryComputer(query.data());
            REQUIRE_FALSE(nf_split->ComputeFullWithFilterIP(
                nf_comp, one_bit.data(), supp.data(), 0.0F, &dist, nullptr));

            // Fused model-only Serialize / Deserialize roundtrip.
            std::stringstream fused_ss;
            IOStreamWriter fused_writer(fused_ss);
            flatten->Serialize(fused_writer);
            fused_ss.seekg(0, std::ios::beg);
            IOStreamReader fused_reader(fused_ss);
            auto [reloaded_flatten, reloaded_common] = make_split(metric, 1);
            auto reloaded_split =
                std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(reloaded_flatten);
            reloaded_split->AttachFusedCodeStorage(graph.get());
            reloaded_flatten->Deserialize(fused_reader);
            REQUIRE(reloaded_flatten->TotalCount() == flatten->TotalCount());
        }

        // Fused COSINE ComputePairVectors throws UNSUPPORTED_INDEX_OPERATION.
        {
            auto [cos_flatten, cos_common] = make_split(MetricType::METRIC_TYPE_COSINE, 2);
            auto cos_split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(cos_flatten);
            cos_flatten->Train(vectors.data(), count);
            cos_split->TrainFusedCodec(vectors.data(), count, 16);
            auto graph_param = std::make_shared<GraphDataCellParameter>();
            graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
            graph_param->max_degree_ = 4;
            graph_param->init_max_capacity_ = 4;
            auto graph =
                std::make_shared<HGraphRaBitQFusedDataCell>(graph_param,
                                                            cos_split->OneBitCodeSize(),
                                                            cos_split->SupplementCodeSize(),
                                                            cos_common);
            cos_split->AttachFusedCodeStorage(graph.get());
            cos_flatten->Resize(2);
            std::vector<uint8_t> ob(cos_split->OneBitCodeSize());
            std::vector<uint8_t> sp(cos_split->SupplementCodeSize());
            uint32_t cid = 0;
            for (InnerIdType id = 0; id < 2; ++id) {
                REQUIRE_FALSE(cos_split->EncodeFused(
                    vectors.data() + static_cast<uint64_t>(id) * dim, ob.data(), sp.data(), &cid));
                cos_flatten->InsertVector(vectors.data() + static_cast<uint64_t>(id) * dim, id);
                graph->SetNodeCodes(id, id, cid, ob.data(), sp.data());
            }
            REQUIRE_THROWS_AS(cos_flatten->ComputePairVectors(0, 1), VsagException);
        }

        // Deserialize skips legacy detached split payload when fused storage is attached.
        {
            auto [legacy_flatten, common] = make_split(MetricType::METRIC_TYPE_L2SQR, 2);
            legacy_flatten->Train(vectors.data(), count);
            legacy_flatten->Resize(4);
            legacy_flatten->BatchInsertVector(vectors.data(), 4);
            std::stringstream legacy_ss;
            IOStreamWriter legacy_writer(legacy_ss);
            legacy_flatten->Serialize(legacy_writer);

            auto [fused_flatten, fused_common] = make_split(MetricType::METRIC_TYPE_L2SQR, 2);
            auto fused_split =
                std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(fused_flatten);
            auto graph_param = std::make_shared<GraphDataCellParameter>();
            graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
            graph_param->max_degree_ = 4;
            graph_param->init_max_capacity_ = 4;
            auto graph =
                std::make_shared<HGraphRaBitQFusedDataCell>(graph_param,
                                                            fused_split->OneBitCodeSize(),
                                                            fused_split->SupplementCodeSize(),
                                                            fused_common);
            fused_split->AttachFusedCodeStorage(graph.get());
            legacy_ss.seekg(0, std::ios::beg);
            IOStreamReader legacy_reader(legacy_ss);
            REQUIRE_NOTHROW(fused_flatten->Deserialize(legacy_reader));
            REQUIRE(fused_flatten->TotalCount() == 4);
        }

        // Optimized-build guards: InsertVectorWithFilterCode* and AttachFusedCodeStorage throw.
        {
            auto [opt_flatten, opt_common] = make_split(MetricType::METRIC_TYPE_L2SQR, 2);
            opt_flatten->Train(vectors.data(), count);
            auto opt_build = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(opt_flatten);
            auto opt_split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(opt_flatten);
            auto opt_res =
                std::dynamic_pointer_cast<RaBitQSplitResidualOriginalQueryInterface>(opt_flatten);
            REQUIRE(opt_build != nullptr);
            REQUIRE(opt_res != nullptr);
            auto pool = SafeThreadPool::FactoryDefaultThreadPool();
            pool->SetPoolSize(2);
            FlattenOptimizedBuildContext build_ctx{pool, 2};
            REQUIRE(opt_build->BeginOptimizedBuild(build_ctx));
            opt_flatten->Resize(4);
            opt_flatten->InsertVector(vectors.data(), 0);
            opt_flatten->InsertVector(vectors.data() + dim, 1);

            std::vector<uint8_t> filter_buf(opt_split->OneBitCodeSize());
            float full_add = 0.0F;
            std::vector<float> zero_centroid(dim, 0.0F);
            REQUIRE_THROWS_AS(
                opt_flatten->InsertVectorWithFilterCode(vectors.data(), 2, filter_buf.data()),
                VsagException);
            REQUIRE_THROWS_AS(
                opt_res->InsertVectorWithFilterCodeAndResidualFullFactor(
                    vectors.data(), 2, zero_centroid.data(), filter_buf.data(), &full_add),
                VsagException);
            std::stringstream ss;
            IOStreamWriter writer(ss);
            REQUIRE_THROWS_AS(opt_flatten->Serialize(writer), VsagException);

            // QueryWithFilterInnerProduct and QueryWithDistanceLowerBound during optimized build.
            auto build_comp = opt_build->FactoryComputerForBuild(vectors.data(), 0);
            std::array<InnerIdType, 2> ids{0, 1};
            std::array<float, 2> dists{};
            std::array<float, 2> lbs{};
            std::array<float, 2> fips{0.0F, 0.0F};
            opt_flatten->QueryWithDistanceLowerBound(
                dists.data(), lbs.data(), build_comp, ids.data(), 2);
            opt_flatten->QueryWithFilterInnerProduct(
                dists.data(), fips.data(), build_comp, ids.data(), 2);
            opt_flatten->QueryById(dists.data(), 0, ids.data(), 2);
            opt_flatten->Prefetch(0);
            opt_flatten->Move(0, 2);
            opt_flatten->ShrinkToFit(4);

            opt_build->FinalizeOptimizedBuild();
            REQUIRE_FALSE(opt_build->IsOptimizedBuildActive());
        }
    }
}

}  // namespace vsag
