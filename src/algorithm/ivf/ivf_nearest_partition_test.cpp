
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

#define VSAG_IVF_NEAREST_PARTITION_TEST_ACCESS
#include "ivf_nearest_partition.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "algorithm/inner_index_interface.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/inner_search_param.h"
#include "impl/logger/capturing_logger_test.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "simd/fp32_simd.h"
#include "simd/normalize.h"
#include "storage/serialization_template_test.h"
#include "unittest.h"
using namespace vsag;

class IVFNearestPartitionTestAccess {
public:
    static Vector<BucketIdType>
    ClassifyDatasByScan(const IVFNearestPartition& partition,
                        const void* datas,
                        int64_t count,
                        BucketIdType buckets_per_data,
                        QueryContext* ctx,
                        uint64_t dots_buffer_size_bytes) {
        return partition.classify_datas_by_scan(
            datas, count, buckets_per_data, ctx, dots_buffer_size_bytes);
    }
};

TEST_CASE("IVF rejects inconsistent partition and routing dimensions",
          "[ut][IVFNearestPartition]") {
    constexpr int64_t dim = 32;
    constexpr BucketIdType buckets = 16;
    IndexCommonParam common;
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto params = std::make_shared<IVFPartitionStrategyParameters>();
    params->use_route_graph = true;
    IVFNearestPartition source(buckets, common, params);
    auto vectors = fixtures::generate_vectors(512, dim, true, 95);
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(512)->Owner(false);
    source.Train(dataset);
    auto load = [&](int64_t stored_dim, int64_t input_dim) {
        // Vary only the partition header; the nested graph remains 32-dimensional.
        source.dim_ = stored_dim;
        std::stringstream stream;
        IOStreamWriter writer(stream);
        source.Serialize(writer);
        auto input = common;
        input.dim_ = input_dim;
        IVFNearestPartition restored(buckets, input, params);
        IOStreamReader reader(stream);
        restored.Deserialize(reader);
    };
    REQUIRE_NOTHROW(load(dim, dim));
    for (auto other : {dim / 2, dim * 2}) {
        REQUIRE_THROWS_AS(load(other, dim), VsagException);
        REQUIRE_THROWS_AS(load(other, other), VsagException);
    }
}

TEST_CASE("IVF Nearest Partition Basic Test", "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto thread_pool = SafeThreadPool::FactoryDefaultThreadPool();
    std::vector<SafeThreadPoolPtr> pools{thread_pool, nullptr};
    int64_t dim = 128;
    int64_t bucket_count = 20;
    for (auto& tp : pools) {
        IndexCommonParam param;
        param.dim_ = 128;
        param.metric_ = MetricType::METRIC_TYPE_L2SQR;
        param.allocator_ = allocator;
        param.thread_pool_ = tp;

        IVFPartitionStrategyParametersPtr strategy_param =
            std::make_shared<IVFPartitionStrategyParameters>();
        auto partition = std::make_unique<IVFNearestPartition>(bucket_count, param, strategy_param);

        auto dataset = Dataset::Make();
        int64_t data_count = 1000L;
        auto vec = fixtures::generate_vectors(data_count, dim, true, 95);
        dataset->Float32Vectors(vec.data())->Dim(dim)->NumElements(data_count)->Owner(false);

        partition->Train(dataset);
        auto class_result = partition->ClassifyDatas(vec.data(), data_count, 1, nullptr);
        REQUIRE(class_result.size() == data_count);

        auto index = partition->route_index_ptr_;
        // Match ClassifyDatas so this checks its routing rather than HGraph search breadth.
        std::string route_search_param = R"(
        {
            "hgraph": {
                "ef_search": 10
            }
        }
        )";
        FilterPtr filter = nullptr;
        for (int64_t i = 0; i < data_count; ++i) {
            auto query = Dataset::Make();
            query->Dim(dim)->Float32Vectors(vec.data() + i * dim)->NumElements(1)->Owner(false);
            auto result = index->KnnSearch(query, 1, route_search_param, filter);
            auto id = result->GetIds()[0];
            REQUIRE(id == class_result[i]);
        }
    }
}

TEST_CASE("IVF residual centroid dot preserves the original backend", "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    for (auto metric : {MetricType::METRIC_TYPE_L2SQR,
                        MetricType::METRIC_TYPE_IP,
                        MetricType::METRIC_TYPE_COSINE}) {
        for (bool graph : {false, true}) {
            IndexCommonParam common;
            common.dim_ = 128;
            common.metric_ = metric;
            common.allocator_ = allocator;
            auto params = std::make_shared<IVFPartitionStrategyParameters>();
            params->use_route_graph = graph;
            IVFNearestPartition partition(8, common, params);
            auto vectors = fixtures::generate_vectors(128, 128, true, 95);
            auto data = Dataset::Make();
            data->Float32Vectors(vectors.data())->Dim(128)->NumElements(128)->Owner(false);
            partition.Train(data);
            InnerSearchParam search_param;
            search_param.scan_bucket_size = 4;
            Vector<RoutedBucket> routed(allocator.get());
            auto ids = partition.ClassifyDatasForSearch(vectors.data(), 2, search_param, nullptr);
            auto with_metadata =
                partition.ClassifyDatasForSearch(vectors.data(), 2, search_param, nullptr, &routed);
            REQUIRE(ids == with_metadata);
            REQUIRE(routed.size() == ids.size());
            for (uint64_t i = 0; i < ids.size(); ++i) {
                REQUIRE(routed[i].bucket_id == ids[i]);
                REQUIRE(routed[i].metric == metric);
                REQUIRE(routed[i].score_kind == (graph ? RoutedBucket::ScoreKind::MetricDistance
                                                       : RoutedBucket::ScoreKind::RankingKey));
                REQUIRE_FALSE(routed[i].query_centroid_ip.has_value());
            }
            Vector<float> centroid(128, allocator.get());
            for (BucketIdType b = 0; b < 8; ++b) {
                partition.GetCentroid(b, centroid);
                for (uint64_t i = 0; i < 8; ++i) {
                    const auto* query = vectors.data() + i * 128;
                    REQUIRE(partition.ComputeResidualCentroidIP(b, query, allocator.get()) ==
                            FP32ComputeIP(query, centroid.data(), 128));
                }
            }
        }
    }
}

TEST_CASE("IVF Nearest Partition Serialize Test", "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    int64_t dim = 128;
    int64_t bucket_count = 20;
    IndexCommonParam param;
    param.dim_ = 128;
    param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    param.allocator_ = allocator;
    IVFPartitionStrategyParametersPtr strategy_param =
        std::make_shared<IVFPartitionStrategyParameters>();
    auto partition = std::make_unique<IVFNearestPartition>(bucket_count, param, strategy_param);

    auto dataset = Dataset::Make();
    int64_t data_count = 1000L;
    auto vec = fixtures::generate_vectors(data_count, dim, true, 95);
    dataset->Float32Vectors(vec.data())->Dim(dim)->NumElements(data_count)->Owner(false);

    partition->Train(dataset);
    auto class_result = partition->ClassifyDatas(vec.data(), data_count, 1, nullptr);
    REQUIRE(class_result.size() == data_count);

    auto partition2 = std::make_unique<IVFNearestPartition>(bucket_count, param, strategy_param);
    test_serializion(*partition, *partition2);

    auto restored_class_result = partition2->ClassifyDatas(vec.data(), data_count, 1, nullptr);
    REQUIRE(restored_class_result == class_result);
}

TEST_CASE("IVF Nearest Partition Routing Statistics Test", "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto thread_pool = SafeThreadPool::FactoryDefaultThreadPool();
    std::vector<SafeThreadPoolPtr> pools{thread_pool, nullptr};
    int64_t dim = 128;
    int64_t bucket_count = 20;
    for (auto& tp : pools) {
        IndexCommonParam param;
        param.dim_ = dim;
        param.metric_ = MetricType::METRIC_TYPE_L2SQR;
        param.allocator_ = allocator;
        param.thread_pool_ = tp;

        IVFPartitionStrategyParametersPtr strategy_param =
            std::make_shared<IVFPartitionStrategyParameters>();
        auto partition = std::make_unique<IVFNearestPartition>(bucket_count, param, strategy_param);

        auto dataset = Dataset::Make();
        int64_t data_count = 1000L;
        auto vec = fixtures::generate_vectors(data_count, dim, true, 95);
        dataset->Float32Vectors(vec.data())->Dim(dim)->NumElements(data_count)->Owner(false);

        partition->Train(dataset);
        auto class_result = partition->ClassifyDatas(vec.data(), data_count, 1, nullptr);

        // The search path accumulates routing statistics through a non-null QueryContext. The
        // statistics parsing must produce the same bucket assignment and non-zero routing stats
        // (the parse now runs outside the reduce lock).
        SearchStatistics stats;
        QueryContext ctx;
        ctx.stats = &stats;
        auto stats_result = partition->ClassifyDatas(vec.data(), data_count, 1, &ctx);
        REQUIRE(stats_result == class_result);
        REQUIRE(stats.dist_cmp.load() > 0);
        auto dumped = JsonType::Parse(stats.Dump());
        REQUIRE(dumped["distance_evaluations_by_phase"]["routing"].GetUint64() > 0);
    }
}

namespace {

// KMeans sees exactly bucket_count distinct points, so initialization only permutes the
// centroids. Powers of two on separate axes keep L2 arithmetic exact, cosine centroids unit
// length, and every query-centroid dot product a single non-zero term free of cross-dimension
// BLAS/SIMD reassociation.
std::vector<float>
MakeAxisAlignedCentroidTrainingVectors(int64_t data_count, int64_t dim, BucketIdType bucket_count) {
    std::vector<float> vectors(static_cast<uint64_t>(data_count) * static_cast<uint64_t>(dim),
                               0.0F);
    for (int64_t i = 0; i < data_count; ++i) {
        const auto axis = i % bucket_count;
        vectors[static_cast<uint64_t>(i) * static_cast<uint64_t>(dim) + axis] =
            static_cast<float>(1 << (axis % 4));
    }
    return vectors;
}

// Exercise different norms, signs and query directions, including exact ties. These queries
// are separate from the training points and retain exact bucket-ID checks.
std::vector<float>
MakeCentroidScanQueries(int64_t data_count,
                        int64_t dim,
                        BucketIdType bucket_count,
                        BucketIdType buckets_per_data) {
    std::vector<float> queries(static_cast<uint64_t>(data_count) * static_cast<uint64_t>(dim),
                               0.0F);
    for (int64_t i = 1; i < data_count; ++i) {
        const auto scale = static_cast<float>(1 + i / bucket_count);
        for (int64_t j = 0; j < buckets_per_data; ++j) {
            queries[static_cast<uint64_t>(i) * static_cast<uint64_t>(dim) +
                    (i + j) % bucket_count] =
                scale * static_cast<float>(j + 1) * (i % 2 == 0 ? 0.25F : -0.25F);
        }
    }
    return queries;
}

double
ComputeScanRoutingKey(const float* query, const float* centroid, float centroid_norm, int64_t dim) {
    double dot = 0.0;
    for (int64_t d = 0; d < dim; ++d) {
        dot += static_cast<double>(query[d]) * static_cast<double>(centroid[d]);
    }
    return static_cast<double>(centroid_norm) - dot;
}

// Verify dense multi-dimensional batch routing agrees with the single-batch scan up to FP32
// BLAS reassociation (e.g. M=1 SGEMV vs M>1 SGEMM microkernels can flip centroids tied within
// a few ULPs without indicating a batching or indexing defect).
void
RequireEquivalentScanBatchRouting(IVFNearestPartition& partition,
                                  const std::vector<float>& queries,
                                  int64_t data_count,
                                  int64_t dim,
                                  BucketIdType bucket_count,
                                  BucketIdType buckets_per_data,
                                  MetricType metric,
                                  const Vector<BucketIdType>& actual,
                                  const Vector<BucketIdType>& expected,
                                  Allocator* allocator) {
    REQUIRE(actual.size() == expected.size());
    REQUIRE(actual.size() ==
            static_cast<uint64_t>(data_count) * static_cast<uint64_t>(buckets_per_data));

    std::vector<std::vector<float>> centroids;
    centroids.reserve(static_cast<uint64_t>(bucket_count));
    std::vector<float> norms(static_cast<uint64_t>(bucket_count), 1.0F);
    Vector<float> centroid(dim, allocator);
    for (BucketIdType b = 0; b < bucket_count; ++b) {
        partition.GetCentroid(b, centroid);
        if (metric == MetricType::METRIC_TYPE_L2SQR) {
            norms[static_cast<uint64_t>(b)] =
                FP32ComputeIP(centroid.data(), centroid.data(), dim) / 2.0F;
        }
        centroids.emplace_back(centroid.begin(), centroid.end());
    }

    Vector<float> normalized_query(dim, allocator);
    for (int64_t i = 0; i < data_count; ++i) {
        const auto* query = queries.data() + static_cast<uint64_t>(i) * static_cast<uint64_t>(dim);
        if (metric == MetricType::METRIC_TYPE_COSINE) {
            Normalize(query, normalized_query.data(), dim);
            query = normalized_query.data();
        }
        double prev_actual_key = -std::numeric_limits<double>::infinity();
        for (BucketIdType j = 0; j < buckets_per_data; ++j) {
            const uint64_t idx =
                static_cast<uint64_t>(i) * static_cast<uint64_t>(buckets_per_data) +
                static_cast<uint64_t>(j);
            const BucketIdType actual_bucket = actual[idx];
            const BucketIdType expected_bucket = expected[idx];
            CAPTURE(static_cast<int>(metric), i, j, actual_bucket, expected_bucket);
            REQUIRE(actual_bucket >= 0);
            REQUIRE(actual_bucket < bucket_count);
            REQUIRE(expected_bucket >= 0);
            REQUIRE(expected_bucket < bucket_count);
            for (BucketIdType prev = 0; prev < j; ++prev) {
                const uint64_t prev_idx =
                    static_cast<uint64_t>(i) * static_cast<uint64_t>(buckets_per_data) +
                    static_cast<uint64_t>(prev);
                REQUIRE(actual[prev_idx] != actual_bucket);
            }
            const double actual_key =
                ComputeScanRoutingKey(query,
                                      centroids[static_cast<uint64_t>(actual_bucket)].data(),
                                      norms[static_cast<uint64_t>(actual_bucket)],
                                      dim);
            const double expected_key =
                ComputeScanRoutingKey(query,
                                      centroids[static_cast<uint64_t>(expected_bucket)].data(),
                                      norms[static_cast<uint64_t>(expected_bucket)],
                                      dim);
            const double tolerance = 1e-5 * (1.0 + std::abs(expected_key));
            CAPTURE(actual_key, expected_key, tolerance);
            REQUIRE(std::abs(actual_key - expected_key) <= tolerance);
            if (j > 0) {
                const double mono_tolerance = 1e-5 * (1.0 + std::abs(prev_actual_key));
                REQUIRE(actual_key >= prev_actual_key - mono_tolerance);
            }
            prev_actual_key = actual_key;
        }
    }
}

}  // namespace

TEST_CASE("IVF Nearest Partition Centroid Scan Test", "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 16;
    constexpr int64_t data_count = 256;
    constexpr BucketIdType buckets_per_data = 4;
    const std::vector<MetricType> metrics{
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE};

    for (const auto metric : metrics) {
        IndexCommonParam common_param;
        common_param.dim_ = dim;
        common_param.metric_ = metric;
        common_param.allocator_ = allocator;

        auto strategy_param = std::make_shared<IVFPartitionStrategyParameters>();
        strategy_param->use_route_graph = false;
        auto partition =
            std::make_unique<IVFNearestPartition>(bucket_count, common_param, strategy_param);
        REQUIRE(partition->route_index_ptr_ == nullptr);

        const auto untrained_result =
            partition->ClassifyDatas(nullptr, 1, buckets_per_data, nullptr);
        REQUIRE(untrained_result == Vector<BucketIdType>(buckets_per_data,
                                                         static_cast<BucketIdType>(-1),
                                                         allocator.get()));
        auto untrained_restored =
            std::make_unique<IVFNearestPartition>(bucket_count, common_param, strategy_param);
        test_serializion(*partition, *untrained_restored);
        REQUIRE(untrained_restored->ClassifyDatas(nullptr, 1, buckets_per_data, nullptr) ==
                untrained_result);

        // Random centroids can produce near-ties that BLAS and the independent SIMD distance
        // oracle round differently, so use separated power-of-two axis centroids and independent
        // signed queries.
        auto vectors = MakeAxisAlignedCentroidTrainingVectors(data_count, dim, bucket_count);
        auto dataset = Dataset::Make();
        dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);
        partition->Train(dataset);
        REQUIRE(partition->route_index_ptr_ == nullptr);

        auto queries = MakeCentroidScanQueries(data_count, dim, bucket_count, buckets_per_data);
        auto actual =
            partition->ClassifyDatas(queries.data(), data_count, buckets_per_data, nullptr);
        REQUIRE(actual.size() == static_cast<uint64_t>(data_count * buckets_per_data));

        Vector<float> centroid(dim, allocator.get());
        Vector<float> normalized_query(dim, allocator.get());
        Vector<std::pair<float, BucketIdType>> expected(bucket_count, allocator.get());
        for (int64_t i = 0; i < data_count; ++i) {
            const auto* query = queries.data() + i * dim;
            if (metric == MetricType::METRIC_TYPE_COSINE) {
                Normalize(query, normalized_query.data(), dim);
                query = normalized_query.data();
            }
            for (BucketIdType b = 0; b < bucket_count; ++b) {
                partition->GetCentroid(b, centroid);
                float distance = 0.0F;
                if (metric == MetricType::METRIC_TYPE_L2SQR) {
                    distance = FP32ComputeL2Sqr(query, centroid.data(), dim);
                } else {
                    distance = 1.0F - FP32ComputeIP(query, centroid.data(), dim);
                }
                expected[b] = {distance, b};
            }
            std::sort(expected.begin(), expected.end());
            for (BucketIdType j = 0; j < buckets_per_data; ++j) {
                CAPTURE(static_cast<int>(metric), i, j);
                REQUIRE(actual[i * buckets_per_data + j] == expected[j].second);
            }
        }

        auto graph_config_param = std::make_shared<IVFPartitionStrategyParameters>();
        graph_config_param->use_route_graph = true;
        auto restored =
            std::make_unique<IVFNearestPartition>(bucket_count, common_param, graph_config_param);
        test_serializion(*partition, *restored);
        REQUIRE(restored->route_index_ptr_ == nullptr);
        REQUIRE(restored->ClassifyDatas(queries.data(), data_count, buckets_per_data, nullptr) ==
                actual);
    }
}

TEST_CASE("IVF Nearest Partition Centroid Scan Batches Test", "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto thread_pool = SafeThreadPool::FactoryDefaultThreadPool();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 16;
    constexpr int64_t data_count = 64;
    constexpr BucketIdType buckets_per_data = 4;
    const std::vector<MetricType> metrics{
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE};
    const std::vector<SafeThreadPoolPtr> pools{thread_pool, nullptr};
    const std::vector<uint64_t> dots_buffer_sizes_bytes{
        1,
        static_cast<uint64_t>(bucket_count) * sizeof(float) * 3,
        static_cast<uint64_t>(bucket_count) * sizeof(float) * 5};

    for (const auto metric : metrics) {
        for (const auto& pool : pools) {
            IndexCommonParam common_param;
            common_param.dim_ = dim;
            common_param.metric_ = metric;
            common_param.allocator_ = allocator;
            common_param.thread_pool_ = pool;

            auto strategy_param = std::make_shared<IVFPartitionStrategyParameters>();
            strategy_param->use_route_graph = false;

            // Exact bucket-ID ordering check: separated axis-aligned centroids avoid BLAS
            // batch-shape reassociation (e.g. M=1 SGEMV vs M>1 SGEMM) on near-ties while still
            // exercising exact ties, row offsets, tail batches, and parallel reduction.
            {
                auto partition = std::make_unique<IVFNearestPartition>(
                    bucket_count, common_param, strategy_param);
                auto training_vectors =
                    MakeAxisAlignedCentroidTrainingVectors(data_count, dim, bucket_count);
                auto dataset = Dataset::Make();
                dataset->Float32Vectors(training_vectors.data())
                    ->Dim(dim)
                    ->NumElements(data_count)
                    ->Owner(false);
                partition->Train(dataset);

                auto queries =
                    MakeCentroidScanQueries(data_count, dim, bucket_count, buckets_per_data);
                const auto expected =
                    partition->ClassifyDatas(queries.data(), data_count, buckets_per_data, nullptr);

                for (const auto dots_buffer_size_bytes : dots_buffer_sizes_bytes) {
                    SearchStatistics stats;
                    QueryContext ctx;
                    ctx.stats = &stats;
                    const auto actual =
                        IVFNearestPartitionTestAccess::ClassifyDatasByScan(*partition,
                                                                           queries.data(),
                                                                           data_count,
                                                                           buckets_per_data,
                                                                           &ctx,
                                                                           dots_buffer_size_bytes);
                    CAPTURE(static_cast<int>(metric), pool != nullptr, dots_buffer_size_bytes);
                    REQUIRE(actual == expected);

                    const uint64_t distance_evaluations =
                        static_cast<uint64_t>(data_count) * bucket_count;
                    REQUIRE(stats.dist_cmp.load() == distance_evaluations);
                    const auto dumped = JsonType::Parse(stats.Dump());
                    REQUIRE(dumped["distance_evaluations_by_phase"]["routing"].GetUint64() ==
                            distance_evaluations);
                }
            }

            // Dense multi-dimensional check: exercise full-dim SGEMM accumulation across batch
            // sizes and verify rank-by-rank routing scores stay within FP32 rounding tolerance.
            {
                auto partition = std::make_unique<IVFNearestPartition>(
                    bucket_count, common_param, strategy_param);
                auto vectors = fixtures::generate_vectors(data_count, dim, true, 95);
                auto dataset = Dataset::Make();
                dataset->Float32Vectors(vectors.data())
                    ->Dim(dim)
                    ->NumElements(data_count)
                    ->Owner(false);
                partition->Train(dataset);

                const auto expected =
                    partition->ClassifyDatas(vectors.data(), data_count, buckets_per_data, nullptr);

                for (const auto dots_buffer_size_bytes : dots_buffer_sizes_bytes) {
                    SearchStatistics stats;
                    QueryContext ctx;
                    ctx.stats = &stats;
                    const auto actual =
                        IVFNearestPartitionTestAccess::ClassifyDatasByScan(*partition,
                                                                           vectors.data(),
                                                                           data_count,
                                                                           buckets_per_data,
                                                                           &ctx,
                                                                           dots_buffer_size_bytes);
                    CAPTURE(static_cast<int>(metric), pool != nullptr, dots_buffer_size_bytes);
                    RequireEquivalentScanBatchRouting(*partition,
                                                      vectors,
                                                      data_count,
                                                      dim,
                                                      bucket_count,
                                                      buckets_per_data,
                                                      metric,
                                                      actual,
                                                      expected,
                                                      allocator.get());

                    const uint64_t distance_evaluations =
                        static_cast<uint64_t>(data_count) * bucket_count;
                    REQUIRE(stats.dist_cmp.load() == distance_evaluations);
                    const auto dumped = JsonType::Parse(stats.Dump());
                    REQUIRE(dumped["distance_evaluations_by_phase"]["routing"].GetUint64() ==
                            distance_evaluations);
                }
            }
        }
    }
}

TEST_CASE("IVF Nearest Partition Route Graph Layout Cross Config Test",
          "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 16;
    constexpr int64_t data_count = 256;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = allocator;

    auto graph_param = std::make_shared<IVFPartitionStrategyParameters>();
    graph_param->use_route_graph = true;
    auto graph_partition =
        std::make_unique<IVFNearestPartition>(bucket_count, common_param, graph_param);

    auto vectors = fixtures::generate_vectors(data_count, dim, true, 95);
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);
    graph_partition->Train(dataset);
    auto expected = graph_partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);

    auto scan_config_param = std::make_shared<IVFPartitionStrategyParameters>();
    scan_config_param->use_route_graph = false;
    auto restored =
        std::make_unique<IVFNearestPartition>(bucket_count, common_param, scan_config_param);
    REQUIRE(restored->route_index_ptr_ == nullptr);
    test_serializion(*graph_partition, *restored);
    REQUIRE(restored->route_index_ptr_ != nullptr);
    REQUIRE(restored->ClassifyDatas(vectors.data(), data_count, 1, nullptr) == expected);
}

namespace {

std::vector<std::vector<float>>
GatherCentroids(IVFNearestPartition& partition,
                BucketIdType bucket_count,
                int64_t dim,
                Allocator* allocator) {
    std::vector<std::vector<float>> centroids;
    Vector<float> centroid(dim, allocator);
    for (BucketIdType b = 0; b < bucket_count; ++b) {
        partition.GetCentroid(b, centroid);
        centroids.emplace_back(centroid.begin(), centroid.end());
    }
    return centroids;
}

/// Checks a build-time assignment against the centroids it was made from.
///
/// Not by comparing bucket ids. Two trained centroids can coincide, because
/// k-means may seed two into one cluster and leave another empty, and then
/// which of the pair a point is assigned to is a genuine tie that the device
/// and the host are each free to break their own way. What holds whatever ran is
/// that the offered assignment is no further from its centroid than the host's.
///
/// `host_is_exact` says whether the host path this was compared against compares
/// against every centroid, which the scan layout does and the route graph does
/// not: that one searches with ef_search 10 and is approximate once buckets_count
/// is past a few dozen. Only where the host is exact may either label be required
/// to name the nearest centroid outright, and requiring it of `on_device`
/// regardless would fail in a build with no device, where `on_device` is the
/// host's answer.
///
/// Squared L2 to the normalised query is the right reference for cosine too:
/// the host routing key there is `1 - <x, c>` over normalised centroids, and
/// the two differ by a positive constant factor.
void
RequireSameRouting(const std::vector<std::vector<float>>& centroids,
                   const std::vector<float>& queries,
                   int64_t count,
                   int64_t dim,
                   const Vector<BucketIdType>& on_device,
                   const Vector<BucketIdType>& on_host,
                   bool cosine,
                   bool host_is_exact) {
    std::vector<float> unit(dim);
    for (int64_t i = 0; i < count; ++i) {
        const float* query = queries.data() + i * dim;
        if (cosine) {
            Normalize(query, unit.data(), dim);
            query = unit.data();
        }
        float best = std::numeric_limits<float>::max();
        for (const auto& centroid : centroids) {
            best = std::min(best, FP32ComputeL2Sqr(query, centroid.data(), dim));
        }
        const float tolerance = 1e-3F * (1.0F + best);
        // Both are checked before either indexes the centroid set: the host's
        // label is the reference the next assertion reads, and an untrained
        // partition returns INVALID_BUCKET_ID, which would index it at -1.
        REQUIRE(on_device[i] >= 0);
        REQUIRE(on_device[i] < static_cast<BucketIdType>(centroids.size()));
        REQUIRE(on_host[i] >= 0);
        REQUIRE(on_host[i] < static_cast<BucketIdType>(centroids.size()));
        const float device_distance = FP32ComputeL2Sqr(query, centroids[on_device[i]].data(), dim);
        const float host_distance = FP32ComputeL2Sqr(query, centroids[on_host[i]].data(), dim);
        REQUIRE(device_distance <= host_distance + tolerance);
        if (host_is_exact) {
            REQUIRE(host_distance <= best + tolerance);
            REQUIRE(device_distance <= best + tolerance);
        }
    }
}

}  // namespace

TEST_CASE("IVF Nearest Partition GPU Build Fallback Test", "[ut][IVFNearestPartition]") {
    // Asking for the CUDA backend must not change what the partition returns.
    // Where there is no device, or the backend is compiled out, the build-time
    // assignment falls back to the host path and has to produce the same
    // buckets; where there is one, this compares the two paths directly.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 16;
    constexpr int64_t per_cluster = 16;
    constexpr int64_t data_count = bucket_count * per_cluster;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = allocator;

    // Well separated clusters, so which centroid is nearest does not turn on
    // how the distance was reassociated and the two paths must agree exactly.
    std::vector<float> vectors(data_count * dim, 0.0F);
    for (int64_t i = 0; i < data_count; ++i) {
        const int64_t cluster = i / per_cluster;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = (j == cluster % dim ? 100.0F : 0.0F) +
                                   static_cast<float>((i * 31 + j) % 7) * 0.001F;
        }
    }
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);

    auto param = std::make_shared<IVFPartitionStrategyParameters>();
    param->use_route_graph = false;
    auto partition = std::make_unique<IVFNearestPartition>(bucket_count, common_param, param);
    partition->Train(dataset);

    const auto on_host = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);

    // The same trained partition, asked to use the device. The threshold has to
    // come down as well: the calibrated default keeps a problem this small on
    // the CPU whatever the flag says.
    param->enable_gpu_build = true;
    param->gpu_min_work_threshold = 1;
    const auto on_device = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);

    const auto centroids = GatherCentroids(*partition, bucket_count, dim, allocator.get());
    RequireSameRouting(centroids, vectors, data_count, dim, on_device, on_host, false, true);

    // Search never reaches the device, whatever the flag says: it routes one
    // query at a time, which is the shape the graph and scan paths are for.
    //
    // Comparing buckets would not show that, because the device would name the
    // same ones. What only the host path does is count its distance
    // evaluations, so a run that came back with routing statistics is a run that
    // stayed on the host.
    //
    // One bucket per query, which is the shape the device pass accepts; asking
    // for several is refused for its own reasons and would prove nothing here.
    InnerSearchParam search_param;
    search_param.scan_bucket_size = 1;
    SearchStatistics stats;
    QueryContext search_ctx;
    search_ctx.stats = &stats;
    const auto searched =
        partition->ClassifyDatasForSearch(vectors.data(), 1, search_param, &search_ctx);
    REQUIRE(searched.size() == search_param.scan_bucket_size);
    REQUIRE(searched[0] == on_host[0]);
    REQUIRE(stats.dist_cmp.load() > 0);
}

TEST_CASE("IVF Nearest Partition GPU Build Leaves Inner Product On The Host",
          "[ut][IVFNearestPartition]") {
    // The device pass minimises squared L2. Inner product orders buckets by the
    // dot alone, which disagrees wherever centroid norms differ, so that metric
    // has to stay on the host even with the backend switched on.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 8;
    constexpr int64_t data_count = 200;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.allocator_ = allocator;

    auto param = std::make_shared<IVFPartitionStrategyParameters>();
    param->use_route_graph = false;
    auto partition = std::make_unique<IVFNearestPartition>(bucket_count, common_param, param);

    auto vectors = fixtures::generate_vectors(data_count, dim, false, 71);
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);
    partition->Train(dataset);

    const auto on_host = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);
    param->enable_gpu_build = true;
    param->gpu_min_work_threshold = 1;
    REQUIRE(partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr) == on_host);
}

TEST_CASE("IVF Nearest Partition GPU Build Route Graph Layout Test", "[ut][IVFNearestPartition]") {
    // With a routing graph the centroids live inside it rather than in
    // centroids_, so the device path has to gather them out before it can run.
    // The scan layout above never exercises that gather.
    //
    // At 16 centroids the graph search reaches all of them, so the host and the
    // device agree on every vector here. What that difference looks like at a
    // size where the search is not nearly exhaustive is the case below.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 16;
    constexpr int64_t per_cluster = 16;
    constexpr int64_t data_count = bucket_count * per_cluster;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = allocator;

    std::vector<float> vectors(data_count * dim, 0.0F);
    for (int64_t i = 0; i < data_count; ++i) {
        const int64_t cluster = i / per_cluster;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = (j == cluster % dim ? 100.0F : 0.0F) +
                                   static_cast<float>((i * 31 + j) % 7) * 0.001F;
        }
    }
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);

    auto param = std::make_shared<IVFPartitionStrategyParameters>();
    param->use_route_graph = true;
    auto partition = std::make_unique<IVFNearestPartition>(bucket_count, common_param, param);
    partition->Train(dataset);
    REQUIRE(partition->route_index_ptr_ != nullptr);

    const auto on_host = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);
    param->enable_gpu_build = true;
    param->gpu_min_work_threshold = 1;
    const auto on_device = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);

    // GetCentroid reads the graph as well, so this also shows the gather read
    // the centroids the graph actually holds.
    const auto centroids = GatherCentroids(*partition, bucket_count, dim, allocator.get());
    RequireSameRouting(
        centroids, vectors, data_count, dim, on_device, on_host, false, /*host_is_exact=*/false);
}

TEST_CASE("IVF Nearest Partition GPU Build Assigns No Worse Than The Route Graph",
          "[ut][IVFNearestPartition]") {
    // The routing graph is searched with ef_search 10. Once buckets_count is
    // past a few dozen that search stops being nearly exhaustive, so the host's
    // build-time assignment is approximate while the device compares against
    // every centroid. Measured on 20000 random vectors of 64 dimensions, the two
    // placed roughly 10% of vectors differently at 256 centroids and 12% at 1000,
    // the device naming the nearer one every time. The shares move a little
    // between runs, because Train seeds the clustering from random_device.
    //
    // So what is asserted is a direction, not an equality: no vector further
    // from its centroid than the host put it, and no worse on average. Without a
    // device both arms are the host path and the two are equal, so this passes
    // without discriminating, as every case here that needs one does.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 256;
    constexpr int64_t data_count = 8000;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = allocator;

    auto vectors = fixtures::generate_vectors(data_count, dim, true, 131);
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);

    auto param = std::make_shared<IVFPartitionStrategyParameters>();
    param->use_route_graph = true;
    auto partition = std::make_unique<IVFNearestPartition>(bucket_count, common_param, param);
    partition->Train(dataset);

    const auto on_host = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);
    param->enable_gpu_build = true;
    param->gpu_min_work_threshold = 1;
    const auto on_device = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);

    const auto centroids = GatherCentroids(*partition, bucket_count, dim, allocator.get());
    RequireSameRouting(
        centroids, vectors, data_count, dim, on_device, on_host, false, /*host_is_exact=*/false);

    double host_total = 0.0;
    double device_total = 0.0;
    for (int64_t i = 0; i < data_count; ++i) {
        const float* query = vectors.data() + i * dim;
        host_total += FP32ComputeL2Sqr(query, centroids[on_host[i]].data(), dim);
        device_total += FP32ComputeL2Sqr(query, centroids[on_device[i]].data(), dim);
    }
    REQUIRE(device_total <= host_total * (1.0 + 1e-6));
}

TEST_CASE("IVF Nearest Partition GPU Build Cosine Test", "[ut][IVFNearestPartition]") {
    // Cosine is the second metric the device path accepts. It agrees with
    // squared L2 only because the centroids are normalised during training, so
    // the norm term is the same for all of them; this pins that.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 16;
    constexpr int64_t per_cluster = 16;
    constexpr int64_t data_count = bucket_count * per_cluster;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_COSINE;
    common_param.allocator_ = allocator;

    // Directions far apart, and lengths differing by half within a direction.
    //
    // The spread has to stay well under the gap between directions. Training
    // clusters the raw vectors by squared L2 and only normalises the centroids
    // afterwards, so a wider spread splits one direction into two clusters
    // whose centroids coincide once normalised, and which of the two a point is
    // assigned to is then a genuine tie rather than anything to assert on.
    std::vector<float> vectors(data_count * dim, 0.0F);
    for (int64_t i = 0; i < data_count; ++i) {
        const int64_t cluster = i / per_cluster;
        const float scale =
            1.0F + 0.5F * static_cast<float>(i % per_cluster) / static_cast<float>(per_cluster - 1);
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = (j == cluster % dim ? 1.0F : 0.001F) * scale;
        }
    }
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);

    auto param = std::make_shared<IVFPartitionStrategyParameters>();
    param->use_route_graph = false;
    auto partition = std::make_unique<IVFNearestPartition>(bucket_count, common_param, param);
    partition->Train(dataset);

    const auto on_host = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);
    param->enable_gpu_build = true;
    param->gpu_min_work_threshold = 1;
    const auto on_device = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);

    const auto centroids = GatherCentroids(*partition, bucket_count, dim, allocator.get());
    RequireSameRouting(centroids, vectors, data_count, dim, on_device, on_host, true, true);
}

TEST_CASE("IVF Nearest Partition GPU Build Rejects An Absent Device", "[ut][IVFNearestPartition]") {
    // Naming a device the machine does not have keeps the build on the host
    // rather than quietly using a different card. This holds on any machine:
    // where there is no CUDA at all the same fallback runs one step earlier.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 16;
    constexpr BucketIdType bucket_count = 8;
    constexpr int64_t data_count = 128;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = allocator;

    auto vectors = fixtures::generate_vectors(data_count, dim, true, 83);
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);

    auto param = std::make_shared<IVFPartitionStrategyParameters>();
    param->use_route_graph = false;
    auto partition = std::make_unique<IVFNearestPartition>(bucket_count, common_param, param);
    partition->Train(dataset);

    const auto on_host = partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr);
    param->enable_gpu_build = true;
    param->gpu_min_work_threshold = 1;
    param->gpu_device_id = 4096;
    REQUIRE(partition->ClassifyDatas(vectors.data(), data_count, 1, nullptr) == on_host);
}

TEST_CASE("IVF Nearest Partition GPU Build Declines What It Does Not Compute",
          "[ut][IVFNearestPartition]") {
    // Two cases the device pass does not answer, both of which have to reach
    // the host path unchanged rather than be refused outright. Neither needs a
    // device to observe, so they hold in both build configurations.
    //
    // What they return is the host's answer either way, so the trace is the only
    // place the reason is observable, and a caller who turned the backend on and
    // saw no change has nothing else to read.
    vsag::testing::CapturingLogger capture;
    const vsag::testing::ScopedLogger installed(&capture);
    const auto traced = [&capture](const std::string& reason) {
        return std::any_of(
            capture.lines.begin(), capture.lines.end(), [&reason](const std::string& line) {
                return line.find("IVFNearestPartition::ClassifyDatas") != std::string::npos and
                       line.find(reason) != std::string::npos;
            });
    };
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 16;
    constexpr BucketIdType bucket_count = 8;
    constexpr int64_t data_count = 128;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = allocator;

    auto vectors = fixtures::generate_vectors(data_count, dim, true, 91);
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);

    auto param = std::make_shared<IVFPartitionStrategyParameters>();
    param->use_route_graph = false;
    param->enable_gpu_build = true;
    param->gpu_min_work_threshold = 1;

    // Untrained: there are no centroids to read, so every slot stays invalid
    // rather than the pass being handed uninitialised storage.
    auto untrained = std::make_unique<IVFNearestPartition>(bucket_count, common_param, param);
    const auto before_training = untrained->ClassifyDatas(vectors.data(), data_count, 1, nullptr);
    REQUIRE(before_training.size() == data_count);
    REQUIRE(std::all_of(before_training.begin(), before_training.end(), [](BucketIdType b) {
        return b == static_cast<BucketIdType>(-1);
    }));
    REQUIRE(traced("the partition is not trained"));

    // More than one bucket per vector is a nearest-k question, which the host
    // routing answers and the device pass does not.
    auto partition = std::make_unique<IVFNearestPartition>(bucket_count, common_param, param);
    partition->Train(dataset);
    constexpr BucketIdType buckets_per_data = 3;
    capture.lines.clear();
    const auto many =
        partition->ClassifyDatas(vectors.data(), data_count, buckets_per_data, nullptr);
    REQUIRE(many.size() == data_count * buckets_per_data);
    REQUIRE(traced("asks for more than one bucket per vector"));

    // And with the backend off there is nothing to explain, so nothing is said.
    param->enable_gpu_build = false;
    capture.lines.clear();
    REQUIRE(partition->ClassifyDatas(vectors.data(), data_count, buckets_per_data, nullptr) ==
            many);
    REQUIRE_FALSE(traced("bucket per vector"));
}

TEST_CASE("IVF Nearest Partition GPU Build Serializes Unchanged", "[ut][IVFNearestPartition]") {
    // The four GPU settings decide how the centroids are computed, not what the
    // index looks like afterwards. None of them is written, so a partition
    // trained with the backend on has to load into a reader that knows nothing
    // about it and route the same way.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 32;
    constexpr BucketIdType bucket_count = 16;
    constexpr int64_t per_cluster = 16;
    constexpr int64_t data_count = bucket_count * per_cluster;

    IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = allocator;

    std::vector<float> vectors(data_count * dim, 0.0F);
    for (int64_t i = 0; i < data_count; ++i) {
        const int64_t cluster = i / per_cluster;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = (j == cluster % dim ? 100.0F : 0.0F) +
                                   static_cast<float>((i * 31 + j) % 7) * 0.001F;
        }
    }
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vectors.data())->Dim(dim)->NumElements(data_count)->Owner(false);

    auto gpu_param = std::make_shared<IVFPartitionStrategyParameters>();
    gpu_param->use_route_graph = false;
    gpu_param->enable_gpu_build = true;
    gpu_param->gpu_min_work_threshold = 1;
    auto trained = std::make_unique<IVFNearestPartition>(bucket_count, common_param, gpu_param);
    trained->Train(dataset);
    const auto before = trained->ClassifyDatas(vectors.data(), data_count, 1, nullptr);

    // The reader is configured without any GPU setting at all.
    auto host_param = std::make_shared<IVFPartitionStrategyParameters>();
    host_param->use_route_graph = false;
    auto restored = std::make_unique<IVFNearestPartition>(bucket_count, common_param, host_param);
    test_serializion(*trained, *restored);
    REQUIRE(restored->ClassifyDatas(vectors.data(), data_count, 1, nullptr) == before);

    // The bytes a partition writes do not depend on the settings either: the
    // same trained state, serialized twice with the settings on and off, is
    // identical.
    auto to_string = [](IVFNearestPartition& partition) {
        std::stringstream ss;
        vsag::IOStreamWriter writer(ss);
        partition.Serialize(writer);
        return ss.str();
    };
    const auto with_settings = to_string(*trained);
    gpu_param->enable_gpu_build = false;
    gpu_param->gpu_min_work_threshold = 0;
    REQUIRE(to_string(*trained) == with_settings);
}

TEST_CASE("IVF Nearest Partition balanced_kmeans balances the Build buckets",
          "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 16;
    constexpr BucketIdType bucket_count = 23;
    constexpr int64_t data_count = 1000;  // 23 * 43 + 11
    const auto metric = GENERATE(
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE);
    const bool use_route_graph = GENERATE(true, false);
    CAPTURE(static_cast<int>(metric), use_route_graph);

    IndexCommonParam param;
    param.dim_ = dim;
    param.metric_ = metric;
    param.allocator_ = allocator;
    param.thread_pool_ = SafeThreadPool::FactoryDefaultThreadPool();
    auto strategy_param = std::make_shared<IVFPartitionStrategyParameters>();
    strategy_param->partition_train_type = IVFNearestPartitionTrainerType::BalancedKMeansTrainer;
    strategy_param->use_route_graph = use_route_graph;
    strategy_param->kmeans_iter_count = 8;
    IVFNearestPartition partition(bucket_count, param, strategy_param);
    // The sizes are shared by all vectors, so IVF passes a Build in one call.
    REQUIRE(partition.GetTrainingCapabilities().assigns_build_jointly);

    // A third of the vectors are copies of one vector, which plain k-means keeps together.
    auto vec = fixtures::generate_vectors(data_count, dim, false, 47);
    for (int64_t i = 1; i < data_count / 3; ++i) {
        std::copy_n(vec.data(), dim, vec.data() + i * dim);
    }
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vec.data())->Dim(dim)->NumElements(data_count)->Owner(false);
    partition.Train(dataset);
    REQUIRE(partition.is_trained_);

    if (metric == MetricType::METRIC_TYPE_COSINE) {
        // Cosine centroids are normalized exactly as on the kmeans path.
        Vector<float> centroid(dim, allocator.get());
        for (BucketIdType b = 0; b < bucket_count; ++b) {
            partition.GetCentroid(b, centroid);
            REQUIRE(std::abs(FP32ComputeIP(centroid.data(), centroid.data(), dim) - 1.0F) < 1e-4F);
        }
    }

    auto require_balanced = [&](const Vector<BucketIdType>& buckets) {
        REQUIRE(buckets.size() == data_count);
        std::vector<int64_t> sizes(bucket_count, 0);
        for (const auto bucket : buckets) {
            REQUIRE(bucket >= 0);
            REQUIRE(bucket < bucket_count);
            ++sizes[bucket];
        }
        int64_t larger = 0;
        for (const auto size : sizes) {
            REQUIRE((size == 43 or size == 44));
            larger += size == 44 ? 1 : 0;
        }
        REQUIRE(larger == 11);
    };

    // A Build assigns the vectors to the trained centroids under exact sizes.
    auto buckets = partition.ClassifyDatasForBuild(vec.data(), data_count, 1);
    require_balanced(buckets);

    // Residual codes are trained on that same assignment, so the residuals a Build
    // encodes are the ones the codes were trained on, and on the nearest buckets, where
    // Add puts a vector.
    const auto nearest = partition.ClassifyDatas(vec.data(), data_count, 1, nullptr);
    const auto for_train = partition.ClassifyDatasForTrain(vec.data(), data_count);
    REQUIRE(for_train.size() == 2 * data_count);
    int64_t moved = 0;
    for (int64_t i = 0; i < data_count; ++i) {
        REQUIRE(for_train[2 * i] == buckets[i]);
        REQUIRE(for_train[2 * i + 1] == nearest[i]);
        moved += buckets[i] != nearest[i] ? 1 : 0;
    }
    REQUIRE(moved > 0);
    Vector<float> residuals(allocator.get());
    REQUIRE(partition.ResidualsForTrain(vec.data(), data_count, residuals) == data_count + moved);
    REQUIRE(residuals.size() == (data_count + moved) * dim);

    // With two buckets per vector the first copies are the balanced ones and the second
    // copies go to another bucket.
    auto two = partition.ClassifyDatasForBuild(vec.data(), data_count, 2);
    REQUIRE(two.size() == 2 * data_count);
    for (int64_t i = 0; i < data_count; ++i) {
        REQUIRE(two[2 * i] == buckets[i]);
        REQUIRE(two[2 * i + 1] != two[2 * i]);
    }

    // More copies than buckets: the copies left without a bucket are marked invalid, as
    // ClassifyDatas marks them, and never name bucket 0.
    constexpr BucketIdType too_many = bucket_count + 7;
    auto over = partition.ClassifyDatasForBuild(vec.data(), data_count, too_many);
    REQUIRE(over.size() == data_count * too_many);
    for (int64_t i = 0; i < data_count; ++i) {
        const auto* row = over.data() + i * too_many;
        REQUIRE(row[0] == buckets[i]);
        std::vector<BucketIdType> valid;
        for (BucketIdType j = 0; j < too_many; ++j) {
            if (row[j] != static_cast<BucketIdType>(-1)) {
                valid.push_back(row[j]);
            }
        }
        REQUIRE(valid.size() == bucket_count);
        std::sort(valid.begin(), valid.end());
        REQUIRE(std::adjacent_find(valid.begin(), valid.end()) == valid.end());
    }

    // A Build into the trained partition may bring fewer vectors than buckets: every
    // vector then gets a bucket of its own.
    constexpr int64_t few = 9;
    const float* distinct_rows = vec.data() + (data_count / 2) * dim;
    auto own = partition.ClassifyDatasForBuild(distinct_rows, few, 1);
    REQUIRE(own.size() == few);
    std::vector<BucketIdType> sorted_own(own.begin(), own.end());
    std::sort(sorted_own.begin(), sorted_own.end());
    REQUIRE(std::adjacent_find(sorted_own.begin(), sorted_own.end()) == sorted_own.end());

    // Vectors added later are routed to their nearest bucket.
    auto routed = partition.ClassifyDatas(vec.data(), data_count, 1, nullptr);
    REQUIRE(routed.size() == data_count);
}

TEST_CASE("IVF Nearest Partition kmeans Build buckets are routed as before",
          "[ut][IVFNearestPartition]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr int64_t dim = 16;
    constexpr BucketIdType bucket_count = 10;
    constexpr int64_t data_count = 500;
    IndexCommonParam param;
    param.dim_ = dim;
    param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    param.allocator_ = allocator;
    auto strategy_param = std::make_shared<IVFPartitionStrategyParameters>();
    strategy_param->partition_train_type = GENERATE(IVFNearestPartitionTrainerType::KMeansTrainer,
                                                    IVFNearestPartitionTrainerType::RandomTrainer,
                                                    IVFNearestPartitionTrainerType::EMeansTrainer);
    IVFNearestPartition partition(bucket_count, param, strategy_param);
    // Every vector is placed on its own, so IVF may classify a Build in blocks (FP16/BF16).
    REQUIRE_FALSE(partition.GetTrainingCapabilities().assigns_build_jointly);
    auto vec = fixtures::generate_vectors(data_count, dim, false, 53);
    auto dataset = Dataset::Make();
    dataset->Float32Vectors(vec.data())->Dim(dim)->NumElements(data_count)->Owner(false);
    partition.Train(dataset);
    const auto nearest = partition.ClassifyDatas(vec.data(), data_count, 1, nullptr);
    REQUIRE(partition.ClassifyDatasForBuild(vec.data(), data_count, 1) == nearest);
    REQUIRE(partition.ClassifyDatasForTrain(vec.data(), data_count) == nearest);
}
