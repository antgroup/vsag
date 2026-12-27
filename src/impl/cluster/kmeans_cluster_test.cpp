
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

#include "kmeans_cluster.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <stdexcept>
#include <string>
#include <utility>

#include "gpu/cuda_backend.h"
#include "gpu/gpu_plan.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/logger/capturing_logger_test.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "typed_kmeans_input.h"
#include "unittest.h"
#include "vsag/logger.h"
#include "vsag/options.h"
#include "vsag_exception.h"
std::vector<float>
GenerateDataset(int32_t k, int32_t dim, uint64_t count, std::vector<int>& labels) {
    std::vector<float> result(dim * count);
    labels.clear();
    labels.resize(k, 0);

    auto centroids = fixtures::generate_vectors(k, dim, /*normalize=*/true, /*seed=*/315);

    for (int64_t i = 0; i < count; ++i) {
        auto label = random() % k;
        for (int64_t j = 0; j < dim; ++j) {
            result[i * dim + j] = centroids[label * dim + j] + /*bias*/ 0.00001F;
        }
        labels[label]++;
    }
    std::sort(labels.begin(), labels.end());
    return result;
}

TEST_CASE("Kmeans Basic Test", "[ut][KMeansCluster]") {
    std::vector<int> labels;
    int32_t k = 10;
    int32_t dim = 3;
    uint64_t count = 2000;
    auto datas = GenerateDataset(k, dim, count, labels);

    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    std::vector<int> new_labels(k);
    vsag::KMeansCluster cluster(dim, allocator.get());
    int iter = 0;
    while (iter < 500) {
        iter += 25;
        std::fill(new_labels.begin(), new_labels.end(), 0);
        auto pos = cluster.Run(k, datas.data(), count, iter, nullptr, false);
        for (int i = 0; i < count; ++i) {
            new_labels[pos[i]]++;
        }
        std::sort(new_labels.begin(), new_labels.end());
        if (new_labels[0] != 0) {
            for (int i = 0; i < k; ++i) {
                REQUIRE(new_labels[i] == labels[i]);
            }
            break;
        }
    }
}

// Exercises the centroid-assignment path with shape parameters that meet the
// AMX-BF16 fast-path thresholds in `find_nearest_one_with_blas` (k >= 16,
// dim >= 32, query batches >= 16).  On hosts without AMX-BF16 support, the
// kernel returns false and the SGEMM path is used; either way the test
// verifies KMeans converges to the cluster sizes implied by the synthetic
// dataset.
TEST_CASE("Kmeans Larger Dim (AMX BF16 path)", "[ut][KMeansCluster]") {
    std::vector<int> labels;
    int32_t k = 32;
    int32_t dim = 128;
    uint64_t count = 3000;
    auto datas = GenerateDataset(k, dim, count, labels);

    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    std::vector<int> new_labels(k);
    vsag::KMeansCluster cluster(dim, allocator.get());
    int iter = 0;
    bool converged = false;
    while (iter < 500) {
        iter += 25;
        std::fill(new_labels.begin(), new_labels.end(), 0);
        auto pos = cluster.Run(k, datas.data(), count, iter, nullptr, false);
        for (uint64_t i = 0; i < count; ++i) {
            new_labels[pos[i]]++;
        }
        std::sort(new_labels.begin(), new_labels.end());
        if (new_labels[0] != 0) {
            for (int i = 0; i < k; ++i) {
                REQUIRE(new_labels[i] == labels[i]);
            }
            converged = true;
            break;
        }
    }
    REQUIRE(converged);
}

TEST_CASE("Kmeans seeded fixed-order reduction is reproducible", "[ut][KMeansCluster]") {
    constexpr uint32_t k = 8;
    constexpr int32_t dim = 17;
    constexpr uint64_t count = 4097;
    std::vector<float> data(count * dim);
    for (uint64_t i = 0; i < count; ++i) {
        for (int32_t d = 0; d < dim; ++d) {
            data[i * dim + d] =
                static_cast<float>(i % k) * 5.0F +
                static_cast<float>((i * 31 + static_cast<uint64_t>(d) * 17) % 97) * 0.0001F;
        }
    }

    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto single_thread_pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    single_thread_pool->SetPoolSize(1);
    auto multi_thread_pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    multi_thread_pool->SetPoolSize(4);
    vsag::KMeansCluster single_thread(dim, allocator.get(), single_thread_pool);
    vsag::KMeansCluster multi_thread(dim, allocator.get(), multi_thread_pool);

    const auto single_thread_labels = single_thread.Run(k,
                                                        data.data(),
                                                        count,
                                                        6,
                                                        nullptr,
                                                        false,
                                                        1e-6F,
                                                        vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                                        0x52425131U,
                                                        true);
    const auto multi_thread_labels = multi_thread.Run(k,
                                                      data.data(),
                                                      count,
                                                      6,
                                                      nullptr,
                                                      false,
                                                      1e-6F,
                                                      vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                                      0x52425131U,
                                                      true);
    REQUIRE(single_thread_labels == multi_thread_labels);
    const uint64_t centroid_values = static_cast<uint64_t>(k) * dim;
    REQUIRE(std::equal(single_thread.k_centroids_,
                       single_thread.k_centroids_ + centroid_values,
                       multi_thread.k_centroids_));
}

TEST_CASE("Kmeans says why it stayed on the host", "[ut][KMeansCluster]") {
    // A run that asked for a device and did not get one is otherwise
    // indistinguishable from one that never asked, so the reason is traced. The
    // two it reports are the two a caller can act on: lower the threshold, or fix
    // the ordinal. Holds in both build configurations, since neither case here
    // needs a device.
    vsag::testing::CapturingLogger capture;
    const vsag::testing::ScopedLogger installed(&capture);

    constexpr uint32_t k = 8;
    constexpr int32_t dim = 16;
    constexpr uint64_t count = 2048;
    const std::vector<float> data(count * dim, 0.5F);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    auto reason_for = [&](vsag::KMeansGpuConfig config) {
        capture.lines.clear();
        vsag::KMeansCluster cluster(dim, allocator.get(), nullptr, config);
        cluster.Run(k,
                    data.data(),
                    count,
                    1,
                    nullptr,
                    false,
                    1e-6F,
                    vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                    1U,
                    true);
        for (const auto& line : capture.lines) {
            if (line.find("stayed on the host") != std::string::npos) {
                return line;
            }
        }
        return std::string{};
    };

    vsag::KMeansGpuConfig below_threshold;
    below_threshold.enabled = true;
    const auto below = reason_for(below_threshold);
    REQUIRE(below.find("below the offload threshold") != std::string::npos);

    vsag::KMeansGpuConfig absent_device;
    absent_device.enabled = true;
    absent_device.min_work_threshold = 1;
    absent_device.device_id = 4096;
    const auto absent = reason_for(absent_device);
    REQUIRE(absent.find("could not be bound") != std::string::npos);
    REQUIRE(absent.find("4096") != std::string::npos);

    // Nothing to report when the backend was never asked for.
    REQUIRE(reason_for(vsag::KMeansGpuConfig{}).empty());
}

TEST_CASE("Kmeans bounds the resident pass by a named budget only", "[ut][KMeansCluster]") {
    // A budget the caller names has to reach the seeding pass, which holds its
    // working set resident; the default ceiling must not, or a large training set
    // would be sent back to the host for no reason. Both budgets are traced, which
    // is the only place they are observable, since what Run returns is the same
    // either way.
    if (not vsag::gpu::CudaAvailable()) {
        SKIP("no CUDA device: nothing binds, and both budgets stay 0");
    }
    vsag::testing::CapturingLogger capture;
    const vsag::testing::ScopedLogger installed(&capture);

    constexpr uint32_t k = 8;
    constexpr int32_t dim = 16;
    constexpr uint64_t count = 2048;
    const std::vector<float> data(count * dim, 0.25F);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    // Returns {resident MiB, chunked MiB} as the session reported them.
    auto budgets_for = [&](uint64_t memory_budget) {
        capture.lines.clear();
        vsag::KMeansGpuConfig config;
        config.enabled = true;
        config.min_work_threshold = 1;
        config.memory_budget = memory_budget;
        vsag::KMeansCluster cluster(dim, allocator.get(), nullptr, config);
        cluster.Run(k,
                    data.data(),
                    count,
                    1,
                    nullptr,
                    false,
                    1e-6F,
                    vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                    1U,
                    true);
        std::pair<uint64_t, uint64_t> seen{0, 0};
        for (const auto& line : capture.lines) {
            if (line.find("resident budget") != std::string::npos) {
                unsigned long long resident = 0;
                unsigned long long chunked = 0;
                if (std::sscanf(line.c_str() + line.find("resident budget"),
                                "resident budget %llu MiB, chunked budget %llu MiB",
                                &resident,
                                &chunked) == 2) {
                    seen = {resident, chunked};
                }
            }
        }
        return seen;
    };

    constexpr uint64_t kNamed = 64ULL << 20;
    const auto named = budgets_for(kNamed);
    REQUIRE(named.first == 64);
    REQUIRE(named.second == 64);

    // With nothing named the chunked passes take the default ceiling while the
    // resident one takes what the card has free.
    const auto derived = budgets_for(0);
    const uint64_t cap_mib = vsag::gpu::kChunkedBudgetCap >> 20;
    if (derived.first <= cap_mib) {
        // The card has no more free than the default ceiling, so both budgets are
        // its share and there is nothing to tell apart. Checked rather than
        // assumed, because a card shared with other work reaches this state and a
        // test of the ceiling must not read as a failure there.
        REQUIRE(derived.second == derived.first);
        SKIP("the device has " + std::to_string(derived.first) +
             " MiB for the resident pass, at or below the " + std::to_string(cap_mib) +
             " MiB default ceiling, so the two budgets cannot differ");
    }
    REQUIRE(derived.second == cap_mib);
    REQUIRE(derived.first > derived.second);
}

TEST_CASE("Kmeans keeps small runs on the CPU whatever the GPU config says",
          "[ut][KMeansCluster]") {
    // Turning the backend on must not change what a run returns. Below the
    // threshold nothing binds and every pass declines, so the run is the host's,
    // in both build configurations. That is what makes the setting safe to leave
    // on in a configuration file that may travel to a machine without a card.
    //
    // Two things it does not show. The threshold itself is not checked here, and
    // is pinned in gpu_plan_test.cpp instead. Nor is the random source: with
    // nothing bound both arms take the identical path, so a pass that drew from
    // the caller's generator before declining would advance both equally and go
    // unseen.
    constexpr uint32_t k = 8;
    constexpr int32_t dim = 17;
    constexpr uint64_t count = 4097;
    std::vector<float> data(count * dim);
    for (uint64_t i = 0; i < count; ++i) {
        for (int32_t d = 0; d < dim; ++d) {
            data[i * dim + d] =
                static_cast<float>(i % k) * 5.0F +
                static_cast<float>((i * 31 + static_cast<uint64_t>(d) * 17) % 97) * 0.0001F;
        }
    }
    // count * k * dim is 557192, far below the calibrated default.
    REQUIRE(count * k * dim < (1ULL << 32));

    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::KMeansGpuConfig gpu_config;
    gpu_config.enabled = true;

    vsag::KMeansCluster off(dim, allocator.get());
    vsag::KMeansCluster on(dim, allocator.get(), nullptr, gpu_config);

    const auto without = off.Run(k,
                                 data.data(),
                                 count,
                                 6,
                                 nullptr,
                                 false,
                                 1e-6F,
                                 vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                 0x52425131U,
                                 true);
    const auto with = on.Run(k,
                             data.data(),
                             count,
                             6,
                             nullptr,
                             false,
                             1e-6F,
                             vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                             0x52425131U,
                             true);
    REQUIRE(with == without);
}

TEST_CASE("Kmeans with the backend on still clusters", "[ut][KMeansCluster]") {
    // Lowering the threshold lets the device take the run where there is one.
    //
    // The assertions are about the clustering, not about equality with a host
    // run. Measured on this tree, the device seeding reaches the same picks as
    // the host routine from the same generator, so equality would hold without
    // showing that the device did anything; and it is not equality the pass
    // promises, since the accumulation sums with atomics in no fixed order.
    // What has to hold is that the run finishes, separates the clusters it was
    // given, and reports an error consistent with having done so.
    constexpr uint32_t k = 8;
    constexpr int32_t dim = 16;
    constexpr uint64_t per_cluster = 512;
    constexpr uint64_t count = k * per_cluster;

    // Well separated clusters, so which one a point belongs to is not in doubt
    // and the run has a single sensible answer to be checked against.
    std::vector<float> data(count * dim);
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t cluster_id = i / per_cluster;
        for (int32_t d = 0; d < dim; ++d) {
            data[i * dim + d] =
                (static_cast<uint64_t>(d) == cluster_id ? 100.0F : 0.0F) +
                static_cast<float>((i * 31 + static_cast<uint64_t>(d)) % 13) * 0.01F;
        }
    }

    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::KMeansGpuConfig gpu_config;
    gpu_config.enabled = true;
    gpu_config.min_work_threshold = 1;
    vsag::KMeansCluster cluster(dim, allocator.get(), nullptr, gpu_config);

    double error = 0.0;
    const auto labels = cluster.Run(k, data.data(), count, 25, &error);
    REQUIRE(labels.size() == count);
    for (const auto label : labels) {
        REQUIRE(label >= 0);
        REQUIRE(label < static_cast<int>(k));
    }
    // Points of one cluster all land in the same bucket, and distinct clusters
    // land in distinct ones.
    std::vector<int> per_cluster_label;
    for (uint32_t c = 0; c < k; ++c) {
        const int first = labels[c * per_cluster];
        for (uint64_t i = 0; i < per_cluster; ++i) {
            REQUIRE(labels[c * per_cluster + i] == first);
        }
        per_cluster_label.push_back(first);
    }
    std::sort(per_cluster_label.begin(), per_cluster_label.end());
    REQUIRE(std::unique(per_cluster_label.begin(), per_cluster_label.end()) ==
            per_cluster_label.end());

    // The error is the mean squared distance to the assigned centroid, computed
    // by expansion, so on points that sit near their centroid it can land a
    // rounding step either side of the small value it should have. The scatter
    // within a cluster is under 0.16^2 per dimension.
    REQUIRE(error < 1.0);
    REQUIRE(error > -1e-3);
}

TEST_CASE("Kmeans FP32 validation random init identical vectors and convergence",
          "[ut][KMeansCluster]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    constexpr int32_t dim = 4;
    constexpr uint64_t count = 16;
    std::vector<float> identical(count * static_cast<uint64_t>(dim), 2.5F);

    vsag::KMeansCluster cluster(dim, allocator.get());

    // Input validation throws
    REQUIRE_THROWS_AS(cluster.Run(0, identical.data(), count), vsag::VsagException);
    REQUIRE_THROWS_AS(cluster.Run(2, identical.data(), 0), vsag::VsagException);
    REQUIRE_THROWS_AS(cluster.Run(2, nullptr, count), vsag::VsagException);
    REQUIRE_THROWS_AS(cluster.Run(count + 1, identical.data(), count), vsag::VsagException);

    // Identical vectors hit total_weight <= 0.0 in k-means++ seeding, empty-cluster re-seeding,
    // and MSE convergence early break with err != nullptr.
    double err = -1.0;
    auto labels_pp = cluster.Run(4,
                                 identical.data(),
                                 count,
                                 10,
                                 &err,
                                 true,
                                 1e-3F,
                                 vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                 123U,
                                 false);
    REQUIRE(labels_pp.size() == count);
    REQUIRE(std::isfinite(err));
    REQUIRE(std::fabs(err) < 1e-3);

    // RANDOM init on well-separated clusters with convergence break
    std::vector<float> sep(count * static_cast<uint64_t>(dim), 0.0F);
    for (uint64_t i = 0; i < count; ++i) {
        sep[i * static_cast<uint64_t>(dim) + (i % 4)] = 10.0F;
    }
    double rand_err = -1.0;
    auto labels_rand = cluster.Run(4,
                                   sep.data(),
                                   count,
                                   15,
                                   &rand_err,
                                   true,
                                   1e-4F,
                                   vsag::KMeansInitMethod::RANDOM,
                                   77U,
                                   true);
    REQUIRE(labels_rand.size() == count);
    REQUIRE(std::isfinite(rand_err));

    // Inline execution when called from inside the KMeansCluster's own SafeThreadPool worker.
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(1);
    vsag::KMeansCluster inline_cluster(dim, allocator.get(), pool);
    double inline_err = -1.0;
    uint64_t inline_label_count = 0;
    auto fut = pool->GeneralEnqueue([&]() {
        auto lbls = inline_cluster.Run(4,
                                       sep.data(),
                                       count,
                                       5,
                                       &inline_err,
                                       true,
                                       1e-4F,
                                       vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                       99U,
                                       false);
        inline_label_count = lbls.size();
    });
    fut.get();
    REQUIRE(inline_label_count == count);
    REQUIRE(std::isfinite(inline_err));
}

TEST_CASE("Kmeans Typed void* Run FP32 aligned padded FP16 and BF16", "[ut][KMeansCluster]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    constexpr uint32_t k = 4;
    constexpr int32_t dim = 8;
    constexpr uint64_t count = 32;

    std::vector<float> fp32(count * static_cast<uint64_t>(dim), 0.0F);
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t cluster_id = i % k;
        for (int32_t d = 0; d < dim; ++d) {
            fp32[i * static_cast<uint64_t>(dim) + static_cast<uint64_t>(d)] =
                (static_cast<uint64_t>(d) == cluster_id ? 8.0F : 0.25F) +
                static_cast<float>(i % 5) * 0.01F;
        }
    }

    // 1. Contiguous aligned FP32 fast path
    vsag::KMeansCluster fp32_fast(dim, allocator.get());
    double err_fast = -1.0;
    const uint64_t fp32_row_bytes = static_cast<uint64_t>(dim) * sizeof(float);
    auto labels_fast = fp32_fast.Run(k,
                                     fp32.data(),
                                     count,
                                     vsag::DataTypes::DATA_TYPE_FLOAT,
                                     fp32_row_bytes,
                                     count * fp32_row_bytes,
                                     10,
                                     &err_fast,
                                     true,
                                     1e-5F,
                                     vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                     42U,
                                     true);
    REQUIRE(labels_fast.size() == count);
    REQUIRE(err_fast >= -1e-3);
    REQUIRE(err_fast < 1.0);

    // 2. Padded FP32 (stride_bytes > dim * 4) routes through TypedKMeansInput path
    const uint64_t padded_stride = fp32_row_bytes + 16;
    std::vector<uint8_t> padded(count * padded_stride, 0);
    for (uint64_t i = 0; i < count; ++i) {
        std::memcpy(padded.data() + i * padded_stride,
                    fp32.data() + i * static_cast<uint64_t>(dim),
                    fp32_row_bytes);
    }
    vsag::KMeansCluster fp32_padded(dim, allocator.get());
    double err_padded = -1.0;
    auto labels_padded = fp32_padded.Run(k,
                                         padded.data(),
                                         count,
                                         vsag::DataTypes::DATA_TYPE_FLOAT,
                                         padded_stride,
                                         padded.size(),
                                         10,
                                         &err_padded,
                                         true,
                                         1e-5F,
                                         vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                         42U,
                                         true);
    REQUIRE(labels_padded == labels_fast);
    REQUIRE(std::fabs(err_padded - err_fast) < 1e-4);

    // 3. FP16 and BF16 typed inputs
    std::vector<uint16_t> fp16_data(fp32.size());
    std::vector<uint16_t> bf16_data(fp32.size());
    for (uint64_t i = 0; i < fp32.size(); ++i) {
        fp16_data[i] = vsag::generic::FloatToFP16(fp32[i]);
        bf16_data[i] = vsag::generic::FloatToBF16(fp32[i]);
    }
    const uint64_t half_row_bytes = static_cast<uint64_t>(dim) * sizeof(uint16_t);

    vsag::KMeansCluster fp16_cluster(dim, allocator.get());
    double err_fp16 = -1.0;
    auto labels_fp16 = fp16_cluster.Run(k,
                                        fp16_data.data(),
                                        count,
                                        vsag::DataTypes::DATA_TYPE_FP16,
                                        half_row_bytes,
                                        count * half_row_bytes,
                                        10,
                                        &err_fp16,
                                        true,
                                        1e-5F,
                                        vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                        42U,
                                        true);
    REQUIRE(labels_fp16.size() == count);
    REQUIRE(err_fp16 < 1.0);

    vsag::KMeansCluster bf16_cluster(dim, allocator.get());
    double err_bf16 = -1.0;
    auto labels_bf16 = bf16_cluster.Run(k,
                                        bf16_data.data(),
                                        count,
                                        vsag::DataTypes::DATA_TYPE_BF16,
                                        half_row_bytes,
                                        count * half_row_bytes,
                                        10,
                                        &err_bf16,
                                        true,
                                        1e-5F,
                                        vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                        42U,
                                        false);
    REQUIRE(labels_bf16.size() == count);
    REQUIRE(err_bf16 < 1.0);
}

TEST_CASE("Kmeans TypedKMeansInput custom provider branches and SGEMM tile shape",
          "[ut][KMeansCluster]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    struct RowBuffer {
        const std::vector<float>* values;
        int32_t dim;
    };
    auto reader = [](const void* ctx, uint64_t row, float* out) {
        const auto* buf = static_cast<const RowBuffer*>(ctx);
        std::memcpy(out,
                    buf->values->data() + row * static_cast<uint64_t>(buf->dim),
                    static_cast<uint64_t>(buf->dim) * sizeof(float));
    };

    // Validation throws (bad shape / k, and gpu_config.enabled = true)
    {
        constexpr int32_t dim = 4;
        constexpr uint64_t count = 8;
        std::vector<float> vals(count * static_cast<uint64_t>(dim), 1.0F);
        RowBuffer buf{&vals, dim};
        vsag::TypedKMeansInput rows(count, dim, reader, &buf);
        vsag::TypedKMeansInput wrong_dim_rows(count, dim + 1, reader, &buf);

        vsag::KMeansCluster cluster(dim, allocator.get());
        REQUIRE_THROWS_AS(cluster.Run(0, rows), vsag::VsagException);
        REQUIRE_THROWS_AS(cluster.Run(count + 1, rows), vsag::VsagException);
        REQUIRE_THROWS_AS(cluster.Run(2, wrong_dim_rows), vsag::VsagException);

        vsag::KMeansGpuConfig gpu_cfg;
        gpu_cfg.enabled = true;
        vsag::KMeansCluster gpu_cluster(dim, allocator.get(), nullptr, gpu_cfg);
        REQUIRE_THROWS_AS(gpu_cluster.Run(2, rows), vsag::VsagException);
    }

    // Identical vectors (total_weight <= 0.0 + empty-cluster re-seeding + MSE early break)
    // and RANDOM init + deterministic_reduction = true/false + second Run() deallocating centroids.
    {
        constexpr int32_t dim = 4;
        constexpr uint64_t count = 16;
        std::vector<float> identical(count * static_cast<uint64_t>(dim), 3.0F);
        RowBuffer buf{&identical, dim};
        vsag::TypedKMeansInput rows(count, dim, reader, &buf);

        auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
        pool->SetPoolSize(1);
        vsag::KMeansCluster cluster(dim, allocator.get(), pool);

        double err = -1.0;
        auto lbl1 = cluster.Run(
            4, rows, 8, &err, true, 1e-3F, vsag::KMeansInitMethod::KMEANS_PLUS_PLUS, 11U, true);
        REQUIRE(lbl1.size() == count);
        REQUIRE(std::fabs(err) < 1e-3);

        // Second Run() reuses cluster (deallocates k_centroids_), uses RANDOM init and
        // deterministic_reduction = false.
        double err2 = -1.0;
        auto lbl2 =
            cluster.Run(4, rows, 8, &err2, true, 1e-3F, vsag::KMeansInitMethod::RANDOM, 19U, false);
        REQUIRE(lbl2.size() == count);
        REQUIRE(std::fabs(err2) < 1e-3);

        // Inline worker execution path for TypedKMeansInput Run()
        double err_inline = -1.0;
        uint64_t lbl3_count = 0;
        auto fut = pool->GeneralEnqueue([&]() {
            auto lbl3 = cluster.Run(4,
                                    rows,
                                    4,
                                    &err_inline,
                                    true,
                                    1e-3F,
                                    vsag::KMeansInitMethod::KMEANS_PLUS_PLUS,
                                    23U,
                                    true);
            lbl3_count = lbl3.size();
        });
        fut.get();
        REQUIRE(lbl3_count == count);
        REQUIRE(std::isfinite(err_inline));
    }

    // k = 32, dim = 32, count = 64 exercises SGEMM / AMX-BF16 tile thresholds in
    // TypedNearestCentroidAssign.
    {
        constexpr uint32_t k = 32;
        constexpr int32_t dim = 32;
        constexpr uint64_t count = 64;
        std::vector<float> data(count * static_cast<uint64_t>(dim), 0.0F);
        for (uint64_t i = 0; i < count; ++i) {
            const uint64_t group = i % k;
            data[i * static_cast<uint64_t>(dim) + group] = 5.0F + static_cast<float>(i / k) * 0.05F;
        }
        RowBuffer buf{&data, dim};
        vsag::TypedKMeansInput rows(count, dim, reader, &buf);
        vsag::KMeansCluster cluster(dim, allocator.get());
        double err = -1.0;
        auto labels = cluster.Run(
            k, rows, 6, &err, true, 1e-5F, vsag::KMeansInitMethod::KMEANS_PLUS_PLUS, 31U, true);
        REQUIRE(labels.size() == count);
        REQUIRE(std::isfinite(err));
        REQUIRE(err < 1.0);
    }
}

TEST_CASE("TypedNearestCentroidAssign RunTypedKMeansTasks and WaitTypedKMeansTasks",
          "[ut][KMeansCluster]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    pool->SetPoolSize(2);

    constexpr uint64_t k = 4;
    constexpr uint64_t dim = 4;
    constexpr uint64_t count = 8;
    std::vector<float> centroids = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        10.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        10.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        10.0F,
        0.0F,
    };
    std::vector<float> queries = {
        0.1F, 0.0F, 0.0F, 0.0F,  9.9F, 0.0F, 0.0F, 0.0F, 0.0F, 9.8F,  0.0F,
        0.0F, 0.0F, 0.0F, 10.2F, 0.0F, 0.2F, 0.0F, 0.0F, 0.0F, 10.1F, 0.0F,
        0.0F, 0.0F, 0.0F, 10.1F, 0.0F, 0.0F, 0.0F, 0.0F, 9.7F, 0.0F,
    };
    vsag::TypedKMeansInput input(queries.data(),
                                 count,
                                 static_cast<int32_t>(dim),
                                 vsag::DataTypes::DATA_TYPE_FLOAT,
                                 dim * sizeof(float),
                                 queries.size() * sizeof(float));
    std::vector<int32_t> labels(count, -1);

    // 1. Input validation throws in TypedNearestCentroidAssign
    REQUIRE_THROWS_AS(vsag::TypedNearestCentroidAssign(
                          nullptr, k, input, count, dim, pool, allocator.get(), labels.data()),
                      vsag::VsagException);
    REQUIRE_THROWS_AS(vsag::TypedNearestCentroidAssign(
                          centroids.data(), k, input, count, dim, pool, allocator.get(), nullptr),
                      vsag::VsagException);
    REQUIRE_THROWS_AS(vsag::TypedNearestCentroidAssign(
                          centroids.data(), k, input, count, dim, pool, nullptr, labels.data()),
                      vsag::VsagException);
    REQUIRE_THROWS_AS(
        vsag::TypedNearestCentroidAssign(
            centroids.data(), k, input, count, dim, nullptr, allocator.get(), labels.data()),
        vsag::VsagException);
    REQUIRE_THROWS_AS(
        vsag::TypedNearestCentroidAssign(
            centroids.data(), 0, input, count, dim, pool, allocator.get(), labels.data()),
        vsag::VsagException);
    REQUIRE_THROWS_AS(vsag::TypedNearestCentroidAssign(
                          centroids.data(), k, input, 0, dim, pool, allocator.get(), labels.data()),
                      vsag::VsagException);
    REQUIRE_THROWS_AS(
        vsag::TypedNearestCentroidAssign(
            centroids.data(), k, input, count, 0, pool, allocator.get(), labels.data()),
        vsag::VsagException);
    REQUIRE_THROWS_AS(
        vsag::TypedNearestCentroidAssign(
            centroids.data(), k, input, count, dim + 1, pool, allocator.get(), labels.data()),
        vsag::VsagException);
    REQUIRE_THROWS_AS(
        vsag::TypedNearestCentroidAssign(
            centroids.data(), k, input, count + 1, dim, pool, allocator.get(), labels.data()),
        vsag::VsagException);

    // 2. External thread (GeneralEnqueue) vs SafeThreadPool worker thread (IsCurrentThread inline)
    const double external_err = vsag::TypedNearestCentroidAssign(
        centroids.data(), k, input, count, dim, pool, allocator.get(), labels.data());
    REQUIRE(labels == std::vector<int32_t>{0, 1, 2, 3, 0, 1, 2, 3});
    REQUIRE(external_err >= 0.0);

    std::vector<int32_t> inline_labels(count, -1);
    double inline_err = -1.0;
    auto inline_fut = pool->GeneralEnqueue([&]() {
        inline_err = vsag::TypedNearestCentroidAssign(
            centroids.data(), k, input, count, dim, pool, allocator.get(), inline_labels.data());
    });
    inline_fut.get();
    REQUIRE(inline_labels == labels);
    REQUIRE(std::fabs(inline_err - external_err) < 1e-6);

    // 3. WaitTypedKMeansTasks with default-constructed invalid future throws std::future_error
    {
        std::vector<std::future<void>> futs;
        futs.emplace_back();
        futs.emplace_back();  // second invalid future verifies first error is preserved
        REQUIRE_THROWS_AS(vsag::WaitTypedKMeansTasks(futs), std::future_error);
        REQUIRE(futs.empty());
    }

    // 4. WaitTypedKMeansTasks / RunTypedKMeansTasks propagates worker exception after joining all
    {
        std::atomic<uint64_t> finished{0};
        std::vector<std::future<void>> futs;
        bool caught = false;
        try {
            vsag::RunTypedKMeansTasks(futs, 2, [&]() {
                futs.emplace_back(pool->GeneralEnqueue([&]() {
                    finished.fetch_add(1);
                    throw std::runtime_error("worker_boom");
                }));
                futs.emplace_back(pool->GeneralEnqueue([&]() {
                    finished.fetch_add(1);
                    throw std::runtime_error("second_boom");
                }));
            });
        } catch (const std::runtime_error& e) {
            caught = (std::string(e.what()) == "worker_boom");
        }
        REQUIRE(caught);
        REQUIRE(finished.load() == 2);
        REQUIRE(futs.empty());
    }

    // 5. RunTypedKMeansTasks where submit() throws mid-loop joins earlier tasks (even if they
    // throw) and preserves the original submit exception.
    {
        std::atomic<bool> earlier_joined{false};
        std::vector<std::future<void>> futs;
        bool caught_submit = false;
        try {
            vsag::RunTypedKMeansTasks(futs, 2, [&]() {
                futs.emplace_back(pool->GeneralEnqueue([&]() {
                    earlier_joined.store(true);
                    throw std::runtime_error("cleanup_error_ignored");
                }));
                throw std::logic_error("submit_failed");
            });
        } catch (const std::logic_error& e) {
            caught_submit = (std::string(e.what()) == "submit_failed");
        }
        REQUIRE(caught_submit);
        REQUIRE(earlier_joined.load());
        REQUIRE(futs.empty());
    }
}
