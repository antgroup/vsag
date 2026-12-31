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

#include "e_means_cluster.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "kmeans_cluster.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "unittest.h"
#include "vsag_exception.h"

namespace {

// Gaussian blobs around well-separated centers.
std::vector<float>
generate_blobs(uint32_t k, uint32_t dim, uint64_t count, std::vector<int>& truth) {
    std::mt19937 gen(42);
    std::normal_distribution<float> noise(0.0F, 0.05F);
    std::uniform_real_distribution<float> center(-10.0F, 10.0F);
    std::vector<float> centers(static_cast<uint64_t>(k) * dim);
    for (auto& c : centers) {
        c = center(gen);
    }
    std::vector<float> data(count * dim);
    truth.assign(count, 0);
    for (uint64_t i = 0; i < count; ++i) {
        truth[i] = static_cast<int>(i % k);
        for (uint32_t d = 0; d < dim; ++d) {
            data[i * dim + d] = centers[static_cast<uint64_t>(truth[i]) * dim + d] + noise(gen);
        }
    }
    return data;
}

}  // namespace

// Over-clustering well-separated blobs: with random seeding a blob can still
// end up without a centroid, so require that some seed splits no label across
// two blobs and reaches a noise-level error.
TEST_CASE("EMeans Separates Distinct Blobs", "[ut][EMeansCluster]") {
    const uint32_t blobs = 8;
    const uint32_t k = 32;
    const uint32_t dim = 32;
    const uint64_t count = 8192;
    std::vector<int> truth;
    auto data = generate_blobs(blobs, dim, count, truth);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    bool pure = false;
    for (uint32_t seed = 1; seed <= 8 && not pure; ++seed) {
        vsag::EMeansCluster cluster(dim, allocator.get());
        double err = 0;
        auto labels = cluster.Run(k, data.data(), count, 5, &err, seed);
        REQUIRE(labels.size() == count);

        std::vector<int> owner(k, -1);
        bool ok = true;
        for (uint64_t i = 0; i < count && ok; ++i) {
            auto& o = owner[labels[i]];
            if (o < 0) {
                o = truth[i];
            }
            ok = o == truth[i];
        }
        if (ok) {
            REQUIRE(err < 2.0 * dim * 0.05 * 0.05 * 4.0);
            pure = true;
        }
    }
    REQUIRE(pure);
}

TEST_CASE("EMeans Is Deterministic For A Fixed Seed", "[ut][EMeansCluster]") {
    const uint32_t k = 8;
    const uint32_t dim = 16;
    const uint64_t count = 2048;
    std::vector<int> truth;
    auto data = generate_blobs(k, dim, count, truth);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    vsag::EMeansCluster a(dim, allocator.get());
    vsag::EMeansCluster b(dim, allocator.get());
    double err_a = 0;
    double err_b = 0;
    auto la = a.Run(k, data.data(), count, 3, &err_a, 11);
    auto lb = b.Run(k, data.data(), count, 3, &err_b, 11);
    REQUIRE(std::equal(la.begin(), la.end(), lb.begin()));
    REQUIRE(err_a == err_b);
}

// Dead-cluster revival must keep every cluster populated even though the random
// seeding can place several initial centroids inside one blob.
TEST_CASE("EMeans Leaves No Empty Cluster", "[ut][EMeansCluster]") {
    const uint32_t k = 32;
    const uint32_t dim = 8;
    const uint64_t count = 8192;
    std::vector<int> truth;
    auto data = generate_blobs(k, dim, count, truth);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    for (uint32_t seed = 1; seed <= 3; ++seed) {
        vsag::EMeansCluster cluster(dim, allocator.get());
        auto labels = cluster.Run(k, data.data(), count, 5, nullptr, seed, 512);
        std::vector<int> sizes(k, 0);
        for (auto l : labels) {
            sizes[l]++;
        }
        REQUIRE(*std::min_element(sizes.begin(), sizes.end()) > 0);
    }
}

// At 3 epochs e-means should be no worse than Lloyd k-means at 25 iterations
// (both from random seeding), on data with overlapping clusters.
TEST_CASE("EMeans Matches Lloyd At Fewer Epochs", "[ut][EMeansCluster]") {
    const uint32_t k = 64;
    const uint32_t dim = 32;
    const uint64_t count = 32768;
    std::mt19937 gen(5);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> data(count * dim);
    for (auto& v : data) {
        v = normal(gen);
    }
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    vsag::KMeansCluster lloyd(dim, allocator.get());
    double lloyd_err = 0;
    lloyd.Run(
        k, data.data(), count, 25, &lloyd_err, false, 0.0F, vsag::KMeansInitMethod::RANDOM, 3U);

    vsag::EMeansCluster e(dim, allocator.get());
    double e_err = 0;
    e.Run(k, data.data(), count, 3, &e_err, 3);

    REQUIRE(e_err <= lloyd_err * 1.01);
}

TEST_CASE("EMeans Default Hyper-parameters", "[ut][EMeansCluster]") {
    auto b = vsag::EMeansCluster::DefaultBatchSize(250000, 1024, 3);
    REQUIRE(b == 16384);
    REQUIRE((b & (b - 1)) == 0);
    REQUIRE(vsag::EMeansCluster::DefaultBatchSize(100, 8, 3) <= 100);
    // n > 2M divides the batch law by 8.
    REQUIRE(vsag::EMeansCluster::DefaultBatchSize(4'000'000, 1024, 3) <
            vsag::EMeansCluster::DefaultBatchSize(2'000'000, 1024, 3) * 8);

    auto alpha = vsag::EMeansCluster::DefaultPeakStep(250000, 1024, 3, b);
    REQUIRE(alpha > 0.0);
    REQUIRE(alpha <= 1.0);
    REQUIRE(vsag::EMeansCluster::DefaultPeakStep(1000, 2, 25, 1000) == 1.0);
}

TEST_CASE("EMeans Rejects Invalid Arguments", "[ut][EMeansCluster]") {
    const uint32_t dim = 4;
    std::vector<float> data(10ULL * dim, 1.0F);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::EMeansCluster cluster(dim, allocator.get());

    REQUIRE_THROWS(cluster.Run(0, data.data(), 10));
    REQUIRE_THROWS(cluster.Run(2, data.data(), 0));
    REQUIRE_THROWS(cluster.Run(2, nullptr, 10));
    REQUIRE_THROWS(cluster.Run(20, data.data(), 10));
    REQUIRE_THROWS(cluster.Run(2, data.data(), 10, 0));
    REQUIRE_THROWS(cluster.Run(2, data.data(), 10, 3, nullptr, 1, 0, 1.5));
    REQUIRE_THROWS(cluster.Run(
        2, data.data(), 10, 3, nullptr, 1, 0, std::numeric_limits<double>::quiet_NaN()));
}

// peak_step == 1 used to zero the count of unassigned clusters and yield NaN centroids.
TEST_CASE("EMeans Keeps Centroids Finite With Full Step", "[ut][EMeansCluster]") {
    const uint32_t dim = 4;
    const uint64_t count = 8;
    std::vector<float> data(count * dim, 0.0F);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::EMeansCluster cluster(dim, allocator.get());
    cluster.Run(2, data.data(), count, 3, nullptr, 1, count, 1.0);
    for (uint64_t i = 0; i < 2ULL * dim; ++i) {
        REQUIRE(std::isfinite(cluster.k_centroids_[i]));
    }
}

// count is not a multiple of the batch size: the tail must still be trained on.
TEST_CASE("EMeans Covers Tail Batch", "[ut][EMeansCluster]") {
    const uint32_t k = 32;
    const uint32_t dim = 8;
    const uint64_t count = 8193;
    std::vector<int> truth;
    auto data = generate_blobs(k, dim, count, truth);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::EMeansCluster cluster(dim, allocator.get());
    double err = 0.0;
    auto labels = cluster.Run(k, data.data(), count, 5, &err, 1, 512);
    REQUIRE(labels.size() == count);
    REQUIRE(std::isfinite(err));
    for (auto l : labels) {
        REQUIRE(l >= 0);
        REQUIRE(l < static_cast<int>(k));
    }
}

TEST_CASE("EMeans TrainingRows FP16 BF16 and dim-mismatch validation", "[ut][EMeansCluster]") {
    constexpr uint32_t k = 4;
    constexpr int32_t dim = 8;
    constexpr uint64_t count = 64;

    std::vector<int> truth;
    auto fp32 = generate_blobs(k, static_cast<uint32_t>(dim), count, truth);
    std::vector<uint16_t> fp16_data(fp32.size());
    std::vector<uint16_t> bf16_data(fp32.size());
    for (uint64_t i = 0; i < fp32.size(); ++i) {
        fp16_data[i] = vsag::generic::FloatToFP16(fp32[i]);
        bf16_data[i] = vsag::generic::FloatToBF16(fp32[i]);
    }
    const uint64_t row_bytes = static_cast<uint64_t>(dim) * sizeof(uint16_t);
    const vsag::TrainingRows fp16_rows(fp16_data.data(),
                                       count,
                                       dim,
                                       vsag::DataTypes::DATA_TYPE_FP16,
                                       row_bytes,
                                       fp16_data.size() * sizeof(uint16_t));
    const vsag::TrainingRows bf16_rows(bf16_data.data(),
                                       count,
                                       dim,
                                       vsag::DataTypes::DATA_TYPE_BF16,
                                       row_bytes,
                                       bf16_data.size() * sizeof(uint16_t));

    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::EMeansCluster cluster(dim, allocator.get());

    // FP16 TrainingRows run
    double fp16_err = -1.0;
    auto fp16_labels = cluster.Run(k, fp16_rows, 4, &fp16_err, 17U, 16);
    REQUIRE(fp16_labels.size() == count);
    REQUIRE(std::isfinite(fp16_err));
    for (auto l : fp16_labels) {
        REQUIRE(l >= 0);
        REQUIRE(l < static_cast<int>(k));
    }

    // BF16 TrainingRows run on the same cluster instance (reuses and deallocates k_centroids_)
    double bf16_err = -1.0;
    auto bf16_labels = cluster.Run(k, bf16_rows, 4, &bf16_err, 17U, 16);
    REQUIRE(bf16_labels.size() == count);
    REQUIRE(std::isfinite(bf16_err));
    for (auto l : bf16_labels) {
        REQUIRE(l >= 0);
        REQUIRE(l < static_cast<int>(k));
    }

    // Dim mismatch throw
    const vsag::TrainingRows wrong_dim_rows(fp16_data.data(),
                                            count,
                                            dim / 2,
                                            vsag::DataTypes::DATA_TYPE_FP16,
                                            static_cast<uint64_t>(dim / 2) * sizeof(uint16_t),
                                            fp16_data.size() * sizeof(uint16_t));
    REQUIRE_THROWS_AS(cluster.Run(k, wrong_dim_rows, 3, nullptr, 1U), vsag::VsagException);

    // Non-positive cluster dim throw
    vsag::EMeansCluster bad_dim_cluster(0, allocator.get());
    REQUIRE_THROWS_AS(bad_dim_cluster.Run(k, fp16_rows, 3, nullptr, 1U), vsag::VsagException);
}

TEST_CASE("EMeans CUDA backend matches CPU and handles fallbacks safely", "[ut][EMeansCluster]") {
    const uint32_t k = 32;
    const uint32_t dim = 24;
    const uint64_t count = 8192;
    const uint64_t batch_size = 2048;
    const uint32_t seed = 42U;

    // Smooth overlapping Gaussian cloud so objective MSE is continuous across backends.
    std::mt19937 data_rng(17);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> data(count * dim);
    for (auto& v : data) {
        v = normal(data_rng);
    }
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    vsag::EMeansCluster cpu(dim, allocator.get());
    double cpu_err = 0.0;
    auto cpu_labels = cpu.Run(k, data.data(), count, 4, &cpu_err, seed, batch_size);
    REQUIRE_FALSE(cpu.LastRunUsedGpu());

    // 1. Small workload below default threshold stays on CPU even when GPU is enabled.
    {
        vsag::KMeansGpuConfig cfg;
        cfg.enabled = true;
        cfg.device_id = 0;
        vsag::EMeansCluster small_gpu(dim, allocator.get(), nullptr, cfg);
        double err = 0.0;
        auto labels = small_gpu.Run(k, data.data(), count, 4, &err, seed, batch_size);
        REQUIRE_FALSE(small_gpu.LastRunUsedGpu());
        REQUIRE(labels == cpu_labels);
        REQUIRE(err == cpu_err);
    }

    // 2. Invalid device ordinal falls back cleanly to CPU.
    {
        vsag::KMeansGpuConfig cfg;
        cfg.enabled = true;
        cfg.device_id = 99;
        cfg.min_work_threshold = 1;
        vsag::EMeansCluster bad_dev(dim, allocator.get(), nullptr, cfg);
        double err = 0.0;
        auto labels = bad_dev.Run(k, data.data(), count, 4, &err, seed, batch_size);
        REQUIRE_FALSE(bad_dev.LastRunUsedGpu());
        REQUIRE(labels == cpu_labels);
        REQUIRE(err == cpu_err);
    }

    // 3. Insufficient device-memory budget falls back cleanly to CPU.
    {
        vsag::KMeansGpuConfig cfg;
        cfg.enabled = true;
        cfg.device_id = 0;
        cfg.memory_budget = 1024;  // far smaller than resident centroids/EMA state
        cfg.min_work_threshold = 1;
        vsag::EMeansCluster tiny_budget(dim, allocator.get(), nullptr, cfg);
        double err = 0.0;
        auto labels = tiny_budget.Run(k, data.data(), count, 4, &err, seed, batch_size);
        REQUIRE_FALSE(tiny_budget.LastRunUsedGpu());
        REQUIRE(labels == cpu_labels);
        REQUIRE(err == cpu_err);
    }

    // 4. Mid-run injected GPU failure restarts cleanly on CPU without double-applying EMA.
    {
        vsag::KMeansGpuConfig cfg;
        cfg.enabled = true;
        cfg.device_id = 0;
        cfg.min_work_threshold = 1;
        vsag::EMeansCluster fault(dim, allocator.get(), nullptr, cfg);
        fault.SetInjectedGpuFailureStepForTest(2);
        double err = 0.0;
        auto labels = fault.Run(k, data.data(), count, 4, &err, seed, batch_size);
        REQUIRE_FALSE(fault.LastRunUsedGpu());
        REQUIRE(labels == cpu_labels);
        REQUIRE(err == cpu_err);
        for (uint64_t i = 0; i < static_cast<uint64_t>(k) * dim; ++i) {
            REQUIRE(fault.k_centroids_[i] == cpu.k_centroids_[i]);
        }
    }

    // 5. Full CUDA run + budget-constrained streaming when a CUDA device is available.
    if (vsag::gpu::CudaAvailable()) {
        vsag::KMeansGpuConfig cfg;
        cfg.enabled = true;
        cfg.device_id = 0;
        cfg.min_work_threshold = 1;
        vsag::EMeansCluster gpu_cluster(dim, allocator.get(), nullptr, cfg);
        double gpu_err = 0.0;
        auto gpu_labels = gpu_cluster.Run(k, data.data(), count, 4, &gpu_err, seed, batch_size);
        REQUIRE(gpu_cluster.LastRunUsedGpu());
        REQUIRE(gpu_cluster.LastGpuStats().device_peak_bytes > 0);
        REQUIRE(gpu_cluster.LastGpuStats().batches_executed == 4ULL * (count / batch_size));
        REQUIRE(gpu_labels.size() == count);
        REQUIRE(std::abs(gpu_err - cpu_err) <= 0.02 * std::max(1.0, std::abs(cpu_err)));

        // Force streaming sub-chunks within each mini-batch via a tight device budget.
        vsag::KMeansGpuConfig stream_cfg = cfg;
        // Budget fitting resident (~13 KiB) + ~1400 chunk rows (< batch_size=2048).
        stream_cfg.memory_budget = 384ULL << 10;
        vsag::EMeansCluster stream_gpu(dim, allocator.get(), nullptr, stream_cfg);
        double stream_err = 0.0;
        auto stream_labels =
            stream_gpu.Run(k, data.data(), count, 4, &stream_err, seed, batch_size);
        REQUIRE(stream_gpu.LastRunUsedGpu());
        REQUIRE(stream_gpu.LastGpuStats().chunk_rows < batch_size);
        REQUIRE(stream_gpu.LastGpuStats().device_peak_bytes <= stream_cfg.memory_budget);
        REQUIRE(std::abs(stream_err - cpu_err) <= 0.02 * std::max(1.0, std::abs(cpu_err)));

        // 6. Returning nullptr from raw Allocator::Allocate on final centroid commit throws
        // std::bad_alloc without dereferencing nullptr or corrupting previous k_centroids_.
        class FailOnceAtSizeAllocator final : public vsag::Allocator {
        public:
            FailOnceAtSizeAllocator(vsag::Allocator* inner,
                                    uint64_t target_size,
                                    uint64_t fail_on_hit)
                : inner_(inner), target_size_(target_size), fail_on_hit_(fail_on_hit) {
            }

            std::string
            Name() override {
                return "fail_once_at_size";
            }

            void*
            Allocate(uint64_t size) override {
                if (enabled_ && size == target_size_) {
                    ++hits_;
                    if (hits_ == fail_on_hit_) {
                        return nullptr;
                    }
                }
                return inner_->Allocate(size);
            }

            void
            Deallocate(void* p) override {
                inner_->Deallocate(p);
            }

            void*
            Reallocate(void* p, uint64_t size) override {
                return inner_->Reallocate(p, size);
            }

            void
            Arm() {
                enabled_ = true;
                hits_ = 0;
            }

            uint64_t
            Hits() const {
                return hits_;
            }

        private:
            vsag::Allocator* inner_;
            uint64_t target_size_;
            uint64_t fail_on_hit_;
            bool enabled_{false};
            uint64_t hits_{0};
        };

        const uint64_t centroid_bytes = static_cast<uint64_t>(k) * dim * sizeof(float);
        // Hit #1 allocates the temporary gpu_centroids staging vector; hit #2 is the raw
        // committed-centroid allocation after CudaRunEMeans succeeds.
        FailOnceAtSizeAllocator fail_alloc(allocator.get(), centroid_bytes, 2);
        vsag::EMeansCluster oom_gpu(dim, &fail_alloc, nullptr, cfg);
        double baseline_err = 0.0;
        auto baseline_labels =
            oom_gpu.Run(k, data.data(), count, 4, &baseline_err, seed, batch_size);
        REQUIRE(oom_gpu.LastRunUsedGpu());
        REQUIRE(oom_gpu.k_centroids_ != nullptr);
        REQUIRE(baseline_labels.size() == count);

        const float* prev_ptr = oom_gpu.k_centroids_;
        std::vector<float> prev_centroids(prev_ptr, prev_ptr + static_cast<uint64_t>(k) * dim);

        fail_alloc.Arm();
        double failed_err = -1.0;
        REQUIRE_THROWS_AS(oom_gpu.Run(k, data.data(), count, 4, &failed_err, seed + 1U, batch_size),
                          std::bad_alloc);
        REQUIRE(fail_alloc.Hits() == 2);
        REQUIRE(oom_gpu.k_centroids_ == prev_ptr);
        REQUIRE(failed_err == -1.0);
        for (uint64_t i = 0; i < static_cast<uint64_t>(k) * dim; ++i) {
            REQUIRE(oom_gpu.k_centroids_[i] == prev_centroids[i]);
        }

        // 7. Cancellation-sensitive large-offset vectors keep exact nearest-centroid ordering
        // and consistent zero reassignment error (e.g., (1, 1, 4096) vs (0, 0, 4096) and 8192).
        for (const float offset : {4096.0F, 8192.0F}) {
            const std::vector<float> cancel_data = {
                1.0F,
                1.0F,
                offset,
                0.0F,
                0.0F,
                offset,
            };
            vsag::EMeansCluster cancel_gpu(3, allocator.get(), nullptr, cfg);
            double cancel_err = -1.0;
            auto cancel_labels =
                cancel_gpu.Run(2, cancel_data.data(), 2, 1, &cancel_err, 0U, 2, 0.5);
            REQUIRE(cancel_gpu.LastRunUsedGpu());
            REQUIRE(cancel_labels.size() == 2);
            REQUIRE(cancel_labels[0] != cancel_labels[1]);
            REQUIRE(cancel_err == 0.0);
            for (int row = 0; row < 2; ++row) {
                const int lbl = cancel_labels[row];
                for (int d = 0; d < 3; ++d) {
                    REQUIRE(cancel_gpu.k_centroids_[lbl * 3 + d] == cancel_data[row * 3 + d]);
                }
            }
        }
    }
}
